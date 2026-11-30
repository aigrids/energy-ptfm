"""
Eval JUSTO E REALISTA do FM único (models/fm_v1) no cp4 vs STT v1.00 e Chronos.

Mesma metodologia do eval_intrafeb.py: origens INTRA-Fev 2024 (contexto 336h todo
dentro de Fev, p/ contornar o buraco Out2023-Jan2024), mesmo pool × cp4, mesmo
denominador MASE (naïve lag-168 intra-Fev). Só muda o modelo STT testado: aqui é
o checkpoint foundational único servido por FMPredictor("cp4_consumption").

Run:  .venv/bin/python evaluation/eval_fm_intrafeb.py 2>&1 | tee logs/eval_fm_intrafeb.log
"""
import sys
import numpy as np
import pandas as pd
import torch

from fm.paths import ARCHIVE, MODELS, PROCESSED
from fm.predictor import SpatioTemporalPredictor
from fm.predictor_fm import FMPredictor

DEVICE     = "cuda" if torch.cuda.is_available() else "cpu"
CHRONOS_ID = "amazon/chronos-t5-small"
CHRONOS_FT = ARCHIVE / "chronos_small_finetuned"
PRED_LEN, STT_CTX, CHR_CTX, NAIVE_LAG, N_SAMPLES, CHR_BATCH = 24, 336, 168, 168, 20, 128

BUNDLE = sys.argv[1] if len(sys.argv) > 1 else "fm_v1"
print(f"A carregar FM {BUNDLE} ...")
fm = FMPredictor(BUNDLE, device=DEVICE)
d = fm.dom["cp4_consumption"]
panel, ts_list, cp4s, N, tidx = d["panel"], list(d["timestamps"]), d["nodes"], d["N"], d["t_idx"]
cons = panel[:, :, 0]   # ts_list está na MESMA ordem do painel (tidx mapeia ts→linha)

# ── Origens INTRA-Fev: contexto 336h todo dentro de Fev 2024 ──────────────────
feb_start = min(tidx[t] for t in ts_list
                if pd.Timestamp(t).year == 2024 and pd.Timestamp(t).month == 2)
origins = []
for t in ts_list:
    tp = pd.Timestamp(t)
    if tp.year == 2024 and tp.month == 2 and tp.hour == 0:
        i = tidx[t]
        if i - STT_CTX >= feb_start and i + PRED_LEN <= len(ts_list):
            origins.append((i, tp))
origin_idx = [i for i, _ in origins]; n_orig = len(origin_idx)
print(f"Origens intra-Fev: {n_orig}  ({origins[0][1].date()} → {origins[-1][1].date()})  × {N} cp4")

def block(off):
    return np.stack([cons[t0+off:t0+off+PRED_LEN].T for t0 in origin_idx], axis=0)
targets = block(0); naive = block(-NAIVE_LAG)
naive_mae_denom = np.mean(np.abs(targets - naive))
print(f"Denominador MASE (naïve lag-168 intra-Fev): MAE={naive_mae_denom:.3f}")

def fm_predict():
    out = np.zeros_like(targets)
    for o, (t0, tp) in enumerate(origins):
        res = fm.predict("cp4_consumption", tp)        # h-major, nó-minor: k = h*N + ni
        for h in range(PRED_LEN):
            for ni in range(N):
                out[o, ni, h] = res[h*N + ni]["value"]
    return out

def stt_predict(predictor):
    out = np.zeros_like(targets)
    for o, (t0, tp) in enumerate(origins):
        res = predictor.predict(tp); k = 0
        for h in range(PRED_LEN):
            for ni in range(N):
                out[o, ni, h] = res[k]["predicted_kwh"]; k += 1
    return out

print("FM a prever cp4 ...")
pred_fm = fm_predict()
del fm; torch.cuda.empty_cache()

print("A carregar STT v1.00 ...")
v100 = SpatioTemporalPredictor(models_dir=MODELS/"v1.00", processed_dir=PROCESSED, device=DEVICE)
print("STT v1.00 a prever ...")
pred_v100 = stt_predict(v100)
del v100; torch.cuda.empty_cache()

from chronos import ChronosPipeline
from transformers import T5ForConditionalGeneration
def load_chronos(ft):
    pipe = ChronosPipeline.from_pretrained(CHRONOS_ID, device_map=DEVICE, dtype=torch.bfloat16)
    if ft: pipe.model.model = T5ForConditionalGeneration.from_pretrained(CHRONOS_FT).to(DEVICE)
    pipe.model.eval(); return pipe
def chronos_predict(pipe):
    out = np.zeros_like(targets)
    for o, t0 in enumerate(origin_idx):
        ctx = cons[t0-CHR_CTX:t0].T
        for s in range(0, N, CHR_BATCH):
            cb = torch.tensor(ctx[s:s+CHR_BATCH], dtype=torch.float32)
            fc = pipe.predict(cb, prediction_length=PRED_LEN, num_samples=N_SAMPLES)
            out[o, s:s+CHR_BATCH] = np.median(fc.numpy(), axis=1)
    return out
print("Chronos FT a prever ..."); chr_ft = chronos_predict(load_chronos(True))
print("Chronos ZS a prever ..."); chr_zs = chronos_predict(load_chronos(False))

def metrics(pred):
    mae = np.mean(np.abs(targets-pred)); rmse = np.sqrt(np.mean((targets-pred)**2))
    smap = np.mean(2*np.abs(targets-pred)/(np.abs(targets)+np.abs(pred)+1e-8))*100
    tc = targets-targets.mean(-1, keepdims=True); pc = pred-pred.mean(-1, keepdims=True)
    shp = float(np.mean((tc*pc).sum(-1)/(np.sqrt((tc**2).sum(-1)*(pc**2).sum(-1))+1e-8)))
    return mae, rmse, smap, mae/(naive_mae_denom+1e-8), shp

rows = {"Seasonal naïve": metrics(naive), "Chronos ZS": metrics(chr_zs),
        "Chronos FT": metrics(chr_ft), "STT v1.00": metrics(pred_v100),
        f"FM {BUNDLE}": metrics(pred_fm)}
print("\n" + "="*74)
print(f"INTRA-FEV (contexto recente real) — {n_orig} origens × {N} cp4 = {n_orig*N} prev. 24h")
print("="*74)
print(f"{'Modelo':<16}{'MAE':>10}{'RMSE':>10}{'sMAPE%':>10}{'MASE':>10}{'shape_corr':>12}")
print("-"*74)
for name, (mae, rmse, smap, mase, shp) in rows.items():
    print(f"{name:<16}{mae:>10.3f}{rmse:>10.3f}{smap:>10.2f}{mase:>10.3f}{shp:>12.4f}")
print("="*74)
