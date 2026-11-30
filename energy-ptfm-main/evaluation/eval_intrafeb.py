"""
Avaliação JUSTA E REALISTA — origens INTRA-Fev 2024 só.

Motivação: o master_panel tem um buraco Out2023-Jan2024; o índice salta de
2023-09-30 22:00 para 2024-02-01 00:00. Por isso, em eval_fair.py, as "336h de
contexto antes de 1 Fev" são na verdade Set 2023 (contexto obsoleto de 4 meses),
e o naïve lag-168 cai em Set 2023. Isso penaliza o STT (que depende de contexto
recente) mas não o Chronos (prior forte, robusto ao gap) → comparação distorcida.

Aqui só usamos origens cujo contexto de 336h cai TODO dentro de Fev 2024
(origens a partir de ~15 Fev). Assim STT e Chronos recebem ambos contexto recente
real. Mesmo pool, mesmo denominador, para v1.00, v1.04 e Chronos FT/ZS.
"""
import numpy as np
import pandas as pd
import torch

from fm.paths import ARCHIVE, MODELS, PROCESSED
from fm.predictor import SpatioTemporalPredictor
from fm.model import SpatioTemporalTransformer

DEVICE     = "cuda" if torch.cuda.is_available() else "cpu"
CHRONOS_ID = "amazon/chronos-t5-small"
CHRONOS_FT = ARCHIVE / "chronos_small_finetuned"
PRED_LEN, STT_CTX, CHR_CTX, NAIVE_LAG, N_SAMPLES, CHR_BATCH = 24, 336, 168, 168, 20, 128


class PredictorV104(SpatioTemporalPredictor):
    """V-medium 640/8/2560/8h para casar com o ckpt v1.04."""
    def _load_model(self):
        ckpt = torch.load(self.models_dir / "st_transformer_finetuned.pt",
                          map_location=self.device, weights_only=True)
        patch_len = ckpt["patch_emb.proj.weight"].shape[1] // 11
        self.PATCH_LEN = patch_len
        legacy_head = "forecast_head.head.1.weight" in ckpt
        self.model = SpatioTemporalTransformer(
            n_series_features=11, n_static_features=7,
            context_len=self.CONTEXT_LEN, patch_len=patch_len,
            d_model=640, n_blocks=8, ffn_dim=2560, n_heads=8, legacy_head=legacy_head,
        ).to(self.device)
        self.model.load_state_dict(ckpt); self.model.eval()


print("A carregar STT v1.04 + panel ...")
v104 = PredictorV104(models_dir=ARCHIVE / "v1.04", processed_dir=PROCESSED, device=DEVICE)
panel, ts_list, cp4s, N = v104.panel, v104.timestamps_list, v104.cp4s, v104.N
cons = panel[:, :, 0]

# ── Origens INTRA-Fev: contexto 336h todo dentro de Fev 2024 ──────────────────
feb_start = next(i for i, t in enumerate(ts_list)
                 if pd.Timestamp(t).year == 2024 and pd.Timestamp(t).month == 2)
origins = []
for i, t in enumerate(ts_list):
    tp = pd.Timestamp(t)
    if tp.year == 2024 and tp.month == 2 and tp.hour == 0:
        if i - STT_CTX >= feb_start and i + PRED_LEN <= len(ts_list):
            origins.append((i, tp))
origin_idx = [i for i, _ in origins]; n_orig = len(origin_idx)
print(f"Origens intra-Fev: {n_orig}  ({origins[0][1].date()} → {origins[-1][1].date()})  × {N} cp4")
print(f"  (contexto de cada origem começa em Fev: 1ª = {ts_list[origin_idx[0]-STT_CTX]})")

def block(off):
    return np.stack([cons[t0+off:t0+off+PRED_LEN].T for t0 in origin_idx], axis=0)
targets = block(0); naive = block(-NAIVE_LAG)
naive_mae_denom = np.mean(np.abs(targets - naive))
print(f"Denominador MASE (naïve lag-168 intra-Fev): MAE={naive_mae_denom:.3f}")

def stt_predict(predictor):
    out = np.zeros_like(targets)
    for o, (t0, tp) in enumerate(origins):
        res = predictor.predict(tp); k = 0
        for h in range(PRED_LEN):
            for ni in range(N):
                out[o, ni, h] = res[k]["predicted_kwh"]; k += 1
    return out

print("STT v1.04 a prever ...")
pred_v104 = stt_predict(v104)
del v104; torch.cuda.empty_cache()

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
        "STT v1.04": metrics(pred_v104)}
print("\n" + "="*74)
print(f"INTRA-FEV (contexto recente real) — {n_orig} origens × {N} cp4 = {n_orig*N} prev. 24h")
print("="*74)
print(f"{'Modelo':<16}{'MAE':>10}{'RMSE':>10}{'sMAPE%':>10}{'MASE':>10}{'shape_corr':>12}")
print("-"*74)
for name, (mae, rmse, smap, mase, shp) in rows.items():
    print(f"{name:<16}{mae:>10.3f}{rmse:>10.3f}{smap:>10.2f}{mase:>10.3f}{shp:>12.4f}")
print("="*74)
np.savez("/tmp/eval_intrafeb.npz", targets=targets, v100=pred_v100, v104=pred_v104,
         chr_ft=chr_ft, chr_zs=chr_zs, naive=naive)
print("arrays → /tmp/eval_intrafeb.npz")
