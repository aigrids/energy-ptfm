"""
Calibração de viés do cp4 — testa se um ajuste pós-hoc de NÍVEL (escala/offset)
fecha o gap MASE do FM (e do v1.00) face ao Chronos, e se repõe o FM acima do naïve.

Diagnóstico que motiva isto (eval_fm_intrafeb): no cp4 o STT/FM tem shape_corr ~OK
e RMSE ≤ Chronos, mas MAE/sMAPE piores → VIÉS DE MAGNITUDE sistemático, não forma.
A calibração (1-2 params por cp4) não muda a forma; só corrige o nível.

Protocolo HONESTO (sem leakage):
  - origens intra-Fev 2024 (mesmas do eval_fm_intrafeb), ordenadas por data
  - SPLIT temporal: 1ª metade = CALIB (ajusta), 2ª metade = TEST (avalia)
  - denominador MASE recalculado SÓ no pool TEST (mesmo pool p/ todos os modelos)
  - variante de calibração escolhida pelo MASE em CALIB; reporta TEST p/ todos

Run: .venv/bin/python training/calibrate_cp4.py 2>&1 | tee logs/calibrate_cp4.log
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

# ── carregar FM + painel cp4 ──────────────────────────────────────────────────
print(f"A carregar FM {BUNDLE} ...")
fm = FMPredictor(BUNDLE, device=DEVICE)
d = fm.dom["cp4_consumption"]
panel, ts_list, cp4s, N, tidx = d["panel"], list(d["timestamps"]), d["nodes"], d["N"], d["t_idx"]
cons = panel[:, :, 0]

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
print(f"Origens intra-Fev: {n_orig} ({origins[0][1].date()} → {origins[-1][1].date()}) × {N} cp4")

def block(off):
    return np.stack([cons[t0+off:t0+off+PRED_LEN].T for t0 in origin_idx], axis=0)
targets = block(0); naive = block(-NAIVE_LAG)      # [n_orig, N, 24]

# split temporal das origens
n_cal = n_orig // 2
cal, tst = np.arange(n_cal), np.arange(n_cal, n_orig)
print(f"CALIB origens [0:{n_cal}] {origins[0][1].date()}→{origins[n_cal-1][1].date()} | "
      f"TEST origens [{n_cal}:{n_orig}] {origins[n_cal][1].date()}→{origins[-1][1].date()}")

# ── predições (uma vez sobre TODAS as origens) ────────────────────────────────
def fm_predict():
    out = np.zeros_like(targets)
    for o, (t0, tp) in enumerate(origins):
        res = fm.predict("cp4_consumption", tp)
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

print("FM a prever ..."); pred_fm = fm_predict()
del fm; torch.cuda.empty_cache()
print("A carregar STT v1.00 ..."); v100 = SpatioTemporalPredictor(
    models_dir=MODELS/"v1.00", processed_dir=PROCESSED, device=DEVICE)
print("STT v1.00 a prever ..."); pred_v100 = stt_predict(v100)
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

# ── calibradores (ajustados em CALIB) ─────────────────────────────────────────
def fit_apply(pred, variant):
    """Devolve pred calibrado (mesma shape). Ajusta SÓ em `cal`, aplica a tudo."""
    p_cal, t_cal = pred[cal], targets[cal]
    if variant == "none":
        return pred
    if variant == "global_scale":                      # 1 escala mult. (mediana robusta a MAE)
        s = np.median(t_cal / np.clip(p_cal, 1e-6, None))
        return pred * s
    if variant == "global_affine":                     # a*p+b OLS global
        x = p_cal.ravel(); y = t_cal.ravel()
        A = np.vstack([x, np.ones_like(x)]).T
        a, b = np.linalg.lstsq(A, y, rcond=None)[0]
        return a * pred + b
    if variant == "percp_scale":                       # escala mult. por cp4 (mediana)
        num = t_cal.transpose(1, 0, 2).reshape(N, -1)
        den = np.clip(pred[cal].transpose(1, 0, 2).reshape(N, -1), 1e-6, None)
        s = np.median(num / den, axis=1)[None, :, None]
        return pred * s
    if variant == "percp_bias":                        # offset aditivo por cp4 (mediana)
        b = np.median((t_cal - p_cal).transpose(1, 0, 2).reshape(N, -1), axis=1)[None, :, None]
        return pred + b
    if variant == "percp_affine":                      # a_i*p+b_i OLS por cp4
        out = np.empty_like(pred)
        for ni in range(N):
            x = p_cal[:, ni, :].ravel(); y = t_cal[:, ni, :].ravel()
            A = np.vstack([x, np.ones_like(x)]).T
            a, b = np.linalg.lstsq(A, y, rcond=None)[0]
            out[:, ni, :] = a * pred[:, ni, :] + b
        return out
    raise ValueError(variant)

VARIANTS = ["none", "global_scale", "global_affine", "percp_bias", "percp_scale", "percp_affine"]

# ── métricas no pool TEST ─────────────────────────────────────────────────────
denom_tst = np.mean(np.abs(targets[tst] - naive[tst]))
def metrics_test(pred):
    p, t = pred[tst], targets[tst]
    mae = np.mean(np.abs(t-p)); rmse = np.sqrt(np.mean((t-p)**2))
    smap = np.mean(2*np.abs(t-p)/(np.abs(t)+np.abs(p)+1e-8))*100
    tc = t-t.mean(-1, keepdims=True); pc = p-p.mean(-1, keepdims=True)
    shp = float(np.mean((tc*pc).sum(-1)/(np.sqrt((tc**2).sum(-1)*(pc**2).sum(-1))+1e-8)))
    return mae, rmse, smap, mae/(denom_tst+1e-8), shp
def mase_cal(pred):
    dc = np.mean(np.abs(targets[cal]-naive[cal]))
    return np.mean(np.abs(targets[cal]-pred[cal]))/(dc+1e-8)

# escolher variante por MASE em CALIB, para FM e v1.00
def best_variant(pred):
    scored = [(v, mase_cal(fit_apply(pred, v))) for v in VARIANTS]
    return min(scored, key=lambda x: x[1]), scored

(fm_v, fm_cal_score), fm_scores = best_variant(pred_fm)
(v1_v, v1_cal_score), v1_scores = best_variant(pred_v100)
print(f"\nCALIB MASE por variante — FM:   " + "  ".join(f"{v}:{s:.3f}" for v, s in fm_scores))
print(f"CALIB MASE por variante — v1.00: " + "  ".join(f"{v}:{s:.3f}" for v, s in v1_scores))
print(f"→ FM escolhe '{fm_v}', v1.00 escolhe '{v1_v}'")

rows = {
    "Seasonal naïve": metrics_test(naive),
    "Chronos ZS": metrics_test(chr_zs),
    "Chronos FT": metrics_test(chr_ft),
    "STT v1.00 (raw)": metrics_test(pred_v100),
    f"STT v1.00 +cal[{v1_v}]": metrics_test(fit_apply(pred_v100, v1_v)),
    f"FM {BUNDLE} (raw)": metrics_test(pred_fm),
    f"FM {BUNDLE} +cal[{fm_v}]": metrics_test(fit_apply(pred_fm, fm_v)),
}
print("\n" + "="*78)
print(f"TEST split (fim de Fev) — {len(tst)} origens × {N} cp4 = {len(tst)*N} prev. 24h")
print("="*78)
print(f"{'Modelo':<24}{'MAE':>9}{'RMSE':>9}{'sMAPE%':>9}{'MASE':>9}{'shape':>9}")
print("-"*78)
for name, (mae, rmse, smap, mase, shp) in rows.items():
    print(f"{name:<24}{mae:>9.1f}{rmse:>9.1f}{smap:>9.2f}{mase:>9.3f}{shp:>9.4f}")
print("="*78)
