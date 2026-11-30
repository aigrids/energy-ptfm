"""
Avaliação JUSTA — STT v1.00 vs Chronos (FT e ZS) nas MESMAS origens de previsão.

Régua única:
  - mesmos pares (cp4, origem) no test set (Fev 2024)
  - mesma série de consumo (o panel limpo do predictor) para alvo, contexto e naïve
  - mesmo denominador de MASE  = MAE do seasonal naïve (lag 168h) sobre o pool comum
Cada modelo usa o contexto que foi desenhado para usar, a terminar na origem:
  STT = 336h | Chronos = 168h.
"""
import numpy as np
import pandas as pd
import torch

from fm.paths import ARCHIVE, MODELS, PROCESSED

from fm.predictor import SpatioTemporalPredictor

DEVICE        = "cuda" if torch.cuda.is_available() else "cpu"
STT_DIR       = MODELS / "v1.00"
CHRONOS_ID    = "amazon/chronos-t5-small"
CHRONOS_FT    = ARCHIVE / "chronos_small_finetuned"
PRED_LEN      = 24
STT_CTX       = 336
CHR_CTX       = 168
NAIVE_LAG     = 168
N_SAMPLES     = 20
CHR_BATCH     = 128

# ── 1) Predictor STT (fonte única do panel limpo) ─────────────────────────────
print("A carregar STT v1.00 + panel ...")
stt = SpatioTemporalPredictor(models_dir=STT_DIR, processed_dir=PROCESSED, device=DEVICE)
panel   = stt.panel               # [T, N, C] limpo/interpolado; consumo = canal 0
ts_list = stt.timestamps_list
t_idx   = stt.t_idx
cp4s    = stt.cp4s
N       = stt.N
cons    = panel[:, :, 0]          # [T, N] kWh

# ── 2) Origens canónicas: 00:00 UTC diários em Fev 2024 ───────────────────────
origins = []
for i, t in enumerate(ts_list):
    tp = pd.Timestamp(t)
    if tp.year == 2024 and tp.month == 2 and tp.hour == 0:
        if i - max(STT_CTX, NAIVE_LAG) >= 0 and i + PRED_LEN <= len(ts_list):
            origins.append((i, tp))
print(f"Origens de teste: {len(origins)}  ({origins[0][1].date()} → {origins[-1][1].date()})  × {N} cp4")

origin_idx = [i for i, _ in origins]
n_orig     = len(origin_idx)

# ── 3) Alvos e seasonal naïve (idênticos para todos) ──────────────────────────
def block(start_offset):
    # devolve [n_orig, N, 24]  (cp, tempo)
    return np.stack([cons[t0 + start_offset : t0 + start_offset + PRED_LEN].T for t0 in origin_idx], axis=0)

targets = block(0)                 # [n_orig, N, 24]
naive   = block(-NAIVE_LAG)        # mesmo bloco 24h da semana anterior
naive_mae_denom = np.mean(np.abs(targets - naive))
print(f"Denominador MASE (naïve lag-168, comum): MAE={naive_mae_denom:.3f}")

# ── 4) STT: forward para todas as origens ─────────────────────────────────────
print("STT a prever ...")
stt_pred = np.zeros_like(targets)  # [n_orig, N, 24]
cp4_pos  = {c: k for k, c in enumerate(cp4s)}
for o, (t0, tp) in enumerate(origins):
    res = stt.predict(tp)          # exato → lista de dicts [h*N], cp4s na ordem de stt.cp4s
    k = 0
    for h in range(PRED_LEN):
        for ni in range(N):
            stt_pred[o, ni, h] = res[k]["predicted_kwh"]; k += 1

# ── 5) Chronos: FT e ZS, contexto 168h ────────────────────────────────────────
from chronos import ChronosPipeline
from transformers import T5ForConditionalGeneration

def load_chronos(finetuned):
    pipe = ChronosPipeline.from_pretrained(CHRONOS_ID, device_map=DEVICE, dtype=torch.bfloat16)
    if finetuned:
        pipe.model.model = T5ForConditionalGeneration.from_pretrained(CHRONOS_FT).to(DEVICE)
    pipe.model.eval()
    return pipe

def chronos_predict(pipe):
    out = np.zeros_like(targets)   # [n_orig, N, 24]
    for o, t0 in enumerate(origin_idx):
        ctx = cons[t0 - CHR_CTX : t0].T          # [N, 168]
        for s in range(0, N, CHR_BATCH):
            cb = torch.tensor(ctx[s:s+CHR_BATCH], dtype=torch.float32)
            fc = pipe.predict(cb, prediction_length=PRED_LEN, num_samples=N_SAMPLES)
            med = np.median(fc.numpy(), axis=1)  # [b, 24]
            out[o, s:s+CHR_BATCH] = med
    return out

print("Chronos FT a prever ...")
chr_ft = chronos_predict(load_chronos(True))
print("Chronos ZS a prever ...")
chr_zs = chronos_predict(load_chronos(False))

# ── 6) Métricas no MESMO pool, MESMO denominador ──────────────────────────────
def metrics(pred):
    mae  = np.mean(np.abs(targets - pred))
    rmse = np.sqrt(np.mean((targets - pred) ** 2))
    smap = np.mean(2*np.abs(targets - pred)/(np.abs(targets)+np.abs(pred)+1e-8))*100
    mase = mae / (naive_mae_denom + 1e-8)
    return mae, rmse, smap, mase

rows = {
    "Seasonal naïve": metrics(naive),
    "Chronos ZS":     metrics(chr_zs),
    "Chronos FT":     metrics(chr_ft),
    "STT v1.00":      metrics(stt_pred),
}
print("\n" + "=" * 64)
print(f"AVALIAÇÃO JUSTA — {n_orig} origens × {N} cp4 = {n_orig*N} previsões 24h")
print("=" * 64)
print(f"{'Modelo':<16}{'MAE':>10}{'RMSE':>10}{'sMAPE%':>10}{'MASE':>10}")
print("-" * 64)
for name, (mae, rmse, smap, mase) in rows.items():
    print(f"{name:<16}{mae:>10.3f}{rmse:>10.3f}{smap:>10.2f}{mase:>10.3f}")
print("=" * 64)
print("(MASE < 1 = melhor que o naïve; régua idêntica para todos)")

# ── 7) Diagnóstico: viés vs forma ─────────────────────────────────────────────
# bias = erro médio com sinal (pred - alvo); grande |bias| → problema de nível/escala
print("\n--- Diagnóstico viés vs forma ---")
for name, pred in [("Chronos FT", chr_ft), ("STT v1.00", stt_pred)]:
    bias = np.mean(pred - targets)
    print(f"{name:<12} viés global = {bias:>9.2f} kWh")

# STT 'debiased': remove o offset médio por cp (simula nível per-cp perfeito)
# targets/stt_pred: [n_orig, N, 24] → offset por cp sobre origens+horas
cp_offset = np.mean(stt_pred - targets, axis=(0, 2), keepdims=True)  # [1, N, 1]
stt_deb   = stt_pred - cp_offset
mae_deb   = np.mean(np.abs(targets - stt_deb))
print(f"\nSTT v1.00            : MASE={np.mean(np.abs(targets-stt_pred))/naive_mae_denom:.3f}  MAE={np.mean(np.abs(targets-stt_pred)):.1f}")
print(f"STT v1.00 (debiased) : MASE={mae_deb/naive_mae_denom:.3f}  MAE={mae_deb:.1f}")
print(f"Chronos FT           : MASE={np.mean(np.abs(targets-chr_ft))/naive_mae_denom:.3f}  MAE={np.mean(np.abs(targets-chr_ft)):.1f}")
print("→ se 'debiased' ≈ Chronos: gap é ESCALA (passo 3, barato). Se não: é o ENCODER (passo 2).")

np.savez("/tmp/eval_arrays.npz", targets=targets, stt=stt_pred, chr_ft=chr_ft, chr_zs=chr_zs, naive=naive)
print("\narrays guardados em /tmp/eval_arrays.npz")
