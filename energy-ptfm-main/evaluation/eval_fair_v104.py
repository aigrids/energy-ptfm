"""
Avaliação JUSTA do v1.04 (cp7→cp4 pretrained) — mesma régua que eval_fair.py:
  - mesmas origens canónicas (00:00 UTC diários, Fev 2024)
  - mesmo panel limpo, mesmos alvos/contexto/naïve
  - mesmo denominador de MASE = MAE do seasonal naïve (lag 168h)
  - Chronos FT/ZS recalculados no MESMO pool para comparação directa.
Única diferença vs eval_fair.py: o STT é o v1.04 (V-medium 640/8/2560/8h),
por isso o predictor é subclassado para construir o modelo com essa config.
"""
import numpy as np
import pandas as pd
import torch

from fm.paths import ARCHIVE, PROCESSED

from fm.predictor import SpatioTemporalPredictor
from fm.model import SpatioTemporalTransformer

DEVICE     = "cuda" if torch.cuda.is_available() else "cpu"
STT_DIR    = ARCHIVE / "v1.04"
CHRONOS_ID = "amazon/chronos-t5-small"
CHRONOS_FT = ARCHIVE / "chronos_small_finetuned"
PRED_LEN, STT_CTX, CHR_CTX, NAIVE_LAG, N_SAMPLES, CHR_BATCH = 24, 336, 168, 168, 20, 128

# V-medium config do checkpoint v1.04
D_MODEL, N_BLOCKS, FFN_DIM, N_HEADS = 640, 8, 2560, 8


class PredictorV104(SpatioTemporalPredictor):
    """Igual ao predictor, mas constrói o encoder em V-medium para casar com o ckpt v1.04."""
    def _load_model(self):
        ckpt = torch.load(self.models_dir / "st_transformer_finetuned.pt",
                          map_location=self.device, weights_only=True)
        patch_len = ckpt["patch_emb.proj.weight"].shape[1] // 11
        self.PATCH_LEN = patch_len
        legacy_head = "forecast_head.head.1.weight" in ckpt
        self.model = SpatioTemporalTransformer(
            n_series_features=11, n_static_features=7,
            context_len=self.CONTEXT_LEN, patch_len=patch_len,
            d_model=D_MODEL, n_blocks=N_BLOCKS, ffn_dim=FFN_DIM, n_heads=N_HEADS,
            legacy_head=legacy_head,
        ).to(self.device)
        self.model.load_state_dict(ckpt)
        self.model.eval()


# ── 1) Predictor STT v1.04 (fonte única do panel limpo) ───────────────────────
print("A carregar STT v1.04 + panel ...")
stt = PredictorV104(models_dir=STT_DIR, processed_dir=PROCESSED, device=DEVICE)
panel   = stt.panel
ts_list = stt.timestamps_list
cp4s    = stt.cp4s
N       = stt.N
cons    = panel[:, :, 0]

# ── 2) Origens canónicas: 00:00 UTC diários em Fev 2024 ───────────────────────
origins = []
for i, t in enumerate(ts_list):
    tp = pd.Timestamp(t)
    if tp.year == 2024 and tp.month == 2 and tp.hour == 0:
        if i - max(STT_CTX, NAIVE_LAG) >= 0 and i + PRED_LEN <= len(ts_list):
            origins.append((i, tp))
print(f"Origens de teste: {len(origins)}  ({origins[0][1].date()} → {origins[-1][1].date()})  × {N} cp4")
origin_idx = [i for i, _ in origins]
n_orig = len(origin_idx)

# ── 3) Alvos e seasonal naïve (idênticos para todos) ──────────────────────────
def block(off):
    return np.stack([cons[t0 + off : t0 + off + PRED_LEN].T for t0 in origin_idx], axis=0)

targets = block(0)
naive   = block(-NAIVE_LAG)
naive_mae_denom = np.mean(np.abs(targets - naive))
print(f"Denominador MASE (naïve lag-168, comum): MAE={naive_mae_denom:.3f}")

# ── 4) STT v1.04: forward para todas as origens ───────────────────────────────
print("STT v1.04 a prever ...")
stt_pred = np.zeros_like(targets)
for o, (t0, tp) in enumerate(origins):
    res = stt.predict(tp)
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
    out = np.zeros_like(targets)
    for o, t0 in enumerate(origin_idx):
        ctx = cons[t0 - CHR_CTX : t0].T
        for s in range(0, N, CHR_BATCH):
            cb = torch.tensor(ctx[s:s+CHR_BATCH], dtype=torch.float32)
            fc = pipe.predict(cb, prediction_length=PRED_LEN, num_samples=N_SAMPLES)
            out[o, s:s+CHR_BATCH] = np.median(fc.numpy(), axis=1)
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
    # shape-corr: correlação de Pearson média por (origem, cp) sobre as 24h
    tc = targets - targets.mean(-1, keepdims=True); pc = pred - pred.mean(-1, keepdims=True)
    denom = np.sqrt((tc**2).sum(-1) * (pc**2).sum(-1)) + 1e-8
    shp = float(np.mean((tc*pc).sum(-1) / denom))
    return mae, rmse, smap, mae/(naive_mae_denom+1e-8), shp

rows = {
    "Seasonal naïve": metrics(naive),
    "Chronos ZS":     metrics(chr_zs),
    "Chronos FT":     metrics(chr_ft),
    "STT v1.04":      metrics(stt_pred),
}
print("\n" + "=" * 74)
print(f"AVALIAÇÃO JUSTA — {n_orig} origens × {N} cp4 = {n_orig*N} previsões 24h")
print("=" * 74)
print(f"{'Modelo':<16}{'MAE':>10}{'RMSE':>10}{'sMAPE%':>10}{'MASE':>10}{'shape_corr':>12}")
print("-" * 74)
for name, (mae, rmse, smap, mase, shp) in rows.items():
    print(f"{name:<16}{mae:>10.3f}{rmse:>10.3f}{smap:>10.2f}{mase:>10.3f}{shp:>12.4f}")
print("=" * 74)
print("(MASE < 1 = melhor que o naïve; régua idêntica para todos)")

np.savez("/tmp/eval_v104_arrays.npz", targets=targets, stt=stt_pred, chr_ft=chr_ft, chr_zs=chr_zs, naive=naive)
print("arrays guardados em /tmp/eval_v104_arrays.npz")
