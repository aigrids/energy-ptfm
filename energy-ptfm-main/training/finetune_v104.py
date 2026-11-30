"""
Etapa 3a — fine-tune the v1.04 (cp7→cp4 pretrained) encoder for day-ahead cp4
forecasting. Faithful replica of finetune.ipynb's recipe (mixed_norm + RevIN +
Huber, 2-phase head-then-full) so the ONLY difference vs the v1.00–1.03 baseline
is the pretrained encoder — isolating the effect of the cp7 shape prior.

IMPORTANT: builds the model with the V-medium config (640/8/2560/8h) to match the
v1.04 checkpoint; the notebook used default dims (512/6) which would silently drop
the pretrained weights under strict=False.

Run:
    .venv/bin/python training/finetune_v104.py 2>&1 | tee logs/finetune_v104.log
"""
import math, json

import numpy as np
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader, ConcatDataset

from fm.dataset import build_panel, STDataset, collate_fn, Normalizer, PerCPNormalizer
from fm.model import SpatioTemporalTransformer
from fm.paths import ARCHIVE, PROCESSED

PROCESSED_DIR = PROCESSED
MODELS_DIR    = ARCHIVE / "v1.04"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# V-medium (must match the v1.04 pretrained checkpoint)
CONTEXT_LEN, PRED_LEN, PATCH_LEN = 336, 24, 12
D_MODEL, N_BLOCKS, FFN_DIM, N_HEADS = 640, 8, 2560, 8

# Phase 1 — head only
P1_EPOCHS, P1_LR, P1_PATIENCE = 10, 3e-4, 3
# Phase 2 — full fine-tune
P2_EPOCHS, P2_LR_HEAD, P2_LR_ENC, P2_PATIENCE, WARMUP_STEPS = 50, 5e-5, 1e-5, 8, 200
BATCH_SIZE, GRAD_ACCUM, GRAD_CLIP, INFER_BATCH, VAL_STRIDE = 1, 8, 1.0, 4, 4


def log(m): print(m, flush=True)


# ── Data ───────────────────────────────────────────────────────────────────────
log("A construir panel cp4...")
splits = build_panel(
    PROCESSED_DIR / "master_panel.parquet",
    train_end_str="2024-01-31 23:00:00+00:00",
    val_end_str="2023-09-30 23:00:00+00:00",
    test_start_str="2024-02-01 00:00:00+00:00",
    val_holdout_start_str="2023-02-01 00:00:00+00:00",   # val = Feb 2023 (carved from train)
    val_holdout_end_str="2023-02-28 23:00:00+00:00",
)
cp_norm, series_norm = splits["cp_norm"], splits["series_norm"]
static_norm = Normalizer.load(MODELS_DIR / "static_norm.npz")

# mixed_norm: consumption (ch0) per-CP, ERA5+price (ch1+) global
mixed_norm = PerCPNormalizer()
mixed_norm.mean = cp_norm.mean.copy(); mixed_norm.std = cp_norm.std.copy()
mixed_norm.mean[:, 1:] = series_norm.mean[1:]; mixed_norm.std[:, 1:] = series_norm.std[1:]
for k in ["train_pre", "train_post", "val", "test"]:
    T, N, C = splits[k]["panel"].shape
    log(f"  {k}: T={T}h, N={N}")
cp_norm.save(MODELS_DIR / "cp_norm.npz")


def make_ds(key, stride):
    s = splits[key]
    return STDataset(s["panel"], s["hours"], s["dows"], s["months"], s["coords"], s["static"],
                     mixed_norm, static_norm, context_len=CONTEXT_LEN, pred_len=PRED_LEN,
                     patch_len=PATCH_LEN, stride=stride)


train_ds = ConcatDataset([make_ds("train_pre", 12), make_ds("train_post", 12)])
train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn,
                          num_workers=4, pin_memory=True, persistent_workers=True)
val_loader  = DataLoader(make_ds("val", VAL_STRIDE), batch_size=INFER_BATCH, shuffle=False,
                         collate_fn=collate_fn, num_workers=0, pin_memory=True)
test_loader = DataLoader(make_ds("test", 24), batch_size=INFER_BATCH, shuffle=False,
                         collate_fn=collate_fn, num_workers=0, pin_memory=True)
log(f"Train {len(train_loader)} | val {len(val_loader)} | test {len(test_loader)} batches")


# ── Model (V-medium) + load pretrained encoder ──────────────────────────────────
model = SpatioTemporalTransformer(
    n_series_features=11, n_static_features=7, context_len=CONTEXT_LEN, patch_len=PATCH_LEN,
    d_model=D_MODEL, n_blocks=N_BLOCKS, ffn_dim=FFN_DIM, n_heads=N_HEADS, legacy_head=True,
).to(DEVICE)
ckpt = torch.load(MODELS_DIR / "st_transformer_pretrained.pt", map_location=DEVICE, weights_only=True)
missing, unexpected = model.load_state_dict(ckpt, strict=False)
enc_missing = [k for k in missing if "forecast" not in k]
assert not enc_missing, f"Encoder weights NOT loaded (config mismatch?): {enc_missing[:5]}"
log(f"Pretrained loaded. reinit head keys={len([k for k in missing if 'forecast' in k])}, unexpected={len(unexpected)}")
log(f"Params: {model.count_parameters()['total']/1e6:.2f}M")


# ── RevIN + eval ────────────────────────────────────────────────────────────────
def revin_norm(x, eps=1e-6):
    c0 = x[:, :, :, 0]
    mu = c0.mean(dim=2, keepdim=True); std = c0.std(dim=2, keepdim=True).clamp(min=eps)
    x = x.clone(); x[:, :, :, 0] = (c0 - mu) / std
    return x, mu, std


def compute_metrics(targets, preds, contexts=None):
    mae = np.mean(np.abs(targets - preds)); rmse = np.sqrt(np.mean((targets - preds) ** 2))
    smape = np.mean(2*np.abs(targets-preds)/(np.abs(targets)+np.abs(preds)+1e-8))*100
    naive_mae = np.mean(np.abs(targets - contexts[:, -168:-168+PRED_LEN])) if contexts is not None else np.mean(np.abs(targets))
    # shape-corr: média da correlação de Pearson por amostra (forma da curva 24h)
    tc = targets - targets.mean(1, keepdims=True); pc = preds - preds.mean(1, keepdims=True)
    denom = np.sqrt((tc**2).sum(1) * (pc**2).sum(1)) + 1e-8
    shape_corr = float(np.mean((tc*pc).sum(1) / denom))
    return {"MAE": round(float(mae),3), "RMSE": round(float(rmse),3),
            "sMAPE%": round(float(smape),2), "MASE": round(float(mae/(naive_mae+1e-8)),3),
            "shape_corr": round(shape_corr,4)}


def evaluate(loader):
    model.eval()
    P, Tg, Cx = [], [], []
    cs, cm = cp_norm.std[:, 0], cp_norm.mean[:, 0]
    with torch.no_grad():
        for batch in loader:
            x, hour, dow, month, coords, static, x_future, target = [t.to(DEVICE) for t in batch]
            ctx_np = x[:, :, :, 0].cpu().numpy()
            x, mu, std = revin_norm(x)
            pred = model.forward_finetune(x, hour, dow, month, coords, static, x_future)
            pred_np = (pred*std+mu).cpu().numpy(); target_np = target.cpu().numpy()
            P.append((pred_np*cs[None,:,None]+cm[None,:,None]).reshape(-1, PRED_LEN))
            Tg.append((target_np*cs[None,:,None]+cm[None,:,None]).reshape(-1, PRED_LEN))
            Cx.append((ctx_np*cs[None,:,None]+cm[None,:,None]).reshape(-1, CONTEXT_LEN))
    preds, targets, ctxs = np.concatenate(P), np.concatenate(Tg), np.concatenate(Cx)
    return compute_metrics(targets, preds, ctxs), preds, targets, ctxs


criterion = nn.HuberLoss(delta=1.0)
encoder_modules = [model.encoder, model.enc_norm, model.patch_emb,
                   model.temporal_emb, model.spatial_emb, model.static_emb]


def train_phase(optimizer, scheduler, epochs, patience, ckpt_name, tag):
    best, pc = float("inf"), 0
    hist = {"train": [], "val_mae": []}
    for ep in range(1, epochs + 1):
        model.train(); tot, n = 0.0, 0; optimizer.zero_grad()
        for step, batch in enumerate(train_loader):
            x, hour, dow, month, coords, static, x_future, target = [t.to(DEVICE) for t in batch]
            x, mu, std = revin_norm(x); target_rev = (target - mu) / std
            pred = model.forward_finetune(x, hour, dow, month, coords, static, x_future)
            loss = criterion(pred, target_rev) / GRAD_ACCUM
            loss.backward()
            if (step+1) % GRAD_ACCUM == 0 or (step+1) == len(train_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
                optimizer.step()
                if scheduler is not None: scheduler.step()
                optimizer.zero_grad()
            tot += loss.item()*GRAD_ACCUM; n += 1
        mval, *_ = evaluate(val_loader); v = mval["MAE"]
        hist["train"].append(tot/n); hist["val_mae"].append(v)
        mark = ""
        if v < best:
            best, pc = v, 0; torch.save(model.state_dict(), MODELS_DIR / ckpt_name); mark = " ← melhor"
        else:
            pc += 1; mark = f" (patience {pc}/{patience})"
        lr = optimizer.param_groups[0]["lr"]
        log(f"  {tag} ep {ep:02d}/{epochs} | train={tot/n:.4f} | val_MAE={v:.1f} | lr={lr:.1e}{mark}")
        if pc >= patience:
            log(f"  early stop {tag} @ ep {ep}"); break
    return best, hist


# ── Phase 1: head only ──────────────────────────────────────────────────────────
for mod in encoder_modules:
    for p in mod.parameters(): p.requires_grad = False
log(f"P1 head-only: {sum(p.numel() for p in model.parameters() if p.requires_grad)/1e6:.2f}M treináveis")
opt1 = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=P1_LR)
best_p1, hist_p1 = train_phase(opt1, None, P1_EPOCHS, P1_PATIENCE, "st_transformer_ft_p1.pt", "P1")

# ── Phase 2: full ───────────────────────────────────────────────────────────────
model.load_state_dict(torch.load(MODELS_DIR / "st_transformer_ft_p1.pt", map_location=DEVICE, weights_only=True))
for p in model.parameters(): p.requires_grad = True
enc_params = [p for mod in encoder_modules for p in mod.parameters()]
enc_ids = {id(p) for p in enc_params}
head_params = [p for p in model.parameters() if id(p) not in enc_ids]
opt2 = torch.optim.AdamW([{"params": head_params, "lr": P2_LR_HEAD},
                          {"params": enc_params, "lr": P2_LR_ENC}], weight_decay=1e-2)
steps_p2 = len(train_loader) * P2_EPOCHS
def lr_lambda(s):
    if s < WARMUP_STEPS: return s/max(1, WARMUP_STEPS)
    p = (s-WARMUP_STEPS)/max(1, steps_p2-WARMUP_STEPS); return max(0.0, 0.5*(1+math.cos(math.pi*p)))
sch2 = torch.optim.lr_scheduler.LambdaLR(opt2, lr_lambda)
log(f"P2 full: head {sum(p.numel() for p in head_params)/1e6:.2f}M + enc {sum(p.numel() for p in enc_params)/1e6:.2f}M")
best_p2, hist_p2 = train_phase(opt2, sch2, P2_EPOCHS, P2_PATIENCE, "st_transformer_finetuned.pt", "P2")

# ── Test eval ───────────────────────────────────────────────────────────────────
model.load_state_dict(torch.load(MODELS_DIR / "st_transformer_finetuned.pt", map_location=DEVICE, weights_only=True))
metrics_ours, preds, targets, ctxs = evaluate(test_loader)
metrics_seasonal = compute_metrics(targets, ctxs[:, -168:-168+PRED_LEN], ctxs)
metrics_lastval  = compute_metrics(targets, np.repeat(ctxs[:, -1:], PRED_LEN, axis=1), ctxs)
log("\n" + "="*64)
log(f"{'Métrica':<12}{'Last-Val':>12}{'Seasonal':>12}{'STT v1.04':>14}")
for m in ["MAE", "RMSE", "sMAPE%", "MASE", "shape_corr"]:
    log(f"{m:<12}{metrics_lastval[m]:>12}{metrics_seasonal[m]:>12}{metrics_ours[m]:>14}")
log("="*64)

results = {"model": "SpatioTemporalTransformer-v1.04-cp7curriculum",
           "n_params_M": round(model.count_parameters()["total"]/1e6, 2),
           "best_val_mae_p1": float(best_p1), "best_val_mae_p2": float(best_p2),
           "metrics_lastval": metrics_lastval, "metrics_seasonal": metrics_seasonal,
           "metrics_ours": metrics_ours}
with open(MODELS_DIR / "finetune_results.json", "w") as f:
    json.dump(results, f, indent=2)

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].plot(hist_p1["train"], label="train"); axes[0].plot(hist_p1["val_mae"], label="val MAE"); axes[0].set_title("P1"); axes[0].legend()
axes[1].plot(hist_p2["train"], label="train"); axes[1].plot(hist_p2["val_mae"], label="val MAE"); axes[1].set_title("P2"); axes[1].legend()
fig.tight_layout(); fig.savefig(MODELS_DIR / "finetune_curve.png", dpi=120)
log("DONE. Saved st_transformer_finetuned.pt + finetune_results.json. Next: eval_fair.py vs Chronos.")
