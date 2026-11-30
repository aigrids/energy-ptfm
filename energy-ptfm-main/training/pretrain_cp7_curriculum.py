"""
Two-stage MAE pre-training curriculum to beat Chronos on cp4 forecasting.

Diagnosis (see eval_fair.py results): the gap vs Chronos is a weak *shape prior*
in the encoder (shape-corr 0.876 vs 0.925), not scale and not the head. The fix is
to pre-train the encoder on a much broader corpus.

Curriculum
----------
Stage 1 — cp7 (BREADTH):  ~56k postal codes, Feb 2024 only (1 month).
          Teaches a rich daily/weekly shape prior across very diverse profiles.
          Consumption normalised PER-cp7 (scale-free, Chronos-like).
          Spatial attention made tractable via CP sub-sampling (K per sample).
          Validation = held-out cp7 (unseen postal codes) → measures whether the
          shape prior generalises spatially.

Stage 2 — cp4 (DEPTH):   465 postal codes, 16 months (Nov 2022 – Feb 2024).
          Continues MAE from the Stage-1 encoder. Adds long/seasonal dependencies
          and weather coupling. Uses the SAME normalizers the fine-tune/eval
          pipeline uses (global series_norm fit on cp4 train), so the final
          checkpoint is drop-in for finetune.ipynb + eval_fair.py.

Output: models/archive/v1.04/  (st_transformer_pretrained.pt + cp4 normalizers + json/png)

Run (after freeing the GPU):
    nohup .venv/bin/python training/pretrain_cp7_curriculum.py > logs/pretrain_cp7.log 2>&1 &
    tail -f pretrain_cp7.log
"""

import math, json, time

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader

from fm.dataset import (
    build_panel, build_cp7_pretrain_panel,
    STDataset, collate_fn, Normalizer,
)
from fm.model import SpatioTemporalTransformer
from fm.paths import ARCHIVE, CTT, PROCESSED

# ── Paths ──────────────────────────────────────────────────────────────────────
PROCESSED_DIR = PROCESSED
POSTAL        = CTT / "pt_postal_codes.parquet"
MODELS_DIR    = ARCHIVE / "v1.04"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

# ── Model (V-medium, ~90M) ─────────────────────────────────────────────────────
CONTEXT_LEN = 336
PATCH_LEN   = 12
D_MODEL     = 640
N_BLOCKS    = 8
FFN_DIM     = 2560
N_HEADS     = 8

# ── Optimisation (shared) ──────────────────────────────────────────────────────
LR           = 3e-4
WEIGHT_DECAY = 1e-2
WARMUP_STEPS = 500
GRAD_CLIP    = 1.0
BATCH_SIZE   = 2
GRAD_ACCUM   = 8          # effective batch = 16
USE_AMP      = True       # bf16 autocast (RTX 6000 Ada) — safe, no loss scaling

# ── Stage 1 (cp7) ──────────────────────────────────────────────────────────────
S1_EPOCHS    = 40
S1_STRIDE    = 1          # 696h → ~336 windows/epoch
S1_SUBSAMPLE = 256        # CPs per sample (spatial attention is O(N²))
S1_VAL_FRAC  = 0.10       # fraction of cp7 held out as validation CPs
S1_MIN_COV   = 0.90

# ── Stage 2 (cp4) ──────────────────────────────────────────────────────────────
S2_EPOCHS    = 60
S2_PATIENCE  = 20
S2_STRIDE    = 6
S2_VAL_STRIDE = 12
# Stage 2 continues from a good cp7 encoder → gentler LR + short warmup so the
# cosine actually spends most of the run decaying (fine-tuning), not perturbing.
S2_LR        = 1e-4
S2_WARMUP    = 50

# Resume: if st_transformer_cp7.pt already exists, skip Stage 1 and load it.
RESUME_FROM_CP7 = True

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
amp_ctx = (lambda: torch.autocast("cuda", dtype=torch.bfloat16)) if (USE_AMP and DEVICE == "cuda") \
    else (lambda: torch.autocast("cpu", enabled=False))


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ── Generic MAE epoch ──────────────────────────────────────────────────────────

def run_epoch(model, loader, optimizer, scheduler, train: bool):
    model.train() if train else model.eval()
    total, n = 0.0, 0
    if train:
        optimizer.zero_grad()
    for step, batch in enumerate(loader):
        x, hour, dow, month, coords, static, *_ = [t.to(DEVICE, non_blocking=True) for t in batch]
        if train:
            with amp_ctx():
                loss, _, _ = model.forward_pretrain(x, hour, dow, month, coords, static)
            (loss / GRAD_ACCUM).backward()
            if (step + 1) % GRAD_ACCUM == 0 or (step + 1) == len(loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
                optimizer.step(); scheduler.step(); optimizer.zero_grad()
        else:
            with torch.no_grad(), amp_ctx():
                loss, _, _ = model.forward_pretrain(x, hour, dow, month, coords, static)
        total += loss.item(); n += 1
    return total / max(1, n)


def make_scheduler(optimizer, total_steps, warmup):
    # total_steps must be the number of OPTIMIZER steps (one per GRAD_ACCUM batches),
    # else the cosine barely decays and LR stays pinned near the peak.
    def lr_lambda(step):
        if step < warmup:
            return step / max(1, warmup)
        progress = (step - warmup) / max(1, total_steps - warmup)
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def optim_steps(loader, epochs):
    """Number of optimizer steps = (batches / grad_accum) per epoch × epochs."""
    return math.ceil(len(loader) / GRAD_ACCUM) * epochs


# ── Build model ────────────────────────────────────────────────────────────────

def build_model():
    m = SpatioTemporalTransformer(
        n_series_features=11, n_static_features=7,
        context_len=CONTEXT_LEN, patch_len=PATCH_LEN,
        d_model=D_MODEL, n_blocks=N_BLOCKS, ffn_dim=FFN_DIM, n_heads=N_HEADS,
        legacy_head=True,   # head unused in pretrain; matches v1.0x lineage
    ).to(DEVICE)
    return m


# ── Stage 1: cp7 breadth ───────────────────────────────────────────────────────

def stage1(model):
    log("STAGE 1 (cp7 breadth) — building panel...")
    d = build_cp7_pretrain_panel(
        cp7_parquet=PROCESSED_DIR / "hourly_consumption_cp7.parquet",
        master_panel_parquet=PROCESSED_DIR / "master_panel.parquet",
        postal_parquet=POSTAL,
        min_coverage=S1_MIN_COV,
    )
    s = d["train"]
    T, N, C = s["panel"].shape
    log(f"  cp7 panel: T={T}h, N={N} CPs")

    # CP holdout: last S1_VAL_FRAC of CPs (by index) as unseen validation postal codes
    rng = np.random.default_rng(0)
    perm = rng.permutation(N)
    n_val = int(S1_VAL_FRAC * N)
    val_cps, train_cps = perm[:n_val], perm[n_val:]

    def loader(cps, stride, shuffle):
        ds = STDataset(
            s["panel"][:, cps], s["hours"], s["dows"], s["months"],
            s["coords"][cps], s["static"][cps],
            d["series_norm"], d["static_norm"],
            context_len=CONTEXT_LEN, patch_len=PATCH_LEN, stride=stride,
            cp_subsample=S1_SUBSAMPLE,
        )
        return DataLoader(ds, batch_size=BATCH_SIZE, shuffle=shuffle,
                          collate_fn=collate_fn, num_workers=4, pin_memory=True,
                          persistent_workers=True)

    train_loader = loader(train_cps, S1_STRIDE, True)
    val_loader   = loader(val_cps,   S1_STRIDE, False)
    log(f"  train CPs={len(train_cps)} ({len(train_loader)} batches/epoch) | "
        f"val CPs={len(val_cps)} ({len(val_loader)} batches)")

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = make_scheduler(optimizer, optim_steps(train_loader, S1_EPOCHS), WARMUP_STEPS)

    history = {"train": [], "val": []}
    best = float("inf")
    for ep in range(1, S1_EPOCHS + 1):
        tr = run_epoch(model, train_loader, optimizer, scheduler, train=True)
        va = run_epoch(model, val_loader,   optimizer, scheduler, train=False)
        history["train"].append(tr); history["val"].append(va)
        tag = ""
        if va < best:
            best = va
            torch.save(model.state_dict(), MODELS_DIR / "st_transformer_cp7.pt")
            tag = " ← melhor"
        log(f"  S1 ep {ep:02d}/{S1_EPOCHS} | train={tr:.4f} | val={va:.4f} | "
            f"lr={scheduler.get_last_lr()[0]:.2e}{tag}")

    # load best cp7 encoder before Stage 2
    model.load_state_dict(torch.load(MODELS_DIR / "st_transformer_cp7.pt", weights_only=True))
    log(f"STAGE 1 done. best cp7 val={best:.4f}")
    return history, best


# ── Stage 2: cp4 depth ─────────────────────────────────────────────────────────

def stage2(model):
    log("STAGE 2 (cp4 depth) — building panel...")
    # master_panel coverage is Nov 2022 → Sep 2023 (continuous) + Feb 2024 (test only);
    # Dec 2023–Jan 2024 is absent, so val must come from within the available range.
    splits = build_panel(
        PROCESSED_DIR / "master_panel.parquet",
        train_end_str="2023-07-31 23:00:00+00:00",   # train: Nov 2022 – Jul 2023
        val_end_str="2023-09-30 23:00:00+00:00",      # val:   Aug – Sep 2023 (~1463h)
        test_start_str="2024-02-01 00:00:00+00:00",   # test:  Feb 2024
    )
    series_norm, static_norm = splits["series_norm"], splits["static_norm"]
    # these are the normalizers finetune.ipynb + eval_fair.py expect
    series_norm.save(MODELS_DIR / "series_norm.npz")
    static_norm.save(MODELS_DIR / "static_norm.npz")
    splits["cp_norm"].save(MODELS_DIR / "cp_norm.npz")

    def loader(key, stride, shuffle):
        s = splits[key]
        ds = STDataset(
            s["panel"], s["hours"], s["dows"], s["months"],
            s["coords"], s["static"], series_norm, static_norm,
            context_len=CONTEXT_LEN, patch_len=PATCH_LEN, stride=stride,
        )
        return DataLoader(ds, batch_size=BATCH_SIZE, shuffle=shuffle,
                          collate_fn=collate_fn, num_workers=4, pin_memory=True,
                          persistent_workers=True)

    train_loader = loader("train", S2_STRIDE, True)
    val_loader   = loader("val",   S2_VAL_STRIDE, False)
    log(f"  cp4 train={len(train_loader)} batches | val={len(val_loader)} batches")

    optimizer = torch.optim.AdamW(model.parameters(), lr=S2_LR, weight_decay=WEIGHT_DECAY)
    scheduler = make_scheduler(optimizer, optim_steps(train_loader, S2_EPOCHS), S2_WARMUP)

    history = {"train": [], "val": []}
    best, patience = float("inf"), 0
    for ep in range(1, S2_EPOCHS + 1):
        tr = run_epoch(model, train_loader, optimizer, scheduler, train=True)
        va = run_epoch(model, val_loader,   optimizer, scheduler, train=False)
        history["train"].append(tr); history["val"].append(va)
        tag = ""
        if va < best:
            best = va; patience = 0
            torch.save(model.state_dict(), MODELS_DIR / "st_transformer_pretrained.pt")
            tag = " ← melhor"
        else:
            patience += 1
            tag = f" (patience {patience}/{S2_PATIENCE})"
        log(f"  S2 ep {ep:02d}/{S2_EPOCHS} | train={tr:.4f} | val={va:.4f} | "
            f"lr={scheduler.get_last_lr()[0]:.2e}{tag}")
        if patience >= S2_PATIENCE:
            log(f"  early stopping @ ep {ep}")
            break

    log(f"STAGE 2 done. best cp4 val={best:.4f}")
    return history, best


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    log(f"Device: {DEVICE}" + (f" | {torch.cuda.get_device_name(0)}" if DEVICE == "cuda" else ""))
    model = build_model()
    counts = model.count_parameters()
    log(f"V-medium: {counts['total']/1e6:.2f}M params (encoder {counts['encoder']/1e6:.1f}M)")

    cp7_ckpt = MODELS_DIR / "st_transformer_cp7.pt"
    if RESUME_FROM_CP7 and cp7_ckpt.exists():
        model.load_state_dict(torch.load(cp7_ckpt, weights_only=True))
        log(f"RESUME: loaded {cp7_ckpt.name}, skipping Stage 1.")
        h1, best1 = {"train": [], "val": []}, float("nan")
    else:
        h1, best1 = stage1(model)
    h2, best2 = stage2(model)

    # curves
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, (name, h) in zip(axes, [("Stage 1 — cp7", h1), ("Stage 2 — cp4", h2)]):
        ax.plot(h["train"], label="train"); ax.plot(h["val"], label="val")
        ax.set_title(name); ax.set_xlabel("epoch"); ax.set_ylabel("MAE loss"); ax.legend()
    fig.tight_layout(); fig.savefig(MODELS_DIR / "pretrain_curve.png", dpi=120)

    results = {
        "model": "SpatioTemporalTransformer",
        "curriculum": "cp7(breadth)->cp4(depth)",
        "n_params_M": round(counts["total"] / 1e6, 2),
        "config": {
            "context_len": CONTEXT_LEN, "patch_len": PATCH_LEN,
            "d_model": D_MODEL, "n_blocks": N_BLOCKS, "ffn_dim": FFN_DIM, "n_heads": N_HEADS,
            "lr": LR, "batch_size": BATCH_SIZE, "grad_accum": GRAD_ACCUM, "amp": USE_AMP,
            "stage1": {"epochs": S1_EPOCHS, "stride": S1_STRIDE, "cp_subsample": S1_SUBSAMPLE,
                       "val_frac": S1_VAL_FRAC, "min_coverage": S1_MIN_COV},
            "stage2": {"epochs": S2_EPOCHS, "stride": S2_STRIDE, "patience": S2_PATIENCE,
                       "lr": S2_LR, "warmup": S2_WARMUP},
        },
        "stage1_best_val": float(best1), "stage1_history": h1,
        "stage2_best_val": float(best2), "stage2_history": h2,
    }
    with open(MODELS_DIR / "pretrain_results.json", "w") as f:
        json.dump(results, f, indent=2)

    log("DONE. Saved:")
    log(f"  {MODELS_DIR}/st_transformer_pretrained.pt  ← final encoder (cp4-normalised)")
    log(f"  {MODELS_DIR}/st_transformer_cp7.pt          ← stage-1 checkpoint")
    log(f"  {MODELS_DIR}/series_norm.npz, static_norm.npz, cp_norm.npz")
    log(f"  {MODELS_DIR}/pretrain_results.json, pretrain_curve.png")
    log("Next: finetune.ipynb on v1.04, then eval_fair.py vs Chronos.")


if __name__ == "__main__":
    main()
