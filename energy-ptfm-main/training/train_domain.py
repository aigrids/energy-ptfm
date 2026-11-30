"""
Generic day-ahead forecaster trainer — works for any READY domain (see domains.py).

The spatio-temporal header is target-agnostic, so the only thing that changes per
domain is the panel builder. This script picks the builder from the DOMAINS
registry, fits the same mixed_norm + RevIN + Huber recipe used for cp4, and writes
a self-contained model bundle to  models/<domain>/  that predictor.py can serve.

Usage:
    .venv/bin/python training/train_domain.py substation_load 2>&1 | tee logs/train_substation.log
    .venv/bin/python training/train_domain.py cp4_consumption           # reproduces the cp4 baseline

cp4 sources its panel from master_panel (dataset.build_panel); every other READY
domain provides its own builder in domains.py.
"""
import sys, os, math, json

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from fm.dataset import build_panel, STDataset, collate_fn, Normalizer, PerCPNormalizer
from fm.model import SpatioTemporalTransformer
from fm.domains import DOMAINS, SERIES_COLS
from fm.paths import MODELS, PROCESSED

PROCESSED_DIR = PROCESSED
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# resolução parametrizável por env (default = horário). Para 15 min:
#   CTX_LEN=1344 PRED_LEN=96 PATCH_LEN=96 TRAIN_STRIDE=48 VAL_STRIDE=24 TEST_STRIDE=96
CONTEXT_LEN = int(os.environ.get("CTX_LEN", 336))
PRED_LEN    = int(os.environ.get("PRED_LEN", 24))
PATCH_LEN   = int(os.environ.get("PATCH_LEN", 24))
D_MODEL, N_BLOCKS, FFN_DIM, N_HEADS = 512, 6, 2048, 8
EPOCHS, LR, WARMUP, PATIENCE = 60, 3e-4, 200, 8
# Corrected finetune protocol for a pretrained init: keep the encoder frozen
# (lr=0) for HEAD_WARMUP_EPOCHS while the fresh head learns, then unfreeze it at a
# discriminative LR (ENC_LR_MULT × head LR) so the high head-gradient burst does
# not wash out the pretrained features. Both are no-ops for a scratch run.
HEAD_WARMUP_EPOCHS, ENC_LR_MULT = 5, 0.1
BATCH_SIZE, GRAD_ACCUM, GRAD_CLIP, INFER_BATCH = 1, 8, 1.0, 4
TRAIN_STRIDE = int(os.environ.get("TRAIN_STRIDE", 12))
VAL_STRIDE   = int(os.environ.get("VAL_STRIDE", 6))
TEST_STRIDE  = int(os.environ.get("TEST_STRIDE", 24))
CP_SUBSAMPLE = 256          # cap spatial attention cost for large node sets (None → all)


def log(m): print(m, flush=True)


def get_splits(domain: str) -> dict:
    """Return build_panel-style splits for the domain."""
    if domain == "cp4_consumption":
        return build_panel(
            PROCESSED_DIR / "master_panel.parquet",
            train_end_str="2024-01-31 23:00:00+00:00",
            val_end_str="2023-09-30 23:00:00+00:00",
            test_start_str="2024-02-01 00:00:00+00:00",
            val_holdout_start_str="2023-02-01 00:00:00+00:00",
            val_holdout_end_str="2023-02-28 23:00:00+00:00",
        )
    cfg = DOMAINS[domain]
    if cfg.builder is None:
        raise SystemExit(f"Domain '{domain}' has no builder (status={cfg.status}): {cfg.note}")
    return cfg.builder()


def main(domain: str, init_dir: str | None = None, arch_from: str | None = None):
    if domain not in DOMAINS:
        raise SystemExit(f"Unknown domain '{domain}'. Options: {list(DOMAINS)}")
    cfg = DOMAINS[domain]
    # Architecture source: --init loads weights AND dims from a shared pretrain;
    # --arch-from copies only the dims (random init) so a scratch baseline can be
    # built at the SAME scale as the shared model — a clean apples-to-apples test.
    global CONTEXT_LEN, PATCH_LEN, D_MODEL, N_BLOCKS, FFN_DIM, N_HEADS
    init_ckpt = None
    arch_dir = init_dir or arch_from
    if arch_dir:
        pc = json.load(open(MODELS / arch_dir / "pretrain_config.json"))
        CONTEXT_LEN, PATCH_LEN = pc["context_len"], pc["patch_len"]
        D_MODEL, N_BLOCKS, FFN_DIM, N_HEADS = pc["d_model"], pc["n_blocks"], pc["ffn_dim"], pc["n_heads"]
    if init_dir:
        init_ckpt = MODELS / init_dir / "st_transformer_pretrained.pt"
        log(f"init encoder from {init_ckpt} ({D_MODEL}/{N_BLOCKS}) "
            f"| head-warmup {HEAD_WARMUP_EPOCHS} ep, enc LR ×{ENC_LR_MULT}")
    elif arch_from:
        log(f"scratch baseline at shared scale ({D_MODEL}/{N_BLOCKS}) from {arch_from}")
    n_targets = len(cfg.target_cols)
    target_idx = [SERIES_COLS.index(c) if c in SERIES_COLS else 0 for c in cfg.target_cols]
    # scratch → models/<domain>/ ; same-scale scratch → models/<domain>_scratch_big/ ;
    # shared-init → models/<domain>_<init_dir>/  (não colidem; comparáveis lado-a-lado)
    out_dir = MODELS / (f"{domain}_{init_dir}" if init_dir else
                                f"{domain}_scratch_big" if arch_from else domain)
    out_dir.mkdir(parents=True, exist_ok=True)
    log(f"=== train {domain} ({cfg.unit}, n_targets={n_targets}, idx={target_idx}) ===")

    splits = get_splits(domain)
    cp_norm, series_norm = splits["cp_norm"], splits["series_norm"]
    static_norm = splits["static_norm"]

    # mixed_norm: target (ch0) per-node, covariates (ch1+) global — same as cp4 recipe
    mixed_norm = PerCPNormalizer()
    mixed_norm.mean = cp_norm.mean.copy(); mixed_norm.std = cp_norm.std.copy()
    mixed_norm.mean[:, 1:] = series_norm.mean[1:]; mixed_norm.std[:, 1:] = series_norm.std[1:]

    train_key = "train" if "train" in splits else "train_pre"

    # cp_subsample caps spatial-attention cost during TRAINING only; val/test run on
    # all nodes so the per-node denormalisation (cs/cm) stays aligned with predictions.
    def make_ds(key, stride, subsample):
        s = splits[key]
        return STDataset(s["panel"], s["hours"], s["dows"], s["months"], s["coords"], s["static"],
                         mixed_norm, static_norm, context_len=CONTEXT_LEN, pred_len=PRED_LEN,
                         patch_len=PATCH_LEN, stride=stride, cp_subsample=subsample,
                         target_idx=target_idx)

    if "train_pre" in splits:
        from torch.utils.data import ConcatDataset
        train_ds = ConcatDataset([make_ds("train_pre", TRAIN_STRIDE, CP_SUBSAMPLE),
                                  make_ds("train_post", TRAIN_STRIDE, CP_SUBSAMPLE)])
    else:
        train_ds = make_ds("train", TRAIN_STRIDE, CP_SUBSAMPLE)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn,
                              num_workers=4, pin_memory=True, persistent_workers=True)
    val_loader  = DataLoader(make_ds("val", VAL_STRIDE, None), batch_size=INFER_BATCH, shuffle=False,
                             collate_fn=collate_fn)
    test_loader = DataLoader(make_ds("test", TEST_STRIDE, None), batch_size=INFER_BATCH, shuffle=False,
                             collate_fn=collate_fn)
    log(f"train {len(train_loader)} | val {len(val_loader)} | test {len(test_loader)} batches "
        f"| N={splits[train_key]['panel'].shape[1]}")

    model = SpatioTemporalTransformer(
        n_series_features=11, n_static_features=7, context_len=CONTEXT_LEN, patch_len=PATCH_LEN,
        pred_len=PRED_LEN,
        n_targets=n_targets, d_model=D_MODEL, n_blocks=N_BLOCKS, ffn_dim=FFN_DIM, n_heads=N_HEADS,
        head_type="attn",
    ).to(DEVICE)
    if init_ckpt is not None:
        ck = torch.load(init_ckpt, map_location=DEVICE, weights_only=True)
        missing, unexpected = model.load_state_dict(ck, strict=False)
        enc_missing = [k for k in missing if "forecast_head" not in k and "future_proj" not in k]
        assert not enc_missing, f"encoder NOT loaded (dim mismatch?): {enc_missing[:4]}"
        log(f"shared encoder loaded (reinit head only: {len([k for k in missing if 'forecast' in k])} keys)")
    log(f"params: {model.count_parameters()['total']/1e6:.2f}M")

    # RevIN on the target channel (per-node context z-score), denormalised on output
    def revin(x, eps=1e-6):
        c0 = x[:, :, :, 0]
        mu = c0.mean(2, keepdim=True); std = c0.std(2, keepdim=True).clamp(min=eps)
        x = x.clone(); x[:, :, :, 0] = (c0 - mu) / std
        return x, mu, std

    cs, cm = cp_norm.std[:, target_idx[0]], cp_norm.mean[:, target_idx[0]]

    def evaluate(loader):
        model.eval(); P, Tg, Cx = [], [], []
        with torch.no_grad():
            for batch in loader:
                x, hour, dow, month, coords, static, xf, target = [t.to(DEVICE) for t in batch]
                ctx = x[:, :, :, 0].cpu().numpy()
                x, mu, std = revin(x)
                pred = model.forward_finetune(x, hour, dow, month, coords, static, xf)
                pn = (pred*std+mu).cpu().numpy(); tn = target.cpu().numpy()
                P.append((pn*cs[None,:,None]+cm[None,:,None]).reshape(-1, PRED_LEN))
                Tg.append((tn*cs[None,:,None]+cm[None,:,None]).reshape(-1, PRED_LEN))
                Cx.append((ctx*cs[None,:,None]+cm[None,:,None]).reshape(-1, CONTEXT_LEN))
        preds, tgts, ctxs = np.concatenate(P), np.concatenate(Tg), np.concatenate(Cx)
        mae = float(np.mean(np.abs(tgts-preds)))
        naive = np.mean(np.abs(tgts - ctxs[:, -168:-168+PRED_LEN]))
        return mae, float(mae/(naive+1e-8)), preds, tgts

    criterion = nn.HuberLoss(delta=1.0)
    # Two param groups so the encoder can run at a lower (discriminative) LR and stay
    # frozen during the head-warmup. Head = forecast_head + future_proj; rest = encoder.
    is_head = lambda n: ("forecast_head" in n) or ("future_proj" in n)
    enc_params  = [p for n, p in model.named_parameters() if not is_head(n)]
    head_params = [p for n, p in model.named_parameters() if is_head(n)]
    enc_base = LR * (ENC_LR_MULT if init_ckpt is not None else 1.0)
    opt = torch.optim.AdamW([{"params": enc_params, "lr": enc_base},
                             {"params": head_params, "lr": LR}], weight_decay=1e-2)
    # sch.step() corre 1× por OPTIMIZER step (a cada GRAD_ACCUM micro-steps) → o cosine
    # tem de ser em unidades de optimizer step, senão o LR fica preso no pico.
    optim_per_ep = math.ceil(len(train_loader) / GRAD_ACCUM)
    optim_total  = max(1, optim_per_ep * EPOCHS)
    warmup_optim = max(1, WARMUP // GRAD_ACCUM)
    def cosine(s, warm, total):
        return s/warm if s < warm else max(0.0, 0.5*(1+math.cos(math.pi*(s-warm)/max(1, total-warm))))
    head_fn = lambda s: cosine(s, warmup_optim, optim_total)
    if init_ckpt is not None:
        hw = HEAD_WARMUP_EPOCHS * optim_per_ep   # encoder frozen (lr=0) until then
        enc_fn = lambda s: 0.0 if s < hw else cosine(s - hw, warmup_optim, optim_total - hw)
    else:
        enc_fn = head_fn
    sch = torch.optim.lr_scheduler.LambdaLR(opt, [enc_fn, head_fn])   # order = [enc, head]

    best, pc, hist = float("inf"), 0, []
    for ep in range(1, EPOCHS+1):
        model.train(); tot, n = 0.0, 0; opt.zero_grad()
        for step, batch in enumerate(train_loader):
            x, hour, dow, month, coords, static, xf, target = [t.to(DEVICE) for t in batch]
            x, mu, std = revin(x); target_rev = (target - mu) / std
            loss = criterion(model.forward_finetune(x, hour, dow, month, coords, static, xf), target_rev) / GRAD_ACCUM
            loss.backward()
            if (step+1) % GRAD_ACCUM == 0 or (step+1) == len(train_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
                opt.step(); sch.step(); opt.zero_grad()
            tot += loss.item()*GRAD_ACCUM; n += 1
        vmae, vmase, *_ = evaluate(val_loader)
        hist.append({"ep": ep, "train": tot/n, "val_mae": vmae, "val_mase": vmase})
        mark = ""
        if vmae < best:
            best, pc = vmae, 0; torch.save(model.state_dict(), out_dir / "st_transformer_finetuned.pt"); mark = " ← best"
        else:
            pc += 1; mark = f" (patience {pc}/{PATIENCE})"
        log(f"  ep {ep:02d}/{EPOCHS} | train={tot/n:.4f} | val_MAE={vmae:.1f} MASE={vmase:.3f} "
            f"| lr_enc={opt.param_groups[0]['lr']:.1e} lr_head={opt.param_groups[1]['lr']:.1e}{mark}")
        if pc >= PATIENCE:
            log(f"  early stop @ ep {ep}"); break

    model.load_state_dict(torch.load(out_dir / "st_transformer_finetuned.pt", map_location=DEVICE, weights_only=True))
    tmae, tmase, _, _ = evaluate(test_loader)
    log(f"TEST  MAE={tmae:.1f}  MASE={tmase:.3f}")

    series_norm.save(out_dir / "series_norm.npz")
    cp_norm.save(out_dir / "cp_norm.npz")
    static_norm.save(out_dir / "static_norm.npz")
    np.save(out_dir / "node_ids.npy", np.array(splits["cp4s"]))
    init_kind = "shared" if init_dir else "scratch_big" if arch_from else "scratch"
    json.dump({"domain": domain, "unit": cfg.unit, "n_targets": n_targets,
               "target_cols": cfg.target_cols, "context_len": CONTEXT_LEN, "pred_len": PRED_LEN,
               "patch_len": PATCH_LEN, "d_model": D_MODEL, "n_blocks": N_BLOCKS,
               "init": init_kind, "init_dir": init_dir, "arch_from": arch_from,
               "head_warmup_epochs": HEAD_WARMUP_EPOCHS if init_dir else 0,
               "enc_lr_mult": ENC_LR_MULT if init_dir else 1.0,
               "test_mae": tmae, "test_mase": tmase, "best_val_mae": best, "history": hist},
              open(out_dir / "train_results.json", "w"), indent=2)
    log(f"DONE → {out_dir}/")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Day-ahead trainer for any READY domain.")
    ap.add_argument("domain", nargs="?", default="substation_load")
    ap.add_argument("--init", metavar="DIR", default=None,
                    help="load encoder weights + dims from models/DIR (corrected finetune protocol)")
    ap.add_argument("--arch-from", metavar="DIR", default=None,
                    help="copy only dims from models/DIR, random init (same-scale scratch baseline)")
    # back-compat: a bare 2nd positional is treated as --init DIR
    if len(sys.argv) > 2 and not sys.argv[2].startswith("-"):
        sys.argv[2:3] = ["--init", sys.argv[2]]
    a = ap.parse_args()
    if a.init and a.arch_from:
        raise SystemExit("--init and --arch-from are mutually exclusive")
    main(a.domain, init_dir=a.init, arch_from=a.arch_from)
