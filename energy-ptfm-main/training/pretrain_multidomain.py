"""
Fase B — pré-treino MAE de um encoder PARTILHADO (V-medium ~80M) sobre todos os
domínios de uma vez. Depois, train_domain.py --init shared_v2 afina um head por
domínio sobre este encoder (ver baselines da Fase A em [[multi-domain-forecast-header]]).

Receita SOTA (Chronos/Moirai/TimesFM-style):
  - mistura multi-corpus com amostragem PONDERADA (∝ √nº de janelas) entre domínios,
    para o cp7 (56k séries) não engolir a diversidade;
  - normalização per-nó scale-free (z-score por nó no canal-alvo) → o encoder aprende
    FORMA, não escala, apesar das unidades diferirem ~1000× (kWh vs MWh);
  - objetivo = reconstrução de patches mascarados (MAE), igual ao pré-treino validado.

Não funde painéis nem alinha tempo: cada batch vem de UM domínio; a atenção espacial
opera sobre o conjunto de nós desse batch (set-attention, permutation-invariant) —
a mesma propriedade já usada no cp7.

Run:
    nohup .venv/bin/python training/pretrain_multidomain.py > logs/pretrain_shared.log 2>&1 &
"""
import math, json, time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from fm.dataset import (build_panel, STDataset, collate_fn, Normalizer, PerCPNormalizer,
                     build_cp7_pretrain_panel)
from fm.domains import build_substation_panel, build_ev_panel, build_national_panel
from fm.model import SpatioTemporalTransformer
from fm.paths import CTT, MODELS, PROCESSED

POSTAL    = CTT / "pt_postal_codes.parquet"
import os
from fm.domains import DOMAINS
RES15     = os.environ.get("RES15") == "1"   # pré-treino a 15 min (subestações + nacionais)
OUT       = Path(os.environ.get("OUT_DIR", MODELS / ("shared_v2_15m" if RES15 else "shared_v2")))
OUT.mkdir(parents=True, exist_ok=True)
DEVICE    = "cuda" if torch.cuda.is_available() else "cpu"

CONTEXT_LEN = int(os.environ.get("CTX_LEN", 1344 if RES15 else 336))
PRED_LEN    = int(os.environ.get("PRED_LEN", 96 if RES15 else 24))
PATCH_LEN   = int(os.environ.get("PATCH_LEN", 96 if RES15 else 24))
D_MODEL, N_BLOCKS, FFN_DIM, N_HEADS = 640, 8, 2560, 8     # V-medium ~80M
STEPS, WARMUP, LR = int(os.environ.get("STEPS", 20000)), 500, 3e-4
GRAD_ACCUM, GRAD_CLIP, CP_SUB = 8, 1.0, 256
LOG_EVERY, SAVE_EVERY = 100, 1000
USE_AMP = (DEVICE == "cuda")


def log(m): print(m, flush=True)


def mixed_norm_from(split):
    """Per-node target (ch0) + global covariates — scale-free target, like finetune."""
    if "cp_norm" in split:
        cp, sr = split["cp_norm"], split["series_norm"]
        mn = PerCPNormalizer(); mn.mean = cp.mean.copy(); mn.std = cp.std.copy()
        mn.mean[:, 1:] = sr.mean[1:]; mn.std[:, 1:] = sr.std[1:]
        return mn
    return split["series_norm"]   # cp7 panel: ch0 already per-cp7 z-scored


def build_datasets():
    """Build the TRAIN split of every domain as a pretrain STDataset (stride per domain)."""
    specs = {}   # name -> (split_dict, stride, cp_subsample)
    log("a construir painéis...")

    if RES15:
        # corpus 15-min: subestações + nacionais (os que têm dados nativos a 15 min)
        for name, stride, sub in [("substation_load_15m", 48, None),
                                  ("national_wind_15m", 24, None),
                                  ("national_pv_15m", 24, None),
                                  ("national_hydro_15m", 24, None),
                                  ("national_cons_total_15m", 24, None)]:
            d = DOMAINS[name].builder()
            specs[name] = (d["train"] | {"series_norm": d["series_norm"], "cp_norm": d["cp_norm"],
                                         "static_norm": d["static_norm"]}, stride, sub)
        datasets = {}
        for name, (s, stride, sub_k) in specs.items():
            mn = mixed_norm_from(s)
            ds = STDataset(s["panel"], s["hours"], s["dows"], s["months"], s["coords"], s["static"],
                           mn, s["static_norm"], context_len=CONTEXT_LEN, pred_len=PRED_LEN,
                           patch_len=PATCH_LEN, stride=stride, cp_subsample=sub_k)
            if len(ds) > 0:
                datasets[name] = ds
                log(f"  {name:<24} N={s['panel'].shape[1]:>4}  janelas={len(ds):>5}")
        return datasets

    cp4 = build_panel(PROCESSED / "master_panel.parquet",
                      "2024-01-31 23:00:00+00:00", "2024-01-31 23:00:00+00:00",
                      "2099-01-01 00:00:00+00:00")
    specs["cp4"] = (cp4["train"] | {"series_norm": cp4["series_norm"], "cp_norm": cp4["cp_norm"],
                                    "static_norm": cp4["static_norm"]}, 12, None)

    sub = build_substation_panel()
    specs["substation"] = (sub["train"] | {"series_norm": sub["series_norm"], "cp_norm": sub["cp_norm"],
                                           "static_norm": sub["static_norm"]}, 12, None)

    ev = build_ev_panel()
    specs["ev"] = (ev["train"] | {"series_norm": ev["series_norm"], "cp_norm": ev["cp_norm"],
                                  "static_norm": ev["static_norm"]}, 12, None)

    for src in ["nat_inj_photovoltaics", "nat_inj_wind", "nat_inj_hydro"]:
        d = build_national_panel(src)
        specs[src] = (d["train"] | {"series_norm": d["series_norm"], "cp_norm": d["cp_norm"],
                                    "static_norm": d["static_norm"]}, 6, None)

    cp7 = build_cp7_pretrain_panel(PROCESSED / "hourly_consumption_cp7.parquet",
                                   PROCESSED / "master_panel.parquet", POSTAL, min_coverage=0.90)
    specs["cp7"] = (cp7["train"] | {"series_norm": cp7["series_norm"], "static_norm": cp7["static_norm"]},
                    1, CP_SUB)   # breadth: stride 1, subsample 256 of 56k nodes

    datasets = {}
    for name, (s, stride, sub_k) in specs.items():
        mn = mixed_norm_from(s)
        ds = STDataset(s["panel"], s["hours"], s["dows"], s["months"], s["coords"], s["static"],
                       mn, s["static_norm"], context_len=CONTEXT_LEN, pred_len=PRED_LEN,
                       patch_len=PATCH_LEN, stride=stride, cp_subsample=sub_k)
        if len(ds) > 0:
            datasets[name] = ds
            log(f"  {name:<22} N={s['panel'].shape[1]:>6}  janelas={len(ds):>5}")
    return datasets


def main():
    datasets = build_datasets()
    names = list(datasets)
    # SOTA: peso ∝ √(nº janelas × nós efetivos). Incluir os nós evita que séries
    # N=1 (nacionais) dominem só por terem muitas horas, e dá ao cp7 (56k nós) o
    # peso de breadth que merece. Nós efetivos = min(N, cp_subsample).
    def info(ds):
        N = ds.panel.shape[1]
        eff = min(N, ds.cp_subsample) if ds.cp_subsample else N
        return len(ds) * eff
    weights = np.array([math.sqrt(info(datasets[n])) for n in names], dtype=np.float64)
    weights /= weights.sum()
    log("pesos de amostragem: " + ", ".join(f"{n}={w:.2f}" for n, w in zip(names, weights)))

    loaders = {n: DataLoader(datasets[n], batch_size=1, shuffle=True, collate_fn=collate_fn,
                             num_workers=2, persistent_workers=True) for n in names}
    iters = {n: iter(loaders[n]) for n in names}

    def next_batch(n):
        try:
            return next(iters[n])
        except StopIteration:
            iters[n] = iter(loaders[n]); return next(iters[n])

    model = SpatioTemporalTransformer(
        n_series_features=11, n_static_features=7, context_len=CONTEXT_LEN, patch_len=PATCH_LEN,
        pred_len=PRED_LEN,
        d_model=D_MODEL, n_blocks=N_BLOCKS, ffn_dim=FFN_DIM, n_heads=N_HEADS,
    ).to(DEVICE)
    log(f"V-medium params: {model.count_parameters()['total']/1e6:.1f}M | device={DEVICE}")

    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-2)
    # sch.step() corre 1× por OPTIMIZER step (a cada GRAD_ACCUM micro-steps), não por
    # micro-step → o cosine tem de ser em unidades de optimizer step, senão o LR não decai.
    optim_total  = max(1, STEPS // GRAD_ACCUM)
    warmup_optim = max(1, WARMUP // GRAD_ACCUM)
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s:
        s/warmup_optim if s < warmup_optim else
        max(0.0, 0.5*(1+math.cos(math.pi*(s-warmup_optim)/max(1, optim_total-warmup_optim)))))
    scaler = torch.cuda.amp.GradScaler(enabled=USE_AMP)
    rng = np.random.default_rng(0)

    model.train(); opt.zero_grad()
    run, rn, t0, best = 0.0, 0, time.time(), float("inf")
    for step in range(1, STEPS + 1):
        n = names[rng.choice(len(names), p=weights)]
        x, hour, dow, month, coords, static, _, _ = [t.to(DEVICE) for t in next_batch(n)]
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=USE_AMP):
            loss, _, _ = model.forward_pretrain(x, hour, dow, month, coords, static)
            loss = loss / GRAD_ACCUM
        scaler.scale(loss).backward()
        if step % GRAD_ACCUM == 0:
            scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            scaler.step(opt); scaler.update(); sch.step(); opt.zero_grad()
        run += loss.item()*GRAD_ACCUM; rn += 1
        if step % LOG_EVERY == 0:
            avg = run/rn
            log(f"step {step:>6}/{STEPS} | loss={avg:.4f} | lr={opt.param_groups[0]['lr']:.1e} | {rn/(time.time()-t0):.1f} it/s")
            run, rn, t0 = 0.0, 0, time.time()
        if step % SAVE_EVERY == 0:
            torch.save(model.state_dict(), OUT / "st_transformer_pretrained.pt")

    torch.save(model.state_dict(), OUT / "st_transformer_pretrained.pt")
    json.dump({"context_len": CONTEXT_LEN, "pred_len": PRED_LEN, "patch_len": PATCH_LEN,
               "d_model": D_MODEL, "n_blocks": N_BLOCKS, "ffn_dim": FFN_DIM, "n_heads": N_HEADS,
               "steps": STEPS, "domains": names},
              open(OUT / "pretrain_config.json", "w"), indent=2)
    log(f"DONE → {OUT}/st_transformer_pretrained.pt")


if __name__ == "__main__":
    main()
