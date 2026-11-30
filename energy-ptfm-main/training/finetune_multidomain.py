"""
Fase C — finetune SUPERVISIONADO multi-domínio: produz UM ÚNICO checkpoint
foundational que faz day-ahead forecast sobre TODOS os domínios servíveis
(cp4, subestações, VE, PV/eólica/hídrica nacionais), em vez de N modelos
finetuned separados. É o desenho SOTA (Chronos/Moirai/TimesFM-style): um corpo,
um head, zero-shot entre séries.

Receita:
  - init do encoder a partir do pré-treino partilhado models/shared_v2 (Fase B);
  - mistura multi-corpus com amostragem ponderada (√janelas×nós, com piso para os
    domínios N=1 não morrerem à fome) — UM domínio por batch (set-attention);
  - alvo sempre no canal 0 → n_targets=1 serve todos; RevIN per-contexto + denorm
    per-nó (cp_norm) trata as escalas díspares (kWh vs MWh);
  - PROTOCOLO CORRIGIDO p/ não lavar o pré-treino: head-warmup (encoder congelado,
    lr=0) durante HEAD_WARMUP_STEPS, depois encoder a LR discriminativo (×ENC_LR_MULT).

Grava UM bundle em models/fm_v1/:
  st_transformer_finetuned.pt   — o único checkpoint
  config.json                   — dims + meta por domínio (unit, n_nodes, pred_len)
  norms/<domínio>/{cp,series,static}_norm.npz, node_ids.npy  — para denorm no serving

Run (tmux):
    .venv/bin/python training/finetune_multidomain.py 2>&1 | tee logs/finetune_fm.log
    # smoke rápido em CPU/GPU:  ... finetune_multidomain.py --smoke
"""
import sys, math, json, time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, ConcatDataset

from fm.dataset import build_panel, STDataset, collate_fn, Normalizer, PerCPNormalizer
from fm.model import SpatioTemporalTransformer
from fm.domains import DOMAINS
from fm.paths import MODELS, PROCESSED

import os
RES15     = os.environ.get("RES15") == "1"      # FM único a 15 min (subestações + nacionais)
INIT_DIR  = Path(os.environ.get("INIT_DIR", MODELS / ("shared_v2_15m" if RES15 else "shared_v2")))
OUT       = Path(os.environ.get("OUT_DIR", MODELS / ("fm_15m" if RES15 else "fm_moe")))
# Mixture-of-Experts no encoder: capacidade p/ um só checkpoint servir muitos
# domínios SEM negative transfer (o denso fm_v2 regrediu). N_EXPERTS=0 → denso.
# (15 min: denso por defeito, a mimetizar o melhor recipe horário = fm_v1.)
N_EXPERTS = int(os.environ.get("N_EXPERTS", 0 if RES15 else 4))
TOP_K, AUX_WEIGHT = 2, 0.01
DEVICE    = "cuda" if torch.cuda.is_available() else "cpu"

CONTEXT_LEN = int(os.environ.get("CTX_LEN", 1344 if RES15 else 336))
PRED_LEN    = int(os.environ.get("PRED_LEN", 96 if RES15 else 24))
PATCH_LEN   = int(os.environ.get("PATCH_LEN", 96 if RES15 else 24))
# Run longo (~4-5h): o checkpoint único só iguala os dedicados com treino a sério.
# O run curto (24k) subtreinou o cp4 → regrediu vs v1.00 (MASE 1.20 vs 0.86).
STEPS, WARMUP, LR = int(os.environ.get("STEPS", 200000)), 1000, 2e-4   # micro-steps; LR pico do head
STEPS_RESUME = 130000                           # steps adicionais ao retomar (--resume)
GRAD_ACCUM, GRAD_CLIP = 8, 1.0
HEAD_WARMUP_STEPS, ENC_LR_MULT = 4000, 0.1      # encoder congelado→ depois LR×0.1
# Contextos quase-constantes (ex. PV de noite) dão std≈0 no RevIN → target_rev
# explode (loss a milhares). Limitar o alvo normalizado a ±CLAMP_REV (~impossível
# para séries bem-comportadas) corta esses spikes sem distorcer os domínios normais.
CLAMP_REV = 10.0
# Dropout do HISTÓRICO do alvo: em parte dos batches esconde-se o canal-0 do contexto
# → o modelo não se pode apoiar no autoregressivo e é obrigado a usar as covariáveis
# (afia sol→PV, temp→consumo). Só no recipe 15-min (RES15); 0 no horário (intacto).
HIST_DROPOUT = float(os.environ.get("HIST_DROPOUT", 0.35 if RES15 else 0.0))
EVAL_EVERY = 10000                              # micro-steps
USE_AMP = (DEVICE == "cuda")
# domínios servíveis (cp7 fica só no pré-treino de breadth, não tem day-ahead).
# Headers nacionais REDUNDANTES (somas exatas de outros) ficam de fora — deriváveis
# por soma, não acrescentam informação ao treino:
#   national_cons_total  = low+medium+high+very   (somar os tiers)
#   national_prod_total  = market+special
#   national_distribution≈ pv+wind+hydro+cogen+other
# Continuam registados em domains.py → reativar é só voltar a listá-los aqui.
if RES15:
    # FM único a 15 min: só os domínios com dados nativos a 15 min.
    FIT_DOMAINS = [
        "substation_load_15m",
        "national_wind_15m", "national_pv_15m", "national_hydro_15m",
        "national_cons_total_15m",
    ]
else:
    FIT_DOMAINS = [
        "cp4_consumption", "substation_load", "ev_consumption",
        # injeção renovável (já existiam)
        "national_pv", "national_wind", "national_hydro",
        # consumo nacional por nível de tensão (os 4 tiers → total é a soma)
        "national_cons_low", "national_cons_medium", "national_cons_high", "national_cons_very",
        # produção nacional: regimes + injeções não-redundantes
        "national_prod_market", "national_prod_special",
        "national_cogeneration", "national_other",
    ]
# Pesos de amostragem por FÓRMULA (temperature/power sampling — receita SOTA), em vez
# de pesos à mão (que regrediram no fm_v2):
#     peso_d  ∝  (n_janelas_d × n_nós_efetivos_d) ** α     → floor → normalizar
# α comprime a diferença grande↔pequeno (α=1 proporcional, α=0 uniforme, α=0.5=√, o
# que deu o melhor checkpoint fm_v1). Multiplicar pelos NÓS impede os nacionais N=1 de
# dominarem só por terem muitas horas. O FLOOR garante que cada N=1 não morre à fome —
# adaptação ao nosso nº pequeno de domínios (Moirai usa CAP no lado grande porque tem
# centenas de sub-datasets; nós temos 14 e o problema é o lado pequeno).
SAMPLE_ALPHA = 0.5      # expoente (=√). Varrer 0.3/0.5/0.7 aqui se necessário.
SAMPLE_FLOOR = 0.01     # prob. mínima de amostragem por domínio (após normalizar)


def log(m): print(m, flush=True)


def get_splits(domain: str) -> dict:
    if domain == "cp4_consumption":
        return build_panel(PROCESSED / "master_panel.parquet",
                           train_end_str="2024-01-31 23:00:00+00:00",
                           val_end_str="2023-09-30 23:00:00+00:00",
                           test_start_str="2024-02-01 00:00:00+00:00",
                           val_holdout_start_str="2023-02-01 00:00:00+00:00",
                           val_holdout_end_str="2023-02-28 23:00:00+00:00")
    return DOMAINS[domain].builder()


def mixed_norm_from(split):
    """target ch0 per-nó + covariáveis globais — igual à receita do finetune por-domínio."""
    cp, sr = split["cp_norm"], split["series_norm"]
    mn = PerCPNormalizer(); mn.mean = cp.mean.copy(); mn.std = cp.std.copy()
    mn.mean[:, 1:] = sr.mean[1:]; mn.std[:, 1:] = sr.std[1:]
    return mn


def make_ds(s, mn, static_norm, stride, sub):
    return STDataset(s["panel"], s["hours"], s["dows"], s["months"], s["coords"], s["static"],
                     mn, static_norm, context_len=CONTEXT_LEN, pred_len=PRED_LEN,
                     patch_len=PATCH_LEN, stride=stride, cp_subsample=sub, target_idx=[0])


def revin(x, eps=1e-6):
    c0 = x[:, :, :, 0]
    mu = c0.mean(2, keepdim=True); std = c0.std(2, keepdim=True).clamp(min=eps)
    x = x.clone(); x[:, :, :, 0] = (c0 - mu) / std
    return x, mu, std


def build_domains():
    """Para cada domínio: datasets train/val/test + normalizers + cs/cm para denorm."""
    D = {}
    for name in FIT_DOMAINS:
        s = get_splits(name)
        mn = mixed_norm_from(s)
        sn = s["static_norm"]            # static_norm vive no topo dos splits, não no sub-split
        # stride: nacionais (N=1, muitas horas) mais denso; resto como o por-domínio
        tr_stride = 6 if name.startswith("national") else 12
        if "train_pre" in s:
            train_ds = ConcatDataset([make_ds(s["train_pre"], mn, sn, tr_stride, None),
                                      make_ds(s["train_post"], mn, sn, tr_stride, None)])
        else:
            train_ds = make_ds(s["train"], mn, sn, tr_stride, None)
        val_ds  = make_ds(s["val"],  mn, sn, 6, None)
        test_ds = make_ds(s["test"], mn, sn, 24, None)
        if len(train_ds) == 0 or len(val_ds) == 0:
            log(f"  {name:<18} SKIP (train={len(train_ds)} val={len(val_ds)})"); continue
        D[name] = dict(
            train=train_ds, val=val_ds, test=test_ds, mixed_norm=mn,
            cp_norm=s["cp_norm"], series_norm=s["series_norm"], static_norm=s["static_norm"],
            node_ids=s["cp4s"], unit=DOMAINS[name].unit if name in DOMAINS else "kWh",
            cs=s["cp_norm"].std[:, 0].copy(), cm=s["cp_norm"].mean[:, 0].copy(),
            n_nodes=s["train"]["panel"].shape[1] if "train" in s else s["train_pre"]["panel"].shape[1],
        )
        log(f"  {name:<18} N={D[name]['n_nodes']:>5} | train={len(train_ds)} val={len(val_ds)} test={len(test_ds)}")
    return D


def evaluate(model, loader, cs, cm):
    model.eval(); P, Tg, Cx = [], [], []
    with torch.no_grad():
        for batch in loader:
            x, hour, dow, month, coords, static, xf, target = [t.to(DEVICE) for t in batch]
            ctx = x[:, :, :, 0].cpu().numpy()
            x, mu, std = revin(x)
            pred = model.forward_finetune(x, hour, dow, month, coords, static, xf)
            pn = (pred * std + mu).cpu().numpy(); tn = target.cpu().numpy()
            P.append((pn * cs[None, :, None] + cm[None, :, None]).reshape(-1, PRED_LEN))
            Tg.append((tn * cs[None, :, None] + cm[None, :, None]).reshape(-1, PRED_LEN))
            Cx.append((ctx * cs[None, :, None] + cm[None, :, None]).reshape(-1, CONTEXT_LEN))
    preds, tgts, ctxs = np.concatenate(P), np.concatenate(Tg), np.concatenate(Cx)
    mae = float(np.mean(np.abs(tgts - preds)))
    _season = 672 if RES15 else 168          # naïve sazonal semanal (672 = 168h a 15 min)
    naive = np.mean(np.abs(tgts - ctxs[:, -_season:-_season + PRED_LEN]))
    return mae, float(mae / (naive + 1e-8))


def main(smoke=False, resume=False):
    global STEPS, EVAL_EVERY, HEAD_WARMUP_STEPS
    if smoke:
        STEPS, EVAL_EVERY, HEAD_WARMUP_STEPS = 40, 20, 16
    # resume: continuar a partir do checkpoint parcial em OUT (encoder já aquecido →
    # head-warmup 0). Faz mais STEPS_RESUME steps com decay fresco do LR.
    resume_ckpt = OUT / "st_transformer_finetuned.pt"
    do_resume = resume and resume_ckpt.exists()
    if do_resume:
        STEPS, HEAD_WARMUP_STEPS = STEPS_RESUME, 0
    OUT.mkdir(parents=True, exist_ok=True)
    log("a construir domínios...")
    D = build_domains()
    names = list(D)

    # pesos por fórmula: (janelas × nós_efetivos)^α → floor → normalizar.
    # nós_efetivos = nº de nós do painel de treino (cp_subsample=None aqui → = N).
    sizes   = np.array([len(D[n]["train"]) * D[n]["n_nodes"] for n in names], dtype=np.float64)
    weights = sizes ** SAMPLE_ALPHA
    weights /= weights.sum()
    weights  = np.maximum(weights, SAMPLE_FLOOR)        # piso por domínio (N=1 não morre)
    weights /= weights.sum()                            # renormalizar após o piso
    log(f"pesos (α={SAMPLE_ALPHA}, floor={SAMPLE_FLOOR}): "
        + ", ".join(f"{n}={w:.3f}" for n, w in zip(names, weights)))

    loaders = {n: DataLoader(D[n]["train"], batch_size=1, shuffle=True, collate_fn=collate_fn,
                             num_workers=2, persistent_workers=True) for n in names}
    val_loaders = {n: DataLoader(D[n]["val"], batch_size=4, shuffle=False, collate_fn=collate_fn)
                   for n in names}
    iters = {n: iter(loaders[n]) for n in names}

    def next_batch(n):
        try:
            return next(iters[n])
        except StopIteration:
            iters[n] = iter(loaders[n]); return next(iters[n])

    pc = json.load(open(INIT_DIR / "pretrain_config.json"))
    model = SpatioTemporalTransformer(
        n_series_features=11, n_static_features=7, context_len=pc["context_len"],
        patch_len=pc["patch_len"], pred_len=pc.get("pred_len", PRED_LEN),
        n_targets=1, d_model=pc["d_model"], n_blocks=pc["n_blocks"],
        ffn_dim=pc["ffn_dim"], n_heads=pc["n_heads"], head_type="attn",
        n_experts=N_EXPERTS, top_k=TOP_K).to(DEVICE)
    src = resume_ckpt if do_resume else (INIT_DIR / "st_transformer_pretrained.pt")
    ck = torch.load(src, map_location=DEVICE, weights_only=True)
    if do_resume or not N_EXPERTS:
        missing, _ = model.load_state_dict(ck, strict=False)        # ckpt já tem a forma certa
        enc_missing = [k for k in missing if "forecast_head" not in k and "future_proj" not in k]
        assert not enc_missing, f"encoder NÃO carregado: {enc_missing[:4]}"
    else:
        enc_missing = model.upcycle_dense_(ck)                      # denso shared_v2 → MoE (replica FFN p/ experts)
        assert not enc_missing, f"upcycle incompleto: {enc_missing[:4]}"
    log(f"{'RESUME de ' + str(src) if do_resume else ('upcycle MoE E=' + str(N_EXPERTS) + ' de ' + str(INIT_DIR))} "
        f"| {STEPS} steps | params: {model.count_parameters()['total']/1e6:.1f}M "
        f"| head-warmup {HEAD_WARMUP_STEPS} steps, enc LR ×{ENC_LR_MULT}")

    # router MoE é fresco (como o head) → LR cheio; experts (upcycled) e attn → enc LR
    is_head = lambda k: ("forecast_head" in k) or ("future_proj" in k) or (".ff.router." in k)
    enc_params  = [p for k, p in model.named_parameters() if not is_head(k)]
    head_params = [p for k, p in model.named_parameters() if is_head(k)]
    opt = torch.optim.AdamW([{"params": enc_params, "lr": LR * ENC_LR_MULT},
                             {"params": head_params, "lr": LR}], weight_decay=1e-2)
    optim_total = max(1, STEPS // GRAD_ACCUM)
    warmup_o    = max(1, WARMUP // GRAD_ACCUM)
    hw_o        = HEAD_WARMUP_STEPS // GRAD_ACCUM
    def cosine(s, warm, total):
        return s / warm if s < warm else max(0.0, 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    head_fn = lambda s: cosine(s, warmup_o, optim_total)
    enc_fn  = lambda s: 0.0 if s < hw_o else cosine(s - hw_o, warmup_o, optim_total - hw_o)
    sch = torch.optim.lr_scheduler.LambdaLR(opt, [enc_fn, head_fn])
    scaler = torch.cuda.amp.GradScaler(enabled=USE_AMP)
    criterion = nn.HuberLoss(delta=1.0)
    rng = np.random.default_rng(0)

    def run_eval():
        per = {n: evaluate(model, val_loaders[n], D[n]["cs"], D[n]["cm"]) for n in names}
        # selecção do melhor checkpoint = MASE média PONDERADA pelos pesos de amostragem
        # (alinha a escolha com as prioridades: o cp4 conta mais que um nacional N=1)
        macro = float(sum(w * per[n][1] for n, w in zip(names, weights)))
        return macro, per

    # ao retomar, semear o `best` com o desempenho do checkpoint carregado para
    # NÃO o sobrescrever com um eval pior do início do run retomado
    best = float("inf")
    if do_resume:
        best, _ = run_eval(); model.train()
        log(f"RESUME baseline macro_MASE={best:.4f} (só grava se melhorar)")
    run, rn, t0 = 0.0, 0, time.time()
    for step in range(1, STEPS + 1):
        n = names[rng.choice(len(names), p=weights)]
        x, hour, dow, month, coords, static, xf, target = [t.to(DEVICE) for t in next_batch(n)]
        x, mu, std = revin(x); target_rev = ((target - mu) / std).clamp(-CLAMP_REV, CLAMP_REV)
        if HIST_DROPOUT and torch.rand(1).item() < HIST_DROPOUT:
            x = x.clone(); x[:, :, :, 0] = 0.0           # esconde histórico do alvo → força covariáveis
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=USE_AMP):
            pred = model.forward_finetune(x, hour, dow, month, coords, static, xf)
            loss = criterion(pred, target_rev)
            if N_EXPERTS:
                loss = loss + AUX_WEIGHT * model.moe_aux_loss()    # balanceamento de carga dos experts
            loss = loss / GRAD_ACCUM
        scaler.scale(loss).backward()
        if step % GRAD_ACCUM == 0:
            scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            scaler.step(opt); scaler.update(); sch.step(); opt.zero_grad()
        run += loss.item() * GRAD_ACCUM; rn += 1
        if step % 100 == 0:
            log(f"step {step:>6}/{STEPS} | loss={run/rn:.4f} "
                f"| lr_enc={opt.param_groups[0]['lr']:.1e} lr_head={opt.param_groups[1]['lr']:.1e} "
                f"| {rn/(time.time()-t0):.1f} it/s")
            run, rn, t0 = 0.0, 0, time.time()
        if step % EVAL_EVERY == 0 or step == STEPS:
            macro, per = run_eval()
            tag = " ".join(f"{k}={v[1]:.3f}" for k, v in per.items())
            mark = ""
            if macro < best:
                best = macro; torch.save(model.state_dict(), OUT / "st_transformer_finetuned.pt"); mark = " ← best"
            log(f"  [eval @ {step}] macro_MASE={macro:.4f}{mark} | {tag}")
            model.train(); t0 = time.time()

    # TEST com o melhor checkpoint
    model.load_state_dict(torch.load(OUT / "st_transformer_finetuned.pt", map_location=DEVICE, weights_only=True))
    test = {}
    for n in names:
        tl = DataLoader(D[n]["test"], batch_size=4, shuffle=False, collate_fn=collate_fn)
        mae, mase = evaluate(model, tl, D[n]["cs"], D[n]["cm"])
        test[n] = {"test_mae": mae, "test_mase": mase, "unit": D[n]["unit"], "n_nodes": D[n]["n_nodes"]}
        log(f"TEST {n:<18} MAE={mae:.1f} MASE={mase:.3f} ({D[n]['unit']})")

    # bundle único + normalizers por domínio
    (OUT / "norms").mkdir(exist_ok=True)
    for n in names:
        nd = OUT / "norms" / n; nd.mkdir(parents=True, exist_ok=True)
        D[n]["cp_norm"].save(nd / "cp_norm.npz")
        D[n]["series_norm"].save(nd / "series_norm.npz")
        D[n]["static_norm"].save(nd / "static_norm.npz")
        np.save(nd / "node_ids.npy", np.array(D[n]["node_ids"]))
    json.dump({"context_len": pc["context_len"], "pred_len": PRED_LEN, "patch_len": pc["patch_len"],
               "d_model": pc["d_model"], "n_blocks": pc["n_blocks"],
               "ffn_dim": pc["ffn_dim"], "n_heads": pc["n_heads"], "n_targets": 1,
               "n_experts": N_EXPERTS, "top_k": TOP_K,
               "init_dir": INIT_DIR.name, "head_warmup_steps": HEAD_WARMUP_STEPS,
               "enc_lr_mult": ENC_LR_MULT, "best_macro_mase": best,
               "domains": {n: {"unit": D[n]["unit"], "n_nodes": D[n]["n_nodes"],
                               "test_mae": test[n]["test_mae"], "test_mase": test[n]["test_mase"]}
                           for n in names}},
              open(OUT / "config.json", "w"), indent=2)
    log(f"DONE → {OUT}/  (1 checkpoint, {len(names)} domínios, macro_MASE={best:.4f})")


if __name__ == "__main__":
    main(smoke="--smoke" in sys.argv, resume="--resume" in sys.argv)
