"""
eval_openstef_vs_fm.py — comparação JUSTA do nosso Foundational Model com as duas
abordagens do OpenSTEF (LF Energy) para previsão de carga na rede day-ahead:

  1) Seasonal naive (lag-168h)          — referência / denominador do MASE
  2) OpenSTEF-XGB  (réplica fiel)       — pipeline default do OpenSTEF <=3.x:
        XGBoost quantile por-alvo com o feature-set do OpenSTEF
        (lags >=24h, rolling stats, calendário + feriados PT, meteo prevista, preço)
  3) Chronos-2  (zero-shot)             — o foundation model integrado no OpenSTEF 4.0
        (`openstef-foundation-models`, checkpoints `OpenSTEF/chronos-2-onnx`).
        Duas variantes: univariado e informado-por-covariáveis (meteo+preço).
  4) O NOSSO FM  (FMPredictor, models/fm_v1)

Régua única (estilo eval_fair.py):
  - MESMAS origens de previsão (00:00 UTC diários na janela de teste)
  - MESMA série-alvo limpa (o painel do FMPredictor) para alvo, contexto, lags e naive
  - MESMAS covariáveis meteo/preço para todos (as colunas do painel)
  - MESMO denominador de MASE = MAE do seasonal naive (lag-168h) no pool comum
  - MESMO pool de avaliação (origens x nós x horizontes, mascarado a finito & y>0)

Horizonte = 24h (pred_len do nosso FM). O OpenSTEF anuncia 48h; XGB e Chronos-2
conseguem 48h, o nosso FM não — por isso fixa-se 24h para ser apples-to-apples.

Correr:
    .venv/bin/python evaluation/eval_openstef_vs_fm.py                 # smoke (rápido)
    .venv/bin/python evaluation/eval_openstef_vs_fm.py --test-days 45 --max-nodes 390   # completo
"""
import argparse, json, sys, time, warnings
from pathlib import Path

warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd

from fm.dataset import SERIES_COLS, STATIC_COLS          # noqa: E402
from fm.predictor_fm import FMPredictor, FORECAST_EXTEND  # noqa: E402
from fm.paths import RESULTS                               # noqa: E402

WEATHER_COLS = SERIES_COLS[1:10]                      # t2m..wind_speed
PRICE_COL    = SERIES_COLS[10]                        # price_eur_mwh
PRED_LEN     = 24
NAIVE_LAG    = 168
LAGS_H       = [24, 48, 72, 96, 120, 144, 168, 336, 504]
MAX_LAG      = max(LAGS_H)
QLEVELS      = [0.1, 0.5, 0.9]
CHRONOS_CTX  = 480


# ───────────────────────── métricas ──────────────────────────────────────────
def _mask(p, a):
    m = np.isfinite(p) & np.isfinite(a) & (a > 0)
    return p[m], a[m]


def point_metrics(pred, targ, naive_mae):
    p, a = _mask(pred, targ)
    mae  = np.mean(np.abs(p - a))
    rmse = np.sqrt(np.mean((p - a) ** 2))
    smap = np.mean(2 * np.abs(p - a) / (np.abs(p) + np.abs(a) + 1e-8)) * 100
    return dict(MAE=mae, RMSE=rmse, sMAPE=smap, MASE=mae / (naive_mae + 1e-8),
                bias=np.mean(p - a))


def pinball(pred_q, targ, qlevels):
    """pred_q: [..., n_q] alinhado com qlevels. Devolve pinball médio (todas as qs)."""
    out = []
    for i, q in enumerate(qlevels):
        p, a = _mask(pred_q[..., i], targ)
        d = a - p
        out.append(np.mean(np.maximum(q * d, (q - 1) * d)))
    return float(np.mean(out)), {q: float(v) for q, v in zip(qlevels, out)}


# ───────────────────────── OpenSTEF-XGB (réplica) ────────────────────────────
def build_features(idx_t, idx_n, Y, W, P, roll, cal, node_feat):
    """Design matrix p/ pares (t, n) — feature-set estilo OpenSTEF (tudo disponível a >=24h)."""
    cols = {}
    for L in LAGS_H:
        cols[f"lag_{L}h"] = Y[idx_t - L, idx_n]
    for k in roll:                                   # rolling stats sobre histórico >=24h
        cols[k] = roll[k][idx_t, idx_n]
    for j, wc in enumerate(WEATHER_COLS):           # meteo prevista no timestamp-alvo
        cols[wc] = W[idx_t, idx_n, j]
    cols["price"] = P[idx_t, idx_n]
    for k in cal:                                    # calendário + feriados
        cols[k] = cal[k][idx_t]
    for k in node_feat:                              # nível/localização do nó
        cols[k] = node_feat[k][idx_n]
    return pd.DataFrame(cols)


def run_xgb(Y, W, P, ts, static_arr, train_lo, train_hi, test_origins, rng, max_train=1_200_000):
    import xgboost as xgb
    try:
        import holidays
        pt_hol = holidays.Portugal(years=range(ts[0].year, ts[-1].year + 1))
        hol_flag = np.array([d.date() in pt_hol for d in ts], dtype=np.float32)
    except Exception:
        hol_flag = np.zeros(len(ts), np.float32)

    T, N = Y.shape
    hour = ts.hour.values.astype(np.float32); dow = ts.dayofweek.values.astype(np.float32)
    doy  = ts.dayofyear.values.astype(np.float32); month = ts.month.values.astype(np.float32)
    cal = dict(hour=hour, dow=dow, month=month, is_weekend=(dow >= 5).astype(np.float32),
               hol=hol_flag,
               sin_h=np.sin(2 * np.pi * hour / 24), cos_h=np.cos(2 * np.pi * hour / 24),
               sin_doy=np.sin(2 * np.pi * doy / 365.25), cos_doy=np.cos(2 * np.pi * doy / 365.25))

    Ydf = pd.DataFrame(Y)
    hist = Ydf.shift(24)                             # só histórico com >=24h de idade
    roll = dict(
        roll_mean_7d=hist.rolling(168, min_periods=24).mean().values.astype(np.float32),
        roll_std_7d =hist.rolling(168, min_periods=24).std().values.astype(np.float32),
        roll_min_7d =hist.rolling(168, min_periods=24).min().values.astype(np.float32),
        roll_max_7d =hist.rolling(168, min_periods=24).max().values.astype(np.float32),
        roll_mean_1d=hist.rolling(24, min_periods=6).mean().values.astype(np.float32),
    )
    tr = Y[train_lo:train_hi]
    node_feat = dict(
        node_log_mean=np.log1p(np.nan_to_num(np.nanmean(tr, axis=0))).astype(np.float32),
        node_log_std =np.log1p(np.nan_to_num(np.nanstd(tr, axis=0))).astype(np.float32),
        lat=static_arr[:, STATIC_COLS.index("lat")].astype(np.float32),
        lon=static_arr[:, STATIC_COLS.index("lon")].astype(np.float32),
    )

    # ---- treino: todas as horas [train_lo, train_hi) x todos os nós, subamostrado
    tt = np.arange(max(train_lo, MAX_LAG), train_hi)
    T_ix = np.repeat(tt, N); N_ix = np.tile(np.arange(N), len(tt))
    ok = np.isfinite(Y[T_ix, N_ix]) & (Y[T_ix, N_ix] > 0)
    T_ix, N_ix = T_ix[ok], N_ix[ok]
    if len(T_ix) > max_train:
        s = rng.choice(len(T_ix), max_train, replace=False); T_ix, N_ix = T_ix[s], N_ix[s]
    Xtr = build_features(T_ix, N_ix, Y, W, P, roll, cal, node_feat)
    ytr = Y[T_ix, N_ix]
    print(f"  [XGB] treino: {len(ytr):,} linhas x {Xtr.shape[1]} features")
    t0 = time.time()
    model = xgb.XGBRegressor(
        objective="reg:quantileerror", quantile_alpha=np.array(QLEVELS),
        n_estimators=400, max_depth=6, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, min_child_weight=5,
        tree_method="hist", n_jobs=-1)
    model.fit(Xtr, ytr)
    print(f"  [XGB] treino feito em {time.time() - t0:.0f}s")

    # ---- previsão nos test origins
    N_all = np.arange(N)
    pred_q = np.full((len(test_origins), PRED_LEN, N, len(QLEVELS)), np.nan, np.float32)
    for oi, t0i in enumerate(test_origins):
        for h in range(PRED_LEN):
            tt_ix = np.full(N, t0i + h); Xte = build_features(tt_ix, N_all, Y, W, P, roll, cal, node_feat)
            pred_q[oi, h] = model.predict(Xte)
    return pred_q                                    # [O, 24, N, nq]  (q50 = índice 1)


# ───────────────────────── Chronos-2 ─────────────────────────────────────────
def run_chronos2(Y, W, P, test_origins, node_sel, covariates: bool, ctx=CHRONOS_CTX):
    from chronos import Chronos2Pipeline
    pipe = Chronos2Pipeline.from_pretrained("amazon/chronos-2", device_map="cpu")
    O, N = len(test_origins), len(node_sel)
    pred_q = np.full((O, PRED_LEN, N, len(QLEVELS)), np.nan, np.float32)
    t0 = time.time()
    for oi, t0i in enumerate(test_origins):
        lo = max(0, t0i - ctx)
        inputs = []
        for n in node_sel:
            ctx_y = Y[lo:t0i, n].astype(np.float32)
            if not covariates:
                inputs.append(ctx_y)
            else:
                pc, fc = {}, {}
                for j, wc in enumerate(WEATHER_COLS):
                    pc[wc] = W[lo:t0i, n, j].astype(np.float32)
                    fc[wc] = W[t0i:t0i + PRED_LEN, n, j].astype(np.float32)
                pc["price"] = P[lo:t0i, n].astype(np.float32)
                fc["price"] = P[t0i:t0i + PRED_LEN, n].astype(np.float32)
                inputs.append({"target": ctx_y, "past_covariates": pc, "future_covariates": fc})
        q, _ = pipe.predict_quantiles(inputs, prediction_length=PRED_LEN, quantile_levels=QLEVELS)
        for k, n in enumerate(range(N)):
            arr = q[k].numpy()                       # [n_variates=1, pred_len, nq]
            pred_q[oi, :, n, :] = arr[0]
        if oi == 0:
            print(f"  [Chronos-2{'+cov' if covariates else ''}] ~{(time.time()-t0):.0f}s/origem "
                  f"x {O} origens")
    print(f"  [Chronos-2{'+cov' if covariates else ''}] feito em {time.time()-t0:.0f}s")
    return pred_q


# ───────────────────────── main ──────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", default="fm_v1")
    ap.add_argument("--domain", default="substation_load")
    ap.add_argument("--test-days", type=int, default=14)
    ap.add_argument("--max-nodes", type=int, default=80, help="subamostra de nós (custo do Chronos)")
    ap.add_argument("--no-chronos-cov", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(RESULTS / "openstef_comparison_results.json"))
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    print("=" * 78)
    print(f" A carregar FMPredictor('{args.bundle}') ...")
    fm = FMPredictor(args.bundle)
    if args.domain not in fm.dom:
        sys.exit(f"domínio '{args.domain}' não servível. Disponíveis: {fm.domains()}")
    d = fm.dom[args.domain]

    order = np.argsort([str(t) for t in d["timestamps"]])
    ts = pd.DatetimeIndex(sorted(d["timestamps"]))
    panel = d["panel"][order]
    Y = panel[:, :, 0].astype(np.float32)
    W = panel[:, :, 1:10].astype(np.float32)
    P = panel[:, :, 10].astype(np.float32)
    nodes = list(d["nodes"]); T, N = Y.shape
    step_h = int(round((ts[1] - ts[0]) / pd.Timedelta(hours=1))) or 1
    ext = FORECAST_EXTEND // step_h                       # cauda sintética (target=0, meteo=forecast)
    print(f" domínio={args.domain}  T={T} passos ({ts[0]} -> {ts[-1]}, step {step_h}h)  N={N} nós")
    print(f" cauda forecast-extend descartada: últimos {ext} passos ({ts[T-ext]} -> {ts[-1]})")

    # origens de teste: 00:00 UTC diários nos últimos --test-days de DADOS REAIS
    # (exclui a cauda forecast-extend, onde o alvo é 0 sintético), com espaço p/ t0+24
    last_ok = T - PRED_LEN - ext
    origins = [i for i, t in enumerate(ts)
               if t.hour == 0 and MAX_LAG <= i <= last_ok
               and t >= ts[last_ok] - pd.Timedelta(days=args.test_days)]
    if not origins:
        sys.exit("sem origens de teste — reduz --test-days ou verifica o painel")
    train_lo, train_hi = MAX_LAG, origins[0]
    print(f" origens de teste: {len(origins)}  ({ts[origins[0]].date()} -> {ts[origins[-1]].date()})")
    print(f" treino XGB: índices [{train_lo}, {train_hi})  ({ts[train_lo].date()} -> {ts[train_hi].date()})")

    # ---- blocos alvo / naive (todos os nós) ----
    def block(off):
        return np.stack([Y[o + off: o + off + PRED_LEN] for o in origins], axis=0)  # [O,24,N]
    targ  = block(0)
    naive = block(-NAIVE_LAG)
    cov_ok = np.mean(np.isfinite(targ) & (targ > 0))
    print(f" cobertura do alvo na janela de teste: {cov_ok*100:.1f}% não-nulo/finito")
    if cov_ok < 0.5:
        sys.exit(f"alvo maioritariamente 0/NaN na janela ({cov_ok:.2f}) — janela errada?")
    p, a = _mask(naive, targ); naive_mae = np.mean(np.abs(p - a))
    print(f" denominador MASE (naive lag-168, comum): MAE={naive_mae:.2f}")

    # ---- subamostra de nós p/ Chronos ----
    node_sel = np.arange(N) if args.max_nodes >= N else np.sort(rng.choice(N, args.max_nodes, replace=False))
    sub = np.s_[:, :, node_sel]
    results, quant = {}, {}

    # 1) naive
    results["Seasonal naive (168h)"] = point_metrics(naive, targ, naive_mae)

    # 2) OpenSTEF-XGB
    print("\n[2/4] OpenSTEF-XGB (réplica do pipeline default) ...")
    xgb_q = run_xgb(Y, W, P, ts, d["static_arr"], train_lo, train_hi, origins, rng)
    results["OpenSTEF-XGB (q50)"] = point_metrics(xgb_q[..., 1], targ, naive_mae)
    results["OpenSTEF-XGB (nós Chronos)"] = point_metrics(xgb_q[sub][..., 1], targ[sub], naive_mae)
    quant["OpenSTEF-XGB"] = pinball(xgb_q, targ, QLEVELS)

    # 3) Chronos-2
    print("\n[3/4] Chronos-2 zero-shot ...")
    c2 = run_chronos2(Y, W, P, origins, node_sel, covariates=False)
    results["Chronos-2 ZS (q50)"] = point_metrics(c2[..., 1], targ[sub], naive_mae)
    quant["Chronos-2 ZS"] = pinball(c2, targ[sub], QLEVELS)
    if not args.no_chronos_cov:
        c2c = run_chronos2(Y, W, P, origins, node_sel, covariates=True)
        results["Chronos-2 +cov (q50)"] = point_metrics(c2c[..., 1], targ[sub], naive_mae)
        quant["Chronos-2 +cov"] = pinball(c2c, targ[sub], QLEVELS)

    # 4) o nosso FM
    print("\n[4/4] Foundational Model (FMPredictor) ...")
    fm_pred = np.full((len(origins), PRED_LEN, N), np.nan, np.float32)
    npos = {n: i for i, n in enumerate(nodes)}
    for oi, o in enumerate(origins):
        res = fm.predict(args.domain, str(ts[o]))
        # res é h-major, node-minor, nós em d["nodes"]
        k = 0
        for h in range(PRED_LEN):
            for j in range(N):
                fm_pred[oi, h, j] = res[k]["value"]; k += 1
    results["FM nosso (fm_v1)"] = point_metrics(fm_pred, targ, naive_mae)
    results["FM nosso (nós Chronos)"] = point_metrics(fm_pred[sub], targ[sub], naive_mae)

    # ---- tabela ----
    print("\n" + "=" * 78)
    print(f" RESULTADOS — {len(origins)} origens x 24h  |  pool completo N={N}  "
          f"(Chronos/subset N={len(node_sel)})")
    print("=" * 78)
    print(f"{'Modelo':<26}{'MAE':>10}{'RMSE':>10}{'sMAPE%':>9}{'MASE':>8}{'bias':>10}")
    print("-" * 78)
    for k, m in results.items():
        print(f"{k:<26}{m['MAE']:>10.1f}{m['RMSE']:>10.1f}{m['sMAPE']:>9.2f}"
              f"{m['MASE']:>8.3f}{m['bias']:>10.1f}")
    print("-" * 78)
    print("(MASE < 1 = melhor que o naive; mesma régua p/ todos)")

    if quant:
        print("\n" + "-" * 50)
        print(f"{'Pinball loss (prob.)':<26}{'média':>10}   por-quantil")
        print("-" * 50)
        for k, (mp, per) in quant.items():
            print(f"{k:<26}{mp:>10.2f}   " + "  ".join(f"q{int(q*100)}={v:.1f}" for q, v in per.items()))

    # ---- MASE por horizonte (degradação) ----
    print("\nMASE por horizonte (h=1..24):")
    def mase_curve(pred, tg):
        out = []
        for h in range(PRED_LEN):
            p, a = _mask(pred[:, h], tg[:, h]); out.append(float(np.mean(np.abs(p - a)) / naive_mae))
        return out
    curves = {"XGB": mase_curve(xgb_q[..., 1], targ),
              "Chr2ZS": mase_curve(c2[..., 1], targ[sub]),
              "FM": mase_curve(fm_pred, targ)}
    if not args.no_chronos_cov:
        curves["Chr2cov"] = mase_curve(c2c[..., 1], targ[sub])
    for name, c in curves.items():
        print(f"  {name:8s} " + " ".join(f"{v:.2f}" for v in c[::3]) + "   (h=1,4,7,...,22)")

    # ---- guardar ----
    payload = dict(
        config=vars(args), domain=args.domain, n_origins=len(origins), N=int(N),
        n_nodes_chronos=int(len(node_sel)), naive_mae=float(naive_mae),
        window=[str(ts[origins[0]]), str(ts[origins[-1]])],
        point_metrics={k: {kk: float(vv) for kk, vv in v.items()} for k, v in results.items()},
        pinball={k: {"mean": float(mp), "per_quantile": {str(q): float(v) for q, v in per.items()}}
                 for k, (mp, per) in quant.items()},
        mase_by_horizon={k: [float(x) for x in v] for k, v in curves.items()})
    Path(args.out).write_text(json.dumps(payload, indent=2))
    np.savez(Path(args.out).with_suffix(".npz"),
             targ=targ, naive=naive, xgb=xgb_q, c2=c2, fm=fm_pred, node_sel=node_sel,
             **({"c2c": c2c} if not args.no_chronos_cov else {}))
    print(f"\nguardado: {args.out}  +  {Path(args.out).with_suffix('.npz')}")


if __name__ == "__main__":
    main()
