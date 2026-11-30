#!/usr/bin/env python3
"""Compara o output do FM (consumo nacional) com os VALORES REAIS da E-Redes.

O 24-jun ainda não está publicado (E-Redes tem ~2 dias de lag; último real = 22-jun).
Por isso o alvo é o ÚLTIMO DIA REAL COMPLETO disponível na API ao vivo. Para esse dia:
  1) puxa o consumo nacional real (15 min) da API pública E-Redes,
  2) gera a previsão day-ahead do FM para o mesmo dia (meteo prevista + contexto recente),
  3) separa FORMA (perfil normalizado) de NÍVEL (gap de ancoragem em maio).
"""
import warnings; warnings.filterwarnings("ignore")
import json, urllib.request
import numpy as np, polars as pl, pandas as pd
from collections import defaultdict
from fm.predictor_fm import FMPredictor, FORECAST_EXTEND
from fm.domains import load_cov_cp4, WEATHER_COLS, PRICE_COL, COV15

API = ("https://e-redes.opendatasoft.com/api/explore/v2.1/catalog/datasets/"
       "consumo-total-nacional/records")
COVCOLS = WEATHER_COLS + [PRICE_COL]


def fetch_real(n=200):
    """Últimos registos reais (15 min) da E-Redes; devolve dict {data: {hh:mm UTC: kWh}}."""
    rows = []
    for off in (0, 100):                                   # API limita a 100/página
        u = f"{API}?order_by=datahora%20desc&limit=100&offset={off}&select=datahora,total,bt,mt,at,mat"
        rows += json.load(urllib.request.urlopen(u, timeout=30)).get("results", [])
    by_day = defaultdict(dict)
    for r in rows:
        ts = pd.Timestamp(r["datahora"]).tz_convert("UTC")
        by_day[ts.strftime("%Y-%m-%d")][ts.strftime("%H:%M")] = r
    return by_day


def real_curve(day_rows):
    """[96] kWh por intervalo de 15 min (UTC 00:00..23:45), NaN onde falta."""
    cur = np.full(96, np.nan)
    for i in range(96):
        k = f"{i//4:02d}:{15*(i%4):02d}"
        if k in day_rows:
            cur[i] = day_rows[k]["total"]
    return cur


def day_cov(day, dtemp=0.0):
    covh = (load_cov_cp4(day.to_pydatetime(), (day + pd.Timedelta(days=1)).to_pydatetime())
            .group_by("datetime_utc").agg([pl.col(c).mean() for c in COVCOLS]).sort("datetime_utc"))
    g = covh.to_pandas().set_index("datetime_utc"); g.index = pd.to_datetime(g.index, utc=True)
    M = np.zeros((96, len(COVCOLS)), np.float32)
    for i in range(96):
        hr = (day + pd.Timedelta(minutes=15 * i)).floor("h")
        M[i] = [g.loc[hr][c] if hr in g.index else g.iloc[min(i // 4, len(g) - 1)][c] for c in COVCOLS]
    return np.nan_to_num(M)


def fm_curve(fm, domain, cov):
    cm = np.zeros_like(cov)
    for c in COV15.get(domain, COVCOLS):
        cm[:, COVCOLS.index(c)] = cov[:, COVCOLS.index(c)]
    d = fm.dom[domain]; ts = sorted(d["timestamps"])
    t0 = min(len(ts) - 1 - FORECAST_EXTEND, len(ts) - 97); eff = ts[t0]
    saved = d["panel"][t0:t0 + 96, :, 1:].copy()
    d["panel"][t0:t0 + 96, :, 1:] = cm[:, None, :]
    r = fm.predict(domain, str(eff)); d["panel"][t0:t0 + 96, :, 1:] = saved
    return np.array([p["value"] for p in r])                # [96] kWh/15min


def errs(p, a):
    m = ~np.isnan(p) & ~np.isnan(a) & (a > 0)
    p, a = p[m], a[m]
    return (100 * np.mean(np.abs(p - a) / a),               # MAPE %
            np.corrcoef(p, a)[0, 1])                        # correlação do perfil


print("=" * 70)
print(" FM vs REAL (E-Redes ao vivo) — consumo nacional")
print("=" * 70)
real = fetch_real()
complete = [d for d, v in real.items() if len(v) >= 96]
target = max(complete) if complete else max(real, key=lambda d: len(real[d]))
a = real_curve(real[target])
n_real = np.sum(~np.isnan(a))
print(f"  último dia REAL completo disponível: {target}  ({n_real}/96 intervalos)")

fm = FMPredictor("fm_15m")
cov = day_cov(pd.Timestamp(target + " 00:00", tz="UTC"))
p = fm_curve(fm, "national_cons_total_15m", cov)

tot_real, tot_fm = np.nansum(a) / 1000, np.nansum(p[~np.isnan(a)]) / 1000
mape, corr = errs(p, a)
# nível vs forma: re-escalar o FM para a média real isola o erro de PERFIL
scale = np.nanmean(a) / np.nanmean(p[~np.isnan(a)])
mape_shape, _ = errs(p * scale, a)

print(f"\n  {'':22s}{'REAL':>12s}{'FM':>12s}")
print(f"  {'total/dia (MWh)':22s}{tot_real:>12,.0f}{tot_fm:>12,.0f}")
print(f"  {'média 15min (MWh)':22s}{np.nanmean(a)/1000:>12,.1f}{np.nanmean(p)/1000:>12,.1f}")
print(f"\n  NÍVEL  : FM está {100*(tot_fm-tot_real)/tot_real:+.0f}% vs real "
      f"(gap de ancoragem — contexto do modelo acaba em ~8-mai)")
print(f"  FORMA  : correlação do perfil diário = {corr:.3f}  | "
      f"MAPE após re-nivelar = {mape_shape:.1f}%")
print(f"  NÍVEL+FORMA juntos: MAPE bruto = {mape:.1f}%")
print("\n  Leitura: a FORMA (resposta ao tempo + perfil) é o que validamos hoje;")
print("  o NÍVEL fecha quando ingerirmos os dados E-Redes de mai→jun no contexto.")
