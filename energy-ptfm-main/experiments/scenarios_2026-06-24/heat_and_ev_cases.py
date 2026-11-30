#!/usr/bin/env python3
"""Testa SÓ os casos discutidos: (1) +5 °C na temperatura (onda de calor) → consumo;
(2) VE +x% → carga de VE e impacto no consumo total. Para 2026-06-24."""
import warnings; warnings.filterwarnings("ignore")
import numpy as np, polars as pl, pandas as pd
from fm.predictor_fm import FMPredictor, FORECAST_EXTEND
from fm.domains import load_cov_cp4, WEATHER_COLS, PRICE_COL, COV15

DAY = pd.Timestamp("2026-06-24 00:00", tz="UTC")
COVCOLS = WEATHER_COLS + [PRICE_COL]
fm15 = FMPredictor("fm_15m")


def day_cov(domain, dtemp=0.0):
    covh = (load_cov_cp4(DAY.to_pydatetime(), (DAY + pd.Timedelta(days=1)).to_pydatetime())
            .group_by("datetime_utc").agg([pl.col(c).mean() for c in COVCOLS]).sort("datetime_utc"))
    g = covh.to_pandas().set_index("datetime_utc"); g.index = pd.to_datetime(g.index, utc=True)
    M = np.zeros((96, len(COVCOLS)), np.float32)
    for i in range(96):
        hr = (DAY + pd.Timedelta(minutes=15 * i)).floor("h")
        M[i] = [g.loc[hr][c] if hr in g.index else g.iloc[min(i // 4, len(g) - 1)][c] for c in COVCOLS]
    M = np.nan_to_num(M)
    if dtemp:
        M[:, COVCOLS.index("t2m")] += dtemp
    cm = np.zeros_like(M)                                  # respeitar o mascaramento do domínio
    for c in COV15.get(domain, COVCOLS):
        cm[:, COVCOLS.index(c)] = M[:, COVCOLS.index(c)]
    return cm


def fc(domain, cov):
    d = fm15.dom[domain]; ts = sorted(d["timestamps"])
    t0 = min(len(ts) - 1 - FORECAST_EXTEND, len(ts) - 97); eff = ts[t0]
    saved = d["panel"][t0:t0 + 96, :, 1:].copy()
    d["panel"][t0:t0 + 96, :, 1:] = cov[:, None, :]
    r = fm15.predict(domain, str(eff)); d["panel"][t0:t0 + 96, :, 1:] = saved
    return np.array([p["value"] for p in r]).sum() / 1000     # MWh/dia

print("=" * 60)
print(" CASO 1 — Onda de calor: +5 °C na temperatura (24-jun)")
print("=" * 60)
base = fc("national_cons_total_15m", day_cov("national_cons_total_15m"))
hot = fc("national_cons_total_15m", day_cov("national_cons_total_15m", dtemp=5.0))
print(f"  Consumo total base ....... {base:9.0f} MWh/dia")
print(f"  Consumo total com +5 °C .. {hot:9.0f} MWh/dia   ({100*(hot-base)/base:+.1f}%)")

print("\n" + "=" * 60)
print(" CASO 2 — VE +x%: impacto da mobilidade elétrica")
print("=" * 60)
# VE é domínio horário (fm_v1). Forecast do dia mais recente, soma todos os municípios.
fm = FMPredictor("fm_v1")
dev = fm.dom["ev_consumption"]; ts = sorted(dev["timestamps"])
ev = fm.predict("ev_consumption", str(ts[-1]))
ev_day = sum(p["value"] for p in ev) / 1000               # MWh/dia (todos os municípios, 24h)
print(f"  Carga VE prevista (dia) ........ {ev_day:9.1f} MWh   ({100*ev_day/base:.2f}% do consumo total)")
for x in (0.5, 1.0, 2.0):
    extra = ev_day * x
    print(f"  VE +{int(x*100):3d}%  → +{extra:7.1f} MWh de VE  →  consumo total {base+extra:9.0f} MWh ({100*extra/base:+.2f}%)")
