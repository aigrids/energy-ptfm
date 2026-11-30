#!/usr/bin/env python3
"""Previsão para 2026-06-24 + CENÁRIOS (what-if), a 15 min.

Como o feed operacional da E-Redes acaba em maio, o '24-jun' usa o CONTEXTO REAL
mais recente (até 8-mai) + a METEO PREVISTA do próprio 24-jun (ECMWF) como condição.
É day-ahead meteo-driven: a forma/resposta ao tempo é real; o NÍVEL fica ancorado no
último período real (sem actuals de junho). Cenários alteram uma covariável do dia.
"""
import warnings; warnings.filterwarnings("ignore")
import numpy as np, polars as pl, pandas as pd
from fm.predictor_fm import FMPredictor, FORECAST_EXTEND
from fm.domains import load_cov_cp4, WEATHER_COLS, PRICE_COL
from fm.dataset import SERIES_COLS

DAY = pd.Timestamp("2026-06-24 00:00", tz="UTC")
COVCOLS = WEATHER_COLS + [PRICE_COL]                      # 10 covariáveis (canais 1..10)
fm = FMPredictor("fm_15m")


def day_covariates(delta_t2m=0.0):
    """Meteo nacional-média prevista p/ 24-jun → matriz [96, 10] (15 min). delta_t2m
    desloca a temperatura (cenário). u10/v10/wind ficam; só mexemos t2m p/ +X °C."""
    covh = (load_cov_cp4(DAY.to_pydatetime(), (DAY + pd.Timedelta(days=1)).to_pydatetime())
            .group_by("datetime_utc").agg([pl.col(c).mean() for c in COVCOLS]).sort("datetime_utc"))
    g = covh.to_pandas().set_index("datetime_utc")
    g.index = pd.to_datetime(g.index, utc=True)
    M = np.zeros((96, len(COVCOLS)), np.float32)
    for i in range(96):
        hr = (DAY + pd.Timedelta(minutes=15 * i)).floor("h")
        row = g.loc[hr] if hr in g.index else g.iloc[min(i // 4, len(g) - 1)]
        M[i] = [row[c] for c in COVCOLS]
    M = np.nan_to_num(M)
    if delta_t2m:
        M[:, COVCOLS.index("t2m")] += delta_t2m
    return M


def forecast_day(domain, cov_matrix):
    """Forecast 24-jun: contexto real (edge) + covariáveis do 24-jun (override)."""
    d = fm.dom[domain]; ts = sorted(d["timestamps"])
    # t0 = último passo REAL: o painel foi estendido com FORECAST_EXTEND passos no fim
    # (NaN→0 por nan_to_num), por isso o edge real é len-1-FORECAST_EXTEND.
    t0 = min(len(ts) - 1 - FORECAST_EXTEND, len(ts) - 97)
    eff = ts[t0]
    saved = d["panel"][t0:t0 + 96, :, 1:].copy()
    d["panel"][t0:t0 + 96, :, 1:] = cov_matrix[:, None, :]       # injeta meteo 24-jun (todos os nós)
    r = fm.predict(domain, str(eff))
    d["panel"][t0:t0 + 96, :, 1:] = saved                        # restaura
    return np.array([p["value"] for p in r])


NAT = [("national_wind_15m", "Eólica"), ("national_pv_15m", "Solar PV"),
       ("national_hydro_15m", "Hídrica"), ("national_cons_total_15m", "Consumo total")]

print("=" * 66)
print(" PREVISÃO 24-JUN-2026 (15 min) — meteo ECMWF do dia + contexto recente")
print("=" * 66)
cov0 = day_covariates()
print(f"  meteo prevista 24-jun (média dia): t2m {cov0[:,COVCOLS.index('t2m')].mean():.1f}°C, "
      f"vento {cov0[:,COVCOLS.index('wind_speed')].mean():.1f} m/s, "
      f"radiação {cov0[:,COVCOLS.index('ssrd')].mean():.0f} W/m²")
base = {}
for dom, label in NAT:
    v = forecast_day(dom, cov0); base[dom] = v
    print(f"  {label:14s} total/dia = {v.sum()/1000:8.1f} MWh   | pico/15min {v.max()/1000:.1f} MWh")

print("\n" + "=" * 66)
print(" CENÁRIO: +5 °C na temperatura (onda de calor) — Δ vs base")
print("=" * 66)
cov_hot = day_covariates(delta_t2m=5.0)
for dom, label in NAT:
    v = forecast_day(dom, cov_hot); b = base[dom].sum()
    d = 100 * (v.sum() - b) / b if b else 0
    print(f"  {label:14s} {v.sum()/1000:8.1f} MWh   ({d:+.1f}%)")

print("\n" + "=" * 66)
print(" CENÁRIO: vento ±30 % (eólica) — o motor responde onde o modelo é sensível")
print("=" * 66)
wi = [COVCOLS.index(c) for c in ("wind_speed", "u10", "v10")]
for name, f in [("vento -30%", 0.7), ("vento +30%", 1.3)]:
    cov = cov0.copy(); cov[:, wi] = cov[:, wi] * f
    v = forecast_day("national_wind_15m", cov); b = base["national_wind_15m"].sum()
    print(f"  Eólica  {name:12s} {v.sum()/1000:8.1f} MWh   ({100*(v.sum()-b)/b:+.0f}%)")
