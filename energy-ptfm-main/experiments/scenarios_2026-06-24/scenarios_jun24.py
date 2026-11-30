#!/usr/bin/env python3
"""Bateria de CENÁRIOS para 2026-06-24 (15 min). Para cada cenário (alteração da
meteo prevista do dia) mostra o total/dia previsto de cada domínio e o Δ vs base.
Contexto = dados reais recentes (até 8-mai); meteo = ECMWF do 24-jun (override).
"""
import warnings; warnings.filterwarnings("ignore")
import numpy as np, polars as pl, pandas as pd
from fm.predictor_fm import FMPredictor, FORECAST_EXTEND
from fm.domains import load_cov_cp4, WEATHER_COLS, PRICE_COL, COV15

DAY = pd.Timestamp("2026-06-24 00:00", tz="UTC")
COVCOLS = WEATHER_COLS + [PRICE_COL]
IW = [COVCOLS.index(c) for c in ("wind_speed", "u10", "v10")]
ISUN = COVCOLS.index("ssrd"); IT = COVCOLS.index("t2m")
fm = FMPredictor("fm_15m")


def base_cov():
    covh = (load_cov_cp4(DAY.to_pydatetime(), (DAY + pd.Timedelta(days=1)).to_pydatetime())
            .group_by("datetime_utc").agg([pl.col(c).mean() for c in COVCOLS]).sort("datetime_utc"))
    g = covh.to_pandas().set_index("datetime_utc"); g.index = pd.to_datetime(g.index, utc=True)
    M = np.zeros((96, len(COVCOLS)), np.float32)
    for i in range(96):
        hr = (DAY + pd.Timedelta(minutes=15 * i)).floor("h")
        M[i] = [g.loc[hr][c] if hr in g.index else g.iloc[min(i // 4, len(g) - 1)][c] for c in COVCOLS]
    return np.nan_to_num(M)


def apply_scn(M, wind=1.0, sun=1.0, dtemp=0.0):
    M = M.copy()
    M[:, IW] *= wind
    M[:, ISUN] = np.clip(M[:, ISUN] * sun, 0, None)
    M[:, IT] += dtemp
    return M


def forecast_day(domain, cov):
    d = fm.dom[domain]; ts = sorted(d["timestamps"])
    t0 = min(len(ts) - 1 - FORECAST_EXTEND, len(ts) - 97); eff = ts[t0]
    # respeitar o mascaramento: só os drivers do domínio entram (resto zerado, como no treino)
    cm = np.zeros_like(cov)
    for c in COV15.get(domain, COVCOLS):
        cm[:, COVCOLS.index(c)] = cov[:, COVCOLS.index(c)]
    saved = d["panel"][t0:t0 + 96, :, 1:].copy()
    d["panel"][t0:t0 + 96, :, 1:] = cm[:, None, :]
    r = fm.predict(domain, str(eff))
    d["panel"][t0:t0 + 96, :, 1:] = saved
    return np.array([p["value"] for p in r]).sum() / 1000          # MWh/dia


DOMS = [("national_wind_15m", "Eólica"), ("national_pv_15m", "Solar"),
        ("national_hydro_15m", "Hídrica"), ("national_cons_total_15m", "Consumo")]
SCN = [
    ("Base (meteo prevista)",      dict()),
    ("Vento fraco  (-50%)",        dict(wind=0.5)),
    ("Vento forte  (+50%)",        dict(wind=1.5)),
    ("Tempestade   (+100%)",       dict(wind=2.0)),
    ("Céu encoberto (-50% sol)",   dict(sun=0.5)),
    ("Céu limpo     (+30% sol)",   dict(sun=1.3)),
    ("Onda de calor (+8 °C)",      dict(dtemp=8.0)),
    ("Frente fria   (-8 °C)",      dict(dtemp=-8.0)),
    ("Calmo+solarengo (vento-50,sol+30)", dict(wind=0.5, sun=1.3)),
    ("Temporal (vento+60,sol-40)", dict(wind=1.6, sun=0.6)),
]

cov0 = base_cov()
print("=" * 78)
print(" CENÁRIOS — 2026-06-24 (total/dia em MWh; Δ% vs base por domínio)")
print("=" * 78)
print(f"  {'cenário':34s}" + "".join(f"{lab:>11s}" for _, lab in DOMS))
base = {}
for name, kw in SCN:
    cov = apply_scn(cov0, **kw)
    row = []
    for dom, lab in DOMS:
        v = forecast_day(dom, cov)
        if not kw:
            base[dom] = v; row.append(f"{v:>11.0f}")
        else:
            row.append(f"{100*(v-base[dom])/base[dom]:>+10.0f}%")
    print(f"  {name:34s}" + "".join(row))
print("\n  (1ª linha = valores absolutos MWh; restantes = variação % vs base)")
