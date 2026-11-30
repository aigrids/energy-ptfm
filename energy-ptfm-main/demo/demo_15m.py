#!/usr/bin/env python3
"""Demo do FM a 15 minutos: perfil day-ahead (96 intervalos) + precisão vs real.
Corre:  .venv/bin/python demo/demo_15m.py"""
import warnings; warnings.filterwarnings("ignore")
import json, urllib.request
import numpy as np, polars as pl, pandas as pd

from fm.paths import EREDES

BASE = "http://localhost:8000"
ER = EREDES


def api_forecast(domain, start, node=None):
    url = f"{BASE}/forecast/domain/{domain}/{start}"
    if node:
        url += f"?node={node}"
    return json.load(urllib.request.urlopen(url, timeout=120))["predictions"]


def real_national(csv, col):
    df = pl.read_csv(ER / csv, separator=";", infer_schema_length=0).select(["Date/Time", col]).with_columns(
        pl.col("Date/Time").str.to_datetime(format="%Y-%m-%dT%H:%M:%S%z", time_unit="us")
        .dt.convert_time_zone("UTC").alias("t"),
        pl.col(col).cast(pl.Float64, strict=False).alias("y")).drop_nulls()
    return {pd.Timestamp(r["t"]): r["y"] for r in df.iter_rows(named=True)}


def evalday(domain, start, real):
    ps = api_forecast(domain, start)
    P, A, T = [], [], []
    for p in ps:
        t = pd.Timestamp(p["datetime_utc"]); t = t.tz_localize("UTC") if t.tzinfo is None else t
        P.append(p["value"]); A.append(real.get(t, np.nan)); T.append(t)
    return np.array(P), np.array(A), T


NAT = [("national_wind_15m", "energia-injetada-na-rede-de-distribuicao.csv", "Wind (kWh)", "Eólica"),
       ("national_hydro_15m", "energia-injetada-na-rede-de-distribuicao.csv", "Hydro (kWh)", "Hídrica"),
       ("national_pv_15m", "energia-injetada-na-rede-de-distribuicao.csv", "Photovoltaics (kWh)", "Solar PV"),
       ("national_cons_total_15m", "consumo-total-nacional.csv", "Total (kWh)", "Consumo total")]
DAYS = ["2026-02-05", "2026-03-02", "2026-03-10"]

print("=" * 70)
print(" FM a 15 MINUTOS — precisão day-ahead (96 intervalos/dia) vs real")
print("=" * 70)
for dom, csv, col, label in NAT:
    real = real_national(csv, col)
    errs = []
    for day in DAYS:
        P, A, _ = evalday(dom, f"{day}T00:00:00Z", real)
        m = ~np.isnan(A)
        if m.sum() >= 90:
            errs.append(100 * abs(P[m].sum() - A[m].sum()) / A[m].sum())
    if errs:
        print(f"  {label:14s} erro/dia (energia): " +
              "  ".join(f"{d[5:]}={e:.0f}%" for d, e in zip(DAYS, errs)) +
              f"   | mediana {np.median(errs):.0f}%")

# perfil detalhado de um dia (eólica) — mostra a granularidade 15 min
print("\n" + "=" * 70)
print(" PERFIL 15-min — Eólica nacional, 2026-03-02 (amostra de hora a hora)")
print("=" * 70)
real = real_national(NAT[0][1], NAT[0][2])
P, A, T = evalday("national_wind_15m", "2026-03-02T00:00:00Z", real)
print(f"  {'hora':5s} {'previsto (MWh/15min)':>22s} {'real':>10s}")
for i in range(0, 96, 4):                      # 1 ponto por hora (de 4)
    print(f"  {T[i].strftime('%H:%M')}  {P[i]/1000:>20.1f} {A[i]/1000 if not np.isnan(A[i]) else 0:>10.1f}")
print(f"\n  → 96 valores reais de 15 min (aqui mostrados de hora a hora).")
print(f"  → total dia: previsto {P.sum()/1000:.0f} MWh | real {np.nansum(A)/1000:.0f} MWh")
