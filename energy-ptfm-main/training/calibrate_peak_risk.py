"""
calibrate_peak_risk.py — calibração empírica do RISCO DE PICO p/ o grid planner.

O FM dá previsão pontual; para dimensionar reforços interessa o P90/P95 do pico, não
a média. Backtest: em vários dias recentes, por subestação, compara o pico diário
PREVISTO (FM) com o pico REAL → distribuição do rácio (real/previsto). Os quantis
desse rácio são multiplicadores: pico_P90 = pico_previsto × q90.

Grava models/grid_peak_calib.json (lido pelo GridAnalyzer).
Correr:  .venv/bin/python training/calibrate_peak_risk.py
"""
import json
import numpy as np, pandas as pd
from fm.predictor_fm import FMPredictor
from fm.paths import MODELS

OUT = MODELS / "grid_peak_calib.json"


def main(start="2026-01-05", end="2026-04-20", stride_days=3):
    fm = FMPredictor("fm_v1")
    d = fm.dom["substation_load"]
    hours = pd.DatetimeIndex(d["timestamps"]).tz_convert("UTC")
    pos = {h: i for i, h in enumerate(hours)}
    panel = d["panel"]                       # cru físico; ch0 = carga kWh
    nidx = d["node_idx"]

    ratios = []
    for day in pd.date_range(start, end, freq=f"{stride_days}D", tz="UTC"):
        recs = fm.predict("substation_load", day.isoformat())
        df = pd.DataFrame(recs)
        fpeak = df.groupby("node")["value"].max()          # pico previsto por subest
        # pico real do MESMO dia (24h a partir do timestamp efetivo)
        t0h = pd.Timestamp(recs[0]["datetime_utc"]).tz_convert("UTC")
        i0 = pos.get(t0h)
        if i0 is None or i0 + 24 > len(hours):
            continue
        for node, fp in fpeak.items():
            ni = nidx.get(node)
            if ni is None or fp <= 0:
                continue
            apeak = np.nanmax(panel[i0:i0 + 24, ni, 0])
            if np.isfinite(apeak) and apeak > 0:
                ratios.append(apeak / fp)

    ratios = np.array(ratios)
    q = {f"q{int(p*100)}": float(np.quantile(ratios, p)) for p in (0.5, 0.75, 0.9, 0.95)}
    calib = {"n_samples": len(ratios), "window": f"{start}..{end}",
             "ratio_real_over_forecast": q, "mean": float(ratios.mean())}
    OUT.write_text(json.dumps(calib, indent=2))
    print(json.dumps(calib, indent=2))
    print(f"\n→ {OUT}")


if __name__ == "__main__":
    main()
