"""
eval_national_vs_eredes.py — os headers nacionais de consumo do FM (fm_moe) valem a
pena vs a PREVISÃO OFICIAL da E-Redes (previsao-de-consumo.csv)?

Baseline externo real (como o Chronos foi p/ o cp4), de graça. Janela = overlap dos
3: previsão E-Redes (2026) ∩ reais (consumo-total-nacional, até 2026-04-28) ∩ test
dos headers nacionais (test_start 2026-01-01). Origens diárias day-ahead (00:00 UTC).

Mapeamento tiers FM → níveis E-Redes (DIRETO; confirmado por magnitude — os rótulos
BTN/BTE/MT/AT no domains.py estavam trocados, são na verdade LV/MV/HV/VHV):
  Low Voltage    = cons_low
  Medium Voltage = cons_medium
  High Voltage   = cons_high
  Very High Volt = cons_very
  Total          = soma dos 4 tiers

Correr:  .venv/bin/python evaluation/eval_national_vs_eredes.py
"""
import polars as pl, numpy as np, pandas as pd
from fm.paths import EREDES
from fm.predictor_fm import FMPredictor

RAW = EREDES
LEVELS = ["Low Voltage (kWh)", "Medium Voltage (kWh)",
          "High Voltage (kWh)", "Very High Voltage (kWh)", "Total (kWh)"]


def load_15min_hourly(f):
    df = pl.read_csv(RAW / f, separator=";", infer_schema_length=2000, ignore_errors=True)
    df = df.with_columns(
        pl.col("Date/Time").str.to_datetime(format="%Y-%m-%dT%H:%M:%S%z", strict=False)
          .dt.convert_time_zone("UTC").dt.truncate("1h").alias("hour"))
    return df.group_by("hour").agg(
        [pl.col(c).cast(pl.Float64, strict=False).sum() for c in LEVELS]).sort("hour")


def fm_hourly(fm, day0, day1):
    """Previsão FM por hora (day-ahead, origens diárias) para os 4 tiers de consumo."""
    doms = ["national_cons_low", "national_cons_medium", "national_cons_high", "national_cons_very"]
    rows = {}
    for d in pd.date_range(day0, day1, freq="D", tz="UTC"):
        per = {}
        for dom in doms:
            for r in fm.predict(dom, d.isoformat()):
                per.setdefault(r["datetime_utc"], {})[dom] = r["value"]
        for ts, v in per.items():
            if len(v) == 4:
                rows[ts] = v
    recs = []
    for ts, v in rows.items():
        recs.append({"hour": pd.Timestamp(ts).tz_convert("UTC"),
                     "fm_LV": v["national_cons_low"], "fm_MV": v["national_cons_medium"],
                     "fm_HV": v["national_cons_high"], "fm_VHV": v["national_cons_very"],
                     "fm_Total": (v["national_cons_low"] + v["national_cons_medium"]
                                  + v["national_cons_high"] + v["national_cons_very"])})
    return pl.from_pandas(pd.DataFrame(recs)).with_columns(pl.col("hour").dt.cast_time_unit("us"))


def metrics(p, a):
    m = ~np.isnan(p) & ~np.isnan(a) & (a > 0)
    p, a = p[m], a[m]
    mae = np.mean(np.abs(p - a))
    naive = np.mean(np.abs(a[168:] - a[:-168]))
    return mae, 100 * np.mean(np.abs(p - a) / a), mae / naive


def main():
    fcast = load_15min_hourly("previsao-de-consumo.csv")
    act   = load_15min_hourly("consumo-total-nacional.csv")
    fm = FMPredictor("fm_moe")
    fmh = fm_hourly(fm, "2026-01-01", "2026-04-26")

    j = (fcast.join(act, on="hour", suffix="_act").join(fmh, on="hour")
              .sort("hour")
              .filter((pl.col("hour") >= pl.datetime(2026, 1, 1, time_zone="UTC")) &
                      (pl.col("hour") < pl.datetime(2026, 4, 28, time_zone="UTC"))))
    print(f"janela: {j['hour'].min()} -> {j['hour'].max()}  ({j.height} horas)\n")

    # (nível, coluna base actual/previsão E-Redes, coluna FM)
    comp = [("Low Voltage",   "Low Voltage (kWh)",      "fm_LV"),
            ("Medium Voltage", "Medium Voltage (kWh)",  "fm_MV"),
            ("High Voltage",  "High Voltage (kWh)",      "fm_HV"),
            ("Very High Volt", "Very High Voltage (kWh)", "fm_VHV"),
            ("Total",         "Total (kWh)",             "fm_Total")]
    print(f"{'nível':16s} | {'E-Redes MASE':>12s} {'MAPE%':>6s} | {'FM MASE':>8s} {'MAPE%':>6s} | vencedor")
    for name, acol, fmcol in comp:
        a = j[acol + "_act"].to_numpy()
        er = j[acol].to_numpy()
        fmv = j[fmcol].to_numpy()
        _, e_mape, e_mase = metrics(er, a)
        _, f_mape, f_mase = metrics(fmv, a)
        win = "FM" if f_mase < e_mase else "E-Redes"
        print(f"{name:16s} | {e_mase:12.3f} {e_mape:6.2f} | {f_mase:8.3f} {f_mape:6.2f} | {win}")


if __name__ == "__main__":
    main()
