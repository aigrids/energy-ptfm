#!/usr/bin/env python3
"""Bateria EXTENSA de cenários para o FM 15-min, 2026-06-24, com tudo documentado:
o input dado (covariáveis), o que cada cenário altera, e a resposta de CADA domínio.
Escreve docs/reports/RELATORIO_CENARIOS.md e imprime no terminal.
"""
import warnings; warnings.filterwarnings("ignore")
import numpy as np, polars as pl, pandas as pd
from fm.predictor_fm import FMPredictor, FORECAST_EXTEND
from fm.domains import load_cov_cp4, WEATHER_COLS, PRICE_COL, COV15
from fm.paths import REPO

DAY = pd.Timestamp("2026-06-24 00:00", tz="UTC")
COVCOLS = WEATHER_COLS + [PRICE_COL]
IW = [COVCOLS.index(c) for c in ("wind_speed", "u10", "v10")]
ISUN, IT, IP = COVCOLS.index("ssrd"), COVCOLS.index("t2m"), COVCOLS.index("tp")
fm = FMPredictor("fm_15m")
DOMS = [("national_wind_15m", "Eólica"), ("national_pv_15m", "Solar"),
        ("national_hydro_15m", "Hídrica"), ("national_cons_total_15m", "Consumo"),
        ("substation_load_15m", "Subest.")]


def base_matrix():
    covh = (load_cov_cp4(DAY.to_pydatetime(), (DAY + pd.Timedelta(days=1)).to_pydatetime())
            .group_by("datetime_utc").agg([pl.col(c).mean() for c in COVCOLS]).sort("datetime_utc"))
    g = covh.to_pandas().set_index("datetime_utc"); g.index = pd.to_datetime(g.index, utc=True)
    M = np.zeros((96, len(COVCOLS)), np.float32)
    for i in range(96):
        hr = (DAY + pd.Timedelta(minutes=15 * i)).floor("h")
        M[i] = [g.loc[hr][c] if hr in g.index else g.iloc[min(i // 4, len(g) - 1)][c] for c in COVCOLS]
    return np.nan_to_num(M)


def transform(M, wind=1.0, sun=1.0, dtemp=0.0, precip=1.0):
    M = M.copy(); M[:, IW] *= wind
    M[:, ISUN] = np.clip(M[:, ISUN] * sun, 0, None); M[:, IT] += dtemp
    M[:, IP] = np.clip(M[:, IP] * precip, 0, None)
    return M


def fc(domain, M):
    """Forecast 24-jun com covariáveis M (respeitando o mascaramento do domínio)."""
    cm = np.zeros_like(M)
    for c in COV15.get(domain, COVCOLS):
        cm[:, COVCOLS.index(c)] = M[:, COVCOLS.index(c)]
    d = fm.dom[domain]; ts = sorted(d["timestamps"])
    t0 = min(len(ts) - 1 - FORECAST_EXTEND, len(ts) - 97); eff = ts[t0]
    saved = d["panel"][t0:t0 + 96, :, 1:].copy()
    d["panel"][t0:t0 + 96, :, 1:] = cm[:, None, :]
    r = fm.predict(domain, str(eff)); d["panel"][t0:t0 + 96, :, 1:] = saved
    return np.array([p["value"] for p in r]).sum() / 1000


M0 = base_matrix()
out = []
def w(s=""): out.append(s); print(s)

w("# Relatório de Cenários — FM 15-min — dia 2026-06-24\n")
w("## Setup e inputs")
w(f"- **Dia previsto:** 2026-06-24 (24h, 96 intervalos de 15 min)")
w(f"- **Contexto (input histórico):** dados reais da rede até 2026-05-08 (14 dias) — "
  f"nível ancorado em maio (sem actuals de junho).")
w(f"- **Meteo prevista do dia (input, ECMWF, média diária):** "
  f"temp {M0[:,IT].mean():.1f} °C, vento {M0[:,COVCOLS.index('wind_speed')].mean():.1f} m/s, "
  f"radiação {M0[:,ISUN].mean():.0f} W/m², precip {M0[:,IP].mean():.2f} mm, "
  f"humidade {M0[:,COVCOLS.index('rh')].mean():.0f}%")
w("- **Drivers por domínio (covariáveis que cada um recebe; resto = 0):**")
for dom, lab in DOMS:
    w(f"    - {lab}: {', '.join(COV15.get(dom, ['todas']))}")

# baseline
base = {dom: fc(dom, M0) for dom, _ in DOMS}
w("\n## Baseline (meteo prevista real do dia) — MWh/dia")
w("| " + " | ".join(l for _, l in DOMS) + " |")
w("|" + "---|" * len(DOMS))
w("| " + " | ".join(f"{base[d]:.0f}" for d, _ in DOMS) + " |")

SCN = [
    ("VENTO", "wind_speed", [("vento -50%", dict(wind=0.5)), ("vento -30%", dict(wind=0.7)),
                             ("vento -10%", dict(wind=0.9)), ("vento +10%", dict(wind=1.1)),
                             ("vento +30%", dict(wind=1.3)), ("vento +50%", dict(wind=1.5)),
                             ("vento +100%", dict(wind=2.0))]),
    ("RADIAÇÃO", "ssrd", [("sol -60%", dict(sun=0.4)), ("sol -30%", dict(sun=0.7)),
                          ("sol +15%", dict(sun=1.15)), ("sol +30%", dict(sun=1.3))]),
    ("TEMPERATURA", "t2m", [("-10 °C", dict(dtemp=-10)), ("-5 °C", dict(dtemp=-5)),
                            ("+3 °C", dict(dtemp=3)), ("+5 °C", dict(dtemp=5)),
                            ("+8 °C (calor)", dict(dtemp=8)), ("+12 °C (extremo)", dict(dtemp=12))]),
    ("PRECIPITAÇÃO", "tp", [("chuva ×3", dict(precip=3.0)), ("seco (×0)", dict(precip=0.0))]),
    ("COMBINADOS", "", [("calor+sol (vento-40,sol+30,+6°C)", dict(wind=0.6, sun=1.3, dtemp=6)),
                        ("temporal (vento+80,sol-50,chuva×4)", dict(wind=1.8, sun=0.5, precip=4.0)),
                        ("noite calma de inverno (vento-60,-8°C)", dict(wind=0.4, dtemp=-8))]),
]
for grupo, key, scns in SCN:
    w(f"\n## Cenários — {grupo}")
    hdr = "| cenário | input alterado (média) | " + " | ".join(l for _, l in DOMS) + " |"
    w(hdr); w("|" + "---|" * (len(DOMS) + 2))
    for name, kw in scns:
        M = transform(M0, **kw)
        # documentar o input alterado
        if key == "wind_speed": inp = f"vento {M[:,COVCOLS.index('wind_speed')].mean():.1f} m/s"
        elif key == "ssrd":     inp = f"radiação {M[:,ISUN].mean():.0f} W/m²"
        elif key == "t2m":      inp = f"temp {M[:,IT].mean():.1f} °C"
        elif key == "tp":       inp = f"precip {M[:,IP].mean():.2f} mm"
        else:                   inp = "vários (ver nome)"
        cells = []
        for dom, _ in DOMS:
            v = fc(dom, M); d = 100 * (v - base[dom]) / base[dom] if base[dom] else 0
            cells.append(f"{d:+.0f}%")
        w(f"| {name} | {inp} | " + " | ".join(cells) + " |")

w("\n## Verificação de desacoplamento")
w("Cada bloco deve mover SÓ o(s) domínio(s) cujo driver foi alterado:")
w("- VENTO → só **Eólica** (Solar/Hídrica/Consumo/Subest. a 0%).")
w("- RADIAÇÃO → só **Solar**.")
w("- TEMPERATURA → **Consumo** e **Subest.** (e Solar, via t2m — resíduo conhecido).")
w("- PRECIPITAÇÃO → só **Hídrica** (driver tp).")

REPORT = REPO / "docs" / "reports" / "RELATORIO_CENARIOS.md"
REPORT.write_text("\n".join(out))
print(f"\n→ gravado em {REPORT.relative_to(REPO)}")
