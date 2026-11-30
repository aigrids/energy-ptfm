"""
Ingestão de FORECAST meteorológico (ECMWF IFS) para alimentar o Foundational Model.

Porquê: o FM usa a meteo como *covariável conhecida do futuro* (canais 1..9), mas
até aqui só tínhamos ERA5-Land (reanálise = passado, com latência de semanas). Para
forecast day-ahead honesto é preciso a meteo PREVISTA do horizonte. Este módulo vai
buscar o ECMWF IFS (via Open-Meteo, modelo `ecmwf_ifs025`) aos centróides de cada
cp4 e grava um parquet com EXATAMENTE o mesmo schema/unidades do ERA5-Land, para
encaixar no pipeline de covariáveis (domains.load_cov_cp4) sem reescalar nada.

Em serving, `refresh()` corre antes de cada forecast (predictor_fm / predictor_domain):
consulta o último run ECMWF publicado e só descarrega quando há um run novo; o
resultado é FUNDIDO na loja (a previsão mais recente ganha nas horas que cobre), por
isso pedidos seguintes reutilizam o que já foi descarregado.

  python -m fm.weather_forecast               # refresh forçado (+ preenche lacunas)
  python -m fm.weather_forecast --refit-bias  # reajusta a bias-correction vs ERA5

Saída: data/weather/weather_forecast_cp4.parquet
  colunas == ERA5: datetime, cp4, t2m, d2m, ssrd, u10, v10, tp, sp, sf, rh,
                   wind_speed, wind_dir   (unidades casadas: °C, W/m², m/s, mm, hPa, %)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
import urllib.parse
import urllib.request
from datetime import date, datetime, timedelta, timezone

import numpy as np
import polars as pl

from fm.paths import CTT, WEATHER

ERA5_PQ      = WEATHER / "era5_land_portugal_cp4_2020_hoje.parquet"
CTT_PQ       = CTT / "pt_postal_codes.parquet"
OUT_PQ       = WEATHER / "weather_forecast_cp4.parquet"        # loja acumulada (bias-corrigida)
BIAS_PQ      = WEATHER / "weather_forecast_bias.parquet"       # offsets cp4 × hora-do-dia
STATE_JSON   = WEATHER / "weather_forecast_state.json"         # run ECMWF guardado + quando

OPEN_METEO   = "https://api.open-meteo.com/v1/forecast"
HISTORICAL   = "https://historical-forecast-api.open-meteo.com/v1/forecast"
RUN_META     = "https://api.open-meteo.com/data/ecmwf_ifs025/static/meta.json"
PAST_DAYS     = 2       # fetch live: passado recente (substitui forecasts antigos dessas horas)
FORECAST_DAYS = int(os.environ.get("FM_WEATHER_DAYS", 7))
CHECK_SECONDS = int(os.environ.get("FM_WEATHER_CHECK_SECONDS", 60))   # throttle da consulta do run
BIAS_DAYS     = 30      # janela ERA5∩IFS p/ ajustar a bias-correction
MINUTE_BUDGET = 400     # 'calls' Open-Meteo por pedido (limite do tier gratuito: 600/min)
# Open-Meteo hourly var → coluna ERA5 (mesmas unidades onde aplicável)
HOURLY_VARS  = [
    "temperature_2m",       # -> t2m  (°C)
    "dew_point_2m",         # -> d2m  (°C)
    "relative_humidity_2m", # -> rh   (%)
    "shortwave_radiation",  # -> ssrd (W/m²)
    "wind_speed_10m",       # -> wind_speed (m/s, via windspeed_unit=ms)
    "wind_direction_10m",   # -> wind_dir   (graus; deriva u10/v10)
    "precipitation",        # -> tp   (mm)
    "surface_pressure",     # -> sp   (hPa)
]
# Schema final == ERA5-Land (ordem das colunas do parquet de reanálise)
ERA5_COLS    = ["t2m", "d2m", "ssrd", "u10", "v10", "tp", "sp", "sf",
                "rh", "wind_speed", "wind_dir"]
CHUNK        = 100      # nº de pontos por pedido HTTP (Open-Meteo aceita listas)
GRID         = 0.25     # arredondamento da grelha p/ dedupe (= resolução nativa do IFS,
                        # logo lossless: cp4 na mesma célula têm forecast idêntico)
SLEEP        = 4.0      # pausa entre pedidos (respeitar rate-limit do tier gratuito)


def cp4_centroids() -> pl.DataFrame:
    """Centróide (lat/lon) de cada cp4 presente no ERA5 — mesma fonte (CTT) usada
    para extrair a reanálise, garantindo coincidência espacial."""
    era_cp4 = set(pl.read_parquet(ERA5_PQ, columns=["cp4"])["cp4"].unique().to_list())
    ctt = (
        pl.read_parquet(CTT_PQ, columns=["postal_code", "latitude", "longitude"])
        .with_columns(pl.col("postal_code").str.slice(0, 4).alias("cp4"))
        .group_by("cp4")
        .agg([pl.col("latitude").mean().alias("lat"),
              pl.col("longitude").mean().alias("lon")])
        .filter(pl.col("cp4").is_in(list(era_cp4)))
        .sort("cp4")
    )
    return ctt


def _fetch_chunk(lats, lons, retries: int = 4, url: str = OPEN_METEO, **window):
    """Um pedido HTTP para vários pontos. `window` = past_days/forecast_days (API de
    forecast) ou start_date/end_date (API histórica)."""
    qs = urllib.parse.urlencode({
        "latitude":  ",".join(f"{x:.4f}" for x in lats),
        "longitude": ",".join(f"{x:.4f}" for x in lons),
        "hourly":    ",".join(HOURLY_VARS),
        "models":    "ecmwf_ifs025",
        "windspeed_unit": "ms",
        "timezone":  "GMT",                       # tudo em UTC, como o ERA5
        **window,
    })
    url = f"{url}?{qs}"
    last = None
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=120) as r:
                data = json.loads(r.read().decode())
            # 1 localização → dict; várias → lista. Normalizar para lista.
            return data if isinstance(data, list) else [data]
        except urllib.error.HTTPError as e:       # 429 = rate-limit (por minuto) → backoff longo
            last = e
            time.sleep((30 if e.code == 429 else 3) * (attempt + 1))
        except Exception as e:                    # noqa: BLE001
            last = e
            time.sleep(3 * (attempt + 1))
    raise RuntimeError(f"Open-Meteo falhou após {retries} tentativas: {last}")


def _loc_frame(gid: str, loc: dict) -> pl.DataFrame:
    """Constrói o frame meteo de UM ponto de grelha (schema ERA5)."""
    h = loc["hourly"]
    n = len(h["time"])
    spd = np.asarray(h["wind_speed_10m"], dtype=np.float32)
    wdir = np.asarray(h["wind_direction_10m"], dtype=np.float32)
    rad = np.deg2rad(wdir)
    # convenção meteorológica (direção = de onde sopra), igual ao ERA5:
    #   u (este) = -spd·sin(dir) ; v (norte) = -spd·cos(dir)
    u10 = (-spd * np.sin(rad)).astype(np.float32)
    v10 = (-spd * np.cos(rad)).astype(np.float32)
    return pl.DataFrame({
        "gid":       [gid] * n,
        "datetime":  h["time"],
        "t2m":       h["temperature_2m"],
        "d2m":       h["dew_point_2m"],
        "ssrd":      h["shortwave_radiation"],
        "u10":       u10,
        "v10":       v10,
        "tp":        h["precipitation"],
        "sp":        h["surface_pressure"],
        "sf":        [0.0] * n,                    # neve: fora do SERIES_COLS do modelo
        "rh":        h["relative_humidity_2m"],
        "wind_speed": spd,
        "wind_dir":  wdir,
    })


def _grid_points() -> pl.DataFrame:
    """cp4 → ponto de grelha 0.25° (resolução nativa do IFS → dedupe lossless)."""
    return (cp4_centroids()
            .with_columns([(pl.col("lat") / GRID).round() * GRID,
                           (pl.col("lon") / GRID).round() * GRID])
            .rename({"lat": "glat", "lon": "glon"})
            .with_columns((pl.col("glat").round(2).cast(pl.Utf8) + "_" +
                           pl.col("glon").round(2).cast(pl.Utf8)).alias("gid")))


def _chunk_size(n_days: float) -> int:
    """Nº de pontos por pedido p/ ficar abaixo do limite por-minuto do tier gratuito
    (o Open-Meteo conta 1 'call' por ponto × 10 variáveis × 14 dias)."""
    weight = len(HOURLY_VARS) / 10 * max(1.0, n_days / 14)
    return max(1, min(CHUNK, int(MINUTE_BUDGET / weight)))


def fetch_forecast(url: str = OPEN_METEO, **window) -> pl.DataFrame:
    """ECMWF IFS (cru, sem bias-correction) aos cp4, no schema ERA5.
    window = past_days/forecast_days (url=OPEN_METEO) ou start_date/end_date (url=HISTORICAL)."""
    cent = _grid_points()
    grid = cent.select(["gid", "glat", "glon"]).unique().sort("gid")
    gids, lats, lons = grid["gid"].to_list(), grid["glat"].to_list(), grid["glon"].to_list()
    if "start_date" in window:
        n_days = (date.fromisoformat(window["end_date"])
                  - date.fromisoformat(window["start_date"])).days + 1
    else:
        n_days = window.get("past_days", 0) + window.get("forecast_days", 7)
    chunk = _chunk_size(n_days)
    pause = SLEEP if chunk == CHUNK else 61.0      # pedidos pesados → 1 por minuto
    print(f"  {cent.height} cp4 → {len(gids)} pontos 0.25° | {window} | {chunk} pontos/pedido")

    frames = []
    for i in range(0, len(gids), chunk):
        sl = slice(i, i + chunk)
        locs = _fetch_chunk(lats[sl], lons[sl], url=url, **window)
        for gid, loc in zip(gids[sl], locs):
            frames.append(_loc_frame(gid, loc))
        print(f"  ...{min(i + chunk, len(gids))}/{len(gids)} pontos")
        if i + chunk < len(gids):
            time.sleep(pause)
    grid_df = pl.concat(frames)
    # reexpandir grelha → cp4 (join pelo gid)
    df = (cent.select(["cp4", "gid"])
          .join(grid_df, on="gid", how="left")
          .drop("gid"))
    # horas fora do arquivo do modelo vêm nulas/NaN → descartar
    df = df.filter(pl.col("t2m").is_not_null()
                   & pl.col("wind_speed").is_not_null()
                   & ~pl.col("wind_speed").is_nan())
    # datetime ISO (GMT, sem tz) → Datetime ns naive, igual ao ERA5
    df = df.with_columns(
        pl.col("datetime").str.to_datetime().cast(pl.Datetime("ns")),
        pl.col("cp4").cast(pl.Utf8),
        *[pl.col(c).cast(pl.Float32) for c in ERA5_COLS],
    ).select(["datetime", "cp4"] + ERA5_COLS).sort(["cp4", "datetime"])
    return df


# variáveis fisicamente não-negativas (após correção, faz clip)
_NONNEG = {"ssrd": None, "tp": None, "wind_speed": None, "rh": 100.0}


def _era5_end():
    return pl.scan_parquet(ERA5_PQ).select(pl.col("datetime").max()).collect().item()


def fit_bias(days: int = BIAS_DAYS) -> pl.DataFrame:
    """Offsets de bias-correction por cp4 × HORA-DO-DIA = média(ERA5) − média(IFS) nos
    últimos `days` dias do ERA5, com o IFS da API histórica do Open-Meteo (o arquivo da
    API de forecast só recua ~2 meses, que já não sobrepõe o ERA5). A hora-do-dia é
    essencial: variáveis como ssrd (radiação) têm ciclo diurno forte → um offset só na
    média (dominado pelos zeros noturnos) deixava os picos de meio-dia por corrigir e a
    fotovoltaica disparava. Alinha o IFS à climatologia ERA5 em que o modelo foi treinado.
    Grava BIAS_PQ (reutilizado por cada refresh)."""
    end = _era5_end().date()
    start = end - timedelta(days=days - 1)
    print(f"A ajustar bias-correction ERA5 vs IFS: {start} → {end}")
    fc = fetch_forecast(HISTORICAL, start_date=str(start), end_date=str(end))
    era = (pl.scan_parquet(ERA5_PQ)
           .filter(pl.col("datetime") >= fc["datetime"].min())
           .select(["datetime", "cp4"] + ERA5_COLS).collect())
    join = (fc.join(era, on=["datetime", "cp4"], how="inner", suffix="_era")
              .with_columns(pl.col("datetime").dt.hour().alias("_h")))
    print(f"  bias-correction (cp4×hora): {join.height} horas de sobreposição ERA5∩IFS")
    offs = join.group_by(["cp4", "_h"]).agg(
        [(pl.col(f"{c}_era").mean() - pl.col(c).mean()).alias(f"{c}_off") for c in ERA5_COLS])
    _atomic_write(offs, BIAS_PQ)
    return offs


def apply_bias(df: pl.DataFrame, offs: pl.DataFrame) -> pl.DataFrame:
    out = df.with_columns(pl.col("datetime").dt.hour().alias("_h")).join(
        offs, on=["cp4", "_h"], how="left")
    exprs = []
    for c in ERA5_COLS:
        adj = pl.col(c) + pl.col(f"{c}_off").fill_null(0.0)
        if c in _NONNEG:
            adj = adj.clip(0.0, _NONNEG[c])
        exprs.append(adj.cast(pl.Float32).alias(c))
    return out.with_columns(exprs).select(["datetime", "cp4"] + ERA5_COLS)


# ── Loja persistente + refresh por pedido ────────────────────────────────────────
# OUT_PQ acumula TODOS os forecasts já obtidos: cada fetch novo substitui as horas que
# cobre (a previsão mais recente ganha) e mantém o resto, para pedidos futuros
# reutilizarem o que já foi descarregado. STATE_JSON guarda o run ECMWF guardado.

_lock = threading.Lock()
_last_check = 0.0


def _atomic_write(df: pl.DataFrame, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.parquet")
    df.write_parquet(tmp)
    os.replace(tmp, path)


def _read_state() -> dict:
    try:
        return json.loads(STATE_JSON.read_text())
    except (FileNotFoundError, ValueError):
        return {}


def _merge_into_store(new: pl.DataFrame):
    if OUT_PQ.exists():
        old = pl.read_parquet(OUT_PQ)
        new = (pl.concat([new.with_columns(pl.lit(0, dtype=pl.Int8).alias("_p")),
                          old.with_columns(pl.lit(1, dtype=pl.Int8).alias("_p"))])
               .unique(subset=["datetime", "cp4"], keep="first", maintain_order=True)  # novo ganha
               .drop("_p"))
    _atomic_write(new.sort(["cp4", "datetime"]), OUT_PQ)


def latest_run() -> int:
    """Instante (unix) de inicialização do último run ECMWF IFS publicado no Open-Meteo.
    Pedido minúsculo (metadados) — é isto que se consulta a cada forecast."""
    with urllib.request.urlopen(RUN_META, timeout=15) as r:
        return int(json.loads(r.read().decode())["last_run_initialisation_time"])


def store_version() -> int:
    """Muda sempre que a loja é reescrita → os predictors reconstroem o painel."""
    try:
        return OUT_PQ.stat().st_mtime_ns
    except FileNotFoundError:
        return 0


def refresh(force: bool = False) -> dict:
    """Garante que a loja tem o forecast ECMWF mais recente. Chamado antes de cada
    forecast: consulta o run publicado (no máx. 1×/CHECK_SECONDS) e só descarrega se
    houver um run novo. Também preenche lacunas (servidor parado) pela API histórica.
    Nunca levanta: se o Open-Meteo falhar, serve-se com o que já está guardado."""
    global _last_check
    with _lock:
        state = _read_state()
        if not force and time.time() - _last_check < CHECK_SECONDS:
            return state
        _last_check = time.time()
        try:
            run = latest_run()
            if not force and state.get("run_init") == run:
                return state
            offs = pl.read_parquet(BIAS_PQ) if BIAS_PQ.exists() else fit_bias()

            today = datetime.now(timezone.utc).date()
            live_start = today - timedelta(days=PAST_DAYS)
            # lacuna entre o que já temos e a janela do fetch live → API histórica
            if "fetched_at" in state:
                gap_start = datetime.fromisoformat(state["fetched_at"]).date() - timedelta(days=PAST_DAYS)
            else:
                gap_start = (_era5_end() + timedelta(hours=1)).date()
            if gap_start < live_start:
                print(f"Weather: a preencher lacuna {gap_start} → {live_start - timedelta(days=1)}")
                hist = fetch_forecast(HISTORICAL, start_date=str(gap_start),
                                      end_date=str(live_start - timedelta(days=1)))
                _merge_into_store(apply_bias(hist, offs))

            print(f"Weather: run ECMWF {datetime.fromtimestamp(run, timezone.utc):%Y-%m-%d %H:%M}Z novo → a descarregar")
            live = fetch_forecast(OPEN_METEO, past_days=PAST_DAYS, forecast_days=FORECAST_DAYS)
            _merge_into_store(apply_bias(live, offs))
            state = {"run_init": run,
                     "run_init_utc": datetime.fromtimestamp(run, timezone.utc).isoformat(),
                     "fetched_at": datetime.now(timezone.utc).isoformat(),
                     "forecast_end": str(live["datetime"].max())}
            STATE_JSON.write_text(json.dumps(state, indent=2))
        except Exception as e:                    # noqa: BLE001
            print(f"Weather: refresh falhou ({e}) → a usar a loja existente")
        return state


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--refit-bias", action="store_true",
                    help="reajusta a bias-correction contra o ERA5 (ex.: após atualizar o ERA5)")
    args = ap.parse_args()
    if args.refit_bias:
        fit_bias()
    state = refresh(force=True)
    df = pl.read_parquet(OUT_PQ)
    print(f"OK → {OUT_PQ}  (run {state.get('run_init_utc')})")
    print(f"   {df.height} linhas | {df['cp4'].n_unique()} cp4 | "
          f"{df['datetime'].min()} → {df['datetime'].max()}")


if __name__ == "__main__":
    sys.exit(main())
