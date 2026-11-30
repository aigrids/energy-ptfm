"""
Forecast domains — what the foundational model can forecast, and how each
domain's training panel is assembled.

The spatio-temporal header (model.py) is target-agnostic: it forecasts a chosen
target channel of whatever dense panel [T, N, C] it is given, over whatever set
of N nodes. A *domain* packages, for one forecastable quantity:

  - the target series (parquet + column placed at channel 0),
  - the node set (cp4 / cp7 / substation / parish / national),
  - the known future covariates (ERA5 weather + OMIE price) on channels 1..C-1,
  - per-node coordinates (lat/lon) and static features.

All panels share the SERIES_COLS channel layout from `dataset.py`
(channel 0 = target, 1..9 = weather, 10 = price) so STDataset, the Normalizer
and every forecast head work unchanged across domains.

Status of each domain (see DOMAINS registry):
  cp4_consumption  READY   — production target (master_panel), 465 cp4, 16 months.
  substation_load  READY   — 397 substations, 2025-03→2026-04 (raw weather/price).
  cp7_consumption  LIMITED — 56k cp7 but only Feb-2024 (1 month) → forecaster
                             overfits Feb; the breadth is useful for pre-training,
                             not standalone day-ahead. Builder provided.
  ev_consumption   TODO    — needs parish/municipality centroids for coords and a
                             muni→cp4 weather join (cp4_municipality_map).
  national_*       TODO    — N=1 series → the spatial attention degenerates;
                             needs a separate temporal-only head, not this builder.
"""

from dataclasses import dataclass, field
from datetime import timedelta, timezone
from typing import Callable, Optional
import numpy as np
import polars as pl

from fm.dataset import SERIES_COLS, STATIC_COLS, Normalizer, PerCPNormalizer
from fm.paths import EREDES, PRICE, PROCESSED, WEATHER

WEATHER_COLS = SERIES_COLS[1:-1]          # t2m..wind_speed (9 cols), order matches SERIES_COLS
PRICE_COL    = SERIES_COLS[-1]            # price_eur_mwh

WEATHER_PQ  = WEATHER / "era5_land_portugal_cp4_2020_hoje.parquet"
FORECAST_PQ = WEATHER / "weather_forecast_cp4.parquet"   # ECMWF IFS (weather_forecast.py)
PRICE_PQ    = PRICE / "omie_price_pt_2020_hoje.parquet"


# ── Covariate sourcing (raw weather + price, for periods outside master_panel) ──

def load_cov_cp4(t_min, t_max) -> pl.DataFrame:
    """
    Build cp4-level known covariates (ERA5 weather + OMIE price) for [t_min, t_max].

    Returns long df: datetime_utc, cp4, <WEATHER_COLS>, price_eur_mwh.
    Weather is ERA5-Land reanalysis (passado); para timestamps já fora do arquivo
    ERA5 usa o FORECAST ECMWF IFS (FORECAST_PQ, bias-corrigido) — é isto que permite
    day-ahead com meteo *prevista*. ERA5 tem prioridade onde os dois coexistem.
    Price DATETIME is Iberian local (Europe/Madrid) → UTC, broadcast a todos os cp4.
    """
    def _read_weather(path):
        return (
            pl.read_parquet(path, columns=["datetime", "cp4"] + WEATHER_COLS)
            .rename({"datetime": "datetime_utc"})
            .with_columns(pl.col("datetime_utc").dt.replace_time_zone("UTC").dt.cast_time_unit("us"))
            .filter((pl.col("datetime_utc") >= t_min) & (pl.col("datetime_utc") <= t_max))
        )

    weather = _read_weather(WEATHER_PQ)
    if FORECAST_PQ.exists():
        fc = _read_weather(FORECAST_PQ)
        if fc.height:
            # coalesce: concat e manter 1 linha por (datetime,cp4), ERA5 (_p=0) primeiro
            weather = (
                pl.concat([weather.with_columns(pl.lit(0, dtype=pl.Int8).alias("_p")),
                           fc.with_columns(pl.lit(1, dtype=pl.Int8).alias("_p"))])
                .sort(["cp4", "datetime_utc", "_p"])
                .unique(subset=["datetime_utc", "cp4"], keep="first", maintain_order=True)
                .drop("_p")
            )

    price = (
        pl.read_parquet(PRICE_PQ, columns=["DATETIME", "PRICE_EUR_MWh"])
        .rename({"PRICE_EUR_MWh": PRICE_COL})
        # local Iberian → UTC (same convention as preprocessing.ipynb)
        .with_columns(
            pl.col("DATETIME").dt.replace_time_zone(
                "Europe/Madrid", ambiguous="earliest", non_existent="null")
            .dt.convert_time_zone("UTC").dt.cast_time_unit("us").alias("datetime_utc")
        )
        .drop_nulls("datetime_utc")
        .select(["datetime_utc", PRICE_COL])
        .unique(subset=["datetime_utc"])
    )

    return weather.join(price, on="datetime_utc", how="left")


def forecast_end():
    """Última hora (UTC) com forecast ECMWF guardado na loja, ou None."""
    if not FORECAST_PQ.exists():
        return None
    t = pl.scan_parquet(FORECAST_PQ).select(pl.col("datetime").max()).collect().item()
    return t.replace(tzinfo=timezone.utc) if t is not None else None


def _future_ts(t_max, extend_hours, step=timedelta(hours=1)):
    """Timestamps FUTUROS a acrescentar após o último alvo `t_max`: pelo menos
    `extend_hours` passos e, se a loja de forecast ECMWF for mais longe (alvo antigo,
    meteo de hoje), até ao fim dela — assim um pedido para amanhã usa a meteo prevista
    mais recente. extend_hours<=0 (treino) → []."""
    if extend_hours <= 0:
        return []
    end = t_max + step * extend_hours
    fe = forecast_end()
    if fe is not None:
        end = max(end, fe + timedelta(hours=1) - step)   # 15-min: os 4 quartos da última hora
    return [t_max + step * i for i in range(1, int((end - t_max) / step) + 1)]


def _extend_future_nodes(df, time_col, node_col, cp4_col, target_col, cov, fut_ts):
    """Acrescenta as horas FUTURAS `fut_ts` a um painel longo por-nó: para cada
    nó já presente em `df`, cria linhas com target=NULL e covariáveis
    = forecast (cov, juntado pelo cp4 do nó). Atributos estáticos do nó (cp4/lat/lon)
    são propagados. Devolve (df_estendido, fut_ts).

    Só usado em inferência (fut_ts não-vazio); o treino chama com extend_hours=0 e este
    helper nem corre → painéis de treino inalterados."""
    if not fut_ts:
        return df, []
    cov_cols = {"datetime_utc", *WEATHER_COLS, PRICE_COL}
    static_cols = [c for c in df.columns
                   if c not in cov_cols and c not in (time_col, target_col, node_col)]
    node_attrs = df.group_by(node_col).first().select([node_col, *static_cols])
    ft = pl.DataFrame({time_col: fut_ts}).with_columns(
        pl.col(time_col).cast(df.schema[time_col]))
    grid = node_attrs.join(ft, how="cross")
    futc = (grid.join(cov, left_on=[time_col, cp4_col],
                      right_on=["datetime_utc", "cp4"], how="left")
                .with_columns(pl.lit(None).cast(df.schema[target_col]).alias(target_col))
                .select(df.columns))
    return pl.concat([df, futc]), fut_ts


def _ts_frame(ts, dtype) -> pl.DataFrame:
    return pl.DataFrame({"datetime_utc": ts}).with_columns(pl.col("datetime_utc").cast(dtype))


# ── Generic panel finaliser (calendar + splits + normalizers) ──────────────────

def _finalize_panel(panel, static, coords, node_ids,
                    timestamps, train_end, val_end, test_start) -> dict:
    """
    Turn a dense raw panel [T, N, C] + metadata into the split dict that
    build_panel produces, so it is drop-in for STDataset.

    panel    : [T, N, C] raw (channel 0 = target, 1.. = covariates)
    static   : [N, S]    static features (zeros allowed)
    coords   : [N, 2]    lat/lon
    node_ids : list[str] ordered node identifiers (held under key "cp4s")
    """
    import pandas as pd

    # nº de passos com alvo observado (antes da interpolação apagar os NaN) — as horas
    # futuras (extend_hours) só têm covariáveis. Usado na inferência (context_window).
    obs = np.flatnonzero(~np.isnan(panel[:, :, 0]).all(axis=1))
    n_obs = int(obs[-1]) + 1 if obs.size else 0

    # channel-0 target: negatives → NaN (data errors), then interpolate all channels
    panel = panel.copy()
    panel[:, :, 0] = np.where(panel[:, :, 0] < 0, np.nan, panel[:, :, 0])
    # Observado e futuro interpolam-se em separado: senão o 1º valor futuro (forecast
    # ECMWF) era copiado para trás por todo o histórico de nós sem meteo observada (ex.:
    # municípios costeiros fora da máscara de terra do ERA5-Land), mudando previsões
    # históricas. Um (nó, canal) sem histórico também fica sem futuro → 0, como no treino.
    # Sem horas futuras (treino: n_obs == T) o comportamento é o de sempre.
    T, N, C = panel.shape
    obs_end = n_obs if 0 < n_obs < T else T
    for ni in range(N):
        for ci in range(C):
            s = panel[:obs_end, ni, ci]
            nans = np.isnan(s)
            if nans.any() and (~nans).any():
                s[nans] = np.interp(np.where(nans)[0], np.where(~nans)[0], s[~nans])
            if obs_end < T:
                if nans.all():
                    panel[obs_end:, ni, ci] = np.nan
                    continue
                f = panel[:, ni, ci]
                fn = np.isnan(f)
                if fn.any():
                    f[fn] = np.interp(np.where(fn)[0], np.where(~fn)[0], f[~fn])

    ts_pd  = pd.DatetimeIndex(np.array(timestamps))
    hours  = ts_pd.hour.to_numpy().astype(np.int64)
    dows   = ts_pd.dayofweek.to_numpy().astype(np.int64)
    months = (ts_pd.month - 1).to_numpy().astype(np.int64)

    def dt(s): return pd.Timestamp(s, tz="UTC")
    train_mask = ts_pd <= dt(train_end)
    val_mask   = (ts_pd > dt(train_end)) & (ts_pd <= dt(val_end))
    test_mask  = ts_pd >= dt(test_start)

    def split(mask):
        return dict(panel=panel[mask], static=static, coords=coords, cp4s=node_ids,
                    hours=hours[mask], dows=dows[mask], months=months[mask])

    splits = {"train": split(train_mask), "val": split(val_mask), "test": split(test_mask)}

    series_norm = Normalizer(); series_norm.fit(splits["train"]["panel"])
    cp_norm     = PerCPNormalizer(); cp_norm.fit(splits["train"]["panel"])
    static_norm = Normalizer(); static_norm.fit(static)
    splits.update(series_norm=series_norm, cp_norm=cp_norm, static_norm=static_norm,
                  cp4s=node_ids,
                  # full contiguous arrays — used by DomainPredictor at inference time
                  panel_full=panel, static_full=static, coords_full=coords,
                  timestamps=list(timestamps), hours=hours, dows=dows, months=months,
                  n_obs=n_obs)
    return splits


# ── Substation load domain ─────────────────────────────────────────────────────

def build_substation_panel(
    train_end="2026-01-31", val_end="2026-02-28", test_start="2026-03-01",
    min_coverage=0.80, extend_hours: int = 0,
) -> dict:
    """
    Substation hourly load forecasting panel.

    Nodes = substations; target = energy_kwh (channel 0). Weather/price covariates
    are joined via each substation's mapped cp4 (substation_cp4_map); per-node
    coordinates are that cp4's centroid (cp4_municipality_map). Substations whose
    cp4 lacks ERA5 coverage, or with <min_coverage temporal coverage, are dropped.
    """
    load = (
        pl.read_parquet(PROCESSED / "substation_load_hourly.parquet",
                        columns=["datetime_utc", "substation_code", "energy_kwh"])
        .with_columns(pl.col("datetime_utc").dt.cast_time_unit("us"))
    )
    smap = pl.read_parquet(PROCESSED / "substation_cp4_map.parquet",
                           columns=["substation_code", "cp4"])
    cp4xy = pl.read_parquet(PROCESSED / "cp4_municipality_map.parquet",
                            columns=["cp4", "lat", "lon"]).unique(subset=["cp4"])

    load = load.join(smap, on="substation_code", how="inner")  # attach cp4 for covariate join

    t_min, t_max = load["datetime_utc"].min(), load["datetime_utc"].max()
    fut_ts = _future_ts(t_max, extend_hours)
    cov = load_cov_cp4(t_min, fut_ts[-1] if fut_ts else t_max)  # [datetime_utc, cp4, weather, price]
    df  = load.join(cov, on=["datetime_utc", "cp4"], how="left")

    # keep substations with enough target coverage AND a known cp4 centroid
    timestamps = sorted(load["datetime_utc"].unique().to_list())
    T = len(timestamps)
    keep = (
        df.filter(pl.col("energy_kwh").is_not_null())
          .group_by("substation_code").len()
          .filter(pl.col("len") >= int(min_coverage * T))["substation_code"]
    )
    df = df.filter(pl.col("substation_code").is_in(keep))

    # interpolate gaps per node, all channels
    chans = ["energy_kwh"] + WEATHER_COLS + [PRICE_COL]
    df = df.sort(["substation_code", "datetime_utc"]).with_columns([
        pl.col(c).interpolate().forward_fill().backward_fill().over("substation_code")
        for c in chans
    ])

    nodes = sorted(df["substation_code"].unique().to_list())
    if fut_ts:                                        # horas futuras p/ day-ahead (meteo prevista)
        df, fut_ts = _extend_future_nodes(df, "datetime_utc", "substation_code", "cp4",
                                          "energy_kwh", cov, fut_ts)
        timestamps = timestamps + fut_ts
        T = len(timestamps)
    N, C, S = len(nodes), len(SERIES_COLS), len(STATIC_COLS)
    t_idx = {t: i for i, t in enumerate(timestamps)}
    n_idx = {c: i for i, c in enumerate(nodes)}
    ti = df["datetime_utc"].replace_strict(t_idx).to_numpy()
    ni = df["substation_code"].replace_strict(n_idx).to_numpy()

    panel = np.full((T, N, C), np.nan, dtype=np.float32)
    for ci, col in enumerate(chans):                # chans order == SERIES_COLS order
        panel[ti, ni, ci] = df[col].to_numpy()

    # coords = mapped cp4 centroid; static left as zeros (substations carry no cp4 statics)
    node_cp4 = df.group_by("substation_code").first().sort("substation_code")[["substation_code", "cp4"]]
    node_cp4 = node_cp4.join(cp4xy, on="cp4", how="left")
    coords = np.zeros((N, 2), dtype=np.float32)
    coords[:, 0] = np.nan_to_num(node_cp4["lat"].to_numpy(), nan=0.0)
    coords[:, 1] = np.nan_to_num(node_cp4["lon"].to_numpy(), nan=0.0)
    static = np.zeros((N, S), dtype=np.float32)
    static[:, STATIC_COLS.index("lat")] = coords[:, 0]
    static[:, STATIC_COLS.index("lon")] = coords[:, 1]

    return _finalize_panel(panel, static, coords, nodes,
                           timestamps, train_end, val_end, test_start)


# ── National series domain (N=1; one single-target model per source) ────────────

def build_national_panel(
    target_col: str,
    train_end="2025-10-31", val_end="2025-12-31", test_start="2026-01-01",
    extend_hours: int = 0,
) -> dict:
    """
    National hourly forecasting for one series (e.g. nat_inj_photovoltaics).

    N=1 node ("PT"): the spatial attention degenerates to identity but the model
    still trains. Covariates = national-mean ERA5 weather + OMIE price. One model
    per target column (single-target → no x_future leakage); call once per source.

    extend_hours>0 (só inferência): acrescenta horas FUTURAS após o último alvo, com
    target=NaN e covariáveis = forecast ECMWF (via load_cov_cp4) → permite day-ahead
    com meteo prevista. extend_hours=0 = comportamento de treino, intacto.
    """
    nat = (
        pl.read_parquet(PROCESSED / "national_hourly.parquet",
                        columns=["datetime_utc", target_col])
        .with_columns(pl.col("datetime_utc").dt.cast_time_unit("us"))
        .drop_nulls(target_col)
    )
    t_min, t_max = nat["datetime_utc"].min(), nat["datetime_utc"].max()
    fut_ts = _future_ts(t_max, extend_hours)
    cov = load_cov_cp4(t_min, fut_ts[-1] if fut_ts else t_max).group_by("datetime_utc").agg(
        [pl.col(c).mean() for c in WEATHER_COLS + [PRICE_COL]])   # national-mean covariates
    df = nat.join(cov, on="datetime_utc", how="left")
    if fut_ts:
        fut = (_ts_frame(fut_ts, nat.schema["datetime_utc"]).join(cov, on="datetime_utc", how="left")
                  .with_columns(pl.lit(None).cast(nat.schema[target_col]).alias(target_col))
                  .select(df.columns))
        df = pl.concat([df, fut])
    df = df.sort("datetime_utc")

    timestamps = df["datetime_utc"].to_list()
    chans = [target_col] + WEATHER_COLS + [PRICE_COL]
    panel = np.full((len(timestamps), 1, len(SERIES_COLS)), np.nan, dtype=np.float32)
    for ci, col in enumerate(chans):
        panel[:, 0, ci] = df[col].to_numpy()

    coords = np.array([[39.5, -8.0]], dtype=np.float32)            # Portugal mainland centroid
    static = np.zeros((1, len(STATIC_COLS)), dtype=np.float32)
    static[0, STATIC_COLS.index("lat")] = 39.5; static[0, STATIC_COLS.index("lon")] = -8.0
    return _finalize_panel(panel, static, coords, ["PT"],
                           timestamps, train_end, val_end, test_start)


# ── Electricity price domain (OMIE / MIBEL-PT, N=1) ─────────────────────────────

def build_price_panel(
    train_end="2025-10-31", val_end="2025-12-31", test_start="2026-01-01",
    extend_hours: int = 0,
) -> dict:
    """
    Day-ahead do PREÇO grossista (OMIE, mercado ibérico, zona PT). N=1 nó ("PT").

    ALVO = preço (canal 0). Covariáveis = meteo nacional-média (canais 1..9) —
    vento/sol movem a ordem de mérito → preço. **O canal-preço (10) é ZERADO** para
    não vazar o preço futuro como covariável (o x_future usa os canais 1:; com o
    preço lá dentro o modelo "via" o alvo do futuro). O nome do alvo ('omie_price')
    está fora do SERIES_COLS de propósito → target_idx cai em 0 (canal do alvo).

    extend_hours>0: acrescenta horas futuras (preço=NaN, meteo=forecast ECMWF) para
    day-ahead. Negativos do preço (~2.7% das horas) são interpolados pelo finalizador
    (limitação conhecida) e a previsão é clipada a 0 no serving.
    """
    price = (
        pl.read_parquet(PRICE_PQ, columns=["DATETIME", "PRICE_EUR_MWh"])
        .with_columns(
            pl.col("DATETIME").dt.replace_time_zone(
                "Europe/Madrid", ambiguous="earliest", non_existent="null")
            .dt.convert_time_zone("UTC").dt.cast_time_unit("us").alias("datetime_utc"))
        .drop_nulls("datetime_utc")
        .select(["datetime_utc", "PRICE_EUR_MWh"]).unique(subset=["datetime_utc"])
        .rename({"PRICE_EUR_MWh": "omie_price"})
    )
    t_min, t_max = price["datetime_utc"].min(), price["datetime_utc"].max()
    fut_ts = _future_ts(t_max, extend_hours)
    cov = load_cov_cp4(t_min, fut_ts[-1] if fut_ts else t_max).group_by("datetime_utc").agg(
        [pl.col(c).mean() for c in WEATHER_COLS])            # meteo nacional-média (SEM preço)
    df = price.join(cov, on="datetime_utc", how="left")
    if fut_ts:
        fut = (_ts_frame(fut_ts, price.schema["datetime_utc"]).join(cov, on="datetime_utc", how="left")
                  .with_columns(pl.lit(None).cast(price.schema["omie_price"]).alias("omie_price"))
                  .select(df.columns))
        df = pl.concat([df, fut])
    df = df.sort("datetime_utc")

    timestamps = df["datetime_utc"].to_list()
    panel = np.full((len(timestamps), 1, len(SERIES_COLS)), np.nan, dtype=np.float32)
    panel[:, 0, 0] = df["omie_price"].to_numpy()             # ch0 = alvo (preço)
    for wi, wc in enumerate(WEATHER_COLS):
        panel[:, 0, 1 + wi] = df[wc].to_numpy()              # ch1..9 = meteo
    panel[:, 0, len(SERIES_COLS) - 1] = 0.0                  # ch10 = preço-covariável ZERADO (anti-leak)

    coords = np.array([[39.5, -8.0]], dtype=np.float32)
    static = np.zeros((1, len(STATIC_COLS)), dtype=np.float32)
    static[0, STATIC_COLS.index("lat")] = 39.5; static[0, STATIC_COLS.index("lon")] = -8.0
    return _finalize_panel(panel, static, coords, ["PT"],
                           timestamps, train_end, val_end, test_start)


# ── EV charging domain (municipality-level) ─────────────────────────────────────

def build_ev_panel(
    train_end="2025-09-30", val_end="2025-11-30", test_start="2025-12-01",
    min_coverage=0.80, extend_hours: int = 0,
) -> dict:
    """
    EV charging consumption forecasting, aggregated parish → municipality.

    Nodes = municipalities; target = summed ev_energy_kwh. Coordinates = the
    municipality centroid (mean of its cp4 centroids); weather/price come from a
    representative cp4 of that municipality (matched by name, case-insensitive).
    """
    ev = (
        pl.read_parquet(PROCESSED / "ev_consumption_hourly.parquet",
                        columns=["datetime_utc", "municipality", "ev_energy_kwh"])
        .with_columns([pl.col("datetime_utc").dt.cast_time_unit("us"),
                       pl.col("municipality").str.to_lowercase().alias("mkey")])
        .group_by(["datetime_utc", "mkey"]).agg(pl.col("ev_energy_kwh").sum())
    )

    cm = (
        pl.read_parquet(PROCESSED / "cp4_municipality_map.parquet",
                        columns=["cp4", "lat", "lon", "municipality"])
        .with_columns(pl.col("municipality").str.to_lowercase().alias("mkey"))
    )
    centroid = cm.group_by("mkey").agg([pl.col("lat").mean(), pl.col("lon").mean(),
                                        pl.col("cp4").first().alias("rep_cp4")])
    ev = ev.join(centroid, on="mkey", how="inner")               # drops munis with no map match

    t_min, t_max = ev["datetime_utc"].min(), ev["datetime_utc"].max()
    fut_ts = _future_ts(t_max, extend_hours)
    cov = load_cov_cp4(t_min, fut_ts[-1] if fut_ts else t_max)    # per-cp4 weather/price
    ev = ev.join(cov, left_on=["datetime_utc", "rep_cp4"], right_on=["datetime_utc", "cp4"], how="left")

    timestamps = sorted(ev["datetime_utc"].unique().to_list())
    T = len(timestamps)
    keep = (ev.filter(pl.col("ev_energy_kwh").is_not_null())
              .group_by("mkey").len().filter(pl.col("len") >= int(min_coverage * T))["mkey"])
    ev = ev.filter(pl.col("mkey").is_in(keep))

    chans = ["ev_energy_kwh"] + WEATHER_COLS + [PRICE_COL]
    ev = ev.sort(["mkey", "datetime_utc"]).with_columns(
        [pl.col(c).interpolate().forward_fill().backward_fill().over("mkey") for c in chans])

    nodes = sorted(ev["mkey"].unique().to_list())
    if fut_ts:                                        # horas futuras p/ day-ahead (meteo prevista)
        ev, fut_ts = _extend_future_nodes(ev, "datetime_utc", "mkey", "rep_cp4",
                                          "ev_energy_kwh", cov, fut_ts)
        timestamps = timestamps + fut_ts
        T = len(timestamps)
    N, C, S = len(nodes), len(SERIES_COLS), len(STATIC_COLS)
    t_idx = {t: i for i, t in enumerate(timestamps)}; n_idx = {c: i for i, c in enumerate(nodes)}
    ti = ev["datetime_utc"].replace_strict(t_idx).to_numpy()
    ni = ev["mkey"].replace_strict(n_idx).to_numpy()
    panel = np.full((T, N, C), np.nan, dtype=np.float32)
    for ci, col in enumerate(chans):
        panel[ti, ni, ci] = ev[col].to_numpy()

    meta = ev.group_by("mkey").first().sort("mkey")
    coords = np.zeros((N, 2), dtype=np.float32)
    coords[:, 0] = np.nan_to_num(meta["lat"].to_numpy()); coords[:, 1] = np.nan_to_num(meta["lon"].to_numpy())
    static = np.zeros((N, S), dtype=np.float32)
    static[:, STATIC_COLS.index("lat")] = coords[:, 0]; static[:, STATIC_COLS.index("lon")] = coords[:, 1]
    return _finalize_panel(panel, static, coords, nodes,
                           timestamps, train_end, val_end, test_start)


# ── 15-min domains (resolução nativa: subestações + nacionais) ──────────────────
# O alvo vem do RAW a 15 min; as covariáveis (meteo/preço) são horárias → repetidas
# dentro da hora (mantém-se válido: o tempo quase não muda em 15 min). Reusa o
# _finalize_panel (agnóstico à resolução). Treina-se com patch_len=96 (=1 dia),
# contexto 1344 (=14 dias) e previsão 96 (=24h) → mesmo nº de tokens que o horário.
ER_DIR = EREDES


def _cov_15m(t_min, t_max, df15):
    """Junta covariáveis horárias (nacional-média) a um df de timeline 15-min,
    propagando o valor da hora para os 4 quartos."""
    cov = load_cov_cp4(t_min, t_max).group_by("datetime_utc").agg(
        [pl.col(c).mean() for c in WEATHER_COLS + [PRICE_COL]])
    cov = cov.rename({"datetime_utc": "_h"})
    return (df15.with_columns(pl.col("datetime_utc").dt.truncate("1h").alias("_h"))
                .join(cov, on="_h", how="left").drop("_h"))


def build_national_15m(csv: str, col: str,
                       train_end="2025-10-31", val_end="2025-12-31",
                       test_start="2026-01-01", extend_hours: int = 0,
                       active_cov=None) -> dict:
    """Painel nacional a 15 min (N=1). `csv` = ficheiro raw E-Redes, `col` = coluna alvo."""
    raw = pl.read_csv(ER_DIR / csv, separator=";", infer_schema_length=0)
    tgt = (raw.select(["Date/Time", col])
           .with_columns(
               pl.col("Date/Time").str.to_datetime(format="%Y-%m-%dT%H:%M:%S%z", time_unit="us")
               .dt.convert_time_zone("UTC").alias("datetime_utc"),
               pl.col(col).cast(pl.Float64, strict=False).alias("y"))
           .drop_nulls(["datetime_utc", "y"]).select(["datetime_utc", "y"])
           .unique("datetime_utc").sort("datetime_utc"))
    t_min, t_max = tgt["datetime_utc"].min(), tgt["datetime_utc"].max()
    # extend_hours = nº de passos FUTUROS de 15 min (target=NaN, covariáveis=forecast)
    fut_ts = _future_ts(t_max, extend_hours, step=timedelta(minutes=15))
    end = fut_ts[-1] if fut_ts else t_max
    full = pl.datetime_range(t_min, end, interval="15m", time_zone="UTC", eager=True)
    df = pl.DataFrame({"datetime_utc": full}).with_columns(pl.col("datetime_utc").dt.cast_time_unit("us"))
    df = df.join(tgt, on="datetime_utc", how="left")
    df = _cov_15m(t_min, end, df).sort("datetime_utc")

    timestamps = df["datetime_utc"].to_list()
    chans = ["y"] + WEATHER_COLS + [PRICE_COL]
    panel = np.full((len(timestamps), 1, len(SERIES_COLS)), np.nan, dtype=np.float32)
    for ci, c in enumerate(chans):
        panel[:, 0, ci] = df[c].to_numpy()
    panel = _mask_cov(panel, active_cov)                 # só os drivers físicos do domínio
    coords = np.array([[39.5, -8.0]], dtype=np.float32)
    static = np.zeros((1, len(STATIC_COLS)), dtype=np.float32)
    static[0, STATIC_COLS.index("lat")] = 39.5; static[0, STATIC_COLS.index("lon")] = -8.0
    return _finalize_panel(panel, static, coords, ["PT"], timestamps, train_end, val_end, test_start)


def build_substation_15m(train_end="2026-01-31", val_end="2026-02-28",
                         test_start="2026-03-01", min_coverage=0.80,
                         extend_hours: int = 0, active_cov=None) -> dict:
    """Painel de subestações a 15 min (alvo nativo dos diagramas de carga)."""
    files = sorted(ER_DIR.glob("diagrama_carga_subestacao_*.csv"))
    parts = []
    for f in files:
        parts.append(pl.read_csv(f, separator=";", infer_schema_length=0)
                     .select(["Código Subestação", "Data/Hora", "Energia (kWh)"]))
    load = (pl.concat(parts)
            .rename({"Código Subestação": "substation_code", "Data/Hora": "dt",
                     "Energia (kWh)": "energy_kwh"})
            .with_columns(
                pl.col("dt").str.to_datetime(format="%Y-%m-%dT%H:%M:%S%z", time_unit="us")
                .dt.convert_time_zone("UTC").alias("datetime_utc"),
                pl.col("energy_kwh").cast(pl.Float64, strict=False))
            .drop_nulls(["datetime_utc", "energy_kwh"])
            .select(["datetime_utc", "substation_code", "energy_kwh"])
            .unique(["datetime_utc", "substation_code"]))
    smap = pl.read_parquet(PROCESSED / "substation_cp4_map.parquet",
                           columns=["substation_code", "cp4"])
    cp4xy = pl.read_parquet(PROCESSED / "cp4_municipality_map.parquet",
                            columns=["cp4", "lat", "lon"]).unique("cp4")
    load = load.join(smap, on="substation_code", how="inner")
    t_min, t_max = load["datetime_utc"].min(), load["datetime_utc"].max()

    timestamps = sorted(load["datetime_utc"].unique().to_list()); T = len(timestamps)
    keep = (load.group_by("substation_code").len()
            .filter(pl.col("len") >= int(min_coverage * T))["substation_code"])
    load = load.filter(pl.col("substation_code").is_in(keep))
    # covariáveis: meteo/preço por cp4 (horário) → 15 min
    cov = load_cov_cp4(t_min, t_max)
    load = (load.with_columns(pl.col("datetime_utc").dt.truncate("1h").alias("_h"))
                .join(cov.rename({"datetime_utc": "_h"}), on=["_h", "cp4"], how="left").drop("_h"))
    chans = ["energy_kwh"] + WEATHER_COLS + [PRICE_COL]
    load = load.sort(["substation_code", "datetime_utc"]).with_columns(
        [pl.col(c).interpolate().forward_fill().backward_fill().over("substation_code") for c in chans])

    nodes = sorted(load["substation_code"].unique().to_list())
    fut_ts = _future_ts(t_max, extend_hours, step=timedelta(minutes=15))
    if fut_ts:                                        # passos futuros de 15 min p/ day-ahead
        ncp4 = load.group_by("substation_code").agg(pl.col("cp4").first())   # nó → cp4
        ft = pl.DataFrame({"datetime_utc": fut_ts}).with_columns(
            pl.col("datetime_utc").cast(load.schema["datetime_utc"]))
        covf = load_cov_cp4(t_max, fut_ts[-1])
        futg = (ncp4.join(ft, how="cross")
                .with_columns(pl.col("datetime_utc").dt.truncate("1h").alias("_h"))
                .join(covf.rename({"datetime_utc": "_h"}), on=["_h", "cp4"], how="left").drop("_h")
                .with_columns(pl.lit(None).cast(load.schema["energy_kwh"]).alias("energy_kwh"))
                .select(load.columns))
        load = pl.concat([load, futg])
        timestamps = timestamps + fut_ts; T = len(timestamps)
    N, C, S = len(nodes), len(SERIES_COLS), len(STATIC_COLS)
    t_idx = {t: i for i, t in enumerate(timestamps)}; n_idx = {c: i for i, c in enumerate(nodes)}
    ti = load["datetime_utc"].replace_strict(t_idx).to_numpy()
    ni = load["substation_code"].replace_strict(n_idx).to_numpy()
    panel = np.full((T, N, C), np.nan, dtype=np.float32)
    for ci, c in enumerate(chans):
        panel[ti, ni, ci] = load[c].to_numpy()
    ncp4 = load.group_by("substation_code").first().sort("substation_code").join(cp4xy, on="cp4", how="left")
    coords = np.zeros((N, 2), dtype=np.float32)
    coords[:, 0] = np.nan_to_num(ncp4["lat"].to_numpy()); coords[:, 1] = np.nan_to_num(ncp4["lon"].to_numpy())
    static = np.zeros((N, S), dtype=np.float32)
    static[:, STATIC_COLS.index("lat")] = coords[:, 0]; static[:, STATIC_COLS.index("lon")] = coords[:, 1]
    panel = _mask_cov(panel, active_cov)                 # só os drivers físicos do domínio
    return _finalize_panel(panel, static, coords, nodes, timestamps, train_end, val_end, test_start)


# Drivers FÍSICOS por domínio (covariáveis ATIVAS; as outras são zeradas no painel,
# em treino E serving). Mata efeitos cruzados (ex.: vento não pode mexer o consumo se
# o consumo não recebe vento) e obriga cada domínio a usar o seu driver real.
COV15 = {
    "national_wind_15m":       ["u10", "v10", "wind_speed"],
    "national_pv_15m":         ["ssrd", "t2m"],
    "national_hydro_15m":      ["tp"],               # day-ahead hídrico ~ despacho → quase nada
    "national_cons_total_15m": ["t2m", "rh"],
    "substation_load_15m":     ["t2m", "rh"],
}


def _mask_cov(panel, active_cov):
    """Zera as covariáveis (canais 1..C-1) que NÃO estão em active_cov. Mantém ch0 (alvo)."""
    if not active_cov:
        return panel
    keep = {SERIES_COLS.index(c) for c in active_cov}
    for ci in range(1, panel.shape[2]):
        if ci not in keep:
            panel[:, :, ci] = 0.0
    return panel


_INJ = "energia-injetada-na-rede-de-distribuicao.csv"
_NAT15 = {
    "national_wind_15m":       (_INJ, "Wind (kWh)"),
    "national_pv_15m":         (_INJ, "Photovoltaics (kWh)"),
    "national_hydro_15m":      (_INJ, "Hydro (kWh)"),
    "national_cons_total_15m": ("consumo-total-nacional.csv", "Total (kWh)"),
}


def _nat15_builder(csv, col, active):
    return lambda **kw: build_national_15m(csv, col, active_cov=active, **kw)


# ── Registry ────────────────────────────────────────────────────────────────────

@dataclass
class DomainConfig:
    name:        str
    target_cols: list                       # series channels to forecast (idx into SERIES_COLS-style panel)
    unit:        str
    status:      str                        # READY | LIMITED | TODO
    builder:     Optional[Callable] = None
    note:        str = ""


DOMAINS = {
    "cp4_consumption": DomainConfig(
        "cp4_consumption", ["active_energy_kwh"], "kWh", "READY",
        note="Production target. Use dataset.build_panel(master_panel). 465 cp4, 16 months.",
    ),
    "substation_load": DomainConfig(
        "substation_load", ["energy_kwh"], "kWh", "READY", build_substation_panel,
        note="397 substations, 2025-03→2026-04. Covariates from raw weather/price via cp4 map.",
    ),
    "cp7_consumption": DomainConfig(
        "cp7_consumption", ["active_energy_kwh"], "kWh", "LIMITED",
        note="56k cp7 but only Feb-2024 → standalone forecaster overfits Feb. "
             "Use dataset.build_cp7_pretrain_panel; breadth is for pre-training.",
    ),
    "ev_consumption": DomainConfig(
        "ev_consumption", ["ev_energy_kwh"], "kWh", "READY", build_ev_panel,
        note="Parish→municipality aggregated, 2025-02→2026-01. Coords = muni centroid; "
             "weather/price via a representative cp4 of the municipality.",
    ),
    "price": DomainConfig(
        "price", ["omie_price"], "EUR/MWh", "READY",
        lambda **kw: build_price_panel(**kw),
        note="Preço grossista OMIE (MIBEL-PT), N=1. Alvo=preço (ch0); covariáveis=meteo "
             "nacional (ch1-9); canal-preço (ch10) zerado p/ não vazar o futuro.",
    ),
    # National renewables/production: one single-target model per source (N=1).
    "national_pv": DomainConfig(
        "national_pv", ["nat_inj_photovoltaics"], "kWh", "READY",
        lambda **kw: build_national_panel("nat_inj_photovoltaics", **kw),
        note="National photovoltaic injection. N=1; national-mean weather covariates.",
    ),
    "national_wind": DomainConfig(
        "national_wind", ["nat_inj_wind"], "kWh", "READY",
        lambda **kw: build_national_panel("nat_inj_wind", **kw),
        note="National wind injection. N=1.",
    ),
    "national_hydro": DomainConfig(
        "national_hydro", ["nat_inj_hydro"], "kWh", "READY",
        lambda **kw: build_national_panel("nat_inj_hydro", **kw),
        note="National hydro injection. N=1.",
    ),
}


# ── National extra headers: consumo por nível de tensão + produção agregada ──────
# Todos N=1, mesma fonte (national_hourly) e mesmo builder build_national_panel.
# Unidade = kWh (confirmado 2026-06-18 vs realidade de PT: nat_cons_total mean
# 5.95e6 = 5.95 GW médio = consumo real; nat_inj_wind 1.5e6 = 1.5 GW eólica.
# "MWh" daria valores 1000× absurdos → era um erro de rótulo, agora corrigido).
def _national_builder(col: str) -> Callable:
    """Factory (closure segura p/ late-binding) p/ um domínio nacional N=1."""
    return lambda **kw: build_national_panel(col, **kw)


_NATIONAL_EXTRA = {
    # consumo por nível de tensão
    # NB (2026-06-18): os tiers são níveis de tensão da rede (LV/MV/HV/VHV), confirmado
    # por magnitude vs consumo-total-nacional.csv — NÃO BTN/BTE/MT/AT como antes rotulado.
    "national_cons_total":  ("nat_cons_total",  "Consumo nacional total."),
    "national_cons_low":    ("nat_cons_low",    "Consumo Low Voltage / BT (toda a baixa tensão)."),
    "national_cons_medium": ("nat_cons_medium", "Consumo Medium Voltage / MT (média tensão)."),
    "national_cons_high":   ("nat_cons_high",   "Consumo High Voltage / AT (alta tensão)."),
    "national_cons_very":   ("nat_cons_very",   "Consumo Very High Voltage / MAT (muito alta tensão)."),
    # produção agregada
    "national_prod_total":   ("nat_prod_total",        "Produção nacional total."),
    "national_prod_market":  ("nat_prod_market",       "Produção em regime de mercado (ordinário)."),
    "national_prod_special": ("nat_prod_special",      "Produção em regime especial (PRE)."),
    "national_cogeneration": ("nat_inj_cogeneration",  "Injeção de cogeração."),
    "national_other":        ("nat_inj_other",         "Injeção de outras fontes."),
    "national_distribution": ("nat_inj_distribution",  "Injeção total na distribuição."),
}
for _name, (_col, _note) in _NATIONAL_EXTRA.items():
    DOMAINS[_name] = DomainConfig(
        _name, [_col], "kWh", "READY", _national_builder(_col),
        note=_note + " N=1; covariáveis = média nacional ERA5 + OMIE.",
    )

# Domínios a 15 MINUTOS (alvo nativo 15-min). Treinar com CTX_LEN=1344 PRED_LEN=96
# PATCH_LEN=96 (ver train_domain.py). target_col fora do SERIES_COLS → idx 0.
for _n, (_csv, _col) in _NAT15.items():
    DOMAINS[_n] = DomainConfig(_n, ["y"], "kWh", "READY", _nat15_builder(_csv, _col, COV15.get(_n)),
                               note=f"15-min nacional ({_col}) do raw E-Redes. N=1.")
DOMAINS["substation_load_15m"] = DomainConfig(
    "substation_load_15m", ["energy_kwh"], "kWh", "READY",
    lambda **kw: build_substation_15m(active_cov=COV15["substation_load_15m"], **kw),
    note="Subestações a 15 min (diagramas de carga nativos).")
