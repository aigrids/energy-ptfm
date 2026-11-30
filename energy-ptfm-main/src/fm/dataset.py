"""
Dataset utilities for the Spatial-Temporal Transformer pre-training and fine-tuning.

Data layout
-----------
The master_panel is pivoted into a dense tensor  [T, N, C]  (time × CPs × features)
so that each training sample is a contiguous slice along the time axis,
containing ALL CPs — required for spatial attention.

Features
--------
Series (C = 11, time-varying):
  0  active_energy_kwh
  1  t2m          2  d2m     3  ssrd
  4  u10          5  v10     6  tp
  7  sp           8  rh      9  wind_speed
  10 price_eur_mwh

Static (S = 7, per CP):
  0  total_cpes   1  smart_meter_pct  2  upac_power_kw
  3  upac_count   4  ev_station_count 5  lat   6  lon

Calendar (derived from timestamps, used as embedding indices):
  hour [0-23], day_of_week [0-6], month [0-11]
"""

from pathlib import Path
from typing import Tuple, Optional
import numpy as np
import polars as pl
import torch
from torch.utils.data import Dataset

SERIES_COLS = [
    "active_energy_kwh",
    "t2m", "d2m", "ssrd", "u10", "v10", "tp", "sp", "rh", "wind_speed",
    "price_eur_mwh",
]
STATIC_COLS = [
    "total_cpes", "smart_meter_pct", "upac_power_kw",
    "upac_count", "ev_station_count", "lat", "lon",
]
COORD_COLS  = ["lat", "lon"]   # subset of STATIC_COLS used for spatial embedding


# ── Normalization stats ───────────────────────────────────────────────────────

class Normalizer:
    """Z-score normalizer fit on training data, applied consistently everywhere."""

    def __init__(self):
        self.mean: Optional[np.ndarray] = None  # [C]
        self.std:  Optional[np.ndarray] = None  # [C]

    def fit(self, data: np.ndarray):
        """data: [T, N, C] or [any, C] — fit mean/std along all axes except last."""
        flat = data.reshape(-1, data.shape[-1])
        self.mean = np.nanmean(flat, axis=0).astype(np.float32)
        self.std  = np.nanstd(flat,  axis=0).astype(np.float32)
        self.std  = np.where(self.std < 1e-6, 1.0, self.std)

    def transform(self, data: np.ndarray) -> np.ndarray:
        return ((data - self.mean) / self.std).astype(np.float32)

    def inverse_transform_channel0(self, data: np.ndarray) -> np.ndarray:
        """Denormalize only the first channel (active_energy_kwh)."""
        return data * self.std[0] + self.mean[0]

    def inverse_transform_channel(self, data: np.ndarray, ch: int) -> np.ndarray:
        """Denormalize an arbitrary channel `ch`."""
        return data * self.std[ch] + self.mean[ch]

    def save(self, path):
        np.savez(path, mean=self.mean, std=self.std)

    @classmethod
    def load(cls, path):
        d = np.load(path)
        n = cls()
        n.mean, n.std = d["mean"], d["std"]
        return n


class PerCPNormalizer:
    """Per-CP z-score normalizer. mean/std shape: [N, C], fit along the time axis."""

    def __init__(self):
        self.mean: Optional[np.ndarray] = None  # [N, C]
        self.std:  Optional[np.ndarray] = None  # [N, C]

    def fit(self, panel: np.ndarray):
        """panel: [T, N, C] — fit per-CP mean/std along axis 0 (time)."""
        self.mean = np.nanmean(panel, axis=0).astype(np.float32)  # [N, C]
        self.std  = np.nanstd(panel,  axis=0).astype(np.float32)  # [N, C]
        self.std  = np.where(self.std < 1e-6, 1.0, self.std)

    def transform(self, panel: np.ndarray) -> np.ndarray:
        """panel: [T, N, C] → [T, N, C], each CP normalised to its own mean/std."""
        return ((panel - self.mean[None]) / self.std[None]).astype(np.float32)

    def save(self, path):
        np.savez(path, mean=self.mean, std=self.std)

    @classmethod
    def load(cls, path):
        d = np.load(path)
        n = cls()
        n.mean, n.std = d["mean"], d["std"]
        return n


# ── Panel builder ─────────────────────────────────────────────────────────────

def build_panel(
    parquet_path: Path,
    train_end_str: str,
    val_end_str:   str,
    test_start_str: str,
    val_holdout_start_str: str = None,
    val_holdout_end_str:   str = None,
) -> dict:
    """
    Load master_panel, pivot to dense tensors, return split dict.

    Returns
    -------
    dict with keys: train / val / test  (or train_pre / train_post / val / test
    when val_holdout_start_str is provided — val is carved out of training range)
    Each value is a dict:
      panel   : np.ndarray [T, N, C]  — raw (unnormalised) series features
      static  : np.ndarray [N, S]     — static CP features
      coords  : np.ndarray [N, 2]     — lat/lon
      cp4s    : list[str]             — ordered CP4 identifiers
      hours   : np.ndarray [T]        — hour-of-day
      dows    : np.ndarray [T]        — day-of-week
      months  : np.ndarray [T]        — month (0-indexed)
    Also contains:
      normalizer : Normalizer fit on train split
      static_norm: Normalizer fit on train static features
    """
    import datetime

    df = (
        pl.read_parquet(parquet_path)
        .select(["datetime_utc", "cp4"] + SERIES_COLS + STATIC_COLS)
        .sort(["cp4", "datetime_utc"])
    )

    cp4s = sorted(df["cp4"].unique().to_list())
    n_cps = len(cp4s)
    cp4_idx = {c: i for i, c in enumerate(cp4s)}

    # Unique sorted timestamps
    timestamps = sorted(df["datetime_utc"].unique().to_list())
    t_idx = {t: i for i, t in enumerate(timestamps)}
    T = len(timestamps)

    # Build dense panel [T, N, C]
    C = len(SERIES_COLS)
    S = len(STATIC_COLS)
    panel  = np.full((T, n_cps, C), np.nan, dtype=np.float32)
    static = np.zeros((n_cps, S), dtype=np.float32)

    for row in df.iter_rows(named=True):
        ti = t_idx[row["datetime_utc"]]
        ni = cp4_idx[row["cp4"]]
        for ci, col in enumerate(SERIES_COLS):
            v = row[col]
            panel[ti, ni, ci] = v if v is not None else np.nan
        for si, col in enumerate(STATIC_COLS):
            v = row[col]
            static[ni, si] = v if v is not None else 0.0

    # Consumo negativo → NaN (erros de dados; será interpolado abaixo)
    panel[:, :, 0] = np.where(panel[:, :, 0] < 0, np.nan, panel[:, :, 0])

    # Interpolação linear dos NaN ao longo do tempo por CP e feature
    for ni in range(n_cps):
        for ci in range(C):
            series = panel[:, ni, ci]
            nans   = np.isnan(series)
            if nans.any() and (~nans).any():
                series[nans] = np.interp(
                    np.where(nans)[0], np.where(~nans)[0], series[~nans]
                )
                panel[:, ni, ci] = series

    # Calendar arrays
    ts_np  = np.array(timestamps)
    import pandas as pd
    ts_pd  = pd.DatetimeIndex(ts_np)
    hours  = ts_pd.hour.to_numpy().astype(np.int64)
    dows   = ts_pd.dayofweek.to_numpy().astype(np.int64)
    months = (ts_pd.month - 1).to_numpy().astype(np.int64)  # 0-indexed

    # Split indices
    def dt(s):
        return pd.Timestamp(s, tz="UTC")

    test_mask = ts_pd >= dt(test_start_str)

    def split(mask):
        return dict(
            panel  = panel[mask],
            static = static,
            coords = static[:, [STATIC_COLS.index("lat"), STATIC_COLS.index("lon")]],
            cp4s   = cp4s,
            hours  = hours[mask],
            dows   = dows[mask],
            months = months[mask],
        )

    if val_holdout_start_str is not None:
        # Val is carved from within training; training is split in two contiguous chunks.
        holdout_mask    = (ts_pd >= dt(val_holdout_start_str)) & (ts_pd <= dt(val_holdout_end_str))
        train_pre_mask  = ts_pd < dt(val_holdout_start_str)
        train_post_mask = (ts_pd > dt(val_holdout_end_str)) & (ts_pd <= dt(train_end_str))
        splits = {
            "train_pre":  split(train_pre_mask),
            "train_post": split(train_post_mask),
            "val":        split(holdout_mask),
            "test":       split(test_mask),
        }
        train_panel_combined = np.concatenate(
            [splits["train_pre"]["panel"], splits["train_post"]["panel"]], axis=0
        )
    else:
        train_mask = ts_pd <= dt(train_end_str)
        val_mask   = (ts_pd > dt(train_end_str)) & (ts_pd <= dt(val_end_str))
        splits = {
            "train": split(train_mask),
            "val":   split(val_mask),
            "test":  split(test_mask),
        }
        train_panel_combined = splits["train"]["panel"]

    # Fit normalizers on train only
    series_norm = Normalizer()
    series_norm.fit(train_panel_combined)

    cp_norm = PerCPNormalizer()
    cp_norm.fit(train_panel_combined)

    static_norm = Normalizer()
    static_norm.fit(static)

    splits["series_norm"] = series_norm
    splits["cp_norm"]     = cp_norm
    splits["static_norm"] = static_norm
    splits["cp4s"]        = cp4s

    return splits


def build_cp7_pretrain_panel(
    cp7_parquet:          Path,
    master_panel_parquet: Path,
    postal_parquet:       Path,
    min_coverage: float = 0.90,
    max_cps:      Optional[int] = None,
) -> dict:
    """
    Build a dense cp7 pre-training panel [T, N, C] for the MAE shape-prior stage.

    The cp7 corpus (`processed/hourly_consumption_cp7.parquet`) is spatially TOTAL
    (~74k cp7) but only Feb 2024 (1 month). It gives breadth — the daily/weekly
    shape prior the encoder is weak at — not depth. Weather/price are cp4-level so
    they are joined onto each cp7 via its cp4; lat/lon are per-cp7 (real postal
    centroids); static cp4 features are broadcast to their cp7.

    The consumption channel is normalised PER-cp7 (z-score over its own time axis)
    so the prior is scale-free — exactly what the diagnosis calls for (the gap is
    shape precision, not scale). Weather/price use a global Normalizer.

    Returns the same dict shape as `build_panel` (panel/static/coords/cp4s/hours/
    dows/months + series_norm/cp_norm/static_norm), so it is drop-in for STDataset.
    `cp4s` here holds the cp7 identifiers.
    """
    import pandas as pd

    weather_price = SERIES_COLS[1:]  # t2m..wind_speed, price_eur_mwh

    # 1. cp7 consumption (long)
    cp7 = (
        pl.read_parquet(cp7_parquet)
        .select(["datetime_utc", "cp7", "cp4", "active_energy_kwh"])
    )
    # negative consumption → null (data errors, interpolated below)
    cp7 = cp7.with_columns(
        pl.when(pl.col("active_energy_kwh") < 0)
        .then(None).otherwise(pl.col("active_energy_kwh"))
        .alias("active_energy_kwh")
    )

    # 2. cp4-level weather + price + static from master_panel, restricted to cp7's window
    tmin, tmax = cp7["datetime_utc"].min(), cp7["datetime_utc"].max()
    master = (
        pl.read_parquet(master_panel_parquet)
        .select(["datetime_utc", "cp4"] + weather_price + STATIC_COLS)
        .filter((pl.col("datetime_utc") >= tmin) & (pl.col("datetime_utc") <= tmax))
    )

    # 3. join weather/price/static onto each cp7 via (datetime, cp4)
    df = cp7.join(master, on=["datetime_utc", "cp4"], how="left")

    # 4. per-cp7 lat/lon from postal centroids (overrides cp4-broadcast lat/lon)
    postal = (
        pl.read_parquet(postal_parquet)
        .select([pl.col("postal_code").alias("cp7"),
                 pl.col("latitude").alias("lat"),
                 pl.col("longitude").alias("lon")])
        .unique(subset=["cp7"])
    )
    df = df.drop(["lat", "lon"]).join(postal, on="cp7", how="left")

    # 5. keep cp7 with enough temporal coverage (else interpolation is meaningless)
    timestamps = sorted(cp7["datetime_utc"].unique().to_list())
    T = len(timestamps)
    cov = (
        df.filter(pl.col("active_energy_kwh").is_not_null())
          .group_by("cp7").len()
          .filter(pl.col("len") >= int(min_coverage * T))
    )
    keep = cov["cp7"]
    if max_cps is not None and keep.len() > max_cps:
        keep = keep.sample(max_cps, seed=0)
    df = df.filter(pl.col("cp7").is_in(keep))

    # 6. interpolate gaps within each cp7 (vectorised in polars); forward/back-fill
    #    edges since interpolate() does not extrapolate. All series channels at once.
    df = df.sort(["cp7", "datetime_utc"]).with_columns([
        pl.col(c).interpolate().forward_fill().backward_fill().over("cp7")
        for c in SERIES_COLS
    ])

    # 7. build dense panel [T, N, C] via vectorised numpy indexing
    cp7s = sorted(df["cp7"].unique().to_list())
    N, C, S = len(cp7s), len(SERIES_COLS), len(STATIC_COLS)
    t_idx = {t: i for i, t in enumerate(timestamps)}
    n_idx = {c: i for i, c in enumerate(cp7s)}

    ti = df["datetime_utc"].replace_strict(t_idx).to_numpy()
    ni = df["cp7"].replace_strict(n_idx).to_numpy()

    panel = np.full((T, N, C), np.nan, dtype=np.float32)
    for ci, col in enumerate(SERIES_COLS):
        panel[ti, ni, ci] = df[col].to_numpy()

    # static [N, S] — one row per cp7 (lat/lon per-cp7, rest broadcast from cp4)
    static_df = df.group_by("cp7").first().sort("cp7")
    static = np.zeros((N, S), dtype=np.float32)
    for si, col in enumerate(STATIC_COLS):
        static[:, si] = np.nan_to_num(static_df[col].to_numpy(), nan=0.0)

    # (residual NaN — e.g. a cp4 fully missing a channel in master — is tolerated:
    #  all stats below use nan* reductions and STDataset fills NaN→0 = feature mean.)

    # 8. PER-cp7 normalisation of consumption (scale-free shape prior)
    cons = panel[:, :, 0]                                  # [T, N]
    mu  = np.nanmean(cons, axis=0)                         # [N]
    sd  = np.nanstd(cons, axis=0)
    sd  = np.where(sd < 1e-6, 1.0, sd)
    panel[:, :, 0] = (cons - mu[None]) / sd[None]

    # 9. calendar arrays
    ts_pd  = pd.DatetimeIndex(np.array(timestamps))
    hours  = ts_pd.hour.to_numpy().astype(np.int64)
    dows   = ts_pd.dayofweek.to_numpy().astype(np.int64)
    months = (ts_pd.month - 1).to_numpy().astype(np.int64)

    # 10. normalizers: global on weather/price; consumption already per-series z-scored
    series_norm = Normalizer()
    series_norm.fit(panel)
    series_norm.mean[0] = 0.0   # consumption already standardised → make transform a no-op on ch0
    series_norm.std[0]  = 1.0
    static_norm = Normalizer()
    static_norm.fit(static)

    split = dict(
        panel=panel, static=static,
        coords=static[:, [STATIC_COLS.index("lat"), STATIC_COLS.index("lon")]],
        cp4s=cp7s, hours=hours, dows=dows, months=months,
    )
    return {
        "train": split,
        "series_norm": series_norm,
        "static_norm": static_norm,
        "cp4s": cp7s,
        "cp7_cons_mean": mu, "cp7_cons_std": sd,   # for optional inverse
    }


# ── PyTorch dataset ───────────────────────────────────────────────────────────

class STDataset(Dataset):
    """
    Spatial-temporal sliding-window dataset.

    Each sample contains ALL CPs for a contiguous time window:
      x      : [N, context_len, C]  — normalised series
      hour   : [P]                  — hour at patch start (int)
      dow    : [P]                  — day-of-week at patch start (int)
      month  : [P]                  — month at patch start, 0-indexed (int)
      coords : [N, 2]               — lat/lon (normalised)
      static : [N, S]               — static features (normalised)
      target : [N, pred_len]              — single target (normalised, default channel 0)
               [N, n_targets, pred_len]   — quando target_idx tem >1 canal

    `target_idx` seleciona que canais da série são alvos (default [0] = consumo).
    Com 1 alvo o target é [N, pred_len] (forma v1.00, no-op); com vários é
    [N, n_targets, pred_len]. Os canais NÃO-alvo continuam a entrar no input e
    em x_future como covariáveis.
    """

    def __init__(
        self,
        panel:       np.ndarray,   # [T, N, C]
        hours:       np.ndarray,   # [T]
        dows:        np.ndarray,   # [T]
        months:      np.ndarray,   # [T]
        coords:      np.ndarray,   # [N, 2]
        static:      np.ndarray,   # [N, S]
        series_norm: Normalizer,
        static_norm: Normalizer,
        context_len: int = 168,
        pred_len:    int = 24,
        patch_len:   int = 12,
        stride:      int = 1,
        cp_subsample: Optional[int] = None,
        target_idx:  Optional[list] = None,
    ):
        self.context_len = context_len
        self.pred_len    = pred_len
        self.patch_len   = patch_len
        self.n_patches   = context_len // patch_len
        self.target_idx  = list(target_idx) if target_idx is not None else [0]
        # Spatial sub-sampling: pick K of N CPs per sample (None → use all).
        # Required for the cp7 corpus (N≈74k) where full spatial attention is O(N²).
        # Principled because the SpatialBlock is permutation-invariant set-attention
        # over lat/lon-embedded nodes — it learns to attend over whatever CPs are present.
        self.cp_subsample = cp_subsample

        # Normalise once up-front; fill residual NaN (CPs with no ERA5 coverage) with 0 = feature mean
        T, N, C = panel.shape
        self.panel  = np.nan_to_num(series_norm.transform(panel), nan=0.0)   # [T, N, C]
        self.static = np.nan_to_num(static_norm.transform(static), nan=0.0)  # [N, S]
        # coords are lat/lon — extract from already-normalised static
        lat_idx = STATIC_COLS.index("lat")
        lon_idx = STATIC_COLS.index("lon")
        self.coords = self.static[:, [lat_idx, lon_idx]]    # [N, 2]
        self.hours  = hours
        self.dows   = dows
        self.months = months

        # Valid start indices
        total_len = context_len + pred_len
        self.starts = list(range(0, T - total_len + 1, stride))

    def __len__(self):
        return len(self.starts)

    def __getitem__(self, idx):
        t0 = self.starts[idx]
        t1 = t0 + self.context_len
        t2 = t1 + self.pred_len

        # Spatial sub-sampling: choose K of N CPs for this sample (fresh each draw).
        N = self.panel.shape[1]
        if self.cp_subsample is not None and self.cp_subsample < N:
            cps = np.random.choice(N, self.cp_subsample, replace=False)
        else:
            cps = slice(None)

        x = self.panel[t0:t1, cps]   # [context_len, n, C]
        x = torch.from_numpy(x).permute(1, 0, 2)  # [n, context_len, C]

        # ERA5 + price for the prediction window — known at forecast time (channels 1..C-1)
        x_future = torch.from_numpy(
            self.panel[t1:t2, cps, 1:]  # [pred_len, n, C-1]
        ).permute(1, 0, 2)              # [n, pred_len, C-1]

        tgt = self.panel[t1:t2, cps][:, :, self.target_idx]  # [pred_len, n, n_targets]
        target = torch.from_numpy(tgt).permute(1, 2, 0).contiguous()  # [n, n_targets, pred_len]
        if len(self.target_idx) == 1:
            target = target.squeeze(1)   # [n, pred_len] — forma v1.00 (no-op)

        # Calendar at patch starts (one value per patch)
        patch_starts = t0 + np.arange(self.n_patches) * self.patch_len
        hour  = torch.from_numpy(self.hours[patch_starts].astype(np.int64))
        dow   = torch.from_numpy(self.dows[patch_starts].astype(np.int64))
        month = torch.from_numpy(self.months[patch_starts].astype(np.int64))

        coords = torch.from_numpy(self.coords[cps])   # [n, 2]
        static = torch.from_numpy(self.static[cps])   # [n, S]

        return x, hour, dow, month, coords, static, x_future, target


def collate_fn(batch):
    """Stack samples along batch dimension."""
    x, hour, dow, month, coords, static, x_future, target = zip(*batch)
    return (
        torch.stack(x),        # [B, N, T, C]
        torch.stack(hour),     # [B, P]
        torch.stack(dow),      # [B, P]
        torch.stack(month),    # [B, P]
        torch.stack(coords),   # [B, N, 2]
        torch.stack(static),   # [B, N, S]
        torch.stack(x_future), # [B, N, pred_len, C-1]
        torch.stack(target),   # [B, N, pred_len]
    )
