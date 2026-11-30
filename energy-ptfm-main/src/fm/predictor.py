"""
Inference wrapper for the SpatioTemporalTransformer.
Loaded once at API startup; predict() is called per request.

Spatial efficiency: when cp4_filter is provided, the model runs only on the
K nearest neighbours of the requested CPs (default K=50) instead of all 465.
The spatial attention still has full geographic context within that neighbourhood.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import polars as pl
import torch

from fm.dataset import SERIES_COLS, STATIC_COLS, Normalizer, PerCPNormalizer
from fm.model import SpatioTemporalTransformer
from fm.context_window import resolve_start

K_NEIGHBORS = 50   # spatial context window per requested CP


class SpatioTemporalPredictor:
    CONTEXT_LEN = 336
    PRED_LEN    = 24
    PATCH_LEN   = 24

    def __init__(self, models_dir: str | Path, processed_dir: str | Path, device: str | None = None):
        self.models_dir    = Path(models_dir)   # ex: MODELS / "v1.00"
        self.processed_dir = Path(processed_dir)
        self.device        = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._load_model()
        self._load_normalizers()
        self._load_panel()
        self._build_neighbors()

    # ── Setup ─────────────────────────────────────────────────────────────────

    def _load_model(self):
        ckpt = torch.load(self.models_dir / "st_transformer_finetuned.pt",
                          map_location=self.device, weights_only=True)
        patch_len = ckpt["patch_emb.proj.weight"].shape[1] // 11
        self.PATCH_LEN = patch_len
        # Detectar head: v1.00 usa head flatten ("head.1.weight"), v1.02+ usa attention ("query")
        legacy_head = "forecast_head.head.1.weight" in ckpt
        self.model = SpatioTemporalTransformer(
            n_series_features=11, n_static_features=7,
            context_len=self.CONTEXT_LEN, patch_len=patch_len,
            legacy_head=legacy_head,
        ).to(self.device)
        self.model.load_state_dict(ckpt)
        self.model.eval()

    def _load_normalizers(self):
        series_norm      = Normalizer.load(self.models_dir / "series_norm.npz")
        self.cp_norm     = PerCPNormalizer.load(self.models_dir / "cp_norm.npz")
        self.static_norm = Normalizer.load(self.models_dir / "static_norm.npz")

        self.mixed_norm      = PerCPNormalizer()
        self.mixed_norm.mean = self.cp_norm.mean.copy()
        self.mixed_norm.std  = self.cp_norm.std.copy()
        self.mixed_norm.mean[:, 1:] = series_norm.mean[1:]
        self.mixed_norm.std[:, 1:]  = series_norm.std[1:]

    def _load_panel(self):
        raw = (
            pl.read_parquet(self.processed_dir / "master_panel.parquet")
            .select(["datetime_utc", "cp4"] + SERIES_COLS + STATIC_COLS)
            .sort(["datetime_utc", "cp4"])
        )
        self.cp4s      = sorted(raw["cp4"].unique().to_list())
        self.cp4_idx   = {c: i for i, c in enumerate(self.cp4s)}
        self.N         = len(self.cp4s)
        self.timestamps = sorted(raw["datetime_utc"].unique().to_list())
        self.t_idx      = {t: i for i, t in enumerate(self.timestamps)}

        C, S, T = len(SERIES_COLS), len(STATIC_COLS), len(self.timestamps)
        panel      = np.full((T, self.N, C), np.nan, dtype=np.float32)
        static_arr = np.zeros((self.N, S), dtype=np.float32)

        for row in raw.iter_rows(named=True):
            ti = self.t_idx[row["datetime_utc"]]
            ni = self.cp4_idx[row["cp4"]]
            for ci, col in enumerate(SERIES_COLS):
                v = row[col]; panel[ti, ni, ci] = v if v is not None else np.nan
            for si, col in enumerate(STATIC_COLS):
                v = row[col]; static_arr[ni, si] = v if v is not None else 0.0

        panel[:, :, 0] = np.where(panel[:, :, 0] < 0, np.nan, panel[:, :, 0])
        for ni in range(self.N):
            for ci in range(C):
                s = panel[:, ni, ci]
                nans = np.isnan(s)
                if nans.any() and (~nans).any():
                    s[nans] = np.interp(np.where(nans)[0], np.where(~nans)[0], s[~nans])
                    panel[:, ni, ci] = s

        self.panel            = panel
        self.static_arr       = static_arr
        self.timestamps_list  = self.timestamps   # sorted list for bisect
        self.n_obs            = T                 # master_panel não tem horas futuras

    def _build_neighbors(self):
        """Pre-compute K nearest neighbours per CP using lat/lon (Euclidean)."""
        lat_idx = STATIC_COLS.index("lat")
        lon_idx = STATIC_COLS.index("lon")
        coords  = self.static_arr[:, [lat_idx, lon_idx]]          # [N, 2]
        diff    = coords[:, None, :] - coords[None, :, :]         # [N, N, 2]
        dist    = np.sqrt((diff ** 2).sum(-1))                     # [N, N]
        k       = min(K_NEIGHBORS, self.N)
        self.neighbors = np.argsort(dist, axis=1)[:, :k]          # [N, K]

    # ── Inference ─────────────────────────────────────────────────────────────

    def resolve(self, forecast_start=None) -> dict:
        """forecast_start → janela de contexto (sem snap; ver context_window.py)."""
        return resolve_start(self.timestamps_list, self.t_idx, self.n_obs, forecast_start,
                             pd.Timedelta(hours=1), self.CONTEXT_LEN)

    def predict(self, forecast_start: str | pd.Timestamp | None,
                cp4_filter: list[str] | None = None) -> list[dict]:
        """
        Run day-ahead forecast.

        Parameters
        ----------
        forecast_start : str or pd.Timestamp (UTC), ou None = logo após a última observação.
            Sem snap: as horas de saída começam no instante pedido; se não houver
            contexto observado antes dele, usa a mesma data de anos anteriores.
        cp4_filter : list of cp4 strings, optional.
            If provided, the model runs on the union of their K nearest
            neighbours; only the requested CPs are returned.

        Returns
        -------
        list of dicts: [{datetime_utc, cp4, predicted_kwh}, ...]
        """
        r = self.resolve(forecast_start)
        ts, t0, t_fut = r["start"], r["t0"], r["t_fut"]

        # ── Determinar subset de CPs a processar ─────────────────────────────
        if cp4_filter:
            target_global = [self.cp4_idx[c] for c in cp4_filter]
            subset = sorted({int(ni) for ti in target_global for ni in self.neighbors[ti]})
        else:
            subset        = list(range(self.N))
            target_global = list(range(self.N))

        N_sub = len(subset)
        subset_map = {old: new for new, old in enumerate(subset)}  # global → local idx

        # ── Construir slices para o subset ───────────────────────────────────
        ctx_start = max(0, t0 - self.CONTEXT_LEN)
        available = self.panel[ctx_start:t0, subset, :].copy()
        missing   = self.CONTEXT_LEN - len(available)
        if missing > 0:
            pad      = np.zeros((missing, N_sub, available.shape[2]), dtype=np.float32)
            available = np.concatenate([pad, available], axis=0)
        ctx_slice    = available
        future_slice = self.panel[t_fut : t_fut + self.PRED_LEN, subset, 1:].copy()
        if len(future_slice) < self.PRED_LEN:              # sem covariáveis → média de treino
            pad = np.full((self.PRED_LEN - len(future_slice), N_sub, future_slice.shape[2]),
                          np.nan, dtype=np.float32)
            future_slice = np.concatenate([future_slice, pad], axis=0)
        static_sub   = self.static_arr[subset, :]

        # ── Normalizar com stats do subset ───────────────────────────────────
        mn_sub      = PerCPNormalizer()
        mn_sub.mean = self.mixed_norm.mean[subset, :]
        mn_sub.std  = self.mixed_norm.std[subset, :]

        ctx_norm  = np.nan_to_num(mn_sub.transform(ctx_slice), nan=0.0)
        fut_norm  = np.nan_to_num(
            (future_slice - mn_sub.mean[None, :, 1:]) / mn_sub.std[None, :, 1:], nan=0.0
        )
        stat_norm = np.nan_to_num(self.static_norm.transform(static_sub), nan=0.0)

        c0  = ctx_norm[:, :, 0]
        mu  = c0.mean(axis=0)[:, None]           # [N_sub, 1]
        std = c0.std(axis=0)[:, None].clip(1e-6)
        ctx_norm[:, :, 0] = (c0 - mu.T) / std.T

        def t(a): return torch.tensor(a, dtype=torch.float32).unsqueeze(0).to(self.device)

        # calendário do instante PEDIDO (mesmo quando o contexto vem de anos anteriores)
        ts_pd = pd.DatetimeIndex([
            ts - pd.Timedelta(hours=(self.CONTEXT_LEN - i * self.PATCH_LEN))
            for i in range(self.CONTEXT_LEN // self.PATCH_LEN)
        ])
        with torch.no_grad():
            pred = self.model.forward_finetune(
                t(ctx_norm.transpose(1, 0, 2)),
                torch.tensor(ts_pd.hour.values,        dtype=torch.long).unsqueeze(0).to(self.device),
                torch.tensor(ts_pd.dayofweek.values,   dtype=torch.long).unsqueeze(0).to(self.device),
                torch.tensor((ts_pd.month-1).values,   dtype=torch.long).unsqueeze(0).to(self.device),
                t(stat_norm[:, [STATIC_COLS.index("lat"), STATIC_COLS.index("lon")]]),
                t(stat_norm),
                t(fut_norm.transpose(1, 0, 2)),
            )

        # ── Desnormalizar: RevIN → mixed_norm → kWh ──────────────────────────
        cp_std  = self.cp_norm.std[subset, 0]    # [N_sub]
        cp_mean = self.cp_norm.mean[subset, 0]   # [N_sub]
        pred_mixed = (pred.cpu().numpy()[0] * std + mu).T           # [24, N_sub]
        pred_kwh   = np.clip(pred_mixed * cp_std + cp_mean, 0, None)

        # ── Filtrar para os CPs pedidos ───────────────────────────────────────
        if cp4_filter:
            out_local  = [subset_map[ti] for ti in target_global]
            pred_kwh   = pred_kwh[:, out_local]   # [24, len(cp4_filter)]
            result_cp4s = cp4_filter
        else:
            result_cp4s = self.cp4s

        # Timestamps de output: horas sequenciais a partir do instante pedido
        forecast_times = [ts + pd.Timedelta(hours=h) for h in range(self.PRED_LEN)]
        return [
            {"datetime_utc": str(forecast_times[h]), "cp4": result_cp4s[ni],
             "predicted_kwh": round(float(pred_kwh[h, ni]), 4)}
            for h in range(self.PRED_LEN)
            for ni in range(len(result_cp4s))
        ]
