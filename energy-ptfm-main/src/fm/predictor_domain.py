"""
Domain-agnostic inference wrapper. Serves day-ahead forecasts for any domain
bundle produced by train_domain.py (models/<domain>/), reusing the same
RevIN → mixed_norm → physical-unit denormalisation as the cp4 predictor.

A bundle is: st_transformer_finetuned.pt, series_norm.npz, cp_norm.npz,
static_norm.npz, node_ids.npy, train_results.json (config + units).

    from fm.predictor_domain import DomainPredictor
    p = DomainPredictor("price")
    p.predict("2026-03-15T00:00:00Z")   # → [{datetime_utc, node, value, unit}]
"""
import json, os, threading
import numpy as np
import pandas as pd
import torch

from fm.dataset import STATIC_COLS, Normalizer, PerCPNormalizer, build_panel
from fm.model import SpatioTemporalTransformer
from fm.domains import DOMAINS
from fm import weather_forecast
from fm.context_window import resolve_start
from fm.paths import MODELS, PROCESSED

K_NEIGHBORS = 50
# horas futuras acrescentadas ao painel (target=NaN, covariáveis=forecast ECMWF) →
# day-ahead com meteo prevista (igual a predictor_fm.FORECAST_EXTEND).
FORECAST_EXTEND = int(os.environ.get("FM_FORECAST_EXTEND", 192))


class DomainPredictor:
    def __init__(self, domain: str, device: str | None = None):
        self.domain = domain
        self.cfg = DOMAINS[domain]
        self.dir = MODELS / domain
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.meta = json.load(open(self.dir / "train_results.json"))
        self.CONTEXT_LEN = self.meta["context_len"]
        self.PRED_LEN    = self.meta["pred_len"]
        self.unit        = self.meta["unit"]
        self._load_model()
        self._load_norms()
        self._lock = threading.Lock()
        weather_forecast.refresh()                    # painel já com o run ECMWF mais recente
        self._load_panel()
        self._build_neighbors()

    def _load_model(self):
        ckpt = torch.load(self.dir / "st_transformer_finetuned.pt",
                          map_location=self.device, weights_only=True)
        legacy = "forecast_head.head.1.weight" in ckpt
        self.model = SpatioTemporalTransformer(
            n_series_features=11, n_static_features=7,
            context_len=self.CONTEXT_LEN, patch_len=self.meta["patch_len"],
            n_targets=self.meta["n_targets"], d_model=self.meta["d_model"],
            n_blocks=self.meta["n_blocks"], head_type="legacy" if legacy else "attn",
        ).to(self.device)
        self.model.load_state_dict(ckpt)
        self.model.eval()

    def _load_norms(self):
        series_norm      = Normalizer.load(self.dir / "series_norm.npz")
        self.cp_norm     = PerCPNormalizer.load(self.dir / "cp_norm.npz")
        self.static_norm = Normalizer.load(self.dir / "static_norm.npz")
        # mixed_norm: target ch0 per-node, covariates global (same as training recipe)
        self.mixed_norm = PerCPNormalizer()
        self.mixed_norm.mean = self.cp_norm.mean.copy(); self.mixed_norm.std = self.cp_norm.std.copy()
        self.mixed_norm.mean[:, 1:] = series_norm.mean[1:]; self.mixed_norm.std[:, 1:] = series_norm.std[1:]

    def _ensure_fresh(self):
        """Antes de cada forecast: run ECMWF mais recente na loja; se a loja mudou desde
        que o painel foi construído, reconstrói-o (ver FMPredictor._ensure_fresh)."""
        if self.domain == "cp4_consumption":
            return
        weather_forecast.refresh()
        if self.wx_version != weather_forecast.store_version():
            with self._lock:
                if self.wx_version != weather_forecast.store_version():
                    print(f"{self.domain}: meteo nova → a reconstruir painel")
                    self._load_panel()
                    self._build_neighbors()

    def _load_panel(self):
        self.wx_version = weather_forecast.store_version()   # lida ANTES de construir
        if self.domain == "cp4_consumption":
            s = build_panel(PROCESSED / "master_panel.parquet",
                            "2024-01-31 23:00:00+00:00", "2024-01-31 23:00:00+00:00",
                            "2099-01-01 00:00:00+00:00")["train"]
            self.panel  = np.nan_to_num(s["panel"]); self.nodes = s["cp4s"]
            self.static_arr = s["static"]; self.coords = s["coords"]
            self.timestamps = self._infer_timestamps(s)
            self.n_obs = min(len(self.timestamps), len(self.panel))
        else:
            d = self.cfg.builder(extend_hours=FORECAST_EXTEND)
            self.panel = np.nan_to_num(d["panel_full"]); self.nodes = d["cp4s"]
            self.static_arr = d["static_full"]; self.coords = d["coords_full"]
            self.timestamps = list(d["timestamps"])
            self.n_obs = d["n_obs"]
        self.node_idx = {c: i for i, c in enumerate(self.nodes)}
        self.N = len(self.nodes)
        self.t_idx = {t: i for i, t in enumerate(self.timestamps)}
        self.ts_sorted = sorted(self.timestamps)

    @staticmethod
    def _infer_timestamps(split):
        # cp4 build_panel doesn't expose timestamps; reconstruct hourly from calendar length
        import pandas as pd
        return list(pd.read_parquet(PROCESSED / "master_panel.parquet",
                    columns=["datetime_utc"])["datetime_utc"].unique())

    def _build_neighbors(self):
        diff = self.coords[:, None, :] - self.coords[None, :, :]
        dist = np.sqrt((diff ** 2).sum(-1))
        self.neighbors = np.argsort(dist, axis=1)[:, :min(K_NEIGHBORS, self.N)]

    def predict(self, forecast_start=None, nodes: list[str] | None = None):
        self._ensure_fresh()
        r = self.resolve(forecast_start)
        start, t0, t_fut = r["start"], r["t0"], r["t_fut"]

        if nodes:
            tgt = [self.node_idx[c] for c in nodes]
            subset = sorted({int(n) for ti in tgt for n in self.neighbors[ti]})
        else:
            subset = list(range(self.N)); tgt = subset
        smap = {old: new for new, old in enumerate(subset)}
        Ns = len(subset)

        ctx_start = max(0, t0 - self.CONTEXT_LEN)
        ctx = self.panel[ctx_start:t0, subset, :].copy()
        if len(ctx) < self.CONTEXT_LEN:
            ctx = np.concatenate([np.zeros((self.CONTEXT_LEN-len(ctx), Ns, ctx.shape[2]), np.float32), ctx])
        fut = self.panel[t_fut:t_fut+self.PRED_LEN, subset, 1:].copy()
        if len(fut) < self.PRED_LEN:                        # sem covariáveis → média de treino
            fut = np.concatenate([fut, np.full((self.PRED_LEN-len(fut), Ns, fut.shape[2]), np.nan, np.float32)])
        stat = self.static_arr[subset, :]

        mn = PerCPNormalizer(); mn.mean = self.mixed_norm.mean[subset]; mn.std = self.mixed_norm.std[subset]
        ctx_n = np.nan_to_num(mn.transform(ctx), nan=0.0)
        fut_n = np.nan_to_num((fut - mn.mean[None, :, 1:]) / mn.std[None, :, 1:], nan=0.0)
        stat_n = np.nan_to_num(self.static_norm.transform(stat), nan=0.0)
        c0 = ctx_n[:, :, 0]; mu = c0.mean(0)[:, None]; std = c0.std(0)[:, None].clip(1e-6)
        ctx_n[:, :, 0] = (c0 - mu.T) / std.T

        def tt(a): return torch.tensor(a, dtype=torch.float32).unsqueeze(0).to(self.device)
        pl_ = self.meta["patch_len"]
        ts_pd = pd.DatetimeIndex([start - pd.Timedelta(hours=self.CONTEXT_LEN - i*pl_)
                                  for i in range(self.CONTEXT_LEN // pl_)])
        with torch.no_grad():
            pred = self.model.forward_finetune(
                tt(ctx_n.transpose(1,0,2)),
                torch.tensor(ts_pd.hour.values, dtype=torch.long).unsqueeze(0).to(self.device),
                torch.tensor(ts_pd.dayofweek.values, dtype=torch.long).unsqueeze(0).to(self.device),
                torch.tensor((ts_pd.month-1).values, dtype=torch.long).unsqueeze(0).to(self.device),
                tt(stat_n[:, [STATIC_COLS.index("lat"), STATIC_COLS.index("lon")]]),
                tt(stat_n), tt(fut_n.transpose(1,0,2)))
        cs = self.cp_norm.std[subset, 0]; cm = self.cp_norm.mean[subset, 0]
        out = (pred.cpu().numpy()[0] * std + mu).T          # [pred_len, Ns]
        out = np.clip(out * cs + cm, 0, None)

        out_nodes = nodes if nodes else self.nodes
        loc = [smap[t] for t in tgt] if nodes else subset
        out = out[:, loc]
        times = [str(start + pd.Timedelta(hours=h)) for h in range(self.PRED_LEN)]
        return [{"datetime_utc": times[h], "node": out_nodes[j], "value": round(float(out[h, j]), 4),
                 "unit": self.unit} for h in range(self.PRED_LEN) for j in range(len(out_nodes))]

    def resolve(self, forecast_start=None) -> dict:
        """forecast_start → janela de contexto (sem snap; ver context_window.py)."""
        self._ensure_fresh()
        return resolve_start(self.ts_sorted, self.t_idx, self.n_obs, forecast_start,
                             pd.Timedelta(hours=1), self.CONTEXT_LEN)
