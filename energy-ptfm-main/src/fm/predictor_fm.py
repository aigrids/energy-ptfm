"""
FMPredictor — serving do checkpoint ÚNICO multi-domínio (models/fm_v1, produzido
por finetune_multidomain.py). Carrega UM modelo e, para cada domínio servível,
os normalizers + painel próprios, encaminhando qualquer pedido pelo mesmo corpo.

É o substituto do conjunto de DomainPredictor por-domínio: mesma matemática de
inferência (RevIN per-contexto → mixed_norm → denorm per-nó em unidade física),
mas um só conjunto de pesos.

    from fm.predictor_fm import FMPredictor
    fm = FMPredictor()                       # carrega models/fm_v1
    fm.domains()                             # ["cp4_consumption", "substation_load", ...]
    fm.predict("national_pv", "2026-03-15T00:00:00Z")
    fm.predict("substation_load", "2026-03-15T00:00:00Z", nodes=["SUB123"])
"""
import json, os, threading
import numpy as np
import pandas as pd
import torch

from fm.dataset import SERIES_COLS, STATIC_COLS, Normalizer, PerCPNormalizer, build_panel
from fm.model import SpatioTemporalTransformer
from fm.domains import DOMAINS
from fm import weather_forecast
from fm.context_window import resolve_start
from fm.paths import MODELS, PROCESSED

K_NEIGHBORS = 50
# horas futuras acrescentadas aos painéis (target=NaN, covariáveis=forecast ECMWF) →
# permite day-ahead com meteo prevista para além do último alvo observado.
FORECAST_EXTEND = int(os.environ.get("FM_FORECAST_EXTEND", 192))


class FMPredictor:
    def __init__(self, bundle: str = "fm_v1", device: str | None = None):
        self.dir = MODELS / bundle
        self.cfg = json.load(open(self.dir / "config.json"))
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.CONTEXT_LEN = self.cfg["context_len"]
        self.PRED_LEN    = self.cfg["pred_len"]
        self.patch_len   = self.cfg["patch_len"]
        self._load_model()
        self._lock = threading.Lock()
        weather_forecast.refresh()                    # painéis já com o run ECMWF mais recente
        self.dom: dict[str, dict] = {}
        for name in self.cfg["domains"]:
            try:
                self.dom[name] = self._load_domain(name)
            except Exception as e:
                print(f"FM domínio '{name}' falhou: {e}")

    # ── carregamento ────────────────────────────────────────────────────────
    def _load_model(self):
        ckpt = torch.load(self.dir / "st_transformer_finetuned.pt",
                          map_location=self.device, weights_only=True)
        legacy = "forecast_head.head.1.weight" in ckpt
        self.model = SpatioTemporalTransformer(
            n_series_features=11, n_static_features=7,
            context_len=self.CONTEXT_LEN, patch_len=self.patch_len, pred_len=self.PRED_LEN,
            n_targets=self.cfg["n_targets"], d_model=self.cfg["d_model"],
            n_blocks=self.cfg["n_blocks"], ffn_dim=self.cfg["ffn_dim"],
            n_heads=self.cfg["n_heads"], head_type="legacy" if legacy else "attn",
            n_experts=self.cfg.get("n_experts", 0), top_k=self.cfg.get("top_k", 2),
        ).to(self.device)
        self.model.load_state_dict(ckpt)
        self.model.eval()

    def _ensure_fresh(self, name: str):
        """Antes de cada forecast: garante o run ECMWF mais recente na loja e, se a loja
        mudou desde que o painel deste domínio foi construído, reconstrói-o (só este
        domínio; segundos). cp4_consumption (master_panel) não usa a loja."""
        if name == "cp4_consumption" or name not in self.dom:
            return
        weather_forecast.refresh()
        v = weather_forecast.store_version()
        if self.dom[name]["wx_version"] != v:
            with self._lock:
                if self.dom[name]["wx_version"] != v:
                    print(f"FM: meteo nova → a reconstruir painel '{name}'")
                    self.dom[name] = self._load_domain(name)

    def _load_domain(self, name: str) -> dict:
        wx_version = weather_forecast.store_version()   # lida ANTES de construir
        nd = self.dir / "norms" / name
        series_norm = Normalizer.load(nd / "series_norm.npz")
        cp_norm     = PerCPNormalizer.load(nd / "cp_norm.npz")
        static_norm = Normalizer.load(nd / "static_norm.npz")
        # mixed_norm: alvo ch0 per-nó, covariáveis globais (igual ao treino)
        mixed = PerCPNormalizer()
        mixed.mean = cp_norm.mean.copy(); mixed.std = cp_norm.std.copy()
        mixed.mean[:, 1:] = series_norm.mean[1:]; mixed.std[:, 1:] = series_norm.std[1:]

        # painel cru para contexto de inferência: TODOS os dados disponíveis (inclui
        # Fev 2024) — train_end no futuro → tudo cai no split "train". Os pesos/norms
        # vêm do treino e não mudam; isto só dá ao modelo contexto recente real.
        if name == "cp4_consumption":
            s = build_panel(PROCESSED / "master_panel.parquet",
                            "2099-01-01 00:00:00+00:00", "2099-01-01 00:00:00+00:00",
                            "2099-01-02 00:00:00+00:00")["train"]
            panel = np.nan_to_num(s["panel"]); nodes = s["cp4s"]
            static_arr = s["static"]; coords = s["coords"]
            timestamps = list(pd.read_parquet(PROCESSED / "master_panel.parquet",
                              columns=["datetime_utc"])["datetime_utc"].unique())
            assert len(timestamps) == panel.shape[0], \
                f"cp4: timestamps ({len(timestamps)}) ≠ painel ({panel.shape[0]})"
            n_obs = len(timestamps)                       # master_panel não tem horas futuras
        else:
            d = DOMAINS[name].builder(extend_hours=FORECAST_EXTEND)
            panel = np.nan_to_num(d["panel_full"]); nodes = d["cp4s"]
            static_arr = d["static_full"]; coords = d["coords_full"]
            timestamps = list(d["timestamps"])
            n_obs = d["n_obs"]

        assert len(nodes) == cp_norm.mean.shape[0], \
            f"{name}: nº de nós ({len(nodes)}) ≠ normalizer ({cp_norm.mean.shape[0]}) — ordem desalinhada"

        diff = coords[:, None, :] - coords[None, :, :]
        dist = np.sqrt((diff ** 2).sum(-1))
        neighbors = np.argsort(dist, axis=1)[:, :min(K_NEIGHBORS, len(nodes))]

        ts_sorted = sorted(timestamps)
        # passo temporal real da série (1h no horário, 15min nos domínios _15m) → o
        # calendário dos patches e os timestamps de saída têm de respeitá-lo.
        step = pd.Timedelta(ts_sorted[1] - ts_sorted[0]) if len(ts_sorted) > 1 else pd.Timedelta(hours=1)
        return dict(
            ts_sorted=ts_sorted, n_obs=n_obs, step=step, wx_version=wx_version,
            unit=self.cfg["domains"][name]["unit"], mixed_norm=mixed, cp_norm=cp_norm,
            static_norm=static_norm, panel=panel, nodes=nodes, static_arr=static_arr,
            coords=coords, neighbors=neighbors, timestamps=timestamps,
            node_idx={c: i for i, c in enumerate(nodes)},
            t_idx={t: i for i, t in enumerate(timestamps)}, N=len(nodes),
        )

    # ── API pública ─────────────────────────────────────────────────────────
    def domains(self) -> list[str]:
        return list(self.dom)

    def predict(self, domain: str, forecast_start, nodes: list[str] | None = None):
        if domain not in self.dom:
            raise ValueError(f"Domínio '{domain}' não servível. Disponíveis: {self.domains()}")
        self._ensure_fresh(domain)
        d = self.dom[domain]
        CL, PL = self.CONTEXT_LEN, self.PRED_LEN

        r = self.resolve(domain, forecast_start)
        start, t0, t_fut, step = r["start"], r["t0"], r["t_fut"], d["step"]

        if nodes:
            tgt = [d["node_idx"][c] for c in nodes]
            subset = sorted({int(n) for ti in tgt for n in d["neighbors"][ti]})
        else:
            subset = list(range(d["N"])); tgt = subset
        smap = {old: new for new, old in enumerate(subset)}
        Ns = len(subset)

        ctx_start = max(0, t0 - CL)
        ctx = d["panel"][ctx_start:t0, subset, :].copy()
        if len(ctx) < CL:
            ctx = np.concatenate([np.zeros((CL - len(ctx), Ns, ctx.shape[2]), np.float32), ctx])
        fut = d["panel"][t_fut:t_fut + PL, subset, 1:].copy()
        if len(fut) < PL:                                   # sem covariáveis → média de treino
            fut = np.concatenate([fut, np.full((PL - len(fut), Ns, fut.shape[2]), np.nan, np.float32)])
        stat = d["static_arr"][subset, :]

        # Robustez a spikes corruptos no alvo recente (ex.: glitch de agregação que
        # multiplica um dia por ~20×). Winsoriza o canal-0 do contexto, por nó, acima
        # de média_treino + 6·desvio_treino (cp_norm). Usar a escala de TREINO (não a
        # da janela) é o que torna isto estável: séries muito esparsas (PV-distribuição
        # de inverno, >75% zeros) tinham mediana/IQR/MAD≈0 → qualquer cap baseado na
        # janela esmagava o contexto para ~0 e o PV previa sempre 0. O cap de treino
        # capta a amplitude típica do nó → preserva o PV e na mesma corta o spike.
        # Inferência apenas; treino intacto.
        cm0 = d["cp_norm"].mean[subset, 0][None, :]
        cs0 = d["cp_norm"].std[subset, 0][None, :]
        hi = cm0 + 6.0 * cs0
        ctx[:, :, 0] = np.minimum(ctx[:, :, 0], hi)

        mn = PerCPNormalizer(); mn.mean = d["mixed_norm"].mean[subset]; mn.std = d["mixed_norm"].std[subset]
        ctx_n = np.nan_to_num(mn.transform(ctx), nan=0.0)
        fut_n = np.nan_to_num((fut - mn.mean[None, :, 1:]) / mn.std[None, :, 1:], nan=0.0)
        stat_n = np.nan_to_num(d["static_norm"].transform(stat), nan=0.0)
        c0 = ctx_n[:, :, 0]; mu = c0.mean(0)[:, None]; std = c0.std(0)[:, None].clip(1e-6)
        ctx_n[:, :, 0] = (c0 - mu.T) / std.T

        def tt(a): return torch.tensor(a, dtype=torch.float32).unsqueeze(0).to(self.device)
        ts_pd = pd.DatetimeIndex([start - step * (CL - i * self.patch_len)
                                  for i in range(CL // self.patch_len)])
        with torch.no_grad():
            pred = self.model.forward_finetune(
                tt(ctx_n.transpose(1, 0, 2)),
                torch.tensor(ts_pd.hour.values, dtype=torch.long).unsqueeze(0).to(self.device),
                torch.tensor(ts_pd.dayofweek.values, dtype=torch.long).unsqueeze(0).to(self.device),
                torch.tensor((ts_pd.month - 1).values, dtype=torch.long).unsqueeze(0).to(self.device),
                tt(stat_n[:, [STATIC_COLS.index("lat"), STATIC_COLS.index("lon")]]),
                tt(stat_n), tt(fut_n.transpose(1, 0, 2)))
        cs = d["cp_norm"].std[subset, 0]; cm = d["cp_norm"].mean[subset, 0]
        out = (pred.cpu().numpy()[0] * std + mu).T          # [pred_len, Ns]
        out = np.clip(out * cs + cm, 0, None)

        out_nodes = nodes if nodes else d["nodes"]
        loc = [smap[t] for t in tgt] if nodes else subset
        out = out[:, loc]
        times = [str(start + step * h) for h in range(PL)]
        return [{"datetime_utc": times[h], "node": out_nodes[j], "value": round(float(out[h, j]), 4),
                 "unit": d["unit"]} for h in range(PL) for j in range(len(out_nodes))]

    def resolve(self, domain: str, forecast_start=None) -> dict:
        """forecast_start → janela de contexto (sem snap; ver context_window.py).
        None = logo a seguir à última observação do domínio."""
        self._ensure_fresh(domain)
        d = self.dom[domain]
        return resolve_start(d["ts_sorted"], d["t_idx"], d["n_obs"], forecast_start,
                             d["step"], self.CONTEXT_LEN)

    def predict_series(self, values, context_end=None, freq="15min",
                       pred_len=None, covariates=None):
        """Modo 'série' (estilo Chronos, mas com o NOSSO modelo): dás uma janela
        recente da série (os teus valores) e ele prevê o passo seguinte — sem
        depender dos dados/nós guardados.

        values      : lista de valores observados recentes do alvo.
        freq        : '15min' (agrega 4→1 para horário) ou '1h'. O modelo é horário
                      → a saída são `pred_len` valores HORÁRIOS.
        context_end : timestamp (ISO) do ÚLTIMO valor dado (p/ o calendário). Default=agora.
        covariates  : opcional, dict {coluna: [valores futuros]} p/ condicionar (meteo/preço);
                      o que não deres fica a 0. Colunas válidas: SERIES_COLS[1:].
        pred_len    : nº de horas a prever (≤ PRED_LEN do modelo).

        Nota de fidelidade: o modelo foi treinado com 14 dias de contexto + covariáveis
        reais; com poucas horas e sem covariáveis funciona (RevIN + calendário), mas dá
        melhor quanto MAIS contexto deres (até 336h) e se passares covariáveis.
        """
        CL, PL = self.CONTEXT_LEN, min(pred_len or self.PRED_LEN, self.PRED_LEN)
        C = len(SERIES_COLS)
        v = np.asarray(values, dtype=np.float32)
        v = v[np.isfinite(v)]
        if v.size == 0:
            raise ValueError("`values` vazio ou sem valores finitos.")
        if freq in ("15min", "15T", "15m", "15"):
            n = (len(v) // 4) * 4
            v = v[max(0, n - 4 * CL):n].reshape(-1, 4).mean(1) if n >= 4 else v  # 4×15min → 1h
        # âncora = 1º passo a prever (= 'start' do predict); contexto termina 1h antes
        anchor = pd.Timestamp(context_end) + pd.Timedelta(hours=1) if context_end else \
            pd.Timestamp.utcnow()
        if anchor.tzinfo is None:
            anchor = anchor.tz_localize("UTC")
        anchor = anchor.floor("h")                                # saída horária alinhada a :00

        # contexto horário [CL]: cauda = valores dados; resto à frente = zero-pad
        c0 = np.zeros(CL, np.float32)
        k = min(len(v), CL); c0[CL - k:] = v[-k:]
        valid = c0[CL - k:]
        mu = float(valid.mean()); sd = float(valid.std()) if valid.std() > 1e-6 else 1.0
        ctx_n = np.zeros((CL, 1, C), np.float32)
        ctx_n[CL - k:, 0, 0] = (valid - mu) / sd                  # RevIN per-contexto no alvo

        # covariáveis futuras opcionais (normalizadas grosseiramente; default 0)
        fut_n = np.zeros((PL, 1, C - 1), np.float32)
        if covariates:
            for col, vals in covariates.items():
                if col in SERIES_COLS[1:]:
                    ci = SERIES_COLS.index(col) - 1
                    a = np.asarray(vals, dtype=np.float32)[:PL]
                    fut_n[:len(a), 0, ci] = a
        stat_n = np.zeros((1, len(STATIC_COLS)), np.float32)

        patch = self.patch_len
        ts_pd = pd.DatetimeIndex([anchor - pd.Timedelta(hours=CL - i * patch)
                                  for i in range(CL // patch)])

        def tt(a): return torch.tensor(a, dtype=torch.float32).unsqueeze(0).to(self.device)
        with torch.no_grad():
            pred = self.model.forward_finetune(
                tt(ctx_n.transpose(1, 0, 2)),
                torch.tensor(ts_pd.hour.values, dtype=torch.long).unsqueeze(0).to(self.device),
                torch.tensor(ts_pd.dayofweek.values, dtype=torch.long).unsqueeze(0).to(self.device),
                torch.tensor((ts_pd.month - 1).values, dtype=torch.long).unsqueeze(0).to(self.device),
                tt(stat_n[:, [STATIC_COLS.index("lat"), STATIC_COLS.index("lon")]]),
                tt(stat_n), tt(fut_n.transpose(1, 0, 2)))
        out = np.asarray(pred.cpu().numpy()[0]).reshape(-1)[:PL] * sd + mu   # undo RevIN
        times = [str(anchor + pd.Timedelta(hours=h)) for h in range(PL)]
        return [{"datetime_utc": times[h], "value": round(float(out[h]), 4)} for h in range(PL)]

    def predict_seasonal_naive(self, domain: str, forecast_start,
                               nodes: list[str] | None = None, season: int = 168):
        """Baseline naïve sazonal (lag-168 / semanal) em unidade física. Usado para
        domínios calendário-dominados onde o FM perde ao naïve em held-out
        (ex: national_cons_medium = Medium Voltage, MASE FM 2.6 vs naïve 1.0)."""
        if domain not in self.dom:
            raise ValueError(f"Domínio '{domain}' não servível. Disponíveis: {self.domains()}")
        self._ensure_fresh(domain)
        d = self.dom[domain]
        PL = self.PRED_LEN
        r = self.resolve(domain, forecast_start)
        start, t0 = r["start"], r["t0"]
        tgt = [d["node_idx"][c] for c in nodes] if nodes else list(range(d["N"]))
        out_nodes = nodes if nodes else d["nodes"]
        panel = d["panel"]                                    # cru, físico; ch0 = alvo
        times = [str(start + d["step"] * h) for h in range(PL)]
        recs = []
        for h in range(PL):
            src = t0 + h - season
            for j, ni in enumerate(tgt):
                v = float(panel[src, ni, 0]) if src >= 0 else float("nan")
                recs.append({"datetime_utc": times[h], "node": out_nodes[j],
                             "value": round(v, 4), "unit": d["unit"]})
        return recs

    # ── consulta por nome de lugar ("Lisboa", "Porto", ...) ───────────────────
    def predict_location(self, name: str, forecast_start, level: str | None = None,
                         domain: str = "cp4_consumption"):
        """Forecast agregado para uma localidade (distrito/concelho).

        Resolve o nome → CP4 (base CTT), filtra pelos CP4 que o FM conhece, corre
        o modelo e SOMA por hora (consumo é extensivo → soma sobre os CP4). Devolve
        também a cobertura (CP4 conhecidos / CP4 totais da localidade), para o
        agregado ser interpretado honestamente.
        """
        from fm.geo import LocationResolver
        if not hasattr(self, "_geo"):
            self._geo = LocationResolver()
        loc = self._geo.resolve(name, level)
        if loc is None:
            raise ValueError(f"Localidade '{name}' não encontrada (distrito/concelho).")
        if domain not in self.dom:
            raise ValueError(f"Domínio '{domain}' não servível. Disponíveis: {self.domains()}")
        d = self.dom[domain]
        known = [c for c in loc["cp4s"] if c in d["node_idx"]]
        if not known:
            raise ValueError(
                f"'{loc['name']}' ({loc['level']}) não tem nenhum CP4 conhecido pelo FM.")

        recs = self.predict(domain, forecast_start, nodes=known)
        agg: dict[str, float] = {}
        for r in recs:
            agg[r["datetime_utc"]] = agg.get(r["datetime_utc"], 0.0) + r["value"]
        series = [{"datetime_utc": t, "value": round(v, 4), "unit": d["unit"]}
                  for t, v in sorted(agg.items())]
        return {
            "location": loc["name"], "level": loc["level"], "domain": domain,
            "cp4_used": known, "cp4_total": len(loc["cp4s"]),
            "coverage": round(len(known) / len(loc["cp4s"]), 3),
            "centroid": {"lat": loc["lat"], "lon": loc["lon"]},
            "n_hours": self.PRED_LEN, "predictions": series,
        }

    def locations(self, domain: str = "cp4_consumption") -> list[dict]:
        """Localidades consultáveis (que têm ≥1 CP4 conhecido pelo FM)."""
        from fm.geo import LocationResolver
        if not hasattr(self, "_geo"):
            self._geo = LocationResolver()
        known = set(self.dom[domain]["nodes"]) if domain in self.dom else set()
        return self._geo.list_locations(known)
