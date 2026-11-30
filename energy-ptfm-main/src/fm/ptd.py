"""
ptd.py — planner ao nível PTD (72k postos de transformação MT/BT, o último ativo
antes do cliente). Camada capilar abaixo do grid.py (que é a subestações).

Estima a carga de cada PTD = forma da previsão do FM no CP4 mais próximo × potência
instalada × nível de utilização × fator de pico do histograma (mesmo modelo do
[[voltage-proxy]]), mas VETORIZADO p/ os 72k PTDs (previsão de todos os CP4 uma vez,
depois broadcast). Produz: loading%/headroom por PTD, risco de fluxo inverso
(geração vs carga mínima), clientes em risco, e ranking de stress.

VALIDAÇÃO AGREGADA (a única possível — não há carga medida por-PTD): cada PTD tem
coordenadas → atribui-se ao CP4 mais próximo; a SOMA da carga estimada dos PTDs por
CP4 compara-se com a carga REAL medida desse CP4. Testa a desagregação contra dados
independentes. A magnitude por-PTD continua indicativa (assunções do proxy).

    from fm.ptd import PTDPlanner
    from fm.predictor_fm import FMPredictor
    p = PTDPlanner(FMPredictor("fm_v1"))
    p.validate_aggregate()                     # corr Σ-PTD vs CP4 medido
    p.stress("2026-01-15T00:00:00Z", top=20)   # PTDs mais stressados
"""
import numpy as np, pandas as pd, polars as pl
from fm.voltage import VoltageProxy, _parse_coords, _usage_midpoint, _hist_peak_factor, PTD_CSV


def _num(x):
    """Parse de '<20', '631', 'N/D' → float (banda '<20'→10, N/D→nan)."""
    if x is None:
        return np.nan
    s = str(x).strip()
    if s.startswith("<"):
        try: return float(s[1:]) / 2
        except ValueError: return np.nan
    try: return float(s)
    except ValueError: return np.nan


class PTDPlanner:
    def __init__(self, fm):
        self.fm = fm
        vp = VoltageProxy(fm)                          # reutiliza centróides CP4 (CTT)
        self.cp4_ids = vp.cp4_ids
        cp4_lat, cp4_lon = vp.cp4_lat, vp.cp4_lon
        self.cp4_pos = {c: i for i, c in enumerate(self.cp4_ids)}

        df = pl.read_csv(PTD_CSV, separator=";", infer_schema_length=5000)
        codes, inst, usage, peak, lat, lon, muni = [], [], [], [], [], [], []
        clients, prod, gen = [], [], []
        for d in df.iter_rows(named=True):
            coords = _parse_coords(d["Geographic Coordinates"])
            ip = float(d["Installed Power [kVA]"] or 0) if d["Installed Power [kVA]"] not in (None, "") else 0
            if coords is None or ip <= 0:
                continue
            codes.append(d["Installation Code"]); inst.append(ip)
            usage.append(_usage_midpoint(d["Usage Level [%]"]))
            peak.append(_hist_peak_factor(d["Usage Histogram"]))
            lat.append(coords[0]); lon.append(coords[1]); muni.append(d["Municipality"])
            clients.append(_num(d["Number of Clients"]))
            prod.append(_num(d["Number of Client Producers"]))
            gen.append(_num(d["Power Generation [kW]"]))
        self.code = np.array(codes); self.muni = np.array(muni)
        self.inst = np.array(inst); self.usage = np.array(usage); self.peak = np.array(peak)
        self.clients = np.array(clients); self.prod = np.array(prod); self.gen = np.array(gen)
        lat, lon = np.array(lat), np.array(lon)
        # CP4 mais próximo de cada PTD (vetorizado)
        self.cp4_of = np.argmin((cp4_lat[None, :] - lat[:, None]) ** 2
                                + (cp4_lon[None, :] - lon[:, None]) ** 2, axis=1)
        self.N = len(self.code)
        # calibração de NÍVEL pela validação agregada: escala global p/ a soma dos PTDs
        # bater a carga real medida por CP4 (corrige o viés de installed×usage).
        self.cal = 1.0 / max(self.validate_aggregate()["median_ratio_est_over_real"], 1e-6)

    # ── carga estimada por PTD ([N,24]) a partir de 1 previsão de todos os CP4 ──
    def _load_kva(self, forecast_start):
        recs = self.fm.predict("cp4_consumption", forecast_start)     # todos os CP4
        s = pd.DataFrame(recs)
        wide = s.pivot_table(index="node", columns="datetime_utc", values="value")
        H = wide.shape[1]
        shape = np.zeros((len(self.cp4_ids), H), dtype=float)
        for c, i in self.cp4_pos.items():
            if c in wide.index:
                shape[i] = wide.loc[c].to_numpy()
        mu = np.where(shape.mean(1) > 0, shape.mean(1), 1.0)
        rel = shape / mu[:, None]                                     # [n_cp4, H]
        relP = 1.0 + (rel[self.cp4_of] - 1.0) * self.peak[:, None]    # [N, H]
        relP = np.clip(relP, 0.0, None)
        load = self.cal * self.inst[:, None] * self.usage[:, None] * relP   # [N,H] calibrado
        return load, list(wide.columns)

    def stress(self, forecast_start=None, top=20, sort_by="loading_pct"):
        load, _ = self._load_kva(forecast_start)
        peak_kva = load.max(1); min_kva = load.min(1)
        loading = 100 * peak_kva / self.inst
        df = pd.DataFrame({
            "code": self.code, "municipality": self.muni,
            "installed_kva": self.inst.round(0), "clients": self.clients,
            "peak_load_kva": peak_kva.round(1), "loading_pct": loading.round(1),
            "headroom_kva": (self.inst - peak_kva).round(1),
            "gen_kw": self.gen, "producers": self.prod,
            # risco fluxo inverso: geração supera a carga mínima (injeção líquida)
            "reverse_flow_risk": (self.gen > min_kva).astype(bool),
            "clients_at_risk": np.where(loading > 100, self.clients, 0),
        })
        df = df.sort_values(sort_by, ascending=False).head(top)
        return df.astype(object).where(pd.notna(df), None)   # NaN→None p/ JSON

    def summary(self, forecast_start=None):
        load, _ = self._load_kva(forecast_start)
        loading = 100 * load.max(1) / self.inst
        return {"n_ptd": int(self.N),
                "over_100pct": int((loading > 100).sum()),
                "over_80pct": int((loading > 80).sum()),
                "reverse_flow_candidates": int((self.gen > load.min(1)).sum()),
                "clients_on_overloaded": int(np.nansum(np.where(loading > 100, self.clients, 0)))}

    # ── VALIDAÇÃO AGREGADA: Σ carga PTD por CP4 vs CP4 medido ───────────────────
    def validate_aggregate(self):
        # nível de carga estimado por PTD = installed × usage (independente da forma)
        est = self.inst * self.usage
        n_cp4 = len(self.cp4_ids)
        est_by_cp4 = np.bincount(self.cp4_of, weights=est, minlength=n_cp4)
        # carga REAL média por CP4 (painel medido do FM, canal alvo)
        d = self.fm.dom["cp4_consumption"]
        real = np.nanmean(d["panel"][:, :, 0], axis=0)               # [n_nodes]
        real_by_cp4 = np.array([real[d["node_idx"][c]] if c in d["node_idx"] else np.nan
                                for c in self.cp4_ids])
        m = (est_by_cp4 > 0) & np.isfinite(real_by_cp4) & (real_by_cp4 > 0)
        e, r = est_by_cp4[m], real_by_cp4[m]
        from scipy.stats import spearmanr
        return {"n_cp4": int(m.sum()),
                "corr_pearson": round(float(np.corrcoef(e, r)[0, 1]), 3),
                "corr_spearman": round(float(spearmanr(e, r).correlation), 3),
                "median_ratio_est_over_real": round(float(np.median(e / r)), 3),
                "note": "Σ(installed×usage) dos PTDs por CP4 vs carga média medida do CP4"}


def main(start="2026-01-15T00:00:00Z"):
    from fm.predictor_fm import FMPredictor
    p = PTDPlanner(FMPredictor("fm_v1"))
    print("VALIDAÇÃO AGREGADA (Σ-PTD por CP4 vs CP4 medido):")
    print(" ", p.validate_aggregate())
    print(f"  → fator de calibração de nível aplicado: ×{p.cal:.3f}")
    print("\nResumo (carga calibrada):", p.summary(start))
    print("\nPTDs mais stressados:")
    cols = ["code", "municipality", "installed_kva", "clients", "loading_pct",
            "headroom_kva", "reverse_flow_risk"]
    print(p.stress(start, top=12)[cols].to_string(index=False))


if __name__ == "__main__":
    main()
