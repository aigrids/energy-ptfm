"""
grid.py — análise de EXPANSÃO/MANUTENÇÃO da rede a partir da previsão do FM.

GridAnalyzer cruza a previsão day-ahead de carga do FM (substation_load) com:
  • capacidade nominal da subestação  (carga-na-subestacao.csv: Installed/Guaranteed MVA)
  • hosting capacity RARI              (capacidade-rececao-rnd.csv: MVA p/ novas ligações)
  • fiabilidade do concelho            (12-continuidade: SAIDI/SAIFI MT, ano mais recente)
  • indicador de crescimento VE        (ev_consumption do FM, por concelho)

Produz, por subestação: pico de carga previsto, % utilização vs potência garantida
(firme N-1) e instalada (térmica), headroom, hosting capacity, fiabilidade, e uma
PRIORIDADE DE REFORÇO composta. Validado: o pico previsto do FM acompanha a Natural
Load real (corr 0.89) — ver [[grid-headroom]]; magnitude depende do PF assumido.

    from fm.grid import GridAnalyzer
    from fm.predictor_fm import FMPredictor
    g = GridAnalyzer(FMPredictor("fm_v1"))
    g.headroom("2026-01-15T00:00:00Z", top=20, sort_by="priority")
"""
import sys, json
import polars as pl, numpy as np, pandas as pd

from fm.paths import EREDES, MODELS, PROCESSED

RAW = EREDES
PF = 0.95   # fator de potência assumido (MW→MVA)
CALIB = MODELS / "grid_peak_calib.json"   # risco de pico


class GridAnalyzer:
    def __init__(self, fm):
        self.fm = fm
        # capacidade da subestação
        c = pl.read_csv(RAW / "carga-na-subestacao.csv", separator=";",
                        infer_schema_length=2000, ignore_errors=True).to_pandas()
        self.cap = c.drop_duplicates("Instalacion Code").set_index("Instalacion Code")
        # hosting capacity (RARI) p/ novas ligações
        h = pl.read_csv(RAW / "capacidade-rececao-rnd.csv", separator=";",
                        infer_schema_length=2000, ignore_errors=True).to_pandas()
        self.host = (h.drop_duplicates("Installation Code")
                      .set_index("Installation Code")["Hosting capacity MV+HV [MVA] (RARI)"])
        # fiabilidade por concelho (ano mais recente, média das zonas)
        r = pl.read_csv(RAW / "12-continuidade-de-servico-indicadores-gerais-de-continuidade-de-servico.csv",
                        separator=";", infer_schema_length=2000, ignore_errors=True).to_pandas()
        r = r[r["year"] == r["year"].max()]
        self.rel = r.groupby("DistrictMunicipalityCode")[["saidi mt min", "saifi mt num"]].mean()
        # multiplicador de risco de pico (real/previsto), de calibrate_peak_risk.py
        self.q90 = 1.40
        if CALIB.exists():
            self.q90 = json.loads(CALIB.read_text())["ratio_real_over_forecast"]["q90"]

    def _ev_by_muni(self, start):
        """Pico previsto de consumo VE por concelho (indicador de crescimento de carga)."""
        try:
            ev = pd.DataFrame(self.fm.predict("ev_consumption", start))
            return ev.groupby("node")["value"].max()        # node = município (lowercase)
        except Exception:
            return pd.Series(dtype=float)

    def headroom(self, forecast_start=None, top=None, sort_by="priority"):
        df = pd.DataFrame(self.fm.predict("substation_load", forecast_start))
        peak_mw = df.groupby("node")["value"].max() / 1000.0
        # metadados subestação → concelho (do painel do FM)
        meta = self.fm.dom["substation_load"]
        ev_peak = self._ev_by_muni(forecast_start)
        # mapa subestação → (municipality_code, municipality) via parquet de origem
        sub_meta = (pl.read_parquet(PROCESSED / "substation_load_hourly.parquet")
                    .select(["substation_code", "municipality_code", "municipality"]).unique()
                    .to_pandas().drop_duplicates("substation_code").set_index("substation_code"))
        rows = []
        for code, pmw in peak_mw.items():
            if code not in self.cap.index:
                continue
            cap = self.cap.loc[code]
            guar = float(cap["Guaranteed Power [MVA]"]); inst = float(cap["Installed Power [MVA]"])
            if not (guar > 0 and inst > 0):
                continue
            mva = pmw / PF
            mva_p90 = mva * self.q90                          # pico P90 (risco)
            mcode = sub_meta.loc[code, "municipality_code"] if code in sub_meta.index else None
            muni = sub_meta.loc[code, "municipality"] if code in sub_meta.index else None
            saidi = saifi = np.nan
            if mcode is not None and int(mcode) in self.rel.index:
                saidi = float(self.rel.loc[int(mcode), "saidi mt min"])
                saifi = float(self.rel.loc[int(mcode), "saifi mt num"])
            evp = float(ev_peak.get(str(muni).lower(), np.nan)) if muni is not None else np.nan
            rows.append({
                "code": code, "name": str(cap["Name"]), "municipality": muni,
                "peak_MVA": round(mva, 1), "peak_MVA_p90": round(mva_p90, 1),
                "guaranteed_MVA": guar, "installed_MVA": inst,
                "loading_firm_pct": round(100 * mva / guar, 1),
                "loading_firm_pct_p90": round(100 * mva_p90 / guar, 1),
                "loading_thermal_pct": round(100 * mva / inst, 1),
                "headroom_firm_MVA": round(guar - mva, 1),
                "headroom_firm_p90_MVA": round(guar - mva_p90, 1),
                "hosting_capacity_MVA": (round(float(self.host[code]), 1)
                                         if code in self.host.index and pd.notna(self.host[code]) else None),
                "saidi_mt_min": round(saidi, 1) if pd.notna(saidi) else None,
                "saifi_mt": round(saifi, 2) if pd.notna(saifi) else None,
                "ev_peak_kwh": round(evp, 1) if pd.notna(evp) else None,
            })
        r = pd.DataFrame(rows)
        # PRIORIDADE DE REFORÇO: risco de pico (P90) + baixa hosting capacity + má fiabilidade
        load_s = (r["loading_firm_pct_p90"].clip(0, 200) / 200)
        host_s = 1 - (r["hosting_capacity_MVA"].fillna(0).clip(0, 50) / 50)   # 0 hosting = pior
        saidi_s = (r["saidi_mt_min"].fillna(r["saidi_mt_min"].median()).clip(0, 200) / 200)
        r["priority"] = (0.5 * load_s + 0.3 * host_s + 0.2 * saidi_s).round(3)
        r = r.sort_values(sort_by if sort_by in r.columns else "priority", ascending=False)
        return r.head(top) if top else r


    def expansion_scenario(self, forecast_start=None,
                           cagr=0.019, horizon=10, base_year=2026, top=None):
        """Cenário de expansão multi-ano: projeta o pico atual ao CAGR (default 1.9%/ano,
        crescimento real da carga nacional 2023→2025) e calcula o ANO em que cada
        subestação excede a capacidade firme (N-1) e térmica. Cruza com hosting capacity
        (=0 → já não aceita novas ligações de VE/PV). Ordena pela saturação mais próxima."""
        h = self.headroom(forecast_start, sort_by="peak_MVA")
        g = np.log1p(cagr)

        def years_to(cap, peak):
            if peak <= 0 or cap <= 0:
                return np.nan
            if peak >= cap:
                return 0.0
            return float(np.log(cap / peak) / g)

        rows = []
        for _, x in h.iterrows():
            ytf = years_to(x["guaranteed_MVA"], x["peak_MVA"])
            ytt = years_to(x["installed_MVA"], x["peak_MVA"])
            rows.append({
                "code": x["code"], "name": x["name"], "municipality": x["municipality"],
                "peak_MVA": x["peak_MVA"], "guaranteed_MVA": x["guaranteed_MVA"],
                "installed_MVA": x["installed_MVA"], "cagr_%": round(100 * cagr, 1),
                "years_to_firm": round(ytf, 1) if np.isfinite(ytf) else None,
                "firm_saturation_year": int(base_year + ytf) if np.isfinite(ytf) else None,
                "years_to_thermal": round(ytt, 1) if np.isfinite(ytt) else None,
                "hosting_capacity_MVA": x["hosting_capacity_MVA"],
                "hosting_blocked": bool(x["hosting_capacity_MVA"] == 0),
                "peak_in_{}y_MVA".format(horizon): round(x["peak_MVA"] * (1 + cagr) ** horizon, 1),
            })
        r = pd.DataFrame(rows).sort_values(
            "years_to_firm", ascending=True, na_position="last")
        return r.head(top) if top else r


    def maintenance_windows(self, node, forecast_start=None,
                            duration_hours=4, weeks_history=8):
        """Otimizador de janelas de manutenção p/ uma subestação: usa a previsão
        day-ahead do FM para a melhor janela AMANHÃ, e o perfil semanal recente
        (mediana por hora-da-semana) para a melhor janela RECORRENTE. Devolve a
        janela de menor carga (mínimo impacto / energia não fornecida)."""
        d = self.dom_or_raise(node)
        ni = d["node_idx"][node]
        dur = int(duration_hours)

        # (a) day-ahead: previsão 24h → janela contígua de menor carga média
        recs = self.fm.predict("substation_load", forecast_start, nodes=[node])
        s = pd.DataFrame(recs).sort_values("datetime_utc")
        load = s["value"].to_numpy() / 1000.0          # MW
        times = pd.to_datetime(s["datetime_utc"].to_list(), utc=True)
        win = [(load[i:i + dur].mean(), i) for i in range(len(load) - dur + 1)]
        m, i0 = min(win)
        day_ahead = {"start_utc": str(times[i0]), "end_utc": str(times[i0 + dur]),
                     "mean_load_MW": round(float(m), 2),
                     "pct_of_day_peak": round(float(100 * m / (load.max() + 1e-9)), 1)}

        # (b) recorrente: perfil mediano por hora-da-semana (168 bins) do histórico
        hours = pd.DatetimeIndex(d["timestamps"]).tz_convert("UTC")
        panel = d["panel"][:, ni, 0]
        n = weeks_history * 168
        recent = panel[-n:] / 1000.0; rh = hours[-n:]
        how = (rh.dayofweek * 24 + rh.hour).to_numpy()          # 0..167
        prof = np.array([np.nanmedian(recent[how == k]) if (how == k).any() else np.nan
                         for k in range(168)])
        ext = np.concatenate([prof, prof[:dur]])                 # circular
        wk = [(np.nanmean(ext[k:k + dur]), k) for k in range(168)]
        mw, k0 = min(wk)
        dow = ["Seg", "Ter", "Qua", "Qui", "Sex", "Sáb", "Dom"][k0 // 24]
        recurring = {"weekday": dow, "hour_utc": int(k0 % 24), "duration_h": dur,
                     "mean_load_MW": round(float(mw), 2),
                     "pct_of_week_peak": round(float(100 * mw / (np.nanmax(prof) + 1e-9)), 1)}
        return {"node": node, "duration_hours": dur,
                "best_window_day_ahead": day_ahead,
                "best_window_recurring": recurring}

    def dom_or_raise(self, node):
        d = self.fm.dom["substation_load"]
        if node not in d["node_idx"]:
            raise ValueError(f"Subestação '{node}' desconhecida.")
        return d


def main(start="2026-01-15T00:00:00Z"):
    from fm.predictor_fm import FMPredictor
    g = GridAnalyzer(FMPredictor("fm_v1"))
    r = g.headroom(start, top=15, sort_by="priority")
    cols = ["code", "name", "loading_firm_pct", "loading_firm_pct_p90",
            "hosting_capacity_MVA", "saidi_mt_min", "priority"]
    print(f"Previsão {start} | prioridade de reforço (risco P90 + hosting + fiabilidade)\n")
    print(r[cols].to_string(index=False))
    full = g.headroom(start)
    print(f"\n>100% firme (médio): {(full['loading_firm_pct']>100).sum()} | "
          f">100% firme (P90 risco): {(full['loading_firm_pct_p90']>100).sum()} | "
          f">100% térmica P90: {(full['peak_MVA_p90']/ (full['installed_MVA'])>1).sum()} | "
          f"hosting=0: {(full['hosting_capacity_MVA']==0).sum()}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "2026-01-15T00:00:00Z")
