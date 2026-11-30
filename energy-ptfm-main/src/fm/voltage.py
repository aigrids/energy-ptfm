"""
voltage.py — estimativa proxy carga→tensão por PT/PTD (PROTÓTIPO).

⚠️ AVISO HONESTO. Os dados da E-Redes NÃO contêm nenhuma série temporal de
tensão (volts ao longo do tempo) por PT/PTD. Revistos TODOS os CSVs:
  • postos-transformacao-distribuicao.csv = 1 linha ESTÁTICA por PTD (sem datas);
  • qualidade_energia_* = campanhas ANUAIS de conformidade EN 50160 (não séries);
  • séries horárias só existem a CP4 / subestação / município / nacional, nunca
    a PTD e nunca de tensão.
Logo NÃO é possível treinar nem validar um forecaster de tensão como o de carga.

Este módulo faz uma ESTIMATIVA FÍSICA de 1ª ordem, derivada da carga que o FM já
prevê — não um modelo treinado nem validado contra medições:

    queda de tensão relativa (pu)   ΔV/V ≈ k · S_load / S_cc

  S_load(t) : potência aparente do PTD ao longo do tempo. Forma vinda do forecast
              de carga do FM no CP4 mais próximo, escalada pela potência do PTD ×
              nível de utilização (refinado pelo Usage Histogram do PTD).
  S_cc      : potência de curto-circuito MV no barramento da subestação que
              alimenta o PTD (mediana das subestações do município,
              caracteristicas-da-rede.csv).
  k         : multiplicador de impedância efetiva (fonte + alimentador MV) — NÃO
              calibrado (default 1.0 = só a fonte; valor real ≥ 1).

Limitações que NÃO devem ser escondidas:
  • Falta a impedância do alimentador subestação→PTD → k desconhecido.
  • Não há tensão medida por PTD → resultado é PERFIL RELATIVO indicativo, não
    metrológico. A FORMA (quando desce) é fiável; o NÍVEL absoluto não.
  • Scc é por município (não por subestação individual): aproximação.

Uso:
    from fm.predictor_fm import FMPredictor
    from fm.voltage import VoltageProxy
    vp = VoltageProxy(FMPredictor())
    vp.forecast("1010D2024400", "2026-03-15T00:00:00Z")
"""
from __future__ import annotations

import re

import numpy as np
import polars as pl

from fm.paths import CTT as CTT_DIR, EREDES

CTT = CTT_DIR / "pt_postal_codes.csv"

PTD_CSV = EREDES / "postos-transformacao-distribuicao.csv"
NET_CSV = EREDES / "caracteristicas-da-rede.csv"

V_NOMINAL_LV = 400.0  # tensão composta BT nominal (V) — referência p/ converter pu→volts


def _parse_coords(s: str | None) -> tuple[float, float] | None:
    if not s:
        return None
    m = re.findall(r"-?\d+\.\d+", s)
    return (float(m[0]), float(m[1])) if len(m) >= 2 else None


def _usage_midpoint(s: str | None) -> float:
    """'20%-39%' → 0.295; '0%-19%' → 0.095; 'N/D'/None → 0.30 (default conservador)."""
    if not s:
        return 0.30
    nums = [float(x) for x in re.findall(r"\d+", s)]
    if len(nums) >= 2:
        return (nums[0] + nums[1]) / 200.0
    if len(nums) == 1:
        return nums[0] / 100.0
    return 0.30


def _hist_peak_factor(s: str | None) -> float:
    """Fator de pico do PTD a partir do Usage Histogram (horas/ano por bin de carga).

    bin_p95 / bin_médio-ponderado-por-horas → quão mais carregado fica o PTD nas
    horas de ponta vs. a média. É um RÁCIO de índices de bin, logo não precisa do
    mapeamento bin→% físico (que não temos). Limitado a [1.0, 2.0]. Default 1.3.
    """
    if not s:
        return 1.3
    v = np.array([float(x) for x in re.findall(r"-?\d+\.?\d*", s)], dtype=float)
    if v.size == 0 or v.sum() <= 0:
        return 1.3
    idx = np.arange(v.size)
    mean_bin = (idx * v).sum() / v.sum()
    cum = np.cumsum(v) / v.sum()
    p95_bin = int(np.searchsorted(cum, 0.95))
    if mean_bin <= 0:
        return 1.3
    return float(np.clip((p95_bin + 1) / (mean_bin + 1), 1.0, 2.0))


class VoltageProxy:
    def __init__(self, fm):
        self.fm = fm
        self._build_static()

    # ── tabelas estáticas (uma vez) ───────────────────────────────────────────
    def _build_static(self):
        # Scc MV por município (prefixo de 4 dígitos = DistrictMunicipalityCode)
        net = pl.read_csv(NET_CSV, separator=";", infer_schema_length=2000).with_columns(
            pl.col("Installacion Code").str.slice(0, 4).alias("pfx"))
        scc_col = "Maximum short-circuit power MV [MVA]"
        muni = net.group_by("pfx").agg(pl.col(scc_col).median().alias("scc_mva"))
        self.scc_by_muni: dict[str, float] = {
            r["pfx"]: r["scc_mva"] for r in muni.iter_rows(named=True)
            if r["scc_mva"] is not None and r["scc_mva"] > 0}
        self.scc_global = float(net.filter(pl.col(scc_col) > 0)[scc_col].median())

        # PTDs (1 linha estática cada)
        ptd = pl.read_csv(PTD_CSV, separator=";", infer_schema_length=5000)
        self.ptd: dict[str, dict] = {}
        for r in ptd.iter_rows(named=True):
            code = r["Installation Code"]
            coords = _parse_coords(r["Geographic Coordinates"])
            if not code or coords is None:
                continue
            self.ptd[code] = {
                "code": code,
                "district": r["District"],
                "municipality": r["Municipality"],
                "lat": coords[0], "lon": coords[1],
                "installed_kva": float(r["Installed Power [kVA]"] or 0),
                "usage_frac": _usage_midpoint(r["Usage Level [%]"]),
                "peak_factor": _hist_peak_factor(r["Usage Histogram"]),
                "pfx": code[:4],
            }

        # centróides CP4 (CTT) restritos aos CP4 que o FM conhece
        known = set(self.fm.dom["cp4_consumption"]["nodes"])
        ctt = (pl.read_csv(CTT)
               .with_columns(pl.col("postal_code").str.slice(0, 4).alias("cp4"))
               .group_by("cp4").agg(pl.col("latitude").mean().alias("lat"),
                                    pl.col("longitude").mean().alias("lon")))
        ids, lat, lon = [], [], []
        for r in ctt.iter_rows(named=True):
            if r["cp4"] in known:
                ids.append(r["cp4"]); lat.append(r["lat"]); lon.append(r["lon"])
        self.cp4_ids = ids
        self.cp4_lat = np.array(lat); self.cp4_lon = np.array(lon)

    def _scc_mva(self, pfx: str) -> tuple[float, str]:
        if pfx in self.scc_by_muni:
            return self.scc_by_muni[pfx], "município"
        return self.scc_global, "global (fallback)"

    def _nearest_cp4(self, lat: float, lon: float) -> str:
        d = (self.cp4_lat - lat) ** 2 + (self.cp4_lon - lon) ** 2
        return self.cp4_ids[int(np.argmin(d))]

    # ── API ───────────────────────────────────────────────────────────────────
    def forecast(self, ptd_code: str, forecast_start, uk: float = 0.05,
                 k_upstream: float = 1.0, v_nominal: float = V_NOMINAL_LV) -> dict:
        """Estima o perfil de tensão no lado BT do PTD.

        Dois termos físicos:
          • transformador MT/BT (DOMINANTE, por-PTD):  ΔV/V ≈ uk · S_load/S_instalada
            uk = impedância de curto-circuito do transformador (típico 4-6%).
          • fonte a montante (subestação):             ΔV/V ≈ k_upstream · S_load/S_cc
        """
        info = self.ptd.get(ptd_code)
        if info is None:
            raise ValueError(f"PTD '{ptd_code}' não encontrado em {PTD_CSV.name}")
        if info["installed_kva"] <= 0:
            raise ValueError(f"PTD '{ptd_code}' sem potência instalada — não estimável.")

        scc_mva, scc_src = self._scc_mva(info["pfx"])
        cp4 = self._nearest_cp4(info["lat"], info["lon"])

        # forma temporal da carga: forecast do FM no CP4 mais próximo (kWh/h ~ kVA)
        recs = self.fm.predict("cp4_consumption", forecast_start, nodes=[cp4])
        shape = np.array([r["value"] for r in recs], dtype=float)
        times = [r["datetime_utc"] for r in recs]
        mean = shape.mean() if shape.mean() > 0 else 1.0

        # potência aparente do PTD: base (instalada × uso) modulada pela forma do FM,
        # com a amplitude relativa esticada pelo fator de pico do histograma do PTD
        s_base_kva = info["installed_kva"] * info["usage_frac"]
        rel = shape / mean                                     # ~1 em média
        rel = 1.0 + (rel - 1.0) * info["peak_factor"]          # acentua picos/vales
        s_load_kva = s_base_kva * np.clip(rel, 0.0, None)
        loading = s_load_kva / info["installed_kva"]           # fração de carga do PTD

        dv_tx = uk * loading                                   # queda no transformador
        dv_up = k_upstream * s_load_kva / (scc_mva * 1000.0)   # queda a montante
        dv_pu = dv_tx + dv_up                                  # queda total (pu)
        v_pu = 1.0 - dv_pu
        v_volts = v_pu * v_nominal

        preds = [{
            "datetime_utc": times[h],
            "v_pu": round(float(v_pu[h]), 5),
            "deviation_pct": round(float(-dv_pu[h] * 100), 4),  # negativo = queda
            "v_volts_est": round(float(v_volts[h]), 2),
            "loading_pct": round(float(loading[h] * 100), 2),
            "load_kva_est": round(float(s_load_kva[h]), 2),
        } for h in range(len(times))]

        return {
            "ptd": ptd_code,
            "district": info["district"],
            "municipality": info["municipality"],
            "method": "proxy físico de 1ª ordem (NÃO treinado, NÃO validado)",
            "model": "dV/V = uk*(S_load/S_inst) + k_up*(S_load/S_cc)",
            "params": {
                "uk_transformer": uk, "k_upstream": k_upstream,
                "scc_mva": round(scc_mva, 2), "scc_source": scc_src,
                "installed_kva": info["installed_kva"],
                "usage_frac": info["usage_frac"],
                "peak_factor": round(info["peak_factor"], 3),
                "s_base_kva": round(s_base_kva, 2),
                "nearest_cp4": cp4, "v_nominal_v": v_nominal,
            },
            "disclaimer": ("Sem tensão medida por PTD: perfil RELATIVO indicativo. A FORMA "
                           "(quando desce) é fiável; o NÍVEL absoluto depende de uk (4-6% típico) "
                           "e do alimentador MT, não calibrados contra medições."),
            "n_hours": len(times),
            "predictions": preds,
        }


if __name__ == "__main__":
    import sys
    from fm.predictor_fm import FMPredictor

    code = sys.argv[1] if len(sys.argv) > 1 else "1010D2024400"
    start = sys.argv[2] if len(sys.argv) > 2 else "2024-02-20T00:00:00Z"
    vp = VoltageProxy(FMPredictor())
    out = vp.forecast(code, start)
    print(f"PTD {out['ptd']} — {out['municipality']}, {out['district']}")
    p = out["params"]
    print(f"  modelo: {out['model']}")
    print(f"  uk={p['uk_transformer']}, Scc={p['scc_mva']} MVA ({p['scc_source']}), "
          f"CP4={p['nearest_cp4']}, S_base={p['s_base_kva']} kVA, fator_pico={p['peak_factor']}")
    print(f"  {out['disclaimer']}")
    print("  hora                        v_pu     desvio%   V_est   carga%  carga_kVA")
    for pr in out["predictions"][:12]:
        print(f"  {pr['datetime_utc']:26s} {pr['v_pu']:.4f}  {pr['deviation_pct']:+7.3f}  "
              f"{pr['v_volts_est']:6.1f}  {pr['loading_pct']:6.1f}  {pr['load_kva_est']:8.1f}")
