"""
STT Forecast API — day-ahead consumption forecasting for Portuguese cp4s.

Run:
    uvicorn fm.api:app --host 0.0.0.0 --port 8000     (após `pip install -e .`)

Endpoints:
    GET  /health
    GET  /domains
    GET  /forecast/all?forecast_start=...        — TODOS os domínios/nós num só pedido
    GET  /forecast/domain/{domain}/{forecast_start}?node=...
    GET  /grid/headroom?forecast_start=...&top=20    — stress/headroom (risco P90)
    GET  /grid/expansion?cagr=0.019&horizon=10       — cenário de expansão multi-ano
    GET  /grid/maintenance/{node}?duration_hours=4   — janela ótima de manutenção
    GET  /grid/ptd?top=20&sort_by=loading_pct        — nível PTD (72k, indicativo)
    GET  /grid/ptd/validate                           — validação agregada PTD vs CP4
    POST /forecast   {"forecast_start": "2024-02-15T00:00:00Z", "cp4": ["1000", "4475"]}
    GET  /forecast/{forecast_start}?cp4=1000&cp4=4475
"""

from contextlib import asynccontextmanager
from typing import List, Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import JSONResponse
from pydantic import BaseModel
import pandas as pd

from fm.predictor import SpatioTemporalPredictor
from fm.predictor_fm import FMPredictor
from fm.predictor_domain import DomainPredictor
from fm.grid import GridAnalyzer
from fm.ptd import PTDPlanner
from fm.context_window import context_info
from fm.paths import MODELS, PROCESSED

MODELS_DIR    = MODELS / "v1.00"
PROCESSED_DIR = PROCESSED
FM_BUNDLE     = "fm_v1"    # checkpoint foundational (cp4-FM, subestações, VE, pv/wind/hydro)
EXTRA_BUNDLE  = "fm_moe"   # serve SÓ os headers nacionais extra (consumo por tensão, produção)

predictor: SpatioTemporalPredictor | None = None
# Foundational model: o fm_v1 serve os domínios ricos + pv/wind/hydro. O cp4 de
# produção é o v1.00 dedicado (rotas /forecast). Os 11 nacionais extra (tiers de
# consumo + desagregação de produção) vivem só no fm_moe → 2ª instância dedicada.
fm: FMPredictor | None = None
fm_extra: FMPredictor | None = None
fm15: FMPredictor | None = None            # FM único a 15 min (models/fm_15m): subestações + nacionais
price_pred: DomainPredictor | None = None  # forecaster de preço OMIE (bundle dedicado models/price)
grid: GridAnalyzer | None = None      # análise de expansão/manutenção (usa o fm)
ptd_planner: PTDPlanner | None = None  # planner ao nível PTD (72k postos, indicativo)
EXTRA_DOMAINS: list[str] = []   # nacionais servidos pelo fm_moe (preenchido no arranque)

# Headers derivados por identidade de soma (pruned do treino por serem redundantes,
# mas servíveis sem erro). Mapa domínio_derivado → componentes a somar por hora.
DERIVED: dict[str, list[str]] = {
    "national_cons_total": ["national_cons_low", "national_cons_medium",
                            "national_cons_high", "national_cons_very"],
    "national_prod_total": ["national_prod_market", "national_prod_special"],
}

# Domínios calendário-dominados onde o FM perde ao naïve sazonal em held-out → servir
# o lag-168 (medido em 2026-01..04: national_cons_medium=MV FM MASE 2.6 vs naïve 1.0).
NAIVE_FALLBACK: set[str] = {"national_cons_medium"}


@asynccontextmanager
async def lifespan(app: FastAPI):
    global predictor, fm, fm_extra, fm15, price_pred, grid, ptd_planner, EXTRA_DOMAINS
    print("A carregar modelo cp4 v1.00 e dados...")
    predictor = SpatioTemporalPredictor(
        models_dir=MODELS_DIR,
        processed_dir=PROCESSED_DIR,
    )
    print(f"cp4 pronto. {predictor.N} CPs | device={predictor.device}")
    try:
        fm = FMPredictor(FM_BUNDLE)
        print(f"FM '{FM_BUNDLE}' pronto. domínios: {fm.domains()}")
    except Exception as e:
        print(f"FM '{FM_BUNDLE}' falhou a carregar: {e}")
    try:
        fm_extra = FMPredictor(EXTRA_BUNDLE)
        # só os nacionais extra: os que o fm_moe tem e o fm_v1 não serve (pv/wind/hydro
        # ficam no fm_v1). cp4/substation/ev do fm_moe são ignorados (regrediram).
        served = set(fm.dom) if fm else set()
        EXTRA_DOMAINS = [d for d in fm_extra.dom
                         if d.startswith("national_") and d not in served]
        print(f"FM extra '{EXTRA_BUNDLE}' pronto. nacionais extra: {EXTRA_DOMAINS}")
    except Exception as e:
        print(f"FM extra '{EXTRA_BUNDLE}' falhou a carregar: {e}")
    try:
        fm15 = FMPredictor("fm_15m")
        print(f"FM 15-min pronto. domínios: {fm15.domains()}")
    except Exception as e:
        print(f"FM 15-min falhou a carregar: {e}")
    try:
        price_pred = DomainPredictor("price")
        print(f"Forecaster de preço pronto (OMIE, {price_pred.unit}).")
    except Exception as e:
        print(f"Forecaster de preço falhou a carregar: {e}")
    try:
        if fm:
            grid = GridAnalyzer(fm)
            print("GridAnalyzer pronto (expansão/manutenção).")
    except Exception as e:
        print(f"GridAnalyzer falhou a carregar: {e}")
    try:
        if fm:
            ptd_planner = PTDPlanner(fm)
            print(f"PTDPlanner pronto ({ptd_planner.N} PTDs, calib ×{ptd_planner.cal:.3f}).")
    except Exception as e:
        print(f"PTDPlanner falhou a carregar: {e}")
    yield


app = FastAPI(
    title="STT Forecast API",
    description="Day-ahead electricity consumption forecasting for Portuguese cp4s (E-Redes).",
    version="1.0.0",
    lifespan=lifespan,
)


class ForecastRequest(BaseModel):
    forecast_start: str
    cp4: Optional[List[str]] = None
    model_config = {"json_schema_extra": {"example": {
        "forecast_start": "2024-02-15T00:00:00Z",
        "cp4": ["1000", "4475"]
    }}}


class SeriesRequest(BaseModel):
    """Modo 'série': dás a janela recente da TUA série e o NOSSO modelo prevê o
    passo seguinte (estilo Chronos, mas com o nosso FM). Mais contexto = melhor
    (idealmente 336h; o modelo é horário → saída horária)."""
    values: List[float]
    freq: str = "15min"                                   # "15min" (agrega 4→1) ou "1h"
    context_end: Optional[str] = None                     # ISO do último valor; default=agora
    pred_len: Optional[int] = None                        # nº de horas (≤ 24)
    covariates: Optional[dict] = None                     # opcional {coluna: [valores futuros]}
    model_config = {"json_schema_extra": {"example": {
        "values": [120.5, 118.2, 130.0],
        "freq": "1h",
        "context_end": "2026-05-11T23:00:00Z",
        "pred_len": 24
    }}}


# ── roteamento de domínios → fonte ──────────────────────────────────────────────
def _pred_len() -> int | None:
    return fm.PRED_LEN if fm else (predictor.PRED_LEN if predictor else None)


def _is_served(domain: str) -> bool:
    return (domain == "cp4_consumption" and predictor is not None) \
        or (fm is not None and domain in fm.dom and domain != "cp4_consumption") \
        or (fm_extra is not None and domain in EXTRA_DOMAINS) \
        or (fm15 is not None and domain in fm15.dom) \
        or (domain == "price" and price_pred is not None)


def _served_domains() -> dict[str, dict]:
    """Catálogo ordenado domínio → {source, unit, n_nodes}. cp4→v1.00, ricos→fm_v1,
    nacionais extra→fm_moe, totais→derivados por soma."""
    doms: dict[str, dict] = {}
    if predictor:
        doms["cp4_consumption"] = {"source": "v1.00", "unit": "kWh", "n_nodes": predictor.N}
    if fm:
        for d in fm.dom:
            if d == "cp4_consumption":
                continue
            doms[d] = {"source": FM_BUNDLE, "unit": fm.dom[d]["unit"], "n_nodes": fm.dom[d]["N"]}
    if fm_extra:
        for d in EXTRA_DOMAINS:
            src = "seasonal_naive" if d in NAIVE_FALLBACK else EXTRA_BUNDLE
            doms[d] = {"source": src, "unit": fm_extra.dom[d]["unit"],
                       "n_nodes": fm_extra.dom[d]["N"]}
    if fm15:
        for d in fm15.dom:
            doms[d] = {"source": "fm_15m", "unit": fm15.dom[d]["unit"],
                       "n_nodes": fm15.dom[d]["N"], "resolution": "15min"}
    if price_pred:
        doms["price"] = {"source": "price", "unit": price_pred.unit, "n_nodes": price_pred.N}
    for d, comps in DERIVED.items():
        if all(_is_served(c) for c in comps):
            doms[d] = {"source": "derived", "unit": "kWh", "n_nodes": 1}
    return doms


def _context(domain: str, start: Optional[str]) -> dict | None:
    """Janela de contexto usada para `start` (sem snap: se não há dados antes de `start`,
    é a mesma data de anos anteriores → context_years_back > 0)."""
    if domain == "cp4_consumption" and predictor:
        return context_info(predictor.resolve(start))
    if fm and domain in fm.dom and domain != "cp4_consumption":
        return context_info(fm.resolve(domain, start))
    if fm_extra and domain in EXTRA_DOMAINS:
        return context_info(fm_extra.resolve(domain, start))
    if fm15 and domain in fm15.dom:
        return context_info(fm15.resolve(domain, start))
    if domain == "price" and price_pred:
        return context_info(price_pred.resolve(start))
    if domain in DERIVED:
        return _context(DERIVED[domain][0], start)
    return None


def _predict_any(domain: str, start: Optional[str], nodes: Optional[List[str]] = None):
    """Devolve [{datetime_utc, node, value, unit}] para QUALQUER domínio servível,
    encaminhando para a fonte correta. start=None → logo após a última observação.
    Levanta KeyError se não for servível."""
    if domain == "cp4_consumption" and predictor:
        res = predictor.predict(start, cp4_filter=nodes or None)
        if nodes:
            keep = set(nodes); res = [r for r in res if r["cp4"] in keep]
        return [{"datetime_utc": r["datetime_utc"], "node": r["cp4"],
                 "value": r["predicted_kwh"], "unit": "kWh"} for r in res]
    if fm and domain in fm.dom and domain != "cp4_consumption":
        return fm.predict(domain, start, nodes=nodes or None)
    if fm_extra and domain in EXTRA_DOMAINS:
        if domain in NAIVE_FALLBACK:
            return fm_extra.predict_seasonal_naive(domain, start, nodes=nodes or None)
        return fm_extra.predict(domain, start, nodes=nodes or None)
    if fm15 and domain in fm15.dom:
        return fm15.predict(domain, start, nodes=nodes or None)
    if domain == "price" and price_pred:
        return price_pred.predict(start, nodes=nodes or None)
    if domain in DERIVED:
        agg: dict[str, float] = {}
        unit = "kWh"
        for comp in DERIVED[domain]:
            for r in _predict_any(comp, start):
                agg[r["datetime_utc"]] = agg.get(r["datetime_utc"], 0.0) + r["value"]
                unit = r["unit"]
        return [{"datetime_utc": t, "node": "PT", "value": round(v, 4), "unit": unit}
                for t, v in sorted(agg.items())]
    raise KeyError(domain)


@app.get("/health")
def health():
    return {"status": "ok", "n_cps": predictor.N if predictor else 0,
            "available_cp4s": predictor.cp4s if predictor else [],
            "fm_bundle": FM_BUNDLE if fm else None,
            "extra_bundle": EXTRA_BUNDLE if fm_extra else None,
            "domains": {d: {"source": m["source"], "n_nodes": m["n_nodes"], "unit": m["unit"]}
                        for d, m in _served_domains().items()}}


@app.get("/domains")
def domains():
    """Domínios servíveis + fonte + nós disponíveis por domínio."""
    out = {}
    for d, m in _served_domains().items():
        entry = {**m, "pred_len": _pred_len()}
        if fm and d in fm.dom:
            entry["nodes"] = fm.dom[d]["nodes"]
        elif fm_extra and d in EXTRA_DOMAINS:
            entry["nodes"] = fm_extra.dom[d]["nodes"]
        elif d == "cp4_consumption" and predictor:
            entry["nodes"] = predictor.cp4s
        else:
            entry["nodes"] = ["PT"]
        out[d] = entry
    return out


@app.get("/forecast/domain/{domain}/{forecast_start}")
def forecast_domain(domain: str, forecast_start: str,
                    node: Optional[List[str]] = Query(default=None)):
    """Forecast day-ahead para qualquer domínio servível (cp4, substação, VE, nacionais)."""
    served = _served_domains()
    if domain not in served:
        raise HTTPException(status_code=404,
                            detail=f"Domínio '{domain}' não servível. Ver /domains.")
    try:
        preds = _predict_any(domain, forecast_start, nodes=node or None)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except KeyError as e:
        raise HTTPException(status_code=422, detail=f"Nó(s) desconhecido(s): {e}")
    m = served[domain]
    return JSONResponse(content={"domain": domain, "source": m["source"], "unit": m["unit"],
                                 "forecast_start": forecast_start,
                                 "n_nodes": len(node) if node else m["n_nodes"],
                                 "n_hours": _pred_len(),
                                 "context": _context(domain, forecast_start),
                                 "predictions": preds})


@app.get("/forecast/all")
def forecast_all(
    forecast_start: Optional[str] = Query(
        default=None,
        description="ISO-8601. Omitir = previsão logo após a última observação de cada "
                    "domínio. Sem dados antes da data pedida → contexto da mesma data "
                    "de anos anteriores (o mais recente primeiro)."),
    domain: Optional[List[str]] = Query(
        default=None, description="Subconjunto de domínios; omitir = todos."),
    include_cp4_v100: bool = Query(
        default=True, description="Incluir o cp4 servido pelo v1.00 dedicado (produção)."),
):
    """TODOS os forecasts que o sistema produz, num só pedido.

    Para cada domínio servível devolve a previsão day-ahead (todos os nós), a começar
    em forecast_start (sem snap; ver `context` por domínio). Fontes: cp4→v1.00
    dedicado; subestações/VE/pv/wind/hydro→fm_v1; nacionais extra→fm_moe; totais
    derivados por soma. Esquema uniforme por registo: {datetime_utc, node, value, unit}.
    """
    start = forecast_start
    want = set(domain) if domain else None
    out: dict[str, dict] = {}

    for dom, m in _served_domains().items():
        if want is not None and dom not in want:
            continue
        if dom == "cp4_consumption" and not include_cp4_v100:
            continue
        try:
            preds = _predict_any(dom, start)
            out[dom] = {**m, "context": _context(dom, start), "predictions": preds}
        except Exception as e:
            out[dom] = {**m, "error": str(e)}

    if not out:
        raise HTTPException(status_code=503, detail="Nenhum modelo disponível.")
    return JSONResponse(content={
        "forecast_start_requested": forecast_start,
        "n_hours": _pred_len(),
        "n_domains": len(out),
        "domains": out,
    })


@app.post("/forecast/series")
def forecast_series(req: SeriesRequest):
    """Previsão a partir de uma SÉRIE que tu dás (estilo Chronos, com o nosso FM).
    Não usa os dados guardados — só os teus valores. Mais contexto = melhor
    (idealmente 336h horárias). Saída: valores HORÁRIOS."""
    if fm is None:
        raise HTTPException(status_code=503, detail="FM indisponível.")
    if not req.values:
        raise HTTPException(status_code=422, detail="`values` não pode ser vazio.")
    try:
        preds = fm.predict_series(req.values, context_end=req.context_end,
                                  freq=req.freq, pred_len=req.pred_len,
                                  covariates=req.covariates)
    except Exception as e:
        raise HTTPException(status_code=422, detail=str(e))
    return {"mode": "series", "model": FM_BUNDLE, "freq_in": req.freq,
            "n_input": len(req.values), "n_hours": len(preds),
            "note": "saída horária; dá mais contexto (até 336h) p/ melhor precisão",
            "predictions": preds}


@app.get("/grid/headroom")
def grid_headroom(
    forecast_start: Optional[str] = Query(
        default=None, description="ISO-8601; omitir = previsão mais recente."),
    top: int = Query(default=20, description="Nº de subestações a devolver."),
    sort_by: str = Query(default="priority",
        description="priority | loading_firm_pct | headroom_firm_MVA | hosting_capacity_MVA | saidi_mt_min"),
):
    """Expansão/manutenção: previsão de carga do FM × capacidade real das subestações
    → carga de pico prevista, % utilização (firme N-1 e térmica), headroom, hosting
    capacity (novas ligações), fiabilidade (SAIDI/SAIFI) e prioridade de reforço."""
    if not grid:
        raise HTTPException(status_code=503, detail="GridAnalyzer indisponível.")
    start = forecast_start
    try:
        full = grid.headroom(start, sort_by=sort_by)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    return JSONResponse(content={
        "forecast_start_requested": forecast_start,
        "n_substations": len(full),
        "n_over_firm": int((full["loading_firm_pct"] > 100).sum()),
        "n_over_thermal": int((full["loading_thermal_pct"] > 100).sum()),
        "n_hosting_saturated": int((full["hosting_capacity_MVA"] == 0).sum()),
        "substations": full.head(top).to_dict(orient="records"),
    })


@app.get("/grid/expansion")
def grid_expansion(
    forecast_start: Optional[str] = Query(default=None),
    cagr: float = Query(default=0.019, description="Crescimento anual da carga (default 1.9%, real 2023→2025)."),
    horizon: int = Query(default=10, description="Horizonte em anos."),
    top: int = Query(default=20),
):
    """Cenário de expansão multi-ano: projeta o pico ao CAGR → ano de saturação da
    capacidade firme/térmica por subestação; cruza com hosting capacity (=0 bloqueia
    novas ligações de VE/PV). Ordenado pela saturação mais próxima."""
    if not grid:
        raise HTTPException(status_code=503, detail="GridAnalyzer indisponível.")
    full = grid.expansion_scenario(forecast_start,
                                   cagr=cagr, horizon=horizon)
    return JSONResponse(content={
        "cagr": cagr, "horizon_years": horizon,
        "n_over_firm_now": int((full["years_to_firm"] == 0).sum()),
        "n_saturate_within_horizon": int(((full["years_to_firm"] > 0) &
                                          (full["years_to_firm"] <= horizon)).sum()),
        "n_hosting_blocked": int(full["hosting_blocked"].sum()),
        "substations": full.head(top).to_dict(orient="records"),
    })


@app.get("/grid/maintenance/{node}")
def grid_maintenance(node: str, forecast_start: Optional[str] = Query(default=None),
                     duration_hours: int = Query(default=4)):
    """Janela ótima de manutenção p/ uma subestação: melhor vale de carga day-ahead
    (previsão FM) e melhor janela recorrente (perfil semanal)."""
    if not grid:
        raise HTTPException(status_code=503, detail="GridAnalyzer indisponível.")
    try:
        return JSONResponse(content=grid.maintenance_windows(
            node, forecast_start, duration_hours=duration_hours))
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))


@app.get("/grid/ptd")
def grid_ptd(
    forecast_start: Optional[str] = Query(default=None),
    top: int = Query(default=20),
    sort_by: str = Query(default="loading_pct",
        description="loading_pct | headroom_kva | clients | peak_load_kva"),
):
    """Nível PTD (72k postos MT/BT): stress/headroom estimado por PTD + risco de fluxo
    inverso. INDICATIVO — carga por-PTD é estimada (não medida); calibrada por validação
    agregada vs CP4 (Spearman ~0.83, nível ×calib). Ver /grid/ptd/validate."""
    if not ptd_planner:
        raise HTTPException(status_code=503, detail="PTDPlanner indisponível.")
    start = forecast_start
    df = ptd_planner.stress(start, top=top, sort_by=sort_by)
    return JSONResponse(content={
        "level": "PTD", "indicative": True,
        "calibration_factor": round(ptd_planner.cal, 3),
        "summary": ptd_planner.summary(start),
        "ptds": df.to_dict(orient="records"),
    })


@app.get("/grid/ptd/validate")
def grid_ptd_validate():
    """Validação agregada do nível PTD: Σ carga estimada dos PTDs por CP4 vs carga
    real medida do CP4 (única validação possível — não há carga medida por-PTD)."""
    if not ptd_planner:
        raise HTTPException(status_code=503, detail="PTDPlanner indisponível.")
    return JSONResponse(content=ptd_planner.validate_aggregate())


@app.get("/locations")
def locations(domain: str = Query(default="cp4_consumption")):
    """Localidades (distrito/concelho) consultáveis por nome, com cobertura de CP4 no FM."""
    if not fm:
        return {}
    return {"domain": domain, "locations": fm.locations(domain)}


@app.get("/forecast/location/{name}/{forecast_start}")
def forecast_location(name: str, forecast_start: str,
                      level: Optional[str] = Query(default=None,
                          description="'concelho' ou 'distrito'; omitir = concelho e depois distrito"),
                      domain: str = Query(default="cp4_consumption")):
    """Forecast day-ahead agregado por NOME de lugar (ex: /forecast/location/Lisboa/2024-02-15T00:00:00Z)."""
    if not fm:
        raise HTTPException(status_code=503, detail="Foundational model indisponível.")
    try:
        return JSONResponse(content=fm.predict_location(name, forecast_start,
                                                        level=level, domain=domain))
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))


@app.post("/forecast")
def forecast_post(req: ForecastRequest):
    return _run_forecast(req.forecast_start, req.cp4)


@app.get("/forecast/{forecast_start}")
def forecast_get(
    forecast_start: str,
    cp4: Optional[List[str]] = Query(default=None),
):
    return _run_forecast(forecast_start, cp4)


def _run_forecast(forecast_start: str, cp4_filter: Optional[List[str]] = None):
    try:
        ts = pd.Timestamp(forecast_start)
    except Exception:
        raise HTTPException(status_code=400, detail=f"Data inválida: '{forecast_start}'. "
                            "Usar formato ISO-8601, ex: 2024-02-15T00:00:00Z")

    # Validar cp4s pedidos
    if cp4_filter:
        unknown = [c for c in cp4_filter if c not in predictor.cp4_idx]
        if unknown:
            raise HTTPException(status_code=422,
                                detail=f"Códigos postais desconhecidos: {unknown}. "
                                       f"Consultar /health para a lista completa.")

    try:
        results = predictor.predict(ts, cp4_filter=cp4_filter or None)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    if cp4_filter:
        cp4_set = set(cp4_filter)
        results  = [r for r in results if r["cp4"] in cp4_set]

    return JSONResponse(content={
        "forecast_start":  str(ts),
        "context":         context_info(predictor.resolve(ts)),   # years_back>0 → contexto de anos anteriores
        "n_cps":           len(cp4_filter) if cp4_filter else predictor.N,
        "n_hours":         predictor.PRED_LEN,
        "predictions":     results,
    })
