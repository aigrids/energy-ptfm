"""
Resolução do forecast_start pedido → janela de contexto no painel. SEM snap:

  - a previsão começa SEMPRE no instante pedido (horas de saída e calendário são dele);
  - se o painel tem alvo observado nas horas imediatamente antes desse instante, esse
    é o contexto (caso normal, years_back=0);
  - senão (ex.: data no futuro, para além do último alvo observado), usa como contexto
    a MESMA janela de calendário de anos anteriores — o ano mais recente com dados
    primeiro (29-set-2026 → 29-set-2025 → 29-set-2024 → ...);
  - as covariáveis futuras (meteo/preço) vêm do dia pedido se o painel as tiver
    (horas futuras com forecast ECMWF), senão do mesmo dia do ano usado no contexto.

forecast_start=None → previsão logo a seguir à última observação (o "mais recente").
"""
import bisect
import pandas as pd


def _find(ts_sorted, t):
    i = bisect.bisect_left(ts_sorted, t)
    return i if i < len(ts_sorted) and ts_sorted[i] == t else None


def resolve_start(ts_sorted, t_idx, n_obs, forecast_start, step, context_len):
    """
    ts_sorted   : timestamps do painel, ordenados
    t_idx       : timestamp → índice no painel
    n_obs       : nº de passos do painel com alvo observado (o resto são horas futuras
                  só com covariáveis)
    step        : passo temporal da série (1h ou 15min)
    context_len : nº de passos de contexto do modelo (só p/ reportar a janela)

    Devolve dict(start, t0, t_fut, years_back, context_start, context_end):
      start  : Timestamp pedido (UTC) — início das horas de saída
      t0     : índice no painel onde acaba o contexto (contexto = painel[t0-CL:t0])
      t_fut  : índice no painel das covariáveis futuras
    """
    step = pd.Timedelta(step)
    if forecast_start is None:
        i = n_obs
        start = (pd.Timestamp(ts_sorted[i]) if i < len(ts_sorted)
                 else pd.Timestamp(ts_sorted[i - 1]) + step)
        t0 = t_fut = t_idx[ts_sorted[i - 1]] + 1
        years_back = 0
    else:
        start = pd.Timestamp(forecast_start)
        start = start.tz_localize("UTC") if start.tzinfo is None else start.tz_convert("UTC")
        if start != start.floor(step):
            raise ValueError(f"forecast_start {start} não está alinhado ao passo da série ({step}).")
        first = pd.Timestamp(ts_sorted[0])
        years_back = 0
        while True:
            cand = start - pd.DateOffset(years=years_back)
            if cand <= first:
                raise ValueError(f"Sem contexto observado antes de {start} nem na mesma data "
                                 f"de anos anteriores (1º dado: {first}).")
            i = _find(ts_sorted, cand)
            if i is not None and t_idx[ts_sorted[i]] <= n_obs:
                break
            years_back += 1
        t0 = t_idx[ts_sorted[i]]
        i_req = _find(ts_sorted, start)
        t_fut = t_idx[ts_sorted[i_req]] if i_req is not None else t0

    return dict(start=start, t0=t0, t_fut=t_fut, years_back=years_back,
                context_start=str(pd.Timestamp(ts_sorted[max(0, i - context_len)])),
                context_end=str(pd.Timestamp(ts_sorted[i - 1])))


def context_info(r: dict) -> dict:
    """Parte JSON-ável do resultado de resolve_start (p/ as respostas da API)."""
    return {"start": str(r["start"]), "context_start": r["context_start"],
            "context_end": r["context_end"], "context_years_back": r["years_back"]}
