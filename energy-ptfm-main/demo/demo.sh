#!/usr/bin/env bash
# Demo do Foundational Model — imprime previsões formatadas para a reunião.
#   ./demo/demo.sh                      (usa http://localhost:8000)
#   ./demo/demo.sh http://outro:8000    (outro endereço)
set -euo pipefail
BASE="${1:-http://localhost:8000}"

line(){ printf '\n\033[1;36m== %s ==\033[0m\n' "$1"; }
# imprime as primeiras N horas de um forecast: data | valor | unidade
show(){ # $1=domínio  $2=forecast_start  $3=query(opcional, ex: node=1000)  $4=nº horas
  local url="$BASE/forecast/domain/$1/$2"; [ -n "${3:-}" ] && url="$url?$3"
  local j; if ! j=$(curl -fsS --max-time 30 "$url"); then echo "  (falhou: $url)"; return; fi
  echo "$j" | jq -r --argjson n "${4:-6}" '
    "  fonte=\(.source)  unidade=\(.unit)  início=\(.context.start // .forecast_start)" + (if .context.context_years_back > 0 then "  contexto=\(.context.context_start[0:10])→\(.context.context_end[0:10]) (-\(.context.context_years_back)a)" else "" end),
    (.predictions[:$n][] | "    \(.datetime_utc[0:16])   \(.value)   \(.unit)")'
}

line "1) Estado da API"
curl -fsS --max-time 10 "$BASE/health" | jq -r '"  status=\(.status)  | CPs=\(.n_cps)  | FM=\(.fm_bundle)"' \
  || { echo "  API NÃO responde em $BASE — corre:  docker compose up -d"; exit 1; }

line "2) Catálogo de domínios servidos"
curl -fsS "$BASE/domains" | jq -r '(.domains // .) | to_entries[] | "  \(.key|.[0:24]) \(.value.source) (\(.value.unit))"'

line "3) PREÇO grossista OMIE — €/MWh (futuro, meteo ECMWF)"
show price 2026-05-20T00:00:00Z "" 6

line "4) EÓLICA nacional — kWh (melhor caso meteo-driven, MASE ~0.5–0.9)"
show national_wind 2026-05-12T00:00:00Z "" 6

line "5) SOLAR PV nacional — kWh (perfil diurno: ~0 de noite, pico a meio-dia)"
show national_pv 2026-05-12T00:00:00Z "" 14

line "6) CONSUMO por CP4 (Lisboa 1000) — kWh (modelo dedicado v1.00)"
show cp4_consumption 2024-02-15T00:00:00Z "node=1000" 6

printf '\n\033[1;32mPronto. Mais detalhe interativo no browser: %s/docs\033[0m\n' "$BASE"
