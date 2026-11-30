#!/usr/bin/env bash
# Forecast de UM dia → todos os domínios de uma vez.
#   ./demo/forecast_day.sh                      (pergunta ano/mês/dia)
#   ./demo/forecast_day.sh 2026-05-12           (resumo de todos os domínios)
#   ./demo/forecast_day.sh 2026-05-12 price     (perfil horário de um domínio)
#   ./demo/forecast_day.sh 2026-05-12 national_wind http://host:8000
set -euo pipefail

# --- argumentos ---
DATE="${1:-}"; DOM="${2:-}"; BASE="${3:-http://localhost:8000}"
if [ -z "$DATE" ]; then
  read -rp "Ano  (ex 2026): " Y
  read -rp "Mês  (1-12):    " M
  read -rp "Dia  (1-31):    " D
  DATE=$(printf '%04d-%02d-%02d' "$Y" "$M" "$D")
fi
START="${DATE}T00:00:00Z"
printf '\n\033[1;36m== Forecasts para %s ==\033[0m\n' "$DATE"

# --- modo 1 domínio: perfil horário (agrega nós por hora) ---
if [ -n "$DOM" ]; then
  url="$BASE/forecast/domain/$DOM/$START"
  j=$(curl -fsS --max-time 60 "$url") || { echo "falhou: $url"; exit 1; }
  echo "$j" | jq -r '"domínio=\(.domain)  fonte=\(.source)  unidade=\(.unit)  início=\(.context.start // .forecast_start)" + (if .context.context_years_back > 0 then "  contexto=\(.context.context_start[0:10])→\(.context.context_end[0:10]) (-\(.context.context_years_back)a)" else "" end)'
  echo "$j" | jq -r '.unit as $u | .predictions | group_by(.datetime_utc)[] |
    "  \(.[0].datetime_utc[0:16])   \(([.[].value]|add)|.*100|round/100)   \($u)"'
  exit 0
fi

# --- modo geral: resumo de TODOS os domínios ---
j=$(curl -fsS --max-time 120 "$BASE/forecast/all?forecast_start=$START") \
  || { echo "API não responde em $BASE — corre:  docker compose up -d"; exit 1; }

echo "$j" | jq -r '
  .domains | to_entries[] | .key as $k | .value as $v | ($v.unit // "") as $u |
  (if $v.error then "ERRO: \($v.error[0:38])"
   elif (($v.predictions|type)=="array" and ($v.predictions|length)>0) then
     [$v.predictions[].value] as $x |
     ($x|add) as $sum | ($x|max) as $mx | (($x|add)/($x|length)) as $avg | ($x|min) as $mn |
     (if $u=="EUR/MWh" then "média \($avg|round)  min \($mn|round)  máx \($mx|round) €/MWh"
      else "total/dia \($sum|floor) kWh  ·  pico/h \($mx|floor)" end)
   else "(sem previsão)" end) as $s |
  "  \($k)\t\($v.source)\tinício \((($v.context.start // "—"))[0:10])  ctx -\($v.context.context_years_back // 0)a\tnós \($v.n_nodes // 0)\t\($s)"
' | column -t -s $'\t'

printf '\n\033[2mNota: cada domínio usa a sua última data com dados (col. "snap"); o cp4 está congelado em 2024-02.\033[0m\n'
printf '\033[2mPerfil horário de um domínio:  ./demo/forecast_day.sh %s national_wind\033[0m\n' "$DATE"
