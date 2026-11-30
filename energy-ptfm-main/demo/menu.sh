#!/usr/bin/env bash
# Ponto de entrada único para a demo do Foundational Model.
#   ./demo/menu.sh
set -uo pipefail
cd "$(dirname "$0")"
ROOT="$(cd .. && pwd)"
BASE="${BASE:-http://localhost:8000}"

pause(){ printf '\n\033[2m(Enter para voltar ao menu)\033[0m'; read -r _; }

while true; do
  printf '\033[2J\033[H'   # limpar ecrã
  printf '\033[1;36m========= Foundational Model — demo =========\033[0m\n'
  # estado da API
  if curl -fsS --max-time 5 "$BASE/health" >/dev/null 2>&1; then
    printf '  API: \033[1;32mUP\033[0m  (%s)\n' "$BASE"
  else
    printf '  API: \033[1;31mEM BAIXO\033[0m — opção 4 para arrancar\n'
  fi
  cat <<'MENU'

  1) Demo guiada (preço, eólica, solar, consumo)
  2) Forecast de um dia → todos os domínios
  3) Dados-grafo da rede + topologia
  4) Arrancar / reiniciar a API (Docker)
  5) Abrir interface no browser (/docs)
  0) Sair

MENU
  read -rp "Escolhe [0-5]: " op
  case "$op" in
    1) ./demo.sh "$BASE"; pause ;;
    2) read -rp "Data (AAAA-MM-DD, vazio = perguntar): " d
       read -rp "Domínio p/ perfil horário (vazio = resumo de todos): " dom
       ./forecast_day.sh "$d" "$dom" "$BASE"; pause ;;
    3) "$ROOT/.venv/bin/python" "$ROOT/experiments/graph_data.py"; pause ;;
    4) (cd "$ROOT" && docker compose up -d)
       printf 'A aguardar a API'; for i in $(seq 1 50); do
         curl -fsS --max-time 5 "$BASE/health" >/dev/null 2>&1 && { printf ' OK\n'; break; }
         printf '.'; sleep 6; done; pause ;;
    5) printf 'Abre no browser: \033[4m%s/docs\033[0m\n' "$BASE"
       command -v xdg-open >/dev/null && xdg-open "$BASE/docs" >/dev/null 2>&1 || true
       pause ;;
    0) exit 0 ;;
    *) printf '\033[1;31mOpção inválida.\033[0m\n'; sleep 1 ;;
  esac
done
