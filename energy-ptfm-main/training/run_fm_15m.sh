#!/usr/bin/env bash
cd "$(dirname "$0")/.."   # raiz do repo
export RES15=1
echo "===== $(date +%F\ %H:%M) PRÉ-TREINO 15min (shared_v2_15m) ====="
.venv/bin/python training/pretrain_multidomain.py || { echo "PRETRAIN FALHOU"; exit 1; }
echo "===== $(date +%F\ %H:%M) FINETUNE 15min (fm_15m) ====="
STEPS=40000 .venv/bin/python training/finetune_multidomain.py || { echo "FINETUNE FALHOU"; exit 1; }
echo "===== $(date +%F\ %H:%M) FM 15min CONCLUÍDO → models/fm_15m ====="
