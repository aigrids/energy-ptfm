#!/usr/bin/env bash
cd "$(dirname "$0")/.."   # raiz do repo
export CTX_LEN=1344 PRED_LEN=96 PATCH_LEN=96 TRAIN_STRIDE=48 VAL_STRIDE=24 TEST_STRIDE=96
for dom in national_pv_15m national_hydro_15m national_cons_total_15m; do
  echo "===== $(date +%H:%M) treino $dom ====="
  .venv/bin/python training/train_domain.py "$dom"
done
echo "===== nacionais 15m concluídos ====="
