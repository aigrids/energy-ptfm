#!/usr/bin/env bash
# Clean shared-vs-scratch comparison at the SAME scale (640/8), with the corrected
# finetune protocol (head-warmup + discriminative encoder LR) for the shared init.
# Sequential so the single GPU is never double-booked. Survives disconnects (nohup).
set -u
cd "$(dirname "$0")/.."   # raiz do repo
PY=.venv/bin/python
DOMAINS=(substation_load ev_consumption national_pv national_wind national_hydro)

for d in "${DOMAINS[@]}"; do
  echo "===== [$d] shared (pretrained + head-warmup + disc-LR) ====="
  $PY training/train_domain.py "$d" --init shared_v2      2>&1 | tee "logs/ft_${d}_shared_v2.log"
  echo "===== [$d] scratch_big (same 640/8 scale, random init) ====="
  $PY training/train_domain.py "$d" --arch-from shared_v2 2>&1 | tee "logs/ft_${d}_scratchbig.log"
done
echo "ALL DONE"
