#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
GPU="${1:-0}"
PYTHON="${PYTHON:-python}"
MODE="${2:-capstp}"
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
DATASETS=(Set5 Set14 B100 Urban100)
COUNTS=(5 14 100 100)
for i in "${!DATASETS[@]}"; do
  "$PYTHON" -u experiments/pgd_components/run.py \
    --gpu "$GPU" --config "configs/test_attack/test-${DATASETS[$i]}-attack.yaml" \
    --methods "$MODE" --sources liif lte aliif lmf \
    --start 0 --end "${COUNTS[$i]}" \
    --seed "$((20261019+i*1000000))" \
    --scales 2 3 4 6 8 12 18 24 30 \
    --output "results/$MODE/${DATASETS[$i]}"
done
