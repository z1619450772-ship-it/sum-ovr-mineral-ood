#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
FOLD="${1:-fold1}"
SEED="${2:-42}"
GPU_ID="${3:-0}"

case "${FOLD}" in
  fold1|fold2|fold3) ;;
  *) echo "ERROR: fold must be fold1, fold2, or fold3" >&2; exit 2 ;;
esac
if ! [[ "${SEED}" =~ ^[0-9]+$ ]]; then
  echo "ERROR: seed must be a non-negative integer" >&2
  exit 2
fi
if ! [[ "${GPU_ID}" =~ ^[0-9]+$ ]]; then
  echo "ERROR: GPU_ID must be a non-negative integer" >&2
  exit 2
fi

cd "${PROJECT_DIR}"
test -s weights/dinov2_vitb14_pretrain.pth
test -s "manifests/dev_v22/${FOLD}.csv"
test -s manifests/dev_v22/manifest_lock.json

echo "[1/3] Running audited unit tests..."
bash scripts/run_env.sh -m pytest -q

echo "[2/3] GPU status..."
nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv,noheader
if ! nvidia-smi --id="${GPU_ID}" --query-gpu=index --format=csv,noheader >/dev/null 2>&1; then
  echo "ERROR: physical GPU ${GPU_ID} is not visible in this container" >&2
  exit 2
fi

mkdir -p logs
RUN_STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
LOG_PATH="logs/formal_${FOLD}_seed${SEED}_${RUN_STAMP}.log"
export CUDA_VISIBLE_DEVICES="${GPU_ID}"

echo "[3/3] Starting locked formal run: fold=${FOLD}, seed=${SEED}, physical_gpu=${GPU_ID}"
echo "Log: ${LOG_PATH}"
bash scripts/run_env.sh scripts/run_ovr_formal.py \
  --fold "${FOLD}" \
  --seed "${SEED}" \
  --teacher-epochs 8 \
  --head-epochs 25 \
  --lora-rank 16 \
  --lora-alpha 16 \
  --lora-dropout 0.05 \
  --lora-lr 2e-4 \
  --head-lr 1e-3 \
  --ocl-aux-weight 0.05 \
  --batch-size 64 \
  --feature-batch-size 128 \
  --workers 4 \
  --warmup-epochs 1 \
  --output-root results/archive_dev_v22/results_formal 2>&1 | tee "${LOG_PATH}"

echo "Completed. Metrics are under results/archive_dev_v22/results_formal/; full log: ${LOG_PATH}"
