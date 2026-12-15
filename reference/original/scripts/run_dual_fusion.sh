#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEFAULT_CHECKPOINT="${PROJECT_DIR}/results/archive_dev_v22/results_formal/ovr_lora_fold1_seed42_f6d06fb7ec/model.pt"
CHECKPOINT="${1:-${DEFAULT_CHECKPOINT}}"
GPU_ID="${2:-0}"

if ! [[ "${GPU_ID}" =~ ^[0-9]+$ ]]; then
  echo "ERROR: GPU_ID must be a non-negative integer" >&2
  exit 2
fi
if [[ ! -s "${CHECKPOINT}" ]]; then
  echo "ERROR: checkpoint not found or empty: ${CHECKPOINT}" >&2
  exit 2
fi

cd "${PROJECT_DIR}"
echo "[1/3] Running audited unit tests..."
bash scripts/run_env.sh -m pytest -q

echo "[2/3] Checking GPU ${GPU_ID}..."
if ! nvidia-smi --id="${GPU_ID}" --query-gpu=index,name,memory.used,memory.total --format=csv,noheader; then
  echo "ERROR: physical GPU ${GPU_ID} is not visible" >&2
  exit 2
fi

mkdir -p logs
RUN_STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
LOG_PATH="logs/dual_fusion_${RUN_STAMP}.log"
export CUDA_VISIBLE_DEVICES="${GPU_ID}"

echo "[3/3] Evaluating locked Energy--OvR ECDF fusion..."
echo "Checkpoint: ${CHECKPOINT}"
echo "Log: ${LOG_PATH}"
bash scripts/run_env.sh scripts/run_dual_fusion.py \
  --checkpoint "${CHECKPOINT}" \
  --feature-batch-size 128 \
  --workers 4 \
  --output-root results/archive_dev_v22/results_fusion 2>&1 | tee "${LOG_PATH}"

echo "Completed. Results are under results/archive_dev_v22/results_fusion/; full log: ${LOG_PATH}"
