#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CHECKPOINT="${1:-${PROJECT_DIR}/results/archive_dev_v22/results_oe_formal/oe_ovr_lora_fold1_seed42_e3ef67cdb4/model.pt}"
GPU_ID="${2:-0}"
NO_OE_REFERENCE="${PROJECT_DIR}/results/archive_dev_v22/results_fusion/dual_fold1_seed42_b4cfa224fb/metrics.json"
OE_REFERENCE="${PROJECT_DIR}/results/archive_dev_v22/results_entropy_fusion/eef_fold1_seed42_37674e201e/metrics.json"

cd "${PROJECT_DIR}"
for REQUIRED in "${CHECKPOINT}" "${NO_OE_REFERENCE}" "${OE_REFERENCE}" \
  docs/protocols_dev/CLASS_CONDITIONAL_PROTOCOL.md weights/dinov2_vitb14_pretrain.pth; do
  test -s "${REQUIRED}"
done
if ! [[ "${GPU_ID}" =~ ^[0-9]+$ ]]; then
  echo "ERROR: GPU_ID must be a non-negative integer" >&2
  exit 2
fi

echo "[1/3] Running all audited tests..."
bash scripts/run_env.sh -m pytest -q
echo "[2/3] Checking GPU ${GPU_ID}..."
nvidia-smi --id="${GPU_ID}" \
  --query-gpu=index,name,memory.used,memory.total,utilization.gpu \
  --format=csv,noheader
export CUDA_VISIBLE_DEVICES="${GPU_ID}"

mkdir -p logs
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
LOG_PATH="logs/oe_eef_classconditional_fold1_${STAMP}.log"

echo "[3/3] Zero-training mineral-class conditional EEF validation..."
bash scripts/run_env.sh scripts/run_entropy_ovr_fusion.py \
  --checkpoint "${CHECKPOINT}" \
  --reference-metrics "${NO_OE_REFERENCE}" \
  --oe-reference-metrics "${OE_REFERENCE}" \
  --fusion-rule classconditional \
  --feature-batch-size 128 \
  --workers 4 \
  --output-root results/archive_dev_v22/results_classconditional_fusion 2>&1 | tee "${LOG_PATH}"

echo "Completed. No model training was performed."
echo "Results: results/archive_dev_v22/results_classconditional_fusion/"
echo "Log: ${LOG_PATH}"
