#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEFAULT_CHECKPOINT="${PROJECT_DIR}/results/archive_dev_v22/results_oe_formal/oe_ovr_lora_fold1_seed42_e3ef67cdb4/model.pt"
DEFAULT_REFERENCE="${PROJECT_DIR}/results/archive_dev_v22/results_fusion/dual_fold1_seed42_b4cfa224fb/metrics.json"
CHECKPOINT="${1:-${DEFAULT_CHECKPOINT}}"
REFERENCE="${2:-${DEFAULT_REFERENCE}}"
GPU_ID="${3:-0}"

if ! [[ "${GPU_ID}" =~ ^[0-9]+$ ]]; then
  echo "ERROR: GPU_ID must be a non-negative integer" >&2
  exit 2
fi
for REQUIRED in   "${CHECKPOINT}"   "${REFERENCE}"   "${PROJECT_DIR}/docs/protocols_dev/ENTROPY_OVR_PROTOCOL.md"   "${PROJECT_DIR}/weights/dinov2_vitb14_pretrain.pth"; do
  if [[ ! -s "${REQUIRED}" ]]; then
    echo "ERROR: required file not found or empty: ${REQUIRED}" >&2
    exit 2
  fi
done

cd "${PROJECT_DIR}"
echo "[1/3] Running all audited tests..."
bash scripts/run_env.sh -m pytest -q

echo "[2/3] Checking physical GPU ${GPU_ID}..."
nvidia-smi --id="${GPU_ID}"   --query-gpu=index,name,memory.used,memory.total,utilization.gpu   --format=csv,noheader
export CUDA_VISIBLE_DEVICES="${GPU_ID}"

mkdir -p logs
RUN_STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
LOG_PATH="logs/oe_entropy_ovr_fold1_${RUN_STAMP}.log"

echo "[3/3] Zero-training fixed alpha=0.25 OE Entropy--OvR evaluation..."
echo "Checkpoint: ${CHECKPOINT}"
echo "Reference: ${REFERENCE}"
echo "Log: ${LOG_PATH}"
bash scripts/run_env.sh scripts/run_entropy_ovr_fusion.py   --checkpoint "${CHECKPOINT}"   --reference-metrics "${REFERENCE}"   --feature-batch-size 128   --workers 4   --output-root results/archive_dev_v22/results_entropy_fusion 2>&1 | tee "${LOG_PATH}"

echo "Completed. No model training was performed."
echo "Results: results/archive_dev_v22/results_entropy_fusion/"
echo "Log: ${LOG_PATH}"
