#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
FOLD="${1:-fold1}"
BASE_MODEL="${2:-${PROJECT_DIR}/results/archive_dev_v22/results_formal/ovr_lora_fold1_seed42_f6d06fb7ec/model.pt}"
SEED="${3:-42}"
GPU_ID="${4:-0}"

case "${FOLD}" in
  fold1|fold2|fold3) ;;
  *) echo "ERROR: fold must be fold1, fold2, or fold3" >&2; exit 2 ;;
esac
if ! [[ "${SEED}" =~ ^[0-9]+$ && "${GPU_ID}" =~ ^[0-9]+$ ]]; then
  echo "ERROR: seed and GPU_ID must be non-negative integers" >&2
  exit 2
fi
if [[ ! -s "${BASE_MODEL}" ]]; then
  echo "ERROR: audited base model.pt not found: ${BASE_MODEL}" >&2
  exit 2
fi

cd "${PROJECT_DIR}"
test -s weights/dinov2_vitb14_pretrain.pth
test -s "manifests/dev_v22/${FOLD}.csv"
test -s manifests/dev_v22/manifest_lock.json

echo "[1/4] Running all audited tests..."
bash scripts/run_env.sh -m pytest -q

echo "[2/4] Checking physical GPU ${GPU_ID}..."
nvidia-smi --id="${GPU_ID}" --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv,noheader
export CUDA_VISIBLE_DEVICES="${GPU_ID}"

mkdir -p logs
RUN_STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
TRAIN_LOG="logs/oe_ovr_${FOLD}_seed${SEED}_${RUN_STAMP}.log"
FUSION_LOG="logs/oe_dual_${FOLD}_seed${SEED}_${RUN_STAMP}.log"

echo "[3/4] OE-uniform continuation + frozen-feature OvR..."
echo "Base model: ${BASE_MODEL}"
echo "Training log: ${TRAIN_LOG}"
bash scripts/run_env.sh scripts/run_ovr_formal.py \
  --fold "${FOLD}" \
  --seed "${SEED}" \
  --resume-teacher "${BASE_MODEL}" \
  --teacher-epochs 0 \
  --oe-epochs 3 \
  --oe-lr 1e-5 \
  --oe-weight 0.02 \
  --head-epochs 25 \
  --lora-rank 16 \
  --lora-alpha 16 \
  --lora-dropout 0.05 \
  --head-lr 1e-3 \
  --ocl-aux-weight 0.05 \
  --batch-size 64 \
  --feature-batch-size 128 \
  --workers 4 \
  --output-root results/archive_dev_v22/results_oe_formal 2>&1 | tee "${TRAIN_LOG}"

METRICS_PATH="$(sed -n 's/^result: //p' "${TRAIN_LOG}" | tail -n 1)"
MODEL_PATH="${METRICS_PATH%/metrics.json}/model.pt"
if [[ ! -s "${MODEL_PATH}" ]]; then
  echo "ERROR: could not resolve trained model from ${TRAIN_LOG}" >&2
  exit 3
fi

echo "[4/4] Evaluating locked alpha=0.25 Energy--OvR ID-ECDF fusion..."
echo "Fusion log: ${FUSION_LOG}"
bash scripts/run_env.sh scripts/run_dual_fusion.py \
  --checkpoint "${MODEL_PATH}" \
  --feature-batch-size 128 \
  --workers 4 \
  --output-root results/archive_dev_v22/results_oe_fusion 2>&1 | tee "${FUSION_LOG}"

echo "Completed."
echo "OE metrics: ${METRICS_PATH}"
echo "OE model: ${MODEL_PATH}"
echo "Fusion results: results/archive_dev_v22/results_oe_fusion/"
