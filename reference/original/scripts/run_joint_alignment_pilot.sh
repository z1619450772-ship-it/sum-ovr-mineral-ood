#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CHECKPOINT="${1:-${PROJECT_DIR}/results/archive_dev_v22/results_oe_formal/oe_ovr_lora_fold1_seed42_e3ef67cdb4/model.pt}"
GPU_ID="${2:-0}"
REFERENCE="${PROJECT_DIR}/results/archive_dev_v22/results_fusion/dual_fold1_seed42_b4cfa224fb/metrics.json"

cd "${PROJECT_DIR}"
for REQUIRED in "${CHECKPOINT}" "${REFERENCE}" \
  docs/protocols_dev/JOINT_ALIGNMENT_PROTOCOL.md weights/dinov2_vitb14_pretrain.pth; do
  test -s "${REQUIRED}"
done
if ! [[ "${GPU_ID}" =~ ^[0-9]+$ ]]; then
  echo "ERROR: GPU_ID must be a non-negative integer" >&2
  exit 2
fi

echo "[1/4] Running all tests..."
bash scripts/run_env.sh -m pytest -q
echo "[2/4] Checking GPU ${GPU_ID}..."
nvidia-smi --id="${GPU_ID}" \
  --query-gpu=index,name,memory.used,memory.total,utilization.gpu \
  --format=csv,noheader
export CUDA_VISIBLE_DEVICES="${GPU_ID}"

mkdir -p logs
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
TRAIN_LOG="logs/joint_alignment_pilot_${STAMP}.log"
EVAL_LOG="logs/joint_alignment_eval_${STAMP}.log"

echo "[3/4] Running capped 3-epoch Joint OE--OvR pilot..."
bash scripts/run_env.sh scripts/run_joint_alignment_pilot.py \
  --checkpoint "${CHECKPOINT}" \
  --epochs 3 \
  --max-train-per-class 100 \
  --max-aux-per-class 100 \
  --max-calibration-per-class 100 \
  --batch-size 64 \
  --workers 4 \
  --lora-lr 1e-5 \
  --ovr-lr 1e-4 \
  --ovr-id-weight 0.5 \
  --oe-weight 0.05 \
  --ovr-aux-weight 0.2 2>&1 | tee "${TRAIN_LOG}"

MODEL_PATH="$(sed -n 's/^model: //p' "${TRAIN_LOG}" | tail -n 1)"
if [[ ! -s "${MODEL_PATH}" ]]; then
  echo "ERROR: pilot model could not be resolved" >&2
  exit 3
fi

echo "[4/4] Evaluating fixed OE-EEF on the full locked split..."
bash scripts/run_env.sh scripts/run_entropy_ovr_fusion.py \
  --checkpoint "${MODEL_PATH}" \
  --reference-metrics "${REFERENCE}" \
  --fusion-rule weighted \
  --feature-batch-size 128 \
  --workers 4 \
  --output-root results/archive_dev_v22/results_joint_fusion 2>&1 | tee "${EVAL_LOG}"

echo "Pilot model: ${MODEL_PATH}"
echo "Training log: ${TRAIN_LOG}"
echo "Evaluation log: ${EVAL_LOG}"
