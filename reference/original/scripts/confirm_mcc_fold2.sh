#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BASE_MODEL="${1:-${PROJECT_DIR}/results/archive_dev_v22/results_formal/ovr_lora_fold2_seed42_4ac17cd0d8/model.pt}"
GPU_ID="${2:-0}"
SEED=42

cd "${PROJECT_DIR}"
for REQUIRED in "${BASE_MODEL}" manifests/dev_v22/fold2.csv manifests/dev_v22/manifest_lock.json \
  weights/dinov2_vitb14_pretrain.pth docs/protocols_dev/CLASS_CONDITIONAL_PROTOCOL.md; do
  test -s "${REQUIRED}"
done
if ! [[ "${GPU_ID}" =~ ^[0-9]+$ ]]; then
  echo "ERROR: GPU_ID must be a non-negative integer" >&2
  exit 2
fi

echo "[1/5] Running all audited tests..."
bash scripts/run_env.sh -m pytest -q
echo "[2/5] Checking GPU ${GPU_ID}..."
nvidia-smi --id="${GPU_ID}" \
  --query-gpu=index,name,memory.used,memory.total,utilization.gpu \
  --format=csv,noheader
export CUDA_VISIBLE_DEVICES="${GPU_ID}"

mkdir -p logs results/archive_dev_v22/results_mcc_confirm
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
NO_OE_LOG="logs/fold2_no_oe_dual_${STAMP}.log"
TRAIN_LOG="logs/fold2_oe_train_${STAMP}.log"
EEF_LOG="logs/fold2_oe_eef_${STAMP}.log"
MCC_LOG="logs/fold2_mcc_confirm_${STAMP}.log"

echo "[3/5] Building the locked Fold2 no-OE Dual reference..."
bash scripts/run_env.sh scripts/run_dual_fusion.py \
  --checkpoint "${BASE_MODEL}" \
  --feature-batch-size 128 \
  --workers 4 \
  --output-root results/archive_dev_v22/results_mcc_confirm/no_oe_dual 2>&1 | tee "${NO_OE_LOG}"
NO_OE_METRICS="$(sed -n 's/^result: //p' "${NO_OE_LOG}" | tail -n 1)"
test -s "${NO_OE_METRICS}"

echo "[4/5] Training the protocol-matched Fold2 OE checkpoint..."
bash scripts/run_env.sh scripts/run_ovr_formal.py \
  --fold fold2 \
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
  --output-root results/archive_dev_v22/results_mcc_confirm/oe_model 2>&1 | tee "${TRAIN_LOG}"
OE_METRICS="$(sed -n 's/^result: //p' "${TRAIN_LOG}" | tail -n 1)"
OE_MODEL="${OE_METRICS%/metrics.json}/model.pt"
test -s "${OE_MODEL}"

echo "[5/5] Evaluating frozen OE-EEF and the locked MCC candidate..."
bash scripts/run_env.sh scripts/run_entropy_ovr_fusion.py \
  --checkpoint "${OE_MODEL}" \
  --reference-metrics "${NO_OE_METRICS}" \
  --fusion-rule weighted \
  --feature-batch-size 128 \
  --workers 4 \
  --output-root results/archive_dev_v22/results_mcc_confirm/oe_eef 2>&1 | tee "${EEF_LOG}"
EEF_METRICS="$(sed -n 's/^result: //p' "${EEF_LOG}" | tail -n 1)"
test -s "${EEF_METRICS}"

bash scripts/run_env.sh scripts/run_entropy_ovr_fusion.py \
  --checkpoint "${OE_MODEL}" \
  --reference-metrics "${NO_OE_METRICS}" \
  --oe-reference-metrics "${EEF_METRICS}" \
  --fusion-rule classconditional \
  --feature-batch-size 128 \
  --workers 4 \
  --output-root results/archive_dev_v22/results_mcc_confirm/mcc 2>&1 | tee "${MCC_LOG}"

MCC_METRICS="$(sed -n 's/^result: //p' "${MCC_LOG}" | tail -n 1)"
test -s "${MCC_METRICS}"

if bash scripts/run_env.sh -c '
import json
import sys

with open(sys.argv[1], encoding="utf-8") as handle:
    payload = json.load(handle)

valid = (
    payload.get("config", {}).get("fold") == "fold2"
    and payload.get("primary_method") == "oe_eef_classconditional"
    and payload.get("gates", {}).get("overall_passed") is True
)
if not valid:
    print("Fold2 MCC confirmation FAILED: locked gates did not all pass.", file=sys.stderr)
    raise SystemExit(1)
print("Fold2 MCC confirmation PASSED: all locked gates passed.")
' "${MCC_METRICS}"; then
  CONFIRMATION_STATUS="PASSED"
else
  CONFIRMATION_STATUS="FAILED"
fi

echo "Fold2 no-OE reference: ${NO_OE_METRICS}"
echo "Fold2 OE model: ${OE_MODEL}"
echo "Fold2 OE-EEF reference: ${EEF_METRICS}"
echo "Fold2 MCC result: ${MCC_METRICS}"
echo "Confirmation log: ${MCC_LOG}"
echo "Locked Fold2 confirmation: ${CONFIRMATION_STATUS}"

if [[ "${CONFIRMATION_STATUS}" != "PASSED" ]]; then
  exit 3
fi
