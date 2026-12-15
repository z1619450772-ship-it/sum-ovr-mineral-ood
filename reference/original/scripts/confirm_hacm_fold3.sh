#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
GPU_ID="${1:-0}"
SEED=42

if ! [[ "${GPU_ID}" =~ ^[0-9]+$ ]]; then
  echo "ERROR: GPU_ID must be a non-negative integer" >&2
  exit 2
fi
cd "${PROJECT_DIR}"
for REQUIRED in manifests/dev_v22/fold3.csv manifests/dev_v22/manifest_lock.json weights/dinov2_vitb14_pretrain.pth docs/protocols_dev/ALIGNED_MARGIN_PROTOCOL.md; do
  test -s "${REQUIRED}"
done

echo "[1/7] Running all audited tests..."
bash scripts/run_env.sh -m pytest -q

echo "[2/7] Checking physical GPU ${GPU_ID}..."
nvidia-smi --id="${GPU_ID}" --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv,noheader
export CUDA_VISIBLE_DEVICES="${GPU_ID}"

mkdir -p logs results/archive_dev_v22/results_hacm_confirm
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
BASE_LOG="logs/fold3_id_base_${STAMP}.log"
NO_OE_LOG="logs/fold3_no_oe_dual_${STAMP}.log"
OE_LOG="logs/fold3_oe_train_${STAMP}.log"
EEF_LOG="logs/fold3_oe_eef_${STAMP}.log"
HACM_LOG="logs/fold3_hacm_${STAMP}.log"

echo "[3/7] Training the locked Fold3 ID-only DINOv2-LoRA teacher..."
bash scripts/run_env.sh scripts/run_ovr_formal.py \
  --fold fold3 --seed "${SEED}" \
  --teacher-epochs 8 --oe-epochs 0 --head-epochs 25 \
  --lora-rank 16 --lora-alpha 16 --lora-dropout 0.05 \
  --lora-lr 2e-4 --head-lr 1e-3 --ocl-aux-weight 0.05 \
  --batch-size 64 --feature-batch-size 128 --workers 4 \
  --warmup-epochs 1 \
  --output-root results/archive_dev_v22/results_hacm_confirm/id_base 2>&1 | tee "${BASE_LOG}"
BASE_METRICS="$(sed -n "s/^result: //p" "${BASE_LOG}" | tail -n 1)"
BASE_MODEL="${BASE_METRICS%/metrics.json}/model.pt"
test -s "${BASE_MODEL}"

echo "[4/7] Building the protocol-matched no-OE reference..."
bash scripts/run_env.sh scripts/run_dual_fusion.py \
  --checkpoint "${BASE_MODEL}" --feature-batch-size 128 --workers 4 \
  --output-root results/archive_dev_v22/results_hacm_confirm/no_oe_dual 2>&1 | tee "${NO_OE_LOG}"
NO_OE_METRICS="$(sed -n "s/^result: //p" "${NO_OE_LOG}" | tail -n 1)"
test -s "${NO_OE_METRICS}"

echo "[5/7] Applying the locked OE continuation and retraining frozen-feature heads..."
bash scripts/run_env.sh scripts/run_ovr_formal.py \
  --fold fold3 --seed "${SEED}" --resume-teacher "${BASE_MODEL}" \
  --teacher-epochs 0 --oe-epochs 3 --oe-lr 1e-5 --oe-weight 0.02 \
  --head-epochs 25 --lora-rank 16 --lora-alpha 16 --lora-dropout 0.05 \
  --head-lr 1e-3 --ocl-aux-weight 0.05 \
  --batch-size 64 --feature-batch-size 128 --workers 4 \
  --output-root results/archive_dev_v22/results_hacm_confirm/oe_model 2>&1 | tee "${OE_LOG}"
OE_METRICS="$(sed -n "s/^result: //p" "${OE_LOG}" | tail -n 1)"
OE_MODEL="${OE_METRICS%/metrics.json}/model.pt"
test -s "${OE_MODEL}"

echo "[6/7] Evaluating the locked OE-EEF reference..."
bash scripts/run_env.sh scripts/run_entropy_ovr_fusion.py \
  --checkpoint "${OE_MODEL}" --reference-metrics "${NO_OE_METRICS}" \
  --fusion-rule weighted --feature-batch-size 128 --workers 4 \
  --output-root results/archive_dev_v22/results_hacm_confirm/oe_eef 2>&1 | tee "${EEF_LOG}"
EEF_METRICS="$(sed -n "s/^result: //p" "${EEF_LOG}" | tail -n 1)"
test -s "${EEF_METRICS}"

echo "[7/7] Evaluating frozen HACM (no tuning, fixed zero margin threshold)..."
bash scripts/run_env.sh scripts/run_entropy_ovr_fusion.py \
  --checkpoint "${OE_MODEL}" \
  --reference-metrics "${NO_OE_METRICS}" \
  --oe-reference-metrics "${EEF_METRICS}" \
  --fusion-rule alignedmargin --feature-batch-size 128 --workers 4 \
  --output-root results/archive_dev_v22/results_hacm_confirm/hacm 2>&1 | tee "${HACM_LOG}"
HACM_METRICS="$(sed -n "s/^result: //p" "${HACM_LOG}" | tail -n 1)"
test -s "${HACM_METRICS}"

bash scripts/run_env.sh -c "
import json, sys
p=json.load(open(sys.argv[1], encoding=\"utf-8\"))
valid=(p.get(\"config\",{}).get(\"fold\")==\"fold3\" and
       p.get(\"primary_method\")==\"oe_ovr_aligned_calibrated_margin\" and
       p.get(\"config\",{}).get(\"forbidden_test_ood\") is True and
       p.get(\"gates\",{}).get(\"overall_passed\") is True)
if not valid:
    print(\"Fold3 HACM cross-fold confirmation FAILED. Keep it as a development-fold result.\", file=sys.stderr)
    raise SystemExit(3)
print(\"Fold3 HACM cross-fold confirmation PASSED (consumed development fold, not held-out validation).\")
" "${HACM_METRICS}"

echo "Fold3 ID base: ${BASE_MODEL}"
echo "Fold3 no-OE reference: ${NO_OE_METRICS}"
echo "Fold3 OE model: ${OE_MODEL}"
echo "Fold3 OE-EEF reference: ${EEF_METRICS}"
echo "Fold3 HACM result: ${HACM_METRICS}"
echo "Fold3 HACM log: ${HACM_LOG}"
