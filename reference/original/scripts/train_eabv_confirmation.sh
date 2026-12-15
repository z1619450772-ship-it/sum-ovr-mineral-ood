#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
FOLD="${1:-fold1}"
SEED="${2:-2026}"
GPU_ID="${3:-0}"

case "${FOLD}" in
  fold1|fold2|fold3) ;;
  *) echo "ERROR: fold must be fold1, fold2, or fold3" >&2; exit 2 ;;
esac
if ! [[ "${SEED}" =~ ^[0-9]+$ && "${GPU_ID}" =~ ^[0-9]+$ ]]; then
  echo "ERROR: seed and GPU_ID must be non-negative integers" >&2
  exit 2
fi
if [[ "${SEED}" != "2026" && "${SEED}" != "3407" ]]; then
  echo "ERROR: frozen confirmation seeds are 2026 and 3407" >&2
  exit 2
fi

cd "${PROJECT_DIR}"
for REQUIRED in \
  "manifests/dev_v22/${FOLD}.csv" manifests/dev_v22/manifest_lock.json \
  weights/dinov2_vitb14_pretrain.pth \
  docs/protocols_dev/ALIGNED_MARGIN_PROTOCOL.md specs/ENERGY_ANCHORED_BOUNDED_VETO_PROTOCOL.md \
  docs/final_chain/EABV_CONFIRMATION_PROTOCOL.md; do
  test -s "${REQUIRED}"
done

echo "[1/7] Running audited tests..."
bash scripts/run_env.sh -m pytest -q

echo "[2/7] Checking physical GPU ${GPU_ID}..."
nvidia-smi --id="${GPU_ID}" --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv,noheader
export CUDA_VISIBLE_DEVICES="${GPU_ID}"

RUN_ROOT="results/archive_dev_v22/results_eabv_confirmation/seed${SEED}/${FOLD}"
mkdir -p "${RUN_ROOT}" logs
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
PREFIX="logs/eabv_confirm_${FOLD}_seed${SEED}_${STAMP}"

echo "[3/7] Training ID-only teacher..."
bash scripts/run_env.sh scripts/run_ovr_formal.py \
  --fold "${FOLD}" --seed "${SEED}" \
  --teacher-epochs 8 --oe-epochs 0 --head-epochs 25 \
  --lora-rank 16 --lora-alpha 16 --lora-dropout 0.05 \
  --lora-lr 2e-4 --head-lr 1e-3 --ocl-aux-weight 0.05 \
  --batch-size 64 --feature-batch-size 128 --workers 4 --warmup-epochs 1 \
  --output-root "${RUN_ROOT}/id" 2>&1 | tee "${PREFIX}_id.log"
ID_METRICS="$(sed -n 's/^result: //p' "${PREFIX}_id.log" | tail -n 1)"
ID_MODEL="${ID_METRICS%/metrics.json}/model.pt"
test -s "${ID_MODEL}"

echo "[4/7] Applying the locked OE continuation..."
bash scripts/run_env.sh scripts/run_ovr_formal.py \
  --fold "${FOLD}" --seed "${SEED}" --resume-teacher "${ID_MODEL}" \
  --teacher-epochs 0 --oe-epochs 3 --oe-lr 1e-5 --oe-weight 0.02 \
  --head-epochs 25 --lora-rank 16 --lora-alpha 16 --lora-dropout 0.05 \
  --head-lr 1e-3 --ocl-aux-weight 0.05 \
  --batch-size 64 --feature-batch-size 128 --workers 4 \
  --output-root "${RUN_ROOT}/oe" 2>&1 | tee "${PREFIX}_oe.log"
OE_METRICS="$(sed -n 's/^result: //p' "${PREFIX}_oe.log" | tail -n 1)"
OE_MODEL="${OE_METRICS%/metrics.json}/model.pt"
test -s "${OE_MODEL}"

echo "[5/7] Building the seed-matched OE-EEF calibration reference..."
bash scripts/run_env.sh scripts/run_entropy_ovr_fusion.py \
  --checkpoint "${OE_MODEL}" --fusion-rule weighted \
  --feature-batch-size 128 --workers 4 --output-root "${RUN_ROOT}/eef" \
  2>&1 | tee "${PREFIX}_eef.log"
EEF_METRICS="$(sed -n 's/^result: //p' "${PREFIX}_eef.log" | tail -n 1)"
test -s "${EEF_METRICS}"

echo "[6/7] Building the seed-matched HACM reference..."
bash scripts/run_env.sh scripts/run_entropy_ovr_fusion.py \
  --checkpoint "${OE_MODEL}" --oe-reference-metrics "${EEF_METRICS}" \
  --fusion-rule alignedmargin --feature-batch-size 128 --workers 4 \
  --output-root "${RUN_ROOT}/hacm" 2>&1 | tee "${PREFIX}_hacm.log"
HACM_METRICS="$(sed -n 's/^result: //p' "${PREFIX}_hacm.log" | tail -n 1)"
test -s "${HACM_METRICS}"

echo "[7/7] Evaluating frozen EABV..."
bash scripts/run_env.sh scripts/run_energy_anchored_veto.py \
  --checkpoint "${OE_MODEL}" --id-checkpoint "${ID_MODEL}" \
  --reference-hacm "${HACM_METRICS}" --output-root "${RUN_ROOT}/eabv" \
  --max-memory-per-class 1000 --knn-k 50 \
  --feature-batch-size 128 --workers 4 2>&1 | tee "${PREFIX}_eabv.log"
EABV_METRICS="$(sed -n 's/^result: //p' "${PREFIX}_eabv.log" | tail -n 1)"
test -s "${EABV_METRICS}"

if [[ "${FOLD}" == "fold1" && "${SEED}" == "2026" ]]; then
  bash scripts/run_env.sh -c '
import json, sys
payload = json.load(open(sys.argv[1], encoding="utf-8"))
if not payload.get("gate", {}).get("passed", False):
    print("Stage A FAILED; do not launch later confirmation stages.", file=sys.stderr)
    raise SystemExit(3)
print("Stage A PASSED; Fold2/Fold3 seed2026 are now eligible.")
' "${EABV_METRICS}"
fi

echo "Completed one frozen confirmation unit."
echo "ID model: ${ID_MODEL}"
echo "OE model: ${OE_MODEL}"
echo "EABV metrics: ${EABV_METRICS}"
echo "Log prefix: ${PREFIX}"
