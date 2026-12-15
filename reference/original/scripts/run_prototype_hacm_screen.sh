#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
GPU_ID="${1:-0}"
if ! [[ "${GPU_ID}" =~ ^[0-9]+$ ]]; then
  echo "ERROR: GPU_ID must be a non-negative integer" >&2
  exit 2
fi

cd "${PROJECT_DIR}"
for REQUIRED in \
  results/archive_dev_v22/results_oe_formal/oe_ovr_lora_fold1_seed42_e3ef67cdb4/model.pt \
  results/archive_dev_v22/results_alignedmargin_audited/alignedmargin_fold1_seed42_edc29bd1ef/metrics.json \
  docs/protocols_dev/PROTOTYPE_HACM_SCREEN_PROTOCOL.md; do
  test -s "${REQUIRED}"
done

echo "[1/3] Running audited tests..."
bash scripts/run_env.sh -m pytest -q
echo "[2/3] Checking physical GPU ${GPU_ID}..."
nvidia-smi --id="${GPU_ID}" --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv,noheader
export CUDA_VISIBLE_DEVICES="${GPU_ID}"

mkdir -p logs
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
LOG="logs/prototype_hacm_fold1_seed42_${STAMP}.log"
echo "[3/3] Running frozen zero-training prototype-HACM screen..."
bash scripts/run_env.sh scripts/run_prototype_hacm_screen.py \
  --checkpoint results/archive_dev_v22/results_oe_formal/oe_ovr_lora_fold1_seed42_e3ef67cdb4/model.pt \
  --reference-hacm results/archive_dev_v22/results_alignedmargin_audited/alignedmargin_fold1_seed42_edc29bd1ef/metrics.json \
  --max-prototype-per-class 1000 \
  --feature-batch-size 128 --workers 4 \
  --output-root results/archive_dev_v22/results_prototype_hacm \
  2>&1 | tee "${LOG}"

RESULT="$(sed -n 's/^result: //p' "${LOG}" | tail -n 1)"
test -s "${RESULT}"
bash scripts/run_env.sh -c '
import json, sys
p=json.load(open(sys.argv[1], encoding="utf-8"))
if p["gate"]["passed"]:
    print("Prototype-HACM Fold1 screen PASSED; validate unchanged on Fold2.")
else:
    print("Prototype-HACM Fold1 screen FAILED; stop this combination.")
' "${RESULT}"
echo "Result: ${RESULT}"
echo "Log: ${LOG}"
