#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
GPU_ID="${1:-0}"
OE_EPOCHS="${2:-6}"
SEED=42

OE_SCREEN_BASE_MODEL="${OE_SCREEN_BASE_MODEL:-${PROJECT_DIR}/results/archive_dev_v22/results_formal/ovr_lora_fold1_seed42_f6d06fb7ec/model.pt}"
OE_SCREEN_NO_OE_REFERENCE="${OE_SCREEN_NO_OE_REFERENCE:-${PROJECT_DIR}/results/archive_dev_v22/results_fusion/dual_fold1_seed42_b4cfa224fb/metrics.json}"
OE_SCREEN_OE3_HACM_REFERENCE="${OE_SCREEN_OE3_HACM_REFERENCE:-${PROJECT_DIR}/results/archive_dev_v22/results_alignedmargin_audited/alignedmargin_fold1_seed42_edc29bd1ef/metrics.json}"

if ! [[ "${GPU_ID}" =~ ^[0-9]+$ ]]; then
  echo "ERROR: GPU_ID must be a non-negative integer" >&2
  exit 2
fi
case "${OE_EPOCHS}" in
  6|10) ;;
  *) echo "ERROR: OE_EPOCHS must be 6 or 10; OE=3 is the frozen reference" >&2; exit 2 ;;
esac

cd "${PROJECT_DIR}"
for REQUIRED in \
  "${OE_SCREEN_BASE_MODEL}" \
  "${OE_SCREEN_NO_OE_REFERENCE}" \
  "${OE_SCREEN_OE3_HACM_REFERENCE}" \
  manifests/dev_v22/fold1.csv \
  manifests/dev_v22/manifest_lock.json \
  weights/dinov2_vitb14_pretrain.pth \
  docs/protocols_dev/OE_EPOCH_SCREEN_PROTOCOL.md \
  docs/protocols_dev/ALIGNED_MARGIN_PROTOCOL.md; do
  if [[ ! -s "${REQUIRED}" ]]; then
    echo "ERROR: required audited input is missing: ${REQUIRED}" >&2
    exit 2
  fi
done

echo "[1/6] Running audited tests..."
bash scripts/run_env.sh -m pytest -q

echo "[2/6] Checking physical GPU ${GPU_ID}..."
nvidia-smi --id="${GPU_ID}" --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv,noheader
export CUDA_VISIBLE_DEVICES="${GPU_ID}"

mkdir -p logs results/archive_dev_v22/results_oe_epoch_screen/summaries
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
TRAIN_LOG="logs/oe_epoch${OE_EPOCHS}_fold1_seed${SEED}_${STAMP}.log"
EEF_LOG="logs/oe_epoch${OE_EPOCHS}_eef_fold1_seed${SEED}_${STAMP}.log"
HACM_LOG="logs/oe_epoch${OE_EPOCHS}_hacm_fold1_seed${SEED}_${STAMP}.log"
SUMMARY="results/archive_dev_v22/results_oe_epoch_screen/summaries/fold1_seed${SEED}_oe${OE_EPOCHS}_${STAMP}.json"

echo "[3/6] Training OE=${OE_EPOCHS} from the same audited ID-only Teacher..."
bash scripts/run_env.sh scripts/run_ovr_formal.py \
  --fold fold1 --seed "${SEED}" \
  --resume-teacher "${OE_SCREEN_BASE_MODEL}" \
  --teacher-epochs 0 \
  --oe-epochs "${OE_EPOCHS}" --oe-lr 1e-5 --oe-weight 0.02 \
  --head-epochs 25 \
  --lora-rank 16 --lora-alpha 16 --lora-dropout 0.05 \
  --head-lr 1e-3 --ocl-aux-weight 0.05 \
  --batch-size 64 --feature-batch-size 128 --workers 4 \
  --output-root "results/archive_dev_v22/results_oe_epoch_screen/oe${OE_EPOCHS}_model" \
  2>&1 | tee "${TRAIN_LOG}"

MODEL_METRICS="$(sed -n 's/^result: //p' "${TRAIN_LOG}" | tail -n 1)"
MODEL_PATH="${MODEL_METRICS%/metrics.json}/model.pt"
test -s "${MODEL_METRICS}"
test -s "${MODEL_PATH}"

echo "[4/6] Evaluating the matched OE-EEF reference..."
bash scripts/run_env.sh scripts/run_entropy_ovr_fusion.py \
  --checkpoint "${MODEL_PATH}" \
  --reference-metrics "${OE_SCREEN_NO_OE_REFERENCE}" \
  --fusion-rule weighted --feature-batch-size 128 --workers 4 \
  --output-root "results/archive_dev_v22/results_oe_epoch_screen/oe${OE_EPOCHS}_eef" \
  2>&1 | tee "${EEF_LOG}"
EEF_METRICS="$(sed -n 's/^result: //p' "${EEF_LOG}" | tail -n 1)"
test -s "${EEF_METRICS}"

echo "[5/6] Evaluating the unchanged HACM rule..."
bash scripts/run_env.sh scripts/run_entropy_ovr_fusion.py \
  --checkpoint "${MODEL_PATH}" \
  --reference-metrics "${OE_SCREEN_NO_OE_REFERENCE}" \
  --oe-reference-metrics "${EEF_METRICS}" \
  --fusion-rule alignedmargin --feature-batch-size 128 --workers 4 \
  --output-root "results/archive_dev_v22/results_oe_epoch_screen/oe${OE_EPOCHS}_hacm" \
  2>&1 | tee "${HACM_LOG}"
HACM_METRICS="$(sed -n 's/^result: //p' "${HACM_LOG}" | tail -n 1)"
test -s "${HACM_METRICS}"

echo "[6/6] Applying the frozen OE-epoch upgrade gate..."
bash scripts/run_env.sh -c '
import json
import sys
from pathlib import Path

baseline_hacm_path = Path(sys.argv[1])
candidate_model_path = Path(sys.argv[2])
candidate_hacm_path = Path(sys.argv[3])
summary_path = Path(sys.argv[4])
oe_epochs = int(sys.argv[5])

baseline_hacm = json.loads(baseline_hacm_path.read_text(encoding="utf-8"))
candidate_model = json.loads(candidate_model_path.read_text(encoding="utf-8"))
candidate_hacm = json.loads(candidate_hacm_path.read_text(encoding="utf-8"))
baseline_model_path = Path(baseline_hacm["config"]["checkpoint"]).with_name("metrics.json")
baseline_model = json.loads(baseline_model_path.read_text(encoding="utf-8"))

if candidate_hacm["config"]["fold"] != "fold1" or candidate_hacm["config"]["seed"] != 42:
    raise RuntimeError("Candidate is not the frozen Fold1/seed42 screen")
if candidate_model["config"]["oe_epochs"] != oe_epochs:
    raise RuntimeError("Candidate model OE epoch count does not match the request")
if not candidate_model["training"]["oe_uniform"]:
    raise RuntimeError("Candidate lacks OE training history")

method = "oe_ovr_aligned_calibrated_margin"
baseline = baseline_hacm["methods"][method]
candidate = candidate_hacm["methods"][method]
baseline_cal_macro = baseline_model["training"]["oe_uniform"][-1]["validation"]["macro_accuracy"]
candidate_cal_macro = candidate_model["training"]["oe_uniform"][-1]["validation"]["macro_accuracy"]

deltas = {
    "macro_far_gain": baseline["macro_far"] - candidate["macro_far"],
    "macro_auroc_gain": candidate["macro_auroc_id_positive"] - baseline["macro_auroc_id_positive"],
    "fpr95_gain": baseline["standard_fpr95"] - candidate["standard_fpr95"],
    "macro_f1_k1_gain": candidate["macro_f1_k1"] - baseline["macro_f1_k1"],
    "calibration_macro_accuracy_gain": candidate_cal_macro - baseline_cal_macro,
}
checks = {
    "material_far_or_fpr95_gain": deltas["macro_far_gain"] >= 0.02 or deltas["fpr95_gain"] >= 0.03,
    "macro_far_not_worse": deltas["macro_far_gain"] >= 0.0,
    "macro_auroc_not_worse": deltas["macro_auroc_gain"] >= 0.0,
    "fpr95_not_worse": deltas["fpr95_gain"] >= 0.0,
    "macro_f1_k1_not_worse": deltas["macro_f1_k1_gain"] >= 0.0,
    "calibration_macro_accuracy_within_1pp": deltas["calibration_macro_accuracy_gain"] >= -0.01,
    "threshold_id_acceptance_94_to_96": 0.94 <= candidate["threshold_id_acceptance"] <= 0.96,
    "test_ood_forbidden": candidate_hacm["config"].get("forbidden_test_ood") is True,
}
payload = {
    "protocol": "OE_EPOCH_SCREEN_PROTOCOL.md",
    "evidence_level": "consumed Fold1 development screen; not held-out evidence",
    "baseline_oe_epochs": 3,
    "candidate_oe_epochs": oe_epochs,
    "baseline_hacm": str(baseline_hacm_path.resolve()),
    "candidate_model": str(candidate_model_path.resolve()),
    "candidate_hacm": str(candidate_hacm_path.resolve()),
    "baseline_metrics": {k: baseline[k] for k in ("macro_far", "macro_auroc_id_positive", "standard_fpr95", "macro_f1_k1")},
    "candidate_metrics": {k: candidate[k] for k in ("macro_far", "macro_auroc_id_positive", "standard_fpr95", "macro_f1_k1")},
    "baseline_calibration_macro_accuracy": baseline_cal_macro,
    "candidate_calibration_macro_accuracy": candidate_cal_macro,
    "deltas": deltas,
    "checks": checks,
    "passed": all(checks.values()),
}
summary_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
print(json.dumps(payload, indent=2, ensure_ascii=False))
print(f"summary: {summary_path}")
if not payload["passed"]:
    print("OE epoch upgrade FAILED; retain OE=3 and inspect the recorded curves.", file=sys.stderr)
    raise SystemExit(3)
print(f"OE={oe_epochs} PASSED the Fold1 screen; validate this one setting on Fold2 next.")
' "${OE_SCREEN_OE3_HACM_REFERENCE}" "${MODEL_METRICS}" "${HACM_METRICS}" "${SUMMARY}" "${OE_EPOCHS}"

echo "Training log: ${TRAIN_LOG}"
echo "Candidate model metrics: ${MODEL_METRICS}"
echo "Candidate HACM metrics: ${HACM_METRICS}"
echo "Screen summary: ${SUMMARY}"
