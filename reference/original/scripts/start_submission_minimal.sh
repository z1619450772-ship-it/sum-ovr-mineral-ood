#!/usr/bin/env bash
# Default: start one background job and print its log/PID. No model training.
set -euo pipefail
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_RUN="${PROJECT_DIR}/scripts/run_env.sh"
RUNNER="${PROJECT_DIR}/scripts/run_submission_minimal.py"
OUTPUT_DIR="${PROJECT_DIR}/results/submission_minimal_v1"
export OMP_NUM_THREADS="${SUPPLEMENT_THREADS:-4}"
export OPENBLAS_NUM_THREADS="${OMP_NUM_THREADS}"
export MKL_NUM_THREADS="${OMP_NUM_THREADS}"
export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

mode="${1:-}"
if [[ "${mode}" == "--help" || "${mode}" == "-h" ]]; then
  echo 'Usage: bash scripts/start_submission_minimal.sh [--check | --foreground] [runner options]'
  echo 'Default launches in background. CUDA_VISIBLE_DEVICES=0 selects the GPU.'
  echo 'Options: --batch-size 128 --workers 4 --bootstrap 2000 (all passed to Python).'
  echo 'No training; old results and consumption locks remain untouched.'
  exit 0
fi
if [[ "${mode}" == "--check" ]]; then
  shift
  bash "${ENV_RUN}" -m pytest -q -p no:cacheprovider "${PROJECT_DIR}/tests/test_submission_eval.py"
  exec bash "${ENV_RUN}" "${RUNNER}" --preflight-only "$@"
fi
if [[ "${mode}" != "--foreground" ]]; then
  mkdir -p "${PROJECT_DIR}/logs" "${OUTPUT_DIR}"
  log_path="$(mktemp "${PROJECT_DIR}/logs/submission_minimal_$(date -u +%Y%m%dT%H%M%SZ)_XXXXXX.log")"
  nohup bash "${BASH_SOURCE[0]}" --foreground "$@" >"${log_path}" 2>&1 < /dev/null &
  job_pid=$!
  echo "Submitted PID=${job_pid} (check log for successful preflight/start)"
  echo "LOG=${log_path}"
  echo "tail -f '${log_path}'"
  echo "Results: ${OUTPUT_DIR}/<protocol-hash>/REPORT.md"
  exit 0
fi
shift
mkdir -p "${OUTPUT_DIR}"
exec 9>"${OUTPUT_DIR}/.launcher.lock"
if ! flock -n 9; then
  echo 'A supplement launcher is already active; no duplicate evaluation started.' >&2
  exit 3
fi
echo "START UTC=$(date -u +%FT%TZ) PID=$$ CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-all}"
trap 'status=$?; echo "END UTC=$(date -u +%FT%TZ) exit=${status}"' EXIT
bash "${ENV_RUN}" -m pytest -q -p no:cacheprovider "${PROJECT_DIR}/tests/test_submission_eval.py"
bash "${ENV_RUN}" "${RUNNER}" "$@"
