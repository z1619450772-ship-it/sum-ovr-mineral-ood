#!/usr/bin/env bash
# Finite default: export seed2026 + ONE full independent training seed3407.
set -euo pipefail
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_RUN="${PROJECT_DIR}/scripts/run_env.sh"
RUNNER="${PROJECT_DIR}/scripts/run_sumovr_confirmation.py"
OUTPUT_DIR="${PROJECT_DIR}/results/sumovr_confirmation_v1"
export OMP_NUM_THREADS="${SUMOVR_THREADS:-4}"
export OPENBLAS_NUM_THREADS="${OMP_NUM_THREADS}"
export MKL_NUM_THREADS="${OMP_NUM_THREADS}"
export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
mode="${1:-}"
if [[ "${mode}" == "--help" || "${mode}" == "-h" ]]; then
  echo 'Usage: bash scripts/start_sumovr_confirmation.sh [--check | --foreground] [options]'
  echo 'Default: background; export existing seed2026, fully train ID-LoRA seed3407 (8 epochs), four heads (25 epochs).'
  echo '--export-only: package/evaluate existing Sum-OvR, no training.'
  echo '--seeds 3407 2027: two independent full seeds; already completed seeds reused.'
  echo '--batch-size 128 --workers 4: extraction batch/workers only; teacher batch64 fixed.'
  exit 0
fi
if [[ "${mode}" == "--check" ]]; then
  shift
  bash "${ENV_RUN}" -m pytest -q -p no:cacheprovider "${PROJECT_DIR}/tests/test_sumovr_confirmation.py" "${PROJECT_DIR}/tests/test_hardovr_confirmation.py"
  exec bash "${ENV_RUN}" "${RUNNER}" --preflight-only "$@"
fi
if [[ "${mode}" != "--foreground" ]]; then
  mkdir -p "${PROJECT_DIR}/logs" "${OUTPUT_DIR}"
  log_path="$(mktemp "${PROJECT_DIR}/logs/sumovr_confirmation_$(date -u +%Y%m%dT%H%M%SZ)_XXXXXX.log")"
  nohup bash "${BASH_SOURCE[0]}" --foreground "$@" >"${log_path}" 2>&1 < /dev/null &
  job_pid=$!
  echo "Submitted PID=${job_pid}; check log for successful preflight/start."
  echo "LOG=${log_path}"
  echo "tail -f '${log_path}'"
  echo "Results: ${OUTPUT_DIR}/<protocol-hash>/seed3407/REPORT.md"
  exit 0
fi
shift
mkdir -p "${OUTPUT_DIR}"
exec 9>"${OUTPUT_DIR}/.launcher.lock"
if ! flock -n 9; then
  echo 'Another Sum-OvR confirmation launcher is active; no duplicate started.' >&2
  exit 3
fi
echo "START UTC=$(date -u +%FT%TZ) PID=$$ CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-all}"
trap 'status=$?; echo "END UTC=$(date -u +%FT%TZ) exit=${status}"' EXIT
bash "${ENV_RUN}" -m pytest -q -p no:cacheprovider "${PROJECT_DIR}/tests/test_sumovr_confirmation.py" "${PROJECT_DIR}/tests/test_hardovr_confirmation.py"
bash "${ENV_RUN}" "${RUNNER}" "$@"
