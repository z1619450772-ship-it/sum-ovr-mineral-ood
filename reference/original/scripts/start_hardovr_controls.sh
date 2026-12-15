#!/usr/bin/env bash
# Default: finite frozen-backbone head controls, in the background.
set -euo pipefail
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_RUN="${PROJECT_DIR}/scripts/run_env.sh"
RUNNER="${PROJECT_DIR}/scripts/run_hardovr_controls.py"
OUTPUT_DIR="${PROJECT_DIR}/results/hardovr_controls_v1"
export OMP_NUM_THREADS="${HARDOVR_THREADS:-4}"
export OPENBLAS_NUM_THREADS="${OMP_NUM_THREADS}"
export MKL_NUM_THREADS="${OMP_NUM_THREADS}"
export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

mode="${1:-}"
if [[ "${mode}" == "--help" || "${mode}" == "-h" ]]; then
  echo 'Usage: bash scripts/start_hardovr_controls.sh [--check | --foreground] [options]'
  echo 'Default: background, one frozen backbone, five heads, 25 epochs/head, head seed2026.'
  echo 'Options: --seeds 2026 3407 2027 (HEAD stability only), --batch-size 128 --workers 4'
  echo 'No backbone/full training, automatic model selection, or automatic next stage.'
  exit 0
fi
if [[ "${mode}" == "--check" ]]; then
  shift
  bash "${ENV_RUN}" -m pytest -q -p no:cacheprovider "${PROJECT_DIR}/tests/test_hardovr_confirmation.py" "${PROJECT_DIR}/tests/test_submission_eval.py"
  exec bash "${ENV_RUN}" "${RUNNER}" --preflight-only "$@"
fi
if [[ "${mode}" != "--foreground" ]]; then
  mkdir -p "${PROJECT_DIR}/logs" "${OUTPUT_DIR}"
  log_path="$(mktemp "${PROJECT_DIR}/logs/hardovr_controls_$(date -u +%Y%m%dT%H%M%SZ)_XXXXXX.log")"
  nohup bash "${BASH_SOURCE[0]}" --foreground "$@" >"${log_path}" 2>&1 < /dev/null &
  job_pid=$!
  echo "Submitted PID=${job_pid}; inspect log to confirm successful start."
  echo "LOG=${log_path}"
  echo "tail -f '${log_path}'"
  echo "Results: ${OUTPUT_DIR}/<protocol-hash>/REPORT.md"
  exit 0
fi
shift
mkdir -p "${OUTPUT_DIR}"
exec 9>"${OUTPUT_DIR}/.launcher.lock"
if ! flock -n 9; then
  echo 'A Hard-OvR control launcher is already running. No duplicate started.' >&2
  exit 3
fi
echo "START UTC=$(date -u +%FT%TZ) PID=$$ CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-all}"
trap 'status=$?; echo "END UTC=$(date -u +%FT%TZ) exit=${status}"' EXIT
bash "${ENV_RUN}" -m pytest -q -p no:cacheprovider "${PROJECT_DIR}/tests/test_hardovr_confirmation.py" "${PROJECT_DIR}/tests/test_submission_eval.py"
bash "${ENV_RUN}" "${RUNNER}" "$@"
