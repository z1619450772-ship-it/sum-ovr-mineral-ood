#!/usr/bin/env bash
# Default is zero-training diagnostics. Full seed2027 confirmation requires explicit flag.
set -euo pipefail
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_RUN="${PROJECT_DIR}/scripts/run_env.sh"
RUNNER="${PROJECT_DIR}/scripts/run_sumovr_paper_completion.py"
OUTPUT_DIR="${PROJECT_DIR}/results/sumovr_paper_completion_v1"
export OMP_NUM_THREADS="${SUMOVR_THREADS:-4}"
export OPENBLAS_NUM_THREADS="${OMP_NUM_THREADS}"
export MKL_NUM_THREADS="${OMP_NUM_THREADS}"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
mode="${1:-}"
if [[ "${mode}" == '--help' || "${mode}" == '-h' ]]; then
  echo 'Usage: bash scripts/start_sumovr_paper_completion.sh [--check | --foreground] [--robust-only | --with-confirmation]'
  echo 'Default background: zero-training seed3407 robustness/cases; completed output reused.'
  echo '--robust-only: explicit alias for the default, no training.'
  echo '--with-confirmation: explicitly finish seed2027 full training before diagnostics.'
  echo '--check: tests, preflight and confirmation-reuse guard; no training/inference.'
  echo 'Runner options: --batch-size 128 --workers 4 (robustness only; confirmation config unchanged).'
  exit 0
fi
if [[ "${mode}" == '--check' ]]; then
  shift
  bash "${ENV_RUN}" -m pytest -q -p no:cacheprovider "${PROJECT_DIR}/tests/test_sumovr_paper_completion.py"
  exec bash "${ENV_RUN}" "${RUNNER}" --preflight-only --guard-confirmation-reuse "$@"
fi
if [[ "${mode}" != '--foreground' ]]; then
  mkdir -p "${PROJECT_DIR}/logs" "${OUTPUT_DIR}"
  log_path="$(mktemp "${PROJECT_DIR}/logs/sumovr_paper_completion_$(date -u +%Y%m%dT%H%M%SZ)_XXXXXX.log")"
  nohup bash "${BASH_SOURCE[0]}" --foreground "$@" >"${log_path}" 2>&1 < /dev/null &
  job_pid=$!
  echo "Submitted PID=${job_pid}; inspect log for successful start."
  echo "LOG=${log_path}"
  echo "tail -f '${log_path}'"
  echo "Supplement: ${OUTPUT_DIR}/<protocol-hash>/REPORT.md and CASEBOOK.html"
  exit 0
fi
shift
run_confirmation=0
if [[ "${1:-}" == '--robust-only' ]]; then shift; fi
if [[ "${1:-}" == '--with-confirmation' ]]; then run_confirmation=1; shift; fi
mkdir -p "${OUTPUT_DIR}"
exec 9>"${OUTPUT_DIR}/.launcher.lock"
if ! flock -n 9; then echo 'Paper completion already running; no duplicate started.' >&2; exit 3; fi
echo "START UTC=$(date -u +%FT%TZ) PID=$$"
trap 'status=$?; echo "END UTC=$(date -u +%FT%TZ) exit=${status}"' EXIT
bash "${ENV_RUN}" -m pytest -q -p no:cacheprovider "${PROJECT_DIR}/tests/test_sumovr_paper_completion.py"
if [[ "${run_confirmation}" == 1 ]]; then
  bash "${ENV_RUN}" "${RUNNER}" --preflight-only --guard-confirmation-reuse "$@"
  echo 'STAGE 1/2: fixed full confirmation seed2027; completed seeds reused.'
  bash "${PROJECT_DIR}/scripts/start_sumovr_confirmation.sh" --foreground --seeds 3407 2027
else
  echo 'STAGE 1/2 skipped: default diagnostic-only; no training.'
fi
echo 'STAGE 2/2: seed3407 frozen thresholds; clean + five perturbations + one severe stress condition.'
bash "${ENV_RUN}" "${RUNNER}" "$@"
echo 'REQUESTED PAPER SUPPLEMENT COMPLETE. Domain-baseline fairness and manual geology review remain separate.'

