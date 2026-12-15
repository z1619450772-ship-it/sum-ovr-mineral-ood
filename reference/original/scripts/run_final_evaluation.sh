#!/usr/bin/env bash
set -euo pipefail
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SCRIPT="${PROJECT_DIR}/scripts/run_final_evaluation.sh"
EVAL_DIR="${PROJECT_DIR}/supplements/final_evaluation_v1"
EVAL_LOG="${PROJECT_DIR}/logs/final_evaluation_v1.log"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export CUBLAS_WORKSPACE_CONFIG=:4096:8
case "${1:-check}" in
  check|smoke|status|verify|verify-smoke)
    exec bash "${PROJECT_DIR}/scripts/run_env.sh" "${EVAL_DIR}/run_final.py" "${1:-check}" ;;
  test)
    exec bash "${PROJECT_DIR}/scripts/run_env.sh" -m unittest discover -s "${EVAL_DIR}" -p 'test_final_eval.py' -v ;;
  start|run)
    if [[ "${2:-}" != '--allow-final-test-ood' || "$#" -ne 2 ]]; then
      echo '正式评价需要显式 --allow-final-test-ood；先运行 check 可查看范围。' >&2
      exit 2
    fi
    if [[ "$1" == start ]]; then
      mkdir -p "${PROJECT_DIR}/logs"
      nohup bash "${SCRIPT}" run --allow-final-test-ood >> "${EVAL_LOG}" 2>&1 < /dev/null &
      echo "正式评价已提交 PID=$!；不重训。查看：bash ${SCRIPT} follow"
      exit 0
    fi
    bash "${SCRIPT}" test
    exec bash "${PROJECT_DIR}/scripts/run_env.sh" "${EVAL_DIR}/run_final.py" full --allow-final-test-ood ;;
  follow) exec tail -n 30 -f "${EVAL_LOG}" ;;
  *) echo '用法：run_final_evaluation.sh {check|test|smoke|start|run|status|follow|verify|verify-smoke}'; exit 2 ;;
esac
