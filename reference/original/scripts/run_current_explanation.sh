#!/usr/bin/env bash
set -euo pipefail
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
EXPLANATION_DIR="${PROJECT_DIR}/supplements/current_explanation_v1"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
case "${1:-run}" in
  run)
    bash "${PROJECT_DIR}/scripts/run_env.sh" -m unittest discover -s "${EXPLANATION_DIR}" -p 'test_current.py' -v
    exec bash "${PROJECT_DIR}/scripts/run_env.sh" "${EXPLANATION_DIR}/run.py" run
    ;;
  verify) exec bash "${PROJECT_DIR}/scripts/run_env.sh" "${EXPLANATION_DIR}/run.py" verify ;;
  test) exec bash "${PROJECT_DIR}/scripts/run_env.sh" -m unittest discover -s "${EXPLANATION_DIR}" -p 'test_current.py' -v ;;
  *) echo '用法：bash run_current_explanation.sh {run|verify|test}；CPU导出，不训练、不新前向、不正式评分。';exit 2 ;;
esac
