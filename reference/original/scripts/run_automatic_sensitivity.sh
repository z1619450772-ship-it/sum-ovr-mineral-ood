#!/usr/bin/env bash
set -euo pipefail
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SENSITIVITY_DIR="${PROJECT_DIR}/supplements/automatic_sensitivity_v1"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
case "${1:-run}" in
  run)
    bash "${PROJECT_DIR}/scripts/run_env.sh" -m unittest discover -s "${SENSITIVITY_DIR}" -p 'test_sensitivity.py' -v
    exec bash "${PROJECT_DIR}/scripts/run_env.sh" "${SENSITIVITY_DIR}/sensitivity.py"
    ;;
  verify) exec bash "${PROJECT_DIR}/scripts/run_env.sh" "${SENSITIVITY_DIR}/sensitivity.py" --verify ;;
  test) exec bash "${PROJECT_DIR}/scripts/run_env.sh" -m unittest discover -s "${SENSITIVITY_DIR}" -p 'test_sensitivity.py' -v ;;
  *) echo '用法：run_automatic_sensitivity.sh {run|verify|test}';exit 2 ;;
esac
