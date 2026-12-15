#!/usr/bin/env bash
set -euo pipefail
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
HERE="${PROJECT_DIR}/paper/tools/alignment_v1"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
case "${1:-run}" in
  run)
    bash "${PROJECT_DIR}/scripts/run_env.sh" -m unittest discover -s "${HERE}" -p 'test_alignment.py' -v
    exec bash "${PROJECT_DIR}/scripts/run_env.sh" "${HERE}/align.py"
    ;;
  verify) exec bash "${PROJECT_DIR}/scripts/run_env.sh" "${HERE}/align.py" --verify ;;
  test) exec bash "${PROJECT_DIR}/scripts/run_env.sh" -m unittest discover -s "${HERE}" -p 'test_alignment.py' -v ;;
  *) echo '用法：bash run_paper_alignment.sh {run|verify|test}；仅CPU派生导出，不训练或正式评价。';exit 2 ;;
esac
