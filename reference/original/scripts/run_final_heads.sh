#!/usr/bin/env bash
set -euo pipefail
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
FINAL_DIR="${PROJECT_DIR}/supplements/final_heads_v1"
FINAL_LOG="${PROJECT_DIR}/logs/final_heads_train_20261119.log"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export CUBLAS_WORKSPACE_CONFIG=:4096:8
case "${1:-check}" in
  test) exec bash "${PROJECT_DIR}/scripts/run_env.sh" -m unittest discover -s "${FINAL_DIR}" -p 'test_final_heads.py' -v ;;
  check|smoke|status|verify) exec bash "${PROJECT_DIR}/scripts/run_env.sh" "${FINAL_DIR}/final_heads.py" "${1:-check}" ;;
  run)
    bash "${PROJECT_DIR}/scripts/run_env.sh" -m unittest discover -s "${FINAL_DIR}" -p 'test_final_heads.py' -v
    exec bash "${PROJECT_DIR}/scripts/run_env.sh" "${FINAL_DIR}/final_heads.py" full
    ;;
  start)
    mkdir -p "${PROJECT_DIR}/logs"
    nohup bash "${BASH_SOURCE[0]}" run >> "${FINAL_LOG}" 2>&1 < /dev/null &
    echo "全10类辅助的阶段B头训练已提交 PID=$!（12个新50轮头；不重训DINO，不正式评分）。"
    echo "进度：bash ${BASH_SOURCE[0]} status；实时日志：bash ${BASH_SOURCE[0]} follow"
    ;;
  follow) exec tail -n 30 -f "${FINAL_LOG}" ;;
  *) echo '用法：run_final_heads.sh {test|check|smoke|run|start|status|follow|verify}';exit 2 ;;
esac
