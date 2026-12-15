#!/usr/bin/env bash
set -euo pipefail
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
AUDIT_DIR="${PROJECT_DIR}/supplements/automatic_audit_v1"
AUDIT_LOG="${PROJECT_DIR}/logs/automatic_data_audit_20261119.log"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
case "${1:-run}" in
  test) exec bash "${PROJECT_DIR}/scripts/run_env.sh" -m unittest discover -s "${AUDIT_DIR}" -p 'test_audit.py' -v ;;
  smoke) exec bash "${PROJECT_DIR}/scripts/run_env.sh" "${AUDIT_DIR}/audit.py" --mode smoke --workers 2 --allow-final-test-ood ;;
  run)
    bash "${PROJECT_DIR}/scripts/run_env.sh" -m unittest discover -s "${AUDIT_DIR}" -p 'test_audit.py' -v
    exec bash "${PROJECT_DIR}/scripts/run_env.sh" "${AUDIT_DIR}/audit.py" --workers 8 --allow-final-test-ood
    ;;
  start)
    mkdir -p "${PROJECT_DIR}/logs"
    nohup bash "${BASH_SOURCE[0]}" run >> "${AUDIT_LOG}" 2>&1 < /dev/null &
    echo "CPU自动数据核验已提交 PID=$!；不训练、不模型前向、不正式评分。"
    echo "进度：bash ${BASH_SOURCE[0]} status；实时日志：bash ${BASH_SOURCE[0]} follow"
    ;;
  status) exec bash "${PROJECT_DIR}/scripts/run_env.sh" "${AUDIT_DIR}/audit.py" --status ;;
  verify) exec bash "${PROJECT_DIR}/scripts/run_env.sh" "${AUDIT_DIR}/audit.py" --verify ;;
  follow) exec tail -n 30 -f "${AUDIT_LOG}" ;;
  *) echo '用法：run_automatic_data_audit.sh {test|smoke|run|start|status|follow|verify}';exit 2 ;;
esac
