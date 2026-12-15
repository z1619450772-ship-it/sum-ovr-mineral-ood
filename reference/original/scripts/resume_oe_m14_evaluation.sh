#!/usr/bin/env bash
# Recovery only. Reuses the eight trained heads and both fitted SVMs.
set -euo pipefail
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RUNNER="${PROJECT_DIR}/supplements/oe_m14_recovery_v1/recover.py"
LOG_DIR="${PROJECT_DIR}/logs/oe_m14_recovery_v1"
MODE="${1:-start}"
if [[ $# -gt 0 ]]; then shift; fi
export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export MKL_NUM_THREADS=4

run_tests() {
  bash "${PROJECT_DIR}/scripts/run_env.sh" -m unittest discover \
    -s "${PROJECT_DIR}/supplements/oe_m14_v2" -p 'test_*.py' -v
  bash "${PROJECT_DIR}/scripts/run_env.sh" -m unittest discover \
    -s "${PROJECT_DIR}/supplements/oe_m14_recovery_v1" -p 'test_*.py' -v
}

case "${MODE}" in
  start)
    mkdir -p "${LOG_DIR}"
    exec 9>"${LOG_DIR}/.start.lock"
    flock -n 9 || { echo "另一个恢复启动器正在工作。"; exit 1; }
    if [[ -f "${LOG_DIR}/latest.pid" ]]; then
      read -r PREVIOUS_PID < "${LOG_DIR}/latest.pid"
      if [[ "${PREVIOUS_PID}" =~ ^[0-9]+$ ]] && kill -0 "${PREVIOUS_PID}" 2>/dev/null; then
        echo "恢复进程仍在运行 PID=${PREVIOUS_PID}；使用 status 查看。"
        exit 1
      fi
    fi
    STAMP="$(date -u +%Y%m%d_%H%M%S)_$$"
    LOG_FILE="${LOG_DIR}/resume_${STAMP}.log"
    nohup bash "${BASH_SOURCE[0]}" run "$@" >"${LOG_FILE}" 2>&1 < /dev/null 9>&- &
    RUN_PID=$!
    printf '%s\n' "${RUN_PID}" > "${LOG_DIR}/latest.pid"
    printf '%s\n' "${LOG_FILE}" > "${LOG_DIR}/latest.logpath"
    echo "已启动恢复评估 PID=${RUN_PID}；不训练、不重新拟合OCSVM。"
    echo "日志：${LOG_FILE}"
    echo "实时进度：bash ${PROJECT_DIR}/scripts/resume_oe_m14_evaluation.sh follow"
    ;;
  run|threshold)
    run_tests
    if [[ "${MODE}" == threshold ]]; then
      exec bash "${PROJECT_DIR}/scripts/run_env.sh" "${RUNNER}" --threshold-only "$@"
    else
      exec bash "${PROJECT_DIR}/scripts/run_env.sh" "${RUNNER}" --allow-final-test-ood "$@"
    fi
    ;;
  check)
    run_tests
    exec bash "${PROJECT_DIR}/scripts/run_env.sh" "${RUNNER}" --check-only "$@"
    ;;
  follow)
    [[ -f "${LOG_DIR}/latest.logpath" ]] || { echo "尚无恢复运行日志。"; exit 1; }
    read -r LOG_FILE < "${LOG_DIR}/latest.logpath"
    exec tail -n 60 -F "${LOG_FILE}"
    ;;
  status)
    if [[ -f "${LOG_DIR}/latest.pid" ]]; then
      read -r RUN_PID < "${LOG_DIR}/latest.pid"
      if [[ "${RUN_PID}" =~ ^[0-9]+$ ]]; then
        ps -p "${RUN_PID}" -o pid,etime,pcpu,pmem,args || true
      fi
    fi
    bash "${PROJECT_DIR}/scripts/run_env.sh" "${RUNNER}" --status
    if [[ -f "${LOG_DIR}/latest.logpath" ]]; then
      read -r LOG_FILE < "${LOG_DIR}/latest.logpath"
      tail -n 15 "${LOG_FILE}"
    fi
    ;;
  *)
    echo "用法：bash $0 {start|run|check|threshold|status|follow}"
    echo "使用此恢复入口；不要再次启动旧的完整训练脚本。"
    exit 2
    ;;
esac
