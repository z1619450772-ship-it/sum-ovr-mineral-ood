#!/usr/bin/env bash
set -euo pipefail
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SELF="${PROJECT_DIR}/scripts/run_readout_controls.sh"
RUNNER="${PROJECT_DIR}/supplements/readout_controls_v1/run.py"
LOG_DIR="${PROJECT_DIR}/logs/readout_controls_dev_v1"
MODE="${1:-check}"
if [[ $# -gt 0 ]]; then shift; fi
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
case "${MODE}" in
  start)
    mkdir -p "${LOG_DIR}"
    exec 9>"${LOG_DIR}/.start.lock"
    flock -n 9 || { echo '已有启动器。'; exit 1; }
    exec 8>"${LOG_DIR}/.worker.lock"
    flock -n 8 || { echo '已有读出实验在运行。'; exit 1; }
    flock -u 8
    STAMP="$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S)_$$"
    LOG_FILE="${LOG_DIR}/readout_${STAMP}.log"
    setsid nohup bash "${SELF}" run "$@" >"${LOG_FILE}" 2>&1 </dev/null 9>&- 8>&- &
    printf '%s\n' "${LOG_FILE}" >"${LOG_DIR}/latest.logpath"
    printf '已发起读出开发实验 PID=%s。查看确认及进度：bash %s follow\n' "$!" "${SELF}"
    ;;
  check|smoke|run)
    mkdir -p "${LOG_DIR}"
    exec 8>"${LOG_DIR}/.worker.lock"
    flock -n 8 || { echo '已有读出实验在运行。'; exit 1; }
    exec bash "${PROJECT_DIR}/scripts/run_env.sh" "${RUNNER}" "${MODE}" "$@"
    ;;
  status)
    exec bash "${PROJECT_DIR}/scripts/run_env.sh" "${RUNNER}" status
    ;;
  follow)
    [[ -f "${LOG_DIR}/latest.logpath" ]] || { echo '还没有后台运行日志。'; exit 1; }
    read -r LOG_FILE < "${LOG_DIR}/latest.logpath"
    exec tail -n 50 -F "${LOG_FILE}"
    ;;
  *) echo "用法：bash $0 {check|smoke|run|start|status|follow} [--try-no-ln] [--device cuda|cpu]"; exit 2 ;;
esac
