#!/usr/bin/env bash
# Fixed development-only ORA pilot. No GPU or additional downloads needed.
set -euo pipefail
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SELF="${PROJECT_DIR}/scripts/run_ora_dev.sh"
RUNNER="${PROJECT_DIR}/supplements/ora_v1/run_ora.py"
LOG_DIR="${PROJECT_DIR}/logs/ora_dev_v1"
MODE="${1:-start}"
if [[ $# -gt 0 ]]; then shift; fi
if [[ $# -ne 0 ]]; then echo "固定实验配置，不接受额外参数。"; exit 2; fi
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4

tests() {
  bash "${PROJECT_DIR}/scripts/run_env.sh" -m unittest discover \
    -s "${PROJECT_DIR}/supplements/ora_v1" -p 'test_*.py' -v
}

case "${MODE}" in
  start)
    mkdir -p "${LOG_DIR}"
    exec 9>"${LOG_DIR}/.start.lock"
    flock -n 9 || { echo "另一个启动器正在工作。"; exit 1; }
    if [[ -f "${LOG_DIR}/latest.pid" ]]; then
      read -r PREVIOUS_PID < "${LOG_DIR}/latest.pid"
      if [[ "${PREVIOUS_PID}" =~ ^[0-9]+$ ]] && kill -0 "${PREVIOUS_PID}" 2>/dev/null; then
        echo "记录的 PID=${PREVIOUS_PID} 仍存活，请先 status 核实。"; exit 1
      fi
    fi
    STAMP="$(date -u +%Y%m%d_%H%M%S)_$$"
    LOG_FILE="${LOG_DIR}/screen_${STAMP}.log"
    nohup bash "${SELF}" run >"${LOG_FILE}" 2>&1 < /dev/null 9>&- &
    RUN_PID=$!
    printf '%s\n' "${RUN_PID}" > "${LOG_DIR}/latest.pid"
    printf '%s\n' "${LOG_FILE}" > "${LOG_DIR}/latest.logpath"
    echo "已提交 ORA 开发验证 PID=${RUN_PID}，成功与否请查看日志。"
    echo "CPU-only；0 epoch；不读取最终测试集。"
    echo "日志：${LOG_FILE}"
    echo "实时查看：bash ${SELF} follow"
    ;;
  run|check|smoke)
    mkdir -p "${LOG_DIR}"
    exec 8>"${LOG_DIR}/.worker.lock"
    flock -n 8 || { echo "已有 ORA 检查或验证进程，拒绝重复启动。"; exit 1; }
    tests
    EXTRA=()
    [[ "${MODE}" != check ]] || EXTRA=(--check-only)
    [[ "${MODE}" != smoke ]] || EXTRA=(--smoke)
    exec bash "${PROJECT_DIR}/scripts/run_env.sh" "${RUNNER}" "${EXTRA[@]}"
    ;;
  status)
    if [[ -f "${LOG_DIR}/latest.pid" ]]; then
      read -r RUN_PID < "${LOG_DIR}/latest.pid"
      if [[ "${RUN_PID}" =~ ^[0-9]+$ ]]; then ps -p "${RUN_PID}" -o pid,etime,pcpu,pmem,args || true; fi
    fi
    bash "${PROJECT_DIR}/scripts/run_env.sh" "${RUNNER}" --status
    if [[ -f "${LOG_DIR}/latest.logpath" ]]; then
      read -r LOG_FILE < "${LOG_DIR}/latest.logpath"
      tail -n 12 "${LOG_FILE}"
    fi
    ;;
  follow)
    [[ -f "${LOG_DIR}/latest.logpath" ]] || { echo "尚无后台日志，请先 start。"; exit 1; }
    read -r LOG_FILE < "${LOG_DIR}/latest.logpath"
    exec tail -n 40 -F "${LOG_FILE}"
    ;;
  *) echo "用法：bash $0 {start|run|check|smoke|status|follow}"; exit 2 ;;
esac
