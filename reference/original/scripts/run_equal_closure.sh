#!/usr/bin/env bash
# Cache-only evidence completion; never launches final-test evaluation.
set -euo pipefail
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SELF="${PROJECT_DIR}/scripts/run_equal_closure.sh"
RUNNER="${PROJECT_DIR}/supplements/equal_closure_v1/run_closure.py"
LOG_DIR="${PROJECT_DIR}/logs/equal_closure_dev_v1"
MODE="${1:-start}"
if [[ $# -gt 0 ]]; then shift; fi
[[ $# -eq 0 ]] || { echo "固定消融与OE对照，不接受额外扫参。"; exit 2; }
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
tests() {
  bash "${PROJECT_DIR}/scripts/run_env.sh" -m unittest discover -s "${PROJECT_DIR}/supplements/equal_closure_v1" -p 'test_*.py' -v
  bash "${PROJECT_DIR}/scripts/run_env.sh" -m unittest discover -s "${PROJECT_DIR}/supplements/equal_confirm_v1" -p 'test_*.py' -v
}
case "${MODE}" in
  start)
    mkdir -p "${LOG_DIR}"
    exec 9>"${LOG_DIR}/.start.lock"
    flock -n 9 || { echo "另一个启动器正在工作。"; exit 1; }
    exec 8>"${LOG_DIR}/.worker.lock"
    flock -n 8 || { echo "已有证据补充进程运行，请用status。"; exit 1; }
    flock -u 8
    command -v setsid >/dev/null || { echo "缺少setsid，请用run前台执行。"; exit 1; }
    STAMP="$(date -u +%Y%m%d_%H%M%S)_$$"
    LOG_FILE="${LOG_DIR}/closure_${STAMP}.log"
    setsid nohup bash "${SELF}" run >"${LOG_FILE}" 2>&1 < /dev/null 9>&- 8>&- &
    RUN_PID=$!
    printf '%s\n' "${RUN_PID}" > "${LOG_DIR}/latest.pid"
    printf '%s\n' "${LOG_FILE}" > "${LOG_DIR}/latest.logpath"
    for ATTEMPT in {1..20}; do
      [[ ! -s "${LOG_FILE}" ]] || break
      kill -0 "${RUN_PID}" 2>/dev/null || { echo "启动失败，查看 ${LOG_FILE}"; exit 1; }
      sleep 0.2
    done
    kill -0 "${RUN_PID}" 2>/dev/null || { echo "启动失败，查看 ${LOG_FILE}"; exit 1; }
    echo "后台进程存活 PID=${RUN_PID}；训练范围：12个冻结特征小头，不读取最终测试。"
    echo "实时日志：bash ${SELF} follow"
    ;;
  run|smoke|check)
    mkdir -p "${LOG_DIR}"
    exec 8>"${LOG_DIR}/.worker.lock"
    flock -n 8 || { echo "已有证据补充任务运行。"; exit 1; }
    tests
    EXTRA=()
    [[ "${MODE}" != smoke ]] || EXTRA=(--smoke)
    [[ "${MODE}" != check ]] || EXTRA=(--check-only)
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
    [[ -f "${LOG_DIR}/latest.logpath" ]] || { echo "尚无后台日志，请先start。"; exit 1; }
    read -r LOG_FILE < "${LOG_DIR}/latest.logpath"
    exec tail -n 35 -F "${LOG_FILE}"
    ;;
  *) echo "用法：bash $0 {start|run|check|smoke|status|follow}"; exit 2 ;;
esac
