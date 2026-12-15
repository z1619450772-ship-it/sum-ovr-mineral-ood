#!/usr/bin/env bash
# P3 fixed prediction explanation/export; start detaches the worker from the terminal.
set -euo pipefail
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SELF="${PROJECT_DIR}/scripts/run_p3_explain.sh"
RUNNER="${PROJECT_DIR}/supplements/submission_explain_v1/run_explain.py"
LOG_DIR="${PROJECT_DIR}/logs/submission_explain_dev_v1"
MODE="${1:-start}"
if [[ $# -gt 0 ]]; then shift; fi
[[ $# -eq 0 ]] || { echo "固定P3开发解释与论文导出，不接受额外扫参。"; exit 2; }
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
tests() {
  bash "${PROJECT_DIR}/scripts/run_env.sh" -m unittest discover -s "${PROJECT_DIR}/supplements/submission_explain_v1" -p 'test_explain.py' -v
}
case "${MODE}" in
  start)
    mkdir -p "${LOG_DIR}"
    exec 9>"${LOG_DIR}/.start.lock"
    flock -n 9 || { echo "另一个启动器正在工作。"; exit 1; }
    exec 8>"${LOG_DIR}/.worker.lock"
    flock -n 8 || { echo "已有P3进程运行，请用status。"; exit 1; }
    flock -u 8
    command -v setsid >/dev/null || { echo "缺少setsid，可用run前台执行。"; exit 1; }
    STAMP="$(date -u +%Y%m%d_%H%M%S)_$$"
    LOG_FILE="${LOG_DIR}/p3_${STAMP}.log"
    setsid nohup bash "${SELF}" run >"${LOG_FILE}" 2>&1 < /dev/null 9>&- 8>&- &
    RUN_PID=$!
    printf '%s\n' "${RUN_PID}" > "${LOG_DIR}/latest.pid"
    printf '%s\n' "${LOG_FILE}" > "${LOG_DIR}/latest.logpath"
    for ATTEMPT in {1..20}; do
      [[ ! -s "${LOG_FILE}" ]] || break
      kill -0 "${RUN_PID}" 2>/dev/null || { echo "启动进程退出，查看 ${LOG_FILE}"; exit 1; }
      sleep 0.2
    done
    echo "后台启动器 PID=${RUN_PID}；将先自检，再从现有预测生成统计区间、解释案例与论文图表，无新训练。"
    echo "日志：${LOG_FILE}"
    echo "实时进度：bash ${SELF} follow"
    echo "状态：bash ${SELF} status"
    ;;
  run|smoke|check)
    mkdir -p "${LOG_DIR}"
    exec 8>"${LOG_DIR}/.worker.lock"
    flock -n 8 || { echo "已有P3任务运行。"; exit 1; }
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
      tail -n 15 "${LOG_FILE}"
    fi
    ;;
  follow)
    [[ -f "${LOG_DIR}/latest.logpath" ]] || { echo "尚无后台日志，请先start。"; exit 1; }
    read -r LOG_FILE < "${LOG_DIR}/latest.logpath"
    exec tail -n 40 -F "${LOG_FILE}"
    ;;
  verify)
    exec bash "${PROJECT_DIR}/scripts/run_env.sh" "${RUNNER}" --verify
    ;;
  test)
    tests
    ;;
  *) echo "用法：bash $0 {start|run|check|smoke|status|follow|verify|test}"; exit 2 ;;
esac
