#!/usr/bin/env bash
# Small frozen-head development only: no final-test or full-training command.
set -euo pipefail
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SELF="${PROJECT_DIR}/scripts/run_sumovr_boundary_dev.sh"
RUNNER="${PROJECT_DIR}/supplements/sumovr_boundary_v1/run.py"
LOG_DIR="${PROJECT_DIR}/logs/sumovr_boundary_dev_v1"
MODE="${1:-start}"
if [[ $# -gt 0 ]]; then shift; fi
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4

tests() {
  bash "${PROJECT_DIR}/scripts/run_env.sh" -m unittest discover \
    -s "${PROJECT_DIR}/supplements/sumovr_boundary_v1" -p 'test_*.py' -v
}

case "${MODE}" in
  start)
    mkdir -p "${LOG_DIR}"
    exec 9>"${LOG_DIR}/.start.lock"
    flock -n 9 || { echo "另一个启动器正在工作。"; exit 1; }
    if [[ -f "${LOG_DIR}/latest.pid" ]]; then
      read -r OLD_PID < "${LOG_DIR}/latest.pid"
      if [[ "${OLD_PID}" =~ ^[0-9]+$ ]] && kill -0 "${OLD_PID}" 2>/dev/null; then
        echo "记录的进程仍存活 PID=${OLD_PID}；请先用 status 检查。"; exit 1
      fi
    fi
    STAMP="$(date -u +%Y%m%d_%H%M%S)_$$"
    LOG_FILE="${LOG_DIR}/screen_${STAMP}.log"
    nohup bash "${SELF}" run "$@" >"${LOG_FILE}" 2>&1 < /dev/null 9>&- &
    RUN_PID=$!
    printf '%s\n' "${RUN_PID}" > "${LOG_DIR}/latest.pid"
    printf '%s\n' "${LOG_FILE}" > "${LOG_DIR}/latest.logpath"
    echo "已提交开发验证 PID=${RUN_PID}，需在日志中确认 PREFLIGHT/训练进度。"
    echo "不训练骨干、不读取最终测试集。日志：${LOG_FILE}"
    echo "实时查看：bash ${SELF} follow"
    ;;
  run)
    tests
    exec bash "${PROJECT_DIR}/scripts/run_env.sh" "${RUNNER}" "$@"
    ;;
  check)
    tests
    exec bash "${PROJECT_DIR}/scripts/run_env.sh" "${RUNNER}" --check-only "$@"
    ;;
  smoke)
    tests
    exec bash "${PROJECT_DIR}/scripts/run_env.sh" "${RUNNER}" --smoke "$@"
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
    [[ -f "${LOG_DIR}/latest.logpath" ]] || { echo "尚无后台验证日志。"; exit 1; }
    read -r LOG_FILE < "${LOG_DIR}/latest.logpath"
    exec tail -n 40 -F "${LOG_FILE}"
    ;;
  *) echo "用法：bash $0 {start|run|check|smoke|status|follow} [--seed 3407|2027]"; exit 2 ;;
esac
