#!/usr/bin/env bash
# Independent ID-only fine-tuning seed2027, not another head-only seed.
set -euo pipefail
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SELF="${PROJECT_DIR}/scripts/run_equal_backbone_confirm.sh"
RUNNER="${PROJECT_DIR}/supplements/equal_backbone_v1/run_backbone.py"
LOG_DIR="${PROJECT_DIR}/logs/equal_backbone_dev_v1"
MODE="${1:-start}"
if [[ $# -gt 0 ]]; then shift; fi
[[ $# -eq 0 ]] || { echo "固定的独立骨干验证，不接受额外调参。"; exit 2; }
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
tests() {
  bash "${PROJECT_DIR}/scripts/run_env.sh" -m unittest discover \
    -s "${PROJECT_DIR}/supplements/equal_backbone_v1" -p 'test_*.py' -v
  bash "${PROJECT_DIR}/scripts/run_env.sh" -m unittest discover \
    -s "${PROJECT_DIR}/supplements/equal_confirm_v1" -p 'test_*.py' -v
}
case "${MODE}" in
  start)
    mkdir -p "${LOG_DIR}"
    exec 9>"${LOG_DIR}/.start.lock"
    flock -n 9 || { echo "另一个启动器正在工作。"; exit 1; }
    exec 8>"${LOG_DIR}/.worker.lock"
    flock -n 8 || { echo "已有独立骨干复核在运行，请用 status。"; exit 1; }
    flock -u 8
    command -v setsid >/dev/null || { echo "缺少setsid，请使用run前台执行。"; exit 1; }
    STAMP="$(date -u +%Y%m%d_%H%M%S)_$$"
    LOG_FILE="${LOG_DIR}/confirm_${STAMP}.log"
    setsid nohup bash "${SELF}" run >"${LOG_FILE}" 2>&1 < /dev/null 9>&- 8>&- &
    RUN_PID=$!
    printf '%s\n' "${RUN_PID}" > "${LOG_DIR}/latest.pid"
    printf '%s\n' "${LOG_FILE}" > "${LOG_DIR}/latest.logpath"
    for ATTEMPT in {1..20}; do
      if [[ -s "${LOG_FILE}" ]]; then break; fi
      kill -0 "${RUN_PID}" 2>/dev/null || { echo "启动失败，查看 ${LOG_FILE}"; exit 1; }
      sleep 0.2
    done
    kill -0 "${RUN_PID}" 2>/dev/null || { echo "启动失败，查看 ${LOG_FILE}"; exit 1; }
    echo "后台进程存活 PID=${RUN_PID}。实际测试、预检与进度以日志为准。"
    echo "已有seed2027骨干提特征；三折×两头×25轮，不训练主干，不读取最终测试。"
    echo "实时日志：bash ${SELF} follow"
    ;;
  run|check|smoke)
    mkdir -p "${LOG_DIR}"
    exec 8>"${LOG_DIR}/.worker.lock"
    flock -n 8 || { echo "已有独立骨干复核运行。"; exit 1; }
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
      tail -n 15 "${LOG_FILE}"
    fi
    ;;
  follow)
    [[ -f "${LOG_DIR}/latest.logpath" ]] || { echo "尚无后台日志，请先start。"; exit 1; }
    read -r LOG_FILE < "${LOG_DIR}/latest.logpath"
    exec tail -n 40 -F "${LOG_FILE}"
    ;;
  *) echo "用法：bash $0 {start|run|check|smoke|status|follow}"; exit 2 ;;
esac
