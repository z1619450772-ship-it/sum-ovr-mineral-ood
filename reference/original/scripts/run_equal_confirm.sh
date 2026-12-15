#!/usr/bin/env bash
# Cache-only fixed-route confirmation; never full-backbone training.
set -euo pipefail
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SELF="${PROJECT_DIR}/scripts/run_equal_confirm.sh"
RUNNER="${PROJECT_DIR}/supplements/equal_confirm_v1/run_confirmation.py"
LOG_DIR="${PROJECT_DIR}/logs/equal_confirm_v1"
MODE="${1:-start}"
if [[ $# -gt 0 ]]; then shift; fi
[[ $# -eq 0 ]] || { echo "固定复核方案，不接受额外调参。"; exit 2; }
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
tests() {
  bash "${PROJECT_DIR}/scripts/run_env.sh" -m unittest discover \
    -s "${PROJECT_DIR}/supplements/equal_confirm_v1" -p 'test_*.py' -v
}
case "${MODE}" in
  start)
    mkdir -p "${LOG_DIR}"
    exec 9>"${LOG_DIR}/.start.lock"
    flock -n 9 || { echo "另一个启动器正在工作。"; exit 1; }
    exec 8>"${LOG_DIR}/.worker.lock"
    flock -n 8 || { echo "已有复核在运行，请用 status 查看。"; exit 1; }
    flock -u 8
    STAMP="$(date -u +%Y%m%d_%H%M%S)_$$"
    LOG_FILE="${LOG_DIR}/confirm_${STAMP}.log"
    command -v setsid >/dev/null || { echo "缺少 setsid，请使用 run 前台执行。"; exit 1; }
    setsid nohup bash "${SELF}" run >"${LOG_FILE}" 2>&1 < /dev/null 9>&- 8>&- &
    RUN_PID=$!
    printf '%s\n' "${RUN_PID}" > "${LOG_DIR}/latest.pid"
    printf '%s\n' "${LOG_FILE}" > "${LOG_DIR}/latest.logpath"
    for ATTEMPT in {1..20}; do
      if [[ -s "${LOG_FILE}" ]]; then break; fi
      if ! kill -0 "${RUN_PID}" 2>/dev/null; then
        echo "后台进程已退出，请检查日志：${LOG_FILE}"; exit 1
      fi
      sleep 0.2
    done
    kill -0 "${RUN_PID}" 2>/dev/null || { echo "启动失败，请查看 ${LOG_FILE}"; exit 1; }
    echo "后台复核进程存活 PID=${RUN_PID}；测试和预检结果请查看日志。"
    echo "4 组配对 × 2 个小头 × 25 epoch；不训练 DINOv2/LoRA、不读取最终测试集。"
    echo "实时查看：bash ${SELF} follow"
    ;;
  run|check|audit|smoke|smoke-cpu)
    mkdir -p "${LOG_DIR}"
    exec 8>"${LOG_DIR}/.worker.lock"
    flock -n 8 || { echo "已有复核在运行。"; exit 1; }
    tests
    EXTRA=()
    [[ "${MODE}" != check ]] || EXTRA=(--check-only)
    [[ "${MODE}" != audit ]] || EXTRA=(--audit-only --device cpu)
    [[ "${MODE}" != smoke ]] || EXTRA=(--smoke)
    [[ "${MODE}" != smoke-cpu ]] || EXTRA=(--smoke --device cpu)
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
    [[ -f "${LOG_DIR}/latest.logpath" ]] || { echo "尚无后台日志，请先 start。"; exit 1; }
    read -r LOG_FILE < "${LOG_DIR}/latest.logpath"
    exec tail -n 40 -F "${LOG_FILE}"
    ;;
  *) echo "用法：bash $0 {start|run|check|audit|smoke|smoke-cpu|status|follow}"; exit 2 ;;
esac
