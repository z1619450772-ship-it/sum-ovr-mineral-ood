#!/usr/bin/env bash
# PATT-FC: CPU-only post-hoc development screening; zero training epochs.
set -euo pipefail
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SELF="${PROJECT_DIR}/scripts/run_patt_fc_dev.sh"
RUNNER="${PROJECT_DIR}/supplements/patt_fc_v1/run_patt.py"
LOG_DIR="${PROJECT_DIR}/logs/patt_fc_dev_v1"
MODE="${1:-start}"
if [[ $# -gt 0 ]]; then shift; fi
if [[ $# -ne 0 ]]; then echo "此验证固定配置，不接受额外参数。"; exit 2; fi
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4

tests() {
  bash "${PROJECT_DIR}/scripts/run_env.sh" -m unittest discover \
    -s "${PROJECT_DIR}/supplements/patt_fc_v1" -p 'test_*.py' -v
}

case "${MODE}" in
  start)
    mkdir -p "${LOG_DIR}"
    exec 9>"${LOG_DIR}/.start.lock"
    flock -n 9 || { echo "另一个启动器正在工作。"; exit 1; }
    if [[ -f "${LOG_DIR}/latest.pid" ]]; then
      read -r PREVIOUS_PID < "${LOG_DIR}/latest.pid"
      if [[ "${PREVIOUS_PID}" =~ ^[0-9]+$ ]] && kill -0 "${PREVIOUS_PID}" 2>/dev/null; then
        echo "记录的进程仍存活 PID=${PREVIOUS_PID}，请先用 status 查看。"; exit 1
      fi
    fi
    STAMP="$(date -u +%Y%m%d_%H%M%S)_$$"
    LOG_FILE="${LOG_DIR}/screen_${STAMP}.log"
    nohup bash "${SELF}" run >"${LOG_FILE}" 2>&1 < /dev/null 9>&- &
    RUN_PID=$!
    printf '%s\n' "${RUN_PID}" > "${LOG_DIR}/latest.pid"
    printf '%s\n' "${LOG_FILE}" > "${LOG_DIR}/latest.logpath"
    echo "已提交 PATT-FC 开发验证 PID=${RUN_PID}；是否成功启动请看日志。"
    echo "仅 CPU 特征统计和评估，不训练骨干，不读取最终测试集。"
    echo "日志：${LOG_FILE}"
    echo "实时查看：bash ${SELF} follow"
    ;;
  run|check|smoke)
    mkdir -p "${LOG_DIR}"
    exec 8>"${LOG_DIR}/.worker.lock"
    flock -n 8 || { echo "已有 PATT-FC 检查或验证进程运行，拒绝重复启动。"; exit 1; }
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
    [[ -f "${LOG_DIR}/latest.logpath" ]] || { echo "尚无后台验证日志，请先 start。"; exit 1; }
    read -r LOG_FILE < "${LOG_DIR}/latest.logpath"
    exec tail -n 40 -F "${LOG_FILE}"
    ;;
  *) echo "用法：bash $0 {start|run|check|smoke|status|follow}"; exit 2 ;;
esac
