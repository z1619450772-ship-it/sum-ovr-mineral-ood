#!/usr/bin/env bash
# Fixed 2 folds x 3 continuation arms, 5 epochs each; no full-model training.
set -euo pipefail
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SELF="${PROJECT_DIR}/scripts/run_aoe_feature_dev.sh"
RUNNER="${PROJECT_DIR}/supplements/aoe_feature_v1/run_aoe.py"
LOG_DIR="${PROJECT_DIR}/logs/aoe_feature_dev_v1"
MODE="${1:-start}"
if [[ $# -gt 0 ]]; then shift; fi
[[ $# -eq 0 ]] || { echo "本轮固定设置，不接受额外参数。"; exit 2; }
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4

tests() {
  bash "${PROJECT_DIR}/scripts/run_env.sh" -m unittest discover \
    -s "${PROJECT_DIR}/supplements/aoe_feature_v1" -p 'test_*.py' -v
}

case "${MODE}" in
  start)
    mkdir -p "${LOG_DIR}"
    exec 9>"${LOG_DIR}/.start.lock"
    flock -n 9 || { echo "另一个启动器正在工作。"; exit 1; }
    if [[ -f "${LOG_DIR}/latest.pid" ]]; then
      read -r PREVIOUS_PID < "${LOG_DIR}/latest.pid"
      if [[ "${PREVIOUS_PID}" =~ ^[0-9]+$ ]] && kill -0 "${PREVIOUS_PID}" 2>/dev/null; then
        echo "记录的进程仍存活 PID=${PREVIOUS_PID}；请先用 status 核对。"; exit 1
      fi
    fi
    STAMP="$(date -u +%Y%m%d_%H%M%S)_$$"
    LOG_FILE="${LOG_DIR}/pilot_${STAMP}.log"
    nohup bash "${SELF}" run >"${LOG_FILE}" 2>&1 < /dev/null 9>&- &
    RUN_PID=$!
    printf '%s\n' "${RUN_PID}" > "${LOG_DIR}/latest.pid"
    printf '%s\n' "${LOG_FILE}" > "${LOG_DIR}/latest.logpath"
    echo "已提交 Feature-AOE 小头验证 PID=${RUN_PID}；请查看日志确认启动。"
    echo "仅现有检测头续训5轮，不训练骨干，不读取最终测试集。"
    echo "日志：${LOG_FILE}"
    echo "实时查看：bash ${SELF} follow"
    ;;
  run|check|smoke|smoke-gpu)
    mkdir -p "${LOG_DIR}"
    exec 8>"${LOG_DIR}/.worker.lock"
    flock -n 8 || { echo "已有 Feature-AOE 检查/训练在运行。"; exit 1; }
    tests
    EXTRA=()
    [[ "${MODE}" != check ]] || EXTRA=(--check-only)
    [[ "${MODE}" != smoke ]] || EXTRA=(--smoke --device cpu)
    [[ "${MODE}" != smoke-gpu ]] || EXTRA=(--smoke --device cuda)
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
  *) echo "用法：bash $0 {start|run|check|smoke|smoke-gpu|status|follow}"; exit 2 ;;
esac
