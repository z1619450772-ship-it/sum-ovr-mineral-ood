#!/usr/bin/env bash
# Isolated fixed-budget supplement. No downloads, no full-backbone training.
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RUNNER="${PROJECT_DIR}/supplements/oe_m14_v2/run.py"
LOG_DIR="${PROJECT_DIR}/logs/oe_m14_v2"
MODE="${1:-start}"
if [[ $# -gt 0 ]]; then shift; fi

export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export OPENBLAS_NUM_THREADS=4
export MKL_NUM_THREADS=4

case "${MODE}" in
  start)
    mkdir -p "${LOG_DIR}"
    exec 9>"${LOG_DIR}/.start.lock"
    flock -n 9 || { echo "另一个启动器正在工作。"; exit 1; }
    if [[ -f "${LOG_DIR}/latest.pid" ]]; then
      read -r PREVIOUS_PID < "${LOG_DIR}/latest.pid"
      if [[ "${PREVIOUS_PID}" =~ ^[0-9]+$ ]] && kill -0 "${PREVIOUS_PID}" 2>/dev/null; then
        echo "记录的进程仍在运行 PID=${PREVIOUS_PID}；请先使用 status 查看。"
        exit 1
      fi
    fi
    STAMP="$(date -u +%Y%m%d_%H%M%S)_$$"
    LOG_FILE="${LOG_DIR}/run_${STAMP}.log"
    nohup bash "${BASH_SOURCE[0]}" run "$@" >"${LOG_FILE}" 2>&1 < /dev/null 9>&- &
    RUN_PID=$!
    printf '%s\n' "${RUN_PID}" > "${LOG_DIR}/latest.pid"
    printf '%s\n' "${LOG_FILE}" > "${LOG_DIR}/latest.logpath"
    echo "已后台启动 PID=${RUN_PID}（先执行单测和输入自检，再训练/拟合与评估）。"
    echo "日志：${LOG_FILE}"
    echo "实时进度：bash ${PROJECT_DIR}/scripts/run_oe_m14_supplement.sh follow"
    echo "状态摘要：bash ${PROJECT_DIR}/scripts/run_oe_m14_supplement.sh status"
    ;;
  run|dev)
    echo "[1/3] Synthetic unit tests (no real Test data, no network)"
    bash "${PROJECT_DIR}/scripts/run_env.sh" -m unittest discover \
      -s "${PROJECT_DIR}/supplements/oe_m14_v2" -p 'test_*.py' -v
    echo "[2/3] Provenance checks; [3/3] fixed-budget heads + revised OCSVM"
    if [[ "${MODE}" == dev ]]; then
      exec bash "${PROJECT_DIR}/scripts/run_env.sh" "${RUNNER}" --dev-only "$@"
    else
      exec bash "${PROJECT_DIR}/scripts/run_env.sh" "${RUNNER}" --allow-final-test-ood "$@"
    fi
    ;;
  check)
    bash "${PROJECT_DIR}/scripts/run_env.sh" -m unittest discover \
      -s "${PROJECT_DIR}/supplements/oe_m14_v2" -p 'test_*.py' -v
    exec bash "${PROJECT_DIR}/scripts/run_env.sh" "${RUNNER}" --preflight-only "$@"
    ;;
  follow)
    [[ -f "${LOG_DIR}/latest.logpath" ]] || { echo "尚无启动日志。"; exit 1; }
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
    bash "${PROJECT_DIR}/scripts/run_env.sh" "${PROJECT_DIR}/supplements/oe_m14_v2/status.py"
    if [[ -f "${LOG_DIR}/latest.logpath" ]]; then
      read -r LOG_FILE < "${LOG_DIR}/latest.logpath"
      tail -n 15 "${LOG_FILE}"
    fi
    ;;
  *)
    echo "用法：bash $0 {start|run|check|dev|status|follow} [--batch-size 128 --workers 2]"
    echo "start=后台一键；run=前台；check=只自检；dev=训练并锁阈值但不评估测试；status/follow=进度"
    exit 2
    ;;
esac
