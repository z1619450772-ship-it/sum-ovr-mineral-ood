#!/usr/bin/env bash
# Supplemental fixed-Aux10 comparison. Original experiment files stay read-only.
set -euo pipefail
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SELF="${PROJECT_DIR}/scripts/run_strong_final.sh"
RUNNER="${PROJECT_DIR}/supplements/strong_final_v1/run_append.py"
LOG_DIR="${PROJECT_DIR}/logs/strong_final_v1"
MODE="${1:-start}"
if [[ $# -gt 0 ]]; then shift; fi
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
tests() {
    bash "${PROJECT_DIR}/scripts/run_env.sh" -m unittest discover \
        -s "${PROJECT_DIR}/supplements/strong_final_v1" -p 'test_append.py' -v
}
case "${MODE}" in
  start)
    mkdir -p "${LOG_DIR}"
    exec 9>"${LOG_DIR}/.start.lock"
    flock -n 9 || { echo "另一个启动器正在工作。"; exit 1; }
    exec 8>"${LOG_DIR}/.worker.lock"
    flock -n 8 || { echo "已有强基线补充进程运行，请用status/follow。"; exit 1; }
    flock -u 8
    command -v setsid >/dev/null || { echo "缺少setsid；可用run前台执行。"; exit 1; }
    STAMP="$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S)_$$"
    LOG_FILE="${LOG_DIR}/strong_final_${STAMP}.log"
    setsid nohup bash "${SELF}" run "$@" >"${LOG_FILE}" 2>&1 < /dev/null 9>&- 8>&- &
    RUN_PID=$!
    printf '%s\n' "${RUN_PID}" > "${LOG_DIR}/latest.pid"
    printf '%s\n' "${LOG_FILE}" > "${LOG_DIR}/latest.logpath"
    for ATTEMPT in {1..20}; do
      [[ ! -s "${LOG_FILE}" ]] || break
      kill -0 "${RUN_PID}" 2>/dev/null || { echo "启动失败，请查看 ${LOG_FILE}"; exit 1; }
      sleep 0.2
    done
    echo "后台PID=${RUN_PID}；先做测试/输入核验，再训练8个50轮小头。"
    if [[ " $* " == *" --allow-final-append "* ]]; then
      echo "已授权：全部模型、Threshold-ID阈值锁定后追加正式对比；不修改旧主表。"
    else
      echo "默认仅训练，不读取正式分数；完整追加需start --allow-final-append。"
    fi
    echo "日志：${LOG_FILE}"
    echo "实时：bash ${SELF} follow"
    echo "状态：bash ${SELF} status"
    ;;
  run|train|append|smoke|check)
    mkdir -p "${LOG_DIR}"
    exec 8>"${LOG_DIR}/.worker.lock"
    flock -n 8 || { echo "已有强基线补充进程运行。"; exit 1; }
    tests
    RUN_MODE="${MODE}"
    if [[ "${MODE}" == run ]]; then
      RUN_MODE=train
      [[ " $* " != *" --allow-final-append "* ]] || RUN_MODE=full
    fi
    exec bash "${PROJECT_DIR}/scripts/run_env.sh" "${RUNNER}" "${RUN_MODE}" "$@"
    ;;
  status)
    if [[ -f "${LOG_DIR}/latest.pid" ]]; then
      read -r RUN_PID < "${LOG_DIR}/latest.pid"
      if [[ "${RUN_PID}" =~ ^[0-9]+$ ]]; then ps -p "${RUN_PID}" -o pid,etime,pcpu,pmem,args || true; fi
    fi
    bash "${PROJECT_DIR}/scripts/run_env.sh" "${RUNNER}" status
    if [[ -f "${LOG_DIR}/latest.logpath" ]]; then
      read -r LOG_FILE < "${LOG_DIR}/latest.logpath"; tail -n 20 "${LOG_FILE}"
    fi
    ;;
  follow)
    [[ -f "${LOG_DIR}/latest.logpath" ]] || { echo "尚未后台启动，先执行start。"; exit 1; }
    read -r LOG_FILE < "${LOG_DIR}/latest.logpath"
    exec tail -n 40 -F "${LOG_FILE}"
    ;;
  verify) exec bash "${PROJECT_DIR}/scripts/run_env.sh" "${RUNNER}" verify "$@" ;;
  test) tests ;;
  *) echo "用法：bash $0 {start|run|train|append|check|smoke|status|follow|verify|test} [--allow-final-append] [--device cuda|cuda:0|cuda:1|cpu]"; exit 2 ;;
esac
