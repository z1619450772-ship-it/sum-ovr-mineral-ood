#!/usr/bin/env bash
# Fixed stage-B development experiment. start detaches; follow never controls training.
set -euo pipefail
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SELF="${PROJECT_DIR}/scripts/run_weight_sensitivity.sh"
RUNNER="${PROJECT_DIR}/supplements/weight_sensitivity_v1/weight_runner.py"
LOG_DIR="${PROJECT_DIR}/logs/weight_sensitivity_dev_v1"
MODE="${1:-start}"
if [[ $# -gt 0 ]]; then shift; fi
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
tests() {
    bash "${PROJECT_DIR}/scripts/run_env.sh" -m unittest discover \
        -s "${PROJECT_DIR}/supplements/weight_sensitivity_v1" -p 'test_weights.py' -v
}
case "${MODE}" in
  start)
    mkdir -p "${LOG_DIR}"
    exec 9>"${LOG_DIR}/.start.lock"
    flock -n 9 || { echo "另一个启动器正在工作。"; exit 1; }
    exec 8>"${LOG_DIR}/.worker.lock"
    flock -n 8 || { echo "已有权重实验运行，请用status/follow。"; exit 1; }
    flock -u 8
    command -v setsid >/dev/null || { echo "缺少setsid；可用run前台执行。"; exit 1; }
    STAMP="$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S)_$$"
    LOG_FILE="${LOG_DIR}/weights_${STAMP}.log"
    setsid nohup bash "${SELF}" run "$@" >"${LOG_FILE}" 2>&1 < /dev/null 9>&- 8>&- &
    RUN_PID=$!
    printf '%s\n' "${RUN_PID}" > "${LOG_DIR}/latest.pid"
    printf '%s\n' "${LOG_FILE}" > "${LOG_DIR}/latest.logpath"
    for ATTEMPT in {1..20}; do
      [[ ! -s "${LOG_FILE}" ]] || break
      kill -0 "${RUN_PID}" 2>/dev/null || { echo "启动失败，查看 ${LOG_FILE}"; exit 1; }
      sleep 0.2
    done
    echo "后台启动器PID=${RUN_PID}；先单测/输入核验，再回放中心点与训练42个开发小头。"
    echo "这不是正式最终训练；不会重训DINO或读取正式测试集/v24。"
    echo "日志：${LOG_FILE}"
    echo "实时：bash ${SELF} follow"
    echo "状态：bash ${SELF} status"
    ;;
  run|smoke|check|replay)
    mkdir -p "${LOG_DIR}"
    exec 8>"${LOG_DIR}/.worker.lock"
    flock -n 8 || { echo "已有权重实验工作进程运行。"; exit 1; }
    tests
    EXTRA=()
    [[ "${MODE}" != smoke ]] || EXTRA+=(--smoke)
    [[ "${MODE}" != check ]] || EXTRA+=(--check-only)
    [[ "${MODE}" != replay ]] || EXTRA+=(--replay-only)
    exec bash "${PROJECT_DIR}/scripts/run_env.sh" "${RUNNER}" "${EXTRA[@]}" "$@"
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
    [[ -f "${LOG_DIR}/latest.logpath" ]] || { echo "尚未后台启动；先运行start。"; exit 1; }
    read -r LOG_FILE < "${LOG_DIR}/latest.logpath"
    exec tail -n 50 -F "${LOG_FILE}"
    ;;
  verify)
    exec bash "${PROJECT_DIR}/scripts/run_env.sh" "${RUNNER}" --verify "$@"
    ;;
  test)
    tests
    ;;
  *) echo "用法：bash $0 {start|run|check|smoke|replay|status|follow|verify|test} [--device cuda|cpu]"; exit 2 ;;
esac
