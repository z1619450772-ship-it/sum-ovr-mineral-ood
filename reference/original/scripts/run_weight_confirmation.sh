#!/usr/bin/env bash
# User-launched eight-head DEVELOPMENT batch; historical Teachers remain frozen.
set -euo pipefail
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SELF="${PROJECT_DIR}/scripts/run_weight_confirmation.sh"
HERE="${PROJECT_DIR}/supplements/weight_confirmation_v1"
LOG_DIR="${PROJECT_DIR}/logs/weight_confirmation_dev_v1"
MODE="${1:-start}"
if [[ $# -gt 0 ]]; then shift; fi
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
tests() {
  bash "${PROJECT_DIR}/scripts/run_env.sh" -m unittest discover -s "${HERE}" -p 'test_confirmation.py' -v
}
case "${MODE}" in
  start)
    mkdir -p "${LOG_DIR}"
    exec 9>"${LOG_DIR}/.start.lock"
    flock -n 9 || { echo '另一个启动器工作中。'; exit 1; }
    exec 8>"${LOG_DIR}/.worker.lock"
    flock -n 8 || { echo '本批正在运行，请用status/follow。'; exit 1; }
    flock -u 8
    command -v setsid >/dev/null || { echo '缺少setsid，可用run前台执行。'; exit 1; }
    STAMP="$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S)_$$"
    LOG_FILE="${LOG_DIR}/confirmation_${STAMP}.log"
    setsid nohup bash "${SELF}" run "$@" >"${LOG_FILE}" 2>&1 < /dev/null 9>&- 8>&- &
    RUN_PID=$!
    printf '%s\n' "${RUN_PID}" > "${LOG_DIR}/latest.pid"
    printf '%s\n' "${LOG_FILE}" > "${LOG_DIR}/latest.logpath"
    for ATTEMPT in {1..20}; do
      [[ ! -s "${LOG_FILE}" ]] || break
      kill -0 "${RUN_PID}" 2>/dev/null || { echo "启动失败，查看${LOG_FILE}"; exit 1; }
      sleep 0.2
    done
    echo "后台PID=${RUN_PID}；8个新50轮头＋4个历史中心回放；不重训阶段A、不正式测试。"
    echo "日志：${LOG_FILE}"
    echo "实时：bash ${SELF} follow"
    ;;
  run|check|smoke|replay)
    mkdir -p "${LOG_DIR}"
    exec 8>"${LOG_DIR}/.worker.lock"
    flock -n 8 || { echo '本批已有工作进程。'; exit 1; }
    for OTHER in experiment_closure_bundle_v1 weight_sensitivity_dev_v1 stagea_budget_dev_v1; do
      if [[ -f "${PROJECT_DIR}/logs/${OTHER}/.worker.lock" ]]; then
        exec 7>"${PROJECT_DIR}/logs/${OTHER}/.worker.lock"
        flock -n 7 || { echo "${OTHER}正在运行，请勿同时启动本批。"; exit 1; }
        flock -u 7; exec 7>&-
      fi
    done
    echo '[BEGIN] 固定候选权重扩展开发复核；先单测/预检，不自动晋级。'
    tests
    EXTRA=()
    [[ "${MODE}" != check ]] || EXTRA+=(--check-only)
    [[ "${MODE}" != smoke ]] || EXTRA+=(--smoke)
    [[ "${MODE}" != replay ]] || EXTRA+=(--replay-only)
    exec bash "${PROJECT_DIR}/scripts/run_env.sh" "${HERE}/confirmation_runner.py" "${EXTRA[@]}" "$@"
    ;;
  status|verify)
    exec bash "${PROJECT_DIR}/scripts/run_env.sh" "${HERE}/confirmation_runner.py" "--${MODE}" "$@"
    ;;
  follow)
    [[ -f "${LOG_DIR}/latest.logpath" ]] || { echo '尚未start。'; exit 1; }
    read -r LOG_FILE < "${LOG_DIR}/latest.logpath"
    exec tail -n 60 -F "${LOG_FILE}"
    ;;
  test) tests ;;
  *) echo "用法：bash $0 {start|run|check|smoke|replay|status|follow|verify|test} [--device cuda|cpu]"; exit 2 ;;
esac
