#!/usr/bin/env bash
# One background entry for independent DEVELOPMENT supplements. No final evaluation.
set -euo pipefail
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SELF="${PROJECT_DIR}/scripts/run_experiment_closure.sh"
HERE="${PROJECT_DIR}/supplements/experiment_closure_v1"
LOG_DIR="${PROJECT_DIR}/logs/experiment_closure_bundle_v1"
MODE="${1:-start}"
if [[ $# -gt 0 ]]; then shift; fi
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
tests() {
  bash "${PROJECT_DIR}/scripts/run_env.sh" -m unittest discover -s "${HERE}" -p 'test_closure.py' -v
  bash "${PROJECT_DIR}/scripts/run_weight_sensitivity.sh" test
}
case "${MODE}" in
  start)
    mkdir -p "${LOG_DIR}"
    exec 9>"${LOG_DIR}/.start.lock"
    flock -n 9 || { echo '另一个批量启动器正在工作。'; exit 1; }
    exec 8>"${LOG_DIR}/.worker.lock"
    flock -n 8 || { echo '已有本批实验在运行，请用status/follow。'; exit 1; }
    flock -u 8
    command -v setsid >/dev/null || { echo '缺少setsid，可用run前台执行。'; exit 1; }
    STAMP="$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S)_$$"
    LOG_FILE="${LOG_DIR}/closure_${STAMP}.log"
    setsid nohup bash "${SELF}" run "$@" >"${LOG_FILE}" 2>&1 < /dev/null 9>&- 8>&- &
    RUN_PID=$!
    printf '%s\n' "${RUN_PID}" > "${LOG_DIR}/latest.pid"
    printf '%s\n' "${LOG_FILE}" > "${LOG_DIR}/latest.logpath"
    for ATTEMPT in {1..20}; do
      [[ ! -s "${LOG_FILE}" ]] || break
      kill -0 "${RUN_PID}" 2>/dev/null || { echo "启动失败，查看 ${LOG_FILE}"; exit 1; }
      sleep 0.2
    done
    echo "后台PID=${RUN_PID}。先单测，再顺序运行34个补充头＋42个权重头及4个统计拟合。"
    echo '仅阶段B开发实验；不重训DINO、不读正式Threshold/Test/v24。可断开终端。'
    echo "日志：${LOG_FILE}"
    echo "实时：bash ${SELF} follow"
    echo "状态：bash ${SELF} status"
    ;;
  run|check|smoke|replay)
    mkdir -p "${LOG_DIR}"
    exec 8>"${LOG_DIR}/.worker.lock"
    flock -n 8 || { echo '已有本批实验工作进程。'; exit 1; }
    if [[ -f "${PROJECT_DIR}/logs/weight_sensitivity_dev_v1/.worker.lock" ]]; then
      exec 7>"${PROJECT_DIR}/logs/weight_sensitivity_dev_v1/.worker.lock"
      flock -n 7 || { echo '旧权重入口正在独立运行；请待其完成后再启动本批，避免重复占用。'; exit 1; }
      flock -u 7
      exec 7>&-
    fi
    echo '[BEGIN] 开发补实验：单测/身份核验/断点续跑；不执行正式评价。'
    tests
    EXTRA=full
    [[ "${MODE}" == run ]] || EXTRA="${MODE}"
    exec bash "${PROJECT_DIR}/scripts/run_env.sh" "${HERE}/bundle.py" "${EXTRA}" "$@"
    ;;
  status|verify)
    exec bash "${PROJECT_DIR}/scripts/run_env.sh" "${HERE}/bundle.py" "${MODE}" "$@"
    ;;
  follow)
    [[ -f "${LOG_DIR}/latest.logpath" ]] || { echo '先执行start。'; exit 1; }
    read -r LOG_FILE < "${LOG_DIR}/latest.logpath"
    exec tail -n 60 -F "${LOG_FILE}"
    ;;
  test)
    tests
    ;;
  *) echo "用法：bash $0 {start|run|check|smoke|replay|status|follow|verify|test} [--device cuda|cpu]"; exit 2 ;;
esac
