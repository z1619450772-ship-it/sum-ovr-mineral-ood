#!/usr/bin/env bash
# Stage A budget FIRST. Does not launch run_experiment_closure.sh.
set -euo pipefail
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SELF="${PROJECT_DIR}/scripts/run_stagea_budget.sh"
HERE="${PROJECT_DIR}/supplements/stagea_budget_v1"
LOG_DIR="${PROJECT_DIR}/logs/stagea_budget_dev_v1"
MODE="${1:-start}"
if [[ $# -gt 0 ]]; then shift; fi
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
tests() {
  bash "${PROJECT_DIR}/scripts/run_env.sh" -m unittest discover -s "${HERE}" -p 'test_stagea.py' -v
}
case "${MODE}" in
  start)
    mkdir -p "${LOG_DIR}"
    exec 9>"${LOG_DIR}/.start.lock"
    flock -n 9 || { echo '另一个阶段A启动器工作中。'; exit 1; }
    exec 8>"${LOG_DIR}/.worker.lock"
    flock -n 8 || { echo '阶段A预算正在运行，请用status/follow。'; exit 1; }
    flock -u 8
    command -v setsid >/dev/null || { echo '缺少setsid，可用run前台执行。'; exit 1; }
    STAMP="$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S)_$$"
    LOG_FILE="${LOG_DIR}/stagea_${STAMP}.log"
    setsid nohup bash "${SELF}" run "$@" >"${LOG_FILE}" 2>&1 < /dev/null 9>&- 8>&- &
    RUN_PID=$!
    printf '%s\n' "${RUN_PID}" > "${LOG_DIR}/latest.pid"
    printf '%s\n' "${LOG_FILE}" > "${LOG_DIR}/latest.logpath"
    for ATTEMPT in {1..20}; do
      [[ ! -s "${LOG_FILE}" ]] || break
      kill -0 "${RUN_PID}" 2>/dev/null || { echo "启动失败，查看 ${LOG_FILE}"; exit 1; }
      sleep 0.2
    done
    echo "后台PID=${RUN_PID}。配对8/16轮×两个种子，共4个新Teacher，随后48个固定对照头。"
    echo '只微调LoRA/Teacher；原DINO权重冻结。不启动76头、不读正式测试。'
    echo "日志：${LOG_FILE}"
    echo "实时：bash ${SELF} follow"
    ;;
  run|check|smoke)
    mkdir -p "${LOG_DIR}"
    exec 8>"${LOG_DIR}/.worker.lock"
    flock -n 8 || { echo '已有阶段A预算工作进程。'; exit 1; }
    for OTHER in experiment_closure_bundle_v1 weight_sensitivity_dev_v1; do
      if [[ -f "${PROJECT_DIR}/logs/${OTHER}/.worker.lock" ]]; then
        exec 7>"${PROJECT_DIR}/logs/${OTHER}/.worker.lock"
        flock -n 7 || { echo "${OTHER}正在运行，请勿同时占用同一GPU。"; exit 1; }
        flock -u 7; exec 7>&-
      fi
    done
    echo '[BEGIN] 阶段A预算验证。先单测/预检；本入口不执行76头或正式测试。'
    tests
    EXTRA=()
    [[ "${MODE}" != check ]] || EXTRA+=(--check-only)
    [[ "${MODE}" != smoke ]] || EXTRA+=(--smoke)
    exec bash "${PROJECT_DIR}/scripts/run_env.sh" "${HERE}/stagea_runner.py" "${EXTRA[@]}" "$@"
    ;;
  status)
    exec bash "${PROJECT_DIR}/scripts/run_env.sh" "${HERE}/stagea_runner.py" --status "$@"
    ;;
  verify)
    exec bash "${PROJECT_DIR}/scripts/run_env.sh" "${HERE}/stagea_runner.py" --verify "$@"
    ;;
  follow)
    [[ -f "${LOG_DIR}/latest.logpath" ]] || { echo '先运行start。'; exit 1; }
    read -r LOG_FILE < "${LOG_DIR}/latest.logpath"
    exec tail -n 60 -F "${LOG_FILE}"
    ;;
  test) tests ;;
  *) echo "用法：bash $0 {start|run|check|smoke|status|follow|verify|test} [--device cuda|cpu] [--workers 4]"; exit 2 ;;
esac
