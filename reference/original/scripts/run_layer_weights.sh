#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
runner=supplements/layer_weight_v1/run_layer_dev.py
logs=logs/layer_weight_dev_v1
mkdir -p "$logs"
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
mode="${1:-check}"
if (( $# > 1 )); then echo 'Only one mode is supported.'; exit 2; fi
case "$mode" in
  status|follow)
    if [[ ! -e "$logs/latest.log" ]]; then echo '暂无后台日志。'; exit 1; fi
    if [[ "$mode" = follow ]]; then exec tail -n 25 -F "$logs/latest.log"; fi
    if flock -n "$logs/worker.lock" true; then echo 'IDLE'; else echo 'RUNNING'; fi
    tail -n 12 "$logs/latest.log"
    exit ;;
  start|check|run|smoke) ;;
  *) echo "Usage: bash $0 {check|smoke|start|follow|status|run}"; exit 2 ;;
esac
exec 9>>"$logs/worker.lock"
flock -n 9 || { echo '已有任务运行，请勿重复启动。'; exit 1; }
if [[ "$mode" != start ]]; then
    exec bash scripts/run_env.sh "$runner" "$mode"
fi
log="weights_$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S)_$$.log"
ln -sfn "$log" "$logs/latest.log"
# FD 9 stays with the background shell, not the calling terminal.
nohup setsid bash -c '
 set -euo pipefail
 trap '\''echo "[EXIT] code=$?"'\'' EXIT
 bash scripts/run_env.sh supplements/layer_weight_v1/run_layer_dev.py run
' > "$logs/$log" 2>&1 < /dev/null &
echo "已提交 PID=$!，日志 $logs/$log。检查启动结果：bash scripts/run_layer_weights.sh status"
