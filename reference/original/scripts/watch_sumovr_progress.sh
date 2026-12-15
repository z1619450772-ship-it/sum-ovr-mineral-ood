#!/usr/bin/env bash
# Read-only monitor: never starts/stops training or changes experiment files.
set -euo pipefail
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
mode="${1:-}"
if [[ "$mode" == '--help' || "$mode" == '-h' ]]; then
  echo 'Usage: bash watch_sumovr_progress.sh [--once | /absolute/path/to/log]'
  echo 'Default: latest Sum-OvR launcher log; Ctrl+C stops viewing only.'
  exit 0
fi
log_path=''
if [[ -n "$mode" && "$mode" != '--once' ]]; then
  log_path="$mode"
else
  shopt -s nullglob
  for candidate in "$PROJECT_DIR"/logs/sumovr_paper_completion_*.log "$PROJECT_DIR"/logs/sumovr_confirmation_*.log; do
    if [[ -z "$log_path" || "$candidate" -nt "$log_path" ]]; then log_path="$candidate"; fi
  done
fi
echo "检查时间：$(date -Is)"
echo '当前 Sum-OvR 工作进程（PID / 已运行时间 / 命令）：'
ps -eo pid,etime,args | awk '/[r]un_sumovr_confirmation\.py|[r]un_sumovr_paper_completion\.py/ && !/awk/ {print; found=1} END {if (!found) print "未发现对应 Python 进程；是否成功结束请以日志及 COMPLETE 标记为准。"}'
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=index,utilization.gpu,memory.used,memory.total --format=csv || true
fi
echo '固定确认目录完成标记：'
for seed in 2026 3407 2027; do
  seed_dir="$PROJECT_DIR/results/sumovr_confirmation_v1/cf0a90d8312a2f76/seed${seed}"
  if [[ -f "$seed_dir/COMPLETE.json" ]]; then
    echo "seed${seed}: 有 COMPLETE 标记（监视器不重新校验内容）"
  elif [[ -d "$seed_dir" ]]; then
    echo "seed${seed}: 已有目录，尚无 COMPLETE 标记"
  else
    echo "seed${seed}: 尚无结果目录"
  fi
done
if [[ -z "$log_path" || ! -f "$log_path" ]]; then
  echo '未找到日志；若你使用了自行重定向的路径，请将其作为脚本参数传入。' >&2
  exit 1
fi
echo "日志：$log_path"
if [[ "$mode" == '--once' ]]; then
  tail -n 35 "$log_path"
else
  echo '以下持续显示日志；Ctrl+C 只退出查看，不会停止训练。进程/GPU摘要仅在启动时显示。'
  exec tail -n 35 -F "$log_path"
fi
