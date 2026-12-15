#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV_DIR="${PROJECT_DIR}/../env"
NVIDIA_DIR="${VENV_DIR}/lib/python3.12/site-packages/nvidia"

export PYTHONPATH="${PROJECT_DIR}/src${PYTHONPATH:+:${PYTHONPATH}}"
export LD_LIBRARY_PATH="${NVIDIA_DIR}/cusparselt/lib:${NVIDIA_DIR}/cublas/lib:${NVIDIA_DIR}/cudnn/lib:${NVIDIA_DIR}/cuda_runtime/lib:${NVIDIA_DIR}/cuda_nvrtc/lib:${NVIDIA_DIR}/cusparse/lib:${NVIDIA_DIR}/cusolver/lib:${NVIDIA_DIR}/curand/lib:${NVIDIA_DIR}/nccl/lib:${NVIDIA_DIR}/nvjitlink/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"

if [[ "${1:-}" == "-m" ]]; then
  exec "${VENV_DIR}/bin/python" "$@"
fi
exec "${VENV_DIR}/bin/python" "$@"

