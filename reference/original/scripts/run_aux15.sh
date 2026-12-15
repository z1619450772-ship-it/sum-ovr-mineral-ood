#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_DIR}/.."
exec bash "${PROJECT_DIR}/scripts/run_env.sh" "${PROJECT_DIR}/supplements/aux15_v1/aux15_experiment.py" "$@"
