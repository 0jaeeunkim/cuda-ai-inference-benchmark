#!/usr/bin/env bash
# One process keeps the NVRTC module in the PyTorch context for both checks.
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
PROJECT3_PYTHON="${PROJECT3_PYTHON:-python}"
mkdir -p results/project3
PROJECT3_LOG_DIR="$(mktemp -d "$PWD/results/project3/terminal_m3_$(date -u +%Y%m%dT%H%M%S)_XXXXXX")"
printf 'TERMINAL_LOG_DIR=%s\n' "$PROJECT3_LOG_DIR"

"$PROJECT3_PYTHON" -u src/project3_pipeline.py "$@" --mode m3-smoke \
    2>&1 | tee "$PROJECT3_LOG_DIR/smoke.log"
