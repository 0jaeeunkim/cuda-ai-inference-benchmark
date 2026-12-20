#!/usr/bin/env bash
# User-run M1 handoff only. No installation, downloads, timing or Project 2 gate.
set -euo pipefail

PROJECT3_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT3_ROOT"
PROJECT3_PYTHON="${PROJECT3_PYTHON:-python}"
mkdir -p results/project3
PROJECT3_LOG_DIR="$(mktemp -d "$PROJECT3_ROOT/results/project3/terminal_$(date -u +%Y%m%dT%H%M%S)_XXXXXX")"
printf 'TERMINAL_LOG_DIR=%s\n' "$PROJECT3_LOG_DIR"

if ! command -v "$PROJECT3_PYTHON" >/dev/null 2>&1; then
    printf 'Existing Python not found: %s\nSet PROJECT3_PYTHON to the existing Project 2 interpreter and retry.\n' \
        "$PROJECT3_PYTHON" | tee "$PROJECT3_LOG_DIR/error.txt" >&2
    exit 1
fi

# Keep logs even if a test, import or model load fails. pipefail stops on failure.
"$PROJECT3_PYTHON" -m unittest discover -s tests -p 'test_project3_*.py' -v \
    2>&1 | tee "$PROJECT3_LOG_DIR/tests.log"
"$PROJECT3_PYTHON" src/project3_pipeline.py --mode smoke --window full \
    2>&1 | tee "$PROJECT3_LOG_DIR/smoke.log"
printf 'M1 handoff completed. Logs: %s\n' "$PROJECT3_LOG_DIR"
