#!/bin/sh
set -eu
PROJECT_ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
cd "$PROJECT_ROOT"
export PIP_CACHE_DIR="$PROJECT_ROOT/.cache/pip"
export TMPDIR="$PROJECT_ROOT/.cache/tmp"
export MPLCONFIGDIR="$PROJECT_ROOT/.cache/matplotlib"
export PYTHONPYCACHEPREFIX="$PROJECT_ROOT/.cache/pycache"
mkdir -p "$PIP_CACHE_DIR" "$TMPDIR" "$MPLCONFIGDIR" logs experiments data/raw data/processed
if [ ! -x .venv/bin/python ]; then
  if command -v python3.12 >/dev/null 2>&1; then PYTHON=python3.12; else PYTHON=python3; fi
  "$PYTHON" -m venv .venv
fi
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip freeze > requirements-lock.txt
if [ "${CEC_SKIP_DATA:-0}" != "1" ]; then
  PYTHONPATH="$PROJECT_ROOT/src" .venv/bin/python -m cec.connectome --download
fi
