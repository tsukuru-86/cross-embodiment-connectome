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
if [ -L .venv ]; then
  echo 'Refusing to modify a virtual environment symlink outside the project.' >&2
  exit 1
fi
# Remove only generated macOS sidecars, never package files or user data.
find .venv/lib -type f -name '._*' -delete
if [ -f requirements-lock.txt ]; then
  .venv/bin/python -m pip install -r requirements-lock.txt
else
  .venv/bin/python -m pip install -r requirements.txt
fi
# macOS stores resource forks as AppleDouble files on external filesystems.
# MuJoCo scans its plugin folder; AppleDouble sidecars are not shared libraries.
# Only generated sidecars under this project's own environment are removed.
find .venv/lib -type f -name '._*' -delete
.venv/bin/python -m pip freeze > requirements-lock.txt
if [ "${CEC_SKIP_DATA:-0}" != "1" ]; then
  PYTHONPATH="$PROJECT_ROOT/src" .venv/bin/python -m cec.connectome --download
  if [ ! -f assets/brain/metadata.json ]; then
    PYTHONPATH="$PROJECT_ROOT/src" .venv/bin/python -m cec.anatomy
  fi
fi
