#!/bin/sh
set -eu
. "$(dirname -- "$0")/_env.sh"
if [ "$(uname -s)" = "Darwin" ]; then
  MJ_PYTHON="$PROJECT_ROOT/.venv/bin/mjpython"
  if [ ! -x "$MJ_PYTHON" ]; then
    echo "MuJoCo's mjpython launcher is missing. Run ./scripts/setup.sh first." >&2
    exit 1
  fi
  exec "$MJ_PYTHON" -m cec.cli live "$@"
fi
exec "$PYTHON" -m cec.cli live "$@"
