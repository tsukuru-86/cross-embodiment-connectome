#!/bin/sh
set -eu
. "$(dirname -- "$0")/_env.sh"
mkdir -p "$PROJECT_ROOT/.cache/pytest-tmp"
exec "$PYTHON" -m pytest --basetemp "$PROJECT_ROOT/.cache/pytest-tmp" --ignore-glob='._*' "$@"
