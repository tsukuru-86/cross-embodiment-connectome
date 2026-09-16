#!/bin/sh
set -eu
. "$(dirname -- "$0")/_env.sh"
exec "$PYTHON" -m cec.goal_experiment "$@"
