#!/usr/bin/env bash
# Start the Hand to Robot GUI on http://127.0.0.1:7890/ (extra args pass through, e.g. --port 7891 --no-browser).
set -euo pipefail
cd "$(dirname "$0")/.."
[ -x .venv/bin/python ] || { echo "Run setup first:  bash scripts/setup.sh"; exit 1; }
unset PYTHONPATH PYTHONHOME   # ROS / conda would leak foreign packages
export MUJOCO_GL="${MUJOCO_GL:-egl}"
exec .venv/bin/python -m h2r.app "$@"
