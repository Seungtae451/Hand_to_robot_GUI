#!/usr/bin/env bash
# One-time setup (Linux x86_64). Safe to re-run.
#
#   git clone https://github.com/Seungtae451/Hand_to_robot_GUI.git && cd Hand_to_robot_GUI
#   bash scripts/setup.sh
#
# Python 3.12 is preferred (the optional GPU stages need 3.10-3.12).
# Environment:  PYTHON=/usr/bin/python3.12   PYPI_MIRROR=https://<mirror>/.../simple   SSL_CERT_FILE=/path/ca.pem
# Creates .venv, installs requirements.txt (+ mediapipe without its unused dependencies), downloads the MediaPipe
# hand model (Apache-2.0) to models/, converts the robot URDF for MuJoCo, and runs the environment check.
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT="$(pwd)"
say() { printf '\n\033[1;34m==> %s\033[0m\n' "$*"; }
warn() { printf '\033[1;33m%s\033[0m\n' "$*"; }
die() { printf '\n\033[1;31m%s\033[0m\n' "$*"; exit 1; }
case "${1:-}" in -h|--help) sed -n '2,10p' "$0"; exit 0 ;; esac
[ -n "${PYTHONPATH:-}${PYTHONHOME:-}" ] && { echo "Ignoring PYTHONPATH/PYTHONHOME (ROS / conda)"; unset PYTHONPATH PYTHONHOME; }
[ -n "${PYPI_MIRROR:-}" ] && { export PIP_INDEX_URL="$PYPI_MIRROR"; echo "Using PyPI mirror: $PYPI_MIRROR"; }
[ -n "${SSL_CERT_FILE:-}" ] && export PIP_CERT="$SSL_CERT_FILE"

say "Python"
PY="${PYTHON:-}"
if [ -z "$PY" ]; then
  for c in python3.12 python3.11 python3.10 python3.13 python3; do
    if command -v "$c" >/dev/null && "$c" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)'; then PY="$c"; break; fi
  done
fi
[ -n "$PY" ] || die "Python 3.10+ is required:  sudo apt-get install -y python3 python3-venv"
"$PY" -c 'import venv, ensurepip' 2>/dev/null || die "python venv is missing:  sudo apt-get install -y python3-venv"
echo "ok  $($PY --version)"

say "Virtual environment (.venv)"
[ -x .venv/bin/python ] || "$PY" -m venv .venv
.venv/bin/python -m pip install -q --upgrade pip
.venv/bin/python -m pip install -q -r requirements.txt
LGPL_AV="$(ls wheels/av-*.whl 2>/dev/null | head -1 || true)"
if [ -n "$LGPL_AV" ]; then
  echo "Installing LGPL-only PyAV wheel: $LGPL_AV"
  .venv/bin/python -m pip install -q --force-reinstall --no-deps "$LGPL_AV"
fi
.venv/bin/python -m pip install -q --no-deps mediapipe==1.3.0
echo "ok  packages"

say "MediaPipe hand model (Apache-2.0)"
mkdir -p models
if [ ! -s models/hand_landmarker.task ]; then
  curl -fL --retry 3 -o models/hand_landmarker.task.part \
    https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task \
    || die "Could not download the hand model. Copy hand_landmarker.task into models/ by hand and re-run."
  mv models/hand_landmarker.task.part models/hand_landmarker.task
fi
echo "ok  models/hand_landmarker.task"

say "Robot model for MuJoCo (robots/rby1_dg5f -> cache/robots)"
MUJOCO_GL="${MUJOCO_GL:-egl}" .venv/bin/python -c "
from h2r.pipeline.robot import load_spec, convert
print('ok ', convert(load_spec('rby1_dg5f')))"

say "Environment check"
MUJOCO_GL="${MUJOCO_GL:-egl}" .venv/bin/python - <<'PY' || true
import os, sys
sys.path.insert(0, os.getcwd())
os.environ.setdefault("MUJOCO_GL", "egl")
try:
    import mujoco
    m = mujoco.MjModel.from_xml_string("<mujoco><worldbody><geom size='.1'/></worldbody></mujoco>")
    r = mujoco.Renderer(m, 32, 32); r.update_scene(mujoco.MjData(m)); r.render(); r.close()
    print("ok  offscreen rendering (MUJOCO_GL=%s)" % os.environ["MUJOCO_GL"])
except Exception as e:
    print("!!  offscreen rendering failed:", e)
    print("    sudo apt-get install -y libegl1 libgles2      (NVIDIA driver: EGL comes with it)")
from h2r.pipeline.hands import _import_mediapipe
_import_mediapipe(); print("ok  mediapipe")
import av
gpl = [c for c in ("libx264", "libx265") if c in av.codecs_available]
enc = [c for c in ("libsvtav1", "libaom-av1", "libvpx-vp9") if c in av.codecs_available]
print("ok  PyAV", av.__version__, "encoders:", ", ".join(enc) or "NONE")
if gpl:
    print("!!  this PyAV build contains GPL codecs (%s). They are never called, but see THIRD_PARTY.md." % ", ".join(gpl))
PY

say "Done"
echo "Start the GUI:  bash scripts/run_gui.sh     (http://127.0.0.1:7890/)"
