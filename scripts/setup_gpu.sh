#!/usr/bin/env bash
# Optional GPU stages (Linux x86_64 + NVIDIA GPU). Run after scripts/setup.sh. Safe to re-run.
#
#   bash scripts/setup_gpu.sh                 # packages + weights for SAM2, VACE (Wan2.1-VACE-1.3B), DA3-BASE
#   bash scripts/setup_gpu.sh --no-vace       # skip the 19 GB VACE weights
#   .venv/bin/python scripts/gpu_selfcheck.py # then check that everything runs on the GPU
#
# Environment:
#   TORCH_INDEX=https://download.pytorch.org/whl/cu126   other CUDA build of torch (default: PyPI = CUDA 13,
#                                                        needs NVIDIA driver >= 580)
#   HF_ENDPOINT=https://<mirror>                         Hugging Face mirror for the DA3 / VACE weights
#   PYPI_MIRROR=https://<mirror>/.../simple              PyPI mirror
#   GITHUB=https://github.com                            where the three projects are cloned from
set -euo pipefail
cd "$(dirname "$0")/.."
say() { printf '\n\033[1;34m==> %s\033[0m\n' "$*"; }
warn() { printf '\033[1;33m%s\033[0m\n' "$*"; }
die() { printf '\n\033[1;31m%s\033[0m\n' "$*"; exit 1; }
VACE=1
for a in "$@"; do case "$a" in --no-vace) VACE=0 ;; -h|--help) sed -n '2,15p' "$0"; exit 0 ;; esac; done
[ -n "${PYTHONPATH:-}${PYTHONHOME:-}" ] && { echo "Ignoring PYTHONPATH/PYTHONHOME (ROS / conda)"; unset PYTHONPATH PYTHONHOME; }
[ -n "${PYPI_MIRROR:-}" ] && export PIP_INDEX_URL="$PYPI_MIRROR"
[ -n "${SSL_CERT_FILE:-}" ] && export PIP_CERT="$SSL_CERT_FILE"
GITHUB="${GITHUB:-https://github.com}"
PY=.venv/bin/python
PIP="$PY -m pip install -q"

# Fixed commits (all Apache-2.0)
SAM2_COMMIT=2b90b9f5ceec907a1c18123530e92e794ad901a4   # facebookresearch/sam2
DA3_COMMIT=3d835ec1a5802d64a8b8b15f817a1ab54809bfe4    # ByteDance-Seed/Depth-Anything-3
WAN_COMMIT=9737cba9c1c3c4d04b33fcad41c111989865d315    # Wan-Video/Wan2.1

say "Checks"
[ -x "$PY" ] || die "Run bash scripts/setup.sh first."
"$PY" -c 'import sys; sys.exit(0 if (3, 10) <= sys.version_info[:2] <= (3, 12) else 1)' \
  || die "The GPU stages need Python 3.10-3.12 (Depth Anything 3). Recreate the venv:
    rm -rf .venv && PYTHON=python3.12 bash scripts/setup.sh && bash scripts/setup_gpu.sh"
echo "ok  $($PY --version)"
if command -v nvidia-smi >/dev/null; then
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | sed 's/^/ok  GPU: /'
else
  warn "nvidia-smi not found: the packages will install, but the GPU stages need an NVIDIA driver."
fi

say "Python packages (requirements-gpu.txt, pinned by constraints-gpu.txt)"
if [ -n "${TORCH_INDEX:-}" ]; then
  echo "torch from $TORCH_INDEX"
  $PIP torch torchvision --index-url "$TORCH_INDEX"
  grep -vE '^(torch|torchvision|nvidia-|cuda-|triton)' constraints-gpu.txt > .venv/constraints-gpu.txt
  $PIP -r requirements-gpu.txt -c .venv/constraints-gpu.txt --extra-index-url "$TORCH_INDEX"
else
  $PIP -r requirements-gpu.txt -c constraints-gpu.txt
fi
echo "ok  packages"

say "SAM2, Depth Anything 3, Wan2.1 (from GitHub, fixed commits, without their unused dependencies)"
SAM2_BUILD_CUDA=0 $PIP --no-deps --no-build-isolation "git+$GITHUB/facebookresearch/sam2@$SAM2_COMMIT"
$PIP --no-deps "git+$GITHUB/ByteDance-Seed/Depth-Anything-3@$DA3_COMMIT"
$PIP --no-deps "git+$GITHUB/Wan-Video/Wan2.1@$WAN_COMMIT"
echo "ok  sam2, depth_anything_3, wan"

say "Weights (models/)"
"$PY" -m h2r.gpu.download sam2 da3 $([ "$VACE" = 1 ] && echo vace) || warn "Some weights are missing (see above). The GUI uses the CPU method for those stages until they are in models/."

say "Licence audit"
"$PY" scripts/license_audit.py --short || true

say "Done"
echo "Check the GPU stages:  .venv/bin/python scripts/gpu_selfcheck.py   (optional: --video my_clip.mp4)"
echo "In the GUI the GPU stages are used automatically (고급 설정 → 손 마스크 / 손 지우기 / 카메라 움직임)."
