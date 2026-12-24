#!/usr/bin/env bash
# Dependency & package installer for flash_kda (Mars HTHPCC port), offline-aware.
#
# What it does:
#   1. Verifies the Mars torch / hcTriton runtime is importable from the
#      base SDK environment (these come with the SDK, not from PyPI).
#   2. Creates an isolated venv (borrows base site-packages via
#      --system-site-packages + .pth) so the package never pollutes the
#      shared environment.
#   3. Installs the local flash_kda wheel offline (--no-index --no-deps)
#      from a wheelhouse directory.
#
# Usage:
#   bash mars/scripts/install_deps.sh [wheelhouse_dir] [venv_dir]
#   Defaults: wheelhouse=$HOME/flash-kda-wheels, venv=$HOME/venv-kda-ours,
#             base env python=$HOME/fa-venv/bin/python (override via env
#             BASE_PY / WHEELHOUSE / VENV_DIR).
set -euo pipefail

REPO="$(cd "$(dirname "$0")/../.." && pwd)"
BASE_PY="${BASE_PY:-$HOME/fa-venv/bin/python}"
WHEELHOUSE="${1:-${WHEELHOUSE:-$HOME/flash-kda-wheels}}"
VENV_DIR="${2:-${VENV_DIR:-$HOME/venv-kda-ours}}"
SPY="$VENV_DIR/lib/python3.12/site-packages"

echo "[1/3] checking Mars runtime (torch / triton) in base env: $BASE_PY"
"$BASE_PY" -c 'import torch, triton; print("  torch", torch.__version__, "| triton", triton.__version__)'

WHL="$(ls "$WHEELHOUSE"/flash_kda-*-py3-none-any.whl 2>/dev/null | sort | tail -1 || true)"
if [ -z "$WHL" ]; then
  echo "ERROR: no flash_kda wheel found in $WHEELHOUSE (build first: python3 setup.py bdist_wheel -d dist)" >&2
  exit 1
fi

echo "[2/3] creating isolated venv: $VENV_DIR"
if [ ! -x "$VENV_DIR/bin/python" ]; then
  "$BASE_PY" -m venv --system-site-packages "$VENV_DIR"
fi
BASE_SPY="$("$BASE_PY" -c 'import site; print(site.getsitepackages()[0])')"
echo "$BASE_SPY" > "$SPY/_base_env.pth"

echo "[3/3] installing wheel offline: $WHL"
"$VENV_DIR/bin/pip" install --no-index --no-deps --force-reinstall "$WHL"

echo
echo "Done. Run tests with:"
echo "  export HPCC_PATH=/opt/hpcc"
echo "  CUDA_VISIBLE_DEVICES=<gpu> bash $REPO/mars/tests/run_functional_tests.sh"
