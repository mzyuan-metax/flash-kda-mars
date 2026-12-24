#!/usr/bin/env bash
# One-click functional test entry for flash_kda (Mars HTHPCC port).
#
# Conditions (file-header requirements):
#   - Offline real-card machine; Mars torch + hcTriton available (default:
#     ~/venv-kda-ours venv, override with PYTHON=<python>).
#   - GPU: uses CUDA_VISIBLE_DEVICES (default 1). Check `ht-smi` first; on a
#     shared machine queue via:
#       flock -w 7200 /home/test/.gpu-test.lock bash mars/tests/run_functional_tests.sh
#   - HPCC_PATH / LD_LIBRARY_PATH / HTCC_TOOLCHAIN_PROGRAM_TIMEOUT are
#     exported automatically here (mars torch gates on HPCC_PATH).
#   - Vendor oracle track is optional: KDA_VENDOR_SO=<flash_kda_C .so>;
#     defaults to the vendor venv site-packages .so when present.
set -euo pipefail

REPO="$(cd "$(dirname "$0")/../.." && pwd)"
export HPCC_PATH="${HPCC_PATH:-/opt/hpcc}"
export PATH="$HPCC_PATH/bin:$PATH"
export LD_LIBRARY_PATH="$HPCC_PATH/ompi/lib:$HPCC_PATH/lib:$HPCC_PATH/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export HTCC_TOOLCHAIN_PROGRAM_TIMEOUT="${HTCC_TOOLCHAIN_PROGRAM_TIMEOUT:-1200}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"
export PYTHONDONTWRITEBYTECODE=1

PY="${PYTHON:-python3}"
if [ -x "$HOME/venv-kda-ours/bin/python" ]; then
  PY="$HOME/venv-kda-ours/bin/python"
fi

VSO="${KDA_VENDOR_SO:-$HOME/venv-kda-vendor/lib/python3.12/site-packages/flash_kda_C.cpython-312-x86_64-linux-gnu.so}"
if [ -f "$VSO" ]; then
  export KDA_VENDOR_SO="$VSO"
  echo "vendor oracle: $KDA_VENDOR_SO"
else
  echo "vendor oracle: disabled (no .so at $VSO)"
fi

echo "== [1/2] API contract tests (validation + API surface + GPU smoke) =="
"$PY" "$REPO/mars/tests/test_api_contract.py"

echo
echo "== [2/2] fwd numerical tests (torch_ref + vendor oracle) =="
cd "$REPO"
"$PY" mars/tests/test_fwd_mars.py

echo
echo "ALL FUNCTIONAL TESTS PASSED"
