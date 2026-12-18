#!/usr/bin/env bash
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
out=${1:-/tmp/metax_ops_test}
mkdir -p "$out"
out=$(cd "$out" && pwd)

py_inc=$(python -c "import sysconfig; print(sysconfig.get_path('include'))")
pb_inc=$(python -c "import pybind11; print(pybind11.get_include())")

g++ -std=c++17 -O2 -shared -fPIC \
  -I"$MACA_PATH/include" -I"$MACA_PATH/include/mcr" \
  -I"$pb_inc" -I"$py_inc" -I"$INFINI_ROOT/include" \
  "$here/harness.cpp" \
  -L"$INFINI_ROOT/lib" -linfiniops -linfinirt \
  -o "$out/metax_ops_harness.so"

PYTHONPATH="$out:${PYTHONPATH:-}" python "$here/test_metax_ops.py"
