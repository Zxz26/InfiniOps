#!/usr/bin/env bash
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
INSTALL="${INFINI_INSTALL:-/data/infinitensor-iluvatar/install}"
BUILD_DIR="${HERE}/.build"
mkdir -p "${BUILD_DIR}"

PY_INC="$(python3 -c 'import sysconfig; print(sysconfig.get_path("include"))')"
PYB_INC="$(python3 -c 'import pybind11; print(pybind11.get_include())')"
EXT_SFX="$(python3 -c 'import sysconfig; print(sysconfig.get_config_var("EXT_SUFFIX"))')"
ABI="$(python3 -c 'import torch; print(int(torch._C._GLIBCXX_USE_CXX11_ABI))')"

g++ -O3 -shared -fPIC -std=c++17 "-D_GLIBCXX_USE_CXX11_ABI=${ABI}" \
  -I"${PY_INC}" -I"${PYB_INC}" -I"${INSTALL}/include" -I"${CUDA_HOME:-/usr/local/corex}/include" \
  "${HERE}/harness.cpp" \
  -L"${INSTALL}/lib" -Wl,-rpath,"${INSTALL}/lib" -linfiniops \
  -o "${BUILD_DIR}/iluvatar_ops_harness${EXT_SFX}"

PYTHONPATH="${BUILD_DIR}:${PYTHONPATH:-}" python3 "${HERE}/test_iluvatar_ops.py"
