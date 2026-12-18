#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
BUILD_DIR="${MOORE_TEST_BUILD_DIR:-/tmp/infiniops-moore-tests}"
INFINI_ROOT="${INFINI_ROOT:-${ROOT_DIR}/../../install}"
MUSA_ROOT="${MUSA_ROOT:-${MUSA_HOME:-/usr/local/musa}}"
PYTHON_BIN="${PYTHON_BIN:-python}"

mkdir -p "${BUILD_DIR}"

PY_INC="$("${PYTHON_BIN}" -c 'import sysconfig, pybind11; print("-I" + sysconfig.get_path("include") + " -I" + pybind11.get_include())')"
EXT_SUFFIX="$("${PYTHON_BIN}" -c 'import sysconfig; print(sysconfig.get_config_var("EXT_SUFFIX"))')"

g++ -std=c++17 -O2 -shared -fPIC -DNDEBUG -D_GLIBCXX_USE_CXX11_ABI=1 \
  ${PY_INC} \
  -I"${INFINI_ROOT}/include" \
  -I"${ROOT_DIR}/include" \
  -I"${ROOT_DIR}/src" \
  -I"${MUSA_ROOT}/include" \
  "${SCRIPT_DIR}/harness.cpp" \
  -L"${INFINI_ROOT}/lib" -L"${MUSA_ROOT}/lib" \
  -Wl,-rpath,"${INFINI_ROOT}/lib:${MUSA_ROOT}/lib" \
  -linfiniops -linfinirt -lmusart \
  -o "${BUILD_DIR}/moore_ops_harness${EXT_SUFFIX}"

PYTHONPATH="${BUILD_DIR}:${PYTHONPATH:-}" "${PYTHON_BIN}" "${SCRIPT_DIR}/test_moore_ops.py" "$@"
