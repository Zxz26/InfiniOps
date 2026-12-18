#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
BUILD_DIR="${HYGON_TEST_BUILD_DIR:-${TMPDIR:-/tmp}/infiniops-hygon-tests}"
INFINI_ROOT="${INFINI_ROOT:-${ROOT_DIR}/../../install}"
DTK_ROOT="${DTK_ROOT:-${ROCM_PATH:-/opt/dtk}}"
CUDA_ROOT="${CUDA_HOME:-${DTK_ROOT}/cuda}"
PYTHON_BIN="${PYTHON_BIN:-python}"

mkdir -p "${BUILD_DIR}"

PY_INC="$("${PYTHON_BIN}" -c 'import sysconfig, pybind11; print("-I" + sysconfig.get_path("include") + " -I" + pybind11.get_include())')"
EXT_SUFFIX="$("${PYTHON_BIN}" -c 'import sysconfig; print(sysconfig.get_config_var("EXT_SUFFIX"))')"

g++ -std=c++17 -O2 -shared -fPIC -DNDEBUG -D_GLIBCXX_USE_CXX11_ABI=1 \
  ${PY_INC} \
  -I"${INFINI_ROOT}/include" \
  -I"${CUDA_ROOT}/include" \
  "${SCRIPT_DIR}/harness.cpp" \
  -L"${INFINI_ROOT}/lib" -L"${DTK_ROOT}/lib" -L"${CUDA_ROOT}/lib64" \
  -Wl,-rpath,"${INFINI_ROOT}/lib:${DTK_ROOT}/lib:${CUDA_ROOT}/lib64" \
  -linfiniops -linfinirt -lamdhip64 \
  -o "${BUILD_DIR}/hygon_ops_harness${EXT_SUFFIX}"

PYTHONPATH="${BUILD_DIR}:${PYTHONPATH:-}" "${PYTHON_BIN}" "${SCRIPT_DIR}/test_hygon_ops.py" "$@"
