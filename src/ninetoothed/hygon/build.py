"""Generate the single-TU NineToothed Hygon HIP kernel library with SHA-256 caching."""

import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import ninetoothed as nt  # noqa: E402
from ninetoothed.backends.emitters import ssa as nt_ssa  # noqa: E402
from ninetoothed.backends.emitters import triton as nt_triton  # noqa: E402
from ninetoothed.backends.materializers import hygon_aot  # noqa: E402
from ninetoothed.frontend import python as nt_frontend  # noqa: E402
from ninetoothed.ir import operations as nt_ops  # noqa: E402
import triton  # noqa: E402

from recipes import attention, convolution, elementwise, normalization, rotary  # noqa: E402

DTYPES = (
    (nt.bfloat16, "bf16"),
    (nt.float16, "fp16"),
)

_SCRATCH_IMPL = """
float* paged_decode_scratch(void* stream, std::size_t num_floats) {
  int device = 0;
  check(hipGetDevice(&device), "hipGetDevice");

  struct Allocation {
    float* ptr = nullptr;
    std::size_t capacity = 0;
    int dev = 0;

    ~Allocation() {
      if (ptr) {
        int prev_dev = 0;
        const bool restored = (hipGetDevice(&prev_dev) == hipSuccess);
        if (hipSetDevice(dev) == hipSuccess) {
          (void)hipFree(ptr);
        }
        if (restored) {
          (void)hipSetDevice(prev_dev);
        }
      }
    }
  };

  static thread_local std::map<std::pair<int, void*>, Allocation> buffers;
  auto& slot = buffers[{device, stream}];
  if (slot.capacity < num_floats) {
    if (slot.ptr) {
      check(hipStreamSynchronize(static_cast<hipStream_t>(stream)),
            "sync before scratch grow");
      check(hipFree(slot.ptr), "free old paged decode scratch");
      slot.ptr = nullptr;
      slot.capacity = 0;
    }
    const std::size_t alloc_floats =
        num_floats < 4 * 4 * 16 * 7 * 129 ? 4 * 4 * 16 * 7 * 129 : num_floats;
    check(hipMalloc(reinterpret_cast<void**>(&slot.ptr),
                    alloc_floats * sizeof(float)),
          "alloc paged decode scratch");
    slot.capacity = alloc_floats;
    slot.dev = device;
  }
  return slot.ptr;
}
"""


def _toolchain_version() -> dict:
    dtk_root = os.environ.get("DTK_ROOT") or os.environ.get("ROCM_PATH") or "/opt/dtk"
    hipcc_path = Path(dtk_root) / "bin" / "hipcc"
    hipcc_ver = ""
    if hipcc_path.exists():
        try:
            hipcc_ver = subprocess.check_output(
                [str(hipcc_path), "--version"], text=True, stderr=subprocess.STDOUT
            ).strip()
        except OSError:
            hipcc_ver = "unknown"
    target = triton.runtime.driver.active.get_current_target()
    return {
        "ninetoothed": (
            getattr(nt, "__version__", None)
            or importlib.metadata.version("ninetoothed")
        ),
        "triton": getattr(triton, "__version__", "unknown"),
        "target": f"{target.backend}/{target.arch}/w{target.warp_size}",
        "hipcc": hipcc_ver,
    }


def _compute_fingerprint() -> str:
    digest = hashlib.sha256()
    digest.update(json.dumps(_toolchain_version(), sort_keys=True).encode("utf-8"))

    watched_files = sorted(SCRIPT_DIR.glob("*.py")) + sorted(
        (SCRIPT_DIR / "recipes").glob("*.py")
    )
    watched_files.extend(
        [
            Path(hygon_aot.__file__),
            Path(hygon_aot.__file__).with_suffix(".hpp"),
            Path(nt_triton.__file__),
            Path(nt_ssa.__file__),
            Path(nt_frontend.__file__),
            Path(nt_ops.__file__),
        ]
    )
    for file_path in watched_files:
        digest.update(str(file_path.name).encode("utf-8"))
        digest.update(b"\0")
        digest.update(file_path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def _write_if_changed(path: Path, content: str) -> None:
    if path.exists() and path.read_text(encoding="utf-8") == content:
        return
    path.write_text(content, encoding="utf-8")


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit("usage: build.py <output_dir>")

    out_dir = Path(sys.argv[1]).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    fingerprint = _compute_fingerprint()
    stamp_path = out_dir / "stamp.json"
    header_path = out_dir / "hygon_kernels.hpp"
    source_path = out_dir / "hygon_kernels.cpp"
    runtime_header = out_dir / "hygon_aot.hpp"

    if (
        stamp_path.exists()
        and header_path.exists()
        and source_path.exists()
        and runtime_header.exists()
    ):
        try:
            cached = json.loads(stamp_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            cached = {}
        if (
            cached.get("fingerprint") == fingerprint
            and cached.get("kernels")
            and all((out_dir / f"{name}.inc").is_file() for name in cached["kernels"])
        ):
            print(
                f"[hygon-nt] cache hit ({fingerprint[:12]}), skipping codegen",
                flush=True,
            )
            return

    shutil.copy2(Path(hygon_aot.__file__).with_suffix(".hpp"), runtime_header)

    kernel_names = []
    kernel_names.extend(convolution.emit(out_dir, DTYPES))
    kernel_names.extend(attention.emit(out_dir, DTYPES))
    kernel_names.extend(elementwise.emit(out_dir, DTYPES))
    kernel_names.extend(normalization.emit(out_dir, DTYPES))
    kernel_names.extend(rotary.emit(out_dir, DTYPES))

    declarations = "\n".join(
        f"void {name}(const View* views, uint64_t grid, void* stream);"
        for name in kernel_names
    )
    # Deliberately free of <hip/hip_runtime_api.h> to prevent vector-type
    # collisions with DTK's <cuda_runtime.h> in InfiniOps translation units.
    header_content = (
        "#pragma once\n\n"
        "#include <cstddef>\n"
        "#include <cstdint>\n\n"
        "namespace ninetoothed::hygon {\n\n"
        "#ifndef NINETOOTHED_HYGON_VIEW_DEFINED\n"
        "#define NINETOOTHED_HYGON_VIEW_DEFINED\n"
        "struct View {\n"
        "  const void* data;\n"
        "  const int64_t* sizes;\n"
        "  const int64_t* strides;\n"
        "};\n"
        "#endif\n\n"
        "float* paged_decode_scratch(void* stream, std::size_t num_floats);\n\n"
        f"{declarations}\n\n"
        "}  // namespace ninetoothed::hygon\n"
    )

    includes = "\n".join(f'#include "{name}.inc"' for name in kernel_names)
    source_content = (
        '#include "hygon_kernels.hpp"\n'
        '#include "hygon_aot.hpp"\n\n'
        "namespace ninetoothed::hygon {\n"
        f"{_SCRATCH_IMPL}\n"
        f"{includes}\n\n"
        "}  // namespace ninetoothed::hygon\n"
    )

    _write_if_changed(header_path, header_content)
    _write_if_changed(source_path, source_content)
    stamp_path.write_text(
        json.dumps(
            {
                "fingerprint": fingerprint,
                "toolchain": _toolchain_version(),
                "kernels": kernel_names,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(
        f"[hygon-nt] generated {len(kernel_names)} kernels ({fingerprint[:12]})",
        flush=True,
    )


if __name__ == "__main__":
    main()
