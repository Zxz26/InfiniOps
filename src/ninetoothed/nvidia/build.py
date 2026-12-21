"""Generate the single-TU NineToothed NVIDIA CUDA kernel library with SHA-256 caching."""

import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent

if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import ninetoothed as nt  # noqa: E402
from ninetoothed.backends.emitters import ssa as nt_ssa  # noqa: E402
from ninetoothed.backends.emitters import triton as nt_triton  # noqa: E402
from ninetoothed.backends.materializers import nvidia_aot  # noqa: E402
import triton  # noqa: E402

from recipes import convolution, elementwise  # noqa: E402

DTYPES = (
    (nt.bfloat16, "bf16"),
    (nt.float16, "fp16"),
)


def _toolchain_version():
    cuda_root = (
        os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH") or "/usr/local/cuda"
    )
    nvcc_path = Path(cuda_root) / "bin" / "nvcc"
    nvcc_ver = ""

    if nvcc_path.exists():
        try:
            nvcc_ver = subprocess.check_output(
                [str(nvcc_path), "--version"], text=True, stderr=subprocess.STDOUT
            ).strip()
        except OSError:
            nvcc_ver = "unknown"

    target = triton.runtime.driver.active.get_current_target()
    nt_version = getattr(nt, "__version__", None)

    if not nt_version:
        try:
            nt_version = importlib.metadata.version("ninetoothed")
        except importlib.metadata.PackageNotFoundError:
            nt_version = "source"
    return {
        "ninetoothed": nt_version,
        "triton": getattr(triton, "__version__", "unknown"),
        "target": f"{target.backend}/{target.arch}/w{target.warp_size}",
        "nvcc": nvcc_ver,
    }


def _source_fingerprint():
    """Hash recipes, materializer/emitter sources, and toolchain for cache invalidation."""
    hasher = hashlib.sha256()
    hasher.update(json.dumps(_toolchain_version(), sort_keys=True).encode("utf-8"))
    watched = [
        HERE / "build.py",
        Path(nvidia_aot.__file__).resolve(),
        Path(nvidia_aot.__file__).resolve().with_suffix(".hpp"),
        Path(nt_triton.__file__).resolve(),
        Path(nt_ssa.__file__).resolve(),
        *sorted((HERE / "recipes").glob("*.py")),
    ]

    for path in watched:
        hasher.update(path.name.encode("utf-8"))
        hasher.update(b"\0")
        hasher.update(path.read_bytes())
        hasher.update(b"\0")
    return hasher.hexdigest()


def _write_if_changed(path, content):
    if path.exists() and path.read_text(encoding="utf-8") == content:
        return

    path.write_text(content, encoding="utf-8")


def main():
    if len(sys.argv) != 2:
        raise SystemExit("Usage: `build.py <output_dir>`.")

    out_dir = Path(sys.argv[1]).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    fingerprint = _source_fingerprint()
    stamp_path = out_dir / ".nvidia_nt_stamp.json"
    header_path = out_dir / "nvidia_kernels.hpp"
    source_path = out_dir / "nvidia_kernels.cpp"
    runtime_header = out_dir / "nvidia_aot.hpp"

    if (
        stamp_path.exists()
        and header_path.exists()
        and source_path.exists()
        and runtime_header.exists()
    ):
        try:
            cached = json.loads(stamp_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            cached = {}

        names = cached.get("kernels", [])

        if (
            cached.get("fingerprint") == fingerprint
            and names
            and all((out_dir / f"{name}.inc").is_file() for name in names)
        ):
            print(
                f"[nvidia-nt] cache hit ({fingerprint[:12]}), skipping codegen",
                flush=True,
            )

            return

    shutil.copy2(
        Path(nvidia_aot.__file__).resolve().with_suffix(".hpp"), runtime_header
    )

    kernel_names = []

    for module in (convolution, elementwise):
        kernel_names.extend(module.emit(out_dir, DTYPES))

    declarations = "\n".join(
        f"void {name}(const View* views, uint64_t grid, void* stream);"
        for name in kernel_names
    )
    header_content = (
        "#pragma once\n\n"
        "#include <cstdint>\n\n"
        "namespace ninetoothed::nvidia {\n\n"
        "struct View {\n"
        "  const void* data;\n"
        "  const int64_t* sizes;\n"
        "  const int64_t* strides;\n"
        "};\n\n"
        f"{declarations}\n\n"
        "}  // namespace ninetoothed::nvidia\n"
    )

    includes = "\n".join(f'#include "{name}.inc"' for name in kernel_names)
    source_content = (
        '#include "nvidia_aot.hpp"\n\n'
        "namespace ninetoothed::nvidia {\n\n"
        f"{includes}\n\n"
        "}  // namespace ninetoothed::nvidia\n"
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
        f"[nvidia-nt] generated {len(kernel_names)} kernels ({fingerprint[:12]})",
        flush=True,
    )


if __name__ == "__main__":
    main()
