"""Generate the single-TU NineToothed MetaX MACA kernel library with SHA-256 caching."""

import hashlib
import importlib.metadata
import json
from pathlib import Path
import shutil
import sys

import ninetoothed as nt
from ninetoothed.backends.materializers import metax_aot

HERE = Path(__file__).resolve().parent

if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from recipes import elementwise, gdn, normalization, vision  # noqa: E402

DTYPES = (
    (nt.bfloat16, "bf16"),
    (nt.float16, "fp16"),
)


def _source_fingerprint():
    """Hash all recipe/materializer sources and toolchain versions for caching."""
    import triton

    hasher = hashlib.sha256()
    watched = [
        HERE / "build.py",
        Path(metax_aot.__file__).resolve(),
        Path(metax_aot.__file__).resolve().with_suffix(".hpp"),
        *sorted((HERE / "recipes").glob("*.py")),
    ]

    for path in watched:
        hasher.update(path.name.encode("utf-8"))
        hasher.update(path.read_bytes())

    try:
        nt_version = importlib.metadata.version("ninetoothed")
    except importlib.metadata.PackageNotFoundError:
        nt_version = getattr(nt, "__version__", "dev")

    target = triton.runtime.driver.active.get_current_target()
    meta = {
        "ninetoothed": nt_version,
        "triton": triton.__version__,
        "target": str(target),
    }
    hasher.update(json.dumps(meta, sort_keys=True).encode("utf-8"))

    return hasher.hexdigest()


def _emit_wrapper_files(out_dir: Path, kernel_names: list[str]):
    """Write metax_aot.hpp, header-isolated metax_kernels.hpp, and metax_kernels.cpp."""
    aot_header = Path(metax_aot.__file__).resolve().with_suffix(".hpp")
    shutil.copy2(aot_header, out_dir / "metax_aot.hpp")

    decls = "\n".join(
        f"void {name}(const View* views, uint64_t grid, void* stream);"
        for name in kernel_names
    )
    hpp = (
        "#pragma once\n\n"
        "#include <cstddef>\n"
        "#include <cstdint>\n\n"
        "namespace ninetoothed::metax {\n\n"
        "struct View {\n"
        "  const void* data;\n"
        "  const int64_t* sizes;\n"
        "  const int64_t* strides;\n"
        "};\n\n"
        "void* metax_scratch(void* stream, std::size_t needed_bytes);\n\n"
        f"{decls}\n\n"
        "}  // namespace ninetoothed::metax\n"
    )
    (out_dir / "metax_kernels.hpp").write_text(hpp, encoding="utf-8")

    includes = "\n".join(f'#include "{name}.inc"' for name in kernel_names)
    cpp = (
        '#include "metax_aot.hpp"\n\n'
        "#include <cstddef>\n"
        "#include <map>\n"
        "#include <mutex>\n"
        "#include <utility>\n\n"
        "namespace ninetoothed::metax {\n\n"
        "void* metax_scratch(void* stream, std::size_t needed_bytes) {\n"
        "  struct Buffer {\n"
        "    void* ptr = nullptr;\n"
        "    std::size_t capacity = 0;\n"
        "  };\n"
        "  static std::mutex mutex;\n"
        "  static std::map<std::pair<int, void*>, Buffer> pool;\n"
        "  int device = 0;\n"
        '  check(mcGetDevice(&device), "mcGetDevice");\n'
        "  std::lock_guard<std::mutex> guard(mutex);\n"
        "  Buffer& buf = pool[{device, stream}];\n"
        "  if (buf.capacity < needed_bytes) {\n"
        "    if (buf.ptr != nullptr) {\n"
        "      check(mcStreamSynchronize(static_cast<mcStream_t>(stream)),\n"
        '            "mcStreamSynchronize");\n'
        '      check(mcFree(buf.ptr), "mcFree");\n'
        "      buf.ptr = nullptr;\n"
        "      buf.capacity = 0;\n"
        "    }\n"
        "    void* fresh = nullptr;\n"
        '    check(mcMalloc(&fresh, needed_bytes), "mcMalloc");\n'
        "    buf.ptr = fresh;\n"
        "    buf.capacity = needed_bytes;\n"
        "  }\n"
        "  return buf.ptr;\n"
        "}\n\n"
        f"{includes}\n\n"
        "}  // namespace ninetoothed::metax\n"
    )
    (out_dir / "metax_kernels.cpp").write_text(cpp, encoding="utf-8")


def main(argv):
    if len(argv) != 2:
        raise SystemExit(f"Usage: `{argv[0]} <output-dir>`.")

    out_dir = Path(argv[1]).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    stamp_path = out_dir / ".metax_nt_stamp.json"
    fingerprint = _source_fingerprint()

    if stamp_path.exists():
        cached = json.loads(stamp_path.read_text(encoding="utf-8"))
        names = cached.get("kernels", [])

        if (
            cached.get("fingerprint") == fingerprint
            and names
            and (out_dir / "metax_kernels.hpp").exists()
            and (out_dir / "metax_kernels.cpp").exists()
            and (out_dir / "metax_aot.hpp").exists()
            and all((out_dir / f"{name}.inc").exists() for name in names)
        ):
            return

    kernel_names = []

    for mod in (gdn, vision, normalization, elementwise):
        kernel_names.extend(mod.emit(out_dir, DTYPES))

    _emit_wrapper_files(out_dir, kernel_names)
    stamp_path.write_text(
        json.dumps({"fingerprint": fingerprint, "kernels": kernel_names}, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main(sys.argv)
