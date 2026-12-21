"""Generate the single-TU NineToothed MUSA kernel library with SHA-256 caching."""

import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

SCRIPT_DIR = Path(__file__).resolve().parent

if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import ninetoothed as nt  # noqa: E402
from ninetoothed.backends.emitters import ssa as nt_ssa  # noqa: E402
from ninetoothed.backends.emitters import triton as nt_triton  # noqa: E402
from ninetoothed.backends.materializers import moore_aot  # noqa: E402
import triton  # noqa: E402

from recipes import attention, convolution, elementwise, rotary  # noqa: E402

DTYPES = (
    (nt.bfloat16, "bf16"),
    (nt.float16, "fp16"),
)


def _toolchain_version() -> dict:
    musa_root = (
        os.environ.get("MUSA_ROOT")
        or os.environ.get("MUSA_HOME")
        or os.environ.get("MUSA_PATH")
        or "/usr/local/musa"
    )
    mcc_path = Path(musa_root) / "bin" / "mcc"
    mcc_ver = ""

    if mcc_path.exists():
        try:
            mcc_ver = subprocess.check_output(
                [str(mcc_path), "--version"], text=True, stderr=subprocess.STDOUT
            ).strip()
        except OSError:
            mcc_ver = "unknown"

    target = triton.runtime.driver.active.get_current_target()

    return {
        "ninetoothed": (
            getattr(nt, "__version__", None)
            or importlib.metadata.version("ninetoothed")
        ),
        "triton": getattr(triton, "__version__", "unknown"),
        "target": f"{target.backend}/{target.arch}/w{target.warp_size}",
        "mcc": mcc_ver,
    }


def _compute_fingerprint(toolchain: dict) -> str:
    digest = hashlib.sha256()
    digest.update(json.dumps(toolchain, sort_keys=True).encode("utf-8"))

    watched = [
        *sorted(SCRIPT_DIR.glob("*.py")),
        *sorted((SCRIPT_DIR / "recipes").glob("*.py")),
        Path(moore_aot.__file__),
        Path(moore_aot.__file__).with_suffix(".hpp"),
        Path(nt_triton.__file__),
        Path(nt_ssa.__file__),
    ]

    for path in watched:
        digest.update(path.name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def generate(output_dir: Path) -> None:
    """Compile and emit moore_kernels.{hpp,cpp} atomically on cache miss."""
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    toolchain = _toolchain_version()
    fingerprint = _compute_fingerprint(toolchain)
    artifacts = ("moore_kernels.cpp", "moore_kernels.hpp", "moore_aot.hpp")
    stamp_path = output_dir / "stamp.json"

    if stamp_path.exists() and all((output_dir / name).exists() for name in artifacts):
        try:
            cached = json.loads(stamp_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            cached = {}

        if cached.get("fingerprint") == fingerprint and cached.get("kernels"):
            print(
                f"[moore-nt] cache hit ({fingerprint[:12]}), skipping codegen",
                flush=True,
            )

            return

    with tempfile.TemporaryDirectory(dir=output_dir) as tmp_str:
        tmp = Path(tmp_str)
        kernel_names = []

        for module in (convolution, attention, elementwise, rotary):
            kernel_names.extend(module.emit(tmp, DTYPES))

        if not kernel_names:
            raise RuntimeError("Moore NineToothed codegen produced zero kernels.")

        declarations = []
        definitions = []

        for name in kernel_names:
            inc = tmp / f"{name}.inc"

            if not inc.exists():
                raise FileNotFoundError(f"Missing generated kernel unit: `{inc}`.")

            declarations.append(
                f"void {name}(const View* views, uint64_t grid, void* stream);"
            )
            definitions.append(inc.read_text(encoding="utf-8"))

        shutil.copy2(
            Path(moore_aot.__file__).with_suffix(".hpp"), tmp / "moore_aot.hpp"
        )
        (tmp / "moore_kernels.hpp").write_text(
            "\n".join(
                [
                    "#pragma once",
                    "",
                    '#include "moore_aot.hpp"',
                    "",
                    "namespace ninetoothed::moore {",
                    "",
                    *declarations,
                    "",
                    "}  // namespace ninetoothed::moore",
                    "",
                ]
            ),
            encoding="utf-8",
        )
        (tmp / "moore_kernels.cpp").write_text(
            "\n".join(
                [
                    '#include "moore_kernels.hpp"',
                    "",
                    "namespace ninetoothed::moore {",
                    *definitions,
                    "}  // namespace ninetoothed::moore",
                    "",
                ]
            ),
            encoding="utf-8",
        )
        (tmp / "stamp.json").write_text(
            json.dumps(
                {
                    "fingerprint": fingerprint,
                    "toolchain": toolchain,
                    "kernels": kernel_names,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

        for name in (*artifacts, "stamp.json"):
            os.replace(tmp / name, output_dir / name)

    print(
        f"[moore-nt] generated {len(kernel_names)} kernels ({fingerprint[:12]})",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path)
    generate(parser.parse_args().output_dir)


if __name__ == "__main__":
    main()
