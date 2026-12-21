"""Generate a single Corex translation unit for Iluvatar NineToothed kernels."""

import argparse
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import ninetoothed as nt
from ninetoothed.backends.materializers import iluvatar_aot
import torch
import triton

_HERE = Path(__file__).resolve().parent

if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from recipes import attention, convolution, elementwise, normalization, rotary  # noqa: E402

DTYPES = (
    (nt.bfloat16, "bf16"),
    (nt.float16, "fp16"),
)


def _compute_fingerprint(header_path: Path) -> str:
    """Hash all recipe/compiler sources, Corex driver libs, and active target."""
    digest = hashlib.sha256()
    triton_dir = Path(triton.__file__).parent
    corex = Path(os.environ["CUDA_HOME"])
    files = [
        *sorted(Path(nt.__file__).parent.rglob("*.py")),
        *sorted((triton_dir / "compiler").rglob("*.py")),
        *sorted((triton_dir / "backends").rglob("*.py")),
        *sorted(_HERE.rglob("*.py")),
        header_path,
        Path(triton._C.libtriton.__file__),
        corex / "include" / "cuda.h",
        corex / "lib64" / "libcuda.so",
    ]

    for path in files:
        digest.update(path.name.encode())

        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1 << 20), b""):
                digest.update(chunk)

    clang_version = subprocess.check_output(
        [str(corex / "bin" / "clang++"), "--version"], text=True
    )

    for value in (
        torch.__version__,
        triton.__version__,
        str(triton.runtime.driver.active.get_current_target()),
        clang_version,
    ):
        digest.update(value.encode())
    return digest.hexdigest()


def generate(output_dir: Path) -> None:
    """Compile and emit iluvatar_kernels.{hpp,cpp} if the fingerprint changed."""
    header = Path(iluvatar_aot.__file__).with_suffix(".hpp")
    fingerprint = _compute_fingerprint(header)
    stamp = output_dir / "sha256"
    artifacts = ("iluvatar_kernels.cpp", "iluvatar_kernels.hpp", "iluvatar_aot.hpp")

    if (
        stamp.exists()
        and stamp.read_text(encoding="utf-8") == fingerprint
        and all((output_dir / name).exists() for name in artifacts)
    ):
        return

    output_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(dir=output_dir) as tmp_str:
        tmp = Path(tmp_str)
        kernel_names = []

        for module in (attention, convolution, elementwise, normalization, rotary):
            kernel_names.extend(module.emit(tmp, DTYPES))

        definitions = []
        declarations = []

        for name in kernel_names:
            inc = tmp / f"{name}.inc"

            if not inc.exists():
                raise FileNotFoundError(f"Missing generated kernel unit: `{inc}`.")

            definitions.append(inc.read_text(encoding="utf-8"))
            declarations.append(f"void {name}(const View*, uint64_t, void*);")

        shutil.copyfile(header, tmp / "iluvatar_aot.hpp")
        (tmp / "iluvatar_kernels.hpp").write_text(
            "\n".join(
                [
                    "#pragma once",
                    '#include "iluvatar_aot.hpp"',
                    "namespace ninetoothed::iluvatar {",
                    *declarations,
                    "}  // namespace ninetoothed::iluvatar",
                    "",
                ]
            ),
            encoding="utf-8",
        )
        (tmp / "iluvatar_kernels.cpp").write_text(
            "\n".join(
                [
                    '#include "iluvatar_kernels.hpp"',
                    "namespace ninetoothed::iluvatar {",
                    *definitions,
                    "}  // namespace ninetoothed::iluvatar",
                    "",
                ]
            ),
            encoding="utf-8",
        )
        (tmp / "sha256").write_text(fingerprint, encoding="utf-8")

        for name in (*artifacts, "sha256"):
            os.replace(tmp / name, output_dir / name)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    generate(parser.parse_args().output)


if __name__ == "__main__":
    main()
