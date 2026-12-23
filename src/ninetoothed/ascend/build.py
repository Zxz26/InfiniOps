"""Generate and compile NineToothed AscendC operator kernels for InfiniOps."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import pathlib
import re
import subprocess
import sys

import ninetoothed
from ninetoothed import Tensor
from ninetoothed.backends.toolchain import (
    _ascend_home_for,
    _ccec_include_dirs,
    _cxx_system_include_dirs,
    find_ccec,
    resolve_ascendc_arch,
)
from ninetoothed.compiler import CompileRequest, DEFAULT_COMPILER

_OPS_DIR = pathlib.Path(__file__).resolve().parent / "ops"


def _load_op_recipe(op_name: str):
    path = _OPS_DIR / op_name / "recipe.py"
    spec = importlib.util.spec_from_file_location(f"_nt_ascend_op_{op_name}", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _kernel_specs():
    add_mod = _load_op_recipe("add")
    gelu_mod = _load_op_recipe("gelu")
    silu_mod = _load_op_recipe("silu_and_mul")
    rms_mod = _load_op_recipe("rms_norm")
    fused_rms_mod = _load_op_recipe("fused_add_rms_norm")
    ln_mod = _load_op_recipe("layer_norm")
    softmax_mod = _load_op_recipe("softmax")
    attn_mod = _load_op_recipe("flash_attn_with_kvcache")

    # Rank 0 arguments use the host `float32` scalar ABI.
    for tag, dtype in (("bf16", ninetoothed.bfloat16), ("fp16", ninetoothed.float16)):
        if tag == "bf16":
            add_unit = add_mod.add_1d_unit_bf16
            add = add_mod.add_1d_bf16
            gelu = gelu_mod.gelu_none_bf16
            silu = silu_mod.silu_and_mul_bf16
        else:
            add_unit = add_mod.add_1d_unit_fp16
            add = add_mod.add_1d_fp16
            gelu = gelu_mod.gelu_none_fp16
            silu = silu_mod.silu_and_mul_fp16

        cases = (
            ("add_1d_unit", add_mod.arrange_1d_binary_unit, add_unit, (1, 1, 1)),
            (
                "bias_add_2d_unit",
                add_mod.arrange_2d_bias_add_unit,
                add_unit,
                (2, 1, 2),
            ),
            ("add_1d", add_mod.arrange_1d_binary, add, (1, 1, 0, 1)),
            ("bias_add_2d", add_mod.arrange_2d_bias_add, add, (2, 1, 0, 2)),
            ("gelu_none", gelu_mod.arrange_1d_unary, gelu, (1, 1)),
            ("silu_and_mul", silu_mod.arrange_silu_and_mul, silu, (2, 2, 2)),
            ("rms_norm", rms_mod.arrange_rms_norm, rms_mod.rms_norm, (2, 1, 0, 2)),
            (
                "fused_add_rms_norm",
                fused_rms_mod.arrange_fused_add_rms_norm,
                fused_rms_mod.fused_add_rms_norm,
                (2, 2, 1, 0, 2, 2),
            ),
            (
                "layer_norm",
                ln_mod.arrange_layer_norm,
                ln_mod.layer_norm,
                (2, 1, 1, 0, 2),
            ),
            ("softmax", softmax_mod.arrange_softmax, softmax_mod.softmax, (2, 2)),
            (
                "copy_strided_2d",
                attn_mod.arrange_copy_strided_2d,
                attn_mod.copy_strided_2d,
                (2, 2),
            ),
        )

        for name, arrangement, application, ranks in cases:
            tensors = tuple(
                Tensor(rank, dtype=dtype if rank else ninetoothed.float32)
                for rank in ranks
            )
            yield f"nt_ascend_{name}_{tag}", arrangement, application, tensors


def _split_top_level_blocks(preamble: str) -> list[str]:
    """Split C++ preamble into top-level declarations/definitions by brace depth."""
    blocks: list[str] = []
    cur: list[str] = []
    depth = 0

    for line in preamble.splitlines():
        stripped = line.strip()

        if not cur and (not stripped or stripped.startswith("//")):
            continue

        cur.append(line)
        # Track brace depth in the generated NineToothed helpers.

        for ch in line:
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1

        if depth == 0 and cur:
            if stripped.endswith(";") or stripped.endswith("}"):
                blocks.append("\n".join(cur))
                cur = []

    if cur:
        blocks.append("\n".join(cur))
    return blocks


def _merge_ascendc_sources(sources: list[str]) -> tuple[str, list[str]]:
    """Merge multiple NineToothed .ascendc sources into one translation unit."""
    includes: list[str] = []
    seen_includes: set[str] = set()
    helper_blocks: list[str] = []
    seen_helpers: set[str] = set()
    kernel_sections: list[str] = []
    launch_decls: list[str] = []

    for src in sources:
        m = re.search(r'^extern "C" __global__ __aicore__', src, flags=re.M)

        if not m:
            raise RuntimeError(
                "The generated AscendC source is missing a `__global__` kernel."
            )

        preamble = src[: m.start()]
        body = src[m.start() :]

        non_inc_lines: list[str] = []

        for line in preamble.splitlines():
            s = line.strip()

            if s.startswith("#include"):
                if s not in seen_includes:
                    seen_includes.add(s)
                    includes.append(s)
            elif s == "using namespace AscendC;":
                continue
            else:
                non_inc_lines.append(line)

        for blk in _split_top_level_blocks("\n".join(non_inc_lines)):
            key = blk.strip()

            if key and key not in seen_helpers:
                seen_helpers.add(key)
                helper_blocks.append(blk)

        kernel_sections.append(body)

        # Extract the C-linkage prototype for `launch_*`.
        lm = re.search(
            r'extern "C"\s+int\s+(launch_[A-Za-z0-9_]+\s*\([^)]*\))', body, flags=re.S
        )

        if not lm:
            raise RuntimeError(
                'The generated AscendC source is missing an `extern "C"` launch function.'
            )

        sig = " ".join(lm.group(1).split())
        launch_decls.append(f'extern "C" int {sig};')

    merged = "\n".join(
        [
            "// Auto-generated by InfiniOps NineToothed AscendC generator.",
            *includes,
            "",
            "using namespace AscendC;",
            "",
            *helper_blocks,
            "",
            *kernel_sections,
        ]
    )

    return merged + "\n", launch_decls


def _compile_ascendc_object(
    source_path: pathlib.Path, obj_path: pathlib.Path, arch: str
) -> None:
    ccec = find_ccec()
    home = _ascend_home_for(ccec)
    cmd = [
        ccec,
        "-O2",
        "-std=c++17",
        "-xcce",
        f"--cce-aicore-arch={arch}",
        "--cce-auto-sync",
        "-DL2_CACHE_HINT",
        "-Wno-macro-redefined",
        "-Wno-ignored-attributes",
        "-fPIC",
        "-c",
        str(source_path),
        "-o",
        str(obj_path),
    ]
    cmd += [f"-I{d}" for d in _ccec_include_dirs(home)]

    for d in _cxx_system_include_dirs():
        cmd += ["-isystem", d]

    result = subprocess.run(cmd, capture_output=True, text=True)

    if result.returncode != 0:
        sys.stderr.write(result.stdout)
        sys.stderr.write(result.stderr)
        raise RuntimeError(
            f"The `ccec` compiler failed with exit code {result.returncode}."
        )


def generate(output_dir: pathlib.Path, arch: str = "dav-c220-vec") -> list[str]:
    arch = resolve_ascendc_arch(arch)
    output_dir = pathlib.Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    sources: list[str] = []

    for name, arr, app, tensors in _kernel_specs():
        req = CompileRequest(
            arrangement=arr,
            application=app,
            tensors=tensors,
            backend="ascendc",
            kernel_name=name,
            backend_options={"arch": arch},
        )
        comp = DEFAULT_COMPILER.compile(req)
        src = next(iter(comp.artifact.sources.values()))

        if "nt_vpipe" not in src:
            raise RuntimeError(
                f"NineToothed AscendC kernel `{app.__name__}` failed to vectorize!"
            )

        sources.append(src)

    merged_src, launch_decls = _merge_ascendc_sources(sources)
    template_paths = (
        _OPS_DIR / "rotary_embedding" / "rotary.ascendc.in",
        _OPS_DIR / "reshape_and_cache_flash" / "reshape_and_cache_flash.ascendc.in",
        _OPS_DIR / "flash_attn_with_kvcache" / "paged_decode.ascendc.in",
    )
    for template_path in template_paths:
        source = template_path.read_text()
        for tag, element, round_mode in (
            ("bf16", "bfloat16_t", "CAST_RINT"),
            ("fp16", "half", "CAST_NONE"),
        ):
            kernel = (
                source.replace("@TAG@", tag)
                .replace("@TYPE@", element)
                .replace("@ROUND@", round_mode)
            )
            merged_src += "\n" + kernel
            for declaration in re.finditer(
                r'extern "C" int launch_[^{}]+(?= \{)', kernel
            ):
                launch_decls.append(" ".join(declaration[0].split()) + ";")

    ascendc_path = output_dir / "infini_ops_ninetoothed_ascend.ascendc"
    header_path = output_dir / "infini_ops_ninetoothed_ascend.h"
    obj_path = output_dir / "infini_ops_ninetoothed_ascend.o"
    hash_path = output_dir / "infini_ops_ninetoothed_ascend.sha256"

    header_text = "\n".join(
        [
            "#ifndef INFINI_OPS_NINETOOTHED_ASCEND_GENERATED_H_",
            "#define INFINI_OPS_NINETOOTHED_ASCEND_GENERATED_H_",
            "",
            "#include <cstdint>",
            '#include "acl/acl.h"',
            "",
            *launch_decls,
            "",
            "#endif  // INFINI_OPS_NINETOOTHED_ASCEND_GENERATED_H_",
            "",
        ]
    )

    compiler = pathlib.Path(find_ccec()).resolve()
    version = subprocess.check_output([str(compiler), "--version"], text=True)

    with compiler.open("rb") as handle:
        compiler_digest = hashlib.file_digest(handle, "sha256").hexdigest()

    cache_key = "\n".join((arch, str(compiler), compiler_digest, version, merged_src))
    digest = hashlib.sha256(cache_key.encode()).hexdigest()
    need_compile = not (
        obj_path.is_file()
        and hash_path.is_file()
        and hash_path.read_text().strip() == digest
    )

    if not header_path.is_file() or header_path.read_text() != header_text:
        header_path.write_text(header_text)

    if need_compile:
        ascendc_path.write_text(merged_src)
        pending = obj_path.with_suffix(".o.tmp")
        _compile_ascendc_object(ascendc_path, pending, arch=arch)
        pending.replace(obj_path)
        hash_path.write_text(digest + "\n")

    manifest_path = output_dir / "manifest.cmake"
    manifest_path.write_text(
        "\n".join(
            [
                "set(INFINI_OPS_NINETOOTHED_SOURCES",
                f'    "{obj_path}"',
                ")",
                "",
                f'set(INFINI_OPS_NINETOOTHED_INCLUDE_DIRS "{output_dir}")',
                "",
            ]
        )
    )

    return [str(obj_path)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--arch", default="dav-c220-vec")
    args = parser.parse_args()
    generate(pathlib.Path(args.output_dir), arch=args.arch)


if __name__ == "__main__":
    main()
