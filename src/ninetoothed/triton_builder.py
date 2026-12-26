"""Shared SHA-256 cached single-TU builder for Triton AOT GPU backends."""

from dataclasses import dataclass
import hashlib
import importlib.metadata
import importlib.util
import json
from pathlib import Path
import shutil
import sys

import ninetoothed as nt
from ninetoothed.compiler import lower

NINETOOTHED_ROOT = Path(__file__).resolve().parent
OPS_ROOT = NINETOOTHED_ROOT / "ops"

if str(NINETOOTHED_ROOT) not in sys.path:
    sys.path.insert(0, str(NINETOOTHED_ROOT))

DEFAULT_DTYPES = (
    (nt.bfloat16, "bf16"),
    (nt.float16, "fp16"),
)


@dataclass(frozen=True)
class KernelSpec:
    """Target-neutral description of one lowered NineToothed Triton kernel."""

    name: str
    layout: object
    application: object
    tensors: tuple
    block: int = 256
    num_warps: int = 4
    num_stages: int = 1
    const_strides: dict | None = None
    aligned_inputs: tuple = ()
    divisible_by: dict | None = None
    constexpr_params: dict | None = None


def load_op_recipe(op_name: str):
    """Load `src/ninetoothed/ops/<op_name>/recipe.py` as a Python module."""
    recipe_path = OPS_ROOT / op_name / "recipe.py"
    module_name = f"_infiniops_nt_recipe_{op_name}"
    spec = importlib.util.spec_from_file_location(module_name, recipe_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module, recipe_path


def collect_kernel_specs(op_names, prefix: str, dtypes=DEFAULT_DTYPES):
    """Collect deduplicated KernelSpec entries and watched recipe paths."""
    specs = []
    seen = set()
    watched = []

    for op_name in op_names:
        module, recipe_path = load_op_recipe(op_name)
        watched.append(recipe_path)
        for spec in module.kernel_specs(prefix, dtypes):
            if spec.name in seen:
                continue
            seen.add(spec.name)
            specs.append(spec)

    return specs, watched


def _source_fingerprint(aot_module, watched_paths):
    """Compute a SHA-256 fingerprint across recipes, builder, and toolchain."""
    import triton

    aot_py = Path(aot_module.__file__).resolve()
    aot_dir = aot_py.parent
    hasher = hashlib.sha256()
    files = [
        Path(__file__).resolve(),
        NINETOOTHED_ROOT / "scratch_pool.hpp",
        aot_py,
        aot_py.with_suffix(".hpp"),
        aot_dir / "_triton_aot.py",
        aot_dir / "_triton_aot.hpp",
        *sorted(set(watched_paths)),
    ]

    for path in files:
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


def _emit_wrappers(
    out_dir: Path,
    platform: str,
    aot_module,
    kernel_names: list[str],
    scratch_backend_cpp: str | None,
):
    """Copy AOT headers and emit `<platform>_kernels.{hpp,cpp}`."""
    aot_dir = Path(aot_module.__file__).resolve().parent
    shutil.copy2(aot_dir / "_triton_aot.hpp", out_dir / "_triton_aot.hpp")
    shutil.copy2(aot_dir / f"{platform}_aot.hpp", out_dir / f"{platform}_aot.hpp")

    guard = f"INFINI_OPS_NINETOOTHED_{platform.upper()}_KERNELS_HPP_"
    decls = "\n".join(
        f"void {name}(const View* views, uint64_t grid, void* stream);"
        for name in kernel_names
    )
    scratch_decl = (
        f"void* {platform}_scratch(void* stream, std::size_t needed_bytes);\n\n"
        if scratch_backend_cpp
        else ""
    )
    hpp = (
        f"#ifndef {guard}\n"
        f"#define {guard}\n\n"
        "#include <cstddef>\n"
        "#include <cstdint>\n\n"
        '#include "_triton_aot.hpp"\n\n'
        f"namespace ninetoothed::{platform} {{\n\n"
        "using View = triton_aot::View;\n\n"
        f"{scratch_decl}"
        f"{decls}\n\n"
        f"}}  // namespace ninetoothed::{platform}\n\n"
        f"#endif  // {guard}\n"
    )
    (out_dir / f"{platform}_kernels.hpp").write_text(hpp, encoding="utf-8")

    includes = "\n".join(f'#include "{name}.inc"' for name in kernel_names)
    scratch_include = (
        '#include "ninetoothed/scratch_pool.hpp"\n\n' if scratch_backend_cpp else ""
    )
    scratch_def = (
        f"{scratch_backend_cpp.strip()}\n\n"
        f"void* {platform}_scratch(void* stream, std::size_t needed_bytes) {{\n"
        "  static ::infini::ops::ninetoothed::ScratchPool<ScratchBackend> pool;\n"
        "  return pool.get(stream, needed_bytes);\n"
        "}\n\n"
        if scratch_backend_cpp
        else ""
    )
    cpp = (
        f'#include "{platform}_aot.hpp"\n\n'
        "#include <cstddef>\n\n"
        f"{scratch_include}"
        f"namespace ninetoothed::{platform} {{\n\n"
        f"{scratch_def}"
        f"{includes}\n\n"
        f"}}  // namespace ninetoothed::{platform}\n"
    )
    (out_dir / f"{platform}_kernels.cpp").write_text(cpp, encoding="utf-8")


def build_platform(
    out_dir: Path,
    *,
    platform: str,
    aot_module,
    exporter,
    op_names,
    build_script: Path,
    scratch_backend_cpp: str | None = None,
    dtypes=DEFAULT_DTYPES,
    extra_export_kwargs=None,
    kernel_overrides: dict[str, dict] | None = None,
    spec_transform=None,
    extra_watched=(),
):
    """Build or reuse cached Triton AOT kernels and single-TU wrappers."""
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    prefix = f"nt_{platform}"
    specs, recipe_paths = collect_kernel_specs(op_names, prefix, dtypes)
    if spec_transform is not None:
        specs = spec_transform(specs, prefix, dtypes)
    watched = [
        Path(build_script).resolve(),
        *(Path(p).resolve() for p in extra_watched),
        *recipe_paths,
    ]

    stamp_path = out_dir / f".{platform}_nt_stamp.json"
    fingerprint = _source_fingerprint(aot_module, watched)

    if stamp_path.exists():
        cached = json.loads(stamp_path.read_text(encoding="utf-8"))
        names = cached.get("kernels", [])
        if (
            cached.get("fingerprint") == fingerprint
            and names
            and (out_dir / "_triton_aot.hpp").exists()
            and (out_dir / f"{platform}_aot.hpp").exists()
            and (out_dir / f"{platform}_kernels.hpp").exists()
            and (out_dir / f"{platform}_kernels.cpp").exists()
            and all((out_dir / f"{name}.inc").exists() for name in names)
        ):
            return names

    export_defaults = dict(extra_export_kwargs or {})
    overrides_map = dict(kernel_overrides or {})
    kernel_names = []

    for spec in specs:
        stem = spec.name.removeprefix(f"{prefix}_")
        override = overrides_map.get(spec.name) or overrides_map.get(stem) or {}
        export_kwargs = dict(export_defaults)
        if "extra_export_kwargs" in override:
            export_kwargs.update(override["extra_export_kwargs"])

        artifact = lower(
            spec.layout,
            spec.application,
            list(spec.tensors),
            backend="triton",
            kernel_name=spec.name,
            max_num_configs=1,
        )
        exporter(
            artifact,
            out_dir,
            block=override.get("block", spec.block),
            num_warps=override.get("num_warps", spec.num_warps),
            num_stages=override.get("num_stages", spec.num_stages),
            const_strides=override.get("const_strides", spec.const_strides),
            aligned_inputs=override.get("aligned_inputs", spec.aligned_inputs),
            divisible_by=override.get("divisible_by", spec.divisible_by),
            constexpr_params=override.get("constexpr_params", spec.constexpr_params),
            **export_kwargs,
        )
        kernel_names.append(spec.name)

    _emit_wrappers(out_dir, platform, aot_module, kernel_names, scratch_backend_cpp)
    stamp_path.write_text(
        json.dumps({"fingerprint": fingerprint, "kernels": kernel_names}, indent=2),
        encoding="utf-8",
    )
    return kernel_names
