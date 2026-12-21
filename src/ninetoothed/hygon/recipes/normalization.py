"""In-place FusedAddRmsNorm recipes for Hygon BW1000 (gfx936).

Input layout and formula:
  - src, residual: [rows, width] contiguous BF16/FP16 (2048 < width <= 4096)
  - weight:        [width] row-broadcast BF16/FP16
  - residual_sum = cast_to_dtype(float32(src) + float32(residual))
  - out          = float32(residual_sum) * rsqrt(mean(residual_sum^2) + eps) * float32(weight)
"""

import importlib.util
from pathlib import Path

import ninetoothed as nt
from ninetoothed.backends.materializers import hygon_aot
from ninetoothed.compiler import lower

BLOCK = 4096

_RMS_TEMPLATE = """
import ninetoothed.language as ntl


def rms_layout(src, residual, weight, width, eps, out, summed):
    return (
        src.tile((1, {block})),
        residual.tile((1, {block})),
        weight.tile((1, {block})),
        width,
        eps,
        out.tile((1, {block})),
        summed.tile((1, {block})),
    )


def rms_app(src, residual, weight, width, eps, out, summed):
    residual_sum = (src.to(ntl.float32) + residual.to(ntl.float32)).to(ntl.{ntl_dtype})
    values = residual_sum.to(ntl.float32)
    inv = ntl.rsqrt(ntl.sum(values * values, axis=1) / width + eps)
    out = values * inv[:, None] * weight.to(ntl.float32)
    summed = residual_sum
"""


def _materialize_recipe(out_dir: Path, name: str, source: str):
    path = out_dir / f"_{name}_recipe.py"
    path.write_text(source, encoding="utf-8")
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    return module


def emit(out_dir, dtypes):
    """Export BF16/FP16 in-place FusedAddRmsNorm kernels (BLOCK=4096, nw=4)."""
    out_path = Path(out_dir)
    exported = []

    for nt_dtype, suffix in dtypes:
        ntl_dtype = "bfloat16" if suffix == "bf16" else "float16"
        mod = _materialize_recipe(
            out_path,
            f"fused_add_rms_norm_{suffix}",
            _RMS_TEMPLATE.format(block=BLOCK, ntl_dtype=ntl_dtype),
        )

        def mat2(dtype=nt_dtype):
            return nt.Tensor(2, dtype=dtype, other=0)

        name = f"nt_hygon_fused_add_rms_norm_{suffix}"
        specs = [
            mat2(),
            mat2(),
            mat2(),
            nt.Tensor(0, dtype=nt.int64),
            nt.Tensor(0, dtype=nt.float32),
            mat2(),
            mat2(),
        ]
        artifact = lower(
            mod.rms_layout,
            mod.rms_app,
            specs,
            backend="triton",
            kernel_name=name,
            max_num_configs=1,
        )
        hygon_aot.export_hygon(
            artifact,
            out_path,
            block=BLOCK,
            num_warps=4,
            num_stages=1,
            const_strides={
                (0, 1): 1,
                (1, 1): 1,
                (2, 0): 0,
                (2, 1): 1,
                (5, 1): 1,
                (6, 1): 1,
            },
            aligned_inputs=(0, 1, 2, 5, 6),
            divisible_by={
                (0, "sizes", 1): 16,
                (0, "strides", 0): 16,
                (1, "sizes", 1): 16,
                (1, "strides", 0): 16,
                (2, "sizes", 1): 16,
                (5, "sizes", 1): 16,
                (5, "strides", 0): 16,
                (6, "sizes", 1): 16,
                (6, "strides", 0): 16,
            },
        )
        exported.append(name)

    return exported
