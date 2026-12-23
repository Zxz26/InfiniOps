"""Normalization recipes for MetaX C500 (MACA).

Input layouts and formulas:
  - FusedAddRmsNorm (width <= 8192): residual_sum = cast(f32(x) + f32(r));
    out = f32(residual_sum) * rsqrt(mean(residual_sum^2) + eps) * f32(w).
  - RmsNorm (width <= 256 or <= 8192):
    out = f32(x) * rsqrt(mean(x^2) + eps) * f32(w).
"""

import importlib.util
from pathlib import Path

import ninetoothed as nt
from ninetoothed.backends.materializers import metax_aot
from ninetoothed.compiler import lower

_NORM_TEMPLATE = """
import ninetoothed.language as ntl


def fused_add_rms_layout(src, residual, weight, rows, width, eps):
    return (
        src.tile((1,)),
        residual.tile((1,)),
        weight.tile((1,)),
        rows,
        width,
        eps,
    )


def fused_add_rms_app(src, residual, weight, rows, width, eps):
    row = ntl.program_id(0)
    cols = ntl.arange(0, {block})
    mask = (row < rows) & (cols < width)
    off = row * width + cols
    x = ntl.load(src.source.data_ptr() + off, mask, 0.0).to(ntl.float32)
    r = ntl.load(residual.source.data_ptr() + off, mask, 0.0).to(ntl.float32)
    w = ntl.load(weight.source.data_ptr() + cols, mask, 0.0).to(ntl.float32)
    res_low = (x + r).to(ntl.{ntl_dtype})
    ntl.store(residual.source.data_ptr() + off, res_low, mask)
    vals = ntl.where(mask, res_low.to(ntl.float32), 0.0)
    inv = ntl.rsqrt(ntl.sum(vals * vals, 0) / width.to(ntl.float32) + eps)
    y = vals * inv * w
    ntl.store(src.source.data_ptr() + off, y.to(ntl.{ntl_dtype}), mask)


def rms_norm_layout(src, weight, out, rows, width, row_stride, out_stride, eps):
    return (
        src.tile((1,)),
        weight.tile((1,)),
        out.tile((1,)),
        rows,
        width,
        row_stride,
        out_stride,
        eps,
    )


def rms_norm_app(src, weight, out, rows, width, row_stride, out_stride, eps):
    row = ntl.program_id(0)
    cols = ntl.arange(0, {block})
    mask = (row < rows) & (cols < width)
    x = ntl.load(
        src.source.data_ptr() + row * row_stride + cols, mask, 0.0
    ).to(ntl.float32)
    w = ntl.load(weight.source.data_ptr() + cols, mask, 0.0).to(ntl.float32)
    vals = ntl.where(mask, x, 0.0)
    inv = ntl.rsqrt(ntl.sum(vals * vals, 0) / width.to(ntl.float32) + eps)
    y = vals * inv * w
    ntl.store(
        out.source.data_ptr() + row * out_stride + cols,
        y.to(ntl.{ntl_dtype}),
        mask,
    )
"""


def _materialize(out_dir: Path, name: str, source: str):
    path = out_dir / f"_{name}_recipe.py"
    path.write_text(source, encoding="utf-8")
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def emit(out_dir, dtypes):
    """Export BF16/FP16 FusedAddRmsNorm (8192) and RmsNorm (256 / 8192) kernels."""
    out_path = Path(out_dir)
    exported = []

    for nt_dtype, suffix in dtypes:
        ntl_dtype = "bfloat16" if suffix == "bf16" else "float16"
        t1 = nt.Tensor(1, dtype=nt_dtype)
        s64 = nt.Tensor(0, dtype=nt.int64)
        sf32 = nt.Tensor(0, dtype=nt.float32)

        mod8k = _materialize(
            out_path,
            f"norm8k_{suffix}",
            _NORM_TEMPLATE.format(block=8192, ntl_dtype=ntl_dtype),
        )
        far_name = f"nt_metax_fused_add_rms_norm_{suffix}"
        far_art = lower(
            mod8k.fused_add_rms_layout,
            mod8k.fused_add_rms_app,
            [t1, t1, t1, s64, s64, sf32],
            backend="triton",
            kernel_name=far_name,
            max_num_configs=1,
        )
        metax_aot.export_metax(
            far_art,
            out_path,
            block=256,
            num_warps=8,
            num_stages=1,
            aligned_inputs=(0, 1, 2),
            divisible_by={4: 16},
        )
        exported.append(far_name)

        rms8k_name = f"nt_metax_rms_norm_8192_{suffix}"
        rms8k_art = lower(
            mod8k.rms_norm_layout,
            mod8k.rms_norm_app,
            [t1, t1, t1, s64, s64, s64, s64, sf32],
            backend="triton",
            kernel_name=rms8k_name,
            max_num_configs=1,
        )
        metax_aot.export_metax(
            rms8k_art,
            out_path,
            block=256,
            num_warps=8,
            num_stages=1,
            aligned_inputs=(0, 1, 2),
            divisible_by={4: 16, 5: 16, 6: 16},
        )
        exported.append(rms8k_name)

        mod256 = _materialize(
            out_path,
            f"norm256_{suffix}",
            _NORM_TEMPLATE.format(block=256, ntl_dtype=ntl_dtype),
        )
        rms256_name = f"nt_metax_rms_norm_256_{suffix}"
        rms256_art = lower(
            mod256.rms_norm_layout,
            mod256.rms_norm_app,
            [t1, t1, t1, s64, s64, s64, s64, sf32],
            backend="triton",
            kernel_name=rms256_name,
            max_num_configs=1,
        )
        metax_aot.export_metax(
            rms256_art,
            out_path,
            block=256,
            num_warps=1,
            num_stages=1,
            aligned_inputs=(0, 1, 2),
            divisible_by={4: 16, 5: 16, 6: 16},
        )
        exported.append(rms256_name)

    return exported
