"""FusedAddRmsNorm NineToothed Triton AOT recipe (width <= 8192).

Formula:
  residual_sum = cast(f32(x) + f32(r))
  out = f32(residual_sum) * rsqrt(mean(residual_sum^2) + eps) * f32(w)
"""

import ninetoothed as nt
import ninetoothed.language as ntl

from triton_builder import KernelSpec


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
    cols = ntl.arange(0, 8192)
    mask = (row < rows) & (cols < width)
    off = row * width + cols
    x = ntl.load(src.source.data_ptr() + off, mask, 0.0).to(ntl.float32)
    r = ntl.load(residual.source.data_ptr() + off, mask, 0.0).to(ntl.float32)
    w = ntl.load(weight.source.data_ptr() + cols, mask, 0.0).to(ntl.float32)
    res_low = (x + r).to(residual.dtype)
    ntl.store(residual.source.data_ptr() + off, res_low, mask)
    vals = ntl.where(mask, res_low.to(ntl.float32), 0.0)
    inv = ntl.rsqrt(ntl.sum(vals * vals, 0) / width.to(ntl.float32) + eps)
    y = vals * inv * w
    ntl.store(src.source.data_ptr() + off, y.to(src.dtype), mask)


def kernel_specs(prefix: str, dtypes) -> list[KernelSpec]:
    """Return FusedAddRmsNorm KernelSpecs for all dtypes."""
    s64 = nt.Tensor(0, dtype=nt.int64)
    sf32 = nt.Tensor(0, dtype=nt.float32)
    return [
        KernelSpec(
            name=f"{prefix}_fused_add_rms_norm_{suffix}",
            layout=fused_add_rms_layout,
            application=fused_add_rms_app,
            tensors=(
                nt.Tensor(1, dtype=td),
                nt.Tensor(1, dtype=td),
                nt.Tensor(1, dtype=td),
                s64,
                s64,
                sf32,
            ),
            num_warps=8,
            aligned_inputs=(0, 1, 2),
            divisible_by={4: 16},
        )
        for td, suffix in dtypes
    ]
