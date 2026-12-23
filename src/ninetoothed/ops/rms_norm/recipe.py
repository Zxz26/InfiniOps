"""RmsNorm NineToothed Triton AOT recipes (width <= 256 and width <= 8192).

Formula:
  out = f32(x) * rsqrt(mean(x^2) + eps) * f32(w)
"""

import ninetoothed as nt
import ninetoothed.language as ntl

from triton_builder import KernelSpec


def _cols_256():
    return ntl.arange(0, 256)


def _cols_8192():
    return ntl.arange(0, 8192)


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


def _make_rms_norm_app(cols_fn):
    def rms_norm_app(src, weight, out, rows, width, row_stride, out_stride, eps):
        row = ntl.program_id(0)
        cols = cols_fn()
        mask = (row < rows) & (cols < width)
        x = ntl.load(src.source.data_ptr() + row * row_stride + cols, mask, 0.0).to(
            ntl.float32
        )
        w = ntl.load(weight.source.data_ptr() + cols, mask, 0.0).to(ntl.float32)
        vals = ntl.where(mask, x, 0.0)
        inv = ntl.rsqrt(ntl.sum(vals * vals, 0) / width.to(ntl.float32) + eps)
        y = vals * inv * w
        ntl.store(
            out.source.data_ptr() + row * out_stride + cols,
            y.to(out.dtype),
            mask,
        )

    return rms_norm_app


_VARIANTS = (
    (8192, _cols_8192, 8),
    (256, _cols_256, 1),
)


def kernel_specs(prefix: str, dtypes) -> list[KernelSpec]:
    """Return RmsNorm (8192 and 256) KernelSpecs for all dtypes."""
    s64 = nt.Tensor(0, dtype=nt.int64)
    sf32 = nt.Tensor(0, dtype=nt.float32)
    specs = []

    for td, suffix in dtypes:
        tensors = (
            nt.Tensor(1, dtype=td),
            nt.Tensor(1, dtype=td),
            nt.Tensor(1, dtype=td),
            s64,
            s64,
            s64,
            s64,
            sf32,
        )
        for width_cap, cols_fn, num_warps in _VARIANTS:
            specs.append(
                KernelSpec(
                    name=f"{prefix}_rms_norm_{width_cap}_{suffix}",
                    layout=rms_norm_layout,
                    application=_make_rms_norm_app(cols_fn),
                    tensors=tensors,
                    num_warps=num_warps,
                    aligned_inputs=(0, 1, 2),
                    divisible_by={4: 16, 5: 16, 6: 16},
                )
            )

    return specs
