"""In-place FusedAddRmsNorm NineToothed Triton AOT recipe (BLOCK=4096)."""

import ninetoothed as nt
import ninetoothed.language as ntl

from triton_builder import KernelSpec

BLOCK = 4096


def rms_layout(src, residual, weight, width, eps, out, summed):
    return (
        src.tile((1, BLOCK)),
        residual.tile((1, BLOCK)),
        weight.tile((1, BLOCK)),
        width,
        eps,
        out.tile((1, BLOCK)),
        summed.tile((1, BLOCK)),
    )


def rms_app(src, residual, weight, width, eps, out, summed):
    residual_sum = (src.to(ntl.float32) + residual.to(ntl.float32)).to(residual.dtype)
    values = residual_sum.to(ntl.float32)
    inv = ntl.rsqrt(ntl.sum(values * values, axis=1) / width + eps)
    out = (values * inv[:, None] * weight.to(ntl.float32)).to(out.dtype)
    summed = residual_sum.to(summed.dtype)


def kernel_specs(
    prefix: str,
    dtypes,
    *,
    num_warps: int = 4,
    num_stages: int = 1,
) -> list[KernelSpec]:
    """Return BF16/FP16 in-place FusedAddRmsNorm KernelSpecs."""
    const_strides = {
        (0, 1): 1,
        (1, 1): 1,
        (2, 0): 0,
        (2, 1): 1,
        (5, 1): 1,
        (6, 1): 1,
    }
    divisible_by = {
        (0, "sizes", 1): 16,
        (0, "strides", 0): 16,
        (1, "sizes", 1): 16,
        (1, "strides", 0): 16,
        (2, "sizes", 1): 16,
        (5, "sizes", 1): 16,
        (5, "strides", 0): 16,
        (6, "sizes", 1): 16,
        (6, "strides", 0): 16,
    }
    specs = []
    for nt_dtype, suffix in dtypes:

        def mat2(dt=nt_dtype):
            return nt.Tensor(2, dtype=dt, other=0)

        specs.append(
            KernelSpec(
                name=f"{prefix}_fused_add_rms_norm_{suffix}",
                layout=rms_layout,
                application=rms_app,
                tensors=(
                    mat2(),
                    mat2(),
                    mat2(),
                    nt.Tensor(0, dtype=nt.int64),
                    nt.Tensor(0, dtype=nt.float32),
                    mat2(),
                    mat2(),
                ),
                block=BLOCK,
                num_warps=num_warps,
                num_stages=num_stages,
                const_strides=const_strides,
                aligned_inputs=(0, 1, 2, 5, 6),
                divisible_by=divisible_by,
            )
        )
    return specs
