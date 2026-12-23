"""Silu NineToothed Triton AOT recipe (BLOCK=2048).

Formula:
  out = f32(x) / (1 + exp(-f32(x)))
"""

import ninetoothed as nt
import ninetoothed.language as ntl

from triton_builder import KernelSpec


def silu_layout(src, out):
    return (src.tile((2048,)), out.tile((2048,)))


def silu_app(src, out):
    x = src.to(ntl.float32)
    out = (x / (1.0 + ntl.exp(-x))).to(out.dtype)


def kernel_specs(prefix: str, dtypes) -> list[KernelSpec]:
    """Return Silu KernelSpecs for all dtypes."""
    return [
        KernelSpec(
            name=f"{prefix}_silu_{suffix}",
            layout=silu_layout,
            application=silu_app,
            tensors=tuple(nt.Tensor(1, dtype=td, other=0) for _ in range(2)),
            block=2048,
            num_warps=4,
            const_strides={(0, 0): 1, (1, 0): 1},
            aligned_inputs=(0, 1),
            divisible_by={(0, "sizes", 0): 16, (1, "sizes", 0): 16},
        )
        for td, suffix in dtypes
    ]
