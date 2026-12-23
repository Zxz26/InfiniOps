"""Mul NineToothed Triton AOT recipe (BLOCK=2048).

Formula:
  out = f32(lhs) * f32(rhs)
"""

import ninetoothed as nt
import ninetoothed.language as ntl

from triton_builder import KernelSpec


def mul_layout(lhs, rhs, out):
    return (lhs.tile((2048,)), rhs.tile((2048,)), out.tile((2048,)))


def mul_app(lhs, rhs, out):
    out = (lhs.to(ntl.float32) * rhs.to(ntl.float32)).to(out.dtype)


def kernel_specs(prefix: str, dtypes) -> list[KernelSpec]:
    """Return Mul KernelSpecs for all dtypes."""
    return [
        KernelSpec(
            name=f"{prefix}_mul_{suffix}",
            layout=mul_layout,
            application=mul_app,
            tensors=tuple(nt.Tensor(1, dtype=td, other=0) for _ in range(3)),
            block=2048,
            num_warps=4,
            const_strides={(0, 0): 1, (1, 0): 1, (2, 0): 1},
            aligned_inputs=(0, 1, 2),
            divisible_by={
                (0, "sizes", 0): 16,
                (1, "sizes", 0): 16,
                (2, "sizes", 0): 16,
            },
        )
        for td, suffix in dtypes
    ]
