"""SiluAndMul NineToothed Triton AOT recipe (BLOCK=2048).

Formula:
  out = (f32(gate) / (1 + exp(-f32(gate)))) * f32(up)
"""

import ninetoothed as nt
import ninetoothed.language as ntl

from triton_builder import KernelSpec


def silu_and_mul_layout(gate, up, out):
    return (gate.tile((1, 2048)), up.tile((1, 2048)), out.tile((1, 2048)))


def silu_and_mul_app(gate, up, out):
    g = gate.to(ntl.float32)
    out = ((g / (1.0 + ntl.exp(-g))) * up.to(ntl.float32)).to(out.dtype)


def kernel_specs(prefix: str, dtypes) -> list[KernelSpec]:
    """Return SiluAndMul KernelSpecs for all dtypes."""
    return [
        KernelSpec(
            name=f"{prefix}_silu_and_mul_{suffix}",
            layout=silu_and_mul_layout,
            application=silu_and_mul_app,
            tensors=tuple(nt.Tensor(2, dtype=td, other=0) for _ in range(3)),
            block=2048,
            num_warps=4,
            const_strides={(0, 1): 1, (1, 1): 1, (2, 1): 1},
            aligned_inputs=(0, 1, 2),
            divisible_by={
                (0, "sizes", 1): 16,
                (0, "strides", 0): 16,
                (1, "sizes", 1): 16,
                (1, "strides", 0): 16,
                (2, "sizes", 1): 16,
                (2, "strides", 0): 16,
            },
        )
        for td, suffix in dtypes
    ]
