"""Elementwise recipes for MetaX C500 (MACA).

Input layouts and formulas (16B-aligned, 16-element divisible):
  - SiluAndMul: out = silu(f32(gate)) * f32(up)
  - Silu:       out = f32(x) / (1 + exp(-f32(x)))
  - Mul:        out = f32(a) * f32(b)
"""

from pathlib import Path

import ninetoothed as nt
from ninetoothed.backends.materializers import metax_aot
from ninetoothed.compiler import lower
import ninetoothed.language as ntl


def silu_and_mul_layout(gate, up, out):
    return (gate.tile((1, 2048)), up.tile((1, 2048)), out.tile((1, 2048)))


def silu_and_mul_app(gate, up, out):
    g = gate.to(ntl.float32)
    out = (g / (1.0 + ntl.exp(-g))) * up.to(ntl.float32)  # noqa: F841


def silu_layout(src, out):
    return (src.tile((2048,)), out.tile((2048,)))


def silu_app(src, out):
    x = src.to(ntl.float32)
    out = x / (1.0 + ntl.exp(-x))  # noqa: F841


def mul_layout(lhs, rhs, out):
    return (lhs.tile((2048,)), rhs.tile((2048,)), out.tile((2048,)))


def mul_app(lhs, rhs, out):
    out = lhs.to(ntl.float32) * rhs.to(ntl.float32)  # noqa: F841


def emit(out_dir, dtypes):
    """Export BF16/FP16 SiluAndMul, Silu, and Mul kernels (BLOCK=2048, w4)."""
    out_path = Path(out_dir)
    exported = []

    for nt_dtype, suffix in dtypes:
        vec1 = lambda: nt.Tensor(1, dtype=nt_dtype, other=0)  # noqa: E731
        mat2 = lambda: nt.Tensor(2, dtype=nt_dtype, other=0)  # noqa: E731

        sm_name = f"nt_metax_silu_and_mul_{suffix}"
        sm_art = lower(
            silu_and_mul_layout,
            silu_and_mul_app,
            [mat2(), mat2(), mat2()],
            backend="triton",
            kernel_name=sm_name,
            max_num_configs=1,
        )
        metax_aot.export_metax(
            sm_art,
            out_path,
            block=2048,
            num_warps=4,
            num_stages=1,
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
        exported.append(sm_name)

        silu_name = f"nt_metax_silu_{suffix}"
        silu_art = lower(
            silu_layout,
            silu_app,
            [vec1(), vec1()],
            backend="triton",
            kernel_name=silu_name,
            max_num_configs=1,
        )
        metax_aot.export_metax(
            silu_art,
            out_path,
            block=2048,
            num_warps=4,
            num_stages=1,
            const_strides={(0, 0): 1, (1, 0): 1},
            aligned_inputs=(0, 1),
            divisible_by={(0, "sizes", 0): 16, (1, "sizes", 0): 16},
        )
        exported.append(silu_name)

        mul_name = f"nt_metax_mul_{suffix}"
        mul_art = lower(
            mul_layout,
            mul_app,
            [vec1(), vec1(), vec1()],
            backend="triton",
            kernel_name=mul_name,
            max_num_configs=1,
        )
        metax_aot.export_metax(
            mul_art,
            out_path,
            block=2048,
            num_warps=4,
            num_stages=1,
            const_strides={(0, 0): 1, (1, 0): 1, (2, 0): 1},
            aligned_inputs=(0, 1, 2),
            divisible_by={
                (0, "sizes", 0): 16,
                (1, "sizes", 0): 16,
                (2, "sizes", 0): 16,
            },
        )
        exported.append(mul_name)

    return exported
