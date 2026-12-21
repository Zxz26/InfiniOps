"""High-ROI elementwise recipes for MetaX C500 (Add, Gelu, SiluAndMul).

Input layouts and formulas:
  - broadcast_add: 2D lhs [rows, width] + rhs [rows, width] (stride 0 on dim 0)
                   -> out[r, c] = lhs[r, c] + rhs[c] (128-bit, BLOCK=2048, w4)
  - residual_add:  contiguous flat [total] -> out[i] = lhs[i] + rhs[i] (BLOCK=2048, w4)
  - gelu_none:     contiguous flat [total] -> 0.5 * x * (1 + erf(x / sqrt(2)))
  - gelu_tanh:     contiguous flat [total] -> x / (1 + exp(-2 * sqrt(2/pi) * (x + 0.044715*x^3)))
  - silu_and_mul:  2D gate/up [rows, hidden] (stride 2*hidden on dim 0)
                   -> out[r, c] = (gate / (1 + exp(-gate))) * up (128-bit, BLOCK=2048, w4)
"""

import ninetoothed as nt
from ninetoothed.backends.materializers import metax_aot
from ninetoothed.compiler import lower
import ninetoothed.language as ntl


def broadcast_add_layout(lhs, rhs, out):
    return lhs.tile((1, 2048)), rhs.tile((1, 2048)), out.tile((1, 2048))


def broadcast_add_app(lhs, rhs, out):
    out = lhs + rhs  # noqa: F841


def residual_add_layout(lhs, rhs, out):
    return lhs.tile((2048,)), rhs.tile((2048,)), out.tile((2048,))


def residual_add_app(lhs, rhs, out):
    out = lhs + rhs  # noqa: F841


def gelu_layout(src, out):
    return src.tile((2048,)), out.tile((2048,))


def gelu_none_app(src, out):
    val = src.to(ntl.float32)
    out = (val * 0.5) * (1.0 + ntl.erf(val * 0.7071067811865475))  # noqa: F841


def gelu_tanh_app(src, out):
    val = src.to(ntl.float32)
    inner = 0.7978845608028654 * (val + 0.044715 * val * val * val)
    out = val / (1.0 + ntl.exp(-2.0 * inner))  # noqa: F841


def silu_and_mul_layout(gate, up, out):
    return gate.tile((1, 2048)), up.tile((1, 2048)), out.tile((1, 2048))


def silu_and_mul_app(gate, up, out):
    g = gate.to(ntl.float32)
    out = (g / (1.0 + ntl.exp(-g))) * up.to(ntl.float32)  # noqa: F841


def emit(out_dir, dtypes):
    """Export BF16/FP16 Add (broadcast/residual), Gelu (none/tanh), and SiluAndMul."""
    exported = []

    for nt_dtype, suffix in dtypes:

        def vec1(dtype=nt_dtype):
            return nt.Tensor(1, dtype=dtype, other=0)

        def mat2(dtype=nt_dtype):
            return nt.Tensor(2, dtype=dtype, other=0)

        bc_name = f"nt_metax_add_broadcast_{suffix}"
        bc_artifact = lower(
            broadcast_add_layout,
            broadcast_add_app,
            [mat2(), mat2(), mat2()],
            backend="triton",
            kernel_name=bc_name,
            max_num_configs=1,
        )
        metax_aot.export_metax(
            bc_artifact,
            out_dir,
            block=2048,
            num_warps=4,
            num_stages=1,
            const_strides={(0, 1): 1, (1, 0): 0, (1, 1): 1, (2, 1): 1},
            aligned_inputs=(0, 1, 2),
            divisible_by={
                (0, "sizes", 1): 16,
                (0, "strides", 0): 16,
                (1, "sizes", 1): 16,
                (2, "sizes", 1): 16,
                (2, "strides", 0): 16,
            },
        )
        exported.append(bc_name)

        res_name = f"nt_metax_add_residual_{suffix}"
        res_artifact = lower(
            residual_add_layout,
            residual_add_app,
            [vec1(), vec1(), vec1()],
            backend="triton",
            kernel_name=res_name,
            max_num_configs=1,
        )
        metax_aot.export_metax(
            res_artifact,
            out_dir,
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
        exported.append(res_name)

        for mode, app_fn in (("none", gelu_none_app), ("tanh", gelu_tanh_app)):
            gelu_name = f"nt_metax_gelu_{mode}_{suffix}"
            gelu_artifact = lower(
                gelu_layout,
                app_fn,
                [vec1(), vec1()],
                backend="triton",
                kernel_name=gelu_name,
                max_num_configs=1,
            )
            metax_aot.export_metax(
                gelu_artifact,
                out_dir,
                block=2048,
                num_warps=4,
                num_stages=1,
                const_strides={(0, 0): 1, (1, 0): 1},
                aligned_inputs=(0, 1),
                divisible_by={(0, "sizes", 0): 16, (1, "sizes", 0): 16},
            )
            exported.append(gelu_name)

        silu_name = f"nt_metax_silu_and_mul_{suffix}"
        silu_artifact = lower(
            silu_and_mul_layout,
            silu_and_mul_app,
            [mat2(), mat2(), mat2()],
            backend="triton",
            kernel_name=silu_name,
            max_num_configs=1,
        )
        metax_aot.export_metax(
            silu_artifact,
            out_dir,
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
        exported.append(silu_name)

    return exported
