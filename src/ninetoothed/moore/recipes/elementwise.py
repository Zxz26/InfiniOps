"""Elementwise recipes for MTT S4000 (Broadcast Add, Residual Add, SiluAndMul, Gelu)."""

import ninetoothed as nt
from ninetoothed.backends.materializers import moore_aot
from ninetoothed.compiler import lower
import ninetoothed.language as ntl


def broadcast_add_layout(lhs, rhs, num_cols, out):
    return lhs.tile((1, 2048)), rhs.tile((1, 2048)), num_cols, out.tile((1, 2048))


def broadcast_add_app(lhs, rhs, num_cols, out):
    pid = ntl.program_id(0)
    tiles_per_row = (num_cols + 2047) // 2048
    row = pid // tiles_per_row
    col = (pid % tiles_per_row) * 2048 + ntl.arange(0, 2048)
    safe_col = ntl.minimum(col, num_cols - 1)
    lhs_val = ntl.load(lhs.source.data_ptr() + row * num_cols + safe_col)
    rhs_val = ntl.load(rhs.source.data_ptr() + safe_col)
    out = (lhs_val + rhs_val)[None, :]  # noqa: F841


def residual_add_layout(lhs, rhs, out):
    return lhs.tile((4096,)), rhs.tile((4096,)), out.tile((4096,))


def residual_add_app(lhs, rhs, out):
    out = lhs + rhs  # noqa: F841


def silu_and_mul_layout(src, half_width, out):
    return src.tile((1, 2048)), half_width, out.tile((1, 2048))


def silu_and_mul_app(src, half_width, out):
    pid = ntl.program_id(0)
    tiles_per_row = (half_width + 2047) // 2048
    row = pid // tiles_per_row
    col = (pid % tiles_per_row) * 2048 + ntl.arange(0, 2048)
    safe_col = ntl.minimum(col, half_width - 1)
    row_base = src.source.data_ptr() + row * (2 * half_width)
    gate = ntl.load(row_base + safe_col).to(ntl.float32)
    up = ntl.load(row_base + half_width + safe_col).to(ntl.float32)
    out = ((gate / (1.0 + ntl.exp(-gate))) * up)[None, :]  # noqa: F841


def gelu_none_layout(src, out):
    return src.tile((2048,)), out.tile((2048,))


def gelu_none_app(src, out):
    val = src.to(ntl.float32)
    out = (val * 0.5) * (1.0 + ntl.erf(val * 0.7071067811865475))  # noqa: F841


def emit(out_dir, dtypes):
    """Export BF16/FP16 Broadcast Add, Residual Add, SiluAndMul, and Gelu kernels."""
    exported = []

    for nt_dtype, suffix in dtypes:

        def make_t1(dt=nt_dtype):
            return nt.Tensor(1, dtype=dt, other=0)

        def make_t2(dt=nt_dtype):
            return nt.Tensor(2, dtype=dt, other=0)

        bc_name = f"nt_moore_add_broadcast_{suffix}"
        bc_artifact = lower(
            broadcast_add_layout,
            broadcast_add_app,
            [make_t2(), make_t2(), nt.Tensor(0, dtype=nt.int64), make_t2()],
            backend="triton",
            kernel_name=bc_name,
            max_num_configs=1,
        )
        moore_aot.export_moore(
            bc_artifact,
            out_dir,
            block=2048,
            num_warps=1,
            num_stages=1,
            const_strides={(0, 0): 0, (0, 1): 0, (1, 0): 0, (1, 1): 0, (3, 1): 1},
            aligned_inputs=(0, 1, 3),
            divisible_by={(3, "sizes", 1): 16, (3, "strides", 0): 16},
        )
        exported.append(bc_name)

        res_name = f"nt_moore_add_residual_{suffix}"
        res_artifact = lower(
            residual_add_layout,
            residual_add_app,
            [make_t1(), make_t1(), make_t1()],
            backend="triton",
            kernel_name=res_name,
            max_num_configs=1,
        )
        moore_aot.export_moore(
            res_artifact,
            out_dir,
            block=4096,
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

        silu_name = f"nt_moore_silu_and_mul_{suffix}"
        silu_artifact = lower(
            silu_and_mul_layout,
            silu_and_mul_app,
            [make_t2(), nt.Tensor(0, dtype=nt.int64), make_t2()],
            backend="triton",
            kernel_name=silu_name,
            max_num_configs=1,
        )
        moore_aot.export_moore(
            silu_artifact,
            out_dir,
            block=2048,
            num_warps=1,
            num_stages=1,
            const_strides={(0, 0): 0, (0, 1): 0, (2, 1): 1},
            aligned_inputs=(0, 2),
            divisible_by={(2, "sizes", 1): 16, (2, "strides", 0): 16},
        )
        exported.append(silu_name)

        gelu_name = f"nt_moore_gelu_none_{suffix}"
        gelu_artifact = lower(
            gelu_none_layout,
            gelu_none_app,
            [make_t1(), make_t1()],
            backend="triton",
            kernel_name=gelu_name,
            max_num_configs=1,
        )
        moore_aot.export_moore(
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

    return exported
