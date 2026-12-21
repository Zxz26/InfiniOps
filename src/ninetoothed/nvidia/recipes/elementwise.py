"""High-ROI elementwise recipes for NVIDIA CUDA (Broadcast/Residual Add, Gelu, SiluAndMul).

Input layouts and formulas:
  - broadcast_add: lhs [rows, width], rhs [width] -> out[r, c] = lhs[r, c] + rhs[c]
  - residual_add:  contiguous flat [total] -> out[i] = lhs[i] + rhs[i]
  - gelu_none:     contiguous flat [total] -> out[i] = 0.5 * x * (1 + erf(x / sqrt(2)))
  - silu_and_mul:  src [rows, 2 * width] -> out[r, c] = (gate / (1 + exp(-gate))) * up
"""

import ninetoothed as nt
import ninetoothed.language as ntl
from ninetoothed.backends.materializers import nvidia_aot
from ninetoothed.compiler import lower


def broadcast_add_layout(lhs, rhs, num_cols, out):
    return lhs.tile((1, 1024)), rhs.tile((1, 1024)), num_cols, out.tile((1, 1024))


def broadcast_add_app(lhs, rhs, num_cols, out):
    pid = ntl.program_id(0)
    tiles_per_row = (num_cols + 1023) // 1024
    row = pid // tiles_per_row
    col = (pid % tiles_per_row) * 1024 + ntl.arange(0, 1024)
    safe_col = ntl.minimum(col, num_cols - 1)
    lhs_val = ntl.load(lhs.source.data_ptr() + row * num_cols + safe_col)
    rhs_val = ntl.load(rhs.source.data_ptr() + safe_col)
    out = (lhs_val + rhs_val)[None, :]  # noqa: F841


def residual_add_layout(lhs, rhs, out):
    return lhs.tile((1024,)), rhs.tile((1024,)), out.tile((1024,))


def residual_add_app(lhs, rhs, out):
    out = lhs + rhs  # noqa: F841


def gelu_none_layout(src, out):
    return src.tile((2048,)), out.tile((2048,))


def gelu_none_app(src, out):
    val = src.to(ntl.float32)
    out = (val * 0.5) * (1.0 + ntl.erf(val * 0.7071067811865475))  # noqa: F841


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


def emit(out_dir, dtypes):
    """Export BF16/FP16 Broadcast Add, Residual Add, Gelu, and SiluAndMul kernels."""
    exported = []

    for nt_dtype, suffix in dtypes:

        def vec1(dtype=nt_dtype):
            return nt.Tensor(1, dtype=dtype, other=0)

        def mat2(dtype=nt_dtype):
            return nt.Tensor(2, dtype=dtype, other=0)

        bc_name = f"nt_nvidia_add_broadcast_{suffix}"
        bc_artifact = lower(
            broadcast_add_layout,
            broadcast_add_app,
            [mat2(), mat2(), nt.Tensor(0, dtype=nt.int64), mat2()],
            backend="triton",
            kernel_name=bc_name,
            max_num_configs=1,
        )
        nvidia_aot.export_nvidia(
            bc_artifact,
            out_dir,
            block=1024,
            num_warps=4,
            num_stages=1,
            const_strides={(0, 0): 0, (0, 1): 0, (1, 0): 0, (1, 1): 0, (3, 1): 1},
            aligned_inputs=(0, 1, 3),
            divisible_by={(3, "sizes", 1): 16, (3, "strides", 0): 16},
        )
        exported.append(bc_name)

        res_name = f"nt_nvidia_add_residual_{suffix}"
        res_artifact = lower(
            residual_add_layout,
            residual_add_app,
            [vec1(), vec1(), vec1()],
            backend="triton",
            kernel_name=res_name,
            max_num_configs=1,
        )
        nvidia_aot.export_nvidia(
            res_artifact,
            out_dir,
            block=1024,
            num_warps=8,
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

        gelu_name = f"nt_nvidia_gelu_none_{suffix}"
        gelu_artifact = lower(
            gelu_none_layout,
            gelu_none_app,
            [vec1(), vec1()],
            backend="triton",
            kernel_name=gelu_name,
            max_num_configs=1,
        )
        nvidia_aot.export_nvidia(
            gelu_artifact,
            out_dir,
            block=2048,
            num_warps=8,
            num_stages=1,
            const_strides={(0, 0): 1, (1, 0): 1},
            aligned_inputs=(0, 1),
            divisible_by={(0, "sizes", 0): 16, (1, "sizes", 0): 16},
        )
        exported.append(gelu_name)

        silu_name = f"nt_nvidia_silu_and_mul_{suffix}"
        silu_artifact = lower(
            silu_and_mul_layout,
            silu_and_mul_app,
            [mat2(), nt.Tensor(0, dtype=nt.int64), mat2()],
            backend="triton",
            kernel_name=silu_name,
            max_num_configs=1,
        )
        nvidia_aot.export_nvidia(
            silu_artifact,
            out_dir,
            block=2048,
            num_warps=8,
            num_stages=1,
            const_strides={(0, 0): 0, (0, 1): 0, (2, 1): 1},
            aligned_inputs=(0, 2),
            divisible_by={(2, "sizes", 1): 16, (2, "strides", 0): 16},
        )
        exported.append(silu_name)

    return exported
