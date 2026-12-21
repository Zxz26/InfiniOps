"""Elementwise recipes (broadcast Add and exact Gelu) for Iluvatar BI-V150."""

import ninetoothed as nt
from ninetoothed.backends.materializers import iluvatar_aot
from ninetoothed.compiler import lower
import ninetoothed.language as ntl


def flat_tiles(x, y, out):
    return (
        x.flatten().tile((2048,)),
        y.flatten().tile((2048,)),
        out.flatten().tile((2048,)),
    )


def add_app(x, y, out):
    out = x + y  # noqa: F841


def gelu_layout(x, out):
    return x.tile((1024,)), out.tile((1024,))


def gelu_app(x, out):
    a = x.to(ntl.float32)
    out = (a * 0.5) * (1.0 + ntl.erf(a * 0.7071067811865475))  # noqa: F841


def emit(out_dir, dtypes):
    """Export BF16/FP16 broadcast Add and Gelu kernels."""
    exported = []
    add_div = {
        (0, "sizes", 1): 16,
        (1, "sizes", 1): 16,
        (2, "sizes", 1): 16,
        (0, "strides", 0): 16,
        (2, "strides", 0): 16,
    }

    for nt_dtype, suffix in dtypes:
        add_name = f"nt_iluvatar_bias_aligned_{suffix}"
        add_specs = [nt.Tensor(2, dtype=nt_dtype, other=0) for _ in range(3)]
        add_art = lower(
            flat_tiles,
            add_app,
            add_specs,
            backend="triton",
            kernel_name=add_name,
            max_num_configs=1,
        )
        iluvatar_aot.export_iluvatar(
            add_art,
            out_dir,
            block=2048,
            const_strides={(0, 1): 1, (1, 0): 0, (1, 1): 1, (2, 1): 1},
            divisible_by=add_div,
            aligned_inputs=(0, 1, 2),
        )
        exported.append(add_name)

        gelu_name = f"nt_iluvatar_gelu_{suffix}"
        gelu_specs = [nt.Tensor(1, dtype=nt_dtype, other=0) for _ in range(2)]
        gelu_art = lower(
            gelu_layout,
            gelu_app,
            gelu_specs,
            backend="triton",
            kernel_name=gelu_name,
            max_num_configs=1,
        )
        iluvatar_aot.export_iluvatar(
            gelu_art,
            out_dir,
            block=1024,
            const_strides={(0, 0): 1, (1, 0): 1},
            aligned_inputs=(0, 1),
        )
        exported.append(gelu_name)

    return exported
