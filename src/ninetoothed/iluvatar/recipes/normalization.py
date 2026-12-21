"""LayerNorm recipe (4096-wide Wave64 reduction) for Iluvatar BI-V150."""

import ninetoothed as nt
from ninetoothed.backends.materializers import iluvatar_aot
from ninetoothed.compiler import lower
import ninetoothed.language as ntl


def layer_norm_layout(x, weight, bias, width, eps, out):
    return (
        x.tile((1, 4096)),
        weight.tile((1, 4096)),
        bias.tile((1, 4096)),
        width,
        eps,
        out.tile((1, 4096)),
    )


def layer_norm_app(x, weight, bias, width, eps, out):
    a = x.to(ntl.float32)
    avg = ntl.sum(a, axis=1) / width
    # Centered variance avoids catastrophic cancellation on near-constant rows.
    delta = a - avg[:, None]
    valid = ntl.arange(0, 4096) < width
    var = ntl.sum(ntl.where(valid, delta * delta, 0.0), axis=1) / width
    out = delta * ntl.rsqrt(var + eps)[:, None] * weight.to(ntl.float32) + bias.to(  # noqa: F841
        ntl.float32
    )


def emit(out_dir, dtypes):
    """Export BF16/FP16 LayerNorm kernels (num_warps=8)."""
    exported = []

    for nt_dtype, suffix in dtypes:
        name = f"nt_iluvatar_layer_{suffix}"
        specs = [
            nt.Tensor(2, dtype=nt_dtype, other=0),
            nt.Tensor(2, dtype=nt_dtype, other=0),
            nt.Tensor(2, dtype=nt_dtype, other=0),
            nt.Tensor(0, dtype=nt.int64),
            nt.Tensor(0, dtype=nt.float32),
            nt.Tensor(2, dtype=nt_dtype, other=0),
        ]
        artifact = lower(
            layer_norm_layout,
            layer_norm_app,
            specs,
            backend="triton",
            kernel_name=name,
            max_num_configs=1,
        )
        iluvatar_aot.export_iluvatar(
            artifact,
            out_dir,
            block=4096,
            num_warps=8,
            num_stages=1,
            const_strides={
                (0, 1): 1,
                (1, 0): 0,
                (1, 1): 1,
                (2, 0): 0,
                (2, 1): 1,
                (5, 1): 1,
            },
            aligned_inputs=(0, 1, 2, 5),
        )
        exported.append(name)
    return exported
