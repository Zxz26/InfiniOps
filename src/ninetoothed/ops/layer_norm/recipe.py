"""LayerNorm NineToothed Triton AOT recipe (4096-wide centered variance)."""

import ninetoothed as nt
import ninetoothed.language as ntl

from triton_builder import KernelSpec

BLOCK = 4096


def layer_norm_layout(src, weight, bias, width, eps, out):
    return (
        src.tile((1, BLOCK)),
        weight.tile((1, BLOCK)),
        bias.tile((1, BLOCK)),
        width,
        eps,
        out.tile((1, BLOCK)),
    )


def layer_norm_app(src, weight, bias, width, eps, out):
    values = src.to(ntl.float32)
    mean = ntl.sum(values, axis=1) / width
    delta = values - mean[:, None]
    valid = ntl.arange(0, 4096) < width
    var = ntl.sum(ntl.where(valid, delta * delta, 0.0), axis=1) / width
    out = (
        delta * ntl.rsqrt(var + eps)[:, None] * weight.to(ntl.float32)
        + bias.to(ntl.float32)
    ).to(out.dtype)


def kernel_specs(
    prefix: str,
    dtypes,
    *,
    name_stem: str = "layer_norm",
    num_warps: int = 4,
    num_stages: int = 1,
    use_divisible: bool = True,
) -> list[KernelSpec]:
    """Return BF16/FP16 LayerNorm KernelSpecs."""
    const_strides = {
        (0, 1): 1,
        (1, 0): 0,
        (1, 1): 1,
        (2, 0): 0,
        (2, 1): 1,
        (5, 1): 1,
    }
    divisible_by = (
        {
            (0, "sizes", 1): 16,
            (0, "strides", 0): 16,
            (1, "sizes", 1): 16,
            (2, "sizes", 1): 16,
            (5, "sizes", 1): 16,
            (5, "strides", 0): 16,
        }
        if use_divisible
        else None
    )
    specs = []
    for nt_dtype, suffix in dtypes:
        t2 = tuple(nt.Tensor(2, dtype=nt_dtype, other=0) for _ in range(4))
        specs.append(
            KernelSpec(
                name=f"{prefix}_{name_stem}_{suffix}",
                layout=layer_norm_layout,
                application=layer_norm_app,
                tensors=(
                    t2[0],
                    t2[1],
                    t2[2],
                    nt.Tensor(0, dtype=nt.int64),
                    nt.Tensor(0, dtype=nt.float32),
                    t2[3],
                ),
                block=BLOCK,
                num_warps=num_warps,
                num_stages=num_stages,
                const_strides=const_strides,
                aligned_inputs=(0, 1, 2, 5),
                divisible_by=divisible_by,
            )
        )
    return specs
