"""3D dynamic token-stride fused Q+K NeoX RotaryEmbedding recipe (head_dim=128)."""

import ninetoothed as nt
import ninetoothed.language as ntl

from triton_builder import KernelSpec


def rope_layout(
    first_half, second_half, cos_sin_cache, positions, num_heads, out_first, out_second
):
    def tile_head(tensor):
        tiled = tensor.tile((1, 1, 64))
        tiled.dtype = tiled.dtype.squeeze((0, 1))
        return tiled

    return (
        tile_head(first_half),
        tile_head(second_half),
        tile_head(cos_sin_cache),
        tile_head(positions),
        num_heads,
        tile_head(out_first),
        tile_head(out_second),
    )


def rope_app(
    first_half, second_half, cos_sin_cache, positions, num_heads, out_first, out_second
):
    token_idx = ntl.program_id(0) // num_heads
    position = ntl.load(positions.source.data_ptr() + token_idx)
    half_idx = ntl.arange(0, 64)
    cos_val = ntl.load(cos_sin_cache.source.data_ptr() + position * 128 + half_idx).to(
        ntl.float32
    )
    sin_val = ntl.load(
        cos_sin_cache.source.data_ptr() + position * 128 + half_idx + 64
    ).to(ntl.float32)
    x_first = first_half.to(ntl.float32)
    x_second = second_half.to(ntl.float32)
    out_first = (x_first * cos_val - x_second * sin_val).to(out_first.dtype)
    out_second = (x_second * cos_val + x_first * sin_val).to(out_second.dtype)


def kernel_specs(
    prefix: str,
    dtypes,
    *,
    name_stem: str = "rope_neox_128",
    num_warps: int = 1,
    num_stages: int = 1,
    shared_shape_symbols: bool = False,
    zero_aux_strides: bool = True,
    use_aligned_inputs: bool = True,
    constexpr_head_stride: bool = True,
    divisible_strides: bool = False,
    en_wmma: bool | None = None,
) -> list[KernelSpec]:
    """Return BF16/FP16 3D NeoX RoPE KernelSpecs."""
    const_strides = {(i, 2): 1 for i in (0, 1, 5, 6)}
    if zero_aux_strides:
        const_strides.update({(i, axis): 0 for i in (2, 3) for axis in range(3)})

    constexpr_params = (
        {(i, "strides", 1): 128 for i in (0, 1, 5, 6)}
        if constexpr_head_stride
        else None
    )
    divisible_by = (
        {(i, "strides", axis): 16 for i in (0, 1, 5, 6) for axis in (0, 1)}
        if divisible_strides
        else None
    )
    aligned_inputs = (0, 1, 2, 5, 6) if use_aligned_inputs else ()
    extra = {"en_wmma": en_wmma} if en_wmma is not None else None
    specs = []

    for nt_dtype, suffix in dtypes:
        if shared_shape_symbols:
            tokens_sym = nt.Tensor(1).shape[0]
            heads_sym = nt.Tensor(1).shape[0]

            def make_t3(dt, t=tokens_sym, h=heads_sym):
                return nt.Tensor(shape=(t, h, 64), dtype=dt, other=0)
        else:

            def make_t3(dt):
                return nt.Tensor(3, dtype=dt, other=0)

        specs.append(
            KernelSpec(
                name=f"{prefix}_{name_stem}_{suffix}",
                layout=rope_layout,
                application=rope_app,
                tensors=(
                    make_t3(nt_dtype),
                    make_t3(nt_dtype),
                    make_t3(nt_dtype),
                    make_t3(nt.int64),
                    nt.Tensor(0, dtype=nt.int64),
                    make_t3(nt_dtype),
                    make_t3(nt_dtype),
                ),
                block=64,
                num_warps=num_warps,
                num_stages=num_stages,
                const_strides=const_strides,
                aligned_inputs=aligned_inputs,
                divisible_by=divisible_by,
                constexpr_params=constexpr_params,
                extra_export_kwargs=extra,
            )
        )

    return specs
