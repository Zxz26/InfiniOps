"""3D dynamic-stride single-launch NeoX RotaryEmbedding recipe for MTT S4000.

Layout:
  first_half, second_half : [tokens, total_heads, 64] strided views over packed QKV
  cos_sin_cache           : [max_pos, 128] contiguous (cos | sin) table
  positions               : [tokens] int64 token positions
Formula:
  out_first  = first * cos - second * sin
  out_second = second * cos + first * sin
"""

import ninetoothed as nt
from ninetoothed.backends.materializers import moore_aot
from ninetoothed.compiler import lower
import ninetoothed.language as ntl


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
    out_first = x_first * cos_val - x_second * sin_val  # noqa: F841
    out_second = x_second * cos_val + x_first * sin_val  # noqa: F841


def emit(out_dir, dtypes):
    """Export BF16/FP16 3D dynamic-stride NeoX RoPE kernels."""
    exported = []
    tokens_sym = nt.Tensor(1).shape[0]
    heads_sym = nt.Tensor(1).shape[0]

    for nt_dtype, suffix in dtypes:

        def make_t3(dt):
            return nt.Tensor(shape=(tokens_sym, heads_sym, 64), dtype=dt, other=0)

        specs = [
            make_t3(nt_dtype),
            make_t3(nt_dtype),
            make_t3(nt_dtype),
            make_t3(nt.int64),
            nt.Tensor(0, dtype=nt.int64),
            make_t3(nt_dtype),
            make_t3(nt_dtype),
        ]
        kernel_name = f"nt_moore_rope_neox128_{suffix}"
        artifact = lower(
            rope_layout,
            rope_app,
            specs,
            backend="triton",
            kernel_name=kernel_name,
            max_num_configs=1,
        )
        const_strides = {(i, 2): 1 for i in (0, 1, 5, 6)}
        const_strides.update({(i, axis): 0 for i in (2, 3) for axis in range(3)})
        moore_aot.export_moore(
            artifact,
            out_dir,
            block=64,
            num_warps=1,
            num_stages=1,
            const_strides=const_strides,
            aligned_inputs=(0, 1, 2, 5, 6),
            constexpr_params={(i, "strides", 1): 128 for i in (0, 1, 5, 6)},
        )
        exported.append(kernel_name)

    return exported
