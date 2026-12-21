"""3D dynamic token-stride fused Q+K RotaryEmbedding recipes for MetaX C500.

Input layout and formula:
  - first_half, second_half: [tokens, heads, 64] views into Q (or adjacent Q+K)
  - cos_sin_cache:           [max_pos, 128] contiguous (cos[0..63], sin[64..127])
  - positions:               [tokens] contiguous int64
  - NeoX split-half rotation: (x, y) -> (x*cos - y*sin, y*cos + x*sin)
"""

import ninetoothed as nt
from ninetoothed.backends.materializers import metax_aot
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
    """Export BF16/FP16 3D dynamic token-stride NeoX RoPE kernels (head_dim=128, w1)."""
    exported = []

    for nt_dtype, suffix in dtypes:

        def tensor3(dtype=nt_dtype):
            return nt.Tensor(3, dtype=dtype, other=0)

        name = f"nt_metax_rope_neox_128_{suffix}"
        artifact = lower(
            rope_layout,
            rope_app,
            [
                tensor3(),
                tensor3(),
                tensor3(),
                nt.Tensor(3, dtype=nt.int64, other=0),
                nt.Tensor(0, dtype=nt.int64),
                tensor3(),
                tensor3(),
            ],
            backend="triton",
            kernel_name=name,
            max_num_configs=1,
        )
        metax_aot.export_metax(
            artifact,
            out_dir,
            block=64,
            num_warps=1,
            num_stages=1,
            const_strides={
                (0, 2): 1,
                (1, 2): 1,
                (2, 0): 0,
                (2, 1): 0,
                (2, 2): 0,
                (3, 0): 0,
                (3, 1): 0,
                (3, 2): 0,
                (5, 2): 1,
                (6, 2): 1,
            },
            aligned_inputs=(0, 1, 2, 5, 6),
            divisible_by={
                (0, "strides", 0): 16,
                (0, "strides", 1): 16,
                (1, "strides", 0): 16,
                (1, "strides", 1): 16,
                (5, "strides", 0): 16,
                (5, "strides", 1): 16,
                (6, "strides", 0): 16,
                (6, "strides", 1): 16,
            },
        )
        exported.append(name)

    return exported
