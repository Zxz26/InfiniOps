"""Declarative 6D zero-copy patch convolution recipes for MTT S4000.

Layout:
  patch_input : [N, OH, OW, C, KH, KW] strided view over NCHW input
  weight      : [C * KH * KW, OC] transposed view over OIHW filter
  bias        : [OC, N * OH * OW] broadcast view (clamped 1D load)
  out         : [N, OH, OW, OC] strided view over NCHW output
Formula:
  out[n, oc, oh, ow] = sum_{c,kh,kw} W[oc,c,kh,kw] * X[n,c,oh*kh+kh_i,ow*kw+kw_i] + bias[oc]
"""

import ninetoothed as nt
from ninetoothed.backends.materializers import moore_aot
from ninetoothed.compiler import lower
import ninetoothed.language as ntl

BLOCK_M = 128
BLOCK_N = 64
BLOCK_K = 32


def _make_patch_tiles(patch_input, weight, out):
    result = out.flatten(end_dim=3).permute((1, 0)).tile((BLOCK_M, BLOCK_N))
    patches = patch_input.flatten(end_dim=3).flatten(start_dim=1).permute((1, 0))

    weight_tiles = (
        weight.permute((1, 0))
        .tile((BLOCK_M, BLOCK_K))
        .tile((1, -1))
        .expand((-1, result.shape[1]))
    )
    weight_tiles.dtype = weight_tiles.dtype.squeeze(0)

    patch_tiles = (
        patches.tile((BLOCK_K, BLOCK_N))
        .tile((-1, 1))
        .expand((result.shape[0], -1))
    )
    patch_tiles.dtype = patch_tiles.dtype.squeeze(1)
    return patch_tiles, weight_tiles, result


def patch_layout_bias(patch_input, weight, bias, out_channels, out):
    patch_tiles, weight_tiles, result = _make_patch_tiles(patch_input, weight, out)
    return (
        patch_tiles,
        weight_tiles,
        bias.tile((BLOCK_M, BLOCK_N)),
        out_channels,
        result,
    )


def patch_conv_bias(patch_tiles, weight_tiles, bias, out_channels, out):
    acc = ntl.zeros(out.shape, dtype=ntl.float32)
    for k_idx in range(weight_tiles.shape[0]):
        acc += ntl.dot(weight_tiles[k_idx], patch_tiles[k_idx])
    # Clamp 1D bias offsets so arbitrary out_channels never read past bias.
    safe_channel = ntl.minimum(bias.offsets(0), out_channels - 1)
    bias_vec = ntl.load(bias.source.data_ptr() + safe_channel).to(ntl.float32)
    out = acc + bias_vec[:, None]


def patch_layout_plain(patch_input, weight, out):
    return _make_patch_tiles(patch_input, weight, out)


def patch_conv_plain(patch_tiles, weight_tiles, out):
    acc = ntl.zeros(out.shape, dtype=ntl.float32)
    for k_idx in range(weight_tiles.shape[0]):
        acc += ntl.dot(weight_tiles[k_idx], patch_tiles[k_idx])
    out = acc


def emit(out_dir, dtypes):
    """Export BF16/FP16 bias and plain 6D patch convolution kernels."""
    exported = []
    for nt_dtype, suffix in dtypes:
        def make_spec(ndim, dt=nt_dtype):
            return nt.Tensor(ndim, dtype=dt, other=0)

        bias_name = f"nt_moore_conv_bias_{suffix}"
        bias_specs = [
            make_spec(6),
            make_spec(2),
            make_spec(2),
            nt.Tensor(0, dtype=nt.int64),
            make_spec(4),
        ]
        bias_artifact = lower(
            patch_layout_bias,
            patch_conv_bias,
            bias_specs,
            backend="triton",
            kernel_name=bias_name,
            max_num_configs=1,
        )
        moore_aot.export_moore(
            bias_artifact,
            out_dir,
            num_warps=4,
            num_stages=2,
            const_strides={(0, 5): 1, (1, 0): 1, (2, 0): 1, (2, 1): 0, (4, 2): 1},
            aligned_inputs=(0, 1, 2, 4),
            en_wmma=True,
        )
        exported.append(bias_name)

        plain_name = f"nt_moore_conv_plain_{suffix}"
        plain_specs = [make_spec(6), make_spec(2), make_spec(4)]
        plain_artifact = lower(
            patch_layout_plain,
            patch_conv_plain,
            plain_specs,
            backend="triton",
            kernel_name=plain_name,
            max_num_configs=1,
        )
        moore_aot.export_moore(
            plain_artifact,
            out_dir,
            num_warps=4,
            num_stages=2,
            const_strides={(0, 5): 1, (1, 0): 1, (2, 2): 1},
            aligned_inputs=(0, 1, 2),
            en_wmma=True,
        )
        exported.append(plain_name)

    return exported
