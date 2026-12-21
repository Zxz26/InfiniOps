"""Declarative 6D zero-copy patch convolution recipes for Iluvatar BI-V150.

Input layout and formula:
  - patch:  [N, OH, OW, C, KH, KW] zero-copy view over NCHW input x
  - weight: [C * KH * KW, OC] zero-copy transposed view over [OC, C, KH, KW]
  - out:    [N, OH, OW, OC] view writing directly into NCHW output
  - Y[oc, row] = sum_k W^T[oc, k] * Patch[k, row] (+ clamped 1D bias[oc])
"""

import ninetoothed as nt
from ninetoothed.backends.materializers import iluvatar_aot
from ninetoothed.compiler import lower
import ninetoothed.language as ntl

_CONV_ALIGNED_DIV = {
    (0, "sizes", 1): 16,
    (0, "sizes", 2): 16,
    (4, "sizes", 1): 16,
    (4, "sizes", 2): 16,
    (4, "sizes", 3): 16,
    (0, "strides", 0): 16,
    (0, "strides", 1): 16,
    (0, "strides", 3): 16,
    (0, "strides", 4): 16,
    (4, "strides", 0): 16,
    (4, "strides", 1): 16,
    (4, "strides", 3): 16,
}


def _make_patch_tiles(x, w, out):
    result = out.flatten(end_dim=3).permute((1, 0)).tile((64, 64))
    patch = x.flatten(end_dim=3).flatten(start_dim=1).permute((1, 0))

    weight_tiles = (
        w.permute((1, 0)).tile((64, 16)).tile((1, -1)).expand((-1, result.shape[1]))
    )
    weight_tiles.dtype = weight_tiles.dtype.squeeze(0)

    patch_tiles = patch.tile((16, 64)).tile((-1, 1)).expand((result.shape[0], -1))
    patch_tiles.dtype = patch_tiles.dtype.squeeze(1)

    return patch_tiles, weight_tiles, result


def patch_layout_bias(x, w, bias, oc, out):
    patch_tiles, weight_tiles, result = _make_patch_tiles(x, w, out)

    return patch_tiles, weight_tiles, bias.tile((64, 64)), oc, result


def patch_conv_bias(patch, weight, bias, oc, out):
    acc = ntl.zeros(out.shape, dtype=ntl.float32)

    for k_idx in range(weight.shape[0]):
        acc += ntl.dot(weight[k_idx], patch[k_idx])
    # Clamp 1D bias offsets so arbitrary `out_channels` cannot read past the bias.

    off = ntl.minimum(bias.offsets(0), oc - 1)
    out = acc + ntl.load(bias.source.data_ptr() + off).to(ntl.float32)[:, None]


def patch_layout_plain(x, w, out):
    return _make_patch_tiles(x, w, out)


def patch_conv_plain(patch, weight, out):
    acc = ntl.zeros(out.shape, dtype=ntl.float32)

    for k_idx in range(weight.shape[0]):
        acc += ntl.dot(weight[k_idx], patch[k_idx])

    out = acc


def emit(out_dir, dtypes):
    """Export BF16/FP16 bias, aligned-bias, and plain patch convolution kernels."""
    exported = []
    bias_strides = {(0, 5): 1, (1, 0): 1, (2, 0): 1, (2, 1): 0, (4, 2): 1}
    plain_strides = {(0, 5): 1, (1, 0): 1, (2, 2): 1}

    for nt_dtype, suffix in dtypes:
        make_spec = lambda ndim, d=nt_dtype: nt.Tensor(ndim, dtype=d, other=0)  # noqa: E731
        bias_specs = [
            make_spec(6),
            make_spec(2),
            make_spec(2),
            nt.Tensor(0, dtype=nt.int64),
            make_spec(4),
        ]

        for variant, div_hints in (("conv", None), ("conv_aligned", _CONV_ALIGNED_DIV)):
            name = f"nt_iluvatar_{variant}_{suffix}"
            artifact = lower(
                patch_layout_bias,
                patch_conv_bias,
                bias_specs,
                backend="triton",
                kernel_name=name,
                max_num_configs=1,
            )
            iluvatar_aot.export_iluvatar(
                artifact,
                out_dir,
                block=256,
                const_strides=bias_strides,
                divisible_by=div_hints,
                aligned_inputs=(0, 1, 2, 4),
            )
            exported.append(name)

        plain_name = f"nt_iluvatar_conv_plain_{suffix}"
        plain_specs = [make_spec(6), make_spec(2), make_spec(4)]
        plain_artifact = lower(
            patch_layout_plain,
            patch_conv_plain,
            plain_specs,
            backend="triton",
            kernel_name=plain_name,
            max_num_configs=1,
        )
        iluvatar_aot.export_iluvatar(
            plain_artifact,
            out_dir,
            block=256,
            const_strides=plain_strides,
            aligned_inputs=(0, 1, 2),
        )
        exported.append(plain_name)

    return exported
