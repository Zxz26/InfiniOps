"""Declarative 6D zero-copy patch convolution NineToothed Triton AOT recipes.

Input layout and formula:
  - patch_input: [N, OH, OW, C, KH, KW] zero-copy view over NCHW input x
  - weight:      [C * KH * KW, OC] zero-copy transposed view over [OC, C, KH, KW]
  - out:         [N, OH, OW, OC] view writing directly into NCHW output
  - Y[oc, row] = sum_k W^T[oc, k] * Patch[k, row] (+ clamped 1D bias[oc])
"""

import ninetoothed as nt
import ninetoothed.language as ntl

from triton_builder import KernelSpec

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


def _make_patch_layouts(block_m: int, block_n: int, block_k: int):
    def _make_tiles(patch_input, weight, out):
        result = out.flatten(end_dim=3).permute((1, 0)).tile((block_m, block_n))
        patches = patch_input.flatten(end_dim=3).flatten(start_dim=1).permute((1, 0))

        weight_tiles = (
            weight.permute((1, 0))
            .tile((block_m, block_k))
            .tile((1, -1))
            .expand((-1, result.shape[1]))
        )
        weight_tiles.dtype = weight_tiles.dtype.squeeze(0)

        patch_tiles = (
            patches.tile((block_k, block_n)).tile((-1, 1)).expand((result.shape[0], -1))
        )
        patch_tiles.dtype = patch_tiles.dtype.squeeze(1)

        return patch_tiles, weight_tiles, result

    def patch_layout_bias(patch_input, weight, bias, out_channels, out):
        patch_tiles, weight_tiles, result = _make_tiles(patch_input, weight, out)
        return (
            patch_tiles,
            weight_tiles,
            bias.tile((block_m, block_n)),
            out_channels,
            result,
        )

    def patch_layout_plain(patch_input, weight, out):
        return _make_tiles(patch_input, weight, out)

    return patch_layout_bias, patch_layout_plain


def patch_conv_bias(patch_tiles, weight_tiles, bias, out_channels, out):
    acc = ntl.zeros(out.shape, dtype=ntl.float32)

    for k_idx in range(weight_tiles.shape[0]):
        acc += ntl.dot(weight_tiles[k_idx], patch_tiles[k_idx])

    safe_channel = ntl.minimum(bias.offsets(0), out_channels - 1)
    bias_vec = ntl.load(bias.source.data_ptr() + safe_channel).to(ntl.float32)
    out = acc + bias_vec[:, None]


def patch_conv_plain(patch_tiles, weight_tiles, out):
    acc = ntl.zeros(out.shape, dtype=ntl.float32)

    for k_idx in range(weight_tiles.shape[0]):
        acc += ntl.dot(weight_tiles[k_idx], patch_tiles[k_idx])

    out = acc


def kernel_specs(
    prefix: str,
    dtypes,
    *,
    block_m: int = 128,
    block_n: int = 64,
    block_k: int = 32,
    num_warps: int = 8,
    num_stages: int = 2,
    include_aligned_bias: bool = False,
    bias_name_stem: str = "conv_bias",
    en_wmma: bool | None = None,
) -> list[KernelSpec]:
    """Return BF16/FP16 6D patch convolution KernelSpecs."""
    patch_layout_bias, patch_layout_plain = _make_patch_layouts(
        block_m, block_n, block_k
    )
    bias_strides = {(0, 5): 1, (1, 0): 1, (2, 0): 1, (2, 1): 0, (4, 2): 1}
    plain_strides = {(0, 5): 1, (1, 0): 1, (2, 2): 1}
    extra = {"en_wmma": en_wmma} if en_wmma is not None else None
    specs = []

    for nt_dtype, suffix in dtypes:

        def make_spec(ndim, dt=nt_dtype):
            return nt.Tensor(ndim, dtype=dt, other=0)

        bias_tensors = (
            make_spec(6),
            make_spec(2),
            make_spec(2),
            nt.Tensor(0, dtype=nt.int64),
            make_spec(4),
        )
        bias_variants = [(bias_name_stem, None)]
        if include_aligned_bias:
            bias_variants.append(("conv_aligned", _CONV_ALIGNED_DIV))

        for stem, div_hints in bias_variants:
            specs.append(
                KernelSpec(
                    name=f"{prefix}_{stem}_{suffix}",
                    layout=patch_layout_bias,
                    application=patch_conv_bias,
                    tensors=bias_tensors,
                    block=256,
                    num_warps=num_warps,
                    num_stages=num_stages,
                    const_strides=bias_strides,
                    aligned_inputs=(0, 1, 2, 4),
                    divisible_by=div_hints,
                    extra_export_kwargs=extra,
                )
            )

        specs.append(
            KernelSpec(
                name=f"{prefix}_conv_plain_{suffix}",
                layout=patch_layout_plain,
                application=patch_conv_plain,
                tensors=(make_spec(6), make_spec(2), make_spec(4)),
                block=256,
                num_warps=num_warps,
                num_stages=num_stages,
                const_strides=plain_strides,
                aligned_inputs=(0, 1, 2),
                extra_export_kwargs=extra,
            )
        )

    return specs
