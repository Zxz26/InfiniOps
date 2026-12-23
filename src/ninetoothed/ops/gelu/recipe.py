"""Exact (erf) and tanh-approximate Gelu NineToothed Triton AOT recipes."""

import ninetoothed as nt
import ninetoothed.language as ntl

from triton_builder import KernelSpec


def _make_gelu_layout(block: int):
    def gelu_layout(src, out):
        return src.tile((block,)), out.tile((block,))

    return gelu_layout


def gelu_none_app(src, out):
    val = src.to(ntl.float32)
    out = ((val * 0.5) * (1.0 + ntl.erf(val * 0.7071067811865475))).to(out.dtype)


def gelu_tanh_app(src, out):
    val = src.to(ntl.float32)
    inner = 0.7978845608028654 * (val + 0.044715 * val * val * val)
    out = (val / (1.0 + ntl.exp(-2.0 * inner))).to(out.dtype)


def kernel_specs(
    prefix: str,
    dtypes,
    *,
    block: int = 2048,
    num_warps: int = 4,
    num_stages: int = 1,
    include_tanh: bool = False,
    none_name_stem: str = "gelu_none",
    use_divisible: bool = True,
    en_wmma: bool | None = None,
) -> list[KernelSpec]:
    """Return BF16/FP16 Gelu KernelSpecs."""
    layout = _make_gelu_layout(block)
    extra = {"en_wmma": en_wmma} if en_wmma is not None else None
    div_hints = {(0, "sizes", 0): 16, (1, "sizes", 0): 16} if use_divisible else None
    modes = [(none_name_stem, gelu_none_app)]
    if include_tanh:
        modes.append(("gelu_tanh", gelu_tanh_app))

    specs = []
    for nt_dtype, suffix in dtypes:
        tensors = tuple(nt.Tensor(1, dtype=nt_dtype, other=0) for _ in range(2))
        for stem, app_fn in modes:
            specs.append(
                KernelSpec(
                    name=f"{prefix}_{stem}_{suffix}",
                    layout=layout,
                    application=app_fn,
                    tensors=tensors,
                    block=block,
                    num_warps=num_warps,
                    num_stages=num_stages,
                    const_strides={(0, 0): 1, (1, 0): 1},
                    aligned_inputs=(0, 1),
                    divisible_by=div_hints,
                    extra_export_kwargs=extra,
                )
            )
    return specs
