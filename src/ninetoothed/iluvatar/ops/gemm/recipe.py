"""Declarative row-reduction GEMV recipe for Iluvatar BI-V150.

Targets decode-phase `M == 1` projections with long K (`K % 256 == 0`,
BF16/FP16 inputs/outputs, FP32 accumulation): 1 CTA per output row,
`BK = 256`, `num_warps = 2`, `num_stages = 1`.
"""

import ninetoothed as nt
import ninetoothed.language as ntl

from triton_builder import KernelSpec


def _make_tensor(shape, dtype):
    return nt.Tensor(shape=shape, dtype=dtype, other=0)


def _gemv_1row_layout(a, w, alpha, out):
    return (
        a.tile((1, 256)).tile((1, -1)),
        w.tile((1, 256)).tile((1, -1)),
        alpha,
        out.tile((1, 1)),
    )


def _gemv_1row_app(a, w, alpha, out):
    acc = ntl.zeros((1, 256), dtype=ntl.float32)
    for i in range(0, w.shape[1]):
        acc += w[0, i].to(ntl.float32) * a[0, i].to(ntl.float32)
    out = (ntl.sum(acc, axis=1)[:, None] * alpha).to(out.dtype)


def kernel_specs(prefix: str, dtypes) -> list[KernelSpec]:
    """Return BF16/FP16 declarative GEMV KernelSpecs."""
    n_sym = nt.Tensor(1).shape[0]
    k_sym = nt.Tensor(1).shape[0]
    c1_sym = nt.Tensor(1).shape[0]

    gemv_const = {(0, 0): 0, (0, 1): 1, (1, 1): 1, (3, 0): 1, (3, 1): 1}
    gemv_div = {
        (0, "sizes", 1): 16,
        (1, "sizes", 1): 16,
        (1, "strides", 0): 16,
    }
    gemv_constexpr = {(3, "sizes", 1): 1}

    specs = []
    for nt_dtype, suffix in dtypes:
        specs.append(
            KernelSpec(
                name=f"{prefix}_gemv_1row_{suffix}",
                layout=_gemv_1row_layout,
                application=_gemv_1row_app,
                tensors=(
                    _make_tensor((n_sym, k_sym), nt_dtype),
                    _make_tensor((n_sym, k_sym), nt_dtype),
                    _make_tensor((), nt.float32),
                    _make_tensor((n_sym, c1_sym), nt_dtype),
                ),
                block=256,
                num_warps=2,
                num_stages=1,
                const_strides=gemv_const,
                aligned_inputs=(0, 1, 3),
                divisible_by=gemv_div,
                constexpr_params=gemv_constexpr,
            )
        )
    return specs
