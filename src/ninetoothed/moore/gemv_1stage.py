"""Declarative MTT S4000 M=1 GEMV recipes (1-stage K<=4096 and split-K K<=65536).

Computes y[n] = alpha * sum_{k=0}^{K-1} a[k] * w[n, k] for M=1 BF16/FP16 GEMM:
- Uses `.squeeze(1)` on every tiled operand so the outer grid is strictly 1D (N),
  eliminating expensive 64-bit integer divisions (`sdiv i64`) on MTT S4000 while
  preserving 128-bit vectorized loads and full runtime K bounds checking.
- 1-stage (K <= 4096): single launch, BLOCK_K = 4096, zero scratch.
- 2-stage split-K (4096 < K <= 65536): S = ceil(K / 4096) <= 16 slices of <= 4096
  accumulated into FP32 scratch partial[N, S], followed by a 1-warp reduction.
"""

import ninetoothed as nt
import ninetoothed.language as ntl

from triton_builder import KernelSpec

BLOCK_K = 4096
MAX_SPLITS = 16


def _arrange_1stage(a, w, alpha, out):
    return (
        a.tile((1, BLOCK_K)).squeeze(1),
        w.tile((1, BLOCK_K)).squeeze(1),
        alpha,
        out.tile((1, 1)).squeeze(1),
    )


def _app_1stage(a, w, alpha, out):
    acc = ntl.sum(a.to(ntl.float32) * w.to(ntl.float32), axis=1) * alpha
    out = acc[:, None].to(out.dtype)


def _arrange_splitk_s1(a, w, partial):
    return (
        a.tile((1, BLOCK_K)).squeeze(1),
        w.tile((1, BLOCK_K)).squeeze(1),
        partial.tile((1, 1)).squeeze(1),
    )


def _app_splitk_s1(a, w, partial):
    acc = ntl.sum(a.to(ntl.float32) * w.to(ntl.float32), axis=1)
    partial = acc[:, None].to(partial.dtype)


def _arrange_splitk_s2(partial, alpha, out):
    return (
        partial.tile((1, MAX_SPLITS)).squeeze(1),
        alpha,
        out.tile((1, 1)).squeeze(1),
    )


def _app_splitk_s2(partial, alpha, out):
    acc = ntl.sum(partial, axis=1) * alpha
    out = acc[:, None].to(out.dtype)


def kernel_specs(prefix: str, dtypes) -> list[KernelSpec]:
    """Return Moore BF16/FP16 M=1 GEMV KernelSpecs (1-stage + split-K)."""
    s1_strides = {
        (0, 0): 0,
        (0, 1): 1,
        (1, 1): 1,
    }
    s1_divisible = {
        (0, "sizes", 1): 16,
        (1, "sizes", 1): 16,
        (1, "strides", 0): 16,
    }
    specs = []
    for nt_dtype, suffix in dtypes:
        specs.append(
            KernelSpec(
                name=f"{prefix}_gemv_1stage_{suffix}",
                layout=_arrange_1stage,
                application=_app_1stage,
                tensors=(
                    nt.Tensor(2, dtype=nt_dtype, other=0),
                    nt.Tensor(2, dtype=nt_dtype, other=0),
                    nt.Tensor(0, dtype=nt.float32),
                    nt.Tensor(2, dtype=nt_dtype),
                ),
                block=BLOCK_K,
                num_warps=2,
                num_stages=1,
                const_strides={**s1_strides, (3, 0): 1, (3, 1): 1},
                aligned_inputs=(0, 1),
                divisible_by=s1_divisible,
                extra_export_kwargs={"en_wmma": False},
            )
        )
        specs.append(
            KernelSpec(
                name=f"{prefix}_gemv_splitk_s1_{suffix}",
                layout=_arrange_splitk_s1,
                application=_app_splitk_s1,
                tensors=(
                    nt.Tensor(2, dtype=nt_dtype, other=0),
                    nt.Tensor(2, dtype=nt_dtype, other=0),
                    nt.Tensor(2, dtype=nt.float32),
                ),
                block=BLOCK_K,
                num_warps=2,
                num_stages=1,
                const_strides={**s1_strides, (2, 1): 1},
                aligned_inputs=(0, 1),
                divisible_by=s1_divisible,
                extra_export_kwargs={"en_wmma": False},
            )
        )
        specs.append(
            KernelSpec(
                name=f"{prefix}_gemv_splitk_s2_{suffix}",
                layout=_arrange_splitk_s2,
                application=_app_splitk_s2,
                tensors=(
                    nt.Tensor(2, dtype=nt.float32, other=0),
                    nt.Tensor(0, dtype=nt.float32),
                    nt.Tensor(2, dtype=nt_dtype),
                ),
                block=MAX_SPLITS,
                num_warps=1,
                num_stages=1,
                const_strides={(0, 1): 1, (2, 0): 1, (2, 1): 1},
                aligned_inputs=(),
                extra_export_kwargs={"en_wmma": False},
            )
        )
    return specs
