"""Single-stage zero-scratch FMA GEMV recipe for Iluvatar BI-V150.

Input layout and formula:
  - a:   [1, K] BF16/FP16 row-major (stride(-1) == 1)
  - w:   [N, K] BF16/FP16 contiguous along K (w_s0 % 16 == 0; corresponds to
         B[K, N] with strides [1, w_s0] when !trans_b, or B[N, K] row-major
         when trans_b)
  - out: [1, N] BF16/FP16 contiguous
  - Computes Y = alpha * (A @ W^T) in FP32 accumulation with 1 CTA per output
    row, BK=256, num_warps=2, num_stages=1, and direct 128-bit coalesced loads
    without Split-K scratch (544-724 GB/s on BI-V150).
"""

import ninetoothed as nt
import ninetoothed.language as ntl

from triton_builder import KernelSpec


def _t1(dtype):
    return nt.Tensor(1, dtype=dtype)


def _s64():
    return nt.Tensor(0, dtype=nt.int64)


def _sf32():
    return nt.Tensor(0, dtype=nt.float32)


def gemv_1row_layout(a, w, out, k_dim, w_s0, alpha):
    return (
        a.tile((1,)),
        w.tile((1,)),
        out.tile((1,)),
        k_dim,
        w_s0,
        alpha,
    )


def gemv_1row_app(a, w, out, k_dim, w_s0, alpha):
    row = ntl.program_id(0)
    ks = ntl.arange(0, 256)
    total_tiles = k_dim // 256
    acc = ntl.zeros((256,), dtype=ntl.float32)
    a_base = a.source.data_ptr()
    w_row = w.source.data_ptr() + row * w_s0
    for tile_idx in range(0, total_tiles):
        ko = tile_idx * 256 + ks
        a_vec = ntl.load(a_base + ko).to(ntl.float32)
        w_vec = ntl.load(w_row + ko).to(ntl.float32)
        acc = acc + w_vec * a_vec
    val = (ntl.sum(acc, 0) * alpha).to(out.dtype)
    ntl.store(out.source.data_ptr() + row, val)


def kernel_specs(prefix: str, dtypes) -> list[KernelSpec]:
    """Return BF16/FP16 single-stage GEMV KernelSpecs."""
    return [
        KernelSpec(
            name=f"{prefix}_gemv_1row_{suffix}",
            layout=gemv_1row_layout,
            application=gemv_1row_app,
            tensors=(
                _t1(nt_dtype),
                _t1(nt_dtype),
                _t1(nt_dtype),
                _s64(),
                _s64(),
                _sf32(),
            ),
            num_warps=2,
            num_stages=1,
            aligned_inputs=(0, 1, 2),
            divisible_by={3: 16, 4: 16},
        )
        for nt_dtype, suffix in dtypes
    ]
