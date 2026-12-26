"""Deterministic two-stage Split-K Skinny-GEMM / GEMV (M in [1, 16]).

Input layout and formula:
  - a:       [M, K] BF16/FP16 row-major (a_s0 % 16 == 0, stride(-1) == 1)
  - w:       [N, K] BF16/FP16 contiguous along K (w_s0 % 16 == 0; corresponds to
             B[K, N] with strides [1, w_s0] when !trans_b, or B[N, K] row-major
             when trans_b)
  - out:     [M, N] BF16/FP16 row-major (y_s0 % 16 == 0, stride(-1) == 1)
  - Computes Y = alpha * (A @ W^T) in FP32 via two deterministic stages:
      Stage 1: Split-K (S in {4, 8}) writes FP32 partial[S, M, N] to ScratchPool
               (zero atomicAdd).
               - M == 1: vectorized 128-bit coalesced FMA GEMV (BN=16, BK=128).
               - M in [2, 16]: compact tl.dot Skinny-GEMM (BM=16, BN=64, BK=64).
      Stage 2: FP32 reduction across splits, scale by alpha, cast to out.dtype.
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


def gemv_splitk_layout(a, w, partial, n_dim, k_dim, w_s0):
    return (
        a.tile((1,)),
        w.tile((1,)),
        partial.tile((1,)),
        n_dim,
        k_dim,
        w_s0,
    )


def _gemv_splitk_body(
    a,
    w,
    partial,
    n_dim,
    k_dim,
    w_s0,
    num_splits,
    num_splits_minus_1,
):
    pid = ntl.program_id(0)
    split = pid % num_splits
    n_blk = pid // num_splits

    ns = n_blk * 16 + ntl.arange(0, 16)
    n_mask = ns < n_dim
    ks = ntl.arange(0, 128)

    num_k_tiles = (k_dim + 127) // 128
    tiles_per_split = (num_k_tiles + num_splits_minus_1) // num_splits
    t_beg = split * tiles_per_split
    t_end = ntl.minimum(num_k_tiles, t_beg + tiles_per_split)

    acc = ntl.zeros((16,), dtype=ntl.float32)
    for t_idx in range(t_beg, t_end):
        k_off = t_idx * 128 + ks
        k_mask = k_off < k_dim
        a_vec = ntl.load(a.source.data_ptr() + k_off, k_mask, 0.0).to(ntl.float32)
        w_tile = ntl.load(
            w.source.data_ptr() + ns[:, None] * w_s0 + k_off[None, :],
            n_mask[:, None] & k_mask[None, :],
            0.0,
        ).to(ntl.float32)
        acc = acc + ntl.sum(w_tile * a_vec[None, :], 1)

    ntl.store(
        partial.source.data_ptr() + split * n_dim + ns,
        acc,
        n_mask,
    )


def gemv_splitk_s4(a, w, partial, n_dim, k_dim, w_s0):
    _gemv_splitk_body(a, w, partial, n_dim, k_dim, w_s0, 4, 3)


def gemv_splitk_s8(a, w, partial, n_dim, k_dim, w_s0):
    _gemv_splitk_body(a, w, partial, n_dim, k_dim, w_s0, 8, 7)


def skinny_gemm_splitk_layout(a, w, partial, m_dim, n_dim, k_dim, a_s0, w_s0):
    return (
        a.tile((1,)),
        w.tile((1,)),
        partial.tile((1,)),
        m_dim,
        n_dim,
        k_dim,
        a_s0,
        w_s0,
    )


def _skinny_gemm_splitk_body(
    a,
    w,
    partial,
    m_dim,
    n_dim,
    k_dim,
    a_s0,
    w_s0,
    num_splits,
    num_splits_minus_1,
):
    pid = ntl.program_id(0)
    split = pid % num_splits
    n_blk = pid // num_splits

    ms = ntl.arange(0, 16)
    m_mask = ms < m_dim
    ns = n_blk * 64 + ntl.arange(0, 64)
    n_mask = ns < n_dim
    ks = ntl.arange(0, 64)

    num_k_tiles = (k_dim + 63) // 64
    tiles_per_split = (num_k_tiles + num_splits_minus_1) // num_splits
    t_beg = split * tiles_per_split
    t_end = ntl.minimum(num_k_tiles, t_beg + tiles_per_split)

    acc = ntl.zeros((16, 64), dtype=ntl.float32)
    for t_idx in range(t_beg, t_end):
        k_off = t_idx * 64 + ks
        k_mask = k_off < k_dim
        a_tile = ntl.load(
            a.source.data_ptr() + ms[:, None] * a_s0 + k_off[None, :],
            m_mask[:, None] & k_mask[None, :],
            0.0,
        )
        w_tile_t = ntl.load(
            w.source.data_ptr() + ns[None, :] * w_s0 + k_off[:, None],
            k_mask[:, None] & n_mask[None, :],
            0.0,
        )
        acc = acc + ntl.dot(a_tile, w_tile_t)

    partial_base = split * m_dim * n_dim
    ntl.store(
        partial.source.data_ptr() + partial_base + ms[:, None] * n_dim + ns[None, :],
        acc,
        m_mask[:, None] & n_mask[None, :],
    )


def skinny_gemm_splitk_s4(a, w, partial, m_dim, n_dim, k_dim, a_s0, w_s0):
    _skinny_gemm_splitk_body(a, w, partial, m_dim, n_dim, k_dim, a_s0, w_s0, 4, 3)


def skinny_gemm_splitk_s8(a, w, partial, m_dim, n_dim, k_dim, a_s0, w_s0):
    _skinny_gemm_splitk_body(a, w, partial, m_dim, n_dim, k_dim, a_s0, w_s0, 8, 7)


def gemm_reduce_layout(partial, out, m_dim, n_dim, y_s0, alpha):
    return (
        partial.tile((1,)),
        out.tile((1,)),
        m_dim,
        n_dim,
        y_s0,
        alpha,
    )


def _gemm_reduce_body(partial, out, m_dim, n_dim, y_s0, alpha, num_splits):
    pid = ntl.program_id(0)
    n_blocks = (n_dim + 255) // 256
    n_blk = pid % n_blocks
    row = pid // n_blocks

    cols = n_blk * 256 + ntl.arange(0, 256)
    mask = (row < m_dim) & (cols < n_dim)
    plane = m_dim * n_dim

    acc = ntl.zeros((256,), dtype=ntl.float32)
    for sp in range(0, num_splits):
        acc = acc + ntl.load(
            partial.source.data_ptr() + sp * plane + row * n_dim + cols,
            mask,
            0.0,
        )

    out_vec = (acc * alpha).to(out.dtype)
    ntl.store(
        out.source.data_ptr() + row * y_s0 + cols,
        out_vec,
        mask,
    )


def gemm_reduce_s4(partial, out, m_dim, n_dim, y_s0, alpha):
    _gemm_reduce_body(partial, out, m_dim, n_dim, y_s0, alpha, 4)


def gemm_reduce_s8(partial, out, m_dim, n_dim, y_s0, alpha):
    _gemm_reduce_body(partial, out, m_dim, n_dim, y_s0, alpha, 8)


_GEMV_APPS = {
    4: gemv_splitk_s4,
    8: gemv_splitk_s8,
}

_SKINNY_APPS = {
    4: skinny_gemm_splitk_s4,
    8: skinny_gemm_splitk_s8,
}

_REDUCE_APPS = {
    4: gemm_reduce_s4,
    8: gemm_reduce_s8,
}


def kernel_specs(prefix: str, dtypes) -> list[KernelSpec]:
    """Return BF16/FP16 Split-K (S=4 & S=8) GEMV, Skinny-GEMM, and reduce specs."""
    specs = []
    for num_splits in (4, 8):
        gemv_app = _GEMV_APPS[num_splits]
        skinny_app = _SKINNY_APPS[num_splits]
        reduce_app = _REDUCE_APPS[num_splits]
        for nt_dtype, suffix in dtypes:
            specs.append(
                KernelSpec(
                    name=f"{prefix}_gemv_splitk_s{num_splits}_{suffix}",
                    layout=gemv_splitk_layout,
                    application=gemv_app,
                    tensors=(
                        _t1(nt_dtype),
                        _t1(nt_dtype),
                        _t1(nt.float32),
                        _s64(),
                        _s64(),
                        _s64(),
                    ),
                    num_warps=4,
                    num_stages=1,
                    aligned_inputs=(0, 1, 2),
                    divisible_by={3: 16, 4: 16, 5: 16},
                )
            )
            specs.append(
                KernelSpec(
                    name=f"{prefix}_skinny_gemm_splitk_s{num_splits}_{suffix}",
                    layout=skinny_gemm_splitk_layout,
                    application=skinny_app,
                    tensors=(
                        _t1(nt_dtype),
                        _t1(nt_dtype),
                        _t1(nt.float32),
                        *(_s64() for _ in range(5)),
                    ),
                    num_warps=4,
                    num_stages=1,
                    aligned_inputs=(0, 1, 2),
                    divisible_by={4: 16, 5: 16, 6: 16, 7: 16},
                )
            )
            specs.append(
                KernelSpec(
                    name=f"{prefix}_gemm_reduce_s{num_splits}_{suffix}",
                    layout=gemm_reduce_layout,
                    application=reduce_app,
                    tensors=(
                        _t1(nt.float32),
                        _t1(nt_dtype),
                        _s64(),
                        _s64(),
                        _s64(),
                        _sf32(),
                    ),
                    num_warps=4,
                    num_stages=1,
                    aligned_inputs=(0, 1),
                    divisible_by={3: 16, 4: 16},
                )
            )
    return specs
