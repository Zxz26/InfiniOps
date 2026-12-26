"""Single-stage 128-bit coalesced GEMV and wide Skinny-GEMM for Hygon BW1000.

Input layout and formula (Y = alpha * A @ W^T, W stored row-major [N, K]):
  - gemv_wide_{bf16,fp16}: M == 1, K % 512 == 0, N >= 16384.
    1 CTA computes BN=8 output rows over BK=512 (num_warps=8, num_stages=1,
    1 row per wave64 for 1024-byte contiguous streaming loads) with FP32 FMA
    accumulation and zero ScratchPool overhead. Passes k_tiles = K / 512 so
    Triton proves 512-element row stride alignment.
  - skinny_wide_bf16: M in [2, 16], K % 256 == 0, BF16 wide non-64-aligned N.
    1 CTA computes BN=64 x BM=16 over BK=256 (num_warps=4, num_stages=1) via
    ntl.dot(w_tile, a_t) in FP32 with zero ScratchPool overhead.
"""

import ninetoothed as nt
import ninetoothed.language as ntl

from triton_builder import KernelSpec


def _make_tensor(shape, dtype):
    return nt.Tensor(shape=shape, dtype=dtype, other=0)


def _gemv_wide_layout(a, w, n_dim, k_tiles, alpha, out):
    def tiled(tensor):
        tiled_t = tensor.tile((1, 8, 16))
        tiled_t.dtype = tiled_t.dtype.squeeze(0)
        return tiled_t

    return tiled(a), tiled(w), n_dim, k_tiles, alpha, tiled(out)


def _gemv_wide_app(a, w, n_dim, k_tiles, alpha, out):
    pid = ntl.program_id(0)
    ns = pid * 8 + ntl.arange(0, 8)
    safe_ns = ntl.minimum(ns, n_dim - 1)
    ks = ntl.arange(0, 512)
    k_dim = k_tiles * 512

    acc = ntl.zeros((8, 512), dtype=ntl.float32)
    for tile_idx in range(0, k_tiles):
        k_offs = tile_idx * 512 + ks
        a_vec = ntl.load(a.source.data_ptr() + k_offs).to(ntl.float32)
        w_tile = ntl.load(
            w.source.data_ptr() + safe_ns[:, None] * k_dim + k_offs[None, :]
        ).to(ntl.float32)
        acc = acc + w_tile * a_vec[None, :]
    row_sum = ntl.sum(acc, 1)
    idx = ntl.arange(0, 16)
    origin = (idx[:, None] == 0) & (idx[None, :] == 0)
    scale_16 = ntl.sum(
        ntl.dot(
            ntl.where(origin, alpha, 0.0),
            ntl.where(origin, 1.0, 0.0),
        ),
        0,
    )
    out = (row_sum[:, None] * scale_16[None, :]).to(out.dtype)


def _skinny_wide_layout(a, w, m_dim, n_dim, k_tiles, alpha, out):
    def tiled(tensor):
        tiled_t = tensor.tile((1, 64, 16))
        tiled_t.dtype = tiled_t.dtype.squeeze(0)
        return tiled_t

    return tiled(a), tiled(w), m_dim, n_dim, k_tiles, alpha, tiled(out)


def _skinny_wide_app(a, w, m_dim, n_dim, k_tiles, alpha, out):
    pid = ntl.program_id(0)
    ms = ntl.arange(0, 16)
    m_mask = ms < m_dim
    safe_ms = ntl.minimum(ms, m_dim - 1)
    ns = pid * 64 + ntl.arange(0, 64)
    safe_ns = ntl.minimum(ns, n_dim - 1)
    ks = ntl.arange(0, 256)
    k_dim = k_tiles * 256

    acc = ntl.zeros((64, 16), dtype=ntl.float32)
    for tile_idx in range(0, k_tiles):
        k_offs = tile_idx * 256 + ks
        w_tile = ntl.load(
            w.source.data_ptr() + safe_ns[:, None] * k_dim + k_offs[None, :]
        )
        a_t = ntl.where(
            m_mask[None, :],
            ntl.load(
                a.source.data_ptr() + safe_ms[None, :] * k_dim + k_offs[:, None]
            ),
            0.0,
        ).to(a.dtype)
        acc = acc + ntl.dot(w_tile, a_t)
    out = (acc * alpha).to(out.dtype)


def kernel_specs(prefix: str, dtypes) -> list[KernelSpec]:
    """Return Hygon BW1000 single-stage wide GEMV and BF16 Skinny-GEMM specs."""
    c1_sym = nt.Tensor(1).shape[0]
    n_sym = nt.Tensor(1).shape[0]
    m_sym = nt.Tensor(1).shape[0]

    gemv_const = {
        (0, 0): 0,
        (0, 1): 0,
        (0, 2): 0,
        (1, 0): 0,
        (1, 1): 0,
        (1, 2): 0,
        (5, 0): 0,
        (5, 1): 1,
        (5, 2): 1,
    }
    skinny_const = {
        (0, 0): 0,
        (0, 1): 0,
        (0, 2): 0,
        (1, 0): 0,
        (1, 1): 0,
        (1, 2): 0,
        (6, 0): 0,
        (6, 1): 1,
    }

    specs = []
    for nt_dtype, suffix in dtypes:
        specs.append(
            KernelSpec(
                name=f"{prefix}_gemv_wide_{suffix}",
                layout=_gemv_wide_layout,
                application=_gemv_wide_app,
                tensors=(
                    _make_tensor((c1_sym, n_sym, c1_sym), nt_dtype),
                    _make_tensor((c1_sym, n_sym, c1_sym), nt_dtype),
                    _make_tensor((), nt.int64),
                    _make_tensor((), nt.int64),
                    _make_tensor((), nt.float32),
                    _make_tensor((c1_sym, n_sym, c1_sym), nt_dtype),
                ),
                block=512,
                num_warps=8,
                num_stages=1,
                const_strides=gemv_const,
                aligned_inputs=(0, 1, 5),
                constexpr_params={(0, "sizes", 0): 1, (0, "sizes", 2): 1},
            )
        )
        if suffix == "bf16":
            specs.append(
                KernelSpec(
                    name=f"{prefix}_skinny_wide_{suffix}",
                    layout=_skinny_wide_layout,
                    application=_skinny_wide_app,
                    tensors=(
                        _make_tensor((c1_sym, n_sym, m_sym), nt_dtype),
                        _make_tensor((c1_sym, n_sym, m_sym), nt_dtype),
                        _make_tensor((), nt.int64),
                        _make_tensor((), nt.int64),
                        _make_tensor((), nt.int64),
                        _make_tensor((), nt.float32),
                        _make_tensor((c1_sym, n_sym, m_sym), nt_dtype),
                    ),
                    block=256,
                    num_warps=4,
                    num_stages=1,
                    const_strides=skinny_const,
                    aligned_inputs=(0, 1, 6),
                    constexpr_params={(0, "sizes", 0): 1},
                )
            )
    return specs
