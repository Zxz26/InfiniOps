"""Two-stage deterministic Split-K skinny GEMM/GEMV NineToothed Triton AOT recipes.

Targets decode-phase narrow projections (M in [1, 16], K >= 2048, K % 64 == 0,
N % 64 == 0) with BF16/FP16 inputs/outputs and full FP32 accumulation:
  - Stage 1: Computes Y_part[s, m, n] = sum_{k in split s} W[n, k] * A[m, k]
    into a platform RAII ScratchPool FP32 buffer using `ntl.dot(w_tile, a_t)`
    so weight loads are stride-1 along K (128-bit coalesced).
  - Stage 2: Deterministically reduces Y_part across s in [0, SPLIT_K) in FP32,
    scales by `alpha`, and stores BF16/FP16 output Y[m, n] with zero atomics.
"""

import ninetoothed as nt
import ninetoothed.language as ntl

from triton_builder import KernelSpec


def _make_tensor(shape, dtype):
    return nt.Tensor(shape=shape, dtype=dtype, other=0)


def _make_stage1_layout(block_n: int):
    def stage1_layout(a, w, m_dim, k_dim, n_dim, part):
        def tiled(tensor):
            tiled_t = tensor.tile((1, block_n, 16))
            tiled_t.dtype = tiled_t.dtype.squeeze(0)
            return tiled_t

        return tiled(a), tiled(w), m_dim, k_dim, n_dim, tiled(part)

    return stage1_layout


def _stage1_body(
    a,
    w,
    m_dim,
    k_dim,
    n_dim,
    part,
    block_n,
    split_k,
    split_k_minus_1,
):
    pid = ntl.program_id(0)
    num_n_blocks = n_dim // block_n
    split = pid // num_n_blocks
    n_block = pid % num_n_blocks

    rows = ntl.arange(0, 16)
    row_valid = rows < m_dim
    safe_rows = ntl.minimum(rows, m_dim - 1)
    ns = n_block * block_n + ntl.arange(0, block_n)
    ks = ntl.arange(0, 64)

    total_tiles = k_dim // 64
    tiles_per_split = (total_tiles + split_k_minus_1) // split_k
    start_tile = split * tiles_per_split
    end_tile = ntl.minimum(start_tile + tiles_per_split, total_tiles)

    acc = ntl.zeros((block_n, 16), dtype=ntl.float32)
    for tile_idx in range(start_tile, end_tile):
        k_offs = tile_idx * 64 + ks
        w_tile = ntl.load(w.source.data_ptr() + ns[:, None] * k_dim + k_offs[None, :])
        a_t = ntl.where(
            row_valid[None, :],
            ntl.load(
                a.source.data_ptr() + safe_rows[None, :] * k_dim + k_offs[:, None]
            ),
            0.0,
        ).to(a.dtype)
        acc = acc + ntl.dot(w_tile, a_t)
    part = acc.to(part.dtype)


def _stage1_bn32_s4(a, w, m_dim, k_dim, n_dim, part):
    _stage1_body(a, w, m_dim, k_dim, n_dim, part, 32, 4, 3)


def _stage1_bn32_s8(a, w, m_dim, k_dim, n_dim, part):
    _stage1_body(a, w, m_dim, k_dim, n_dim, part, 32, 8, 7)


def _stage1_bn64_s4(a, w, m_dim, k_dim, n_dim, part):
    _stage1_body(a, w, m_dim, k_dim, n_dim, part, 64, 4, 3)


def _stage1_bn64_s8(a, w, m_dim, k_dim, n_dim, part):
    _stage1_body(a, w, m_dim, k_dim, n_dim, part, 64, 8, 7)


_STAGE1_APPS = {
    (32, 4): _stage1_bn32_s4,
    (32, 8): _stage1_bn32_s8,
    (64, 4): _stage1_bn64_s4,
    (64, 8): _stage1_bn64_s8,
}


def _reduce_layout(part, total, alpha, out):
    return part.tile((64,)), total, alpha, out.tile((64,))


def _reduce_body(part, total, alpha, out, split_k):
    pid = ntl.program_id(0)
    offs = pid * 64 + ntl.arange(0, 64)
    acc = ntl.zeros((64,), dtype=ntl.float32)
    for split in range(0, split_k):
        acc = acc + ntl.load(part.source.data_ptr() + split * total + offs)
    out = (acc * alpha).to(out.dtype)


def _reduce_s4(part, total, alpha, out):
    _reduce_body(part, total, alpha, out, 4)


def _reduce_s8(part, total, alpha, out):
    _reduce_body(part, total, alpha, out, 8)


_REDUCE_APPS = {
    4: _reduce_s4,
    8: _reduce_s8,
}


def kernel_specs(
    prefix: str,
    dtypes,
    *,
    block_n: int = 64,
    split_configs: tuple[tuple[int, int], ...] = ((4, 4), (8, 4)),
    num_stages: int = 2,
    reduce_warps: int = 1,
    reduce_stages: int = 1,
    stage1_extra_export_kwargs: dict | None = None,
    stage2_extra_export_kwargs: dict | None = None,
) -> list[KernelSpec]:
    """Return BF16/FP16 two-stage Split-K skinny GEMM/GEMV KernelSpecs."""
    if block_n not in (32, 64):
        raise ValueError(f"Unsupported gemm block_n: {block_n}")

    stage1_layout = _make_stage1_layout(block_n)
    stage1_const = {(i, axis): 0 for i in (0, 1) for axis in range(3)}
    stage1_const[(5, 1)] = 1
    stage1_extra = dict(stage1_extra_export_kwargs or {})

    reduce_const = {(0, 0): 0, (3, 0): 1}
    reduce_div = {(3, "sizes", 0): 16}
    stage2_extra = dict(stage2_extra_export_kwargs or {})

    split_sym = nt.Tensor(1).shape[0]
    n_sym = nt.Tensor(1).shape[0]
    m_sym = nt.Tensor(1).shape[0]
    total_sym = nt.Tensor(1).shape[0]

    specs = []
    for split_k, warps in split_configs:
        stage1_app = _STAGE1_APPS[(block_n, split_k)]
        reduce_app = _REDUCE_APPS[split_k]
        for nt_dtype, suffix in dtypes:
            specs.append(
                KernelSpec(
                    name=f"{prefix}_gemm_split_s{split_k}_{suffix}",
                    layout=stage1_layout,
                    application=stage1_app,
                    tensors=(
                        _make_tensor((split_sym, n_sym, m_sym), nt_dtype),
                        _make_tensor((split_sym, n_sym, m_sym), nt_dtype),
                        _make_tensor((), nt.int64),
                        _make_tensor((), nt.int64),
                        _make_tensor((), nt.int64),
                        _make_tensor((split_sym, n_sym, m_sym), nt.float32),
                    ),
                    block=64,
                    num_warps=warps,
                    num_stages=num_stages,
                    const_strides=stage1_const,
                    aligned_inputs=(0, 1, 5),
                    extra_export_kwargs=stage1_extra,
                )
            )
            specs.append(
                KernelSpec(
                    name=f"{prefix}_gemm_reduce_s{split_k}_{suffix}",
                    layout=_reduce_layout,
                    application=reduce_app,
                    tensors=(
                        _make_tensor((total_sym,), nt.float32),
                        _make_tensor((), nt.int64),
                        _make_tensor((), nt.float32),
                        _make_tensor((total_sym,), nt_dtype),
                    ),
                    block=64,
                    num_warps=reduce_warps,
                    num_stages=reduce_stages,
                    const_strides=reduce_const,
                    aligned_inputs=(0, 3),
                    divisible_by=reduce_div,
                    extra_export_kwargs=stage2_extra,
                )
            )

    return specs
