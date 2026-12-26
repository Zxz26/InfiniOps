"""Zero-sync Split-KV paged causal GQA Decode (hd=256) and dense Vision (hd<=128).

Input layouts and formulas:
  1. Paged causal decode (head_dim=256, page_size=256):
     - query:           [B, 1, num_heads, 256] (dynamic q_s0, q_s2, stride(-1)=1)
     - k_cache, v_cache:[num_blocks, 256, num_kv_heads, 256] (stride(-1)=1)
     - block_table:     [B, table_pitch] int32 contiguous physical page IDs
     - cache_seqlens:   [B] int32 contiguous active KV lengths (zero host sync)
     - out:             [B, 1, num_heads, 256] (dynamic o_s0, o_s2, stride(-1)=1)
     - Supports dynamic GQA group_ratio = num_heads // num_kv_heads in [1, 16]
       via two-stage Split-KV (S in {4, 8, 16}) with compact ~40 KiB SMEM tiles.
  2. Non-paged non-causal dense attention (head_dim <= 128, e.g. vision hd=72):
     - query:           [B, Sq, num_heads, D] (stride(-1)=1)
     - key, value:      [B, Sk, num_kv_heads, D] (stride(-1)=1)
     - out:             [B, Sq, num_heads, D] (stride(-1)=1)
     - Pads head_dim to 128 for tl.dot with 32x32x128 (~24 KiB SMEM) tiles.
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


def decode_split_hd256_layout(
    query,
    k_cache,
    v_cache,
    block_table,
    cache_seqlens,
    partial_out,
    lse_out,
    table_pitch,
    num_heads,
    num_kv_heads,
    q_s0,
    q_s2,
    k_s0,
    k_s1,
    k_s2,
    v_s0,
    v_s1,
    v_s2,
    scale,
):
    return (
        query.tile((1,)),
        k_cache.tile((1,)),
        v_cache.tile((1,)),
        block_table.tile((1,)),
        cache_seqlens.tile((1,)),
        partial_out.tile((1,)),
        lse_out.tile((1,)),
        table_pitch,
        num_heads,
        num_kv_heads,
        q_s0,
        q_s2,
        k_s0,
        k_s1,
        k_s2,
        v_s0,
        v_s1,
        v_s2,
        scale,
    )


def _decode_split_hd256_body(
    query,
    k_cache,
    v_cache,
    block_table,
    cache_seqlens,
    partial_out,
    lse_out,
    table_pitch,
    num_heads,
    num_kv_heads,
    q_s0,
    q_s2,
    k_s0,
    k_s1,
    k_s2,
    v_s0,
    v_s1,
    v_s2,
    scale,
    num_splits,
    num_splits_minus_1,
):
    pid = ntl.program_id(0)
    split = pid % num_splits
    kv_head = (pid // num_splits) % num_kv_heads
    batch_idx = pid // (num_kv_heads * num_splits)
    group_ratio = num_heads // num_kv_heads

    rows = ntl.arange(0, 16)
    row_mask = rows < group_ratio
    safe_rows = ntl.minimum(rows, group_ratio - 1)
    d256 = ntl.arange(0, 256)
    cols = ntl.arange(0, 32)

    length = ntl.load(cache_seqlens.source.data_ptr() + batch_idx)
    q_head_idx = kv_head * group_ratio + safe_rows
    q_tile = ntl.load(
        query.source.data_ptr()
        + batch_idx * q_s0
        + q_head_idx[:, None] * q_s2
        + d256[None, :],
        row_mask[:, None],
        0.0,
    )

    peak = ntl.full((16,), -1e20, dtype=ntl.float32)
    den = ntl.zeros((16,), dtype=ntl.float32)
    acc = ntl.zeros((16, 256), dtype=ntl.float32)

    total_tiles = (length + 31) // 32
    steps = ntl.maximum(0, (total_tiles + num_splits_minus_1 - split) // num_splits)
    for step in range(0, steps):
        tile_idx = split + step * num_splits
        pos = tile_idx * 32
        page_id = ntl.load(
            block_table.source.data_ptr() + batch_idx * table_pitch + pos // 256
        ).to(ntl.int64)
        in_page = pos % 256
        k_base = page_id * k_s0 + in_page * k_s1 + kv_head * k_s2
        v_base = page_id * v_s0 + in_page * v_s1 + kv_head * v_s2

        kt = ntl.load(
            k_cache.source.data_ptr() + k_base + cols[None, :] * k_s1 + d256[:, None]
        )
        val = ntl.load(
            v_cache.source.data_ptr() + v_base + cols[:, None] * v_s1 + d256[None, :]
        )

        valid = (pos + cols[None, :]) < length
        score = ntl.where(valid, ntl.dot(q_tile, kt) * scale, -1e20)
        maximum = ntl.maximum(peak, ntl.max(score, 1))
        prob = ntl.where(
            valid,
            ntl.exp2((score - maximum[:, None]) * 1.44269504089),
            0.0,
        )
        alpha = ntl.exp2((peak - maximum) * 1.44269504089)
        acc = acc * alpha[:, None] + ntl.dot(prob.to(query.dtype), val)
        den = den * alpha + ntl.sum(prob, 1)
        peak = maximum

    safe_den = ntl.maximum(den, 1e-20)
    part_val = ntl.where(den[:, None] > 0.0, acc / safe_den[:, None], 0.0)
    lse_vec = ntl.where(
        den > 0.0,
        peak + ntl.log2(safe_den) * 0.6931471805599453,
        -1e20,
    )
    partial_row = pid * group_ratio + rows
    ntl.store(
        partial_out.source.data_ptr() + partial_row[:, None] * 256 + d256[None, :],
        part_val,
        row_mask[:, None],
    )
    ntl.store(lse_out.source.data_ptr() + partial_row, lse_vec, row_mask)


def decode_split_hd256_s4(
    query,
    k_cache,
    v_cache,
    block_table,
    cache_seqlens,
    partial_out,
    lse_out,
    table_pitch,
    num_heads,
    num_kv_heads,
    q_s0,
    q_s2,
    k_s0,
    k_s1,
    k_s2,
    v_s0,
    v_s1,
    v_s2,
    scale,
):
    _decode_split_hd256_body(
        query,
        k_cache,
        v_cache,
        block_table,
        cache_seqlens,
        partial_out,
        lse_out,
        table_pitch,
        num_heads,
        num_kv_heads,
        q_s0,
        q_s2,
        k_s0,
        k_s1,
        k_s2,
        v_s0,
        v_s1,
        v_s2,
        scale,
        4,
        3,
    )


def decode_split_hd256_s8(
    query,
    k_cache,
    v_cache,
    block_table,
    cache_seqlens,
    partial_out,
    lse_out,
    table_pitch,
    num_heads,
    num_kv_heads,
    q_s0,
    q_s2,
    k_s0,
    k_s1,
    k_s2,
    v_s0,
    v_s1,
    v_s2,
    scale,
):
    _decode_split_hd256_body(
        query,
        k_cache,
        v_cache,
        block_table,
        cache_seqlens,
        partial_out,
        lse_out,
        table_pitch,
        num_heads,
        num_kv_heads,
        q_s0,
        q_s2,
        k_s0,
        k_s1,
        k_s2,
        v_s0,
        v_s1,
        v_s2,
        scale,
        8,
        7,
    )


def decode_split_hd256_s16(
    query,
    k_cache,
    v_cache,
    block_table,
    cache_seqlens,
    partial_out,
    lse_out,
    table_pitch,
    num_heads,
    num_kv_heads,
    q_s0,
    q_s2,
    k_s0,
    k_s1,
    k_s2,
    v_s0,
    v_s1,
    v_s2,
    scale,
):
    _decode_split_hd256_body(
        query,
        k_cache,
        v_cache,
        block_table,
        cache_seqlens,
        partial_out,
        lse_out,
        table_pitch,
        num_heads,
        num_kv_heads,
        q_s0,
        q_s2,
        k_s0,
        k_s1,
        k_s2,
        v_s0,
        v_s1,
        v_s2,
        scale,
        16,
        15,
    )


def decode_merge_hd256_layout(
    partial_in,
    lse_in,
    out,
    num_heads,
    num_kv_heads,
    o_s0,
    o_s2,
):
    return (
        partial_in.tile((1,)),
        lse_in.tile((1,)),
        out.tile((1,)),
        num_heads,
        num_kv_heads,
        o_s0,
        o_s2,
    )


def _decode_merge_hd256_body(
    partial_in,
    lse_in,
    out,
    num_heads,
    num_kv_heads,
    o_s0,
    o_s2,
    num_splits,
):
    pid = ntl.program_id(0)
    batch_idx = pid // num_heads
    q_head = pid % num_heads
    group_ratio = num_heads // num_kv_heads
    kv_head = q_head // group_ratio
    q_in_group = q_head % group_ratio
    kv_group = batch_idx * num_kv_heads + kv_head

    d256 = ntl.arange(0, 256)
    peak = ntl.full((), -1e20, dtype=ntl.float32)
    den = ntl.full((), 0.0, dtype=ntl.float32)
    acc = ntl.zeros((256,), dtype=ntl.float32)

    for sp in range(0, num_splits):
        row = (kv_group * num_splits + sp) * group_ratio + q_in_group
        ls = ntl.load(lse_in.source.data_ptr() + row)
        ys = ntl.load(partial_in.source.data_ptr() + row * 256 + d256)
        new_peak = ntl.maximum(peak, ls)
        a_old = ntl.where(
            den > 0.0,
            ntl.exp2((peak - new_peak) * 1.44269504089),
            0.0,
        )
        a_new = ntl.where(
            ls > -1e19,
            ntl.exp2((ls - new_peak) * 1.44269504089),
            0.0,
        )
        acc = acc * a_old + ys * a_new
        den = den * a_old + a_new
        peak = new_peak

    out_vec = acc / ntl.maximum(den, 1e-20)
    ntl.store(
        out.source.data_ptr() + batch_idx * o_s0 + q_head * o_s2 + d256,
        out_vec.to(out.dtype),
    )


def decode_merge_hd256_s4(
    partial_in,
    lse_in,
    out,
    num_heads,
    num_kv_heads,
    o_s0,
    o_s2,
):
    _decode_merge_hd256_body(
        partial_in,
        lse_in,
        out,
        num_heads,
        num_kv_heads,
        o_s0,
        o_s2,
        4,
    )


def decode_merge_hd256_s8(
    partial_in,
    lse_in,
    out,
    num_heads,
    num_kv_heads,
    o_s0,
    o_s2,
):
    _decode_merge_hd256_body(
        partial_in,
        lse_in,
        out,
        num_heads,
        num_kv_heads,
        o_s0,
        o_s2,
        8,
    )


def decode_merge_hd256_s16(
    partial_in,
    lse_in,
    out,
    num_heads,
    num_kv_heads,
    o_s0,
    o_s2,
):
    _decode_merge_hd256_body(
        partial_in,
        lse_in,
        out,
        num_heads,
        num_kv_heads,
        o_s0,
        o_s2,
        16,
    )


def vision_dense_hd128_layout(
    query,
    key,
    value,
    out,
    sq,
    sk,
    num_heads,
    num_kv_heads,
    head_dim,
    q_s0,
    q_s1,
    q_s2,
    k_s0,
    k_s1,
    k_s2,
    v_s0,
    v_s1,
    v_s2,
    o_s0,
    o_s1,
    o_s2,
    scale,
):
    return (
        query.tile((1,)),
        key.tile((1,)),
        value.tile((1,)),
        out.tile((1,)),
        sq,
        sk,
        num_heads,
        num_kv_heads,
        head_dim,
        q_s0,
        q_s1,
        q_s2,
        k_s0,
        k_s1,
        k_s2,
        v_s0,
        v_s1,
        v_s2,
        o_s0,
        o_s1,
        o_s2,
        scale,
    )


def vision_dense_hd128_app(
    query,
    key,
    value,
    out,
    sq,
    sk,
    num_heads,
    num_kv_heads,
    head_dim,
    q_s0,
    q_s1,
    q_s2,
    k_s0,
    k_s1,
    k_s2,
    v_s0,
    v_s1,
    v_s2,
    o_s0,
    o_s1,
    o_s2,
    scale,
):
    pid = ntl.program_id(0)
    q_blocks = (sq + 31) // 32
    q_start = (pid % q_blocks) * 32
    bh = pid // q_blocks
    batch_idx = bh // num_heads
    head_idx = bh % num_heads
    group_ratio = num_heads // num_kv_heads
    kv_head = head_idx // group_ratio

    q_rows = q_start + ntl.arange(0, 32)
    q_mask = q_rows < sq
    kv_cols = ntl.arange(0, 32)
    d128 = ntl.arange(0, 128)
    d_mask = d128 < head_dim

    q_tile = ntl.load(
        query.source.data_ptr()
        + batch_idx * q_s0
        + q_rows[:, None] * q_s1
        + head_idx * q_s2
        + d128[None, :],
        q_mask[:, None] & d_mask[None, :],
        0.0,
    )

    running_max = ntl.full((32,), -1e20, dtype=ntl.float32)
    running_sum = ntl.zeros((32,), dtype=ntl.float32)
    acc = ntl.zeros((32, 128), dtype=ntl.float32)

    k_base = batch_idx * k_s0 + kv_head * k_s2
    v_base = batch_idx * v_s0 + kv_head * v_s2
    num_k_tiles = (sk + 31) // 32

    for kt_idx in range(0, num_k_tiles):
        k_pos = kt_idx * 32
        k_cols = k_pos + kv_cols
        k_valid = k_cols < sk
        k_tile_t = ntl.load(
            key.source.data_ptr() + k_base + k_cols[None, :] * k_s1 + d128[:, None],
            d_mask[:, None] & k_valid[None, :],
            0.0,
        )
        v_tile = ntl.load(
            value.source.data_ptr() + v_base + k_cols[:, None] * v_s1 + d128[None, :],
            k_valid[:, None] & d_mask[None, :],
            0.0,
        )

        scores = ntl.where(k_valid[None, :], ntl.dot(q_tile, k_tile_t) * scale, -1e20)
        new_max = ntl.maximum(running_max, ntl.max(scores, 1))
        probs = ntl.where(
            k_valid[None, :],
            ntl.exp2((scores - new_max[:, None]) * 1.44269504089),
            0.0,
        )
        rescale = ntl.exp2((running_max - new_max) * 1.44269504089)
        acc = acc * rescale[:, None] + ntl.dot(probs.to(query.dtype), v_tile)
        running_sum = running_sum * rescale + ntl.sum(probs, 1)
        running_max = new_max

    out_tile = acc / ntl.maximum(running_sum, 1e-20)[:, None]
    ntl.store(
        out.source.data_ptr()
        + batch_idx * o_s0
        + q_rows[:, None] * o_s1
        + head_idx * o_s2
        + d128[None, :],
        out_tile.to(out.dtype),
        q_mask[:, None] & d_mask[None, :],
    )


_SPLIT_APPS = {
    4: decode_split_hd256_s4,
    8: decode_split_hd256_s8,
    16: decode_split_hd256_s16,
}

_MERGE_APPS = {
    4: decode_merge_hd256_s4,
    8: decode_merge_hd256_s8,
    16: decode_merge_hd256_s16,
}


def kernel_specs(prefix: str, dtypes) -> list[KernelSpec]:
    """Return Split-KV paged decode (S=4/8/16, hd=256) and dense vision (hd<=128) specs."""
    specs = []
    for num_splits in (4, 8, 16):
        split_app = _SPLIT_APPS[num_splits]
        merge_app = _MERGE_APPS[num_splits]
        for nt_dtype, suffix in dtypes:
            specs.append(
                KernelSpec(
                    name=f"{prefix}_decode_split_hd256_s{num_splits}_{suffix}",
                    layout=decode_split_hd256_layout,
                    application=split_app,
                    tensors=(
                        _t1(nt_dtype),
                        _t1(nt_dtype),
                        _t1(nt_dtype),
                        _t1(nt.int32),
                        _t1(nt.int32),
                        _t1(nt.float32),
                        _t1(nt.float32),
                        *(_s64() for _ in range(11)),
                        _sf32(),
                    ),
                    num_warps=2,
                    num_stages=1,
                    aligned_inputs=(0, 1, 2, 5),
                    divisible_by={
                        10: 16,
                        11: 16,
                        12: 16,
                        13: 16,
                        14: 16,
                        15: 16,
                        16: 16,
                        17: 16,
                    },
                )
            )
            specs.append(
                KernelSpec(
                    name=f"{prefix}_decode_merge_hd256_s{num_splits}_{suffix}",
                    layout=decode_merge_hd256_layout,
                    application=merge_app,
                    tensors=(
                        _t1(nt.float32),
                        _t1(nt.float32),
                        _t1(nt_dtype),
                        *(_s64() for _ in range(4)),
                    ),
                    num_warps=2,
                    num_stages=1,
                    aligned_inputs=(0, 2),
                    divisible_by={
                        5: 16,
                        6: 16,
                    },
                )
            )
    for nt_dtype, suffix in dtypes:
        specs.append(
            KernelSpec(
                name=f"{prefix}_vision_dense_hd128_{suffix}",
                layout=vision_dense_hd128_layout,
                application=vision_dense_hd128_app,
                tensors=(
                    _t1(nt_dtype),
                    _t1(nt_dtype),
                    _t1(nt_dtype),
                    _t1(nt_dtype),
                    *(_s64() for _ in range(17)),
                    _sf32(),
                ),
                num_warps=4,
                num_stages=1,
                aligned_inputs=(0, 1, 2, 3),
            )
        )
    return specs
