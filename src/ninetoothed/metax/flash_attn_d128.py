"""MetaX C550 split-D128 BN=16 FlashAttnWithKvcache (head_dim=256) recipes.

Input layouts and formulas (same ABI as shared ops/flash_attn_with_kvcache):
  - query:           [B, 1, num_heads, 256] (dynamic q_s0, q_s2, stride(-1)=1)
  - k_cache, v_cache:[num_blocks, 256, num_kv_heads, 256] (stride(-1)=1)
  - block_table:     [B, table_pitch] int32 contiguous physical page IDs
  - cache_seqlens:   [B] int32 contiguous active KV lengths (zero host sync)
  - partial_out:     [B * Hkv * S * G, 256] float32 contiguous
  - lse_out:         [B * Hkv * S * G] float32 contiguous

Splits head_dim=256 into two 128-wide coalesced halves (q0/q1, k0/k1, v0/v1)
with BN=16 tiles to avoid register spilling and 64 KiB SMEM pressure on C550.
"""

from dataclasses import replace

import ninetoothed.language as ntl


def _decode_split_hd256_d128_body(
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
    d128 = ntl.arange(0, 128)
    cols = ntl.arange(0, 16)

    length = ntl.load(cache_seqlens.source.data_ptr() + batch_idx)
    q_head_idx = kv_head * group_ratio + safe_rows
    q_base = query.source.data_ptr() + batch_idx * q_s0 + q_head_idx[:, None] * q_s2
    q0 = ntl.load(q_base + d128[None, :], row_mask[:, None], 0.0)
    q1 = ntl.load(q_base + 128 + d128[None, :], row_mask[:, None], 0.0)

    peak = ntl.full((16,), -1e20, dtype=ntl.float32)
    den = ntl.zeros((16,), dtype=ntl.float32)
    acc0 = ntl.zeros((16, 128), dtype=ntl.float32)
    acc1 = ntl.zeros((16, 128), dtype=ntl.float32)

    total_tiles = (length + 15) // 16
    steps = ntl.maximum(0, (total_tiles + num_splits_minus_1 - split) // num_splits)
    for step in range(0, steps):
        tile_idx = split + step * num_splits
        pos = tile_idx * 16
        page_id = ntl.load(
            block_table.source.data_ptr() + batch_idx * table_pitch + pos // 256
        ).to(ntl.int64)
        in_page = pos % 256
        k_base = (
            k_cache.source.data_ptr()
            + page_id * k_s0
            + (in_page + cols[:, None]) * k_s1
            + kv_head * k_s2
        )
        v_base = (
            v_cache.source.data_ptr()
            + page_id * v_s0
            + (in_page + cols[:, None]) * v_s1
            + kv_head * v_s2
        )

        k0 = ntl.load(k_base + d128[None, :])
        k1 = ntl.load(k_base + 128 + d128[None, :])
        score = (ntl.dot(q0, ntl.trans(k0)) + ntl.dot(q1, ntl.trans(k1))) * scale

        valid = (pos + cols[None, :]) < length
        score = ntl.where(valid, score, -1e20)
        maximum = ntl.maximum(peak, ntl.max(score, 1))
        prob = ntl.where(
            valid,
            ntl.exp2((score - maximum[:, None]) * 1.44269504089),
            0.0,
        )
        alpha = ntl.exp2((peak - maximum) * 1.44269504089)
        p_cast = prob.to(query.dtype)
        v0 = ntl.load(v_base + d128[None, :])
        v1 = ntl.load(v_base + 128 + d128[None, :])
        acc0 = acc0 * alpha[:, None] + ntl.dot(p_cast, v0)
        acc1 = acc1 * alpha[:, None] + ntl.dot(p_cast, v1)
        den = den * alpha + ntl.sum(prob, 1)
        peak = maximum

    safe_den = ntl.maximum(den, 1e-20)
    inv_den = ntl.where(den > 0.0, 1.0 / safe_den, 0.0)
    lse_vec = ntl.where(
        den > 0.0,
        peak + ntl.log2(safe_den) * 0.6931471805599453,
        -1e20,
    )
    partial_row = pid * group_ratio + rows
    ntl.store(
        partial_out.source.data_ptr() + partial_row[:, None] * 256 + d128[None, :],
        acc0 * inv_den[:, None],
        row_mask[:, None],
    )
    ntl.store(
        partial_out.source.data_ptr()
        + partial_row[:, None] * 256
        + 128
        + d128[None, :],
        acc1 * inv_den[:, None],
        row_mask[:, None],
    )
    ntl.store(lse_out.source.data_ptr() + partial_row, lse_vec, row_mask)


def decode_split_hd256_s4_d128(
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
    _decode_split_hd256_d128_body(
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


def decode_split_hd256_s8_d128(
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
    _decode_split_hd256_d128_body(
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


def decode_split_hd256_s16_d128(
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
    _decode_split_hd256_d128_body(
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


_APPS = {
    4: decode_split_hd256_s4_d128,
    8: decode_split_hd256_s8_d128,
    16: decode_split_hd256_s16_d128,
}


def replace_decode_split_specs(specs, _prefix, _dtypes):
    """Replace shared decode_split_hd256 specs with C550 split-D128 BN=16."""
    out = []
    for spec in specs:
        replaced = False
        for splits, app in _APPS.items():
            for suffix in ("bf16", "fp16"):
                if spec.name.endswith(f"_decode_split_hd256_s{splits}_{suffix}"):
                    out.append(
                        replace(spec, application=app, num_warps=2, num_stages=1)
                    )
                    replaced = True
                    break
            if replaced:
                break
        if not replaced:
            out.append(spec)
    return out
