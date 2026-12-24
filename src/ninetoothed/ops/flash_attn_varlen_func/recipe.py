"""Paged causal GQA Flash Prefill recipe for head_dim=256, block_size=256.

Input layout and formula:
  - query:           [total_tokens, num_heads, 256] (strided q_s0, q_s1, stride(-1)=1)
  - k_cache, v_cache:[num_blocks, 256, num_kv_heads, 256] (stride(-1)=1)
  - cu_seqlens_q/k:  [batch_size + 1] int32 contiguous cumulative lengths
  - block_table:     [batch_size, table_pitch] int32 contiguous physical page IDs
  - out:             [total_tokens, num_heads, 256] (strided o_s0, o_s1, stride(-1)=1)
  - Compact 32x32x256 tile (~48 KiB SMEM at num_stages=1) fits Moore (72 KiB),
    Iluvatar (128 KiB), Hygon, MetaX, and NVIDIA with full FP32 online softmax.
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


def prefill_hd256_layout(
    query,
    k_cache,
    v_cache,
    cu_seqlens_q,
    cu_seqlens_k,
    block_table,
    out,
    batch_size,
    table_pitch,
    total_tokens,
    max_tiles,
    num_heads,
    num_kv_heads,
    q_s0,
    q_s1,
    k_s0,
    k_s1,
    k_s2,
    v_s0,
    v_s1,
    v_s2,
    o_s0,
    o_s1,
    scale,
):
    return (
        query.tile((1,)),
        k_cache.tile((1,)),
        v_cache.tile((1,)),
        cu_seqlens_q.tile((1,)),
        cu_seqlens_k.tile((1,)),
        block_table.tile((1,)),
        out.tile((1,)),
        batch_size,
        table_pitch,
        total_tokens,
        max_tiles,
        num_heads,
        num_kv_heads,
        q_s0,
        q_s1,
        k_s0,
        k_s1,
        k_s2,
        v_s0,
        v_s1,
        v_s2,
        o_s0,
        o_s1,
        scale,
    )


def prefill_hd256_app(
    query,
    k_cache,
    v_cache,
    cu_seqlens_q,
    cu_seqlens_k,
    block_table,
    out,
    batch_size,
    table_pitch,
    total_tokens,
    max_tiles,
    num_heads,
    num_kv_heads,
    q_s0,
    q_s1,
    k_s0,
    k_s1,
    k_s2,
    v_s0,
    v_s1,
    v_s2,
    o_s0,
    o_s1,
    scale,
):
    pid = ntl.program_id(0)
    num_q_chunks = (total_tokens + 31) // 32
    q_start = (pid % num_q_chunks) * 32
    head_idx = pid // num_q_chunks
    group_ratio = num_heads // num_kv_heads
    kv_head = head_idx // group_ratio
    q_end_row = ntl.minimum(q_start + 31, total_tokens - 1)

    first_req = 0
    last_req = 0
    for req_idx in range(1, batch_size):
        boundary = ntl.load(cu_seqlens_q.source.data_ptr() + req_idx)
        first_req = first_req + (q_start >= boundary).to(ntl.int32)
        last_req = last_req + (q_end_row >= boundary).to(ntl.int32)

    last_k_len = ntl.load(cu_seqlens_k.source.data_ptr() + last_req + 1) - ntl.load(
        cu_seqlens_k.source.data_ptr() + last_req
    )
    last_q_end = ntl.load(cu_seqlens_q.source.data_ptr() + last_req + 1)
    causal_k_limit = ntl.maximum(0, last_k_len + q_end_row - last_q_end + 1)

    d256 = ntl.arange(0, 256)
    q_rows = q_start + ntl.arange(0, 32)
    q_mask = q_rows < total_tokens
    kv_cols = ntl.arange(0, 32)

    q_tile = ntl.load(
        query.source.data_ptr()
        + q_rows[:, None] * q_s0
        + head_idx * q_s1
        + d256[None, :],
        q_mask[:, None],
        0.0,
    )

    running_max = ntl.full((32,), -1e20, dtype=ntl.float32)
    running_sum = ntl.zeros((32,), dtype=ntl.float32)
    acc = ntl.zeros((32, 256), dtype=ntl.float32)

    start_step = first_req * max_tiles
    end_step = last_req * max_tiles + (causal_k_limit + 31) // 32
    for step in range(start_step, end_step):
        req_idx = step // max_tiles
        kv_pos = (step % max_tiles) * 32
        req_q_start = ntl.load(cu_seqlens_q.source.data_ptr() + req_idx)
        req_q_end = ntl.load(cu_seqlens_q.source.data_ptr() + req_idx + 1)
        req_k_len = ntl.load(cu_seqlens_k.source.data_ptr() + req_idx + 1) - ntl.load(
            cu_seqlens_k.source.data_ptr() + req_idx
        )
        max_page = ntl.maximum(0, (req_k_len - 1) // 256)
        page_id = ntl.load(
            block_table.source.data_ptr()
            + req_idx * table_pitch
            + ntl.minimum(kv_pos // 256, max_page)
        ).to(ntl.int64)
        in_page = kv_pos % 256

        k_base = page_id * k_s0 + in_page * k_s1 + kv_head * k_s2
        v_base = page_id * v_s0 + in_page * v_s1 + kv_head * v_s2

        k_tile_t = ntl.load(
            k_cache.source.data_ptr() + k_base + kv_cols[None, :] * k_s1 + d256[:, None]
        )
        v_tile = ntl.load(
            v_cache.source.data_ptr() + v_base + kv_cols[:, None] * v_s1 + d256[None, :]
        )

        valid = (
            (q_rows[:, None] >= req_q_start)
            & (q_rows[:, None] < req_q_end)
            & (kv_pos + kv_cols[None, :] < req_k_len)
            & (kv_pos + kv_cols[None, :] <= req_k_len + q_rows[:, None] - req_q_end)
        )
        scores = ntl.where(valid, ntl.dot(q_tile, k_tile_t) * scale, -1e20)

        new_max = ntl.maximum(running_max, ntl.max(scores, 1))
        probs = ntl.where(
            valid,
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
        + q_rows[:, None] * o_s0
        + head_idx * o_s1
        + d256[None, :],
        out_tile.to(out.dtype),
        q_mask[:, None],
    )


def kernel_specs(prefix: str, dtypes) -> list[KernelSpec]:
    """Return BF16/FP16 paged causal GQA head_dim=256 prefill KernelSpecs."""
    specs = []
    for nt_dtype, suffix in dtypes:
        specs.append(
            KernelSpec(
                name=f"{prefix}_prefill_hd256_{suffix}",
                layout=prefill_hd256_layout,
                application=prefill_hd256_app,
                tensors=(
                    _t1(nt_dtype),
                    _t1(nt_dtype),
                    _t1(nt_dtype),
                    _t1(nt.int32),
                    _t1(nt.int32),
                    _t1(nt.int32),
                    _t1(nt_dtype),
                    *(_s64() for _ in range(16)),
                    _sf32(),
                ),
                num_warps=4,
                num_stages=1,
                aligned_inputs=(0, 1, 2, 6),
                divisible_by={
                    13: 16,
                    14: 16,
                    15: 16,
                    16: 16,
                    17: 16,
                    18: 16,
                    19: 16,
                    20: 16,
                    21: 16,
                    22: 16,
                },
            )
        )
    return specs
