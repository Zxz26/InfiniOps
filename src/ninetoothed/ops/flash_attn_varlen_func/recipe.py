"""Paged causal GQA prefill NineToothed Triton AOT recipe (7 Q heads per KV head).

Input layout and formula:
  - query:           [total_tokens, q_heads, 128] (strided token pitch q_pitch)
  - k_cache, v_cache:[num_blocks, 256, kv_heads, 128] contiguous paged KV cache
  - cu_seqlens_q/k:  [batch + 1] int32 cumulative sequence lengths
  - block_table:     [batch, table_pitch] int32 physical page indices
  - out:             [total_tokens, q_heads, 128] contiguous
"""

import ninetoothed as nt
import ninetoothed.language as ntl

from triton_builder import KernelSpec


def _make_tensor(shape, dtype):
    return nt.Tensor(shape=shape, dtype=dtype, other=0)


def _make_prefill_layout(q_tile: int):
    def prefill_layout(
        query,
        k_cache,
        v_cache,
        cu_seqlens_q,
        cu_seqlens_k,
        block_table,
        batch_size,
        table_pitch,
        total_tokens,
        max_tiles,
        query_pitch,
        out,
    ):
        def tile_head(tensor):
            tiled = tensor.tile((1, q_tile, 128))
            tiled.dtype = tiled.dtype.squeeze(0)
            return tiled

        return (
            tile_head(query),
            tile_head(k_cache),
            tile_head(v_cache),
            tile_head(cu_seqlens_q),
            tile_head(cu_seqlens_k),
            tile_head(block_table),
            batch_size,
            table_pitch,
            total_tokens,
            max_tiles,
            query_pitch,
            tile_head(out),
        )

    return prefill_layout


def _paged_prefill_body(
    query,
    k_cache,
    v_cache,
    cu_seqlens_q,
    cu_seqlens_k,
    block_table,
    batch_size,
    table_pitch,
    total_tokens,
    max_tiles,
    query_pitch,
    out,
    kv_heads,
    kv_tok_stride,
    q_tile,
    q_tile_minus_1,
    kv_tile,
    kv_tile_minus_1,
):
    pid = ntl.program_id(0)
    num_q_chunks = (total_tokens + q_tile_minus_1) // q_tile
    q_start = (pid % num_q_chunks) * q_tile
    head_idx = pid // num_q_chunks
    q_end_row = ntl.minimum(q_start + q_tile_minus_1, total_tokens - 1)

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

    head_dims = ntl.arange(0, 128)
    q_rows = q_start + ntl.arange(0, q_tile)
    kv_cols = ntl.arange(0, kv_tile)
    safe_q_rows = ntl.minimum(q_rows, total_tokens - 1)
    q_tile_val = ntl.load(
        query.source.data_ptr()
        + (safe_q_rows * query_pitch + head_idx * 128)[:, None]
        + head_dims[None, :]
    )

    running_max = ntl.full((q_tile,), -1e20, dtype=ntl.float32)
    running_sum = ntl.zeros((q_tile,), dtype=ntl.float32)
    acc = ntl.zeros((q_tile, 128), dtype=ntl.float32)

    start_step = first_req * max_tiles
    end_step = last_req * max_tiles + (causal_k_limit + kv_tile_minus_1) // kv_tile
    for step in range(start_step, end_step):
        req_idx = step // max_tiles
        kv_pos = (step % max_tiles) * kv_tile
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
        kv_base = ((page_id * 256 + kv_pos % 256) * kv_heads + head_idx // 7) * 128

        k_tile_t = ntl.load(
            k_cache.source.data_ptr()
            + kv_base
            + head_dims[:, None]
            + kv_cols[None, :] * kv_tok_stride
        )
        v_tile = ntl.load(
            v_cache.source.data_ptr()
            + kv_base
            + kv_cols[:, None] * kv_tok_stride
            + head_dims[None, :]
        )

        valid = (
            (q_rows[:, None] >= req_q_start)
            & (q_rows[:, None] < req_q_end)
            & (kv_pos + kv_cols[None, :] < req_k_len)
            & (kv_pos + kv_cols[None, :] <= req_k_len + q_rows[:, None] - req_q_end)
        )
        scores = ntl.where(
            valid,
            ntl.dot(q_tile_val, k_tile_t) * 0.08838834764831845,
            -1e20,
        )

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

    out = (acc / ntl.maximum(running_sum, 1e-20)[:, None]).to(out.dtype)


def _prefill_kv2_64x64(
    query,
    k_cache,
    v_cache,
    cu_seqlens_q,
    cu_seqlens_k,
    block_table,
    batch_size,
    table_pitch,
    total_tokens,
    max_tiles,
    query_pitch,
    out,
):
    _paged_prefill_body(
        query,
        k_cache,
        v_cache,
        cu_seqlens_q,
        cu_seqlens_k,
        block_table,
        batch_size,
        table_pitch,
        total_tokens,
        max_tiles,
        query_pitch,
        out,
        2,
        256,
        64,
        63,
        64,
        63,
    )


def _prefill_kv4_64x64(
    query,
    k_cache,
    v_cache,
    cu_seqlens_q,
    cu_seqlens_k,
    block_table,
    batch_size,
    table_pitch,
    total_tokens,
    max_tiles,
    query_pitch,
    out,
):
    _paged_prefill_body(
        query,
        k_cache,
        v_cache,
        cu_seqlens_q,
        cu_seqlens_k,
        block_table,
        batch_size,
        table_pitch,
        total_tokens,
        max_tiles,
        query_pitch,
        out,
        4,
        512,
        64,
        63,
        64,
        63,
    )


def _prefill_kv4_128x32(
    query,
    k_cache,
    v_cache,
    cu_seqlens_q,
    cu_seqlens_k,
    block_table,
    batch_size,
    table_pitch,
    total_tokens,
    max_tiles,
    query_pitch,
    out,
):
    _paged_prefill_body(
        query,
        k_cache,
        v_cache,
        cu_seqlens_q,
        cu_seqlens_k,
        block_table,
        batch_size,
        table_pitch,
        total_tokens,
        max_tiles,
        query_pitch,
        out,
        4,
        512,
        128,
        127,
        32,
        31,
    )


_PREFILL_APPS = {
    (2, 64, 64): _prefill_kv2_64x64,
    (4, 64, 64): _prefill_kv4_64x64,
    (4, 128, 32): _prefill_kv4_128x32,
}


def kernel_specs(
    prefix: str,
    dtypes,
    *,
    kv_heads_list: tuple[int, ...] = (4,),
    q_tile: int = 64,
    kv_tile: int = 64,
    num_warps: int = 8,
    num_stages: int = 1,
    zero_input_strides: bool = False,
    name_template: str = "{prefix}_prefill_kv{kv_heads}_{suffix}",
    extra_export_kwargs: dict | None = None,
) -> list[KernelSpec]:
    """Return BF16/FP16 paged causal GQA prefill KernelSpecs."""
    shared_dim = nt.Tensor(1).shape[0]
    layout = _make_prefill_layout(q_tile)
    const_strides = (
        {(i, axis): 0 for i in range(6) for axis in range(3)}
        if zero_input_strides
        else {}
    )
    const_strides[(11, 2)] = 1
    extra = dict(extra_export_kwargs or {})
    specs = []

    for kv_heads in kv_heads_list:
        q_heads = kv_heads * 7
        app = _PREFILL_APPS[(kv_heads, q_tile, kv_tile)]
        for nt_dtype, suffix in dtypes:
            tensors = tuple(
                [
                    _make_tensor((q_heads, shared_dim, 128), dt)
                    for dt in (
                        nt_dtype,
                        nt_dtype,
                        nt_dtype,
                        nt.int32,
                        nt.int32,
                        nt.int32,
                    )
                ]
                + [_make_tensor((), nt.int64) for _ in range(5)]
                + [_make_tensor((q_heads, shared_dim, 128), nt_dtype)]
            )
            specs.append(
                KernelSpec(
                    name=name_template.format(
                        prefix=prefix,
                        kv_heads=kv_heads,
                        suffix=suffix,
                    ),
                    layout=layout,
                    application=app,
                    tensors=tensors,
                    num_warps=num_warps,
                    num_stages=num_stages,
                    const_strides=const_strides,
                    constexpr_params={
                        (11, "strides", 0): 128,
                        (11, "strides", 1): q_heads * 128,
                    },
                    extra_export_kwargs=extra,
                )
            )

    return specs
