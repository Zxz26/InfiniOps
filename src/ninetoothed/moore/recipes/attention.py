"""Attention recipes for Moore Threads MTT S4000 (musa-22, warp_size=128).

Covers three attention paths from single parameterized templates (BF16/FP16):
  1. Split-KV paged causal GQA decode + merge (28Q/4KV, head_dim=128, page=256, S in {4, 16})
  2. Dense non-causal SigLIP vision attention (16 heads x 72 head_dim, packed QKV stride 3456)
  3. Paged causal GQA prefill (28Q/4KV, head_dim=128, page=256)
"""

import ninetoothed as nt
from ninetoothed.backends.materializers import moore_aot
from ninetoothed.compiler import lower

from recipes._factory import materialize_recipe

_DECODE_SPLIT_TEMPLATE = """
import ninetoothed.language as ntl


def split_layout(query, k_cache, v_cache, block_table, cache_seqlens,
                 table_pitch, query_pitch, partial_out, lse_out):
    def tile_slot(tensor):
        tiled = tensor.tile((1, 16, 128))
        tiled.dtype = tiled.dtype.squeeze(0)
        return tiled

    return (
        tile_slot(query),
        tile_slot(k_cache),
        tile_slot(v_cache),
        tile_slot(block_table),
        tile_slot(cache_seqlens),
        table_pitch,
        query_pitch,
        tile_slot(partial_out),
        tile_slot(lse_out),
    )


def split_decode(query, k_cache, v_cache, block_table, cache_seqlens,
                 table_pitch, query_pitch, partial_out, lse_out):
    pid = ntl.program_id(0)
    batch_idx = pid // {programs_per_batch}
    kv_head = (pid // {num_splits}) % 4
    split_idx = pid % {num_splits}

    q_rows = ntl.arange(0, 16)
    head_dims = ntl.arange(0, 128)
    kv_cols = ntl.arange(0, 32)

    seq_len = ntl.load(cache_seqlens.source.data_ptr() + batch_idx)
    q_head_idx = kv_head * 7 + ntl.minimum(q_rows, 6)
    q_offset = batch_idx * query_pitch + q_head_idx[:, None] * 128 + head_dims[None, :]
    q_tile = ntl.load(query.source.data_ptr() + q_offset)

    running_max = ntl.full((16,), -1e20, dtype=ntl.float32)
    running_sum = ntl.zeros((16,), dtype=ntl.float32)
    acc = ntl.zeros((16, 128), dtype=ntl.float32)

    total_tiles = (seq_len + 31) // 32
    num_steps = ntl.maximum(0, (total_tiles + {num_splits_minus_1} - split_idx) // {num_splits})
    for step in range(0, num_steps):
        tile_idx = split_idx + step * {num_splits}
        token_pos = tile_idx * 32
        page_id = ntl.load(
            block_table.source.data_ptr() + batch_idx * table_pitch + token_pos // 256
        ).to(ntl.int64)
        page_head_base = (page_id * 256 * 4 + kv_head) * 128
        in_page_offsets = (token_pos % 256) + kv_cols

        k_tile_t = ntl.load(
            k_cache.source.data_ptr()
            + page_head_base
            + head_dims[:, None]
            + in_page_offsets[None, :] * 512
        )
        v_tile = ntl.load(
            v_cache.source.data_ptr()
            + page_head_base
            + in_page_offsets[:, None] * 512
            + head_dims[None, :]
        )

        scores = ntl.dot(q_tile, k_tile_t) * 0.08838834764831845
        valid = (token_pos + kv_cols[None, :]) < seq_len
        scores = ntl.where(valid, scores, -1e20)

        new_max = ntl.maximum(running_max, ntl.max(scores, 1))
        probs = ntl.where(
            valid,
            ntl.exp2((scores - new_max[:, None]) * 1.44269504089),
            0.0,
        )
        rescale = ntl.exp2((running_max - new_max) * 1.44269504089)
        acc = acc * rescale[:, None] + ntl.dot(probs.to(ntl.{ntl_dtype}), v_tile)
        running_sum = running_sum * rescale + ntl.sum(probs, 1)
        running_max = new_max

    safe_sum = ntl.maximum(running_sum, 1e-20)
    partial_out = ntl.where(running_sum[:, None] > 0.0, acc / safe_sum[:, None], 0.0)
    lse_vec = ntl.where(
        running_sum > 0.0,
        running_max + ntl.log2(safe_sum) * 0.6931471805599453,
        -1e20,
    )
    lse_out = lse_vec[:, None] + ntl.zeros((16, 128), dtype=ntl.float32)
"""

_DECODE_MERGE_TEMPLATE = """
import ninetoothed.language as ntl


def merge_layout(partial_in, lse_in, out):
    def tile_row(tensor):
        tiled = tensor.tile((1, 128))
        tiled.dtype = tiled.dtype.squeeze(0)
        return tiled

    return tile_row(partial_in), tile_row(lse_in), tile_row(out)


def merge_splits(partial_in, lse_in, out):
    program_head = ntl.program_id(0)
    kv_group = program_head // 7
    head_in_group = program_head % 7
    head_dims = ntl.arange(0, 128)

    running_max = ntl.full((), -1e20, dtype=ntl.float32)
    running_sum = ntl.full((), 0.0, dtype=ntl.float32)
    acc = ntl.zeros((128,), dtype=ntl.float32)

    for split_idx in range(0, {num_splits}):
        row_idx = (kv_group * {num_splits} + split_idx) * 7 + head_in_group
        split_lse = ntl.load(lse_in.source.data_ptr() + row_idx)
        split_val = ntl.load(partial_in.source.data_ptr() + row_idx * 128 + head_dims)
        new_max = ntl.maximum(running_max, split_lse)
        weight_old = ntl.where(
            running_sum > 0.0,
            ntl.exp2((running_max - new_max) * 1.44269504089),
            0.0,
        )
        weight_new = ntl.where(
            split_lse > -1e19,
            ntl.exp2((split_lse - new_max) * 1.44269504089),
            0.0,
        )
        acc = acc * weight_old + split_val * weight_new
        running_sum = running_sum * weight_old + weight_new
        running_max = new_max

    out = acc / ntl.maximum(running_sum, 1e-20)
"""

_VISION_DENSE_TEMPLATE = """
import ninetoothed.language as ntl


def vision_layout(query, key, value, seq_len, batch_stride, out):
    def tile_block(tensor):
        tiled = tensor.tile((1, 1, 128, 128))
        tiled.dtype = tiled.dtype.squeeze((0, 1))
        return tiled

    return (
        tile_block(query),
        tile_block(key),
        tile_block(value),
        seq_len,
        batch_stride,
        tile_block(out),
    )


def vision_dense_attn(query, key, value, seq_len, batch_stride, out):
    pid = ntl.program_id(0)
    num_q_blocks = (seq_len + 127) // 128
    q_block = pid % num_q_blocks
    batch_head = pid // num_q_blocks
    batch_idx = batch_head // 16
    head_idx = batch_head % 16

    q_rows = q_block * 128 + ntl.arange(0, 128)
    safe_q_rows = ntl.minimum(q_rows, seq_len - 1)
    dim_idx = ntl.arange(0, 128)
    dim_valid = dim_idx < 72
    safe_dim = ntl.minimum(dim_idx, 71)

    base_offset = batch_idx * batch_stride + head_idx * 72
    q_base = query.source.data_ptr() + base_offset
    k_base = key.source.data_ptr() + base_offset
    v_base = value.source.data_ptr() + base_offset

    q_tile = ntl.where(
        dim_valid[None, :],
        ntl.load(q_base + safe_q_rows[:, None] * 3456 + safe_dim[None, :]),
        0.0,
    ).to(ntl.{ntl_dtype})

    acc = ntl.zeros((128, 128), dtype=ntl.float32)
    running_sum = ntl.full((128,), 0.0, dtype=ntl.float32)
    running_max = ntl.full((128,), -1e20, dtype=ntl.float32)

    kv_offsets = ntl.arange(0, 32)
    num_kv_blocks = (seq_len + 31) // 32
    for kv_block in range(0, num_kv_blocks):
        kv_cols = kv_block * 32 + kv_offsets
        col_valid = kv_cols < seq_len
        safe_kv_cols = ntl.minimum(kv_cols, seq_len - 1)

        k_tile_t = ntl.where(
            dim_valid[:, None],
            ntl.load(k_base + safe_kv_cols[None, :] * 3456 + safe_dim[:, None]),
            0.0,
        ).to(ntl.{ntl_dtype})

        scores = ntl.dot(q_tile, k_tile_t) * 0.11785113019775792
        scores = ntl.where(col_valid[None, :], scores, -1e20)

        new_max = ntl.maximum(running_max, ntl.max(scores, 1))
        probs = ntl.where(
            col_valid[None, :],
            ntl.exp2((scores - new_max[:, None]) * 1.44269504089),
            0.0,
        )
        rescale = ntl.exp2((running_max - new_max) * 1.44269504089)

        v_tile = ntl.where(
            dim_valid[None, :],
            ntl.load(v_base + safe_kv_cols[:, None] * 3456 + safe_dim[None, :]),
            0.0,
        ).to(ntl.{ntl_dtype})

        acc = acc * rescale[:, None] + ntl.dot(probs.to(ntl.{ntl_dtype}), v_tile)
        running_sum = running_sum * rescale + ntl.sum(probs, 1)
        running_max = new_max

    out = acc / running_sum[:, None]
"""

_PAGED_PREFILL_TEMPLATE = """
import ninetoothed.language as ntl


def prefill_layout(query, k_cache, v_cache, cu_seqlens_q, cu_seqlens_k,
                   block_table, batch_size, table_pitch, total_tokens,
                   max_tiles, query_pitch, out):
    def tile_head(tensor):
        tiled = tensor.tile((1, 128, 128))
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


def paged_prefill(query, k_cache, v_cache, cu_seqlens_q, cu_seqlens_k,
                  block_table, batch_size, table_pitch, total_tokens,
                  max_tiles, query_pitch, out):
    pid = ntl.program_id(0)
    num_q_chunks = (total_tokens + 127) // 128
    q_start = (pid % num_q_chunks) * 128
    head_idx = pid // num_q_chunks
    q_end_row = ntl.minimum(q_start + 127, total_tokens - 1)

    first_req = 0
    last_req = 0
    for req_idx in range(1, batch_size):
        boundary = ntl.load(cu_seqlens_q.source.data_ptr() + req_idx)
        first_req = first_req + (q_start >= boundary).to(ntl.int32)
        last_req = last_req + (q_end_row >= boundary).to(ntl.int32)

    last_k_len = (
        ntl.load(cu_seqlens_k.source.data_ptr() + last_req + 1)
        - ntl.load(cu_seqlens_k.source.data_ptr() + last_req)
    )
    last_q_end = ntl.load(cu_seqlens_q.source.data_ptr() + last_req + 1)
    causal_k_limit = ntl.maximum(0, last_k_len + q_end_row - last_q_end + 1)

    head_dims = ntl.arange(0, 128)
    q_rows = q_start + ntl.arange(0, 128)
    kv_cols = ntl.arange(0, 32)
    safe_q_rows = ntl.minimum(q_rows, total_tokens - 1)
    q_tile = ntl.load(
        query.source.data_ptr()
        + (safe_q_rows * query_pitch + head_idx * 128)[:, None]
        + head_dims[None, :]
    )

    running_max = ntl.full((128,), -1e20, dtype=ntl.float32)
    running_sum = ntl.zeros((128,), dtype=ntl.float32)
    acc = ntl.zeros((128, 128), dtype=ntl.float32)

    start_step = first_req * max_tiles
    end_step = last_req * max_tiles + (causal_k_limit + 31) // 32
    for step in range(start_step, end_step):
        req_idx = step // max_tiles
        kv_pos = (step % max_tiles) * 32
        req_q_start = ntl.load(cu_seqlens_q.source.data_ptr() + req_idx)
        req_q_end = ntl.load(cu_seqlens_q.source.data_ptr() + req_idx + 1)
        req_k_len = (
            ntl.load(cu_seqlens_k.source.data_ptr() + req_idx + 1)
            - ntl.load(cu_seqlens_k.source.data_ptr() + req_idx)
        )
        max_page = ntl.maximum(0, (req_k_len - 1) // 256)
        page_id = ntl.load(
            block_table.source.data_ptr()
            + req_idx * table_pitch
            + ntl.minimum(kv_pos // 256, max_page)
        ).to(ntl.int64)
        kv_base = ((page_id * 256 + kv_pos % 256) * 4 + head_idx // 7) * 128

        k_tile_t = ntl.load(
            k_cache.source.data_ptr()
            + kv_base
            + head_dims[:, None]
            + kv_cols[None, :] * 512
        )
        v_tile = ntl.load(
            v_cache.source.data_ptr()
            + kv_base
            + kv_cols[:, None] * 512
            + head_dims[None, :]
        )

        valid = (
            (q_rows[:, None] >= req_q_start)
            & (q_rows[:, None] < req_q_end)
            & (kv_pos + kv_cols[None, :] < req_k_len)
            & (kv_pos + kv_cols[None, :] <= req_k_len + q_rows[:, None] - req_q_end)
        )
        scores = ntl.where(valid, ntl.dot(q_tile, k_tile_t) * 0.08838834764831845, -1e20)

        new_max = ntl.maximum(running_max, ntl.max(scores, 1))
        probs = ntl.where(
            valid,
            ntl.exp2((scores - new_max[:, None]) * 1.44269504089),
            0.0,
        )
        rescale = ntl.exp2((running_max - new_max) * 1.44269504089)
        acc = acc * rescale[:, None] + ntl.dot(probs.to(ntl.{ntl_dtype}), v_tile)
        running_sum = running_sum * rescale + ntl.sum(probs, 1)
        running_max = new_max

    out = acc / ntl.maximum(running_sum, 1e-20)[:, None]
"""


def _make_tensor(shape, dtype):
    return nt.Tensor(shape=shape, dtype=dtype, other=0)


def emit(out_dir, dtypes):
    """Export Split-KV Decode (S=4/S=16), Vision Dense FA, and Paged Prefill."""
    exported = []
    shared_dim = nt.Tensor(1).shape[0]

    for num_splits in (4, 16):
        merge_mod = materialize_recipe(
            out_dir,
            f"decode_merge_s{num_splits}",
            _DECODE_MERGE_TEMPLATE.format(num_splits=num_splits),
        )

        for nt_dtype, suffix in dtypes:
            ntl_dtype = "bfloat16" if suffix == "bf16" else "float16"
            split_mod = materialize_recipe(
                out_dir,
                f"decode_split_s{num_splits}_{suffix}",
                _DECODE_SPLIT_TEMPLATE.format(
                    num_splits=num_splits,
                    programs_per_batch=4 * num_splits,
                    num_splits_minus_1=num_splits - 1,
                    ntl_dtype=ntl_dtype,
                ),
            )
            split_name = f"nt_moore_decode_split_s{num_splits}_{suffix}"
            split_specs = [
                _make_tensor((shared_dim, 1, 1), dt)
                for dt in (nt_dtype,) * 3 + (nt.int32,) * 2
            ] + [
                _make_tensor((), nt.int64),
                _make_tensor((), nt.int64),
                _make_tensor((shared_dim, 7, 128), nt.float32),
                _make_tensor((shared_dim, 7, 1), nt.float32),
            ]
            split_const_strides = {(i, axis): 0 for i in range(5) for axis in range(3)}
            split_const_strides.update({(7, 2): 1, (8, 1): 1, (8, 2): 1})
            split_artifact = lower(
                split_mod.split_layout,
                split_mod.split_decode,
                split_specs,
                backend="triton",
                kernel_name=split_name,
                max_num_configs=1,
            )
            moore_aot.export_moore(
                split_artifact,
                out_dir,
                num_warps=1,
                num_stages=1,
                const_strides=split_const_strides,
                en_wmma=True,
            )
            exported.append(split_name)

            merge_name = f"nt_moore_decode_merge_s{num_splits}_{suffix}"
            merge_specs = [
                _make_tensor((shared_dim, 128), dt)
                for dt in (nt.float32, nt.float32, nt_dtype)
            ]
            merge_artifact = lower(
                merge_mod.merge_layout,
                merge_mod.merge_splits,
                merge_specs,
                backend="triton",
                kernel_name=merge_name,
                max_num_configs=1,
            )
            moore_aot.export_moore(
                merge_artifact,
                out_dir,
                block=128,
                num_warps=1,
                num_stages=1,
                const_strides={(0, 0): 0, (0, 1): 0, (1, 0): 0, (1, 1): 0, (2, 1): 1},
                en_wmma=False,
            )
            exported.append(merge_name)

    batch_sym = nt.Tensor(1).shape[0]
    seq_sym = nt.Tensor(1).shape[0]

    for nt_dtype, suffix in dtypes:
        ntl_dtype = "bfloat16" if suffix == "bf16" else "float16"
        vision_mod = materialize_recipe(
            out_dir,
            f"vision_dense_{suffix}",
            _VISION_DENSE_TEMPLATE.format(ntl_dtype=ntl_dtype),
        )
        vision_name = f"nt_moore_vision_dense_{suffix}"
        vision_specs = [
            _make_tensor((batch_sym, 16, seq_sym, 72), nt_dtype),
            _make_tensor((batch_sym, 16, seq_sym, 72), nt_dtype),
            _make_tensor((batch_sym, 16, seq_sym, 72), nt_dtype),
            _make_tensor((), nt.int64),
            _make_tensor((), nt.int64),
            _make_tensor((batch_sym, 16, seq_sym, 72), nt_dtype),
        ]
        vision_const_strides = {(i, axis): 0 for i in range(3) for axis in range(4)}
        vision_const_strides[(5, 3)] = 1
        vision_artifact = lower(
            vision_mod.vision_layout,
            vision_mod.vision_dense_attn,
            vision_specs,
            backend="triton",
            kernel_name=vision_name,
            max_num_configs=1,
        )
        moore_aot.export_moore(
            vision_artifact,
            out_dir,
            num_warps=4,
            num_stages=1,
            const_strides=vision_const_strides,
            aligned_inputs=(0, 1, 2, 5),
            constexpr_params={(5, "strides", 1): 72, (5, "strides", 2): 1152},
            en_wmma=True,
        )
        exported.append(vision_name)

    for nt_dtype, suffix in dtypes:
        ntl_dtype = "bfloat16" if suffix == "bf16" else "float16"
        prefill_mod = materialize_recipe(
            out_dir,
            f"paged_prefill_{suffix}",
            _PAGED_PREFILL_TEMPLATE.format(ntl_dtype=ntl_dtype),
        )
        prefill_name = f"nt_moore_paged_prefill_{suffix}"
        prefill_specs = (
            [
                _make_tensor((28, shared_dim, 128), dt)
                for dt in (nt_dtype, nt_dtype, nt_dtype, nt.int32, nt.int32, nt.int32)
            ]
            + [_make_tensor((), nt.int64) for _ in range(5)]
            + [_make_tensor((28, shared_dim, 128), nt_dtype)]
        )
        prefill_const_strides = {(i, axis): 0 for i in range(6) for axis in range(3)}
        prefill_const_strides[(11, 2)] = 1
        prefill_artifact = lower(
            prefill_mod.prefill_layout,
            prefill_mod.paged_prefill,
            prefill_specs,
            backend="triton",
            kernel_name=prefill_name,
            max_num_configs=1,
        )
        moore_aot.export_moore(
            prefill_artifact,
            out_dir,
            num_warps=4,
            num_stages=2,
            const_strides=prefill_const_strides,
            constexpr_params={(11, "strides", 0): 128, (11, "strides", 1): 3584},
            en_wmma=True,
        )
        exported.append(prefill_name)

    return exported
