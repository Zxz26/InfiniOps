"""Split-KV paged decode and SigLIP vision attention NineToothed Triton AOT recipes.

Covers two attention paths under `FlashAttnWithKvcache`:
  1. Split-KV paged causal GQA decode + merge (7 Q heads per KV head, head_dim=128,
     page_size=256, num_splits in {4, 8, 16}, block_n in {32, 64}), supporting
     strided (Hygon/MetaX/Moore) and contiguous (Iluvatar) tile schedules.
  2. Dense non-causal SigLIP vision attention (16 heads x 72 head_dim, packed QKV
     token stride 3456), supporting declarative 64x32 (Iluvatar) and explicit
     128x32 WMMA (Moore) variants.
"""

import ninetoothed as nt
import ninetoothed.language as ntl

from triton_builder import KernelSpec


def _make_tensor(shape, dtype):
    return nt.Tensor(shape=shape, dtype=dtype, other=0)


def _split_layout(q, k, v, tab, lens, pitch, q_pitch, part, lse):
    def tiled(tensor):
        tiled_t = tensor.tile((1, 16, 128))
        tiled_t.dtype = tiled_t.dtype.squeeze(0)
        return tiled_t

    return (
        tiled(q),
        tiled(k),
        tiled(v),
        tiled(tab),
        tiled(lens),
        pitch,
        q_pitch,
        tiled(part),
        tiled(lse),
    )


def _split_decode_strided_body(
    q,
    k,
    v,
    tab,
    lens,
    pitch,
    q_pitch,
    part,
    lse,
    kv_heads,
    num_splits,
    programs_per_batch,
    num_splits_minus_1,
    kv_tok_stride,
    block_n,
    block_n_minus_1,
):
    pid = ntl.program_id(0)
    batch_idx = pid // programs_per_batch
    head = (pid // num_splits) % kv_heads
    split = pid % num_splits
    rows = ntl.arange(0, 16)
    ds = ntl.arange(0, 128)
    cols = ntl.arange(0, block_n)
    length = ntl.load(lens.source.data_ptr() + batch_idx)
    query = ntl.load(
        q.source.data_ptr()
        + (
            batch_idx * q_pitch
            + (head * 7 + ntl.minimum(rows, 6))[:, None] * 128
            + ds[None, :]
        )
    )
    peak = ntl.full((16,), -1e20, dtype=ntl.float32)
    den = ntl.zeros((16,), dtype=ntl.float32)
    acc = ntl.zeros((16, 128), dtype=ntl.float32)
    total_tiles = (length + block_n_minus_1) // block_n
    steps = ntl.maximum(0, (total_tiles + num_splits_minus_1 - split) // num_splits)
    for step in range(0, steps):
        tile_idx = split + step * num_splits
        pos = tile_idx * block_n
        page_id = ntl.load(tab.source.data_ptr() + batch_idx * pitch + pos // 256).to(
            ntl.int64
        )
        base = (page_id * 256 * kv_heads + head) * 128
        offsets = (pos % 256) + cols
        kt = ntl.load(
            k.source.data_ptr() + base + ds[:, None] + offsets[None, :] * kv_tok_stride
        )
        val = ntl.load(
            v.source.data_ptr() + base + offsets[:, None] * kv_tok_stride + ds[None, :]
        )
        score = ntl.dot(query, kt) * 0.08838834764831845
        valid = (pos + cols[None, :]) < length
        score = ntl.where(valid, score, -1e20)
        maximum = ntl.maximum(peak, ntl.max(score, 1))
        prob = ntl.where(
            valid,
            ntl.exp2((score - maximum[:, None]) * 1.44269504089),
            0.0,
        )
        alpha = ntl.exp2((peak - maximum) * 1.44269504089)
        acc = acc * alpha[:, None] + ntl.dot(prob.to(q.dtype), val)
        den = den * alpha + ntl.sum(prob, 1)
        peak = maximum
    part = ntl.where(
        den[:, None] > 0.0,
        acc / ntl.maximum(den, 1e-20)[:, None],
        0.0,
    ).to(part.dtype)
    lse_vec = ntl.where(
        den > 0.0,
        peak + ntl.log2(ntl.maximum(den, 1e-20)) * 0.6931471805599453,
        -1e20,
    )
    lse = (lse_vec[:, None] + ntl.zeros((16, 128), dtype=ntl.float32)).to(lse.dtype)


def _split_decode_contiguous_body(
    q,
    k,
    v,
    tab,
    lens,
    pitch,
    q_pitch,
    part,
    lse,
    kv_heads,
    num_splits,
    programs_per_batch,
    kv_tok_stride,
    block_n,
    block_n_minus_1,
    tiles_per_page,
):
    pid = ntl.program_id(0)
    batch_idx = pid // programs_per_batch
    head = (pid // num_splits) % kv_heads
    split = pid % num_splits
    rows = ntl.arange(0, 16)
    ds = ntl.arange(0, 128)
    cols = ntl.arange(0, block_n)
    length = ntl.load(lens.source.data_ptr() + batch_idx)
    query = ntl.load(
        q.source.data_ptr()
        + (
            batch_idx * q_pitch
            + (head * 7 + ntl.minimum(rows, 6))[:, None] * 128
            + ds[None, :]
        )
    )
    peak = ntl.full((16,), -1e20, dtype=ntl.float32)
    den = ntl.zeros((16,), dtype=ntl.float32)
    acc = ntl.zeros((16, 128), dtype=ntl.float32)
    total_tiles = (length + block_n_minus_1) // block_n
    tiles_per_split = (total_tiles + num_splits - 1) // num_splits
    start_tile = split * tiles_per_split
    end_tile = ntl.minimum(start_tile + tiles_per_split, total_tiles)
    for tile_idx in range(start_tile, end_tile):
        page = tile_idx // tiles_per_page
        page_id = ntl.load(tab.source.data_ptr() + batch_idx * pitch + page).to(
            ntl.int64
        )
        base = (page_id * 256 * kv_heads + head) * 128
        offsets = (tile_idx % tiles_per_page) * block_n + cols
        kt = ntl.load(
            k.source.data_ptr() + base + ds[:, None] + offsets[None, :] * kv_tok_stride
        )
        val = ntl.load(
            v.source.data_ptr() + base + offsets[:, None] * kv_tok_stride + ds[None, :]
        )
        score = ntl.dot(query, kt) * 0.08838834764831845
        valid = page * 256 + offsets[None, :] < length
        score = ntl.where(valid, score, -1e20)
        maximum = ntl.maximum(peak, ntl.max(score, 1))
        prob = ntl.where(
            valid,
            ntl.exp2((score - maximum[:, None]) * 1.44269504089),
            0.0,
        )
        alpha = ntl.exp2((peak - maximum) * 1.44269504089)
        acc = acc * alpha[:, None] + ntl.dot(prob.to(q.dtype), val)
        den = den * alpha + ntl.sum(prob, 1)
        peak = maximum
    part = ntl.where(
        den[:, None] > 0.0,
        acc / ntl.maximum(den, 1e-20)[:, None],
        0.0,
    ).to(part.dtype)
    lse_vec = ntl.where(
        den > 0.0,
        peak + ntl.log2(ntl.maximum(den, 1e-20)) * 0.6931471805599453,
        -1e20,
    )
    lse = (lse_vec[:, None] + ntl.zeros((16, 128), dtype=ntl.float32)).to(lse.dtype)


def _split_strided_kv4_s4_bn32(q, k, v, tab, lens, pitch, q_pitch, part, lse):
    _split_decode_strided_body(
        q, k, v, tab, lens, pitch, q_pitch, part, lse, 4, 4, 16, 3, 512, 32, 31
    )


def _split_strided_kv4_s8_bn32(q, k, v, tab, lens, pitch, q_pitch, part, lse):
    _split_decode_strided_body(
        q, k, v, tab, lens, pitch, q_pitch, part, lse, 4, 8, 32, 7, 512, 32, 31
    )


def _split_strided_kv4_s16_bn32(q, k, v, tab, lens, pitch, q_pitch, part, lse):
    _split_decode_strided_body(
        q, k, v, tab, lens, pitch, q_pitch, part, lse, 4, 16, 64, 15, 512, 32, 31
    )


def _split_strided_kv4_s4_bn64(q, k, v, tab, lens, pitch, q_pitch, part, lse):
    _split_decode_strided_body(
        q, k, v, tab, lens, pitch, q_pitch, part, lse, 4, 4, 16, 3, 512, 64, 63
    )


def _split_strided_kv4_s8_bn64(q, k, v, tab, lens, pitch, q_pitch, part, lse):
    _split_decode_strided_body(
        q, k, v, tab, lens, pitch, q_pitch, part, lse, 4, 8, 32, 7, 512, 64, 63
    )


def _split_strided_kv4_s16_bn64(q, k, v, tab, lens, pitch, q_pitch, part, lse):
    _split_decode_strided_body(
        q, k, v, tab, lens, pitch, q_pitch, part, lse, 4, 16, 64, 15, 512, 64, 63
    )


def _split_contig_kv2_s4_bn32(q, k, v, tab, lens, pitch, q_pitch, part, lse):
    _split_decode_contiguous_body(
        q, k, v, tab, lens, pitch, q_pitch, part, lse, 2, 4, 8, 256, 32, 31, 8
    )


def _split_contig_kv2_s8_bn32(q, k, v, tab, lens, pitch, q_pitch, part, lse):
    _split_decode_contiguous_body(
        q, k, v, tab, lens, pitch, q_pitch, part, lse, 2, 8, 16, 256, 32, 31, 8
    )


def _split_contig_kv2_s16_bn32(q, k, v, tab, lens, pitch, q_pitch, part, lse):
    _split_decode_contiguous_body(
        q, k, v, tab, lens, pitch, q_pitch, part, lse, 2, 16, 32, 256, 32, 31, 8
    )


def _split_contig_kv4_s4_bn32(q, k, v, tab, lens, pitch, q_pitch, part, lse):
    _split_decode_contiguous_body(
        q, k, v, tab, lens, pitch, q_pitch, part, lse, 4, 4, 16, 512, 32, 31, 8
    )


def _split_contig_kv4_s8_bn32(q, k, v, tab, lens, pitch, q_pitch, part, lse):
    _split_decode_contiguous_body(
        q, k, v, tab, lens, pitch, q_pitch, part, lse, 4, 8, 32, 512, 32, 31, 8
    )


def _split_contig_kv4_s16_bn32(q, k, v, tab, lens, pitch, q_pitch, part, lse):
    _split_decode_contiguous_body(
        q, k, v, tab, lens, pitch, q_pitch, part, lse, 4, 16, 64, 512, 32, 31, 8
    )


def _split_contig_kv2_s4_bn64(q, k, v, tab, lens, pitch, q_pitch, part, lse):
    _split_decode_contiguous_body(
        q, k, v, tab, lens, pitch, q_pitch, part, lse, 2, 4, 8, 256, 64, 63, 4
    )


def _split_contig_kv2_s8_bn64(q, k, v, tab, lens, pitch, q_pitch, part, lse):
    _split_decode_contiguous_body(
        q, k, v, tab, lens, pitch, q_pitch, part, lse, 2, 8, 16, 256, 64, 63, 4
    )


def _split_contig_kv2_s16_bn64(q, k, v, tab, lens, pitch, q_pitch, part, lse):
    _split_decode_contiguous_body(
        q, k, v, tab, lens, pitch, q_pitch, part, lse, 2, 16, 32, 256, 64, 63, 4
    )


def _split_contig_kv4_s4_bn64(q, k, v, tab, lens, pitch, q_pitch, part, lse):
    _split_decode_contiguous_body(
        q, k, v, tab, lens, pitch, q_pitch, part, lse, 4, 4, 16, 512, 64, 63, 4
    )


def _split_contig_kv4_s8_bn64(q, k, v, tab, lens, pitch, q_pitch, part, lse):
    _split_decode_contiguous_body(
        q, k, v, tab, lens, pitch, q_pitch, part, lse, 4, 8, 32, 512, 64, 63, 4
    )


def _split_contig_kv4_s16_bn64(q, k, v, tab, lens, pitch, q_pitch, part, lse):
    _split_decode_contiguous_body(
        q, k, v, tab, lens, pitch, q_pitch, part, lse, 4, 16, 64, 512, 64, 63, 4
    )


_SPLIT_APPS = {
    ("strided", 4, 4, 32): _split_strided_kv4_s4_bn32,
    ("strided", 4, 8, 32): _split_strided_kv4_s8_bn32,
    ("strided", 4, 16, 32): _split_strided_kv4_s16_bn32,
    ("strided", 4, 4, 64): _split_strided_kv4_s4_bn64,
    ("strided", 4, 8, 64): _split_strided_kv4_s8_bn64,
    ("strided", 4, 16, 64): _split_strided_kv4_s16_bn64,
    ("contiguous", 2, 4, 32): _split_contig_kv2_s4_bn32,
    ("contiguous", 2, 8, 32): _split_contig_kv2_s8_bn32,
    ("contiguous", 2, 16, 32): _split_contig_kv2_s16_bn32,
    ("contiguous", 4, 4, 32): _split_contig_kv4_s4_bn32,
    ("contiguous", 4, 8, 32): _split_contig_kv4_s8_bn32,
    ("contiguous", 4, 16, 32): _split_contig_kv4_s16_bn32,
    ("contiguous", 2, 4, 64): _split_contig_kv2_s4_bn64,
    ("contiguous", 2, 8, 64): _split_contig_kv2_s8_bn64,
    ("contiguous", 2, 16, 64): _split_contig_kv2_s16_bn64,
    ("contiguous", 4, 4, 64): _split_contig_kv4_s4_bn64,
    ("contiguous", 4, 8, 64): _split_contig_kv4_s8_bn64,
    ("contiguous", 4, 16, 64): _split_contig_kv4_s16_bn64,
}


def _merge_layout(part, stats, out):
    def tiled(tensor):
        tiled_t = tensor.tile((1, 128))
        tiled_t.dtype = tiled_t.dtype.squeeze(0)
        return tiled_t

    return tiled(part), tiled(stats), tiled(out)


def _merge_splits_body(part, stats, out, num_splits):
    head_idx = ntl.program_id(0)
    kv_group = head_idx // 7
    q_in_group = head_idx % 7
    ds = ntl.arange(0, 128)
    peak = ntl.full((), -1e20, dtype=ntl.float32)
    den = ntl.full((), 0.0, dtype=ntl.float32)
    acc = ntl.zeros((128,), dtype=ntl.float32)
    for sp in range(0, num_splits):
        row = (kv_group * num_splits + sp) * 7 + q_in_group
        ls = ntl.load(stats.source.data_ptr() + row)
        ys = ntl.load(part.source.data_ptr() + row * 128 + ds)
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
    out = (acc / ntl.maximum(den, 1e-20)).to(out.dtype)


def _merge_s4(part, stats, out):
    _merge_splits_body(part, stats, out, 4)


def _merge_s8(part, stats, out):
    _merge_splits_body(part, stats, out, 8)


def _merge_s16(part, stats, out):
    _merge_splits_body(part, stats, out, 16)


_MERGE_APPS = {
    4: _merge_s4,
    8: _merge_s8,
    16: _merge_s16,
}


def _vision_declarative_layout(q, k, v, length, o):
    def row(tensor):
        tiled = tensor.tile((1, 1, 64, 128))
        tiled.dtype = tiled.dtype.squeeze((0, 1))
        return tiled

    qa = row(q)

    def blocks(tensor):
        tiled = (
            tensor.tile((1, 1, 32, 128))
            .tile((1, 1, -1, -1))
            .expand((-1, -1, qa.shape[-2], -1))
        )
        tiled.dtype = tiled.dtype.squeeze((0, 1, 3))
        tiled.dtype.dtype = tiled.dtype.dtype.squeeze((0, 1))
        return tiled

    return qa, blocks(k), blocks(v), length, row(o)


def _vision_declarative_app(q, k, v, length, o):
    acc = ntl.zeros(q.shape, dtype=ntl.float32)
    den = ntl.full((q.shape[0],), 0.0, dtype=ntl.float32)
    peak = ntl.full((q.shape[0],), -1e20, dtype=ntl.float32)
    for i in range(k.shape[0]):
        score = ntl.dot(q, ntl.trans(k[i])) * 0.11785113019775792
        score = ntl.where(k[i].offsets(-2)[None, :] < length, score, -1e20)
        maximum = ntl.maximum(peak, ntl.max(score, 1))
        prob = ntl.exp2((score - maximum[:, None]) * 1.44269504089)
        alpha = ntl.exp2((peak - maximum) * 1.44269504089)
        acc = acc * alpha[:, None] + ntl.dot(prob.to(q.dtype), v[i])
        den = den * alpha + ntl.sum(prob, 1)
        peak = maximum
    o = (acc / den[:, None]).to(o.dtype)


def _vision_wmma_layout(query, key, value, seq_len, batch_stride, out):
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


def _vision_wmma_app(query, key, value, seq_len, batch_stride, out):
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
    ).to(query.dtype)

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
        ).to(query.dtype)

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
        ).to(query.dtype)

        acc = acc * rescale[:, None] + ntl.dot(probs.to(query.dtype), v_tile)
        running_sum = running_sum * rescale + ntl.sum(probs, 1)
        running_max = new_max

    out = (acc / running_sum[:, None]).to(out.dtype)


def _unpack_split_config(entry, default_block_n: int, default_stages: int):
    if len(entry) == 2:
        num_splits, split_warps = entry
        return num_splits, split_warps, default_block_n, default_stages
    if len(entry) == 4:
        return entry
    raise ValueError(f"Expected 2- or 4-tuple split config, got {entry!r}")


def kernel_specs(
    prefix: str,
    dtypes,
    *,
    schedule: str = "strided",
    kv_heads_list: tuple[int, ...] = (4,),
    split_configs: tuple[tuple[int, ...], ...] = ((4, 2), (16, 2)),
    split_block_n: int = 32,
    split_stages: int = 1,
    merge_warps: int = 2,
    split_aligned: tuple[int, ...] = (),
    merge_aligned: tuple[int, ...] = (),
    include_kv_in_name: bool = False,
    split_extra_export_kwargs: dict | None = None,
    merge_extra_export_kwargs: dict | None = None,
    vision_variant: str | None = None,
    vision_warps: int = 8,
    vision_stages: int = 1,
    vision_extra_export_kwargs: dict | None = None,
) -> list[KernelSpec]:
    """Return BF16/FP16 Split-KV decode (+ optional vision FA) KernelSpecs."""
    shared_dim = nt.Tensor(1).shape[0]
    split_const = {(i, axis): 0 for i in range(5) for axis in range(3)}
    split_const.update({(7, 2): 1, (8, 1): 1, (8, 2): 1})
    merge_const = {(0, 0): 0, (0, 1): 0, (1, 0): 0, (1, 1): 0, (2, 1): 1}
    split_extra = dict(split_extra_export_kwargs or {})
    merge_extra = dict(merge_extra_export_kwargs or {})
    specs = []

    for entry in split_configs:
        num_splits, split_warps, block_n, stages = _unpack_split_config(
            entry, split_block_n, split_stages
        )
        merge_app = _MERGE_APPS[num_splits]
        for nt_dtype, suffix in dtypes:
            for kv_heads in kv_heads_list:
                split_name = (
                    f"{prefix}_decode_split_kv{kv_heads}_s{num_splits}_{suffix}"
                    if include_kv_in_name
                    else f"{prefix}_decode_split_s{num_splits}_{suffix}"
                )
                split_tensors = tuple(
                    [
                        _make_tensor((shared_dim, 1, 1), dt)
                        for dt in (nt_dtype, nt_dtype, nt_dtype, nt.int32, nt.int32)
                    ]
                    + [
                        _make_tensor((), nt.int64),
                        _make_tensor((), nt.int64),
                        _make_tensor((shared_dim, 7, 128), nt.float32),
                        _make_tensor((shared_dim, 7, 1), nt.float32),
                    ]
                )
                specs.append(
                    KernelSpec(
                        name=split_name,
                        layout=_split_layout,
                        application=_SPLIT_APPS[
                            (schedule, kv_heads, num_splits, block_n)
                        ],
                        tensors=split_tensors,
                        num_warps=split_warps,
                        num_stages=stages,
                        const_strides=split_const,
                        aligned_inputs=split_aligned,
                        extra_export_kwargs=split_extra,
                    )
                )

            merge_tensors = tuple(
                _make_tensor((shared_dim, 128), dt)
                for dt in (nt.float32, nt.float32, nt_dtype)
            )
            specs.append(
                KernelSpec(
                    name=f"{prefix}_decode_merge_s{num_splits}_{suffix}",
                    layout=_merge_layout,
                    application=merge_app,
                    tensors=merge_tensors,
                    block=128,
                    num_warps=merge_warps,
                    num_stages=1,
                    const_strides=merge_const,
                    aligned_inputs=merge_aligned,
                    extra_export_kwargs=merge_extra,
                )
            )

    if vision_variant == "declarative":
        vision_fixed = {}
        for idx in (0, 1, 2, 4):
            vision_fixed[(idx, "sizes", 1)] = 16
            vision_fixed[(idx, "sizes", 3)] = 72
            vision_fixed[(idx, "strides", 1)] = 72
            vision_fixed[(idx, "strides", 2)] = 1152 if idx == 4 else 3456
        vision_const = {(idx, 3): 1 for idx in (0, 1, 2, 4)}
        for nt_dtype, suffix in dtypes:

            def t4(dt=nt_dtype):
                return nt.Tensor(4, dtype=dt, other=0)

            specs.append(
                KernelSpec(
                    name=f"{prefix}_vision_{suffix}",
                    layout=_vision_declarative_layout,
                    application=_vision_declarative_app,
                    tensors=(t4(), t4(), t4(), nt.Tensor(0, dtype=nt.int64), t4()),
                    block=256,
                    num_warps=vision_warps,
                    num_stages=vision_stages,
                    const_strides=vision_const,
                    aligned_inputs=(0, 1, 2, 4),
                    constexpr_params=vision_fixed,
                    extra_export_kwargs=dict(vision_extra_export_kwargs or {}),
                )
            )
    elif vision_variant == "wmma_128":
        batch_sym = nt.Tensor(1).shape[0]
        seq_sym = nt.Tensor(1).shape[0]
        vision_const = {(i, axis): 0 for i in range(3) for axis in range(4)}
        vision_const[(5, 3)] = 1
        for nt_dtype, suffix in dtypes:
            specs.append(
                KernelSpec(
                    name=f"{prefix}_vision_dense_{suffix}",
                    layout=_vision_wmma_layout,
                    application=_vision_wmma_app,
                    tensors=(
                        _make_tensor((batch_sym, 16, seq_sym, 72), nt_dtype),
                        _make_tensor((batch_sym, 16, seq_sym, 72), nt_dtype),
                        _make_tensor((batch_sym, 16, seq_sym, 72), nt_dtype),
                        _make_tensor((), nt.int64),
                        _make_tensor((), nt.int64),
                        _make_tensor((batch_sym, 16, seq_sym, 72), nt_dtype),
                    ),
                    num_warps=vision_warps,
                    num_stages=vision_stages,
                    const_strides=vision_const,
                    aligned_inputs=(0, 1, 2, 5),
                    constexpr_params={(5, "strides", 1): 72, (5, "strides", 2): 1152},
                    extra_export_kwargs=dict(vision_extra_export_kwargs or {}),
                )
            )
    elif vision_variant is not None:
        raise ValueError(f"Unsupported vision_variant: {vision_variant!r}")

    return specs
