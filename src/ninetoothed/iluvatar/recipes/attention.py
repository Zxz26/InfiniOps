"""Attention recipes for Iluvatar BI-V150 (ivcore11, Wave64).

Covers three attention paths from single parameterized templates (BF16/FP16):
  1. Paged causal GQA prefill (7:1 ratio, kv_heads in {2, 4}, head_dim=128, page=256)
  2. Split-KV paged GQA decode + merge (kv_heads in {2, 4}, splits in {4, 16})
  3. Dense non-causal SigLIP vision attention (16 heads x 72 head_dim)
"""

import importlib.util
from pathlib import Path

import ninetoothed as nt
from ninetoothed.backends.materializers import iluvatar_aot
from ninetoothed.compiler import lower

_PREFILL_TEMPLATE = """
import ninetoothed.language as ntl


def layout(q, k, v, cq, ck, table, batch, pitch, total, max_tiles, q_pitch, out):
    def tile(t):
        z = t.tile((1, 64, 128))
        z.dtype = z.dtype.squeeze(0)
        return z

    return (
        tile(q),
        tile(k),
        tile(v),
        tile(cq),
        tile(ck),
        tile(table),
        batch,
        pitch,
        total,
        max_tiles,
        q_pitch,
        tile(out),
    )


def prefill(q, k, v, cq, ck, table, batch, pitch, total, max_tiles, q_pitch, out):
    pid = ntl.program_id(0)
    chunks = (total + 63) // 64
    qstart = (pid % chunks) * 64
    head = pid // chunks
    end = ntl.minimum(qstart + 63, total - 1)

    first = 0
    last = 0
    for b in range(1, batch):
        boundary = ntl.load(cq.source.data_ptr() + b)
        first = first + (qstart >= boundary).to(ntl.int32)
        last = last + (end >= boundary).to(ntl.int32)

    k_end = ntl.load(ck.source.data_ptr() + last + 1) - ntl.load(ck.source.data_ptr() + last)
    q_end = ntl.load(cq.source.data_ptr() + last + 1)
    limit = ntl.maximum(0, k_end + end - q_end + 1)

    ds = ntl.arange(0, 128)
    rows = qstart + ntl.arange(0, 64)
    cols = ntl.arange(0, 64)
    query = ntl.load(
        q.source.data_ptr()
        + (ntl.minimum(rows, total - 1) * q_pitch + head * 128)[:, None]
        + ds[None, :]
    )

    peak = ntl.full((64,), -1e20, dtype=ntl.float32)
    acc = ntl.zeros((64, 128), dtype=ntl.float32)
    den = ntl.zeros((64,), dtype=ntl.float32)

    for step in range(first * max_tiles, last * max_tiles + (limit + 63) // 64):
        req = step // max_tiles
        pos = (step % max_tiles) * 64
        qs = ntl.load(cq.source.data_ptr() + req)
        qe = ntl.load(cq.source.data_ptr() + req + 1)
        length = ntl.load(ck.source.data_ptr() + req + 1) - ntl.load(ck.source.data_ptr() + req)
        page_idx = ntl.minimum(pos // 256, ntl.maximum(0, (length - 1) // 256))
        # Cast page id to int64 so large KV caches never overflow 32-bit offsets.
        page = ntl.load(table.source.data_ptr() + req * pitch + page_idx).to(ntl.int64)
        base = ((page * 256 + pos % 256) * {kv_heads} + head // 7) * 128
        key = ntl.load(k.source.data_ptr() + base + ds[:, None] + cols[None, :] * {kv_tok_stride})
        value = ntl.load(v.source.data_ptr() + base + cols[:, None] * {kv_tok_stride} + ds[None, :])
        valid = (
            (rows[:, None] >= qs)
            & (rows[:, None] < qe)
            & (pos + cols[None, :] < length)
            & (pos + cols[None, :] <= length + rows[:, None] - qe)
        )
        score = ntl.where(valid, ntl.dot(query, key) * 0.08838834764831845, -1e20)
        maximum = ntl.maximum(peak, ntl.max(score, 1))
        prob = ntl.where(valid, ntl.exp2((score - maximum[:, None]) * 1.44269504089), 0.0)
        alpha = ntl.exp2((peak - maximum) * 1.44269504089)
        acc = acc * alpha[:, None] + ntl.dot(prob.to(ntl.{ntl_dtype}), value)
        den = den * alpha + ntl.sum(prob, 1)
        peak = maximum

    out = acc / ntl.maximum(den, 1e-20)[:, None]
"""

_SPLIT_TEMPLATE = """
import ninetoothed.language as ntl


def layout(q, k, v, tab, lens, pitch, q_pitch, part, lse):
    def tiled(t):
        a = t.tile((1, 16, 128))
        a.dtype = a.dtype.squeeze(0)
        return a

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


def decode(q, k, v, tab, lens, pitch, q_pitch, part, lse):
    pid = ntl.program_id(0)
    batch = pid // {progs_per_batch}
    head = (pid // {num_splits}) % {kv_heads}
    split = pid % {num_splits}

    rows = ntl.arange(0, 16)
    ds = ntl.arange(0, 128)
    cols = ntl.arange(0, 32)
    length = ntl.load(lens.source.data_ptr() + batch)
    query = ntl.load(
        q.source.data_ptr()
        + (batch * q_pitch + (head * 7 + ntl.minimum(rows, 6))[:, None] * 128 + ds[None, :])
    )

    peak = ntl.full((16,), -1e20, dtype=ntl.float32)
    den = ntl.zeros((16,), dtype=ntl.float32)
    acc = ntl.zeros((16, 128), dtype=ntl.float32)

    total_tiles = (length + 31) // 32
    tiles_per_split = (total_tiles + {num_splits} - 1) // {num_splits}
    start_tile = split * tiles_per_split
    end_tile = ntl.minimum(start_tile + tiles_per_split, total_tiles)

    for tile_idx in range(start_tile, end_tile):
        page = tile_idx // 8
        # Cast page id to int64 to avoid 32-bit element offset overflow.
        page_id = ntl.load(tab.source.data_ptr() + batch * pitch + page).to(ntl.int64)
        base = (page_id * 256 * {kv_heads} + head) * 128
        offsets = (tile_idx % 8) * 32 + cols
        kt = ntl.load(k.source.data_ptr() + base + ds[:, None] + offsets[None, :] * {kv_tok_stride})
        val = ntl.load(
            v.source.data_ptr() + base + offsets[:, None] * {kv_tok_stride} + ds[None, :]
        )
        score = ntl.dot(query, kt) * 0.08838834764831845
        valid = page * 256 + offsets[None, :] < length
        score = ntl.where(valid, score, -1e20)
        maximum = ntl.maximum(peak, ntl.max(score, 1))
        prob = ntl.where(valid, ntl.exp2((score - maximum[:, None]) * 1.44269504089), 0.0)
        alpha = ntl.exp2((peak - maximum) * 1.44269504089)
        acc = acc * alpha[:, None] + ntl.dot(prob.to(ntl.{ntl_dtype}), val)
        den = den * alpha + ntl.sum(prob, 1)
        peak = maximum

    part = ntl.where(den[:, None] > 0.0, acc / ntl.maximum(den, 1e-20)[:, None], 0.0)
    lse_vec = ntl.where(
        den > 0.0,
        peak + ntl.log2(ntl.maximum(den, 1e-20)) * 0.6931471805599453,
        -1e20,
    )
    lse = lse_vec[:, None] + ntl.zeros((16, 128), dtype=ntl.float32)
"""

_MERGE_TEMPLATE = """
import ninetoothed.language as ntl


def layout(part, stats, out):
    def tile(t):
        z = t.tile((1, 128))
        z.dtype = z.dtype.squeeze(0)
        return z

    return tile(part), tile(stats), tile(out)


def merge(part, stats, out):
    head_idx = ntl.program_id(0)
    kv_group = head_idx // 7
    q_in_group = head_idx % 7
    ds = ntl.arange(0, 128)
    peak = ntl.full((), -1e20, dtype=ntl.float32)
    den = ntl.full((), 0.0, dtype=ntl.float32)
    acc = ntl.zeros((128,), dtype=ntl.float32)
    for sp in range(0, {num_splits}):
        row = (kv_group * {num_splits} + sp) * 7 + q_in_group
        ls = ntl.load(stats.source.data_ptr() + row)
        ys = ntl.load(part.source.data_ptr() + row * 128 + ds)
        new_peak = ntl.maximum(peak, ls)
        a_old = ntl.where(den > 0.0, ntl.exp2((peak - new_peak) * 1.44269504089), 0.0)
        a_new = ntl.where(ls > -1e19, ntl.exp2((ls - new_peak) * 1.44269504089), 0.0)
        acc = acc * a_old + ys * a_new
        den = den * a_old + a_new
        peak = new_peak
    out = acc / ntl.maximum(den, 1e-20)
"""

_VISION_TEMPLATE = """
import ninetoothed.language as ntl


def layout(q, k, v, length, o):
    def row(t):
        a = t.tile((1, 1, 64, 128))
        a.dtype = a.dtype.squeeze((0, 1))
        return a

    qa = row(q)

    def blocks(t):
        a = t.tile((1, 1, 32, 128)).tile((1, 1, -1, -1)).expand((-1, -1, qa.shape[-2], -1))
        a.dtype = a.dtype.squeeze((0, 1, 3))
        a.dtype.dtype = a.dtype.dtype.squeeze((0, 1))
        return a

    return qa, blocks(k), blocks(v), length, row(o)


def dense(q, k, v, length, o):
    acc = ntl.zeros(q.shape, dtype=ntl.float32)
    den = ntl.full((q.shape[0],), 0.0, dtype=ntl.float32)
    peak = ntl.full((q.shape[0],), -1e20, dtype=ntl.float32)
    for i in range(k.shape[0]):
        score = ntl.dot(q, ntl.trans(k[i])) * 0.11785113019775792
        score = ntl.where(k[i].offsets(-2)[None, :] < length, score, -1e20)
        maximum = ntl.maximum(peak, ntl.max(score, 1))
        prob = ntl.exp2((score - maximum[:, None]) * 1.44269504089)
        alpha = ntl.exp2((peak - maximum) * 1.44269504089)
        acc = acc * alpha[:, None] + ntl.dot(prob.to(ntl.{ntl_dtype}), v[i])
        den = den * alpha + ntl.sum(prob, 1)
        peak = maximum
    o = acc / den[:, None]
"""


def _materialize(out_dir: Path, name: str, source: str):
    path = out_dir / f"_{name}_recipe.py"
    path.write_text(source, encoding="utf-8")
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    return module


def emit(out_dir: Path, dtypes):
    """Export all Iluvatar attention kernels (BF16/FP16)."""
    exported = []
    shared_dim = nt.Tensor(1).shape[0]

    def make_tensor(shape, dtype):
        return nt.Tensor(shape=shape, dtype=dtype, other=0)

    # Export paged causal GQA prefill with `kv_heads=2` at TP=2 or
    # `kv_heads=4` at TP=1.
    for kv_heads in (2, 4):
        q_heads = kv_heads * 7

        for nt_dtype, suffix in dtypes:
            ntl_dtype = "bfloat16" if suffix == "bf16" else "float16"
            mod = _materialize(
                out_dir,
                f"prefill_kv{kv_heads}_{suffix}",
                _PREFILL_TEMPLATE.format(
                    kv_heads=kv_heads,
                    kv_tok_stride=kv_heads * 128,
                    ntl_dtype=ntl_dtype,
                ),
            )
            name = f"nt_iluvatar_prefill_kv{kv_heads}_{suffix}"
            specs = (
                [
                    make_tensor((q_heads, shared_dim, 128), d)
                    for d in (
                        nt_dtype,
                        nt_dtype,
                        nt_dtype,
                        nt.int32,
                        nt.int32,
                        nt.int32,
                    )
                ]
                + [make_tensor((), nt.int64) for _ in range(5)]
                + [make_tensor((q_heads, shared_dim, 128), nt_dtype)]
            )
            artifact = lower(
                mod.layout,
                mod.prefill,
                specs,
                backend="triton",
                kernel_name=name,
                max_num_configs=1,
            )
            iluvatar_aot.export_iluvatar(
                artifact,
                out_dir,
                num_warps=8,
                num_stages=1,
                constexpr_params={
                    (11, "strides", 0): 128,
                    (11, "strides", 1): q_heads * 128,
                },
                const_strides={(11, 2): 1},
            )
            exported.append(name)

    # Export Split-KV paged GQA decode with 16 splits and four warps for
    # small batches, or four splits and two warps for large batches.
    split_const = {(i, j): 0 for i in range(5) for j in range(3)}
    split_const.update({(7, 2): 1, (8, 1): 1, (8, 2): 1})

    for num_splits, split_warps in ((4, 2), (16, 4)):
        merge_mod = _materialize(
            out_dir,
            f"decode_merge_s{num_splits}",
            _MERGE_TEMPLATE.format(num_splits=num_splits),
        )

        for nt_dtype, suffix in dtypes:
            ntl_dtype = "bfloat16" if suffix == "bf16" else "float16"

            for kv_heads in (2, 4):
                split_mod = _materialize(
                    out_dir,
                    f"decode_split_kv{kv_heads}_s{num_splits}_{suffix}",
                    _SPLIT_TEMPLATE.format(
                        kv_heads=kv_heads,
                        kv_tok_stride=kv_heads * 128,
                        num_splits=num_splits,
                        progs_per_batch=kv_heads * num_splits,
                        ntl_dtype=ntl_dtype,
                    ),
                )
                split_name = (
                    f"nt_iluvatar_decode_split_kv{kv_heads}_s{num_splits}_{suffix}"
                )
                split_specs = [
                    make_tensor((shared_dim, 1, 1), d)
                    for d in (nt_dtype, nt_dtype, nt_dtype, nt.int32, nt.int32)
                ] + [
                    make_tensor((), nt.int64),
                    make_tensor((), nt.int64),
                    make_tensor((shared_dim, 7, 128), nt.float32),
                    make_tensor((shared_dim, 7, 1), nt.float32),
                ]
                split_art = lower(
                    split_mod.layout,
                    split_mod.decode,
                    split_specs,
                    backend="triton",
                    kernel_name=split_name,
                    max_num_configs=1,
                )
                iluvatar_aot.export_iluvatar(
                    split_art,
                    out_dir,
                    const_strides=split_const,
                    num_warps=split_warps,
                    num_stages=1,
                )
                exported.append(split_name)

            merge_name = f"nt_iluvatar_decode_merge_s{num_splits}_{suffix}"
            merge_specs = [
                make_tensor((shared_dim, 128), d)
                for d in (nt.float32, nt.float32, nt_dtype)
            ]
            merge_art = lower(
                merge_mod.layout,
                merge_mod.merge,
                merge_specs,
                backend="triton",
                kernel_name=merge_name,
                max_num_configs=1,
            )
            iluvatar_aot.export_iluvatar(
                merge_art,
                out_dir,
                block=128,
                const_strides={(0, 0): 0, (0, 1): 0, (1, 0): 0, (1, 1): 0, (2, 1): 1},
                num_warps=2,
                num_stages=1,
            )
            exported.append(merge_name)

    # Export dense non-causal SigLIP vision attention for 16 heads with
    # `head_dim=72`.
    vision_fixed = {}

    for idx in (0, 1, 2, 4):
        vision_fixed[(idx, "sizes", 1)] = 16
        vision_fixed[(idx, "sizes", 3)] = 72
        vision_fixed[(idx, "strides", 1)] = 72
        vision_fixed[(idx, "strides", 2)] = 1152 if idx == 4 else 3456

    for nt_dtype, suffix in dtypes:
        ntl_dtype = "bfloat16" if suffix == "bf16" else "float16"
        vis_mod = _materialize(
            out_dir,
            f"vision_{suffix}",
            _VISION_TEMPLATE.format(ntl_dtype=ntl_dtype),
        )
        vis_name = f"nt_iluvatar_vision_{suffix}"
        t4 = lambda d=nt_dtype: nt.Tensor(4, dtype=d, other=0)  # noqa: E731
        vis_specs = [t4(), t4(), t4(), nt.Tensor(0, dtype=nt.int64), t4()]
        vis_art = lower(
            vis_mod.layout,
            vis_mod.dense,
            vis_specs,
            backend="triton",
            kernel_name=vis_name,
            max_num_configs=1,
        )
        iluvatar_aot.export_iluvatar(
            vis_art,
            out_dir,
            block=256,
            const_strides={(idx, 3): 1 for idx in (0, 1, 2, 4)},
            constexpr_params=vision_fixed,
            aligned_inputs=(0, 1, 2, 4),
            num_warps=8,
            num_stages=1,
        )
        exported.append(vis_name)

    return exported
