"""Split-KV paged decode attention recipes for MetaX C500 (MACA).

Input layout and formula:
  - q:                [B, 1, 28, 128] (7 Q heads per KV head, dynamic batch stride q_pitch)
  - k_cache, v_cache: [num_blocks, 256, 4, 128] contiguous paged KV cache
  - block_table:      [B, pitch] int32 physical block IDs (promoted to int64 before indexing)
  - cache_seqlens:    [B] int32 active KV lengths per request
  - Split stage computes partial online-softmax outputs + LSE across num_splits in {4, 16};
    Merge stage combines splits into out[B, 1, 28, 128] with zero stream synchronizations.
"""

import importlib.util
from pathlib import Path

import ninetoothed as nt
from ninetoothed.backends.materializers import metax_aot
from ninetoothed.compiler import lower

_SPLIT_TEMPLATE = """
import ninetoothed.language as ntl


def split_layout(q, k, v, tab, lens, pitch, q_pitch, part, lse):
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


def split_decode(q, k, v, tab, lens, pitch, q_pitch, part, lse):
    pid = ntl.program_id(0)
    batch_idx = pid // {programs_per_batch}
    head = (pid // {num_splits}) % 4
    split = pid % {num_splits}
    rows = ntl.arange(0, 16)
    ds = ntl.arange(0, 128)
    cols = ntl.arange(0, 32)
    length = ntl.load(lens.source.data_ptr() + batch_idx)
    query = ntl.load(
        q.source.data_ptr()
        + (batch_idx * q_pitch + (head * 7 + ntl.minimum(rows, 6))[:, None] * 128 + ds[None, :])
    )
    peak = ntl.full((16,), -1e20, dtype=ntl.float32)
    den = ntl.zeros((16,), dtype=ntl.float32)
    acc = ntl.zeros((16, 128), dtype=ntl.float32)
    total_tiles = (length + 31) // 32
    steps = ntl.maximum(0, (total_tiles + {num_splits_minus_1} - split) // {num_splits})
    for step in range(0, steps):
        tile_idx = split + step * {num_splits}
        pos = tile_idx * 32
        page_id = ntl.load(tab.source.data_ptr() + batch_idx * pitch + pos // 256).to(ntl.int64)
        base = (page_id * 256 * 4 + head) * 128
        offsets = (pos % 256) + cols
        kt = ntl.load(k.source.data_ptr() + base + ds[:, None] + offsets[None, :] * 512)
        val = ntl.load(v.source.data_ptr() + base + offsets[:, None] * 512 + ds[None, :])
        score = ntl.dot(query, kt) * 0.08838834764831845
        valid = (pos + cols[None, :]) < length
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


def merge_layout(part, stats, out):
    def tiled(tensor):
        tiled_t = tensor.tile((1, 128))
        tiled_t.dtype = tiled_t.dtype.squeeze(0)
        return tiled_t

    return tiled(part), tiled(stats), tiled(out)


def merge_splits(part, stats, out):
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


def _materialize_recipe(out_dir: Path, name: str, source: str):
    path = out_dir / f"_{name}_recipe.py"
    path.write_text(source, encoding="utf-8")
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    return module


def emit(out_dir, dtypes):
    """Export BF16/FP16 Split-KV paged decode split and merge kernels (S4 & S16)."""
    out_path = Path(out_dir)
    shared_dim = nt.Tensor(1).shape[0]
    exported = []

    def make_tensor(shape, dtype):
        return nt.Tensor(shape=shape, dtype=dtype, other=0)

    for num_splits in (4, 16):
        merge_mod = _materialize_recipe(
            out_path,
            f"decode_merge_s{num_splits}",
            _MERGE_TEMPLATE.format(num_splits=num_splits),
        )

        for nt_dtype, suffix in dtypes:
            ntl_dtype = "bfloat16" if suffix == "bf16" else "float16"
            split_mod = _materialize_recipe(
                out_path,
                f"decode_split_s{num_splits}_{suffix}",
                _SPLIT_TEMPLATE.format(
                    num_splits=num_splits,
                    programs_per_batch=4 * num_splits,
                    num_splits_minus_1=num_splits - 1,
                    ntl_dtype=ntl_dtype,
                ),
            )

            split_name = f"nt_metax_decode_split_s{num_splits}_{suffix}"
            split_specs = [
                make_tensor((shared_dim, 1, 1), dt)
                for dt in (nt_dtype, nt_dtype, nt_dtype, nt.int32, nt.int32)
            ] + [
                make_tensor((), nt.int64),
                make_tensor((), nt.int64),
                make_tensor((shared_dim, 7, 128), nt.float32),
                make_tensor((shared_dim, 7, 1), nt.float32),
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
            metax_aot.export_metax(
                split_artifact,
                out_path,
                num_warps=2,
                num_stages=1,
                const_strides=split_const_strides,
                aligned_inputs=(0, 1, 2, 7, 8),
            )
            exported.append(split_name)

            merge_name = f"nt_metax_decode_merge_s{num_splits}_{suffix}"
            merge_specs = [
                make_tensor((shared_dim, 128), dt)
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
            metax_aot.export_metax(
                merge_artifact,
                out_path,
                block=128,
                num_warps=2,
                num_stages=1,
                const_strides={(0, 0): 0, (0, 1): 0, (1, 0): 0, (1, 1): 0, (2, 1): 1},
                aligned_inputs=(0, 1, 2),
            )
            exported.append(merge_name)

    return exported
