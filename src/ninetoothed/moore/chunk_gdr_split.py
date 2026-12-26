"""Moore Threads recipes for ChunkGatedDeltaRule `kgram`, `inv`, and `wu` stages.

Two MUSA Triton 3.1 / MTT S4000 (mp_22, 128-lane warp) hardware/compiler fixes:
1. `chunk_gdr_kgram`: computes prefix sum `gamma` via 2D lower-triangular
   `ntl.sum` instead of `ntl.cumsum` (avoiding a Triton 3.1 MUSA `tt.scan` to
   2D broadcast layout miscompilation).
2. `chunk_gdr_inv` + `chunk_gdr_wu`: splits `chunk_gdr_inv_wu` across a kernel
   boundary on `a_buf` (avoiding 4x32 sub-wave global memory hazards), runs the
   FP32 16x16 inverse at `num_warps=2` (256 threads = exact 16x16 tile,
   `en_wmma=False`), and enables hardware WMMA (`en_wmma=True`) on the
   BF16/FP16 `[64, 64] @ [64, 128]` `w`/`u` projections.
"""

import ninetoothed as nt
import ninetoothed.language as ntl

from ops.chunk_gated_delta_rule.recipe import (
    _invert_diag_block_16,
    _load_tile_16,
    _s64,
    _store_row_4x16,
    _store_tile_16,
    _t1,
    chunk_gdr_kgram_layout,
)
from triton_builder import KernelSpec

# NineToothed's AST inliner resolves nested helper `_store_tile_16` in this
# module's globals when inlining `_store_row_4x16`.
_INLINED_HELPERS = (_store_tile_16,)


def chunk_gdr_kgram_moore_app(
    k,
    g,
    beta,
    cu_seqlens,
    chunk_offsets,
    chunk_req,
    chunk_local,
    k_buf,
    g_buf,
    l_buf,
    b_req,
    hv,
    group_ratio,
    k_s1,
    k_s2,
    g_s1,
    g_s2,
    b_s1,
    b_s2,
    use_l2norm,
):
    pid = ntl.program_id(0)
    head_v = pid % hv
    cid = pid // hv
    total_chunks = ntl.load(chunk_offsets.source.data_ptr() + b_req).to(ntl.int64)
    if cid < total_chunks:
        req = ntl.load(chunk_req.source.data_ptr() + cid).to(ntl.int64)
        chk = ntl.load(chunk_local.source.data_ptr() + cid).to(ntl.int64)
        head_k = head_v // group_ratio

        t_start = ntl.load(cu_seqlens.source.data_ptr() + req).to(ntl.int64)
        t_end = ntl.load(cu_seqlens.source.data_ptr() + req + 1).to(ntl.int64)
        seq_len = t_end - t_start
        c_start = chk * 64

        r64 = ntl.arange(0, 64)
        dk = ntl.arange(0, 128)
        t64 = c_start + r64
        m64 = t64 < seq_len

        g_raw = ntl.load(
            g.source.data_ptr() + (t_start + t64) * g_s1 + head_v * g_s2, m64, 0.0
        ).to(ntl.float32)
        ge = r64[:, None] >= r64[None, :]
        gamma = ntl.sum(ntl.where(ge, g_raw[None, :], 0.0), 1)
        ntl.store(g_buf.source.data_ptr() + ((t_start + t64) * hv + head_v), gamma, m64)

        b64 = ntl.load(
            beta.source.data_ptr() + (t_start + t64) * b_s1 + head_v * b_s2, m64, 0.0
        ).to(ntl.float32)
        k64 = ntl.load(
            k.source.data_ptr()
            + (t_start + t64)[:, None] * k_s1
            + head_k * k_s2
            + dk[None, :],
            m64[:, None],
            0.0,
        ).to(ntl.float32)
        if use_l2norm != 0:
            k64 = k64 * ntl.rsqrt(ntl.sum(k64 * k64, 1) + 1e-6)[:, None]
        k64_low = k64.to(k_buf.dtype)
        if head_v % group_ratio == 0:
            hk_total = hv // group_ratio
            ntl.store(
                k_buf.source.data_ptr()
                + ((t_start + t64)[:, None] * hk_total + head_k) * 128
                + dk[None, :],
                k64_low,
                m64[:, None],
            )

        lt = r64[:, None] > r64[None, :]
        kk = ntl.dot(k64_low, ntl.transpose(k64_low))
        decay = ntl.exp(ntl.where(lt, gamma[:, None] - gamma[None, :], 0.0))
        l_mat = ntl.where(lt, kk * decay * b64[:, None], 0.0)
        l_base = pid * 4096 + r64[:, None] * 64 + r64[None, :]
        ntl.store(l_buf.source.data_ptr() + l_base, l_mat)


def chunk_gdr_inv_layout(l_buf, chunk_offsets, a_buf, b_req, hv):
    return (
        l_buf.tile((1,)),
        chunk_offsets.tile((1,)),
        a_buf.tile((1,)),
        b_req,
        hv,
    )


def chunk_gdr_inv_app(l_buf, chunk_offsets, a_buf, b_req, hv):
    pid = ntl.program_id(0)
    cid = pid // hv
    total_chunks = ntl.load(chunk_offsets.source.data_ptr() + b_req).to(ntl.int64)
    if cid < total_chunks:
        r16 = ntl.arange(0, 16)
        eye = ntl.where(r16[:, None] == r16[None, :], 1.0, 0.0)
        base = pid * 4096

        a00 = _invert_diag_block_16(l_buf, base, r16, eye, 0)
        a11 = _invert_diag_block_16(l_buf, base, r16, eye, 16)
        a22 = _invert_diag_block_16(l_buf, base, r16, eye, 32)
        a33 = _invert_diag_block_16(l_buf, base, r16, eye, 48)

        l10 = _load_tile_16(l_buf, base, r16, 16, 0)
        l20 = _load_tile_16(l_buf, base, r16, 32, 0)
        l21 = _load_tile_16(l_buf, base, r16, 32, 16)
        l30 = _load_tile_16(l_buf, base, r16, 48, 0)
        l31 = _load_tile_16(l_buf, base, r16, 48, 16)
        l32 = _load_tile_16(l_buf, base, r16, 48, 32)

        a10 = -ntl.dot_ieee(a11, ntl.dot_ieee(l10, a00))
        a21 = -ntl.dot_ieee(a22, ntl.dot_ieee(l21, a11))
        a32 = -ntl.dot_ieee(a33, ntl.dot_ieee(l32, a22))
        a20 = -ntl.dot_ieee(a22, ntl.dot_ieee(l20, a00) + ntl.dot_ieee(l21, a10))
        a31 = -ntl.dot_ieee(a33, ntl.dot_ieee(l31, a11) + ntl.dot_ieee(l32, a21))
        a30 = -ntl.dot_ieee(
            a33,
            ntl.dot_ieee(l30, a00) + ntl.dot_ieee(l31, a10) + ntl.dot_ieee(l32, a20),
        )

        z16 = ntl.zeros((16, 16), dtype=a_buf.dtype)
        _store_row_4x16(a_buf, base, r16, 0, a00.to(a_buf.dtype), z16, z16, z16)
        _store_row_4x16(
            a_buf, base, r16, 16, a10.to(a_buf.dtype), a11.to(a_buf.dtype), z16, z16
        )
        _store_row_4x16(
            a_buf,
            base,
            r16,
            32,
            a20.to(a_buf.dtype),
            a21.to(a_buf.dtype),
            a22.to(a_buf.dtype),
            z16,
        )
        _store_row_4x16(
            a_buf,
            base,
            r16,
            48,
            a30.to(a_buf.dtype),
            a31.to(a_buf.dtype),
            a32.to(a_buf.dtype),
            a33.to(a_buf.dtype),
        )


def chunk_gdr_wu_layout(
    k_buf,
    v,
    g_buf,
    beta,
    cu_seqlens,
    chunk_offsets,
    chunk_req,
    chunk_local,
    a_buf,
    w_buf,
    u_buf,
    b_req,
    hv,
    group_ratio,
    v_s1,
    v_s2,
    b_s1,
    b_s2,
):
    return (
        k_buf.tile((1,)),
        v.tile((1,)),
        g_buf.tile((1,)),
        beta.tile((1,)),
        cu_seqlens.tile((1,)),
        chunk_offsets.tile((1,)),
        chunk_req.tile((1,)),
        chunk_local.tile((1,)),
        a_buf.tile((1,)),
        w_buf.tile((1,)),
        u_buf.tile((1,)),
        b_req,
        hv,
        group_ratio,
        v_s1,
        v_s2,
        b_s1,
        b_s2,
    )


def chunk_gdr_wu_app(
    k_buf,
    v,
    g_buf,
    beta,
    cu_seqlens,
    chunk_offsets,
    chunk_req,
    chunk_local,
    a_buf,
    w_buf,
    u_buf,
    b_req,
    hv,
    group_ratio,
    v_s1,
    v_s2,
    b_s1,
    b_s2,
):
    pid = ntl.program_id(0)
    head_v = pid % hv
    cid = pid // hv
    total_chunks = ntl.load(chunk_offsets.source.data_ptr() + b_req).to(ntl.int64)
    if cid < total_chunks:
        req = ntl.load(chunk_req.source.data_ptr() + cid).to(ntl.int64)
        chk = ntl.load(chunk_local.source.data_ptr() + cid).to(ntl.int64)
        head_k = head_v // group_ratio
        hk_total = hv // group_ratio

        t_start = ntl.load(cu_seqlens.source.data_ptr() + req).to(ntl.int64)
        t_end = ntl.load(cu_seqlens.source.data_ptr() + req + 1).to(ntl.int64)
        seq_len = t_end - t_start
        c_start = chk * 64

        r64 = ntl.arange(0, 64)
        dk = ntl.arange(0, 128)
        base = pid * 4096

        a64 = ntl.load(
            a_buf.source.data_ptr() + base + r64[:, None] * 64 + r64[None, :]
        )
        t64 = c_start + r64
        m64 = t64 < seq_len
        gamma = ntl.load(
            g_buf.source.data_ptr() + (t_start + t64) * hv + head_v, m64, 0.0
        )
        b64 = ntl.load(
            beta.source.data_ptr() + (t_start + t64) * b_s1 + head_v * b_s2, m64, 0.0
        ).to(ntl.float32)

        k64 = ntl.load(
            k_buf.source.data_ptr()
            + ((t_start + t64)[:, None] * hk_total + head_k) * 128
            + dk[None, :],
            m64[:, None],
            0.0,
        ).to(ntl.float32)
        ks64 = (k64 * (b64 * ntl.exp(gamma))[:, None]).to(w_buf.dtype)
        w64 = ntl.dot(a64, ks64)
        ntl.store(
            w_buf.source.data_ptr()
            + ((t_start + t64)[:, None] * hv + head_v) * 128
            + dk[None, :],
            w64.to(w_buf.dtype),
            m64[:, None],
        )

        v64 = ntl.load(
            v.source.data_ptr()
            + (t_start + t64)[:, None] * v_s1
            + head_v * v_s2
            + dk[None, :],
            m64[:, None],
            0.0,
        ).to(ntl.float32)
        vs64 = (v64 * b64[:, None]).to(u_buf.dtype)
        u64 = ntl.dot(a64, vs64)
        ntl.store(
            u_buf.source.data_ptr()
            + ((t_start + t64)[:, None] * hv + head_v) * 128
            + dk[None, :],
            u64.to(u_buf.dtype),
            m64[:, None],
        )


def replace_inv_wu_specs(
    specs: list[KernelSpec], prefix: str, dtypes
) -> list[KernelSpec]:
    """Adapt Moore `chunk_gdr_kgram_*` and split `chunk_gdr_inv_wu_*`."""
    tf = nt.float32
    ti = nt.int32
    dtype_by_suffix = {suffix: td for td, suffix in dtypes}
    replaced = []
    kgram_prefix = f"{prefix}_chunk_gdr_kgram_"
    inv_wu_prefix = f"{prefix}_chunk_gdr_inv_wu_"
    for spec in specs:
        if spec.name.startswith(kgram_prefix):
            replaced.append(
                KernelSpec(
                    name=spec.name,
                    layout=chunk_gdr_kgram_layout,
                    application=chunk_gdr_kgram_moore_app,
                    tensors=spec.tensors,
                    aligned_inputs=spec.aligned_inputs,
                    divisible_by=spec.divisible_by,
                )
            )
            continue
        if not spec.name.startswith(inv_wu_prefix):
            replaced.append(spec)
            continue
        suffix = spec.name.removeprefix(inv_wu_prefix)
        td = dtype_by_suffix[suffix]
        replaced.extend(
            (
                KernelSpec(
                    name=f"{prefix}_chunk_gdr_inv_{suffix}",
                    layout=chunk_gdr_inv_layout,
                    application=chunk_gdr_inv_app,
                    tensors=(_t1(tf), _t1(ti), _t1(td), _s64(), _s64()),
                    aligned_inputs=(0, 2),
                ),
                KernelSpec(
                    name=f"{prefix}_chunk_gdr_wu_{suffix}",
                    layout=chunk_gdr_wu_layout,
                    application=chunk_gdr_wu_app,
                    tensors=(
                        _t1(td),
                        _t1(td),
                        _t1(tf),
                        _t1(tf),
                        _t1(ti),
                        _t1(ti),
                        _t1(ti),
                        _t1(ti),
                        _t1(td),
                        _t1(td),
                        _t1(td),
                        *(_s64() for _ in range(7)),
                    ),
                    aligned_inputs=(0, 1, 8, 9, 10),
                    divisible_by={14: 16, 15: 16},
                ),
            )
        )
    return replaced
