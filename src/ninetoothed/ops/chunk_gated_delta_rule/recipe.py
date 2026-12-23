"""ChunkGatedDeltaRule NineToothed recipes (FLA 3-stage WY, C=64, D=128).

Supports non-contiguous narrow q/k/v views (`stride(3) == 1`), `Hv % Hk == 0`,
optional QK L2 norm (`eps=1e-6`, `q *= 1/sqrt(128)`), FP32 `g`/`beta`, and
BF16/FP16 `ssm_state[pool, Hv, Dv=128, Dk=128]` with FP32 accumulation.
"""

import ninetoothed as nt
import ninetoothed.language as ntl

from triton_builder import KernelSpec


def _t1(dtype):
    return nt.Tensor(1, dtype=dtype)


def _s64():
    return nt.Tensor(0, dtype=nt.int64)


def _load_tile_16(buf, base, r16, row_off, col_off):
    return ntl.load(
        buf.source.data_ptr()
        + base
        + (r16[:, None] + row_off) * 64
        + (r16[None, :] + col_off)
    )


def _store_tile_16(buf, base, r16, row_off, col_off, tile):
    ntl.store(
        buf.source.data_ptr()
        + base
        + (r16[:, None] + row_off) * 64
        + (r16[None, :] + col_off),
        tile,
    )


def _invert_diag_block_16(l_buf, base, r16, eye, offset):
    blk = _load_tile_16(l_buf, base, r16, offset, offset)
    inv = eye - blk
    p = ntl.dot_ieee(blk, blk)
    inv = inv + ntl.dot_ieee(inv, p)
    p = ntl.dot_ieee(p, p)
    inv = inv + ntl.dot_ieee(inv, p)
    p = ntl.dot_ieee(p, p)
    return inv + ntl.dot_ieee(inv, p)


def _store_row_4x16(a_buf, base, r16, row_off, b0, b1, b2, b3):
    _store_tile_16(a_buf, base, r16, row_off, 0, b0)
    _store_tile_16(a_buf, base, r16, row_off, 16, b1)
    _store_tile_16(a_buf, base, r16, row_off, 32, b2)
    _store_tile_16(a_buf, base, r16, row_off, 48, b3)


def _project_out_half(
    q_low,
    qk_low,
    exp_g,
    h_buf,
    u_buf,
    out,
    pid,
    t_start,
    t64,
    m64,
    hv,
    head_v,
    o_s1,
    o_s2,
    dk,
    dv_off,
):
    dv = dv_off + ntl.arange(0, 64)
    h_tile = ntl.load(
        h_buf.source.data_ptr() + (pid * 128 + dk[:, None]) * 128 + dv[None, :]
    )
    u_tile = ntl.load(
        u_buf.source.data_ptr()
        + ((t_start + t64)[:, None] * hv + head_v) * 128
        + dv[None, :],
        m64[:, None],
        0.0,
    )
    o_tile = ntl.dot(q_low, h_tile) * exp_g + ntl.dot(qk_low, u_tile)
    ntl.store(
        out.source.data_ptr()
        + (t_start + t64)[:, None] * o_s1
        + head_v * o_s2
        + dv[None, :],
        o_tile.to(out.dtype),
        m64[:, None],
    )


def chunk_gdr_kgram_layout(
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
    return (
        k.tile((1,)),
        g.tile((1,)),
        beta.tile((1,)),
        cu_seqlens.tile((1,)),
        chunk_offsets.tile((1,)),
        chunk_req.tile((1,)),
        chunk_local.tile((1,)),
        k_buf.tile((1,)),
        g_buf.tile((1,)),
        l_buf.tile((1,)),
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
    )


def chunk_gdr_kgram_app(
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
        gamma = ntl.cumsum(g_raw, 0)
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


def chunk_gdr_inv_wu_layout(
    l_buf,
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
        l_buf.tile((1,)),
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


def chunk_gdr_inv_wu_app(
    l_buf,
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

        r16 = ntl.arange(0, 16)
        r64 = ntl.arange(0, 64)
        dk = ntl.arange(0, 128)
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


def chunk_gdr_state_layout(
    w_buf,
    u_buf,
    k_buf,
    g_buf,
    state,
    cu_seqlens,
    chunk_offsets,
    init_idx,
    final_idx,
    h_buf,
    hv,
    group_ratio,
):
    return (
        w_buf.tile((1,)),
        u_buf.tile((1,)),
        k_buf.tile((1,)),
        g_buf.tile((1,)),
        state.tile((1,)),
        cu_seqlens.tile((1,)),
        chunk_offsets.tile((1,)),
        init_idx.tile((1,)),
        final_idx.tile((1,)),
        h_buf.tile((1,)),
        hv,
        group_ratio,
    )


def chunk_gdr_state_app(
    w_buf,
    u_buf,
    k_buf,
    g_buf,
    state,
    cu_seqlens,
    chunk_offsets,
    init_idx,
    final_idx,
    h_buf,
    hv,
    group_ratio,
):
    pid = ntl.program_id(0)
    dv_blk = pid % 2
    tmp = pid // 2
    head_v = tmp % hv
    req = tmp // hv
    head_k = head_v // group_ratio
    hk_total = hv // group_ratio

    r64 = ntl.arange(0, 64)
    dk = ntl.arange(0, 128)
    dv = dv_blk * 64 + ntl.arange(0, 64)

    t_start = ntl.load(cu_seqlens.source.data_ptr() + req).to(ntl.int64)
    t_end = ntl.load(cu_seqlens.source.data_ptr() + req + 1).to(ntl.int64)
    seq_len = t_end - t_start
    c_base = ntl.load(chunk_offsets.source.data_ptr() + req).to(ntl.int64)
    n_chunks = (seq_len + 63) // 64

    rslot = ntl.load(init_idx.source.data_ptr() + req).to(ntl.int64)
    wslot = ntl.load(final_idx.source.data_ptr() + req).to(ntl.int64)

    s_t = ntl.load(
        state.source.data_ptr()
        + ((rslot * hv + head_v) * 128 + dv[None, :]) * 128
        + dk[:, None]
    ).to(ntl.float32)

    for chk in range(0, n_chunks):
        c_start = chk * 64
        t64 = c_start + r64
        m64 = t64 < seq_len
        t_last = ntl.minimum(c_start + 63, seq_len - 1)

        s_low = s_t.to(h_buf.dtype)
        h_idx = (c_base + chk) * hv + head_v
        ntl.store(
            h_buf.source.data_ptr() + (h_idx * 128 + dk[:, None]) * 128 + dv[None, :],
            s_low,
        )

        gamma = ntl.load(
            g_buf.source.data_ptr() + (t_start + t64) * hv + head_v, m64, 0.0
        )
        g_last = ntl.load(g_buf.source.data_ptr() + (t_start + t_last) * hv + head_v)

        w_tile = ntl.load(
            w_buf.source.data_ptr()
            + ((t_start + t64)[:, None] * hv + head_v) * 128
            + dk[None, :],
            m64[:, None],
            0.0,
        )
        u_ptr = (
            u_buf.source.data_ptr()
            + ((t_start + t64)[:, None] * hv + head_v) * 128
            + dv[None, :]
        )
        u0_tile = ntl.load(u_ptr, m64[:, None], 0.0).to(ntl.float32)

        u_tile = u0_tile - ntl.dot(w_tile, s_low)
        u_low = ntl.where(m64[:, None], u_tile, 0.0).to(u_buf.dtype)
        ntl.store(u_ptr, u_low, m64[:, None])

        k_tile = ntl.load(
            k_buf.source.data_ptr()
            + ((t_start + t64)[:, None] * hk_total + head_k) * 128
            + dk[None, :],
            m64[:, None],
            0.0,
        )
        k_scale = ntl.where(m64, ntl.exp(ntl.where(m64, g_last - gamma, 0.0)), 0.0)
        k_decay = (k_tile.to(ntl.float32) * k_scale[:, None]).to(k_buf.dtype)
        s_t = s_t * ntl.exp(g_last) + ntl.dot(ntl.transpose(k_decay), u_low)

    ntl.store(
        state.source.data_ptr()
        + ((wslot * hv + head_v) * 128 + dv[None, :]) * 128
        + dk[:, None],
        s_t.to(state.dtype),
    )


def chunk_gdr_out_layout(
    q,
    k_buf,
    u_buf,
    h_buf,
    g_buf,
    cu_seqlens,
    chunk_offsets,
    chunk_req,
    chunk_local,
    out,
    b_req,
    hv,
    group_ratio,
    q_s1,
    q_s2,
    o_s1,
    o_s2,
    use_l2norm,
):
    return (
        q.tile((1,)),
        k_buf.tile((1,)),
        u_buf.tile((1,)),
        h_buf.tile((1,)),
        g_buf.tile((1,)),
        cu_seqlens.tile((1,)),
        chunk_offsets.tile((1,)),
        chunk_req.tile((1,)),
        chunk_local.tile((1,)),
        out.tile((1,)),
        b_req,
        hv,
        group_ratio,
        q_s1,
        q_s2,
        o_s1,
        o_s2,
        use_l2norm,
    )


def chunk_gdr_out_app(
    q,
    k_buf,
    u_buf,
    h_buf,
    g_buf,
    cu_seqlens,
    chunk_offsets,
    chunk_req,
    chunk_local,
    out,
    b_req,
    hv,
    group_ratio,
    q_s1,
    q_s2,
    o_s1,
    o_s2,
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
        hk_total = hv // group_ratio

        t_start = ntl.load(cu_seqlens.source.data_ptr() + req).to(ntl.int64)
        t_end = ntl.load(cu_seqlens.source.data_ptr() + req + 1).to(ntl.int64)
        seq_len = t_end - t_start
        c_start = chk * 64

        r64 = ntl.arange(0, 64)
        dk = ntl.arange(0, 128)
        t64 = c_start + r64
        m64 = t64 < seq_len
        causal = r64[:, None] >= r64[None, :]

        gamma = ntl.load(
            g_buf.source.data_ptr() + (t_start + t64) * hv + head_v, m64, 0.0
        )
        q_tile = ntl.load(
            q.source.data_ptr()
            + (t_start + t64)[:, None] * q_s1
            + head_k * q_s2
            + dk[None, :],
            m64[:, None],
            0.0,
        ).to(ntl.float32)
        if use_l2norm != 0:
            q_tile = q_tile * ntl.rsqrt(ntl.sum(q_tile * q_tile, 1) + 1e-6)[:, None]
        q_low = (q_tile * 0.08838834764831845).to(q.dtype)

        k_low = ntl.load(
            k_buf.source.data_ptr()
            + ((t_start + t64)[:, None] * hk_total + head_k) * 128
            + dk[None, :],
            m64[:, None],
            0.0,
        )
        qk = ntl.dot(q_low, ntl.transpose(k_low))
        decay = ntl.exp(ntl.where(causal, gamma[:, None] - gamma[None, :], 0.0))
        qk_low = ntl.where(causal, qk * decay, 0.0).to(q.dtype)
        exp_g = ntl.exp(gamma)[:, None]

        _project_out_half(
            q_low,
            qk_low,
            exp_g,
            h_buf,
            u_buf,
            out,
            pid,
            t_start,
            t64,
            m64,
            hv,
            head_v,
            o_s1,
            o_s2,
            dk,
            0,
        )
        _project_out_half(
            q_low,
            qk_low,
            exp_g,
            h_buf,
            u_buf,
            out,
            pid,
            t_start,
            t64,
            m64,
            hv,
            head_v,
            o_s1,
            o_s2,
            dk,
            64,
        )


def kernel_specs(prefix: str, dtypes) -> list[KernelSpec]:
    """Return ChunkGatedDeltaRule KernelSpecs for all dtypes."""
    specs = []
    ti = nt.int32
    tf = nt.float32

    for td, suffix in dtypes:
        specs.extend(
            (
                KernelSpec(
                    name=f"{prefix}_chunk_gdr_kgram_{suffix}",
                    layout=chunk_gdr_kgram_layout,
                    application=chunk_gdr_kgram_app,
                    tensors=(
                        _t1(td),
                        _t1(tf),
                        _t1(tf),
                        _t1(ti),
                        _t1(ti),
                        _t1(ti),
                        _t1(ti),
                        _t1(td),
                        _t1(tf),
                        _t1(tf),
                        *(_s64() for _ in range(10)),
                    ),
                    aligned_inputs=(0, 7, 9),
                    divisible_by={13: 16, 14: 16},
                ),
                KernelSpec(
                    name=f"{prefix}_chunk_gdr_inv_wu_{suffix}",
                    layout=chunk_gdr_inv_wu_layout,
                    application=chunk_gdr_inv_wu_app,
                    tensors=(
                        _t1(tf),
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
                    aligned_inputs=(0, 1, 2, 9, 10, 11),
                    divisible_by={15: 16, 16: 16},
                ),
                KernelSpec(
                    name=f"{prefix}_chunk_gdr_state_{suffix}",
                    layout=chunk_gdr_state_layout,
                    application=chunk_gdr_state_app,
                    tensors=(
                        _t1(td),
                        _t1(td),
                        _t1(td),
                        _t1(tf),
                        _t1(td),
                        _t1(ti),
                        _t1(ti),
                        _t1(ti),
                        _t1(ti),
                        _t1(td),
                        _s64(),
                        _s64(),
                    ),
                    aligned_inputs=(0, 1, 2, 4, 9),
                ),
                KernelSpec(
                    name=f"{prefix}_chunk_gdr_out_{suffix}",
                    layout=chunk_gdr_out_layout,
                    application=chunk_gdr_out_app,
                    tensors=(
                        _t1(td),
                        _t1(td),
                        _t1(td),
                        _t1(td),
                        _t1(tf),
                        _t1(ti),
                        _t1(ti),
                        _t1(ti),
                        _t1(ti),
                        _t1(td),
                        *(_s64() for _ in range(8)),
                    ),
                    aligned_inputs=(0, 1, 2, 3, 9),
                    divisible_by={13: 16, 14: 16, 15: 16, 16: 16},
                ),
            )
        )

    return specs
