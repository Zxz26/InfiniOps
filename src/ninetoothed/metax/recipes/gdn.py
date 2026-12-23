"""Gated Delta Network (GDN) recipes for MetaX C500 (MACA).

Operators and contracts:
  - chunk_meta: builds packed chunk metadata (offsets, chunk_req, chunk_local)
    from int32 cu_seqlens[0..B] with zero host-device synchronization.
  - CausalConv1d: K=4, state_len=3, no activation, in-place conv_state[pool, C, 3].
    Supports packed prefill (cu_seqlens) and single-step decode ([B, 1, C]).
  - ChunkGatedDeltaRule: FLA 3-stage WY-representation (chunk_size=64, D=128).
    Supports non-contiguous narrow q/k/v views (stride(3) == 1), Hv % Hk == 0,
    optional QK L2 norm (eps=1e-6, q *= 1/sqrt(128)), FP32 g/beta, BF16/FP16
    ssm_state[pool, Hv, Dv=128, Dk=128] with FP32 accumulation.
  - RecurrentGatedDeltaRule: decode T=1, dv_tile=32, FP32 state update.
  - FusedGatedDeltaNetGating: g = -exp(A_log) * softplus(a + dt_bias),
    beta_out = sigmoid(b), both written in FP32.
"""

import importlib.util
from pathlib import Path

import ninetoothed as nt
from ninetoothed.backends.materializers import metax_aot
from ninetoothed.compiler import lower

_META_TEMPLATE = """
import ninetoothed.language as ntl


def chunk_meta_layout(cu_seqlens, chunk_offsets, chunk_req, chunk_local, b_req):
    return (
        cu_seqlens.tile((1,)),
        chunk_offsets.tile((1,)),
        chunk_req.tile((1,)),
        chunk_local.tile((1,)),
        b_req,
    )


def chunk_meta_app(cu_seqlens, chunk_offsets, chunk_req, chunk_local, b_req):
    cur = 0
    for req in range(0, b_req):
        t_start = ntl.load(cu_seqlens.source.data_ptr() + req).to(ntl.int32)
        t_end = ntl.load(cu_seqlens.source.data_ptr() + req + 1).to(ntl.int32)
        n_chk = (t_end - t_start + 63) // 64
        ntl.store(chunk_offsets.source.data_ptr() + req, cur)
        for chk in range(0, n_chk):
            cid = cur + chk
            ntl.store(chunk_req.source.data_ptr() + cid, req.to(ntl.int32))
            ntl.store(chunk_local.source.data_ptr() + cid, chk.to(ntl.int32))
        cur = cur + n_chk
    ntl.store(chunk_offsets.source.data_ptr() + b_req, cur)
"""

_GDN_TEMPLATE = """
import ninetoothed.language as ntl


def conv1d_decode_layout(
    qkv, weight, state, bias, init_idx, final_idx, out,
    b_req, channels, qkv_s0, out_s0, has_bias,
):
    return (
        qkv.tile((1,)), weight.tile((1,)), state.tile((1,)), bias.tile((1,)),
        init_idx.tile((1,)), final_idx.tile((1,)), out.tile((1,)),
        b_req, channels, qkv_s0, out_s0, has_bias,
    )


def conv1d_decode_app(
    qkv, weight, state, bias, init_idx, final_idx, out,
    b_req, channels, qkv_s0, out_s0, has_bias,
):
    pid = ntl.program_id(0)
    c_blocks = (channels + 255) // 256
    req = pid // c_blocks
    c_blk = pid % c_blocks
    cs = c_blk * 256 + ntl.arange(0, 256)
    mask = (req < b_req) & (cs < channels)
    rslot = ntl.load(init_idx.source.data_ptr() + req).to(ntl.int64)
    wslot = ntl.load(final_idx.source.data_ptr() + req).to(ntl.int64)
    s_base = (rslot * channels + cs) * 3
    s0 = ntl.load(state.source.data_ptr() + s_base + 0, mask, 0.0)
    s1 = ntl.load(state.source.data_ptr() + s_base + 1, mask, 0.0)
    s2 = ntl.load(state.source.data_ptr() + s_base + 2, mask, 0.0)
    x = ntl.load(qkv.source.data_ptr() + req * qkv_s0 + cs, mask, 0.0)
    w_base = cs * 4
    w0 = ntl.load(weight.source.data_ptr() + w_base + 0, mask, 0.0).to(ntl.float32)
    w1 = ntl.load(weight.source.data_ptr() + w_base + 1, mask, 0.0).to(ntl.float32)
    w2 = ntl.load(weight.source.data_ptr() + w_base + 2, mask, 0.0).to(ntl.float32)
    w3 = ntl.load(weight.source.data_ptr() + w_base + 3, mask, 0.0).to(ntl.float32)
    acc = (
        s0.to(ntl.float32) * w0
        + s1.to(ntl.float32) * w1
        + s2.to(ntl.float32) * w2
        + x.to(ntl.float32) * w3
    )
    b_val = ntl.load(
        bias.source.data_ptr() + cs, mask & (has_bias != 0), 0.0
    ).to(ntl.float32)
    acc = acc + b_val
    ntl.store(
        out.source.data_ptr() + req * out_s0 + cs, acc.to(ntl.{ntl_dtype}), mask
    )
    ws_base = (wslot * channels + cs) * 3
    ntl.store(state.source.data_ptr() + ws_base + 0, s1, mask)
    ntl.store(state.source.data_ptr() + ws_base + 1, s2, mask)
    ntl.store(state.source.data_ptr() + ws_base + 2, x, mask)


def conv1d_prefill_layout(
    qkv, weight, state, bias, cu_seqlens, init_idx,
    chunk_offsets, chunk_req, chunk_local, out,
    b_req, channels, qkv_s1, out_s1, has_bias,
):
    return (
        qkv.tile((1,)), weight.tile((1,)), state.tile((1,)), bias.tile((1,)),
        cu_seqlens.tile((1,)), init_idx.tile((1,)),
        chunk_offsets.tile((1,)), chunk_req.tile((1,)), chunk_local.tile((1,)),
        out.tile((1,)), b_req, channels, qkv_s1, out_s1, has_bias,
    )


def conv1d_prefill_app(
    qkv, weight, state, bias, cu_seqlens, init_idx,
    chunk_offsets, chunk_req, chunk_local, out,
    b_req, channels, qkv_s1, out_s1, has_bias,
):
    pid = ntl.program_id(0)
    c_blocks = (channels + 127) // 128
    cid = pid // c_blocks
    c_blk = pid % c_blocks
    total_chunks = ntl.load(chunk_offsets.source.data_ptr() + b_req).to(ntl.int64)
    if cid < total_chunks:
        req = ntl.load(chunk_req.source.data_ptr() + cid).to(ntl.int64)
        t_blk = ntl.load(chunk_local.source.data_ptr() + cid).to(ntl.int64)
        t_start = ntl.load(cu_seqlens.source.data_ptr() + req).to(ntl.int64)
        t_end = ntl.load(cu_seqlens.source.data_ptr() + req + 1).to(ntl.int64)
        seq_len = t_end - t_start
        rslot = ntl.load(init_idx.source.data_ptr() + req).to(ntl.int64)

        ts = t_blk * 64 + ntl.arange(0, 64)
        cs = c_blk * 128 + ntl.arange(0, 128)
        c_mask = cs < channels
        t_mask = ts < seq_len

        w_base = cs * 4
        w0 = ntl.load(weight.source.data_ptr() + w_base + 0, c_mask, 0.0).to(ntl.float32)
        w1 = ntl.load(weight.source.data_ptr() + w_base + 1, c_mask, 0.0).to(ntl.float32)
        w2 = ntl.load(weight.source.data_ptr() + w_base + 2, c_mask, 0.0).to(ntl.float32)
        w3 = ntl.load(weight.source.data_ptr() + w_base + 3, c_mask, 0.0).to(ntl.float32)
        b_val = ntl.load(
            bias.source.data_ptr() + cs, c_mask & (has_bias != 0), 0.0
        ).to(ntl.float32)

        s_base = (rslot * channels + cs) * 3
        st0 = ntl.load(state.source.data_ptr() + s_base + 0, c_mask, 0.0).to(ntl.float32)
        st1 = ntl.load(state.source.data_ptr() + s_base + 1, c_mask, 0.0).to(ntl.float32)
        st2 = ntl.load(state.source.data_ptr() + s_base + 2, c_mask, 0.0).to(ntl.float32)

        m3 = t_mask[:, None] & c_mask[None, :]
        x3 = ntl.load(
            qkv.source.data_ptr() + (t_start + ts)[:, None] * qkv_s1 + cs[None, :],
            m3, 0.0,
        ).to(ntl.float32)

        p2 = ts - 1
        m2 = (p2 >= 0)[:, None] & m3
        q2 = ntl.load(
            qkv.source.data_ptr()
            + (t_start + ntl.maximum(p2, 0))[:, None] * qkv_s1 + cs[None, :],
            m2, 0.0,
        ).to(ntl.float32)
        x2 = ntl.where((p2 >= 0)[:, None], q2, st2[None, :])

        p1 = ts - 2
        m1 = (p1 >= 0)[:, None] & m3
        q1 = ntl.load(
            qkv.source.data_ptr()
            + (t_start + ntl.maximum(p1, 0))[:, None] * qkv_s1 + cs[None, :],
            m1, 0.0,
        ).to(ntl.float32)
        s1_fb = ntl.where((ts == 0)[:, None], st1[None, :], st2[None, :])
        x1 = ntl.where((p1 >= 0)[:, None], q1, s1_fb)

        p0 = ts - 3
        m0 = (p0 >= 0)[:, None] & m3
        q0 = ntl.load(
            qkv.source.data_ptr()
            + (t_start + ntl.maximum(p0, 0))[:, None] * qkv_s1 + cs[None, :],
            m0, 0.0,
        ).to(ntl.float32)
        s0_fb = ntl.where(
            (ts == 0)[:, None],
            st0[None, :],
            ntl.where((ts == 1)[:, None], st1[None, :], st2[None, :]),
        )
        x0 = ntl.where((p0 >= 0)[:, None], q0, s0_fb)

        acc = (
            x0 * w0[None, :]
            + x1 * w1[None, :]
            + x2 * w2[None, :]
            + x3 * w3[None, :]
            + b_val[None, :]
        )
        ntl.store(
            out.source.data_ptr() + (t_start + ts)[:, None] * out_s1 + cs[None, :],
            acc.to(ntl.{ntl_dtype}),
            m3,
        )


def conv1d_state_update_layout(
    qkv, state, cu_seqlens, init_idx, final_idx, b_req, channels, qkv_s1,
):
    return (
        qkv.tile((1,)), state.tile((1,)), cu_seqlens.tile((1,)),
        init_idx.tile((1,)), final_idx.tile((1,)), b_req, channels, qkv_s1,
    )


def conv1d_state_update_app(
    qkv, state, cu_seqlens, init_idx, final_idx, b_req, channels, qkv_s1,
):
    pid = ntl.program_id(0)
    c_blocks = (channels + 255) // 256
    req = pid // c_blocks
    c_blk = pid % c_blocks
    cs = c_blk * 256 + ntl.arange(0, 256)
    mask = (req < b_req) & (cs < channels)
    t_start = ntl.load(cu_seqlens.source.data_ptr() + req).to(ntl.int64)
    t_end = ntl.load(cu_seqlens.source.data_ptr() + req + 1).to(ntl.int64)
    seq_len = t_end - t_start
    rslot = ntl.load(init_idx.source.data_ptr() + req).to(ntl.int64)
    wslot = ntl.load(final_idx.source.data_ptr() + req).to(ntl.int64)
    rs_base = (rslot * channels + cs) * 3
    st0 = ntl.load(state.source.data_ptr() + rs_base + 0, mask, 0.0)
    st1 = ntl.load(state.source.data_ptr() + rs_base + 1, mask, 0.0)
    st2 = ntl.load(state.source.data_ptr() + rs_base + 2, mask, 0.0)
    q_m3 = ntl.load(
        qkv.source.data_ptr() + ntl.maximum(t_end - 3, t_start) * qkv_s1 + cs,
        mask & (seq_len >= 3), 0.0,
    )
    q_m2 = ntl.load(
        qkv.source.data_ptr() + ntl.maximum(t_end - 2, t_start) * qkv_s1 + cs,
        mask & (seq_len >= 2), 0.0,
    )
    q_m1 = ntl.load(
        qkv.source.data_ptr() + ntl.maximum(t_end - 1, t_start) * qkv_s1 + cs,
        mask & (seq_len >= 1), 0.0,
    )
    ns0 = ntl.where(
        seq_len >= 3, q_m3,
        ntl.where(seq_len == 2, st2, ntl.where(seq_len == 1, st1, st0)),
    )
    ns1 = ntl.where(seq_len >= 2, q_m2, ntl.where(seq_len == 1, st2, st1))
    ns2 = ntl.where(seq_len >= 1, q_m1, st2)
    ws_base = (wslot * channels + cs) * 3
    ntl.store(state.source.data_ptr() + ws_base + 0, ns0, mask)
    ntl.store(state.source.data_ptr() + ws_base + 1, ns1, mask)
    ntl.store(state.source.data_ptr() + ws_base + 2, ns2, mask)


def recurrent_gdr_layout(
    q, k, v, g, beta, state, init_idx, final_idx, out,
    hv, group_ratio, q_s0, q_s2, k_s0, k_s2, v_s0, v_s2,
    g_s0, g_s2, b_s0, b_s2, o_s0, o_s2, use_l2norm,
):
    return (
        q.tile((1,)), k.tile((1,)), v.tile((1,)), g.tile((1,)), beta.tile((1,)),
        state.tile((1,)), init_idx.tile((1,)), final_idx.tile((1,)), out.tile((1,)),
        hv, group_ratio, q_s0, q_s2, k_s0, k_s2, v_s0, v_s2,
        g_s0, g_s2, b_s0, b_s2, o_s0, o_s2, use_l2norm,
    )


def recurrent_gdr_app(
    q, k, v, g, beta, state, init_idx, final_idx, out,
    hv, group_ratio, q_s0, q_s2, k_s0, k_s2, v_s0, v_s2,
    g_s0, g_s2, b_s0, b_s2, o_s0, o_s2, use_l2norm,
):
    pid = ntl.program_id(0)
    dv_blk = pid % 4
    tmp = pid // 4
    head_v = tmp % hv
    req = tmp // hv
    head_k = head_v // group_ratio

    dk = ntl.arange(0, 128)
    dv = dv_blk * 32 + ntl.arange(0, 32)

    q_vec = ntl.load(
        q.source.data_ptr() + req * q_s0 + head_k * q_s2 + dk
    ).to(ntl.float32)
    k_vec = ntl.load(
        k.source.data_ptr() + req * k_s0 + head_k * k_s2 + dk
    ).to(ntl.float32)
    if use_l2norm != 0:
        q_vec = q_vec * ntl.rsqrt(ntl.sum(q_vec * q_vec, 0) + 1e-6)
        k_vec = k_vec * ntl.rsqrt(ntl.sum(k_vec * k_vec, 0) + 1e-6)
    q_vec = q_vec * 0.08838834764831845

    v_tile = ntl.load(
        v.source.data_ptr() + req * v_s0 + head_v * v_s2 + dv
    ).to(ntl.float32)
    g_val = ntl.load(
        g.source.data_ptr() + req * g_s0 + head_v * g_s2
    ).to(ntl.float32)
    beta_val = ntl.load(
        beta.source.data_ptr() + req * b_s0 + head_v * b_s2
    ).to(ntl.float32)

    rslot = ntl.load(init_idx.source.data_ptr() + req).to(ntl.int64)
    wslot = ntl.load(final_idx.source.data_ptr() + req).to(ntl.int64)

    r_base = ((rslot * hv + head_v) * 128 + dv[:, None]) * 128 + dk[None, :]
    s_tile = ntl.load(state.source.data_ptr() + r_base).to(ntl.float32)

    s_tile = s_tile * ntl.exp(g_val)
    sk = ntl.sum(s_tile * k_vec[None, :], 1)
    v_new = beta_val * (v_tile - sk)
    s_tile = s_tile + v_new[:, None] * k_vec[None, :]

    w_base = ((wslot * hv + head_v) * 128 + dv[:, None]) * 128 + dk[None, :]
    ntl.store(state.source.data_ptr() + w_base, s_tile.to(ntl.{ntl_dtype}))

    o_tile = ntl.sum(s_tile * q_vec[None, :], 1)
    ntl.store(
        out.source.data_ptr() + req * o_s0 + head_v * o_s2 + dv,
        o_tile.to(ntl.{ntl_dtype}),
    )


def chunk_gdr_kgram_layout(
    k, g, beta, cu_seqlens, chunk_offsets, chunk_req, chunk_local,
    k_buf, g_buf, l_buf, b_req, hv, group_ratio,
    k_s1, k_s2, g_s1, g_s2, b_s1, b_s2, use_l2norm,
):
    return (
        k.tile((1,)), g.tile((1,)), beta.tile((1,)), cu_seqlens.tile((1,)),
        chunk_offsets.tile((1,)), chunk_req.tile((1,)), chunk_local.tile((1,)),
        k_buf.tile((1,)), g_buf.tile((1,)), l_buf.tile((1,)),
        b_req, hv, group_ratio, k_s1, k_s2, g_s1, g_s2, b_s1, b_s2, use_l2norm,
    )


def chunk_gdr_kgram_app(
    k, g, beta, cu_seqlens, chunk_offsets, chunk_req, chunk_local,
    k_buf, g_buf, l_buf, b_req, hv, group_ratio,
    k_s1, k_s2, g_s1, g_s2, b_s1, b_s2, use_l2norm,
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
        ntl.store(
            g_buf.source.data_ptr() + ((t_start + t64) * hv + head_v), gamma, m64
        )

        b64 = ntl.load(
            beta.source.data_ptr() + (t_start + t64) * b_s1 + head_v * b_s2, m64, 0.0
        ).to(ntl.float32)
        k64 = ntl.load(
            k.source.data_ptr()
            + (t_start + t64)[:, None] * k_s1 + head_k * k_s2 + dk[None, :],
            m64[:, None], 0.0,
        ).to(ntl.float32)
        if use_l2norm != 0:
            k64 = k64 * ntl.rsqrt(ntl.sum(k64 * k64, 1) + 1e-6)[:, None]
        k64_low = k64.to(ntl.{ntl_dtype})
        if head_v % group_ratio == 0:
            hk_total = hv // group_ratio
            ntl.store(
                k_buf.source.data_ptr()
                + ((t_start + t64)[:, None] * hk_total + head_k) * 128 + dk[None, :],
                k64_low, m64[:, None],
            )

        lt = r64[:, None] > r64[None, :]
        kk = ntl.dot(k64_low, ntl.transpose(k64_low))
        decay = ntl.exp(ntl.where(lt, gamma[:, None] - gamma[None, :], 0.0))
        l_mat = ntl.where(lt, kk * decay * b64[:, None], 0.0)
        l_base = pid * 4096 + r64[:, None] * 64 + r64[None, :]
        ntl.store(l_buf.source.data_ptr() + l_base, l_mat)


def chunk_gdr_inv_wu_layout(
    l_buf, k_buf, v, g_buf, beta, cu_seqlens, chunk_offsets, chunk_req, chunk_local,
    a_buf, w_buf, u_buf, b_req, hv, group_ratio, v_s1, v_s2, b_s1, b_s2,
):
    return (
        l_buf.tile((1,)), k_buf.tile((1,)), v.tile((1,)), g_buf.tile((1,)),
        beta.tile((1,)), cu_seqlens.tile((1,)), chunk_offsets.tile((1,)),
        chunk_req.tile((1,)), chunk_local.tile((1,)),
        a_buf.tile((1,)), w_buf.tile((1,)), u_buf.tile((1,)),
        b_req, hv, group_ratio, v_s1, v_s2, b_s1, b_s2,
    )


def chunk_gdr_inv_wu_app(
    l_buf, k_buf, v, g_buf, beta, cu_seqlens, chunk_offsets, chunk_req, chunk_local,
    a_buf, w_buf, u_buf, b_req, hv, group_ratio, v_s1, v_s2, b_s1, b_s2,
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

        l00 = ntl.load(
            l_buf.source.data_ptr() + base + r16[:, None] * 64 + r16[None, :]
        )
        a00 = eye - l00
        p = ntl.dot_ieee(l00, l00)
        a00 = a00 + ntl.dot_ieee(a00, p)
        p = ntl.dot_ieee(p, p)
        a00 = a00 + ntl.dot_ieee(a00, p)
        p = ntl.dot_ieee(p, p)
        a00 = a00 + ntl.dot_ieee(a00, p)

        l11 = ntl.load(
            l_buf.source.data_ptr()
            + base + (r16[:, None] + 16) * 64 + (r16[None, :] + 16)
        )
        a11 = eye - l11
        p = ntl.dot_ieee(l11, l11)
        a11 = a11 + ntl.dot_ieee(a11, p)
        p = ntl.dot_ieee(p, p)
        a11 = a11 + ntl.dot_ieee(a11, p)
        p = ntl.dot_ieee(p, p)
        a11 = a11 + ntl.dot_ieee(a11, p)

        l22 = ntl.load(
            l_buf.source.data_ptr()
            + base + (r16[:, None] + 32) * 64 + (r16[None, :] + 32)
        )
        a22 = eye - l22
        p = ntl.dot_ieee(l22, l22)
        a22 = a22 + ntl.dot_ieee(a22, p)
        p = ntl.dot_ieee(p, p)
        a22 = a22 + ntl.dot_ieee(a22, p)
        p = ntl.dot_ieee(p, p)
        a22 = a22 + ntl.dot_ieee(a22, p)

        l33 = ntl.load(
            l_buf.source.data_ptr()
            + base + (r16[:, None] + 48) * 64 + (r16[None, :] + 48)
        )
        a33 = eye - l33
        p = ntl.dot_ieee(l33, l33)
        a33 = a33 + ntl.dot_ieee(a33, p)
        p = ntl.dot_ieee(p, p)
        a33 = a33 + ntl.dot_ieee(a33, p)
        p = ntl.dot_ieee(p, p)
        a33 = a33 + ntl.dot_ieee(a33, p)

        l10 = ntl.load(
            l_buf.source.data_ptr() + base + (r16[:, None] + 16) * 64 + r16[None, :]
        )
        l20 = ntl.load(
            l_buf.source.data_ptr() + base + (r16[:, None] + 32) * 64 + r16[None, :]
        )
        l21 = ntl.load(
            l_buf.source.data_ptr()
            + base + (r16[:, None] + 32) * 64 + (r16[None, :] + 16)
        )
        l30 = ntl.load(
            l_buf.source.data_ptr() + base + (r16[:, None] + 48) * 64 + r16[None, :]
        )
        l31 = ntl.load(
            l_buf.source.data_ptr()
            + base + (r16[:, None] + 48) * 64 + (r16[None, :] + 16)
        )
        l32 = ntl.load(
            l_buf.source.data_ptr()
            + base + (r16[:, None] + 48) * 64 + (r16[None, :] + 32)
        )

        a10 = -ntl.dot_ieee(a11, ntl.dot_ieee(l10, a00))
        a21 = -ntl.dot_ieee(a22, ntl.dot_ieee(l21, a11))
        a32 = -ntl.dot_ieee(a33, ntl.dot_ieee(l32, a22))
        a20 = -ntl.dot_ieee(a22, ntl.dot_ieee(l20, a00) + ntl.dot_ieee(l21, a10))
        a31 = -ntl.dot_ieee(a33, ntl.dot_ieee(l31, a11) + ntl.dot_ieee(l32, a21))
        a30 = -ntl.dot_ieee(
            a33,
            ntl.dot_ieee(l30, a00) + ntl.dot_ieee(l31, a10) + ntl.dot_ieee(l32, a20),
        )

        z16 = ntl.zeros((16, 16), dtype=ntl.{ntl_dtype})
        ntl.store(
            a_buf.source.data_ptr() + base + r16[:, None] * 64 + r16[None, :],
            a00.to(ntl.{ntl_dtype}),
        )
        ntl.store(
            a_buf.source.data_ptr() + base + r16[:, None] * 64 + (r16[None, :] + 16),
            z16,
        )
        ntl.store(
            a_buf.source.data_ptr() + base + r16[:, None] * 64 + (r16[None, :] + 32),
            z16,
        )
        ntl.store(
            a_buf.source.data_ptr() + base + r16[:, None] * 64 + (r16[None, :] + 48),
            z16,
        )
        ntl.store(
            a_buf.source.data_ptr() + base + (r16[:, None] + 16) * 64 + r16[None, :],
            a10.to(ntl.{ntl_dtype}),
        )
        ntl.store(
            a_buf.source.data_ptr()
            + base + (r16[:, None] + 16) * 64 + (r16[None, :] + 16),
            a11.to(ntl.{ntl_dtype}),
        )
        ntl.store(
            a_buf.source.data_ptr()
            + base + (r16[:, None] + 16) * 64 + (r16[None, :] + 32),
            z16,
        )
        ntl.store(
            a_buf.source.data_ptr()
            + base + (r16[:, None] + 16) * 64 + (r16[None, :] + 48),
            z16,
        )
        ntl.store(
            a_buf.source.data_ptr() + base + (r16[:, None] + 32) * 64 + r16[None, :],
            a20.to(ntl.{ntl_dtype}),
        )
        ntl.store(
            a_buf.source.data_ptr()
            + base + (r16[:, None] + 32) * 64 + (r16[None, :] + 16),
            a21.to(ntl.{ntl_dtype}),
        )
        ntl.store(
            a_buf.source.data_ptr()
            + base + (r16[:, None] + 32) * 64 + (r16[None, :] + 32),
            a22.to(ntl.{ntl_dtype}),
        )
        ntl.store(
            a_buf.source.data_ptr()
            + base + (r16[:, None] + 32) * 64 + (r16[None, :] + 48),
            z16,
        )
        ntl.store(
            a_buf.source.data_ptr() + base + (r16[:, None] + 48) * 64 + r16[None, :],
            a30.to(ntl.{ntl_dtype}),
        )
        ntl.store(
            a_buf.source.data_ptr()
            + base + (r16[:, None] + 48) * 64 + (r16[None, :] + 16),
            a31.to(ntl.{ntl_dtype}),
        )
        ntl.store(
            a_buf.source.data_ptr()
            + base + (r16[:, None] + 48) * 64 + (r16[None, :] + 32),
            a32.to(ntl.{ntl_dtype}),
        )
        ntl.store(
            a_buf.source.data_ptr()
            + base + (r16[:, None] + 48) * 64 + (r16[None, :] + 48),
            a33.to(ntl.{ntl_dtype}),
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
            + ((t_start + t64)[:, None] * hk_total + head_k) * 128 + dk[None, :],
            m64[:, None], 0.0,
        ).to(ntl.float32)
        ks64 = (k64 * (b64 * ntl.exp(gamma))[:, None]).to(ntl.{ntl_dtype})
        w64 = ntl.dot(a64, ks64)
        ntl.store(
            w_buf.source.data_ptr()
            + ((t_start + t64)[:, None] * hv + head_v) * 128 + dk[None, :],
            w64.to(ntl.{ntl_dtype}), m64[:, None],
        )

        v64 = ntl.load(
            v.source.data_ptr()
            + (t_start + t64)[:, None] * v_s1 + head_v * v_s2 + dk[None, :],
            m64[:, None], 0.0,
        ).to(ntl.float32)
        vs64 = (v64 * b64[:, None]).to(ntl.{ntl_dtype})
        u64 = ntl.dot(a64, vs64)
        ntl.store(
            u_buf.source.data_ptr()
            + ((t_start + t64)[:, None] * hv + head_v) * 128 + dk[None, :],
            u64.to(ntl.{ntl_dtype}), m64[:, None],
        )


def chunk_gdr_state_layout(
    w_buf, u_buf, k_buf, g_buf, state, cu_seqlens, chunk_offsets,
    init_idx, final_idx, h_buf, hv, group_ratio,
):
    return (
        w_buf.tile((1,)), u_buf.tile((1,)), k_buf.tile((1,)), g_buf.tile((1,)),
        state.tile((1,)), cu_seqlens.tile((1,)), chunk_offsets.tile((1,)),
        init_idx.tile((1,)), final_idx.tile((1,)), h_buf.tile((1,)),
        hv, group_ratio,
    )


def chunk_gdr_state_app(
    w_buf, u_buf, k_buf, g_buf, state, cu_seqlens, chunk_offsets,
    init_idx, final_idx, h_buf, hv, group_ratio,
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
        + ((rslot * hv + head_v) * 128 + dv[None, :]) * 128 + dk[:, None]
    ).to(ntl.float32)

    for chk in range(0, n_chunks):
        c_start = chk * 64
        t64 = c_start + r64
        m64 = t64 < seq_len
        t_last = ntl.minimum(c_start + 63, seq_len - 1)

        s_low = s_t.to(ntl.{ntl_dtype})
        h_idx = (c_base + chk) * hv + head_v
        ntl.store(
            h_buf.source.data_ptr() + (h_idx * 128 + dk[:, None]) * 128 + dv[None, :],
            s_low,
        )

        gamma = ntl.load(
            g_buf.source.data_ptr() + (t_start + t64) * hv + head_v, m64, 0.0
        )
        g_last = ntl.load(
            g_buf.source.data_ptr() + (t_start + t_last) * hv + head_v
        )

        w_tile = ntl.load(
            w_buf.source.data_ptr()
            + ((t_start + t64)[:, None] * hv + head_v) * 128 + dk[None, :],
            m64[:, None], 0.0,
        )
        u_ptr = (
            u_buf.source.data_ptr()
            + ((t_start + t64)[:, None] * hv + head_v) * 128 + dv[None, :]
        )
        u0_tile = ntl.load(u_ptr, m64[:, None], 0.0).to(ntl.float32)

        u_tile = u0_tile - ntl.dot(w_tile, s_low)
        u_low = ntl.where(m64[:, None], u_tile, 0.0).to(ntl.{ntl_dtype})
        ntl.store(u_ptr, u_low, m64[:, None])

        k_tile = ntl.load(
            k_buf.source.data_ptr()
            + ((t_start + t64)[:, None] * hk_total + head_k) * 128 + dk[None, :],
            m64[:, None], 0.0,
        )
        k_scale = ntl.where(
            m64, ntl.exp(ntl.where(m64, g_last - gamma, 0.0)), 0.0
        )
        k_decay = (k_tile.to(ntl.float32) * k_scale[:, None]).to(ntl.{ntl_dtype})
        s_t = s_t * ntl.exp(g_last) + ntl.dot(ntl.transpose(k_decay), u_low)

    ntl.store(
        state.source.data_ptr()
        + ((wslot * hv + head_v) * 128 + dv[None, :]) * 128 + dk[:, None],
        s_t.to(ntl.{ntl_dtype}),
    )


def chunk_gdr_out_layout(
    q, k_buf, u_buf, h_buf, g_buf, cu_seqlens,
    chunk_offsets, chunk_req, chunk_local, out,
    b_req, hv, group_ratio, q_s1, q_s2, o_s1, o_s2, use_l2norm,
):
    return (
        q.tile((1,)), k_buf.tile((1,)), u_buf.tile((1,)), h_buf.tile((1,)),
        g_buf.tile((1,)), cu_seqlens.tile((1,)), chunk_offsets.tile((1,)),
        chunk_req.tile((1,)), chunk_local.tile((1,)), out.tile((1,)),
        b_req, hv, group_ratio, q_s1, q_s2, o_s1, o_s2, use_l2norm,
    )


def chunk_gdr_out_app(
    q, k_buf, u_buf, h_buf, g_buf, cu_seqlens,
    chunk_offsets, chunk_req, chunk_local, out,
    b_req, hv, group_ratio, q_s1, q_s2, o_s1, o_s2, use_l2norm,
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
            + (t_start + t64)[:, None] * q_s1 + head_k * q_s2 + dk[None, :],
            m64[:, None], 0.0,
        ).to(ntl.float32)
        if use_l2norm != 0:
            q_tile = q_tile * ntl.rsqrt(ntl.sum(q_tile * q_tile, 1) + 1e-6)[:, None]
        q_low = (q_tile * 0.08838834764831845).to(ntl.{ntl_dtype})

        k_low = ntl.load(
            k_buf.source.data_ptr()
            + ((t_start + t64)[:, None] * hk_total + head_k) * 128 + dk[None, :],
            m64[:, None], 0.0,
        )
        qk = ntl.dot(q_low, ntl.transpose(k_low))
        decay = ntl.exp(ntl.where(causal, gamma[:, None] - gamma[None, :], 0.0))
        qk_low = ntl.where(causal, qk * decay, 0.0).to(ntl.{ntl_dtype})

        exp_g = ntl.exp(gamma)[:, None]
        dv0 = ntl.arange(0, 64)
        h0 = ntl.load(
            h_buf.source.data_ptr() + (pid * 128 + dk[:, None]) * 128 + dv0[None, :]
        )
        u0 = ntl.load(
            u_buf.source.data_ptr()
            + ((t_start + t64)[:, None] * hv + head_v) * 128 + dv0[None, :],
            m64[:, None], 0.0,
        )
        o0 = ntl.dot(q_low, h0) * exp_g + ntl.dot(qk_low, u0)
        ntl.store(
            out.source.data_ptr()
            + (t_start + t64)[:, None] * o_s1 + head_v * o_s2 + dv0[None, :],
            o0.to(ntl.{ntl_dtype}), m64[:, None],
        )

        dv1 = 64 + ntl.arange(0, 64)
        h1 = ntl.load(
            h_buf.source.data_ptr() + (pid * 128 + dk[:, None]) * 128 + dv1[None, :]
        )
        u1 = ntl.load(
            u_buf.source.data_ptr()
            + ((t_start + t64)[:, None] * hv + head_v) * 128 + dv1[None, :],
            m64[:, None], 0.0,
        )
        o1 = ntl.dot(q_low, h1) * exp_g + ntl.dot(qk_low, u1)
        ntl.store(
            out.source.data_ptr()
            + (t_start + t64)[:, None] * o_s1 + head_v * o_s2 + dv1[None, :],
            o1.to(ntl.{ntl_dtype}), m64[:, None],
        )


def gdn_gating_layout(
    a_log, a_in, b_in, dt_bias, g_out, beta_out,
    total, hidden, beta, threshold,
):
    return (
        a_log.tile((1,)), a_in.tile((1,)), b_in.tile((1,)), dt_bias.tile((1,)),
        g_out.tile((1,)), beta_out.tile((1,)), total, hidden, beta, threshold,
    )


def gdn_gating_app(
    a_log, a_in, b_in, dt_bias, g_out, beta_out,
    total, hidden, beta, threshold,
):
    pid = ntl.program_id(0)
    idx = pid * 256 + ntl.arange(0, 256)
    mask = idx < total
    h = idx % hidden
    a_val = ntl.load(a_in.source.data_ptr() + idx, mask, 0.0).to(ntl.float32)
    b_val = ntl.load(b_in.source.data_ptr() + idx, mask, 0.0).to(ntl.float32)
    dt_val = ntl.load(dt_bias.source.data_ptr() + h, mask, 0.0).to(ntl.float32)
    al_val = ntl.load(a_log.source.data_ptr() + h, mask, 0.0).to(ntl.float32)
    x = a_val + dt_val
    bx = beta * x
    sp = ntl.where(
        bx <= threshold,
        ntl.log(1.0 + ntl.exp(ntl.minimum(bx, threshold))) / beta,
        x,
    )
    g_val = -ntl.exp(al_val) * sp
    beta_val = 1.0 / (1.0 + ntl.exp(-b_val))
    ntl.store(g_out.source.data_ptr() + idx, g_val, mask)
    ntl.store(beta_out.source.data_ptr() + idx, beta_val, mask)
"""


def _materialize(out_dir: Path, name: str, source: str):
    path = out_dir / f"_{name}_recipe.py"
    path.write_text(source, encoding="utf-8")
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _t1(dtype):
    return nt.Tensor(1, dtype=dtype)


def _s64():
    return nt.Tensor(0, dtype=nt.int64)


def _sf32():
    return nt.Tensor(0, dtype=nt.float32)


def _export(
    out_path,
    layout,
    app,
    tensors,
    name,
    num_warps=4,
    aligned_inputs=(),
    divisible_by=None,
):
    art = lower(
        layout, app, tensors, backend="triton", kernel_name=name, max_num_configs=1
    )
    metax_aot.export_metax(
        art,
        out_path,
        block=256,
        num_warps=num_warps,
        num_stages=1,
        aligned_inputs=aligned_inputs,
        divisible_by=divisible_by,
    )
    return name


def emit(out_dir, dtypes):
    """Export all GDN kernels (BF16/FP16) plus shared int32 chunk metadata kernel."""
    out_path = Path(out_dir)
    exported = []

    meta_mod = _materialize(out_path, "gdn_chunk_meta", _META_TEMPLATE)
    exported.append(
        _export(
            out_path,
            meta_mod.chunk_meta_layout,
            meta_mod.chunk_meta_app,
            [_t1(nt.int32), _t1(nt.int32), _t1(nt.int32), _t1(nt.int32), _s64()],
            "nt_metax_gdn_chunk_meta",
            num_warps=1,
        )
    )

    for nt_dtype, suffix in dtypes:
        ntl_dtype = "bfloat16" if suffix == "bf16" else "float16"
        mod = _materialize(
            out_path,
            f"gdn_{suffix}",
            _GDN_TEMPLATE.format(ntl_dtype=ntl_dtype),
        )
        td = nt_dtype
        ti = nt.int32
        tf = nt.float32

        specs = [
            (
                mod.conv1d_decode_layout,
                mod.conv1d_decode_app,
                [_t1(td), _t1(td), _t1(td), _t1(td), _t1(ti), _t1(ti), _t1(td)]
                + [_s64()] * 5,
                f"nt_metax_conv1d_decode_{suffix}",
                (0, 1, 2, 3, 6),
                {8: 16, 9: 16, 10: 16},
            ),
            (
                mod.conv1d_prefill_layout,
                mod.conv1d_prefill_app,
                [
                    _t1(td), _t1(td), _t1(td), _t1(td), _t1(ti), _t1(ti),
                    _t1(ti), _t1(ti), _t1(ti), _t1(td),
                ]
                + [_s64()] * 5,
                f"nt_metax_conv1d_prefill_{suffix}",
                (0, 1, 2, 3, 9),
                {11: 16, 12: 16, 13: 16},
            ),
            (
                mod.conv1d_state_update_layout,
                mod.conv1d_state_update_app,
                [_t1(td), _t1(td), _t1(ti), _t1(ti), _t1(ti)] + [_s64()] * 3,
                f"nt_metax_conv1d_state_update_{suffix}",
                (0, 1),
                {6: 16, 7: 16},
            ),
            (
                mod.recurrent_gdr_layout,
                mod.recurrent_gdr_app,
                [
                    _t1(td), _t1(td), _t1(td), _t1(tf), _t1(tf),
                    _t1(td), _t1(ti), _t1(ti), _t1(td),
                ]
                + [_s64()] * 15,
                f"nt_metax_recurrent_gdr_{suffix}",
                (0, 1, 2, 5, 8),
                {11: 16, 12: 16, 13: 16, 14: 16, 15: 16, 16: 16, 21: 16, 22: 16},
            ),
            (
                mod.chunk_gdr_kgram_layout,
                mod.chunk_gdr_kgram_app,
                [
                    _t1(td), _t1(tf), _t1(tf), _t1(ti), _t1(ti), _t1(ti), _t1(ti),
                    _t1(td), _t1(tf), _t1(tf),
                ]
                + [_s64()] * 10,
                f"nt_metax_chunk_gdr_kgram_{suffix}",
                (0, 7, 9),
                {13: 16, 14: 16},
            ),
            (
                mod.chunk_gdr_inv_wu_layout,
                mod.chunk_gdr_inv_wu_app,
                [
                    _t1(tf), _t1(td), _t1(td), _t1(tf), _t1(tf), _t1(ti),
                    _t1(ti), _t1(ti), _t1(ti), _t1(td), _t1(td), _t1(td),
                ]
                + [_s64()] * 7,
                f"nt_metax_chunk_gdr_inv_wu_{suffix}",
                (0, 1, 2, 9, 10, 11),
                {15: 16, 16: 16},
            ),
            (
                mod.chunk_gdr_state_layout,
                mod.chunk_gdr_state_app,
                [
                    _t1(td), _t1(td), _t1(td), _t1(tf), _t1(td), _t1(ti),
                    _t1(ti), _t1(ti), _t1(ti), _t1(td),
                ]
                + [_s64()] * 2,
                f"nt_metax_chunk_gdr_state_{suffix}",
                (0, 1, 2, 4, 9),
                None,
            ),
            (
                mod.chunk_gdr_out_layout,
                mod.chunk_gdr_out_app,
                [
                    _t1(td), _t1(td), _t1(td), _t1(td), _t1(tf), _t1(ti),
                    _t1(ti), _t1(ti), _t1(ti), _t1(td),
                ]
                + [_s64()] * 8,
                f"nt_metax_chunk_gdr_out_{suffix}",
                (0, 1, 2, 3, 9),
                {13: 16, 14: 16, 15: 16, 16: 16},
            ),
            (
                mod.gdn_gating_layout,
                mod.gdn_gating_app,
                [
                    _t1(td), _t1(td), _t1(td), _t1(td), _t1(tf), _t1(tf),
                    _s64(), _s64(), _sf32(), _sf32(),
                ],
                f"nt_metax_gdn_gating_{suffix}",
                (0, 1, 2, 3, 4, 5),
                None,
            ),
        ]

        for layout, app, tensors, name, aligned, div_by in specs:
            exported.append(
                _export(
                    out_path,
                    layout,
                    app,
                    tensors,
                    name,
                    aligned_inputs=aligned,
                    divisible_by=div_by,
                )
            )

    return exported
