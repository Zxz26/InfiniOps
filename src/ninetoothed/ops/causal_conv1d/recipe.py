"""CausalConv1d NineToothed recipes (K=4, state_len=3, prefill + decode).

Also provides the shared zero-sync int32 chunk metadata builder used by
packed GDN operators (`CausalConv1d` and `ChunkGatedDeltaRule`).
"""

import ninetoothed as nt
import ninetoothed.language as ntl

from triton_builder import KernelSpec


def _t1(dtype):
    return nt.Tensor(1, dtype=dtype)


def _s64():
    return nt.Tensor(0, dtype=nt.int64)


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


def chunk_meta_spec(prefix: str) -> KernelSpec:
    """Return the shared packed chunk-metadata kernel spec."""
    ti = nt.int32
    return KernelSpec(
        name=f"{prefix}_gdn_chunk_meta",
        layout=chunk_meta_layout,
        application=chunk_meta_app,
        tensors=(_t1(ti), _t1(ti), _t1(ti), _t1(ti), _s64()),
        num_warps=1,
    )


def conv1d_decode_layout(
    qkv,
    weight,
    state,
    bias,
    init_idx,
    final_idx,
    out,
    b_req,
    channels,
    qkv_s0,
    out_s0,
    has_bias,
):
    return (
        qkv.tile((1,)),
        weight.tile((1,)),
        state.tile((1,)),
        bias.tile((1,)),
        init_idx.tile((1,)),
        final_idx.tile((1,)),
        out.tile((1,)),
        b_req,
        channels,
        qkv_s0,
        out_s0,
        has_bias,
    )


def conv1d_decode_app(
    qkv,
    weight,
    state,
    bias,
    init_idx,
    final_idx,
    out,
    b_req,
    channels,
    qkv_s0,
    out_s0,
    has_bias,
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
    b_val = ntl.load(bias.source.data_ptr() + cs, mask & (has_bias != 0), 0.0).to(
        ntl.float32
    )
    acc = acc + b_val
    ntl.store(
        out.source.data_ptr() + req * out_s0 + cs,
        acc.to(out.dtype),
        mask,
    )
    ws_base = (wslot * channels + cs) * 3
    ntl.store(state.source.data_ptr() + ws_base + 0, s1, mask)
    ntl.store(state.source.data_ptr() + ws_base + 1, s2, mask)
    ntl.store(state.source.data_ptr() + ws_base + 2, x, mask)


def conv1d_prefill_layout(
    qkv,
    weight,
    state,
    bias,
    cu_seqlens,
    init_idx,
    chunk_offsets,
    chunk_req,
    chunk_local,
    out,
    b_req,
    channels,
    qkv_s1,
    out_s1,
    has_bias,
):
    return (
        qkv.tile((1,)),
        weight.tile((1,)),
        state.tile((1,)),
        bias.tile((1,)),
        cu_seqlens.tile((1,)),
        init_idx.tile((1,)),
        chunk_offsets.tile((1,)),
        chunk_req.tile((1,)),
        chunk_local.tile((1,)),
        out.tile((1,)),
        b_req,
        channels,
        qkv_s1,
        out_s1,
        has_bias,
    )


def conv1d_prefill_app(
    qkv,
    weight,
    state,
    bias,
    cu_seqlens,
    init_idx,
    chunk_offsets,
    chunk_req,
    chunk_local,
    out,
    b_req,
    channels,
    qkv_s1,
    out_s1,
    has_bias,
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
        w0 = ntl.load(weight.source.data_ptr() + w_base + 0, c_mask, 0.0).to(
            ntl.float32
        )
        w1 = ntl.load(weight.source.data_ptr() + w_base + 1, c_mask, 0.0).to(
            ntl.float32
        )
        w2 = ntl.load(weight.source.data_ptr() + w_base + 2, c_mask, 0.0).to(
            ntl.float32
        )
        w3 = ntl.load(weight.source.data_ptr() + w_base + 3, c_mask, 0.0).to(
            ntl.float32
        )
        b_val = ntl.load(bias.source.data_ptr() + cs, c_mask & (has_bias != 0), 0.0).to(
            ntl.float32
        )

        s_base = (rslot * channels + cs) * 3
        st0 = ntl.load(state.source.data_ptr() + s_base + 0, c_mask, 0.0).to(
            ntl.float32
        )
        st1 = ntl.load(state.source.data_ptr() + s_base + 1, c_mask, 0.0).to(
            ntl.float32
        )
        st2 = ntl.load(state.source.data_ptr() + s_base + 2, c_mask, 0.0).to(
            ntl.float32
        )

        m3 = t_mask[:, None] & c_mask[None, :]
        x3 = ntl.load(
            qkv.source.data_ptr() + (t_start + ts)[:, None] * qkv_s1 + cs[None, :],
            m3,
            0.0,
        ).to(ntl.float32)

        p2 = ts - 1
        m2 = (p2 >= 0)[:, None] & m3
        q2 = ntl.load(
            qkv.source.data_ptr()
            + (t_start + ntl.maximum(p2, 0))[:, None] * qkv_s1
            + cs[None, :],
            m2,
            0.0,
        ).to(ntl.float32)
        x2 = ntl.where((p2 >= 0)[:, None], q2, st2[None, :])

        p1 = ts - 2
        m1 = (p1 >= 0)[:, None] & m3
        q1 = ntl.load(
            qkv.source.data_ptr()
            + (t_start + ntl.maximum(p1, 0))[:, None] * qkv_s1
            + cs[None, :],
            m1,
            0.0,
        ).to(ntl.float32)
        s1_fb = ntl.where((ts == 0)[:, None], st1[None, :], st2[None, :])
        x1 = ntl.where((p1 >= 0)[:, None], q1, s1_fb)

        p0 = ts - 3
        m0 = (p0 >= 0)[:, None] & m3
        q0 = ntl.load(
            qkv.source.data_ptr()
            + (t_start + ntl.maximum(p0, 0))[:, None] * qkv_s1
            + cs[None, :],
            m0,
            0.0,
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
            acc.to(out.dtype),
            m3,
        )


def conv1d_state_update_layout(
    qkv, state, cu_seqlens, init_idx, final_idx, b_req, channels, qkv_s1
):
    return (
        qkv.tile((1,)),
        state.tile((1,)),
        cu_seqlens.tile((1,)),
        init_idx.tile((1,)),
        final_idx.tile((1,)),
        b_req,
        channels,
        qkv_s1,
    )


def conv1d_state_update_app(
    qkv, state, cu_seqlens, init_idx, final_idx, b_req, channels, qkv_s1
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
        mask & (seq_len >= 3),
        0.0,
    )
    q_m2 = ntl.load(
        qkv.source.data_ptr() + ntl.maximum(t_end - 2, t_start) * qkv_s1 + cs,
        mask & (seq_len >= 2),
        0.0,
    )
    q_m1 = ntl.load(
        qkv.source.data_ptr() + ntl.maximum(t_end - 1, t_start) * qkv_s1 + cs,
        mask & (seq_len >= 1),
        0.0,
    )
    ns0 = ntl.where(
        seq_len >= 3,
        q_m3,
        ntl.where(seq_len == 2, st2, ntl.where(seq_len == 1, st1, st0)),
    )
    ns1 = ntl.where(seq_len >= 2, q_m2, ntl.where(seq_len == 1, st2, st1))
    ns2 = ntl.where(seq_len >= 1, q_m1, st2)
    ws_base = (wslot * channels + cs) * 3
    ntl.store(state.source.data_ptr() + ws_base + 0, ns0, mask)
    ntl.store(state.source.data_ptr() + ws_base + 1, ns1, mask)
    ntl.store(state.source.data_ptr() + ws_base + 2, ns2, mask)


def kernel_specs(prefix: str, dtypes) -> list[KernelSpec]:
    """Return CausalConv1d KernelSpecs (plus shared chunk_meta) for all dtypes."""
    specs = [chunk_meta_spec(prefix)]
    ti = nt.int32

    for td, suffix in dtypes:
        specs.extend(
            (
                KernelSpec(
                    name=f"{prefix}_conv1d_decode_{suffix}",
                    layout=conv1d_decode_layout,
                    application=conv1d_decode_app,
                    tensors=(
                        _t1(td),
                        _t1(td),
                        _t1(td),
                        _t1(td),
                        _t1(ti),
                        _t1(ti),
                        _t1(td),
                        *(_s64() for _ in range(5)),
                    ),
                    aligned_inputs=(0, 1, 2, 3, 6),
                    divisible_by={8: 16, 9: 16, 10: 16},
                ),
                KernelSpec(
                    name=f"{prefix}_conv1d_prefill_{suffix}",
                    layout=conv1d_prefill_layout,
                    application=conv1d_prefill_app,
                    tensors=(
                        _t1(td),
                        _t1(td),
                        _t1(td),
                        _t1(td),
                        _t1(ti),
                        _t1(ti),
                        _t1(ti),
                        _t1(ti),
                        _t1(ti),
                        _t1(td),
                        *(_s64() for _ in range(5)),
                    ),
                    aligned_inputs=(0, 1, 2, 3, 9),
                    divisible_by={11: 16, 12: 16, 13: 16},
                ),
                KernelSpec(
                    name=f"{prefix}_conv1d_state_update_{suffix}",
                    layout=conv1d_state_update_layout,
                    application=conv1d_state_update_app,
                    tensors=(
                        _t1(td),
                        _t1(td),
                        _t1(ti),
                        _t1(ti),
                        _t1(ti),
                        *(_s64() for _ in range(3)),
                    ),
                    aligned_inputs=(0, 1),
                    divisible_by={6: 16, 7: 16},
                ),
            )
        )

    return specs
