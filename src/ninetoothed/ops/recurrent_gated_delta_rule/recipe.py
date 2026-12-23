"""RecurrentGatedDeltaRule NineToothed recipe (decode T=1, Dv_tile=32, D=128)."""

import ninetoothed as nt
import ninetoothed.language as ntl

from triton_builder import KernelSpec


def _t1(dtype):
    return nt.Tensor(1, dtype=dtype)


def _s64():
    return nt.Tensor(0, dtype=nt.int64)


def recurrent_gdr_layout(
    q,
    k,
    v,
    g,
    beta,
    state,
    init_idx,
    final_idx,
    out,
    hv,
    group_ratio,
    q_s0,
    q_s2,
    k_s0,
    k_s2,
    v_s0,
    v_s2,
    g_s0,
    g_s2,
    b_s0,
    b_s2,
    o_s0,
    o_s2,
    use_l2norm,
):
    return (
        q.tile((1,)),
        k.tile((1,)),
        v.tile((1,)),
        g.tile((1,)),
        beta.tile((1,)),
        state.tile((1,)),
        init_idx.tile((1,)),
        final_idx.tile((1,)),
        out.tile((1,)),
        hv,
        group_ratio,
        q_s0,
        q_s2,
        k_s0,
        k_s2,
        v_s0,
        v_s2,
        g_s0,
        g_s2,
        b_s0,
        b_s2,
        o_s0,
        o_s2,
        use_l2norm,
    )


def recurrent_gdr_app(
    q,
    k,
    v,
    g,
    beta,
    state,
    init_idx,
    final_idx,
    out,
    hv,
    group_ratio,
    q_s0,
    q_s2,
    k_s0,
    k_s2,
    v_s0,
    v_s2,
    g_s0,
    g_s2,
    b_s0,
    b_s2,
    o_s0,
    o_s2,
    use_l2norm,
):
    pid = ntl.program_id(0)
    dv_blk = pid % 4
    tmp = pid // 4
    head_v = tmp % hv
    req = tmp // hv
    head_k = head_v // group_ratio

    dk = ntl.arange(0, 128)
    dv = dv_blk * 32 + ntl.arange(0, 32)

    q_vec = ntl.load(q.source.data_ptr() + req * q_s0 + head_k * q_s2 + dk).to(
        ntl.float32
    )
    k_vec = ntl.load(k.source.data_ptr() + req * k_s0 + head_k * k_s2 + dk).to(
        ntl.float32
    )
    if use_l2norm != 0:
        q_vec = q_vec * ntl.rsqrt(ntl.sum(q_vec * q_vec, 0) + 1e-6)
        k_vec = k_vec * ntl.rsqrt(ntl.sum(k_vec * k_vec, 0) + 1e-6)
    q_vec = q_vec * 0.08838834764831845

    v_tile = ntl.load(v.source.data_ptr() + req * v_s0 + head_v * v_s2 + dv).to(
        ntl.float32
    )
    g_val = ntl.load(g.source.data_ptr() + req * g_s0 + head_v * g_s2).to(ntl.float32)
    beta_val = ntl.load(beta.source.data_ptr() + req * b_s0 + head_v * b_s2).to(
        ntl.float32
    )

    rslot = ntl.load(init_idx.source.data_ptr() + req).to(ntl.int64)
    wslot = ntl.load(final_idx.source.data_ptr() + req).to(ntl.int64)

    r_base = ((rslot * hv + head_v) * 128 + dv[:, None]) * 128 + dk[None, :]
    s_tile = ntl.load(state.source.data_ptr() + r_base).to(ntl.float32)

    s_tile = s_tile * ntl.exp(g_val)
    sk = ntl.sum(s_tile * k_vec[None, :], 1)
    v_new = beta_val * (v_tile - sk)
    s_tile = s_tile + v_new[:, None] * k_vec[None, :]

    w_base = ((wslot * hv + head_v) * 128 + dv[:, None]) * 128 + dk[None, :]
    ntl.store(state.source.data_ptr() + w_base, s_tile.to(state.dtype))

    o_tile = ntl.sum(s_tile * q_vec[None, :], 1)
    ntl.store(
        out.source.data_ptr() + req * o_s0 + head_v * o_s2 + dv,
        o_tile.to(out.dtype),
    )


def kernel_specs(prefix: str, dtypes) -> list[KernelSpec]:
    """Return RecurrentGatedDeltaRule KernelSpecs for all dtypes."""
    ti = nt.int32
    tf = nt.float32
    return [
        KernelSpec(
            name=f"{prefix}_recurrent_gdr_{suffix}",
            layout=recurrent_gdr_layout,
            application=recurrent_gdr_app,
            tensors=(
                _t1(td),
                _t1(td),
                _t1(td),
                _t1(tf),
                _t1(tf),
                _t1(td),
                _t1(ti),
                _t1(ti),
                _t1(td),
                *(_s64() for _ in range(15)),
            ),
            aligned_inputs=(0, 1, 2, 5, 8),
            divisible_by={
                11: 16,
                12: 16,
                13: 16,
                14: 16,
                15: 16,
                16: 16,
                21: 16,
                22: 16,
            },
        )
        for td, suffix in dtypes
    ]
