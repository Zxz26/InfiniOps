"""FusedGatedDeltaNetGating NineToothed recipe.

Formula:
  g = -exp(A_log) * softplus(a + dt_bias, beta, threshold)
  beta_out = sigmoid(b)
Both outputs are written in FP32.
"""

import ninetoothed as nt
import ninetoothed.language as ntl

from triton_builder import KernelSpec


def gdn_gating_layout(
    a_log, a_in, b_in, dt_bias, g_out, beta_out, total, hidden, beta, threshold
):
    return (
        a_log.tile((1,)),
        a_in.tile((1,)),
        b_in.tile((1,)),
        dt_bias.tile((1,)),
        g_out.tile((1,)),
        beta_out.tile((1,)),
        total,
        hidden,
        beta,
        threshold,
    )


def gdn_gating_app(
    a_log, a_in, b_in, dt_bias, g_out, beta_out, total, hidden, beta, threshold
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


def kernel_specs(prefix: str, dtypes) -> list[KernelSpec]:
    """Return FusedGatedDeltaNetGating KernelSpecs for all dtypes."""
    tf = nt.float32
    s64 = nt.Tensor(0, dtype=nt.int64)
    sf32 = nt.Tensor(0, dtype=nt.float32)
    return [
        KernelSpec(
            name=f"{prefix}_gdn_gating_{suffix}",
            layout=gdn_gating_layout,
            application=gdn_gating_app,
            tensors=(
                nt.Tensor(1, dtype=td),
                nt.Tensor(1, dtype=td),
                nt.Tensor(1, dtype=td),
                nt.Tensor(1, dtype=td),
                nt.Tensor(1, dtype=tf),
                nt.Tensor(1, dtype=tf),
                s64,
                s64,
                sf32,
                sf32,
            ),
            aligned_inputs=(0, 1, 2, 3, 4, 5),
        )
        for td, suffix in dtypes
    ]
