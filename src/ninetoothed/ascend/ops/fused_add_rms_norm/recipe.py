"""AscendC row-wise FusedAddRmsNorm recipe."""

from ninetoothed import language as ntl


def arrange_fused_add_rms_norm(x, r, w, eps, out_r, out_x):
    block_size = 8192

    return (
        x.tile((1, block_size)),
        r.tile((1, block_size)),
        w.tile((block_size,)).expand((1, block_size)),
        eps,
        out_r.tile((1, block_size)),
        out_x.tile((1, block_size)),
    )


def fused_add_rms_norm(x, r, w, eps, out_r, out_x):
    s = ntl.cast(x, ntl.float32) + ntl.cast(r, ntl.float32)
    out_r = ntl.cast(s, out_r.dtype)
    ms = ntl.sum(s * s, axis=1) / x.source.shape[-1]
    out_x = ntl.cast(s * ntl.rsqrt(ms + eps) * ntl.cast(w, ntl.float32), out_x.dtype)
