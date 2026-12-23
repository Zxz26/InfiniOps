"""AscendC row-wise RMSNorm recipe."""

from ninetoothed import language as ntl


def arrange_rms_norm(x, w, eps, y):
    block_size = 8192

    return (
        x.tile((1, block_size)),
        w.tile((block_size,)).expand((1, block_size)),
        eps,
        y.tile((1, block_size)),
    )


def rms_norm(x, w, eps, y):
    xf = ntl.cast(x, ntl.float32)
    wf = ntl.cast(w, ntl.float32)
    ms = ntl.sum(xf * xf, axis=1) / x.source.shape[-1]
    y = ntl.cast(xf * ntl.rsqrt(ms + eps) * wf, y.dtype)
