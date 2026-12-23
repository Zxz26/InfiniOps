"""AscendC row-wise LayerNorm recipe."""

from ninetoothed import language as ntl


def arrange_layer_norm(x, w, b, eps, y):
    block_size = 8192

    return (
        x.tile((1, block_size)),
        w.tile((block_size,)).expand((1, block_size)),
        b.tile((block_size,)).expand((1, block_size)),
        eps,
        y.tile((1, block_size)),
    )


def layer_norm(x, w, b, eps, y):
    xf = ntl.cast(x, ntl.float32)
    wf = ntl.cast(w, ntl.float32)
    bf = ntl.cast(b, ntl.float32)
    mean = ntl.sum(xf, axis=1) / x.source.shape[-1]
    diff = xf - mean
    var = ntl.sum(diff * diff, axis=1) / x.source.shape[-1]
    y = ntl.cast(diff * ntl.rsqrt(var + eps) * wf + bf, y.dtype)
