"""Normalize rows in FP32 with a shared scale vector."""

from ninetoothed import language as ntl


def arrange_rms_norm(x, w, eps, y):
    block_size = 8192

    return (
        x.tile((1, block_size)),
        w.tile((block_size,)).expand((1, block_size)),
        eps,
        y.tile((1, block_size)),
    )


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


def arrange_layer_norm(x, w, b, eps, y):
    block_size = 8192

    return (
        x.tile((1, block_size)),
        w.tile((block_size,)).expand((1, block_size)),
        b.tile((block_size,)).expand((1, block_size)),
        eps,
        y.tile((1, block_size)),
    )


def arrange_softmax(x, y):
    block_size = 8192

    return x.tile((1, block_size)), y.tile((1, block_size))


def rms_norm(x, w, eps, y):
    xf = ntl.cast(x, ntl.float32)
    wf = ntl.cast(w, ntl.float32)
    ms = ntl.sum(xf * xf, axis=1) / x.source.shape[-1]
    y = ntl.cast(xf * ntl.rsqrt(ms + eps) * wf, y.dtype)


def fused_add_rms_norm(x, r, w, eps, out_r, out_x):
    s = ntl.cast(x, ntl.float32) + ntl.cast(r, ntl.float32)
    out_r = ntl.cast(s, out_r.dtype)
    ms = ntl.sum(s * s, axis=1) / x.source.shape[-1]
    out_x = ntl.cast(s * ntl.rsqrt(ms + eps) * ntl.cast(w, ntl.float32), out_x.dtype)


def layer_norm(x, w, b, eps, y):
    xf = ntl.cast(x, ntl.float32)
    wf = ntl.cast(w, ntl.float32)
    bf = ntl.cast(b, ntl.float32)
    mean = ntl.sum(xf, axis=1) / x.source.shape[-1]
    diff = xf - mean
    var = ntl.sum(diff * diff, axis=1) / x.source.shape[-1]
    y = ntl.cast(diff * ntl.rsqrt(var + eps) * wf + bf, y.dtype)


def softmax(x, y):
    xf = ntl.cast(x, ntl.float32)
    mx = ntl.max(xf, axis=1)
    ex = ntl.exp(xf - mx)
    sm = ntl.sum(ex, axis=1)
    y = ntl.cast(ex / sm, y.dtype)
