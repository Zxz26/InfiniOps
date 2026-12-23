"""AscendC row-wise Softmax recipe."""

from ninetoothed import language as ntl


def arrange_softmax(x, y):
    block_size = 8192

    return x.tile((1, block_size)), y.tile((1, block_size))


def softmax(x, y):
    xf = ntl.cast(x, ntl.float32)
    mx = ntl.max(xf, axis=1)
    ex = ntl.exp(xf - mx)
    sm = ntl.sum(ex, axis=1)
    y = ntl.cast(ex / sm, y.dtype)
