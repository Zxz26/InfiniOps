"""AscendC tiled GELU activation recipes."""

from ninetoothed import language as ntl


def arrange_1d_unary(x, y):
    block_size = 4096

    return x.tile((block_size,)), y.tile((block_size,))


def gelu_none_bf16(x, y):
    xf = ntl.cast(x, ntl.float32)
    y = ntl.cast(0.5 * xf * (1.0 + ntl.erf(xf * 0.7071067811865476)), y.dtype)


def gelu_none_fp16(x, y):
    xf = ntl.cast(x, ntl.float32)
    y = 0.5 * xf * (1.0 + ntl.erf(xf * 0.7071067811865476))  # noqa: F841
