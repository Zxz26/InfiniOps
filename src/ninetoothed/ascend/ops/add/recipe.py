"""AscendC tiled vector and 2D bias addition recipes."""

from ninetoothed import language as ntl


def arrange_1d_binary_unit(x, other, y):
    block_size = 4096

    return x.tile((block_size,)), other.tile((block_size,)), y.tile((block_size,))


def arrange_2d_bias_add_unit(x, b, y):
    block_size = 4096

    return (
        x.tile((1, block_size)),
        b.tile((block_size,)).expand((1, block_size)),
        y.tile((1, block_size)),
    )


def arrange_1d_binary(x, other, alpha, y):
    block_size = 4096

    return (
        x.tile((block_size,)),
        other.tile((block_size,)),
        alpha,
        y.tile((block_size,)),
    )


def arrange_2d_bias_add(x, b, alpha, y):
    block_size = 4096

    return (
        x.tile((1, block_size)),
        b.tile((block_size,)).expand((1, block_size)),
        alpha,
        y.tile((1, block_size)),
    )


def add_1d_unit_bf16(x, other, y):
    xf = ntl.cast(x, ntl.float32)
    of = ntl.cast(other, ntl.float32)
    y = ntl.cast(xf + of, y.dtype)


def add_1d_bf16(x, other, alpha, y):
    xf = ntl.cast(x, ntl.float32)
    of = ntl.cast(other, ntl.float32)
    y = ntl.cast(xf + alpha * of, y.dtype)


def add_1d_unit_fp16(x, other, y):
    y = x + other  # noqa: F841


def add_1d_fp16(x, other, alpha, y):
    y = x + other * alpha  # noqa: F841
