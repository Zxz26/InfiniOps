"""Tiled vector addition, GELU and gate activation."""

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


def arrange_1d_unary(x, y):
    block_size = 4096

    return x.tile((block_size,)), y.tile((block_size,))


def arrange_silu_and_mul(gate, up, out):
    block_size = 4096

    return (
        gate.tile((1, block_size)),
        up.tile((1, block_size)),
        out.tile((1, block_size)),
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


def gelu_none_bf16(x, y):
    xf = ntl.cast(x, ntl.float32)
    y = ntl.cast(0.5 * xf * (1.0 + ntl.erf(xf * 0.7071067811865476)), y.dtype)


def gelu_none_fp16(x, y):
    xf = ntl.cast(x, ntl.float32)
    y = 0.5 * xf * (1.0 + ntl.erf(xf * 0.7071067811865476))  # noqa: F841


def silu_and_mul_bf16(gate, up, out):
    gf = ntl.cast(gate, ntl.float32)
    uf = ntl.cast(up, ntl.float32)
    out = ntl.cast(gf * ntl.sigmoid(gf) * uf, out.dtype)


def silu_and_mul_fp16(gate, up, y):
    gf = ntl.cast(gate, ntl.float32)
    uf = ntl.cast(up, ntl.float32)
    y = gf * ntl.sigmoid(gf) * uf  # noqa: F841
