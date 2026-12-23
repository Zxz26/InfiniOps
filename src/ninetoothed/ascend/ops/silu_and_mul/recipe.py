"""AscendC tiled SiLU-and-Mul gate activation recipes."""

from ninetoothed import language as ntl


def arrange_silu_and_mul(gate, up, out):
    block_size = 4096

    return (
        gate.tile((1, block_size)),
        up.tile((1, block_size)),
        out.tile((1, block_size)),
    )


def silu_and_mul_bf16(gate, up, out):
    gf = ntl.cast(gate, ntl.float32)
    uf = ntl.cast(up, ntl.float32)
    out = ntl.cast(gf * ntl.sigmoid(gf) * uf, out.dtype)


def silu_and_mul_fp16(gate, up, y):
    gf = ntl.cast(gate, ntl.float32)
    uf = ntl.cast(up, ntl.float32)
    y = gf * ntl.sigmoid(gf) * uf  # noqa: F841
