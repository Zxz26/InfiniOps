"""Pack strided QKV rows into a contiguous view."""


def arrange_copy_strided_2d(x, y):
    block_size = 4096

    return x.tile((1, block_size)), y.tile((1, block_size))


def copy_strided_2d(x, y):
    y = x  # noqa: F841
