"""UpsampleBilinear2d NineToothed Triton AOT recipe.

4D NCHW input with arbitrary non-negative strides, bilinear interpolation in
FP32 with `align_corners` true/false, cast back to output dtype.
"""

import ninetoothed as nt
import ninetoothed.language as ntl

from triton_builder import KernelSpec


def upsample_bilinear_layout(
    src,
    out,
    n_dim,
    c_dim,
    hin,
    win,
    hout,
    wout,
    is0,
    is1,
    is2,
    is3,
    os0,
    os1,
    os2,
    os3,
    scale_h,
    scale_w,
    align_corners,
):
    return (
        src.tile((1,)),
        out.tile((1,)),
        n_dim,
        c_dim,
        hin,
        win,
        hout,
        wout,
        is0,
        is1,
        is2,
        is3,
        os0,
        os1,
        os2,
        os3,
        scale_h,
        scale_w,
        align_corners,
    )


def upsample_bilinear_app(
    src,
    out,
    n_dim,
    c_dim,
    hin,
    win,
    hout,
    wout,
    is0,
    is1,
    is2,
    is3,
    os0,
    os1,
    os2,
    os3,
    scale_h,
    scale_w,
    align_corners,
):
    pid = ntl.program_id(0)
    c_blocks = (c_dim + 255) // 256
    c_blk = pid % c_blocks
    tmp = pid // c_blocks
    ow = tmp % wout
    tmp = tmp // wout
    oh = tmp % hout
    n = tmp // hout

    cs = c_blk * 256 + ntl.arange(0, 256)
    mask = (n < n_dim) & (cs < c_dim)

    sh = ntl.where(
        align_corners != 0,
        oh.to(ntl.float32) * scale_h,
        ntl.maximum((oh.to(ntl.float32) + 0.5) * scale_h - 0.5, 0.0),
    )
    sw = ntl.where(
        align_corners != 0,
        ow.to(ntl.float32) * scale_w,
        ntl.maximum((ow.to(ntl.float32) + 0.5) * scale_w - 0.5, 0.0),
    )

    h0_f = ntl.floor(sh)
    w0_f = ntl.floor(sw)
    h0 = ntl.minimum(h0_f.to(ntl.int64), hin - 1)
    w0 = ntl.minimum(w0_f.to(ntl.int64), win - 1)
    h1 = ntl.minimum(h0 + 1, hin - 1)
    w1 = ntl.minimum(w0 + 1, win - 1)
    wh1 = ntl.where(h0 == h1, 0.0, sh - h0_f)
    ww1 = ntl.where(w0 == w1, 0.0, sw - w0_f)
    wh0 = 1.0 - wh1
    ww0 = 1.0 - ww1

    base = n * is0 + cs * is1
    v00 = ntl.load(src.source.data_ptr() + base + h0 * is2 + w0 * is3, mask, 0.0).to(
        ntl.float32
    )
    v01 = ntl.load(src.source.data_ptr() + base + h0 * is2 + w1 * is3, mask, 0.0).to(
        ntl.float32
    )
    v10 = ntl.load(src.source.data_ptr() + base + h1 * is2 + w0 * is3, mask, 0.0).to(
        ntl.float32
    )
    v11 = ntl.load(src.source.data_ptr() + base + h1 * is2 + w1 * is3, mask, 0.0).to(
        ntl.float32
    )

    val = wh0 * (ww0 * v00 + ww1 * v01) + wh1 * (ww0 * v10 + ww1 * v11)
    ntl.store(
        out.source.data_ptr() + n * os0 + cs * os1 + oh * os2 + ow * os3,
        val.to(out.dtype),
        mask,
    )


def kernel_specs(prefix: str, dtypes) -> list[KernelSpec]:
    """Return UpsampleBilinear2d KernelSpecs for all dtypes."""
    s64 = nt.Tensor(0, dtype=nt.int64)
    sf32 = nt.Tensor(0, dtype=nt.float32)
    return [
        KernelSpec(
            name=f"{prefix}_upsample_bilinear2d_{suffix}",
            layout=upsample_bilinear_layout,
            application=upsample_bilinear_app,
            tensors=(
                nt.Tensor(1, dtype=td),
                nt.Tensor(1, dtype=td),
                *(s64 for _ in range(14)),
                sf32,
                sf32,
                s64,
            ),
        )
        for td, suffix in dtypes
    ]
