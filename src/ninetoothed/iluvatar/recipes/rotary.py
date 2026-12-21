"""3D dynamic-stride NeoX RoPE recipe (Wave64 single-warp) for Iluvatar BI-V150."""

import ninetoothed as nt
from ninetoothed.backends.materializers import iluvatar_aot
from ninetoothed.compiler import lower
import ninetoothed.language as ntl


def rope_layout(a, b, cache, pos, heads, out1, out2):
    def tiled(t):
        z = t.tile((1, 1, 64))
        z.dtype = z.dtype.squeeze((0, 1))

        return z

    return tiled(a), tiled(b), tiled(cache), tiled(pos), heads, tiled(out1), tiled(out2)


def rope_app(a, b, cache, pos, heads, out1, out2):
    token = ntl.program_id(0) // heads
    p = ntl.load(pos.source.data_ptr() + token)
    j = ntl.arange(0, 64)
    c = ntl.load(cache.source.data_ptr() + p * 128 + j).to(ntl.float32)
    s = ntl.load(cache.source.data_ptr() + p * 128 + j + 64).to(ntl.float32)
    x = a.to(ntl.float32)
    y = b.to(ntl.float32)
    out1 = x * c - y * s  # noqa: F841
    out2 = y * c + x * s  # noqa: F841


def emit(out_dir, dtypes):
    """Export BF16/FP16 3D NeoX RoPE kernels (num_warps=1 matches Wave64 BLOCK=64)."""
    exported = []

    for nt_dtype, suffix in dtypes:
        tokens = nt.Tensor(1).shape[0]
        heads = nt.Tensor(1).shape[0]
        t3 = lambda d: nt.Tensor(shape=(tokens, heads, 64), dtype=d, other=0)  # noqa: E731
        specs = [
            t3(nt_dtype),
            t3(nt_dtype),
            t3(nt_dtype),
            t3(nt.int64),
            nt.Tensor(0, dtype=nt.int64),
            t3(nt_dtype),
            t3(nt_dtype),
        ]
        name = f"nt_iluvatar_rope_{suffix}"
        artifact = lower(
            rope_layout,
            rope_app,
            specs,
            backend="triton",
            kernel_name=name,
            max_num_configs=1,
        )
        iluvatar_aot.export_iluvatar(
            artifact,
            out_dir,
            block=64,
            num_warps=1,
            num_stages=1,
            const_strides={(i, 2): 1 for i in (0, 1, 5, 6)},
            constexpr_params={(i, "strides", 1): 128 for i in (0, 1, 5, 6)},
        )
        exported.append(name)
    return exported
