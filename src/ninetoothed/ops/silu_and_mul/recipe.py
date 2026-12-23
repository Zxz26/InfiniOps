"""SiluAndMul NineToothed Triton AOT recipes (pointer-2D and tiled-2D)."""

import ninetoothed as nt
import ninetoothed.language as ntl

from triton_builder import KernelSpec


def _make_ptr_silu_and_mul():
    def layout(src, half_width, out):
        return src.tile((1, 2048)), half_width, out.tile((1, 2048))

    def app(src, half_width, out):
        pid = ntl.program_id(0)
        tiles_per_row = (half_width + 2047) // 2048
        row = pid // tiles_per_row
        col = (pid % tiles_per_row) * 2048 + ntl.arange(0, 2048)
        safe_col = ntl.minimum(col, half_width - 1)
        row_base = src.source.data_ptr() + row * (2 * half_width)
        gate = ntl.load(row_base + safe_col).to(ntl.float32)
        up = ntl.load(row_base + half_width + safe_col).to(ntl.float32)
        out = ((gate / (1.0 + ntl.exp(-gate))) * up).to(out.dtype)[None, :]

    return layout, app


def _make_tile_silu_and_mul(block: int):
    def layout(gate, up, out):
        return gate.tile((1, block)), up.tile((1, block)), out.tile((1, block))

    def app(gate, up, out):
        g = gate.to(ntl.float32)
        out = ((g / (1.0 + ntl.exp(-g))) * up.to(ntl.float32)).to(out.dtype)

    return layout, app


def kernel_specs(
    prefix: str,
    dtypes,
    *,
    mode: str = "tile_2d",
    block: int = 2048,
    num_warps: int = 4,
    num_stages: int = 1,
    en_wmma: bool | None = None,
) -> list[KernelSpec]:
    """Return BF16/FP16 SiluAndMul KernelSpecs."""
    if mode == "ptr_2d":
        layout, app = _make_ptr_silu_and_mul()
    elif mode == "tile_2d":
        layout, app = _make_tile_silu_and_mul(block)
    else:
        raise ValueError(f"Unsupported SiluAndMul mode: {mode}")

    extra = {"en_wmma": en_wmma} if en_wmma is not None else None
    specs = []

    for nt_dtype, suffix in dtypes:
        mat2 = tuple(nt.Tensor(2, dtype=nt_dtype, other=0) for _ in range(3))
        if mode == "ptr_2d":
            tensors = (mat2[0], nt.Tensor(0, dtype=nt.int64), mat2[2])
            const_strides = {(0, 0): 0, (0, 1): 0, (2, 1): 1}
            aligned_inputs = (0, 2)
            divisible_by = {(2, "sizes", 1): 16, (2, "strides", 0): 16}
        else:
            tensors = mat2
            const_strides = {(0, 1): 1, (1, 1): 1, (2, 1): 1}
            aligned_inputs = (0, 1, 2)
            divisible_by = {
                (0, "sizes", 1): 16,
                (0, "strides", 0): 16,
                (1, "sizes", 1): 16,
                (1, "strides", 0): 16,
                (2, "sizes", 1): 16,
                (2, "strides", 0): 16,
            }

        specs.append(
            KernelSpec(
                name=f"{prefix}_silu_and_mul_{suffix}",
                layout=layout,
                application=app,
                tensors=tensors,
                block=block,
                num_warps=num_warps,
                num_stages=num_stages,
                const_strides=const_strides,
                aligned_inputs=aligned_inputs,
                divisible_by=divisible_by,
                extra_export_kwargs=extra,
            )
        )

    return specs
