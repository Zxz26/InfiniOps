"""Broadcast and residual Add NineToothed Triton AOT recipes."""

import ninetoothed as nt
import ninetoothed.language as ntl

from triton_builder import KernelSpec


def _arange_1024():
    return ntl.arange(0, 1024)


def _arange_2048():
    return ntl.arange(0, 2048)


def _c1024():
    return 1024


def _c2048():
    return 2048


def _make_ptr_broadcast_add(block: int):
    arange_fn = _arange_1024 if block == 1024 else _arange_2048
    block_fn = _c1024 if block == 1024 else _c2048

    def layout(lhs, rhs, num_cols, out):
        return (
            lhs.tile((1, block)),
            rhs.tile((1, block)),
            num_cols,
            out.tile((1, block)),
        )

    def app(lhs, rhs, num_cols, out):
        pid = ntl.program_id(0)
        b = block_fn()
        tiles_per_row = (num_cols + b - 1) // b
        row = pid // tiles_per_row
        col = (pid % tiles_per_row) * b + arange_fn()
        safe_col = ntl.minimum(col, num_cols - 1)
        lhs_val = ntl.load(lhs.source.data_ptr() + row * num_cols + safe_col)
        rhs_val = ntl.load(rhs.source.data_ptr() + safe_col)
        out = (lhs_val + rhs_val).to(out.dtype)[None, :]

    return layout, app


def _make_tile2d_broadcast_add(block: int):
    def layout(lhs, rhs, out):
        return lhs.tile((1, block)), rhs.tile((1, block)), out.tile((1, block))

    def app(lhs, rhs, out):
        out = (lhs + rhs).to(out.dtype)

    return layout, app


def _make_flat2d_broadcast_add(block: int):
    def layout(x, y, out):
        return (
            x.flatten().tile((block,)),
            y.flatten().tile((block,)),
            out.flatten().tile((block,)),
        )

    def app(x, y, out):
        out = (x + y).to(out.dtype)

    return layout, app


def _make_residual_add(block: int):
    def layout(lhs, rhs, out):
        return lhs.tile((block,)), rhs.tile((block,)), out.tile((block,))

    def app(lhs, rhs, out):
        out = (lhs + rhs).to(out.dtype)

    return layout, app


def kernel_specs(
    prefix: str,
    dtypes,
    *,
    broadcast_mode: str = "tile_2d",
    broadcast_block: int = 2048,
    broadcast_warps: int = 4,
    broadcast_stages: int = 1,
    broadcast_name_stem: str = "add_broadcast",
    include_residual: bool = True,
    residual_block: int = 2048,
    residual_warps: int = 8,
    residual_stages: int = 1,
    en_wmma: bool | None = None,
) -> list[KernelSpec]:
    """Return BF16/FP16 broadcast and optional residual Add KernelSpecs."""
    if broadcast_mode == "ptr_2d":
        bc_layout, bc_app = _make_ptr_broadcast_add(broadcast_block)
    elif broadcast_mode == "tile_2d":
        bc_layout, bc_app = _make_tile2d_broadcast_add(broadcast_block)
    elif broadcast_mode == "flat_2d":
        bc_layout, bc_app = _make_flat2d_broadcast_add(broadcast_block)
    else:
        raise ValueError(f"Unsupported broadcast_mode: {broadcast_mode}")

    res_layout, res_app = _make_residual_add(residual_block)
    extra = {"en_wmma": en_wmma} if en_wmma is not None else None
    specs = []

    for nt_dtype, suffix in dtypes:
        vec1 = tuple(nt.Tensor(1, dtype=nt_dtype, other=0) for _ in range(3))
        mat2 = tuple(nt.Tensor(2, dtype=nt_dtype, other=0) for _ in range(3))

        if broadcast_mode == "ptr_2d":
            bc_tensors = (
                mat2[0],
                mat2[1],
                nt.Tensor(0, dtype=nt.int64),
                mat2[2],
            )
            bc_const = {(0, 0): 0, (0, 1): 0, (1, 0): 0, (1, 1): 0, (3, 1): 1}
            bc_aligned = (0, 1, 3)
            bc_div = {(3, "sizes", 1): 16, (3, "strides", 0): 16}
        else:
            bc_tensors = mat2
            bc_const = {(0, 1): 1, (1, 0): 0, (1, 1): 1, (2, 1): 1}
            bc_aligned = (0, 1, 2)
            bc_div = {
                (0, "sizes", 1): 16,
                (0, "strides", 0): 16,
                (1, "sizes", 1): 16,
                (2, "sizes", 1): 16,
                (2, "strides", 0): 16,
            }

        specs.append(
            KernelSpec(
                name=f"{prefix}_{broadcast_name_stem}_{suffix}",
                layout=bc_layout,
                application=bc_app,
                tensors=bc_tensors,
                block=broadcast_block,
                num_warps=broadcast_warps,
                num_stages=broadcast_stages,
                const_strides=bc_const,
                aligned_inputs=bc_aligned,
                divisible_by=bc_div,
                extra_export_kwargs=extra,
            )
        )

        if include_residual:
            specs.append(
                KernelSpec(
                    name=f"{prefix}_add_residual_{suffix}",
                    layout=res_layout,
                    application=res_app,
                    tensors=vec1,
                    block=residual_block,
                    num_warps=residual_warps,
                    num_stages=residual_stages,
                    const_strides={(0, 0): 1, (1, 0): 1, (2, 0): 1},
                    aligned_inputs=(0, 1, 2),
                    divisible_by={
                        (0, "sizes", 0): 16,
                        (1, "sizes", 0): 16,
                        (2, "sizes", 0): 16,
                    },
                    extra_export_kwargs=extra,
                )
            )

    return specs
