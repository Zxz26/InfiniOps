"""Vectorized paged KV-cache write (ReshapeAndCacheFlash) Triton AOT recipe.

Input layout and formula:
  - key / value:       [num_tokens, num_heads, 128] (supports packed QKV views
                       with arbitrary 16-aligned token stride such as 4608)
  - slot_mapping:      [num_tokens] contiguous int64 read directly on device
  - k_cache / v_cache: contiguous [num_blocks, block_size, num_heads, 128]
  - For each (token, head) with 0 <= slot < total_slots:
      k_cache[slot * num_heads + head, :] = key[token, head, :]
      v_cache[slot * num_heads + head, :] = value[token, head, :]
"""

import ninetoothed as nt
import ninetoothed.language as ntl

from triton_builder import KernelSpec


def _make_tensor(shape, dtype):
    return nt.Tensor(shape=shape, dtype=dtype, other=0)


def _rcf_layout(
    key,
    val,
    slots,
    k_cache,
    v_cache,
    num_heads,
    k_stride,
    v_stride,
    total_slots,
):
    def tiled(tensor):
        tiled_t = tensor.tile((1, 128))
        tiled_t.dtype = tiled_t.dtype.squeeze(0)
        return tiled_t

    return (
        tiled(key),
        tiled(val),
        tiled(slots),
        tiled(k_cache),
        tiled(v_cache),
        num_heads,
        k_stride,
        v_stride,
        total_slots,
    )


def _rcf_app(
    key,
    val,
    slots,
    k_cache,
    v_cache,
    num_heads,
    k_stride,
    v_stride,
    total_slots,
):
    pid = ntl.program_id(0)
    token_idx = pid // num_heads
    head_idx = pid % num_heads
    slot = ntl.load(slots.source.data_ptr() + token_idx)
    if slot >= 0:
        if slot < total_slots:
            ds = ntl.arange(0, 128)
            k_vec = ntl.load(
                key.source.data_ptr() + token_idx * k_stride + head_idx * 128 + ds
            )
            v_vec = ntl.load(
                val.source.data_ptr() + token_idx * v_stride + head_idx * 128 + ds
            )
            dst_row = slot * num_heads + head_idx
            k_cache.source[dst_row, ds] = k_vec
            v_cache.source[dst_row, ds] = v_vec


def kernel_specs(
    prefix: str,
    dtypes,
    *,
    num_warps: int = 1,
    num_stages: int = 1,
    en_wmma: bool | None = None,
) -> list[KernelSpec]:
    """Return BF16/FP16 ReshapeAndCacheFlash KernelSpecs (head_dim=128)."""
    const_strides = {
        (0, 0): 0,
        (0, 1): 0,
        (1, 0): 0,
        (1, 1): 0,
        (2, 0): 0,
        (2, 1): 0,
        (3, 1): 1,
        (4, 1): 1,
    }
    constexpr_params = {
        (3, "strides", 0): 128,
        (4, "strides", 0): 128,
    }
    extra = {"en_wmma": en_wmma} if en_wmma is not None else None

    in_rows = nt.Tensor(1).shape[0]
    cache_rows = nt.Tensor(1).shape[0]
    specs = []

    for nt_dtype, suffix in dtypes:
        specs.append(
            KernelSpec(
                name=f"{prefix}_reshape_and_cache_flash_{suffix}",
                layout=_rcf_layout,
                application=_rcf_app,
                tensors=(
                    _make_tensor((in_rows, 128), nt_dtype),
                    _make_tensor((in_rows, 128), nt_dtype),
                    _make_tensor((in_rows, 128), nt.int64),
                    _make_tensor((cache_rows, 128), nt_dtype),
                    _make_tensor((cache_rows, 128), nt_dtype),
                    _make_tensor((), nt.int64),
                    _make_tensor((), nt.int64),
                    _make_tensor((), nt.int64),
                    _make_tensor((), nt.int64),
                ),
                block=128,
                num_warps=num_warps,
                num_stages=num_stages,
                const_strides=const_strides,
                aligned_inputs=(0, 1, 3, 4),
                constexpr_params=constexpr_params,
                extra_export_kwargs=extra,
            )
        )

    return specs
