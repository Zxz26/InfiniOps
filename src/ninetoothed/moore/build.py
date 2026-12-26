"""Generate the single-TU NineToothed Moore Threads MUSA kernel library."""

from pathlib import Path
import sys

from ninetoothed.backends.materializers import moore_aot

_SCRATCH_BACKEND_CPP = """
struct ScratchBackend {
  using ContextKey = MUcontext;

  static ContextKey current_context() {
    MUcontext ctx = nullptr;
    check(muCtxGetCurrent(&ctx), "muCtxGetCurrent");
    if (!ctx) {
      check(musaFree(0), "init primary context");
      check(muCtxGetCurrent(&ctx), "muCtxGetCurrent");
    }
    return ctx;
  }

  static void sync_stream(void* stream) {
    check(musaStreamSynchronize(static_cast<musaStream_t>(stream)),
          "musaStreamSynchronize");
  }

  static void* allocate(std::size_t bytes) {
    void* ptr = nullptr;
    check(musaMalloc(&ptr, bytes), "musaMalloc");
    return ptr;
  }

  static void deallocate(void* ptr) {
    check(musaFree(ptr), "musaFree");
  }

  static void deallocate_nothrow(ContextKey ctx, void* ptr) noexcept {
    if (muCtxPushCurrent(ctx) == MUSA_SUCCESS) {
      (void)musaFree(ptr);
      MUcontext popped = nullptr;
      (void)muCtxPopCurrent(&popped);
    }
  }
};
"""

OP_CONFIGS = (
    (
        "convolution",
        {
            "block_m": 128,
            "block_n": 64,
            "block_k": 32,
            "num_warps": 4,
            "num_stages": 2,
            "en_wmma": True,
        },
    ),
    (
        "add",
        {
            "broadcast_mode": "ptr_2d",
            "broadcast_block": 2048,
            "broadcast_warps": 1,
            "broadcast_stages": 1,
            "residual_block": 4096,
            "residual_warps": 4,
            "residual_stages": 1,
            "en_wmma": False,
        },
    ),
    (
        "gelu",
        {
            "block": 2048,
            "num_warps": 4,
            "num_stages": 1,
            "en_wmma": False,
        },
    ),
    (
        "silu_and_mul",
        {
            "mode": "ptr_2d",
            "block": 1024,
            "num_warps": 1,
            "num_stages": 1,
            "en_wmma": False,
        },
    ),
    (
        "rotary_embedding",
        {
            "name_stem": "rope_neox128",
            "num_warps": 1,
            "num_stages": 1,
            "shared_shape_symbols": True,
            "zero_aux_strides": True,
            "use_aligned_inputs": True,
            "constexpr_head_stride": True,
            "divisible_strides": False,
            "en_wmma": False,
        },
    ),
    (
        "flash_attn_with_kvcache",
        {
            "schedule": "strided",
            "kv_heads_list": (4,),
            "split_configs": ((4, 1, 64, 1), (8, 2, 64, 1), (16, 1, 32, 1)),
            "merge_warps": 1,
            "split_extra_export_kwargs": {"en_wmma": True},
            "merge_extra_export_kwargs": {"en_wmma": False},
            "vision_variant": "wmma_128",
            "vision_warps": 4,
            "vision_stages": 1,
            "vision_extra_export_kwargs": {"en_wmma": True},
        },
    ),
    (
        "gemm",
        {
            "block_n": 64,
            "split_configs": ((4, 4), (8, 4)),
            "num_stages": 1,
            "reduce_warps": 1,
            "reduce_stages": 1,
            "stage1_extra_export_kwargs": {"en_wmma": True},
            "stage2_extra_export_kwargs": {"en_wmma": False},
        },
    ),
    (
        "reshape_and_cache_flash",
        {
            "num_warps": 1,
            "num_stages": 1,
            "en_wmma": False,
        },
    ),
    (
        "flash_attn_varlen_func",
        {
            "kv_heads_list": (4,),
            "q_tile": 128,
            "kv_tile": 32,
            "num_warps": 4,
            "num_stages": 2,
            "zero_input_strides": True,
            "name_template": "{prefix}_paged_prefill_{suffix}",
            "extra_export_kwargs": {"en_wmma": True},
        },
    ),
)


def main(argv: list[str]) -> None:
    if len(argv) != 2:
        raise SystemExit(f"Usage: `{argv[0]} <output-dir>`.")

    nt_root = Path(__file__).resolve().parent.parent
    if str(nt_root) not in sys.path:
        sys.path.insert(0, str(nt_root))
    from triton_builder import build_platform

    build_platform(
        Path(argv[1]),
        platform="moore",
        aot_module=moore_aot,
        exporter=moore_aot.export_moore,
        op_configs=OP_CONFIGS,
        build_script=Path(__file__),
        scratch_backend_cpp=_SCRATCH_BACKEND_CPP,
    )


if __name__ == "__main__":
    main(sys.argv)
