"""Generate the single-TU NineToothed Iluvatar Corex kernel library."""

from pathlib import Path
import sys

from ninetoothed.backends.materializers import iluvatar_aot

_SCRATCH_BACKEND_CPP = """
struct ScratchBackend {
  using ContextKey = CUcontext;

  static ContextKey current_context() {
    CUcontext ctx = nullptr;
    check(cuCtxGetCurrent(&ctx), "cuCtxGetCurrent");
    if (!ctx) {
      check(cudaFree(0), "init primary context");
      check(cuCtxGetCurrent(&ctx), "cuCtxGetCurrent");
    }
    return ctx;
  }

  static void sync_stream(void* stream) {
    check(cudaStreamSynchronize(static_cast<cudaStream_t>(stream)),
          "cudaStreamSynchronize");
  }

  static void* allocate(std::size_t bytes) {
    void* ptr = nullptr;
    check(cudaMalloc(&ptr, bytes), "cudaMalloc");
    return ptr;
  }

  static void deallocate(void* ptr) {
    check(cudaFree(ptr), "cudaFree");
  }

  static void deallocate_nothrow(ContextKey ctx, void* ptr) noexcept {
    if (cuCtxPushCurrent(ctx) == CUDA_SUCCESS) {
      (void)cudaFree(ptr);
      CUcontext popped = nullptr;
      (void)cuCtxPopCurrent(&popped);
    }
  }
};
"""

OP_CONFIGS = (
    (
        "convolution",
        {
            "block_m": 64,
            "block_n": 64,
            "block_k": 16,
            "num_warps": 4,
            "num_stages": 2,
            "bias_name_stem": "conv",
            "include_aligned_bias": True,
        },
    ),
    (
        "flash_attn_varlen_func",
        {
            "kv_heads_list": (2, 4),
            "q_tile": 64,
            "kv_tile": 64,
            "num_warps": 8,
            "num_stages": 1,
            "zero_input_strides": False,
            "name_template": "{prefix}_prefill_kv{kv_heads}_{suffix}",
        },
    ),
    (
        "flash_attn_with_kvcache",
        {
            "schedule": "contiguous",
            "kv_heads_list": (2, 4),
            "split_configs": ((4, 2), (16, 4)),
            "merge_warps": 2,
            "include_kv_in_name": True,
            "vision_variant": "declarative",
            "vision_warps": 8,
            "vision_stages": 1,
        },
    ),
    (
        "gelu",
        {
            "block": 1024,
            "num_warps": 4,
            "num_stages": 2,
            "none_name_stem": "gelu",
            "use_divisible": False,
        },
    ),
    (
        "add",
        {
            "broadcast_mode": "flat_2d",
            "broadcast_block": 2048,
            "broadcast_warps": 4,
            "broadcast_stages": 2,
            "broadcast_name_stem": "bias_aligned",
            "include_residual": False,
        },
    ),
    (
        "layer_norm",
        {
            "name_stem": "layer",
            "num_warps": 8,
            "num_stages": 1,
            "use_divisible": False,
        },
    ),
    (
        "rotary_embedding",
        {
            "name_stem": "rope",
            "num_warps": 1,
            "num_stages": 1,
            "shared_shape_symbols": True,
            "zero_aux_strides": False,
            "use_aligned_inputs": False,
            "constexpr_head_stride": True,
            "divisible_strides": False,
        },
    ),
    (
        "fused_add_rms_norm",
        {
            "num_warps": 4,
            "num_stages": 1,
        },
    ),
    (
        "silu_and_mul",
        {
            "mode": "tile_2d",
            "block": 2048,
            "num_warps": 4,
            "num_stages": 1,
        },
    ),
    (
        "reshape_and_cache_flash",
        {
            "num_warps": 1,
            "num_stages": 1,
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
        platform="iluvatar",
        aot_module=iluvatar_aot,
        exporter=iluvatar_aot.export_iluvatar,
        op_configs=OP_CONFIGS,
        build_script=Path(__file__),
        scratch_backend_cpp=_SCRATCH_BACKEND_CPP,
    )


if __name__ == "__main__":
    main(sys.argv)
