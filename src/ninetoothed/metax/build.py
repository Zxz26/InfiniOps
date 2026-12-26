"""Generate the single-TU NineToothed MetaX MACA kernel library."""

from pathlib import Path
import sys

from ninetoothed.backends.materializers import metax_aot

_SCRATCH_BACKEND_CPP = """
struct ScratchBackend {
  using ContextKey = int;

  static ContextKey current_context() {
    int device = 0;
    check(mcGetDevice(&device), "mcGetDevice");
    return device;
  }

  static void sync_stream(void* stream) {
    check(mcStreamSynchronize(static_cast<mcStream_t>(stream)),
          "mcStreamSynchronize");
  }

  static void* allocate(std::size_t bytes) {
    void* ptr = nullptr;
    check(mcMalloc(&ptr, bytes), "mcMalloc");
    return ptr;
  }

  static void deallocate(void* ptr) {
    check(mcFree(ptr), "mcFree");
  }

  static void deallocate_nothrow(ContextKey dev, void* ptr) noexcept {
    int prev = 0;
    const bool restored = (mcGetDevice(&prev) == mcSuccess);
    if (mcSetDevice(dev) == mcSuccess) {
      (void)mcFree(ptr);
    }
    if (restored) {
      (void)mcSetDevice(prev);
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
        },
    ),
    (
        "flash_attn_with_kvcache",
        {
            "schedule": "strided",
            "kv_heads_list": (4,),
            "split_configs": ((4, 2, 64, 1), (8, 2, 64, 1), (16, 2, 32, 2)),
            "merge_warps": 2,
            "split_aligned": (0, 1, 2, 7, 8),
            "merge_aligned": (0, 1, 2),
        },
    ),
    (
        "gemm",
        {
            "block_n": 64,
            "split_configs": ((4, 4), (8, 4)),
            "num_stages": 2,
            "reduce_warps": 1,
            "reduce_stages": 1,
        },
    ),
    (
        "reshape_and_cache_flash",
        {
            "num_warps": 1,
            "num_stages": 1,
        },
    ),
    (
        "add",
        {
            "broadcast_mode": "tile_2d",
            "broadcast_block": 2048,
            "broadcast_warps": 4,
            "broadcast_stages": 1,
            "residual_block": 2048,
            "residual_warps": 4,
            "residual_stages": 1,
        },
    ),
    (
        "gelu",
        {
            "block": 2048,
            "num_warps": 4,
            "num_stages": 1,
            "include_tanh": True,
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
        "fused_add_rms_norm",
        {
            "num_warps": 4,
            "num_stages": 1,
        },
    ),
    (
        "layer_norm",
        {
            "name_stem": "layer_norm",
            "num_warps": 4,
            "num_stages": 1,
            "use_divisible": True,
        },
    ),
    (
        "rotary_embedding",
        {
            "name_stem": "rope_neox_128",
            "num_warps": 1,
            "num_stages": 1,
            "shared_shape_symbols": False,
            "zero_aux_strides": True,
            "use_aligned_inputs": True,
            "constexpr_head_stride": False,
            "divisible_strides": True,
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
        platform="metax",
        aot_module=metax_aot,
        exporter=metax_aot.export_metax,
        op_configs=OP_CONFIGS,
        build_script=Path(__file__),
        scratch_backend_cpp=_SCRATCH_BACKEND_CPP,
    )


if __name__ == "__main__":
    main(sys.argv)
