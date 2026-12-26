"""Build the NineToothed Hygon HIP Triton AOT kernel library."""

import sys
from pathlib import Path

from ninetoothed.backends.materializers import hygon_aot

HYGON_OPS = (
    "causal_conv1d",
    "chunk_gated_delta_rule",
    "recurrent_gated_delta_rule",
    "fused_gated_delta_net_gating",
    "upsample_bilinear2d",
    "fused_add_rms_norm",
    "rms_norm",
    "silu_and_mul",
    "silu",
    "mul",
    "flash_attn_with_kvcache",
    "gemm",
)

_SCRATCH_BACKEND_CPP = """
struct ScratchBackend {
  static int current_device() {
    int device = 0;
    check(hipGetDevice(&device), "hipGetDevice");
    return device;
  }
  static void sync_stream(void* stream) {
    check(hipStreamSynchronize(static_cast<hipStream_t>(stream)),
          "hipStreamSynchronize");
  }
  static void* allocate(std::size_t bytes) {
    void* ptr = nullptr;
    check(hipMalloc(&ptr, bytes), "hipMalloc");
    return ptr;
  }
  static void deallocate(void* ptr) { check(hipFree(ptr), "hipFree"); }
  static void deallocate_nothrow(void* ptr) noexcept { (void)hipFree(ptr); }
};
"""


def main(argv):
    if len(argv) != 2:
        raise SystemExit(f"Usage: `{argv[0]} <output-dir>`.")

    ninetoothed_root = Path(__file__).resolve().parent.parent
    if str(ninetoothed_root) not in sys.path:
        sys.path.insert(0, str(ninetoothed_root))

    import triton_builder

    triton_builder.build_platform(
        Path(argv[1]),
        platform="hygon",
        aot_module=hygon_aot,
        exporter=hygon_aot.export_hygon,
        op_names=HYGON_OPS,
        build_script=Path(__file__),
        scratch_backend_cpp=_SCRATCH_BACKEND_CPP,
    )


if __name__ == "__main__":
    main(sys.argv)
