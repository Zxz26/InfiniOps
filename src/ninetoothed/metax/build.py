"""Build the NineToothed MetaX MACA Triton AOT kernel library."""

from pathlib import Path
import sys

from ninetoothed.backends.materializers import metax_aot

METAX_OPS = (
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
  static void deallocate(void* ptr) { check(mcFree(ptr), "mcFree"); }
  static void deallocate_nothrow(void* ptr) noexcept { (void)mcFree(ptr); }
};
"""


def main(argv):
    if len(argv) != 2:
        raise SystemExit(f"Usage: `{argv[0]} <output-dir>`.")

    ninetoothed_root = Path(__file__).resolve().parent.parent
    if str(ninetoothed_root) not in sys.path:
        sys.path.insert(0, str(ninetoothed_root))

    import triton_builder
    from metax import flash_attn_d128

    triton_builder.build_platform(
        Path(argv[1]),
        platform="metax",
        aot_module=metax_aot,
        exporter=metax_aot.export_metax,
        op_names=METAX_OPS,
        build_script=Path(__file__),
        scratch_backend_cpp=_SCRATCH_BACKEND_CPP,
        spec_transform=flash_attn_d128.replace_decode_split_specs,
        extra_watched=(flash_attn_d128.__file__,),
    )


if __name__ == "__main__":
    main(sys.argv)
