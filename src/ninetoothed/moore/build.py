"""Build the NineToothed Moore Threads MUSA Triton AOT kernel library."""

from pathlib import Path
import sys

from ninetoothed.backends.materializers import moore_aot

MOORE_OPS = (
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
    "flash_attn_varlen_func",
    "flash_attn_with_kvcache",
)

# MTT S4000 (mp_22) uses 128-lane warps and 72 KiB shared memory per block:
# cap num_warps <= 4 (<= 512 threads/block) and enable WMMA on tl.dot kernels.
MOORE_KERNEL_OVERRIDES = {
    **{
        f"chunk_gdr_{stage}_{dtype}": {
            "num_warps": 4,
            "num_stages": 1,
            "extra_export_kwargs": {"en_wmma": True},
        }
        for stage in ("kgram", "inv_wu", "state", "out")
        for dtype in ("bf16", "fp16")
    },
    **{
        f"prefill_hd256_{dtype}": {
            "num_warps": 4,
            "num_stages": 1,
            "extra_export_kwargs": {"en_wmma": True},
        }
        for dtype in ("bf16", "fp16")
    },
    **{
        f"decode_split_hd256_s{splits}_{dtype}": {
            "num_warps": 2,
            "num_stages": 1,
            "extra_export_kwargs": {"en_wmma": True},
        }
        for splits in (4, 16)
        for dtype in ("bf16", "fp16")
    },
    **{
        f"{stem}_{dtype}": {"num_warps": 4}
        for stem in ("fused_add_rms_norm", "rms_norm_8192")
        for dtype in ("bf16", "fp16")
    },
}

_SCRATCH_BACKEND_CPP = """
struct ScratchBackend {
  static int current_device() {
    int device = 0;
    check(musaGetDevice(&device), "musaGetDevice");
    return device;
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
  static void deallocate(void* ptr) { check(musaFree(ptr), "musaFree"); }
  static void deallocate_nothrow(void* ptr) noexcept { (void)musaFree(ptr); }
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
        platform="moore",
        aot_module=moore_aot,
        exporter=moore_aot.export_moore,
        op_names=MOORE_OPS,
        build_script=Path(__file__),
        scratch_backend_cpp=_SCRATCH_BACKEND_CPP,
        extra_export_kwargs={"en_wmma": False},
        kernel_overrides=MOORE_KERNEL_OVERRIDES,
    )


if __name__ == "__main__":
    main(sys.argv)
