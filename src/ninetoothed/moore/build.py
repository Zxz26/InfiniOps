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
    "gemm",
)

# MTT S4000 (mp_22) uses 128-lane warps and 72 KiB shared memory per block:
# cap num_warps <= 4 (<= 512 threads/block), enable WMMA on BF16/FP16 tl.dot
# kernels, and size 256-elem elementwise blocks to 2 warps (256 threads).
MOORE_KERNEL_OVERRIDES = {
    **{
        f"chunk_gdr_{stage}_{dtype}": {
            "num_warps": 4,
            "num_stages": 1,
            "extra_export_kwargs": {"en_wmma": True},
        }
        for stage in ("kgram", "wu", "out")
        for dtype in ("bf16", "fp16")
    },
    # 16x16 FP32 inverse uses 256 threads (2 warps) to match tile size exactly.
    **{
        f"chunk_gdr_inv_{dtype}": {
            "num_warps": 2,
            "num_stages": 1,
            "extra_export_kwargs": {"en_wmma": False},
        }
        for dtype in ("bf16", "fp16")
    },
    **{
        f"chunk_gdr_state_{dtype}": {
            "num_warps": 4,
            "num_stages": 1,
            "extra_export_kwargs": {"en_wmma": False},
        }
        for dtype in ("bf16", "fp16")
    },
    **{f"gdn_gating_{dtype}": {"num_warps": 2} for dtype in ("bf16", "fp16")},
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
        for splits in (4, 8, 16)
        for dtype in ("bf16", "fp16")
    },
    **{
        f"vision_dense_hd128_{dtype}": {
            "num_warps": 4,
            "num_stages": 1,
            "extra_export_kwargs": {"en_wmma": True},
        }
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


def _make_exporter():
    if sys.version_info[:2] != (3, 11):
        return moore_aot.export_moore

    import triton

    if not triton.__version__.startswith("3.1."):
        return moore_aot.export_moore

    from triton.compiler import code_generator

    orig_code = code_generator.ast_to_ttir.__code__
    counter = [0]

    def _export_py311_safe(*args, **kwargs):
        # Reset Py3.11 adaptive STORE_ATTR warmup before kernel #52 crashes on
        # pybind11 `ir.module.context = context` in Triton 3.1 `ast_to_ttir`.
        counter[0] += 1
        code_generator.ast_to_ttir.__code__ = orig_code.replace(
            co_name=f"ast_to_ttir_{counter[0]}"
        )
        return moore_aot.export_moore(*args, **kwargs)

    return _export_py311_safe


def main(argv):
    if len(argv) != 2:
        raise SystemExit(f"Usage: `{argv[0]} <output-dir>`.")

    ninetoothed_root = Path(__file__).resolve().parent.parent
    if str(ninetoothed_root) not in sys.path:
        sys.path.insert(0, str(ninetoothed_root))

    import triton_builder
    from moore import chunk_gdr_split, moore_fast_ops

    def _transform(specs, prefix, dtypes):
        specs = chunk_gdr_split.replace_inv_wu_specs(specs, prefix, dtypes)
        return moore_fast_ops.replace_moore_fast_specs(specs, prefix, dtypes)

    triton_builder.build_platform(
        Path(argv[1]),
        platform="moore",
        aot_module=moore_aot,
        exporter=_make_exporter(),
        op_names=MOORE_OPS,
        build_script=Path(__file__),
        scratch_backend_cpp=_SCRATCH_BACKEND_CPP,
        extra_export_kwargs={"en_wmma": False},
        kernel_overrides=MOORE_KERNEL_OVERRIDES,
        spec_transform=_transform,
        extra_watched=(chunk_gdr_split.__file__, moore_fast_ops.__file__),
    )


if __name__ == "__main__":
    main(sys.argv)
