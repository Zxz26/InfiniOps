"""Build the NineToothed Iluvatar CoreX Triton AOT kernel library."""

import importlib.util
from pathlib import Path
import sys

from ninetoothed.backends.materializers import iluvatar_aot

ILUVATAR_OPS = (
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

# BI-V150 (ivcore11) uses 64-lane warps across 16 CUs:
# - recurrent_gdr: single-warp (64-thread) eliminates cross-warp sync (+47% at B=16).
# - chunk_gdr_inv_wu: single-warp avoids intra-CTA multi-warp global a_buf races.
ILUVATAR_KERNEL_OVERRIDES = {
    **{f"recurrent_gdr_{dtype}": {"num_warps": 1} for dtype in ("bf16", "fp16")},
    **{f"chunk_gdr_inv_wu_{dtype}": {"num_warps": 1} for dtype in ("bf16", "fp16")},
}

_SCRATCH_BACKEND_CPP = """
struct ScratchBackend {
  static int current_device() {
    int device = 0;
    check(cudaGetDevice(&device), "cudaGetDevice");
    return device;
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
  static void deallocate(void* ptr) { check(cudaFree(ptr), "cudaFree"); }
  static void deallocate_nothrow(void* ptr) noexcept { (void)cudaFree(ptr); }
};
"""


def _load_local_recipe(path: Path, module_name: str):
    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def main(argv):
    if len(argv) != 2:
        raise SystemExit(f"Usage: `{argv[0]} <output-dir>`.")

    ninetoothed_root = Path(__file__).resolve().parent.parent
    if str(ninetoothed_root) not in sys.path:
        sys.path.insert(0, str(ninetoothed_root))

    import triton_builder

    gemm_recipe = Path(__file__).resolve().parent / "ops" / "gemm" / "recipe.py"

    def _append_local_gemm(specs, prefix, dtypes):
        mod = _load_local_recipe(gemm_recipe, "_infiniops_nt_iluvatar_gemm")
        return [*specs, *mod.kernel_specs(prefix, dtypes)]

    triton_builder.build_platform(
        Path(argv[1]),
        platform="iluvatar",
        aot_module=iluvatar_aot,
        exporter=iluvatar_aot.export_iluvatar,
        op_names=ILUVATAR_OPS,
        build_script=Path(__file__),
        scratch_backend_cpp=_SCRATCH_BACKEND_CPP,
        kernel_overrides=ILUVATAR_KERNEL_OVERRIDES,
        spec_transform=_append_local_gemm,
        extra_watched=(gemm_recipe,),
    )


if __name__ == "__main__":
    main(sys.argv)
