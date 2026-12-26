"""Generate the single-TU NineToothed Iluvatar Corex kernel library."""

import importlib.util
import json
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
        "reshape_and_cache_flash",
        {
            "num_warps": 1,
            "num_stages": 1,
        },
    ),
)


def _load_local_recipe(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def main(argv: list[str]) -> None:
    if len(argv) != 2:
        raise SystemExit(f"Usage: `{argv[0]} <output-dir>`.")

    nt_root = Path(__file__).resolve().parent.parent
    if str(nt_root) not in sys.path:
        sys.path.insert(0, str(nt_root))
    import triton_builder

    out_dir = Path(argv[1]).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    prefix = "nt_iluvatar"

    specs, recipe_paths = triton_builder.collect_kernel_specs(
        OP_CONFIGS, prefix, triton_builder.DEFAULT_DTYPES
    )
    gemm_recipe_path = Path(__file__).resolve().parent / "ops" / "gemm" / "recipe.py"
    gemm_mod = _load_local_recipe(gemm_recipe_path, "_infiniops_nt_iluvatar_gemm")
    specs.extend(gemm_mod.kernel_specs(prefix, triton_builder.DEFAULT_DTYPES))
    watched = [Path(__file__).resolve(), gemm_recipe_path, *recipe_paths]

    stamp_path = out_dir / ".iluvatar_nt_stamp.json"
    fingerprint = triton_builder._source_fingerprint(iluvatar_aot, watched)
    if stamp_path.exists():
        cached = json.loads(stamp_path.read_text(encoding="utf-8"))
        names = cached.get("kernels", [])
        if (
            cached.get("fingerprint") == fingerprint
            and names
            and (out_dir / "_triton_aot.hpp").exists()
            and (out_dir / "iluvatar_aot.hpp").exists()
            and (out_dir / "iluvatar_kernels.hpp").exists()
            and (out_dir / "iluvatar_kernels.cpp").exists()
            and all((out_dir / f"{name}.inc").exists() for name in names)
        ):
            return

    kernel_names = []
    for spec in specs:
        artifact = triton_builder.lower(
            spec.layout,
            spec.application,
            list(spec.tensors),
            backend="triton",
            kernel_name=spec.name,
            max_num_configs=1,
        )
        export_kwargs = {
            "block": spec.block,
            "num_warps": spec.num_warps,
            "num_stages": spec.num_stages,
            "const_strides": spec.const_strides,
            "aligned_inputs": spec.aligned_inputs,
            "divisible_by": spec.divisible_by,
            "constexpr_params": spec.constexpr_params,
        }
        if spec.extra_export_kwargs:
            export_kwargs.update(spec.extra_export_kwargs)
        iluvatar_aot.export_iluvatar(artifact, out_dir, **export_kwargs)
        kernel_names.append(spec.name)

    triton_builder._emit_wrappers(
        out_dir, "iluvatar", iluvatar_aot, kernel_names, _SCRATCH_BACKEND_CPP
    )
    stamp_path.write_text(
        json.dumps({"fingerprint": fingerprint, "kernels": kernel_names}, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main(sys.argv)
