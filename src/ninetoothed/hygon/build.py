"""Generate the single-TU NineToothed Hygon HIP kernel library."""

import importlib.util
import json
from pathlib import Path
import sys

from ninetoothed.backends.materializers import hygon_aot

_SCRATCH_BACKEND_CPP = """
struct ScratchBackend {
  using ContextKey = int;

  static ContextKey current_context() {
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

  static void deallocate(void* ptr) {
    check(hipFree(ptr), "hipFree");
  }

  static void deallocate_nothrow(ContextKey dev, void* ptr) noexcept {
    int prev = 0;
    const bool restored = (hipGetDevice(&prev) == hipSuccess);
    if (hipSetDevice(dev) == hipSuccess) {
      (void)hipFree(ptr);
    }
    if (restored) {
      (void)hipSetDevice(prev);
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
            "num_warps": 8,
            "num_stages": 2,
        },
    ),
    (
        "flash_attn_with_kvcache",
        {
            "schedule": "strided",
            "kv_heads_list": (4,),
            "split_configs": ((4, 2, 64, 1), (8, 2, 64, 1), (16, 2, 64, 1)),
            "merge_warps": 2,
            "split_aligned": (0, 1, 2, 7, 8),
            "merge_aligned": (0, 1, 2),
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
            "residual_warps": 8,
            "residual_stages": 1,
        },
    ),
    (
        "gelu",
        {
            "block": 2048,
            "num_warps": 4,
            "num_stages": 1,
        },
    ),
    (
        "silu_and_mul",
        {
            "mode": "tile_2d",
            "block": 4096,
            "num_warps": 8,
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
        "rotary_embedding",
        {
            "name_stem": "rope_neox_128",
            "num_warps": 1,
            "num_stages": 1,
            "shared_shape_symbols": False,
            "zero_aux_strides": True,
            "use_aligned_inputs": True,
            "constexpr_head_stride": True,
            "divisible_strides": False,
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
    prefix = "nt_hygon"

    specs, recipe_paths = triton_builder.collect_kernel_specs(
        OP_CONFIGS, prefix, triton_builder.DEFAULT_DTYPES
    )
    gemm_recipe_path = Path(__file__).resolve().parent / "ops" / "gemm" / "recipe.py"
    gemm_mod = _load_local_recipe(gemm_recipe_path, "_infiniops_nt_hygon_gemm")
    specs.extend(gemm_mod.kernel_specs(prefix, triton_builder.DEFAULT_DTYPES))
    watched = [Path(__file__).resolve(), gemm_recipe_path, *recipe_paths]

    stamp_path = out_dir / ".hygon_nt_stamp.json"
    fingerprint = triton_builder._source_fingerprint(hygon_aot, watched)
    if stamp_path.exists():
        cached = json.loads(stamp_path.read_text(encoding="utf-8"))
        names = cached.get("kernels", [])
        if (
            cached.get("fingerprint") == fingerprint
            and names
            and (out_dir / "_triton_aot.hpp").exists()
            and (out_dir / "hygon_aot.hpp").exists()
            and (out_dir / "hygon_kernels.hpp").exists()
            and (out_dir / "hygon_kernels.cpp").exists()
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
        hygon_aot.export_hygon(artifact, out_dir, **export_kwargs)
        kernel_names.append(spec.name)

    triton_builder._emit_wrappers(
        out_dir, "hygon", hygon_aot, kernel_names, _SCRATCH_BACKEND_CPP
    )
    stamp_path.write_text(
        json.dumps({"fingerprint": fingerprint, "kernels": kernel_names}, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main(sys.argv)
