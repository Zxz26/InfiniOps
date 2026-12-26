"""Generate the single-TU NineToothed Moore Threads MUSA kernel library."""

import json
from pathlib import Path
import sys

from ninetoothed.backends.materializers import moore_aot
from ninetoothed.compiler import lower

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
            "split_configs": ((4, 2, 32, 1), (8, 2, 32, 1), (16, 2, 32, 1)),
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
        # Reset Py3.11 adaptive STORE_ATTR warmup before `ir.module.context`
        # specialization crashes in Triton 3.1 `ast_to_ttir`.
        counter[0] += 1
        code_generator.ast_to_ttir.__code__ = orig_code.replace(
            co_name=f"ast_to_ttir_{counter[0]}"
        )
        return moore_aot.export_moore(*args, **kwargs)

    return _export_py311_safe


def main(argv: list[str]) -> None:
    if len(argv) != 2:
        raise SystemExit(f"Usage: `{argv[0]} <output-dir>`.")

    nt_root = Path(__file__).resolve().parent.parent
    if str(nt_root) not in sys.path:
        sys.path.insert(0, str(nt_root))
    import triton_builder
    from moore import gemv_1stage

    out_dir = Path(argv[1]).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    prefix = "nt_moore"
    dtypes = triton_builder.DEFAULT_DTYPES

    specs, recipe_paths = triton_builder.collect_kernel_specs(
        OP_CONFIGS, prefix, dtypes
    )
    specs.extend(gemv_1stage.kernel_specs(prefix, dtypes))
    watched = [
        Path(__file__).resolve(),
        Path(gemv_1stage.__file__).resolve(),
        *recipe_paths,
    ]

    stamp_path = out_dir / ".moore_nt_stamp.json"
    fingerprint = triton_builder._source_fingerprint(moore_aot, watched)
    if stamp_path.exists():
        cached = json.loads(stamp_path.read_text(encoding="utf-8"))
        names = cached.get("kernels", [])
        if (
            cached.get("fingerprint") == fingerprint
            and names
            and (out_dir / "_triton_aot.hpp").exists()
            and (out_dir / "moore_aot.hpp").exists()
            and (out_dir / "moore_kernels.hpp").exists()
            and (out_dir / "moore_kernels.cpp").exists()
            and all((out_dir / f"{name}.inc").exists() for name in names)
        ):
            return

    exporter = _make_exporter()
    kernel_names = []
    for spec in specs:
        artifact = lower(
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
        exporter(artifact, out_dir, **export_kwargs)
        kernel_names.append(spec.name)

    triton_builder._emit_wrappers(
        out_dir, "moore", moore_aot, kernel_names, _SCRATCH_BACKEND_CPP
    )
    stamp_path.write_text(
        json.dumps({"fingerprint": fingerprint, "kernels": kernel_names}, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main(sys.argv)
