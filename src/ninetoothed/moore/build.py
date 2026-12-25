"""Build the NineToothed Moore Threads MUSA Triton AOT kernel library."""

import json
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
    **{
        f"gdn_gating_{dtype}": {"num_warps": 2}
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
    from moore import chunk_gdr_split

    out_dir = Path(argv[1]).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    platform = "moore"
    prefix = f"nt_{platform}"
    dtypes = triton_builder.DEFAULT_DTYPES
    specs, recipe_paths = triton_builder.collect_kernel_specs(
        MOORE_OPS, prefix, dtypes
    )
    specs = chunk_gdr_split.replace_inv_wu_specs(specs, prefix, dtypes)
    watched = [
        Path(__file__).resolve(),
        Path(chunk_gdr_split.__file__).resolve(),
        *recipe_paths,
    ]

    stamp_path = out_dir / f".{platform}_nt_stamp.json"
    fingerprint = triton_builder._source_fingerprint(moore_aot, watched)

    if stamp_path.exists():
        cached = json.loads(stamp_path.read_text(encoding="utf-8"))
        names = cached.get("kernels", [])
        if (
            cached.get("fingerprint") == fingerprint
            and names
            and (out_dir / "_triton_aot.hpp").exists()
            and (out_dir / f"{platform}_aot.hpp").exists()
            and (out_dir / f"{platform}_kernels.hpp").exists()
            and (out_dir / f"{platform}_kernels.cpp").exists()
            and all((out_dir / f"{name}.inc").exists() for name in names)
        ):
            return

    kernel_names = []
    for spec in specs:
        stem = spec.name.removeprefix(f"{prefix}_")
        override = MOORE_KERNEL_OVERRIDES.get(spec.name) or MOORE_KERNEL_OVERRIDES.get(
            stem
        ) or {}
        export_kwargs = {"en_wmma": False}
        if "extra_export_kwargs" in override:
            export_kwargs.update(override["extra_export_kwargs"])

        artifact = triton_builder.lower(
            spec.layout,
            spec.application,
            list(spec.tensors),
            backend="triton",
            kernel_name=spec.name,
            max_num_configs=1,
        )
        moore_aot.export_moore(
            artifact,
            out_dir,
            block=override.get("block", spec.block),
            num_warps=override.get("num_warps", spec.num_warps),
            num_stages=override.get("num_stages", spec.num_stages),
            const_strides=override.get("const_strides", spec.const_strides),
            aligned_inputs=override.get("aligned_inputs", spec.aligned_inputs),
            divisible_by=override.get("divisible_by", spec.divisible_by),
            constexpr_params=override.get("constexpr_params", spec.constexpr_params),
            **export_kwargs,
        )
        kernel_names.append(spec.name)

    triton_builder._emit_wrappers(
        out_dir, platform, moore_aot, kernel_names, _SCRATCH_BACKEND_CPP
    )
    stamp_path.write_text(
        json.dumps({"fingerprint": fingerprint, "kernels": kernel_names}, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main(sys.argv)
