"""Generate the single-TU NineToothed NVIDIA CUDA kernel library."""

from pathlib import Path
import sys

from ninetoothed.backends.materializers import nvidia_aot

OP_CONFIGS = (
    (
        "convolution",
        {
            "block_m": 128,
            "block_n": 64,
            "block_k": 32,
            "num_warps": 8,
            "num_stages": 3,
        },
    ),
    (
        "add",
        {
            "broadcast_mode": "ptr_2d",
            "broadcast_block": 1024,
            "broadcast_warps": 4,
            "broadcast_stages": 1,
            "residual_block": 1024,
            "residual_warps": 8,
            "residual_stages": 1,
        },
    ),
    (
        "gelu",
        {
            "block": 2048,
            "num_warps": 8,
            "num_stages": 1,
        },
    ),
    (
        "silu_and_mul",
        {
            "mode": "ptr_2d",
            "block": 2048,
            "num_warps": 8,
            "num_stages": 1,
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
        platform="nvidia",
        aot_module=nvidia_aot,
        exporter=nvidia_aot.export_nvidia,
        op_configs=OP_CONFIGS,
        build_script=Path(__file__),
    )


if __name__ == "__main__":
    main(sys.argv)
