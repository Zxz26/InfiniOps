"""FusedAddRmsNorm and LayerNorm recipes for MetaX C500 (MACA).

Input layouts and formulas (2048 < width <= 4096, width % 16 == 0):
  - FusedAddRmsNorm: residual_sum = cast(f32(x) + f32(residual)) [exact in-place];
                     out = f32(residual_sum) * rsqrt(mean(residual_sum^2) + eps) * f32(w)
  - LayerNorm:       delta = f32(x) - mean(x); var = mean(delta^2);
                     out = delta * rsqrt(var + eps) * f32(w) + f32(b)
"""

import importlib.util
from pathlib import Path

import ninetoothed as nt
from ninetoothed.backends.materializers import metax_aot
from ninetoothed.compiler import lower
import ninetoothed.language as ntl

BLOCK = 4096

_RMS_TEMPLATE = """
import ninetoothed.language as ntl


def rms_layout(src, residual, weight, width, eps, out, summed):
    return (
        src.tile((1, {block})),
        residual.tile((1, {block})),
        weight.tile((1, {block})),
        width,
        eps,
        out.tile((1, {block})),
        summed.tile((1, {block})),
    )


def rms_app(src, residual, weight, width, eps, out, summed):
    residual_sum = (src.to(ntl.float32) + residual.to(ntl.float32)).to(ntl.{ntl_dtype})
    values = residual_sum.to(ntl.float32)
    inv = ntl.rsqrt(ntl.sum(values * values, axis=1) / width + eps)
    out = values * inv[:, None] * weight.to(ntl.float32)
    summed = residual_sum
"""


def layer_norm_layout(src, weight, bias, width, eps, out):
    return (
        src.tile((1, BLOCK)),
        weight.tile((1, BLOCK)),
        bias.tile((1, BLOCK)),
        width,
        eps,
        out.tile((1, BLOCK)),
    )


def layer_norm_app(src, weight, bias, width, eps, out):
    values = src.to(ntl.float32)
    mean = ntl.sum(values, axis=1) / width
    delta = values - mean[:, None]
    valid = ntl.arange(0, 4096) < width
    var = ntl.sum(ntl.where(valid, delta * delta, 0.0), axis=1) / width
    out = delta * ntl.rsqrt(var + eps)[:, None] * weight.to(ntl.float32) + bias.to(  # noqa: F841
        ntl.float32
    )


def _materialize_recipe(out_dir: Path, name: str, source: str):
    path = out_dir / f"_{name}_recipe.py"
    path.write_text(source, encoding="utf-8")
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    return module


def emit(out_dir, dtypes):
    """Export BF16/FP16 FusedAddRmsNorm and LayerNorm kernels (BLOCK=4096, w4)."""
    out_path = Path(out_dir)
    exported = []

    for nt_dtype, suffix in dtypes:
        ntl_dtype = "bfloat16" if suffix == "bf16" else "float16"
        mod = _materialize_recipe(
            out_path,
            f"fused_add_rms_norm_{suffix}",
            _RMS_TEMPLATE.format(block=BLOCK, ntl_dtype=ntl_dtype),
        )

        def mat2(dtype=nt_dtype):
            return nt.Tensor(2, dtype=dtype, other=0)

        rms_name = f"nt_metax_fused_add_rms_norm_{suffix}"
        rms_artifact = lower(
            mod.rms_layout,
            mod.rms_app,
            [
                mat2(),
                mat2(),
                mat2(),
                nt.Tensor(0, dtype=nt.int64),
                nt.Tensor(0, dtype=nt.float32),
                mat2(),
                mat2(),
            ],
            backend="triton",
            kernel_name=rms_name,
            max_num_configs=1,
        )
        metax_aot.export_metax(
            rms_artifact,
            out_path,
            block=BLOCK,
            num_warps=4,
            num_stages=1,
            const_strides={
                (0, 1): 1,
                (1, 1): 1,
                (2, 0): 0,
                (2, 1): 1,
                (5, 1): 1,
                (6, 1): 1,
            },
            aligned_inputs=(0, 1, 2, 5, 6),
            divisible_by={
                (0, "sizes", 1): 16,
                (0, "strides", 0): 16,
                (1, "sizes", 1): 16,
                (1, "strides", 0): 16,
                (2, "sizes", 1): 16,
                (5, "sizes", 1): 16,
                (5, "strides", 0): 16,
                (6, "sizes", 1): 16,
                (6, "strides", 0): 16,
            },
        )
        exported.append(rms_name)

        ln_name = f"nt_metax_layer_norm_{suffix}"
        ln_artifact = lower(
            layer_norm_layout,
            layer_norm_app,
            [
                mat2(),
                mat2(),
                mat2(),
                nt.Tensor(0, dtype=nt.int64),
                nt.Tensor(0, dtype=nt.float32),
                mat2(),
            ],
            backend="triton",
            kernel_name=ln_name,
            max_num_configs=1,
        )
        metax_aot.export_metax(
            ln_artifact,
            out_path,
            block=BLOCK,
            num_warps=4,
            num_stages=1,
            const_strides={
                (0, 1): 1,
                (1, 0): 0,
                (1, 1): 1,
                (2, 0): 0,
                (2, 1): 1,
                (5, 1): 1,
            },
            aligned_inputs=(0, 1, 2, 5),
            divisible_by={
                (0, "sizes", 1): 16,
                (0, "strides", 0): 16,
                (1, "sizes", 1): 16,
                (2, "sizes", 1): 16,
                (5, "sizes", 1): 16,
                (5, "strides", 0): 16,
            },
        )
        exported.append(ln_name)

    return exported
