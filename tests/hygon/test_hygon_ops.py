"""Regression and zero-inversion A/B suite for Hygon BW1000 NineToothed ops."""

import argparse
import json
import os
from pathlib import Path
import statistics

import torch
import torch.nn.functional as F

import hygon_ops_harness as harness

DTYPES = (("bf16", torch.bfloat16), ("fp16", torch.float16))
_SLEEP_SCRATCH = None


def is_slot9(rtti_name: str) -> bool:
    return "ELm9E" in rtti_name


def is_slot16(rtti_name: str) -> bool:
    return "ELm16E" in rtti_name


def rejected_by_slot9(inspect_fn) -> bool:
    """Return True if slot 9 declines (fallback to native or no provider matches)."""
    try:
        return not is_slot9(inspect_fn())
    except ValueError:
        return True


def _queue_delay():
    global _SLEEP_SCRATCH
    if _SLEEP_SCRATCH is None:
        _SLEEP_SCRATCH = torch.ones((256, 256), device="cuda", dtype=torch.bfloat16)
    _ = _SLEEP_SCRATCH @ _SLEEP_SCRATCH


def measure_us(fn, *, iters: int = 1, warmup: int = 3, repeats: int = 7, reset=None) -> float:
    for _ in range(warmup):
        if reset:
            reset()
        fn()
    torch.cuda.synchronize()
    samples = []
    for _ in range(repeats):
        if reset:
            reset()
        if iters >= 10:
            _queue_delay()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(iters):
            fn()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) * 1000.0 / iters)
    return statistics.median(samples)


def unaligned_view(shape, dtype, seed=0):
    """Allocate a contiguous tensor shifted by 2 bytes so ptr % 16 != 0."""
    torch.manual_seed(seed)
    numel = 1
    for dim_size in shape:
        numel *= dim_size
    backing = torch.randn(numel + 8, device="cuda", dtype=dtype) * 0.25
    view = backing[1 : 1 + numel].view(shape)
    assert view.data_ptr() % 16 != 0
    return backing, view


def run_dual_addr_ab(
    op,
    make_case,
    *,
    tol,
    native_slot=0,
    iters=1,
    warmup=3,
    repeats=7,
    mode="none",
    has_bias=False,
    kv_bound=0,
    eps=1e-6,
    has_key=True,
    causal=True,
    reset_fn=None,
    extra_check=None,
):
    """Verify slot-9 accuracy on two simultaneously live allocations and run A/B timing."""
    live = [make_case(addr_idx) for addr_idx in range(2)]
    max_err = 0.0
    for addr_idx, case in enumerate(live):
        args, out, ref = case[:3]
        ctx = case[3] if len(case) > 3 else None
        rtti = harness.bind(
            op,
            args,
            slot=-1,
            inspect=True,
            mode=mode,
            has_bias=has_bias,
            kv_bound=kv_bound,
            eps=eps,
            has_key=has_key,
            causal=causal,
        )()
        assert is_slot9(rtti), f"{op} addr={addr_idx} expected slot 9, got {rtti}"
        fn = harness.bind(
            op,
            args,
            slot=-1,
            mode=mode,
            has_bias=has_bias,
            kv_bound=kv_bound,
            eps=eps,
            has_key=has_key,
            causal=causal,
        )
        if reset_fn:
            reset_fn(ctx)
        else:
            out.fill_(float("nan"))
        fn()
        torch.cuda.synchronize()
        err = float((out.float() - ref.float()).abs().max().item())
        assert err <= tol, f"{op} addr={addr_idx} max_err={err} > tol={tol}"
        if extra_check:
            extra_check(ctx)
        max_err = max(max_err, err)

    args0, _, _ = live[0][:3]
    ctx0 = live[0][3] if len(live[0]) > 3 else None
    rst = (lambda: reset_fn(ctx0)) if reset_fn else None
    nt_fn = harness.bind(
        op,
        args0,
        slot=9,
        mode=mode,
        has_bias=has_bias,
        kv_bound=kv_bound,
        eps=eps,
        has_key=has_key,
        causal=causal,
    )
    nat_fn = harness.bind(
        op,
        args0,
        slot=native_slot,
        mode=mode,
        has_bias=has_bias,
        kv_bound=kv_bound,
        eps=eps,
        has_key=has_key,
        causal=causal,
    )
    for _ in range(warmup):
        if rst:
            rst()
        nat_fn()
        if rst:
            rst()
        nt_fn()
    torch.cuda.synchronize()
    nat_samples, nt_samples = [], []
    for _ in range(repeats):
        for target_fn, bucket in ((nat_fn, nat_samples), (nt_fn, nt_samples)):
            if rst:
                rst()
            if iters >= 10:
                _queue_delay()
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(iters):
                target_fn()
            end.record()
            end.synchronize()
            bucket.append(start.elapsed_time(end) * 1000.0 / iters)
    nat_us = statistics.median(nat_samples)
    nt_us = statistics.median(nt_samples)
    speedup = nat_us / nt_us
    assert speedup >= 1.0, (
        f"{op} inverted: native={nat_us:.2f}us vs nt={nt_us:.2f}us ({speedup:.2f}x)"
    )
    return {
        "max_err": round(max_err, 6),
        "native_us": round(nat_us, 2),
        "nt_us": round(nt_us, 2),
        "speedup": round(speedup, 3),
    }


def test_conv_ab():
    results = {}
    cases = [
        ("packed_10x3x14x14364_bias", (10, 3, 14, 14364), 1152, 14, True, 1),
        ("square_10x3x448x448_bias", (10, 3, 448, 448), 1152, 14, True, 1),
        ("single_1x3x448x448_plain", (1, 3, 448, 448), 1152, 14, False, 5),
        ("oc1_2x3x112x112_bias", (2, 3, 112, 112), 1, 14, True, 20),
        ("oc70_2x3x112x112_bias", (2, 3, 112, 112), 70, 14, True, 20),
        ("oc129_2x3x112x112_bias", (2, 3, 112, 112), 129, 14, True, 20),
    ]
    for label, x_shape, oc, k, has_bias, iters in cases:
        for dt_name, dtype in DTYPES:
            def make_case(seed, xs=x_shape, c_out=oc, ks=k, hb=has_bias, dt=dtype):
                torch.manual_seed(100 + seed)
                x = torch.randn(xs, device="cuda", dtype=dt) * 0.25
                w = torch.randn((c_out, xs[1], ks, ks), device="cuda", dtype=dt) * 0.1
                b = torch.randn((c_out,), device="cuda", dtype=dt) * 0.1 if hb else None
                ref = F.conv2d(
                    x.float(), w.float(), b.float() if hb else None, stride=ks
                ).to(dt)
                out = torch.empty_like(ref)
                args = [x, w, b, out] if hb else [x, w, out]
                return args, out, ref

            tol = 0.04 if dtype == torch.bfloat16 else 0.01
            results[f"{label}_{dt_name}"] = run_dual_addr_ab(
                "conv", make_case, tol=tol, iters=iters, has_bias=has_bias
            )
    return results


def test_elementwise_ab():
    results = {}
    # Residual Add
    for label, shape, iters in (
        ("add_res_10260x1152", (10260, 1152), 20),
        ("add_res_702x3584", (702, 3584), 50),
    ):
        for dt_name, dtype in DTYPES:
            def make_case(seed, shp=shape, dt=dtype):
                torch.manual_seed(200 + seed)
                x = torch.randn(shp, device="cuda", dtype=dt) * 0.25
                y = torch.randn(shp, device="cuda", dtype=dt) * 0.25
                out = torch.empty_like(x)
                return [x, y, out], out, x + y

            results[f"{label}_{dt_name}"] = run_dual_addr_ab(
                "add", make_case, tol=0.0, iters=iters
            )

    # Broadcast Add
    for label, shape, iters in (
        ("add_bc_10260x4304", (10260, 4304), 10),
        ("add_bc_1026x4304", (1026, 4304), 30),
        ("add_bc_1024x1152", (1024, 1152), 50),
    ):
        for dt_name, dtype in DTYPES:
            def make_case(seed, shp=shape, dt=dtype):
                torch.manual_seed(250 + seed)
                x = torch.randn(shp, device="cuda", dtype=dt) * 0.25
                b = torch.randn((shp[-1],), device="cuda", dtype=dt) * 0.25
                out = torch.empty_like(x)
                return [x, b, out], out, x + b

            results[f"{label}_{dt_name}"] = run_dual_addr_ab(
                "add", make_case, tol=0.0, iters=iters
            )

    # Gelu (none)
    for label, shape, iters in (
        ("gelu_10260x4304", (10260, 4304), 10),
        ("gelu_1026x4304", (1026, 4304), 30),
    ):
        for dt_name, dtype in DTYPES:
            def make_case(seed, shp=shape, dt=dtype):
                torch.manual_seed(300 + seed)
                x = torch.randn(shp, device="cuda", dtype=dt) * 0.5
                out = torch.empty_like(x)
                ref = F.gelu(x.float(), approximate="none").to(dt)
                return [x, out], out, ref

            tol = 0.016 if dtype == torch.bfloat16 else 0.004
            results[f"{label}_{dt_name}"] = run_dual_addr_ab(
                "gelu", make_case, tol=tol, iters=iters, mode="none"
            )
    # SiluAndMul (2D div16 Prefill, rows=32, 1024, 16384)
    for label, shape, iters in (
        ("silu_32x18944", (32, 37888), 30),
        ("silu_1024x18944", (1024, 37888), 20),
        ("silu_16384x18944", (16384, 37888), 5),
    ):
        for dt_name, dtype in DTYPES:
            def make_case(seed, shp=shape, dt=dtype):
                torch.manual_seed(350 + seed + shp[0])
                x = torch.randn(shp, device="cuda", dtype=dt) * 0.5
                half = shp[-1] // 2
                out = torch.empty((shp[0], half), device="cuda", dtype=dt)
                ref = (F.silu(x[:, :half].float()) * x[:, half:].float()).to(dt)
                return [x, out], out, ref

            tol = 0.016 if dtype == torch.bfloat16 else 0.004
            results[f"{label}_{dt_name}"] = run_dual_addr_ab(
                "silu_and_mul", make_case, tol=tol, iters=iters
            )
    return results



def test_rms_and_rope_ab():
    results = {}
    # FusedAddRmsNorm (Decode rows=1, 2, 4, 8)
    for rows in (1, 4, 8, 16, 1024):
        for dt_name, dtype in DTYPES:
            def make_case(seed, r=rows, dt=dtype):
                torch.manual_seed(400 + seed + r)
                src = torch.randn((1, r, 3584), device="cuda", dtype=dt) * 0.25
                skip = torch.randn((1, r, 3584), device="cuda", dtype=dt) * 0.25
                w = torch.randn((3584,), device="cuda", dtype=dt) * 0.25 + 1.0
                work_x = src.clone()
                work_res = skip.clone()
                summed = (src.float() + skip.float()).to(dt)
                ref = F.rms_norm(summed.float(), (3584,), w.float(), 1e-6).to(dt)
                return (
                    [work_x, work_res, w],
                    work_x,
                    ref,
                    (work_x, work_res, src, skip, summed),
                )

            def reset_rms(ctx):
                work_x, work_res, src, skip, _ = ctx
                work_x.copy_(src)
                work_res.copy_(skip)

            def check_rms(ctx):
                _, work_res, _, _, summed = ctx
                res_err = float((work_res.float() - summed.float()).abs().max().item())
                assert res_err == 0.0, f"in-place residual error {res_err} != 0"

            tol = 0.016 if dtype == torch.bfloat16 else 0.004
            results[f"rms_m{rows}_{dt_name}"] = run_dual_addr_ab(
                "fused_add_rms_norm",
                make_case,
                tol=tol,
                iters=50,
                eps=1e-6,
                reset_fn=reset_rms,
                extra_check=check_rms,
            )

    # RotaryEmbedding (packed 28+4 adjacent Q+K + contiguous 32 Q-only, tokens=1,2,4)
    for tokens in (1, 2, 4):
        for packed_qk in (True, False):
            tag = "packed28p4" if packed_qk else "contig32"
            for dt_name, dtype in DTYPES:
                def make_case(seed, t=tokens, pqk=packed_qk, dt=dtype):
                    torch.manual_seed(500 + seed + t)
                    pos = torch.randperm(t + 17, device="cuda", dtype=torch.int64)[:t]
                    angles = torch.randn((t + 17, 64), device="cuda", dtype=torch.float32) * 0.5
                    cache = torch.cat((angles.cos(), angles.sin()), dim=-1).to(dt)
                    if pqk:
                        orig = torch.randn((t, 36, 128), device="cuda", dtype=dt) * 0.25
                        work = orig.clone()
                        q = work[:, :28, :]
                        k = work[:, 28:32, :]
                        first, second = orig[:, :32, :].chunk(2, -1)
                        cos, sin = cache[pos, None].float().chunk(2, -1)
                        ref = torch.cat(
                            (
                                first.float() * cos - second.float() * sin,
                                second.float() * cos + first.float() * sin,
                            ),
                            dim=-1,
                        ).to(dt)
                        return [pos, q, k, cache], work[:, :32, :], ref, (work, orig, True)
                    orig = torch.randn((t, 32, 128), device="cuda", dtype=dt) * 0.25
                    work = orig.clone()
                    first, second = orig.chunk(2, -1)
                    cos, sin = cache[pos, None].float().chunk(2, -1)
                    ref = torch.cat(
                        (
                            first.float() * cos - second.float() * sin,
                            second.float() * cos + first.float() * sin,
                        ),
                        dim=-1,
                    ).to(dt)
                    return [pos, work, cache], work, ref, (work, orig, False)

                def reset_rope(ctx):
                    work, orig, _ = ctx
                    work.copy_(orig)

                def check_rope(ctx):
                    work, orig, pqk = ctx
                    if pqk:
                        v_err = float((work[:, 32:, :] - orig[:, 32:, :]).abs().max().item())
                        assert v_err == 0.0, f"V-slice polluted: {v_err}"

                tol = 0.008 if dtype == torch.bfloat16 else 0.004
                results[f"rope_{tag}_m{tokens}_{dt_name}"] = run_dual_addr_ab(
                    "rope",
                    make_case,
                    tol=tol,
                    iters=50,
                    has_key=packed_qk,
                    reset_fn=reset_rope,
                    extra_check=check_rope,
                )
    return results


def test_paged_decode_ab():
    results = {}
    cases = [
        ("b1_s1", [1], 64, 50),
        ("b1_s64", [64], 64, 50),
        ("b1_s512", [512], 512, 50),
        ("b1_s1024", [1024], 1024, 50),
        ("b1_s4096", [4096], 4096, 20),
        ("b2_hetero_1_512", [1, 512], 512, 50),
        ("b4_hetero_1_64_512_1024", [1, 64, 512, 1024], 1024, 30),
        ("b16_s32", [32] * 16, 32, 30),
        ("b16_s512", [512] * 16, 512, 20),
        ("b16_s1024", [1024] * 16, 1024, 15),
    ]
    for label, seqlens_list, bound, iters in cases:
        batch = len(seqlens_list)
        max_len = max(seqlens_list)
        pitch = (max_len + 255) // 256
        num_blocks = max(64, batch * pitch + 8)
        for dt_name, dtype in DTYPES:
            def make_case(seed, sl=seqlens_list, b=batch, p=pitch, nb=num_blocks, dt=dtype):
                torch.manual_seed(600 + seed + sum(sl))
                q = torch.randn((b, 1, 28, 128), device="cuda", dtype=dt) * 0.25
                k_cache = torch.randn((nb, 256, 4, 128), device="cuda", dtype=dt) * 0.25
                v_cache = torch.randn((nb, 256, 4, 128), device="cuda", dtype=dt) * 0.25
                perm = torch.randperm(nb, device="cuda", dtype=torch.int32)[: b * p]
                block_table = perm.view(b, p).contiguous()
                seqlens = torch.tensor(sl, device="cuda", dtype=torch.int32)
                refs = []
                for req in range(b):
                    seq_l = sl[req]
                    k_ref = (
                        k_cache[block_table[req].long()]
                        .reshape(-1, 4, 128)[:seq_l]
                        .repeat_interleave(7, dim=1)
                        .transpose(0, 1)
                        .cpu()
                        .float()
                    )
                    v_ref = (
                        v_cache[block_table[req].long()]
                        .reshape(-1, 4, 128)[:seq_l]
                        .repeat_interleave(7, dim=1)
                        .transpose(0, 1)
                        .cpu()
                        .float()
                    )
                    q_ref = q[req].transpose(0, 1).cpu().float()
                    ref_i = (
                        F.scaled_dot_product_attention(q_ref, k_ref, v_ref)
                        .transpose(0, 1)
                        .unsqueeze(0)
                    )
                    refs.append(ref_i)
                ref = torch.cat(refs, dim=0).cuda().to(dt)
                out = torch.empty_like(q)
                return [q, k_cache, v_cache, seqlens, block_table, out], out, ref

            tol = 0.005 if dtype == torch.bfloat16 else 0.003
            results[f"paged_{label}_{dt_name}"] = run_dual_addr_ab(
                "paged_decode",
                make_case,
                tol=tol,
                native_slot=16,
                iters=iters,
                kv_bound=bound,
                causal=True,
            )
    return results


def test_guardrails_and_ablation():
    checks = {}

    # 1. CacheKey::AbsorbAlignment: warm up aligned slot 9 -> 2B-shifted falls back cleanly
    x_ok = torch.randn((702, 3584), device="cuda", dtype=torch.bfloat16) * 0.25
    y_ok = torch.randn((702, 3584), device="cuda", dtype=torch.bfloat16) * 0.25
    out_ok = torch.empty_like(x_ok)
    assert is_slot9(harness.bind("add", [x_ok, y_ok, out_ok], slot=-1, inspect=True)())
    harness.bind("add", [x_ok, y_ok, out_ok], slot=-1)()
    backing, x_shift = unaligned_view((702, 3584), torch.bfloat16, seed=99)
    out_shift = torch.empty_like(x_ok)
    rtti_shift = harness.bind("add", [x_shift, y_ok, out_shift], slot=-1, inspect=True)()
    assert not is_slot9(rtti_shift), f"2B shifted tensor must not hit slot 9: {rtti_shift}"
    harness.bind("add", [x_shift, y_ok, out_shift], slot=-1)()
    torch.cuda.synchronize()
    assert float((out_shift.float() - (x_shift + y_ok).float()).abs().max().item()) == 0.0
    del backing
    checks["absorb_alignment_add"] = True

    # 2. Non-contiguous rejection
    x_nc = torch.randn((3584, 702), device="cuda", dtype=torch.bfloat16).t()
    assert not x_nc.is_contiguous()
    assert rejected_by_slot9(harness.bind("add", [x_nc, y_ok, out_ok], slot=-1, inspect=True))
    checks["non_contiguous_rejected"] = True

    # 3. Gelu mode="tanh" fallback to slot 0
    gx = torch.randn((1026, 4304), device="cuda", dtype=torch.bfloat16) * 0.25
    gout = torch.empty_like(gx)
    assert not is_slot9(
        harness.bind("gelu", [gx, gout], slot=-1, inspect=True, mode="tanh")()
    )
    checks["gelu_tanh_fallback"] = True

    # 4. FusedAddRmsNorm width=1152 fallback & SiluAndMul rows=16 / RoPE tokens=64 fallbacks
    rx = torch.randn((1, 16, 1152), device="cuda", dtype=torch.bfloat16) * 0.25
    rres = torch.randn((1, 16, 1152), device="cuda", dtype=torch.bfloat16) * 0.25
    rw = torch.randn((1152,), device="cuda", dtype=torch.bfloat16) * 0.25
    assert not is_slot9(
        harness.bind("fused_add_rms_norm", [rx, rres, rw], slot=-1, inspect=True)()
    )
    sx_small = torch.randn((16, 37888), device="cuda", dtype=torch.bfloat16) * 0.25
    sout_small = torch.empty((16, 18944), device="cuda", dtype=torch.bfloat16)
    assert not is_slot9(
        harness.bind("silu_and_mul", [sx_small, sout_small], slot=-1, inspect=True)()
    )
    _, sx_shift = unaligned_view((32, 37888), torch.bfloat16, seed=101)
    sout_shift = torch.empty((32, 18944), device="cuda", dtype=torch.bfloat16)
    assert not is_slot9(
        harness.bind("silu_and_mul", [sx_shift, sout_shift], slot=-1, inspect=True)()
    )
    pos64 = torch.arange(16, device="cuda", dtype=torch.int64)
    q64 = torch.randn((16, 32, 128), device="cuda", dtype=torch.bfloat16) * 0.25
    cs64 = torch.randn((128, 128), device="cuda", dtype=torch.bfloat16) * 0.25
    assert not is_slot9(
        harness.bind("rope", [pos64, q64, cs64], slot=-1, inspect=True, has_key=False)()
    )
    checks["width_and_size_guardrails"] = True

    # 5. Dense SigLIP vision FA penetrates slot 9 and lands on slot 16
    qkv = torch.randn((2, 512, 48, 72), device="cuda", dtype=torch.bfloat16) * 0.25
    q_vis = qkv[:, :, :16, :]
    k_vis = qkv[:, :, 16:32, :]
    v_vis = qkv[:, :, 32:, :]
    out_vis = torch.empty((2, 512, 16, 72), device="cuda", dtype=torch.bfloat16)
    vis_rtti = harness.bind(
        "dense_vision_fa", [q_vis, k_vis, v_vis, out_vis], slot=-1, inspect=True
    )()
    assert not is_slot9(vis_rtti) and is_slot16(vis_rtti), (
        f"SigLIP dense FA must fall through slot 9 to slot 16, got {vis_rtti}"
    )
    checks["dense_vision_fa_slot16"] = True

    # 6. In-process INFINI_OPS_DISABLE_NINETOOTHED=1 dynamic toggle (ON -> OFF -> ON)
    os.environ.pop("INFINI_OPS_DISABLE_NINETOOTHED", None)
    assert is_slot9(harness.bind("add", [x_ok, y_ok, out_ok], slot=-1, inspect=True)())
    os.environ["INFINI_OPS_DISABLE_NINETOOTHED"] = "1"
    off_rtti = harness.bind("add", [x_ok, y_ok, out_ok], slot=-1, inspect=True)()
    assert not is_slot9(off_rtti), f"Expected slot 0 when disabled, got {off_rtti}"
    os.environ.pop("INFINI_OPS_DISABLE_NINETOOTHED", None)
    assert is_slot9(harness.bind("add", [x_ok, y_ok, out_ok], slot=-1, inspect=True)())
    checks["dynamic_ablation_toggle"] = True

    return checks


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args()

    summary = {
        "conv": test_conv_ab(),
        "elementwise": test_elementwise_ab(),
        "rms_and_rope": test_rms_and_rope_ab(),
        "paged_decode": test_paged_decode_ab(),
        "guardrails": test_guardrails_and_ablation(),
    }
    total_ab = sum(
        len(summary[k]) for k in ("conv", "elementwise", "rms_and_rope", "paged_decode")
    )
    print(
        f"[hygon-ops] ALL PASS: {total_ab}/{total_ab} BF16+FP16 A/B cases "
        f"(0 inversions) + {len(summary['guardrails'])}/{len(summary['guardrails'])} guardrails"
    )
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
