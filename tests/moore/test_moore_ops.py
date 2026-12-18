"""Regression and zero-inversion A/B suite for Moore Threads NineToothed ops."""

import argparse
import itertools
import json
import os
from pathlib import Path
import statistics

import torch
import torch.nn.functional as F

import moore_ops_harness as harness

DTYPES = (("bf16", torch.bfloat16), ("fp16", torch.float16))


def is_slot9(rtti_name: str) -> bool:
    return "ELm9E" in rtti_name


def rejected_by_slot9(inspect_fn) -> bool:
    """Return True if slot 9 declines (fallback to native or no provider matches)."""
    try:
        return not is_slot9(inspect_fn())
    except ValueError:
        return True


def measure_us(fn, *, iters: int = 1, warmup: int = 3, repeats: int = 7, reset=None) -> float:
    for _ in range(warmup):
        if reset is not None:
            reset()
        fn()
    torch.musa.synchronize()
    samples = []
    for _ in range(repeats):
        if reset is not None:
            reset()
            torch.musa.synchronize()
        start = torch.musa.Event(enable_timing=True)
        end = torch.musa.Event(enable_timing=True)
        start.record()
        for _ in range(iters):
            fn()
        end.record()
        torch.musa.synchronize()
        samples.append(start.elapsed_time(end) * 1000.0 / iters)
    return statistics.median(samples)


def unaligned_view(shape, dtype, seed=0):
    """Allocate a contiguous tensor shifted by 2 bytes so ptr % 16 != 0."""
    torch.manual_seed(seed)
    numel = 1
    for dim_size in shape:
        numel *= dim_size
    backing = torch.randn(numel + 8, device="musa", dtype=dtype) * 0.25
    view = backing[1 : 1 + numel].view(shape)
    assert view.data_ptr() % 16 != 0
    return backing, view


def run_dual_addr_ab(op, make_case, *, tol, iters=1, warmup=3, repeats=7,
                     nat_slot=0, mode="none", has_bias=False, reset_fn=None,
                     post_check=None, nat_fn_factory=None):
    """Verify slot-9 accuracy on two simultaneously live allocations and run A/B timing."""
    live = [make_case(addr_idx) for addr_idx in range(2)]
    for addr_idx, (args, out, ref, extra) in enumerate(live):
        rtti = harness.bind(op, args, slot=-1, inspect=True, mode=mode, has_bias=has_bias)()
        assert is_slot9(rtti), (op, addr_idx, rtti)
        if reset_fn is not None:
            reset_fn(extra)
        harness.bind(op, args, slot=-1, mode=mode, has_bias=has_bias)()
        torch.musa.synchronize()
        err = (out.float() - ref.float()).abs().max().item()
        assert err <= tol, (op, addr_idx, err, tol)
        if post_check is not None:
            post_check(extra)

    args0, _, _, extra0 = live[0]
    rst = (lambda: reset_fn(extra0)) if reset_fn is not None else None
    nt_fn = harness.bind(op, args0, slot=-1, mode=mode, has_bias=has_bias)
    nat_fn = (
        nat_fn_factory(args0, extra0)
        if nat_fn_factory is not None
        else harness.bind(op, args0, slot=nat_slot, mode=mode, has_bias=has_bias)
    )
    nt_us = measure_us(nt_fn, iters=iters, warmup=warmup, repeats=repeats, reset=rst)
    nat_us = measure_us(nat_fn, iters=iters, warmup=min(warmup, 2), repeats=min(repeats, 5), reset=rst)
    speedup = nat_us / nt_us
    assert speedup > 1.0, (op, nat_us, nt_us)
    return nat_us, nt_us, speedup


def _paged_kv_fp32(cache, block_ids, seq_len):
    return (
        cache[block_ids.long()]
        .reshape(-1, 4, 128)[:seq_len]
        .repeat_interleave(7, 1)
        .transpose(0, 1)
        .cpu()
        .float()
    )


def test_conv(summary):
    print("=== [1/8] Convolution ===", flush=True)
    cases = [
        ("packed_10x14x14364_bias", (10, 3, 14, 14364, 1152, 14, 14, True)),
        ("square_10x448x448_bias", (10, 3, 448, 448, 1152, 14, 14, True)),
        ("n1_square_448_bias", (1, 3, 448, 448, 1152, 14, 14, True)),
        ("n2_square_448_plain", (2, 3, 448, 448, 1152, 14, 14, False)),
        ("n11_oc70_non64_bias", (11, 3, 112, 112, 70, 14, 14, True)),
    ]
    rows = []
    for dt_name, dtype in DTYPES:
        for label, (n, c, h, w, oc, kh, kw, has_bias) in cases:
            def make_case(idx):
                torch.manual_seed(10 + idx)
                x = torch.randn((n, c, h, w), device="musa", dtype=dtype) * 0.25
                filt = torch.randn((oc, c, kh, kw), device="musa", dtype=dtype) * 0.25
                bias = torch.randn((oc,), device="musa", dtype=dtype) * 0.25 if has_bias else None
                out = torch.full((n, oc, h // kh, w // kw), float("nan"), device="musa", dtype=dtype)
                args = [x, filt, bias, out] if has_bias else [x, filt, out]
                return args, out, F.conv2d(x, filt, bias, stride=(kh, kw)), None

            nat_us, nt_us, sp = run_dual_addr_ab(
                "conv", make_case, tol=0.0625, warmup=2, repeats=5, has_bias=has_bias
            )
            rows.append(dict(case=label, dtype=dt_name, nat_ms=nat_us / 1e3, nt_ms=nt_us / 1e3, speedup=sp))
            print(f"  conv {dt_name} {label:24s}: nat={nat_us/1e3:8.3f}ms nt={nt_us/1e3:6.3f}ms ({sp:6.2f}x)", flush=True)
    summary["conv"] = rows


def test_add(summary):
    print("=== [2/8] Add (Broadcast & Residual) ===", flush=True)
    cases = [
        ("bc_256x1152", 256, 1152, True, 30),
        ("bc_1024x1152", 1024, 1152, True, 20),
        ("bc_10260x4304", 10260, 4304, True, 5),
        ("res_512x1152", 512, 1152, False, 30),
        ("res_702x3584", 702, 3584, False, 20),
        ("res_10260x1152", 10260, 1152, False, 10),
    ]
    rows = []
    for dt_name, dtype in DTYPES:
        for label, m, n, is_bc, iters in cases:
            def make_case(idx):
                torch.manual_seed(20 + idx)
                x = torch.randn((m, n), device="musa", dtype=dtype) * 0.25
                y = torch.randn((n,) if is_bc else (m, n), device="musa", dtype=dtype) * 0.25
                out = torch.full_like(x, float("nan"))
                return [x, y, out], out, x + y, None

            nat_us, nt_us, sp = run_dual_addr_ab("add", make_case, tol=0.0, iters=iters)
            rows.append(dict(case=label, dtype=dt_name, nat_us=nat_us, nt_us=nt_us, speedup=sp))
            print(f"  add  {dt_name} {label:16s}: nat={nat_us:7.1f}us nt={nt_us:7.1f}us ({sp:5.2f}x)", flush=True)

        for m, n, is_bc in [(128, 1152, True), (128, 1152, False), (1, 3584, False)]:
            x = torch.randn((m, n), device="musa", dtype=dtype)
            y = torch.randn((n,) if is_bc else (m, n), device="musa", dtype=dtype)
            assert not is_slot9(harness.bind("add", [x, y, torch.empty_like(x)], slot=-1, inspect=True)())
    summary["add"] = rows


def test_silu(summary):
    print("=== [3/8] SiluAndMul ===", flush=True)
    rows = []
    for dt_name, dtype in DTYPES:
        for m, iters in [(32, 40), (64, 30), (702, 10), (4096, 5)]:
            def make_case(idx):
                torch.manual_seed(30 + idx)
                x = torch.randn((1, m, 37888), device="musa", dtype=dtype) * 0.25
                gate, up = x.float().chunk(2, -1)
                out = torch.full((1, m, 18944), float("nan"), device="musa", dtype=dtype)
                return [x, out], out, (F.silu(gate) * up).to(dtype), None

            nat_us, nt_us, sp = run_dual_addr_ab("silu", make_case, tol=0.008, iters=iters)
            rows.append(dict(m=m, dtype=dt_name, nat_us=nat_us, nt_us=nt_us, speedup=sp))
            print(f"  silu {dt_name} m={m:3d}: nat={nat_us:7.1f}us nt={nt_us:7.1f}us ({sp:5.2f}x)", flush=True)

        for m in (1, 4, 16):
            x = torch.randn((1, m, 37888), device="musa", dtype=dtype)
            out = torch.empty((1, m, 18944), device="musa", dtype=dtype)
            assert not is_slot9(harness.bind("silu", [x, out], slot=-1, inspect=True)())
    summary["silu_and_mul"] = rows


def test_gelu(summary):
    print("=== [4/8] Gelu ===", flush=True)
    rows = []
    for dt_name, dtype in DTYPES:
        for m, iters in [(128, 30), (1026, 20), (10260, 10)]:
            def make_case(idx):
                torch.manual_seed(40 + idx)
                x = torch.randn((m, 4304), device="musa", dtype=dtype) * 0.25
                out = torch.full_like(x, float("nan"))
                return [x, out], out, F.gelu(x.float(), approximate="none").to(dtype), None

            nat_us, nt_us, sp = run_dual_addr_ab("gelu", make_case, tol=0.008, iters=iters, mode="none")
            rows.append(dict(m=m, dtype=dt_name, nat_us=nat_us, nt_us=nt_us, speedup=sp))
            print(f"  gelu {dt_name} m={m:5d}: nat={nat_us:7.1f}us nt={nt_us:7.1f}us ({sp:5.2f}x)", flush=True)

        for shape, mode in [((1026, 4304), "tanh"), ((32, 4304), "none")]:
            x = torch.randn(shape, device="musa", dtype=dtype)
            assert not is_slot9(harness.bind("gelu", [x, torch.empty_like(x)], slot=-1, inspect=True, mode=mode)())
    summary["gelu"] = rows


def test_rope(summary):
    print("=== [5/8] RotaryEmbedding (3D Packed QKV) ===", flush=True)
    rows = []
    for dt_name, dtype in DTYPES:
        for batch in (1, 4, 16):
            for mode in ("packed_28p4", "packed_32"):
                def make_case(idx):
                    torch.manual_seed(50 + batch * 10 + idx)
                    pos = torch.randperm(batch + 11, device="musa", dtype=torch.int64)[:batch].contiguous()
                    cache = torch.randn((batch + 11, 128), device="musa", dtype=dtype) * 0.25
                    qkv0 = torch.randn((batch, 36, 128), device="musa", dtype=dtype) * 0.25
                    qkv = qkv0.clone()
                    cos_v, sin_v = cache[pos].float().unsqueeze(1).chunk(2, -1)
                    x1, x2 = qkv0[:, :32, :].float().chunk(2, -1)
                    ref_qk = torch.cat([x1 * cos_v - x2 * sin_v, x2 * cos_v + x1 * sin_v], -1).to(dtype)
                    args = (
                        [pos, qkv[:, :32, :], cache]
                        if mode == "packed_32"
                        else [pos, qkv[:, :28, :], qkv[:, 28:32, :], cache]
                    )
                    return args, qkv[:, :32, :], ref_qk, (qkv, qkv0, qkv0[:, 32:, :].clone())

                nat_us, nt_us, sp = run_dual_addr_ab(
                    "rope", make_case, tol=0.008, iters=50,
                    reset_fn=lambda ex: ex[0].copy_(ex[1]),
                    post_check=lambda ex: _assert_equal(ex[0][:, 32:, :], ex[2]),
                )
                rows.append(dict(dtype=dt_name, batch=batch, mode=mode, nat_us=nat_us, nt_us=nt_us, speedup=sp))
                print(f"  rope {dt_name} B={batch} {mode:11s}: nat={nat_us:5.1f}us nt={nt_us:5.1f}us ({sp:5.2f}x)", flush=True)

        cache = torch.randn((16, 128), device="musa", dtype=dtype)
        pos33 = torch.arange(33, device="musa", dtype=torch.int64)
        qkv33 = torch.randn((33, 36, 128), device="musa", dtype=dtype)
        assert not is_slot9(harness.bind("rope", [pos33, qkv33[:, :28, :], qkv33[:, 28:32, :], cache], slot=-1, inspect=True)())
        pos2 = torch.arange(2, device="musa", dtype=torch.int64)
        q_sep = torch.randn((2, 28, 128), device="musa", dtype=dtype)
        k_sep = torch.randn((2, 4, 128), device="musa", dtype=dtype)
        assert not is_slot9(harness.bind("rope", [pos2, q_sep, k_sep, cache], slot=-1, inspect=True)())
    summary["rope"] = rows


def _assert_equal(actual, expected):
    assert torch.equal(actual, expected), "V slice corrupted!"


def test_vision(summary):
    print("=== [6/8] SigLIP Vision Dense FA ===", flush=True)
    rows = []
    for dt_name, dtype in DTYPES:
        for batch, seq_len in [(1, 256), (2, 512), (10, 1026)]:
            def make_case(idx):
                torch.manual_seed(60 + batch * 10 + idx)
                packed = torch.randn((batch, seq_len, 3, 16, 72), device="musa", dtype=dtype) * 0.25
                q, k, v = packed.unbind(2)
                out = torch.full_like(q, float("nan"))
                ref = torch.cat([
                    F.scaled_dot_product_attention(
                        *(t[b : b + 1].transpose(1, 2).cpu().float() for t in (q, k, v))
                    ).transpose(1, 2)
                    for b in range(batch)
                ]).musa()
                return [q, k, v, out], out, ref, None

            def make_unfused(args0, _):
                q, k, v, _ = args0
                qt, kt, vt = [t.transpose(1, 2).contiguous().view(batch * 16, seq_len, 72) for t in (q, k, v)]
                logits = torch.empty((batch * 16, seq_len, seq_len), device="musa", dtype=dtype)
                res_buf = torch.empty_like(qt)
                nat_out = torch.empty(q.shape, device="musa", dtype=dtype)
                f_qk = harness.bind("gemm", [qt, kt.transpose(-1, -2), logits], slot=0, mode="scaled")
                f_sm = harness.bind("softmax", [logits], slot=0)
                f_pv = harness.bind("gemm", [logits, vt, res_buf], slot=0)

                def unfused():
                    for src, dst in zip((q, k, v), (qt, kt, vt)):
                        dst.view(batch, 16, seq_len, 72).copy_(src.transpose(1, 2))
                    f_qk()
                    f_sm()
                    f_pv()
                    nat_out.copy_(res_buf.view(batch, 16, seq_len, 72).transpose(1, 2))

                return unfused

            nat_us, nt_us, sp = run_dual_addr_ab(
                "vision", make_case, tol=0.002, warmup=2, repeats=5, nat_fn_factory=make_unfused
            )
            rows.append(dict(dtype=dt_name, batch=batch, seq_len=seq_len, nat_ms=nat_us / 1e3, nt_ms=nt_us / 1e3, speedup=sp))
            print(f"  vision {dt_name} B={batch:2d} S={seq_len:4d}: nat={nat_us/1e3:6.3f}ms nt={nt_us/1e3:6.3f}ms ({sp:5.2f}x)", flush=True)
    summary["vision_fa"] = rows


def test_prefill(summary):
    print("=== [7/8] Paged Causal Prefill FA ===", flush=True)
    rows = []
    for dt_name, dtype in DTYPES:
        for lengths in ([128], [512], [702], [38, 400, 264], [1024] * 16):
            total, batch = sum(lengths), len(lengths)
            pages = (max(lengths) + 255) // 256

            def make_case(idx):
                torch.manual_seed(70 + total + idx)
                q = (torch.randn((total, 36, 128), device="musa", dtype=dtype) * 0.25)[:, :28, :]
                k = torch.randn((batch * pages, 256, 4, 128), device="musa", dtype=dtype) * 0.25
                v = torch.randn((batch * pages, 256, 4, 128), device="musa", dtype=dtype) * 0.25
                tab = torch.randperm(batch * pages, device="musa", dtype=torch.int32).view(batch, pages).contiguous()
                cu = torch.tensor([0] + list(itertools.accumulate(lengths)), device="musa", dtype=torch.int32)
                out = torch.full((total, 28, 128), float("nan"), device="musa", dtype=dtype)
                parts, off = [], 0
                for req_idx, seq_len in enumerate(lengths):
                    q_sl = q[off : off + seq_len].transpose(0, 1).cpu().float()
                    parts.append(
                        F.scaled_dot_product_attention(
                            q_sl, _paged_kv_fp32(k, tab[req_idx], seq_len),
                            _paged_kv_fp32(v, tab[req_idx], seq_len), is_causal=True,
                        ).transpose(0, 1)
                    )
                    off += seq_len
                return [q, k, v, cu, cu, tab, out], out, torch.cat(parts).musa(), None

            iters = 10 if total <= 702 else 5
            nat_us, nt_us, sp = run_dual_addr_ab("prefill", make_case, tol=0.006, iters=iters)
            rows.append(dict(dtype=dt_name, lengths=lengths, nat_ms=nat_us / 1e3, nt_ms=nt_us / 1e3, speedup=sp))
            print(f"  prefill {dt_name} {str(lengths):16s}: nat={nat_us/1e3:6.3f}ms nt={nt_us/1e3:6.3f}ms ({sp:5.2f}x)", flush=True)

        # Short total=16 fallback & non-contiguous metadata rejection.
        q16 = torch.randn((64, 28, 128), device="musa", dtype=dtype)
        k1 = torch.randn((2, 256, 4, 128), device="musa", dtype=dtype)
        v1 = torch.randn((2, 256, 4, 128), device="musa", dtype=dtype)
        cu16 = torch.tensor([0, 64], device="musa", dtype=torch.int32)
        tab1 = torch.tensor([[0]], device="musa", dtype=torch.int32)
        assert not is_slot9(harness.bind("prefill", [q16, k1, v1, cu16, cu16, tab1, torch.empty_like(q16)], slot=-1, inspect=True)())

        q = torch.randn((128, 28, 128), device="musa", dtype=dtype)
        cu_ok = torch.tensor([0, 128], device="musa", dtype=torch.int32)
        cu_nc = torch.tensor([0, 999, 128, 999], device="musa", dtype=torch.int32)[::2]
        tab_ok = torch.tensor([[0, 1]], device="musa", dtype=torch.int32)
        tab_nc = torch.tensor([[0, 9, 1, 9]], device="musa", dtype=torch.int32)[:, ::2]
        out = torch.empty_like(q)
        for bad_args in ([q, k1, v1, cu_nc, cu_ok, tab_ok, out], [q, k1, v1, cu_ok, cu_nc, tab_ok, out], [q, k1, v1, cu_ok, cu_ok, tab_nc, out]):
            assert rejected_by_slot9(harness.bind("prefill", bad_args, slot=-1, inspect=True))
    summary["paged_prefill"] = rows


def test_decode(summary):
    print("=== [8/8] Split-KV Paged Decode FA (S=4 & S=16) ===", flush=True)
    cases = [(1, 64), (1, 702), (1, 2048), (4, 512), (16, 256), (16, 512), (16, 1024), (16, 2048)]
    rows = []
    for dt_name, dtype in DTYPES:
        for batch, length in cases:
            pages = (length + 255) // 256

            def ref_for(q_t, k_t, v_t, lens_t, tab_t):
                return torch.stack([
                    F.scaled_dot_product_attention(
                        q_t[b].transpose(0, 1).cpu().float(),
                        _paged_kv_fp32(k_t, tab_t[b], int(lens_t[b])),
                        _paged_kv_fp32(v_t, tab_t[b], int(lens_t[b])),
                    ).transpose(0, 1)
                    for b in range(batch)
                ]).musa()

            def make_case(idx):
                torch.manual_seed(80 + batch * 100 + length + idx)
                q = (torch.randn((batch, 1, 36, 128), device="musa", dtype=dtype) * 0.25)[:, :, :28, :]
                k = torch.randn((batch * pages, 256, 4, 128), device="musa", dtype=dtype) * 0.25
                v = torch.randn((batch * pages, 256, 4, 128), device="musa", dtype=dtype) * 0.25
                tab = torch.randperm(batch * pages, device="musa", dtype=torch.int32).view(batch, pages).contiguous()
                lens = torch.tensor([max(1, length - 17 * b) for b in range(batch)], device="musa", dtype=torch.int32)
                out = torch.full((batch, 1, 28, 128), float("nan"), device="musa", dtype=dtype)
                args = [q, k, v, lens, tab, out]
                return args, out, ref_for(q, k, v, lens, tab), args

            def check_inplace_mutation(args):
                q_t, k_t, v_t, lens_t, tab_t, out_t = args
                saved = lens_t.clone()
                lens_t.copy_((lens_t - 13).clamp_min(1))
                out_t.fill_(float("nan"))
                harness.bind("decode", args, slot=-1, mode=str(length))()
                torch.musa.synchronize()
                err = (out_t.float() - ref_for(q_t, k_t, v_t, lens_t, tab_t)).abs().max().item()
                lens_t.copy_(saved)
                assert err < 0.005, ("in-place mutation failed", dt_name, batch, length, err)

            nat_us, nt_us, sp = run_dual_addr_ab(
                "decode", make_case, tol=0.005, iters=20, nat_slot=8,
                mode=str(length), post_check=check_inplace_mutation,
            )
            rows.append(dict(dtype=dt_name, batch=batch, length=length, nat_us=nat_us, nt_us=nt_us, speedup=sp))
            print(f"  decode {dt_name} B={batch} L={length:4d}: nat={nat_us:7.1f}us nt={nt_us:6.1f}us ({sp:5.2f}x)", flush=True)
    summary["paged_decode"] = rows


def test_guards_and_ablation():
    print("=== [Guards] Alignment Cache, Non-Contiguous, Eager B=16 Growth, 0-NT Toggle ===", flush=True)
    dtype = torch.bfloat16

    def verify_align_fallback(op, aligned_args, unaligned_args, *, mode="none", run_unaligned=True):
        assert is_slot9(harness.bind(op, aligned_args, slot=-1, inspect=True, mode=mode)())
        harness.bind(op, aligned_args, slot=-1, mode=mode)()
        assert rejected_by_slot9(harness.bind(op, unaligned_args, slot=-1, inspect=True, mode=mode))
        if run_unaligned:
            harness.bind(op, unaligned_args, slot=-1, mode=mode)()
            torch.musa.synchronize()

    # 1. Pre-warm aligned slot-9 cache then pass same-shape unaligned views (CacheKey::AbsorbAlignment).
    xa, ya = torch.randn((512, 1152), device="musa", dtype=dtype) * 0.25, torch.randn((512, 1152), device="musa", dtype=dtype) * 0.25
    oa = torch.empty_like(xa)
    _b1, xu = unaligned_view((512, 1152), dtype, 1)
    _b2, yu = unaligned_view((512, 1152), dtype, 2)
    _b3, ou = unaligned_view((512, 1152), dtype, 3)
    verify_align_fallback("add", [xa, ya, oa], [xu, yu, ou])
    assert torch.equal(ou, xu + yu)

    sxa, soa = torch.randn((1, 32, 37888), device="musa", dtype=dtype) * 0.25, torch.empty((1, 32, 18944), device="musa", dtype=dtype)
    _b4, sxu = unaligned_view((1, 32, 37888), dtype, 4)
    _b5, sou = unaligned_view((1, 32, 18944), dtype, 5)
    verify_align_fallback("silu", [sxa, soa], [sxu, sou])

    gxa, goa = torch.randn((128, 4304), device="musa", dtype=dtype) * 0.25, torch.empty((128, 4304), device="musa", dtype=dtype)
    _b6, gxu = unaligned_view((128, 4304), dtype, 6)
    _b7, gou = unaligned_view((128, 4304), dtype, 7)
    verify_align_fallback("gelu", [gxa, goa], [gxu, gou], mode="none")

    cxa, cwa = torch.randn((1, 3, 112, 112), device="musa", dtype=dtype) * 0.25, torch.randn((64, 3, 14, 14), device="musa", dtype=dtype) * 0.25
    coa = torch.empty((1, 64, 8, 8), device="musa", dtype=dtype)
    _b8, cxu = unaligned_view((1, 3, 112, 112), dtype, 8)
    _b9, cou = unaligned_view((1, 64, 8, 8), dtype, 9)
    verify_align_fallback("conv", [cxa, cwa, coa], [cxu, cwa, cou])

    rpos = torch.tensor([3], device="musa", dtype=torch.int64)
    rcache = torch.randn((16, 128), device="musa", dtype=dtype) * 0.25
    rqkv = torch.randn((1, 36, 128), device="musa", dtype=dtype) * 0.25
    rope_args = [rpos, rqkv[:, :28, :], rqkv[:, 28:32, :], rcache]
    _b10, rcache_u = unaligned_view((16, 128), dtype, 10)
    verify_align_fallback("rope", rope_args, [rpos, rqkv[:, :28, :], rqkv[:, 28:32, :], rcache_u])

    vq, vk, vv = (torch.randn((1, 256, 3, 16, 72), device="musa", dtype=dtype) * 0.25).unbind(2)
    _b11, vou = unaligned_view(vq.shape, dtype, 11)
    verify_align_fallback("vision", [vq, vk, vv, torch.empty_like(vq)], [vq, vk, vv, vou], run_unaligned=False)

    # 2. Decode non-contiguous metadata rejection & eager bound=0 B=16 scratch growth.
    q2 = torch.randn((2, 1, 28, 128), device="musa", dtype=dtype)
    k2 = torch.randn((4, 256, 4, 128), device="musa", dtype=dtype)
    v2 = torch.randn((4, 256, 4, 128), device="musa", dtype=dtype)
    lens_ok = torch.tensor([128, 128], device="musa", dtype=torch.int32)
    lens_nc = torch.tensor([128, 0, 128, 0], device="musa", dtype=torch.int32)[::2]
    tab_ok = torch.tensor([[0, 2], [1, 3]], device="musa", dtype=torch.int32)
    tab_nc = torch.tensor([[0, 9, 2, 9], [1, 9, 3, 9]], device="musa", dtype=torch.int32)[:, ::2]
    o2 = torch.empty_like(q2)
    assert rejected_by_slot9(harness.bind("decode", [q2, k2, v2, lens_nc, tab_ok, o2], slot=-1, inspect=True, mode="128"))
    assert rejected_by_slot9(harness.bind("decode", [q2, k2, v2, lens_ok, tab_nc, o2], slot=-1, inspect=True, mode="128"))

    dec16_args = [
        torch.randn((16, 1, 28, 128), device="musa", dtype=dtype) * 0.25,
        torch.randn((32, 256, 4, 128), device="musa", dtype=dtype) * 0.25,
        torch.randn((32, 256, 4, 128), device="musa", dtype=dtype) * 0.25,
        torch.full((16,), 300, device="musa", dtype=torch.int32),
        torch.arange(32, device="musa", dtype=torch.int32).view(16, 2).contiguous(),
        torch.empty((16, 1, 28, 128), device="musa", dtype=dtype),
    ]
    assert is_slot9(harness.bind("decode", dec16_args, slot=-1, inspect=True, mode="0")())
    harness.bind("decode", dec16_args, slot=-1, mode="0")()
    torch.musa.synchronize()

    # 3. Same-process INFINI_OPS_DISABLE_NINETOOTHED=1 toggle (auto & explicit slot=9).
    dec2_args = [q2, k2, v2, lens_ok, tab_ok, o2]
    try:
        os.environ["INFINI_OPS_DISABLE_NINETOOTHED"] = "1"
        for op, args, slot, mode in [
            ("add", [xa, ya, oa], -1, "none"),
            ("add", [xa, ya, oa], 9, "none"),
            ("conv", [cxa, cwa, coa], -1, "none"),
            ("silu", [sxa, soa], -1, "none"),
            ("gelu", [gxa, goa], -1, "none"),
            ("rope", rope_args, -1, "none"),
            ("decode", dec2_args, -1, "128"),
        ]:
            assert not is_slot9(harness.bind(op, args, slot=slot, inspect=True, mode=mode)())
        harness.bind("add", [xa, ya, oa], slot=-1)()
        torch.musa.synchronize()
    finally:
        os.environ.pop("INFINI_OPS_DISABLE_NINETOOTHED", None)

    assert is_slot9(harness.bind("add", [xa, ya, oa], slot=-1, inspect=True)())
    assert is_slot9(harness.bind("decode", dec2_args, slot=-1, inspect=True, mode="128")())
    print("  ALL GUARDS & SAME-PROCESS 0-NT TOGGLE PASSED!", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    summary = {}
    with torch.inference_mode():
        for test_fn in (test_conv, test_add, test_silu, test_gelu, test_rope, test_vision, test_prefill, test_decode):
            test_fn(summary)
        test_guards_and_ablation()

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(summary, indent=2) + "\n")
    print("ALL MOORE INFINIOPS TESTS PASSED 100%!", flush=True)


if __name__ == "__main__":
    main()
