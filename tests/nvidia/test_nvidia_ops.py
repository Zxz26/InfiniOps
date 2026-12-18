"""Regression and zero-inversion A/B suite for NVIDIA NineToothed ops."""

import argparse
import json
import os
from pathlib import Path
import statistics

import torch
import torch.nn.functional as F

import nvidia_ops_harness as harness

DTYPES = (("bf16", torch.bfloat16), ("fp16", torch.float16))


def is_slot9(rtti_name: str) -> bool:
    return "ELm9E" in rtti_name


def rejected_by_slot9(inspect_fn) -> bool:
    """Return True if slot 9 declines (fallback to native or no provider matches)."""
    try:
        return not is_slot9(inspect_fn())
    except ValueError:
        return True


def measure_us(fn, *, iters: int = 1, warmup: int = 3, repeats: int = 7) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    samples = []
    for _ in range(repeats):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        if iters >= 20:
            # Queue short kernels ahead of the timing interval.
            torch.cuda._sleep(4_000_000)
        start.record()
        for _ in range(iters):
            fn()
        end.record()
        torch.cuda.synchronize()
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


def run_dual_addr_ab(op, make_case, *, tol, iters=1, warmup=3, repeats=7,
                     mode="none", has_bias=False):
    """Verify slot-9 accuracy on two simultaneously live allocations and run A/B timing."""
    live = [make_case(addr_idx) for addr_idx in range(2)]
    for addr_idx, (args, out, ref) in enumerate(live):
        rtti = harness.bind(
            op, args, slot=-1, inspect=True, mode=mode, has_bias=has_bias
        )()
        assert is_slot9(rtti), (op, addr_idx, rtti)
        harness.bind(op, args, slot=-1, mode=mode, has_bias=has_bias)()
        torch.cuda.synchronize()
        err = (out.float() - ref.float()).abs().max().item()
        assert err <= tol, (op, addr_idx, err, tol)

    args0 = live[0][0]
    nt_fn = harness.bind(op, args0, slot=-1, mode=mode, has_bias=has_bias)
    nat_fn = harness.bind(op, args0, slot=0, mode=mode, has_bias=has_bias)
    nt_us = measure_us(nt_fn, iters=iters, warmup=warmup, repeats=repeats)
    nat_us = measure_us(
        nat_fn, iters=iters, warmup=warmup, repeats=repeats
    )
    speedup = nat_us / nt_us
    assert speedup > 1.0, (op, nat_us, nt_us)
    return nat_us, nt_us, speedup


def test_conv(summary):
    print("=== [1/4] Convolution ===", flush=True)
    cases = [
        ("packed_10x14x14364_bias", (10, 3, 14, 14364, 1152, 14, 14, True)),
        ("square_10x448x448_bias", (10, 3, 448, 448, 1152, 14, 14, True)),
        ("n1_square_448_bias", (1, 3, 448, 448, 1152, 14, 14, True)),
        ("n2_square_448_plain", (2, 3, 448, 448, 1152, 14, 14, False)),
        ("n11_oc70_non64_bias", (11, 3, 112, 112, 70, 14, 14, True)),
        ("b16_112x112_oc70_bias", (16, 3, 112, 112, 70, 14, 14, True)),
    ]
    rows = []
    for dt_name, dtype in DTYPES:
        for label, (n, c, h, w, oc, kh, kw, has_bias) in cases:
            def make_case(idx):
                torch.manual_seed(10 + idx)
                x = torch.randn((n, c, h, w), device="cuda", dtype=dtype) * 0.25
                filt = torch.randn((oc, c, kh, kw), device="cuda", dtype=dtype) * 0.25
                bias = (
                    torch.randn((oc,), device="cuda", dtype=dtype) * 0.25
                    if has_bias
                    else None
                )
                out = torch.full(
                    (n, oc, h // kh, w // kw), float("nan"), device="cuda", dtype=dtype
                )
                args = [x, filt, bias, out] if has_bias else [x, filt, out]
                ref = F.conv2d(
                    x.float(),
                    filt.float(),
                    bias.float() if has_bias else None,
                    stride=(kh, kw),
                )
                return args, out, ref

            nat_us, nt_us, sp = run_dual_addr_ab(
                "conv", make_case, tol=0.05, warmup=2, repeats=5, has_bias=has_bias
            )
            rows.append(
                dict(
                    case=label,
                    dtype=dt_name,
                    nat_ms=round(nat_us / 1e3, 4),
                    nt_ms=round(nt_us / 1e3, 4),
                    speedup=round(sp, 2),
                )
            )
            print(
                f"  conv {dt_name} {label:24s}: nat={nat_us/1e3:8.3f}ms "
                f"nt={nt_us/1e3:6.3f}ms ({sp:6.2f}x)",
                flush=True,
            )
    summary["conv"] = rows


def test_add(summary):
    print("=== [2/4] Add (Broadcast & Residual) ===", flush=True)
    cases = [
        ("bc_128x1152", 128, 1152, True, 50),
        ("bc_1024x1152", 1024, 1152, True, 40),
        ("bc_10260x4304", 10260, 4304, True, 20),
        ("res_16x3584", 16, 3584, False, 50),
        ("res_64x1152", 64, 1152, False, 50),
        ("res_128x1152", 128, 1152, False, 50),
        ("res_702x3584", 702, 3584, False, 40),
        ("res_10260x1152", 10260, 1152, False, 20),
        ("bc_16384x3584", 16384, 3584, True, 5),
        ("res_16384x3584", 16384, 3584, False, 5),
    ]
    rows = []
    for dt_name, dtype in DTYPES:
        for label, m, n, is_bc, iters in cases:
            def make_case(idx):
                torch.manual_seed(20 + idx)
                x = torch.randn((m, n), device="cuda", dtype=dtype) * 0.25
                y = (
                    torch.randn((n,) if is_bc else (m, n), device="cuda", dtype=dtype)
                    * 0.25
                )
                out = torch.full_like(x, float("nan"))
                return [x, y, out], out, x + y

            nat_us, nt_us, sp = run_dual_addr_ab("add", make_case, tol=0.0, iters=iters)
            rows.append(
                dict(
                    case=label,
                    dtype=dt_name,
                    nat_us=round(nat_us, 3),
                    nt_us=round(nt_us, 3),
                    speedup=round(sp, 2),
                )
            )
            print(
                f"  add  {dt_name} {label:16s}: nat={nat_us:7.2f}us "
                f"nt={nt_us:7.2f}us ({sp:5.2f}x)",
                flush=True,
            )

        for m, n, is_bc in [
            (64, 1152, True),
            (32, 1152, False),
            (1, 3584, False),
            (16, 3584, True),
            (16, 3568, False),
        ]:
            x = torch.randn((m, n), device="cuda", dtype=dtype)
            y = torch.randn((n,) if is_bc else (m, n), device="cuda", dtype=dtype)
            assert not is_slot9(
                harness.bind("add", [x, y, torch.empty_like(x)], slot=-1, inspect=True)()
            )
    summary["add"] = rows


def test_gelu(summary):
    print("=== [3/4] Gelu ===", flush=True)
    rows = []
    for dt_name, dtype in DTYPES:
        for m, iters in [(64, 50), (1026, 30), (10260, 20), (16384, 5)]:
            def make_case(idx):
                torch.manual_seed(40 + idx)
                x = torch.randn((m, 4304), device="cuda", dtype=dtype) * 0.25
                out = torch.full_like(x, float("nan"))
                ref = F.gelu(x.float(), approximate="none").to(dtype)
                return [x, out], out, ref

            nat_us, nt_us, sp = run_dual_addr_ab(
                "gelu", make_case, tol=0.008, iters=iters, mode="none"
            )
            rows.append(
                dict(
                    m=m,
                    dtype=dt_name,
                    nat_us=round(nat_us, 3),
                    nt_us=round(nt_us, 3),
                    speedup=round(sp, 2),
                )
            )
            print(
                f"  gelu {dt_name} m={m:5d}: nat={nat_us:7.2f}us "
                f"nt={nt_us:7.2f}us ({sp:5.2f}x)",
                flush=True,
            )

        for shape, mode in [
            ((1026, 4304), "tanh"),
            ((16, 4304), "none"),
            ((64, 4305), "none"),
        ]:
            x = torch.randn(shape, device="cuda", dtype=dtype)
            assert not is_slot9(
                harness.bind(
                    "gelu", [x, torch.empty_like(x)], slot=-1, inspect=True, mode=mode
                )()
            )
    summary["gelu"] = rows


def test_silu(summary):
    print("=== [4/4] SiluAndMul ===", flush=True)
    rows = []
    for dt_name, dtype in DTYPES:
        for m, width, iters in [
            (16, 16384, 50),
            (16, 18944, 50),
            (32, 18944, 50),
            (64, 18944, 40),
            (702, 18944, 20),
            (16384, 18944, 2),
        ]:
            def make_case(idx):
                torch.manual_seed(30 + idx)
                batch, seq = (16, 1) if m == 16 else (1, m)
                x = torch.randn((batch, seq, 2 * width), device="cuda", dtype=dtype) * 0.25
                gate, up = x.float().chunk(2, -1)
                out = torch.full(
                    (batch, seq, width), float("nan"), device="cuda", dtype=dtype
                )
                return [x, out], out, (F.silu(gate) * up).to(dtype)

            nat_us, nt_us, sp = run_dual_addr_ab(
                "silu", make_case, tol=0.008, iters=iters
            )
            rows.append(
                dict(
                    m=m,
                    width=width,
                    dtype=dt_name,
                    nat_us=round(nat_us, 3),
                    nt_us=round(nt_us, 3),
                    speedup=round(sp, 2),
                )
            )
            print(
                f"  silu {dt_name} m={m:3d}: nat={nat_us:7.2f}us "
                f"nt={nt_us:7.2f}us ({sp:5.2f}x)",
                flush=True,
            )

        for m, width in ((1, 18944), (4, 18944), (16, 16368)):
            x = torch.randn((1, m, 2 * width), device="cuda", dtype=dtype)
            out = torch.empty((1, m, width), device="cuda", dtype=dtype)
            assert not is_slot9(
                harness.bind("silu", [x, out], slot=-1, inspect=True)()
            )
    summary["silu_and_mul"] = rows


def test_guards_and_ablation():
    print("=== [Guards] Alignment Cache, Non-Contiguous, 0-NT Toggle ===", flush=True)
    dtype = torch.bfloat16

    def verify_align_fallback(op, aligned_args, unaligned_args, *, mode="none"):
        assert is_slot9(
            harness.bind(op, aligned_args, slot=-1, inspect=True, mode=mode)()
        )
        harness.bind(op, aligned_args, slot=-1, mode=mode)()
        assert rejected_by_slot9(
            harness.bind(op, unaligned_args, slot=-1, inspect=True, mode=mode)
        )
        harness.bind(op, unaligned_args, slot=-1, mode=mode)()
        torch.cuda.synchronize()

    xa = torch.randn((256, 1152), device="cuda", dtype=dtype) * 0.25
    ya = torch.randn((256, 1152), device="cuda", dtype=dtype) * 0.25
    oa = torch.empty_like(xa)
    _b1, xu = unaligned_view((256, 1152), dtype, 1)
    _b2, yu = unaligned_view((256, 1152), dtype, 2)
    _b3, ou = unaligned_view((256, 1152), dtype, 3)
    verify_align_fallback("add", [xa, ya, oa], [xu, yu, ou])
    assert torch.equal(ou, xu + yu)

    y_bc_a = torch.randn((1152,), device="cuda", dtype=dtype) * 0.25
    _b4, y_bc_u = unaligned_view((1152,), dtype, 4)
    verify_align_fallback("add", [xa, y_bc_a, oa], [xa, y_bc_u, oa])

    gxa = torch.randn((64, 4304), device="cuda", dtype=dtype) * 0.25
    goa = torch.empty_like(gxa)
    _b5, gxu = unaligned_view((64, 4304), dtype, 5)
    _b6, gou = unaligned_view((64, 4304), dtype, 6)
    verify_align_fallback("gelu", [gxa, goa], [gxu, gou], mode="none")

    sxa = torch.randn((1, 32, 37888), device="cuda", dtype=dtype) * 0.25
    soa = torch.empty((1, 32, 18944), device="cuda", dtype=dtype)
    _b7, sxu = unaligned_view((1, 32, 37888), dtype, 7)
    _b8, sou = unaligned_view((1, 32, 18944), dtype, 8)
    verify_align_fallback("silu", [sxa, soa], [sxu, sou])

    cxa = torch.randn((1, 3, 112, 112), device="cuda", dtype=dtype) * 0.25
    cwa = torch.randn((64, 3, 14, 14), device="cuda", dtype=dtype) * 0.25
    coa = torch.empty((1, 64, 8, 8), device="cuda", dtype=dtype)
    _b9, cxu = unaligned_view((1, 3, 112, 112), dtype, 9)
    _b10, cou = unaligned_view((1, 64, 8, 8), dtype, 10)
    verify_align_fallback("conv", [cxa, cwa, coa], [cxu, cwa, cou])

    x_nc = torch.randn((256, 2304), device="cuda", dtype=dtype)[:, ::2]
    y_nc = torch.randn((256, 2304), device="cuda", dtype=dtype)[:, ::2]
    o_nc = torch.empty((256, 1152), device="cuda", dtype=dtype)
    assert rejected_by_slot9(
        harness.bind("add", [x_nc, y_nc, o_nc], slot=-1, inspect=True)
    )

    g_nc = torch.randn((64, 8608), device="cuda", dtype=dtype)[:, ::2]
    assert rejected_by_slot9(
        harness.bind(
            "gelu",
            [g_nc, torch.empty((64, 4304), device="cuda", dtype=dtype)],
            slot=-1,
            inspect=True,
            mode="none",
        )
    )

    s_nc = torch.randn((1, 32, 75776), device="cuda", dtype=dtype)[:, :, ::2]
    assert rejected_by_slot9(
        harness.bind("silu", [s_nc, soa], slot=-1, inspect=True)
    )

    c_nc = torch.randn((1, 112, 112, 3), device="cuda", dtype=dtype).permute(0, 3, 1, 2)
    assert rejected_by_slot9(
        harness.bind("conv", [c_nc, cwa, coa], slot=-1, inspect=True)
    )

    try:
        os.environ["INFINI_OPS_DISABLE_NINETOOTHED"] = "1"
        for op, args, slot, mode in [
            ("add", [xa, ya, oa], -1, "none"),
            ("add", [xa, ya, oa], 9, "none"),
            ("conv", [cxa, cwa, coa], -1, "none"),
            ("conv", [cxa, cwa, coa], 9, "none"),
            ("gelu", [gxa, goa], -1, "none"),
            ("silu", [sxa, soa], -1, "none"),
        ]:
            assert not is_slot9(
                harness.bind(op, args, slot=slot, inspect=True, mode=mode)()
            )
        harness.bind("add", [xa, ya, oa], slot=-1)()
        torch.cuda.synchronize()
    finally:
        os.environ.pop("INFINI_OPS_DISABLE_NINETOOTHED", None)

    assert is_slot9(harness.bind("add", [xa, ya, oa], slot=-1, inspect=True)())
    assert is_slot9(harness.bind("conv", [cxa, cwa, coa], slot=-1, inspect=True)())
    print("  ALL GUARDS & SAME-PROCESS 0-NT TOGGLE PASSED!", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    summary = {}
    with torch.inference_mode():
        for test_fn in (test_conv, test_add, test_gelu, test_silu):
            test_fn(summary)
        test_guards_and_ablation()

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(summary, indent=2) + "\n")
    print("ALL NVIDIA INFINIOPS TESTS PASSED 100%!", flush=True)


if __name__ == "__main__":
    main()
