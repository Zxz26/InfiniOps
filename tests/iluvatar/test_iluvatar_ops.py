"""Unified BF16/FP16 correctness, guardrail, and zero-inversion tests for Iluvatar."""

import math
import os
import statistics
import sys

import torch
import torch.nn.functional as F

import iluvatar_ops_harness as harness

DTYPES = (
    (torch.bfloat16, "BF16", 0.02),
    (torch.float16, "FP16", 0.005),
)


def _stream() -> int:
    return torch.cuda.current_stream().cuda_stream


def _is_slot9(type_name: str) -> bool:
    return "ILm9" in type_name or "9E" in type_name


def _time_us(fn, warmup=3, reps=25, trials=5) -> float:
    stream = torch.cuda.current_stream()
    for _ in range(warmup):
        fn()
    stream.synchronize()
    samples = []
    for _ in range(trials):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record(stream)
        for _ in range(reps):
            fn()
        end.record(stream)
        end.synchronize()
        samples.append(start.elapsed_time(end) * 1000.0 / reps)
    return statistics.median(samples)


def _assert_ab(label, op, make_inputs, *, bias=False, mode="", tol=0.02,
               min_ratio=0.98, reps=25):
    """Verify slot-9 accuracy on two live addresses and confirm no slowdown."""
    stream = _stream()
    for addr_idx in range(2):
        nat_in, nat_out = make_inputs()
        nt_in, nt_out = make_inputs()
        for a, b in zip(nat_in, nt_in):
            b.copy_(a)
        slot_name = harness.bind(op, [*nt_in, nt_out], -1, stream, bias, mode, True)()
        assert _is_slot9(slot_name), f"{label} addr={addr_idx}: expected slot 9, got {slot_name}"
        fn_nat = harness.bind(op, [*nat_in, nat_out], 0, stream, bias, mode, False)
        fn_nt = harness.bind(op, [*nt_in, nt_out], 9, stream, bias, mode, False)
        fn_nat()
        fn_nt()
        torch.cuda.synchronize()
        err = (nat_out.float() - nt_out.float()).abs().max().item()
        assert err <= tol, f"{label} addr={addr_idx}: maxerr {err:.6f} > {tol}"
        if addr_idx == 1:
            t_nat = _time_us(fn_nat, reps=reps)
            t_nt = _time_us(fn_nt, reps=reps)
            ratio = t_nat / t_nt
            print(
                f"  PASS {label:42s} nat={t_nat:8.1f}us nt={t_nt:8.1f}us "
                f"speedup={ratio:5.2f}x err={err:.5f}",
                flush=True,
            )
            assert ratio >= min_ratio, f"{label}: slowdown {ratio:.2f}x < {min_ratio}x"


def test_elementwise_and_norm():
    print("[1/5] Add / Gelu / LayerNorm (BF16 + FP16, dual-address)...", flush=True)
    for dt, dname, tol in DTYPES:
        _assert_ab(
            f"Add {dname} [10260,4304]+[4304]",
            "add",
            lambda d=dt: (
                [torch.randn((10260, 4304), dtype=d, device="cuda") * 0.5,
                 torch.randn((4304,), dtype=d, device="cuda") * 0.5],
                torch.empty((10260, 4304), dtype=d, device="cuda"),
            ),
            tol=tol,
            reps=20,
        )
        _assert_ab(
            f"Gelu {dname} [10260,4304]",
            "gelu",
            lambda d=dt: (
                [torch.randn((10260, 4304), dtype=d, device="cuda") * 0.5],
                torch.empty((10260, 4304), dtype=d, device="cuda"),
            ),
            mode="none",
            tol=tol,
            reps=20,
        )
        _assert_ab(
            f"LayerNorm {dname} [64,3584]",
            "layer",
            lambda d=dt: (
                [torch.randn((64, 3584), dtype=d, device="cuda") * 0.5,
                 torch.randn((3584,), dtype=d, device="cuda") * 0.2 + 1.0,
                 torch.randn((3584,), dtype=d, device="cuda") * 0.2],
                torch.empty((64, 3584), dtype=d, device="cuda"),
            ),
            tol=tol,
            reps=40,
        )


def test_convolution():
    print("[2/5] Patch Convolution (BF16 + FP16, multi-oc & plain)...", flush=True)
    stream = _stream()
    for dt, dname, tol in DTYPES:
        for label, shape, oc, with_bias, check_speed in (
            ("packed [10,3,14,14364]", (10, 3, 14, 14364), 1152, True, True),
            ("aligned [1,3,448,448]", (1, 3, 448, 448), 1152, True, True),
            ("oc=1 [2,3,112,112]", (2, 3, 112, 112), 1, True, False),
            ("oc=70 [2,3,112,112]", (2, 3, 112, 112), 70, True, False),
            ("oc=129 plain [2,3,112,112]", (2, 3, 112, 112), 129, False, False),
        ):
            n, c, h, w = shape
            oh, ow = h // 14, w // 14
            x = torch.randn(shape, dtype=dt, device="cuda") * 0.3
            wt = torch.randn((oc, c, 14, 14), dtype=dt, device="cuda") * 0.1
            b = torch.randn((oc,), dtype=dt, device="cuda") * 0.1 if with_bias else None
            out_nt = torch.empty((n, oc, oh, ow), dtype=dt, device="cuda")
            args = [x, wt, b, out_nt] if with_bias else [x, wt, out_nt]
            slot_name = harness.bind("conv", args, -1, stream, with_bias, "", True)()
            assert _is_slot9(slot_name), f"Conv {dname} {label}: got {slot_name}"
            fn_nt = harness.bind("conv", args, 9, stream, with_bias, "", False)
            fn_nt()
            torch.cuda.synchronize()
            ref = F.conv2d(x, wt, b, stride=(14, 14))
            err = (ref.float() - out_nt.float()).abs().max().item()
            assert err <= tol * 4, f"Conv {dname} {label}: err={err}"
            if check_speed:
                out_nat = torch.empty_like(out_nt)
                nat_args = [x, wt, b, out_nat] if with_bias else [x, wt, out_nat]
                fn_nat = harness.bind("conv", nat_args, 0, stream, with_bias, "", False)
                t_nat = _time_us(fn_nat, reps=3, trials=3)
                t_nt = _time_us(fn_nt, reps=5, trials=3)
                ratio = t_nat / t_nt
                print(
                    f"  PASS Conv {dname} {label:28s} nat={t_nat:8.1f}us nt={t_nt:7.1f}us "
                    f"speedup={ratio:5.2f}x err={err:.5f}",
                    flush=True,
                )
                assert ratio >= 2.0, f"Conv {dname} {label}: slowdown {ratio:.2f}x"
            else:
                print(f"  PASS Conv {dname} {label:28s} err={err:.5f}", flush=True)


def test_rope():
    print("[3/5] RotaryEmbedding (TP=2 14+2, TP=1 28+4, single-Q, V-guard)...", flush=True)
    stream = _stream()
    for dt, dname, tol in DTYPES:
        cache = torch.randn((4096, 128), dtype=dt, device="cuda") * 0.5
        for qh, kh in ((14, 2), (28, 4)):
            for toks in (1, 16, 32):
                pos = torch.arange(toks, dtype=torch.int64, device="cuda") % 2048
                qkv0 = torch.randn((toks, qh + 2 * kh, 128), dtype=dt, device="cuda") * 0.5
                qkv_nat, qkv_nt = qkv0.clone(), qkv0.clone()
                nat_args = [pos, qkv_nat[:, :qh, :], qkv_nat[:, qh:qh + kh, :], cache]
                nt_args = [pos, qkv_nt[:, :qh, :], qkv_nt[:, qh:qh + kh, :], cache]
                slot_name = harness.bind("rope", nt_args, -1, stream, False, "", True)()
                assert _is_slot9(slot_name), f"RoPE {dname} {qh}+{kh} t={toks}: {slot_name}"
                fn_nat = harness.bind("rope", nat_args, 0, stream, False, "", False)
                fn_nt = harness.bind("rope", nt_args, 9, stream, False, "", False)
                fn_nat()
                fn_nt()
                torch.cuda.synchronize()
                eq = (qkv_nat[:, :qh, :].float() - qkv_nt[:, :qh, :].float()).abs().max().item()
                ek = (
                    qkv_nat[:, qh:qh + kh, :].float() - qkv_nt[:, qh:qh + kh, :].float()
                ).abs().max().item()
                ev = (qkv0[:, qh + kh:, :].float() - qkv_nt[:, qh + kh:, :].float()).abs().max().item()
                assert eq <= tol and ek <= tol and ev == 0.0, f"RoPE err {eq}/{ek}/{ev}"
                t_nat = _time_us(fn_nat, reps=40)
                t_nt = _time_us(fn_nt, reps=40)
                ratio = t_nat / t_nt
                print(
                    f"  PASS RoPE {dname} {qh:2d}+{kh} toks={toks:2d}                 "
                    f"nat={t_nat:6.1f}us nt={t_nt:6.1f}us speedup={ratio:5.2f}x ev={ev:.1f}",
                    flush=True,
                )
                assert ratio >= 0.98, f"RoPE {dname} {qh}+{kh} t={toks}: slowdown {ratio:.2f}x"

        # Single-Q path (32 heads)
        pos = torch.arange(4, dtype=torch.int64, device="cuda")
        q0 = torch.randn((4, 32, 128), dtype=dt, device="cuda") * 0.5
        q_nat, q_nt = q0.clone(), q0.clone()
        assert _is_slot9(harness.bind("rope", [pos, q_nt, cache], -1, stream, False, "", True)())
        harness.bind("rope", [pos, q_nat, cache], 0, stream, False, "", False)()
        harness.bind("rope", [pos, q_nt, cache], 9, stream, False, "", False)()
        torch.cuda.synchronize()
        assert (q_nat.float() - q_nt.float()).abs().max().item() <= tol


def test_attention():
    print("[4/5] Paged Prefill, Split-KV Decode (TP=2 & TP=1, B=1..16), Vision FA...", flush=True)
    stream = _stream()
    for dt, dname, tol in DTYPES:
        # Paged Prefill
        for kvh in (2, 4):
            qh = kvh * 7
            for b, seq in ((1, 32), (1, 1024), (16, 32), (16, 1024)):
                total = b * seq
                ppr = (seq + 255) // 256
                pages = b * ppr + 4
                _assert_ab(
                    f"Prefill {dname} kv={kvh} B={b:2d} L={seq:4d}",
                    "prefill",
                    lambda d=dt, tot=total, qh_=qh, pg=pages, kvh_=kvh, b_=b, s_=seq, ppr_=ppr: (
                        [
                            torch.randn((tot, qh_, 128), dtype=d, device="cuda") * 0.2,
                            torch.randn((pg, 256, kvh_, 128), dtype=d, device="cuda") * 0.2,
                            torch.randn((pg, 256, kvh_, 128), dtype=d, device="cuda") * 0.2,
                            torch.arange(0, b_ + 1, dtype=torch.int32, device="cuda") * s_,
                            torch.arange(b_ * ppr_, dtype=torch.int32, device="cuda").view(b_, ppr_),
                        ],
                        torch.empty((tot, qh_, 128), dtype=d, device="cuda"),
                    ),
                    tol=tol,
                    reps=3 if total >= 8192 else 15,
                )

        # Split-KV Paged Decode (unbound bound=0 + heterogeneous seqlens + B=1 -> 16 -> 1)
        for kvh in (2, 4):
            qh = kvh * 7
            for b, seq, mode in (
                (1, 32, "0"),
                (1, 1024, "0"),
                (4, 512, "512"),
                (16, 32, "0"),
                (16, 1024, "0"),
                (16, 2048, "2048"),
                (1, 512, "0"),
            ):
                ppr = (seq + 255) // 256
                pages = b * ppr + 4
                _assert_ab(
                    f"Decode  {dname} kv={kvh} B={b:2d} S={seq:4d} bd={mode}",
                    "decode",
                    lambda d=dt, b_=b, qh_=qh, pg=pages, kvh_=kvh, s_=seq, ppr_=ppr: (
                        [
                            torch.randn((b_, 1, qh_, 128), dtype=d, device="cuda") * 0.2,
                            torch.randn((pg, 256, kvh_, 128), dtype=d, device="cuda") * 0.2,
                            torch.randn((pg, 256, kvh_, 128), dtype=d, device="cuda") * 0.2,
                            torch.tensor(
                                [max(32, s_ - (i % 3) * 17) for i in range(b_)],
                                dtype=torch.int32,
                                device="cuda",
                            ),
                            torch.arange(b_ * ppr_, dtype=torch.int32, device="cuda").view(b_, ppr_),
                        ],
                        torch.empty((b_, 1, qh_, 128), dtype=d, device="cuda"),
                    ),
                    mode=mode,
                    tol=tol,
                    reps=15 if (b == 16 and seq >= 1024) else 30,
                )

        # Dense SigLIP Vision FA
        for b, seq in ((10, 1026), (1, 256)):
            qkv = torch.randn((b, seq, 48, 72), dtype=dt, device="cuda") * 0.2
            q, k, v = qkv[:, :, :16, :], qkv[:, :, 16:32, :], qkv[:, :, 32:48, :]
            out_nt = torch.empty((b, seq, 16, 72), dtype=dt, device="cuda")
            slot_name = harness.bind("vision", [q, k, v, out_nt], -1, stream, False, "", True)()
            assert _is_slot9(slot_name), f"Vision {dname} B={b} S={seq}: {slot_name}"
            harness.bind("vision", [q, k, v, out_nt], 9, stream, False, "", False)()
            torch.cuda.synchronize()
            ref = F.scaled_dot_product_attention(
                q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
                scale=1.0 / math.sqrt(72.0),
            ).transpose(1, 2)
            err = (ref.float() - out_nt.float()).abs().max().item()
            print(f"  PASS Vision  {dname} B={b:2d} S={seq:4d} err={err:.5f}", flush=True)
            assert err <= tol


def test_guardrails_and_toggle():
    print("[5/5] CacheKey::AbsorbAlignment, non-contiguous, bound<32, and dynamic toggle...", flush=True)
    stream = _stream()

    # 1. Alignment cache key isolation: warm up aligned (slot 9), then 2B-shifted same shape (slot 0)
    raw = torch.randn((10260 * 4304 + 16,), dtype=torch.bfloat16, device="cuda")
    y = torch.randn((4304,), dtype=torch.bfloat16, device="cuda")
    out = torch.empty((10260, 4304), dtype=torch.bfloat16, device="cuda")
    x_aligned = raw[:10260 * 4304].view(10260, 4304)
    x_unaligned = raw[1:1 + 10260 * 4304].view(10260, 4304)
    assert x_aligned.data_ptr() % 16 == 0 and x_unaligned.data_ptr() % 16 == 2
    assert _is_slot9(harness.bind("add", [x_aligned, y, out], -1, stream, False, "", True)())
    harness.bind("add", [x_aligned, y, out], -1, stream, False, "", False)()
    fallback = harness.bind("add", [x_unaligned, y, out], -1, stream, False, "", True)()
    assert not _is_slot9(fallback), f"Unaligned view should fall back, got {fallback}"
    harness.bind("add", [x_unaligned, y, out], -1, stream, False, "", False)()

    # 2. Non-contiguous rejection
    g_src = torch.randn((4096, 64), dtype=torch.bfloat16, device="cuda").transpose(0, 1)
    g_out = torch.empty_like(g_src)
    assert not _is_slot9(harness.bind("gelu", [g_src, g_out], -1, stream, False, "none", True)())

    # 3. Explicit bound < 32 falls back to native slot 0
    q = torch.randn((1, 1, 14, 128), dtype=torch.bfloat16, device="cuda")
    k = torch.randn((2, 256, 2, 128), dtype=torch.bfloat16, device="cuda")
    v = torch.randn((2, 256, 2, 128), dtype=torch.bfloat16, device="cuda")
    lens = torch.tensor([16], dtype=torch.int32, device="cuda")
    bt = torch.tensor([[0]], dtype=torch.int32, device="cuda")
    o = torch.empty_like(q)
    assert not _is_slot9(harness.bind("decode", [q, k, v, lens, bt, o], -1, stream, False, "16", True)())

    # 4. In-process INFINI_OPS_DISABLE_NINETOOTHED=1 dynamic toggle
    os.environ["INFINI_OPS_DISABLE_NINETOOTHED"] = "1"
    assert not _is_slot9(harness.bind("add", [x_aligned, y, out], -1, stream, False, "", True)())
    assert not _is_slot9(harness.bind("decode", [q, k, v, lens, bt, o], -1, stream, False, "0", True)())
    os.environ.pop("INFINI_OPS_DISABLE_NINETOOTHED", None)
    assert _is_slot9(harness.bind("add", [x_aligned, y, out], -1, stream, False, "", True)())
    assert _is_slot9(harness.bind("decode", [q, k, v, lens, bt, o], -1, stream, False, "0", True)())
    torch.cuda.synchronize()
    print("  PASS all guardrails and dynamic toggle checks", flush=True)


def main():
    torch.manual_seed(0)
    test_elementwise_and_norm()
    test_convolution()
    test_rope()
    test_attention()
    test_guardrails_and_toggle()
    print("\nALL ILUVATAR SLOT-9 TESTS PASSED (0 INVERSIONS)!", flush=True)


if __name__ == "__main__":
    main()
