"""Regression suite for all 8 MetaX NineToothed slot-9 operators (BF16 + FP16)."""

import os
import re
import statistics

import torch
import torch.nn.functional as F

import metax_ops_harness as harness


def _slot_of(rtti: str) -> int:
    match = re.search(r"Lm(\d+)EEE$", rtti)
    if not match:
        raise AssertionError(f"unexpected provider RTTI: {rtti}")
    return int(match.group(1))


def _bench_us(fn, stream, iters=20, warmups=2, repeats=5):
    for _ in range(warmups):
        fn(1)
    torch.cuda.synchronize()
    times = []
    for _ in range(repeats):
        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        e0.record(stream)
        fn(iters)
        e1.record(stream)
        torch.cuda.synchronize()
        times.append(e0.elapsed_time(e1) * 1000.0 / iters)
    return statistics.median(times)


def _check_ablation(
    op,
    tensors,
    expected_slot,
    stream_ptr,
    *,
    mode="",
    scale=0.0,
    kv_bound=0,
    fallback_slot=0,
):
    os.environ["INFINI_OPS_DISABLE_NINETOOTHED"] = "0"
    got_on = _slot_of(
        harness.dispatch(op, tensors, -1, stream_ptr, mode, scale, kv_bound, True, 1)
    )
    assert got_on == expected_slot, (op, "NT_ON", got_on, expected_slot)

    os.environ["INFINI_OPS_DISABLE_NINETOOTHED"] = "1"
    got_off = _slot_of(
        harness.dispatch(op, tensors, -1, stream_ptr, mode, scale, kv_bound, True, 1)
    )
    assert got_off == fallback_slot, (op, "NT_OFF", got_off, fallback_slot)
    os.environ["INFINI_OPS_DISABLE_NINETOOTHED"] = "0"


def _run_suite():
    stream = torch.cuda.Stream()
    s_ptr = stream.cuda_stream
    scale = 128 ** -0.5

    with torch.inference_mode(), torch.cuda.stream(stream):
        # 1. Convolution (BF16 + FP16, oc=1/70/129, bias & plain, dual addresses)
        for dt in (torch.bfloat16, torch.float16):
            for n, c, h, w_in, oc, has_bias in (
                (1, 3, 14, 14, 1, True),
                (2, 3, 112, 112, 70, True),
                (1, 3, 28, 28, 129, False),
            ):
                for _ in range(2):
                    x = (torch.randn(n, c, h, w_in, device="cuda", dtype=dt) * 0.1).contiguous()
                    wt = (torch.randn(oc, c, 14, 14, device="cuda", dtype=dt) * 0.1).contiguous()
                    bi = (
                        (torch.randn(oc, device="cuda", dtype=dt) * 0.1).contiguous()
                        if has_bias
                        else None
                    )
                    out = torch.empty(n, oc, h // 14, w_in // 14, device="cuda", dtype=dt)
                    _check_ablation("conv", [x, wt, bi, out], 9, s_ptr)
                    harness.dispatch("conv", [x, wt, bi, out], -1, s_ptr)
                    ref = F.conv2d(x, wt, bi, stride=14)
                    torch.testing.assert_close(
                        out, ref, atol=0.02 if dt == torch.bfloat16 else 0.005, rtol=0.02
                    )

        # 2. FlashAttnWithKvcache (BF16 + FP16, B=1/4/16, S=1..2048, heterogeneous seqlens)
        kc_pool = {
            dt: (
                torch.randn(160, 256, 4, 128, device="cuda", dtype=dt) * 0.2,
                torch.randn(160, 256, 4, 128, device="cuda", dtype=dt) * 0.2,
            )
            for dt in (torch.bfloat16, torch.float16)
        }
        for dt in (torch.bfloat16, torch.float16):
            kc, vc = kc_pool[dt]
            cases = [
                (1, [1]),
                (1, [64]),
                (1, [1024]),
                (4, [33, 257, 513, 1024]),
                (16, [512] * 16),
                (16, [2048] * 16),
            ]
            for batch, seqlens_list in cases:
                max_s = max(seqlens_list)
                nblks = (max_s + 255) // 256
                q = torch.randn(batch, 1, 28, 128, device="cuda", dtype=dt)
                tab = (
                    torch.arange(batch * nblks, device="cuda", dtype=torch.int32)
                    .reshape(batch, nblks)
                    % 160
                )
                lens = torch.tensor(seqlens_list, device="cuda", dtype=torch.int32)
                out_nt = torch.empty_like(q)
                out_ref = torch.empty_like(q)
                _check_ablation(
                    "flash_kv",
                    [q, kc, vc, lens, tab, out_nt],
                    9,
                    s_ptr,
                    scale=scale,
                    kv_bound=max_s,
                    fallback_slot=16,
                )
                harness.dispatch("flash_kv", [q, kc, vc, lens, tab, out_nt], 9, s_ptr, "", scale, max_s)
                harness.dispatch("flash_kv", [q, kc, vc, lens, tab, out_ref], 16, s_ptr, "", scale, max_s)
                torch.testing.assert_close(
                    out_nt, out_ref, atol=0.02 if dt == torch.bfloat16 else 0.005, rtol=0.02
                )

            # Dense vision FA (q_seq > 1, no block_table) MUST fall through to slot 16
            vq = torch.randn(2, 128, 16, 72, device="cuda", dtype=dt)
            vk = torch.randn_like(vq)
            vv = torch.randn_like(vq)
            vo = torch.empty_like(vq)
            os.environ["INFINI_OPS_DISABLE_NINETOOTHED"] = "0"
            got = _slot_of(
                harness.dispatch("flash_kv", [vq, vk, vv, None, None, vo], -1, s_ptr, "", 72 ** -0.5, 0, True)
            )
            assert got == 16, f"dense vision FA must fall through to slot 16, got {got}"

        # 3. FusedAddRmsNorm (B=1, 16, 1024; exact in-place residual)
        for dt in (torch.bfloat16, torch.float16):
            w = torch.randn(3584, device="cuda", dtype=dt)
            for rows in (1, 16, 1024):
                x = torch.randn(rows, 3584, device="cuda", dtype=dt)
                r = torch.randn(rows, 3584, device="cuda", dtype=dt)
                r_ref = (x.float() + r.float()).to(dt)
                v = r_ref.float()
                o_ref = (v * torch.rsqrt((v * v).mean(dim=-1, keepdim=True) + 1e-6) * w.float()).to(dt)
                _check_ablation("rms", [x, r, w], 9, s_ptr)
                harness.dispatch("rms", [x, r, w], -1, s_ptr)
                torch.testing.assert_close(r, r_ref, atol=0, rtol=0)
                torch.testing.assert_close(
                    x, o_ref, atol=0.02 if dt == torch.bfloat16 else 0.005, rtol=0.02
                )

        # 4. SiluAndMul (B=1, 16, 1024)
        for dt in (torch.bfloat16, torch.float16):
            for rows in (1, 16, 1024):
                inp = torch.randn(rows, 37888, device="cuda", dtype=dt)
                out = torch.empty(rows, 18944, device="cuda", dtype=dt)
                _check_ablation("silu", [inp, out], 9, s_ptr)
                harness.dispatch("silu", [inp, out], -1, s_ptr)
                ref = (F.silu(inp[:, :18944].float()) * inp[:, 18944:].float()).to(dt)
                torch.testing.assert_close(
                    out, ref, atol=0.04 if dt == torch.bfloat16 else 0.01, rtol=0.02
                )

        # 5. RotaryEmbedding (B=1, 16, 32 fused Q+K + V zero-contamination; B=64 -> slot 0)
        for dt in (torch.bfloat16, torch.float16):
            cs = torch.randn(4096, 128, device="cuda", dtype=dt)
            for toks, exp_slot in [(1, 9), (16, 9), (32, 9), (64, 0)]:
                qkv = torch.randn(toks, 36, 128, device="cuda", dtype=dt)
                qkv_ref = qkv.clone()
                v_orig = qkv[:, 32:, :].clone()
                pos = torch.arange(toks, device="cuda", dtype=torch.int64)
                _check_ablation("rope", [pos, qkv[:, :28, :], qkv[:, 28:32, :], cs], exp_slot, s_ptr)
                harness.dispatch("rope", [pos, qkv[:, :28, :], qkv[:, 28:32, :], cs], -1, s_ptr)
                harness.dispatch("rope", [pos, qkv_ref[:, :28, :], qkv_ref[:, 28:32, :], cs], 0, s_ptr)
                torch.testing.assert_close(qkv[:, 32:, :], v_orig, atol=0, rtol=0)
                torch.testing.assert_close(
                    qkv[:, :32, :],
                    qkv_ref[:, :32, :],
                    atol=0.04 if dt == torch.bfloat16 else 0.005,
                    rtol=0.02,
                )

        # 6. Add (residual, broadcast, CacheKey::AbsorbAlignment 2B offset fallback, non-contiguous)
        for dt in (torch.bfloat16, torch.float16):
            x = torch.randn(16, 3584, device="cuda", dtype=dt)
            y = torch.randn_like(x)
            b = torch.randn(1, 3584, device="cuda", dtype=dt)
            out = torch.empty_like(x)
            _check_ablation("add", [x, y, out], 9, s_ptr)
            harness.dispatch("add", [x, y, out], -1, s_ptr)
            torch.testing.assert_close(out, x + y, atol=0, rtol=0)
            _check_ablation("add", [x, b, out], 9, s_ptr)
            harness.dispatch("add", [x, b, out], -1, s_ptr)
            torch.testing.assert_close(out, x + b, atol=0, rtol=0)

            xa = torch.randn(8193, device="cuda", dtype=dt)
            ya = torch.randn(8193, device="cuda", dtype=dt)
            oa = torch.empty(8193, device="cuda", dtype=dt)
            assert _slot_of(harness.dispatch("add", [xa[:8192], ya[:8192], oa[:8192]], -1, s_ptr, "", 0.0, 0, True)) == 9
            assert _slot_of(harness.dispatch("add", [xa[1:], ya[1:], oa[1:]], -1, s_ptr, "", 0.0, 0, True)) == 0
            harness.dispatch("add", [xa[1:], ya[1:], oa[1:]], -1, s_ptr)
            torch.testing.assert_close(oa[1:], xa[1:] + ya[1:], atol=0, rtol=0)

            xnc = torch.randn(16, 7168, device="cuda", dtype=dt)[:, ::2]
            ync = torch.randn_like(xnc)
            onc = torch.empty(16, 3584, device="cuda", dtype=dt)
            assert _slot_of(harness.dispatch("add", [xnc, ync, onc], -1, s_ptr, "", 0.0, 0, True)) == 0

        # 7. Gelu (none + tanh) & 8. LayerNorm
        for dt in (torch.bfloat16, torch.float16):
            gx = torch.randn(64, 4304, device="cuda", dtype=dt)
            go = torch.empty_like(gx)
            for mode in ("none", "tanh"):
                _check_ablation("gelu", [gx, go], 9, s_ptr, mode=mode)
                harness.dispatch("gelu", [gx, go], -1, s_ptr, mode)
                ref = F.gelu(gx.float(), approximate=mode).to(dt)
                torch.testing.assert_close(
                    go, ref, atol=0.02 if dt == torch.bfloat16 else 0.005, rtol=0.02
                )

            lx = torch.randn(64, 3584, device="cuda", dtype=dt)
            lw = torch.randn(3584, device="cuda", dtype=dt)
            lb = torch.randn(3584, device="cuda", dtype=dt)
            lo = torch.empty_like(lx)
            _check_ablation("layer_norm", [lx, lw, lb, lo], 9, s_ptr)
            harness.dispatch("layer_norm", [lx, lw, lb, lo], -1, s_ptr)
            ref = F.layer_norm(lx.float(), (3584,), lw.float(), lb.float(), 1e-6).to(dt)
            torch.testing.assert_close(
                lo, ref, atol=0.02 if dt == torch.bfloat16 else 0.005, rtol=0.02
            )

        # Zero-inversion performance check (BF16)
        q16 = torch.randn(16, 1, 28, 128, device="cuda", dtype=torch.bfloat16)
        kc, vc = kc_pool[torch.bfloat16]
        tab16 = torch.arange(32, device="cuda", dtype=torch.int32).reshape(16, 2)
        lens16 = torch.full((16,), 512, device="cuda", dtype=torch.int32)
        o16 = torch.empty_like(q16)
        t_nt = _bench_us(
            lambda it: harness.dispatch("flash_kv", [q16, kc, vc, lens16, tab16, o16], 9, s_ptr, "", scale, 512, False, it),
            stream,
        )
        t_lk = _bench_us(
            lambda it: harness.dispatch("flash_kv", [q16, kc, vc, lens16, tab16, o16], 16, s_ptr, "", scale, 512, False, it),
            stream,
        )
        print(f"Perf check flash_kv B=16 S=512: slot9={t_nt:.1f}us vs slot16={t_lk:.1f}us ({t_lk / t_nt:.2f}x)", flush=True)
        assert t_nt < t_lk, f"flash_kv perf inversion: {t_nt} >= {t_lk}"

        s_in = torch.randn(1024, 37888, device="cuda", dtype=torch.bfloat16)
        s_out = torch.empty(1024, 18944, device="cuda", dtype=torch.bfloat16)
        t_s9 = _bench_us(
            lambda it: harness.dispatch("silu", [s_in, s_out], 9, s_ptr, "", 0.0, 0, False, it),
            stream,
        )
        t_s0 = _bench_us(
            lambda it: harness.dispatch("silu", [s_in, s_out], 0, s_ptr, "", 0.0, 0, False, it),
            stream,
        )
        print(f"Perf check silu 1024x18944: slot9={t_s9:.1f}us vs slot0={t_s0:.1f}us ({t_s0 / t_s9:.2f}x)", flush=True)
        assert t_s9 < t_s0, f"silu perf inversion: {t_s9} >= {t_s0}"

    print("ALL 8 MetaX NineToothed slot-9 operators PASSED (BF16+FP16, B=1/16, alignment, ablation, zero-inversion)!", flush=True)


if __name__ == "__main__":
    _run_suite()
