"""Evaluation: Stage-1 Lazy Single-Entry Compilation — Nominal vs. Prime-Perturbed & OOB Fallback Latency.

Measures across 8 representative Triton kernels (1D elementwise, dropout, masked-add, 2D row
softmax/RMSNorm, indirect gather, 2D tiled matmul):
  1. Cold Eager Multi-Entry (`entry_emit_mode="eager"`) vs. Cold Stage-1 Lazy (`entry_emit_mode="fast_only"`)
     compile latency on nominal aligned shapes.
  2. Nominal-shape precondition hit/miss rate (`lazy_fast_compiles`, `lazy_wd_compiles`, `lazy_checked_compiles`).
  3. Prime-perturbed (non-aligned, in-bounds) shape precondition miss rate and on-demand fallback compile latency.
  4. Forced precondition-miss / OOB-boundary launch triggering on-demand `SingleCheckedOnly` fallback compilation:
     measures exact fallback compile latency (ms) and verifies 100% fault containment & context survival.
"""

import argparse
import json
import os
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

import numpy as np
import torch
import triton
import triton.language as tl

from benchmarks.eval._clock_check import query_verified_gpu_clock_telemetry, require_locked_clocks_or_raise
from kernelguard import TritonKernelGuard, VmmSandboxArena
from kernelguard.ptx_engine import PtxRewriteOptions


@triton.jit
def _k_vec_add(x_ptr, y_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    y = tl.load(y_ptr + offs, mask=mask, other=0.0)
    tl.store(out_ptr + offs, x + y, mask=mask)


@triton.jit
def _k_silu_mul(a_ptr, b_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    a = tl.load(a_ptr + offs, mask=mask, other=0.0)
    b = tl.load(b_ptr + offs, mask=mask, other=0.0)
    tl.store(out_ptr + offs, (a * tl.sigmoid(a)) * b, mask=mask)


@triton.jit
def _k_seeded_dropout(x_ptr, out_ptr, n_elements, p, seed, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    keep = tl.rand(seed, offs) > p
    tl.store(out_ptr + offs, tl.where(keep, x / (1.0 - p), 0.0), mask=mask)


@triton.jit
def _k_masked_add(grad_ptr, p_ptr, mask_ptr, n_elements, alpha, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < n_elements
    pm = tl.load(mask_ptr + offs, mask=m, other=0).to(tl.int1)
    m = m & ~pm
    p = tl.load(p_ptr + offs, mask=m, other=0.0)
    g = tl.load(grad_ptr + offs, mask=m, other=0.0)
    tl.store(grad_ptr + offs, g + p * alpha, mask=m)


@triton.jit
def _k_softmax_row(x_ptr, out_ptr, stride_x, stride_o, n_cols, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < n_cols
    x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=-float("inf"))
    x_max = tl.max(x, axis=0)
    num = tl.exp(x - x_max)
    den = tl.sum(num, axis=0)
    tl.store(out_ptr + row * stride_o + cols, num / den, mask=mask)


@triton.jit
def _k_rmsnorm_row(x_ptr, w_ptr, out_ptr, stride, n_cols, eps, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < n_cols
    x = tl.load(x_ptr + row * stride + cols, mask=mask, other=0.0)
    w = tl.load(w_ptr + cols, mask=mask, other=1.0)
    var = tl.sum(x * x, axis=0) / n_cols
    rstd = tl.rsqrt(var + eps)
    tl.store(out_ptr + row * stride + cols, x * rstd * w, mask=mask)


@triton.jit
def _k_gather_1d(table_ptr, idx_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    idx = tl.load(idx_ptr + offs, mask=mask, other=0)
    val = tl.load(table_ptr + idx, mask=mask, other=0.0)
    tl.store(out_ptr + offs, val, mask=mask)


@triton.jit
def _k_matmul_tiled(
    a_ptr, b_ptr, c_ptr,
    M, N, K,
    stride_am, stride_ak,
    stride_bk, stride_bn,
    stride_cm, stride_cn,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    rk = tl.arange(0, BLOCK_K)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        k_offs = k0 + rk
        a = tl.load(a_ptr + rm[:, None] * stride_am + k_offs[None, :] * stride_ak,
                    mask=(rm[:, None] < M) & (k_offs[None, :] < K), other=0.0)
        b = tl.load(b_ptr + k_offs[:, None] * stride_bk + rn[None, :] * stride_bn,
                    mask=(k_offs[:, None] < K) & (rn[None, :] < N), other=0.0)
        acc += tl.dot(a, b)
    tl.store(c_ptr + rm[:, None] * stride_cm + rn[None, :] * stride_cn,
             acc, mask=(rm[:, None] < M) & (rn[None, :] < N))


def _clear_jit_cache(fn) -> None:
    if hasattr(fn, "device_caches"):
        fn.device_caches.clear()
    if hasattr(fn, "cache"):
        fn.cache.clear()


def _with_fresh_triton_cache(fn_to_clear, action: Callable[[], Any]) -> Tuple[float, Any]:
    with tempfile.TemporaryDirectory(prefix="kg_lazy_miss_") as td:
        old = os.environ.get("TRITON_CACHE_DIR")
        old_knob = triton.knobs.cache.dir if (hasattr(triton, "knobs") and hasattr(triton.knobs, "cache")) else None
        os.environ["TRITON_CACHE_DIR"] = td
        if hasattr(triton, "knobs") and hasattr(triton.knobs, "cache"):
            triton.knobs.cache.dir = td
        _clear_jit_cache(fn_to_clear)
        try:
            t0 = time.perf_counter()
            out = action()
            torch.cuda.synchronize()
            return (time.perf_counter() - t0) * 1000.0, out
        finally:
            if old is None:
                os.environ.pop("TRITON_CACHE_DIR", None)
            else:
                os.environ["TRITON_CACHE_DIR"] = old
            if old_knob is not None and hasattr(triton, "knobs") and hasattr(triton.knobs, "cache"):
                triton.knobs.cache.dir = old_knob


def _snapshot_guard_stats(guard: TritonKernelGuard) -> Dict[str, int]:
    return dict(guard.dispatch_stats())


def _delta_stats(pre: Dict[str, int], post: Dict[str, int]) -> Dict[str, int]:
    return {k: max(0, int(post.get(k, 0)) - int(pre.get(k, 0))) for k in post}


def main():
    parser = argparse.ArgumentParser(description="Stage-1 Lazy Compilation: Nominal vs Prime-Perturbed & OOB Fallback Latency")
    parser.add_argument("--require-locked-clocks", action="store_true")
    parser.add_argument("--out", default="/workspace/KernelGuard/results/eval_lazy_prime_miss.json")
    args = parser.parse_args()

    gpu_telem = query_verified_gpu_clock_telemetry(0)
    clocks_locked = require_locked_clocks_or_raise(gpu_telem, args.require_locked_clocks, "Lazy Prime Miss")
    print(
        f"[Lazy Prime Miss] GPU={gpu_telem.get('gpu_name')} sm={gpu_telem.get('sm_clock_mhz')}MHz "
        f"clocks_locked={clocks_locked} mode={gpu_telem.get('clock_mode')}",
        flush=True,
    )

    arena = VmmSandboxArena(device_id=0, enable_handle_caching=True, prewarm_granules=64)
    guard_eager = TritonKernelGuard(
        arena, options=PtxRewriteOptions(enable_sace=True, abi_mode="const_symbol", entry_emit_mode="eager")
    )
    guard_lazy = TritonKernelGuard(
        arena, options=PtxRewriteOptions(enable_sace=True, abi_mode="const_symbol", entry_emit_mode="fast_only")
    )

    # Warm up Triton LLVM compiler once so first benchmarked kernel doesn't include one-time JIT init
    @triton.jit
    def _warm(p, BLOCK: tl.constexpr):
        tl.store(p + tl.arange(0, BLOCK), 0.0)
    wt = torch.zeros((64,), dtype=torch.float32, device="cuda")
    _warm[(1,)](wt, BLOCK=64)
    torch.cuda.synchronize()
    del wt

    # Build 8 workloads, each providing (name, jit_fn, kw, setup_fn -> {nominal, prime, oob})
    def _mk_vec_add():
        arena.free_all()
        N_nom, N_prime = 1024 * 1024, 100003  # aligned multiple of 1024 vs prime
        xn = arena.from_tensor(torch.randn(N_nom, dtype=torch.float32, device="cuda"))
        yn = arena.from_tensor(torch.randn(N_nom, dtype=torch.float32, device="cuda"))
        on = arena.zeros((N_nom,), dtype=torch.float32)
        xp = arena.from_tensor(torch.randn(N_prime, dtype=torch.float32, device="cuda"))
        yp = arena.from_tensor(torch.randn(N_prime, dtype=torch.float32, device="cuda"))
        op = arena.zeros((N_prime,), dtype=torch.float32)
        return {
            "nominal": ((triton.cdiv(N_nom, 1024),), (xn, yn, on, N_nom)),
            "prime": ((triton.cdiv(N_prime, 1024),), (xp, yp, op, N_prime)),
            # Forced OOB boundary violation: logical n_elements > allocated buffer length
            "oob": ((triton.cdiv(N_nom + 2048, 1024),), (xn, yn, on, N_nom + 2048)),
        }

    def _mk_silu_mul():
        return _mk_vec_add()

    def _mk_seeded_dropout():
        arena.free_all()
        N_nom, N_prime = 1024 * 1024, 100003
        xn = arena.from_tensor(torch.randn(N_nom, dtype=torch.float32, device="cuda"))
        on = arena.zeros((N_nom,), dtype=torch.float32)
        xp = arena.from_tensor(torch.randn(N_prime, dtype=torch.float32, device="cuda"))
        op = arena.zeros((N_prime,), dtype=torch.float32)
        return {
            "nominal": ((triton.cdiv(N_nom, 1024),), (xn, on, N_nom, 0.5, 123)),
            "prime": ((triton.cdiv(N_prime, 1024),), (xp, op, N_prime, 0.5, 123)),
            "oob": ((triton.cdiv(N_nom + 2048, 1024),), (xn, on, N_nom + 2048, 0.5, 123)),
        }

    def _mk_masked_add():
        from kernelguard import _kernelguard_cpp as _cpp
        arena.free_all()
        N_nom, N_prime = 1024 * 1024, 100003
        gn = arena.from_tensor(torch.randn(N_nom, dtype=torch.float32, device="cuda"), perms=_cpp.KG_PERM_RW)
        pn = arena.from_tensor(torch.randn(N_nom, dtype=torch.float32, device="cuda"))
        mn = arena.from_tensor(torch.randint(0, 2, (N_nom,), dtype=torch.int32, device="cuda"))
        gp = arena.from_tensor(torch.randn(N_prime, dtype=torch.float32, device="cuda"), perms=_cpp.KG_PERM_RW)
        pp = arena.from_tensor(torch.randn(N_prime, dtype=torch.float32, device="cuda"))
        mp_t = arena.from_tensor(torch.randint(0, 2, (N_prime,), dtype=torch.int32, device="cuda"))
        return {
            "nominal": ((triton.cdiv(N_nom, 1024),), (gn, pn, mn, N_nom, 0.5)),
            "prime": ((triton.cdiv(N_prime, 1024),), (gp, pp, mp_t, N_prime, 0.5)),
            "oob": ((triton.cdiv(N_nom + 2048, 1024),), (gn, pn, mn, N_nom + 2048, 0.5)),
        }

    def _mk_softmax():
        arena.free_all()
        Rn, Cn = 2048, 1024
        Rp, Cp = 257, 769  # prime rows & cols (< BLOCK=1024)
        xn = arena.from_tensor(torch.randn((Rn, Cn), dtype=torch.float32, device="cuda"))
        on = arena.zeros((Rn, Cn), dtype=torch.float32)
        xp = arena.from_tensor(torch.randn((Rp, Cp), dtype=torch.float32, device="cuda"))
        op = arena.zeros((Rp, Cp), dtype=torch.float32)
        return {
            "nominal": ((Rn,), (xn, on, Cn, Cn, Cn)),
            "prime": ((Rp,), (xp, op, Cp, Cp, Cp)),
            "oob": ((Rn + 16,), (xn, on, Cn, Cn, Cn)),
        }

    def _mk_rmsnorm():
        arena.free_all()
        Rn, Cn = 2048, 1024
        Rp, Cp = 257, 769
        xn = arena.from_tensor(torch.randn((Rn, Cn), dtype=torch.float32, device="cuda"))
        wn = arena.from_tensor(torch.ones((Cn,), dtype=torch.float32, device="cuda"))
        on = arena.zeros((Rn, Cn), dtype=torch.float32)
        xp = arena.from_tensor(torch.randn((Rp, Cp), dtype=torch.float32, device="cuda"))
        wp = arena.from_tensor(torch.ones((Cp,), dtype=torch.float32, device="cuda"))
        op = arena.zeros((Rp, Cp), dtype=torch.float32)
        return {
            "nominal": ((Rn,), (xn, wn, on, Cn, Cn, 1e-5)),
            "prime": ((Rp,), (xp, wp, op, Cp, Cp, 1e-5)),
            "oob": ((Rn + 16,), (xn, wn, on, Cn, Cn, 1e-5)),
        }

    def _mk_gather():
        arena.free_all()
        N_nom, N_prime = 512 * 1024, 100003
        tbl = arena.from_tensor(torch.randn(65536, dtype=torch.float32, device="cuda"))
        idx_n = arena.from_tensor(torch.randint(0, 65536, (N_nom,), dtype=torch.int32, device="cuda"))
        on = arena.zeros((N_nom,), dtype=torch.float32)
        idx_p = arena.from_tensor(torch.randint(0, 65536, (N_prime,), dtype=torch.int32, device="cuda"))
        op = arena.zeros((N_prime,), dtype=torch.float32)
        # OOB gather: out-of-range table index (70000 >= 65536)
        idx_oob = arena.from_tensor(torch.full((N_nom,), 70000, dtype=torch.int32, device="cuda"))
        return {
            "nominal": ((triton.cdiv(N_nom, 1024),), (tbl, idx_n, on, N_nom)),
            "prime": ((triton.cdiv(N_prime, 1024),), (tbl, idx_p, op, N_prime)),
            "oob": ((triton.cdiv(N_nom, 1024),), (tbl, idx_oob, on, N_nom)),
        }

    def _mk_matmul():
        arena.free_all()
        Mn, Nn, Kn = 1024, 1024, 1024
        Mp, Np, Kp = 509, 521, 503  # prime M, N, K!
        an = arena.from_tensor(torch.randn((Mn, Kn), dtype=torch.float16, device="cuda"))
        bn = arena.from_tensor(torch.randn((Kn, Nn), dtype=torch.float16, device="cuda"))
        cn = arena.zeros((Mn, Nn), dtype=torch.float32)
        ap = arena.from_tensor(torch.randn((Mp, Kp), dtype=torch.float16, device="cuda"))
        bp = arena.from_tensor(torch.randn((Kp, Np), dtype=torch.float16, device="cuda"))
        cp = arena.zeros((Mp, Np), dtype=torch.float32)
        return {
            "nominal": ((triton.cdiv(Mn, 64), triton.cdiv(Nn, 64)), (an, bn, cn, Mn, Nn, Kn, Kn, 1, Nn, 1, Nn, 1)),
            "prime": ((triton.cdiv(Mp, 64), triton.cdiv(Np, 64)), (ap, bp, cp, Mp, Np, Kp, Kp, 1, Np, 1, Np, 1)),
            "oob": ((triton.cdiv(Mn + 64, 64), triton.cdiv(Nn, 64)), (an, bn, cn, Mn + 64, Nn, Kn, Kn, 1, Nn, 1, Nn, 1)),
        }

    specs = [
        ("vec_add", _k_vec_add, {"BLOCK": 1024}, _mk_vec_add),
        ("fused_silu_mul", _k_silu_mul, {"BLOCK": 1024}, _mk_silu_mul),
        ("seeded_dropout", _k_seeded_dropout, {"BLOCK": 1024}, _mk_seeded_dropout),
        ("masked_add", _k_masked_add, {"BLOCK": 1024}, _mk_masked_add),
        ("softmax_row", _k_softmax_row, {"BLOCK": 1024}, _mk_softmax),
        ("rmsnorm_row", _k_rmsnorm_row, {"BLOCK": 1024}, _mk_rmsnorm),
        ("gather_1d_indirect", _k_gather_1d, {"BLOCK": 1024}, _mk_gather),
        ("matmul_tiled", _k_matmul_tiled, {"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 32}, _mk_matmul),
    ]

    rows: List[Dict[str, Any]] = []
    for name, jit_fn, kw, setup_fn in specs:
        cases = setup_fn()
        g_nom, a_nom = cases["nominal"]
        g_pri, a_pri = cases["prime"]
        g_oob, a_oob = cases["oob"]

        # 1) Measure Cold Eager compile (median of 3 runs)
        eager_cold_samples = []
        for _ in range(3):
            guard_eager._cpp_rt.clear_cache()
            ms_e, (rep_e, _, _) = _with_fresh_triton_cache(
                jit_fn, lambda: guard_eager.run_triton_kernel(jit_fn, g_nom, *a_nom, lock_ref=False, **kw)
            )
            assert rep_e.is_clean, f"{name} Eager nominal fault: {rep_e}"
            eager_cold_samples.append(ms_e)
        eager_cold_ms = float(np.median(eager_cold_samples))
        sace_ratio = float(guard_eager.last_rewrite_stats.get("elimination_ratio", 0.0))

        # 2) Fresh Stage-1 Lazy compile on nominal shape (keep cache alive for prime & OOB probes!)
        guard_lazy._cpp_rt.clear_cache()
        guard_lazy.reset_dispatch_stats()
        d_nom0 = _snapshot_guard_stats(guard_lazy)
        with tempfile.TemporaryDirectory(prefix=f"kg_lz_live_{name}_") as td_live:
            old_env = os.environ.get("TRITON_CACHE_DIR")
            old_knob = triton.knobs.cache.dir if (hasattr(triton, "knobs") and hasattr(triton.knobs, "cache")) else None
            os.environ["TRITON_CACHE_DIR"] = td_live
            if hasattr(triton, "knobs") and hasattr(triton.knobs, "cache"):
                triton.knobs.cache.dir = td_live
            _clear_jit_cache(jit_fn)
            try:
                t_l0 = time.perf_counter()
                rep_nom, nom_gpu_ms, _ = guard_lazy.run_triton_kernel(jit_fn, g_nom, *a_nom, lock_ref=False, **kw)
                torch.cuda.synchronize()
                lazy_stage1_ms = (time.perf_counter() - t_l0) * 1000.0
                assert rep_nom.is_clean, f"{name} Lazy nominal fault: {rep_nom}"
                nom_delta = _delta_stats(d_nom0, _snapshot_guard_stats(guard_lazy))
                nom_fast_delta = nom_delta["lazy_fast_compiles"]
                nom_wd_delta = nom_delta["lazy_wd_compiles"]
                nom_chk_delta = nom_delta["lazy_checked_compiles"]

                # Warm nominal launch baseline wall time (ms)
                t_wn0 = time.perf_counter()
                rep_wn, _, _ = guard_lazy.run_triton_kernel(jit_fn, g_nom, *a_nom, lock_ref=False, **kw)
                torch.cuda.synchronize()
                warm_nom_wall_ms = (time.perf_counter() - t_wn0) * 1000.0
                assert rep_wn.is_clean

                # 3) Prime-perturbed in-bounds launch (same compiled kernel or new Triton specialization!)
                d_pri0 = _snapshot_guard_stats(guard_lazy)
                t_p0 = time.perf_counter()
                rep_pri, pri_gpu_ms, _ = guard_lazy.run_triton_kernel(jit_fn, g_pri, *a_pri, lock_ref=False, **kw)
                torch.cuda.synchronize()
                prime_first_wall_ms = (time.perf_counter() - t_p0) * 1000.0
                assert rep_pri.is_clean, f"{name} Lazy prime-perturbed fault: {rep_pri}"
                pri_delta = _delta_stats(d_pri0, _snapshot_guard_stats(guard_lazy))
                pri_fast_delta = pri_delta["lazy_fast_compiles"]
                pri_wd_delta = pri_delta["lazy_wd_compiles"]
                pri_chk_delta = pri_delta["lazy_checked_compiles"]
                prime_triggered_fallback = bool(
                    pri_delta["lazy_fallback_compile_count"] > 0
                    or pri_delta["precondition_miss_count"] > 0
                    or pri_delta["dispatch_checked_count"] > 0
                )

                # Warm prime launch wall time (after any first-call fallback/specialization is cached)
                t_wp0 = time.perf_counter()
                rep_wp, _, _ = guard_lazy.run_triton_kernel(jit_fn, g_pri, *a_pri, lock_ref=False, **kw)
                torch.cuda.synchronize()
                prime_warm_wall_ms = (time.perf_counter() - t_wp0) * 1000.0
                assert rep_wp.is_clean

                # 4) Forced OOB / precondition-violation launch on the nominal compiled specialization!
                d_oob0 = _snapshot_guard_stats(guard_lazy)
                t_o0 = time.perf_counter()
                rep_oob, oob_gpu_ms, _ = guard_lazy.run_triton_kernel(jit_fn, g_oob, *a_oob, lock_ref=False, **kw)
                torch.cuda.synchronize()
                oob_first_wall_ms = (time.perf_counter() - t_o0) * 1000.0
                oob_delta = _delta_stats(d_oob0, _snapshot_guard_stats(guard_lazy))
                oob_fast_delta = oob_delta["lazy_fast_compiles"]
                oob_wd_delta = oob_delta["lazy_wd_compiles"]
                oob_chk_delta = oob_delta["lazy_checked_compiles"]

                # Second OOB launch (measures cached fallback latency vs first-miss on-demand compile!)
                t_o2 = time.perf_counter()
                rep_oob2, _, _ = guard_lazy.run_triton_kernel(jit_fn, g_oob, *a_oob, lock_ref=False, **kw)
                torch.cuda.synchronize()
                oob_cached_wall_ms = (time.perf_counter() - t_o2) * 1000.0
                assert rep_oob.context_alive and rep_oob2.context_alive, f"{name} OOB killed CUDA context!"
                oob_caught = (not rep_oob.is_clean)
            finally:
                if old_env is None:
                    os.environ.pop("TRITON_CACHE_DIR", None)
                else:
                    os.environ["TRITON_CACHE_DIR"] = old_env
                if old_knob is not None and hasattr(triton, "knobs") and hasattr(triton.knobs, "cache"):
                    triton.knobs.cache.dir = old_knob

        fallback_compile_ms = max(0.0, oob_first_wall_ms - oob_cached_wall_ms) if (oob_chk_delta > 0 or oob_delta["lazy_fallback_compile_count"] > 0) else (
            max(0.0, prime_first_wall_ms - prime_warm_wall_ms) if (pri_chk_delta > 0 or pri_delta["lazy_fallback_compile_count"] > 0) else 0.0
        )
        row = {
            "kernel": name,
            "sace_elim_ratio": round(sace_ratio, 4),
            "eager_cold_ms": round(eager_cold_ms, 2),
            "lazy_stage1_cold_ms": round(lazy_stage1_ms, 2),
            "lazy_vs_eager_cold_speedup_x": round(eager_cold_ms / max(lazy_stage1_ms, 0.01), 2),
            "nominal_warm_wall_ms": round(warm_nom_wall_ms, 3),
            "nominal_lazy_deltas": {"fast": nom_fast_delta, "wd": nom_wd_delta, "checked": nom_chk_delta},
            "nominal_dispatch_stats": nom_delta,
            "nominal_precond_missed": bool(nom_delta["precondition_miss_count"] > 0 or nom_delta["lazy_fallback_compile_count"] > 0),
            "prime_first_wall_ms": round(prime_first_wall_ms, 2),
            "prime_warm_wall_ms": round(prime_warm_wall_ms, 3),
            "prime_lazy_deltas": {"fast": pri_fast_delta, "wd": pri_wd_delta, "checked": pri_chk_delta},
            "prime_dispatch_stats": pri_delta,
            "prime_triggered_fallback": prime_triggered_fallback,
            "oob_first_wall_ms": round(oob_first_wall_ms, 2),
            "oob_cached_wall_ms": round(oob_cached_wall_ms, 3),
            "oob_lazy_deltas": {"fast": oob_fast_delta, "wd": oob_wd_delta, "checked": oob_chk_delta},
            "oob_dispatch_stats": oob_delta,
            "on_demand_fallback_compile_ms": round(fallback_compile_ms, 2),
            "oob_fault_caught": oob_caught,
            "oob_fault_names": list(rep_oob.fault_names),
            "oob_context_alive": bool(rep_oob.context_alive),
        }
        rows.append(row)
        print(
            f"  [{name:20s}] SACE={sace_ratio*100:5.1f}% | Eager={eager_cold_ms:6.1f}ms LazyS1={lazy_stage1_ms:6.1f}ms "
            f"({row['lazy_vs_eager_cold_speedup_x']:.2f}x) | nom_miss={row['nominal_precond_missed']} "
            f"prime_fb={prime_triggered_fallback} (pri_1st={prime_first_wall_ms:.1f}ms) | "
            f"oob_fb_compile={fallback_compile_ms:.1f}ms caught={oob_caught} {rep_oob.fault_names}",
            flush=True,
        )

    arena.free_all()
    n_k = len(rows)
    nom_misses = sum(1 for r in rows if r["nominal_precond_missed"])
    pri_misses = sum(1 for r in rows if r["prime_triggered_fallback"])
    oob_caught_cnt = sum(1 for r in rows if r["oob_fault_caught"])
    fb_ms = [r["on_demand_fallback_compile_ms"] for r in rows if r["on_demand_fallback_compile_ms"] > 0.0]
    eager_ms_list = [r["eager_cold_ms"] for r in rows]
    lazy_ms_list = [r["lazy_stage1_cold_ms"] for r in rows]

    summary = {
        "num_kernels": n_k,
        "nominal_precond_miss_count": nom_misses,
        "nominal_precond_miss_rate_pct": round(100.0 * nom_misses / max(n_k, 1), 2),
        "prime_perturbed_fallback_count": pri_misses,
        "prime_perturbed_fallback_rate_pct": round(100.0 * pri_misses / max(n_k, 1), 2),
        "oob_fault_caught_count": oob_caught_cnt,
        "oob_containment_rate_pct": round(100.0 * oob_caught_cnt / max(n_k, 1), 2),
        "median_eager_cold_ms": round(float(np.median(eager_ms_list)), 2),
        "median_lazy_stage1_cold_ms": round(float(np.median(lazy_ms_list)), 2),
        "median_lazy_vs_eager_hit_speedup_x": round(
            float(np.median([r["lazy_vs_eager_cold_speedup_x"] for r in rows])), 2
        ),
        "on_demand_fallback_samples": len(fb_ms),
        "median_on_demand_fallback_compile_ms": round(float(np.median(fb_ms)), 2) if fb_ms else 0.0,
        "p90_on_demand_fallback_compile_ms": round(float(np.percentile(fb_ms, 90)), 2) if fb_ms else 0.0,
        "max_on_demand_fallback_compile_ms": round(float(np.max(fb_ms)), 2) if fb_ms else 0.0,
    }
    report = {
        "clocks_locked": clocks_locked,
        "gpu_telemetry": gpu_telem,
        "summary": summary,
        "per_kernel": rows,
    }
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2))
    print("\n=== Stage-1 Lazy Prime-Perturbed & Fallback Summary ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
