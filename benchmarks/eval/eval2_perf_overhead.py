"""Evaluation 2: Clean Kernel Runtime & Compile Overhead on Tier 4 (18 CUDA + 12 Triton Kernels).

Measures:
  - Naked-InProc vs KernelGuard-NoStatic vs KernelGuard-WriteOnly vs KernelGuard-Full
  - Geometric mean latency overhead (target: CUDA < 3.5%, Triton < 2.5%)
  - PTX rewrite compile time (target: < 5 ms)
  - SACE static check elimination ratio
"""

import argparse
import json
import os
import tempfile
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

from kernelguard import CudaKernelSandbox, TritonKernelGuard, VmmSandboxArena
from kernelguard.ptx_engine import PtxRewriteOptions
from kernelguard import _kernelguard_cpp as _cpp
from benchmarks.eval._clock_check import query_verified_gpu_clock_telemetry as query_gpu_clock_telemetry
from benchmarks.tier4_perf_suite.suite import build_cuda_tier4_kernels, build_triton_tier4_kernels


def geomean(vals: List[float]) -> float:
    arr = np.array([max(v, 1e-9) for v in vals], dtype=np.float64)
    return float(np.exp(np.mean(np.log(arr))))


def stabilize_gpu_clocks(ms: float = 500.0):
    """Spin a small GEMM for ~500ms so A100 boosts to steady 1410 MHz before unbiased A/B timing."""
    a = torch.randn(2048, 2048, dtype=torch.float16, device="cuda")
    b = torch.randn(2048, 2048, dtype=torch.float16, device="cuda")
    t0 = time.perf_counter()
    while (time.perf_counter() - t0) * 1000.0 < ms:
        _ = a @ b
    torch.cuda.synchronize()


def benchmark_cuda_tier4(warmup: int = 15, iters: int = 80) -> List[Dict]:
    stabilize_gpu_clocks(500.0)
    arena = VmmSandboxArena(device_id=0, enable_handle_caching=True, prewarm_granules=64)
    sb = CudaKernelSandbox(arena=arena)
    kernels = build_cuda_tier4_kernels()
    results = []

    print(f"[Eval-2 CUDA] Benchmarking {len(kernels)} industrial CUDA C++ kernels...")
    for spec in kernels:
        arena.free_all()
        ro_tensors, out_shapes, grid, block, smem = spec.make_inputs("cuda")
        v_inputs = [arena.from_tensor(t, _cpp.KG_PERM_READ, f"in_{i}") for i, t in enumerate(ro_tensors)]
        v_outputs = [arena.zeros(sh, torch.float32, _cpp.KG_PERM_RW, f"out_{i}") for i, sh in enumerate(out_shapes)]
        scalars = spec.scalar_args_fn()
        args = v_inputs + v_outputs + scalars

        # Compile 4 variants
        k_naked = sb.compile_cuda(spec.cuda_src, entry_name=spec.entry_name, bypass_rewrite=True)
        k_nostat = sb.compile_cuda(
            spec.cuda_src, entry_name=spec.entry_name,
            options=PtxRewriteOptions(enable_sace=False, enable_uniform_hoisting=False, enable_static_barrier_proof=False),
        )
        k_wo = sb.compile_cuda(
            spec.cuda_src, entry_name=spec.entry_name,
            options=PtxRewriteOptions(enable_sace=True, write_only_sfi=True),
        )
        k_full = sb.compile_cuda(
            spec.cuda_src, entry_name=spec.entry_name,
            options=PtxRewriteOptions(enable_sace=True, enable_uniform_hoisting=True, enable_static_barrier_proof=True),
        )

        # Verify bit/numerical accuracy vs naked across ALL modes (nostat, wo, full)
        sb.launch(k_naked, grid, block, args, shared_mem_bytes=smem, lock_ref=False)
        ref_out = [o.tensor.clone() for o in v_outputs]
        for mode_tag, k_var in (("nostat", k_nostat), ("wo", k_wo), ("full", k_full)):
            for o in v_outputs:
                o.tensor.zero_()
            res_chk = sb.launch(k_var, grid, block, args, shared_mem_bytes=smem, lock_ref=False)
            assert res_chk.report.is_clean, f"{spec.name} [{mode_tag}] triggered unexpected fault: {res_chk.report}"
            for ro, ko in zip(ref_out, v_outputs):
                assert torch.allclose(ro, ko.tensor, atol=1e-3, rtol=1e-3), (
                    f"{spec.name} [{mode_tag}] numerical mismatch!"
                )

        # Interleaved ABBA A/B timing across 4 rounds AFTER a post-compile clock boost (prevents DVFS drift)
        stabilize_gpu_clocks(200.0)
        for k in (k_naked, k_nostat, k_wo, k_full):
            for _ in range(warmup):
                r_w = sb.launch(k, grid, block, args, shared_mem_bytes=smem, lock_ref=False)
                if k is not k_naked:
                    assert r_w.report.is_clean, f"{spec.name} warmup fault: {r_w.report}"
        buckets = {"naked": [], "nostat": [], "wo": [], "full": []}
        e2e_buckets = {"naked": [], "full": []}
        per_round = max(15, iters // 4)
        arms_fwd = (("naked", k_naked), ("full", k_full), ("wo", k_wo), ("nostat", k_nostat))
        arms_rev = tuple(reversed(arms_fwd))
        for r_idx in range(4):
            for tag, k in (arms_fwd if r_idx % 2 == 0 else arms_rev):
                for _ in range(per_round):
                    res_t = sb.launch(k, grid, block, args, shared_mem_bytes=smem, lock_ref=False)
                    if tag != "naked":
                        assert res_t.report.is_clean, f"{spec.name} [{tag}] timed fault: {res_t.report}"
                    buckets[tag].append(res_t.kernel_ms)
                    if tag in e2e_buckets:
                        e2e_buckets[tag].append(res_t.total_wall_ms)

        t_naked = float(np.median(buckets["naked"]))
        t_nostat = float(np.median(buckets["nostat"]))
        t_wo = float(np.median(buckets["wo"]))
        t_full = float(np.median(buckets["full"]))
        e2e_naked = float(np.median(e2e_buckets["naked"]))
        e2e_full = float(np.median(e2e_buckets["full"]))
        naked_host_sync_us = (e2e_naked - t_naked) * 1000.0
        kg_host_sync_audit_us = (e2e_full - t_full) * 1000.0
        pure_host_delta_us = kg_host_sync_audit_us - naked_host_sync_us
        e2e_total_delta_us = (e2e_full - e2e_naked) * 1000.0

        rec = {
            "name": spec.name,
            "lang": "cuda",
            "category": spec.category,
            "naked_ms": round(t_naked, 5),
            "kg_nostatic_ms": round(t_nostat, 5),
            "kg_writeonly_ms": round(t_wo, 5),
            "kg_full_ms": round(t_full, 5),
            "nostatic_ratio": round(t_nostat / t_naked, 5),
            "writeonly_ratio": round(t_wo / t_naked, 5),
            "full_ratio": round(t_full / t_naked, 5),
            "nostatic_overhead_pct": round((t_nostat / t_naked - 1.0) * 100.0, 2),
            "writeonly_overhead_pct": round((t_wo / t_naked - 1.0) * 100.0, 2),
            "full_overhead_pct": round((t_full / t_naked - 1.0) * 100.0, 2),
            "naked_e2e_ms": round(e2e_naked, 5),
            "kg_full_e2e_ms": round(e2e_full, 5),
            "e2e_ratio": round(e2e_full / max(e2e_naked, 1e-6), 5),
            "e2e_overhead_pct": round((e2e_full / max(e2e_naked, 1e-6) - 1.0) * 100.0, 2),
            "e2e_total_delta_us": round(e2e_total_delta_us, 2),
            "naked_host_sync_us": round(naked_host_sync_us, 2),
            "kg_host_sync_audit_us": round(kg_host_sync_audit_us, 2),
            "e2e_host_delta_us": round(pure_host_delta_us, 2),
            "rewrite_ms": k_full.rewrite_stats["total_ms"],
            "sace_elim_ratio": k_full.rewrite_stats["elimination_ratio"],
            "uniform_barriers_kept": k_full.rewrite_stats["uniform_barriers_kept"],
            "soft_barriers_rewritten": k_full.rewrite_stats["soft_barriers_rewritten"],
            "total_mem_ops": k_full.rewrite_stats["total_global_mem_ops"] + k_full.rewrite_stats["total_shared_mem_ops"],
        }
        results.append(rec)
        print(f"  {spec.name:28s} | naked={t_naked:.4f}ms | full={rec['full_overhead_pct']:+6.2f}% | "
              f"e2e={rec['e2e_overhead_pct']:+6.2f}% (host={rec['e2e_host_delta_us']:+5.1f}us) | "
              f"nostat={rec['nostatic_overhead_pct']:+6.2f}% | elim={rec['sace_elim_ratio']*100:5.1f}% | "
              f"rewrite={rec['rewrite_ms']:.2f}ms")

    arena.free_all()
    return results


def benchmark_triton_tier4(warmup: int = 30, iters: int = 100) -> List[Dict]:
    stabilize_gpu_clocks(400.0)
    arena = VmmSandboxArena(device_id=0, enable_handle_caching=True, prewarm_granules=64)
    specs = build_triton_tier4_kernels()
    results = []

    print(f"[Eval-2 Triton] Benchmarking {len(specs)} industrial Triton kernels...")
    for name, cat, jit_fn, make_spec in specs:
        arena.free_all()
        args, grid, kwargs = make_spec(arena)
        raw_args = [a.tensor if hasattr(a, "tensor") else a for a in args]

        # Compile BOTH Naked and KernelGuard Triton variants upfront, then interleave A/B timing rounds
        # (eliminates A100 DVFS clock drift between separate sequential blocks and prevents stale dctx timers!)
        import triton
        def _snapshot_cache(fn):
            dc = dict(fn.device_caches) if hasattr(fn, "device_caches") else None
            c = dict(fn.cache) if hasattr(fn, "cache") else None
            return dc, c

        def _restore_cache(fn, snap):
            dc, c = snap
            if dc is not None and hasattr(fn, "device_caches"):
                fn.device_caches.clear()
                fn.device_caches.update(dc)
            if c is not None and hasattr(fn, "cache"):
                fn.cache.clear()
                fn.cache.update(c)

        with tempfile.TemporaryDirectory(prefix="kg_triton_naked_") as td_naked, \
             tempfile.TemporaryDirectory(prefix="kg_triton_kg_") as td_kg:
            rw_vts = [
                a for a in args
                if hasattr(a, "tensor") and hasattr(a, "alloc") and (int(a.alloc.perms) & int(_cpp.KG_PERM_WRITE))
            ]
            init_rw_snaps = [v.tensor.clone() for v in rw_vts]

            # 1) Compile Naked Triton into td_naked & capture reference outputs + unified C++ Naked launcher
            os.environ["TRITON_CACHE_DIR"] = td_naked
            if hasattr(triton, "knobs") and hasattr(triton.knobs, "cache"):
                triton.knobs.cache.dir = td_naked
            if hasattr(jit_fn, "device_caches"):
                jit_fn.device_caches.clear()
            if hasattr(jit_fn, "cache"):
                jit_fn.cache.clear()
            g3 = (
                int(grid[0]),
                int(grid[1]) if len(grid) > 1 else 1,
                int(grid[2]) if len(grid) > 2 else 1,
            )
            naked_cpp_guard = TritonKernelGuard(arena, bypass_rewrite=True)
            rep_nc, _, _ = naked_cpp_guard.run_triton_kernel(jit_fn, grid, *args, lock_ref=False, **kwargs)
            assert rep_nc.context_alive, f"Triton {name} unified C++ naked launch failed!"
            torch.cuda.synchronize()
            ref_rw_outs = [v.tensor.clone() for v in rw_vts]
            snap_naked = _snapshot_cache(jit_fn)

            compiled_naked = jit_fn.warmup(*raw_args, grid=g3, **kwargs)
            if hasattr(compiled_naked, "_init_handles"):
                compiled_naked._init_handles()
            ck_arg_names = list(getattr(jit_fn, "arg_names", ()))
            ck_all_args = list(raw_args) + [
                kwargs[an] for an in ck_arg_names[len(raw_args):] if an in kwargs
            ]
            cur_stream = int(torch.cuda.current_stream().cuda_stream)
            ck_launch_md = compiled_naked.launch_metadata(g3, cur_stream, *ck_all_args)
            ck_fn_handle = compiled_naked.function
            ck_packed_md = compiled_naked.packed_metadata

            # Verify direct `compiled_naked.run(...)` reproduces identical outputs vs unified C++ naked
            for v, orig in zip(rw_vts, init_rw_snaps):
                v.tensor.copy_(orig)
            torch.cuda.synchronize()
            compiled_naked.run(
                g3[0], g3[1], g3[2], cur_stream, ck_fn_handle, ck_packed_md, ck_launch_md, None, None, *ck_all_args
            )
            torch.cuda.synchronize()
            for ro, v in zip(ref_rw_outs, rw_vts):
                assert torch.allclose(ro.float(), v.tensor.float(), atol=1e-2, rtol=1e-2), (
                    f"Triton {name} direct compiled_naked.run output mismatch!"
                )

            # Restore RW buffers before KG-Full verification
            for v, orig in zip(rw_vts, init_rw_snaps):
                v.tensor.copy_(orig)
            torch.cuda.synchronize()

            # 2) Compile KernelGuard-Full Triton into td_kg & verify is_clean + numerical allclose
            os.environ["TRITON_CACHE_DIR"] = td_kg
            if hasattr(triton, "knobs") and hasattr(triton.knobs, "cache"):
                triton.knobs.cache.dir = td_kg
            if hasattr(jit_fn, "device_caches"):
                jit_fn.device_caches.clear()
            if hasattr(jit_fn, "cache"):
                jit_fn.cache.clear()
            guard = TritonKernelGuard(arena, PtxRewriteOptions(enable_sace=True, abi_mode="const_symbol"))
            rep, _, rw_stats = guard.run_triton_kernel(jit_fn, grid, *args, lock_ref=False, **kwargs)
            assert rep.is_clean, f"Triton {name} unexpected fault: {rep}"
            for ro, v in zip(ref_rw_outs, rw_vts):
                assert torch.allclose(ro.float(), v.tensor.float(), atol=1e-2, rtol=1e-2), (
                    f"Triton {name} numerical mismatch vs naked!"
                )
            snap_kg = _snapshot_cache(jit_fn)

            # 3) Boost GPU clocks to steady 1410 MHz AFTER both compilations complete
            stabilize_gpu_clocks(200.0)
            # Refresh dctx with generous 10s wall budget before steady-state GPU-only timing rounds
            _restore_cache(jit_fn, snap_kg)
            rep_ref, _, _ = guard.run_triton_kernel(
                jit_fn, grid, *args, lock_ref=False, cycle_budget=10_000_000_000, **kwargs
            )
            assert rep_ref.is_clean, f"Triton {name} refresh fault: {rep_ref}"
            for _ in range(warmup):
                jit_fn[grid](*raw_args, **kwargs)
            _restore_cache(jit_fn, snap_naked)
            for _ in range(warmup):
                jit_fn[grid](*raw_args, **kwargs)
                compiled_naked.run(
                    g3[0], g3[1], g3[2], cur_stream, ck_fn_handle, ck_packed_md, ck_launch_md, None, None, *ck_all_args
                )
            torch.cuda.synchronize()

            # 4) Counterbalanced 4-round ABBA GPU-only timing (using GPU stream prefill `_sleep` so CPU
            #    Python dispatch latency of `jit_fn[grid]` is hidden behind the stream barrier and
            #    CUDA events bracket pure back-to-back GPU execution, matching `triton.testing.do_bench`)
            ts_naked, ts_kg = [], []
            per_round = max(20, iters // 4)
            for r_idx in range(4):
                gpu_order = ("naked", "kg") if r_idx % 2 == 0 else ("kg", "naked")
                for arm in gpu_order:
                    _restore_cache(jit_fn, snap_naked if arm == "naked" else snap_kg)
                    dst_bucket = ts_naked if arm == "naked" else ts_kg
                    for _ in range(per_round):
                        torch.cuda._sleep(3_000_000)
                        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                        e0.record()
                        jit_fn[grid](*raw_args, **kwargs)
                        e1.record()
                        torch.cuda.synchronize()
                        dst_bucket.append(e0.elapsed_time(e1))
            # Confirm the shared dctx stayed 100% fault-free and non-aborted across all GPU-only iterations!
            dctx_chk = arena.cpp_arena.download_ctx_header(arena.cpp_arena.acquire_device_ctx_slot(), 0)
            assert int(dctx_chk.fault_bitmap) == 0 and int(dctx_chk.abort_flag) == 0, (
                f"Triton {name} GPU-only loop triggered dctx fault={dctx_chk.fault_bitmap} abort={dctx_chk.abort_flag}!"
            )

            # 5) Counterbalanced 4-round ABBA Host+Device E2E timing comparing apples-to-apples:
            #    (a) Unified C++ Naked (`bypass_rewrite=True`, identical C++ LRU lookup + cuLaunchKernel + sync),
            #    (b) Naked direct pre-warmed `CompiledKernel.run(...) + sync` (Triton's C-extension CudaLauncher),
            #    (c) Naked stock `jit_fn[grid](...) + sync` (reference user-facing Triton Python dispatcher),
            #    (d) KG-Full `guard.run_triton_kernel(...)` (identical C++ cuLaunchKernel + SACE + dctx + sync + 64B audit).
            ts_naked_cpp_e2e, ts_naked_jit_e2e, ts_naked_ck_e2e, ts_kg_e2e = [], [], [], []
            e2e_iters = min(40, iters)
            for r_idx in range(4):
                e2e_order = ("cpp_naked", "ck_run", "jit", "kg") if r_idx % 2 == 0 else ("kg", "jit", "ck_run", "cpp_naked")
                for arm in e2e_order:
                    if arm in ("cpp_naked", "jit", "ck_run"):
                        _restore_cache(jit_fn, snap_naked)
                    else:
                        _restore_cache(jit_fn, snap_kg)
                    for _ in range(max(8, e2e_iters // 4)):
                        t_w0 = time.perf_counter()
                        if arm == "cpp_naked":
                            rep_n, _, _ = naked_cpp_guard.run_triton_kernel(jit_fn, grid, *args, lock_ref=False, **kwargs)
                            ts_naked_cpp_e2e.append((time.perf_counter() - t_w0) * 1000.0)
                            assert rep_n.context_alive
                        elif arm == "jit":
                            jit_fn[grid](*raw_args, **kwargs)
                            torch.cuda.synchronize()
                            ts_naked_jit_e2e.append((time.perf_counter() - t_w0) * 1000.0)
                        elif arm == "ck_run":
                            compiled_naked.run(
                                g3[0], g3[1], g3[2], cur_stream, ck_fn_handle, ck_packed_md, ck_launch_md,
                                None, None, *ck_all_args
                            )
                            torch.cuda.synchronize()
                            ts_naked_ck_e2e.append((time.perf_counter() - t_w0) * 1000.0)
                        else:
                            rep_e2e, _, _ = guard.run_triton_kernel(jit_fn, grid, *args, lock_ref=False, **kwargs)
                            ts_kg_e2e.append((time.perf_counter() - t_w0) * 1000.0)
                            assert rep_e2e.is_clean, f"Triton {name} E2E fault: {rep_e2e}"

            t_naked = float(np.median(ts_naked))
            t_full = float(np.median(ts_kg))
            e2e_naked_cpp = float(np.median(ts_naked_cpp_e2e))
            e2e_naked_jit = float(np.median(ts_naked_jit_e2e))
            e2e_naked_ck = float(np.median(ts_naked_ck_e2e))
            e2e_full = float(np.median(ts_kg_e2e))
            naked_cpp_host_sync_us = (e2e_naked_cpp - t_naked) * 1000.0
            naked_jit_host_sync_us = (e2e_naked_jit - t_naked) * 1000.0
            naked_ck_host_sync_us = (e2e_naked_ck - t_naked) * 1000.0
            kg_host_sync_audit_us = (e2e_full - t_full) * 1000.0
            # Headline E2E uses symmetric Unified C++ cuLaunchKernel (`bypass_rewrite=True`) vs KG-Full!
            e2e_total_delta_us = (e2e_full - e2e_naked_cpp) * 1000.0
            pure_host_delta_us = kg_host_sync_audit_us - naked_cpp_host_sync_us
            vs_ck_ratio = e2e_full / max(e2e_naked_ck, 1e-6)
            vs_ck_host_delta_us = kg_host_sync_audit_us - naked_ck_host_sync_us
            vs_jit_ratio = e2e_full / max(e2e_naked_jit, 1e-6)

        rec = {
            "name": name,
            "lang": "triton",
            "category": cat,
            "naked_ms": round(t_naked, 5),
            "kg_full_ms": round(t_full, 5),
            "full_ratio": round(t_full / t_naked, 5),
            "full_overhead_pct": round((t_full / t_naked - 1.0) * 100.0, 2),
            "naked_e2e_ms": round(e2e_naked_cpp, 5),
            "naked_cpp_e2e_ms": round(e2e_naked_cpp, 5),
            "naked_stock_jit_e2e_ms": round(e2e_naked_jit, 5),
            "naked_compiled_e2e_ms": round(e2e_naked_ck, 5),
            "kg_full_e2e_ms": round(e2e_full, 5),
            "e2e_ratio": round(e2e_full / max(e2e_naked_cpp, 1e-6), 5),
            "e2e_overhead_pct": round((e2e_full / max(e2e_naked_cpp, 1e-6) - 1.0) * 100.0, 2),
            "e2e_total_delta_us": round(e2e_total_delta_us, 2),
            "naked_host_sync_us": round(naked_cpp_host_sync_us, 2),
            "naked_stock_jit_host_sync_us": round(naked_jit_host_sync_us, 2),
            "naked_compiled_host_sync_us": round(naked_ck_host_sync_us, 2),
            "kg_host_sync_audit_us": round(kg_host_sync_audit_us, 2),
            "e2e_host_delta_us": round(pure_host_delta_us, 2),
            "e2e_vs_compiled_ratio": round(vs_ck_ratio, 5),
            "e2e_vs_compiled_overhead_pct": round((vs_ck_ratio - 1.0) * 100.0, 2),
            "e2e_vs_compiled_host_delta_us": round(vs_ck_host_delta_us, 2),
            "e2e_vs_stock_jit_ratio": round(vs_jit_ratio, 5),
            "e2e_vs_stock_jit_overhead_pct": round((vs_jit_ratio - 1.0) * 100.0, 2),
            "rewrite_ms": rw_stats.get("total_ms", 0.0),
            "sace_elim_ratio": rw_stats.get("elimination_ratio", 0.0),
            "total_mem_ops": rw_stats.get("total_global_mem_ops", 0) + rw_stats.get("total_shared_mem_ops", 0),
        }
        results.append(rec)
        print(f"  {name:28s} | naked={t_naked:.4f}ms | full={rec['full_overhead_pct']:+6.2f}% | "
              f"e2e_cpp={rec['e2e_overhead_pct']:+6.2f}% (e2e_ck={rec['e2e_vs_compiled_overhead_pct']:+6.2f}%, "
              f"kg_host={rec['kg_host_sync_audit_us']:4.1f}us vs cpp={rec['naked_host_sync_us']:4.1f}us) | "
              f"elim={rec['sace_elim_ratio']*100:5.1f}% | rewrite={rec['rewrite_ms']:.2f}ms")

    arena.free_all()
    return results


def main():
    parser = argparse.ArgumentParser(description="Evaluation 2: Tier 4 Clean Kernel Overhead")
    parser.add_argument("--skip-triton", action="store_true")
    parser.add_argument("--require-locked-clocks", action="store_true")
    parser.add_argument("--out", default="/workspace/KernelGuard/results/eval2_perf_overhead.json")
    args = parser.parse_args()

    pre_telem = query_gpu_clock_telemetry(0)
    clocks_locked = bool(pre_telem.get("clocks_locked", False))
    print(
        f"[Eval-2] GPU telemetry: {pre_telem.get('gpu_name')} sm={pre_telem.get('sm_clock_mhz')}MHz "
        f"clocks_locked={clocks_locked} mode={pre_telem.get('clock_mode')}"
    )
    if args.require_locked_clocks and not clocks_locked:
        raise RuntimeError(f"[Eval-2] GPU SM clocks are NOT locked (sm={pre_telem.get('sm_clock_mhz')}MHz)!")

    cuda_res = benchmark_cuda_tier4()
    triton_res = [] if args.skip_triton else benchmark_triton_tier4()

    cuda_gm_full = (geomean([r["full_ratio"] for r in cuda_res]) - 1.0) * 100.0
    cuda_gm_e2e = (geomean([r["e2e_ratio"] for r in cuda_res]) - 1.0) * 100.0
    cuda_gm_nostat = (geomean([r["nostatic_ratio"] for r in cuda_res]) - 1.0) * 100.0
    cuda_gm_wo = (geomean([r["writeonly_ratio"] for r in cuda_res]) - 1.0) * 100.0
    triton_gm_full = (geomean([r["full_ratio"] for r in triton_res]) - 1.0) * 100.0 if triton_res else 0.0
    triton_gm_e2e = (geomean([r["e2e_ratio"] for r in triton_res]) - 1.0) * 100.0 if triton_res else 0.0
    triton_gm_e2e_ck = (geomean([r["e2e_vs_compiled_ratio"] for r in triton_res]) - 1.0) * 100.0 if triton_res else 0.0
    triton_gm_e2e_jit = (geomean([r["e2e_vs_stock_jit_ratio"] for r in triton_res]) - 1.0) * 100.0 if triton_res else 0.0

    summary = {
        "cuda_count": len(cuda_res),
        "cuda_geomean_full_overhead_pct": round(cuda_gm_full, 2),
        "cuda_geomean_e2e_overhead_pct": round(cuda_gm_e2e, 2),
        "cuda_median_e2e_total_delta_us": round(float(np.median([r["e2e_total_delta_us"] for r in cuda_res])), 2),
        "cuda_median_e2e_host_delta_us": round(float(np.median([r["e2e_host_delta_us"] for r in cuda_res])), 2),
        "cuda_median_naked_host_sync_us": round(float(np.median([r["naked_host_sync_us"] for r in cuda_res])), 2),
        "cuda_median_kg_host_sync_audit_us": round(float(np.median([r["kg_host_sync_audit_us"] for r in cuda_res])), 2),
        "cuda_geomean_nostatic_overhead_pct": round(cuda_gm_nostat, 2),
        "cuda_geomean_writeonly_overhead_pct": round(cuda_gm_wo, 2),
        "cuda_median_rewrite_ms": round(float(np.median([r["rewrite_ms"] for r in cuda_res])), 3),
        "cuda_mean_elim_ratio": round(float(np.mean([r["sace_elim_ratio"] for r in cuda_res])), 4),
        "triton_count": len(triton_res),
        "triton_e2e_methodology": "Unified C++ cuLaunchKernel (bypass_rewrite=True Naked vs KG-Full) — zero Python launcher asymmetry",
        "triton_geomean_full_overhead_pct": round(triton_gm_full, 2),
        "triton_geomean_e2e_overhead_pct": round(triton_gm_e2e, 2),
        "triton_geomean_e2e_vs_compiled_overhead_pct": round(triton_gm_e2e_ck, 2),
        "triton_geomean_e2e_vs_stock_jit_overhead_pct": round(triton_gm_e2e_jit, 2),
        "triton_median_e2e_total_delta_us": round(float(np.median([r["e2e_total_delta_us"] for r in triton_res])), 2) if triton_res else 0.0,
        "triton_median_e2e_host_delta_us": round(float(np.median([r["e2e_host_delta_us"] for r in triton_res])), 2) if triton_res else 0.0,
        "triton_median_e2e_vs_compiled_host_delta_us": round(float(np.median([r["e2e_vs_compiled_host_delta_us"] for r in triton_res])), 2) if triton_res else 0.0,
        "triton_median_naked_host_sync_us": round(float(np.median([r["naked_host_sync_us"] for r in triton_res])), 2) if triton_res else 0.0,
        "triton_median_naked_compiled_host_sync_us": round(float(np.median([r["naked_compiled_host_sync_us"] for r in triton_res])), 2) if triton_res else 0.0,
        "triton_median_kg_host_sync_audit_us": round(float(np.median([r["kg_host_sync_audit_us"] for r in triton_res])), 2) if triton_res else 0.0,
        "triton_median_rewrite_ms": round(float(np.median([r["rewrite_ms"] for r in triton_res])), 3) if triton_res else 0.0,
    }
    print("\n=== Eval-2 Geomean Summary ===")
    print(json.dumps(summary, indent=2))

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    post_telem = query_gpu_clock_telemetry(0)
    out_path.write_text(
        json.dumps(
            {
                "clocks_locked": bool(post_telem.get("clocks_locked", clocks_locked)),
                "gpu_telemetry": post_telem,
                "timing_protocol": "interleaved_ABBA_cuda_event_4_rounds",
                "summary": summary,
                "cuda": cuda_res,
                "triton": triton_res,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
