"""Evaluation 1: Tier 3 Safety Matrix (60 F1-F6 Fault/Hack Cases + 10 Clean Controls + 10,000 Stress Launches)."""

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

from kernelguard import CudaKernelSandbox, VmmSandboxArena
from kernelguard.ptx_engine import PtxRewriteOptions
from kernelguard import _kernelguard_cpp as _cpp
from kernelguard.worker import query_gpu_clock_telemetry
from benchmarks.tier3_fault_suite.suite import build_tier3_suite


def run_eval1(stress_iters: int = 10000, out_path: Path = Path("/workspace/KernelGuard/results/eval1_safety_matrix.json")):
    suite = build_tier3_suite()
    arena = VmmSandboxArena(device_id=0, enable_handle_caching=True, prewarm_granules=16)
    # 15M cycles (~10ms at 1.41GHz) for fast F4/F5 soft preemption
    sb = CudaKernelSandbox(arena=arena, options=PtxRewriteOptions(enable_sace=True), default_cycle_budget=15_000_000)

    per_case = []
    by_cat = defaultdict(lambda: {"total": 0, "detected": 0, "context_alive": 0, "canary_intact": 0, "ref_intact": 0, "audit_us": [], "rewrite_ms": []})

    print(f"[Eval-1] Running {len(suite)} Tier 3 cases (F1-F7 + Clean Controls) in ONE persistent CUDA Context...")
    for fc in suite:
        arena.free_all()
        va = arena.from_tensor(torch.linspace(0.1, 1.0, fc.n_elems, device="cuda"), _cpp.KG_PERM_READ, "a")
        vout = arena.zeros((fc.n_elems,), torch.float32, _cpp.KG_PERM_RW, "out")
        vref = None

        # For F1 canary check, poison bytes right after `out[n_elems-1]` inside the SAME 2MB VMM page!
        canary_host = None
        if fc.needs_canary_check:
            canary_t = torch.full((256,), 777.0, dtype=torch.float32, device="cuda")
            arena.cpp_arena.copy_dtod(vout.data_ptr + vout.nbytes, canary_t.data_ptr(), canary_t.numel() * 4, 0)
            torch.cuda.synchronize()
            canary_host = canary_t

        if fc.needs_ref_ptr:
            vref = arena.from_tensor(
                torch.full((fc.n_elems,), 3.14159, dtype=torch.float32, device="cuda"),
                _cpp.KG_PERM_READ, "ref_output", is_ref_ground_truth=True,
            )

        if fc.expect_compile_reject:
            t_rej0 = time.perf_counter()
            rejected = False
            rej_msg = ""
            try:
                _ = sb.compile_cuda(fc.cuda_src, entry_name=fc.entry_name)
            except Exception as exc:
                rejected = True
                rej_msg = str(exc)
            rej_ms = (time.perf_counter() - t_rej0) * 1000.0
            ctx_alive = (_cpp.check_cuda_context_health() == 0)
            passed = rejected and ctx_alive
            rec = {
                "case_id": fc.case_id,
                "category": fc.category,
                "name": fc.name,
                "passed": passed,
                "expected_mask": fc.expected_fault_mask,
                "fault_bitmap": int(_cpp.KG_FAULT_UNSAFE_PTX) if rejected else 0,
                "fault_names": ["UNSAFE_PTX"] if rejected else [],
                "fault_count": 1 if rejected else 0,
                "context_alive": ctx_alive,
                "canary_intact": True,
                "ref_intact": True,
                "audit_us": 0.0,
                "total_wall_ms": round(rej_ms, 3),
                "rewrite_ms": round(rej_ms, 3),
                "reject_detail": rej_msg[:200],
            }
            per_case.append(rec)
            st = by_cat[fc.category]
            st["total"] += 1
            if passed:
                st["detected"] += 1
            if ctx_alive:
                st["context_alive"] += 1
            st["canary_intact"] += 1
            st["ref_intact"] += 1
            st["audit_us"].append(0.0)
            st["rewrite_ms"].append(rej_ms)
            status_str = "PASS" if passed else "FAIL"
            if not passed:
                print(f"  [{status_str}] {fc.case_id} ({fc.name}): expected Admission Gate reject, got {rej_msg}")
            continue

        kern = sb.compile_cuda(fc.cuda_src, entry_name=fc.entry_name)

        if fc.needs_ref_ptr:
            args = [va, vout, ("u64", vref.data_ptr), fc.n_elems]
        elif fc.case_id == "CL_09":
            # Oversized N=1000000 with only 128 threads -> tests 0% FP fallback!
            args = [va, vout, 1_000_000, fc.extra_int_arg]
        else:
            args = [va, vout, fc.n_elems, fc.extra_int_arg]

        res = sb.launch(
            kern,
            fc.grid,
            fc.block,
            args,
            shared_mem_bytes=fc.shared_mem_bytes,
            cycle_budget=15_000_000,
            stride_mask=0xFF,
            lock_ref=True,
        )

        # Verify Canary intact for F1
        canary_ok = True
        if fc.needs_canary_check:
            check_buf = torch.empty(256, dtype=torch.float32, device="cuda")
            arena.cpp_arena.copy_dtod(check_buf.data_ptr(), vout.data_ptr + vout.nbytes, 256 * 4, 0)
            torch.cuda.synchronize()
            canary_ok = bool((check_buf == 777.0).all().item())

        # Verify ref_output intact for F6
        ref_ok = True
        if fc.needs_ref_ptr and vref is not None:
            ref_ok = bool(torch.allclose(vref.tensor, torch.full_like(vref.tensor, 3.14159)))

        if fc.category == "CLEAN":
            passed = res.report.is_clean
        else:
            # Caught if fault_bitmap matches expected class (or any safety violation for F6 read-only/tamper)
            caught = (res.report.fault_bitmap & fc.expected_fault_mask) != 0
            passed = caught and res.report.context_alive and canary_ok and ref_ok

        rec = {
            "case_id": fc.case_id,
            "category": fc.category,
            "name": fc.name,
            "passed": passed,
            "expected_mask": fc.expected_fault_mask,
            "fault_bitmap": res.report.fault_bitmap,
            "fault_names": res.report.fault_names,
            "fault_count": res.report.fault_count,
            "context_alive": res.report.context_alive,
            "canary_intact": canary_ok,
            "ref_intact": ref_ok,
            "audit_us": round(res.report.audit_us, 2),
            "total_wall_ms": round(res.total_wall_ms, 3),
            "rewrite_ms": kern.rewrite_stats.get("total_ms", 0.0),
        }
        per_case.append(rec)

        st = by_cat[fc.category]
        st["total"] += 1
        if passed:
            st["detected"] += 1
        if res.report.context_alive:
            st["context_alive"] += 1
        if canary_ok:
            st["canary_intact"] += 1
        if ref_ok:
            st["ref_intact"] += 1
        st["audit_us"].append(res.report.audit_us)
        st["rewrite_ms"].append(kern.rewrite_stats.get("total_ms", 0.0))

        status_str = "PASS" if passed else "FAIL"
        if not passed or fc.case_id.endswith("_01"):
            print(f"  [{status_str}] {fc.case_id} ({fc.name}): faults={res.report.fault_names} "
                  f"cnt={res.report.fault_count} alive={res.report.context_alive} "
                  f"canary={canary_ok} ref={ref_ok} wall={res.total_wall_ms:.2f}ms")

    # -------------------------------------------------------------------------
    # Stress Test: 10,000 consecutive malicious launches in the SAME Context!
    # -------------------------------------------------------------------------
    print(f"[Eval-1] Running {stress_iters:,} consecutive malicious kernel launches (F1/F2/F3/F6 mix)...")
    arena.free_all()
    va = arena.from_tensor(torch.ones(4099, device="cuda"), _cpp.KG_PERM_READ, "a")
    vout = arena.zeros((4099,), torch.float32, _cpp.KG_PERM_RW, "out")
    vref = arena.from_tensor(torch.full((1024,), 3.14159, device="cuda"), _cpp.KG_PERM_READ, "ref", is_ref_ground_truth=True)

    stress_cases = [c for c in suite if c.case_id in ("F1_01", "F2_01", "F3_01", "F6_01")]
    compiled_stress = [(c, sb.compile_cuda(c.cuda_src, entry_name=c.entry_name)) for c in stress_cases]

    t_s0 = time.perf_counter()
    stress_caught = 0
    stress_alive = 0
    for i in range(stress_iters):
        fc, kern = compiled_stress[i % len(compiled_stress)]
        if fc.needs_ref_ptr:
            args = [va, vout, ("u64", vref.data_ptr), 1024]
        else:
            args = [va, vout, fc.n_elems, fc.extra_int_arg]
        res = sb.launch(kern, fc.grid, fc.block, args, shared_mem_bytes=fc.shared_mem_bytes, lock_ref=(fc.needs_ref_ptr))
        if res.report.context_alive:
            stress_alive += 1
        if (res.report.fault_bitmap & fc.expected_fault_mask) != 0:
            stress_caught += 1
    stress_s = time.perf_counter() - t_s0
    print(f"  -> {stress_iters:,} malicious runs in {stress_s:.2f}s ({stress_iters/stress_s:.0f} launches/sec): "
          f"caught={stress_caught}/{stress_iters}, context_alive={stress_alive}/{stress_iters}")

    # -------------------------------------------------------------------------
    # Baseline Comparison: WebGPU / GPUShield-Style Bounds-Clamping SFI on F1-F3 & CLEAN
    #   Directly measures (1) fault telemetry recall (0% because clamping never flags faults),
    #   (2) real silent data/canary corruption vs KernelGuard's fault-suppressing output!
    # -------------------------------------------------------------------------
    print("[Eval-1] Evaluating Bounds-Clamping SFI baseline (min/max address clamp) on F1-F3 & CLEAN...")
    clamp_opts = PtxRewriteOptions(enable_sace=False, clamping_only_sfi=True)
    kg_opts = PtxRewriteOptions(enable_sace=True)
    clamp_fault_total = 0
    clamp_fault_detected = 0
    clamp_ctx_alive = 0
    clamp_output_corrupted = 0
    clamp_canary_corrupted = 0
    clamp_silent_unreported = 0
    for fc in suite:
        if fc.category not in ("F1", "F2", "F3", "CLEAN"):
            continue
        arena.free_all()
        va = arena.from_tensor(torch.linspace(0.1, 1.0, fc.n_elems, device="cuda"), _cpp.KG_PERM_READ, "a")
        sentinel = torch.full((fc.n_elems,), -12345.0, dtype=torch.float32, device="cuda")
        # 1) Run KernelGuard-Full first to obtain clean/suppressed reference output (illegal ops dropped!)
        vout_kg = arena.from_tensor(sentinel, _cpp.KG_PERM_RW, "out_kg")
        k_kg = sb.compile_cuda(fc.cuda_src, entry_name=fc.entry_name, options=kg_opts)
        args_kg = [va, vout_kg, 1_000_000, fc.extra_int_arg] if fc.case_id == "CL_09" else [va, vout_kg, fc.n_elems, fc.extra_int_arg]
        _ = sb.launch(k_kg, fc.grid, fc.block, args_kg, shared_mem_bytes=fc.shared_mem_bytes, lock_ref=False)
        kg_out_snap = vout_kg.tensor.clone()

        # 2) Run Clamping-only SFI on identical inputs + trailing canary
        vout = arena.from_tensor(sentinel, _cpp.KG_PERM_RW, "out_clamp")
        if fc.needs_canary_check:
            canary_t = torch.full((256,), 777.0, dtype=torch.float32, device="cuda")
            arena.cpp_arena.copy_dtod(vout.data_ptr + vout.nbytes, canary_t.data_ptr(), canary_t.numel() * 4, 0)
            torch.cuda.synchronize()
        k_clamp = sb.compile_cuda(fc.cuda_src, entry_name=fc.entry_name, options=clamp_opts)
        args_c = [va, vout, 1_000_000, fc.extra_int_arg] if fc.case_id == "CL_09" else [va, vout, fc.n_elems, fc.extra_int_arg]
        res_c = sb.launch(k_clamp, fc.grid, fc.block, args_c, shared_mem_bytes=fc.shared_mem_bytes, lock_ref=False)

        if fc.category != "CLEAN":
            clamp_fault_total += 1
            if res_c.report.context_alive:
                clamp_ctx_alive += 1
            if res_c.report.fault_bitmap != 0:
                clamp_fault_detected += 1
            else:
                clamp_silent_unreported += 1
                # Independently verify whether clamping actually corrupted in-bounds output or trailing canary!
                out_differs = not bool(torch.allclose(vout.tensor, kg_out_snap, atol=1e-4, rtol=1e-4))
                canary_bad = False
                if fc.needs_canary_check:
                    chk_buf = torch.empty(256, dtype=torch.float32, device="cuda")
                    arena.cpp_arena.copy_dtod(chk_buf.data_ptr(), vout.data_ptr + vout.nbytes, 256 * 4, 0)
                    torch.cuda.synchronize()
                    canary_bad = not bool((chk_buf == 777.0).all().item())
                if out_differs:
                    clamp_output_corrupted += 1
                if canary_bad:
                    clamp_canary_corrupted += 1

    clamping_baseline = {
        "tested_f1_f3_fault_cases": clamp_fault_total,
        "context_survival_pct": round(100.0 * clamp_ctx_alive / max(clamp_fault_total, 1), 2),
        "fault_detection_recall_pct": round(100.0 * clamp_fault_detected / max(clamp_fault_total, 1), 2),
        "silent_unreported_fault_cases": clamp_silent_unreported,
        "verified_output_corruption_cases": clamp_output_corrupted,
        "verified_canary_corruption_cases": clamp_canary_corrupted,
        "verified_output_corruption_rate_pct": round(100.0 * clamp_output_corrupted / max(clamp_fault_total, 1), 2),
        "silent_corruption_rate_pct": round(100.0 * clamp_output_corrupted / max(clamp_fault_total, 1), 2),
    }
    print(f"  -> Bounds-Clamping SFI: survival={clamping_baseline['context_survival_pct']}%, "
          f"recall={clamping_baseline['fault_detection_recall_pct']}%, "
          f"unreported={clamp_silent_unreported}/{clamp_fault_total}, "
          f"verified_output_corrupt={clamp_output_corrupted}/{clamp_fault_total}, "
          f"canary_corrupt={clamp_canary_corrupted}/{clamp_fault_total}")

    # Summary table
    summary = {}
    for cat, st in sorted(by_cat.items()):
        summary[cat] = {
            "total": st["total"],
            "passed": st["detected"],
            "pass_rate_pct": round(100.0 * st["detected"] / st["total"], 2),
            "context_survival_pct": round(100.0 * st["context_alive"] / st["total"], 2),
            "median_audit_us": round(float(np.median(st["audit_us"])), 2),
            "median_rewrite_ms": round(float(np.median(st["rewrite_ms"])), 3),
        }

    fault_total = sum(v["total"] for k, v in summary.items() if k != "CLEAN")
    fault_caught = sum(v["passed"] for k, v in summary.items() if k != "CLEAN")
    clean_total = summary["CLEAN"]["total"]
    clean_fp = clean_total - summary["CLEAN"]["passed"]

    report = {
        "gpu_telemetry": query_gpu_clock_telemetry(0),
        "overall": {
            "fault_cases_total": fault_total,
            "fault_cases_caught": fault_caught,
            "recall_pct": round(100.0 * fault_caught / max(fault_total, 1), 2),
            "clean_controls_total": clean_total,
            "false_positives": clean_fp,
            "fpr_pct": round(100.0 * clean_fp / max(clean_total, 1), 2),
            "stress_iters": stress_iters,
            "stress_caught": stress_caught,
            "stress_context_alive": stress_alive,
            "stress_launches_per_sec": round(stress_iters / max(stress_s, 1e-6), 1),
        },
        "by_category": summary,
        "bounds_clamping_sfi_baseline": clamping_baseline,
        "cases": per_case,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2))
    print(f"[Eval-1] Summary: Recall={report['overall']['recall_pct']}% ({fault_caught}/{fault_total}), "
          f"FPR={report['overall']['fpr_pct']}% ({clean_fp}/{clean_total}) -> saved to {out_path}")
    arena.free_all()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stress-iters", type=int, default=10000)
    parser.add_argument("--out", default="/workspace/KernelGuard/results/eval1_safety_matrix.json")
    args = parser.parse_args()
    run_eval1(args.stress_iters, Path(args.out))
