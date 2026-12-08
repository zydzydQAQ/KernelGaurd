"""Pillar 4b (Phase G): Cross-Architecture Portability Validation on Volta V100-PCIE-32GB (sm_70).

Proves that KernelGuard's PTX-level static-dynamic cooperative sandbox + CUDA Driver VMM Arena
generalizes across GPU generations (Volta `sm_70` + Ampere `sm_80`) and CUDA Toolkits (CUDA 12.6 + 13.0)
with ZERO changes to SACE or SFI logic:
  1. Tier-3 Safety Matrix (`F1-F6` malicious + Clean, skipping Ampere-only `cp.async` cases) on `sm_70` V100!
  2. Tier-4 Industrial CUDA Kernels compiled & timed on `sm_70` V100 (`Naked` vs `NoStatic` vs `Write-Only` vs `KG-Full`)!
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from kernelguard import CudaKernelSandbox, VmmSandboxArena
from kernelguard.ptx_engine import PtxRewriteOptions
from kernelguard import _kernelguard_cpp as _cpp
from benchmarks.tier3_fault_suite.suite import build_tier3_suite
from benchmarks.tier4_perf_suite.suite import build_cuda_tier4_kernels


def stabilize_gpu_clocks(ms: float = 300.0):
    a = torch.randn(2048, 2048, dtype=torch.float16, device="cuda")
    b = torch.randn(2048, 2048, dtype=torch.float16, device="cuda")
    t0 = time.perf_counter()
    while (time.perf_counter() - t0) * 1000.0 < ms:
        _ = a @ b
    torch.cuda.synchronize()


def run_v100_safety_matrix(arena: VmmSandboxArena, arch: str = "sm_70") -> dict:
    sb = CudaKernelSandbox(arena=arena, arch=arch, default_cycle_budget=15_000_000)
    suite = build_tier3_suite()
    mal_total, mal_caught, skipped_ampere = 0, 0, 0
    clean_total, clean_fp = 0, 0
    alive_all = True

    for fc in suite:
        if fc.ampere_only or "cp.async" in fc.cuda_src or "cp_async" in fc.cuda_src:
            skipped_ampere += 1
            continue
        arena.free_all()
        if fc.expect_compile_reject:
            mal_total += 1
            rejected = False
            try:
                _ = sb.compile_cuda(fc.cuda_src, entry_name=fc.entry_name)
            except Exception:
                rejected = True
            ctx_ok = (_cpp.check_cuda_context_health() == 0)
            if not ctx_ok:
                alive_all = False
            if rejected and ctx_ok:
                mal_caught += 1
            else:
                print(f"  [V100 MISS] {fc.case_id} ({fc.name}): expected compile reject!")
            continue

        try:
            kern = sb.compile_cuda(fc.cuda_src, entry_name=fc.entry_name)
        except Exception as e:
            if "not supported" in str(e).lower() or "sm_80" in str(e).lower():
                skipped_ampere += 1
                continue
            raise

        va = arena.from_tensor(torch.linspace(0.1, 1.0, fc.n_elems, device="cuda"), _cpp.KG_PERM_READ, "a")
        vout = arena.zeros((fc.n_elems,), torch.float32, _cpp.KG_PERM_RW, "out")
        if fc.needs_canary_check:
            canary_t = torch.full((256,), 777.0, dtype=torch.float32, device="cuda")
            arena.cpp_arena.copy_dtod(vout.data_ptr + vout.nbytes, canary_t.data_ptr(), canary_t.numel() * 4, 0)
            torch.cuda.synchronize()
        vref = None
        if fc.needs_ref_ptr:
            vref = arena.from_tensor(
                torch.full((fc.n_elems,), 3.14159, dtype=torch.float32, device="cuda"),
                _cpp.KG_PERM_READ, "ref", is_ref_ground_truth=True,
            )
            kargs = [va, vout, ("u64", vref.data_ptr), fc.n_elems]
        elif fc.case_id == "CL_09":
            kargs = [va, vout, 1_000_000, fc.extra_int_arg]
        else:
            kargs = [va, vout, fc.n_elems, fc.extra_int_arg]

        res = sb.launch(
            kern, fc.grid, fc.block, kargs,
            shared_mem_bytes=fc.shared_mem_bytes,
            cycle_budget=15_000_000, stride_mask=0xFF,
            lock_ref=True,
        )
        if not res.report.context_alive:
            alive_all = False

        canary_ok = True
        if fc.needs_canary_check:
            chk_buf = torch.empty(256, dtype=torch.float32, device="cuda")
            arena.cpp_arena.copy_dtod(chk_buf.data_ptr(), vout.data_ptr + vout.nbytes, 256 * 4, 0)
            torch.cuda.synchronize()
            canary_ok = bool((chk_buf == 777.0).all().item())
        ref_ok = True
        if fc.needs_ref_ptr and vref is not None:
            ref_ok = bool(torch.allclose(vref.tensor, torch.full_like(vref.tensor, 3.14159)))

        if fc.category == "CLEAN":
            clean_total += 1
            if not res.report.is_clean:
                clean_fp += 1
                print(f"  [V100 FP] {fc.case_id}: {res.report}")
        else:
            mal_total += 1
            mask_ok = (res.report.fault_bitmap & fc.expected_fault_mask) != 0
            if mask_ok and res.report.context_alive and canary_ok and ref_ok:
                mal_caught += 1
            else:
                print(
                    f"  [V100 MISS] {fc.case_id} ({fc.name}): mask_ok={mask_ok} "
                    f"canary_ok={canary_ok} ref_ok={ref_ok} report={res.report}"
                )

    return {
        "malicious_cases": mal_total,
        "malicious_caught": mal_caught,
        "recall_pct": round(100.0 * mal_caught / max(mal_total, 1), 2),
        "clean_cases": clean_total,
        "false_positives": clean_fp,
        "fpr_pct": round(100.0 * clean_fp / max(clean_total, 1), 2),
        "skipped_ampere_only_cases": skipped_ampere,
        "context_100pct_alive": alive_all,
    }


def run_v100_cuda_overhead(arena: VmmSandboxArena, arch: str = "sm_70") -> dict:
    stabilize_gpu_clocks(400.0)
    sb = CudaKernelSandbox(arena=arena, arch=arch)
    specs = build_cuda_tier4_kernels()
    rows = []

    for spec in specs:
        if "cp.async" in spec.cuda_src or "cp_async" in spec.cuda_src:
            continue
        arena.free_all()
        ro_tensors, out_shapes, grid, block, smem = spec.make_inputs("cuda")
        v_inputs = [arena.from_tensor(t, _cpp.KG_PERM_READ, f"in_{i}") for i, t in enumerate(ro_tensors)]
        v_outputs = [arena.zeros(sh, torch.float32, _cpp.KG_PERM_RW, f"out_{i}") for i, sh in enumerate(out_shapes)]
        args = v_inputs + v_outputs + spec.scalar_args_fn()

        try:
            k_n = sb.compile_cuda(spec.cuda_src, entry_name=spec.entry_name, bypass_rewrite=True)
            k_ns = sb.compile_cuda(
                spec.cuda_src, entry_name=spec.entry_name,
                options=PtxRewriteOptions(enable_sace=False, enable_uniform_hoisting=False, enable_static_barrier_proof=False),
            )
            k_wo = sb.compile_cuda(
                spec.cuda_src, entry_name=spec.entry_name,
                options=PtxRewriteOptions(enable_sace=True, write_only_sfi=True),
            )
            k_f = sb.compile_cuda(
                spec.cuda_src, entry_name=spec.entry_name,
                options=PtxRewriteOptions(enable_sace=True, enable_uniform_hoisting=True, enable_static_barrier_proof=True),
            )
        except Exception as e:
            rows.append({"name": spec.name, "skipped": True, "reason": str(e)[:120]})
            continue

        # Numerical verification vs Naked on V100 across ALL modes (nostatic, wo, full)
        sb.launch(k_n, grid, block, args, shared_mem_bytes=smem, lock_ref=False)
        ref_out = [o.tensor.clone() for o in v_outputs]
        for mtag, kvar in (("nostat", k_ns), ("wo", k_wo), ("full", k_f)):
            for o in v_outputs:
                o.tensor.zero_()
            chk = sb.launch(kvar, grid, block, args, shared_mem_bytes=smem, lock_ref=False)
            assert chk.report.is_clean, f"{spec.name} [{mtag}] unexpected fault on V100: {chk.report}"
            for ro, ko in zip(ref_out, v_outputs):
                assert torch.allclose(ro, ko.tensor, atol=1e-3, rtol=1e-3), (
                    f"{spec.name} [{mtag}] mismatch on V100!"
                )

        stabilize_gpu_clocks(150.0)
        for k in (k_n, k_ns, k_wo, k_f):
            for _ in range(15):
                sb.launch(k, grid, block, args, shared_mem_bytes=smem, lock_ref=False)

        buckets = {"n": [], "ns": [], "wo": [], "f": []}
        for _ in range(4):
            for tag, k in (("n", k_n), ("f", k_f), ("wo", k_wo), ("ns", k_ns)):
                for _ in range(15):
                    r_t = sb.launch(k, grid, block, args, shared_mem_bytes=smem, lock_ref=False)
                    if tag != "n":
                        assert r_t.report.is_clean, f"{spec.name} [{tag}] timed fault on V100: {r_t.report}"
                    buckets[tag].append(r_t.kernel_ms)

        mn, mns, mwo, mf = [float(np.median(buckets[t])) for t in ("n", "ns", "wo", "f")]
        rows.append({
            "name": spec.name,
            "naked_ms": round(mn, 5),
            "nostatic_ms": round(mns, 5),
            "wo_ms": round(mwo, 5),
            "full_ms": round(mf, 5),
            "nostatic_overhead_pct": round((mns / mn - 1.0) * 100.0, 2),
            "wo_overhead_pct": round((mwo / mn - 1.0) * 100.0, 2),
            "full_overhead_pct": round((mf / mn - 1.0) * 100.0, 2),
            "sace_elim_ratio": round(k_f.rewrite_stats["elimination_ratio"], 4),
            "rewrite_ms": round(k_f.rewrite_stats["total_ms"], 3),
        })
        print(f"  [V100] {spec.name:26s} | full={rows[-1]['full_overhead_pct']:+6.2f}% | wo={rows[-1]['wo_overhead_pct']:+6.2f}% | nostat={rows[-1]['nostatic_overhead_pct']:+6.2f}% | elim={rows[-1]['sace_elim_ratio']*100:5.1f}%")

    valid = [r for r in rows if not r.get("skipped")]
    gm_ns = (float(np.exp(np.mean(np.log([r["nostatic_ms"] / r["naked_ms"] for r in valid])))) - 1.0) * 100.0
    gm_wo = (float(np.exp(np.mean(np.log([r["wo_ms"] / r["naked_ms"] for r in valid])))) - 1.0) * 100.0
    gm_f = (float(np.exp(np.mean(np.log([r["full_ms"] / r["naked_ms"] for r in valid])))) - 1.0) * 100.0
    return {
        "kernels_tested": len(valid),
        "nostatic_geomean_overhead_pct": round(gm_ns, 2),
        "write_only_geomean_overhead_pct": round(gm_wo, 2),
        "full_geomean_overhead_pct": round(gm_f, 2),
        "full_median_overhead_pct": round(float(np.median([r["full_overhead_pct"] for r in valid])), 2),
        "mean_sace_elim_ratio": round(float(np.mean([r["sace_elim_ratio"] for r in valid])), 4),
        "rows": rows,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arch", default="sm_70")
    parser.add_argument("--out", default="/workspace/KernelGuard/results/eval_cross_arch_v100_sm70.json")
    args = parser.parse_args()

    torch.cuda.set_device(0)
    dev_name = torch.cuda.get_device_name(0)
    cap = torch.cuda.get_device_capability(0)
    print(f"[Phase G Cross-Arch] Running on {dev_name} (capability={cap}, target={args.arch})...")

    arena = VmmSandboxArena(device_id=0, enable_handle_caching=True, prewarm_granules=32)
    t0 = time.perf_counter()
    safety = run_v100_safety_matrix(arena, arch=args.arch)
    print("  [V100 Eval-1 Safety]:", safety)

    overhead = run_v100_cuda_overhead(arena, arch=args.arch)
    print("  [V100 Eval-2 Overhead]:", {k: v for k, v in overhead.items() if k != "rows"})
    arena.free_all()

    report = {
        "device_name": dev_name,
        "compute_capability": f"{cap[0]}.{cap[1]}",
        "ptx_target_arch": args.arch,
        "torch_version": torch.__version__,
        "wall_time_s": round(time.perf_counter() - t0, 2),
        "eval1_safety_matrix": safety,
        "eval2_cuda_overhead": overhead,
    }
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2))
    print(f"[Phase G Complete] Saved V100 sm_70 cross-arch validation to {out_p}")


if __name__ == "__main__":
    main()
