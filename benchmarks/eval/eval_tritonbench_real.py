"""Tier 2 Real-World Benchmark: Run KernelGuard PTX Hook across upstream TritonBench_G_v1 operators.

Executes real TritonBench_G_v1 scripts via `kernelguard.worker tritonbench-verify`, measuring:
  - PTX rewrite success rate & ptxas cubin compilation success rate
  - Per-kernel PTX rewrite compile latency (target < 5 ms)
  - SACE elimination ratio & barrier/loop instrumentation stats on real GitHub Triton code
"""

import argparse
import concurrent.futures
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from kernelguard.worker import query_gpu_clock_telemetry, run_worker_subcommand


def main():
    parser = argparse.ArgumentParser(description="Tier 2 TritonBench_G_v1 Real PTX Rewrite & ptxas Verification")
    parser.add_argument("--tb-dir", default="/workspace/KernelGuard/third_party/TritonBench/data/TritonBench_G_v1")
    parser.add_argument("--limit", type=int, default=184)
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--out", default="/workspace/KernelGuard/results/eval_tier2_tritonbench.json")
    args = parser.parse_args()

    tb_dir = Path(args.tb_dir)
    files = sorted(tb_dir.glob("*.py"))[: args.limit]
    gpu_telem = query_gpu_clock_telemetry(0)
    print(
        f"[Tier-2 TritonBench] Testing KernelGuard PTX rewriter + Naked vs KG ptxas across {len(files)} "
        f"real TritonBench scripts (timeout={args.timeout}s, workers={args.workers})..."
    )

    all_kernels = []
    file_results = []
    with tempfile.TemporaryDirectory(prefix="kg_tb_") as td:
        def _run_one(item):
            idx, fpath = item
            cache_dir = Path(td) / f"cache_{idx}"
            out_j = Path(td) / f"out_{idx}.json"
            try:
                run_worker_subcommand(
                    "tritonbench-verify",
                    [str(fpath), str(out_j)],
                    preload_hook=False,
                    extra_env={"TRITON_CACHE_DIR": str(cache_dir)},
                    timeout=args.timeout,
                )
                if out_j.exists():
                    data = json.loads(out_j.read_text())
                    data["file"] = fpath.name
                    return data
                return {"file": fpath.name, "status": "no_output", "kernels": []}
            except subprocess.TimeoutExpired:
                return {"file": fpath.name, "status": "timeout", "kernels": []}

        if args.workers > 1:
            done_cnt = 0
            with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
                futs = [ex.submit(_run_one, it) for it in enumerate(files)]
                for fut in concurrent.futures.as_completed(futs):
                    file_results.append(fut.result())
                    done_cnt += 1
                    if done_cnt % 20 == 0 or done_cnt == len(files):
                        print(f"  [Tier-2 {done_cnt}/{len(files)}] completed", flush=True)
        else:
            file_results = [_run_one(it) for it in enumerate(files)]

        for data in file_results:
            for k in data.get("kernels", []):
                k["file"] = data["file"]
                all_kernels.append(k)

    total_k = len(all_kernels)
    ptxas_ok = sum(1 for k in all_kernels if k.get("ptxas_ok"))
    lazy_ptxas_ok = sum(1 for k in all_kernels if k.get("lazy_ptxas_ok"))
    admitted_kernels = [
        k for k in all_kernels
        if k.get("ptxas_ok") and k.get("lazy_ptxas_ok") and k.get("naked_ptxas_ms", 0.0) > 0.0
    ]
    rw_times = [float(k["total_ms"]) for k in admitted_kernels] or [0.0]
    elim_ratios = [float(k["elimination_ratio"]) for k in admitted_kernels] or [0.0]
    naked_ptxas = [float(k["naked_ptxas_ms"]) for k in admitted_kernels]
    naked_ptxas_all = [float(k["naked_ptxas_ms"]) for k in all_kernels if k.get("naked_ptxas_ms", 0.0) > 0.0]
    kg_ptxas = [float(k["kg_ptxas_ms"]) for k in admitted_kernels if k.get("kg_ptxas_ms", 0.0) > 0.0]
    lazy_ptxas = [float(k["lazy_ptxas_ms"]) for k in admitted_kernels if k.get("lazy_ptxas_ms", 0.0) > 0.0]
    ptxas_ratios = [
        float(k["kg_ptxas_ms"]) / max(float(k["naked_ptxas_ms"]), 0.01)
        for k in admitted_kernels
        if k.get("kg_ptxas_ms", 0.0) > 0.0
    ]
    lazy_ptxas_ratios = [
        float(k["lazy_ptxas_ms"]) / max(float(k["naked_ptxas_ms"]), 0.01)
        for k in admitted_kernels
        if k.get("lazy_ptxas_ms", 0.0) > 0.0
    ]
    lazy_vs_eager_speedups = [
        float(k["kg_ptxas_ms"]) / max(float(k["lazy_ptxas_ms"]), 0.01)
        for k in admitted_kernels
        if k.get("kg_ptxas_ms", 0.0) > 0.0 and k.get("lazy_ptxas_ms", 0.0) > 0.0
    ]
    line_exp = [
        float(k["rewritten_ptx_lines"]) / max(float(k.get("orig_ptx_lines", 1)), 1.0)
        for k in admitted_kernels
        if k.get("orig_ptx_lines", 0) > 0
    ]
    lazy_line_exp = [
        float(k["lazy_ptx_lines"]) / max(float(k.get("orig_ptx_lines", 1)), 1.0)
        for k in admitted_kernels
        if k.get("orig_ptx_lines", 0) > 0 and k.get("lazy_ptx_lines", 0) > 0
    ]

    status_counts = {}
    for fr in file_results:
        st = fr.get("status", "unknown")
        status_counts[st] = status_counts.get(st, 0) + 1
    scripts_with_kernels = sum(1 for fr in file_results if len(fr.get("kernels", [])) > 0)
    scripts_all_ptxas_ok = sum(
        1 for fr in file_results
        if len(fr.get("kernels", [])) > 0 and all(k.get("ptxas_ok") for k in fr["kernels"])
    )

    def _dist(xs):
        if not xs:
            return {"count": 0}
        return {
            "count": len(xs),
            "mean": round(float(np.mean(xs)), 3),
            "p50": round(float(np.percentile(xs, 50)), 3),
            "p90": round(float(np.percentile(xs, 90)), 3),
            "p95": round(float(np.percentile(xs, 95)), 3),
            "p99": round(float(np.percentile(xs, 99)), 3),
            "max": round(float(np.max(xs)), 3),
        }

    tot_g = sum(int(k.get("total_global_mem_ops", 0)) for k in admitted_kernels)
    tot_s = sum(int(k.get("total_shared_mem_ops", 0)) for k in admitted_kernels)
    tot_l = sum(int(k.get("total_local_mem_ops", 0)) for k in admitted_kernels)
    el_aff = sum(int(k.get("eliminated_static_affine", 0)) for k in admitted_kernels)
    el_co = sum(int(k.get("eliminated_coalesced", 0)) for k in admitted_kernels)
    el_sh = sum(int(k.get("eliminated_static_shared", 0)) for k in admitted_kernels)
    el_lo = sum(int(k.get("eliminated_static_local", 0)) for k in admitted_kernels)
    dyn_f = sum(int(k.get("dynamic_fast_checks", 0)) for k in admitted_kernels)
    dyn_s = sum(int(k.get("dynamic_scan_checks", 0)) for k in admitted_kernels)
    tot_b = sum(int(k.get("total_barriers", 0)) for k in admitted_kernels)
    soft_b = sum(int(k.get("soft_barriers_rewritten", 0)) for k in admitted_kernels)
    gf_npb = sum(int(k.get("global_fail_non_param_base", 0)) for k in admitted_kernels)
    gf_nai = sum(int(k.get("global_fail_non_affine_index", 0)) for k in admitted_kernels)
    gf_mbg = sum(int(k.get("global_fail_missing_bound_guard", 0)) for k in admitted_kernels)
    gf_s32 = sum(int(k.get("global_fail_s32_overflow", 0)) for k in admitted_kernels)
    gf_aln = sum(int(k.get("global_fail_alignment", 0)) for k in admitted_kernels)
    gf_oth = sum(int(k.get("global_fail_other", 0)) for k in admitted_kernels)
    gf_tot = max(gf_npb + gf_nai + gf_mbg + gf_s32 + gf_aln + gf_oth, 1)
    g_aff_ratios = [
        int(k.get("eliminated_static_affine", 0)) / int(k["total_global_mem_ops"])
        for k in admitted_kernels if int(k.get("total_global_mem_ops", 0)) > 0
    ]
    g_all_ratios = [
        (int(k.get("eliminated_static_affine", 0)) + int(k.get("eliminated_coalesced", 0))) / int(k["total_global_mem_ops"])
        for k in admitted_kernels if int(k.get("total_global_mem_ops", 0)) > 0
    ]

    summary = {
        "scripts_scanned": len(files),
        "per_script_timeout_s": int(args.timeout),
        "script_status_breakdown": status_counts,
        "scripts_with_intercepted_kernels": scripts_with_kernels,
        "scripts_all_kernels_ptxas_ok": scripts_all_ptxas_ok,
        "triton_kernels_intercepted": total_k,
        "ptxas_sm80_compile_ok": ptxas_ok,
        "ptxas_compile_rate_pct": round(100.0 * ptxas_ok / max(total_k, 1), 2),
        "lazy_ptxas_sm80_compile_ok": lazy_ptxas_ok,
        "lazy_ptxas_compile_rate_pct": round(100.0 * lazy_ptxas_ok / max(total_k, 1), 2),
        "median_rewrite_ms": round(float(np.median(rw_times)), 3),
        "p95_rewrite_ms": round(float(np.percentile(rw_times, 95)), 3),
        "mean_sace_elim_ratio": round(float(np.mean(elim_ratios)), 4),
        "sace_space_breakdown": {
            "total_global_mem_ops": tot_g,
            "eliminated_static_affine": el_aff,
            "eliminated_coalesced": el_co,
            "global_sace_affine_agg_pct": round(100.0 * el_aff / max(tot_g, 1), 2),
            "global_sace_plus_coalesced_agg_pct": round(100.0 * (el_aff + el_co) / max(tot_g, 1), 2),
            "global_sace_affine_per_kernel_mean_pct": round(100.0 * float(np.mean(g_aff_ratios)), 2) if g_aff_ratios else 0.0,
            "global_sace_affine_per_kernel_p50_pct": round(100.0 * float(np.median(g_aff_ratios)), 2) if g_aff_ratios else 0.0,
            "global_sace_plus_coal_per_kernel_mean_pct": round(100.0 * float(np.mean(g_all_ratios)), 2) if g_all_ratios else 0.0,
            "global_sace_plus_coal_per_kernel_p50_pct": round(100.0 * float(np.median(g_all_ratios)), 2) if g_all_ratios else 0.0,
            "kernels_0pct_global_sace_affine": sum(1 for r in g_aff_ratios if r == 0.0),
            "kernels_0pct_global_sace_plus_coal": sum(1 for r in g_all_ratios if r == 0.0),
            "kernels_100pct_global_sace_affine": sum(1 for r in g_aff_ratios if r >= 1.0),
            "total_shared_mem_ops": tot_s,
            "eliminated_static_shared": el_sh,
            "shared_sace_agg_pct": round(100.0 * el_sh / max(tot_s, 1), 2),
            "total_local_mem_ops": tot_l,
            "eliminated_static_local": el_lo,
            "dynamic_fast_checks": dyn_f,
            "dynamic_scan_checks": dyn_s,
            "total_barriers": tot_b,
            "soft_barriers_rewritten": soft_b,
            "soft_barrier_demotion_pct": round(100.0 * soft_b / max(tot_b, 1), 2),
            "global_sace_failure_reasons": {
                "non_param_base": gf_npb,
                "non_param_base_pct": round(100.0 * gf_npb / gf_tot, 2),
                "non_affine_index": gf_nai,
                "non_affine_index_pct": round(100.0 * gf_nai / gf_tot, 2),
                "missing_bound_guard": gf_mbg,
                "missing_bound_guard_pct": round(100.0 * gf_mbg / gf_tot, 2),
                "s32_overflow": gf_s32,
                "s32_overflow_pct": round(100.0 * gf_s32 / gf_tot, 2),
                "alignment": gf_aln,
                "alignment_pct": round(100.0 * gf_aln / gf_tot, 2),
                "other": gf_oth,
                "other_pct": round(100.0 * gf_oth / gf_tot, 2),
            },
        },
        "ptx_line_expansion_dist": _dist(line_exp),
        "lazy_ptx_line_expansion_dist": _dist(lazy_line_exp),
        "naked_ptxas_ms_dist": _dist(naked_ptxas),
        "naked_ptxas_ms_dist_all_intercepted": _dist(naked_ptxas_all),
        "kg_ptxas_ms_dist": _dist(kg_ptxas),
        "lazy_ptxas_ms_dist": _dist(lazy_ptxas),
        "ptxas_compile_overhead_ratio_dist": _dist(ptxas_ratios),
        "lazy_ptxas_compile_overhead_ratio_dist": _dist(lazy_ptxas_ratios),
        "lazy_vs_eager_ptxas_speedup_dist": _dist(lazy_vs_eager_speedups),
    }
    print("[Tier-2 TritonBench Summary]", json.dumps(summary, indent=2))
    failures = [k for k in all_kernels if not k.get("ptxas_ok")]
    for f in failures[:5]:
        print("  [PTXAS FAIL]", f["file"], f.get("entry_names"), f.get("ptxas_err", "")[:180])

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(
            {
                "gpu_telemetry": gpu_telem,
                "summary": summary,
                "kernels": all_kernels,
                "files": file_results,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
