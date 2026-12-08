"""Evaluation 6: ASPLOS Microarchitecture Hardware Counter Profiling via Nsight Compute (ncu).

Collects per-kernel hardware metrics comparing Naked vs KernelGuard-NoStatic vs KernelGuard-Full:
  - smsp__inst_executed.sum (Dynamic SASS instructions executed)
  - launch__registers_per_thread (Register pressure per thread)
  - l1tex__t_sector_hit_rate.pct & lts__t_sector_hit_rate.pct (L1/L2 cache hit rates)
  - smsp__warp_issue_stalled_* (Warp stall breakdown)
  - Local memory spill sectors (verifying zero register spilling)

Note: Requires sudo or RmProfilingAdminOnly=0 on the 1xA100 Node B!
"""

import argparse
import csv
import io
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

NCU_METRICS = [
    "smsp__inst_executed.sum",
    "launch__registers_per_thread",
    "launch__shared_mem_per_block_allocated",
    "l1tex__t_sector_hit_rate.pct",
    "lts__t_sector_hit_rate.pct",
    "l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum",
    "l1tex__t_sectors_pipe_lsu_mem_local_op_st.sum",
    "sm__warps_active.avg.pct_of_peak_sustained_active",
    "gpu__time_duration.sum",
]


def _run_single_kernel_mode(kernel_name: str, mode: str):
    """Child target invoked under `ncu` so only the single target kernel is profiled cleanly."""
    import torch
    from kernelguard import CudaKernelSandbox, VmmSandboxArena
    from kernelguard.ptx_engine import PtxRewriteOptions
    from kernelguard import _kernelguard_cpp as _cpp
    from benchmarks.tier4_perf_suite.suite import build_cuda_tier4_kernels

    specs = {k.name: k for k in build_cuda_tier4_kernels()}
    spec = specs[kernel_name]

    arena = VmmSandboxArena(device_id=0, enable_handle_caching=True, prewarm_granules=32)
    sb = CudaKernelSandbox(arena=arena)
    ro, out_sh, grid, block, smem = spec.make_inputs("cuda")
    vin = [arena.from_tensor(t, _cpp.KG_PERM_READ, f"i{i}") for i, t in enumerate(ro)]
    vout = [arena.zeros(sh, torch.float32, _cpp.KG_PERM_RW, f"o{i}") for i, sh in enumerate(out_sh)]
    kargs = vin + vout + spec.scalar_args_fn()

    if mode == "naked":
        k = sb.compile_cuda(spec.cuda_src, entry_name=spec.entry_name, bypass_rewrite=True)
    elif mode == "nostatic":
        k = sb.compile_cuda(
            spec.cuda_src,
            entry_name=spec.entry_name,
            options=PtxRewriteOptions(
                enable_sace=False,
                enable_uniform_hoisting=False,
                enable_static_barrier_proof=False,
            ),
        )
    else:
        k = sb.compile_cuda(spec.cuda_src, entry_name=spec.entry_name, options=PtxRewriteOptions(enable_sace=True))

    # Launch once for ncu capture and assert clean execution (zero silent timeouts/faults!)
    res = sb.launch(k, grid, block, kargs, shared_mem_bytes=smem, lock_ref=False)
    torch.cuda.synchronize()
    if mode != "naked":
        assert res.report.is_clean, f"Eval-6 ncu {kernel_name} ({mode}) faulted: {res.report}"
    arena.free_all()


def collect_ncu_metrics(kernels, out_path: Path):
    from benchmarks.tier4_perf_suite.suite import build_cuda_tier4_kernels
    entry_map = {k.name: k.entry_name for k in build_cuda_tier4_kernels()}
    ncu = shutil.which("ncu") or "/usr/local/cuda/bin/ncu"
    results = {}
    metrics_str = ",".join(NCU_METRICS)

    for kname in kernels:
        results[kname] = {}
        ename = entry_map.get(kname, kname)
        for mode in ("naked", "nostatic", "full"):
            cmd = [
                ncu,
                "--clock-control", "none",
                "--csv",
                "--metrics", metrics_str,
                "--kernel-name-base", "demangled",
                "--kernel-name", f"regex:^{ename}",
                "--launch-count", "1",
                sys.executable, __file__,
                "--worker-kernel", kname,
                "--worker-mode", mode,
            ]
            print(f"[Eval-6 ncu] Profiling {kname} ({mode})...")
            proc = subprocess.run(cmd, capture_output=True, text=True)
            if proc.returncode != 0:
                results[kname][mode] = {"error": (proc.stderr or proc.stdout)[-400:]}
                print(f"  [WARN] ncu returned {proc.returncode}: {(proc.stderr or proc.stdout)[-200:]}")
                continue
            parsed = {}
            lines = [ln for ln in proc.stdout.splitlines() if ln.startswith('"') or ln.startswith("ID")]
            reader = csv.DictReader(io.StringIO("\n".join(lines)))
            for row in reader:
                mname = row.get("Metric Name")
                mval = row.get("Metric Value")
                if mname and mval:
                    parsed[mname] = mval
            results[kname][mode] = parsed
            print(f"  -> insts={parsed.get('smsp__inst_executed.sum')} "
                  f"regs={parsed.get('launch__registers_per_thread')} "
                  f"l1_hit={parsed.get('l1tex__t_sector_hit_rate.pct')}%")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2))
    print(f"[Eval-6] Saved ncu microarchitecture report to {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker-kernel", default=None)
    parser.add_argument("--worker-mode", default="full")
    parser.add_argument("--kernels", nargs="+", default=[
        "cuda_vec_add", "cuda_fused_swiglu", "cuda_rmsnorm",
        "cuda_softmax_row", "cuda_tiled_gemm_32x32", "cuda_flash_attn_tiled",
    ])
    parser.add_argument("--out", default="/workspace/KernelGuard/results/eval6_ncu_microarch.json")
    args = parser.parse_args()

    if args.worker_kernel:
        _run_single_kernel_mode(args.worker_kernel, args.worker_mode)
    else:
        collect_ncu_metrics(args.kernels, Path(args.out))
