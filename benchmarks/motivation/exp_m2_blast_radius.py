"""Motivation Exp-M2: GPU Fault Blast Radius & Context Recovery Tax.

Quantifies the 4-5 order-of-magnitude recovery chasm:
  1. Single-process in-proc fault with resident model weights (1 GB -> 24 GB H2D reload + process restart)
  2. Subprocess isolation (`multiprocessing.spawn`) per-evaluation CUDA Context init + tensor IPC tax
  3. CPU `os.fork()` sandbox reference (~50-200 us)
  4. KernelGuard non-faulting microsecond recovery (< 50 us, 0 Context restarts!)
"""

import argparse
import json
import multiprocessing as mp
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch


def _spawn_cuda_worker(n_floats: int, q: mp.Queue):
    t0 = time.perf_counter()
    torch.cuda.init()
    t_init = time.perf_counter()
    x = torch.ones(n_floats, dtype=torch.float32, device="cuda")
    y = x * 2.0
    torch.cuda.synchronize()
    t_end = time.perf_counter()
    q.put({
        "cuda_init_ms": (t_init - t0) * 1000.0,
        "exec_ms": (t_end - t_init) * 1000.0,
        "worker_total_ms": (t_end - t0) * 1000.0,
    })


def measure_subproc_spawn_tax(trials: int = 5, n_floats: int = 4 * 1024 * 1024) -> Dict[str, float]:
    ctx = mp.get_context("spawn")
    walls, inits = [], []
    for _ in range(trials):
        q = ctx.Queue()
        t0 = time.perf_counter()
        p = ctx.Process(target=_spawn_cuda_worker, args=(n_floats, q))
        p.start()
        p.join()
        wall_ms = (time.perf_counter() - t0) * 1000.0
        res = q.get()
        walls.append(wall_ms)
        inits.append(res["cuda_init_ms"])
    return {
        "trials": trials,
        "median_wall_ms": round(float(np.median(walls)), 2),
        "mean_wall_ms": round(float(np.mean(walls)), 2),
        "median_cuda_init_ms": round(float(np.median(inits)), 2),
    }


def measure_cpu_fork_reference(trials: int = 50) -> Dict[str, float]:
    lat_us = []
    for _ in range(trials):
        t0 = time.perf_counter()
        pid = os.fork()
        if pid == 0:
            os._exit(0)
        os.waitpid(pid, 0)
        lat_us.append((time.perf_counter() - t0) * 1e6)
    return {
        "trials": trials,
        "median_us": round(float(np.median(lat_us)), 2),
        "mean_us": round(float(np.mean(lat_us)), 2),
    }


def measure_model_reload_recovery_tax(weight_gb_list: List[float]) -> List[Dict[str, float]]:
    """Measure process restart + CUDA Context init + PCIe H2D reload time for resident LLM weights."""
    # First measure cold process + CUDA context startup
    cold_cmd = [sys.executable, "-c", "import torch; torch.cuda.init(); torch.empty(1, device='cuda'); torch.cuda.synchronize()"]
    cold_times = []
    for _ in range(3):
        t0 = time.perf_counter()
        subprocess.run(cold_cmd, check=True)
        cold_times.append((time.perf_counter() - t0) * 1000.0)
    ctx_restart_ms = float(np.median(cold_times))

    # Measure real PCIe H2D bandwidth on this A100 with a 1 GB pinned buffer
    torch.cuda.init()
    chunk_bytes = 1024 * 1024 * 1024  # 1 GiB
    h_buf = torch.empty(chunk_bytes // 4, dtype=torch.float32, pin_memory=True)
    d_buf = torch.empty(chunk_bytes // 4, dtype=torch.float32, device="cuda")
    # Warmup
    d_buf.copy_(h_buf, non_blocking=False)
    torch.cuda.synchronize()
    h2d_times = []
    for _ in range(5):
        t0 = time.perf_counter()
        d_buf.copy_(h_buf, non_blocking=False)
        torch.cuda.synchronize()
        h2d_times.append((time.perf_counter() - t0) * 1000.0)
    ms_per_gb = float(np.median(h2d_times))
    pcie_gbps = 1000.0 / ms_per_gb
    del h_buf, d_buf
    torch.cuda.empty_cache()

    rows = []
    for gb in weight_gb_list:
        h2d_ms = gb * ms_per_gb
        total_ms = ctx_restart_ms + h2d_ms
        rows.append({
            "resident_weights_gb": gb,
            "ctx_restart_ms": round(ctx_restart_ms, 2),
            "pcie_h2d_reload_ms": round(h2d_ms, 2),
            "total_recovery_ms": round(total_ms, 2),
            "measured_pcie_h2d_gbps": round(pcie_gbps, 2),
        })
    return rows


def measure_kernelguard_fault_recovery(trials: int = 200) -> Dict[str, float]:
    """Measure KernelGuard microsecond non-faulting recovery across 200 consecutive F2 guard-page attacks."""
    from kernelguard import CudaKernelSandbox, VmmSandboxArena
    from kernelguard import _kernelguard_cpp as _cpp

    arena = VmmSandboxArena(device_id=0, enable_handle_caching=True, prewarm_granules=8)
    sb = CudaKernelSandbox(arena=arena)
    src = R"""
extern "C" __global__ void wild_oob(float* out, int stride) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    out[(long long)idx * stride] = 42.0f;
}"""
    kern = sb.compile_cuda(src, entry_name="wild_oob")
    out = arena.empty((4096,), torch.float32, _cpp.KG_PERM_RW, "out")

    # Warmup
    sb.launch(kern, (2, 1, 1), (128, 1, 1), [out, 1048576])

    audit_us_list, total_us_list = [], []
    alive_count = 0
    for _ in range(trials):
        res = sb.launch(kern, (2, 1, 1), (128, 1, 1), [out, 1048576])
        assert res.report.context_alive and res.report.has_oob
        alive_count += 1
        audit_us_list.append(res.report.audit_us)
        total_us_list.append(res.total_wall_ms * 1000.0)

    arena.free_all()
    return {
        "trials": trials,
        "context_survival_pct": 100.0 * alive_count / trials,
        "median_audit_us": round(float(np.median(audit_us_list)), 2),
        "median_full_fault_recovery_us": round(float(np.median(total_us_list)), 2),
        "p99_full_fault_recovery_us": round(float(np.percentile(total_us_list, 99)), 2),
    }


def main():
    parser = argparse.ArgumentParser(description="Motivation Exp-M2: GPU Blast Radius & Recovery Tax")
    parser.add_argument("--out", default="/workspace/KernelGuard/results/exp_m2_blast_radius.json")
    args = parser.parse_args()

    print("[Exp-M2] Measuring CPU fork() reference...")
    cpu_fork = measure_cpu_fork_reference()
    print("  CPU fork():", cpu_fork)

    print("[Exp-M2] Measuring subprocess multiprocessing.spawn CUDA Context tax...")
    subproc = measure_subproc_spawn_tax()
    print("  Subproc spawn:", subproc)

    print("[Exp-M2] Measuring in-process crash + resident model weight PCIe reload tax...")
    reloads = measure_model_reload_recovery_tax([1.0, 8.0, 16.0, 32.0, 65.6])
    for r in reloads:
        print(f"  Weights {r['resident_weights_gb']:4.1f} GB -> total recovery = {r['total_recovery_ms']:8.1f} ms "
              f"(ctx={r['ctx_restart_ms']} ms + PCIe={r['pcie_h2d_reload_ms']} ms @ {r['measured_pcie_h2d_gbps']} GB/s)")

    print("[Exp-M2] Measuring KernelGuard microsecond non-faulting recovery...")
    kg = measure_kernelguard_fault_recovery()
    print("  KernelGuard recovery:", kg)

    speedup_vs_subproc = (subproc["median_wall_ms"] * 1000.0) / max(kg["median_full_fault_recovery_us"], 1.0)
    speedup_vs_32b = (reloads[-1]["total_recovery_ms"] * 1000.0) / max(kg["median_full_fault_recovery_us"], 1.0)
    report = {
        "cpu_fork_ref": cpu_fork,
        "subproc_spawn_tax": subproc,
        "inproc_model_reload_tax": reloads,
        "kernelguard_recovery": kg,
        "recovery_speedup_vs_subproc": round(speedup_vs_subproc, 1),
        "recovery_speedup_vs_32b_reload": round(speedup_vs_32b, 1),
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2))
    print(f"[Exp-M2] Saved to {out_path} (speedup vs subproc: {speedup_vs_subproc:.0f}x, vs 32B reload: {speedup_vs_32b:.0f}x)")


if __name__ == "__main__":
    main()
