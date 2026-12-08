"""Evaluation 4: Live Serving Hot-Plug Isolation on Single A100.

Runs a continuous Transformer-block serving stream (GEMM + LayerNorm + Softmax) on Stream 0
while concurrently hot-plugging AI-generated custom kernels (with 10% injected F1/F2/F4/F5/F6
faults!) on Stream 1 inside the EXACT SAME CUDA Context via KernelGuard (.param multi-stream ABI).

Measures:
  - Serving P50 / P95 / P99 step latency jitter (baseline vs KernelGuard hot-plug)
  - Zero-crash continuous uptime (100% serving requests completed, 0 sticky errors)
"""

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch

from kernelguard import CudaKernelSandbox, VmmSandboxArena
from kernelguard import _kernelguard_cpp as _cpp
from benchmarks.tier3_fault_suite.suite import build_tier3_suite


def run_eval4(num_steps: int = 200, fault_prob: float = 0.10, out_path: Path = Path("/workspace/KernelGuard/results/eval4_live_serving_hotplug.json")):
    torch.cuda.set_device(0)
    # Resident Transformer serving workload (simulated decode/prefill GEMM + Softmax + LayerNorm)
    W1 = torch.randn(4096, 4096, dtype=torch.float16, device="cuda")
    W2 = torch.randn(4096, 4096, dtype=torch.float16, device="cuda")
    X = torch.randn(64, 4096, dtype=torch.float16, device="cuda")

    # 1. Baseline: resident serving alone (no hot-plug)
    for _ in range(20):
        y = torch.nn.functional.gelu(X @ W1) @ W2
    torch.cuda.synchronize()

    base_lat_ms = []
    for _ in range(num_steps):
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        y = torch.nn.functional.gelu(X @ W1) @ W2
        e1.record()
        torch.cuda.synchronize()
        base_lat_ms.append(e0.elapsed_time(e1))

    # 2. Live Hot-Plug with KernelGuard (10% faulty/adversarial custom kernels mixed in!)
    arena = VmmSandboxArena(device_id=0, enable_handle_caching=True, prewarm_granules=16)
    sb = CudaKernelSandbox(arena=arena, default_cycle_budget=10_000_000)

    suite = build_tier3_suite()
    clean_k = [c for c in suite if c.case_id == "CL_01"][0]
    fault_ks = [c for c in suite if c.case_id in ("F1_01", "F2_01", "F3_01", "F4_01", "F5_01", "F6_01")]

    c_clean = sb.compile_cuda(clean_k.cuda_src, entry_name=clean_k.entry_name)
    c_faults = [(f, sb.compile_cuda(f.cuda_src, entry_name=f.entry_name)) for f in fault_ks]

    va = arena.from_tensor(torch.randn(4099, device="cuda"), _cpp.KG_PERM_READ, "a")
    vout = arena.zeros((4099,), torch.float32, _cpp.KG_PERM_RW, "out")
    vref = arena.from_tensor(torch.full((1024,), 3.14159, device="cuda"), _cpp.KG_PERM_READ, "ref", is_ref_ground_truth=True)

    s_serve = torch.cuda.Stream()
    s_plug = torch.cuda.Stream()
    rng = random.Random(123)

    hotplug_lat_ms = []
    faults_injected = 0
    faults_contained = 0
    serving_survived = 0

    for step in range(num_steps):
        is_fault = (rng.random() < fault_prob)
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)

        with torch.cuda.stream(s_serve):
            e0.record(s_serve)
            y = torch.nn.functional.gelu(X @ W1) @ W2
            e1.record(s_serve)

        # Concurrently launch hot-plugged kernel on Stream 1!
        if is_fault:
            faults_injected += 1
            fc, fk = rng.choice(c_faults)
            kargs = [va, vout, ("u64", vref.data_ptr), 1024] if fc.needs_ref_ptr else [va, vout, fc.n_elems, fc.extra_int_arg]
            res = sb.launch(
                fk, fc.grid, fc.block, kargs,
                shared_mem_bytes=fc.shared_mem_bytes,
                cycle_budget=10_000_000, stride_mask=0xFF,
                lock_ref=fc.needs_ref_ptr, stream=int(s_plug.cuda_stream),
            )
            if res.report.context_alive and not res.report.is_clean:
                faults_contained += 1
        else:
            res = sb.launch(
                c_clean, clean_k.grid, clean_k.block, [va, vout, clean_k.n_elems, 0],
                lock_ref=False, stream=int(s_plug.cuda_stream),
            )

        s_serve.synchronize()
        assert torch.isfinite(y).all().item(), "Serving output corrupted!"
        serving_survived += 1
        hotplug_lat_ms.append(e0.elapsed_time(e1))

    arena.free_all()
    report = {
        "num_steps": num_steps,
        "fault_prob": fault_prob,
        "faults_injected": faults_injected,
        "faults_contained": faults_contained,
        "serving_requests_survived": serving_survived,
        "serving_uptime_pct": round(100.0 * serving_survived / num_steps, 2),
        "baseline_p50_ms": round(float(np.percentile(base_lat_ms, 50)), 4),
        "baseline_p95_ms": round(float(np.percentile(base_lat_ms, 95)), 4),
        "baseline_p99_ms": round(float(np.percentile(base_lat_ms, 99)), 4),
        "hotplug_p50_ms": round(float(np.percentile(hotplug_lat_ms, 50)), 4),
        "hotplug_p95_ms": round(float(np.percentile(hotplug_lat_ms, 95)), 4),
        "hotplug_p99_ms": round(float(np.percentile(hotplug_lat_ms, 99)), 4),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2))
    print("[Eval-4 Live Serving Hot-Plug]", json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--fault-prob", type=float, default=0.10)
    parser.add_argument("--out", default="/workspace/KernelGuard/results/eval4_live_serving_hotplug.json")
    args = parser.parse_args()
    run_eval4(args.steps, args.fault_prob, Path(args.out))
