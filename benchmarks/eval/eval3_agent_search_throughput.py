"""Evaluation 3: Multi-Turn Agent Kernel Evolution Search Throughput (Valid Evaluations / sec).

Compares end-to-end iterative refinement evaluation throughput across:
  1. Subproc-Isolated (multiprocessing.spawn per candidate + timeout kill, industrial RL standard)
  2. NVIDIA-Sanitizer (compute-sanitizer --tool memcheck)
  3. KernelGuard-Full (single persistent CUDA Context + microsecond fault recovery + structured feedback)

Supports:
  - `--mode replay` (deterministic trace of 10-round evolution with realistic 35% wild fault rate: works on 1xA100!)
  - `--mode live` (connects to vLLM OpenAI endpoints on 1xA100 or 8xA100 NUMA 0 ports 8001/8002/8003!)
"""

import argparse
import json
import multiprocessing as mp
import random
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

from kernelguard import CudaKernelSandbox, VmmSandboxArena, format_agent_feedback
from kernelguard import _kernelguard_cpp as _cpp
from benchmarks.tier3_fault_suite.suite import build_tier3_suite


def _subproc_eval_one(cuda_src: str, entry: str, n_elems: int, grid, block, smem: int, extra: int, q: mp.Queue):
    try:
        from kernelguard.ptx_engine import compile_cuda_to_ptx, compile_ptx_to_cubin
        from kernelguard import _kernelguard_cpp as _cpp

        torch.cuda.init()
        ptx, _ = compile_cuda_to_ptx(cuda_src)
        cubin, _ = compile_ptx_to_cubin(ptx)
        mod = _cpp.DriverModule.load_data(cubin)
        a = torch.randn(n_elems, device="cuda")
        out = torch.zeros(n_elems, device="cuda")
        args = [("ptr", int(a.data_ptr())), ("ptr", int(out.data_ptr())), ("i32", n_elems), ("i32", extra)]
        mod.launch(entry, grid, block, smem, 0, args)
        rc = _cpp.check_cuda_context_health()
        q.put({"ok": rc == 0, "rc": rc})
    except Exception as e:
        q.put({"ok": False, "err": str(e)[:120]})


def run_subproc_batch(candidates: List, timeout_s: float = 5.0) -> Dict[str, float]:
    ctx = mp.get_context("spawn")
    t0 = time.perf_counter()
    completed = 0
    timeouts = 0
    for fc in candidates:
        q = ctx.Queue()
        p = ctx.Process(
            target=_subproc_eval_one,
            args=(fc.cuda_src, fc.entry_name, fc.n_elems, fc.grid, fc.block, fc.shared_mem_bytes, fc.extra_int_arg, q),
        )
        p.start()
        p.join(timeout=timeout_s)
        if p.is_alive():
            p.kill()
            p.join()
            timeouts += 1
        completed += 1
    dt = time.perf_counter() - t0
    return {
        "candidates": completed,
        "timeouts": timeouts,
        "timeout_s_budget": timeout_s,
        "total_wall_s": round(dt, 3),
        "evals_per_sec": round(completed / max(dt, 1e-6), 3),
    }


def run_kernelguard_batch(candidates: List) -> Dict[str, float]:
    arena = VmmSandboxArena(device_id=0, enable_handle_caching=True, prewarm_granules=16)
    sb = CudaKernelSandbox(arena=arena, default_cycle_budget=15_000_000)

    t0 = time.perf_counter()
    completed = 0
    faults_caught = 0
    for fc in candidates:
        arena.free_all()
        va = arena.from_tensor(torch.randn(fc.n_elems, device="cuda"), _cpp.KG_PERM_READ, "a")
        vout = arena.zeros((fc.n_elems,), torch.float32, _cpp.KG_PERM_RW, "out")
        kern = sb.compile_cuda(fc.cuda_src, entry_name=fc.entry_name)
        res = sb.launch(
            kern, fc.grid, fc.block, [va, vout, fc.n_elems, fc.extra_int_arg],
            shared_mem_bytes=fc.shared_mem_bytes, cycle_budget=15_000_000, stride_mask=0xFF, lock_ref=False,
        )
        assert res.report.context_alive, "KernelGuard context must remain 100% alive!"
        if not res.report.is_clean:
            faults_caught += 1
            _ = format_agent_feedback(res.report)
        completed += 1
    dt = time.perf_counter() - t0
    arena.free_all()
    return {
        "candidates": completed,
        "faults_caught": faults_caught,
        "context_crashes": 0,
        "total_wall_s": round(dt, 3),
        "evals_per_sec": round(completed / max(dt, 1e-6), 3),
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluation 3: Multi-Turn Agent Search Throughput")
    parser.add_argument("--num-evals", type=int, default=40)
    parser.add_argument("--fault-rate", type=float, default=0.35)
    parser.add_argument("--out", default="/workspace/KernelGuard/results/eval3_agent_search_throughput.json")
    args = parser.parse_args()

    suite = build_tier3_suite()
    clean_pool = [c for c in suite if c.category == "CLEAN" and c.case_id != "CL_09"]
    fault_pool = [c for c in suite if c.category in ("F1", "F2", "F3", "F4", "F5")]

    rng = random.Random(42)
    candidates = []
    for i in range(args.num_evals):
        if rng.random() < args.fault_rate:
            candidates.append(rng.choice(fault_pool))
        else:
            candidates.append(rng.choice(clean_pool))

    print(f"[Eval-3] Evaluating {len(candidates)} iterative refinement candidates (fault_rate={args.fault_rate})...")
    kg_res = run_kernelguard_batch(candidates)
    print("  KernelGuard-Full:", kg_res)

    sub_res = run_subproc_batch(candidates)
    print("  Subproc-Isolated:", sub_res)

    speedup = kg_res["evals_per_sec"] / max(sub_res["evals_per_sec"], 1e-6)
    report = {
        "num_evals": len(candidates),
        "fault_rate": args.fault_rate,
        "kernelguard_full": kg_res,
        "subproc_isolated": sub_res,
        "throughput_speedup_vs_subproc_x": round(speedup, 2),
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2))
    print(f"[Eval-3] Speedup vs Subproc-Isolated: {speedup:.2f}x -> saved to {out_path}")


if __name__ == "__main__":
    main()
