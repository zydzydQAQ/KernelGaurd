"""Motivation Exp-M2 (Part 2): User-Space CUDA MPS Multi-Client Blast-Radius Contagion Experiment.

Runs purely in user-space (no sudo required!) using `nvidia-cuda-mps-control -d`:
  - Client A (Healthy Inference Worker) loops continuous matrix multiplications on GPU 0.
  - Client B (Untrusted AI Kernel) triggers a single cross-page illegal write (F2).
  - Measures whether Client A suffers collateral CUDA Sticky Error crash under MPS
    (expected: 100% contagion crash!) vs KernelGuard (0% contagion!).
"""

import argparse
import json
import multiprocessing as mp
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

import torch


def _mps_healthy_client(ready_ev, stop_ev, q: mp.Queue):
    try:
        torch.cuda.init()
        a = torch.randn(2048, 2048, device="cuda")
        b = torch.randn(2048, 2048, device="cuda")
        _ = a @ b
        torch.cuda.synchronize()
        ready_ev.set()
        iters = 0
        while not stop_ev.is_set():
            _ = a @ b
            torch.cuda.synchronize()
            iters += 1
        q.put({"status": "survived", "iters": iters})
    except Exception as e:
        q.put({"status": "crashed_by_contagion", "error": str(e)[:250]})


def _mps_faulty_client(use_kernelguard: bool, q: mp.Queue):
    try:
        src = R"""
extern "C" __global__ void wild_oob(float* out, int stride) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    out[(long long)idx * stride] = 42.0f;
}"""
        if use_kernelguard:
            from kernelguard import CudaKernelSandbox, VmmSandboxArena
            from kernelguard import _kernelguard_cpp as _cpp
            arena = VmmSandboxArena(device_id=0)
            sb = CudaKernelSandbox(arena=arena)
            k = sb.compile_cuda(src, entry_name="wild_oob")
            out = arena.empty((4096,), torch.float32, _cpp.KG_PERM_RW, "out")
            res = sb.launch(k, (2, 1, 1), (128, 1, 1), [out, 1048576], lock_ref=False)
            q.put({"status": "contained", "faults": res.report.fault_names, "alive": res.report.context_alive})
        else:
            from kernelguard.ptx_engine import compile_cuda_to_ptx, compile_ptx_to_cubin
            from kernelguard import _kernelguard_cpp as _cpp
            torch.cuda.init()
            ptx, _ = compile_cuda_to_ptx(src)
            cubin, _ = compile_ptx_to_cubin(ptx)
            mod = _cpp.DriverModule.load_data(cubin)
            out = torch.zeros(4096, device="cuda")
            mod.launch("wild_oob", (2, 1, 1), (128, 1, 1), 0, 0, [
                ("ptr", int(out.data_ptr())), ("i32", 1048576)
            ])
            rc = _cpp.check_cuda_context_health()
            q.put({"status": "faulted", "cu_rc": rc})
    except Exception as e:
        q.put({"status": "exception", "error": str(e)[:200]})


def run_mps_trial(use_kernelguard: bool) -> dict:
    mps_bin = shutil.which("nvidia-cuda-mps-control")
    if not mps_bin:
        return {"skipped": True, "reason": "nvidia-cuda-mps-control not found"}

    with tempfile.TemporaryDirectory(prefix="kg_mps_") as td:
        pipe_dir = os.path.join(td, "pipe")
        log_dir = os.path.join(td, "log")
        os.makedirs(pipe_dir)
        os.makedirs(log_dir)

        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = "0"
        env["CUDA_MPS_PIPE_DIRECTORY"] = pipe_dir
        env["CUDA_MPS_LOG_DIRECTORY"] = log_dir

        os.environ["CUDA_MPS_PIPE_DIRECTORY"] = pipe_dir
        os.environ["CUDA_MPS_LOG_DIRECTORY"] = log_dir

        # Start user-space MPS daemon
        subprocess.run([mps_bin, "-d"], env=env, check=True)
        time.sleep(0.5)
        try:
            ctx = mp.get_context("spawn")
            ready_ev = ctx.Event()
            stop_ev = ctx.Event()
            qa, qb = ctx.Queue(), ctx.Queue()
            pa = ctx.Process(target=_mps_healthy_client, args=(ready_ev, stop_ev, qa))
            pa.start()
            ready_ev.wait(timeout=15.0)

            pb = ctx.Process(target=_mps_faulty_client, args=(use_kernelguard, qb))
            pb.start()
            pb.join(timeout=15.0)
            time.sleep(0.5)
            stop_ev.set()
            pa.join(timeout=10.0)
            if pa.is_alive():
                pa.kill()
            res_a = qa.get() if not qa.empty() else {"status": "killed"}
            res_b = qb.get() if not qb.empty() else {"status": "killed"}
            return {"use_kernelguard": use_kernelguard, "healthy_client_a": res_a, "faulty_client_b": res_b}
        finally:
            subprocess.run([mps_bin], input="quit\n", text=True, env=env, capture_output=True)
            os.environ.pop("CUDA_MPS_PIPE_DIRECTORY", None)
            os.environ.pop("CUDA_MPS_LOG_DIRECTORY", None)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="/workspace/KernelGuard/results/exp_m2_mps_contagion.json")
    args = parser.parse_args()

    print("[Exp-M2 MPS] Running Trial 1: Naked F2 under CUDA MPS...")
    r_naked = run_mps_trial(use_kernelguard=False)
    print("  Naked under MPS:", r_naked)

    print("[Exp-M2 MPS] Running Trial 2: KernelGuard F2 under CUDA MPS...")
    r_kg = run_mps_trial(use_kernelguard=True)
    print("  KernelGuard under MPS:", r_kg)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"naked_mps": r_naked, "kernelguard_mps": r_kg}, indent=2))


if __name__ == "__main__":
    main()
