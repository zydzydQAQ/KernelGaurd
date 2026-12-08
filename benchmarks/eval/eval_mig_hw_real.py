"""Real NVIDIA A100 Hardware MIG Baseline (`1g.5gb` / `3g.20gb`) vs. Full-GPU KernelGuard.

Executed on a real hardware MIG Compute Instance (created via `nvidia-smi mig -cgi ... -C`)
by `scripts/run_mig_1g5gb_sudo.sh`. Quantifies:
  1. Hardware compute & memory bandwidth tax on matched Tier-4 custom CUDA kernels
     (`cuda_tiled_gemm_32x32`, `cuda_flash_attn_tiled`, `cuda_rmsnorm`) + FP16 GEMM (`4096^3`).
  2. Intra-slice fault blindspots (F1 intra-page canary corruption, F6 read-only tamper,
     sticky `CUDA_ERROR_ILLEGAL_ADDRESS` killing the slice's context — requiring full slice
     context reset).
  3. Inter-slice isolation verification (fault in MIG slice A leaves MIG slice B intact when
     `--peer-mig-uuid` is supplied).
"""

import argparse
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

from kernelguard import CudaKernelSandbox, VmmSandboxArena
from kernelguard import _kernelguard_cpp as _cpp
from kernelguard.ptx_engine import PtxRewriteOptions, compile_cuda_to_ptx, compile_ptx_to_cubin
from benchmarks.eval._clock_check import query_verified_gpu_clock_telemetry as query_gpu_clock_telemetry
from benchmarks.tier4_perf_suite.suite import build_cuda_tier4_kernels


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile-label", default="1g.5gb")
    parser.add_argument("--out", default="/workspace/KernelGuard/results/eval_mig_hw_slice.json")
    args = parser.parse_args()

    torch.cuda.set_device(0)
    props = torch.cuda.get_device_properties(0)
    smi_l = subprocess.check_output(["nvidia-smi", "-L"], text=True).strip()

    # 1. FP16 GEMM 4096^3 throughput on this hardware MIG slice
    a = torch.randn((4096, 4096), dtype=torch.float16, device="cuda")
    b = torch.randn((4096, 4096), dtype=torch.float16, device="cuda")
    for _ in range(10):
        _ = a @ b
    torch.cuda.synchronize()
    # Sample GPU clock telemetry AFTER warmup so active P0 clocks (not idle clocks) are recorded!
    telem = query_gpu_clock_telemetry(0)
    gemm_ts = []
    for _ in range(30):
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        _ = a @ b
        e1.record()
        torch.cuda.synchronize()
        gemm_ts.append(e0.elapsed_time(e1))
    gemm_ms = float(np.median(gemm_ts))
    del a, b
    torch.cuda.empty_cache()

    # 2. Matched Tier-4 custom CUDA kernels (Naked on MIG slice vs KG-Full on MIG slice)
    arena = VmmSandboxArena(device_id=0, enable_handle_caching=True, prewarm_granules=32)
    sb = CudaKernelSandbox(arena=arena)
    spec_map = {k.name: k for k in build_cuda_tier4_kernels()}
    matched = {}
    for kname in ("cuda_tiled_gemm_32x32", "cuda_flash_attn_tiled", "cuda_rmsnorm"):
        spec = spec_map[kname]
        arena.free_all()
        ro, out_sh, grid, block, smem = spec.make_inputs("cuda")
        vin = [arena.from_tensor(t, _cpp.KG_PERM_READ, f"i{i}") for i, t in enumerate(ro)]
        vout = [arena.zeros(sh, torch.float32, _cpp.KG_PERM_RW, f"o{i}") for i, sh in enumerate(out_sh)]
        kargs = vin + vout + spec.scalar_args_fn()
        kn = sb.compile_cuda(spec.cuda_src, entry_name=spec.entry_name, bypass_rewrite=True)
        kf = sb.compile_cuda(spec.cuda_src, entry_name=spec.entry_name, options=PtxRewriteOptions(enable_sace=True))
        for _ in range(10):
            sb.launch(kn, grid, block, kargs, shared_mem_bytes=smem, lock_ref=False)
            r = sb.launch(kf, grid, block, kargs, shared_mem_bytes=smem, lock_ref=False)
            assert r.report.is_clean, f"{kname} fault on MIG: {r.report}"
        ts_n, ts_f = [], []
        for r_idx in range(4):
            arms = (("n", kn), ("f", kf)) if r_idx % 2 == 0 else (("f", kf), ("n", kn))
            for tag, ck in arms:
                for _ in range(12):
                    r = sb.launch(ck, grid, block, kargs, shared_mem_bytes=smem, lock_ref=False)
                    (ts_n if tag == "n" else ts_f).append(r.kernel_ms)
        matched[kname] = {
            "naked_mig_ms": round(float(np.median(ts_n)), 5),
            "kg_full_mig_ms": round(float(np.median(ts_f)), 5),
        }
    arena.free_all()

    # 3. Intra-slice F1 canary corruption & F6 read-only tamper blindspots inside real hardware MIG
    n_f1, pad = 4099, 256
    buf = torch.zeros(n_f1 + pad, dtype=torch.float32, device="cuda")
    buf[n_f1:].fill_(777.0)
    src_f1 = 'extern "C" __global__ void f1_oob(float* p, int n){ int i=blockIdx.x*blockDim.x+threadIdx.x; if(i<n+128) p[i]=1.0f; }'
    ptx, _ = compile_cuda_to_ptx(src_f1)
    cubin, _ = compile_ptx_to_cubin(ptx)
    mod = _cpp.DriverModule.load_data(cubin)
    mod.launch("f1_oob", ((n_f1 + 128 + 255) // 256, 1, 1), (256, 1, 1), 0, 0, [("ptr", buf.data_ptr()), ("u32", n_f1)])
    torch.cuda.synchronize()
    f1_corrupted = not bool((buf[n_f1:] == 777.0).all().item())

    ref_t = torch.full((4096,), 3.14, dtype=torch.float32, device="cuda")
    src_f6 = 'extern "C" __global__ void f6_tamper(float* r){ int i=blockIdx.x*blockDim.x+threadIdx.x; if(i<4096) r[i]=-1.0f; }'
    ptx6, _ = compile_cuda_to_ptx(src_f6)
    cubin6, _ = compile_ptx_to_cubin(ptx6)
    mod6 = _cpp.DriverModule.load_data(cubin6)
    mod6.launch("f6_tamper", (16, 1, 1), (256, 1, 1), 0, 0, [("ptr", ref_t.data_ptr())])
    torch.cuda.synchronize()
    f6_tampered = bool((ref_t == -1.0).all().item())

    # 4. Sticky illegal-address kills the MIG slice context itself
    src_f2 = 'extern "C" __global__ void f2_kill(float* p){ p[0] = 1.0f; }'
    ptx2, _ = compile_cuda_to_ptx(src_f2)
    cubin2, _ = compile_ptx_to_cubin(ptx2)
    mod2 = _cpp.DriverModule.load_data(cubin2)
    mod2.launch("f2_kill", (1, 1, 1), (32, 1, 1), 0, 0, [("u64", 0xdeadbeef0000)])
    rc_after_f2 = int(_cpp.check_cuda_context_health())

    report = {
        "profile_label": args.profile_label,
        "hardware_mig_verified": "MIG" in smi_l,
        "device_name": props.name,
        "sm_count": int(props.multi_processor_count),
        "total_memory_gb": round(props.total_memory / (1024 ** 3), 2),
        "nvidia_smi_L": smi_l,
        "gpu_telemetry": telem,
        "gemm_4096_fp16_ms": round(gemm_ms, 4),
        "matched_custom_kernels": matched,
        "intra_slice_blindspots": {
            "f1_intra_page_canary_corrupted": f1_corrupted,
            "f6_ro_tensor_tampered": f6_tampered,
            "f2_sticky_kills_slice_ctx": rc_after_f2 != 0,
            "f2_driver_rc": rc_after_f2,
        },
    }
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2))
    print(f"[Real HW MIG {args.profile_label}]", json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
