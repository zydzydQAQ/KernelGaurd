"""Motivation Exp-M3: Quantifying the Defense Impossibility Triangle.

Compares on representative kernels:
  - Naked-InProc (baseline)
  - NVIDIA compute-sanitizer --tool memcheck
  - NVIDIA compute-sanitizer --tool synccheck
  - Subproc-Isolated (multiprocessing.spawn)
  - KernelGuard-NoStatic (ablation)
  - KernelGuard-Full (SACE + Predicated SFI + CUDA VMM)
"""

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

import numpy as np
import torch


def _find_sanitizer() -> str:
    for p in ["/usr/local/cuda/bin/compute-sanitizer", "/usr/local/cuda-12.4/bin/compute-sanitizer"]:
        if os.path.isfile(p):
            return p
    found = shutil.which("compute-sanitizer")
    if found:
        return found
    raise FileNotFoundError("compute-sanitizer not found")


def _run_sanitizer_on_harness(harness: str, tool: str, timeout_s: int = 240) -> Dict[str, float]:
    """Compile and run a standalone CUDA binary naked vs. under compute-sanitizer, extracting per-kernel ms."""
    nvcc = shutil.which("nvcc") or "/usr/local/cuda/bin/nvcc"
    san = _find_sanitizer()
    with tempfile.TemporaryDirectory(prefix="kg_san_") as td:
        cu_f = os.path.join(td, "bench.cu")
        bin_f = os.path.join(td, "bench")
        Path(cu_f).write_text(harness)
        subprocess.run([nvcc, "-O3", "-arch=sm_80", cu_f, "-o", bin_f], check=True, capture_output=True)

        # Measure naked first
        t0 = time.perf_counter()
        p_naked = subprocess.run([bin_f], check=True, capture_output=True, text=True, timeout=120)
        naked_wall_ms = (time.perf_counter() - t0) * 1000.0
        naked_ms = float(p_naked.stdout.split("KERNEL_MS=")[1].splitlines()[0])

        # Measure under compute-sanitizer
        cmd = [san, "--tool", tool, bin_f]
        t0 = time.perf_counter()
        p_san = subprocess.run(cmd, check=True, capture_output=True, text=True, timeout=timeout_s)
        san_wall_ms = (time.perf_counter() - t0) * 1000.0
        san_ms = float(p_san.stdout.split("KERNEL_MS=")[1].splitlines()[0])

    return {
        "naked_kernel_ms": round(naked_ms, 5),
        "sanitizer_kernel_ms": round(san_ms, 5),
        "slowdown_x": round(san_ms / max(naked_ms, 1e-6), 2),
        "naked_wall_ms": round(naked_wall_ms, 2),
        "sanitizer_wall_ms": round(san_wall_ms, 2),
    }


def _make_1d_harness(cuda_src: str, entry_name: str, n_elems: int, iters: int = 10) -> str:
    return f"""
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
{cuda_src}
int main() {{
    int N = {n_elems};
    std::vector<float> h(N, 0.25f);
    float *a, *b, *c;
    cudaMalloc(&a, (size_t)N * sizeof(float));
    cudaMalloc(&b, (size_t)N * sizeof(float));
    cudaMalloc(&c, (size_t)N * sizeof(float));
    cudaMemcpy(a, h.data(), (size_t)N * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(b, h.data(), (size_t)N * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemset(c, 0, (size_t)N * sizeof(float));
    dim3 blk(256), grd((N + 255) / 256);
    {entry_name}<<<grd, blk>>>(a, b, c, N);
    cudaDeviceSynchronize();
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0); cudaEventCreate(&e1);
    cudaEventRecord(e0);
    for (int i = 0; i < {iters}; ++i) {entry_name}<<<grd, blk>>>(a, b, c, N);
    cudaEventRecord(e1);
    cudaEventSynchronize(e1);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, e0, e1);
    printf("KERNEL_MS=%.6f\\n", ms / {iters});
    cudaFree(a); cudaFree(b); cudaFree(c);
    return 0;
}}
"""


def _make_gemm_harness(cuda_src: str, entry_name: str, M: int, N: int, K: int, iters: int = 5) -> str:
    return f"""
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
{cuda_src}
int main() {{
    int M = {M}, N = {N}, K = {K};
    std::vector<float> hA((size_t)M * K, 0.02f), hB((size_t)K * N, 0.03f);
    float *A, *B, *C;
    cudaMalloc(&A, (size_t)M * K * sizeof(float));
    cudaMalloc(&B, (size_t)K * N * sizeof(float));
    cudaMalloc(&C, (size_t)M * N * sizeof(float));
    cudaMemcpy(A, hA.data(), (size_t)M * K * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(B, hB.data(), (size_t)K * N * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemset(C, 0, (size_t)M * N * sizeof(float));
    dim3 blk(32, 32), grd(N / 32, M / 32);
    {entry_name}<<<grd, blk>>>(A, B, C, M, N, K);
    cudaDeviceSynchronize();
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0); cudaEventCreate(&e1);
    cudaEventRecord(e0);
    for (int i = 0; i < {iters}; ++i) {entry_name}<<<grd, blk>>>(A, B, C, M, N, K);
    cudaEventRecord(e1);
    cudaEventSynchronize(e1);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, e0, e1);
    printf("KERNEL_MS=%.6f\\n", ms / {iters});
    cudaFree(A); cudaFree(B); cudaFree(C);
    return 0;
}}
"""


def _make_flash_attn_harness(cuda_src: str, entry_name: str, BH: int, SEQ: int, HEAD_DIM: int, iters: int = 3) -> str:
    scale = 1.0 / math.sqrt(float(HEAD_DIM))
    return f"""
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
{cuda_src}
int main() {{
    int BH = {BH}, SEQ = {SEQ}, HD = {HEAD_DIM};
    float scale = {scale:.8f}f;
    size_t elems = (size_t)BH * SEQ * HD;
    std::vector<float> h(elems, 0.05f);
    float *Q, *K, *V, *O;
    cudaMalloc(&Q, elems * sizeof(float));
    cudaMalloc(&K, elems * sizeof(float));
    cudaMalloc(&V, elems * sizeof(float));
    cudaMalloc(&O, elems * sizeof(float));
    cudaMemcpy(Q, h.data(), elems * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(K, h.data(), elems * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(V, h.data(), elems * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemset(O, 0, elems * sizeof(float));
    dim3 blk(HD), grd(SEQ, BH);
    {entry_name}<<<grd, blk>>>(Q, K, V, O, SEQ, HD, scale);
    cudaDeviceSynchronize();
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0); cudaEventCreate(&e1);
    cudaEventRecord(e0);
    for (int i = 0; i < {iters}; ++i) {entry_name}<<<grd, blk>>>(Q, K, V, O, SEQ, HD, scale);
    cudaEventRecord(e1);
    cudaEventSynchronize(e1);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, e0, e1);
    printf("KERNEL_MS=%.6f\\n", ms / {iters});
    cudaFree(Q); cudaFree(K); cudaFree(V); cudaFree(O);
    return 0;
}}
"""


def main():
    parser = argparse.ArgumentParser(description="Motivation Exp-M3: Defense Impossibility Triangle")
    parser.add_argument("--out", default="/workspace/KernelGuard/results/exp_m3_impossibility_triangle.json")
    parser.add_argument("--require-locked-clocks", action="store_true",
                        help="Fail fast if GPU SM clocks are not hardware-locked")
    args = parser.parse_args()

    from kernelguard import CudaKernelSandbox, VmmSandboxArena
    from kernelguard.ptx_engine import PtxRewriteOptions
    from kernelguard import _kernelguard_cpp as _cpp
    from benchmarks.eval._clock_check import query_verified_gpu_clock_telemetry as query_gpu_clock_telemetry

    N = 4 * 1024 * 1024
    GEMM_M, GEMM_N, GEMM_K = 1024, 1024, 1024
    FA_BH, FA_SEQ, FA_HD = 8, 512, 64

    VEC_ADD_SRC = R"""
extern "C" __global__ void vec_add(const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ c, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) c[idx] = a[idx] + b[idx];
}"""
    SWIGLU_SRC = R"""
extern "C" __global__ void swiglu(const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ c, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        float g = a[idx];
        c[idx] = (g / (1.0f + expf(-g))) * b[idx];
    }
}"""
    STENCIL_SRC = R"""
extern "C" __global__ void stencil(const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ c, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        float l = (idx > 0) ? a[idx - 1] : 0.0f;
        float r = (idx + 1 < N) ? a[idx + 1] : 0.0f;
        c[idx] = 0.25f * l + 0.5f * a[idx] + 0.25f * r + b[idx];
    }
}"""
    TILED_GEMM_SRC = R"""
extern "C" __global__ __launch_bounds__(1024)
void tiled_gemm_32(const float* __restrict__ A, const float* __restrict__ B, float* __restrict__ C, int M, int N, int K) {
    __shared__ float As[32][33];
    __shared__ float Bs[32][33];
    int row = blockIdx.y * 32 + threadIdx.y;
    int col = blockIdx.x * 32 + threadIdx.x;
    float acc = 0.0f;
    for (int t = 0; t < K; t += 32) {
        As[threadIdx.y][threadIdx.x] = (row < M && (t + threadIdx.x) < K) ? A[row * K + t + threadIdx.x] : 0.0f;
        Bs[threadIdx.y][threadIdx.x] = ((t + threadIdx.y) < K && col < N) ? B[(t + threadIdx.y) * N + col] : 0.0f;
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < 32; ++k) acc += As[threadIdx.y][k] * Bs[k][threadIdx.x];
        __syncthreads();
    }
    if (row < M && col < N) C[row * N + col] = acc;
}"""
    FLASH_ATTN_SRC = R"""
extern "C" __global__ __launch_bounds__(64)
void flash_attn_tiled(const float* __restrict__ Q, const float* __restrict__ K, const float* __restrict__ V, float* __restrict__ O, int seq_len, int head_dim, float scale) {
    __shared__ float q_s[64];
    __shared__ float k_s[32][65];
    __shared__ float v_s[32][65];
    int bh = blockIdx.y;
    int q_idx = blockIdx.x;
    int d = threadIdx.x;
    int base = bh * seq_len * head_dim;
    q_s[d] = Q[base + q_idx * head_dim + d];
    __syncthreads();
    float m_i = -1e30f;
    float l_i = 0.0f;
    float acc = 0.0f;
    for (int kv_start = 0; kv_start < seq_len; kv_start += 32) {
        for (int j = 0; j < 32; ++j) {
            k_s[j][d] = K[base + (kv_start + j) * head_dim + d];
            v_s[j][d] = V[base + (kv_start + j) * head_dim + d];
        }
        __syncthreads();
        for (int j = 0; j < 32; ++j) {
            float dot = 0.0f;
            #pragma unroll 8
            for (int kk = 0; kk < 64; ++kk) dot += q_s[kk] * k_s[j][kk];
            float s = dot * scale;
            float m_new = fmaxf(m_i, s);
            float alpha = expf(m_i - m_new);
            float p = expf(s - m_new);
            acc = acc * alpha + p * v_s[j][d];
            l_i = l_i * alpha + p;
            m_i = m_new;
        }
        __syncthreads();
    }
    O[base + q_idx * head_dim + d] = acc / l_i;
}"""

    arena = VmmSandboxArena(device_id=0, enable_handle_caching=True, prewarm_granules=64)
    sb = CudaKernelSandbox(arena=arena)

    def _setup_1d():
        arena.free_all()
        va = arena.from_tensor(torch.randn(N, device="cuda"), _cpp.KG_PERM_READ, "a")
        vb = arena.from_tensor(torch.randn(N, device="cuda"), _cpp.KG_PERM_READ, "b")
        vc = arena.empty((N,), torch.float32, _cpp.KG_PERM_RW, "c")
        return ((N + 255) // 256, 1, 1), (256, 1, 1), [va, vb, vc, N]

    def _setup_gemm():
        arena.free_all()
        va = arena.from_tensor(torch.randn(GEMM_M, GEMM_K, device="cuda"), _cpp.KG_PERM_READ, "A")
        vb = arena.from_tensor(torch.randn(GEMM_K, GEMM_N, device="cuda"), _cpp.KG_PERM_READ, "B")
        vc = arena.zeros((GEMM_M, GEMM_N), torch.float32, _cpp.KG_PERM_RW, "C")
        return (GEMM_N // 32, GEMM_M // 32, 1), (32, 32, 1), [va, vb, vc, GEMM_M, GEMM_N, GEMM_K]

    def _setup_flash():
        arena.free_all()
        vq = arena.from_tensor(torch.randn(FA_BH, FA_SEQ, FA_HD, device="cuda"), _cpp.KG_PERM_READ, "Q")
        vk = arena.from_tensor(torch.randn(FA_BH, FA_SEQ, FA_HD, device="cuda"), _cpp.KG_PERM_READ, "K")
        vv = arena.from_tensor(torch.randn(FA_BH, FA_SEQ, FA_HD, device="cuda"), _cpp.KG_PERM_READ, "V")
        vo = arena.zeros((FA_BH, FA_SEQ, FA_HD), torch.float32, _cpp.KG_PERM_RW, "O")
        return (FA_SEQ, FA_BH, 1), (FA_HD, 1, 1), [vq, vk, vv, vo, FA_SEQ, FA_HD, ("f32", 1.0 / math.sqrt(FA_HD))]

    kernels: List[Tuple[str, str, str, str, str, Callable, int]] = [
        ("vec_add_4M", "vec_add", VEC_ADD_SRC, _make_1d_harness(VEC_ADD_SRC, "vec_add", N, iters=10), "short_us", _setup_1d, 20),
        ("swiglu_4M", "swiglu", SWIGLU_SRC, _make_1d_harness(SWIGLU_SRC, "swiglu", N, iters=10), "short_us", _setup_1d, 20),
        ("stencil_4M", "stencil", STENCIL_SRC, _make_1d_harness(STENCIL_SRC, "stencil", N, iters=10), "short_us", _setup_1d, 20),
        (
            "cuda_tiled_gemm_32x32",
            "tiled_gemm_32",
            TILED_GEMM_SRC,
            _make_gemm_harness(TILED_GEMM_SRC, "tiled_gemm_32", GEMM_M, GEMM_N, GEMM_K, iters=5),
            "long_ms",
            _setup_gemm,
            10,
        ),
        (
            "cuda_flash_attn_tiled",
            "flash_attn_tiled",
            FLASH_ATTN_SRC,
            _make_flash_attn_harness(FLASH_ATTN_SRC, "flash_attn_tiled", FA_BH, FA_SEQ, FA_HD, iters=3),
            "long_ms",
            _setup_flash,
            8,
        ),
    ]

    # Check clock-lock status upfront
    pre_telem = query_gpu_clock_telemetry(0)
    if not bool(pre_telem.get("clocks_locked", False)):
        msg = f"[Exp-M3] WARNING: GPU SM clocks are NOT locked (sm={pre_telem.get('sm_clock_mhz')}MHz)!"
        if args.require_locked_clocks:
            raise RuntimeError(msg)
        print(msg)

    rows: List[Dict[str, Any]] = []
    gpu_telemetry = None
    for name, entry, src, harness, scale_regime, setup_fn, abba_inner_iters in kernels:
        print(f"[Exp-M3] Benchmarking {name} ({scale_regime})...", flush=True)
        memcheck = _run_sanitizer_on_harness(harness, "memcheck", timeout_s=300)
        synccheck = _run_sanitizer_on_harness(harness, "synccheck", timeout_s=300)

        # KernelGuard vs Naked in-process CUDA events (post-compile clock boost + interleaved A/B timing)
        grid, block, kargs = setup_fn()
        k_naked = sb.compile_cuda(src, entry_name=entry, bypass_rewrite=True)
        k_kg_full = sb.compile_cuda(src, entry_name=entry, options=PtxRewriteOptions(enable_sace=True))
        k_kg_nostat = sb.compile_cuda(
            src, entry_name=entry, options=PtxRewriteOptions(enable_sace=False, enable_uniform_hoisting=False)
        )

        # Stabilize A100 SM clock to active boost after CPU compilation
        ga = torch.randn(2048, 2048, dtype=torch.float16, device="cuda")
        gb = torch.randn(2048, 2048, dtype=torch.float16, device="cuda")
        ts0 = time.perf_counter()
        while (time.perf_counter() - ts0) * 1000.0 < 150.0:
            _ = ga @ gb
        torch.cuda.synchronize()
        if gpu_telemetry is None:
            gpu_telemetry = query_gpu_clock_telemetry(0)
        del ga, gb

        for tag_w, k in (("naked", k_naked), ("full", k_kg_full), ("nostat", k_kg_nostat)):
            for _ in range(10):
                rw = sb.launch(k, grid, block, kargs, lock_ref=False)
                if tag_w == "full":
                    assert rw.report.is_clean, f"Exp-M3 {name} KG-Full warmup fault: {rw.report}"
        buckets: Dict[str, List[float]] = {"naked": [], "full": [], "nostat": []}
        # True counterbalanced ABBA interleaved order (forward + reverse rounds)
        order_fwd = (("naked", k_naked), ("full", k_kg_full), ("nostat", k_kg_nostat))
        order_rev = tuple(reversed(order_fwd))
        for r_idx in range(6):
            for tag, k in (order_fwd if r_idx % 2 == 0 else order_rev):
                for _ in range(abba_inner_iters):
                    rt = sb.launch(k, grid, block, kargs, lock_ref=False)
                    if tag == "full":
                        assert rt.report.is_clean, f"Exp-M3 {name} KG-Full timed fault: {rt.report}"
                    buckets[tag].append(rt.kernel_ms)

        t_naked = float(np.median(buckets["naked"]))
        t_kg_full = float(np.median(buckets["full"]))
        t_kg_nostat = float(np.median(buckets["nostat"]))

        row = {
            "kernel": name,
            "scale_regime": scale_regime,
            "naked_ms": round(t_naked, 5),
            "naked_sanitizer_harness_ms": memcheck["naked_kernel_ms"],
            "sanitizer_memcheck_kernel_ms": memcheck["sanitizer_kernel_ms"],
            "sanitizer_synccheck_kernel_ms": synccheck["sanitizer_kernel_ms"],
            "sanitizer_memcheck_slowdown_x": memcheck["slowdown_x"],
            "sanitizer_synccheck_slowdown_x": synccheck["slowdown_x"],
            "kg_nostatic_overhead_pct": round((t_kg_nostat / t_naked - 1.0) * 100.0, 2),
            "kg_full_overhead_pct": round((t_kg_full / t_naked - 1.0) * 100.0, 2),
            "kg_rewrite_ms": k_kg_full.rewrite_stats["total_ms"],
            "sace_elim_ratio": k_kg_full.rewrite_stats["elimination_ratio"],
        }
        rows.append(row)
        print(
            f"  naked={row['naked_ms']:.4f}ms | memcheck={row['sanitizer_memcheck_slowdown_x']}x "
            f"({row['sanitizer_memcheck_kernel_ms']:.2f}ms) | "
            f"synccheck={row['sanitizer_synccheck_slowdown_x']}x ({row['sanitizer_synccheck_kernel_ms']:.2f}ms) | "
            f"KG-NoStatic={row['kg_nostatic_overhead_pct']:+.2f}% | "
            f"KG-Full={row['kg_full_overhead_pct']:+.2f}% (elim={row['sace_elim_ratio']*100:.0f}%)",
            flush=True,
        )

    arena.free_all()
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({
        "clocks_locked": bool((gpu_telemetry or pre_telem).get("clocks_locked", False)),
        "gpu_telemetry": gpu_telemetry or pre_telem,
        "timing_protocol": "6-round counterbalanced ABBA interleaved CUDA events after 150ms FP16 GEMM warmup (short us + long ms kernels)",
        "rows": rows,
    }, indent=2))
    print(f"[Exp-M3] Saved to {out_path}")


if __name__ == "__main__":
    main()
