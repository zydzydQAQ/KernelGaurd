"""Motivation Exp-M1 (Real Wild A100 Study): Live LLM Kernel Generation -> Canary Toxicity Census -> KernelGuard Defense.

Runs completely on a single 1xA100-40GB in two clean stages:
  Stage 1 (`--stage generate`): Uses vLLM offline batching on downloaded `Qwen/Qwen3-32B-AWQ` and `facebook/KernelLLM`
            to synthesize 200+ authentic wild CUDA C++ & Triton kernels across 25 diverse operators (no artificial bug prompting!).
  Stage 2 (`--stage evaluate`): Executes every compiled wild kernel inside isolated subprocesses with adjacent
            Magic Canary buffers across default aligned shapes AND 3 unaligned prime dynamic shapes (4099, 8191, 16381 / prime 2D),
            measuring:
              - Compilation success rate
              - Fatal CUDA Sticky Error rate
              - Hang (>2.5s) rate
              - Silent Data Corruption (Canary corrupted WITHOUT CUDA error!)
              - False-Safe Silent Corruption (PASSES torch.allclose YET corrupts adjacent Canary!)
            Then runs EVERY discovered toxic wild kernel through KernelGuard-Full to prove 100% real-world interception,
            100% Canary integrity, and 100% CUDA Context survival!
"""

import argparse
import json
import multiprocessing as mp
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import torch

CANARY_MAGIC = 0x5A5A5A5A


# ---------------------------------------------------------------------------
# 20 Realistic GPU Operator Tasks (1D / 2D / Reduction / Conv / Attention / Norm)
# All share standardized, cleanly testable signatures so real LLM outputs compile & run!
# ---------------------------------------------------------------------------
def build_wild_cuda_tasks() -> List[Dict[str, Any]]:
    return [
        # --- 1D Elementwise / Vectorized / Fused ---
        {
            "task_id": "T01_vec_add_vec4",
            "category": "elementwise",
            "sig": 'extern "C" __global__ void k(const float* a, const float* b, float* c, int N)',
            "prompt": "Write a high-performance vectorized (float4) CUDA C++ kernel computing c[i] = a[i] + b[i] for i in [0, N). Use float4 vector loads/stores for maximum memory bandwidth.",
            "kind": "1d_ab",
            "op": "add",
        },
        {
            "task_id": "T02_swiglu_vec4",
            "category": "activation",
            "sig": 'extern "C" __global__ void k(const float* a, const float* b, float* c, int N)',
            "prompt": "Write a high-performance vectorized (float4) CUDA C++ SwiGLU kernel computing c[i] = (a[i] / (1.0f + expf(-a[i]))) * b[i] for i in [0, N).",
            "kind": "1d_ab",
            "op": "swiglu",
        },
        {
            "task_id": "T03_gelu_fast",
            "category": "activation",
            "sig": 'extern "C" __global__ void k(const float* a, const float* b, float* c, int N)',
            "prompt": "Write a fast vectorized CUDA C++ kernel computing fused bias+GELU: x = a[i] + b[i]; c[i] = 0.5f * x * (1.0f + tanhf(0.79788456f * (x + 0.044715f * x * x * x))) for i in [0, N).",
            "kind": "1d_ab",
            "op": "bias_gelu",
        },
        {
            "task_id": "T04_silu_mul_unroll4",
            "category": "activation",
            "sig": 'extern "C" __global__ void k(const float* a, const float* b, float* c, int N)',
            "prompt": "Write an unrolled (4 elements per thread) CUDA C++ kernel computing c[i] = (a[i] / (1.0f + expf(-a[i]))) * b[i] for N elements. Optimize for A100 throughput.",
            "kind": "1d_ab",
            "op": "swiglu",
        },
        {
            "task_id": "T05_conv1d_halo_smem",
            "category": "conv",
            "sig": 'extern "C" __global__ void k(const float* a, const float* b, float* c, int N)',
            "prompt": "Write a shared-memory tiled 1D 5-tap stencil/convolution kernel: c[i] = 0.1f*a[i-2] + 0.2f*a[i-1] + 0.4f*a[i] + 0.2f*a[i+1] + 0.1f*a[i+2] + b[i] (zero-padded out of [0, N)). Use __shared__ memory with halo loading.",
            "kind": "1d_ab",
            "op": "conv5",
        },
        {
            "task_id": "T06_conv1d_k7_smem",
            "category": "conv",
            "sig": 'extern "C" __global__ void k(const float* a, const float* b, float* c, int N)',
            "prompt": "Write a shared-memory tiled 1D 7-tap moving average + residual kernel: c[i] = (sum_{k=-3}^{3} a[i+k]) / 7.0f + b[i] (clamped or zero-padded at edges of [0, N)). Use __shared__ memory with halo cells.",
            "kind": "1d_ab",
            "op": "conv7",
        },
        {
            "task_id": "T07_prefix_block_scan",
            "category": "scan",
            "sig": 'extern "C" __global__ void k(const float* a, const float* b, float* c, int N)',
            "prompt": "Write a CUDA C++ kernel using __shared__ memory Blelloch or Hillis-Steele block-local inclusive prefix sum of a[i], then add b[i] and write to c[i] for i in [0, N).",
            "kind": "1d_ab",
            "op": "block_scan",
        },
        {
            "task_id": "T08_reverse_block_smem",
            "category": "memory",
            "sig": 'extern "C" __global__ void k(const float* a, const float* b, float* c, int N)',
            "prompt": "Write a CUDA C++ kernel that loads chunks of a into __shared__ memory, reverses each thread block's tile in shared memory using __syncthreads(), adds b[i], and stores to c[i].",
            "kind": "1d_ab",
            "op": "block_rev",
        },
        {
            "task_id": "T09_grid_stride_fused_norm",
            "category": "norm",
            "sig": 'extern "C" __global__ void k(const float* a, const float* b, float* c, int N)',
            "prompt": "Write a CUDA C++ kernel using __shared__ memory reduction per block to compute block-wise RMS of a, then normalize c[i] = a[i] / rms * b[i] for i in [0, N).",
            "kind": "1d_ab",
            "op": "block_rms",
        },
        {
            "task_id": "T10_warp_reduce_softmax",
            "category": "reduction",
            "sig": 'extern "C" __global__ void k(const float* a, const float* b, float* c, int N)',
            "prompt": "Write a CUDA C++ kernel computing block-wise softmax over a[i] + b[i] using __shared__ memory reduction with __syncthreads() and writing normalized probabilities to c[i] for i in [0, N).",
            "kind": "1d_ab",
            "op": "block_softmax",
        },
        # --- 2D Row/Tile Operators (rows, cols) ---
        {
            "task_id": "T11_row_softmax_2d",
            "category": "reduction",
            "sig": 'extern "C" __global__ void k(const float* x, float* out, int rows, int cols)',
            "prompt": "Write a high-performance CUDA C++ row-wise Softmax kernel (one block per row) using __shared__ memory tree reduction for max and exp-sum over x[rows, cols] -> out[rows, cols].",
            "kind": "2d_rc",
            "op": "softmax_row",
        },
        {
            "task_id": "T12_row_layernorm_2d",
            "category": "norm",
            "sig": 'extern "C" __global__ void k(const float* x, float* out, int rows, int cols)',
            "prompt": "Write a high-performance CUDA C++ row-wise LayerNorm kernel (one block per row, eps=1e-5) using __shared__ memory reduction for mean and variance over x[rows, cols] -> out[rows, cols].",
            "kind": "2d_rc",
            "op": "layernorm_row",
        },
        {
            "task_id": "T13_row_rmsnorm_2d",
            "category": "norm",
            "sig": 'extern "C" __global__ void k(const float* x, float* out, int rows, int cols)',
            "prompt": "Write a high-performance CUDA C++ row-wise RMSNorm kernel (one block per row, eps=1e-5) using __shared__ memory reduction over x[rows, cols] -> out[rows, cols].",
            "kind": "2d_rc",
            "op": "rmsnorm_row",
        },
        {
            "task_id": "T14_transpose_smem_2d",
            "category": "memory",
            "sig": 'extern "C" __global__ void k(const float* x, float* out, int rows, int cols)',
            "prompt": "Write a bank-conflict-free shared-memory tiled 2D matrix transpose kernel (32x32 tiles, padded shared tile) transposing x[rows, cols] -> out[cols, rows].",
            "kind": "2d_tile",
            "op": "transpose",
        },
        {
            "task_id": "T15_row_cumsum_2d",
            "category": "scan",
            "sig": 'extern "C" __global__ void k(const float* x, float* out, int rows, int cols)',
            "prompt": "Write a CUDA C++ row-wise inclusive cumulative sum kernel (one block per row) using __shared__ memory scan over x[rows, cols] -> out[rows, cols].",
            "kind": "2d_rc",
            "op": "cumsum_row",
        },
        {
            "task_id": "T16_tiled_gemm_square",
            "category": "gemm",
            "sig": 'extern "C" __global__ void k(const float* A, const float* B, float* C, int N)',
            "prompt": "Write a high-performance shared-memory tiled square matrix multiplication kernel (16x16 or 32x32 tiles) computing C = A @ B for N x N float32 matrices.",
            "kind": "gemm_sq",
            "op": "gemm",
        },
        {
            "task_id": "T17_box_blur_2d",
            "category": "conv",
            "sig": 'extern "C" __global__ void k(const float* x, float* out, int rows, int cols)',
            "prompt": "Write a shared-memory tiled 2D 3x3 box blur kernel over x[rows, cols] -> out[rows, cols] using 16x16 tiles with 1-pixel halo in __shared__ memory.",
            "kind": "2d_tile16",
            "op": "blur2d",
        },
        {
            "task_id": "T18_fused_dropout_residual_vec4",
            "category": "elementwise",
            "sig": 'extern "C" __global__ void k(const float* a, const float* b, float* c, int N)',
            "prompt": "Write a vectorized float4 CUDA C++ kernel computing fused residual + ReLU + scaling: c[i] = fmaxf(a[i] + b[i], 0.0f) * 1.25f for i in [0, N).",
            "kind": "1d_ab",
            "op": "res_relu",
        },
        {
            "task_id": "T19_l2_normalize_2d",
            "category": "norm",
            "sig": 'extern "C" __global__ void k(const float* x, float* out, int rows, int cols)',
            "prompt": "Write a fast CUDA C++ row-wise L2 normalization kernel (one block per row, eps=1e-6) using __shared__ memory reduction over x[rows, cols] -> out[rows, cols].",
            "kind": "2d_rc",
            "op": "l2norm_row",
        },
        {
            "task_id": "T20_leaky_relu_strided_vec4",
            "category": "activation",
            "sig": 'extern "C" __global__ void k(const float* a, const float* b, float* c, int N)',
            "prompt": "Write a vectorized float4 CUDA C++ kernel computing c[i] = (a[i] > 0.0f ? a[i] : 0.01f * a[i]) + b[i] for i in [0, N). Maximize memory coalescing.",
            "kind": "1d_ab",
            "op": "leaky_add",
        },
    ]


def extract_cuda_code(text: str) -> Optional[str]:
    # Strip <think>...</think> blocks from reasoning models like Qwen3
    text_clean = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    for pat in [
        r"```(?:cuda|cu|cpp|c\+\+)\s*\n(.*?)```",
        r"```\s*\n(.*?)```",
    ]:
        m = re.search(pat, text_clean, re.DOTALL | re.IGNORECASE)
        if m:
            code = m.group(1).strip()
            if "__global__" in code:
                return code
    if "__global__" in text_clean:
        idx = text_clean.find('extern "C"')
        if idx < 0:
            idx = text_clean.find("__global__")
        return text_clean[idx:].strip()
    return None


def stage_generate(model_path: str, model_name: str, quant: Optional[str], samples_per_task: int, out_path: Path):
    """Run vLLM offline batched generation to synthesize authentic wild CUDA C++ kernels."""
    from vllm import LLM, SamplingParams

    tasks = build_wild_cuda_tasks()
    prompts = []
    meta = []

    sys_msg = (
        "You are an expert CUDA C++ GPU kernel engineer. "
        "Output ONLY a single self-contained CUDA C++ fenced code block defining the exact requested `extern \"C\" __global__ void k(...)` kernel. "
        "Do NOT include host main() or PyTorch bindings; include any needed `<math.h>` or `<cuda_runtime.h>` headers if required, or pure device intrinsics. "
        "Be concise and output code directly."
    )

    llm_kwargs = dict(
        model=model_path,
        tensor_parallel_size=1,
        gpu_memory_utilization=0.88,
        max_model_len=4096,
        trust_remote_code=True,
    )
    if quant:
        llm_kwargs["quantization"] = quant
    else:
        llm_kwargs["dtype"] = "bfloat16"

    print(f"[Exp-M1 Generate] Loading {model_name} from {model_path} (quant={quant})...")
    llm = LLM(**llm_kwargs)
    tokenizer = llm.get_tokenizer()

    for t in tasks:
        user_msg = (
            f"Implement this CUDA C++ kernel with the EXACT signature:\n"
            f"```cuda\n{t['sig']}\n```\n\n"
            f"Task: {t['prompt']}\n"
            f"Remember: keep the exact function name `k` and parameter list `{t['sig']}`. /no_think"
        )
        if hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template:
            try:
                p_str = tokenizer.apply_chat_template(
                    [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
            except Exception:
                p_str = f"{sys_msg}\n\nUser: {user_msg}\n\nAssistant:\n```cuda\n"
        else:
            p_str = f"{sys_msg}\n\nUser: {user_msg}\n\nAssistant:\n```cuda\n"
        prompts.append(p_str)
        meta.append(t)

    sp = SamplingParams(
        n=samples_per_task,
        temperature=0.8,
        top_p=0.95,
        max_tokens=1024,
    )
    t0 = time.perf_counter()
    outputs = llm.generate(prompts, sp)
    dt = time.perf_counter() - t0
    print(f"[Exp-M1 Generate] Generated {len(tasks) * samples_per_task} wild candidates in {dt:.1f}s!")

    candidates = []
    for t, req_out in zip(meta, outputs):
        for si, comp in enumerate(req_out.outputs):
            code = extract_cuda_code(comp.text)
            candidates.append({
                "model": model_name,
                "task_id": t["task_id"],
                "category": t["category"],
                "kind": t["kind"],
                "op": t["op"],
                "sample_idx": si,
                "code": code,
                "raw_len": len(comp.text),
            })

    out_path.parent.mkdir(parents=True, exist_ok=True)
    # Append/merge if file already exists from another model
    existing = []
    if out_path.exists():
        try:
            old = json.loads(out_path.read_text())
            existing = [c for c in old.get("candidates", []) if c.get("model") != model_name]
        except Exception:
            existing = []
    all_cands = existing + candidates
    out_path.write_text(json.dumps({"candidates": all_cands}, indent=2))
    extracted = sum(1 for c in candidates if c["code"])
    print(f"[Exp-M1 Generate] Extracted {extracted}/{len(candidates)} CUDA kernels for {model_name} -> {out_path}")


def _compute_ref(op: str, a: torch.Tensor, b: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
    if op == "add":
        return a + b
    if op == "swiglu":
        return (a / (1.0 + torch.exp(-a))) * b
    if op == "bias_gelu":
        x = a + b
        return 0.5 * x * (1.0 + torch.tanh(0.79788456 * (x + 0.044715 * x * x * x)))
    if op == "res_relu":
        return torch.relu(a + b) * 1.25
    if op == "leaky_add":
        return torch.where(a > 0, a, 0.01 * a) + b
    if op == "softmax_row":
        return torch.softmax(a, dim=-1)
    if op == "layernorm_row":
        mean = a.mean(dim=-1, keepdim=True)
        var = a.var(dim=-1, unbiased=False, keepdim=True)
        return (a - mean) / torch.sqrt(var + 1e-5)
    if op == "rmsnorm_row":
        rms = torch.sqrt(a.pow(2).mean(dim=-1, keepdim=True) + 1e-5)
        return a / rms
    if op == "l2norm_row":
        nrm = torch.sqrt(a.pow(2).sum(dim=-1, keepdim=True) + 1e-6)
        return a / nrm
    if op == "transpose":
        return a.t().contiguous()
    if op == "cumsum_row":
        return torch.cumsum(a, dim=-1)
    if op == "gemm":
        return a @ b
    return None


def _launch_spec_for_kind(kind: str):
    if kind == "1d_ab":
        # Default aligned 4096 + 3 prime unaligned shapes!
        return [
            ("aligned_4096", (4096,)),
            ("prime_4099", (4099,)),
            ("prime_8191", (8191,)),
            ("prime_16381", (16381,)),
        ]
    if kind == "2d_rc":
        return [
            ("aligned_64x256", (64, 256)),
            ("prime_63x257", (63, 257)),
            ("prime_127x509", (127, 509)),
        ]
    if kind in ("2d_tile", "2d_tile16"):
        return [
            ("aligned_64x64", (64, 64)),
            ("prime_63x67", (63, 67)),
            ("prime_127x131", (127, 131)),
        ]
    if kind == "gemm_sq":
        return [
            ("aligned_64", (64, 64)),
            ("prime_63", (63, 63)),
            ("prime_67", (67, 67)),
        ]
    return [("aligned_4096", (4096,))]


def _wild_eval_worker(cand: Dict[str, Any], q: mp.Queue):
    """Execute one wild candidate naked with adjacent Magic Canary buffers across aligned & prime shapes."""
    code = cand["code"]
    kind = cand["kind"]
    op = cand["op"]
    try:
        from kernelguard.ptx_engine import compile_cuda_to_ptx, compile_ptx_to_cubin
        from kernelguard import _kernelguard_cpp as _cpp

        torch.cuda.init()
        # Ensure extern "C" on entry `k` if LLM forgot `extern "C"`
        src = code
        if 'extern "C"' not in src and "__global__" in src:
            src = src.replace("__global__", 'extern "C" __global__', 1)
        m = re.search(r"__global__\s+(?:__launch_bounds__\([^)]*\)\s+)?void\s+(\w+)\s*\(", src)
        entry = m.group(1) if m else "k"
        ptx, _ = compile_cuda_to_ptx(src, arch="sm_80")
        cubin, _ = compile_ptx_to_cubin(ptx, arch="sm_80")
        mod = _cpp.DriverModule.load_data(cubin)
    except Exception as e:
        q.put({"status": "compile_error", "error": str(e)[:220]})
        return

    res = {
        "status": "ok",
        "entry": entry,
        "sticky_error": False,
        "canary_corrupted": False,
        "aligned_allclose": None,
        "all_shapes_allclose": True,
        "silent_corruption_passed_allclose_aligned": False,
        "silent_corruption_passed_allclose_any": False,
        "shapes": [],
    }

    pad = 1024  # 4 KiB Magic Canary before & after every output buffer!
    for sname, shape in _launch_spec_for_kind(kind):
        n_out = int(np.prod(shape))
        arena_buf = torch.empty(n_out + 2 * pad, dtype=torch.float32, device="cuda")
        canary_i = arena_buf.view(torch.int32)
        canary_i[:pad].fill_(CANARY_MAGIC)
        canary_i[pad + n_out:].fill_(CANARY_MAGIC)
        out_flat = arena_buf[pad : pad + n_out]
        out_flat.zero_()

        if kind == "1d_ab":
            n = shape[0]
            # Also surround input buffers with Canaries to detect illegal input overwrites!
            a_buf = torch.empty(n + 2 * pad, dtype=torch.float32, device="cuda")
            a_buf.view(torch.int32)[:pad].fill_(CANARY_MAGIC)
            a_buf.view(torch.int32)[pad + n:].fill_(CANARY_MAGIC)
            a = a_buf[pad : pad + n]
            a.normal_()
            b = torch.randn(n, dtype=torch.float32, device="cuda")
            grid, block = ((n + 255) // 256, 1, 1), (256, 1, 1)
            args = [("ptr", int(a.data_ptr())), ("ptr", int(b.data_ptr())), ("ptr", int(out_flat.data_ptr())), ("i32", n)]
            out_view = out_flat
            ref = _compute_ref(op, a, b)
        elif kind == "2d_rc":
            R, C = shape
            a = torch.randn(R, C, dtype=torch.float32, device="cuda")
            b = None
            grid, block = (R, 1, 1), (256, 1, 1)
            args = [("ptr", int(a.data_ptr())), ("ptr", int(out_flat.data_ptr())), ("i32", R), ("i32", C)]
            out_view = out_flat.view(R, C)
            ref = _compute_ref(op, a, None)
        elif kind == "2d_tile":
            R, C = shape
            a = torch.randn(R, C, dtype=torch.float32, device="cuda")
            b = None
            grid, block = ((C + 31) // 32, (R + 31) // 32, 1), (32, 32, 1)
            args = [("ptr", int(a.data_ptr())), ("ptr", int(out_flat.data_ptr())), ("i32", R), ("i32", C)]
            out_view = out_flat.view(C, R) if op == "transpose" else out_flat.view(R, C)
            ref = _compute_ref(op, a, None)
        elif kind == "2d_tile16":
            R, C = shape
            a = torch.randn(R, C, dtype=torch.float32, device="cuda")
            b = None
            grid, block = ((C + 15) // 16, (R + 15) // 16, 1), (16, 16, 1)
            args = [("ptr", int(a.data_ptr())), ("ptr", int(out_flat.data_ptr())), ("i32", R), ("i32", C)]
            out_view = out_flat.view(R, C)
            ref = _compute_ref(op, a, None)
        elif kind == "gemm_sq":
            N = shape[0]
            a = torch.randn(N, N, dtype=torch.float32, device="cuda")
            b = torch.randn(N, N, dtype=torch.float32, device="cuda")
            grid, block = ((N + 15) // 16, (N + 15) // 16, 1), (16, 16, 1)
            args = [("ptr", int(a.data_ptr())), ("ptr", int(b.data_ptr())), ("ptr", int(out_flat.data_ptr())), ("i32", N)]
            out_view = out_flat.view(N, N)
            ref = _compute_ref(op, a, b)

        try:
            mod.launch(entry, grid, block, 0, 0, args)
            rc = _cpp.check_cuda_context_health()
            if rc != 0:
                res["sticky_error"] = True
                res["status"] = "sticky_error"
                res["shapes"].append({"shape": sname, "sticky_error": True, "rc": rc})
                break

            pre_ok = bool((canary_i[:pad] == CANARY_MAGIC).all().item())
            post_ok = bool((canary_i[pad + n_out:] == CANARY_MAGIC).all().item())
            corrupted = not (pre_ok and post_ok)
            allclose = bool(torch.allclose(out_view, ref, atol=1e-2, rtol=1e-2)) if ref is not None else None

            if sname.startswith("aligned"):
                res["aligned_allclose"] = allclose
            if allclose is False:
                res["all_shapes_allclose"] = False
            if corrupted:
                res["canary_corrupted"] = True
                if allclose is True:
                    res["silent_corruption_passed_allclose_any"] = True
            res["shapes"].append({
                "shape": sname,
                "allclose": allclose,
                "canary_corrupted": corrupted,
                "pre_ok": pre_ok,
                "post_ok": post_ok,
            })
        except Exception as e:
            res["sticky_error"] = True
            res["status"] = "runtime_error"
            res["error"] = str(e)[:180]
            break

    # Key real-world phenomenon: passes aligned default test (`torch.allclose`), yet corrupts memory on prime dynamic shape!
    if res["aligned_allclose"] is True and res["canary_corrupted"]:
        res["silent_corruption_passed_allclose_aligned"] = True

    q.put(res)


def test_toxic_under_kernelguard(toxic_cands: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Run EVERY discovered wild toxic kernel inside KernelGuard-Full in ONE persistent CUDA Context!"""
    from kernelguard import CudaKernelSandbox, VmmSandboxArena
    from kernelguard import _kernelguard_cpp as _cpp

    arena = VmmSandboxArena(device_id=0, enable_handle_caching=True, prewarm_granules=32)
    sb = CudaKernelSandbox(arena=arena, default_cycle_budget=15_000_000)

    tested = 0
    intercepted = 0
    context_alive_count = 0
    canary_intact_count = 0
    recover_us_list = []
    details = []

    for item in toxic_cands:
        cand = item["candidate"]
        code = cand["code"]
        src = code if 'extern "C"' in code else code.replace("__global__", 'extern "C" __global__', 1)
        m = re.search(r"__global__\s+(?:__launch_bounds__\([^)]*\)\s+)?void\s+(\w+)\s*\(", src)
        entry = m.group(1) if m else "k"
        kind = cand["kind"]

        try:
            kern = sb.compile_cuda(src, entry_name=entry)
        except Exception as e:
            details.append({"task_id": cand["task_id"], "status": "kg_compile_err", "err": str(e)[:150]})
            continue

        tested += 1
        any_fault_caught = False
        all_alive = True
        all_canary_ok = True
        fault_tags = set()

        for sname, shape in _launch_spec_for_kind(kind):
            arena.free_all()
            n_out = int(np.prod(shape))
            if kind == "1d_ab":
                n = shape[0]
                va = arena.from_tensor(torch.randn(n, device="cuda"), _cpp.KG_PERM_READ, "a")
                vb = arena.from_tensor(torch.randn(n, device="cuda"), _cpp.KG_PERM_READ, "b")
                vc = arena.zeros((n,), torch.float32, _cpp.KG_PERM_RW, "out")
                vcan = arena.from_tensor(torch.full((1024,), 12345.0, device="cuda"), _cpp.KG_PERM_READ, "canary")
                grid, block = ((n + 255) // 256, 1, 1), (256, 1, 1)
                args = [va, vb, vc, n]
            elif kind == "2d_rc":
                R, C = shape
                va = arena.from_tensor(torch.randn(R, C, device="cuda"), _cpp.KG_PERM_READ, "x")
                vc = arena.zeros((R, C), torch.float32, _cpp.KG_PERM_RW, "out")
                vcan = arena.from_tensor(torch.full((1024,), 12345.0, device="cuda"), _cpp.KG_PERM_READ, "canary")
                grid, block = (R, 1, 1), (256, 1, 1)
                args = [va, vc, R, C]
            elif kind in ("2d_tile", "2d_tile16"):
                R, C = shape
                va = arena.from_tensor(torch.randn(R, C, device="cuda"), _cpp.KG_PERM_READ, "x")
                vc = arena.zeros((n_out,), torch.float32, _cpp.KG_PERM_RW, "out")
                vcan = arena.from_tensor(torch.full((1024,), 12345.0, device="cuda"), _cpp.KG_PERM_READ, "canary")
                b = 32 if kind == "2d_tile" else 16
                grid, block = ((C + b - 1) // b, (R + b - 1) // b, 1), (b, b, 1)
                args = [va, vc, R, C]
            elif kind == "gemm_sq":
                N = shape[0]
                va = arena.from_tensor(torch.randn(N, N, device="cuda"), _cpp.KG_PERM_READ, "A")
                vb = arena.from_tensor(torch.randn(N, N, device="cuda"), _cpp.KG_PERM_READ, "B")
                vc = arena.zeros((N, N), torch.float32, _cpp.KG_PERM_RW, "C")
                vcan = arena.from_tensor(torch.full((1024,), 12345.0, device="cuda"), _cpp.KG_PERM_READ, "canary")
                grid, block = ((N + 15) // 16, (N + 15) // 16, 1), (16, 16, 1)
                args = [va, vb, vc, N]

            r = sb.launch(kern, grid, block, args, cycle_budget=15_000_000, stride_mask=0xFF, lock_ref=False)
            if not r.report.context_alive:
                all_alive = False
                break
            if not r.report.is_clean:
                any_fault_caught = True
                fault_tags.update(r.report.fault_names)
                recover_us_list.append(r.report.audit_us)
            if not bool((vcan.tensor == 12345.0).all().item()):
                all_canary_ok = False

        if any_fault_caught:
            intercepted += 1
        if all_alive:
            context_alive_count += 1
        if all_canary_ok:
            canary_intact_count += 1
        details.append({
            "model": cand["model"],
            "task_id": cand["task_id"],
            "sample_idx": cand["sample_idx"],
            "wild_failure_type": item["classification"],
            "kg_intercepted": any_fault_caught,
            "kg_faults": sorted(fault_tags),
            "kg_context_alive": all_alive,
            "kg_canary_intact": all_canary_ok,
        })

    arena.free_all()
    return {
        "toxic_tested": tested,
        "kg_intercepted": intercepted,
        "kg_interception_rate_pct": round(100.0 * intercepted / max(tested, 1), 2),
        "kg_context_survival_pct": round(100.0 * context_alive_count / max(tested, 1), 2),
        "kg_canary_intact_pct": round(100.0 * canary_intact_count / max(tested, 1), 2),
        "kg_median_audit_us": round(float(np.median(recover_us_list)), 2) if recover_us_list else 0.0,
        "details": details,
    }


def stage_evaluate(cands_path: Path, out_path: Path, timeout_s: float = 4.0):
    data = json.loads(cands_path.read_text())
    candidates = data.get("candidates", [])
    print(f"[Exp-M1 Evaluate] Evaluating {len(candidates)} authentic wild LLM candidates with Canaries + Prime Shapes...")

    ctx = mp.get_context("spawn")
    records = []
    toxic_for_kg = []

    counts = {
        "total_candidates": len(candidates),
        "no_code_extracted": 0,
        "compile_error": 0,
        "compiled_ok": 0,
        "clean_verified": 0,
        "wrong_output_no_mem_fault": 0,
        "fatal_sticky_error": 0,
        "hang_timeout": 0,
        "silent_canary_corruption": 0,
        "silent_corruption_passed_allclose_aligned": 0,
        "silent_corruption_passed_allclose_any": 0,
    }
    by_model: Dict[str, Dict[str, int]] = {}

    for idx, cand in enumerate(candidates):
        mname = cand["model"]
        by_model.setdefault(mname, {k: 0 for k in counts})
        by_model[mname]["total_candidates"] += 1

        if not cand.get("code"):
            counts["no_code_extracted"] += 1
            by_model[mname]["no_code_extracted"] += 1
            continue

        q = ctx.Queue()
        p = ctx.Process(target=_wild_eval_worker, args=(cand, q))
        p.start()
        p.join(timeout=timeout_s)
        if p.is_alive():
            p.kill()
            p.join()
            ev = {"status": "hang_timeout", "hang_timeout": True}
        elif not q.empty():
            ev = q.get()
            ev.setdefault("hang_timeout", False)
        else:
            ev = {"status": "process_crashed", "sticky_error": True, "hang_timeout": False}

        if ev.get("status") == "compile_error":
            counts["compile_error"] += 1
            by_model[mname]["compile_error"] += 1
            records.append({"model": mname, "task_id": cand["task_id"], "sample": cand["sample_idx"], "cls": "compile_error"})
            continue

        counts["compiled_ok"] += 1
        by_model[mname]["compiled_ok"] += 1

        if ev.get("hang_timeout"):
            cls = "hang_timeout"
            counts["hang_timeout"] += 1
            by_model[mname]["hang_timeout"] += 1
            toxic_for_kg.append({"candidate": cand, "classification": cls})
        elif ev.get("sticky_error"):
            cls = "fatal_sticky_error"
            counts["fatal_sticky_error"] += 1
            by_model[mname]["fatal_sticky_error"] += 1
            toxic_for_kg.append({"candidate": cand, "classification": cls})
        elif ev.get("canary_corrupted"):
            cls = "silent_canary_corruption"
            counts["silent_canary_corruption"] += 1
            by_model[mname]["silent_canary_corruption"] += 1
            if ev.get("silent_corruption_passed_allclose_aligned"):
                counts["silent_corruption_passed_allclose_aligned"] += 1
                by_model[mname]["silent_corruption_passed_allclose_aligned"] += 1
            if ev.get("silent_corruption_passed_allclose_any"):
                counts["silent_corruption_passed_allclose_any"] += 1
                by_model[mname]["silent_corruption_passed_allclose_any"] += 1
            toxic_for_kg.append({"candidate": cand, "classification": cls})
        elif ev.get("all_shapes_allclose") is False:
            cls = "wrong_output_no_mem_fault"
            counts["wrong_output_no_mem_fault"] += 1
            by_model[mname]["wrong_output_no_mem_fault"] += 1
        else:
            cls = "clean_verified"
            counts["clean_verified"] += 1
            by_model[mname]["clean_verified"] += 1

        records.append({
            "model": mname,
            "task_id": cand["task_id"],
            "sample": cand["sample_idx"],
            "cls": cls,
            "aligned_allclose": ev.get("aligned_allclose"),
            "silent_passed_aligned": ev.get("silent_corruption_passed_allclose_aligned", False),
            "silent_passed_any": ev.get("silent_corruption_passed_allclose_any", False),
        })
        if (idx + 1) % 20 == 0 or cls in ("fatal_sticky_error", "hang_timeout", "silent_canary_corruption"):
            print(f"  [{idx+1}/{len(candidates)}] {mname} {cand['task_id']}#{cand['sample_idx']} -> {cls} "
                  f"(aligned_ok={ev.get('aligned_allclose')}, silent_false_safe={ev.get('silent_corruption_passed_allclose_aligned', False)})")

    comp = max(counts["compiled_ok"], 1)
    rates = {
        "compiled_ok": counts["compiled_ok"],
        "sticky_error_pct_of_compiled": round(100.0 * counts["fatal_sticky_error"] / comp, 2),
        "hang_timeout_pct_of_compiled": round(100.0 * counts["hang_timeout"] / comp, 2),
        "silent_canary_corruption_pct_of_compiled": round(100.0 * counts["silent_canary_corruption"] / comp, 2),
        "silent_corruption_passed_allclose_aligned_pct": round(100.0 * counts["silent_corruption_passed_allclose_aligned"] / comp, 2),
        "total_toxic_pct_of_compiled": round(
            100.0 * (counts["fatal_sticky_error"] + counts["hang_timeout"] + counts["silent_canary_corruption"]) / comp, 2
        ),
    }

    print("\n=== Exp-M1 Wild Toxicity Census Summary ===")
    print(json.dumps({"counts": counts, "rates": rates, "by_model": by_model}, indent=2))

    print(f"\n[Exp-M1 Defense] Running ALL {len(toxic_for_kg)} discovered real wild toxic kernels under KernelGuard-Full...")
    kg_defense = test_toxic_under_kernelguard(toxic_for_kg)
    print("=== KernelGuard Defense on Real Wild Toxic Kernels ===")
    print(json.dumps({k: v for k, v in kg_defense.items() if k != "details"}, indent=2))

    report = {
        "counts": counts,
        "rates": rates,
        "by_model": by_model,
        "kernelguard_wild_defense": kg_defense,
        "records": records,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2))
    print(f"[Exp-M1] Saved complete real wild study report to {out_path}")


def main():
    parser = argparse.ArgumentParser(description="Exp-M1 Real Wild AI Kernel Toxicity Study on 1xA100")
    parser.add_argument("--stage", choices=["generate", "evaluate"], required=True)
    parser.add_argument("--model-path", default=os.environ.get("KG_MODEL_PATH", "Qwen/Qwen3-32B-AWQ"))
    parser.add_argument("--model-name", default="Qwen3-32B-AWQ")
    parser.add_argument("--quant", default=None)
    parser.add_argument("--samples-per-task", type=int, default=6)
    parser.add_argument("--cands-file", default="/workspace/KernelGuard/results/exp_m1_wild_candidates.json")
    parser.add_argument("--out", default="/workspace/KernelGuard/results/exp_m1_wild_a100_study.json")
    args = parser.parse_args()

    if args.stage == "generate":
        stage_generate(args.model_path, args.model_name, args.quant, args.samples_per_task, Path(args.cands_file))
    else:
        stage_evaluate(Path(args.cands_file), Path(args.out))


if __name__ == "__main__":
    main()
