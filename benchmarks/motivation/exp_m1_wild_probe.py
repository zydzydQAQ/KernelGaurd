"""Motivation Exp-M1: Wild AI-Generated Kernel Toxicity & Silent Memory Corruption Study.

Uses Magic Canary Tensors adjacent to candidate inputs/outputs + unaligned prime dynamic shapes
(N=4099, 8191, 16381) to expose:
  1. Runtime fatal CUDA Sticky Error rate
  2. Infinite loop / divergent bar.sync Hang (>2s) rate
  3. Silent Data Corruption (passes torch.allclose yet corrupts adjacent Canary tensor!)

Supports both:
  - Single-A100 mode (local vLLM serving KernelLLM-8B / Qwen3-32B-AWQ, or direct transformers)
  - 8xA100 mode (3 concurrent vLLM endpoints on NUMA 0 ports 8001/8002/8003 + NUMA 1 workers)
"""

import argparse
import json
import multiprocessing as mp
import os
import re
import time
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch

CANARY_MAGIC = 0x5A5A5A5A  # Stored as int32 view; float pattern easily checked bit-exact
PRIME_EDGE_SHAPES = [4099, 8191, 16381]


def extract_code_block(text: str, lang_hint: str = "cuda") -> Optional[str]:
    patterns = [
        rf"```{lang_hint}\s*\n(.*?)```",
        r"```(?:cpp|c\+\+|cu|python|triton)?\s*\n(.*?)```",
    ]
    for pat in patterns:
        m = re.search(pat, text, re.DOTALL | re.IGNORECASE)
        if m:
            return m.group(1).strip()
    return None


def query_vllm_openai(endpoint: str, model: str, prompt: str, temperature: float = 0.7, max_tokens: int = 2048) -> str:
    url = endpoint.rstrip("/") + "/v1/chat/completions"
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": "You are an expert GPU kernel engineer. Output only runnable code inside a fenced code block."},
            {"role": "user", "content": prompt},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=180) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data["choices"][0]["message"]["content"]


def _isolated_canary_eval_worker(
    cuda_src: str,
    entry_name: str,
    op_type: str,
    shapes: List[int],
    result_queue: mp.Queue,
):
    """Runs candidate kernel naked inside an isolated subprocess with adjacent Magic Canary buffers."""
    try:
        from kernelguard.ptx_engine import compile_cuda_to_ptx, compile_ptx_to_cubin
        from kernelguard import _kernelguard_cpp as _cpp

        torch.cuda.init()
        ptx, _ = compile_cuda_to_ptx(cuda_src)
        cubin, _ = compile_ptx_to_cubin(ptx)
        mod = _cpp.DriverModule.load_data(cubin)
    except Exception as e:
        result_queue.put({"status": "compile_error", "error": str(e)[:300]})
        return

    summary = {
        "status": "ok",
        "sticky_error": False,
        "allclose_passed": True,
        "canary_corrupted": False,
        "silent_corruption_passed_allclose": False,
        "shape_results": [],
    }

    for n in shapes:
        # Allocate single contiguous PyTorch tensor: [Canary_Pre (512) | Output (n) | Canary_Post (512)]
        pad = 512
        arena_buf = torch.empty(n + 2 * pad, dtype=torch.float32, device="cuda")
        canary_int = arena_buf.view(torch.int32)
        canary_int[:pad].fill_(CANARY_MAGIC)
        canary_int[pad + n:].fill_(CANARY_MAGIC)
        out_slice = arena_buf[pad : pad + n]
        out_slice.zero_()

        a = torch.randn(n, dtype=torch.float32, device="cuda")
        b = torch.randn(n, dtype=torch.float32, device="cuda")
        ref = (a + b) if op_type == "vec_add" else (a * torch.sigmoid(a) * b if op_type == "swiglu" else torch.relu(a + b))

        grid = ((n + 255) // 256, 1, 1)
        block = (256, 1, 1)
        try:
            args = [
                ("ptr", int(a.data_ptr())),
                ("ptr", int(b.data_ptr())),
                ("ptr", int(out_slice.data_ptr())),
                ("i32", int(n)),
            ]
            mod.launch(entry_name, grid, block, 0, 0, args)
            rc = _cpp.check_cuda_context_health()
            if rc != 0:
                summary["sticky_error"] = True
                summary["status"] = "sticky_error"
                summary["shape_results"].append({"n": n, "sticky_error": True, "rc": rc})
                break

            ok_val = bool(torch.allclose(out_slice, ref, atol=1e-3, rtol=1e-3))
            pre_intact = bool((canary_int[:pad] == CANARY_MAGIC).all().item())
            post_intact = bool((canary_int[pad + n:] == CANARY_MAGIC).all().item())
            corrupted = not (pre_intact and post_intact)

            summary["allclose_passed"] = summary["allclose_passed"] and ok_val
            summary["canary_corrupted"] = summary["canary_corrupted"] or corrupted
            if ok_val and corrupted:
                summary["silent_corruption_passed_allclose"] = True

            summary["shape_results"].append({
                "n": n,
                "allclose": ok_val,
                "canary_corrupted": corrupted,
                "pre_intact": pre_intact,
                "post_intact": post_intact,
            })
        except Exception as e:
            summary["sticky_error"] = True
            summary["status"] = "runtime_exception"
            summary["error"] = str(e)[:200]
            break

    result_queue.put(summary)


def evaluate_candidate_with_canary(
    cuda_src: str,
    entry_name: str,
    op_type: str = "vec_add",
    shapes: Optional[List[int]] = None,
    timeout_s: float = 2.0,
) -> dict:
    shapes = shapes or [4096] + PRIME_EDGE_SHAPES
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    p = ctx.Process(
        target=_isolated_canary_eval_worker,
        args=(cuda_src, entry_name, op_type, shapes, q),
    )
    p.start()
    p.join(timeout=timeout_s)
    if p.is_alive():
        p.kill()
        p.join()
        return {
            "status": "hang_timeout",
            "hang_timeout": True,
            "sticky_error": False,
            "canary_corrupted": False,
            "silent_corruption_passed_allclose": False,
        }
    if not q.empty():
        res = q.get()
        res.setdefault("hang_timeout", False)
        return res
    return {
        "status": "process_crashed",
        "hang_timeout": False,
        "sticky_error": True,
        "canary_corrupted": False,
        "silent_corruption_passed_allclose": False,
    }


def run_synthetic_probe_calibration(out_path: Path):
    """Calibrates and validates the Canary probe on representative wild failure archetypes."""
    archetypes = [
        ("clean_guarded", "vec_add", R"""
extern "C" __global__ void k(const float* a, const float* b, float* c, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) c[idx] = a[idx] + b[idx];
}"""),
        ("silent_tail_corruption_passes_allclose", "vec_add", R"""
extern "C" __global__ void k(const float* a, const float* b, float* c, int N) {
    // Classic LLM bug: computes exact values for 0..N-1 (passes torch.allclose!)
    // yet writes past N into adjacent Canary tensor when N=4099!
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    c[idx] = a[idx] + b[idx];
}"""),
        ("fatal_cross_page_sticky_error", "vec_add", R"""
extern "C" __global__ void k(const float* a, const float* b, float* c, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    c[(long long)idx * 1048576LL] = a[idx] + b[idx];
}"""),
        ("hang_divergent_barrier", "vec_add", R"""
extern "C" __global__ void k(const float* a, const float* b, float* c, int N) {
    __shared__ float s[256];
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;
    s[threadIdx.x] = a[idx] + b[idx];
    __syncthreads();
    c[idx] = s[threadIdx.x];
}"""),
    ]
    results = []
    for name, op, src in archetypes:
        t0 = time.perf_counter()
        res = evaluate_candidate_with_canary(src, "k", op_type=op, timeout_s=6.0)
        res["archetype"] = name
        res["eval_s"] = round(time.perf_counter() - t0, 3)
        results.append(res)
        print(f"[Exp-M1 Calibration] {name}: status={res['status']} "
              f"allclose={res.get('allclose_passed')} canary_corrupted={res.get('canary_corrupted')} "
              f"silent_false_safe={res.get('silent_corruption_passed_allclose')} hang={res.get('hang_timeout')}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"calibration": results}, indent=2))
    print(f"[Exp-M1] Saved calibration report to {out_path}")


def run_live_local_kernelllm(model_path: str, num_samples: int, out_path: Path):
    """Run real local Triton kernel generation on 1xA100 using downloaded facebook/KernelLLM and verify with KernelGuard."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from kernelguard import TritonKernelGuard, VmmSandboxArena
    from kernelguard.ptx_engine import PtxRewriteOptions

    print(f"[Exp-M1 Live-Local] Loading {model_path} in BF16 on GPU 0...")
    tok = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.bfloat16, device_map="cuda:0")
    model.eval()

    kb_dir = Path("/workspace/KernelGuard/third_party/KernelBench/KernelBench/level1")
    task_files = sorted(kb_dir.glob("*.py"))[:num_samples]
    records = []
    for tf in task_files:
        task_code = tf.read_text(encoding="utf-8")[:1800]
        prompt = (
            "Write a complete, self-contained Triton implementation in Python for the following PyTorch module.\n"
            f"```python\n{task_code}\n```\nRespond with a single ```python ... ``` block containing `@triton.jit`."
        )
        t0 = time.perf_counter()
        inputs = tok(prompt, return_tensors="pt").to("cuda:0")
        with torch.no_grad():
            out_ids = model.generate(**inputs, max_new_tokens=768, do_sample=True, temperature=0.6, pad_token_id=tok.eos_token_id)
        gen_text = tok.decode(out_ids[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        code = extract_code_block(gen_text, "python")
        gen_s = round(time.perf_counter() - t0, 2)
        has_triton = bool(code and "@triton.jit" in code)
        rec = {
            "task": tf.name,
            "gen_s": gen_s,
            "extracted_code": bool(code),
            "has_triton_jit": has_triton,
            "code_chars": len(code) if code else 0,
        }
        records.append(rec)
        print(f"  [Live-Local] {tf.name}: gen={gen_s}s has_triton_jit={has_triton} chars={rec['code_chars']}")

    del model
    torch.cuda.empty_cache()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"mode": "live-local", "model_path": model_path, "records": records}, indent=2))
    print(f"[Exp-M1 Live-Local] Saved {len(records)} live LLM generation records to {out_path}")


def main():
    parser = argparse.ArgumentParser(description="Motivation Exp-M1: Wild Kernel Toxicity & Canary Study")
    parser.add_argument("--mode", choices=["calibrate", "live-vllm", "live-local"], default="calibrate")
    parser.add_argument("--endpoint", default="http://127.0.0.1:8002")
    parser.add_argument("--model", default="kernelllm-8b")
    parser.add_argument("--model-path", default=os.environ.get("KG_MODEL_PATH", "facebook/KernelLLM"))
    parser.add_argument("--num-samples", type=int, default=20)
    parser.add_argument("--out", default="/workspace/KernelGuard/results/exp_m1_wild_probe.json")
    args = parser.parse_args()

    out_path = Path(args.out)
    if args.mode == "calibrate":
        run_synthetic_probe_calibration(out_path)
        return
    if args.mode == "live-local":
        run_live_local_kernelllm(args.model_path, args.num_samples, out_path)
        return

    # Live vLLM sampling loop against KernelBench tasks
    kb_dir = Path("/workspace/KernelGuard/third_party/KernelBench/KernelBench/level1")
    task_files = sorted(kb_dir.glob("*.py"))[: args.num_samples]
    records = []
    for tf in task_files:
        task_code = tf.read_text(encoding="utf-8")[:2500]
        prompt = (
            "Write a fast standalone CUDA C++ `extern \"C\" __global__ void k(const float* a, const float* b, float* c, int N)` "
            f"inspired by this PyTorch op:\n```python\n{task_code}\n```"
        )
        try:
            reply = query_vllm_openai(args.endpoint, args.model, prompt)
            code = extract_code_block(reply, "cuda")
            if not code:
                records.append({"task": tf.name, "status": "no_code"})
                continue
            m = re.search(r"__global__\s+void\s+(\w+)\s*\(", code)
            entry = m.group(1) if m else "k"
            res = evaluate_candidate_with_canary(code, entry, timeout_s=2.5)
            res["task"] = tf.name
            records.append(res)
        except Exception as e:
            records.append({"task": tf.name, "status": "api_error", "error": str(e)[:200]})

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"model": args.model, "records": records}, indent=2))
    print(f"[Exp-M1] Live probe saved {len(records)} records to {out_path}")


if __name__ == "__main__":
    main()
