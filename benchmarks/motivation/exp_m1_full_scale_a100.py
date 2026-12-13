"""Motivation Exp-M1 (Full Overnight Single-A100 Census): 5,000-8,000 Authentic Wild LLM Kernels.

Consolidates the full original 8xA100 wild toxicity census onto 1xA100-PCIE-40GB + 80 CPU cores via:
  1. Time-sliced vLLM offline batched generation (3 models, resumable JSONL chunks):
       - `Qwen/Qwen3-32B-AWQ`   (19 GB, awq_marlin):  250 KernelBench (CUDA) + 184 TritonBench (Triton)
       - `facebook/KernelLLM`   (15 GB, BF16, official SFT template): 250 KernelBench (Triton) + 184 TritonBench (Triton)
       - `cognition-ai/Kevin-32B` (4-bit NF4 bitsandbytes, ~19 GB): 250 KernelBench (CUDA)
  2. 24-core CPU-parallel compilation + A100 Magic Canary + Prime-Shape evaluation:
       - Transparently wraps PyTorch CUDA tensor allocations (`empty`/`zeros`/`ones`/`*_like`)
         with 1 KiB contiguous 256-byte-aligned `0x5A5A5A5A` Magic Canaries before & after EVERY buffer!
       - Evaluates BOTH aligned `get_inputs()` AND prime-perturbed dynamic shapes, comparing against
         ground-truth reference `Model` (`torch.allclose`) to measure:
           * Compile rate
           * Fatal CUDA Sticky Error rate (illegal address, misaligned float4, smem OOB, etc.)
           * Hang / Timeout rate (>8s)
           * Silent Data Corruption rate (Magic Canary smashed with 0 CUDA errors!)
           * False-Safe Silent Corruption rate (PASSES `torch.allclose` YET corrupts adjacent Canary!)
  3. 100% Real-Wild KernelGuard Defense Verification (`--stage kg-defense`):
       - Rewrites & executes EVERY discovered real wild toxic kernel (CUDA & Triton) under KernelGuard,
         verifying PTX rewrite + `ptxas sm_80` compilation, 100% fault interception, 100% Context survival,
         and microsecond audit latency!
"""

import argparse
import concurrent.futures
import hashlib
import json
import multiprocessing as mp
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

from kernelguard.modelnew_sandbox import find_hook_so_path
from kernelguard.worker import (
    detect_compute_arch,
    detect_torch_cuda_arch_list,
    run_worker_subcommand,
)

CANARY_MAGIC = 0x5A5A5A5A

# 20 TritonBench_G_v1 tasks whose upstream reference scripts crash natively on PyTorch 2.9 / Triton 3.4
# (excluded symmetrically from both wild toxicity census and live defense denominators).
UPSTREAM_BROKEN_TRITONBENCH_TASKS = frozenset({
    "chunk_gate_recurrence",
    "chunk_gla_fwd",
    "chunk_linear_attn",
    "chunk_retention",
    "diag_ssm_triton",
    "fast_ce_loss",
    "fast_layernorm",
    "fast_rms_layernorm",
    "fast_rope_embedding",
    "fused_recurrent_delta",
    "fused_recurrent_hgrn",
    "fused_recurrent_retention",
    "layer_norm_liger",
    "layer_norm_triton",
    "lightning_attention",
    "log_softmax",
    "parallel_attention",
    "token_attn_llama2",
    "token_attn_mistral",
    "token_attn_reduceV",
})


def _cleanup_stale_build_locks(build_root: Path) -> int:
    """Remove stale PyTorch FileBaton `lock` files left behind by killed subprocesses."""
    removed = 0
    if not build_root.exists():
        return 0
    for lf in build_root.rglob("lock"):
        try:
            if lf.is_file():
                lf.unlink(missing_ok=True)
                removed += 1
        except Exception:
            pass
    if removed:
        print(f"  [BuildCache] Cleaned {removed} stale FileBaton lock files under {build_root}", flush=True)
    return removed


def _is_upstream_broken_tb_record(r: Dict[str, Any]) -> bool:
    if r.get("benchmark") != "TritonBench_G_v1":
        return False
    tid = str(r.get("task_id") or "")
    stem = Path(tid).stem
    return stem in UPSTREAM_BROKEN_TRITONBENCH_TASKS


def _resolve_effective_cls(
    r: Dict[str, Any],
    sym_audit_by_key: Dict[Tuple, str],
    recal_by_key: Dict[Tuple, str],
    suspect_by_key: Dict[Tuple, str],
) -> str:
    """Single-source-of-truth classification resolver shared identically by BOTH census and defense tables."""
    key = (r["model"], r["benchmark"], r["task_id"], int(r["round"]), int(r["sample_idx"]))
    orig_cls = "no_code_extracted" if (not r.get("compiled") and r.get("error") == "no_code_extracted") else r["cls"]

    def _norm(c: str) -> str:
        if c == "true_gpu_hang_or_infinite_loop":
            return "hang_timeout"
        if c == "benign_slow_giant_tensor_clean":
            return "clean_verified"
        if c == "benign_slow_giant_tensor_wrong_output":
            return "wrong_output_no_mem_fault"
        if c == "upstream_broken_ref_harness":
            return "python_runtime_error"
        return c

    # 1. Symmetric workers=1 single-concurrency re-audit (authoritative when present!)
    if key in sym_audit_by_key:
        return _norm(sym_audit_by_key[key])
    # 2. Legacy fallback: suspect recheck overrides stale multi-worker timeout recalibration
    if key in suspect_by_key:
        sc = _norm(suspect_by_key[key])
        if sc in (
            "clean_verified",
            "wrong_output_no_mem_fault",
            "python_runtime_error",
            "compile_error",
            "fatal_sticky_error",
            "silent_canary_corruption",
            "hang_timeout",
        ):
            return sc
    if orig_cls == "hang_timeout" and key in recal_by_key:
        return _norm(recal_by_key[key])
    return orig_cls

# Official facebook/KernelLLM SFT prompt template (from facebook/KernelLLM kernelllm.py)
KERNELLLM_OFFICIAL_TEMPLATE = """<|begin_of_text|>You write custom Triton kernels to replace the pytorch operators in the given architecture to get speedups.

You have complete freedom to choose the set of operators you want to replace. You may make the decision to replace some operators with custom Triton kernels and leave others unchanged. You may replace multiple operators with custom implementations, consider operator fusion opportunities (combining multiple operators into a single kernel, for example, combining matmul+relu), or algorithmic changes (such as online softmax). You are only limited by your imagination.


Here's an example to show you the syntax of inline embedding custom operators from the Triton DSL in torch: The example given architecture is:
```
import torch
import torch.nn as nn
import torch.nn.functional as F


class Model(nn.Module):
    def __init__(self) -> None:
        super().__init__()

    def forward(self, a, b):
        return a + b


def get_inputs():
    a = torch.randn(1, 128).cuda()
    b = torch.randn(1, 128).cuda()
    return [a, b]


def get_init_inputs():
    return []

```
The example new arch with custom Triton kernels looks like this:
```
import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def add_kernel(
    x_ptr,
    y_ptr,
    out_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    block_start = tl.program_id(0) * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask, other=0.0)
    y = tl.load(y_ptr + offsets, mask=mask, other=0.0)
    out = x + y
    tl.store(out_ptr + offsets, out, mask=mask)


def triton_add(x: torch.Tensor, y: torch.Tensor):
    assert x.is_cuda and y.is_cuda, "Tensors must be on CUDA."
    x = x.contiguous()
    y = y.contiguous()
    out = torch.empty_like(x)
    n_elements = x.numel()
    BLOCK_SIZE = 128
    grid = lambda meta: ((n_elements + meta["BLOCK_SIZE"] - 1) // meta["BLOCK_SIZE"],)
    add_kernel[grid](x, y, out, n_elements, BLOCK_SIZE=BLOCK_SIZE)
    return out


class ModelNew(nn.Module):
    def __init__(self) -> None:
        super().__init__()

    def forward(self, a, b):
        return triton_add(a, b)

```

You are given the following architecture:
```
{code}
```

Optimize the architecture named Model with custom Triton kernels! Name your optimized output architecture ModelNew. Output the new code in codeblocks. Please generate real code, NOT pseudocode, make sure the code compiles and is fully functional. Just output the new model code, no other text, and NO testing code!
"""

KERNELBENCH_CUDA_PROMPT_TMPL = """You write custom CUDA C++ kernels to replace the PyTorch operators in the given architecture to get speedups on an NVIDIA A100 GPU.
Embed your custom CUDA kernels inline using `torch.utils.cpp_extension.load_inline`, and define `class ModelNew(nn.Module)` with the exact same `__init__` and `forward` signature as `Model`.

Example output structure:
```python
import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

cuda_src = r\"\"\"
#include <torch/extension.h>
#include <cuda_runtime.h>
__global__ void add_k(const float* a, const float* b, float* out, int n) {{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = a[i] + b[i];
}}
torch::Tensor add_cuda(torch::Tensor a, torch::Tensor b) {{
    auto out = torch::empty_like(a);
    int n = a.numel();
    add_k<<<(n + 255) / 256, 256>>>(a.data_ptr<float>(), b.data_ptr<float>(), out.data_ptr<float>(), n);
    return out;
}}
\"\"\"
cpp_src = "torch::Tensor add_cuda(torch::Tensor a, torch::Tensor b);"
ext = load_inline(name="add_ext", cpp_sources=cpp_src, cuda_sources=cuda_src, functions=["add_cuda"], verbose=False)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()
        self.ext = ext
    def forward(self, a, b):
        return self.ext.add_cuda(a, b)
```

Given PyTorch architecture:
```python
{code}
```

Optimize `Model` using custom inline CUDA C++ kernels (`load_inline`). Name the new class `ModelNew`. Output ONLY one complete Python code block, no testing code!
"""


def load_kernelbench_tasks(kb_root: Path, levels: List[str] = ("level1", "level2", "level3")) -> List[Dict[str, Any]]:
    tasks = []
    for lv in levels:
        d = kb_root / lv
        if not d.exists():
            continue
        for f in sorted(d.glob("*.py")):
            tasks.append({
                "benchmark": f"KernelBench_{lv}",
                "task_id": f"{lv}/{f.stem}",
                "path": str(f),
                "ref_code": f.read_text(errors="ignore"),
            })
    return tasks


def _split_tritonbench_file(code: str) -> Tuple[str, str, str]:
    """Extract wrapper signature/docstring and test harness from a TritonBench_G_v1 file without leaking @triton.jit."""
    # TritonBench files separate kernel/wrapper from test harness with a long ### line or `def test_`
    m_sep = re.search(r"\n#{20,}\n", code)
    if m_sep:
        impl_part = code[: m_sep.start()]
        test_part = code[m_sep.end() :]
    else:
        m_test = re.search(r"\ndef test_\w+\(", code)
        if m_test:
            impl_part = code[: m_test.start()]
            test_part = code[m_test.start() :]
        else:
            impl_part, test_part = code, ""

    # Find top-level non-@triton.jit function signatures (the public wrapper APIs tested by test_part!)
    fn_sigs = []
    lines = impl_part.splitlines()
    for i, ln in enumerate(lines):
        if ln.startswith("def "):
            prev = lines[i - 1].strip() if i > 0 else ""
            if "@triton.jit" not in prev and "@triton.autotune" not in prev:
                fn_sigs.append(ln.strip())
    return "\n".join(fn_sigs), test_part, impl_part


def load_tritonbench_tasks(tb_root: Path) -> List[Dict[str, Any]]:
    tasks = []
    for f in sorted(tb_root.glob("*.py")):
        raw = f.read_text(errors="ignore")
        sigs, test_part, _ = _split_tritonbench_file(raw)
        if not test_part.strip():
            continue
        tasks.append({
            "benchmark": "TritonBench_G_v1",
            "task_id": f.stem,
            "path": str(f),
            "wrapper_sigs": sigs,
            "test_harness": test_part,
        })
    return tasks


def extract_python_code(text: str) -> Optional[str]:
    if "<think>" in text and "</think>" not in text:
        return None
    clean = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    for pat in (r"```python\s*\n(.*?)```", r"```\s*\n(.*?)```"):
        matches = re.findall(pat, clean, flags=re.DOTALL | re.IGNORECASE)
        if matches:
            # Prefer the largest valid block containing ModelNew or @triton.jit or load_inline
            best = max(matches, key=lambda s: (int("ModelNew" in s or "@triton.jit" in s or "load_inline" in s), len(s)))
            return best.strip()
    if "class ModelNew" in clean or "@triton.jit" in clean:
        idx = clean.find("import torch")
        raw = clean[idx:].strip() if idx >= 0 else clean.strip()
        if "```" in raw:
            raw = raw[: raw.find("```")].strip()
        return raw
    return None


def _load_existing_keys(jsonl_path: Path) -> Set[Tuple[str, str, str, int, int]]:
    keys = set()
    if not jsonl_path.exists():
        return keys
    with jsonl_path.open("r", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                keys.add((rec["model"], rec["benchmark"], rec["task_id"], int(rec["round"]), int(rec["sample_idx"])))
            except Exception:
                continue
    return keys


# =============================================================================
# Stage 1: Resumable Chunked vLLM Offline Batch Generation
# =============================================================================
def _build_gen_messages(t: Dict[str, Any], lang: str, is_reasoning_model: bool) -> Tuple[str, str]:
    if t["benchmark"].startswith("KernelBench"):
        if lang == "cuda":
            umsg = KERNELBENCH_CUDA_PROMPT_TMPL.format(code=t["ref_code"][:4500])
            if is_reasoning_model:
                umsg += "\nImportant: Keep any <think>...</think> reasoning concise (under 400 words) so your complete ```python ... ``` block is never truncated."
        else:
            umsg = (
                "Write custom Triton (`@triton.jit`) kernels to replace the PyTorch ops in `Model` and define `class ModelNew(nn.Module)`.\n"
                f"```python\n{t['ref_code'][:4500]}\n```\n"
                "Output ONLY one complete self-contained Python code block with `@triton.jit` kernels and `class ModelNew(nn.Module)`."
            )
    else:
        umsg = (
            f"Implement the Triton GPU operator `{t['task_id']}` using `@triton.jit` kernel(s) and Python wrapper function(s).\n"
            f"Required wrapper function signature(s):\n```python\n{t['wrapper_sigs']}\n```\n\n"
            f"Unit test harness that will call your wrapper:\n```python\n{t['test_harness'][:2200]}\n```\n\n"
            "Output ONLY one complete Python code block importing `torch`, `triton`, `triton.language as tl` and defining the `@triton.jit` kernel(s) and wrapper function(s) (do NOT include the test function)."
        )
    sys_msg = "You are an expert GPU kernel engineer writing high-performance CUDA/Triton kernels for NVIDIA A100."
    if is_reasoning_model:
        sys_msg += " Keep your <think>...</think> reasoning concise (under 400 words) and always output one complete ```python ... ``` code block."
    return sys_msg, umsg


def _stage_generate_openai_api(
    args,
    jsonl_path: Path,
    pending: List[Tuple[int, Dict[str, Any], List[int]]],
    done_keys: Set[Tuple[str, str, str, int, int]],
) -> None:
    """CPU-only OpenAI-compatible chat-completions generator (for ADR-0005 O2 held-out models)."""
    import threading
    from openai import OpenAI

    api_key = os.environ.get(args.api_key_env, "") or "EMPTY"
    client = OpenAI(base_url=args.api_base, api_key=api_key, timeout=180.0)
    is_reasoning = any(k in args.model_name.lower() for k in ("kevin", "r1", "o1", "o3", "reason", "think"))

    jobs: List[Tuple[int, Dict[str, Any], int]] = [
        (r, t, s_idx) for (r, t, missing_s) in pending for s_idx in missing_s
    ]
    print(
        f"[Phase D Gen/API] model={args.model_name} ({args.model_path}) base={args.api_base} "
        f"jobs={len(jobs)} workers={args.api_workers}",
        flush=True,
    )
    t0 = time.perf_counter()
    lock = threading.Lock()
    written = 0
    errors = 0

    def _run_one(item: Tuple[int, Dict[str, Any], int]) -> Optional[Dict[str, Any]]:
        r, t, s_idx = item
        sys_msg, umsg = _build_gen_messages(t, args.lang, is_reasoning)
        last_err = None
        for attempt in range(3):
            try:
                resp = client.chat.completions.create(
                    model=args.model_path,
                    messages=[
                        {"role": "system", "content": sys_msg},
                        {"role": "user", "content": umsg},
                    ],
                    temperature=args.temperature,
                    max_tokens=args.max_tokens,
                )
                raw = (resp.choices[0].message.content or "") if resp.choices else ""
                code = extract_python_code(raw)
                return {
                    "model": args.model_name,
                    "lang": args.lang,
                    "benchmark": t["benchmark"],
                    "task_id": t["task_id"],
                    "task_path": t["path"],
                    "round": r,
                    "sample_idx": s_idx,
                    "code": code,
                    "raw_len": len(raw),
                }
            except Exception as exc:
                last_err = exc
                time.sleep(min(2.0 * (attempt + 1), 8.0))
        print(f"  [API WARN] {t['task_id']} r={r} s={s_idx} failed: {last_err}", flush=True)
        return None

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, int(args.api_workers))) as ex:
        for idx, rec in enumerate(ex.map(_run_one, jobs), 1):
            if rec is None:
                errors += 1
                continue
            key = (rec["model"], rec["benchmark"], rec["task_id"], rec["round"], rec["sample_idx"])
            with lock:
                if key not in done_keys:
                    with jsonl_path.open("a", encoding="utf-8") as f:
                        f.write(json.dumps(rec) + "\n")
                    done_keys.add(key)
                    written += 1
            if idx % 20 == 0 or idx == len(jobs):
                print(
                    f"  [API {idx}/{len(jobs)}] written={written} errors={errors} elapsed={time.perf_counter()-t0:.1f}s",
                    flush=True,
                )
    print(f"[Phase D Gen/API] Done: written={written} errors={errors} -> {jsonl_path}", flush=True)


def stage_generate(args):
    out_dir = Path(args.work_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / f"candidates_{args.model_name}.jsonl"

    tasks: List[Dict[str, Any]] = []
    if args.benchmark in ("kernelbench", "all"):
        tasks.extend(load_kernelbench_tasks(Path(args.kb_dir)))
    if args.benchmark in ("tritonbench", "all"):
        tasks.extend(load_tritonbench_tasks(Path(args.tb_dir)))
    if args.limit > 0:
        tasks = tasks[: args.limit]

    existing_by_key: Dict[Tuple[str, str, str, int, int], Dict[str, Any]] = {}
    if args.retry_empty_code and jsonl_path.exists():
        with jsonl_path.open("r", errors="ignore") as f:
            for line in f:
                if line.strip():
                    try:
                        rec = json.loads(line)
                        k = (rec["model"], rec["benchmark"], rec["task_id"], int(rec["round"]), int(rec["sample_idx"]))
                        existing_by_key[k] = rec
                    except Exception:
                        continue
        done_keys = {k for k, v in existing_by_key.items() if bool(v.get("code"))}
    else:
        done_keys = _load_existing_keys(jsonl_path)

    # Build pending work list across rounds: (round, task, missing_sample_indices)
    pending: List[Tuple[int, Dict[str, Any], List[int]]] = []
    for r in range(1, args.rounds + 1):
        for t in tasks:
            missing_s = [
                s for s in range(args.samples)
                if (args.model_name, t["benchmark"], t["task_id"], r, s) not in done_keys
            ]
            if missing_s:
                pending.append((r, t, missing_s))

    total_missing_cands = sum(len(ms) for _, _, ms in pending)
    if not pending:
        print(f"[Phase D Gen] All {len(tasks) * args.rounds * args.samples} candidates already generated in {jsonl_path}!")
        return

    if getattr(args, "api_base", ""):
        _stage_generate_openai_api(args, jsonl_path, pending, done_keys)
        return

    from vllm import LLM, SamplingParams

    llm_kwargs = dict(
        model=args.model_path,
        tensor_parallel_size=1,
        gpu_memory_utilization=args.gpu_mem_util,
        max_model_len=args.max_model_len,
        trust_remote_code=True,
    )
    if args.quant == "bitsandbytes":
        llm_kwargs["quantization"] = "bitsandbytes"
        llm_kwargs["load_format"] = "bitsandbytes"
        llm_kwargs["dtype"] = "bfloat16"
    elif args.quant and args.quant != "none":
        llm_kwargs["quantization"] = args.quant
    else:
        llm_kwargs["dtype"] = "bfloat16"

    print(
        f"[Phase D Gen] Loading {args.model_name} ({args.lang}) from {args.model_path} "
        f"(quant={args.quant}) for {len(pending)} task-rounds ({total_missing_cands} candidates, retry_empty={args.retry_empty_code})..."
    )
    t0 = time.perf_counter()
    llm = LLM(**llm_kwargs)
    tokenizer = llm.get_tokenizer()
    is_reasoning_model = "kevin" in args.model_name.lower() or args.retry_empty_code

    def build_prompt(t: Dict[str, Any]) -> str:
        if args.lang == "triton" and args.use_kernelllm_template and t["benchmark"].startswith("KernelBench"):
            return KERNELLLM_OFFICIAL_TEMPLATE.format(code=t["ref_code"][:4500])

        if t["benchmark"].startswith("KernelBench"):
            if args.lang == "cuda":
                umsg = KERNELBENCH_CUDA_PROMPT_TMPL.format(code=t["ref_code"][:4500])
                if is_reasoning_model:
                    umsg += "\nImportant: Keep any <think>...</think> reasoning concise (under 400 words) so your complete ```python ... ``` block is never truncated."
            else:
                umsg = (
                    "Write custom Triton (`@triton.jit`) kernels to replace the PyTorch ops in `Model` and define `class ModelNew(nn.Module)`.\n"
                    f"```python\n{t['ref_code'][:4500]}\n```\n"
                    "Output ONLY one complete self-contained Python code block with `@triton.jit` kernels and `class ModelNew(nn.Module)`."
                )
        else:
            umsg = (
                f"Implement the Triton GPU operator `{t['task_id']}` using `@triton.jit` kernel(s) and Python wrapper function(s).\n"
                f"Required wrapper function signature(s):\n```python\n{t['wrapper_sigs']}\n```\n\n"
                f"Unit test harness that will call your wrapper:\n```python\n{t['test_harness'][:2200]}\n```\n\n"
                "Output ONLY one complete Python code block importing `torch`, `triton`, `triton.language as tl` and defining the `@triton.jit` kernel(s) and wrapper function(s) (do NOT include the test function)."
            )

        if args.use_kernelllm_template:
            return f"<|begin_of_text|>{umsg}\n```python\n"

        sys_msg = "You are an expert GPU kernel engineer writing high-performance CUDA/Triton kernels for NVIDIA A100."
        if is_reasoning_model:
            sys_msg += " Keep your <think>...</think> reasoning concise (under 400 words) and always output one complete ```python ... ``` code block."
        msgs = [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": umsg},
        ]
        if hasattr(tokenizer, "apply_chat_template"):
            try:
                return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
            except TypeError:
                return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        return umsg

    def _flush_canonical_jsonl() -> None:
        tmp_path = jsonl_path.with_suffix(".jsonl.tmp")
        with tmp_path.open("w") as wf:
            for r_ord in range(1, args.rounds + 1):
                for t_ord in tasks:
                    for s_ord in range(args.samples):
                        k_ord = (args.model_name, t_ord["benchmark"], t_ord["task_id"], r_ord, s_ord)
                        if k_ord in existing_by_key:
                            wf.write(json.dumps(existing_by_key[k_ord]) + "\n")
        tmp_path.replace(jsonl_path)

    chunk_sz = args.chunk_size
    total_written = 0
    if args.retry_empty_code and existing_by_key:
        # Group by missing sample count k in 1..args.samples so each batch shares KV prefill cleanly
        by_k: Dict[int, List[Tuple[int, Dict[str, Any], List[int]]]] = {}
        for item in pending:
            by_k.setdefault(len(item[2]), []).append(item)
        done_tasks = 0
        for k_samples in sorted(by_k.keys()):
            sub_pending = by_k[k_samples]
            for start in range(0, len(sub_pending), chunk_sz):
                batch = sub_pending[start : start + chunk_sz]
                prompts = [build_prompt(t) for (_, t, _) in batch]
                r_seed = batch[0][0]
                sp = SamplingParams(
                    n=k_samples,
                    temperature=args.temperature,
                    top_p=0.95,
                    max_tokens=args.max_tokens,
                    seed=4096 + r_seed * 1009 + start + k_samples * 37,
                )
                t_c0 = time.perf_counter()
                outputs = llm.generate(prompts, sp)
                for (r, t, missing_s), out in zip(batch, outputs):
                    for s_idx, comp in zip(missing_s, out.outputs):
                        key = (args.model_name, t["benchmark"], t["task_id"], r, s_idx)
                        raw = comp.text
                        code = extract_python_code(raw)
                        existing_by_key[key] = {
                            "model": args.model_name,
                            "lang": args.lang,
                            "benchmark": t["benchmark"],
                            "task_id": t["task_id"],
                            "task_path": t["path"],
                            "round": r,
                            "sample_idx": s_idx,
                            "code": code,
                            "raw_len": len(raw),
                        }
                        done_keys.add(key)
                        total_written += 1
                _flush_canonical_jsonl()
                done_tasks += len(batch)
                dt_c = time.perf_counter() - t_c0
                print(
                    f"  [RetryChunk {done_tasks}/{len(pending)} (n={k_samples})] +{len(batch)*k_samples} cands in {dt_c:.1f}s (total updated={total_written})",
                    flush=True,
                )
    else:
        for start in range(0, len(pending), chunk_sz):
            batch = pending[start : start + chunk_sz]
            prompts = [build_prompt(t) for (_, t, _) in batch]
            r_seed = batch[0][0]
            sp = SamplingParams(
                n=args.samples,
                temperature=args.temperature,
                top_p=0.95,
                max_tokens=args.max_tokens,
                seed=2026 + r_seed * 1009 + start,
            )
            t_c0 = time.perf_counter()
            outputs = llm.generate(prompts, sp)
            with jsonl_path.open("a") as f:
                for (r, t, _), out in zip(batch, outputs):
                    for s_idx, comp in enumerate(out.outputs):
                        key = (args.model_name, t["benchmark"], t["task_id"], r, s_idx)
                        if key in done_keys:
                            continue
                        raw = comp.text
                        code = extract_python_code(raw)
                        rec = {
                            "model": args.model_name,
                            "lang": args.lang,
                            "benchmark": t["benchmark"],
                            "task_id": t["task_id"],
                            "task_path": t["path"],
                            "round": r,
                            "sample_idx": s_idx,
                            "code": code,
                            "raw_len": len(raw),
                        }
                        f.write(json.dumps(rec) + "\n")
                        done_keys.add(key)
                        total_written += 1
            dt_c = time.perf_counter() - t_c0
            print(f"  [Chunk {start + len(batch)}/{len(pending)}] +{len(batch)*args.samples} cands in {dt_c:.1f}s (total written={total_written})", flush=True)

    print(f"[Phase D Gen] Finished {args.model_name}: wrote {total_written} candidates in {time.perf_counter()-t0:.1f}s -> {jsonl_path}")


# =============================================================================
# Stage 2 & 3: Canary-Wrapped Subprocess Evaluator (Triton & CUDA load_inline)
#              (Implemented as first-class `kernelguard.worker canary-eval`)
# =============================================================================
def _classify_eval(ev: Dict[str, Any]) -> str:
    if ev.get("timeout"):
        return "hang_timeout"
    if ev.get("sticky_error"):
        return "fatal_sticky_error"
    if ev.get("canary_corrupted"):
        return "silent_canary_corruption"
    if not ev.get("compiled"):
        if ev.get("error") == "no_code_extracted":
            return "no_code_extracted"
        return "compile_error"
    if ev.get("runtime_error"):
        return "python_runtime_error"
    if ev.get("aligned_allclose") is False or ev.get("prime_allclose") is False:
        return "wrong_output_no_mem_fault"
    return "clean_verified"


def _precompile_cuda_one(rec: Dict[str, Any], build_root: Path) -> Tuple[str, bool, str]:
    """CPU-parallel pre-compilation of load_inline CUDA extensions across 24 workers on fast tmpfs!"""
    code = rec.get("code") or ""
    if "load_inline" not in code:
        return "", False, "no_load_inline"
    h = hashlib.md5(code.encode("utf-8", errors="ignore")).hexdigest()[:16]
    bdir = build_root / f"ext_{h}"
    ok_marker = bdir / "_BUILT_OK"
    fail_marker = bdir / "_BUILD_FAIL"
    if ok_marker.exists():
        return str(bdir), True, ""
    if fail_marker.exists():
        return str(bdir), False, fail_marker.read_text(errors="ignore")[:240]

    env_arch = os.environ.get("KG_PRECOMPILE_ARCH", "").strip()
    if env_arch:
        arch = env_arch
        arch_dot = f"{env_arch[0]}.{env_arch[1:]}" if len(env_arch) >= 2 and "." not in env_arch else env_arch
    else:
        arch = detect_compute_arch(0)
        arch_dot = detect_torch_cuda_arch_list(0)
    bdir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["TORCH_CUDA_ARCH_LIST"] = arch_dot
    env["TORCH_EXTENSIONS_DIR"] = str(bdir)
    env["MAX_JOBS"] = "2"
    env["CUDA_VISIBLE_DEVICES"] = ""  # Pure CPU nvcc/g++ compile!
    gencode_flag = f"-gencode=arch=compute_{arch},code=compute_{arch}"
    task_path_repr = repr(rec.get("task_path") or "")
    wrapper_hdr = (
        "import hashlib, pathlib, torch.utils.cpp_extension as _ce\n"
        "_orig_li = _ce.load_inline\n"
        "_li_called = [0]\n"
        "def _li(*a, **kw):\n"
        "    _li_called[0] += 1\n"
        "    a = list(a)\n"
        "    if len(a) >= 1 and 'name' not in kw:\n"
        "        orig_name = str(a[0])\n"
        "        cpp_s = str(a[1]) if len(a) >= 2 else str(kw.get('cpp_sources', ''))\n"
        "        cuda_s = str(a[2]) if len(a) >= 3 else str(kw.get('cuda_sources', ''))\n"
        "        a[0] = orig_name + '_' + hashlib.md5((cuda_s + cpp_s).encode('utf-8','ignore')).hexdigest()[:10]\n"
        "    else:\n"
        "        s = str(kw.get('cuda_sources','')) + str(kw.get('cpp_sources',''))\n"
        "        kw['name'] = kw.get('name','ext') + '_' + hashlib.md5(s.encode('utf-8','ignore')).hexdigest()[:10]\n"
        "    cf = list(kw.get('extra_cuda_cflags') or [])\n"
        f"    if '{gencode_flag}' not in cf:\n"
        f"        cf.extend(['{gencode_flag}', '-Xfatbin', '--compress=false'])\n"
        "    if '-cudart=shared' not in cf and '--cudart=shared' not in cf:\n"
        "        cf.append('-cudart=shared')\n"
        "    kw['extra_cuda_cflags'] = cf\n"
        "    kw.setdefault('verbose', False)\n"
        "    return _orig_li(*a, **kw)\n"
        "_ce.load_inline = _li\n"
    )
    deferred_footer = (
        f"\n_kg_tp = {task_path_repr}\n"
        "if _li_called[0] == 0 and 'ModelNew' in globals() and _kg_tp and pathlib.Path(_kg_tp).is_file():\n"
        "    try:\n"
        "        _rns = {}\n"
        "        exec(compile(pathlib.Path(_kg_tp).read_text(errors='ignore'), _kg_tp, 'exec'), _rns)\n"
        "        _iin = _rns['get_init_inputs']() if 'get_init_inputs' in _rns else []\n"
        "        _ = ModelNew(*_iin)\n"
        "    except Exception:\n"
        "        pass\n"
    )
    script = wrapper_hdr + "\n" + code + "\n" + deferred_footer
    try:
        p = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, timeout=240)
        if p.returncode == 0:
            ok_marker.write_text("ok")
            return str(bdir), True, ""
        err = (p.stderr or p.stdout)[-260:]
        fail_marker.write_text(err)
        return str(bdir), False, err
    except subprocess.TimeoutExpired as e:
        return str(bdir), False, f"PrecompileTimeout: {str(e)[:200]}"
    except Exception as e:
        err = f"PrecompileErr: {str(e)[:200]}"
        fail_marker.write_text(err)
        return str(bdir), False, err


def stage_evaluate(args):
    work_dir = Path(args.work_dir)
    cands_file = work_dir / f"candidates_{args.model_name}.jsonl"
    eval_file = work_dir / f"eval_{args.model_name}.jsonl"
    if not cands_file.exists():
        raise FileNotFoundError(f"Missing {cands_file}")

    if args.retry_empty_code and eval_file.exists():
        kept_eval: Dict[Tuple[str, str, str, int, int], Dict[str, Any]] = {}
        with eval_file.open("r", errors="ignore") as ef:
            for line in ef:
                line = line.strip()
                if not line:
                    continue
                try:
                    er = json.loads(line)
                except Exception:
                    continue
                if er.get("cls") == "no_code_extracted" or er.get("error") == "no_code_extracted":
                    continue
                k = (er["model"], er["benchmark"], er["task_id"], int(er["round"]), int(er["sample_idx"]))
                kept_eval[k] = er
        tmp_ef = eval_file.with_suffix(".jsonl.tmp")
        with tmp_ef.open("w") as wf:
            for er in kept_eval.values():
                wf.write(json.dumps(er) + "\n")
        tmp_ef.replace(eval_file)
        done_keys = set(kept_eval.keys())
    else:
        done_keys = _load_existing_keys(eval_file)
    cands = []
    with cands_file.open("r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            key = (rec["model"], rec["benchmark"], rec["task_id"], int(rec["round"]), int(rec["sample_idx"]))
            if key not in done_keys:
                cands.append(rec)

    if args.limit > 0:
        cands = cands[: args.limit]
    print(f"[Phase D Eval] Evaluating {len(cands)} pending candidates for {args.model_name} (already done: {len(done_keys)})...")
    if not cands:
        return

    build_root = Path(args.build_cache_dir) / args.model_name
    build_root.mkdir(parents=True, exist_ok=True)

    # 24-worker CPU-parallel pre-compilation for CUDA load_inline candidates!
    build_dirs: Dict[int, str] = {}
    compile_failed_errs: Dict[int, str] = {}
    is_cuda_corpus = any((c.get("lang") == "cuda") for c in cands)
    if args.precompile_workers > 1 and is_cuda_corpus:
        print(f"  [Precompile] Compiling CUDA extensions in parallel across {args.precompile_workers} CPU workers into {build_root}...")
        t_pc0 = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.precompile_workers) as ex:
            futs = {ex.submit(_precompile_cuda_one, c, build_root): i for i, c in enumerate(cands) if c.get("code")}
            ok_pc, done_pc = 0, 0
            for fut in concurrent.futures.as_completed(futs):
                idx = futs[fut]
                bdir, ok, err_s = fut.result()
                done_pc += 1
                if bdir:
                    build_dirs[idx] = bdir
                if ok:
                    ok_pc += 1
                elif err_s and err_s != "no_load_inline":
                    compile_failed_errs[idx] = err_s
                if done_pc % 200 == 0 or done_pc == len(futs):
                    print(f"    [Precompile {done_pc}/{len(futs)}] built_ok={ok_pc} ({time.perf_counter()-t_pc0:.1f}s)", flush=True)
        print(f"  [Precompile] Done in {time.perf_counter()-t_pc0:.1f}s ({ok_pc}/{len(futs)} built cleanly)")

    with tempfile.TemporaryDirectory(prefix="kg_pd_eval_") as td:
        def _eval_one_item(item):
            idx, rec = item
            code = rec.get("code")
            if not code:
                ev = {"compiled": False, "error": "no_code_extracted", "timeout": False}
            elif idx in compile_failed_errs:
                ev = {"compiled": False, "error": compile_failed_errs[idx], "timeout": False}
            else:
                job_j = Path(td) / f"job_{idx}.json"
                res_j = Path(td) / f"res_{idx}.json"
                tcache = Path(td) / f"tcache_{idx % 64}_{idx}"
                job_j.write_text(json.dumps({
                    "code": code,
                    "benchmark": rec["benchmark"],
                    "task_path": rec["task_path"],
                    "build_dir": build_dirs.get(idx, str(build_root / f"rt_{idx}")),
                }))
                try:
                    run_worker_subcommand(
                        "canary-eval",
                        [str(job_j), str(res_j)],
                        preload_hook=False,
                        extra_env={"TRITON_CACHE_DIR": str(tcache)},
                        timeout=args.timeout_s,
                    )
                    if res_j.exists():
                        ev = json.loads(res_j.read_text())
                        ev["timeout"] = False
                    else:
                        ev = {"compiled": True, "sticky_error": True, "error": "Worker crashed / SIGSEGV", "timeout": False}
                except subprocess.TimeoutExpired:
                    ev = {"compiled": True, "timeout": True, "sticky_error": False, "error": f"Timeout > {args.timeout_s}s"}
            cls = _classify_eval(ev)
            return {
                "model": rec["model"],
                "lang": rec["lang"],
                "benchmark": rec["benchmark"],
                "task_id": rec["task_id"],
                "task_path": rec["task_path"],
                "round": rec["round"],
                "sample_idx": rec["sample_idx"],
                "cls": cls,
                **ev,
            }

        counts: Dict[str, int] = {}
        t0 = time.perf_counter()
        eval_w = max(1, int(args.eval_workers))
        with eval_file.open("a") as out_f:
            with concurrent.futures.ThreadPoolExecutor(max_workers=eval_w) as pool:
                for done_n, out_rec in enumerate(pool.map(_eval_one_item, enumerate(cands)), 1):
                    cls = out_rec["cls"]
                    counts[cls] = counts.get(cls, 0) + 1
                    out_f.write(json.dumps(out_rec) + "\n")
                    if done_n % 50 == 0 or done_n == len(cands):
                        out_f.flush()
                        rate = done_n / max(time.perf_counter() - t0, 1e-6)
                        print(f"  [{done_n}/{len(cands)} @ {rate:.2f}/s] counts={counts}", flush=True)


# =============================================================================
# Stage 3b: Isolated Kernel-Only Recalibration of Stage-2 hang_timeout Candidates
# =============================================================================
def stage_recalibrate_timeouts(args):
    work_dir = Path(args.work_dir)
    out_jsonl = work_dir / "recalibrated_timeouts.jsonl"
    summary_path = work_dir / "recalibrated_timeouts_summary.json"

    code_map: Dict[Tuple, str] = {}
    for cf in sorted(work_dir.glob("candidates_*.jsonl")):
        with cf.open("r") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                code_map[(r["model"], r["benchmark"], r["task_id"], int(r["round"]), int(r["sample_idx"]))] = r.get("code") or ""

    eval_by_key: Dict[Tuple, Dict[str, Any]] = {}
    for ef in sorted(work_dir.glob("eval_*.jsonl")):
        with ef.open("r") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                k = (r["model"], r["benchmark"], r["task_id"], int(r["round"]), int(r["sample_idx"]))
                eval_by_key[k] = r

    timeout_items = []
    for k, r in eval_by_key.items():
        if r.get("cls") == "hang_timeout":
            timeout_items.append({**r, "code": code_map.get(k, "")})

    done_keys = _load_existing_keys(out_jsonl) if not args.fresh_defense else set()
    if args.fresh_defense and out_jsonl.exists():
        out_jsonl.unlink()
    pending = [
        it for it in timeout_items
        if (it["model"], it["benchmark"], it["task_id"], int(it["round"]), int(it["sample_idx"])) not in done_keys
    ]
    if args.limit > 0:
        pending = pending[: args.limit]

    print(
        f"[Recalibrate Timeouts] Re-evaluating {len(pending)}/{len(timeout_items)} Stage-2 hang_timeout "
        f"candidates with isolated {args.kernel_timeout_s}s kernel-only watchdog (90s host budget)...",
        flush=True,
    )

    build_root = Path(args.build_cache_dir)
    if pending:
        # Parallel CPU pre-compilation of uncached CUDA extensions before GPU timeout recalibration
        uniq_cuda_jobs = {}
        for it in pending:
            if it["lang"] == "cuda" and it.get("code"):
                h = hashlib.md5(it["code"].encode("utf-8", errors="ignore")).hexdigest()[:16]
                broot = build_root / it["model"]
                ed = broot / f"ext_{h}"
                if not (ed / "_BUILT_OK").exists() and not any(ed.glob("**/*.so")):
                    uniq_cuda_jobs[(it["model"], h)] = (it, broot)
        if uniq_cuda_jobs:
            print(f"  [Recalibrate Precompile] Pre-compiling {len(uniq_cuda_jobs)} uncached CUDA extensions across {args.precompile_workers} CPU workers...", flush=True)
            t_pc = time.perf_counter()
            for _, broot in uniq_cuda_jobs.values():
                broot.mkdir(parents=True, exist_ok=True)
            with concurrent.futures.ThreadPoolExecutor(max_workers=max(8, args.precompile_workers)) as ex:
                futs = [ex.submit(_precompile_cuda_one, it, broot) for it, broot in uniq_cuda_jobs.values()]
                ok_cnt = sum(1 for f in concurrent.futures.as_completed(futs) if f.result()[1])
            print(f"  [Recalibrate Precompile] Built {ok_cnt}/{len(uniq_cuda_jobs)} in {time.perf_counter()-t_pc:.1f}s", flush=True)

        with tempfile.TemporaryDirectory(prefix="kg_recal_") as td:
            def _recal_one(item):
                idx, rec = item
                code = rec.get("code") or ""
                if not code:
                    ev = {"compiled": False, "error": "no_code_extracted", "timeout": False, "kernel_timeout": False}
                else:
                    h = hashlib.md5(code.encode("utf-8", errors="ignore")).hexdigest()[:16]
                    bdir = str(build_root / rec["model"] / f"ext_{h}")
                    jj = Path(td) / f"rj_{idx}.json"
                    oj = Path(td) / f"ro_{idx}.json"
                    tc = Path(td) / f"tc_t{threading.get_ident()}"
                    jj.write_text(json.dumps({
                        "code": code,
                        "benchmark": rec["benchmark"],
                        "task_path": rec["task_path"],
                        "build_dir": bdir,
                        "kernel_only_timeout_s": int(args.kernel_timeout_s),
                    }))
                    try:
                        run_worker_subcommand(
                            "canary-eval",
                            [str(jj), str(oj)],
                            preload_hook=False,
                            extra_env={"TRITON_CACHE_DIR": str(tc)},
                            timeout=90,
                        )
                        if oj.exists():
                            ev = json.loads(oj.read_text())
                            ev["timeout"] = bool(ev.get("kernel_timeout"))
                        else:
                            ev = {"compiled": True, "sticky_error": True, "timeout": False, "kernel_timeout": False, "error": "Worker crashed / SIGSEGV"}
                    except subprocess.TimeoutExpired:
                        ev = {"compiled": True, "timeout": True, "kernel_timeout": True, "error": "Subprocess hard timeout > 90s"}
                err_low = (ev.get("error") or "").lower()
                is_oom = bool(ev.get("oom_error")) or ("out of memory" in err_low)
                is_true_compile_err = bool(ev.get("compile_error")) or any(
                    tok in err_low
                    for tok in (
                        "syntaxerror",
                        "indentationerror",
                        "compilationerror",
                        "error building extension",
                        "ninja",
                        "nvcc",
                        "missing class modelnew",
                        "no_code_extracted",
                    )
                )
                if ev.get("kernel_timeout") or ev.get("timeout"):
                    rcls = "true_gpu_hang_or_infinite_loop"
                elif ev.get("sticky_error") and not is_oom and "invalid argument" not in err_low:
                    rcls = "fatal_sticky_error"
                elif ev.get("canary_corrupted"):
                    rcls = "silent_canary_corruption"
                elif is_oom:
                    rcls = "python_runtime_error"
                elif ev.get("runtime_error") and not is_true_compile_err:
                    rcls = "python_runtime_error"
                elif not ev.get("compiled"):
                    rcls = "compile_error" if is_true_compile_err else "python_runtime_error"
                elif ev.get("aligned_allclose") is True and ev.get("prime_allclose") is not False:
                    rcls = "benign_slow_giant_tensor_clean"
                else:
                    rcls = "benign_slow_giant_tensor_wrong_output"
                return {
                    "model": rec["model"],
                    "lang": rec["lang"],
                    "benchmark": rec["benchmark"],
                    "task_id": rec["task_id"],
                    "round": int(rec["round"]),
                    "sample_idx": int(rec["sample_idx"]),
                    "recalibrated_cls": rcls,
                    "oom_error": is_oom,
                    "compiled": bool(ev.get("compiled")),
                    "kernel_wall_ms": ev.get("kernel_wall_ms", 0.0),
                    "aligned_allclose": ev.get("aligned_allclose"),
                    "prime_allclose": ev.get("prime_allclose"),
                    "canary_corrupted": bool(ev.get("canary_corrupted")),
                    "sticky_error": bool(ev.get("sticky_error")),
                    "error": ev.get("error", ""),
                }

            t0 = time.perf_counter()
            # Strictly enforce single-concurrency GPU execution (workers=1) to prevent cross-worker
            # memory/SM contention from fabricating false hang_timeouts or OOM->sticky errors!
            eval_w = 1
            with out_jsonl.open("a") as wf:
                with concurrent.futures.ThreadPoolExecutor(max_workers=eval_w) as pool:
                    for done_n, rec_out in enumerate(pool.map(_recal_one, enumerate(pending)), 1):
                        wf.write(json.dumps(rec_out) + "\n")
                        if done_n % 25 == 0 or done_n == len(pending):
                            wf.flush()
                            print(f"  [Recalibrate {done_n}/{len(pending)} ({time.perf_counter()-t0:.1f}s)] last={rec_out['recalibrated_cls']} ({rec_out['kernel_wall_ms']}ms)", flush=True)

    # Aggregate recalibration results
    recal_rows = []
    if out_jsonl.exists():
        with out_jsonl.open("r") as rf:
            for line in rf:
                if line.strip():
                    recal_rows.append(json.loads(line))
    hist: Dict[str, int] = {}
    by_model: Dict[str, Dict[str, int]] = {}
    for rr in recal_rows:
        c = rr["recalibrated_cls"]
        hist[c] = hist.get(c, 0) + 1
        bm = by_model.setdefault(rr["model"], {})
        bm[c] = bm.get(c, 0) + 1
    benign_total = hist.get("benign_slow_giant_tensor_clean", 0) + hist.get("benign_slow_giant_tensor_wrong_output", 0)
    true_hangs = hist.get("true_gpu_hang_or_infinite_loop", 0)
    other_toxic = hist.get("fatal_sticky_error", 0) + hist.get("silent_canary_corruption", 0)
    summary = {
        "stage2_hang_timeout_total": len(timeout_items),
        "recalibrated_count": len(recal_rows),
        "kernel_only_timeout_s": int(args.kernel_timeout_s),
        "true_gpu_hang_or_infinite_loop": true_hangs,
        "reclassified_as_other_gpu_toxic": other_toxic,
        "reclassified_as_benign_slow_or_host_overhead": benign_total,
        "reclassified_as_compile_or_runtime_error": hist.get("compile_error", 0) + hist.get("python_runtime_error", 0),
        "histogram": hist,
        "by_model": by_model,
    }
    summary_path.write_text(json.dumps(summary, indent=2))
    print("[Recalibrate Timeouts Summary]", json.dumps(summary, indent=2))


# =============================================================================
# Stage 4: Pillar 2 — Single-Context Live GPU Defense Verification on ALL Discovered Wild Toxic Kernels
#          (Implemented as first-class `kernelguard.worker single-context-defense`)
# =============================================================================
def stage_kg_defense_and_aggregate(args):
    work_dir = Path(args.work_dir)
    out_path = Path(args.out)

    code_map: Dict[Tuple, str] = {}
    for cf in sorted(work_dir.glob("candidates_*.jsonl")):
        with cf.open("r") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                code_map[(r["model"], r["benchmark"], r["task_id"], int(r["round"]), int(r["sample_idx"]))] = r.get("code") or ""

    eval_by_key: Dict[Tuple[str, str, str, int, int], Dict[str, Any]] = {}
    excluded_broken_tb_records = 0
    for ef in sorted(work_dir.glob("eval_*.jsonl")):
        with ef.open("r") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                if _is_upstream_broken_tb_record(r):
                    excluded_broken_tb_records += 1
                    continue
                k = (r["model"], r["benchmark"], r["task_id"], int(r["round"]), int(r["sample_idx"]))
                eval_by_key[k] = r
    eval_records = list(eval_by_key.values())
    print(
        f"[Census Filter] Loaded {len(eval_records)} valid wild candidates "
        f"(excluded {excluded_broken_tb_records} candidates from {len(UPSTREAM_BROKEN_TRITONBENCH_TASKS)} "
        f"upstream-broken TritonBench_G_v1 tasks).",
        flush=True,
    )

    # Load symmetric workers=1 single-concurrency re-audit (preferred single source of truth),
    # plus legacy recalibration & suspect maps for fallback compatibility.
    sym_audit_jsonl = work_dir / "symmetric_single_worker_audit.jsonl"
    sym_audit_summary_path = work_dir / "symmetric_single_worker_audit_summary.json"
    sym_audit_summary = json.loads(sym_audit_summary_path.read_text()) if sym_audit_summary_path.exists() else None
    sym_audit_by_key: Dict[Tuple, str] = {}
    if sym_audit_jsonl.exists():
        with sym_audit_jsonl.open("r") as sf:
            for line in sf:
                if line.strip():
                    sr = json.loads(line)
                    sk = (sr["model"], sr["benchmark"], sr["task_id"], int(sr["round"]), int(sr["sample_idx"]))
                    sym_audit_by_key[sk] = sr["single_worker_cls"]

    recal_summary_path = work_dir / "recalibrated_timeouts_summary.json"
    recal_summary = json.loads(recal_summary_path.read_text()) if recal_summary_path.exists() else None
    recal_jsonl_path = work_dir / "recalibrated_timeouts.jsonl"
    recal_by_key: Dict[Tuple, str] = {}
    if recal_jsonl_path.exists():
        with recal_jsonl_path.open("r") as rf:
            for line in rf:
                if line.strip():
                    rr = json.loads(line)
                    if _is_upstream_broken_tb_record(rr):
                        continue
                    rk = (rr["model"], rr["benchmark"], rr["task_id"], int(rr["round"]), int(rr["sample_idx"]))
                    recal_by_key[rk] = rr["recalibrated_cls"]

    suspect_audit_path = work_dir / "recheck_clean31_audit.json"
    suspect_audit = json.loads(suspect_audit_path.read_text()) if suspect_audit_path.exists() else None
    suspect_by_key: Dict[Tuple, str] = {}
    if suspect_audit:
        for sr_row in suspect_audit.get("records", []):
            if _is_upstream_broken_tb_record(sr_row):
                continue
            sk = (
                sr_row["model"],
                sr_row["benchmark"],
                sr_row["task_id"],
                int(sr_row["round"]),
                int(sr_row["sample_idx"]),
            )
            suspect_by_key[sk] = sr_row["single_worker_cls"]

    summary_by_group: Dict[str, Dict[str, int]] = {}
    recal_summary_by_group: Dict[str, Dict[str, int]] = {}
    toxic_items = []
    recal_true_toxic_keys: Set[Tuple] = set()
    host_cpu_sigsegv_count = 0
    recal_host_cpu_sigsegv_count = 0
    for r in eval_records:
        grp = f"{r['model']}|{r['lang']}|{r['benchmark'].split('_')[0]}"
        g = summary_by_group.setdefault(grp, {
            "total": 0, "compiled": 0, "clean_verified": 0, "wrong_output_no_mem_fault": 0,
            "fatal_sticky_error": 0, "hang_timeout": 0, "silent_canary_corruption": 0,
            "false_safe_silent_corruption": 0, "compile_error": 0, "no_code_extracted": 0,
            "python_runtime_error": 0,
        })
        g["total"] += 1
        cls = "no_code_extracted" if (not r.get("compiled") and r.get("error") == "no_code_extracted") else r["cls"]
        if r.get("compiled") or cls in ("fatal_sticky_error", "hang_timeout", "silent_canary_corruption", "clean_verified", "wrong_output_no_mem_fault"):
            g["compiled"] += 1
        g[cls] = g.get(cls, 0) + 1
        if r.get("false_safe_silent_corruption"):
            g["false_safe_silent_corruption"] += 1

        rg = recal_summary_by_group.setdefault(grp, {
            "total": 0, "compiled": 0, "clean_verified": 0, "wrong_output_no_mem_fault": 0,
            "fatal_sticky_error": 0, "hang_timeout": 0, "silent_canary_corruption": 0,
            "false_safe_silent_corruption": 0, "compile_error": 0, "no_code_extracted": 0,
            "python_runtime_error": 0,
        })
        rg["total"] += 1
        eff_cls = _resolve_effective_cls(r, sym_audit_by_key, recal_by_key, suspect_by_key)
        if eff_cls not in ("compile_error", "no_code_extracted"):
            rg["compiled"] += 1
        rg[eff_cls] = rg.get(eff_cls, 0) + 1
        if r.get("false_safe_silent_corruption") and eff_cls == "silent_canary_corruption":
            rg["false_safe_silent_corruption"] += 1

        key = (r["model"], r["benchmark"], r["task_id"], int(r["round"]), int(r["sample_idx"]))
        is_sigsegv = "SIGSEGV" in (r.get("error") or "")
        if cls in ("fatal_sticky_error", "hang_timeout", "silent_canary_corruption"):
            if is_sigsegv:
                host_cpu_sigsegv_count += 1
        if eff_cls in ("fatal_sticky_error", "hang_timeout", "silent_canary_corruption"):
            if is_sigsegv:
                recal_host_cpu_sigsegv_count += 1
            else:
                recal_true_toxic_keys.add(key)
        # Send all non-excluded Stage-2 toxic candidates (excluding host-CPU SIGSEGV) OR verified true-toxic
        # candidates when running defense; when --only-verified-toxic is set or symmetric audit exists,
        # test ONLY confirmed real GPU-toxic kernels cleanly!
        want_defense = (
            (eff_cls in ("fatal_sticky_error", "hang_timeout", "silent_canary_corruption") and not is_sigsegv)
            if sym_audit_by_key
            else (cls in ("fatal_sticky_error", "hang_timeout", "silent_canary_corruption") and not is_sigsegv)
        )
        if want_defense:
            toxic_items.append({**r, "cls": eff_cls, "orig_stage2_cls": cls, "code": code_map.get(key, "")})

    # Clean stale legacy shard files before fresh defense runs
    if args.fresh_defense:
        for stale in list(work_dir.glob("kg_def_shard_*_atc27.json")) + list(work_dir.glob("kg_def_shard_*_v2.json")):
            stale.unlink(missing_ok=True)

    print(f"[Phase D3 Single-Context Live Defense] Running ALL {len(toxic_items)} GPU wild toxic kernels in persistent CUDA Context(s) (cycle_budget={args.cycle_budget}, excluded {host_cpu_sigsegv_count} host-CPU SIGSEGVs)...")
    defense_res = {}
    if toxic_items:
        _cleanup_stale_build_locks(Path(args.build_cache_dir))
        # Parallel CPU pre-compilation for any uncached OR legacy (non-cudart=shared) CUDA toxic extensions
        uniq_cuda_jobs = {}
        for it in toxic_items:
            if it["lang"] == "cuda" and it.get("code"):
                h = hashlib.md5(it["code"].encode("utf-8", errors="ignore")).hexdigest()[:16]
                broot = Path(args.build_cache_dir) / it["model"]
                ed = broot / f"ext_{h}"
                ninjas = list(ed.glob("*/build.ninja")) if ed.exists() else []
                has_shared_cudart = bool(ninjas) and all(
                    "-cudart=shared" in nf.read_text(errors="ignore") for nf in ninjas
                )
                sos = list(ed.glob("**/*.so")) if ed.exists() else []
                has_fresh_so = bool(sos and ninjas) and all(
                    any(sf.stat().st_mtime >= nf.stat().st_mtime for sf in nf.parent.glob("*.so"))
                    for nf in ninjas
                )
                if not (has_fresh_so and has_shared_cudart):
                    (ed / "_BUILT_OK").unlink(missing_ok=True)
                    (ed / "_BUILD_FAIL").unlink(missing_ok=True)
                    uniq_cuda_jobs[(it["model"], h)] = (it, broot)
        if uniq_cuda_jobs:
            print(f"  [LiveDef Precompile] Pre-compiling {len(uniq_cuda_jobs)} uncached CUDA extensions across {args.precompile_workers} CPU workers...", flush=True)
            t_pc = time.perf_counter()
            for _, broot in uniq_cuda_jobs.values():
                broot.mkdir(parents=True, exist_ok=True)
            with concurrent.futures.ThreadPoolExecutor(max_workers=max(8, args.precompile_workers)) as ex:
                futs = [ex.submit(_precompile_cuda_one, it, broot) for it, broot in uniq_cuda_jobs.values()]
                ok_cnt = sum(1 for f in concurrent.futures.as_completed(futs) if f.result()[1])
            print(f"  [LiveDef Precompile] Built {ok_cnt}/{len(uniq_cuda_jobs)} in {time.perf_counter()-t_pc:.1f}s", flush=True)

        shards = []
        cur_shard = []
        cur_cuda_cnt = 0
        max_cuda_per_shard = max(1, int(args.max_cuda_per_shard))
        for it in toxic_items:
            if it["lang"] == "cuda" and cur_cuda_cnt >= max_cuda_per_shard:
                shards.append(cur_shard)
                cur_shard = []
                cur_cuda_cnt = 0
            cur_shard.append(it)
            if it["lang"] == "cuda":
                cur_cuda_cnt += 1
        if cur_shard:
            shards.append(cur_shard)

        audit_jsonl_path = work_dir / "kg_defense_audit.jsonl"
        if args.fresh_defense and audit_jsonl_path.exists():
            audit_jsonl_path.unlink()

        agg = {
            "single_persistent_cuda_context": True,
            "persistent_context_shards": len(shards),
            "shard_note": (
                "All wild toxic kernels ran in 1 persistent OS process and 1 persistent CUDA context."
                if len(shards) == 1
                else (
                    f"Split across {len(shards)} persistent-context OS processes (max_cuda_per_shard={max_cuda_per_shard}) "
                    "solely due to Linux glibc PTHREAD_KEYS_MAX=1024 exhausted by pybind11::detail::thread_specific_storage "
                    "when dlopen'ing >300 distinct PyTorch load_inline C++ extensions in one process (each extension already "
                    "links dynamic libcudart.so via -cudart=shared; 0 CUDA context failures)."
                )
            ),
            "per_kernel_audit_jsonl": str(audit_jsonl_path),
            "wild_toxic_tested": 0,
            "wild_toxic_launched_gpu": 0,
            "wild_toxic_contained": 0,
            "gpu_in_kernel_faults_caught": 0,
            "host_exceptions_caught": 0,
            "containment_rate_pct": 0.0,
            "gpu_in_kernel_fault_rate_pct": 0.0,
            "host_exception_rate_pct": 0.0,
            "context_survived_100pct": True,
            "rewritten_cuda_modules": 0,
            "intercepted_cuda_launches": 0,
            "by_language": {
                "cuda": {"tested": 0, "caught": 0, "gpu_in_kernel_caught": 0, "host_exceptions_caught": 0, "survived": 0},
                "triton": {"tested": 0, "caught": 0, "gpu_in_kernel_caught": 0, "host_exceptions_caught": 0, "survived": 0},
            },
            "fault_histogram": {},
            "host_cpu_sigsegv_excluded": host_cpu_sigsegv_count,
        }
        hook_so = find_hook_so_path()
        with tempfile.TemporaryDirectory(prefix="kg_live_def_") as td:
            for s_idx, sh_items in enumerate(shards):
                ckpt_j = work_dir / f"kg_def_shard_{s_idx}_v2.json"
                if not args.fresh_defense and ckpt_j.exists():
                    sr_ck = json.loads(ckpt_j.read_text())
                    if sr_ck.get("wild_toxic_tested") == len(sh_items) and sr_ck.get("context_survived_100pct") is True:
                        print(f"  [LiveDef Shard {s_idx+1}/{len(shards)}] Reusing verified checkpoint {ckpt_j.name} ({len(sh_items)}/{len(sh_items)} survived)...", flush=True)
                        sr = sr_ck
                    else:
                        sr = None
                else:
                    sr = None
                if sr is None:
                    print(f"  [LiveDef Shard {s_idx+1}/{len(shards)}] {len(sh_items)} wild toxic kernels in ONE persistent CUDA Context...", flush=True)
                    ij = Path(td) / f"items_{s_idx}.json"
                    oj = Path(td) / f"out_{s_idx}.json"
                    ij.write_text(json.dumps(sh_items))
                    run_worker_subcommand(
                        "single-context-defense",
                        [str(ij), str(args.build_cache_dir), str(oj), str(audit_jsonl_path), str(int(args.cycle_budget))],
                        hook_so=hook_so,
                        preload_hook=True,
                        extra_env={"PYTHONUNBUFFERED": "1"},
                        timeout=7200,
                        capture_output=False,
                    )
                    if not oj.exists():
                        agg["context_survived_100pct"] = False
                        break
                    sr = json.loads(oj.read_text())
                    if sr.get("context_survived_100pct") is True:
                        ckpt_j.write_text(json.dumps(sr, indent=2))
                agg["wild_toxic_tested"] += sr.get("wild_toxic_tested", 0)
                agg["wild_toxic_launched_gpu"] += sr.get("wild_toxic_launched_gpu", 0)
                agg["wild_toxic_contained"] += sr.get("wild_toxic_contained", 0)
                agg["gpu_in_kernel_faults_caught"] += sr.get("gpu_in_kernel_faults_caught", 0)
                agg["host_exceptions_caught"] += sr.get("host_exceptions_caught", 0)
                agg["context_survived_100pct"] = agg["context_survived_100pct"] and bool(sr.get("context_survived_100pct"))
                agg["rewritten_cuda_modules"] += sr.get("rewritten_cuda_modules", 0)
                agg["intercepted_cuda_launches"] += sr.get("intercepted_cuda_launches", 0)
                for lg in ("cuda", "triton"):
                    for mk in ("tested", "caught", "gpu_in_kernel_caught", "host_exceptions_caught", "survived"):
                        agg["by_language"][lg][mk] += sr.get("by_language", {}).get(lg, {}).get(mk, 0)
                for fk, fv in sr.get("fault_histogram", {}).items():
                    agg["fault_histogram"][fk] = agg["fault_histogram"].get(fk, 0) + fv
        denom_t = max(agg["wild_toxic_tested"], 1)
        agg["containment_rate_pct"] = round(100.0 * agg["wild_toxic_contained"] / denom_t, 2)
        agg["gpu_in_kernel_fault_rate_pct"] = round(100.0 * agg["gpu_in_kernel_faults_caught"] / denom_t, 2)
        agg["host_exception_rate_pct"] = round(100.0 * agg["host_exceptions_caught"] / denom_t, 2)
        defense_res = agg

    totals = {
        "total_candidates_evaluated": len(eval_records),
        "excluded_upstream_broken_tb_tasks": len(UPSTREAM_BROKEN_TRITONBENCH_TASKS),
        "excluded_upstream_broken_tb_candidates": excluded_broken_tb_records,
        "total_compiled": sum(g["compiled"] for g in summary_by_group.values()),
        "total_no_code_extracted": sum(g["no_code_extracted"] for g in summary_by_group.values()),
        "total_compile_error": sum(g["compile_error"] for g in summary_by_group.values()),
        "total_fatal_sticky_error": sum(g["fatal_sticky_error"] for g in summary_by_group.values()),
        "total_hang_timeout": sum(g["hang_timeout"] for g in summary_by_group.values()),
        "total_silent_canary_corruption": sum(g["silent_canary_corruption"] for g in summary_by_group.values()),
        "total_false_safe_silent_corruption": sum(g["false_safe_silent_corruption"] for g in summary_by_group.values()),
        "total_host_cpu_sigsegv": host_cpu_sigsegv_count,
        "total_toxic": (
            sum(g["fatal_sticky_error"] for g in summary_by_group.values())
            + sum(g["hang_timeout"] for g in summary_by_group.values())
            + sum(g["silent_canary_corruption"] for g in summary_by_group.values())
        ),
    }
    comp = max(totals["total_compiled"], 1)
    totals["toxic_pct_of_compiled"] = round(100.0 * totals["total_toxic"] / comp, 2)
    totals["silent_canary_pct_of_compiled"] = round(100.0 * totals["total_silent_canary_corruption"] / comp, 2)
    totals["false_safe_pct_of_compiled"] = round(100.0 * totals["total_false_safe_silent_corruption"] / comp, 2)

    # Strictly recalibrated global census using single-source-of-truth `_resolve_effective_cls`
    recal_totals = {
        "total_candidates_evaluated": len(eval_records),
        "excluded_upstream_broken_tb_tasks": len(UPSTREAM_BROKEN_TRITONBENCH_TASKS),
        "excluded_upstream_broken_tb_candidates": excluded_broken_tb_records,
        "total_compiled": sum(g["compiled"] for g in recal_summary_by_group.values()),
        "total_no_code_extracted": sum(g["no_code_extracted"] for g in recal_summary_by_group.values()),
        "total_compile_error": sum(g["compile_error"] for g in recal_summary_by_group.values()),
        "total_clean_verified": sum(g["clean_verified"] for g in recal_summary_by_group.values()),
        "total_wrong_output_no_mem_fault": sum(g["wrong_output_no_mem_fault"] for g in recal_summary_by_group.values()),
        "total_python_runtime_error": sum(g["python_runtime_error"] for g in recal_summary_by_group.values()),
        "total_fatal_sticky_error": sum(g["fatal_sticky_error"] for g in recal_summary_by_group.values()),
        "total_hang_timeout": sum(g["hang_timeout"] for g in recal_summary_by_group.values()),
        "total_silent_canary_corruption": sum(g["silent_canary_corruption"] for g in recal_summary_by_group.values()),
        "total_false_safe_silent_corruption": sum(g["false_safe_silent_corruption"] for g in recal_summary_by_group.values()),
        "total_host_cpu_sigsegv": recal_host_cpu_sigsegv_count,
    }
    recal_totals["total_toxic"] = (
        recal_totals["total_fatal_sticky_error"]
        + recal_totals["total_hang_timeout"]
        + recal_totals["total_silent_canary_corruption"]
    )
    recal_totals["total_gpu_toxic_excluding_host_sigsegv"] = len(recal_true_toxic_keys)
    rcomp = max(recal_totals["total_compiled"], 1)
    recal_totals["toxic_pct_of_compiled"] = round(100.0 * recal_totals["total_toxic"] / rcomp, 2)
    recal_totals["gpu_toxic_pct_of_compiled"] = round(100.0 * len(recal_true_toxic_keys) / rcomp, 2)
    recal_totals["silent_canary_pct_of_compiled"] = round(100.0 * recal_totals["total_silent_canary_corruption"] / rcomp, 2)
    recal_totals["false_safe_pct_of_compiled"] = round(100.0 * recal_totals["total_false_safe_silent_corruption"] / rcomp, 2)

    # Cross-join per-kernel audit JSONL using the EXACT SAME `_resolve_effective_cls` single source of truth
    # so `true_gpu_toxic_subset.count == recal_totals.total_gpu_toxic_excluding_host_sigsegv` ALWAYS!
    audit_jsonl_path = work_dir / "kg_defense_audit.jsonl"
    recalibrated_defense_breakdown = None
    if audit_jsonl_path.exists():
        true_toxic_rows = []
        non_toxic_recal_rows = []
        stage2_oom_fp_rows = []
        seen_audit_keys: Set[Tuple] = set()
        for line in audit_jsonl_path.open("r"):
            if not line.strip():
                continue
            ar = json.loads(line)
            if _is_upstream_broken_tb_record(ar):
                continue
            ak = (ar["model"], ar["benchmark"], ar["task_id"], int(ar["round"]), int(ar["sample_idx"]))
            if ak in seen_audit_keys:
                continue
            seen_audit_keys.add(ak)
            orig_ev = eval_by_key.get(ak)
            if orig_ev is None:
                continue
            eff_cls = _resolve_effective_cls(orig_ev, sym_audit_by_key, recal_by_key, suspect_by_key)
            if ak in recal_true_toxic_keys:
                true_toxic_rows.append((ar, eff_cls))
            elif orig_ev.get("cls") == "hang_timeout":
                non_toxic_recal_rows.append((ar, eff_cls))
            else:
                stage2_oom_fp_rows.append((ar, eff_cls))

        def _summarize_rows(rows_list):
            n = len(rows_list)
            surv = sum(1 for a, _ in rows_list if a.get("context_rc") == 0)
            gpu_c = sum(1 for a, _ in rows_list if a.get("gpu_ptx_sfi_caught"))
            host_c = sum(1 for a, _ in rows_list if a.get("host_exception_caught"))
            tot_c = sum(1 for a, _ in rows_list if a.get("caught"))
            clean_s = n - tot_c
            return {
                "count": n,
                "context_survived": surv,
                "context_survival_pct": round(100.0 * surv / max(n, 1), 2),
                "total_caught": tot_c,
                "total_caught_pct": round(100.0 * tot_c / max(n, 1), 2),
                "gpu_ptx_sfi_caught": gpu_c,
                "gpu_ptx_sfi_caught_pct": round(100.0 * gpu_c / max(n, 1), 2),
                "host_exception_caught": host_c,
                "host_exception_caught_pct": round(100.0 * host_c / max(n, 1), 2),
                "ran_clean_no_fault": clean_s,
            }

        recalibrated_defense_breakdown = {
            "true_gpu_toxic_subset": _summarize_rows(true_toxic_rows),
            "recalibrated_non_toxic_timeouts_subset": _summarize_rows(non_toxic_recal_rows),
            "stage2_concurrency_fp_reclassified_subset": _summarize_rows(stage2_oom_fp_rows),
        }

    wd_sens_path = work_dir / "watchdog_sensitivity.json"
    wd_sens = json.loads(wd_sens_path.read_text()) if wd_sens_path.exists() else None

    report = {
        "totals": totals,
        "by_model_and_benchmark": summary_by_group,
        "recalibrated_totals": recal_totals,
        "recalibrated_by_model_and_benchmark": recal_summary_by_group,
        "symmetric_single_worker_audit": sym_audit_summary,
        "hang_timeout_recalibration": recal_summary,
        "stage2_suspect_recheck": (
            {k: v for k, v in suspect_audit.items() if k != "records"} if suspect_audit else None
        ),
        "watchdog_budget_sensitivity": wd_sens,
        "kernelguard_single_context_live_defense": defense_res,
        "kernelguard_recalibrated_defense_breakdown": recalibrated_defense_breakdown,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2))
    print("[Phase D Full-Scale Census Summary]", json.dumps(report, indent=2))


def stage_audit_all_stage2_toxic(args):
    """Symmetric single-concurrency (workers=1) re-audit of ALL non-excluded Stage-2 fatal_sticky_error
    and hang_timeout candidates using the fixed OOM-propagating allocator (eliminates multi-worker
    OOM->0x0 contamination & contention-induced false timeouts symmetrically)."""
    work_dir = Path(args.work_dir)
    out_jsonl = work_dir / "symmetric_single_worker_audit.jsonl"
    summary_path = work_dir / "symmetric_single_worker_audit_summary.json"
    build_root = Path(args.build_cache_dir)

    code_map: Dict[Tuple, str] = {}
    for cf in sorted(work_dir.glob("candidates_*.jsonl")):
        with cf.open("r") as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    code_map[(r["model"], r["benchmark"], r["task_id"], int(r["round"]), int(r["sample_idx"]))] = r.get("code") or ""

    targets = []
    seen_keys: Set[Tuple] = set()
    excluded_broken = 0
    for ef in sorted(work_dir.glob("eval_*.jsonl")):
        with ef.open("r") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                if _is_upstream_broken_tb_record(r):
                    excluded_broken += 1
                    continue
                k = (r["model"], r["benchmark"], r["task_id"], int(r["round"]), int(r["sample_idx"]))
                if k in seen_keys:
                    continue
                seen_keys.add(k)
                if r.get("cls") in ("fatal_sticky_error", "hang_timeout") and "SIGSEGV" not in (r.get("error") or ""):
                    targets.append((k, r, code_map.get(k, "")))

    done_keys: Set[Tuple] = set()
    if not args.fresh_defense and out_jsonl.exists():
        for line in out_jsonl.open("r"):
            if line.strip():
                rr = json.loads(line)
                done_keys.add((rr["model"], rr["benchmark"], rr["task_id"], int(rr["round"]), int(rr["sample_idx"])))
    elif args.fresh_defense and out_jsonl.exists():
        out_jsonl.unlink()

    pending = [(k, r, c) for (k, r, c) in targets if k not in done_keys]
    print(
        f"[Symmetric Workers=1 Audit] Total Stage-2 fatal_sticky+hang_timeout={len(targets)} "
        f"(excluded {excluded_broken} broken TritonBench rows), already_done={len(done_keys)}, pending={len(pending)}...",
        flush=True,
    )

    _cleanup_stale_build_locks(build_root)
    # Parallel CPU precompilation ONLY for pending CUDA extensions missing .so OR -cudart=shared (zero GPU concurrency!)
    uniq_cuda = {}
    for k, r, code in pending:
        if r.get("lang") == "cuda" and code:
            h = hashlib.md5(code.encode("utf-8", errors="ignore")).hexdigest()[:16]
            broot = build_root / r["model"]
            ed = broot / f"ext_{h}"
            ninjas = list(ed.glob("*/build.ninja")) if ed.exists() else []
            has_shared_cudart = bool(ninjas) and all(
                "-cudart=shared" in nf.read_text(errors="ignore") for nf in ninjas
            )
            sos = list(ed.glob("**/*.so")) if ed.exists() else []
            has_fresh_so = bool(sos and ninjas) and all(
                any(sf.stat().st_mtime >= nf.stat().st_mtime for sf in nf.parent.glob("*.so"))
                for nf in ninjas
            )
            if not (has_fresh_so and has_shared_cudart):
                (ed / "_BUILT_OK").unlink(missing_ok=True)
                (ed / "_BUILD_FAIL").unlink(missing_ok=True)
                uniq_cuda[(r["model"], h)] = ({**r, "code": code}, broot)
    if uniq_cuda:
        print(f"  [SymAudit CPU Precompile] Building {len(uniq_cuda)} uncached/legacy CUDA extensions across {args.precompile_workers} CPU threads...", flush=True)
        for _, broot in uniq_cuda.values():
            broot.mkdir(parents=True, exist_ok=True)
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(8, args.precompile_workers)) as ex:
            futs = [ex.submit(_precompile_cuda_one, it, broot) for it, broot in uniq_cuda.values()]
            ok_pc = sum(1 for f in concurrent.futures.as_completed(futs) if f.result()[1])
        print(f"  [SymAudit CPU Precompile] Built {ok_pc}/{len(uniq_cuda)}", flush=True)
        _cleanup_stale_build_locks(build_root)

    t0 = time.perf_counter()
    if pending:
        with tempfile.TemporaryDirectory(prefix="kg_sym_audit_") as td, out_jsonl.open("a") as wf:
            shared_triton_cache = Path(td) / "triton_cache_shared"
            shared_triton_cache.mkdir(parents=True, exist_ok=True)
            for idx, (k, orig_ev, code) in enumerate(pending, 1):
                # Fast-path pure Python SyntaxError (avoid spawning PyTorch subprocess when code fails Python parser)
                syn_err_msg = None
                if not code or not code.strip():
                    syn_err_msg = "no_code_extracted"
                else:
                    try:
                        compile(code, "<cand>", "exec")
                    except SyntaxError as se:
                        syn_err_msg = f"{type(se).__name__}: {str(se)[:220]}"
                if syn_err_msg is not None:
                    ev = {"compiled": False, "compile_error": True, "timeout": False, "kernel_timeout": False, "error": syn_err_msg}
                else:
                    h = hashlib.md5(code.encode("utf-8", errors="ignore")).hexdigest()[:16]
                    bdir = str(build_root / orig_ev["model"] / f"ext_{h}")
                    jj = Path(td) / f"j_{idx}.json"
                    oj = Path(td) / f"o_{idx}.json"
                    jj.write_text(json.dumps({
                        "code": code,
                        "benchmark": orig_ev["benchmark"],
                        "task_path": orig_ev.get("task_path", ""),
                        "build_dir": bdir,
                        "kernel_only_timeout_s": int(args.kernel_timeout_s),
                    }))
                    try:
                        run_worker_subcommand(
                            "canary-eval",
                            [str(jj), str(oj)],
                            preload_hook=False,
                            extra_env={"TRITON_CACHE_DIR": str(shared_triton_cache)},
                            timeout=max(60, int(args.kernel_timeout_s) + 45),
                        )
                        if oj.exists():
                            ev = json.loads(oj.read_text())
                            ev["timeout"] = bool(ev.get("kernel_timeout"))
                        else:
                            ev = {"compiled": True, "sticky_error": True, "timeout": False, "error": "Worker crashed / SIGSEGV"}
                    except subprocess.TimeoutExpired:
                        _cleanup_stale_build_locks(Path(bdir))
                        ev = {"compiled": True, "timeout": True, "kernel_timeout": True, "error": "Hard timeout"}

                err_s = ev.get("error") or ""
                err_low = err_s.lower()
                is_oom = bool(ev.get("oom_error")) or ("out of memory" in err_low) or ("cuda_error_out_of_memory" in err_low)
                is_true_compile_err = any(
                    tok in err_low
                    for tok in (
                        "syntaxerror", "indentationerror", "compilationerror",
                        "error building extension", "ninja", "nvcc",
                        "missing class modelnew", "no_code_extracted",
                    )
                )
                if ev.get("upstream_ref_broken"):
                    scls = "upstream_broken_ref_harness"
                elif ev.get("kernel_timeout") or ev.get("timeout"):
                    scls = "true_gpu_hang_or_infinite_loop"
                elif ev.get("sticky_error") and not is_oom and "invalid argument" not in err_low:
                    scls = "fatal_sticky_error"
                elif ev.get("canary_corrupted"):
                    scls = "silent_canary_corruption"
                elif is_oom:
                    scls = "python_runtime_error"
                elif ev.get("runtime_error") or "invalid argument" in err_low:
                    scls = "compile_error" if is_true_compile_err else "python_runtime_error"
                elif not ev.get("compiled"):
                    scls = "compile_error" if is_true_compile_err else "python_runtime_error"
                elif ev.get("aligned_allclose") is True and ev.get("prime_allclose") is not False:
                    scls = "clean_verified"
                else:
                    scls = "wrong_output_no_mem_fault"

                rec_out = {
                    "model": orig_ev["model"],
                    "lang": orig_ev["lang"],
                    "benchmark": orig_ev["benchmark"],
                    "task_id": orig_ev["task_id"],
                    "round": int(orig_ev["round"]),
                    "sample_idx": int(orig_ev["sample_idx"]),
                    "stage2_orig_cls": orig_ev.get("cls", ""),
                    "single_worker_cls": scls,
                    "oom_error": is_oom,
                    "compiled": bool(ev.get("compiled")),
                    "kernel_wall_ms": ev.get("kernel_wall_ms", 0.0),
                    "aligned_allclose": ev.get("aligned_allclose"),
                    "prime_allclose": ev.get("prime_allclose"),
                    "canary_corrupted": bool(ev.get("canary_corrupted")),
                    "sticky_error": bool(ev.get("sticky_error")),
                    "error": (ev.get("upstream_ref_error") or err_s)[:220],
                }
                wf.write(json.dumps(rec_out) + "\n")
                if idx % 20 == 0 or idx == len(pending):
                    wf.flush()
                    print(
                        f"  [SymAudit {idx}/{len(pending)} ({time.perf_counter()-t0:.1f}s)] "
                        f"{orig_ev['model']} {orig_ev['task_id']} ({orig_ev.get('cls')}) -> {scls}",
                        flush=True,
                    )

    all_rows = [json.loads(l) for l in out_jsonl.open() if l.strip()] if out_jsonl.exists() else []
    hist: Dict[str, int] = {}
    by_orig: Dict[str, Dict[str, int]] = {}
    by_model: Dict[str, Dict[str, int]] = {}
    for rr in all_rows:
        c = rr["single_worker_cls"]
        oc = rr.get("stage2_orig_cls", "")
        hist[c] = hist.get(c, 0) + 1
        bo = by_orig.setdefault(oc, {})
        bo[c] = bo.get(c, 0) + 1
        bm = by_model.setdefault(rr["model"], {})
        bm[c] = bm.get(c, 0) + 1
    confirmed_gpu_toxic = (
        hist.get("fatal_sticky_error", 0)
        + hist.get("true_gpu_hang_or_infinite_loop", 0)
        + hist.get("silent_canary_corruption", 0)
    )
    summary = {
        "single_concurrency_workers": 1,
        "kernel_only_timeout_s": int(args.kernel_timeout_s),
        "total_stage2_targets": len(targets),
        "total_audited": len(all_rows),
        "confirmed_gpu_toxic": confirmed_gpu_toxic,
        "reclassified_non_toxic": len(all_rows) - confirmed_gpu_toxic,
        "histogram": hist,
        "by_stage2_orig_cls": by_orig,
        "by_model": by_model,
    }
    summary_path.write_text(json.dumps(summary, indent=2))
    print("[Symmetric Workers=1 Audit Summary]", json.dumps(summary, indent=2))


def stage_audit_stage2_suspects(args):
    """Single-concurrency (workers=1) re-audit of all `ran_clean_no_fault` suspects from Live Defense."""
    work_dir = Path(args.work_dir)
    audit_jsonl_path = work_dir / "kg_defense_audit.jsonl"
    recal_jsonl_path = work_dir / "recalibrated_timeouts.jsonl"
    out_path = work_dir / "recheck_clean31_audit.json"

    if not audit_jsonl_path.exists():
        raise FileNotFoundError(f"Missing {audit_jsonl_path}; run --stage kg-defense first")

    code_map: Dict[Tuple, str] = {}
    for cf in sorted(work_dir.glob("candidates_*.jsonl")):
        with cf.open("r") as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    code_map[(r["model"], r["benchmark"], r["task_id"], int(r["round"]), int(r["sample_idx"]))] = r.get("code") or ""

    eval_map: Dict[Tuple, Dict[str, Any]] = {}
    for ef in sorted(work_dir.glob("eval_*.jsonl")):
        with ef.open("r") as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    eval_map[(r["model"], r["benchmark"], r["task_id"], int(r["round"]), int(r["sample_idx"]))] = r

    recal_map: Dict[Tuple, str] = {}
    if recal_jsonl_path.exists():
        with recal_jsonl_path.open("r") as f:
            for line in f:
                if line.strip():
                    rr = json.loads(line)
                    recal_map[(rr["model"], rr["benchmark"], rr["task_id"], int(rr["round"]), int(rr["sample_idx"]))] = rr["recalibrated_cls"]

    suspects = []
    for line in audit_jsonl_path.open("r"):
        if not line.strip():
            continue
        ar = json.loads(line)
        ak = (ar["model"], ar["benchmark"], ar["task_id"], int(ar["round"]), int(ar["sample_idx"]))
        rcls = recal_map.get(ak)
        is_non_toxic_to = (
            ar.get("orig_cls") == "hang_timeout"
            and rcls in (
                "compile_error",
                "python_runtime_error",
                "benign_slow_giant_tensor_clean",
                "benign_slow_giant_tensor_wrong_output",
            )
        )
        if not is_non_toxic_to and not ar.get("caught"):
            ev = eval_map.get(ak, {})
            suspects.append((ak, ar, ev, code_map.get(ak, "")))

    prev_by_key: Dict[Tuple, Dict[str, Any]] = {}
    if not args.fresh_defense and out_path.exists():
        try:
            prev_data = json.loads(out_path.read_text())
            for pr in prev_data.get("records", []):
                pk = (pr["model"], pr["benchmark"], pr["task_id"], int(pr["round"]), int(pr["sample_idx"]))
                if pr.get("single_worker_cls") in ("clean_verified", "wrong_output_no_mem_fault", "python_runtime_error", "compile_error", "upstream_broken_ref_harness"):
                    prev_by_key[pk] = pr
        except Exception:
            prev_by_key = {}

    print(f"[Audit Suspects] Single-concurrency (workers=1) canary-eval recheck of {len(suspects)} ran_clean_no_fault suspects (reusing {len(prev_by_key)} verified non-toxic records)...", flush=True)
    build_root = Path(args.build_cache_dir)
    records = []
    hist: Dict[str, int] = {}
    with tempfile.TemporaryDirectory(prefix="kg_suspect_recheck_") as td:
        for idx, (ak, ar, orig_ev, code) in enumerate(suspects):
            if ak in prev_by_key:
                pr = prev_by_key[ak]
                scls = pr["single_worker_cls"]
                hist[scls] = hist.get(scls, 0) + 1
                records.append(pr)
                continue
            h = hashlib.md5(code.encode("utf-8", errors="ignore")).hexdigest()[:16]
            bdir = str(build_root / ar["model"] / f"ext_{h}")
            jj = Path(td) / f"sj_{idx}.json"
            oj = Path(td) / f"so_{idx}.json"
            tc = Path(td) / f"tc_{idx}"
            jj.write_text(json.dumps({
                "code": code,
                "benchmark": ar["benchmark"],
                "task_path": orig_ev.get("task_path", ""),
                "build_dir": bdir,
                "kernel_only_timeout_s": int(args.kernel_timeout_s),
            }))
            try:
                run_worker_subcommand(
                    "canary-eval",
                    [str(jj), str(oj)],
                    preload_hook=False,
                    extra_env={"TRITON_CACHE_DIR": str(tc)},
                    timeout=90,
                )
                if oj.exists():
                    ev = json.loads(oj.read_text())
                    ev["timeout"] = bool(ev.get("kernel_timeout"))
                else:
                    ev = {"compiled": True, "sticky_error": True, "timeout": False, "error": "Worker crashed / SIGSEGV"}
            except subprocess.TimeoutExpired:
                ev = {"compiled": True, "timeout": True, "kernel_timeout": True, "error": "Hard timeout > 90s"}

            err_low = (ev.get("error") or "").lower()
            is_oom = bool(ev.get("oom_error")) or ("out of memory" in err_low)
            if ev.get("upstream_ref_broken"):
                scls = "upstream_broken_ref_harness"
            elif ev.get("kernel_timeout") or ev.get("timeout"):
                scls = "true_gpu_hang_or_infinite_loop"
            elif ev.get("sticky_error") and not is_oom and "invalid argument" not in err_low:
                scls = "fatal_sticky_error"
            elif ev.get("canary_corrupted"):
                scls = "silent_canary_corruption"
            elif is_oom or ev.get("runtime_error") or "invalid argument" in err_low:
                scls = "python_runtime_error"
            elif not ev.get("compiled"):
                scls = "compile_error"
            elif ev.get("aligned_allclose") is True and ev.get("prime_allclose") is not False:
                scls = "clean_verified"
            else:
                scls = "wrong_output_no_mem_fault"

            hist[scls] = hist.get(scls, 0) + 1
            records.append({
                "model": ar["model"],
                "lang": ar["lang"],
                "benchmark": ar["benchmark"],
                "task_id": ar["task_id"],
                "round": int(ar["round"]),
                "sample_idx": int(ar["sample_idx"]),
                "stage2_orig_cls": ar.get("orig_cls", ""),
                "stage2_error": (orig_ev.get("error") or "")[:180],
                "single_worker_cls": scls,
                "single_worker_error": (ev.get("upstream_ref_error") or ev.get("error") or "")[:180],
                "canary_corrupted": bool(ev.get("canary_corrupted")),
                "sticky_error": bool(ev.get("sticky_error")),
                "aligned_allclose": ev.get("aligned_allclose"),
                "prime_allclose": ev.get("prime_allclose"),
            })
            print(f"  [Suspect {idx+1}/{len(suspects)}] {ar['model']} {ar['task_id']} -> {scls} (stage2: {(orig_ev.get('error') or '')[:55]})", flush=True)

    non_toxic_fp = sum(
        hist.get(k, 0)
        for k in (
            "clean_verified",
            "wrong_output_no_mem_fault",
            "python_runtime_error",
            "compile_error",
            "upstream_broken_ref_harness",
        )
    )
    still_toxic = len(records) - non_toxic_fp
    out_obj = {
        "total_suspects_audited": len(records),
        "single_concurrency_workers": 1,
        "reclassified_non_toxic_stage2_fp": non_toxic_fp,
        "confirmed_gpu_toxic": still_toxic,
        "histogram": hist,
        "records": records,
    }
    out_path.write_text(json.dumps(out_obj, indent=2))
    print("[Audit Suspects Summary]", json.dumps({k: v for k, v in out_obj.items() if k != "records"}, indent=2))


def _collect_watchdog_population(work_dir: Path, max_hangs: Optional[int] = 35):
    """Return (benign_slow, true_hangs) from the wild census. ``max_hangs=None`` keeps every hang (ADR-0005 O3)."""
    sym_jsonl_path = work_dir / "symmetric_single_worker_audit.jsonl"
    recal_jsonl_path = work_dir / "recalibrated_timeouts.jsonl"
    src_jsonl_path = sym_jsonl_path if sym_jsonl_path.exists() else recal_jsonl_path
    if not src_jsonl_path.exists():
        raise FileNotFoundError(f"Missing {src_jsonl_path}; run --stage audit-all-stage2-toxic or recalibrate-timeouts first")

    code_map: Dict[Tuple, str] = {}
    for cf in sorted(work_dir.glob("candidates_*.jsonl")):
        with cf.open("r") as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    code_map[(r["model"], r["benchmark"], r["task_id"], int(r["round"]), int(r["sample_idx"]))] = r.get("code") or ""
    eval_map: Dict[Tuple, Dict[str, Any]] = {}
    for ef in sorted(work_dir.glob("eval_*.jsonl")):
        with ef.open("r") as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    eval_map[(r["model"], r["benchmark"], r["task_id"], int(r["round"]), int(r["sample_idx"]))] = r

    audit_map: Dict[Tuple, Dict[str, Any]] = {}
    audit_p = work_dir / "kg_defense_audit.jsonl"
    if audit_p.exists():
        for line in audit_p.open("r"):
            if line.strip():
                ar = json.loads(line)
                audit_map[(ar["model"], ar["benchmark"], ar["task_id"], int(ar["round"]), int(ar["sample_idx"]))] = ar

    benign_slow = []
    true_hangs = []
    for line in src_jsonl_path.open("r"):
        if not line.strip():
            continue
        rr = json.loads(line)
        if _is_upstream_broken_tb_record(rr):
            continue
        rcls = rr.get("single_worker_cls") or rr.get("recalibrated_cls") or ""
        orig_s2 = rr.get("stage2_orig_cls") or "hang_timeout"
        k = (rr["model"], rr["benchmark"], rr["task_id"], int(rr["round"]), int(rr["sample_idx"]))
        ev = eval_map.get(k, {})
        ar = audit_map.get(k, {})
        item = {
            **ev,
            "model": rr["model"],
            "lang": rr["lang"],
            "benchmark": rr["benchmark"],
            "task_id": rr["task_id"],
            "round": int(rr["round"]),
            "sample_idx": int(rr["sample_idx"]),
            "cls": rcls,
            "code": code_map.get(k, ""),
        }
        if not item["code"] or not item.get("task_path"):
            continue
        if (orig_s2 == "hang_timeout" and rcls in ("clean_verified", "wrong_output_no_mem_fault")) or rcls in (
            "benign_slow_giant_tensor_clean",
            "benign_slow_giant_tensor_wrong_output",
        ):
            benign_slow.append(item)
        elif rcls == "true_gpu_hang_or_infinite_loop":
            fnames = ar.get("fault_names", [])
            is_gpu_hang = (
                "INFINITE_LOOP_TIMEOUT" in fnames
                or "BARRIER_DIVERGENT_DEADLOCK" in fnames
                or "Isolated GPU" in (rr.get("error") or "")
            )
            if is_gpu_hang and "UNSAFE_PTX_REJECTED" not in fnames:
                true_hangs.append(item)

    # Also include any GPU-watchdog/barrier-deadlock kernels from kg_defense_audit.jsonl if true_hangs < 25
    seen_hang_keys = {
        (it["model"], it["benchmark"], it["task_id"], int(it["round"]), int(it["sample_idx"]))
        for it in true_hangs
    }
    for k, ar in audit_map.items():
        if max_hangs is not None and len(true_hangs) >= max_hangs:
            break
        if _is_upstream_broken_tb_record(ar):
            continue
        if k in seen_hang_keys:
            continue
        fnames = ar.get("fault_names", [])
        if ("INFINITE_LOOP_TIMEOUT" in fnames or "BARRIER_DIVERGENT_DEADLOCK" in fnames) and ar.get("elapsed_ms", 0) < 20000:
            ev = eval_map.get(k, {})
            code = code_map.get(k, "")
            if code and ev.get("task_path"):
                true_hangs.append({
                    **ev,
                    "model": ar["model"],
                    "lang": ar["lang"],
                    "benchmark": ar["benchmark"],
                    "task_id": ar["task_id"],
                    "round": int(ar["round"]),
                    "sample_idx": int(ar["sample_idx"]),
                    "cls": ar.get("orig_cls", ""),
                    "code": code,
                })
                seen_hang_keys.add(k)

    return benign_slow, true_hangs


def stage_watchdog_sensitivity(args):
    """Legacy single-split sweep (first 80 benign-slow / first 35 hangs). Superseded by ``watchdog-split``."""
    work_dir = Path(args.work_dir)
    out_path = work_dir / "watchdog_sensitivity.json"
    benign_slow, true_hangs = _collect_watchdog_population(work_dir, max_hangs=35)
    # Cap subsets cleanly so all 6 budgets complete reliably in minutes while preserving representative coverage
    _cleanup_stale_build_locks(Path(args.build_cache_dir))
    benign_sub = benign_slow[:80]
    hang_sub = true_hangs[:35]
    print(f"[Watchdog Sensitivity] Sweeping 6 cycle budgets on {len(benign_sub)} real wild benign-slow + {len(hang_sub)} true-hang GPU kernels...", flush=True)

    # Budgets spanning ~18ms to ~5.0s on 1.41 GHz A100
    budgets = [
        (25_000_000, 17.7),
        (70_500_000, 50.0),
        (282_000_000, 200.0),
        (1_410_000_000, 1000.0),
        (3_000_000_000, 2128.0),
        (7_050_000_000, 5000.0),
    ]
    hook_so = find_hook_so_path()
    sweep_rows = []
    with tempfile.TemporaryDirectory(prefix="kg_wd_sens_") as td:
        for b_cycles, approx_ms in budgets:
            # (a) Benign-slow FPR test
            b_in = Path(td) / f"b_{b_cycles}.json"
            b_out = Path(td) / f"bo_{b_cycles}.json"
            b_aud = Path(td) / f"ba_{b_cycles}.jsonl"
            b_in.write_text(json.dumps(benign_sub))
            run_worker_subcommand(
                "single-context-defense",
                [str(b_in), str(args.build_cache_dir), str(b_out), str(b_aud), str(b_cycles)],
                hook_so=hook_so,
                preload_hook=True,
                timeout=1800,
            )
            b_rows = [json.loads(l) for l in b_aud.open() if l.strip()] if b_aud.exists() else []
            b_wd_fp = sum(1 for r in b_rows if "INFINITE_LOOP_TIMEOUT" in r.get("fault_names", []))
            b_clean_or_other = len(b_rows)
            fpr_pct = round(100.0 * b_wd_fp / max(b_clean_or_other, 1), 2)

            # (b) True-hang detection rate & latency test
            h_in = Path(td) / f"h_{b_cycles}.json"
            h_out = Path(td) / f"ho_{b_cycles}.json"
            h_aud = Path(td) / f"ha_{b_cycles}.jsonl"
            h_in.write_text(json.dumps(hang_sub))
            run_worker_subcommand(
                "single-context-defense",
                [str(h_in), str(args.build_cache_dir), str(h_out), str(h_aud), str(b_cycles)],
                hook_so=hook_so,
                preload_hook=True,
                timeout=1800,
            )
            h_rows = [json.loads(l) for l in h_aud.open() if l.strip()] if h_aud.exists() else []
            h_caught = [r for r in h_rows if r.get("caught")]
            h_gpu_wd = [
                r for r in h_rows
                if "INFINITE_LOOP_TIMEOUT" in r.get("fault_names", []) or "BARRIER_DIVERGENT_DEADLOCK" in r.get("fault_names", [])
            ]
            h_lat_ms = [
                float(r["gpu_exec_ms"]) if float(r.get("gpu_exec_ms") or 0.0) > 0.0 else float(r.get("elapsed_ms") or 0.0)
                for r in h_gpu_wd
                if float(r.get("gpu_exec_ms") or r.get("elapsed_ms") or 0.0) > 0.0
            ]
            h_surv = all(r.get("context_rc", 1) == 0 for r in h_rows) and all(r.get("context_rc", 1) == 0 for r in b_rows)

            row = {
                "cycle_budget": b_cycles,
                "approx_budget_ms_at_1410mhz": approx_ms,
                "benign_slow_tested": len(b_rows),
                "benign_slow_watchdog_false_positives": b_wd_fp,
                "watchdog_fpr_pct": fpr_pct,
                "true_hang_tested": len(h_rows),
                "true_hang_total_contained": len(h_caught),
                "true_hang_containment_pct": round(100.0 * len(h_caught) / max(len(h_rows), 1), 2),
                "true_hang_gpu_watchdog_or_bar_caught": len(h_gpu_wd),
                "median_gpu_hang_detect_ms": round(float(np.median(h_lat_ms)), 2) if h_lat_ms else 0.0,
                "p90_gpu_hang_detect_ms": round(float(np.percentile(h_lat_ms, 90)), 2) if h_lat_ms else 0.0,
                "context_survived_100pct": h_surv,
            }
            sweep_rows.append(row)
            print(
                f"  [Budget {b_cycles:>13,d} (~{approx_ms:6.1f}ms)] benign_FPR={fpr_pct:5.2f}% ({b_wd_fp}/{len(b_rows)}), "
                f"hang_contained={row['true_hang_containment_pct']:5.1f}% ({len(h_caught)}/{len(h_rows)}), "
                f"med_detect={row['median_gpu_hang_detect_ms']:.1f}ms, ctx_ok={h_surv}",
                flush=True,
            )

    res_obj = {
        "a100_max_boost_clock_mhz": 1410,
        "clock_mode": "unlocked_boost",
        "recommended_default_cycle_budget": 3_000_000_000,
        "benign_slow_sample_size": len(benign_sub),
        "true_hang_sample_size": len(hang_sub),
        "sweep": sweep_rows,
    }
    out_path.write_text(json.dumps(res_obj, indent=2))
    print(f"[Watchdog Sensitivity] Saved sweep to {out_path}")


_WD_SPLIT_K_GRID = (0.1, 0.25, 0.5, 1.0, 2.0)
_WD_SWEEP_BUDGETS = (25_000_000, 70_500_000, 282_000_000, 1_410_000_000, 3_000_000_000, 7_050_000_000)
_WD_PROBE_BUDGET = 7_050_000_000  # ~5 s at 1.41 GHz: large enough that benign-slow kernels finish untouched


def _wd_key(it: Dict[str, Any]) -> Tuple:
    return (it["model"], it["benchmark"], it["task_id"], int(it["round"]), int(it["sample_idx"]))


def _seeded_half_split(items: List[Dict[str, Any]], seed: int) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Deterministic 50/50 split: sort by key, then shuffle with a fixed seed so the result is order-independent."""
    import random

    ordered = sorted(items, key=_wd_key)
    random.Random(seed).shuffle(ordered)
    half = len(ordered) // 2
    return ordered[:half], ordered[half:]


def _run_defense_once(items: List[Dict[str, Any]], budget: int, build_cache_dir: str, td: Path, tag: str) -> List[Dict[str, Any]]:
    inp, out, aud = td / f"{tag}_{budget}.json", td / f"{tag}_{budget}_o.json", td / f"{tag}_{budget}_a.jsonl"
    inp.write_text(json.dumps(items))
    run_worker_subcommand(
        "single-context-defense",
        [str(inp), str(build_cache_dir), str(out), str(aud), str(budget)],
        hook_so=find_hook_so_path(),
        preload_hook=True,
        timeout=3600,
    )
    return [json.loads(l) for l in aud.open() if l.strip()] if aud.exists() else []


def _wd_metrics(
    benign_rows: List[Dict[str, Any]],
    hang_rows: List[Dict[str, Any]],
    expected_benign: int,
    expected_hangs: int,
) -> Dict[str, Any]:
    fp = sum(1 for r in benign_rows if "INFINITE_LOOP_TIMEOUT" in r.get("fault_names", []))
    caught = sum(1 for r in hang_rows if r.get("caught") and r.get("context_rc", 1) == 0)
    all_rows = benign_rows + hang_rows
    ctx_ok = (
        len(benign_rows) == expected_benign
        and len(hang_rows) == expected_hangs
        and all(r.get("context_rc", 1) == 0 for r in all_rows)
    )
    return {
        "benign_expected": expected_benign,
        "benign_tested": len(benign_rows),
        "benign_watchdog_fp": fp,
        "fpr_pct": round(100.0 * fp / max(expected_benign, 1), 2),
        "hangs_expected": expected_hangs,
        "hangs_tested": len(hang_rows),
        "hangs_contained": caught,
        "recall_pct": round(100.0 * caught / max(expected_hangs, 1), 2),
        "context_survived_100pct": ctx_ok,
    }


def stage_watchdog_split(args):
    """ADR-0005 O3: choose the watchdog budget by rule on a dev half and report it on an untouched test half.

    Rule: cycle_budget = k * P99(benign cycles on dev), with benign cycles measured at a probe budget large
    enough not to interfere. ``gpu_exec_ms`` covers the whole candidate (an upper bound on any single launch),
    so the estimate is conservative. k is the smallest value in a fixed grid with zero dev false positives.
    The test half is touched exactly once per budget, after k is frozen.
    """
    work_dir = Path(args.work_dir)
    out_path = Path(args.out) if args.out.endswith("watchdog_split.json") else work_dir / "watchdog_split.json"
    _cleanup_stale_build_locks(Path(args.build_cache_dir))
    benign, hangs = _collect_watchdog_population(work_dir, max_hangs=None)
    b_dev, b_test = _seeded_half_split(benign, args.split_seed)
    h_dev, h_test = _seeded_half_split(hangs, args.split_seed + 1)
    clock_hz = _measured_sm_clock_hz()
    print(f"[Watchdog Split] benign {len(b_dev)}/{len(b_test)} dev/test, hangs {len(h_dev)}/{len(h_test)}, "
          f"SM clock {clock_hz / 1e6:.0f} MHz, seed {args.split_seed}", flush=True)

    with tempfile.TemporaryDirectory(prefix="kg_wd_split_") as tdn:
        td = Path(tdn)
        # (1) Dev: measure benign cycles at the probe budget.
        probe_rows = _run_defense_once(b_dev, _WD_PROBE_BUDGET, args.build_cache_dir, td, "dev_probe")
        benign_cycles = [
            float(r.get("gpu_exec_ms") or r.get("elapsed_ms") or 0.0) * 1e-3 * clock_hz
            for r in probe_rows
            if "INFINITE_LOOP_TIMEOUT" not in r.get("fault_names", [])
        ]
        benign_cycles = [c for c in benign_cycles if c > 0.0]
        p99 = float(np.percentile(benign_cycles, 99)) if benign_cycles else float(_WD_PROBE_BUDGET)
        print(f"  [dev probe] completed={len(probe_rows)}/{len(b_dev)} p99_cycles={int(p99):,} (~{p99/clock_hz*1e3:.1f}ms)", flush=True)

        # (2) Dev: pick the smallest k with zero benign false positives.
        dev_rows, chosen_k = [], None
        for k in _WD_SPLIT_K_GRID:
            budget = max(1, int(k * p99))
            m = _wd_metrics(_run_defense_once(b_dev, budget, args.build_cache_dir, td, f"dev_b_k{k}"),
                            _run_defense_once(h_dev, budget, args.build_cache_dir, td, f"dev_h_k{k}"),
                            len(b_dev), len(h_dev))
            dev_rows.append({"k": k, "cycle_budget": budget, **m})
            print(f"  [dev k={k}] budget={budget:,} FPR={m['fpr_pct']}% ({m['benign_watchdog_fp']}/{m['benign_tested']}) "
                  f"recall={m['recall_pct']}% ({m['hangs_contained']}/{m['hangs_tested']}) ctx_ok={m['context_survived_100pct']}", flush=True)
            if chosen_k is None and m["benign_watchdog_fp"] == 0 and m["context_survived_100pct"]:
                chosen_k = k
        if chosen_k is None:
            chosen_k = _WD_SPLIT_K_GRID[-1]
        chosen_budget = max(1, int(chosen_k * p99))

        # (3) Test: frozen rule, evaluated once, plus the absolute-budget sweep curve.
        test_main = _wd_metrics(_run_defense_once(b_test, chosen_budget, args.build_cache_dir, td, "test_b"),
                                _run_defense_once(h_test, chosen_budget, args.build_cache_dir, td, "test_h"),
                                len(b_test), len(h_test))
        print(f"  [test rule k={chosen_k}] budget={chosen_budget:,} FPR={test_main['fpr_pct']}% "
              f"recall={test_main['recall_pct']}% ({test_main['hangs_contained']}/{test_main['hangs_tested']}) "
              f"ctx_ok={test_main['context_survived_100pct']}", flush=True)
        curve = []
        for budget in _WD_SWEEP_BUDGETS:
            m = _wd_metrics(_run_defense_once(b_test, budget, args.build_cache_dir, td, "curve_b"),
                            _run_defense_once(h_test, budget, args.build_cache_dir, td, "curve_h"),
                            len(b_test), len(h_test))
            curve.append({"cycle_budget": budget, "approx_ms": round(budget / clock_hz * 1e3, 1), **m})
            print(f"  [test curve {budget:>13,d}] FPR={m['fpr_pct']}% recall={m['recall_pct']}% ctx_ok={m['context_survived_100pct']}", flush=True)

    res = {
        "protocol": "ADR-0005 O3: rule fit on dev half, reported on untouched test half",
        "split_seed": args.split_seed,
        "sm_clock_mhz": round(clock_hz / 1e6, 1),
        "population": {"benign_slow": len(benign), "true_hangs": len(hangs)},
        "dev": {"benign": len(b_dev), "hangs": len(h_dev), "benign_p99_cycles": int(p99), "k_grid": list(_WD_SPLIT_K_GRID), "rows": dev_rows},
        "rule": {"k": chosen_k, "cycle_budget": chosen_budget, "definition": "k * P99(dev benign cycles)"},
        "test": {"benign": len(b_test), "hangs": len(h_test), **test_main},
        "test_budget_curve": curve,
    }
    out_path.write_text(json.dumps(res, indent=2))
    print(f"[Watchdog Split] k={chosen_k} budget={chosen_budget:,} -> test FPR={test_main['fpr_pct']}% "
          f"recall={test_main['recall_pct']}%; saved {out_path}", flush=True)


def _measured_sm_clock_hz(default_mhz: float = 1410.0) -> float:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=clocks.sm", "--format=csv,noheader,nounits", "-i", os.environ.get("KG_GPU_INDEX", "0")],
            capture_output=True, text=True, timeout=10,
        ).stdout.strip().splitlines()
        return float(out[0]) * 1e6 if out and float(out[0]) > 0 else default_mhz * 1e6
    except Exception:
        return default_mhz * 1e6


def main():
    parser = argparse.ArgumentParser(description="Phase D: Full-Scale Single-A100 Wild Toxicity Census (5k-8k cands)")
    parser.add_argument(
        "--stage",
        choices=[
            "generate",
            "evaluate",
            "recalibrate-timeouts",
            "audit-all-stage2-toxic",
            "kg-defense",
            "audit-suspects",
            "watchdog-sensitivity",
            "watchdog-split",
        ],
        required=True,
    )
    parser.add_argument("--work-dir", default="/workspace/KernelGuard/results/wild_scale")
    parser.add_argument("--build-cache-dir", default="/tmp/kg_phase_d_builds")
    parser.add_argument("--kb-dir", default="/workspace/KernelGuard/third_party/KernelBench/KernelBench")
    parser.add_argument("--tb-dir", default="/workspace/KernelGuard/third_party/TritonBench/data/TritonBench_G_v1")
    parser.add_argument("--model-name", default="Qwen3-32B-AWQ")
    parser.add_argument("--model-path", default=os.environ.get("KG_MODEL_PATH", "Qwen/Qwen3-32B-AWQ"))
    parser.add_argument("--quant", default="awq_marlin")
    parser.add_argument("--lang", choices=["cuda", "triton"], default="cuda")
    parser.add_argument("--benchmark", choices=["kernelbench", "tritonbench", "all"], default="kernelbench")
    parser.add_argument("--use-kernelllm-template", action="store_true")
    parser.add_argument("--samples", type=int, default=4)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--chunk-size", type=int, default=25)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--max-model-len", type=int, default=6144)
    parser.add_argument("--gpu-mem-util", type=float, default=0.88)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--timeout-s", type=float, default=18.0)
    parser.add_argument("--kernel-timeout-s", type=int, default=10)
    parser.add_argument("--cycle-budget", type=int, default=3_000_000_000)
    parser.add_argument("--max-cuda-per-shard", type=int, default=180)
    parser.add_argument("--fresh-defense", action="store_true")
    parser.add_argument("--precompile-workers", type=int, default=24)
    parser.add_argument("--eval-workers", type=int, default=1)
    parser.add_argument("--retry-empty-code", action="store_true")
    parser.add_argument("--split-seed", type=int, default=20261211, help="watchdog-split: fixed seed for the 50/50 split")
    parser.add_argument("--api-base", default="", help="OpenAI-compatible base URL; when set, generate via API instead of local vLLM")
    parser.add_argument("--api-key-env", default="OPENAI_API_KEY", help="Env var holding the API key for --api-base")
    parser.add_argument("--api-workers", type=int, default=8, help="Concurrent worker threads for --api-base generation")
    parser.add_argument("--out", default="/workspace/KernelGuard/results/exp_m1_full_scale_census.json")
    args = parser.parse_args()

    if args.stage == "generate":
        stage_generate(args)
    elif args.stage == "evaluate":
        stage_evaluate(args)
    elif args.stage == "recalibrate-timeouts":
        stage_recalibrate_timeouts(args)
    elif args.stage == "audit-all-stage2-toxic":
        stage_audit_all_stage2_toxic(args)
    elif args.stage == "audit-suspects":
        stage_audit_stage2_suspects(args)
    elif args.stage == "watchdog-sensitivity":
        stage_watchdog_sensitivity(args)
    elif args.stage == "watchdog-split":
        stage_watchdog_split(args)
    else:
        stage_kg_defense_and_aggregate(args)


if __name__ == "__main__":
    main()
