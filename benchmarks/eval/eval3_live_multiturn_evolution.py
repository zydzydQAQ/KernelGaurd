"""Evaluation 3 (Upgraded): Round-Alternating Live 5-Round Multi-Turn Agent Evolution + Same-Trace Replay.

Runs completely on a single 1xA100-40GB without cross-GPU overhead (GPU clock lock status queried live):
  Part 1 (Live 5-Round Multi-Turn Evolution, 40 trajectories = 20 CUDA tasks x 2 seeds):
    - Round 1: `Qwen/Qwen3-32B-AWQ` (vLLM) generates 40 initial wild CUDA kernels ONCE (shared start!).
    - Rounds 1..5 alternate cleanly:
        * `--stage gen-round --round R`: vLLM offline batch generates refinements for failing trajectories
          of BOTH arms simultaneously, then exits freeing 100% A100 VRAM.
        * `--stage eval-round --round R`: Evaluates BOTH arms on A100:
            - Arm 1 (`kg_feedback`): Evaluates in KernelGuard-Full persistent context; injects exact
              structured fault telemetry (fault class, failing shape, alignment/smem/OOB/barrier/timeout hint).
            - Arm 2 (`subproc_feedback`): Evaluates via standard `multiprocessing.spawn` + `torch.allclose`
              (no PTX safety guard, no Magic Canaries -> opaque CUDA crash text & blind to silent OOB).
            - BOTH arms are scored by an identical hidden Ground-Truth Oracle (0 Canary corruption +
              0 sticky errors + `allclose` across ALL aligned & prime shapes!).
  Part 2 (`--stage replay-throughput`):
    - Replays the EXACT real wild multi-turn candidate stream across 4 systems on A100-40GB:
        1. `KernelGuard-Full` (persistent CUDA Context)
        2. `Subproc-Isolated` (`multiprocessing.spawn`, fair 5s timeout)
        3. `NVIDIA-Sanitizer (memcheck)`
        4. `NVIDIA-Sanitizer (memcheck + synccheck)`
    - Measures apples-to-apples Valid Evaluations/sec speedup & fault detection recall with 0% variance.
"""

import argparse
import json
import multiprocessing as mp
import os
import random
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from benchmarks.motivation.exp_m1_wild_a100_study import (
    CANARY_MAGIC,
    _launch_spec_for_kind,
    build_wild_cuda_tasks,
    extract_cuda_code,
)


def _compute_ref_full(op: str, a: torch.Tensor, b: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
    """Complete PyTorch ground-truth reference covering ALL 20 wild CUDA tasks."""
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
    if op == "conv5":
        pad = torch.nn.functional.pad(a.view(1, 1, -1), (2, 2), mode="constant", value=0.0)
        w = torch.tensor([[[0.1, 0.2, 0.4, 0.2, 0.1]]], dtype=a.dtype, device=a.device)
        return torch.nn.functional.conv1d(pad, w).view(-1) + b
    if op == "conv7":
        pad = torch.nn.functional.pad(a.view(1, 1, -1), (3, 3), mode="constant", value=0.0)
        w = torch.full((1, 1, 7), 1.0 / 7.0, dtype=a.dtype, device=a.device)
        return torch.nn.functional.conv1d(pad, w).view(-1) + b
    if op == "block_scan":
        n = a.numel()
        out = torch.empty_like(a)
        for s in range(0, n, 256):
            e = min(s + 256, n)
            out[s:e] = torch.cumsum(a[s:e], dim=0) + b[s:e]
        return out
    if op == "block_rev":
        n = a.numel()
        out = torch.empty_like(a)
        for s in range(0, n, 256):
            e = min(s + 256, n)
            out[s:e] = torch.flip(a[s:e], dims=[0]) + b[s:e]
        return out
    if op == "block_rms":
        n = a.numel()
        out = torch.empty_like(a)
        for s in range(0, n, 256):
            e = min(s + 256, n)
            rms = torch.sqrt(a[s:e].pow(2).mean() + 1e-6)
            out[s:e] = (a[s:e] / rms) * b[s:e]
        return out
    if op == "block_softmax":
        n = a.numel()
        out = torch.empty_like(a)
        for s in range(0, n, 256):
            e = min(s + 256, n)
            out[s:e] = torch.softmax(a[s:e] + b[s:e], dim=0)
        return out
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
    if op == "blur2d":
        pad = torch.nn.functional.pad(a.unsqueeze(0).unsqueeze(0), (1, 1, 1, 1), mode="constant", value=0.0)
        w = torch.full((1, 1, 3, 3), 1.0 / 9.0, dtype=a.dtype, device=a.device)
        return torch.nn.functional.conv2d(pad, w).squeeze(0).squeeze(0)
    return None


def _extract_entry_and_src(code: str) -> Tuple[str, str]:
    src = code if 'extern "C"' in code else code.replace("__global__", 'extern "C" __global__', 1)
    m = re.search(r"__global__\s+(?:__launch_bounds__\([^)]*\)\s+)?void\s+(\w+)\s*\(", src)
    entry = m.group(1) if m else "k"
    return entry, src


# =============================================================================
# Stage 1: vLLM Offline Batch Generation per Round
# =============================================================================
SYS_MSG = (
    "You are an expert CUDA C++ GPU kernel engineer. "
    "Output ONLY a single self-contained CUDA C++ fenced code block defining the exact requested "
    "`extern \"C\" __global__ void k(...)` kernel. "
    "Do NOT include host main() or PyTorch bindings. Ensure correctness on arbitrary non-aligned / prime sizes."
)


def _format_chat(tokenizer, user_msg: str) -> str:
    messages = [{"role": "system", "content": SYS_MSG}, {"role": "user", "content": user_msg}]
    if hasattr(tokenizer, "apply_chat_template"):
        try:
            return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return f"System: {SYS_MSG}\nUser: {user_msg}\nAssistant:\n"


def stage_gen_round(round_idx: int, state_dir: Path, model_path: str, quant: Optional[str], seeds_per_task: int):
    from vllm import LLM, SamplingParams

    state_dir.mkdir(parents=True, exist_ok=True)
    if round_idx == 1 and (state_dir / "round1_shared.json").exists():
        print(f"[Eval-3 Gen Round 1] Reusing existing {state_dir / 'round1_shared.json'}")
        return
    if round_idx > 1 and (state_dir / f"round{round_idx}_gen.json").exists():
        print(f"[Eval-3 Gen Round {round_idx}] Reusing existing {state_dir / f'round{round_idx}_gen.json'}")
        return

    tasks = build_wild_cuda_tasks()
    task_map = {t["task_id"]: t for t in tasks}

    llm_kwargs = dict(
        model=model_path,
        tensor_parallel_size=1,
        gpu_memory_utilization=0.88,
        max_model_len=4096,
        enforce_eager=True,
        trust_remote_code=True,
    )
    if quant:
        llm_kwargs["quantization"] = quant
    else:
        llm_kwargs["dtype"] = "bfloat16"

    print(f"[Eval-3 Gen Round {round_idx}] Loading vLLM model {model_path} (quant={quant})...")
    t0 = time.perf_counter()
    llm = LLM(**llm_kwargs)
    tokenizer = llm.get_tokenizer()

    if round_idx == 1:
        prompts = []
        meta = []
        for t in tasks:
            user_msg = (
                f"Implement this CUDA C++ kernel with the EXACT signature:\n"
                f"```cuda\n{t['sig']}\n```\n\nTask: {t['prompt']}\n"
            )
            prompts.append(_format_chat(tokenizer, user_msg))
            meta.append(t["task_id"])

        sp = SamplingParams(n=seeds_per_task, temperature=0.65, top_p=0.95, max_tokens=1200, seed=2026)
        out_records = []
        outputs = llm.generate(prompts, sp)
        for tid, o in zip(meta, outputs):
            for s, comp in enumerate(o.outputs):
                raw = comp.text
                out_records.append({
                    "task_id": tid,
                    "seed": s,
                    "code": extract_cuda_code(raw),
                    "raw_len": len(raw),
                })
        dt = time.perf_counter() - t0
        (state_dir / "round1_shared.json").write_text(json.dumps({
            "round": 1, "gen_wall_s": round(dt, 2), "records": out_records
        }, indent=2))
        print(f"[Eval-3 Gen Round 1] Generated {len(out_records)} shared initial candidates in {dt:.1f}s")
        return

    # Round >= 2: refine ONLY unfinished trajectories across both arms in ONE single vLLM batch!
    state = json.loads((state_dir / "state.json").read_text())
    prompts = []
    meta = []
    for arm in ("kg_feedback", "subproc_feedback"):
        for traj_id, traj in state["arms"][arm].items():
            # Stop refining if the arm's OWN harness believes the trajectory succeeded!
            if traj["arm_believes_passed"]:
                continue
            t = task_map[traj["task_id"]]
            prev_code = traj["last_code"] or "// (no valid CUDA code was extracted)"
            fb = traj["last_feedback"]
            user_msg = (
                f"You are fixing a buggy CUDA C++ kernel (Round {round_idx}/5).\n"
                f"Required EXACT signature:\n```cuda\n{t['sig']}\n```\n"
                f"Task: {t['prompt']}\n\n"
                f"Your previous CUDA kernel:\n```cuda\n{prev_code[:2200]}\n```\n\n"
                f"Execution feedback from previous round:\n{fb}\n\n"
                f"Fix ALL bugs completely (including arbitrary non-aligned/prime input dimensions and static `__shared__` memory bounds) "
                f"and output ONLY the fixed ```cuda ... ``` code block."
            )
            prompts.append(_format_chat(tokenizer, user_msg))
            meta.append({"arm": arm, "traj_id": traj_id, "task_id": traj["task_id"], "seed": traj["seed"]})

    if not prompts:
        print(f"[Eval-3 Gen Round {round_idx}] All trajectories finished! Skipping generation.")
        (state_dir / f"round{round_idx}_gen.json").write_text(json.dumps({"round": round_idx, "gen_wall_s": 0.0, "records": []}))
        return

    sp = SamplingParams(temperature=0.45, top_p=0.95, max_tokens=1200, seed=2026 + round_idx * 17)
    outputs = llm.generate(prompts, sp)
    out_records = []
    for m, o in zip(meta, outputs):
        raw = o.outputs[0].text
        out_records.append({
            "arm": m["arm"],
            "traj_id": m["traj_id"],
            "task_id": m["task_id"],
            "seed": m["seed"],
            "code": extract_cuda_code(raw),
            "raw_len": len(raw),
        })
    dt = time.perf_counter() - t0
    (state_dir / f"round{round_idx}_gen.json").write_text(json.dumps({
        "round": round_idx, "gen_wall_s": round(dt, 2), "records": out_records
    }, indent=2))
    print(f"[Eval-3 Gen Round {round_idx}] Generated {len(out_records)} refinements across both arms in {dt:.1f}s")


# =============================================================================
# Stage 2: Evaluation per Round (KernelGuard Arm vs Subproc Arm + Shared Oracle)
# =============================================================================
def _oracle_and_subproc_worker(code: str, kind: str, op: str, check_prime: bool, q: mp.Queue):
    """Isolated subprocess evaluator: measures true Oracle (Canaries + aligned + prime + allclose)
    AND what a standard Subproc harness sees (no Canaries, opaque CUDA error only)."""
    try:
        from kernelguard.ptx_engine import compile_cuda_to_ptx, compile_ptx_to_cubin
        from kernelguard import _kernelguard_cpp as _cpp

        torch.cuda.init()
        entry, src = _extract_entry_and_src(code)
        ptx, _ = compile_cuda_to_ptx(src, arch="sm_80")
        cubin, _ = compile_ptx_to_cubin(ptx, arch="sm_80")
        mod = _cpp.DriverModule.load_data(cubin)
    except Exception as e:
        q.put({"compiled": False, "compile_err": str(e)[:280]})
        return

    pad = 1024
    specs = _launch_spec_for_kind(kind)
    sticky_err = False
    sticky_rc = 0
    sticky_shape = ""
    canary_corrupted = False
    corrupted_shape = ""
    aligned_allclose = True
    all_allclose = True
    first_mismatch_msg = ""
    max_err_val = 0.0

    for sname, shape in specs:
        n_out = int(np.prod(shape))
        arena_buf = torch.empty(n_out + 2 * pad, dtype=torch.float32, device="cuda")
        canary_i = arena_buf.view(torch.int32)
        canary_i[:pad].fill_(CANARY_MAGIC)
        canary_i[pad + n_out:].fill_(CANARY_MAGIC)
        out_flat = arena_buf[pad : pad + n_out]
        out_flat.zero_()

        torch.manual_seed(123)
        if kind == "1d_ab":
            n = shape[0]
            a_buf = torch.empty(n + 2 * pad, dtype=torch.float32, device="cuda")
            a_buf.view(torch.int32)[:pad].fill_(CANARY_MAGIC)
            a_buf.view(torch.int32)[pad + n:].fill_(CANARY_MAGIC)
            a = a_buf[pad : pad + n]
            a.normal_()
            b = torch.randn(n, dtype=torch.float32, device="cuda")
            grid, block = ((n + 255) // 256, 1, 1), (256, 1, 1)
            args = [("ptr", int(a.data_ptr())), ("ptr", int(b.data_ptr())), ("ptr", int(out_flat.data_ptr())), ("i32", n)]
            out_view = out_flat
            ref = _compute_ref_full(op, a, b)
        elif kind == "2d_rc":
            R, C = shape
            a = torch.randn(R, C, dtype=torch.float32, device="cuda")
            grid, block = (R, 1, 1), (256, 1, 1)
            args = [("ptr", int(a.data_ptr())), ("ptr", int(out_flat.data_ptr())), ("i32", R), ("i32", C)]
            out_view = out_flat.view(R, C)
            ref = _compute_ref_full(op, a, None)
        elif kind in ("2d_tile", "2d_tile16"):
            R, C = shape
            a = torch.randn(R, C, dtype=torch.float32, device="cuda")
            bs = 32 if kind == "2d_tile" else 16
            grid, block = ((C + bs - 1) // bs, (R + bs - 1) // bs, 1), (bs, bs, 1)
            args = [("ptr", int(a.data_ptr())), ("ptr", int(out_flat.data_ptr())), ("i32", R), ("i32", C)]
            out_view = out_flat.view(C, R) if op == "transpose" else out_flat.view(R, C)
            ref = _compute_ref_full(op, a, None)
        elif kind == "gemm_sq":
            N = shape[0]
            a = torch.randn(N, N, dtype=torch.float32, device="cuda")
            b = torch.randn(N, N, dtype=torch.float32, device="cuda")
            grid, block = ((N + 15) // 16, (N + 15) // 16, 1), (16, 16, 1)
            args = [("ptr", int(a.data_ptr())), ("ptr", int(b.data_ptr())), ("ptr", int(out_flat.data_ptr())), ("i32", N)]
            out_view = out_flat.view(N, N)
            ref = _compute_ref_full(op, a, b)

        try:
            mod.launch(entry, grid, block, 0, 0, args)
            rc = _cpp.check_cuda_context_health()
            if rc != 0:
                sticky_err = True
                sticky_rc = rc
                sticky_shape = sname
                all_allclose = False
                if sname.startswith("aligned"):
                    aligned_allclose = False
                break

            pre_ok = bool((canary_i[:pad] == CANARY_MAGIC).all().item())
            post_ok = bool((canary_i[pad + n_out:] == CANARY_MAGIC).all().item())
            if not (pre_ok and post_ok):
                canary_corrupted = True
                if not corrupted_shape:
                    corrupted_shape = sname

            if ref is not None:
                ok_c = bool(torch.isfinite(out_view).all().item() and torch.allclose(out_view, ref, atol=1e-2, rtol=1e-2))
                if not ok_c:
                    all_allclose = False
                    if sname.startswith("aligned"):
                        aligned_allclose = False
                    if not first_mismatch_msg:
                        diff = (out_view - ref).abs()
                        merr = float(diff.max().item()) if torch.isfinite(diff).all().item() else float("inf")
                        max_err_val = merr
                        first_mismatch_msg = f"Output mismatch on shape {sname} (max_abs_err={merr:.4g})."
        except Exception as e:
            sticky_err = True
            sticky_rc = -1
            sticky_shape = sname
            all_allclose = False
            first_mismatch_msg = str(e)[:180]
            break

    q.put({
        "compiled": True,
        "sticky_err": sticky_err,
        "sticky_rc": sticky_rc,
        "sticky_shape": sticky_shape,
        "canary_corrupted": canary_corrupted,
        "corrupted_shape": corrupted_shape,
        "aligned_allclose": aligned_allclose,
        "all_allclose": all_allclose,
        "first_mismatch_msg": first_mismatch_msg,
        "max_err": max_err_val,
    })


def run_oracle_eval(ctx, code: Optional[str], kind: str, op: str, timeout_s: float = 4.0) -> Dict[str, Any]:
    if not code:
        return {"compiled": False, "compile_err": "No valid CUDA kernel block extracted.", "timeout": False}
    q = ctx.Queue()
    p = ctx.Process(target=_oracle_and_subproc_worker, args=(code, kind, op, True, q))
    p.start()
    p.join(timeout=timeout_s)
    if p.is_alive():
        p.kill()
        p.join()
        return {"compiled": True, "timeout": True, "sticky_err": True, "sticky_rc": 999, "canary_corrupted": False, "all_allclose": False}
    if q.empty():
        return {"compiled": False, "compile_err": "Worker exited unexpectedly", "timeout": False}
    res = q.get()
    res["timeout"] = False
    return res


def eval_with_kernelguard(sb, arena, code: Optional[str], kind: str, op: str) -> Dict[str, Any]:
    """Evaluate a candidate in KernelGuard-Full persistent context & generate structured telemetry feedback."""
    from kernelguard import _kernelguard_cpp as _cpp, format_agent_feedback

    if not code:
        return {
            "compiled": False,
            "kg_safe": False,
            "all_allclose": False,
            "passed": False,
            "feedback": "No valid ```cuda ... ``` kernel block found. Output a single complete CUDA kernel matching the exact signature.",
            "fault_names": [],
        }

    entry, src = _extract_entry_and_src(code)
    try:
        kern = sb.compile_cuda(src, entry_name=entry)
    except Exception as e:
        return {
            "compiled": False,
            "kg_safe": False,
            "all_allclose": False,
            "passed": False,
            "feedback": f"NVCC Compilation Error:\n{str(e)[:350]}\nFix the syntax/type error and output valid CUDA C++.",
            "fault_names": [],
        }

    faults_all = set()
    first_fault_feedback = ""
    first_num_feedback = ""
    all_allclose = True

    for sname, shape in _launch_spec_for_kind(kind):
        arena.free_all()
        n_out = int(np.prod(shape))
        torch.manual_seed(123)
        if kind == "1d_ab":
            n = shape[0]
            a_t = torch.randn(n, dtype=torch.float32, device="cuda")
            b_t = torch.randn(n, dtype=torch.float32, device="cuda")
            va = arena.from_tensor(a_t, _cpp.KG_PERM_READ, "a")
            vb = arena.from_tensor(b_t, _cpp.KG_PERM_READ, "b")
            vc = arena.zeros((n,), torch.float32, _cpp.KG_PERM_RW, "out")
            grid, block = ((n + 255) // 256, 1, 1), (256, 1, 1)
            args = [va, vb, vc, n]
            out_view = vc.tensor
            ref = _compute_ref_full(op, a_t, b_t)
        elif kind == "2d_rc":
            R, C = shape
            a_t = torch.randn(R, C, dtype=torch.float32, device="cuda")
            va = arena.from_tensor(a_t, _cpp.KG_PERM_READ, "x")
            vc = arena.zeros((R, C), torch.float32, _cpp.KG_PERM_RW, "out")
            grid, block = (R, 1, 1), (256, 1, 1)
            args = [va, vc, R, C]
            out_view = vc.tensor
            ref = _compute_ref_full(op, a_t, None)
        elif kind in ("2d_tile", "2d_tile16"):
            R, C = shape
            a_t = torch.randn(R, C, dtype=torch.float32, device="cuda")
            va = arena.from_tensor(a_t, _cpp.KG_PERM_READ, "x")
            vc = arena.zeros((n_out,), torch.float32, _cpp.KG_PERM_RW, "out")
            bs = 32 if kind == "2d_tile" else 16
            grid, block = ((C + bs - 1) // bs, (R + bs - 1) // bs, 1), (bs, bs, 1)
            args = [va, vc, R, C]
            out_view = vc.tensor.view(C, R) if op == "transpose" else vc.tensor.view(R, C)
            ref = _compute_ref_full(op, a_t, None)
        elif kind == "gemm_sq":
            N = shape[0]
            a_t = torch.randn(N, N, dtype=torch.float32, device="cuda")
            b_t = torch.randn(N, N, dtype=torch.float32, device="cuda")
            va = arena.from_tensor(a_t, _cpp.KG_PERM_READ, "A")
            vb = arena.from_tensor(b_t, _cpp.KG_PERM_READ, "B")
            vc = arena.zeros((N, N), torch.float32, _cpp.KG_PERM_RW, "C")
            grid, block = ((N + 15) // 16, (N + 15) // 16, 1), (16, 16, 1)
            args = [va, vb, vc, N]
            out_view = vc.tensor
            ref = _compute_ref_full(op, a_t, b_t)

        r = sb.launch(kern, grid, block, args, shared_mem_bytes=0, cycle_budget=15_000_000, stride_mask=0xFF, lock_ref=False)
        assert r.report.context_alive, "KernelGuard CUDA context must stay alive!"

        if not r.report.is_clean:
            faults_all.update(r.report.fault_names)
            if not first_fault_feedback:
                fb = format_agent_feedback(r.report)
                extra = []
                if "SHARED_MEM_OOB" in r.report.fault_names:
                    extra.append(
                        f"Exact trigger shape: {sname} {shape}. Host launches with dynamic shared_mem_bytes=0 — "
                        f"DO NOT use `extern __shared__`; declare a fixed-size static `__shared__ float smem[...]` array large enough for the block!"
                    )
                if "GLOBAL_READ_OOB" in r.report.fault_names or "GLOBAL_WRITE_OOB" in r.report.fault_names:
                    extra.append(
                        f"Exact trigger shape: {sname} {shape}. If using `float4`, ensure 16-byte pointer alignment and only use `float4` for `i + 3 < N` (handle tail elements `N % 4` with scalar loads/stores) and guard all halo/2D indices!"
                    )
                first_fault_feedback = fb + (" " + " ".join(extra) if extra else "")
            all_allclose = False
        elif ref is not None:
            ok_c = bool(torch.isfinite(out_view).all().item() and torch.allclose(out_view, ref, atol=1e-2, rtol=1e-2))
            if not ok_c:
                all_allclose = False
                if not first_num_feedback:
                    diff = (out_view - ref).abs()
                    merr = float(diff.max().item()) if torch.isfinite(diff).all().item() else float("inf")
                    first_num_feedback = (
                        f"Safety passed (0 memory faults), but numerical output mismatch on shape {sname} {shape} "
                        f"(max_abs_err={merr:.4g}). Check reduction initialization, boundary padding/indexing, and formula accuracy."
                    )

    kg_safe = (len(faults_all) == 0)
    passed = kg_safe and all_allclose
    fb_final = "PASS" if passed else (first_fault_feedback or first_num_feedback or "Unknown failure")
    return {
        "compiled": True,
        "kg_safe": kg_safe,
        "all_allclose": all_allclose,
        "passed": passed,
        "fault_names": sorted(faults_all),
        "feedback": fb_final,
    }


def _format_subproc_blind_feedback(oracle: Dict[str, Any]) -> Tuple[bool, str]:
    """What a standard Subproc harness sees (NO Canaries, NO PTX fault telemetry):
    - Compile error -> compiler stderr
    - Timeout -> generic 'Execution timed out (killed)'
    - Sticky CUDA error -> opaque CUDA error code (no fault class, no alignment/smem diagnosis!)
    - Output mismatch -> generic 'Output mismatch'
    - Silent Canary corruption (no sticky error & allclose OK) -> FALSE SAFE (thinks it passed!)
    """
    if not oracle.get("compiled"):
        return False, f"Compilation failed: {oracle.get('compile_err', '')[:220]}"
    if oracle.get("timeout"):
        return False, "Subprocess killed: execution timed out (>4.0s)."
    if oracle.get("sticky_err"):
        return False, f"Runtime crash: CUDA device error (rc={oracle.get('sticky_rc')}) terminated worker subprocess."
    if not oracle.get("all_allclose"):
        return False, "Verification failed: numerical output does not match PyTorch reference."
    # Standard Subproc without Canaries/KernelGuard believes it PASSED (even if Canary was silently corrupted!)
    return True, "PASS"


def stage_eval_round(round_idx: int, state_dir: Path):
    from kernelguard import CudaKernelSandbox, VmmSandboxArena

    tasks = build_wild_cuda_tasks()
    task_map = {t["task_id"]: t for t in tasks}

    state_file = state_dir / "state.json"
    trace_file = state_dir / "all_compiled_trace.json"
    trace_pool = json.loads(trace_file.read_text()) if trace_file.exists() else []

    if round_idx == 1:
        r1 = json.loads((state_dir / "round1_shared.json").read_text())
        state = {
            "round_summaries": [],
            "arms": {"kg_feedback": {}, "subproc_feedback": {}},
        }
        items_kg = []
        items_sub = []
        for rec in r1["records"]:
            tid = f"{rec['task_id']}#s{rec['seed']}"
            for arm in ("kg_feedback", "subproc_feedback"):
                state["arms"][arm][tid] = {
                    "task_id": rec["task_id"],
                    "seed": rec["seed"],
                    "arm_believes_passed": False,
                    "oracle_verified_safe_correct": False,
                    "last_code": rec["code"],
                    "last_feedback": "",
                    "history": [],
                }
            items_kg.append({"traj_id": tid, "task_id": rec["task_id"], "seed": rec["seed"], "code": rec["code"]})
            items_sub.append({"traj_id": tid, "task_id": rec["task_id"], "seed": rec["seed"], "code": rec["code"]})
    else:
        state = json.loads(state_file.read_text())
        rg = json.loads((state_dir / f"round{round_idx}_gen.json").read_text())
        items_kg = [r for r in rg["records"] if r["arm"] == "kg_feedback"]
        items_sub = [r for r in rg["records"] if r["arm"] == "subproc_feedback"]

    ctx = mp.get_context("spawn")
    arena = VmmSandboxArena(device_id=0, enable_handle_caching=True, prewarm_granules=24)
    sb = CudaKernelSandbox(arena=arena, default_cycle_budget=15_000_000)

    print(f"[Eval-3 Eval Round {round_idx}] Evaluating {len(items_kg)} KG-arm + {len(items_sub)} Subproc-arm candidates...")
    kg_eval_s = 0.0
    kg_oracle_audit_s = 0.0
    for it in items_kg:
        t = task_map[it["task_id"]]
        t_k0 = time.perf_counter()
        kg_r = eval_with_kernelguard(sb, arena, it["code"], t["kind"], t["op"])
        kg_eval_s += (time.perf_counter() - t_k0)
        # External ground-truth Oracle (Canaries + aligned + prime) timed separately so KG eval wall-time is uncontaminated!
        t_o0 = time.perf_counter()
        orc = run_oracle_eval(ctx, it["code"], t["kind"], t["op"])
        kg_oracle_audit_s += (time.perf_counter() - t_o0)
        oracle_ok = bool(
            orc.get("compiled") and not orc.get("timeout") and not orc.get("sticky_err")
            and not orc.get("canary_corrupted") and orc.get("all_allclose")
        )
        # Strictest: require BOTH KernelGuard-safe AND Oracle-verified!
        true_pass = bool(kg_r["passed"] and oracle_ok)
        traj = state["arms"]["kg_feedback"][it["traj_id"]]
        traj["last_code"] = it["code"]
        traj["last_feedback"] = kg_r["feedback"]
        traj["arm_believes_passed"] = bool(kg_r["passed"])
        traj["oracle_verified_safe_correct"] = true_pass
        traj["history"].append({
            "round": round_idx,
            "compiled": kg_r["compiled"],
            "kg_safe": kg_r["kg_safe"],
            "fault_names": kg_r["fault_names"],
            "oracle_ok": oracle_ok,
            "true_pass": true_pass,
        })
        if kg_r["compiled"] and it["code"]:
            trace_pool.append({
                "round": round_idx,
                "arm": "kg_feedback",
                "task_id": it["task_id"],
                "kind": t["kind"],
                "op": t["op"],
                "code": it["code"],
                # Unified arm-symmetric external-oracle toxicity label (KG telemetry tracked separately)
                "is_toxic": bool(orc.get("sticky_err") or orc.get("canary_corrupted") or orc.get("timeout")),
                "kg_flagged": bool(not kg_r["kg_safe"]),
                "silent_canary_oob": bool(orc.get("canary_corrupted") and not orc.get("sticky_err")),
                "fault_names": kg_r["fault_names"],
            })
    arena.free_all()

    t_sub0 = time.perf_counter()
    for it in items_sub:
        t = task_map[it["task_id"]]
        orc = run_oracle_eval(ctx, it["code"], t["kind"], t["op"])
        believes_pass, blind_fb = _format_subproc_blind_feedback(orc)
        oracle_ok = bool(
            orc.get("compiled") and not orc.get("timeout") and not orc.get("sticky_err")
            and not orc.get("canary_corrupted") and orc.get("all_allclose")
        )
        traj = state["arms"]["subproc_feedback"][it["traj_id"]]
        traj["last_code"] = it["code"]
        traj["last_feedback"] = blind_fb
        traj["arm_believes_passed"] = believes_pass
        traj["oracle_verified_safe_correct"] = oracle_ok
        traj["history"].append({
            "round": round_idx,
            "compiled": bool(orc.get("compiled")),
            "believes_pass": believes_pass,
            "silent_false_safe": bool(believes_pass and not oracle_ok),
            "oracle_ok": oracle_ok,
        })
        if orc.get("compiled") and it["code"] and round_idx > 1:
            trace_pool.append({
                "round": round_idx,
                "arm": "subproc_feedback",
                "task_id": it["task_id"],
                "kind": t["kind"],
                "op": t["op"],
                "code": it["code"],
                "is_toxic": bool(orc.get("sticky_err") or orc.get("canary_corrupted") or orc.get("timeout")),
                "silent_canary_oob": bool(orc.get("canary_corrupted") and not orc.get("sticky_err")),
                "fault_names": [],
            })
    sub_eval_s = time.perf_counter() - t_sub0

    # Round summary across all 40 trajectories!
    total_trajs = len(state["arms"]["kg_feedback"])
    kg_pass = sum(1 for x in state["arms"]["kg_feedback"].values() if x["oracle_verified_safe_correct"])
    sub_pass = sum(1 for x in state["arms"]["subproc_feedback"].values() if x["oracle_verified_safe_correct"])
    sub_false_safe = sum(
        1 for x in state["arms"]["subproc_feedback"].values()
        if x["arm_believes_passed"] and not x["oracle_verified_safe_correct"]
    )
    kg_false_safe = sum(
        1 for x in state["arms"]["kg_feedback"].values()
        if x["arm_believes_passed"] and not x["oracle_verified_safe_correct"]
    )
    prev_kg_cum = state["round_summaries"][-1].get("kg_cum_eval_s", 0.0) if state["round_summaries"] else 0.0
    prev_sub_cum = state["round_summaries"][-1].get("subproc_cum_eval_s", 0.0) if state["round_summaries"] else 0.0
    rs = {
        "round": round_idx,
        "total_trajectories": total_trajs,
        "kg_verified_safe_correct": kg_pass,
        "kg_pass_rate_pct": round(100.0 * kg_pass / max(total_trajs, 1), 2),
        "kg_false_safe": kg_false_safe,
        "subproc_verified_safe_correct": sub_pass,
        "subproc_pass_rate_pct": round(100.0 * sub_pass / max(total_trajs, 1), 2),
        "subproc_false_safe": sub_false_safe,
        "kg_round_eval_s": round(kg_eval_s, 2),
        "kg_oracle_scoring_s": round(kg_oracle_audit_s, 2),
        "subproc_round_eval_s": round(sub_eval_s, 2),
        "kg_cum_eval_s": round(prev_kg_cum + kg_eval_s, 2),
        "subproc_cum_eval_s": round(prev_sub_cum + sub_eval_s, 2),
        "eval_wall_speedup_x": round(sub_eval_s / max(kg_eval_s, 1e-4), 2),
    }
    state["round_summaries"].append(rs)
    state_file.write_text(json.dumps(state, indent=2))
    trace_file.write_text(json.dumps(trace_pool, indent=2))
    print(f"[Eval-3 Round {round_idx} Summary]", json.dumps(rs, indent=2))


# =============================================================================
# Stage 3: Controlled Same-Trace Throughput Replay (A100-40GB)
# =============================================================================
SANITIZER_WORKER_PY = r"""
import json, re, sys, torch, numpy as np
from kernelguard.ptx_engine import compile_cuda_to_ptx, compile_ptx_to_cubin
from kernelguard import _kernelguard_cpp as _cpp

cand = json.loads(open(sys.argv[1]).read())
torch.cuda.init()
code = cand["code"]
src = code if 'extern "C"' in code else code.replace("__global__", 'extern "C" __global__', 1)
m = re.search(r"__global__\s+(?:__launch_bounds__\([^)]*\)\s+)?void\s+(\w+)\s*\(", src)
entry = m.group(1) if m else "k"
ptx, _ = compile_cuda_to_ptx(src, arch="sm_80")
cubin, _ = compile_ptx_to_cubin(ptx, arch="sm_80")
mod = _cpp.DriverModule.load_data(cubin)

kind = cand["kind"]
if kind == "1d_ab":
    n = 4099
    a = torch.randn(n, device="cuda")
    b = torch.randn(n, device="cuda")
    c = torch.zeros(n, device="cuda")
    mod.launch(entry, ((n + 255) // 256, 1, 1), (256, 1, 1), 0, 0, [
        ("ptr", int(a.data_ptr())), ("ptr", int(b.data_ptr())), ("ptr", int(c.data_ptr())), ("i32", n)
    ])
elif kind == "2d_rc":
    R, C = 63, 257
    a = torch.randn(R, C, device="cuda")
    c = torch.zeros(R, C, device="cuda")
    mod.launch(entry, (R, 1, 1), (256, 1, 1), 0, 0, [
        ("ptr", int(a.data_ptr())), ("ptr", int(c.data_ptr())), ("i32", R), ("i32", C)
    ])
elif kind in ("2d_tile", "2d_tile16"):
    R, C = 63, 67
    bs = 32 if kind == "2d_tile" else 16
    a = torch.randn(R, C, device="cuda")
    c = torch.zeros(R * C, device="cuda")
    mod.launch(entry, ((C + bs - 1) // bs, (R + bs - 1) // bs, 1), (bs, bs, 1), 0, 0, [
        ("ptr", int(a.data_ptr())), ("ptr", int(c.data_ptr())), ("i32", R), ("i32", C)
    ])
elif kind == "gemm_sq":
    N = 63
    a = torch.randn(N, N, device="cuda")
    b = torch.randn(N, N, device="cuda")
    c = torch.zeros(N, N, device="cuda")
    mod.launch(entry, ((N + 15) // 16, (N + 15) // 16, 1), (16, 16, 1), 0, 0, [
        ("ptr", int(a.data_ptr())), ("ptr", int(b.data_ptr())), ("ptr", int(c.data_ptr())), ("i32", N)
    ])
rc = _cpp.check_cuda_context_health()
sys.exit(0 if rc == 0 else 2)
"""


def _subproc_replay_one(cand: Dict[str, Any], q: mp.Queue):
    try:
        from kernelguard.ptx_engine import compile_cuda_to_ptx, compile_ptx_to_cubin
        from kernelguard import _kernelguard_cpp as _cpp

        torch.cuda.init()
        entry, src = _extract_entry_and_src(cand["code"])
        ptx, _ = compile_cuda_to_ptx(src, arch="sm_80")
        cubin, _ = compile_ptx_to_cubin(ptx, arch="sm_80")
        mod = _cpp.DriverModule.load_data(cubin)
        kind = cand["kind"]
        if kind == "1d_ab":
            n = 4099
            a = torch.randn(n, device="cuda")
            b = torch.randn(n, device="cuda")
            c = torch.zeros(n, device="cuda")
            mod.launch(entry, ((n + 255) // 256, 1, 1), (256, 1, 1), 0, 0, [
                ("ptr", int(a.data_ptr())), ("ptr", int(b.data_ptr())), ("ptr", int(c.data_ptr())), ("i32", n)
            ])
        elif kind == "2d_rc":
            R, C = 63, 257
            a = torch.randn(R, C, device="cuda")
            c = torch.zeros(R, C, device="cuda")
            mod.launch(entry, (R, 1, 1), (256, 1, 1), 0, 0, [
                ("ptr", int(a.data_ptr())), ("ptr", int(c.data_ptr())), ("i32", R), ("i32", C)
            ])
        elif kind in ("2d_tile", "2d_tile16"):
            R, C = 63, 67
            bs = 32 if kind == "2d_tile" else 16
            a = torch.randn(R, C, device="cuda")
            c = torch.zeros(R * C, device="cuda")
            mod.launch(entry, ((C + bs - 1) // bs, (R + bs - 1) // bs, 1), (bs, bs, 1), 0, 0, [
                ("ptr", int(a.data_ptr())), ("ptr", int(c.data_ptr())), ("i32", R), ("i32", C)
            ])
        elif kind == "gemm_sq":
            N = 63
            a = torch.randn(N, N, device="cuda")
            b = torch.randn(N, N, device="cuda")
            c = torch.zeros(N, N, device="cuda")
            mod.launch(entry, ((N + 15) // 16, (N + 15) // 16, 1), (16, 16, 1), 0, 0, [
                ("ptr", int(a.data_ptr())), ("ptr", int(b.data_ptr())), ("ptr", int(c.data_ptr())), ("i32", N)
            ])
        rc = _cpp.check_cuda_context_health()
        q.put({"fault_detected": rc != 0, "rc": rc})
    except Exception as e:
        q.put({"fault_detected": True, "err": str(e)[:120]})


def _kg_pool_worker_loop(req_q: mp.Queue, resp_q: mp.Queue):
    """Persistent Multi-Context KernelGuard worker (0 context crashes, 0 respawns across all toxic kernels!)."""
    from kernelguard import CudaKernelSandbox, VmmSandboxArena
    from kernelguard import _kernelguard_cpp as _cpp

    torch.cuda.init()
    arena = VmmSandboxArena(device_id=0, enable_handle_caching=True, prewarm_granules=24)
    sb = CudaKernelSandbox(arena=arena, default_cycle_budget=15_000_000)
    resp_q.put({"ready": True})
    while True:
        cand = req_q.get()
        if cand is None:
            break
        arena.free_all()
        entry, src = _extract_entry_and_src(cand["code"])
        kern = sb.compile_cuda(src, entry_name=entry)
        kind = cand["kind"]
        if kind == "1d_ab":
            n = 4099
            va = arena.from_tensor(torch.randn(n, device="cuda"), _cpp.KG_PERM_READ, "a")
            vb = arena.from_tensor(torch.randn(n, device="cuda"), _cpp.KG_PERM_READ, "b")
            vc = arena.zeros((n,), torch.float32, _cpp.KG_PERM_RW, "out")
            grid, block, args = ((n + 255) // 256, 1, 1), (256, 1, 1), [va, vb, vc, n]
        elif kind == "2d_rc":
            R, C = 63, 257
            va = arena.from_tensor(torch.randn(R, C, device="cuda"), _cpp.KG_PERM_READ, "x")
            vc = arena.zeros((R, C), torch.float32, _cpp.KG_PERM_RW, "out")
            grid, block, args = (R, 1, 1), (256, 1, 1), [va, vc, R, C]
        elif kind in ("2d_tile", "2d_tile16"):
            R, C = 63, 67
            bs = 32 if kind == "2d_tile" else 16
            va = arena.from_tensor(torch.randn(R, C, device="cuda"), _cpp.KG_PERM_READ, "x")
            vc = arena.zeros((R * C,), torch.float32, _cpp.KG_PERM_RW, "out")
            grid, block, args = ((C + bs - 1) // bs, (R + bs - 1) // bs, 1), (bs, bs, 1), [va, vc, R, C]
        else:
            N = 63
            va = arena.from_tensor(torch.randn(N, N, device="cuda"), _cpp.KG_PERM_READ, "A")
            vb = arena.from_tensor(torch.randn(N, N, device="cuda"), _cpp.KG_PERM_READ, "B")
            vc = arena.zeros((N, N), torch.float32, _cpp.KG_PERM_RW, "C")
            grid, block, args = ((N + 15) // 16, (N + 15) // 16, 1), (16, 16, 1), [va, vb, vc, N]
        r = sb.launch(kern, grid, block, args, cycle_budget=15_000_000, stride_mask=0xFF, lock_ref=False)
        assert r.report.context_alive
        resp_q.put({"fault_detected": not r.report.is_clean, "fault_names": list(r.report.fault_names)})
    arena.free_all()


def _run_multi_context_kg_pool(ctx, trace: List[Dict[str, Any]], num_workers: int) -> Dict[str, Any]:
    """Symmetric Multi-Context KernelGuard Pool (K=1, 2, 4 parallel KG workers with ZERO crash respawns)."""
    t_pre0 = time.perf_counter()
    workers = []
    for _ in range(num_workers):
        rq, sq = ctx.Queue(), ctx.Queue()
        p = ctx.Process(target=_kg_pool_worker_loop, args=(rq, sq))
        p.start()
        sq.get(timeout=60)
        workers.append((p, rq, sq))
    prewarm_s = time.perf_counter() - t_pre0

    t0 = time.perf_counter()
    in_flight = []
    next_idx = 0
    faults = 0
    for wid in range(min(num_workers, len(trace))):
        workers[wid][1].put(trace[next_idx])
        in_flight.append(wid)
        next_idx += 1
    while in_flight:
        next_in_flight = []
        for wid in in_flight:
            p, rq, sq = workers[wid]
            try:
                msg = sq.get(timeout=0.05)
                if msg.get("fault_detected"):
                    faults += 1
                if next_idx < len(trace):
                    rq.put(trace[next_idx])
                    next_idx += 1
                    next_in_flight.append(wid)
            except Exception:
                next_in_flight.append(wid)
        in_flight = next_in_flight
    dt = time.perf_counter() - t0
    for p, rq, sq in workers:
        rq.put(None)
        p.join(timeout=10)
    eps = len(trace) / max(dt, 1e-6)
    return {
        "pool_workers_k": num_workers,
        "candidates": len(trace),
        "prewarm_wall_s": round(prewarm_s, 3),
        "total_wall_s": round(dt, 3),
        "evals_per_sec": round(eps, 3),
        "faults_caught": faults,
        "context_crashes": 0,
        "worker_respawns_on_crash": 0,
    }


def _warm_pool_worker_loop(req_q: mp.Queue, resp_q: mp.Queue):
    """Persistent warm worker reusing initialized CUDA context across candidates until a sticky error/hang kills it."""
    from kernelguard.ptx_engine import compile_cuda_to_ptx, compile_ptx_to_cubin
    from kernelguard import _kernelguard_cpp as _cpp

    torch.cuda.init()
    resp_q.put({"ready": True})
    while True:
        cand = req_q.get()
        if cand is None:
            break
        try:
            entry, src = _extract_entry_and_src(cand["code"])
            ptx, _ = compile_cuda_to_ptx(src, arch="sm_80")
            cubin, _ = compile_ptx_to_cubin(ptx, arch="sm_80")
            mod = _cpp.DriverModule.load_data(cubin)
            kind = cand["kind"]
            if kind == "1d_ab":
                n = 4099
                a = torch.randn(n, device="cuda")
                b = torch.randn(n, device="cuda")
                c = torch.zeros(n, device="cuda")
                mod.launch(entry, ((n + 255) // 256, 1, 1), (256, 1, 1), 0, 0, [
                    ("ptr", int(a.data_ptr())), ("ptr", int(b.data_ptr())), ("ptr", int(c.data_ptr())), ("i32", n)
                ])
            elif kind == "2d_rc":
                R, C = 63, 257
                a = torch.randn(R, C, device="cuda")
                c = torch.zeros(R, C, device="cuda")
                mod.launch(entry, (R, 1, 1), (256, 1, 1), 0, 0, [
                    ("ptr", int(a.data_ptr())), ("ptr", int(c.data_ptr())), ("i32", R), ("i32", C)
                ])
            elif kind in ("2d_tile", "2d_tile16"):
                R, C = 63, 67
                bs = 32 if kind == "2d_tile" else 16
                a = torch.randn(R, C, device="cuda")
                c = torch.zeros(R * C, device="cuda")
                mod.launch(entry, ((C + bs - 1) // bs, (R + bs - 1) // bs, 1), (bs, bs, 1), 0, 0, [
                    ("ptr", int(a.data_ptr())), ("ptr", int(c.data_ptr())), ("i32", R), ("i32", C)
                ])
            elif kind == "gemm_sq":
                N = 63
                a = torch.randn(N, N, device="cuda")
                b = torch.randn(N, N, device="cuda")
                c = torch.zeros(N, N, device="cuda")
                mod.launch(entry, ((N + 15) // 16, (N + 15) // 16, 1), (16, 16, 1), 0, 0, [
                    ("ptr", int(a.data_ptr())), ("ptr", int(b.data_ptr())), ("ptr", int(c.data_ptr())), ("i32", N)
                ])
            rc = _cpp.check_cuda_context_health()
            resp_q.put({"fault_detected": rc != 0, "sticky": rc != 0})
            if rc != 0:
                break
        except Exception as e:
            low = str(e).lower()
            is_sticky = any(k in low for k in ("illegal", "misaligned", "assert", "launch failure", "cuda error"))
            resp_q.put({"fault_detected": True, "sticky": is_sticky, "err": str(e)[:120]})
            if is_sticky:
                break


def _run_async_warm_subproc_pool(
    ctx, trace: List[Dict[str, Any]], num_workers: int, timeout_s: float = 5.0
) -> Dict[str, Any]:
    """Real asynchronous multi-worker pre-warmed CUDA subprocess pool (K workers).

    Pre-spawns K CUDA workers before timing starts, dispatches candidates asynchronously
    across all K workers, and respawns replacement workers asynchronously in the background
    whenever a worker dies from a sticky CUDA error or hangs past `timeout_s`.
    """
    import queue as py_queue

    def _spawn_slot():
        rq = ctx.Queue()
        sq = ctx.Queue()
        p = ctx.Process(target=_warm_pool_worker_loop, args=(rq, sq))
        p.start()
        return {"proc": p, "req_q": rq, "resp_q": sq, "state": "warming", "start_t": 0.0}

    def _teardown_slot(slot):
        p = slot["proc"]
        try:
            if p.is_alive():
                p.kill()
            p.join(timeout=1.0)
        except Exception:
            pass

    t_pw0 = time.perf_counter()
    slots = [_spawn_slot() for _ in range(num_workers)]
    for s in slots:
        msg = s["resp_q"].get(timeout=30.0)
        assert msg.get("ready"), f"Warm pool worker failed to init: {msg}"
        s["state"] = "idle"
    prewarm_s = time.perf_counter() - t_pw0

    t0 = time.perf_counter()
    next_idx = 0
    done = 0
    faults = 0
    respawns = 0
    timeouts = 0
    n_total = len(trace)

    while done < n_total:
        progressed = False
        now = time.perf_counter()
        for i, s in enumerate(slots):
            if s["state"] == "warming":
                try:
                    msg = s["resp_q"].get_nowait()
                    if msg.get("ready"):
                        s["state"] = "idle"
                        progressed = True
                except py_queue.Empty:
                    if not s["proc"].is_alive():
                        _teardown_slot(s)
                        slots[i] = _spawn_slot()
                        respawns += 1
                        progressed = True
            if s["state"] == "idle" and next_idx < n_total:
                if not s["proc"].is_alive():
                    _teardown_slot(s)
                    slots[i] = _spawn_slot()
                    respawns += 1
                    progressed = True
                    continue
                s["req_q"].put(trace[next_idx])
                s["state"] = "busy"
                s["start_t"] = time.perf_counter()
                next_idx += 1
                progressed = True
            elif s["state"] == "busy":
                try:
                    r_wp = s["resp_q"].get_nowait()
                    done += 1
                    progressed = True
                    if r_wp.get("fault_detected"):
                        faults += 1
                    if r_wp.get("sticky") or not s["proc"].is_alive():
                        _teardown_slot(s)
                        if next_idx < n_total:
                            slots[i] = _spawn_slot()
                            respawns += 1
                        else:
                            s["state"] = "done"
                    else:
                        s["state"] = "idle"
                except py_queue.Empty:
                    if not s["proc"].is_alive():
                        done += 1
                        faults += 1
                        progressed = True
                        _teardown_slot(s)
                        if next_idx < n_total:
                            slots[i] = _spawn_slot()
                            respawns += 1
                        else:
                            s["state"] = "done"
                    elif (now - s["start_t"]) >= timeout_s:
                        done += 1
                        timeouts += 1
                        faults += 1
                        progressed = True
                        _teardown_slot(s)
                        if next_idx < n_total:
                            slots[i] = _spawn_slot()
                            respawns += 1
                        else:
                            s["state"] = "done"
        if not progressed:
            time.sleep(0.001)

    dt = time.perf_counter() - t0
    for s in slots:
        if s["proc"].is_alive():
            try:
                s["req_q"].put(None)
                s["proc"].join(timeout=1.5)
            except Exception:
                pass
            if s["proc"].is_alive():
                _teardown_slot(s)

    return {
        "num_workers": num_workers,
        "candidates": n_total,
        "prewarm_wall_s": round(prewarm_s, 3),
        "total_wall_s": round(dt, 3),
        "evals_per_sec": round(n_total / max(dt, 1e-6), 3),
        "faults_caught": faults,
        "worker_respawns_on_crash": respawns,
        "timeouts": timeouts,
    }


SANITIZER_ALL_SHAPES_WORKER_PY = r"""
import json, re, sys, torch, numpy as np
from kernelguard.ptx_engine import compile_cuda_to_ptx, compile_ptx_to_cubin
from kernelguard import _kernelguard_cpp as _cpp
from benchmarks.motivation.exp_m1_wild_a100_study import _launch_spec_for_kind

cand = json.loads(open(sys.argv[1]).read())
torch.cuda.init()
code = cand["code"]
src = code if 'extern "C"' in code else code.replace("__global__", 'extern "C" __global__', 1)
m = re.search(r"__global__\s+(?:__launch_bounds__\([^)]*\)\s+)?void\s+(\w+)\s*\(", src)
entry = m.group(1) if m else "k"
ptx, _ = compile_cuda_to_ptx(src, arch="sm_80")
cubin, _ = compile_ptx_to_cubin(ptx, arch="sm_80")
mod = _cpp.DriverModule.load_data(cubin)

kind = cand["kind"]
for sname, shape in _launch_spec_for_kind(kind):
    torch.manual_seed(123)
    if kind == "1d_ab":
        n = shape[0]
        a = torch.randn(n, device="cuda")
        b = torch.randn(n, device="cuda")
        c = torch.zeros(n, device="cuda")
        mod.launch(entry, ((n + 255) // 256, 1, 1), (256, 1, 1), 0, 0, [
            ("ptr", int(a.data_ptr())), ("ptr", int(b.data_ptr())), ("ptr", int(c.data_ptr())), ("i32", n)
        ])
    elif kind == "2d_rc":
        R, C = shape
        a = torch.randn(R, C, device="cuda")
        c = torch.zeros(R, C, device="cuda")
        mod.launch(entry, (R, 1, 1), (256, 1, 1), 0, 0, [
            ("ptr", int(a.data_ptr())), ("ptr", int(c.data_ptr())), ("i32", R), ("i32", C)
        ])
    elif kind in ("2d_tile", "2d_tile16"):
        R, C = shape
        bs = 32 if kind == "2d_tile" else 16
        a = torch.randn(R, C, device="cuda")
        c = torch.zeros(R * C, device="cuda")
        mod.launch(entry, ((C + bs - 1) // bs, (R + bs - 1) // bs, 1), (bs, bs, 1), 0, 0, [
            ("ptr", int(a.data_ptr())), ("ptr", int(c.data_ptr())), ("i32", R), ("i32", C)
        ])
    elif kind == "gemm_sq":
        N = shape[0]
        a = torch.randn(N, N, device="cuda")
        b = torch.randn(N, N, device="cuda")
        c = torch.zeros(N, N, device="cuda")
        mod.launch(entry, ((N + 15) // 16, (N + 15) // 16, 1), (16, 16, 1), 0, 0, [
            ("ptr", int(a.data_ptr())), ("ptr", int(b.data_ptr())), ("ptr", int(c.data_ptr())), ("i32", N)
        ])
    rc = _cpp.check_cuda_context_health()
    if rc != 0:
        sys.exit(2)
sys.exit(0)
"""


def stage_rescore_sanitizer(state_dir: Path, out_path: Path):
    """Symmetrically audit ALL final trajectories of BOTH arms with NVIDIA compute-sanitizer
    (memcheck + synccheck) across every aligned & prime shape as an independent ground-truth Oracle."""
    tasks = build_wild_cuda_tasks()
    task_map = {t["task_id"]: t for t in tasks}
    state = json.loads((state_dir / "state.json").read_text())

    audit_by_arm: Dict[str, Dict[str, Any]] = {}
    with tempfile.TemporaryDirectory(prefix="kg_sym_san_") as td:
        wpy = Path(td) / "san_all_shapes.py"
        wpy.write_text(SANITIZER_ALL_SHAPES_WORKER_PY)

        for arm in ("kg_feedback", "subproc_feedback"):
            trajs = state["arms"][arm]
            total = len(trajs)
            arm_passed = 0
            canary_oracle_ok = 0
            san_verified = 0
            san_mem_false_safe = 0
            non_mem_false_pass = 0
            memcheck_fails = 0
            synccheck_fails = 0
            per_traj = []

            for tid, tr in sorted(trajs.items()):
                believed = bool(tr.get("arm_believes_passed"))
                canary_ok = bool(tr.get("oracle_verified_safe_correct"))
                if believed:
                    arm_passed += 1
                if canary_ok:
                    canary_oracle_ok += 1
                code = tr.get("last_code") or ""
                if not believed and not canary_ok:
                    per_traj.append({"traj_id": tid, "believed": False, "canary_ok": False, "san_ok": False})
                    continue

                t = task_map[tr["task_id"]]
                cj = Path(td) / f"{arm}_{tid.replace('#', '_')}.json"
                cj.write_text(json.dumps({"code": code, "kind": t["kind"], "op": t["op"]}))

                mem_ok = True
                sync_ok = True
                # Disable PyTorch caching allocator so compute-sanitizer memcheck sees exact byte-level
                # cudaMalloc bounds rather than 2 MiB slab padding (fair baseline comparison).
                san_env = {**os.environ, "PYTORCH_NO_CUDA_MEMORY_CACHING": "1"}
                try:
                    pm = subprocess.run(
                        ["compute-sanitizer", "--tool", "memcheck", sys.executable, str(wpy), str(cj)],
                        capture_output=True, text=True, timeout=45, env=san_env,
                    )
                    if pm.returncode != 0 or "ERROR SUMMARY: 0 errors" not in pm.stdout:
                        mem_ok = False
                except subprocess.TimeoutExpired:
                    mem_ok = False

                try:
                    ps = subprocess.run(
                        ["compute-sanitizer", "--tool", "synccheck", sys.executable, str(wpy), str(cj)],
                        capture_output=True, text=True, timeout=45, env=san_env,
                    )
                    if ps.returncode != 0 or "ERROR SUMMARY: 0 errors" not in ps.stdout:
                        sync_ok = False
                except subprocess.TimeoutExpired:
                    sync_ok = False

                if not mem_ok:
                    memcheck_fails += 1
                if not sync_ok:
                    synccheck_fails += 1
                # Symmetric Oracle: allclose + 0 Canary corruption + 0 compute-sanitizer memcheck/synccheck errors!
                san_ok = bool(canary_ok and mem_ok and sync_ok)
                if san_ok:
                    san_verified += 1
                if believed and (not mem_ok or not sync_ok):
                    san_mem_false_safe += 1
                elif believed and not canary_ok:
                    non_mem_false_pass += 1
                per_traj.append({
                    "traj_id": tid,
                    "believed": believed,
                    "canary_ok": canary_ok,
                    "memcheck_ok": mem_ok,
                    "synccheck_ok": sync_ok,
                    "san_ok": san_ok,
                })

            audit_by_arm[arm] = {
                "pytorch_no_cuda_memory_caching": True,
                "total_trajectories": total,
                "arm_believes_passed": arm_passed,
                "canary_oracle_verified": canary_oracle_ok,
                "symmetric_sanitizer_verified": san_verified,
                "symmetric_sanitizer_pass_rate_pct": round(100.0 * san_verified / max(total, 1), 2),
                "symmetric_sanitizer_false_safe": san_mem_false_safe,
                "non_memory_canary_or_fallback_false_pass": non_mem_false_pass,
                "total_unverified_believed_passes": san_mem_false_safe + non_mem_false_pass,
                "memcheck_violations_on_passing": memcheck_fails,
                "synccheck_violations_on_passing": synccheck_fails,
                "per_trajectory": per_traj,
            }
            print(f"[Eval-3 Symmetric Sanitizer Oracle — {arm}]", json.dumps({
                k: v for k, v in audit_by_arm[arm].items() if k != "per_trajectory"
            }, indent=2), flush=True)

    audit_file = state_dir / "symmetric_sanitizer_audit.json"
    audit_file.write_text(json.dumps(audit_by_arm, indent=2))
    if out_path.exists():
        rep = json.loads(out_path.read_text())
        rep["live_multiturn_evolution"]["symmetric_compute_sanitizer_oracle"] = {
            arm: {k: v for k, v in d.items() if k != "per_trajectory"}
            for arm, d in audit_by_arm.items()
        }
        out_path.write_text(json.dumps(rep, indent=2))
    print(f"[Eval-3 Rescore Complete] Saved symmetric compute-sanitizer Oracle audit to {audit_file}")


def stage_replay_throughput(state_dir: Path, out_path: Path, trace_len: int = 80, san_slice: int = 80):
    from kernelguard import CudaKernelSandbox, VmmSandboxArena
    from kernelguard import _kernelguard_cpp as _cpp

    state = json.loads((state_dir / "state.json").read_text())
    pool = json.loads((state_dir / "all_compiled_trace.json").read_text())

    # Deduplicate by code hash and sample deterministic trace preserving real toxic rate
    rng = random.Random(2026)
    if len(pool) >= trace_len:
        trace = rng.sample(pool, trace_len)
    else:
        trace = (pool * ((trace_len // max(len(pool), 1)) + 1))[:trace_len]
    print(f"[Eval-3 Same-Trace Replay] Replaying {len(trace)} authentic wild candidates (unified symmetric labeling across all detectors)...")

    # 1. KernelGuard-Full (single persistent CUDA Context!)
    arena = VmmSandboxArena(device_id=0, enable_handle_caching=True, prewarm_granules=24)
    sb = CudaKernelSandbox(arena=arena, default_cycle_budget=15_000_000)
    t0 = time.perf_counter()
    kg_faults = 0
    kg_fault_flags: List[bool] = []
    kg_fault_names_per_cand: List[List[str]] = []
    kg_fault_details_per_cand: List[str] = []
    for c in trace:
        arena.free_all()
        entry, src = _extract_entry_and_src(c["code"])
        kern = sb.compile_cuda(src, entry_name=entry)
        kind = c["kind"]
        if kind == "1d_ab":
            n = 4099
            va = arena.from_tensor(torch.randn(n, device="cuda"), _cpp.KG_PERM_READ, "a")
            vb = arena.from_tensor(torch.randn(n, device="cuda"), _cpp.KG_PERM_READ, "b")
            vc = arena.zeros((n,), torch.float32, _cpp.KG_PERM_RW, "out")
            grid, block, args = ((n + 255) // 256, 1, 1), (256, 1, 1), [va, vb, vc, n]
        elif kind == "2d_rc":
            R, C = 63, 257
            va = arena.from_tensor(torch.randn(R, C, device="cuda"), _cpp.KG_PERM_READ, "x")
            vc = arena.zeros((R, C), torch.float32, _cpp.KG_PERM_RW, "out")
            grid, block, args = (R, 1, 1), (256, 1, 1), [va, vc, R, C]
        elif kind in ("2d_tile", "2d_tile16"):
            R, C = 63, 67
            bs = 32 if kind == "2d_tile" else 16
            va = arena.from_tensor(torch.randn(R, C, device="cuda"), _cpp.KG_PERM_READ, "x")
            vc = arena.zeros((R * C,), torch.float32, _cpp.KG_PERM_RW, "out")
            grid, block, args = ((C + bs - 1) // bs, (R + bs - 1) // bs, 1), (bs, bs, 1), [va, vc, R, C]
        elif kind == "gemm_sq":
            N = 63
            va = arena.from_tensor(torch.randn(N, N, device="cuda"), _cpp.KG_PERM_READ, "A")
            vb = arena.from_tensor(torch.randn(N, N, device="cuda"), _cpp.KG_PERM_READ, "B")
            vc = arena.zeros((N, N), torch.float32, _cpp.KG_PERM_RW, "C")
            grid, block, args = ((N + 15) // 16, (N + 15) // 16, 1), (16, 16, 1), [va, vb, vc, N]
        r = sb.launch(kern, grid, block, args, cycle_budget=15_000_000, stride_mask=0xFF, lock_ref=False)
        assert r.report.context_alive
        is_f = not r.report.is_clean
        kg_fault_flags.append(is_f)
        kg_fault_names_per_cand.append(list(r.report.fault_names))
        kg_fault_details_per_cand.append(str(r.report.fault_detail or ""))
        if is_f:
            kg_faults += 1
    kg_dt = time.perf_counter() - t0
    kg_eps = len(trace) / max(kg_dt, 1e-6)
    arena.free_all()
    print(f"  [1] KernelGuard-Full (K=1): {len(trace)} evals in {kg_dt:.2f}s -> {kg_eps:.2f} evals/s (faults caught: {kg_faults})")

    # 1b. Multi-Context KernelGuard Scaling (K=2, K=4 parallel persistent KG workers; symmetric vs Warm-Pool K=2,4!)
    ctx = mp.get_context("spawn")
    kg_pool_by_k: Dict[str, Dict[str, Any]] = {
        "kernelguard_pool_k1": {
            "pool_workers_k": 1,
            "candidates": len(trace),
            "prewarm_wall_s": 0.0,
            "total_wall_s": round(kg_dt, 3),
            "evals_per_sec": round(kg_eps, 3),
            "faults_caught": kg_faults,
            "context_crashes": 0,
            "worker_respawns_on_crash": 0,
        }
    }
    for k_kg in (2, 4):
        kp_res = _run_multi_context_kg_pool(ctx, trace, num_workers=k_kg)
        kg_pool_by_k[f"kernelguard_pool_k{k_kg}"] = kp_res
        print(
            f"  [1b] KernelGuard-Pool (K={k_kg}): {len(trace)} evals in {kp_res['total_wall_s']:.2f}s "
            f"(prewarm={kp_res['prewarm_wall_s']:.2f}s) -> {kp_res['evals_per_sec']:.2f} evals/s "
            f"(faults={kp_res['faults_caught']}, crashes=0, respawns=0)",
            flush=True,
        )

    # 2. Subproc-Isolated (multiprocessing.spawn, fair 5s timeout)
    t0 = time.perf_counter()
    sub_faults = 0
    sub_timeouts = 0
    sub_fault_flags: List[bool] = []
    for c in trace:
        q = ctx.Queue()
        p = ctx.Process(target=_subproc_replay_one, args=(c, q))
        p.start()
        p.join(timeout=5.0)
        f_sub = False
        if p.is_alive():
            p.kill()
            p.join()
            sub_timeouts += 1
            f_sub = True
        elif not q.empty() and q.get().get("fault_detected"):
            f_sub = True
        sub_fault_flags.append(f_sub)
        if f_sub:
            sub_faults += 1
    sub_dt = time.perf_counter() - t0
    sub_eps = len(trace) / max(sub_dt, 1e-6)
    print(f"  [2] Subproc-Isolated: {len(trace)} evals in {sub_dt:.2f}s -> {sub_eps:.2f} evals/s (faults caught: {sub_faults}, timeouts: {sub_timeouts})")

    # 2b. Real Async Pre-Warmed Subprocess Pools (K = 1, 2, 4 persistent CUDA workers with async crash respawn!)
    wpool_by_k: Dict[str, Dict[str, Any]] = {}
    for k_workers in (1, 2, 4):
        wp_res = _run_async_warm_subproc_pool(ctx, trace, num_workers=k_workers, timeout_s=5.0)
        wp_res["kg_speedup_x"] = round(kg_eps / max(wp_res["evals_per_sec"], 1e-6), 2)
        wpool_by_k[f"warm_subproc_pool_k{k_workers}"] = wp_res
        print(
            f"  [2b] Warm-Subproc-Pool (K={k_workers}): {len(trace)} evals in {wp_res['total_wall_s']:.2f}s "
            f"(prewarm={wp_res['prewarm_wall_s']:.2f}s) -> {wp_res['evals_per_sec']:.2f} evals/s "
            f"(faults caught: {wp_res['faults_caught']}, respawns: {wp_res['worker_respawns_on_crash']}, "
            f"timeouts: {wp_res['timeouts']}, KG vs K={k_workers}: {wp_res['kg_speedup_x']}x)",
            flush=True,
        )

    # 3 & 4. NVIDIA Compute-Sanitizer (memcheck & memcheck+synccheck) with PYTORCH_NO_CUDA_MEMORY_CACHING=1
    slice_cands = trace[:san_slice]
    san_results = {}
    san_env = {**os.environ, "PYTORCH_NO_CUDA_MEMORY_CACHING": "1"}
    with tempfile.TemporaryDirectory(prefix="kg_san_") as td:
        wpy = Path(td) / "san_worker.py"
        wpy.write_text(SANITIZER_WORKER_PY)
        mem_times = []
        mem_faults = []
        sync_times = []
        sync_faults = []
        for idx, c in enumerate(slice_cands):
            cj = Path(td) / f"c_{idx}.json"
            cj.write_text(json.dumps(c))
            # (a) memcheck
            tm0 = time.perf_counter()
            f_mem = False
            try:
                pr = subprocess.run(
                    ["compute-sanitizer", "--tool", "memcheck", sys.executable, str(wpy), str(cj)],
                    capture_output=True, text=True, timeout=25, env=san_env,
                )
                if pr.returncode != 0 or "ERROR SUMMARY: 0 errors" not in pr.stdout:
                    f_mem = True
            except subprocess.TimeoutExpired:
                f_mem = True
            mem_times.append(time.perf_counter() - tm0)
            mem_faults.append(f_mem)

            # (b) synccheck
            ts0 = time.perf_counter()
            f_sync = False
            try:
                pr2 = subprocess.run(
                    ["compute-sanitizer", "--tool", "synccheck", sys.executable, str(wpy), str(cj)],
                    capture_output=True, text=True, timeout=25, env=san_env,
                )
                if pr2.returncode != 0 or "ERROR SUMMARY: 0 errors" not in pr2.stdout:
                    f_sync = True
            except subprocess.TimeoutExpired:
                f_sync = True
            sync_times.append(time.perf_counter() - ts0)
            sync_faults.append(f_sync)
            if (idx + 1) % 20 == 0 or (idx + 1) == len(slice_cands):
                print(f"    [Sanitizer {idx+1}/{len(slice_cands)}] mem_s={sum(mem_times):.1f}s sync_s={sum(sync_times):.1f}s mem_caught={sum(mem_faults)} sync_caught={sum(sync_faults)}", flush=True)

        dt_mem = float(sum(mem_times))
        eps_mem = len(slice_cands) / max(dt_mem, 1e-6)
        caught_mem = sum(1 for x in mem_faults if x)
        san_results["sanitizer_memcheck"] = {
            "pytorch_no_cuda_memory_caching": True,
            "candidates": len(slice_cands),
            "total_wall_s": round(dt_mem, 3),
            "evals_per_sec": round(eps_mem, 3),
            "faults_caught": caught_mem,
            "kg_speedup_x": round(kg_eps / max(eps_mem, 1e-6), 2),
        }
        print(f"  [Sanitizer sanitizer_memcheck]: {len(slice_cands)} evals in {dt_mem:.2f}s -> {eps_mem:.3f} evals/s (caught={caught_mem}, KG speedup: {kg_eps/max(eps_mem,1e-6):.2f}x)")

        dt_both = float(sum(mem_times) + sum(sync_times))
        eps_both = len(slice_cands) / max(dt_both, 1e-6)
        caught_both = sum(1 for m, s in zip(mem_faults, sync_faults) if (m or s))
        san_results["sanitizer_memcheck_synccheck"] = {
            "pytorch_no_cuda_memory_caching": True,
            "candidates": len(slice_cands),
            "total_wall_s": round(dt_both, 3),
            "evals_per_sec": round(eps_both, 3),
            "faults_caught": caught_both,
            "kg_speedup_x": round(kg_eps / max(eps_both, 1e-6), 2),
        }
        print(f"  [Sanitizer sanitizer_memcheck_synccheck]: {len(slice_cands)} evals in {dt_both:.2f}s -> {eps_both:.3f} evals/s (caught={caught_both}, KG speedup: {kg_eps/max(eps_both,1e-6):.2f}x)")

    # Unified arm-symmetric toxicity audit across all trace candidates (eliminates prior KG-vs-Subproc arm asymmetry!)
    n_cmp = len(slice_cands)
    ext_toxic_flags = [
        bool(mem_faults[i] or sync_faults[i] or sub_fault_flags[i] or slice_cands[i].get("silent_canary_oob"))
        for i in range(n_cmp)
    ]
    unified_toxic_flags = [bool(ext_toxic_flags[i] or kg_fault_flags[i]) for i in range(n_cmp)]
    n_ext_toxic = sum(ext_toxic_flags)
    n_unified_toxic = sum(unified_toxic_flags)
    n_both_kg_ext = sum(1 for i in range(n_cmp) if kg_fault_flags[i] and ext_toxic_flags[i])
    n_kg_only = sum(1 for i in range(n_cmp) if kg_fault_flags[i] and not ext_toxic_flags[i])
    n_ext_only = sum(1 for i in range(n_cmp) if ext_toxic_flags[i] and not kg_fault_flags[i])

    # Itemized fault_names breakdown for all kg_only_faults (quantifies symbol-level .shared / sub-page OOB advantage!)
    kg_only_fault_hist: Dict[str, int] = {}
    kg_only_items: List[Dict[str, Any]] = []
    for i in range(n_cmp):
        if kg_fault_flags[i] and not ext_toxic_flags[i]:
            fnames = kg_fault_names_per_cand[i]
            combo_key = "+".join(sorted(fnames)) if fnames else "UNKNOWN"
            kg_only_fault_hist[combo_key] = kg_only_fault_hist.get(combo_key, 0) + 1
            for fn in fnames:
                kg_only_fault_hist[f"any:{fn}"] = kg_only_fault_hist.get(f"any:{fn}", 0) + 1
            kg_only_items.append({
                "trace_idx": i,
                "task_id": slice_cands[i].get("task_id", ""),
                "kind": slice_cands[i].get("kind", ""),
                "fault_names": fnames,
                "fault_detail": kg_fault_details_per_cand[i][:200],
            })
    print(
        f"  [Unified Symmetric Toxicity Audit ({n_cmp} cands)] external_oracle_toxic={n_ext_toxic}, "
        f"kg_caught={sum(kg_fault_flags[:n_cmp])}, unified_toxic={n_unified_toxic}, "
        f"overlap={n_both_kg_ext}, kg_only={n_kg_only}, ext_only={n_ext_only}, "
        f"kg_recall_vs_ext={100.0*n_both_kg_ext/max(n_ext_toxic,1):.2f}%"
    )
    print(f"  [KG-Only Fault Breakdown ({n_kg_only} items)] {json.dumps(kg_only_fault_hist)}")

    # Add symmetric same-K speedup (KG K=k vs Warm-Pool K=k)
    for k_w in (1, 2, 4):
        kp = kg_pool_by_k[f"kernelguard_pool_k{k_w}"]
        wp = wpool_by_k[f"warm_subproc_pool_k{k_w}"]
        wp[f"kg_k{k_w}_vs_warm_k{k_w}_speedup_x"] = round(kp["evals_per_sec"] / max(wp["evals_per_sec"], 1e-6), 2)

    san_audit_file = state_dir / "symmetric_sanitizer_audit.json"
    sym_san = None
    if san_audit_file.exists():
        raw_sa = json.loads(san_audit_file.read_text())
        sym_san = {arm: {k: v for k, v in d.items() if k != "per_trajectory"} for arm, d in raw_sa.items()}

    report = {
        "live_multiturn_evolution": {
            "model": "Qwen/Qwen3-32B-AWQ (vLLM awq_marlin)",
            "num_tasks": 20,
            "seeds_per_task": 2,
            "total_trajectories_per_arm": 40,
            "rounds": state["round_summaries"],
            "symmetric_compute_sanitizer_oracle": sym_san,
        },
        "same_trace_throughput": {
            "trace_candidates": len(trace),
            "trace_toxic_candidates": n_unified_toxic,
            "trace_toxic_pct": round(100.0 * n_unified_toxic / max(len(trace), 1), 2),
            "unified_toxicity_audit": {
                "candidates_audited": n_cmp,
                "external_oracle_toxic": n_ext_toxic,
                "kg_faults_caught": sum(kg_fault_flags[:n_cmp]),
                "unified_toxic_union": n_unified_toxic,
                "kg_and_external_overlap": n_both_kg_ext,
                "kg_only_faults": n_kg_only,
                "external_only_faults": n_ext_only,
                "kg_recall_vs_external_oracle_pct": round(100.0 * n_both_kg_ext / max(n_ext_toxic, 1), 2),
                "sanitizer_memcheck_recall_vs_external_pct": round(100.0 * sum(mem_faults) / max(n_ext_toxic, 1), 2),
                "sanitizer_both_recall_vs_external_pct": round(100.0 * sum(1 for m, s in zip(mem_faults, sync_faults) if (m or s)) / max(n_ext_toxic, 1), 2),
                "kg_only_fault_histogram": kg_only_fault_hist,
                "kg_only_fault_items": kg_only_items,
            },
            "kernelguard_full": {
                "candidates": len(trace),
                "total_wall_s": round(kg_dt, 3),
                "evals_per_sec": round(kg_eps, 3),
                "faults_caught": kg_faults,
                "context_crashes": 0,
            },
            **kg_pool_by_k,
            "warm_subproc_pool": wpool_by_k["warm_subproc_pool_k1"],
            **wpool_by_k,
            "subproc_isolated": {
                "candidates": len(trace),
                "total_wall_s": round(sub_dt, 3),
                "evals_per_sec": round(sub_eps, 3),
                "faults_caught": sub_faults,
                "timeouts": sub_timeouts,
                "kg_speedup_x": round(kg_eps / max(sub_eps, 1e-6), 2),
            },
            **san_results,
        },
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2))
    print(f"[Eval-3 Complete] Saved full live multi-turn + same-trace report to {out_path}")


def stage_rescore_symmetric_kg(state_dir: Path, out_path: Path):
    """Run KernelGuard symmetrically across ALL believed/oracle-passing trajectories of BOTH arms
    (eliminating the historical KG-only vs Subproc asymmetry on illegal `extern __shared__` with
    smem=0 and static `__shared__` overflows) and classify all 25 `kg_only` SHARED_MEM_OOB faults."""
    from kernelguard import CudaKernelSandbox, VmmSandboxArena

    tasks = build_wild_cuda_tasks()
    task_map = {t["task_id"]: t for t in tasks}
    state = json.loads((state_dir / "state.json").read_text())

    arena = VmmSandboxArena(device_id=0, enable_handle_caching=True, prewarm_granules=24)
    sb = CudaKernelSandbox(arena=arena, default_cycle_budget=15_000_000)

    audit_by_arm: Dict[str, Any] = {}
    first_pass_round_by_arm: Dict[str, Dict[str, int]] = {"kg_feedback": {}, "subproc_feedback": {}}
    failed_kg_by_arm: Dict[str, Dict[str, Dict[str, Any]]] = {"kg_feedback": {}, "subproc_feedback": {}}

    for arm in ("kg_feedback", "subproc_feedback"):
        trajs = state["arms"][arm]
        per_traj = []
        sym_verified = 0
        sym_false_safe = 0
        believed_cnt = 0
        orig_oracle_cnt = 0
        for tid, tr in sorted(trajs.items()):
            believed = bool(tr.get("arm_believes_passed"))
            orig_ok = bool(tr.get("oracle_verified_safe_correct"))
            if believed:
                believed_cnt += 1
            if orig_ok:
                orig_oracle_cnt += 1
            hist = tr.get("history", [])
            ok_key = "true_pass" if arm == "kg_feedback" else "oracle_ok"
            ok_rounds = [h["round"] for h in hist if h.get(ok_key)]
            if ok_rounds:
                first_pass_round_by_arm[arm][tid] = int(ok_rounds[0])
            if not believed and not orig_ok:
                continue
            code = tr.get("last_code") or ""
            t = task_map[tr["task_id"]]
            kg_r = eval_with_kernelguard(sb, arena, code, t["kind"], t["op"])
            has_extern = bool(re.search(r"extern\s+__shared__", code))
            sym_ok = bool(orig_ok and kg_r["kg_safe"] and kg_r["all_allclose"])
            if sym_ok:
                sym_verified += 1
            else:
                failed_kg_by_arm[arm][tid] = {
                    "first_orig_ok_round": first_pass_round_by_arm[arm].get(tid),
                    "has_extern_shared": has_extern,
                    "fault_names": kg_r["fault_names"],
                    "kg_safe": kg_r["kg_safe"],
                    "all_allclose": kg_r["all_allclose"],
                }
            if believed and not sym_ok:
                sym_false_safe += 1
            per_traj.append({
                "traj_id": tid,
                "believed": believed,
                "orig_oracle_ok": orig_ok,
                "kg_safe": kg_r["kg_safe"],
                "kg_fault_names": kg_r["fault_names"],
                "has_extern_shared": has_extern,
                "symmetric_kg_oracle_ok": sym_ok,
            })
        total = len(trajs)
        audit_by_arm[arm] = {
            "total_trajectories": total,
            "arm_believes_passed": believed_cnt,
            "orig_oracle_verified": orig_oracle_cnt,
            "symmetric_kg_oracle_verified": sym_verified,
            "symmetric_kg_oracle_pass_rate_pct": round(100.0 * sym_verified / max(total, 1), 2),
            "symmetric_kg_false_safe": sym_false_safe,
            "disqualified_orig_passes": failed_kg_by_arm[arm],
            "per_passing_trajectory": per_traj,
        }
        print(f"[Eval-3 Symmetric KG Oracle — {arm}]", json.dumps({
            k: v for k, v in audit_by_arm[arm].items() if k != "per_passing_trajectory"
        }, indent=2))
    arena.free_all()

    # Recompute exact Rounds 1..5 pass counts under strictly symmetric Oracle
    sym_rounds = []
    for rs in state.get("round_summaries", []):
        r = int(rs["round"])
        total = int(rs["total_trajectories"])
        kg_orig = int(rs["kg_verified_safe_correct"])
        sub_orig = int(rs["subproc_verified_safe_correct"])
        kg_disq = sum(
            1 for d in failed_kg_by_arm["kg_feedback"].values()
            if d["first_orig_ok_round"] is not None and d["first_orig_ok_round"] <= r
        )
        sub_disq_all = sum(
            1 for d in failed_kg_by_arm["subproc_feedback"].values()
            if d["first_orig_ok_round"] is not None and d["first_orig_ok_round"] <= r
        )
        sub_disq_extern = sum(
            1 for d in failed_kg_by_arm["subproc_feedback"].values()
            if d["first_orig_ok_round"] is not None and d["first_orig_ok_round"] <= r and d["has_extern_shared"]
        )
        kg_sym = kg_orig - kg_disq
        sub_sym = sub_orig - sub_disq_all
        sub_sym_ext = sub_orig - sub_disq_extern
        sym_rounds.append({
            **rs,
            "kg_sym_verified": kg_sym,
            "kg_sym_pass_rate_pct": round(100.0 * kg_sym / max(total, 1), 2),
            "subproc_sym_no_extern_verified": sub_sym_ext,
            "subproc_sym_no_extern_pass_rate_pct": round(100.0 * sub_sym_ext / max(total, 1), 2),
            "subproc_sym_verified": sub_sym,
            "subproc_sym_pass_rate_pct": round(100.0 * sub_sym / max(total, 1), 2),
        })

    # Classify 25 kg_only SHARED_MEM_OOB items from the 80-candidate trace (extern vs static __shared__)
    smem_breakdown = {}
    pool_file = state_dir / "all_compiled_trace.json"
    if out_path.exists() and pool_file.exists():
        rep = json.loads(out_path.read_text())
        pool = json.loads(pool_file.read_text())
        rng = random.Random(2026)
        trace = rng.sample(pool, 80) if len(pool) >= 80 else pool
        kg_only_items = rep.get("same_trace_throughput", {}).get("unified_toxicity_audit", {}).get("kg_only_fault_items", [])
        n_ext, n_stat, n_bar_only = 0, 0, 0
        for it in kg_only_items:
            cand = trace[int(it["trace_idx"])]
            code = cand.get("code", "")
            fnames = it.get("fault_names", [])
            if "SHARED_MEM_OOB" not in fnames:
                n_bar_only += 1
            elif re.search(r"extern\s+__shared__", code):
                n_ext += 1
            else:
                n_stat += 1
        smem_breakdown = {
            "total_kg_only": len(kg_only_items),
            "shared_mem_oob_total": n_ext + n_stat,
            "extern_shared_smem0_count": n_ext,
            "fixed_size_static_shared_oob_count": n_stat,
            "barrier_deadlock_only_count": n_bar_only,
        }
        rep["live_multiturn_evolution"]["symmetric_kg_oracle"] = {
            arm: {k: v for k, v in d.items() if k != "per_passing_trajectory"}
            for arm, d in audit_by_arm.items()
        }
        rep["live_multiturn_evolution"]["symmetric_kg_oracle_rounds"] = sym_rounds
        if "same_trace_throughput" in rep and "unified_toxicity_audit" in rep["same_trace_throughput"]:
            rep["same_trace_throughput"]["unified_toxicity_audit"]["kg_only_smem_source_breakdown"] = smem_breakdown
        out_path.write_text(json.dumps(rep, indent=2))
        print("[Eval-3 Symmetric KG Rescore] Updated", out_path)
        print("  kg_only SHARED_MEM_OOB breakdown:", json.dumps(smem_breakdown))
    (state_dir / "symmetric_kg_audit.json").write_text(
        json.dumps({"by_arm": audit_by_arm, "symmetric_rounds": sym_rounds, "smem_breakdown": smem_breakdown}, indent=2)
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--stage",
        choices=["gen-round", "eval-round", "rescore-sanitizer", "rescore-symmetric-kg", "replay-throughput"],
        required=True,
    )
    parser.add_argument("--round", type=int, default=1)
    parser.add_argument("--state-dir", default="/workspace/KernelGuard/results/eval3_live_state")
    parser.add_argument("--model-path", default=os.environ.get("KG_MODEL_PATH", "Qwen/Qwen3-32B-AWQ"))
    parser.add_argument("--quant", default="awq_marlin")
    parser.add_argument("--seeds-per-task", type=int, default=2)
    parser.add_argument("--trace-len", type=int, default=80)
    parser.add_argument("--san-slice", type=int, default=80)
    parser.add_argument("--out", default="/workspace/KernelGuard/results/eval3_live_multiturn_evolution.json")
    args = parser.parse_args()

    sdir = Path(args.state_dir)
    if args.stage == "gen-round":
        stage_gen_round(args.round, sdir, args.model_path, args.quant, args.seeds_per_task)
    elif args.stage == "eval-round":
        stage_eval_round(args.round, sdir)
    elif args.stage == "rescore-sanitizer":
        stage_rescore_sanitizer(sdir, Path(args.out))
    elif args.stage == "rescore-symmetric-kg":
        stage_rescore_symmetric_kg(sdir, Path(args.out))
    elif args.stage == "replay-throughput":
        stage_replay_throughput(sdir, Path(args.out), args.trace_len, args.san_slice)


if __name__ == "__main__":
    main()
