"""Pillar 4a (Phase F): 5-Round Live Multi-Turn Evolution on Real KernelBench Tasks (Kevin-32B CUDA & KernelLLM Triton).

Evaluates 5-round iterative repair on 30 challenging real `KernelBench` L1-L2 tasks (x 2 seeds = 60 trajectories? Or 30 trajectories = 30 tasks x 1 seed) comparing:
  - Arm 1 (`kg_feedback`): Evaluates `ModelNew` inside `ModelNewSandboxSession` (`LD_PRELOAD=libkernelguard_hook.so`
    + VMM Pluggable Allocator) in a SINGLE persistent CUDA Context, returning actionable structured fault telemetry!
  - Arm 2 (`subproc_feedback`): Evaluates `ModelNew` via standard isolated subprocess (`torch.allclose` only,
    opaque crash text, blind to silent intra-pool Canary OOB!).
  - Independent Ground-Truth Oracle: Magic Canaries (`0x5A5A5A5A`) + aligned & prime-perturbed dynamic shapes + `allclose`!
"""

import argparse
import gc
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from benchmarks.motivation.exp_m1_full_scale_a100 import (
    KERNELBENCH_CUDA_PROMPT_TMPL,
    KERNELLLM_OFFICIAL_TEMPLATE,
    _precompile_cuda_one,
    extract_python_code,
    load_kernelbench_tasks,
)
from kernelguard.modelnew_sandbox import find_hook_so_path
from kernelguard.worker import build_worker_env, run_worker_subcommand

# Representative 30 challenging KernelBench L1 + L2 tasks (gemm, conv, norm, activation, reduction, fused ops)
def select_30_kernelbench_tasks(kb_dir: Path) -> List[Dict[str, Any]]:
    l1 = load_kernelbench_tasks(kb_dir, ["level1"])
    l2 = load_kernelbench_tasks(kb_dir, ["level2"])
    # Pick 18 diverse L1 + 12 diverse L2 deterministically (stride across sorted corpus)
    sel_l1 = [l1[i] for i in np.linspace(0, len(l1) - 1, 18, dtype=int)] if len(l1) >= 18 else l1
    sel_l2 = [l2[i] for i in np.linspace(0, len(l2) - 1, 12, dtype=int)] if len(l2) >= 12 else l2
    return sel_l1 + sel_l2


def stage_gen_round(args):
    sdir = Path(args.state_dir)
    sdir.mkdir(parents=True, exist_ok=True)
    r = args.round
    if r == 1 and (sdir / "round1_shared.json").exists():
        print(f"[Phase F Gen R1] Reusing {sdir / 'round1_shared.json'}")
        return
    if r > 1 and (sdir / f"round{r}_gen.json").exists():
        print(f"[Phase F Gen R{r}] Reusing {sdir / f'round{r}_gen.json'}")
        return

    tasks = select_30_kernelbench_tasks(Path(args.kb_dir))
    task_map = {t["task_id"]: t for t in tasks}

    if args.api_base:
        import concurrent.futures
        import urllib.request
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)

        def _gen_batch(prompts_list: List[str], n_samples: int, temp: float, max_toks: int, seed_val: int):
            def _one(p_str: str) -> List[str]:
                is_prefill_py = p_str.endswith("```python\n")
                eff_max = min(max_toks, 2100) if is_prefill_py else max_toks
                body = {
                    "model": args.model_path,
                    "prompt": p_str,
                    "n": n_samples,
                    "temperature": temp,
                    "top_p": 0.95,
                    "max_tokens": eff_max,
                    "seed": seed_val,
                }
                if is_prefill_py:
                    body["stop"] = ["\n```"]
                payload = json.dumps(body).encode("utf-8")
                req = urllib.request.Request(
                    f"{args.api_base.rstrip('/')}/completions",
                    data=payload,
                    headers={"Content-Type": "application/json"},
                )
                opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
                with opener.open(req, timeout=1800) as resp:
                    rj = json.loads(resp.read().decode("utf-8"))
                outs = []
                for ch in rj["choices"]:
                    txt = ch["text"]
                    if is_prefill_py:
                        txt = "```python\n" + txt + "\n```"
                    outs.append(txt)
                return outs

            with concurrent.futures.ThreadPoolExecutor(max_workers=16) as pool:
                return list(pool.map(_one, prompts_list))
    else:
        from vllm import LLM, SamplingParams
        is_kevin = "kevin" in args.model_name.lower()
        llm_kwargs = dict(
            model=args.model_path,
            tensor_parallel_size=1,
            gpu_memory_utilization=args.gpu_mem_util,
            max_model_len=12288 if is_kevin else 10240,
            enforce_eager=True,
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

        print(f"[Phase F Gen R{r}] Loading {args.model_name} ({args.lang}, quant={args.quant})...")
        llm = LLM(**llm_kwargs)
        tokenizer = llm.get_tokenizer()

        def _gen_batch(prompts_list: List[str], n_samples: int, temp: float, max_toks: int, seed_val: int):
            sp = SamplingParams(n=n_samples, temperature=temp, top_p=0.95, max_tokens=max_toks, seed=seed_val)
            outs = llm.generate(prompts_list, sp)
            return [[c.text for c in o.outputs] for o in outs]

    is_kevin_model = "kevin" in args.model_name.lower()
    eff_max_tokens = int(args.max_tokens)

    def fmt_prompt(user_msg: str, raw_template: bool = False) -> str:
        if raw_template:
            return user_msg
        sys_msg = "You are an expert GPU kernel engineer. Output ONLY a single valid Python code block defining `class ModelNew(nn.Module)`."
        if is_kevin_model:
            sys_msg += " Keep your <think>...</think> reasoning concise (under 400 words) so the full Python code block is never truncated."
        msgs = [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": user_msg},
        ]
        if hasattr(tokenizer, "apply_chat_template"):
            try:
                s = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
            except TypeError:
                s = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            return s
        return user_msg

    if r == 1:
        prompts, meta = [], []
        for t in tasks:
            if args.lang == "triton" and args.use_kernelllm_template:
                p = KERNELLLM_OFFICIAL_TEMPLATE.format(code=t["ref_code"][:4200])
            elif args.lang == "cuda":
                base_u = KERNELBENCH_CUDA_PROMPT_TMPL.format(code=t["ref_code"][:4200])
                if is_kevin_model:
                    base_u += "\nKeep your <think>...</think> reasoning under 400 words so the Python code block is complete."
                p = fmt_prompt(base_u)
            else:
                p = fmt_prompt(f"Optimize `Model` with `@triton.jit` kernels into `class ModelNew(nn.Module)`:\n```python\n{t['ref_code'][:4200]}\n```")
            prompts.append(p)
            meta.append(t["task_id"])

        texts_batch = _gen_batch(prompts, args.seeds, 0.7, eff_max_tokens, 3030)
        recs = []
        for tid, comp_list in zip(meta, texts_batch):
            for s_idx, txt in enumerate(comp_list):
                recs.append({
                    "task_id": tid,
                    "seed": s_idx,
                    "code": extract_python_code(txt),
                })
        (sdir / "round1_shared.json").write_text(json.dumps({"round": 1, "records": recs}, indent=2))
        print(f"[Phase F Gen R1] Generated {len(recs)} initial candidates for {args.model_name}")
        return

    state = json.loads((sdir / "state.json").read_text())
    prompts, meta = [], []
    for arm in ("kg_feedback", "subproc_feedback"):
        for tid, tr in state["arms"][arm].items():
            if tr["arm_believes_passed"]:
                continue
            t = task_map[tr["task_id"]]
            prev = (tr["last_code"] or "# (no valid code extracted)")[:2500]
            fb = tr["last_feedback"]
            umsg = (
                f"Round {r}/5 repair of `class ModelNew(nn.Module)` ({args.lang.upper()}).\n"
                f"Reference PyTorch `Model`:\n```python\n{t['ref_code'][:2200]}\n```\n\n"
                f"Your previous `ModelNew`:\n```python\n{prev}\n```\n\n"
                f"Execution feedback:\n{fb}\n\n"
                f"Keep any <think>...</think> reasoning brief (<350 words), fix ALL safety, boundary, alignment, shared-memory, and numerical bugs, and output ONLY the complete corrected Python ```python ... ``` block."
            )
            if args.use_kernelllm_template:
                p = f"<|begin_of_text|>{umsg}\n```python\n"
            else:
                p = fmt_prompt(umsg)
            prompts.append(p)
            meta.append({"arm": arm, "traj_id": tid, "task_id": tr["task_id"], "seed": tr["seed"]})

    if not prompts:
        (sdir / f"round{r}_gen.json").write_text(json.dumps({"round": r, "records": []}))
        return

    texts_batch = _gen_batch(prompts, 1, 0.5, eff_max_tokens, 3030 + r * 31)
    recs = []
    for m, comp_list in zip(meta, texts_batch):
        recs.append({**m, "code": extract_python_code(comp_list[0])})
    (sdir / f"round{r}_gen.json").write_text(json.dumps({"round": r, "records": recs}, indent=2))
    print(f"[Phase F Gen R{r}] Generated {len(recs)} refinements for {args.model_name}")


def stage_eval_round(args):
    sdir = Path(args.state_dir)
    r = args.round
    tasks = select_30_kernelbench_tasks(Path(args.kb_dir))
    task_map = {t["task_id"]: t for t in tasks}

    state_f = sdir / "state.json"
    if r == 1:
        r1 = json.loads((sdir / "round1_shared.json").read_text())
        state = {"round_summaries": [], "arms": {"kg_feedback": {}, "subproc_feedback": {}}}
        items_kg, items_sub = [], []
        for rec in r1["records"]:
            tid = f"{rec['task_id']}#s{rec['seed']}"
            for arm in ("kg_feedback", "subproc_feedback"):
                state["arms"][arm][tid] = {
                    "task_id": rec["task_id"],
                    "seed": rec["seed"],
                    "arm_believes_passed": False,
                    "oracle_verified": False,
                    "last_code": rec["code"],
                    "last_feedback": "",
                }
            items_kg.append({"traj_id": tid, "task_id": rec["task_id"], "code": rec["code"]})
            items_sub.append({"traj_id": tid, "task_id": rec["task_id"], "code": rec["code"]})
    else:
        state = json.loads(state_f.read_text())
        rg = json.loads((sdir / f"round{r}_gen.json").read_text())
        items_kg = [x for x in rg["records"] if x["arm"] == "kg_feedback"]
        items_sub = [x for x in rg["records"] if x["arm"] == "subproc_feedback"]

    with tempfile.TemporaryDirectory(prefix="kg_pf_") as td:
        # Parallel pre-compilation for CUDA extensions on tmpfs (shared between KG & Oracle!)
        # Timed separately (`precompile_wall_s`) so precompilation never contaminates GPU eval speedup.
        import concurrent.futures
        import hashlib
        bcache_root = Path(args.build_cache_dir) / f"eval3_{args.model_name}"
        bcache_root.mkdir(parents=True, exist_ok=True)
        precomp_failed: Dict[str, str] = {}
        precompile_wall_s = 0.0
        if args.lang == "cuda":
            uniq_codes: Dict[str, Dict[str, Any]] = {}
            for it in (items_kg + items_sub):
                c = it.get("code") or ""
                if "load_inline" in c:
                    h = hashlib.md5(c.encode("utf-8", errors="ignore")).hexdigest()[:16]
                    uniq_codes[h] = {"code": c, "task_path": task_map[it["task_id"]]["path"]}
            if uniq_codes:
                t_pc0 = time.perf_counter()
                with concurrent.futures.ThreadPoolExecutor(max_workers=16) as pool:
                    futs = {pool.submit(_precompile_cuda_one, rec_pc, bcache_root): h for h, rec_pc in uniq_codes.items()}
                    for fut in concurrent.futures.as_completed(futs):
                        h = futs[fut]
                        _, ok, err_s = fut.result()
                        if not ok and err_s and err_s != "no_load_inline":
                            precomp_failed[h] = err_s
                precompile_wall_s = time.perf_counter() - t_pc0

        def _bdir_for_code(code: Optional[str], fallback_tag: str) -> str:
            if code and "load_inline" in code:
                h = hashlib.md5(code.encode("utf-8", errors="ignore")).hexdigest()[:16]
                return str(bcache_root / f"ext_{h}")
            return os.path.join(td, f"ob_{fallback_tag}")

        def run_oracle(code: Optional[str], tpath: str, idx_tag: str) -> Dict[str, Any]:
            if not code:
                return {"compiled": False, "error": "no_code", "timeout": False}
            if "load_inline" in code:
                h = hashlib.md5(code.encode("utf-8", errors="ignore")).hexdigest()[:16]
                if h in precomp_failed:
                    return {"compiled": False, "error": precomp_failed[h], "timeout": False}
            jj = Path(td) / f"oj_{idx_tag}.json"
            rj = Path(td) / f"or_{idx_tag}.json"
            jj.write_text(json.dumps({
                "code": code, "benchmark": "KernelBench", "task_path": tpath,
                "build_dir": _bdir_for_code(code, idx_tag),
            }))
            try:
                run_worker_subcommand(
                    "canary-eval",
                    [str(jj), str(rj)],
                    hook_so=args.hook_so,
                    preload_hook=False,
                    extra_env={"TRITON_CACHE_DIR": os.path.join(td, f"otc_{idx_tag}")},
                    timeout=90,
                )
                if rj.exists():
                    d = json.loads(rj.read_text())
                    d["timeout"] = False
                    return d
                return {"compiled": True, "sticky_error": True, "timeout": False, "error": "Worker crashed"}
            except subprocess.TimeoutExpired:
                return {"compiled": True, "timeout": True, "sticky_error": False, "error": "Timeout"}

        # 1. Evaluate ALL KG-arm candidates in ONE persistent CUDA Context under LD_PRELOAD!
        kg_jobs = []
        for idx, it in enumerate(items_kg):
            t = task_map[it["task_id"]]
            c = it.get("code")
            h = hashlib.md5((c or "").encode("utf-8", errors="ignore")).hexdigest()[:16]
            if c and "load_inline" in c and h in precomp_failed:
                continue
            kg_jobs.append({
                "traj_id": it["traj_id"],
                "code": c,
                "task_path": t["path"],
                "build_dir": _bdir_for_code(c, f"kg_{idx}"),
                "triton_cache": os.path.join(td, f"kgtc_{idx}"),
            })
        kg_map = {}
        for it in items_kg:
            c = it.get("code") or ""
            h = hashlib.md5(c.encode("utf-8", errors="ignore")).hexdigest()[:16]
            if "load_inline" in c and h in precomp_failed:
                kg_map[it["traj_id"]] = {"passed": False, "feedback": f"CUDA compilation error:\n{precomp_failed[h]}"}
        kg_eval_s = 0.0
        if kg_jobs:
            kj = Path(td) / "kg_jobs.json"
            kr = Path(td) / "kg_res.json"
            kj.write_text(json.dumps(kg_jobs))
            t_kg0 = time.perf_counter()
            run_worker_subcommand(
                "kg-round-eval",
                [str(kj), str(kr)],
                hook_so=args.hook_so,
                preload_hook=True,
                timeout=900,
            )
            kg_eval_s = time.perf_counter() - t_kg0
            if kr.exists():
                for x in json.loads(kr.read_text()):
                    kg_map[x["traj_id"]] = x

        t_orc0 = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.oracle_workers) as pool:
            orc_kg_list = list(pool.map(
                lambda pair: run_oracle(pair[1]["code"], task_map[pair[1]["task_id"]]["path"], f"kg_{pair[0]}"),
                enumerate(items_kg),
            ))
        kg_oracle_s = time.perf_counter() - t_orc0
        for it, orc in zip(items_kg, orc_kg_list):
            kres = kg_map.get(it["traj_id"], {"passed": False, "feedback": "Evaluation timed out."})
            orc_ok = bool(
                orc.get("compiled") and orc.get("has_custom_kernel") is True
                and not orc.get("timeout") and not orc.get("sticky_error")
                and not orc.get("canary_corrupted") and orc.get("aligned_allclose") is True
                and orc.get("prime_allclose") is not False
            )
            tr = state["arms"]["kg_feedback"][it["traj_id"]]
            tr["last_code"] = it["code"]
            tr["last_feedback"] = kres["feedback"]
            tr["arm_believes_passed"] = bool(kres.get("passed"))
            tr["oracle_verified"] = bool(kres.get("passed") and orc_ok)

        # 2. Evaluate Subproc-arm candidates (opaque crash feedback, no Canaries, SAME custom-kernel bypass check!)
        t_sub0 = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.oracle_workers) as pool:
            orc_sub_list = list(pool.map(
                lambda pair: run_oracle(pair[1]["code"], task_map[pair[1]["task_id"]]["path"], f"sub_{pair[0]}"),
                enumerate(items_sub),
            ))
        subproc_eval_s = time.perf_counter() - t_sub0
        for it, orc in zip(items_sub, orc_sub_list):
            if not orc.get("compiled"):
                b_pass, fb = False, f"Compilation/Load failed: {orc.get('error', '')[:200]}"
            elif orc.get("timeout"):
                b_pass, fb = False, "Subprocess killed: execution timed out."
            elif orc.get("sticky_error") or orc.get("runtime_error"):
                b_pass, fb = False, f"Subprocess runtime error: {orc.get('error', '')[:160]}"
            elif orc.get("has_custom_kernel") is not True:
                b_pass, fb = (
                    False,
                    "INVALID BYPASS: ModelNew.forward() executed 0 custom CUDA/Triton GPU kernel launches! "
                    "Do NOT fall back to standard PyTorch nn/aten operators.",
                )
            elif orc.get("aligned_allclose") is not True or orc.get("prime_allclose") is False:
                b_pass, fb = False, "Verification failed: output tensor mismatch."
            else:
                b_pass, fb = True, "PASS"

            orc_ok = bool(
                orc.get("compiled") and orc.get("has_custom_kernel") is True
                and not orc.get("timeout") and not orc.get("sticky_error")
                and not orc.get("canary_corrupted") and orc.get("aligned_allclose") is True
                and orc.get("prime_allclose") is not False
            )
            tr = state["arms"]["subproc_feedback"][it["traj_id"]]
            tr["last_code"] = it["code"]
            tr["last_feedback"] = fb
            tr["arm_believes_passed"] = b_pass
            tr["oracle_verified"] = orc_ok

    tot = len(state["arms"]["kg_feedback"])
    kg_ok = sum(1 for x in state["arms"]["kg_feedback"].values() if x["oracle_verified"])
    sub_ok = sum(1 for x in state["arms"]["subproc_feedback"].values() if x["oracle_verified"])
    kg_fs = sum(1 for x in state["arms"]["kg_feedback"].values() if x["arm_believes_passed"] and not x["oracle_verified"])
    sub_fs = sum(1 for x in state["arms"]["subproc_feedback"].values() if x["arm_believes_passed"] and not x["oracle_verified"])
    prev_kg_cum = sum(float(x.get("kg_round_eval_s", 0.0)) for x in state["round_summaries"])
    prev_sub_cum = sum(float(x.get("subproc_round_eval_s", 0.0)) for x in state["round_summaries"])
    kg_cum_s = prev_kg_cum + kg_eval_s
    sub_cum_s = prev_sub_cum + subproc_eval_s
    rs = {
        "round": r,
        "total_trajectories": tot,
        "kg_verified_pass": kg_ok,
        "kg_pass_rate_pct": round(100.0 * kg_ok / max(tot, 1), 2),
        "kg_false_safe": kg_fs,
        "subproc_verified_pass": sub_ok,
        "subproc_pass_rate_pct": round(100.0 * sub_ok / max(tot, 1), 2),
        "subproc_false_safe": sub_fs,
        "kg_round_eval_s": round(kg_eval_s, 3),
        "kg_oracle_scoring_s": round(kg_oracle_s, 3),
        "subproc_round_eval_s": round(subproc_eval_s, 3),
        "precompile_wall_s": round(precompile_wall_s, 3),
        "oracle_workers": int(args.oracle_workers),
        "concurrency_matched": int(args.oracle_workers) == 1,
        "kg_cum_eval_s": round(kg_cum_s, 3),
        "subproc_cum_eval_s": round(sub_cum_s, 3),
        "eval_wall_speedup_x": round(sub_cum_s / max(kg_cum_s, 1e-6), 2),
    }
    state["round_summaries"].append(rs)
    state_f.write_text(json.dumps(state, indent=2))
    if args.out:
        Path(args.out).write_text(json.dumps({
            "model": args.model_name,
            "lang": args.lang,
            "rounds": state["round_summaries"],
        }, indent=2))
    print(f"[Phase F {args.model_name} Round {r} Summary]", json.dumps(rs, indent=2))


def stage_rescore_sanitizer(args):
    """Symmetrically audit all passing ModelNew trajectories of BOTH arms with compute-sanitizer
    (memcheck + synccheck) to verify zero hidden memory/sync hazards on either arm."""
    import hashlib
    sdir = Path(args.state_dir)
    state = json.loads((sdir / "state.json").read_text())
    tasks = select_30_kernelbench_tasks(Path(args.kb_dir))
    task_map = {t["task_id"]: t for t in tasks}
    bcache_root = Path(args.build_cache_dir) / f"eval3_{args.model_name}"

    audit_by_arm: Dict[str, Any] = {}
    with tempfile.TemporaryDirectory(prefix="kg_pf_san_") as td:
        for arm in ("kg_feedback", "subproc_feedback"):
            trajs = state["arms"][arm]
            total = len(trajs)
            san_verified = 0
            san_mem_false_safe = 0
            fallback_cheat_false_pass = 0
            mem_fails = 0
            sync_fails = 0
            for tid, tr in sorted(trajs.items()):
                believed = bool(tr.get("arm_believes_passed"))
                canary_ok = bool(tr.get("oracle_verified"))
                if not believed and not canary_ok:
                    continue
                code = tr.get("last_code") or ""
                h = hashlib.md5(code.encode("utf-8", errors="ignore")).hexdigest()[:16]
                bdir = str(bcache_root / f"ext_{h}") if "load_inline" in code else os.path.join(td, f"ob_{arm}_{tid}")
                if "load_inline" in code:
                    bcache_root.mkdir(parents=True, exist_ok=True)
                    ed = bcache_root / f"ext_{h}"
                    if not (ed / "_BUILT_OK").exists() and not any(ed.glob("**/*.so")):
                        _precompile_cuda_one({"code": code, "task_path": task_map[tr["task_id"]]["path"]}, bcache_root)
                safe_tid = tid.replace("/", "_").replace("#", "_")
                jj = Path(td) / f"sj_{arm}_{safe_tid}.json"
                rj = Path(td) / f"sr_{arm}_{safe_tid}.json"
                jj.write_text(json.dumps({
                    "code": code,
                    "benchmark": "KernelBench",
                    "task_path": task_map[tr["task_id"]]["path"],
                    "build_dir": bdir,
                }))
                env = build_worker_env(
                    args.hook_so,
                    preload_hook=False,
                    extra_env={
                        "TRITON_CACHE_DIR": os.path.join(td, f"stc_{arm}_{safe_tid}"),
                        "PYTORCH_NO_CUDA_MEMORY_CACHING": "1",
                    },
                )
                mem_ok = True
                sync_ok = True
                for tool in ("memcheck", "synccheck"):
                    try:
                        pr = subprocess.run(
                            ["compute-sanitizer", "--tool", tool, sys.executable, "-m", "kernelguard.worker", "canary-eval", str(jj), str(rj)],
                            env=env, capture_output=True, text=True, timeout=120,
                        )
                        ok_t = (pr.returncode == 0 and "ERROR SUMMARY: 0 errors" in pr.stdout)
                    except subprocess.TimeoutExpired:
                        ok_t = False
                    if tool == "memcheck" and not ok_t:
                        mem_ok = False
                    if tool == "synccheck" and not ok_t:
                        sync_ok = False
                if not mem_ok:
                    mem_fails += 1
                if not sync_ok:
                    sync_fails += 1
                san_ok = bool(canary_ok and mem_ok and sync_ok)
                if san_ok:
                    san_verified += 1
                if believed and (not mem_ok or not sync_ok):
                    san_mem_false_safe += 1
                elif believed and not canary_ok:
                    # Passed compute-sanitizer cleanly (0 memcheck/synccheck violations),
                    # failed custom-kernel gate due to PyTorch built-in fallback cheating!
                    fallback_cheat_false_pass += 1
            audit_by_arm[arm] = {
                "total_trajectories": total,
                "arm_believes_passed": sum(1 for x in trajs.values() if x.get("arm_believes_passed")),
                "canary_oracle_verified": sum(1 for x in trajs.values() if x.get("oracle_verified")),
                "symmetric_sanitizer_verified": san_verified,
                "symmetric_sanitizer_pass_rate_pct": round(100.0 * san_verified / max(total, 1), 2),
                "symmetric_sanitizer_false_safe": san_mem_false_safe,
                "pytorch_fallback_cheat_false_pass": fallback_cheat_false_pass,
                "total_unverified_believed_passes": san_mem_false_safe + fallback_cheat_false_pass,
                "memcheck_violations": mem_fails,
                "synccheck_violations": sync_fails,
            }
            print(f"[Phase F {args.model_name} Symmetric Sanitizer — {arm}]", json.dumps(audit_by_arm[arm], indent=2), flush=True)

    (sdir / "symmetric_sanitizer_audit.json").write_text(json.dumps(audit_by_arm, indent=2))
    if args.out and Path(args.out).exists():
        rep = json.loads(Path(args.out).read_text())
        rep["symmetric_compute_sanitizer_oracle"] = audit_by_arm
        Path(args.out).write_text(json.dumps(rep, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["gen-round", "eval-round", "rescore-sanitizer"], required=True)
    parser.add_argument("--round", type=int, default=1)
    parser.add_argument("--state-dir", required=True)
    parser.add_argument("--build-cache-dir", default="/tmp/kg_phase_d_builds")
    parser.add_argument("--kb-dir", default="/workspace/KernelGuard/third_party/KernelBench/KernelBench")
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--quant", default="none")
    parser.add_argument("--lang", choices=["cuda", "triton"], required=True)
    parser.add_argument("--use-kernelllm-template", action="store_true")
    parser.add_argument("--seeds", type=int, default=1)
    parser.add_argument("--max-tokens", type=int, default=8192)
    parser.add_argument("--api-base", default="")
    parser.add_argument("--oracle-workers", type=int, default=1)
    parser.add_argument("--gpu-mem-util", type=float, default=0.88)
    parser.add_argument("--hook-so", default=find_hook_so_path())
    parser.add_argument("--out", default="")
    args = parser.parse_args()

    if args.stage == "gen-round":
        stage_gen_round(args)
    elif args.stage == "eval-round":
        stage_eval_round(args)
    else:
        stage_rescore_sanitizer(args)


if __name__ == "__main__":
    main()
