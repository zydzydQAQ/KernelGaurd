"""Clean idle-40GB A100 re-audit for records affected by earlier co-resident/2-worker Canary OOM."""

import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from benchmarks.eval.eval3_modelnew_multiturn import select_30_kernelbench_tasks
from benchmarks.motivation.exp_m1_full_scale_a100 import _classify_eval
from kernelguard.worker import run_worker_subcommand

LARGE_6G_TASKS = {
    "level1/19_ReLU",
    "level1/20_LeakyReLU",
    "level1/21_Sigmoid",
    "level1/22_Tanh",
    "level1/23_Softmax",
    "level1/24_LogSoftmax",
    "level1/25_Swish",
    "level1/26_GELU_",
    "level1/27_SELU_",
    "level1/28_HardSigmoid",
    "level1/29_Softplus",
    "level1/30_Softsign",
    "level1/31_ELU",
    "level1/32_HardTanh",
    "level1/88_MinGPTNewGelu",
    "level1/9_Tall_skinny_matrix_multiplication_",
}


def run_single_oracle(td: Path, code: str, bench: str, tpath: str, bdir: str, tag: str) -> dict:
    jj = td / f"j_{tag}.json"
    rj = td / f"r_{tag}.json"
    jj.write_text(json.dumps({"code": code, "benchmark": bench, "task_path": tpath, "build_dir": bdir}))
    try:
        run_worker_subcommand(
            "canary-eval",
            [str(jj), str(rj)],
            preload_hook=False,
            extra_env={
                "TRITON_CACHE_DIR": str(td / f"tc_{tag}"),
                "TORCH_CUDA_ARCH_LIST": "8.0",
            },
            timeout=90,
        )
        if rj.exists():
            d = json.loads(rj.read_text())
            d["timeout"] = False
            return d
        return {"compiled": True, "sticky_error": True, "timeout": False, "error": "Worker crashed"}
    except subprocess.TimeoutExpired:
        return {"compiled": True, "timeout": True, "sticky_error": False, "error": "Timeout"}


def reaudit_wild_jsonl(work_dir: Path, build_cache: Path, model_tag: str, only_6g: bool):
    cand_f = work_dir / f"candidates_{model_tag}.jsonl"
    eval_f = work_dir / f"eval_{model_tag}.jsonl"
    if not cand_f.exists() or not eval_f.exists():
        return
    code_map = {}
    for ln in cand_f.read_text().splitlines():
        if ln.strip():
            r = json.loads(ln)
            code_map[(r["task_id"], int(r["round"]), int(r["sample_idx"]))] = r.get("code") or ""

    recs = [json.loads(ln) for ln in eval_f.read_text().splitlines() if ln.strip()]
    changed = 0
    with tempfile.TemporaryDirectory(prefix="kg_reaudit_") as td_s:
        td = Path(td_s)
        for idx, r in enumerate(recs):
            if r["cls"] != "fatal_sticky_error":
                continue
            if "SIGSEGV" in (r.get("error") or ""):
                continue
            if only_6g and r["task_id"] not in LARGE_6G_TASKS:
                continue
            code = code_map.get((r["task_id"], int(r["round"]), int(r["sample_idx"])), "")
            if not code:
                continue
            h = hashlib.md5(code.encode("utf-8", errors="ignore")).hexdigest()[:16]
            bdir = str(build_cache / model_tag / f"ext_{h}")
            ev = run_single_oracle(td, code, r["benchmark"], r["task_path"], bdir, f"{model_tag}_{idx}")
            new_cls = _classify_eval(ev)
            if new_cls != r["cls"]:
                changed += 1
            recs[idx] = {
                "model": r["model"],
                "lang": r["lang"],
                "benchmark": r["benchmark"],
                "task_id": r["task_id"],
                "task_path": r["task_path"],
                "round": r["round"],
                "sample_idx": r["sample_idx"],
                "cls": new_cls,
                **ev,
            }
    tmp_f = eval_f.with_suffix(".jsonl.tmp")
    with tmp_f.open("w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    tmp_f.replace(eval_f)
    print(f"[Idle Re-Audit {model_tag}] Updated {changed} former OOM-artifact records -> true classification!")


def reaudit_multiturn_state(state_dir: Path, out_json: Path, build_cache: Path, model_name: str, kb_dir: Path):
    st_f = state_dir / "state.json"
    if not st_f.exists() or not out_json.exists():
        return
    st = json.loads(st_f.read_text())
    out_d = json.loads(out_json.read_text())
    task_map = {t["task_id"]: t["path"] for t in select_30_kernelbench_tasks(kb_dir)}
    with tempfile.TemporaryDirectory(prefix="kg_mt_reaudit_") as td_s:
        td = Path(td_s)
        fixed_any = False
        for arm in ("kg_feedback", "subproc_feedback"):
            for tid, tr in st["arms"].get(arm, {}).items():
                if tr.get("arm_believes_passed") and not tr.get("oracle_verified"):
                    code = tr.get("last_code") or ""
                    h = hashlib.md5(code.encode("utf-8", errors="ignore")).hexdigest()[:16]
                    bdir = str(build_cache / f"eval3_{model_name}" / f"ext_{h}")
                    tpath = task_map.get(tr["task_id"])
                    if not tpath:
                        continue
                    orc = run_single_oracle(td, code, "KernelBench", tpath, bdir, f"mt_{arm}_{h}")
                    orc_ok = bool(
                        orc.get("compiled")
                        and orc.get("has_custom_kernel") is not False
                        and not orc.get("timeout")
                        and not orc.get("sticky_error")
                        and not orc.get("canary_corrupted")
                        and orc.get("aligned_allclose") is True
                        and orc.get("prime_allclose") is not False
                    )
                    print(f"[Idle MT Re-Audit {model_name} {arm}] {tid}: orc_ok={orc_ok} err={orc.get('error','')[:80]}")
                    if orc_ok:
                        tr["oracle_verified"] = True
                        fixed_any = True
        if fixed_any:
            tot = len(st["arms"]["kg_feedback"])
            kg_ok = sum(1 for x in st["arms"]["kg_feedback"].values() if x["oracle_verified"])
            kg_fs = sum(1 for x in st["arms"]["kg_feedback"].values() if x["arm_believes_passed"] and not x["oracle_verified"])
            sub_ok = sum(1 for x in st["arms"]["subproc_feedback"].values() if x["oracle_verified"])
            sub_fs = sum(1 for x in st["arms"]["subproc_feedback"].values() if x["arm_believes_passed"] and not x["oracle_verified"])
            if st["round_summaries"]:
                st["round_summaries"][-1]["kg_verified_pass"] = kg_ok
                st["round_summaries"][-1]["kg_pass_rate_pct"] = round(100.0 * kg_ok / max(tot, 1), 2)
                st["round_summaries"][-1]["kg_false_safe"] = kg_fs
                st["round_summaries"][-1]["subproc_verified_pass"] = sub_ok
                st["round_summaries"][-1]["subproc_pass_rate_pct"] = round(100.0 * sub_ok / max(tot, 1), 2)
                st["round_summaries"][-1]["subproc_false_safe"] = sub_fs
                if "live_multiturn_evolution" in out_d:
                    out_d["live_multiturn_evolution"]["rounds"] = st["round_summaries"]
                else:
                    out_d["rounds"] = st["round_summaries"]
            st_f.write_text(json.dumps(st, indent=2))
            out_json.write_text(json.dumps(out_d, indent=2))


def main():
    repo = Path("/workspace/KernelGuard")
    work_dir = repo / "results/wild_scale"
    bcache = Path("/tmp/kg_phase_d_builds")
    kb_dir = repo / "third_party/KernelBench/KernelBench"
    reaudit_wild_jsonl(work_dir, bcache, "Kevin-32B-NF4-CUDA", only_6g=False)
    reaudit_wild_jsonl(work_dir, bcache, "Qwen3-32B-AWQ-CUDA", only_6g=True)
    reaudit_multiturn_state(repo / "results/eval3_kernelllm_state", repo / "results/eval3_kernelllm_triton_multiturn.json", bcache, "KernelLLM-8B", kb_dir)
    reaudit_multiturn_state(repo / "results/eval3_kevin_state", repo / "results/eval3_kevin_multiturn.json", bcache, "Kevin-32B-NF4", kb_dir)


if __name__ == "__main__":
    main()
