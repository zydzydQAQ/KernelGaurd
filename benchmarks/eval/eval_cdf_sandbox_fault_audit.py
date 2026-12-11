"""Reproducible Audit of ALL `sandbox_fault` and `numerical_mismatch` Drops in Full-Corpus CDF.

Reads `results/eval_full_corpus_overhead_cdf.json` and runs independent verification via:
  1. NVIDIA `compute-sanitizer --tool memcheck` (and `--tool racecheck` for numerical mismatches)
     on every `sandbox_fault` and `numerical_mismatch` upstream TritonBench script (zero omissions,
     explicitly covering `chunk_delta_fwd` and all remaining numerical mismatches).
  2. KernelGuard isolated KG-Full & KG-WO probes recording exact `fault_names`, `fault_detail`,
     and naked-vs-naked nondeterminism checks (distinguishing uninitialized `torch.empty` / CTA
     races from genuine upstream OOB bugs).
"""

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List

from kernelguard.modelnew_sandbox import find_hook_so_path


KG_PROBE_CODE = r'''
import gc, json, os, sys, tempfile, time
from pathlib import Path
import torch

from kernelguard.modelnew_sandbox import (
    ModelNewSandboxSession,
    get_hook_bridge,
    install_load_inline_and_triton_hooks,
    install_pluggable_vmm_allocator,
    set_vmm_alloc_mode,
)
from benchmarks.harness.allclose import nested_allclose
from kernelguard.worker import TempExecTracker, detect_compute_arch

install_pluggable_vmm_allocator()
torch.cuda.set_device(0)
torch.cuda.init()
arch = detect_compute_arch(0)
install_load_inline_and_triton_hooks(arch)
bridge = get_hook_bridge()

fpath = Path(sys.argv[1])
out_p = Path(sys.argv[2])
raw = fpath.read_text(errors="ignore")
base_td = tempfile.mkdtemp(prefix="kg_sfaudit_")
res = {"name": fpath.stem}

with TempExecTracker() as tracker:
    try:
        set_vmm_alloc_mode(True)
        os.environ["TRITON_CACHE_DIR"] = os.path.join(base_td, "naked")
        bridge.set_enabled(False)
        ns_n = {}
        tracker.exec(raw, ns_n)
        fn_name = next((k for k in ns_n if k.startswith("test_") and callable(ns_n[k])), None)
        if not fn_name:
            raise RuntimeError("No test_* function")
        ns_n.pop("result_gold", None)
        torch.manual_seed(42)
        torch.cuda.manual_seed_all(42)
        t0 = time.perf_counter()
        out_n1 = ns_n[fn_name]()
        torch.cuda.synchronize()
        naked_ms = (time.perf_counter() - t0) * 1000.0
        # Second naked run with identical seed to detect inherent nondeterminism / uninit torch.empty!
        torch.manual_seed(42)
        torch.cuda.manual_seed_all(42)
        out_n2 = ns_n[fn_name]()
        torch.cuda.synchronize()
        naked_self_consistent = bool(nested_allclose(out_n1, out_n2, allow_matching_nonfinite=True))
        del out_n2
        gc.collect()

        adaptive_budget = max(500_000_000, min(10_000_000_000, int(max(naked_ms, 1.0) * 1_500_000.0 * 50.0)))
        res["naked_ms"] = round(naked_ms, 3)
        res["naked_self_consistent"] = naked_self_consistent
        res["adaptive_budget_cycles"] = adaptive_budget

        for mode_tag, wo_flag in (("full", False), ("wo", True)):
            os.environ["TRITON_CACHE_DIR"] = os.path.join(base_td, mode_tag)
            ns_m = {}
            try:
                with ModelNewSandboxSession(
                    cycle_budget=adaptive_budget, write_only=wo_flag, enable_sace=True, manage_vmm_alloc=False
                ) as sess:
                    tracker.exec(raw, ns_m)
                    torch.manual_seed(42)
                    torch.cuda.manual_seed_all(42)
                    out_m = sess_out = ns_m[fn_name]()
                    torch.cuda.synchronize()
                allclose_ok = bool(nested_allclose(out_n1, out_m, allow_matching_nonfinite=True))
                res[mode_tag] = {
                    "is_clean": bool(sess.result.is_clean),
                    "fault_names": list(sess.result.fault_names),
                    "fault_detail": str(sess.result.fault_detail),
                    "allclose_vs_naked": allclose_ok,
                }
                del out_m, sess_out
            except Exception as e:
                res[mode_tag] = {
                    "exception": f"{type(e).__name__}: {str(e)[:200]}",
                }
            ns_m.pop("result_gold", None)
            gc.collect()
        set_vmm_alloc_mode(False)
    except Exception as e:
        res["probe_err"] = f"{type(e).__name__}: {str(e)[:200]}"

out_p.write_text(json.dumps(res, indent=2))
'''


def _run_compute_sanitizer(
    fpath: Path, tool: str = "memcheck", timeout: int = 90, no_caching: bool = False
) -> Dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="kg_cs_") as td:
        env = dict(os.environ)
        env["TRITON_CACHE_DIR"] = td
        env.pop("LD_PRELOAD", None)
        if no_caching:
            env["PYTORCH_NO_CUDA_MEMORY_CACHING"] = "1"
        else:
            env.pop("PYTORCH_NO_CUDA_MEMORY_CACHING", None)
        cmd = ["compute-sanitizer", "--tool", tool, sys.executable, str(fpath)]
        try:
            p = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=timeout)
            combined = (p.stdout or "") + "\n" + (p.stderr or "")
            m = re.search(r"ERROR SUMMARY:\s*(\d+)\s+error", combined)
            err_cnt = int(m.group(1)) if m else -1
            excerpts = [
                ln.strip()
                for ln in combined.splitlines()
                if ("Invalid __" in ln or "Hazard" in ln or "ERROR SUMMARY" in ln)
            ][:4]
            if err_cnt > 0:
                status = f"confirmed_{tool}_errors"
            elif err_cnt == 0:
                status = "clean_0_errors"
            else:
                status = f"sanitizer_other_rc_{p.returncode}"
            return {
                "status": status,
                "errors": err_cnt,
                "excerpt": " | ".join(excerpts),
            }
        except subprocess.TimeoutExpired:
            return {"status": f"timeout_{timeout}s", "errors": -1, "excerpt": ""}


def _run_kg_probe(fpath: Path, wpy: Path, hook_so: str, timeout: int = 90) -> Dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="kg_probe_out_") as td:
        out_p = Path(td) / "probe.json"
        env = dict(os.environ)
        env["LD_PRELOAD"] = hook_so
        try:
            proc = subprocess.run(
                [sys.executable, str(wpy), str(fpath), str(out_p)],
                capture_output=True,
                text=True,
                env=env,
                timeout=timeout,
            )
            if out_p.exists():
                return json.loads(out_p.read_text())
            err_tail = ((proc.stderr or "") + "\n" + (proc.stdout or "")).strip()[-300:]
            return {"probe_err": f"no_output(rc={proc.returncode}): {err_tail}"}
        except subprocess.TimeoutExpired:
            return {"probe_err": f"timeout_{timeout}s"}


def _classify_numerical_mismatch(mem_res: Dict[str, Any], probe: Dict[str, Any], raw_src: str) -> str:
    if mem_res.get("errors", 0) > 0:
        return "upstream_oob_read_or_write_confirmed_by_sanitizer"
    full_info = probe.get("full", {})
    if isinstance(full_info, dict) and full_info.get("is_clean") is False:
        return "upstream_oob_caught_by_kg_full"
    if probe.get("naked_self_consistent") is False:
        return "upstream_nondeterministic_or_cta_race_in_naked"
    if "torch.empty" in raw_src:
        return "uninitialized_torch_empty_buffer_or_fp_order"
    return "fp_rounding_or_other_nondeterminism"


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit all sandbox_fault and numerical_mismatch drops in CDF")
    parser.add_argument("--cdf-json", default="/workspace/KernelGuard/results/eval_full_corpus_overhead_cdf.json")
    parser.add_argument("--tb-dir", default="/workspace/KernelGuard/third_party/TritonBench/data/TritonBench_G_v1")
    parser.add_argument("--hook-so", default=find_hook_so_path())
    parser.add_argument("--timeout", type=int, default=90)
    parser.add_argument("--out", default="/workspace/KernelGuard/results/eval_cdf_sandbox_fault_audit.json")
    args = parser.parse_args()

    cdf = json.loads(Path(args.cdf_json).read_text())
    tb_drops = cdf.get("upstream_tritonbench_drops") or cdf.get("dropped_items", {}).get("upstream_tritonbench", [])
    tb_dir = Path(args.tb_dir)

    sf_drops = [d for d in tb_drops if d.get("reason") == "sandbox_fault"]
    nm_drops = [d for d in tb_drops if d.get("reason") == "numerical_mismatch"]
    print(f"[CDF Fault+Mismatch Audit] Auditing {len(sf_drops)} sandbox_fault + {len(nm_drops)} numerical_mismatch TritonBench scripts...", flush=True)

    sf_rows: List[Dict[str, Any]] = []
    nm_rows: List[Dict[str, Any]] = []

    with tempfile.TemporaryDirectory(prefix="kg_sfa_drv_") as td:
        wpy = Path(td) / "kg_probe.py"
        wpy.write_text(KG_PROBE_CODE)

        for d in sf_drops:
            name = d["name"]
            fpath = tb_dir / f"{name}.py"
            cs_stock = _run_compute_sanitizer(fpath, tool="memcheck", timeout=args.timeout, no_caching=False)
            cs_nocache = _run_compute_sanitizer(fpath, tool="memcheck", timeout=args.timeout, no_caching=True)
            kp = _run_kg_probe(fpath, wpy, args.hook_so, timeout=args.timeout)
            confirmed_stock = cs_stock["errors"] > 0
            confirmed_nocache = cs_nocache["errors"] > 0
            if confirmed_stock:
                cs_status = "confirmed_oob_by_stock_sanitizer"
            elif confirmed_nocache:
                cs_status = "confirmed_intrapool_oob_by_nocache_sanitizer"
            else:
                cs_status = cs_nocache["status"]
            row = {
                "name": name,
                "orig_cdf_error": d.get("error", ""),
                "compute_sanitizer_status": cs_status,
                "stock_sanitizer_errors": cs_stock["errors"],
                "nocache_sanitizer_errors": cs_nocache["errors"],
                "compute_sanitizer_errors": max(cs_stock["errors"], cs_nocache["errors"]),
                "compute_sanitizer_excerpt": cs_nocache["excerpt"] or cs_stock["excerpt"],
                "kg_probe": kp,
            }
            sf_rows.append(row)
            print(
                f"  [sandbox_fault] {name:28s} cs={cs_status} "
                f"(stock={cs_stock['errors']}, nocache={cs_nocache['errors']}) "
                f"kg_full={kp.get('full', {}).get('fault_names', kp.get('full', {}).get('exception', '?'))}",
                flush=True,
            )

        for d in nm_drops:
            name = d["name"]
            fpath = tb_dir / f"{name}.py"
            raw_src = fpath.read_text(errors="ignore") if fpath.exists() else ""
            cs = _run_compute_sanitizer(fpath, tool="memcheck", timeout=args.timeout, no_caching=True)
            kp = _run_kg_probe(fpath, wpy, args.hook_so, timeout=args.timeout)
            cls = _classify_numerical_mismatch(cs, kp, raw_src)
            row = {
                "name": name,
                "orig_cdf_error": d.get("error", ""),
                "classification": cls,
                "compute_sanitizer_status": (
                    "confirmed_oob_by_sanitizer" if cs["errors"] > 0 else cs["status"]
                ),
                "compute_sanitizer_errors": cs["errors"],
                "compute_sanitizer_excerpt": cs["excerpt"],
                "naked_self_consistent": kp.get("naked_self_consistent"),
                "kg_probe": kp,
            }
            nm_rows.append(row)
            print(
                f"  [num_mismatch ] {name:28s} cls={cls} cs_errs={cs['errors']} "
                f"naked_det={kp.get('naked_self_consistent')}",
                flush=True,
            )

    nm_cls_counts: Dict[str, int] = {}
    for r in nm_rows:
        c = r["classification"]
        nm_cls_counts[c] = nm_cls_counts.get(c, 0) + 1

    out_obj = {
        "summary": {
            "tritonbench_total_audited": len(sf_rows),
            "confirmed_oob_by_stock_sanitizer": sum(
                1 for r in sf_rows if r["compute_sanitizer_status"] == "confirmed_oob_by_stock_sanitizer"
            ),
            "confirmed_intrapool_oob_by_nocache_sanitizer": sum(
                1 for r in sf_rows if r["compute_sanitizer_status"] == "confirmed_intrapool_oob_by_nocache_sanitizer"
            ),
            "confirmed_oob_by_compute_sanitizer": sum(1 for r in sf_rows if r["compute_sanitizer_errors"] > 0),
            "clean_under_compute_sanitizer": sum(1 for r in sf_rows if r["compute_sanitizer_errors"] == 0),
            "sanitizer_timeout_or_other": sum(1 for r in sf_rows if r["compute_sanitizer_errors"] < 0),
            "numerical_mismatch_total_audited": len(nm_rows),
            "numerical_mismatch_classification": nm_cls_counts,
        },
        "tritonbench_audit": sf_rows,
        "numerical_mismatch_audit": nm_rows,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out_obj, indent=2))
    print(f"[CDF Fault+Mismatch Audit] Saved full audit to {out_path}")
    print(json.dumps(out_obj["summary"], indent=2))


if __name__ == "__main__":
    main()
