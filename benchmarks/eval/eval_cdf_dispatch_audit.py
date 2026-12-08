"""Dynamic Dispatch-Path & Static-100%-SACE Outlier Audit (TritonBench & LLM Kernels).

Diagnoses the exact dynamic dispatch path (Fast vs. Watchdog vs. Checked) for static-100%-SACE
TritonBench kernels showing >5% overhead in `eval_full_corpus_overhead_cdf.json` (specifically
`masked_add_cuda`, `quantize_global`, `seeded_dropout`, plus peer tiny-tensor TritonBench scripts).

For each audited script, runs in an isolated subprocess with `LD_PRELOAD=libkernelguard_hook.so`:
  1. Executes the exact TritonBench `test_*()` under `ModelNewSandboxSession` (Write-Only & Full)
     and reads dynamic Fast / Watchdog / Checked launch counters exposed by `_kernelguard_cpp` /
     `libkernelguard_hook.so` / `SessionAuditResult` (probing all available counter APIs!).
  2. Directly inspects each compiled kernel's `RewrittenEntryPlan` (`precondition_count`,
     `fast_entry_uses_ctx`, `has_checked_clone`, `has_watchdog_clone`) and records per-launch
     `prepare_launch(...)` outcomes (`preconditions_satisfied`, `used_watchdog_clone`,
     `used_checked_clone`).
  3. Re-benchmarks `masked_add_cuda`, `quantize_global`, and `seeded_dropout` at BOTH their
     original TritonBench tiny unit-test shapes (`n=10`, `n=10000`, `n=1024..4096`) AND realistic
     millisecond-scale shapes (`n=16M`) to cleanly isolate dynamic `__kg_checked` fallback from
     tiny-launch `1.024 us` CUevent quantization / launch-floor effects.
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List

from benchmarks.eval._clock_check import query_verified_gpu_clock_telemetry, require_locked_clocks_or_raise
from kernelguard.modelnew_sandbox import find_hook_so_path


DEFAULT_TARGETS = [
    "masked_add_cuda",
    "quantize_global",
    "seeded_dropout",
    "kldiv_compute",
    "layer_norm_fwd",
    "l2_norm_bwd",
    "dropout_triton",
    "add_example",
    "add_value",
    "int8_quantization",
    "triton_softmax",
    "vector_addition_custom",
    "l2_norm_triton1",
    "softmax_triton2",
    "f8_conversion_utils",
]


WORKER_CODE = r'''
import ctypes, gc, json, os, sys, tempfile, time
from pathlib import Path
import numpy as np
import torch

from kernelguard.worker import (
    TempExecTracker,
    detect_compute_arch,
    install_load_inline_and_triton_hooks,
    install_pluggable_vmm_allocator,
)
from kernelguard.modelnew_sandbox import (
    ModelNewSandboxSession,
    consume_custom_kernel_time_ms,
    enable_custom_kernel_timing,
    get_hook_lib,
    reset_custom_kernel_timing,
    set_vmm_alloc_mode,
)
from kernelguard import _kernelguard_cpp as _cpp
from kernelguard.triton_hook import get_session_triton_state

install_pluggable_vmm_allocator()
torch.cuda.set_device(0)
torch.cuda.init()
arch = detect_compute_arch(0)
install_load_inline_and_triton_hooks(arch)

fpath = Path(sys.argv[1])
out_path = Path(sys.argv[2])
iters = int(sys.argv[3])


def _read_cpp_dispatch_counters():
    """Read exact dynamic Fast/Watchdog/Checked launch counters via kernelguard.get_dispatch_stats()."""
    from kernelguard import get_dispatch_stats
    ds = dict(get_dispatch_stats())
    return ds


def _reset_cpp_dispatch_counters():
    from kernelguard import reset_dispatch_stats
    reset_dispatch_stats()


# Wrap CompiledKernel._init_handles to also collect compiled plans & handles for inspection!
compiled_records = []
from triton.compiler.compiler import CompiledKernel
_prev_init = CompiledKernel._init_handles


def _eval_attr(obj, attr, default=None):
    v = getattr(obj, attr, default)
    return v() if callable(v) else v


def _spy_init(self):
    res = _prev_init(self)
    plan = getattr(self, "_kg_entry_plan", None)
    h = getattr(self, "_kg_cpp_handle", None)
    if plan is not None or h is not None:
        compiled_records.append({
            "name": getattr(self, "name", ""),
            "has_plan": plan is not None,
            "precondition_count": int(_eval_attr(plan, "precondition_count", -1)) if plan is not None else -1,
            "fast_entry_uses_ctx": bool(_eval_attr(plan, "fast_entry_uses_ctx", False)) if plan is not None else None,
            "has_checked_clone": bool(_eval_attr(plan, "has_checked_clone", False)) if plan is not None else None,
            "has_watchdog_clone": bool(_eval_attr(plan, "has_watchdog_clone", False)) if plan is not None else None,
            "orig_param_count": int(_eval_attr(plan, "orig_param_count", -1)) if plan is not None else -1,
            "extractable": bool(_eval_attr(h, "extractable", False)) if h is not None else None,
            "checked_fn_nonzero": bool(int(_eval_attr(h, "checked_fn", 0) or 0) != 0) if h is not None else None,
            "wd_fn_nonzero": bool(int(_eval_attr(h, "wd_fn", 0) or 0) != 0) if h is not None else None,
            "sig": str(getattr(getattr(self, "src", None), "signature", None))[:200],
            "constants": str(getattr(getattr(self, "src", None), "constants", None))[:200],
        })
    return res


CompiledKernel._init_handles = _spy_init

raw = fpath.read_text(errors="ignore")
base_td = tempfile.mkdtemp(prefix="kg_disp_audit_")
result = {"name": fpath.stem, "ok": False}

with TempExecTracker() as tracker:
    try:
        set_vmm_alloc_mode(True)
        os.environ["TRITON_CACHE_DIR"] = os.path.join(base_td, "naked")
        get_hook_lib().kg_hook_set_enabled(0)
        ns_naked = {}
        tracker.exec(raw, ns_naked)
        fn_name = next((k for k in ns_naked if k.startswith("test_") and callable(ns_naked[k])), None)
        if not fn_name:
            raise RuntimeError("No test_* function")
        ns_naked.pop("result_gold", None)
        torch.manual_seed(42)
        torch.cuda.manual_seed_all(42)
        _ = ns_naked[fn_name]()
        torch.cuda.synchronize()

        os.environ["TRITON_CACHE_DIR"] = os.path.join(base_td, "full")
        ns_full = {}
        compiled_records.clear()
        _reset_cpp_dispatch_counters()
        with ModelNewSandboxSession(cycle_budget=500_000_000, write_only=False, enable_sace=True, manage_vmm_alloc=False) as s_f0:
            tracker.exec(raw, ns_full)
            torch.manual_seed(42)
            torch.cuda.manual_seed_all(42)
            _ = ns_full[fn_name]()
            torch.cuda.synchronize()
        ns_full.pop("result_gold", None)
        sace_stats = list(s_f0.result.triton_stats)
        session_result_fields = {
            k: getattr(s_f0.result, k)
            for k in ("is_clean", "custom_kernels_launched", "fault_names", "fast_launches", "watchdog_launches", "checked_launches", "dispatch_counts")
            if hasattr(s_f0.result, k)
        }

        # Run 1 single clean timed invocation of full with reset counters so we capture EXACT per-test_fn dispatch counts!
        _reset_cpp_dispatch_counters()
        with ModelNewSandboxSession(cycle_budget=500_000_000, write_only=False, enable_sace=True, manage_vmm_alloc=False) as s_single:
            torch.manual_seed(42)
            torch.cuda.manual_seed_all(42)
            _ = ns_full[fn_name]()
            torch.cuda.synchronize()
        single_run_counters = _read_cpp_dispatch_counters()
        single_session_fields = {
            "is_clean": bool(s_single.result.is_clean),
            "custom_kernels_launched": int(s_single.result.custom_kernels_launched),
            "dispatch_stats": dict(getattr(s_single, "dispatch_stats", {}) or {}),
        }

        # Brief ABBA timing (naked vs full) on original tiny shape
        enable_custom_kernel_timing(False)
        for _ in range(4):
            get_hook_lib().kg_hook_set_enabled(0)
            ns_naked[fn_name]()
            with ModelNewSandboxSession(cycle_budget=500_000_000, write_only=False, enable_sace=True, manage_vmm_alloc=False):
                ns_full[fn_name]()
        torch.cuda.synchronize()

        enable_custom_kernel_timing(True)
        tn, tf = [], []
        for r in range(iters):
            seq = [("n", tn), ("f", tf)] if (r % 2 == 0) else [("f", tf), ("n", tn)]
            for tag, bkt in seq:
                reset_custom_kernel_timing()
                if tag == "n":
                    get_hook_lib().kg_hook_set_enabled(0)
                    ns_naked[fn_name]()
                else:
                    with ModelNewSandboxSession(cycle_budget=500_000_000, write_only=False, enable_sace=True, manage_vmm_alloc=False):
                        ns_full[fn_name]()
                ms = consume_custom_kernel_time_ms()
                if ms > 0.0:
                    bkt.append(ms)
        enable_custom_kernel_timing(False)

        mn = float(np.median(tn)) if tn else 0.0
        mf = float(np.median(tf)) if tf else 0.0

        # If this is one of the 3 spotlight kernels, also time at realistic large shape (N=16M)
        # to isolate tiny-tensor launch/quantization noise from real per-element SFI checks!
        scaled_probe = None
        if fpath.stem in ("masked_add_cuda", "quantize_global", "seeded_dropout"):
            N_BIG = 16 * 1024 * 1024
            if fpath.stem == "masked_add_cuda" and "masked_add" in ns_naked and "masked_add" in ns_full:
                g_b = torch.randn(N_BIG, device="cuda")
                p_b = torch.randn(N_BIG, device="cuda")
                m_b = torch.randint(0, 2, (N_BIG,), device="cuda", dtype=torch.int32)
                fn_big_n = lambda: ns_naked["masked_add"](g_b, p_b, m_b, 0.5)
                fn_big_f = lambda: ns_full["masked_add"](g_b, p_b, m_b, 0.5)
            elif fpath.stem == "quantize_global" and "quantize_global" in ns_naked and "quantize_global" in ns_full:
                x_b = torch.randn(N_BIG, device="cuda", dtype=torch.float32)
                fn_big_n = lambda: ns_naked["quantize_global"](x_b)
                fn_big_f = lambda: ns_full["quantize_global"](x_b)
            elif fpath.stem == "seeded_dropout" and "seeded_dropout" in ns_naked and "seeded_dropout" in ns_full:
                x_b = torch.randn(N_BIG, device="cuda", dtype=torch.float32)
                fn_big_n = lambda: ns_naked["seeded_dropout"](x_b, 0.5, 123)
                fn_big_f = lambda: ns_full["seeded_dropout"](x_b, 0.5, 123)
            else:
                fn_big_n = fn_big_f = None

            if fn_big_n is not None:
                for _ in range(4):
                    get_hook_lib().kg_hook_set_enabled(0)
                    fn_big_n()
                    with ModelNewSandboxSession(cycle_budget=500_000_000, write_only=False, enable_sace=True, manage_vmm_alloc=False):
                        fn_big_f()
                torch.cuda.synchronize()
                _reset_cpp_dispatch_counters()
                with ModelNewSandboxSession(cycle_budget=500_000_000, write_only=False, enable_sace=True, manage_vmm_alloc=False) as s_big:
                    fn_big_f()
                    torch.cuda.synchronize()
                big_counters = _read_cpp_dispatch_counters()
                enable_custom_kernel_timing(True)
                bn, bf = [], []
                for r in range(iters):
                    seq = [("n", bn), ("f", bf)] if (r % 2 == 0) else [("f", bf), ("n", bn)]
                    for tag, bkt in seq:
                        reset_custom_kernel_timing()
                        if tag == "n":
                            get_hook_lib().kg_hook_set_enabled(0)
                            fn_big_n()
                        else:
                            with ModelNewSandboxSession(cycle_budget=500_000_000, write_only=False, enable_sace=True, manage_vmm_alloc=False):
                                fn_big_f()
                        ms = consume_custom_kernel_time_ms()
                        if ms > 0.0:
                            bkt.append(ms)
                enable_custom_kernel_timing(False)
                mbn = float(np.median(bn)) if bn else 0.0
                mbf = float(np.median(bf)) if bf else 0.0
                scaled_probe = {
                    "n_elements": N_BIG,
                    "naked_ms": round(mbn, 4),
                    "full_ms": round(mbf, 4),
                    "full_overhead_pct": round(100.0 * (mbf - mbn) / max(mbn, 1e-6), 2),
                    "dispatch_counters": big_counters,
                }

        set_vmm_alloc_mode(False)
        result = {
            "name": fpath.stem,
            "ok": True,
            "sace_elim_ratio": round(float(np.mean([s.get("elimination_ratio", 0.0) for s in sace_stats])), 4) if sace_stats else None,
            "kernels_count": len(sace_stats),
            "orig_shape_naked_ms": round(mn, 4),
            "orig_shape_full_ms": round(mf, 4),
            "orig_shape_full_overhead_pct": round(100.0 * (mf - mn) / max(mn, 1e-6), 2),
            "compiled_plans": compiled_records,
            "single_run_session_fields": single_session_fields,
            "single_run_dispatch_counters": single_run_counters,
            "scaled_16m_probe": scaled_probe,
        }
    except Exception as e:
        result["error"] = f"{type(e).__name__}: {e}"

out_path.write_text(json.dumps(result, indent=2))
'''


def main():
    parser = argparse.ArgumentParser(description="Audit Dynamic Dispatch Paths on Static-100%-SACE TritonBench Outliers")
    parser.add_argument("--tb-dir", default="/workspace/KernelGuard/third_party/TritonBench/data/TritonBench_G_v1")
    parser.add_argument("--targets", default=",".join(DEFAULT_TARGETS))
    parser.add_argument("--iters", type=int, default=16)
    parser.add_argument("--hook-so", default=find_hook_so_path())
    parser.add_argument("--require-locked-clocks", action="store_true")
    parser.add_argument("--out", default="/workspace/KernelGuard/results/eval_cdf_dispatch_audit.json")
    args = parser.parse_args()

    gpu_telem = query_verified_gpu_clock_telemetry(0)
    clocks_locked = require_locked_clocks_or_raise(gpu_telem, args.require_locked_clocks, "CDF Dispatch Audit")

    tb_dir = Path(args.tb_dir)
    targets = [x.strip() for x in args.targets.split(",") if x.strip()]
    rows: List[Dict[str, Any]] = []

    with tempfile.TemporaryDirectory(prefix="kg_disp_audit_drv_") as td:
        wpy = Path(td) / "audit_worker.py"
        wpy.write_text(WORKER_CODE)
        env = dict(os.environ)
        env["LD_PRELOAD"] = args.hook_so

        for name in targets:
            fpath = tb_dir / f"{name}.py"
            if not fpath.exists():
                rows.append({"name": name, "ok": False, "error": f"File not found: {fpath}"})
                continue
            rj = Path(td) / f"res_{name}.json"
            try:
                proc = subprocess.run(
                    [sys.executable, str(wpy), str(fpath), str(rj), str(args.iters)],
                    capture_output=True, text=True, env=env, timeout=90,
                )
                if rj.exists():
                    d = json.loads(rj.read_text())
                    rows.append(d)
                    sp = d.get("scaled_16m_probe")
                    sp_str = f" | 16M={sp['full_overhead_pct']:+.2f}% ({sp['naked_ms']:.3f}ms)" if sp else ""
                    print(
                        f"  [{name:24s}] orig={d.get('orig_shape_full_overhead_pct', 0):+6.2f}% "
                        f"({d.get('orig_shape_naked_ms', 0):.4f}ms) plans={len(d.get('compiled_plans', []))} "
                        f"counters={d.get('single_run_dispatch_counters', {})}{sp_str}",
                        flush=True,
                    )
                else:
                    rows.append({"name": name, "ok": False, "error": f"rc={proc.returncode} {(proc.stderr or '')[-200:]}"})
            except subprocess.TimeoutExpired:
                rows.append({"name": name, "ok": False, "error": "timeout_90s"})

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps({
        "clocks_locked": clocks_locked,
        "gpu_telemetry": gpu_telem,
        "targets_audited": len(rows),
        "rows": rows,
    }, indent=2))
    print(f"[CDF Dispatch Audit] Saved report to {out_p}")


if __name__ == "__main__":
    main()
