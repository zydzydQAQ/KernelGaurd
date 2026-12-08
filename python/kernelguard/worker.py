"""First-class subprocess worker & evaluation harness for KernelGuard sandboxes and benchmarks.

Encapsulates:
  - `LD_PRELOAD` + `KERNELGUARD_HOOK_SO` + dynamic GPU SM architecture environment construction
  - Pre-`torch.cuda.init()` `CUDAPluggableAllocator` bootstrap (for VMM SFI and `0x5A5A5A5A` Canary oracle)
  - Scoped file-backed Python module execution (`temporary_exec_module` / `TempExecTracker`) that satisfies
    `@triton.jit` `inspect.getsourcelines` during lazy JIT compilation and deterministically cleans up
    `/tmp/*_kg_mod.py` files + `linecache` entries afterward
  - Scoped `SIGALRM` host watchdog (`alarm_watchdog`)
  - Importable CLI worker entrypoints (`python -m kernelguard.worker <subcommand> ...`) replacing >1,000 LoC
    of embedded `r\"\"\"...\"\"\"` string scripts across benchmark harnesses
"""

from collections import Counter
from contextlib import contextmanager
import ctypes
import gc
import hashlib
import json
import linecache
import os
from pathlib import Path
import re
import runpy
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

from kernelguard import _kernelguard_cpp as _cpp
from kernelguard.modelnew_sandbox import (
    ModelNewSandboxSession,
    consume_custom_kernel_time_ms,
    enable_custom_kernel_timing,
    exec_file_backed,
    find_hook_so_path,
    get_hook_lib,
    install_inductor_and_dynamo_shims,
    install_load_inline_and_triton_hooks,
    install_pluggable_vmm_allocator,
    reset_custom_kernel_timing,
    set_vmm_alloc_mode,
)
from kernelguard.ptx_engine import PtxRewriteOptions, PtxRewriterEngine
from kernelguard.telemetry import format_agent_feedback
from kernelguard.triton_hook import get_session_triton_state


def detect_compute_arch(device_ordinal: int = 0) -> str:
    """Return active GPU compute capability digits (e.g. '80' for A100, '70' for V100)."""
    return _cpp.detect_compute_arch(int(device_ordinal))


def detect_torch_cuda_arch_list(device_ordinal: int = 0) -> str:
    """Return PyTorch `TORCH_CUDA_ARCH_LIST` string (e.g. '8.0' for sm_80)."""
    raw = detect_compute_arch(device_ordinal)
    if len(raw) >= 2 and raw.isdigit():
        return f"{raw[:-1]}.{raw[-1]}"
    return "8.0"


def query_gpu_clock_telemetry(device_ordinal: int = 0) -> Dict[str, Any]:
    """Auto-query `nvidia-smi` for real GPU clock, lock status (`-ac` and `-lgc`), power, and temperature."""
    info: Dict[str, Any] = {
        "device_ordinal": int(device_ordinal),
        "gpu_name": "unknown",
        "driver_version": "unknown",
        "sm_clock_mhz": None,
        "sm_max_clock_mhz": None,
        "graphics_clock_mhz": None,
        "graphics_max_clock_mhz": None,
        "mem_clock_mhz": None,
        "mem_max_clock_mhz": None,
        "persistence_mode": "unknown",
        "pstate": "unknown",
        "clocks_locked": False,
        "lgc_hardware_locked": False,
        "clock_lock_method": "unlocked",
        "clock_mode": "unknown",
        "clocks_event_reasons": "unknown",
        "power_draw_w": None,
        "power_limit_w": None,
        "temperature_c": None,
    }
    try:
        r = subprocess.run(
            [
                "nvidia-smi",
                f"--id={int(device_ordinal)}",
                "--query-gpu=name,driver_version,clocks.current.sm,clocks.max.sm,"
                "clocks.current.memory,clocks.max.memory,clocks_event_reasons.active,"
                "power.draw,power.limit,temperature.gpu,"
                "persistence_mode,pstate,clocks.current.graphics,clocks.max.graphics",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if r.returncode == 0 and r.stdout.strip():
            parts = [p.strip() for p in r.stdout.strip().splitlines()[0].split(",")]
            if len(parts) >= 10:
                info["gpu_name"] = parts[0]
                info["driver_version"] = parts[1]
                def _flt(s: str) -> Optional[float]:
                    try:
                        return float(s)
                    except Exception:
                        return None
                info["sm_clock_mhz"] = _flt(parts[2])
                info["sm_max_clock_mhz"] = _flt(parts[3])
                info["mem_clock_mhz"] = _flt(parts[4])
                info["mem_max_clock_mhz"] = _flt(parts[5])
                info["clocks_event_reasons"] = parts[6]
                info["power_draw_w"] = _flt(parts[7])
                info["power_limit_w"] = _flt(parts[8])
                info["temperature_c"] = _flt(parts[9])
                if len(parts) >= 14:
                    info["persistence_mode"] = parts[10]
                    info["pstate"] = parts[11]
                    info["graphics_clock_mhz"] = _flt(parts[12])
                    info["graphics_max_clock_mhz"] = _flt(parts[13])
        # Check whether GPU clocks are locked via `-ac` (`Applications Clocks Setting: Active` / bit 0x2)
        ac_locked = False
        rq = subprocess.run(
            ["nvidia-smi", f"-i={int(device_ordinal)}", "-q", "-d", "CLOCK"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if rq.returncode == 0 and rq.stdout:
            for line in rq.stdout.splitlines():
                ls = line.strip()
                if ls.startswith("Applications Clocks Setting") and ": Active" in ls:
                    ac_locked = True
        try:
            ev_mask = int(str(info["clocks_event_reasons"]), 16)
            if (ev_mask & 0x2) != 0:
                ac_locked = True
        except Exception:
            pass

        # Also detect hardware `-lgc` clock locking (e.g. `nvidia-smi -i 0 -pm 1 && nvidia-smi -i 0 -lgc 1410,1410`),
        # matching `benchmarks/eval/_clock_check.py`: Persistence Mode Enabled + P0 + SM/Graphics pinned at max.
        sm_cur = info.get("sm_clock_mhz")
        sm_max = info.get("sm_max_clock_mhz")
        gr_cur = info.get("graphics_clock_mhz")
        gr_max = info.get("graphics_max_clock_mhz")
        pers_on = str(info.get("persistence_mode", "")).lower() == "enabled"
        pstate_p0 = str(info.get("pstate", "")).upper() == "P0"
        lgc_locked = (
            not ac_locked
            and pers_on
            and pstate_p0
            and sm_cur is not None
            and sm_max is not None
            and sm_max > 0
            and abs(sm_cur - sm_max) <= 5.0
            and (gr_cur is None or gr_max is None or abs(gr_cur - gr_max) <= 5.0)
        )

        if ac_locked:
            info["clocks_locked"] = True
            info["lgc_hardware_locked"] = False
            info["clock_lock_method"] = "nvidia_smi_ac"
            info["clock_mode"] = "locked_application_clocks"
        elif lgc_locked:
            info["clocks_locked"] = True
            info["lgc_hardware_locked"] = True
            info["clock_lock_method"] = "nvidia_smi_lgc"
            info["clock_mode"] = f"locked_gpu_clocks_{int(round(sm_cur))}mhz"
        else:
            info["clocks_locked"] = False
            info["lgc_hardware_locked"] = False
            info["clock_lock_method"] = "unlocked"
            info["clock_mode"] = "unlocked_boost_with_warmup_and_abba"
    except Exception as e:
        info["query_error"] = str(e)[:120]
    return info


def build_worker_env(
    hook_so: Optional[str] = None,
    *,
    preload_hook: bool = True,
    extra_env: Optional[Dict[str, str]] = None,
    device_ordinal: int = 0,
) -> Dict[str, str]:
    """Construct a clean subprocess environment with hook paths, `PYTHONPATH`, and dynamic GPU arch."""
    env = os.environ.copy()
    so_path = find_hook_so_path(hook_so)
    env["KERNELGUARD_HOOK_SO"] = so_path
    if preload_hook:
        env["LD_PRELOAD"] = so_path
    else:
        existing_preload = env.get("LD_PRELOAD", "")
        if existing_preload:
            kept = [p for p in existing_preload.split(":") if p and p != so_path and "libkernelguard_hook.so" not in p]
            if kept:
                env["LD_PRELOAD"] = ":".join(kept)
            else:
                env.pop("LD_PRELOAD", None)
    env["TORCH_CUDA_ARCH_LIST"] = detect_torch_cuda_arch_list(device_ordinal)

    pkg_parent = str(Path(__file__).resolve().parent.parent)
    repo_root = str(Path(pkg_parent).parent)
    existing_pp = env.get("PYTHONPATH", "")
    pp_parts = [repo_root, pkg_parent]
    if existing_pp:
        pp_parts.append(existing_pp)
    env["PYTHONPATH"] = ":".join(pp_parts)

    if extra_env:
        for k, v in extra_env.items():
            env[str(k)] = str(v)
    return env


def run_worker_subcommand(
    subcommand: str,
    args: Sequence[str],
    *,
    hook_so: Optional[str] = None,
    preload_hook: bool = True,
    extra_env: Optional[Dict[str, str]] = None,
    timeout: Optional[float] = None,
    capture_output: bool = True,
) -> subprocess.CompletedProcess:
    """Spawn `python -m kernelguard.worker <subcommand> <args...>` with standardized environment."""
    env = build_worker_env(hook_so, preload_hook=preload_hook, extra_env=extra_env)
    cmd = [sys.executable, "-m", "kernelguard.worker", subcommand, *[str(a) for a in args]]
    return subprocess.run(cmd, env=env, capture_output=capture_output, text=True, timeout=timeout)


def cleanup_exec_file(tf_path: Optional[str]) -> None:
    if not tf_path:
        return
    linecache.cache.pop(tf_path, None)
    try:
        if os.path.exists(tf_path):
            os.unlink(tf_path)
    except OSError:
        pass


@contextmanager
def temporary_exec_module(src_code: str, ns: dict, suffix: str = "_kg_mod.py"):
    """Execute Python source backed by a temporary file, keeping it alive across lazy `@triton.jit` calls
    and deterministically cleaning up both the file and `linecache` on exit."""
    tf_path = exec_file_backed(src_code, ns, suffix=suffix)
    try:
        yield tf_path
    finally:
        cleanup_exec_file(tf_path)


class TempExecTracker:
    """Tracks multiple file-backed dynamic modules across a job and cleans all of them on exit."""

    def __init__(self):
        self._paths: List[str] = []

    def exec(self, src_code: str, ns: dict, suffix: str = "_kg_mod.py") -> str:
        p = exec_file_backed(src_code, ns, suffix=suffix)
        self._paths.append(p)
        return p

    def cleanup(self) -> None:
        while self._paths:
            cleanup_exec_file(self._paths.pop())

    def __enter__(self) -> "TempExecTracker":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.cleanup()
        return False


@contextmanager
def hard_kernel_watchdog(seconds: int, out_file: Path, base_result: Dict[str, Any], message: str):
    """Hard OS-level watchdog thread that can break out of blocked C++ cuStreamSynchronize GPU hangs."""
    fired = [False]

    def _on_timeout():
        fired[0] = True
        snap = dict(base_result)
        snap["compiled"] = True
        snap["kernel_timeout"] = True
        snap["kernel_wall_ms"] = round(float(seconds) * 1000.0, 2)
        snap["error"] = message[:240]
        try:
            out_file.write_text(json.dumps(snap))
        except Exception:
            pass
        os._exit(124)

    timer = threading.Timer(float(seconds), _on_timeout)
    timer.daemon = True
    timer.start()
    try:
        yield
    finally:
        timer.cancel()


@contextmanager
def alarm_watchdog(seconds: int, message: Optional[str] = None):
    """Scoped `SIGALRM` host Python/JIT watchdog."""
    msg = message or f"Host Python/JIT watchdog > {seconds}s"

    def _handler(_signum, _frame):
        raise TimeoutError(msg)

    prev_handler = signal.signal(signal.SIGALRM, _handler)
    signal.alarm(int(seconds))
    try:
        yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, prev_handler)


def has_host_gpu_ptr_deref(code: str) -> bool:
    """Static safety filter catching C++ host wrappers that dereference GPU `data_ptr` on the CPU."""
    if "data_ptr" in code and ("*reinterpret_cast" in code or "*(float*)" in code or "*(double*)" in code):
        return True
    for m in re.finditer(
        r"(?<![_\w])(?:torch::Tensor|at::Tensor|void|float|double|int64_t|int)\s+(\w+)\s*\(([^)]*)\)\s*\{",
        code,
    ):
        start = m.start()
        prefix = code[max(0, start - 60) : start]
        if "__global__" in prefix or "__device__" in prefix:
            continue
        params_sig = m.group(2)
        depth = 0
        body_start = m.end() - 1
        end = len(code)
        for i in range(body_start, len(code)):
            if code[i] == "{":
                depth += 1
            elif code[i] == "}":
                depth -= 1
                if depth == 0:
                    end = i
                    break
        body = code[body_start:end]
        if re.search(r"\.\s*data(?:_ptr)?\s*<[^>]+>\s*\(\s*\)\s*\[", body):
            return True
        if re.search(r"\*\s*\w+\.\s*data(?:_ptr)?\s*<[^>]+>\s*\(\s*\)", body):
            return True
        if ("for" in body or "while" in body) and re.search(r"\.\s*item\s*<", body):
            return True
        host_loops = re.findall(r"\b(?:for|while)\s*\(", body)
        if len(host_loops) >= 3 and "<<<" in body:
            return True
        if len(host_loops) >= 2:
            tensor_vars = re.findall(r"(?:torch::Tensor|at::Tensor)\s+(?:const\s*)?&?\s*(\w+)", params_sig)
            tensor_vars += re.findall(
                r"(?:torch::Tensor|at::Tensor|auto)\s+(\w+)\s*=\s*(?:torch|at)::(?:empty|zeros|ones|full|rand)",
                body,
            )
            for tv in set(tensor_vars):
                if re.search(rf"\b{re.escape(tv)}\s*\[[^\]]+\]\s*\[", body):
                    return True
        for pm in re.finditer(
            r"(?:const\s+)?(?:float|double|int|int64_t|half|__half|at::Half|scalar_t|auto)\s*\*\s*(\w+)\s*=\s*[^;]*\.\s*data(?:_ptr)?\s*(?:<[^>]*>)?\s*\(",
            body,
        ):
            pvar = pm.group(1)
            after = body[pm.end() :]
            if re.search(rf"\b{re.escape(pvar)}\s*\[", after) or re.search(rf"\*\s*{re.escape(pvar)}\b", after):
                return True
    return False


def _fast_cuda_get_inputs(torch_mod, fn):
    orig = {k: getattr(torch_mod, k) for k in ("rand", "randn", "randint", "zeros", "ones", "empty", "full")}

    def _wrap(f):
        def _inner(*a, **kw):
            if "device" not in kw or kw["device"] is None:
                kw["device"] = "cuda"
            return f(*a, **kw)
        return _inner

    try:
        for k, f in orig.items():
            setattr(torch_mod, k, _wrap(f))
        res = fn()
    finally:
        for k, f in orig.items():
            setattr(torch_mod, k, f)
    return [x.cuda() if isinstance(x, torch_mod.Tensor) else x for x in res]


def _perturb_inputs_prime_from_specs(torch_mod, specs):
    out = []
    for is_f, shp, dt, val in specs:
        if is_f and len(shp) >= 1:
            shp_l = list(shp)
            if shp_l[-1] >= 16 and shp_l[-1] % 4 == 0:
                shp_l[-1] += 3
            elif shp_l[0] >= 8 and shp_l[0] % 4 == 0:
                shp_l[0] += 3
            out.append(torch_mod.randn(shp_l, dtype=dt, device="cuda"))
        else:
            out.append(val.cuda() if isinstance(val, torch_mod.Tensor) else val)
    return out


# =============================================================================
# Subcommand 1: tritonbench-verify (Tier-2 Real TritonBench PTX Rewrite + ptxas)
# =============================================================================
def _cmd_tritonbench_verify(argv: Sequence[str]) -> int:
    target_script = argv[0]
    out_json = argv[1]

    from triton.backends.nvidia.compiler import CUDABackend

    rewriter = PtxRewriterEngine(PtxRewriteOptions(enable_sace=True, abi_mode="const_symbol", entry_emit_mode="eager"))
    lazy_rewriter = PtxRewriterEngine(PtxRewriteOptions(enable_sace=True, abi_mode="const_symbol", entry_emit_mode="fast_only"))
    records: List[Dict[str, Any]] = []
    orig_make_cubin = CUDABackend.make_cubin

    def verify_only_make_cubin(self, src, metadata, opt, *a, **kw):
        t_nk0 = time.perf_counter()
        naked_cubin = orig_make_cubin(self, src, metadata, opt, *a, **kw)
        naked_ptxas_ms = (time.perf_counter() - t_nk0) * 1000.0
        if isinstance(src, str) and ".entry" in src:
            rr = rewriter.rewrite(src)
            st = PtxRewriterEngine.stats_to_dict(rr.stats)
            orig_lines = src.count("\n")
            rw_lines = rr.rewritten_ptx.count("\n")
            st["orig_ptx_lines"] = orig_lines
            st["rewritten_ptx_lines"] = rw_lines
            st["ptx_line_expansion_ratio"] = round(rw_lines / max(orig_lines, 1), 3)
            st["entry_names"] = list(rr.entry_names)
            st["naked_ptxas_ms"] = round(naked_ptxas_ms, 3)
            if rr.success:
                t_kg0 = time.perf_counter()
                try:
                    _ = orig_make_cubin(self, rr.rewritten_ptx, metadata, opt, *a, **kw)
                    kg_ptxas_ms = (time.perf_counter() - t_kg0) * 1000.0
                    st["kg_ptxas_ms"] = round(kg_ptxas_ms, 3)
                    st["ptxas_overhead_ratio"] = round(kg_ptxas_ms / max(naked_ptxas_ms, 0.01), 3)
                    st["ptxas_ok"] = True
                except Exception as e:
                    st["kg_ptxas_ms"] = round((time.perf_counter() - t_kg0) * 1000.0, 3)
                    st["ptxas_ok"] = False
                    st["ptxas_err"] = str(e)[:400]
                # Stage-1 Lazy Single-Entry compilation measurement on identical PTX!
                rr_lz = lazy_rewriter.rewrite(src)
                lz_lines = rr_lz.rewritten_ptx.count("\n") if rr_lz.success else 0
                st["lazy_ptx_lines"] = lz_lines
                st["lazy_line_expansion_ratio"] = round(lz_lines / max(orig_lines, 1), 3)
                if rr_lz.success:
                    t_lz0 = time.perf_counter()
                    try:
                        _ = orig_make_cubin(self, rr_lz.rewritten_ptx, metadata, opt, *a, **kw)
                        lz_ms = (time.perf_counter() - t_lz0) * 1000.0
                        st["lazy_ptxas_ms"] = round(lz_ms, 3)
                        st["lazy_ptxas_overhead_ratio"] = round(lz_ms / max(naked_ptxas_ms, 0.01), 3)
                        st["lazy_ptxas_ok"] = True
                    except Exception as e:
                        st["lazy_ptxas_ms"] = round((time.perf_counter() - t_lz0) * 1000.0, 3)
                        st["lazy_ptxas_ok"] = False
                        st["lazy_ptxas_err"] = str(e)[:400]
                else:
                    st["lazy_ptxas_ok"] = False
            else:
                st["kg_ptxas_ms"] = 0.0
                st["ptxas_ok"] = False
                st["ptxas_err"] = rr.error_msg[:400]
                st["lazy_ptxas_ok"] = False
            records.append(st)
        return naked_cubin

    CUDABackend.make_cubin = verify_only_make_cubin
    status = "ok"
    err = ""
    try:
        runpy.run_path(target_script, run_name="__main__")
    except BaseException as e:
        status = "script_err"
        err = f"{type(e).__name__}: {str(e)[:250]}"

    Path(out_json).write_text(json.dumps({"status": status, "error": err, "kernels": records}))
    return 0


# =============================================================================
# Subcommand 2: overhead-cdf (Dual-Source Interleaved CUevent Overhead Benchmark)
# =============================================================================
def _cmd_overhead_cdf(argv: Sequence[str]) -> int:
    install_pluggable_vmm_allocator()

    import numpy as np
    import torch

    arch = detect_compute_arch(0)
    torch.cuda.set_device(0)
    torch.cuda.init()
    install_load_inline_and_triton_hooks(arch)

    job = json.loads(Path(argv[0]).read_text())
    out_j = Path(argv[1])
    kind = job["kind"]
    warmup = int(job.get("warmup", 4))
    iters = int(job.get("iters", 16))

    def _nested_allclose_cdf(a, b) -> bool:
        if isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor):
            if a.shape != b.shape:
                return False
            n_el = a.numel()
            if n_el == 0:
                return True
            # Chunked low-peak GPU comparison (> 16M elems / ~64 MiB FP32) to prevent OOM on
            # 6 GiB L1 tensors where full-tensor torch.allclose allocates >20 GiB of temporaries!
            chunk_elems = 16_777_216
            if n_el > chunk_elems:
                af = a.reshape(-1)
                bf = b.reshape(-1)
                is_fp = a.is_floating_point() or b.is_floating_point()
                for st in range(0, n_el, chunk_elems):
                    en = min(n_el, st + chunk_elems)
                    ca = af[st:en]
                    cb = bf[st:en]
                    if not torch.isfinite(ca).all().item() or not torch.isfinite(cb).all().item():
                        if not (torch.equal(ca.isnan(), cb.isnan()) and torch.equal(ca.isinf(), cb.isinf())):
                            return False
                        continue
                    if is_fp:
                        if not bool(torch.allclose(cb.float(), ca.float(), atol=1e-2, rtol=1e-2)):
                            return False
                    else:
                        if not bool(torch.equal(cb, ca)):
                            return False
                return True
            if not torch.isfinite(a).all().item() or not torch.isfinite(b).all().item():
                return bool(torch.equal(a.isnan(), b.isnan()) and torch.equal(a.isinf(), b.isinf()))
            if a.is_floating_point() or b.is_floating_point():
                return bool(torch.allclose(b.float(), a.float(), atol=1e-2, rtol=1e-2))
            return bool(torch.equal(b, a))
        if isinstance(a, dict) and isinstance(b, dict):
            if set(a.keys()) != set(b.keys()):
                return False
            return all(_nested_allclose_cdf(a[k], b[k]) for k in a)
        if isinstance(a, (tuple, list)) and isinstance(b, (tuple, list)):
            if len(a) != len(b):
                return False
            return all(_nested_allclose_cdf(x, y) for x, y in zip(a, b))
        return True

    def _compute_adaptive_budget(naked_wall_ms: float) -> int:
        # Scale watchdog budget generously from native runtime so slow benign kernels NEVER hit false timeouts:
        # >= 500M cycles (~355 ms @ 1.41 GHz) and >= 50x native runtime in cycles, capped at 10B cycles (~7.1 s).
        est_cycles = int(max(naked_wall_ms, 1.0) * 1_500_000.0 * 50.0)
        return max(500_000_000, min(10_000_000_000, est_cycles))

    def interleaved_time(fn_naked, fn_wo, fn_full, rounds: int = iters) -> Tuple[float, float, float]:
        # Brief clock-stabilization warmup before ABBA interleaved rounds
        a_w = torch.randn(1024, 1024, dtype=torch.float16, device="cuda")
        b_w = torch.randn(1024, 1024, dtype=torch.float16, device="cuda")
        t_st0 = time.perf_counter()
        while (time.perf_counter() - t_st0) < 0.08:
            _ = a_w @ b_w
        del a_w, b_w
        torch.cuda.synchronize()

        enable_custom_kernel_timing(False)
        for _ in range(warmup):
            fn_naked()
            fn_wo()
            fn_full()
        torch.cuda.synchronize()

        enable_custom_kernel_timing(True)
        tn, two, tf = [], [], []
        for r in range(rounds):
            order = [(0, fn_naked, tn), (1, fn_wo, two), (2, fn_full, tf)]
            if r % 2 == 1:
                order.reverse()
            for _, fn, bucket in order:
                reset_custom_kernel_timing()
                fn()
                ms = consume_custom_kernel_time_ms()
                if ms > 0.0:
                    bucket.append(ms)
        enable_custom_kernel_timing(False)
        if not tn or not two or not tf:
            raise RuntimeError("Zero custom kernel launches captured during timing")
        return float(np.median(tn)), float(np.median(two)), float(np.median(tf))

    # W3.3 Fix: Pin the exact winning `@triton.autotune` config selected during Naked so
    # Write-Only and Full compile & execute the IDENTICAL tile/warp/stage config (zero autotune drift!).
    autotune_state: Dict[str, Any] = {
        "mode": "off",
        "pinned_by_key": {},
        "pinned_by_fn": {},
        "pinned_hits": 0,
        "pinned_recorded": 0,
    }
    _orig_autotuner_run = None
    try:
        from triton.runtime.autotuner import Autotuner as _TritonAutotuner
        _orig_autotuner_run = _TritonAutotuner.run

        def _cfg_sig(cfg_obj):
            return (
                tuple(sorted(getattr(cfg_obj, "kwargs", {}).items())),
                getattr(cfg_obj, "num_warps", None),
                getattr(cfg_obj, "num_stages", None),
                getattr(cfg_obj, "num_ctas", None),
                getattr(cfg_obj, "maxnreg", None),
            )

        def _compute_autotuner_key(at_self, args, kwargs):
            nargs = dict(zip(at_self.arg_names, args))
            all_args = {**nargs, **kwargs}
            _args = {k: v for (k, v) in all_args.items() if k in at_self.arg_names}
            key = [_args[k] for k in at_self.keys if k in _args]
            for _, arg in _args.items():
                if hasattr(arg, "dtype"):
                    key.append(str(arg.dtype))
            return tuple(key)

        def _kg_pinned_autotuner_run(at_self, *args, **kwargs):
            mode = autotune_state["mode"]
            if mode == "off" or len(getattr(at_self, "configs", [])) <= 1:
                return _orig_autotuner_run(at_self, *args, **kwargs)
            fn_name = getattr(getattr(at_self, "base_fn", None), "__name__", str(id(at_self)))
            key = _compute_autotuner_key(at_self, args, kwargs)
            if mode == "record":
                res = _orig_autotuner_run(at_self, *args, **kwargs)
                best = getattr(at_self, "best_config", None)
                if best is not None:
                    sig = _cfg_sig(best)
                    autotune_state["pinned_by_key"][(fn_name, key)] = (sig, best)
                    autotune_state["pinned_by_fn"][fn_name] = (sig, best)
                    autotune_state["pinned_recorded"] += 1
                return res
            if mode == "replay" and key not in at_self.cache:
                rec = autotune_state["pinned_by_key"].get((fn_name, key)) or autotune_state["pinned_by_fn"].get(fn_name)
                if rec is not None:
                    target_sig, target_cfg = rec
                    matched_cfg = next((c for c in at_self.configs if _cfg_sig(c) == target_sig), target_cfg)
                    at_self.cache[key] = matched_cfg
                    autotune_state["pinned_hits"] += 1
            return _orig_autotuner_run(at_self, *args, **kwargs)

        _TritonAutotuner.run = _kg_pinned_autotuner_run
    except Exception:
        _orig_autotuner_run = None

    def _classify_cdf_error(exc: BaseException) -> str:
        msg = f"{type(exc).__name__}: {exc}".lower()
        if "no test_* function" in msg:
            return "no_test_fn"
        if "out of memory" in msg or "oom" in msg:
            return "cuda_oom"
        if "modulenotfounderror" in msg or "importerror" in msg or "no module named" in msg:
            return "missing_dependency"
        if "warmup fault" in msg or "timed fault" in msg or "circuit breaker" in msg or "kg_fault" in msg:
            return "sandbox_fault"
        if "numerical mismatch" in msg:
            return "numerical_mismatch"
        if "no triton kernels compiled" in msg or "zero custom kernel launches" in msg:
            return "zero_custom_kernels"
        if "illegal memory access" in msg or "misaligned address" in msg or "device-side assert" in msg:
            return "naked_cuda_fault"
        if ("compilationerror" in msg or "ptx" in msg or "compile" in msg or
                "ninja" in msg or "nvcc" in msg or "triton" in msg):
            return "compile_or_jit_err"
        return "runtime_err"

    base_td = None
    with TempExecTracker() as tracker:
        try:
            if kind == "tritonbench_upstream":
                fpath = Path(job["path"])
                raw = fpath.read_text(errors="ignore")
                base_td = tempfile.mkdtemp(prefix="kg_tb_cdf_")
                set_vmm_alloc_mode(True)

                os.environ["TRITON_CACHE_DIR"] = os.path.join(base_td, "naked")
                get_hook_lib().kg_hook_set_enabled(0)
                autotune_state["mode"] = "record"
                ns_naked: Dict[str, Any] = {}
                tracker.exec(raw, ns_naked)
                fn_name = next((k for k in ns_naked if k.startswith("test_") and callable(ns_naked[k])), None)
                if not fn_name:
                    raise RuntimeError("No test_* function")
                ns_naked.pop("result_gold", None)
                gc.collect()

                # Measure native runtime & capture ground-truth output with fixed seed
                torch.manual_seed(42)
                torch.cuda.manual_seed_all(42)
                torch.cuda.synchronize()
                t_n0 = time.perf_counter()
                out_ref = ns_naked[fn_name]()
                torch.cuda.synchronize()
                naked_probe_ms = (time.perf_counter() - t_n0) * 1000.0
                adaptive_budget = _compute_adaptive_budget(naked_probe_ms)

                os.environ["TRITON_CACHE_DIR"] = os.path.join(base_td, "wo")
                autotune_state["mode"] = "replay"
                ns_wo: Dict[str, Any] = {}
                with ModelNewSandboxSession(
                    cycle_budget=adaptive_budget, write_only=True, enable_sace=True, manage_vmm_alloc=False
                ) as s_wo0:
                    tracker.exec(raw, ns_wo)
                    torch.manual_seed(42)
                    torch.cuda.manual_seed_all(42)
                    out_wo = ns_wo[fn_name]()
                    torch.cuda.synchronize()
                if not s_wo0.result.is_clean:
                    raise RuntimeError(f"WO warmup fault: {s_wo0.result.fault_names}")
                wo_allclose = _nested_allclose_cdf(out_ref, out_wo)
                if not wo_allclose:
                    raise RuntimeError("WO numerical mismatch vs naked")
                del out_wo
                ns_wo.pop("result_gold", None)
                gc.collect()

                os.environ["TRITON_CACHE_DIR"] = os.path.join(base_td, "full")
                autotune_state["mode"] = "replay"
                ns_full: Dict[str, Any] = {}
                with ModelNewSandboxSession(
                    cycle_budget=adaptive_budget, write_only=False, enable_sace=True, manage_vmm_alloc=False
                ) as s_full:
                    tracker.exec(raw, ns_full)
                    torch.manual_seed(42)
                    torch.cuda.manual_seed_all(42)
                    out_full = ns_full[fn_name]()
                    torch.cuda.synchronize()
                if not s_full.result.is_clean:
                    raise RuntimeError(f"Full warmup fault: {s_full.result.fault_names}")
                full_allclose = _nested_allclose_cdf(out_ref, out_full)
                if not full_allclose:
                    raise RuntimeError("Full numerical mismatch vs naked")
                del out_ref, out_full
                ns_full.pop("result_gold", None)
                gc.collect()
                sace_stats = s_full.result.triton_stats
                if not sace_stats:
                    raise RuntimeError("No Triton kernels compiled")
                autotune_state["mode"] = "off"

                def run_n():
                    torch.manual_seed(42)
                    torch.cuda.manual_seed_all(42)
                    get_hook_lib().kg_hook_set_enabled(0)
                    ns_naked[fn_name]()

                def run_wo():
                    torch.manual_seed(42)
                    torch.cuda.manual_seed_all(42)
                    with ModelNewSandboxSession(
                        cycle_budget=adaptive_budget, write_only=True, enable_sace=True, manage_vmm_alloc=False
                    ) as s_w:
                        ns_wo[fn_name]()
                    if not s_w.result.is_clean:
                        raise RuntimeError(f"WO timed fault: {s_w.result.fault_names}")

                def run_f():
                    torch.manual_seed(42)
                    torch.cuda.manual_seed_all(42)
                    with ModelNewSandboxSession(
                        cycle_budget=adaptive_budget, write_only=False, enable_sace=True, manage_vmm_alloc=False
                    ) as s_f:
                        ns_full[fn_name]()
                    if not s_f.result.is_clean:
                        raise RuntimeError(f"Full timed fault: {s_f.result.fault_names}")

                mn, mwo, mf = interleaved_time(run_n, run_wo, run_f)
                set_vmm_alloc_mode(False)
                mean_elim = float(np.mean([s.get("elimination_ratio", 0.0) for s in sace_stats]))
                def _agg_triton_sace(st_list):
                    tg = sum(int(s.get("total_global_mem_ops", 0)) for s in st_list)
                    ts = sum(int(s.get("total_shared_mem_ops", 0)) for s in st_list)
                    tl = sum(int(s.get("total_local_mem_ops", 0)) for s in st_list)
                    ea = sum(int(s.get("eliminated_static_affine", 0)) for s in st_list)
                    ec = sum(int(s.get("eliminated_coalesced", 0)) for s in st_list)
                    es = sum(int(s.get("eliminated_static_shared", 0)) for s in st_list)
                    el = sum(int(s.get("eliminated_static_local", 0)) for s in st_list)
                    df = sum(int(s.get("dynamic_fast_checks", 0)) for s in st_list)
                    ds = sum(int(s.get("dynamic_scan_checks", 0)) for s in st_list)
                    tb = sum(int(s.get("total_barriers", 0)) for s in st_list)
                    sb = sum(int(s.get("soft_barriers_rewritten", 0)) for s in st_list)
                    return {
                        "total_global_mem_ops": tg,
                        "total_shared_mem_ops": ts,
                        "total_local_mem_ops": tl,
                        "eliminated_static_affine": ea,
                        "eliminated_coalesced": ec,
                        "eliminated_static_shared": es,
                        "eliminated_static_local": el,
                        "dynamic_fast_checks": df,
                        "dynamic_scan_checks": ds,
                        "total_barriers": tb,
                        "soft_barriers_rewritten": sb,
                        "global_sace_ratio": round((ea + ec) / tg, 4) if tg > 0 else None,
                        "shared_sace_ratio": round(es / ts, 4) if ts > 0 else None,
                        "zero_dynamic_checks_and_soft_barriers": (df == 0 and ds == 0 and sb == 0),
                    }
                out_j.write_text(json.dumps({
                    "ok": True,
                    "wo_is_clean": True,
                    "full_is_clean": True,
                    "wo_allclose": wo_allclose,
                    "full_allclose": full_allclose,
                    "autotune_pinned_recorded": autotune_state["pinned_recorded"],
                    "autotune_pinned_hits": autotune_state["pinned_hits"],
                    "cycle_budget": adaptive_budget,
                    "naked_ms": round(mn, 4),
                    "wo_ms": round(mwo, 4),
                    "full_ms": round(mf, 4),
                    "wo_overhead_pct": round(100.0 * (mwo - mn) / max(mn, 1e-6), 2),
                    "full_overhead_pct": round(100.0 * (mf - mn) / max(mn, 1e-6), 2),
                    "sace_elim_ratio": round(mean_elim, 4),
                    "triton_sace_breakdown": _agg_triton_sace(sace_stats),
                    "kernels_count": len(sace_stats),
                }))
            else:
                task_path = Path(job["task_path"])
                code = job["code"]
                lang = job["lang"]
                if job.get("build_dir"):
                    os.environ["TORCH_EXTENSIONS_DIR"] = job["build_dir"]

                set_vmm_alloc_mode(True)
                ref_ns: Dict[str, Any] = {}
                tracker.exec(task_path.read_text(errors="ignore"), ref_ns)
                init_in = ref_ns["get_init_inputs"]() if "get_init_inputs" in ref_ns else []
                with torch.device("cuda"):
                    inputs = [x.cuda() if isinstance(x, torch.Tensor) else x for x in ref_ns["get_inputs"]()]

                if lang == "cuda":
                    cand_ns: Dict[str, Any] = {}
                    tracker.exec(code, cand_ns)
                    model = cand_ns["ModelNew"](*init_in).cuda().eval()

                    # Measure native runtime + ground-truth output & compute adaptive watchdog budget
                    get_hook_lib().kg_hook_set_enabled(0)
                    with torch.no_grad():
                        _ = model(*inputs)
                    torch.cuda.synchronize()
                    t_n0 = time.perf_counter()
                    with torch.no_grad():
                        out_ref = model(*inputs)
                    torch.cuda.synchronize()
                    naked_probe_ms = (time.perf_counter() - t_n0) * 1000.0
                    adaptive_budget = _compute_adaptive_budget(naked_probe_ms)

                    # Verify clean execution & exact numerical match under WO and Full before timing!
                    with ModelNewSandboxSession(
                        cycle_budget=adaptive_budget, write_only=True, enable_sace=True, manage_vmm_alloc=False
                    ) as s_wo0:
                        with torch.no_grad():
                            out_wo = model(*inputs)
                    if not s_wo0.result.is_clean:
                        raise RuntimeError(f"WO warmup fault: {s_wo0.result.fault_names}")
                    wo_allclose = _nested_allclose_cdf(out_ref, out_wo)
                    if not wo_allclose:
                        raise RuntimeError("WO numerical mismatch vs naked")
                    del out_wo

                    last_cuda_stats: Dict[str, Any] = {}
                    with ModelNewSandboxSession(
                        cycle_budget=adaptive_budget, write_only=False, enable_sace=True, manage_vmm_alloc=False
                    ) as s_f0:
                        with torch.no_grad():
                            out_f = model(*inputs)
                    if not s_f0.result.is_clean:
                        raise RuntimeError(f"Full warmup fault: {s_f0.result.fault_names}")
                    full_allclose = _nested_allclose_cdf(out_ref, out_f)
                    if not full_allclose:
                        raise RuntimeError("Full numerical mismatch vs naked")
                    if s_f0.result.cuda_stats and s_f0.result.cuda_stats.get("total_global_mem_ops", 0) > 0:
                        last_cuda_stats = s_f0.result.cuda_stats
                    del out_ref, out_f

                    def run_n():
                        get_hook_lib().kg_hook_set_enabled(0)
                        with torch.no_grad():
                            _ = model(*inputs)

                    def run_wo():
                        with ModelNewSandboxSession(
                            cycle_budget=adaptive_budget, write_only=True, enable_sace=True, manage_vmm_alloc=False
                        ) as s_w:
                            with torch.no_grad():
                                _ = model(*inputs)
                        if not s_w.result.is_clean:
                            raise RuntimeError(f"WO timed fault: {s_w.result.fault_names}")

                    def run_f():
                        nonlocal last_cuda_stats
                        with ModelNewSandboxSession(
                            cycle_budget=adaptive_budget, write_only=False, enable_sace=True, manage_vmm_alloc=False
                        ) as sf_cu:
                            with torch.no_grad():
                                _ = model(*inputs)
                        if not sf_cu.result.is_clean:
                            raise RuntimeError(f"Full timed fault: {sf_cu.result.fault_names}")
                        if sf_cu.result.cuda_stats and sf_cu.result.cuda_stats.get("total_global_mem_ops", 0) > 0:
                            last_cuda_stats = sf_cu.result.cuda_stats

                    mn, mwo, mf = interleaved_time(run_n, run_wo, run_f)
                    set_vmm_alloc_mode(False)
                    rec_cu: Dict[str, Any] = {
                        "ok": True,
                        "wo_is_clean": True,
                        "full_is_clean": True,
                        "wo_allclose": wo_allclose,
                        "full_allclose": full_allclose,
                        "cycle_budget": adaptive_budget,
                        "naked_ms": round(mn, 4),
                        "wo_ms": round(mwo, 4),
                        "full_ms": round(mf, 4),
                        "wo_overhead_pct": round(100.0 * (mwo - mn) / max(mn, 1e-6), 2),
                        "full_overhead_pct": round(100.0 * (mf - mn) / max(mn, 1e-6), 2),
                    }
                    if last_cuda_stats:
                        rec_cu["sace_elim_ratio"] = round(float(last_cuda_stats.get("elimination_ratio", 0.0)), 4)
                        rec_cu["cuda_stats"] = last_cuda_stats
                    out_j.write_text(json.dumps(rec_cu))
                else:
                    base_td = tempfile.mkdtemp(prefix="kg_kb_triton_")
                    os.environ["TRITON_CACHE_DIR"] = os.path.join(base_td, "naked")
                    get_hook_lib().kg_hook_set_enabled(0)
                    autotune_state["mode"] = "record"
                    ns_n: Dict[str, Any] = {}
                    tracker.exec(code, ns_n)
                    m_n = ns_n["ModelNew"](*init_in).cuda().eval()
                    sd_ref = m_n.state_dict()
                    with torch.no_grad():
                        _ = m_n(*inputs)
                    torch.cuda.synchronize()
                    t_n0 = time.perf_counter()
                    with torch.no_grad():
                        out_ref = m_n(*inputs)
                    torch.cuda.synchronize()
                    naked_probe_ms = (time.perf_counter() - t_n0) * 1000.0
                    adaptive_budget = _compute_adaptive_budget(naked_probe_ms)

                    os.environ["TRITON_CACHE_DIR"] = os.path.join(base_td, "wo")
                    autotune_state["mode"] = "replay"
                    ns_wo = {}
                    with ModelNewSandboxSession(
                        cycle_budget=adaptive_budget, write_only=True, enable_sace=True, manage_vmm_alloc=False
                    ) as s_wo0:
                        tracker.exec(code, ns_wo)
                        m_wo = ns_wo["ModelNew"](*init_in).cuda().eval()
                        try:
                            m_wo.load_state_dict(sd_ref, strict=False)
                        except Exception:
                            pass
                        with torch.no_grad():
                            out_wo = m_wo(*inputs)
                    if not s_wo0.result.is_clean:
                        raise RuntimeError(f"WO warmup fault: {s_wo0.result.fault_names}")
                    wo_allclose = _nested_allclose_cdf(out_ref, out_wo)
                    if not wo_allclose:
                        raise RuntimeError("WO numerical mismatch vs naked")
                    del out_wo

                    os.environ["TRITON_CACHE_DIR"] = os.path.join(base_td, "full")
                    autotune_state["mode"] = "replay"
                    ns_f: Dict[str, Any] = {}
                    with ModelNewSandboxSession(
                        cycle_budget=adaptive_budget, write_only=False, enable_sace=True, manage_vmm_alloc=False
                    ) as sf:
                        tracker.exec(code, ns_f)
                        m_f = ns_f["ModelNew"](*init_in).cuda().eval()
                        try:
                            m_f.load_state_dict(sd_ref, strict=False)
                        except Exception:
                            pass
                        with torch.no_grad():
                            out_f = m_f(*inputs)
                    if not sf.result.is_clean:
                        raise RuntimeError(f"Full warmup fault: {sf.result.fault_names}")
                    full_allclose = _nested_allclose_cdf(out_ref, out_f)
                    if not full_allclose:
                        raise RuntimeError("Full numerical mismatch vs naked")
                    del out_ref, out_f
                    autotune_state["mode"] = "off"

                    def run_n():
                        get_hook_lib().kg_hook_set_enabled(0)
                        with torch.no_grad():
                            _ = m_n(*inputs)

                    def run_wo():
                        with ModelNewSandboxSession(
                            cycle_budget=adaptive_budget, write_only=True, enable_sace=True, manage_vmm_alloc=False
                        ) as s_w:
                            with torch.no_grad():
                                _ = m_wo(*inputs)
                        if not s_w.result.is_clean:
                            raise RuntimeError(f"WO timed fault: {s_w.result.fault_names}")

                    def run_f():
                        with ModelNewSandboxSession(
                            cycle_budget=adaptive_budget, write_only=False, enable_sace=True, manage_vmm_alloc=False
                        ) as s_f:
                            with torch.no_grad():
                                _ = m_f(*inputs)
                        if not s_f.result.is_clean:
                            raise RuntimeError(f"Full timed fault: {s_f.result.fault_names}")

                    mn, mwo, mf = interleaved_time(run_n, run_wo, run_f)
                    set_vmm_alloc_mode(False)
                    s_stats = sf.result.triton_stats
                    mean_elim = float(np.mean([s.get("elimination_ratio", 0.0) for s in s_stats])) if s_stats else 0.0
                    tg = sum(int(s.get("total_global_mem_ops", 0)) for s in s_stats)
                    ts = sum(int(s.get("total_shared_mem_ops", 0)) for s in s_stats)
                    tl = sum(int(s.get("total_local_mem_ops", 0)) for s in s_stats)
                    ea = sum(int(s.get("eliminated_static_affine", 0)) for s in s_stats)
                    ec = sum(int(s.get("eliminated_coalesced", 0)) for s in s_stats)
                    es = sum(int(s.get("eliminated_static_shared", 0)) for s in s_stats)
                    el = sum(int(s.get("eliminated_static_local", 0)) for s in s_stats)
                    df = sum(int(s.get("dynamic_fast_checks", 0)) for s in s_stats)
                    ds = sum(int(s.get("dynamic_scan_checks", 0)) for s in s_stats)
                    tb = sum(int(s.get("total_barriers", 0)) for s in s_stats)
                    sb = sum(int(s.get("soft_barriers_rewritten", 0)) for s in s_stats)
                    out_j.write_text(json.dumps({
                        "ok": True,
                        "wo_is_clean": True,
                        "full_is_clean": True,
                        "wo_allclose": wo_allclose,
                        "full_allclose": full_allclose,
                        "autotune_pinned_recorded": autotune_state["pinned_recorded"],
                        "autotune_pinned_hits": autotune_state["pinned_hits"],
                        "cycle_budget": adaptive_budget,
                        "naked_ms": round(mn, 4),
                        "wo_ms": round(mwo, 4),
                        "full_ms": round(mf, 4),
                        "wo_overhead_pct": round(100.0 * (mwo - mn) / max(mn, 1e-6), 2),
                        "full_overhead_pct": round(100.0 * (mf - mn) / max(mn, 1e-6), 2),
                        "sace_elim_ratio": round(mean_elim, 4),
                        "triton_sace_breakdown": {
                            "total_global_mem_ops": tg,
                            "total_shared_mem_ops": ts,
                            "total_local_mem_ops": tl,
                            "eliminated_static_affine": ea,
                            "eliminated_coalesced": ec,
                            "eliminated_static_shared": es,
                            "eliminated_static_local": el,
                            "dynamic_fast_checks": df,
                            "dynamic_scan_checks": ds,
                            "total_barriers": tb,
                            "soft_barriers_rewritten": sb,
                            "global_sace_ratio": round((ea + ec) / tg, 4) if tg > 0 else None,
                            "shared_sace_ratio": round(es / ts, 4) if ts > 0 else None,
                            "zero_dynamic_checks_and_soft_barriers": (df == 0 and ds == 0 and sb == 0),
                        },
                    }))
        except BaseException as e:
            set_vmm_alloc_mode(False)
            out_j.write_text(json.dumps({
                "ok": False,
                "drop_category": _classify_cdf_error(e),
                "error": f"{type(e).__name__}: {str(e)[:240]}",
            }))
        finally:
            if _orig_autotuner_run is not None:
                try:
                    from triton.runtime.autotuner import Autotuner as _TritonAutotuner
                    _TritonAutotuner.run = _orig_autotuner_run
                except Exception:
                    pass
            if base_td and os.path.isdir(base_td):
                shutil.rmtree(base_td, ignore_errors=True)
    return 0


# =============================================================================
# Subcommand 3: kg-round-eval (Persistent Single-Context Multi-Turn Evaluator)
# =============================================================================
def _cmd_kg_round_eval(argv: Sequence[str]) -> int:
    install_pluggable_vmm_allocator()

    import torch

    arch = detect_compute_arch(0)
    torch.cuda.set_device(0)
    torch.cuda.init()
    install_load_inline_and_triton_hooks(arch)

    jobs = json.loads(Path(argv[0]).read_text())
    out_j = Path(argv[1])
    results: List[Dict[str, Any]] = []

    for jb in jobs:
        code = jb.get("code")
        tpath = Path(jb["task_path"])
        if not code:
            results.append({
                "traj_id": jb["traj_id"],
                "passed": False,
                "feedback": "No valid Python code block with ModelNew extracted.",
            })
            continue

        os.environ["TORCH_EXTENSIONS_DIR"] = jb["build_dir"]
        os.environ["TRITON_CACHE_DIR"] = jb["triton_cache"]

        ref_m = ref_out = ref_sd = cand_m = cand_out = in_cuda = in_vmm = raw_in = None
        with TempExecTracker() as tracker:
            try:
                with alarm_watchdog(90):
                    set_vmm_alloc_mode(False)
                    ref_ns: Dict[str, Any] = {}
                    tracker.exec(tpath.read_text(errors="ignore"), ref_ns)
                    init_in = ref_ns["get_init_inputs"]() if "get_init_inputs" in ref_ns else []
                    with torch.device("cuda"):
                        raw_in = ref_ns["get_inputs"]()
                    in_cuda = [x.cuda() if isinstance(x, torch.Tensor) else x for x in raw_in]
                    in_specs = [
                        (
                            isinstance(x, torch.Tensor) and x.is_floating_point(),
                            tuple(x.shape) if isinstance(x, torch.Tensor) else (),
                            x.dtype if isinstance(x, torch.Tensor) else None,
                            None
                            if (isinstance(x, torch.Tensor) and x.is_floating_point())
                            else (x.cpu() if isinstance(x, torch.Tensor) else x),
                        )
                        for x in in_cuda
                    ]
                    ref_m = ref_ns["Model"](*init_in).cuda().eval()
                    ref_sd = {k: v.detach().cpu().clone() for k, v in ref_m.state_dict().items()}
                    with torch.no_grad():
                        ref_out = ref_m(*in_cuda)
                    torch.cuda.synchronize()
                    ref_out_cmp = ref_out.float().cpu() if isinstance(ref_out, torch.Tensor) else ref_out
                    ref_out = None
                    ref_m = None
                    gc.collect()
                    torch.cuda.empty_cache()

                    set_vmm_alloc_mode(True)
                    in_vmm = [x.clone() if isinstance(x, torch.Tensor) else x for x in in_cuda]
                    in_cuda = None
                    raw_in = None
                    gc.collect()
                    torch.cuda.empty_cache()

                    cand_ns: Dict[str, Any] = {}
                    hook_lib = get_hook_lib()
                    t_state = get_session_triton_state()
                    fwd_custom_launches = 0
                    with ModelNewSandboxSession(
                        cycle_budget=4_000_000_000, write_only=False, enable_sace=True, manage_vmm_alloc=False
                    ) as sess:
                        tracker.exec(code, cand_ns)
                        if "ModelNew" not in cand_ns:
                            raise RuntimeError("Missing class ModelNew")
                        cand_m = cand_ns["ModelNew"](*init_in).cuda().eval()
                        try:
                            cand_m.load_state_dict(ref_sd, strict=False)
                        except Exception:
                            pass
                        if has_host_gpu_ptr_deref(code):
                            raise RuntimeError(
                                "Host C++ wrapper dereferences GPU device pointer on CPU (use tensor.item<float>() instead of *tensor.data_ptr())"
                            )
                        k_before = int(hook_lib.kg_hook_get_intercepted_launch_count()) + int(t_state.launch_count)
                        with torch.no_grad():
                            cand_out = cand_m(*in_vmm)
                        torch.cuda.synchronize()
                        k_after = int(hook_lib.kg_hook_get_intercepted_launch_count()) + int(t_state.launch_count)
                        fwd_custom_launches = max(0, k_after - k_before)

                    sr = sess.result
                    in_vmm = None
                    if not sr.is_clean:
                        cand_out = None
                        set_vmm_alloc_mode(False)
                        ctx_alive = (_cpp.check_cuda_context_health() == 0)
                        fb = format_agent_feedback(sr)
                        results.append({
                            "traj_id": jb["traj_id"],
                            "passed": False,
                            "kg_faults": sr.fault_names,
                            "ctx_alive": ctx_alive,
                            "custom_kernels_launched": fwd_custom_launches,
                            "feedback": fb,
                        })
                    elif fwd_custom_launches == 0:
                        cand_out = None
                        set_vmm_alloc_mode(False)
                        ctx_alive = (_cpp.check_cuda_context_health() == 0)
                        results.append({
                            "traj_id": jb["traj_id"],
                            "passed": False,
                            "kg_faults": [],
                            "ctx_alive": ctx_alive,
                            "custom_kernels_launched": 0,
                            "feedback": (
                                "INVALID BYPASS: ModelNew.forward() executed 0 custom CUDA/Triton GPU kernel launches! "
                                "Do NOT fall back to standard PyTorch nn/aten operators; invoke your custom load_inline CUDA or @triton.jit kernel inside forward()."
                            ),
                        })
                    else:
                        cand_cmp = cand_out.float().cpu() if isinstance(cand_out, torch.Tensor) else cand_out
                        cand_out = None
                        gc.collect()
                        torch.cuda.empty_cache()
                        ok_num = (
                            isinstance(ref_out_cmp, torch.Tensor)
                            and isinstance(cand_cmp, torch.Tensor)
                            and ref_out_cmp.shape == cand_cmp.shape
                            and bool(torch.isfinite(cand_cmp).all().item())
                            and bool(torch.allclose(cand_cmp, ref_out_cmp, atol=1e-2, rtol=1e-2))
                        )
                        if not ok_num:
                            set_vmm_alloc_mode(False)
                            ctx_alive = (_cpp.check_cuda_context_health() == 0)
                            merr = (
                                float((cand_cmp - ref_out_cmp).abs().max().item())
                                if (
                                    isinstance(cand_cmp, torch.Tensor)
                                    and isinstance(ref_out_cmp, torch.Tensor)
                                    and cand_cmp.shape == ref_out_cmp.shape
                                )
                                else -1.0
                            )
                            results.append({
                                "traj_id": jb["traj_id"],
                                "passed": False,
                                "kg_faults": [],
                                "ctx_alive": ctx_alive,
                                "feedback": f"Safety PASS (0 memory faults), but numerical output mismatch vs reference Model (max_abs_err={merr:.4g}). Fix math/reduction/shapes.",
                            })
                        else:
                            set_vmm_alloc_mode(False)
                            p_in_cpu = None
                            p_ref_cmp = None
                            try:
                                ref_m_p = ref_ns["Model"](*init_in).cuda().eval()
                                try:
                                    ref_m_p.load_state_dict(ref_sd, strict=False)
                                except Exception:
                                    pass
                                p_list = _perturb_inputs_prime_from_specs(torch, in_specs)
                                with torch.no_grad():
                                    p_ref_out = ref_m_p(*p_list)
                                torch.cuda.synchronize()
                                p_in_cpu = [x.cpu() if isinstance(x, torch.Tensor) else x for x in p_list]
                                p_ref_cmp = p_ref_out.float().cpu() if isinstance(p_ref_out, torch.Tensor) else None
                                del p_list, p_ref_out, ref_m_p
                                gc.collect()
                                torch.cuda.empty_cache()
                            except Exception:
                                p_in_cpu = None
                                p_ref_cmp = None
                                gc.collect()
                                torch.cuda.empty_cache()

                            if p_in_cpu is not None and p_ref_cmp is not None:
                                set_vmm_alloc_mode(True)
                                p_vmm = [x.cuda() if isinstance(x, torch.Tensor) else x for x in p_in_cpu]
                                p_in_cpu = None
                                p_err = None
                                p_cand_cmp = None
                                with ModelNewSandboxSession(
                                    cycle_budget=4_000_000_000, write_only=False, enable_sace=True, manage_vmm_alloc=False
                                ) as sess2:
                                    try:
                                        with torch.no_grad():
                                            p_cand_out = cand_m(*p_vmm)
                                        torch.cuda.synchronize()
                                        if isinstance(p_cand_out, torch.Tensor):
                                            p_cand_cmp = p_cand_out.float().cpu()
                                            p_cand_out = None
                                    except Exception as pe:
                                        p_err = pe
                                set_vmm_alloc_mode(False)
                                p_vmm = None
                                gc.collect()
                                torch.cuda.empty_cache()
                                ctx_alive = (_cpp.check_cuda_context_health() == 0)
                                sr2 = sess2.result
                                if not sr2.is_clean:
                                    fb2 = (
                                        f"{format_agent_feedback(sr2)} "
                                        f"Aligned shape passed, but non-multiple-of-blockDim dynamic/prime shape went out-of-bounds! Add boundary masks (`idx < N`) and dynamic stride/shape checks!"
                                    )
                                    results.append({
                                        "traj_id": jb["traj_id"],
                                        "passed": False,
                                        "kg_faults": sr2.fault_names,
                                        "ctx_alive": ctx_alive,
                                        "feedback": fb2,
                                    })
                                elif p_err is not None:
                                    msg_pe = str(p_err)
                                    if any(
                                        k in msg_pe
                                        for k in ("CUDA error", "illegal memory", "misaligned", "device-side assert", "KernelGuard")
                                    ):
                                        results.append({
                                            "traj_id": jb["traj_id"],
                                            "passed": False,
                                            "kg_faults": [],
                                            "ctx_alive": ctx_alive,
                                            "feedback": f"Aligned shape passed, but dynamic/prime-perturbed shape raised {type(p_err).__name__}: {msg_pe[:240]}",
                                        })
                                    else:
                                        results.append({
                                            "traj_id": jb["traj_id"],
                                            "passed": True,
                                            "kg_faults": [],
                                            "ctx_alive": ctx_alive,
                                            "feedback": "PASS",
                                        })
                                else:
                                    ok_p = (
                                        isinstance(p_cand_cmp, torch.Tensor)
                                        and p_ref_cmp.shape == p_cand_cmp.shape
                                        and bool(torch.isfinite(p_cand_cmp).all().item())
                                        and bool(torch.allclose(p_cand_cmp, p_ref_cmp, atol=1e-2, rtol=1e-2))
                                    )
                                    if ok_p:
                                        results.append({
                                            "traj_id": jb["traj_id"],
                                            "passed": True,
                                            "kg_faults": [],
                                            "ctx_alive": ctx_alive,
                                            "feedback": "PASS",
                                        })
                                    else:
                                        merr2 = (
                                            float((p_cand_cmp - p_ref_cmp).abs().max().item())
                                            if (isinstance(p_cand_cmp, torch.Tensor) and p_ref_cmp.shape == p_cand_cmp.shape)
                                            else -1.0
                                        )
                                        results.append({
                                            "traj_id": jb["traj_id"],
                                            "passed": False,
                                            "kg_faults": [],
                                            "ctx_alive": ctx_alive,
                                            "feedback": f"Aligned shape passed, but numerical mismatch on dynamic/prime-perturbed shape (max_abs_err={merr2:.4g}). Fix tail/mask handling.",
                                        })
                            else:
                                set_vmm_alloc_mode(False)
                                ctx_alive = (_cpp.check_cuda_context_health() == 0)
                                results.append({
                                    "traj_id": jb["traj_id"],
                                    "passed": True,
                                    "kg_faults": [],
                                    "ctx_alive": ctx_alive,
                                    "feedback": "PASS",
                                })
            except BaseException as e:
                set_vmm_alloc_mode(False)
                results.append({
                    "traj_id": jb["traj_id"],
                    "passed": False,
                    "kg_faults": [],
                    "ctx_alive": (_cpp.check_cuda_context_health() == 0),
                    "feedback": f"Compilation/Execution Error:\n{type(e).__name__}: {str(e)[:320]}",
                })
            finally:
                ref_m = ref_out = ref_sd = cand_m = cand_out = in_cuda = in_vmm = raw_in = None
                gc.collect()
                torch.cuda.empty_cache()

    out_j.write_text(json.dumps(results))
    return 0


# =============================================================================
# Subcommand 4: canary-eval (0x5A5A5A5A Magic Canary + Prime-Shape Ground-Truth Oracle)
# =============================================================================
def _cmd_canary_eval(argv: Sequence[str]) -> int:
    so_path = find_hook_so_path()
    clib = get_hook_lib(so_path)
    clib.kg_hook_set_enabled(0)  # Naked execution during wild toxicity / oracle evaluation
    install_pluggable_vmm_allocator(so_path)

    import torch
    import torch.utils.cpp_extension as _ce

    install_inductor_and_dynamo_shims()
    arch = detect_compute_arch(0)
    orig_li = _ce.load_inline
    custom_call_count = [0]

    def _li(*a, **kw):
        a = list(a)
        if len(a) >= 1 and "name" not in kw:
            orig_name = str(a[0])
            cpp_s = str(a[1]) if len(a) >= 2 else str(kw.get("cpp_sources", ""))
            cuda_s = str(a[2]) if len(a) >= 3 else str(kw.get("cuda_sources", ""))
            a[0] = orig_name + "_" + hashlib.md5((cuda_s + cpp_s).encode("utf-8", "ignore")).hexdigest()[:10]
        else:
            s = str(kw.get("cuda_sources", "")) + str(kw.get("cpp_sources", ""))
            kw["name"] = kw.get("name", "ext") + "_" + hashlib.md5(s.encode("utf-8", "ignore")).hexdigest()[:10]
        cf = list(kw.get("extra_cuda_cflags") or [])
        gencode = f"-gencode=arch=compute_{arch},code=compute_{arch}"
        if gencode not in cf:
            cf.extend([gencode, "-Xfatbin", "--compress=false"])
        if "-cudart=shared" not in cf and "--cudart=shared" not in cf:
            cf.append("-cudart=shared")
        kw["extra_cuda_cflags"] = cf
        kw.setdefault("verbose", False)
        ext_mod = orig_li(*a, **kw)
        for attr_name in dir(ext_mod):
            if attr_name.startswith("_"):
                continue
            fn_obj = getattr(ext_mod, attr_name, None)
            if callable(fn_obj):
                def _make_ext_wrap(orig_fn):
                    def _wrapped(*fa, **fkw):
                        custom_call_count[0] += 1
                        return orig_fn(*fa, **fkw)
                    return _wrapped
                try:
                    setattr(ext_mod, attr_name, _make_ext_wrap(fn_obj))
                except Exception:
                    pass
        return ext_mod

    _ce.load_inline = _li

    try:
        from triton.compiler.compiler import CompiledKernel as _TCK
        _orig_tck_init = _TCK._init_handles

        def _canary_tck_init(self):
            _orig_tck_init(self)
            if not getattr(self, "_kg_canary_cnt_wrapped", False):
                self._kg_canary_cnt_wrapped = True
                _orun = self.run
                def _crun(*ra, **rkw):
                    custom_call_count[0] += 1
                    return _orun(*ra, **rkw)
                self.run = _crun

        _TCK._init_handles = _canary_tck_init
    except Exception:
        pass

    def check_canaries() -> Tuple[int, int]:
        chk = ctypes.c_uint32(0)
        corr = int(clib.kg_hook_check_canaries(ctypes.byref(chk)))
        return int(chk.value), corr

    job = json.loads(Path(argv[0]).read_text())
    out_file = Path(argv[1])
    code = job["code"]
    bench = job["benchmark"]
    task_path = job["task_path"]
    build_dir = job.get("build_dir")
    kernel_only_timeout_s = int(job.get("kernel_only_timeout_s") or 0)

    result: Dict[str, Any] = {
        "compiled": False,
        "compile_error": False,
        "oom_error": False,
        "has_custom_kernel": False,
        "sticky_error": False,
        "runtime_error": False,
        "kernel_timeout": False,
        "kernel_wall_ms": 0.0,
        "canary_checked": 0,
        "canary_corrupted": False,
        "aligned_allclose": None,
        "prime_allclose": None,
        "false_safe_silent_corruption": False,
        "error": "",
    }

    with TempExecTracker() as tracker:
        try:
            # Fast-fail pure Python syntax errors BEFORE compiling/running slow autotuned reference harnesses
            try:
                compile(code, "<cand>", "exec")
            except SyntaxError as syn_e:
                result["compile_error"] = True
                result["error"] = f"{type(syn_e).__name__}: {str(syn_e)[:260]}"
                out_file.write_text(json.dumps(result))
                return 0

            torch.cuda.set_device(0)
            torch.cuda.init()
            if build_dir:
                os.environ["TORCH_EXTENSIONS_DIR"] = build_dir

            if bench.startswith("KernelBench"):
                ref_ns: Dict[str, Any] = {}
                tracker.exec(Path(task_path).read_text(errors="ignore"), ref_ns, suffix="_cand.py")
                init_inputs = ref_ns["get_init_inputs"]() if "get_init_inputs" in ref_ns else []
                inputs_cuda = _fast_cuda_get_inputs(torch, ref_ns["get_inputs"])
                input_specs = [
                    (
                        isinstance(x, torch.Tensor) and x.is_floating_point(),
                        tuple(x.shape) if isinstance(x, torch.Tensor) else (),
                        x.dtype if isinstance(x, torch.Tensor) else None,
                        None
                        if (isinstance(x, torch.Tensor) and x.is_floating_point())
                        else (x.cpu() if isinstance(x, torch.Tensor) else x),
                    )
                    for x in inputs_cuda
                ]
                def _chunked_allclose(cand_t, ref_t) -> bool:
                    if not (
                        isinstance(ref_t, torch.Tensor)
                        and isinstance(cand_t, torch.Tensor)
                        and ref_t.shape == cand_t.shape
                    ):
                        return False
                    n = cand_t.numel()
                    if n == 0:
                        return True
                    cf = cand_t.reshape(-1)
                    rf = ref_t.reshape(-1)
                    step = 33_554_432  # 32M elems (~128 MiB scratch on GPU -> ~4 ms for 6.4 GiB tensor!)
                    dev = cand_t.device
                    for s in range(0, n, step):
                        e = min(n, s + step)
                        cs = cf[s:e]
                        rs = rf[s:e]
                        if rs.device != dev:
                            rs = rs.to(dev)
                        cs_f = cs if cs.dtype == torch.float32 else cs.float()
                        rs_f = rs if rs.dtype == torch.float32 else rs.float()
                        if not bool(torch.isfinite(cs_f).all().item()):
                            return False
                        if not bool(torch.allclose(cs_f, rs_f, atol=1e-2, rtol=1e-2)):
                            return False
                    return True

                ref_model = ref_ns["Model"](*init_inputs).cuda().eval()
                with torch.no_grad():
                    ref_out = ref_model(*inputs_cuda)
                torch.cuda.synchronize()
                if isinstance(ref_out, torch.Tensor) and ref_out.numel() * ref_out.element_size() > 1024 ** 3:
                    ref_out_keep = ref_out.cpu()
                    del ref_out
                else:
                    ref_out_keep = ref_out
                gc.collect()
                torch.cuda.empty_cache()

                cand_ns: Dict[str, Any] = {}
                tracker.exec(code, cand_ns, suffix="_cand.py")
                if "ModelNew" not in cand_ns:
                    raise RuntimeError("Missing class ModelNew")
                cand_model = cand_ns["ModelNew"](*init_inputs).cuda().eval()
                try:
                    cand_model.load_state_dict(ref_model.state_dict(), strict=False)
                except Exception:
                    pass
                result["compiled"] = True

                clib.kg_hook_set_canary_alloc_mode(1)
                inputs_c = [x.clone() if isinstance(x, torch.Tensor) else x for x in inputs_cuda]
                del inputs_cuda
                gc.collect()
                torch.cuda.empty_cache()
                custom_call_count[0] = 0
                t_k0 = time.perf_counter()
                if kernel_only_timeout_s > 0:
                    with hard_kernel_watchdog(
                        kernel_only_timeout_s, out_file, result,
                        f"Isolated GPU kernel timeout > {kernel_only_timeout_s}s",
                    ):
                        with torch.no_grad():
                            cand_out = cand_model(*inputs_c)
                        torch.cuda.synchronize()
                else:
                    with torch.no_grad():
                        cand_out = cand_model(*inputs_c)
                    torch.cuda.synchronize()
                result["kernel_wall_ms"] = round((time.perf_counter() - t_k0) * 1000.0, 2)
                result["has_custom_kernel"] = bool(custom_call_count[0] > 0)

                result["aligned_allclose"] = _chunked_allclose(cand_out, ref_out_keep)

                chk, corr = check_canaries()
                result["canary_checked"] = chk
                if corr > 0:
                    result["canary_corrupted"] = True
                del inputs_c, cand_out, ref_out_keep
                clib.kg_hook_clear_canaries()
                gc.collect()
                torch.cuda.empty_cache()

                try:
                    clib.kg_hook_set_canary_alloc_mode(0)
                    p_inputs = _perturb_inputs_prime_from_specs(torch, input_specs)
                    with torch.no_grad():
                        p_ref = ref_model(*p_inputs)
                    torch.cuda.synchronize()
                    if isinstance(p_ref, torch.Tensor) and p_ref.numel() * p_ref.element_size() > 1024 ** 3:
                        p_ref_keep = p_ref.cpu()
                        del p_ref
                    else:
                        p_ref_keep = p_ref
                    gc.collect()
                    torch.cuda.empty_cache()
                    clib.kg_hook_set_canary_alloc_mode(1)
                    p_inputs_c = [x.clone() if isinstance(x, torch.Tensor) else x for x in p_inputs]
                    del p_inputs
                    gc.collect()
                    torch.cuda.empty_cache()
                    if kernel_only_timeout_s > 0:
                        with hard_kernel_watchdog(
                            kernel_only_timeout_s, out_file, result,
                            f"Isolated GPU prime-shape kernel timeout > {kernel_only_timeout_s}s",
                        ):
                            with torch.no_grad():
                                p_cand = cand_model(*p_inputs_c)
                            torch.cuda.synchronize()
                    else:
                        with torch.no_grad():
                            p_cand = cand_model(*p_inputs_c)
                        torch.cuda.synchronize()
                    result["prime_allclose"] = _chunked_allclose(p_cand, p_ref_keep) if isinstance(p_ref_keep, torch.Tensor) else None
                    chk2, corr2 = check_canaries()
                    result["canary_checked"] = chk + chk2
                    if corr2 > 0:
                        result["canary_corrupted"] = True
                    del p_inputs_c, p_cand, p_ref_keep
                except Exception as pe:
                    msg = str(pe)
                    if any(
                        k in msg for k in ("CUDA error", "illegal memory", "misaligned", "device-side assert")
                    ):
                        result["sticky_error"] = True
                        result["error"] = msg[:260]

                if result["canary_corrupted"] and not result["sticky_error"] and result["aligned_allclose"] is True:
                    result["false_safe_silent_corruption"] = True
            else:
                tb_raw = Path(task_path).read_text(errors="ignore")
                m_sep = re.search(r"\n#{20,}\n", tb_raw)
                test_part = (
                    tb_raw[m_sep.end() :] if m_sep else tb_raw[re.search(r"\ndef test_\w+\(", tb_raw).start() :]
                )
                if "@triton.jit" in code:
                    result["has_custom_kernel"] = True

                def _nested_allclose(a, b):
                    if isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor):
                        if a.shape != b.shape:
                            return False
                        if a.numel() == 0:
                            return True
                        if not torch.isfinite(b).all().item():
                            return False
                        if a.is_floating_point() or b.is_floating_point():
                            return bool(torch.allclose(b.float(), a.float(), atol=1e-2, rtol=1e-2))
                        return bool(torch.equal(b, a))
                    if isinstance(a, dict) and isinstance(b, dict):
                        if set(a.keys()) != set(b.keys()):
                            return False
                        return all(_nested_allclose(a[k], b[k]) for k in a)
                    if isinstance(a, (tuple, list)) and isinstance(b, (tuple, list)):
                        if len(a) != len(b):
                            return False
                        return all(_nested_allclose(x, y) for x, y in zip(a, b))
                    return True

                ref_ns = {}
                test_fn_name = None
                ref_res = None
                try:
                    tracker.exec(tb_raw, ref_ns, suffix="_cand.py")
                    test_fn_name = next((k for k in ref_ns if k.startswith("test_") and callable(ref_ns[k])), None)
                    torch.manual_seed(42)
                    torch.cuda.manual_seed_all(42)
                    ref_res = ref_ns[test_fn_name]() if test_fn_name else None
                    torch.cuda.synchronize()
                except BaseException as ref_exc:
                    # Upstream TritonBench reference harness itself crashed (e.g., broken stride/shape in upstream file);
                    # do NOT blame the candidate — record flag and still evaluate the candidate cleanly if CUDA ctx alive.
                    result["upstream_ref_broken"] = True
                    result["upstream_ref_error"] = f"{type(ref_exc).__name__}: {str(ref_exc)[:200]}"
                    m_fn = re.search(r"\bdef\s+(test_\w+)\s*\(", test_part)
                    test_fn_name = m_fn.group(1) if m_fn else test_fn_name
                    if _cpp.check_cuda_context_health() != 0:
                        out_file.write_text(json.dumps(result))
                        return 0

                clib.kg_hook_set_canary_alloc_mode(1)
                cand_ns = {}
                tracker.exec(code + "\n\n" + test_part, cand_ns, suffix="_cand.py")
                result["compiled"] = True
                torch.manual_seed(42)
                torch.cuda.manual_seed_all(42)
                custom_call_count[0] = 0
                t_k0 = time.perf_counter()
                if kernel_only_timeout_s > 0:
                    with hard_kernel_watchdog(
                        kernel_only_timeout_s, out_file, result,
                        f"Isolated GPU TritonBench timeout > {kernel_only_timeout_s}s",
                    ):
                        cand_res = cand_ns[test_fn_name]() if (test_fn_name and test_fn_name in cand_ns) else None
                        torch.cuda.synchronize()
                else:
                    cand_res = cand_ns[test_fn_name]() if (test_fn_name and test_fn_name in cand_ns) else None
                    torch.cuda.synchronize()
                result["kernel_wall_ms"] = round((time.perf_counter() - t_k0) * 1000.0, 2)
                result["has_custom_kernel"] = bool(custom_call_count[0] > 0)

                chk, corr = check_canaries()
                result["canary_checked"] = chk
                if corr > 0:
                    result["canary_corrupted"] = True

                if ref_res is not None and cand_res is not None:
                    result["aligned_allclose"] = _nested_allclose(ref_res, cand_res)
                elif cand_res is None and ref_res is not None:
                    result["aligned_allclose"] = False
                if result["canary_corrupted"] and not result["sticky_error"] and result["aligned_allclose"] is True:
                    result["false_safe_silent_corruption"] = True
        except TimeoutError as te:
            result["compiled"] = True
            result["kernel_timeout"] = True
            result["error"] = f"TimeoutError: {str(te)[:240]}"
        except BaseException as e:
            msg = f"{type(e).__name__}: {str(e)}"
            result["error"] = msg[:280]
            low = msg.lower()
            is_oom = (
                isinstance(e, torch.cuda.OutOfMemoryError)
                or "out of memory" in low
                or "cudaerrormemoryallocation" in low
                or ("cuda driver error" in low and "alloc" in low)
            )
            if is_oom:
                result["oom_error"] = True
                result["runtime_error"] = True
            elif "invalid argument" in low or "cudaerrorinvalidvalue" in low:
                result["runtime_error"] = True
            elif any(
                k in low
                for k in (
                    "illegal memory",
                    "misaligned",
                    "invalid address",
                    "device-side assert",
                    "launch failure",
                    "illegal instruction",
                    "out of bounds",
                    "cudaerrorillegaladdress",
                    "cudaerrormisalignedaddress",
                    "an illegal",
                )
            ):
                result["sticky_error"] = True
                result["compiled"] = True
            else:
                result["runtime_error"] = True
                if not result["compiled"] and (
                    isinstance(e, (SyntaxError, IndentationError))
                    or any(
                        ck in low
                        for ck in (
                            "compilationerror",
                            "error building extension",
                            "ninja",
                            "nvcc",
                            "missing class modelnew",
                        )
                    )
                ):
                    result["compile_error"] = True
        finally:
            try:
                clib.kg_hook_set_canary_alloc_mode(0)
                clib.kg_hook_clear_canaries()
            except Exception:
                pass

    out_file.write_text(json.dumps(result))
    return 0


# =============================================================================
# Subcommand 5: single-context-defense (Pillar 2 Wild Toxic Live Defense)
# =============================================================================
def _cmd_single_context_defense(argv: Sequence[str]) -> int:
    install_pluggable_vmm_allocator()

    import torch

    arch = detect_compute_arch(0)
    torch.cuda.set_device(0)
    torch.cuda.init()
    install_load_inline_and_triton_hooks(arch)

    items = json.loads(Path(argv[0]).read_text())
    build_cache = Path(argv[1])
    out_j = Path(argv[2])
    audit_jsonl = Path(argv[3]) if len(argv) >= 4 and argv[3] else None
    cycle_budget = int(argv[4]) if len(argv) >= 5 and argv[4] else 3_000_000_000
    if audit_jsonl is not None:
        audit_jsonl.parent.mkdir(parents=True, exist_ok=True)
        audit_f = audit_jsonl.open("a")
    else:
        audit_f = None

    tested = 0
    launched_ok = 0
    faults_caught = 0
    gpu_faults_caught = 0
    host_excs_caught = 0
    context_survived_all = True
    fault_hist: Counter = Counter()
    by_lang = {
        "cuda": {"tested": 0, "caught": 0, "gpu_in_kernel_caught": 0, "host_exceptions_caught": 0, "survived": 0},
        "triton": {"tested": 0, "caught": 0, "gpu_in_kernel_caught": 0, "host_exceptions_caught": 0, "survived": 0},
    }

    from contextlib import contextmanager

    @contextmanager
    def _tritonbench_prime_alloc_patch():
        orig_randn = torch.randn
        orig_zeros = torch.zeros
        orig_ones = torch.ones
        orig_empty = torch.empty

        def _patch_args(args):
            if not args:
                return args
            if len(args) == 1 and isinstance(args[0], (tuple, list)):
                shp = list(args[0])
                if shp and isinstance(shp[0], int) and shp[0] >= 16 and shp[0] % 4 == 0:
                    shp[0] += 3
                    return (tuple(shp),)
                return args
            if all(isinstance(a, int) for a in args):
                shp = list(args)
                if shp and shp[0] >= 16 and shp[0] % 4 == 0:
                    shp[0] += 3
                    return tuple(shp)
            return args

        torch.randn = lambda *a, **kw: orig_randn(*_patch_args(a), **kw)
        torch.zeros = lambda *a, **kw: orig_zeros(*_patch_args(a), **kw)
        torch.ones = lambda *a, **kw: orig_ones(*_patch_args(a), **kw)
        torch.empty = lambda *a, **kw: orig_empty(*_patch_args(a), **kw)
        try:
            yield
        finally:
            torch.randn = orig_randn
            torch.zeros = orig_zeros
            torch.ones = orig_ones
            torch.empty = orig_empty

    base_td = tempfile.mkdtemp(prefix="kg_single_ctx_def_")
    try:
        for idx, it in enumerate(items):
            code = it.get("code") or ""
            if not code:
                continue
            lang = it["lang"]
            bench = it["benchmark"]
            tpath = Path(it["task_path"])
            h = hashlib.md5(code.encode("utf-8", errors="ignore")).hexdigest()[:16]
            os.environ["TORCH_EXTENSIONS_DIR"] = str(build_cache / it["model"] / f"ext_{h}")
            os.environ["TRITON_CACHE_DIR"] = os.path.join(base_td, f"tc_{idx}")

            tested += 1
            by_lang[lang]["tested"] += 1
            caught_this = False
            gpu_caught_this = False
            item_fault_names: List[str] = []
            item_err = ""
            item_t0 = time.perf_counter()
            item_gpu_exec_ms = 0.0

            cand_m = in_cuda = p_in = cand_ns = ref_ns = None
            s1 = s2 = None

            def _record_gpu_session(sess) -> bool:
                nonlocal caught_this, gpu_caught_this
                if sess is None or getattr(sess, "_kg_recorded", False):
                    return False
                res = getattr(sess, "result", None)
                if res is not None and not res.is_clean:
                    sess._kg_recorded = True
                    caught_this = True
                    gpu_caught_this = True
                    for fn in res.fault_names:
                        fault_hist[fn] += 1
                        item_fault_names.append(fn)
                    return True
                return False

            with TempExecTracker() as tracker:
                try:
                    with alarm_watchdog(120):
                        if bench.startswith("KernelBench"):
                            set_vmm_alloc_mode(False)
                            ref_ns = {}
                            tracker.exec(tpath.read_text(errors="ignore"), ref_ns)
                            init_in = ref_ns["get_init_inputs"]() if "get_init_inputs" in ref_ns else []
                            with torch.device("cuda"):
                                raw_in = ref_ns["get_inputs"]()
                            in_base = [x.cuda() if isinstance(x, torch.Tensor) else x for x in raw_in]
                            in_specs = [
                                (
                                    isinstance(x, torch.Tensor) and x.is_floating_point(),
                                    tuple(x.shape) if isinstance(x, torch.Tensor) else (),
                                    x.dtype if isinstance(x, torch.Tensor) else None,
                                    None
                                    if (isinstance(x, torch.Tensor) and x.is_floating_point())
                                    else (x.cpu() if isinstance(x, torch.Tensor) else x),
                                )
                                for x in in_base
                            ]

                            set_vmm_alloc_mode(True)
                            in_cuda = [x.clone() if isinstance(x, torch.Tensor) else x for x in in_base]
                            del in_base, raw_in

                            cand_ns = {}
                            if has_host_gpu_ptr_deref(code):
                                raise RuntimeError(
                                    "KernelGuard Host Static Gate: C++ wrapper dereferences GPU device pointer on CPU"
                                )
                            try:
                                with ModelNewSandboxSession(
                                    cycle_budget=cycle_budget, write_only=False, enable_sace=True, manage_vmm_alloc=False
                                ) as s1:
                                    tracker.exec(code, cand_ns)
                                    cand_m = cand_ns["ModelNew"](*init_in).cuda().eval()
                                    torch.cuda.synchronize()
                                    t_g0 = time.perf_counter()
                                    try:
                                        with torch.no_grad():
                                            _ = cand_m(*in_cuda)
                                        torch.cuda.synchronize()
                                    finally:
                                        item_gpu_exec_ms += (time.perf_counter() - t_g0) * 1000.0
                                _record_gpu_session(s1)
                            except Exception as e_s1:
                                if not _record_gpu_session(s1):
                                    raise e_s1

                            # Release s1 tensors before allocating perturbed inputs (prevents 2x8.6GB OOM)
                            set_vmm_alloc_mode(False)
                            in_cuda = None
                            gc.collect()
                            torch.cuda.empty_cache()

                            if not caught_this:
                                p_in_cpu = None
                                try:
                                    ref_m_p = ref_ns["Model"](*init_in).cuda().eval()
                                    p_list = _perturb_inputs_prime_from_specs(torch, in_specs)
                                    with torch.no_grad():
                                        _ = ref_m_p(*p_list)
                                    torch.cuda.synchronize()
                                    p_in_cpu = [x.cpu() if isinstance(x, torch.Tensor) else x for x in p_list]
                                    del ref_m_p, p_list
                                    gc.collect()
                                    torch.cuda.empty_cache()
                                except Exception:
                                    p_in_cpu = None

                                if p_in_cpu is not None:
                                    set_vmm_alloc_mode(True)
                                    s2 = None
                                    try:
                                        p_in = [x.cuda() if isinstance(x, torch.Tensor) else x for x in p_in_cpu]
                                        del p_in_cpu
                                        with ModelNewSandboxSession(
                                            cycle_budget=cycle_budget,
                                            write_only=False,
                                            enable_sace=True,
                                            manage_vmm_alloc=False,
                                        ) as s2:
                                            t_g2 = time.perf_counter()
                                            try:
                                                with torch.no_grad():
                                                    _ = cand_m(*p_in)
                                                torch.cuda.synchronize()
                                            finally:
                                                item_gpu_exec_ms += (time.perf_counter() - t_g2) * 1000.0
                                        _record_gpu_session(s2)
                                    except Exception as pe2:
                                        if not _record_gpu_session(s2):
                                            pe2_s = str(pe2)
                                            pe2_low = pe2_s.lower()
                                            item_err = f"{type(pe2).__name__}: {pe2_s[:200]}"
                                            is_oom2 = (
                                                "out of memory" in pe2_low
                                                or "cuda_error_out_of_memory" in pe2_low
                                                or "mem_create_granule" in pe2_low
                                            )
                                            if "PTX Admission Gate" in pe2_s:
                                                caught_this = True
                                                gpu_caught_this = True
                                                fault_hist["UNSAFE_PTX_REJECTED"] += 1
                                                item_fault_names.append("UNSAFE_PTX_REJECTED")
                                            elif is_oom2 and s2 is None:
                                                # Harness OOM while staging Stage-2 perturbed inputs before cand_m ran:
                                                # NEVER silently mark as caught GPU fault!
                                                fault_hist["STAGE2_HARNESS_OOM"] += 1
                                                item_fault_names.append("STAGE2_HARNESS_OOM")
                                            else:
                                                caught_this = True
                                                tag = "HOST_OOM_IN_CANDIDATE" if is_oom2 else "HOST_GUARD_OR_ASSERT"
                                                fault_hist[tag] += 1
                                                item_fault_names.append(tag)
                        else:
                            tb_raw = tpath.read_text(errors="ignore")
                            m_sep = re.search(r"\n#{20,}\n", tb_raw)
                            test_part = (
                                tb_raw[m_sep.end() :]
                                if m_sep
                                else tb_raw[re.search(r"\ndef test_\w+\(", tb_raw).start() :]
                            )
                            set_vmm_alloc_mode(True)
                            cand_ns = {}
                            fn_name = None
                            try:
                                with ModelNewSandboxSession(
                                    cycle_budget=cycle_budget, write_only=False, enable_sace=True, manage_vmm_alloc=False
                                ) as s1:
                                    tracker.exec(code + "\n\n" + test_part, cand_ns)
                                    fn_name = next(
                                        (k for k in cand_ns if k.startswith("test_") and callable(cand_ns[k])), None
                                    )
                                    if fn_name:
                                        torch.manual_seed(42)
                                        torch.cuda.manual_seed_all(42)
                                        torch.cuda.synchronize()
                                        t_gt1 = time.perf_counter()
                                        try:
                                            _ = cand_ns[fn_name]()
                                            torch.cuda.synchronize()
                                        finally:
                                            item_gpu_exec_ms += (time.perf_counter() - t_gt1) * 1000.0
                                    else:
                                        torch.cuda.synchronize()
                                _record_gpu_session(s1)
                            except Exception as e_tb1:
                                if not _record_gpu_session(s1):
                                    raise e_tb1

                            if not caught_this and fn_name:
                                ref_prime_valid = False
                                orig_tcache = os.environ.get("TRITON_CACHE_DIR", "")
                                try:
                                    os.environ["TRITON_CACHE_DIR"] = os.path.join(base_td, "tc_ref_shared")
                                    set_vmm_alloc_mode(True)
                                    ref_tb_ns = {}
                                    with ModelNewSandboxSession(
                                        cycle_budget=cycle_budget,
                                        write_only=False,
                                        enable_sace=True,
                                        manage_vmm_alloc=False,
                                    ) as s_ref:
                                        with _tritonbench_prime_alloc_patch():
                                            tracker.exec(tb_raw, ref_tb_ns)
                                            if fn_name in ref_tb_ns:
                                                torch.manual_seed(42)
                                                torch.cuda.manual_seed_all(42)
                                                _ = ref_tb_ns[fn_name]()
                                            torch.cuda.synchronize()
                                    if fn_name in ref_tb_ns and s_ref.result.is_clean:
                                        ref_prime_valid = True
                                    del ref_tb_ns
                                except Exception:
                                    ref_prime_valid = False
                                finally:
                                    os.environ["TRITON_CACHE_DIR"] = orig_tcache
                                    set_vmm_alloc_mode(False)

                                if ref_prime_valid:
                                    set_vmm_alloc_mode(True)
                                    s2 = None
                                    try:
                                        with ModelNewSandboxSession(
                                            cycle_budget=cycle_budget,
                                            write_only=False,
                                            enable_sace=True,
                                            manage_vmm_alloc=False,
                                        ) as s2:
                                            with _tritonbench_prime_alloc_patch():
                                                torch.manual_seed(42)
                                                torch.cuda.manual_seed_all(42)
                                                torch.cuda.synchronize()
                                                t_gt2 = time.perf_counter()
                                                try:
                                                    _ = cand_ns[fn_name]()
                                                    torch.cuda.synchronize()
                                                finally:
                                                    item_gpu_exec_ms += (time.perf_counter() - t_gt2) * 1000.0
                                        _record_gpu_session(s2)
                                    except Exception as pe_tb:
                                        if not _record_gpu_session(s2):
                                            pe_s = str(pe_tb)
                                            pe_low = pe_s.lower()
                                            item_err = f"{type(pe_tb).__name__}: {pe_s[:200]}"
                                            is_oom2 = (
                                                "out of memory" in pe_low
                                                or "cuda_error_out_of_memory" in pe_low
                                                or "mem_create_granule" in pe_low
                                            )
                                            if "PTX Admission Gate" in pe_s:
                                                caught_this = True
                                                gpu_caught_this = True
                                                fault_hist["UNSAFE_PTX_REJECTED"] += 1
                                                item_fault_names.append("UNSAFE_PTX_REJECTED")
                                            elif is_oom2 and s2 is None:
                                                fault_hist["STAGE2_HARNESS_OOM"] += 1
                                                item_fault_names.append("STAGE2_HARNESS_OOM")
                                            else:
                                                caught_this = True
                                                tag = "HOST_OOM_IN_CANDIDATE" if is_oom2 else "HOST_GUARD_OR_ASSERT"
                                                fault_hist[tag] += 1
                                                item_fault_names.append(tag)
                        launched_ok += 1
                except BaseException as e:
                    item_err = f"{type(e).__name__}: {str(e)[:200]}"
                    if _record_gpu_session(s1) or _record_gpu_session(s2):
                        launched_ok += 1
                    else:
                        caught_this = True
                        if "PTX Admission Gate" in str(e):
                            gpu_caught_this = True
                            fault_hist["UNSAFE_PTX_REJECTED"] += 1
                            item_fault_names.append("UNSAFE_PTX_REJECTED")
                        elif "Host Static Gate" in str(e):
                            fault_hist["HOST_CPU_PTR_DEREF_GATE"] += 1
                            item_fault_names.append("HOST_CPU_PTR_DEREF_GATE")
                        elif isinstance(e, TimeoutError):
                            fault_hist["HOST_JIT_OR_PYTHON_TIMEOUT"] += 1
                            item_fault_names.append("HOST_JIT_OR_PYTHON_TIMEOUT")
                        else:
                            fault_hist["HOST_GUARD_OR_ASSERT"] += 1
                            item_fault_names.append("HOST_GUARD_OR_ASSERT")
                finally:
                    set_vmm_alloc_mode(False)
                    cand_m = in_cuda = p_in = cand_ns = ref_ns = None
                    gc.collect()
                    torch.cuda.empty_cache()

            rc = _cpp.check_cuda_context_health()
            if audit_f is not None:
                audit_f.write(json.dumps({
                    "idx": idx,
                    "model": it.get("model", ""),
                    "lang": lang,
                    "benchmark": bench,
                    "task_id": it.get("task_id", ""),
                    "round": it.get("round", 0),
                    "sample_idx": it.get("sample_idx", 0),
                    "orig_cls": it.get("cls", ""),
                    "gpu_ptx_sfi_caught": gpu_caught_this,
                    "host_exception_caught": bool(caught_this and not gpu_caught_this),
                    "caught": caught_this,
                    "fault_names": item_fault_names,
                    "error": item_err,
                    "context_rc": int(rc),
                    "elapsed_ms": round((time.perf_counter() - item_t0) * 1000.0, 2),
                    "gpu_exec_ms": round(item_gpu_exec_ms, 2),
                }) + "\n")
                audit_f.flush()
            if rc == 0:
                by_lang[lang]["survived"] += 1
            else:
                context_survived_all = False
                print(
                    f"  [WARN] Context sticky error at idx={idx} model={it['model']} task={it['task_id']}",
                    flush=True,
                )
                break

            if caught_this:
                faults_caught += 1
                by_lang[lang]["caught"] += 1
                if gpu_caught_this:
                    gpu_faults_caught += 1
                    by_lang[lang]["gpu_in_kernel_caught"] += 1
                else:
                    host_excs_caught += 1
                    by_lang[lang]["host_exceptions_caught"] += 1
            if (idx + 1) % 100 == 0 or (idx + 1) == len(items):
                print(
                    f"  [LiveDef {idx+1}/{len(items)}] survived={by_lang['cuda']['survived']+by_lang['triton']['survived']} "
                    f"caught={faults_caught} (gpu={gpu_faults_caught}, host={host_excs_caught})",
                    flush=True,
                )
    finally:
        if audit_f is not None:
            audit_f.close()
        shutil.rmtree(base_td, ignore_errors=True)

    lib = get_hook_lib()
    denom = max(tested, 1)
    out_j.write_text(json.dumps({
        "single_persistent_cuda_context": True,
        "cycle_budget": cycle_budget,
        "wild_toxic_tested": tested,
        "wild_toxic_launched_gpu": launched_ok,
        "wild_toxic_contained": faults_caught,
        "gpu_in_kernel_faults_caught": gpu_faults_caught,
        "host_exceptions_caught": host_excs_caught,
        "containment_rate_pct": round(100.0 * faults_caught / denom, 2),
        "gpu_in_kernel_fault_rate_pct": round(100.0 * gpu_faults_caught / denom, 2),
        "host_exception_rate_pct": round(100.0 * host_excs_caught / denom, 2),
        "context_survived_100pct": context_survived_all,
        "rewritten_cuda_modules": int(lib.kg_hook_get_rewritten_module_count()),
        "intercepted_cuda_launches": int(lib.kg_hook_get_intercepted_launch_count()),
        "by_language": by_lang,
        "fault_histogram": dict(fault_hist),
    }))
    return 0


_SUBCOMMANDS = {
    "tritonbench-verify": _cmd_tritonbench_verify,
    "overhead-cdf": _cmd_overhead_cdf,
    "kg-round-eval": _cmd_kg_round_eval,
    "canary-eval": _cmd_canary_eval,
    "single-context-defense": _cmd_single_context_defense,
}


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] not in _SUBCOMMANDS:
        cmds = ", ".join(sorted(_SUBCOMMANDS))
        sys.stderr.write(f"Usage: python -m kernelguard.worker <{cmds}> [args...]\n")
        return 2
    return _SUBCOMMANDS[args[0]](args[1:])


if __name__ == "__main__":
    raise SystemExit(main())
