"""Reusable subprocess environment, dynamic module lifecycle, watchdog & GPU telemetry utilities.

Paper-benchmark CLI subcommands (`tritonbench-verify`, `overhead-cdf`, `kg-round-eval`,
`canary-eval`, `single-context-defense`) live in `benchmarks/harness/worker_cli.py` and remain
directly invocable via `python3 -m kernelguard.worker <subcommand> ...`.
"""

from contextlib import contextmanager
import json
import linecache
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import threading
from typing import Any, Dict, Iterator, List, Optional, Sequence

try:
    from kernelguard import _kernelguard_cpp as _cpp
except ImportError:
    _cpp = None

try:
    from kernelguard.modelnew_sandbox import (
        exec_file_backed,
        find_hook_so_path,
        install_load_inline_and_triton_hooks,
        install_pluggable_vmm_allocator,
    )
except ImportError:
    exec_file_backed = None  # type: ignore[assignment]
    find_hook_so_path = None  # type: ignore[assignment]
    install_load_inline_and_triton_hooks = None  # type: ignore[assignment]
    install_pluggable_vmm_allocator = None  # type: ignore[assignment]


def detect_compute_arch(device_ordinal: int = 0) -> str:
    """Return active GPU compute capability digits (e.g. '80' for A100, '70' for V100)."""
    if _cpp is None:
        raise RuntimeError("KernelGuard C++ extension `_kernelguard_cpp` is not available")
    return str(_cpp.detect_compute_arch(int(device_ordinal)))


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
    so_path = find_hook_so_path(hook_so) if find_hook_so_path is not None else (hook_so or "")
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
def temporary_exec_module(src_code: str, ns: dict, suffix: str = "_kg_mod.py") -> Iterator[str]:
    """Execute Python source backed by a temporary file, cleaning up file and `linecache` on exit."""
    tf_path = exec_file_backed(src_code, ns, suffix=suffix)
    try:
        yield tf_path
    finally:
        cleanup_exec_file(tf_path)


class TempExecTracker:
    """Tracks multiple file-backed dynamic modules across a job and cleans all of them on exit."""

    def __init__(self) -> None:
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

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> bool:
        self.cleanup()
        return False


@contextmanager
def hard_kernel_watchdog(
    seconds: int,
    out_file: Path,
    base_result: Dict[str, Any],
    message: str,
) -> Iterator[None]:
    """Hard OS-level watchdog thread that can break out of blocked C++ cuStreamSynchronize GPU hangs."""

    def _on_timeout() -> None:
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
def alarm_watchdog(seconds: int, message: Optional[str] = None) -> Iterator[None]:
    """Scoped `SIGALRM` host Python/JIT watchdog."""
    msg = message or f"Host Python/JIT watchdog > {seconds}s"

    def _handler(_signum: int, _frame: Any) -> None:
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


def _load_worker_cli() -> Any:
    repo_root = str(Path(__file__).resolve().parent.parent.parent)
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    from benchmarks.harness import worker_cli

    return worker_cli


def __getattr__(name: str) -> Any:
    if name.startswith("_cmd_") or name == "_SUBCOMMANDS":
        return getattr(_load_worker_cli(), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def main(argv: Optional[Sequence[str]] = None) -> int:
    return int(_load_worker_cli().main(argv))


if __name__ == "__main__":
    raise SystemExit(main())
