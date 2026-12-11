"""Python interface to the C++17 PTX Static-Dynamic Rewriter and CUDA/ptxas toolchain."""

from dataclasses import dataclass
import os
import shutil
import subprocess
import tempfile
import time
from typing import Any, Dict, Optional, Sequence, Tuple

# Sanity caps mirrored from include/kernelguard/limits.hpp (ADR-0005 P3)
from kernelguard.limits import (
    ADMISSION_MAX_REWRITTEN_BYTES,
    ADMISSION_MAX_SOURCE_BYTES,
    ADMISSION_MAX_VIRTUAL_REGS,
)

try:
    from kernelguard import _kernelguard_cpp as _cpp
except ImportError:
    _cpp = None


def _require_cpp() -> Any:
    if _cpp is None:
        raise RuntimeError("KernelGuard C++ extension `_kernelguard_cpp` is not available")
    return _cpp


def detect_gpu_sm_arch(device_ordinal: int = 0) -> str:
    """Detect active GPU SM target string (e.g. 'sm_80', 'sm_70') via CUDA Driver."""
    return f"sm_{_require_cpp().detect_compute_arch(int(device_ordinal))}"


def _find_cuda_bin(tool: str) -> str:
    for d in (
        "/usr/local/cuda/bin",
        "/usr/local/cuda-13.0/bin",
        "/usr/local/cuda-12.8/bin",
        "/usr/local/cuda-12.4/bin",
    ):
        cand = os.path.join(d, tool)
        if os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand
    found = shutil.which(tool)
    if found:
        return found
    raise FileNotFoundError(f"Could not locate CUDA tool '{tool}' in PATH or /usr/local/cuda/bin")


def compile_cuda_to_ptx(
    cuda_src: str,
    arch: Optional[str] = "sm_80",
    extra_flags: Optional[Sequence[str]] = None,
) -> Tuple[str, float]:
    """Compile CUDA C++ source string to PTX targeting `arch` (auto-detected if None)."""
    target_arch = arch or detect_gpu_sm_arch()
    t0 = time.perf_counter()
    nvcc = _find_cuda_bin("nvcc")
    with tempfile.TemporaryDirectory(prefix="kg_nvcc_") as td:
        cu_path = os.path.join(td, "kernel.cu")
        ptx_path = os.path.join(td, "kernel.ptx")
        with open(cu_path, "w", encoding="utf-8") as f:
            f.write(cuda_src)
        flags = list(extra_flags) if extra_flags else ["--use_fast_math"]
        cmd = [nvcc, "--ptx", f"-arch={target_arch}", "-O3", *flags, cu_path, "-o", ptx_path]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"nvcc --ptx failed:\n{proc.stderr}\n{proc.stdout}")
        with open(ptx_path, "r", encoding="utf-8") as f:
            ptx = f.read()
    dt_ms = (time.perf_counter() - t0) * 1000.0
    return ptx, dt_ms


def compile_ptx_to_cubin(
    ptx_src: str,
    arch: Optional[str] = "sm_80",
    extra_flags: Optional[Sequence[str]] = None,
) -> Tuple[bytes, float]:
    """Assemble PTX text to native GPU cubin via ptxas."""
    target_arch = arch or detect_gpu_sm_arch()
    t0 = time.perf_counter()
    ptxas = _find_cuda_bin("ptxas")
    with tempfile.TemporaryDirectory(prefix="kg_ptxas_") as td:
        ptx_path = os.path.join(td, "kernel.ptx")
        cubin_path = os.path.join(td, "kernel.cubin")
        with open(ptx_path, "w", encoding="utf-8") as f:
            f.write(ptx_src)
        flags = list(extra_flags) if extra_flags else []
        cmd = [ptxas, f"-arch={target_arch}", "-O3", *flags, ptx_path, "-o", cubin_path]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"ptxas failed:\n{proc.stderr}\n{proc.stdout}")
        with open(cubin_path, "rb") as f:
            cubin = f.read()
    dt_ms = (time.perf_counter() - t0) * 1000.0
    return cubin, dt_ms


@dataclass
class PtxRewriteOptions:
    enable_sace: bool = True
    enable_uniform_hoisting: bool = True
    enable_static_barrier_proof: bool = True
    enable_loop_watchdog: bool = True
    enable_shared_checks: bool = True
    enable_local_checks: bool = True
    write_only_sfi: bool = False
    allow_unverified_sm90_wgmma: bool = False
    clamping_only_sfi: bool = False
    allow_vprintf: bool = False
    abi_mode: str = "extra_param"  # "extra_param" | "const_symbol"
    emit_debug_comments: bool = False
    enable_dual_entry_dispatch: bool = True
    entry_emit_mode: str = "eager"  # "eager" | "fast_only" | "watchdog_only" | "checked_only"
    max_source_bytes: int = ADMISSION_MAX_SOURCE_BYTES
    max_virtual_regs: int = ADMISSION_MAX_VIRTUAL_REGS
    max_rewritten_bytes: int = ADMISSION_MAX_REWRITTEN_BYTES

    def to_cpp(self) -> Any:
        cpp = _require_cpp()
        cfg = cpp.RewriteConfig()
        cfg.analysis.enable_sace = bool(self.enable_sace)
        cfg.analysis.enable_uniform_hoisting = bool(self.enable_uniform_hoisting)
        cfg.analysis.enable_static_barrier_proof = bool(self.enable_static_barrier_proof)
        cfg.analysis.enable_loop_watchdog = bool(self.enable_loop_watchdog)
        cfg.analysis.enable_shared_checks = bool(self.enable_shared_checks)
        cfg.analysis.enable_local_checks = bool(self.enable_local_checks)
        cfg.analysis.write_only_sfi = bool(self.write_only_sfi)
        cfg.analysis.allow_unverified_sm90_wgmma = bool(self.allow_unverified_sm90_wgmma)
        cfg.abi_mode = (
            cpp.CtxAbiMode.ConstSymbol
            if self.abi_mode == "const_symbol"
            else cpp.CtxAbiMode.ExtraParam
        )
        cfg.inject_soft_preemption = bool(self.enable_loop_watchdog) and not bool(self.clamping_only_sfi)
        cfg.inject_barrier_guards = not bool(self.clamping_only_sfi)
        cfg.emit_debug_comments = bool(self.emit_debug_comments)
        cfg.enable_dual_entry_dispatch = bool(self.enable_dual_entry_dispatch) and not bool(self.clamping_only_sfi)
        mode_map = {
            "eager": cpp.EntryEmitMode.EagerMultiVersion,
            "fast_only": cpp.EntryEmitMode.SingleFastOnly,
            "watchdog_only": cpp.EntryEmitMode.SingleWatchdogOnly,
            "checked_only": cpp.EntryEmitMode.SingleCheckedOnly,
        }
        cfg.entry_emit_mode = mode_map.get(str(self.entry_emit_mode), cpp.EntryEmitMode.EagerMultiVersion)
        cfg.clamping_only_sfi = bool(self.clamping_only_sfi)
        cfg.allow_vprintf = bool(self.allow_vprintf)
        cfg.max_source_bytes = int(self.max_source_bytes)
        cfg.max_virtual_regs = int(self.max_virtual_regs)
        cfg.max_rewritten_bytes = int(self.max_rewritten_bytes)
        return cfg


class PtxRewriterEngine:
    """High-level wrapper over KernelGuard's C++17 PTX Static-Dynamic Rewriter."""

    def __init__(self, options: Optional[PtxRewriteOptions] = None) -> None:
        self.options = options or PtxRewriteOptions()

    def rewrite(self, ptx_source: str, options: Optional[PtxRewriteOptions] = None) -> Any:
        opts = options or self.options
        return _require_cpp().rewrite_ptx(ptx_source, opts.to_cpp())

    @staticmethod
    def stats_to_dict(stats: Any) -> Dict[str, float]:
        return {
            "parse_ms": round(stats.parse_ms, 4),
            "analysis_ms": round(stats.analysis_ms, 4),
            "rewrite_ms": round(stats.rewrite_ms, 4),
            "total_ms": round(stats.total_ms, 4),
            "num_entries": stats.num_entries,
            "total_global_mem_ops": stats.total_global_mem_ops,
            "total_shared_mem_ops": stats.total_shared_mem_ops,
            "total_local_mem_ops": stats.total_local_mem_ops,
            "eliminated_static_affine": stats.eliminated_static_affine,
            "eliminated_static_shared": stats.eliminated_static_shared,
            "eliminated_static_local": stats.eliminated_static_local,
            "eliminated_coalesced": stats.eliminated_coalesced,
            "dynamic_fast_checks": stats.dynamic_fast_checks,
            "dynamic_scan_checks": stats.dynamic_scan_checks,
            "entry_preconditions": stats.entry_preconditions,
            "total_barriers": stats.total_barriers,
            "uniform_barriers_kept": stats.uniform_barriers_kept,
            "soft_barriers_rewritten": stats.soft_barriers_rewritten,
            "instrumented_loop_backedges": stats.instrumented_loop_backedges,
            "global_fail_non_param_base": getattr(stats, "global_fail_non_param_base", 0),
            "global_fail_non_affine_index": getattr(stats, "global_fail_non_affine_index", 0),
            "global_fail_missing_bound_guard": getattr(stats, "global_fail_missing_bound_guard", 0),
            "global_fail_s32_overflow": getattr(stats, "global_fail_s32_overflow", 0),
            "global_fail_alignment": getattr(stats, "global_fail_alignment", 0),
            "global_fail_other": getattr(stats, "global_fail_other", 0),
            "elimination_ratio": round(stats.elimination_ratio(), 4),
        }
