"""End-to-end CUDA C++ KernelGuard Sandbox Runner backed by C++ LaunchPlanner & VmmArena."""

from dataclasses import dataclass
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

from kernelguard import _kernelguard_cpp as _cpp
from kernelguard.limits import DEFAULT_CYCLE_BUDGET
from kernelguard.ptx_engine import (
    PtxRewriteOptions,
    PtxRewriterEngine,
    compile_cuda_to_ptx,
    compile_ptx_to_cubin,
    detect_gpu_sm_arch,
)
from kernelguard.telemetry import FaultReport, KG_DEFAULT_STRIDE_MASK
from kernelguard.vmm_runtime import VmmSandboxArena


@dataclass
class CompiledSandboxKernel:
    entry_name: str
    raw_ptx: str
    rewritten_ptx: str
    module: Any
    rewrite_stats: Dict[str, float]
    cuda_to_ptx_ms: float
    ptxas_ms: float
    abi_mode: str
    entry_plan: Optional[Any] = None
    has_checked_clone: bool = False


@dataclass
class SandboxLaunchResult:
    report: FaultReport
    kernel_ms: float
    total_wall_ms: float


class CudaKernelSandbox:
    """Compiles, PTX-rewrites, and executes untrusted CUDA C++ kernels inside a CUDA VMM Arena."""

    def __init__(
        self,
        arena: Optional[VmmSandboxArena] = None,
        options: Optional[PtxRewriteOptions] = None,
        arch: Optional[str] = None,
        default_cycle_budget: int = DEFAULT_CYCLE_BUDGET,
    ) -> None:
        self.arena = arena or VmmSandboxArena(device_id=0)
        self.options = options or PtxRewriteOptions()
        self.rewriter = PtxRewriterEngine(self.options)
        self.arch = arch or detect_gpu_sm_arch(self.arena.device_id)
        self.default_cycle_budget = int(default_cycle_budget)
        self._cpp_launcher = _cpp.CudaSandboxLauncher()

    def compile_cuda(
        self,
        cuda_src: str,
        entry_name: Optional[str] = None,
        options: Optional[PtxRewriteOptions] = None,
        extra_nvcc_flags: Optional[Sequence[str]] = None,
        bypass_rewrite: bool = False,
    ) -> CompiledSandboxKernel:
        opts = options or self.options
        raw_ptx, nvcc_ms = compile_cuda_to_ptx(cuda_src, arch=self.arch, extra_flags=extra_nvcc_flags)
        return self.compile_ptx(
            raw_ptx,
            entry_name=entry_name,
            options=opts,
            bypass_rewrite=bypass_rewrite,
            cuda_to_ptx_ms=nvcc_ms,
        )

    def compile_ptx(
        self,
        raw_ptx: str,
        entry_name: Optional[str] = None,
        options: Optional[PtxRewriteOptions] = None,
        bypass_rewrite: bool = False,
        cuda_to_ptx_ms: float = 0.0,
    ) -> CompiledSandboxKernel:
        opts = options or self.options
        if bypass_rewrite:
            rewritten_ptx = raw_ptx
            stats_dict: Dict[str, float] = {"total_ms": 0.0, "elimination_ratio": 0.0}
            detected_name = entry_name or ""
            abi_mode = "bypass"
            entry_plan = None
            has_clone = False
        else:
            rr = self.rewriter.rewrite(raw_ptx, opts)
            if not rr.success:
                raise RuntimeError(f"PTX rewrite failed: {rr.error_msg}")
            rewritten_ptx = rr.rewritten_ptx
            stats_dict = PtxRewriterEngine.stats_to_dict(rr.stats)
            detected_name = entry_name or (rr.entry_names[0] if rr.entry_names else "")
            abi_mode = opts.abi_mode
            entry_plan = rr.entry_plans.get(detected_name)
            has_clone = bool(entry_plan.has_checked_clone) if entry_plan is not None else False

        cubin, ptxas_ms = compile_ptx_to_cubin(rewritten_ptx, arch=self.arch)
        mod = _cpp.DriverModule.load_data(cubin)
        return CompiledSandboxKernel(
            entry_name=detected_name,
            raw_ptx=raw_ptx,
            rewritten_ptx=rewritten_ptx,
            module=mod,
            rewrite_stats=stats_dict,
            cuda_to_ptx_ms=cuda_to_ptx_ms,
            ptxas_ms=ptxas_ms,
            abi_mode=abi_mode,
            entry_plan=entry_plan,
            has_checked_clone=has_clone,
        )

    def launch(
        self,
        kernel: CompiledSandboxKernel,
        grid: Tuple[int, int, int],
        block: Tuple[int, int, int],
        args: Sequence[Any],
        shared_mem_bytes: int = 0,
        cycle_budget: Optional[int] = None,
        stride_mask: int = KG_DEFAULT_STRIDE_MASK,
        lock_ref: bool = True,
        stream: int = 0,
        record_timing: bool = True,
    ) -> SandboxLaunchResult:
        t_wall0 = time.perf_counter()
        if kernel.abi_mode == "bypass":
            kernel_ms, context_alive = self._cpp_launcher.launch_naked(
                kernel.module,
                kernel.entry_name,
                grid,
                block,
                int(shared_mem_bytes),
                args,
                int(stream),
                bool(record_timing),
            )
            report = FaultReport.clean(context_alive=bool(context_alive), audit_us=0.0)
        else:
            budget = self.default_cycle_budget if cycle_budget is None else int(cycle_budget)
            cpp_rep, kernel_ms = self._cpp_launcher.launch_guarded(
                kernel.module,
                kernel.entry_name,
                kernel.entry_plan,
                kernel.abi_mode == "extra_param",
                self.arena.cpp_arena,
                grid,
                block,
                int(shared_mem_bytes),
                args,
                budget,
                int(stride_mask),
                bool(lock_ref),
                int(stream),
                bool(record_timing),
            )
            report = FaultReport.from_cpp(cpp_rep)
        total_ms = (time.perf_counter() - t_wall0) * 1000.0
        return SandboxLaunchResult(report=report, kernel_ms=float(kernel_ms), total_wall_ms=total_ms)

    def launch_async(
        self,
        kernel: CompiledSandboxKernel,
        grid: Tuple[int, int, int],
        block: Tuple[int, int, int],
        args: Sequence[Any],
        shared_mem_bytes: int = 0,
        cycle_budget: Optional[int] = None,
        stride_mask: int = KG_DEFAULT_STRIDE_MASK,
        stream: int = 0,
    ) -> int:
        """Enqueue a guarded kernel asynchronously on `stream` (zero per-launch sync); pair with `audit_epoch_batch`."""
        if kernel.abi_mode == "bypass":
            self._cpp_launcher.launch_naked(
                kernel.module,
                kernel.entry_name,
                grid,
                block,
                int(shared_mem_bytes),
                args,
                int(stream),
                False,
            )
            return 0
        budget = self.default_cycle_budget if cycle_budget is None else int(cycle_budget)
        return int(
            self._cpp_launcher.launch_async_guarded(
                kernel.module,
                kernel.entry_name,
                kernel.entry_plan,
                kernel.abi_mode == "extra_param",
                self.arena.cpp_arena,
                grid,
                block,
                int(shared_mem_bytes),
                args,
                budget,
                int(stride_mask),
                int(stream),
            )
        )

    def audit_epoch_batch(self, dctx_slots: Sequence[int], stream: int = 0) -> FaultReport:
        """Synchronize `stream` once and batch-audit all 64B fault headers from `launch_async`."""
        cpp_rep = self._cpp_launcher.audit_epoch_batch(
            self.arena.cpp_arena, [int(x) for x in dctx_slots if x], int(stream)
        )
        return FaultReport.from_cpp(cpp_rep)

    def benchmark_two_stage(
        self,
        cuda_or_ptx_src: str,
        entry_name: str,
        grid: Tuple[int, int, int],
        block: Tuple[int, int, int],
        args: Sequence[Any],
        shared_mem_bytes: int = 0,
        warmup: int = 10,
        iters: int = 50,
        is_ptx: bool = False,
        lock_ref: bool = True,
    ) -> Tuple[FaultReport, float, Dict[str, float]]:
        """Two-Stage Offline RL Contract: Stage 1 verifies safety under KG-Full; Stage 2 times uninstrumented cubin."""
        if is_ptx:
            k_guarded = self.compile_ptx(cuda_or_ptx_src, entry_name=entry_name, bypass_rewrite=False)
        else:
            k_guarded = self.compile_cuda(cuda_or_ptx_src, entry_name=entry_name, bypass_rewrite=False)

        stage1 = self.launch(
            k_guarded, grid, block, args, shared_mem_bytes=shared_mem_bytes, lock_ref=lock_ref
        )
        if not stage1.report.is_clean:
            return stage1.report, -1.0, dict(k_guarded.rewrite_stats)

        k_raw = self.compile_ptx(k_guarded.raw_ptx, entry_name=entry_name, bypass_rewrite=True)
        for _ in range(max(1, int(warmup))):
            self._cpp_launcher.launch_naked(
                k_raw.module, entry_name, grid, block, int(shared_mem_bytes), args, 0, False
            )

        times: List[float] = []
        for _ in range(max(1, int(iters))):
            ms, alive = self._cpp_launcher.launch_naked(
                k_raw.module, entry_name, grid, block, int(shared_mem_bytes), args, 0, True
            )
            if not alive:
                return FaultReport(context_alive=False), -1.0, dict(k_guarded.rewrite_stats)
            times.append(float(ms))
        times.sort()
        return stage1.report, times[len(times) // 2], dict(k_guarded.rewrite_stats)
