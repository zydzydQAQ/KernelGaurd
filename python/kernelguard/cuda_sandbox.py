"""End-to-end CUDA C++ KernelGuard Sandbox Runner backed by pure-CPU LaunchPlanner & VmmArena."""

import struct
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple
import torch

from kernelguard import _kernelguard_cpp as _cpp
from kernelguard.ptx_engine import (
    PtxRewriteOptions,
    PtxRewriterEngine,
    compile_cuda_to_ptx,
    compile_ptx_to_cubin,
    detect_gpu_sm_arch,
)
from kernelguard.telemetry import FaultReport
from kernelguard.vmm_runtime import VmmSandboxArena, VmmTensor


def _encode_kernel_arg(arg: Any) -> Tuple[str, int]:
    if isinstance(arg, VmmTensor):
        return ("ptr", arg.data_ptr)
    if isinstance(arg, torch.Tensor):
        return ("ptr", int(arg.data_ptr()))
    if isinstance(arg, tuple) and len(arg) == 2 and isinstance(arg[0], str):
        tag, val = arg
        if tag == "f32":
            return ("f32", struct.unpack("<I", struct.pack("<f", float(val)))[0])
        if tag == "f64":
            return ("f64", struct.unpack("<Q", struct.pack("<d", float(val)))[0])
        return (tag, int(val) & 0xFFFFFFFFFFFFFFFF)
    if isinstance(arg, float):
        return ("f32", struct.unpack("<I", struct.pack("<f", arg))[0])
    if isinstance(arg, int):
        return ("i32", arg & 0xFFFFFFFF)
    raise TypeError(f"Unsupported kernel arg type: {type(arg)}")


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
        default_cycle_budget: int = 200_000_000,
    ):
        self.arena = arena or VmmSandboxArena(device_id=0)
        self.options = options or PtxRewriteOptions()
        self.rewriter = PtxRewriterEngine(self.options)
        self.arch = arch or detect_gpu_sm_arch(self.arena.device_id)
        self.default_cycle_budget = int(default_cycle_budget)
        self._cpp_launcher = _cpp.CudaSandboxLauncher() if hasattr(_cpp, "CudaSandboxLauncher") else None
        self._batch_auditor = _cpp.TritonGuardRuntime(1) if hasattr(_cpp, "TritonGuardRuntime") else None

    def compile_cuda(
        self,
        cuda_src: str,
        entry_name: Optional[str] = None,
        options: Optional[PtxRewriteOptions] = None,
        extra_nvcc_flags: Optional[List[str]] = None,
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
            stats_dict = {"total_ms": 0.0, "elimination_ratio": 0.0}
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
        args: List[Any],
        shared_mem_bytes: int = 0,
        cycle_budget: Optional[int] = None,
        stride_mask: int = int(_cpp.KG_DEFAULT_STRIDE_MASK),
        lock_ref: bool = True,
        stream: int = 0,
        record_timing: bool = True,
    ) -> SandboxLaunchResult:
        t_wall0 = time.perf_counter()
        if self._cpp_launcher is not None:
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

        encoded_args = [_encode_kernel_arg(a) for a in args]

        if lock_ref:
            self.arena.lock_ref_regions()

        try:
            launch_entry = kernel.entry_name
            if kernel.abi_mode != "bypass":
                budget = self.default_cycle_budget if cycle_budget is None else int(cycle_budget)
                raw_param_vals = [int(val) for _, val in encoded_args]
                dims = _cpp.LaunchDims(
                    int(grid[0]), int(grid[1]), int(grid[2]),
                    int(block[0]), int(block[1]), int(block[2]),
                    int(shared_mem_bytes),
                )
                policy = _cpp.LaunchPolicy(budget, int(stride_mask))
                snapshot = (
                    self.arena.cpp_arena.cached_snapshot_regions()
                    if hasattr(self.arena.cpp_arena, "cached_snapshot_regions")
                    else self.arena.cpp_arena.snapshot_regions()
                )

                if kernel.entry_plan is not None:
                    prep = kernel.entry_plan.prepare_launch(snapshot, raw_param_vals, dims, policy)
                    hctx = prep.host_ctx
                    launch_entry = prep.target_entry
                else:
                    param_ptrs = [val if tag == "ptr" else 0 for tag, val in encoded_args]
                    hctx = _cpp.assemble_guard_ctx(snapshot, policy, int(shared_mem_bytes), param_ptrs)

                dctx = self.arena.cpp_arena.acquire_device_ctx_slot(int(stream))
                self.arena.cpp_arena.upload_ctx(dctx, hctx, stream)

                launch_args = list(encoded_args)
                if kernel.abi_mode == "extra_param":
                    launch_args.append(("u64", dctx))
                else:
                    kernel.module.set_global_u64("__kg_ctx_global", dctx)
            else:
                dctx = 0
                launch_args = list(encoded_args)

            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)
            ext_s = torch.cuda.ExternalStream(int(stream)) if int(stream) != 0 else None
            if ext_s is not None:
                ev0.record(ext_s)
            else:
                ev0.record()
            kernel.module.launch(
                launch_entry,
                grid,
                block,
                int(shared_mem_bytes),
                int(stream),
                launch_args,
            )
            if ext_s is not None:
                ev1.record(ext_s)
            else:
                ev1.record()
            ctx_rc = _cpp.check_cuda_context_health()
            context_alive = (ctx_rc == 0)
            kernel_ms = ev0.elapsed_time(ev1) if context_alive else -1.0

            t_aud0 = time.perf_counter()
            if kernel.abi_mode != "bypass" and context_alive:
                out_ctx = self.arena.cpp_arena.download_ctx_header(dctx, stream)
                audit_us = (time.perf_counter() - t_aud0) * 1e6
                report = FaultReport.from_ctx(out_ctx, context_alive=True, audit_us=audit_us)
                if not report.is_clean and report.first_fault_addr != 0:
                    param_ptrs = [int(val) if tag == "ptr" else 0 for tag, val in encoded_args]
                    report.fault_detail = str(
                        _cpp.describe_fault_address(
                            snapshot, int(report.first_fault_addr), int(report.fault_bitmap), param_ptrs
                        )
                    )
            else:
                audit_us = (time.perf_counter() - t_aud0) * 1e6
                report = FaultReport(context_alive=context_alive, audit_us=audit_us)
        finally:
            if lock_ref:
                try:
                    self.arena.unlock_ref_regions()
                except Exception:
                    pass

        total_ms = (time.perf_counter() - t_wall0) * 1000.0
        return SandboxLaunchResult(report=report, kernel_ms=kernel_ms, total_wall_ms=total_ms)

    def launch_async(
        self,
        kernel: CompiledSandboxKernel,
        grid: Tuple[int, int, int],
        block: Tuple[int, int, int],
        args: List[Any],
        shared_mem_bytes: int = 0,
        cycle_budget: Optional[int] = None,
        stride_mask: int = int(_cpp.KG_DEFAULT_STRIDE_MASK),
        stream: int = 0,
    ) -> int:
        """Enqueue a guarded kernel asynchronously on `stream` (zero per-launch host sync); pair with `audit_epoch_batch`."""
        if self._cpp_launcher is not None and kernel.abi_mode != "bypass":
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
        encoded_args = [_encode_kernel_arg(a) for a in args]
        launch_entry = kernel.entry_name
        dctx = 0
        if kernel.abi_mode != "bypass":
            budget = self.default_cycle_budget if cycle_budget is None else int(cycle_budget)
            raw_param_vals = [int(val) for _, val in encoded_args]
            dims = _cpp.LaunchDims(
                int(grid[0]), int(grid[1]), int(grid[2]),
                int(block[0]), int(block[1]), int(block[2]),
                int(shared_mem_bytes),
            )
            policy = _cpp.LaunchPolicy(budget, int(stride_mask))
            snapshot = (
                self.arena.cpp_arena.cached_snapshot_regions()
                if hasattr(self.arena.cpp_arena, "cached_snapshot_regions")
                else self.arena.cpp_arena.snapshot_regions()
            )
            if kernel.entry_plan is not None:
                prep = kernel.entry_plan.prepare_launch(snapshot, raw_param_vals, dims, policy)
                hctx = prep.host_ctx
                launch_entry = prep.target_entry
            else:
                param_ptrs = [val if tag == "ptr" else 0 for tag, val in encoded_args]
                hctx = _cpp.assemble_guard_ctx(snapshot, policy, int(shared_mem_bytes), param_ptrs)
            dctx = self.arena.cpp_arena.acquire_device_ctx_slot(int(stream))
            self.arena.cpp_arena.upload_ctx(dctx, hctx, int(stream))
            launch_args = list(encoded_args)
            if kernel.abi_mode == "extra_param":
                launch_args.append(("u64", dctx))
            else:
                _cpp.set_module_global_u64(kernel.module.handle, "__kg_ctx_global", dctx, int(stream))
        else:
            launch_args = list(encoded_args)

        kernel.module.launch(
            launch_entry,
            grid,
            block,
            int(shared_mem_bytes),
            int(stream),
            launch_args,
        )
        return int(dctx)

    def audit_epoch_batch(self, dctx_slots: List[int], stream: int = 0) -> FaultReport:
        """Synchronize `stream` once and batch-audit all 64B fault headers from `launch_async`."""
        if not hasattr(self, "_batch_auditor"):
            self._batch_auditor = _cpp.TritonGuardRuntime(1)
        cpp_rep = self._batch_auditor.audit_epoch_batch(
            self.arena.cpp_arena, [int(x) for x in dctx_slots if x], int(stream)
        )
        return FaultReport.from_cpp(cpp_rep)

    def benchmark_two_stage(
        self,
        cuda_or_ptx_src: str,
        entry_name: str,
        grid: Tuple[int, int, int],
        block: Tuple[int, int, int],
        args: List[Any],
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
        encoded_args = [_encode_kernel_arg(a) for a in args]
        for _ in range(max(1, int(warmup))):
            k_raw.module.launch(entry_name, grid, block, int(shared_mem_bytes), 0, encoded_args)
        torch.cuda.synchronize()

        times: List[float] = []
        for _ in range(max(1, int(iters))):
            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)
            ev0.record()
            k_raw.module.launch(entry_name, grid, block, int(shared_mem_bytes), 0, encoded_args)
            ev1.record()
            torch.cuda.synchronize()
            times.append(float(ev0.elapsed_time(ev1)))
        times.sort()
        return stage1.report, times[len(times) // 2], dict(k_guarded.rewrite_stats)
