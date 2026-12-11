"""KernelGuard: PTX Static-Dynamic Cooperative Safety Sandbox + CUDA VMM Zero-Copy Runtime."""

from kernelguard.telemetry import (
    FaultReport,
    SessionAuditResult,
    decode_fault_bitmap,
    format_agent_feedback,
)
from kernelguard.ptx_engine import (
    PtxRewriteOptions,
    PtxRewriterEngine,
    compile_cuda_to_ptx,
    compile_ptx_to_cubin,
    detect_gpu_sm_arch,
)

__all__ = [
    "FaultReport",
    "SessionAuditResult",
    "decode_fault_bitmap",
    "format_agent_feedback",
    "PtxRewriteOptions",
    "PtxRewriterEngine",
    "compile_cuda_to_ptx",
    "compile_ptx_to_cubin",
    "detect_gpu_sm_arch",
]

try:
    from kernelguard.vmm_runtime import VmmSandboxArena, VmmTensor
    from kernelguard.cuda_sandbox import CudaKernelSandbox, SandboxLaunchResult
    from kernelguard.triton_hook import TritonKernelGuard, enable_triton_guard, disable_triton_guard
    from kernelguard.modelnew_sandbox import (
        ModelNewSandboxSession,
        find_hook_so_path,
        get_hook_bridge,
        get_dispatch_stats,
        reset_dispatch_stats,
        get_loaded_extension_count,
        should_recycle_worker,
    )

    __all__ += [
        "VmmSandboxArena",
        "VmmTensor",
        "CudaKernelSandbox",
        "SandboxLaunchResult",
        "TritonKernelGuard",
        "enable_triton_guard",
        "disable_triton_guard",
        "ModelNewSandboxSession",
        "find_hook_so_path",
        "get_hook_bridge",
        "get_dispatch_stats",
        "reset_dispatch_stats",
        "get_loaded_extension_count",
        "should_recycle_worker",
    ]
except ImportError:
    # Pure-CPU environments without `_kernelguard_cpp` or `torch` can still import
    # `telemetry` and `ptx_engine` cleanly.
    pass
