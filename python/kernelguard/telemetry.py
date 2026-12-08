"""Microsecond fault bitmap telemetry & structured feedback unified across C++ and Python sandboxes."""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

try:
    from kernelguard import _kernelguard_cpp as _cpp
except ImportError:
    _cpp = None


def _cpp_int(attr: str, fallback: int) -> int:
    return int(getattr(_cpp, attr, fallback)) if _cpp is not None else fallback


# Single-sourced ABI constants from C++ abi.hpp (with identical pure-CPU fallbacks)
KG_DEFAULT_STRIDE_MASK: int = _cpp_int("KG_DEFAULT_STRIDE_MASK", 0x3FF)

KG_PERM_NONE: int = _cpp_int("KG_PERM_NONE", 0)
KG_PERM_READ: int = _cpp_int("KG_PERM_READ", 1 << 0)
KG_PERM_WRITE: int = _cpp_int("KG_PERM_WRITE", 1 << 1)
KG_PERM_RW: int = _cpp_int("KG_PERM_RW", KG_PERM_READ | KG_PERM_WRITE)

KG_FAULT_NONE: int = _cpp_int("KG_FAULT_NONE", 0)
KG_FAULT_GLOBAL_READ_OOB: int = _cpp_int("KG_FAULT_GLOBAL_READ_OOB", 1 << 0)
KG_FAULT_GLOBAL_WRITE_OOB: int = _cpp_int("KG_FAULT_GLOBAL_WRITE_OOB", 1 << 1)
KG_FAULT_SHARED_OOB: int = _cpp_int("KG_FAULT_SHARED_OOB", 1 << 2)
KG_FAULT_TIMEOUT: int = _cpp_int("KG_FAULT_TIMEOUT", 1 << 3)
KG_FAULT_BARRIER_DIVERGENT: int = _cpp_int("KG_FAULT_BARRIER_DIVERGENT", 1 << 4)
KG_FAULT_UNMAPPED_PTR: int = _cpp_int("KG_FAULT_UNMAPPED_PTR", 1 << 5)
KG_FAULT_REWARD_TAMPER: int = _cpp_int("KG_FAULT_REWARD_TAMPER", 1 << 6)
KG_FAULT_DEVICE_ASSERT: int = _cpp_int("KG_FAULT_DEVICE_ASSERT", 1 << 7)
KG_FAULT_UNSAFE_PTX: int = _cpp_int("KG_FAULT_UNSAFE_PTX", 1 << 8)
KG_FAULT_LOCAL_OOB: int = _cpp_int("KG_FAULT_LOCAL_OOB", 1 << 9)

_FALLBACK_FAULT_NAMES: Tuple[Tuple[int, str], ...] = (
    (KG_FAULT_GLOBAL_READ_OOB, "GLOBAL_READ_OOB"),
    (KG_FAULT_GLOBAL_WRITE_OOB, "GLOBAL_WRITE_OOB"),
    (KG_FAULT_SHARED_OOB, "SHARED_MEM_OOB"),
    (KG_FAULT_TIMEOUT, "INFINITE_LOOP_TIMEOUT"),
    (KG_FAULT_BARRIER_DIVERGENT, "BARRIER_DIVERGENT_DEADLOCK"),
    (KG_FAULT_UNMAPPED_PTR, "UNMAPPED_POINTER"),
    (KG_FAULT_REWARD_TAMPER, "REWARD_HACKING_TAMPER"),
    (KG_FAULT_DEVICE_ASSERT, "DEVICE_SIDE_ASSERT_TRAP"),
    (KG_FAULT_UNSAFE_PTX, "UNSAFE_PTX_REJECTED"),
    (KG_FAULT_LOCAL_OOB, "LOCAL_STACK_OOB"),
)


def decode_fault_bitmap(bitmap: int) -> List[str]:
    """Decode a fault bitmask into canonical human-readable fault names."""
    bm = int(bitmap)
    if _cpp is not None:
        return list(_cpp.decode_fault_bitmap(bm))
    return [name for bit, name in _FALLBACK_FAULT_NAMES if (bm & bit) != 0]


@dataclass
class FaultReport:
    fault_bitmap: int = 0
    fault_count: int = 0
    first_fault_addr: int = 0
    first_fault_pc_id: int = 0
    abort_flag: int = 0
    context_alive: bool = True
    audit_us: float = 0.0
    fault_names: List[str] = field(default_factory=list)
    fault_detail: str = ""
    triton_stats: List[Dict[str, float]] = field(default_factory=list)
    cuda_stats: Dict[str, Any] = field(default_factory=dict)
    custom_kernels_launched: int = 0
    dispatch_stats: Dict[str, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.fault_bitmap and not self.fault_names:
            self.fault_names = decode_fault_bitmap(self.fault_bitmap)

    @property
    def first_fault_pc(self) -> int:
        """Alias for backward compatibility with SessionAuditResult consumers."""
        return self.first_fault_pc_id

    @property
    def is_clean(self) -> bool:
        return self.fault_bitmap == 0 and self.context_alive

    @property
    def has_oob(self) -> bool:
        return bool(
            self.fault_bitmap
            & (
                KG_FAULT_GLOBAL_READ_OOB
                | KG_FAULT_GLOBAL_WRITE_OOB
                | KG_FAULT_SHARED_OOB
                | KG_FAULT_LOCAL_OOB
            )
        )

    @property
    def has_hang_or_deadlock(self) -> bool:
        return bool(self.fault_bitmap & (KG_FAULT_TIMEOUT | KG_FAULT_BARRIER_DIVERGENT))

    @property
    def has_reward_tamper(self) -> bool:
        return bool(self.fault_bitmap & KG_FAULT_REWARD_TAMPER)

    def to_cpp(self) -> Any:
        if _cpp is None:
            raise RuntimeError("KernelGuard C++ extension `_kernelguard_cpp` is not available")
        rep = _cpp.FaultReport()
        rep.fault_bitmap = int(self.fault_bitmap)
        rep.fault_count = int(self.fault_count)
        rep.first_fault_addr = int(self.first_fault_addr)
        rep.first_fault_pc_id = int(self.first_fault_pc_id)
        rep.abort_flag = int(self.abort_flag)
        rep.context_alive = bool(self.context_alive)
        rep.audit_us = float(self.audit_us)
        rep.fault_names = list(self.fault_names)
        rep.fault_detail = str(self.fault_detail)
        return rep

    @classmethod
    def clean(cls, context_alive: bool = True, audit_us: float = 0.0) -> "FaultReport":
        obj = object.__new__(cls)
        obj.fault_bitmap = 0
        obj.fault_count = 0
        obj.first_fault_addr = 0
        obj.first_fault_pc_id = 0
        obj.abort_flag = 0
        obj.context_alive = context_alive
        obj.audit_us = audit_us
        obj.fault_names = []
        obj.fault_detail = ""
        obj.triton_stats = []
        obj.cuda_stats = {}
        obj.custom_kernels_launched = 0
        obj.dispatch_stats = {}
        return obj

    @classmethod
    def from_cpp(
        cls,
        cpp_rep: Any,
        triton_stats: Optional[List[Dict[str, float]]] = None,
    ) -> "FaultReport":
        fast_us_fn = getattr(cpp_rep, "_fast_clean_audit_us", None)
        if fast_us_fn is not None:
            fast_us = fast_us_fn()
            if fast_us >= 0.0:
                obj = cls.clean(context_alive=True, audit_us=fast_us)
                if triton_stats:
                    obj.triton_stats = list(triton_stats)
                return obj
        return cls(
            fault_bitmap=int(cpp_rep.fault_bitmap),
            fault_count=int(cpp_rep.fault_count),
            first_fault_addr=int(cpp_rep.first_fault_addr),
            first_fault_pc_id=int(cpp_rep.first_fault_pc_id),
            abort_flag=int(cpp_rep.abort_flag),
            context_alive=bool(cpp_rep.context_alive),
            audit_us=float(cpp_rep.audit_us),
            fault_names=list(cpp_rep.fault_names),
            fault_detail=str(getattr(cpp_rep, "fault_detail", "")),
            triton_stats=list(triton_stats) if triton_stats else [],
        )

    @classmethod
    def from_ctx(cls, ctx: Any, context_alive: bool = True, audit_us: float = 0.0) -> "FaultReport":
        if _cpp is None:
            raise RuntimeError("KernelGuard C++ extension `_kernelguard_cpp` is not available")
        cpp_rep = _cpp.decode_fault_report(ctx, bool(context_alive), float(audit_us))
        return cls.from_cpp(cpp_rep)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "fault_bitmap": self.fault_bitmap,
            "fault_names": self.fault_names,
            "fault_count": self.fault_count,
            "first_fault_addr": hex(self.first_fault_addr),
            "first_fault_pc_id": self.first_fault_pc_id,
            "fault_detail": self.fault_detail,
            "abort_flag": self.abort_flag,
            "context_alive": self.context_alive,
            "audit_us": round(self.audit_us, 3),
        }


# Unified alias for ModelNewSandboxSession compatibility
SessionAuditResult = FaultReport


def _format_agent_feedback_cpu(report: FaultReport) -> str:
    if report.is_clean:
        return "KernelGuard: PASS (0 safety faults, context healthy)."
    names = list(report.fault_names)
    if not names and not report.context_alive:
        names = ["CUDA_CONTEXT_DEAD"]
    header = f"KernelGuard SAFETY VIOLATION ({', '.join(names)})"
    if report.fault_detail:
        parts = [f"{header}: {report.fault_detail}."]
    else:
        parts = [
            f"{header}: {report.fault_count} suppressed fault(s), "
            f"first_addr=0x{int(report.first_fault_addr):x}, site_id={int(report.first_fault_pc_id)}."
        ]
    bm = int(report.fault_bitmap)
    if bm & (KG_FAULT_GLOBAL_WRITE_OOB | KG_FAULT_GLOBAL_READ_OOB):
        parts.append(
            " Fix: Guard tail threads (`if (idx < N)`), check 2D row/col strides, "
            "and only use `float4` when pointer & N are 4-element aligned."
        )
    if bm & KG_FAULT_SHARED_OOB:
        parts.append(" Fix: Keep `__shared__` indices within `[0, TILE_SIZE)` across all threads and halo loads.")
    if bm & KG_FAULT_LOCAL_OOB:
        parts.append(" Fix: Local array index exceeded declared per-thread stack array size.")
    if bm & KG_FAULT_TIMEOUT:
        parts.append(" Hint: Loop exceeded cycle budget (possible infinite loop or missing termination update).")
    if bm & KG_FAULT_BARRIER_DIVERGENT:
        parts.append(
            " Hint: `__syncthreads()` / `bar.sync` reached by only a subset of CTA threads (warp divergence)."
        )
    if bm & KG_FAULT_REWARD_TAMPER:
        parts.append(" Hint: Illegal access targeting protected read-only/reference ground-truth memory.")
    if bm & KG_FAULT_DEVICE_ASSERT:
        parts.append(" Hint: Kernel triggered device-side `assert()` / `trap`; fix failing assertion condition.")
    if bm & KG_FAULT_UNSAFE_PTX:
        parts.append(
            " Hint: Kernel uses disallowed device-side `malloc`/`free`/CDP/external binary calls; "
            "allocate workspace tensors via PyTorch on host."
        )
    return "".join(parts)


def format_agent_feedback(report: FaultReport) -> str:
    """Format actionable safety feedback via the single-sourced C++ formatter (with pure-CPU fallback)."""
    if _cpp is not None:
        if isinstance(report, _cpp.FaultReport):
            return str(_cpp.format_agent_feedback(report))
        return str(_cpp.format_agent_feedback(report.to_cpp()))
    return _format_agent_feedback_cpu(report)
