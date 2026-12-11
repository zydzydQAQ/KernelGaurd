"""Microsecond fault bitmap telemetry & structured feedback unified across C++ and Python sandboxes."""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from kernelguard import _kernelguard_cpp as _cpp

# Single-sourced ABI constants from C++ abi.hpp
KG_DEFAULT_STRIDE_MASK: int = int(_cpp.KG_DEFAULT_STRIDE_MASK)

KG_PERM_NONE: int = int(_cpp.KG_PERM_NONE)
KG_PERM_READ: int = int(_cpp.KG_PERM_READ)
KG_PERM_WRITE: int = int(_cpp.KG_PERM_WRITE)
KG_PERM_RW: int = int(_cpp.KG_PERM_RW)

KG_FAULT_NONE: int = int(_cpp.KG_FAULT_NONE)
KG_FAULT_GLOBAL_READ_OOB: int = int(_cpp.KG_FAULT_GLOBAL_READ_OOB)
KG_FAULT_GLOBAL_WRITE_OOB: int = int(_cpp.KG_FAULT_GLOBAL_WRITE_OOB)
KG_FAULT_SHARED_OOB: int = int(_cpp.KG_FAULT_SHARED_OOB)
KG_FAULT_TIMEOUT: int = int(_cpp.KG_FAULT_TIMEOUT)
KG_FAULT_BARRIER_DIVERGENT: int = int(_cpp.KG_FAULT_BARRIER_DIVERGENT)
KG_FAULT_UNMAPPED_PTR: int = int(_cpp.KG_FAULT_UNMAPPED_PTR)
KG_FAULT_REWARD_TAMPER: int = int(_cpp.KG_FAULT_REWARD_TAMPER)
KG_FAULT_DEVICE_ASSERT: int = int(_cpp.KG_FAULT_DEVICE_ASSERT)
KG_FAULT_UNSAFE_PTX: int = int(_cpp.KG_FAULT_UNSAFE_PTX)
KG_FAULT_LOCAL_OOB: int = int(_cpp.KG_FAULT_LOCAL_OOB)
KG_FAULT_HOST_LAUNCH_FLOOD: int = int(_cpp.KG_FAULT_HOST_LAUNCH_FLOOD)


def decode_fault_bitmap(bitmap: int) -> List[str]:
    """Decode a fault bitmask into canonical human-readable fault names."""
    return list(_cpp.decode_fault_bitmap(int(bitmap)))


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
        return bool(
            self.fault_bitmap
            & (KG_FAULT_TIMEOUT | KG_FAULT_BARRIER_DIVERGENT | KG_FAULT_HOST_LAUNCH_FLOOD)
        )

    @property
    def has_reward_tamper(self) -> bool:
        return bool(self.fault_bitmap & KG_FAULT_REWARD_TAMPER)

    def to_cpp(self) -> Any:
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


def format_agent_feedback(report: FaultReport) -> str:
    """Format actionable safety feedback via the single-sourced C++ formatter."""
    if isinstance(report, _cpp.FaultReport):
        return str(_cpp.format_agent_feedback(report))
    return str(_cpp.format_agent_feedback(report.to_cpp()))
