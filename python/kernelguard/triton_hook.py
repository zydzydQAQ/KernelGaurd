"""Unified Idempotent Triton Backend PTX->CUBIN & Launch Interceptor."""

from collections import OrderedDict
from dataclasses import dataclass, field, replace
import hashlib
import os
import re
import secrets
import struct
import tempfile
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple
import weakref

import torch

from kernelguard import _kernelguard_cpp as _cpp
from kernelguard.limits import DEFAULT_CYCLE_BUDGET
from kernelguard.ptx_engine import PtxRewriteOptions, PtxRewriterEngine
from kernelguard.telemetry import FaultReport, KG_DEFAULT_STRIDE_MASK
from kernelguard.vmm_runtime import VmmSandboxArena

_TRITON_INTERCEPTOR_INSTALLED = False
_ORIG_MAKE_CUBIN = None
_ORIG_INIT_HANDLES = None
_ORIG_BACKEND_HASH = None
_ACTIVE_GUARD: Optional["TritonKernelGuard"] = None

# Bounded LRU maps keyed by (cubin_sha256, (security_level, enable_sace))
_PLANS_LRU_MAX = 4096
_VERIFIED_CUBINS_LRU_MAX = 8192
_LAZY_SRC_CACHE: "OrderedDict[Tuple[str, Tuple[str, bool]], Tuple[str, Any, Any, Any, Any, Any, PtxRewriteOptions]]" = OrderedDict()
_PLANS_BY_CUBIN_HASH: "OrderedDict[Tuple[str, Tuple[str, bool]], Tuple[str, Any]]" = OrderedDict()
# Cryptographic allowlist of CUBINs assembled in-process from KernelGuard-rewritten Triton PTX,
# bound to verified (security_level, enable_sace) modes so a write_only CUBIN can NEVER enter KG-Full.
_VERIFIED_TRITON_CUBINS: "OrderedDict[str, Set[Tuple[str, bool]]]" = OrderedDict()

# Fork-safe per-process nonce folded into Triton's CUDABackend.hash() whenever KG rewriting is active
# so fresh/forked processes sharing TRITON_CACHE_DIR never load unverified disk-cached CUBINs.
_PROCESS_CACHE_INIT_PID: int = os.getpid()
_PROCESS_CACHE_NONCE: str = f"{_PROCESS_CACHE_INIT_PID}_{secrets.token_hex(6)}"
_KG_TRACKED_JIT_FNS: "weakref.WeakSet[Any]" = weakref.WeakSet()

_MODE_STRENGTH_ORDER: Tuple[Tuple[str, bool], ...] = (
    ("full", False),
    ("full", True),
    ("write_only", False),
    ("write_only", True),
    ("clamping", False),
    ("clamping", True),
)
_MODE_RANK: Dict[Tuple[str, bool], int] = {m: i for i, m in enumerate(_MODE_STRENGTH_ORDER)}


def _effective_process_cache_nonce() -> str:
    cur_pid = os.getpid()
    if cur_pid != _PROCESS_CACHE_INIT_PID:
        return f"{cur_pid}_{_PROCESS_CACHE_NONCE}"
    return _PROCESS_CACHE_NONCE


def _extract_cubin_bytes(compiled: Any) -> Optional[bytes]:
    cubin = getattr(compiled, "kernel", None)
    if not isinstance(cubin, (bytes, bytearray)):
        asm_map = getattr(compiled, "asm", None)
        if isinstance(asm_map, dict):
            cubin = asm_map.get("cubin")
    return bytes(cubin) if isinstance(cubin, (bytes, bytearray)) else None


def _lru_put_mode(
    cache: "OrderedDict[Tuple[str, Tuple[str, bool]], Any]",
    cubin_sha256: str,
    mode: Tuple[str, bool],
    value: Any,
    max_size: int = _PLANS_LRU_MAX,
) -> None:
    key = (cubin_sha256, mode)
    if key in cache:
        cache.move_to_end(key)
    cache[key] = value
    while len(cache) > max_size:
        cache.popitem(last=False)


def _lru_get_mode(
    cache: "OrderedDict[Tuple[str, Tuple[str, bool]], Any]",
    cubin_sha256: str,
    required_mode: Optional[Tuple[str, bool]] = None,
) -> Optional[Any]:
    req = required_mode if required_mode is not None else _current_required_cubin_mode()
    if req is not None:
        exact_key = (cubin_sha256, req)
        item = cache.get(exact_key)
        if item is not None:
            cache.move_to_end(exact_key)
            return item
    for cand_mode in _MODE_STRENGTH_ORDER:
        if req is not None and not _cubin_mode_satisfies(cand_mode, req):
            continue
        key = (cubin_sha256, cand_mode)
        item = cache.get(key)
        if item is not None:
            cache.move_to_end(key)
            return item
    return None


def _put_plan_lru(cubin_sha256: str, mode: Tuple[str, bool], entry_name: str, plan: Any) -> None:
    _lru_put_mode(_PLANS_BY_CUBIN_HASH, cubin_sha256, mode, (entry_name, plan))


def _get_plan_lru(
    cubin_sha256: str,
    required_mode: Optional[Tuple[str, bool]] = None,
) -> Optional[Tuple[str, Any]]:
    return _lru_get_mode(_PLANS_BY_CUBIN_HASH, cubin_sha256, required_mode)


def _put_lazy_src(
    cubin_sha256: str,
    mode: Tuple[str, bool],
    lazy_meta: Tuple[str, Any, Any, Any, Any, Any, PtxRewriteOptions],
) -> None:
    _lru_put_mode(_LAZY_SRC_CACHE, cubin_sha256, mode, lazy_meta)


def _get_lazy_src(
    cubin_sha256: str,
    required_mode: Optional[Tuple[str, bool]] = None,
) -> Optional[Tuple[str, Any, Any, Any, Any, Any, PtxRewriteOptions]]:
    return _lru_get_mode(_LAZY_SRC_CACHE, cubin_sha256, required_mode)


def _resolve_allow_verified_cubin_fn() -> Optional[Callable[[bool], None]]:
    fn = _SESSION_STATE.set_allow_verified_cubin_fn
    if fn is not None:
        return fn
    if hasattr(_cpp, "connect_hook_bridge"):
        bridge = _cpp.connect_hook_bridge("")
        if bridge.is_attached():
            return lambda allow: bridge.set_allow_verified_cubin(
                bool(allow), int(_SESSION_STATE._session_token)
            )
    return None


def _mode_from_rewrite_opts(opts: PtxRewriteOptions) -> Tuple[str, bool]:
    if getattr(opts, "clamping_only_sfi", False):
        level = "clamping"
    elif bool(getattr(opts, "write_only_sfi", False)):
        level = "write_only"
    else:
        level = "full"
    return (level, bool(getattr(opts, "enable_sace", True)))


def _current_required_cubin_mode() -> Optional[Tuple[str, bool]]:
    g = _ACTIVE_GUARD
    if g is not None:
        return _mode_from_rewrite_opts(g.options)
    if _SESSION_STATE.enabled:
        level = "write_only" if bool(_SESSION_STATE.write_only) else "full"
        return (level, bool(_SESSION_STATE.enable_sace))
    return None


def _cubin_mode_satisfies(
    verified_mode: Tuple[str, bool],
    required_mode: Optional[Tuple[str, bool]],
) -> bool:
    if required_mode is None:
        return True
    v_level, v_sace = verified_mode
    r_level, r_sace = required_mode
    # Security-level lattice: full > write_only > clamping.
    if r_level == "full":
        if v_level != "full":
            return False
    elif r_level == "write_only":
        if v_level not in ("full", "write_only"):
            return False
    elif r_level == "clamping":
        if v_level not in ("full", "write_only", "clamping"):
            return False
    else:
        return False
    if not r_sace and v_sace:
        return False
    return True


def _mark_verified_cubin(cubin_sha256: str, mode: Optional[Tuple[str, bool]] = None) -> None:
    eff_mode = mode if mode is not None else (_current_required_cubin_mode() or ("full", True))
    if cubin_sha256 in _VERIFIED_TRITON_CUBINS:
        _VERIFIED_TRITON_CUBINS.move_to_end(cubin_sha256)
        _VERIFIED_TRITON_CUBINS[cubin_sha256].add(eff_mode)
    else:
        _VERIFIED_TRITON_CUBINS[cubin_sha256] = {eff_mode}
    while len(_VERIFIED_TRITON_CUBINS) > _VERIFIED_CUBINS_LRU_MAX:
        _VERIFIED_TRITON_CUBINS.popitem(last=False)


def _is_verified_cubin_for_mode(
    cubin_sha256: str,
    required_mode: Optional[Tuple[str, bool]] = None,
) -> bool:
    modes = _VERIFIED_TRITON_CUBINS.get(cubin_sha256)
    if not modes:
        return False
    req = required_mode if required_mode is not None else _current_required_cubin_mode()
    return any(_cubin_mode_satisfies(m, req) for m in modes)


def _effective_verified_mode_for_cubin(
    cubin_sha256: str,
    required_mode: Optional[Tuple[str, bool]] = None,
) -> Optional[Tuple[str, bool]]:
    modes = _VERIFIED_TRITON_CUBINS.get(cubin_sha256)
    if not modes:
        return None
    req = required_mode if required_mode is not None else _current_required_cubin_mode()
    if req is not None and req in modes:
        return req
    sat = [m for m in modes if _cubin_mode_satisfies(m, req)]
    if not sat:
        return None
    sat.sort(key=lambda m: _MODE_RANK.get(m, 99))
    return sat[0]


def _sync_single_kcache(
    kcache: Dict[Any, Any],
    stash: Dict[Any, Any],
    bucket_key: Any,
    required_mode: Tuple[str, bool],
) -> None:
    for k, ck in list(kcache.items()):
        ck_mode = getattr(ck, "_kg_compiled_mode", None)
        if ck_mode is None:
            continue  # Raw pre-session entry: never touch (C4 fail-closed!)
        if ck_mode != required_mode:
            stash.setdefault(ck_mode, {}).setdefault(bucket_key, {})[k] = ck
            del kcache[k]
    restore_bucket = stash.get(required_mode, {}).get(bucket_key)
    if restore_bucket:
        for k, ck in list(restore_bucket.items()):
            if k not in kcache:
                kcache[k] = ck
        restore_bucket.clear()


def sync_triton_jit_caches_for_mode(required_mode: Optional[Tuple[str, bool]]) -> None:
    """Isolate in-memory Triton JITFunction caches across KernelGuard modes (e.g. KG-WO -> KG-Full).

    Stashes KG-compiled CompiledKernel entries whose compiled mode does not match `required_mode`
    and restores any matching stashed entry in O(1), while leaving raw/uninstrumented pre-session
    entries untouched so C4 pre-session smuggling continues to fail closed.
    """
    if required_mode is None:
        return
    for jit_fn in list(_KG_TRACKED_JIT_FNS):
        stash = getattr(jit_fn, "_kg_mode_cache_stash", None)
        if stash is None:
            stash = {}
            try:
                setattr(jit_fn, "_kg_mode_cache_stash", stash)
            except Exception:
                continue

        dev_caches = getattr(jit_fn, "device_caches", None)
        if isinstance(dev_caches, dict):
            for dev, entry in list(dev_caches.items()):
                if isinstance(entry, (tuple, list)) and len(entry) >= 1 and isinstance(entry[0], dict):
                    _sync_single_kcache(entry[0], stash, dev, required_mode)

        legacy_cache = getattr(jit_fn, "cache", None)
        if isinstance(legacy_cache, dict):
            for dev, kcache in list(legacy_cache.items()):
                if isinstance(kcache, dict):
                    _sync_single_kcache(kcache, stash, ("legacy", dev), required_mode)


def _collect_const_indices_and_names(
    raw_constants: Any,
    arg_names: Sequence[str],
) -> Tuple[Set[int], Set[str]]:
    const_indices: Set[int] = set()
    const_names: Set[str] = set()
    if not isinstance(raw_constants, dict):
        return const_indices, const_names
    for k in raw_constants.keys():
        key = k[0] if (isinstance(k, tuple) and len(k) == 1) else k
        if isinstance(key, int):
            const_indices.add(key)
        elif isinstance(key, str):
            const_names.add(key)
            if key in arg_names:
                const_indices.add(arg_names.index(key))
    return const_indices, const_names


def _parse_triton_arg_slots(
    compiled: Any,
    entry_plan: Any,
    allow_naked_ptx_infer: bool = False,
) -> Tuple[int, bool, List[Tuple[int, bool, int, bool]], int]:
    """Single source of truth mapping Triton signature entries to PTX `.param` slots."""
    src = getattr(compiled, "src", None)
    sig = getattr(src, "signature", None) if src is not None else None
    if not isinstance(sig, dict):
        return 0, False, [], 0

    sig_len = len(sig)
    if entry_plan is None and not allow_naked_ptx_infer:
        return sig_len, False, [], 0

    raw_constants = getattr(src, "constants", None)
    fn_obj = getattr(src, "fn", None)
    arg_names = list(getattr(fn_obj, "arg_names", ())) if fn_obj is not None else []
    const_indices, const_names = _collect_const_indices_and_names(raw_constants, arg_names)

    plan_params = list(getattr(entry_plan, "params", ())) if entry_plan is not None else []
    slots: List[Tuple[int, bool, int, bool]] = []
    for pos, (sig_key, sig_ty) in enumerate(sig.items()):
        if (isinstance(sig_ty, str) and sig_ty.startswith("tensordesc")) or isinstance(sig_ty, tuple):
            return sig_len, False, [], 0
        if sig_ty == "constexpr" or sig_ty is None:
            continue
        k_name = sig_key if isinstance(sig_key, str) else (arg_names[pos] if pos < len(arg_names) else "")
        if pos in const_indices or k_name in const_names:
            continue
        p_idx = len(slots)
        is_ptr = isinstance(sig_ty, str) and sig_ty.startswith("*")
        if p_idx < len(plan_params):
            bsize = int(plan_params[p_idx].byte_size)
        else:
            bsize = 8 if (is_ptr or sig_ty in ("i64", "u64", "fp64")) else 4
        is_flt = isinstance(sig_ty, str) and any(tok in sig_ty for tok in ("fp", "bf", "f16", "f32", "f64"))
        slots.append((pos, is_ptr, bsize, is_flt))

    if entry_plan is not None:
        orig_cnt = int(entry_plan.orig_param_count)
    else:
        orig_cnt = len(slots)
        asm_m = getattr(compiled, "asm", None)
        ptx_s = asm_m.get("ptx") if isinstance(asm_m, dict) else None
        if isinstance(ptx_s, str):
            m_ent = re.search(r"\.entry\s+\S+\s*\((.*?)\)", ptx_s, re.DOTALL)
            if m_ent:
                orig_cnt = len(re.findall(r"\.param\b", m_ent.group(1)))

    # Triton 3.4+ appends up to 2 trailing hidden scratch pointers (global_scratch, profile_scratch)
    if len(slots) > orig_cnt or (orig_cnt - len(slots)) > 2:
        return sig_len, False, [], 0
    return sig_len, True, slots, orig_cnt - len(slots)


def _validate_lazy_record_mode(
    l_rw_opts: PtxRewriteOptions,
    req_mode: Optional[Tuple[str, bool]],
    compiled_write_only: bool,
    context_label: str,
) -> None:
    l_mode = _mode_from_rewrite_opts(l_rw_opts)
    l_wo = bool(getattr(l_rw_opts, "write_only_sfi", False))
    live_req = _current_required_cubin_mode()
    if (
        (req_mode is not None and not _cubin_mode_satisfies(l_mode, req_mode))
        or (live_req is not None and not _cubin_mode_satisfies(l_mode, live_req))
        or (req_mode is not None and req_mode[0] == "full" and l_wo)
        or (live_req is not None and live_req[0] == "full" and l_wo)
        or (not bool(compiled_write_only) and l_wo)
    ):
        raise RuntimeError(
            f"KernelGuard fail-closed: {context_label} source options mode={l_mode} "
            f"(write_only_sfi={l_wo}) mismatches required mode {live_req or req_mode}"
        )


def _compile_lazy_triton_variant(
    lrec: Tuple[str, Any, Any, Any, Any, Any, PtxRewriteOptions],
    variant: str,
    req_mode: Optional[Tuple[str, bool]],
    compiled_write_only: bool,
) -> bytes:
    """Single fail-closed compiler for on-demand Stage-1 Lazy watchdog/checked Triton variants."""
    l_raw_src, l_backend, l_meta, l_opts, l_args, l_kwargs, l_rw_opts = lrec
    _validate_lazy_record_mode(l_rw_opts, req_mode, compiled_write_only, f"lazy {variant}")
    vopts = replace(
        l_rw_opts,
        enable_dual_entry_dispatch=False,
        entry_emit_mode="watchdog_only" if variant == "watchdog" else "checked_only",
    )
    vrr = _cpp.rewrite_ptx(l_raw_src, vopts.to_cpp())
    if not vrr.success:
        raise RuntimeError(f"KernelGuard lazy {variant} rewrite failed: {vrr.error_msg}")
    if variant == "watchdog":
        _SESSION_STATE.lazy_wd_compiles += 1
    else:
        _SESSION_STATE.lazy_checked_compiles += 1
    vcubin = _ORIG_MAKE_CUBIN(l_backend, vrr.rewritten_ptx, l_meta, l_opts, *l_args, **l_kwargs)
    if not isinstance(vcubin, (bytes, bytearray)) or not vcubin:
        raise RuntimeError(f"KernelGuard lazy {variant} cubin compilation returned empty output")
    vcubin_bytes = bytes(vcubin)
    _mark_verified_cubin(hashlib.sha256(vcubin_bytes).hexdigest(), _mode_from_rewrite_opts(vopts))
    return vcubin_bytes


def _build_cpp_triton_handle(
    compiled: Any,
    entry_name: str,
    entry_plan: Any,
    cubin_bytes: Optional[bytes],
    is_verified_cubin: bool,
    allow_direct_launch: bool,
    compiled_write_only: bool = False,
    compiled_sace: bool = True,
    required_mode: Optional[Tuple[str, bool]] = None,
) -> Optional[Any]:
    """Pre-compile Triton argument extraction & CUfunction metadata into a C++ CompiledTritonHandle ONCE."""
    mod_h = getattr(compiled, "module", None)
    if mod_h is None:
        return None
    mod_int = int(mod_h)
    fn_h = int(getattr(compiled, "function", 0) or 0)
    md = getattr(compiled, "metadata", None)
    smem = int(getattr(md, "shared", 0) or 0) if md is not None else 0
    block_x = int(getattr(md, "num_warps", 4) or 4) * 32 if md is not None else 128

    sig_len, extractable, slots, trailing_zero_pads = _parse_triton_arg_slots(
        compiled, entry_plan, allow_naked_ptx_infer=bool(allow_direct_launch)
    )
    can_direct = (
        bool(allow_direct_launch)
        and extractable
        and mod_int != 0
        and fn_h != 0
        and int(getattr(md, "global_scratch_size", 0) or 0) == 0
        and int(getattr(md, "profile_scratch_size", 0) or 0) == 0
        and int(getattr(md, "num_ctas", 1) or 1) <= 1
        and not bool(getattr(md, "launch_cooperative_grid", False))
        and not bool(getattr(md, "launch_pdl", False))
    )
    cubin_b = bytes(cubin_bytes) if isinstance(cubin_bytes, (bytes, bytearray)) else b""
    cpp_handle = _cpp.build_compiled_triton_handle(
        mod_int,
        fn_h,
        str(entry_name or ""),
        int(block_x),
        int(smem),
        entry_plan,
        int(sig_len),
        bool(extractable),
        slots,
        int(trailing_zero_pads),
        bool(can_direct),
        cubin_b,
        bool(is_verified_cubin),
        compiled if allow_direct_launch else None,
        bool(compiled_write_only),
        bool(compiled_sace),
    )
    if cpp_handle is not None and cubin_b:
        req_mode: Optional[Tuple[str, bool]] = required_mode
        if req_mode is None and is_verified_cubin:
            req_mode = ("write_only" if compiled_write_only else "full", bool(compiled_sace))
        cubin_sha = hashlib.sha256(cubin_b).hexdigest()
        lrec = _get_lazy_src(cubin_sha, req_mode)
        if lrec is not None:
            _validate_lazy_record_mode(lrec[6], req_mode, compiled_write_only, "lazy fallback")
            cpp_handle.set_lazy_compile_cb(
                lambda variant: _compile_lazy_triton_variant(lrec, variant, req_mode, compiled_write_only)
            )
    return cpp_handle


def _extract_triton_ptx_param_bits(
    compiled_kernel: Any,
    user_args: Sequence[Any],
    plan: Any,
) -> Optional[Tuple[List[int], List[int]]]:
    """Map Triton runtime user_args to PTX .param raw 64-bit values for non-direct slow-path launches."""
    sig_len, extractable, slots, trailing_zero_pads = _parse_triton_arg_slots(
        compiled_kernel, plan, allow_naked_ptx_infer=False
    )
    if not extractable or len(user_args) < sig_len:
        return None

    raw_vals: List[int] = []
    ptr_vals: List[int] = []
    for pos, is_ptr_sig, bsize, _ in slots:
        val = user_args[pos]
        if val is None:
            return None
        if hasattr(val, "tensor") and hasattr(val, "alloc"):
            p = int(val.data_ptr)
            raw_vals.append(p)
            ptr_vals.append(p)
        elif isinstance(val, torch.Tensor):
            p = int(val.data_ptr())
            raw_vals.append(p)
            ptr_vals.append(p)
        elif is_ptr_sig and hasattr(val, "data_ptr"):
            p = int(val.data_ptr() if callable(val.data_ptr) else val.data_ptr)
            raw_vals.append(p)
            ptr_vals.append(p)
        elif isinstance(val, bool):
            raw_vals.append(1 if val else 0)
            ptr_vals.append(0)
        elif isinstance(val, int):
            raw_vals.append(int(val) & 0xFFFFFFFFFFFFFFFF)
            ptr_vals.append(0)
        elif isinstance(val, float):
            if bsize == 4:
                raw_vals.append(struct.unpack("<I", struct.pack("<f", val))[0])
            else:
                raw_vals.append(struct.unpack("<Q", struct.pack("<d", val))[0])
            ptr_vals.append(0)
        else:
            return None

    for _ in range(trailing_zero_pads):
        raw_vals.append(0)
        ptr_vals.append(0)
    return raw_vals, ptr_vals


@dataclass
class _SessionTritonState:
    enabled: bool = False
    write_only: bool = False
    enable_sace: bool = True
    custom_timing: bool = False
    cycle_budget: int = DEFAULT_CYCLE_BUDGET
    _py_launch_count: int = 0
    is_hook_enabled_fn: Optional[Callable[[], bool]] = None
    set_allow_verified_cubin_fn: Optional[Callable[[bool], None]] = None
    stats_log: List[Dict[str, float]] = field(default_factory=list)
    lazy_single_entry: bool = False
    lazy_fast_compiles: int = 0
    lazy_wd_compiles: int = 0
    lazy_checked_compiles: int = 0
    _session_token: int = 0

    @property
    def launch_count(self) -> int:
        return int(self._py_launch_count) + int(_cpp.get_triton_session_launch_count())

    @launch_count.setter
    def launch_count(self, value: int) -> None:
        self._py_launch_count = int(value)
        if int(value) == 0:
            _cpp.set_triton_session_config(
                bool(self.enabled),
                bool(self.custom_timing),
                int(self.cycle_budget),
                True,
                bool(self.write_only),
                bool(self.enable_sace),
            )


_SESSION_STATE = _SessionTritonState()


def get_session_triton_state() -> _SessionTritonState:
    return _SESSION_STATE


def install_triton_interceptor() -> None:
    """Idempotently wrap Triton's CUDABackend.make_cubin, CUDABackend.hash & CompiledKernel._init_handles ONCE."""
    global _TRITON_INTERCEPTOR_INSTALLED, _ORIG_MAKE_CUBIN, _ORIG_INIT_HANDLES, _ORIG_BACKEND_HASH
    if _TRITON_INTERCEPTOR_INSTALLED:
        return

    try:
        from triton.backends.nvidia.compiler import CUDABackend
        from triton.compiler.compiler import CompiledKernel
    except ImportError:
        return

    _ORIG_MAKE_CUBIN = CUDABackend.make_cubin
    _ORIG_INIT_HANDLES = CompiledKernel._init_handles
    _ORIG_BACKEND_HASH = getattr(CUDABackend, "hash", None)

    def _unified_backend_hash(self: Any) -> str:
        base = _ORIG_BACKEND_HASH(self)
        g = _ACTIVE_GUARD
        if g is not None:
            return f"{base}-kg_g{g._opts_tag()}-{_effective_process_cache_nonce()}"
        if _SESSION_STATE.enabled and (
            _SESSION_STATE.is_hook_enabled_fn is None or _SESSION_STATE.is_hook_enabled_fn()
        ):
            lazy_b = 1 if (_SESSION_STATE.lazy_single_entry or os.environ.get("KG_LAZY_SINGLE_ENTRY", "0") == "1") else 0
            return (
                f"{base}-kg_s_wo{1 if _SESSION_STATE.write_only else 0}"
                f"_sace{1 if _SESSION_STATE.enable_sace else 0}_lz{lazy_b}-{_effective_process_cache_nonce()}"
            )
        return base

    def _unified_make_cubin(self: Any, src: Any, metadata: Any, options: Any, *args: Any, **kwargs: Any) -> Any:
        rewritten_entry_name = ""
        rewritten_plan = None
        rewritten_mode: Optional[Tuple[str, bool]] = None
        lazy_meta = None
        if isinstance(src, str) and ".entry" in src:
            g = _ACTIVE_GUARD
            if g is not None:
                raw_src = src
                g.last_raw_ptx = raw_src
                use_lazy = (
                    getattr(g.options, "entry_emit_mode", "eager") == "fast_only"
                    or bool(_SESSION_STATE.lazy_single_entry)
                    or (os.environ.get("KG_LAZY_SINGLE_ENTRY", "0") == "1")
                )
                eff_opts = (
                    replace(g.options, entry_emit_mode="fast_only")
                    if (use_lazy and getattr(g.options, "entry_emit_mode", "eager") != "fast_only")
                    else g.options
                )
                rr = g.rewriter.rewrite(raw_src, eff_opts)
                if not rr.success:
                    raise RuntimeError(f"KernelGuard Triton PTX rewrite failed: {rr.error_msg}")
                g.last_rewritten_ptx = rr.rewritten_ptx
                entry = rr.entry_names[0] if rr.entry_names else ""
                g.last_entry_name = entry
                g.last_entry_plan = rr.entry_plans.get(entry)
                rewritten_entry_name = entry
                rewritten_plan = g.last_entry_plan
                rewritten_mode = _mode_from_rewrite_opts(eff_opts)
                g.last_has_checked_clone = (
                    bool(g.last_entry_plan.has_checked_clone)
                    if g.last_entry_plan is not None
                    else False
                )
                st = PtxRewriterEngine.stats_to_dict(rr.stats)
                g.last_rewrite_stats = st
                g.rewrite_history.append(st)
                if use_lazy:
                    _SESSION_STATE.lazy_fast_compiles += 1
                    lazy_meta = (raw_src, self, metadata, options, args, kwargs, eff_opts)
                src = rr.rewritten_ptx
            elif _SESSION_STATE.enabled and (
                _SESSION_STATE.is_hook_enabled_fn is None or _SESSION_STATE.is_hook_enabled_fn()
            ):
                use_lazy = bool(_SESSION_STATE.lazy_single_entry) or (os.environ.get("KG_LAZY_SINGLE_ENTRY", "0") == "1")
                raw_src = src
                opts = PtxRewriteOptions(
                    enable_sace=_SESSION_STATE.enable_sace,
                    write_only_sfi=bool(_SESSION_STATE.write_only),
                    abi_mode="const_symbol",
                    enable_dual_entry_dispatch=True,
                    entry_emit_mode="fast_only" if use_lazy else "eager",
                )
                rr = _cpp.rewrite_ptx(raw_src, opts.to_cpp())
                if not rr.success:
                    raise RuntimeError(f"KernelGuard Triton PTX rewrite failed: {rr.error_msg}")
                _SESSION_STATE.stats_log.append(PtxRewriterEngine.stats_to_dict(rr.stats))
                rewritten_entry_name = rr.entry_names[0] if rr.entry_names else ""
                rewritten_plan = rr.entry_plans.get(rewritten_entry_name) if rewritten_entry_name else None
                rewritten_mode = _mode_from_rewrite_opts(opts)
                if use_lazy:
                    _SESSION_STATE.lazy_fast_compiles += 1
                    lazy_meta = (raw_src, self, metadata, options, args, kwargs, opts)
                src = rr.rewritten_ptx

        cubin = _ORIG_MAKE_CUBIN(self, src, metadata, options, *args, **kwargs)
        if isinstance(cubin, (bytes, bytearray)) and (rewritten_plan is not None or rewritten_entry_name):
            cubin_sha = hashlib.sha256(cubin).hexdigest()
            eff_mode = rewritten_mode if rewritten_mode is not None else (_current_required_cubin_mode() or ("full", True))
            if rewritten_plan is not None:
                _put_plan_lru(cubin_sha, eff_mode, rewritten_entry_name, rewritten_plan)
                if lazy_meta is not None:
                    _put_lazy_src(cubin_sha, eff_mode, lazy_meta)
            _mark_verified_cubin(cubin_sha, eff_mode)
        return cubin

    def _unified_init_handles(self: Any) -> None:
        cubin_pre = _extract_cubin_bytes(self)
        req_mode = _current_required_cubin_mode()
        cubin_sha = hashlib.sha256(cubin_pre).hexdigest() if cubin_pre is not None else ""
        is_verified_kg_cubin = bool(cubin_sha) and _is_verified_cubin_for_mode(cubin_sha, req_mode)
        if req_mode is not None and not is_verified_kg_cubin:
            if cubin_sha and cubin_sha in _VERIFIED_TRITON_CUBINS:
                raise RuntimeError(
                    f"KernelGuard fail-closed: cached Triton CUBIN verified only for "
                    f"{sorted(_VERIFIED_TRITON_CUBINS[cubin_sha])} cannot be admitted into required mode {req_mode}"
                )
            raise RuntimeError(
                f"KernelGuard fail-closed: unverified Triton CUBIN (e.g. stale disk-cache hit without in-process "
                f"PTX rewrite/plan) rejected for active mode {req_mode}"
            )
        allow_fn = _resolve_allow_verified_cubin_fn()
        if is_verified_kg_cubin and allow_fn is not None:
            allow_fn(True)
            try:
                _ORIG_INIT_HANDLES(self)
            finally:
                allow_fn(False)
        else:
            _ORIG_INIT_HANDLES(self)

        eff_mode = _effective_verified_mode_for_cubin(cubin_sha, req_mode) if is_verified_kg_cubin else None
        if eff_mode is not None:
            self._kg_compiled_mode = eff_mode
            src_obj = getattr(self, "src", None)
            fn_obj = getattr(src_obj, "fn", None) if src_obj is not None else None
            if fn_obj is not None:
                try:
                    _KG_TRACKED_JIT_FNS.add(fn_obj)
                except TypeError:
                    pass

        if getattr(self, "_kg_wrapped", False):
            return
        # Wrap `self.run` whenever ModelNew session hooks or custom timing are active;
        # standalone TritonKernelGuard uses its direct C++ TritonGuardRuntime hot path.
        if (
            not _SESSION_STATE.enabled
            and not _SESSION_STATE.custom_timing
            and _SESSION_STATE.is_hook_enabled_fn is None
        ):
            return
        self._kg_wrapped = True
        if getattr(self, "module", None) is None:
            return
        kname = getattr(self, "name", "") or getattr(getattr(self, "metadata", None), "name", "")
        cubin_bytes = _extract_cubin_bytes(self)
        entry_plan = None
        lookup_mode = eff_mode if eff_mode is not None else req_mode
        if cubin_bytes is not None:
            cb_sha = cubin_sha if (cubin_pre is not None and cubin_bytes == cubin_pre and cubin_sha) else hashlib.sha256(cubin_bytes).hexdigest()
            cached_plan = _get_plan_lru(cb_sha, lookup_mode)
            if cached_plan is not None:
                entry_plan = cached_plan[1]
        self._kg_entry_plan = entry_plan
        orig_run = self.run
        compiled_wo = bool(eff_mode is not None and eff_mode[0] != "full")
        compiled_sace = bool(eff_mode[1]) if eff_mode is not None else True
        cpp_handle = _build_cpp_triton_handle(
            self,
            kname,
            entry_plan,
            cubin_bytes,
            is_verified_kg_cubin,
            allow_direct_launch=False,
            compiled_write_only=compiled_wo,
            compiled_sace=compiled_sace,
            required_mode=lookup_mode,
        )
        if _SESSION_STATE.enabled and entry_plan is None:
            if cpp_handle is None or int(cpp_handle.checked_fn) == 0:
                self._kg_wrapped = False
                raise RuntimeError(
                    f"KernelGuard fail-closed: Triton kernel '{kname}' missing RewrittenEntryPlan and "
                    f"__kg_checked fallback during active sandbox session"
                )
        if cpp_handle is not None:
            self._kg_checked_fn = int(cpp_handle.checked_fn)
            self._kg_cpp_handle = cpp_handle
            self.run = _cpp.TritonSessionProxy(cpp_handle, orig_run)

    CUDABackend.make_cubin = _unified_make_cubin
    CompiledKernel._init_handles = _unified_init_handles
    if _ORIG_BACKEND_HASH is not None:
        CUDABackend.hash = _unified_backend_hash
    _TRITON_INTERCEPTOR_INSTALLED = True


def _resolve_grid_tuple(grid: Any, meta: Dict[str, Any]) -> Optional[Tuple[int, int, int]]:
    if callable(grid):
        try:
            g_resolved = grid(meta)
        except Exception:
            return None
    else:
        g_resolved = grid
    if isinstance(g_resolved, int):
        return (int(g_resolved), 1, 1)
    if len(g_resolved) == 1:
        return (int(g_resolved[0]), 1, 1)
    if len(g_resolved) == 2:
        return (int(g_resolved[0]), int(g_resolved[1]), 1)
    return (int(g_resolved[0]), int(g_resolved[1]), int(g_resolved[2]))


def _resolve_grid_for_cached_handle(
    grid: Any,
    st_meta: Optional[Tuple[Dict[str, float], Dict[str, Any]]],
    kwargs: Dict[str, Any],
) -> Optional[Tuple[int, int, int]]:
    if isinstance(grid, tuple):
        return (
            int(grid[0]),
            int(grid[1]) if len(grid) > 1 else 1,
            int(grid[2]) if len(grid) > 2 else 1,
        )
    if kwargs:
        meta_for_grid = dict(st_meta[1]) if st_meta is not None else {}
        meta_for_grid.update(kwargs)
    else:
        meta_for_grid = st_meta[1] if st_meta is not None else {}
    return _resolve_grid_tuple(grid, meta_for_grid)


def _extract_meta_defaults(compiled: Any, kwargs: Dict[str, Any]) -> Dict[str, Any]:
    meta: Dict[str, Any] = {}
    src = getattr(compiled, "src", None)
    fn_obj = getattr(src, "fn", None) if src is not None else None
    arg_names = list(getattr(fn_obj, "arg_names", ())) if fn_obj is not None else []
    raw_constants = getattr(src, "constants", None) if src is not None else None
    if isinstance(raw_constants, dict):
        for k, v in raw_constants.items():
            key = k[0] if (isinstance(k, tuple) and len(k) == 1) else k
            if isinstance(key, str):
                meta[key] = v
            elif isinstance(key, int) and 0 <= key < len(arg_names):
                meta[arg_names[key]] = v
    meta.update(kwargs)
    return meta


def _jit_fn_constexpr_mask(jit_fn: Any) -> int:
    """Return bitmask of positional constexpr indices for plain Triton JITFunction, or -1 if autotuned/dynamic."""
    if hasattr(jit_fn, "configs") or hasattr(jit_fn, "values"):
        return -1
    if not hasattr(jit_fn, "arg_names") or not hasattr(jit_fn, "constexprs"):
        return -1
    ug = getattr(jit_fn, "used_global_vals", None)
    if isinstance(ug, dict) and ug:
        for k, v in ug.items():
            if isinstance(k, tuple) and len(k) == 2 and isinstance(v, tuple) and len(v) == 2 and isinstance(v[1], dict):
                if v[1].get(k[0]) is not v[0]:
                    return -1
            else:
                return -1
    mask = 0
    for idx in getattr(jit_fn, "constexprs", ()):
        if isinstance(idx, int):
            if idx >= 64:
                return -1
            mask |= (1 << idx)
    return mask


_JIT_FN_UID_COUNTER = 0
_JIT_FN_UID_LOCK = threading.Lock()
_GET_RAW_STREAM = getattr(getattr(torch, "_C", None), "_cuda_getCurrentRawStream", None)


def _get_jit_fn_uid(jit_fn: Any) -> int:
    uid = getattr(jit_fn, "_kg_uid", None)
    if uid is not None:
        return uid
    global _JIT_FN_UID_COUNTER
    with _JIT_FN_UID_LOCK:
        uid = getattr(jit_fn, "_kg_uid", None)
        if uid is None:
            _JIT_FN_UID_COUNTER += 1
            uid = _JIT_FN_UID_COUNTER
            try:
                setattr(jit_fn, "_kg_uid", uid)
            except Exception:
                return id(jit_fn)
    return uid


def _current_raw_stream_handle() -> int:
    if _GET_RAW_STREAM is not None:
        try:
            return int(_GET_RAW_STREAM(torch.cuda.current_device()))
        except Exception:
            pass
    try:
        return int(torch.cuda.current_stream().cuda_stream)
    except Exception:
        return 0


class TritonKernelGuard:
    """Hooks Triton's NVIDIA backend PTX->CUBIN stage via the unified KernelGuard interceptor."""

    def __init__(
        self,
        arena: VmmSandboxArena,
        options: Optional[PtxRewriteOptions] = None,
        cycle_budget: int = DEFAULT_CYCLE_BUDGET,
        bypass_rewrite: bool = False,
        lazy_single_entry: bool = False,
    ) -> None:
        self.arena = arena
        if options is None:
            options = PtxRewriteOptions(abi_mode="const_symbol")
        else:
            options.abi_mode = "const_symbol"
        if lazy_single_entry and getattr(options, "entry_emit_mode", "eager") == "eager":
            options = replace(options, entry_emit_mode="fast_only")
        self.options = options
        self.lazy_single_entry = bool(
            lazy_single_entry or getattr(self.options, "entry_emit_mode", "eager") == "fast_only"
        )
        self.bypass_rewrite = bool(bypass_rewrite)
        self.rewriter = PtxRewriterEngine(self.options)
        self.cycle_budget = int(cycle_budget)
        self.last_rewrite_stats: Dict[str, float] = {}
        self.last_raw_ptx: str = ""
        self.last_rewritten_ptx: str = ""
        self.last_entry_plan: Optional[Any] = None
        self.last_has_checked_clone: bool = False
        self.last_entry_name: str = ""
        self.rewrite_history: List[Dict[str, float]] = []
        self._cpp_rt = _cpp.TritonGuardRuntime(2048)
        self._meta_by_handle: "OrderedDict[int, Tuple[Dict[str, float], Dict[str, Any]]]" = OrderedDict()

    def _opts_tag(self) -> int:
        emit_mode = str(getattr(self.options, "entry_emit_mode", "eager"))
        if emit_mode == "eager" and (
            bool(_SESSION_STATE.lazy_single_entry) or os.environ.get("KG_LAZY_SINGLE_ENTRY", "0") == "1"
        ):
            emit_mode = "fast_only"
        emit_bits = {"fast_only": 1, "watchdog_only": 2, "checked_only": 3}.get(emit_mode, 0)
        return (
            (1 if self.options.enable_sace else 0)
            | (2 if self.options.write_only_sfi else 0)
            | (4 if self.options.clamping_only_sfi else 0)
            | (8 if self.options.enable_uniform_hoisting else 0)
            | (16 if self.options.enable_static_barrier_proof else 0)
            | (32 if self.options.enable_loop_watchdog else 0)
            | (64 if self.bypass_rewrite else 0)
            | (emit_bits << 7)
        )

    def _fn_key_id(self, jit_fn: Any) -> int:
        return ((_get_jit_fn_uid(jit_fn) << 9) ^ self._opts_tag()) & 0xFFFFFFFFFFFFFFFF

    def _put_handle_meta(self, handle_id: int, stats: Dict[str, float], meta_defaults: Dict[str, Any]) -> None:
        if handle_id in self._meta_by_handle:
            self._meta_by_handle.move_to_end(handle_id)
        self._meta_by_handle[handle_id] = (dict(stats), dict(meta_defaults))
        while len(self._meta_by_handle) > 4096:
            self._meta_by_handle.popitem(last=False)

    def _resolve_lazy_triton_variant(self, compiled_kernel: Any, target_entry_name: str) -> Tuple[int, int]:
        """Fail-closed on-demand lazy compilation for non-direct TritonKernelGuard launches (e.g. autotune)."""
        want_wd = target_entry_name.endswith("__kg_wd")
        want_chk = target_entry_name.endswith("__kg_checked")
        if not (want_wd or want_chk):
            raise RuntimeError(f"KernelGuard missing target entry '{target_entry_name}' in Triton module")
        variant = "watchdog" if want_wd else "checked"
        base_entry = target_entry_name[:-7] if want_wd else target_entry_name[:-12]

        req_mode = _mode_from_rewrite_opts(self.options)
        cache_key = (variant, req_mode)
        cache = getattr(compiled_kernel, "_kg_lazy_variants", None)
        if cache is None:
            cache = {}
            setattr(compiled_kernel, "_kg_lazy_variants", cache)
        if cache_key in cache:
            _, lmod_h, lfn_h = cache[cache_key]
            return int(lmod_h), int(lfn_h)

        if torch.cuda.is_initialized() and torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "KernelGuard lazy fallback compilation cannot run during active CUDA Graph stream capture; use eager multi-version mode"
            )

        cubin_b = _extract_cubin_bytes(compiled_kernel)
        if cubin_b is None:
            raise RuntimeError(f"KernelGuard lazy {variant} fallback unavailable: missing fast cubin bytes")
        lrec = _get_lazy_src(hashlib.sha256(cubin_b).hexdigest(), req_mode)
        if lrec is None:
            raise RuntimeError(
                f"KernelGuard lazy {variant} fallback unavailable: source record evicted or missing for mode {req_mode}"
            )
        vcubin = _compile_lazy_triton_variant(lrec, variant, req_mode, bool(self.options.write_only_sfi))
        md = getattr(compiled_kernel, "metadata", None)
        smem = int(getattr(md, "shared", 0) or 0) if md is not None else 0
        lmod_obj, lmod_h, lfn_h = _cpp.load_verified_cubin_module(vcubin, base_entry, smem)
        cache[cache_key] = (lmod_obj, int(lmod_h), int(lfn_h))
        return int(lmod_h), int(lfn_h)

    def _bind_ctx_to_triton_module(
        self,
        compiled_kernel: Any,
        dev_ctx_ptr: int,
        target_entry_name: Optional[str] = None,
    ) -> None:
        """Bind `__kg_ctx_global` and select fast vs checked CUfunction fail-closed via `_kernelguard_cpp`."""
        if hasattr(compiled_kernel, "_init_handles"):
            compiled_kernel._init_handles()
        mod_handle = getattr(compiled_kernel, "module", None)
        if mod_handle is None:
            raise RuntimeError("Could not access Triton CompiledKernel.module handle")

        active_mod_h = int(mod_handle)
        if target_entry_name:
            fn_h = int(_cpp.get_module_function(active_mod_h, target_entry_name))
            if fn_h != 0:
                compiled_kernel.function = fn_h
            elif target_entry_name.endswith("__kg_checked") or target_entry_name.endswith("__kg_wd"):
                try:
                    active_mod_h, lazy_fn_h = self._resolve_lazy_triton_variant(compiled_kernel, target_entry_name)
                except Exception as exc:
                    if target_entry_name.endswith("__kg_wd"):
                        chk_name = target_entry_name[:-7] + "__kg_checked"
                        active_mod_h, lazy_fn_h = self._resolve_lazy_triton_variant(compiled_kernel, chk_name)
                    else:
                        raise RuntimeError(
                            f"KernelGuard fail-closed: lazy fallback '{target_entry_name}' failed: {exc}"
                        ) from exc
                compiled_kernel.function = lazy_fn_h
            else:
                raise RuntimeError(
                    f"KernelGuard fail-closed: target entry '{target_entry_name}' not found in Triton module"
                )
        _cpp.set_module_global_u64(active_mod_h, "__kg_ctx_global", int(dev_ctx_ptr), 0)

    def _run_triton_slow_fallback(
        self,
        jit_fn: Any,
        grid: Any,
        call_args: List[Any],
        param_ptrs: List[int],
        kwargs: Dict[str, Any],
        compiled_list: List[Any],
        active_plan: Any,
        active_entry_name: str,
        cubin_sha: str,
        req_guard_mode: Tuple[str, bool],
        g_tuple: Tuple[int, int, int],
        actual_block_x: int,
        actual_smem: int,
        budget: int,
        lock_ref: bool,
    ) -> Tuple[FaultReport, float]:
        """Fail-closed launch path for non-direct kernels (autotune, TMA tensordesc, scratch buffers)."""
        compiled = compiled_list[0]
        dctx = self.arena.cpp_arena.acquire_device_ctx_slot()
        if lock_ref:
            self.arena.lock_ref_regions()
        try:
            dims = _cpp.LaunchDims(g_tuple[0], g_tuple[1], g_tuple[2], actual_block_x, 1, 1, actual_smem)
            policy = _cpp.LaunchPolicy(budget, KG_DEFAULT_STRIDE_MASK)
            snapshot = self.arena.cpp_arena.cached_snapshot_regions()

            if active_plan is not None:
                src_obj = getattr(compiled, "src", None)
                fn_obj = getattr(src_obj, "fn", None) if src_obj is not None else None
                arg_names = list(getattr(fn_obj, "arg_names", ())) if fn_obj is not None else []
                sig_obj = getattr(src_obj, "signature", None) if src_obj is not None else None
                full_user_args = list(call_args)
                if isinstance(sig_obj, dict) and len(full_user_args) < len(sig_obj):
                    for pos in range(len(full_user_args), len(sig_obj)):
                        aname = arg_names[pos] if pos < len(arg_names) else ""
                        full_user_args.append(kwargs.get(aname, None))
                extracted = _extract_triton_ptx_param_bits(compiled, full_user_args, active_plan)
                if extracted is not None:
                    filt_raw, filt_ptrs = extracted
                    prep = active_plan.prepare_launch(snapshot, filt_raw, dims, policy)
                    hctx = prep.host_ctx
                    target_entry = prep.target_entry
                    param_ptrs = filt_ptrs
                    tier = 1 if prep.used_watchdog_clone else (2 if prep.used_checked_clone else 0)
                    _cpp.record_dispatch_event(tier, not bool(prep.preconditions_satisfied))
                else:
                    hctx = _cpp.assemble_guard_ctx(snapshot, policy, actual_smem, param_ptrs)
                    target_entry = (
                        active_plan.checked_entry_name
                        if active_plan.has_checked_clone
                        else (active_entry_name or None)
                    )
                    _cpp.record_dispatch_event(2 if active_plan.has_checked_clone else 0, True)
            else:
                hctx = _cpp.assemble_guard_ctx(snapshot, policy, actual_smem, param_ptrs)
                needs_plan_guard = (
                    bool(self.options.enable_sace)
                    or bool(self.options.enable_dual_entry_dispatch)
                    or getattr(self.options, "entry_emit_mode", "eager") == "fast_only"
                    or bool(_SESSION_STATE.lazy_single_entry)
                    or os.environ.get("KG_LAZY_SINGLE_ENTRY", "0") == "1"
                )
                if needs_plan_guard:
                    chk_entry = f"{active_entry_name}__kg_checked" if active_entry_name else ""
                    mod_h_cur = int(getattr(compiled, "module", 0) or 0)
                    has_eager_chk = bool(chk_entry and mod_h_cur and _cpp.get_module_function(mod_h_cur, chk_entry) != 0)
                    has_lazy_src = bool(cubin_sha and _get_lazy_src(cubin_sha, req_guard_mode) is not None)
                    if chk_entry and (has_eager_chk or has_lazy_src):
                        target_entry = chk_entry
                        _cpp.record_dispatch_event(2, True)
                    else:
                        raise RuntimeError(
                            f"KernelGuard fail-closed: missing RewrittenEntryPlan and __kg_checked fallback "
                            f"for SACE/fast_only Triton kernel '{active_entry_name}'; refusing unchecked dispatch"
                        )
                else:
                    target_entry = active_entry_name or None
                    _cpp.record_dispatch_event(0, False)

            self.arena.cpp_arena.upload_ctx(dctx, hctx, 0)
            orig_compiled_fns = [(ck_i, getattr(ck_i, "function", None)) for ck_i in compiled_list]
            try:
                self._bind_ctx_to_triton_module(compiled, dctx, target_entry_name=target_entry)
                for ck_extra in compiled_list[1:]:
                    ex_cubin = _extract_cubin_bytes(ck_extra)
                    ex_plan = None
                    ex_ename = getattr(ck_extra, "name", "")
                    if ex_cubin is not None:
                        ex_cp = _get_plan_lru(hashlib.sha256(ex_cubin).hexdigest(), req_guard_mode)
                        if ex_cp is not None:
                            ex_ename, ex_plan = ex_cp
                    if ex_plan is not None and ex_plan.has_checked_clone:
                        ex_target = ex_plan.checked_entry_name
                    elif ex_plan is None and (
                        bool(self.options.enable_sace)
                        or bool(self.options.enable_dual_entry_dispatch)
                        or getattr(self.options, "entry_emit_mode", "eager") == "fast_only"
                    ):
                        ex_target = f"{ex_ename}__kg_checked" if ex_ename else None
                    else:
                        ex_target = ex_ename or None
                    self._bind_ctx_to_triton_module(ck_extra, dctx, target_entry_name=ex_target)
                ev0 = torch.cuda.Event(enable_timing=True)
                ev1 = torch.cuda.Event(enable_timing=True)
                ev0.record()
                jit_fn[grid](*call_args, **kwargs)
                ev1.record()
            finally:
                for ck_i, ofn in orig_compiled_fns:
                    if ofn is not None:
                        ck_i.function = ofn

            alive = (_cpp.check_cuda_context_health() == 0)
            kernel_ms = ev0.elapsed_time(ev1) if alive else -1.0
            t_aud0 = time.perf_counter()
            if alive:
                out_ctx = self.arena.cpp_arena.download_ctx_header(dctx, 0)
                audit_us = (time.perf_counter() - t_aud0) * 1e6
                report = FaultReport.from_ctx(out_ctx, context_alive=True, audit_us=audit_us)
                if not report.is_clean and report.first_fault_addr != 0:
                    report.fault_detail = str(
                        _cpp.describe_fault_address(
                            snapshot, int(report.first_fault_addr), int(report.fault_bitmap), param_ptrs
                        )
                    )
            else:
                report = FaultReport(context_alive=False, audit_us=(time.perf_counter() - t_aud0) * 1e6)
            return report, float(kernel_ms)
        finally:
            if lock_ref:
                try:
                    self.arena.unlock_ref_regions()
                except Exception:
                    pass

    def run_triton_kernel(
        self,
        jit_fn: Any,
        grid: Any,
        *args: Any,
        cycle_budget: Optional[int] = None,
        smem_limit: int = 49152,
        lock_ref: bool = True,
        **kwargs: Any,
    ) -> Tuple[FaultReport, float, Dict[str, float]]:
        """Compile (with PTX rewriting hooked unless bypass_rewrite=True), plan launch in C++, run, and audit."""
        budget = self.cycle_budget if cycle_budget is None else int(cycle_budget)
        ce_mask = _jit_fn_constexpr_mask(jit_fn)
        fn_key_id = self._fn_key_id(jit_fn)
        stream_h = _current_raw_stream_handle()
        has_jit_cache = bool(getattr(jit_fn, "device_caches", None) or getattr(jit_fn, "cache", None))

        # Unified C++ Naked Launcher (`bypass_rewrite=True`)
        if self.bypass_rewrite:
            if ce_mask >= 0 and has_jit_cache:
                cached_h = self._cpp_rt.lookup_handle(fn_key_id, args, kwargs, ce_mask)
                if cached_h is not None and cached_h.fast_fn != 0:
                    g_fast = _resolve_grid_for_cached_handle(grid, self._meta_by_handle.get(id(cached_h)), kwargs)
                    if g_fast is not None:
                        kernel_ms, ok = self._cpp_rt.launch_naked_direct(
                            cached_h, g_fast[0], g_fast[1], g_fast[2], args, True, True, stream_h
                        )
                        if ok:
                            return FaultReport.clean(context_alive=(kernel_ms >= 0.0)), float(kernel_ms), {}

            call_args = [a.tensor if (hasattr(a, "tensor") and hasattr(a, "alloc")) else a for a in args]
            g_tuple = _resolve_grid_tuple(grid, dict(kwargs)) or (1, 1, 1)
            disable_triton_guard()
            compiled = jit_fn.warmup(*call_args, grid=g_tuple, **kwargs)
            compiled_list = list(compiled) if isinstance(compiled, (list, tuple)) else [compiled]
            if not compiled_list:
                raise RuntimeError("Triton warmup returned no CompiledKernel")
            compiled = compiled_list[0]
            for ck_item in compiled_list:
                if hasattr(ck_item, "_init_handles"):
                    ck_item._init_handles()
            if ce_mask >= 0:
                cpp_handle = _build_cpp_triton_handle(
                    compiled, getattr(compiled, "name", "") or "", None, b"", False, allow_direct_launch=True
                )
                if cpp_handle is not None and cpp_handle.fast_fn != 0:
                    meta_defaults = _extract_meta_defaults(compiled, kwargs)
                    self._cpp_rt.put_handle(fn_key_id, args, kwargs, cpp_handle, ce_mask)
                    self._put_handle_meta(id(cpp_handle), {}, meta_defaults)
                    g_direct = _resolve_grid_tuple(grid, meta_defaults) or g_tuple
                    kernel_ms, ok = self._cpp_rt.launch_naked_direct(
                        cpp_handle, g_direct[0], g_direct[1], g_direct[2], args, True, True, stream_h
                    )
                    if ok:
                        return FaultReport(context_alive=(kernel_ms >= 0.0)), float(kernel_ms), {}
            ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            ev0.record()
            jit_fn[grid](*call_args, **kwargs)
            ev1.record()
            torch.cuda.synchronize()
            return FaultReport(context_alive=True), float(ev0.elapsed_time(ev1)), {}

        # Deep C++ hot path: zero warmup(), zero hashlib, zero Python param parsing, single-roundtrip audit
        if ce_mask >= 0 and has_jit_cache:
            cached_h = self._cpp_rt.lookup_handle(fn_key_id, args, kwargs, ce_mask)
            if cached_h is not None and cached_h.can_direct_cu_launch:
                st_meta = self._meta_by_handle.get(id(cached_h))
                g_fast = _resolve_grid_for_cached_handle(grid, st_meta, kwargs)
                if g_fast is not None:
                    cpp_rep, kernel_ms, ok = self._cpp_rt.launch_and_audit(
                        cached_h,
                        self.arena.cpp_arena,
                        g_fast[0],
                        g_fast[1],
                        g_fast[2],
                        args,
                        budget,
                        bool(lock_ref),
                        True,
                        stream_h,
                    )
                    if ok:
                        st_out = st_meta[0] if st_meta is not None else self.last_rewrite_stats
                        return FaultReport.from_cpp(cpp_rep), float(kernel_ms), (st_out.copy() if st_out else {})

        call_args: List[Any] = []
        param_ptrs: List[int] = []
        for a in args:
            if hasattr(a, "tensor") and hasattr(a, "alloc"):
                call_args.append(a.tensor)
                param_ptrs.append(int(a.data_ptr))
            elif isinstance(a, torch.Tensor) and a.is_cuda:
                call_args.append(a)
                param_ptrs.append(int(a.data_ptr()))
            else:
                call_args.append(a)
                param_ptrs.append(0)

        g_tuple = _resolve_grid_tuple(grid, dict(kwargs)) or (1, 1, 1)

        try:
            enable_triton_guard(self)
            compiled = jit_fn.warmup(*call_args, grid=g_tuple, **kwargs)
            compiled_list = list(compiled) if isinstance(compiled, (list, tuple)) else [compiled]
            if not compiled_list:
                raise RuntimeError("Triton warmup returned no CompiledKernel")
            compiled = compiled_list[0]
            for ck_item in compiled_list:
                if hasattr(ck_item, "_init_handles"):
                    ck_item._init_handles()

            md = getattr(compiled, "metadata", None)
            actual_smem = int(getattr(md, "shared", 0) or 0) if md is not None else int(smem_limit)
            actual_block_x = int(getattr(md, "num_warps", 4) or 4) * 32 if md is not None else 128

            cubin_b = _extract_cubin_bytes(compiled)
            active_plan = None
            active_entry_name = getattr(compiled, "name", "") or self.last_entry_name
            is_verified = False
            req_guard_mode = _mode_from_rewrite_opts(self.options)
            cubin_sha = hashlib.sha256(cubin_b).hexdigest() if cubin_b is not None else ""
            if cubin_sha:
                cached_p = _get_plan_lru(cubin_sha, req_guard_mode)
                if cached_p is not None:
                    active_entry_name, active_plan = cached_p
                is_verified = _is_verified_cubin_for_mode(cubin_sha, req_guard_mode)
            if not is_verified:
                raise RuntimeError(
                    f"KernelGuard fail-closed: Triton kernel '{active_entry_name}' CUBIN is not verified "
                    f"in-process for active mode {req_guard_mode}"
                )
            if active_plan is None and self.last_entry_plan is not None and (
                not active_entry_name or active_entry_name == self.last_entry_name
            ):
                active_plan = self.last_entry_plan

            if ce_mask >= 0 and active_plan is not None:
                cpp_handle = _build_cpp_triton_handle(
                    compiled,
                    active_entry_name,
                    active_plan,
                    cubin_b,
                    is_verified,
                    allow_direct_launch=True,
                    compiled_write_only=bool(self.options.write_only_sfi),
                    compiled_sace=bool(self.options.enable_sace),
                    required_mode=req_guard_mode,
                )
                if cpp_handle is not None and cpp_handle.can_direct_cu_launch:
                    meta_defaults = _extract_meta_defaults(compiled, kwargs)
                    self._cpp_rt.put_handle(fn_key_id, args, kwargs, cpp_handle, ce_mask)
                    self._put_handle_meta(id(cpp_handle), self.last_rewrite_stats, meta_defaults)
                    g_direct = _resolve_grid_tuple(grid, meta_defaults) or g_tuple
                    disable_triton_guard()
                    cpp_rep, kernel_ms, ok = self._cpp_rt.launch_and_audit(
                        cpp_handle,
                        self.arena.cpp_arena,
                        g_direct[0],
                        g_direct[1],
                        g_direct[2],
                        args,
                        budget,
                        bool(lock_ref),
                        True,
                        stream_h,
                    )
                    if ok:
                        return FaultReport.from_cpp(cpp_rep), float(kernel_ms), dict(self.last_rewrite_stats)
                    enable_triton_guard(self)

            report, kernel_ms = self._run_triton_slow_fallback(
                jit_fn,
                grid,
                call_args,
                param_ptrs,
                kwargs,
                compiled_list,
                active_plan,
                active_entry_name,
                cubin_sha,
                req_guard_mode,
                g_tuple,
                actual_block_x,
                actual_smem,
                budget,
                lock_ref,
            )
        finally:
            disable_triton_guard()

        return report, kernel_ms, dict(self.last_rewrite_stats)

    def launch_triton_async_guarded(
        self,
        jit_fn: Any,
        grid: Any,
        *args: Any,
        cycle_budget: Optional[int] = None,
        stream_handle: Optional[int] = None,
        **kwargs: Any,
    ) -> int:
        """Enqueue a guarded Triton kernel asynchronously returning its dctx slot for batch audit."""
        budget = self.cycle_budget if cycle_budget is None else int(cycle_budget)
        ce_mask = _jit_fn_constexpr_mask(jit_fn)
        fn_key_id = self._fn_key_id(jit_fn)
        stream_h = _current_raw_stream_handle() if stream_handle is None else int(stream_handle)

        cached_h = self._cpp_rt.lookup_handle(fn_key_id, args, kwargs, ce_mask) if ce_mask >= 0 else None
        if cached_h is None or not cached_h.can_direct_cu_launch:
            rep, _, _ = self.run_triton_kernel(jit_fn, grid, *args, cycle_budget=budget, lock_ref=False, **kwargs)
            if not rep.is_clean:
                raise RuntimeError(f"Warmup fault in launch_triton_async_guarded: {rep}")
            return 0
        g_fast = _resolve_grid_for_cached_handle(grid, self._meta_by_handle.get(id(cached_h)), kwargs) or (1, 1, 1)
        dctx, ok = self._cpp_rt.launch_async_guarded(
            cached_h, self.arena.cpp_arena, g_fast[0], g_fast[1], g_fast[2], args, budget, stream_h
        )
        if not ok:
            raise RuntimeError("launch_async_guarded failed on cached handle")
        return int(dctx)

    def audit_epoch_batch(
        self,
        dctx_slots: Sequence[int],
        stream_handle: Optional[int] = None,
    ) -> FaultReport:
        """Synchronize once and batch-audit all 64B fault headers enqueued in an async epoch."""
        stream_h = _current_raw_stream_handle() if stream_handle is None else int(stream_handle)
        cpp_rep = self._cpp_rt.audit_epoch_batch(self.arena.cpp_arena, [int(x) for x in dctx_slots if x], stream_h)
        return FaultReport.from_cpp(cpp_rep)

    def benchmark_two_stage(
        self,
        jit_fn: Any,
        grid: Any,
        *args: Any,
        warmup: int = 10,
        iters: int = 50,
        cycle_budget: Optional[int] = None,
        lock_ref: bool = True,
        **kwargs: Any,
    ) -> Tuple[FaultReport, float, Dict[str, float]]:
        """Two-Stage Offline RL Contract: Stage 1 verifies under KG-Full; Stage 2 times uninstrumented."""
        report, _, stats = self.run_triton_kernel(
            jit_fn, grid, *args, cycle_budget=cycle_budget, lock_ref=lock_ref, **kwargs
        )
        if not report.is_clean:
            return report, -1.0, stats

        call_args = [a.tensor if (hasattr(a, "tensor") and hasattr(a, "alloc")) else a for a in args]
        old_cache = os.environ.get("TRITON_CACHE_DIR")
        prev_sess = _SESSION_STATE.enabled
        _SESSION_STATE.enabled = False
        disable_triton_guard()
        try:
            with tempfile.TemporaryDirectory(prefix="kg_t2_raw_") as td:
                os.environ["TRITON_CACHE_DIR"] = td
                try:
                    import triton
                    if hasattr(triton, "knobs") and hasattr(triton.knobs, "cache"):
                        triton.knobs.cache.dir = td
                    if hasattr(jit_fn, "cache"):
                        jit_fn.cache.clear()
                    if hasattr(jit_fn, "device_caches"):
                        jit_fn.device_caches.clear()
                except Exception:
                    pass
                for _ in range(max(1, int(warmup))):
                    jit_fn[grid](*call_args, **kwargs)
                torch.cuda.synchronize()
                times: List[float] = []
                for _ in range(max(1, int(iters))):
                    e0 = torch.cuda.Event(enable_timing=True)
                    e1 = torch.cuda.Event(enable_timing=True)
                    e0.record()
                    jit_fn[grid](*call_args, **kwargs)
                    e1.record()
                    torch.cuda.synchronize()
                    times.append(float(e0.elapsed_time(e1)))
                times.sort()
                median_ms = times[len(times) // 2]
        finally:
            _SESSION_STATE.enabled = prev_sess
            if old_cache is not None:
                os.environ["TRITON_CACHE_DIR"] = old_cache
        return report, median_ms, stats

    def dispatch_stats(self) -> Dict[str, int]:
        """Return dynamic Fast/Watchdog/Checked dispatch counters & lazy fallback compile counts."""
        base = dict(self._cpp_rt.dispatch_stats())
        base["lazy_fast_compiles"] = int(_SESSION_STATE.lazy_fast_compiles)
        base["lazy_wd_compiles"] = int(_SESSION_STATE.lazy_wd_compiles)
        base["lazy_checked_compiles"] = int(_SESSION_STATE.lazy_checked_compiles)
        base["lazy_fallback_compile_count"] = int(_SESSION_STATE.lazy_wd_compiles + _SESSION_STATE.lazy_checked_compiles)
        return base

    def reset_dispatch_stats(self) -> None:
        self._cpp_rt.reset_dispatch_stats()
        _SESSION_STATE.lazy_fast_compiles = 0
        _SESSION_STATE.lazy_wd_compiles = 0
        _SESSION_STATE.lazy_checked_compiles = 0


def enable_triton_guard(guard: TritonKernelGuard) -> None:
    """Activate explicit `TritonKernelGuard` on the unified idempotent Triton interceptor."""
    global _ACTIVE_GUARD
    install_triton_interceptor()
    _ACTIVE_GUARD = guard
    sync_triton_jit_caches_for_mode(_mode_from_rewrite_opts(guard.options))
    _cpp.set_triton_guard_active(True)


def disable_triton_guard() -> None:
    global _ACTIVE_GUARD
    _ACTIVE_GUARD = None
    _cpp.set_triton_guard_active(False)
