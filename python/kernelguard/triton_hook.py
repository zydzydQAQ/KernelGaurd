"""Unified Idempotent Triton Backend PTX->CUBIN & Launch Interceptor."""

from collections import OrderedDict
import ctypes
import hashlib
import os
import secrets
import struct
import threading
import time
import weakref
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple
import torch

from kernelguard import _kernelguard_cpp as _cpp
from kernelguard.ptx_engine import PtxRewriteOptions, PtxRewriterEngine
from kernelguard.telemetry import FaultReport
from kernelguard.vmm_runtime import VmmSandboxArena

_TRITON_INTERCEPTOR_INSTALLED = False
_ORIG_MAKE_CUBIN = None
_ORIG_INIT_HANDLES = None
_ORIG_BACKEND_HASH = None
_ACTIVE_GUARD: Optional["TritonKernelGuard"] = None
# Bounded LRU maps (no unbounded growth, no 512 hard cap!)
_PLANS_LRU_MAX = 4096
_VERIFIED_CUBINS_LRU_MAX = 8192
_LAZY_SRC_CACHE: "OrderedDict[Tuple[str, Tuple[str, bool]], Tuple[str, Any, Any, Any, Any, Any, PtxRewriteOptions]]" = OrderedDict()
_PLANS_BY_CUBIN_HASH: "OrderedDict[Tuple[str, Tuple[str, bool]], Tuple[str, Any]]" = OrderedDict()
# Cryptographic allowlist of CUBINs assembled in-process from KernelGuard-rewritten Triton PTX,
# bound to the set of verified (security_level, enable_sace) modes so a "write_only" CUBIN can
# NEVER be admitted into a "full" (write_only=False) session!
_VERIFIED_TRITON_CUBINS: "OrderedDict[str, Set[Tuple[str, bool]]]" = OrderedDict()
# Per-process nonce folded into Triton's CUDABackend.hash() whenever KernelGuard rewriting is active
# so a fresh process (or os.fork() child) sharing TRITON_CACHE_DIR NEVER silently loads an unverified
# disk-cached CUBIN (such as a `fast_only` CUBIN missing its in-memory RewrittenEntryPlan & _LAZY_SRC_CACHE)!
_PROCESS_CACHE_INIT_PID: int = os.getpid()
_PROCESS_CACHE_NONCE: str = f"{_PROCESS_CACHE_INIT_PID}_{secrets.token_hex(6)}"
# Weak references to JITFunctions that have had KernelGuard-compiled kernels cached in-memory,
# used to cleanly isolate/swap KG-WO vs KG-Full in-memory caches without touching raw pre-session entries.
_KG_TRACKED_JIT_FNS: "weakref.WeakSet[Any]" = weakref.WeakSet()

_MODE_STRENGTH_ORDER: Tuple[Tuple[str, bool], ...] = (
    ("full", False),
    ("full", True),
    ("write_only", False),
    ("write_only", True),
    ("clamping", False),
    ("clamping", True),
)


def _effective_process_cache_nonce() -> str:
    cur_pid = os.getpid()
    if cur_pid != _PROCESS_CACHE_INIT_PID:
        return f"{cur_pid}_{_PROCESS_CACHE_NONCE}"
    return _PROCESS_CACHE_NONCE


def _put_plan_lru(
    cubin_sha256: str,
    mode: Tuple[str, bool],
    entry_name: str,
    plan: Any,
) -> None:
    key = (cubin_sha256, mode)
    if key in _PLANS_BY_CUBIN_HASH:
        _PLANS_BY_CUBIN_HASH.move_to_end(key)
    _PLANS_BY_CUBIN_HASH[key] = (entry_name, plan)
    while len(_PLANS_BY_CUBIN_HASH) > _PLANS_LRU_MAX:
        _PLANS_BY_CUBIN_HASH.popitem(last=False)


def _get_plan_lru(
    cubin_sha256: str,
    required_mode: Optional[Tuple[str, bool]] = None,
) -> Optional[Tuple[str, Any]]:
    req = required_mode if required_mode is not None else _current_required_cubin_mode()
    if req is not None:
        exact_key = (cubin_sha256, req)
        item = _PLANS_BY_CUBIN_HASH.get(exact_key)
        if item is not None:
            _PLANS_BY_CUBIN_HASH.move_to_end(exact_key)
            return item
    for cand_mode in _MODE_STRENGTH_ORDER:
        if req is not None and not _cubin_mode_satisfies(cand_mode, req):
            continue
        key = (cubin_sha256, cand_mode)
        item = _PLANS_BY_CUBIN_HASH.get(key)
        if item is not None:
            _PLANS_BY_CUBIN_HASH.move_to_end(key)
            return item
    return None


def _put_lazy_src(
    cubin_sha256: str,
    mode: Tuple[str, bool],
    lazy_meta: Tuple[str, Any, Any, Any, Any, Any, PtxRewriteOptions],
) -> None:
    key = (cubin_sha256, mode)
    if key in _LAZY_SRC_CACHE:
        _LAZY_SRC_CACHE.move_to_end(key)
    _LAZY_SRC_CACHE[key] = lazy_meta
    while len(_LAZY_SRC_CACHE) > _PLANS_LRU_MAX:
        _LAZY_SRC_CACHE.popitem(last=False)


def _get_lazy_src(
    cubin_sha256: str,
    required_mode: Optional[Tuple[str, bool]] = None,
) -> Optional[Tuple[str, Any, Any, Any, Any, Any, PtxRewriteOptions]]:
    req = required_mode if required_mode is not None else _current_required_cubin_mode()
    if req is not None:
        exact_key = (cubin_sha256, req)
        item = _LAZY_SRC_CACHE.get(exact_key)
        if item is not None:
            _LAZY_SRC_CACHE.move_to_end(exact_key)
            return item
    for cand_mode in _MODE_STRENGTH_ORDER:
        if req is not None and not _cubin_mode_satisfies(cand_mode, req):
            continue
        key = (cubin_sha256, cand_mode)
        item = _LAZY_SRC_CACHE.get(key)
        if item is not None:
            _LAZY_SRC_CACHE.move_to_end(key)
            return item
    return None


def _resolve_allow_verified_cubin_fn() -> Optional[Callable[[bool], None]]:
    fn = _SESSION_STATE.set_allow_verified_cubin_fn
    if fn is not None:
        return fn
    try:
        proc = ctypes.CDLL(None)
        c_tok_fn = getattr(proc, "kg_hook_set_allow_verified_cubin_token", None)
        if c_tok_fn is not None:
            c_tok_fn.argtypes = [ctypes.c_int, ctypes.c_uint64]
            c_tok_fn.restype = None
            return lambda allow: c_tok_fn(1 if allow else 0, int(_SESSION_STATE._session_token))
        c_fn = getattr(proc, "kg_hook_set_allow_verified_cubin", None)
        if c_fn is not None:
            c_fn.argtypes = [ctypes.c_int]
            c_fn.restype = None
            return lambda allow: c_fn(1 if allow else 0)
    except Exception:
        pass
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
    # A write_only cubin MUST NEVER be admitted into a full (write_only=False) session!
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
    # If SACE is explicitly disabled (full dynamic SFI required), reject SACE-eliminated cubins.
    if not r_sace and v_sace:
        return False
    return True


def _mark_verified_cubin(
    cubin_sha256: str,
    mode: Optional[Tuple[str, bool]] = None,
) -> None:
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
    # Prefer strongest satisfying mode ("full" with sace=False > "full" with sace=True > "write_only" > "clamping")
    rank = {("full", False): 0, ("full", True): 1, ("write_only", False): 2, ("write_only", True): 3, ("clamping", False): 4, ("clamping", True): 5}
    sat = [m for m in modes if _cubin_mode_satisfies(m, req)]
    if not sat:
        return None
    sat.sort(key=lambda m: rank.get(m, 99))
    return sat[0]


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
                if not (isinstance(entry, (tuple, list)) and len(entry) >= 1 and isinstance(entry[0], dict)):
                    continue
                kcache = entry[0]
                for k, ck in list(kcache.items()):
                    ck_mode = getattr(ck, "_kg_compiled_mode", None)
                    if ck_mode is None:
                        continue  # Raw pre-session entry: never touch (fail-closed!)
                    if ck_mode != required_mode:
                        stash.setdefault(ck_mode, {}).setdefault(dev, {})[k] = ck
                        del kcache[k]
                restore_dev = stash.get(required_mode, {}).get(dev)
                if restore_dev:
                    for k, ck in list(restore_dev.items()):
                        if k not in kcache:
                            kcache[k] = ck
                    restore_dev.clear()

        # Also handle legacy Triton `jit_fn.cache` dict if present
        legacy_cache = getattr(jit_fn, "cache", None)
        if isinstance(legacy_cache, dict):
            for dev, kcache in list(legacy_cache.items()):
                if not isinstance(kcache, dict):
                    continue
                for k, ck in list(kcache.items()):
                    ck_mode = getattr(ck, "_kg_compiled_mode", None)
                    if ck_mode is None:
                        continue
                    if ck_mode != required_mode:
                        stash.setdefault(ck_mode, {}).setdefault(("legacy", dev), {})[k] = ck
                        del kcache[k]
                restore_dev = stash.get(required_mode, {}).get(("legacy", dev))
                if restore_dev:
                    for k, ck in list(restore_dev.items()):
                        if k not in kcache:
                            kcache[k] = ck
                    restore_dev.clear()


def _build_cpp_triton_handle(
    compiled: Any,
    entry_name: str,
    entry_plan: Any,
    cubin_bytes: Any,
    is_verified_cubin: bool,
    allow_direct_launch: bool,
    compiled_write_only: bool = False,
    compiled_sace: bool = True,
    required_mode: Optional[Tuple[str, bool]] = None,
) -> Optional[Any]:
    """Pre-compile Triton argument extraction & CUfunction metadata into a C++ CompiledTritonHandle ONCE."""
    if not hasattr(_cpp, "build_compiled_triton_handle"):
        return None
    mod_h = getattr(compiled, "module", None)
    if mod_h is None:
        return None
    mod_int = int(mod_h)
    fn_h = int(getattr(compiled, "function", 0) or 0)
    md = getattr(compiled, "metadata", None)
    smem = int(getattr(md, "shared", 0) or 0) if md is not None else 0
    block_x = int(getattr(md, "num_warps", 4) or 4) * 32 if md is not None else 128

    src = getattr(compiled, "src", None)
    sig = getattr(src, "signature", None) if src is not None else None
    raw_constants = getattr(src, "constants", None) if src is not None else None
    fn_obj = getattr(src, "fn", None) if src is not None else None
    arg_names = list(getattr(fn_obj, "arg_names", ())) if fn_obj is not None else []

    sig_len = len(sig) if isinstance(sig, dict) else 0
    naked_mode = entry_plan is None
    extractable = isinstance(sig, dict) and (entry_plan is not None or bool(allow_direct_launch))
    slots: List[Tuple[int, bool, int, bool]] = []
    trailing_zero_pads = 0

    if extractable:
        const_indices = set()
        const_names = set()
        if isinstance(raw_constants, dict):
            for k in raw_constants.keys():
                if isinstance(k, int):
                    const_indices.add(k)
                elif isinstance(k, str):
                    const_names.add(k)
                    if k in arg_names:
                        const_indices.add(arg_names.index(k))
                elif isinstance(k, tuple) and len(k) == 1:
                    if isinstance(k[0], int):
                        const_indices.add(k[0])
                    elif isinstance(k[0], str):
                        const_names.add(k[0])
                        if k[0] in arg_names:
                            const_indices.add(arg_names.index(k[0]))

        plan_params = list(getattr(entry_plan, "params", ())) if entry_plan is not None else []
        for pos, (sig_key, sig_ty) in enumerate(sig.items()):
            if (isinstance(sig_ty, str) and sig_ty.startswith("tensordesc")) or isinstance(sig_ty, tuple):
                extractable = False
                break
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
            is_flt = isinstance(sig_ty, str) and (
                "fp" in sig_ty or "bf" in sig_ty or "f16" in sig_ty or "f32" in sig_ty or "f64" in sig_ty
            )
            slots.append((pos, is_ptr, bsize, is_flt))

        if extractable:
            if entry_plan is not None:
                orig_cnt = int(entry_plan.orig_param_count)
            else:
                # Infer exact PTX .param count for naked C++ direct launch (handles Triton 3.4 scratch pads)
                orig_cnt = len(slots)
                asm_m = getattr(compiled, "asm", None)
                ptx_s = asm_m.get("ptx") if isinstance(asm_m, dict) else None
                if isinstance(ptx_s, str):
                    import re as _re
                    m_ent = _re.search(r"\.entry\s+\S+\s*\((.*?)\)", ptx_s, _re.DOTALL)
                    if m_ent:
                        orig_cnt = len(_re.findall(r"\.param\b", m_ent.group(1)))
            if len(slots) > orig_cnt or (orig_cnt - len(slots)) > 2:
                extractable = False
            else:
                trailing_zero_pads = orig_cnt - len(slots)

    can_direct = (
        bool(allow_direct_launch)
        and extractable
        and mod_int != 0
        and fn_h != 0
        and (not naked_mode or True)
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
    if cpp_handle is not None and cubin_b and hasattr(cpp_handle, "set_lazy_compile_cb"):
        req_mode: Optional[Tuple[str, bool]] = required_mode
        if req_mode is None and is_verified_cubin:
            req_mode = ("write_only" if compiled_write_only else "full", bool(compiled_sace))
        cubin_sha = hashlib.sha256(cubin_b).hexdigest()
        lrec = _get_lazy_src(cubin_sha, req_mode)
        if lrec is not None:
            l_raw_src, l_backend, l_meta, l_opts, l_args, l_kwargs, l_rw_opts = lrec
            l_mode = _mode_from_rewrite_opts(l_rw_opts)
            l_wo = bool(getattr(l_rw_opts, "write_only_sfi", False))
            if (
                (req_mode is not None and not _cubin_mode_satisfies(l_mode, req_mode))
                or (req_mode is not None and req_mode[0] == "full" and l_wo)
                or (not bool(compiled_write_only) and l_wo)
            ):
                raise RuntimeError(
                    f"KernelGuard fail-closed: lazy fallback source options mode={l_mode} "
                    f"(write_only_sfi={l_wo}) cannot be bound to handle requiring {req_mode}"
                )

            def _lazy_cb(variant: str) -> bytes:
                live_req = _current_required_cubin_mode()
                if (
                    (req_mode is not None and not _cubin_mode_satisfies(l_mode, req_mode))
                    or (live_req is not None and not _cubin_mode_satisfies(l_mode, live_req))
                    or (req_mode is not None and req_mode[0] == "full" and l_wo)
                    or (live_req is not None and live_req[0] == "full" and l_wo)
                    or (not bool(compiled_write_only) and l_wo)
                ):
                    raise RuntimeError(
                        f"KernelGuard fail-closed: lazy {variant} source options mode={l_mode} "
                        f"(write_only_sfi={l_wo}) mismatches required mode {live_req or req_mode}"
                    )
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
                if isinstance(vcubin, (bytes, bytearray)):
                    _mark_verified_cubin(hashlib.sha256(vcubin).hexdigest(), _mode_from_rewrite_opts(vopts))
                return bytes(vcubin)

            cpp_handle.set_lazy_compile_cb(_lazy_cb)
    return cpp_handle


def _extract_triton_ptx_param_bits(
    compiled_kernel: Any,
    user_args: Sequence[Any],
    plan: Any,
) -> Optional[Tuple[List[int], List[int]]]:
    """Map Triton runtime user_args to PTX .param raw 64-bit values, dropping constexpr & equal_to_1 constants.

    Returns (raw_param_bits, param_ptrs) aligned 1:1 with `plan.params`, or None on mismatch (Fail-Closed).
    """
    src = getattr(compiled_kernel, "src", None)
    sig = getattr(src, "signature", None) if src is not None else None
    raw_constants = getattr(src, "constants", None) if src is not None else None
    fn_obj = getattr(src, "fn", None) if src is not None else None
    arg_names = list(getattr(fn_obj, "arg_names", ())) if fn_obj is not None else []

    if not isinstance(sig, dict):
        return None

    # Normalize constant indices (handles both int, str name, and (idx,) tuple keys across Triton versions)
    const_indices = set()
    const_names = set()
    if isinstance(raw_constants, dict):
        for k in raw_constants.keys():
            if isinstance(k, int):
                const_indices.add(k)
            elif isinstance(k, str):
                const_names.add(k)
                if k in arg_names:
                    const_indices.add(arg_names.index(k))
            elif isinstance(k, tuple) and len(k) == 1:
                if isinstance(k[0], int):
                    const_indices.add(k[0])
                elif isinstance(k[0], str):
                    const_names.add(k[0])
                    if k[0] in arg_names:
                        const_indices.add(arg_names.index(k[0]))

    sig_items = list(sig.items())
    if len(user_args) < len(sig_items):
        return None

    raw_vals: List[int] = []
    ptr_vals: List[int] = []
    plan_params = list(getattr(plan, "params", ())) if plan is not None else []

    for pos, (sig_key, sig_ty) in enumerate(sig_items):
        if isinstance(sig_ty, str) and sig_ty.startswith("tensordesc"):
            # Tensor descriptor arguments expand into multiple hidden PTX params -> Fail-Closed
            return None
        if isinstance(sig_ty, tuple):
            return None
        if sig_ty == "constexpr" or sig_ty is None:
            continue
        k_name = sig_key if isinstance(sig_key, str) else (arg_names[pos] if pos < len(arg_names) else "")
        if pos in const_indices or k_name in const_names:
            continue

        val = user_args[pos]
        if val is None:
            continue

        p_idx = len(raw_vals)
        is_ptr_sig = isinstance(sig_ty, str) and sig_ty.startswith("*")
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
            bsize = plan_params[p_idx].byte_size if p_idx < len(plan_params) else 4
            if bsize == 4:
                raw_vals.append(struct.unpack("<I", struct.pack("<f", val))[0])
            else:
                raw_vals.append(struct.unpack("<Q", struct.pack("<d", val))[0])
            ptr_vals.append(0)
        else:
            return None

    if plan is not None:
        orig_cnt = int(plan.orig_param_count)
        # Triton 3.4+ appends up to 2 trailing hidden scratch pointers (global_scratch, profile_scratch)
        if len(raw_vals) > orig_cnt or (orig_cnt - len(raw_vals)) > 2:
            return None
        while len(raw_vals) < orig_cnt:
            raw_vals.append(0)
            ptr_vals.append(0)

    return raw_vals, ptr_vals


@dataclass
class _SessionTritonState:
    enabled: bool = False
    write_only: bool = False
    enable_sace: bool = True
    custom_timing: bool = False
    cycle_budget: int = 20_000_000
    _py_launch_count: int = 0
    is_hook_enabled_fn: Optional[Callable[[], bool]] = None
    prepare_ctx_fn: Optional[Callable[[int, int], int]] = None
    upload_ctx_fn: Optional[Callable[[bytes, int], int]] = None
    get_regions_epoch_fn: Optional[Callable[[], int]] = None
    get_session_regions_fn: Optional[Callable[[], Any]] = None
    set_allow_verified_cubin_fn: Optional[Callable[[bool], None]] = None
    audit_ctx_fn: Optional[Callable[[int], None]] = None
    cached_regions_epoch: int = -1
    cached_regions_snapshot: Optional[Any] = None
    stats_log: List[Dict[str, float]] = field(default_factory=list)
    timing_events: List[Tuple[Any, Any]] = field(default_factory=list)
    lazy_single_entry: bool = False
    lazy_fast_compiles: int = 0
    lazy_wd_compiles: int = 0
    lazy_checked_compiles: int = 0
    _session_token: int = 0

    @property
    def launch_count(self) -> int:
        cpp_cnt = int(_cpp.get_triton_session_launch_count()) if hasattr(_cpp, "get_triton_session_launch_count") else 0
        return int(self._py_launch_count) + cpp_cnt

    @launch_count.setter
    def launch_count(self, value: int) -> None:
        self._py_launch_count = int(value)
        if int(value) == 0 and hasattr(_cpp, "set_triton_session_config"):
            _cpp.set_triton_session_config(
                bool(self.enabled), bool(self.custom_timing), int(self.cycle_budget), True,
                bool(self.write_only), bool(self.enable_sace),
            )


_SESSION_STATE = _SessionTritonState()


def get_session_triton_state() -> _SessionTritonState:
    return _SESSION_STATE


def install_triton_interceptor() -> None:
    """Idempotently wrap Triton's CUDABackend.make_cubin, CUDABackend.hash & CompiledKernel._init_handles ONCE per process."""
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

    def _unified_backend_hash(self):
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

    def _unified_make_cubin(self, src, metadata, options, *args, **kwargs):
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
                    max_source_bytes=1_500_000,
                    max_virtual_regs=16_384,
                    max_rewritten_bytes=8_000_000,
                )
                rr = _cpp.rewrite_ptx(raw_src, opts.to_cpp())
                if not rr.success:
                    # Fail-Closed: never silently assemble uninstrumented Triton PTX during active sandbox!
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
        if rewritten_plan is not None and isinstance(cubin, (bytes, bytearray)):
            cubin_sha = hashlib.sha256(cubin).hexdigest()
            eff_mode = rewritten_mode if rewritten_mode is not None else (_current_required_cubin_mode() or ("full", True))
            _put_plan_lru(cubin_sha, eff_mode, rewritten_entry_name, rewritten_plan)
            if lazy_meta is not None:
                _put_lazy_src(cubin_sha, eff_mode, lazy_meta)
            _mark_verified_cubin(cubin_sha, eff_mode)
        elif rewritten_entry_name and isinstance(cubin, (bytes, bytearray)):
            cubin_sha = hashlib.sha256(cubin).hexdigest()
            eff_mode = rewritten_mode if rewritten_mode is not None else (_current_required_cubin_mode() or ("full", True))
            _mark_verified_cubin(cubin_sha, eff_mode)
        return cubin

    def _unified_init_handles(self):
        asm_map_pre = getattr(self, "asm", None)
        cubin_pre = getattr(self, "kernel", None)
        if not isinstance(cubin_pre, (bytes, bytearray)) and isinstance(asm_map_pre, dict):
            cubin_pre = asm_map_pre.get("cubin")
        req_mode = _current_required_cubin_mode()
        cubin_sha = hashlib.sha256(cubin_pre).hexdigest() if isinstance(cubin_pre, (bytes, bytearray)) else ""
        is_verified_kg_cubin = bool(cubin_sha) and _is_verified_cubin_for_mode(cubin_sha, req_mode)
        if req_mode is not None and not is_verified_kg_cubin:
            # Fail-Closed admission guard: inside ANY active KernelGuard guard/session, NEVER load
            # an unverified disk-cached CUBIN or a lower-privilege (e.g. write_only -> full) CUBIN!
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
        # Only wrap `self.run` when ModelNewSandboxSession or custom timing is installed;
        # standalone TritonKernelGuard uses its direct C++ TritonGuardRuntime hot path!
        if not _SESSION_STATE.enabled and not _SESSION_STATE.custom_timing and _SESSION_STATE.prepare_ctx_fn is None:
            return
        self._kg_wrapped = True
        mod_h = getattr(self, "module", None)
        if mod_h is None:
            return
        kname = getattr(self, "name", "") or getattr(getattr(self, "metadata", None), "name", "")
        asm_map = getattr(self, "asm", None)
        cubin_bytes = getattr(self, "kernel", None)
        if not isinstance(cubin_bytes, (bytes, bytearray)) and isinstance(asm_map, dict):
            cubin_bytes = asm_map.get("cubin")
        entry_plan = None
        lookup_mode = eff_mode if eff_mode is not None else req_mode
        if isinstance(cubin_bytes, (bytes, bytearray)):
            cb_sha = cubin_sha if (cubin_bytes is cubin_pre and cubin_sha) else hashlib.sha256(cubin_bytes).hexdigest()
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
            has_chk = (cpp_handle is not None and int(cpp_handle.checked_fn) != 0)
            if not has_chk:
                self._kg_wrapped = False
                raise RuntimeError(
                    f"KernelGuard fail-closed: Triton kernel '{kname}' missing RewrittenEntryPlan and "
                    f"__kg_checked fallback during active sandbox session"
                )
        if cpp_handle is not None and hasattr(_cpp, "TritonSessionProxy"):
            self._kg_checked_fn = int(cpp_handle.checked_fn)
            self._kg_cpp_handle = cpp_handle
            self.run = _cpp.TritonSessionProxy(cpp_handle, orig_run)
            return
        # Fallback if C++ TritonSessionProxy is unavailable
        self._kg_checked_fn = (
            int(_cpp.get_module_function(int(mod_h), f"{kname}__kg_checked")) if kname else 0
        )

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


def _extract_meta_defaults(compiled: Any, kwargs: Dict[str, Any]) -> Dict[str, Any]:
    meta: Dict[str, Any] = {}
    src = getattr(compiled, "src", None)
    fn_obj = getattr(src, "fn", None) if src is not None else None
    arg_names = list(getattr(fn_obj, "arg_names", ())) if fn_obj is not None else []
    raw_constants = getattr(src, "constants", None) if src is not None else None
    if isinstance(raw_constants, dict):
        for k, v in raw_constants.items():
            if isinstance(k, str):
                meta[k] = v
            elif isinstance(k, int) and 0 <= k < len(arg_names):
                meta[arg_names[k]] = v
            elif isinstance(k, tuple) and len(k) == 1:
                if isinstance(k[0], str):
                    meta[k[0]] = v
                elif isinstance(k[0], int) and 0 <= k[0] < len(arg_names):
                    meta[arg_names[k[0]]] = v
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
        # Match Triton's exact global-invalidation check: (name, id(globals)) -> (cached_val, globals_dict).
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


def _get_jit_fn_uid(jit_fn) -> int:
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
        cycle_budget: int = 200_000_000,
        bypass_rewrite: bool = False,
        lazy_single_entry: bool = False,
    ):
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
        self._cpp_rt = _cpp.TritonGuardRuntime(2048) if hasattr(_cpp, "TritonGuardRuntime") else None
        self._meta_by_handle: "OrderedDict[int, Tuple[Dict[str, float], Dict[str, Any]]]" = OrderedDict()

    def _opts_tag(self) -> int:
        emit_mode = str(getattr(self.options, "entry_emit_mode", "eager"))
        if emit_mode == "eager" and (
            bool(_SESSION_STATE.lazy_single_entry) or os.environ.get("KG_LAZY_SINGLE_ENTRY", "0") == "1"
        ):
            emit_mode = "fast_only"
        emit_bits = 1 if emit_mode == "fast_only" else (2 if emit_mode == "watchdog_only" else (3 if emit_mode == "checked_only" else 0))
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

    def _fn_key_id(self, jit_fn) -> int:
        return ((_get_jit_fn_uid(jit_fn) << 9) ^ self._opts_tag()) & 0xFFFFFFFFFFFFFFFF

    def _put_handle_meta(self, handle_id: int, stats: Dict[str, float], meta_defaults: Dict[str, Any]) -> None:
        if handle_id in self._meta_by_handle:
            self._meta_by_handle.move_to_end(handle_id)
        self._meta_by_handle[handle_id] = (dict(stats), dict(meta_defaults))
        while len(self._meta_by_handle) > 4096:
            self._meta_by_handle.popitem(last=False)

    def _resolve_lazy_triton_variant(self, compiled_kernel, target_entry_name: str) -> Tuple[int, int]:
        """Fail-closed on-demand lazy compilation for TritonKernelGuard slow path."""
        want_wd = target_entry_name.endswith("__kg_wd")
        want_chk = target_entry_name.endswith("__kg_checked")
        if not (want_wd or want_chk):
            raise RuntimeError(f"KernelGuard missing target entry '{target_entry_name}' in Triton module")
        variant = "watchdog" if want_wd else "checked"
        base_entry = target_entry_name[:-7] if want_wd else target_entry_name[:-12]

        req_mode = _mode_from_rewrite_opts(self.options)
        live_req = _current_required_cubin_mode()
        cache_key = (variant, req_mode)

        cache = getattr(compiled_kernel, "_kg_lazy_variants", None)
        if cache is None:
            cache = {}
            setattr(compiled_kernel, "_kg_lazy_variants", cache)
        if cache_key in cache:
            _, lmod_h, lfn_h = cache[cache_key]
            return int(lmod_h), int(lfn_h)

        # L2 fix: Match C++ ensure_lazy_variant fail-closed guard against CUDA Graph stream capture.
        if torch.cuda.is_initialized() and torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "KernelGuard lazy fallback compilation cannot run during active CUDA Graph stream capture; use eager multi-version mode"
            )

        asm_map = getattr(compiled_kernel, "asm", None)
        cubin_b = getattr(compiled_kernel, "kernel", None)
        if not isinstance(cubin_b, (bytes, bytearray)) and isinstance(asm_map, dict):
            cubin_b = asm_map.get("cubin")
        if not isinstance(cubin_b, (bytes, bytearray)):
            raise RuntimeError(f"KernelGuard lazy {variant} fallback unavailable: missing fast cubin bytes")
        cubin_sha = hashlib.sha256(bytes(cubin_b)).hexdigest()
        lrec = _get_lazy_src(cubin_sha, req_mode)
        if lrec is None:
            raise RuntimeError(
                f"KernelGuard lazy {variant} fallback unavailable: source record evicted or missing for mode {req_mode}"
            )

        l_raw_src, l_backend, l_meta, l_opts, l_args, l_kwargs, l_rw_opts = lrec
        l_mode = _mode_from_rewrite_opts(l_rw_opts)
        l_wo = bool(getattr(l_rw_opts, "write_only_sfi", False))
        if (
            not _cubin_mode_satisfies(l_mode, req_mode)
            or (live_req is not None and not _cubin_mode_satisfies(l_mode, live_req))
            or (req_mode[0] == "full" and l_wo)
            or (live_req is not None and live_req[0] == "full" and l_wo)
        ):
            raise RuntimeError(
                f"KernelGuard fail-closed: lazy {variant} source options mode={l_mode} "
                f"(write_only_sfi={l_wo}) mismatches required mode {live_req or req_mode}"
            )
        vopts = replace(
            l_rw_opts,
            enable_dual_entry_dispatch=False,
            entry_emit_mode="watchdog_only" if want_wd else "checked_only",
        )
        vrr = _cpp.rewrite_ptx(l_raw_src, vopts.to_cpp())
        if not vrr.success:
            raise RuntimeError(f"KernelGuard lazy {variant} rewrite failed: {vrr.error_msg}")
        if want_wd:
            _SESSION_STATE.lazy_wd_compiles += 1
        else:
            _SESSION_STATE.lazy_checked_compiles += 1
        vcubin = _ORIG_MAKE_CUBIN(l_backend, vrr.rewritten_ptx, l_meta, l_opts, *l_args, **l_kwargs)
        if not isinstance(vcubin, (bytes, bytearray)) or not vcubin:
            raise RuntimeError(f"KernelGuard lazy {variant} cubin compilation returned empty output")
        _mark_verified_cubin(hashlib.sha256(vcubin).hexdigest(), _mode_from_rewrite_opts(vopts))
        md = getattr(compiled_kernel, "metadata", None)
        smem = int(getattr(md, "shared", 0) or 0) if md is not None else 0
        lmod_obj, lmod_h, lfn_h = _cpp.load_verified_cubin_module(bytes(vcubin), base_entry, smem)
        cache[cache_key] = (lmod_obj, int(lmod_h), int(lfn_h))
        return int(lmod_h), int(lfn_h)

    def _bind_ctx_to_triton_module(
        self,
        compiled_kernel,
        dev_ctx_ptr: int,
        target_entry_name: Optional[str] = None,
    ):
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
                # Fail-Closed Stage-1 Lazy fallback: compile, load, and bind standalone fallback module!
                # Never silently fall through to the unchecked Fast entry.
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

    def run_triton_kernel(
        self,
        jit_fn,
        grid,
        *args,
        cycle_budget: Optional[int] = None,
        smem_limit: int = 49152,
        lock_ref: bool = True,
        **kwargs,
    ) -> Tuple[FaultReport, float, Dict[str, float]]:
        """Compile (with PTX rewriting hooked unless bypass_rewrite=True), plan launch in C++, run Triton kernel, and audit faults."""
        budget = self.cycle_budget if cycle_budget is None else int(cycle_budget)
        ce_mask = _jit_fn_constexpr_mask(jit_fn) if self._cpp_rt is not None else -1
        fn_key_id = self._fn_key_id(jit_fn)
        stream_h = _current_raw_stream_handle()

        # Unified C++ Naked Launcher (`bypass_rewrite=True`): apples-to-apples E2E baseline
        # using identical C++ LRU lookup, argument packing, cuLaunchKernel & cuStreamSynchronize!
        if self.bypass_rewrite:
            if ce_mask >= 0 and (getattr(jit_fn, "device_caches", None) or getattr(jit_fn, "cache", None)):
                cached_h = self._cpp_rt.lookup_handle(fn_key_id, args, kwargs, ce_mask)
                if cached_h is not None and cached_h.fast_fn != 0:
                    if isinstance(grid, tuple):
                        g_fast = (
                            int(grid[0]),
                            int(grid[1]) if len(grid) > 1 else 1,
                            int(grid[2]) if len(grid) > 2 else 1,
                        )
                    else:
                        st_meta = self._meta_by_handle.get(id(cached_h))
                        if kwargs:
                            meta_for_grid = dict(st_meta[1]) if st_meta is not None else {}
                            meta_for_grid.update(kwargs)
                        else:
                            meta_for_grid = st_meta[1] if st_meta is not None else {}
                        g_fast = _resolve_grid_tuple(grid, meta_for_grid)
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
                    compiled,
                    getattr(compiled, "name", "") or "",
                    None,
                    b"",
                    False,
                    allow_direct_launch=True,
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

        # Deep C++ hot path: zero jit_fn.warmup(), zero hashlib, zero Python param parsing, single-roundtrip audit!
        if ce_mask >= 0 and (getattr(jit_fn, "device_caches", None) or getattr(jit_fn, "cache", None)):
            cached_h = self._cpp_rt.lookup_handle(fn_key_id, args, kwargs, ce_mask)
            if cached_h is not None and cached_h.can_direct_cu_launch:
                st_meta = self._meta_by_handle.get(id(cached_h))
                if isinstance(grid, tuple):
                    g_fast = (
                        int(grid[0]),
                        int(grid[1]) if len(grid) > 1 else 1,
                        int(grid[2]) if len(grid) > 2 else 1,
                    )
                else:
                    if kwargs:
                        meta_for_grid = dict(st_meta[1]) if st_meta is not None else {}
                        meta_for_grid.update(kwargs)
                    else:
                        meta_for_grid = st_meta[1] if st_meta is not None else {}
                    g_fast = _resolve_grid_tuple(grid, meta_for_grid)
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

        call_args = []
        param_ptrs = []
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

            # Resolve the exact RewrittenEntryPlan for `compiled` (handles cached/reused kernels cleanly!)
            cubin_b = getattr(compiled, "kernel", None)
            if not isinstance(cubin_b, (bytes, bytearray)):
                asm_m = getattr(compiled, "asm", None)
                if isinstance(asm_m, dict):
                    cubin_b = asm_m.get("cubin")
            active_plan = None
            active_entry_name = getattr(compiled, "name", "") or self.last_entry_name
            is_verified = False
            req_guard_mode = _mode_from_rewrite_opts(self.options)
            cubin_sha = hashlib.sha256(cubin_b).hexdigest() if isinstance(cubin_b, (bytes, bytearray)) else ""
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

            # Populate C++ LRU handle cache & dispatch directly via C++ cuLaunchKernel when eligible!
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

            # Slow fallback path (autotuned kernels, tensor descriptors, scratch buffers, non-positional kwargs)
            dctx = self.arena.cpp_arena.acquire_device_ctx_slot()
            if lock_ref:
                self.arena.lock_ref_regions()
            try:
                dims = _cpp.LaunchDims(
                    g_tuple[0], g_tuple[1], g_tuple[2],
                    actual_block_x, 1, 1,
                    actual_smem,
                )
                policy = _cpp.LaunchPolicy(budget, int(_cpp.KG_DEFAULT_STRIDE_MASK))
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
                        if hasattr(_cpp, "record_dispatch_event"):
                            tier = 1 if prep.used_watchdog_clone else (2 if prep.used_checked_clone else 0)
                            _cpp.record_dispatch_event(tier, not bool(prep.preconditions_satisfied))
                    else:
                        hctx = _cpp.assemble_guard_ctx(snapshot, policy, actual_smem, param_ptrs)
                        target_entry = (
                            active_plan.checked_entry_name
                            if active_plan.has_checked_clone
                            else (active_entry_name or None)
                        )
                        if hasattr(_cpp, "record_dispatch_event"):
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
                        # Fail-Closed: NEVER dispatch an SACE / fast_only entry without its RewrittenEntryPlan!
                        # Fall back to `__kg_checked` (eager or lazy) if available, otherwise raise immediately.
                        chk_entry = f"{active_entry_name}__kg_checked" if active_entry_name else ""
                        mod_h_cur = int(getattr(compiled, "module", 0) or 0)
                        has_eager_chk = bool(chk_entry and mod_h_cur and _cpp.get_module_function(mod_h_cur, chk_entry) != 0)
                        has_lazy_src = bool(
                            cubin_sha
                            and _get_lazy_src(cubin_sha, req_guard_mode) is not None
                        )
                        if chk_entry and (has_eager_chk or has_lazy_src):
                            target_entry = chk_entry
                            if hasattr(_cpp, "record_dispatch_event"):
                                _cpp.record_dispatch_event(2, True)
                        else:
                            raise RuntimeError(
                                f"KernelGuard fail-closed: missing RewrittenEntryPlan and __kg_checked fallback "
                                f"for SACE/fast_only Triton kernel '{active_entry_name}'; refusing unchecked dispatch"
                            )
                    else:
                        target_entry = active_entry_name or None
                        if hasattr(_cpp, "record_dispatch_event"):
                            _cpp.record_dispatch_event(0, False)

                self.arena.cpp_arena.upload_ctx(dctx, hctx, 0)
                orig_compiled_fns = [(ck_i, getattr(ck_i, "function", None)) for ck_i in compiled_list]
                try:
                    self._bind_ctx_to_triton_module(compiled, dctx, target_entry_name=target_entry)
                    for ck_extra in compiled_list[1:]:
                        # Multi-config autotuner: bind every compiled candidate fail-closed to its checked entry
                        ex_cubin = getattr(ck_extra, "kernel", None)
                        if not isinstance(ex_cubin, (bytes, bytearray)):
                            ex_asm = getattr(ck_extra, "asm", None)
                            if isinstance(ex_asm, dict):
                                ex_cubin = ex_asm.get("cubin")
                        ex_plan = None
                        ex_ename = getattr(ck_extra, "name", "")
                        if isinstance(ex_cubin, (bytes, bytearray)):
                            ex_sha = hashlib.sha256(ex_cubin).hexdigest()
                            ex_cp = _get_plan_lru(ex_sha, req_guard_mode)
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

                ctx_rc = _cpp.check_cuda_context_health()
                alive = (ctx_rc == 0)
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
                    audit_us = (time.perf_counter() - t_aud0) * 1e6
                    report = FaultReport(context_alive=False, audit_us=audit_us)
            finally:
                if lock_ref:
                    try:
                        self.arena.unlock_ref_regions()
                    except Exception:
                        pass
        finally:
            disable_triton_guard()

        return report, kernel_ms, dict(self.last_rewrite_stats)

    def launch_triton_async_guarded(
        self,
        jit_fn,
        grid,
        *args,
        cycle_budget: Optional[int] = None,
        stream_handle: Optional[int] = None,
        **kwargs,
    ) -> int:
        """Enqueue a guarded Triton kernel asynchronously (no per-launch sync!) returning its dctx slot for batch audit."""
        budget = self.cycle_budget if cycle_budget is None else int(cycle_budget)
        ce_mask = _jit_fn_constexpr_mask(jit_fn) if self._cpp_rt is not None else -1
        fn_key_id = self._fn_key_id(jit_fn)
        stream_h = _current_raw_stream_handle() if stream_handle is None else int(stream_handle)

        cached_h = self._cpp_rt.lookup_handle(fn_key_id, args, kwargs, ce_mask) if ce_mask >= 0 else None
        if cached_h is None or not cached_h.can_direct_cu_launch:
            # Cold compile + populate C++ handle cache via 1 synchronous guarded run
            rep, _, _ = self.run_triton_kernel(jit_fn, grid, *args, cycle_budget=budget, lock_ref=False, **kwargs)
            if not rep.is_clean:
                raise RuntimeError(f"Warmup fault in launch_triton_async_guarded: {rep}")
            return 0
        st_meta = self._meta_by_handle.get(id(cached_h))
        meta_for_grid = dict(st_meta[1]) if st_meta is not None else {}
        if kwargs:
            meta_for_grid.update(kwargs)
        g_fast = _resolve_grid_tuple(grid, meta_for_grid) or (1, 1, 1)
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
        jit_fn,
        grid,
        *args,
        warmup: int = 10,
        iters: int = 50,
        cycle_budget: Optional[int] = None,
        lock_ref: bool = True,
        **kwargs,
    ) -> Tuple[FaultReport, float, Dict[str, float]]:
        """Two-Stage Offline RL Contract: Stage 1 verifies under KG-Full; Stage 2 times uninstrumented on same inputs."""
        import os
        import tempfile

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
        base = dict(self._cpp_rt.dispatch_stats()) if (self._cpp_rt is not None and hasattr(self._cpp_rt, "dispatch_stats")) else {
            "dispatch_fast_count": 0,
            "dispatch_watchdog_count": 0,
            "dispatch_checked_count": 0,
            "precondition_miss_count": 0,
            "total_dispatches": 0,
        }
        base["lazy_fast_compiles"] = int(_SESSION_STATE.lazy_fast_compiles)
        base["lazy_wd_compiles"] = int(_SESSION_STATE.lazy_wd_compiles)
        base["lazy_checked_compiles"] = int(_SESSION_STATE.lazy_checked_compiles)
        base["lazy_fallback_compile_count"] = int(_SESSION_STATE.lazy_wd_compiles + _SESSION_STATE.lazy_checked_compiles)
        return base

    def reset_dispatch_stats(self) -> None:
        if self._cpp_rt is not None and hasattr(self._cpp_rt, "reset_dispatch_stats"):
            self._cpp_rt.reset_dispatch_stats()
        _SESSION_STATE.lazy_fast_compiles = 0
        _SESSION_STATE.lazy_wd_compiles = 0
        _SESSION_STATE.lazy_checked_compiles = 0


def enable_triton_guard(guard: TritonKernelGuard):
    """Activate explicit `TritonKernelGuard` on the unified idempotent Triton interceptor."""
    global _ACTIVE_GUARD
    install_triton_interceptor()
    _ACTIVE_GUARD = guard
    sync_triton_jit_caches_for_mode(_mode_from_rewrite_opts(guard.options))
    if hasattr(_cpp, "set_triton_guard_active"):
        _cpp.set_triton_guard_active(True)


def disable_triton_guard():
    global _ACTIVE_GUARD
    _ACTIVE_GUARD = None
    if hasattr(_cpp, "set_triton_guard_active"):
        _cpp.set_triton_guard_active(False)
