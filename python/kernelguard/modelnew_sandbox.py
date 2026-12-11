"""Unified Transparent Single-Context VMM + PTX Sandbox for Unmodified PyTorch ModelNew (load_inline & Triton)."""

import hashlib
import linecache
import os
from pathlib import Path
import tempfile
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
import warnings

import torch

from kernelguard import _kernelguard_cpp as _cpp
from kernelguard.limits import DEFAULT_CYCLE_BUDGET
from kernelguard.ptx_engine import PtxRewriterEngine
from kernelguard.telemetry import (
    FaultReport,
    KG_PERM_NONE,
    KG_PERM_READ,
    KG_PERM_RW,
    SessionAuditResult,
    decode_fault_bitmap,
)
from kernelguard.triton_hook import (
    get_session_triton_state,
    install_triton_interceptor,
    sync_triton_jit_caches_for_mode,
)
from kernelguard.vmm_runtime import _DLPackAdapter, _TORCH_TO_DLPACK

_HOOK_BRIDGE: Optional[Any] = None
_HOOK_LIB_COMPAT: Optional["_HookLibCompat"] = None
_ALLOC_INSTALLED = False
_LOAD_INLINE_HOOK_INSTALLED = False
_LOAD_INLINE_CAPTURE_FATBINS = True
_LOAD_INLINE_ON_LOADED: Optional[Callable[[Any], None]] = None
_LOADED_EXTENSION_COUNT = 0
_LOADED_EXTENSION_RECYCLE_THRESHOLD = 150
_LOADED_EXTENSION_WARNED = False


def get_loaded_extension_count() -> int:
    """Return cumulative CUDA C++ extensions loaded in this worker process."""
    return int(_LOADED_EXTENSION_COUNT)


def should_recycle_worker(threshold: int = _LOADED_EXTENSION_RECYCLE_THRESHOLD) -> bool:
    """Return True when the worker should be recycled before glibc PTHREAD_KEYS_MAX=1024 exhaustion."""
    return int(_LOADED_EXTENSION_COUNT) >= int(threshold)


def _record_loaded_extension(threshold: int = _LOADED_EXTENSION_RECYCLE_THRESHOLD) -> int:
    global _LOADED_EXTENSION_COUNT, _LOADED_EXTENSION_WARNED
    _LOADED_EXTENSION_COUNT += 1
    if not _LOADED_EXTENSION_WARNED and _LOADED_EXTENSION_COUNT >= int(threshold):
        _LOADED_EXTENSION_WARNED = True
        warnings.warn(
            f"KernelGuard: {_LOADED_EXTENSION_COUNT} CUDA C++ extensions loaded in this worker "
            f"(threshold={threshold}). Periodically recycle long-running RL worker processes "
            f"(e.g., every 150-200 extensions) to avoid glibc PTHREAD_KEYS_MAX=1024 exhaustion.",
            ResourceWarning,
            stacklevel=3,
        )
    return _LOADED_EXTENSION_COUNT


def find_hook_so_path(explicit_path: Optional[str] = None) -> str:
    """Auto-discover `libkernelguard_hook.so` across explicit arg, env var, local build dirs, and container install."""
    if explicit_path and os.path.isfile(explicit_path):
        return explicit_path

    pkg_dir = Path(__file__).resolve().parent
    repo_root = pkg_dir.parent.parent
    local_build = repo_root / "build" / "libkernelguard_hook.so"
    default_container_so = "/opt/kernelguard_build/libkernelguard_hook.so"

    env_path = os.environ.get("KERNELGUARD_HOOK_SO")
    if env_path and env_path != default_container_so and os.path.isfile(env_path):
        return env_path
    if local_build.is_file():
        return str(local_build)
    if env_path and os.path.isfile(env_path):
        return env_path

    for cand in (pkg_dir / "libkernelguard_hook.so", Path(default_container_so)):
        if cand.is_file():
            return str(cand)

    return explicit_path or env_path or default_container_so


def get_hook_bridge(hook_so_path: Optional[str] = None) -> Any:
    """Return the singleton C++ `SessionHookBridge` connected to `libkernelguard_hook.so`."""
    global _HOOK_BRIDGE
    if _HOOK_BRIDGE is not None and _HOOK_BRIDGE.is_attached():
        return _HOOK_BRIDGE
    so_path = find_hook_so_path(hook_so_path)
    bridge = _cpp.connect_hook_bridge(so_path)
    _HOOK_BRIDGE = bridge
    return bridge


def _probe_attached_bridge() -> Optional[Any]:
    if _HOOK_BRIDGE is not None and _HOOK_BRIDGE.is_attached():
        return _HOOK_BRIDGE
    bridge = _cpp.connect_hook_bridge("")
    return bridge if bridge.is_attached() else None


def _write_out_param(ref: Any, value: int) -> None:
    if ref is None:
        return
    target = getattr(ref, "_obj", None)
    if target is None:
        target = getattr(ref, "contents", None)
    if target is not None and hasattr(target, "value"):
        target.value = int(value)


def _decode_cstr(name: Any) -> str:
    if isinstance(name, (bytes, bytearray)):
        return name.decode("utf-8", errors="ignore")
    return str(name or "")


class _HookLibCompat:
    """Thin legacy-name facade forwarding `kg_hook_*` calls directly to C++ `SessionHookBridge`."""

    def __init__(self, bridge: Any) -> None:
        self._b = bridge

    def kg_hook_set_enabled(self, en: int) -> None: self._b.set_enabled(bool(en))
    def kg_hook_is_enabled(self) -> int: return int(self._b.is_enabled())
    def kg_hook_is_session_active(self) -> int: return int(self._b.is_session_active())
    def kg_hook_is_circuit_broken(self) -> int: return int(self._b.is_circuit_broken())
    def kg_hook_set_sace_enabled(self, en: int) -> None: self._b.set_sace_enabled(bool(en))
    def kg_hook_set_allow_vprintf(self, en: int) -> None: self._b.set_allow_vprintf(bool(en))
    def kg_hook_set_vmm_alloc_mode(self, en: int) -> None: self._b.set_vmm_alloc_mode(bool(en))
    def kg_hook_set_slab_alloc_mode(self, en: int, max_b: int = 256 * 1024) -> None: self._b.set_slab_alloc_mode(bool(en), int(max_b))
    def kg_hook_set_canary_alloc_mode(self, en: int) -> None: self._b.set_canary_alloc_mode(bool(en))
    def kg_hook_clear_canaries(self) -> None: self._b.clear_canaries()
    def kg_hook_set_capture_fatbins(self, en: int) -> None: self._b.set_capture_fatbins(bool(en))
    def kg_hook_set_allow_verified_cubin(self, allow: int) -> None: self._b.set_allow_verified_cubin(bool(allow), 0)
    def kg_hook_set_allow_verified_cubin_token(self, allow: int, tok: int) -> None: self._b.set_allow_verified_cubin(bool(allow), int(tok))
    def kg_hook_begin_session(self, budget: int, wo: int, sace: int) -> None: self._b.begin_session(int(budget), bool(wo), bool(sace), False)
    def kg_hook_begin_session_token(self, budget: int, wo: int, sace: int) -> int: return int(self._b.begin_session(int(budget), bool(wo), bool(sace), True))
    def kg_hook_register_region(self, ptr: int, nbytes: int, perms: int, name: Any, is_ref: int) -> int: return int(self._b.register_region(int(ptr), int(nbytes), int(perms), _decode_cstr(name), bool(is_ref), 0))
    def kg_hook_register_region_token(self, ptr: int, nbytes: int, perms: int, name: Any, is_ref: int, tok: int) -> int: return int(self._b.register_region(int(ptr), int(nbytes), int(perms), _decode_cstr(name), bool(is_ref), int(tok)))
    def kg_hook_alloc_ref_copy(self, ptr: int, nbytes: int, name: Any) -> int: return int(self._b.alloc_ref_copy(int(ptr), int(nbytes), _decode_cstr(name), 0))
    def kg_hook_alloc_ref_copy_token(self, ptr: int, nbytes: int, name: Any, tok: int) -> int: return int(self._b.alloc_ref_copy(int(ptr), int(nbytes), _decode_cstr(name), int(tok)))
    def kg_hook_is_hw_locked_ref(self, ptr: int) -> int: return int(self._b.is_hw_locked_ref(int(ptr)))
    def kg_hook_is_dedicated_vmm_ptr(self, ptr: int) -> int: return int(self._b.is_dedicated_vmm_ptr(int(ptr)))
    def kg_hook_clear_regions(self) -> None: self._b.clear_regions()
    def kg_hook_get_regions_epoch(self) -> int: return int(self._b.regions_epoch())
    def kg_hook_get_intercepted_launch_count(self) -> int: return int(self._b.intercepted_launch_count())
    def kg_hook_get_rewritten_module_count(self) -> int: return int(self._b.rewritten_module_count())
    def kg_hook_enable_kernel_timing(self, en: int) -> None: self._b.enable_kernel_timing(bool(en))
    def kg_hook_reset_kernel_timing(self) -> None: self._b.reset_kernel_timing()
    def kg_hook_reset_dispatch_stats(self) -> None: self._b.reset_dispatch_stats()

    def kg_vmm_pluggable_malloc(self, nbytes: int, device: int = 0, stream: Any = None) -> int:
        return int(self._b.pluggable_malloc(int(nbytes), int(device), 0 if stream is None else int(stream)))

    def kg_vmm_pluggable_free(self, ptr: Any, nbytes: int, device: int = 0, stream: Any = None) -> None:
        if ptr:
            self._b.pluggable_free(int(ptr), int(nbytes), int(device), 0 if stream is None else int(stream))

    def kg_hook_check_canaries(self, out_checked_p: Any = None) -> int:
        corrupted, checked = self._b.check_canaries()
        _write_out_param(out_checked_p, checked)
        return int(corrupted)

    def kg_hook_get_kernel_time_ms(self, out_cnt_p: Any = None) -> float:
        ms, cnt = self._b.consume_kernel_time_ms()
        _write_out_param(out_cnt_p, cnt)
        return float(ms)

    def kg_hook_get_session_regions(
        self,
        bases: Any = None,
        sizes: Any = None,
        perms: Any = None,
        ids: Any = None,
        is_refs: Any = None,
        cap: int = 0,
    ) -> int:
        regs = self._b.session_regions().regions
        if bases is not None and cap > 0:
            for i, r in enumerate(regs[: int(cap)]):
                bases[i] = int(r.base)
                if sizes is not None:
                    sizes[i] = int(r.size)
                if perms is not None:
                    perms[i] = int(r.perms)
                if ids is not None:
                    ids[i] = int(r.id)
                if is_refs is not None:
                    is_refs[i] = 1 if r.is_ref_ground_truth else 0
        return len(regs)

    def kg_hook_end_session(self, fc_p: Any = None, fa_p: Any = None, fp_p: Any = None) -> int:
        return self.kg_hook_end_session_token(0, fc_p, fa_p, fp_p)

    def kg_hook_end_session_token(
        self, tok: int, fc_p: Any = None, fa_p: Any = None, fp_p: Any = None
    ) -> int:
        rep = self._b.end_session(int(tok))
        _write_out_param(fc_p, rep.fault_count)
        _write_out_param(fa_p, rep.first_fault_addr)
        _write_out_param(fp_p, rep.first_fault_pc_id)
        return int(rep.fault_bitmap)


def get_hook_lib(hook_so_path: Optional[str] = None) -> _HookLibCompat:
    """Backward-compatible wrapper returning a `kg_hook_*` facade backed by `get_hook_bridge()`."""
    global _HOOK_LIB_COMPAT
    bridge = get_hook_bridge(hook_so_path)
    if _HOOK_LIB_COMPAT is None or _HOOK_LIB_COMPAT._b is not bridge:
        _HOOK_LIB_COMPAT = _HookLibCompat(bridge)
    return _HOOK_LIB_COMPAT


def get_dispatch_stats() -> Dict[str, int]:
    """Return cumulative dynamic Fast/Watchdog/Checked dispatch counters & lazy fallback compile counts."""
    cd = _cpp.get_cpp_dispatch_stats()
    fast = int(cd.get("dispatch_fast_count", 0))
    watchdog = int(cd.get("dispatch_watchdog_count", 0))
    checked = int(cd.get("dispatch_checked_count", 0))
    precond_miss = int(cd.get("precondition_miss_count", 0))

    bridge = _probe_attached_bridge()
    if bridge is not None:
        hd = bridge.dispatch_stats()
        fast += int(hd.get("dispatch_fast_count", 0))
        watchdog += int(hd.get("dispatch_watchdog_count", 0))
        checked += int(hd.get("dispatch_checked_count", 0))
        precond_miss += int(hd.get("precondition_miss_count", 0))

    st = get_session_triton_state()
    l_fast = int(st.lazy_fast_compiles)
    l_wd = int(st.lazy_wd_compiles)
    l_chk = int(st.lazy_checked_compiles)
    return {
        "dispatch_fast_count": fast,
        "dispatch_watchdog_count": watchdog,
        "dispatch_checked_count": checked,
        "precondition_miss_count": precond_miss,
        "lazy_fast_compiles": l_fast,
        "lazy_wd_compiles": l_wd,
        "lazy_checked_compiles": l_chk,
        "lazy_fallback_compile_count": l_wd + l_chk,
        "total_dispatches": fast + watchdog + checked,
    }


def reset_dispatch_stats() -> None:
    """Reset all dynamic Fast/Watchdog/Checked dispatch counters & lazy fallback compile counts."""
    _cpp.reset_cpp_dispatch_stats()
    bridge = _probe_attached_bridge()
    if bridge is not None:
        bridge.reset_dispatch_stats()
    st = get_session_triton_state()
    st.lazy_fast_compiles = 0
    st.lazy_wd_compiles = 0
    st.lazy_checked_compiles = 0


def enable_custom_kernel_timing(enabled: bool) -> None:
    st = get_session_triton_state()
    st.custom_timing = bool(enabled)
    _cpp.set_triton_session_config(
        bool(st.enabled),
        bool(enabled),
        int(st.cycle_budget),
        False,
        bool(st.write_only),
        bool(st.enable_sace),
    )
    get_hook_bridge().enable_kernel_timing(bool(enabled))


def reset_custom_kernel_timing() -> None:
    _cpp.reset_triton_timing()
    get_hook_bridge().reset_kernel_timing()


def consume_custom_kernel_time_ms() -> float:
    torch.cuda.synchronize()
    cuda_ms, _ = get_hook_bridge().consume_kernel_time_ms()
    triton_ms = float(_cpp.consume_triton_timing_ms())
    return float(cuda_ms) + triton_ms


def install_pluggable_vmm_allocator(hook_so_path: Optional[str] = None) -> None:
    """MUST be called BEFORE `torch.cuda.init()`! Routes PyTorch C++/Python allocations into VmmArena."""
    global _ALLOC_INSTALLED
    if _ALLOC_INSTALLED:
        return
    so_path = find_hook_so_path(hook_so_path)
    get_hook_bridge(so_path)
    alloc = torch.cuda.memory.CUDAPluggableAllocator(
        so_path, "kg_vmm_pluggable_malloc", "kg_vmm_pluggable_free"
    )
    torch.cuda.memory.change_current_allocator(alloc)
    _ALLOC_INSTALLED = True


def set_vmm_alloc_mode(enabled: bool, enable_slab: bool = True, slab_max_bytes: int = 256 * 1024) -> None:
    bridge = get_hook_bridge()
    bridge.set_slab_alloc_mode(bool(enable_slab), int(slab_max_bytes))
    bridge.set_vmm_alloc_mode(bool(enabled))


def exec_file_backed(src_code: str, ns: dict, suffix: str = "_kg_mod.py") -> str:
    """Execute Python source backed by a real disk file so `@triton.jit` `inspect.getsourcelines` works."""
    tf = tempfile.NamedTemporaryFile(mode="w", suffix=suffix, delete=False, encoding="utf-8")
    tf.write(src_code)
    tf.flush()
    tf.close()
    ns["__file__"] = tf.name
    linecache.checkcache(tf.name)
    exec(compile(src_code, tf.name, "exec"), ns)
    return tf.name


def install_inductor_and_dynamo_shims() -> None:
    """Install TorchInductor grid shim and unsafe `_reinterpret_tensor` view guard once per process."""
    try:
        import torch._inductor.runtime.triton_heuristics as _th

        if not hasattr(_th, "grid"):
            def _inductor_compat_grid(*numels: int) -> Callable[[Any], Tuple[int, ...]]:
                def _grid_fn(meta: Any) -> Tuple[int, ...]:
                    names = ("XBLOCK", "YBLOCK", "ZBLOCK")
                    res = []
                    for i, n in enumerate(numels):
                        b = meta.get(names[i], 1) if isinstance(meta, dict) else 1
                        b = int(b) if b else 1
                        res.append(max(1, (int(n) + b - 1) // b))
                    while len(res) < 3:
                        res.append(1)
                    return tuple(res)
                return _grid_fn

            _th.grid = _inductor_compat_grid
    except Exception:
        pass

    try:
        if hasattr(torch._C._dynamo.guards, "_reinterpret_tensor") and not getattr(
            torch._C._dynamo.guards, "_kg_rt_wrapped", False
        ):
            _orig_rt = torch._C._dynamo.guards._reinterpret_tensor

            def _safe_reinterpret_tensor(
                base: torch.Tensor,
                sizes: Sequence[int],
                strides: Sequence[int],
                offset_increments: int = 0,
            ) -> torch.Tensor:
                off = int(offset_increments)
                if off < 0:
                    raise RuntimeError("KernelGuard: negative _reinterpret_tensor storage offset blocked")
                n_elems = 1
                max_idx = off
                for sz, st in zip(sizes, strides):
                    szi, sti = int(sz), int(st)
                    if szi < 0:
                        raise RuntimeError("KernelGuard: negative _reinterpret_tensor size blocked")
                    n_elems *= szi
                    if szi > 0:
                        if sti < 0:
                            if off + (szi - 1) * sti < 0:
                                raise RuntimeError("KernelGuard: underflow _reinterpret_tensor stride blocked")
                        else:
                            max_idx += (szi - 1) * sti
                if n_elems > 0:
                    cap_elems = base.untyped_storage().nbytes() // max(base.element_size(), 1)
                    if max_idx >= cap_elems:
                        raise RuntimeError(
                            f"KernelGuard: OOB _reinterpret_tensor view ({max_idx} >= {cap_elems}) blocked"
                        )
                return _orig_rt(base, sizes, strides, off)

            torch._C._dynamo.guards._reinterpret_tensor = _safe_reinterpret_tensor
            torch._C._dynamo.guards._kg_rt_wrapped = True
    except Exception:
        pass


def _read_session_cuda_stats(bridge: Any) -> Dict[str, Any]:
    return PtxRewriterEngine.stats_to_dict(bridge.session_cuda_stats())


def _inject_ptx_cuda_cflags(cflags: List[str], arch_num: str) -> List[str]:
    gencode = f"-gencode=arch=compute_{arch_num},code=compute_{arch_num}"
    if gencode not in cflags:
        cflags.extend([gencode, "-Xfatbin", "--compress=false"])
    # Dynamic cudart eliminates static cudart pthread_key_create exhaustion (~240 .so limit)
    if not any(str(f).startswith("-cudart") or str(f).startswith("--cudart") for f in cflags):
        cflags.append("-cudart=shared")
    return cflags


def install_load_inline_hook(
    compute_arch: Optional[str] = None,
    *,
    capture_fatbins: bool = True,
    on_module_loaded: Optional[Callable[[Any], None]] = None,
) -> None:
    """Idempotently hook `torch.utils.cpp_extension.load_inline` & `load` for PTX embedding and fatbin capture."""
    global _LOAD_INLINE_HOOK_INSTALLED, _LOAD_INLINE_CAPTURE_FATBINS, _LOAD_INLINE_ON_LOADED
    _LOAD_INLINE_CAPTURE_FATBINS = bool(capture_fatbins)
    _LOAD_INLINE_ON_LOADED = on_module_loaded
    if _LOAD_INLINE_HOOK_INSTALLED:
        return

    arch_num = compute_arch or _cpp.detect_compute_arch(0)
    import torch.utils.cpp_extension as cpp_ext

    orig_load_inline = cpp_ext.load_inline
    orig_load = cpp_ext.load

    def _run_with_capture(fn: Callable[..., Any], args_list: List[Any], kwargs: Dict[str, Any]) -> Any:
        if _LOAD_INLINE_CAPTURE_FATBINS:
            bridge = get_hook_bridge()
            bridge.set_capture_fatbins(True)
            try:
                ext_mod = fn(*args_list, **kwargs)
            finally:
                bridge.set_capture_fatbins(False)
        else:
            ext_mod = fn(*args_list, **kwargs)
        if ext_mod is not None:
            _record_loaded_extension()
        cb = _LOAD_INLINE_ON_LOADED
        if cb is not None and ext_mod is not None:
            cb(ext_mod)
        return ext_mod

    def hooked_load_inline(*args: Any, **kwargs: Any) -> Any:
        args_list = list(args)
        cpp_src = args_list[1] if len(args_list) >= 2 else kwargs.get("cpp_sources", "")
        cu_src = args_list[2] if len(args_list) >= 3 else kwargs.get("cuda_sources", "")
        h = hashlib.md5((str(cu_src) + str(cpp_src)).encode("utf-8", errors="ignore")).hexdigest()[:10]

        if len(args_list) >= 1:
            args_list[0] = f"{args_list[0]}_{h}"
            kwargs.pop("name", None)
        else:
            kwargs["name"] = f"{kwargs.get('name', 'ext')}_{h}"

        cflags = _inject_ptx_cuda_cflags(
            list(args_list[5] or []) if len(args_list) >= 6 else list(kwargs.get("extra_cuda_cflags") or []),
            arch_num,
        )
        if len(args_list) >= 6:
            args_list[5] = cflags
        else:
            kwargs["extra_cuda_cflags"] = cflags
        if len(args_list) < 10:
            kwargs.setdefault("verbose", False)
        return _run_with_capture(orig_load_inline, args_list, kwargs)

    def hooked_load(*args: Any, **kwargs: Any) -> Any:
        args_list = list(args)
        cflags = _inject_ptx_cuda_cflags(
            list(args_list[3] or []) if len(args_list) >= 4 else list(kwargs.get("extra_cuda_cflags") or []),
            arch_num,
        )
        if len(args_list) >= 4:
            args_list[3] = cflags
        else:
            kwargs["extra_cuda_cflags"] = cflags
        return _run_with_capture(orig_load, args_list, kwargs)

    cpp_ext.load_inline = hooked_load_inline
    cpp_ext.load = hooked_load
    _LOAD_INLINE_HOOK_INSTALLED = True


def install_load_inline_and_triton_hooks(compute_arch: Optional[str] = None) -> None:
    """Idempotently install `load_inline` fatbin capture and the unified Triton interceptor."""
    bridge = get_hook_bridge()
    install_inductor_and_dynamo_shims()
    install_load_inline_hook(compute_arch=compute_arch, capture_fatbins=True)

    st = get_session_triton_state()
    st.is_hook_enabled_fn = lambda: bool(bridge.is_enabled())
    st.set_allow_verified_cubin_fn = (
        lambda allow: bridge.set_allow_verified_cubin(bool(allow), int(st._session_token))
    )
    install_triton_interceptor()


class ModelNewSandboxSession:
    """Context manager executing any unmodified ModelNew / Triton operator inside VmmArena + PTX SFI."""

    def __init__(
        self,
        cycle_budget: int = DEFAULT_CYCLE_BUDGET,
        write_only: bool = False,
        enable_sace: bool = True,
        manage_vmm_alloc: bool = True,
        enable_slab: bool = True,
        readonly_tensors: Optional[Sequence[Any]] = None,
        ref_tensors: Optional[Sequence[Any]] = None,
        rw_tensors: Optional[Sequence[Any]] = None,
    ) -> None:
        self.cycle_budget = int(cycle_budget)
        self.write_only = bool(write_only)
        self.enable_sace = bool(enable_sace)
        self.manage_vmm_alloc = bool(manage_vmm_alloc)
        self.enable_slab = bool(enable_slab)
        self.readonly_tensors = list(readonly_tensors or [])
        self.ref_tensors = list(ref_tensors or [])
        self.rw_tensors = list(rw_tensors or [])
        self._cuda_launches_t0: int = 0
        self._session_token: int = 0
        self._dispatch_stats_t0: Dict[str, int] = {}
        self.dispatch_stats: Dict[str, int] = {}
        self.result: FaultReport = FaultReport()
        self._hw_ref_ptrs: List[int] = []
        self._relocated_refs: List[Tuple[Any, ...]] = []
        self._scrubbed_only_refs: List[Tuple[torch.Tensor, torch.Tensor]] = []

    def __enter__(self) -> "ModelNewSandboxSession":
        bridge = get_hook_bridge()
        # Self-heal global hook enabled state in case a naked baseline run disabled it.
        bridge.set_enabled(True)
        bridge.set_slab_alloc_mode(self.enable_slab, 256 * 1024)
        self._cuda_launches_t0 = int(bridge.intercepted_launch_count())
        self._dispatch_stats_t0 = get_dispatch_stats()

        st = get_session_triton_state()
        st.stats_log.clear()
        st.launch_count = 0
        st.enabled = True
        st.write_only = self.write_only
        st.enable_sace = self.enable_sace
        st.cycle_budget = self.cycle_budget
        sync_triton_jit_caches_for_mode(("write_only" if self.write_only else "full", self.enable_sace))
        _cpp.set_triton_session_config(
            True,
            bool(st.custom_timing),
            int(self.cycle_budget),
            True,
            bool(self.write_only),
            bool(self.enable_sace),
        )

        if self.manage_vmm_alloc:
            bridge.set_vmm_alloc_mode(True)
        # Lock fatbin capture ON before begin_session() so any load_inline() invoked
        # inside the session (e.g. lazy ModelNew.__init__/forward or single-context-defense)
        # is captured despite Part 12a's mid-session mutator lock.
        bridge.set_capture_fatbins(True)
        self._session_token = int(
            bridge.begin_session(self.cycle_budget, self.write_only, self.enable_sace, True)
        )
        st._session_token = self._session_token
        _cpp.set_triton_session_token(self._session_token)
        self._hw_ref_ptrs = []
        self._relocated_refs = []
        self._scrubbed_only_refs = []

        tok = self._session_token
        for idx, rt_t in enumerate(self.readonly_tensors):
            if isinstance(rt_t, torch.Tensor) and rt_t.is_cuda and rt_t.numel() > 0:
                bridge.register_region(
                    int(rt_t.data_ptr()),
                    int(rt_t.numel() * rt_t.element_size()),
                    KG_PERM_READ,
                    f"ro_input_{idx}",
                    False,
                    tok,
                )

        for idx, rf_t in enumerate(self.ref_tensors):
            if isinstance(rf_t, torch.Tensor) and rf_t.is_cuda and rf_t.numel() > 0:
                orig_ptr = int(rf_t.data_ptr())
                nbytes = int(rf_t.numel() * rf_t.element_size())
                # Dedicated Tier-2 (>256 KiB) VMM allocations lock in-place to hardware PROT_NONE.
                if bridge.is_dedicated_vmm_ptr(orig_ptr):
                    bridge.register_region(orig_ptr, nbytes, KG_PERM_NONE, f"ref_gt_{idx}", True, tok)
                    continue

                # Small Tier-1 slab or non-VMM ref tensor: back up on CPU BEFORE locking/scrubbing.
                cpu_backup = rf_t.detach().cpu().clone()
                relocated_ok = False
                if rf_t.is_contiguous() and rf_t.dtype in _TORCH_TO_DLPACK:
                    hw_ptr = int(bridge.alloc_ref_copy(orig_ptr, nbytes, f"ref_gt_hw_{idx}", tok))
                    if hw_ptr != 0:
                        self._hw_ref_ptrs.append(hw_ptr)
                        try:
                            dev_idx = rf_t.device.index if rf_t.device.index is not None else 0
                            orig_storage = rf_t.untyped_storage()
                            orig_offset = int(rf_t.storage_offset())
                            orig_size = tuple(rf_t.size())
                            orig_stride = tuple(rf_t.stride())
                            dl_view = torch.from_dlpack(
                                _DLPackAdapter(hw_ptr, orig_size, rf_t.dtype, dev_idx)
                            )
                            # Perform set_() BEFORE scrubbing old Tier-1 slab storage so a set_()
                            # exception never permanently zeroes rf_t.
                            with torch.no_grad():
                                rf_t.set_(dl_view.untyped_storage(), 0, orig_size, orig_stride)
                            old_view = torch.empty(0, dtype=rf_t.dtype, device=rf_t.device)
                            with torch.no_grad():
                                old_view.set_(orig_storage, orig_offset, orig_size, orig_stride)
                                old_view.zero_()
                            torch.cuda.synchronize()
                            self._relocated_refs.append(
                                (rf_t, orig_storage, orig_offset, orig_size, orig_stride, dl_view, cpu_backup)
                            )
                            relocated_ok = True
                        except Exception:
                            relocated_ok = False
                if not relocated_ok:
                    try:
                        with torch.no_grad():
                            rf_t.detach().zero_()
                        torch.cuda.synchronize()
                        self._scrubbed_only_refs.append((rf_t, cpu_backup))
                    except Exception:
                        pass
                bridge.register_region(orig_ptr, nbytes, KG_PERM_NONE, f"ref_gt_{idx}", True, tok)

        for idx, rw_t in enumerate(self.rw_tensors):
            if isinstance(rw_t, torch.Tensor) and rw_t.is_cuda and rw_t.numel() > 0:
                bridge.register_region(
                    int(rw_t.data_ptr()),
                    int(rw_t.numel() * rw_t.element_size()),
                    KG_PERM_RW,
                    f"rw_out_{idx}",
                    False,
                    tok,
                )
        return self

    def alloc_hw_locked_ref_copy(self, tensor: torch.Tensor, name: str = "ref_gt_vmm") -> int:
        """Copy a ground-truth tensor into a dedicated Tier-2 2 MiB VMM page and hardware-lock PROT_NONE."""
        if not isinstance(tensor, torch.Tensor) or not tensor.is_cuda or tensor.numel() == 0:
            return 0
        ptr = int(
            get_hook_bridge().alloc_ref_copy(
                int(tensor.data_ptr()),
                int(tensor.numel() * tensor.element_size()),
                name,
                int(self._session_token),
            )
        )
        if ptr != 0:
            self._hw_ref_ptrs.append(ptr)
        return ptr

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> bool:
        bridge = get_hook_bridge()
        # Detach relocated ref_tensor views BEFORE end_session frees Tier-2 HW-locked pages.
        relocated = list(self._relocated_refs)
        for rf_t, orig_storage, orig_offset, orig_size, orig_stride, _dl_view, _cpu_backup in relocated:
            try:
                with torch.no_grad():
                    rf_t.set_(orig_storage, orig_offset, orig_size, orig_stride)
            except Exception:
                pass
        self._relocated_refs = []

        scrubbed_only = list(self._scrubbed_only_refs)
        self._scrubbed_only_refs = []

        end_rep = bridge.end_session(int(self._session_token))
        self._session_token = 0

        for rf_t, _orig_storage, _orig_offset, _orig_size, _orig_stride, _dl_view, cpu_backup in relocated:
            try:
                with torch.no_grad():
                    rf_t.copy_(cpu_backup.to(rf_t.device))
            except Exception:
                pass
        for rf_t, cpu_backup in scrubbed_only:
            try:
                with torch.no_grad():
                    rf_t.detach().copy_(cpu_backup.to(rf_t.device))
            except Exception:
                pass

        cuda_stats = _read_session_cuda_stats(bridge)
        bm = int(end_rep.fault_bitmap)
        detail = str(getattr(end_rep, "fault_detail", "") or "")
        if bm != 0 and not detail:
            detail = str(bridge.last_fault_detail())
        if self.manage_vmm_alloc:
            bridge.set_vmm_alloc_mode(False)
        bridge.set_capture_fatbins(False)

        st = get_session_triton_state()
        st.enabled = False
        st._session_token = 0
        _cpp.set_triton_session_token(0)
        triton_launches = int(st.launch_count)
        _cpp.set_triton_session_config(
            False,
            bool(st.custom_timing),
            int(self.cycle_budget),
            False,
            bool(self.write_only),
            bool(self.enable_sace),
        )
        cuda_launched = max(0, int(bridge.intercepted_launch_count()) - self._cuda_launches_t0)
        custom_launched = cuda_launched + triton_launches
        ctx_alive = (_cpp.check_cuda_context_health() == 0)

        ds_t1 = get_dispatch_stats()
        ds_delta = {
            k: max(0, int(ds_t1.get(k, 0)) - int(self._dispatch_stats_t0.get(k, 0)))
            for k in ds_t1
        }
        self.dispatch_stats = ds_delta

        self.result = FaultReport(
            fault_bitmap=bm,
            fault_count=int(end_rep.fault_count),
            first_fault_addr=int(end_rep.first_fault_addr),
            first_fault_pc_id=int(end_rep.first_fault_pc_id),
            context_alive=ctx_alive,
            fault_names=decode_fault_bitmap(bm),
            fault_detail=detail,
            triton_stats=list(st.stats_log),
            cuda_stats=cuda_stats,
            custom_kernels_launched=custom_launched,
            dispatch_stats=ds_delta,
        )
        return False


def benchmark_modelnew_two_stage(
    fn: Callable[..., Any],
    inputs: Sequence[Any],
    ref_tensors: Optional[Sequence[Any]] = None,
    warmup: int = 5,
    iters: int = 20,
    cycle_budget: int = DEFAULT_CYCLE_BUDGET,
) -> Tuple[FaultReport, float]:
    """Two-Stage Offline RL Contract for ModelNew: Stage 1 verifies under KG-Full; Stage 2 times uninstrumented."""
    ro = [t for t in inputs if isinstance(t, torch.Tensor) and t.is_cuda]
    with ModelNewSandboxSession(
        cycle_budget=cycle_budget,
        write_only=False,
        enable_sace=True,
        readonly_tensors=ro,
        ref_tensors=ref_tensors,
    ) as sess:
        _ = fn(*inputs)
        torch.cuda.synchronize()

    rep = sess.result
    if not rep.is_clean:
        return rep, -1.0

    bridge = get_hook_bridge()
    st = get_session_triton_state()
    prev_triton = st.enabled
    st.enabled = False
    _cpp.set_triton_session_config(
        False,
        bool(st.custom_timing),
        int(st.cycle_budget),
        False,
        bool(st.write_only),
        bool(st.enable_sace),
    )
    bridge.set_enabled(False)
    try:
        for _ in range(max(1, int(warmup))):
            _ = fn(*inputs)
        torch.cuda.synchronize()
        times: List[float] = []
        for _ in range(max(1, int(iters))):
            e0 = torch.cuda.Event(enable_timing=True)
            e1 = torch.cuda.Event(enable_timing=True)
            e0.record()
            _ = fn(*inputs)
            e1.record()
            torch.cuda.synchronize()
            times.append(float(e0.elapsed_time(e1)))
        times.sort()
        median_ms = times[len(times) // 2]
    finally:
        bridge.set_enabled(True)
        st.enabled = prev_triton
        _cpp.set_triton_session_config(
            bool(prev_triton),
            bool(st.custom_timing),
            int(st.cycle_budget),
            False,
            bool(st.write_only),
            bool(st.enable_sace),
        )
    return rep, median_ms
