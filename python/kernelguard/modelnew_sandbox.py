"""Unified Transparent Single-Context VMM + PTX Sandbox for Unmodified PyTorch ModelNew (load_inline & Triton)."""

import ctypes
import hashlib
import os
from pathlib import Path
from typing import Optional

import torch

from kernelguard import _kernelguard_cpp as _cpp
from kernelguard.telemetry import FaultReport, SessionAuditResult, decode_fault_bitmap
from kernelguard.triton_hook import (
    get_session_triton_state,
    install_triton_interceptor,
    sync_triton_jit_caches_for_mode,
)
from kernelguard.vmm_runtime import _DLPackAdapter, _TORCH_TO_DLPACK

_HOOK_LIB: Optional[ctypes.CDLL] = None
_ALLOC_INSTALLED = False
_LOAD_INLINE_HOOK_INSTALLED = False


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

    candidates = [
        pkg_dir / "libkernelguard_hook.so",
        Path(default_container_so),
    ]
    for cand in candidates:
        if cand.is_file():
            return str(cand)

    return explicit_path or env_path or default_container_so


def get_hook_lib(hook_so_path: Optional[str] = None) -> ctypes.CDLL:
    global _HOOK_LIB
    if _HOOK_LIB is not None:
        return _HOOK_LIB

    rtld_default = ctypes.CDLL(None)
    if hasattr(rtld_default, "kg_hook_begin_session"):
        lib = rtld_default
    else:
        so_path = find_hook_so_path(hook_so_path)
        lib = ctypes.CDLL(so_path, mode=ctypes.RTLD_GLOBAL)

    lib.kg_hook_set_enabled.argtypes = [ctypes.c_int]
    lib.kg_hook_is_enabled.argtypes = []
    lib.kg_hook_is_enabled.restype = ctypes.c_int
    lib.kg_hook_set_sace_enabled.argtypes = [ctypes.c_int]
    lib.kg_hook_set_allow_vprintf.argtypes = [ctypes.c_int]
    lib.kg_hook_set_allow_verified_cubin.argtypes = [ctypes.c_int]
    if hasattr(lib, "kg_hook_set_allow_verified_cubin_token"):
        lib.kg_hook_set_allow_verified_cubin_token.argtypes = [ctypes.c_int, ctypes.c_uint64]
        lib.kg_hook_set_allow_verified_cubin_token.restype = None
    lib.kg_hook_set_vmm_alloc_mode.argtypes = [ctypes.c_int]
    lib.kg_hook_set_slab_alloc_mode.argtypes = [ctypes.c_int, ctypes.c_size_t]
    lib.kg_hook_set_canary_alloc_mode.argtypes = [ctypes.c_int]
    lib.kg_hook_check_canaries.argtypes = [ctypes.POINTER(ctypes.c_uint32)]
    lib.kg_hook_check_canaries.restype = ctypes.c_uint32
    lib.kg_hook_clear_canaries.argtypes = []
    lib.kg_hook_set_capture_fatbins.argtypes = [ctypes.c_int]
    lib.kg_hook_begin_session.argtypes = [ctypes.c_uint64, ctypes.c_int, ctypes.c_int]
    if hasattr(lib, "kg_hook_begin_session_token"):
        lib.kg_hook_begin_session_token.argtypes = [ctypes.c_uint64, ctypes.c_int, ctypes.c_int]
        lib.kg_hook_begin_session_token.restype = ctypes.c_uint64
    lib.kg_hook_register_region.argtypes = [
        ctypes.c_uint64,
        ctypes.c_size_t,
        ctypes.c_uint32,
        ctypes.c_char_p,
        ctypes.c_int,
    ]
    lib.kg_hook_register_region.restype = ctypes.c_uint64
    if hasattr(lib, "kg_hook_register_region_token"):
        lib.kg_hook_register_region_token.argtypes = [
            ctypes.c_uint64,
            ctypes.c_size_t,
            ctypes.c_uint32,
            ctypes.c_char_p,
            ctypes.c_int,
            ctypes.c_uint64,
        ]
        lib.kg_hook_register_region_token.restype = ctypes.c_uint64
    lib.kg_hook_alloc_ref_copy.argtypes = [ctypes.c_uint64, ctypes.c_size_t, ctypes.c_char_p]
    lib.kg_hook_alloc_ref_copy.restype = ctypes.c_uint64
    if hasattr(lib, "kg_hook_alloc_ref_copy_token"):
        lib.kg_hook_alloc_ref_copy_token.argtypes = [
            ctypes.c_uint64,
            ctypes.c_size_t,
            ctypes.c_char_p,
            ctypes.c_uint64,
        ]
        lib.kg_hook_alloc_ref_copy_token.restype = ctypes.c_uint64
    if hasattr(lib, "kg_hook_is_hw_locked_ref"):
        lib.kg_hook_is_hw_locked_ref.argtypes = [ctypes.c_uint64]
        lib.kg_hook_is_hw_locked_ref.restype = ctypes.c_int
    if hasattr(lib, "kg_hook_is_dedicated_vmm_ptr"):
        lib.kg_hook_is_dedicated_vmm_ptr.argtypes = [ctypes.c_uint64]
        lib.kg_hook_is_dedicated_vmm_ptr.restype = ctypes.c_int
    lib.kg_hook_clear_regions.argtypes = []
    lib.kg_hook_prepare_triton_ctx.argtypes = [ctypes.c_uint32, ctypes.c_uint64]
    lib.kg_hook_prepare_triton_ctx.restype = ctypes.c_uint64
    lib.kg_hook_upload_triton_ctx.argtypes = [ctypes.c_void_p, ctypes.c_uint64]
    lib.kg_hook_upload_triton_ctx.restype = ctypes.c_uint64
    if hasattr(lib, "kg_hook_upload_triton_ctx_token"):
        lib.kg_hook_upload_triton_ctx_token.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.c_uint64,
        ]
        lib.kg_hook_upload_triton_ctx_token.restype = ctypes.c_uint64
    lib.kg_hook_get_regions_epoch.argtypes = []
    lib.kg_hook_get_regions_epoch.restype = ctypes.c_uint64
    lib.kg_hook_get_session_regions.argtypes = [
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_size_t,
    ]
    lib.kg_hook_get_session_regions.restype = ctypes.c_size_t
    lib.kg_hook_audit_triton_ctx.argtypes = [ctypes.c_uint64]
    lib.kg_hook_end_session.argtypes = [
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint32),
    ]
    lib.kg_hook_end_session.restype = ctypes.c_uint32
    if hasattr(lib, "kg_hook_end_session_token"):
        lib.kg_hook_end_session_token.argtypes = [
            ctypes.c_uint64,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint32),
        ]
        lib.kg_hook_end_session_token.restype = ctypes.c_uint32
    if hasattr(lib, "kg_hook_get_dispatch_stats"):
        lib.kg_hook_get_dispatch_stats.argtypes = [
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint64),
        ]
        lib.kg_hook_get_dispatch_stats.restype = None
    if hasattr(lib, "kg_hook_reset_dispatch_stats"):
        lib.kg_hook_reset_dispatch_stats.argtypes = []
        lib.kg_hook_reset_dispatch_stats.restype = None
    lib.kg_hook_get_last_fault_detail.argtypes = [ctypes.c_char_p, ctypes.c_size_t]
    lib.kg_hook_get_last_fault_detail.restype = ctypes.c_size_t
    lib.kg_hook_get_session_cuda_stats.argtypes = [
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint32),
    ]
    lib.kg_hook_get_rewritten_module_count.restype = ctypes.c_uint64
    lib.kg_hook_get_intercepted_launch_count.restype = ctypes.c_uint64
    lib.kg_hook_enable_kernel_timing.argtypes = [ctypes.c_int]
    lib.kg_hook_reset_kernel_timing.argtypes = []
    lib.kg_hook_get_kernel_time_ms.argtypes = [ctypes.POINTER(ctypes.c_uint32)]
    lib.kg_hook_get_kernel_time_ms.restype = ctypes.c_double
    lib.kg_vmm_pluggable_malloc.argtypes = [ctypes.c_size_t, ctypes.c_int, ctypes.c_void_p]
    lib.kg_vmm_pluggable_malloc.restype = ctypes.c_void_p
    lib.kg_vmm_pluggable_free.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_void_p]
    lib.kg_vmm_pluggable_free.restype = None

    _HOOK_LIB = lib
    return lib


def get_dispatch_stats() -> dict:
    """Return cumulative dynamic Fast/Watchdog/Checked dispatch counters & lazy fallback compile counts."""
    fast = 0
    watchdog = 0
    checked = 0
    precond_miss = 0

    if hasattr(_cpp, "get_cpp_dispatch_stats"):
        cd = _cpp.get_cpp_dispatch_stats()
        fast += int(cd.get("dispatch_fast_count", 0))
        watchdog += int(cd.get("dispatch_watchdog_count", 0))
        checked += int(cd.get("dispatch_checked_count", 0))
        precond_miss += int(cd.get("precondition_miss_count", 0))

    hook_lib = _HOOK_LIB
    if hook_lib is None:
        try:
            rtld = ctypes.CDLL(None)
            if hasattr(rtld, "kg_hook_get_dispatch_stats"):
                hook_lib = rtld
        except Exception:
            hook_lib = None
    if hook_lib is not None and hasattr(hook_lib, "kg_hook_get_dispatch_stats"):
        hf = ctypes.c_uint64(0)
        hw = ctypes.c_uint64(0)
        hc = ctypes.c_uint64(0)
        hm = ctypes.c_uint64(0)
        hook_lib.kg_hook_get_dispatch_stats(
            ctypes.byref(hf), ctypes.byref(hw), ctypes.byref(hc), ctypes.byref(hm)
        )
        fast += int(hf.value)
        watchdog += int(hw.value)
        checked += int(hc.value)
        precond_miss += int(hm.value)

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
    if hasattr(_cpp, "reset_cpp_dispatch_stats"):
        _cpp.reset_cpp_dispatch_stats()
    hook_lib = _HOOK_LIB
    if hook_lib is None:
        try:
            rtld = ctypes.CDLL(None)
            if hasattr(rtld, "kg_hook_reset_dispatch_stats"):
                hook_lib = rtld
        except Exception:
            hook_lib = None
    if hook_lib is not None and hasattr(hook_lib, "kg_hook_reset_dispatch_stats"):
        hook_lib.kg_hook_reset_dispatch_stats()
    st = get_session_triton_state()
    st.lazy_fast_compiles = 0
    st.lazy_wd_compiles = 0
    st.lazy_checked_compiles = 0


def enable_custom_kernel_timing(enabled: bool):
    st = get_session_triton_state()
    st.custom_timing = bool(enabled)
    if hasattr(_cpp, "set_triton_session_config"):
        _cpp.set_triton_session_config(
            bool(st.enabled), bool(enabled), int(st.cycle_budget), False,
            bool(st.write_only), bool(st.enable_sace),
        )
    get_hook_lib().kg_hook_enable_kernel_timing(1 if enabled else 0)


def reset_custom_kernel_timing():
    st = get_session_triton_state()
    st.timing_events.clear()
    if hasattr(_cpp, "reset_triton_timing"):
        _cpp.reset_triton_timing()
    get_hook_lib().kg_hook_reset_kernel_timing()


def consume_custom_kernel_time_ms() -> float:
    torch.cuda.synchronize()
    cnt = ctypes.c_uint32(0)
    cuda_ms = float(get_hook_lib().kg_hook_get_kernel_time_ms(ctypes.byref(cnt)))
    st = get_session_triton_state()
    triton_ms = 0.0
    if hasattr(_cpp, "consume_triton_timing_ms"):
        triton_ms += float(_cpp.consume_triton_timing_ms())
    for e0, e1 in st.timing_events:
        triton_ms += float(e0.elapsed_time(e1))
    st.timing_events.clear()
    return cuda_ms + triton_ms


def install_pluggable_vmm_allocator(hook_so_path: Optional[str] = None):
    """MUST be called BEFORE `torch.cuda.init()`! Routes PyTorch C++/Python allocations into VmmArena."""
    global _ALLOC_INSTALLED
    if _ALLOC_INSTALLED:
        return
    so_path = find_hook_so_path(hook_so_path)
    get_hook_lib(so_path)
    alloc = torch.cuda.memory.CUDAPluggableAllocator(
        so_path, "kg_vmm_pluggable_malloc", "kg_vmm_pluggable_free"
    )
    torch.cuda.memory.change_current_allocator(alloc)
    _ALLOC_INSTALLED = True


def set_vmm_alloc_mode(enabled: bool, enable_slab: bool = True, slab_max_bytes: int = 256 * 1024):
    lib = get_hook_lib()
    lib.kg_hook_set_slab_alloc_mode(1 if enable_slab else 0, int(slab_max_bytes))
    lib.kg_hook_set_vmm_alloc_mode(1 if enabled else 0)


def exec_file_backed(src_code: str, ns: dict, suffix: str = "_kg_mod.py") -> str:
    """Execute Python source backed by a real disk file so `@triton.jit` `inspect.getsourcelines` works."""
    import linecache
    import tempfile

    tf = tempfile.NamedTemporaryFile(mode="w", suffix=suffix, delete=False, encoding="utf-8")
    tf.write(src_code)
    tf.flush()
    tf.close()
    ns["__file__"] = tf.name
    linecache.checkcache(tf.name)
    exec(compile(src_code, tf.name, "exec"), ns)
    return tf.name


def install_inductor_and_dynamo_shims():
    """Install TorchInductor grid shim and unsafe `_reinterpret_tensor` view guard once per process."""
    try:
        import torch._inductor.runtime.triton_heuristics as _th

        if not hasattr(_th, "grid"):
            def _inductor_compat_grid(*numels):
                def _grid_fn(meta):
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

            def _safe_reinterpret_tensor(base, sizes, strides, offset_increments=0):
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


def _fetch_session_region_snapshot(lib: ctypes.CDLL) -> "_cpp.RegionSnapshot":
    cap = 64
    while True:
        bases = (ctypes.c_uint64 * cap)()
        sizes = (ctypes.c_uint64 * cap)()
        perms = (ctypes.c_uint32 * cap)()
        ids = (ctypes.c_uint32 * cap)()
        is_refs = (ctypes.c_uint32 * cap)()
        n = int(lib.kg_hook_get_session_regions(bases, sizes, perms, ids, is_refs, cap))
        if n <= cap:
            snap = _cpp.RegionSnapshot()
            entries = []
            for i in range(n):
                e = _cpp.RegionEntry()
                e.base = int(bases[i])
                e.size = int(sizes[i])
                e.perms = int(perms[i])
                e.id = int(ids[i])
                e.is_ref_ground_truth = bool(is_refs[i])
                entries.append(e)
            snap.regions = entries
            return snap
        cap = n


def _read_session_cuda_stats(lib: ctypes.CDLL) -> dict:
    tg = ctypes.c_uint32(0)
    ts = ctypes.c_uint32(0)
    ea = ctypes.c_uint32(0)
    es = ctypes.c_uint32(0)
    ec = ctypes.c_uint32(0)
    df = ctypes.c_uint32(0)
    ds = ctypes.c_uint32(0)
    bk = ctypes.c_uint32(0)
    bs = ctypes.c_uint32(0)
    li = ctypes.c_uint32(0)
    lib.kg_hook_get_session_cuda_stats(
        ctypes.byref(tg),
        ctypes.byref(ts),
        ctypes.byref(ea),
        ctypes.byref(es),
        ctypes.byref(ec),
        ctypes.byref(df),
        ctypes.byref(ds),
        ctypes.byref(bk),
        ctypes.byref(bs),
        ctypes.byref(li),
    )
    total_g = int(tg.value)
    total_s = int(ts.value)
    total_all = total_g + total_s
    elim_all = int(ea.value) + int(es.value) + int(ec.value)
    return {
        "total_global_mem_ops": total_g,
        "total_shared_mem_ops": total_s,
        "eliminated_static_affine": int(ea.value),
        "eliminated_static_shared": int(es.value),
        "eliminated_coalesced": int(ec.value),
        "dynamic_fast_checks": int(df.value),
        "dynamic_scan_checks": int(ds.value),
        "uniform_barriers_kept": int(bk.value),
        "soft_barriers_rewritten": int(bs.value),
        "instrumented_loop_backedges": int(li.value),
        "elimination_ratio": round(elim_all / total_all, 4) if total_all > 0 else 1.0,
    }


def install_load_inline_and_triton_hooks(compute_arch: Optional[str] = None):
    """Idempotently install `load_inline` fatbin capture and the unified Triton interceptor."""
    global _LOAD_INLINE_HOOK_INSTALLED
    lib = get_hook_lib()
    arch_num = compute_arch or _cpp.detect_compute_arch(0)

    install_inductor_and_dynamo_shims()

    if not _LOAD_INLINE_HOOK_INSTALLED:
        import torch.utils.cpp_extension as cpp_ext

        orig_load_inline = cpp_ext.load_inline
        orig_load = cpp_ext.load

        def hooked_load_inline(*args, **kwargs):
            # Support BOTH positional load_inline(name, cpp_sources, cuda_sources, ...) and keyword calls!
            args_list = list(args)
            cpp_src = args_list[1] if len(args_list) >= 2 else kwargs.get("cpp_sources", "")
            cu_src = args_list[2] if len(args_list) >= 3 else kwargs.get("cuda_sources", "")
            src_str = str(cu_src) + str(cpp_src)
            h = hashlib.md5(src_str.encode("utf-8", errors="ignore")).hexdigest()[:10]

            if len(args_list) >= 1:
                orig_name = str(args_list[0])
                args_list[0] = f"{orig_name}_{h}"
                kwargs.pop("name", None)
            else:
                orig_name = str(kwargs.get("name", "ext"))
                kwargs["name"] = f"{orig_name}_{h}"

            # Extra CUDA cflags: index 5 in load_inline(name, cpp, cuda, functions, extra_cflags, extra_cuda_cflags, ...)
            if len(args_list) >= 6:
                cflags = list(args_list[5] or [])
            else:
                cflags = list(kwargs.get("extra_cuda_cflags") or [])

            gencode = f"-gencode=arch=compute_{arch_num},code=compute_{arch_num}"
            if gencode not in cflags:
                cflags.extend([gencode, "-Xfatbin", "--compress=false"])
            # Dynamic cudart eliminates static cudart pthread_key_create exhaustion (~240 .so limit)
            if not any(str(f).startswith("-cudart") for f in cflags):
                cflags.append("-cudart=shared")

            if len(args_list) >= 6:
                args_list[5] = cflags
            else:
                kwargs["extra_cuda_cflags"] = cflags
            if len(args_list) < 10:
                kwargs.setdefault("verbose", False)

            lib.kg_hook_set_capture_fatbins(1)
            try:
                return orig_load_inline(*args_list, **kwargs)
            finally:
                lib.kg_hook_set_capture_fatbins(0)

        def hooked_load(*args, **kwargs):
            # Also intercept torch.utils.cpp_extension.load(name, sources, ...) so `.cu` files
            # retain embedded PTX and register fatbins under KernelGuard!
            args_list = list(args)
            # Signature: load(name, sources, extra_cflags=None, extra_cuda_cflags=None, ...)
            if len(args_list) >= 4:
                cflags = list(args_list[3] or [])
            else:
                cflags = list(kwargs.get("extra_cuda_cflags") or [])
            gencode = f"-gencode=arch=compute_{arch_num},code=compute_{arch_num}"
            if gencode not in cflags:
                cflags.extend([gencode, "-Xfatbin", "--compress=false"])
            if not any(str(f).startswith("-cudart") for f in cflags):
                cflags.append("-cudart=shared")
            if len(args_list) >= 4:
                args_list[3] = cflags
            else:
                kwargs["extra_cuda_cflags"] = cflags
            lib.kg_hook_set_capture_fatbins(1)
            try:
                return orig_load(*args_list, **kwargs)
            finally:
                lib.kg_hook_set_capture_fatbins(0)

        cpp_ext.load_inline = hooked_load_inline
        cpp_ext.load = hooked_load
        _LOAD_INLINE_HOOK_INSTALLED = True

    st = get_session_triton_state()
    st.is_hook_enabled_fn = lambda: bool(lib.kg_hook_is_enabled())
    st.prepare_ctx_fn = lambda smem, stream_h=0: int(lib.kg_hook_prepare_triton_ctx(int(smem), int(stream_h)))
    if hasattr(lib, "kg_hook_upload_triton_ctx_token"):
        st.upload_ctx_fn = (
            lambda ctx_bytes, stream_h=0: int(
                lib.kg_hook_upload_triton_ctx_token(ctx_bytes, int(stream_h), int(st._session_token))
            )
        )
    else:
        st.upload_ctx_fn = lambda ctx_bytes, stream_h=0: int(lib.kg_hook_upload_triton_ctx(ctx_bytes, int(stream_h)))
    st.get_regions_epoch_fn = lambda: int(lib.kg_hook_get_regions_epoch())
    st.get_session_regions_fn = lambda: _fetch_session_region_snapshot(lib)
    if hasattr(lib, "kg_hook_set_allow_verified_cubin_token"):
        st.set_allow_verified_cubin_fn = (
            lambda allow: lib.kg_hook_set_allow_verified_cubin_token(1 if allow else 0, int(st._session_token))
        )
    else:
        st.set_allow_verified_cubin_fn = lambda allow: lib.kg_hook_set_allow_verified_cubin(1 if allow else 0)
    st.audit_ctx_fn = lambda dctx: lib.kg_hook_audit_triton_ctx(int(dctx))
    install_triton_interceptor()


class ModelNewSandboxSession:
    """Context manager executing any unmodified ModelNew / Triton operator inside VmmArena + PTX SFI."""

    def __init__(
        self,
        cycle_budget: int = 20_000_000,
        write_only: bool = False,
        enable_sace: bool = True,
        manage_vmm_alloc: bool = True,
        enable_slab: bool = True,
        readonly_tensors: Optional[list] = None,
        ref_tensors: Optional[list] = None,
        rw_tensors: Optional[list] = None,
    ):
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
        self._dispatch_stats_t0: dict = {}
        self.dispatch_stats: dict = {}
        self.result: FaultReport = FaultReport()

    def __enter__(self) -> "ModelNewSandboxSession":
        lib = get_hook_lib()
        # Self-heal global hook enabled state in case a naked baseline run disabled it!
        lib.kg_hook_set_enabled(1)
        lib.kg_hook_set_slab_alloc_mode(1 if self.enable_slab else 0, 256 * 1024)
        self._cuda_launches_t0 = int(lib.kg_hook_get_intercepted_launch_count())
        self._dispatch_stats_t0 = get_dispatch_stats()

        st = get_session_triton_state()
        st.stats_log.clear()
        st.launch_count = 0
        st.enabled = True
        st.write_only = self.write_only
        st.enable_sace = self.enable_sace
        st.cycle_budget = self.cycle_budget
        st.cached_regions_epoch = -1
        st.cached_regions_snapshot = None
        # Isolate Triton in-memory JIT caches across KG-WO / KG-Full / SACE modes so a weaker
        # write-only CUBIN is never reused inside a KG-Full session!
        sync_triton_jit_caches_for_mode(("write_only" if self.write_only else "full", self.enable_sace))
        if hasattr(_cpp, "set_triton_session_config"):
            _cpp.set_triton_session_config(
                True, bool(st.custom_timing), int(self.cycle_budget), True,
                bool(self.write_only), bool(self.enable_sace),
            )

        if self.manage_vmm_alloc:
            lib.kg_hook_set_vmm_alloc_mode(1)
        if hasattr(lib, "kg_hook_begin_session_token"):
            self._session_token = int(
                lib.kg_hook_begin_session_token(
                    self.cycle_budget,
                    1 if self.write_only else 0,
                    1 if self.enable_sace else 0,
                )
            )
            st._session_token = self._session_token
            if hasattr(_cpp, "set_triton_session_token"):
                _cpp.set_triton_session_token(self._session_token)
        else:
            self._session_token = 0
            st._session_token = 0
            lib.kg_hook_begin_session(
                self.cycle_budget,
                1 if self.write_only else 0,
                1 if self.enable_sace else 0,
            )
        self._hw_ref_ptrs = []
        self._relocated_refs = []
        self._scrubbed_only_refs = []

        def _reg_region(ptr: int, nbytes: int, perms: int, name_b: bytes, is_ref: int) -> int:
            if hasattr(lib, "kg_hook_register_region_token"):
                return int(lib.kg_hook_register_region_token(ptr, nbytes, perms, name_b, is_ref, int(self._session_token)))
            return int(lib.kg_hook_register_region(ptr, nbytes, perms, name_b, is_ref))

        def _alloc_ref(ptr: int, nbytes: int, name_b: bytes) -> int:
            if hasattr(lib, "kg_hook_alloc_ref_copy_token"):
                return int(lib.kg_hook_alloc_ref_copy_token(ptr, nbytes, name_b, int(self._session_token)))
            return int(lib.kg_hook_alloc_ref_copy(ptr, nbytes, name_b))

        for idx, rt_t in enumerate(self.readonly_tensors):
            if isinstance(rt_t, torch.Tensor) and rt_t.is_cuda and rt_t.numel() > 0:
                _reg_region(
                    int(rt_t.data_ptr()),
                    int(rt_t.numel() * rt_t.element_size()),
                    int(_cpp.KG_PERM_READ),
                    f"ro_input_{idx}".encode("utf-8"),
                    0,
                )
        for idx, rf_t in enumerate(self.ref_tensors):
            if isinstance(rf_t, torch.Tensor) and rf_t.is_cuda and rf_t.numel() > 0:
                orig_ptr = int(rf_t.data_ptr())
                nbytes = int(rf_t.numel() * rf_t.element_size())
                # M1 fix (order): Dedicated Tier-2 (>256 KiB) VMM allocations lock in-place to
                # hardware PROT_NONE on kg_hook_register_region — zero GPU/CPU duplication!
                is_dedicated_tier2 = (
                    hasattr(lib, "kg_hook_is_dedicated_vmm_ptr")
                    and int(lib.kg_hook_is_dedicated_vmm_ptr(orig_ptr)) != 0
                )
                if is_dedicated_tier2:
                    _reg_region(
                        orig_ptr,
                        nbytes,
                        int(_cpp.KG_PERM_NONE),
                        f"ref_gt_{idx}".encode("utf-8"),
                        1,
                    )
                    continue

                # Small Tier-1 slab or non-VMM ref tensor: back up on CPU BEFORE registering
                # KG_PERM_NONE (so cuMemcpyDtoH is permitted) and BEFORE any zeroing!
                cpu_backup = rf_t.detach().cpu().clone()
                relocated_ok = False
                if rf_t.is_contiguous() and rf_t.dtype in _TORCH_TO_DLPACK:
                    hw_ptr = _alloc_ref(
                        orig_ptr, nbytes, f"ref_gt_hw_{idx}".encode("utf-8")
                    )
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
                            # M1 fix: Perform set_() BEFORE scrubbing old Tier-1 slab storage so
                            # a set_() exception (e.g. requires_grad leaf or inference tensor)
                            # never permanently zeroes rf_t.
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
                    # M1 fix: Non-contiguous, unlisted dtype (bool/complex/float8), or set_()-incapable
                    # Tier-1 ref tensor: scrub GPU bytes in-place and restore from CPU backup on exit
                    # so ground truth is never left readable in a Tier-1 RW slab.
                    try:
                        with torch.no_grad():
                            rf_t.detach().zero_()
                        torch.cuda.synchronize()
                        self._scrubbed_only_refs.append((rf_t, cpu_backup))
                    except Exception:
                        pass
                _reg_region(
                    orig_ptr,
                    nbytes,
                    int(_cpp.KG_PERM_NONE),
                    f"ref_gt_{idx}".encode("utf-8"),
                    1,
                )
        for idx, rw_t in enumerate(self.rw_tensors):
            if isinstance(rw_t, torch.Tensor) and rw_t.is_cuda and rw_t.numel() > 0:
                _reg_region(
                    int(rw_t.data_ptr()),
                    int(rw_t.numel() * rw_t.element_size()),
                    int(_cpp.KG_PERM_RW),
                    f"rw_out_{idx}".encode("utf-8"),
                    0,
                )
        return self

    def alloc_hw_locked_ref_copy(self, tensor: torch.Tensor, name: str = "ref_gt_vmm") -> int:
        """Copy a ground-truth tensor into a dedicated Tier-2 2 MiB VMM page and hardware-lock PROT_NONE."""
        if not isinstance(tensor, torch.Tensor) or not tensor.is_cuda or tensor.numel() == 0:
            return 0
        lib = get_hook_lib()
        if hasattr(lib, "kg_hook_alloc_ref_copy_token"):
            ptr = int(
                lib.kg_hook_alloc_ref_copy_token(
                    int(tensor.data_ptr()),
                    int(tensor.numel() * tensor.element_size()),
                    name.encode("utf-8"),
                    int(self._session_token),
                )
            )
        else:
            ptr = int(
                lib.kg_hook_alloc_ref_copy(
                    int(tensor.data_ptr()),
                    int(tensor.numel() * tensor.element_size()),
                    name.encode("utf-8"),
                )
            )
        if ptr != 0:
            self._hw_ref_ptrs.append(ptr)
        return ptr

    def __exit__(self, exc_type, exc_val, exc_tb):
        lib = get_hook_lib()
        # Detach relocated ref_tensor views BEFORE kg_hook_end_session frees Tier-2 HW-locked pages,
        # then restore their scrubbed Tier-1 storage contents AFTER session teardown.
        relocated = list(getattr(self, "_relocated_refs", []))
        for rf_t, orig_storage, orig_offset, orig_size, orig_stride, _dl_view, _cpu_backup in relocated:
            try:
                with torch.no_grad():
                    rf_t.set_(orig_storage, orig_offset, orig_size, orig_stride)
            except Exception:
                pass
        self._relocated_refs = []

        scrubbed_only = list(getattr(self, "_scrubbed_only_refs", []))
        self._scrubbed_only_refs = []
        fc = ctypes.c_uint32(0)
        fa = ctypes.c_uint64(0)
        fp = ctypes.c_uint32(0)
        if self._session_token != 0 and hasattr(lib, "kg_hook_end_session_token"):
            bm = int(
                lib.kg_hook_end_session_token(
                    self._session_token, ctypes.byref(fc), ctypes.byref(fa), ctypes.byref(fp)
                )
            )
        else:
            bm = int(lib.kg_hook_end_session(ctypes.byref(fc), ctypes.byref(fa), ctypes.byref(fp)))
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
        cuda_stats = _read_session_cuda_stats(lib)
        detail = ""
        if bm != 0:
            dbuf = ctypes.create_string_buffer(512)
            lib.kg_hook_get_last_fault_detail(dbuf, 512)
            detail = dbuf.value.decode("utf-8", errors="ignore")
        if self.manage_vmm_alloc:
            lib.kg_hook_set_vmm_alloc_mode(0)

        st = get_session_triton_state()
        st.enabled = False
        st._session_token = 0
        if hasattr(_cpp, "set_triton_session_token"):
            _cpp.set_triton_session_token(0)
        triton_launches = int(st.launch_count)
        if hasattr(_cpp, "set_triton_session_config"):
            _cpp.set_triton_session_config(
                False, bool(st.custom_timing), int(self.cycle_budget), False,
                bool(self.write_only), bool(self.enable_sace),
            )
        cuda_launched = max(0, int(lib.kg_hook_get_intercepted_launch_count()) - self._cuda_launches_t0)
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
            fault_count=int(fc.value),
            first_fault_addr=int(fa.value),
            first_fault_pc_id=int(fp.value),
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
    fn,
    inputs: list,
    ref_tensors: Optional[list] = None,
    warmup: int = 5,
    iters: int = 20,
    cycle_budget: int = 50_000_000,
):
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

    lib = get_hook_lib()
    st = get_session_triton_state()
    prev_triton = st.enabled
    st.enabled = False
    if hasattr(_cpp, "set_triton_session_config"):
        _cpp.set_triton_session_config(
            False, bool(st.custom_timing), int(st.cycle_budget), False,
            bool(st.write_only), bool(st.enable_sace),
        )
    lib.kg_hook_set_enabled(0)
    try:
        for _ in range(max(1, int(warmup))):
            _ = fn(*inputs)
        torch.cuda.synchronize()
        times = []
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
        lib.kg_hook_set_enabled(1)
        st.enabled = prev_triton
        if hasattr(_cpp, "set_triton_session_config"):
            _cpp.set_triton_session_config(
                bool(prev_triton), bool(st.custom_timing), int(st.cycle_budget), False,
                bool(st.write_only), bool(st.enable_sace),
            )
    return rep, median_ms
