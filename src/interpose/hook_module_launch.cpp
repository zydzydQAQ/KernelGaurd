#include "hook_internal.hpp"

#include <fstream>

namespace kernelguard::interpose {

namespace {

using CudartLaunchFnT = int (*)(const void*, dim3, dim3, void**, size_t, void*);

struct DriverParamBankLayout {
    size_t orig_bank_size = 0;
    size_t ctx_offset = 0;
    std::vector<size_t> param_offsets;
};

int invoke_real_cudart_with_timing(CudartLaunchFnT real_fn,
                                   const void* func,
                                   dim3 gridDim,
                                   dim3 blockDim,
                                   void** args,
                                   size_t sharedMem,
                                   void* stream) {
    if (!real_fn) return 1;
    auto& rt = SandboxRuntime::instance();
    if (rt.should_time_custom_func(func)) {
        uint64_t ev0 = rt.driver().event_create();
        uint64_t ev1 = rt.driver().event_create();
        rt.driver().event_record(ev0, stream);
        int rc = real_fn(func, gridDim, blockDim, args, sharedMem, stream);
        rt.driver().event_record(ev1, stream);
        rt.record_timed_event_pair(ev0, ev1);
        return rc;
    }
    return real_fn(func, gridDim, blockDim, args, sharedMem, stream);
}

// Unified helper deduplicating all 8 CUDART kernel launch shims
template <typename FallbackFn>
int dispatch_cudart_launch_shim(const void* func,
                                const LaunchDims* dims,
                                void** args,
                                void* stream,
                                bool record_stream,
                                FallbackFn&& fallback) {
    auto& rt = SandboxRuntime::instance();
    if (record_stream) {
        rt.record_observed_stream(stream);
    }
    const bool is_trusted = !rt.is_tracked_cudart_func(func);
    if (!rt.check_session_launch_budget(is_trusted)) return 9;
    if (dims != nullptr) {
        bool handled = false;
        int rc = rt.dispatch_cudart_launch(func, *dims, args, stream, handled);
        if (handled) return rc;
    }
    return fallback();
}

bool read_file_bytes(const char* fname, std::vector<uint8_t>& out) {
    if (!fname) return false;
    std::ifstream ifs(fname, std::ios::binary | std::ios::ate);
    if (!ifs.is_open()) return false;
    std::streamsize sz = ifs.tellg();
    if (sz <= 0 || sz > (256LL << 20)) return false;
    ifs.seekg(0, std::ios::beg);
    out.resize(static_cast<size_t>(sz) + 1, 0);
    if (!ifs.read(reinterpret_cast<char*>(out.data()), sz)) return false;
    return true;
}

bool extract_any_ptx_from_image(const void* image, std::string& out_ptx) {
    if (!image) return false;
    if (kernelguard::looks_like_ptx_image(image, out_ptx)) return true;
    if (kernelguard::extract_ptx_from_fatbin(image, out_ptx)) return true;
    return false;
}

// Unified helper deduplicating cuModuleLoadData[Ex], cuModuleLoadFatBinary, cuModuleLoad, and cuLibraryLoadData
template <typename HandleT, typename LoadRewrittenFn, typename LoadRawFn>
CUresult load_and_rewrite_driver_module(HandleT* out_handle,
                                        const std::string* extracted_ptx,
                                        void* caller_ra,
                                        const char* reject_msg,
                                        LoadRewrittenFn&& load_rewritten,
                                        LoadRawFn&& load_raw) {
    auto& rt = SandboxRuntime::instance();
    if (rt.is_enabled()) {
        if (extracted_ptx != nullptr) {
            RewriteConfig rcfg;
            rcfg.analysis.enable_sace = rt.sace_enabled();
            rcfg.analysis.write_only_sfi = (rt.session_active() && rt.session_write_only());
            rcfg.abi_mode = kernelguard::CtxAbiMode::ExtraParam;
            rcfg.enable_dual_entry_dispatch = false;
            rcfg.allow_vprintf = rt.allow_vprintf();
            auto rr = kernelguard::rewrite_ptx(*extracted_ptx, rcfg);
            if (!rr.success) {
                rt.record_session_fault(KG_FAULT_UNSAFE_PTX, 0, rr.error_msg);
                return CUDA_ERROR_INVALID_PTX; // Fail-Closed: never fall through to native
            }
            CUresult r = load_rewritten(rr.rewritten_ptx.c_str());
            if (r == CUDA_SUCCESS && out_handle && *out_handle && !rr.entry_names.empty()) {
                rt.record_driver_rewritten_module(
                    reinterpret_cast<uint64_t>(*out_handle), rr, rcfg.analysis.write_only_sfi);
            }
            return r;
        } else if (rt.session_active() && t_allow_verified_cubin == 0 &&
                   !is_trusted_system_cuda_caller(caller_ra)) {
            rt.record_session_fault(KG_FAULT_UNSAFE_PTX, 0, reject_msg);
            return CUDA_ERROR_INVALID_IMAGE;
        }
    }
    CUresult r = load_raw();
    if (r == CUDA_SUCCESS && out_handle && *out_handle) {
        if (is_trusted_system_cuda_caller(caller_ra)) {
            rt.record_trusted_driver_module(
                reinterpret_cast<uint64_t>(*out_handle), SandboxRuntime::kDriverTrustFull);
        } else if (t_allow_verified_cubin > 0) {
            const uint8_t trust_mode = (rt.session_active() && rt.session_write_only())
                                           ? SandboxRuntime::kDriverTrustWriteOnly
                                           : SandboxRuntime::kDriverTrustFull;
            rt.record_trusted_driver_module(reinterpret_cast<uint64_t>(*out_handle), trust_mode);
        }
    }
    return r;
}

bool parse_cu_launch_extra(void** extra, const void*& out_buf, size_t& out_size) {
    out_buf = nullptr;
    out_size = 0;
    if (!extra) return false;
    bool has_ptr = false;
    bool has_sz = false;
    for (size_t i = 0; i < 64; ) {
        void* key = extra[i];
        if (key == CU_LAUNCH_PARAM_END) break;
        if (key == CU_LAUNCH_PARAM_BUFFER_POINTER) {
            out_buf = extra[i + 1];
            has_ptr = true;
            i += 2;
        } else if (key == CU_LAUNCH_PARAM_BUFFER_SIZE) {
            size_t* sp = reinterpret_cast<size_t*>(extra[i + 1]);
            if (!sp) return false;
            out_size = *sp;
            has_sz = true;
            i += 2;
        } else {
            return false; // Unknown / malformed extra key -> Fail-Closed
        }
    }
    return has_ptr && has_sz && (out_size == 0 || out_buf != nullptr);
}

DriverParamBankLayout compute_driver_param_bank_layout(uint64_t fn_handle,
                                                       const SandboxRuntime::DriverFuncMeta& meta) {
    DriverParamBankLayout layout;
    layout.param_offsets.resize(meta.params.size(), 0);

    using GetFuncParamInfoFn = CUresult (*)(CUfunction, size_t, size_t*, size_t*);
    using GetKernelParamInfoFn = CUresult (*)(CUkernel, size_t, size_t*, size_t*);
    static GetFuncParamInfoFn get_func_param_info = resolve_next<GetFuncParamInfoFn>("cuFuncGetParamInfo");
    static GetKernelParamInfoFn get_kernel_param_info = resolve_next<GetKernelParamInfoFn>("cuKernelGetParamInfo");
    auto try_query_driver_abi = [&](auto query_fn, auto handle_typed) -> bool {
        if (!query_fn || fn_handle == 0) return false;
        size_t drv_ctx_off = 0, drv_ctx_sz = 0;
        if (query_fn(handle_typed, meta.orig_param_count, &drv_ctx_off, &drv_ctx_sz) != CUDA_SUCCESS ||
            drv_ctx_sz != sizeof(uint64_t)) {
            return false;
        }
        size_t max_end = 0;
        for (size_t i = 0; i < meta.params.size(); ++i) {
            size_t poff = 0, psz = 0;
            if (query_fn(handle_typed, i, &poff, &psz) != CUDA_SUCCESS) {
                return false;
            }
            layout.param_offsets[i] = poff;
            if (poff + psz > max_end) max_end = poff + psz;
        }
        if (max_end <= drv_ctx_off) {
            layout.orig_bank_size = max_end;
            layout.ctx_offset = drv_ctx_off;
            return true;
        }
        return false;
    };
    if (try_query_driver_abi(get_func_param_info, reinterpret_cast<CUfunction>(fn_handle)) ||
        try_query_driver_abi(get_kernel_param_info, reinterpret_cast<CUkernel>(fn_handle))) {
        return layout;
    }

    size_t off = 0;
    for (size_t i = 0; i < meta.params.size(); ++i) {
        size_t sz = std::max<size_t>(1u, meta.params[i].byte_size);
        size_t al = std::max<size_t>(1u, meta.params[i].align);
        off = ((off + al - 1u) / al) * al;
        layout.param_offsets[i] = off;
        off += sz;
    }
    layout.orig_bank_size = off;
    layout.ctx_offset = (off + 7u) & ~7u;
    return layout;
}

std::vector<uint64_t> extract_driver_param_ptrs(const SandboxRuntime::DriverFuncMeta& meta,
                                                const DriverParamBankLayout& layout,
                                                void** kernelParams,
                                                const void* extra_buf,
                                                size_t extra_size) {
    std::vector<uint64_t> ptrs(meta.params.size(), 0ULL);
    if (kernelParams != nullptr) {
        for (size_t i = 0; i < meta.params.size(); ++i) {
            if (meta.params[i].is_pointer && kernelParams[i] != nullptr) {
                uint64_t v = 0;
                std::memcpy(&v, kernelParams[i], sizeof(uint64_t));
                ptrs[i] = v;
            }
        }
    } else if (extra_buf != nullptr && extra_size > 0) {
        const uint8_t* base = reinterpret_cast<const uint8_t*>(extra_buf);
        for (size_t i = 0; i < meta.params.size() && i < layout.param_offsets.size(); ++i) {
            size_t sz = std::max<size_t>(1u, meta.params[i].byte_size);
            size_t off = layout.param_offsets[i];
            if (off + sz > extra_size) break;
            if (meta.params[i].is_pointer && sz == sizeof(uint64_t)) {
                uint64_t v = 0;
                std::memcpy(&v, base + off, sizeof(uint64_t));
                ptrs[i] = v;
            }
        }
    }
    return ptrs;
}

CUresult dispatch_cu_launch_common(CUresult (*real_fn)(CUfunction, unsigned int, unsigned int, unsigned int,
                                                       unsigned int, unsigned int, unsigned int, unsigned int,
                                                       CUstream, void**, void**),
                                   CUfunction f,
                                   unsigned int gridDimX, unsigned int gridDimY, unsigned int gridDimZ,
                                   unsigned int blockDimX, unsigned int blockDimY, unsigned int blockDimZ,
                                   unsigned int sharedMemBytes,
                                   CUstream hStream,
                                   void** kernelParams,
                                   void** extra,
                                   void* caller_ra) {
    auto& rt = SandboxRuntime::instance();
    rt.record_observed_stream(reinterpret_cast<void*>(hStream));
    if (rt.is_session_circuit_broken()) return CUDA_ERROR_INVALID_VALUE;

    const uint64_t fn_key = reinterpret_cast<uint64_t>(f);
    size_t dummy_pcount = 0;
    const bool is_rewritten_drv = rt.lookup_driver_function_param_count(fn_key, dummy_pcount);
    const bool is_trusted =
        !is_rewritten_drv &&
        (rt.is_trusted_driver_function(fn_key) || is_trusted_system_cuda_caller(caller_ra));
    if (!rt.check_session_launch_budget(is_trusted)) return CUDA_ERROR_INVALID_VALUE;

    PatchedDriverLaunchArgs patched;
    CUresult prep_rc = build_patched_driver_launch(
        fn_key, sharedMemBytes, hStream, kernelParams, extra, patched);
    if (prep_rc != CUDA_SUCCESS) return prep_rc;

    if (patched.patched) {
        rt.note_intercepted_launch();
        const bool is_cap = rt.driver().is_stream_capturing(reinterpret_cast<void*>(hStream));
        CUresult r = real_fn(f, gridDimX, gridDimY, gridDimZ,
                             blockDimX, blockDimY, blockDimZ,
                             sharedMemBytes, hStream,
                             patched.use_extra ? nullptr : patched.params_vec.data(),
                             patched.use_extra ? patched.extra_arr : extra);
        if (r == CUDA_SUCCESS && patched.need_audit && !is_cap) {
            rt.audit_triton_ctx(patched.eff_ctx, reinterpret_cast<uint64_t>(hStream));
        }
        return r;
    }
    if (rt.is_enabled() &&
        !rt.is_trusted_driver_function(fn_key) &&
        !is_trusted_system_cuda_caller(caller_ra)) {
        if (rt.session_active()) {
            rt.record_session_fault(
                KG_FAULT_UNSAFE_PTX, 0,
                "Fail-Closed: untracked non-trusted kernel blocked in cuLaunchKernel during active session");
            return CUDA_ERROR_INVALID_VALUE;
        }
        const uint64_t cap_id = rt.driver().stream_capture_id(reinterpret_cast<void*>(hStream));
        if (cap_id != 0) rt.mark_stream_capture_untrusted(cap_id);
    }
    return real_fn(f, gridDimX, gridDimY, gridDimZ,
                   blockDimX, blockDimY, blockDimZ,
                   sharedMemBytes, hStream, kernelParams, extra);
}

CUresult dispatch_cu_coop_launch_common(CUresult (*real_fn)(CUfunction, unsigned int, unsigned int, unsigned int,
                                                            unsigned int, unsigned int, unsigned int, unsigned int,
                                                            CUstream, void**),
                                        CUfunction f,
                                        unsigned int gridDimX, unsigned int gridDimY, unsigned int gridDimZ,
                                        unsigned int blockDimX, unsigned int blockDimY, unsigned int blockDimZ,
                                        unsigned int sharedMemBytes,
                                        CUstream hStream,
                                        void** kernelParams,
                                        void* caller_ra) {
    auto& rt = SandboxRuntime::instance();
    rt.record_observed_stream(reinterpret_cast<void*>(hStream));
    if (rt.is_session_circuit_broken()) return CUDA_ERROR_INVALID_VALUE;

    const uint64_t fn_key = reinterpret_cast<uint64_t>(f);
    size_t dummy_pcount = 0;
    const bool is_rewritten_drv = rt.lookup_driver_function_param_count(fn_key, dummy_pcount);
    const bool is_trusted =
        !is_rewritten_drv &&
        (rt.is_trusted_driver_function(fn_key) || is_trusted_system_cuda_caller(caller_ra));
    if (!rt.check_session_launch_budget(is_trusted)) return CUDA_ERROR_INVALID_VALUE;

    PatchedDriverLaunchArgs patched;
    CUresult prep_rc = build_patched_driver_launch(
        fn_key, sharedMemBytes, hStream, kernelParams, nullptr, patched);
    if (prep_rc != CUDA_SUCCESS) return prep_rc;

    if (patched.patched) {
        rt.note_intercepted_launch();
        const bool is_cap = rt.driver().is_stream_capturing(reinterpret_cast<void*>(hStream));
        CUresult r = real_fn(f, gridDimX, gridDimY, gridDimZ,
                             blockDimX, blockDimY, blockDimZ,
                             sharedMemBytes, hStream, patched.params_vec.data());
        if (r == CUDA_SUCCESS && patched.need_audit && !is_cap) {
            rt.audit_triton_ctx(patched.eff_ctx, reinterpret_cast<uint64_t>(hStream));
        }
        return r;
    }
    if (rt.is_enabled() &&
        !rt.is_trusted_driver_function(fn_key) &&
        !is_trusted_system_cuda_caller(caller_ra)) {
        if (rt.session_active()) {
            rt.record_session_fault(
                KG_FAULT_UNSAFE_PTX, 0,
                "Fail-Closed: untracked non-trusted kernel blocked in cuLaunchCooperativeKernel during active session");
            return CUDA_ERROR_INVALID_VALUE;
        }
        const uint64_t cap_id = rt.driver().stream_capture_id(reinterpret_cast<void*>(hStream));
        if (cap_id != 0) rt.mark_stream_capture_untrusted(cap_id);
    }
    return real_fn(f, gridDimX, gridDimY, gridDimZ,
                   blockDimX, blockDimY, blockDimZ,
                   sharedMemBytes, hStream, kernelParams);
}

#if defined(CUDA_VERSION) && CUDA_VERSION >= 11080
CUresult dispatch_cu_launch_ex_common(CUresult (*real_fn)(const CUlaunchConfig*, CUfunction, void**, void**),
                                      const CUlaunchConfig* config,
                                      CUfunction f,
                                      void** kernelParams,
                                      void** extra,
                                      void* caller_ra) {
    auto& rt = SandboxRuntime::instance();
    if (rt.is_session_circuit_broken()) return CUDA_ERROR_INVALID_VALUE;

    unsigned int smem = config ? config->sharedMemBytes : 0u;
    CUstream stream = config ? config->hStream : nullptr;
    rt.record_observed_stream(reinterpret_cast<void*>(stream));
    const uint64_t fn_key = reinterpret_cast<uint64_t>(f);
    size_t dummy_pcount = 0;
    const bool is_rewritten_drv = rt.lookup_driver_function_param_count(fn_key, dummy_pcount);
    const bool is_trusted =
        !is_rewritten_drv &&
        (rt.is_trusted_driver_function(fn_key) || is_trusted_system_cuda_caller(caller_ra));
    if (!rt.check_session_launch_budget(is_trusted)) return CUDA_ERROR_INVALID_VALUE;

    PatchedDriverLaunchArgs patched;
    CUresult prep_rc = build_patched_driver_launch(
        fn_key, smem, stream, kernelParams, extra, patched);
    if (prep_rc != CUDA_SUCCESS) return prep_rc;

    if (patched.patched) {
        rt.note_intercepted_launch();
        const bool is_cap = rt.driver().is_stream_capturing(reinterpret_cast<void*>(stream));
        CUresult r = real_fn(config, f,
                             patched.use_extra ? nullptr : patched.params_vec.data(),
                             patched.use_extra ? patched.extra_arr : extra);
        if (r == CUDA_SUCCESS && patched.need_audit && !is_cap) {
            rt.audit_triton_ctx(patched.eff_ctx, reinterpret_cast<uint64_t>(stream));
        }
        return r;
    }
    if (rt.is_enabled() &&
        !rt.is_trusted_driver_function(fn_key) &&
        !is_trusted_system_cuda_caller(caller_ra)) {
        if (rt.session_active()) {
            rt.record_session_fault(
                KG_FAULT_UNSAFE_PTX, 0,
                "Fail-Closed: untracked non-trusted kernel blocked in cuLaunchKernelEx during active session");
            return CUDA_ERROR_INVALID_VALUE;
        }
        const uint64_t cap_id = rt.driver().stream_capture_id(reinterpret_cast<void*>(stream));
        if (cap_id != 0) rt.mark_stream_capture_untrusted(cap_id);
    }
    return real_fn(config, f, kernelParams, extra);
}
#endif

} // namespace

CUresult build_patched_driver_launch(uint64_t fn_handle,
                                     unsigned int sharedMemBytes,
                                     CUstream hStream,
                                     void** kernelParams,
                                     void** extra,
                                     PatchedDriverLaunchArgs& out,
                                     bool for_explicit_graph) {
    auto& rt = SandboxRuntime::instance();
    if (!rt.is_enabled()) return CUDA_SUCCESS;

    SandboxRuntime::DriverFuncMeta meta;
    if (!rt.lookup_driver_function_meta(fn_handle, meta)) {
        return CUDA_SUCCESS; // Untracked (native / system) function
    }
    if (meta.write_only && rt.session_active() && !rt.session_write_only()) {
        rt.record_session_fault(KG_FAULT_UNSAFE_PTX, 0,
                                "Fail-Closed: write_only rewritten driver kernel blocked during KG-Full session");
        return CUDA_ERROR_INVALID_VALUE;
    }

    const void* orig_extra_buf = nullptr;
    size_t orig_extra_sz = 0;
    const bool launching_via_extra = (kernelParams == nullptr && extra != nullptr);
    DriverParamBankLayout layout;
    if (launching_via_extra) {
        layout = compute_driver_param_bank_layout(fn_handle, meta);
        if (!parse_cu_launch_extra(extra, orig_extra_buf, orig_extra_sz) ||
            orig_extra_sz < layout.orig_bank_size ||
            orig_extra_sz > layout.ctx_offset) {
            rt.record_session_fault(KG_FAULT_UNSAFE_PTX, 0,
                                    "Fail-Closed: malformed or over-allocated CU_LAUNCH_PARAM extra buffer rejected");
            return CUDA_ERROR_INVALID_VALUE;
        }
    }

    std::vector<uint64_t> param_ptrs =
        extract_driver_param_ptrs(meta, layout, kernelParams, orig_extra_buf, orig_extra_sz);

    uint64_t active_ctx = SandboxRuntime::get_thread_active_ctx();
    if (active_ctx != 0 && !for_explicit_graph) {
        out.eff_ctx = active_ctx;
        out.need_audit = false;
        out.owned_by_graph = false;
        rt.refresh_active_ctx_launch_fields(
            active_ctx, sharedMemBytes, param_ptrs, rt.session_active(),
            reinterpret_cast<void*>(hStream), meta.entry_static_smem_bytes);
    } else if (rt.session_active()) {
        out.eff_ctx = rt.prepare_driver_launch_ctx(
            sharedMemBytes, param_ptrs, reinterpret_cast<void*>(hStream),
            meta.entry_static_smem_bytes, for_explicit_graph);
        out.need_audit = (!for_explicit_graph) && (out.eff_ctx != 0);
        out.owned_by_graph = for_explicit_graph && (out.eff_ctx != 0);
    } else {
        return CUDA_ERROR_INVALID_VALUE;
    }
    out.smem_bytes = sharedMemBytes;
    out.entry_static_smem_bytes = meta.entry_static_smem_bytes;
    out.param_ptrs = std::move(param_ptrs);

    if (launching_via_extra) {
        out.extra_buf.assign(layout.ctx_offset + sizeof(uint64_t), 0);
        if (layout.orig_bank_size > 0 && orig_extra_buf != nullptr) {
            std::memcpy(out.extra_buf.data(), orig_extra_buf, layout.orig_bank_size);
        }
        std::memcpy(out.extra_buf.data() + layout.ctx_offset, &out.eff_ctx, sizeof(uint64_t));
        out.extra_buf_size = out.extra_buf.size();
        out.extra_arr[0] = CU_LAUNCH_PARAM_BUFFER_POINTER;
        out.extra_arr[1] = out.extra_buf.data();
        out.extra_arr[2] = CU_LAUNCH_PARAM_BUFFER_SIZE;
        out.extra_arr[3] = &out.extra_buf_size;
        out.extra_arr[4] = CU_LAUNCH_PARAM_END;
        out.use_extra = true;
    } else {
        out.params_vec.resize(meta.orig_param_count + 1, nullptr);
        if (kernelParams != nullptr) {
            for (size_t i = 0; i < meta.orig_param_count; ++i) {
                out.params_vec[i] = kernelParams[i];
            }
        }
        out.params_vec[meta.orig_param_count] = &out.eff_ctx;
        out.use_extra = false;
    }
    out.patched = true;
    return CUDA_SUCCESS;
}

} // namespace kernelguard::interpose

using namespace kernelguard::interpose;
using kernelguard::KG_FAULT_UNSAFE_PTX;
using kernelguard::LaunchDims;
using kernelguard::SandboxRuntime;

extern "C" {

// ============================================================================
// CUDA Runtime Fatbin Registration & Deduplicated Launch Interceptors
// ============================================================================
KG_HOOK_EXPORT void** __cudaRegisterFatBinary(void* fatCubin) {
    using FnT = void** (*)(void*);
    static FnT real_fn = resolve_next<FnT>("__cudaRegisterFatBinary");
    void** handle = real_fn ? real_fn(fatCubin) : reinterpret_cast<void**>(fatCubin);
    if (handle) {
        SandboxRuntime::instance().register_fatbin(handle, fatCubin);
    }
    return handle;
}

KG_HOOK_EXPORT void __cudaUnregisterFatBinary(void** fatCubinHandle) {
    SandboxRuntime::instance().unregister_fatbin(fatCubinHandle);
    using FnT = void (*)(void**);
    static FnT real_fn = resolve_next<FnT>("__cudaUnregisterFatBinary");
    if (real_fn) {
        real_fn(fatCubinHandle);
    }
}

KG_HOOK_EXPORT void __cudaRegisterFunction(void** fatCubinHandle,
                                           const char* hostFun,
                                           char* deviceFun,
                                           const char* deviceName,
                                           int thread_limit,
                                           void* tid,
                                           void* bid,
                                           void* bDim,
                                           void* gDim,
                                           int* wSize) {
    using FnT = void (*)(void**, const char*, char*, const char*, int, void*, void*, void*, void*, int*);
    static FnT real_fn = resolve_next<FnT>("__cudaRegisterFunction");
    if (real_fn) {
        real_fn(fatCubinHandle, hostFun, deviceFun, deviceName, thread_limit, tid, bid, bDim, gDim, wSize);
    }
    std::string dname = deviceName ? deviceName : (deviceFun ? deviceFun : "");
    SandboxRuntime::instance().register_host_function(fatCubinHandle, hostFun, dname);
}

KG_HOOK_EXPORT int __cudaGetKernel(void** kernelOut, const void* hostFun) {
    using FnT = int (*)(void**, const void*);
    static FnT real_fn = resolve_next<FnT>("__cudaGetKernel");
    int rc = real_fn ? real_fn(kernelOut, hostFun) : 1;
    if (rc == 0 && kernelOut && *kernelOut && hostFun) {
        SandboxRuntime::instance().alias_kernel_handle(*kernelOut, hostFun);
    }
    return rc;
}

KG_HOOK_EXPORT int cudaLaunchKernel(const void* func, dim3 gridDim, dim3 blockDim, void** args, size_t sharedMem, void* stream) {
    static CudartLaunchFnT real_fn = resolve_next<CudartLaunchFnT>("cudaLaunchKernel");
    const LaunchDims dims = to_launch_dims(gridDim, blockDim, sharedMem);
    return dispatch_cudart_launch_shim(func, &dims, args, stream, true, [&]() {
        return invoke_real_cudart_with_timing(real_fn, func, gridDim, blockDim, args, sharedMem, stream);
    });
}

KG_HOOK_EXPORT int cudaLaunchKernel_ptsz(const void* func, dim3 gridDim, dim3 blockDim, void** args, size_t sharedMem, void* stream) {
    static CudartLaunchFnT real_fn = resolve_next<CudartLaunchFnT>("cudaLaunchKernel_ptsz");
    const LaunchDims dims = to_launch_dims(gridDim, blockDim, sharedMem);
    return dispatch_cudart_launch_shim(func, &dims, args, stream, true, [&]() {
        return invoke_real_cudart_with_timing(real_fn, func, gridDim, blockDim, args, sharedMem, stream);
    });
}

KG_HOOK_EXPORT int __cudaLaunchKernel(const void* kernel, dim3 gridDim, dim3 blockDim, void** args, size_t sharedMem, void* stream) {
    static CudartLaunchFnT real_fn = resolve_next<CudartLaunchFnT>("__cudaLaunchKernel");
    const LaunchDims dims = to_launch_dims(gridDim, blockDim, sharedMem);
    return dispatch_cudart_launch_shim(kernel, &dims, args, stream, true, [&]() {
        return invoke_real_cudart_with_timing(real_fn, kernel, gridDim, blockDim, args, sharedMem, stream);
    });
}

KG_HOOK_EXPORT int __cudaLaunchKernel_ptsz(const void* kernel, dim3 gridDim, dim3 blockDim, void** args, size_t sharedMem, void* stream) {
    static CudartLaunchFnT real_fn = resolve_next<CudartLaunchFnT>("__cudaLaunchKernel_ptsz");
    const LaunchDims dims = to_launch_dims(gridDim, blockDim, sharedMem);
    return dispatch_cudart_launch_shim(kernel, &dims, args, stream, true, [&]() {
        return invoke_real_cudart_with_timing(real_fn, kernel, gridDim, blockDim, args, sharedMem, stream);
    });
}

KG_HOOK_EXPORT int cudaLaunchCooperativeKernel(const void* func, dim3 gridDim, dim3 blockDim, void** args, size_t sharedMem, void* stream) {
    static CudartLaunchFnT real_fn = resolve_next<CudartLaunchFnT>("cudaLaunchCooperativeKernel");
    const LaunchDims dims = to_launch_dims(gridDim, blockDim, sharedMem);
    return dispatch_cudart_launch_shim(func, &dims, args, stream, true, [&]() {
        return invoke_real_cudart_with_timing(real_fn, func, gridDim, blockDim, args, sharedMem, stream);
    });
}

KG_HOOK_EXPORT int cudaLaunchCooperativeKernel_ptsz(const void* func, dim3 gridDim, dim3 blockDim, void** args, size_t sharedMem, void* stream) {
    static CudartLaunchFnT real_fn = resolve_next<CudartLaunchFnT>("cudaLaunchCooperativeKernel_ptsz");
    const LaunchDims dims = to_launch_dims(gridDim, blockDim, sharedMem);
    return dispatch_cudart_launch_shim(func, &dims, args, stream, true, [&]() {
        return invoke_real_cudart_with_timing(real_fn, func, gridDim, blockDim, args, sharedMem, stream);
    });
}

KG_HOOK_EXPORT int cudaLaunchKernelExC(const KgCudaLaunchConfig* config, const void* func, void** args) {
    using FnT = int (*)(const KgCudaLaunchConfig*, const void*, void**);
    static FnT real_fn = resolve_next<FnT>("cudaLaunchKernelExC");
    LaunchDims dims{};
    if (config) dims = to_launch_dims(config->gridDim, config->blockDim, config->dynamicSmemBytes);
    return dispatch_cudart_launch_shim(
        func, config ? &dims : nullptr, args, config ? config->stream : nullptr, config != nullptr, [&]() {
            return real_fn ? real_fn(config, func, args) : 1;
        });
}

KG_HOOK_EXPORT int cudaLaunchKernelExC_ptsz(const KgCudaLaunchConfig* config, const void* func, void** args) {
    using FnT = int (*)(const KgCudaLaunchConfig*, const void*, void**);
    static FnT real_fn = resolve_next<FnT>("cudaLaunchKernelExC_ptsz");
    LaunchDims dims{};
    if (config) dims = to_launch_dims(config->gridDim, config->blockDim, config->dynamicSmemBytes);
    return dispatch_cudart_launch_shim(
        func, config ? &dims : nullptr, args, config ? config->stream : nullptr, config != nullptr, [&]() {
            return real_fn ? real_fn(config, func, args) : 1;
        });
}

// ============================================================================
// CUDA Driver Module / Library / Linker / Kernel Launch Interceptors
// ============================================================================
KG_HOOK_EXPORT CUresult cuModuleLoadDataEx(CUmodule* module,
                                           const void* image,
                                           unsigned int numOptions,
                                           CUjit_option* options,
                                           void** optionValues) {
    using FnT = CUresult (*)(CUmodule*, const void*, unsigned int, CUjit_option*, void**);
    static FnT real_fn = resolve_next<FnT>("cuModuleLoadDataEx");
    void* caller_ra = __builtin_return_address(0);
    std::string orig_ptx;
    const bool has_ptx = SandboxRuntime::instance().is_enabled() && extract_any_ptx_from_image(image, orig_ptx);
    return load_and_rewrite_driver_module(
        module,
        has_ptx ? &orig_ptx : nullptr,
        caller_ra,
        "Fail-Closed: raw CUBIN or unrewritable image blocked in cuModuleLoadDataEx",
        [&](const char* rewritten) {
            return real_fn ? real_fn(module, rewritten, numOptions, options, optionValues) : CUDA_ERROR_NOT_SUPPORTED;
        },
        [&]() {
            return real_fn ? real_fn(module, image, numOptions, options, optionValues) : CUDA_ERROR_NOT_SUPPORTED;
        });
}

KG_HOOK_EXPORT CUresult cuModuleLoadData(CUmodule* module, const void* image) {
    using FnT = CUresult (*)(CUmodule*, const void*);
    static FnT real_fn = resolve_next<FnT>("cuModuleLoadData");
    void* caller_ra = __builtin_return_address(0);
    std::string orig_ptx;
    const bool has_ptx = SandboxRuntime::instance().is_enabled() && extract_any_ptx_from_image(image, orig_ptx);
    return load_and_rewrite_driver_module(
        module,
        has_ptx ? &orig_ptx : nullptr,
        caller_ra,
        "Fail-Closed: raw CUBIN or unrewritable image blocked in cuModuleLoadData",
        [&](const char* rewritten) {
            return real_fn ? real_fn(module, rewritten) : CUDA_ERROR_NOT_SUPPORTED;
        },
        [&]() {
            return real_fn ? real_fn(module, image) : CUDA_ERROR_NOT_SUPPORTED;
        });
}

KG_HOOK_EXPORT CUresult cuModuleLoadFatBinary(CUmodule* module, const void* fatCubin) {
    using FnT = CUresult (*)(CUmodule*, const void*);
    static FnT real_fn = resolve_next<FnT>("cuModuleLoadFatBinary");
    static FnT real_load_data = resolve_next<FnT>("cuModuleLoadData");
    void* caller_ra = __builtin_return_address(0);
    std::string orig_ptx;
    const bool has_ptx =
        SandboxRuntime::instance().is_enabled() && kernelguard::extract_ptx_from_fatbin(fatCubin, orig_ptx);
    return load_and_rewrite_driver_module(
        module,
        has_ptx ? &orig_ptx : nullptr,
        caller_ra,
        "Fail-Closed: CUBIN-only fatbin blocked in cuModuleLoadFatBinary",
        [&](const char* rewritten) {
            return real_load_data ? real_load_data(module, rewritten) : CUDA_ERROR_NOT_SUPPORTED;
        },
        [&]() {
            return real_fn ? real_fn(module, fatCubin) : CUDA_ERROR_NOT_SUPPORTED;
        });
}

KG_HOOK_EXPORT CUresult cuModuleLoad(CUmodule* module, const char* fname) {
    using FnT = CUresult (*)(CUmodule*, const char*);
    using LoadDataFnT = CUresult (*)(CUmodule*, const void*);
    static FnT real_fn = resolve_next<FnT>("cuModuleLoad");
    static LoadDataFnT real_load_data = resolve_next<LoadDataFnT>("cuModuleLoadData");
    void* caller_ra = __builtin_return_address(0);
    std::vector<uint8_t> bytes;
    std::string orig_ptx;
    const bool has_ptx = SandboxRuntime::instance().is_enabled() &&
                         read_file_bytes(fname, bytes) &&
                         extract_any_ptx_from_image(bytes.data(), orig_ptx);
    return load_and_rewrite_driver_module(
        module,
        has_ptx ? &orig_ptx : nullptr,
        caller_ra,
        "Fail-Closed: CUBIN-only file blocked in cuModuleLoad",
        [&](const char* rewritten) {
            return real_load_data ? real_load_data(module, rewritten) : CUDA_ERROR_NOT_SUPPORTED;
        },
        [&]() {
            return real_fn ? real_fn(module, fname) : CUDA_ERROR_NOT_SUPPORTED;
        });
}

KG_HOOK_EXPORT CUresult cuModuleUnload(CUmodule hmod) {
    using FnT = CUresult (*)(CUmodule);
    static FnT real_fn = resolve_next<FnT>("cuModuleUnload");
    if (hmod) {
        SandboxRuntime::instance().unregister_driver_module(reinterpret_cast<uint64_t>(hmod));
    }
    return real_fn ? real_fn(hmod) : CUDA_ERROR_NOT_SUPPORTED;
}

// Driver Linker Interceptors (Fail-Closed against cuLink* -> raw CUBIN bypass)
KG_HOOK_EXPORT CUresult cuLinkCreate(unsigned int numOptions,
                                     CUjit_option* options,
                                     void** optionValues,
                                     CUlinkState* stateOut) {
    auto& rt = SandboxRuntime::instance();
    if (rt.is_enabled() && rt.session_active() && t_allow_verified_cubin == 0 &&
        !is_trusted_system_cuda_caller(__builtin_return_address(0))) {
        rt.record_session_fault(KG_FAULT_UNSAFE_PTX, 0,
                                "Fail-Closed: untrusted cuLinkCreate blocked during active sandbox session");
        return CUDA_ERROR_INVALID_VALUE;
    }
    using FnT = CUresult (*)(unsigned int, CUjit_option*, void**, CUlinkState*);
    static FnT real_fn = resolve_next<FnT>("cuLinkCreate_v2");
    if (!real_fn) real_fn = resolve_next<FnT>("cuLinkCreate");
    return real_fn ? real_fn(numOptions, options, optionValues, stateOut) : CUDA_ERROR_NOT_SUPPORTED;
}

KG_HOOK_EXPORT CUresult cuLinkAddData(CUlinkState state,
                                      CUjitInputType type,
                                      void* data,
                                      size_t size,
                                      const char* name,
                                      unsigned int numOptions,
                                      CUjit_option* options,
                                      void** optionValues) {
    auto& rt = SandboxRuntime::instance();
    if (rt.is_enabled() && rt.session_active() && t_allow_verified_cubin == 0 &&
        !is_trusted_system_cuda_caller(__builtin_return_address(0))) {
        rt.record_session_fault(KG_FAULT_UNSAFE_PTX, 0,
                                "Fail-Closed: untrusted cuLinkAddData blocked during active sandbox session");
        return CUDA_ERROR_INVALID_IMAGE;
    }
    using FnT = CUresult (*)(CUlinkState, CUjitInputType, void*, size_t, const char*,
                             unsigned int, CUjit_option*, void**);
    static FnT real_fn = resolve_next<FnT>("cuLinkAddData_v2");
    if (!real_fn) real_fn = resolve_next<FnT>("cuLinkAddData");
    return real_fn ? real_fn(state, type, data, size, name, numOptions, options, optionValues)
                   : CUDA_ERROR_NOT_SUPPORTED;
}

KG_HOOK_EXPORT CUresult cuLinkAddFile(CUlinkState state,
                                      CUjitInputType type,
                                      const char* path,
                                      unsigned int numOptions,
                                      CUjit_option* options,
                                      void** optionValues) {
    auto& rt = SandboxRuntime::instance();
    if (rt.is_enabled() && rt.session_active() && t_allow_verified_cubin == 0 &&
        !is_trusted_system_cuda_caller(__builtin_return_address(0))) {
        rt.record_session_fault(KG_FAULT_UNSAFE_PTX, 0,
                                "Fail-Closed: untrusted cuLinkAddFile blocked during active sandbox session");
        return CUDA_ERROR_INVALID_IMAGE;
    }
    using FnT = CUresult (*)(CUlinkState, CUjitInputType, const char*,
                             unsigned int, CUjit_option*, void**);
    static FnT real_fn = resolve_next<FnT>("cuLinkAddFile_v2");
    if (!real_fn) real_fn = resolve_next<FnT>("cuLinkAddFile");
    return real_fn ? real_fn(state, type, path, numOptions, options, optionValues)
                   : CUDA_ERROR_NOT_SUPPORTED;
}

KG_HOOK_EXPORT CUresult cuLinkComplete(CUlinkState state, void** cubinOut, size_t* sizeOut) {
    auto& rt = SandboxRuntime::instance();
    if (rt.is_enabled() && rt.session_active() && t_allow_verified_cubin == 0 &&
        !is_trusted_system_cuda_caller(__builtin_return_address(0))) {
        rt.record_session_fault(KG_FAULT_UNSAFE_PTX, 0,
                                "Fail-Closed: untrusted cuLinkComplete blocked during active sandbox session");
        return CUDA_ERROR_INVALID_IMAGE;
    }
    using FnT = CUresult (*)(CUlinkState, void**, size_t*);
    static FnT real_fn = resolve_next<FnT>("cuLinkComplete");
    return real_fn ? real_fn(state, cubinOut, sizeOut) : CUDA_ERROR_NOT_SUPPORTED;
}

KG_HOOK_EXPORT CUresult cuLinkDestroy(CUlinkState state) {
    using FnT = CUresult (*)(CUlinkState);
    static FnT real_fn = resolve_next<FnT>("cuLinkDestroy");
    return real_fn ? real_fn(state) : CUDA_ERROR_NOT_SUPPORTED;
}

#if defined(CUDA_VERSION) && CUDA_VERSION >= 12000
KG_HOOK_EXPORT CUresult cuLibraryLoadData(CUlibrary* library,
                                          const void* code,
                                          CUjit_option* jitOptions,
                                          void** jitOptionsValues,
                                          unsigned int numJitOptions,
                                          CUlibraryOption* libraryOptions,
                                          void** libraryOptionValues,
                                          unsigned int numLibraryOptions) {
    using FnT = CUresult (*)(CUlibrary*, const void*, CUjit_option*, void**, unsigned int,
                             CUlibraryOption*, void**, unsigned int);
    static FnT real_fn = resolve_next<FnT>("cuLibraryLoadData");
    void* caller_ra = __builtin_return_address(0);
    std::string orig_ptx;
    const bool has_ptx = SandboxRuntime::instance().is_enabled() && extract_any_ptx_from_image(code, orig_ptx);
    return load_and_rewrite_driver_module(
        library,
        has_ptx ? &orig_ptx : nullptr,
        caller_ra,
        "Fail-Closed: unrewritable binary blocked in cuLibraryLoadData",
        [&](const char* rewritten) {
            return real_fn ? real_fn(library, rewritten, jitOptions, jitOptionsValues, numJitOptions,
                                     libraryOptions, libraryOptionValues, numLibraryOptions)
                           : CUDA_ERROR_NOT_SUPPORTED;
        },
        [&]() {
            return real_fn ? real_fn(library, code, jitOptions, jitOptionsValues, numJitOptions,
                                     libraryOptions, libraryOptionValues, numLibraryOptions)
                           : CUDA_ERROR_NOT_SUPPORTED;
        });
}

KG_HOOK_EXPORT CUresult cuLibraryUnload(CUlibrary library) {
    using FnT = CUresult (*)(CUlibrary);
    static FnT real_fn = resolve_next<FnT>("cuLibraryUnload");
    if (library) {
        SandboxRuntime::instance().unregister_driver_module(reinterpret_cast<uint64_t>(library));
    }
    return real_fn ? real_fn(library) : CUDA_ERROR_NOT_SUPPORTED;
}

KG_HOOK_EXPORT CUresult cuLibraryLoadFromFile(CUlibrary* library,
                                              const char* fileName,
                                              CUjit_option* jitOptions,
                                              void** jitOptionsValues,
                                              unsigned int numJitOptions,
                                              CUlibraryOption* libraryOptions,
                                              void** libraryOptionValues,
                                              unsigned int numLibraryOptions) {
    using FnT = CUresult (*)(CUlibrary*, const char*, CUjit_option*, void**, unsigned int,
                             CUlibraryOption*, void**, unsigned int);
    static FnT real_fn = resolve_next<FnT>("cuLibraryLoadFromFile");
    auto& rt = SandboxRuntime::instance();

    if (rt.is_enabled()) {
        std::vector<uint8_t> bytes;
        if (read_file_bytes(fileName, bytes)) {
            return cuLibraryLoadData(library, bytes.data(), jitOptions, jitOptionsValues,
                                     numJitOptions, libraryOptions, libraryOptionValues, numLibraryOptions);
        }
        if (rt.session_active()) {
            rt.record_session_fault(KG_FAULT_UNSAFE_PTX, 0,
                                    "Fail-Closed: unreadable binary blocked in cuLibraryLoadFromFile");
            return CUDA_ERROR_INVALID_IMAGE;
        }
    }
    return real_fn ? real_fn(library, fileName, jitOptions, jitOptionsValues, numJitOptions,
                             libraryOptions, libraryOptionValues, numLibraryOptions)
                   : CUDA_ERROR_NOT_SUPPORTED;
}

KG_HOOK_EXPORT CUresult cuLibraryGetKernel(CUkernel* pKernel, CUlibrary library, const char* name) {
    using FnT = CUresult (*)(CUkernel*, CUlibrary, const char*);
    static FnT real_fn = resolve_next<FnT>("cuLibraryGetKernel");
    CUresult r = real_fn ? real_fn(pKernel, library, name) : CUDA_ERROR_NOT_SUPPORTED;
    if (r == CUDA_SUCCESS && pKernel && *pKernel && name) {
        SandboxRuntime::instance().record_driver_function(
            reinterpret_cast<uint64_t>(*pKernel), reinterpret_cast<uint64_t>(library), name);
    }
    return r;
}

KG_HOOK_EXPORT CUresult cuLibraryGetModule(CUmodule* pMod, CUlibrary library) {
    using FnT = CUresult (*)(CUmodule*, CUlibrary);
    static FnT real_fn = resolve_next<FnT>("cuLibraryGetModule");
    CUresult r = real_fn ? real_fn(pMod, library) : CUDA_ERROR_NOT_SUPPORTED;
    if (r == CUDA_SUCCESS && pMod && *pMod && library) {
        SandboxRuntime::instance().alias_driver_module(
            reinterpret_cast<uint64_t>(*pMod), reinterpret_cast<uint64_t>(library));
    }
    return r;
}

KG_HOOK_EXPORT CUresult cuKernelGetFunction(CUfunction* pFunc, CUkernel kernel) {
    using FnT = CUresult (*)(CUfunction*, CUkernel);
    static FnT real_fn = resolve_next<FnT>("cuKernelGetFunction");
    CUresult r = real_fn ? real_fn(pFunc, kernel) : CUDA_ERROR_NOT_SUPPORTED;
    if (r == CUDA_SUCCESS && pFunc && *pFunc && kernel) {
        SandboxRuntime::instance().alias_driver_function(
            reinterpret_cast<uint64_t>(*pFunc), reinterpret_cast<uint64_t>(kernel));
    }
    return r;
}
#endif

KG_HOOK_EXPORT CUresult cuModuleGetFunction(CUfunction* hfunc, CUmodule hmod, const char* name) {
    using FnT = CUresult (*)(CUfunction*, CUmodule, const char*);
    static FnT real_fn = resolve_next<FnT>("cuModuleGetFunction");
    CUresult r = real_fn(hfunc, hmod, name);
    if (r == CUDA_SUCCESS && hfunc && *hfunc && name) {
        SandboxRuntime::instance().record_driver_function(
            reinterpret_cast<uint64_t>(*hfunc), reinterpret_cast<uint64_t>(hmod), name);
    }
    return r;
}

KG_HOOK_EXPORT CUresult cuLaunchKernel(CUfunction f,
                                       unsigned int gridDimX, unsigned int gridDimY, unsigned int gridDimZ,
                                       unsigned int blockDimX, unsigned int blockDimY, unsigned int blockDimZ,
                                       unsigned int sharedMemBytes,
                                       CUstream hStream,
                                       void** kernelParams,
                                       void** extra) {
    using FnT = CUresult (*)(CUfunction, unsigned int, unsigned int, unsigned int,
                             unsigned int, unsigned int, unsigned int, unsigned int,
                             CUstream, void**, void**);
    static FnT real_fn = resolve_next<FnT>("cuLaunchKernel");
    return dispatch_cu_launch_common(real_fn, f, gridDimX, gridDimY, gridDimZ,
                                     blockDimX, blockDimY, blockDimZ, sharedMemBytes,
                                     hStream, kernelParams, extra, __builtin_return_address(0));
}

KG_HOOK_EXPORT CUresult cuLaunchKernel_ptsz(CUfunction f,
                                            unsigned int gridDimX, unsigned int gridDimY, unsigned int gridDimZ,
                                            unsigned int blockDimX, unsigned int blockDimY, unsigned int blockDimZ,
                                            unsigned int sharedMemBytes,
                                            CUstream hStream,
                                            void** kernelParams,
                                            void** extra) {
    using FnT = CUresult (*)(CUfunction, unsigned int, unsigned int, unsigned int,
                             unsigned int, unsigned int, unsigned int, unsigned int,
                             CUstream, void**, void**);
    static FnT real_fn = resolve_next<FnT>("cuLaunchKernel_ptsz");
    if (!real_fn) real_fn = resolve_next<FnT>("cuLaunchKernel");
    return dispatch_cu_launch_common(real_fn, f, gridDimX, gridDimY, gridDimZ,
                                     blockDimX, blockDimY, blockDimZ, sharedMemBytes,
                                     hStream, kernelParams, extra, __builtin_return_address(0));
}

KG_HOOK_EXPORT CUresult cuLaunchCooperativeKernel(CUfunction f,
                                                  unsigned int gridDimX, unsigned int gridDimY, unsigned int gridDimZ,
                                                  unsigned int blockDimX, unsigned int blockDimY, unsigned int blockDimZ,
                                                  unsigned int sharedMemBytes,
                                                  CUstream hStream,
                                                  void** kernelParams) {
    using FnT = CUresult (*)(CUfunction, unsigned int, unsigned int, unsigned int,
                             unsigned int, unsigned int, unsigned int, unsigned int,
                             CUstream, void**);
    static FnT real_fn = resolve_next<FnT>("cuLaunchCooperativeKernel");
    return dispatch_cu_coop_launch_common(real_fn, f, gridDimX, gridDimY, gridDimZ,
                                          blockDimX, blockDimY, blockDimZ, sharedMemBytes,
                                          hStream, kernelParams, __builtin_return_address(0));
}

KG_HOOK_EXPORT CUresult cuLaunchCooperativeKernel_ptsz(CUfunction f,
                                                       unsigned int gridDimX, unsigned int gridDimY, unsigned int gridDimZ,
                                                       unsigned int blockDimX, unsigned int blockDimY, unsigned int blockDimZ,
                                                       unsigned int sharedMemBytes,
                                                       CUstream hStream,
                                                       void** kernelParams) {
    using FnT = CUresult (*)(CUfunction, unsigned int, unsigned int, unsigned int,
                             unsigned int, unsigned int, unsigned int, unsigned int,
                             CUstream, void**);
    static FnT real_fn = resolve_next<FnT>("cuLaunchCooperativeKernel_ptsz");
    if (!real_fn) real_fn = resolve_next<FnT>("cuLaunchCooperativeKernel");
    return dispatch_cu_coop_launch_common(real_fn, f, gridDimX, gridDimY, gridDimZ,
                                          blockDimX, blockDimY, blockDimZ, sharedMemBytes,
                                          hStream, kernelParams, __builtin_return_address(0));
}

#if defined(CUDA_VERSION) && CUDA_VERSION >= 11080
KG_HOOK_EXPORT CUresult cuLaunchKernelEx(const CUlaunchConfig* config, CUfunction f, void** kernelParams, void** extra) {
    using FnT = CUresult (*)(const CUlaunchConfig*, CUfunction, void**, void**);
    static FnT real_fn = resolve_next<FnT>("cuLaunchKernelEx");
    return dispatch_cu_launch_ex_common(real_fn, config, f, kernelParams, extra, __builtin_return_address(0));
}

KG_HOOK_EXPORT CUresult cuLaunchKernelEx_ptsz(const CUlaunchConfig* config, CUfunction f, void** kernelParams, void** extra) {
    using FnT = CUresult (*)(const CUlaunchConfig*, CUfunction, void**, void**);
    static FnT real_fn = resolve_next<FnT>("cuLaunchKernelEx_ptsz");
    if (!real_fn) real_fn = resolve_next<FnT>("cuLaunchKernelEx");
    return dispatch_cu_launch_ex_common(real_fn, config, f, kernelParams, extra, __builtin_return_address(0));
}
#endif

KG_HOOK_EXPORT CUresult cuLaunchCooperativeKernelMultiDevice(CUDA_LAUNCH_PARAMS* launchParamsList,
                                                             unsigned int numDevices,
                                                             unsigned int flags) {
    auto& rt = SandboxRuntime::instance();
    if (rt.is_enabled() && rt.session_active() &&
        !is_trusted_system_cuda_caller(__builtin_return_address(0), /*allow_cudart=*/false)) {
        rt.record_session_fault(KG_FAULT_UNSAFE_PTX, 0,
                                "Fail-Closed: cuLaunchCooperativeKernelMultiDevice blocked during active sandbox session");
        return CUDA_ERROR_NOT_PERMITTED;
    }
    using FnT = CUresult (*)(CUDA_LAUNCH_PARAMS*, unsigned int, unsigned int);
    static FnT real_fn = resolve_next<FnT>("cuLaunchCooperativeKernelMultiDevice");
    return real_fn ? real_fn(launchParamsList, numDevices, flags) : CUDA_ERROR_NOT_SUPPORTED;
}

KG_HOOK_EXPORT int cudaLaunchCooperativeKernelMultiDevice(void* launchParamsList,
                                                          unsigned int numDevices,
                                                          unsigned int flags) {
    auto& rt = SandboxRuntime::instance();
    if (rt.is_enabled() && rt.session_active() &&
        !is_trusted_system_cuda_caller(__builtin_return_address(0), /*allow_cudart=*/false)) {
        rt.record_session_fault(KG_FAULT_UNSAFE_PTX, 0,
                                "Fail-Closed: cudaLaunchCooperativeKernelMultiDevice blocked during active sandbox session");
        return 1;
    }
    using FnT = int (*)(void*, unsigned int, unsigned int);
    static FnT real_fn = resolve_next<FnT>("cudaLaunchCooperativeKernelMultiDevice");
    return real_fn ? real_fn(launchParamsList, numDevices, flags) : 1;
}

} // extern "C"
