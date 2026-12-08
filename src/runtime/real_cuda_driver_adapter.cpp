#include "kernelguard/cuda_driver_port.hpp"

#include <cuda.h>
#include <dlfcn.h>

#include <cstdlib>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_set>

namespace kernelguard {

namespace {

void check_cu(CUresult err, const char* expr, const char* file, int line) {
    if (err != CUDA_SUCCESS) {
        const char* name = nullptr;
        const char* desc = nullptr;
        cuGetErrorName(err, &name);
        cuGetErrorString(err, &desc);
        std::ostringstream oss;
        oss << "CUDA Driver error at " << file << ":" << line << " (" << expr << "): "
            << (name ? name : "UNKNOWN") << " - " << (desc ? desc : "");
        throw std::runtime_error(oss.str());
    }
}

#define KG_CU_CHECK(expr) check_cu((expr), #expr, __FILE__, __LINE__)

CUmemAccess_flags perms_to_cu_flags(uint32_t perms) {
    if (perms == KG_PERM_NONE) return CU_MEM_ACCESS_FLAGS_PROT_NONE;
#if defined(CUDA_VERSION) && CUDA_VERSION >= 10020
    if (perms == KG_PERM_READ) return CU_MEM_ACCESS_FLAGS_PROT_READ;
#endif
    return CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
}

template <typename FnT>
FnT resolve_real_libcuda_sym(const char* sym) {
    void* p = dlsym(RTLD_NEXT, sym);
    if (!p) {
        static void* h_cuda = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_NOLOAD);
        if (!h_cuda) h_cuda = dlopen("libcuda.so.1", RTLD_LAZY);
        if (h_cuda) p = dlsym(h_cuda, sym);
    }
    return reinterpret_cast<FnT>(p);
}

class RealCudaDriverAdapter final : public CudaDriverPort {
public:
    explicit RealCudaDriverAdapter(bool bypass_interposed_symbols)
        : bypass_interposed_(bypass_interposed_symbols) {}

    void init_device(int device_ordinal, int& out_cu_device, size_t& out_vmm_granularity) override {
        KG_CU_CHECK(cuInit(0));
        last_device_ordinal_ = device_ordinal;
        CUdevice dev = 0;
        KG_CU_CHECK(cuDeviceGet(&dev, device_ordinal));
        out_cu_device = static_cast<int>(dev);

        CUcontext cur_ctx = nullptr;
        KG_CU_CHECK(cuCtxGetCurrent(&cur_ctx));
        if (cur_ctx == nullptr) {
            CUcontext primary_ctx = nullptr;
            KG_CU_CHECK(cuDevicePrimaryCtxRetain(&primary_ctx, dev));
            KG_CU_CHECK(cuCtxSetCurrent(primary_ctx));
        }

        int vmm_supported = 0;
        KG_CU_CHECK(cuDeviceGetAttribute(&vmm_supported, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, dev));
        if (!vmm_supported) {
            throw std::runtime_error("CUDA VMM is not supported on this GPU");
        }

        CUmemAllocationProp prop{};
        prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        prop.location.id = out_cu_device;
        KG_CU_CHECK(cuMemGetAllocationGranularity(&out_vmm_granularity, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM));
    }

    int current_device() override {
        CUdevice dev = 0;
        if (cuCtxGetDevice(&dev) == CUDA_SUCCESS) {
            return static_cast<int>(dev);
        }
        return 0;
    }

    int synchronize_context() override {
        return static_cast<int>(cuCtxSynchronize());
    }

    void synchronize_stream(void* stream) override {
        KG_CU_CHECK(cuStreamSynchronize(reinterpret_cast<CUstream>(stream)));
    }

    bool is_stream_capturing(void* stream) override {
        CUstreamCaptureStatus status = CU_STREAM_CAPTURE_STATUS_NONE;
        CUresult r = cuStreamIsCapturing(reinterpret_cast<CUstream>(stream), &status);
        return (r == CUDA_SUCCESS && status == CU_STREAM_CAPTURE_STATUS_ACTIVE);
    }

    uint64_t stream_capture_id(void* stream) override {
        if (!stream) return 0;
        CUstreamCaptureStatus status = CU_STREAM_CAPTURE_STATUS_NONE;
        cuuint64_t cap_id = 0;
#if defined(CUDA_VERSION) && CUDA_VERSION >= 13000
        CUresult r = cuStreamGetCaptureInfo(reinterpret_cast<CUstream>(stream),
                                            &status, &cap_id,
                                            nullptr, nullptr, nullptr, nullptr);
#elif defined(CUDA_VERSION) && CUDA_VERSION >= 11030
        CUresult r = cuStreamGetCaptureInfo_v2(reinterpret_cast<CUstream>(stream),
                                               &status, &cap_id,
                                               nullptr, nullptr, nullptr);
#else
        CUresult r = cuStreamGetCaptureInfo(reinterpret_cast<CUstream>(stream),
                                            &status, &cap_id);
#endif
        if (r == CUDA_SUCCESS &&
            (status == CU_STREAM_CAPTURE_STATUS_ACTIVE ||
             status == CU_STREAM_CAPTURE_STATUS_INVALIDATED)) {
            return static_cast<uint64_t>(cap_id);
        }
        return 0;
    }

    void stream_wait_event(void* stream, uint64_t ev_handle) override {
        if (ev_handle != 0) {
            KG_CU_CHECK(cuStreamWaitEvent(reinterpret_cast<CUstream>(stream),
                                          reinterpret_cast<CUevent>(ev_handle), 0));
        }
    }

    void ensure_thread_context() {
        CUcontext cur_ctx = nullptr;
        if (cuCtxGetCurrent(&cur_ctx) == CUDA_SUCCESS && cur_ctx != nullptr) return;
        CUdevice dev = 0;
        if (cuDeviceGet(&dev, last_device_ordinal_) == CUDA_SUCCESS) {
            CUcontext pctx = nullptr;
            if (cuDevicePrimaryCtxRetain(&pctx, dev) == CUDA_SUCCESS && pctx != nullptr) {
                cuCtxSetCurrent(pctx);
            }
        }
    }

    uint64_t mem_create_granule(int cu_device, size_t granularity) override {
        ensure_thread_context();
        CUmemAllocationProp prop{};
        prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        prop.location.id = cu_device;
        CUmemGenericAllocationHandle handle = 0;
        KG_CU_CHECK(cuMemCreate(&handle, granularity, &prop, 0));
        return static_cast<uint64_t>(handle);
    }

    void mem_release_granule(uint64_t handle) override {
        cuMemRelease(static_cast<CUmemGenericAllocationHandle>(handle));
    }

    uint64_t mem_address_reserve(size_t bytes, size_t alignment) override {
        CUdeviceptr va_base = 0;
        KG_CU_CHECK(cuMemAddressReserve(&va_base, bytes, alignment, 0, 0));
        return static_cast<uint64_t>(va_base);
    }

    void mem_address_free(uint64_t va_base, size_t bytes) override {
        cuMemAddressFree(static_cast<CUdeviceptr>(va_base), bytes);
    }

    template <typename FnT>
    static FnT resolve_direct_libcuda_sym(const char* name, FnT fallback) {
        static void* libcuda_h = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_NOLOAD);
        if (!libcuda_h) libcuda_h = dlopen("libcuda.so.1", RTLD_LAZY);
        if (libcuda_h) {
            if (void* sym = dlsym(libcuda_h, name)) {
                return reinterpret_cast<FnT>(sym);
            }
        }
        return fallback;
    }

    void mem_map(uint64_t va, size_t bytes, uint64_t handle) override {
        using FnT = CUresult (*)(CUdeviceptr, size_t, size_t, CUmemGenericAllocationHandle, unsigned long long);
        static FnT fn = resolve_direct_libcuda_sym<FnT>("cuMemMap", &cuMemMap);
        KG_CU_CHECK(fn(static_cast<CUdeviceptr>(va), bytes, 0,
                       static_cast<CUmemGenericAllocationHandle>(handle), 0));
    }

    void mem_unmap(uint64_t va, size_t bytes) override {
        using FnT = CUresult (*)(CUdeviceptr, size_t);
        static FnT fn = resolve_direct_libcuda_sym<FnT>("cuMemUnmap", &cuMemUnmap);
        fn(static_cast<CUdeviceptr>(va), bytes);
    }

    void mem_set_access(int cu_device, uint64_t va, size_t bytes, uint32_t kg_perms) override {
        using FnT = CUresult (*)(CUdeviceptr, size_t, const CUmemAccessDesc*, size_t);
        static FnT fn = resolve_direct_libcuda_sym<FnT>("cuMemSetAccess", &cuMemSetAccess);
        CUmemAccessDesc desc{};
        desc.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        desc.location.id = cu_device;
        desc.flags = perms_to_cu_flags(kg_perms);
        CUresult sres = fn(static_cast<CUdeviceptr>(va), bytes, &desc, 1);
        if (sres == CUDA_ERROR_NOT_SUPPORTED && kg_perms == KG_PERM_READ) {
            // L1 fix: Never silently downgrade hardware PROT_READ to PROT_READWRITE while
            // leaving VmmArena believing the mapping is hardware read-only!
            throw std::runtime_error(
                "KernelGuard CUDA VMM: hardware CU_MEM_ACCESS_FLAGS_PROT_READ is not supported on this device/driver");
        }
        KG_CU_CHECK(sres);
    }

    uint64_t mem_alloc(size_t bytes) override {
        ensure_thread_context();
        CUdeviceptr dptr = 0;
        KG_CU_CHECK(cuMemAlloc(&dptr, bytes));
        return static_cast<uint64_t>(dptr);
    }

    void mem_free(uint64_t dev_ptr) override {
        if (dev_ptr != 0) {
            ensure_thread_context();
            cuMemFree(static_cast<CUdeviceptr>(dev_ptr));
        }
    }

    void* host_alloc_pinned(size_t bytes) override {
        if (bytes == 0) return nullptr;
        ensure_thread_context();
        void* ptr = nullptr;
        CUresult r = cuMemHostAlloc(&ptr, bytes, CU_MEMHOSTALLOC_PORTABLE);
        if (r == CUDA_SUCCESS && ptr != nullptr) {
            std::lock_guard<std::mutex> lk(pinned_mu_);
            pinned_ptrs_.insert(ptr);
            return ptr;
        }
        return std::malloc(bytes);
    }

    void host_free_pinned(void* ptr) override {
        if (!ptr) return;
        bool was_cu_pinned = false;
        {
            std::lock_guard<std::mutex> lk(pinned_mu_);
            was_cu_pinned = (pinned_ptrs_.erase(ptr) > 0);
        }
        if (was_cu_pinned) {
            ensure_thread_context();
            cuMemFreeHost(ptr);
        } else {
            std::free(ptr);
        }
    }

    void memcpy_htod_async(uint64_t dst_dev, const void* src_host, size_t bytes, void* stream) override {
        if (bytes == 0) return;
        if (bypass_interposed_) {
            using FnT = CUresult (*)(CUdeviceptr, const void*, size_t, CUstream);
            static FnT real_fn = resolve_real_libcuda_sym<FnT>("cuMemcpyHtoDAsync_v2");
            if (!real_fn) real_fn = resolve_real_libcuda_sym<FnT>("cuMemcpyHtoDAsync");
            KG_CU_CHECK(real_fn ? real_fn(static_cast<CUdeviceptr>(dst_dev), src_host, bytes,
                                          reinterpret_cast<CUstream>(stream))
                                : CUDA_ERROR_NOT_INITIALIZED);
            return;
        }
        KG_CU_CHECK(cuMemcpyHtoDAsync(static_cast<CUdeviceptr>(dst_dev), src_host, bytes,
                                      reinterpret_cast<CUstream>(stream)));
    }

    void memcpy_dtoh_async(void* dst_host, uint64_t src_dev, size_t bytes, void* stream) override {
        if (bytes == 0) return;
        if (bypass_interposed_) {
            using FnT = CUresult (*)(void*, CUdeviceptr, size_t, CUstream);
            static FnT real_fn = resolve_real_libcuda_sym<FnT>("cuMemcpyDtoHAsync_v2");
            if (!real_fn) real_fn = resolve_real_libcuda_sym<FnT>("cuMemcpyDtoHAsync");
            KG_CU_CHECK(real_fn ? real_fn(dst_host, static_cast<CUdeviceptr>(src_dev), bytes,
                                          reinterpret_cast<CUstream>(stream))
                                : CUDA_ERROR_NOT_INITIALIZED);
            return;
        }
        KG_CU_CHECK(cuMemcpyDtoHAsync(dst_host, static_cast<CUdeviceptr>(src_dev), bytes,
                                      reinterpret_cast<CUstream>(stream)));
    }

    void memcpy_htod(uint64_t dst_dev, const void* src_host, size_t bytes, void* stream) override {
        if (bytes == 0) return;
        if (bypass_interposed_) {
            if (stream) {
                using FnT = CUresult (*)(CUdeviceptr, const void*, size_t, CUstream);
                static FnT real_fn = resolve_real_libcuda_sym<FnT>("cuMemcpyHtoDAsync_v2");
                if (!real_fn) real_fn = resolve_real_libcuda_sym<FnT>("cuMemcpyHtoDAsync");
                KG_CU_CHECK(real_fn ? real_fn(static_cast<CUdeviceptr>(dst_dev), src_host, bytes,
                                              reinterpret_cast<CUstream>(stream))
                                    : CUDA_ERROR_NOT_INITIALIZED);
            } else {
                using FnT = CUresult (*)(CUdeviceptr, const void*, size_t);
                static FnT real_fn = resolve_real_libcuda_sym<FnT>("cuMemcpyHtoD_v2");
                if (!real_fn) real_fn = resolve_real_libcuda_sym<FnT>("cuMemcpyHtoD");
                KG_CU_CHECK(real_fn ? real_fn(static_cast<CUdeviceptr>(dst_dev), src_host, bytes)
                                    : CUDA_ERROR_NOT_INITIALIZED);
            }
            return;
        }
        if (stream) {
            KG_CU_CHECK(cuMemcpyHtoDAsync(static_cast<CUdeviceptr>(dst_dev), src_host, bytes,
                                          reinterpret_cast<CUstream>(stream)));
        } else {
            KG_CU_CHECK(cuMemcpyHtoD(static_cast<CUdeviceptr>(dst_dev), src_host, bytes));
        }
    }

    void memcpy_dtoh(void* dst_host, uint64_t src_dev, size_t bytes, void* stream) override {
        if (bytes == 0) return;
        if (bypass_interposed_) {
            if (stream) {
                using FnT = CUresult (*)(void*, CUdeviceptr, size_t, CUstream);
                static FnT real_fn = resolve_real_libcuda_sym<FnT>("cuMemcpyDtoHAsync_v2");
                if (!real_fn) real_fn = resolve_real_libcuda_sym<FnT>("cuMemcpyDtoHAsync");
                KG_CU_CHECK(real_fn ? real_fn(dst_host, static_cast<CUdeviceptr>(src_dev), bytes,
                                              reinterpret_cast<CUstream>(stream))
                                    : CUDA_ERROR_NOT_INITIALIZED);
            } else {
                using FnT = CUresult (*)(void*, CUdeviceptr, size_t);
                static FnT real_fn = resolve_real_libcuda_sym<FnT>("cuMemcpyDtoH_v2");
                if (!real_fn) real_fn = resolve_real_libcuda_sym<FnT>("cuMemcpyDtoH");
                KG_CU_CHECK(real_fn ? real_fn(dst_host, static_cast<CUdeviceptr>(src_dev), bytes)
                                    : CUDA_ERROR_NOT_INITIALIZED);
            }
            return;
        }
        if (stream) {
            KG_CU_CHECK(cuMemcpyDtoHAsync(dst_host, static_cast<CUdeviceptr>(src_dev), bytes,
                                          reinterpret_cast<CUstream>(stream)));
        } else {
            KG_CU_CHECK(cuMemcpyDtoH(dst_host, static_cast<CUdeviceptr>(src_dev), bytes));
        }
    }

    void memcpy_dtod(uint64_t dst_dev, uint64_t src_dev, size_t bytes, void* stream) override {
        if (bytes == 0) return;
        if (bypass_interposed_) {
            if (stream) {
                using FnT = CUresult (*)(CUdeviceptr, CUdeviceptr, size_t, CUstream);
                static FnT real_fn = resolve_real_libcuda_sym<FnT>("cuMemcpyDtoDAsync_v2");
                if (!real_fn) real_fn = resolve_real_libcuda_sym<FnT>("cuMemcpyDtoDAsync");
                KG_CU_CHECK(real_fn ? real_fn(static_cast<CUdeviceptr>(dst_dev),
                                              static_cast<CUdeviceptr>(src_dev), bytes,
                                              reinterpret_cast<CUstream>(stream))
                                    : CUDA_ERROR_NOT_INITIALIZED);
            } else {
                using FnT = CUresult (*)(CUdeviceptr, CUdeviceptr, size_t);
                static FnT real_fn = resolve_real_libcuda_sym<FnT>("cuMemcpyDtoD_v2");
                if (!real_fn) real_fn = resolve_real_libcuda_sym<FnT>("cuMemcpyDtoD");
                KG_CU_CHECK(real_fn ? real_fn(static_cast<CUdeviceptr>(dst_dev),
                                              static_cast<CUdeviceptr>(src_dev), bytes)
                                    : CUDA_ERROR_NOT_INITIALIZED);
            }
            return;
        }
        if (stream) {
            KG_CU_CHECK(cuMemcpyDtoDAsync(static_cast<CUdeviceptr>(dst_dev),
                                          static_cast<CUdeviceptr>(src_dev), bytes,
                                          reinterpret_cast<CUstream>(stream)));
        } else {
            KG_CU_CHECK(cuMemcpyDtoD(static_cast<CUdeviceptr>(dst_dev),
                                     static_cast<CUdeviceptr>(src_dev), bytes));
        }
    }

    void memset_d8(uint64_t dst_dev, uint8_t value, size_t bytes, void* stream) override {
        if (bytes == 0) return;
        if (bypass_interposed_) {
            if (stream) {
                using FnT = CUresult (*)(CUdeviceptr, unsigned char, size_t, CUstream);
                static FnT real_fn = resolve_real_libcuda_sym<FnT>("cuMemsetD8Async");
                KG_CU_CHECK(real_fn ? real_fn(static_cast<CUdeviceptr>(dst_dev), value, bytes,
                                              reinterpret_cast<CUstream>(stream))
                                    : CUDA_ERROR_NOT_INITIALIZED);
            } else {
                using FnT = CUresult (*)(CUdeviceptr, unsigned char, size_t);
                static FnT real_fn = resolve_real_libcuda_sym<FnT>("cuMemsetD8_v2");
                if (!real_fn) real_fn = resolve_real_libcuda_sym<FnT>("cuMemsetD8");
                KG_CU_CHECK(real_fn ? real_fn(static_cast<CUdeviceptr>(dst_dev), value, bytes)
                                    : CUDA_ERROR_NOT_INITIALIZED);
            }
            return;
        }
        if (stream) {
            KG_CU_CHECK(cuMemsetD8Async(static_cast<CUdeviceptr>(dst_dev), value, bytes,
                                        reinterpret_cast<CUstream>(stream)));
        } else {
            KG_CU_CHECK(cuMemsetD8(static_cast<CUdeviceptr>(dst_dev), value, bytes));
        }
    }

    void memset_d32(uint64_t dst_dev, uint32_t value, size_t count_words, void* stream) override {
        if (count_words == 0) return;
        if (bypass_interposed_) {
            if (stream) {
                using FnT = CUresult (*)(CUdeviceptr, unsigned int, size_t, CUstream);
                static FnT real_fn = resolve_real_libcuda_sym<FnT>("cuMemsetD32Async");
                KG_CU_CHECK(real_fn ? real_fn(static_cast<CUdeviceptr>(dst_dev), value, count_words,
                                              reinterpret_cast<CUstream>(stream))
                                    : CUDA_ERROR_NOT_INITIALIZED);
            } else {
                using FnT = CUresult (*)(CUdeviceptr, unsigned int, size_t);
                static FnT real_fn = resolve_real_libcuda_sym<FnT>("cuMemsetD32_v2");
                if (!real_fn) real_fn = resolve_real_libcuda_sym<FnT>("cuMemsetD32");
                KG_CU_CHECK(real_fn ? real_fn(static_cast<CUdeviceptr>(dst_dev), value, count_words)
                                    : CUDA_ERROR_NOT_INITIALIZED);
            }
            return;
        }
        if (stream) {
            KG_CU_CHECK(cuMemsetD32Async(static_cast<CUdeviceptr>(dst_dev), value, count_words,
                                         reinterpret_cast<CUstream>(stream)));
        } else {
            KG_CU_CHECK(cuMemsetD32(static_cast<CUdeviceptr>(dst_dev), value, count_words));
        }
    }

    uint64_t module_load_ptx_or_cubin(const void* image, size_t /*size_bytes*/) override {
        KG_CU_CHECK(cuInit(0));
        CUcontext ctx = nullptr;
        cuCtxGetCurrent(&ctx);
        if (!ctx) {
            CUdevice dev = 0;
            KG_CU_CHECK(cuDeviceGet(&dev, 0));
            KG_CU_CHECK(cuDevicePrimaryCtxRetain(&ctx, dev));
            KG_CU_CHECK(cuCtxSetCurrent(ctx));
        }
        char err_log[4096] = {0};
        CUjit_option opts[2] = {CU_JIT_ERROR_LOG_BUFFER, CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES};
        void* vals[2] = {err_log, reinterpret_cast<void*>(static_cast<uintptr_t>(sizeof(err_log)))};
        CUmodule mod = nullptr;
        CUresult r = CUDA_SUCCESS;
        if (bypass_interposed_) {
            using LoadExFn = CUresult (*)(CUmodule*, const void*, unsigned int, CUjit_option*, void**);
            static LoadExFn real_fn = resolve_real_libcuda_sym<LoadExFn>("cuModuleLoadDataEx");
            r = real_fn ? real_fn(&mod, image, 2, opts, vals) : CUDA_ERROR_NOT_INITIALIZED;
        } else {
            r = cuModuleLoadDataEx(&mod, image, 2, opts, vals);
        }
        if (r != CUDA_SUCCESS) {
            const char* ename = nullptr;
            cuGetErrorName(r, &ename);
            throw std::runtime_error(std::string("cuModuleLoadDataEx failed (") +
                                     (ename ? ename : "ERR") + "): " + err_log);
        }
        return reinterpret_cast<uint64_t>(mod);
    }

    void module_unload(uint64_t mod_handle) override {
        if (mod_handle != 0) {
            if (bypass_interposed_) {
                using UnloadFn = CUresult (*)(CUmodule);
                static UnloadFn real_fn = resolve_real_libcuda_sym<UnloadFn>("cuModuleUnload");
                if (real_fn) real_fn(reinterpret_cast<CUmodule>(mod_handle));
                return;
            }
            cuModuleUnload(reinterpret_cast<CUmodule>(mod_handle));
        }
    }

    uint64_t module_get_function(uint64_t mod_handle, const std::string& func_name) override {
        CUfunction fn = nullptr;
        CUresult r = CUDA_SUCCESS;
        if (bypass_interposed_) {
            using GetFn = CUresult (*)(CUfunction*, CUmodule, const char*);
            static GetFn real_fn = resolve_real_libcuda_sym<GetFn>("cuModuleGetFunction");
            r = real_fn ? real_fn(&fn, reinterpret_cast<CUmodule>(mod_handle), func_name.c_str())
                        : CUDA_ERROR_NOT_INITIALIZED;
        } else {
            r = cuModuleGetFunction(&fn, reinterpret_cast<CUmodule>(mod_handle), func_name.c_str());
        }
        if (r != CUDA_SUCCESS || !fn) {
            throw std::runtime_error("cuModuleGetFunction failed for: " + func_name);
        }
        return reinterpret_cast<uint64_t>(fn);
    }

    uint64_t module_get_global(uint64_t mod_handle, const std::string& sym_name, size_t* out_bytes) override {
        CUdeviceptr dptr = 0;
        size_t sz = 0;
        KG_CU_CHECK(cuModuleGetGlobal(&dptr, &sz, reinterpret_cast<CUmodule>(mod_handle), sym_name.c_str()));
        if (out_bytes) *out_bytes = sz;
        return static_cast<uint64_t>(dptr);
    }

    int launch_kernel(uint64_t fn_handle,
                      const LaunchDims& dims,
                      void* stream,
                      void** kernel_params,
                      void** extra) override {
        CUfunction fn = reinterpret_cast<CUfunction>(fn_handle);
        // Automatically opt in max dynamic shared memory when kernel dynamic + static smem > 48 KiB
        // (accounts for both dynamic shared memory and KernelGuard's static soft-barrier shared memory!).
        if (dims.shared_mem_bytes >= 40960u && fn != nullptr) {
            int static_smem = 0;
            cuFuncGetAttribute(&static_smem, CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, fn);
            if (static_cast<int>(dims.shared_mem_bytes) + static_smem > 49152) {
                int max_optin = 0;
                CUdevice dev = 0;
                if (cuCtxGetDevice(&dev) == CUDA_SUCCESS) {
                    cuDeviceGetAttribute(&max_optin, CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN, dev);
                }
                int avail_dyn = (max_optin > static_smem) ? (max_optin - static_smem) : static_cast<int>(dims.shared_mem_bytes);
                int req_dyn = static_cast<int>(dims.shared_mem_bytes);
                if (req_dyn <= avail_dyn) {
                    cuFuncSetAttribute(fn, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, req_dyn);
                }
            }
        }
        CUresult r = CUDA_SUCCESS;
        if (bypass_interposed_) {
            using LaunchFn = CUresult (*)(CUfunction, unsigned int, unsigned int, unsigned int,
                                          unsigned int, unsigned int, unsigned int, unsigned int,
                                          CUstream, void**, void**);
            static LaunchFn real_fn = resolve_real_libcuda_sym<LaunchFn>("cuLaunchKernel");
            r = real_fn ? real_fn(fn,
                                  dims.grid_x, dims.grid_y, dims.grid_z,
                                  dims.block_x, dims.block_y, dims.block_z,
                                  dims.shared_mem_bytes,
                                  reinterpret_cast<CUstream>(stream),
                                  kernel_params, extra)
                        : CUDA_ERROR_NOT_INITIALIZED;
        } else {
            r = cuLaunchKernel(fn,
                               dims.grid_x, dims.grid_y, dims.grid_z,
                               dims.block_x, dims.block_y, dims.block_z,
                               dims.shared_mem_bytes,
                               reinterpret_cast<CUstream>(stream),
                               kernel_params, extra);
        }
        return static_cast<int>(r);
    }

    uint64_t event_create() override {
        CUevent ev = nullptr;
        KG_CU_CHECK(cuEventCreate(&ev, CU_EVENT_DEFAULT));
        return reinterpret_cast<uint64_t>(ev);
    }

    void event_destroy(uint64_t ev_handle) override {
        if (ev_handle != 0) cuEventDestroy(reinterpret_cast<CUevent>(ev_handle));
    }

    void event_record(uint64_t ev_handle, void* stream) override {
        KG_CU_CHECK(cuEventRecord(reinterpret_cast<CUevent>(ev_handle),
                                  reinterpret_cast<CUstream>(stream)));
    }

    bool event_query_ready(uint64_t ev_handle) override {
        if (ev_handle == 0) return true;
        return cuEventQuery(reinterpret_cast<CUevent>(ev_handle)) == CUDA_SUCCESS;
    }

    void event_synchronize(uint64_t ev_handle) override {
        if (ev_handle != 0) {
            cuEventSynchronize(reinterpret_cast<CUevent>(ev_handle));
        }
    }

    double event_elapsed_ms(uint64_t start_ev, uint64_t end_ev) override {
        float ms = 0.0f;
        if (cuEventElapsedTime(&ms, reinterpret_cast<CUevent>(start_ev),
                               reinterpret_cast<CUevent>(end_ev)) == CUDA_SUCCESS) {
            return static_cast<double>(ms);
        }
        return 0.0;
    }

private:
    bool bypass_interposed_ = false;
    int last_device_ordinal_ = 0;
    std::mutex pinned_mu_;
    std::unordered_set<void*> pinned_ptrs_;
};

} // namespace

std::shared_ptr<CudaDriverPort> create_default_cuda_driver_port(bool bypass_interposed_symbols) {
    return std::make_shared<RealCudaDriverAdapter>(bypass_interposed_symbols);
}

} // namespace kernelguard
