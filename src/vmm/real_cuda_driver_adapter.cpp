#include "kernelguard/cuda_driver_port.hpp"

#include <cuda.h>
#include <dlfcn.h>

#include <array>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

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

void* resolve_real_libcuda_raw(const char* sym) {
    if (!sym) return nullptr;
    void* p = dlsym(RTLD_NEXT, sym);
    if (!p) {
        static std::mutex h_mu;
        static void* h_cuda = nullptr;
        std::lock_guard<std::mutex> lk(h_mu);
        if (!h_cuda) h_cuda = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_NOLOAD);
        if (!h_cuda) h_cuda = dlopen("libcuda.so.1", RTLD_LAZY);
        if (h_cuda) p = dlsym(h_cuda, sym);
    }
    return p;
}

template <typename FnT>
FnT resolve_real_libcuda_sym(const char* primary_sym, const char* fallback_sym = nullptr) {
    void* p = resolve_real_libcuda_raw(primary_sym);
    if (!p && fallback_sym) {
        p = resolve_real_libcuda_raw(fallback_sym);
    }
    return reinterpret_cast<FnT>(p);
}

// Single consistent dispatch table for all interposed CUDA Driver VMM/DMA/module/launch calls.
// Populated once at RealCudaDriverAdapter construction based on `bypass_interposed_symbols`.
struct DriverDispatch {
    using MemMapFn         = CUresult (CUDAAPI *)(CUdeviceptr, size_t, size_t, CUmemGenericAllocationHandle, unsigned long long);
    using MemUnmapFn       = CUresult (CUDAAPI *)(CUdeviceptr, size_t);
    using MemSetAccessFn   = CUresult (CUDAAPI *)(CUdeviceptr, size_t, const CUmemAccessDesc*, size_t);
    using HtoDFn           = CUresult (CUDAAPI *)(CUdeviceptr, const void*, size_t);
    using HtoDAsyncFn      = CUresult (CUDAAPI *)(CUdeviceptr, const void*, size_t, CUstream);
    using DtoHFn           = CUresult (CUDAAPI *)(void*, CUdeviceptr, size_t);
    using DtoHAsyncFn      = CUresult (CUDAAPI *)(void*, CUdeviceptr, size_t, CUstream);
    using DtoDFn           = CUresult (CUDAAPI *)(CUdeviceptr, CUdeviceptr, size_t);
    using DtoDAsyncFn      = CUresult (CUDAAPI *)(CUdeviceptr, CUdeviceptr, size_t, CUstream);
    using MemsetD8Fn       = CUresult (CUDAAPI *)(CUdeviceptr, unsigned char, size_t);
    using MemsetD8AsyncFn  = CUresult (CUDAAPI *)(CUdeviceptr, unsigned char, size_t, CUstream);
    using MemsetD32Fn      = CUresult (CUDAAPI *)(CUdeviceptr, unsigned int, size_t);
    using MemsetD32AsyncFn = CUresult (CUDAAPI *)(CUdeviceptr, unsigned int, size_t, CUstream);
    using ModLoadExFn      = CUresult (CUDAAPI *)(CUmodule*, const void*, unsigned int, CUjit_option*, void**);
    using ModUnloadFn      = CUresult (CUDAAPI *)(CUmodule);
    using ModGetFuncFn     = CUresult (CUDAAPI *)(CUfunction*, CUmodule, const char*);
    using ModGetGlobalFn   = CUresult (CUDAAPI *)(CUdeviceptr*, size_t*, CUmodule, const char*);
    using LaunchKernelFn   = CUresult (CUDAAPI *)(CUfunction, unsigned int, unsigned int, unsigned int,
                                                  unsigned int, unsigned int, unsigned int, unsigned int,
                                                  CUstream, void**, void**);

    MemMapFn         mem_map           = nullptr;
    MemUnmapFn       mem_unmap         = nullptr;
    MemSetAccessFn   mem_set_access    = nullptr;
    HtoDFn           memcpy_htod       = nullptr;
    HtoDAsyncFn      memcpy_htod_async = nullptr;
    DtoHFn           memcpy_dtoh       = nullptr;
    DtoHAsyncFn      memcpy_dtoh_async = nullptr;
    DtoDFn           memcpy_dtod       = nullptr;
    DtoDAsyncFn      memcpy_dtod_async = nullptr;
    MemsetD8Fn       memset_d8         = nullptr;
    MemsetD8AsyncFn  memset_d8_async   = nullptr;
    MemsetD32Fn      memset_d32        = nullptr;
    MemsetD32AsyncFn memset_d32_async  = nullptr;
    ModLoadExFn      mod_load_ex       = nullptr;
    ModUnloadFn      mod_unload        = nullptr;
    ModGetFuncFn     mod_get_func      = nullptr;
    ModGetGlobalFn   mod_get_global    = nullptr;
    LaunchKernelFn   launch_kernel     = nullptr;
};

DriverDispatch build_driver_dispatch(bool bypass_interposed_symbols) {
    DriverDispatch d;
    if (bypass_interposed_symbols) {
        d.mem_map           = resolve_real_libcuda_sym<DriverDispatch::MemMapFn>("cuMemMap");
        d.mem_unmap         = resolve_real_libcuda_sym<DriverDispatch::MemUnmapFn>("cuMemUnmap");
        d.mem_set_access    = resolve_real_libcuda_sym<DriverDispatch::MemSetAccessFn>("cuMemSetAccess");
        d.memcpy_htod       = resolve_real_libcuda_sym<DriverDispatch::HtoDFn>("cuMemcpyHtoD_v2", "cuMemcpyHtoD");
        d.memcpy_htod_async = resolve_real_libcuda_sym<DriverDispatch::HtoDAsyncFn>("cuMemcpyHtoDAsync_v2", "cuMemcpyHtoDAsync");
        d.memcpy_dtoh       = resolve_real_libcuda_sym<DriverDispatch::DtoHFn>("cuMemcpyDtoH_v2", "cuMemcpyDtoH");
        d.memcpy_dtoh_async = resolve_real_libcuda_sym<DriverDispatch::DtoHAsyncFn>("cuMemcpyDtoHAsync_v2", "cuMemcpyDtoHAsync");
        d.memcpy_dtod       = resolve_real_libcuda_sym<DriverDispatch::DtoDFn>("cuMemcpyDtoD_v2", "cuMemcpyDtoD");
        d.memcpy_dtod_async = resolve_real_libcuda_sym<DriverDispatch::DtoDAsyncFn>("cuMemcpyDtoDAsync_v2", "cuMemcpyDtoDAsync");
        d.memset_d8         = resolve_real_libcuda_sym<DriverDispatch::MemsetD8Fn>("cuMemsetD8_v2", "cuMemsetD8");
        d.memset_d8_async   = resolve_real_libcuda_sym<DriverDispatch::MemsetD8AsyncFn>("cuMemsetD8Async");
        d.memset_d32        = resolve_real_libcuda_sym<DriverDispatch::MemsetD32Fn>("cuMemsetD32_v2", "cuMemsetD32");
        d.memset_d32_async  = resolve_real_libcuda_sym<DriverDispatch::MemsetD32AsyncFn>("cuMemsetD32Async");
        d.mod_load_ex       = resolve_real_libcuda_sym<DriverDispatch::ModLoadExFn>("cuModuleLoadDataEx");
        d.mod_unload        = resolve_real_libcuda_sym<DriverDispatch::ModUnloadFn>("cuModuleUnload");
        d.mod_get_func      = resolve_real_libcuda_sym<DriverDispatch::ModGetFuncFn>("cuModuleGetFunction");
        d.mod_get_global    = resolve_real_libcuda_sym<DriverDispatch::ModGetGlobalFn>("cuModuleGetGlobal_v2", "cuModuleGetGlobal");
        d.launch_kernel     = resolve_real_libcuda_sym<DriverDispatch::LaunchKernelFn>("cuLaunchKernel");
    } else {
        d.mem_map           = &cuMemMap;
        d.mem_unmap         = &cuMemUnmap;
        d.mem_set_access    = &cuMemSetAccess;
        d.memcpy_htod       = &cuMemcpyHtoD;
        d.memcpy_htod_async = &cuMemcpyHtoDAsync;
        d.memcpy_dtoh       = &cuMemcpyDtoH;
        d.memcpy_dtoh_async = &cuMemcpyDtoHAsync;
        d.memcpy_dtod       = &cuMemcpyDtoD;
        d.memcpy_dtod_async = &cuMemcpyDtoDAsync;
        d.memset_d8         = &cuMemsetD8;
        d.memset_d8_async   = &cuMemsetD8Async;
        d.memset_d32        = &cuMemsetD32;
        d.memset_d32_async  = &cuMemsetD32Async;
        d.mod_load_ex       = &cuModuleLoadDataEx;
        d.mod_unload        = &cuModuleUnload;
        d.mod_get_func      = &cuModuleGetFunction;
        d.mod_get_global    = &cuModuleGetGlobal;
        d.launch_kernel     = &cuLaunchKernel;
    }
    return d;
}

class RealCudaDriverAdapter final : public CudaDriverPort {
public:
    explicit RealCudaDriverAdapter(bool bypass_interposed_symbols)
        : dispatch_(build_driver_dispatch(bypass_interposed_symbols)) {}

    ~RealCudaDriverAdapter() override {
        try {
            uint64_t* ring = u64_ring_.exchange(nullptr, std::memory_order_acq_rel);
            if (ring != nullptr) {
                host_free_pinned(ring);
            }
        } catch (...) {
            // Never throw from destructor (e.g. during CUDA driver shutdown at process exit)
        }
    }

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

    int detect_compute_arch(int device_ordinal) override {
        if (cuInit(0) != CUDA_SUCCESS) return 80;
        CUdevice dev = 0;
        if (cuDeviceGet(&dev, device_ordinal) != CUDA_SUCCESS) return 80;
        int major = 8;
        int minor = 0;
        if (cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev) != CUDA_SUCCESS ||
            cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev) != CUDA_SUCCESS) {
            return 80;
        }
        return major * 10 + minor;
    }

    std::string error_name(int rc) override {
        const char* name = nullptr;
        if (cuGetErrorName(static_cast<CUresult>(rc), &name) == CUDA_SUCCESS && name != nullptr) {
            return std::string(name);
        }
        return "CUDA_ERROR_" + std::to_string(rc);
    }

    int synchronize_context() override {
        return static_cast<int>(cuCtxSynchronize());
    }

    void synchronize_stream(void* stream) override {
        KG_CU_CHECK(cuStreamSynchronize(reinterpret_cast<CUstream>(stream)));
    }

    int synchronize_stream_rc(void* stream) override {
        return static_cast<int>(cuStreamSynchronize(reinterpret_cast<CUstream>(stream)));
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

    void mem_map(uint64_t va, size_t bytes, uint64_t handle) override {
        KG_CU_CHECK(dispatch_.mem_map
                        ? dispatch_.mem_map(static_cast<CUdeviceptr>(va), bytes, 0,
                                            static_cast<CUmemGenericAllocationHandle>(handle), 0)
                        : CUDA_ERROR_NOT_INITIALIZED);
    }

    void mem_unmap(uint64_t va, size_t bytes) override {
        if (dispatch_.mem_unmap) {
            dispatch_.mem_unmap(static_cast<CUdeviceptr>(va), bytes);
        }
    }

    void mem_set_access(int cu_device, uint64_t va, size_t bytes, uint32_t kg_perms) override {
        CUmemAccessDesc desc{};
        desc.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        desc.location.id = cu_device;
        desc.flags = perms_to_cu_flags(kg_perms);
        CUresult sres = dispatch_.mem_set_access
                            ? dispatch_.mem_set_access(static_cast<CUdeviceptr>(va), bytes, &desc, 1)
                            : CUDA_ERROR_NOT_INITIALIZED;
        if (sres == CUDA_ERROR_NOT_SUPPORTED && kg_perms == KG_PERM_READ) {
            // Never silently downgrade hardware PROT_READ to PROT_READWRITE while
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
        KG_CU_CHECK(dispatch_.memcpy_htod_async
                        ? dispatch_.memcpy_htod_async(static_cast<CUdeviceptr>(dst_dev), src_host, bytes,
                                                      reinterpret_cast<CUstream>(stream))
                        : CUDA_ERROR_NOT_INITIALIZED);
    }

    void memcpy_dtoh_async(void* dst_host, uint64_t src_dev, size_t bytes, void* stream) override {
        if (bytes == 0) return;
        KG_CU_CHECK(dispatch_.memcpy_dtoh_async
                        ? dispatch_.memcpy_dtoh_async(dst_host, static_cast<CUdeviceptr>(src_dev), bytes,
                                                      reinterpret_cast<CUstream>(stream))
                        : CUDA_ERROR_NOT_INITIALIZED);
    }

    void write_u64_async(uint64_t dst_dev, uint64_t value, void* stream) override {
        if (stream != nullptr && is_stream_capturing(stream)) {
            // During CUDA Graph capture, host source pointer is captured into the graph node.
            // Use a bounded capture slab (freed in destructor, deduplicated by value) so normal
            // ring wrap-around never overwrites captured host pointers and memory stays bounded.
            const uint64_t* src = stage_captured_u64(value);
            memcpy_htod(dst_dev, src, sizeof(uint64_t), stream);
            return;
        }
        uint64_t* ring = ensure_u64_ring();
        if (ring != nullptr) {
            const uint32_t slot = u64_ring_cursor_.fetch_add(1, std::memory_order_relaxed) & (U64_RING_SLOTS - 1u);
            ring[slot] = value;
            if (u64_ring_cu_pinned_.load(std::memory_order_relaxed)) {
                memcpy_htod_async(dst_dev, &ring[slot], sizeof(uint64_t), stream);
            } else {
                memcpy_htod(dst_dev, &ring[slot], sizeof(uint64_t), stream);
            }
            return;
        }
        memcpy_htod(dst_dev, &value, sizeof(uint64_t), stream);
    }

    void memcpy_htod(uint64_t dst_dev, const void* src_host, size_t bytes, void* stream) override {
        if (bytes == 0) return;
        if (stream) {
            KG_CU_CHECK(dispatch_.memcpy_htod_async
                            ? dispatch_.memcpy_htod_async(static_cast<CUdeviceptr>(dst_dev), src_host, bytes,
                                                          reinterpret_cast<CUstream>(stream))
                            : CUDA_ERROR_NOT_INITIALIZED);
        } else {
            KG_CU_CHECK(dispatch_.memcpy_htod
                            ? dispatch_.memcpy_htod(static_cast<CUdeviceptr>(dst_dev), src_host, bytes)
                            : CUDA_ERROR_NOT_INITIALIZED);
        }
    }

    void memcpy_dtoh(void* dst_host, uint64_t src_dev, size_t bytes, void* stream) override {
        if (bytes == 0) return;
        if (stream) {
            KG_CU_CHECK(dispatch_.memcpy_dtoh_async
                            ? dispatch_.memcpy_dtoh_async(dst_host, static_cast<CUdeviceptr>(src_dev), bytes,
                                                          reinterpret_cast<CUstream>(stream))
                            : CUDA_ERROR_NOT_INITIALIZED);
        } else {
            KG_CU_CHECK(dispatch_.memcpy_dtoh
                            ? dispatch_.memcpy_dtoh(dst_host, static_cast<CUdeviceptr>(src_dev), bytes)
                            : CUDA_ERROR_NOT_INITIALIZED);
        }
    }

    void memcpy_dtod(uint64_t dst_dev, uint64_t src_dev, size_t bytes, void* stream) override {
        if (bytes == 0) return;
        if (stream) {
            KG_CU_CHECK(dispatch_.memcpy_dtod_async
                            ? dispatch_.memcpy_dtod_async(static_cast<CUdeviceptr>(dst_dev),
                                                          static_cast<CUdeviceptr>(src_dev), bytes,
                                                          reinterpret_cast<CUstream>(stream))
                            : CUDA_ERROR_NOT_INITIALIZED);
        } else {
            KG_CU_CHECK(dispatch_.memcpy_dtod
                            ? dispatch_.memcpy_dtod(static_cast<CUdeviceptr>(dst_dev),
                                                    static_cast<CUdeviceptr>(src_dev), bytes)
                            : CUDA_ERROR_NOT_INITIALIZED);
        }
    }

    void memset_d8(uint64_t dst_dev, uint8_t value, size_t bytes, void* stream) override {
        if (bytes == 0) return;
        if (stream) {
            KG_CU_CHECK(dispatch_.memset_d8_async
                            ? dispatch_.memset_d8_async(static_cast<CUdeviceptr>(dst_dev), value, bytes,
                                                        reinterpret_cast<CUstream>(stream))
                            : CUDA_ERROR_NOT_INITIALIZED);
        } else {
            KG_CU_CHECK(dispatch_.memset_d8
                            ? dispatch_.memset_d8(static_cast<CUdeviceptr>(dst_dev), value, bytes)
                            : CUDA_ERROR_NOT_INITIALIZED);
        }
    }

    void memset_d32(uint64_t dst_dev, uint32_t value, size_t count_words, void* stream) override {
        if (count_words == 0) return;
        if (stream) {
            KG_CU_CHECK(dispatch_.memset_d32_async
                            ? dispatch_.memset_d32_async(static_cast<CUdeviceptr>(dst_dev), value, count_words,
                                                         reinterpret_cast<CUstream>(stream))
                            : CUDA_ERROR_NOT_INITIALIZED);
        } else {
            KG_CU_CHECK(dispatch_.memset_d32
                            ? dispatch_.memset_d32(static_cast<CUdeviceptr>(dst_dev), value, count_words)
                            : CUDA_ERROR_NOT_INITIALIZED);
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
        CUresult r = dispatch_.mod_load_ex
                         ? dispatch_.mod_load_ex(&mod, image, 2, opts, vals)
                         : CUDA_ERROR_NOT_INITIALIZED;
        if (r != CUDA_SUCCESS) {
            const char* ename = nullptr;
            cuGetErrorName(r, &ename);
            throw std::runtime_error(std::string("cuModuleLoadDataEx failed (") +
                                     (ename ? ename : "ERR") + "): " + err_log);
        }
        return reinterpret_cast<uint64_t>(mod);
    }

    void module_unload(uint64_t mod_handle) override {
        if (mod_handle == 0) return;
        {
            std::lock_guard<std::mutex> lk(smem_mu_);
            auto mit = mod_to_fns_.find(mod_handle);
            if (mit != mod_to_fns_.end()) {
                for (uint64_t fn_h : mit->second) {
                    smem_optin_cache_.erase(fn_h);
                }
                mod_to_fns_.erase(mit);
            }
        }
        if (dispatch_.mod_unload) {
            dispatch_.mod_unload(reinterpret_cast<CUmodule>(mod_handle));
        }
    }

    uint64_t module_get_function(uint64_t mod_handle, const std::string& func_name) override {
        CUfunction fn = nullptr;
        CUresult r = dispatch_.mod_get_func
                         ? dispatch_.mod_get_func(&fn, reinterpret_cast<CUmodule>(mod_handle), func_name.c_str())
                         : CUDA_ERROR_NOT_INITIALIZED;
        if (r != CUDA_SUCCESS || !fn) {
            throw std::runtime_error("cuModuleGetFunction failed for: " + func_name);
        }
        const uint64_t fn_h = reinterpret_cast<uint64_t>(fn);
        {
            std::lock_guard<std::mutex> lk(smem_mu_);
            mod_to_fns_[mod_handle].push_back(fn_h);
        }
        return fn_h;
    }

    uint64_t module_get_global(uint64_t mod_handle, const std::string& sym_name, size_t* out_bytes) override {
        CUdeviceptr dptr = 0;
        size_t sz = 0;
        KG_CU_CHECK(dispatch_.mod_get_global
                        ? dispatch_.mod_get_global(&dptr, &sz, reinterpret_cast<CUmodule>(mod_handle), sym_name.c_str())
                        : CUDA_ERROR_NOT_INITIALIZED);
        if (out_bytes) *out_bytes = sz;
        return static_cast<uint64_t>(dptr);
    }

    void func_set_max_dynamic_smem(uint64_t fn_handle, uint32_t bytes) override {
        if (fn_handle == 0 || bytes < 40960u) return;
        {
            std::lock_guard<std::mutex> lk(smem_mu_);
            auto it = smem_optin_cache_.find(fn_handle);
            if (it != smem_optin_cache_.end() && it->second >= bytes) {
                return;
            }
        }
        CUfunction fn = reinterpret_cast<CUfunction>(fn_handle);
        int static_smem = 0;
        cuFuncGetAttribute(&static_smem, CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, fn);
        if (static_cast<int>(bytes) + static_smem <= 49152) {
            std::lock_guard<std::mutex> lk(smem_mu_);
            auto& cached = smem_optin_cache_[fn_handle];
            if (cached < bytes) cached = bytes;
            return;
        }
        int max_optin = 0;
        CUdevice dev = 0;
        if (cuCtxGetDevice(&dev) == CUDA_SUCCESS) {
            cuDeviceGetAttribute(&max_optin, CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN, dev);
        }
        int avail_dyn = (max_optin > static_smem) ? (max_optin - static_smem) : static_cast<int>(bytes);
        int req_dyn = static_cast<int>(bytes);
        if (req_dyn <= avail_dyn) {
            if (cuFuncSetAttribute(fn, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, req_dyn) == CUDA_SUCCESS) {
                std::lock_guard<std::mutex> lk(smem_mu_);
                auto& cached = smem_optin_cache_[fn_handle];
                if (cached < bytes) cached = bytes;
            }
        }
    }

    int launch_kernel(uint64_t fn_handle,
                      const LaunchDims& dims,
                      void* stream,
                      void** kernel_params,
                      void** extra) override {
        CUfunction fn = reinterpret_cast<CUfunction>(fn_handle);
        // Automatically opt in max dynamic shared memory when kernel dynamic + static smem > 48 KiB
        // (accounts for both dynamic shared memory and KernelGuard's static soft-barrier shared memory!).
        if (dims.shared_mem_bytes >= 40960u && fn_handle != 0) {
            func_set_max_dynamic_smem(fn_handle, dims.shared_mem_bytes);
        }
        CUresult r = dispatch_.launch_kernel
                         ? dispatch_.launch_kernel(fn,
                                                   dims.grid_x, dims.grid_y, dims.grid_z,
                                                   dims.block_x, dims.block_y, dims.block_z,
                                                   dims.shared_mem_bytes,
                                                   reinterpret_cast<CUstream>(stream),
                                                   kernel_params, extra)
                         : CUDA_ERROR_NOT_INITIALIZED;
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
    static constexpr uint32_t U64_RING_SLOTS = 4096u;
    static constexpr size_t U64_CAPTURE_SLAB_SLOTS = 4096u;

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

    uint64_t* ensure_u64_ring() {
        uint64_t* ring = u64_ring_.load(std::memory_order_acquire);
        if (ring != nullptr) return ring;
        std::lock_guard<std::mutex> lk(u64_ring_mu_);
        ring = u64_ring_.load(std::memory_order_relaxed);
        if (ring != nullptr) return ring;
        void* p = host_alloc_pinned(static_cast<size_t>(U64_RING_SLOTS) * sizeof(uint64_t));
        if (!p) return nullptr;
        std::memset(p, 0, static_cast<size_t>(U64_RING_SLOTS) * sizeof(uint64_t));
        bool is_cu_pinned = false;
        {
            std::lock_guard<std::mutex> plk(pinned_mu_);
            is_cu_pinned = (pinned_ptrs_.count(p) > 0);
        }
        u64_ring_cu_pinned_.store(is_cu_pinned, std::memory_order_relaxed);
        ring = static_cast<uint64_t*>(p);
        u64_ring_.store(ring, std::memory_order_release);
        return ring;
    }

    const uint64_t* stage_captured_u64(uint64_t value) {
        std::lock_guard<std::mutex> lk(u64_capture_mu_);
        if (!u64_capture_slab_) {
            u64_capture_slab_ = std::make_unique<uint64_t[]>(U64_CAPTURE_SLAB_SLOTS);
            u64_capture_occupied_.fill(false);
        }
        auto it = u64_capture_dedup_.find(value);
        if (it != u64_capture_dedup_.end()) {
            return &u64_capture_slab_[it->second];
        }
        const size_t slot = u64_capture_cursor_ % U64_CAPTURE_SLAB_SLOTS;
        ++u64_capture_cursor_;
        if (u64_capture_occupied_[slot]) {
            const uint64_t old_val = u64_capture_slab_[slot];
            auto oit = u64_capture_dedup_.find(old_val);
            if (oit != u64_capture_dedup_.end() && oit->second == slot) {
                u64_capture_dedup_.erase(oit);
            }
        }
        u64_capture_slab_[slot] = value;
        u64_capture_occupied_[slot] = true;
        u64_capture_dedup_[value] = slot;
        return &u64_capture_slab_[slot];
    }

    DriverDispatch dispatch_;
    int last_device_ordinal_ = 0;

    std::mutex pinned_mu_;
    std::unordered_set<void*> pinned_ptrs_;

    std::mutex smem_mu_;
    std::unordered_map<uint64_t, uint32_t> smem_optin_cache_;
    std::unordered_map<uint64_t, std::vector<uint64_t>> mod_to_fns_;

    std::mutex u64_ring_mu_;
    std::atomic<uint64_t*> u64_ring_{nullptr};
    std::atomic<bool> u64_ring_cu_pinned_{false};
    std::atomic<uint32_t> u64_ring_cursor_{0};

    std::mutex u64_capture_mu_;
    std::unique_ptr<uint64_t[]> u64_capture_slab_;
    std::array<bool, U64_CAPTURE_SLAB_SLOTS> u64_capture_occupied_{};
    std::unordered_map<uint64_t, size_t> u64_capture_dedup_;
    size_t u64_capture_cursor_ = 0;
};

} // namespace

std::shared_ptr<CudaDriverPort> create_default_cuda_driver_port(bool bypass_interposed_symbols) {
    return std::make_shared<RealCudaDriverAdapter>(bypass_interposed_symbols);
}

} // namespace kernelguard
