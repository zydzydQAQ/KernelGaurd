#pragma once

#include "kernelguard/abi.hpp"
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <string>

namespace kernelguard {

// Narrow hardware seam abstracting CUDA Driver VMM, module/symbol loading, events, and kernel launches.
// Zero <cuda.h> dependency so VmmArena, GuardCtxPool, SandboxRuntime, and C++ launchers compile and
// test deterministically on any CPU (test FakeCudaDriverAdapter lives in tests/support/).
class CudaDriverPort {
public:
    virtual ~CudaDriverPort() = default;

    // Context & Device
    virtual void init_device(int device_ordinal, int& out_cu_device, size_t& out_vmm_granularity) = 0;
    virtual int current_device() { return 0; }
    virtual int detect_compute_arch(int device_ordinal) {
        (void)device_ordinal;
        return 80;
    }
    virtual std::string error_name(int rc) { return "CUDA_ERROR_" + std::to_string(rc); }
    virtual int synchronize_context() = 0;
    virtual void synchronize_stream(void* stream) = 0;
    virtual int synchronize_stream_rc(void* stream) {
        try {
            synchronize_stream(stream);
            return 0;
        } catch (...) {
            return -1;
        }
    }
    virtual bool is_stream_capturing(void* stream) {
        (void)stream;
        return false;
    }
    virtual uint64_t stream_capture_id(void* stream) {
        (void)stream;
        return 0;
    }
    virtual void stream_wait_event(void* stream, uint64_t ev_handle) {
        (void)stream;
        (void)ev_handle;
    }

    // VMM Granules & Virtual Address Space
    virtual uint64_t mem_create_granule(int cu_device, size_t granularity) = 0;
    virtual void mem_release_granule(uint64_t handle) = 0;
    virtual uint64_t mem_address_reserve(size_t bytes, size_t alignment) = 0;
    virtual void mem_address_free(uint64_t va_base, size_t bytes) = 0;
    virtual void mem_map(uint64_t va, size_t bytes, uint64_t handle) = 0;
    virtual void mem_unmap(uint64_t va, size_t bytes) = 0;
    virtual void mem_set_access(int cu_device, uint64_t va, size_t bytes, uint32_t kg_perms) = 0;

    // Linear Device Memory & Transfers
    virtual uint64_t mem_alloc(size_t bytes) = 0;
    virtual void mem_free(uint64_t dev_ptr) = 0;
    virtual void* host_alloc_pinned(size_t bytes) {
        return bytes > 0 ? std::malloc(bytes) : nullptr;
    }
    virtual void host_free_pinned(void* ptr) {
        std::free(ptr);
    }
    virtual void memcpy_htod(uint64_t dst_dev, const void* src_host, size_t bytes, void* stream = nullptr) = 0;
    virtual void memcpy_dtoh(void* dst_host, uint64_t src_dev, size_t bytes, void* stream = nullptr) = 0;
    // Always uses async driver DMA (even when stream == nullptr, i.e., legacy stream 0); caller guarantees pinned/persistent host buffer!
    virtual void memcpy_htod_async(uint64_t dst_dev, const void* src_host, size_t bytes, void* stream = nullptr) {
        memcpy_htod(dst_dev, src_host, bytes, stream);
    }
    virtual void memcpy_dtoh_async(void* dst_host, uint64_t src_dev, size_t bytes, void* stream = nullptr) {
        memcpy_dtoh(dst_host, src_dev, bytes, stream);
    }
    virtual void write_u64_async(uint64_t dst_dev, uint64_t value, void* stream = nullptr) {
        memcpy_htod(dst_dev, &value, sizeof(value), stream);
    }
    virtual void memcpy_dtod(uint64_t dst_dev, uint64_t src_dev, size_t bytes, void* stream = nullptr) = 0;
    virtual void memset_d8(uint64_t dst_dev, uint8_t value, size_t bytes, void* stream = nullptr) = 0;
    virtual void memset_d32(uint64_t dst_dev, uint32_t value, size_t count_words, void* stream = nullptr) = 0;

    // Module, Symbol, Kernel Launch & Event Timing
    virtual uint64_t module_load_ptx_or_cubin(const void* image, size_t size_bytes = 0) = 0;
    virtual void module_unload(uint64_t mod_handle) = 0;
    virtual uint64_t module_get_function(uint64_t mod_handle, const std::string& func_name) = 0;
    virtual uint64_t module_get_global(uint64_t mod_handle, const std::string& sym_name, size_t* out_bytes = nullptr) = 0;
    virtual void func_set_max_dynamic_smem(uint64_t fn_handle, uint32_t bytes) {
        (void)fn_handle;
        (void)bytes;
    }
    virtual int launch_kernel(uint64_t fn_handle,
                              const LaunchDims& dims,
                              void* stream,
                              void** kernel_params,
                              void** extra = nullptr) = 0;

    virtual uint64_t event_create() = 0;
    virtual void event_destroy(uint64_t ev_handle) = 0;
    virtual void event_record(uint64_t ev_handle, void* stream) = 0;
    virtual bool event_query_ready(uint64_t ev_handle) {
        (void)ev_handle;
        return true;
    }
    virtual void event_synchronize(uint64_t ev_handle) {
        (void)ev_handle;
    }
    virtual double event_elapsed_ms(uint64_t start_ev, uint64_t end_ev) = 0;
};

// Returns RealCudaDriverAdapter in GPU builds; throws if called without an injected adapter in CPU-only builds.
std::shared_ptr<CudaDriverPort> create_default_cuda_driver_port(bool bypass_interposed_symbols = false);

} // namespace kernelguard
