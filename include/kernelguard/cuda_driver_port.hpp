#pragma once

#include "kernelguard/abi.hpp"
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace kernelguard {

// Narrow hardware seam abstracting CUDA Driver VMM, module/symbol loading, events, and kernel launches.
// Zero <cuda.h> dependency so VmmArena and SandboxRuntime compile and test deterministically on any CPU.
class CudaDriverPort {
public:
    virtual ~CudaDriverPort() = default;

    // Context & Device
    virtual void init_device(int device_ordinal, int& out_cu_device, size_t& out_vmm_granularity) = 0;
    virtual int current_device() { return 0; }
    virtual int synchronize_context() = 0;
    virtual void synchronize_stream(void* stream) = 0;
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
    virtual void memcpy_dtod(uint64_t dst_dev, uint64_t src_dev, size_t bytes, void* stream = nullptr) = 0;
    virtual void memset_d8(uint64_t dst_dev, uint8_t value, size_t bytes, void* stream = nullptr) = 0;
    virtual void memset_d32(uint64_t dst_dev, uint32_t value, size_t count_words, void* stream = nullptr) = 0;

    // Module, Symbol, Kernel Launch & Event Timing
    virtual uint64_t module_load_ptx_or_cubin(const void* image, size_t size_bytes = 0) = 0;
    virtual void module_unload(uint64_t mod_handle) = 0;
    virtual uint64_t module_get_function(uint64_t mod_handle, const std::string& func_name) = 0;
    virtual uint64_t module_get_global(uint64_t mod_handle, const std::string& sym_name, size_t* out_bytes = nullptr) = 0;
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

// Deterministic in-memory CUDA Driver & VMM simulator for fast, GPU-free tests
class FakeCudaDriverAdapter final : public CudaDriverPort {
public:
    explicit FakeCudaDriverAdapter(size_t granularity = 2ULL * 1024ULL * 1024ULL);
    ~FakeCudaDriverAdapter() override = default;

    void init_device(int device_ordinal, int& out_cu_device, size_t& out_vmm_granularity) override;
    int current_device() override;
    void set_current_device(int dev);
    int synchronize_context() override;
    void synchronize_stream(void* stream) override;
    bool is_stream_capturing(void* stream) override;
    uint64_t stream_capture_id(void* stream) override;
    void stream_wait_event(void* stream, uint64_t ev_handle) override;

    uint64_t mem_create_granule(int cu_device, size_t granularity) override;
    void mem_release_granule(uint64_t handle) override;
    uint64_t mem_address_reserve(size_t bytes, size_t alignment) override;
    void mem_address_free(uint64_t va_base, size_t bytes) override;
    void mem_map(uint64_t va, size_t bytes, uint64_t handle) override;
    void mem_unmap(uint64_t va, size_t bytes) override;
    void mem_set_access(int cu_device, uint64_t va, size_t bytes, uint32_t kg_perms) override;

    uint64_t mem_alloc(size_t bytes) override;
    void mem_free(uint64_t dev_ptr) override;
    void memcpy_htod(uint64_t dst_dev, const void* src_host, size_t bytes, void* stream = nullptr) override;
    void memcpy_dtoh(void* dst_host, uint64_t src_dev, size_t bytes, void* stream = nullptr) override;
    void memcpy_dtod(uint64_t dst_dev, uint64_t src_dev, size_t bytes, void* stream = nullptr) override;
    void memset_d8(uint64_t dst_dev, uint8_t value, size_t bytes, void* stream = nullptr) override;
    void memset_d32(uint64_t dst_dev, uint32_t value, size_t count_words, void* stream = nullptr) override;

    uint64_t module_load_ptx_or_cubin(const void* image, size_t size_bytes = 0) override;
    void module_unload(uint64_t mod_handle) override;
    uint64_t module_get_function(uint64_t mod_handle, const std::string& func_name) override;
    uint64_t module_get_global(uint64_t mod_handle, const std::string& sym_name, size_t* out_bytes = nullptr) override;
    int launch_kernel(uint64_t fn_handle,
                      const LaunchDims& dims,
                      void* stream,
                      void** kernel_params,
                      void** extra = nullptr) override;

    uint64_t event_create() override;
    void event_destroy(uint64_t ev_handle) override;
    void event_record(uint64_t ev_handle, void* stream) override;
    bool event_query_ready(uint64_t ev_handle) override;
    void event_synchronize(uint64_t ev_handle) override;
    double event_elapsed_ms(uint64_t start_ev, uint64_t end_ev) override;

    // Inspection & fault-injection helpers for tests
    void set_max_granules(size_t max_granules);
    void set_stream_capturing(void* stream, bool capturing);
    void set_events_pending_until_sync(bool pending);
    uint32_t event_sync_calls() const;
    uint32_t event_query_calls_during_capture() const;
    uint32_t event_sync_calls_during_capture() const;
    uint32_t mem_alloc_calls_during_capture() const;
    std::vector<std::pair<void*, uint64_t>> stream_wait_events() const;
    std::vector<std::pair<const void*, size_t>> captured_htod_sources() const;
    uint32_t query_va_perms(uint64_t addr) const;
    size_t live_granule_count() const;
    size_t active_va_reservations() const;
    size_t loaded_module_count() const;
    std::string last_launched_func_name() const;
    uint64_t last_ctx_global_value(uint64_t mod_handle) const;
    uint64_t last_launched_extra_u64_param(size_t param_idx) const;
    uint32_t synchronize_context_calls() const;
    uint32_t synchronize_stream_calls() const;
    std::vector<std::tuple<uint64_t, size_t, uint32_t>> mem_set_access_log() const;
    void reset_counters();

private:
    uint64_t canonical_mem_key_unlocked(uint64_t va) const;
    struct VaMapping {
        size_t bytes = 0;
        uint64_t handle = 0;
        uint32_t perms = KG_PERM_NONE;
    };

    struct FakeModule {
        std::string ptx;
        std::unordered_map<std::string, uint64_t> globals;
    };

    struct FakeFunc {
        uint64_t mod_handle = 0;
        std::string name;
    };

    mutable std::mutex mu_;
    size_t granularity_;
    size_t max_granules_ = 0;
    uint64_t next_handle_ = 1;
    uint64_t next_va_ = 0x100000000ULL;
    uint64_t next_linear_va_ = 0x800000000ULL;

    std::unordered_set<uint64_t> live_granules_;
    std::map<uint64_t, size_t> va_reservations_;
    std::map<uint64_t, VaMapping> va_mappings_;
    std::map<uint64_t, std::vector<uint8_t>> linear_allocs_;
    std::unordered_map<uint64_t, uint8_t> sparse_mem_;

    std::unordered_map<uint64_t, FakeModule> modules_;
    std::unordered_map<uint64_t, FakeFunc> funcs_;
    std::unordered_set<uint64_t> events_;
    std::unordered_set<uint64_t> pending_events_;
    bool events_pending_until_sync_ = false;
    uint32_t event_sync_calls_ = 0;
    uint32_t event_query_calls_during_capture_ = 0;
    uint32_t event_sync_calls_during_capture_ = 0;
    uint32_t mem_alloc_calls_during_capture_ = 0;
    std::vector<std::pair<void*, uint64_t>> stream_wait_events_;
    std::vector<std::pair<const void*, size_t>> captured_htod_sources_;
    std::vector<std::tuple<uint64_t, size_t, uint32_t>> mem_set_access_log_;
    uint64_t next_capture_id_ = 1;
    std::unordered_map<void*, uint64_t> capturing_streams_;
    std::string last_launched_func_;
    std::vector<uint64_t> last_launched_u64_params_;
    uint32_t sync_ctx_calls_ = 0;
    uint32_t sync_stream_calls_ = 0;
    int current_dev_ = 0;
};

} // namespace kernelguard
