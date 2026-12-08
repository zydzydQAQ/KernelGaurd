#pragma once

#include "kernelguard/kernel_launcher.hpp"
#include "kernelguard/sandbox_runtime.hpp"

#include <cstddef>
#include <cstdint>
#include <string>

namespace kernelguard {

// Test-only in-process SessionHookPort adapter backed by SandboxRuntime& for deterministic CPU tests.
// Intentionally isolated under tests/support/ so production headers stay clean.
class DirectRuntimeHookAdapter final : public SessionHookPort {
public:
    explicit DirectRuntimeHookAdapter(SandboxRuntime& rt);

    bool is_attached() const override { return true; }
    bool is_enabled() const override;
    void set_enabled(bool enabled) override;
    bool is_session_active() const override;
    bool is_circuit_broken() const override;
    void set_sace_enabled(bool enabled) override;
    void set_allow_vprintf(bool enabled) override;
    void set_vmm_alloc_mode(bool enabled) override;
    void set_slab_alloc_mode(bool enabled, size_t max_suballoc_bytes) override;
    void set_canary_alloc_mode(bool enabled) override;
    void set_capture_fatbins(bool enabled) override;
    void set_allow_verified_cubin(bool allow, uint64_t session_token = 0) override;

    uint64_t begin_session(uint64_t cycle_budget, bool write_only, bool enable_sace, bool use_token = true) override;
    uint64_t register_region(uint64_t ptr,
                             size_t bytes,
                             uint32_t perms,
                             const std::string& name,
                             bool is_ref,
                             uint64_t session_token = 0) override;
    uint64_t alloc_ref_copy(uint64_t src_ptr,
                            size_t bytes,
                            const std::string& name,
                            uint64_t session_token = 0) override;
    bool is_hw_locked_ref(uint64_t ptr) const override;
    bool is_dedicated_vmm_ptr(uint64_t ptr) const override;
    void clear_regions() override;

    uint64_t regions_epoch() const override;
    RegionSnapshot session_regions() const override;
    uint64_t upload_triton_ctx(const KernelGuardCtx& ctx,
                               uint64_t stream_handle,
                               uint64_t session_token = 0) override;
    void audit_triton_ctx(uint64_t dctx, uint64_t stream_handle = 0) override;
    void record_observed_stream(uint64_t stream_handle) override;

    FaultReport end_session(uint64_t session_token = 0) override;
    std::string last_fault_detail() const override;
    RewriteStats session_cuda_stats() const override;
    uint64_t intercepted_launch_count() const override;
    uint64_t rewritten_module_count() const override;

    uint32_t check_canaries(uint32_t* out_checked_blocks = nullptr) override;
    void clear_canaries() override;

    void get_dispatch_stats(uint64_t& fast, uint64_t& wd, uint64_t& checked, uint64_t& misses) const override;
    void reset_dispatch_stats() override;

    void enable_kernel_timing(bool enabled) override;
    void reset_kernel_timing() override;
    double consume_kernel_time_ms(uint32_t* out_launch_count = nullptr) override;

    uint64_t pluggable_malloc(size_t bytes, int device = 0, uint64_t stream_handle = 0) override;
    void pluggable_free(uint64_t ptr, size_t bytes, int device = 0, uint64_t stream_handle = 0) override;

private:
    SandboxRuntime& rt_;
    bool allow_verified_cubin_ = false;
};

} // namespace kernelguard
