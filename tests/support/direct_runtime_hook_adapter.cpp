#include "direct_runtime_hook_adapter.hpp"

namespace kernelguard {

DirectRuntimeHookAdapter::DirectRuntimeHookAdapter(SandboxRuntime& rt) : rt_(rt) {}

bool DirectRuntimeHookAdapter::is_enabled() const { return rt_.is_enabled(); }

void DirectRuntimeHookAdapter::set_enabled(bool enabled) {
    if (!enabled && rt_.session_active()) return;
    rt_.set_enabled(enabled);
}

bool DirectRuntimeHookAdapter::is_session_active() const { return rt_.session_active(); }

bool DirectRuntimeHookAdapter::is_circuit_broken() const { return rt_.is_session_circuit_broken(); }

void DirectRuntimeHookAdapter::set_sace_enabled(bool enabled) {
    if (rt_.session_active()) return;
    rt_.set_sace_enabled(enabled);
}

void DirectRuntimeHookAdapter::set_allow_vprintf(bool enabled) {
    if (rt_.session_active()) return;
    rt_.set_allow_vprintf(enabled);
}

void DirectRuntimeHookAdapter::set_vmm_alloc_mode(bool enabled) {
    if (rt_.session_active()) return;
    rt_.set_vmm_alloc_mode(enabled);
}

void DirectRuntimeHookAdapter::set_slab_alloc_mode(bool enabled, size_t max_suballoc_bytes) {
    if (rt_.session_active()) return;
    rt_.set_slab_suballoc_mode(enabled, max_suballoc_bytes > 0 ? max_suballoc_bytes : 256ULL * 1024ULL);
}

void DirectRuntimeHookAdapter::set_canary_alloc_mode(bool enabled) {
    if (rt_.session_active()) return;
    rt_.set_canary_alloc_mode(enabled);
}

void DirectRuntimeHookAdapter::set_capture_fatbins(bool enabled) {
    if (rt_.session_active()) return;
    rt_.set_capture_fatbins(enabled);
}

void DirectRuntimeHookAdapter::set_allow_verified_cubin(bool allow, uint64_t session_token) {
    if (!allow) {
        allow_verified_cubin_ = false;
        return;
    }
    if (rt_.session_active() && !rt_.is_session_token_authorized(session_token, true)) {
        return;
    }
    allow_verified_cubin_ = true;
}

uint64_t DirectRuntimeHookAdapter::begin_session(uint64_t cycle_budget,
                                                 bool write_only,
                                                 bool enable_sace,
                                                 bool use_token) {
    if (use_token) {
        return rt_.begin_session_with_token(cycle_budget, write_only, enable_sace);
    }
    if (rt_.session_active()) return 0ULL;
    rt_.begin_session(cycle_budget, write_only, enable_sace);
    return 0ULL;
}

uint64_t DirectRuntimeHookAdapter::register_region(uint64_t ptr,
                                                   size_t bytes,
                                                   uint32_t perms,
                                                   const std::string& name,
                                                   bool is_ref,
                                                   uint64_t session_token) {
    if (!rt_.is_session_token_authorized(session_token, true)) return 0ULL;
    return rt_.register_session_region(ptr, bytes, perms, name, is_ref);
}

uint64_t DirectRuntimeHookAdapter::alloc_ref_copy(uint64_t src_ptr,
                                                  size_t bytes,
                                                  const std::string& name,
                                                  uint64_t session_token) {
    if (!rt_.is_session_token_authorized(session_token, true)) return 0ULL;
    return rt_.alloc_session_ref_copy(src_ptr, bytes, name);
}

bool DirectRuntimeHookAdapter::is_hw_locked_ref(uint64_t ptr) const {
    return rt_.is_hw_locked_ref_ptr(ptr);
}

bool DirectRuntimeHookAdapter::is_dedicated_vmm_ptr(uint64_t ptr) const {
    return rt_.is_dedicated_vmm_ptr(ptr);
}

void DirectRuntimeHookAdapter::clear_regions() {
    if (rt_.session_active()) return;
    rt_.clear_session_regions();
}

uint64_t DirectRuntimeHookAdapter::regions_epoch() const { return rt_.session_regions_epoch(); }

RegionSnapshot DirectRuntimeHookAdapter::session_regions() const { return rt_.session_region_snapshot(); }

uint64_t DirectRuntimeHookAdapter::upload_triton_ctx(const KernelGuardCtx& ctx,
                                                     uint64_t stream_handle,
                                                     uint64_t session_token) {
    if (!rt_.is_session_token_authorized(session_token, true)) return 0ULL;
    return rt_.upload_prepared_triton_ctx(ctx, stream_handle);
}

void DirectRuntimeHookAdapter::audit_triton_ctx(uint64_t dctx, uint64_t stream_handle) {
    rt_.audit_triton_ctx(dctx, stream_handle);
}

void DirectRuntimeHookAdapter::record_observed_stream(uint64_t stream_handle) {
    rt_.record_observed_stream(reinterpret_cast<void*>(static_cast<uintptr_t>(stream_handle)));
}

FaultReport DirectRuntimeHookAdapter::end_session(uint64_t session_token) {
    FaultReport rep{};
    rt_.end_session_with_token(session_token, true, rep);
    return rep;
}

std::string DirectRuntimeHookAdapter::last_fault_detail() const { return rt_.last_session_fault_detail(); }

RewriteStats DirectRuntimeHookAdapter::session_cuda_stats() const { return rt_.session_cuda_rewrite_stats(); }

uint64_t DirectRuntimeHookAdapter::intercepted_launch_count() const { return rt_.intercepted_launch_count(); }

uint64_t DirectRuntimeHookAdapter::rewritten_module_count() const { return rt_.rewritten_module_count(); }

uint32_t DirectRuntimeHookAdapter::check_canaries(uint32_t* out_checked_blocks) {
    return rt_.check_canaries(out_checked_blocks);
}

void DirectRuntimeHookAdapter::clear_canaries() {
    if (rt_.session_active()) return;
    rt_.clear_canaries();
}

void DirectRuntimeHookAdapter::get_dispatch_stats(uint64_t& fast,
                                                  uint64_t& wd,
                                                  uint64_t& checked,
                                                  uint64_t& misses) const {
    auto ds = rt_.dispatch_stats();
    fast = ds.fast;
    wd = ds.watchdog;
    checked = ds.checked;
    misses = ds.precondition_misses;
}

void DirectRuntimeHookAdapter::reset_dispatch_stats() { rt_.reset_dispatch_stats(); }

void DirectRuntimeHookAdapter::enable_kernel_timing(bool enabled) { rt_.enable_kernel_timing(enabled); }

void DirectRuntimeHookAdapter::reset_kernel_timing() { rt_.reset_kernel_timing(); }

double DirectRuntimeHookAdapter::consume_kernel_time_ms(uint32_t* out_launch_count) {
    return rt_.consume_kernel_time_ms(out_launch_count);
}

uint64_t DirectRuntimeHookAdapter::pluggable_malloc(size_t bytes, int device, uint64_t stream_handle) {
    void* p = rt_.pluggable_malloc(bytes, device, reinterpret_cast<void*>(static_cast<uintptr_t>(stream_handle)));
    return static_cast<uint64_t>(reinterpret_cast<uintptr_t>(p));
}

void DirectRuntimeHookAdapter::pluggable_free(uint64_t ptr, size_t bytes, int device, uint64_t stream_handle) {
    rt_.pluggable_free(reinterpret_cast<void*>(static_cast<uintptr_t>(ptr)),
                       bytes, device,
                       reinterpret_cast<void*>(static_cast<uintptr_t>(stream_handle)));
}

} // namespace kernelguard
