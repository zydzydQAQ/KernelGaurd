#include "hook_internal.hpp"

#include <climits>
#include <cstdlib>
#include <cstring>

namespace kernelguard::interpose {

thread_local int t_in_hook = 0;
thread_local int t_allow_verified_cubin = 0;
thread_local int t_in_cudart_graph_launch = 0;
thread_local int t_in_cudart_graph_exec_child = 0;

void* resolve_next_raw(const char* sym) {
    void* p = dlsym(RTLD_NEXT, sym);
    if (!p) {
        static void* h_cuda = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_NOLOAD);
        if (!h_cuda) h_cuda = dlopen("libcuda.so.1", RTLD_LAZY);
        if (h_cuda) p = dlsym(h_cuda, sym);
    }
    if (!p) {
        static void* h_cudart = nullptr;
        if (!h_cudart) h_cudart = dlopen("libcudart.so", RTLD_LAZY | RTLD_NOLOAD);
        if (!h_cudart) h_cudart = dlopen("libcudart.so.13", RTLD_LAZY | RTLD_NOLOAD);
        if (!h_cudart) h_cudart = dlopen("libcudart.so.12", RTLD_LAZY | RTLD_NOLOAD);
        if (h_cudart) p = dlsym(h_cudart, sym);
    }
    return p;
}

bool is_trusted_system_cuda_caller(void* ret_addr, bool allow_cudart) {
    if (!ret_addr) return false;
    Dl_info dli{};
    if (dladdr(ret_addr, &dli) == 0 || !dli.dli_fname) return false;
    char resolved_buf[PATH_MAX];
    const char* p = realpath(dli.dli_fname, resolved_buf);
    if (!p || p[0] != '/' || std::strstr(p, "..") != nullptr) return false;
    // Reject user/cache/temp paths even if a forged extension mimics a system library basename
    static const char* kUntrustedDirs[] = {
        "/tmp/", "/var/tmp/", "/dev/shm/", "/home/", "/root/.cache/", "/workspace/",
    };
    for (const char* bad : kUntrustedDirs) {
        if (std::strncmp(p, bad, std::strlen(bad)) == 0) return false;
    }
    const bool in_sys_dir =
        (std::strncmp(p, "/usr/", 5) == 0) ||
        (std::strncmp(p, "/lib/", 5) == 0) ||
        (std::strncmp(p, "/lib64/", 7) == 0) ||
        (std::strncmp(p, "/opt/nvidia/", 12) == 0) ||
        (std::strncmp(p, "/opt/conda/", 11) == 0) ||
        (std::strncmp(p, "/opt/triton/", 12) == 0);
    if (!in_sys_dir) return false;
    const char* slash = std::strrchr(p, '/');
    const char* base = slash ? (slash + 1) : p;
    if (!allow_cudart && std::strncmp(base, "libcudart", 9) == 0) {
        return false;
    }
    static const char* kTrustedPrefixes[] = {
        "libcublas", "libcudnn", "libcufft", "libcusolver", "libcusparse",
        "libtorch_cuda", "libc10_cuda", "libnvrtc", "libnccl", "libcudart",
        "libcuda.so", "libnvidia-", "libcurand", "libnvJitLink",
    };
    for (const char* pref : kTrustedPrefixes) {
        if (std::strncmp(base, pref, std::strlen(pref)) == 0) return true;
    }
    return false;
}

} // namespace kernelguard::interpose

namespace {

using kernelguard::FaultReport;
using kernelguard::KernelGuardCtx;
using kernelguard::SandboxRuntime;
using kernelguard::interpose::t_allow_verified_cubin;

uint32_t end_session_shim(uint64_t session_token,
                          bool is_token_api,
                          uint32_t* out_fault_count,
                          uint64_t* out_first_addr,
                          uint32_t* out_first_pc) {
    try {
        FaultReport rep{};
        if (!SandboxRuntime::instance().end_session_with_token(session_token, is_token_api, rep)) {
            if (out_fault_count) *out_fault_count = 0;
            if (out_first_addr) *out_first_addr = 0;
            if (out_first_pc) *out_first_pc = 0;
            return 0;
        }
        if (out_fault_count) *out_fault_count = rep.fault_count;
        if (out_first_addr) *out_first_addr = rep.first_fault_addr;
        if (out_first_pc) *out_first_pc = rep.first_fault_pc_id;
        return rep.fault_bitmap;
    } catch (...) {
        if (out_fault_count) *out_fault_count = 0;
        if (out_first_addr) *out_first_addr = 0;
        if (out_first_pc) *out_first_pc = 0;
        return 0;
    }
}

} // namespace

extern "C" {

// ============================================================================
// Thin C Control Shims Delegating to SandboxRuntime::instance()
// (CSPRNG session-token authority lives directly on SandboxRuntime)
// ============================================================================
void kg_hook_set_active_ctx(uint64_t dev_ctx_ptr) {
    if (dev_ctx_ptr != 0 && SandboxRuntime::instance().session_active()) return;
    SandboxRuntime::set_thread_active_ctx(dev_ctx_ptr);
}

uint64_t kg_hook_get_active_ctx() {
    return SandboxRuntime::get_thread_active_ctx();
}

void kg_hook_set_enabled(int enabled) {
    if (!enabled && SandboxRuntime::instance().session_active()) return;
    SandboxRuntime::instance().set_enabled(enabled != 0);
}

int kg_hook_is_enabled() {
    return SandboxRuntime::instance().is_enabled() ? 1 : 0;
}

int kg_hook_is_session_active() {
    return SandboxRuntime::instance().session_active() ? 1 : 0;
}

void kg_hook_set_sace_enabled(int enabled) {
    if (SandboxRuntime::instance().session_active()) return;
    SandboxRuntime::instance().set_sace_enabled(enabled != 0);
}

void kg_hook_set_allow_vprintf(int enabled) {
    if (SandboxRuntime::instance().session_active()) return;
    SandboxRuntime::instance().set_allow_vprintf(enabled != 0);
}

void kg_hook_set_allow_verified_cubin_token(int allow, uint64_t session_token) {
    if (!allow) {
        t_allow_verified_cubin = 0;
        return;
    }
    if (!SandboxRuntime::instance().is_session_token_authorized(session_token, /*is_token_api=*/true)) {
        return;
    }
    t_allow_verified_cubin = 1;
}

void kg_hook_set_allow_verified_cubin(int allow) {
    if (!allow) {
        t_allow_verified_cubin = 0;
        return;
    }
    if (!SandboxRuntime::instance().is_session_token_authorized(0ULL, /*is_token_api=*/false)) {
        return;
    }
    t_allow_verified_cubin = 1;
}

uint64_t kg_hook_get_rewritten_module_count() {
    return SandboxRuntime::instance().rewritten_module_count();
}

uint64_t kg_hook_get_intercepted_launch_count() {
    return SandboxRuntime::instance().intercepted_launch_count();
}

void kg_hook_get_dispatch_stats(uint64_t* out_fast,
                                uint64_t* out_watchdog,
                                uint64_t* out_checked,
                                uint64_t* out_precond_miss) {
    auto ds = SandboxRuntime::instance().dispatch_stats();
    if (out_fast) *out_fast = ds.fast;
    if (out_watchdog) *out_watchdog = ds.watchdog;
    if (out_checked) *out_checked = ds.checked;
    if (out_precond_miss) *out_precond_miss = ds.precondition_misses;
}

void kg_hook_reset_dispatch_stats() {
    SandboxRuntime::instance().reset_dispatch_stats();
}

void kg_hook_set_vmm_alloc_mode(int enabled) {
    if (SandboxRuntime::instance().session_active()) return;
    SandboxRuntime::instance().set_vmm_alloc_mode(enabled != 0);
}

void kg_hook_set_slab_alloc_mode(int enabled, size_t max_suballoc_bytes) {
    if (SandboxRuntime::instance().session_active()) return;
    SandboxRuntime::instance().set_slab_suballoc_mode(
        enabled != 0, max_suballoc_bytes > 0 ? max_suballoc_bytes : 256ULL * 1024ULL);
}

void kg_hook_set_canary_alloc_mode(int enabled) {
    if (SandboxRuntime::instance().session_active()) return;
    SandboxRuntime::instance().set_canary_alloc_mode(enabled != 0);
}

void kg_hook_set_capture_fatbins(int enabled) {
    if (SandboxRuntime::instance().session_active()) return;
    SandboxRuntime::instance().set_capture_fatbins(enabled != 0);
}

void* kg_vmm_pluggable_malloc(size_t size, int device, void* stream) {
    // Allow C++ exceptions (e.g. OOM on giant broadcast) to propagate to PyTorch's CUDAPluggableAllocator.
    return SandboxRuntime::instance().pluggable_malloc(size, device, stream);
}

void kg_vmm_pluggable_free(void* ptr, size_t size, int device, void* stream) {
    try {
        SandboxRuntime::instance().pluggable_free(ptr, size, device, stream);
    } catch (...) {
    }
}

uint32_t kg_hook_check_canaries(uint32_t* out_checked_blocks) {
    return SandboxRuntime::instance().check_canaries(out_checked_blocks);
}

void kg_hook_clear_canaries() {
    if (SandboxRuntime::instance().session_active()) return;
    SandboxRuntime::instance().clear_canaries();
}

void kg_hook_begin_session(uint64_t cycle_budget, int write_only, int enable_sace) {
    auto& rt = SandboxRuntime::instance();
    if (rt.session_active() || rt.active_session_token() != 0ULL) return;
    rt.begin_session(cycle_budget, write_only != 0, enable_sace != 0);
}

uint64_t kg_hook_begin_session_token(uint64_t cycle_budget, int write_only, int enable_sace) {
    return SandboxRuntime::instance().begin_session_with_token(
        cycle_budget, write_only != 0, enable_sace != 0);
}

uint64_t kg_hook_register_region_token(uint64_t ptr,
                                       size_t bytes,
                                       uint32_t perms,
                                       const char* name,
                                       int is_ref,
                                       uint64_t session_token) {
    auto& rt = SandboxRuntime::instance();
    if (!rt.is_session_token_authorized(session_token, /*is_token_api=*/true)) return 0ULL;
    return rt.register_session_region(
        ptr, bytes, perms, name ? std::string(name) : std::string(), is_ref != 0);
}

uint64_t kg_hook_register_region(uint64_t ptr, size_t bytes, uint32_t perms, const char* name, int is_ref) {
    auto& rt = SandboxRuntime::instance();
    if (!rt.is_session_token_authorized(0ULL, /*is_token_api=*/false)) return 0ULL;
    return rt.register_session_region(
        ptr, bytes, perms, name ? std::string(name) : std::string(), is_ref != 0);
}

uint64_t kg_hook_alloc_ref_copy_token(uint64_t src_ptr,
                                      size_t bytes,
                                      const char* name,
                                      uint64_t session_token) {
    auto& rt = SandboxRuntime::instance();
    if (!rt.is_session_token_authorized(session_token, /*is_token_api=*/true)) return 0ULL;
    try {
        return rt.alloc_session_ref_copy(src_ptr, bytes, name ? std::string(name) : std::string());
    } catch (...) {
        return 0;
    }
}

uint64_t kg_hook_alloc_ref_copy(uint64_t src_ptr, size_t bytes, const char* name) {
    auto& rt = SandboxRuntime::instance();
    if (!rt.is_session_token_authorized(0ULL, /*is_token_api=*/false)) return 0ULL;
    try {
        return rt.alloc_session_ref_copy(src_ptr, bytes, name ? std::string(name) : std::string());
    } catch (...) {
        return 0;
    }
}

int kg_hook_is_hw_locked_ref(uint64_t ptr) {
    return SandboxRuntime::instance().is_hw_locked_ref_ptr(ptr) ? 1 : 0;
}

int kg_hook_is_dedicated_vmm_ptr(uint64_t ptr) {
    return SandboxRuntime::instance().is_dedicated_vmm_ptr(ptr) ? 1 : 0;
}

void kg_hook_clear_regions() {
    if (SandboxRuntime::instance().session_active()) return;
    SandboxRuntime::instance().clear_session_regions();
}

uint64_t kg_hook_prepare_triton_ctx(uint32_t smem_bytes, uint64_t stream_handle) {
    try {
        return SandboxRuntime::instance().prepare_triton_ctx(smem_bytes, stream_handle);
    } catch (...) {
        return 0;
    }
}

uint64_t kg_hook_upload_triton_ctx_token(const void* ctx_ptr, uint64_t stream_handle, uint64_t session_token) {
    if (!ctx_ptr) return 0;
    auto& rt = SandboxRuntime::instance();
    if (!rt.is_session_token_authorized(session_token, /*is_token_api=*/true)) return 0;
    try {
        KernelGuardCtx hctx{};
        std::memcpy(&hctx, ctx_ptr, sizeof(KernelGuardCtx));
        return rt.upload_prepared_triton_ctx(hctx, stream_handle);
    } catch (...) {
        return 0;
    }
}

uint64_t kg_hook_upload_triton_ctx(const void* ctx_ptr, uint64_t stream_handle) {
    if (!ctx_ptr) return 0;
    auto& rt = SandboxRuntime::instance();
    if (!rt.is_session_token_authorized(0ULL, /*is_token_api=*/false)) return 0;
    try {
        KernelGuardCtx hctx{};
        std::memcpy(&hctx, ctx_ptr, sizeof(KernelGuardCtx));
        return rt.upload_prepared_triton_ctx(hctx, stream_handle);
    } catch (...) {
        return 0;
    }
}

uint64_t kg_hook_get_regions_epoch() {
    return SandboxRuntime::instance().session_regions_epoch();
}

size_t kg_hook_get_session_regions(uint64_t* out_bases,
                                   uint64_t* out_sizes,
                                   uint32_t* out_perms,
                                   uint32_t* out_ids,
                                   uint32_t* out_is_ref,
                                   size_t cap) {
    try {
        auto snap = SandboxRuntime::instance().session_region_snapshot();
        size_t n = std::min(cap, snap.regions.size());
        for (size_t i = 0; i < n; ++i) {
            if (out_bases) out_bases[i] = snap.regions[i].base;
            if (out_sizes) out_sizes[i] = snap.regions[i].size;
            if (out_perms) out_perms[i] = snap.regions[i].perms;
            if (out_ids) out_ids[i] = snap.regions[i].id;
            if (out_is_ref) out_is_ref[i] = snap.regions[i].is_ref_ground_truth ? 1u : 0u;
        }
        return snap.regions.size();
    } catch (...) {
        return 0;
    }
}

void kg_hook_audit_triton_ctx(uint64_t dctx) {
    try {
        SandboxRuntime::instance().audit_triton_ctx(dctx, 0);
    } catch (...) {
    }
}

void kg_hook_audit_triton_ctx_on_stream(uint64_t dctx, uint64_t stream_handle) {
    try {
        SandboxRuntime::instance().audit_triton_ctx(dctx, stream_handle);
    } catch (...) {
    }
}

void kg_hook_record_observed_stream(uint64_t stream_handle) {
    SandboxRuntime::instance().record_observed_stream(reinterpret_cast<void*>(stream_handle));
}

int kg_hook_is_circuit_broken() {
    return SandboxRuntime::instance().is_session_circuit_broken() ? 1 : 0;
}

uint32_t kg_hook_end_session(uint32_t* out_fault_count, uint64_t* out_first_addr, uint32_t* out_first_pc) {
    return end_session_shim(0ULL, /*is_token_api=*/false, out_fault_count, out_first_addr, out_first_pc);
}

uint32_t kg_hook_end_session_token(uint64_t session_token,
                                   uint32_t* out_fault_count,
                                   uint64_t* out_first_addr,
                                   uint32_t* out_first_pc) {
    return end_session_shim(session_token, /*is_token_api=*/true, out_fault_count, out_first_addr, out_first_pc);
}

size_t kg_hook_get_last_fault_detail(char* out_buf, size_t buf_cap) {
    std::string d = SandboxRuntime::instance().last_session_fault_detail();
    if (out_buf && buf_cap > 0) {
        size_t n = d.size() < (buf_cap - 1) ? d.size() : (buf_cap - 1);
        for (size_t i = 0; i < n; ++i) out_buf[i] = d[i];
        out_buf[n] = '\0';
    }
    return d.size();
}

void kg_hook_get_session_cuda_stats(uint32_t* out_total_global,
                                    uint32_t* out_total_shared,
                                    uint32_t* out_elim_affine,
                                    uint32_t* out_elim_shared,
                                    uint32_t* out_elim_coalesced,
                                    uint32_t* out_dyn_fast,
                                    uint32_t* out_dyn_scan,
                                    uint32_t* out_bars_kept,
                                    uint32_t* out_bars_soft,
                                    uint32_t* out_loops_inst) {
    auto st = SandboxRuntime::instance().session_cuda_rewrite_stats();
    if (out_total_global)   *out_total_global   = st.total_global_mem_ops;
    if (out_total_shared)   *out_total_shared   = st.total_shared_mem_ops;
    if (out_elim_affine)    *out_elim_affine    = st.eliminated_static_affine;
    if (out_elim_shared)    *out_elim_shared    = st.eliminated_static_shared;
    if (out_elim_coalesced) *out_elim_coalesced = st.eliminated_coalesced;
    if (out_dyn_fast)       *out_dyn_fast       = st.dynamic_fast_checks;
    if (out_dyn_scan)       *out_dyn_scan       = st.dynamic_scan_checks;
    if (out_bars_kept)      *out_bars_kept      = st.uniform_barriers_kept;
    if (out_bars_soft)      *out_bars_soft      = st.soft_barriers_rewritten;
    if (out_loops_inst)     *out_loops_inst     = st.instrumented_loop_backedges;
}

void kg_hook_enable_kernel_timing(int enabled) {
    SandboxRuntime::instance().enable_kernel_timing(enabled != 0);
}

void kg_hook_reset_kernel_timing() {
    SandboxRuntime::instance().reset_kernel_timing();
}

double kg_hook_get_kernel_time_ms(uint32_t* out_launch_count) {
    return SandboxRuntime::instance().consume_kernel_time_ms(out_launch_count);
}

void kg_hook_get_pinned_graph_slot_counts(size_t* out_ctx_slots, size_t* out_region_slots) {
    size_t c = 0, r = 0;
    SandboxRuntime::instance().pinned_graph_slot_counts(c, r);
    if (out_ctx_slots) *out_ctx_slots = c;
    if (out_region_slots) *out_region_slots = r;
}

size_t kg_hook_get_max_audit_window() {
    return SandboxRuntime::instance().max_audit_window();
}

size_t kg_hook_get_current_audit_window() {
    return SandboxRuntime::instance().current_audit_window();
}

} // extern "C"
