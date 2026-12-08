#include "kernelguard/kernel_launcher.hpp"
#include "kernelguard/sandbox_runtime.hpp"

#include <dlfcn.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace kernelguard {

namespace detail {

std::shared_ptr<CudaDriverPort> shared_default_driver_port() {
    static std::mutex mu;
    static std::shared_ptr<CudaDriverPort> cached;
    std::lock_guard<std::mutex> lk(mu);
    if (!cached) {
        cached = create_default_cuda_driver_port(false);
    }
    return cached;
}

std::shared_ptr<SessionHookPort> shared_default_hook_port() {
    static std::shared_ptr<SessionHookPort> cached = create_dlsym_session_hook_port("");
    return cached;
}

static std::atomic<uint64_t> g_sym_override_epoch{1};

void bump_sym_override_epoch() {
    g_sym_override_epoch.fetch_add(1, std::memory_order_release);
}

uint64_t current_sym_override_epoch() {
    return g_sym_override_epoch.load(std::memory_order_acquire);
}

} // namespace detail

namespace {

// ============================================================================
// DlSymSessionHookAdapter: Unified C++ bridge to LD_PRELOAD / dlopen hook .so
// ============================================================================
class DlSymSessionHookAdapter final : public SessionHookPort {
public:
    explicit DlSymSessionHookAdapter(std::string explicit_so_path)
        : explicit_so_path_(std::move(explicit_so_path)) {
        resolve_symbols(true);
    }

    bool is_attached() const override {
        ensure_resolved();
        return attached_.load(std::memory_order_acquire);
    }

    bool is_enabled() const override {
        ensure_resolved();
        return fn_is_enabled_ ? (fn_is_enabled_() != 0) : false;
    }

    void set_enabled(bool enabled) override {
        ensure_resolved();
        if (fn_set_enabled_) fn_set_enabled_(enabled ? 1 : 0);
    }

    bool is_session_active() const override {
        ensure_resolved();
        return fn_is_session_active_ ? (fn_is_session_active_() != 0) : false;
    }

    bool is_circuit_broken() const override {
        ensure_resolved();
        return fn_is_circuit_broken_ ? (fn_is_circuit_broken_() != 0) : false;
    }

    void set_sace_enabled(bool enabled) override {
        ensure_resolved();
        if (fn_set_sace_enabled_) fn_set_sace_enabled_(enabled ? 1 : 0);
    }

    void set_allow_vprintf(bool enabled) override {
        ensure_resolved();
        if (fn_set_allow_vprintf_) fn_set_allow_vprintf_(enabled ? 1 : 0);
    }

    void set_vmm_alloc_mode(bool enabled) override {
        ensure_resolved();
        if (fn_set_vmm_alloc_mode_) fn_set_vmm_alloc_mode_(enabled ? 1 : 0);
    }

    void set_slab_alloc_mode(bool enabled, size_t max_suballoc_bytes) override {
        ensure_resolved();
        if (fn_set_slab_alloc_mode_) fn_set_slab_alloc_mode_(enabled ? 1 : 0, max_suballoc_bytes);
    }

    void set_canary_alloc_mode(bool enabled) override {
        ensure_resolved();
        if (fn_set_canary_alloc_mode_) fn_set_canary_alloc_mode_(enabled ? 1 : 0);
    }

    void set_capture_fatbins(bool enabled) override {
        ensure_resolved();
        if (fn_set_capture_fatbins_) fn_set_capture_fatbins_(enabled ? 1 : 0);
    }

    void set_allow_verified_cubin(bool allow, uint64_t session_token) override {
        ensure_resolved();
        if (fn_allow_cubin_token_) {
            fn_allow_cubin_token_(allow ? 1 : 0, session_token);
        } else if (fn_allow_cubin_) {
            fn_allow_cubin_(allow ? 1 : 0);
        }
    }

    uint64_t pluggable_malloc(size_t bytes, int device, uint64_t stream_handle) override {
        ensure_resolved();
        if (!fn_pluggable_malloc_) return 0ULL;
        void* p = fn_pluggable_malloc_(bytes, device, reinterpret_cast<void*>(static_cast<uintptr_t>(stream_handle)));
        return static_cast<uint64_t>(reinterpret_cast<uintptr_t>(p));
    }

    void pluggable_free(uint64_t ptr, size_t bytes, int device, uint64_t stream_handle) override {
        ensure_resolved();
        if (fn_pluggable_free_) {
            fn_pluggable_free_(reinterpret_cast<void*>(static_cast<uintptr_t>(ptr)),
                               bytes, device,
                               reinterpret_cast<void*>(static_cast<uintptr_t>(stream_handle)));
        }
    }

    uint64_t begin_session(uint64_t cycle_budget,
                           bool write_only,
                           bool enable_sace,
                           bool use_token) override {
        ensure_resolved();
        if (use_token && fn_begin_session_token_) {
            return fn_begin_session_token_(cycle_budget, write_only ? 1 : 0, enable_sace ? 1 : 0);
        }
        if (fn_begin_session_) {
            fn_begin_session_(cycle_budget, write_only ? 1 : 0, enable_sace ? 1 : 0);
        }
        return 0ULL;
    }

    uint64_t register_region(uint64_t ptr,
                             size_t bytes,
                             uint32_t perms,
                             const std::string& name,
                             bool is_ref,
                             uint64_t session_token) override {
        ensure_resolved();
        const char* cname = name.c_str();
        if (fn_register_region_token_) {
            return fn_register_region_token_(ptr, bytes, perms, cname, is_ref ? 1 : 0, session_token);
        }
        if (fn_register_region_) {
            return fn_register_region_(ptr, bytes, perms, cname, is_ref ? 1 : 0);
        }
        return 0ULL;
    }

    uint64_t alloc_ref_copy(uint64_t src_ptr,
                            size_t bytes,
                            const std::string& name,
                            uint64_t session_token) override {
        ensure_resolved();
        const char* cname = name.c_str();
        if (fn_alloc_ref_copy_token_) {
            return fn_alloc_ref_copy_token_(src_ptr, bytes, cname, session_token);
        }
        if (fn_alloc_ref_copy_) {
            return fn_alloc_ref_copy_(src_ptr, bytes, cname);
        }
        return 0ULL;
    }

    bool is_hw_locked_ref(uint64_t ptr) const override {
        ensure_resolved();
        return fn_is_hw_locked_ref_ ? (fn_is_hw_locked_ref_(ptr) != 0) : false;
    }

    bool is_dedicated_vmm_ptr(uint64_t ptr) const override {
        ensure_resolved();
        return fn_is_dedicated_vmm_ptr_ ? (fn_is_dedicated_vmm_ptr_(ptr) != 0) : false;
    }

    void clear_regions() override {
        ensure_resolved();
        if (fn_clear_regions_) fn_clear_regions_();
    }

    uint64_t regions_epoch() const override {
        ensure_resolved();
        return fn_get_regions_epoch_ ? fn_get_regions_epoch_() : 0ULL;
    }

    RegionSnapshot session_regions() const override {
        ensure_resolved();
        RegionSnapshot snap;
        if (!fn_get_session_regions_) return snap;

        size_t cap = 64;
        std::vector<uint64_t> bases;
        std::vector<uint64_t> sizes;
        std::vector<uint32_t> perms;
        std::vector<uint32_t> ids;
        std::vector<uint32_t> is_refs;
        for (;;) {
            bases.resize(cap);
            sizes.resize(cap);
            perms.resize(cap);
            ids.resize(cap);
            is_refs.resize(cap);
            const size_t n = fn_get_session_regions_(
                bases.data(), sizes.data(), perms.data(), ids.data(), is_refs.data(), cap);
            if (n <= cap) {
                snap.regions.resize(n);
                for (size_t i = 0; i < n; ++i) {
                    snap.regions[i] = RegionEntry{
                        bases[i], static_cast<size_t>(sizes[i]), perms[i], ids[i], is_refs[i] != 0u, ""};
                }
                break;
            }
            cap = n;
        }
        return snap;
    }

    uint64_t upload_triton_ctx(const KernelGuardCtx& ctx,
                               uint64_t stream_handle,
                               uint64_t session_token) override {
        ensure_resolved();
        if (fn_upload_triton_ctx_token_) {
            return fn_upload_triton_ctx_token_(&ctx, stream_handle, session_token);
        }
        if (fn_upload_triton_ctx_) {
            return fn_upload_triton_ctx_(&ctx, stream_handle);
        }
        return 0ULL;
    }

    void audit_triton_ctx(uint64_t dctx, uint64_t stream_handle) override {
        ensure_resolved();
        if (fn_audit_triton_ctx_on_stream_) {
            fn_audit_triton_ctx_on_stream_(dctx, stream_handle);
        } else if (fn_audit_triton_ctx_) {
            fn_audit_triton_ctx_(dctx);
        }
    }

    void record_observed_stream(uint64_t stream_handle) override {
        ensure_resolved();
        if (fn_record_observed_stream_) fn_record_observed_stream_(stream_handle);
    }

    FaultReport end_session(uint64_t session_token) override {
        ensure_resolved();
        FaultReport rep{};
        uint32_t fc = 0;
        uint64_t fa = 0;
        uint32_t fpc = 0;
        uint32_t bm = 0;
        if (fn_end_session_token_) {
            bm = fn_end_session_token_(session_token, &fc, &fa, &fpc);
        } else if (fn_end_session_) {
            bm = fn_end_session_(&fc, &fa, &fpc);
        }
        rep.fault_bitmap = bm;
        rep.fault_count = fc;
        rep.first_fault_addr = fa;
        rep.first_fault_pc_id = fpc;
        rep.context_alive = true;
        rep.fault_names = decode_fault_bitmap(bm);
        if (bm != 0u) {
            rep.fault_detail = last_fault_detail();
        }
        return rep;
    }

    std::string last_fault_detail() const override {
        ensure_resolved();
        if (!fn_get_last_fault_detail_) return {};
        char stack_buf[512];
        const size_t full_len = fn_get_last_fault_detail_(stack_buf, sizeof(stack_buf));
        if (full_len == 0) return {};
        if (full_len < sizeof(stack_buf)) {
            return std::string(stack_buf, full_len);
        }
        std::string out(full_len, '\0');
        fn_get_last_fault_detail_(out.data(), out.size() + 1);
        return out;
    }

    RewriteStats session_cuda_stats() const override {
        ensure_resolved();
        RewriteStats st{};
        if (!fn_get_session_cuda_stats_) return st;
        fn_get_session_cuda_stats_(
            &st.total_global_mem_ops,
            &st.total_shared_mem_ops,
            &st.eliminated_static_affine,
            &st.eliminated_static_shared,
            &st.eliminated_coalesced,
            &st.dynamic_fast_checks,
            &st.dynamic_scan_checks,
            &st.uniform_barriers_kept,
            &st.soft_barriers_rewritten,
            &st.instrumented_loop_backedges);
        return st;
    }

    uint64_t intercepted_launch_count() const override {
        ensure_resolved();
        return fn_get_intercepted_launch_count_ ? fn_get_intercepted_launch_count_() : 0ULL;
    }

    uint64_t rewritten_module_count() const override {
        ensure_resolved();
        return fn_get_rewritten_module_count_ ? fn_get_rewritten_module_count_() : 0ULL;
    }

    uint32_t check_canaries(uint32_t* out_checked_blocks) override {
        ensure_resolved();
        if (!fn_check_canaries_) {
            if (out_checked_blocks) *out_checked_blocks = 0;
            return 0u;
        }
        return fn_check_canaries_(out_checked_blocks);
    }

    void clear_canaries() override {
        ensure_resolved();
        if (fn_clear_canaries_) fn_clear_canaries_();
    }

    void get_dispatch_stats(uint64_t& fast, uint64_t& wd, uint64_t& checked, uint64_t& misses) const override {
        ensure_resolved();
        fast = wd = checked = misses = 0;
        if (fn_get_dispatch_stats_) {
            fn_get_dispatch_stats_(&fast, &wd, &checked, &misses);
        }
    }

    void reset_dispatch_stats() override {
        ensure_resolved();
        if (fn_reset_dispatch_stats_) fn_reset_dispatch_stats_();
    }

    void enable_kernel_timing(bool enabled) override {
        ensure_resolved();
        if (fn_enable_kernel_timing_) fn_enable_kernel_timing_(enabled ? 1 : 0);
    }

    void reset_kernel_timing() override {
        ensure_resolved();
        if (fn_reset_kernel_timing_) fn_reset_kernel_timing_();
    }

    double consume_kernel_time_ms(uint32_t* out_launch_count) override {
        ensure_resolved();
        if (!fn_get_kernel_time_ms_) {
            if (out_launch_count) *out_launch_count = 0;
            return 0.0;
        }
        return fn_get_kernel_time_ms_(out_launch_count);
    }

private:
    void ensure_resolved() const {
        if (!attached_.load(std::memory_order_acquire)) {
            resolve_symbols(false);
        }
    }

    template <typename FnT>
    static FnT lookup_sym(void* primary_handle, const char* name) {
        void* p = primary_handle ? dlsym(primary_handle, name) : nullptr;
        if (!p) p = dlsym(RTLD_DEFAULT, name);
        return reinterpret_cast<FnT>(p);
    }

    void resolve_symbols(bool allow_dlopen) const {
        std::lock_guard<std::mutex> lk(mu_);
        if (attached_.load(std::memory_order_relaxed)) return;

        void* h = nullptr;
        void* probe = dlsym(RTLD_DEFAULT, "kg_hook_begin_session");
        if (!probe && allow_dlopen && !explicit_so_path_.empty()) {
            h = dlopen(explicit_so_path_.c_str(), RTLD_LAZY | RTLD_GLOBAL);
            if (!h) {
                const char* err = dlerror();
                throw std::runtime_error(
                    "Failed to load KernelGuard hook library '" + explicit_so_path_ + "': " +
                    (err ? err : "unknown dlopen error"));
            }
            dl_handle_ = h;
            probe = dlsym(h, "kg_hook_begin_session");
        } else {
            h = dl_handle_;
        }
        if (!probe) return;

        fn_is_enabled_                   = lookup_sym<int (*)()>(h, "kg_hook_is_enabled");
        fn_set_enabled_                  = lookup_sym<void (*)(int)>(h, "kg_hook_set_enabled");
        fn_is_session_active_            = lookup_sym<int (*)()>(h, "kg_hook_is_session_active");
        fn_is_circuit_broken_            = lookup_sym<int (*)()>(h, "kg_hook_is_circuit_broken");
        fn_set_sace_enabled_             = lookup_sym<void (*)(int)>(h, "kg_hook_set_sace_enabled");
        fn_set_allow_vprintf_            = lookup_sym<void (*)(int)>(h, "kg_hook_set_allow_vprintf");
        fn_set_vmm_alloc_mode_           = lookup_sym<void (*)(int)>(h, "kg_hook_set_vmm_alloc_mode");
        fn_set_slab_alloc_mode_          = lookup_sym<void (*)(int, size_t)>(h, "kg_hook_set_slab_alloc_mode");
        fn_set_canary_alloc_mode_        = lookup_sym<void (*)(int)>(h, "kg_hook_set_canary_alloc_mode");
        fn_set_capture_fatbins_          = lookup_sym<void (*)(int)>(h, "kg_hook_set_capture_fatbins");
        fn_allow_cubin_                  = lookup_sym<void (*)(int)>(h, "kg_hook_set_allow_verified_cubin");
        fn_allow_cubin_token_            = lookup_sym<void (*)(int, uint64_t)>(h, "kg_hook_set_allow_verified_cubin_token");
        fn_begin_session_                = lookup_sym<void (*)(uint64_t, int, int)>(h, "kg_hook_begin_session");
        fn_begin_session_token_          = lookup_sym<uint64_t (*)(uint64_t, int, int)>(h, "kg_hook_begin_session_token");
        fn_register_region_              = lookup_sym<uint64_t (*)(uint64_t, size_t, uint32_t, const char*, int)>(h, "kg_hook_register_region");
        fn_register_region_token_        = lookup_sym<uint64_t (*)(uint64_t, size_t, uint32_t, const char*, int, uint64_t)>(h, "kg_hook_register_region_token");
        fn_alloc_ref_copy_               = lookup_sym<uint64_t (*)(uint64_t, size_t, const char*)>(h, "kg_hook_alloc_ref_copy");
        fn_alloc_ref_copy_token_         = lookup_sym<uint64_t (*)(uint64_t, size_t, const char*, uint64_t)>(h, "kg_hook_alloc_ref_copy_token");
        fn_is_hw_locked_ref_             = lookup_sym<int (*)(uint64_t)>(h, "kg_hook_is_hw_locked_ref");
        fn_is_dedicated_vmm_ptr_         = lookup_sym<int (*)(uint64_t)>(h, "kg_hook_is_dedicated_vmm_ptr");
        fn_clear_regions_                = lookup_sym<void (*)()>(h, "kg_hook_clear_regions");
        fn_get_regions_epoch_            = lookup_sym<uint64_t (*)()>(h, "kg_hook_get_regions_epoch");
        fn_get_session_regions_          = lookup_sym<size_t (*)(uint64_t*, uint64_t*, uint32_t*, uint32_t*, uint32_t*, size_t)>(h, "kg_hook_get_session_regions");
        fn_upload_triton_ctx_            = lookup_sym<uint64_t (*)(const void*, uint64_t)>(h, "kg_hook_upload_triton_ctx");
        fn_upload_triton_ctx_token_      = lookup_sym<uint64_t (*)(const void*, uint64_t, uint64_t)>(h, "kg_hook_upload_triton_ctx_token");
        fn_audit_triton_ctx_             = lookup_sym<void (*)(uint64_t)>(h, "kg_hook_audit_triton_ctx");
        fn_audit_triton_ctx_on_stream_   = lookup_sym<void (*)(uint64_t, uint64_t)>(h, "kg_hook_audit_triton_ctx_on_stream");
        fn_record_observed_stream_       = lookup_sym<void (*)(uint64_t)>(h, "kg_hook_record_observed_stream");
        fn_end_session_                  = lookup_sym<uint32_t (*)(uint32_t*, uint64_t*, uint32_t*)>(h, "kg_hook_end_session");
        fn_end_session_token_            = lookup_sym<uint32_t (*)(uint64_t, uint32_t*, uint64_t*, uint32_t*)>(h, "kg_hook_end_session_token");
        fn_get_last_fault_detail_        = lookup_sym<size_t (*)(char*, size_t)>(h, "kg_hook_get_last_fault_detail");
        fn_get_session_cuda_stats_       = lookup_sym<void (*)(uint32_t*, uint32_t*, uint32_t*, uint32_t*, uint32_t*, uint32_t*, uint32_t*, uint32_t*, uint32_t*, uint32_t*)>(h, "kg_hook_get_session_cuda_stats");
        fn_get_intercepted_launch_count_ = lookup_sym<uint64_t (*)()>(h, "kg_hook_get_intercepted_launch_count");
        fn_get_rewritten_module_count_   = lookup_sym<uint64_t (*)()>(h, "kg_hook_get_rewritten_module_count");
        fn_check_canaries_               = lookup_sym<uint32_t (*)(uint32_t*)>(h, "kg_hook_check_canaries");
        fn_clear_canaries_               = lookup_sym<void (*)()>(h, "kg_hook_clear_canaries");
        fn_get_dispatch_stats_           = lookup_sym<void (*)(uint64_t*, uint64_t*, uint64_t*, uint64_t*)>(h, "kg_hook_get_dispatch_stats");
        fn_reset_dispatch_stats_         = lookup_sym<void (*)()>(h, "kg_hook_reset_dispatch_stats");
        fn_enable_kernel_timing_         = lookup_sym<void (*)(int)>(h, "kg_hook_enable_kernel_timing");
        fn_reset_kernel_timing_          = lookup_sym<void (*)()>(h, "kg_hook_reset_kernel_timing");
        fn_get_kernel_time_ms_           = lookup_sym<double (*)(uint32_t*)>(h, "kg_hook_get_kernel_time_ms");
        fn_pluggable_malloc_             = lookup_sym<void* (*)(size_t, int, void*)>(h, "kg_vmm_pluggable_malloc");
        fn_pluggable_free_               = lookup_sym<void (*)(void*, size_t, int, void*)>(h, "kg_vmm_pluggable_free");

        attached_.store(fn_begin_session_ != nullptr, std::memory_order_release);
    }

    std::string explicit_so_path_;
    mutable std::mutex mu_;
    mutable void* dl_handle_ = nullptr;
    mutable std::atomic<bool> attached_{false};

    mutable int (*fn_is_enabled_)() = nullptr;
    mutable void (*fn_set_enabled_)(int) = nullptr;
    mutable int (*fn_is_session_active_)() = nullptr;
    mutable int (*fn_is_circuit_broken_)() = nullptr;
    mutable void (*fn_set_sace_enabled_)(int) = nullptr;
    mutable void (*fn_set_allow_vprintf_)(int) = nullptr;
    mutable void (*fn_set_vmm_alloc_mode_)(int) = nullptr;
    mutable void (*fn_set_slab_alloc_mode_)(int, size_t) = nullptr;
    mutable void (*fn_set_canary_alloc_mode_)(int) = nullptr;
    mutable void (*fn_set_capture_fatbins_)(int) = nullptr;
    mutable void (*fn_allow_cubin_)(int) = nullptr;
    mutable void (*fn_allow_cubin_token_)(int, uint64_t) = nullptr;
    mutable void (*fn_begin_session_)(uint64_t, int, int) = nullptr;
    mutable uint64_t (*fn_begin_session_token_)(uint64_t, int, int) = nullptr;
    mutable uint64_t (*fn_register_region_)(uint64_t, size_t, uint32_t, const char*, int) = nullptr;
    mutable uint64_t (*fn_register_region_token_)(uint64_t, size_t, uint32_t, const char*, int, uint64_t) = nullptr;
    mutable uint64_t (*fn_alloc_ref_copy_)(uint64_t, size_t, const char*) = nullptr;
    mutable uint64_t (*fn_alloc_ref_copy_token_)(uint64_t, size_t, const char*, uint64_t) = nullptr;
    mutable int (*fn_is_hw_locked_ref_)(uint64_t) = nullptr;
    mutable int (*fn_is_dedicated_vmm_ptr_)(uint64_t) = nullptr;
    mutable void (*fn_clear_regions_)() = nullptr;
    mutable uint64_t (*fn_get_regions_epoch_)() = nullptr;
    mutable size_t (*fn_get_session_regions_)(uint64_t*, uint64_t*, uint32_t*, uint32_t*, uint32_t*, size_t) = nullptr;
    mutable uint64_t (*fn_upload_triton_ctx_)(const void*, uint64_t) = nullptr;
    mutable uint64_t (*fn_upload_triton_ctx_token_)(const void*, uint64_t, uint64_t) = nullptr;
    mutable void (*fn_audit_triton_ctx_)(uint64_t) = nullptr;
    mutable void (*fn_audit_triton_ctx_on_stream_)(uint64_t, uint64_t) = nullptr;
    mutable void (*fn_record_observed_stream_)(uint64_t) = nullptr;
    mutable uint32_t (*fn_end_session_)(uint32_t*, uint64_t*, uint32_t*) = nullptr;
    mutable uint32_t (*fn_end_session_token_)(uint64_t, uint32_t*, uint64_t*, uint32_t*) = nullptr;
    mutable size_t (*fn_get_last_fault_detail_)(char*, size_t) = nullptr;
    mutable void (*fn_get_session_cuda_stats_)(
        uint32_t*, uint32_t*, uint32_t*, uint32_t*, uint32_t*,
        uint32_t*, uint32_t*, uint32_t*, uint32_t*, uint32_t*) = nullptr;
    mutable uint64_t (*fn_get_intercepted_launch_count_)() = nullptr;
    mutable uint64_t (*fn_get_rewritten_module_count_)() = nullptr;
    mutable uint32_t (*fn_check_canaries_)(uint32_t*) = nullptr;
    mutable void (*fn_clear_canaries_)() = nullptr;
    mutable void (*fn_get_dispatch_stats_)(uint64_t*, uint64_t*, uint64_t*, uint64_t*) = nullptr;
    mutable void (*fn_reset_dispatch_stats_)() = nullptr;
    mutable void (*fn_enable_kernel_timing_)(int) = nullptr;
    mutable void (*fn_reset_kernel_timing_)() = nullptr;
    mutable double (*fn_get_kernel_time_ms_)(uint32_t*) = nullptr;
    mutable void* (*fn_pluggable_malloc_)(size_t, int, void*) = nullptr;
    mutable void (*fn_pluggable_free_)(void*, size_t, int, void*) = nullptr;
};

// ============================================================================
// Process-wide unified launcher dispatch, Triton timing, and session globals
// ============================================================================
std::atomic<uint64_t> g_dispatch_fast{0};
std::atomic<uint64_t> g_dispatch_watchdog{0};
std::atomic<uint64_t> g_dispatch_checked{0};
std::atomic<uint64_t> g_dispatch_misses{0};

struct TimingEventPair {
    uint64_t ev0 = 0;
    uint64_t ev1 = 0;
    std::shared_ptr<CudaDriverPort> drv;
};
std::mutex g_triton_timing_mu;
std::vector<TimingEventPair> g_triton_timing_events;

std::atomic<int> g_triton_session_enabled{0};
std::atomic<int> g_triton_custom_timing{0};
std::atomic<uint64_t> g_triton_session_cycle_budget{20000000ULL};
std::atomic<int> g_triton_session_write_only{0};
std::atomic<int> g_triton_session_enable_sace{1};
std::atomic<uint64_t> g_triton_session_token{0};
std::atomic<int> g_triton_guard_active{0};
std::atomic<uint64_t> g_triton_session_launches{0};

struct PackedKernelParams {
    uint64_t s64_stack[65];
    uint32_t s32_stack[65];
    void* kp_stack[65];
    std::vector<uint64_t> s64_heap;
    std::vector<uint32_t> s32_heap;
    std::vector<void*> kp_heap;
    void** ptrs = nullptr;
    size_t count = 0;

    void pack(const std::vector<PackedKernelArg>& args, bool append_extra_u64 = false, uint64_t extra_u64 = 0) {
        const size_t n = args.size();
        count = n + (append_extra_u64 ? 1u : 0u);
        uint64_t* s64 = s64_stack;
        uint32_t* s32 = s32_stack;
        void** kp = kp_stack;
        if (count > 65) {
            s64_heap.resize(count);
            s32_heap.resize(count);
            kp_heap.resize(count);
            s64 = s64_heap.data();
            s32 = s32_heap.data();
            kp = kp_heap.data();
        }
        for (size_t i = 0; i < n; ++i) {
            if (args[i].is_ptr || args[i].byte_width >= 8u) {
                s64[i] = args[i].bits;
                kp[i] = &s64[i];
            } else {
                s32[i] = static_cast<uint32_t>(args[i].bits);
                kp[i] = &s32[i];
            }
        }
        if (append_extra_u64) {
            s64[n] = extra_u64;
            kp[n] = &s64[n];
        }
        ptrs = (count == 0) ? nullptr : kp;
    }
};

} // namespace

std::shared_ptr<SessionHookPort> create_dlsym_session_hook_port(const std::string& explicit_so_path) {
    return std::make_shared<DlSymSessionHookAdapter>(explicit_so_path);
}

// ============================================================================
// DirectRuntimeHookAdapter: Deterministic CPU-testable adapter over SandboxRuntime
// ============================================================================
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

// ============================================================================
// DriverModule: CudaDriverPort-backed module & kernel launcher (zero <cuda.h>)
// ============================================================================
DriverModule::DriverModule(uint64_t mod_handle, std::shared_ptr<CudaDriverPort> drv)
    : mod_(mod_handle), drv_(drv ? std::move(drv) : detail::shared_default_driver_port()) {}

DriverModule::~DriverModule() {
    if (mod_ != 0 && drv_) {
        drv_->module_unload(mod_);
        mod_ = 0;
    }
}

std::shared_ptr<DriverModule> DriverModule::load_data(const std::string& image_bytes,
                                                      std::shared_ptr<CudaDriverPort> drv) {
    if (!drv) drv = detail::shared_default_driver_port();
    uint64_t mod = drv->module_load_ptx_or_cubin(image_bytes.data(), image_bytes.size());
    return std::make_shared<DriverModule>(mod, std::move(drv));
}

uint64_t DriverModule::get_cached_function(const std::string& func_name) {
    auto it = fn_cache_.find(func_name);
    if (it != fn_cache_.end()) return it->second;
    uint64_t fn = drv_->module_get_function(mod_, func_name);
    fn_cache_.emplace(func_name, fn);
    return fn;
}

uint64_t DriverModule::get_cached_global(const std::string& sym_name) {
    auto it = global_cache_.find(sym_name);
    if (it != global_cache_.end()) return it->second;
    uint64_t dptr = drv_->module_get_global(mod_, sym_name);
    global_cache_.emplace(sym_name, dptr);
    return dptr;
}

void DriverModule::set_global_u64(const std::string& sym_name, uint64_t val, void* stream) {
    detail::bump_sym_override_epoch();
    uint64_t dptr = get_cached_global(sym_name);
    drv_->write_u64_async(dptr, val, stream);
}

void DriverModule::launch(const std::string& func_name,
                          std::tuple<uint32_t, uint32_t, uint32_t> grid,
                          std::tuple<uint32_t, uint32_t, uint32_t> block,
                          uint32_t shared_mem_bytes,
                          uint64_t stream_handle,
                          const std::vector<std::pair<std::string, uint64_t>>& args) {
    uint64_t fn = get_cached_function(func_name);
    if (shared_mem_bytes >= 40960u) {
        drv_->func_set_max_dynamic_smem(fn, shared_mem_bytes);
    }
    const size_t n = args.size();
    uint64_t s64_stack[64];
    uint32_t s32_stack[64];
    void* ptrs_stack[64];
    std::vector<uint64_t> s64_heap;
    std::vector<uint32_t> s32_heap;
    std::vector<void*> ptrs_heap;
    uint64_t* s64 = s64_stack;
    uint32_t* s32 = s32_stack;
    void** ptrs = ptrs_stack;
    if (n > 64) {
        s64_heap.resize(n);
        s32_heap.resize(n);
        ptrs_heap.resize(n);
        s64 = s64_heap.data();
        s32 = s32_heap.data();
        ptrs = ptrs_heap.data();
    }
    for (size_t i = 0; i < n; ++i) {
        const auto& tag = args[i].first;
        const uint64_t bits = args[i].second;
        if (tag == "u64" || tag == "i64" || tag == "ptr" || tag == "f64") {
            s64[i] = bits;
            ptrs[i] = &s64[i];
        } else {
            s32[i] = static_cast<uint32_t>(bits);
            ptrs[i] = &s32[i];
        }
    }
    LaunchDims dims{
        std::get<0>(grid), std::get<1>(grid), std::get<2>(grid),
        std::get<0>(block), std::get<1>(block), std::get<2>(block),
        shared_mem_bytes,
    };
    int rc = drv_->launch_kernel(
        fn, dims,
        reinterpret_cast<void*>(static_cast<uintptr_t>(stream_handle)),
        n == 0 ? nullptr : ptrs,
        nullptr);
    if (rc != 0) {
        throw std::runtime_error("cuLaunchKernel failed: " + drv_->error_name(rc));
    }
}

// ============================================================================
// Unified Dispatch Telemetry, Triton Timing Events & Session State
// ============================================================================
void record_launcher_dispatch(DispatchTier tier, bool precond_miss) {
    if (precond_miss) {
        g_dispatch_misses.fetch_add(1, std::memory_order_relaxed);
    }
    if (tier == DispatchTier::Watchdog) {
        g_dispatch_watchdog.fetch_add(1, std::memory_order_relaxed);
    } else if (tier == DispatchTier::Checked) {
        g_dispatch_checked.fetch_add(1, std::memory_order_relaxed);
    } else {
        g_dispatch_fast.fetch_add(1, std::memory_order_relaxed);
    }
}

DispatchTotals get_launcher_dispatch_stats() {
    return DispatchTotals{
        g_dispatch_fast.load(std::memory_order_relaxed),
        g_dispatch_watchdog.load(std::memory_order_relaxed),
        g_dispatch_checked.load(std::memory_order_relaxed),
        g_dispatch_misses.load(std::memory_order_relaxed),
    };
}

void reset_launcher_dispatch_stats() {
    g_dispatch_fast.store(0, std::memory_order_relaxed);
    g_dispatch_watchdog.store(0, std::memory_order_relaxed);
    g_dispatch_checked.store(0, std::memory_order_relaxed);
    g_dispatch_misses.store(0, std::memory_order_relaxed);
}

void reset_triton_timing_events(CudaDriverPort* drv) {
    std::vector<TimingEventPair> pairs;
    {
        std::lock_guard<std::mutex> lk(g_triton_timing_mu);
        pairs.swap(g_triton_timing_events);
    }
    for (auto& pr : pairs) {
        CudaDriverPort* d = pr.drv ? pr.drv.get() : drv;
        if (d) {
            if (pr.ev0) d->event_destroy(pr.ev0);
            if (pr.ev1) d->event_destroy(pr.ev1);
        }
    }
}

double consume_triton_timing_events_ms(CudaDriverPort* drv, uint32_t* out_count) {
    std::vector<TimingEventPair> pairs;
    {
        std::lock_guard<std::mutex> lk(g_triton_timing_mu);
        pairs.swap(g_triton_timing_events);
    }
    if (out_count) *out_count = static_cast<uint32_t>(pairs.size());
    if (pairs.empty()) {
        if (drv) drv->synchronize_context();
        return 0.0;
    }
    CudaDriverPort* sync_drv = drv ? drv : pairs.front().drv.get();
    if (sync_drv) {
        sync_drv->synchronize_context();
    }
    double total_ms = 0.0;
    for (auto& pr : pairs) {
        CudaDriverPort* d = pr.drv ? pr.drv.get() : drv;
        if (d) {
            if (pr.ev0 && pr.ev1) {
                total_ms += d->event_elapsed_ms(pr.ev0, pr.ev1);
            }
            if (pr.ev0) d->event_destroy(pr.ev0);
            if (pr.ev1) d->event_destroy(pr.ev1);
        }
    }
    return total_ms;
}

void record_triton_timing_pair(uint64_t ev0, uint64_t ev1, std::shared_ptr<CudaDriverPort> drv) {
    if (ev0 != 0 && ev1 != 0) {
        std::lock_guard<std::mutex> lk(g_triton_timing_mu);
        g_triton_timing_events.push_back(TimingEventPair{ev0, ev1, std::move(drv)});
        return;
    }
    if (drv) {
        if (ev0) drv->event_destroy(ev0);
        if (ev1) drv->event_destroy(ev1);
    }
}

void set_triton_session_config(const TritonSessionConfig& cfg, bool reset_launches) {
    g_triton_session_enabled.store(cfg.enabled ? 1 : 0, std::memory_order_release);
    g_triton_custom_timing.store(cfg.custom_timing ? 1 : 0, std::memory_order_relaxed);
    g_triton_session_cycle_budget.store(cfg.cycle_budget, std::memory_order_relaxed);
    g_triton_session_write_only.store(cfg.write_only ? 1 : 0, std::memory_order_release);
    g_triton_session_enable_sace.store(cfg.enable_sace ? 1 : 0, std::memory_order_release);
    if (reset_launches) {
        g_triton_session_launches.store(0, std::memory_order_relaxed);
    }
}

TritonSessionConfig get_triton_session_config() {
    return TritonSessionConfig{
        g_triton_session_enabled.load(std::memory_order_acquire) != 0,
        g_triton_custom_timing.load(std::memory_order_relaxed) != 0,
        g_triton_session_cycle_budget.load(std::memory_order_relaxed),
        g_triton_session_write_only.load(std::memory_order_acquire) != 0,
        g_triton_session_enable_sace.load(std::memory_order_acquire) != 0,
    };
}

void set_triton_session_token(uint64_t token) {
    g_triton_session_token.store(token, std::memory_order_release);
}

uint64_t get_triton_session_token() {
    return g_triton_session_token.load(std::memory_order_acquire);
}

void set_triton_guard_active(bool active) {
    g_triton_guard_active.store(active ? 1 : 0, std::memory_order_release);
}

bool is_triton_guard_active() {
    return g_triton_guard_active.load(std::memory_order_acquire) != 0;
}

uint64_t get_triton_session_launch_count() {
    return g_triton_session_launches.load(std::memory_order_relaxed);
}

void note_triton_session_launch() {
    g_triton_session_launches.fetch_add(1, std::memory_order_relaxed);
}

// ============================================================================
// CudaKernelRunner: Pure-C++ guarded/naked CUDA kernel runner (100% CPU-testable)
// ============================================================================
CudaKernelRunner::CudaKernelRunner(std::shared_ptr<CudaDriverPort> driver)
    : driver_(std::move(driver)) {}

CudaKernelRunner::~CudaKernelRunner() {
    if (driver_) {
        if (ev0_) driver_->event_destroy(ev0_);
        if (ev1_) driver_->event_destroy(ev1_);
        if (pinned_hdr_) {
            driver_->host_free_pinned(pinned_hdr_);
            pinned_hdr_ = nullptr;
        }
    }
}

void CudaKernelRunner::ensure_resources() {
    if (!driver_) {
        driver_ = detail::shared_default_driver_port();
    }
    if (!pinned_hdr_) {
        pinned_hdr_ = static_cast<KernelGuardCtx*>(driver_->host_alloc_pinned(sizeof(KernelGuardCtx)));
    }
}

std::pair<double, bool> CudaKernelRunner::launch_naked(DriverModule& mod,
                                                       const std::string& entry_name,
                                                       const LaunchDims& dims,
                                                       const std::vector<PackedKernelArg>& args,
                                                       uint64_t stream_handle,
                                                       bool record_timing) {
    CudaDriverPort& drv = driver_ ? *driver_ : mod.driver();
    PackedKernelParams kp;
    kp.pack(args);

    uint64_t fn_h = mod.get_cached_function(entry_name);
    if (dims.shared_mem_bytes >= 40960u) {
        drv.func_set_max_dynamic_smem(fn_h, dims.shared_mem_bytes);
    }

    void* stream_ptr = reinterpret_cast<void*>(static_cast<uintptr_t>(stream_handle));
    uint64_t tmp_ev0 = 0;
    uint64_t tmp_ev1 = 0;
    uint64_t active_ev0 = 0;
    uint64_t active_ev1 = 0;
    struct TmpEventGuard {
        CudaDriverPort* d = nullptr;
        uint64_t* e0 = nullptr;
        uint64_t* e1 = nullptr;
        ~TmpEventGuard() {
            if (d) {
                if (e0 && *e0) d->event_destroy(*e0);
                if (e1 && *e1) d->event_destroy(*e1);
            }
        }
    } tmp_ev_guard{&drv, &tmp_ev0, &tmp_ev1};

    if (record_timing) {
        if (driver_) {
            if (!ev0_) ev0_ = driver_->event_create();
            if (!ev1_) ev1_ = driver_->event_create();
            active_ev0 = ev0_;
            active_ev1 = ev1_;
        } else {
            tmp_ev0 = drv.event_create();
            tmp_ev1 = drv.event_create();
            active_ev0 = tmp_ev0;
            active_ev1 = tmp_ev1;
        }
        drv.event_record(active_ev0, stream_ptr);
    }

    int lrc = drv.launch_kernel(fn_h, dims, stream_ptr, kp.ptrs, nullptr);
    if (record_timing && active_ev1) {
        drv.event_record(active_ev1, stream_ptr);
    }
    if (lrc != 0) {
        throw std::runtime_error("cuLaunchKernel failed: " + drv.error_name(lrc));
    }

    const int sync_r = drv.synchronize_stream_rc(stream_ptr);
    const bool alive = (sync_r == 0);
    double kernel_ms = -1.0;
    if (alive) {
        kernel_ms = (record_timing && active_ev0 && active_ev1) ? drv.event_elapsed_ms(active_ev0, active_ev1) : 0.0;
    }
    return {kernel_ms, alive};
}

std::pair<FaultReport, double> CudaKernelRunner::launch_guarded(DriverModule& mod,
                                                                const std::string& entry_name,
                                                                const RewrittenEntryPlan* plan,
                                                                bool extra_param_abi,
                                                                VmmArena& arena,
                                                                const LaunchDims& dims,
                                                                const std::vector<PackedKernelArg>& args,
                                                                const LaunchPolicy& policy,
                                                                bool lock_ref,
                                                                uint64_t stream_handle,
                                                                bool record_timing) {
    if (!driver_) {
        driver_ = arena.driver_ptr() ? arena.driver_ptr() : detail::shared_default_driver_port();
    }
    ensure_resources();

    const size_t n = args.size();
    std::vector<uint64_t> raw_bits(n);
    std::vector<uint64_t> param_ptrs(n, 0ULL);
    for (size_t i = 0; i < n; ++i) {
        raw_bits[i] = args[i].bits;
        if (args[i].is_ptr) param_ptrs[i] = args[i].bits;
    }

    void* stream_ptr = reinterpret_cast<void*>(static_cast<uintptr_t>(stream_handle));
    if (lock_ref) {
        arena.lock_ref_regions_for_launch();
    } else if (!driver_->is_stream_capturing(stream_ptr)) {
        arena.unmap_drained_ro_rw_aliases();
    }
    struct RefUnlocker {
        VmmArena& a;
        bool active;
        ~RefUnlocker() {
            if (active) {
                try {
                    a.unlock_ref_regions_after_launch();
                } catch (...) {
                }
            }
        }
    } ref_guard{arena, lock_ref};

    auto reg_cache = arena.cached_sorted_regions_ptr();
    KernelGuardCtx host_ctx{};
    FastLaunchDecision decision{};
    if (plan != nullptr) {
        LaunchRegionsView reg_view{
            reg_cache->table.data(), reg_cache->table.size(),
            reg_cache->ref_base, reg_cache->ref_end};
        LaunchRequest req{
            raw_bits.empty() ? nullptr : raw_bits.data(), raw_bits.size(),
            dims, policy, /*skip_ctx_if_unused=*/true};
        decision = plan->prepare_launch_fast(reg_view, req, host_ctx);
    } else {
        assemble_guard_ctx_from_sorted(
            host_ctx, reg_cache->table, reg_cache->ref_base, reg_cache->ref_end,
            policy, dims.shared_mem_bytes,
            param_ptrs.empty() ? nullptr : param_ptrs.data(), param_ptrs.size());
        decision.tier = DispatchTier::Fast;
        decision.preconditions_satisfied = true;
        decision.needs_ctx_upload = true;
    }

    const bool dispatched_wd = (decision.tier == DispatchTier::Watchdog && plan != nullptr && plan->has_watchdog_clone());
    const bool dispatched_chk = (!dispatched_wd && decision.tier == DispatchTier::Checked && plan != nullptr && plan->has_checked_clone());
    const DispatchTier actual_tier =
        dispatched_wd ? DispatchTier::Watchdog : (dispatched_chk ? DispatchTier::Checked : DispatchTier::Fast);
    record_launcher_dispatch(actual_tier, !decision.preconditions_satisfied);

    const std::string& target_name =
        dispatched_wd ? plan->watchdog_entry_name()
                      : (dispatched_chk ? plan->checked_entry_name() : entry_name);
    uint64_t fn_h = mod.get_cached_function(target_name);
    if (dims.shared_mem_bytes >= 40960u) {
        driver_->func_set_max_dynamic_smem(fn_h, dims.shared_mem_bytes);
    }

    const bool skip_ctx_io = !decision.needs_ctx_upload;
    uint64_t dctx = 0;
    struct CtxInFlightGuard {
        VmmArena& a;
        bool acquired = false;
        ~CtxInFlightGuard() {
            if (acquired) {
                try {
                    a.release_ctx_slot_in_flight(1);
                } catch (...) {
                }
            }
        }
    } in_flight_guard{arena, false};

    if (!skip_ctx_io) {
        dctx = arena.acquire_device_ctx_slot(stream_ptr);
        in_flight_guard.acquired = (dctx != 0);
        arena.upload_ctx(dctx, host_ctx, stream_ptr);
    }

    PackedKernelParams kp;
    kp.pack(args, extra_param_abi, dctx);
    if (!extra_param_abi && !skip_ctx_io) {
        uint64_t sym_dptr = mod.get_cached_global("__kg_ctx_global");
        driver_->write_u64_async(sym_dptr, dctx, stream_ptr);
    }

    if (record_timing) {
        if (!ev0_) ev0_ = driver_->event_create();
        if (!ev1_) ev1_ = driver_->event_create();
        driver_->event_record(ev0_, stream_ptr);
    }

    int lrc = driver_->launch_kernel(fn_h, dims, stream_ptr, kp.ptrs, nullptr);
    if (record_timing && ev1_) {
        driver_->event_record(ev1_, stream_ptr);
    }
    if (lrc != 0) {
        throw std::runtime_error("cuLaunchKernel failed: " + driver_->error_name(lrc));
    }

    auto t_aud0 = std::chrono::steady_clock::now();
    KernelGuardCtx out_ctx{};
    int sync_r = 0;
    if (skip_ctx_io) {
        sync_r = driver_->synchronize_stream_rc(stream_ptr);
    } else {
        std::memset(&out_ctx, 0, 64);
        if (pinned_hdr_) {
            try {
                driver_->memcpy_dtoh_async(pinned_hdr_, dctx, 64, stream_ptr);
                sync_r = driver_->synchronize_stream_rc(stream_ptr);
                if (sync_r == 0) {
                    std::memcpy(&out_ctx, pinned_hdr_, 64);
                }
            } catch (...) {
                sync_r = -1;
            }
        } else {
            sync_r = driver_->synchronize_stream_rc(stream_ptr);
            if (sync_r == 0) {
                try {
                    driver_->memcpy_dtoh(&out_ctx, dctx, 64, nullptr);
                } catch (...) {
                    sync_r = -1;
                }
            }
        }
    }
    const double audit_us =
        std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t_aud0).count();

    if (!skip_ctx_io) {
        if (sync_r == 0) {
            out_ctx.fault_bitmap = effective_fault_bitmap(out_ctx);
            if (out_ctx.fault_bitmap != 0u && out_ctx.fault_count == 0u) out_ctx.fault_count = 1u;
            const bool had_fault =
                (out_ctx.fault_bitmap != 0u || out_ctx.abort_flag != 0u || out_ctx.fault_count != 0u);
            const bool hdr_mod = had_fault || (out_ctx.grid_start_gtimer != 0ULL) ||
                                 (out_ctx.first_fault_addr != 0ULL) || (out_ctx.first_fault_pc_id != 0u);
            arena.mark_ctx_slot_audited(dctx, had_fault, hdr_mod);
        }
        if (in_flight_guard.acquired) {
            arena.release_ctx_slot_in_flight(1);
            in_flight_guard.acquired = false;
        }
    }

    const bool alive = (sync_r == 0);
    double kernel_ms = -1.0;
    if (alive) {
        kernel_ms = (record_timing && ev0_ && ev1_) ? driver_->event_elapsed_ms(ev0_, ev1_) : 0.0;
    }

    FaultReport rep;
    if (skip_ctx_io) {
        rep.context_alive = alive;
        rep.audit_us = audit_us;
    } else {
        rep = decode_fault_report(out_ctx, alive, audit_us);
        if (!rep.is_clean() && rep.first_fault_addr != 0) {
            rep.fault_detail = describe_fault_address(
                arena.cached_snapshot_regions(), rep.first_fault_addr, rep.fault_bitmap, param_ptrs);
        }
    }
    return {std::move(rep), kernel_ms};
}

uint64_t CudaKernelRunner::launch_async_guarded(DriverModule& mod,
                                                const std::string& entry_name,
                                                const RewrittenEntryPlan* plan,
                                                bool extra_param_abi,
                                                VmmArena& arena,
                                                const LaunchDims& dims,
                                                const std::vector<PackedKernelArg>& args,
                                                const LaunchPolicy& policy,
                                                uint64_t stream_handle) {
    if (!driver_) {
        driver_ = arena.driver_ptr() ? arena.driver_ptr() : detail::shared_default_driver_port();
    }
    const size_t n = args.size();
    std::vector<uint64_t> raw_bits(n);
    std::vector<uint64_t> param_ptrs(n, 0ULL);
    for (size_t i = 0; i < n; ++i) {
        raw_bits[i] = args[i].bits;
        if (args[i].is_ptr) param_ptrs[i] = args[i].bits;
    }

    void* stream_ptr = reinterpret_cast<void*>(static_cast<uintptr_t>(stream_handle));
    if (!driver_->is_stream_capturing(stream_ptr)) {
        arena.unmap_drained_ro_rw_aliases();
    }

    auto reg_cache = arena.cached_sorted_regions_ptr();
    KernelGuardCtx host_ctx{};
    FastLaunchDecision decision{};
    if (plan != nullptr) {
        LaunchRegionsView reg_view{
            reg_cache->table.data(), reg_cache->table.size(),
            reg_cache->ref_base, reg_cache->ref_end};
        LaunchRequest req{
            raw_bits.empty() ? nullptr : raw_bits.data(), raw_bits.size(),
            dims, policy, /*skip_ctx_if_unused=*/false};
        decision = plan->prepare_launch_fast(reg_view, req, host_ctx);
    } else {
        assemble_guard_ctx_from_sorted(
            host_ctx, reg_cache->table, reg_cache->ref_base, reg_cache->ref_end,
            policy, dims.shared_mem_bytes,
            param_ptrs.empty() ? nullptr : param_ptrs.data(), param_ptrs.size());
        decision.tier = DispatchTier::Fast;
        decision.preconditions_satisfied = true;
        decision.needs_ctx_upload = true;
    }

    const bool dispatched_wd = (decision.tier == DispatchTier::Watchdog && plan != nullptr && plan->has_watchdog_clone());
    const bool dispatched_chk = (!dispatched_wd && decision.tier == DispatchTier::Checked && plan != nullptr && plan->has_checked_clone());
    const DispatchTier actual_tier =
        dispatched_wd ? DispatchTier::Watchdog : (dispatched_chk ? DispatchTier::Checked : DispatchTier::Fast);
    record_launcher_dispatch(actual_tier, !decision.preconditions_satisfied);

    const std::string& target_name =
        dispatched_wd ? plan->watchdog_entry_name()
                      : (dispatched_chk ? plan->checked_entry_name() : entry_name);
    uint64_t fn_h = mod.get_cached_function(target_name);
    if (dims.shared_mem_bytes >= 40960u) {
        driver_->func_set_max_dynamic_smem(fn_h, dims.shared_mem_bytes);
    }

    uint64_t dctx = arena.acquire_device_ctx_slot(stream_ptr);
    arena.upload_ctx(dctx, host_ctx, stream_ptr);

    PackedKernelParams kp;
    kp.pack(args, extra_param_abi, dctx);
    if (!extra_param_abi) {
        uint64_t sym_dptr = mod.get_cached_global("__kg_ctx_global");
        driver_->write_u64_async(sym_dptr, dctx, stream_ptr);
    }

    int lrc = driver_->launch_kernel(fn_h, dims, stream_ptr, kp.ptrs, nullptr);
    if (lrc != 0) {
        if (dctx != 0) arena.release_ctx_slot_in_flight(1);
        throw std::runtime_error("cuLaunchKernel failed in launch_async_guarded: " + driver_->error_name(lrc));
    }
    return dctx;
}

FaultReport CudaKernelRunner::audit_epoch_batch(VmmArena& arena,
                                                const std::vector<uint64_t>& dctx_slots,
                                                uint64_t stream_handle) {
    void* stream_ptr = reinterpret_cast<void*>(static_cast<uintptr_t>(stream_handle));
    FaultReport rep = arena.ctx_pool().audit_batch(dctx_slots, stream_ptr);
    if (!rep.is_clean() && rep.first_fault_addr != 0 && rep.fault_detail.empty()) {
        rep.fault_detail = describe_fault_address(
            arena.cached_snapshot_regions(), rep.first_fault_addr, rep.fault_bitmap, {});
    }
    return rep;
}

// ============================================================================
// load_verified_cubin_module: H2-hardened CUBIN loader
// ============================================================================
std::tuple<std::shared_ptr<DriverModule>, uint64_t, uint64_t> load_verified_cubin_module(
    const std::string& cubin_bytes,
    const std::string& entry_name,
    uint32_t smem_bytes,
    std::shared_ptr<CudaDriverPort> driver,
    SessionHookPort* hook) {
    if (cubin_bytes.empty()) {
        throw std::runtime_error("KernelGuard load_verified_cubin_module received empty cubin");
    }
    if (!driver) {
        driver = detail::shared_default_driver_port();
    }
    std::shared_ptr<SessionHookPort> default_hook;
    if (!hook) {
        default_hook = detail::shared_default_hook_port();
        hook = default_hook.get();
    }

    // H2 hardening: refuse loading arbitrary raw CUBINs mid-session outside TritonKernelGuard's
    // internal lazy fallback path (covers both Python Triton sessions and pure C++ hook sessions).
    const bool hook_sess_active = (hook != nullptr && hook->is_attached() && hook->is_session_active());
    const bool triton_sess_active = get_triton_session_config().enabled;
    if ((triton_sess_active || hook_sess_active) && !is_triton_guard_active()) {
        throw std::runtime_error(
            "KernelGuard load_verified_cubin_module is blocked during an active sandbox session");
    }

    const uint64_t tok = get_triton_session_token();
    std::shared_ptr<DriverModule> mod;
    {
        if (hook && hook->is_attached()) {
            hook->set_allow_verified_cubin(true, tok);
        }
        struct AllowCubinGuard {
            SessionHookPort* h = nullptr;
            uint64_t token = 0;
            ~AllowCubinGuard() {
                if (h && h->is_attached()) {
                    h->set_allow_verified_cubin(false, token);
                }
            }
        } allow_guard{hook, tok};

        mod = DriverModule::load_data(cubin_bytes, driver);
    }

    uint64_t fn = 0;
    uint64_t sym = 0;
    try {
        fn = mod->get_cached_function(entry_name);
        sym = mod->get_cached_global("__kg_ctx_global");
    } catch (...) {
        fn = 0;
        sym = 0;
    }
    if (fn != 0 && smem_bytes >= 40960u) {
        driver->func_set_max_dynamic_smem(fn, smem_bytes);
    }
    if (fn == 0 || sym == 0) {
        throw std::runtime_error(
            "KernelGuard lazy cubin missing entry '" + entry_name + "' or __kg_ctx_global");
    }
    return {mod, mod->handle(), fn};
}

} // namespace kernelguard
