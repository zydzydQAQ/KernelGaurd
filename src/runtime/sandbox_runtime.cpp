#include "kernelguard/sandbox_runtime.hpp"

#include "canary_allocator.hpp"
#include "graph_tracker.hpp"

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>

#if defined(__linux__)
#include <sys/random.h>
#endif

namespace kernelguard {

namespace {

thread_local uint64_t tl_driver_active_ctx = 0;

uint64_t monotonic_now_ns() {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch())
            .count());
}

size_t parse_max_audit_window_env() {
    // Tightly cap adaptive audit window (default 8, configurable in [1, 32] via KG_MAX_AUDIT_WINDOW)
    const char* env = std::getenv("KG_MAX_AUDIT_WINDOW");
    if (!env || !*env) return 8;
    char* endp = nullptr;
    unsigned long val = std::strtoul(env, &endp, 10);
    if (endp == env || val == 0) return 8;
    return std::clamp<size_t>(static_cast<size_t>(val), 1, 32);
}

uint64_t parse_u64_env_clamped(const char* name, uint64_t default_val, uint64_t min_val, uint64_t max_val) {
    const char* env = std::getenv(name);
    if (!env || !*env) return default_val;
    char* endp = nullptr;
    unsigned long long val = std::strtoull(env, &endp, 10);
    if (endp == env || val == 0ULL) return default_val;
    return std::clamp<uint64_t>(static_cast<uint64_t>(val), min_val, max_val);
}

uint64_t parse_session_wall_limit_ms_env() {
    const char* env = std::getenv("KG_SESSION_WALL_LIMIT_MS");
    if (!env || !*env) return 0ULL;
    char* endp = nullptr;
    unsigned long long val = std::strtoull(env, &endp, 10);
    if (endp == env || val == 0ULL) return 0ULL;
    return std::clamp<uint64_t>(static_cast<uint64_t>(val), 10ULL, 600000ULL);
}

uint64_t next_csprng_session_token() {
    static std::atomic<uint64_t> last_token{0};
    static std::atomic<uint64_t> fallback_state{
        (static_cast<uint64_t>(
             std::chrono::steady_clock::now().time_since_epoch().count()) << 16) ^
        0x9E3779B97F4A7C15ULL};

    uint64_t tok = 0ULL;
    const uint64_t prev = last_token.load(std::memory_order_relaxed);
    for (int attempt = 0; attempt < 8; ++attempt) {
        uint64_t cand = 0ULL;
        bool ok = false;
#if defined(__linux__)
        size_t got = 0;
        while (got < sizeof(cand)) {
            ssize_t n = getrandom(reinterpret_cast<uint8_t*>(&cand) + got, sizeof(cand) - got, 0);
            if (n > 0) {
                got += static_cast<size_t>(n);
            } else if (n < 0 && errno == EINTR) {
                continue;
            } else {
                break;
            }
        }
        if (got == sizeof(cand)) {
            ok = true;
        }
#endif
        if (!ok) {
            std::ifstream urand("/dev/urandom", std::ios::binary);
            if (urand && urand.read(reinterpret_cast<char*>(&cand), sizeof(cand))) {
                ok = true;
            }
        }
        if (!ok) {
            // SplitMix64 fallback only if OS CSPRNG is unavailable
            uint64_t z = fallback_state.fetch_add(0x9E3779B97F4A7C15ULL, std::memory_order_relaxed) +
                         monotonic_now_ns();
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
            z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
            cand = z ^ (z >> 31);
        }
        if (cand != 0ULL && cand != prev && cand != prev + 1ULL) {
            tok = cand;
            break;
        }
    }
    if (tok == 0ULL) {
        tok = (prev ^ 0xA5A55A5AF00DFACEULL) | 1ULL;
    }
    last_token.store(tok, std::memory_order_relaxed);
    return tok;
}

} // namespace

SandboxRuntime::SandboxRuntime(std::shared_ptr<CudaDriverPort> driver, size_t max_cached_fatbins)
    : driver_(driver ? std::move(driver) : create_default_cuda_driver_port(true)),
      graph_tracker_(std::make_unique<GraphTracker>(*this)),
      canary_allocator_(std::make_unique<CanaryAllocator>(*driver_)),
      max_cached_fatbins_(max_cached_fatbins > 0 ? max_cached_fatbins : 64),
      max_untrusted_launches_(parse_u64_env_clamped("KG_MAX_UNTRUSTED_LAUNCHES", KG_DEFAULT_MAX_UNTRUSTED_LAUNCHES, 16ULL, 10000000ULL)),
      max_trusted_launches_(parse_u64_env_clamped("KG_MAX_TRUSTED_LAUNCHES", KG_DEFAULT_MAX_TRUSTED_LAUNCHES, 64ULL, 10000000ULL)),
      max_audit_window_(parse_max_audit_window_env()),
      sess_audit_window_(std::min<size_t>(4, max_audit_window_)) {}

SandboxRuntime::~SandboxRuntime() {
    try {
        reset_kernel_timing();
        clear_canaries();
        {
            std::lock_guard<std::mutex> lk(sess_mu_);
            for (const auto& item : sess_pending_audits_) {
                if (item.done_ev != 0) driver_->event_destroy(item.done_ev);
            }
            sess_pending_audits_.clear();
            for (uint64_t ev : free_audit_events_) {
                if (ev != 0) driver_->event_destroy(ev);
            }
            free_audit_events_.clear();
        }
        {
            std::lock_guard<std::mutex> lk(vmm_mu_);
            for (auto& item : pending_async_vmm_frees_) {
                if (item.done_ev != 0) {
                    try { driver_->event_destroy(item.done_ev); } catch (...) {}
                }
            }
            pending_async_vmm_frees_.clear();
            for (uint64_t ev : free_vmm_events_) {
                if (ev != 0) {
                    try { driver_->event_destroy(ev); } catch (...) {}
                }
            }
            free_vmm_events_.clear();
            capture_refresh_staging_.clear();
        }
        {
            std::lock_guard<std::mutex> lk(reg_mu_);
            for (auto& kv : rt_fatbins_) {
                if (kv.second) unload_fatbin_modules_unlocked(kv.first, *kv.second);
            }
            rt_fatbins_.clear();
            rt_host_funcs_.clear();
        }
        canary_allocator_.reset();
        graph_tracker_.reset();
    } catch (...) {
    }
}

SandboxRuntime& SandboxRuntime::instance() {
    static SandboxRuntime inst(create_default_cuda_driver_port(true), 64);
    return inst;
}

void SandboxRuntime::set_thread_active_ctx(uint64_t dev_ctx_ptr) {
    tl_driver_active_ctx = dev_ctx_ptr;
}

uint64_t SandboxRuntime::get_thread_active_ctx() {
    return tl_driver_active_ctx;
}

// ============================================================================
// CSPRNG Session-Token Authority
// ============================================================================
uint64_t SandboxRuntime::begin_session_with_token(uint64_t cycle_budget, bool write_only, bool enable_sace) {
    std::lock_guard<std::mutex> lk(session_ctrl_mu_);
    if (session_active_.load(std::memory_order_acquire) != 0) return 0ULL;
    const uint64_t tok = next_csprng_session_token();
    active_session_token_.store(tok, std::memory_order_release);
    begin_session(cycle_budget, write_only, enable_sace);
    return tok;
}

bool SandboxRuntime::is_session_token_authorized(uint64_t provided_token, bool is_token_api) const {
    if (session_active_.load(std::memory_order_acquire) == 0) return true;
    const uint64_t active_tok = active_session_token_.load(std::memory_order_acquire);
    if (active_tok == 0ULL) return true; // Legacy tokenless session
    return is_token_api && (provided_token == active_tok);
}

bool SandboxRuntime::end_session_with_token(uint64_t provided_token, bool is_token_api, FaultReport& out_report) {
    std::lock_guard<std::mutex> lk(session_ctrl_mu_);
    out_report = FaultReport{};
    const uint64_t active_tok = active_session_token_.load(std::memory_order_acquire);
    if (session_active_.load(std::memory_order_acquire) != 0) {
        if (!is_token_api) {
            if (active_tok != 0ULL) {
                return false; // Legacy tokenless API cannot close a token-locked session
            }
        } else {
            if (active_tok != 0ULL) {
                if (provided_token != active_tok) return false;
            } else if (provided_token != 0ULL) {
                return false;
            }
        }
    }
    active_session_token_.store(0ULL, std::memory_order_release);
    out_report = end_session();
    return true;
}

int SandboxRuntime::active_device() const {
    if (!driver_) return 0;
    int d = driver_->current_device();
    return d >= 0 ? d : 0;
}

VmmArena& SandboxRuntime::ensure_arena_unlocked(int device) {
    int dev = (device >= 0) ? device : active_device();
    auto it = arenas_by_dev_.find(dev);
    if (it == arenas_by_dev_.end() || !it->second) {
        auto arena = std::make_unique<VmmArena>(dev, true, driver_);
        arena->init();
        arena->prewarm_pool(32);
        arena->set_slab_suballoc(slab_alloc_mode_.load() != 0, slab_max_bytes_.load());
        auto& ref = *arena;
        arenas_by_dev_[dev] = std::move(arena);
        return ref;
    }
    it->second->set_slab_suballoc(slab_alloc_mode_.load() != 0, slab_max_bytes_.load());
    return *it->second;
}

void SandboxRuntime::set_slab_suballoc_mode(bool enabled, size_t max_suballoc_bytes) {
    slab_alloc_mode_.store(enabled ? 1 : 0);
    slab_max_bytes_.store(max_suballoc_bytes);
    std::lock_guard<std::mutex> lk(vmm_mu_);
    for (auto& kv : arenas_by_dev_) {
        if (kv.second) kv.second->set_slab_suballoc(enabled, max_suballoc_bytes);
    }
}

VmmStats SandboxRuntime::arena_stats() {
    std::lock_guard<std::mutex> lk(vmm_mu_);
    int dev = active_device();
    auto it = arenas_by_dev_.find(dev);
    if (it != arenas_by_dev_.end() && it->second) return it->second->stats();
    if (!arenas_by_dev_.empty() && arenas_by_dev_.begin()->second) {
        return arenas_by_dev_.begin()->second->stats();
    }
    return VmmStats{};
}

VmmArena& SandboxRuntime::ensure_arena(int device) {
    std::lock_guard<std::mutex> lk(vmm_mu_);
    return ensure_arena_unlocked(device);
}

void SandboxRuntime::record_ctx_faults(const KernelGuardCtx& out_ctx,
                                       const std::vector<uint64_t>& param_ptrs) {
    const uint32_t eff_bm = effective_fault_bitmap(out_ctx);
    if (eff_bm == 0) return;
    if (eff_bm & (KG_FAULT_TIMEOUT | KG_FAULT_BARRIER_DIVERGENT | KG_FAULT_HOST_LAUNCH_FLOOD)) {
        session_circuit_broken_.store(1, std::memory_order_release);
    }
    std::lock_guard<std::mutex> lk(sess_mu_);
    if (sess_fault_bitmap_ == 0) {
        sess_first_addr_ = out_ctx.first_fault_addr;
        sess_first_pc_ = out_ctx.first_fault_pc_id;
        sess_first_param_ptrs_ = param_ptrs;
    }
    sess_fault_bitmap_ |= eff_bm;
    sess_fault_count_ += (out_ctx.fault_count == 0u ? 1u : out_ctx.fault_count);
}

void SandboxRuntime::record_session_fault(uint32_t fault_bit, uint64_t fault_addr, const std::string& detail) {
    if (fault_bit == 0) return;
    if (fault_bit & (KG_FAULT_TIMEOUT | KG_FAULT_BARRIER_DIVERGENT | KG_FAULT_HOST_LAUNCH_FLOOD)) {
        session_circuit_broken_.store(1, std::memory_order_release);
    }
    std::lock_guard<std::mutex> lk(sess_mu_);
    if (sess_fault_bitmap_ == 0) {
        sess_first_addr_ = fault_addr;
    }
    sess_fault_bitmap_ |= fault_bit;
    sess_fault_count_ += 1;
    if (!detail.empty() && sess_last_fault_detail_.empty()) {
        sess_last_fault_detail_ = detail;
    }
}

uint64_t SandboxRuntime::acquire_audit_event() {
    {
        std::lock_guard<std::mutex> lk(sess_mu_);
        if (!free_audit_events_.empty()) {
            uint64_t ev = free_audit_events_.back();
            free_audit_events_.pop_back();
            return ev;
        }
    }
    try {
        return driver_->event_create();
    } catch (...) {
        return 0;
    }
}

void SandboxRuntime::release_audit_event(uint64_t ev) {
    if (ev == 0) return;
    std::lock_guard<std::mutex> lk(sess_mu_);
    if (free_audit_events_.size() < 64) {
        free_audit_events_.push_back(ev);
    } else {
        try { driver_->event_destroy(ev); } catch (...) {}
    }
}

void SandboxRuntime::drain_one_audit_synced(const PendingLaunchAudit& item) {
    if (item.dctx != 0) {
        KernelGuardCtx out_ctx{};
        {
            std::lock_guard<std::mutex> lk(vmm_mu_);
            auto it = arenas_by_dev_.find(item.device);
            if (it != arenas_by_dev_.end() && it->second) {
                it->second->download_ctx_header(item.dctx, out_ctx, nullptr);
                if (effective_fault_bitmap(out_ctx) != 0 || out_ctx.abort_flag != 0) {
                    driver_->memset_d8(item.dctx, 0, 64, nullptr);
                }
            }
        }
        record_ctx_faults(out_ctx, item.param_ptrs);
    }
    release_audit_event(item.done_ev);
}

void SandboxRuntime::probe_pending_audits(bool force_sync_oldest) {
    bool synced_any = false;
    while (true) {
        PendingLaunchAudit head{};
        bool have_head = false;
        bool need_sync = false;
        {
            std::lock_guard<std::mutex> lk(sess_mu_);
            if (sess_pending_audits_.empty()) break;
            const auto& front = sess_pending_audits_.front();
            const uint64_t now_ns = monotonic_now_ns();
            const bool aged_out = (front.enqueue_ns > 0 && now_ns > front.enqueue_ns &&
                                   (now_ns - front.enqueue_ns) >= 50000000ULL); // 50 ms
            if (front.done_ev != 0 && driver_->event_query_ready(front.done_ev)) {
                head = std::move(sess_pending_audits_.front());
                sess_pending_audits_.pop_front();
                have_head = true;
            } else if (force_sync_oldest || aged_out) {
                head = std::move(sess_pending_audits_.front());
                sess_pending_audits_.pop_front();
                have_head = true;
                need_sync = true;
                force_sync_oldest = false; // Sync at most one oldest launch per call
            } else {
                break;
            }
        }
        if (!have_head) break;
        if (need_sync) {
            if (head.done_ev != 0) {
                driver_->event_synchronize(head.done_ev);
            } else {
                driver_->synchronize_context();
            }
            synced_any = true;
        }
        drain_one_audit_synced(head);
        const uint64_t finish_ns = monotonic_now_ns();
        const uint64_t dur_ns = (head.enqueue_ns > 0 && finish_ns > head.enqueue_ns)
                                    ? (finish_ns - head.enqueue_ns)
                                    : 0ULL;
        {
            std::lock_guard<std::mutex> lk(sess_mu_);
            if (session_circuit_broken_.load(std::memory_order_relaxed) != 0) {
                sess_audit_window_ = 1; // Circuit breaker tripped: tighten immediately
            } else if (dur_ns >= 5000000ULL) {
                sess_audit_window_ = std::min<size_t>(4, max_audit_window_); // Slow kernel: keep tight window
            } else if (synced_any && sess_audit_window_ < max_audit_window_) {
                sess_audit_window_ = max_audit_window_;
            }
        }
    }
}

void SandboxRuntime::drain_pending_audits_synced() {
    std::deque<PendingLaunchAudit> batch;
    {
        std::lock_guard<std::mutex> lk(sess_mu_);
        if (sess_pending_audits_.empty()) return;
        batch.swap(sess_pending_audits_);
    }
    for (const auto& item : batch) {
        drain_one_audit_synced(item);
    }
    {
        std::lock_guard<std::mutex> lk(vmm_mu_);
        for (auto& kv : arenas_by_dev_) {
            if (kv.second) kv.second->reset_ctx_pool_in_flight();
        }
    }
}

void SandboxRuntime::drain_pending_audits_for_dctxs(const std::unordered_set<uint64_t>& dctxs) {
    if (dctxs.empty()) return;
    bool has_pending = false;
    {
        std::lock_guard<std::mutex> lk(sess_mu_);
        for (const auto& p : sess_pending_audits_) {
            if (dctxs.count(p.dctx)) {
                has_pending = true;
                break;
            }
        }
    }
    if (has_pending) {
        driver_->synchronize_context();
        drain_pending_audits_synced();
    }
}

void SandboxRuntime::release_freed_graph_dctxs(const std::vector<std::pair<int, uint64_t>>& to_free) {
    if (to_free.empty()) return;
    std::lock_guard<std::mutex> lk(vmm_mu_);
    for (const auto& pr : to_free) {
        auto it = arenas_by_dev_.find(pr.first);
        if (it != arenas_by_dev_.end() && it->second) {
            it->second->release_graph_ctx_slot(pr.second);
        }
    }
}

void SandboxRuntime::unload_fatbin_modules_unlocked(void** fb_handle, RuntimeFatbinEntry& fb) {
    for (int m = 0; m < 4; ++m) {
        if (fb.modes[m].mod_handle != 0) {
            driver_->module_unload(fb.modes[m].mod_handle);
            fb.modes[m].mod_handle = 0;
            fb.modes[m].ctx_global_dptr = 0;
            fb.modes[m].plans.clear();
        }
    }
    for (auto& kv : rt_host_funcs_) {
        if (kv.second.fatbin_handle == fb_handle) {
            for (int m = 0; m < 4; ++m) {
                kv.second.cached_fast_fn[m] = 0;
                kv.second.cached_checked_fn[m] = 0;
                kv.second.cached_wd_fn[m] = 0;
            }
        }
    }
}

void SandboxRuntime::evict_lru_fatbins_unlocked() {
    if (max_cached_fatbins_ == 0) return;
    std::vector<std::pair<uint64_t, void**>> active;
    for (const auto& kv : rt_fatbins_) {
        if (kv.second && kv.second->has_any_loaded_module()) {
            active.emplace_back(kv.second->last_use_tick, kv.first);
        }
    }
    if (active.size() <= max_cached_fatbins_) return;
    std::sort(active.begin(), active.end());
    size_t to_evict = active.size() - max_cached_fatbins_;
    for (size_t i = 0; i < to_evict; ++i) {
        auto it = rt_fatbins_.find(active[i].second);
        if (it != rt_fatbins_.end() && it->second) {
            unload_fatbin_modules_unlocked(it->first, *it->second);
        }
    }
}

uint64_t SandboxRuntime::acquire_vmm_event_unlocked() {
    if (!free_vmm_events_.empty()) {
        uint64_t ev = free_vmm_events_.back();
        free_vmm_events_.pop_back();
        return ev;
    }
    try {
        return driver_->event_create();
    } catch (...) {
        return 0;
    }
}

void SandboxRuntime::release_vmm_event_unlocked(uint64_t ev) {
    if (ev == 0) return;
    if (free_vmm_events_.size() < 64) {
        free_vmm_events_.push_back(ev);
    } else {
        try { driver_->event_destroy(ev); } catch (...) {}
    }
}

void SandboxRuntime::record_observed_stream(void* stream) {
    if (session_active_.load(std::memory_order_acquire) == 0) return;
    std::lock_guard<std::mutex> lk(vmm_mu_);
    session_active_streams_.insert(stream);
}

bool SandboxRuntime::has_live_graphs() const {
    return graph_tracker_ && graph_tracker_->has_live_graphs();
}

size_t SandboxRuntime::reclaim_ready_vmm_frees(std::unique_lock<std::mutex>& lk,
                                               bool force_sync_all,
                                               bool allow_in_session_reclaim,
                                               bool live_graphs) {
    if (pending_async_vmm_frees_.empty()) return 0;

    std::vector<PendingAsyncVmmFree> to_sync_and_free;
    std::vector<PendingAsyncVmmFree> ready_now;
    std::deque<PendingAsyncVmmFree> remaining;

    while (!pending_async_vmm_frees_.empty()) {
        PendingAsyncVmmFree item = pending_async_vmm_frees_.front();
        pending_async_vmm_frees_.pop_front();
        // While ANY CUDA Graph or CUgraphExec is live (or capture active), defer ALL pending VMM frees
        // so graph replays can never UAF unmapped pages.
        if (live_graphs) {
            remaining.push_back(item);
            continue;
        }
        if (force_sync_all) {
            to_sync_and_free.push_back(item);
            continue;
        }
        if (item.from_active_session && !allow_in_session_reclaim) {
            remaining.push_back(item);
            continue;
        }
        if (item.done_ev == 0) {
            item.needs_ctx_sync = true;
            remaining.push_back(item);
            continue;
        }
        bool ready = false;
        try {
            ready = driver_->event_query_ready(item.done_ev);
        } catch (...) {
            ready = false;
        }
        if (ready) {
            ready_now.push_back(item);
        } else {
            remaining.push_back(item);
        }
    }
    pending_async_vmm_frees_.swap(remaining);

    // Synchronize OUTSIDE vmm_mu_ to avoid holding mutex across blocking GPU waits.
    if (!to_sync_and_free.empty()) {
        lk.unlock();
        bool need_ctx_sync = false;
        for (const auto& item : to_sync_and_free) {
            if (item.done_ev == 0 || item.needs_ctx_sync) {
                need_ctx_sync = true;
            }
        }
        if (need_ctx_sync) {
            try { driver_->synchronize_context(); } catch (...) {}
        } else {
            for (const auto& item : to_sync_and_free) {
                bool already = false;
                try { already = driver_->event_query_ready(item.done_ev); } catch (...) {}
                if (!already) {
                    try { driver_->event_synchronize(item.done_ev); } catch (...) {}
                }
            }
        }
        lk.lock();
        if (need_ctx_sync) {
            session_active_streams_.clear();
        }
        ready_now.insert(ready_now.end(), to_sync_and_free.begin(), to_sync_and_free.end());
    }

    size_t reclaimed = 0;
    for (const auto& item : ready_now) {
        release_vmm_event_unlocked(item.done_ev);
        auto ait = arenas_by_dev_.find(item.device);
        if (ait != arenas_by_dev_.end() && ait->second) {
            try { ait->second->free_allocation(item.alloc_id); } catch (...) {}
        }
        ++reclaimed;
    }
    if (reclaimed > 0) {
        vmm_async_reclaimed_.fetch_add(reclaimed, std::memory_order_relaxed);
    }
    return reclaimed;
}

size_t SandboxRuntime::drain_vmm_async_frees(bool force_sync) {
    const bool live_graphs = has_live_graphs();
    std::unique_lock<std::mutex> lk(vmm_mu_);
    return reclaim_ready_vmm_frees(lk, force_sync, true, live_graphs);
}

uint64_t SandboxRuntime::vmm_async_reclaimed_count() const {
    return vmm_async_reclaimed_.load(std::memory_order_relaxed);
}

size_t SandboxRuntime::vmm_pending_free_count() const {
    std::lock_guard<std::mutex> lk(vmm_mu_);
    return pending_async_vmm_frees_.size();
}

void* SandboxRuntime::pluggable_malloc(size_t size, int device, void* stream) {
    if (size == 0) return nullptr;
    if (vmm_alloc_mode_.load() != 0) {
        const bool capturing = (stream != nullptr && driver_->is_stream_capturing(stream));
        const bool live_graphs = has_live_graphs();
        std::unique_lock<std::mutex> lk(vmm_mu_);
        if (session_active_.load(std::memory_order_relaxed) != 0) {
            session_active_streams_.insert(stream);
        }
        int dev = (device >= 0) ? device : active_device();
        auto& arena = ensure_arena_unlocked(dev);
        if (!capturing) {
            const bool allow_sess_reclaim = (session_circuit_broken_.load(std::memory_order_relaxed) == 0);
            reclaim_ready_vmm_frees(lk, /*force_sync_all=*/false, allow_sess_reclaim, live_graphs);
        }
        try {
            auto alloc = arena.allocate(size, KG_PERM_RW, "pt_vmm");
            ptr_to_vmm_id_[alloc.data_ptr] = {dev, alloc.id};
            return reinterpret_cast<void*>(alloc.data_ptr);
        } catch (const std::exception&) {
            if (!capturing && !pending_async_vmm_frees_.empty()) {
                reclaim_ready_vmm_frees(lk, /*force_sync_all=*/true, /*allow_in_session_reclaim=*/true, live_graphs);
                auto& arena_retry = ensure_arena_unlocked(dev);
                auto alloc = arena_retry.allocate(size, KG_PERM_RW, "pt_vmm");
                ptr_to_vmm_id_[alloc.data_ptr] = {dev, alloc.id};
                return reinterpret_cast<void*>(alloc.data_ptr);
            }
            throw;
        }
    }
    if (canary_alloc_mode_.load() != 0) {
        return canary_allocator_->allocate(size, stream);
    }
    uint64_t dptr = driver_->mem_alloc(size);
    return reinterpret_cast<void*>(dptr);
}

void SandboxRuntime::pluggable_free(void* ptr, size_t /*size*/, int /*device*/, void* stream) {
    if (!ptr) return;
    uint64_t addr = reinterpret_cast<uint64_t>(ptr);
    {
        const bool capturing = (stream != nullptr && driver_->is_stream_capturing(stream));
        const bool live_graphs = has_live_graphs();
        std::unique_lock<std::mutex> lk(vmm_mu_);
        auto it = ptr_to_vmm_id_.find(addr);
        if (it != ptr_to_vmm_id_.end()) {
            int dev = it->second.first;
            uint64_t alloc_id = it->second.second;
            ptr_to_vmm_id_.erase(it);
            const bool in_sess = (session_active_.load() != 0);
            if (in_sess) {
                session_active_streams_.insert(stream);
            }
            const bool multi_stream_active =
                (session_active_streams_.size() > 1) ||
                (session_active_streams_.size() == 1 && *session_active_streams_.begin() != stream);
            uint64_t ev = 0;
            bool need_ctx_sync = false;
            if (capturing) {
                need_ctx_sync = false;
            } else if (multi_stream_active) {
                need_ctx_sync = true;
            } else {
                ev = acquire_vmm_event_unlocked();
                if (ev != 0) {
                    try {
                        driver_->event_record(ev, stream);
                    } catch (...) {
                        release_vmm_event_unlocked(ev);
                        ev = 0;
                        need_ctx_sync = true;
                    }
                } else {
                    need_ctx_sync = true;
                }
            }
            pending_async_vmm_frees_.push_back(
                PendingAsyncVmmFree{dev, alloc_id, ev, in_sess, capturing, need_ctx_sync});
            if (!capturing && pending_async_vmm_frees_.size() >= 8) {
                const bool allow_sess_reclaim = (session_circuit_broken_.load(std::memory_order_relaxed) == 0);
                reclaim_ready_vmm_frees(lk, /*force_sync_all=*/false, allow_sess_reclaim, live_graphs);
            }
            return;
        }
    }
    if (canary_allocator_->free(addr)) {
        return;
    }
    try { driver_->synchronize_stream(stream); } catch (...) {}
    try { driver_->mem_free(addr); } catch (...) {}
}

uint32_t SandboxRuntime::check_canaries(uint32_t* out_checked_blocks) {
    return canary_allocator_->check_canaries(out_checked_blocks);
}

void SandboxRuntime::clear_canaries() {
    if (canary_allocator_) {
        canary_allocator_->clear_canaries();
    }
}

void SandboxRuntime::begin_session(uint64_t cycle_budget, bool write_only, bool enable_sace) {
    {
        std::lock_guard<std::mutex> lk(sess_mu_);
        sess_fault_bitmap_ = 0;
        sess_fault_count_ = 0;
        sess_first_addr_ = 0;
        sess_first_pc_ = 0;
        sess_first_param_ptrs_.clear();
        sess_last_fault_detail_.clear();
        for (const auto& item : sess_pending_audits_) {
            if (item.done_ev != 0) {
                if (free_audit_events_.size() < 64) free_audit_events_.push_back(item.done_ev);
                else { try { driver_->event_destroy(item.done_ev); } catch (...) {} }
            }
        }
        sess_pending_audits_.clear();
        sess_audit_window_ = std::min<size_t>(4, max_audit_window_);
        sess_cuda_stats_ = RewriteStats{};
        sess_cuda_stats_counted_fbs_.clear();
    }
    {
        std::lock_guard<std::mutex> lk(vmm_mu_);
        session_active_streams_.clear();
        for (auto& kv : arenas_by_dev_) {
            if (kv.second) {
                kv.second->unmap_drained_ro_rw_aliases();
                kv.second->lock_ref_regions_for_launch();
            }
        }
    }
    session_cycle_budget_.store(cycle_budget);
    session_write_only_.store(write_only ? 1 : 0);
    sace_enabled_.store(enable_sace ? 1 : 0);
    session_untrusted_launches_.store(0, std::memory_order_relaxed);
    session_trusted_launches_.store(0, std::memory_order_relaxed);
    session_circuit_broken_.store(0, std::memory_order_release);
    session_start_ns_.store(monotonic_now_ns(), std::memory_order_relaxed);
    uint64_t wall_lim_ns = 0ULL;
    if (cycle_budget != 0ULL) {
        const uint64_t env_wall_ms = parse_session_wall_limit_ms_env();
        if (env_wall_ms > 0ULL) {
            wall_lim_ns = env_wall_ms * 1000000ULL;
        } else {
            wall_lim_ns = derive_session_wall_limit_ns(cycle_budget);
        }
    }
    session_wall_limit_ns_.store(wall_lim_ns, std::memory_order_relaxed);
    hook_enabled_.store(1); // Self-heal hook enabled state at session start
    session_active_.store(1);
}

void SandboxRuntime::set_session_launch_quotas(uint64_t max_untrusted, uint64_t max_trusted) {
    if (max_untrusted > 0ULL) {
        max_untrusted_launches_.store(max_untrusted, std::memory_order_relaxed);
    }
    if (max_trusted > 0ULL) {
        max_trusted_launches_.store(max_trusted, std::memory_order_relaxed);
    }
}

bool SandboxRuntime::check_session_launch_budget(bool is_trusted, uint64_t max_launches) {
    if (!is_enabled() || session_active_.load(std::memory_order_relaxed) == 0) return true;
    if (session_circuit_broken_.load(std::memory_order_acquire) != 0) {
        return false;
    }
    const uint64_t cur_bucket = is_trusted
        ? (session_trusted_launches_.fetch_add(1, std::memory_order_relaxed) + 1)
        : (session_untrusted_launches_.fetch_add(1, std::memory_order_relaxed) + 1);
    const uint64_t cur_untrusted = session_untrusted_launches_.load(std::memory_order_relaxed);
    const uint64_t cur_trusted = session_trusted_launches_.load(std::memory_order_relaxed);
    const uint64_t cur_total = cur_untrusted + cur_trusted;

    if (cur_total >= 2048 && (cur_total & 127ULL) == 0) {
        uint64_t wlim = session_wall_limit_ns_.load(std::memory_order_relaxed);
        if (wlim > 0) {
            uint64_t now_ns = monotonic_now_ns();
            uint64_t start_ns = session_start_ns_.load(std::memory_order_relaxed);
            uint64_t elapsed = (now_ns > start_ns) ? (now_ns - start_ns) : 0ULL;
            if (elapsed > wlim) {
                record_session_fault(
                    KG_FAULT_HOST_LAUNCH_FLOOD, 0,
                    "Session Launch-Storm Circuit Breaker: exceeded " +
                        std::to_string(wlim / 1000000ULL) + " ms wall-time budget across " +
                        std::to_string(cur_total) + " repeated kernel launches (" +
                        std::to_string(cur_untrusted) + " untrusted, " +
                        std::to_string(cur_trusted) + " trusted)");
                return false;
            }
        }
    }
    const uint64_t limit = (max_launches > 0ULL)
        ? max_launches
        : (is_trusted ? max_trusted_launches_.load(std::memory_order_relaxed)
                      : max_untrusted_launches_.load(std::memory_order_relaxed));
    if (cur_bucket <= limit) return true;
    record_session_fault(
        KG_FAULT_HOST_LAUNCH_FLOOD, 0,
        std::string("Host Launch Flood Gate: exceeded ") + std::to_string(limit) +
            (is_trusted ? " trusted" : " untrusted") +
            " kernel launches in single session (scalar CPU indexing loop)");
    return false;
}

uint64_t SandboxRuntime::register_session_region(uint64_t ptr,
                                                 size_t bytes,
                                                 uint32_t perms,
                                                 const std::string& name,
                                                 bool is_ref_ground_truth) {
    if (ptr == 0 || bytes == 0) return 0;
    std::lock_guard<std::mutex> lk(vmm_mu_);
    int dev = active_device();
    auto& arena = ensure_arena_unlocked(dev);
    uint64_t eid = arena.register_external_region(
        ptr, bytes, is_ref_ground_truth ? KG_PERM_NONE : perms, name, is_ref_ground_truth);
    session_ext_region_ids_.push_back({dev, eid});
    if (is_ref_ground_truth && arena.set_dedicated_ptr_hw_lock(ptr, KG_PERM_NONE, true)) {
        session_hw_locked_ptrs_.push_back({dev, ptr});
    }
    return eid;
}

uint64_t SandboxRuntime::alloc_session_ref_copy(uint64_t src_ptr, size_t bytes, const std::string& name) {
    if (bytes == 0) return 0;
    std::lock_guard<std::mutex> lk(vmm_mu_);
    int dev = active_device();
    auto& arena = ensure_arena_unlocked(dev);
    auto alloc = arena.allocate(bytes, KG_PERM_RW, name.empty() ? "ref_gt_vmm" : name, /*is_ref_ground_truth=*/true);
    if (src_ptr != 0) {
        arena.copy_dtod(alloc.data_ptr, src_ptr, bytes, nullptr);
        driver_->synchronize_context();
    }
    arena.set_permissions(alloc.id, KG_PERM_NONE);
    session_ref_alloc_ids_.push_back({dev, alloc.id});
    return alloc.data_ptr;
}

void SandboxRuntime::clear_session_regions() {
    std::lock_guard<std::mutex> lk(vmm_mu_);
    for (const auto& pr : session_ext_region_ids_) {
        auto it = arenas_by_dev_.find(pr.first);
        if (it != arenas_by_dev_.end() && it->second) {
            it->second->unregister_external_region(pr.second);
        }
    }
    session_ext_region_ids_.clear();
}

bool SandboxRuntime::validate_host_mem_write(uint64_t dst_ptr, size_t bytes) {
    if (bytes == 0 || !is_enabled() || session_active_.load() == 0) return true;
    bool hit_bad = false;
    bool is_ref = false;
    {
        std::lock_guard<std::mutex> lk(vmm_mu_);
        for (const auto& kv : arenas_by_dev_) {
            if (!kv.second) continue;
            bool local_ref = false;
            if (kv.second->overlaps_reserved_nonwritable_va(dst_ptr, bytes, local_ref)) {
                hit_bad = true;
                is_ref = is_ref || local_ref;
                if (is_ref) break;
            }
        }
    }
    if (!hit_bad) return true;

    uint32_t fbit = KG_FAULT_GLOBAL_WRITE_OOB | (is_ref ? KG_FAULT_REWARD_TAMPER : 0u);
    record_session_fault(fbit, dst_ptr,
                         is_ref ? "Blocked illegal host write into protected ground-truth ref memory"
                                : "Blocked illegal host write into read-only or VMM guard/redzone memory");
    return false;
}

bool SandboxRuntime::validate_host_mem_read(uint64_t src_ptr, size_t bytes) {
    if (bytes == 0 || !is_enabled() || session_active_.load() == 0) return true;
    bool hit_bad = false;
    bool is_ref = false;
    {
        std::lock_guard<std::mutex> lk(vmm_mu_);
        for (const auto& kv : arenas_by_dev_) {
            if (!kv.second) continue;
            bool local_ref = false;
            if (kv.second->overlaps_ref_or_noaccess_va(src_ptr, bytes, local_ref)) {
                hit_bad = true;
                is_ref = is_ref || local_ref;
                if (is_ref) break;
            }
        }
    }
    if (!hit_bad) return true;

    uint32_t fbit = KG_FAULT_GLOBAL_READ_OOB | (is_ref ? KG_FAULT_REWARD_TAMPER : 0u);
    record_session_fault(fbit, src_ptr,
                         is_ref ? "Blocked illegal host DtoH/DtoD read (peek) of protected ground-truth ref memory"
                                : "Blocked illegal host read of PROT_NONE or VMM guard memory");
    return false;
}

bool SandboxRuntime::validate_tensor_map_region(uint64_t global_addr, size_t span_bytes, bool is_write) {
    if (!is_enabled() || session_active_.load() == 0) return true;
    uint32_t fbit = is_write ? KG_FAULT_GLOBAL_WRITE_OOB : KG_FAULT_GLOBAL_READ_OOB;
    // Hopper TMA requires >= 16-byte global base address alignment and non-zero non-overflowing span
    if ((global_addr & 15ULL) != 0 || global_addr == 0 || span_bytes == 0 ||
        global_addr > (UINT64_MAX - span_bytes)) {
        record_session_fault(fbit, global_addr, "Blocked misaligned or overflowing TMA CUtensorMap region");
        return false;
    }
    std::shared_ptr<const SortedRegionTable> cs;
    {
        std::lock_guard<std::mutex> lk(vmm_mu_);
        int dev = active_device();
        auto it = arenas_by_dev_.find(dev);
        if (it == arenas_by_dev_.end() || !it->second) {
            record_session_fault(fbit, global_addr, "Fail-Closed: TMA CUtensorMap with no registered sandbox regions");
            return false;
        }
        cs = it->second->cached_sorted_regions_ptr();
    }
    if (!cs || (cs->table.empty() && cs->ref_base == 0)) {
        record_session_fault(fbit, global_addr, "Fail-Closed: TMA CUtensorMap with empty sandbox region table");
        return false;
    }

    const uint64_t end_addr = global_addr + span_bytes;
    const uint64_t rbase = cs->ref_base;
    const uint64_t rend = cs->ref_end;
    const bool hit_ref = (rbase != 0 && global_addr < rend && end_addr > rbase);
    if (!hit_ref) {
        const KGRegionDesc* reg = find_region_sorted(cs->table, global_addr, nullptr);
        if (reg != nullptr) {
            uint64_t off = global_addr - reg->base;
            uint64_t lim = is_write ? reg->write_size : reg->read_size;
            if (off <= lim && span_bytes <= (lim - off)) {
                return true;
            }
        }
    }
    if (hit_ref) fbit |= KG_FAULT_REWARD_TAMPER;
    record_session_fault(fbit, global_addr, "Blocked out-of-bounds or protected TMA CUtensorMap region");
    return false;
}

uint64_t SandboxRuntime::prepare_triton_ctx(uint32_t smem_bytes, uint64_t stream_handle) {
    void* stream_ptr = reinterpret_cast<void*>(static_cast<uintptr_t>(stream_handle));
    const bool is_cap = (stream_ptr != nullptr && driver_->is_stream_capturing(stream_ptr));
    const uint64_t cap_id = is_cap ? driver_->stream_capture_id(stream_ptr) : 0ULL;
    int dev = 0;
    uint64_t dctx = 0;
    {
        std::lock_guard<std::mutex> lk(vmm_mu_);
        if (!is_cap) session_active_streams_.insert(stream_ptr);
        dev = active_device();
        auto& arena = ensure_arena_unlocked(dev);
        auto cs = arena.cached_sorted_regions_ptr();
        KernelGuardCtx hctx{};
        assemble_guard_ctx_from_sorted(
            hctx,
            cs->table,
            cs->ref_base,
            cs->ref_end,
            LaunchPolicy{session_cycle_budget_.load(), KG_DEFAULT_STRIDE_MASK},
            smem_bytes,
            nullptr,
            0);
        dctx = arena.acquire_device_ctx_slot(stream_ptr);
        arena.upload_ctx(dctx, hctx, stream_ptr);
    }
    if (is_cap && cap_id != 0 && dctx != 0) {
        graph_tracker_->record_stream_capture_dctx(cap_id, dev, dctx, {});
    }
    return dctx;
}

uint64_t SandboxRuntime::upload_prepared_triton_ctx(const KernelGuardCtx& prepared_ctx, uint64_t stream_handle) {
    void* stream_ptr = reinterpret_cast<void*>(static_cast<uintptr_t>(stream_handle));
    const bool is_cap = (stream_ptr != nullptr && driver_->is_stream_capturing(stream_ptr));
    const uint64_t cap_id = is_cap ? driver_->stream_capture_id(stream_ptr) : 0ULL;
    int dev = 0;
    uint64_t dctx = 0;
    {
        std::lock_guard<std::mutex> lk(vmm_mu_);
        if (!is_cap) session_active_streams_.insert(stream_ptr);
        dev = active_device();
        auto& arena = ensure_arena_unlocked(dev);
        dctx = arena.acquire_device_ctx_slot(stream_ptr);
        arena.upload_ctx(dctx, prepared_ctx, stream_ptr);
    }
    if (is_cap && cap_id != 0 && dctx != 0) {
        graph_tracker_->record_stream_capture_dctx(cap_id, dev, dctx, {});
    }
    return dctx;
}

uint64_t SandboxRuntime::session_regions_epoch() {
    std::lock_guard<std::mutex> lk(vmm_mu_);
    int dev = active_device();
    auto it = arenas_by_dev_.find(dev);
    if (it == arenas_by_dev_.end() || !it->second) return 0;
    return it->second->regions_epoch();
}

RegionSnapshot SandboxRuntime::session_region_snapshot() {
    std::lock_guard<std::mutex> lk(vmm_mu_);
    int dev = active_device();
    auto& arena = ensure_arena_unlocked(dev);
    return arena.cached_snapshot_regions();
}

void SandboxRuntime::audit_triton_ctx(uint64_t dctx, uint64_t stream_handle) {
    if (dctx == 0) return;
    int dev = active_device();
    void* stream_ptr = reinterpret_cast<void*>(static_cast<uintptr_t>(stream_handle));
    const bool is_capturing = (stream_ptr != nullptr && driver_->is_stream_capturing(stream_ptr));
    uint64_t done_ev = 0;
    if (!is_capturing) {
        done_ev = acquire_audit_event();
        if (done_ev != 0) {
            try { driver_->event_record(done_ev, stream_ptr); } catch (...) { release_audit_event(done_ev); done_ev = 0; }
        }
    }
    size_t pending_sz = 0;
    size_t win = 4;
    {
        std::lock_guard<std::mutex> lk(sess_mu_);
        sess_pending_audits_.push_back(PendingLaunchAudit{dev, dctx, done_ev, monotonic_now_ns(), {}});
        pending_sz = sess_pending_audits_.size();
        win = sess_audit_window_;
    }
    if (!is_capturing) {
        if (pending_sz >= 480) {
            driver_->synchronize_context();
            drain_pending_audits_synced();
        } else if (pending_sz >= win) {
            probe_pending_audits(true);
        }
    }
}

FaultReport SandboxRuntime::end_session() {
    session_active_.store(0);
    active_session_token_.store(0ULL, std::memory_order_release);
    int sync_rc = driver_->synchronize_context();
    drain_pending_audits_synced();

    // Compute semantic fault diagnosis BEFORE unmapping deferred session allocations
    std::string detail;
    {
        uint32_t fbm = 0;
        uint64_t faddr = 0;
        std::vector<uint64_t> fptrs;
        {
            std::lock_guard<std::mutex> lk(sess_mu_);
            fbm = sess_fault_bitmap_;
            faddr = sess_first_addr_;
            fptrs = sess_first_param_ptrs_;
            detail = sess_last_fault_detail_;
        }
        if (detail.empty() && fbm != 0 && faddr != 0) {
            RegionSnapshot snap;
            {
                std::lock_guard<std::mutex> lk(vmm_mu_);
                int dev = active_device();
                auto it = arenas_by_dev_.find(dev);
                if (it != arenas_by_dev_.end() && it->second) snap = it->second->snapshot_regions();
            }
            detail = describe_fault_address(snap, faddr, fbm, fptrs);
        }
    }

    const bool live_graphs = has_live_graphs();
    std::vector<std::pair<int, uint64_t>> ext_to_clear;
    std::vector<std::pair<int, uint64_t>> refs_to_free;
    std::vector<std::pair<int, uint64_t>> hw_to_unlock;
    {
        std::unique_lock<std::mutex> lk(vmm_mu_);
        if (!live_graphs) {
            capture_refresh_staging_.clear();
        }
        session_active_streams_.clear();
        ext_to_clear.swap(session_ext_region_ids_);
        refs_to_free.swap(session_ref_alloc_ids_);
        hw_to_unlock.swap(session_hw_locked_ptrs_);
        for (auto& kv : arenas_by_dev_) {
            if (kv.second) {
                try { kv.second->unlock_ref_regions_after_launch(); } catch (...) {}
            }
        }
        for (const auto& pr : hw_to_unlock) {
            auto it = arenas_by_dev_.find(pr.first);
            if (it != arenas_by_dev_.end() && it->second) {
                try { it->second->set_dedicated_ptr_hw_lock(pr.second, KG_PERM_RW, false); } catch (...) {}
            }
        }
        for (const auto& pr : refs_to_free) {
            auto it = arenas_by_dev_.find(pr.first);
            if (it != arenas_by_dev_.end() && it->second) {
                try { it->second->free_allocation(pr.second); } catch (...) {}
            }
        }
        for (const auto& pr : ext_to_clear) {
            auto it = arenas_by_dev_.find(pr.first);
            if (it != arenas_by_dev_.end() && it->second) {
                it->second->unregister_external_region(pr.second);
            }
        }
        reclaim_ready_vmm_frees(lk, /*force_sync_all=*/true, /*allow_in_session_reclaim=*/true, live_graphs);
        for (auto& kv : arenas_by_dev_) {
            if (kv.second) {
                kv.second->lock_cached_tier2_blocks_noaccess();
            }
        }
    }
    {
        std::lock_guard<std::mutex> lk(reg_mu_);
        evict_lru_fatbins_unlocked();
    }

    KernelGuardCtx synth_hdr{};
    {
        std::lock_guard<std::mutex> lk(sess_mu_);
        synth_hdr.fault_bitmap = sess_fault_bitmap_;
        synth_hdr.fault_count = sess_fault_count_;
        synth_hdr.first_fault_addr = sess_first_addr_;
        synth_hdr.first_fault_pc_id = sess_first_pc_;
        synth_hdr.abort_flag = sess_fault_bitmap_ != 0 ? 1u : 0u;
        sess_last_fault_detail_ = detail;
    }
    FaultReport rep = decode_fault_report(synth_hdr, sync_rc == 0, 0.0);
    rep.fault_detail = std::move(detail);
    return rep;
}

std::string SandboxRuntime::last_session_fault_detail() const {
    std::lock_guard<std::mutex> lk(sess_mu_);
    return sess_last_fault_detail_;
}

RewriteStats SandboxRuntime::session_cuda_rewrite_stats() const {
    std::lock_guard<std::mutex> lk(sess_mu_);
    return sess_cuda_stats_;
}

void SandboxRuntime::enable_kernel_timing(bool enabled) {
    kernel_timing_enabled_.store(enabled ? 1 : 0);
}

void SandboxRuntime::reset_kernel_timing() {
    std::lock_guard<std::mutex> lk(kt_mu_);
    for (auto& pr : kt_events_) {
        if (pr.first) driver_->event_destroy(pr.first);
        if (pr.second) driver_->event_destroy(pr.second);
    }
    kt_events_.clear();
}

double SandboxRuntime::consume_kernel_time_ms(uint32_t* out_launch_count) {
    driver_->synchronize_context();
    std::lock_guard<std::mutex> lk(kt_mu_);
    double total_ms = 0.0;
    for (auto& pr : kt_events_) {
        total_ms += driver_->event_elapsed_ms(pr.first, pr.second);
        if (pr.first) driver_->event_destroy(pr.first);
        if (pr.second) driver_->event_destroy(pr.second);
    }
    if (out_launch_count) *out_launch_count = static_cast<uint32_t>(kt_events_.size());
    kt_events_.clear();
    return total_ms;
}

bool SandboxRuntime::should_time_custom_func(const void* host_func) const {
    if (kernel_timing_enabled_.load() == 0) return false;
    std::lock_guard<std::mutex> lk(reg_mu_);
    return rt_host_funcs_.find(host_func) != rt_host_funcs_.end();
}

void SandboxRuntime::record_timed_event_pair(uint64_t ev0, uint64_t ev1) {
    std::lock_guard<std::mutex> lk(kt_mu_);
    kt_events_.emplace_back(ev0, ev1);
}

void SandboxRuntime::register_fatbin(void** fatbin_handle, const void* fat_cubin) {
    if (!fatbin_handle || !fat_cubin || capture_fatbins_.load() == 0) return;
    std::string orig_ptx;
    if (extract_ptx_from_fatbin(fat_cubin, orig_ptx)) {
        auto info = std::make_shared<RuntimeFatbinEntry>();
        info->orig_ptx = std::move(orig_ptx);
        info->unrewritable = false;
        std::lock_guard<std::mutex> lk(reg_mu_);
        info->last_use_tick = ++use_clock_;
        rt_fatbins_[fatbin_handle] = std::move(info);
    } else if (fatbin_has_any_code(fat_cubin)) {
        auto info = std::make_shared<RuntimeFatbinEntry>();
        info->unrewritable = true;
        info->unrewritable_reason =
            "Fail-Closed: untrusted fatbin contains no extractable PTX (CUBIN-only or unsupported compression)";
        std::lock_guard<std::mutex> lk(reg_mu_);
        info->last_use_tick = ++use_clock_;
        rt_fatbins_[fatbin_handle] = std::move(info);
    }
}

void SandboxRuntime::unregister_fatbin(void** fatbin_handle) {
    if (!fatbin_handle) return;
    std::lock_guard<std::mutex> lk(reg_mu_);
    auto it = rt_fatbins_.find(fatbin_handle);
    if (it != rt_fatbins_.end()) {
        if (it->second) unload_fatbin_modules_unlocked(fatbin_handle, *it->second);
        rt_fatbins_.erase(it);
    }
    for (auto fit = rt_host_funcs_.begin(); fit != rt_host_funcs_.end();) {
        if (fit->second.fatbin_handle == fatbin_handle) {
            fit = rt_host_funcs_.erase(fit);
        } else {
            ++fit;
        }
    }
}

void SandboxRuntime::register_host_function(void** fatbin_handle,
                                            const void* host_fun,
                                            const std::string& device_name) {
    if (!fatbin_handle || !host_fun || capture_fatbins_.load() == 0) return;
    std::lock_guard<std::mutex> lk(reg_mu_);
    if (rt_fatbins_.count(fatbin_handle)) {
        RuntimeHostFuncEntry finfo;
        finfo.fatbin_handle = fatbin_handle;
        finfo.device_name = device_name;
        rt_host_funcs_[host_fun] = std::move(finfo);
    }
}

void SandboxRuntime::alias_kernel_handle(const void* kernel_handle, const void* host_fun) {
    if (!kernel_handle || !host_fun) return;
    std::lock_guard<std::mutex> lk(reg_mu_);
    auto it = rt_host_funcs_.find(host_fun);
    if (it != rt_host_funcs_.end()) {
        rt_host_funcs_[kernel_handle] = it->second;
    }
}

int SandboxRuntime::dispatch_cudart_launch(const void* host_or_kernel_func,
                                           const LaunchDims& dims,
                                           void** args,
                                           void* stream,
                                           bool& out_handled) {
    out_handled = false;
    if (!is_enabled() || session_active_.load() == 0) return 0;
    if (session_circuit_broken_.load(std::memory_order_acquire) != 0) {
        out_handled = true;
        return 9; // Non-sticky rejection: session circuit breaker tripped on prior timeout/deadlock
    }

    const int mode_idx = (sace_enabled() ? 2 : 0) + (session_write_only_.load() ? 1 : 0);

    auto reject_untrusted = [&](uint32_t fault_bit, const std::string& detail = "") -> int {
        record_session_fault(fault_bit, 0, detail);
        out_handled = true;
        return 98; // cudaErrorInvalidDeviceFunction (non-sticky host rejection)
    };

    const int cur_dev = active_device();
    std::shared_ptr<const SortedRegionTable> sorted_regions;
    {
        std::lock_guard<std::mutex> lk(vmm_mu_);
        auto& arena = ensure_arena_unlocked(cur_dev);
        sorted_regions = arena.cached_sorted_regions_ptr();
    }

    uint64_t target_fn = 0;
    size_t orig_param_cnt = 0;
    KernelGuardCtx host_ctx{};
    std::vector<uint64_t> launch_param_ptrs;
    void** stats_fb_handle = nullptr;
    RewriteStats fb_mode_stats{};
    bool has_fb_stats = false;
    bool skip_ctx_io = false;

    {
        std::lock_guard<std::mutex> lk(reg_mu_);
        auto fit = rt_host_funcs_.find(host_or_kernel_func);
        if (fit == rt_host_funcs_.end()) return 0; // Built-in ATen/cuBLAS kernel -> run natively
        auto bit = rt_fatbins_.find(fit->second.fatbin_handle);
        if (bit == rt_fatbins_.end() || !bit->second) return reject_untrusted(KG_FAULT_UNMAPPED_PTR);

        auto& fb = *bit->second;
        if (fb.unrewritable) {
            return reject_untrusted(KG_FAULT_UNSAFE_PTX, fb.unrewritable_reason);
        }
        fb.last_use_tick = ++use_clock_;
        auto& art = fb.modes[mode_idx];

        if (art.mod_handle == 0) {
            RewriteConfig rcfg;
            rcfg.analysis.enable_sace = sace_enabled();
            rcfg.analysis.write_only_sfi = (session_write_only_.load() != 0);
            rcfg.abi_mode = CtxAbiMode::ExtraParam;
            rcfg.enable_dual_entry_dispatch = true;
            rcfg.allow_vprintf = allow_vprintf();
            auto rr = rewrite_ptx(fb.orig_ptx, rcfg);
            if (!rr.success) return reject_untrusted(KG_FAULT_UNSAFE_PTX, rr.error_msg);

            uint64_t hmod = 0;
            try {
                hmod = driver_->module_load_ptx_or_cubin(rr.rewritten_ptx.c_str(), rr.rewritten_ptx.size());
            } catch (...) {
                if (hmod != 0) driver_->module_unload(hmod);
                return reject_untrusted(KG_FAULT_UNMAPPED_PTR);
            }
            art.mod_handle = hmod;
            art.ctx_global_dptr = 0;
            art.stats = rr.stats;
            art.plans = std::move(rr.entry_plans);
            rewritten_modules_.fetch_add(1, std::memory_order_relaxed);
        }
        stats_fb_handle = fit->second.fatbin_handle;
        fb_mode_stats = art.stats;
        has_fb_stats = true;

        const auto pit = art.plans.find(fit->second.device_name);
        if (pit == art.plans.end()) return reject_untrusted(KG_FAULT_UNMAPPED_PTR);

        const RewrittenEntryPlan& plan = pit->second;
        orig_param_cnt = plan.orig_param_count();
        LaunchPolicy pol{session_cycle_budget_.load(), KG_DEFAULT_STRIDE_MASK};
        std::vector<uint64_t> decoded_bits = args ? plan.decode_cudart_args(args) : std::vector<uint64_t>{};
        launch_param_ptrs.assign(plan.params().size(), 0ULL);
        for (size_t i = 0; i < std::min(plan.params().size(), decoded_bits.size()); ++i) {
            if (plan.params()[i].is_pointer) launch_param_ptrs[i] = decoded_bits[i];
        }

        const LaunchRegionsView regions_view{
            (sorted_regions && !sorted_regions->table.empty()) ? sorted_regions->table.data() : nullptr,
            sorted_regions ? sorted_regions->table.size() : 0u,
            sorted_regions ? sorted_regions->ref_base : 0ULL,
            sorted_regions ? sorted_regions->ref_end : 0ULL,
        };
        const LaunchRequest req{
            decoded_bits.empty() ? nullptr : decoded_bits.data(),
            decoded_bits.size(),
            dims,
            pol,
            /*skip_ctx_if_unused=*/true,
        };
        const FastLaunchDecision decision = plan.prepare_launch_fast(regions_view, req, host_ctx);

        try {
            if (decision.tier == DispatchTier::Watchdog) {
                if (fit->second.cached_wd_fn[mode_idx] == 0) {
                    fit->second.cached_wd_fn[mode_idx] =
                        driver_->module_get_function(art.mod_handle, plan.watchdog_entry_name());
                }
                target_fn = fit->second.cached_wd_fn[mode_idx];
            } else if (decision.tier == DispatchTier::Checked) {
                if (fit->second.cached_checked_fn[mode_idx] == 0) {
                    fit->second.cached_checked_fn[mode_idx] =
                        driver_->module_get_function(art.mod_handle, plan.checked_entry_name());
                }
                target_fn = fit->second.cached_checked_fn[mode_idx];
            } else {
                if (fit->second.cached_fast_fn[mode_idx] == 0) {
                    fit->second.cached_fast_fn[mode_idx] =
                        driver_->module_get_function(art.mod_handle, plan.entry_name());
                }
                target_fn = fit->second.cached_fast_fn[mode_idx];
            }
        } catch (...) {
            return reject_untrusted(KG_FAULT_UNMAPPED_PTR);
        }
        record_dispatch_tier(decision.tier, !decision.preconditions_satisfied);
        skip_ctx_io = !decision.needs_ctx_upload ||
                      (!plan.fast_entry_uses_ctx() && decision.preconditions_satisfied &&
                       decision.tier == DispatchTier::Fast);
    }

    if (has_fb_stats && stats_fb_handle != nullptr) {
        std::lock_guard<std::mutex> lk(sess_mu_);
        if (sess_cuda_stats_counted_fbs_.insert(stats_fb_handle).second) {
            sess_cuda_stats_.num_entries += fb_mode_stats.num_entries;
            sess_cuda_stats_.total_global_mem_ops += fb_mode_stats.total_global_mem_ops;
            sess_cuda_stats_.total_shared_mem_ops += fb_mode_stats.total_shared_mem_ops;
            sess_cuda_stats_.total_local_mem_ops += fb_mode_stats.total_local_mem_ops;
            sess_cuda_stats_.eliminated_static_affine += fb_mode_stats.eliminated_static_affine;
            sess_cuda_stats_.eliminated_static_shared += fb_mode_stats.eliminated_static_shared;
            sess_cuda_stats_.eliminated_static_local += fb_mode_stats.eliminated_static_local;
            sess_cuda_stats_.eliminated_coalesced += fb_mode_stats.eliminated_coalesced;
            sess_cuda_stats_.dynamic_fast_checks += fb_mode_stats.dynamic_fast_checks;
            sess_cuda_stats_.dynamic_scan_checks += fb_mode_stats.dynamic_scan_checks;
            sess_cuda_stats_.entry_preconditions += fb_mode_stats.entry_preconditions;
            sess_cuda_stats_.total_barriers += fb_mode_stats.total_barriers;
            sess_cuda_stats_.uniform_barriers_kept += fb_mode_stats.uniform_barriers_kept;
            sess_cuda_stats_.soft_barriers_rewritten += fb_mode_stats.soft_barriers_rewritten;
            sess_cuda_stats_.instrumented_loop_backedges += fb_mode_stats.instrumented_loop_backedges;
        }
    }

    // Reject invalid CTA/Grid launch dimensions on host before cuLaunchKernel
    const uint64_t total_block_threads =
        static_cast<uint64_t>(dims.block_x) * static_cast<uint64_t>(dims.block_y) * static_cast<uint64_t>(dims.block_z);
    if (dims.grid_x == 0 || dims.grid_y == 0 || dims.grid_z == 0 ||
        total_block_threads == 0 || total_block_threads > 1024ULL ||
        dims.block_x > 1024u || dims.block_y > 1024u || dims.block_z > 64u) {
        std::lock_guard<std::mutex> lk(sess_mu_);
        sess_fault_bitmap_ |= KG_FAULT_DEVICE_ASSERT;
        sess_fault_count_ += 1;
        out_handled = true;
        return 9; // cudaErrorInvalidConfiguration (non-sticky)
    }

    const bool is_capturing = driver_->is_stream_capturing(stream);
    const uint64_t cap_id = is_capturing ? driver_->stream_capture_id(stream) : 0ULL;
    uint64_t dctx = 0;
    if (!skip_ctx_io) {
        {
            std::lock_guard<std::mutex> lk(vmm_mu_);
            if (!is_capturing) session_active_streams_.insert(stream);
            auto& arena = ensure_arena_unlocked(cur_dev);
            dctx = arena.acquire_device_ctx_slot(stream);
            arena.upload_ctx(dctx, host_ctx, stream);
        }
        if (is_capturing && cap_id != 0 && dctx != 0) {
            graph_tracker_->record_stream_capture_dctx(cap_id, cur_dev, dctx, launch_param_ptrs);
        }
    } else if (!is_capturing) {
        std::lock_guard<std::mutex> lk(vmm_mu_);
        session_active_streams_.insert(stream);
        auto it = arenas_by_dev_.find(cur_dev);
        if (it != arenas_by_dev_.end() && it->second) {
            it->second->unmap_drained_ro_rw_aliases();
        }
    }

    std::vector<void*> patched_args(orig_param_cnt + 1, nullptr);
    if (args != nullptr) {
        for (size_t i = 0; i < orig_param_cnt; ++i) {
            patched_args[i] = args[i];
        }
    }
    uint64_t dctx_arg = dctx;
    patched_args[orig_param_cnt] = &dctx_arg;

    const bool do_time = (kernel_timing_enabled_.load() != 0) && !is_capturing;
    uint64_t ev0 = 0, ev1 = 0;
    if (do_time) {
        ev0 = driver_->event_create();
        ev1 = driver_->event_create();
        driver_->event_record(ev0, stream);
    }
    int lrc = driver_->launch_kernel(target_fn, dims, stream, patched_args.data(), nullptr);
    if (do_time) {
        driver_->event_record(ev1, stream);
        record_timed_event_pair(ev0, ev1);
    }
    intercepted_launches_.fetch_add(1, std::memory_order_relaxed);
    out_handled = true;

    if (lrc == 0) {
        if (skip_ctx_io || is_capturing) {
            return 0;
        }
        uint64_t done_ev = acquire_audit_event();
        if (done_ev != 0) {
            try { driver_->event_record(done_ev, stream); } catch (...) { release_audit_event(done_ev); done_ev = 0; }
        }
        size_t pending_sz = 0;
        size_t win = 4;
        {
            std::lock_guard<std::mutex> lk(sess_mu_);
            sess_pending_audits_.push_back(
                PendingLaunchAudit{cur_dev, dctx, done_ev, monotonic_now_ns(), std::move(launch_param_ptrs)});
            pending_sz = sess_pending_audits_.size();
            win = sess_audit_window_;
        }
        if (pending_sz >= 480) {
            driver_->synchronize_context();
            drain_pending_audits_synced();
        } else if (pending_sz >= win) {
            probe_pending_audits(true);
        }
        return 0;
    }
    {
        std::lock_guard<std::mutex> lk(sess_mu_);
        sess_fault_bitmap_ |= KG_FAULT_DEVICE_ASSERT;
        sess_fault_count_ += 1;
    }
    return 9; // cudaErrorInvalidConfiguration (non-sticky)
}

void SandboxRuntime::record_driver_rewritten_module(uint64_t mod_handle,
                                                    const RewriteResult& rr,
                                                    bool write_only) {
    std::unordered_map<std::string, DriverFuncMeta> metas;
    for (const auto& kv : rr.entry_plans) {
        DriverFuncMeta m;
        m.orig_param_count = kv.second.orig_param_count();
        m.entry_static_smem_bytes = kv.second.entry_static_smem_bytes();
        m.write_only = write_only;
        m.params = kv.second.params();
        metas[kv.first] = std::move(m);
    }
    std::lock_guard<std::mutex> lk(reg_mu_);
    driver_mod_meta_[mod_handle] = std::move(metas);
    trusted_driver_modules_[mod_handle] = write_only ? kDriverTrustWriteOnly : kDriverTrustFull;
    rewritten_modules_.fetch_add(1, std::memory_order_relaxed);
}

void SandboxRuntime::record_trusted_driver_module(uint64_t mod_handle, uint8_t verified_mode) {
    if (mod_handle == 0) return;
    std::lock_guard<std::mutex> lk(reg_mu_);
    if (verified_mode == kDriverTrustUntrusted) {
        trusted_driver_modules_.erase(mod_handle);
        return;
    }
    trusted_driver_modules_[mod_handle] = verified_mode;
}

uint8_t SandboxRuntime::driver_module_trust_mode(uint64_t mod_handle) const {
    if (mod_handle == 0) return kDriverTrustUntrusted;
    std::lock_guard<std::mutex> lk(reg_mu_);
    auto it = trusted_driver_modules_.find(mod_handle);
    return it == trusted_driver_modules_.end() ? kDriverTrustUntrusted : it->second;
}

void SandboxRuntime::unregister_driver_module(uint64_t mod_handle) {
    if (mod_handle == 0) return;
    std::lock_guard<std::mutex> lk(reg_mu_);
    driver_mod_meta_.erase(mod_handle);
    trusted_driver_modules_.erase(mod_handle);
    auto fit = driver_mod_to_funcs_.find(mod_handle);
    if (fit != driver_mod_to_funcs_.end()) {
        for (uint64_t fh : fit->second) {
            driver_fn_meta_.erase(fh);
            trusted_driver_funcs_.erase(fh);
        }
        driver_mod_to_funcs_.erase(fit);
    }
}

void SandboxRuntime::alias_driver_module(uint64_t dst_mod_handle, uint64_t src_mod_handle) {
    if (dst_mod_handle == 0 || src_mod_handle == 0) return;
    std::lock_guard<std::mutex> lk(reg_mu_);
    auto it = driver_mod_meta_.find(src_mod_handle);
    if (it != driver_mod_meta_.end()) {
        driver_mod_meta_[dst_mod_handle] = it->second;
    }
    auto tit = trusted_driver_modules_.find(src_mod_handle);
    if (tit != trusted_driver_modules_.end() && tit->second != kDriverTrustUntrusted) {
        trusted_driver_modules_[dst_mod_handle] = tit->second;
    }
}

void SandboxRuntime::record_driver_function(uint64_t fn_handle, uint64_t mod_handle, const char* name) {
    if (!name || fn_handle == 0) return;
    std::lock_guard<std::mutex> lk(reg_mu_);
    driver_mod_to_funcs_[mod_handle].push_back(fn_handle);
    auto mit = driver_mod_meta_.find(mod_handle);
    if (mit != driver_mod_meta_.end()) {
        auto pit = mit->second.find(name);
        if (pit != mit->second.end()) {
            driver_fn_meta_[fn_handle] = pit->second;
        }
    }
    auto tit = trusted_driver_modules_.find(mod_handle);
    if (tit != trusted_driver_modules_.end() && tit->second != kDriverTrustUntrusted) {
        trusted_driver_funcs_[fn_handle] = tit->second;
    }
}

void SandboxRuntime::alias_driver_function(uint64_t dst_fn_handle, uint64_t src_fn_handle) {
    if (dst_fn_handle == 0 || src_fn_handle == 0) return;
    std::lock_guard<std::mutex> lk(reg_mu_);
    auto it = driver_fn_meta_.find(src_fn_handle);
    if (it != driver_fn_meta_.end()) {
        driver_fn_meta_[dst_fn_handle] = it->second;
    }
    auto tit = trusted_driver_funcs_.find(src_fn_handle);
    if (tit != trusted_driver_funcs_.end() && tit->second != kDriverTrustUntrusted) {
        trusted_driver_funcs_[dst_fn_handle] = tit->second;
    }
}

bool SandboxRuntime::lookup_driver_function_param_count(uint64_t fn_handle, size_t& out_orig_params) const {
    std::lock_guard<std::mutex> lk(reg_mu_);
    auto it = driver_fn_meta_.find(fn_handle);
    if (it == driver_fn_meta_.end()) return false;
    out_orig_params = it->second.orig_param_count;
    return true;
}

bool SandboxRuntime::lookup_driver_function_meta(uint64_t fn_handle, DriverFuncMeta& out_meta) const {
    std::lock_guard<std::mutex> lk(reg_mu_);
    auto it = driver_fn_meta_.find(fn_handle);
    if (it == driver_fn_meta_.end()) return false;
    out_meta = it->second;
    return true;
}

bool SandboxRuntime::is_trusted_driver_function(uint64_t fn_handle) const {
    if (fn_handle == 0) return false;
    std::lock_guard<std::mutex> lk(reg_mu_);
    auto it = trusted_driver_funcs_.find(fn_handle);
    if (it == trusted_driver_funcs_.end() || it->second == kDriverTrustUntrusted) {
        return false;
    }
    if (session_active_.load(std::memory_order_acquire) != 0 &&
        session_write_only_.load(std::memory_order_acquire) == 0 &&
        it->second < kDriverTrustFull) {
        return false;
    }
    return true;
}

bool SandboxRuntime::is_tracked_cudart_func(const void* host_or_kernel_func) const {
    if (!host_or_kernel_func) return false;
    std::lock_guard<std::mutex> lk(reg_mu_);
    return rt_host_funcs_.find(host_or_kernel_func) != rt_host_funcs_.end();
}

bool SandboxRuntime::is_hw_locked_ref_ptr(uint64_t ptr) const {
    if (ptr == 0) return false;
    std::lock_guard<std::mutex> lk(vmm_mu_);
    for (const auto& kv : arenas_by_dev_) {
        if (kv.second && kv.second->is_dedicated_hw_locked_ref(ptr)) {
            return true;
        }
    }
    return false;
}

bool SandboxRuntime::is_dedicated_vmm_ptr(uint64_t ptr) const {
    if (ptr == 0) return false;
    std::lock_guard<std::mutex> lk(vmm_mu_);
    for (const auto& kv : arenas_by_dev_) {
        if (kv.second && kv.second->is_dedicated_vmm_ptr(ptr)) {
            return true;
        }
    }
    return false;
}

uint64_t SandboxRuntime::prepare_driver_launch_ctx(uint32_t smem_bytes,
                                                   const std::vector<uint64_t>& param_ptrs,
                                                   void* stream,
                                                   uint32_t entry_static_smem_bytes,
                                                   bool force_graph_pin) {
    const bool is_cap = (!force_graph_pin && stream != nullptr && driver_->is_stream_capturing(stream));
    const uint64_t cap_id = is_cap ? driver_->stream_capture_id(stream) : 0ULL;
    const uint64_t cur_budget = session_cycle_budget_.load();
    int dev = 0;
    uint64_t dctx = 0;
    uint64_t cur_epoch = 0;
    {
        std::lock_guard<std::mutex> lk(vmm_mu_);
        if (!is_cap && !force_graph_pin) session_active_streams_.insert(stream);
        dev = active_device();
        auto& arena = ensure_arena_unlocked(dev);
        cur_epoch = arena.regions_epoch();
        auto cs = arena.cached_sorted_regions_ptr();
        KernelGuardCtx hctx{};
        assemble_guard_ctx_from_sorted(
            hctx,
            cs->table,
            cs->ref_base,
            cs->ref_end,
            LaunchPolicy{cur_budget, KG_DEFAULT_STRIDE_MASK},
            smem_bytes,
            param_ptrs.empty() ? nullptr : param_ptrs.data(),
            param_ptrs.size());
        hctx.entry_static_smem_bytes = entry_static_smem_bytes;
        dctx = arena.acquire_device_ctx_slot(stream, force_graph_pin);
        arena.upload_ctx(dctx, hctx, stream, force_graph_pin);
    }
    if (is_cap && cap_id != 0 && dctx != 0) {
        graph_tracker_->record_stream_capture_dctx(cap_id, dev, dctx, param_ptrs, smem_bytes,
                                                   entry_static_smem_bytes, cur_epoch, cur_budget);
    }
    return dctx;
}

void SandboxRuntime::refresh_active_ctx_launch_fields(uint64_t active_ctx,
                                                      uint32_t smem_bytes,
                                                      const std::vector<uint64_t>& param_ptrs,
                                                      bool refresh_param_map,
                                                      void* stream,
                                                      uint32_t entry_static_smem_bytes) {
    if (active_ctx == 0) return;
    const bool is_capturing = (stream != nullptr && driver_->is_stream_capturing(stream));
    {
        std::lock_guard<std::mutex> lk(vmm_mu_);
        for (auto& kv : arenas_by_dev_) {
            if (kv.second) {
                kv.second->invalidate_ctx_slot_cache(active_ctx);
                if (!is_capturing) {
                    kv.second->unmap_drained_ro_rw_aliases();
                }
            }
        }
    }

    static constexpr size_t STAGE_N = 1024;
    static uint32_t s_smem_stage[STAGE_N][2];
    static uint32_t s_pmap_stage[STAGE_N][KG_MAX_PARAMS];
    static KGParamBound s_pbounds_stage[STAGE_N][KG_MAX_PARAMS];
    static std::atomic<uint32_t> s_stage_cur{0};

    constexpr size_t kCapPmapOff = 32;
    constexpr size_t kCapPboundsOff = kCapPmapOff + sizeof(uint32_t) * KG_MAX_PARAMS;
    constexpr size_t kCapTotalBytes = kCapPboundsOff + sizeof(KGParamBound) * KG_MAX_PARAMS;

    const uint32_t slot = s_stage_cur.fetch_add(1, std::memory_order_relaxed) % STAGE_N;
    uint8_t* cap_raw = nullptr;
    const void* smem_limit_src = nullptr;
    const void* static_smem_src = nullptr;
    if (is_capturing) {
        const size_t alloc_bytes = refresh_param_map ? kCapTotalBytes : (2u * sizeof(uint32_t));
        auto buf = std::make_unique<uint8_t[]>(alloc_bytes);
        cap_raw = buf.get();
        std::memcpy(cap_raw, &smem_bytes, sizeof(uint32_t));
        std::memcpy(cap_raw + sizeof(uint32_t), &entry_static_smem_bytes, sizeof(uint32_t));
        smem_limit_src = cap_raw;
        static_smem_src = cap_raw + sizeof(uint32_t);
        std::lock_guard<std::mutex> lk(vmm_mu_);
        capture_refresh_staging_.push_back(std::move(buf));
    } else {
        s_smem_stage[slot][0] = smem_bytes;
        s_smem_stage[slot][1] = entry_static_smem_bytes;
        smem_limit_src = &s_smem_stage[slot][0];
        static_smem_src = &s_smem_stage[slot][1];
    }

    static_assert(ctx_off::SMEM_LIMIT == 68 && ctx_off::ENTRY_STATIC_SMEM_BYTES == 100,
                  "KernelGuardCtx layout changed; verify separate 4B HtoD refreshes");
    driver_->memcpy_htod(active_ctx + ctx_off::SMEM_LIMIT, smem_limit_src, sizeof(uint32_t), stream);
    driver_->memcpy_htod(active_ctx + ctx_off::ENTRY_STATIC_SMEM_BYTES, static_smem_src, sizeof(uint32_t), stream);

    if (refresh_param_map) {
        std::shared_ptr<const SortedRegionTable> cs;
        {
            std::lock_guard<std::mutex> lk(vmm_mu_);
            int dev = active_device();
            auto it = arenas_by_dev_.find(dev);
            if (it != arenas_by_dev_.end() && it->second) {
                cs = it->second->cached_sorted_regions_ptr();
            }
        }
        KernelGuardCtx tmp{};
        if (cs) {
            assemble_guard_ctx_from_sorted(
                tmp, cs->table, cs->ref_base, cs->ref_end, LaunchPolicy{}, smem_bytes,
                param_ptrs.empty() ? nullptr : param_ptrs.data(), param_ptrs.size());
        } else {
            assemble_guard_ctx_from_sorted(
                tmp, {}, 0, 0, LaunchPolicy{}, smem_bytes,
                param_ptrs.empty() ? nullptr : param_ptrs.data(), param_ptrs.size());
        }
        const void* pmap_src = nullptr;
        const void* pb_src = nullptr;
        if (is_capturing) {
            std::memcpy(cap_raw + kCapPmapOff, tmp.param_region_map, sizeof(uint32_t) * KG_MAX_PARAMS);
            std::memcpy(cap_raw + kCapPboundsOff, tmp.param_bounds, sizeof(KGParamBound) * KG_MAX_PARAMS);
            pmap_src = cap_raw + kCapPmapOff;
            pb_src = cap_raw + kCapPboundsOff;
        } else {
            for (size_t i = 0; i < KG_MAX_PARAMS; ++i) {
                s_pmap_stage[slot][i] = tmp.param_region_map[i];
                s_pbounds_stage[slot][i] = tmp.param_bounds[i];
            }
            pmap_src = s_pmap_stage[slot];
            pb_src = s_pbounds_stage[slot];
        }
        driver_->memcpy_htod(
            active_ctx + ctx_off::PARAM_REGION_MAP,
            pmap_src,
            sizeof(uint32_t) * KG_MAX_PARAMS,
            stream);
        driver_->memcpy_htod(
            active_ctx + ctx_off::PARAM_BOUNDS,
            pb_src,
            sizeof(KGParamBound) * KG_MAX_PARAMS,
            stream);
    }
}

// ============================================================================
// CUDA Graph Delegates -> GraphTracker
// ============================================================================
void SandboxRuntime::record_graph_node_owner(uint64_t graph_handle, uint64_t node_handle) {
    graph_tracker_->record_graph_node_owner(graph_handle, node_handle);
}

void SandboxRuntime::record_graph_clone_node_mapping(uint64_t cloned_graph_handle,
                                                     uint64_t orig_node_handle,
                                                     uint64_t cloned_node_handle) {
    graph_tracker_->record_graph_clone_node_mapping(cloned_graph_handle, orig_node_handle, cloned_node_handle);
}

void SandboxRuntime::record_embedded_child_graph(uint64_t child_node_handle, uint64_t embedded_graph_handle) {
    graph_tracker_->record_embedded_child_graph(child_node_handle, embedded_graph_handle);
}

void SandboxRuntime::destroy_graph_node(uint64_t node_handle) {
    graph_tracker_->destroy_graph_node(node_handle);
}

bool SandboxRuntime::has_orphan_graph_node_mutations() const {
    return graph_tracker_->has_orphan_graph_node_mutations();
}

void SandboxRuntime::sync_graph_node_owners(uint64_t graph_handle, const std::vector<uint64_t>& node_handles) {
    graph_tracker_->sync_graph_node_owners(graph_handle, node_handles);
}

std::vector<uint64_t> SandboxRuntime::get_embedded_child_graphs(uint64_t graph_handle) const {
    return graph_tracker_->get_embedded_child_graphs(graph_handle);
}

void SandboxRuntime::record_graph_kernel_node(uint64_t graph_handle,
                                              uint64_t node_handle,
                                              uint64_t dctx,
                                              const std::vector<uint64_t>& param_ptrs,
                                              bool owned_by_graph,
                                              uint32_t smem_bytes,
                                              uint32_t entry_static_smem_bytes) {
    graph_tracker_->record_graph_kernel_node(
        graph_handle, node_handle, dctx, param_ptrs, owned_by_graph, smem_bytes, entry_static_smem_bytes);
}

void SandboxRuntime::update_graph_kernel_node(uint64_t node_handle,
                                              uint64_t new_dctx,
                                              const std::vector<uint64_t>& param_ptrs,
                                              bool owned_by_graph,
                                              uint32_t smem_bytes,
                                              uint32_t entry_static_smem_bytes) {
    graph_tracker_->update_graph_kernel_node(
        node_handle, new_dctx, param_ptrs, owned_by_graph, smem_bytes, entry_static_smem_bytes);
}

void SandboxRuntime::record_graph_mem_node(uint64_t graph_handle,
                                           uint64_t node_handle,
                                           const std::vector<TrackedGraphMemSpan>& spans) {
    graph_tracker_->record_graph_mem_node(graph_handle, node_handle, spans);
}

void SandboxRuntime::update_graph_mem_node(uint64_t node_handle,
                                           const std::vector<TrackedGraphMemSpan>& spans) {
    graph_tracker_->update_graph_mem_node(node_handle, spans);
}

void SandboxRuntime::update_graph_exec_mem_node(uint64_t exec_handle,
                                                uint64_t node_handle,
                                                const std::vector<TrackedGraphMemSpan>& spans) {
    graph_tracker_->update_graph_exec_mem_node(exec_handle, node_handle, spans);
}

void SandboxRuntime::record_stream_capture_mem_ops(uint64_t capture_id,
                                                   const std::vector<TrackedGraphMemSpan>& spans) {
    graph_tracker_->record_stream_capture_mem_ops(capture_id, spans);
}

void SandboxRuntime::mark_graph_has_untrusted_node(uint64_t graph_handle) {
    graph_tracker_->mark_graph_has_untrusted_node(graph_handle);
}

void SandboxRuntime::mark_graph_node_untrusted(uint64_t node_handle) {
    graph_tracker_->mark_graph_node_untrusted(node_handle);
}

void SandboxRuntime::mark_graph_exec_has_untrusted_node(uint64_t exec_handle) {
    graph_tracker_->mark_graph_exec_has_untrusted_node(exec_handle);
}

void SandboxRuntime::mark_stream_capture_untrusted(uint64_t capture_id) {
    graph_tracker_->mark_stream_capture_untrusted(capture_id);
}

bool SandboxRuntime::graph_exec_has_untrusted_node(uint64_t exec_handle) const {
    return graph_tracker_->graph_exec_has_untrusted_node(exec_handle);
}

bool SandboxRuntime::validate_graph_exec_mem_ops(uint64_t exec_handle) {
    return graph_tracker_->validate_graph_exec_mem_ops(exec_handle);
}

void SandboxRuntime::record_graph_clone(uint64_t cloned_graph_handle, uint64_t src_graph_handle) {
    graph_tracker_->record_graph_clone(cloned_graph_handle, src_graph_handle);
}

void SandboxRuntime::record_graph_child(uint64_t parent_graph_handle,
                                        uint64_t child_graph_handle,
                                        uint64_t child_node_handle) {
    graph_tracker_->record_graph_child(parent_graph_handle, child_graph_handle, child_node_handle);
}

void SandboxRuntime::record_graph_node_child(uint64_t node_handle, uint64_t child_graph_handle) {
    graph_tracker_->record_graph_node_child(node_handle, child_graph_handle);
}

void SandboxRuntime::record_graph_exec_child(uint64_t exec_handle,
                                             uint64_t child_graph_handle,
                                             uint64_t child_node_handle) {
    graph_tracker_->record_graph_exec_child(exec_handle, child_graph_handle, child_node_handle);
}

void SandboxRuntime::record_stream_capture_begin(uint64_t capture_id) {
    graph_tracker_->record_stream_capture_begin(capture_id);
}

void SandboxRuntime::bind_stream_capture_to_graph(uint64_t capture_id, uint64_t graph_handle) {
    graph_tracker_->bind_stream_capture_to_graph(capture_id, graph_handle);
}

void SandboxRuntime::record_graph_instantiate(uint64_t exec_handle, uint64_t graph_handle) {
    graph_tracker_->record_graph_instantiate(exec_handle, graph_handle);
}

void SandboxRuntime::update_graph_exec_kernel_node(uint64_t exec_handle,
                                                   uint64_t node_handle,
                                                   uint64_t new_dctx,
                                                   const std::vector<uint64_t>& param_ptrs,
                                                   bool owned_by_graph,
                                                   uint32_t smem_bytes,
                                                   uint32_t entry_static_smem_bytes) {
    graph_tracker_->update_graph_exec_kernel_node(
        exec_handle, node_handle, new_dctx, param_ptrs, owned_by_graph, smem_bytes, entry_static_smem_bytes);
}

void SandboxRuntime::prepare_graph_exec_launch(uint64_t exec_handle, void* stream) {
    graph_tracker_->prepare_graph_exec_launch(exec_handle, stream);
}

void SandboxRuntime::audit_graph_exec_launch(uint64_t exec_handle, void* stream) {
    graph_tracker_->audit_graph_exec_launch(exec_handle, stream);
}

void SandboxRuntime::destroy_graph(uint64_t graph_handle) {
    graph_tracker_->destroy_graph(graph_handle);
    if (!has_live_graphs()) {
        std::lock_guard<std::mutex> lk(vmm_mu_);
        capture_refresh_staging_.clear();
    }
}

void SandboxRuntime::destroy_graph_exec(uint64_t exec_handle) {
    graph_tracker_->destroy_graph_exec(exec_handle);
    if (!has_live_graphs()) {
        std::lock_guard<std::mutex> lk(vmm_mu_);
        capture_refresh_staging_.clear();
    }
}

void SandboxRuntime::release_orphan_graph_dctx(uint64_t dctx) {
    graph_tracker_->release_orphan_graph_dctx(dctx);
}

void SandboxRuntime::pinned_graph_slot_counts(size_t& out_ctx_slots, size_t& out_region_slots) {
    out_ctx_slots = 0;
    out_region_slots = 0;
    std::lock_guard<std::mutex> lk(vmm_mu_);
    for (const auto& kv : arenas_by_dev_) {
        if (kv.second) {
            out_ctx_slots += kv.second->pinned_graph_ctx_slot_count();
            out_region_slots += kv.second->pinned_graph_region_slot_count();
        }
    }
}

size_t SandboxRuntime::current_audit_window() const {
    std::lock_guard<std::mutex> lk(sess_mu_);
    return sess_audit_window_;
}

} // namespace kernelguard
