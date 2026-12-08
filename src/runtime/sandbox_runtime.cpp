#include "kernelguard/sandbox_runtime.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdlib>
#include <stdexcept>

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
    // W1.6: tightly cap adaptive audit window (default 8, configurable in [1, 32] via KG_MAX_AUDIT_WINDOW)
    const char* env = std::getenv("KG_MAX_AUDIT_WINDOW");
    if (!env || !*env) return 8;
    char* endp = nullptr;
    unsigned long val = std::strtoul(env, &endp, 10);
    if (endp == env || val == 0) return 8;
    return std::clamp<size_t>(static_cast<size_t>(val), 1, 32);
}
} // namespace

SandboxRuntime::SandboxRuntime(std::shared_ptr<CudaDriverPort> driver, size_t max_cached_fatbins)
    : driver_(driver ? std::move(driver) : create_default_cuda_driver_port(true)),
      max_cached_fatbins_(max_cached_fatbins > 0 ? max_cached_fatbins : 64),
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
        }
        {
            std::lock_guard<std::mutex> lk(reg_mu_);
            for (auto& kv : rt_fatbins_) {
                if (kv.second) unload_fatbin_modules_unlocked(kv.first, *kv.second);
            }
            rt_fatbins_.clear();
            rt_host_funcs_.clear();
        }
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
    if (eff_bm & (KG_FAULT_TIMEOUT | KG_FAULT_BARRIER_DIVERGENT)) {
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
    if (fault_bit & (KG_FAULT_TIMEOUT | KG_FAULT_BARRIER_DIVERGENT)) {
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
                // W1.6: bounded adaptive window (default cap 8, never 32 unless explicitly configured)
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
    std::lock_guard<std::mutex> lk(graph_mu_);
    return !tracked_graphs_.empty() || !tracked_graph_execs_.empty() || !active_captures_.empty();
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
        // Soundness (H4): While ANY CUDA Graph or CUgraphExec is live (or capture active),
        // defer ALL pending VMM frees — including pre-allocated buffers freed post-capture —
        // so graph replays can never UAF unmapped pages!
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
            // Soundness (H4): Never attach a default-stream event to a graph-captured or
            // multi-stream free, because CU_STREAM_NON_BLOCKING streams do not synchronize
            // with stream 0. Require an explicit context sync (`force_sync_all`)!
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

    // Phase 2 (force_sync_all): synchronize OUTSIDE vmm_mu_ to prevent holding mutex across
    // blocking GPU waits, and ALWAYS synchronize the context if any item lacked a CUevent
    // (`done_ev == 0`) or requires full multi-stream sync so physical VMM pages are NEVER
    // unmapped while GPU work is in flight on any stream!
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
        // Non-blocking CUevent-tracked reclamation: safely recycles retired slabs & granules both
        // outside and inside active sessions without stalling the stream!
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
        constexpr size_t PAD_BYTES = 1024;
        constexpr uint32_t MAGIC = 0x5A5A5A5Au;
        size_t size_up4 = (size + 3ULL) & ~3ULL;
        uint64_t raw = driver_->mem_alloc(PAD_BYTES + size_up4 + PAD_BYTES);
        driver_->memset_d32(raw, MAGIC, PAD_BYTES / 4, stream);
        driver_->memset_d32(raw + PAD_BYTES + size_up4, MAGIC, PAD_BYTES / 4, stream);
        uint64_t uptr = raw + PAD_BYTES;
        {
            std::lock_guard<std::mutex> lk(vmm_mu_);
            canary_blocks_[uptr] = CanaryBlockInfo{raw, size_up4};
        }
        return reinterpret_cast<void*>(uptr);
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
                // Freed during CUDA Graph capture: pin until captured graph is destroyed.
                need_ctx_sync = false;
            } else if (multi_stream_active) {
                // Peer non-blocking CUDA streams may still reference this buffer: require context sync!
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
        auto cit = canary_blocks_.find(addr);
        if (cit != canary_blocks_.end()) {
            freed_canary_blocks_.push_back(cit->second);
            canary_blocks_.erase(cit);
            return;
        }
    }
    try { driver_->synchronize_stream(stream); } catch (...) {}
    try { driver_->mem_free(addr); } catch (...) {}
}

uint32_t SandboxRuntime::check_canaries(uint32_t* out_checked_blocks) {
    constexpr size_t PAD_WORDS = 256;
    constexpr uint32_t MAGIC = 0x5A5A5A5Au;
    driver_->synchronize_context();
    std::vector<CanaryBlockInfo> snap;
    {
        std::lock_guard<std::mutex> lk(vmm_mu_);
        snap.reserve(canary_blocks_.size() + freed_canary_blocks_.size());
        for (const auto& kv : canary_blocks_) snap.push_back(kv.second);
        for (const auto& b : freed_canary_blocks_) snap.push_back(b);
    }
    uint32_t corrupted = 0;
    uint32_t head[PAD_WORDS];
    uint32_t tail[PAD_WORDS];
    for (const auto& b : snap) {
        try {
            driver_->memcpy_dtoh(head, b.raw_base, sizeof(head), nullptr);
            driver_->memcpy_dtoh(tail, b.raw_base + 1024ULL + b.size_up4, sizeof(tail), nullptr);
        } catch (...) {
            ++corrupted;
            continue;
        }
        bool ok = true;
        for (size_t i = 0; i < PAD_WORDS; ++i) {
            if (head[i] != MAGIC || tail[i] != MAGIC) {
                ok = false;
                break;
            }
        }
        if (!ok) ++corrupted;
    }
    if (out_checked_blocks) *out_checked_blocks = static_cast<uint32_t>(snap.size());
    return corrupted;
}

void SandboxRuntime::clear_canaries() {
    std::vector<CanaryBlockInfo> to_free;
    {
        std::lock_guard<std::mutex> lk(vmm_mu_);
        to_free.swap(freed_canary_blocks_);
    }
    for (const auto& b : to_free) {
        driver_->mem_free(b.raw_base);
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
    session_total_launches_.store(0, std::memory_order_relaxed);
    session_circuit_broken_.store(0, std::memory_order_release);
    session_start_ns_.store(monotonic_now_ns(), std::memory_order_relaxed);
    // Conservative host launch-storm wall-time cap (only active when watchdog is enabled AND >= 2048 launches fired):
    // catches Python/ATen scalar indexing loops (e.g., 50k tiny ops taking >100s) without ever hurting normal models.
    session_wall_limit_ns_.store(cycle_budget == 0 ? 0ULL : 8000000000ULL, std::memory_order_relaxed);
    hook_enabled_.store(1); // Self-heal hook enabled state at session start!
    session_active_.store(1);
}

bool SandboxRuntime::check_session_launch_budget(uint64_t max_launches) {
    if (!is_enabled() || session_active_.load(std::memory_order_relaxed) == 0) return true;
    // Fast-path circuit breaker: immediately stop ALL subsequent launches once first
    // INFINITE_LOOP_TIMEOUT or BARRIER_DIVERGENT_DEADLOCK has fired in this session!
    if (session_circuit_broken_.load(std::memory_order_acquire) != 0) {
        return false;
    }
    uint64_t cur = session_total_launches_.fetch_add(1, std::memory_order_relaxed) + 1;
    // Periodic wall-time launch-storm check (every 128 launches once >= 2048 launches fired)
    if (cur >= 2048 && (cur & 127ULL) == 0) {
        uint64_t wlim = session_wall_limit_ns_.load(std::memory_order_relaxed);
        if (wlim > 0) {
            uint64_t elapsed = monotonic_now_ns() - session_start_ns_.load(std::memory_order_relaxed);
            if (elapsed > wlim) {
                record_session_fault(
                    KG_FAULT_TIMEOUT, 0,
                    "Session Launch-Storm Circuit Breaker: exceeded 8s wall-time budget across " +
                        std::to_string(cur) + " repeated kernel launches");
                return false;
            }
        }
    }
    if (cur <= max_launches) return true;
    record_session_fault(
        KG_FAULT_TIMEOUT, 0,
        "Host Launch Flood Gate: exceeded " + std::to_string(max_launches) +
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
    // Hardware MMU lock: if this ref tensor already lives on a dedicated Tier-2 VMM granule,
    // immediately revoke hardware page table access via cuMemSetAccess(PROT_NONE)!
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
    // Dedicated Tier-2 2 MiB VMM page (bypasses slab) + copy data + hardware PROT_NONE lock!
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
    RegionSnapshot snap;
    {
        std::lock_guard<std::mutex> lk(vmm_mu_);
        int dev = active_device();
        auto it = arenas_by_dev_.find(dev);
        if (it == arenas_by_dev_.end() || !it->second) {
            record_session_fault(fbit, global_addr, "Fail-Closed: TMA CUtensorMap with no registered sandbox regions");
            return false;
        }
        snap = it->second->snapshot_regions();
    }
    if (snap.regions.empty()) {
        record_session_fault(fbit, global_addr, "Fail-Closed: TMA CUtensorMap with empty sandbox region table");
        return false;
    }

    const uint64_t end_addr = global_addr + span_bytes;
    uint64_t rbase = 0, rend = 0;
    auto sorted = build_sorted_region_table(snap, &rbase, &rend);
    bool hit_ref = (rbase != 0 && global_addr < rend && end_addr > rbase);
    if (!hit_ref) {
        const KGRegionDesc* reg = find_region_sorted(sorted, global_addr, nullptr);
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
        KernelGuardCtx hctx = assemble_guard_ctx(
            arena.cached_snapshot_regions(),
            LaunchPolicy{session_cycle_budget_.load(), KG_DEFAULT_STRIDE_MASK},
            smem_bytes,
            {});
        dctx = arena.acquire_device_ctx_slot(stream_ptr);
        arena.upload_ctx(dctx, hctx, stream_ptr);
    }
    if (is_cap && cap_id != 0 && dctx != 0) {
        record_stream_capture_dctx(cap_id, dev, dctx, {});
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
        record_stream_capture_dctx(cap_id, dev, dctx, {});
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
    int sync_rc = driver_->synchronize_context();
    drain_pending_audits_synced();

    // Compute semantic fault diagnosis BEFORE unmapping deferred session allocations!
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

    // Unlock hardware ref pages, release session ref copies, unregister ext regions, reclaim async VMM frees
    const bool live_graphs = has_live_graphs();
    std::vector<std::pair<int, uint64_t>> ext_to_clear;
    std::vector<std::pair<int, uint64_t>> refs_to_free;
    std::vector<std::pair<int, uint64_t>> hw_to_unlock;
    {
        std::unique_lock<std::mutex> lk(vmm_mu_);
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
        // Context was already synchronized above -> force-reclaim all non-graph-pinned deferred frees!
        reclaim_ready_vmm_frees(lk, /*force_sync_all=*/true, /*allow_in_session_reclaim=*/true, live_graphs);
        // Hardware-lock idle cached Tier-2 VA blocks to PROT_NONE once at session teardown!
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
        // Fail-Closed: track CUBIN-only or unextractable untrusted fatbins so dispatch_cudart_launch
        // rejects them with KG_FAULT_UNSAFE_PTX instead of silently executing native CUBIN!
        auto info = std::make_shared<RuntimeFatbinEntry>();
        info->unrewritable = true;
        info->unrewritable_reason = "Fail-Closed: untrusted fatbin contains no extractable PTX (CUBIN-only or unsupported compression)";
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
        return 9; // Non-sticky rejection: session circuit breaker tripped on prior timeout/deadlock!
    }

    const int mode_idx = (sace_enabled() ? 2 : 0) + (session_write_only_.load() ? 1 : 0);

    auto reject_untrusted = [&](uint32_t fault_bit, const std::string& detail = "") -> int {
        record_session_fault(fault_bit, 0, detail);
        out_handled = true;
        return 98; // cudaErrorInvalidDeviceFunction (non-sticky host rejection)
    };

    const int cur_dev = active_device();
    RegionSnapshot snap;
    {
        std::lock_guard<std::mutex> lk(vmm_mu_);
        auto& arena = ensure_arena_unlocked(cur_dev);
        snap = arena.cached_snapshot_regions();
    }

    uint64_t target_fn = 0;
    size_t orig_param_cnt = 0;
    PreparedLaunch prep;
    std::vector<uint64_t> launch_param_ptrs;
    void** stats_fb_handle = nullptr;
    RewriteStats fb_mode_stats{};
    bool has_fb_stats = false;
    bool skip_ctx_io = false;

    {
        std::lock_guard<std::mutex> lk(reg_mu_);
        auto fit = rt_host_funcs_.find(host_or_kernel_func);
        if (fit == rt_host_funcs_.end()) return 0; // Built-in ATen/cuBLAS kernel -> run natively!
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
            rcfg.abi_mode = CtxAbiMode::ExtraParam; // Multi-stream & CUDA-Graph race-free ABI!
            rcfg.enable_dual_entry_dispatch = true; // Host-verified Dual-Entry SACE dispatch!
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

        orig_param_cnt = pit->second.orig_param_count();
        LaunchPolicy pol{session_cycle_budget_.load(), KG_DEFAULT_STRIDE_MASK};
        std::vector<uint64_t> decoded_bits = args ? pit->second.decode_cudart_args(args) : std::vector<uint64_t>{};
        launch_param_ptrs.assign(pit->second.params().size(), 0ULL);
        for (size_t i = 0; i < std::min(pit->second.params().size(), decoded_bits.size()); ++i) {
            if (pit->second.params()[i].is_pointer) launch_param_ptrs[i] = decoded_bits[i];
        }
        prep = pit->second.prepare_launch(snap, decoded_bits, dims, pol);
        const bool fast_uses_ctx = pit->second.fast_entry_uses_ctx();

        try {
            if (prep.used_watchdog_clone) {
                if (fit->second.cached_wd_fn[mode_idx] == 0) {
                    fit->second.cached_wd_fn[mode_idx] =
                        driver_->module_get_function(art.mod_handle, prep.target_entry);
                }
                target_fn = fit->second.cached_wd_fn[mode_idx];
            } else if (prep.used_checked_clone) {
                if (fit->second.cached_checked_fn[mode_idx] == 0) {
                    fit->second.cached_checked_fn[mode_idx] =
                        driver_->module_get_function(art.mod_handle, prep.target_entry);
                }
                target_fn = fit->second.cached_checked_fn[mode_idx];
            } else {
                if (fit->second.cached_fast_fn[mode_idx] == 0) {
                    fit->second.cached_fast_fn[mode_idx] =
                        driver_->module_get_function(art.mod_handle, prep.target_entry);
                }
                target_fn = fit->second.cached_fast_fn[mode_idx];
            }
        } catch (...) {
            return reject_untrusted(KG_FAULT_UNMAPPED_PTR);
        }
        if (!prep.preconditions_satisfied) {
            precondition_miss_count_.fetch_add(1, std::memory_order_relaxed);
        }
        if (prep.used_watchdog_clone) {
            dispatch_watchdog_count_.fetch_add(1, std::memory_order_relaxed);
        } else if (prep.used_checked_clone) {
            dispatch_checked_count_.fetch_add(1, std::memory_order_relaxed);
        } else {
            dispatch_fast_count_.fetch_add(1, std::memory_order_relaxed);
        }
        skip_ctx_io = (!fast_uses_ctx && prep.preconditions_satisfied &&
                       !prep.used_checked_clone && !prep.used_watchdog_clone);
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
            arena.upload_ctx(dctx, prep.host_ctx, stream);
        }
        if (is_capturing && cap_id != 0 && dctx != 0) {
            record_stream_capture_dctx(cap_id, cur_dev, dctx, launch_param_ptrs);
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
        uint64_t done_ev = 0;
        if (!is_capturing) {
            done_ev = acquire_audit_event();
            if (done_ev != 0) {
                try { driver_->event_record(done_ev, stream); } catch (...) { release_audit_event(done_ev); done_ev = 0; }
            }
        }
        size_t pending_sz = 0;
        size_t win = 4;
        {
            std::lock_guard<std::mutex> lk(sess_mu_);
            sess_pending_audits_.push_back(PendingLaunchAudit{cur_dev, dctx, done_ev, monotonic_now_ns(), std::move(launch_param_ptrs)});
            pending_sz = sess_pending_audits_.size();
            win = sess_audit_window_;
        }
        if (!is_capturing) {
            if (pending_sz >= 480) {
                driver_->synchronize_context();
                drain_pending_audits_synced();
            } else if (pending_sz >= win) {
                // Bounded in-flight audit window: trip session_circuit_broken_ immediately
                // after the FIRST INFINITE_LOOP_TIMEOUT instead of letting 480+ hanging launches pile up!
                probe_pending_audits(true);
            }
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
    // R1 P1-3 defense-in-depth: reject write_only-only driver modules/functions during a KG-Full session!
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
        record_stream_capture_dctx(cap_id, dev, dctx, param_ptrs, smem_bytes,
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
    // Direct partial device writes invalidate VmmArena's staged host copy for `active_ctx`
    // so subsequent upload_ctx calls never take SkipAll against stale smem_limit/param_bounds.
    // R1 P1-1: Also lazily unmap any drained RO slab RW aliases before untrusted launch (guarded against capture).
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
    static std::mutex s_pinned_refresh_mu;
    static std::vector<std::unique_ptr<std::array<uint32_t, 2>>> s_pinned_smem;
    static std::vector<std::unique_ptr<std::array<uint32_t, KG_MAX_PARAMS>>> s_pinned_pmap;
    static std::vector<std::unique_ptr<std::array<KGParamBound, KG_MAX_PARAMS>>> s_pinned_pbounds;

    static constexpr size_t STAGE_N = 1024;
    static uint32_t s_smem_stage[STAGE_N][2];
    static uint32_t s_pmap_stage[STAGE_N][KG_MAX_PARAMS];
    static KGParamBound s_pbounds_stage[STAGE_N][KG_MAX_PARAMS];
    static std::atomic<uint32_t> s_stage_cur{0};

    const uint32_t slot = s_stage_cur.fetch_add(1, std::memory_order_relaxed) % STAGE_N;
    const uint32_t* smem_src = nullptr;
    if (is_capturing) {
        auto p = std::make_unique<std::array<uint32_t, 2>>(std::array<uint32_t, 2>{smem_bytes, entry_static_smem_bytes});
        smem_src = p->data();
        std::lock_guard<std::mutex> lk(s_pinned_refresh_mu);
        s_pinned_smem.push_back(std::move(p));
    } else {
        s_smem_stage[slot][0] = smem_bytes;
        s_smem_stage[slot][1] = entry_static_smem_bytes;
        smem_src = s_smem_stage[slot];
    }
    // C3 fix: smem_limit (offset 68) and entry_static_smem_bytes (offset 100) are NOT contiguous
    // (cycle_budget occupies offsets 72..79!). Update each 4-byte field individually so cycle_budget
    // is never clobbered.
    static_assert(ctx_off::SMEM_LIMIT == 68 && ctx_off::ENTRY_STATIC_SMEM_BYTES == 100,
                  "KernelGuardCtx layout changed; verify separate 4B HtoD refreshes");
    driver_->memcpy_htod(active_ctx + ctx_off::SMEM_LIMIT, &smem_src[0], sizeof(uint32_t), stream);
    driver_->memcpy_htod(active_ctx + ctx_off::ENTRY_STATIC_SMEM_BYTES, &smem_src[1], sizeof(uint32_t), stream);

    if (refresh_param_map) {
        std::shared_ptr<const VmmArena::CachedSortedRegions> cs;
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
        const uint32_t* pmap_src = nullptr;
        const KGParamBound* pb_src = nullptr;
        if (is_capturing) {
            auto p = std::make_unique<std::array<uint32_t, KG_MAX_PARAMS>>();
            auto pb = std::make_unique<std::array<KGParamBound, KG_MAX_PARAMS>>();
            for (size_t i = 0; i < KG_MAX_PARAMS; ++i) {
                (*p)[i] = tmp.param_region_map[i];
                (*pb)[i] = tmp.param_bounds[i];
            }
            pmap_src = p->data();
            pb_src = pb->data();
            std::lock_guard<std::mutex> lk(s_pinned_refresh_mu);
            s_pinned_pmap.push_back(std::move(p));
            s_pinned_pbounds.push_back(std::move(pb));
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

void SandboxRuntime::retain_graph_dctx_unlocked(int dev, uint64_t dctx) {
    if (dctx == 0) return;
    auto it = graph_dctx_refs_.find(dctx);
    if (it == graph_dctx_refs_.end()) {
        graph_dctx_refs_[dctx] = {dev, 1};
    } else {
        it->second.second++;
    }
}

void SandboxRuntime::release_graph_dctx_unlocked(uint64_t dctx,
                                                 std::vector<std::pair<int, uint64_t>>& to_free_out) {
    if (dctx == 0) return;
    auto it = graph_dctx_refs_.find(dctx);
    if (it == graph_dctx_refs_.end()) return;
    if (it->second.second > 1) {
        it->second.second--;
    } else {
        to_free_out.emplace_back(it->second.first, dctx);
        graph_dctx_refs_.erase(it);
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

void SandboxRuntime::record_stream_capture_dctx(uint64_t cap_id,
                                                int dev,
                                                uint64_t dctx,
                                                const std::vector<uint64_t>& param_ptrs,
                                                uint32_t smem_bytes,
                                                uint32_t entry_static_smem_bytes,
                                                uint64_t regions_epoch,
                                                uint64_t cycle_budget) {
    if (cap_id == 0 || dctx == 0) return;
    std::lock_guard<std::mutex> lk(graph_mu_);
    retain_graph_dctx_unlocked(dev, dctx);
    active_captures_[cap_id].push_back(TrackedGraphNode{
        dev, dctx, param_ptrs, true, smem_bytes, entry_static_smem_bytes, regions_epoch, cycle_budget});
}

static void append_unique_mem_spans(std::vector<SandboxRuntime::TrackedGraphMemSpan>& dst,
                                    const std::vector<SandboxRuntime::TrackedGraphMemSpan>& src) {
    for (const auto& s : src) {
        if (s.bytes == 0) continue;
        bool exists = false;
        for (const auto& d : dst) {
            if (d.addr == s.addr && d.bytes == s.bytes && d.is_write == s.is_write) {
                exists = true;
                break;
            }
        }
        if (!exists) dst.push_back(s);
    }
}

void SandboxRuntime::update_orphan_mutation_count_unlocked() {
    const size_t cnt = orphan_node_mem_spans_.size() + orphan_node_kernels_.size() +
                       orphan_untrusted_nodes_.size() + orphan_node_children_.size() +
                       orphan_embedded_child_graphs_.size();
    orphan_node_mutation_count_.store(static_cast<uint32_t>(cnt), std::memory_order_release);
}

void SandboxRuntime::collect_graph_subtree_unlocked(uint64_t graph_handle,
                                                    std::vector<TrackedGraphNode>& out_nodes,
                                                    std::vector<TrackedGraphMemSpan>& out_mem_spans,
                                                    bool& out_untrusted,
                                                    std::unordered_set<uint64_t>& visited) const {
    if (graph_handle == 0 || !visited.insert(graph_handle).second) return;
    auto it = tracked_graphs_.find(graph_handle);
    if (it == tracked_graphs_.end()) return;
    const auto& st = it->second;
    if (st.has_untrusted_node) out_untrusted = true;
    for (const auto& kv : st.nodes) out_nodes.push_back(kv.second);
    for (const auto& n : st.capture_nodes) out_nodes.push_back(n);
    for (const auto& kv : st.mem_nodes) append_unique_mem_spans(out_mem_spans, kv.second);
    for (const auto& kv : st.cloned_orig_mem_nodes) append_unique_mem_spans(out_mem_spans, kv.second);
    append_unique_mem_spans(out_mem_spans, st.capture_mem_ops);
    for (const auto& kv : st.embedded_child_graphs) {
        collect_graph_subtree_unlocked(kv.second, out_nodes, out_mem_spans, out_untrusted, visited);
    }
}

void SandboxRuntime::destroy_graph_recursive_unlocked(uint64_t graph_handle,
                                                      std::vector<std::pair<int, uint64_t>>& to_free_out,
                                                      std::unordered_set<uint64_t>& visited) {
    if (graph_handle == 0 || !visited.insert(graph_handle).second) return;
    auto it = tracked_graphs_.find(graph_handle);
    if (it == tracked_graphs_.end()) return;
    TrackedGraphState doomed = std::move(it->second);
    tracked_graphs_.erase(it);

    for (const auto& kv : doomed.nodes) {
        if (kv.second.owned_by_graph) release_graph_dctx_unlocked(kv.second.dctx, to_free_out);
    }
    for (const auto& n : doomed.capture_nodes) {
        if (n.owned_by_graph) release_graph_dctx_unlocked(n.dctx, to_free_out);
    }
    for (uint64_t nh : doomed.owned_nodes) {
        auto nit = node_to_graph_.find(nh);
        if (nit != node_to_graph_.end() && nit->second == graph_handle) {
            node_to_graph_.erase(nit);
        }
    }
    for (const auto& kv : doomed.embedded_child_graphs) {
        destroy_graph_recursive_unlocked(kv.second, to_free_out, visited);
    }
}

void SandboxRuntime::drain_orphan_node_unlocked(uint64_t graph_handle,
                                                uint64_t node_handle,
                                                std::vector<std::pair<int, uint64_t>>& to_free_out) {
    if (graph_handle == 0 || node_handle == 0) return;
    bool changed = false;
    auto& st = tracked_graphs_[graph_handle];

    auto mit = orphan_node_mem_spans_.find(node_handle);
    if (mit != orphan_node_mem_spans_.end()) {
        st.mem_nodes[node_handle] = std::move(mit->second);
        orphan_node_mem_spans_.erase(mit);
        changed = true;
    }
    auto kit = orphan_node_kernels_.find(node_handle);
    if (kit != orphan_node_kernels_.end()) {
        auto prev = st.nodes.find(node_handle);
        if (prev != st.nodes.end() && prev->second.owned_by_graph) {
            release_graph_dctx_unlocked(prev->second.dctx, to_free_out);
        }
        st.nodes[node_handle] = std::move(kit->second);
        orphan_node_kernels_.erase(kit);
        changed = true;
    }
    if (orphan_untrusted_nodes_.erase(node_handle) > 0) {
        st.has_untrusted_node = true;
        changed = true;
    }
    auto eit = orphan_embedded_child_graphs_.find(node_handle);
    if (eit != orphan_embedded_child_graphs_.end()) {
        st.embedded_child_graphs[node_handle] = eit->second;
        orphan_embedded_child_graphs_.erase(eit);
        changed = true;
    }
    auto cit = orphan_node_children_.find(node_handle);
    if (cit != orphan_node_children_.end()) {
        const uint64_t child_gh = cit->second;
        orphan_node_children_.erase(cit);
        changed = true;
        std::vector<TrackedGraphNode> sub_nodes;
        std::vector<TrackedGraphMemSpan> sub_spans;
        bool sub_untrusted = false;
        std::unordered_set<uint64_t> visited;
        collect_graph_subtree_unlocked(child_gh, sub_nodes, sub_spans, sub_untrusted, visited);
        auto& parent = tracked_graphs_[graph_handle];
        if (sub_untrusted) parent.has_untrusted_node = true;
        parent.mem_nodes[node_handle] = std::move(sub_spans);
        for (const auto& n : sub_nodes) {
            if (n.owned_by_graph) retain_graph_dctx_unlocked(n.device, n.dctx);
            parent.capture_nodes.push_back(n);
        }
    }
    if (changed) update_orphan_mutation_count_unlocked();
}

void SandboxRuntime::register_node_owner_unlocked(uint64_t graph_handle,
                                                  uint64_t node_handle,
                                                  std::vector<std::pair<int, uint64_t>>& to_free_out) {
    if (graph_handle == 0 || node_handle == 0) return;
    auto old_it = node_to_graph_.find(node_handle);
    if (old_it != node_to_graph_.end() && old_it->second != graph_handle) {
        // Node handle was reused by CUDA across graphs after destruction: purge stale owner entry!
        auto ogit = tracked_graphs_.find(old_it->second);
        if (ogit != tracked_graphs_.end()) {
            ogit->second.owned_nodes.erase(node_handle);
            ogit->second.mem_nodes.erase(node_handle);
            ogit->second.recorded_child_nodes.erase(node_handle);
            auto onit = ogit->second.nodes.find(node_handle);
            if (onit != ogit->second.nodes.end()) {
                if (onit->second.owned_by_graph) release_graph_dctx_unlocked(onit->second.dctx, to_free_out);
                ogit->second.nodes.erase(onit);
            }
            auto oeit = ogit->second.embedded_child_graphs.find(node_handle);
            if (oeit != ogit->second.embedded_child_graphs.end()) {
                uint64_t stale_emb = oeit->second;
                ogit->second.embedded_child_graphs.erase(oeit);
                std::unordered_set<uint64_t> visited;
                destroy_graph_recursive_unlocked(stale_emb, to_free_out, visited);
            }
        }
    }
    node_to_graph_[node_handle] = graph_handle;
    tracked_graphs_[graph_handle].owned_nodes.insert(node_handle);
    drain_orphan_node_unlocked(graph_handle, node_handle, to_free_out);
}

void SandboxRuntime::record_graph_node_owner(uint64_t graph_handle, uint64_t node_handle) {
    if (graph_handle == 0 || node_handle == 0) return;
    std::vector<std::pair<int, uint64_t>> to_free;
    {
        std::lock_guard<std::mutex> lk(graph_mu_);
        register_node_owner_unlocked(graph_handle, node_handle, to_free);
    }
    release_freed_graph_dctxs(to_free);
}

void SandboxRuntime::record_graph_clone_node_mapping(uint64_t cloned_graph_handle,
                                                     uint64_t orig_node_handle,
                                                     uint64_t cloned_node_handle) {
    if (cloned_graph_handle == 0 || cloned_node_handle == 0) return;
    std::vector<std::pair<int, uint64_t>> to_free;
    {
        std::lock_guard<std::mutex> lk(graph_mu_);
        register_node_owner_unlocked(cloned_graph_handle, cloned_node_handle, to_free);
        if (orig_node_handle != 0) {
            auto& st = tracked_graphs_[cloned_graph_handle];
            auto oit = st.cloned_orig_mem_nodes.find(orig_node_handle);
            if (oit != st.cloned_orig_mem_nodes.end()) {
                if (st.mem_nodes.find(cloned_node_handle) == st.mem_nodes.end()) {
                    st.mem_nodes[cloned_node_handle] = std::move(oit->second);
                }
                st.cloned_orig_mem_nodes.erase(oit);
            }
        }
    }
    release_freed_graph_dctxs(to_free);
}

void SandboxRuntime::record_embedded_child_graph(uint64_t child_node_handle, uint64_t embedded_graph_handle) {
    if (child_node_handle == 0 || embedded_graph_handle == 0) return;
    std::lock_guard<std::mutex> lk(graph_mu_);
    auto it = node_to_graph_.find(child_node_handle);
    if (it != node_to_graph_.end()) {
        tracked_graphs_[it->second].embedded_child_graphs[child_node_handle] = embedded_graph_handle;
    } else {
        orphan_embedded_child_graphs_[child_node_handle] = embedded_graph_handle;
        update_orphan_mutation_count_unlocked();
    }
}

void SandboxRuntime::destroy_graph_node(uint64_t node_handle) {
    if (node_handle == 0) return;
    std::vector<std::pair<int, uint64_t>> to_free;
    {
        std::lock_guard<std::mutex> lk(graph_mu_);
        bool orphan_changed = false;
        if (orphan_node_mem_spans_.erase(node_handle) > 0) orphan_changed = true;
        auto okit = orphan_node_kernels_.find(node_handle);
        if (okit != orphan_node_kernels_.end()) {
            if (okit->second.owned_by_graph) release_graph_dctx_unlocked(okit->second.dctx, to_free);
            orphan_node_kernels_.erase(okit);
            orphan_changed = true;
        }
        if (orphan_untrusted_nodes_.erase(node_handle) > 0) orphan_changed = true;
        if (orphan_node_children_.erase(node_handle) > 0) orphan_changed = true;
        auto oeit = orphan_embedded_child_graphs_.find(node_handle);
        if (oeit != orphan_embedded_child_graphs_.end()) {
            uint64_t emb_gh = oeit->second;
            orphan_embedded_child_graphs_.erase(oeit);
            orphan_changed = true;
            std::unordered_set<uint64_t> visited;
            destroy_graph_recursive_unlocked(emb_gh, to_free, visited);
        }
        if (orphan_changed) update_orphan_mutation_count_unlocked();

        auto nit = node_to_graph_.find(node_handle);
        if (nit != node_to_graph_.end()) {
            uint64_t gh = nit->second;
            node_to_graph_.erase(nit);
            auto git = tracked_graphs_.find(gh);
            if (git != tracked_graphs_.end()) {
                auto& st = git->second;
                st.owned_nodes.erase(node_handle);
                st.recorded_child_nodes.erase(node_handle);
                st.mem_nodes.erase(node_handle);
                auto kit = st.nodes.find(node_handle);
                if (kit != st.nodes.end()) {
                    if (kit->second.owned_by_graph) release_graph_dctx_unlocked(kit->second.dctx, to_free);
                    st.nodes.erase(kit);
                }
                auto eit = st.embedded_child_graphs.find(node_handle);
                if (eit != st.embedded_child_graphs.end()) {
                    uint64_t emb_gh = eit->second;
                    st.embedded_child_graphs.erase(eit);
                    std::unordered_set<uint64_t> visited;
                    destroy_graph_recursive_unlocked(emb_gh, to_free, visited);
                }
            }
        }
    }
    release_freed_graph_dctxs(to_free);
}

void SandboxRuntime::sync_graph_node_owners(uint64_t graph_handle, const std::vector<uint64_t>& node_handles) {
    if (graph_handle == 0 || node_handles.empty()) return;
    std::vector<std::pair<int, uint64_t>> to_free;
    {
        std::lock_guard<std::mutex> lk(graph_mu_);
        for (uint64_t nh : node_handles) {
            if (nh != 0) register_node_owner_unlocked(graph_handle, nh, to_free);
        }
    }
    release_freed_graph_dctxs(to_free);
}

std::vector<uint64_t> SandboxRuntime::get_embedded_child_graphs(uint64_t graph_handle) const {
    std::vector<uint64_t> out;
    if (graph_handle == 0) return out;
    std::lock_guard<std::mutex> lk(graph_mu_);
    auto it = tracked_graphs_.find(graph_handle);
    if (it == tracked_graphs_.end()) return out;
    out.reserve(it->second.embedded_child_graphs.size());
    for (const auto& kv : it->second.embedded_child_graphs) {
        if (kv.second != 0) out.push_back(kv.second);
    }
    return out;
}

void SandboxRuntime::record_graph_kernel_node(uint64_t graph_handle,
                                              uint64_t node_handle,
                                              uint64_t dctx,
                                              const std::vector<uint64_t>& param_ptrs,
                                              bool owned_by_graph,
                                              uint32_t smem_bytes,
                                              uint32_t entry_static_smem_bytes) {
    if (graph_handle == 0 || dctx == 0) return;
    int dev = active_device();
    uint64_t cur_epoch = 0;
    {
        std::lock_guard<std::mutex> lk(vmm_mu_);
        auto it = arenas_by_dev_.find(dev);
        if (it != arenas_by_dev_.end() && it->second) cur_epoch = it->second->regions_epoch();
    }
    const uint64_t cur_budget = session_cycle_budget_.load();
    std::vector<std::pair<int, uint64_t>> to_free;
    {
        std::lock_guard<std::mutex> lk(graph_mu_);
        if (node_handle != 0) {
            register_node_owner_unlocked(graph_handle, node_handle, to_free);
        }
        auto& st = tracked_graphs_[graph_handle];
        if (owned_by_graph) retain_graph_dctx_unlocked(dev, dctx);
        TrackedGraphNode tn{dev, dctx, param_ptrs, owned_by_graph, smem_bytes, entry_static_smem_bytes,
                            cur_epoch, cur_budget};
        if (node_handle != 0) {
            auto prev = st.nodes.find(node_handle);
            if (prev != st.nodes.end() && prev->second.owned_by_graph) {
                release_graph_dctx_unlocked(prev->second.dctx, to_free);
            }
            st.nodes[node_handle] = std::move(tn);
        } else {
            st.capture_nodes.push_back(std::move(tn));
        }
    }
    release_freed_graph_dctxs(to_free);
}

void SandboxRuntime::update_graph_kernel_node(uint64_t node_handle,
                                              uint64_t new_dctx,
                                              const std::vector<uint64_t>& param_ptrs,
                                              bool owned_by_graph,
                                              uint32_t smem_bytes,
                                              uint32_t entry_static_smem_bytes) {
    if (node_handle == 0 || new_dctx == 0) return;
    int dev = active_device();
    uint64_t cur_epoch = 0;
    {
        std::lock_guard<std::mutex> lk(vmm_mu_);
        auto it = arenas_by_dev_.find(dev);
        if (it != arenas_by_dev_.end() && it->second) cur_epoch = it->second->regions_epoch();
    }
    const uint64_t cur_budget = session_cycle_budget_.load();
    std::vector<std::pair<int, uint64_t>> to_free;
    {
        std::lock_guard<std::mutex> lk(graph_mu_);
        if (owned_by_graph) retain_graph_dctx_unlocked(dev, new_dctx);
        TrackedGraphNode tn{dev, new_dctx, param_ptrs, owned_by_graph,
                            smem_bytes, entry_static_smem_bytes, cur_epoch, cur_budget};
        auto git_map = node_to_graph_.find(node_handle);
        if (git_map != node_to_graph_.end()) {
            auto& st = tracked_graphs_[git_map->second];
            auto nit = st.nodes.find(node_handle);
            if (nit != st.nodes.end() && nit->second.owned_by_graph) {
                release_graph_dctx_unlocked(nit->second.dctx, to_free);
            }
            st.nodes[node_handle] = std::move(tn);
        } else {
            // Node owner not yet observed (e.g. retrieved via GetEdges/GetDependencies) -> store orphan mutation!
            auto oit = orphan_node_kernels_.find(node_handle);
            if (oit != orphan_node_kernels_.end() && oit->second.owned_by_graph) {
                release_graph_dctx_unlocked(oit->second.dctx, to_free);
            }
            orphan_node_kernels_[node_handle] = std::move(tn);
            update_orphan_mutation_count_unlocked();
        }
    }
    release_freed_graph_dctxs(to_free);
}

void SandboxRuntime::record_graph_mem_node(uint64_t graph_handle,
                                           uint64_t node_handle,
                                           const std::vector<TrackedGraphMemSpan>& spans) {
    if (graph_handle == 0) return;
    std::vector<std::pair<int, uint64_t>> to_free;
    {
        std::lock_guard<std::mutex> lk(graph_mu_);
        if (node_handle != 0) {
            register_node_owner_unlocked(graph_handle, node_handle, to_free);
            std::vector<TrackedGraphMemSpan> dedup;
            append_unique_mem_spans(dedup, spans);
            tracked_graphs_[graph_handle].mem_nodes[node_handle] = std::move(dedup);
        } else {
            append_unique_mem_spans(tracked_graphs_[graph_handle].capture_mem_ops, spans);
        }
    }
    release_freed_graph_dctxs(to_free);
}

void SandboxRuntime::update_graph_mem_node(uint64_t node_handle,
                                           const std::vector<TrackedGraphMemSpan>& spans) {
    if (node_handle == 0) return;
    std::lock_guard<std::mutex> lk(graph_mu_);
    std::vector<TrackedGraphMemSpan> dedup;
    append_unique_mem_spans(dedup, spans);
    auto git_map = node_to_graph_.find(node_handle);
    if (git_map != node_to_graph_.end()) {
        tracked_graphs_[git_map->second].mem_nodes[node_handle] = std::move(dedup);
    } else {
        orphan_node_mem_spans_[node_handle] = std::move(dedup);
        update_orphan_mutation_count_unlocked();
    }
}

void SandboxRuntime::update_graph_exec_mem_node(uint64_t exec_handle,
                                                uint64_t node_handle,
                                                const std::vector<TrackedGraphMemSpan>& spans) {
    if (exec_handle == 0) return;
    std::lock_guard<std::mutex> lk(graph_mu_);
    auto& st = tracked_graph_execs_[exec_handle];
    if (node_handle != 0) {
        std::vector<TrackedGraphMemSpan> dedup;
        append_unique_mem_spans(dedup, spans);
        st.mem_nodes[node_handle] = std::move(dedup);
    } else {
        append_unique_mem_spans(st.capture_mem_ops, spans);
    }
}

void SandboxRuntime::record_stream_capture_mem_ops(uint64_t capture_id,
                                                   const std::vector<TrackedGraphMemSpan>& spans) {
    if (capture_id == 0 || spans.empty()) return;
    std::lock_guard<std::mutex> lk(graph_mu_);
    append_unique_mem_spans(active_capture_mem_ops_[capture_id], spans);
}

void SandboxRuntime::mark_graph_has_untrusted_node(uint64_t graph_handle) {
    if (graph_handle == 0) return;
    std::lock_guard<std::mutex> lk(graph_mu_);
    tracked_graphs_[graph_handle].has_untrusted_node = true;
}

void SandboxRuntime::mark_graph_node_untrusted(uint64_t node_handle) {
    if (node_handle == 0) return;
    std::lock_guard<std::mutex> lk(graph_mu_);
    auto git_map = node_to_graph_.find(node_handle);
    if (git_map != node_to_graph_.end()) {
        tracked_graphs_[git_map->second].has_untrusted_node = true;
    } else {
        orphan_untrusted_nodes_.insert(node_handle);
        update_orphan_mutation_count_unlocked();
    }
}

void SandboxRuntime::mark_graph_exec_has_untrusted_node(uint64_t exec_handle) {
    if (exec_handle == 0) return;
    std::lock_guard<std::mutex> lk(graph_mu_);
    tracked_graph_execs_[exec_handle].has_untrusted_node = true;
}

void SandboxRuntime::mark_stream_capture_untrusted(uint64_t capture_id) {
    if (capture_id == 0) return;
    std::lock_guard<std::mutex> lk(graph_mu_);
    active_capture_untrusted_.insert(capture_id);
}

bool SandboxRuntime::graph_exec_has_untrusted_node(uint64_t exec_handle) const {
    if (exec_handle == 0) return false;
    std::lock_guard<std::mutex> lk(graph_mu_);
    auto it = tracked_graph_execs_.find(exec_handle);
    return (it != tracked_graph_execs_.end() && it->second.has_untrusted_node);
}

bool SandboxRuntime::validate_graph_exec_mem_ops(uint64_t exec_handle) {
    if (exec_handle == 0 || !is_enabled() || session_active_.load() == 0) return true;
    std::vector<TrackedGraphMemSpan> spans;
    {
        std::lock_guard<std::mutex> lk(graph_mu_);
        auto it = tracked_graph_execs_.find(exec_handle);
        if (it == tracked_graph_execs_.end()) return true;
        for (const auto& kv : it->second.mem_nodes) {
            append_unique_mem_spans(spans, kv.second);
        }
        for (const auto& kv : it->second.cloned_orig_mem_nodes) {
            append_unique_mem_spans(spans, kv.second);
        }
        append_unique_mem_spans(spans, it->second.capture_mem_ops);
    }
    for (const auto& s : spans) {
        if (s.bytes == 0) continue;
        if (s.is_write) {
            if (!validate_host_mem_write(s.addr, s.bytes)) return false;
        } else {
            if (!validate_host_mem_read(s.addr, s.bytes)) return false;
        }
    }
    return true;
}

void SandboxRuntime::record_graph_clone(uint64_t cloned_graph_handle, uint64_t src_graph_handle) {
    if (cloned_graph_handle == 0 || src_graph_handle == 0 || cloned_graph_handle == src_graph_handle) return;
    std::vector<std::pair<int, uint64_t>> to_free;
    {
        std::lock_guard<std::mutex> lk(graph_mu_);
        std::unordered_set<uint64_t> destroy_visited;
        destroy_graph_recursive_unlocked(cloned_graph_handle, to_free, destroy_visited);

        auto sit = tracked_graphs_.find(src_graph_handle);
        if (sit != tracked_graphs_.end()) {
            // Cloned graph gets new CUgraphNode handles; preserve per-orig-node mem spans in
            // cloned_orig_mem_nodes (so FindInClone + SetParams bad->clean clears old spans cleanly!)
            // and recursively fold any live embedded child graphs into capture_nodes / capture_mem_ops.
            TrackedGraphState cloned;
            cloned.has_untrusted_node = sit->second.has_untrusted_node;
            for (const auto& kv : sit->second.nodes) {
                if (kv.second.owned_by_graph) retain_graph_dctx_unlocked(kv.second.device, kv.second.dctx);
                cloned.capture_nodes.push_back(kv.second);
            }
            for (const auto& n : sit->second.capture_nodes) {
                if (n.owned_by_graph) retain_graph_dctx_unlocked(n.device, n.dctx);
                cloned.capture_nodes.push_back(n);
            }
            for (const auto& kv : sit->second.mem_nodes) {
                std::vector<TrackedGraphMemSpan> dedup;
                append_unique_mem_spans(dedup, kv.second);
                cloned.cloned_orig_mem_nodes[kv.first] = std::move(dedup);
            }
            for (const auto& kv : sit->second.cloned_orig_mem_nodes) {
                append_unique_mem_spans(cloned.capture_mem_ops, kv.second);
            }
            append_unique_mem_spans(cloned.capture_mem_ops, sit->second.capture_mem_ops);
            for (const auto& kv : sit->second.embedded_child_graphs) {
                std::vector<TrackedGraphNode> sub_nodes;
                std::vector<TrackedGraphMemSpan> sub_spans;
                bool sub_untrusted = false;
                std::unordered_set<uint64_t> visited;
                visited.insert(src_graph_handle);
                collect_graph_subtree_unlocked(kv.second, sub_nodes, sub_spans, sub_untrusted, visited);
                if (sub_untrusted) cloned.has_untrusted_node = true;
                append_unique_mem_spans(cloned.capture_mem_ops, sub_spans);
                for (const auto& n : sub_nodes) {
                    if (n.owned_by_graph) retain_graph_dctx_unlocked(n.device, n.dctx);
                    cloned.capture_nodes.push_back(n);
                }
            }
            tracked_graphs_[cloned_graph_handle] = std::move(cloned);
        }
    }
    release_freed_graph_dctxs(to_free);
}

void SandboxRuntime::record_graph_child(uint64_t parent_graph_handle,
                                        uint64_t child_graph_handle,
                                        uint64_t child_node_handle) {
    if (parent_graph_handle == 0 || child_graph_handle == 0) return;
    std::vector<std::pair<int, uint64_t>> to_free;
    {
        std::lock_guard<std::mutex> lk(graph_mu_);
        if (child_node_handle != 0) {
            register_node_owner_unlocked(parent_graph_handle, child_node_handle, to_free);
        }
        std::vector<TrackedGraphNode> sub_nodes;
        std::vector<TrackedGraphMemSpan> sub_spans;
        bool sub_untrusted = false;
        std::unordered_set<uint64_t> visited;
        collect_graph_subtree_unlocked(child_graph_handle, sub_nodes, sub_spans, sub_untrusted, visited);
        if (sub_nodes.empty() && sub_spans.empty() && !sub_untrusted) {
            // Still ensure parent entry exists (already created by register_node_owner_unlocked if node != 0)
        } else {
            auto& parent = tracked_graphs_[parent_graph_handle];
            if (sub_untrusted) parent.has_untrusted_node = true;
            if (child_node_handle != 0) {
                parent.mem_nodes[child_node_handle] = std::move(sub_spans);
            } else {
                append_unique_mem_spans(parent.capture_mem_ops, sub_spans);
            }
            if (child_node_handle == 0 || parent.recorded_child_nodes.insert(child_node_handle).second) {
                for (const auto& n : sub_nodes) {
                    if (n.owned_by_graph) retain_graph_dctx_unlocked(n.device, n.dctx);
                    parent.capture_nodes.push_back(n);
                }
            }
        }
    }
    release_freed_graph_dctxs(to_free);
}

void SandboxRuntime::record_graph_node_child(uint64_t node_handle, uint64_t child_graph_handle) {
    if (node_handle == 0 || child_graph_handle == 0) return;
    std::vector<std::pair<int, uint64_t>> to_free;
    {
        std::lock_guard<std::mutex> lk(graph_mu_);
        auto git_map = node_to_graph_.find(node_handle);
        if (git_map == node_to_graph_.end()) {
            orphan_node_children_[node_handle] = child_graph_handle;
            update_orphan_mutation_count_unlocked();
            return;
        }
        auto pit = tracked_graphs_.find(git_map->second);
        if (pit == tracked_graphs_.end()) return;
        std::vector<TrackedGraphNode> sub_nodes;
        std::vector<TrackedGraphMemSpan> sub_spans;
        bool sub_untrusted = false;
        std::unordered_set<uint64_t> visited;
        collect_graph_subtree_unlocked(child_graph_handle, sub_nodes, sub_spans, sub_untrusted, visited);
        auto& parent = pit->second;
        // If ChildGraphNodeGetGraph previously returned an embedded handle for this node, clear its
        // superseded spans/nodes before applying the replacement child graph's state.
        auto eit = parent.embedded_child_graphs.find(node_handle);
        if (eit != parent.embedded_child_graphs.end() && eit->second != child_graph_handle) {
            std::unordered_set<uint64_t> dvis;
            destroy_graph_recursive_unlocked(eit->second, to_free, dvis);
        }
        if (sub_untrusted) parent.has_untrusted_node = true;
        if (sub_spans.empty()) {
            parent.mem_nodes.erase(node_handle);
        } else {
            parent.mem_nodes[node_handle] = std::move(sub_spans);
        }
        for (const auto& n : sub_nodes) {
            if (n.owned_by_graph) retain_graph_dctx_unlocked(n.device, n.dctx);
            parent.capture_nodes.push_back(n);
        }
    }
    release_freed_graph_dctxs(to_free);
}

void SandboxRuntime::record_graph_exec_child(uint64_t exec_handle,
                                             uint64_t child_graph_handle,
                                             uint64_t child_node_handle) {
    if (exec_handle == 0 || child_graph_handle == 0) return;
    std::lock_guard<std::mutex> lk(graph_mu_);
    std::vector<TrackedGraphNode> sub_nodes;
    std::vector<TrackedGraphMemSpan> sub_spans;
    bool sub_untrusted = false;
    std::unordered_set<uint64_t> visited;
    collect_graph_subtree_unlocked(child_graph_handle, sub_nodes, sub_spans, sub_untrusted, visited);
    auto& parent = tracked_graph_execs_[exec_handle];
    if (sub_untrusted) parent.has_untrusted_node = true;
    if (child_node_handle != 0) {
        if (sub_spans.empty()) parent.mem_nodes.erase(child_node_handle);
        else parent.mem_nodes[child_node_handle] = std::move(sub_spans);
    } else {
        append_unique_mem_spans(parent.capture_mem_ops, sub_spans);
    }
    for (const auto& n : sub_nodes) {
        if (n.owned_by_graph) retain_graph_dctx_unlocked(n.device, n.dctx);
        parent.capture_nodes.push_back(n);
    }
}

void SandboxRuntime::record_stream_capture_begin(uint64_t capture_id) {
    if (capture_id == 0) return;
    std::lock_guard<std::mutex> lk(graph_mu_);
    // H4 fix: register active capture_id immediately at BeginCapture so has_live_graphs()
    // stays true throughout the entire BeginCapture -> EndCapture window, even before any
    // custom kernel node is captured (blocking concurrent peer-stream VMM reclamation).
    (void)active_captures_[capture_id];
}

void SandboxRuntime::bind_stream_capture_to_graph(uint64_t capture_id, uint64_t graph_handle) {
    if (capture_id == 0) return;
    std::vector<std::pair<int, uint64_t>> to_free;
    {
        std::lock_guard<std::mutex> lk(graph_mu_);
        // H4 fix: Always register EVERY captured graph_handle in tracked_graphs_ even when
        // no custom kernel nodes were captured (e.g. pure PyTorch/cuBLAS or skip_ctx_io), so
        // has_live_graphs() remains true across the EndCapture -> Instantiate window!
        if (graph_handle != 0) {
            (void)tracked_graphs_[graph_handle];
        }
        const bool had_untrusted = (active_capture_untrusted_.erase(capture_id) > 0);
        if (had_untrusted && graph_handle != 0) {
            tracked_graphs_[graph_handle].has_untrusted_node = true;
        }
        auto mit = active_capture_mem_ops_.find(capture_id);
        if (mit != active_capture_mem_ops_.end()) {
            if (graph_handle != 0) {
                append_unique_mem_spans(tracked_graphs_[graph_handle].capture_mem_ops, mit->second);
            }
            active_capture_mem_ops_.erase(mit);
        }
        auto it = active_captures_.find(capture_id);
        if (it != active_captures_.end()) {
            if (graph_handle == 0) {
                for (const auto& n : it->second) {
                    if (n.owned_by_graph) release_graph_dctx_unlocked(n.dctx, to_free);
                }
            } else {
                auto& st = tracked_graphs_[graph_handle];
                for (auto& n : it->second) {
                    st.capture_nodes.push_back(std::move(n));
                }
            }
            active_captures_.erase(it);
        }
    }
    release_freed_graph_dctxs(to_free);
}

void SandboxRuntime::record_graph_instantiate(uint64_t exec_handle, uint64_t graph_handle) {
    if (exec_handle == 0 || graph_handle == 0) return;
    // Drain pending audits for any prior exec_handle state (e.g. cuGraphExecUpdate) before releasing old slots!
    std::unordered_set<uint64_t> old_dctxs;
    {
        std::lock_guard<std::mutex> lk(graph_mu_);
        auto old_it = tracked_graph_execs_.find(exec_handle);
        if (old_it != tracked_graph_execs_.end()) {
            for (const auto& kv : old_it->second.nodes) {
                if (kv.second.dctx != 0) old_dctxs.insert(kv.second.dctx);
            }
            for (const auto& n : old_it->second.capture_nodes) {
                if (n.dctx != 0) old_dctxs.insert(n.dctx);
            }
        }
    }
    drain_pending_audits_for_dctxs(old_dctxs);

    std::vector<std::pair<int, uint64_t>> to_free;
    {
        std::lock_guard<std::mutex> lk(graph_mu_);
        auto old_it = tracked_graph_execs_.find(exec_handle);
        if (old_it != tracked_graph_execs_.end()) {
            for (const auto& kv : old_it->second.nodes) {
                if (kv.second.owned_by_graph) release_graph_dctx_unlocked(kv.second.dctx, to_free);
            }
            for (const auto& n : old_it->second.capture_nodes) {
                if (n.owned_by_graph) release_graph_dctx_unlocked(n.dctx, to_free);
            }
            tracked_graph_execs_.erase(old_it);
        }
        auto git = tracked_graphs_.find(graph_handle);
        if (git != tracked_graphs_.end()) {
            TrackedGraphState cloned = git->second;
            for (const auto& kv : cloned.nodes) {
                if (kv.second.owned_by_graph) retain_graph_dctx_unlocked(kv.second.device, kv.second.dctx);
            }
            for (const auto& n : cloned.capture_nodes) {
                if (n.owned_by_graph) retain_graph_dctx_unlocked(n.device, n.dctx);
            }
            // Fold live embedded child graphs (obtained via ChildGraphNodeGetGraph & mutated before instantiate!)
            for (const auto& kv : git->second.embedded_child_graphs) {
                std::vector<TrackedGraphNode> sub_nodes;
                std::vector<TrackedGraphMemSpan> sub_spans;
                bool sub_untrusted = false;
                std::unordered_set<uint64_t> visited;
                visited.insert(graph_handle);
                collect_graph_subtree_unlocked(kv.second, sub_nodes, sub_spans, sub_untrusted, visited);
                if (sub_untrusted) cloned.has_untrusted_node = true;
                append_unique_mem_spans(cloned.mem_nodes[kv.first], sub_spans);
                for (const auto& n : sub_nodes) {
                    if (n.owned_by_graph) retain_graph_dctx_unlocked(n.device, n.dctx);
                    cloned.capture_nodes.push_back(n);
                }
            }
            cloned.owned_nodes.clear();
            cloned.embedded_child_graphs.clear();
            tracked_graph_execs_[exec_handle] = std::move(cloned);
        } else {
            // SEC-H5: Always track live CUgraphExec handles even if the graph had no custom
            // kernel nodes (e.g., pure PyTorch/cuBLAS graph with captured VMM frees), so
            // has_live_graphs() prevents premature VMM reclamation until cuGraphExecDestroy.
            tracked_graph_execs_[exec_handle] = TrackedGraphState{};
        }
    }
    release_freed_graph_dctxs(to_free);
}

void SandboxRuntime::update_graph_exec_kernel_node(uint64_t exec_handle,
                                                   uint64_t node_handle,
                                                   uint64_t new_dctx,
                                                   const std::vector<uint64_t>& param_ptrs,
                                                   bool owned_by_graph,
                                                   uint32_t smem_bytes,
                                                   uint32_t entry_static_smem_bytes) {
    if (exec_handle == 0 || node_handle == 0 || new_dctx == 0) return;
    // Drain any in-flight audits referencing this node's prior dctx BEFORE releasing it!
    std::unordered_set<uint64_t> old_dctxs;
    {
        std::lock_guard<std::mutex> lk(graph_mu_);
        auto eit = tracked_graph_execs_.find(exec_handle);
        if (eit != tracked_graph_execs_.end()) {
            auto nit = eit->second.nodes.find(node_handle);
            if (nit != eit->second.nodes.end() && nit->second.dctx != 0) {
                old_dctxs.insert(nit->second.dctx);
            }
        }
    }
    drain_pending_audits_for_dctxs(old_dctxs);

    int dev = active_device();
    uint64_t cur_epoch = 0;
    {
        std::lock_guard<std::mutex> lk(vmm_mu_);
        auto it = arenas_by_dev_.find(dev);
        if (it != arenas_by_dev_.end() && it->second) cur_epoch = it->second->regions_epoch();
    }
    const uint64_t cur_budget = session_cycle_budget_.load();
    std::vector<std::pair<int, uint64_t>> to_free;
    {
        std::lock_guard<std::mutex> lk(graph_mu_);
        auto& st = tracked_graph_execs_[exec_handle];
        if (owned_by_graph) retain_graph_dctx_unlocked(dev, new_dctx);
        auto nit = st.nodes.find(node_handle);
        if (nit != st.nodes.end() && nit->second.owned_by_graph) {
            release_graph_dctx_unlocked(nit->second.dctx, to_free);
        }
        st.nodes[node_handle] = TrackedGraphNode{dev, new_dctx, param_ptrs, owned_by_graph,
                                                 smem_bytes, entry_static_smem_bytes, cur_epoch, cur_budget};
    }
    release_freed_graph_dctxs(to_free);
}

void SandboxRuntime::prepare_graph_exec_launch(uint64_t exec_handle, void* stream) {
    if (exec_handle == 0) return;
    // Launching a graph exec into a capturing stream records it into the parent graph rather than
    // executing immediately; do NOT synchronize context or inject extra ctx writes during capture!
    if (stream != nullptr && driver_->is_stream_capturing(stream)) return;
    // R1 P1-1: Lazily unmap any drained RO slab RW aliases before launching a CUDA Graph exec (~1 ns atomic fast-path when 0).
    {
        std::lock_guard<std::mutex> lk(vmm_mu_);
        for (auto& kv : arenas_by_dev_) {
            if (kv.second) {
                kv.second->unmap_drained_ro_rw_aliases();
            }
        }
    }
    std::vector<TrackedGraphNode> nodes_snap;
    std::unordered_set<uint64_t> dctx_set;
    {
        std::lock_guard<std::mutex> lk(graph_mu_);
        auto it = tracked_graph_execs_.find(exec_handle);
        if (it == tracked_graph_execs_.end()) return;
        for (const auto& kv : it->second.nodes) {
            if (kv.second.dctx != 0) {
                nodes_snap.push_back(kv.second);
                dctx_set.insert(kv.second.dctx);
            }
        }
        for (const auto& n : it->second.capture_nodes) {
            if (n.dctx != 0) {
                nodes_snap.push_back(n);
                dctx_set.insert(n.dctx);
            }
        }
    }
    if (nodes_snap.empty()) return;
    // Drain any prior unaudited launch of this graph exec so replay N+1 never overwrites launch N's fault header!
    drain_pending_audits_for_dctxs(dctx_set);

    // Soundness (W1.6 cross-session / post-permission-change replay):
    // If VmmArena's regions_epoch or session_cycle_budget changed since a graph node's dctx was last
    // uploaded (e.g. a buffer was freed, reallocated as RO/REF, or locked via set_permissions),
    // refresh the full KernelGuardCtx with the LIVE region table & param_bounds before launching!
    // When unchanged (fast repeated replays), only reset the 64B fault/timer header.
    const uint64_t cur_budget = session_cycle_budget_.load();
    std::unordered_map<uint64_t, std::pair<uint64_t, uint64_t>> refreshed_meta;
    std::unordered_set<uint64_t> seen_dctx;
    for (const auto& n : nodes_snap) {
        if (!seen_dctx.insert(n.dctx).second) continue;
        bool need_full_refresh = false;
        uint64_t cur_epoch = 0;
        {
            std::lock_guard<std::mutex> lk(vmm_mu_);
            auto it = arenas_by_dev_.find(n.device);
            if (it != arenas_by_dev_.end() && it->second) {
                cur_epoch = it->second->regions_epoch();
                if (n.uploaded_regions_epoch == 0 || cur_epoch != n.uploaded_regions_epoch ||
                    cur_budget != n.uploaded_cycle_budget) {
                    need_full_refresh = true;
                    auto cs = it->second->cached_sorted_regions_ptr();
                    KernelGuardCtx hctx{};
                    assemble_guard_ctx_from_sorted(
                        hctx,
                        cs->table,
                        cs->ref_base,
                        cs->ref_end,
                        LaunchPolicy{cur_budget, KG_DEFAULT_STRIDE_MASK},
                        n.smem_bytes,
                        n.param_ptrs.empty() ? nullptr : n.param_ptrs.data(),
                        n.param_ptrs.size());
                    hctx.entry_static_smem_bytes = n.entry_static_smem_bytes;
                    try {
                        it->second->invalidate_ctx_slot_cache(n.dctx);
                        it->second->upload_ctx(n.dctx, hctx, stream, /*force_graph_pin=*/true);
                        refreshed_meta[n.dctx] = {cur_epoch, cur_budget};
                    } catch (...) {
                    }
                }
            }
        }
        if (!need_full_refresh) {
            try {
                driver_->memset_d8(n.dctx, 0, 64, stream);
            } catch (...) {
            }
        }
    }
    if (!refreshed_meta.empty()) {
        std::lock_guard<std::mutex> lk(graph_mu_);
        auto it = tracked_graph_execs_.find(exec_handle);
        if (it != tracked_graph_execs_.end()) {
            for (auto& kv : it->second.nodes) {
                auto rit = refreshed_meta.find(kv.second.dctx);
                if (rit != refreshed_meta.end()) {
                    kv.second.uploaded_regions_epoch = rit->second.first;
                    kv.second.uploaded_cycle_budget = rit->second.second;
                }
            }
            for (auto& n : it->second.capture_nodes) {
                auto rit = refreshed_meta.find(n.dctx);
                if (rit != refreshed_meta.end()) {
                    n.uploaded_regions_epoch = rit->second.first;
                    n.uploaded_cycle_budget = rit->second.second;
                }
            }
        }
    }
}

void SandboxRuntime::audit_graph_exec_launch(uint64_t exec_handle, void* stream) {
    if (exec_handle == 0) return;
    const bool is_capturing = (stream != nullptr && is_enabled() && driver_->is_stream_capturing(stream));
    if (!is_capturing && !session_active()) return;
    std::vector<TrackedGraphNode> nodes_snap;
    std::vector<TrackedGraphMemSpan> mem_spans_snap;
    bool has_untrusted = false;
    {
        std::lock_guard<std::mutex> lk(graph_mu_);
        auto it = tracked_graph_execs_.find(exec_handle);
        if (it == tracked_graph_execs_.end()) return;
        has_untrusted = it->second.has_untrusted_node;
        for (const auto& kv : it->second.nodes) {
            if (kv.second.dctx != 0) nodes_snap.push_back(kv.second);
        }
        for (const auto& n : it->second.capture_nodes) {
            if (n.dctx != 0) nodes_snap.push_back(n);
        }
        if (is_capturing) {
            for (const auto& kv : it->second.mem_nodes) {
                append_unique_mem_spans(mem_spans_snap, kv.second);
            }
            for (const auto& kv : it->second.cloned_orig_mem_nodes) {
                append_unique_mem_spans(mem_spans_snap, kv.second);
            }
            append_unique_mem_spans(mem_spans_snap, it->second.capture_mem_ops);
        }
    }
    if (is_capturing) {
        // Launching a graph into a capturing stream records it into the parent graph rather than
        // executing immediately; propagate kernel nodes, mem spans, and untrusted bit to the capture!
        const uint64_t cap_id = driver_->stream_capture_id(stream);
        if (cap_id != 0) {
            if (has_untrusted) mark_stream_capture_untrusted(cap_id);
            if (!mem_spans_snap.empty()) record_stream_capture_mem_ops(cap_id, mem_spans_snap);
            for (const auto& n : nodes_snap) {
                record_stream_capture_dctx(cap_id, n.device, n.dctx, n.param_ptrs,
                                           n.smem_bytes, n.entry_static_smem_bytes,
                                           n.uploaded_regions_epoch, n.uploaded_cycle_budget);
            }
        }
        return;
    }
    if (nodes_snap.empty()) return;
    for (const auto& n : nodes_snap) {
        uint64_t done_ev = acquire_audit_event();
        if (done_ev != 0) {
            try { driver_->event_record(done_ev, stream); } catch (...) { release_audit_event(done_ev); done_ev = 0; }
        }
        size_t pending_sz = 0;
        size_t win = 4;
        {
            std::lock_guard<std::mutex> lk(sess_mu_);
            sess_pending_audits_.push_back(PendingLaunchAudit{n.device, n.dctx, done_ev, monotonic_now_ns(), n.param_ptrs});
            pending_sz = sess_pending_audits_.size();
            win = sess_audit_window_;
        }
        if (pending_sz >= 480) {
            driver_->synchronize_context();
            drain_pending_audits_synced();
        } else if (pending_sz >= win) {
            probe_pending_audits(true);
        }
    }
}

void SandboxRuntime::destroy_graph(uint64_t graph_handle) {
    if (graph_handle == 0) return;
    std::vector<std::pair<int, uint64_t>> to_free;
    {
        std::lock_guard<std::mutex> lk(graph_mu_);
        std::unordered_set<uint64_t> visited;
        destroy_graph_recursive_unlocked(graph_handle, to_free, visited);
    }
    release_freed_graph_dctxs(to_free);
}

void SandboxRuntime::destroy_graph_exec(uint64_t exec_handle) {
    if (exec_handle == 0) return;
    // Drain any pending audits referencing this exec's dctx slots BEFORE releasing the slots!
    std::unordered_set<uint64_t> exec_dctxs;
    {
        std::lock_guard<std::mutex> lk(graph_mu_);
        auto it = tracked_graph_execs_.find(exec_handle);
        if (it == tracked_graph_execs_.end()) return;
        for (const auto& kv : it->second.nodes) exec_dctxs.insert(kv.second.dctx);
        for (const auto& n : it->second.capture_nodes) exec_dctxs.insert(n.dctx);
    }
    drain_pending_audits_for_dctxs(exec_dctxs);
    std::vector<std::pair<int, uint64_t>> to_free;
    {
        std::lock_guard<std::mutex> lk(graph_mu_);
        auto it = tracked_graph_execs_.find(exec_handle);
        if (it == tracked_graph_execs_.end()) return;
        for (const auto& kv : it->second.nodes) {
            if (kv.second.owned_by_graph) release_graph_dctx_unlocked(kv.second.dctx, to_free);
        }
        for (const auto& n : it->second.capture_nodes) {
            if (n.owned_by_graph) release_graph_dctx_unlocked(n.dctx, to_free);
        }
        tracked_graph_execs_.erase(it);
    }
    release_freed_graph_dctxs(to_free);
}

void SandboxRuntime::release_orphan_graph_dctx(uint64_t dctx) {
    if (dctx == 0) return;
    int dev = active_device();
    std::vector<std::pair<int, uint64_t>> to_free = {{dev, dctx}};
    release_freed_graph_dctxs(to_free);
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
