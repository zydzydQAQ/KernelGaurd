#include "kernelguard/kernel_launcher.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace kernelguard {

namespace detail {

std::shared_ptr<CudaDriverPort> shared_default_driver_port();
std::shared_ptr<SessionHookPort> shared_default_hook_port();
uint64_t current_sym_override_epoch();

struct TritonSessionDispatchState {
    bool session_active = false;
    bool skip_ctx_io = false;
    uint64_t target_fn = 0;
    uint64_t dctx = 0;
    TritonKernelArtifact* pin_owner = nullptr;
    uint64_t pin_stream = 0;
    bool has_clone_pin = false;
    bool pin_capturing = false;
};

struct TritonSessionRegionCache {
    uint64_t epoch = UINT64_MAX;
    std::vector<KGRegionDesc> sorted;
    uint64_t ref_base = 0;
    uint64_t ref_end = 0;
};

TritonSessionDispatchState prepare_triton_session_dispatch(
    TritonKernelArtifact& artifact,
    const LaunchDims& dims,
    const std::vector<PackedKernelArg>* args_opt,
    uint64_t stream_handle,
    uint64_t orig_fn_override,
    CudaDriverPort& drv,
    SessionHookPort* hook,
    TritonSessionRegionCache& region_cache,
    std::atomic<uint64_t>* local_fast = nullptr,
    std::atomic<uint64_t>* local_wd = nullptr,
    std::atomic<uint64_t>* local_checked = nullptr,
    std::atomic<uint64_t>* local_misses = nullptr);

void finish_triton_session_dispatch(const TritonSessionDispatchState& state,
                                    bool launched,
                                    uint64_t stream_handle,
                                    CudaDriverPort* drv,
                                    SessionHookPort* hook);

} // namespace detail

namespace {

constexpr uint64_t kStandbyStream = UINT64_MAX;
constexpr size_t kMinStandbyClones = 4;
constexpr size_t kMaxStreamClones = 64;

uint64_t try_get_global(CudaDriverPort& drv, uint64_t mod_h, const std::string& sym) {
    if (mod_h == 0 || sym.empty()) return 0;
    try {
        return drv.module_get_global(mod_h, sym);
    } catch (...) {
        return 0;
    }
}

uint64_t try_get_function(CudaDriverPort& drv, uint64_t mod_h, const std::string& fn) {
    if (mod_h == 0 || fn.empty()) return 0;
    try {
        return drv.module_get_function(mod_h, fn);
    } catch (...) {
        return 0;
    }
}

struct ScopedAllowVerifiedCubin {
    SessionHookPort* hook = nullptr;
    uint64_t token = 0;
    bool active = false;

    ScopedAllowVerifiedCubin(SessionHookPort* h, bool enable)
        : hook(h), token(get_triton_session_token()), active(enable && h && h->is_attached()) {
        if (active) {
            hook->set_allow_verified_cubin(true, token);
        }
    }

    ~ScopedAllowVerifiedCubin() {
        if (active) {
            hook->set_allow_verified_cubin(false, token);
        }
    }
};

struct CloneAux {
    uint64_t last_ctx_written = 0;
    uint64_t last_bound_fn = 0;
    uint64_t last_sym_epoch = 0;
    uint64_t last_use_tick = 0;
    uint64_t last_launch_ev = 0;
    bool pinned_for_graph = false;
    uint32_t active_launchers = 0;
};

struct LazyStreamInstance {
    std::shared_ptr<DriverModule> mod;
    uint64_t fn = 0;
    uint64_t sym = 0;
    uint64_t last_ctx_written = 0;
    bool pinned_for_graph = false;
};

struct ArtifactAuxState {
    std::mutex aux_mu;
    std::shared_ptr<CudaDriverPort> driver_keepalive;
    bool has_primary_stream = false;
    uint64_t primary_stream = 0;
    bool primary_pinned_for_graph = false;
    uint64_t primary_sym_epoch = 0;
    uint64_t use_clock = 0;
    // Pointer-stable per-clone metadata aligned 1:1 with TritonKernelArtifact::clones_.
    std::deque<CloneAux> clone_aux;

    // Cached lazy cubin bytes & per-stream isolated lazy fallback instances.
    std::string lazy_wd_cubin;
    std::string lazy_wd_entry;
    std::string lazy_chk_cubin;
    std::string lazy_chk_entry;
    std::unordered_map<uint64_t, LazyStreamInstance> lazy_wd_by_stream;
    std::unordered_map<uint64_t, LazyStreamInstance> lazy_chk_by_stream;
};

std::mutex& artifact_aux_map_mu() {
    static std::mutex mu;
    return mu;
}

std::unordered_map<const TritonKernelArtifact*, std::shared_ptr<ArtifactAuxState>>& artifact_aux_map() {
    static std::unordered_map<const TritonKernelArtifact*, std::shared_ptr<ArtifactAuxState>> map;
    return map;
}

std::shared_ptr<ArtifactAuxState> get_or_create_aux(const TritonKernelArtifact* art) {
    std::lock_guard<std::mutex> lk(artifact_aux_map_mu());
    auto& ptr = artifact_aux_map()[art];
    if (!ptr) ptr = std::make_shared<ArtifactAuxState>();
    return ptr;
}

std::shared_ptr<ArtifactAuxState> erase_aux(const TritonKernelArtifact* art) {
    std::lock_guard<std::mutex> lk(artifact_aux_map_mu());
    auto it = artifact_aux_map().find(art);
    if (it == artifact_aux_map().end()) return nullptr;
    auto ptr = std::move(it->second);
    artifact_aux_map().erase(it);
    return ptr;
}

// Acquire/release a clone launch pin safely using the artifact's `stream_to_clone_` under `aux_mu`.
struct StreamClonePinGuard {
    TritonKernelArtifact* owner = nullptr;
    uint64_t stream_h = 0;
    bool active = false;
    bool launched = false;
    bool capturing = false;
    CudaDriverPort* drv = nullptr;

    ~StreamClonePinGuard() { release(); }

    void mark_launched() { launched = true; }

    void release();
};

// Track per-stream active clone index so StreamClonePinGuard can pin/unpin cleanly.
struct StreamPinTracker {
    std::unordered_map<uint64_t, size_t> stream_idx;
};

std::mutex& pin_tracker_mu() {
    static std::mutex mu;
    return mu;
}

std::unordered_map<const TritonKernelArtifact*, StreamPinTracker>& pin_trackers() {
    static std::unordered_map<const TritonKernelArtifact*, StreamPinTracker> map;
    return map;
}

void pin_clone_stream(const TritonKernelArtifact* art, uint64_t stream_h, bool capturing, bool& out_has_pin) {
    out_has_pin = false;
    auto aux = get_or_create_aux(art);
    size_t idx = SIZE_MAX;
    {
        std::lock_guard<std::mutex> lk(pin_tracker_mu());
        auto it = pin_trackers().find(art);
        if (it != pin_trackers().end()) {
            auto sit = it->second.stream_idx.find(stream_h);
            if (sit != it->second.stream_idx.end()) idx = sit->second;
        }
    }
    if (idx == SIZE_MAX) return;
    std::lock_guard<std::mutex> lk(aux->aux_mu);
    if (idx < aux->clone_aux.size()) {
        ++aux->clone_aux[idx].active_launchers;
        if (capturing) aux->clone_aux[idx].pinned_for_graph = true;
        out_has_pin = true;
    }
}

void unpin_clone_stream(const TritonKernelArtifact* art,
                        uint64_t stream_h,
                        bool launched,
                        bool capturing,
                        CudaDriverPort* drv) {
    auto aux = get_or_create_aux(art);
    size_t idx = SIZE_MAX;
    {
        std::lock_guard<std::mutex> lk(pin_tracker_mu());
        auto it = pin_trackers().find(art);
        if (it != pin_trackers().end()) {
            auto sit = it->second.stream_idx.find(stream_h);
            if (sit != it->second.stream_idx.end()) idx = sit->second;
        }
    }
    if (idx == SIZE_MAX) return;
    void* stream_ptr = reinterpret_cast<void*>(static_cast<uintptr_t>(stream_h));
    const bool cur_cap = capturing || (drv && stream_ptr && drv->is_stream_capturing(stream_ptr));
    std::lock_guard<std::mutex> lk(aux->aux_mu);
    if (idx >= aux->clone_aux.size()) return;
    CloneAux& ca = aux->clone_aux[idx];
    if (launched && !cur_cap && drv) {
        if (ca.last_launch_ev == 0) {
            ca.last_launch_ev = drv->event_create();
        }
        if (ca.last_launch_ev != 0) {
            drv->event_record(ca.last_launch_ev, stream_ptr);
        }
    }
    if (ca.active_launchers > 0) {
        --ca.active_launchers;
    }
}

void StreamClonePinGuard::release() {
    if (active && owner) {
        unpin_clone_stream(owner, stream_h, launched, capturing, drv);
        active = false;
    }
}

bool ensure_lazy_for_stream(TritonKernelArtifact& artifact,
                            bool want_wd,
                            uint64_t stream_handle,
                            CudaDriverPort& drv,
                            SessionHookPort* hook,
                            uint64_t& out_fn,
                            uint64_t& out_sym,
                            uint64_t*& out_last_ctx) {
    auto aux = get_or_create_aux(&artifact);
    void* stream_ptr = reinterpret_cast<void*>(static_cast<uintptr_t>(stream_handle));
    const bool is_cap = (stream_ptr != nullptr && drv.is_stream_capturing(stream_ptr));

    {
        std::lock_guard<std::mutex> lk(aux->aux_mu);
        auto& smap = want_wd ? aux->lazy_wd_by_stream : aux->lazy_chk_by_stream;
        auto it = smap.find(stream_handle);
        if (it != smap.end() && it->second.fn != 0 && it->second.sym != 0) {
            if (is_cap) it->second.pinned_for_graph = true;
            out_fn = it->second.fn;
            out_sym = it->second.sym;
            out_last_ctx = &it->second.last_ctx_written;
            return true;
        }
        if (is_cap) {
            throw std::runtime_error(
                "KernelGuard lazy fallback compilation cannot run during active CUDA Graph stream capture; "
                "use eager multi-version mode");
        }
    }

    // Ensure lazy cubin bytes are compiled (and primary slot loaded) via artifact.ensure_lazy_variant.
    if (!artifact.ensure_lazy_variant(!want_wd, want_wd, hook)) {
        return false;
    }

    std::lock_guard<std::mutex> lk(aux->aux_mu);
    auto& smap = want_wd ? aux->lazy_wd_by_stream : aux->lazy_chk_by_stream;
    auto it = smap.find(stream_handle);
    if (it != smap.end() && it->second.fn != 0 && it->second.sym != 0) {
        out_fn = it->second.fn;
        out_sym = it->second.sym;
        out_last_ctx = &it->second.last_ctx_written;
        return true;
    }

    const std::string& cubin = want_wd ? aux->lazy_wd_cubin : aux->lazy_chk_cubin;
    const std::string& sym_entry = want_wd ? aux->lazy_wd_entry : aux->lazy_chk_entry;
    if (cubin.empty()) return false;

    if (smap.size() >= kMaxStreamClones) {
        // Never evict a lazy stream clone that was pinned by CUDA Graph capture.
        auto evict_it = smap.end();
        for (auto vit = smap.begin(); vit != smap.end(); ++vit) {
            if (vit->first != stream_handle && !vit->second.pinned_for_graph) {
                evict_it = vit;
                break;
            }
        }
        if (evict_it != smap.end()) {
            drv.synchronize_context();
            smap.erase(evict_it);
        }
    }

    std::shared_ptr<DriverModule> lmod;
    {
        ScopedAllowVerifiedCubin allow_guard(hook, true);
        std::shared_ptr<CudaDriverPort> drv_owner =
            aux->driver_keepalive ? aux->driver_keepalive : detail::shared_default_driver_port();
        lmod = DriverModule::load_data(cubin, std::move(drv_owner));
    }
    const std::string target_entry = sym_entry.empty() ? artifact.entry_name : sym_entry;
    const uint64_t lfn = try_get_function(drv, lmod->handle(), target_entry);
    const uint64_t lsym = try_get_global(drv, lmod->handle(), "__kg_ctx_global");
    if (lfn != 0 && artifact.smem_bytes >= 40960u) {
        drv.func_set_max_dynamic_smem(lfn, artifact.smem_bytes);
    }
    if (lfn == 0 || lsym == 0) return false;

    auto& inst = smap[stream_handle];
    inst = LazyStreamInstance{std::move(lmod), lfn, lsym, 0ULL, false};
    out_fn = inst.fn;
    out_sym = inst.sym;
    out_last_ctx = &inst.last_ctx_written;
    return true;
}

void select_stream_entry_and_sym(TritonKernelArtifact& artifact,
                                 const TritonKernelArtifact::StreamTarget& st,
                                 uint64_t stream_handle,
                                 bool need_checked,
                                 bool need_watchdog,
                                 uint64_t orig_fn_override,
                                 CudaDriverPort& drv,
                                 SessionHookPort* hook,
                                 uint64_t& out_fn,
                                 uint64_t& out_sym,
                                 uint64_t*& out_last_ctx,
                                 DispatchTier& out_tier) {
    out_sym = st.ctx_sym_dptr;
    out_last_ctx = st.last_ctx_written;
    if (need_watchdog) {
        if (st.wd_fn != 0) {
            out_fn = st.wd_fn;
            out_tier = DispatchTier::Watchdog;
            return;
        }
        if (ensure_lazy_for_stream(artifact, /*want_wd=*/true, stream_handle, drv, hook, out_fn, out_sym, out_last_ctx)) {
            out_tier = DispatchTier::Watchdog;
            return;
        }
        if (st.checked_fn != 0) {
            out_fn = st.checked_fn;
            out_tier = DispatchTier::Checked;
            return;
        }
        if (ensure_lazy_for_stream(artifact, /*want_wd=*/false, stream_handle, drv, hook, out_fn, out_sym, out_last_ctx)) {
            out_tier = DispatchTier::Checked;
            return;
        }
        throw std::runtime_error("KernelGuard lazy watchdog/checked fallback unavailable");
    }
    if (need_checked) {
        if (st.checked_fn != 0) {
            out_fn = st.checked_fn;
            out_tier = DispatchTier::Checked;
            return;
        }
        if (ensure_lazy_for_stream(artifact, /*want_wd=*/false, stream_handle, drv, hook, out_fn, out_sym, out_last_ctx)) {
            out_tier = DispatchTier::Checked;
            return;
        }
        throw std::runtime_error("KernelGuard lazy checked fallback unavailable");
    }
    const bool is_primary = (st.ctx_sym_dptr == artifact.ctx_sym_dptr);
    out_fn = (is_primary && orig_fn_override != 0) ? orig_fn_override : st.fast_fn;
    out_tier = DispatchTier::Fast;
}

void record_runner_dispatch(DispatchTier tier,
                            bool precond_miss,
                            std::atomic<uint64_t>* local_fast,
                            std::atomic<uint64_t>* local_wd,
                            std::atomic<uint64_t>* local_checked,
                            std::atomic<uint64_t>* local_misses) {
    record_launcher_dispatch(tier, precond_miss);
    if (precond_miss && local_misses) {
        local_misses->fetch_add(1, std::memory_order_relaxed);
    }
    if (tier == DispatchTier::Watchdog) {
        if (local_wd) local_wd->fetch_add(1, std::memory_order_relaxed);
    } else if (tier == DispatchTier::Checked) {
        if (local_checked) local_checked->fetch_add(1, std::memory_order_relaxed);
    } else {
        if (local_fast) local_fast->fetch_add(1, std::memory_order_relaxed);
    }
}

} // namespace

// ============================================================================
// TritonKernelArtifact
// ============================================================================
TritonKernelArtifact::TritonKernelArtifact(std::shared_ptr<CudaDriverPort> driver)
    : driver_(std::move(driver)) {}

TritonKernelArtifact::~TritonKernelArtifact() {
    auto aux = erase_aux(this);
    {
        std::lock_guard<std::mutex> lk(pin_tracker_mu());
        pin_trackers().erase(this);
    }
    std::lock_guard<std::mutex> lk(clone_mu_);
    if (driver_) {
        bool had_loaded_clone = false;
        if (aux) {
            std::lock_guard<std::mutex> alk(aux->aux_mu);
            for (auto& ca : aux->clone_aux) {
                if (ca.last_launch_ev != 0) {
                    driver_->event_synchronize(ca.last_launch_ev);
                    driver_->event_destroy(ca.last_launch_ev);
                    ca.last_launch_ev = 0;
                }
            }
            aux->lazy_wd_by_stream.clear();
            aux->lazy_chk_by_stream.clear();
        }
        for (const auto& c : clones_) {
            if (c.mod_handle != 0) {
                had_loaded_clone = true;
                break;
            }
        }
        if (had_loaded_clone) {
            driver_->synchronize_context();
            for (auto& c : clones_) {
                if (c.mod_handle != 0) {
                    driver_->module_unload(c.mod_handle);
                    c.mod_handle = 0;
                }
            }
        }
    }
    clones_.clear();
    stream_to_clone_.clear();
    lazy_wd_.mod.reset();
    lazy_checked_.mod.reset();
}

void TritonKernelArtifact::resolve_module_symbols() {
    if (!driver_) {
        driver_ = detail::shared_default_driver_port();
    }
    if (mod_handle == 0) return;
    if (ctx_sym_dptr == 0) {
        ctx_sym_dptr = try_get_global(*driver_, mod_handle, "__kg_ctx_global");
    }
    if (fast_fn == 0 && !entry_name.empty()) {
        fast_fn = try_get_function(*driver_, mod_handle, entry_name);
    }
    if (last_bound_fn == 0) {
        last_bound_fn = fast_fn;
    }
    if (fast_fn != 0 && smem_bytes >= 40960u) {
        driver_->func_set_max_dynamic_smem(fast_fn, smem_bytes);
    }
    if (!entry_name.empty()) {
        if (checked_fn == 0) {
            checked_fn = try_get_function(*driver_, mod_handle, entry_name + "__kg_checked");
        }
        if (checked_fn != 0 && smem_bytes >= 40960u) {
            driver_->func_set_max_dynamic_smem(checked_fn, smem_bytes);
        }
        if (wd_fn == 0) {
            wd_fn = try_get_function(*driver_, mod_handle, entry_name + "__kg_wd");
        }
        if (wd_fn != 0 && smem_bytes >= 40960u) {
            driver_->func_set_max_dynamic_smem(wd_fn, smem_bytes);
        }
    }
}

TritonKernelArtifact::StreamCloneEntry TritonKernelArtifact::load_clone_unlocked(SessionHookPort* hook) {
    StreamCloneEntry out{};
    if (cubin_bytes.empty() || entry_name.empty()) return out;
    if (!driver_) {
        driver_ = detail::shared_default_driver_port();
    }
    uint64_t cmod = 0;
    try {
        ScopedAllowVerifiedCubin allow_guard(hook, is_verified_cubin);
        cmod = driver_->module_load_ptx_or_cubin(cubin_bytes.data(), cubin_bytes.size());
    } catch (...) {
        return out;
    }
    if (cmod == 0) return out;

    const uint64_t csym = try_get_global(*driver_, cmod, "__kg_ctx_global");
    const uint64_t cfn = try_get_function(*driver_, cmod, entry_name);
    const uint64_t cchk = checked_fn ? try_get_function(*driver_, cmod, entry_name + "__kg_checked") : 0ULL;
    const uint64_t cwd = wd_fn ? try_get_function(*driver_, cmod, entry_name + "__kg_wd") : 0ULL;
    if (smem_bytes >= 40960u) {
        if (cfn) driver_->func_set_max_dynamic_smem(cfn, smem_bytes);
        if (cchk) driver_->func_set_max_dynamic_smem(cchk, smem_bytes);
        if (cwd) driver_->func_set_max_dynamic_smem(cwd, smem_bytes);
    }
    if (csym == 0 || cfn == 0) {
        driver_->module_unload(cmod);
        return out;
    }
    out.mod_handle = cmod;
    out.ctx_sym_dptr = csym;
    out.fast_fn = cfn;
    out.wd_fn = cwd;
    out.checked_fn = cchk;
    out.last_ctx_written = 0;
    out.last_bound_fn = cfn;
    out.bound_stream = kStandbyStream;
    return out;
}

size_t TritonKernelArtifact::prewarm_stream_clones(size_t count, SessionHookPort* hook) {
    if (!driver_) {
        driver_ = detail::shared_default_driver_port();
    }
    auto aux = get_or_create_aux(this);
    std::lock_guard<std::mutex> lk(clone_mu_);
    size_t standby_cnt = 0;
    for (const auto& c : clones_) {
        if (c.bound_stream == kStandbyStream) ++standby_cnt;
    }
    size_t loaded = 0;
    while (standby_cnt < count) {
        StreamCloneEntry ent = load_clone_unlocked(hook);
        if (ent.mod_handle == 0) break;
        clones_.push_back(ent);
        {
            std::lock_guard<std::mutex> alk(aux->aux_mu);
            aux->clone_aux.emplace_back();
            aux->clone_aux.back().last_bound_fn = ent.fast_fn;
        }
        ++standby_cnt;
        ++loaded;
    }
    return loaded;
}

TritonKernelArtifact::StreamTarget TritonKernelArtifact::resolve_stream_target(uint64_t stream_handle,
                                                                               SessionHookPort* hook) {
    if (!driver_) {
        driver_ = detail::shared_default_driver_port();
    }
    void* stream_ptr = reinterpret_cast<void*>(static_cast<uintptr_t>(stream_handle));
    const bool capturing = (stream_ptr != nullptr && driver_->is_stream_capturing(stream_ptr));
    auto aux = get_or_create_aux(this);

    std::unique_lock<std::mutex> lk(clone_mu_);

    // Outside capture, keep standby isolated clones prewarmed so `with torch.cuda.graph(g):`
    // gets an isolated `__kg_ctx_global` without calling `cuModuleLoadData` during capture.
    if (!capturing && !cubin_bytes.empty() && !entry_name.empty()) {
        size_t standby_cnt = 0;
        for (const auto& c : clones_) {
            if (c.bound_stream == kStandbyStream) ++standby_cnt;
        }
        while (standby_cnt < kMinStandbyClones) {
            StreamCloneEntry ent = load_clone_unlocked(hook);
            if (ent.mod_handle == 0) break;
            clones_.push_back(ent);
            {
                std::lock_guard<std::mutex> alk(aux->aux_mu);
                aux->clone_aux.emplace_back();
                aux->clone_aux.back().last_bound_fn = ent.fast_fn;
            }
            ++standby_cnt;
        }
    }

    {
        std::lock_guard<std::mutex> alk(aux->aux_mu);
        if (!aux->has_primary_stream) {
            aux->has_primary_stream = true;
            aux->primary_stream = stream_handle;
            if (capturing) aux->primary_pinned_for_graph = true;
            return StreamTarget{fast_fn, wd_fn, checked_fn, ctx_sym_dptr, &last_ctx_written, &last_bound_fn};
        }
        if (stream_handle == aux->primary_stream) {
            if (capturing) aux->primary_pinned_for_graph = true;
            return StreamTarget{fast_fn, wd_fn, checked_fn, ctx_sym_dptr, &last_ctx_written, &last_bound_fn};
        }
    }

    auto make_clone_target = [&](size_t idx) -> StreamTarget {
        const auto& c = clones_[idx];
        std::lock_guard<std::mutex> alk(aux->aux_mu);
        CloneAux& ca = aux->clone_aux[idx];
        ca.last_use_tick = ++aux->use_clock;
        if (capturing) ca.pinned_for_graph = true;
        return StreamTarget{c.fast_fn, c.wd_fn, c.checked_fn, c.ctx_sym_dptr,
                            &ca.last_ctx_written, &ca.last_bound_fn};
    };

    // Check existing stream mapping BEFORE checking capture so a warmed-up capture stream
    // retains its isolated clone.
    auto it = stream_to_clone_.find(stream_handle);
    if (it != stream_to_clone_.end()) {
        return make_clone_target(it->second);
    }

    // Try assigning an existing standby clone first.
    for (size_t i = 0; i < clones_.size(); ++i) {
        if (clones_[i].bound_stream == kStandbyStream) {
            clones_[i].bound_stream = stream_handle;
            stream_to_clone_[stream_handle] = i;
            {
                std::lock_guard<std::mutex> plk(pin_tracker_mu());
                pin_trackers()[this].stream_idx[stream_handle] = i;
            }
            return make_clone_target(i);
        }
    }

    // Fail-closed during CUDA Graph capture on an uninitialized secondary stream.
    if (capturing) {
        throw std::runtime_error(
            "KernelGuard ConstSymbol ABI: cannot safely capture CUDA Graph on uninitialized secondary stream "
            "(run 1 warmup launch on the capture stream before capture, or call prewarm_stream_clones())");
    }

    StreamCloneEntry new_ent = load_clone_unlocked(hook);
    if (new_ent.mod_handle != 0) {
        // Evict LRU unpinned idle clone if we reached kMaxStreamClones.
        size_t unpinned_bound = 0;
        size_t evict_idx = SIZE_MAX;
        uint64_t oldest_tick = UINT64_MAX;
        {
            std::lock_guard<std::mutex> alk(aux->aux_mu);
            for (size_t i = 0; i < clones_.size(); ++i) {
                if (clones_[i].bound_stream == kStandbyStream) continue;
                const CloneAux& ca = aux->clone_aux[i];
                if (!ca.pinned_for_graph) {
                    ++unpinned_bound;
                    if (ca.active_launchers == 0 && ca.last_use_tick < oldest_tick) {
                        oldest_tick = ca.last_use_tick;
                        evict_idx = i;
                    }
                }
            }
        }

        if (unpinned_bound >= kMaxStreamClones && evict_idx != SIZE_MAX) {
            const uint64_t old_stream = clones_[evict_idx].bound_stream;
            const uint64_t old_mod = clones_[evict_idx].mod_handle;
            uint64_t old_ev = 0;
            stream_to_clone_.erase(old_stream);
            {
                std::lock_guard<std::mutex> plk(pin_tracker_mu());
                pin_trackers()[this].stream_idx.erase(old_stream);
                pin_trackers()[this].stream_idx[stream_handle] = evict_idx;
            }
            new_ent.bound_stream = stream_handle;
            clones_[evict_idx] = new_ent;
            stream_to_clone_[stream_handle] = evict_idx;
            {
                std::lock_guard<std::mutex> alk(aux->aux_mu);
                old_ev = aux->clone_aux[evict_idx].last_launch_ev;
                aux->clone_aux[evict_idx] = CloneAux{};
                aux->clone_aux[evict_idx].last_bound_fn = new_ent.fast_fn;
                aux->clone_aux[evict_idx].last_use_tick = ++aux->use_clock;
            }
            StreamTarget target = make_clone_target(evict_idx);
            lk.unlock();
            if (old_ev != 0) {
                if (!driver_->event_query_ready(old_ev)) {
                    driver_->event_synchronize(old_ev);
                }
                driver_->event_destroy(old_ev);
            } else {
                driver_->synchronize_context();
            }
            driver_->module_unload(old_mod);
            return target;
        }

        const size_t idx = clones_.size();
        new_ent.bound_stream = stream_handle;
        clones_.push_back(new_ent);
        stream_to_clone_[stream_handle] = idx;
        {
            std::lock_guard<std::mutex> alk(aux->aux_mu);
            aux->clone_aux.emplace_back();
            aux->clone_aux.back().last_bound_fn = new_ent.fast_fn;
        }
        {
            std::lock_guard<std::mutex> plk(pin_tracker_mu());
            pin_trackers()[this].stream_idx[stream_handle] = idx;
        }
        return make_clone_target(idx);
    }

    // Fallback when cubin_bytes was unavailable outside capture: sync context before reusing primary.
    lk.unlock();
    driver_->synchronize_context();
    return StreamTarget{fast_fn, wd_fn, checked_fn, ctx_sym_dptr, &last_ctx_written, &last_bound_fn};
}

bool TritonKernelArtifact::ensure_lazy_variant(bool need_checked,
                                               bool need_watchdog,
                                               SessionHookPort* hook) {
    if (!need_checked && !need_watchdog) return true;
    if (!driver_) {
        driver_ = detail::shared_default_driver_port();
    }
    auto aux = get_or_create_aux(this);
    std::lock_guard<std::mutex> lk(clone_mu_);

    auto load_one = [&](bool want_wd) -> bool {
        LazyVariantModule& slot = want_wd ? lazy_wd_ : lazy_checked_;
        if (slot.fn != 0 && slot.ctx_sym_dptr != 0) return true;
        if (!lazy_compile_cb) return false;

        auto [cubin, sym_name] = lazy_compile_cb(want_wd ? "watchdog" : "checked");
        if (cubin.empty()) return false;
        const std::string target_sym = sym_name.empty() ? entry_name : sym_name;

        std::shared_ptr<DriverModule> lmod;
        {
            ScopedAllowVerifiedCubin allow_guard(hook, true);
            lmod = DriverModule::load_data(cubin, driver_);
        }
        const uint64_t lfn = try_get_function(*driver_, lmod->handle(), target_sym);
        const uint64_t lsym = try_get_global(*driver_, lmod->handle(), "__kg_ctx_global");
        if (lfn != 0 && smem_bytes >= 40960u) {
            driver_->func_set_max_dynamic_smem(lfn, smem_bytes);
        }
        if (lfn == 0 || lsym == 0) return false;

        slot.mod = lmod;
        slot.fn = lfn;
        slot.ctx_sym_dptr = lsym;
        slot.last_ctx_written = 0;

        {
            std::lock_guard<std::mutex> alk(aux->aux_mu);
            if (!aux->driver_keepalive) aux->driver_keepalive = driver_;
            if (want_wd) {
                aux->lazy_wd_cubin = std::move(cubin);
                aux->lazy_wd_entry = target_sym;
                const uint64_t pstream = aux->has_primary_stream ? aux->primary_stream : 0ULL;
                aux->lazy_wd_by_stream[pstream] = LazyStreamInstance{lmod, lfn, lsym, 0ULL, false};
            } else {
                aux->lazy_chk_cubin = std::move(cubin);
                aux->lazy_chk_entry = target_sym;
                const uint64_t pstream = aux->has_primary_stream ? aux->primary_stream : 0ULL;
                aux->lazy_chk_by_stream[pstream] = LazyStreamInstance{lmod, lfn, lsym, 0ULL, false};
            }
        }
        return true;
    };

    bool ok = true;
    if (need_watchdog) ok = load_one(true) && ok;
    if (need_checked) ok = load_one(false) && ok;
    return ok;
}

uint64_t TritonKernelArtifact::select_target_entry(const StreamTarget& st,
                                                   bool need_checked,
                                                   bool need_watchdog,
                                                   SessionHookPort* hook) {
    if (need_watchdog) {
        if (st.wd_fn != 0) return st.wd_fn;
        if (ensure_lazy_variant(/*need_checked=*/false, /*need_watchdog=*/true, hook) && lazy_wd_.fn != 0) {
            return lazy_wd_.fn;
        }
        if (st.checked_fn != 0) return st.checked_fn;
        if (ensure_lazy_variant(/*need_checked=*/true, /*need_watchdog=*/false, hook) && lazy_checked_.fn != 0) {
            return lazy_checked_.fn;
        }
        throw std::runtime_error("KernelGuard lazy watchdog/checked fallback unavailable");
    }
    if (need_checked) {
        if (st.checked_fn != 0) return st.checked_fn;
        if (ensure_lazy_variant(/*need_checked=*/true, /*need_watchdog=*/false, hook) && lazy_checked_.fn != 0) {
            return lazy_checked_.fn;
        }
        throw std::runtime_error("KernelGuard lazy checked fallback unavailable");
    }
    return st.fast_fn;
}

// ============================================================================
// Shared Session Dispatch Helpers (used by TritonKernelRunner & PyTritonSessionProxy)
// ============================================================================
namespace detail {

TritonSessionDispatchState prepare_triton_session_dispatch(
    TritonKernelArtifact& artifact,
    const LaunchDims& dims,
    const std::vector<PackedKernelArg>* args_opt,
    uint64_t stream_handle,
    uint64_t orig_fn_override,
    CudaDriverPort& drv,
    SessionHookPort* hook,
    TritonSessionRegionCache& region_cache,
    std::atomic<uint64_t>* local_fast,
    std::atomic<uint64_t>* local_wd,
    std::atomic<uint64_t>* local_checked,
    std::atomic<uint64_t>* local_misses) {
    TritonSessionDispatchState state{};
    const TritonSessionConfig cfg = get_triton_session_config();
    if (cfg.enabled) {
        note_triton_session_launch();
    }

    const bool hook_ready =
        cfg.enabled &&
        !is_triton_guard_active() &&
        hook != nullptr &&
        hook->is_attached() &&
        hook->is_enabled();

    if (hook_ready && artifact.ctx_sym_dptr == 0) {
        throw std::runtime_error(
            "KernelGuard: uninstrumented pre-session Triton kernel blocked during active sandbox session");
    }
    if (!hook_ready) {
        return state;
    }

    // Fail-closed cross-session mode guard: never execute a write-only cubin inside a KG-Full
    // session, nor an SACE-optimized cubin when SACE is explicitly disabled.
    if (!cfg.write_only && artifact.compiled_write_only) {
        throw std::runtime_error(
            "KernelGuard: write-only Triton cubin blocked during KG-Full (write_only=False) session");
    }
    if (!cfg.enable_sace && artifact.compiled_sace) {
        throw std::runtime_error(
            "KernelGuard: SACE-optimized Triton cubin blocked when SACE is disabled");
    }

    // Always record observed stream even when SACE skips ctx HtoD I/O so multi-stream
    // async VMM reclamation knows about peer Triton streams.
    hook->record_observed_stream(stream_handle);
    if (hook->is_circuit_broken()) {
        throw std::runtime_error("KernelGuard session circuit breaker tripped (timeout/deadlock)");
    }

    state.session_active = true;
    void* stream_ptr = reinterpret_cast<void*>(static_cast<uintptr_t>(stream_handle));
    const bool capturing = (stream_ptr != nullptr && drv.is_stream_capturing(stream_ptr));

    auto st = artifact.resolve_stream_target(stream_handle, hook);
    pin_clone_stream(&artifact, stream_handle, capturing, state.has_clone_pin);
    state.pin_owner = &artifact;
    state.pin_stream = stream_handle;
    state.pin_capturing = capturing;

    // Refresh epoch-cached sorted session region table (zero-sort hot path).
    const uint64_t cur_ep = hook->regions_epoch();
    if (cur_ep != region_cache.epoch || cur_ep == 0) {
        RegionSnapshot snap = hook->session_regions();
        region_cache.sorted = build_sorted_region_table(
            snap, &region_cache.ref_base, &region_cache.ref_end);
        region_cache.epoch = cur_ep;
    }

    LaunchDims eff_dims = dims;
    if (eff_dims.block_x == 0) eff_dims.block_x = artifact.block_x;
    if (eff_dims.shared_mem_bytes == 0) eff_dims.shared_mem_bytes = artifact.smem_bytes;
    LaunchPolicy pol{cfg.cycle_budget, KG_DEFAULT_STRIDE_MASK};

    KernelGuardCtx host_ctx{};
    bool need_wd = false;
    bool need_chk = false;
    bool precond_miss = false;
    bool skip_ctx_io = false;
    bool have_host_ctx = false;

    if (artifact.plan && args_opt != nullptr) {
        const size_t total_params = args_opt->size() + artifact.trailing_zero_pads;
        std::vector<uint64_t> raw_bits(total_params, 0ULL);
        for (size_t i = 0; i < args_opt->size(); ++i) {
            raw_bits[i] = (*args_opt)[i].bits;
        }
        LaunchRegionsView reg_view{
            region_cache.sorted.data(), region_cache.sorted.size(),
            region_cache.ref_base, region_cache.ref_end};
        LaunchRequest req{
            raw_bits.empty() ? nullptr : raw_bits.data(), raw_bits.size(),
            eff_dims, pol, /*skip_ctx_if_unused=*/true};
        FastLaunchDecision dec = artifact.plan->prepare_launch_fast(reg_view, req, host_ctx);
        precond_miss = !dec.preconditions_satisfied;
        need_wd = (dec.tier == DispatchTier::Watchdog);
        need_chk = (dec.tier == DispatchTier::Checked);
        skip_ctx_io = !dec.needs_ctx_upload;
        have_host_ctx = dec.needs_ctx_upload;
    } else if (st.checked_fn != 0 || (artifact.plan && artifact.plan->has_checked_clone())) {
        need_chk = true;
        precond_miss = true;
    }

    uint64_t target_fn = 0;
    uint64_t eff_sym = st.ctx_sym_dptr;
    uint64_t* eff_last_ctx = st.last_ctx_written;
    DispatchTier actual_tier = DispatchTier::Fast;

    try {
        select_stream_entry_and_sym(
            artifact, st, stream_handle, need_chk, need_wd, orig_fn_override,
            drv, hook, target_fn, eff_sym, eff_last_ctx, actual_tier);
    } catch (...) {
        if (state.has_clone_pin) {
            unpin_clone_stream(&artifact, stream_handle, false, capturing, &drv);
            state.has_clone_pin = false;
        }
        throw;
    }

    record_runner_dispatch(actual_tier, precond_miss, local_fast, local_wd, local_checked, local_misses);

    uint64_t dctx = 0;
    if (!skip_ctx_io) {
        if (!have_host_ctx) {
            assemble_guard_ctx_from_sorted(
                host_ctx, region_cache.sorted, region_cache.ref_base, region_cache.ref_end,
                pol, eff_dims.shared_mem_bytes, nullptr, 0);
            if (artifact.plan) {
                host_ctx.entry_static_smem_bytes = artifact.plan->entry_static_smem_bytes();
            }
        }
        dctx = hook->upload_triton_ctx(host_ctx, stream_handle, get_triton_session_token());
        drv.write_u64_async(eff_sym, dctx, stream_ptr);
        if (eff_last_ctx) *eff_last_ctx = 0;
    }

    state.skip_ctx_io = skip_ctx_io;
    state.target_fn = target_fn;
    state.dctx = dctx;
    return state;
}

void finish_triton_session_dispatch(const TritonSessionDispatchState& state,
                                    bool launched,
                                    uint64_t stream_handle,
                                    CudaDriverPort* drv,
                                    SessionHookPort* hook) {
    if (state.has_clone_pin && state.pin_owner) {
        unpin_clone_stream(state.pin_owner, state.pin_stream, launched, state.pin_capturing, drv);
    }
    if (launched && state.session_active && !state.skip_ctx_io && hook && hook->is_attached()) {
        hook->audit_triton_ctx(state.dctx, stream_handle);
    }
}

} // namespace detail

// ============================================================================
// TritonKernelRunner
// ============================================================================
TritonKernelRunner::TritonKernelRunner(std::shared_ptr<CudaDriverPort> driver,
                                       std::shared_ptr<SessionHookPort> hook)
    : driver_(std::move(driver)), hook_(std::move(hook)) {}

TritonKernelRunner::~TritonKernelRunner() {
    if (driver_) {
        if (ev0_) driver_->event_destroy(ev0_);
        if (ev1_) driver_->event_destroy(ev1_);
        if (pinned_hdr_) {
            driver_->host_free_pinned(pinned_hdr_);
            pinned_hdr_ = nullptr;
        }
    }
}

void TritonKernelRunner::ensure_resources() {
    if (!driver_) {
        driver_ = detail::shared_default_driver_port();
    }
    if (!pinned_hdr_) {
        pinned_hdr_ = static_cast<KernelGuardCtx*>(driver_->host_alloc_pinned(sizeof(KernelGuardCtx)));
    }
}

int TritonKernelRunner::launch_triton_fn(uint64_t fn,
                                         const LaunchDims& dims,
                                         const std::vector<PackedKernelArg>& args,
                                         size_t trailing_zero_pads,
                                         uint64_t stream_handle) {
    if (!driver_) {
        driver_ = detail::shared_default_driver_port();
    }
    if (dims.shared_mem_bytes >= 40960u) {
        driver_->func_set_max_dynamic_smem(fn, dims.shared_mem_bytes);
    }
    const size_t n_args = args.size();
    const size_t n_total = n_args + trailing_zero_pads;

    uint64_t s64_stack[64];
    uint32_t s32_stack[64];
    void* kp_stack[64];
    std::vector<uint64_t> s64_heap;
    std::vector<uint32_t> s32_heap;
    std::vector<void*> kp_heap;
    uint64_t* s64 = s64_stack;
    uint32_t* s32 = s32_stack;
    void** kp = kp_stack;
    if (n_total > 64) {
        s64_heap.resize(n_total);
        s32_heap.resize(n_total);
        kp_heap.resize(n_total);
        s64 = s64_heap.data();
        s32 = s32_heap.data();
        kp = kp_heap.data();
    }
    for (size_t i = 0; i < n_args; ++i) {
        if (args[i].is_ptr || args[i].byte_width >= 8u) {
            s64[i] = args[i].bits;
            kp[i] = &s64[i];
        } else {
            s32[i] = static_cast<uint32_t>(args[i].bits);
            kp[i] = &s32[i];
        }
    }
    for (size_t i = n_args; i < n_total; ++i) {
        s64[i] = 0ULL;
        kp[i] = &s64[i];
    }

    void* stream_ptr = reinterpret_cast<void*>(static_cast<uintptr_t>(stream_handle));
    return driver_->launch_kernel(fn, dims, stream_ptr, n_total == 0 ? nullptr : kp, nullptr);
}

bool TritonKernelRunner::launch_in_session(TritonKernelArtifact& artifact,
                                           const LaunchDims& dims,
                                           const std::vector<PackedKernelArg>& args,
                                           uint64_t stream_handle) {
    if (!driver_) {
        driver_ = detail::shared_default_driver_port();
    }
    if (!hook_) {
        hook_ = detail::shared_default_hook_port();
    }

    detail::TritonSessionRegionCache rcache{
        cached_sess_epoch_, std::move(cached_sess_sorted_),
        cached_sess_ref_base_, cached_sess_ref_end_};
    auto sync_cache_back = [&]() {
        cached_sess_epoch_ = rcache.epoch;
        cached_sess_sorted_ = std::move(rcache.sorted);
        cached_sess_ref_base_ = rcache.ref_base;
        cached_sess_ref_end_ = rcache.ref_end;
    };

    detail::TritonSessionDispatchState state;
    try {
        state = detail::prepare_triton_session_dispatch(
            artifact, dims, &args, stream_handle, /*orig_fn_override=*/0,
            *driver_, hook_.get(), rcache,
            &local_fast_, &local_wd_, &local_checked_, &local_misses_);
    } catch (...) {
        sync_cache_back();
        throw;
    }
    sync_cache_back();

    if (!state.session_active) {
        return false;
    }

    if (dims.grid_x == 0 || dims.grid_y == 0 || dims.grid_z == 0) {
        if (state.has_clone_pin && state.pin_owner) {
            unpin_clone_stream(state.pin_owner, state.pin_stream, false, state.pin_capturing, driver_.get());
        }
        return true;
    }

    LaunchDims eff_dims = dims;
    if (eff_dims.block_x == 0) eff_dims.block_x = artifact.block_x;
    if (eff_dims.shared_mem_bytes == 0) eff_dims.shared_mem_bytes = artifact.smem_bytes;

    const bool custom_timing = get_triton_session_config().custom_timing;
    void* stream_ptr = reinterpret_cast<void*>(static_cast<uintptr_t>(stream_handle));
    uint64_t t_ev0 = 0;
    uint64_t t_ev1 = 0;
    if (custom_timing) {
        t_ev0 = driver_->event_create();
        t_ev1 = driver_->event_create();
        driver_->event_record(t_ev0, stream_ptr);
    }

    int lrc = launch_triton_fn(state.target_fn, eff_dims, args, artifact.trailing_zero_pads, stream_handle);
    if (custom_timing) {
        if (t_ev1) driver_->event_record(t_ev1, stream_ptr);
        record_triton_timing_pair(t_ev0, t_ev1, driver_);
    }

    if (lrc != 0) {
        if (state.has_clone_pin && state.pin_owner) {
            unpin_clone_stream(state.pin_owner, state.pin_stream, false, state.pin_capturing, driver_.get());
        }
        throw std::runtime_error(
            "cuLaunchKernel failed in TritonKernelRunner::launch_in_session: " + driver_->error_name(lrc));
    }

    if (state.has_clone_pin && state.pin_owner) {
        unpin_clone_stream(state.pin_owner, state.pin_stream, true, state.pin_capturing, driver_.get());
    }
    if (!state.skip_ctx_io && hook_ && hook_->is_attached()) {
        hook_->audit_triton_ctx(state.dctx, stream_handle);
    }
    return true;
}

std::pair<FaultReport, double> TritonKernelRunner::launch_and_audit(TritonKernelArtifact& artifact,
                                                                    VmmArena& arena,
                                                                    const LaunchDims& dims,
                                                                    const std::vector<PackedKernelArg>& args,
                                                                    uint64_t cycle_budget,
                                                                    bool lock_ref,
                                                                    bool record_timing,
                                                                    uint64_t stream_handle) {
    if (!driver_) {
        driver_ = arena.driver_ptr() ? arena.driver_ptr() : detail::shared_default_driver_port();
    }
    ensure_resources();

    if (dims.grid_x == 0 || dims.grid_y == 0 || dims.grid_z == 0) {
        return {FaultReport{}, 0.0};
    }
    if (!artifact.can_direct_cu_launch || !artifact.plan ||
        artifact.ctx_sym_dptr == 0 || artifact.fast_fn == 0) {
        throw std::runtime_error("TritonKernelRunner::launch_and_audit: artifact not eligible for direct launch");
    }

    const size_t n_total = args.size() + artifact.trailing_zero_pads;
    std::vector<uint64_t> raw_bits(n_total, 0ULL);
    std::vector<uint64_t> param_ptrs(n_total, 0ULL);
    for (size_t i = 0; i < args.size(); ++i) {
        raw_bits[i] = args[i].bits;
        if (args[i].is_ptr) param_ptrs[i] = args[i].bits;
    }

    void* stream_ptr = reinterpret_cast<void*>(static_cast<uintptr_t>(stream_handle));
    const bool capturing = (stream_ptr != nullptr && driver_->is_stream_capturing(stream_ptr));
    if (lock_ref) {
        arena.lock_ref_regions_for_launch();
    } else if (!capturing) {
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
    LaunchDims eff_dims = dims;
    if (eff_dims.block_x == 0) eff_dims.block_x = artifact.block_x;
    if (eff_dims.shared_mem_bytes == 0) eff_dims.shared_mem_bytes = artifact.smem_bytes;
    LaunchPolicy pol{cycle_budget, KG_DEFAULT_STRIDE_MASK};

    KernelGuardCtx host_ctx{};
    LaunchRegionsView reg_view{
        reg_cache->table.data(), reg_cache->table.size(),
        reg_cache->ref_base, reg_cache->ref_end};
    LaunchRequest req{
        raw_bits.empty() ? nullptr : raw_bits.data(), raw_bits.size(),
        eff_dims, pol, /*skip_ctx_if_unused=*/true};
    FastLaunchDecision decision = artifact.plan->prepare_launch_fast(reg_view, req, host_ctx);

    SessionHookPort* active_hook = hook_ ? hook_.get() : detail::shared_default_hook_port().get();
    auto st = artifact.resolve_stream_target(stream_handle, active_hook);
    StreamClonePinGuard clone_pin{};
    clone_pin.owner = &artifact;
    clone_pin.stream_h = stream_handle;
    clone_pin.capturing = capturing;
    clone_pin.drv = driver_.get();
    pin_clone_stream(&artifact, stream_handle, capturing, clone_pin.active);

    uint64_t target_fn = 0;
    uint64_t eff_sym = st.ctx_sym_dptr;
    uint64_t* eff_last_ctx = st.last_ctx_written;
    DispatchTier actual_tier = DispatchTier::Fast;
    select_stream_entry_and_sym(
        artifact, st, stream_handle,
        decision.tier == DispatchTier::Checked,
        decision.tier == DispatchTier::Watchdog,
        /*orig_fn_override=*/0,
        *driver_, active_hook, target_fn, eff_sym, eff_last_ctx, actual_tier);

    record_runner_dispatch(actual_tier, !decision.preconditions_satisfied,
                           &local_fast_, &local_wd_, &local_checked_, &local_misses_);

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

        auto aux = get_or_create_aux(&artifact);
        const uint64_t cur_sym_epoch = detail::current_sym_override_epoch();
        bool can_elide_sym_write = false;
        if (stream_handle == 0 && !capturing && eff_sym == artifact.ctx_sym_dptr && eff_last_ctx != nullptr) {
            std::lock_guard<std::mutex> alk(aux->aux_mu);
            can_elide_sym_write = (*eff_last_ctx == dctx && aux->primary_sym_epoch == cur_sym_epoch);
        }
        if (!can_elide_sym_write) {
            driver_->write_u64_async(eff_sym, dctx, stream_ptr);
            if (eff_last_ctx != nullptr) {
                if (stream_handle == 0 && !capturing && eff_sym == artifact.ctx_sym_dptr) {
                    std::lock_guard<std::mutex> alk(aux->aux_mu);
                    *eff_last_ctx = dctx;
                    aux->primary_sym_epoch = cur_sym_epoch;
                } else {
                    *eff_last_ctx = 0;
                }
            }
        }
    }

    if (st.last_bound_fn != nullptr) {
        *st.last_bound_fn = target_fn;
    }

    if (record_timing) {
        if (!ev0_) ev0_ = driver_->event_create();
        if (!ev1_) ev1_ = driver_->event_create();
        driver_->event_record(ev0_, stream_ptr);
    }

    int lrc = launch_triton_fn(target_fn, eff_dims, args, artifact.trailing_zero_pads, stream_handle);
    if (record_timing && ev1_) {
        driver_->event_record(ev1_, stream_ptr);
    }
    if (lrc != 0) {
        throw std::runtime_error(
            "cuLaunchKernel failed in TritonKernelRunner::launch_and_audit: " + driver_->error_name(lrc));
    }
    clone_pin.mark_launched();
    clone_pin.release();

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

double TritonKernelRunner::launch_naked_direct(TritonKernelArtifact& artifact,
                                               const LaunchDims& dims,
                                               const std::vector<PackedKernelArg>& args,
                                               bool record_timing,
                                               bool sync_after,
                                               uint64_t stream_handle) {
    if (!driver_) {
        driver_ = detail::shared_default_driver_port();
    }
    if (dims.grid_x == 0 || dims.grid_y == 0 || dims.grid_z == 0) {
        return 0.0;
    }
    if (artifact.fast_fn == 0) {
        throw std::runtime_error("TritonKernelRunner::launch_naked_direct: null fast_fn");
    }

    LaunchDims eff_dims = dims;
    if (eff_dims.block_x == 0) eff_dims.block_x = artifact.block_x;
    if (eff_dims.shared_mem_bytes == 0) eff_dims.shared_mem_bytes = artifact.smem_bytes;

    void* stream_ptr = reinterpret_cast<void*>(static_cast<uintptr_t>(stream_handle));
    if (record_timing) {
        if (!ev0_) ev0_ = driver_->event_create();
        if (!ev1_) ev1_ = driver_->event_create();
        driver_->event_record(ev0_, stream_ptr);
    }

    int lrc = launch_triton_fn(artifact.fast_fn, eff_dims, args, artifact.trailing_zero_pads, stream_handle);
    if (record_timing && ev1_) {
        driver_->event_record(ev1_, stream_ptr);
    }
    if (lrc != 0) {
        throw std::runtime_error(
            "cuLaunchKernel failed in launch_naked_direct: " + driver_->error_name(lrc));
    }

    double kernel_ms = 0.0;
    if (sync_after || record_timing) {
        const int sync_r = (stream_ptr != nullptr) ? driver_->synchronize_stream_rc(stream_ptr)
                                                   : driver_->synchronize_context();
        if (sync_r != 0) return -1.0;
        if (record_timing && ev0_ && ev1_) {
            kernel_ms = driver_->event_elapsed_ms(ev0_, ev1_);
        }
    }
    return kernel_ms;
}

uint64_t TritonKernelRunner::launch_async_guarded(TritonKernelArtifact& artifact,
                                                  VmmArena& arena,
                                                  const LaunchDims& dims,
                                                  const std::vector<PackedKernelArg>& args,
                                                  uint64_t cycle_budget,
                                                  uint64_t stream_handle) {
    if (!driver_) {
        driver_ = arena.driver_ptr() ? arena.driver_ptr() : detail::shared_default_driver_port();
    }
    if (dims.grid_x == 0 || dims.grid_y == 0 || dims.grid_z == 0) {
        return 0ULL;
    }
    if (!artifact.can_direct_cu_launch || !artifact.plan ||
        artifact.ctx_sym_dptr == 0 || artifact.fast_fn == 0) {
        throw std::runtime_error("TritonKernelRunner::launch_async_guarded: artifact not eligible for direct launch");
    }

    const size_t n_total = args.size() + artifact.trailing_zero_pads;
    std::vector<uint64_t> raw_bits(n_total, 0ULL);
    for (size_t i = 0; i < args.size(); ++i) {
        raw_bits[i] = args[i].bits;
    }

    void* stream_ptr = reinterpret_cast<void*>(static_cast<uintptr_t>(stream_handle));
    const bool capturing = (stream_ptr != nullptr && driver_->is_stream_capturing(stream_ptr));
    if (!capturing) {
        arena.unmap_drained_ro_rw_aliases();
    }

    auto reg_cache = arena.cached_sorted_regions_ptr();
    LaunchDims eff_dims = dims;
    if (eff_dims.block_x == 0) eff_dims.block_x = artifact.block_x;
    if (eff_dims.shared_mem_bytes == 0) eff_dims.shared_mem_bytes = artifact.smem_bytes;
    LaunchPolicy pol{cycle_budget, KG_DEFAULT_STRIDE_MASK};

    KernelGuardCtx host_ctx{};
    LaunchRegionsView reg_view{
        reg_cache->table.data(), reg_cache->table.size(),
        reg_cache->ref_base, reg_cache->ref_end};
    LaunchRequest req{
        raw_bits.empty() ? nullptr : raw_bits.data(), raw_bits.size(),
        eff_dims, pol, /*skip_ctx_if_unused=*/true};
    FastLaunchDecision decision = artifact.plan->prepare_launch_fast(reg_view, req, host_ctx);

    SessionHookPort* active_hook = hook_ ? hook_.get() : detail::shared_default_hook_port().get();
    auto st = artifact.resolve_stream_target(stream_handle, active_hook);
    StreamClonePinGuard clone_pin{};
    clone_pin.owner = &artifact;
    clone_pin.stream_h = stream_handle;
    clone_pin.capturing = capturing;
    clone_pin.drv = driver_.get();
    pin_clone_stream(&artifact, stream_handle, capturing, clone_pin.active);

    uint64_t target_fn = 0;
    uint64_t eff_sym = st.ctx_sym_dptr;
    uint64_t* eff_last_ctx = st.last_ctx_written;
    DispatchTier actual_tier = DispatchTier::Fast;
    select_stream_entry_and_sym(
        artifact, st, stream_handle,
        decision.tier == DispatchTier::Checked,
        decision.tier == DispatchTier::Watchdog,
        /*orig_fn_override=*/0,
        *driver_, active_hook, target_fn, eff_sym, eff_last_ctx, actual_tier);

    record_runner_dispatch(actual_tier, !decision.preconditions_satisfied,
                           &local_fast_, &local_wd_, &local_checked_, &local_misses_);

    uint64_t dctx = 0;
    if (decision.needs_ctx_upload) {
        dctx = arena.acquire_device_ctx_slot(stream_ptr);
        arena.upload_ctx(dctx, host_ctx, stream_ptr);
        driver_->write_u64_async(eff_sym, dctx, stream_ptr);
        if (eff_last_ctx) *eff_last_ctx = 0;
    }

    int lrc = launch_triton_fn(target_fn, eff_dims, args, artifact.trailing_zero_pads, stream_handle);
    if (lrc != 0) {
        if (dctx != 0) arena.release_ctx_slot_in_flight(1);
        throw std::runtime_error(
            "cuLaunchKernel failed in TritonKernelRunner::launch_async_guarded: " + driver_->error_name(lrc));
    }
    clone_pin.mark_launched();
    clone_pin.release();
    return dctx;
}

FaultReport TritonKernelRunner::audit_epoch_batch(VmmArena& arena,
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

DispatchTotals TritonKernelRunner::dispatch_stats() const {
    return DispatchTotals{
        local_fast_.load(std::memory_order_relaxed),
        local_wd_.load(std::memory_order_relaxed),
        local_checked_.load(std::memory_order_relaxed),
        local_misses_.load(std::memory_order_relaxed),
    };
}

void TritonKernelRunner::reset_dispatch_stats() {
    local_fast_.store(0, std::memory_order_relaxed);
    local_wd_.store(0, std::memory_order_relaxed);
    local_checked_.store(0, std::memory_order_relaxed);
    local_misses_.store(0, std::memory_order_relaxed);
}

} // namespace kernelguard
