#include "kernelguard/guard_ctx_pool.hpp"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <stdexcept>
#include <utility>

namespace kernelguard {

GuardCtxPool::GuardCtxPool(std::shared_ptr<CudaDriverPort> driver)
    : driver_(std::move(driver)) {}

GuardCtxPool::~GuardCtxPool() {
    try {
        std::lock_guard<std::mutex> lk(ctx_mu_);
        if (driver_) {
            for (auto& chunk : ctx_pool_chunks_) {
                if (chunk.dev_base != 0) {
                    driver_->mem_free(chunk.dev_base);
                    chunk.dev_base = 0;
                }
                if (chunk.host_staging != nullptr) {
                    driver_->host_free_pinned(chunk.host_staging);
                    chunk.host_staging = nullptr;
                }
            }
            ctx_pool_chunks_.clear();

            for (auto& rs : region_slots_) {
                if (rs.ready_event != 0) {
                    driver_->event_destroy(rs.ready_event);
                    rs.ready_event = 0;
                }
                if (rs.pinned_staging != nullptr) {
                    driver_->host_free_pinned(rs.pinned_staging);
                    rs.pinned_staging = nullptr;
                    rs.pinned_cap = 0;
                }
            }
            region_slots_.clear();

            pinned_ctx_to_region_slot_.clear();
            pinned_graph_epochs_.clear();
            pinned_graph_by_capture_.clear();
            pinned_graph_ctx_bufs_by_dctx_.clear();

            if (region_table_dev_base_ != 0) {
                driver_->mem_free(region_table_dev_base_);
                region_table_dev_base_ = 0;
            }
            for (uint64_t old_buf : retired_region_buffers_) {
                if (old_buf != 0) driver_->mem_free(old_buf);
            }
            retired_region_buffers_.clear();

            std::lock_guard<std::mutex> dl_lk(dl_mu_);
            if (pinned_dl_hdr_ != nullptr) {
                driver_->host_free_pinned(pinned_dl_hdr_);
                pinned_dl_hdr_ = nullptr;
            }
        }
    } catch (...) {
        // Never throw from destructor
    }
}

void GuardCtxPool::allocate_ctx_chunk_unlocked() {
    const size_t chunk_bytes = CTX_CHUNK_SLOTS * sizeof(KernelGuardCtx);
    uint64_t dev_base = driver_->mem_alloc(chunk_bytes);
    driver_->memset_d8(dev_base, 0, chunk_bytes, nullptr);
    CtxPoolChunk ch;
    ch.dev_base = dev_base;
    ch.host_staging = static_cast<KernelGuardCtx*>(driver_->host_alloc_pinned(chunk_bytes));
    if (ch.host_staging) {
        std::memset(ch.host_staging, 0, chunk_bytes);
    }
    ch.pinned_for_graph.assign(CTX_CHUNK_SLOTS, false);
    ch.header_dirty.assign(CTX_CHUNK_SLOTS, false);
    ch.host_staged_uploaded.assign(CTX_CHUNK_SLOTS, false);
    ch.host_valid.assign(CTX_CHUNK_SLOTS, false);
    ch.header_clean_on_dev.assign(CTX_CHUNK_SLOTS, false);
    ctx_pool_chunks_.push_back(std::move(ch));
}

void GuardCtxPool::ensure_init_unlocked() {
    if (initialized_) return;
    if (!driver_) {
        throw std::runtime_error("GuardCtxPool: null CudaDriverPort");
    }

    allocate_ctx_chunk_unlocked();
    allocate_ctx_chunk_unlocked(); // Prewarm 1024 ctx slots so large CUDA Graph captures avoid cuMemAlloc!
    {
        std::lock_guard<std::mutex> dl_lk(dl_mu_);
        if (pinned_dl_hdr_ == nullptr) {
            pinned_dl_hdr_ = static_cast<KernelGuardCtx*>(driver_->host_alloc_pinned(sizeof(KernelGuardCtx)));
            if (pinned_dl_hdr_) {
                std::memset(pinned_dl_hdr_, 0, sizeof(KernelGuardCtx));
            }
        }
    }

    region_table_capacity_ = KG_MAX_REGIONS;
    const size_t reg_bytes = NUM_REGION_SLOTS * region_table_capacity_ * sizeof(KGRegionDesc);
    region_table_dev_base_ = driver_->mem_alloc(reg_bytes);
    region_slots_.clear();
    region_slots_.resize(NUM_REGION_SLOTS);
    for (size_t i = 0; i < NUM_REGION_SLOTS; ++i) {
        region_slots_[i].dev_ptr = region_table_dev_base_ + i * region_table_capacity_ * sizeof(KGRegionDesc);
    }
    initialized_ = true;
}

void GuardCtxPool::init() {
    std::lock_guard<std::mutex> lk(ctx_mu_);
    ensure_init_unlocked();
}

uint64_t GuardCtxPool::acquire_ctx_slot(void* cuda_stream, bool force_graph_pin) {
    const bool is_capturing = (cuda_stream != nullptr && driver_ && driver_->is_stream_capturing(cuda_stream));
    const bool is_graph_ctx = is_capturing || force_graph_pin;
    std::lock_guard<std::mutex> lk(ctx_mu_);
    ensure_init_unlocked();

    size_t total_slots = ctx_pool_chunks_.size() * CTX_CHUNK_SLOTS;
    if (!is_capturing && ctx_in_flight_ >= total_slots && ctx_pool_chunks_.size() < MAX_CTX_CHUNKS) {
        allocate_ctx_chunk_unlocked();
        ctx_slot_cursor_ = total_slots;
        total_slots = ctx_pool_chunks_.size() * CTX_CHUNK_SLOTS;
    }

    // Stable slot-0 reuse on idle synchronous audited launches (keeps dctx stable across sync launches
    // so __kg_ctx_global writes can be elided while preserving dirty-slot advancement for unaudited callers).
    if (!is_graph_ctx && ctx_in_flight_ == 0 && !ctx_pool_chunks_.empty() &&
        !ctx_pool_chunks_[0].pinned_for_graph[0] && !ctx_pool_chunks_[0].header_dirty[0]) {
        ctx_slot_cursor_ = 1 % total_slots;
        ++ctx_in_flight_;
        return ctx_pool_chunks_[0].dev_base;
    }

    // Pass 1: prefer an unpinned slot whose device header [0..63] is known-clean (avoids stale faults in graphs!)
    for (size_t attempt = 0; attempt < total_slots; ++attempt) {
        size_t idx = (ctx_slot_cursor_ + attempt) % total_slots;
        size_t chunk_i = idx / CTX_CHUNK_SLOTS;
        size_t slot_i = idx % CTX_CHUNK_SLOTS;
        if (!ctx_pool_chunks_[chunk_i].pinned_for_graph[slot_i] &&
            !ctx_pool_chunks_[chunk_i].header_dirty[slot_i]) {
            ctx_slot_cursor_ = (idx + 1) % total_slots;
            if (force_graph_pin) {
                ctx_pool_chunks_[chunk_i].pinned_for_graph[slot_i] = true;
            } else {
                ++ctx_in_flight_;
            }
            return ctx_pool_chunks_[chunk_i].dev_base + slot_i * sizeof(KernelGuardCtx);
        }
    }

    // Pass 2: any unpinned slot (normal upload overwrites all 1280B; capturing upload zeroes [0..63] if dirty)
    for (size_t attempt = 0; attempt < total_slots; ++attempt) {
        size_t idx = (ctx_slot_cursor_ + attempt) % total_slots;
        size_t chunk_i = idx / CTX_CHUNK_SLOTS;
        size_t slot_i = idx % CTX_CHUNK_SLOTS;
        if (!ctx_pool_chunks_[chunk_i].pinned_for_graph[slot_i]) {
            ctx_slot_cursor_ = (idx + 1) % total_slots;
            if (force_graph_pin) {
                ctx_pool_chunks_[chunk_i].pinned_for_graph[slot_i] = true;
            } else {
                ++ctx_in_flight_;
            }
            return ctx_pool_chunks_[chunk_i].dev_base + slot_i * sizeof(KernelGuardCtx);
        }
    }

    if (!is_capturing && ctx_pool_chunks_.size() < MAX_CTX_CHUNKS) {
        allocate_ctx_chunk_unlocked();
        size_t chunk_i = ctx_pool_chunks_.size() - 1;
        ctx_slot_cursor_ = chunk_i * CTX_CHUNK_SLOTS + 1;
        if (force_graph_pin) {
            ctx_pool_chunks_[chunk_i].pinned_for_graph[0] = true;
        } else {
            ++ctx_in_flight_;
        }
        return ctx_pool_chunks_[chunk_i].dev_base;
    }

    throw std::runtime_error(
        is_capturing
            ? "GuardCtxPool: all prewarmed ctx pool slots are pinned by active CUDA Graphs (cannot cuMemAlloc during capture)"
            : "GuardCtxPool: all ctx pool slots are pinned by active CUDA Graphs");
}

void GuardCtxPool::release_graph_region_slot_ref_unlocked(size_t ridx) {
    if (ridx >= region_slots_.size()) return;
    auto& rs = region_slots_[ridx];
    if (rs.graph_pin_count > 0) --rs.graph_pin_count;
    if (rs.graph_pin_count == 0 && rs.pinned_for_graph) {
        uint64_t ep = rs.pinned_epoch;
        rs.pinned_for_graph = false;
        rs.in_use = false;
        rs.pinned_epoch = 0;
        rs.graph_host_buf.reset();
        auto eit = pinned_graph_epochs_.find(ep);
        if (eit != pinned_graph_epochs_.end() && eit->second.slot_idx == ridx) {
            pinned_graph_epochs_.erase(eit);
        }
        for (auto cit = pinned_graph_by_capture_.begin(); cit != pinned_graph_by_capture_.end();) {
            auto ceit = cit->second.find(ep);
            if (ceit != cit->second.end() && ceit->second.slot_idx == ridx) {
                cit->second.erase(ceit);
            }
            if (cit->second.empty()) {
                cit = pinned_graph_by_capture_.erase(cit);
            } else {
                ++cit;
            }
        }
    }
}

void GuardCtxPool::release_graph_ctx_slot(uint64_t dev_ctx_ptr) {
    if (dev_ctx_ptr == 0) return;
    std::lock_guard<std::mutex> lk(ctx_mu_);
    const uint64_t chunk_span = static_cast<uint64_t>(CTX_CHUNK_SLOTS) * sizeof(KernelGuardCtx);
    for (auto& ch : ctx_pool_chunks_) {
        if (dev_ctx_ptr >= ch.dev_base && dev_ctx_ptr < ch.dev_base + chunk_span) {
            size_t cslot = static_cast<size_t>((dev_ctx_ptr - ch.dev_base) / sizeof(KernelGuardCtx));
            if (cslot < ch.pinned_for_graph.size()) {
                ch.pinned_for_graph[cslot] = false;
                ch.header_dirty[cslot] = true;
                ch.host_valid[cslot] = false;
                ch.host_staged_uploaded[cslot] = false;
                ch.header_clean_on_dev[cslot] = false;
            }
            break;
        }
    }
    pinned_graph_ctx_bufs_by_dctx_.erase(dev_ctx_ptr);
    auto rit = pinned_ctx_to_region_slot_.find(dev_ctx_ptr);
    if (rit != pinned_ctx_to_region_slot_.end()) {
        size_t ridx = rit->second;
        pinned_ctx_to_region_slot_.erase(rit);
        release_graph_region_slot_ref_unlocked(ridx);
    }
}

size_t GuardCtxPool::pinned_graph_ctx_slot_count() const {
    std::lock_guard<std::mutex> lk(ctx_mu_);
    size_t n = 0;
    for (const auto& ch : ctx_pool_chunks_) {
        for (bool p : ch.pinned_for_graph) {
            if (p) ++n;
        }
    }
    return n;
}

size_t GuardCtxPool::pinned_graph_region_slot_count() const {
    std::lock_guard<std::mutex> lk(ctx_mu_);
    size_t n = 0;
    for (const auto& rs : region_slots_) {
        if (rs.pinned_for_graph) ++n;
    }
    return n;
}

void GuardCtxPool::mark_ctx_slot_audited(uint64_t dev_ctx_ptr, bool had_fault, bool header_modified) {
    if (dev_ctx_ptr == 0) return;
    bool need_zero_device = false;
    size_t zero_chunk_idx = 0;
    size_t zero_slot_idx = 0;
    {
        std::lock_guard<std::mutex> lk(ctx_mu_);
        const uint64_t chunk_span = static_cast<uint64_t>(CTX_CHUNK_SLOTS) * sizeof(KernelGuardCtx);
        for (size_t ci = 0; ci < ctx_pool_chunks_.size(); ++ci) {
            auto& ch = ctx_pool_chunks_[ci];
            if (dev_ctx_ptr >= ch.dev_base && dev_ctx_ptr < ch.dev_base + chunk_span) {
                size_t cslot = static_cast<size_t>((dev_ctx_ptr - ch.dev_base) / sizeof(KernelGuardCtx));
                if (cslot < ch.header_dirty.size()) {
                    if (had_fault) {
                        ch.header_clean_on_dev[cslot] = false;
                        ch.host_valid[cslot] = false;
                        ch.host_staged_uploaded[cslot] = false;
                        if (!ch.pinned_for_graph[cslot]) {
                            // Keep header_dirty=true until device header sanitization finishes so no
                            // concurrent thread/stream can race a reuse against the memset_d8 below.
                            ch.header_dirty[cslot] = true;
                            need_zero_device = true;
                            zero_chunk_idx = ci;
                            zero_slot_idx = cslot;
                        }
                    } else {
                        ch.header_dirty[cslot] = false;
                        if (!ch.pinned_for_graph[cslot]) {
                            ch.host_valid[cslot] = ch.host_staged_uploaded[cslot];
                            ch.header_clean_on_dev[cslot] = !header_modified;
                        } else {
                            ch.header_clean_on_dev[cslot] = false;
                            ch.host_valid[cslot] = false;
                        }
                    }
                }
                break;
            }
        }
    }
    if (need_zero_device && driver_) {
        // Sanitize faulted unpinned slot header [0..63] and synchronize on the cold fault path
        // so subsequent CUDA Graph captures or non-default streams never observe stale fault bits.
        driver_->memset_d8(dev_ctx_ptr, 0, 64, nullptr);
        driver_->synchronize_stream(nullptr);
        std::lock_guard<std::mutex> lk(ctx_mu_);
        if (zero_chunk_idx < ctx_pool_chunks_.size() &&
            zero_slot_idx < ctx_pool_chunks_[zero_chunk_idx].header_dirty.size() &&
            !ctx_pool_chunks_[zero_chunk_idx].pinned_for_graph[zero_slot_idx]) {
            ctx_pool_chunks_[zero_chunk_idx].header_dirty[zero_slot_idx] = false;
        }
    }
}

void GuardCtxPool::invalidate_ctx_slot_cache(uint64_t dev_ctx_ptr) {
    if (dev_ctx_ptr == 0) return;
    std::lock_guard<std::mutex> lk(ctx_mu_);
    const uint64_t chunk_span = static_cast<uint64_t>(CTX_CHUNK_SLOTS) * sizeof(KernelGuardCtx);
    for (auto& ch : ctx_pool_chunks_) {
        if (dev_ctx_ptr >= ch.dev_base && dev_ctx_ptr < ch.dev_base + chunk_span) {
            size_t cslot = static_cast<size_t>((dev_ctx_ptr - ch.dev_base) / sizeof(KernelGuardCtx));
            if (cslot < ch.host_valid.size()) {
                ch.host_valid[cslot] = false;
                ch.host_staged_uploaded[cslot] = false;
                ch.header_clean_on_dev[cslot] = false;
            }
            break;
        }
    }
}

void GuardCtxPool::release_ctx_slot_in_flight(size_t count) {
    if (count == 0) return;
    std::lock_guard<std::mutex> lk(ctx_mu_);
    ctx_in_flight_ = (count >= ctx_in_flight_) ? 0 : (ctx_in_flight_ - count);
    if (ctx_in_flight_ == 0) {
        for (auto& rs : region_slots_) {
            if (!rs.pinned_for_graph) rs.in_flight_ctxs = 0;
        }
    }
}

void GuardCtxPool::reset_ctx_pool_in_flight() {
    std::lock_guard<std::mutex> lk(ctx_mu_);
    ctx_in_flight_ = 0;
    for (auto& rs : region_slots_) {
        if (!rs.pinned_for_graph) rs.in_flight_ctxs = 0;
    }
}

void GuardCtxPool::upload_ctx(uint64_t dev_ctx_ptr,
                              const KernelGuardCtx& host_ctx,
                              const SortedRegionTable& sorted_regions,
                              void* cuda_stream,
                              bool force_graph_pin) {
    const bool is_capturing = (cuda_stream != nullptr && driver_ && driver_->is_stream_capturing(cuda_stream));
    const bool is_graph_ctx = is_capturing || force_graph_pin;
    const uint64_t cap_id = is_capturing ? driver_->stream_capture_id(cuda_stream) : 0ULL;
    const uint64_t regions_epoch = sorted_regions.epoch;
    const auto& table = sorted_regions.table;

    KernelGuardCtx patched = host_ctx;
    const KernelGuardCtx* staged_ctx_ptr = nullptr;
    bool slot_was_dirty = false;
    enum class UploadAction { Full1280, Header64Only, SkipAll };
    UploadAction upload_action = UploadAction::Full1280;

    {
        std::lock_guard<std::mutex> lk(ctx_mu_);
        ensure_init_unlocked();

        auto bind_ctx_to_graph_region_slot = [&](size_t ridx) {
            if (ridx >= region_slots_.size()) return;
            auto it = pinned_ctx_to_region_slot_.find(dev_ctx_ptr);
            if (it != pinned_ctx_to_region_slot_.end()) {
                if (it->second == ridx) return;
                size_t old_idx = it->second;
                it->second = ridx;
                region_slots_[ridx].graph_pin_count++;
                release_graph_region_slot_ref_unlocked(old_idx);
            } else {
                pinned_ctx_to_region_slot_[dev_ctx_ptr] = ridx;
                region_slots_[ridx].graph_pin_count++;
            }
        };

        if (patched.regions_dptr == 0) {
            bool graph_epoch_reused = false;
            if (is_graph_ctx) {
                if (is_capturing && cap_id != 0) {
                    auto cit = pinned_graph_by_capture_.find(cap_id);
                    if (cit != pinned_graph_by_capture_.end()) {
                        auto eit = cit->second.find(regions_epoch);
                        if (eit != cit->second.end() &&
                            eit->second.slot_idx < region_slots_.size() &&
                            region_slots_[eit->second.slot_idx].pinned_for_graph &&
                            region_slots_[eit->second.slot_idx].pinned_epoch == regions_epoch) {
                            patched.regions_dptr = eit->second.dev_ptr;
                            patched.num_regions = eit->second.num_regions;
                            bind_ctx_to_graph_region_slot(eit->second.slot_idx);
                            graph_epoch_reused = true;
                        }
                    }
                } else if (!is_capturing) {
                    auto git = pinned_graph_epochs_.find(regions_epoch);
                    if (git != pinned_graph_epochs_.end() &&
                        git->second.slot_idx < region_slots_.size() &&
                        region_slots_[git->second.slot_idx].pinned_for_graph &&
                        region_slots_[git->second.slot_idx].pinned_epoch == regions_epoch) {
                        patched.regions_dptr = git->second.dev_ptr;
                        patched.num_regions = git->second.num_regions;
                        bind_ctx_to_graph_region_slot(git->second.slot_idx);
                        graph_epoch_reused = true;
                    }
                }
            }

            const bool need_new_upload =
                !graph_epoch_reused &&
                (is_graph_ctx || (uploaded_regions_epoch_ != regions_epoch) || (current_regions_dptr_ == 0));
            if (need_new_upload) {
                if (table.size() > region_table_capacity_) {
                    if (is_capturing) {
                        throw std::runtime_error(
                            "GuardCtxPool: region table capacity exceeded during CUDA Graph capture (cannot cuMemAlloc)");
                    }
                    size_t new_cap = region_table_capacity_;
                    while (new_cap < table.size()) new_cap *= 2;
                    uint64_t new_buf = driver_->mem_alloc(NUM_REGION_SLOTS * new_cap * sizeof(KGRegionDesc));
                    if (region_table_dev_base_ != 0) {
                        retired_region_buffers_.push_back(region_table_dev_base_);
                    }
                    region_table_dev_base_ = new_buf;
                    region_table_capacity_ = new_cap;
                    for (size_t i = 0; i < region_slots_.size(); ++i) {
                        if (region_slots_[i].pinned_for_graph) {
                            // Keep old pinned device pointer intact inside retired_region_buffers_!
                            continue;
                        }
                        if (region_slots_[i].ready_event != 0) {
                            driver_->event_destroy(region_slots_[i].ready_event);
                            region_slots_[i].ready_event = 0;
                        }
                        region_slots_[i].dev_ptr =
                            region_table_dev_base_ + i * region_table_capacity_ * sizeof(KGRegionDesc);
                        region_slots_[i].last_upload_stream = 0;
                        region_slots_[i].in_use = false;
                        region_slots_[i].in_flight_ctxs = 0;
                    }
                    region_slot_cursor_ = 0;
                }

                if (is_graph_ctx) {
                    // Dedicated CUDA Graph region-table slot allocation (both stream-capture and explicit cuGraphAddKernelNode):
                    // 1) Strictly allocate ONLY from dedicated graph slots [NUM_NORMAL_REGION_SLOTS .. NUM_REGION_SLOTS)
                    //    so normal launches [0 .. NUM_NORMAL_REGION_SLOTS) can NEVER be starved by CUDA Graphs!
                    // 2) If all dedicated graph slots are occupied, reuse an existing pinned_graph_epochs_[epoch] slot.
                    size_t chosen = region_slots_.size();
                    for (size_t idx = NUM_NORMAL_REGION_SLOTS; idx < region_slots_.size(); ++idx) {
                        if (!region_slots_[idx].pinned_for_graph && !region_slots_[idx].in_use) {
                            chosen = idx;
                            break;
                        }
                    }
                    if (chosen == region_slots_.size()) {
                        auto git = pinned_graph_epochs_.find(regions_epoch);
                        if (git != pinned_graph_epochs_.end() &&
                            git->second.slot_idx < region_slots_.size() &&
                            region_slots_[git->second.slot_idx].pinned_for_graph) {
                            const bool first_in_graph =
                                is_capturing && ((cap_id == 0) || git->second.captured_graph_ids.insert(cap_id).second);
                            if (first_in_graph && git->second.host_buf && !git->second.host_buf->empty()) {
                                driver_->memcpy_htod(
                                    git->second.dev_ptr,
                                    git->second.host_buf->data(),
                                    git->second.host_buf->size() * sizeof(KGRegionDesc),
                                    cuda_stream);
                            }
                            patched.regions_dptr = git->second.dev_ptr;
                            patched.num_regions = git->second.num_regions;
                            bind_ctx_to_graph_region_slot(git->second.slot_idx);
                            if (is_capturing && cap_id != 0) {
                                pinned_graph_by_capture_[cap_id][regions_epoch] = git->second;
                            }
                        } else {
                            throw std::runtime_error(
                                "GuardCtxPool: all graph region-table slots are pinned by active CUDA Graphs");
                        }
                    } else {
                        auto& slot = region_slots_[chosen];
                        uint64_t target_dptr = slot.dev_ptr;
                        const uint32_t n_regs = static_cast<uint32_t>(table.size());
                        slot.pinned_for_graph = true;
                        slot.in_use = true;
                        slot.pinned_epoch = regions_epoch;
                        slot.graph_host_buf = std::make_unique<std::vector<KGRegionDesc>>(table);
                        if (!slot.graph_host_buf->empty()) {
                            driver_->memcpy_htod(
                                target_dptr,
                                slot.graph_host_buf->data(),
                                slot.graph_host_buf->size() * sizeof(KGRegionDesc),
                                cuda_stream);
                        }
                        PinnedGraphEpoch pge;
                        pge.slot_idx = chosen;
                        pge.dev_ptr = target_dptr;
                        pge.num_regions = n_regs;
                        pge.host_buf = slot.graph_host_buf.get();
                        if (is_capturing && cap_id != 0) {
                            pge.captured_graph_ids.insert(cap_id);
                            pinned_graph_by_capture_[cap_id][regions_epoch] = pge;
                        }
                        if (pinned_graph_epochs_.find(regions_epoch) == pinned_graph_epochs_.end()) {
                            pinned_graph_epochs_[regions_epoch] = pge;
                        }
                        bind_ctx_to_graph_region_slot(chosen);
                        patched.regions_dptr = target_dptr;
                        patched.num_regions = n_regs;
                    }
                } else {
                    // Non-capturing launch: use ONLY normal region slots [0 .. NUM_NORMAL_REGION_SLOTS)
                    // with event-tracked reuse so dedicated graph slots stay virgin for CUDA Graph capture!
                    const size_t normal_n = std::min(NUM_NORMAL_REGION_SLOTS, region_slots_.size());
                    size_t chosen = normal_n;
                    size_t oldest_unpinned = normal_n;
                    for (size_t step = 0; step < normal_n; ++step) {
                        size_t idx = (region_slot_cursor_ + step) % normal_n;
                        auto& rs = region_slots_[idx];
                        if (rs.pinned_for_graph) continue;
                        if (oldest_unpinned == normal_n) oldest_unpinned = idx;
                        if (!rs.in_use) {
                            chosen = idx;
                            break;
                        }
                        if (rs.in_flight_ctxs == 0 &&
                            (rs.ready_event == 0 || driver_->event_query_ready(rs.ready_event))) {
                            chosen = idx;
                            break;
                        }
                    }
                    if (chosen == normal_n) {
                        if (oldest_unpinned == normal_n) {
                            throw std::runtime_error(
                                "GuardCtxPool: all normal region-table slots are pinned by captured CUDA Graphs");
                        }
                        chosen = oldest_unpinned;
                        auto& rs = region_slots_[chosen];
                        if (rs.ready_event != 0) {
                            driver_->event_synchronize(rs.ready_event);
                        }
                        if (rs.in_flight_ctxs > 0) {
                            driver_->synchronize_context();
                            for (size_t i = 0; i < normal_n; ++i) {
                                if (!region_slots_[i].pinned_for_graph) {
                                    region_slots_[i].in_flight_ctxs = 0;
                                    region_slots_[i].in_use = false;
                                }
                            }
                        }
                    }
                    region_slot_cursor_ = (chosen + 1) % normal_n;

                    auto& slot = region_slots_[chosen];
                    uint64_t target_dptr = slot.dev_ptr;
                    const uint32_t n_regs = static_cast<uint32_t>(table.size());
                    if (!table.empty()) {
                        if (slot.pinned_cap < table.size()) {
                            if (slot.pinned_staging) {
                                driver_->host_free_pinned(slot.pinned_staging);
                                slot.pinned_staging = nullptr;
                                slot.pinned_cap = 0;
                            }
                            size_t alloc_cap = std::max<size_t>(table.size(), 64);
                            slot.pinned_staging = static_cast<KGRegionDesc*>(
                                driver_->host_alloc_pinned(alloc_cap * sizeof(KGRegionDesc)));
                            slot.pinned_cap = slot.pinned_staging ? alloc_cap : 0;
                        }
                        const size_t copy_bytes = table.size() * sizeof(KGRegionDesc);
                        if (slot.pinned_staging) {
                            std::memcpy(slot.pinned_staging, table.data(), copy_bytes);
                            driver_->memcpy_htod_async(target_dptr, slot.pinned_staging, copy_bytes, cuda_stream);
                        } else {
                            driver_->memcpy_htod(target_dptr, table.data(), copy_bytes, cuda_stream);
                        }
                    }
                    if (slot.ready_event == 0) {
                        slot.ready_event = driver_->event_create();
                    }
                    driver_->event_record(slot.ready_event, cuda_stream);
                    slot.last_upload_stream = reinterpret_cast<uint64_t>(cuda_stream);
                    slot.in_use = true;
                    slot.in_flight_ctxs = 1;
                    current_region_slot_idx_ = chosen;
                    current_regions_dptr_ = target_dptr;
                    uploaded_regions_epoch_ = regions_epoch;
                    uploaded_num_regions_ = n_regs;
                    patched.regions_dptr = current_regions_dptr_;
                    patched.num_regions = uploaded_num_regions_;
                }
            } else if (!graph_epoch_reused) {
                const uint64_t cur_skey = reinterpret_cast<uint64_t>(cuda_stream);
                if (current_region_slot_idx_ < region_slots_.size()) {
                    auto& cur_slot = region_slots_[current_region_slot_idx_];
                    if (!cur_slot.pinned_for_graph) {
                        // Cross-stream visibility ordering: if Stream B reuses a region table whose
                        // async HtoD was enqueued on Stream A, establish a GPU-side dependency first!
                        if (cur_slot.ready_event != 0 && cur_skey != cur_slot.last_upload_stream) {
                            driver_->stream_wait_event(cuda_stream, cur_slot.ready_event);
                        }
                        cur_slot.in_flight_ctxs++;
                    }
                }
                patched.regions_dptr = current_regions_dptr_;
                patched.num_regions = uploaded_num_regions_;
            }
        }

        const bool patched_hdr_zero =
            (effective_fault_bitmap(patched) == 0u && patched.fault_count == 0u &&
             patched.first_fault_addr == 0ULL && patched.first_fault_pc_id == 0u &&
             patched.abort_flag == 0u && patched.grid_start_gtimer == 0ULL);
        const uint64_t chunk_span = static_cast<uint64_t>(CTX_CHUNK_SLOTS) * sizeof(KernelGuardCtx);
        for (auto& ch : ctx_pool_chunks_) {
            if (dev_ctx_ptr >= ch.dev_base && dev_ctx_ptr < ch.dev_base + chunk_span) {
                size_t cslot = static_cast<size_t>((dev_ctx_ptr - ch.dev_base) / sizeof(KernelGuardCtx));
                if (cslot < CTX_CHUNK_SLOTS) {
                    if (is_graph_ctx) {
                        slot_was_dirty = ch.header_dirty[cslot];
                        ch.pinned_for_graph[cslot] = true;
                        ch.header_dirty[cslot] = false;
                        ch.host_valid[cslot] = false;
                        ch.host_staged_uploaded[cslot] = false;
                        ch.header_clean_on_dev[cslot] = false;
                        if (is_capturing) {
                            auto pinned_ctx = std::make_unique<KernelGuardCtx>(patched);
                            staged_ctx_ptr = pinned_ctx.get();
                            pinned_graph_ctx_bufs_by_dctx_[dev_ctx_ptr] = std::move(pinned_ctx);
                        }
                    } else {
                        const bool ro_match =
                            patched_hdr_zero &&
                            (ch.host_staging != nullptr) &&
                            ch.host_valid[cslot] &&
                            !ch.header_dirty[cslot] &&
                            (std::memcmp(reinterpret_cast<const uint8_t*>(&ch.host_staging[cslot]) + 64ULL,
                                         reinterpret_cast<const uint8_t*>(&patched) + 64ULL,
                                         sizeof(KernelGuardCtx) - 64ULL) == 0);
                        if (ro_match && ch.header_clean_on_dev[cslot]) {
                            // Device slot [0..63] is proven zero and [64..1279] is byte-identical!
                            upload_action = UploadAction::SkipAll;
                            staged_ctx_ptr = &ch.host_staging[cslot];
                            ch.header_dirty[cslot] = true;
                            ch.header_clean_on_dev[cslot] = false;
                        } else if (ro_match) {
                            // [64..1279] is byte-identical; only reset 64B header on stream (e.g. grid_start_gtimer)
                            std::memset(&ch.host_staging[cslot], 0, 64ULL);
                            upload_action = UploadAction::Header64Only;
                            staged_ctx_ptr = &ch.host_staging[cslot];
                            ch.header_dirty[cslot] = true;
                            ch.header_clean_on_dev[cslot] = false;
                        } else {
                            ch.header_dirty[cslot] = true;
                            ch.header_clean_on_dev[cslot] = false;
                            ch.host_valid[cslot] = false;
                            if (ch.host_staging != nullptr) {
                                ch.host_staging[cslot] = patched;
                                staged_ctx_ptr = &ch.host_staging[cslot];
                                ch.host_staged_uploaded[cslot] = true;
                            } else {
                                ch.host_staged_uploaded[cslot] = false;
                            }
                        }
                    }
                }
                break;
            }
        }
        if (is_capturing && staged_ctx_ptr == nullptr) {
            auto pinned_ctx = std::make_unique<KernelGuardCtx>(patched);
            staged_ctx_ptr = pinned_ctx.get();
            pinned_graph_ctx_bufs_by_dctx_[dev_ctx_ptr] = std::move(pinned_ctx);
        }
    }

    const KernelGuardCtx* src_ptr = staged_ctx_ptr ? staged_ctx_ptr : &patched;
    if (is_capturing) {
        // Stream-capture safe: if the slot was somehow dirtied by an earlier unaudited launch, zero all 64B header;
        // otherwise preserve sticky fault header across replays and only reset 8B grid_start_gtimer!
        if (slot_was_dirty) {
            driver_->memset_d8(dev_ctx_ptr, 0, 64, cuda_stream);
        } else {
            driver_->memset_d8(dev_ctx_ptr + ctx_off::GRID_START_GTIMER, 0, 8, cuda_stream);
        }
        driver_->memcpy_htod(
            dev_ctx_ptr + 64ULL,
            reinterpret_cast<const uint8_t*>(src_ptr) + 64ULL,
            sizeof(KernelGuardCtx) - 64ULL,
            cuda_stream);
    } else if (force_graph_pin) {
        // Explicit cuGraphAddKernelNode (non-capturing): write complete clean 1280B ctx immediately!
        driver_->memcpy_htod(dev_ctx_ptr, &patched, sizeof(KernelGuardCtx), cuda_stream);
    } else if (upload_action == UploadAction::SkipAll) {
        // Elided: slot [0..1279] on device is already identical & clean!
    } else if (upload_action == UploadAction::Header64Only && staged_ctx_ptr != nullptr) {
        driver_->memcpy_htod_async(dev_ctx_ptr, src_ptr, 64ULL, cuda_stream);
    } else if (staged_ctx_ptr != nullptr) {
        driver_->memcpy_htod_async(dev_ctx_ptr, src_ptr, sizeof(KernelGuardCtx), cuda_stream);
    } else {
        driver_->memcpy_htod(dev_ctx_ptr, src_ptr, sizeof(KernelGuardCtx), cuda_stream);
    }
}

void GuardCtxPool::download_ctx_header(uint64_t dev_ctx_ptr, KernelGuardCtx& host_ctx, void* cuda_stream) {
    init();
    bool used_pinned = false;
    if (cuda_stream != nullptr) {
        std::lock_guard<std::mutex> dl_lk(dl_mu_);
        if (pinned_dl_hdr_ != nullptr) {
            driver_->memcpy_dtoh_async(pinned_dl_hdr_, dev_ctx_ptr, 64, cuda_stream);
            driver_->synchronize_stream(cuda_stream);
            std::memcpy(&host_ctx, pinned_dl_hdr_, 64);
            used_pinned = true;
        }
    }
    if (!used_pinned) {
        driver_->memcpy_dtoh(&host_ctx, dev_ctx_ptr, 64, cuda_stream);
        if (cuda_stream != nullptr) {
            driver_->synchronize_stream(cuda_stream);
        }
    }

    host_ctx.fault_bitmap = effective_fault_bitmap(host_ctx);
    if (host_ctx.fault_bitmap != 0u && host_ctx.fault_count == 0u) {
        host_ctx.fault_count = 1u;
    }
    const bool had_fault =
        (host_ctx.fault_bitmap != 0u || host_ctx.abort_flag != 0u || host_ctx.fault_count != 0u);
    const bool header_modified =
        had_fault || (host_ctx.grid_start_gtimer != 0ULL) ||
        (host_ctx.first_fault_addr != 0ULL) || (host_ctx.first_fault_pc_id != 0u);
    mark_ctx_slot_audited(dev_ctx_ptr, had_fault, header_modified);

    {
        std::lock_guard<std::mutex> lk(ctx_mu_);
        bool is_pinned_graph_slot = false;
        const uint64_t chunk_span = static_cast<uint64_t>(CTX_CHUNK_SLOTS) * sizeof(KernelGuardCtx);
        for (const auto& ch : ctx_pool_chunks_) {
            if (dev_ctx_ptr >= ch.dev_base && dev_ctx_ptr < ch.dev_base + chunk_span) {
                size_t cslot = static_cast<size_t>((dev_ctx_ptr - ch.dev_base) / sizeof(KernelGuardCtx));
                if (cslot < ch.pinned_for_graph.size() && ch.pinned_for_graph[cslot]) {
                    is_pinned_graph_slot = true;
                }
                break;
            }
        }
        if (!is_pinned_graph_slot && ctx_in_flight_ > 0) --ctx_in_flight_;
        if (ctx_in_flight_ == 0) {
            for (auto& rs : region_slots_) {
                if (!rs.pinned_for_graph) rs.in_flight_ctxs = 0;
            }
        }
    }
}

FaultReport GuardCtxPool::audit_batch(const std::vector<uint64_t>& dctx_slots, void* cuda_stream) {
    auto t0 = std::chrono::steady_clock::now();
    init();

    std::vector<uint64_t> active;
    active.reserve(dctx_slots.size());
    for (uint64_t dctx : dctx_slots) {
        if (dctx != 0) {
            active.push_back(dctx);
        }
    }

    KernelGuardCtx agg{};
    std::memset(&agg, 0, sizeof(agg));
    int sync_rc = 0;

    auto process_header = [&](uint64_t dctx, KernelGuardCtx& hdr) {
        hdr.fault_bitmap = effective_fault_bitmap(hdr);
        if (hdr.fault_bitmap != 0u && hdr.fault_count == 0u) {
            hdr.fault_count = 1u;
        }
        const bool had_fault =
            (hdr.fault_bitmap != 0u || hdr.abort_flag != 0u || hdr.fault_count != 0u);
        const bool hdr_mod =
            had_fault || (hdr.grid_start_gtimer != 0ULL) ||
            (hdr.first_fault_addr != 0ULL) || (hdr.first_fault_pc_id != 0u);
        mark_ctx_slot_audited(dctx, had_fault, hdr_mod);
        if (hdr.fault_bitmap != 0u) {
            if (agg.fault_bitmap == 0u) {
                agg.first_fault_addr = hdr.first_fault_addr;
                agg.first_fault_pc_id = hdr.first_fault_pc_id;
            }
            agg.fault_bitmap |= hdr.fault_bitmap;
            agg.fault_count += hdr.fault_count;
            agg.abort_flag |= hdr.abort_flag;
        } else if (hdr.abort_flag != 0u || hdr.fault_count != 0u) {
            agg.fault_count += hdr.fault_count;
            agg.abort_flag |= hdr.abort_flag;
        }
    };

    if (active.empty()) {
        sync_rc = driver_->synchronize_stream_rc(cuda_stream);
    } else {
        static constexpr size_t MAX_PINNED_BATCH_HDRS = sizeof(KernelGuardCtx) / 64ULL;
        struct RawHdr64 {
            uint8_t bytes[64];
        };

        bool used_pipelined = false;
        std::vector<RawHdr64> staged_hdrs;

        if (active.size() <= MAX_PINNED_BATCH_HDRS) {
            std::lock_guard<std::mutex> dl_lk(dl_mu_);
            if (pinned_dl_hdr_ != nullptr) {
                used_pipelined = true;
                uint8_t* dst_base = reinterpret_cast<uint8_t*>(pinned_dl_hdr_);
                bool enqueue_ok = true;
                try {
                    for (size_t i = 0; i < active.size(); ++i) {
                        driver_->memcpy_dtoh_async(dst_base + i * 64ULL, active[i], 64ULL, cuda_stream);
                    }
                } catch (...) {
                    enqueue_ok = false;
                }
                sync_rc = driver_->synchronize_stream_rc(cuda_stream);
                if (!enqueue_ok && sync_rc == 0) {
                    sync_rc = -1;
                }
                if (sync_rc == 0) {
                    staged_hdrs.resize(active.size());
                    for (size_t i = 0; i < active.size(); ++i) {
                        std::memcpy(staged_hdrs[i].bytes, dst_base + i * 64ULL, 64ULL);
                    }
                }
            }
        }

        if (used_pipelined) {
            if (sync_rc == 0) {
                for (size_t i = 0; i < active.size(); ++i) {
                    KernelGuardCtx hdr{};
                    std::memset(&hdr, 0, sizeof(hdr));
                    std::memcpy(&hdr, staged_hdrs[i].bytes, 64ULL);
                    process_header(active[i], hdr);
                }
            }
        } else {
            sync_rc = driver_->synchronize_stream_rc(cuda_stream);
            if (sync_rc == 0) {
                for (uint64_t dctx : active) {
                    KernelGuardCtx hdr{};
                    std::memset(&hdr, 0, sizeof(hdr));
                    try {
                        driver_->memcpy_dtoh(&hdr, dctx, 64ULL, nullptr);
                    } catch (...) {
                        sync_rc = -1;
                        break;
                    }
                    process_header(dctx, hdr);
                }
            }
        }

        size_t unpinned_count = 0;
        {
            std::lock_guard<std::mutex> lk(ctx_mu_);
            const uint64_t chunk_span = static_cast<uint64_t>(CTX_CHUNK_SLOTS) * sizeof(KernelGuardCtx);
            for (uint64_t dctx : active) {
                bool is_pinned = false;
                for (const auto& ch : ctx_pool_chunks_) {
                    if (dctx >= ch.dev_base && dctx < ch.dev_base + chunk_span) {
                        size_t cslot = static_cast<size_t>((dctx - ch.dev_base) / sizeof(KernelGuardCtx));
                        if (cslot < ch.pinned_for_graph.size() && ch.pinned_for_graph[cslot]) {
                            is_pinned = true;
                        }
                        break;
                    }
                }
                if (!is_pinned) ++unpinned_count;
            }
            if (unpinned_count > 0) {
                ctx_in_flight_ = (unpinned_count >= ctx_in_flight_) ? 0 : (ctx_in_flight_ - unpinned_count);
                if (ctx_in_flight_ == 0) {
                    for (auto& rs : region_slots_) {
                        if (!rs.pinned_for_graph) rs.in_flight_ctxs = 0;
                    }
                }
            }
        }
    }

    double audit_us = std::chrono::duration<double, std::micro>(
                          std::chrono::steady_clock::now() - t0)
                          .count();
    return decode_fault_report(agg, sync_rc == 0, audit_us);
}

} // namespace kernelguard
