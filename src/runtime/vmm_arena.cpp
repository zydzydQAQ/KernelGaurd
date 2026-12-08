#include "kernelguard/vmm_arena.hpp"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <stdexcept>
#include <thread>
#include <utility>

namespace kernelguard {

namespace {

constexpr size_t SLAB_REDZONE_BYTES = 4096ULL;
constexpr size_t SLAB_ALIGN_BYTES   = 512ULL;

size_t align_up(size_t val, size_t gran) {
    if (val == 0) return gran;
    return ((val + gran - 1) / gran) * gran;
}

} // namespace

VmmArena::VmmArena(int device_ordinal,
                   bool enable_handle_caching,
                   std::shared_ptr<CudaDriverPort> driver)
    : driver_(driver ? std::move(driver) : create_default_cuda_driver_port(false)),
      device_ordinal_(device_ordinal),
      enable_handle_caching_(enable_handle_caching) {}

VmmArena::~VmmArena() {
    try {
        free_all_allocations();
        std::lock_guard<std::mutex> lk(mu_);
        for (uint64_t h : cached_handles_) {
            driver_->mem_release_granule(h);
        }
        cached_handles_.clear();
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
        if (pinned_dl_hdr_ != nullptr) {
            driver_->host_free_pinned(pinned_dl_hdr_);
            pinned_dl_hdr_ = nullptr;
        }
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
    } catch (...) {
        // Never throw from destructor
    }
}

void VmmArena::ensure_init() {
    if (!initialized_) init();
}

void VmmArena::allocate_ctx_chunk_unlocked() {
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

void VmmArena::init() {
    std::lock_guard<std::mutex> lk(mu_);
    if (initialized_) return;

    driver_->init_device(device_ordinal_, cu_device_, granularity_);
    allocate_ctx_chunk_unlocked();
    allocate_ctx_chunk_unlocked(); // Prewarm 1024 ctx slots so large CUDA Graph captures avoid cuMemAlloc!
    pinned_dl_hdr_ = static_cast<KernelGuardCtx*>(driver_->host_alloc_pinned(sizeof(KernelGuardCtx)));
    if (pinned_dl_hdr_) {
        std::memset(pinned_dl_hdr_, 0, sizeof(KernelGuardCtx));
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

void VmmArena::evict_one_tier2_block_unlocked(bool release_to_driver) {
    if (cached_tier2_blocks_.empty()) return;
    CachedTier2Block blk = std::move(cached_tier2_blocks_.front());
    cached_tier2_blocks_.erase(cached_tier2_blocks_.begin());
    if (cached_tier2_bytes_ >= blk.mapped_bytes) {
        cached_tier2_bytes_ -= blk.mapped_bytes;
    } else {
        cached_tier2_bytes_ = 0;
    }
    if (blk.data_ptr != 0 && blk.mapped_bytes > 0) {
        driver_->mem_unmap(blk.data_ptr, blk.mapped_bytes);
    }
    for (uint64_t h : blk.handles) {
        if (release_to_driver) {
            driver_->mem_release_granule(h);
        } else {
            release_granule_handle(h);
        }
    }
    if (blk.va_base != 0 && blk.reserved_bytes > 0) {
        driver_->mem_address_free(blk.va_base, blk.reserved_bytes);
    }
}

void VmmArena::lock_cached_tier2_blocks_noaccess() {
    std::lock_guard<std::mutex> lk(mu_);
    for (auto& blk : cached_tier2_blocks_) {
        if (blk.hw_perms != KG_PERM_NONE && blk.data_ptr != 0 && blk.mapped_bytes > 0) {
            driver_->mem_set_access(cu_device_, blk.data_ptr, blk.mapped_bytes, KG_PERM_NONE);
            blk.hw_perms = KG_PERM_NONE;
        }
    }
}

void VmmArena::evict_all_tier2_blocks_unlocked(bool release_to_driver) {
    while (!cached_tier2_blocks_.empty()) {
        evict_one_tier2_block_unlocked(release_to_driver);
    }
}

void VmmArena::set_handle_caching(bool enabled) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!enabled) {
        evict_all_tier2_blocks_unlocked(/*release_to_driver=*/false);
    }
    enable_handle_caching_ = enabled;
}

uint64_t VmmArena::acquire_granule_handle() {
    if (enable_handle_caching_ && !cached_handles_.empty()) {
        uint64_t h = cached_handles_.back();
        cached_handles_.pop_back();
        cache_hits_++;
        return h;
    }
    try {
        cache_misses_++;
        return driver_->mem_create_granule(cu_device_, granularity_);
    } catch (...) {
        // Under VRAM pressure, reclaim warm Tier-2 VA-cached blocks before reporting OOM!
        if (!cached_tier2_blocks_.empty()) {
            evict_one_tier2_block_unlocked(/*release_to_driver=*/false);
            if (!cached_handles_.empty()) {
                uint64_t h = cached_handles_.back();
                cached_handles_.pop_back();
                return h;
            }
            evict_all_tier2_blocks_unlocked(/*release_to_driver=*/true);
            return driver_->mem_create_granule(cu_device_, granularity_);
        }
        throw;
    }
}

void VmmArena::release_granule_handle(uint64_t handle) {
    if (enable_handle_caching_ && cached_handles_.size() < MAX_CACHED_GRANULES) {
        cached_handles_.push_back(handle);
    } else {
        driver_->mem_release_granule(handle);
    }
}

void VmmArena::prewarm_pool(size_t num_granules) {
    ensure_init();
    std::lock_guard<std::mutex> lk(mu_);
    for (size_t i = 0; i < num_granules; ++i) {
        cached_handles_.push_back(driver_->mem_create_granule(cu_device_, granularity_));
    }
}

void VmmArena::set_slab_suballoc(bool enabled, size_t max_suballoc_bytes) {
    std::lock_guard<std::mutex> lk(mu_);
    enable_slab_suballoc_ = enabled;
    slab_max_bytes_ = max_suballoc_bytes;
}

VmmAllocation VmmArena::allocate(size_t requested_bytes,
                                 uint32_t perms,
                                 const std::string& name,
                                 bool is_ref_ground_truth) {
    ensure_init();
    auto t0 = std::chrono::steady_clock::now();
    std::lock_guard<std::mutex> lk(mu_);

    // Tier-1 Hybrid Redzoned Sub-Granule Slab Pool split into RO Slab Chunks (hardware PROT_READ)
    // and RW Slab Chunks (hardware PROT_RW) so small read-only tensors retain hardware MMU protection!
    const size_t eff_req = requested_bytes > 0 ? requested_bytes : 1ULL;
    const size_t aligned_req = align_up(eff_req, SLAB_ALIGN_BYTES);
    if (enable_slab_suballoc_ &&
        !is_ref_ground_truth &&
        perms != KG_PERM_NONE &&
        eff_req <= slab_max_bytes_ &&
        (aligned_req + 2 * SLAB_REDZONE_BYTES + SLAB_ALIGN_BYTES) <= granularity_) {

        const bool want_ro_pool = ((perms & KG_PERM_READ) != 0) && ((perms & KG_PERM_WRITE) == 0);
        const uint32_t chunk_hw_perms = want_ro_pool ? KG_PERM_READ : KG_PERM_RW;

        size_t chosen = slab_chunks_.size();
        size_t chosen_iv_idx = 0;
        size_t chosen_slot_lo = 0;
        size_t chosen_data_off = 0;
        size_t chosen_slot_end = 0;

        for (size_t ci = 0; ci < slab_chunks_.size(); ++ci) {
            auto& ch = slab_chunks_[ci];
            // Never place RW sub-allocations into a sealed RO chunk!
            if (!ch.mapped || ch.is_ro_pool != want_ro_pool || ch.hw_perms != chunk_hw_perms) continue;
            for (size_t ii = 0; ii < ch.free_intervals.size(); ++ii) {
                const size_t f_lo = ch.free_intervals[ii].first;
                const size_t f_hi = ch.free_intervals[ii].second;
                const size_t data_off = align_up(f_lo + SLAB_REDZONE_BYTES, SLAB_ALIGN_BYTES);
                const size_t slot_end = data_off + aligned_req + SLAB_REDZONE_BYTES;
                if (slot_end <= f_hi) {
                    chosen = ci;
                    chosen_iv_idx = ii;
                    chosen_slot_lo = f_lo;
                    chosen_data_off = data_off;
                    chosen_slot_end = slot_end;
                    break;
                }
            }
            if (chosen < slab_chunks_.size()) break;
        }

        if (chosen == slab_chunks_.size()) {
            // Try to reuse a previously reclaimed unmapped vector slot before pushing a new one
            size_t reuse_idx = slab_chunks_.size();
            for (size_t ci = 0; ci < slab_chunks_.size(); ++ci) {
                if (!slab_chunks_[ci].mapped && slab_chunks_[ci].active_suballocs == 0 && slab_chunks_[ci].copy_in_flight == 0) {
                    reuse_idx = ci;
                    break;
                }
            }
            const size_t res_bytes = 3 * granularity_;
            uint64_t va_base = driver_->mem_address_reserve(res_bytes, granularity_);
            uint64_t data_base = va_base + granularity_;
            uint64_t h = 0;
            bool mapped_ok = false;
            try {
                h = acquire_granule_handle();
                driver_->mem_map(data_base, granularity_, h);
                mapped_ok = true;
                driver_->mem_set_access(cu_device_, data_base, granularity_, chunk_hw_perms);
            } catch (...) {
                if (mapped_ok) driver_->mem_unmap(data_base, granularity_);
                if (h != 0) release_granule_handle(h);
                driver_->mem_address_free(va_base, res_bytes);
                throw;
            }
            SlabChunk sc;
            sc.va_base = va_base;
            sc.data_base = data_base;
            sc.reserved_bytes = res_bytes;
            // W1.6 / §5.1 Lazy RO Slab Dual-Mapping: `rw_alias_va` is mapped on demand by
            // `allocate_copy_dtod` and unmapped lazily once copies drain before untrusted execution.
            sc.rw_alias_va = 0;
            sc.rw_alias_reserved_bytes = 0;
            sc.handle = h;
            sc.free_intervals.push_back({0, granularity_});
            sc.active_suballocs = 0;
            sc.copy_in_flight = 0;
            sc.mapped = true;
            sc.is_ro_pool = want_ro_pool;
            sc.hw_perms = chunk_hw_perms;
            if (reuse_idx < slab_chunks_.size()) {
                slab_chunks_[reuse_idx] = std::move(sc);
                chosen = reuse_idx;
            } else {
                chosen = slab_chunks_.size();
                slab_chunks_.push_back(std::move(sc));
            }
            chosen_iv_idx = 0;
            chosen_slot_lo = 0;
            chosen_data_off = align_up(SLAB_REDZONE_BYTES, SLAB_ALIGN_BYTES);
            chosen_slot_end = chosen_data_off + aligned_req + SLAB_REDZONE_BYTES;
        }

        auto& chunk = slab_chunks_[chosen];
        // Carve [chosen_slot_lo, chosen_slot_end) from chunk.free_intervals[chosen_iv_idx]
        const size_t orig_hi = chunk.free_intervals[chosen_iv_idx].second;
        if (chosen_slot_end < orig_hi) {
            chunk.free_intervals[chosen_iv_idx].first = chosen_slot_end;
        } else {
            chunk.free_intervals.erase(chunk.free_intervals.begin() + static_cast<std::ptrdiff_t>(chosen_iv_idx));
        }

        uint64_t data_ptr = chunk.data_base + chosen_data_off;
        chunk.active_suballocs++;

        InternalAlloc ia;
        ia.pub.id = next_id_++;
        ia.pub.va_base = chunk.va_base;
        ia.pub.data_ptr = data_ptr;
        ia.pub.requested_bytes = requested_bytes;
        ia.pub.mapped_bytes = 0; // accounted via slab_chunks_
        ia.pub.reserved_bytes = chosen_slot_end - chosen_slot_lo;
        ia.pub.guard_bytes = SLAB_REDZONE_BYTES;
        ia.pub.perms = perms;
        ia.pub.is_ref_ground_truth = false;
        ia.pub.name = name;
        ia.is_slab = true;
        ia.slab_index = chosen;
        ia.slab_slot_off = chosen_slot_lo;
        ia.slab_slot_end = chosen_slot_end;

        VmmAllocation result = ia.pub;
        allocs_[ia.pub.id] = std::move(ia);
        ++regions_epoch_;

        auto t1 = std::chrono::steady_clock::now();
        last_alloc_us_ = std::chrono::duration<double, std::micro>(t1 - t0).count();
        return result;
    }

    // Tier-2 Dedicated Hardware-Guarded VMM Allocation (2 MiB granularity + 2 MiB unmapped guard pages)
    const size_t mapped_bytes = align_up(requested_bytes, granularity_);
    const size_t guard_bytes = granularity_;
    const size_t reserved_bytes = mapped_bytes + 2 * guard_bytes;
    const size_t num_granules = mapped_bytes / granularity_;

    // Fast path: reuse an exact-sized warm mapped Tier-2 VA block (guard pages stay unmapped!)
    if (enable_handle_caching_ && !is_ref_ground_truth && !cached_tier2_blocks_.empty()) {
        for (size_t i = cached_tier2_blocks_.size(); i > 0; --i) {
            auto& cand = cached_tier2_blocks_[i - 1];
            if (cand.mapped_bytes == mapped_bytes && cand.guard_bytes == guard_bytes) {
                CachedTier2Block blk = std::move(cand);
                cached_tier2_blocks_.erase(cached_tier2_blocks_.begin() + static_cast<std::ptrdiff_t>(i - 1));
                if (cached_tier2_bytes_ >= blk.mapped_bytes) {
                    cached_tier2_bytes_ -= blk.mapped_bytes;
                } else {
                    cached_tier2_bytes_ = 0;
                }
                if (blk.hw_perms != perms) {
                    driver_->mem_set_access(cu_device_, blk.data_ptr, blk.mapped_bytes, perms);
                    blk.hw_perms = perms;
                }
                cache_hits_ += num_granules;

                InternalAlloc ia;
                ia.pub.id = next_id_++;
                ia.pub.va_base = blk.va_base;
                ia.pub.data_ptr = blk.data_ptr;
                ia.pub.requested_bytes = requested_bytes;
                ia.pub.mapped_bytes = blk.mapped_bytes;
                ia.pub.reserved_bytes = blk.reserved_bytes;
                ia.pub.guard_bytes = blk.guard_bytes;
                ia.pub.perms = perms;
                ia.pub.is_ref_ground_truth = false;
                ia.pub.name = name;
                ia.handles = std::move(blk.handles);
                ia.mapped = true;
                ia.is_slab = false;

                VmmAllocation result = ia.pub;
                allocs_[ia.pub.id] = std::move(ia);
                ++regions_epoch_;

                auto t1 = std::chrono::steady_clock::now();
                last_alloc_us_ = std::chrono::duration<double, std::micro>(t1 - t0).count();
                return result;
            }
        }
    }

    uint64_t va_base = driver_->mem_address_reserve(reserved_bytes, granularity_);
    uint64_t data_ptr = va_base + guard_bytes;

    std::vector<uint64_t> handles;
    handles.reserve(num_granules);
    size_t mapped_granules = 0;
    try {
        for (size_t g = 0; g < num_granules; ++g) {
            uint64_t h = acquire_granule_handle();
            handles.push_back(h);
            driver_->mem_map(data_ptr + g * granularity_, granularity_, h);
            ++mapped_granules;
        }
        driver_->mem_set_access(cu_device_, data_ptr, mapped_bytes, perms);
    } catch (...) {
        for (size_t g = 0; g < mapped_granules; ++g) {
            driver_->mem_unmap(data_ptr + g * granularity_, granularity_);
        }
        for (uint64_t h : handles) {
            release_granule_handle(h);
        }
        driver_->mem_address_free(va_base, reserved_bytes);
        throw;
    }

    InternalAlloc ia;
    ia.pub.id = next_id_++;
    ia.pub.va_base = va_base;
    ia.pub.data_ptr = data_ptr;
    ia.pub.requested_bytes = requested_bytes;
    ia.pub.mapped_bytes = mapped_bytes;
    ia.pub.reserved_bytes = reserved_bytes;
    ia.pub.guard_bytes = guard_bytes;
    ia.pub.perms = perms;
    ia.pub.is_ref_ground_truth = is_ref_ground_truth;
    ia.pub.name = name;
    ia.handles = std::move(handles);
    ia.mapped = true;
    ia.is_slab = false;

    VmmAllocation result = ia.pub;
    if (is_ref_ground_truth) {
        dedicated_ref_count_.fetch_add(1, std::memory_order_release);
    }
    allocs_[ia.pub.id] = std::move(ia);
    ++regions_epoch_;

    auto t1 = std::chrono::steady_clock::now();
    last_alloc_us_ = std::chrono::duration<double, std::micro>(t1 - t0).count();
    return result;
}

VmmAllocation VmmArena::allocate_copy_dtod(uint64_t src_dev_ptr,
                                           size_t requested_bytes,
                                           uint32_t perms,
                                           const std::string& name,
                                           bool is_ref_ground_truth) {
    ensure_init();
    const size_t eff_req = requested_bytes > 0 ? requested_bytes : 1ULL;
    const size_t aligned_req = align_up(eff_req, SLAB_ALIGN_BYTES);
    const bool want_ro_slab = enable_slab_suballoc_ && !is_ref_ground_truth &&
                              perms == KG_PERM_READ && eff_req <= slab_max_bytes_ &&
                              (aligned_req + 2 * SLAB_REDZONE_BYTES + SLAB_ALIGN_BYTES) <= granularity_;
    if (want_ro_slab) {
        VmmAllocation alloc = allocate(requested_bytes, KG_PERM_READ, name, false);
        if (src_dev_ptr != 0 && requested_bytes > 0) {
            // Soundness (W1.6 TOCTOU-free RO Slab Dual-Mapping):
            // NEVER downgrade `ch.data_base` (which holds peer live RO tensors!) to KG_PERM_RW,
            // and NEVER call synchronize_context() while holding `mu_`!
            // Write via the private internal `ch.rw_alias_va + offset` outside `mu_`.
            uint64_t dst_rw_va = 0;
            size_t slab_idx = slab_chunks_.size();
            {
                std::lock_guard<std::mutex> lk(mu_);
                auto it = allocs_.find(alloc.id);
                if (it != allocs_.end() && it->second.is_slab && it->second.slab_index < slab_chunks_.size()) {
                    slab_idx = it->second.slab_index;
                    auto& ch = slab_chunks_[slab_idx];
                    if (ch.rw_alias_va == 0 && ch.handle != 0) {
                        uint64_t alias_va = driver_->mem_address_reserve(granularity_, granularity_);
                        bool alias_mapped = false;
                        try {
                            driver_->mem_map(alias_va, granularity_, ch.handle);
                            alias_mapped = true;
                            driver_->mem_set_access(cu_device_, alias_va, granularity_, KG_PERM_RW);
                        } catch (...) {
                            if (alias_mapped) driver_->mem_unmap(alias_va, granularity_);
                            driver_->mem_address_free(alias_va, granularity_);
                            throw;
                        }
                        ch.rw_alias_va = alias_va;
                        ch.rw_alias_reserved_bytes = granularity_;
                        ch.pending_unmap_rw_alias = false;
                        active_ro_rw_aliases_.fetch_add(1, std::memory_order_release);
                    }
                    if (ch.rw_alias_va != 0 && alloc.data_ptr >= ch.data_base) {
                        dst_rw_va = ch.rw_alias_va + (alloc.data_ptr - ch.data_base);
                        ch.copy_in_flight++;
                    }
                }
            }
            if (dst_rw_va == 0) {
                try { free_allocation(alloc.id); } catch (...) {}
                throw std::runtime_error("VmmArena::allocate_copy_dtod: missing RO slab dual-mapping alias");
            }
            try {
                driver_->memcpy_dtod(dst_rw_va, src_dev_ptr, requested_bytes, nullptr);
                driver_->synchronize_context();
            } catch (...) {
                {
                    std::lock_guard<std::mutex> lk(mu_);
                    if (slab_idx < slab_chunks_.size() && slab_chunks_[slab_idx].copy_in_flight > 0) {
                        slab_chunks_[slab_idx].copy_in_flight--;
                        auto& ch = slab_chunks_[slab_idx];
                        if (ch.copy_in_flight == 0 && ch.pending_unmap_rw_alias && ch.rw_alias_va != 0) {
                            unmap_slab_rw_alias_unlocked(ch);
                        }
                    }
                }
                try { free_allocation(alloc.id); } catch (...) {}
                throw;
            }
            {
                std::lock_guard<std::mutex> lk(mu_);
                if (slab_idx < slab_chunks_.size() && slab_chunks_[slab_idx].copy_in_flight > 0) {
                    slab_chunks_[slab_idx].copy_in_flight--;
                    auto& ch = slab_chunks_[slab_idx];
                    if (ch.copy_in_flight == 0 && ch.pending_unmap_rw_alias && ch.rw_alias_va != 0) {
                        unmap_slab_rw_alias_unlocked(ch);
                    }
                }
            }
        }
        return alloc;
    }

    VmmAllocation alloc = allocate(requested_bytes, KG_PERM_RW, name, is_ref_ground_truth);
    if (src_dev_ptr != 0 && requested_bytes > 0) {
        copy_dtod(alloc.data_ptr, src_dev_ptr, requested_bytes, nullptr);
        driver_->synchronize_context();
    }
    if (perms != KG_PERM_RW) {
        set_permissions(alloc.id, perms);
        alloc.perms = perms;
    }
    return alloc;
}

void VmmArena::set_permissions(uint64_t alloc_id, uint32_t perms) {
    ensure_init();
    auto t0 = std::chrono::steady_clock::now();
    std::unique_lock<std::mutex> lk(mu_);
    auto it = allocs_.find(alloc_id);
    if (it == allocs_.end()) {
        throw std::runtime_error("VmmArena::set_permissions: unknown alloc_id");
    }
    // Hardware VMM race safety: cuMemcpyHtoD (pageable), cuMemcpyDtoD, and cuMemsetD8
    // may return while the GPU Copy Engine DMA write to this VA is still in flight.
    // Tightening hardware MMU permissions (e.g. RW -> PROT_READ or PROT_NONE) via
    // cuMemSetAccess takes effect immediately and would fault the in-flight DMA (rc=719).
    // Synchronize the context outside `mu_` whenever hardware permissions are tightened.
    bool needs_ctx_sync = false;
    {
        const auto& ia0 = it->second;
        if (!ia0.is_slab) {
            if ((perms & ia0.pub.perms) != ia0.pub.perms) {
                needs_ctx_sync = true;
            }
        } else if (ia0.slab_index < slab_chunks_.size()) {
            const auto& ch0 = slab_chunks_[ia0.slab_index];
            if ((perms & ch0.hw_perms) != ch0.hw_perms) {
                needs_ctx_sync = true;
            }
        }
    }
    if (needs_ctx_sync) {
        lk.unlock();
        driver_->synchronize_context();
        lk.lock();
        it = allocs_.find(alloc_id);
        if (it == allocs_.end()) {
            throw std::runtime_error("VmmArena::set_permissions: unknown alloc_id");
        }
    }
    auto& ia = it->second;
    if (!ia.is_slab) {
        driver_->mem_set_access(cu_device_, ia.pub.data_ptr, ia.pub.mapped_bytes, perms);
        ia.pub.perms = perms;
    } else if (ia.slab_index < slab_chunks_.size()) {
        auto& ch = slab_chunks_[ia.slab_index];
        // Soundness: NEVER weaken hardware PROT_READ of a shared RO slab chunk to RW while peer RO tensors live in it!
        if (ch.is_ro_pool && (perms & KG_PERM_WRITE) != 0) {
            if (ch.active_suballocs > 1) {
                throw std::runtime_error(
                    "VmmArena::set_permissions: cannot grant WRITE on slab sub-allocation sharing RO chunk with peer read-only tensors");
            }
            if (ch.hw_perms != KG_PERM_RW) {
                driver_->mem_set_access(cu_device_, ch.data_base, granularity_, KG_PERM_RW);
                ch.hw_perms = KG_PERM_RW;
            }
            ia.pub.perms = perms;
            ch.is_ro_pool = false;
            if (ch.rw_alias_va != 0) {
                if (ch.copy_in_flight == 0) {
                    unmap_slab_rw_alias_unlocked(ch);
                } else {
                    ch.pending_unmap_rw_alias = true;
                }
            }
        } else {
            // Recompute tightest safe chunk-wide hardware permission using candidate `perms` for `alloc_id`
            // BEFORE mutating `ia.pub.perms` / `ch.is_ro_pool` so exceptions keep state consistent!
            bool any_writable = (perms & KG_PERM_WRITE) != 0;
            bool any_readable = (perms & KG_PERM_READ) != 0;
            for (const auto& kv : allocs_) {
                if (kv.first == alloc_id) continue;
                if (kv.second.is_slab && kv.second.slab_index == ia.slab_index) {
                    if (kv.second.pub.perms & KG_PERM_WRITE) any_writable = true;
                    if (kv.second.pub.perms & KG_PERM_READ) any_readable = true;
                }
            }
            uint32_t target_hw = any_writable ? KG_PERM_RW : (any_readable ? KG_PERM_READ : KG_PERM_NONE);
            if (target_hw != ch.hw_perms) {
                driver_->mem_set_access(cu_device_, ch.data_base, granularity_, target_hw);
                ch.hw_perms = target_hw;
            }
            ia.pub.perms = perms;
            if (!any_writable && any_readable) {
                // Seal chunk as an RO pool chunk so future RW sub-allocations NEVER land in it and undo PROT_READ!
                ch.is_ro_pool = true;
            }
        }
    } else {
        ia.pub.perms = perms;
    }
    ++regions_epoch_;
    auto t1 = std::chrono::steady_clock::now();
    last_protect_us_ = std::chrono::duration<double, std::micro>(t1 - t0).count();
}

void VmmArena::unmap_slab_rw_alias_unlocked(SlabChunk& ch) {
    if (ch.rw_alias_va == 0) return;
    driver_->mem_unmap(ch.rw_alias_va, granularity_);
    driver_->mem_address_free(ch.rw_alias_va, ch.rw_alias_reserved_bytes);
    ch.rw_alias_va = 0;
    ch.rw_alias_reserved_bytes = 0;
    ch.pending_unmap_rw_alias = false;
    size_t prev = active_ro_rw_aliases_.load(std::memory_order_relaxed);
    if (prev > 0) {
        active_ro_rw_aliases_.store(prev - 1, std::memory_order_release);
    }
}

size_t VmmArena::unmap_drained_ro_rw_aliases() {
    if (active_ro_rw_aliases_.load(std::memory_order_acquire) == 0) {
        return 0;
    }
    std::lock_guard<std::mutex> lk(mu_);
    size_t unmapped = 0;
    for (auto& ch : slab_chunks_) {
        if (ch.rw_alias_va == 0) continue;
        if (ch.copy_in_flight == 0) {
            unmap_slab_rw_alias_unlocked(ch);
            ++unmapped;
        } else {
            ch.pending_unmap_rw_alias = true;
        }
    }
    return unmapped;
}

size_t VmmArena::active_ro_rw_alias_count() const {
    return active_ro_rw_aliases_.load(std::memory_order_acquire);
}

void VmmArena::lock_ref_regions_for_launch() {
    unmap_drained_ro_rw_aliases();
    if (dedicated_ref_count_.load(std::memory_order_acquire) == 0) {
        return;
    }
    ensure_init();
    auto t0 = std::chrono::steady_clock::now();
    std::unique_lock<std::mutex> lk(mu_);
    bool any_to_lock = false;
    for (const auto& kv : allocs_) {
        if (kv.second.pub.is_ref_ground_truth && !kv.second.is_slab &&
            kv.second.pub.perms != KG_PERM_NONE) {
            any_to_lock = true;
            break;
        }
    }
    if (any_to_lock) {
        lk.unlock();
        driver_->synchronize_context();
        lk.lock();
    }
    bool changed = false;
    for (auto& kv : allocs_) {
        if (kv.second.pub.is_ref_ground_truth && !kv.second.is_slab) {
            if (kv.second.pub.perms != KG_PERM_NONE) {
                driver_->mem_set_access(cu_device_, kv.second.pub.data_ptr, kv.second.pub.mapped_bytes, KG_PERM_NONE);
                kv.second.pub.perms = KG_PERM_NONE;
                changed = true;
            }
        }
    }
    if (changed) {
        ++regions_epoch_;
    }
    auto t1 = std::chrono::steady_clock::now();
    last_protect_us_ = std::chrono::duration<double, std::micro>(t1 - t0).count();
}

void VmmArena::unlock_ref_regions_after_launch() {
    if (dedicated_ref_count_.load(std::memory_order_acquire) == 0) {
        return;
    }
    ensure_init();
    auto t0 = std::chrono::steady_clock::now();
    std::lock_guard<std::mutex> lk(mu_);
    bool changed = false;
    for (auto& kv : allocs_) {
        if (kv.second.pub.is_ref_ground_truth && !kv.second.is_slab) {
            if (kv.second.pub.perms != KG_PERM_READ) {
                driver_->mem_set_access(cu_device_, kv.second.pub.data_ptr, kv.second.pub.mapped_bytes, KG_PERM_READ);
                kv.second.pub.perms = KG_PERM_READ;
                changed = true;
            }
        }
    }
    if (changed) {
        ++regions_epoch_;
    }
    auto t1 = std::chrono::steady_clock::now();
    last_protect_us_ = std::chrono::duration<double, std::micro>(t1 - t0).count();
}

void VmmArena::free_allocation(uint64_t alloc_id) {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = allocs_.find(alloc_id);
    if (it == allocs_.end()) return;
    auto& ia = it->second;
    if (ia.is_slab) {
        if (ia.slab_index < slab_chunks_.size()) {
            auto& ch = slab_chunks_[ia.slab_index];
            if (ch.active_suballocs > 0) --ch.active_suballocs;
            if (ch.active_suballocs == 0) {
                ch.free_intervals.clear();
                ch.free_intervals.push_back({0, granularity_});
                uint32_t def_hw = ch.is_ro_pool ? KG_PERM_READ : KG_PERM_RW;
                if (ch.hw_perms != def_hw) {
                    driver_->mem_set_access(cu_device_, ch.data_base, granularity_, def_hw);
                    ch.hw_perms = def_hw;
                }
                // Reclaim excess completely empty slab chunks (keep up to 4 warm empty chunks per pool type)
                size_t empty_same_pool = 0;
                for (const auto& other : slab_chunks_) {
                    if (other.mapped && other.active_suballocs == 0 && other.is_ro_pool == ch.is_ro_pool) {
                        ++empty_same_pool;
                    }
                }
                if (empty_same_pool > 4 && ch.copy_in_flight == 0) {
                    if (ch.rw_alias_va != 0) {
                        unmap_slab_rw_alias_unlocked(ch);
                    }
                    driver_->mem_unmap(ch.data_base, granularity_);
                    ch.mapped = false;
                    if (ch.handle != 0) {
                        release_granule_handle(ch.handle);
                        ch.handle = 0;
                    }
                    if (ch.va_base != 0) {
                        driver_->mem_address_free(ch.va_base, ch.reserved_bytes);
                        ch.va_base = 0;
                        ch.data_base = 0;
                    }
                    ch.free_intervals.clear();
                }
            } else if (ia.slab_slot_end > ia.slab_slot_off) {
                // Return [slab_slot_off, slab_slot_end) to sorted free-list and coalesce adjacent intervals!
                const size_t lo = ia.slab_slot_off;
                const size_t hi = ia.slab_slot_end;
                auto pos = std::lower_bound(
                    ch.free_intervals.begin(), ch.free_intervals.end(), std::make_pair(lo, hi));
                pos = ch.free_intervals.insert(pos, {lo, hi});
                // Merge with next if contiguous
                if (pos + 1 != ch.free_intervals.end() && pos->second >= (pos + 1)->first) {
                    pos->second = std::max(pos->second, (pos + 1)->second);
                    ch.free_intervals.erase(pos + 1);
                }
                // Merge with previous if contiguous
                if (pos != ch.free_intervals.begin() && (pos - 1)->second >= pos->first) {
                    (pos - 1)->second = std::max((pos - 1)->second, pos->second);
                    ch.free_intervals.erase(pos);
                }
            }
        }
    } else {
        if (ia.pub.is_ref_ground_truth) {
            size_t prev = dedicated_ref_count_.load(std::memory_order_relaxed);
            if (prev > 0) dedicated_ref_count_.store(prev - 1, std::memory_order_release);
        }
        const bool can_va_cache =
            enable_handle_caching_ && !ia.pub.is_ref_ground_truth && ia.mapped &&
            ia.pub.mapped_bytes > 0 && ia.pub.mapped_bytes <= MAX_CACHED_TIER2_BYTES;
        if (can_va_cache) {
            // Keep VA + unmapped guard pages + physical mapping warm in the Tier-2 VA block pool
            // with ZERO per-free cuMemSetAccess/cuMemUnmap/cuMemAddressFree calls!
            // While idle in cached_tier2_blocks_:
            //   (a) the block is removed from `allocs_` (and `regions_epoch_` increments), so PTX SFI
            //       blocks any device kernel load/store to it;
            //   (b) overlaps_reserved_nonwritable_va() & overlaps_ref_or_noaccess_va() block host DMA;
            //   (c) end_session() sweeps idle cached blocks to hardware PROT_NONE via lock_cached_tier2_blocks_noaccess().
            while (!cached_tier2_blocks_.empty() &&
                   (cached_tier2_blocks_.size() >= MAX_CACHED_TIER2_BLOCKS ||
                    cached_tier2_bytes_ + ia.pub.mapped_bytes > MAX_CACHED_TIER2_BYTES)) {
                evict_one_tier2_block_unlocked(/*release_to_driver=*/false);
            }
            CachedTier2Block blk;
            blk.va_base = ia.pub.va_base;
            blk.data_ptr = ia.pub.data_ptr;
            blk.mapped_bytes = ia.pub.mapped_bytes;
            blk.reserved_bytes = ia.pub.reserved_bytes;
            blk.guard_bytes = ia.pub.guard_bytes;
            blk.hw_perms = ia.pub.perms;
            blk.handles = std::move(ia.handles);
            cached_tier2_bytes_ += blk.mapped_bytes;
            cached_tier2_blocks_.push_back(std::move(blk));
            ia.mapped = false;
        } else {
            if (ia.mapped) {
                driver_->mem_unmap(ia.pub.data_ptr, ia.pub.mapped_bytes);
                ia.mapped = false;
            }
            for (uint64_t h : ia.handles) {
                release_granule_handle(h);
            }
            driver_->mem_address_free(ia.pub.va_base, ia.pub.reserved_bytes);
        }
    }
    allocs_.erase(it);
    ++regions_epoch_;
}

void VmmArena::free_all_allocations() {
    // Wait for any concurrent allocate_copy_dtod outside `mu_` to finish before unmapping `rw_alias_va`.
    while (true) {
        std::unique_lock<std::mutex> lk(mu_);
        bool any_in_flight = false;
        for (const auto& ch : slab_chunks_) {
            if (ch.copy_in_flight > 0) {
                any_in_flight = true;
                break;
            }
        }
        if (!any_in_flight) break;
        lk.unlock();
        std::this_thread::yield();
    }
    std::lock_guard<std::mutex> lk(mu_);
    dedicated_ref_count_.store(0, std::memory_order_release);
    for (auto& kv : allocs_) {
        auto& ia = kv.second;
        if (ia.is_slab) continue;
        if (ia.mapped) {
            driver_->mem_unmap(ia.pub.data_ptr, ia.pub.mapped_bytes);
            ia.mapped = false;
        }
        for (uint64_t h : ia.handles) {
            release_granule_handle(h);
        }
        driver_->mem_address_free(ia.pub.va_base, ia.pub.reserved_bytes);
    }
    allocs_.clear();
    evict_all_tier2_blocks_unlocked(/*release_to_driver=*/false);
    for (auto& ch : slab_chunks_) {
        if (ch.rw_alias_va != 0) {
            unmap_slab_rw_alias_unlocked(ch);
        }
        if (ch.mapped) {
            driver_->mem_unmap(ch.data_base, granularity_);
            ch.mapped = false;
        }
        if (ch.handle != 0) {
            release_granule_handle(ch.handle);
            ch.handle = 0;
        }
        if (ch.va_base != 0) {
            driver_->mem_address_free(ch.va_base, ch.reserved_bytes);
            ch.va_base = 0;
        }
    }
    slab_chunks_.clear();
    external_regions_.clear();
    for (uint64_t old_buf : retired_region_buffers_) {
        if (old_buf != 0) driver_->mem_free(old_buf);
    }
    retired_region_buffers_.clear();
    ++regions_epoch_;
}

uint64_t VmmArena::register_external_region(uint64_t ptr,
                                            size_t byte_size,
                                            uint32_t perms,
                                            const std::string& name,
                                            bool is_ref_ground_truth) {
    std::lock_guard<std::mutex> lk(mu_);
    ExternalRegion er;
    er.id = next_id_++;
    er.ptr = ptr;
    er.size = byte_size;
    er.perms = perms;
    er.is_ref_ground_truth = is_ref_ground_truth;
    er.name = name;
    external_regions_[er.id] = er;
    ++regions_epoch_;
    return er.id;
}

void VmmArena::unregister_external_region(uint64_t ext_id) {
    std::lock_guard<std::mutex> lk(mu_);
    external_regions_.erase(ext_id);
    ++regions_epoch_;
}

RegionSnapshot VmmArena::build_snapshot_unlocked() const {
    RegionSnapshot snap;
    snap.regions.reserve(allocs_.size() + external_regions_.size());
    for (const auto& kv : allocs_) {
        const auto& p = kv.second.pub;
        snap.regions.push_back(RegionEntry{
            p.data_ptr, p.requested_bytes, p.perms, static_cast<uint32_t>(p.id), p.is_ref_ground_truth, p.name
        });
    }
    for (const auto& kv : external_regions_) {
        const auto& e = kv.second;
        snap.regions.push_back(RegionEntry{
            e.ptr, e.size, e.perms, static_cast<uint32_t>(e.id), e.is_ref_ground_truth, e.name
        });
    }
    std::sort(snap.regions.begin(), snap.regions.end(),
              [](const RegionEntry& a, const RegionEntry& b) {
                  if (a.base != b.base) return a.base < b.base;
                  return a.id < b.id;
              });
    return snap;
}

RegionSnapshot VmmArena::snapshot_regions() const {
    std::lock_guard<std::mutex> lk(mu_);
    return build_snapshot_unlocked();
}

RegionSnapshot VmmArena::cached_snapshot_regions() const {
    std::lock_guard<std::mutex> lk(mu_);
    if (cached_snap_epoch_ != regions_epoch_) {
        cached_snap_ = build_snapshot_unlocked();
        cached_snap_epoch_ = regions_epoch_;
    }
    return cached_snap_;
}

const std::shared_ptr<const VmmArena::CachedSortedRegions>& VmmArena::ensure_cached_sorted_unlocked() const {
    if (!cached_sorted_ || cached_sorted_->epoch != regions_epoch_) {
        if (cached_snap_epoch_ != regions_epoch_) {
            cached_snap_ = build_snapshot_unlocked();
            cached_snap_epoch_ = regions_epoch_;
        }
        auto next = std::make_shared<CachedSortedRegions>();
        next->epoch = regions_epoch_;
        next->table = build_sorted_region_table(cached_snap_, &next->ref_base, &next->ref_end);
        cached_sorted_ = std::move(next);
    }
    return cached_sorted_;
}

std::shared_ptr<const VmmArena::CachedSortedRegions> VmmArena::cached_sorted_regions_ptr() const {
    std::lock_guard<std::mutex> lk(mu_);
    return ensure_cached_sorted_unlocked();
}

bool VmmArena::overlaps_reserved_nonwritable_va(uint64_t dst_ptr, size_t bytes, bool& out_is_ref) const {
    out_is_ref = false;
    if (bytes == 0) return false;
    const uint64_t dst_end = (dst_ptr > UINT64_MAX - bytes) ? UINT64_MAX : (dst_ptr + bytes);
    std::lock_guard<std::mutex> lk(mu_);

    // 1. Check external registered regions
    for (const auto& kv : external_regions_) {
        const auto& e = kv.second;
        uint64_t e_end = e.ptr + e.size;
        if (dst_ptr < e_end && dst_end > e.ptr) {
            if (e.is_ref_ground_truth || e.perms == KG_PERM_NONE) {
                out_is_ref = e.is_ref_ground_truth;
                return true;
            }
            if ((e.perms & KG_PERM_WRITE) == 0 || dst_ptr < e.ptr || dst_end > e_end) {
                return true;
            }
        }
    }

    // 2. Check VMM dedicated & slab allocations (including guard pages and redzones)
    for (const auto& kv : allocs_) {
        const auto& ia = kv.second;
        const auto& p = ia.pub;
        uint64_t d_end = p.data_ptr + p.requested_bytes;
        if (!ia.is_slab) {
            uint64_t res_end = p.va_base + p.reserved_bytes;
            if (dst_ptr < res_end && dst_end > p.va_base) {
                if (p.is_ref_ground_truth || p.perms == KG_PERM_NONE) {
                    out_is_ref = p.is_ref_ground_truth;
                    return true;
                }
                if ((p.perms & KG_PERM_WRITE) == 0 || dst_ptr < p.data_ptr || dst_end > d_end) {
                    return true;
                }
                return false;
            }
        } else {
            // Slab sub-allocation: check [data_ptr - redzone, data_ptr + requested + redzone)
            uint64_t rz_lo = p.data_ptr >= SLAB_REDZONE_BYTES ? (p.data_ptr - SLAB_REDZONE_BYTES) : 0ULL;
            uint64_t rz_hi = d_end + SLAB_REDZONE_BYTES;
            if (dst_ptr < rz_hi && dst_end > rz_lo) {
                if ((p.perms & KG_PERM_WRITE) == 0 || dst_ptr < p.data_ptr || dst_end > d_end) {
                    return true;
                }
                return false;
            }
        }
    }

    // 3. Check unallocated space / guard pages / private RO dual-mapping alias inside any active slab chunk
    for (const auto& sc : slab_chunks_) {
        if (!sc.mapped) continue;
        uint64_t sc_end = sc.va_base + sc.reserved_bytes;
        if (dst_ptr < sc_end && dst_end > sc.va_base) {
            return true;
        }
        if (sc.rw_alias_va != 0) {
            uint64_t alias_end = sc.rw_alias_va + sc.rw_alias_reserved_bytes;
            if (dst_ptr < alias_end && dst_end > sc.rw_alias_va) {
                return true;
            }
        }
    }
    // 4. Block DMA writes to idle cached Tier-2 VMM blocks (unallocated from session perspective)
    for (const auto& blk : cached_tier2_blocks_) {
        uint64_t blk_end = blk.va_base + blk.reserved_bytes;
        if (dst_ptr < blk_end && dst_end > blk.va_base) {
            return true;
        }
    }
    return false;
}

bool VmmArena::overlaps_ref_or_noaccess_va(uint64_t src_ptr, size_t bytes, bool& out_is_ref) const {
    out_is_ref = false;
    if (bytes == 0 || src_ptr == 0) return false;
    const uint64_t src_end = (src_ptr > UINT64_MAX - bytes) ? UINT64_MAX : (src_ptr + bytes);
    std::lock_guard<std::mutex> lk(mu_);

    for (const auto& kv : external_regions_) {
        const auto& e = kv.second;
        uint64_t e_end = (e.size > UINT64_MAX - e.ptr) ? UINT64_MAX : (e.ptr + e.size);
        if (src_ptr < e_end && src_end > e.ptr) {
            if (e.is_ref_ground_truth || e.perms == KG_PERM_NONE) {
                out_is_ref = e.is_ref_ground_truth;
                return true;
            }
        }
    }
    for (const auto& kv : allocs_) {
        const auto& ia = kv.second;
        const auto& p = ia.pub;
        uint64_t d_end = p.data_ptr + p.requested_bytes;
        if (!ia.is_slab) {
            uint64_t res_end = p.va_base + p.reserved_bytes;
            if (src_ptr < res_end && src_end > p.va_base) {
                if (p.is_ref_ground_truth || p.perms == KG_PERM_NONE) {
                    out_is_ref = p.is_ref_ground_truth;
                    return true;
                }
                // Guard page overlap on read is also illegal
                if (src_ptr < p.data_ptr || src_end > d_end) {
                    return true;
                }
            }
        } else {
            uint64_t rz_lo = p.data_ptr >= SLAB_REDZONE_BYTES ? (p.data_ptr - SLAB_REDZONE_BYTES) : 0ULL;
            uint64_t rz_hi = d_end + SLAB_REDZONE_BYTES;
            if (src_ptr < rz_hi && src_end > rz_lo) {
                if (p.perms == KG_PERM_NONE || src_ptr < p.data_ptr || src_end > d_end) {
                    return true;
                }
            }
        }
    }
    // Block host/DMA reads from private internal RO dual-mapping alias VAs as well
    for (const auto& sc : slab_chunks_) {
        if (sc.rw_alias_va != 0) {
            uint64_t alias_end = sc.rw_alias_va + sc.rw_alias_reserved_bytes;
            if (src_ptr < alias_end && src_end > sc.rw_alias_va) {
                return true;
            }
        }
    }
    // Block host/DMA reads from idle cached Tier-2 VMM blocks
    for (const auto& blk : cached_tier2_blocks_) {
        uint64_t blk_end = blk.va_base + blk.reserved_bytes;
        if (src_ptr < blk_end && src_end > blk.va_base) {
            return true;
        }
    }
    return false;
}

bool VmmArena::set_dedicated_ptr_hw_lock(uint64_t data_ptr, uint32_t perms, bool mark_as_ref) {
    ensure_init();
    std::unique_lock<std::mutex> lk(mu_);
    bool found = false;
    bool needs_ctx_sync = false;
    for (const auto& kv : allocs_) {
        const auto& ia = kv.second;
        if (!ia.is_slab && ia.pub.data_ptr == data_ptr) {
            found = true;
            if ((perms & ia.pub.perms) != ia.pub.perms) {
                needs_ctx_sync = true;
            }
            break;
        }
    }
    if (!found) return false;
    if (needs_ctx_sync) {
        lk.unlock();
        driver_->synchronize_context();
        lk.lock();
    }
    for (auto& kv : allocs_) {
        auto& ia = kv.second;
        if (!ia.is_slab && ia.pub.data_ptr == data_ptr) {
            driver_->mem_set_access(cu_device_, ia.pub.data_ptr, ia.pub.mapped_bytes, perms);
            if (mark_as_ref && !ia.pub.is_ref_ground_truth) {
                ia.pub.is_ref_ground_truth = true;
                dedicated_ref_count_.fetch_add(1, std::memory_order_release);
            }
            ia.pub.perms = perms;
            ++regions_epoch_;
            return true;
        }
    }
    return false;
}

bool VmmArena::is_dedicated_hw_locked_ref(uint64_t data_ptr) const {
    std::lock_guard<std::mutex> lk(mu_);
    for (const auto& kv : allocs_) {
        const auto& ia = kv.second;
        if (!ia.is_slab && ia.pub.data_ptr == data_ptr &&
            ia.pub.is_ref_ground_truth && ia.pub.perms == KG_PERM_NONE) {
            return true;
        }
    }
    return false;
}

bool VmmArena::is_dedicated_vmm_ptr(uint64_t data_ptr) const {
    std::lock_guard<std::mutex> lk(mu_);
    for (const auto& kv : allocs_) {
        const auto& ia = kv.second;
        if (!ia.is_slab && ia.pub.data_ptr == data_ptr) {
            return true;
        }
    }
    return false;
}

uint64_t VmmArena::regions_epoch() const {
    std::lock_guard<std::mutex> lk(mu_);
    return regions_epoch_;
}

void VmmArena::build_ctx(KernelGuardCtx& out_ctx,
                         uint64_t cycle_budget,
                         uint32_t smem_limit,
                         uint32_t check_stride_mask,
                         const std::vector<uint64_t>& param_ptrs) const {
    auto cs = cached_sorted_regions_ptr();
    assemble_guard_ctx_from_sorted(
        out_ctx,
        cs->table,
        cs->ref_base,
        cs->ref_end,
        LaunchPolicy{cycle_budget, check_stride_mask},
        smem_limit,
        param_ptrs.empty() ? nullptr : param_ptrs.data(),
        param_ptrs.size());
}

uint64_t VmmArena::acquire_device_ctx_slot(void* cuda_stream, bool force_graph_pin) {
    ensure_init();
    const bool is_capturing = (cuda_stream != nullptr && driver_->is_stream_capturing(cuda_stream));
    if (!is_capturing) {
        unmap_drained_ro_rw_aliases();
    }
    const bool is_graph_ctx = is_capturing || force_graph_pin;
    std::lock_guard<std::mutex> lk(mu_);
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
    // Pass 2: any unpinned slot (normal upload overwrites all 256B; capturing upload zeroes [0..63] if dirty)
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
    throw std::runtime_error(is_capturing
                                 ? "VmmArena: all prewarmed ctx pool slots are pinned by active CUDA Graphs (cannot cuMemAlloc during capture)"
                                 : "VmmArena: all ctx pool slots are pinned by active CUDA Graphs");
}

void VmmArena::release_graph_region_slot_ref_unlocked(size_t ridx) {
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

void VmmArena::release_graph_ctx_slot(uint64_t dev_ctx_ptr) {
    if (dev_ctx_ptr == 0) return;
    std::lock_guard<std::mutex> lk(mu_);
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

size_t VmmArena::pinned_graph_ctx_slot_count() const {
    std::lock_guard<std::mutex> lk(mu_);
    size_t n = 0;
    for (const auto& ch : ctx_pool_chunks_) {
        for (bool p : ch.pinned_for_graph) {
            if (p) ++n;
        }
    }
    return n;
}

size_t VmmArena::pinned_graph_region_slot_count() const {
    std::lock_guard<std::mutex> lk(mu_);
    size_t n = 0;
    for (const auto& rs : region_slots_) {
        if (rs.pinned_for_graph) ++n;
    }
    return n;
}

void VmmArena::mark_ctx_slot_audited(uint64_t dev_ctx_ptr, bool had_fault, bool header_modified) {
    if (dev_ctx_ptr == 0) return;
    bool need_zero_device = false;
    size_t zero_chunk_idx = 0;
    size_t zero_slot_idx = 0;
    {
        std::lock_guard<std::mutex> lk(mu_);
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
    if (need_zero_device) {
        // Sanitize faulted unpinned slot header [0..63] and synchronize on the cold fault path
        // so subsequent CUDA Graph captures or non-default streams never observe stale fault bits.
        driver_->memset_d8(dev_ctx_ptr, 0, 64, nullptr);
        driver_->synchronize_stream(nullptr);
        std::lock_guard<std::mutex> lk(mu_);
        if (zero_chunk_idx < ctx_pool_chunks_.size() &&
            zero_slot_idx < ctx_pool_chunks_[zero_chunk_idx].header_dirty.size() &&
            !ctx_pool_chunks_[zero_chunk_idx].pinned_for_graph[zero_slot_idx]) {
            ctx_pool_chunks_[zero_chunk_idx].header_dirty[zero_slot_idx] = false;
        }
    }
}

void VmmArena::invalidate_ctx_slot_cache(uint64_t dev_ctx_ptr) {
    if (dev_ctx_ptr == 0) return;
    std::lock_guard<std::mutex> lk(mu_);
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

void VmmArena::release_ctx_slot_in_flight(size_t count) {
    if (count == 0) return;
    std::lock_guard<std::mutex> lk(mu_);
    ctx_in_flight_ = (count >= ctx_in_flight_) ? 0 : (ctx_in_flight_ - count);
    if (ctx_in_flight_ == 0) {
        for (auto& rs : region_slots_) {
            if (!rs.pinned_for_graph) rs.in_flight_ctxs = 0;
        }
    }
}

void VmmArena::reset_ctx_pool_in_flight() {
    std::lock_guard<std::mutex> lk(mu_);
    ctx_in_flight_ = 0;
    for (auto& rs : region_slots_) {
        if (!rs.pinned_for_graph) rs.in_flight_ctxs = 0;
    }
}

void VmmArena::upload_ctx(uint64_t dev_ctx_ptr,
                          const KernelGuardCtx& host_ctx,
                          void* cuda_stream,
                          bool force_graph_pin) {
    ensure_init();
    const bool is_capturing = (cuda_stream != nullptr && driver_->is_stream_capturing(cuda_stream));
    const bool is_graph_ctx = is_capturing || force_graph_pin;
    const uint64_t cap_id = is_capturing ? driver_->stream_capture_id(cuda_stream) : 0ULL;
    KernelGuardCtx patched = host_ctx;
    const KernelGuardCtx* staged_ctx_ptr = nullptr;
    bool slot_was_dirty = false;
    enum class UploadAction { Full1280, Header64Only, SkipAll };
    UploadAction upload_action = UploadAction::Full1280;
    {
        std::lock_guard<std::mutex> lk(mu_);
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
                        auto eit = cit->second.find(regions_epoch_);
                        if (eit != cit->second.end() &&
                            eit->second.slot_idx < region_slots_.size() &&
                            region_slots_[eit->second.slot_idx].pinned_for_graph &&
                            region_slots_[eit->second.slot_idx].pinned_epoch == regions_epoch_) {
                            patched.regions_dptr = eit->second.dev_ptr;
                            patched.num_regions = eit->second.num_regions;
                            bind_ctx_to_graph_region_slot(eit->second.slot_idx);
                            graph_epoch_reused = true;
                        }
                    }
                } else if (!is_capturing) {
                    auto git = pinned_graph_epochs_.find(regions_epoch_);
                    if (git != pinned_graph_epochs_.end() &&
                        git->second.slot_idx < region_slots_.size() &&
                        region_slots_[git->second.slot_idx].pinned_for_graph &&
                        region_slots_[git->second.slot_idx].pinned_epoch == regions_epoch_) {
                        patched.regions_dptr = git->second.dev_ptr;
                        patched.num_regions = git->second.num_regions;
                        bind_ctx_to_graph_region_slot(git->second.slot_idx);
                        graph_epoch_reused = true;
                    }
                }
            }
            const bool need_new_upload =
                !graph_epoch_reused &&
                (is_graph_ctx || (uploaded_regions_epoch_ != regions_epoch_) || (current_regions_dptr_ == 0));
            if (need_new_upload) {
                const auto& cs_ptr = ensure_cached_sorted_unlocked();
                const auto& table = cs_ptr->table;
                if (table.size() > region_table_capacity_) {
                    if (is_capturing) {
                        throw std::runtime_error(
                            "VmmArena: region table capacity exceeded during CUDA Graph capture (cannot cuMemAlloc)");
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
                        auto git = pinned_graph_epochs_.find(regions_epoch_);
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
                                pinned_graph_by_capture_[cap_id][regions_epoch_] = git->second;
                            }
                        } else {
                            throw std::runtime_error(
                                "VmmArena: all graph region-table slots are pinned by active CUDA Graphs");
                        }
                    } else {
                        auto& slot = region_slots_[chosen];
                        uint64_t target_dptr = slot.dev_ptr;
                        const uint32_t n_regs = static_cast<uint32_t>(table.size());
                        slot.pinned_for_graph = true;
                        slot.in_use = true;
                        slot.pinned_epoch = regions_epoch_;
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
                            pinned_graph_by_capture_[cap_id][regions_epoch_] = pge;
                        }
                        if (pinned_graph_epochs_.find(regions_epoch_) == pinned_graph_epochs_.end()) {
                            pinned_graph_epochs_[regions_epoch_] = pge;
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
                                "VmmArena: all normal region-table slots are pinned by captured CUDA Graphs");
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
                    uploaded_regions_epoch_ = regions_epoch_;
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

void VmmArena::download_ctx_header(uint64_t dev_ctx_ptr, KernelGuardCtx& host_ctx, void* cuda_stream) {
    ensure_init();
    if (cuda_stream != nullptr && pinned_dl_hdr_ != nullptr) {
        std::lock_guard<std::mutex> dl_lk(dl_mu_);
        driver_->memcpy_dtoh_async(pinned_dl_hdr_, dev_ctx_ptr, 64, cuda_stream);
        driver_->synchronize_stream(cuda_stream);
        std::memcpy(&host_ctx, pinned_dl_hdr_, 64);
    } else {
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
        std::lock_guard<std::mutex> lk(mu_);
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

void VmmArena::copy_htod(uint64_t dst_dev_ptr, const void* src_host, size_t bytes, void* cuda_stream) {
    ensure_init();
    if (bytes == 0) return;
    driver_->memcpy_htod(dst_dev_ptr, src_host, bytes, cuda_stream);
}

void VmmArena::copy_dtoh(void* dst_host, uint64_t src_dev_ptr, size_t bytes, void* cuda_stream) {
    ensure_init();
    if (bytes == 0) return;
    driver_->memcpy_dtoh(dst_host, src_dev_ptr, bytes, cuda_stream);
}

void VmmArena::copy_dtod(uint64_t dst_dev_ptr, uint64_t src_dev_ptr, size_t bytes, void* cuda_stream) {
    ensure_init();
    if (bytes == 0) return;
    driver_->memcpy_dtod(dst_dev_ptr, src_dev_ptr, bytes, cuda_stream);
}

void VmmArena::memset_zero(uint64_t dst_dev_ptr, size_t bytes, void* cuda_stream) {
    ensure_init();
    if (bytes == 0) return;
    driver_->memset_d8(dst_dev_ptr, 0, bytes, cuda_stream);
}

VmmStats VmmArena::stats() const {
    std::lock_guard<std::mutex> lk(mu_);
    VmmStats s;
    s.granularity = granularity_;
    s.active_allocations = allocs_.size();
    size_t mapped_chunks = 0;
    size_t mapped_aliases = 0;
    for (const auto& ch : slab_chunks_) {
        if (ch.mapped) ++mapped_chunks;
        if (ch.rw_alias_va != 0) ++mapped_aliases;
    }
    s.active_slab_chunks = mapped_chunks;
    s.active_ro_rw_aliases = mapped_aliases;
    size_t slab_subs = 0;
    size_t phys = cached_handles_.size() * granularity_ + mapped_chunks * granularity_ + cached_tier2_bytes_;
    for (const auto& kv : allocs_) {
        if (kv.second.is_slab) ++slab_subs;
        else phys += kv.second.pub.mapped_bytes;
    }
    s.slab_suballocations = slab_subs;
    s.cached_handles = cached_handles_.size();
    s.cached_va_slots = cached_tier2_blocks_.size();
    s.total_physical_bytes = phys;
    s.handle_cache_hits = cache_hits_;
    s.handle_cache_misses = cache_misses_;
    s.last_alloc_us = last_alloc_us_;
    s.last_protect_us = last_protect_us_;
    return s;
}

} // namespace kernelguard
