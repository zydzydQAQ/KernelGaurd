#pragma once

#include "kernelguard/abi.hpp"
#include "kernelguard/cuda_driver_port.hpp"
#include "kernelguard/guard_ctx_pool.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace kernelguard {

struct VmmAllocation {
    uint64_t id = 0;
    uint64_t va_base = 0;           // Start of reserved VA range (including leading guard page)
    uint64_t data_ptr = 0;          // User-visible tensor base VA (= va_base + guard_bytes)
    size_t requested_bytes = 0;     // Exact logical tensor byte size (used for SFI bounds)
    size_t mapped_bytes = 0;        // Granularity-aligned physical mapped size
    size_t reserved_bytes = 0;      // Total VA reserved = leading guard + mapped_bytes + trailing guard
    size_t guard_bytes = 0;         // Usually 2 MiB (granularity)
    uint32_t perms = KG_PERM_RW;
    bool is_ref_ground_truth = false;
    std::string name;
};

struct VmmStats {
    size_t granularity = 0;
    size_t active_allocations = 0;
    size_t active_slab_chunks = 0;
    size_t active_ro_rw_aliases = 0;
    size_t slab_suballocations = 0;
    size_t cached_handles = 0;
    size_t cached_va_slots = 0;
    size_t total_physical_bytes = 0;
    uint64_t handle_cache_hits = 0;
    uint64_t handle_cache_misses = 0;
    double last_alloc_us = 0.0;
    double last_protect_us = 0.0;
};

// Pure user-space Two-Tier CUDA VMM Arena backed by CudaDriverPort.
// Composes an independently locked GuardCtxPool (`ctx_pool()`) so allocations never contend with launches.
class VmmArena {
public:
    using CachedSortedRegions = SortedRegionTable;

    explicit VmmArena(int device_ordinal = 0,
                      bool enable_handle_caching = true,
                      std::shared_ptr<CudaDriverPort> driver = nullptr);
    ~VmmArena();

    VmmArena(const VmmArena&) = delete;
    VmmArena& operator=(const VmmArena&) = delete;

    void init();
    void prewarm_pool(size_t num_granules);

    // Two-tier VMM allocation (Tier-1 redzoned dual-mapped slabs + Tier-2 2 MiB guard blocks)
    VmmAllocation allocate(size_t requested_bytes,
                           uint32_t perms = KG_PERM_RW,
                           const std::string& name = "",
                           bool is_ref_ground_truth = false);

    VmmAllocation allocate_copy_dtod(uint64_t src_dev_ptr,
                                     size_t requested_bytes,
                                     uint32_t perms = KG_PERM_READ,
                                     const std::string& name = "",
                                     bool is_ref_ground_truth = false);

    void set_permissions(uint64_t alloc_id, uint32_t perms);
    void lock_ref_regions_for_launch();
    void unlock_ref_regions_after_launch();

    size_t unmap_drained_ro_rw_aliases();
    size_t active_ro_rw_alias_count() const;

    void free_allocation(uint64_t alloc_id);
    void free_all_allocations();
    void lock_cached_tier2_blocks_noaccess();

    // External region registry & VA overlap queries
    uint64_t register_external_region(uint64_t ptr,
                                      size_t byte_size,
                                      uint32_t perms,
                                      const std::string& name = "",
                                      bool is_ref_ground_truth = false);
    void unregister_external_region(uint64_t ext_id);

    RegionSnapshot snapshot_regions() const;
    RegionSnapshot cached_snapshot_regions() const;
    std::shared_ptr<const SortedRegionTable> cached_sorted_regions_ptr() const;

    bool overlaps_reserved_nonwritable_va(uint64_t dst_ptr, size_t bytes, bool& out_is_ref) const;
    bool overlaps_ref_or_noaccess_va(uint64_t src_ptr, size_t bytes, bool& out_is_ref) const;
    bool set_dedicated_ptr_hw_lock(uint64_t data_ptr, uint32_t perms, bool mark_as_ref);
    bool is_dedicated_hw_locked_ref(uint64_t data_ptr) const;
    bool is_dedicated_vmm_ptr(uint64_t data_ptr) const;
    uint64_t regions_epoch() const;

    void build_ctx(KernelGuardCtx& out_ctx,
                   uint64_t cycle_budget = 0,
                   uint32_t smem_limit = 0,
                   uint32_t check_stride_mask = KG_DEFAULT_STRIDE_MASK,
                   const std::vector<uint64_t>& param_ptrs = {}) const;

    // Independently locked device GuardCtxPool access + concise compatibility delegates
    GuardCtxPool& ctx_pool() { return ctx_pool_; }
    const GuardCtxPool& ctx_pool() const { return ctx_pool_; }

    uint64_t acquire_device_ctx_slot(void* cuda_stream = nullptr, bool force_graph_pin = false);
    void release_graph_ctx_slot(uint64_t dev_ctx_ptr);
    void mark_ctx_slot_audited(uint64_t dev_ctx_ptr, bool had_fault, bool header_modified = true);
    void invalidate_ctx_slot_cache(uint64_t dev_ctx_ptr);
    void release_ctx_slot_in_flight(size_t count = 1);
    void reset_ctx_pool_in_flight();
    void upload_ctx(uint64_t dev_ctx_ptr,
                    const KernelGuardCtx& host_ctx,
                    void* cuda_stream = nullptr,
                    bool force_graph_pin = false);
    void download_ctx_header(uint64_t dev_ctx_ptr, KernelGuardCtx& host_ctx, void* cuda_stream = nullptr);
    size_t pinned_graph_ctx_slot_count() const;
    size_t pinned_graph_region_slot_count() const;

    // Convenience DMA helpers for Python VmmTensor / tests
    void copy_htod(uint64_t dst_dev_ptr, const void* src_host, size_t bytes, void* cuda_stream = nullptr);
    void copy_dtoh(void* dst_host, uint64_t src_dev_ptr, size_t bytes, void* cuda_stream = nullptr);
    void copy_dtod(uint64_t dst_dev_ptr, uint64_t src_dev_ptr, size_t bytes, void* cuda_stream = nullptr);
    void memset_zero(uint64_t dst_dev_ptr, size_t bytes, void* cuda_stream = nullptr);

    void set_handle_caching(bool enabled);
    bool handle_caching_enabled() const { return enable_handle_caching_; }
    void set_tier2_va_pool_enabled(bool enabled);
    bool tier2_va_pool_enabled() const { return enable_tier2_va_pool_; }
    void set_slab_suballoc(bool enabled, size_t max_suballoc_bytes = 256ULL * 1024ULL);
    bool slab_suballoc_enabled() const { return enable_slab_suballoc_; }
    size_t slab_threshold_bytes() const { return slab_max_bytes_; }
    size_t granularity() const { return granularity_; }
    VmmStats stats() const;
    CudaDriverPort& driver() { return *driver_; }
    std::shared_ptr<CudaDriverPort> driver_ptr() const { return driver_; }

private:
    struct InternalAlloc {
        VmmAllocation pub;
        std::vector<uint64_t> handles;
        bool mapped = false;
        bool is_slab = false;
        size_t slab_index = 0;
        size_t slab_slot_off = 0;
        size_t slab_slot_end = 0;
    };

    struct SlabChunk {
        uint64_t va_base = 0;
        uint64_t data_base = 0;
        size_t reserved_bytes = 0;
        uint64_t rw_alias_va = 0;
        size_t rw_alias_reserved_bytes = 0;
        uint64_t handle = 0;
        std::vector<std::pair<size_t, size_t>> free_intervals;
        size_t active_suballocs = 0;
        uint32_t copy_in_flight = 0;
        bool pending_unmap_rw_alias = false;
        bool mapped = false;
        bool is_ro_pool = false;
        uint32_t hw_perms = KG_PERM_RW;
    };

    struct ExternalRegion {
        uint64_t id = 0;
        uint64_t ptr = 0;
        size_t size = 0;
        uint32_t perms = KG_PERM_READ;
        bool is_ref_ground_truth = false;
        std::string name;
    };

    struct CachedTier2Block {
        uint64_t va_base = 0;
        uint64_t data_ptr = 0;
        size_t mapped_bytes = 0;
        size_t reserved_bytes = 0;
        size_t guard_bytes = 0;
        uint32_t hw_perms = KG_PERM_RW;
        std::vector<uint64_t> handles;
    };

    void ensure_init();
    uint64_t acquire_granule_handle();
    void release_granule_handle(uint64_t handle);
    void evict_one_tier2_block_unlocked(bool release_to_driver);
    void evict_all_tier2_blocks_unlocked(bool release_to_driver);
    void unmap_slab_rw_alias_unlocked(SlabChunk& ch);
    RegionSnapshot build_snapshot_unlocked() const;
    const std::shared_ptr<const SortedRegionTable>& ensure_cached_sorted_unlocked() const;

    static constexpr size_t MAX_CACHED_TIER2_BLOCKS = KG_MAX_CACHED_BLOCKS;
    static constexpr size_t MAX_CACHED_TIER2_BYTES = KG_MAX_CACHED_BLOCK_BYTES;
    static constexpr size_t MAX_CACHED_GRANULES = KG_MAX_CACHED_GRANULES;

    std::shared_ptr<CudaDriverPort> driver_;
    GuardCtxPool ctx_pool_;
    int device_ordinal_ = 0;
    int cu_device_ = 0;
    bool initialized_ = false;
    bool enable_handle_caching_ = true;
    bool enable_tier2_va_pool_ = true;
    bool enable_slab_suballoc_ = false;
    size_t slab_max_bytes_ = 256ULL * 1024ULL;
    size_t granularity_ = 2ULL * 1024ULL * 1024ULL;
    uint64_t next_id_ = 1;

    mutable std::mutex mu_;
    std::unordered_map<uint64_t, InternalAlloc> allocs_;
    std::vector<SlabChunk> slab_chunks_;
    std::unordered_map<uint64_t, ExternalRegion> external_regions_;
    std::vector<uint64_t> cached_handles_;
    std::vector<CachedTier2Block> cached_tier2_blocks_;
    size_t cached_tier2_bytes_ = 0;

    mutable uint64_t cached_snap_epoch_ = 0;
    mutable RegionSnapshot cached_snap_;
    mutable std::shared_ptr<const SortedRegionTable> cached_sorted_;
    std::atomic<size_t> dedicated_ref_count_{0};
    std::atomic<size_t> active_ro_rw_aliases_{0};
    uint64_t regions_epoch_ = 1;

    uint64_t cache_hits_ = 0;
    uint64_t cache_misses_ = 0;
    double last_alloc_us_ = 0.0;
    double last_protect_us_ = 0.0;
};

} // namespace kernelguard
