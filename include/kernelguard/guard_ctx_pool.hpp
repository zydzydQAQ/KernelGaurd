#pragma once

#include "kernelguard/abi.hpp"
#include "kernelguard/cuda_driver_port.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace kernelguard {

// Epoch-versioned base-sorted device region table shared lock-free between VmmArena and GuardCtxPool.
struct SortedRegionTable {
    uint64_t epoch = 0;
    std::vector<KGRegionDesc> table;
    uint64_t ref_base = 0;
    uint64_t ref_end = 0;
};

// Independent device KernelGuardCtx chunked pool (up to 16,384 slots) + 64-slot normal/graph
// KGRegionDesc ring + diff-upload elision (SkipAll / Header64Only / Full1280) + 64B audit DtoH.
// Owns its own lock (`ctx_mu_`) so VMM allocations never stall kernel launches.
class GuardCtxPool {
public:
    explicit GuardCtxPool(std::shared_ptr<CudaDriverPort> driver);
    ~GuardCtxPool();

    GuardCtxPool(const GuardCtxPool&) = delete;
    GuardCtxPool& operator=(const GuardCtxPool&) = delete;

    void init();

    uint64_t acquire_ctx_slot(void* cuda_stream = nullptr, bool force_graph_pin = false);
    void release_graph_ctx_slot(uint64_t dev_ctx_ptr);
    void mark_ctx_slot_audited(uint64_t dev_ctx_ptr, bool had_fault, bool header_modified = true);
    void invalidate_ctx_slot_cache(uint64_t dev_ctx_ptr);
    void release_ctx_slot_in_flight(size_t count = 1);
    void reset_ctx_pool_in_flight();

    void upload_ctx(uint64_t dev_ctx_ptr,
                    const KernelGuardCtx& host_ctx,
                    const SortedRegionTable& sorted_regions,
                    void* cuda_stream = nullptr,
                    bool force_graph_pin = false);

    void download_ctx_header(uint64_t dev_ctx_ptr,
                             KernelGuardCtx& host_ctx,
                             void* cuda_stream = nullptr);

    FaultReport audit_batch(const std::vector<uint64_t>& dctx_slots,
                            void* cuda_stream = nullptr);

    size_t pinned_graph_ctx_slot_count() const;
    size_t pinned_graph_region_slot_count() const;

private:
    struct CtxPoolChunk {
        uint64_t dev_base = 0;
        KernelGuardCtx* host_staging = nullptr;
        std::vector<bool> pinned_for_graph;
        std::vector<bool> header_dirty;
        std::vector<bool> host_staged_uploaded;
        std::vector<bool> host_valid;
        std::vector<bool> header_clean_on_dev;
    };

    struct RegionSlot {
        uint64_t dev_ptr = 0;
        uint64_t ready_event = 0;
        uint64_t last_upload_stream = 0;
        bool in_use = false;
        bool pinned_for_graph = false;
        size_t graph_pin_count = 0;
        uint64_t pinned_epoch = 0;
        size_t in_flight_ctxs = 0;
        KGRegionDesc* pinned_staging = nullptr;
        size_t pinned_cap = 0;
        std::unique_ptr<std::vector<KGRegionDesc>> graph_host_buf;
    };

    struct PinnedGraphEpoch {
        size_t slot_idx = SIZE_MAX;
        uint64_t dev_ptr = 0;
        uint32_t num_regions = 0;
        const std::vector<KGRegionDesc>* host_buf = nullptr;
        std::unordered_set<uint64_t> captured_graph_ids;
    };

    void ensure_init_unlocked();
    void allocate_ctx_chunk_unlocked();
    void release_graph_region_slot_ref_unlocked(size_t ridx);

    static constexpr size_t CTX_CHUNK_SLOTS = KG_CTX_CHUNK_SLOTS;
    static constexpr size_t MAX_CTX_CHUNKS = KG_MAX_CTX_CHUNKS;
    static constexpr size_t NUM_NORMAL_REGION_SLOTS = KG_NUM_NORMAL_REGION_SLOTS;
    static constexpr size_t NUM_GRAPH_REGION_SLOTS = KG_NUM_GRAPH_REGION_SLOTS;
    static constexpr size_t NUM_REGION_SLOTS = NUM_NORMAL_REGION_SLOTS + NUM_GRAPH_REGION_SLOTS;

    std::shared_ptr<CudaDriverPort> driver_;
    bool initialized_ = false;

    mutable std::mutex ctx_mu_;
    std::vector<CtxPoolChunk> ctx_pool_chunks_;
    size_t ctx_slot_cursor_ = 0;
    size_t ctx_in_flight_ = 0;

    std::vector<RegionSlot> region_slots_;
    size_t current_region_slot_idx_ = 0;
    std::unordered_map<uint64_t, size_t> pinned_ctx_to_region_slot_;
    std::unordered_map<uint64_t, std::unordered_map<uint64_t, PinnedGraphEpoch>> pinned_graph_by_capture_;
    std::unordered_map<uint64_t, PinnedGraphEpoch> pinned_graph_epochs_;
    std::unordered_map<uint64_t, std::unique_ptr<KernelGuardCtx>> pinned_graph_ctx_bufs_by_dctx_;

    uint64_t region_table_dev_base_ = 0;
    size_t region_table_capacity_ = KG_MAX_REGIONS;
    size_t region_slot_cursor_ = 0;
    uint64_t uploaded_regions_epoch_ = 0;
    uint64_t current_regions_dptr_ = 0;
    uint32_t uploaded_num_regions_ = 0;
    std::vector<uint64_t> retired_region_buffers_;

    mutable std::mutex dl_mu_;
    KernelGuardCtx* pinned_dl_hdr_ = nullptr;
};

} // namespace kernelguard
