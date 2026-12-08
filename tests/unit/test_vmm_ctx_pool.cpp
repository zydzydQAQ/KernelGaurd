#include "kernelguard/abi.hpp"
#include "kernelguard/guard_ctx_pool.hpp"
#include "kernelguard/vmm_arena.hpp"
#include "fake_cuda_driver_adapter.hpp"
#include "test_common.hpp"

#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <unordered_set>
#include <vector>

using namespace kernelguard;

namespace {

void test_tier2_guard_pages_ref_locking_handle_cap_and_oom_rollback() {
    auto fake = std::make_shared<FakeCudaDriverAdapter>();
    {
        VmmArena arena(0, /*enable_handle_caching=*/true, fake);
        arena.init();
        const size_t gran = arena.granularity();
        KG_ASSERT(gran == 2ULL * 1024ULL * 1024ULL, "expected 2 MiB VMM granularity");

        auto a = arena.allocate(4096, KG_PERM_RW, "tensor_a", false);
        KG_ASSERT(a.data_ptr == a.va_base + gran, "leading 2 MiB guard page missing");
        KG_ASSERT(a.reserved_bytes == gran + 2 * gran, "leading+trailing guard reservation mismatch");
        KG_ASSERT(fake->query_va_perms(a.va_base) == KG_PERM_NONE, "leading guard must be unmapped");
        KG_ASSERT(fake->query_va_perms(a.data_ptr) == KG_PERM_RW, "data region must be RW");
        KG_ASSERT(fake->query_va_perms(a.data_ptr + gran) == KG_PERM_NONE, "trailing guard must be unmapped");
        KG_ASSERT(arena.is_dedicated_vmm_ptr(a.data_ptr), "Tier-2 allocation must report is_dedicated_vmm_ptr");

        // Ref ground-truth hardware locking & snapshot exclusion
        auto ref = arena.allocate(4096, KG_PERM_READ, "ref_gt", /*is_ref_ground_truth=*/true);
        arena.lock_ref_regions_for_launch();
        KG_ASSERT(fake->query_va_perms(ref.data_ptr) == KG_PERM_NONE, "locked ref must be PROT_NONE");
        KernelGuardCtx ctx = assemble_guard_ctx(arena.snapshot_regions());
        KG_ASSERT(ctx.num_regions == 1 && ctx.ref_base == ref.data_ptr,
                  "locked ref must be excluded from accessible regions and placed in ref_base");
        arena.unlock_ref_regions_after_launch();
        KG_ASSERT(fake->query_va_perms(ref.data_ptr) == KG_PERM_READ, "unlocked ref must restore PROT_READ");

        // set_dedicated_ptr_hw_lock must synchronize_context() before tightening PTEs to PROT_NONE
        const uint32_t syncs_pre = fake->synchronize_context_calls();
        KG_ASSERT(arena.set_dedicated_ptr_hw_lock(a.data_ptr, KG_PERM_NONE, true),
                  "set_dedicated_ptr_hw_lock must locate dedicated allocation");
        KG_ASSERT(fake->synchronize_context_calls() > syncs_pre,
                  "set_dedicated_ptr_hw_lock must synchronize_context before tightening PTEs");
        KG_ASSERT(arena.is_dedicated_hw_locked_ref(a.data_ptr) &&
                      fake->query_va_perms(a.data_ptr) == KG_PERM_NONE,
                  "hard-locked dedicated pointer must be marked ref & PROT_NONE");

        // 256-granule handle pool cap
        (void)arena.allocate(300 * gran, KG_PERM_RW, "big_tensor");
        arena.free_all_allocations();
        KG_ASSERT(arena.stats().cached_handles == 256 && fake->live_granule_count() == 256,
                  "handle cache must cap at 256 granules and release excess to driver");

        // Mid-allocation OOM rollback leaves zero VA or granule leaks
        arena.set_handle_caching(false);
        fake->set_max_granules(257);
        const size_t va_before = fake->active_va_reservations();
        KG_ASSERT_THROWS(arena.allocate(3 * gran, KG_PERM_RW, "oom_tensor"),
                         "expected OOM exception when exceeding granule limit");
        KG_ASSERT(fake->active_va_reservations() == va_before && fake->live_granule_count() == 256,
                  "OOM rollback must leak zero VA reservations and zero granules");
        fake->set_max_granules(0);
    }
    KG_ASSERT(fake->live_granule_count() == 0, "destroying VmmArena must release all granules");
}

void test_tier1_redzoned_slab_pool_reuse_and_ro_dual_mapping() {
    auto fake = std::make_shared<FakeCudaDriverAdapter>();
    VmmArena arena(0, /*enable_handle_caching=*/true, fake);
    arena.init();
    arena.set_slab_suballoc(true, 256ULL * 1024ULL);

    // 1. 500 x 1 KiB RW slab allocations: 512B aligned, >= 8 KiB redzones, <= 8 MiB physical HBM
    std::vector<VmmAllocation> smalls;
    for (int i = 0; i < 500; ++i) {
        auto al = arena.allocate(1024, KG_PERM_RW, "small_" + std::to_string(i), false);
        KG_ASSERT((al.data_ptr & 511ULL) == 0, "slab sub-allocation must be 512-byte aligned");
        if (!smalls.empty() && al.va_base == smalls.back().va_base) {
            KG_ASSERT(al.data_ptr >= smalls.back().data_ptr + 1024 + 8192,
                      "adjacent slab allocations must be separated by >= 8 KiB redzones");
        }
        smalls.push_back(al);
    }
    auto st = arena.stats();
    KG_ASSERT(st.slab_suballocations == 500 && st.total_physical_bytes <= 8ULL * 1024ULL * 1024ULL,
              "500 x 1 KiB slab allocations must pack into <= 8 MiB physical HBM");

    // Small <= 256 KiB ref ground-truth must bypass slab onto dedicated Tier-2 HW-locked granule
    auto ref_small = arena.allocate_copy_dtod(0, 1024, KG_PERM_NONE, "ref_small", /*is_ref_ground_truth=*/true);
    KG_ASSERT(arena.is_dedicated_hw_locked_ref(ref_small.data_ptr),
              "small ref_ground_truth must bypass slab onto dedicated Tier-2 HW-locked page");
    arena.lock_ref_regions_for_launch();
    KG_ASSERT(fake->query_va_perms(ref_small.data_ptr) == KG_PERM_NONE &&
                  fake->query_va_perms(smalls[0].data_ptr) == KG_PERM_RW,
              "locking ref must not revoke RW permissions on slab chunks");
    arena.unlock_ref_regions_after_launch();

    // Free all 500 smalls -> bump reset reuses existing chunks with 0 new granules
    const size_t gran_before = fake->live_granule_count();
    for (const auto& al : smalls) arena.free_allocation(al.id);
    for (int i = 0; i < 500; ++i) {
        (void)arena.allocate(1024, KG_PERM_RW, "reuse_" + std::to_string(i), false);
    }
    KG_ASSERT(fake->live_granule_count() == gran_before, "slab reuse must allocate 0 new granules");
    arena.free_all_allocations();

    // 2. Coalescing free-list reuse under pinned allocation churn
    auto pinned = arena.allocate(4096, KG_PERM_RW, "pinned");
    for (int i = 0; i < 1000; ++i) {
        auto tmp = arena.allocate(16384, KG_PERM_RW, "churn");
        arena.free_allocation(tmp.id);
    }
    KG_ASSERT(arena.stats().active_slab_chunks <= 2,
              "slab free-list must reuse freed intervals without leaking chunks");
    arena.free_allocation(pinned.id);

    // 3. Dual-mapped RO slab: zero TOCTOU on public RO VA, private alias read-blocked, lazy drain & remap
    auto ro_empty = arena.allocate(4096, KG_PERM_READ, "ro_empty", false);
    KG_ASSERT(ro_empty.data_ptr != 0 && arena.active_ro_rw_alias_count() == 0,
              "plain RO slab allocate without copy must not eagerly map rw_alias_va");

    auto src = arena.allocate(4096, KG_PERM_RW, "ro_src", false);
    KG_ASSERT((src.data_ptr & ~(2ULL * 1024ULL * 1024ULL - 1ULL)) !=
                  (ro_empty.data_ptr & ~(2ULL * 1024ULL * 1024ULL - 1ULL)),
              "RO slab must live on a separate hardware-PROT_READ 2 MiB chunk from RW slab");

    std::vector<uint32_t> pattern(1024, 0xCAFEBABEu);
    arena.copy_htod(src.data_ptr, pattern.data(), 4096);

    fake->reset_counters();
    std::vector<VmmAllocation> ros;
    const uint64_t public_ro_lo = ro_empty.va_base;
    const uint64_t public_ro_hi = ro_empty.va_base + 3 * arena.granularity();
    for (int i = 0; i < 8; ++i) {
        auto ro = arena.allocate_copy_dtod(src.data_ptr, 4096, KG_PERM_READ, "ro_" + std::to_string(i), false);
        KG_ASSERT(ro.va_base == public_ro_lo, "small RO tensors must pack into 1 dual-mapped RO slab chunk");
        std::vector<uint32_t> rb(1024, 0);
        arena.copy_dtoh(rb.data(), ro.data_ptr, 4096);
        KG_ASSERT(rb[0] == 0xCAFEBABEu && rb[1023] == 0xCAFEBABEu, "RO dual-mapping copy integrity mismatch");
        ros.push_back(ro);
    }
    KG_ASSERT(arena.active_ro_rw_alias_count() == 1 && arena.stats().active_ro_rw_aliases == 1,
              "batch of 8 RO copies in 1 chunk must share exactly 1 mapped rw_alias_va");

    // Verify public RO VA was NEVER downgraded to RW (zero TOCTOU) & private rw_alias_va is blocked from DMA read
    uint64_t alias_va = 0;
    for (const auto& entry : fake->mem_set_access_log()) {
        const uint64_t va = std::get<0>(entry);
        const uint32_t perms = std::get<2>(entry);
        if (va >= public_ro_lo && va < public_ro_hi) {
            KG_ASSERT(perms == KG_PERM_READ, "public RO slab VA must never be downgraded to RW");
        } else if (perms == KG_PERM_RW && va != src.va_base + arena.granularity()) {
            alias_va = va;
        }
    }
    bool alias_is_ref = false;
    KG_ASSERT(alias_va != 0 && arena.overlaps_ref_or_noaccess_va(alias_va, 64, alias_is_ref),
              "private rw_alias_va of RO slab must be blocked from host DtoH reads");

    // Weakening shared RO slab chunk to RW must throw fail-closed
    KG_ASSERT_THROWS(arena.set_permissions(ros[0].id, KG_PERM_RW),
                     "set_permissions must refuse weakening shared RO slab chunk to RW");

    // Lazy drain on acquire_device_ctx_slot -> count drops to 0; next copy remaps cleanly; lock_ref drains again
    uint64_t dctx = arena.acquire_device_ctx_slot(nullptr);
    KG_ASSERT(dctx != 0 && arena.active_ro_rw_alias_count() == 0,
              "acquire_device_ctx_slot must drain RO rw_alias_va before kernel execution");
    arena.release_ctx_slot_in_flight(1);

    auto ro_after = arena.allocate_copy_dtod(src.data_ptr, 4096, KG_PERM_READ, "ro_remap", false);
    KG_ASSERT(arena.active_ro_rw_alias_count() == 1, "subsequent RO copy must remap rw_alias_va on demand");
    std::vector<uint32_t> rb2(1024, 0);
    arena.copy_dtoh(rb2.data(), ro_after.data_ptr, 4096);
    KG_ASSERT(rb2[0] == 0xCAFEBABEu && rb2[1023] == 0xCAFEBABEu, "remapped RO copy integrity mismatch");

    arena.lock_ref_regions_for_launch();
    KG_ASSERT(arena.active_ro_rw_alias_count() == 0,
              "lock_ref_regions_for_launch must lazily unmap drained RO rw_alias_va");
    arena.free_all_allocations();
}

void test_tier2_warm_va_cache_and_prot_none_sweep() {
    auto fake = std::make_shared<FakeCudaDriverAdapter>();
    VmmArena arena(0, /*enable_handle_caching=*/true, fake);
    arena.init();
    arena.set_slab_suballoc(true, 256ULL * 1024ULL);

    const size_t sz64 = 64ULL * 1024ULL * 1024ULL;
    auto a1 = arena.allocate(sz64, KG_PERM_RW, "t2_64m_a", false);
    const size_t gran_after_first = fake->live_granule_count();
    arena.free_allocation(a1.id);

    KG_ASSERT(arena.stats().cached_va_slots == 1, "freed 64 MiB Tier-2 block must enter warm VA cache");
    bool is_ref = false;
    KG_ASSERT(arena.overlaps_reserved_nonwritable_va(a1.data_ptr, 4096, is_ref) &&
                  arena.overlaps_ref_or_noaccess_va(a1.data_ptr, 4096, is_ref),
              "DMA reads/writes to idle cached Tier-2 VA block must be blocked");

    arena.lock_cached_tier2_blocks_noaccess();
    KG_ASSERT(fake->query_va_perms(a1.data_ptr) == KG_PERM_NONE,
              "lock_cached_tier2_blocks_noaccess must sweep idle blocks to PROT_NONE");

    auto a2 = arena.allocate(sz64, KG_PERM_RW, "t2_64m_b", false);
    KG_ASSERT(a2.data_ptr == a1.data_ptr && a2.va_base == a1.va_base &&
                  fake->query_va_perms(a2.data_ptr) == KG_PERM_RW &&
                  fake->live_granule_count() == gran_after_first &&
                  arena.stats().cached_va_slots == 0,
              "reusing cached Tier-2 VA block must restore RW with 0 new granules");
    arena.free_allocation(a2.id);

    // Ref ground-truth allocation must bypass warm VA cache on free
    auto ref_t2 = arena.allocate(4ULL * 1024ULL * 1024ULL, KG_PERM_READ, "gt_t2", true);
    arena.free_allocation(ref_t2.id);
    KG_ASSERT(arena.stats().cached_va_slots == 1, "ref Tier-2 allocation must NOT enter warm VA cache");

    // 256 MiB cache cap enforcement (5 x 64 MiB -> <= 4 cached slots)
    std::vector<VmmAllocation> bigs;
    for (int i = 0; i < 5; ++i) {
        bigs.push_back(arena.allocate(sz64, KG_PERM_RW, "cap_" + std::to_string(i), false));
    }
    for (const auto& b : bigs) arena.free_allocation(b.id);
    KG_ASSERT(arena.stats().cached_va_slots <= 4, "Tier-2 VA cache must cap at <= 256 MiB (4 x 64 MiB)");
    arena.free_all_allocations();
    KG_ASSERT(arena.stats().cached_va_slots == 0, "free_all_allocations must drain Tier-2 VA cache");
}

void test_external_regions_va_overlaps_and_dma_helpers() {
    auto fake = std::make_shared<FakeCudaDriverAdapter>();
    VmmArena arena(0, true, fake);
    arena.init();

    const uint64_t ep0 = arena.regions_epoch();
    auto rw = arena.allocate(4096, KG_PERM_RW, "rw_buf", false);
    const uint64_t ep1 = arena.regions_epoch();
    KG_ASSERT(ep1 > ep0, "allocate must bump regions_epoch");

    const uint64_t ext_ro = 0x500000000ULL;
    const uint64_t ext_ref = 0x600000000ULL;
    uint64_t id_ro = arena.register_external_region(ext_ro, 4096, KG_PERM_READ, "ext_ro", false);
    uint64_t id_ref = arena.register_external_region(ext_ref, 4096, KG_PERM_NONE, "ext_ref", true);
    const uint64_t ep2 = arena.regions_epoch();
    KG_ASSERT(ep2 > ep1, "register_external_region must bump regions_epoch");

    auto sorted = arena.cached_sorted_regions_ptr();
    KG_ASSERT(sorted != nullptr && sorted->epoch == ep2 && sorted->table.size() == 2 &&
                  sorted->ref_base == ext_ref && sorted->ref_end == ext_ref + 4096,
              "cached_sorted_regions_ptr must reflect RW + RO and exclude ref");

    bool is_ref = false;
    KG_ASSERT(!arena.overlaps_reserved_nonwritable_va(rw.data_ptr, 4096, is_ref),
              "in-bounds RW allocation must be writable");
    KG_ASSERT(arena.overlaps_reserved_nonwritable_va(rw.va_base, 64, is_ref) && !is_ref,
              "leading guard page must be non-writable");
    KG_ASSERT(arena.overlaps_reserved_nonwritable_va(ext_ro, 64, is_ref) && !is_ref,
              "RO external region must be non-writable");
    KG_ASSERT(arena.overlaps_reserved_nonwritable_va(ext_ref, 64, is_ref) && is_ref,
              "ref external region must report non-writable with out_is_ref=true");
    KG_ASSERT(arena.overlaps_ref_or_noaccess_va(ext_ref, 64, is_ref) && is_ref,
              "ref external region must block reads with out_is_ref=true");
    KG_ASSERT(!arena.overlaps_ref_or_noaccess_va(ext_ro, 64, is_ref),
              "RO external region must remain readable");

    // DMA helpers: copy_htod, copy_dtod, copy_dtoh, memset_zero
    auto dst = arena.allocate(4096, KG_PERM_RW, "dst_buf", false);
    std::vector<uint32_t> src_host(256, 0x12345678u);
    std::vector<uint32_t> dst_host(256, 0u);
    arena.copy_htod(rw.data_ptr, src_host.data(), 1024);
    arena.copy_dtod(dst.data_ptr, rw.data_ptr, 1024);
    arena.copy_dtoh(dst_host.data(), dst.data_ptr, 1024);
    KG_ASSERT(dst_host[0] == 0x12345678u && dst_host[255] == 0x12345678u, "copy_htod/dtod/dtoh mismatch");
    arena.memset_zero(dst.data_ptr, 1024);
    arena.copy_dtoh(dst_host.data(), dst.data_ptr, 1024);
    KG_ASSERT(dst_host[0] == 0u && dst_host[255] == 0u, "memset_zero must zero device memory");

    arena.unregister_external_region(id_ro);
    arena.unregister_external_region(id_ref);
    KG_ASSERT(arena.regions_epoch() > ep2, "unregister_external_region must bump regions_epoch");
    arena.free_all_allocations();
}

void test_guard_ctx_pool_standalone_slots_ring_and_cross_stream() {
    auto fake = std::make_shared<FakeCudaDriverAdapter>();
    fake->set_events_pending_until_sync(true);
    GuardCtxPool pool(fake);
    pool.init();

    // 1. Standalone chunk expansion past initial 1024 prewarmed slots (up to 16,384 slots)
    {
        std::unordered_set<uint64_t> seen;
        for (int i = 0; i < 1100; ++i) {
            uint64_t s = pool.acquire_ctx_slot(nullptr);
            KG_ASSERT(s != 0 && seen.insert(s).second,
                      "GuardCtxPool must expand beyond 1024 prewarmed slots without premature wrap");
        }
        pool.reset_ctx_pool_in_flight();
    }

    // 2. Concurrent in-flight release must not steal still-in-flight slot0
    {
        uint64_t s0 = pool.acquire_ctx_slot(nullptr);
        uint64_t s1 = pool.acquire_ctx_slot(nullptr);
        KG_ASSERT(s0 != s1, "concurrent acquires must yield distinct slots");
        pool.mark_ctx_slot_audited(s1, false, false);
        pool.release_ctx_slot_in_flight(1);
        uint64_t s2 = pool.acquire_ctx_slot(nullptr);
        KG_ASSERT(s2 != s0, "releasing 1 of 2 in-flight slots must not steal still-in-flight s0");
        pool.release_ctx_slot_in_flight(2);
    }

    // 3. Cross-stream stream_wait_event ordering when Stream B reuses Stream A's region epoch
    SortedRegionTable srt;
    srt.epoch = 10;
    srt.table.push_back(KGRegionDesc{0x300000000ULL, 4096, 4096, KG_PERM_RW, 1});
    KernelGuardCtx h{};

    void* sA = reinterpret_cast<void*>(0xAA01ULL);
    void* sB = reinterpret_cast<void*>(0xBB02ULL);
    uint64_t d1 = pool.acquire_ctx_slot(sA);
    pool.upload_ctx(d1, h, srt, sA);
    uint64_t d2 = pool.acquire_ctx_slot(sB);
    pool.upload_ctx(d2, h, srt, sB);
    auto waits = fake->stream_wait_events();
    KG_ASSERT(waits.size() == 1 && waits[0].first == sB && waits[0].second != 0,
              "cross-stream region-table reuse must enqueue cuStreamWaitEvent on Stream B");
    pool.reset_ctx_pool_in_flight();

    // 4. 40 normal epochs saturate 32 normal slots -> event_synchronize called before overwrite
    fake->reset_counters();
    for (int i = 0; i < 40; ++i) {
        srt.epoch = 100ULL + static_cast<uint64_t>(i);
        srt.table[0].base = 0x400000000ULL + static_cast<uint64_t>(i) * 8192ULL;
        uint64_t dc = pool.acquire_ctx_slot(sA);
        pool.upload_ctx(dc, h, srt, sA);
        pool.reset_ctx_pool_in_flight();
    }
    KG_ASSERT(fake->event_sync_calls() > 0,
              "32-slot normal region ring wrap with pending events must synchronize before overwrite");

    // 5. CUDA Graph stream capture after 40 normal epochs: zero event_query/event_sync/mem_alloc/sync_ctx,
    //    distinct persistent HtoD staging buffers, and per-capture_id HtoD on same stream pointer!
    void* cap_s = reinterpret_cast<void*>(0xCAFE1234ULL);
    fake->reset_counters();
    fake->set_stream_capturing(cap_s, true);
    std::vector<uint64_t> cap_dctxs;
    for (int i = 0; i < 20; ++i) {
        uint64_t dg = pool.acquire_ctx_slot(cap_s);
        pool.upload_ctx(dg, h, srt, cap_s);
        cap_dctxs.push_back(dg);
    }
    const size_t htod_g1 = fake->captured_htod_sources().size();
    fake->set_stream_capturing(cap_s, false);

    // Second capture on SAME stream at SAME epoch must emit its own region-table HtoD!
    fake->set_stream_capturing(cap_s, true);
    uint64_t dg2 = pool.acquire_ctx_slot(cap_s);
    pool.upload_ctx(dg2, h, srt, cap_s);
    cap_dctxs.push_back(dg2);
    const size_t htod_g2 = fake->captured_htod_sources().size();
    fake->set_stream_capturing(cap_s, false);

    KG_ASSERT(fake->event_query_calls_during_capture() == 0 &&
                  fake->event_sync_calls_during_capture() == 0 &&
                  fake->mem_alloc_calls_during_capture() == 0 &&
                  fake->synchronize_context_calls() == 0,
              "CUDA Graph capture must never call event_query/event_sync/mem_alloc/sync_ctx");
    KG_ASSERT(htod_g1 >= 21 && (htod_g2 - htod_g1) >= 2,
              "2nd capture on same stream must emit its own region-table HtoD keyed by capture_id");
    std::unordered_set<const void*> uniq_ptrs;
    for (const auto& pr : fake->captured_htod_sources()) uniq_ptrs.insert(pr.first);
    KG_ASSERT(uniq_ptrs.size() == fake->captured_htod_sources().size(),
              "CUDA Graph HtoD staging pointers must be distinct persistent buffers (zero UAF)");
    for (uint64_t d : cap_dctxs) pool.release_graph_ctx_slot(d);
    KG_ASSERT(pool.pinned_graph_ctx_slot_count() == 0 && pool.pinned_graph_region_slot_count() == 0,
              "releasing captured graph ctx slots must reclaim 100% of ctx and region pins");

    // 6. Rebinding 1 pinned graph dctx across 40 epochs must NOT leak region slots + 50-cycle pin/release
    {
        uint64_t gctx = pool.acquire_ctx_slot(nullptr, /*force_graph_pin=*/true);
        for (int e = 0; e < 40; ++e) {
            srt.epoch = 500ULL + static_cast<uint64_t>(e);
            pool.invalidate_ctx_slot_cache(gctx);
            pool.upload_ctx(gctx, h, srt, nullptr, /*force_graph_pin=*/true);
            KG_ASSERT(pool.pinned_graph_region_slot_count() == 1,
                      "rebinding graph dctx across epochs must unpin previous region slot");
        }
        pool.release_graph_ctx_slot(gctx);
        KG_ASSERT(pool.pinned_graph_ctx_slot_count() == 0 && pool.pinned_graph_region_slot_count() == 0,
                  "all graph pins must return to 0");

        for (int cyc = 0; cyc < 50; ++cyc) {
            uint64_t c = pool.acquire_ctx_slot(nullptr, true);
            pool.upload_ctx(c, h, srt, nullptr, true);
            KG_ASSERT(pool.pinned_graph_ctx_slot_count() == 1 && pool.pinned_graph_region_slot_count() == 1,
                      "cycle pin counts mismatch");
            pool.release_graph_ctx_slot(c);
        }
    }

    // 7. Pinning 32 distinct graph epochs fills dedicated graph pool without starving normal launches
    {
        std::vector<uint64_t> g_ctxs;
        for (int g = 0; g < 32; ++g) {
            srt.epoch = 1000ULL + static_cast<uint64_t>(g);
            uint64_t gc = pool.acquire_ctx_slot(nullptr, true);
            pool.upload_ctx(gc, h, srt, nullptr, true);
            g_ctxs.push_back(gc);
        }
        srt.epoch = 1032ULL;
        uint64_t gc33 = pool.acquire_ctx_slot(nullptr, true);
        KG_ASSERT_THROWS(pool.upload_ctx(gc33, h, srt, nullptr, true),
                         "33rd distinct graph epoch must throw without stealing normal region slots");
        pool.release_graph_ctx_slot(gc33);

        // Normal launches still work cleanly
        uint64_t nctx = pool.acquire_ctx_slot(nullptr, false);
        pool.upload_ctx(nctx, h, srt, nullptr, false);
        pool.release_ctx_slot_in_flight(1);
        for (uint64_t gc : g_ctxs) pool.release_graph_ctx_slot(gc);
        KG_ASSERT(pool.pinned_graph_region_slot_count() == 0, "cleanup failed");
    }
}

void test_guard_ctx_pool_diff_upload_elision_and_sanitization() {
    auto fake = std::make_shared<FakeCudaDriverAdapter>();
    GuardCtxPool pool(fake);
    pool.init();

    SortedRegionTable srt;
    srt.epoch = 1;
    srt.table.push_back(KGRegionDesc{0x100000ULL, 4096, 4096, KG_PERM_RW, 1});

    KernelGuardCtx hctx{};
    assemble_guard_ctx_from_sorted(hctx, srt.table, 0, 0, LaunchPolicy{50000000ULL, KG_DEFAULT_STRIDE_MASK}, 1024u);

    // 1. Initial upload -> clean audit -> stable slot-0 reuse takes SkipAll
    uint64_t d0 = pool.acquire_ctx_slot(nullptr);
    pool.upload_ctx(d0, hctx, srt, nullptr);
    KernelGuardCtx dl{};
    pool.download_ctx_header(d0, dl, nullptr);
    KG_ASSERT(dl.fault_bitmap == 0u && dl.grid_start_gtimer == 0ULL, "expected clean header");

    // Mutate smem_limit directly on device WITHOUT invalidating cache -> SkipAll skips overwrite,
    // proving SkipAll elision actually executed!
    const uint32_t sentinel_smem = 7777u;
    fake->memcpy_htod(d0 + ctx_off::SMEM_LIMIT, &sentinel_smem, sizeof(sentinel_smem), nullptr);
    uint64_t d1 = pool.acquire_ctx_slot(nullptr);
    KG_ASSERT(d1 == d0, "expected stable slot-0 reuse on idle pool");
    pool.upload_ctx(d1, hctx, srt, nullptr);
    uint32_t observed_smem = 0;
    fake->memcpy_dtoh(&observed_smem, d1 + ctx_off::SMEM_LIMIT, sizeof(observed_smem), nullptr);
    KG_ASSERT(observed_smem == sentinel_smem,
              "identical clean slot must elide upload via SkipAll");

    // 2. invalidate_ctx_slot_cache prevents stale SkipAll and forces full 1280B upload
    pool.download_ctx_header(d1, dl, nullptr);
    pool.invalidate_ctx_slot_cache(d1);
    uint64_t d2 = pool.acquire_ctx_slot(nullptr);
    pool.upload_ctx(d2, hctx, srt, nullptr);
    fake->memcpy_dtoh(&observed_smem, d2 + ctx_off::SMEM_LIMIT, sizeof(observed_smem), nullptr);
    KG_ASSERT(observed_smem == 1024u,
              "invalidate_ctx_slot_cache must force full re-upload of smem_limit=1024");

    // 3. Watchdog writes grid_start_gtimer != 0 (no fault) -> next identical upload takes Header64Only
    const uint64_t fake_ts = 0x123456789ULL;
    fake->memcpy_htod(d2 + ctx_off::GRID_START_GTIMER, &fake_ts, 8, nullptr);
    pool.download_ctx_header(d2, dl, nullptr);
    KG_ASSERT(dl.grid_start_gtimer == fake_ts && dl.fault_bitmap == 0u, "expected grid_start_gtimer readback");

    // Stamp sentinel in RO metadata [64..1279]: Header64Only MUST zero [0..63] WITHOUT overwriting [64..1279]!
    fake->memcpy_htod(d2 + ctx_off::SMEM_LIMIT, &sentinel_smem, sizeof(sentinel_smem), nullptr);
    uint64_t d3 = pool.acquire_ctx_slot(nullptr);
    pool.upload_ctx(d3, hctx, srt, nullptr);
    KernelGuardCtx check{};
    fake->memcpy_dtoh(&check, d3, sizeof(KernelGuardCtx), nullptr);
    KG_ASSERT(check.grid_start_gtimer == 0ULL && check.smem_limit == sentinel_smem,
              "Header64Only must reset 64B header (grid_start_gtimer=0) without rewriting [64..1279]");

    // 4. Faulted slot sanitization on download_ctx_header + full re-upload on changed metadata
    KernelGuardCtx fault_hdr{};
    fault_hdr.fault_bitmap = KG_FAULT_GLOBAL_WRITE_OOB;
    fault_hdr.fault_count = 1;
    fault_hdr.abort_flag = 1;
    fake->memcpy_htod(d3, &fault_hdr, 64, nullptr);
    pool.download_ctx_header(d3, dl, nullptr);
    KG_ASSERT(dl.fault_bitmap == KG_FAULT_GLOBAL_WRITE_OOB && dl.abort_flag == 1,
              "download_ctx_header must return fault header");
    KernelGuardCtx post_clean{};
    fake->memcpy_dtoh(&post_clean, d3, 64, nullptr);
    KG_ASSERT(post_clean.fault_bitmap == 0u && post_clean.abort_flag == 0u && post_clean.fault_count == 0u,
              "faulted unpinned slot header must be sanitized to 0 on device");

    hctx.smem_limit = 2048u;
    uint64_t d4 = pool.acquire_ctx_slot(nullptr);
    pool.upload_ctx(d4, hctx, srt, nullptr);
    fake->memcpy_dtoh(&check, d4, sizeof(KernelGuardCtx), nullptr);
    KG_ASSERT(check.fault_bitmap == 0u && check.smem_limit == 2048u,
              "post-fault upload with updated metadata must write full 1280B");
    pool.release_ctx_slot_in_flight(1);
}

void test_guard_ctx_pool_audit_batch_clean_faulted_and_dead_context() {
    auto fake = std::make_shared<FakeCudaDriverAdapter>();
    GuardCtxPool pool(fake);
    pool.init();

    SortedRegionTable srt;
    srt.epoch = 1;
    srt.table.push_back(KGRegionDesc{0x100000ULL, 4096, 4096, KG_PERM_RW, 1});
    KernelGuardCtx hctx{};
    assemble_guard_ctx_from_sorted(hctx, srt.table, 0, 0);

    // 1. Empty / null-only batch returns clean report
    FaultReport empty_rep = pool.audit_batch({0ULL, 0ULL}, nullptr);
    KG_ASSERT(empty_rep.is_clean() && empty_rep.fault_bitmap == 0u, "empty batch must be clean");

    // 2. Pipelined batch (6 slots <= 20): all clean
    std::vector<uint64_t> slots6;
    for (int i = 0; i < 6; ++i) {
        uint64_t s = pool.acquire_ctx_slot(nullptr);
        pool.upload_ctx(s, hctx, srt, nullptr);
        slots6.push_back(s);
    }
    FaultReport clean6 = pool.audit_batch(slots6, nullptr);
    KG_ASSERT(clean6.is_clean() && clean6.fault_bitmap == 0u && clean6.fault_count == 0u,
              "6-slot clean pipelined batch must pass");

    // 3. Pipelined batch with mixed fault_bitmap + atomic-free fault_flags[16] faults
    slots6.clear();
    for (int i = 0; i < 6; ++i) {
        uint64_t s = pool.acquire_ctx_slot(nullptr);
        pool.upload_ctx(s, hctx, srt, nullptr);
        slots6.push_back(s);
    }
    KernelGuardCtx f1{};
    f1.fault_bitmap = KG_FAULT_GLOBAL_READ_OOB;
    f1.fault_count = 2;
    f1.first_fault_addr = 0x100FFCULL;
    f1.first_fault_pc_id = 11;
    f1.abort_flag = 1;
    fake->memcpy_htod(slots6[1], &f1, 64, nullptr);

    KernelGuardCtx f4{};
    f4.fault_flags[9] = 1; // KG_FAULT_LOCAL_OOB via atomic-free byte flag
    f4.first_fault_addr = 0x200000ULL;
    f4.first_fault_pc_id = 99;
    f4.abort_flag = 1;
    fake->memcpy_htod(slots6[4], &f4, 64, nullptr);

    FaultReport mix6 = pool.audit_batch(slots6, nullptr);
    KG_ASSERT(!mix6.is_clean() &&
                  mix6.fault_bitmap == (KG_FAULT_GLOBAL_READ_OOB | KG_FAULT_LOCAL_OOB) &&
                  mix6.fault_count == 3u &&
                  mix6.first_fault_addr == 0x100FFCULL &&
                  mix6.first_fault_pc_id == 11u &&
                  mix6.abort_flag == 1u,
              "pipelined audit_batch must aggregate both bitmap and fault_flags and preserve first fault");

    // Verify BOTH faulted slots were sanitized on device
    KernelGuardCtx post1{}, post4{};
    fake->memcpy_dtoh(&post1, slots6[1], 64, nullptr);
    fake->memcpy_dtoh(&post4, slots6[4], 64, nullptr);
    KG_ASSERT(effective_fault_bitmap(post1) == 0u && effective_fault_bitmap(post4) == 0u,
              "audit_batch must sanitize all faulted unpinned slots on device");

    // 4. Large non-pipelined batch (24 slots > 20)
    std::vector<uint64_t> slots24;
    for (int i = 0; i < 24; ++i) {
        uint64_t s = pool.acquire_ctx_slot(nullptr);
        pool.upload_ctx(s, hctx, srt, nullptr);
        slots24.push_back(s);
    }
    KernelGuardCtx f20{};
    f20.fault_bitmap = KG_FAULT_TIMEOUT;
    f20.fault_count = 1;
    f20.abort_flag = 1;
    fake->memcpy_htod(slots24[20], &f20, 64, nullptr);
    FaultReport rep24 = pool.audit_batch(slots24, nullptr);
    KG_ASSERT(!rep24.is_clean() && rep24.has_hang_or_deadlock() &&
                  (rep24.fault_bitmap & KG_FAULT_TIMEOUT) != 0,
              "non-pipelined 24-slot audit_batch must detect timeout fault");

    // 5. Dead CUDA context sync failure -> context_alive == false, !is_clean()
    uint64_t d_dead = pool.acquire_ctx_slot(nullptr);
    pool.upload_ctx(d_dead, hctx, srt, nullptr);
    fake->set_sync_error_code(700); // CUDA_ERROR_ILLEGAL_ADDRESS
    FaultReport dead_rep = pool.audit_batch({d_dead}, nullptr);
    fake->set_sync_error_code(0);
    KG_ASSERT(!dead_rep.context_alive && !dead_rep.is_clean(),
              "audit_batch must report context_alive==false when stream sync fails");
}

} // namespace

int main() {
    return kernelguard::test::run_suite("kg_vmm_ctx_pool_test", {
        {"tier2_guard_pages_ref_locking_handle_cap_and_oom_rollback", test_tier2_guard_pages_ref_locking_handle_cap_and_oom_rollback},
        {"tier1_redzoned_slab_pool_reuse_and_ro_dual_mapping", test_tier1_redzoned_slab_pool_reuse_and_ro_dual_mapping},
        {"tier2_warm_va_cache_and_prot_none_sweep", test_tier2_warm_va_cache_and_prot_none_sweep},
        {"external_regions_va_overlaps_and_dma_helpers", test_external_regions_va_overlaps_and_dma_helpers},
        {"guard_ctx_pool_standalone_slots_ring_and_cross_stream", test_guard_ctx_pool_standalone_slots_ring_and_cross_stream},
        {"guard_ctx_pool_diff_upload_elision_and_sanitization", test_guard_ctx_pool_diff_upload_elision_and_sanitization},
        {"guard_ctx_pool_audit_batch_clean_faulted_and_dead_context", test_guard_ctx_pool_audit_batch_clean_faulted_and_dead_context},
    });
}
