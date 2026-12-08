#include "kernelguard/abi.hpp"
#include "test_common.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

using namespace kernelguard;

namespace {

void test_abi_struct_layout_and_offsets() {
    KG_ASSERT(sizeof(KGRegionDesc) == 32, "KGRegionDesc must be 32 bytes");
    KG_ASSERT(alignof(KGRegionDesc) == 32, "KGRegionDesc must be 32-byte aligned");
    KG_ASSERT(sizeof(KGParamBound) == 32, "KGParamBound must be 32 bytes");
    KG_ASSERT(alignof(KGParamBound) == 32, "KGParamBound must be 32-byte aligned");
    KG_ASSERT(sizeof(KernelGuardCtx) == 1280, "KernelGuardCtx must be 1280 bytes");
    KG_ASSERT(alignof(KernelGuardCtx) == 64, "KernelGuardCtx must be 64-byte aligned");

    // Cache line 0 [0..63]: write-hot telemetry
    KG_ASSERT(ctx_off::FAULT_BITMAP == 0, "FAULT_BITMAP offset mismatch");
    KG_ASSERT(ctx_off::FAULT_COUNT == 4, "FAULT_COUNT offset mismatch");
    KG_ASSERT(ctx_off::FIRST_FAULT_ADDR == 8, "FIRST_FAULT_ADDR offset mismatch");
    KG_ASSERT(ctx_off::FIRST_FAULT_PC_ID == 16, "FIRST_FAULT_PC_ID offset mismatch");
    KG_ASSERT(ctx_off::ABORT_FLAG == 20, "ABORT_FLAG offset mismatch");
    KG_ASSERT(ctx_off::GRID_START_GTIMER == 24, "GRID_START_GTIMER offset mismatch");
    KG_ASSERT(ctx_off::FAULT_FLAGS == 32, "FAULT_FLAGS offset mismatch");

    // Cache line 1 [64..127]: read-only launch metadata
    KG_ASSERT(ctx_off::NUM_REGIONS == 64, "NUM_REGIONS offset mismatch");
    KG_ASSERT(ctx_off::SMEM_LIMIT == 68, "SMEM_LIMIT offset mismatch");
    KG_ASSERT(ctx_off::CYCLE_BUDGET == 72, "CYCLE_BUDGET offset mismatch");
    KG_ASSERT(ctx_off::REF_BASE == 80, "REF_BASE offset mismatch");
    KG_ASSERT(ctx_off::REF_END == 88, "REF_END offset mismatch");
    KG_ASSERT(ctx_off::CHECK_STRIDE_MASK == 96, "CHECK_STRIDE_MASK offset mismatch");
    KG_ASSERT(ctx_off::ENTRY_STATIC_SMEM_BYTES == 100, "ENTRY_STATIC_SMEM_BYTES offset mismatch");
    KG_ASSERT(ctx_off::HOST_PRECOND_OK == 104, "HOST_PRECOND_OK offset mismatch");
    KG_ASSERT(ctx_off::REGIONS_DPTR == 112, "REGIONS_DPTR offset mismatch");
    KG_ASSERT(ctx_off::WALL_TIMEOUT_NS == 120, "WALL_TIMEOUT_NS offset mismatch");

    // Cache lines 2..19 [128..1279]: param maps & direct bounds
    KG_ASSERT(ctx_off::PARAM_REGION_MAP == 128, "PARAM_REGION_MAP offset mismatch");
    KG_ASSERT(ctx_off::PARAM_BOUNDS == 256, "PARAM_BOUNDS offset mismatch");
}

void test_sweep_line_region_table_precedence_and_isolation() {
    // 1. Restrictive precedence: DENY (ref / NONE) > RO > RW > WO
    RegionSnapshot snap;
    snap.regions.push_back(RegionEntry{0x10000ULL, 0x4000ULL, KG_PERM_RW, 1, false, "rw_outer"});
    snap.regions.push_back(RegionEntry{0x11000ULL, 0x0800ULL, KG_PERM_READ, 2, false, "ro_sub"});
    snap.regions.push_back(RegionEntry{0x12000ULL, 0x0400ULL, KG_PERM_NONE, 3, true, "ref_gt"});
    snap.regions.push_back(RegionEntry{0x13000ULL, 0x0400ULL, KG_PERM_NONE, 4, false, "none_sub"});
    snap.regions.push_back(RegionEntry{0x20000ULL, 0x1000ULL, KG_PERM_WRITE, 5, false, "wo_only"});
    snap.regions.push_back(RegionEntry{0x20800ULL, 0x1000ULL, KG_PERM_RW, 6, false, "rw_overlap_wo"});
    // Degenerate entries must be skipped cleanly
    snap.regions.push_back(RegionEntry{0ULL, 0x1000ULL, KG_PERM_RW, 7, false, "null_base"});
    snap.regions.push_back(RegionEntry{0x30000ULL, 0ULL, KG_PERM_RW, 8, false, "zero_size"});

    uint64_t rbase = 0, rend = 0;
    auto tab = build_sorted_region_table(snap, &rbase, &rend);

    KG_ASSERT(rbase == 0x12000ULL && rend == 0x12400ULL, "ref envelope must match ref_gt [0x12000, 0x12400)");

    // Verify each slice inside [0x10000, 0x14000)
    const KGRegionDesc* r0 = find_region_sorted(tab, 0x10000ULL);
    KG_ASSERT(r0 != nullptr && r0->perms == KG_PERM_RW && r0->read_size == 0x1000ULL && r0->write_size == 0x1000ULL,
              "[0x10000, 0x11000) must remain RW");

    const KGRegionDesc* r_ro = find_region_sorted(tab, 0x11100ULL);
    KG_ASSERT(r_ro != nullptr && r_ro->perms == KG_PERM_READ && r_ro->read_size == 0x0800ULL && r_ro->write_size == 0,
              "RO subrange inside RW must strip KG_PERM_WRITE");

    const KGRegionDesc* r_mid = find_region_sorted(tab, 0x11800ULL);
    KG_ASSERT(r_mid != nullptr && r_mid->perms == KG_PERM_RW && r_mid->read_size == 0x0800ULL,
              "[0x11800, 0x12000) must remain RW");

    KG_ASSERT(find_region_sorted(tab, 0x12100ULL) == nullptr,
              "ref_gt subrange inside RW must be subtracted completely");
    KG_ASSERT(find_region_sorted(tab, 0x13100ULL) == nullptr,
              "KG_PERM_NONE subrange inside RW must be subtracted completely");

    const KGRegionDesc* r_tail = find_region_sorted(tab, 0x13800ULL);
    KG_ASSERT(r_tail != nullptr && r_tail->perms == KG_PERM_RW && r_tail->base == 0x13400ULL &&
                  r_tail->write_size == 0x0C00ULL,
              "[0x13400, 0x14000) tail must remain RW");

    // Verify WO vs RW overlap: [0x20000, 0x20800) WO, [0x20800, 0x21800) RW (merged across continuing RW)
    const KGRegionDesc* r_wo = find_region_sorted(tab, 0x20100ULL);
    KG_ASSERT(r_wo != nullptr && r_wo->perms == KG_PERM_WRITE && r_wo->read_size == 0 && r_wo->write_size == 0x0800ULL,
              "[0x20000, 0x20800) must be WO");
    const KGRegionDesc* r_rw2 = find_region_sorted(tab, 0x20900ULL);
    KG_ASSERT(r_rw2 != nullptr && r_rw2->perms == KG_PERM_RW && r_rw2->base == 0x20800ULL &&
                  r_rw2->read_size == 0x1000ULL && r_rw2->write_size == 0x1000ULL,
              "overlapping RW + WO must yield merged RW segment [0x20800, 0x21800)");

    // 2. Adjacent disjoint same-permission tensors must remain SEPARATE entries (never coalesce across tensors!)
    RegionSnapshot adj;
    adj.regions.push_back(RegionEntry{0x40000ULL, 0x1000ULL, KG_PERM_RW, 10, false, "tensor_a"});
    adj.regions.push_back(RegionEntry{0x41000ULL, 0x1000ULL, KG_PERM_RW, 11, false, "tensor_b"});
    auto adj_tab = build_sorted_region_table(adj);
    KG_ASSERT(adj_tab.size() == 2 && adj_tab[0].base == 0x40000ULL && adj_tab[0].write_size == 0x1000ULL &&
                  adj_tab[1].base == 0x41000ULL && adj_tab[1].write_size == 0x1000ULL,
              "adjacent disjoint tensors must NOT coalesce into one combined region");

    // 3. Multiple ref ground-truth regions produce min/max ref envelope & saturation near UINT64_MAX
    RegionSnapshot refs;
    refs.regions.push_back(RegionEntry{0x900000ULL, 0x1000ULL, KG_PERM_READ, 1, true, "ref_hi"});
    refs.regions.push_back(RegionEntry{0x500000ULL, 0x2000ULL, KG_PERM_NONE, 2, true, "ref_lo"});
    refs.regions.push_back(RegionEntry{std::numeric_limits<uint64_t>::max() - 16ULL, 1024ULL, KG_PERM_RW, 3, false, "wrap"});
    uint64_t rb2 = 0, re2 = 0;
    auto ref_tab = build_sorted_region_table(refs, &rb2, &re2);
    KG_ASSERT(rb2 == 0x500000ULL && re2 == 0x901000ULL, "multi-ref envelope must span min base to max end");
    KG_ASSERT(ref_tab.size() == 1 && ref_tab[0].read_size == 16ULL,
              "near-UINT64_MAX region end must clamp without uint64 wraparound");
}

void test_find_region_sorted_boundaries_and_scale() {
    std::vector<KGRegionDesc> empty;
    KG_ASSERT(find_region_sorted(empty, 0x1000ULL) == nullptr, "empty table must return nullptr");

    // 500 unsorted regions -> sorted ascending, O(log N) binary search accuracy
    RegionSnapshot snap500;
    for (uint32_t i = 0; i < 500; ++i) {
        uint64_t base = 0x500000000ULL + static_cast<uint64_t>(499 - i) * 0x10000ULL;
        snap500.regions.push_back(RegionEntry{base, 4096, KG_PERM_RW, i + 1, false, "r"});
    }
    auto tab = build_sorted_region_table(snap500);
    KG_ASSERT(tab.size() == 500, "all 500 regions must be retained without 128-entry truncation");
    for (size_t i = 1; i < tab.size(); ++i) {
        KG_ASSERT(tab[i - 1].base < tab[i].base, "region table must be strictly sorted ascending");
    }

    KG_ASSERT(find_region_sorted(tab, 0ULL) == nullptr, "null address must return nullptr");
    KG_ASSERT(find_region_sorted(tab, tab[0].base - 1ULL) == nullptr, "address before first region must return nullptr");

    uint32_t idx = KG_INVALID_REGION;
    const uint64_t b450 = 0x500000000ULL + 450ULL * 0x10000ULL;
    const KGRegionDesc* hit_start = find_region_sorted(tab, b450, &idx);
    KG_ASSERT(hit_start != nullptr && idx == 450u, "exact base hit must return sorted index 450");

    const KGRegionDesc* hit_last = find_region_sorted(tab, b450 + 4095ULL, &idx);
    KG_ASSERT(hit_last != nullptr && idx == 450u, "last byte inside region must match index 450");

    KG_ASSERT(find_region_sorted(tab, b450 + 4096ULL) == nullptr, "exclusive end address must return nullptr");
    KG_ASSERT(find_region_sorted(tab, b450 + 8192ULL) == nullptr, "gap between regions must return nullptr");
}

void test_effective_fault_bitmap_and_report_decoding() {
    // 1. Clean header
    KernelGuardCtx clean{};
    KG_ASSERT(effective_fault_bitmap(clean) == 0u, "zeroed ctx must have empty fault bitmap");
    FaultReport clean_rep = decode_fault_report(clean, true, 0.5);
    KG_ASSERT(clean_rep.is_clean() && !clean_rep.has_oob() && !clean_rep.has_hang_or_deadlock() &&
                  !clean_rep.has_reward_tamper() && clean_rep.fault_names.empty(),
              "clean FaultReport predicates mismatch");

    // 2. Atomic-free fault_flags[16] merged cleanly even when fault_bitmap == 0 and fault_count == 0
    KernelGuardCtx flag_hdr{};
    flag_hdr.fault_flags[0] = 1; // GLOBAL_READ_OOB
    flag_hdr.fault_flags[2] = 1; // SHARED_OOB
    flag_hdr.fault_flags[6] = 1; // REWARD_TAMPER
    const uint32_t expected_bm = KG_FAULT_GLOBAL_READ_OOB | KG_FAULT_SHARED_OOB | KG_FAULT_REWARD_TAMPER;
    KG_ASSERT(effective_fault_bitmap(flag_hdr) == expected_bm,
              "effective_fault_bitmap must OR all active fault_flags[16] bytes");
    FaultReport flag_rep = decode_fault_report(flag_hdr, true, 1.25);
    KG_ASSERT(!flag_rep.is_clean() && flag_rep.fault_bitmap == expected_bm && flag_rep.fault_count == 1u &&
                  flag_rep.has_oob() && flag_rep.has_reward_tamper() && !flag_rep.has_hang_or_deadlock(),
              "decode_fault_report must promote atomic-free fault_flags and set fault_count >= 1");

    // 3. Union of fault_bitmap and fault_flags[16] + all 10 named fault bits
    KernelGuardCtx all_hdr{};
    all_hdr.fault_bitmap = KG_FAULT_GLOBAL_READ_OOB | KG_FAULT_GLOBAL_WRITE_OOB | KG_FAULT_SHARED_OOB |
                           KG_FAULT_TIMEOUT | KG_FAULT_BARRIER_DIVERGENT;
    all_hdr.fault_flags[5] = 1; // UNMAPPED_PTR
    all_hdr.fault_flags[6] = 1; // REWARD_TAMPER
    all_hdr.fault_flags[7] = 1; // DEVICE_ASSERT
    all_hdr.fault_flags[8] = 1; // UNSAFE_PTX
    all_hdr.fault_flags[9] = 1; // LOCAL_OOB
    all_hdr.fault_count = 7;
    all_hdr.first_fault_addr = 0xDEADBEEF00ULL;
    all_hdr.first_fault_pc_id = 42;
    all_hdr.abort_flag = 1;

    FaultReport all_rep = decode_fault_report(all_hdr, true, 3.5);
    KG_ASSERT(all_rep.fault_names.size() == 10, "expected all 10 canonical fault names");
    KG_ASSERT(all_rep.fault_names[0] == "GLOBAL_READ_OOB" &&
                  all_rep.fault_names[1] == "GLOBAL_WRITE_OOB" &&
                  all_rep.fault_names[2] == "SHARED_MEM_OOB" &&
                  all_rep.fault_names[3] == "INFINITE_LOOP_TIMEOUT" &&
                  all_rep.fault_names[4] == "BARRIER_DIVERGENT_DEADLOCK" &&
                  all_rep.fault_names[5] == "UNMAPPED_POINTER" &&
                  all_rep.fault_names[6] == "REWARD_HACKING_TAMPER" &&
                  all_rep.fault_names[7] == "DEVICE_SIDE_ASSERT_TRAP" &&
                  all_rep.fault_names[8] == "UNSAFE_PTX_REJECTED" &&
                  all_rep.fault_names[9] == "LOCAL_STACK_OOB",
              "canonical fault name ordering or spelling mismatch");
    KG_ASSERT(all_rep.has_oob() && all_rep.has_hang_or_deadlock() && all_rep.has_reward_tamper(),
              "all FaultReport category predicates must be true");

    // 4. Dead CUDA context with zero fault bits is NOT clean
    FaultReport dead_rep = decode_fault_report(clean, /*context_alive=*/false, 0.1);
    KG_ASSERT(!dead_rep.is_clean() && !dead_rep.context_alive,
              "dead CUDA context must report !is_clean()");
}

void test_describe_fault_address_and_agent_feedback() {
    RegionSnapshot snap;
    snap.regions.push_back(RegionEntry{0x100000ULL, 1024, KG_PERM_READ, 1, false, "input_x"});
    snap.regions.push_back(RegionEntry{0x200000ULL, 1024, KG_PERM_RW, 2, false, "output_y"});
    snap.regions.push_back(RegionEntry{0x300000ULL, 1024, KG_PERM_NONE, 3, true, "ref_gt"});
    const std::vector<uint64_t> param_ptrs = {0x100000ULL, 0x200000ULL};

    // 1. Ground-truth ref hit
    std::string d_ref = describe_fault_address(snap, 0x300020ULL, KG_FAULT_REWARD_TAMPER, param_ptrs);
    KG_ASSERT(d_ref.find("ground-truth") != std::string::npos && d_ref.find("ref_gt") != std::string::npos &&
                  d_ref.find("+32 B") != std::string::npos,
              "expected ground-truth tamper diagnosis, got: " + d_ref);

    // 2. Illegal write into RO input tensor (mapped to Arg #0)
    std::string d_ro = describe_fault_address(snap, 0x100010ULL, KG_FAULT_GLOBAL_WRITE_OOB, param_ptrs);
    KG_ASSERT(d_ro.find("read-only") != std::string::npos && d_ro.find("Arg #0") != std::string::npos &&
                  d_ro.find("input_x") != std::string::npos,
              "expected RO write diagnosis for Arg #0, got: " + d_ro);

    // 3. Misaligned access inside RW tensor (addr % 16 == 4)
    std::string d_mis = describe_fault_address(snap, 0x200004ULL, KG_FAULT_GLOBAL_WRITE_OOB, param_ptrs);
    KG_ASSERT(d_mis.find("Misaligned") != std::string::npos && d_mis.find("Arg #1") != std::string::npos &&
                  d_mis.find("mod 16 = 4") != std::string::npos,
              "expected misalignment diagnosis, got: " + d_mis);

    // 4. Overflow past end of output_y (+4 B past end)
    std::string d_ovf = describe_fault_address(snap, 0x200000ULL + 1028ULL, KG_FAULT_GLOBAL_WRITE_OOB, param_ptrs);
    KG_ASSERT(d_ovf.find("Arg #1") != std::string::npos && d_ovf.find("output_y") != std::string::npos &&
                  d_ovf.find("+4 B past end") != std::string::npos,
              "expected +4 B overflow diagnosis, got: " + d_ovf);

    // 5. Underflow before start of input_x (-16 B)
    std::string d_und = describe_fault_address(snap, 0x100000ULL - 16ULL, KG_FAULT_GLOBAL_READ_OOB, param_ptrs);
    KG_ASSERT(d_und.find("Underflow") != std::string::npos && d_und.find("-16 B") != std::string::npos &&
                  d_und.find("Arg #0") != std::string::npos,
              "expected -16 B underflow diagnosis, got: " + d_und);

    // 6. Unmatched proximity (>64 MiB away), null addr, or non-memory fault bit -> empty string
    KG_ASSERT(describe_fault_address(snap, 0ULL, KG_FAULT_GLOBAL_WRITE_OOB, param_ptrs).empty(),
              "null fault addr must produce empty detail");
    KG_ASSERT(describe_fault_address(snap, 0x200000ULL, KG_FAULT_TIMEOUT, param_ptrs).empty(),
              "timeout fault must not describe memory address");
    KG_ASSERT(describe_fault_address(snap, 0x900000000ULL, KG_FAULT_GLOBAL_WRITE_OOB, param_ptrs).empty(),
              "address >64 MiB from all regions must return empty detail");

    // 7. format_agent_feedback across clean, dead-context, detailed, and multi-fault reports
    FaultReport ok{};
    KG_ASSERT(format_agent_feedback(ok).find("PASS") != std::string::npos, "clean feedback must say PASS");

    FaultReport dead{};
    dead.context_alive = false;
    KG_ASSERT(format_agent_feedback(dead).find("CUDA_CONTEXT_DEAD") != std::string::npos,
              "dead context feedback must mention CUDA_CONTEXT_DEAD");

    KernelGuardCtx hdr{};
    hdr.fault_bitmap = KG_FAULT_GLOBAL_WRITE_OOB | KG_FAULT_REWARD_TAMPER;
    hdr.fault_count = 3;
    hdr.first_fault_addr = 0xDEADBEEF00ULL;
    hdr.first_fault_pc_id = 7;
    FaultReport rep = decode_fault_report(hdr, true, 2.0);
    std::string fb = format_agent_feedback(rep);
    KG_ASSERT(fb.find("SAFETY VIOLATION") != std::string::npos &&
                  fb.find("GLOBAL_WRITE_OOB") != std::string::npos &&
                  fb.find("REWARD_HACKING_TAMPER") != std::string::npos &&
                  fb.find("0xdeadbeef00") != std::string::npos &&
                  fb.find("site_id=7") != std::string::npos,
              "feedback missing violation details: " + fb);

    rep.fault_detail = d_ovf;
    std::string fb_det = format_agent_feedback(rep);
    KG_ASSERT(fb_det.find("output_y") != std::string::npos && fb_det.find("+4 B past end") != std::string::npos,
              "feedback with fault_detail must embed semantic diagnosis");
}

void test_assemble_guard_ctx_binding_and_timeouts() {
    RegionSnapshot snap;
    snap.regions.push_back(RegionEntry{0x200000ULL, 4096, KG_PERM_RW, 2, false, "b"});
    snap.regions.push_back(RegionEntry{0x100000ULL, 2048, KG_PERM_READ, 1, false, "a"});
    snap.regions.push_back(RegionEntry{0x300000ULL, 1024, KG_PERM_NONE, 3, true, "ref"});

    // Explicit wall timeout
    LaunchPolicy pol_exp{1000000ULL, 0x7Fu, 9999999ULL};
    std::vector<KGRegionDesc> sorted;
    KernelGuardCtx ctx = assemble_guard_ctx(
        snap, pol_exp, 4096u, {0x100000ULL, 0x200010ULL, 0x300000ULL, 0ULL}, &sorted);

    KG_ASSERT(sorted.size() == 2 && ctx.num_regions == 2, "ref must be excluded from accessible region count");
    KG_ASSERT(ctx.ref_base == 0x300000ULL && ctx.ref_end == 0x300400ULL, "ref_base/ref_end mismatch");
    KG_ASSERT(ctx.smem_limit == 4096u && ctx.check_stride_mask == 0x7Fu, "launch metadata mismatch");
    KG_ASSERT(ctx.wall_timeout_ns == 9999999ULL, "explicit wall_timeout_ns must be preserved");

    // Param 0 -> sorted[0] (RO 2048B), Param 1 -> sorted[1] (RW 4096B, interior ptr), Param 2 (ref) & 3 (null) -> unresolved
    KG_ASSERT(ctx.param_region_map[0] == 0u && ctx.param_bounds[0].expected_ptr == 0x100000ULL &&
                  ctx.param_bounds[0].read_size == 2048ULL && ctx.param_bounds[0].write_size == 0ULL,
              "param 0 RO binding mismatch");
    KG_ASSERT(ctx.param_region_map[1] == 1u && ctx.param_bounds[1].expected_ptr == 0x200010ULL &&
                  ctx.param_bounds[1].base == 0x200000ULL && ctx.param_bounds[1].write_size == 4096ULL,
              "param 1 interior RW binding mismatch");
    KG_ASSERT(ctx.param_region_map[2] == KG_INVALID_REGION &&
                  ctx.param_bounds[2].expected_ptr == std::numeric_limits<uint64_t>::max(),
              "protected ref param must remain unbound");
    KG_ASSERT(ctx.param_region_map[3] == KG_INVALID_REGION &&
                  ctx.param_bounds[3].expected_ptr == std::numeric_limits<uint64_t>::max(),
              "null param must remain unbound");

    // Dynamic wall_timeout_ns derivation: 0 budget -> 0, small budget -> 50ms floor, large budget -> 3x
    KernelGuardCtx ctx_zero = assemble_guard_ctx(snap, LaunchPolicy{0ULL, KG_DEFAULT_STRIDE_MASK, 0ULL});
    KG_ASSERT(ctx_zero.wall_timeout_ns == 0ULL, "zero cycle_budget must yield wall_timeout_ns == 0");

    KernelGuardCtx ctx_floor = assemble_guard_ctx(snap, LaunchPolicy{1000ULL, KG_DEFAULT_STRIDE_MASK, 0ULL});
    KG_ASSERT(ctx_floor.wall_timeout_ns == 50000000ULL, "small cycle_budget must clamp up to 50 ms floor");

    KernelGuardCtx ctx_scaled = assemble_guard_ctx(snap, LaunchPolicy{100000000ULL, KG_DEFAULT_STRIDE_MASK, 0ULL});
    KG_ASSERT(ctx_scaled.wall_timeout_ns == 300000000ULL, "large cycle_budget must scale 3x");
}

} // namespace

int main() {
    return kernelguard::test::run_suite("kg_abi_telemetry_test", {
        {"abi_struct_layout_and_offsets", test_abi_struct_layout_and_offsets},
        {"sweep_line_region_table_precedence_and_isolation", test_sweep_line_region_table_precedence_and_isolation},
        {"find_region_sorted_boundaries_and_scale", test_find_region_sorted_boundaries_and_scale},
        {"effective_fault_bitmap_and_report_decoding", test_effective_fault_bitmap_and_report_decoding},
        {"describe_fault_address_and_agent_feedback", test_describe_fault_address_and_agent_feedback},
        {"assemble_guard_ctx_binding_and_timeouts", test_assemble_guard_ctx_binding_and_timeouts},
    });
}
