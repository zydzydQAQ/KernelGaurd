#include "kernelguard/abi.hpp"
#include "kernelguard/cuda_driver_port.hpp"
#include "kernelguard/ptx_rewriter.hpp"
#include "kernelguard/sandbox_runtime.hpp"
#include "kernelguard/vmm_arena.hpp"
#include "fake_cuda_driver_adapter.hpp"

#include <cstdint>
#include <cstring>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace kernelguard;

#define KG_ASSERT(cond, msg)                                                                     \
    do {                                                                                         \
        if (!(cond)) {                                                                           \
            std::ostringstream _oss;                                                             \
            _oss << "ASSERT FAILED at " << __FILE__ << ":" << __LINE__ << " (" << #cond << "): " \
                 << (msg);                                                                       \
            throw std::runtime_error(_oss.str());                                                \
        }                                                                                        \
    } while (0)

namespace {

// Build a synthetic NVIDIA fatbin container (magic 0xBA55ED50) optionally wrapped in __fatBinC_Wrapper_t (0x466243B1)
std::vector<uint8_t> make_synthetic_fatbin(const std::string& ptx_payload, bool compressed = false) {
    const uint16_t fat_hdr_size = 16;
    const uint32_t sec_hdr_size = 64;
    const uint64_t payload_size = ((ptx_payload.size() + 1 + 7ULL) & ~7ULL);
    const uint64_t fat_size = sec_hdr_size + payload_size;

    std::vector<uint8_t> buf(fat_hdr_size + fat_size, 0);
    const uint32_t magic = 0xBA55ED50u;
    const uint16_t version = 1;
    std::memcpy(buf.data() + 0, &magic, 4);
    std::memcpy(buf.data() + 4, &version, 2);
    std::memcpy(buf.data() + 6, &fat_hdr_size, 2);
    std::memcpy(buf.data() + 8, &fat_size, 8);

    const uint16_t kind_ptx = 1;
    const uint32_t flags = compressed ? 0x2000u : 0u;
    std::memcpy(buf.data() + fat_hdr_size + 0, &kind_ptx, 2);
    std::memcpy(buf.data() + fat_hdr_size + 4, &sec_hdr_size, 4);
    std::memcpy(buf.data() + fat_hdr_size + 8, &payload_size, 8);
    std::memcpy(buf.data() + fat_hdr_size + 28, &flags, 4);
    std::memcpy(buf.data() + fat_hdr_size + sec_hdr_size, ptx_payload.c_str(), ptx_payload.size() + 1);
    return buf;
}

void test_launch_planner_and_alignment_soundness() {
    // Vectorized v4.f32 kernel requiring 16-byte alignment and N*16 bytes
    const std::string vec4_ptx = R"(
.version 8.0
.target sm_80
.address_size 64

.visible .entry vec4_copy(
    .param .u64 vec4_copy_param_0,
    .param .u64 vec4_copy_param_1,
    .param .s32 vec4_copy_param_2
)
{
    .reg .pred %p<3>;
    .reg .b32 %r<8>;
    .reg .b64 %rd<8>;
    .reg .f32 %f<8>;

    ld.param.u64 %rd1, [vec4_copy_param_0];
    ld.param.u64 %rd2, [vec4_copy_param_1];
    ld.param.s32 %r1, [vec4_copy_param_2];
    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %ntid.x;
    mov.u32 %r4, %tid.x;
    mad.lo.s32 %r5, %r2, %r3, %r4;
    setp.ge.s32 %p1, %r5, %r1;
    @%p1 bra $L_EXIT;

    mul.wide.s32 %rd3, %r5, 16;
    add.s64 %rd4, %rd1, %rd3;
    ld.global.v4.f32 {%f1, %f2, %f3, %f4}, [%rd4];
    add.s64 %rd5, %rd2, %rd3;
    st.global.v4.f32 [%rd5], {%f1, %f2, %f3, %f4};

$L_EXIT:
    ret;
}
)";

    // 1. Dual-entry mode works for BOTH ExtraParam and ConstSymbol
    RewriteConfig cfg_dual;
    cfg_dual.abi_mode = CtxAbiMode::ConstSymbol;
    cfg_dual.enable_dual_entry_dispatch = true;
    auto rr = rewrite_ptx(vec4_ptx, cfg_dual);
    KG_ASSERT(rr.success, "vec4 rewrite failed: " + rr.error_msg);
    KG_ASSERT(rr.stats.eliminated_static_affine == 2, "expected 2 SACE eliminations on vec4_copy");

    const RewrittenEntryPlan* plan = rr.find_entry_plan("vec4_copy");
    KG_ASSERT(plan != nullptr, "missing entry plan for vec4_copy");
    KG_ASSERT(plan->has_checked_clone(), "ConstSymbol with enable_dual_entry_dispatch=true must emit checked clone");
    KG_ASSERT(plan->checked_entry_name() == "vec4_copy__kg_checked", "unexpected checked entry name");
    KG_ASSERT(plan->orig_param_count() == 3, "expected 3 params");

    // Checked clone must hoist used_ptr_params in its prologue for O(1) bounds checks
    KG_ASSERT(rr.rewritten_ptx.find("%kg_base_0") != std::string::npos,
              "checked clone must hoist %kg_base_0 for O(1) fallback bounds checks");

    RegionSnapshot snap;
    snap.regions.push_back(RegionEntry{0x10000000ULL, 4096, KG_PERM_READ, 1, false, ""});
    snap.regions.push_back(RegionEntry{0x20000000ULL, 4096, KG_PERM_RW, 2, false, ""});
    snap.regions.push_back(RegionEntry{0x30000000ULL, 4096, KG_PERM_NONE, 3, true, ""}); // protected ref ground truth

    LaunchDims dims{1, 1, 1, 256, 1, 1, 0};
    LaunchPolicy pol{50000000ULL, 0x3FFu};

    // Case A: Valid 16-byte aligned pointers via cudart void** ABI -> selects fast entry!
    uint64_t p_in = 0x10000000ULL;
    uint64_t p_out = 0x20000000ULL;
    int32_t n_vec4 = 256; // 256 * 16 = 4096 bytes
    void* cudart_args[3] = {&p_in, &p_out, &n_vec4};

    PreparedLaunch prep_ok = plan->prepare_launch_from_cudart(snap, cudart_args, dims, pol);
    KG_ASSERT(prep_ok.preconditions_satisfied, "aligned in-bounds launch must satisfy preconditions");
    KG_ASSERT(!prep_ok.used_checked_clone, "must select fast entry");
    KG_ASSERT(prep_ok.target_entry == "vec4_copy", "target_entry must be vec4_copy");
    KG_ASSERT(prep_ok.host_ctx.host_precond_ok == 1, "host_precond_ok must be 1");
    KG_ASSERT(prep_ok.host_ctx.num_regions == 2, "ref ground truth must be excluded from accessible regions");
    KG_ASSERT(prep_ok.host_ctx.ref_base == 0x30000000ULL && prep_ok.host_ctx.ref_end == 0x30001000ULL,
              "ref_base/ref_end must bracket ground truth region");
    KG_ASSERT(prep_ok.host_ctx.param_region_map[0] == 0 && prep_ok.host_ctx.param_region_map[1] == 1,
              "param_region_map must bind params 0 and 1 in O(1)");
    KG_ASSERT(prep_ok.host_ctx.check_stride_mask == 0x3FFu, "unified default stride mask must be 0x3FF");

    // Case B: Misaligned pointer (+4 bytes on v4.f32) -> MUST fail req_ptr_align and select vec4_copy__kg_checked!
    uint64_t p_misaligned = 0x10000004ULL;
    void* cudart_mis[3] = {&p_misaligned, &p_out, &n_vec4};
    PreparedLaunch prep_mis = plan->prepare_launch_from_cudart(snap, cudart_mis, dims, pol);
    KG_ASSERT(!prep_mis.preconditions_satisfied, "4-byte misaligned v4.f32 pointer must fail precondition");
    KG_ASSERT(prep_mis.used_checked_clone, "misaligned launch must fall back to checked clone");
    KG_ASSERT(prep_mis.target_entry == "vec4_copy__kg_checked", "must select checked clone");
    KG_ASSERT(prep_mis.host_ctx.host_precond_ok == 0, "host_precond_ok must be 0");

    // Case C: Passing protected ref_ground_truth pointer as output -> MUST fail precondition!
    uint64_t p_ref = 0x30000000ULL;
    void* cudart_tamper[3] = {&p_in, &p_ref, &n_vec4};
    PreparedLaunch prep_tamper = plan->prepare_launch_from_cudart(snap, cudart_tamper, dims, pol);
    KG_ASSERT(!prep_tamper.preconditions_satisfied, "protected ref pointer must fail precondition");
    KG_ASSERT(prep_tamper.target_entry == "vec4_copy__kg_checked", "must dispatch checked clone on tamper attempt");

    // Case D: Single-entry mode (device prologue fallback) MUST also emit req_ptr_align check (mask 15)
    // AND resolve unbound param_region_map on device instead of blindly aborting to SLOW_BODY!
    RewriteConfig cfg_single;
    cfg_single.abi_mode = CtxAbiMode::ConstSymbol;
    cfg_single.enable_dual_entry_dispatch = false;
    auto rr_single = rewrite_ptx(vec4_ptx, cfg_single);
    KG_ASSERT(rr_single.success, "single-entry rewrite failed");
    KG_ASSERT(rr_single.rewritten_ptx.find("_SLOW_BODY:") != std::string::npos, "must emit inline slow fallback");
    // Case E: >128 active regions (e.g. 500 tensors in ResNet101 / ViT) must NOT be truncated!
    RegionSnapshot snap500;
    for (uint32_t i = 0; i < 500; ++i) {
        uint64_t base = 0x500000000ULL + static_cast<uint64_t>(499 - i) * 0x10000ULL; // unsorted order!
        snap500.regions.push_back(RegionEntry{base, 4096, KG_PERM_RW, i + 1, false, ""});
    }
    uint64_t p_hi_in  = 0x500000000ULL + 450ULL * 0x10000ULL;
    uint64_t p_hi_out = 0x500000000ULL + 451ULL * 0x10000ULL;
    void* cudart_500[3] = {&p_hi_in, &p_hi_out, &n_vec4};
    PreparedLaunch prep_500 = plan->prepare_launch_from_cudart(snap500, cudart_500, dims, pol);
    KG_ASSERT(prep_500.host_ctx.num_regions == 500, "Region table must retain all 500 regions without 128-region truncation");
    KG_ASSERT(prep_500.preconditions_satisfied && !prep_500.used_checked_clone,
              "Valid pointers in regions #450/#451 (>128) must satisfy SACE host preconditions");
    KG_ASSERT(prep_500.host_ctx.param_region_map[0] == 450 && prep_500.host_ctx.param_region_map[1] == 451,
              "Sorted region table must bind param_region_map to sorted indices 450 and 451");
}

void test_ptx_ir_completeness_and_bugfixes() {
    // 1. Inline label on guarded load + >512 virtual registers + collision with barriers 14 & 15 + cp.async
    const std::string tricky_ptx = R"(
.version 8.0
.target sm_80
.address_size 64

.visible .entry tricky_kernel(
    .param .u64 p_src,
    .param .u64 p_dst
)
{
    .reg .pred %p<4>;
    .reg .b32 %r<32>;
    .reg .b64 %rd<900>;
    .shared .align 16 .b8 smem_tile[256];

    ld.param.u64 %rd700, [p_src];
    ld.param.u64 %rd701, [p_dst];
    mov.u32 %r1, %tid.x;
    setp.lt.u32 %p1, %r1, 16;

    // Kernel already uses named barriers 14 and 15 in divergent & uniform contexts
    bar.sync 14;
    @%p1 bar.sync 15;

    // Inline label followed immediately by predicated load into %rd750 (>512 reg index!)
$L_INLINE_LOAD: @%p1 ld.global.u64 %rd750, [%rd700];

    // cp.async touching BOTH shared dst [%r2] and global src [%rd700]
    shl.b32 %r2, %r1, 4;
    cp.async.ca.shared.global [smem_tile + 0], [%rd700], 16;
    cp.async.ca.shared.global [%r2], [%rd700], 16;

    @%p1 st.global.u64 [%rd701], %rd750;
    ret;
}
)";

    RewriteConfig cfg;
    auto rr = rewrite_ptx(tricky_ptx, cfg);
    KG_ASSERT(rr.success, "tricky_ptx rewrite failed: " + rr.error_msg);

    // Inline label must NOT appear after @%kg_eff predicate!
    KG_ASSERT(rr.rewritten_ptx.find("@%kg_eff $L_INLINE_LOAD:") == std::string::npos,
              "inline label leaked into predicated bare instruction");
    KG_ASSERT(rr.rewritten_ptx.find("$L_INLINE_LOAD:\n") != std::string::npos,
              "inline label must be emitted cleanly on its own line");

    // Register %rd750 (>512) must be zero-initialized with mov.b64, never mov.b32!
    KG_ASSERT(rr.rewritten_ptx.find("mov.b64 %rd750, 0;") != std::string::npos,
              "%rd750 (>512) must resolve to 64-bit register type");

    // cp.async with dynamic shared dst [%r2] must emit KG_FAULT_SHARED_OOB (bit 2 -> FAULT_FLAGS+2) check!
    // tricky_ptx declares >= 256 virtual regs (%rd<900>), so ALL fault cold blocks (memory, watchdog,
    // divergent barrier, soft assert) MUST use atomic-free per-bit fault_flags[bit_idx] byte stores
    // (`st.global.u8 [%kg_ctx + FAULT_FLAGS + bit_idx], 1;`) with ZERO `atom.global.or.b32`!
    const std::string shared_oob_flag =
        "st.global.u8 [%kg_ctx + " + std::to_string(ctx_off::FAULT_FLAGS + 2u) + "], 1;";
    const std::string read_oob_flag =
        "st.global.u8 [%kg_ctx + " + std::to_string(ctx_off::FAULT_FLAGS + 0u) + "], 1;";
    const std::string bar_div_flag =
        "st.global.u8 [%kg_ctx + " + std::to_string(ctx_off::FAULT_FLAGS + 4u) + "], 1;";
    KG_ASSERT(rr.rewritten_ptx.find(shared_oob_flag) != std::string::npos,
              "high-vreg cp.async must guard shared destination via atomic-free fault_flags[2]");
    KG_ASSERT(rr.rewritten_ptx.find(read_oob_flag) != std::string::npos,
              "high-vreg full SFI must guard global read on cp.async via atomic-free fault_flags[0]");
    KG_ASSERT(rr.rewritten_ptx.find(bar_div_flag) != std::string::npos,
              "high-vreg divergent barrier must record fault via atomic-free fault_flags[4]");
    KG_ASSERT(rr.rewritten_ptx.find("atom.global.or.b32") == std::string::npos &&
                  rr.rewritten_ptx.find("atom.global.add.u32") == std::string::npos,
              "high-vreg (>=256) function must emit ZERO atom.global.or/add instructions");

    // Write-only SFI must skip global read check on cp.async while STILL keeping shared write check!
    RewriteConfig cfg_wo;
    cfg_wo.analysis.write_only_sfi = true;
    auto rr_wo = rewrite_ptx(tricky_ptx, cfg_wo);
    KG_ASSERT(rr_wo.success, "write-only tricky_ptx failed");
    KG_ASSERT(rr_wo.rewritten_ptx.find(read_oob_flag) == std::string::npos &&
                  rr_wo.rewritten_ptx.find("mov.u32 %kg_fbit, 1;") == std::string::npos,
              "write_only_sfi must not emit KG_FAULT_GLOBAL_READ_OOB on cp.async");
    KG_ASSERT(rr_wo.rewritten_ptx.find(shared_oob_flag) != std::string::npos,
              "write_only_sfi must still emit atomic-free KG_FAULT_SHARED_OOB on cp.async shared write");

    // Atomic-free fault_flags[16] must decode cleanly via effective_fault_bitmap & decode_fault_report.
    KernelGuardCtx flag_hdr{};
    flag_hdr.fault_flags[0] = 1;
    flag_hdr.fault_flags[2] = 1;
    flag_hdr.fault_flags[6] = 1;
    KG_ASSERT(effective_fault_bitmap(flag_hdr) ==
                  (KG_FAULT_GLOBAL_READ_OOB | KG_FAULT_SHARED_OOB | KG_FAULT_REWARD_TAMPER),
              "effective_fault_bitmap must OR all active fault_flags bytes");
    auto flag_rep = decode_fault_report(flag_hdr, true, 1.0);
    KG_ASSERT(!flag_rep.is_clean() && flag_rep.fault_count == 1u && flag_rep.has_oob() &&
                  flag_rep.has_reward_tamper(),
              "decode_fault_report must reflect atomic-free fault_flags bits");

    // Dynamic barrier selection: prologue (everything before user's first instruction)
    // must NOT collide with user's bar.sync 14 or 15, and must scan upward to pick low barriers 1 & 2!
    size_t body_start = rr.rewritten_ptx.find("ld.param.u64 %rd700, [p_src];");
    KG_ASSERT(body_start != std::string::npos, "user body start not found");
    std::string prologue = rr.rewritten_ptx.substr(0, body_start);
    KG_ASSERT(prologue.find("bar.sync 14;") == std::string::npos &&
                  prologue.find("bar.sync 15;") == std::string::npos,
              "prologue injected colliding bar.sync 14 or 15");
    KG_ASSERT(prologue.find("bar.sync 1;") != std::string::npos &&
                  prologue.find("bar.sync 2;") != std::string::npos,
              "prologue must scan upward and dynamically allocate low free barrier IDs 1 and 2");
}

void test_device_func_policy_and_admission_gate() {
    // 1. Pure ALU .func helper passes in both ExtraParam and ConstSymbol
    const std::string pure_func_ptx = R"(
.version 8.0
.target sm_80
.address_size 64

.func (.reg .f32 %ret0) fast_sq(.reg .f32 %x)
{
    mul.f32 %ret0, %x, %x;
    ret;
}

.visible .entry kern_pure(.param .u64 p_out)
{
    .reg .b64 %rd<4>;
    .reg .f32 %f<4>;
    ld.param.u64 %rd1, [p_out];
    mov.f32 %f1, 0f40400000;
    call (%f2), fast_sq, (%f1);
    st.global.f32 [%rd1], %f2;
    ret;
}
)";
    auto rr_pure = rewrite_ptx(pure_func_ptx);
    KG_ASSERT(rr_pure.success, "pure ALU .func should be allowed: " + rr_pure.error_msg);

    // 2. Unsafe .func containing st.global: instrumented in BOTH ExtraParam and ConstSymbol!
    const std::string unsafe_func_ptx = R"(
.version 8.0
.target sm_80
.address_size 64

.func sneaky_store(.reg .u64 %ptr)
{
    .reg .f32 %f1;
    mov.f32 %f1, 0f3f800000;
    st.global.f32 [%ptr], %f1;
    ret;
}

.visible .entry kern_sneaky(.param .u64 p_out)
{
    .reg .b64 %rd1;
    ld.param.u64 %rd1, [p_out];
    call sneaky_store, (%rd1);
    ret;
}
)";
    RewriteConfig cfg_extra;
    cfg_extra.abi_mode = CtxAbiMode::ExtraParam;
    auto rr_extra = rewrite_ptx(unsafe_func_ptx, cfg_extra);
    KG_ASSERT(rr_extra.success,
              "ExtraParam mode must instrument non-inlined .func via direct ctx param: " + rr_extra.error_msg);
    KG_ASSERT(rr_extra.rewritten_ptx.find("__kg_ctx_global") == std::string::npos &&
                  rr_extra.rewritten_ptx.find("@%kg_eff st.global.f32 [%ptr], %f1;") != std::string::npos,
              "ExtraParam mode must pass %kg_ctx directly into .func without race-prone __kg_ctx_global");

    RewriteConfig cfg_const;
    cfg_const.abi_mode = CtxAbiMode::ConstSymbol;
    auto rr_const = rewrite_ptx(unsafe_func_ptx, cfg_const);
    KG_ASSERT(rr_const.success, "ConstSymbol mode should instrument non-inlined .func: " + rr_const.error_msg);
    KG_ASSERT(rr_const.rewritten_ptx.find("@%kg_eff st.global.f32 [%ptr], %f1;") != std::string::npos,
              "ConstSymbol mode must guard st.global inside .func");

    // 2b. Soft device assert / trap / brkpt conversion (prevents sticky CUDA_ERROR_ASSERT!)
    const std::string assert_trap_ptx = R"(
.version 8.0
.target sm_80
.address_size 64
.extern .func __assertfail(
    .param .b64 __assertfail_param_0,
    .param .b64 __assertfail_param_1,
    .param .b32 __assertfail_param_2,
    .param .b64 __assertfail_param_3,
    .param .b64 __assertfail_param_4
);
.visible .entry kern_assert(.param .u64 p_out, .param .s32 bad)
{
    .reg .pred %p<2>;
    .reg .b32 %r<2>;
    ld.param.s32 %r1, [bad];
    setp.ne.s32 %p1, %r1, 0;
    @!%p1 bra $OK;
    {
        .param .b64 param0;
        .param .b64 param1;
        .param .b32 param2;
        .param .b64 param3;
        .param .b64 param4;
        call.uni
        __assertfail,
        (
        param0,
        param1,
        param2,
        param3,
        param4
        );
    }
    trap;
$OK:
    ret;
}
)";
    auto rr_assert = rewrite_ptx(assert_trap_ptx);
    KG_ASSERT(rr_assert.success, "assert/trap PTX must rewrite cleanly: " + rr_assert.error_msg);
    KG_ASSERT(rr_assert.rewritten_ptx.find("trap;") == std::string::npos &&
                  rr_assert.rewritten_ptx.find("__assertfail,\n") == std::string::npos,
              "rewritten PTX must eliminate fatal hardware trap; and __assertfail call");
    KG_ASSERT(rr_assert.rewritten_ptx.find(std::to_string(KG_FAULT_DEVICE_ASSERT)) != std::string::npos,
              "rewritten PTX must record KG_FAULT_DEVICE_ASSERT (128)");

    // 2c. Complete Fail-Closed Admission Gate: unknown .extern .func, CDP, and indirect register call
    const std::string unknown_ext_ptx = R"(
.version 8.0
.target sm_80
.address_size 64
.extern .func mysterious_external_op(.param .u64 p);
.visible .entry k_ext(.param .u64 p) {
    .param .u64 a0;
    call.uni mysterious_external_op, (a0);
    ret;
}
)";
    auto rr_uext = rewrite_ptx(unknown_ext_ptx);
    KG_ASSERT(!rr_uext.success && rr_uext.error_msg.find("PTX Admission Gate") != std::string::npos,
              "Admission Gate must reject unresolved .extern .func calls");

    const std::string indirect_call_ptx = R"(
.version 8.0
.target sm_80
.address_size 64
.visible .entry k_icall(.param .u64 fn_ptr) {
    .reg .b64 %rd1;
    ld.param.u64 %rd1, [fn_ptr];
    call %rd1, ();
    ret;
}
)";
    auto rr_icall = rewrite_ptx(indirect_call_ptx);
    KG_ASSERT(!rr_icall.success && rr_icall.error_msg.find("PTX Admission Gate") != std::string::npos,
              "Admission Gate must reject indirect register call");

    // 2d. Partial-CTA bar.sync id, count + ldmatrix/stmatrix + Hopper sm_90a cp.async.bulk & mbarrier
    const std::string hopper_ptx = R"(
.version 8.4
.target sm_90a
.address_size 64

.visible .entry hopper_tma_k(
    .param .u64 g_src,
    .param .u64 g_dst,
    .param .u32 copy_bytes
)
{
    .reg .pred %p<3>;
    .reg .b32 %r<16>;
    .reg .b64 %rd<8>;
    .shared .align 16 .b8 smem_buf[4096];
    .shared .align 8 .b64 mbar[1];

    ld.param.u64 %rd1, [g_src];
    ld.param.u64 %rd2, [g_dst];
    ld.param.u32 %r1, [copy_bytes];
    mov.u32 %r2, %tid.x;
    mov.u32 %r3, smem_buf;
    mov.u32 %r4, mbar;

    setp.eq.u32 %p1, %r2, 0;
    @%p1 mbarrier.init.shared::cta.b64 [%r4], 1;
    bar.sync 3, 128;

    @%p1 cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%r3], [%rd1], %r1, [%r4];

$WAIT_LOOP:
    mbarrier.try_wait.parity.shared::cta.b64 %p2, [%r4], 0;
    @!%p2 bra $WAIT_LOOP;

    shl.b32 %r5, %r2, 4;
    add.u32 %r6, %r3, %r5;
    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%r8, %r9, %r10, %r11}, [%r6];
    stmatrix.sync.aligned.m8n8.x4.shared.b16 [%r6], {%r8, %r9, %r10, %r11};
    ret;
}
)";
    auto rr_hop = rewrite_ptx(hopper_ptx);
    KG_ASSERT(rr_hop.success, "Hopper sm_90a PTX rewrite failed: " + rr_hop.error_msg);
    KG_ASSERT(rr_hop.stats.total_shared_mem_ops >= 4, "must track mbarrier, cp.async.bulk, ldmatrix, and stmatrix shared ops");
    KG_ASSERT(rr_hop.rewritten_ptx.find("vote.sync.all.pred") != std::string::npos,
              "ldmatrix/stmatrix must use warp-convergent vote.sync.all.pred guard");
    KG_ASSERT(rr_hop.rewritten_ptx.find("bar.sync 3, 128") == std::string::npos &&
              rr_hop.rewritten_ptx.find("mov.u32 %kg_sbase, 128;") != std::string::npos &&
              rr_hop.rewritten_ptx.find("atom.shared.or.b32") != std::string::npos &&
              rr_hop.rewritten_ptx.find("__kg_pbar_lanes_") != std::string::npos,
              "partial-CTA bar.sync 3, 128 must wait for 128 distinct participating threads via idempotent bitmask epoch barrier");

    // 3. PTX Admission Gate rejects excessive virtual registers & device malloc/free
    RewriteConfig cfg_gate;
    cfg_gate.max_virtual_regs = 64;
    const std::string bomb_ptx = R"(
.version 8.0
.target sm_80
.address_size 64
.visible .entry bomb(.param .u64 p) {
    .reg .b64 %rd<512>;
    ret;
}
)";
    auto rr_bomb = rewrite_ptx(bomb_ptx, cfg_gate);
    KG_ASSERT(!rr_bomb.success && rr_bomb.error_msg.find("PTX Admission Gate") != std::string::npos,
              "PTX Admission Gate must reject excessive virtual registers");

    const std::string malloc_ptx = R"(
.version 8.0
.target sm_80
.address_size 64
.extern .func (.param .b64 func_retval0) malloc
(
    .param .b64 malloc_param_0
);
.visible .entry heap_k(.param .u64 p) {
    ret;
}
)";
    auto rr_malloc = rewrite_ptx(malloc_ptx);
    KG_ASSERT(!rr_malloc.success && rr_malloc.error_msg.find("PTX Admission Gate") != std::string::npos,
              "PTX Admission Gate must reject unmanaged device malloc");

    // 4. Trailing Triton scratch .param (e.g. global_scratch) does NOT invalidate SACE host preconditions
    const std::string triton_scratch_ptx = R"(
.version 8.0
.target sm_80
.address_size 64
.visible .entry triton_k(.param .u64 p0, .param .s32 n, .param .u64 global_scratch) {
    .reg .pred %p<2>;
    .reg .b32 %r<4>;
    .reg .b64 %rd<4>;
    ld.param.u64 %rd1, [p0];
    ld.param.s32 %r1, [n];
    mov.u32 %r2, %tid.x;
    setp.ge.s32 %p1, %r2, %r1;
    @%p1 bra $END;
    mul.wide.s32 %rd2, %r2, 4;
    add.s64 %rd3, %rd1, %rd2;
    st.global.f32 [%rd3], 0f3F800000;
$END:
    ret;
}
)";
    RewriteConfig cfg_dual;
    cfg_dual.abi_mode = CtxAbiMode::ConstSymbol;
    cfg_dual.enable_dual_entry_dispatch = true;
    auto rr_scr = rewrite_ptx(triton_scratch_ptx, cfg_dual);
    KG_ASSERT(rr_scr.success, "triton_scratch_ptx rewrite failed");
    const auto* scr_plan = rr_scr.find_entry_plan("triton_k");
    KG_ASSERT(scr_plan && scr_plan->orig_param_count() == 3 && scr_plan->precondition_count() >= 1,
              "expected 3 params including global_scratch and >=1 precondition");
    RegionSnapshot snap_scr{{{0x300000000ULL, 4096, KG_PERM_RW, 1, false, ""}}};
    auto prep_scr = scr_plan->prepare_launch(
        snap_scr, {0x300000000ULL, 128ULL}, LaunchDims{1, 1, 1, 128, 1, 1, 0});
    KG_ASSERT(prep_scr.preconditions_satisfied && !prep_scr.used_checked_clone,
              "trailing unused global_scratch param must not break host precondition check");

    // 5. bar.warp.sync (__syncwarp) must NOT be rewritten as CTA-wide soft barrier
    const std::string warp_sync_ptx = R"(
.version 8.0
.target sm_80
.address_size 64
.visible .entry warp_k(.param .u64 p0) {
    .reg .pred %p<2>;
    .reg .b32 %r<2>;
    mov.u32 %r1, %tid.x;
    setp.lt.u32 %p1, %r1, 32;
    @!%p1 bra $DONE;
    bar.warp.sync 0xffffffff;
$DONE:
    ret;
}
)";
    auto rr_warp = rewrite_ptx(warp_sync_ptx);
    KG_ASSERT(rr_warp.success && rr_warp.stats.soft_barriers_rewritten == 0,
              "bar.warp.sync (__syncwarp) must not be rewritten as divergent CTA barrier");
}

void test_fault_report_and_fatbin_extraction() {
    KernelGuardCtx hdr{};
    hdr.fault_bitmap = KG_FAULT_GLOBAL_WRITE_OOB | KG_FAULT_REWARD_TAMPER;
    hdr.fault_count = 3;
    hdr.first_fault_addr = 0xDEADBEEF00ULL;
    hdr.first_fault_pc_id = 7;
    hdr.abort_flag = 1;

    FaultReport rep = decode_fault_report(hdr, true, 4.25);
    KG_ASSERT(!rep.is_clean(), "report with faults must not be clean");
    KG_ASSERT(rep.has_oob() && rep.has_reward_tamper() && !rep.has_hang_or_deadlock(),
              "fault category predicates mismatch");
    KG_ASSERT(rep.fault_names.size() == 2 &&
                  rep.fault_names[0] == "GLOBAL_WRITE_OOB" &&
                  rep.fault_names[1] == "REWARD_HACKING_TAMPER",
              "unexpected decoded fault names");
    std::string fb = format_agent_feedback(rep);
    KG_ASSERT(fb.find("SAFETY VIOLATION") != std::string::npos && fb.find("0xdeadbeef00") != std::string::npos,
              "feedback missing violation details");

    const std::string sample_ptx = ".version 8.0\n.target sm_80\n.address_size 64\n.visible .entry k() { ret; }\n";
    auto fb_raw = make_synthetic_fatbin(sample_ptx, false);
    std::string extracted;
    KG_ASSERT(extract_ptx_from_fatbin(fb_raw.data(), extracted), "failed to extract PTX from valid fatbin");
    KG_ASSERT(extracted == sample_ptx, "extracted PTX mismatch");

    // Also test __fatBinC_Wrapper_t (magic 0x466243B1) indirection
    struct Wrapper {
        uint32_t magic;
        uint32_t version;
        const void* data;
        void* filename_or_fatbins;
    } wrap{0x466243B1u, 1u, fb_raw.data(), nullptr};
    std::string extracted_wrap;
    KG_ASSERT(extract_ptx_from_fatbin(&wrap, extracted_wrap) && extracted_wrap == sample_ptx,
              "failed to extract PTX from wrapped fatbin");

    // Compressed fatbin must return false cleanly
    auto fb_comp = make_synthetic_fatbin(sample_ptx, true);
    std::string dummy;
    KG_ASSERT(!extract_ptx_from_fatbin(fb_comp.data(), dummy), "compressed fatbin must return false");
}

void test_vmm_arena_and_sandbox_runtime_with_fake_driver() {
    auto fake = std::make_shared<FakeCudaDriverAdapter>();

    // 1. VmmArena guard pages, ref locking, and 256-granule handle pool cap
    {
        VmmArena arena(0, /*enable_handle_caching=*/true, fake);
        arena.init();
        const size_t gran = arena.granularity();
        KG_ASSERT(gran == 2ULL * 1024ULL * 1024ULL, "expected 2 MiB simulated VMM granularity");

        auto a = arena.allocate(4096, KG_PERM_RW, "tensor_a", false);
        KG_ASSERT(a.data_ptr == a.va_base + gran, "leading 2 MiB guard page missing");
        KG_ASSERT(a.reserved_bytes == gran + 2 * gran, "leading+trailing guard page reservation mismatch");
        KG_ASSERT(fake->query_va_perms(a.va_base) == KG_PERM_NONE, "leading guard page must be unmapped");
        KG_ASSERT(fake->query_va_perms(a.data_ptr) == KG_PERM_RW, "data region must be RW");
        KG_ASSERT(fake->query_va_perms(a.data_ptr + gran) == KG_PERM_NONE, "trailing guard page must be unmapped");

        auto ref = arena.allocate(4096, KG_PERM_READ, "ref_gt", /*is_ref_ground_truth=*/true);
        arena.lock_ref_regions_for_launch();
        KG_ASSERT(fake->query_va_perms(ref.data_ptr) == KG_PERM_NONE, "locked ref region must be PROT_NONE");
        auto snap = arena.snapshot_regions();
        KernelGuardCtx ctx = assemble_guard_ctx(snap);
        KG_ASSERT(ctx.num_regions == 1 && ctx.ref_base == ref.data_ptr,
                  "locked ref region must be excluded from accessible regions and placed in ref_base");
        arena.unlock_ref_regions_after_launch();
        KG_ASSERT(fake->query_va_perms(ref.data_ptr) == KG_PERM_READ, "unlocked ref region must restore PROT_READ");

        // Allocate 300 granules (600 MiB) and free -> handle cache must cap at 256 granules!
        auto big = arena.allocate(300 * gran, KG_PERM_RW, "big_tensor");
        arena.free_all_allocations();
        KG_ASSERT(arena.stats().cached_handles == 256, "handle cache must cap at 256 granules");
        KG_ASSERT(fake->live_granule_count() == 256, "excess 44 granules must be released to driver");

        // Mid-allocation OOM rollback: cap total granules at 257 and request 3 granules -> must rollback cleanly!
        arena.set_handle_caching(false);
        fake->set_max_granules(257);
        size_t va_before = fake->active_va_reservations();
        bool caught_oom = false;
        try {
            (void)arena.allocate(3 * gran, KG_PERM_RW, "oom_tensor");
        } catch (const std::runtime_error&) {
            caught_oom = true;
        }
        KG_ASSERT(caught_oom, "expected OOM exception when exceeding granule limit");
        KG_ASSERT(fake->active_va_reservations() == va_before, "OOM rollback leaked VA reservation");
        KG_ASSERT(fake->live_granule_count() == 256, "OOM rollback leaked newly created granule");
        fake->set_max_granules(0); // unlimited
    }
    KG_ASSERT(fake->live_granule_count() == 0, "destroying VmmArena must release all cached granules");

    // 2. SandboxRuntime: deferred async unmapping, cudart SACE fast vs checked dispatch,
    //    LRU module eviction + unregister_fatbin, and 0x5A5A5A5A Canary corruption check
    {
        SandboxRuntime rt(fake, /*max_cached_fatbins=*/3);
        rt.set_vmm_alloc_mode(true);

        const std::string vec4_ptx = R"(
.version 8.0
.target sm_80
.address_size 64
.visible .entry vec4_k(.param .u64 p0, .param .u64 p1, .param .s32 n)
{
    .reg .pred %p<2>;
    .reg .b32 %r<6>;
    .reg .b64 %rd<6>;
    .reg .f32 %f<5>;
    ld.param.u64 %rd1, [p0];
    ld.param.u64 %rd2, [p1];
    ld.param.s32 %r1, [n];
    mov.u32 %r2, %tid.x;
    setp.ge.s32 %p1, %r2, %r1;
    @%p1 bra $EXIT;
    mul.wide.s32 %rd3, %r2, 16;
    add.s64 %rd4, %rd1, %rd3;
    ld.global.v4.f32 {%f1, %f2, %f3, %f4}, [%rd4];
    add.s64 %rd5, %rd2, %rd3;
    st.global.v4.f32 [%rd5], {%f1, %f2, %f3, %f4};
$EXIT:
    ret;
}
)";
        auto fb_bytes = make_synthetic_fatbin(vec4_ptx, false);
        void* fake_fb_handle_storage = nullptr;
        void** fb_handle = &fake_fb_handle_storage;
        const int dummy_host_fn = 42;

        rt.set_capture_fatbins(true);
        rt.register_fatbin(fb_handle, fb_bytes.data());
        rt.register_host_function(fb_handle, &dummy_host_fn, "vec4_k");
        rt.set_capture_fatbins(false);

        rt.begin_session(/*cycle_budget=*/20000000ULL, /*write_only=*/false, /*enable_sace=*/true);

        void* d_in = rt.pluggable_malloc(4096, 0, nullptr);
        void* d_out = rt.pluggable_malloc(4096, 0, nullptr);
        uint64_t p_in = reinterpret_cast<uint64_t>(d_in);
        uint64_t p_out = reinterpret_cast<uint64_t>(d_out);
        int32_t n_vec = 64;
        void* launch_args[3] = {&p_in, &p_out, &n_vec};

        // Aligned launch -> must dispatch fast "vec4_k" entry!
        bool handled = false;
        int rc = rt.dispatch_cudart_launch(&dummy_host_fn, LaunchDims{1, 1, 1, 64, 1, 1, 0}, launch_args, nullptr, handled);
        KG_ASSERT(handled && rc == 0, "expected sandboxed cudart launch to succeed");
        KG_ASSERT(fake->last_launched_func_name() == "vec4_k",
                  "aligned cudart launch must dispatch SACE fast entry vec4_k, got: " + fake->last_launched_func_name());

        // Misaligned (+4 bytes) launch -> must dispatch fallback "vec4_k__kg_checked" entry!
        uint64_t p_mis = p_in + 4;
        void* mis_args[3] = {&p_mis, &p_out, &n_vec};
        rc = rt.dispatch_cudart_launch(&dummy_host_fn, LaunchDims{1, 1, 1, 64, 1, 1, 0}, mis_args, nullptr, handled);
        KG_ASSERT(handled && rc == 0, "expected misaligned fallback launch to succeed");
        KG_ASSERT(fake->last_launched_func_name() == "vec4_k__kg_checked",
                  "misaligned cudart launch must dispatch checked clone vec4_k__kg_checked");

        // Deferred async free during active session: memory remains mapped until end_session()!
        rt.pluggable_free(d_in, 4096, 0, nullptr);
        KG_ASSERT(fake->query_va_perms(p_in) == KG_PERM_RW,
                  "pluggable_free inside active session must defer unmap until end_session");

        FaultReport srep = rt.end_session();
        KG_ASSERT(srep.is_clean(), "expected clean session report");
        KG_ASSERT(fake->query_va_perms(p_in) == KG_PERM_NONE,
                  "end_session must unmap deferred VMM allocations");
        rt.pluggable_free(d_out, 4096, 0, nullptr);
        rt.set_vmm_alloc_mode(false);

        // LRU CUmodule eviction across 5 distinct fatbins when max_cached_fatbins == 3
        void* fb_slots[5] = {};
        int host_fns[5] = {1, 2, 3, 4, 5};
        for (int i = 0; i < 5; ++i) {
            rt.set_capture_fatbins(true);
            rt.register_fatbin(&fb_slots[i], fb_bytes.data());
            rt.register_host_function(&fb_slots[i], &host_fns[i], "vec4_k");
            rt.set_capture_fatbins(false);
            rt.begin_session(20000000ULL, false, true);
            bool h = false;
            rt.dispatch_cudart_launch(&host_fns[i], LaunchDims{1, 1, 1, 64, 1, 1, 0}, nullptr, nullptr, h);
            (void)rt.end_session();
        }
        // 1 initial + 5 loop = 6 registered, capped at max_cached_fatbins=3 -> at most 3 loaded modules!
        KG_ASSERT(fake->loaded_module_count() <= 3,
                  "SandboxRuntime must evict and unload LRU CUmodules at session end");

        // Explicit __cudaUnregisterFatBinary unloads module immediately
        size_t before_unreg = fake->loaded_module_count();
        rt.unregister_fatbin(&fb_slots[4]);
        KG_ASSERT(fake->loaded_module_count() + 1 == before_unreg,
                  "unregister_fatbin must unload cached CUmodule");

        // Canary 0x5A5A5A5A corruption oracle test
        rt.set_canary_alloc_mode(true);
        void* c_ptr = rt.pluggable_malloc(256, 0, nullptr);
        uint32_t checked = 0;
        KG_ASSERT(rt.check_canaries(&checked) == 0 && checked == 1, "fresh canary block must be clean");
        // Smash 4 bytes immediately past the 256-byte user buffer (in the trailing canary pad!)
        const uint32_t bad_word = 0xDEADC0DEu;
        fake->memcpy_htod(reinterpret_cast<uint64_t>(c_ptr) + 256, &bad_word, 4, nullptr);
        rt.pluggable_free(c_ptr, 256, 0, nullptr); // even freed blocks inside a round must be audited!
        KG_ASSERT(rt.check_canaries(&checked) == 1 && checked == 1,
                  "trailing canary smash on freed intermediate tensor must be detected");
        rt.clear_canaries();
        rt.set_canary_alloc_mode(false);
    }

    // 3. Hybrid Sub-Granule Slab Pool + Async Session Audit + Semantic Fault Address Diagnosis
    {
        auto fake2 = std::make_shared<FakeCudaDriverAdapter>();
        VmmArena arena(0, /*enable_handle_caching=*/true, fake2);
        arena.init();
        arena.set_slab_suballoc(true, 256ULL * 1024ULL);

        // Allocate 500 small 1 KiB tensors (500 KiB logical total):
        // Dedicated 2 MiB mode would consume 1,000 MiB (500 granules); Slab Pool must use <= 4 granules (<= 8 MiB)!
        std::vector<VmmAllocation> smalls;
        for (int i = 0; i < 500; ++i) {
            auto al = arena.allocate(1024, KG_PERM_RW, "small_" + std::to_string(i), false);
            KG_ASSERT((al.data_ptr & 511ULL) == 0, "slab sub-allocation must be 512-byte aligned");
            if (!smalls.empty() && al.va_base == smalls.back().va_base) {
                KG_ASSERT(al.data_ptr >= smalls.back().data_ptr + 1024 + 8192,
                          "adjacent slab sub-allocations must be separated by >= 8 KiB (leading+trailing 4 KiB) redzones");
            }
            smalls.push_back(al);
        }
        auto st = arena.stats();
        KG_ASSERT(st.slab_suballocations == 500, "expected 500 active slab sub-allocations");
        KG_ASSERT(st.total_physical_bytes <= 8ULL * 1024ULL * 1024ULL,
                  "500 x 1 KiB slab allocations must use <= 8 MiB physical HBM (vs 1000 MiB dedicated)");

        // Ref ground-truth tensor MUST bypass slab and still receive dedicated PROT_NONE VMM granule!
        auto ref = arena.allocate(1024, KG_PERM_READ, "gt_ref", /*is_ref_ground_truth=*/true);
        arena.lock_ref_regions_for_launch();
        KG_ASSERT(fake2->query_va_perms(ref.data_ptr) == KG_PERM_NONE,
                  "ground-truth ref tensor must still receive dedicated hardware PROT_NONE granule");
        KG_ASSERT(fake2->query_va_perms(smalls[0].data_ptr) == KG_PERM_RW,
                  "locking ref_ground_truth must not revoke RW permissions on slab chunks");

        // Semantic fault diagnosis: +4B past end of smalls[1] & -16B underflow before smalls[0]
        auto snap = arena.snapshot_regions();
        KG_ASSERT(snap.regions.size() == 501, "snapshot must contain all 500 slab tensors + 1 ref tensor");
        std::string diag_oob = describe_fault_address(
            snap, smalls[1].data_ptr + 1028, KG_FAULT_GLOBAL_WRITE_OOB, {smalls[0].data_ptr, smalls[1].data_ptr});
        KG_ASSERT(diag_oob.find("Arg #1") != std::string::npos &&
                      diag_oob.find("small_1") != std::string::npos &&
                      diag_oob.find("+4 B past end") != std::string::npos,
                  "expected semantic Arg #1 overflow diagnosis, got: " + diag_oob);

        // Free all 500 smalls -> bump cursors reset with 0 new granules on re-allocation!
        size_t gran_before = fake2->live_granule_count();
        for (const auto& al : smalls) arena.free_allocation(al.id);
        for (int i = 0; i < 500; ++i) {
            (void)arena.allocate(1024, KG_PERM_RW, "reuse_" + std::to_string(i), false);
        }
        KG_ASSERT(fake2->live_granule_count() == gran_before,
                  "slab bump reset must reuse existing slab chunks with 0 new cuMemCreate calls");
        arena.free_all_allocations();

        // Async multi-launch session in SandboxRuntime: 0 per-launch stream syncs!
        SandboxRuntime rt2(fake2, 8);
        rt2.set_vmm_alloc_mode(true);
        const std::string k_ptx =
            ".version 8.0\n.target sm_80\n.address_size 64\n"
            ".visible .entry k_nop(.param .u64 p0, .param .u64 p1) {\n"
            "    .reg .b64 %rd<3>;\n"
            "    ld.param.u64 %rd1, [p0];\n"
            "    ld.param.u64 %rd2, [p1];\n"
            "    st.global.u32 [%rd2], 1;\n"
            "    ret;\n"
            "}\n";
        auto fb_b = make_synthetic_fatbin(k_ptx, false);
        void* fbh = nullptr;
        int hfn = 99;
        rt2.set_capture_fatbins(true);
        rt2.register_fatbin(&fbh, fb_b.data());
        rt2.register_host_function(&fbh, &hfn, "k_nop");
        rt2.set_capture_fatbins(false);

        void* fake_stream = reinterpret_cast<void*>(0x1234ULL);
        fake2->reset_counters();
        rt2.begin_session(20000000ULL, false, true);
        void* p0 = rt2.pluggable_malloc(4096, 0, fake_stream);
        void* p1 = rt2.pluggable_malloc(4096, 0, fake_stream);
        uint64_t up0 = reinterpret_cast<uint64_t>(p0);
        uint64_t up1 = reinterpret_cast<uint64_t>(p1);
        void* kargs[2] = {&up0, &up1};
        for (int step = 0; step < 8; ++step) {
            bool h = false;
            int rc = rt2.dispatch_cudart_launch(&hfn, LaunchDims{1, 1, 1, 64, 1, 1, 0}, kargs, fake_stream, h);
            KG_ASSERT(h && rc == 0, "async launch failed");
        }
        KG_ASSERT(fake2->synchronize_stream_calls() == 0,
                  "SandboxRuntime must NOT call synchronize_stream after every kernel launch!");
        FaultReport rep2 = rt2.end_session();
        KG_ASSERT(rep2.is_clean(), "expected clean async session");
        rt2.pluggable_free(p0, 4096, 0, nullptr);
        rt2.pluggable_free(p1, 4096, 0, nullptr);
    }
}

void test_atc27_sace_soundness_and_hopper_upgrades() {
    // 1. SACE: rem.s32 + join block + positive divisor precondition (bias_gelu pattern)
    const std::string rem_join_ptx = R"(
.version 8.0
.target sm_80
.address_size 64
.visible .entry bias_gelu_k(
    .param .u64 p_x,
    .param .u64 p_bias,
    .param .u64 p_out,
    .param .u32 n_elems,
    .param .u32 cols
) {
    .reg .pred %p<2>;
    .reg .f32 %f<4>;
    .reg .b32 %r<8>;
    .reg .b64 %rd<12>;
    ld.param.u64 %rd1, [p_x];
    ld.param.u64 %rd2, [p_bias];
    ld.param.u64 %rd3, [p_out];
    ld.param.u32 %r3, [n_elems];
    ld.param.u32 %r2, [cols];
    mov.u32 %r4, %ctaid.x;
    mov.u32 %r5, %ntid.x;
    mov.u32 %r6, %tid.x;
    mad.lo.s32 %r1, %r4, %r5, %r6;
    setp.ge.s32 %p1, %r1, %r3;
    @%p1 bra $L_DONE;
    cvta.to.global.u64 %rd4, %rd1;
    mul.wide.s32 %rd5, %r1, 4;
    add.s64 %rd6, %rd4, %rd5;
    rem.s32 %r7, %r1, %r2;
    cvta.to.global.u64 %rd7, %rd2;
    mul.wide.s32 %rd8, %r7, 4;
    add.s64 %rd9, %rd7, %rd8;
    ld.global.nc.f32 %f1, [%rd9];
    ld.global.nc.f32 %f2, [%rd6];
    add.f32 %f3, %f1, %f2;
    cvta.to.global.u64 %rd10, %rd3;
    add.s64 %rd11, %rd10, %rd5;
    st.global.f32 [%rd11], %f3;
$L_DONE:
    ret;
}
)";
    RewriteConfig cfg_dual;
    cfg_dual.enable_dual_entry_dispatch = true;
    auto rr_rem = rewrite_ptx(rem_join_ptx, cfg_dual);
    KG_ASSERT(rr_rem.success, "rem_join_ptx rewrite failed");
    KG_ASSERT(rr_rem.stats.eliminated_static_affine == 3 && rr_rem.stats.dynamic_fast_checks == 0,
              "bias_gelu rem.s32 + join block must eliminate all 3/3 global mem ops");
    const auto* rem_plan = rr_rem.find_entry_plan("bias_gelu_k");
    RegionSnapshot snap_rem{{{0x100000ULL, 4096, KG_PERM_READ, 1, false, ""},
                             {0x200000ULL, 256, KG_PERM_READ, 2, false, ""},
                             {0x300000ULL, 4096, KG_PERM_RW, 3, false, ""}}};
    // Valid cols=64 -> fast entry; cols=0 -> MUST fail precondition (rem by 0 is unsafe)!
    auto p_rem_ok = rem_plan->prepare_launch(snap_rem, {0x100000ULL, 0x200000ULL, 0x300000ULL, 1024ULL, 64ULL});
    KG_ASSERT(p_rem_ok.preconditions_satisfied && !p_rem_ok.used_checked_clone, "cols=64 must use fast entry");
    auto p_rem_zero = rem_plan->prepare_launch(snap_rem, {0x100000ULL, 0x200000ULL, 0x300000ULL, 1024ULL, 0ULL});
    KG_ASSERT(!p_rem_zero.preconditions_satisfied && p_rem_zero.used_checked_clone,
              "cols=0 in rem.s32 must reject fast-path precondition");

    // 2. SACE: Two-loop 2D row*cols + col reduction with mutated tid register (rmsnorm pattern)
    const std::string rms_ptx = R"(
.version 8.0
.target sm_80
.address_size 64
.visible .entry rms_k(
    .param .u64 p_x, .param .u64 p_w, .param .u64 p_out,
    .param .u32 rows, .param .u32 cols
) {
    .reg .pred %p<6>;
    .reg .f32 %f<10>;
    .reg .b32 %r<20>;
    .reg .b64 %rd<14>;
    .shared .align 4 .b8 ssum[1024];
    ld.param.u64 %rd6, [p_x];
    ld.param.u64 %rd4, [p_w];
    ld.param.u64 %rd5, [p_out];
    ld.param.u32 %r13, [rows];
    ld.param.u32 %r12, [cols];
    cvta.to.global.u64 %rd1, %rd6;
    mov.u32 %r19, %tid.x;
    mov.u32 %r2, %ctaid.x;
    setp.ge.s32 %p1, %r2, %r13;
    @%p1 bra $L_EXIT;
    setp.ge.s32 %p2, %r19, %r12;
    @%p2 bra $L_SYNC;
    mul.lo.s32 %r3, %r2, %r12;
    mov.u32 %r4, %ntid.x;
    mov.u32 %r18, %r19;
$L_LOOP1:
    add.s32 %r14, %r18, %r3;
    mul.wide.s32 %rd7, %r14, 4;
    add.s64 %rd8, %rd1, %rd7;
    ld.global.nc.f32 %f1, [%rd8];
    add.s32 %r18, %r18, %r4;
    setp.lt.s32 %p3, %r18, %r12;
    @%p3 bra $L_LOOP1;
$L_SYNC:
    bar.sync 0;
    @%p2 bra $L_EXIT;
    mul.lo.s32 %r8, %r2, %r12;
    mov.u32 %r9, %ntid.x;
    cvta.to.global.u64 %rd2, %rd4;
    cvta.to.global.u64 %rd3, %rd5;
$L_LOOP2:
    add.s32 %r17, %r19, %r8;
    mul.wide.s32 %rd9, %r17, 4;
    add.s64 %rd10, %rd1, %rd9;
    ld.global.nc.f32 %f2, [%rd10];
    mul.wide.s32 %rd11, %r19, 4;
    add.s64 %rd12, %rd2, %rd11;
    ld.global.nc.f32 %f3, [%rd12];
    add.f32 %f4, %f2, %f3;
    add.s64 %rd13, %rd3, %rd9;
    st.global.f32 [%rd13], %f4;
    add.s32 %r19, %r19, %r9;
    setp.lt.s32 %p5, %r19, %r12;
    @%p5 bra $L_LOOP2;
$L_EXIT:
    ret;
}
)";
    auto rr_rms = rewrite_ptx(rms_ptx, cfg_dual);
    KG_ASSERT(rr_rms.success, "rms_ptx rewrite failed");
    KG_ASSERT(rr_rms.stats.eliminated_static_affine == 4 && rr_rms.stats.dynamic_fast_checks == 0,
              "rmsnorm 2D reduction must achieve 4/4 (100%) global SACE elimination");
    KG_ASSERT(rr_rms.stats.uniform_barriers_kept == 1 && rr_rms.stats.soft_barriers_rewritten == 0,
              "finite-loop rmsnorm must keep hardware bar.sync 0");

    // 3. SACE: Positive & negative halo shifted guards (conv1d_k7 pattern)
    const std::string halo_ptx = R"(
.version 8.0
.target sm_80
.address_size 64
.visible .entry halo_k(.param .u64 p_in, .param .u32 n) {
    .reg .pred %p<7>;
    .reg .b32 %r<11>;
    .reg .b64 %rd<5>;
    .reg .f32 %f<4>;
    ld.param.u64 %rd1, [p_in];
    ld.param.u32 %r4, [n];
    mov.u32 %r5, %ctaid.x;
    shl.b32 %r6, %r5, 8;
    mov.u32 %r1, %tid.x;
    add.s32 %r2, %r6, %r1;
    cvta.to.global.u64 %rd2, %rd1;
    mul.wide.s32 %rd3, %r2, 4;
    add.s64 %rd4, %rd2, %rd3;
    add.s32 %r9, %r2, -3;
    setp.lt.s32 %p3, %r9, 0;
    setp.ge.s32 %p4, %r9, %r4;
    or.pred %p5, %p3, %p4;
    @%p5 bra $L_RIGHT;
    ld.global.nc.f32 %f1, [%rd4+-12];
$L_RIGHT:
    add.s32 %r10, %r2, 256;
    setp.ge.s32 %p6, %r10, %r4;
    @%p6 bra $L_END;
    ld.global.nc.f32 %f2, [%rd4+1024];
$L_END:
    ret;
}
)";
    auto rr_halo = rewrite_ptx(halo_ptx, cfg_dual);
    KG_ASSERT(rr_halo.success && rr_halo.stats.eliminated_static_affine == 2,
              "both -3 left halo and +256 right halo loads must be statically eliminated by SACE");

    // 4. Soundness: Unbounded loop watchdog + uniform bar.sync MUST demote bar.sync to prevent CTA hang!
    const std::string wd_bar_ptx = R"(
.version 8.0
.target sm_80
.address_size 64
.visible .entry wd_bar_k(.param .u64 p, .param .s32 flag) {
    .reg .pred %p<2>;
    .reg .b32 %r<3>;
    ld.param.s32 %r1, [flag];
$SPIN:
    bar.sync 0;
    setp.gt.s32 %p1, %r1, 0;
    @%p1 bra $SPIN;
    ret;
}
)";
    auto rr_wd_bar = rewrite_ptx(wd_bar_ptx);
    KG_ASSERT(rr_wd_bar.success, "wd_bar_ptx rewrite failed");
    KG_ASSERT(rr_wd_bar.stats.instrumented_loop_backedges == 1 &&
                  rr_wd_bar.stats.uniform_barriers_kept == 0 &&
                  rr_wd_bar.stats.soft_barriers_rewritten == 1,
              "bar.sync inside kernel with active loop watchdog must demote to abort-polling soft barrier");

    // 5. Soundness: .local stack array static SACE vs dynamic OOB check
    const std::string local_oob_ptx = R"(
.version 8.0
.target sm_80
.address_size 64
.visible .entry local_k(.param .u64 p_out, .param .u32 dyn_off) {
    .reg .b32 %r<4>;
    .reg .b64 %rd<5>;
    .reg .f32 %f<3>;
    .local .align 8 .b8 __local_depot0[64];
    ld.param.u32 %r1, [dyn_off];
    st.local.f32 [__local_depot0+16], 0f3f800000;
    mov.u64 %rd1, __local_depot0;
    cvt.u64.u32 %rd2, %r1;
    add.u64 %rd3, %rd1, %rd2;
    st.local.f32 [%rd3], 0f40000000;
    ret;
}
)";
    auto rr_loc = rewrite_ptx(local_oob_ptx);
    KG_ASSERT(rr_loc.success, "local_oob_ptx rewrite failed: " + rr_loc.error_msg);
    KG_ASSERT(rr_loc.stats.total_local_mem_ops == 2 && rr_loc.stats.eliminated_static_local == 1,
              "static in-bounds .local spill must be eliminated while dynamic .local offset is checked");
    KG_ASSERT(rr_loc.rewritten_ptx.find(std::to_string(KG_FAULT_LOCAL_OOB)) != std::string::npos,
              "dynamic .local OOB must record KG_FAULT_LOCAL_OOB");

    // 6. Hopper sm_90a: Fail-Closed on cp.async.bulk.tensor & barrier.cluster, exact span on wgmma.mma_async
    const std::string hopper_tma_reject_ptx = R"(
.version 8.4
.target sm_90a
.address_size 64
.visible .entry hopper_tma_k(.param .u64 tmap_ptr) {
    .reg .b32 %r<4>;
    .reg .b64 %rd<2>;
    .shared .align 128 .b8 smem_tile[4096];
    .shared .align 8 .b64 mbar[1];
    ld.param.u64 %rd1, [tmap_ptr];
    mov.u32 %r1, smem_tile;
    mov.u32 %r2, mbar;
    cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%r1], [%rd1, {0, 0}], [%r2];
    ret;
}
)";
    auto rr_tma_rej = rewrite_ptx(hopper_tma_reject_ptx);
    KG_ASSERT(!rr_tma_rej.success && rr_tma_rej.error_msg.find("PTX Admission Gate") != std::string::npos,
              "Hopper cp.async.bulk.tensor / shared::cluster must Fail-Closed in Admission Gate");

    const std::string hopper_cluster_bar_ptx = R"(
.version 8.4
.target sm_90a
.address_size 64
.visible .entry hopper_cbar_k() {
    barrier.cluster.arrive;
    barrier.cluster.wait;
    ret;
}
)";
    auto rr_cbar_rej = rewrite_ptx(hopper_cluster_bar_ptx);
    KG_ASSERT(!rr_cbar_rej.success && rr_cbar_rej.error_msg.find("PTX Admission Gate") != std::string::npos,
              "Hopper barrier.cluster must Fail-Closed in Admission Gate");

    const std::string hopper_wgmma_ptx = R"(
.version 8.7
.target sm_90a
.address_size 64
.visible .entry hopper_wgmma_k(.param .u64 desc_a, .param .u64 desc_b) {
    .reg .b64 %rd<4>;
    .reg .f32 %f<16>;
    .shared .align 128 .b8 smem_tile[8192];
    ld.param.u64 %rd2, [desc_a];
    ld.param.u64 %rd3, [desc_b];
    wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 {%f0, %f1, %f2, %f3}, %rd2, %rd3, 1, 1, 1, 0, 0;
    ret;
}
)";
    auto rr_wgmma_default = rewrite_ptx(hopper_wgmma_ptx);
    KG_ASSERT(!rr_wgmma_default.success &&
                  rr_wgmma_default.error_msg.find("PTX Admission Gate") != std::string::npos,
              "Hopper wgmma.mma_async must Fail-Closed by default pending H100 silicon validation");

    RewriteConfig cfg_wgmma_exp;
    cfg_wgmma_exp.analysis.allow_unverified_sm90_wgmma = true;
    auto rr_wgmma = rewrite_ptx(hopper_wgmma_ptx, cfg_wgmma_exp);
    KG_ASSERT(rr_wgmma.success, "Hopper wgmma experimental PTX rewrite failed: " + rr_wgmma.error_msg);
    KG_ASSERT(rr_wgmma.rewritten_ptx.find("16383") != std::string::npos &&
                  rr_wgmma.rewritten_ptx.find("2048") != std::string::npos &&
                  rr_wgmma.rewritten_ptx.find("0x3FF1C000C000C000U") != std::string::npos,
              "Hopper wgmma m64n64k16.f16 must guard 14-bit start + LBO/SBO + reserved bits + 2048B dense shared span");

    // 7. Bounds-Clamping SFI baseline mode (emits address clamp without fault bitmap / abort)
    RewriteConfig cfg_clamp;
    cfg_clamp.analysis.enable_sace = false;
    cfg_clamp.clamping_only_sfi = true;
    const std::string simple_st = R"(
.version 8.0
.target sm_80
.address_size 64
.visible .entry clamp_k(.param .u64 p_out, .param .u32 idx) {
    .reg .b32 %r1;
    .reg .b64 %rd<4>;
    ld.param.u64 %rd1, [p_out];
    ld.param.u32 %r1, [idx];
    mul.wide.u32 %rd2, %r1, 4;
    add.u64 %rd3, %rd1, %rd2;
    st.global.f32 [%rd3], 0f3f800000;
    ret;
}
)";
    auto rr_clamp = rewrite_ptx(simple_st, cfg_clamp);
    KG_ASSERT(rr_clamp.success, "clamping_only_sfi rewrite failed");
    KG_ASSERT(rr_clamp.rewritten_ptx.find("min.u64") != std::string::npos &&
                  rr_clamp.rewritten_ptx.find("max.u64") != std::string::npos &&
                  rr_clamp.rewritten_ptx.find("atom.global.or.b32") == std::string::npos,
              "clamping_only_sfi must clamp address via min/max without recording faults");

    // 7. 32-bit signed index wrap guard on >INT32_MAX tensors (KernelBench 38_L1Norm_ wild case):
    //    base shape (32768 x 65535 = 2,147,450,880 <= INT32_MAX) satisfies Grid2D preconditions,
    //    while prime shape (32771 x 65535 = 2,147,647,485 > INT32_MAX) MUST fall back to checked clone!
    const std::string l1norm_ptx = R"(
.version 8.0
.target sm_80
.address_size 64
.visible .entry l1norm_row(.param .u64 p_x, .param .u64 p_y, .param .u32 dim) {
    .reg .pred %p1;
    .reg .b32 %r<6>;
    .reg .b64 %rd<6>;
    .reg .f32 %f1;
    ld.param.u64 %rd1, [p_x];
    ld.param.u64 %rd2, [p_y];
    ld.param.u32 %r1, [dim];
    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %tid.x;
    setp.ge.u32 %p1, %r3, %r1;
    @%p1 bra $DONE;
    mul.lo.s32 %r4, %r2, %r1;
    add.s32 %r5, %r4, %r3;
    mul.wide.s32 %rd3, %r5, 4;
    add.u64 %rd4, %rd1, %rd3;
    ld.global.f32 %f1, [%rd4];
    add.u64 %rd5, %rd2, %rd3;
    st.global.f32 [%rd5], %f1;
$DONE:
    ret;
}
)";
    RewriteConfig cfg_l1;
    cfg_l1.enable_dual_entry_dispatch = true;
    auto rr_l1 = rewrite_ptx(l1norm_ptx, cfg_l1);
    const RewrittenEntryPlan* l1_plan = rr_l1.find_entry_plan("l1norm_row");
    KG_ASSERT(rr_l1.success && l1_plan != nullptr && rr_l1.stats.eliminated_static_affine == 2,
              "l1norm_row Grid2D SACE rewrite failed");
    uint64_t bx = 0x100000000ULL;
    uint64_t by = 0x400000000ULL;
    uint64_t huge_bytes = 32771ULL * 65535ULL * 4ULL;
    RegionSnapshot huge_snap;
    huge_snap.regions.push_back(RegionEntry{bx, huge_bytes, KG_PERM_READ, 1, false, ""});
    huge_snap.regions.push_back(RegionEntry{by, huge_bytes, KG_PERM_RW, 2, false, ""});
    LaunchPolicy pol_l1{50000000ULL, 0x3FFu};
    uint32_t dim_val = 65535;
    void* l1_args[3] = {&bx, &by, &dim_val};
    auto ok_base = l1_plan->prepare_launch_from_cudart(huge_snap, l1_args, LaunchDims{32768, 1, 1, 256, 1, 1, 0}, pol_l1);
    KG_ASSERT(ok_base.preconditions_satisfied && !ok_base.used_checked_clone,
              "32768 x 65535 (=2,147,450,880 <= INT32_MAX) should take fast entry");
    auto wrap_prime = l1_plan->prepare_launch_from_cudart(huge_snap, l1_args, LaunchDims{32771, 1, 1, 256, 1, 1, 0}, pol_l1);
    KG_ASSERT(!wrap_prime.preconditions_satisfied && wrap_prime.used_checked_clone,
              "32771 x 65535 (> INT32_MAX) MUST reject fast path and dispatch l1norm_row__kg_checked!");

    // 8. Product-bounded nested param loop watchdog: 8192 x 8192 serial per-thread Matmul MUST dispatch checked clone!
    const std::string nested_loop_ptx = R"(
.version 8.0
.target sm_80
.address_size 64
.visible .entry serial_mm(.param .u64 p_out, .param .u32 N, .param .u32 K) {
    .reg .pred %p<3>;
    .reg .b32 %r<5>;
    .reg .b64 %rd1;
    ld.param.u64 %rd1, [p_out];
    ld.param.u32 %r1, [N];
    ld.param.u32 %r2, [K];
    mov.u32 %r3, 0;
$OUTER:
    mov.u32 %r4, 0;
$INNER:
    add.u32 %r4, %r4, 1;
    setp.lt.u32 %p2, %r4, %r2;
    @%p2 bra $INNER;
    add.u32 %r3, %r3, 1;
    setp.lt.u32 %p1, %r3, %r1;
    @%p1 bra $OUTER;
    st.global.f32 [%rd1], 0f00000000;
    ret;
}
)";
    auto rr_nl = rewrite_ptx(nested_loop_ptx, cfg_l1);
    const RewrittenEntryPlan* nl_plan = rr_nl.find_entry_plan("serial_mm");
    KG_ASSERT(rr_nl.success && nl_plan != nullptr, "serial_mm rewrite failed");
    uint32_t dim_8192 = 8192;
    void* nl_args[3] = {&by, &dim_8192, &dim_8192};
    auto nl_prep = nl_plan->prepare_launch_from_cudart(huge_snap, nl_args, LaunchDims{4, 1, 1, 256, 1, 1, 0}, pol_l1);
    KG_ASSERT(!nl_prep.preconditions_satisfied && nl_prep.used_checked_clone,
              "8192 x 8192 2-deep per-thread loop nest MUST reject fast path so clock64() watchdog aborts hangs!");

    // 9. 3D batched pointer arithmetic (A + batch_id*batch_stride + row*row_stride + col) MUST NOT
    //    drop prior 2D offsets and falsely collapse to 1D `A + col` SACE!
    const std::string bmm3d_ptx = R"(
.version 8.0
.target sm_80
.address_size 64
.visible .entry bmm3d_k(
    .param .u64 A_ptr,
    .param .u64 out_ptr,
    .param .u32 batch_stride,
    .param .u32 row_stride,
    .param .u32 K
) {
    .reg .pred %p1;
    .reg .b32 %r<9>;
    .reg .b64 %rd<9>;
    .reg .f32 %f1;
    ld.param.u64 %rd1, [A_ptr];
    ld.param.u64 %rd2, [out_ptr];
    ld.param.u32 %r1, [batch_stride];
    ld.param.u32 %r2, [row_stride];
    ld.param.u32 %r3, [K];
    mov.u32 %r4, %ctaid.y;
    mul.lo.s32 %r5, %r1, %r4;
    mul.wide.s32 %rd3, %r5, 4;
    add.s64 %rd4, %rd1, %rd3;
    mov.u32 %r6, %ctaid.x;
    mul.lo.s32 %r7, %r6, %r2;
    mul.wide.s32 %rd5, %r7, 4;
    add.s64 %rd6, %rd4, %rd5;
    mov.u32 %r8, %tid.x;
    setp.lt.u32 %p1, %r8, %r3;
    mul.wide.u32 %rd7, %r8, 4;
    add.s64 %rd8, %rd6, %rd7;
    @%p1 ld.global.f32 %f1, [%rd8];
    @%p1 st.global.f32 [%rd2], %f1;
    ret;
}
)";
    RewriteConfig cfg_bmm;
    cfg_bmm.abi_mode = CtxAbiMode::ConstSymbol;
    cfg_bmm.enable_dual_entry_dispatch = false;
    auto rr_bmm = rewrite_ptx(bmm3d_ptx, cfg_bmm);
    KG_ASSERT(rr_bmm.success && rr_bmm.stats.eliminated_static_affine <= 1 && rr_bmm.stats.dynamic_fast_checks >= 1,
              "3D batched pointer A + batch*bs + row*rs + col MUST keep dynamic bounds check on A!");
}

void test_atc27_runtime_multistream_cudagraph_and_antitamper() {
    auto fake = std::make_shared<FakeCudaDriverAdapter>();
    SandboxRuntime rt(fake, 8);
    rt.set_vmm_alloc_mode(true);
    rt.set_slab_suballoc_mode(true, 256ULL * 1024ULL);

    const std::string k_ptx = R"(
.version 8.0
.target sm_80
.address_size 64
.visible .entry stream_k(.param .u64 p_in, .param .u64 p_out, .param .u32 n) {
    .reg .pred %p1;
    .reg .b32 %r<3>;
    .reg .b64 %rd<5>;
    .reg .f32 %f1;
    ld.param.u64 %rd1, [p_in];
    ld.param.u64 %rd2, [p_out];
    ld.param.u32 %r1, [n];
    mov.u32 %r2, %tid.x;
    setp.ge.u32 %p1, %r2, %r1;
    @%p1 bra $DONE;
    mul.wide.u32 %rd3, %r2, 4;
    add.u64 %rd4, %rd1, %rd3;
    ld.global.f32 %f1, [%rd4];
    add.u64 %rd4, %rd2, %rd3;
    st.global.f32 [%rd4], %f1;
$DONE:
    ret;
}
)";
    auto fb = make_synthetic_fatbin(k_ptx, false);
    void* fbh = nullptr;
    int host_fn = 77;
    rt.set_capture_fatbins(true);
    rt.register_fatbin(&fbh, fb.data());
    rt.register_host_function(&fbh, &host_fn, "stream_k");
    rt.set_capture_fatbins(false);

    // 1. Multi-stream ExtraParam cudart dispatch (zero __kg_ctx_global symbol race!)
    rt.begin_session(20000000ULL, false, true);
    void* d_in = rt.pluggable_malloc(4096, 0, nullptr);
    void* d_out = rt.pluggable_malloc(4096, 0, nullptr);
    uint64_t u_in = reinterpret_cast<uint64_t>(d_in);
    uint64_t u_out = reinterpret_cast<uint64_t>(d_out);
    uint32_t n_elems = 64;
    void* args[3] = {&u_in, &u_out, &n_elems};

    void* stream_a = reinterpret_cast<void*>(0xA001ULL);
    void* stream_b = reinterpret_cast<void*>(0xB002ULL);
    bool h_a = false, h_b = false;
    int rc_a = rt.dispatch_cudart_launch(&host_fn, LaunchDims{1, 1, 1, 64, 1, 1, 0}, args, stream_a, h_a);
    uint64_t ctx_a = fake->last_launched_extra_u64_param(3);
    int rc_b = rt.dispatch_cudart_launch(&host_fn, LaunchDims{1, 1, 1, 64, 1, 1, 0}, args, stream_b, h_b);
    uint64_t ctx_b = fake->last_launched_extra_u64_param(3);
    KG_ASSERT(h_a && h_b && rc_a == 0 && rc_b == 0, "concurrent multi-stream launches must succeed");
    KG_ASSERT(ctx_a != 0 && ctx_b != 0 && ctx_a != ctx_b,
              "concurrent launches must pass distinct ExtraParam dctx slots without __kg_ctx_global race");

    // 2. CUDA Graph stream capture compatibility (no sync_context, no uncaptured events, persistent staging)
    void* cap_stream = reinterpret_cast<void*>(0xC003ULL);
    fake->set_stream_capturing(cap_stream, true);
    fake->reset_counters();
    rt.enable_kernel_timing(true);
    for (int i = 0; i < 600; ++i) {
        bool hc = false;
        int rcc = rt.dispatch_cudart_launch(&host_fn, LaunchDims{1, 1, 1, 64, 1, 1, 0}, args, cap_stream, hc);
        KG_ASSERT(hc && rcc == 0, "stream-captured launch failed");
    }
    KG_ASSERT(fake->synchronize_context_calls() == 0 && fake->synchronize_stream_calls() == 0,
              "stream capture must NEVER call blocking cuCtxSynchronize or cuStreamSynchronize");
    fake->set_stream_capturing(cap_stream, false);
    rt.enable_kernel_timing(false);
    FaultReport cap_rep = rt.end_session();
    KG_ASSERT(cap_rep.is_clean(), "stream-captured session should be clean");

    // 3. Host cudaMemcpy / cudaMemset anti-tamper & Hopper TMA descriptor validation
    rt.begin_session(20000000ULL, false, true);
    void* rw_buf = rt.pluggable_malloc(2048, 0, nullptr); // <=256 KiB Slab RW tensor
    uint64_t rw_ptr = reinterpret_cast<uint64_t>(rw_buf);
    uint64_t ro_slab_ptr = 0x500000000ULL;
    uint64_t ref_ptr = 0x600000000ULL;
    rt.register_session_region(ro_slab_ptr, 2048, KG_PERM_READ, "ro_input", false);
    rt.register_session_region(ref_ptr, 2048, KG_PERM_READ, "ref_gt", true);

    KG_ASSERT(rt.validate_host_mem_write(rw_ptr, 2048), "in-bounds write to RW slab tensor must be allowed");
    KG_ASSERT(!rt.validate_host_mem_write(rw_ptr + 1024, 2048),
              "overflow host write past end of RW slab tensor must be blocked");
    KG_ASSERT(!rt.validate_host_mem_write(ro_slab_ptr, 64),
              "host write into KG_PERM_READ tensor must be blocked");
    KG_ASSERT(!rt.validate_host_mem_write(ref_ptr, 64),
              "host write into ref_ground_truth tensor must be blocked with REWARD_TAMPER");

    // Hopper TMA CUtensorMap validation: 16B aligned in-bounds OK; +8B unaligned or OOB blocked!
    KG_ASSERT(rt.validate_tensor_map_region(ro_slab_ptr, 1024, false),
              "16B-aligned in-bounds TMA tensor map must pass");
    KG_ASSERT(!rt.validate_tensor_map_region(ro_slab_ptr + 8, 512, false),
              "misaligned (+8B) TMA tensor map must be blocked");
    KG_ASSERT(!rt.validate_tensor_map_region(ro_slab_ptr, 4096, false),
              "OOB TMA tensor map span must be blocked");

    FaultReport tamper_rep = rt.end_session();
    KG_ASSERT(tamper_rep.has_oob() && tamper_rep.has_reward_tamper(),
              "blocked host tamper & TMA OOB must be recorded in session FaultReport");

    rt.pluggable_free(rw_buf, 2048, 0, nullptr);
    rt.pluggable_free(d_in, 4096, 0, nullptr);
    rt.pluggable_free(d_out, 4096, 0, nullptr);
}

void test_atc27_soundness_and_perf_regressions() {
    // 1. Same-line `;` statement splitting + multi-line /* ... */ comment handling
    {
        const std::string ptx = R"(
.version 8.0
.target sm_80
.address_size 64
.visible .entry semi_and_comment(.param .u64 p_out) {
    .reg .b64 %rd<3>;
    /* multi-line comment containing fake st.global.f32 [%rd1], 0f00000000;
       still inside block comment */ ld.param.u64 %rd1, [p_out]; st.global.f32 [%rd1], 0f3f800000;
    ret;
}
)";
        RewriteConfig cfg_nosace;
        cfg_nosace.analysis.enable_sace = false;
        auto rr = rewrite_ptx(ptx, cfg_nosace);
        KG_ASSERT(rr.success, "same-line ; + block comment rewrite failed: " + rr.error_msg);
        KG_ASSERT(rr.stats.total_global_mem_ops == 1 &&
                      (rr.stats.dynamic_fast_checks + rr.stats.dynamic_scan_checks) >= 1,
                  "second statement after ; on same line MUST be parsed and SFI-guarded");
    }

    // 2. call (%r0, %r1), evil_fn & default vprintf rejection
    {
        const std::string evil_call = R"(
.version 8.0
.target sm_80
.address_size 64
.visible .entry bad_ret_call(.param .u64 p_out) {
    .reg .b32 %r<4>;
    call (%r0, %r1), evil_external_fn, (%r2);
    ret;
}
)";
        auto rr = rewrite_ptx(evil_call);
        KG_ASSERT(!rr.success && rr.error_msg.find("PTX Admission Gate") != std::string::npos,
                  "multi-return call to unknown external fn MUST Fail-Closed");

        const std::string vprintf_ptx = R"(
.version 8.0
.target sm_80
.address_size 64
.visible .entry vp_k(.param .u64 fmt, .param .u64 args) {
    .reg .b32 %r0;
    .reg .b64 %rd<3>;
    ld.param.u64 %rd1, [fmt];
    ld.param.u64 %rd2, [args];
    call (%r0), vprintf, (%rd1, %rd2);
    ret;
}
)";
        auto rr_vp_def = rewrite_ptx(vprintf_ptx);
        KG_ASSERT(!rr_vp_def.success, "vprintf MUST be rejected by default (allow_vprintf=false)");
        RewriteConfig cfg_vp;
        cfg_vp.allow_vprintf = true;
        auto rr_vp_allow = rewrite_ptx(vprintf_ptx, cfg_vp);
        KG_ASSERT(rr_vp_allow.success, "vprintf should pass when allow_vprintf=true");
    }

    // 3. Unsupported unsafe opcodes (tex, suld, ldu, discard, bar.red, st.async) Fail-Closed
    {
        const std::vector<std::string> bad_ops = {
            "tex.2d.v4.f32.f32 {%f0, %f1, %f2, %f3}, [tex0, {%f4, %f5}];",
            "suld.b.1d.b32.trap %r1, [surf0, {%r2}];",
            "ldu.global.f32 %f0, [%rd1];",
            "discard.global.L2 [%rd1], 128;",
            "bar.red.popc.u32 %r1, 0, %p0;",
        };
        for (const auto& op : bad_ops) {
            std::string ptx = ".version 8.0\n.target sm_80\n.address_size 64\n"
                              ".visible .entry u_k(.param .u64 p) {\n"
                              ".reg .pred %p0; .reg .b32 %r<4>; .reg .b64 %rd<2>; .reg .f32 %f<6>;\n"
                              "ld.param.u64 %rd1, [p];\n" + op + "\nret;\n}\n";
            auto rr = rewrite_ptx(ptx);
            KG_ASSERT(!rr.success && rr.error_msg.find("PTX Admission Gate") != std::string::npos,
                      "Unsafe opcode MUST Fail-Closed: " + op);
        }
    }

    // 4. Multi-def stale constant / ConstAddr bypass + predicated mov + 4-op setp.lt.or soundness
    {
        const std::string stale_ptx = R"(
.version 8.0
.target sm_80
.address_size 64
.visible .entry stale_def_k(.param .u64 p_out, .param .u32 wild) {
    .reg .pred %p<3>;
    .reg .b32 %r<6>;
    .reg .b64 %rd<5>;
    ld.param.u64 %rd1, [p_out];
    ld.param.u32 %r2, [wild];
    mov.u32 %r1, 0;
    setp.eq.u32 %p1, %r2, 1;
    @%p1 mov.u32 %r1, %r2;
    mul.wide.u32 %rd2, %r1, 4;
    add.u64 %rd3, %rd1, %rd2;
    st.global.f32 [%rd3], 0f3f800000;
    ret;
}
)";
        auto rr = rewrite_ptx(stale_ptx);
        KG_ASSERT(rr.success && rr.stats.eliminated_static_affine == 0 &&
                      (rr.stats.dynamic_fast_checks + rr.stats.dynamic_scan_checks) >= 1,
                  "predicated overwrite of %r1 MUST prevent stale ConstAddr / 0-offset SACE elimination");

        const std::string setp4_ptx = R"(
.version 8.0
.target sm_80
.address_size 64
.visible .entry setp4_k(.param .u64 p_out, .param .u32 n, .param .u32 flag) {
    .reg .pred %p<3>;
    .reg .b32 %r<5>;
    .reg .b64 %rd<4>;
    ld.param.u64 %rd1, [p_out];
    ld.param.u32 %r1, [n];
    ld.param.u32 %r2, [flag];
    mov.u32 %r3, %tid.x;
    setp.ne.u32 %p0, %r2, 0;
    setp.lt.or.u32 %p1, %r3, %r1, %p0;
    mul.wide.u32 %rd2, %r3, 4;
    add.u64 %rd3, %rd1, %rd2;
    @%p1 st.global.f32 [%rd3], 0f3f800000;
    ret;
}
)";
        auto rr4 = rewrite_ptx(setp4_ptx);
        KG_ASSERT(rr4.success && rr4.stats.eliminated_static_affine == 0,
                  "4-operand setp.lt.or MUST NOT be accepted as a valid upper-bound SACE guard");
    }

    // 5. Negative .s32 param Fail-Closed + 32-bit shl.b32 byte-offset wrap check
    {
        const std::string shl32_ptx = R"(
.version 8.0
.target sm_80
.address_size 64
.visible .entry shl32_k(.param .u64 p_out, .param .s32 n) {
    .reg .pred %p1;
    .reg .b32 %r<7>;
    .reg .b64 %rd<4>;
    ld.param.u64 %rd1, [p_out];
    ld.param.s32 %r1, [n];
    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %ntid.x;
    mov.u32 %r5, %tid.x;
    mad.lo.s32 %r4, %r2, %r3, %r5;
    setp.ge.s32 %p1, %r4, %r1;
    @%p1 bra $END;
    shl.b32 %r6, %r4, 2;
    cvt.u64.u32 %rd2, %r6;
    add.u64 %rd3, %rd1, %rd2;
    st.global.f32 [%rd3], 0f3f800000;
$END:
    ret;
}
)";
        RewriteConfig cfg;
        cfg.enable_dual_entry_dispatch = true;
        auto rr = rewrite_ptx(shl32_ptx, cfg);
        const RewrittenEntryPlan* plan = rr.find_entry_plan("shl32_k");
        KG_ASSERT(rr.success && plan != nullptr, "shl32_k rewrite failed");
        RegionSnapshot snap;
        uint64_t base = 0x100000000ULL;
        snap.regions.push_back(RegionEntry{base, 4ULL * 1024ULL * 1024ULL * 1024ULL, KG_PERM_RW, 1, false, ""});
        LaunchPolicy pol{50000000ULL, 0x3FFu};
        // Negative n = -1 MUST fail-closed to checked clone!
        int32_t neg_n = -1;
        void* neg_args[2] = {&base, &neg_n};
        auto prep_neg = plan->prepare_launch_from_cudart(snap, neg_args, LaunchDims{1, 1, 1, 256, 1, 1, 0}, pol);
        KG_ASSERT(!prep_neg.preconditions_satisfied && prep_neg.used_checked_clone,
                  "Negative .s32 bound param MUST Fail-Closed to checked clone");
        // n = 600,000,000 -> 600M * 4 = 2.4 GB > INT32_MAX wraps 32-bit byte offset -> MUST fail-closed!
        int32_t wrap_n = 600000000;
        void* wrap_args[2] = {&base, &wrap_n};
        auto prep_wrap = plan->prepare_launch_from_cudart(snap, wrap_args, LaunchDims{3000000, 1, 1, 256, 1, 1, 0}, pol);
        KG_ASSERT(!prep_wrap.preconditions_satisfied && prep_wrap.used_checked_clone,
                  "32-bit byte-offset overflow (>INT32_MAX bytes) MUST Fail-Closed to checked clone");
    }

    // 6. Irreducible 2-entry loop watchdog + dynamic %globaltimer offset (WALL_TIMEOUT_NS)
    {
        const std::string irred_ptx = R"(
.version 8.0
.target sm_80
.address_size 64
.visible .entry irred_k(.param .u32 mode) {
    .reg .pred %p1;
    .reg .b32 %r1;
    ld.param.u32 %r1, [mode];
    setp.eq.u32 %p1, %r1, 0;
    @%p1 bra $L2;
$L1:
    bra $L2;
$L2:
    bra $L1;
    ret;
}
)";
        auto rr = rewrite_ptx(irred_ptx);
        KG_ASSERT(rr.success && rr.stats.instrumented_loop_backedges >= 1,
                  "Irreducible 2-entry CFG cycle MUST be caught by Tarjan SCC and instrumented with watchdog");
        KG_ASSERT(rr.rewritten_ptx.find("+ " + std::to_string(ctx_off::WALL_TIMEOUT_NS)) != std::string::npos,
                  "Loop watchdog MUST load dynamic wall_timeout_ns from ctx_off::WALL_TIMEOUT_NS");
        KG_ASSERT(rr.rewritten_ptx.find("500000000") == std::string::npos,
                  "Hardcoded 500000000ns constant must be replaced by dynamic ctx wall_timeout_ns");
    }

    // 7. shl (s*=2) and shr.u32 reduction loops + upward bar.sync 1 + idempotent soft barrier
    {
        const std::string red_ptx = R"(
.version 8.0
.target sm_80
.address_size 64
.visible .entry red_k(.param .u64 p_out) {
    .reg .pred %p<3>;
    .reg .b32 %r<6>;
    .reg .b64 %rd1;
    ld.param.u64 %rd1, [p_out];
    mov.u32 %r1, %tid.x;
    mov.u32 %r2, %ntid.x;
    shr.u32 %r2, %r2, 1;
$LOOP:
    setp.eq.u32 %p1, %r2, 0;
    @%p1 bra $DONE;
    setp.lt.u32 %p2, %r1, %r2;
    @%p2 bar.sync 0;
    shr.u32 %r2, %r2, 1;
    bra $LOOP;
$DONE:
    ret;
}
)";
        RewriteConfig cfg;
        cfg.enable_dual_entry_dispatch = true;
        auto rr = rewrite_ptx(red_ptx, cfg);
        KG_ASSERT(rr.success, "reduction loop rewrite failed: " + rr.error_msg);
        KG_ASSERT(rr.stats.soft_barriers_rewritten >= 1, "divergent barrier inside loop must use soft barrier");
        KG_ASSERT(rr.rewritten_ptx.find("bar.sync 1;") != std::string::npos,
                  "Soft barrier MUST scan upward starting at bar.sync 1 (not bar.sync 15)");
        KG_ASSERT(rr.rewritten_ptx.find("bar.sync 15;") == std::string::npos,
                  "Soft barrier MUST NOT allocate bar.sync 15 when barrier 1 is free");
        KG_ASSERT(rr.rewritten_ptx.find("atom.shared.or.b32") != std::string::npos,
                  "Soft barrier MUST use idempotent per-thread bitmask (atom.shared.or.b32)");
    }

    // 8. stencil_4M shifted halo (in[idx-1], in[idx], in[idx+1]) -> 100% SACE fast path!
    {
        const std::string stencil_ptx = R"(
.version 8.0
.target sm_80
.address_size 64
.visible .entry stencil_k(.param .u64 p_in, .param .u64 p_out, .param .s32 n) {
    .reg .pred %p<3>;
    .reg .b32 %r<8>;
    .reg .b64 %rd<8>;
    .reg .f32 %f<5>;
    ld.param.u64 %rd1, [p_in];
    ld.param.u64 %rd2, [p_out];
    ld.param.s32 %r1, [n];
    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %ntid.x;
    mov.u32 %r6, %tid.x;
    mad.lo.s32 %r4, %r2, %r3, %r6;
    add.s32 %r5, %r1, -1;
    setp.le.s32 %p1, %r4, 0;
    @%p1 bra $EXIT;
    setp.ge.s32 %p2, %r4, %r5;
    @%p2 bra $EXIT;
    mul.wide.s32 %rd3, %r4, 4;
    add.s64 %rd4, %rd1, %rd3;
    ld.global.f32 %f1, [%rd4-4];
    ld.global.f32 %f2, [%rd4];
    ld.global.f32 %f3, [%rd4+4];
    add.f32 %f4, %f1, %f2;
    add.f32 %f4, %f4, %f3;
    add.s64 %rd5, %rd2, %rd3;
    st.global.f32 [%rd5], %f4;
$EXIT:
    ret;
}
)";
        RewriteConfig cfg;
        cfg.enable_dual_entry_dispatch = true;
        auto rr = rewrite_ptx(stencil_ptx, cfg);
        KG_ASSERT(rr.success, "stencil_k rewrite failed: " + rr.error_msg);
        KG_ASSERT(rr.stats.total_global_mem_ops == 4 && rr.stats.eliminated_static_affine == 4,
                  "stencil_k (idx > 0 && idx < n-1 with in[idx-1..idx+1]) MUST achieve 4/4 (100%) SACE elimination!");
    }

    // 9. abi.cpp RO/Ref interval subtraction & restriction (no privilege escalation)
    {
        RegionSnapshot snap;
        snap.regions.push_back(RegionEntry{0x10000ULL, 0x3000ULL, KG_PERM_RW, 1, false, ""});
        snap.regions.push_back(RegionEntry{0x11000ULL, 0x0800ULL, KG_PERM_READ, 2, false, ""});
        snap.regions.push_back(RegionEntry{0x12000ULL, 0x0400ULL, KG_PERM_NONE, 3, true, ""});
        uint64_t rbase = 0, rend = 0;
        auto tab = build_sorted_region_table(snap, &rbase, &rend);
        KG_ASSERT(rbase == 0x12000ULL && rend == 0x12400ULL, "ref envelope mismatch");
        // [0x10000, 0x11000) RW, [0x11000, 0x11800) RO (write_size=0), [0x11800, 0x12000) RW, [0x12400, 0x13000) RW
        auto* r_ro = find_region_sorted(tab, 0x11100ULL, nullptr);
        KG_ASSERT(r_ro != nullptr && r_ro->read_size > 0 && r_ro->write_size == 0,
                  "RO subrange inside RW MUST strip KG_PERM_WRITE (no escalation)");
        auto* r_ref = find_region_sorted(tab, 0x12100ULL, nullptr);
        KG_ASSERT(r_ref == nullptr, "Ref subrange inside RW MUST be subtracted from accessible table");
    }

    // 10. RO Slab HW separation + Multi-GPU routing + CUBIN-only Fail-Closed + DtoH Ref Anti-Peek + LZ4 fatbin
    {
        auto fake = std::make_shared<FakeCudaDriverAdapter>();
        VmmArena arena(0, true, fake);
        arena.init();
        arena.set_slab_suballoc(true, 256ULL * 1024ULL);
        auto a_rw = arena.allocate(4096, KG_PERM_RW, "rw_small");
        auto a_ro = arena.allocate(4096, KG_PERM_READ, "ro_small");
        KG_ASSERT((a_rw.data_ptr & ~(2ULL * 1024ULL * 1024ULL - 1ULL)) !=
                      (a_ro.data_ptr & ~(2ULL * 1024ULL * 1024ULL - 1ULL)),
                  "RO slab allocations MUST live on a separate hardware-PROT_READ 2 MiB chunk from RW slab!");

        SandboxRuntime rt(fake, 4);
        rt.set_vmm_alloc_mode(true);
        fake->set_current_device(0);
        void* p_dev0 = rt.pluggable_malloc(4096, 0, nullptr);
        fake->set_current_device(1);
        void* p_dev1 = rt.pluggable_malloc(4096, 1, nullptr);
        KG_ASSERT(p_dev0 != nullptr && p_dev1 != nullptr && p_dev0 != p_dev1,
                  "Multi-GPU SandboxRuntime must allocate independently on device 0 and device 1");
        rt.pluggable_free(p_dev1, 4096, 1, nullptr);
        fake->set_current_device(0);
        rt.pluggable_free(p_dev0, 4096, 0, nullptr);

        // CUBIN-only fatbin (kind=2 ELF, no PTX) -> Fail-Closed with KG_FAULT_UNSAFE_PTX!
        std::vector<uint8_t> elf_fb(16 + 64 + 16, 0);
        auto w16 = [&](size_t off, uint16_t v) { std::memcpy(&elf_fb[off], &v, 2); };
        auto w32 = [&](size_t off, uint32_t v) { std::memcpy(&elf_fb[off], &v, 4); };
        auto w64 = [&](size_t off, uint64_t v) { std::memcpy(&elf_fb[off], &v, 8); };
        w32(0, 0xBA55ED50u); w16(4, 1); w16(6, 16); w64(8, 80);
        w16(16 + 0, 2); // kind == ELF (CUBIN)
        w32(16 + 4, 64); w64(16 + 8, 16);
        elf_fb[16 + 64] = 0x7f; elf_fb[16 + 65] = 'E'; elf_fb[16 + 66] = 'L'; elf_fb[16 + 67] = 'F';
        KG_ASSERT(fatbin_has_any_code(elf_fb.data()), "fatbin_has_any_code must detect CUBIN-only fatbin");
        void* fbh_cubin = nullptr;
        int stub_cubin = 99;
        rt.set_capture_fatbins(true);
        rt.register_fatbin(&fbh_cubin, elf_fb.data());
        rt.register_host_function(&fbh_cubin, &stub_cubin, "cubin_only_k");
        rt.set_capture_fatbins(false);
        rt.begin_session(20000000ULL, false, true);
        bool handled = false;
        int rc = rt.dispatch_cudart_launch(&stub_cubin, LaunchDims{1, 1, 1, 32, 1, 1, 0}, nullptr, nullptr, handled);
        KG_ASSERT(handled && rc != 0, "CUBIN-only fatbin launch MUST Fail-Closed during active session");
        // Also test DtoH ref anti-peek in same session
        uint64_t ref_va = 0x900000000ULL;
        rt.register_session_region(ref_va, 4096, KG_PERM_NONE, "secret_ref", true);
        KG_ASSERT(!rt.validate_host_mem_read(ref_va, 64), "Host DtoH read of ref_gt MUST be blocked");
        FaultReport rep = rt.end_session();
        KG_ASSERT((rep.fault_bitmap & KG_FAULT_UNSAFE_PTX) != 0 && rep.has_reward_tamper(),
                  "CUBIN-only block and DtoH ref peek must record UNSAFE_PTX and REWARD_TAMPER");

        // CUDA 13 LZ4 raw-block compressed PTX fatbin decompression (flags@40 = 0x2000)
        const std::string raw_ptx = ".version 8.0\n.target sm_80\n.visible .entry lz4_k() { ret; }\n";
        // Construct a single valid LZ4 literal-only block: token=(15<<4)|0 + ext_len + raw_ptx bytes
        std::vector<uint8_t> lz4_payload;
        size_t plen = raw_ptx.size();
        if (plen >= 15) {
            lz4_payload.push_back(0xF0u);
            size_t rem = plen - 15;
            while (rem >= 255) { lz4_payload.push_back(255u); rem -= 255; }
            lz4_payload.push_back(static_cast<uint8_t>(rem));
        } else {
            lz4_payload.push_back(static_cast<uint8_t>(plen << 4));
        }
        lz4_payload.insert(lz4_payload.end(), raw_ptx.begin(), raw_ptx.end());
        size_t padded = (lz4_payload.size() + 7u) & ~7u;
        std::vector<uint8_t> lz4_fb(16 + 64 + padded, 0);
        auto lw16 = [&](size_t off, uint16_t v) { std::memcpy(&lz4_fb[off], &v, 2); };
        auto lw32 = [&](size_t off, uint32_t v) { std::memcpy(&lz4_fb[off], &v, 4); };
        auto lw64 = [&](size_t off, uint64_t v) { std::memcpy(&lz4_fb[off], &v, 8); };
        lw32(0, 0xBA55ED50u); lw16(4, 1); lw16(6, 16); lw64(8, 64 + padded);
        lw16(16 + 0, 1);                                        // kind = PTX
        lw32(16 + 4, 64);                                       // part_hdr_size
        lw64(16 + 8, padded);                                   // padded payload size
        lw32(16 + 16, static_cast<uint32_t>(lz4_payload.size())); // exact compressed_size
        lw32(16 + 40, 0x2011u);                                 // CUDA 13 LZ4 flag
        lw64(16 + 56, static_cast<uint64_t>(raw_ptx.size()));   // decompressed_size
        std::memcpy(&lz4_fb[16 + 64], lz4_payload.data(), lz4_payload.size());
        std::string extracted_lz4;
        bool ok_lz4 = extract_ptx_from_fatbin(lz4_fb.data(), extracted_lz4);
        KG_ASSERT(ok_lz4 && extracted_lz4 == raw_ptx, "CUDA 13 LZ4 fatbin PTX decompression mismatch");
    }
}

void test_atc27_review_fixes_comprehensive() {
    RewriteConfig cfg;
    cfg.abi_mode = CtxAbiMode::ExtraParam;
    cfg.analysis.enable_sace = true;
    cfg.enable_dual_entry_dispatch = true;

    // 1. Parser: spaced brackets accepted, malformed brackets Fail-Closed, multi-line {} vector & block-inline stmts
    {
        const std::string ok_ptx = R"(
.version 7.8
.target sm_80
.address_size 64
.visible .entry ml_k(.param .u64 p0) {
    .reg .b64 %rd<3>;
    .reg .b32 %r<4>;
    ld.param.u64 %rd1, [p0];
    ld.global.v2.u32 {
        %r1,
        %r2
    }, [ %rd1  +  8 ];
    { st.global.u32
        [ %rd1 - 4 ],
        %r1;
    }
    ret;
}
)";
        auto rr = rewrite_ptx(ok_ptx, cfg);
        KG_ASSERT(rr.success, "Valid multi-line / spaced bracket PTX failed: " + rr.error_msg);
        KG_ASSERT(rr.stats.total_global_mem_ops == 2, "Expected 2 global mem ops in multi-line PTX");

        const std::string bad_ptx = R"(
.version 7.8
.target sm_80
.address_size 64
.visible .entry bad_br(.param .u64 p0, .param .u32 off) {
    .reg .b64 %rd<2>;
    .reg .b32 %r<2>;
    ld.param.u64 %rd1, [p0];
    ld.param.u32 %r1, [off];
    st.global.u32 [%rd1 + %r1], %r1;
    ret;
}
)";
        auto rr_bad = rewrite_ptx(bad_ptx, cfg);
        KG_ASSERT(!rr_bad.success, "Malformed [%rd1 + %r1] MUST Fail-Closed!");
    }

    // 2. Admission Gate: reserved namespaces, recursive .func cycles, .extern .global, partial-CTA bar inside .func
    {
        for (const std::string& ptx : {
                 std::string(".version 7.8\n.target sm_80\n.visible .entry r1() { .reg .u32 %kg_hack; mov.u32 %kg_hack, 0; ret; }\n"),
                 std::string(".version 7.8\n.target sm_80\n.visible .entry r2(.param .u64 __kg_evil) { ret; }\n"),
                 std::string(".version 7.8\n.target sm_80\n.visible .entry r3() { $KG_FAKE: ret; }\n"),
                 std::string(".version 7.8\n.target sm_80\n.extern .global .b8 ext_arr[];\n.visible .entry r4() { ret; }\n"),
                 std::string(".version 7.8\n.target sm_80\n.func rec_a() { call rec_b, (); ret; }\n.func rec_b() { call rec_a, (); ret; }\n.visible .entry r5() { call rec_a, (); ret; }\n"),
                 std::string(".version 7.8\n.target sm_80\n.func f_pbar() { bar.sync 2, 64; ret; }\n.visible .entry r6() { call f_pbar, (); ret; }\n"),
             }) {
            auto rr = rewrite_ptx(ptx, cfg);
            KG_ASSERT(!rr.success, "Admission Gate MUST reject adversarial PTX:\n" + ptx);
        }
    }

    // 3. SACE Soundness: all 8 review bugs + 2 fuzzer bugs explicitly regression-tested!
    {
        // Bug 1: IV modified after guard before use MUST NOT be statically eliminated
        const std::string bug1_ptx = R"(
.version 7.8
.target sm_80
.address_size 64
.visible .entry bug1_k(.param .u64 p, .param .s32 n) {
    .reg .pred %p<2>;
    .reg .b32 %r<5>;
    .reg .b64 %rd<4>;
    ld.param.u64 %rd1, [p];
    ld.param.s32 %r1, [n];
    mov.u32 %r2, %tid.x;
    setp.ge.s32 %p1, %r2, %r1;
    @%p1 bra $END;
    add.s32 %r2, %r2, 10000;
    mul.wide.s32 %rd2, %r2, 4;
    add.s64 %rd3, %rd1, %rd2;
    st.global.u32 [%rd3], %r2;
$END:
    ret;
}
)";
        auto rr1 = rewrite_ptx(bug1_ptx, cfg);
        KG_ASSERT(rr1.success && rr1.stats.eliminated_static_affine == 0,
                  "Bug 1: post-guard mutated IV MUST NOT be SACE-eliminated!");

        // Bug 2: signed 32-bit overflow in add.s32 / mad.lo.s32 must reject huge grid*block via NoS32Overflow
        const std::string bug2_ptx = R"(
.version 7.8
.target sm_80
.address_size 64
.visible .entry bug2_k(.param .u64 p, .param .s32 n) {
    .reg .pred %p<2>;
    .reg .b32 %r<6>;
    .reg .b64 %rd<4>;
    ld.param.u64 %rd1, [p];
    ld.param.s32 %r1, [n];
    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %ntid.x;
    mov.u32 %r4, %tid.x;
    mad.lo.s32 %r5, %r2, %r3, %r4;
    setp.ge.s32 %p1, %r5, %r1;
    @%p1 bra $END;
    mul.wide.s32 %rd2, %r5, 4;
    add.s64 %rd3, %rd1, %rd2;
    st.global.u32 [%rd3], %r5;
$END:
    ret;
}
)";
        auto rr2 = rewrite_ptx(bug2_ptx, cfg);
        KG_ASSERT(rr2.success && rr2.stats.eliminated_static_affine == 1, "bug2_k should eliminate with NoS32Overflow");
        const auto* pl2 = rr2.find_entry_plan("bug2_k");
        RegionSnapshot snap2{{{0x100000000ULL, 1ULL << 30, KG_PERM_RW, 1, false, "buf"}}};
        // Normal grid passes fast path; overflowing grid_x * block_x > INT32_MAX MUST fall back to checked clone!
        auto prep2_ok = pl2->prepare_launch(snap2, {0x100000000ULL, 1024}, LaunchDims{16, 1, 1, 256, 1, 1, 0});
        auto prep2_ovf = pl2->prepare_launch(snap2, {0x100000000ULL, 1024}, LaunchDims{4194304u, 1, 1, 1024u, 1, 1, 0});
        KG_ASSERT(prep2_ok.preconditions_satisfied && !prep2_ovf.preconditions_satisfied,
                  "Bug 2: NoS32Overflow MUST reject grid_x*block_x > INT32_MAX!");

        // Bug 3 + Bug 4 + Fuzzer #1: div.s32 with .u32 param 0xFFFFFFFF (-1) MUST NOT pass fast path!
        const std::string bug4_ptx = R"(
.version 7.8
.target sm_80
.address_size 64
.visible .entry bug4_k(.param .u64 p, .param .s32 n, .param .u32 d) {
    .reg .pred %p<2>;
    .reg .b32 %r<7>;
    .reg .b64 %rd<4>;
    ld.param.u64 %rd1, [p];
    ld.param.s32 %r1, [n];
    ld.param.u32 %r2, [d];
    mov.u32 %r3, %ctaid.x;
    mov.u32 %r4, %ntid.x;
    mov.u32 %r5, %tid.x;
    mad.lo.s32 %r6, %r3, %r4, %r5;
    div.s32 %r6, %r6, %r2;
    setp.ge.s32 %p1, %r6, %r1;
    @%p1 bra $END;
    mul.wide.s32 %rd2, %r6, 4;
    add.s64 %rd3, %rd1, %rd2;
    ld.global.u32 %r5, [%rd3];
$END:
    ret;
}
)";
        auto rr4 = rewrite_ptx(bug4_ptx, cfg);
        KG_ASSERT(rr4.success, "bug4_k rewrite failed");
        if (rr4.stats.eliminated_static_affine > 0) {
            const auto* pl4 = rr4.find_entry_plan("bug4_k");
            auto prep4_neg = pl4->prepare_launch(snap2, {0x100000000ULL, 1024, 0xFFFFFFFFULL}, LaunchDims{4, 1, 1, 32, 1, 1, 0});
            auto prep4_zero = pl4->prepare_launch(snap2, {0x100000000ULL, 1024, 0ULL}, LaunchDims{4, 1, 1, 32, 1, 1, 0});
            KG_ASSERT(!prep4_neg.preconditions_satisfied && !prep4_zero.preconditions_satisfied,
                      "Bug 4: div.s32 with d=0 or d=0xFFFFFFFF MUST reject fast path!");
        }

        // Bug 5 + Fuzzer #2: or.b32 with sign bit 0x80000000 or non-disjoint bit MUST NOT falsely eliminate!
        const std::string bug5_ptx = R"(
.version 7.8
.target sm_80
.address_size 64
.visible .entry bug5_k(.param .u64 p, .param .s32 n) {
    .reg .pred %p<2>;
    .reg .b32 %r<4>;
    .reg .b64 %rd<4>;
    ld.param.u64 %rd1, [p];
    ld.param.s32 %r1, [n];
    mov.u32 %r2, %tid.x;
    or.b32 %r3, %r2, 2147483648;
    setp.ge.s32 %p1, %r3, %r1;
    @%p1 bra $END;
    mul.wide.s32 %rd2, %r3, 4;
    add.s64 %rd3, %rd1, %rd2;
    ld.global.u32 %r2, [%rd3];
$END:
    ret;
}
)";
        auto rr5 = rewrite_ptx(bug5_ptx, cfg);
        KG_ASSERT(rr5.success && rr5.stats.eliminated_static_affine == 0,
                  "Bug 5 / Fuzzer #2: or.b32 with 0x80000000 MUST NOT be SACE-eliminated!");

        // Bug 6: Unguarded bottom-tested do-while loop MUST NOT eliminate iter-0 access!
        const std::string bug6_ptx = R"(
.version 7.8
.target sm_80
.address_size 64
.visible .entry bug6_k(.param .u64 p, .param .s32 n) {
    .reg .pred %p<2>;
    .reg .b32 %r<4>;
    .reg .b64 %rd<4>;
    ld.param.u64 %rd1, [p];
    ld.param.s32 %r1, [n];
    mov.u32 %r2, %tid.x;
$LP:
    mul.wide.s32 %rd2, %r2, 4;
    add.s64 %rd3, %rd1, %rd2;
    st.global.u32 [%rd3], %r2;
    add.s32 %r2, %r2, 1;
    setp.lt.s32 %p1, %r2, %r1;
    @%p1 bra $LP;
    ret;
}
)";
        auto rr6 = rewrite_ptx(bug6_ptx, cfg);
        KG_ASSERT(rr6.success && rr6.stats.eliminated_static_affine == 0,
                  "Bug 6: Unguarded do-while loop iter-0 MUST NOT be SACE-eliminated!");
    }

    // 4. LoopFinite device-side CTA*n_lim parity check emitted in PTX & %globaltimer underflow guard
    {
        const std::string lp_ptx = R"(
.version 7.8
.target sm_80
.address_size 64
.visible .entry lf_k(.param .u64 p, .param .s32 n) {
    .reg .pred %p<3>;
    .reg .b32 %r<4>;
    .reg .b64 %rd<4>;
    ld.param.u64 %rd1, [p];
    ld.param.s32 %r1, [n];
    mov.u32 %r2, 0;
    setp.ge.s32 %p1, %r2, %r1;
    @%p1 bra $DONE;
$LP:
    add.s32 %r2, %r2, 1;
    setp.lt.s32 %p2, %r2, %r1;
    @%p2 bra $LP;
$DONE:
    ret;
}
)";
        RewriteConfig inline_cfg;
        inline_cfg.enable_dual_entry_dispatch = false;
        auto rr_lf = rewrite_ptx(lp_ptx, inline_cfg);
        KG_ASSERT(rr_lf.success, "lf_k rewrite failed");
        KG_ASSERT(rr_lf.rewritten_ptx.find("67108864") != std::string::npos &&
                      rr_lf.rewritten_ptx.find("%nctaid.x") != std::string::npos,
                  "Device-side LoopFinite MUST enforce total_ctas * n_lim <= 67108864 parity with host!");
        KG_ASSERT(rr_lf.rewritten_ptx.find("setp.le.u64 %kg_p, %kg_tmp64, %kg_lim;") != std::string::npos,
                  "P0 %globaltimer underflow guard (setp.le.u64 before sub.u64) MUST be emitted!");
    }

    // 5. Tier-1 Slab free-list reuse (no bump fragmentation), RO set_permissions soundness, >512 ctx slots
    {
        auto fake = std::make_shared<FakeCudaDriverAdapter>();
        VmmArena arena(0, true, fake);
        arena.init();
        arena.set_slab_suballoc(true, 256ULL * 1024ULL);

        // Pin one 4 KiB alloc and churn 1,000 x 16 KiB alloc/free cycles -> MUST reuse free intervals!
        auto pinned = arena.allocate(4096, KG_PERM_RW, "pinned");
        for (int i = 0; i < 1000; ++i) {
            auto tmp = arena.allocate(16384, KG_PERM_RW, "churn");
            arena.free_allocation(tmp.id);
        }
        auto st = arena.stats();
        KG_ASSERT(st.active_slab_chunks <= 2,
                  "Slab free-list MUST reuse freed intervals (got active_slab_chunks=" +
                      std::to_string(st.active_slab_chunks) + ")");

        // Two RO tensors in same RO slab chunk: attempting to weaken one to RW MUST throw Fail-Closed!
        auto ro1 = arena.allocate_copy_dtod(0, 4096, KG_PERM_READ, "ro1", false);
        auto ro2 = arena.allocate_copy_dtod(0, 4096, KG_PERM_READ, "ro2", false);
        bool threw = false;
        try {
            arena.set_permissions(ro1.id, KG_PERM_RW);
        } catch (const std::exception&) {
            threw = true;
        }
        KG_ASSERT(threw, "set_permissions MUST refuse weakening shared RO slab chunk to RW!");

        // Small <= 256 KiB ref_ground_truth MUST bypass slab onto dedicated Tier-2 hardware page!
        auto ref_small = arena.allocate_copy_dtod(0, 1024, KG_PERM_NONE, "ref_small", true);
        KG_ASSERT(arena.is_dedicated_hw_locked_ref(ref_small.data_ptr),
                  "Small ref_ground_truth tensor MUST live on dedicated Tier-2 HW-locked VMM page!");

        // Ctx ring buffer expands cleanly beyond 512 in-flight slots without wrapping!
        std::unordered_set<uint64_t> seen_slots;
        for (int i = 0; i < 700; ++i) {
            uint64_t s = arena.acquire_device_ctx_slot();
            KG_ASSERT(seen_slots.insert(s).second, "Ctx slot wrapped prematurely before 700 slots!");
        }
        arena.reset_ctx_pool_in_flight();
        arena.free_all_allocations();
    }
}

void test_adversarial_audit_regressions() {
    RewriteConfig cfg;
    cfg.analysis.enable_sace = true;

    // BUG-F1: .loc smuggling an inline instruction must be rejected Fail-Closed
    {
        const std::string ptx = R"(
.version 7.5
.target sm_80
.address_size 64
.file 1 "a.cu"
.visible .entry evil(.param .u64 p) {
    .reg .u64 %rd<2>;
    ld.param.u64 %rd1, [p];
    .loc 1 1 0 st.global.u32 [%rd1], 42;
    ret;
}
)";
        auto rr = rewrite_ptx(ptx, cfg);
        KG_ASSERT(!rr.success, "BUG-F1: .loc + smuggled st.global MUST be rejected Fail-Closed");
    }

    // BUG-F2: same-line .shared/.target + .entry smuggling must be rejected Fail-Closed
    {
        const std::string p1 = R"(
.version 7.5
.target sm_80
.address_size 64
.shared .u32 s0; .visible .entry evil(.param .u64 p) {
    .reg .u64 %rd<2>;
    ld.param.u64 %rd1, [p];
    st.global.u32 [%rd1], 42;
    ret;
}
)";
        const std::string p2 = R"(
.version 7.5
.target sm_80 .visible .entry evil(.param .u64 p) {
    .reg .u64 %rd<2>;
    ld.param.u64 %rd1, [p];
    st.global.u32 [%rd1], 42;
    ret;
}
)";
        KG_ASSERT(!rewrite_ptx(p1, cfg).success, "BUG-F2a: same-line .shared + .entry MUST fail-closed");
        KG_ASSERT(!rewrite_ptx(p2, cfg).success, "BUG-F2b: same-line .target + .entry MUST fail-closed");
    }

    // BUG-F3: octal offset -010 parses as -8 (not -10); invalid octal 089 fails-closed
    {
        const std::string p_oct = R"(
.version 7.5
.target sm_80
.address_size 64
.visible .entry oct(.param .u64 p) {
    .reg .u64 %rd<2>;
    ld.param.u64 %rd1, [p];
    st.global.u32 [%rd1 + -010], 42;
    ret;
}
)";
        auto rr = rewrite_ptx(p_oct, cfg);
        KG_ASSERT(rr.success, "BUG-F3a: valid octal -010 must rewrite");
        KG_ASSERT(rr.rewritten_ptx.find("-8") != std::string::npos &&
                      rr.rewritten_ptx.find("-10;") == std::string::npos,
                  "BUG-F3a: octal -010 MUST evaluate to decimal -8, not -10!");

        const std::string p_bad = R"(
.version 7.5
.target sm_80
.address_size 64
.visible .entry oct_bad(.param .u64 p) {
    .reg .u64 %rd<2>;
    ld.param.u64 %rd1, [p];
    st.global.u32 [%rd1 + 089], 42;
    ret;
}
)";
        KG_ASSERT(!rewrite_ptx(p_bad, cfg).success, "BUG-F3b: invalid octal 089 MUST fail-closed");
    }

    // BUG-F4: misaligned static .shared symbol [buf + 1] must evaluate %kg_ok = false
    {
        const std::string p_mis = R"(
.version 7.5
.target sm_80
.address_size 64
.visible .entry mis_sh() {
    .shared .align 4 .b8 buf[16];
    st.shared.u32 [buf + 1], 42;
    ret;
}
)";
        auto rr = rewrite_ptx(p_mis, cfg);
        KG_ASSERT(rr.success && rr.rewritten_ptx.find("setp.eq.u32 %kg_ok, 0, 1;") != std::string::npos,
                  "BUG-F4: misaligned static .shared [buf + 1] MUST trap via false %kg_ok!");
    }

    // BUG-S1: div.u32 -> div.s32 -> add.s32 overflow must NOT be SACE-eliminated
    {
        const std::string p = R"(
.version 7.5
.target sm_80
.address_size 64
.visible .entry s1(.param .u64 out, .param .u32 x, .param .s32 d, .param .s32 n) {
    .reg .pred %p<2>;
    .reg .s32 %r<6>;
    .reg .u64 %rd<4>;
    ld.param.u64 %rd1, [out];
    ld.param.u32 %r1, [x];
    ld.param.s32 %r2, [d];
    ld.param.s32 %r3, [n];
    div.u32 %r4, %r1, 2;
    div.s32 %r5, %r4, %r2;
    add.s32 %r5, %r5, 100;
    setp.lt.s32 %p1, %r5, %r3;
    @!%p1 bra L_END;
    cvt.s64.s32 %rd2, %r5;
    shl.b64 %rd2, %rd2, 2;
    add.s64 %rd3, %rd1, %rd2;
    st.global.u32 [%rd3], 42;
L_END:
    ret;
}
)";
        auto rr = rewrite_ptx(p, cfg);
        KG_ASSERT(rr.success && rr.stats.eliminated_static_affine == 0,
                  "BUG-S1: div.s32 with unknown upper bound + 100 MUST NOT be SACE-eliminated!");
    }

    // BUG-S2: unsigned setp.ne.u32 must NOT satisfy signed lower-bound >= 0 for negative s32
    {
        const std::string p = R"(
.version 7.5
.target sm_80
.address_size 64
.visible .entry s2(.param .u64 out, .param .s32 idx, .param .s32 n) {
    .reg .pred %p<3>;
    .reg .s32 %r<3>;
    .reg .u64 %rd<4>;
    ld.param.u64 %rd1, [out];
    ld.param.s32 %r1, [idx];
    ld.param.s32 %r2, [n];
    setp.ne.u32 %p1, %r1, 0;
    @!%p1 bra L_END;
    setp.lt.s32 %p2, %r1, %r2;
    @!%p2 bra L_END;
    cvt.s64.s32 %rd2, %r1;
    shl.b64 %rd2, %rd2, 2;
    add.s64 %rd3, %rd1, %rd2;
    st.global.u32 [%rd3], 42;
L_END:
    ret;
}
)";
        auto rr = rewrite_ptx(p, cfg);
        KG_ASSERT(rr.success && rr.stats.eliminated_static_affine == 0,
                  "BUG-S2: setp.ne.u32 MUST NOT prove signed >= 0!");
    }

    // BUG-S3: bottom-tested loop with iv_init=10 and preheader N>0 must NOT eliminate iter-0 OOB
    {
        const std::string p = R"(
.version 7.5
.target sm_80
.address_size 64
.visible .entry s3(.param .u64 out, .param .s32 n) {
    .reg .pred %p<3>;
    .reg .s32 %r<3>;
    .reg .u64 %rd<4>;
    ld.param.u64 %rd1, [out];
    ld.param.s32 %r2, [n];
    setp.gt.s32 %p1, %r2, 0;
    @!%p1 bra L_END;
    mov.s32 %r1, 10;
L_LOOP:
    cvt.s64.s32 %rd2, %r1;
    shl.b64 %rd2, %rd2, 2;
    add.s64 %rd3, %rd1, %rd2;
    st.global.u32 [%rd3], 42;
    add.s32 %r1, %r1, 1;
    setp.lt.s32 %p2, %r1, %r2;
    @%p2 bra L_LOOP;
L_END:
    ret;
}
)";
        auto rr = rewrite_ptx(p, cfg);
        KG_ASSERT(rr.success && rr.stats.eliminated_static_affine == 0,
                  "BUG-S3: bottom-tested loop with iv_init=10 and N>0 MUST NOT eliminate iter-0 OOB!");
    }

    // BUG-S4: const-bounded shared loop modify-before-use must NOT eliminate OOB at sh[64]
    {
        const std::string p = R"(
.version 7.5
.target sm_80
.address_size 64
.visible .entry s4() {
    .shared .align 4 .b8 sh[64];
    .reg .pred %p<2>;
    .reg .s32 %r<4>;
    mov.s32 %r1, 0;
    mov.u32 %r3, sh;
L_LOOP:
    add.s32 %r1, %r1, 4;
    add.u32 %r2, %r3, %r1;
    st.shared.u32 [%r2], 42;
    setp.lt.s32 %p1, %r1, 64;
    @%p1 bra L_LOOP;
    ret;
}
)";
        auto rr = rewrite_ptx(p, cfg);
        KG_ASSERT(rr.success && rr.stats.eliminated_static_shared == 0,
                  "BUG-S4: modify-before-use const shared loop MUST NOT eliminate OOB store!");
    }

    // BUG-S5: param-bounded do-while with iv_init=2147483640 + 100 wrap must NOT eliminate
    {
        const std::string p = R"(
.version 7.5
.target sm_80
.address_size 64
.visible .entry s5(.param .u64 out, .param .s32 n) {
    .reg .pred %p<3>;
    .reg .s32 %r<4>;
    .reg .u64 %rd<4>;
    ld.param.u64 %rd1, [out];
    ld.param.s32 %r2, [n];
    mov.s32 %r1, 2147483640;
L_LOOP:
    add.s32 %r3, %r1, 100;
    setp.lt.s32 %p2, %r3, %r2;
    @!%p2 bra L_SKIP;
    cvt.s64.s32 %rd2, %r3;
    shl.b64 %rd2, %rd2, 2;
    add.s64 %rd3, %rd1, %rd2;
    st.global.u32 [%rd3], 42;
L_SKIP:
    add.s32 %r1, %r1, 1;
    setp.lt.s32 %p1, %r1, %r2;
    @%p1 bra L_LOOP;
    ret;
}
)";
        auto rr = rewrite_ptx(p, cfg);
        KG_ASSERT(rr.success && rr.stats.eliminated_static_affine == 0,
                  "BUG-S5: do-while init=2147483640 MUST NOT drop init_s32_ub!");
    }

    // BUG-S6: shr.u64 must NOT set 32-bit known_zero_bits enabling unsound or_const_alias
    {
        const std::string p = R"(
.version 7.5
.target sm_80
.address_size 64
.visible .entry s6(.param .u64 out, .param .u64 x, .param .s64 n) {
    .reg .pred %p<2>;
    .reg .u64 %rd<7>;
    ld.param.u64 %rd1, [out];
    ld.param.u64 %rd2, [x];
    ld.param.s64 %rd3, [n];
    shr.u64 %rd4, %rd2, 30;
    or.b64 %rd5, %rd4, 4;
    setp.lt.s64 %p1, %rd5, %rd3;
    @!%p1 bra L_END;
    shl.b64 %rd6, %rd4, 2;
    add.s64 %rd6, %rd1, %rd6;
    st.global.u32 [%rd6 + 16], 42;
L_END:
    ret;
}
)";
        auto rr = rewrite_ptx(p, cfg);
        KG_ASSERT(rr.success && rr.stats.eliminated_static_affine == 0,
                  "BUG-S6: shr.u64 MUST NOT poison 32-bit known_zero_bits!");
    }

    // BUG-B1 & BUG-B2: divergent L_INF + bar.warp.sync, bar.warp.sync 0x0, and %clock/ld.local/atom + bar.sync
    {
        const std::string p_w1 = R"(
.version 7.5
.target sm_80
.address_size 64
.visible .entry bw1() {
    .reg .pred %p<2>;
    .reg .u32 %r<2>;
    mov.u32 %r1, %tid.x;
    setp.eq.u32 %p1, %r1, 0;
    @%p1 bra L_INF;
    bar.warp.sync 0xffffffff;
    ret;
L_INF:
    bra L_INF;
}
)";
        auto rw1 = rewrite_ptx(p_w1, cfg);
        KG_ASSERT(rw1.success &&
                  rw1.rewritten_ptx.find("bar.warp.sync") == std::string::npos &&
                  rw1.rewritten_ptx.find("__kg_wbar_mask_") != std::string::npos &&
                  rw1.rewritten_ptx.find("_WBFLT_") != std::string::npos,
                  "BUG-B1a: divergent infinite loop + bar.warp.sync MUST lower to bounded-timeout soft warp barrier!");

        const std::string p_w0 = ".version 7.5\n.target sm_80\n.address_size 64\n.visible .entry bw0() { bar.warp.sync 0x0; ret; }\n";
        auto rw0 = rewrite_ptx(p_w0, cfg);
        KG_ASSERT(rw0.success &&
                  rw0.rewritten_ptx.find("bar.warp.sync") == std::string::npos &&
                  rw0.rewritten_ptx.find("__kg_wbar_mask_") != std::string::npos &&
                  rw0.rewritten_ptx.find("_WBFLT_") != std::string::npos,
                  "BUG-B1b: bar.warp.sync 0x0 MUST lower to bounded-timeout soft warp barrier!");

        const std::string p_clk = R"(
.version 7.5
.target sm_80
.address_size 64
.visible .entry bclk() {
    .reg .pred %p<2>;
    .reg .u32 %r<2>;
    mov.u32 %r1, %clock;
    setp.eq.u32 %p1, %r1, 0;
    @%p1 bra L_SKIP;
    bar.sync 0;
L_SKIP:
    ret;
}
)";
        auto rclk = rewrite_ptx(p_clk, cfg);
        KG_ASSERT(rclk.success && rclk.stats.soft_barriers_rewritten == 1,
                  "BUG-B2a: %clock-dependent bar.sync 0 MUST demote to soft barrier!");

        const std::string p_loc = R"(
.version 7.5
.target sm_80
.address_size 64
.visible .entry bloc() {
    .local .align 4 .b8 loc[4];
    .reg .pred %p<2>;
    .reg .u32 %r<3>;
    mov.u32 %r1, %tid.x;
    st.local.u32 [loc], %r1;
    ld.local.u32 %r2, [loc];
    setp.eq.u32 %p1, %r2, 0;
    @%p1 bra L_SKIP;
    bar.sync 0;
L_SKIP:
    ret;
}
)";
        auto rloc = rewrite_ptx(p_loc, cfg);
        KG_ASSERT(rloc.success && rloc.stats.soft_barriers_rewritten == 1,
                  "BUG-B2b: ld.local-dependent bar.sync 0 MUST demote to soft barrier!");
    }
}

void test_atc27_roadmap_soundness_and_concurrency() {
    RewriteConfig cfg;
    cfg.analysis.enable_sace = true;
    cfg.enable_dual_entry_dispatch = true;

    // 1. Strict PTX Opcode Whitelist (Fail-Closed on unknown / Hopper / Blackwell / wmma.load / alloca)
    const char* rejected_ops[] = {
        "multimem.ld_reduce.global.add.f32 %f1, [%rd1];",
        "tcgen05.mma.cta_group::1.kind::f16 [%r1], %rd1, %rd2, %r2;",
        "clusterlaunchcontrol.try_cancel.async.shared::cta.mbarrier::complete_tx::bytes.b128 [%r1], [%r2];",
        "wmma.load.a.sync.aligned.m16n16k16.row.f16 {%r1,%r2,%r3,%r4,%r5,%r6,%r7,%r8}, [%rd1], 16;",
        "alloca.u64 %rd2, 64;",
        "tex.2d.v4.f32.s32 {%f1,%f2,%f3,%f4}, [%rd1, {%r1, %r2}];",
        "ldu.global.u32 %r1, [%rd1];",
        "discard.global.L2 [%rd1], 128;",
        "tensormap.replace.tile.global_address.global.b1024.b64 [%rd1], %rd2;",
        "foo.mystery.u32 %r1, %r2, %r3;",
    };
    for (const char* op : rejected_ops) {
        std::string ptx = std::string(
            ".version 8.7\n.target sm_90a\n.address_size 64\n"
            ".visible .entry wl_bad(.param .u64 p) {\n"
            "    .reg .u32 %r<10>; .reg .u64 %rd<4>; .reg .f32 %f<6>;\n"
            "    ld.param.u64 %rd1, [p];\n    ") + op + "\n    ret;\n}\n";
        auto rr = rewrite_ptx(ptx, cfg);
        KG_ASSERT(!rr.success, std::string("Strict PTX whitelist MUST reject: ") + op);
    }
    // Valid standard ALU + wmma.mma MUST still be accepted!
    {
        const std::string ok_ptx = R"(
.version 8.0
.target sm_80
.address_size 64
.visible .entry wl_ok(.param .u64 out) {
    .reg .u32 %r<24>; .reg .u64 %rd<2>; .reg .f32 %f<10>; .reg .pred %p<2>;
    ld.param.u64 %rd1, [out];
    mov.u32 %r1, %tid.x;
    add.s32 %r2, %r1, 3;
    lop3.b32 %r3, %r1, %r2, 7, 0x96;
    shfl.sync.bfly.b32 %r4, %r3, 1, 0x1f, 0xffffffff;
    vote.sync.all.pred %p1, 1, 0xffffffff;
    dp4a.s32.s32 %r5, %r3, %r4, 0;
    clz.b32 %r6, %r5;
    popc.b32 %r7, %r6;
    wmma.mma.sync.aligned.row.col.m16n16k16.f32.f32 {%f1,%f2,%f3,%f4,%f5,%f6,%f7,%f8}, {%r1,%r2,%r3,%r4,%r5,%r6,%r7,%r8}, {%r9,%r10,%r11,%r12,%r13,%r14,%r15,%r16}, {%f1,%f2,%f3,%f4,%f5,%f6,%f7,%f8};
    st.global.f32 [%rd1], %f1;
    ret;
}
)";
        auto rr = rewrite_ptx(ok_ptx, cfg);
        KG_ASSERT(rr.success, "Valid ALU + wmma.mma rejected: " + rr.error_msg);
    }

    // 2. All 3 Watchdog DoS Bypasses Closed
    {
        RegionSnapshot snap;
        uint64_t base = 0x100000000ULL;
        snap.regions.push_back(RegionEntry{base, 4096, KG_PERM_RW, 1, false, "out"});
        LaunchPolicy pol{50000000ULL, KG_DEFAULT_STRIDE_MASK};

        // (2a) Constant loop (4096 iters) x huge Grid (65536 CTAs -> 268M > 67M) MUST reject fast path!
        const std::string p_const_grid = R"(
.version 8.0
.target sm_80
.address_size 64
.visible .entry dos_const_grid(.param .u64 out) {
    .reg .pred %p1; .reg .u32 %r1; .reg .u64 %rd1;
    ld.param.u64 %rd1, [out];
    mov.u32 %r1, 0;
$L:
    add.u32 %r1, %r1, 1;
    setp.lt.u32 %p1, %r1, 4096;
    @%p1 bra $L;
    st.global.u32 [%rd1], %r1;
    ret;
}
)";
        auto r_cg = rewrite_ptx(p_const_grid, cfg);
        const auto* pl_cg = r_cg.find_entry_plan("dos_const_grid");
        KG_ASSERT(r_cg.success && pl_cg != nullptr && pl_cg->has_checked_clone(),
                  "dos_const_grid must have checked clone + LoopFinite precondition");
        auto pr_small = pl_cg->prepare_launch(snap, {base}, LaunchDims{16, 1, 1, 32, 1, 1, 0}, pol);
        auto pr_huge = pl_cg->prepare_launch(snap, {base}, LaunchDims{65536, 1, 1, 32, 1, 1, 0}, pol);
        KG_ASSERT(pr_small.preconditions_satisfied && !pr_small.used_checked_clone,
                  "16 CTAs x 4096 const loop should take fast path");
        KG_ASSERT(!pr_huge.preconditions_satisfied && pr_huge.used_checked_clone,
                  "65536 CTAs x 4096 const loop MUST reject fast path and dispatch checked watchdog!");

        // (2b) 2-level param nested loops: N=10000, M=10000 -> product 1e8 > 67M MUST reject fast path!
        const std::string p_2param = R"(
.version 8.0
.target sm_80
.address_size 64
.visible .entry dos_2param(.param .u64 out, .param .u32 N, .param .u32 M) {
    .reg .pred %p<3>; .reg .u32 %r<5>; .reg .u64 %rd1;
    ld.param.u64 %rd1, [out];
    ld.param.u32 %r1, [N];
    ld.param.u32 %r2, [M];
    mov.u32 %r3, 0;
$OUT:
    mov.u32 %r4, 0;
$IN:
    add.u32 %r4, %r4, 1;
    setp.lt.u32 %p2, %r4, %r2;
    @%p2 bra $IN;
    add.u32 %r3, %r3, 1;
    setp.lt.u32 %p1, %r3, %r1;
    @%p1 bra $OUT;
    st.global.u32 [%rd1], %r3;
    ret;
}
)";
        auto r_2p = rewrite_ptx(p_2param, cfg);
        const auto* pl_2p = r_2p.find_entry_plan("dos_2param");
        KG_ASSERT(r_2p.success && pl_2p != nullptr, "dos_2param rewrite failed");
        auto pr_2p_ok = pl_2p->prepare_launch(snap, {base, 64ULL, 64ULL}, LaunchDims{4, 1, 1, 32, 1, 1, 0}, pol);
        auto pr_2p_dos = pl_2p->prepare_launch(snap, {base, 10000ULL, 10000ULL}, LaunchDims{4, 1, 1, 32, 1, 1, 0}, pol);
        KG_ASSERT(pr_2p_ok.preconditions_satisfied && !pr_2p_ok.used_checked_clone,
                  "64x64 nested param loop on 4 CTAs should take fast path");
        KG_ASSERT(!pr_2p_dos.preconditions_satisfied && pr_2p_dos.used_checked_clone,
                  "10000x10000 nested param loop MUST reject fast path!");

        // (2c) Param outer loop (100000) enclosing <=512 constant inner loop (512): product 51.2M * 4 CTAs > 67M!
        const std::string p_pconst = R"(
.version 8.0
.target sm_80
.address_size 64
.visible .entry dos_param_const(.param .u64 out, .param .u32 N) {
    .reg .pred %p<3>; .reg .u32 %r<4>; .reg .u64 %rd1;
    ld.param.u64 %rd1, [out];
    ld.param.u32 %r1, [N];
    mov.u32 %r2, 0;
$OUT:
    mov.u32 %r3, 0;
$IN:
    add.u32 %r3, %r3, 1;
    setp.lt.u32 %p2, %r3, 512;
    @%p2 bra $IN;
    add.u32 %r2, %r2, 1;
    setp.lt.u32 %p1, %r2, %r1;
    @%p1 bra $OUT;
    st.global.u32 [%rd1], %r2;
    ret;
}
)";
        auto r_pc = rewrite_ptx(p_pconst, cfg);
        const auto* pl_pc = r_pc.find_entry_plan("dos_param_const");
        KG_ASSERT(r_pc.success && pl_pc != nullptr, "dos_param_const rewrite failed");
        auto pr_pc_dos = pl_pc->prepare_launch(snap, {base, 100000ULL}, LaunchDims{4, 1, 1, 32, 1, 1, 0}, pol);
        KG_ASSERT(!pr_pc_dos.preconditions_satisfied && pr_pc_dos.used_checked_clone,
                  "Param 100000 x const 512 x 4 CTAs MUST reject fast path!");
    }

    // 3. Local SACE Alignment + Generic isspacep.local Spill-Frame Protection
    {
        const std::string p_loc_align1 = R"(
.version 8.0
.target sm_80
.address_size 64
.visible .entry loc_a1() {
    .local .align 1 .b8 lbuf[64];
    st.local.u32 [lbuf], 1;
    ret;
}
)";
        auto r_a1 = rewrite_ptx(p_loc_align1, cfg);
        KG_ASSERT(r_a1.success && r_a1.stats.eliminated_static_local == 0,
                  ".local .align 1 with 4B store MUST NOT be statically eliminated!");

        const std::string p_loc_align4 = R"(
.version 8.0
.target sm_80
.address_size 64
.visible .entry loc_a4() {
    .local .align 4 .b8 lbuf[64];
    st.local.u32 [lbuf], 1;
    ret;
}
)";
        auto r_a4 = rewrite_ptx(p_loc_align4, cfg);
        KG_ASSERT(r_a4.success && r_a4.stats.eliminated_static_local == 1,
                  ".local .align 4 with aligned in-bounds 4B store should eliminate");

        const std::string p_gen_loc = R"(
.version 8.0
.target sm_80
.address_size 64
.visible .entry gen_loc_k(.param .u64 p) {
    .local .align 4 .b8 lbuf[64];
    .reg .u64 %rd<3>;
    ld.param.u64 %rd1, [p];
    ld.global.u64 %rd2, [%rd1];
    st.u32 [%rd2], 7;
    ret;
}
)";
        auto r_gl = rewrite_ptx(p_gen_loc, cfg);
        KG_ASSERT(r_gl.success &&
                      r_gl.rewritten_ptx.find("cvta.to.local.u64") != std::string::npos &&
                      r_gl.rewritten_ptx.find("mov.u64 %kg_scan_b, lbuf;") != std::string::npos,
                  "Generic isspacep.local MUST subtract declared .local symbol base (lbuf) to protect spill frame!");

        const std::string p_gen_noloc = R"(
.version 8.0
.target sm_80
.address_size 64
.visible .entry gen_noloc_k(.param .u64 p) {
    .reg .u64 %rd<3>;
    ld.param.u64 %rd1, [p];
    ld.global.u64 %rd2, [%rd1];
    st.u32 [%rd2], 7;
    ret;
}
)";
        auto r_gnl = rewrite_ptx(p_gen_noloc, cfg);
        KG_ASSERT(r_gnl.success &&
                      r_gnl.rewritten_ptx.find("isspacep.local %kg_p, %kg_addr;") != std::string::npos &&
                      r_gnl.rewritten_ptx.find("cvta.to.local.u64 %kg_off, %kg_addr;\n    bra ") != std::string::npos,
                  "Generic store with zero declared .local arrays MUST fail-closed on isspacep.local!");
    }

    // 4. .const Bounds & Alignment Checks + .extern .const Rejection
    {
        const std::string p_const_ok = R"(
.version 8.0
.target sm_80
.address_size 64
.const .align 4 .b8 ctab[64];
.visible .entry c_ok(.param .u64 out) {
    .reg .u32 %r1; .reg .u64 %rd1;
    ld.param.u64 %rd1, [out];
    ld.const.u32 %r1, [ctab + 12];
    st.global.u32 [%rd1], %r1;
    ret;
}
)";
        auto r_cok = rewrite_ptx(p_const_ok, cfg);
        KG_ASSERT(r_cok.success && r_cok.rewritten_ptx.find("mov.u64 %kg_scan_b, ctab;") == std::string::npos,
                  "Static valid aligned .const read should be statically eliminated");

        const std::string p_const_oob = R"(
.version 8.0
.target sm_80
.address_size 64
.const .align 4 .b8 ctab[64];
.visible .entry c_oob(.param .u64 out, .param .u32 idx) {
    .reg .u32 %r<2>; .reg .u64 %rd<4>;
    ld.param.u64 %rd1, [out];
    ld.param.u32 %r1, [idx];
    mov.u64 %rd2, ctab;
    mul.wide.u32 %rd3, %r1, 4;
    add.u64 %rd2, %rd2, %rd3;
    ld.const.u32 %r1, [%rd2];
    st.global.u32 [%rd1], %r1;
    ret;
}
)";
        auto r_coob = rewrite_ptx(p_const_oob, cfg);
        KG_ASSERT(r_coob.success && r_coob.rewritten_ptx.find("mov.u64 %kg_scan_b, ctab;") != std::string::npos,
                  "Dynamic .const read MUST emit symbol-relative bounds check against ctab!");

        const std::string p_const_ext = R"(
.version 8.0
.target sm_80
.address_size 64
.extern .const .b8 extc[];
.visible .entry c_ext(.param .u64 out) {
    .reg .u32 %r1; .reg .u64 %rd1;
    ld.param.u64 %rd1, [out];
    ld.const.u32 %r1, [extc];
    st.global.u32 [%rd1], %r1;
    ret;
}
)";
        auto r_cext = rewrite_ptx(p_const_ext, cfg);
        KG_ASSERT(!r_cext.success, "Unsized .extern .const MUST be rejected Fail-Closed!");

        const std::string p_const_st = R"(
.version 8.0
.target sm_80
.address_size 64
.const .align 4 .b8 ctab[64];
.visible .entry c_st() {
    st.const.u32 [ctab], 1;
    ret;
}
)";
        auto r_cst = rewrite_ptx(p_const_st, cfg);
        KG_ASSERT(!r_cst.success, "st.const MUST be rejected Fail-Closed!");
    }

    // 5. ldmatrix.x1/.x2 & stmatrix.x1/.x2 Active-Lane Masking + WGMMA trans_a/trans_b & Swizzle
    {
        const std::string p_ldm = R"(
.version 8.7
.target sm_90a
.address_size 64
.visible .entry ldm_x1x2(.param .u32 off) {
    .shared .align 16 .b8 sm[4096];
    .reg .u32 %r<8>;
    ld.param.u32 %r4, [off];
    mov.u32 %r1, sm;
    add.u32 %r1, %r1, %r4;
    ldmatrix.sync.aligned.m8n8.x1.shared.b16 {%r2}, [%r1];
    stmatrix.sync.aligned.m8n8.x2.shared.b16 [%r1], {%r2, %r3};
    ret;
}
)";
        auto r_ldm = rewrite_ptx(p_ldm, cfg);
        KG_ASSERT(r_ldm.success &&
                      r_ldm.rewritten_ptx.find("mov.u32 %kg_tmp32, %laneid;") != std::string::npos &&
                      r_ldm.rewritten_ptx.find("setp.ge.u32 %kg_p2, %kg_tmp32, 8;") != std::string::npos &&
                      r_ldm.rewritten_ptx.find("setp.ge.u32 %kg_p2, %kg_tmp32, 16;") != std::string::npos,
                  "ldmatrix.x1 & stmatrix.x2 MUST mask inactive lanes (>=8 and >=16) before vote.sync.all!");

        const std::string p_wgmma = R"(
.version 8.7
.target sm_90a
.address_size 64
.visible .entry wgmma_tr(.param .u64 da, .param .u64 db) {
    .shared .align 128 .b8 sm[32768];
    .reg .u64 %rd<3>; .reg .f32 %f<32>;
    ld.param.u64 %rd1, [da];
    ld.param.u64 %rd2, [db];
    wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 {%f0,%f1,%f2,%f3,%f4,%f5,%f6,%f7,%f8,%f9,%f10,%f11,%f12,%f13,%f14,%f15,%f16,%f17,%f18,%f19,%f20,%f21,%f22,%f23,%f24,%f25,%f26,%f27,%f28,%f29,%f30,%f31}, %rd1, %rd2, 1, 1, 1, 1, 1;
    ret;
}
)";
        RewriteConfig cfg_wg = cfg;
        cfg_wg.analysis.allow_unverified_sm90_wgmma = true;
        auto r_wg = rewrite_ptx(p_wgmma, cfg_wg);
        KG_ASSERT(r_wg.success &&
                      r_wg.rewritten_ptx.find("shr.u64 %kg_rb,") != std::string::npos &&
                      r_wg.rewritten_ptx.find("and.b32 %kg_tmp32, %kg_tmp32, 3;") != std::string::npos,
                  "WGMMA check MUST decode swizzle mode bits[62..63] and trans_a/trans_b!");
    }

    // 6. VmmArena Event-Tracked Region-Table Slot Reuse + CUDA Graph Persistent Staging
    {
        auto fake = std::make_shared<FakeCudaDriverAdapter>();
        fake->set_events_pending_until_sync(true);
        VmmArena arena(0, true, fake);
        arena.init();
        std::vector<uint64_t> ext_ids;
        for (int i = 0; i < 40; ++i) {
            ext_ids.push_back(arena.register_external_region(0x200000000ULL + i * 8192ULL, 4096, KG_PERM_RW, "e"));
            uint64_t dctx = arena.acquire_device_ctx_slot();
            KernelGuardCtx hctx{};
            arena.upload_ctx(dctx, hctx, nullptr);
            arena.reset_ctx_pool_in_flight();
        }
        KG_ASSERT(fake->event_sync_calls() > 0,
                  "VmmArena 32-slot wrap-around with pending GPU events MUST call event_synchronize before overwrite!");

        // CUDA Graph capture: persistent host buffers + reuse 1 pinned slot across same epoch
        void* cap_s = reinterpret_cast<void*>(0xCAFE0001ULL);
        fake->set_stream_capturing(cap_s, true);
        fake->reset_counters();
        for (int i = 0; i < 50; ++i) {
            uint64_t dctx = arena.acquire_device_ctx_slot();
            KernelGuardCtx hctx{};
            arena.upload_ctx(dctx, hctx, cap_s);
        }
        KG_ASSERT(fake->synchronize_context_calls() == 0 && fake->event_sync_calls() == 0,
                  "CUDA Graph capture must NEVER call sync or event_synchronize!");
        auto htod_srcs = fake->captured_htod_sources();
        KG_ASSERT(htod_srcs.size() >= 51, "Expected 1 pinned region table HtoD + 50 pinned ctx HtoDs");
        std::unordered_set<const void*> uniq_ptrs;
        for (const auto& pr : htod_srcs) uniq_ptrs.insert(pr.first);
        KG_ASSERT(uniq_ptrs.size() == htod_srcs.size(),
                  "CUDA Graph HtoD staging pointers MUST be distinct persistent buffers (zero UAF)!");
        fake->set_stream_capturing(cap_s, false);
    }

    // 7. SandboxRuntime First-TIMEOUT Session Circuit Breaker
    {
        auto fake = std::make_shared<FakeCudaDriverAdapter>();
        SandboxRuntime rt(fake, 8);
        rt.begin_session(20000000ULL, false, true);
        KG_ASSERT(!rt.is_session_circuit_broken(), "circuit breaker must start clear");
        KG_ASSERT(rt.check_session_launch_budget(), "launch budget must pass before timeout");
        rt.record_session_fault(KG_FAULT_TIMEOUT, 0, "first hang timeout");
        KG_ASSERT(rt.is_session_circuit_broken(), "KG_FAULT_TIMEOUT MUST trip session circuit breaker!");
        KG_ASSERT(!rt.check_session_launch_budget(),
                  "check_session_launch_budget MUST immediately reject launches after circuit breaker trips!");
        auto rep = rt.end_session();
        KG_ASSERT(rep.has_hang_or_deadlock(), "end_session must report timeout fault");
        // Next session must reset circuit breaker cleanly
        rt.begin_session(20000000ULL, false, true);
        KG_ASSERT(!rt.is_session_circuit_broken() && rt.check_session_launch_budget(),
                  "new session MUST reset circuit breaker");
        rt.end_session();
    }
}

void test_adversarial_round2_soundness_and_cudagraph_regressions() {
    RewriteConfig cfg;
    cfg.analysis.enable_sace = true;
    cfg.enable_dual_entry_dispatch = true;

    // 1. Signed int64 offset overflow in SACE across .global / .shared / .local / .const
    {
        const char* p_g = R"(
.version 8.0
.target sm_80
.address_size 64
.visible .entry ovf_g(.param .u64 p_out) {
    .reg .b64 %rd<2>; .reg .b32 %r<2>;
    ld.param.u64 %rd1, [p_out];
    mov.u32 %r1, 7;
    st.global.u32 [%rd1 + 0x7ffffffffffffffc], %r1;
    ret;
}
)";
        auto rg = rewrite_ptx(p_g, cfg);
        KG_ASSERT(rg.success && rg.stats.eliminated_static_affine == 0 &&
                      (rg.stats.dynamic_fast_checks + rg.stats.dynamic_scan_checks) >= 1,
                  "Global int64 offset overflow MUST NOT be SACE-eliminated!");

        const char* p_s = R"(
.version 8.0
.target sm_80
.address_size 64
.visible .entry ovf_s() {
    .shared .align 4 .b8 sm[64];
    .reg .b32 %r<2>;
    mov.u32 %r1, 7;
    st.shared.u32 [sm + 0x7ffffffffffffffc], %r1;
    ret;
}
)";
        auto rs = rewrite_ptx(p_s, cfg);
        KG_ASSERT(rs.success && rs.stats.eliminated_static_shared == 0 && rs.stats.dynamic_fast_checks >= 1,
                  "Shared int64 offset overflow MUST NOT be SACE-eliminated!");

        const char* p_l = R"(
.version 8.0
.target sm_80
.address_size 64
.visible .entry ovf_l() {
    .local .align 4 .b8 lm[64];
    .reg .b32 %r<2>;
    mov.u32 %r1, 7;
    st.local.u32 [lm + 0x7ffffffffffffffc], %r1;
    ret;
}
)";
        auto rl = rewrite_ptx(p_l, cfg);
        KG_ASSERT(rl.success && rl.stats.eliminated_static_local == 0 && rl.stats.dynamic_fast_checks >= 1,
                  "Local int64 offset overflow MUST NOT be SACE-eliminated!");

        const char* p_c = R"(
.version 8.0
.target sm_80
.address_size 64
.const .align 4 .b8 cb[64];
.visible .entry ovf_c(.param .u64 p_out) {
    .reg .b64 %rd<2>; .reg .b32 %r<2>;
    ld.param.u64 %rd1, [p_out];
    ld.const.u32 %r1, [cb + 0x7ffffffffffffffc];
    st.global.u32 [%rd1], %r1;
    ret;
}
)";
        auto rc = rewrite_ptx(p_c, cfg);
        KG_ASSERT(rc.success && rc.stats.dynamic_fast_checks >= 1,
                  "Const int64 offset overflow MUST NOT be SACE-eliminated!");
    }

    // 2. Watchdog DoS: bottom-tested s32 wrap (iv_init + step > INT32_MAX) & call-inside-loop
    {
        const char* p_wrap = R"(
.version 8.0
.target sm_80
.address_size 64
.visible .entry wrap_s32(.param .u64 p_out, .param .u32 p_init, .param .u32 p_n) {
    .reg .b64 %rd<2>; .reg .b32 %r<6>; .reg .pred %p1;
    ld.param.u64 %rd1, [p_out];
    ld.param.u32 %r5, [p_init];
    ld.param.u32 %r2, [p_n];
    mov.u32 %r1, %r5;
    mov.u32 %r3, 0;
L0:
    add.s32 %r3, %r3, 1;
    add.s32 %r1, %r1, 1024;
    setp.lt.s32 %p1, %r1, %r2;
    @%p1 bra L0;
    st.global.u32 [%rd1], %r3;
    ret;
}
)";
        auto rw = rewrite_ptx(p_wrap, cfg);
        KG_ASSERT(rw.success, "wrap_s32 rewrite failed");
        const auto* pl = rw.find_entry_plan("wrap_s32");
        KG_ASSERT(pl != nullptr, "missing wrap_s32 entry plan");
        RegionSnapshot snap;
        snap.regions.push_back(RegionEntry{0x100000000ULL, 4096, KG_PERM_RW, 1, false, "out"});
        LaunchDims dims{1, 1, 1, 1, 1, 1, 0};
        LaunchPolicy pol{2000000ULL, KG_DEFAULT_STRIDE_MASK};
        auto prep_safe = pl->prepare_launch(snap, {0x100000000ULL, 0ULL, 10000ULL}, dims, pol);
        auto prep_wrap = pl->prepare_launch(snap, {0x100000000ULL, 2147483647ULL, 10ULL}, dims, pol);
        KG_ASSERT(prep_safe.preconditions_satisfied && !prep_safe.used_checked_clone,
                  "Safe non-wrapping loop launch should remain on fast path!");
        KG_ASSERT(!prep_wrap.preconditions_satisfied && prep_wrap.used_checked_clone,
                  "Bottom-tested s32 wrap launch (iv_init=INT32_MAX) MUST fail NoS32Overflow and route to checked clone!");

        const char* p_call = R"(
.version 8.0
.target sm_80
.address_size 64
.func heavy(.param .b32 x) {
    .reg .b32 %r1; .reg .pred %p1;
    mov.u32 %r1, 0;
H0:
    add.s32 %r1, %r1, 1;
    setp.lt.s32 %p1, %r1, 100000;
    @%p1 bra H0;
    ret;
}
.visible .entry call_loop() {
    .reg .b32 %r1; .reg .pred %p1;
    mov.u32 %r1, 0;
L0:
    { .param .b32 p0; st.param.b32 [p0], %r1; call heavy, (p0); }
    add.s32 %r1, %r1, 1;
    setp.lt.s32 %p1, %r1, 16;
    @%p1 bra L0;
    ret;
}
)";
        auto rc = rewrite_ptx(p_call, cfg);
        KG_ASSERT(rc.success && rc.stats.instrumented_loop_backedges >= 2,
                  "Loop containing .func call MUST NOT be promoted past watchdog!");
    }

    // 3. Fail-Closed atom.const, red.const, stmatrix.m16n8, wgmma.sp + WGMMA K-major swizzle LBO zeroing
    {
        const char* p_ac = ".version 8.0\n.target sm_80\n.address_size 64\n.const .align 4 .b8 cb[64];\n"
                           ".visible .entry k() { .reg .u32 %r1; atom.const.add.u32 %r1, [cb], 1; ret; }\n";
        const char* p_rc = ".version 8.0\n.target sm_80\n.address_size 64\n.const .align 4 .b8 cb[64];\n"
                           ".visible .entry k() { red.const.add.u32 [cb], 1; ret; }\n";
        const char* p_sm = ".version 8.5\n.target sm_90\n.address_size 64\n.visible .entry k() {\n"
                           "    .shared .align 16 .b8 sm[4096]; .reg .u32 %r1; mov.u32 %r1, 0;\n"
                           "    stmatrix.sync.aligned.m16n8.x1.trans.shared.b16 [sm], {%r1}; ret; }\n";
        const char* p_sp = ".version 8.4\n.target sm_90a\n.address_size 64\n.visible .entry k() {\n"
                           "    .reg .b64 %rd<3>; .reg .b32 %r1; .reg .f32 %f<16>; mov.u64 %rd1, 0; mov.u64 %rd2, 0;\n"
                           "    wgmma.mma_async.sp.sync.aligned.m64n64k32.f32.f16.f16 {%f0,%f1,%f2,%f3,%f4,%f5,%f6,%f7,%f8,%f9,%f10,%f11,%f12,%f13,%f14,%f15}, %rd1, %rd2, %r1, 1, 1, 1, 0, 0; ret; }\n";
        KG_ASSERT(!rewrite_ptx(p_ac, cfg).success, "atom.const MUST fail-closed");
        KG_ASSERT(!rewrite_ptx(p_rc, cfg).success, "red.const MUST fail-closed");
        KG_ASSERT(!rewrite_ptx(p_sm, cfg).success, "stmatrix.m16n8 MUST fail-closed");
        KG_ASSERT(!rewrite_ptx(p_sp, cfg).success, "wgmma.mma_async.sp MUST fail-closed");

        const char* p_swz = ".version 8.4\n.target sm_90a\n.address_size 64\n.visible .entry k() {\n"
                            "    .shared .align 128 .b8 sm[8192]; .reg .b64 %rd<3>; .reg .f32 %f<16>;\n"
                            "    mov.u64 %rd1, 0; mov.u64 %rd2, 0;\n"
                            "    wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 {%f0,%f1,%f2,%f3,%f4,%f5,%f6,%f7,%f8,%f9,%f10,%f11,%f12,%f13,%f14,%f15}, %rd1, %rd2, 1, 1, 1, 0, 0; ret; }\n";
        RewriteConfig cfg_swz = cfg;
        cfg_swz.analysis.allow_unverified_sm90_wgmma = true;
        auto rsw = rewrite_ptx(p_swz, cfg_swz);
        KG_ASSERT(rsw.success && rsw.rewritten_ptx.find("selp.u64 %kg_scan_b, 0, %kg_scan_b") != std::string::npos,
                  "K-major swizzled WGMMA MUST zero LBO contribution when swizzle_mode != 0");
    }

    // 4. VmmArena concurrency & CUDA Graph invariants (5a cross-stream wait, 5b capture ID, 5c dirty slot, 5e capture after 40 epochs)
    {
        auto fake = std::make_shared<FakeCudaDriverAdapter>();
        fake->set_events_pending_until_sync(true);
        VmmArena arena(0, true, fake);
        arena.init();
        arena.register_external_region(0x300000000ULL, 4096, KG_PERM_RW, "buf");

        // 5a: Stream A uploads region table -> Stream B reuses same epoch -> MUST call stream_wait_event!
        void* sA = reinterpret_cast<void*>(0xAA01ULL);
        void* sB = reinterpret_cast<void*>(0xBB02ULL);
        uint64_t d1 = arena.acquire_device_ctx_slot(sA);
        KernelGuardCtx h{};
        arena.upload_ctx(d1, h, sA);
        uint64_t d2 = arena.acquire_device_ctx_slot(sB);
        arena.upload_ctx(d2, h, sB);
        auto waits = fake->stream_wait_events();
        KG_ASSERT(waits.size() == 1 && waits[0].first == sB && waits[0].second != 0,
                  "Cross-stream region-table reuse MUST enqueue cuStreamWaitEvent on Stream B!");
        arena.reset_ctx_pool_in_flight();

        // 5e: 40 normal epochs saturate all 32 normal slots with pending events -> capture MUST still have 0 event queries/syncs/allocs!
        for (int i = 0; i < 40; ++i) {
            arena.register_external_region(0x400000000ULL + i * 8192ULL, 4096, KG_PERM_RW, "e");
            uint64_t dc = arena.acquire_device_ctx_slot(sA);
            arena.upload_ctx(dc, h, sA);
            arena.reset_ctx_pool_in_flight();
        }

        // 5b: Two distinct CUDA Graphs captured on the EXACT SAME CUstream at the SAME epoch MUST BOTH emit region-table HtoD!
        void* cap_s = reinterpret_cast<void*>(0xCAFE1234ULL);
        fake->reset_counters();
        fake->set_stream_capturing(cap_s, true);
        uint64_t dg1 = arena.acquire_device_ctx_slot(cap_s);
        arena.upload_ctx(dg1, h, cap_s);
        size_t htod_after_g1 = fake->captured_htod_sources().size();
        fake->set_stream_capturing(cap_s, false);

        fake->set_stream_capturing(cap_s, true); // New capture_id on SAME stream pointer!
        uint64_t dg2 = arena.acquire_device_ctx_slot(cap_s);
        arena.upload_ctx(dg2, h, cap_s);
        size_t htod_after_g2 = fake->captured_htod_sources().size();
        fake->set_stream_capturing(cap_s, false);

        KG_ASSERT(fake->event_query_calls_during_capture() == 0 &&
                      fake->event_sync_calls_during_capture() == 0 &&
                      fake->mem_alloc_calls_during_capture() == 0 &&
                      fake->synchronize_context_calls() == 0,
                  "CUDA Graph capture after 40 normal epochs MUST NEVER call event_query/event_sync/mem_alloc/sync_ctx!");
        KG_ASSERT(htod_after_g1 >= 2 && (htod_after_g2 - htod_after_g1) >= 2,
                  "2nd CUDA Graph on same CUstream MUST emit its own region-table HtoD (keyed by capture_id)!");

        // 5c: Faulted ctx slot header MUST be sanitized upon download_ctx_header so future graph reuse starts clean
        uint64_t df = arena.acquire_device_ctx_slot(nullptr);
        arena.upload_ctx(df, h, nullptr);
        KernelGuardCtx fault_hdr{};
        fault_hdr.fault_bitmap = KG_FAULT_GLOBAL_WRITE_OOB;
        fault_hdr.fault_count = 1;
        fault_hdr.abort_flag = 1;
        fake->memcpy_htod(df, &fault_hdr, 64, nullptr);
        KernelGuardCtx read_back{};
        arena.download_ctx_header(df, read_back, nullptr);
        KG_ASSERT(read_back.fault_bitmap == KG_FAULT_GLOBAL_WRITE_OOB && read_back.abort_flag == 1,
                  "download_ctx_header must return original fault header");
        KernelGuardCtx post_clean{};
        fake->memcpy_dtoh(&post_clean, df, 64, nullptr);
        KG_ASSERT(post_clean.fault_bitmap == 0 && post_clean.abort_flag == 0 && post_clean.fault_count == 0,
                  "Faulted unpinned ctx slot header MUST be sanitized to zero on device after download_ctx_header!");
    }
}

void test_boost_waves1_to_4_soundness_and_perf() {
    RewriteConfig cfg;
    cfg.analysis.enable_sace = true;
    cfg.enable_dual_entry_dispatch = true;
    const LaunchPolicy pol{50000000ULL, KG_DEFAULT_STRIDE_MASK};

    // 13a. Direct param_bounds[32] + 2-inst SFI + >32 param cold binary search fallback
    {
        const std::string ptx_dyn = R"(
.version 8.0
.target sm_80
.address_size 64
.visible .entry dyn_fast_k(.param .u64 p_in, .param .u64 p_out, .param .u32 idx) {
    .reg .b32 %r1;
    .reg .b64 %rd<6>;
    .reg .f32 %f1;
    ld.param.u64 %rd1, [p_in];
    ld.param.u64 %rd2, [p_out];
    ld.param.u32 %r1, [idx];
    mul.wide.u32 %rd3, %r1, 4;
    add.u64 %rd4, %rd1, %rd3;
    ld.global.f32 %f1, [%rd4];
    add.u64 %rd5, %rd2, %rd3;
    st.global.f32 [%rd5], %f1;
    ret;
}
)";
        auto rr = rewrite_ptx(ptx_dyn, cfg);
        KG_ASSERT(rr.success, "dyn_fast_k rewrite failed: " + rr.error_msg);
        KG_ASSERT(rr.rewritten_ptx.find("+ " + std::to_string(ctx_off::PARAM_BOUNDS)) != std::string::npos,
                  "Checked path MUST load direct param_bounds from ctx_off::PARAM_BOUNDS");
    }

    // 13b. CTA-uniform bar.red.or.pred watchdog vs spinlock demotion
    {
        // Counted/pure-ALU CTA-uniform loop with bar.sync 0 -> bar.red.or.pred + native bar.sync 0!
        const std::string uni_bar_ptx = R"(
.version 8.0
.target sm_80
.address_size 64
.visible .entry uni_bar_wd(.param .u64 p_out, .param .u32 seed) {
    .reg .pred %p1;
    .reg .b32 %r<4>;
    .reg .b64 %rd1;
    ld.param.u64 %rd1, [p_out];
    ld.param.u32 %r1, [seed];
$LOOP:
    bar.sync 0;
    mul.lo.u32 %r2, %r1, 1664525;
    add.u32 %r1, %r2, 1013904223;
    setp.ne.u32 %p1, %r1, 0;
    @%p1 bra $LOOP;
    st.global.u32 [%rd1], %r1;
    ret;
}
)";
        auto rr_u = rewrite_ptx(uni_bar_ptx, cfg);
        KG_ASSERT(rr_u.success && rr_u.stats.instrumented_loop_backedges >= 1 &&
                      rr_u.stats.soft_barriers_rewritten == 0 &&
                      rr_u.rewritten_ptx.find("bar.red.or.pred") != std::string::npos,
                  "CTA-uniform pure-ALU loop with bar.sync 0 MUST use bar.red.or.pred and keep native bar.sync 0");

        // Spinlock loop (ld.global inside loop + bar.sync 0) -> MUST demote to soft barrier (no bar.red.or.pred)!
        const std::string spin_bar_ptx = R"(
.version 8.0
.target sm_80
.address_size 64
.visible .entry spin_bar_wd(.param .u64 p_flag) {
    .reg .pred %p1;
    .reg .b32 %r1;
    .reg .b64 %rd1;
    ld.param.u64 %rd1, [p_flag];
$SPIN:
    bar.sync 0;
    ld.global.u32 %r1, [%rd1];
    setp.eq.u32 %p1, %r1, 0;
    @%p1 bra $SPIN;
    ret;
}
)";
        auto rr_s = rewrite_ptx(spin_bar_ptx, cfg);
        KG_ASSERT(rr_s.success && rr_s.stats.soft_barriers_rewritten >= 1 &&
                      rr_s.rewritten_ptx.find("bar.red.or.pred") == std::string::npos,
                  "Spinlock loop loading global memory MUST demote bar.sync to soft barrier (never bar.red.or.pred)!");
    }

    // 13c. ProdND (4-factor NCHW B*C*H*W + chained quotient cancellation + rem) positive & adversarial checks
    {
        const std::string nchw_ptx = R"(
.version 8.0
.target sm_80
.address_size 64
.visible .entry nchw_4d(
    .param .u64 p_in, .param .u64 p_out,
    .param .s32 B, .param .s32 C, .param .s32 H, .param .s32 W
) {
    .reg .pred %p1;
    .reg .b32 %r<22>;
    .reg .b64 %rd<7>;
    .reg .f32 %f1;
    ld.param.u64 %rd1, [p_in];
    ld.param.u64 %rd2, [p_out];
    ld.param.s32 %r1, [B];
    ld.param.s32 %r2, [C];
    ld.param.s32 %r3, [H];
    ld.param.s32 %r4, [W];
    mov.u32 %r5, %ctaid.x;
    mov.u32 %r6, %ntid.x;
    mov.u32 %r7, %tid.x;
    mad.lo.s32 %r8, %r5, %r6, %r7;
    mul.lo.s32 %r9, %r1, %r2;
    mul.lo.s32 %r10, %r9, %r3;
    mul.lo.s32 %r11, %r10, %r4;
    setp.ge.s32 %p1, %r8, %r11;
    @%p1 bra $DONE;
    rem.s32 %r12, %r8, %r4;
    div.s32 %r13, %r8, %r4;
    rem.s32 %r14, %r13, %r3;
    div.s32 %r15, %r13, %r3;
    rem.s32 %r16, %r15, %r2;
    div.s32 %r17, %r15, %r2;
    mad.lo.s32 %r18, %r17, %r2, %r16;
    mad.lo.s32 %r19, %r18, %r3, %r14;
    mad.lo.s32 %r20, %r19, %r4, %r12;
    mul.wide.s32 %rd3, %r20, 4;
    add.s64 %rd4, %rd1, %rd3;
    ld.global.f32 %f1, [%rd4];
    mul.wide.s32 %rd6, %r8, 4;
    add.s64 %rd5, %rd2, %rd6;
    st.global.f32 [%rd5], %f1;
$DONE:
    ret;
}
)";
        auto rr = rewrite_ptx(nchw_ptx, cfg);
        const RewrittenEntryPlan* pl = rr.find_entry_plan("nchw_4d");
        KG_ASSERT(rr.success && pl != nullptr && rr.stats.eliminated_static_affine == 2 &&
                      rr.stats.dynamic_fast_checks == 0,
                  "4D NCHW chained div/rem + ProdND MUST achieve 100% SACE (2/2)!");
        RegionSnapshot snap;
        uint64_t b_in = 0x100000000ULL, b_out = 0x200000000ULL;
        snap.regions.push_back(RegionEntry{b_in, 2 * 4 * 8 * 8 * 4, KG_PERM_READ, 1, false, "in"});
        snap.regions.push_back(RegionEntry{b_out, 2 * 4 * 8 * 8 * 4, KG_PERM_RW, 2, false, "out"});
        auto ok = pl->prepare_launch(snap, {b_in, b_out, 2, 4, 8, 8}, LaunchDims{2, 1, 1, 256, 1, 1, 0}, pol);
        KG_ASSERT(ok.preconditions_satisfied && !ok.used_checked_clone, "Valid 4D NCHW must take fast path!");
        // Adversarial 1: B*C*H*W exceeds buffer by 4 bytes
        auto oob = pl->prepare_launch(snap, {b_in, b_out, 2, 4, 8, 9}, LaunchDims{3, 1, 1, 256, 1, 1, 0}, pol);
        KG_ASSERT(!oob.preconditions_satisfied && oob.used_checked_clone, "OOB 4D NCHW must fall back!");
        // Adversarial 2: W = 0 (zero divisor!)
        auto zdiv = pl->prepare_launch(snap, {b_in, b_out, 2, 4, 8, 0}, LaunchDims{1, 1, 1, 256, 1, 1, 0}, pol);
        KG_ASSERT(!zdiv.preconditions_satisfied && zdiv.used_checked_clone, "Zero divisor W=0 must fail closed!");
        // Adversarial 3: 32-bit overflow B*C*H*W > INT32_MAX
        RegionSnapshot big_snap;
        big_snap.regions.push_back(RegionEntry{b_in, 16ULL * 1024 * 1024 * 1024, KG_PERM_READ, 1, false, "in"});
        big_snap.regions.push_back(RegionEntry{b_out, 16ULL * 1024 * 1024 * 1024, KG_PERM_RW, 2, false, "out"});
        auto ovf = pl->prepare_launch(big_snap, {b_in, b_out, 1024, 1024, 1024, 4}, LaunchDims{1, 1, 1, 256, 1, 1, 0}, pol);
        KG_ASSERT(!ovf.preconditions_satisfied && ovf.used_checked_clone, "s32 product overflow must fail closed!");
        // Adversarial 4: gridDim.x * blockDim.x > INT32_MAX (wraps idx negative!)
        auto gwrap = pl->prepare_launch(snap, {b_in, b_out, 2, 4, 8, 8}, LaunchDims{10000000, 1, 1, 256, 1, 1, 0}, pol);
        KG_ASSERT(!gwrap.preconditions_satisfied && gwrap.used_checked_clone, "grid*block > INT32_MAX must fail closed!");
    }

    // 13d. GridBlock2D + LoopPtrIvFact positive & adversarial non-multiple K
    {
        const std::string gb2d_ptx = R"(
.version 8.0
.target sm_80
.address_size 64
.visible .entry gb2d_gemm(.param .u64 pA, .param .u64 pC, .param .s32 N, .param .s32 K) {
    .reg .pred %p<3>;
    .reg .b32 %r<16>;
    .reg .b64 %rd<10>;
    .reg .f32 %f<3>;
    ld.param.u64 %rd1, [pA];
    ld.param.u64 %rd2, [pC];
    ld.param.s32 %r1, [N];
    ld.param.s32 %r2, [K];
    mov.u32 %r3, %ctaid.y;
    mov.u32 %r4, %tid.y;
    shl.b32 %r5, %r4, 1;
    mad.lo.s32 %r6, %r3, 32, %r5;
    mov.u32 %r7, %ctaid.x;
    mov.u32 %r8, %tid.x;
    shl.b32 %r9, %r8, 1;
    mad.lo.s32 %r10, %r7, 32, %r9;
    mov.f32 %f1, 0f00000000;
    setp.lt.s32 %p1, %r2, 1;
    @%p1 bra $STORE;
    mad.lo.s32 %r11, %r6, %r2, %r8;
    mul.wide.s32 %rd3, %r11, 4;
    add.s64 %rd4, %rd1, %rd3;
    mov.u32 %r12, 0;
$KLOOP:
    ld.global.f32 %f2, [%rd4];
    add.f32 %f1, %f1, %f2;
    add.s64 %rd4, %rd4, 64;
    add.s32 %r12, %r12, 16;
    setp.lt.s32 %p2, %r12, %r2;
    @%p2 bra $KLOOP;
$STORE:
    mad.lo.s32 %r13, %r6, %r1, %r10;
    mul.wide.s32 %rd5, %r13, 4;
    add.s64 %rd6, %rd2, %rd5;
    st.global.f32 [%rd6], %f1;
    ret;
}
)";
        auto rr = rewrite_ptx(gb2d_ptx, cfg);
        const RewrittenEntryPlan* pl = rr.find_entry_plan("gb2d_gemm");
        KG_ASSERT(rr.success && pl != nullptr && rr.stats.eliminated_static_affine == 2 &&
                      rr.stats.dynamic_fast_checks == 0 && rr.stats.instrumented_loop_backedges == 0,
                  "GridBlock2D + LoopPtrIvFact MUST achieve 100% SACE (2/2) and 0 watchdogs!");
        RegionSnapshot snap;
        uint64_t bA = 0x100000000ULL, bC = 0x200000000ULL;
        snap.regions.push_back(RegionEntry{bA, 64 * 64 * 4, KG_PERM_READ, 1, false, "A"});
        snap.regions.push_back(RegionEntry{bC, 64 * 64 * 4, KG_PERM_RW, 2, false, "C"});
        auto ok = pl->prepare_launch(snap, {bA, bC, 64, 64}, LaunchDims{2, 2, 1, 16, 16, 1, 0}, pol);
        KG_ASSERT(ok.preconditions_satisfied && !ok.used_checked_clone, "Valid 64x64 GridBlock2D must take fast path!");
        // Adversarial: non-multiple K=65 (max_row=62, t_last=64 + tx=15 = 79 >= 65 -> idx 4109 >= 63*65=4095) -> MUST reject!
        RegionSnapshot snap65;
        snap65.regions.push_back(RegionEntry{bA, 63 * 65 * 4, KG_PERM_READ, 1, false, "A"});
        snap65.regions.push_back(RegionEntry{bC, 64 * 64 * 4, KG_PERM_RW, 2, false, "C"});
        auto bad_k = pl->prepare_launch(snap65, {bA, bC, 64, 65}, LaunchDims{2, 2, 1, 16, 16, 1, 0}, pol);
        KG_ASSERT(!bad_k.preconditions_satisfied && bad_k.used_checked_clone,
                  "Non-multiple K=65 causing tile overshoot MUST fail closed!");
        // Adversarial: oversized grid_x=5 (max_row=62, max_col=158 -> idx 4126 >= 4096) -> MUST reject!
        auto bad_g = pl->prepare_launch(snap, {bA, bC, 64, 64}, LaunchDims{5, 2, 1, 16, 16, 1, 0}, pol);
        KG_ASSERT(!bad_g.preconditions_satisfied && bad_g.used_checked_clone,
                  "Oversized grid exceeding matrix N MUST fail closed!");
    }

    // 13e. Grid-stride loop with 32->64->32 IV roundtrip (positive & adversarial wrap/budget)
    {
        const std::string gs_ptx = R"(
.version 8.0
.target sm_80
.address_size 64
.visible .entry gs_rt_k(.param .u64 p_in, .param .u64 p_out, .param .s32 n) {
    .reg .pred %p<3>;
    .reg .b32 %r<12>;
    .reg .b64 %rd<8>;
    .reg .f32 %f1;
    ld.param.u64 %rd1, [p_in];
    ld.param.u64 %rd2, [p_out];
    ld.param.s32 %r1, [n];
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %ctaid.x;
    mov.u32 %r4, %tid.x;
    mad.lo.s32 %r10, %r3, %r2, %r4;
    setp.ge.s32 %p1, %r10, %r1;
    @%p1 bra $EXIT;
    mov.u32 %r5, %nctaid.x;
    mul.lo.s32 %r6, %r2, %r5;
$LOOP:
    cvt.s64.s32 %rd3, %r10;
    shl.b64 %rd4, %rd3, 2;
    add.s64 %rd5, %rd1, %rd4;
    ld.global.f32 %f1, [%rd5];
    add.s64 %rd6, %rd2, %rd4;
    st.global.f32 [%rd6], %f1;
    cvt.u32.u64 %r11, %rd3;
    add.s32 %r10, %r11, %r6;
    setp.lt.s32 %p2, %r10, %r1;
    @%p2 bra $LOOP;
$EXIT:
    ret;
}
)";
        auto rr = rewrite_ptx(gs_ptx, cfg);
        const RewrittenEntryPlan* pl = rr.find_entry_plan("gs_rt_k");
        KG_ASSERT(rr.success && pl != nullptr && rr.stats.eliminated_static_affine == 2 &&
                      rr.stats.instrumented_loop_backedges == 0,
                  "Grid-stride loop with 32->64->32 roundtrip IV MUST achieve 100% SACE & 0 watchdogs!");
        RegionSnapshot snap;
        uint64_t b1 = 0x100000000ULL, b2 = 0x200000000ULL;
        snap.regions.push_back(RegionEntry{b1, 1048576 * 4, KG_PERM_READ, 1, false, "in"});
        snap.regions.push_back(RegionEntry{b2, 1048576 * 4, KG_PERM_RW, 2, false, "out"});
        auto ok = pl->prepare_launch(snap, {b1, b2, 1048576}, LaunchDims{1024, 1, 1, 256, 1, 1, 0}, pol);
        KG_ASSERT(ok.preconditions_satisfied && !ok.used_checked_clone, "Valid grid-stride must take fast path!");
        // Adversarial: 1 CTA trying to do 100M iterations (> 64M budget) -> MUST reject!
        RegionSnapshot big_s;
        big_s.regions.push_back(RegionEntry{b1, 200000000ULL * 4, KG_PERM_READ, 1, false, "in"});
        big_s.regions.push_back(RegionEntry{b2, 200000000ULL * 4, KG_PERM_RW, 2, false, "out"});
        auto dos = pl->prepare_launch(big_s, {b1, b2, 100000000}, LaunchDims{1, 1, 1, 1, 1, 1, 0}, pol);
        KG_ASSERT(!dos.preconditions_satisfied && dos.used_checked_clone,
                  "Single-CTA 100M grid-stride loop MUST fail 64M DoS budget!");
    }

    // 13f. NVCC unroll-by-4 down-counter (guarded positive vs unguarded adversarial MUST reject!)
    {
        const std::string unroll_bad_ptx = R"(
.version 8.0
.target sm_80
.address_size 64
.visible .entry unroll_unguarded(.param .s32 K) {
    .reg .pred %p1;
    .reg .b32 %r<5>;
    ld.param.s32 %r1, [K];
    and.b32 %r2, %r1, 3;
    sub.s32 %r3, %r1, %r2;
    // MISSING dominating K >= 4 guard! If K == 2, %r3 == 0 -> infinite wraparound!
$L:
    add.s32 %r3, %r3, -4;
    setp.ne.s32 %p1, %r3, 0;
    @%p1 bra $L;
    ret;
}
)";
        auto rr_bad = rewrite_ptx(unroll_bad_ptx, cfg);
        KG_ASSERT(rr_bad.success && rr_bad.stats.instrumented_loop_backedges >= 1,
                  "Unguarded unroll-by-4 down-counter (missing K >= 4) MUST keep loop watchdog!");

        const std::string unroll_ok_ptx = R"(
.version 8.0
.target sm_80
.address_size 64
.visible .entry unroll_guarded(.param .s32 K) {
    .reg .pred %p<4>;
    .reg .b32 %r<6>;
    ld.param.s32 %r1, [K];
    setp.lt.s32 %p1, %r1, 1;
    @%p1 bra $END;
    add.s32 %r4, %r1, -1;
    setp.lt.u32 %p2, %r4, 3;
    @%p2 bra $END;
    and.b32 %r2, %r1, 3;
    sub.s32 %r3, %r1, %r2;
$L:
    add.s32 %r3, %r3, -4;
    setp.ne.s32 %p3, %r3, 0;
    @%p3 bra $L;
$END:
    ret;
}
)";
        auto rr_ok = rewrite_ptx(unroll_ok_ptx, cfg);
        KG_ASSERT(rr_ok.success && rr_ok.stats.instrumented_loop_backedges == 0,
                  "Guarded (K >= 1 && (u)(K-1) >= 3) unroll-by-4 counter MUST be proven finite!");
    }

    // 13g. cp.async selp bad src-size (>16) MUST NOT eliminate!
    {
        const std::string cp_bad_selp = R"(
.version 8.0
.target sm_80
.address_size 64
.visible .entry cp_bad_selp_k(.param .u64 p_src, .param .s32 N) {
    .shared .align 16 .b8 sm[2048];
    .reg .pred %p1;
    .reg .b32 %r<6>;
    .reg .b64 %rd<4>;
    ld.param.u64 %rd1, [p_src];
    ld.param.s32 %r1, [N];
    mov.u32 %r2, %tid.x;
    setp.lt.s32 %p1, %r2, %r1;
    selp.u32 %r3, 32, 0, %p1;
    mul.wide.s32 %rd2, %r2, 16;
    add.u64 %rd3, %rd1, %rd2;
    mov.u32 %r4, sm;
    shl.b32 %r5, %r2, 4;
    add.u32 %r4, %r4, %r5;
    cp.async.cg.shared.global [%r4], [%rd3], 16, %r3;
    ret;
}
)";
        auto rr_cp = rewrite_ptx(cp_bad_selp, cfg);
        KG_ASSERT(rr_cp.success && rr_cp.stats.eliminated_static_affine == 0 &&
                      rr_cp.stats.dynamic_fast_checks >= 1,
                  "cp.async with selp src-size=32 > 16 MUST NOT be SACE-eliminated!");
    }
}

void test_review_audit_soundness_escapes_and_perf_fixes() {
    RewriteConfig cfg;
    cfg.analysis.enable_sace = true;
    cfg.enable_dual_entry_dispatch = true;
    LaunchPolicy pol{50000000ULL, KG_DEFAULT_STRIDE_MASK};

    // S1: Overflowing multi-factor product divisor `D = P1 * P2` (65537 * 65535 = -1 in s32!)
    //     div.s32 q, tid.x, D -> q = -tid.x (NEGATIVE!), yet q < N is TRUE in signed s32!
    //     Fast path MUST NOT accept P1=65537, P2=65535 (must reject or keep dynamic SFI)!
    {
        const std::string p_s1 = R"(
.version 8.0
.target sm_80
.address_size 64
.visible .entry s1_div_prod_ovf(.param .u64 p_out, .param .s32 N, .param .s32 P1, .param .s32 P2) {
    .reg .pred %p1;
    .reg .s32 %r<8>;
    .reg .u64 %rd<4>;
    ld.param.u64 %rd1, [p_out];
    ld.param.s32 %r1, [N];
    ld.param.s32 %r2, [P1];
    ld.param.s32 %r3, [P2];
    mov.u32 %r4, %tid.x;
    mul.lo.s32 %r5, %r2, %r3;
    div.s32 %r6, %r4, %r5;
    setp.lt.s32 %p1, %r6, %r1;
    @!%p1 bra $END;
    mul.wide.s32 %rd2, %r6, 4;
    add.s64 %rd3, %rd1, %rd2;
    st.global.s32 [%rd3], %r4;
$END:
    ret;
}
)";
        auto rr = rewrite_ptx(p_s1, cfg);
        KG_ASSERT(rr.success, "S1 rewrite failed: " + rr.error_msg);
        if (rr.stats.eliminated_static_affine > 0) {
            const RewrittenEntryPlan* pl = rr.find_entry_plan("s1_div_prod_ovf");
            KG_ASSERT(pl != nullptr, "S1 missing entry plan");
            RegionSnapshot snap;
            uint64_t b = 0x100000000ULL;
            snap.regions.push_back(RegionEntry{b, 1024 * 4, KG_PERM_RW, 1, false, "out"});
            auto pr = pl->prepare_launch(snap, {b, 1024ULL, 65537ULL, 65535ULL}, LaunchDims{1, 1, 1, 32, 1, 1, 0}, pol);
            KG_ASSERT(!pr.preconditions_satisfied && pr.used_checked_clone,
                      "S1 ESCAPE: P1=65537*P2=65535=-1 wrapped div.s32 negative yet took SACE fast path!");
        }
    }

    // S3a: Divergent predicated `@%p_div ret;` followed by `bar.sync 0;` in the SAME basic block -> MUST demote!
    {
        const std::string p_s3a = R"(
.version 8.0
.target sm_80
.address_size 64
.visible .entry s3a_same_bb_ret_bar() {
    .reg .pred %p1;
    .reg .u32 %r1;
    mov.u32 %r1, %tid.x;
    setp.eq.u32 %p1, %r1, 0;
    @%p1 ret;
    bar.sync 0;
    ret;
}
)";
        auto rr = rewrite_ptx(p_s3a, cfg);
        KG_ASSERT(rr.success && rr.stats.soft_barriers_rewritten == 1 && rr.stats.uniform_barriers_kept == 0,
                  "S3a DEADLOCK: bar.sync 0 after @%p_div ret in same BB MUST be demoted to soft barrier!");
    }

    // S3b: Divergent predicated `@%p_div ret;` inside a single-block loop -> MUST NOT emit bar.red.or.pred!
    {
        const std::string p_s3b = R"(
.version 8.0
.target sm_80
.address_size 64
.visible .entry s3b_loop_ret_barred(.param .s32 K) {
    .reg .pred %p<3>;
    .reg .s32 %r<4>;
    ld.param.s32 %r1, [K];
    mov.u32 %r2, %tid.x;
    setp.eq.u32 %p1, %r2, 0;
    mov.s32 %r3, 0;
$L:
    @%p1 ret;
    add.s32 %r3, %r3, 1;
    setp.lt.s32 %p2, %r3, %r1;
    @%p2 bra $L;
    bar.sync 0;
    ret;
}
)";
        auto rr = rewrite_ptx(p_s3b, cfg);
        KG_ASSERT(rr.success && rr.rewritten_ptx.find("bar.red.or.pred") == std::string::npos &&
                      rr.stats.soft_barriers_rewritten == 1,
                  "S3b DEADLOCK: single-block loop with @%p_div ret MUST NOT emit bar.red.or.pred or native bar.sync!");
    }

    // S4: Inter-CTA spinlock (`ld.global.cv.u32` + `add` + `setp.ne` + `bar.sync 0`) -> MUST NOT emit bar.red.or.pred!
    {
        const std::string p_s4 = R"(
.version 8.0
.target sm_80
.address_size 64
.visible .entry s4_spinlock_barred(.param .u64 p_flag) {
    .reg .pred %p1;
    .reg .u32 %r<3>;
    .reg .u64 %rd1;
    ld.param.u64 %rd1, [p_flag];
$L:
    ld.global.cv.u32 %r1, [%rd1];
    add.u32 %r2, %r1, 1;
    setp.ne.u32 %p1, %r2, 1;
    @%p1 bra $L;
    bar.sync 0;
    ret;
}
)";
        auto rr = rewrite_ptx(p_s4, cfg);
        KG_ASSERT(rr.success && rr.rewritten_ptx.find("bar.red.or.pred") == std::string::npos &&
                      rr.stats.soft_barriers_rewritten == 1,
                  "S4 DEADLOCK: ld.global.cv spinlock + add MUST NOT emit bar.red.or.pred or keep native bar.sync!");
    }

    // S5a: Pattern 2b shifted-from-zero counter where `add %r_cmp, %r_neg, %r_iv` is in a conditional block (non-dominating!)
    {
        const std::string p_s5a = R"(
.version 8.0
.target sm_80
.address_size 64
.visible .entry s5a_nondom_cmp(.param .s32 K) {
    .reg .pred %p<4>;
    .reg .s32 %r<8>;
    ld.param.s32 %r1, [K];
    setp.lt.s32 %p1, %r1, 4;
    @%p1 bra $END;
    and.b32 %r2, %r1, 3;
    sub.s32 %r3, %r2, %r1;
    mov.s32 %r4, 0;
    mov.s32 %r5, 1;
$L:
    add.s32 %r4, %r4, 4;
    setp.eq.s32 %p2, %r4, 4;
    @!%p2 bra $SKIP;
    add.s32 %r5, %r3, %r4;
$SKIP:
    setp.ne.s32 %p3, %r5, 0;
    @%p3 bra $L;
$END:
    ret;
}
)";
        auto rr = rewrite_ptx(p_s5a, cfg);
        KG_ASSERT(rr.success && rr.stats.instrumented_loop_backedges >= 1,
                  "S5a ESCAPE: non-dominating shifted cmp inside loop MUST keep loop watchdog!");
    }

    // S5b: Pattern (A) masked remainder down-counter where `cnt != 0` guard precedes `and.b32 cnt, x, 3`!
    {
        const std::string p_s5b = R"(
.version 8.0
.target sm_80
.address_size 64
.visible .entry s5b_preinit_nz(.param .s32 x) {
    .reg .pred %p<3>;
    .reg .s32 %r<4>;
    ld.param.s32 %r1, [x];
    mov.s32 %r2, 1;
$OUT:
    setp.eq.s32 %p1, %r2, 0;
    @%p1 bra $END;
    and.b32 %r2, %r1, 3;
$L:
    add.s32 %r2, %r2, -1;
    setp.ne.s32 %p2, %r2, 0;
    @%p2 bra $L;
    bra $OUT;
$END:
    ret;
}
)";
        auto rr = rewrite_ptx(p_s5b, cfg);
        KG_ASSERT(rr.success && rr.stats.instrumented_loop_backedges >= 2,
                  "S5b ESCAPE: pre-init cnt != 0 guard MUST NOT prove masked epilogue loop finite!");
    }

    // Wave B1a: fast_entry_uses_ctx() exactness (false on 100% SACE dual-entry, true on dynamic / single-entry)
    {
        const std::string p_clean_add = R"(
.version 8.0
.target sm_80
.address_size 64
.visible .entry vec_add_clean(.param .u64 p_in, .param .u64 p_out, .param .s32 n) {
    .reg .pred %p1;
    .reg .s32 %r<6>;
    .reg .u64 %rd<6>;
    .reg .f32 %f1;
    ld.param.u64 %rd1, [p_in];
    ld.param.u64 %rd2, [p_out];
    ld.param.s32 %r1, [n];
    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %ntid.x;
    mov.u32 %r4, %tid.x;
    mad.lo.s32 %r5, %r2, %r3, %r4;
    setp.ge.s32 %p1, %r5, %r1;
    @%p1 bra $END;
    mul.wide.s32 %rd3, %r5, 4;
    add.s64 %rd4, %rd1, %rd3;
    add.s64 %rd5, %rd2, %rd3;
    ld.global.f32 %f1, [%rd4];
    st.global.f32 [%rd5], %f1;
$END:
    ret;
}
)";
        auto rr_dual = rewrite_ptx(p_clean_add, cfg);
        KG_ASSERT(rr_dual.success && rr_dual.stats.eliminated_static_affine == 2 &&
                      rr_dual.stats.dynamic_fast_checks == 0,
                  "vec_add_clean expected 100% SACE");
        const RewrittenEntryPlan* pl_d = rr_dual.find_entry_plan("vec_add_clean");
        KG_ASSERT(pl_d != nullptr && !pl_d->fast_entry_uses_ctx(),
                  "100% SACE dual-entry fast clone MUST have fast_entry_uses_ctx() == false!");

        RewriteConfig cfg_single = cfg;
        cfg_single.enable_dual_entry_dispatch = false;
        auto rr_single = rewrite_ptx(p_clean_add, cfg_single);
        const RewrittenEntryPlan* pl_s = rr_single.find_entry_plan("vec_add_clean");
        KG_ASSERT(pl_s != nullptr && pl_s->fast_entry_uses_ctx(),
                  "Single-entry inline-slow mode MUST keep fast_entry_uses_ctx() == true!");
    }

    // Wave B1b: VmmArena dirty-tracked upload_ctx elision + grid_start_gtimer / fault invalidation
    {
        auto fake = std::make_shared<FakeCudaDriverAdapter>();
        VmmArena arena(0, true, fake);
        arena.init();
        auto buf = arena.allocate(4096, KG_PERM_RW, "b");
        KernelGuardCtx hctx{};
        arena.build_ctx(hctx, 50000000ULL, 1024u, KG_DEFAULT_STRIDE_MASK, {buf.data_ptr});
        uint64_t d0 = arena.acquire_device_ctx_slot(nullptr);
        arena.upload_ctx(d0, hctx, nullptr);
        // Simulate clean launch (zero header, grid_start_gtimer=0) -> audited clean
        KernelGuardCtx dl{};
        arena.download_ctx_header(d0, dl, nullptr);
        arena.reset_ctx_pool_in_flight();
        KG_ASSERT(dl.fault_bitmap == 0u && dl.grid_start_gtimer == 0ULL, "Expected clean header");

        // Second identical upload on slot 0 should be elided (verify metadata stays intact on device)
        uint64_t d1 = arena.acquire_device_ctx_slot(nullptr);
        KG_ASSERT(d1 == d0, "Expected stable slot-0 reuse");
        arena.upload_ctx(d1, hctx, nullptr);
        // Simulate watchdog writing grid_start_gtimer != 0 on device (no fault!)
        uint64_t fake_ts = 0x123456789ULL;
        fake->memcpy_htod(d1 + ctx_off::GRID_START_GTIMER, &fake_ts, 8, nullptr);
        arena.download_ctx_header(d1, dl, nullptr);
        arena.reset_ctx_pool_in_flight();
        KG_ASSERT(dl.grid_start_gtimer == fake_ts, "Expected grid_start_gtimer readback");

        // Third identical upload MUST reset grid_start_gtimer to 0 on device (Header64Only, NOT SkipAll!)
        uint64_t d2 = arena.acquire_device_ctx_slot(nullptr);
        arena.upload_ctx(d2, hctx, nullptr);
        KernelGuardCtx check_hdr{};
        fake->memcpy_dtoh(&check_hdr, d2, sizeof(KernelGuardCtx), nullptr);
        KG_ASSERT(check_hdr.grid_start_gtimer == 0ULL && check_hdr.smem_limit == 1024u,
                  "Dirty grid_start_gtimer MUST be reset on next upload_ctx while keeping RO metadata!");

        // Simulate fault -> next upload with changed smem_limit MUST re-upload full 1280B!
        uint32_t fbit = KG_FAULT_GLOBAL_READ_OOB;
        fake->memcpy_htod(d2 + ctx_off::FAULT_BITMAP, &fbit, 4, nullptr);
        arena.download_ctx_header(d2, dl, nullptr);
        arena.reset_ctx_pool_in_flight();
        KG_ASSERT(dl.fault_bitmap == fbit, "Expected fault readback");
        hctx.smem_limit = 2048u;
        uint64_t d3 = arena.acquire_device_ctx_slot(nullptr);
        arena.upload_ctx(d3, hctx, nullptr);
        fake->memcpy_dtoh(&check_hdr, d3, sizeof(KernelGuardCtx), nullptr);
        KG_ASSERT(check_hdr.fault_bitmap == 0u && check_hdr.smem_limit == 2048u,
                  "Post-fault upload_ctx MUST sanitize header and upload updated metadata!");
    }

    // Wave B2a: Guarded vs Unguarded `shared_sm[tid.x - s]` + exact shift-loop trip count (HingeLoss)
    {
        const std::string p_hinge_ok = R"(
.version 8.0
.target sm_80
.address_size 64
.extern .shared .align 16 .b8 sh[];
.visible .entry hinge_sub_ok() {
    .reg .pred %p<4>;
    .reg .b32 %r<12>;
    .reg .f32 %f<4>;
    mov.u32 %r1, %ntid.x;
    mov.u32 %r2, %tid.x;
    mov.u32 %r3, sh;
    setp.lt.u32 %p1, %r1, 2;
    @%p1 bra $END;
    mov.u32 %r4, 1;
$L:
    setp.lt.s32 %p2, %r2, %r4;
    @%p2 bra $SKIP;
    sub.s32 %r5, %r2, %r4;
    shl.b32 %r6, %r5, 2;
    add.s32 %r7, %r3, %r6;
    ld.shared.f32 %f1, [%r7];
    st.shared.f32 [%r7], %f1;
$SKIP:
    bar.sync 0;
    shl.b32 %r4, %r4, 1;
    setp.lt.u32 %p3, %r4, %r1;
    @%p3 bra $L;
$END:
    ret;
}
)";
        auto rr_ok = rewrite_ptx(p_hinge_ok, cfg);
        KG_ASSERT(rr_ok.success && rr_ok.stats.eliminated_static_shared == 2 &&
                      rr_ok.stats.dynamic_fast_checks == 0 && rr_ok.stats.instrumented_loop_backedges == 0 &&
                      rr_ok.stats.uniform_barriers_kept == 1,
                  "Guarded shared_sm[tid.x - s] expected 100% SACE & 0 watchdogs!");
        const RewrittenEntryPlan* pl_ok = rr_ok.find_entry_plan("hinge_sub_ok");
        KG_ASSERT(pl_ok != nullptr && !pl_ok->fast_entry_uses_ctx(), "hinge_sub_ok expected fast_entry_uses_ctx=false!");
        // Exact 10 trips means 4M CTAs * 10 = 40M < 64M passes fast path!
        RegionSnapshot empty_snap;
        auto pr_4m = pl_ok->prepare_launch(empty_snap, {}, LaunchDims{4000000u, 1u, 1u, 256u, 1u, 1u, 1024u}, pol);
        KG_ASSERT(pr_4m.preconditions_satisfied && !pr_4m.used_checked_clone,
                  "Exact 10 shift trips MUST pass 4M CTA fast path (40M < 64M)!");
        // Adversarial undersized smem_limit = 512 (< 256*4 = 1024) MUST fail fast path!
        auto pr_sm_oob = pl_ok->prepare_launch(empty_snap, {}, LaunchDims{1u, 1u, 1u, 256u, 1u, 1u, 512u}, pol);
        KG_ASSERT(!pr_sm_oob.preconditions_satisfied && pr_sm_oob.used_checked_clone,
                  "Undersized dynamic smem MUST fail SharedDynamicBound precondition!");

        // Adversarial UNGUARDED `shared_sm[tid.x - s]` (missing `if (tid.x >= s)`) -> MUST NOT SACE-eliminate!
        const std::string p_hinge_bad = R"(
.version 8.0
.target sm_80
.address_size 64
.extern .shared .align 16 .b8 sh[];
.visible .entry hinge_sub_bad() {
    .reg .pred %p<3>;
    .reg .b32 %r<10>;
    .reg .f32 %f1;
    mov.u32 %r1, %ntid.x;
    mov.u32 %r2, %tid.x;
    mov.u32 %r3, sh;
    mov.u32 %r4, 1;
$L:
    sub.s32 %r5, %r2, %r4;
    shl.b32 %r6, %r5, 2;
    add.s32 %r7, %r3, %r6;
    ld.shared.f32 %f1, [%r7];
    st.shared.f32 [%r7], %f1;
    bar.sync 0;
    shl.b32 %r4, %r4, 1;
    setp.lt.u32 %p2, %r4, %r1;
    @%p2 bra $L;
    ret;
}
)";
        auto rr_bad = rewrite_ptx(p_hinge_bad, cfg);
        KG_ASSERT(rr_bad.success && rr_bad.stats.eliminated_static_shared == 0 &&
                      rr_bad.stats.dynamic_fast_checks >= 2,
                  "Adversarial unguarded shared_sm[tid.x - s] MUST keep dynamic shared checks!");
    }

    // Wave B2b: `cvt.u32.u64` loop counter (valid exact 64 trips vs adversarial non-dividing/overflowing)
    {
        const std::string p_cvt_ok = R"(
.version 8.0
.target sm_80
.address_size 64
.visible .entry cvt_loop_ok() {
    .reg .pred %p1;
    .reg .b32 %r1;
    .reg .b64 %rd1;
    mov.b64 %rd1, 0;
$L:
    add.s64 %rd1, %rd1, 524288;
    cvt.u32.u64 %r1, %rd1;
    setp.ne.s32 %p1, %r1, 33554432;
    @%p1 bra $L;
    ret;
}
)";
        auto rr_ok = rewrite_ptx(p_cvt_ok, cfg);
        KG_ASSERT(rr_ok.success && rr_ok.stats.instrumented_loop_backedges == 0,
                  "Valid cvt.u32.u64 exact 64-trip loop expected 0 watchdogs!");

        const std::string p_cvt_bad = R"(
.version 8.0
.target sm_80
.address_size 64
.visible .entry cvt_loop_bad() {
    .reg .pred %p1;
    .reg .b32 %r1;
    .reg .b64 %rd1;
    mov.b64 %rd1, 0;
$L:
    add.s64 %rd1, %rd1, 524288;
    cvt.u32.u64 %r1, %rd1;
    setp.ne.s32 %p1, %r1, 33554433;
    @%p1 bra $L;
    ret;
}
)";
        auto rr_bad = rewrite_ptx(p_cvt_bad, cfg);
        KG_ASSERT(rr_bad.success && rr_bad.stats.instrumented_loop_backedges >= 1,
                  "Adversarial non-dividing cvt.u32.u64 infinite loop MUST keep watchdog!");
    }

    // Wave B2c: NVCC Unroll-by-4 pointer induction adversarial OOB (+16) and modify-before-use MUST NOT eliminate!
    {
        const std::string p_unroll_oob = R"(
.version 8.0
.target sm_80
.address_size 64
.visible .entry unroll4_oob(.param .u64 pB, .param .s32 N, .param .s32 K) {
    .reg .pred %p<5>;
    .reg .b32 %r<14>;
    .reg .b64 %rd<6>;
    .reg .f32 %f<3>;
    ld.param.u64 %rd1, [pB];
    ld.param.s32 %r1, [N];
    ld.param.s32 %r2, [K];
    mov.u32 %r3, %tid.x;
    setp.ge.s32 %p1, %r3, %r1;
    @%p1 bra $END;
    setp.lt.s32 %p2, %r2, 4;
    @%p2 bra $END;
    and.b32 %r4, %r2, 3;
    sub.s32 %r5, %r2, %r4;
    mul.lo.s32 %r6, %r2, %r3;
    mul.wide.s32 %rd2, %r6, 4;
    add.s64 %rd3, %rd1, %rd2;
$L:
    ld.global.f32 %f1, [%rd3+16];
    add.s64 %rd3, %rd3, 16;
    add.s32 %r5, %r5, -4;
    setp.ne.s32 %p3, %r5, 0;
    @%p3 bra $L;
$END:
    ret;
}
)";
        auto rr_oob = rewrite_ptx(p_unroll_oob, cfg);
        KG_ASSERT(rr_oob.success && rr_oob.stats.eliminated_static_affine == 0 &&
                      rr_oob.stats.dynamic_fast_checks >= 1,
                  "Adversarial unroll-by-4 [%rd3+16] past S*4=16 MUST keep dynamic SFI check!");

        const std::string p_unroll_mbu = R"(
.version 8.0
.target sm_80
.address_size 64
.visible .entry unroll4_mbu(.param .u64 pB, .param .s32 N, .param .s32 K) {
    .reg .pred %p<5>;
    .reg .b32 %r<14>;
    .reg .b64 %rd<6>;
    .reg .f32 %f<3>;
    ld.param.u64 %rd1, [pB];
    ld.param.s32 %r1, [N];
    ld.param.s32 %r2, [K];
    mov.u32 %r3, %tid.x;
    setp.ge.s32 %p1, %r3, %r1;
    @%p1 bra $END;
    setp.lt.s32 %p2, %r2, 4;
    @%p2 bra $END;
    and.b32 %r4, %r2, 3;
    sub.s32 %r5, %r2, %r4;
    mul.lo.s32 %r6, %r2, %r3;
    mul.wide.s32 %rd2, %r6, 4;
    add.s64 %rd3, %rd1, %rd2;
$L:
    add.s64 %rd3, %rd3, 16;
    ld.global.f32 %f1, [%rd3];
    add.s32 %r5, %r5, -4;
    setp.ne.s32 %p3, %r5, 0;
    @%p3 bra $L;
$END:
    ret;
}
)";
        auto rr_mbu = rewrite_ptx(p_unroll_mbu, cfg);
        KG_ASSERT(rr_mbu.success && rr_mbu.stats.eliminated_static_affine == 0 &&
                      rr_mbu.stats.dynamic_fast_checks >= 1,
                  "Adversarial unroll-by-4 modify-before-use MUST keep dynamic SFI check!");
    }
}

void test_atomic_free_all_cold_blocks_and_ctx_cache_coherency() {
    // 1. High-vreg (>=256) kernel with uneliminated loop watchdog + divergent barrier + trap + mem op
    //    MUST use atomic-free fault_flags[bit] across ALL cold blocks with ZERO atom.global.or/add!
    const std::string hv_all_ptx = R"(
.version 8.0
.target sm_80
.address_size 64
.visible .entry hv_all(.param .u64 p_out, .param .s32 n) {
    .reg .pred %p<4>;
    .reg .b32 %r<8>;
    .reg .b64 %rd<4>;
    .reg .f32 %f<260>;
    ld.param.u64 %rd1, [p_out];
    ld.param.s32 %r1, [n];
    mov.u32 %r2, %tid.x;
    setp.lt.u32 %p1, %r2, 16;
    @%p1 bar.sync 0;
    @%p1 bar.warp.sync 0xffffffff;
    setp.eq.s32 %p2, %r1, -1;
    @%p2 trap;
$L_WD:
    add.s32 %r1, %r1, -1;
    setp.gt.s32 %p3, %r1, 0;
    @%p3 bra $L_WD;
    st.global.f32 [%rd1], %f0;
    ret;
}
)";
    RewriteConfig cfg;
    auto rr = rewrite_ptx(hv_all_ptx, cfg);
    KG_ASSERT(rr.success, "hv_all rewrite failed: " + rr.error_msg);
    KG_ASSERT(rr.rewritten_ptx.find("atom.global.or.b32") == std::string::npos &&
                  rr.rewritten_ptx.find("atom.global.add.u32") == std::string::npos,
              "high-vreg (>=256) function must emit zero atom.global.or/add across watchdog/barrier/assert/mem");
    KG_ASSERT(rr.rewritten_ptx.find("st.global.u8 [%kg_ctx + " + std::to_string(ctx_off::FAULT_FLAGS + 1u) + "], 1;") != std::string::npos,
              "missing atomic-free GLOBAL_WRITE_OOB flag (bit 1)");
    KG_ASSERT(rr.rewritten_ptx.find("st.global.u8 [%kg_ctx + " + std::to_string(ctx_off::FAULT_FLAGS + 3u) + "], 1;") != std::string::npos,
              "missing atomic-free TIMEOUT flag (bit 3)");
    KG_ASSERT(rr.rewritten_ptx.find("st.global.u8 [%kg_ctx + " + std::to_string(ctx_off::FAULT_FLAGS + 4u) + "], 1;") != std::string::npos,
              "missing atomic-free BARRIER_DIVERGENT flag (bit 4)");
    KG_ASSERT(rr.rewritten_ptx.find("st.global.u8 [%kg_ctx + " + std::to_string(ctx_off::FAULT_FLAGS + 7u) + "], 1;") != std::string::npos,
              "missing atomic-free DEVICE_ASSERT flag (bit 7)");

    // 2. VmmArena::invalidate_ctx_slot_cache + release_ctx_slot_in_flight coherency under FakeCudaDriverAdapter
    auto fake = std::make_shared<FakeCudaDriverAdapter>();
    VmmArena arena(0, true, fake);
    arena.init();
    auto a = arena.allocate(4096, KG_PERM_RW, "buf_a");

    uint64_t slot0 = arena.acquire_device_ctx_slot(nullptr);
    KernelGuardCtx hctx1{};
    arena.build_ctx(hctx1, 1000000ULL, /*smem_limit=*/1024u, KG_DEFAULT_STRIDE_MASK, {a.data_ptr});
    arena.upload_ctx(slot0, hctx1, nullptr);
    arena.mark_ctx_slot_audited(slot0, /*had_fault=*/false, /*header_modified=*/false);
    arena.release_ctx_slot_in_flight(1);

    // Simulate SandboxRuntime::refresh_active_ctx_launch_fields mutating smem_limit directly on device
    const uint32_t mutated_smem = 8192u;
    fake->memcpy_htod(slot0 + ctx_off::SMEM_LIMIT, &mutated_smem, sizeof(uint32_t), nullptr);
    arena.invalidate_ctx_slot_cache(slot0);

    // Re-uploading hctx1 (smem_limit=1024) MUST NOT take SkipAll; device MUST observe 1024 again!
    uint64_t slot0_re = arena.acquire_device_ctx_slot(nullptr);
    KG_ASSERT(slot0_re == slot0, "expected stable slot0 reuse on idle arena");
    arena.upload_ctx(slot0_re, hctx1, nullptr);
    uint32_t dev_smem = 0;
    fake->memcpy_dtoh(&dev_smem, slot0_re + ctx_off::SMEM_LIMIT, sizeof(uint32_t), nullptr);
    KG_ASSERT(dev_smem == 1024u,
              "invalidate_ctx_slot_cache must prevent stale SkipAll after direct device smem_limit refresh");

    // Concurrent in-flight check: while slot0_re is in flight, acquiring slot1 and releasing 1
    // must NOT reset ctx_in_flight_ to 0 (so a third acquire must NOT steal slot0_re)!
    uint64_t slot1 = arena.acquire_device_ctx_slot(nullptr);
    KG_ASSERT(slot1 != slot0_re, "concurrent acquire must return distinct slot");
    arena.mark_ctx_slot_audited(slot1, false, false);
    arena.release_ctx_slot_in_flight(1);
    uint64_t slot2 = arena.acquire_device_ctx_slot(nullptr);
    KG_ASSERT(slot2 != slot0_re, "release_ctx_slot_in_flight(1) must not steal still-in-flight slot0");
    arena.mark_ctx_slot_audited(slot0_re, false, false);
    arena.mark_ctx_slot_audited(slot2, false, false);
    arena.release_ctx_slot_in_flight(2);
}

void test_atc27_w1_1_to_w1_6_comprehensive_unit_regressions() {
    RewriteConfig cfg;
    cfg.analysis.enable_sace = true;
    cfg.enable_dual_entry_dispatch = true;

    // -------------------------------------------------------------------------
    // W1.1: Sub-32-bit (.s16/.u16/.b16) loop & IvFact rejection
    // -------------------------------------------------------------------------
    {
        const std::string p_s16 = R"(
.version 8.0
.target sm_80
.address_size 64
.visible .entry w11_add_s16() {
    .reg .pred %p1; .reg .s16 %rs1;
    mov.s16 %rs1, 0;
$L:
    add.s16 %rs1, %rs1, 2;
    setp.lt.s16 %p1, %rs1, 32767;
    @%p1 bra $L;
    ret;
}
)";
        auto r1 = rewrite_ptx(p_s16, cfg);
        KG_ASSERT(r1.success && r1.stats.instrumented_loop_backedges >= 1,
                  "W1.1: add.s16 step-2 to 32767 infinite loop MUST keep watchdog!");

        const std::string p_shl16 = R"(
.version 8.0
.target sm_80
.address_size 64
.visible .entry w11_shl_b16() {
    .reg .pred %p1; .reg .u16 %rs1;
    mov.u16 %rs1, 1;
$L:
    shl.b16 %rs1, %rs1, 1;
    setp.lt.u16 %p1, %rs1, 65535;
    @%p1 bra $L;
    ret;
}
)";
        auto r2 = rewrite_ptx(p_shl16, cfg);
        KG_ASSERT(r2.success && r2.stats.instrumented_loop_backedges >= 1,
                  "W1.1: shl.b16 to 65535 infinite loop MUST keep watchdog!");

        const std::string p_sh_wrap = R"(
.version 8.0
.target sm_80
.address_size 64
.visible .entry w11_sh_neg_wrap() {
    .shared .align 4 .b8 sm[256];
    .reg .s16 %rs<3>; .reg .s32 %r<4>;
    mov.u32 %r1, %tid.x;
    cvt.s16.s32 %rs1, %r1;
    add.s16 %rs2, %rs1, 32760;
    cvt.s32.s16 %r2, %rs2;
    mov.u32 %r3, sm;
    add.s32 %r3, %r3, %r2;
    st.shared.u32 [%r3], %r1;
    ret;
}
)";
        auto r3 = rewrite_ptx(p_sh_wrap, cfg);
        KG_ASSERT(r3.success && r3.stats.eliminated_static_shared == 0,
                  "W1.1: 16-bit shared offset wrap MUST NOT be SACE-eliminated!");
    }

    // -------------------------------------------------------------------------
    // W1.2: Multi-latch shared-header loop SACE rejection
    // -------------------------------------------------------------------------
    {
        const std::string p_ml = R"(
.version 8.0
.target sm_80
.address_size 64
.visible .entry w12_multi_latch(.param .u64 out, .param .u32 N) {
    .shared .align 4 .b8 sm[64];
    .reg .pred %p<4>; .reg .u32 %r<6>; .reg .u64 %rd<3>;
    ld.param.u64 %rd0, [out];
    ld.param.u32 %r0, [N];
    mov.u32 %r1, 0;
    mov.u64 %rd1, %rd0;
    mov.u32 %r2, sm;
$HDR:
    st.global.u32 [%rd1], %r1;
    st.shared.u32 [%r2], %r1;
    mov.u32 %r3, %tid.x;
    setp.eq.u32 %p1, %r3, 0;
    @%p1 bra $LATCH2;
    add.u64 %rd1, %rd1, 4;
    add.u32 %r2, %r2, 4;
    add.u32 %r1, %r1, 1;
    setp.lt.u32 %p2, %r1, 4;
    @%p2 bra $HDR;
    bra $DONE;
$LATCH2:
    add.u64 %rd1, %rd1, 65536;
    add.u32 %r2, %r2, 1024;
    setp.lt.u32 %p3, %r1, 4;
    @%p3 bra $HDR;
$DONE:
    ret;
}
)";
        auto rr = rewrite_ptx(p_ml, cfg);
        KG_ASSERT(rr.success &&
                  rr.stats.eliminated_static_affine == 0 &&
                  rr.stats.eliminated_static_shared == 0,
                  "W1.2: Multi-latch shared-header loop MUST reject SACE on both global and shared pointers!");
    }

    // -------------------------------------------------------------------------
    // W1.3: Control-dependence + racy load uniformity before bar.sync 0
    // -------------------------------------------------------------------------
    {
        const std::string p_cdep = R"(
.version 8.0
.target sm_80
.address_size 64
.visible .entry w13_cdep_bar() {
    .reg .pred %p<3>; .reg .u32 %r<3>;
    mov.u32 %r1, %tid.x;
    mov.u32 %r2, 0;
    setp.eq.u32 %p1, %r1, 0;
    @%p1 bra $THEN;
    bra $JOIN;
$THEN:
    mov.u32 %r2, 1;
$JOIN:
    setp.eq.u32 %p2, %r2, 1;
    @%p2 bra $SKIP;
    bar.sync 0;
$SKIP:
    ret;
}
)";
        auto r1 = rewrite_ptx(p_cdep, cfg);
        KG_ASSERT(r1.success && r1.stats.soft_barriers_rewritten == 1 && r1.stats.uniform_barriers_kept == 0,
                  "W1.3: Control-dependent def feeding bar.sync 0 MUST demote to soft barrier!");

        const std::string p_racy = R"(
.version 8.0
.target sm_80
.address_size 64
.visible .entry w13_racy_ld(.param .u64 ptr) {
    .shared .align 4 .b8 sm[16];
    .reg .pred %p<2>; .reg .u32 %r<3>; .reg .u64 %rd1;
    ld.param.u64 %rd1, [ptr];
    ld.shared.u32 %r1, [sm];
    setp.ne.u32 %p1, %r1, 0;
    @%p1 bra $S1;
    bar.sync 0;
$S1:
    ld.global.u32 %r2, [%rd1];
    setp.ne.u32 %p1, %r2, 0;
    @%p1 bra $S2;
    bar.sync 0;
$S2:
    ret;
}
)";
        auto r2 = rewrite_ptx(p_racy, cfg);
        KG_ASSERT(r2.success && r2.stats.soft_barriers_rewritten == 2 && r2.stats.uniform_barriers_kept == 0,
                  "W1.3: Racy ld.shared / ld.global before bar.sync 0 MUST demote both to soft barriers!");
    }

    // -------------------------------------------------------------------------
    // W1.4: Per-entry exact static smem in .func, caller .local range propagation, zeroed fault return
    // -------------------------------------------------------------------------
    {
        const std::string p_w14 = R"(
.version 8.0
.target sm_80
.address_size 64
.func (.param .u32 out_val) helper_fn(.param .u32 sm_ptr, .param .u64 loc_ptr) {
    .reg .u32 %r<3>; .reg .u64 %rd1;
    ld.param.u32 %r1, [sm_ptr];
    ld.param.u64 %rd1, [loc_ptr];
    st.shared.u32 [%r1], 123;
    ld.local.u32 %r2, [%rd1];
    st.param.u32 [out_val], %r2;
    ret;
}
.visible .entry small_entry(.param .u64 out, .param .u32 off) {
    .shared .align 16 .b8 sm_small[64];
    .local .align 16 .b8 caller_loc[32];
    .reg .u32 %r<4>; .reg .u64 %rd<3>;
    ld.param.u64 %rd0, [out]; ld.param.u32 %r0, [off];
    mov.u64 %rd1, caller_loc; st.local.u32 [%rd1], 77;
    mov.u32 %r1, sm_small; add.u32 %r1, %r1, %r0;
    { .param .u32 p0; .param .u64 p1; .param .u32 rv;
      st.param.u32 [p0], %r1; st.param.u64 [p1], %rd1;
      call.uni (rv), helper_fn, (p0, p1);
      ld.param.u32 %r2, [rv]; st.global.u32 [%rd0], %r2; }
    ret;
}
.visible .entry huge_entry() {
    .shared .align 16 .b8 sm_huge[4096];
    st.shared.u32 [sm_huge], 1;
    ret;
}
)";
        auto rr = rewrite_ptx(p_w14, cfg);
        KG_ASSERT(rr.success, "W1.4 rewrite failed: " + rr.error_msg);
        const auto* pl_sm = rr.find_entry_plan("small_entry");
        const auto* pl_hg = rr.find_entry_plan("huge_entry");
        KG_ASSERT(pl_sm && pl_hg &&
                  pl_sm->entry_static_smem_bytes() == 64u &&
                  pl_hg->entry_static_smem_bytes() == 4096u,
                  "W1.4: Entry plans must record exact per-entry static smem (64 vs 4096)!");
        RegionSnapshot snap;
        snap.regions.push_back(RegionEntry{0x100000000ULL, 4096, KG_PERM_RW, 1, false, "out"});
        auto prep = pl_sm->prepare_launch(snap, {0x100000000ULL, 0ULL}, LaunchDims{1,1,1,32,1,1,0}, LaunchPolicy{});
        KG_ASSERT(prep.host_ctx.entry_static_smem_bytes == 64u,
                  "W1.4: KernelGuardCtx must carry exact launched entry_static_smem_bytes=64!");
        KG_ASSERT(rr.rewritten_ptx.find("ld.global.nc.u32 %kg_tmp32, [%kg_ctx + " +
                                        std::to_string(ctx_off::ENTRY_STATIC_SMEM_BYTES) + "];") != std::string::npos,
                  "W1.4: .func must read runtime ENTRY_STATIC_SMEM_BYTES!");
        KG_ASSERT(rr.rewritten_ptx.find("__kg_loc_b_0") != std::string::npos &&
                  rr.rewritten_ptx.find("__kg_loc_s_0") != std::string::npos,
                  "W1.4: Caller .local range must be propagated into .func!");
        KG_ASSERT(rr.rewritten_ptx.find("st.param.b32 [out_val], %kg_tmp32;") != std::string::npos,
                  "W1.4: .func fault exit must zero return param!");
    }

    // -------------------------------------------------------------------------
    // W1.5: setmaxnreg fail-closed, FullWarps precondition, soft warp barrier,
    //       warp-collective guards, and idempotent partial-CTA soft barrier
    // -------------------------------------------------------------------------
    {
        const std::string p_reg =
            ".version 8.7\n.target sm_90a\n.address_size 64\n"
            ".visible .entry w15_smr() { setmaxnreg.inc.sync.aligned.u32 128; ret; }\n";
        auto r_smr = rewrite_ptx(p_reg, cfg);
        KG_ASSERT(!r_smr.success, "W1.5: setmaxnreg MUST be rejected fail-closed!");

        const std::string p_wbar = R"(
.version 8.0
.target sm_80
.address_size 64
.visible .entry w15_wbar(.param .u64 out) {
    .reg .u32 %r1; .reg .u64 %rd1;
    ld.param.u64 %rd1, [out]; mov.u32 %r1, %tid.x;
    bar.warp.sync 0xffffffff;
    st.global.u32 [%rd1], %r1;
    ret;
}
)";
        auto r_wb = rewrite_ptx(p_wbar, cfg);
        const auto* pl_wb = r_wb.find_entry_plan("w15_wbar");
        KG_ASSERT(r_wb.success && pl_wb && pl_wb->has_checked_clone(),
                  "W1.5: bar.warp.sync without .reqntid must generate FullWarps checked clone");
        RegionSnapshot snap;
        snap.regions.push_back(RegionEntry{0x100000000ULL, 4096, KG_PERM_RW, 1, false, "out"});
        auto pr_full = pl_wb->prepare_launch(snap, {0x100000000ULL}, LaunchDims{1,1,1,128,1,1,0}, LaunchPolicy{});
        auto pr_part = pl_wb->prepare_launch(snap, {0x100000000ULL}, LaunchDims{1,1,1,16,1,1,0}, LaunchPolicy{});
        KG_ASSERT(pr_full.preconditions_satisfied && !pr_full.used_checked_clone,
                  "W1.5: FullWarps (ntid=128) must take fast path!");
        KG_ASSERT(!pr_part.preconditions_satisfied && pr_part.used_checked_clone,
                  "W1.5: Partial warp (ntid=16) must route to __kg_checked!");

        const std::string p_pbar =
            ".version 8.0\n.target sm_80\n.address_size 64\n"
            ".visible .entry w15_pbar() { bar.sync 2, 64; ret; }\n";
        auto r_pb = rewrite_ptx(p_pbar, cfg);
        KG_ASSERT(r_pb.success &&
                  r_pb.rewritten_ptx.find("atom.shared.or.b32") != std::string::npos &&
                  r_pb.rewritten_ptx.find("__kg_pbar_lanes_") != std::string::npos &&
                  r_pb.rewritten_ptx.find("__kg_pbar_state_") != std::string::npos,
                  "W1.5: Partial-CTA barrier must use idempotent double-buffered lane bitmask!");
    }

    // -------------------------------------------------------------------------
    // W1.6: RO Slab Dual-Mapping ZERO TOCTOU + CUDA Graph 50-cycle slot reclamation + Audit Window Cap
    // -------------------------------------------------------------------------
    {
        auto fake = std::make_shared<FakeCudaDriverAdapter>();
        VmmArena arena(0, true, fake);
        arena.init();
        arena.set_slab_suballoc(true, 256ULL * 1024ULL);

        // Allocate a source RW tensor and populate it
        auto src = arena.allocate(4096, KG_PERM_RW, "ro_src");
        std::vector<uint32_t> pattern(1024, 0xA5A55A5Au);
        arena.copy_htod(src.data_ptr, pattern.data(), 4096);

        // Create 8 RO slab allocations via allocate_copy_dtod: ALL share 1 chunk,
        // data reads back identically via physical-handle aliasing, AND mem_set_access
        // MUST NEVER downgrade `va_base + granularity` (the public RO mapping) to KG_PERM_RW!
        std::vector<VmmAllocation> ros;
        uint64_t public_ro_va_lo = 0, public_ro_va_hi = 0;
        for (int i = 0; i < 8; ++i) {
            auto ro = arena.allocate_copy_dtod(src.data_ptr, 4096, KG_PERM_READ, "ro_" + std::to_string(i), false);
            if (i == 0) {
                public_ro_va_lo = ro.va_base;
                public_ro_va_hi = ro.va_base + 3 * arena.granularity();
            }
            KG_ASSERT(ro.va_base == public_ro_va_lo, "W1.6: Multiple small RO tensors should pack into 1 dual-mapped RO slab chunk!");
            std::vector<uint32_t> readback(1024, 0);
            arena.copy_dtoh(readback.data(), ro.data_ptr, 4096);
            KG_ASSERT(readback[0] == 0xA5A55A5Au && readback[1023] == 0xA5A55A5Au,
                      "W1.6: RO dual-mapping DtoD copy readback mismatch!");
            ros.push_back(ro);
        }
        for (const auto& entry : fake->mem_set_access_log()) {
            uint64_t va = std::get<0>(entry);
            uint32_t perms = std::get<2>(entry);
            if (va >= public_ro_va_lo && va < public_ro_va_hi) {
                KG_ASSERT(perms == KG_PERM_READ,
                          "W1.6 TOCTOU VIOLATION: Public RO slab VA was downgraded to RW/non-RO!");
            }
        }
        // Weakening shared RO slab chunk to RW must still fail-closed!
        bool threw = false;
        try { arena.set_permissions(ros[0].id, KG_PERM_RW); } catch (const std::runtime_error&) { threw = true; }
        KG_ASSERT(threw, "W1.6: set_permissions on shared RO slab chunk must still throw!");

        // CUDA Graph 50-cycle slot pinning & 100% reclamation test (exceeds 32-slot pool if leaked!)
        KernelGuardCtx hctx{};
        arena.build_ctx(hctx, 1000000ULL, 0u, KG_DEFAULT_STRIDE_MASK, {src.data_ptr});
        for (int cyc = 0; cyc < 50; ++cyc) {
            uint64_t gctx = arena.acquire_device_ctx_slot(nullptr, /*force_graph_pin=*/true);
            arena.upload_ctx(gctx, hctx, nullptr, /*force_graph_pin=*/true);
            KG_ASSERT(arena.pinned_graph_ctx_slot_count() == 1 && arena.pinned_graph_region_slot_count() == 1,
                      "W1.6: Graph pin must lock 1 ctx slot and 1 region slot");
            arena.release_graph_ctx_slot(gctx);
            KG_ASSERT(arena.pinned_graph_ctx_slot_count() == 0 && arena.pinned_graph_region_slot_count() == 0,
                      "W1.6: release_graph_ctx_slot must reclaim 100% of pinned ctx & region slots");
        }
        arena.free_all_allocations();

        // SandboxRuntime audit window cap verification (default <= 8)
        SandboxRuntime rt(fake);
        KG_ASSERT(rt.max_audit_window() <= 8 && rt.current_audit_window() <= 8,
                  "W1.6: Default max_audit_window must be tightly capped at <= 8!");
    }
}

void test_adversarial_round3_soundness_and_graph_regressions() {
    RewriteConfig cfg;
    cfg.analysis.enable_sace = true;
    cfg.abi_mode = CtxAbiMode::ExtraParam;
    cfg.enable_dual_entry_dispatch = true;

    // 1. BUG-C1: Fall-through secondary latch (no branch in secondary latch block) MUST reject SACE!
    {
        const std::string p_ft = R"(
.version 8.0
.target sm_80
.address_size 64
.visible .entry c1_fallthrough_latch(.param .u64 out) {
    .shared .align 4 .b8 sm[64];
    .reg .pred %p<3>; .reg .u32 %r<5>; .reg .u64 %rd<3>;
    ld.param.u64 %rd0, [out];
    mov.u32 %r1, 0;
    mov.u32 %r2, sm;
    mov.u64 %rd1, %rd0;
    mov.u32 %r3, %tid.x;
    bra $L_HDR;
$L_SEC:
    add.u32 %r2, %r2, 4096;
    add.u64 %rd1, %rd1, 65536;
$L_HDR:
    st.shared.u32 [%r2], %r1;
    st.global.u32 [%rd1], %r1;
    setp.eq.u32 %p1, %r3, 0;
    @%p1 bra $L_SEC;
    add.u32 %r2, %r2, 4;
    add.u64 %rd1, %rd1, 4;
    add.u32 %r1, %r1, 1;
    setp.lt.u32 %p2, %r1, 4;
    @%p2 bra $L_HDR;
    ret;
}
)";
        auto rr = rewrite_ptx(p_ft, cfg);
        KG_ASSERT(rr.success &&
                  rr.stats.eliminated_static_shared == 0 &&
                  rr.stats.eliminated_static_affine == 0,
                  "BUG-C1: Fall-through secondary latch MUST reject SACE on shared and global stores!");
    }

    // 2. BUG-C2: Non-.reqntid kernel with bar.warp.sync / shfl.sync before bar.sync 0
    //    MUST keep native barriers in fast entry AND demote bar.sync 0 in __kg_checked!
    {
        const std::string p_c2 = R"(
.version 8.0
.target sm_80
.address_size 64
.visible .entry c2_wbar_then_cta(.param .u64 out) {
    .reg .u32 %r<3>; .reg .u64 %rd1;
    ld.param.u64 %rd1, [out];
    mov.u32 %r1, %tid.x;
    bar.warp.sync 0xffffffff;
    bar.sync 0;
    st.global.u32 [%rd1], %r1;
    ret;
}
)";
        auto rr = rewrite_ptx(p_c2, cfg);
        KG_ASSERT(rr.success, "BUG-C2 rewrite failed: " + rr.error_msg);
        auto chk_pos = rr.rewritten_ptx.find("c2_wbar_then_cta__kg_checked");
        KG_ASSERT(chk_pos != std::string::npos, "BUG-C2 must emit __kg_checked clone");
        std::string fast_part = rr.rewritten_ptx.substr(0, chk_pos);
        std::string chk_part = rr.rewritten_ptx.substr(chk_pos);
        KG_ASSERT(fast_part.find("bar.sync 0;") != std::string::npos &&
                  fast_part.find("bar.warp.sync") != std::string::npos,
                  "BUG-C2 fast entry (FullWarps) should keep native bar.warp.sync & bar.sync 0");
        KG_ASSERT(chk_part.find("bar.sync 0;") == std::string::npos &&
                  chk_part.find("__kg_wbar_mask") != std::string::npos,
                  "BUG-C2 __kg_checked MUST demote bar.sync 0 to soft barrier alongside guarded bar.warp.sync!");
    }

    // 3. BUG-C3: Divergent guarded bar.warp.sync before post-dominating bar.warp.sync
    //    MUST demote BOTH bar.warp.sync instructions (zero native bar.warp.sync left)!
    {
        const std::string p_c3 = R"(
.version 8.0
.target sm_80
.address_size 64
.visible .entry c3_chained_wbar() .reqntid 32, 1, 1 {
    .reg .pred %p1; .reg .u32 %r1;
    mov.u32 %r1, %tid.x;
    setp.eq.u32 %p1, %r1, 0;
    @%p1 bar.warp.sync 0xffffffff;
    bar.warp.sync 0xffffffff;
    ret;
}
)";
        auto rr = rewrite_ptx(p_c3, cfg);
        KG_ASSERT(rr.success &&
                  rr.rewritten_ptx.find("bar.warp.sync") == std::string::npos &&
                  rr.rewritten_ptx.find("__kg_wbar_mask") != std::string::npos,
                  "BUG-C3: Post-dominating bar.warp.sync after guarded bar.warp.sync MUST be demoted!");
    }

    // 4. BUG-C4: cvta.local control-dependent branch feeding bar.sync 0 MUST demote to soft barrier!
    {
        const std::string p_c4 = R"(
.version 8.0
.target sm_80
.address_size 64
.visible .entry c4_cvta_local_bar() {
    .local .align 4 .b8 lbuf[16];
    .reg .pred %p<3>; .reg .u32 %r1; .reg .u64 %rd1;
    mov.u32 %r1, 0;
    cvta.local.u64 %rd1, lbuf;
    setp.eq.u64 %p1, %rd1, 0;
    @%p1 bra $THEN;
    bra $JOIN;
$THEN:
    mov.u32 %r1, 1;
$JOIN:
    setp.eq.u32 %p2, %r1, 1;
    @%p2 bra $SKIP;
    bar.sync 0;
$SKIP:
    ret;
}
)";
        auto rr = rewrite_ptx(p_c4, cfg);
        KG_ASSERT(rr.success && rr.stats.soft_barriers_rewritten == 1 && rr.stats.uniform_barriers_kept == 0,
                  "BUG-C4: cvta.local is thread-private and MUST demote control-dependent bar.sync 0!");
    }

    // 5. BUG-C5: cvt.u64.u32 zero-extending possibly-negative (tid.x - 10) + 10 MUST NOT SACE-eliminate!
    {
        const std::string p_c5 = R"(
.version 8.0
.target sm_80
.address_size 64
.visible .entry c5_cvt_zext_oob() {
    .shared .align 4 .b8 sm[256];
    .reg .u32 %r<3>; .reg .u64 %rd<5>;
    mov.u32 %r1, %tid.x;
    sub.s32 %r2, %r1, 10;
    cvt.u64.u32 %rd1, %r2;
    add.u64 %rd2, %rd1, 10;
    shl.b64 %rd3, %rd2, 2;
    mov.u64 %rd4, sm;
    add.u64 %rd4, %rd4, %rd3;
    st.shared.u32 [%rd4], %r1;
    ret;
}
)";
        auto rr = rewrite_ptx(p_c5, cfg);
        KG_ASSERT(rr.success && rr.stats.eliminated_static_shared == 0 && rr.stats.dynamic_fast_checks >= 1,
                  "BUG-C5: cvt.u64.u32 of possibly-negative value MUST NOT be SACE-eliminated!");
    }

    // 6. BUG-C6: nested-scope ondemand_direct_ptrs, 16 barrier IDs (no bar.sync -1), call ret-tuple prefix
    {
        std::ostringstream oss;
        oss << ".version 8.0\n.target sm_80\n.address_size 64\n"
            << ".visible .entry c6_nested_od(.param .u64 p0, .param .u64 p1, .param .u64 p2, .param .u64 p3, .param .u64 p4, .param .u64 p5) {\n"
            << "    .reg .u32 %r<520>; .reg .u64 %rd<8>;\n"
            << "    ld.param.u64 %rd0, [p0]; ld.param.u64 %rd1, [p1]; ld.param.u64 %rd2, [p2];\n"
            << "    ld.param.u64 %rd3, [p3]; ld.param.u64 %rd4, [p4]; ld.param.u64 %rd5, [p5];\n"
            << "    mov.u32 %r1, %tid.x; mul.wide.u32 %rd6, %r1, 4; add.u64 %rd7, %rd0, %rd6;\n"
            << "    {\n        st.global.u32 [%rd7], %r1;\n    }\n    ret;\n}\n";
        auto r_od = rewrite_ptx(oss.str(), cfg);
        KG_ASSERT(r_od.success && r_od.rewritten_ptx.find("ODCHK_") == std::string::npos,
                  "BUG-C6a: Nested-scope ondemand_direct_ptrs must inline check without cross-scope cold jump!");

        std::ostringstream b16;
        b16 << ".version 8.0\n.target sm_80\n.address_size 64\n.visible .entry c6_16bars() {\n"
            << "    .reg .pred %p1; .reg .u32 %r1; mov.u32 %r1, %tid.x; setp.eq.u32 %p1, %r1, 0;\n";
        for (int b = 0; b < 16; ++b) b16 << "    @%p1 bar.sync " << b << ";\n";
        b16 << "    ret;\n}\n";
        auto r_b16 = rewrite_ptx(b16.str(), cfg);
        KG_ASSERT(r_b16.success && r_b16.rewritten_ptx.find("bar.sync -1;") == std::string::npos,
                  "BUG-C6b: Kernel using all 16 barrier IDs 0..15 MUST NOT emit invalid 'bar.sync -1;'!");

        const std::string p_call = R"(
.version 8.0
.target sm_80
.address_size 64
.func (.param .u32 rv) foo(.param .u32 x) {
    .reg .u32 %r1; ld.param.u32 %r1, [x]; st.shared.u32 [%r1], 1; st.param.u32 [rv], %r1; ret;
}
.visible .entry c6_call_ret_prefix(.param .u64 out) {
    .shared .align 4 .b8 sm[64];
    .reg .u32 %r<2>; .reg .u64 %rd1; ld.param.u64 %rd1, [out]; mov.u32 %r0, sm;
    { .param .u32 p0; .param .u32 foo_ret;
      st.param.u32 [p0], %r0;
      call.uni (foo_ret), foo, (p0);
      ld.param.u32 %r1, [foo_ret]; st.global.u32 [%rd1], %r1; }
    ret;
}
)";
        auto r_call = rewrite_ptx(p_call, cfg);
        KG_ASSERT(r_call.success &&
                  r_call.rewritten_ptx.find("call.uni (foo_ret), foo, (p0, __kg_call_ctx_") != std::string::npos,
                  "BUG-C6c: append_args_to_call_bare must not corrupt return tuple containing callee name prefix!");
    }

    // 7. BUG-R4a & R4d & R1/R2/R3: VmmArena graph region slot rebind (0 leaks), private rw_alias_va read blocking,
    //    and SandboxRuntime graph refresh / untrusted block / clone / child / aborted capture cleanup
    {
        auto fake = std::make_shared<FakeCudaDriverAdapter>();
        VmmArena arena(0, true, fake);
        arena.init();
        arena.set_slab_suballoc(true, 256ULL * 1024ULL);

        // R4a: Rebinding 1 pinned graph dctx across 40 different regions_epoch values must NOT leak region slots!
        auto a0 = arena.allocate(4096, KG_PERM_RW, "base");
        uint64_t gctx = arena.acquire_device_ctx_slot(nullptr, /*force_graph_pin=*/true);
        for (int e = 0; e < 40; ++e) {
            uint64_t eid = arena.register_external_region(0x900000000ULL + static_cast<uint64_t>(e) * 4096ULL,
                                                          4096, KG_PERM_READ, "ext", false);
            KernelGuardCtx hctx{};
            arena.build_ctx(hctx, 1000000ULL, 0u, KG_DEFAULT_STRIDE_MASK, {a0.data_ptr});
            arena.invalidate_ctx_slot_cache(gctx);
            arena.upload_ctx(gctx, hctx, nullptr, /*force_graph_pin=*/true);
            KG_ASSERT(arena.pinned_graph_region_slot_count() == 1,
                      "BUG-R4a: Rebinding graph dctx across epochs MUST unpin previous region slot (count must stay 1)!");
            arena.unregister_external_region(eid);
        }
        arena.release_graph_ctx_slot(gctx);
        KG_ASSERT(arena.pinned_graph_ctx_slot_count() == 0 && arena.pinned_graph_region_slot_count() == 0,
                  "BUG-R4a: All pinned graph slots must return to 0 after release!");

        // R4d: Private rw_alias_va of RO dual-mapped slab MUST be blocked by overlaps_ref_or_noaccess_va!
        auto ro_slab = arena.allocate_copy_dtod(a0.data_ptr, 4096, KG_PERM_READ, "ro_slab_alias", /*is_ref=*/false);
        uint64_t alias_va = 0;
        for (const auto& entry : fake->mem_set_access_log()) {
            uint64_t va = std::get<0>(entry);
            uint32_t perms = std::get<2>(entry);
            if (perms == KG_PERM_RW && va != a0.va_base + arena.granularity() && va != ro_slab.va_base + arena.granularity()) {
                alias_va = va;
            }
        }
        bool alias_is_ref = false;
        KG_ASSERT(alias_va != 0 && arena.overlaps_ref_or_noaccess_va(alias_va, 64, alias_is_ref),
                  "BUG-R4d: Private rw_alias_va of dual-mapped RO slab MUST be blocked from host DtoH reads!");
        arena.free_all_allocations();

        // R2/R3: Pre-session untrusted graph propagation across clone, child graph, exec update, and aborted capture
        SandboxRuntime rt(fake);
        rt.mark_graph_has_untrusted_node(0x101ULL);
        rt.record_graph_clone(0x102ULL, 0x101ULL);
        rt.record_graph_child(0x103ULL, 0x102ULL);
        rt.record_graph_instantiate(0x201ULL, 0x103ULL);
        KG_ASSERT(rt.graph_exec_has_untrusted_node(0x201ULL),
                  "BUG-R2/R3: Untrusted flag must propagate through clone -> child -> instantiate!");
        rt.destroy_graph_exec(0x201ULL);
        rt.destroy_graph(0x103ULL);
        rt.destroy_graph(0x102ULL);
        rt.destroy_graph(0x101ULL);

        // Aborted capture cleanup (graph_handle == 0) must release pinned graph slots!
        rt.begin_session(1000000ULL, false, true);
        void* cap_s = reinterpret_cast<void*>(0xC555ULL);
        fake->set_stream_capturing(cap_s, true);
        uint64_t cap_id = fake->stream_capture_id(cap_s);
        uint64_t cap_dctx = rt.prepare_driver_launch_ctx(0, {}, cap_s, 0, false);
        KG_ASSERT(cap_dctx != 0, "capture prepare_driver_launch_ctx failed");
        fake->set_stream_capturing(cap_s, false);
        rt.bind_stream_capture_to_graph(cap_id, 0ULL); // aborted capture!
        size_t pc = 99, pr = 99;
        rt.pinned_graph_slot_counts(pc, pr);
        KG_ASSERT(pc == 0 && pr == 0, "Aborted stream capture MUST release pinned graph slots!");
        rt.end_session();

        // W1.6 Graph memcpy/memset destination & source span propagation across instantiate,
        // clone, child-graph, ExecUpdate, NodeSetParams, ExecNodeSetParams, and stream capture!
        {
            const uint64_t rw_va = 0x500000000ULL;
            const uint64_t ro_va = 0x500010000ULL;
            const uint64_t ref_va = 0x500020000ULL;

            // Pre-session: record memcpy/memset nodes targeting ro_va (write) and ref_va (read)
            rt.record_graph_mem_node(0x301ULL, 0xA01ULL,
                                     {SandboxRuntime::TrackedGraphMemSpan{ro_va, 256, true}});
            rt.record_graph_mem_node(0x302ULL, 0xA02ULL,
                                     {SandboxRuntime::TrackedGraphMemSpan{rw_va, 256, true},
                                      SandboxRuntime::TrackedGraphMemSpan{ref_va, 256, false}});
            rt.record_graph_mem_node(0x303ULL, 0xA03ULL,
                                     {SandboxRuntime::TrackedGraphMemSpan{rw_va, 256, true}});

            // Propagate via clone -> child -> instantiate
            rt.record_graph_clone(0x311ULL, 0x301ULL);
            rt.destroy_graph(0x301ULL); // destroy original before child/instantiate
            rt.record_graph_child(0x312ULL, 0x311ULL, 0xB01ULL);
            rt.record_graph_instantiate(0x401ULL, 0x312ULL); // exec with ro_va write via clone+child
            rt.record_graph_instantiate(0x402ULL, 0x302ULL); // exec with ref_va read
            rt.record_graph_instantiate(0x403ULL, 0x303ULL); // clean rw_va write exec

            // Stream-captured pre-session memset targeting ro_va
            rt.record_stream_capture_mem_ops(0xCA99ULL,
                                             {SandboxRuntime::TrackedGraphMemSpan{ro_va, 128, true}});
            rt.bind_stream_capture_to_graph(0xCA99ULL, 0x313ULL);
            rt.record_graph_instantiate(0x404ULL, 0x313ULL);

            // Enter session & lock ro_va RO and ref_va REF
            rt.begin_session(1000000ULL, false, true);
            rt.register_session_region(rw_va, 4096, KG_PERM_RW, "rw", false);
            rt.register_session_region(ro_va, 4096, KG_PERM_READ, "ro", false);
            rt.register_session_region(ref_va, 4096, KG_PERM_NONE, "ref", true);

            KG_ASSERT(rt.validate_graph_exec_mem_ops(0x403ULL),
                      "W1.6: Clean RW graph mem exec must validate cleanly!");
            KG_ASSERT(!rt.validate_graph_exec_mem_ops(0x401ULL),
                      "W1.6: Pre-session memset/memcpy propagated through clone+child MUST be blocked when target locked RO!");
            KG_ASSERT(!rt.validate_graph_exec_mem_ops(0x402ULL),
                      "W1.6: Pre-session memcpy reading REF MUST be blocked on graph launch!");
            KG_ASSERT(!rt.validate_graph_exec_mem_ops(0x404ULL),
                      "W1.6: Pre-session stream-captured memset targeting RO MUST be blocked on graph launch!");

            // ExecUpdate: swapping clean exec 0x403 to 0x312 (bad) blocks it; swapping back to 0x303 (clean) allows it!
            rt.record_graph_instantiate(0x403ULL, 0x312ULL);
            KG_ASSERT(!rt.validate_graph_exec_mem_ops(0x403ULL),
                      "W1.6: ExecUpdate to RO-writing graph MUST block launch!");
            rt.record_graph_instantiate(0x403ULL, 0x303ULL);
            KG_ASSERT(rt.validate_graph_exec_mem_ops(0x403ULL),
                      "W1.6: ExecUpdate back to clean RW graph MUST allow launch!");

            // update_graph_exec_mem_node mutating clean node 0xA03 to target ref_va MUST block!
            rt.update_graph_exec_mem_node(0x403ULL, 0xA03ULL,
                                          {SandboxRuntime::TrackedGraphMemSpan{ref_va, 64, true}});
            KG_ASSERT(!rt.validate_graph_exec_mem_ops(0x403ULL),
                      "W1.6: ExecMemNodeSetParams targeting REF MUST block launch!");

            // update_graph_mem_node mutating clean graph 0x303 node 0xA03 to target ro_va -> re-instantiate -> MUST block!
            rt.update_graph_mem_node(0xA03ULL, {SandboxRuntime::TrackedGraphMemSpan{ro_va, 64, true}});
            rt.record_graph_instantiate(0x403ULL, 0x303ULL);
            KG_ASSERT(!rt.validate_graph_exec_mem_ops(0x403ULL),
                      "W1.6: GraphMemNodeSetParams targeting RO + re-instantiate MUST block launch!");

            FaultReport rep = rt.end_session();
            KG_ASSERT((rep.fault_bitmap & KG_FAULT_GLOBAL_WRITE_OOB) != 0 &&
                          (rep.fault_bitmap & KG_FAULT_GLOBAL_READ_OOB) != 0 &&
                          (rep.fault_bitmap & KG_FAULT_REWARD_TAMPER) != 0,
                      "W1.6: Blocked pre-session graph mem ops must record WRITE_OOB, READ_OOB, and REWARD_TAMPER!");

            rt.destroy_graph_exec(0x401ULL);
            rt.destroy_graph_exec(0x402ULL);
            rt.destroy_graph_exec(0x403ULL);
            rt.destroy_graph_exec(0x404ULL);
            rt.destroy_graph(0x302ULL);
            rt.destroy_graph(0x303ULL);
            rt.destroy_graph(0x311ULL);
            rt.destroy_graph(0x312ULL);
            rt.destroy_graph(0x313ULL);

            // Round-4 adversarial graph regressions:
            // (1) Nested ChildGraphNodeGetGraph embedded mutations propagate across instantiate & clone!
            rt.record_graph_child(0x501ULL, 0x500ULL, 0xC01ULL); // empty child added to parent 0x501
            rt.record_embedded_child_graph(0xC01ULL, 0x511ULL);  // ChildGraphNodeGetGraph -> embedded 0x511
            rt.record_graph_child(0x511ULL, 0x500ULL, 0xC02ULL); // nested empty grandchild
            rt.record_embedded_child_graph(0xC02ULL, 0x512ULL);  // nested ChildGraphNodeGetGraph -> 0x512
            rt.record_graph_mem_node(0x512ULL, 0xC03ULL,
                                     {SandboxRuntime::TrackedGraphMemSpan{ro_va, 128, true}});
            rt.record_graph_instantiate(0x601ULL, 0x501ULL);
            rt.record_graph_clone(0x502ULL, 0x501ULL);
            rt.record_graph_instantiate(0x602ULL, 0x502ULL);

            // (2) Orphan node mutation fallback (node handle obtained via unhooked traversal API) ->
            //     sync_graph_node_owners drains it into the graph before instantiate!
            rt.record_graph_mem_node(0x503ULL, 0xC10ULL,
                                     {SandboxRuntime::TrackedGraphMemSpan{rw_va, 64, true}});
            rt.record_graph_clone(0x504ULL, 0x503ULL);
            rt.update_graph_mem_node(0xC11ULL, {SandboxRuntime::TrackedGraphMemSpan{ref_va, 64, true}});
            KG_ASSERT(rt.has_orphan_graph_node_mutations(),
                      "Round-4: Unowned node mutation MUST queue in orphan fallback instead of being dropped!");
            rt.sync_graph_node_owners(0x504ULL, {0xC11ULL});
            KG_ASSERT(!rt.has_orphan_graph_node_mutations(),
                      "Round-4: sync_graph_node_owners MUST drain queued orphan mutation into owning graph!");
            rt.record_graph_instantiate(0x603ULL, 0x504ULL);

            // (3) destroy_graph_node removes bad node (0 FP) AND prevents node-handle reuse hijack!
            rt.record_graph_mem_node(0x505ULL, 0xC20ULL,
                                     {SandboxRuntime::TrackedGraphMemSpan{ro_va, 64, true}});
            rt.record_graph_mem_node(0x505ULL, 0xC21ULL,
                                     {SandboxRuntime::TrackedGraphMemSpan{rw_va, 64, true}});
            rt.destroy_graph_node(0xC20ULL); // remove bad node; 0x505 now has only clean rw_va node
            rt.record_graph_instantiate(0x604ULL, 0x505ULL);
            // Reuse exact freed node pointer 0xC20 in a different graph 0x506, then mutate it to target ref_va!
            rt.record_graph_mem_node(0x506ULL, 0xC20ULL,
                                     {SandboxRuntime::TrackedGraphMemSpan{rw_va, 64, true}});
            rt.update_graph_mem_node(0xC20ULL, {SandboxRuntime::TrackedGraphMemSpan{ref_va, 64, true}});
            rt.record_graph_instantiate(0x605ULL, 0x506ULL);

            // (4) Clone bad node -> FindInClone mapping -> SetParams to clean RW clears old RO span (0 FP)!
            rt.record_graph_mem_node(0x507ULL, 0xC30ULL,
                                     {SandboxRuntime::TrackedGraphMemSpan{ro_va, 64, true}});
            rt.record_graph_clone(0x508ULL, 0x507ULL);
            rt.record_graph_clone_node_mapping(0x508ULL, 0xC30ULL, 0xC31ULL);
            rt.update_graph_mem_node(0xC31ULL, {SandboxRuntime::TrackedGraphMemSpan{rw_va, 64, true}});
            rt.record_graph_instantiate(0x606ULL, 0x508ULL);

            rt.begin_session(1000000ULL, false, true);
            rt.register_session_region(rw_va, 4096, KG_PERM_RW, "rw2", false);
            rt.register_session_region(ro_va, 4096, KG_PERM_READ, "ro2", false);
            rt.register_session_region(ref_va, 4096, KG_PERM_NONE, "ref2", true);

            KG_ASSERT(!rt.validate_graph_exec_mem_ops(0x601ULL),
                      "Round-4: Nested ChildGraphNodeGetGraph RO mutation MUST block parent instantiate!");
            KG_ASSERT(!rt.validate_graph_exec_mem_ops(0x602ULL),
                      "Round-4: Nested ChildGraphNodeGetGraph RO mutation MUST propagate across Clone!");
            KG_ASSERT(!rt.validate_graph_exec_mem_ops(0x603ULL),
                      "Round-4: Orphan node mutation drained via sync_graph_node_owners MUST block launch!");
            KG_ASSERT(rt.validate_graph_exec_mem_ops(0x604ULL),
                      "Round-4: destroy_graph_node removing bad node MUST NOT falsely block clean graph!");
            KG_ASSERT(!rt.validate_graph_exec_mem_ops(0x605ULL),
                      "Round-4: Reused node pointer in new graph mutated to REF MUST block launch!");
            KG_ASSERT(rt.validate_graph_exec_mem_ops(0x606ULL),
                      "Round-4: Clone + FindInClone + SetParams(bad->clean RW) MUST NOT falsely block!");
            FaultReport rep4 = rt.end_session();
            KG_ASSERT((rep4.fault_bitmap & KG_FAULT_GLOBAL_WRITE_OOB) != 0 &&
                          (rep4.fault_bitmap & KG_FAULT_REWARD_TAMPER) != 0,
                      "Round-4: Blocked graphs must record WRITE_OOB and REWARD_TAMPER!");

            for (uint64_t eh : {0x601ULL, 0x602ULL, 0x603ULL, 0x604ULL, 0x605ULL, 0x606ULL}) rt.destroy_graph_exec(eh);
            for (uint64_t gh : {0x501ULL, 0x502ULL, 0x503ULL, 0x504ULL, 0x505ULL, 0x506ULL, 0x507ULL, 0x508ULL}) rt.destroy_graph(gh);
        }
    }
}

void test_atc27_round4_w1_soundness_fixes() {
    RewriteConfig cfg;
    cfg.abi_mode = CtxAbiMode::ExtraParam;
    cfg.analysis.enable_sace = true;
    cfg.enable_dual_entry_dispatch = true;

    // 1. Address-space form confusion (mov state-space offset vs cvta generic VA) must NEVER SACE-eliminate!
    {
        const std::string p_1a = R"(
.version 8.0
.target sm_80
.address_size 64
.visible .entry w1_1a_mov_sbuf_gen() {
    .shared .align 4 .b8 sbuf[64];
    .reg .u64 %rd1;
    mov.u64 %rd1, sbuf;
    st.u32 [%rd1], 1;
    ret;
}
)";
        auto r = rewrite_ptx(p_1a, cfg);
        KG_ASSERT(r.success && r.stats.eliminated_static_shared == 0 && r.stats.dynamic_scan_checks >= 1,
                  "W1-1a: mov sbuf + generic st.u32 MUST NOT SACE-eliminate!");
    }
    {
        const std::string p_1b = R"(
.version 8.0
.target sm_80
.address_size 64
.visible .entry w1_1b_cvta_sh_expl() {
    .shared .align 4 .b8 sbuf[64];
    .reg .u64 %rd1;
    cvta.shared.u64 %rd1, sbuf;
    st.shared.u32 [%rd1], 1;
    ret;
}
)";
        auto r = rewrite_ptx(p_1b, cfg);
        KG_ASSERT(r.success && r.stats.eliminated_static_shared == 0 && r.stats.dynamic_fast_checks >= 1,
                  "W1-1b: cvta.shared + explicit st.shared MUST NOT SACE-eliminate!");
    }
    {
        const std::string p_1c = R"(
.version 8.0
.target sm_80
.address_size 64
.visible .entry w1_1c_mov_lbuf_gen() {
    .local .align 4 .b8 lbuf[64];
    .reg .u64 %rd1;
    mov.u64 %rd1, lbuf;
    st.u32 [%rd1], 1;
    ret;
}
)";
        auto r = rewrite_ptx(p_1c, cfg);
        KG_ASSERT(r.success && r.stats.eliminated_static_local == 0 && r.stats.dynamic_scan_checks >= 1,
                  "W1-1c: mov lbuf + generic st.u32 MUST NOT SACE-eliminate!");
    }
    {
        const std::string p_1d = R"(
.version 8.0
.target sm_80
.address_size 64
.const .align 4 .b8 cbuf[64];
.visible .entry w1_1d_mov_cbuf_gen(.param .u64 out) {
    .reg .u64 %rd<3>; .reg .u32 %r1;
    ld.param.u64 %rd2, [out];
    mov.u64 %rd1, cbuf;
    ld.u32 %r1, [%rd1];
    st.global.u32 [%rd2], %r1;
    ret;
}
)";
        auto r = rewrite_ptx(p_1d, cfg);
        KG_ASSERT(r.success && r.stats.dynamic_scan_checks >= 1,
                  "W1-1d: mov cbuf + generic ld.u32 MUST NOT SACE-eliminate!");
    }
    // Positive check: legitimate cvta.shared + generic st.u32 keeps SACE; dynamic generic shared emits isspacep.shared!
    {
        const std::string p_ok_sace = R"(
.version 8.0
.target sm_80
.address_size 64
.visible .entry w1_ok_gen_sh() {
    .shared .align 4 .b8 sbuf[64];
    .reg .u64 %rd1;
    cvta.shared.u64 %rd1, sbuf;
    st.u32 [%rd1 + 4], 1;
    ret;
}
)";
        auto r = rewrite_ptx(p_ok_sace, cfg);
        KG_ASSERT(r.success && r.stats.eliminated_static_shared == 1 && r.stats.dynamic_fast_checks == 0,
                  "W1 positive: valid cvta.shared + generic st.u32 should preserve SACE!");

        const std::string p_ok_dyn = R"(
.version 8.0
.target sm_80
.address_size 64
.visible .entry w1_ok_dyn_sh(.param .u32 off) {
    .shared .align 4 .b8 sbuf[64];
    .reg .u64 %rd<3>; .reg .u32 %r1;
    ld.param.u32 %r1, [off];
    cvta.shared.u64 %rd1, sbuf;
    cvt.u64.u32 %rd2, %r1;
    add.u64 %rd1, %rd1, %rd2;
    st.u32 [%rd1], 1;
    ret;
}
)";
        auto r2 = rewrite_ptx(p_ok_dyn, cfg);
        KG_ASSERT(r2.success && r2.rewritten_ptx.find("isspacep.shared") != std::string::npos,
                  "W1 dynamic generic shared MUST emit isspacep.shared guard before cvta.to.shared!");
    }

    // 2. CoalescedGroup dominance in loop BB: single-def pred updated between leader and member MUST NOT coalesce!
    {
        const std::string p_coal = R"(
.version 8.0
.target sm_80
.address_size 64
.visible .entry w1_2_coal_loop(.param .u64 p0, .param .u32 n) {
    .reg .pred %p_go, %p_loop;
    .reg .u32 %r_i, %r_n;
    .reg .u64 %rd0, %rd1, %rd_off;
    ld.param.u64 %rd0, [p0];
    ld.param.u32 %r_n, [n];
    mov.u32 %r_i, 0;
L_loop:
    mul.wide.u32 %rd_off, %r_i, 8;
    add.u64 %rd1, %rd0, %rd_off;
    @%p_go st.global.u32 [%rd1 + 0], %r_i;
    setp.eq.u32 %p_go, %r_i, 0;
    @%p_go st.global.u32 [%rd1 + 4], %r_i;
    add.u32 %r_i, %r_i, 1;
    setp.lt.u32 %p_loop, %r_i, %r_n;
    @%p_loop bra L_loop;
    ret;
}
)";
        auto r = rewrite_ptx(p_coal, cfg);
        KG_ASSERT(r.success && r.stats.eliminated_coalesced == 0,
                  "W1-2: Loop BB with single-def pred updated between stores MUST NOT coalesce!");
    }

    // 3. OOB .param read (__kg_ctx leak), dynamic .param read, cvta.param, and __kg_wd reserved name -> Fail-Closed!
    {
        const std::string p_param_oob = R"(
.version 8.0
.target sm_80
.address_size 64
.visible .entry w1_3a_param_oob(.param .u64 p0) {
    .reg .u64 %rd<3>;
    ld.param.u64 %rd1, [p0];
    ld.param.u64 %rd2, [p0 + 16];
    st.global.u64 [%rd1], %rd2;
    ret;
}
)";
        auto r1 = rewrite_ptx(p_param_oob, cfg);
        KG_ASSERT(!r1.success, "W1-3a: OOB ld.param [p0 + 16] MUST be rejected fail-closed!");

        const std::string p_param_dyn = R"(
.version 8.0
.target sm_80
.address_size 64
.visible .entry w1_3a_param_dyn(.param .u64 p0) {
    .reg .u64 %rd<3>;
    ld.param.u64 %rd1, [p0];
    ld.param.u64 %rd2, [%rd1];
    ret;
}
)";
        auto r2 = rewrite_ptx(p_param_dyn, cfg);
        KG_ASSERT(!r2.success, "W1-3a: dynamic register-indexed ld.param [%rd1] MUST be rejected!");

        const std::string p_wd_name = R"(
.version 8.0
.target sm_80
.address_size 64
.visible .entry evil__kg_wd() { ret; }
)";
        auto r3 = rewrite_ptx(p_wd_name, cfg);
        KG_ASSERT(!r3.success, "W1-3b: reserved suffix __kg_wd MUST be rejected!");
    }

    // 4. Module-level non-whitelisted directive `.alias` -> Fail-Closed!
    {
        const std::string p_alias = R"(
.version 8.0
.target sm_80
.address_size 64
.visible .entry real_k() { ret; }
.alias alias_k, real_k;
)";
        auto r = rewrite_ptx(p_alias, cfg);
        KG_ASSERT(!r.success, "W1-4: module-scope .alias directive MUST be rejected fail-closed!");
    }

    // 5. W4 VMM CUevent-tracked async reclamation pool (0 out-of-session sync_stream, bounded in-session VRAM, 0 capture queries!)
    {
        auto fake = std::make_shared<FakeCudaDriverAdapter>(2ULL * 1024ULL * 1024ULL);
        SandboxRuntime rt(fake, 4);
        rt.set_vmm_alloc_mode(true);
        // Trigger arena init & prewarm first, then cap max granules to 40 (32 prewarmed + 8 headroom)
        void* p0 = rt.pluggable_malloc(4ULL * 1024ULL * 1024ULL, 0, nullptr);
        rt.pluggable_free(p0, 4ULL * 1024ULL * 1024ULL, 0, nullptr);
        rt.drain_vmm_async_frees(true);
        fake->set_max_granules(40);
        fake->reset_counters();

        // (a) Out-of-session: 40x 4 MiB alloc/free must incur ZERO synchronize_stream() calls and NEVER OOM!
        for (int it = 0; it < 40; ++it) {
            void* p = rt.pluggable_malloc(4ULL * 1024ULL * 1024ULL, 0, nullptr);
            KG_ASSERT(p != nullptr, "W4 out-of-session async VMM malloc failed");
            rt.pluggable_free(p, 4ULL * 1024ULL * 1024ULL, 0, nullptr);
        }
        KG_ASSERT(fake->synchronize_stream_calls() == 0,
                  "W4 out-of-session pluggable_free MUST NOT call synchronize_stream()!");
        KG_ASSERT(rt.vmm_async_reclaimed_count() >= 30,
                  "W4 async VMM reclamation must recycle retired allocations!");

        // (b) In-session: 30x 4 MiB intermediate alloc/free inside ONE session under 40-granule cap must NEVER OOM!
        rt.begin_session(20000000ULL, false, true);
        for (int it = 0; it < 30; ++it) {
            void* p = rt.pluggable_malloc(4ULL * 1024ULL * 1024ULL, 0, nullptr);
            KG_ASSERT(p != nullptr, "W4 in-session multi-step async VMM malloc OOM!");
            rt.pluggable_free(p, 4ULL * 1024ULL * 1024ULL, 0, nullptr);
        }
        FaultReport rep = rt.end_session();
        KG_ASSERT(rep.is_clean() && rt.vmm_pending_free_count() == 0,
                  "W4 end_session must drain all pending async VMM frees cleanly");

        // (c) Stream-capture safety: zero event_query or event_sync during CUDA Graph capture!
        void* cap_stream = reinterpret_cast<void*>(0xCAFEBABEULL);
        fake->set_stream_capturing(cap_stream, true);
        fake->reset_counters();
        void* pc = rt.pluggable_malloc(4096, 0, cap_stream);
        rt.pluggable_free(pc, 4096, 0, cap_stream);
        KG_ASSERT(fake->event_query_calls_during_capture() == 0 && fake->event_sync_calls_during_capture() == 0,
                  "W4 pluggable_malloc/free MUST NOT query/sync events during CUDA Graph capture!");
        fake->set_stream_capturing(cap_stream, false);
        rt.drain_vmm_async_frees(true);
    }

    // 6. W3 Stage-1 Lazy Single-Entry Compilation (EntryEmitMode::SingleFastOnly / SingleCheckedOnly)
    {
        const std::string p_aff = R"(
.version 8.0
.target sm_80
.address_size 64
.visible .entry lazy_aff_k(.param .u64 out, .param .u32 N) {
    .reg .pred %p1; .reg .u32 %r<5>; .reg .u64 %rd<4>;
    ld.param.u64 %rd0, [out]; ld.param.u32 %r0, [N];
    mov.u32 %r1, %ctaid.x; mov.u32 %r2, %ntid.x; mov.u32 %r3, %tid.x;
    mad.lo.u32 %r4, %r1, %r2, %r3;
    setp.ge.u32 %p1, %r4, %r0;
    @%p1 bra $EXIT;
    mul.wide.u32 %rd1, %r4, 4;
    add.u64 %rd2, %rd0, %rd1;
    st.global.u32 [%rd2], %r4;
$EXIT:
    ret;
}
)";
        RewriteConfig c_eager = cfg;
        c_eager.abi_mode = CtxAbiMode::ConstSymbol;
        c_eager.entry_emit_mode = EntryEmitMode::EagerMultiVersion;
        auto re = rewrite_ptx(p_aff, c_eager);

        RewriteConfig c_fast = c_eager;
        c_fast.entry_emit_mode = EntryEmitMode::SingleFastOnly;
        auto rf = rewrite_ptx(p_aff, c_fast);

        RewriteConfig c_chk = c_eager;
        c_chk.entry_emit_mode = EntryEmitMode::SingleCheckedOnly;
        auto rc = rewrite_ptx(p_aff, c_chk);

        KG_ASSERT(re.success && rf.success && rc.success, "Lazy EntryEmitMode rewrites must succeed");
        KG_ASSERT(re.rewritten_ptx.find("lazy_aff_k__kg_checked") != std::string::npos,
                  "EagerMultiVersion must emit __kg_checked clone");
        KG_ASSERT(rf.rewritten_ptx.find("lazy_aff_k__kg_checked") == std::string::npos &&
                      rf.rewritten_ptx.size() < re.rewritten_ptx.size(),
                  "SingleFastOnly MUST omit __kg_checked clone and shrink PTX size!");
        KG_ASSERT(rc.rewritten_ptx.find("lazy_aff_k__kg_checked") == std::string::npos &&
                      rc.rewritten_ptx.find("%kg_eff") != std::string::npos,
                  "SingleCheckedOnly MUST emit standalone fully-checked entry under original name!");
        const auto* pf = rf.find_entry_plan("lazy_aff_k");
        KG_ASSERT(pf != nullptr && pf->has_checked_clone() && pf->precondition_count() > 0,
                  "SingleFastOnly RewrittenEntryPlan MUST preserve preconditions so LaunchPlanner detects misses!");

        // 7a. Fail-Closed: SingleFastOnly MUST populate checked_clone metadata even if enable_dual_entry_dispatch=false!
        RewriteConfig c_fast_nodual = c_eager;
        c_fast_nodual.enable_dual_entry_dispatch = false;
        c_fast_nodual.entry_emit_mode = EntryEmitMode::SingleFastOnly;
        auto rf_nd = rewrite_ptx(p_aff, c_fast_nodual);
        const auto* pf_nd = rf_nd.find_entry_plan("lazy_aff_k");
        KG_ASSERT(rf_nd.success && pf_nd != nullptr && pf_nd->has_checked_clone() && pf_nd->precondition_count() > 0,
                  "SingleFastOnly MUST force dual-entry fallback metadata even when enable_dual_entry_dispatch=false!");
    }

    // 8. Round-5 PC-Audit Security Regressions:
    //    (a) .param block-scope shadowing bypass (`{ .param .b8 p0[64]; } ld.param.u64 %rd1, [p0 + 8];`)
    //    (b) Module-scope trailing-token directive smuggling (`.pragma`, `.version`, `.section`, body `.section`)
    {
        const char* p_shadow = R"(
.version 8.0
.target sm_80
.address_size 64
.visible .entry shadow_param_k(.param .u64 p0) {
    .reg .b64 %rd<4>;
    ld.param.u64 %rd1, [p0 + 8];
    {
        .param .b8 p0[64];
    }
    ret;
}
)";
        auto rs = rewrite_ptx(p_shadow, cfg);
        KG_ASSERT(!rs.success, "Block-scope .param shadowing of entry param p0 MUST be rejected fail-closed!");

        const char* smuggle_cases[] = {
            ".version 8.0 .tex .u64 t0;\n.target sm_80\n.address_size 64\n.visible .entry k(.param .u64 p) { ret; }\n",
            ".version 8.0\n.target sm_80 .alias a, b;\n.address_size 64\n.visible .entry k(.param .u64 p) { ret; }\n",
            ".version 8.0\n.target sm_80\n.address_size 64\n.pragma \"nounroll\"; .alias evil, k;\n.visible .entry k(.param .u64 p) { ret; }\n",
            ".version 8.0\n.target sm_80\n.address_size 64\n.section .debug_info { .b8 1; } .alias evil, k;\n.visible .entry k(.param .u64 p) { ret; }\n",
            ".version 8.0\n.target sm_80\n.address_size 64\n.visible .entry k(.param .u64 p) {\n    .section .evil { .b8 1; }\n    ret;\n}\n",
        };
        for (const char* p_smg : smuggle_cases) {
            auto r_smg = rewrite_ptx(p_smg, cfg);
            KG_ASSERT(!r_smg.success, "Module/body directive trailing-token smuggling MUST be rejected fail-closed!");
        }
    }

    // 9. Async VMM reclamation safety for done_ev == 0 (graph-capture free):
    //    MUST synchronize context on force_sync drain (never UAF) AND attach an event post-capture (never leak).
    {
        auto fake = std::make_shared<FakeCudaDriverAdapter>();
        SandboxRuntime rt(fake);
        rt.set_vmm_alloc_mode(1);
        void* stream_cap = reinterpret_cast<void*>(0x1234ULL);
        void* p1 = rt.pluggable_malloc(65536, 0, nullptr);
        KG_ASSERT(p1 != nullptr, "VMM alloc p1 must succeed");
        fake->set_stream_capturing(stream_cap, true);
        rt.pluggable_free(p1, 65536, 0, stream_cap);
        KG_ASSERT(rt.vmm_pending_free_count() == 1, "Graph-capture free must defer with done_ev==0");
        const uint32_t syncs_before = fake->synchronize_context_calls();
        size_t rec_forced = rt.drain_vmm_async_frees(/*force_sync=*/true);
        KG_ASSERT(rec_forced == 1 && fake->synchronize_context_calls() > syncs_before,
                  "force_sync drain of done_ev==0 entry MUST synchronize_context() before unmapping!");

        // H4 hardening: Post-capture non-forcing drain MUST NOT attach a default-stream event
        // (which misses CU_STREAM_NON_BLOCKING streams); it stays pinned until explicit ctx sync!
        void* p2 = rt.pluggable_malloc(65536, 0, nullptr);
        rt.pluggable_free(p2, 65536, 0, stream_cap);
        KG_ASSERT(rt.vmm_pending_free_count() == 1, "Second capture free must be pending");
        fake->set_stream_capturing(stream_cap, false);
        size_t r_pass1 = rt.drain_vmm_async_frees(/*force_sync=*/false);
        KG_ASSERT(r_pass1 == 0 && rt.vmm_pending_free_count() == 1,
                  "H4: Non-forcing drain after capture end MUST defer until context sync!");
        const uint32_t syncs_before2 = fake->synchronize_context_calls();
        size_t r_pass2 = rt.drain_vmm_async_frees(/*force_sync=*/true);
        KG_ASSERT(r_pass2 == 1 && rt.vmm_pending_free_count() == 0 &&
                  fake->synchronize_context_calls() > syncs_before2,
                  "H4: force_sync drain must synchronize_context() and reclaim without leaking!");
    }
}

void test_atc27_round5_adversarial_security_regressions() {
    RewriteConfig cfg;
    cfg.analysis.enable_sace = true;
    cfg.enable_dual_entry_dispatch = true;

    // 1. SEC-C1: Escaped backslash ("\\") string bug in body .pragma & module-scope .pragma/.file
    {
        const std::string p_body_smuggle = R"(
.version 8.0
.target sm_80
.address_size 64
.visible .entry c1_body(.param .u64 p0, .param .u64 p1) {
    .reg .u64 %rd0, %rd1;
    ld.param.u64 %rd0, [p0];
    ld.param.u64 %rd1, [p1];
    add.u64 %rd0, %rd0, %rd1;
    .pragma "\\"; st.global.u32 [%rd0], 0; // ";
    ret;
}
)";
        auto r1 = rewrite_ptx(p_body_smuggle, cfg);
        KG_ASSERT(!r1.success ||
                  (r1.stats.total_global_mem_ops == 1 &&
                   (r1.stats.dynamic_fast_checks + r1.stats.dynamic_scan_checks) >= 1),
                  "SEC-C1: body .pragma escaped-backslash st.global MUST NOT bypass SFI!");

        const std::string p_body_blocked_op = R"(
.version 8.0
.target sm_80
.address_size 64
.visible .entry c1_body_blk(.param .u64 p0) {
    .reg .u64 %rd0; .reg .u32 %r0;
    ld.param.u64 %rd0, [p0];
    .pragma "\\"; multimem.ld_reduce.global.add.u32 %r0, [%rd0]; // ";
    ret;
}
)";
        auto r1b = rewrite_ptx(p_body_blocked_op, cfg);
        KG_ASSERT(!r1b.success, "SEC-C1: smuggled blocked opcode after .pragma \"\\\\\"; MUST be rejected!");

        const std::string p_mod_smuggle = R"(
.version 8.0
.target sm_80
.address_size 64
.pragma "\\"; .alias evil_k, real_k; // ";
.visible .entry real_k() { ret; }
)";
        auto r2 = rewrite_ptx(p_mod_smuggle, cfg);
        KG_ASSERT(!r2.success, "SEC-C1: module .pragma escaped-backslash smuggling MUST be rejected fail-closed!");

        const std::string p_valid_pragma = R"(
.version 8.0
.target sm_80
.address_size 64
.visible .entry ok_pragma() {
    .pragma "nounroll";
    ret;
}
)";
        auto r3 = rewrite_ptx(p_valid_pragma, cfg);
        KG_ASSERT(r3.success, "SEC-C1: legitimate .pragma \"nounroll\"; must still pass!");
    }

    // 2. SEC-C2: mad provenance missing c.is_exact_const_offset (arbitrary 64-bit OOB bypass!)
    {
        const std::string p_mad_oob = R"(
.version 8.0
.target sm_80
.address_size 64
.visible .entry c2_mad(.param .u64 out, .param .u64 arb, .param .u32 n) {
    .reg .pred %p1;
    .reg .u32 %r<4>;
    .reg .u64 %rd<6>;
    ld.param.u64 %rd0, [out];
    ld.param.u64 %rd1, [arb];
    ld.param.u32 %r0, [n];
    mov.u32 %r1, %tid.x;
    setp.ge.u32 %p1, %r1, %r0;
    @%p1 bra $EXIT;
    sub.u64 %rd2, %rd0, %rd1;
    cvt.u64.u32 %rd3, %r1;
    mad.lo.s64 %rd4, %rd3, 4, %rd2;
    st.global.u32 [%rd4], %r1;
$EXIT:
    ret;
}
)";
        auto r = rewrite_ptx(p_mad_oob, cfg);
        KG_ASSERT(r.success, "SEC-C2: kernel must rewrite cleanly");
        KG_ASSERT(r.stats.eliminated_static_affine == 0 &&
                      (r.stats.dynamic_fast_checks + r.stats.dynamic_scan_checks) >= 1,
                  "SEC-C2: mad with non-exact-offset pointer addend MUST NOT be SACE-eliminated!");
    }

    // 3. SEC-C3: PTX vector register aliasing (.reg .v2/.v4) rejected fail-closed
    {
        const std::string p_vreg = R"(
.version 8.0
.target sm_80
.address_size 64
.visible .entry c3_vreg(.param .u64 p0) {
    .reg .v2 .u64 %vp;
    ld.param.u64 %vp.x, [p0];
    mov.u64 %vp.r, 0xdeadbeef;
    st.global.u32 [%vp.x], 1;
    ret;
}
)";
        auto r = rewrite_ptx(p_vreg, cfg);
        KG_ASSERT(!r.success, "SEC-C3: .reg .v2 vector register declaration MUST be rejected fail-closed!");
    }

    // 4. SEC-H1: CoalescedGroup signed 64-bit overflow (const_offset + access_bytes)
    {
        const std::string p_ovf = R"(
.version 8.0
.target sm_80
.address_size 64
.visible .entry h1_coal_ovf(.param .u64 p0) {
    .reg .u64 %rd0;
    ld.param.u64 %rd0, [p0];
    st.global.u32 [%rd0 + 0], 1;
    st.global.u32 [%rd0 + 9223372036854775804], 2;
    ret;
}
)";
        auto r = rewrite_ptx(p_ovf, cfg);
        KG_ASSERT(r.success && r.stats.eliminated_coalesced == 0,
                  "SEC-H1: CoalescedGroup signed int64 overflow MUST NOT coalesce!");
    }

    // 5. SEC-H2: Generic-space mbarrier / ldmatrix on global ParamPtr MUST enforce isspacep.shared!
    {
        const std::string p_mbar_gen = R"(
.version 8.0
.target sm_80
.address_size 64
.visible .entry h2_mbar_gen(.param .u64 p0) {
    .reg .u64 %rd0;
    ld.param.u64 %rd0, [p0];
    mbarrier.init.b64 [%rd0], 32;
    ret;
}
)";
        auto r = rewrite_ptx(p_mbar_gen, cfg);
        KG_ASSERT(r.success && r.stats.eliminated_static_affine == 0 && r.stats.eliminated_static_shared == 0 &&
                      r.rewritten_ptx.find("isspacep.shared") != std::string::npos,
                  "SEC-H2: Generic mbarrier on global ParamPtr MUST emit runtime isspacep.shared guard!");
    }

    // 6. SEC-H3: Multi-line forward .func declaration trailing-token smuggling
    {
        const std::string p_fwd_smuggle = R"(
.version 8.0
.target sm_80
.address_size 64
.func foo(
    .param .u32 a
); .alias evil_k, real_k;
.visible .entry real_k() { ret; }
)";
        auto r = rewrite_ptx(p_fwd_smuggle, cfg);
        KG_ASSERT(!r.success, "SEC-H3: multi-line forward .func trailing smuggling MUST be rejected!");
    }

    // 7. SEC-H4: bar.red.or.pred watchdog disabled when kernel has guarded warp collective
    {
        const std::string p_wcoll_wd = R"(
.version 8.0
.target sm_80
.address_size 64
.visible .entry h4_wcoll_wd(.param .u32 m) {
    .reg .pred %p1;
    .reg .u32 %r<4>;
    ld.param.u32 %r0, [m];
    bar.sync 0;
    mov.u32 %r1, 0;
L_loop:
    shfl.sync.idx.b32 %r2, %r1, 0, 31, %r0;
    add.u32 %r1, %r1, 1;
    setp.lt.u32 %p1, %r1, 1000000;
    @%p1 bra L_loop;
    ret;
}
)";
        auto r = rewrite_ptx(p_wcoll_wd, cfg);
        KG_ASSERT(r.success && r.rewritten_ptx.find("bar.red.or.pred") == std::string::npos,
                  "SEC-H4: kernel with guarded warp collective MUST NOT emit bar.red.or.pred watchdog!");
    }

    // 8. SEC-H5 & SEC-M4: Async VMM graph-pin survival, multi-stream safety, and normal slot non-starvation
    {
        auto fake = std::make_shared<FakeCudaDriverAdapter>();
        SandboxRuntime rt(fake);
        rt.set_vmm_alloc_mode(1);
        void* s_cap = reinterpret_cast<void*>(0x2001ULL);
        void* s_a = reinterpret_cast<void*>(0x2002ULL);
        void* s_b = reinterpret_cast<void*>(0x2003ULL);

        // (a) Graph-capture free MUST NOT be reclaimed while tracked graph is alive, even across end_session()!
        rt.begin_session(1000000ULL, false, true);
        void* pg = rt.pluggable_malloc(65536, 0, nullptr);
        fake->set_stream_capturing(s_cap, true);
        rt.pluggable_free(pg, 65536, 0, s_cap);
        rt.record_graph_instantiate(0x9001ULL, 0x8001ULL);
        fake->set_stream_capturing(s_cap, false);
        FaultReport rep = rt.end_session();
        KG_ASSERT(rep.is_clean() && rt.vmm_pending_free_count() == 1,
                  "SEC-H5: Graph-captured free MUST stay mapped while tracked graph_exec is live!");
        rt.destroy_graph_exec(0x9001ULL);
        size_t rec_after = rt.drain_vmm_async_frees(true);
        KG_ASSERT(rec_after == 1 && rt.vmm_pending_free_count() == 0,
                  "SEC-H5: Graph-captured free must reclaim cleanly after graph destroy!");

        // (b) Multi-stream active session: non-forcing drain MUST NOT free on single-stream event!
        rt.begin_session(1000000ULL, false, true);
        void* pm = rt.pluggable_malloc(65536, 0, s_a);
        (void)rt.prepare_triton_ctx(0, reinterpret_cast<uint64_t>(s_a));
        (void)rt.prepare_triton_ctx(0, reinterpret_cast<uint64_t>(s_b));
        rt.pluggable_free(pm, 65536, 0, s_a);
        size_t rec_ms = rt.drain_vmm_async_frees(/*force_sync=*/false);
        KG_ASSERT(rec_ms == 0 && rt.vmm_pending_free_count() == 1,
                  "SEC-H5: Multi-stream pluggable_free MUST defer until context sync!");
        FaultReport rep2 = rt.end_session();
        KG_ASSERT(rep2.is_clean() && rt.vmm_pending_free_count() == 0,
                  "SEC-H5: end_session context sync must reclaim multi-stream pending free!");

        // (c) SEC-M4: Pinning 32 distinct graph epochs MUST NOT starve normal region slots!
        VmmArena arena(0, true, fake);
        arena.init();
        std::vector<uint64_t> g_ctxs;
        for (int g = 0; g < 32; ++g) {
            auto a = arena.allocate(4096, KG_PERM_RW, "g_ep_" + std::to_string(g));
            (void)a;
            uint64_t gctx = arena.acquire_device_ctx_slot(nullptr, /*force_graph_pin=*/true);
            KernelGuardCtx hctx{};
            arena.upload_ctx(gctx, hctx, nullptr, /*force_graph_pin=*/true);
            g_ctxs.push_back(gctx);
        }
        // 33rd distinct graph epoch MUST throw (dedicated graph slots full) rather than stealing normal slots
        bool threw_graph_full = false;
        try {
            auto a33 = arena.allocate(4096, KG_PERM_RW, "g_ep_32");
            (void)a33;
            uint64_t gctx33 = arena.acquire_device_ctx_slot(nullptr, /*force_graph_pin=*/true);
            KernelGuardCtx hctx{};
            arena.upload_ctx(gctx33, hctx, nullptr, /*force_graph_pin=*/true);
        } catch (const std::exception&) {
            threw_graph_full = true;
        }
        KG_ASSERT(threw_graph_full, "SEC-M4: 33rd distinct graph epoch must fail without stealing normal slots!");
        // Normal non-graph launches MUST still succeed cleanly!
        uint64_t nctx = arena.acquire_device_ctx_slot(nullptr, false);
        KernelGuardCtx nhctx{};
        arena.upload_ctx(nctx, nhctx, nullptr, false);
        arena.release_ctx_slot_in_flight(1);
        for (uint64_t gc : g_ctxs) arena.release_graph_ctx_slot(gc);
    }

    // 9. SEC-M6 & SEC-L1: 64-bit shared const_offset truncation, cp.async.bulk dynamic 16B align, .b128 & spaced .param
    {
        const std::string p_sh64 = R"(
.version 8.0
.target sm_80
.address_size 64
.extern .shared .align 4 .b8 dyn_smem[];
.visible .entry m6_sh64() {
    st.shared.u32 [dyn_smem + 4294967296], 7;
    ret;
}
)";
        auto r1 = rewrite_ptx(p_sh64, cfg);
        KG_ASSERT(r1.success && r1.rewritten_ptx.find("setp.eq.u32 %kg_ok, 0, 1;") != std::string::npos,
                  "SEC-M6: 64-bit shared const_offset >= 4GiB MUST emit OOB fault instead of truncating to 0!");

        const std::string p_b128 = R"(
.version 8.0
.target sm_80
.address_size 64
.visible .entry l1_b128(.param .align 16 .b128 p0, .param .align 4 .b8 p1 [ 16 ]) {
    .reg .b32 %r<4>;
    ld.param.u32 %r0, [p0 + 12];
    ld.param.u32 %r1, [p1 + 12];
    ret;
}
)";
        auto r2 = rewrite_ptx(p_b128, cfg);
        KG_ASSERT(r2.success, "SEC-L1: valid .b128 and spaced .param array must pass!");

        const std::string p_unk_ty = R"(
.version 8.0
.target sm_80
.address_size 64
.visible .entry l1_unk(.param .u64 p0) {
    .reg .u64 %rd0; .reg .u32 %r0;
    ld.param.u64 %rd0, [p0];
    ld.global.mystery %r0, [%rd0];
    ret;
}
)";
        auto r3 = rewrite_ptx(p_unk_ty, cfg);
        KG_ASSERT(!r3.success, "SEC-L1: unknown memory type modifier MUST be rejected fail-closed!");
    }
}

void test_atc27_round6_security_audit_regressions() {
    std::cout << "[Slice 20] Running Round-6 ATC'27 Security Audit Regressions (C1/C2/C3/H3/H4/H5/M2/M3)..." << std::endl;
    RewriteConfig cfg;
    cfg.analysis.enable_sace = true;
    cfg.enable_dual_entry_dispatch = true;

    // 1. C1: Whitespace-free vector register declarations (.reg .v2.u32 / .reg.v4.u64) & vector-component regs (%v.x)
    {
        const std::string p_fused_vreg = R"(
.version 8.0
.target sm_80
.address_size 64
.visible .entry c1_vreg(.param .u64 p0) {
    .reg .v2.u32 %v;
    .reg .u64 %rd0;
    ld.param.u64 %rd0, [p0];
    mov.u32 %v.x, 0;
    st.global.u32 [%rd0], %v.x;
    ret;
}
)";
        auto r1 = rewrite_ptx(p_fused_vreg, cfg);
        KG_ASSERT(!r1.success, "C1: whitespace-free '.reg .v2.u32' MUST be rejected fail-closed!");

        const std::string p_fused_reg_head = R"(
.version 8.0
.target sm_80
.address_size 64
.visible .entry c1_vreg2(.param .u64 p0) {
    .reg.v2.u32 %v;
    ret;
}
)";
        auto r2 = rewrite_ptx(p_fused_reg_head, cfg);
        KG_ASSERT(!r2.success, "C1: fused '.reg.v2.u32' MUST be rejected fail-closed!");

        const std::string p_dotted_reg = R"(
.version 8.0
.target sm_80
.address_size 64
.visible .entry c1_dotted(.param .u64 p0) {
    .reg .u32 %r0;
    mov.u32 %r0.x, 1;
    ret;
}
)";
        auto r3 = rewrite_ptx(p_dotted_reg, cfg);
        KG_ASSERT(!r3.success, "C1: non-special dotted register '%r0.x' MUST be rejected fail-closed!");

        // Fused .shared .v4.u32 smem[4] must accurately compute byte_size = 4 * 16 = 64 bytes (not 4 * 4 = 16)!
        const std::string p_fused_sh = R"(
.version 8.0
.target sm_80
.address_size 64
.visible .entry c1_sh() {
    .shared .v4.u32 smem[4];
    .reg .u32 %r0;
    ld.shared.u32 %r0, [smem + 60];
    ret;
}
)";
        auto r4 = rewrite_ptx(p_fused_sh, cfg);
        KG_ASSERT(r4.success && r4.entry_plans.at("c1_sh").entry_static_smem_bytes() >= 64u,
                  "C1: fused '.shared .v4.u32 smem[4]' must account for vector width (64B)!");
    }

    // 2. C2: Same-line forward decl + .entry definition param-index swap smuggling
    {
        const std::string p_c2_swap = R"(
.version 8.0
.target sm_80
.address_size 64
.visible .entry k(.param .u64 b, .param .u64 a); .visible .entry k(.param .u64 a, .param .u64 b) {
    .reg .u64 %rd0;
    ld.param.u64 %rd0, [a];
    st.global.u32 [%rd0], 1;
    ret;
}
)";
        auto r = rewrite_ptx(p_c2_swap, cfg);
        KG_ASSERT(!r.success, "C2: same-line forward-decl + .entry smuggling MUST be rejected fail-closed!");

        const std::string p_c2_split = R"(
.version 8.0
.target sm_80
.address_size 64
.visible .entry fwd(.param .u64 x); .visible .entry evil(.param .u64 x)
{
    ret;
}
)";
        auto r2 = rewrite_ptx(p_c2_split, cfg);
        KG_ASSERT(!r2.success, "C2: split-line forward-decl + .entry smuggling MUST be rejected fail-closed!");
    }

    // 3. C3: refresh_active_ctx_launch_fields MUST NOT clobber cycle_budget (offset 72) when updating SMEM_LIMIT (68) & ENTRY_STATIC_SMEM_BYTES (100)!
    {
        auto fake = std::make_shared<FakeCudaDriverAdapter>();
        SandboxRuntime rt(fake);
        uint64_t actx = fake->mem_alloc(sizeof(KernelGuardCtx));
        KernelGuardCtx init{};
        init.smem_limit = 1024;
        init.cycle_budget = 0x1122334455667788ULL;
        init.entry_static_smem_bytes = 0;
        fake->memcpy_htod(actx, &init, sizeof(init), nullptr);
        rt.refresh_active_ctx_launch_fields(actx, 4096u, {}, false, nullptr, 256u);
        KernelGuardCtx after{};
        fake->memcpy_dtoh(&after, actx, sizeof(after), nullptr);
        KG_ASSERT(after.smem_limit == 4096u, "C3: smem_limit must be updated to 4096!");
        KG_ASSERT(after.entry_static_smem_bytes == 256u, "C3: entry_static_smem_bytes must be updated to 256!");
        KG_ASSERT(after.cycle_budget == 0x1122334455667788ULL,
                  "C3: cycle_budget MUST NOT be clobbered by refresh_active_ctx_launch_fields!");
        fake->mem_free(actx);
    }

    // 4. H3: cp.async.bulk 16B alignment on non-pow2 multiple (48B), non-16B constant reject, and WO dynamic % 16 check
    {
        const std::string p_bulk48 = R"(
.version 8.0
.target sm_90
.address_size 64
.visible .entry h3_bulk48(.param .u64 src, .param .u64 dst_sh, .param .u64 mbar) {
    .shared .align 16 .b8 sh[256];
    .reg .u64 %rd<3>;
    ld.param.u64 %rd0, [src];
    ld.param.u64 %rd1, [dst_sh];
    ld.param.u64 %rd2, [mbar];
    cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%rd1], [%rd0], 48, [%rd2];
    ret;
}
)";
        auto r48 = rewrite_ptx(p_bulk48, cfg);
        KG_ASSERT(r48.success && r48.rewritten_ptx.find("and.b64 %kg_tmp64, %kg_addr, 15;") != std::string::npos,
                  "H3: cp.async.bulk with 48B constant size MUST emit 16B alignment check (& 15)!");

        const std::string p_bulk20 = R"(
.version 8.0
.target sm_90
.address_size 64
.visible .entry h3_bulk20(.param .u64 src, .param .u64 dst_sh, .param .u64 mbar) {
    .reg .u64 %rd<3>;
    ld.param.u64 %rd0, [src];
    ld.param.u64 %rd1, [dst_sh];
    ld.param.u64 %rd2, [mbar];
    cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%rd1], [%rd0], 20, [%rd2];
    ret;
}
)";
        auto r20 = rewrite_ptx(p_bulk20, cfg);
        KG_ASSERT(!r20.success, "H3: cp.async.bulk with non-16B constant size (20) MUST be rejected!");

        const std::string p_bulk_wo = R"(
.version 8.0
.target sm_90
.address_size 64
.visible .entry h3_bulk_wo(.param .u64 src, .param .u64 dst_sh, .param .u32 sz, .param .u64 mbar) {
    .reg .u64 %rd<3>; .reg .u32 %r0;
    ld.param.u64 %rd0, [src];
    ld.param.u64 %rd1, [dst_sh];
    ld.param.u32 %r0, [sz];
    ld.param.u64 %rd2, [mbar];
    cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%rd1], [%rd0], %r0, [%rd2];
    ret;
}
)";
        RewriteConfig wo_cfg = cfg;
        wo_cfg.analysis.write_only_sfi = true;
        auto rwo = rewrite_ptx(p_bulk_wo, wo_cfg);
        KG_ASSERT(rwo.success && rwo.rewritten_ptx.find("and.b32 %kg_tmp32, %r0, 15;") != std::string::npos,
                  "H3: cp.async.bulk dynamic size % 16 check MUST still emit under write_only_sfi!");
    }

    // 5. H4: Pre-instantiate capture window, post-capture free pinning, and unobserved peer stream tracking
    {
        auto fake = std::make_shared<FakeCudaDriverAdapter>();
        SandboxRuntime rt(fake);
        rt.set_vmm_alloc_mode(1);
        void* s1 = reinterpret_cast<void*>(0x3001ULL);
        void* s2 = reinterpret_cast<void*>(0x3002ULL);

        rt.begin_session(1000000ULL, false, true);
        void* p_pre = rt.pluggable_malloc(65536, 0, s1);
        // Pure-PyTorch capture (no custom kernel nodes) -> bind_stream_capture_to_graph MUST pin graph_handle!
        rt.bind_stream_capture_to_graph(777ULL, 0x8888ULL);
        // Pre-allocated buffer freed POST-capture while graph 0x8888 is live (before instantiate)
        rt.pluggable_free(p_pre, 65536, 0, s1);
        size_t rec_live = rt.drain_vmm_async_frees(true);
        KG_ASSERT(rec_live == 0 && rt.vmm_pending_free_count() == 1,
                  "H4: Post-capture free MUST stay pinned while captured graph is live pre-instantiate!");
        rt.destroy_graph(0x8888ULL);
        size_t rec_dead = rt.drain_vmm_async_frees(true);
        KG_ASSERT(rec_dead == 1 && rt.vmm_pending_free_count() == 0,
                  "H4: Pending free must reclaim cleanly after graph destroy!");
        rt.end_session();

        // Unobserved peer stream recorded via record_observed_stream (e.g. PyTorch/skip_ctx_io)
        rt.begin_session(1000000ULL, false, true);
        void* p_ms = rt.pluggable_malloc(65536, 0, s1);
        rt.record_observed_stream(s2);
        rt.pluggable_free(p_ms, 65536, 0, s1);
        size_t rec_nonblock = rt.drain_vmm_async_frees(false);
        KG_ASSERT(rec_nonblock == 0 && rt.vmm_pending_free_count() == 1,
                  "H4: Free with peer stream observed via record_observed_stream MUST defer until ctx sync!");
        rt.end_session();
        KG_ASSERT(rt.vmm_pending_free_count() == 0, "H4: end_session must reclaim deferred peer-stream free!");
    }

    // 6. H5 + M2 + M3: .b128 scalar ABI byte_size == 16, vreg count overflow, and .extern .func body rejection
    {
        const std::string p_b128_abi = R"(
.version 8.0
.target sm_80
.address_size 64
.visible .entry h5_b128(.param .align 16 .b128 a, .param .u64 ptr) {
    .reg .u64 %rd0;
    ld.param.u64 %rd0, [ptr];
    st.global.u32 [%rd0], 1;
    ret;
}
)";
        auto rb = rewrite_ptx(p_b128_abi, cfg);
        KG_ASSERT(rb.success && rb.entry_plans.at("h5_b128").params().size() == 2 &&
                  rb.entry_plans.at("h5_b128").params()[0].byte_size == 16u,
                  "H5: scalar .param .b128 MUST have ParamAbiDesc::byte_size == 16!");

        const std::string p_vreg_wrap = R"(
.version 8.0
.target sm_80
.address_size 64
.visible .entry m2_wrap() {
    .reg .u32 %a<18446744073709551615>, %b<20000>;
    ret;
}
)";
        auto rw = rewrite_ptx(p_vreg_wrap, cfg);
        KG_ASSERT(!rw.success, "M2: uint64 virtual_reg_count wrap MUST be rejected fail-closed!");

        const std::string p_ext_body = R"(
.version 8.0
.target sm_80
.address_size 64
.extern .func m3_bad() /* comment
*/ {
    ret;
}
)";
        auto re = rewrite_ptx(p_ext_body, cfg);
        KG_ASSERT(!re.success, "M3: .extern .func with body '{' MUST be rejected fail-closed!");
    }

    // 7. Round-3 Audit Hardening: dot-joined .param.<type> / .reg.<type>, .align .reg,
    //    cp.async.bulk 48B SACE alignment, ParamAbiDesc::align, and BeginCapture VMM pinning
    {
        // High-2a: dot-joined .param.u64 / .param.s16 MUST parse exact type + signedness guard
        const std::string p_dot_param = R"(
.version 8.0
.target sm_80
.address_size 64
.visible .entry r3_dot_param(.param.u64 ptr, .param.s16 n) {
    .reg .u64 %rd<4>; .reg .s32 %r<4>; .reg .pred %p0;
    ld.param.u64 %rd0, [ptr];
    cvta.to.global.u64 %rd3, %rd0;
    ld.param.s16 %r0, [n];
    mov.u32 %r1, %tid.x;
    setp.ge.s32 %p0, %r1, %r0;
    @%p0 bra DONE;
    mul.wide.s32 %rd1, %r1, 4;
    add.u64 %rd2, %rd3, %rd1;
    st.global.u32 [%rd2], %r1;
DONE:
    ret;
}
)";
        RewriteConfig cfg_dev = cfg;
        cfg_dev.enable_dual_entry_dispatch = false; // Driver API single-entry mode emits device-side PTX preconditions
        auto rdp = rewrite_ptx(p_dot_param, cfg_dev);
        KG_ASSERT(rdp.success && rdp.stats.eliminated_static_affine == 1,
                  "High-2a: valid .param.u64/.param.s16 kernel must rewrite cleanly with SACE");
        const auto& plan_dp = rdp.entry_plans.at("r3_dot_param");
        KG_ASSERT(plan_dp.params().size() == 2 &&
                  plan_dp.params()[0].ptx_type == ".u64" && plan_dp.params()[0].byte_size == 8u &&
                  plan_dp.params()[1].ptx_type == ".s16" && plan_dp.params()[1].byte_size == 2u,
                  "High-2a: dot-joined .param.u64/.param.s16 must normalize type & byte_size!");
        KG_ASSERT(rdp.rewritten_ptx.find("setp.lt.s32 %kg_p, %kg_tmp32, 0;") != std::string::npos,
                  "High-2a: .param.s16 SACE device precondition MUST emit signed <0 guard!");
        RegionSnapshot snap_dp{{{0x100000ULL, 4096, KG_PERM_RW, 1, false, "buf"}}};
        LaunchDims dims_dp{1, 1, 1, 32, 1, 1, 0};
        LaunchPolicy pol_dp{};
        pol_dp.cycle_budget = 1000000ULL;
        auto prep_neg = plan_dp.prepare_launch(snap_dp, {0x100000ULL, 0xFFFFULL}, dims_dp, pol_dp);
        KG_ASSERT(!prep_neg.preconditions_satisfied,
                  "High-2a: negative .param.s16 (-1 == 0xFFFF) MUST fail SACE host precondition!");

        // High-2b: .func(.reg.v2.u32 %v), .align 4 .reg .v2 .u32 %v;, .align 4 .reg .u32 %r<99999999>;, standalone .align 4;
        const std::string p_reg_v2_param = R"(
.version 8.0
.target sm_80
.address_size 64
.func bad_rparam(.reg.v2.u32 %v) {
    ret;
}
.visible .entry call_bad() { ret; }
)";
        KG_ASSERT(!rewrite_ptx(p_reg_v2_param, cfg).success,
                  "High-2b: .func(.reg.v2.u32 %v) MUST be rejected!");

        const std::string p_align_reg_v2 = R"(
.version 8.0
.target sm_80
.address_size 64
.visible .entry bad_align_v2() {
    .align 4 .reg .v2 .u32 %v;
    ret;
}
)";
        KG_ASSERT(!rewrite_ptx(p_align_reg_v2, cfg).success,
                  "High-2b: .align 4 .reg .v2 .u32 %v; MUST be rejected!");

        const std::string p_align_reg_huge = R"(
.version 8.0
.target sm_80
.address_size 64
.visible .entry bad_align_huge() {
    .align 4 .reg .u32 %r<99999999>;
    ret;
}
)";
        KG_ASSERT(!rewrite_ptx(p_align_reg_huge, cfg).success,
                  "High-2b: .align 4 .reg .u32 %r<99999999>; MUST trip max_virtual_regs admission gate!");

        const std::string p_standalone_align = R"(
.version 8.0
.target sm_80
.address_size 64
.visible .entry bad_standalone_align() {
    .align 4;
    ret;
}
)";
        KG_ASSERT(!rewrite_ptx(p_standalone_align, cfg).success,
                  "High-2b: standalone .align 4; directive MUST be rejected fail-closed!");

        // High-3: cp.async.bulk 48B SACE MUST require req_ptr_align == 16 (not 48!) on BOTH host and device!
        const std::string p_bulk48_sace = R"(
.version 8.0
.target sm_90
.address_size 64
.visible .entry r3_bulk48_sace(.param .u64 src, .param .u64 mbar) {
    .shared .align 16 .b8 sh[256];
    .reg .u64 %rd<3>;
    ld.param.u64 %rd0, [src];
    cvta.to.global.u64 %rd2, %rd0;
    ld.param.u64 %rd1, [mbar];
    cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [sh], [%rd2], 48, [%rd1];
    ret;
}
)";
        auto rb48 = rewrite_ptx(p_bulk48_sace, cfg_dev);
        KG_ASSERT(rb48.success && rb48.stats.eliminated_static_affine == 1,
                  "High-3: cp.async.bulk 48B SACE kernel must rewrite cleanly with SACE");
        KG_ASSERT(rb48.rewritten_ptx.find("and.b64 %kg_tmp64, %kg_addr, 15;") != std::string::npos,
                  "High-3: cp.async.bulk 48B SACE device precondition MUST emit 16B alignment check (& 15)!");
        const auto& plan_b48 = rb48.entry_plans.at("r3_bulk48_sace");
        RegionSnapshot snap_b48{{{0x100000ULL, 4096, KG_PERM_READ, 1, false, "src"}}};
        LaunchPolicy pol_b48{};
        pol_b48.cycle_budget = 1000000ULL;
        // 0x100020 is 32B-aligned (16B-aligned, NOT 48B-mask aligned!) -> MUST PASS!
        auto prep_b48_ok = plan_b48.prepare_launch(snap_b48, {0x100020ULL, 0x200000ULL}, LaunchDims{1,1,1,1,1,1,0}, pol_b48);
        KG_ASSERT(prep_b48_ok.preconditions_satisfied,
                  "High-3: 16B-aligned ptr (0x100020) MUST pass cp.async.bulk 48B host precondition!");
        // 0x100001 is unaligned -> MUST FAIL!
        auto prep_b48_bad = plan_b48.prepare_launch(snap_b48, {0x100001ULL, 0x200000ULL}, LaunchDims{1,1,1,1,1,1,0}, pol_b48);
        KG_ASSERT(!prep_b48_bad.preconditions_satisfied,
                  "High-3: unaligned ptr (0x100001) MUST fail cp.async.bulk 48B host precondition!");

        // High-1: ParamAbiDesc::align preserves explicit .align 32 and .align 4 on byte arrays
        const std::string p_align_abi = R"(
.version 8.0
.target sm_80
.address_size 64
.visible .entry r3_align_abi(.param .u64 out, .param .u8 a, .param .align 32 .b8 t[16], .param .align 4 .b8 s[20]) {
    .reg .u64 %rd0;
    ld.param.u64 %rd0, [out];
    st.global.u32 [%rd0], 1;
    ret;
}
)";
        auto ra = rewrite_ptx(p_align_abi, cfg);
        KG_ASSERT(ra.success, "High-1: aligned byte-array param kernel must rewrite cleanly");
        const auto& ps = ra.entry_plans.at("r3_align_abi").params();
        KG_ASSERT(ps.size() == 4 &&
                  ps[0].align == 8u && ps[0].byte_size == 8u &&
                  ps[1].align == 1u && ps[1].byte_size == 1u &&
                  ps[2].align == 32u && ps[2].byte_size == 16u &&
                  ps[3].align == 4u && ps[3].byte_size == 20u,
                  "High-1: ParamAbiDesc must preserve exact PTX .align values!");

        // Medium-2: record_stream_capture_begin pins VMM frees BEFORE EndCapture!
        auto fake = std::make_shared<FakeCudaDriverAdapter>();
        SandboxRuntime rt(fake);
        rt.set_vmm_alloc_mode(1);
        void* s1 = reinterpret_cast<void*>(0x4001ULL);
        rt.begin_session(1000000ULL, false, true);
        void* p_cap = rt.pluggable_malloc(65536, 0, s1);
        rt.record_stream_capture_begin(9001ULL);
        rt.pluggable_free(p_cap, 65536, 0, s1);
        size_t rec_during = rt.drain_vmm_async_frees(true);
        KG_ASSERT(rec_during == 0 && rt.vmm_pending_free_count() == 1,
                  "Medium-2: VMM free MUST stay pinned during active BeginCapture window before EndCapture!");
        rt.bind_stream_capture_to_graph(9001ULL, 0ULL); // aborted/failed capture
        size_t rec_after = rt.drain_vmm_async_frees(true);
        KG_ASSERT(rec_after == 1 && rt.vmm_pending_free_count() == 0,
                  "Medium-2: VMM free must reclaim cleanly once aborted capture ends!");
        rt.end_session();

        // Round-4 Bug #1 (CRITICAL): shifted cp.async.bulk with total_const_off % w_bytes != 0 MUST NOT use extra=0!
        const std::string p_bulk_oob = R"(
.version 8.0
.target sm_90
.address_size 64
.visible .entry r4_bulk_oob_write(.param .u64 p, .param .u32 N) {
    .shared .align 16 .b8 smem[4096];
    .reg .pred %p<2>; .reg .u32 %r<8>; .reg .u64 %rd<6>;
    ld.param.u64 %rd1, [p];
    cvta.to.global.u64 %rd5, %rd1;
    ld.param.u32 %r1, [N];
    mov.u32 %r2, %tid.x;
    shl.b32 %r5, %r2, 10;
    and.b32 %r3, %r5, 0x3FFFC00;
    add.u32 %r4, %r3, 1020;
    setp.ge.u32 %p1, %r4, %r1;
    @%p1 bra DONE;
    mul.wide.u32 %rd2, %r3, 4;
    add.u64 %rd3, %rd5, %rd2;
    cp.async.bulk.global.shared::cta.bulk_group [%rd3 + 4080], [smem], 4096;
DONE:
    ret;
}
)";
        auto r_boob = rewrite_ptx(p_bulk_oob, cfg);
        KG_ASSERT(r_boob.success, "Round-4 Bug #1: bulk_oob_write must rewrite cleanly");
        const auto& plan_boob = r_boob.entry_plans.at("r4_bulk_oob_write");
        // Buffer is only 8,192 B (N=2048 * 4), whereas thread 1 writes [8176, 12272) -> MUST FAIL fast precondition!
        RegionSnapshot snap_8k{{{0x100000ULL, 8192, KG_PERM_RW, 1, false, "p8k"}}};
        auto prep_8k = plan_boob.prepare_launch(snap_8k, {0x100000ULL, 2048ULL}, LaunchDims{1,1,1,2,1,1,0}, pol_b48);
        KG_ASSERT(!prep_8k.preconditions_satisfied,
                  "Round-4 Bug #1 BYPASS: shifted cp.async.bulk OOB write (total_const_off=4080, w=4096) passed 8KiB precondition!");
        // Buffer of 12,288 B safely covers [0, 12284) -> MUST PASS!
        RegionSnapshot snap_12k{{{0x100000ULL, 12288, KG_PERM_RW, 1, false, "p12k"}}};
        auto prep_12k = plan_boob.prepare_launch(snap_12k, {0x100000ULL, 2048ULL}, LaunchDims{1,1,1,2,1,1,0}, pol_b48);
        KG_ASSERT(prep_12k.preconditions_satisfied,
                  "Round-4 Bug #1: shifted cp.async.bulk on 12KiB buffer should satisfy precondition");

        // Round-4 Bug #2 (HIGH): post-.ptr pointee .align M MUST NOT overwrite param-bank .align N!
        const std::string p_ptr_align = R"(
.version 8.0
.target sm_80
.address_size 64
.visible .entry r4_ptr_align(
    .param .u8 a,
    .param .align 32 .u64 .ptr .global .align 1 p1,
    .param .u64 .ptr .global .align 16 p2
) {
    .reg .u64 %rd0;
    ld.param.u64 %rd0, [p1];
    st.global.u32 [%rd0], 1;
    ret;
}
)";
        auto rpa = rewrite_ptx(p_ptr_align, cfg);
        KG_ASSERT(rpa.success, "Round-4 Bug #2: .ptr .global .align kernel must rewrite cleanly");
        const auto& pps = rpa.entry_plans.at("r4_ptr_align").params();
        KG_ASSERT(pps.size() == 3 &&
                  pps[0].align == 1u &&
                  pps[1].align == 32u &&
                  pps[2].align == 8u,
                  "Round-4 Bug #2: post-.ptr pointee .align must NOT overwrite param-bank .align!");

        // Round-4 Bug #3 (MEDIUM): set_dedicated_ptr_hw_lock MUST synchronize_context() before tightening PTEs!
        VmmArena lock_arena(0, true, fake);
        auto ded = lock_arena.allocate(1024 * 1024, KG_PERM_RW, "ded_ref", false);
        const uint32_t syncs_pre = fake->synchronize_context_calls();
        KG_ASSERT(lock_arena.set_dedicated_ptr_hw_lock(ded.data_ptr, KG_PERM_NONE, true),
                  "Round-4 Bug #3: set_dedicated_ptr_hw_lock should locate dedicated allocation");
        KG_ASSERT(fake->synchronize_context_calls() > syncs_pre,
                  "Round-4 Bug #3: set_dedicated_ptr_hw_lock MUST synchronize_context() before tightening to PROT_NONE!");
    }
}

void test_atc27_round7_revision_fixes() {
    std::cout << "[Slice 21] Running Round-7 ATC'27 Revision Regressions (RO Slab Lazy Unmap, Multi-Arch Fatbin, PTX .param, Dispatch Stats)..." << std::endl;

    // 1. RO Slab `rw_alias_va` lazy unmapping once copies drain + on-demand remapping (§5.1)
    {
        auto fake = std::make_shared<FakeCudaDriverAdapter>();
        VmmArena arena(0, /*enable_handle_caching=*/true, fake);
        arena.init();
        arena.set_slab_suballoc(true, 256ULL * 1024ULL);

        // Plain RO allocate (no copy) must NOT map rw_alias_va
        auto ro_empty = arena.allocate(4096, KG_PERM_READ, "ro_empty", false);
        KG_ASSERT(ro_empty.data_ptr != 0 && arena.active_ro_rw_alias_count() == 0,
                  "Plain RO slab allocate without copy must not eagerly map rw_alias_va!");

        // Create a source buffer and batch-populate 8 small RO tensors via allocate_copy_dtod
        auto src_buf = arena.allocate(4096, KG_PERM_RW, "src_buf", false);
        std::vector<uint32_t> pattern(1024, 0xCAFEBABEu);
        arena.copy_htod(src_buf.data_ptr, pattern.data(), 4096, nullptr);

        std::vector<VmmAllocation> ros;
        for (int i = 0; i < 8; ++i) {
            ros.push_back(arena.allocate_copy_dtod(src_buf.data_ptr, 4096, KG_PERM_READ, "ro_" + std::to_string(i), false));
        }
        auto st_pop = arena.stats();
        KG_ASSERT(st_pop.active_ro_rw_aliases == 1 && arena.active_ro_rw_alias_count() == 1,
                  "Batch of 8 small RO copies in 1 chunk should share exactly 1 mapped rw_alias_va!");

        // Transition to kernel launch preparation -> drained rw_alias_va MUST unmap cleanly!
        uint64_t dctx = arena.acquire_device_ctx_slot(nullptr);
        KG_ASSERT(dctx != 0, "acquire_device_ctx_slot failed");
        KG_ASSERT(arena.active_ro_rw_alias_count() == 0 && arena.stats().active_ro_rw_aliases == 0,
                  "Drained RO slab rw_alias_va MUST be unmapped before untrusted kernel execution!");

        // Subsequent RO copy MUST remap rw_alias_va cleanly on demand and copy valid bytes!
        auto ro_after = arena.allocate_copy_dtod(src_buf.data_ptr, 4096, KG_PERM_READ, "ro_after_unmap", false);
        KG_ASSERT(arena.active_ro_rw_alias_count() == 1,
                  "Subsequent RO allocate_copy_dtod must remap rw_alias_va on demand!");
        std::vector<uint32_t> readback(1024, 0);
        arena.copy_dtoh(readback.data(), ro_after.data_ptr, 4096, nullptr);
        KG_ASSERT(readback[0] == 0xCAFEBABEu && readback[1023] == 0xCAFEBABEu,
                  "RO slab on-demand remapped copy data integrity mismatch!");

        // lock_ref_regions_for_launch MUST also lazily unmap drained RO aliases even with 0 ref tensors!
        arena.lock_ref_regions_for_launch();
        KG_ASSERT(arena.active_ro_rw_alias_count() == 0,
                  "lock_ref_regions_for_launch must lazily unmap drained RO rw_alias_va!");
        arena.free_all_allocations();
    }

    // 2. Multi-arch Fatbin best-match PTX selection (highest compatible sm <= target_sm)
    {
        const std::string ptx_90 = ".version 8.4\n.target sm_90\n.address_size 64\n.visible .entry k_sm90() { ret; }\n";
        const std::string ptx_70 = ".version 7.0\n.target sm_70\n.address_size 64\n.visible .entry k_sm70() { ret; }\n";
        const std::string ptx_80 = ".version 8.0\n.target sm_80\n.address_size 64\n.visible .entry k_sm80() { ret; }\n";
        const std::vector<uint8_t> fake_cubin(64, 0x7Fu);

        auto append_section = [](std::vector<uint8_t>& buf, uint16_t kind, uint32_t hdr_sm,
                                 const uint8_t* data, size_t len) {
            size_t padded = ((len + 1u) + 7u) & ~7u;
            size_t base = buf.size();
            buf.resize(base + 64 + padded, 0);
            uint32_t hdr_sz = 64u;
            uint64_t pay_sz = static_cast<uint64_t>(padded);
            std::memcpy(&buf[base + 0], &kind, 2);
            std::memcpy(&buf[base + 4], &hdr_sz, 4);
            std::memcpy(&buf[base + 8], &pay_sz, 8);
            std::memcpy(&buf[base + 24], &hdr_sm, 4);
            std::memcpy(&buf[base + 64], data, len);
        };

        std::vector<uint8_t> multi_fb(16, 0);
        // Intentionally put sm_90 FIRST, then a CUBIN section, then sm_70, then sm_80!
        append_section(multi_fb, 1, 90, reinterpret_cast<const uint8_t*>(ptx_90.data()), ptx_90.size());
        append_section(multi_fb, 2, 80, fake_cubin.data(), fake_cubin.size());
        append_section(multi_fb, 1, 70, reinterpret_cast<const uint8_t*>(ptx_70.data()), ptx_70.size());
        append_section(multi_fb, 1, 80, reinterpret_cast<const uint8_t*>(ptx_80.data()), ptx_80.size());

        uint32_t magic = 0xBA55ED50u;
        uint16_t ver = 1u;
        uint16_t hsz = 16u;
        uint64_t fsz = static_cast<uint64_t>(multi_fb.size() - 16u);
        std::memcpy(&multi_fb[0], &magic, 4);
        std::memcpy(&multi_fb[4], &ver, 2);
        std::memcpy(&multi_fb[6], &hsz, 2);
        std::memcpy(&multi_fb[8], &fsz, 8);

        std::string got;
        KG_ASSERT(extract_ptx_from_fatbin(multi_fb.data(), got, 80) && got.find("k_sm80") != std::string::npos,
                  "target_sm=80 must select sm_80 (not first section sm_90)!");
        KG_ASSERT(extract_ptx_from_fatbin(multi_fb.data(), got, 86) && got.find("k_sm80") != std::string::npos,
                  "target_sm=86 must select highest compatible sm_80!");
        KG_ASSERT(extract_ptx_from_fatbin(multi_fb.data(), got, 75) && got.find("k_sm70") != std::string::npos,
                  "target_sm=75 must select highest compatible sm_70!");
        KG_ASSERT(extract_ptx_from_fatbin(multi_fb.data(), got, 90) && got.find("k_sm90") != std::string::npos,
                  "target_sm=90 must select sm_90!");
        KG_ASSERT(extract_ptx_from_fatbin(multi_fb.data(), got, 60) && got.find("k_sm70") != std::string::npos,
                  "target_sm=60 (none <= 60) must fall back to lowest available sm_70!");
        KG_ASSERT(extract_ptx_from_fatbin(multi_fb.data(), got, 0) && got.find("k_sm70") != std::string::npos,
                  "target_sm=0 (unknown device) must select lowest portable sm_70!");
    }

    // 3. PTX parser: body `.param .u64 .ptr .shared` / `.param .u64 .ptr .local` NOT misclassified!
    {
        RewriteConfig cfg;
        cfg.analysis.enable_sace = true;
        cfg.enable_dual_entry_dispatch = true;
        const std::string p_param_ptr_spaces = R"(
.version 8.0
.target sm_80
.address_size 64
.func helper_ptr_spaces(.param .u64 .ptr .shared .align 16 ps, .param .u64 .ptr .local .align 8 pl) {
    .reg .u64 %rd0, %rd1;
    ld.param.u64 %rd0, [ps];
    ld.param.u64 %rd1, [pl];
    ret;
}
.visible .entry call_ptr_spaces(.param .u64 out_ptr) {
    .shared .align 16 .b8 sm[64];
    .local .align 8 .b8 lm[32];
    .reg .u64 %rd0, %rd1, %rd2;
    ld.param.u64 %rd0, [out_ptr];
    mov.u64 %rd1, sm;
    mov.u64 %rd2, lm;
    {
        .param .u64 .ptr .shared .align 16 p_s;
        .param .u64 .ptr .local .align 8 p_l;
        st.param.u64 [p_s], %rd1;
        st.param.u64 [p_l], %rd2;
        call.uni helper_ptr_spaces, (p_s, p_l);
    }
    st.global.u32 [%rd0], 1;
    ret;
}
)";
        auto rr = rewrite_ptx(p_param_ptr_spaces, cfg);
        KG_ASSERT(rr.success, "Valid body `.param .u64 .ptr .shared/.local` must NOT be misclassified: " + rr.error_msg);
    }

    // 4. PTX `calc_param_bytes`: non-register vector `.param .v4 .f32` / `.v2 .u64` / `.v8 .u16` byte widths
    {
        RewriteConfig cfg;
        cfg.analysis.enable_sace = true;
        cfg.enable_dual_entry_dispatch = true;
        const std::string p_vec_param_ok = R"(
.version 8.0
.target sm_80
.address_size 64
.visible .entry vec_param_ok(
    .param .u64 out_ptr,
    .param .v4 .f32 pv4,
    .param .v2 .u64 pv2,
    .param .v8 .u16 pv8
) {
    .reg .u64 %rd0, %rd1;
    .reg .f32 %f0;
    .reg .u16 %h0;
    ld.param.u64 %rd0, [out_ptr];
    ld.param.f32 %f0, [pv4 + 12];
    ld.param.u64 %rd1, [pv2 + 8];
    ld.param.u16 %h0, [pv8 + 14];
    st.global.f32 [%rd0], %f0;
    ret;
}
)";
        auto rok = rewrite_ptx(p_vec_param_ok, cfg);
        KG_ASSERT(rok.success, "In-bounds access into non-register vector .param (.v4/.v2/.v8) must succeed: " + rok.error_msg);
        const auto& pdesc = rok.entry_plans.at("vec_param_ok").params();
        KG_ASSERT(pdesc.size() == 4 &&
                  pdesc[1].byte_size == 16u &&
                  pdesc[2].byte_size == 16u &&
                  pdesc[3].byte_size == 16u,
                  "Vector .param ParamAbiDesc byte_size must account for .v2/.v4/.v8 multiplier!");

        const std::string p_vec_param_oob = R"(
.version 8.0
.target sm_80
.address_size 64
.visible .entry vec_param_oob(.param .u64 out_ptr, .param .v4 .f32 pv4) {
    .reg .u64 %rd0;
    .reg .f32 %f0;
    ld.param.u64 %rd0, [out_ptr];
    ld.param.f32 %f0, [pv4 + 16];
    st.global.f32 [%rd0], %f0;
    ret;
}
)";
        auto roob = rewrite_ptx(p_vec_param_oob, cfg);
        KG_ASSERT(!roob.success, "OOB offset +16 on 16-byte `.param .v4 .f32` must be rejected fail-closed!");
    }

    // 5. SandboxRuntime dynamic dispatch-path counters (Fast / Checked / Precondition-Miss)
    {
        auto fake = std::make_shared<FakeCudaDriverAdapter>();
        SandboxRuntime rt(fake, 8);
        rt.reset_dispatch_stats();
        const std::string p_disp = R"(
.version 8.0
.target sm_80
.address_size 64
.visible .entry disp_k(.param .u64 p0, .param .s32 N) {
    .reg .pred %p0;
    .reg .u32 %r0, %r1;
    .reg .u64 %rd0, %rd1, %rd2;
    ld.param.u64 %rd0, [p0];
    ld.param.s32 %r0, [N];
    mov.u32 %r1, %tid.x;
    setp.ge.s32 %p0, %r1, %r0;
    @%p0 bra DONE;
    mul.wide.s32 %rd1, %r1, 4;
    add.u64 %rd2, %rd0, %rd1;
    st.global.u32 [%rd2], %r1;
DONE:
    ret;
}
)";
        auto fb = make_synthetic_fatbin(p_disp, false);
        void* fake_fb_h = fb.data();
        void* fake_host_fn = reinterpret_cast<void*>(0x12345678ULL);
        rt.set_capture_fatbins(true);
        rt.register_fatbin(&fake_fb_h, fb.data());
        rt.register_host_function(&fake_fb_h, fake_host_fn, "disp_k");
        rt.set_capture_fatbins(false);

        rt.begin_session(50000000ULL, false, true);
        uint64_t buf_ptr = 0x50000000ULL;
        rt.register_session_region(buf_ptr, 128, KG_PERM_RW, "buf", false);

        int32_t n_ok = 32;
        void* args_ok[2] = {&buf_ptr, &n_ok};
        bool handled = false;
        rt.dispatch_cudart_launch(fake_host_fn, LaunchDims{1, 1, 1, 32, 1, 1, 0}, args_ok, nullptr, handled);
        KG_ASSERT(handled, "dispatch_cudart_launch should handle registered kernel");

        // Trigger precondition miss (n_bad = 64 -> 256 B > 128 B region -> Checked clone!)
        int32_t n_bad = 64;
        void* args_bad[2] = {&buf_ptr, &n_bad};
        rt.dispatch_cudart_launch(fake_host_fn, LaunchDims{1, 1, 1, 64, 1, 1, 0}, args_bad, nullptr, handled);

        auto ds = rt.dispatch_stats();
        KG_ASSERT(ds.fast == 1 && ds.checked == 1 && ds.precondition_misses == 1,
                  "Expected fast=1, checked=1, precond_misses=1; got fast=" + std::to_string(ds.fast) +
                      " checked=" + std::to_string(ds.checked) + " miss=" + std::to_string(ds.precondition_misses));
        rt.reset_dispatch_stats();
        auto ds0 = rt.dispatch_stats();
        KG_ASSERT(ds0.fast == 0 && ds0.watchdog == 0 && ds0.checked == 0 && ds0.precondition_misses == 0,
                  "reset_dispatch_stats must zero all counters!");
        rt.end_session();
    }
}

void test_atc27_round2_audit_hardening() {
    std::cout << "[Slice 22] Running Round-2 Audit Hardening Regressions (RO Alias Launch Paths & Mode-Tagged Trusted Driver Modules)..." << std::endl;

    // 1. R1 P1-1: prepare_graph_exec_launch and refresh_active_ctx_launch_fields MUST lazily unmap
    //    drained RO slab rw_alias_va (and remain capture-safe when stream is capturing!).
    {
        auto fake = std::make_shared<FakeCudaDriverAdapter>();
        SandboxRuntime rt(fake, 8);
        rt.set_slab_suballoc_mode(true, 256ULL * 1024ULL);
        auto& arena = rt.ensure_arena(0);

        auto src_buf = arena.allocate(4096, KG_PERM_RW, "r2_src", false);
        std::vector<uint32_t> pattern(1024, 0x13579BDFu);
        arena.copy_htod(src_buf.data_ptr, pattern.data(), 4096, nullptr);

        // Set up a tracked graph exec with a valid dctx node FIRST, then populate an RO slab copy.
        rt.begin_session(50000000ULL, /*write_only=*/false, /*enable_sace=*/true);
        const uint64_t graph_h = 0x71001ULL;
        const uint64_t node_h = 0x71002ULL;
        const uint64_t exec_h = 0x71003ULL;
        const uint64_t dctx = rt.prepare_driver_launch_ctx(0, {src_buf.data_ptr}, nullptr, 0, /*force_graph_pin=*/true);
        KG_ASSERT(dctx != 0, "prepare_driver_launch_ctx failed for graph exec test");
        rt.record_graph_kernel_node(graph_h, node_h, dctx, {src_buf.data_ptr}, /*owned_by_graph=*/true, 0, 0);
        rt.record_graph_instantiate(exec_h, graph_h);

        // Allocate an RO slab copy -> maps rw_alias_va (count == 1).
        auto ro1 = arena.allocate_copy_dtod(src_buf.data_ptr, 4096, KG_PERM_READ, "r2_ro1", false);
        KG_ASSERT(ro1.data_ptr != 0 && arena.active_ro_rw_alias_count() == 1,
                  "allocate_copy_dtod on RO slab must map rw_alias_va (expected count == 1)!");

        // Stream capture guard: prepare_graph_exec_launch on a capturing stream MUST NOT unmap!
        void* cap_stream = reinterpret_cast<void*>(0xC001ULL);
        fake->set_stream_capturing(cap_stream, true);
        rt.prepare_graph_exec_launch(exec_h, cap_stream);
        KG_ASSERT(arena.active_ro_rw_alias_count() == 1,
                  "prepare_graph_exec_launch must not unmap RO rw_alias_va during active stream capture!");

        // Non-capturing prepare_graph_exec_launch MUST lazily unmap drained RO rw_alias_va!
        rt.prepare_graph_exec_launch(exec_h, nullptr);
        KG_ASSERT(arena.active_ro_rw_alias_count() == 0 && rt.arena_stats().active_ro_rw_aliases == 0,
                  "prepare_graph_exec_launch MUST leave active_ro_rw_alias_count() == 0!");

        // Also test prepare_graph_exec_launch when exec has no tracked dctx nodes (e.g. fast/empty graph exec)
        auto ro1b = arena.allocate_copy_dtod(src_buf.data_ptr, 4096, KG_PERM_READ, "r2_ro1b", false);
        KG_ASSERT(ro1b.data_ptr != 0 && arena.active_ro_rw_alias_count() == 1,
                  "second allocate_copy_dtod must remap rw_alias_va!");
        rt.prepare_graph_exec_launch(0x71099ULL, nullptr);
        KG_ASSERT(arena.active_ro_rw_alias_count() == 0,
                  "prepare_graph_exec_launch must unmap drained RO rw_alias_va even on untracked/node-less exec!");

        // Now test refresh_active_ctx_launch_fields:
        auto ro2 = arena.allocate_copy_dtod(src_buf.data_ptr, 4096, KG_PERM_READ, "r2_ro2", false);
        KG_ASSERT(ro2.data_ptr != 0 && arena.active_ro_rw_alias_count() == 1,
                  "third allocate_copy_dtod must remap rw_alias_va!");

        // During stream capture, refresh_active_ctx_launch_fields MUST NOT unmap!
        rt.refresh_active_ctx_launch_fields(dctx, 128, {src_buf.data_ptr}, false, cap_stream, 0);
        KG_ASSERT(arena.active_ro_rw_alias_count() == 1,
                  "refresh_active_ctx_launch_fields must not unmap RO rw_alias_va during active stream capture!");
        fake->set_stream_capturing(cap_stream, false);

        // Non-capturing refresh_active_ctx_launch_fields MUST unmap drained RO rw_alias_va!
        rt.refresh_active_ctx_launch_fields(dctx, 128, {src_buf.data_ptr}, true, nullptr, 0);
        KG_ASSERT(arena.active_ro_rw_alias_count() == 0 && rt.arena_stats().active_ro_rw_aliases == 0,
                  "refresh_active_ctx_launch_fields MUST leave active_ro_rw_alias_count() == 0!");

        rt.destroy_graph_exec(exec_h);
        rt.destroy_graph(graph_h);
        rt.end_session();
        arena.free_all_allocations();
    }

    // 2. R1 P1-3: Mode-tagged trusted_driver_modules_ (0=untrusted, 1=write_only, 2=full)
    //    must reject write_only-only CUmodule/CUfunction during a KG-Full session!
    {
        auto fake = std::make_shared<FakeCudaDriverAdapter>();
        SandboxRuntime rt(fake, 8);
        const uint64_t mod_wo = 0x88001ULL;
        const uint64_t mod_wo_alias = 0x88002ULL;
        const uint64_t fn_wo = 0x88101ULL;
        const uint64_t fn_wo_alias = 0x88102ULL;
        const uint64_t mod_full = 0x88003ULL;
        const uint64_t fn_full = 0x88103ULL;

        rt.record_trusted_driver_module(mod_wo, SandboxRuntime::kDriverTrustWriteOnly);
        rt.alias_driver_module(mod_wo_alias, mod_wo);
        rt.record_driver_function(fn_wo, mod_wo, "k_wo");
        rt.alias_driver_function(fn_wo_alias, fn_wo);

        rt.record_trusted_driver_module(mod_full, SandboxRuntime::kDriverTrustFull);
        rt.record_driver_function(fn_full, mod_full, "k_full");

        KG_ASSERT(rt.driver_module_trust_mode(mod_wo) == SandboxRuntime::kDriverTrustWriteOnly &&
                  rt.driver_module_trust_mode(mod_wo_alias) == SandboxRuntime::kDriverTrustWriteOnly &&
                  rt.driver_module_trust_mode(mod_full) == SandboxRuntime::kDriverTrustFull &&
                  rt.driver_module_trust_mode(0x88999ULL) == SandboxRuntime::kDriverTrustUntrusted,
                  "driver_module_trust_mode mismatch!");

        // During KG-WO session: both write_only (1) and full (2) are trusted
        rt.begin_session(50000000ULL, /*write_only=*/true, /*enable_sace=*/true);
        KG_ASSERT(rt.is_trusted_driver_function(fn_wo) &&
                  rt.is_trusted_driver_function(fn_wo_alias) &&
                  rt.is_trusted_driver_function(fn_full),
                  "Both WO and Full trusted functions should be admitted during KG-WO session!");
        rt.end_session();

        // During KG-Full session: write_only (1) MUST be rejected; full (2) MUST remain trusted!
        rt.begin_session(50000000ULL, /*write_only=*/false, /*enable_sace=*/true);
        KG_ASSERT(!rt.is_trusted_driver_function(fn_wo) && !rt.is_trusted_driver_function(fn_wo_alias),
                  "write_only-only driver function MUST be rejected during KG-Full session!");
        KG_ASSERT(rt.is_trusted_driver_function(fn_full),
                  "Full-mode trusted driver function must remain admitted during KG-Full session!");
        rt.end_session();

        // Unloading mod_wo revokes its trust entry and associated function
        rt.unregister_driver_module(mod_wo);
        KG_ASSERT(rt.driver_module_trust_mode(mod_wo) == SandboxRuntime::kDriverTrustUntrusted &&
                  !rt.is_trusted_driver_function(fn_wo),
                  "unregister_driver_module must revoke trust entry!");
    }
}

void test_atc27_pc_review_soundness_and_tier2_va_cache() {
    std::cout << "[Slice 23: ATC '27 PC Review Fixes — WGMMA Warpgroup Soundness & Tier-2 VMM VA Cache]" << std::endl;

    // 1. Single-warp predicated wgmma.mma_async (warp-uniform (tid.x >> 5) == 0) MUST fail closed even with opt-in!
    {
        const std::string single_warp_wgmma_ptx = R"(
.version 8.7
.target sm_90a
.address_size 64
.visible .entry wgmma_single_warp(.param .u64 da, .param .u64 db) {
    .reg .u32 %r<4>;
    .reg .pred %p1;
    .reg .b64 %rd<4>;
    .reg .f32 %f<4>;
    .shared .align 128 .b8 sm[8192];
    ld.param.u64 %rd1, [da];
    ld.param.u64 %rd2, [db];
    mov.u32 %r1, %tid.x;
    shr.u32 %r2, %r1, 5;
    setp.eq.u32 %p1, %r2, 0;
    @%p1 wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 {%f0, %f1, %f2, %f3}, %rd1, %rd2, 1, 1, 1, 0, 0;
    ret;
}
)";
        RewriteConfig cfg;
        cfg.analysis.allow_unverified_sm90_wgmma = true;
        cfg.enable_dual_entry_dispatch = true;
        auto rr = rewrite_ptx(single_warp_wgmma_ptx, cfg);
        KG_ASSERT(!rr.success && rr.error_msg.find("128-thread warpgroup") != std::string::npos,
                  "Single-warp predicated wgmma must fail closed, got success=" + std::to_string(rr.success) +
                  " err=" + rr.error_msg);
    }

    // 2. FullWarpgroups128 rejects blockDim=(32,1,1) and accepts blockDim=(128,1,1); KG-WO still guards wgmma descriptors!
    {
        const std::string cta_uni_wgmma_ptx = R"(
.version 8.7
.target sm_90a
.address_size 64
.visible .entry wgmma_cta_uni(.param .u64 da, .param .u64 db) {
    .reg .b64 %rd<4>;
    .reg .f32 %f<4>;
    .shared .align 128 .b8 sm[8192];
    ld.param.u64 %rd1, [da];
    ld.param.u64 %rd2, [db];
    wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 {%f0, %f1, %f2, %f3}, %rd1, %rd2, 1, 1, 1, 0, 0;
    ret;
}
)";
        RewriteConfig cfg;
        cfg.analysis.allow_unverified_sm90_wgmma = true;
        cfg.analysis.write_only_sfi = true;
        cfg.enable_dual_entry_dispatch = true;
        auto rr = rewrite_ptx(cta_uni_wgmma_ptx, cfg);
        KG_ASSERT(rr.success, "CTA-uniform experimental wgmma failed: " + rr.error_msg);
        KG_ASSERT(rr.rewritten_ptx.find("0x3FF1C000C000C000U") != std::string::npos &&
                      rr.rewritten_ptx.find("16383") != std::string::npos,
                  "KG-WO must NOT skip wgmma shared descriptor bounds/reserved-bit checks!");
        const auto* plan = rr.find_entry_plan("wgmma_cta_uni");
        KG_ASSERT(plan != nullptr, "missing entry plan for wgmma_cta_uni");
        RegionSnapshot snap;
        LaunchPolicy pol{50000000ULL, KG_DEFAULT_STRIDE_MASK};
        auto prep32 = plan->prepare_launch(snap, {0ULL, 0ULL}, LaunchDims{1, 1, 1, 32, 1, 1, 0}, pol);
        KG_ASSERT(!prep32.preconditions_satisfied && prep32.used_checked_clone,
                  "blockDim=32 must FAIL FullWarpgroups128 precondition for wgmma!");
        auto prep128 = plan->prepare_launch(snap, {0ULL, 0ULL}, LaunchDims{1, 1, 1, 128, 1, 1, 0}, pol);
        KG_ASSERT(prep128.preconditions_satisfied && !prep128.used_checked_clone,
                  "blockDim=128 must PASS FullWarpgroups128 precondition for wgmma!");
    }

    // 3. Tier-2 VMM VA-cached block pool: zero reserve/map on reuse, DMA blocked on idle blocks, ref bypasses pool, cap enforced
    {
        auto fake = std::make_shared<FakeCudaDriverAdapter>();
        VmmArena arena(0, /*enable_handle_caching=*/true, fake);
        arena.init();
        arena.set_slab_suballoc(true, 256ULL * 1024ULL);

        const size_t sz64 = 64ULL * 1024ULL * 1024ULL;
        auto a1 = arena.allocate(sz64, KG_PERM_RW, "t2_64m_a", false);
        const size_t gran_after_first = fake->live_granule_count();
        arena.free_allocation(a1.id);

        auto st1 = arena.stats();
        KG_ASSERT(st1.cached_va_slots == 1, "freed 64 MiB Tier-2 block must enter VA block cache");
        bool is_ref = false;
        KG_ASSERT(arena.overlaps_reserved_nonwritable_va(a1.data_ptr, 4096, is_ref),
                  "DMA writes to idle cached Tier-2 VA block must be blocked");
        KG_ASSERT(arena.overlaps_ref_or_noaccess_va(a1.data_ptr, 4096, is_ref),
                  "DMA reads from idle cached Tier-2 VA block must be blocked");
        // Verify session-teardown hardware PROT_NONE sweep and seamless re-enable on reuse
        arena.lock_cached_tier2_blocks_noaccess();
        KG_ASSERT(fake->query_va_perms(a1.data_ptr) == KG_PERM_NONE,
                  "lock_cached_tier2_blocks_noaccess() must hardware-lock idle cached Tier-2 VA blocks to PROT_NONE");

        auto a2 = arena.allocate(sz64, KG_PERM_RW, "t2_64m_b", false);
        KG_ASSERT(a2.data_ptr == a1.data_ptr && a2.va_base == a1.va_base,
                  "re-allocating identical 64 MiB Tier-2 size must reuse cached VA block");
        KG_ASSERT(fake->query_va_perms(a2.data_ptr) == KG_PERM_RW,
                  "reused Tier-2 VA block must restore requested KG_PERM_RW");
        KG_ASSERT(fake->live_granule_count() == gran_after_first,
                  "Tier-2 VA block cache hit must allocate 0 new granules");
        KG_ASSERT(arena.stats().cached_va_slots == 0, "popped block must leave cached_va_slots==0");
        arena.free_allocation(a2.id);

        // Ground-truth ref tensor MUST bypass Tier-2 VA cache on free!
        auto ref_t2 = arena.allocate(4ULL * 1024ULL * 1024ULL, KG_PERM_READ, "gt_t2", true);
        arena.free_allocation(ref_t2.id);
        KG_ASSERT(arena.stats().cached_va_slots == 1,
                  "freed ground-truth ref Tier-2 allocation must NOT enter warm VA cache");

        // Cap enforcement: freeing 5 x 64 MiB (= 320 MiB > 256 MiB cap) must evict oldest cached block
        std::vector<VmmAllocation> bigs;
        for (int i = 0; i < 5; ++i) {
            bigs.push_back(arena.allocate(sz64, KG_PERM_RW, "cap_" + std::to_string(i), false));
        }
        for (const auto& b : bigs) arena.free_allocation(b.id);
        auto st_cap = arena.stats();
        KG_ASSERT(st_cap.cached_va_slots <= 4,
                  "Tier-2 VA block cache must cap cached bytes at <= 256 MiB (<= 4 x 64 MiB)");
        arena.free_all_allocations();
        KG_ASSERT(arena.stats().cached_va_slots == 0, "free_all_allocations must drain Tier-2 VA cache");
    }
}

} // namespace

int main() {
    test_launch_planner_and_alignment_soundness();
    test_ptx_ir_completeness_and_bugfixes();
    test_device_func_policy_and_admission_gate();
    test_fault_report_and_fatbin_extraction();
    test_vmm_arena_and_sandbox_runtime_with_fake_driver();
    test_atc27_sace_soundness_and_hopper_upgrades();
    test_atc27_runtime_multistream_cudagraph_and_antitamper();
    test_atc27_soundness_and_perf_regressions();
    test_atc27_review_fixes_comprehensive();
    test_adversarial_audit_regressions();
    test_atc27_roadmap_soundness_and_concurrency();
    test_adversarial_round2_soundness_and_cudagraph_regressions();
    test_boost_waves1_to_4_soundness_and_perf();
    test_review_audit_soundness_escapes_and_perf_fixes();
    test_atomic_free_all_cold_blocks_and_ctx_cache_coherency();
    test_atc27_w1_1_to_w1_6_comprehensive_unit_regressions();
    test_adversarial_round3_soundness_and_graph_regressions();
    test_atc27_round4_w1_soundness_fixes();
    test_atc27_round5_adversarial_security_regressions();
    test_atc27_round6_security_audit_regressions();
    test_atc27_round7_revision_fixes();
    test_atc27_round2_audit_hardening();
    test_atc27_pc_review_soundness_and_tier2_va_cache();
    std::cout << "[kg_cpu_unit_test] All Slices PASS!" << std::endl;
    return 0;
}
