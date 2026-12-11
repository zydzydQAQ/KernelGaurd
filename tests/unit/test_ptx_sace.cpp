#include "kernelguard/abi.hpp"
#include "kernelguard/ptx_rewriter.hpp"
#include "test_common.hpp"

#include <cstdint>
#include <cstring>
#include <sstream>
#include <string>
#include <vector>

using namespace kernelguard;

namespace {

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

void test_launch_planner_alignment_and_500_regions() {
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

    RewriteConfig cfg_dual;
    cfg_dual.abi_mode = CtxAbiMode::ConstSymbol;
    cfg_dual.enable_dual_entry_dispatch = true;
    auto rr = rewrite_ptx(vec4_ptx, cfg_dual);
    KG_ASSERT(rr.success, "vec4 rewrite failed: " + rr.error_msg);
    KG_ASSERT(rr.stats.total_global_mem_ops == 2 && rr.stats.eliminated_static_affine == 2 &&
                  rr.stats.dynamic_fast_checks == 0,
              "expected 2/2 SACE eliminations on vec4_copy");

    const RewrittenEntryPlan* plan = rr.find_entry_plan("vec4_copy");
    KG_ASSERT(plan != nullptr, "missing entry plan for vec4_copy");
    KG_ASSERT(plan->has_checked_clone() && plan->checked_entry_name() == "vec4_copy__kg_checked",
              "ConstSymbol dual-entry must emit checked clone");
    KG_ASSERT(!plan->fast_entry_uses_ctx(), "100% SACE dual-entry fast clone must not need ctx");
    KG_ASSERT(plan->orig_param_count() == 3 && plan->precondition_count() >= 2,
              "expected 3 params and >= 2 canonical preconditions");
    KG_ASSERT(rr.rewritten_ptx.find(".entry vec4_copy(") != std::string::npos &&
                  rr.rewritten_ptx.find(".entry vec4_copy__kg_checked(") != std::string::npos,
              "dual-entry PTX must declare both fast and checked entries");

    RegionSnapshot snap;
    snap.regions.push_back(RegionEntry{0x10000000ULL, 4096, KG_PERM_READ, 1, false, "in"});
    snap.regions.push_back(RegionEntry{0x20000000ULL, 4096, KG_PERM_RW, 2, false, "out"});
    snap.regions.push_back(RegionEntry{0x30000000ULL, 4096, KG_PERM_NONE, 3, true, "ref"});

    LaunchDims dims{1, 1, 1, 256, 1, 1, 0};
    LaunchPolicy pol{50000000ULL, 0x3FFu};

    // Valid 16B-aligned pointers -> Fast entry
    uint64_t p_in = 0x10000000ULL;
    uint64_t p_out = 0x20000000ULL;
    int32_t n_vec4 = 256;
    void* cudart_args[3] = {&p_in, &p_out, &n_vec4};

    PreparedLaunch prep_ok = plan->prepare_launch_from_cudart(snap, cudart_args, dims, pol);
    KG_ASSERT(prep_ok.preconditions_satisfied && !prep_ok.used_checked_clone &&
                  prep_ok.target_entry == "vec4_copy" && prep_ok.host_ctx.host_precond_ok == 1,
              "aligned in-bounds launch must select fast entry");
    KG_ASSERT(prep_ok.host_ctx.num_regions == 2 &&
                  prep_ok.host_ctx.ref_base == 0x30000000ULL &&
                  prep_ok.host_ctx.ref_end == 0x30001000ULL &&
                  prep_ok.host_ctx.param_region_map[0] == 0 &&
                  prep_ok.host_ctx.param_region_map[1] == 1 &&
                  prep_ok.host_ctx.check_stride_mask == 0x3FFu,
              "host_ctx metadata and param_region_map mismatch");

    // Misaligned (+4B) pointer on v4.f32 -> Checked clone
    uint64_t p_misaligned = 0x10000004ULL;
    void* cudart_mis[3] = {&p_misaligned, &p_out, &n_vec4};
    PreparedLaunch prep_mis = plan->prepare_launch_from_cudart(snap, cudart_mis, dims, pol);
    KG_ASSERT(!prep_mis.preconditions_satisfied && prep_mis.used_checked_clone &&
                  prep_mis.target_entry == "vec4_copy__kg_checked" &&
                  prep_mis.host_ctx.host_precond_ok == 0,
              "4-byte misaligned v4.f32 pointer must fall back to checked clone");

    // Protected ground-truth ref pointer as output -> Checked clone
    uint64_t p_ref = 0x30000000ULL;
    void* cudart_tamper[3] = {&p_in, &p_ref, &n_vec4};
    PreparedLaunch prep_tamper = plan->prepare_launch_from_cudart(snap, cudart_tamper, dims, pol);
    KG_ASSERT(!prep_tamper.preconditions_satisfied && prep_tamper.used_checked_clone &&
                  prep_tamper.target_entry == "vec4_copy__kg_checked",
              "protected ref pointer must fall back to checked clone");

    // Single-entry mode (inline slow fallback): no separate checked clone, fast_entry_uses_ctx == true
    RewriteConfig cfg_single;
    cfg_single.abi_mode = CtxAbiMode::ConstSymbol;
    cfg_single.enable_dual_entry_dispatch = false;
    auto rr_single = rewrite_ptx(vec4_ptx, cfg_single);
    const RewrittenEntryPlan* plan_single = rr_single.find_entry_plan("vec4_copy");
    KG_ASSERT(rr_single.success && plan_single != nullptr &&
                  !plan_single->has_checked_clone() && plan_single->fast_entry_uses_ctx(),
              "single-entry mode must keep ctx usage without emitting separate checked clone");
    KG_ASSERT(rr_single.rewritten_ptx.find(".entry vec4_copy__kg_checked") == std::string::npos,
              "single-entry mode must not emit __kg_checked symbol");

    // >128 active regions (500 unsorted tensors) must NOT truncate
    RegionSnapshot snap500;
    for (uint32_t i = 0; i < 500; ++i) {
        uint64_t base = 0x500000000ULL + static_cast<uint64_t>(499 - i) * 0x10000ULL;
        snap500.regions.push_back(RegionEntry{base, 4096, KG_PERM_RW, i + 1, false, ""});
    }
    uint64_t p_hi_in = 0x500000000ULL + 450ULL * 0x10000ULL;
    uint64_t p_hi_out = 0x500000000ULL + 451ULL * 0x10000ULL;
    void* cudart_500[3] = {&p_hi_in, &p_hi_out, &n_vec4};
    PreparedLaunch prep_500 = plan->prepare_launch_from_cudart(snap500, cudart_500, dims, pol);
    KG_ASSERT(prep_500.host_ctx.num_regions == 500 &&
                  prep_500.preconditions_satisfied && !prep_500.used_checked_clone &&
                  prep_500.host_ctx.param_region_map[0] == 450 &&
                  prep_500.host_ctx.param_region_map[1] == 451,
              "500-region snapshot must bind sorted indices 450/451 cleanly");
}

void test_ptx_ir_parsing_high_vreg_and_write_only_sfi() {
    // 1. Inline user label + >512 virtual regs + barrier 14/15 + cp.async (full vs write_only)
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

    bar.sync 14;
    @%p1 bar.sync 15;

$L_INLINE_LOAD: @%p1 ld.global.u64 %rd750, [%rd700];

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
    KG_ASSERT(rr.stats.total_global_mem_ops >= 4 && rr.stats.total_shared_mem_ops >= 2 &&
                  rr.stats.soft_barriers_rewritten >= 1,
              "expected global, shared cp.async, and divergent barrier instrumentation");
    // High-vreg (>=256) architectural invariant: zero atom.global.or/add to prevent ptxas register collapse
    KG_ASSERT(rr.rewritten_ptx.find("atom.global.or.b32") == std::string::npos &&
                  rr.rewritten_ptx.find("atom.global.add.u32") == std::string::npos,
              "high-vreg (>=256) function must emit zero atom.global.or/add instructions");

    RewriteConfig cfg_wo;
    cfg_wo.analysis.write_only_sfi = true;
    auto rr_wo = rewrite_ptx(tricky_ptx, cfg_wo);
    KG_ASSERT(rr_wo.success, "write-only tricky_ptx rewrite failed");
    // Behavioral write_only_sfi check under SACE: KG-Full enforces p_src read preconditions,
    // whereas write_only_sfi elides read-only p_src checks while keeping dynamic shared cp.async write checks.
    const auto* pl_full = rr.find_entry_plan("tricky_kernel");
    const auto* pl_wo = rr_wo.find_entry_plan("tricky_kernel");
    KG_ASSERT(pl_full != nullptr && pl_wo != nullptr, "tricky_kernel entry plans missing");
    RegionSnapshot dst_only;
    dst_only.regions.push_back(RegionEntry{0x200000000ULL, 4096, KG_PERM_RW, 1, false, "dst"});
    LaunchPolicy tricky_pol{50000000ULL, KG_DEFAULT_STRIDE_MASK};
    auto full_dst_only = pl_full->prepare_launch(
        dst_only, {0x100000000ULL, 0x200000000ULL}, LaunchDims{1, 1, 1, 32, 1, 1, 0}, tricky_pol);
    auto wo_dst_only = pl_wo->prepare_launch(
        dst_only, {0x100000000ULL, 0x200000000ULL}, LaunchDims{1, 1, 1, 32, 1, 1, 0}, tricky_pol);
    KG_ASSERT(!full_dst_only.preconditions_satisfied && wo_dst_only.preconditions_satisfied,
              "write_only_sfi must elide read-only p_src preconditions while KG-Full enforces them");
    KG_ASSERT((rr_wo.stats.dynamic_fast_checks + rr_wo.stats.dynamic_scan_checks) >= 1,
              "write_only_sfi must still keep dynamic cp.async shared write check");
    // Also verify dynamic check reduction directly with SACE disabled (ld.global + cp.async global read elided).
    RewriteConfig cfg_ns = cfg;
    cfg_ns.analysis.enable_sace = false;
    RewriteConfig cfg_wo_ns = cfg_wo;
    cfg_wo_ns.analysis.enable_sace = false;
    auto rr_ns = rewrite_ptx(tricky_ptx, cfg_ns);
    auto rr_wo_ns = rewrite_ptx(tricky_ptx, cfg_wo_ns);
    KG_ASSERT(rr_ns.success && rr_wo_ns.success, "no-SACE tricky_ptx rewrites must succeed");
    KG_ASSERT((rr_wo_ns.stats.dynamic_fast_checks + rr_wo_ns.stats.dynamic_scan_checks) <
                  (rr_ns.stats.dynamic_fast_checks + rr_ns.stats.dynamic_scan_checks) &&
                  (rr_wo_ns.stats.dynamic_fast_checks + rr_wo_ns.stats.dynamic_scan_checks) >= 2,
              "write_only_sfi must elide global read checks while retaining global store and cp.async shared write checks");

    // 2. High-vreg (>=256) kernel combining loop watchdog + divergent CTA/warp barrier + trap + store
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
    RewriteConfig cfg_hv_ns = cfg;
    cfg_hv_ns.analysis.enable_sace = false;
    auto rr_hv = rewrite_ptx(hv_all_ptx, cfg_hv_ns);
    KG_ASSERT(rr_hv.success && rr_hv.stats.instrumented_loop_backedges >= 1 &&
                  rr_hv.stats.soft_barriers_rewritten >= 1 &&
                  (rr_hv.stats.dynamic_fast_checks + rr_hv.stats.dynamic_scan_checks) >= 1,
              "hv_all must instrument loop, barrier, and global store");
    KG_ASSERT(rr_hv.rewritten_ptx.find("trap;") == std::string::npos &&
                  rr_hv.rewritten_ptx.find("atom.global.or.b32") == std::string::npos &&
                  rr_hv.rewritten_ptx.find("atom.global.add.u32") == std::string::npos,
              "high-vreg hv_all must rewrite trap and emit zero atom.global.or/add");
    auto rr_hv_sace = rewrite_ptx(hv_all_ptx, cfg);
    KG_ASSERT(rr_hv_sace.success && rr_hv_sace.stats.instrumented_loop_backedges >= 1 &&
                  rr_hv_sace.stats.soft_barriers_rewritten >= 1 &&
                  rr_hv_sace.rewritten_ptx.find("atom.global.or.b32") == std::string::npos &&
                  rr_hv_sace.rewritten_ptx.find("atom.global.add.u32") == std::string::npos,
              "high-vreg hv_all with SACE enabled must also emit zero atom.global.or/add");

    // 3. Same-line `;` + multi-line /* ... */ block comments + multi-line vector & spaced brackets
    {
        const std::string semi_ptx = R"(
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
        auto rr_s = rewrite_ptx(semi_ptx, cfg_nosace);
        KG_ASSERT(rr_s.success && rr_s.stats.total_global_mem_ops == 1 &&
                      (rr_s.stats.dynamic_fast_checks + rr_s.stats.dynamic_scan_checks) >= 1,
                  "second statement after `;` on same line must be parsed and guarded");

        const std::string ml_ptx = R"(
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
        auto rr_ml = rewrite_ptx(ml_ptx, cfg);
        KG_ASSERT(rr_ml.success && rr_ml.stats.total_global_mem_ops == 2,
                  "multi-line vector & spaced bracket PTX must parse 2 global mem ops");
    }

    // 4. Valid octal offset (-010 == -8) vs invalid octal (089) fail-closed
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
        auto r_ok = rewrite_ptx(p_oct, cfg);
        KG_ASSERT(r_ok.success && r_ok.stats.total_global_mem_ops == 1 &&
                      r_ok.stats.eliminated_static_affine == 0,
                  "valid octal -010 must parse cleanly and require dynamic bounds check");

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
        KG_ASSERT(!rewrite_ptx(p_bad, cfg).success, "invalid octal 089 must fail-closed");
    }

    // 5. Param ABI parsing: .b128, spaced array, .ptr .shared/.local, vector .param .v2/.v4/.v8,
    //    dot-joined .param.u64/.param.s16, and explicit .align vs post-.ptr pointee .align
    {
        RewriteConfig cfg_dual;
        cfg_dual.enable_dual_entry_dispatch = true;

        const std::string p_b128 = R"(
.version 8.0
.target sm_80
.address_size 64
.visible .entry abi_b128(.param .align 16 .b128 p0, .param .align 4 .b8 p1 [ 16 ]) {
    .reg .b32 %r<4>;
    ld.param.u32 %r0, [p0 + 12];
    ld.param.u32 %r1, [p1 + 12];
    ret;
}
)";
        auto rb = rewrite_ptx(p_b128, cfg_dual);
        KG_ASSERT(rb.success && rb.find_entry_plan("abi_b128")->params()[0].byte_size == 16u &&
                      rb.find_entry_plan("abi_b128")->params()[1].byte_size == 16u,
                  ".b128 and spaced byte-array params must report byte_size == 16");

        const std::string p_vec_param = R"(
.version 8.0
.target sm_80
.address_size 64
.visible .entry vec_param_ok(
    .param .u64 out_ptr,
    .param .v4 .f32 pv4,
    .param .v2 .u64 pv2,
    .param .v8 .u16 pv8
) {
    .reg .u64 %rd0, %rd1; .reg .f32 %f0; .reg .u16 %h0;
    ld.param.u64 %rd0, [out_ptr];
    ld.param.f32 %f0, [pv4 + 12];
    ld.param.u64 %rd1, [pv2 + 8];
    ld.param.u16 %h0, [pv8 + 14];
    st.global.f32 [%rd0], %f0;
    ret;
}
)";
        auto rv = rewrite_ptx(p_vec_param, cfg_dual);
        KG_ASSERT(rv.success, "valid vector .param access failed: " + rv.error_msg);
        const auto& vp = rv.find_entry_plan("vec_param_ok")->params();
        KG_ASSERT(vp.size() == 4 && vp[1].byte_size == 16u && vp[2].byte_size == 16u && vp[3].byte_size == 16u,
                  "vector .param byte_size must account for .v2/.v4/.v8 multiplier");

        const std::string p_vec_oob = R"(
.version 8.0
.target sm_80
.address_size 64
.visible .entry vec_param_oob(.param .u64 out_ptr, .param .v4 .f32 pv4) {
    .reg .u64 %rd0; .reg .f32 %f0;
    ld.param.u64 %rd0, [out_ptr];
    ld.param.f32 %f0, [pv4 + 16];
    st.global.f32 [%rd0], %f0;
    ret;
}
)";
        KG_ASSERT(!rewrite_ptx(p_vec_oob, cfg_dual).success,
                  "OOB offset +16 on 16-byte .param .v4 .f32 must fail-closed");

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
        auto rdp = rewrite_ptx(p_dot_param, cfg_dual);
        KG_ASSERT(rdp.success && rdp.stats.eliminated_static_affine == 1, "dot-joined param kernel must SACE-eliminate");
        const auto* pl_dp = rdp.find_entry_plan("r3_dot_param");
        KG_ASSERT(pl_dp->params()[0].ptx_type == ".u64" && pl_dp->params()[0].byte_size == 8u &&
                      pl_dp->params()[1].ptx_type == ".s16" && pl_dp->params()[1].byte_size == 2u,
                  "dot-joined .param.u64/.param.s16 must normalize type and byte_size");
        RegionSnapshot snap_dp{{{0x100000ULL, 4096, KG_PERM_RW, 1, false, "buf"}}};
        auto prep_neg = pl_dp->prepare_launch(snap_dp, {0x100000ULL, 0xFFFFULL}, LaunchDims{1, 1, 1, 32, 1, 1, 0});
        KG_ASSERT(!prep_neg.preconditions_satisfied && prep_neg.used_checked_clone,
                  "negative .param.s16 (-1 == 0xFFFF) must fail SACE precondition");
        auto prep_pos = pl_dp->prepare_launch(snap_dp, {0x100000ULL, 32ULL}, LaunchDims{1, 1, 1, 32, 1, 1, 0});
        KG_ASSERT(prep_pos.preconditions_satisfied && !prep_pos.used_checked_clone,
                  "positive .param.s16 (32) must pass SACE precondition");

        const std::string p_align = R"(
.version 8.0
.target sm_80
.address_size 64
.visible .entry align_abi(
    .param .u8 a,
    .param .align 32 .u64 .ptr .global .align 1 p1,
    .param .u64 .ptr .global .align 16 p2,
    .param .align 4 .b8 s[20]
) {
    .reg .u64 %rd0;
    ld.param.u64 %rd0, [p1];
    st.global.u32 [%rd0], 1;
    ret;
}
)";
        auto ra = rewrite_ptx(p_align, cfg_dual);
        KG_ASSERT(ra.success, "aligned ptr/byte-array param kernel failed");
        const auto& aps = ra.find_entry_plan("align_abi")->params();
        KG_ASSERT(aps.size() == 4 && aps[0].align == 1u && aps[1].align == 32u &&
                      aps[2].align == 8u && aps[3].align == 4u && aps[3].byte_size == 20u,
                  "ParamAbiDesc must preserve param-bank .align without pointee .align clobbering");

        const std::string p_ptr_spaces = R"(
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
        KG_ASSERT(rewrite_ptx(p_ptr_spaces, cfg_dual).success,
                  "body .param .u64 .ptr .shared/.local must rewrite cleanly");
    }

    // 6. All 16 barrier IDs 0..15, nested-scope high-vreg 6-pointer kernel, and call return-tuple prefix
    {
        std::ostringstream b16;
        b16 << ".version 8.0\n.target sm_80\n.address_size 64\n.visible .entry c6_16bars() {\n"
            << "    .reg .pred %p1; .reg .u32 %r1; mov.u32 %r1, %tid.x; setp.eq.u32 %p1, %r1, 0;\n";
        for (int b = 0; b < 16; ++b) b16 << "    @%p1 bar.sync " << b << ";\n";
        b16 << "    ret;\n}\n";
        auto r_b16 = rewrite_ptx(b16.str(), cfg);
        KG_ASSERT(r_b16.success && r_b16.stats.soft_barriers_rewritten == 16 &&
                      r_b16.rewritten_ptx.find("bar.sync -1;") == std::string::npos,
                  "all-16 barrier IDs must rewrite cleanly without invalid 'bar.sync -1;'");

        std::ostringstream od;
        od << ".version 8.0\n.target sm_80\n.address_size 64\n"
           << ".visible .entry c6_nested_od(.param .u64 p0, .param .u64 p1, .param .u64 p2, .param .u64 p3, .param .u64 p4, .param .u64 p5) {\n"
           << "    .reg .u32 %r<520>; .reg .u64 %rd<8>;\n"
           << "    ld.param.u64 %rd0, [p0]; ld.param.u64 %rd1, [p1]; ld.param.u64 %rd2, [p2];\n"
           << "    ld.param.u64 %rd3, [p3]; ld.param.u64 %rd4, [p4]; ld.param.u64 %rd5, [p5];\n"
           << "    mov.u32 %r1, %tid.x; mul.wide.u32 %rd6, %r1, 4; add.u64 %rd7, %rd0, %rd6;\n"
           << "    {\n        st.global.u32 [%rd7], %r1;\n    }\n    ret;\n}\n";
        auto r_od = rewrite_ptx(od.str(), cfg);
        KG_ASSERT(r_od.success && (r_od.stats.dynamic_fast_checks + r_od.stats.dynamic_scan_checks) >= 1,
                  "nested-scope high-vreg 6-pointer kernel must rewrite cleanly");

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
        const auto* call_plan = r_call.find_entry_plan("c6_call_ret_prefix");
        KG_ASSERT(r_call.success && call_plan != nullptr &&
                      r_call.stats.total_shared_mem_ops >= 1 &&
                      r_call.stats.total_global_mem_ops >= 1,
                  "call return tuple containing callee name prefix must rewrite cleanly");
    }
}

void test_admission_gate_opcodes_directives_and_limits() {
    RewriteConfig cfg;
    cfg.enable_dual_entry_dispatch = true;

    // 1. Pure ALU .func passes; unsafe .func instrumented in BOTH ExtraParam and ConstSymbol
    const std::string pure_func_ptx = R"(
.version 8.0
.target sm_80
.address_size 64
.func (.reg .f32 %ret0) fast_sq(.reg .f32 %x) { mul.f32 %ret0, %x, %x; ret; }
.visible .entry kern_pure(.param .u64 p_out) {
    .reg .b64 %rd<4>; .reg .f32 %f<4>;
    ld.param.u64 %rd1, [p_out];
    mov.f32 %f1, 0f40400000;
    call (%f2), fast_sq, (%f1);
    st.global.f32 [%rd1], %f2;
    ret;
}
)";
    KG_ASSERT(rewrite_ptx(pure_func_ptx, cfg).success, "pure ALU .func must be accepted");

    const std::string unsafe_func_ptx = R"(
.version 8.0
.target sm_80
.address_size 64
.func sneaky_store(.reg .u64 %ptr) {
    .reg .f32 %f1; mov.f32 %f1, 0f3f800000; st.global.f32 [%ptr], %f1; ret;
}
.visible .entry kern_sneaky(.param .u64 p_out) {
    .reg .b64 %rd1; ld.param.u64 %rd1, [p_out]; call sneaky_store, (%rd1); ret;
}
)";
    RewriteConfig cfg_extra = cfg;
    cfg_extra.abi_mode = CtxAbiMode::ExtraParam;
    auto rr_extra = rewrite_ptx(unsafe_func_ptx, cfg_extra);
    KG_ASSERT(rr_extra.success && rr_extra.stats.total_global_mem_ops == 1 &&
                  (rr_extra.stats.dynamic_fast_checks + rr_extra.stats.dynamic_scan_checks) >= 1 &&
                  rr_extra.rewritten_ptx.find("__kg_ctx_global") == std::string::npos,
              "ExtraParam must instrument .func without emitting __kg_ctx_global");

    RewriteConfig cfg_const = cfg;
    cfg_const.abi_mode = CtxAbiMode::ConstSymbol;
    auto rr_const = rewrite_ptx(unsafe_func_ptx, cfg_const);
    KG_ASSERT(rr_const.success && rr_const.stats.total_global_mem_ops == 1 &&
                  (rr_const.stats.dynamic_fast_checks + rr_const.stats.dynamic_scan_checks) >= 1,
              "ConstSymbol must instrument st.global inside .func");

    // 2. Soft assert / trap / __assertfail elimination
    const std::string assert_trap_ptx = R"(
.version 8.0
.target sm_80
.address_size 64
.extern .func __assertfail(.param .b64 a0, .param .b64 a1, .param .b32 a2, .param .b64 a3, .param .b64 a4);
.visible .entry kern_assert(.param .u64 p_out, .param .s32 bad) {
    .reg .pred %p<2>; .reg .b32 %r<2>;
    ld.param.s32 %r1, [bad];
    setp.ne.s32 %p1, %r1, 0;
    @!%p1 bra $OK;
    { .param .b64 p0; .param .b64 p1; .param .b32 p2; .param .b64 p3; .param .b64 p4;
      call.uni __assertfail, (p0, p1, p2, p3, p4); }
    trap;
$OK:
    ret;
}
)";
    auto rr_assert = rewrite_ptx(assert_trap_ptx, cfg);
    KG_ASSERT(rr_assert.success && rr_assert.find_entry_plan("kern_assert")->fast_entry_uses_ctx() &&
                  rr_assert.rewritten_ptx.find("trap;") == std::string::npos &&
                  rr_assert.rewritten_ptx.find("call.uni __assertfail") == std::string::npos,
              "assert/trap must rewrite cleanly into soft ctx fault exit");

    // 3. vprintf default reject vs opt-in allow
    const std::string vprintf_ptx = R"(
.version 8.0
.target sm_80
.address_size 64
.visible .entry vp_k(.param .u64 fmt, .param .u64 args) {
    .reg .b32 %r0; .reg .b64 %rd<3>;
    ld.param.u64 %rd1, [fmt]; ld.param.u64 %rd2, [args];
    call (%r0), vprintf, (%rd1, %rd2);
    ret;
}
)";
    KG_ASSERT(!rewrite_ptx(vprintf_ptx, cfg).success, "vprintf must fail-closed by default");
    RewriteConfig cfg_vp = cfg;
    cfg_vp.allow_vprintf = true;
    KG_ASSERT(rewrite_ptx(vprintf_ptx, cfg_vp).success, "vprintf must pass when allow_vprintf=true");

    // 4. Strict opcode whitelist rejections + valid ALU/wmma.mma acceptance
    const char* rejected_ops[] = {
        "multimem.ld_reduce.global.add.f32 %f1, [%rd1];",
        "tcgen05.mma.cta_group::1.kind::f16 [%r1], %rd1, %rd2, %r2;",
        "clusterlaunchcontrol.try_cancel.async.shared::cta.mbarrier::complete_tx::bytes.b128 [%r1], [%r2];",
        "wmma.load.a.sync.aligned.m16n16k16.row.f16 {%r1,%r2,%r3,%r4,%r5,%r6,%r7,%r8}, [%rd1], 16;",
        "alloca.u64 %rd2, 64;",
        "tex.2d.v4.f32.f32 {%f0, %f1, %f2, %f3}, [tex0, {%f4, %f5}];",
        "suld.b.1d.b32.trap %r1, [surf0, {%r2}];",
        "ldu.global.u32 %r1, [%rd1];",
        "discard.global.L2 [%rd1], 128;",
        "bar.red.popc.u32 %r1, 0, %p0;",
        "tensormap.replace.tile.global_address.global.b1024.b64 [%rd1], %rd2;",
        "setmaxnreg.inc.sync.aligned.u32 128;",
        "ld.global.mystery %r1, [%rd1];",
        "foo.mystery.u32 %r1, %r2, %r3;",
    };
    for (const char* op : rejected_ops) {
        std::string ptx = std::string(
            ".version 8.7\n.target sm_90a\n.address_size 64\n"
            ".visible .entry wl_bad(.param .u64 p) {\n"
            "    .reg .pred %p0; .reg .u32 %r<10>; .reg .u64 %rd<4>; .reg .f32 %f<6>;\n"
            "    ld.param.u64 %rd1, [p];\n    ") + op + "\n    ret;\n}\n";
        auto rr = rewrite_ptx(ptx, cfg);
        KG_ASSERT(!rr.success && rr.error_msg.find("PTX Admission Gate") != std::string::npos,
                  std::string("Admission Gate must reject unsafe opcode: ") + op);
    }

    const std::string ok_alu_ptx = R"(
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
    KG_ASSERT(rewrite_ptx(ok_alu_ptx, cfg).success, "valid ALU + wmma.mma must be accepted");

    // 5. Complete adversarial Admission Gate rejection matrix
    const std::vector<std::string> adversarial_cases = {
        ".version 8.0\n.target sm_80\n.extern .func mysterious(.param .u64 p);\n.visible .entry k() { .param .u64 a; call.uni mysterious, (a); ret; }\n",
        ".version 8.0\n.target sm_80\n.visible .entry k(.param .u64 f) { .reg .b64 %rd1; ld.param.u64 %rd1, [f]; call %rd1, (); ret; }\n",
        ".version 8.0\n.target sm_80\n.visible .entry k() { .reg .b32 %r<4>; call (%r0, %r1), evil_fn, (%r2); ret; }\n",
        ".version 8.0\n.target sm_80\n.extern .func (.param .b64 r) malloc(.param .b64 s);\n.visible .entry k() { ret; }\n",
        ".version 8.0\n.target sm_80\n.visible .entry k() { .reg .u32 %kg_hack; mov.u32 %kg_hack, 0; ret; }\n",
        ".version 8.0\n.target sm_80\n.visible .entry k(.param .u64 __kg_evil) { ret; }\n",
        ".version 8.0\n.target sm_80\n.visible .entry k() { $KG_FAKE: ret; }\n",
        ".version 8.0\n.target sm_80\n.visible .entry evil__kg_wd() { ret; }\n",
        ".version 8.0\n.target sm_80\n.extern .global .b8 ext_arr[];\n.visible .entry k() { ret; }\n",
        ".version 8.0\n.target sm_80\n.extern .const .b8 ext_c[];\n.visible .entry k() { ret; }\n",
        ".version 8.0\n.target sm_80\n.const .align 4 .b8 cb[64];\n.visible .entry k() { st.const.u32 [cb], 1; ret; }\n",
        ".version 8.0\n.target sm_80\n.const .align 4 .b8 cb[64];\n.visible .entry k() { .reg .u32 %r1; atom.const.add.u32 %r1, [cb], 1; ret; }\n",
        ".version 8.0\n.target sm_80\n.const .align 4 .b8 cb[64];\n.visible .entry k() { red.const.add.u32 [cb], 1; ret; }\n",
        ".version 8.0\n.target sm_80\n.func rec_a() { call rec_b, (); ret; }\n.func rec_b() { call rec_a, (); ret; }\n.visible .entry k() { call rec_a, (); ret; }\n",
        ".version 8.0\n.target sm_80\n.func f_pbar() { bar.sync 2, 64; ret; }\n.visible .entry k() { call f_pbar, (); ret; }\n",
        ".version 8.0\n.target sm_80\n.visible .entry bad_br(.param .u64 p, .param .u32 o) { .reg .b64 %rd1; .reg .b32 %r1; ld.param.u64 %rd1, [p]; ld.param.u32 %r1, [o]; st.global.u32 [%rd1 + %r1], %r1; ret; }\n",
        ".version 8.0\n.target sm_80\n.file 1 \"a.cu\"\n.visible .entry k(.param .u64 p) { .reg .u64 %rd1; ld.param.u64 %rd1, [p]; .loc 1 1 0 st.global.u32 [%rd1], 1; ret; }\n",
        ".version 8.0\n.target sm_80\n.shared .u32 s0; .visible .entry k() { ret; }\n",
        ".version 8.0\n.target sm_80 .visible .entry k() { ret; }\n",
        ".version 8.0\n.target sm_80\n.visible .entry k(.param .u64 p0) { .reg .u64 %rd<3>; ld.param.u64 %rd1, [p0]; ld.param.u64 %rd2, [p0 + 16]; ret; }\n",
        ".version 8.0\n.target sm_80\n.visible .entry k(.param .u64 p0) { .reg .u64 %rd<3>; ld.param.u64 %rd1, [p0]; ld.param.u64 %rd2, [%rd1]; ret; }\n",
        ".version 8.0\n.target sm_80\n.visible .entry k(.param .u64 p0) { .reg .b64 %rd1; ld.param.u64 %rd1, [p0 + 8]; { .param .b8 p0[64]; } ret; }\n",
        ".version 8.0\n.target sm_80\n.visible .entry real_k() { ret; }\n.alias alias_k, real_k;\n",
        ".version 8.0 .tex .u64 t0;\n.target sm_80\n.visible .entry k() { ret; }\n",
        ".version 8.0\n.target sm_80\n.pragma \"nounroll\"; .alias evil, k;\n.visible .entry k() { ret; }\n",
        ".version 8.0\n.target sm_80\n.section .debug_info { .b8 1; } .alias evil, k;\n.visible .entry k() { ret; }\n",
        ".version 8.0\n.target sm_80\n.visible .entry k() { .section .evil { .b8 1; } ret; }\n",
        ".version 8.0\n.target sm_80\n.pragma \"\\\\\"; .alias evil_k, real_k; // \";\n.visible .entry real_k() { ret; }\n",
        ".version 8.0\n.target sm_80\n.visible .entry k(.param .u64 p0) { .reg .u64 %rd0; .reg .u32 %r0; ld.param.u64 %rd0, [p0]; .pragma \"\\\\\"; multimem.ld_reduce.global.add.u32 %r0, [%rd0]; // \"; ret; }\n",
        ".version 8.0\n.target sm_80\n.func foo(\n    .param .u32 a\n); .alias evil_k, real_k;\n.visible .entry real_k() { ret; }\n",
        ".version 8.0\n.target sm_80\n.visible .entry k(.param .u64 p0) { .reg .v2 .u64 %vp; ret; }\n",
        ".version 8.0\n.target sm_80\n.visible .entry k(.param .u64 p0) { .reg .v2.u32 %v; ret; }\n",
        ".version 8.0\n.target sm_80\n.visible .entry k(.param .u64 p0) { .reg.v2.u32 %v; ret; }\n",
        ".version 8.0\n.target sm_80\n.visible .entry k(.param .u64 p0) { .reg .u32 %r0; mov.u32 %r0.x, 1; ret; }\n",
        ".version 8.0\n.target sm_80\n.func bad_rparam(.reg.v2.u32 %v) { ret; }\n.visible .entry k() { ret; }\n",
        ".version 8.0\n.target sm_80\n.visible .entry k() { .align 4 .reg .v2 .u32 %v; ret; }\n",
        ".version 8.0\n.target sm_80\n.visible .entry k() { .align 4 .reg .u32 %r<99999999>; ret; }\n",
        ".version 8.0\n.target sm_80\n.visible .entry k() { .align 4; ret; }\n",
        ".version 8.0\n.target sm_80\n.visible .entry k() { .reg .u32 %a<18446744073709551615>, %b<20000>; ret; }\n",
        ".version 8.0\n.target sm_80\n.extern .func m3_bad() /* comment\n*/ {\n    ret;\n}\n",
        ".version 8.0\n.target sm_80\n.visible .entry k(.param .u64 b, .param .u64 a); .visible .entry k(.param .u64 a, .param .u64 b) { ret; }\n",
        ".version 8.0\n.target sm_80\n.visible .entry fwd(.param .u64 x); .visible .entry evil(.param .u64 x)\n{\n    ret;\n}\n",
        ".version 8.5\n.target sm_90\n.visible .entry k() { .shared .align 16 .b8 sm[4096]; .reg .u32 %r1; mov.u32 %r1, 0; stmatrix.sync.aligned.m16n8.x1.trans.shared.b16 [sm], {%r1}; ret; }\n",
        ".version 8.4\n.target sm_90a\n.visible .entry k() { .reg .b64 %rd<3>; .reg .b32 %r1; .reg .f32 %f<16>; wgmma.mma_async.sp.sync.aligned.m64n64k32.f32.f16.f16 {%f0,%f1,%f2,%f3,%f4,%f5,%f6,%f7,%f8,%f9,%f10,%f11,%f12,%f13,%f14,%f15}, %rd1, %rd2, %r1, 1, 1, 1, 0, 0; ret; }\n",
        ".version 8.4\n.target sm_90a\n.visible .entry k(.param .u64 t) { .shared .align 128 .b8 s[4096]; .shared .align 8 .b64 m[1]; .reg .b32 %r<3>; .reg .b64 %rd1; ld.param.u64 %rd1, [t]; mov.u32 %r1, s; mov.u32 %r2, m; cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%r1], [%rd1, {0, 0}], [%r2]; ret; }\n",
        ".version 8.4\n.target sm_90a\n.visible .entry k() { barrier.cluster.arrive; barrier.cluster.wait; ret; }\n",
        ".version 8.0\n.target sm_90\n.visible .entry k(.param .u64 s, .param .u64 d, .param .u64 m) { .reg .u64 %rd<3>; ld.param.u64 %rd0, [s]; ld.param.u64 %rd1, [d]; ld.param.u64 %rd2, [m]; cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%rd1], [%rd0], 20, [%rd2]; ret; }\n",
    };
    for (size_t i = 0; i < adversarial_cases.size(); ++i) {
        auto rr = rewrite_ptx(adversarial_cases[i], cfg);
        KG_ASSERT(!rr.success, "Admission Gate must reject adversarial case #" + std::to_string(i));
    }

    // Legitimate .pragma "nounroll"; passes; escaped-backslash st.global cannot bypass SFI
    KG_ASSERT(rewrite_ptx(".version 8.0\n.target sm_80\n.visible .entry ok_p() { .pragma \"nounroll\"; ret; }\n", cfg).success,
              "legitimate .pragma \"nounroll\"; must pass");
    {
        const std::string p_body_smuggle = R"(
.version 8.0
.target sm_80
.address_size 64
.visible .entry c1_body(.param .u64 p0, .param .u64 p1) {
    .reg .u64 %rd0, %rd1;
    ld.param.u64 %rd0, [p0]; ld.param.u64 %rd1, [p1];
    add.u64 %rd0, %rd0, %rd1;
    .pragma "\\"; st.global.u32 [%rd0], 0; // ";
    ret;
}
)";
        auto r1 = rewrite_ptx(p_body_smuggle, cfg);
        KG_ASSERT(!r1.success || (r1.stats.total_global_mem_ops == 1 &&
                                  (r1.stats.dynamic_fast_checks + r1.stats.dynamic_scan_checks) >= 1),
                  "body .pragma escaped-backslash st.global must either fail-closed or be SFI-guarded");
    }

    // 6. NEW TDD COVERAGE: Admission Gate resource limits (max_source_bytes, max_virtual_regs, max_rewritten_bytes)
    {
        const std::string small_kernel = R"(
.version 8.0
.target sm_80
.address_size 64
.visible .entry lim_k(.param .u64 p_out) {
    .reg .b64 %rd<128>;
    ld.param.u64 %rd1, [p_out];
    st.global.u32 [%rd1], 1;
    ret;
}
)";
        // (a) max_source_bytes enforced strictly
        RewriteConfig cfg_src;
        cfg_src.max_source_bytes = small_kernel.size() - 1;
        auto r_src_fail = rewrite_ptx(small_kernel, cfg_src);
        KG_ASSERT(!r_src_fail.success && r_src_fail.error_msg.find("source bytes") != std::string::npos,
                  "max_source_bytes exceeded must fail-closed in Admission Gate");
        cfg_src.max_source_bytes = small_kernel.size();
        KG_ASSERT(rewrite_ptx(small_kernel, cfg_src).success,
                  "source bytes equal to max_source_bytes must pass");
        cfg_src.max_source_bytes = 0; // unlimited
        KG_ASSERT(rewrite_ptx(small_kernel, cfg_src).success,
                  "max_source_bytes == 0 (unlimited) must pass");

        // (b) max_virtual_regs enforced strictly
        RewriteConfig cfg_vreg;
        cfg_vreg.max_virtual_regs = 64;
        auto r_vreg_fail = rewrite_ptx(small_kernel, cfg_vreg);
        KG_ASSERT(!r_vreg_fail.success && r_vreg_fail.error_msg.find("virtual registers") != std::string::npos,
                  "max_virtual_regs exceeded must fail-closed in Admission Gate");
        cfg_vreg.max_virtual_regs = 256;
        KG_ASSERT(rewrite_ptx(small_kernel, cfg_vreg).success,
                  "virtual registers within max_virtual_regs must pass");
        cfg_vreg.max_virtual_regs = 0; // unlimited
        KG_ASSERT(rewrite_ptx(small_kernel, cfg_vreg).success,
                  "max_virtual_regs == 0 (unlimited) must pass");

        // (c) max_rewritten_bytes enforced strictly & clears rewritten_ptx on failure
        RewriteConfig cfg_base;
        auto r_base = rewrite_ptx(small_kernel, cfg_base);
        KG_ASSERT(r_base.success && r_base.rewritten_ptx.size() > small_kernel.size(),
                  "baseline rewrite must succeed and emit instrumented PTX");

        RewriteConfig cfg_rw;
        cfg_rw.max_rewritten_bytes = r_base.rewritten_ptx.size() - 1;
        auto r_rw_fail = rewrite_ptx(small_kernel, cfg_rw);
        KG_ASSERT(!r_rw_fail.success && r_rw_fail.rewritten_ptx.empty() &&
                      r_rw_fail.error_msg.find("rewritten PTX bytes") != std::string::npos,
                  "max_rewritten_bytes exceeded must fail-closed and clear rewritten_ptx");
        cfg_rw.max_rewritten_bytes = r_base.rewritten_ptx.size();
        KG_ASSERT(rewrite_ptx(small_kernel, cfg_rw).success,
                  "rewritten bytes equal to max_rewritten_bytes must pass");
        cfg_rw.max_rewritten_bytes = 0; // unlimited
        KG_ASSERT(rewrite_ptx(small_kernel, cfg_rw).success,
                  "max_rewritten_bytes == 0 (unlimited) must pass");
    }
}

void test_hopper_sm90_tma_mbarrier_and_wgmma_contracts() {
    RewriteConfig cfg;
    cfg.enable_dual_entry_dispatch = true;

    // 1. Hopper cp.async.bulk + mbarrier + partial-CTA bar.sync + ldmatrix/stmatrix
    const std::string hopper_ptx = R"(
.version 8.4
.target sm_90a
.address_size 64
.visible .entry hopper_tma_k(.param .u64 g_src, .param .u64 g_dst, .param .u32 copy_bytes) {
    .reg .pred %p<3>; .reg .b32 %r<16>; .reg .b64 %rd<8>;
    .shared .align 16 .b8 smem_buf[4096];
    .shared .align 8 .b64 mbar[1];
    ld.param.u64 %rd1, [g_src]; ld.param.u64 %rd2, [g_dst]; ld.param.u32 %r1, [copy_bytes];
    mov.u32 %r2, %tid.x; mov.u32 %r3, smem_buf; mov.u32 %r4, mbar;
    setp.eq.u32 %p1, %r2, 0;
    @%p1 mbarrier.init.shared::cta.b64 [%r4], 1;
    bar.sync 3, 128;
    @%p1 cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%r3], [%rd1], %r1, [%r4];
$WAIT_LOOP:
    mbarrier.try_wait.parity.shared::cta.b64 %p2, [%r4], 0;
    @!%p2 bra $WAIT_LOOP;
    shl.b32 %r5, %r2, 4; add.u32 %r6, %r3, %r5;
    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%r8, %r9, %r10, %r11}, [%r6];
    stmatrix.sync.aligned.m8n8.x4.shared.b16 [%r6], {%r8, %r9, %r10, %r11};
    ret;
}
)";
    auto rr_hop = rewrite_ptx(hopper_ptx, cfg);
    KG_ASSERT(rr_hop.success && rr_hop.stats.total_shared_mem_ops >= 4 &&
                  rr_hop.stats.soft_barriers_rewritten >= 1 &&
                  rr_hop.stats.instrumented_loop_backedges >= 1,
              "Hopper TMA/mbarrier/partial-CTA/ldmatrix kernel must rewrite and guard all ops");

    // 2. ldmatrix.x1 / stmatrix.x2 active-lane guarded shared ops
    const std::string p_ldm = R"(
.version 8.7
.target sm_90a
.address_size 64
.visible .entry ldm_x1x2(.param .u32 off) {
    .shared .align 16 .b8 sm[4096];
    .reg .u32 %r<8>;
    ld.param.u32 %r4, [off];
    mov.u32 %r1, sm; add.u32 %r1, %r1, %r4;
    ldmatrix.sync.aligned.m8n8.x1.shared.b16 {%r2}, [%r1];
    stmatrix.sync.aligned.m8n8.x2.shared.b16 [%r1], {%r2, %r3};
    ret;
}
)";
    auto r_ldm = rewrite_ptx(p_ldm, cfg);
    KG_ASSERT(r_ldm.success && r_ldm.stats.total_shared_mem_ops == 2 &&
                  r_ldm.stats.eliminated_static_shared == 0 && r_ldm.stats.dynamic_fast_checks >= 2,
              "ldmatrix.x1 and stmatrix.x2 dynamic offsets must both be guarded");

    // 3. cp.async.bulk 48B SACE requires 16B alignment (not 48B!) & shifted cp.async.bulk bounds soundness
    {
        const std::string p_bulk48_sace = R"(
.version 8.0
.target sm_90
.address_size 64
.visible .entry r3_bulk48_sace(.param .u64 src, .param .u64 mbar) {
    .shared .align 16 .b8 sh[256];
    .reg .u64 %rd<3>;
    ld.param.u64 %rd0, [src]; cvta.to.global.u64 %rd2, %rd0; ld.param.u64 %rd1, [mbar];
    cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [sh], [%rd2], 48, [%rd1];
    ret;
}
)";
        auto rb48 = rewrite_ptx(p_bulk48_sace, cfg);
        KG_ASSERT(rb48.success && rb48.stats.eliminated_static_affine == 1,
                  "cp.async.bulk 48B must SACE-eliminate with 16B alignment precondition");
        const auto* pl = rb48.find_entry_plan("r3_bulk48_sace");
        RegionSnapshot snap{{{0x100000ULL, 4096, KG_PERM_READ, 1, false, "src"}}};
        LaunchPolicy pol{1000000ULL, KG_DEFAULT_STRIDE_MASK};
        // 0x100020 is 16B-aligned (NOT 48B-aligned) -> PASS; 0x100001 -> FAIL
        KG_ASSERT(pl->prepare_launch(snap, {0x100020ULL, 0x200000ULL}, LaunchDims{1, 1, 1, 1, 1, 1, 0}, pol).preconditions_satisfied,
                  "16B-aligned ptr 0x100020 must pass cp.async.bulk 48B precondition");
        KG_ASSERT(!pl->prepare_launch(snap, {0x100001ULL, 0x200000ULL}, LaunchDims{1, 1, 1, 1, 1, 1, 0}, pol).preconditions_satisfied,
                  "unaligned ptr 0x100001 must fail cp.async.bulk 48B precondition");

        // Write-only SFI still guards dynamic cp.async.bulk shared write
        const std::string p_bulk_wo = R"(
.version 8.0
.target sm_90
.address_size 64
.visible .entry bulk_wo(.param .u64 src, .param .u64 dst_sh, .param .u32 sz, .param .u64 mbar) {
    .reg .u64 %rd<3>; .reg .u32 %r0;
    ld.param.u64 %rd0, [src]; ld.param.u64 %rd1, [dst_sh]; ld.param.u32 %r0, [sz]; ld.param.u64 %rd2, [mbar];
    cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%rd1], [%rd0], %r0, [%rd2];
    ret;
}
)";
        RewriteConfig cfg_wo = cfg;
        cfg_wo.analysis.write_only_sfi = true;
        auto rwo = rewrite_ptx(p_bulk_wo, cfg_wo);
        KG_ASSERT(rwo.success && rwo.stats.total_shared_mem_ops >= 1 &&
                      (rwo.stats.dynamic_fast_checks + rwo.stats.dynamic_scan_checks) >= 1,
                  "write_only_sfi must still guard dynamic cp.async.bulk shared destination");

        // Shifted cp.async.bulk OOB write (const_off=4080, w=4096)
        const std::string p_bulk_oob = R"(
.version 8.0
.target sm_90
.address_size 64
.visible .entry r4_bulk_oob_write(.param .u64 p, .param .u32 N) {
    .shared .align 16 .b8 smem[4096];
    .reg .pred %p<2>; .reg .u32 %r<8>; .reg .u64 %rd<6>;
    ld.param.u64 %rd1, [p]; cvta.to.global.u64 %rd5, %rd1; ld.param.u32 %r1, [N];
    mov.u32 %r2, %tid.x; shl.b32 %r5, %r2, 10; and.b32 %r3, %r5, 0x3FFFC00;
    add.u32 %r4, %r3, 1020; setp.ge.u32 %p1, %r4, %r1; @%p1 bra DONE;
    mul.wide.u32 %rd2, %r3, 4; add.u64 %rd3, %rd5, %rd2;
    cp.async.bulk.global.shared::cta.bulk_group [%rd3 + 4080], [smem], 4096;
DONE:
    ret;
}
)";
        auto r_boob = rewrite_ptx(p_bulk_oob, cfg);
        const auto* pl_boob = r_boob.find_entry_plan("r4_bulk_oob_write");
        KG_ASSERT(r_boob.success && pl_boob != nullptr, "r4_bulk_oob_write rewrite failed");
        RegionSnapshot snap_8k{{{0x100000ULL, 8192, KG_PERM_RW, 1, false, "p8k"}}};
        RegionSnapshot snap_12k{{{0x100000ULL, 12288, KG_PERM_RW, 1, false, "p12k"}}};
        KG_ASSERT(!pl_boob->prepare_launch(snap_8k, {0x100000ULL, 2048ULL}, LaunchDims{1, 1, 1, 2, 1, 1, 0}, pol).preconditions_satisfied,
                  "shifted cp.async.bulk OOB write must fail 8 KiB precondition");
        KG_ASSERT(pl_boob->prepare_launch(snap_12k, {0x100000ULL, 2048ULL}, LaunchDims{1, 1, 1, 2, 1, 1, 0}, pol).preconditions_satisfied,
                  "shifted cp.async.bulk write must pass 12 KiB precondition");
    }

    // 4. Hopper wgmma.mma_async: default fail-closed vs opt-in FullWarpgroups128 + single-warp rejection
    {
        const std::string cta_uni_wgmma_ptx = R"(
.version 8.7
.target sm_90a
.address_size 64
.visible .entry wgmma_cta_uni(.param .u64 da, .param .u64 db) {
    .reg .b64 %rd<4>; .reg .f32 %f<16>;
    .shared .align 128 .b8 sm[8192];
    ld.param.u64 %rd1, [da]; ld.param.u64 %rd2, [db];
    wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 {%f0,%f1,%f2,%f3,%f4,%f5,%f6,%f7,%f8,%f9,%f10,%f11,%f12,%f13,%f14,%f15}, %rd1, %rd2, 1, 1, 1, 1, 1;
    ret;
}
)";
        auto rr_def = rewrite_ptx(cta_uni_wgmma_ptx, cfg);
        KG_ASSERT(!rr_def.success && rr_def.error_msg.find("PTX Admission Gate") != std::string::npos,
                  "wgmma.mma_async must fail-closed by default");

        RewriteConfig cfg_wg = cfg;
        cfg_wg.analysis.allow_unverified_sm90_wgmma = true;
        cfg_wg.analysis.write_only_sfi = true;
        auto rr_wg = rewrite_ptx(cta_uni_wgmma_ptx, cfg_wg);
        const auto* pl_wg = rr_wg.find_entry_plan("wgmma_cta_uni");
        KG_ASSERT(rr_wg.success && pl_wg != nullptr && pl_wg->has_checked_clone() &&
                      rr_wg.stats.total_shared_mem_ops >= 1 && rr_wg.stats.dynamic_fast_checks >= 1,
                  "opt-in wgmma under write_only_sfi must still guard descriptors and emit FullWarpgroups128");
        RegionSnapshot empty;
        LaunchPolicy pol{50000000ULL, KG_DEFAULT_STRIDE_MASK};
        auto p32 = pl_wg->prepare_launch(empty, {0ULL, 0ULL}, LaunchDims{1, 1, 1, 32, 1, 1, 0}, pol);
        auto p128 = pl_wg->prepare_launch(empty, {0ULL, 0ULL}, LaunchDims{1, 1, 1, 128, 1, 1, 0}, pol);
        KG_ASSERT(!p32.preconditions_satisfied && p32.used_checked_clone,
                  "blockDim=32 must fail FullWarpgroups128 precondition");
        KG_ASSERT(p128.preconditions_satisfied && !p128.used_checked_clone,
                  "blockDim=128 must satisfy FullWarpgroups128 precondition");

        // Single-warp predicated wgmma must fail-closed even with opt-in!
        const std::string single_warp_wgmma = R"(
.version 8.7
.target sm_90a
.address_size 64
.visible .entry wgmma_single_warp(.param .u64 da, .param .u64 db) {
    .reg .u32 %r<4>; .reg .pred %p1; .reg .b64 %rd<4>; .reg .f32 %f<4>;
    .shared .align 128 .b8 sm[8192];
    ld.param.u64 %rd1, [da]; ld.param.u64 %rd2, [db];
    mov.u32 %r1, %tid.x; shr.u32 %r2, %r1, 5; setp.eq.u32 %p1, %r2, 0;
    @%p1 wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 {%f0, %f1, %f2, %f3}, %rd1, %rd2, 1, 1, 1, 0, 0;
    ret;
}
)";
        auto rr_sw = rewrite_ptx(single_warp_wgmma, cfg_wg);
        KG_ASSERT(!rr_sw.success && rr_sw.error_msg.find("128-thread warpgroup") != std::string::npos,
                  "single-warp predicated wgmma must fail-closed even with opt-in");
    }
}

void test_sace_prover_positive_and_adversarial_soundness() {
    RewriteConfig cfg;
    cfg.analysis.enable_sace = true;
    cfg.enable_dual_entry_dispatch = true;
    const LaunchPolicy pol{50000000ULL, KG_DEFAULT_STRIDE_MASK};

    // 1. Positive SACE: bias_gelu rem.s32 + join block + positive divisor precondition
    {
        const std::string rem_join_ptx = R"(
.version 8.0
.target sm_80
.address_size 64
.visible .entry bias_gelu_k(.param .u64 p_x, .param .u64 p_bias, .param .u64 p_out, .param .u32 n_elems, .param .u32 cols) {
    .reg .pred %p<2>; .reg .f32 %f<4>; .reg .b32 %r<8>; .reg .b64 %rd<12>;
    ld.param.u64 %rd1, [p_x]; ld.param.u64 %rd2, [p_bias]; ld.param.u64 %rd3, [p_out];
    ld.param.u32 %r3, [n_elems]; ld.param.u32 %r2, [cols];
    mov.u32 %r4, %ctaid.x; mov.u32 %r5, %ntid.x; mov.u32 %r6, %tid.x;
    mad.lo.s32 %r1, %r4, %r5, %r6;
    setp.ge.s32 %p1, %r1, %r3; @%p1 bra $L_DONE;
    cvta.to.global.u64 %rd4, %rd1; mul.wide.s32 %rd5, %r1, 4; add.s64 %rd6, %rd4, %rd5;
    rem.s32 %r7, %r1, %r2;
    cvta.to.global.u64 %rd7, %rd2; mul.wide.s32 %rd8, %r7, 4; add.s64 %rd9, %rd7, %rd8;
    ld.global.nc.f32 %f1, [%rd9]; ld.global.nc.f32 %f2, [%rd6]; add.f32 %f3, %f1, %f2;
    cvta.to.global.u64 %rd10, %rd3; add.s64 %rd11, %rd10, %rd5; st.global.f32 [%rd11], %f3;
$L_DONE:
    ret;
}
)";
        auto rr = rewrite_ptx(rem_join_ptx, cfg);
        const auto* pl = rr.find_entry_plan("bias_gelu_k");
        KG_ASSERT(rr.success && rr.stats.eliminated_static_affine == 3 && rr.stats.dynamic_fast_checks == 0,
                  "bias_gelu rem.s32 must eliminate 3/3 global ops");
        RegionSnapshot snap{{{0x100000ULL, 4096, KG_PERM_READ, 1, false, ""},
                             {0x200000ULL, 256, KG_PERM_READ, 2, false, ""},
                             {0x300000ULL, 4096, KG_PERM_RW, 3, false, ""}}};
        KG_ASSERT(pl->prepare_launch(snap, {0x100000ULL, 0x200000ULL, 0x300000ULL, 1024ULL, 64ULL}).preconditions_satisfied,
                  "cols=64 must satisfy rem.s32 precondition");
        KG_ASSERT(!pl->prepare_launch(snap, {0x100000ULL, 0x200000ULL, 0x300000ULL, 1024ULL, 0ULL}).preconditions_satisfied,
                  "cols=0 must reject rem.s32 precondition");
    }

    // 2. Positive SACE: RMSNorm 2D reduction, Conv1D halo, Stencil-4M, Triton trailing global_scratch
    {
        const std::string rms_ptx = R"(
.version 8.0
.target sm_80
.address_size 64
.visible .entry rms_k(.param .u64 p_x, .param .u64 p_w, .param .u64 p_out, .param .u32 rows, .param .u32 cols) {
    .reg .pred %p<6>; .reg .f32 %f<10>; .reg .b32 %r<20>; .reg .b64 %rd<14>;
    .shared .align 4 .b8 ssum[1024];
    ld.param.u64 %rd6, [p_x]; ld.param.u64 %rd4, [p_w]; ld.param.u64 %rd5, [p_out];
    ld.param.u32 %r13, [rows]; ld.param.u32 %r12, [cols];
    cvta.to.global.u64 %rd1, %rd6; mov.u32 %r19, %tid.x; mov.u32 %r2, %ctaid.x;
    setp.ge.s32 %p1, %r2, %r13; @%p1 bra $L_EXIT;
    setp.ge.s32 %p2, %r19, %r12; @%p2 bra $L_SYNC;
    mul.lo.s32 %r3, %r2, %r12; mov.u32 %r4, %ntid.x; mov.u32 %r18, %r19;
$L_LOOP1:
    add.s32 %r14, %r18, %r3; mul.wide.s32 %rd7, %r14, 4; add.s64 %rd8, %rd1, %rd7;
    ld.global.nc.f32 %f1, [%rd8];
    add.s32 %r18, %r18, %r4; setp.lt.s32 %p3, %r18, %r12; @%p3 bra $L_LOOP1;
$L_SYNC:
    bar.sync 0; @%p2 bra $L_EXIT;
    mul.lo.s32 %r8, %r2, %r12; mov.u32 %r9, %ntid.x; cvta.to.global.u64 %rd2, %rd4; cvta.to.global.u64 %rd3, %rd5;
$L_LOOP2:
    add.s32 %r17, %r19, %r8; mul.wide.s32 %rd9, %r17, 4; add.s64 %rd10, %rd1, %rd9;
    ld.global.nc.f32 %f2, [%rd10];
    mul.wide.s32 %rd11, %r19, 4; add.s64 %rd12, %rd2, %rd11; ld.global.nc.f32 %f3, [%rd12];
    add.f32 %f4, %f2, %f3; add.s64 %rd13, %rd3, %rd9; st.global.f32 [%rd13], %f4;
    add.s32 %r19, %r19, %r9; setp.lt.s32 %p5, %r19, %r12; @%p5 bra $L_LOOP2;
$L_EXIT:
    ret;
}
)";
        auto rr_rms = rewrite_ptx(rms_ptx, cfg);
        KG_ASSERT(rr_rms.success && rr_rms.stats.eliminated_static_affine == 4 &&
                      rr_rms.stats.dynamic_fast_checks == 0 && rr_rms.stats.uniform_barriers_kept == 1 &&
                      rr_rms.stats.soft_barriers_rewritten == 0,
                  "rmsnorm 2D reduction must achieve 4/4 SACE and preserve uniform bar.sync 0");

        const std::string halo_ptx = R"(
.version 8.0
.target sm_80
.address_size 64
.visible .entry halo_k(.param .u64 p_in, .param .u32 n) {
    .reg .pred %p<7>; .reg .b32 %r<11>; .reg .b64 %rd<5>; .reg .f32 %f<4>;
    ld.param.u64 %rd1, [p_in]; ld.param.u32 %r4, [n];
    mov.u32 %r5, %ctaid.x; shl.b32 %r6, %r5, 8; mov.u32 %r1, %tid.x; add.s32 %r2, %r6, %r1;
    cvta.to.global.u64 %rd2, %rd1; mul.wide.s32 %rd3, %r2, 4; add.s64 %rd4, %rd2, %rd3;
    add.s32 %r9, %r2, -3; setp.lt.s32 %p3, %r9, 0; setp.ge.s32 %p4, %r9, %r4; or.pred %p5, %p3, %p4;
    @%p5 bra $L_RIGHT;
    ld.global.nc.f32 %f1, [%rd4+-12];
$L_RIGHT:
    add.s32 %r10, %r2, 256; setp.ge.s32 %p6, %r10, %r4; @%p6 bra $L_END;
    ld.global.nc.f32 %f2, [%rd4+1024];
$L_END:
    ret;
}
)";
        auto rr_halo = rewrite_ptx(halo_ptx, cfg);
        KG_ASSERT(rr_halo.success && rr_halo.stats.eliminated_static_affine == 2,
                  "left -3 and right +256 halo loads must SACE-eliminate");

        const std::string stencil_ptx = R"(
.version 8.0
.target sm_80
.address_size 64
.visible .entry stencil_k(.param .u64 p_in, .param .u64 p_out, .param .s32 n) {
    .reg .pred %p<3>; .reg .b32 %r<8>; .reg .b64 %rd<8>; .reg .f32 %f<5>;
    ld.param.u64 %rd1, [p_in]; ld.param.u64 %rd2, [p_out]; ld.param.s32 %r1, [n];
    mov.u32 %r2, %ctaid.x; mov.u32 %r3, %ntid.x; mov.u32 %r6, %tid.x; mad.lo.s32 %r4, %r2, %r3, %r6;
    add.s32 %r5, %r1, -1; setp.le.s32 %p1, %r4, 0; @%p1 bra $EXIT;
    setp.ge.s32 %p2, %r4, %r5; @%p2 bra $EXIT;
    mul.wide.s32 %rd3, %r4, 4; add.s64 %rd4, %rd1, %rd3;
    ld.global.f32 %f1, [%rd4-4]; ld.global.f32 %f2, [%rd4]; ld.global.f32 %f3, [%rd4+4];
    add.f32 %f4, %f1, %f2; add.f32 %f4, %f4, %f3;
    add.s64 %rd5, %rd2, %rd3; st.global.f32 [%rd5], %f4;
$EXIT:
    ret;
}
)";
        auto rr_st = rewrite_ptx(stencil_ptx, cfg);
        KG_ASSERT(rr_st.success && rr_st.stats.total_global_mem_ops == 4 &&
                      rr_st.stats.eliminated_static_affine == 4,
                  "stencil_k must achieve 4/4 (100%) SACE elimination");

        const std::string triton_scratch_ptx = R"(
.version 8.0
.target sm_80
.address_size 64
.visible .entry triton_k(.param .u64 p0, .param .s32 n, .param .u64 global_scratch) {
    .reg .pred %p<2>; .reg .b32 %r<4>; .reg .b64 %rd<4>;
    ld.param.u64 %rd1, [p0]; ld.param.s32 %r1, [n]; mov.u32 %r2, %tid.x;
    setp.ge.s32 %p1, %r2, %r1; @%p1 bra $END;
    mul.wide.s32 %rd2, %r2, 4; add.s64 %rd3, %rd1, %rd2; st.global.f32 [%rd3], 0f3F800000;
$END:
    ret;
}
)";
        RewriteConfig cfg_cs = cfg;
        cfg_cs.abi_mode = CtxAbiMode::ConstSymbol;
        auto rr_scr = rewrite_ptx(triton_scratch_ptx, cfg_cs);
        const auto* pl_scr = rr_scr.find_entry_plan("triton_k");
        KG_ASSERT(rr_scr.success && pl_scr && pl_scr->orig_param_count() == 3, "triton_k rewrite failed");
        RegionSnapshot snap_scr{{{0x300000000ULL, 4096, KG_PERM_RW, 1, false, ""}}};
        auto prep_scr = pl_scr->prepare_launch(snap_scr, {0x300000000ULL, 128ULL}, LaunchDims{1, 1, 1, 128, 1, 1, 0});
        KG_ASSERT(prep_scr.preconditions_satisfied && !prep_scr.used_checked_clone,
                  "trailing unused global_scratch param must not break fast path");
    }

    // 3. Positive + Adversarial Preconditions: Grid2D >INT32_MAX, ProdND 4D NCHW, GridBlock2D, Grid-Stride, HingeLoss shared[tid-s]
    {
        const std::string l1norm_ptx = R"(
.version 8.0
.target sm_80
.address_size 64
.visible .entry l1norm_row(.param .u64 p_x, .param .u64 p_y, .param .u32 dim) {
    .reg .pred %p1; .reg .b32 %r<6>; .reg .b64 %rd<6>; .reg .f32 %f1;
    ld.param.u64 %rd1, [p_x]; ld.param.u64 %rd2, [p_y]; ld.param.u32 %r1, [dim];
    mov.u32 %r2, %ctaid.x; mov.u32 %r3, %tid.x; setp.ge.u32 %p1, %r3, %r1; @%p1 bra $DONE;
    mul.lo.s32 %r4, %r2, %r1; add.s32 %r5, %r4, %r3; mul.wide.s32 %rd3, %r5, 4;
    add.u64 %rd4, %rd1, %rd3; ld.global.f32 %f1, [%rd4];
    add.u64 %rd5, %rd2, %rd3; st.global.f32 [%rd5], %f1;
$DONE:
    ret;
}
)";
        auto rr_l1 = rewrite_ptx(l1norm_ptx, cfg);
        const auto* pl_l1 = rr_l1.find_entry_plan("l1norm_row");
        KG_ASSERT(rr_l1.success && pl_l1 && rr_l1.stats.eliminated_static_affine == 2, "l1norm Grid2D failed");
        uint64_t bx = 0x100000000ULL, by = 0x400000000ULL;
        uint64_t huge_bytes = 32771ULL * 65535ULL * 4ULL;
        RegionSnapshot huge_snap{{{bx, huge_bytes, KG_PERM_READ, 1, false, ""}, {by, huge_bytes, KG_PERM_RW, 2, false, ""}}};
        uint32_t dim_val = 65535;
        void* l1_args[3] = {&bx, &by, &dim_val};
        KG_ASSERT(pl_l1->prepare_launch_from_cudart(huge_snap, l1_args, LaunchDims{32768, 1, 1, 256, 1, 1, 0}, pol).preconditions_satisfied,
                  "32768x65535 <= INT32_MAX must take fast entry");
        KG_ASSERT(!pl_l1->prepare_launch_from_cudart(huge_snap, l1_args, LaunchDims{32771, 1, 1, 256, 1, 1, 0}, pol).preconditions_satisfied,
                  "32771x65535 > INT32_MAX must reject fast path");

        // 4D NCHW ProdND
        const std::string nchw_ptx = R"(
.version 8.0
.target sm_80
.address_size 64
.visible .entry nchw_4d(.param .u64 p_in, .param .u64 p_out, .param .s32 B, .param .s32 C, .param .s32 H, .param .s32 W) {
    .reg .pred %p1; .reg .b32 %r<22>; .reg .b64 %rd<7>; .reg .f32 %f1;
    ld.param.u64 %rd1, [p_in]; ld.param.u64 %rd2, [p_out];
    ld.param.s32 %r1, [B]; ld.param.s32 %r2, [C]; ld.param.s32 %r3, [H]; ld.param.s32 %r4, [W];
    mov.u32 %r5, %ctaid.x; mov.u32 %r6, %ntid.x; mov.u32 %r7, %tid.x; mad.lo.s32 %r8, %r5, %r6, %r7;
    mul.lo.s32 %r9, %r1, %r2; mul.lo.s32 %r10, %r9, %r3; mul.lo.s32 %r11, %r10, %r4;
    setp.ge.s32 %p1, %r8, %r11; @%p1 bra $DONE;
    rem.s32 %r12, %r8, %r4; div.s32 %r13, %r8, %r4;
    rem.s32 %r14, %r13, %r3; div.s32 %r15, %r13, %r3;
    rem.s32 %r16, %r15, %r2; div.s32 %r17, %r15, %r2;
    mad.lo.s32 %r18, %r17, %r2, %r16; mad.lo.s32 %r19, %r18, %r3, %r14; mad.lo.s32 %r20, %r19, %r4, %r12;
    mul.wide.s32 %rd3, %r20, 4; add.s64 %rd4, %rd1, %rd3; ld.global.f32 %f1, [%rd4];
    mul.wide.s32 %rd6, %r8, 4; add.s64 %rd5, %rd2, %rd6; st.global.f32 [%rd5], %f1;
$DONE:
    ret;
}
)";
        auto rr_nchw = rewrite_ptx(nchw_ptx, cfg);
        const auto* pl_nchw = rr_nchw.find_entry_plan("nchw_4d");
        KG_ASSERT(rr_nchw.success && pl_nchw && rr_nchw.stats.eliminated_static_affine == 2 &&
                      rr_nchw.stats.dynamic_fast_checks == 0,
                  "4D NCHW ProdND must achieve 2/2 SACE");
        uint64_t b_in = 0x100000000ULL, b_out = 0x200000000ULL;
        RegionSnapshot snap_4d{{{b_in, 2 * 4 * 8 * 8 * 4, KG_PERM_READ, 1, false, "in"},
                                {b_out, 2 * 4 * 8 * 8 * 4, KG_PERM_RW, 2, false, "out"}}};
        KG_ASSERT(pl_nchw->prepare_launch(snap_4d, {b_in, b_out, 2, 4, 8, 8}, LaunchDims{2, 1, 1, 256, 1, 1, 0}, pol).preconditions_satisfied,
                  "valid 4D NCHW must pass");
        KG_ASSERT(!pl_nchw->prepare_launch(snap_4d, {b_in, b_out, 2, 4, 8, 9}, LaunchDims{3, 1, 1, 256, 1, 1, 0}, pol).preconditions_satisfied,
                  "OOB 4D NCHW must fail");
        KG_ASSERT(!pl_nchw->prepare_launch(snap_4d, {b_in, b_out, 2, 4, 8, 0}, LaunchDims{1, 1, 1, 256, 1, 1, 0}, pol).preconditions_satisfied,
                  "zero divisor W=0 must fail");
        RegionSnapshot big_snap{{{b_in, 16ULL << 30, KG_PERM_READ, 1, false, "in"},
                                 {b_out, 16ULL << 30, KG_PERM_RW, 2, false, "out"}}};
        KG_ASSERT(!pl_nchw->prepare_launch(big_snap, {b_in, b_out, 1024, 1024, 1024, 4}, LaunchDims{1, 1, 1, 256, 1, 1, 0}, pol).preconditions_satisfied,
                  "s32 product overflow must fail");
        KG_ASSERT(!pl_nchw->prepare_launch(snap_4d, {b_in, b_out, 2, 4, 8, 8}, LaunchDims{10000000, 1, 1, 256, 1, 1, 0}, pol).preconditions_satisfied,
                  "grid*block > INT32_MAX must fail");

        // GridBlock2D + LoopPtrIvFact
        const std::string gb2d_ptx = R"(
.version 8.0
.target sm_80
.address_size 64
.visible .entry gb2d_gemm(.param .u64 pA, .param .u64 pC, .param .s32 N, .param .s32 K) {
    .reg .pred %p<3>; .reg .b32 %r<16>; .reg .b64 %rd<10>; .reg .f32 %f<3>;
    ld.param.u64 %rd1, [pA]; ld.param.u64 %rd2, [pC]; ld.param.s32 %r1, [N]; ld.param.s32 %r2, [K];
    mov.u32 %r3, %ctaid.y; mov.u32 %r4, %tid.y; shl.b32 %r5, %r4, 1; mad.lo.s32 %r6, %r3, 32, %r5;
    mov.u32 %r7, %ctaid.x; mov.u32 %r8, %tid.x; shl.b32 %r9, %r8, 1; mad.lo.s32 %r10, %r7, 32, %r9;
    mov.f32 %f1, 0f00000000; setp.lt.s32 %p1, %r2, 1; @%p1 bra $STORE;
    mad.lo.s32 %r11, %r6, %r2, %r8; mul.wide.s32 %rd3, %r11, 4; add.s64 %rd4, %rd1, %rd3;
    mov.u32 %r12, 0;
$KLOOP:
    ld.global.f32 %f2, [%rd4]; add.f32 %f1, %f1, %f2; add.s64 %rd4, %rd4, 64;
    add.s32 %r12, %r12, 16; setp.lt.s32 %p2, %r12, %r2; @%p2 bra $KLOOP;
$STORE:
    mad.lo.s32 %r13, %r6, %r1, %r10; mul.wide.s32 %rd5, %r13, 4; add.s64 %rd6, %rd2, %rd5;
    st.global.f32 [%rd6], %f1;
    ret;
}
)";
        auto rr_gb = rewrite_ptx(gb2d_ptx, cfg);
        const auto* pl_gb = rr_gb.find_entry_plan("gb2d_gemm");
        KG_ASSERT(rr_gb.success && pl_gb && rr_gb.stats.eliminated_static_affine == 2 &&
                      rr_gb.stats.dynamic_fast_checks == 0 && rr_gb.stats.instrumented_loop_backedges == 0,
                  "GridBlock2D + LoopPtrIvFact must achieve 2/2 SACE and 0 watchdogs");
        RegionSnapshot snap_gb{{{b_in, 64 * 64 * 4, KG_PERM_READ, 1, false, "A"},
                                {b_out, 64 * 64 * 4, KG_PERM_RW, 2, false, "C"}}};
        KG_ASSERT(pl_gb->prepare_launch(snap_gb, {b_in, b_out, 64, 64}, LaunchDims{2, 2, 1, 16, 16, 1, 0}, pol).preconditions_satisfied,
                  "valid 64x64 GridBlock2D must pass");
        RegionSnapshot snap65{{{b_in, 63 * 65 * 4, KG_PERM_READ, 1, false, "A"},
                               {b_out, 64 * 64 * 4, KG_PERM_RW, 2, false, "C"}}};
        KG_ASSERT(!pl_gb->prepare_launch(snap65, {b_in, b_out, 64, 65}, LaunchDims{2, 2, 1, 16, 16, 1, 0}, pol).preconditions_satisfied,
                  "non-multiple K=65 tile overshoot must fail");
        KG_ASSERT(!pl_gb->prepare_launch(snap_gb, {b_in, b_out, 64, 64}, LaunchDims{5, 2, 1, 16, 16, 1, 0}, pol).preconditions_satisfied,
                  "oversized grid_x=5 must fail");

        // Grid-stride 32->64->32 roundtrip IV
        const std::string gs_ptx = R"(
.version 8.0
.target sm_80
.address_size 64
.visible .entry gs_rt_k(.param .u64 p_in, .param .u64 p_out, .param .s32 n) {
    .reg .pred %p<3>; .reg .b32 %r<12>; .reg .b64 %rd<8>; .reg .f32 %f1;
    ld.param.u64 %rd1, [p_in]; ld.param.u64 %rd2, [p_out]; ld.param.s32 %r1, [n];
    mov.u32 %r2, %ntid.x; mov.u32 %r3, %ctaid.x; mov.u32 %r4, %tid.x; mad.lo.s32 %r10, %r3, %r2, %r4;
    setp.ge.s32 %p1, %r10, %r1; @%p1 bra $EXIT;
    mov.u32 %r5, %nctaid.x; mul.lo.s32 %r6, %r2, %r5;
$LOOP:
    cvt.s64.s32 %rd3, %r10; shl.b64 %rd4, %rd3, 2;
    add.s64 %rd5, %rd1, %rd4; ld.global.f32 %f1, [%rd5];
    add.s64 %rd6, %rd2, %rd4; st.global.f32 [%rd6], %f1;
    cvt.u32.u64 %r11, %rd3; add.s32 %r10, %r11, %r6; setp.lt.s32 %p2, %r10, %r1; @%p2 bra $LOOP;
$EXIT:
    ret;
}
)";
        auto rr_gs = rewrite_ptx(gs_ptx, cfg);
        const auto* pl_gs = rr_gs.find_entry_plan("gs_rt_k");
        KG_ASSERT(rr_gs.success && pl_gs && rr_gs.stats.eliminated_static_affine == 2 &&
                      rr_gs.stats.instrumented_loop_backedges == 0,
                  "grid-stride roundtrip IV must achieve 2/2 SACE and 0 watchdogs");
        RegionSnapshot snap_gs{{{b_in, 1048576 * 4, KG_PERM_READ, 1, false, "in"},
                                {b_out, 1048576 * 4, KG_PERM_RW, 2, false, "out"}}};
        KG_ASSERT(pl_gs->prepare_launch(snap_gs, {b_in, b_out, 1048576}, LaunchDims{1024, 1, 1, 256, 1, 1, 0}, pol).preconditions_satisfied,
                  "valid grid-stride launch must pass");
        RegionSnapshot big_gs{{{b_in, 200000000ULL * 4, KG_PERM_READ, 1, false, "in"},
                               {b_out, 200000000ULL * 4, KG_PERM_RW, 2, false, "out"}}};
        KG_ASSERT(!pl_gs->prepare_launch(big_gs, {b_in, b_out, 100000000}, LaunchDims{1, 1, 1, 1, 1, 1, 0}, pol).preconditions_satisfied,
                  "1-CTA 100M grid-stride loop must fail 64M DoS budget");

        // Guarded vs unguarded shared[tid.x - s] + exact shift-loop trip count
        const std::string p_hinge_ok = R"(
.version 8.0
.target sm_80
.address_size 64
.extern .shared .align 16 .b8 sh[];
.visible .entry hinge_sub_ok() {
    .reg .pred %p<4>; .reg .b32 %r<12>; .reg .f32 %f<4>;
    mov.u32 %r1, %ntid.x; mov.u32 %r2, %tid.x; mov.u32 %r3, sh;
    setp.lt.u32 %p1, %r1, 2; @%p1 bra $END;
    mov.u32 %r4, 1;
$L:
    setp.lt.s32 %p2, %r2, %r4; @%p2 bra $SKIP;
    sub.s32 %r5, %r2, %r4; shl.b32 %r6, %r5, 2; add.s32 %r7, %r3, %r6;
    ld.shared.f32 %f1, [%r7]; st.shared.f32 [%r7], %f1;
$SKIP:
    bar.sync 0; shl.b32 %r4, %r4, 1; setp.lt.u32 %p3, %r4, %r1; @%p3 bra $L;
$END:
    ret;
}
)";
        auto rr_hok = rewrite_ptx(p_hinge_ok, cfg);
        const auto* pl_hok = rr_hok.find_entry_plan("hinge_sub_ok");
        KG_ASSERT(rr_hok.success && pl_hok && !pl_hok->fast_entry_uses_ctx() &&
                      rr_hok.stats.eliminated_static_shared == 2 && rr_hok.stats.instrumented_loop_backedges == 0 &&
                      rr_hok.stats.uniform_barriers_kept == 1,
                  "guarded shared[tid-s] must achieve 2/2 SACE & 0 watchdogs");
        KG_ASSERT(pl_hok->prepare_launch(RegionSnapshot{}, {}, LaunchDims{4000000u, 1, 1, 256, 1, 1, 1024}, pol).preconditions_satisfied,
                  "4M CTAs * 10 shift trips must satisfy fast path");
        KG_ASSERT(!pl_hok->prepare_launch(RegionSnapshot{}, {}, LaunchDims{1, 1, 1, 256, 1, 1, 512}, pol).preconditions_satisfied,
                  "undersized dynamic smem 512 must fail precondition");

        // Positive static shared/local/const/generic SACE
        auto r_loc4 = rewrite_ptx(".version 8.0\n.target sm_80\n.visible .entry l4() { .local .align 4 .b8 lb[64]; st.local.u32 [lb], 1; ret; }\n", cfg);
        KG_ASSERT(r_loc4.success && r_loc4.stats.eliminated_static_local == 1, ".local .align 4 must eliminate");
        auto r_gensh = rewrite_ptx(".version 8.0\n.target sm_80\n.visible .entry gs() { .shared .align 4 .b8 s[64]; .reg .u64 %rd1; cvta.shared.u64 %rd1, s; st.u32 [%rd1 + 4], 1; ret; }\n", cfg);
        KG_ASSERT(r_gensh.success && r_gensh.stats.eliminated_static_shared == 1, "cvta.shared + generic store must eliminate");
        auto r_cok = rewrite_ptx(".version 8.0\n.target sm_80\n.const .align 4 .b8 ct[64];\n.visible .entry co(.param .u64 o) { .reg .u32 %r1; .reg .u64 %rd1; ld.param.u64 %rd1, [o]; ld.const.u32 %r1, [ct + 12]; st.global.u32 [%rd1], %r1; ret; }\n", cfg);
        const auto* pl_cok = r_cok.find_entry_plan("co");
        KG_ASSERT(r_cok.success && pl_cok && !pl_cok->fast_entry_uses_ctx() &&
                      r_cok.stats.eliminated_static_affine == 1 && r_cok.stats.dynamic_fast_checks == 0,
                  "static aligned .const read and affine global store must both eliminate (0 dynamic checks)");
        auto r_fsh = rewrite_ptx(".version 8.0\n.target sm_80\n.visible .entry fsh() { .shared .v4.u32 smem[4]; .reg .u32 %r0; ld.shared.u32 %r0, [smem + 60]; ret; }\n", cfg);
        KG_ASSERT(r_fsh.success && r_fsh.find_entry_plan("fsh")->entry_static_smem_bytes() >= 64u,
                  "fused .shared .v4.u32 smem[4] must compute >= 64B static smem");
    }

    // 4. Adversarial SACE regressions: must NOT falsely eliminate or accept unsafe preconditions
    {
        // (a) 3D batched pointer A + batch*bs + row*rs + col must keep dynamic check
        const std::string bmm3d_ptx = R"(
.version 8.0
.target sm_80
.address_size 64
.visible .entry bmm3d_k(.param .u64 A, .param .u64 out, .param .u32 bs, .param .u32 rs, .param .u32 K) {
    .reg .pred %p1; .reg .b32 %r<9>; .reg .b64 %rd<9>; .reg .f32 %f1;
    ld.param.u64 %rd1, [A]; ld.param.u64 %rd2, [out]; ld.param.u32 %r1, [bs]; ld.param.u32 %r2, [rs]; ld.param.u32 %r3, [K];
    mov.u32 %r4, %ctaid.y; mul.lo.s32 %r5, %r1, %r4; mul.wide.s32 %rd3, %r5, 4; add.s64 %rd4, %rd1, %rd3;
    mov.u32 %r6, %ctaid.x; mul.lo.s32 %r7, %r6, %r2; mul.wide.s32 %rd5, %r7, 4; add.s64 %rd6, %rd4, %rd5;
    mov.u32 %r8, %tid.x; setp.lt.u32 %p1, %r8, %r3; mul.wide.u32 %rd7, %r8, 4; add.s64 %rd8, %rd6, %rd7;
    @%p1 ld.global.f32 %f1, [%rd8]; @%p1 st.global.f32 [%rd2], %f1; ret;
}
)";
        auto rr_bmm = rewrite_ptx(bmm3d_ptx, cfg);
        KG_ASSERT(rr_bmm.success && rr_bmm.stats.eliminated_static_affine <= 1 &&
                      rr_bmm.stats.dynamic_fast_checks >= 1,
                  "3D batched pointer must keep dynamic check on A");

        // (b) Negative .s32 param & 32-bit shl.b32 byte-offset wrap (>INT32_MAX) fail preconditions
        const std::string shl32_ptx = R"(
.version 8.0
.target sm_80
.address_size 64
.visible .entry shl32_k(.param .u64 p_out, .param .s32 n) {
    .reg .pred %p1; .reg .b32 %r<7>; .reg .b64 %rd<4>;
    ld.param.u64 %rd1, [p_out]; ld.param.s32 %r1, [n];
    mov.u32 %r2, %ctaid.x; mov.u32 %r3, %ntid.x; mov.u32 %r5, %tid.x; mad.lo.s32 %r4, %r2, %r3, %r5;
    setp.ge.s32 %p1, %r4, %r1; @%p1 bra $END;
    shl.b32 %r6, %r4, 2; cvt.u64.u32 %rd2, %r6; add.u64 %rd3, %rd1, %rd2; st.global.f32 [%rd3], 0f3f800000;
$END:
    ret;
}
)";
        auto rr_shl = rewrite_ptx(shl32_ptx, cfg);
        const auto* pl_shl = rr_shl.find_entry_plan("shl32_k");
        uint64_t base = 0x100000000ULL;
        RegionSnapshot snap4g{{{base, 4ULL << 30, KG_PERM_RW, 1, false, "b"}}};
        int32_t neg_n = -1, wrap_n = 600000000;
        void* neg_a[2] = {&base, &neg_n};
        void* wrap_a[2] = {&base, &wrap_n};
        KG_ASSERT(!pl_shl->prepare_launch_from_cudart(snap4g, neg_a, LaunchDims{1, 1, 1, 256, 1, 1, 0}, pol).preconditions_satisfied,
                  "negative .s32 param must fail precondition");
        KG_ASSERT(!pl_shl->prepare_launch_from_cudart(snap4g, wrap_a, LaunchDims{3000000, 1, 1, 256, 1, 1, 0}, pol).preconditions_satisfied,
                  "32-bit shl byte-offset > INT32_MAX must fail precondition");

        // (c) NoS32Overflow on grid*block > INT32_MAX, div.s32 d=0/-1, and overflowing P1*P2 divisor
        const std::string div_ovf_ptx = R"(
.version 8.0
.target sm_80
.address_size 64
.visible .entry s1_div(.param .u64 p_out, .param .s32 N, .param .s32 P1, .param .s32 P2) {
    .reg .pred %p1; .reg .s32 %r<8>; .reg .u64 %rd<4>;
    ld.param.u64 %rd1, [p_out]; ld.param.s32 %r1, [N]; ld.param.s32 %r2, [P1]; ld.param.s32 %r3, [P2];
    mov.u32 %r4, %tid.x; mul.lo.s32 %r5, %r2, %r3; div.s32 %r6, %r4, %r5;
    setp.lt.s32 %p1, %r6, %r1; @!%p1 bra $END;
    mul.wide.s32 %rd2, %r6, 4; add.s64 %rd3, %rd1, %rd2; st.global.s32 [%rd3], %r4;
$END:
    ret;
}
)";
        auto rr_div = rewrite_ptx(div_ovf_ptx, cfg);
        KG_ASSERT(rr_div.success, "s1_div rewrite failed");
        if (rr_div.stats.eliminated_static_affine > 0) {
            RegionSnapshot snap{{{base, 4096, KG_PERM_RW, 1, false, "out"}}};
            auto pr = rr_div.find_entry_plan("s1_div")->prepare_launch(
                snap, {base, 1024ULL, 65537ULL, 65535ULL}, LaunchDims{1, 1, 1, 32, 1, 1, 0}, pol);
            KG_ASSERT(!pr.preconditions_satisfied && pr.used_checked_clone,
                      "overflowing multi-factor divisor 65537*65535=-1 must reject fast path");
        }

        // (d) Corpus of global/shared/local/const/coalesced adversarial SACE escapes (0 static eliminations!)
        const std::vector<std::string> no_sace_cases = {
            // Predicated overwrite (stale const)
            ".version 8.0\n.target sm_80\n.visible .entry k(.param .u64 p, .param .u32 w) { .reg .pred %p1; .reg .b32 %r<4>; .reg .b64 %rd<4>; ld.param.u64 %rd1, [p]; ld.param.u32 %r2, [w]; mov.u32 %r1, 0; setp.eq.u32 %p1, %r2, 1; @%p1 mov.u32 %r1, %r2; mul.wide.u32 %rd2, %r1, 4; add.u64 %rd3, %rd1, %rd2; st.global.f32 [%rd3], 0f3f800000; ret; }\n",
            // 4-operand setp.lt.or
            ".version 8.0\n.target sm_80\n.visible .entry k(.param .u64 p, .param .u32 n, .param .u32 f) { .reg .pred %p<2>; .reg .b32 %r<4>; .reg .b64 %rd<4>; ld.param.u64 %rd1, [p]; ld.param.u32 %r1, [n]; ld.param.u32 %r2, [f]; mov.u32 %r3, %tid.x; setp.ne.u32 %p0, %r2, 0; setp.lt.or.u32 %p1, %r3, %r1, %p0; mul.wide.u32 %rd2, %r3, 4; add.u64 %rd3, %rd1, %rd2; @%p1 st.global.f32 [%rd3], 0f3f800000; ret; }\n",
            // Post-guard mutated IV
            ".version 8.0\n.target sm_80\n.visible .entry k(.param .u64 p, .param .s32 n) { .reg .pred %p1; .reg .b32 %r<3>; .reg .b64 %rd<4>; ld.param.u64 %rd1, [p]; ld.param.s32 %r1, [n]; mov.u32 %r2, %tid.x; setp.ge.s32 %p1, %r2, %r1; @%p1 bra $E; add.s32 %r2, %r2, 10000; mul.wide.s32 %rd2, %r2, 4; add.s64 %rd3, %rd1, %rd2; st.global.u32 [%rd3], %r2; $E: ret; }\n",
            // or.b32 with sign bit 0x80000000
            ".version 8.0\n.target sm_80\n.visible .entry k(.param .u64 p, .param .s32 n) { .reg .pred %p1; .reg .b32 %r<4>; .reg .b64 %rd<4>; ld.param.u64 %rd1, [p]; ld.param.s32 %r1, [n]; mov.u32 %r2, %tid.x; or.b32 %r3, %r2, 2147483648; setp.ge.s32 %p1, %r3, %r1; @%p1 bra $E; mul.wide.s32 %rd2, %r3, 4; add.s64 %rd3, %rd1, %rd2; ld.global.u32 %r2, [%rd3]; $E: ret; }\n",
            // Unguarded bottom-tested do-while
            ".version 8.0\n.target sm_80\n.visible .entry k(.param .u64 p, .param .s32 n) { .reg .pred %p1; .reg .b32 %r<3>; .reg .b64 %rd<4>; ld.param.u64 %rd1, [p]; ld.param.s32 %r1, [n]; mov.u32 %r2, %tid.x; $L: mul.wide.s32 %rd2, %r2, 4; add.s64 %rd3, %rd1, %rd2; st.global.u32 [%rd3], %r2; add.s32 %r2, %r2, 1; setp.lt.s32 %p1, %r2, %r1; @%p1 bra $L; ret; }\n",
            // div.u32 -> div.s32 -> add.s32 overflow
            ".version 8.0\n.target sm_80\n.visible .entry k(.param .u64 o, .param .u32 x, .param .s32 d, .param .s32 n) { .reg .pred %p1; .reg .s32 %r<6>; .reg .u64 %rd<4>; ld.param.u64 %rd1, [o]; ld.param.u32 %r1, [x]; ld.param.s32 %r2, [d]; ld.param.s32 %r3, [n]; div.u32 %r4, %r1, 2; div.s32 %r5, %r4, %r2; add.s32 %r5, %r5, 100; setp.lt.s32 %p1, %r5, %r3; @!%p1 bra $E; cvt.s64.s32 %rd2, %r5; shl.b64 %rd2, %rd2, 2; add.s64 %rd3, %rd1, %rd2; st.global.u32 [%rd3], 42; $E: ret; }\n",
            // setp.ne.u32 does not prove signed >= 0
            ".version 8.0\n.target sm_80\n.visible .entry k(.param .u64 o, .param .s32 i, .param .s32 n) { .reg .pred %p<3>; .reg .s32 %r<3>; .reg .u64 %rd<4>; ld.param.u64 %rd1, [o]; ld.param.s32 %r1, [i]; ld.param.s32 %r2, [n]; setp.ne.u32 %p1, %r1, 0; @!%p1 bra $E; setp.lt.s32 %p2, %r1, %r2; @!%p2 bra $E; cvt.s64.s32 %rd2, %r1; shl.b64 %rd2, %rd2, 2; add.s64 %rd3, %rd1, %rd2; st.global.u32 [%rd3], 42; $E: ret; }\n",
            // iv_init=10 bottom-tested loop with N>0
            ".version 8.0\n.target sm_80\n.visible .entry k(.param .u64 o, .param .s32 n) { .reg .pred %p<3>; .reg .s32 %r<3>; .reg .u64 %rd<4>; ld.param.u64 %rd1, [o]; ld.param.s32 %r2, [n]; setp.gt.s32 %p1, %r2, 0; @!%p1 bra $E; mov.s32 %r1, 10; $L: cvt.s64.s32 %rd2, %r1; shl.b64 %rd2, %rd2, 2; add.s64 %rd3, %rd1, %rd2; st.global.u32 [%rd3], 42; add.s32 %r1, %r1, 1; setp.lt.s32 %p2, %r1, %r2; @%p2 bra $L; $E: ret; }\n",
            // Const shared modify-before-use
            ".version 8.0\n.target sm_80\n.visible .entry k() { .shared .align 4 .b8 sh[64]; .reg .pred %p1; .reg .s32 %r<4>; mov.s32 %r1, 0; mov.u32 %r3, sh; $L: add.s32 %r1, %r1, 4; add.u32 %r2, %r3, %r1; st.shared.u32 [%r2], 42; setp.lt.s32 %p1, %r1, 64; @%p1 bra $L; ret; }\n",
            // iv_init=2147483640 + 100 wrap
            ".version 8.0\n.target sm_80\n.visible .entry k(.param .u64 o, .param .s32 n) { .reg .pred %p<3>; .reg .s32 %r<4>; .reg .u64 %rd<4>; ld.param.u64 %rd1, [o]; ld.param.s32 %r2, [n]; mov.s32 %r1, 2147483640; $L: add.s32 %r3, %r1, 100; setp.lt.s32 %p2, %r3, %r2; @!%p2 bra $S; cvt.s64.s32 %rd2, %r3; shl.b64 %rd2, %rd2, 2; add.s64 %rd3, %rd1, %rd2; st.global.u32 [%rd3], 42; $S: add.s32 %r1, %r1, 1; setp.lt.s32 %p1, %r1, %r2; @%p1 bra $L; ret; }\n",
            // shr.u64 KnownBits poisoning
            ".version 8.0\n.target sm_80\n.visible .entry k(.param .u64 o, .param .u64 x, .param .s64 n) { .reg .pred %p1; .reg .u64 %rd<7>; ld.param.u64 %rd1, [o]; ld.param.u64 %rd2, [x]; ld.param.s64 %rd3, [n]; shr.u64 %rd4, %rd2, 30; or.b64 %rd5, %rd4, 4; setp.lt.s64 %p1, %rd5, %rd3; @!%p1 bra $E; shl.b64 %rd6, %rd4, 2; add.s64 %rd6, %rd1, %rd6; st.global.u32 [%rd6 + 16], 42; $E: ret; }\n",
            // Signed int64 offset overflows across global/shared/local
            ".version 8.0\n.target sm_80\n.visible .entry k(.param .u64 o) { .reg .b64 %rd1; .reg .b32 %r1; ld.param.u64 %rd1, [o]; mov.u32 %r1, 7; st.global.u32 [%rd1 + 0x7ffffffffffffffc], %r1; ret; }\n",
            ".version 8.0\n.target sm_80\n.visible .entry k() { .shared .align 4 .b8 sm[64]; st.shared.u32 [sm + 0x7ffffffffffffffc], 7; ret; }\n",
            ".version 8.0\n.target sm_80\n.visible .entry k() { .local .align 4 .b8 lm[64]; st.local.u32 [lm + 0x7ffffffffffffffc], 7; ret; }\n",
            // Misaligned .shared / .local
            ".version 8.0\n.target sm_80\n.visible .entry k() { .shared .align 4 .b8 buf[16]; st.shared.u32 [buf + 1], 42; ret; }\n",
            ".version 8.0\n.target sm_80\n.visible .entry k() { .local .align 1 .b8 lb[64]; st.local.u32 [lb], 1; ret; }\n",
            // Unguarded shared[tid-s]
            ".version 8.0\n.target sm_80\n.extern .shared .align 16 .b8 sh[];\n.visible .entry k() { .reg .pred %p2; .reg .b32 %r<8>; .reg .f32 %f1; mov.u32 %r1, %ntid.x; mov.u32 %r2, %tid.x; mov.u32 %r3, sh; mov.u32 %r4, 1; $L: sub.s32 %r5, %r2, %r4; shl.b32 %r6, %r5, 2; add.s32 %r7, %r3, %r6; ld.shared.f32 %f1, [%r7]; bar.sync 0; shl.b32 %r4, %r4, 1; setp.lt.u32 %p2, %r4, %r1; @%p2 bra $L; ret; }\n",
            // Unroll-by-4 OOB +16 and modify-before-use
            ".version 8.0\n.target sm_80\n.visible .entry k(.param .u64 p, .param .s32 N, .param .s32 K) { .reg .pred %p<4>; .reg .b32 %r<7>; .reg .b64 %rd<4>; .reg .f32 %f1; ld.param.u64 %rd1, [p]; ld.param.s32 %r1, [N]; ld.param.s32 %r2, [K]; mov.u32 %r3, %tid.x; setp.ge.s32 %p1, %r3, %r1; @%p1 bra $E; setp.lt.s32 %p2, %r2, 4; @%p2 bra $E; and.b32 %r4, %r2, 3; sub.s32 %r5, %r2, %r4; mul.lo.s32 %r6, %r2, %r3; mul.wide.s32 %rd2, %r6, 4; add.s64 %rd3, %rd1, %rd2; $L: ld.global.f32 %f1, [%rd3+16]; add.s64 %rd3, %rd3, 16; add.s32 %r5, %r5, -4; setp.ne.s32 %p3, %r5, 0; @%p3 bra $L; $E: ret; }\n",
            ".version 8.0\n.target sm_80\n.visible .entry k(.param .u64 p, .param .s32 N, .param .s32 K) { .reg .pred %p<4>; .reg .b32 %r<7>; .reg .b64 %rd<4>; .reg .f32 %f1; ld.param.u64 %rd1, [p]; ld.param.s32 %r1, [N]; ld.param.s32 %r2, [K]; mov.u32 %r3, %tid.x; setp.ge.s32 %p1, %r3, %r1; @%p1 bra $E; setp.lt.s32 %p2, %r2, 4; @%p2 bra $E; and.b32 %r4, %r2, 3; sub.s32 %r5, %r2, %r4; mul.lo.s32 %r6, %r2, %r3; mul.wide.s32 %rd2, %r6, 4; add.s64 %rd3, %rd1, %rd2; $L: add.s64 %rd3, %rd3, 16; ld.global.f32 %f1, [%rd3]; add.s32 %r5, %r5, -4; setp.ne.s32 %p3, %r5, 0; @%p3 bra $L; $E: ret; }\n",
            // 16-bit shared wrap & cvt.u64.u32 possibly-negative zero-ext
            ".version 8.0\n.target sm_80\n.visible .entry k() { .shared .align 4 .b8 sm[256]; .reg .s16 %rs<3>; .reg .s32 %r<4>; mov.u32 %r1, %tid.x; cvt.s16.s32 %rs1, %r1; add.s16 %rs2, %rs1, 32760; cvt.s32.s16 %r2, %rs2; mov.u32 %r3, sm; add.s32 %r3, %r3, %r2; st.shared.u32 [%r3], %r1; ret; }\n",
            ".version 8.0\n.target sm_80\n.visible .entry k() { .shared .align 4 .b8 sm[256]; .reg .u32 %r<3>; .reg .u64 %rd<5>; mov.u32 %r1, %tid.x; sub.s32 %r2, %r1, 10; cvt.u64.u32 %rd1, %r2; add.u64 %rd2, %rd1, 10; shl.b64 %rd3, %rd2, 2; mov.u64 %rd4, sm; add.u64 %rd4, %rd4, %rd3; st.shared.u32 [%rd4], %r1; ret; }\n",
            // Multi-latch & fall-through secondary latch loops
            ".version 8.0\n.target sm_80\n.visible .entry k(.param .u64 o) { .shared .align 4 .b8 sm[64]; .reg .pred %p<4>; .reg .u32 %r<5>; .reg .u64 %rd<3>; ld.param.u64 %rd0, [o]; mov.u32 %r1, 0; mov.u64 %rd1, %rd0; mov.u32 %r2, sm; $H: st.global.u32 [%rd1], %r1; st.shared.u32 [%r2], %r1; mov.u32 %r3, %tid.x; setp.eq.u32 %p1, %r3, 0; @%p1 bra $S; add.u64 %rd1, %rd1, 4; add.u32 %r2, %r2, 4; add.u32 %r1, %r1, 1; setp.lt.u32 %p2, %r1, 4; @%p2 bra $H; bra $D; $S: add.u64 %rd1, %rd1, 65536; add.u32 %r2, %r2, 1024; setp.lt.u32 %p3, %r1, 4; @%p3 bra $H; $D: ret; }\n",
            ".version 8.0\n.target sm_80\n.visible .entry k(.param .u64 o) { .shared .align 4 .b8 sm[64]; .reg .pred %p<3>; .reg .u32 %r<4>; .reg .u64 %rd<3>; ld.param.u64 %rd0, [o]; mov.u32 %r1, 0; mov.u32 %r2, sm; mov.u64 %rd1, %rd0; mov.u32 %r3, %tid.x; bra $H; $S: add.u32 %r2, %r2, 4096; add.u64 %rd1, %rd1, 65536; $H: st.shared.u32 [%r2], %r1; st.global.u32 [%rd1], %r1; setp.eq.u32 %p1, %r3, 0; @%p1 bra $S; add.u32 %r2, %r2, 4; add.u64 %rd1, %rd1, 4; add.u32 %r1, %r1, 1; setp.lt.u32 %p2, %r1, 4; @%p2 bra $H; ret; }\n",
            // Address-space form confusion + generic mbarrier on ParamPtr
            ".version 8.0\n.target sm_80\n.visible .entry k() { .shared .align 4 .b8 s[64]; .reg .u64 %rd1; mov.u64 %rd1, s; st.u32 [%rd1], 1; ret; }\n",
            ".version 8.0\n.target sm_80\n.visible .entry k() { .shared .align 4 .b8 s[64]; .reg .u64 %rd1; cvta.shared.u64 %rd1, s; st.shared.u32 [%rd1], 1; ret; }\n",
            ".version 8.0\n.target sm_80\n.visible .entry k() { .local .align 4 .b8 l[64]; .reg .u64 %rd1; mov.u64 %rd1, l; st.u32 [%rd1], 1; ret; }\n",
            ".version 8.0\n.target sm_80\n.visible .entry k(.param .u64 p0) { .reg .u64 %rd0; ld.param.u64 %rd0, [p0]; mbarrier.init.b64 [%rd0], 32; ret; }\n",
            // mad provenance missing exact const offset
            ".version 8.0\n.target sm_80\n.visible .entry k(.param .u64 o, .param .u64 a, .param .u32 n) { .reg .pred %p1; .reg .u32 %r<3>; .reg .u64 %rd<5>; ld.param.u64 %rd0, [o]; ld.param.u64 %rd1, [a]; ld.param.u32 %r0, [n]; mov.u32 %r1, %tid.x; setp.ge.u32 %p1, %r1, %r0; @%p1 bra $E; sub.u64 %rd2, %rd0, %rd1; cvt.u64.u32 %rd3, %r1; mad.lo.s64 %rd4, %rd3, 4, %rd2; st.global.u32 [%rd4], %r1; $E: ret; }\n",
            // Loop-BB non-dominating CoalescedGroup
            ".version 8.0\n.target sm_80\n.visible .entry k(.param .u64 p0, .param .u32 n) { .reg .pred %p_go, %p_lp; .reg .u32 %r_i, %r_n; .reg .u64 %rd0, %rd1, %rd2; ld.param.u64 %rd0, [p0]; ld.param.u32 %r_n, [n]; mov.u32 %r_i, 0; L: mul.wide.u32 %rd2, %r_i, 8; add.u64 %rd1, %rd0, %rd2; @%p_go st.global.u32 [%rd1 + 0], %r_i; setp.eq.u32 %p_go, %r_i, 0; @%p_go st.global.u32 [%rd1 + 4], %r_i; add.u32 %r_i, %r_i, 1; setp.lt.u32 %p_lp, %r_i, %r_n; @%p_lp bra L; ret; }\n",
        };
        for (size_t i = 0; i < no_sace_cases.size(); ++i) {
            auto rr = rewrite_ptx(no_sace_cases[i], cfg);
            KG_ASSERT(rr.success && rr.stats.eliminated_static_affine == 0 &&
                          rr.stats.eliminated_static_shared == 0 &&
                          rr.stats.eliminated_static_local == 0 &&
                          rr.stats.eliminated_coalesced == 0 &&
                          (rr.stats.dynamic_fast_checks + rr.stats.dynamic_scan_checks) >= 1,
                      "adversarial SACE case #" + std::to_string(i) + " must keep dynamic SFI checks");
        }

        // (e) 64-bit shared const_offset >= 4GiB: MUST fail closed on fast-path launch even at max uint32 smem,
        // and stay dynamically guarded when SACE is disabled.
        {
            const std::string sh64_ptx =
                ".version 8.0\n.target sm_80\n.address_size 64\n"
                ".extern .shared .align 4 .b8 ds[];\n"
                ".visible .entry k() { st.shared.u32 [ds + 4294967296], 7; ret; }\n";
            auto r_sh64 = rewrite_ptx(sh64_ptx, cfg);
            const auto* pl_sh64 = r_sh64.find_entry_plan("k");
            KG_ASSERT(r_sh64.success && pl_sh64 && pl_sh64->has_checked_clone(),
                      "64-bit shared const_offset >= 4GiB must rewrite with checked clone");
            auto d_64k = pl_sh64->prepare_launch(RegionSnapshot{}, {}, LaunchDims{1, 1, 1, 32, 1, 1, 65536}, pol);
            auto d_max = pl_sh64->prepare_launch(RegionSnapshot{}, {}, LaunchDims{1, 1, 1, 32, 1, 1, UINT32_MAX}, pol);
            KG_ASSERT(!d_64k.preconditions_satisfied && d_64k.used_checked_clone &&
                          !d_max.preconditions_satisfied && d_max.used_checked_clone,
                      "64-bit shared const_offset >= 4GiB must never satisfy fast-path SharedDynSize precondition");
            RewriteConfig cfg_ns = cfg;
            cfg_ns.analysis.enable_sace = false;
            auto r_sh64_ns = rewrite_ptx(sh64_ptx, cfg_ns);
            KG_ASSERT(r_sh64_ns.success && r_sh64_ns.stats.dynamic_fast_checks == 1,
                      "64-bit shared const_offset >= 4GiB must emit dynamic check without SACE");
        }

        // (f) cp.async selp bad src-size (32 > 16): global source must NOT eliminate statically
        {
            const std::string cp_bad_src =
                ".version 8.0\n.target sm_80\n.visible .entry k(.param .u64 s, .param .s32 N) { "
                ".shared .align 16 .b8 sm[2048]; .reg .pred %p1; .reg .b32 %r<6>; .reg .b64 %rd<4>; "
                "ld.param.u64 %rd1, [s]; ld.param.s32 %r1, [N]; mov.u32 %r2, %tid.x; setp.lt.s32 %p1, %r2, %r1; "
                "selp.u32 %r3, 32, 0, %p1; mul.wide.s32 %rd2, %r2, 16; add.u64 %rd3, %rd1, %rd2; "
                "mov.u32 %r4, sm; shl.b32 %r5, %r2, 4; add.u32 %r4, %r4, %r5; "
                "cp.async.cg.shared.global [%r4], [%rd3], 16, %r3; ret; }\n";
            auto r_cp = rewrite_ptx(cp_bad_src, cfg);
            KG_ASSERT(r_cp.success && r_cp.stats.eliminated_static_affine == 0 &&
                          (r_cp.stats.dynamic_fast_checks + r_cp.stats.dynamic_scan_checks) >= 1,
                      "cp.async with bad selp src-size 32 > 16 must keep dynamic global check");
        }

        // (g) CoalescedGroup signed int64 overflow: first store may SACE-eliminate, second MUST NOT coalesce
        {
            const std::string coal_ovf =
                ".version 8.0\n.target sm_80\n.address_size 64\n"
                ".visible .entry k(.param .u64 p0) { .reg .u64 %rd0; ld.param.u64 %rd0, [p0]; "
                "st.global.u32 [%rd0 + 0], 1; st.global.u32 [%rd0 + 9223372036854775804], 2; ret; }\n";
            auto r_co = rewrite_ptx(coal_ovf, cfg);
            KG_ASSERT(r_co.success && r_co.stats.eliminated_coalesced == 0 &&
                          (r_co.stats.dynamic_fast_checks + r_co.stats.dynamic_scan_checks) >= 1,
                      "CoalescedGroup signed int64 overflow must NOT coalesce and must keep dynamic check");
        }
    }
}

void test_loops_watchdogs_barriers_and_func_interproc() {
    RewriteConfig cfg;
    cfg.enable_dual_entry_dispatch = true;
    const LaunchPolicy pol{50000000ULL, KG_DEFAULT_STRIDE_MASK};
    const uint64_t base = 0x100000000ULL;
    RegionSnapshot snap{{{base, 4096, KG_PERM_RW, 1, false, "out"}}};

    // 1. Unbounded watchdog + uniform bar.sync demotes; irreducible 2-entry CFG caught; reduction loop demotes
    {
        auto r1 = rewrite_ptx(
            ".version 8.0\n.target sm_80\n.visible .entry wd_b(.param .s32 f) { .reg .pred %p1; .reg .b32 %r1; ld.param.s32 %r1, [f]; $S: bar.sync 0; setp.gt.s32 %p1, %r1, 0; @%p1 bra $S; ret; }\n",
            cfg);
        KG_ASSERT(r1.success && r1.stats.instrumented_loop_backedges == 1 &&
                      r1.stats.uniform_barriers_kept == 0 && r1.stats.soft_barriers_rewritten == 1,
                  "bar.sync inside unbounded watchdog loop must demote to soft barrier");

        auto r2 = rewrite_ptx(
            ".version 8.0\n.target sm_80\n.visible .entry irred(.param .u32 m) { .reg .pred %p1; .reg .b32 %r1; ld.param.u32 %r1, [m]; setp.eq.u32 %p1, %r1, 0; @%p1 bra $L2; $L1: bra $L2; $L2: bra $L1; ret; }\n",
            cfg);
        KG_ASSERT(r2.success && r2.stats.instrumented_loop_backedges >= 1,
                  "irreducible 2-entry CFG cycle must be instrumented with watchdog");

        // CTA-uniform pure-ALU loop keeps native bar.sync; spinlock & divergent ret demote (no bar.red.or.pred)
        auto r_uni = rewrite_ptx(
            ".version 8.0\n.target sm_80\n.visible .entry uni(.param .u64 o, .param .u32 s) { .reg .pred %p1; .reg .b32 %r<3>; .reg .b64 %rd1; ld.param.u64 %rd1, [o]; ld.param.u32 %r1, [s]; $L: bar.sync 0; mul.lo.u32 %r2, %r1, 1664525; add.u32 %r1, %r2, 1013904223; setp.ne.u32 %p1, %r1, 0; @%p1 bra $L; st.global.u32 [%rd1], %r1; ret; }\n",
            cfg);
        KG_ASSERT(r_uni.success && r_uni.stats.instrumented_loop_backedges >= 1 &&
                      r_uni.stats.soft_barriers_rewritten == 0 && r_uni.stats.uniform_barriers_kept == 1,
                  "CTA-uniform pure-ALU loop must preserve native bar.sync 0");

        const std::vector<std::string> demoted_bar_cases = {
            ".version 8.0\n.target sm_80\n.visible .entry s1(.param .u64 f) { .reg .pred %p1; .reg .b32 %r1; .reg .b64 %rd1; ld.param.u64 %rd1, [f]; $S: bar.sync 0; ld.global.u32 %r1, [%rd1]; setp.eq.u32 %p1, %r1, 0; @%p1 bra $S; ret; }\n",
            ".version 8.0\n.target sm_80\n.visible .entry s2(.param .u64 f) { .reg .pred %p1; .reg .u32 %r<3>; .reg .u64 %rd1; ld.param.u64 %rd1, [f]; $L: ld.global.cv.u32 %r1, [%rd1]; add.u32 %r2, %r1, 1; setp.ne.u32 %p1, %r2, 1; @%p1 bra $L; bar.sync 0; ret; }\n",
            ".version 8.0\n.target sm_80\n.visible .entry s3() { .reg .pred %p1; .reg .u32 %r1; mov.u32 %r1, %tid.x; setp.eq.u32 %p1, %r1, 0; @%p1 ret; bar.sync 0; ret; }\n",
            ".version 8.0\n.target sm_80\n.visible .entry s4(.param .s32 K) { .reg .pred %p<3>; .reg .s32 %r<4>; ld.param.s32 %r1, [K]; mov.u32 %r2, %tid.x; setp.eq.u32 %p1, %r2, 0; mov.s32 %r3, 0; $L: @%p1 ret; add.s32 %r3, %r3, 1; setp.lt.s32 %p2, %r3, %r1; @%p2 bra $L; bar.sync 0; ret; }\n",
            ".version 8.0\n.target sm_80\n.visible .entry s5() { .reg .pred %p1; .reg .u32 %r1; mov.u32 %r1, %clock; setp.eq.u32 %p1, %r1, 0; @%p1 bra $S; bar.sync 0; $S: ret; }\n",
            ".version 8.0\n.target sm_80\n.visible .entry s6() { .local .align 4 .b8 loc[4]; .reg .pred %p1; .reg .u32 %r<3>; mov.u32 %r1, %tid.x; st.local.u32 [loc], %r1; ld.local.u32 %r2, [loc]; setp.eq.u32 %p1, %r2, 0; @%p1 bra $S; bar.sync 0; $S: ret; }\n",
            ".version 8.0\n.target sm_80\n.visible .entry s7() { .reg .pred %p<3>; .reg .u32 %r<3>; mov.u32 %r1, %tid.x; mov.u32 %r2, 0; setp.eq.u32 %p1, %r1, 0; @%p1 bra $T; bra $J; $T: mov.u32 %r2, 1; $J: setp.eq.u32 %p2, %r2, 1; @%p2 bra $S; bar.sync 0; $S: ret; }\n",
            ".version 8.0\n.target sm_80\n.visible .entry s8() { .local .align 4 .b8 lb[16]; .reg .pred %p<3>; .reg .u32 %r1; .reg .u64 %rd1; mov.u32 %r1, 0; cvta.local.u64 %rd1, lb; setp.eq.u64 %p1, %rd1, 0; @%p1 bra $T; bra $J; $T: mov.u32 %r1, 1; $J: setp.eq.u32 %p2, %r1, 1; @%p2 bra $S; bar.sync 0; $S: ret; }\n",
            ".version 8.0\n.target sm_80\n.visible .entry s9(.param .u64 ptr) { .shared .align 4 .b8 sm[16]; .reg .pred %p1; .reg .u32 %r<3>; .reg .u64 %rd1; ld.param.u64 %rd1, [ptr]; ld.shared.u32 %r1, [sm]; setp.ne.u32 %p1, %r1, 0; @%p1 bra $S1; bar.sync 0; $S1: ld.global.u32 %r2, [%rd1]; setp.ne.u32 %p1, %r2, 0; @%p1 bra $S2; bar.sync 0; $S2: ret; }\n",
        };
        for (size_t i = 0; i < demoted_bar_cases.size(); ++i) {
            auto r = rewrite_ptx(demoted_bar_cases[i], cfg);
            KG_ASSERT(r.success && r.stats.soft_barriers_rewritten >= 1 && r.stats.uniform_barriers_kept == 0 &&
                          r.rewritten_ptx.find("bar.red.or.pred") == std::string::npos,
                      "non-uniform/spinlock barrier case #" + std::to_string(i) + " must demote to soft barrier");
        }
    }

    // 2. 3-Class Watchdog DoS + s32 wrap + sub-32-bit loops + cvt.u32.u64 + unroll + .func call in loop
    {
        auto r_cg = rewrite_ptx(
            ".version 8.0\n.target sm_80\n.visible .entry cg(.param .u64 o) { .reg .pred %p1; .reg .u32 %r1; .reg .u64 %rd1; ld.param.u64 %rd1, [o]; mov.u32 %r1, 0; $L: add.u32 %r1, %r1, 1; setp.lt.u32 %p1, %r1, 4096; @%p1 bra $L; st.global.u32 [%rd1], %r1; ret; }\n",
            cfg);
        const auto* pl_cg = r_cg.find_entry_plan("cg");
        KG_ASSERT(r_cg.success && pl_cg && pl_cg->has_checked_clone(), "cg must emit checked clone");
        KG_ASSERT(pl_cg->prepare_launch(snap, {base}, LaunchDims{16, 1, 1, 32, 1, 1, 0}, pol).preconditions_satisfied,
                  "16 CTAs * 4096 should take fast path");
        KG_ASSERT(!pl_cg->prepare_launch(snap, {base}, LaunchDims{65536, 1, 1, 32, 1, 1, 0}, pol).preconditions_satisfied,
                  "65536 CTAs * 4096 must reject fast path");

        auto r_2p = rewrite_ptx(
            ".version 8.0\n.target sm_80\n.visible .entry p2(.param .u64 o, .param .u32 N, .param .u32 M) { .reg .pred %p<3>; .reg .u32 %r<5>; .reg .u64 %rd1; ld.param.u64 %rd1, [o]; ld.param.u32 %r1, [N]; ld.param.u32 %r2, [M]; mov.u32 %r3, 0; $O: mov.u32 %r4, 0; $I: add.u32 %r4, %r4, 1; setp.lt.u32 %p2, %r4, %r2; @%p2 bra $I; add.u32 %r3, %r3, 1; setp.lt.u32 %p1, %r3, %r1; @%p1 bra $O; st.global.u32 [%rd1], %r3; ret; }\n",
            cfg);
        const auto* pl_2p = r_2p.find_entry_plan("p2");
        KG_ASSERT(pl_2p->prepare_launch(snap, {base, 64ULL, 64ULL}, LaunchDims{4, 1, 1, 32, 1, 1, 0}, pol).preconditions_satisfied,
                  "64x64 nested loop must pass");
        KG_ASSERT(!pl_2p->prepare_launch(snap, {base, 10000ULL, 10000ULL}, LaunchDims{4, 1, 1, 32, 1, 1, 0}, pol).preconditions_satisfied,
                  "10000x10000 nested loop must fail");

        auto r_pc = rewrite_ptx(
            ".version 8.0\n.target sm_80\n.visible .entry pc(.param .u64 o, .param .u32 N) { .reg .pred %p<3>; .reg .u32 %r<4>; .reg .u64 %rd1; ld.param.u64 %rd1, [o]; ld.param.u32 %r1, [N]; mov.u32 %r2, 0; $O: mov.u32 %r3, 0; $I: add.u32 %r3, %r3, 1; setp.lt.u32 %p2, %r3, 512; @%p2 bra $I; add.u32 %r2, %r2, 1; setp.lt.u32 %p1, %r2, %r1; @%p1 bra $O; st.global.u32 [%rd1], %r2; ret; }\n",
            cfg);
        KG_ASSERT(!r_pc.find_entry_plan("pc")->prepare_launch(snap, {base, 100000ULL}, LaunchDims{4, 1, 1, 32, 1, 1, 0}, pol).preconditions_satisfied,
                  "100000 * 512 * 4 CTAs must fail");

        auto r_wrap = rewrite_ptx(
            ".version 8.0\n.target sm_80\n.visible .entry wr(.param .u64 o, .param .u32 init, .param .u32 n) { .reg .b64 %rd1; .reg .b32 %r<6>; .reg .pred %p1; ld.param.u64 %rd1, [o]; ld.param.u32 %r5, [init]; ld.param.u32 %r2, [n]; mov.u32 %r1, %r5; mov.u32 %r3, 0; L0: add.s32 %r3, %r3, 1; add.s32 %r1, %r1, 1024; setp.lt.s32 %p1, %r1, %r2; @%p1 bra L0; st.global.u32 [%rd1], %r3; ret; }\n",
            cfg);
        const auto* pl_wr = r_wrap.find_entry_plan("wr");
        KG_ASSERT(pl_wr->prepare_launch(snap, {base, 0ULL, 10000ULL}, LaunchDims{1, 1, 1, 1, 1, 1, 0}, pol).preconditions_satisfied,
                  "safe non-wrapping loop must pass");
        KG_ASSERT(!pl_wr->prepare_launch(snap, {base, 2147483647ULL, 10ULL}, LaunchDims{1, 1, 1, 1, 1, 1, 0}, pol).preconditions_satisfied,
                  "iv_init=INT32_MAX s32 wrap must fail precondition");

        // Must keep watchdogs on infinite/unproven loops
        const std::vector<std::string> must_watchdog = {
            ".version 8.0\n.target sm_80\n.visible .entry k() { .reg .pred %p1; .reg .s16 %rs1; mov.s16 %rs1, 0; $L: add.s16 %rs1, %rs1, 2; setp.lt.s16 %p1, %rs1, 32767; @%p1 bra $L; ret; }\n",
            ".version 8.0\n.target sm_80\n.visible .entry k() { .reg .pred %p1; .reg .u16 %rs1; mov.u16 %rs1, 1; $L: shl.b16 %rs1, %rs1, 1; setp.lt.u16 %p1, %rs1, 65535; @%p1 bra $L; ret; }\n",
            ".version 8.0\n.target sm_80\n.visible .entry k() { .reg .pred %p1; .reg .b32 %r1; .reg .b64 %rd1; mov.b64 %rd1, 0; $L: add.s64 %rd1, %rd1, 524288; cvt.u32.u64 %r1, %rd1; setp.ne.s32 %p1, %r1, 33554433; @%p1 bra $L; ret; }\n",
            ".version 8.0\n.target sm_80\n.visible .entry k(.param .s32 K) { .reg .pred %p1; .reg .b32 %r<4>; ld.param.s32 %r1, [K]; and.b32 %r2, %r1, 3; sub.s32 %r3, %r1, %r2; $L: add.s32 %r3, %r3, -4; setp.ne.s32 %p1, %r3, 0; @%p1 bra $L; ret; }\n",
            ".version 8.0\n.target sm_80\n.visible .entry k(.param .s32 K) { .reg .pred %p<4>; .reg .s32 %r<6>; ld.param.s32 %r1, [K]; setp.lt.s32 %p1, %r1, 4; @%p1 bra $E; and.b32 %r2, %r1, 3; sub.s32 %r3, %r2, %r1; mov.s32 %r4, 0; mov.s32 %r5, 1; $L: add.s32 %r4, %r4, 4; setp.eq.s32 %p2, %r4, 4; @!%p2 bra $S; add.s32 %r5, %r3, %r4; $S: setp.ne.s32 %p3, %r5, 0; @%p3 bra $L; $E: ret; }\n",
            ".version 8.0\n.target sm_80\n.visible .entry k(.param .s32 x) { .reg .pred %p<3>; .reg .s32 %r<3>; ld.param.s32 %r1, [x]; mov.s32 %r2, 1; $O: setp.eq.s32 %p1, %r2, 0; @%p1 bra $E; and.b32 %r2, %r1, 3; $L: add.s32 %r2, %r2, -1; setp.ne.s32 %p2, %r2, 0; @%p2 bra $L; bra $O; $E: ret; }\n",
            ".version 8.0\n.target sm_80\n.func heavy(.param .b32 x) { .reg .b32 %r1; .reg .pred %p1; mov.u32 %r1, 0; H0: add.s32 %r1, %r1, 1; setp.lt.s32 %p1, %r1, 100000; @%p1 bra H0; ret; }\n.visible .entry k() { .reg .b32 %r1; .reg .pred %p1; mov.u32 %r1, 0; L0: { .param .b32 p0; st.param.b32 [p0], %r1; call heavy, (p0); } add.s32 %r1, %r1, 1; setp.lt.s32 %p1, %r1, 16; @%p1 bra L0; ret; }\n",
        };
        for (size_t i = 0; i < must_watchdog.size(); ++i) {
            auto r = rewrite_ptx(must_watchdog[i], cfg);
            KG_ASSERT(r.success && r.stats.instrumented_loop_backedges >= 1,
                      "watchdog case #" + std::to_string(i) + " must keep loop watchdog");
        }

        // Exact cvt.u32.u64 64-trip & guarded unroll-by-4 prove finite (0 watchdogs)
        auto r_cvt_ok = rewrite_ptx(
            ".version 8.0\n.target sm_80\n.visible .entry k() { .reg .pred %p1; .reg .b32 %r1; .reg .b64 %rd1; mov.b64 %rd1, 0; $L: add.s64 %rd1, %rd1, 524288; cvt.u32.u64 %r1, %rd1; setp.ne.s32 %p1, %r1, 33554432; @%p1 bra $L; ret; }\n",
            cfg);
        KG_ASSERT(r_cvt_ok.success && r_cvt_ok.stats.instrumented_loop_backedges == 0,
                  "exact cvt.u32.u64 64-trip loop must prove finite");

        auto r_unr_ok = rewrite_ptx(
            ".version 8.0\n.target sm_80\n.visible .entry k(.param .s32 K) { .reg .pred %p<4>; .reg .b32 %r<5>; ld.param.s32 %r1, [K]; setp.lt.s32 %p1, %r1, 1; @%p1 bra $E; add.s32 %r4, %r1, -1; setp.lt.u32 %p2, %r4, 3; @%p2 bra $E; and.b32 %r2, %r1, 3; sub.s32 %r3, %r1, %r2; $L: add.s32 %r3, %r3, -4; setp.ne.s32 %p3, %r3, 0; @%p3 bra $L; $E: ret; }\n",
            cfg);
        KG_ASSERT(r_unr_ok.success && r_unr_ok.stats.instrumented_loop_backedges == 0,
                  "guarded unroll-by-4 counter must prove finite");
    }

    // 3. Warp barriers (FullWarps precondition + divergent & chained elimination)
    {
        auto r_wb = rewrite_ptx(
            ".version 8.0\n.target sm_80\n.visible .entry wbar(.param .u64 o) { .reg .u32 %r1; .reg .u64 %rd1; ld.param.u64 %rd1, [o]; mov.u32 %r1, %tid.x; bar.warp.sync 0xffffffff; bar.sync 0; st.global.u32 [%rd1], %r1; ret; }\n",
            cfg);
        const auto* pl_wb = r_wb.find_entry_plan("wbar");
        KG_ASSERT(r_wb.success && pl_wb && pl_wb->has_checked_clone() && r_wb.stats.soft_barriers_rewritten == 0,
                  "warp-uniform bar.warp.sync must generate FullWarps dual-entry without CTA soft barrier");
        KG_ASSERT(pl_wb->prepare_launch(snap, {base}, LaunchDims{1, 1, 1, 128, 1, 1, 0}, pol).preconditions_satisfied,
                  "FullWarps ntid=128 must take fast path");
        KG_ASSERT(!pl_wb->prepare_launch(snap, {base}, LaunchDims{1, 1, 1, 16, 1, 1, 0}, pol).preconditions_satisfied,
                  "partial warp ntid=16 must route to checked clone");

        // Divergent, mask=0, and chained bar.warp.sync must eliminate raw hardware bar.warp.sync
        for (const std::string& wp : {
                 std::string(".version 8.0\n.target sm_80\n.visible .entry b1() { .reg .pred %p1; .reg .u32 %r1; mov.u32 %r1, %tid.x; setp.eq.u32 %p1, %r1, 0; @%p1 bra L; bar.warp.sync 0xffffffff; ret; L: bra L; }\n"),
                 std::string(".version 8.0\n.target sm_80\n.visible .entry b2() { bar.warp.sync 0x0; ret; }\n"),
                 std::string(".version 8.0\n.target sm_80\n.visible .entry b3() .reqntid 32, 1, 1 { .reg .pred %p1; .reg .u32 %r1; mov.u32 %r1, %tid.x; setp.eq.u32 %p1, %r1, 0; @%p1 bar.warp.sync 0xffffffff; bar.warp.sync 0xffffffff; ret; }\n"),
             }) {
            auto r = rewrite_ptx(wp, cfg);
            KG_ASSERT(r.success && r.rewritten_ptx.find("bar.warp.sync") == std::string::npos,
                      "divergent/zero-mask/chained bar.warp.sync must eliminate raw hardware bar.warp.sync");
        }
    }

    // 4. Interprocedural .func: per-entry exact static smem & clamping_only_sfi baseline mode
    {
        const std::string p_w14 = R"(
.version 8.0
.target sm_80
.address_size 64
.func (.param .u32 out_val) helper_fn(.param .u32 sm_ptr, .param .u64 loc_ptr) {
    .reg .u32 %r<3>; .reg .u64 %rd1;
    ld.param.u32 %r1, [sm_ptr]; ld.param.u64 %rd1, [loc_ptr];
    st.shared.u32 [%r1], 123; ld.local.u32 %r2, [%rd1]; st.param.u32 [out_val], %r2; ret;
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
    st.shared.u32 [sm_huge], 1; ret;
}
)";
        auto rr = rewrite_ptx(p_w14, cfg);
        const auto* pl_sm = rr.find_entry_plan("small_entry");
        const auto* pl_hg = rr.find_entry_plan("huge_entry");
        KG_ASSERT(rr.success && pl_sm && pl_hg &&
                      pl_sm->entry_static_smem_bytes() == 64u && pl_hg->entry_static_smem_bytes() == 4096u,
                  "per-entry static smem must be exact (64 vs 4096)");
        auto prep = pl_sm->prepare_launch(snap, {base, 0ULL}, LaunchDims{1, 1, 1, 32, 1, 1, 0}, pol);
        KG_ASSERT(prep.host_ctx.entry_static_smem_bytes == 64u,
                  "KernelGuardCtx must carry exact entry_static_smem_bytes=64");

        // Clamping-only SFI baseline mode
        RewriteConfig cfg_clamp;
        cfg_clamp.analysis.enable_sace = false;
        cfg_clamp.clamping_only_sfi = true;
        auto r_cl = rewrite_ptx(
            ".version 8.0\n.target sm_80\n.visible .entry clamp_k(.param .u64 o, .param .u32 i) { .reg .b32 %r1; .reg .b64 %rd<4>; ld.param.u64 %rd1, [o]; ld.param.u32 %r1, [i]; mul.wide.u32 %rd2, %r1, 4; add.u64 %rd3, %rd1, %rd2; st.global.f32 [%rd3], 0f3f800000; ret; }\n",
            cfg_clamp);
        KG_ASSERT(r_cl.success && (r_cl.stats.dynamic_fast_checks + r_cl.stats.dynamic_scan_checks) >= 1 &&
                      r_cl.rewritten_ptx.find("atom.global.or.b32") == std::string::npos,
                  "clamping_only_sfi must clamp without atomic fault telemetry");
    }
}

void test_three_tier_dispatch_single_watchdog_and_lazy_emit_modes() {
    // Kernel with BOTH SACE-eliminated global affine memory AND a LoopFinite loop precondition,
    // exercising all 3 DispatchTiers (Fast, Watchdog, Checked) and all 4 EntryEmitModes!
    const std::string p_3tier = R"(
.version 8.0
.target sm_80
.address_size 64
.visible .entry vec_loop_k(
    .param .u64 p_in,
    .param .u64 p_out,
    .param .s32 N,
    .param .s32 K
) {
    .reg .pred %p<3>;
    .reg .b32 %r<8>;
    .reg .b64 %rd<6>;
    .reg .f32 %f<3>;
    ld.param.u64 %rd0, [p_in];
    ld.param.u64 %rd1, [p_out];
    ld.param.s32 %r0, [N];
    ld.param.s32 %r1, [K];
    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %ntid.x;
    mov.u32 %r4, %tid.x;
    mad.lo.s32 %r5, %r2, %r3, %r4;
    setp.ge.s32 %p0, %r5, %r0;
    @%p0 bra $EXIT;
    mul.wide.s32 %rd2, %r5, 4;
    add.s64 %rd3, %rd0, %rd2;
    ld.global.f32 %f0, [%rd3];
    mov.s32 %r6, 0;
    setp.ge.s32 %p1, %r6, %r1;
    @%p1 bra $STORE;
$LOOP:
    add.f32 %f0, %f0, 0f3f800000;
    add.s32 %r6, %r6, 1;
    setp.lt.s32 %p2, %r6, %r1;
    @%p2 bra $LOOP;
$STORE:
    add.s64 %rd4, %rd1, %rd2;
    st.global.f32 [%rd4], %f0;
$EXIT:
    ret;
}
)";

    // 1. EagerMultiVersion emits all 3 entries: Fast + __kg_wd + __kg_checked
    RewriteConfig c_eager;
    c_eager.abi_mode = CtxAbiMode::ConstSymbol;
    c_eager.enable_dual_entry_dispatch = true;
    c_eager.entry_emit_mode = EntryEmitMode::EagerMultiVersion;
    auto re = rewrite_ptx(p_3tier, c_eager);
    KG_ASSERT(re.success, "EagerMultiVersion 3-tier rewrite failed: " + re.error_msg);
    KG_ASSERT(re.stats.eliminated_static_affine == 2 && re.stats.instrumented_loop_backedges == 0,
              "vec_loop_k must SACE-eliminate 2/2 global ops and prove loop finite");
    const auto* pe = re.find_entry_plan("vec_loop_k");
    KG_ASSERT(pe != nullptr && pe->has_checked_clone() && pe->has_watchdog_clone() &&
                  pe->watchdog_entry_name() == "vec_loop_k__kg_wd" &&
                  pe->checked_entry_name() == "vec_loop_k__kg_checked" &&
                  !pe->fast_entry_uses_ctx(),
              "EagerMultiVersion must expose both watchdog and checked clones with fast_entry_uses_ctx==false");
    KG_ASSERT(re.rewritten_ptx.find(".entry vec_loop_k(") != std::string::npos &&
                  re.rewritten_ptx.find(".entry vec_loop_k__kg_wd(") != std::string::npos &&
                  re.rewritten_ptx.find(".entry vec_loop_k__kg_checked(") != std::string::npos,
              "EagerMultiVersion must emit Fast, Watchdog, and Checked entry declarations");

    // 2. Verify structured prepare_launch_fast(LaunchRegionsView, LaunchRequest, KernelGuardCtx&) across ALL 3 tiers!
    const uint64_t b_in = 0x100000000ULL, b_out = 0x200000000ULL;
    RegionSnapshot snap{{{b_in, 512, KG_PERM_READ, 1, false, "in"},
                         {b_out, 512, KG_PERM_RW, 2, false, "out"}}};
    uint64_t rbase = 0, rend = 0;
    auto sorted = build_sorted_region_table(snap, &rbase, &rend);
    LaunchRegionsView rview{sorted.data(), sorted.size(), rbase, rend};
    LaunchPolicy pol{50000000ULL, KG_DEFAULT_STRIDE_MASK};

    // Tier 1 (Fast): N=128 (512B in-bounds), K=64, 1 CTA -> 64 <= 67.1M
    {
        uint64_t params[4] = {b_in, b_out, 128ULL, 64ULL};
        KernelGuardCtx ctx{};
        LaunchRequest req{params, 4, LaunchDims{1, 1, 1, 128, 1, 1, 0}, pol, /*skip_ctx_if_unused=*/true};
        FastLaunchDecision dec = pe->prepare_launch_fast(rview, req, ctx);
        KG_ASSERT(dec.tier == DispatchTier::Fast && dec.preconditions_satisfied && !dec.needs_ctx_upload,
                  "in-bounds finite launch must choose DispatchTier::Fast with needs_ctx_upload==false");
        auto prep = pe->prepare_launch(snap, {b_in, b_out, 128ULL, 64ULL}, LaunchDims{1, 1, 1, 128, 1, 1, 0}, pol);
        KG_ASSERT(prep.preconditions_satisfied && !prep.used_watchdog_clone && !prep.used_checked_clone &&
                      prep.target_entry == "vec_loop_k",
                  "prepare_launch must select fast entry");
    }

    // Tier 2 (Watchdog): N=128 (512B in-bounds -> mem_ok=true), K=100000 * 1024 CTAs = 102.4M > 67.1M (!loop_ok)
    {
        uint64_t params[4] = {b_in, b_out, 128ULL, 100000ULL};
        KernelGuardCtx ctx{};
        LaunchRequest req{params, 4, LaunchDims{1024, 1, 1, 128, 1, 1, 0}, pol, /*skip_ctx_if_unused=*/true};
        FastLaunchDecision dec = pe->prepare_launch_fast(rview, req, ctx);
        KG_ASSERT(dec.tier == DispatchTier::Watchdog && !dec.preconditions_satisfied && dec.needs_ctx_upload &&
                      ctx.host_precond_ok == 0u,
                  "valid memory + loop budget miss must select DispatchTier::Watchdog with ctx upload");
        auto prep = pe->prepare_launch(snap, {b_in, b_out, 128ULL, 100000ULL}, LaunchDims{1024, 1, 1, 128, 1, 1, 0}, pol);
        KG_ASSERT(!prep.preconditions_satisfied && prep.used_watchdog_clone &&
                      prep.target_entry == "vec_loop_k__kg_wd",
                  "prepare_launch must route loop-only miss to watchdog clone");
    }

    // Tier 3 (Checked): N=256 (1024B > 512B -> mem_ok=false), K=16 (small loop)
    {
        uint64_t params[4] = {b_in, b_out, 256ULL, 16ULL};
        KernelGuardCtx ctx{};
        LaunchRequest req{params, 4, LaunchDims{2, 1, 1, 128, 1, 1, 0}, pol, /*skip_ctx_if_unused=*/true};
        FastLaunchDecision dec = pe->prepare_launch_fast(rview, req, ctx);
        KG_ASSERT(dec.tier == DispatchTier::Checked && !dec.preconditions_satisfied && dec.needs_ctx_upload &&
                      ctx.host_precond_ok == 0u,
                  "OOB memory miss must select DispatchTier::Checked with ctx upload");
        auto prep = pe->prepare_launch(snap, {b_in, b_out, 256ULL, 16ULL}, LaunchDims{2, 1, 1, 128, 1, 1, 0}, pol);
        KG_ASSERT(!prep.preconditions_satisfied && !prep.used_watchdog_clone && prep.used_checked_clone &&
                      prep.target_entry == "vec_loop_k__kg_checked",
                  "prepare_launch must route memory miss to checked clone");
    }

    // 3. SingleFastOnly (with AND without enable_dual_entry_dispatch) emits 1 entry yet keeps full 3-tier planner!
    RewriteConfig c_fast = c_eager;
    c_fast.enable_dual_entry_dispatch = false; // Fail-closed: SingleFastOnly forces dual-entry metadata!
    c_fast.entry_emit_mode = EntryEmitMode::SingleFastOnly;
    auto rf = rewrite_ptx(p_3tier, c_fast);
    const auto* pf = rf.find_entry_plan("vec_loop_k");
    KG_ASSERT(rf.success && pf != nullptr && pf->has_watchdog_clone() && pf->has_checked_clone() &&
                  pf->precondition_count() > 0 && !pf->fast_entry_uses_ctx(),
              "SingleFastOnly must preserve watchdog/checked fallback metadata even when enable_dual_entry_dispatch==false");
    KG_ASSERT(rf.rewritten_ptx.find(".entry vec_loop_k(") != std::string::npos &&
                  rf.rewritten_ptx.find(".entry vec_loop_k__kg_wd") == std::string::npos &&
                  rf.rewritten_ptx.find(".entry vec_loop_k__kg_checked") == std::string::npos &&
                  rf.rewritten_ptx.size() < re.rewritten_ptx.size(),
              "SingleFastOnly must omit fallback clones and shrink PTX size");
    {
        uint64_t wd_params[4] = {b_in, b_out, 128ULL, 100000ULL};
        KernelGuardCtx ctx{};
        FastLaunchDecision dec_wd = pf->prepare_launch_fast(
            rview, LaunchRequest{wd_params, 4, LaunchDims{1024, 1, 1, 128, 1, 1, 0}, pol, true}, ctx);
        KG_ASSERT(dec_wd.tier == DispatchTier::Watchdog,
                  "SingleFastOnly entry plan must still signal DispatchTier::Watchdog for lazy compilation");
    }

    // 4. SingleWatchdogOnly: emits ONLY standalone watchdog-instrumented entry under original name
    RewriteConfig c_wd = c_eager;
    c_wd.entry_emit_mode = EntryEmitMode::SingleWatchdogOnly;
    auto rwd = rewrite_ptx(p_3tier, c_wd);
    const auto* pwd = rwd.find_entry_plan("vec_loop_k");
    KG_ASSERT(rwd.success && pwd != nullptr && !pwd->has_watchdog_clone() && !pwd->has_checked_clone() &&
                  pwd->fast_entry_uses_ctx(),
              "SingleWatchdogOnly must emit standalone ctx-using watchdog entry with no extra clones");
    KG_ASSERT(rwd.rewritten_ptx.find(".entry vec_loop_k(") != std::string::npos &&
                  rwd.rewritten_ptx.find(".entry vec_loop_k__kg_wd") == std::string::npos &&
                  rwd.rewritten_ptx.find(".entry vec_loop_k__kg_checked") == std::string::npos,
              "SingleWatchdogOnly must emit only the original entry symbol");

    // 5. SingleCheckedOnly: emits ONLY standalone fully-checked entry under original name
    RewriteConfig c_chk = c_eager;
    c_chk.entry_emit_mode = EntryEmitMode::SingleCheckedOnly;
    auto rchk = rewrite_ptx(p_3tier, c_chk);
    const auto* pchk = rchk.find_entry_plan("vec_loop_k");
    KG_ASSERT(rchk.success && pchk != nullptr && !pchk->has_checked_clone() && !pchk->has_watchdog_clone() &&
                  pchk->fast_entry_uses_ctx(),
              "SingleCheckedOnly must emit standalone ctx-using checked entry with no extra clones");
    KG_ASSERT(rchk.rewritten_ptx.find(".entry vec_loop_k(") != std::string::npos &&
                  rchk.rewritten_ptx.find(".entry vec_loop_k__kg_checked") == std::string::npos,
              "SingleCheckedOnly must emit only the original entry symbol");
    KG_ASSERT(rf.rewritten_ptx.size() < rwd.rewritten_ptx.size() &&
                  rwd.rewritten_ptx.size() < rchk.rewritten_ptx.size(),
              "PTX footprint ordering must hold: SingleFastOnly < SingleWatchdogOnly < SingleCheckedOnly");
}

void test_ptx_image_detection_and_fatbin_extraction() {
    // 1. NEW TDD COVERAGE: looks_like_ptx_image() positive & negative contracts
    {
        std::string out;
        const std::string valid_ptx = ".version 8.0\n.target sm_80\n.address_size 64\n.visible .entry k() { ret; }\n";
        KG_ASSERT(looks_like_ptx_image(valid_ptx.c_str(), out) && out == valid_ptx,
                  "valid PTX image must be recognized");

        const std::string target_only = "// header comment\n.target sm_90a\n.visible .entry k() { ret; }\n";
        out.clear();
        KG_ASSERT(looks_like_ptx_image(target_only.c_str(), out) && out == target_only,
                  "commented PTX with .target must be recognized");

        KG_ASSERT(!looks_like_ptx_image(nullptr, out), "null pointer must return false");
        KG_ASSERT(!looks_like_ptx_image("", out), "empty string must return false");
        KG_ASSERT(!looks_like_ptx_image(".version 8.0", out), "too-short (<16B) string must return false");
        KG_ASSERT(!looks_like_ptx_image("hello world this is plain text without ptx headers", out),
                  "plain text without .version/.target must return false");

        const uint8_t elf_hdr[32] = {0x7F, 'E', 'L', 'F', 2, 1, 1, 0, 0};
        KG_ASSERT(!looks_like_ptx_image(elf_hdr, out), "ELF/cubin binary must return false");

        uint32_t fb_magic[4] = {0xBA55ED50u, 1u, 16u, 0u};
        KG_ASSERT(!looks_like_ptx_image(fb_magic, out), "fatbin magic must return false");

        uint32_t wrap_magic[4] = {0x466243B1u, 1u, 0u, 0u};
        KG_ASSERT(!looks_like_ptx_image(wrap_magic, out), "fatbin wrapper magic must return false");

        uint32_t zstd_magic[4] = {0xFD2FB528u, 0u, 0u, 0u};
        KG_ASSERT(!looks_like_ptx_image(zstd_magic, out), "ZSTD magic must return false");

        const std::string ctrl_garbage = ".version 8.0\x01\x02.target sm_80\n.visible .entry k() { ret; }\n";
        KG_ASSERT(!looks_like_ptx_image(ctrl_garbage.c_str(), out),
                  "control-byte binary garbage must return false");
    }

    // 2. Uncompressed fatbin + __fatBinC_Wrapper_t + compressed flag mismatch
    const std::string sample_ptx = ".version 8.0\n.target sm_80\n.address_size 64\n.visible .entry k() { ret; }\n";
    auto fb_raw = make_synthetic_fatbin(sample_ptx, false);
    std::string extracted;
    KG_ASSERT(fatbin_has_any_code(fb_raw.data()), "valid PTX fatbin must report fatbin_has_any_code");
    KG_ASSERT(extract_ptx_from_fatbin(fb_raw.data(), extracted) && extracted == sample_ptx,
              "failed to extract PTX from uncompressed fatbin");

    struct Wrapper {
        uint32_t magic;
        uint32_t version;
        const void* data;
        void* filename_or_fatbins;
    } wrap{0x466243B1u, 1u, fb_raw.data(), nullptr};
    std::string extracted_wrap;
    KG_ASSERT(extract_ptx_from_fatbin(&wrap, extracted_wrap) && extracted_wrap == sample_ptx,
              "failed to extract PTX via __fatBinC_Wrapper_t");

    auto fb_comp = make_synthetic_fatbin(sample_ptx, true);
    std::string dummy;
    KG_ASSERT(!extract_ptx_from_fatbin(fb_comp.data(), dummy),
              "invalid compressed fatbin without decompressed_size must return false");

    // 3. CUBIN-only fatbin (kind=2 ELF)
    {
        std::vector<uint8_t> elf_fb(16 + 64 + 16, 0);
        auto w16 = [&](size_t off, uint16_t v) { std::memcpy(&elf_fb[off], &v, 2); };
        auto w32 = [&](size_t off, uint32_t v) { std::memcpy(&elf_fb[off], &v, 4); };
        auto w64 = [&](size_t off, uint64_t v) { std::memcpy(&elf_fb[off], &v, 8); };
        w32(0, 0xBA55ED50u); w16(4, 1); w16(6, 16); w64(8, 80);
        w16(16 + 0, 2); w32(16 + 4, 64); w64(16 + 8, 16);
        elf_fb[16 + 64] = 0x7f; elf_fb[16 + 65] = 'E'; elf_fb[16 + 66] = 'L'; elf_fb[16 + 67] = 'F';
        KG_ASSERT(fatbin_has_any_code(elf_fb.data()), "fatbin_has_any_code must detect CUBIN-only fatbin");
        KG_ASSERT(!extract_ptx_from_fatbin(elf_fb.data(), dummy), "CUBIN-only fatbin has no extractable PTX");
    }

    // 4. CUDA 13 LZ4 raw-block compressed PTX fatbin decompression
    {
        const std::string raw_ptx = ".version 8.0\n.target sm_80\n.visible .entry lz4_k() { ret; }\n";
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
        lw16(16 + 0, 1); lw32(16 + 4, 64); lw64(16 + 8, padded);
        lw32(16 + 16, static_cast<uint32_t>(lz4_payload.size()));
        lw32(16 + 40, 0x2011u);
        lw64(16 + 56, static_cast<uint64_t>(raw_ptx.size()));
        std::memcpy(&lz4_fb[16 + 64], lz4_payload.data(), lz4_payload.size());
        std::string extracted_lz4;
        KG_ASSERT(extract_ptx_from_fatbin(lz4_fb.data(), extracted_lz4) && extracted_lz4 == raw_ptx,
                  "CUDA 13 LZ4 fatbin PTX decompression mismatch");
    }

    // 5. Multi-arch Fatbin best-match PTX selection (highest compatible sm <= target_sm)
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
        append_section(multi_fb, 1, 90, reinterpret_cast<const uint8_t*>(ptx_90.data()), ptx_90.size());
        append_section(multi_fb, 2, 80, fake_cubin.data(), fake_cubin.size());
        append_section(multi_fb, 1, 70, reinterpret_cast<const uint8_t*>(ptx_70.data()), ptx_70.size());
        append_section(multi_fb, 1, 80, reinterpret_cast<const uint8_t*>(ptx_80.data()), ptx_80.size());

        uint32_t magic = 0xBA55ED50u;
        uint16_t ver = 1u, hsz = 16u;
        uint64_t fsz = static_cast<uint64_t>(multi_fb.size() - 16u);
        std::memcpy(&multi_fb[0], &magic, 4);
        std::memcpy(&multi_fb[4], &ver, 2);
        std::memcpy(&multi_fb[6], &hsz, 2);
        std::memcpy(&multi_fb[8], &fsz, 8);

        std::string got;
        KG_ASSERT(extract_ptx_from_fatbin(multi_fb.data(), got, 80) && got == ptx_80, "target_sm=80 must select sm_80");
        KG_ASSERT(extract_ptx_from_fatbin(multi_fb.data(), got, 86) && got == ptx_80, "target_sm=86 must select sm_80");
        KG_ASSERT(extract_ptx_from_fatbin(multi_fb.data(), got, 75) && got == ptx_70, "target_sm=75 must select sm_70");
        KG_ASSERT(extract_ptx_from_fatbin(multi_fb.data(), got, 90) && got == ptx_90, "target_sm=90 must select sm_90");
        KG_ASSERT(extract_ptx_from_fatbin(multi_fb.data(), got, 60) && got == ptx_70, "target_sm=60 must fall back to sm_70");
        KG_ASSERT(extract_ptx_from_fatbin(multi_fb.data(), got, 0) && got == ptx_70, "target_sm=0 must pick lowest sm_70");
    }
}

void test_atc27_soundness_loop_dce_and_global_fail_stats() {
    RewriteConfig cfg;
    cfg.abi_mode = CtxAbiMode::ExtraParam;
    cfg.enable_dual_entry_dispatch = true;
    cfg.entry_emit_mode = EntryEmitMode::EagerMultiVersion;

    // 1. .maxntid 256, 1, 1 MUST NOT statically bound %tid.y == 0 on .shared or s32 overflow on .global
    {
        const std::string p_maxntid_smem = R"(
.version 8.0
.target sm_80
.address_size 64
.visible .entry maxntid_smem_k(.param .u64 out) .maxntid 256, 1, 1 {
    .shared .align 4 .u32 sbuf[256];
    .reg .u32 %r<8>;
    .reg .u64 %rd<3>;
    ld.param.u64 %rd0, [out];
    mov.u32 %r0, %tid.x;
    mov.u32 %r1, %tid.y;
    shl.b32 %r2, %r1, 8;
    add.u32 %r3, %r0, %r2;
    shl.b32 %r4, %r3, 2;
    mov.u32 %r6, sbuf;
    add.u32 %r7, %r6, %r4;
    st.shared.u32 [%r7], %r0;
    ld.shared.u32 %r5, [%r7];
    st.global.u32 [%rd0], %r5;
    ret;
}
)";
        auto rr = rewrite_ptx(p_maxntid_smem, cfg);
        KG_ASSERT(rr.success, "maxntid_smem_k rewrite failed: " + rr.error_msg);
        const auto* ep = rr.find_entry_plan("maxntid_smem_k");
        KG_ASSERT(ep != nullptr, "missing entry plan for maxntid_smem_k");
        const uint64_t b0 = 0x100000000ULL;
        RegionSnapshot snap0{{{b0, 64, KG_PERM_RW, 1, false, "out"}}};
        LaunchPolicy pol0{50000000ULL, KG_DEFAULT_STRIDE_MASK};
        auto prep_2d = ep->prepare_launch(snap0, {b0}, LaunchDims{1, 1, 1, 16, 16, 1, 0}, pol0);
        KG_ASSERT(rr.stats.eliminated_static_shared == 0 ||
                      (!prep_2d.preconditions_satisfied && prep_2d.used_checked_clone),
                  ".maxntid 256,1,1 must reject 2D (16x16) .shared launch onto checked clone");
        auto prep_1d = ep->prepare_launch(snap0, {b0}, LaunchDims{1, 1, 1, 256, 1, 1, 0}, pol0);
        KG_ASSERT(prep_1d.preconditions_satisfied && !prep_1d.used_checked_clone,
                  ".maxntid 256,1,1 1D (256x1) .shared launch should still satisfy SharedBound precondition");
    }
    {
        const std::string p_maxntid_s32 = R"(
.version 8.0
.target sm_80
.address_size 64
.visible .entry maxntid_s32_k(.param .u64 out, .param .u32 N) .maxntid 256, 1, 1 {
    .reg .pred %p0;
    .reg .s32 %r<6>;
    .reg .u64 %rd<3>;
    ld.param.u64 %rd0, [out];
    ld.param.u32 %r0, [N];
    mov.u32 %r1, %tid.y;
    mul.lo.s32 %r2, %r1, 1073741824;
    add.s32 %r3, %r2, %r2;
    setp.ge.s32 %p0, %r3, %r0;
    @%p0 bra $DONE;
    mul.wide.s32 %rd1, %r3, 4;
    add.s64 %rd2, %rd0, %rd1;
    st.global.u32 [%rd2], %r1;
$DONE:
    ret;
}
)";
        auto rr = rewrite_ptx(p_maxntid_s32, cfg);
        KG_ASSERT(rr.success, "maxntid_s32_k rewrite failed: " + rr.error_msg);
        KG_ASSERT(rr.stats.eliminated_static_affine == 0,
                  ".maxntid 256,1,1 must NOT statically prove signed 32-bit wrap-free index from tid.y");
    }

    // 2. LoopFinite cycle-weighted body cost coupled to LaunchPolicy::cycle_budget
    {
        const std::string p_heavy = R"(
.version 8.0
.target sm_80
.address_size 64
.visible .entry heavy_div_loop(.param .u64 out, .param .s32 N) {
    .reg .pred %p<2>;
    .reg .s32 %r<3>;
    .reg .f64 %fd<3>;
    .reg .u64 %rd0;
    ld.param.u64 %rd0, [out];
    ld.param.s32 %r0, [N];
    mov.s32 %r1, 0;
    mov.f64 %fd0, 0d3ff0000000000000;
    mov.f64 %fd1, 0d3ff0000000000001;
    setp.ge.s32 %p0, %r1, %r0;
    @%p0 bra $DONE;
$LP:
    div.rn.f64 %fd0, %fd0, %fd1;
    div.rn.f64 %fd0, %fd0, %fd1;
    div.rn.f64 %fd0, %fd0, %fd1;
    div.rn.f64 %fd0, %fd0, %fd1;
    add.s32 %r1, %r1, 1;
    setp.lt.s32 %p1, %r1, %r0;
    @%p1 bra $LP;
$DONE:
    st.global.f64 [%rd0], %fd0;
    ret;
}
)";
        auto rr = rewrite_ptx(p_heavy, cfg);
        KG_ASSERT(rr.success, "heavy_div_loop rewrite failed: " + rr.error_msg);
        const auto* ep = rr.find_entry_plan("heavy_div_loop");
        KG_ASSERT(ep != nullptr && ep->has_watchdog_clone(),
                  "heavy_div_loop must expose watchdog clone for cycle-budget Miss");
        const uint64_t b = 0x100000000ULL;
        RegionSnapshot snap{{{b, 256, KG_PERM_RW, 1, false, "out"}}};
        LaunchDims dims{1, 1, 1, 32, 1, 1, 0};
        // Small cycle_budget (2M) with N=50000 (body_cycles >= 256 -> 12.8M cycles > 2M) must miss LoopFinite!
        auto prep_tight = ep->prepare_launch(snap, {b, 50000ULL}, dims, LaunchPolicy{2000000ULL, KG_DEFAULT_STRIDE_MASK});
        KG_ASSERT(!prep_tight.preconditions_satisfied && prep_tight.used_watchdog_clone,
                  "heavy div.f64 loop exceeding cycle_budget must route to Watchdog clone");
        // Generous cycle_budget (200M) with N=50000 satisfies LoopFinite (12.8M <= 200M)
        auto prep_wide = ep->prepare_launch(snap, {b, 50000ULL}, dims, LaunchPolicy{200000000ULL, KG_DEFAULT_STRIDE_MASK});
        KG_ASSERT(!prep_wide.used_watchdog_clone,
                  "heavy div.f64 loop within generous cycle_budget should not fail LoopFinite");
    }

    // 3. Side-effect-free dead loop (80_Gemm_Max_Subtract_GELU pattern) preserves ptxas DCE (0 watchdogs)
    {
        const std::string p_dead = R"(
.version 8.0
.target sm_80
.address_size 64
.visible .entry dead_loop_k(.param .u64 out, .param .s32 M, .param .s32 N) {
    .reg .pred %p<5>;
    .reg .s32 %r<6>;
    .reg .f32 %f<3>;
    .reg .u64 %rd0;
    ld.param.u64 %rd0, [out];
    ld.param.s32 %r0, [M];
    ld.param.s32 %r1, [N];
    setp.lt.s32 %p0, %r0, 1;
    setp.lt.s32 %p1, %r1, 1;
    or.pred %p2, %p0, %p1;
    @%p2 bra $EXIT;
    mov.s32 %r2, 0;
    mov.f32 %f0, 0f00000000;
$LP:
    add.f32 %f0, %f0, 0f3f800000;
    add.s32 %r2, %r2, 1;
    setp.lt.s32 %p3, %r2, %r0;
    @%p3 bra $LP;
    st.global.u32 [%rd0], 7;
$EXIT:
    ret;
}
)";
        auto rr = rewrite_ptx(p_dead, cfg);
        KG_ASSERT(rr.success, "dead_loop_k rewrite failed: " + rr.error_msg);
        KG_ASSERT(rr.stats.instrumented_loop_backedges == 0,
                  "provably-terminating side-effect-free dead loop must keep 0 watchdogs for ptxas DCE");
    }

    // 4. Disaggregated .global SACE failure attribution counters sum faithfully for non-eliminated ops
    {
        const std::string p_fail = R"(
.version 8.0
.target sm_80
.address_size 64
.visible .entry fail_attr_k(.param .u64 p, .param .u32 N) {
    .reg .u32 %r<6>;
    .reg .u64 %rd<9>;
    ld.param.u64 %rd0, [p];
    ld.param.u32 %r0, [N];
    mov.u32 %r1, %tid.x;
    ld.global.u64 %rd1, [%rd0];
    ld.global.s32 %r2, [%rd0];
    ld.global.u32 %r4, [%rd1];
    mul.wide.s32 %rd3, %r2, 4;
    add.s64 %rd4, %rd0, %rd3;
    st.global.u32 [%rd4], %r0;
    sub.u64 %rd7, %rd0, %rd1;
    st.global.u32 [%rd7], %r1;
    shr.u32 %r3, %r2, 1;
    mul.wide.u32 %rd5, %r3, 4;
    add.u64 %rd6, %rd0, %rd5;
    st.global.u32 [%rd6], %r0;
    st.global.u32 [%rd0 + 1], %r0;
    ret;
}
)";
        auto rr = rewrite_ptx(p_fail, cfg);
        KG_ASSERT(rr.success, "fail_attr_k rewrite failed: " + rr.error_msg);
        const uint32_t fail_sum = rr.stats.global_fail_non_param_base +
                                  rr.stats.global_fail_non_affine_index +
                                  rr.stats.global_fail_missing_bound_guard +
                                  rr.stats.global_fail_s32_overflow +
                                  rr.stats.global_fail_alignment +
                                  rr.stats.global_fail_other;
        KG_ASSERT(rr.stats.total_global_mem_ops == 7 &&
                      rr.stats.eliminated_static_affine + rr.stats.eliminated_coalesced + fail_sum == 7,
                  "global_fail_* attribution must conserve all non-eliminated global ops");
        KG_ASSERT(rr.stats.global_fail_non_param_base >= 1 &&
                      rr.stats.global_fail_non_affine_index >= 1 &&
                      rr.stats.global_fail_s32_overflow >= 1 &&
                      rr.stats.global_fail_missing_bound_guard >= 1 &&
                      rr.stats.global_fail_alignment >= 1,
                  "fail_attr mismatch: npb=" + std::to_string(rr.stats.global_fail_non_param_base) +
                      " nai=" + std::to_string(rr.stats.global_fail_non_affine_index) +
                      " mbg=" + std::to_string(rr.stats.global_fail_missing_bound_guard) +
                      " s32=" + std::to_string(rr.stats.global_fail_s32_overflow) +
                      " aln=" + std::to_string(rr.stats.global_fail_alignment) +
                      " oth=" + std::to_string(rr.stats.global_fail_other));
    }
}

} // namespace

int main() {
    return kernelguard::test::run_suite("kg_ptx_sace_test", {
        {"launch_planner_alignment_and_500_regions", test_launch_planner_alignment_and_500_regions},
        {"ptx_ir_parsing_high_vreg_and_write_only_sfi", test_ptx_ir_parsing_high_vreg_and_write_only_sfi},
        {"admission_gate_opcodes_directives_and_limits", test_admission_gate_opcodes_directives_and_limits},
        {"hopper_sm90_tma_mbarrier_and_wgmma_contracts", test_hopper_sm90_tma_mbarrier_and_wgmma_contracts},
        {"sace_prover_positive_and_adversarial_soundness", test_sace_prover_positive_and_adversarial_soundness},
        {"loops_watchdogs_barriers_and_func_interproc", test_loops_watchdogs_barriers_and_func_interproc},
        {"three_tier_dispatch_single_watchdog_and_lazy_emit_modes", test_three_tier_dispatch_single_watchdog_and_lazy_emit_modes},
        {"ptx_image_detection_and_fatbin_extraction", test_ptx_image_detection_and_fatbin_extraction},
        {"atc27_soundness_loop_dce_and_global_fail_stats", test_atc27_soundness_loop_dce_and_global_fail_stats},
    });
}
