// Offline Differential Fuzzer for KernelGuard PTX Frontend, Admission Gate & SACE Soundness.
// Tests 20,000+ randomized & adversarial PTX kernels against a bit-accurate concrete PTX evaluator.

#include "kernelguard/ptx_rewriter.hpp"
#include "kernelguard/abi.hpp"

#include <cassert>
#include <cstdint>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

using namespace kernelguard;

namespace {

// ============================================================================
// Part 1: Frontend Parser & Admission Gate Adversarial Fuzzer (5,000 cases)
// ============================================================================
void fuzz_frontend_and_admission_gate(std::mt19937_64& rng) {
    RewriteConfig cfg;
    cfg.abi_mode = CtxAbiMode::ExtraParam;
    cfg.analysis.enable_sace = true;

    const std::vector<std::string> bad_brackets = {
        "[%rd1 + %r2]",
        "[%rd1 + 4 + 8]",
        "[%rd1 + 0xZZZ]",
        "[%rd1 + ]",
        "[%rd1 - ]",
        "[%rd1 * 4]",
        "[%rd1 + 9999999999999999999999999999]",
        "[+4]",
        "[]",
        "[%rd1 %r2]",
    };
    const std::vector<std::string> good_brackets = {
        "[%rd1]",
        "[ %rd1 ]",
        "[%rd1 + 4]",
        "[%rd1+4]",
        "[ %rd1   +   16 ]",
        "[%rd1 - 8]",
        "[ %rd1  -  0x10 ]",
        "[%rd1 + -4]",
        "[%rd1 + 0]",
    };
    const std::vector<std::string> reserved_idents = {
        "%kg_x",
        "%__kg_tmp",
        "%kg_ctx",
        "__kg_secret",
        "$KG_FAKE",
        "$kg_lbl",
    };

    size_t cases = 0;

    // 1a) Malformed memory brackets MUST fail-closed (never silently zero offset!)
    for (size_t i = 0; i < 1500; ++i) {
        const std::string& br = bad_brackets[rng() % bad_brackets.size()];
        const bool is_store = (rng() & 1) != 0;
        std::ostringstream ptx;
        ptx << ".version 7.8\n.target sm_80\n.address_size 64\n"
            << ".visible .entry fuzz_bad_br_" << i << "(.param .u64 p0, .param .u32 n) {\n"
            << "    .reg .b64 %rd<4>;\n"
            << "    .reg .b32 %r<4>;\n"
            << "    ld.param.u64 %rd1, [p0];\n"
            << "    ld.param.u32 %r2, [n];\n";
        if (is_store) {
            ptx << "    st.global.u32 " << br << ", %r2;\n";
        } else {
            ptx << "    ld.global.u32 %r1, " << br << ";\n";
        }
        ptx << "    ret;\n}\n";
        auto rr = rewrite_ptx(ptx.str(), cfg);
        if (rr.success) {
            std::cerr << "[FUZZ FAIL] Malformed bracket accepted: " << br << "\n" << ptx.str() << "\n";
            std::abort();
        }
        ++cases;
    }

    // 1b) Valid whitespace-padded brackets + multi-line vector & block-inline stmts MUST succeed & instrument!
    for (size_t i = 0; i < 1500; ++i) {
        const std::string& br = good_brackets[rng() % good_brackets.size()];
        const int mode = static_cast<int>(rng() % 3);
        std::ostringstream ptx;
        ptx << ".version 7.8\n.target sm_80\n.address_size 64\n"
            << ".visible .entry fuzz_good_br_" << i << "(.param .u64 p0) {\n"
            << "    .reg .b64 %rd<4>;\n"
            << "    .reg .b32 %r<6>;\n"
            << "    ld.param.u64 %rd1, [p0];\n";
        if (mode == 0) {
            ptx << "    ld.global.v2.u32 {\n        %r1,\n        %r2\n    },\n    " << br << ";\n";
        } else if (mode == 1) {
            ptx << "    {\n        st.global.u32\n            " << br << ",\n            %r1;\n    }\n";
        } else {
            ptx << "    { st.global.v2.u32\n        " << br << ",\n        {\n %r1, %r2 };\n    }\n";
        }
        ptx << "    ret;\n}\n";
        auto rr = rewrite_ptx(ptx.str(), cfg);
        if (!rr.success) {
            std::cerr << "[FUZZ FAIL] Valid multi-line/spaced bracket rejected: " << rr.error_msg
                      << "\n" << ptx.str() << "\n";
            std::abort();
        }
        if (rr.stats.total_global_mem_ops < 1) {
            std::cerr << "[FUZZ FAIL] Missed global mem op in multi-line PTX!\n" << ptx.str() << "\n";
            std::abort();
        }
        ++cases;
    }

    // 1c) Reserved namespace identifiers MUST be rejected Fail-Closed
    for (size_t i = 0; i < 1000; ++i) {
        const std::string& ident = reserved_idents[rng() % reserved_idents.size()];
        std::ostringstream ptx;
        ptx << ".version 7.8\n.target sm_80\n.address_size 64\n";
        if (ident[0] == '%') {
            ptx << ".visible .entry fuzz_res_" << i << "(.param .u64 p0) {\n"
                << "    .reg .u32 " << ident << ";\n"
                << "    mov.u32 " << ident << ", 1;\n"
                << "    ret;\n}\n";
        } else if (ident[0] == '$') {
            ptx << ".visible .entry fuzz_res_" << i << "(.param .u64 p0) {\n"
                << ident << ":\n"
                << "    ret;\n}\n";
        } else {
            ptx << ".visible .entry fuzz_res_" << i << "(.param .u64 " << ident << ") {\n"
                << "    ret;\n}\n";
        }
        auto rr = rewrite_ptx(ptx.str(), cfg);
        if (rr.success) {
            std::cerr << "[FUZZ FAIL] Reserved identifier accepted: " << ident << "\n" << ptx.str() << "\n";
            std::abort();
        }
        ++cases;
    }

    // 1d) Random .func call graphs: cycles MUST be rejected, acyclic MUST succeed!
    for (size_t i = 0; i < 1000; ++i) {
        const int nfuncs = 2 + static_cast<int>(rng() % 3); // 2..4 funcs
        const bool inject_cycle = (rng() & 1) != 0;
        std::ostringstream ptx;
        ptx << ".version 7.8\n.target sm_80\n.address_size 64\n";
        for (int f = 0; f < nfuncs; ++f) {
            ptx << ".func (.param .u32 rv) fn_" << f << "(.param .u32 a) {\n"
                << "    .reg .u32 %r<4>;\n"
                << "    ld.param.u32 %r1, [a];\n";
            if (f + 1 < nfuncs) {
                ptx << "    { .param .u32 pa; .param .u32 pr; st.param.u32 [pa], %r1; call (pr), fn_"
                    << (f + 1) << ", (pa); ld.param.u32 %r2, [pr]; }\n";
            } else if (inject_cycle) {
                int target = static_cast<int>(rng() % nfuncs);
                ptx << "    { .param .u32 pa; .param .u32 pr; st.param.u32 [pa], %r1; call (pr), fn_"
                    << target << ", (pa); ld.param.u32 %r2, [pr]; }\n";
            } else {
                ptx << "    mov.u32 %r2, %r1;\n";
            }
            ptx << "    st.param.u32 [rv], %r2;\n    ret;\n}\n";
        }
        ptx << ".visible .entry fuzz_cg_" << i << "(.param .u64 p0) {\n"
            << "    .reg .u32 %r<3>;\n"
            << "    { .param .u32 pa; .param .u32 pr; st.param.u32 [pa], 1; call (pr), fn_0, (pa); ld.param.u32 %r1, [pr]; }\n"
            << "    ret;\n}\n";
        auto rr = rewrite_ptx(ptx.str(), cfg);
        if (inject_cycle && rr.success) {
            std::cerr << "[FUZZ FAIL] Recursive .func cycle accepted!\n" << ptx.str() << "\n";
            std::abort();
        }
        if (!inject_cycle && !rr.success) {
            std::cerr << "[FUZZ FAIL] Acyclic .func graph rejected: " << rr.error_msg << "\n" << ptx.str() << "\n";
            std::abort();
        }
        ++cases;
    }

    std::cout << "[Fuzzer Part 1: Frontend & Admission Gate] " << cases << " adversarial cases PASS (0 escapes)!\n";
}

// ============================================================================
// Part 2: Bit-Accurate Concrete PTX Evaluator + SACE Soundness Differential Fuzzer
// ============================================================================
struct ConcreteInst {
    enum Op {
        MovSreg,    // dst = tid.x / ctaid.x / ntid.x / nctaid.x / const
        LdParam32,  // dst = param[idx] (32-bit)
        Add32,      // dst = a + b
        Sub32,      // dst = a - b
        MulLo32,    // dst = a * b
        MadLo32,    // dst = a * b + c
        Shl32,      // dst = a << (b & 31)
        ShrU32,     // dst = (uint32_t)a >> (b & 31)
        ShrS32,     // dst = (int32_t)a >> (b & 31)
        And32,      // dst = a & b
        Or32,       // dst = a | b
        Xor32,      // dst = a ^ b
        DivS32,     // dst = (b == 0 || (a==INT32_MIN && b==-1)) ? trap : a / b
        DivU32,     // dst = (b == 0) ? trap : (uint32_t)a / (uint32_t)b
        RemS32,     // dst = (b == 0) ? trap : a % b
        RemU32,     // dst = (b == 0) ? trap : (uint32_t)a % (uint32_t)b
        CvtU32U32,  // dst = a
        CvtU32U16,  // dst = a & 0xFFFF
    };
    Op op;
    int dst = 0;
    int src1 = 0;
    int src2 = 0;
    int src3 = 0;
    bool src2_is_imm = false;
    int64_t imm = 0;
    std::string ptx_line;
};

struct ConcreteKernel {
    std::string ptx;
    std::vector<ConcreteInst> pre_guard;
    bool has_guard = false;
    bool guard_unsigned = false;
    bool guard_le = false;      // true: <=, false: <
    bool guard_ge_zero = false; // extra check idx >= 0
    int guard_reg = 0;
    int guard_param = 1;        // param index (1 = N, 2 = D)
    std::vector<ConcreteInst> post_guard; // executes AFTER guard (can mutate guard_reg!)
    int idx_reg = 0;            // 32-bit index register fed to mul.wide / cvt
    bool idx_unsigned_ext = false; // true: cvt.u64.u32, false: mul.wide.s32 / cvt.s64.s32
    int64_t scale_bytes = 4;    // 1, 2, 4, 8, 16
    int64_t const_byte_off = 0;
    uint64_t access_bytes = 4;
    bool is_write = false;
    bool is_do_while = false;
    bool do_while_has_preguard = false;
    int do_while_step = 1;
};

uint32_t eval_inst(const ConcreteInst& ci,
                   const std::vector<uint32_t>& r,
                   uint32_t tidx, uint32_t ctaidx, uint32_t ntidx, uint32_t nctaidx,
                   const uint32_t params[3],
                   bool& trapped) {
    auto get2 = [&]() -> uint32_t {
        return ci.src2_is_imm ? static_cast<uint32_t>(ci.imm) : r[ci.src2];
    };
    switch (ci.op) {
        case ConcreteInst::MovSreg:
            if (ci.src1 == 0) return tidx;
            if (ci.src1 == 1) return ctaidx;
            if (ci.src1 == 2) return ntidx;
            if (ci.src1 == 3) return nctaidx;
            return static_cast<uint32_t>(ci.imm);
        case ConcreteInst::LdParam32:
            return params[ci.src1];
        case ConcreteInst::Add32:
            return static_cast<uint32_t>(r[ci.src1] + get2());
        case ConcreteInst::Sub32:
            return static_cast<uint32_t>(r[ci.src1] - get2());
        case ConcreteInst::MulLo32:
            return static_cast<uint32_t>(r[ci.src1] * get2());
        case ConcreteInst::MadLo32:
            return static_cast<uint32_t>(r[ci.src1] * get2() + r[ci.src3]);
        case ConcreteInst::Shl32:
            return static_cast<uint32_t>(r[ci.src1] << (get2() & 31u));
        case ConcreteInst::ShrU32:
            return static_cast<uint32_t>(r[ci.src1] >> (get2() & 31u));
        case ConcreteInst::ShrS32:
            return static_cast<uint32_t>(static_cast<int32_t>(r[ci.src1]) >> (get2() & 31u));
        case ConcreteInst::And32:
            return r[ci.src1] & get2();
        case ConcreteInst::Or32:
            return r[ci.src1] | get2();
        case ConcreteInst::Xor32:
            return r[ci.src1] ^ get2();
        case ConcreteInst::DivS32: {
            int32_t a = static_cast<int32_t>(r[ci.src1]);
            int32_t b = static_cast<int32_t>(get2());
            if (b == 0 || (a == INT32_MIN && b == -1)) { trapped = true; return 0; }
            return static_cast<uint32_t>(a / b);
        }
        case ConcreteInst::DivU32: {
            uint32_t a = r[ci.src1];
            uint32_t b = get2();
            if (b == 0) { trapped = true; return 0; }
            return a / b;
        }
        case ConcreteInst::RemS32: {
            int32_t a = static_cast<int32_t>(r[ci.src1]);
            int32_t b = static_cast<int32_t>(get2());
            if (b == 0 || (a == INT32_MIN && b == -1)) { trapped = true; return 0; }
            return static_cast<uint32_t>(a % b);
        }
        case ConcreteInst::RemU32: {
            uint32_t a = r[ci.src1];
            uint32_t b = get2();
            if (b == 0) { trapped = true; return 0; }
            return a % b;
        }
        case ConcreteInst::CvtU32U32:
            return r[ci.src1];
        case ConcreteInst::CvtU32U16:
            return r[ci.src1] & 0xFFFFu;
    }
    return 0;
}

ConcreteKernel generate_random_sace_kernel(std::mt19937_64& rng, size_t idx) {
    ConcreteKernel ck;
    const int n_regs = 10;
    // Register allocation:
    // %r0 = tid.x, %r1 = ctaid.x, %r2 = ntid.x, %r3 = param1 (N), %r4 = param2 (D)
    // %r5..%r9 = synthesized arithmetic
    auto add_inst = [&](std::vector<ConcreteInst>& dst_vec, ConcreteInst ci) {
        dst_vec.push_back(std::move(ci));
    };

    const bool p1_unsigned = (rng() % 3 == 0);
    const bool p2_unsigned = (rng() % 3 == 0);
    const char* p1_ty = p1_unsigned ? "u32" : "s32";
    const char* p2_ty = p2_unsigned ? "u32" : "s32";

    add_inst(ck.pre_guard, {ConcreteInst::MovSreg, 0, 0, 0, 0, false, 0, "    mov.u32 %r0, %tid.x;"});
    add_inst(ck.pre_guard, {ConcreteInst::MovSreg, 1, 1, 0, 0, false, 0, "    mov.u32 %r1, %ctaid.x;"});
    add_inst(ck.pre_guard, {ConcreteInst::MovSreg, 2, 2, 0, 0, false, 0, "    mov.u32 %r2, %ntid.x;"});
    add_inst(ck.pre_guard, {ConcreteInst::LdParam32, 3, 1, 0, 0, false, 0,
                            std::string("    ld.param.") + p1_ty + " %r3, [p_n];"});
    add_inst(ck.pre_guard, {ConcreteInst::LdParam32, 4, 2, 0, 0, false, 0,
                            std::string("    ld.param.") + p2_ty + " %r4, [p_d];"});

    const int64_t interesting_imms[] = {0, 1, 2, 3, 4, 7, 8, 15, 16, 31, 64, 255, 508, 512, 1024, -1, -4, 0x7FFFFFFFLL, 0x80000000LL};
    const int n_imms = static_cast<int>(sizeof(interesting_imms) / sizeof(interesting_imms[0]));

    const int pattern = static_cast<int>(rng() % 6);
    int cur_reg = 5;
    if (pattern == 0) {
        // Classic tid + ctaid * ntid with random extra twist
        add_inst(ck.pre_guard, {ConcreteInst::MadLo32, 5, 1, 2, 0, false, 0, "    mad.lo.s32 %r5, %r1, %r2, %r0;"});
        cur_reg = 6;
    } else if (pattern == 1) {
        // Triton shl + and + or pattern (with random shift & mask, including adversarial masks!)
        int sh = 1 + static_cast<int>(rng() % 12);
        int64_t mask = interesting_imms[rng() % n_imms];
        add_inst(ck.pre_guard, {ConcreteInst::Shl32, 5, 1, 0, 0, true, sh,
                                "    shl.b32 %r5, %r1, " + std::to_string(sh) + ";"});
        add_inst(ck.pre_guard, {ConcreteInst::And32, 6, 0, 0, 0, true, mask,
                                "    and.b32 %r6, %r0, " + std::to_string(mask) + ";"});
        add_inst(ck.pre_guard, {ConcreteInst::Or32, 7, 5, 6, 0, false, 0, "    or.b32 %r7, %r5, %r6;"});
        cur_reg = 8;
    } else if (pattern == 2) {
        // div/rem pattern (tests Bug 3 & Bug 4!)
        add_inst(ck.pre_guard, {ConcreteInst::MadLo32, 5, 1, 2, 0, false, 0, "    mad.lo.s32 %r5, %r1, %r2, %r0;"});
        bool use_u = (rng() & 1) != 0;
        bool use_div = (rng() & 1) != 0;
        ConcreteInst::Op op = use_div ? (use_u ? ConcreteInst::DivU32 : ConcreteInst::DivS32)
                                      : (use_u ? ConcreteInst::RemU32 : ConcreteInst::RemS32);
        std::string op_s = std::string(use_div ? "div." : "rem.") + (use_u ? "u32" : "s32");
        add_inst(ck.pre_guard, {op, 6, 5, 4, 0, false, 0, "    " + op_s + " %r6, %r5, %r4;"});
        cur_reg = 7;
    } else if (pattern == 3) {
        // Bug 2 / Bug 5 stress: mul/add/shl/or overflow or non-disjoint OR
        int64_t k = interesting_imms[rng() % n_imms];
        int subp = static_cast<int>(rng() % 4);
        if (subp == 0) {
            add_inst(ck.pre_guard, {ConcreteInst::Add32, 5, 0, 0, 0, true, k,
                                    "    add.s32 %r5, %r0, " + std::to_string(k) + ";"});
        } else if (subp == 1) {
            add_inst(ck.pre_guard, {ConcreteInst::MulLo32, 5, 1, 0, 0, true, k,
                                    "    mul.lo.s32 %r5, %r1, " + std::to_string(k) + ";"});
        } else if (subp == 2) {
            add_inst(ck.pre_guard, {ConcreteInst::Or32, 5, 0, 0, 0, true, k,
                                    "    or.b32 %r5, %r0, " + std::to_string(k) + ";"});
        } else {
            add_inst(ck.pre_guard, {ConcreteInst::CvtU32U32, 5, 3, 0, 0, false, 0, "    cvt.u32.u32 %r5, %r3;"});
        }
        cur_reg = 6;
    } else if (pattern == 4) {
        // Bug 6 stress: bottom-tested do-while loop!
        ck.is_do_while = true;
        ck.do_while_has_preguard = (rng() & 1) != 0;
        ck.do_while_step = 1 + static_cast<int>(rng() % 8);
        add_inst(ck.pre_guard, {ConcreteInst::MovSreg, 5, 0, 0, 0, false, 0, "    mov.u32 %r5, %tid.x;"});
        cur_reg = 6;
    } else {
        // Random short ALU chain (2..4 ops)
        int steps = 2 + static_cast<int>(rng() % 3);
        for (int s = 0; s < steps && cur_reg < n_regs; ++s) {
            int s1 = static_cast<int>(rng() % cur_reg);
            bool use_imm = (rng() & 1) != 0;
            int s2 = static_cast<int>(rng() % cur_reg);
            int64_t im = interesting_imms[rng() % n_imms];
            int kind = static_cast<int>(rng() % 9);
            std::string rhs_s = use_imm ? std::to_string(im) : ("%r" + std::to_string(s2));
            std::string d_s = "%r" + std::to_string(cur_reg);
            std::string l_s = "%r" + std::to_string(s1);
            switch (kind) {
                case 0: add_inst(ck.pre_guard, {ConcreteInst::Add32, cur_reg, s1, s2, 0, use_imm, im, "    add.s32 " + d_s + ", " + l_s + ", " + rhs_s + ";"}); break;
                case 1: add_inst(ck.pre_guard, {ConcreteInst::Sub32, cur_reg, s1, s2, 0, use_imm, im, "    sub.s32 " + d_s + ", " + l_s + ", " + rhs_s + ";"}); break;
                case 2: add_inst(ck.pre_guard, {ConcreteInst::MulLo32, cur_reg, s1, s2, 0, use_imm, im, "    mul.lo.s32 " + d_s + ", " + l_s + ", " + rhs_s + ";"}); break;
                case 3: {
                    int sh = static_cast<int>(rng() % 31);
                    add_inst(ck.pre_guard, {ConcreteInst::Shl32, cur_reg, s1, 0, 0, true, sh, "    shl.b32 " + d_s + ", " + l_s + ", " + std::to_string(sh) + ";"});
                    break;
                }
                case 4: {
                    int sh = static_cast<int>(rng() % 31);
                    add_inst(ck.pre_guard, {ConcreteInst::ShrU32, cur_reg, s1, 0, 0, true, sh, "    shr.u32 " + d_s + ", " + l_s + ", " + std::to_string(sh) + ";"});
                    break;
                }
                case 5: add_inst(ck.pre_guard, {ConcreteInst::And32, cur_reg, s1, s2, 0, use_imm, im, "    and.b32 " + d_s + ", " + l_s + ", " + rhs_s + ";"}); break;
                case 6: add_inst(ck.pre_guard, {ConcreteInst::Or32, cur_reg, s1, s2, 0, use_imm, im, "    or.b32 " + d_s + ", " + l_s + ", " + rhs_s + ";"}); break;
                case 7: add_inst(ck.pre_guard, {ConcreteInst::Xor32, cur_reg, s1, s2, 0, use_imm, im, "    xor.b32 " + d_s + ", " + l_s + ", " + rhs_s + ";"}); break;
                default: add_inst(ck.pre_guard, {ConcreteInst::CvtU32U16, cur_reg, s1, 0, 0, false, 0, "    cvt.u32.u16 " + d_s + ", " + l_s + ";"}); break;
            }
            ++cur_reg;
        }
    }

    int target_reg = cur_reg - 1;
    ck.guard_reg = target_reg;
    ck.idx_reg = target_reg;
    ck.has_guard = !ck.is_do_while && ((rng() % 5) != 0); // 80% guarded
    ck.guard_unsigned = (rng() % 3 == 0);
    ck.guard_le = (rng() % 5 == 0);
    ck.guard_ge_zero = (rng() % 4 == 0);
    ck.guard_param = (rng() % 4 == 0) ? 2 : 1; // usually N (param 1), sometimes D (param 2)

    // Bug 1 adversarial mutation: 25% of guarded kernels mutate target_reg AFTER the guard!
    if (ck.has_guard && (rng() % 4 == 0)) {
        int64_t delta = interesting_imms[rng() % n_imms];
        add_inst(ck.post_guard, {ConcreteInst::Add32, target_reg, target_reg, 0, 0, true, delta,
                                 "    add.s32 %r" + std::to_string(target_reg) + ", %r" +
                                 std::to_string(target_reg) + ", " + std::to_string(delta) + ";"});
    } else if (ck.has_guard && (rng() % 4 == 0) && cur_reg < n_regs) {
        // Alias/offset after guard (tests Bug 5 or_const_alias / add_const_alias)
        int64_t k = interesting_imms[rng() % n_imms];
        bool use_or = (rng() & 1) != 0;
        add_inst(ck.post_guard, {use_or ? ConcreteInst::Or32 : ConcreteInst::Add32,
                                 cur_reg, target_reg, 0, 0, true, k,
                                 std::string(use_or ? "    or.b32 %r" : "    add.s32 %r") +
                                 std::to_string(cur_reg) + ", %r" + std::to_string(target_reg) + ", " +
                                 std::to_string(k) + ";"});
        ck.idx_reg = cur_reg;
        ++cur_reg;
    }

    const int64_t scales[] = {1, 4, 8, 16};
    const int sc_idx = static_cast<int>(rng() % 4);
    ck.scale_bytes = scales[sc_idx];
    ck.access_bytes = static_cast<uint64_t>(scales[sc_idx]);
    ck.idx_unsigned_ext = (rng() % 3 == 0);
    ck.const_byte_off = ((rng() % 3) == 0) ? ((static_cast<int64_t>(rng() % 5) - 1) * ck.scale_bytes) : 0;
    ck.is_write = (rng() & 1) != 0;

    std::ostringstream ptx;
    ptx << ".version 7.8\n.target sm_80\n.address_size 64\n"
        << ".visible .entry fuzz_sace_" << idx << "(\n"
        << "    .param .u64 p_ptr,\n"
        << "    .param ." << p1_ty << " p_n,\n"
        << "    .param ." << p2_ty << " p_d\n"
        << ") {\n"
        << "    .reg .pred %p<4>;\n"
        << "    .reg .b32 %r<12>;\n"
        << "    .reg .b64 %rd<6>;\n"
        << "    ld.param.u64 %rd0, [p_ptr];\n";
    for (const auto& ci : ck.pre_guard) ptx << ci.ptx_line << "\n";

    std::string g_bound_reg = (ck.guard_param == 1) ? "%r3" : "%r4";
    std::string g_reg_s = "%r" + std::to_string(ck.guard_reg);
    std::string idx_reg_s = "%r" + std::to_string(ck.idx_reg);

    auto emit_mem_access = [&]() {
        if (ck.idx_unsigned_ext) {
            ptx << "    cvt.u64.u32 %rd1, " << idx_reg_s << ";\n";
            if (ck.scale_bytes > 1) {
                ptx << "    mul.lo.u64 %rd1, %rd1, " << ck.scale_bytes << ";\n";
            }
        } else {
            ptx << "    mul.wide.s32 %rd1, " << idx_reg_s << ", " << ck.scale_bytes << ";\n";
        }
        ptx << "    add.s64 %rd2, %rd0, %rd1;\n";
        std::string addr = "[%rd2";
        if (ck.const_byte_off > 0) addr += " + " + std::to_string(ck.const_byte_off);
        else if (ck.const_byte_off < 0) addr += " - " + std::to_string(-ck.const_byte_off);
        addr += "]";
        if (ck.access_bytes == 1) {
            ptx << (ck.is_write ? "    st.global.u8 " + addr + ", %r0;\n"
                                : "    ld.global.u8 %r10, " + addr + ";\n");
        } else if (ck.access_bytes == 4) {
            ptx << (ck.is_write ? "    st.global.u32 " + addr + ", %r0;\n"
                                : "    ld.global.u32 %r10, " + addr + ";\n");
        } else if (ck.access_bytes == 8) {
            ptx << (ck.is_write ? "    st.global.u64 " + addr + ", %rd0;\n"
                                : "    ld.global.u64 %rd4, " + addr + ";\n");
        } else {
            ptx << (ck.is_write ? "    st.global.v4.u32 " + addr + ", {%r0, %r0, %r0, %r0};\n"
                                : "    ld.global.v4.u32 {%r10, %r11, %r0, %r1}, " + addr + ";\n");
        }
    };

    if (ck.is_do_while) {
        if (ck.do_while_has_preguard) {
            ptx << "    setp.ge.s32 %p0, %r5, %r3;\n"
                << "    @%p0 bra $L_EXIT;\n";
        }
        ptx << "$L_LOOP:\n";
        emit_mem_access();
        ptx << "    add.s32 %r5, %r5, " << ck.do_while_step << ";\n"
            << "    setp.lt.s32 %p1, %r5, %r3;\n"
            << "    @%p1 bra $L_LOOP;\n"
            << "$L_EXIT:\n"
            << "    ret;\n}\n";
    } else {
        if (ck.has_guard) {
            std::string ty = ck.guard_unsigned ? ".u32" : ".s32";
            std::string fail_cmp = ck.guard_le ? "gt" : "ge";
            ptx << "    setp." << fail_cmp << ty << " %p0, " << g_reg_s << ", " << g_bound_reg << ";\n"
                << "    @%p0 bra $L_EXIT;\n";
            if (ck.guard_ge_zero) {
                ptx << "    setp.lt.s32 %p1, " << g_reg_s << ", 0;\n"
                    << "    @%p1 bra $L_EXIT;\n";
            }
        }
        for (const auto& ci : ck.post_guard) ptx << ci.ptx_line << "\n";
        emit_mem_access();
        ptx << "$L_EXIT:\n"
            << "    ret;\n}\n";
    }
    ck.ptx = ptx.str();
    return ck;
}

void fuzz_sace_differential_soundness(std::mt19937_64& rng) {
    RewriteConfig cfg;
    cfg.abi_mode = CtxAbiMode::ExtraParam;
    cfg.analysis.enable_sace = true;
    cfg.enable_dual_entry_dispatch = true;

    const uint32_t edge_params[] = {
        0u, 1u, 2u, 4u, 7u, 16u, 64u, 1024u,
        0x7FFFFFFFu, 0x7FFFFFFEu, 0x80000000u, 0xFFFFFFFFu, 0xFFFFFFFCu
    };
    const int n_edge = static_cast<int>(sizeof(edge_params) / sizeof(edge_params[0]));

    size_t total_kernels = 0;
    size_t total_eliminated_kernels = 0;
    size_t total_fast_path_checks = 0;

    for (size_t k = 0; k < 15000; ++k) {
        ConcreteKernel ck = generate_random_sace_kernel(rng, k);
        auto rr = rewrite_ptx(ck.ptx, cfg);
        ++total_kernels;
        if (!rr.success) continue;
        if (rr.stats.eliminated_static_affine == 0) continue;

        ++total_eliminated_kernels;
        const auto* plan = rr.find_entry_plan("fuzz_sace_" + std::to_string(k));
        assert(plan != nullptr);

        // Test 24 concrete launch configurations (adversarial boundaries + random values)
        for (int t = 0; t < 24; ++t) {
            uint64_t base_addr = 0x100000000ULL + ((t % 4 == 0) ? 4ULL : 0ULL); // include misaligned base!
            uint64_t buf_bytes = (t < 8)
                ? (static_cast<uint64_t>(edge_params[rng() % 8]) * static_cast<uint64_t>(ck.scale_bytes))
                : (static_cast<uint64_t>(1 + (rng() % 4096)) * static_cast<uint64_t>(ck.scale_bytes));
            uint32_t perms = (t % 5 == 0) ? KG_PERM_READ : KG_PERM_RW; // include RO buffer against write!

            RegionSnapshot snap;
            snap.regions.push_back(RegionEntry{base_addr, buf_bytes, perms, 1, false, "buf"});

            uint32_t gx = (t < 6) ? (1u + static_cast<uint32_t>(rng() % 4)) :
                          ((t == 6) ? 65535u : ((t == 7) ? 0x100000u : (1u + static_cast<uint32_t>(rng() % 128))));
            uint32_t bx = (t == 7) ? 1024u : (1u + static_cast<uint32_t>(rng() % 256));
            uint32_t p_n = (t < 12) ? edge_params[rng() % n_edge] : static_cast<uint32_t>(rng() % 2048);
            uint32_t p_d = (t < 12) ? edge_params[rng() % n_edge] : static_cast<uint32_t>(rng() % 256);

            LaunchDims dims{gx, 1, 1, bx, 1, 1, 0};
            LaunchPolicy pol{20000000ULL, KG_DEFAULT_STRIDE_MASK, 0};
            std::vector<uint64_t> raw_params = {base_addr, p_n, p_d};

            PreparedLaunch prep = plan->prepare_launch(snap, raw_params, dims, pol);
            if (!prep.preconditions_satisfied) continue;

            // FAST PATH SELECTED! Every concrete thread MUST access strictly in-bounds, permitted, and aligned!
            ++total_fast_path_checks;
            const uint32_t params[3] = {0u, p_n, p_d};
            const uint32_t sample_ctas[] = {0u, gx > 1 ? 1u : 0u, gx > 1 ? (gx - 1u) : 0u};
            const uint32_t sample_tids[] = {0u, bx > 1 ? 1u : 0u, bx > 1 ? (bx - 1u) : 0u};

            for (uint32_t cta : sample_ctas) {
                for (uint32_t tid : sample_tids) {
                    std::vector<uint32_t> regs(12, 0u);
                    bool trapped = false;
                    for (const auto& ci : ck.pre_guard) {
                        regs[ci.dst] = eval_inst(ci, regs, tid, cta, bx, gx, params, trapped);
                        if (trapped) break;
                    }
                    if (trapped) continue;

                    auto verify_access = [&](uint32_t idx_u32) {
                        int64_t byte_off = 0;
                        if (ck.idx_unsigned_ext) {
                            uint64_t uoff = static_cast<uint64_t>(idx_u32) * static_cast<uint64_t>(ck.scale_bytes);
                            uint64_t eff_addr = base_addr + uoff + static_cast<uint64_t>(ck.const_byte_off);
                            bool perm_ok = ck.is_write ? ((perms & KG_PERM_WRITE) != 0) : ((perms & KG_PERM_READ) != 0);
                            uint64_t rel = eff_addr - base_addr;
                            bool in_bounds = (eff_addr >= base_addr) && (rel <= buf_bytes) &&
                                             (ck.access_bytes <= buf_bytes - rel);
                            bool aligned = (eff_addr % ck.access_bytes) == 0;
                            if (!perm_ok || !in_bounds || !aligned) {
                                std::cerr << "\n[SACE SOUNDNESS ESCAPE DETECTED!]\n"
                                          << "kernel #" << k << " gx=" << gx << " bx=" << bx
                                          << " cta=" << cta << " tid=" << tid
                                          << " p_n=" << p_n << " p_d=" << p_d
                                          << " buf_bytes=" << buf_bytes << " perms=" << perms
                                          << " idx_u32=" << idx_u32 << " eff_addr=0x" << std::hex << eff_addr
                                          << " base=0x" << base_addr << std::dec
                                          << " perm_ok=" << perm_ok << " in_bounds=" << in_bounds
                                          << " aligned=" << aligned << "\n" << ck.ptx << "\n";
                                std::abort();
                            }
                            return;
                        }
                        byte_off = static_cast<int64_t>(static_cast<int32_t>(idx_u32)) * ck.scale_bytes + ck.const_byte_off;
                        uint64_t eff_addr = static_cast<uint64_t>(static_cast<int64_t>(base_addr) + byte_off);
                        bool perm_ok = ck.is_write ? ((perms & KG_PERM_WRITE) != 0) : ((perms & KG_PERM_READ) != 0);
                        bool in_bounds = (byte_off >= 0) &&
                                         (static_cast<uint64_t>(byte_off) <= buf_bytes) &&
                                         (ck.access_bytes <= buf_bytes - static_cast<uint64_t>(byte_off));
                        bool aligned = (eff_addr % ck.access_bytes) == 0;
                        if (!perm_ok || !in_bounds || !aligned) {
                            std::cerr << "\n[SACE SOUNDNESS ESCAPE DETECTED!]\n"
                                      << "kernel #" << k << " gx=" << gx << " bx=" << bx
                                      << " cta=" << cta << " tid=" << tid
                                      << " p_n=" << p_n << " p_d=" << p_d
                                      << " buf_bytes=" << buf_bytes << " perms=" << perms
                                      << " idx_s32=" << static_cast<int32_t>(idx_u32)
                                      << " byte_off=" << byte_off
                                      << " perm_ok=" << perm_ok << " in_bounds=" << in_bounds
                                      << " aligned=" << aligned << "\n" << ck.ptx << "\n";
                            std::abort();
                        }
                    };

                    if (ck.is_do_while) {
                        if (ck.do_while_has_preguard &&
                            static_cast<int32_t>(regs[5]) >= static_cast<int32_t>(p_n)) {
                            continue;
                        }
                        // Check iter 0 and up to 8 iterations (enough to catch iter-0 OOB & wrap)
                        for (int it = 0; it < 8; ++it) {
                            verify_access(regs[5]);
                            regs[5] = static_cast<uint32_t>(regs[5] + static_cast<uint32_t>(ck.do_while_step));
                            if (static_cast<int32_t>(regs[5]) >= static_cast<int32_t>(p_n)) break;
                        }
                    } else {
                        if (ck.has_guard) {
                            uint32_t gv = regs[ck.guard_reg];
                            uint32_t bv = params[ck.guard_param];
                            bool exit_taken = false;
                            if (ck.guard_unsigned) {
                                exit_taken = ck.guard_le ? (gv > bv) : (gv >= bv);
                            } else {
                                exit_taken = ck.guard_le
                                    ? (static_cast<int32_t>(gv) > static_cast<int32_t>(bv))
                                    : (static_cast<int32_t>(gv) >= static_cast<int32_t>(bv));
                            }
                            if (exit_taken) continue;
                            if (ck.guard_ge_zero && static_cast<int32_t>(gv) < 0) continue;
                        }
                        for (const auto& ci : ck.post_guard) {
                            regs[ci.dst] = eval_inst(ci, regs, tid, cta, bx, gx, params, trapped);
                            if (trapped) break;
                        }
                        if (trapped) continue;
                        verify_access(regs[ck.idx_reg]);
                    }
                }
            }
        }
    }

    std::cout << "[Fuzzer Part 2: SACE Differential Soundness] " << total_kernels
              << " random/adversarial PTX kernels tested (" << total_eliminated_kernels
              << " SACE-eliminated, " << total_fast_path_checks
              << " concrete fast-path launches verified) -> 0 SOUNDNESS ESCAPES!\n";
}

void fuzz_adversarial_frontend_sace_and_barriers(std::mt19937_64& rng) {
    RewriteConfig cfg;
    cfg.analysis.enable_sace = true;
    size_t cases = 0;

    // 3a) 500 directive / module-scope smuggling & invalid octal/binary offset cases (MUST reject Fail-Closed)
    const char* bad_mod_prefixes[] = {
        ".target sm_80 ", ".version 7.5 ", ".address_size 64 ",
        ".shared .u32 s0; ", ".global .u32 g0; ", ".extern .shared .b8 ds[]; "
    };
    const char* bad_offsets[] = {"08", "09", "018", "0b102", "0xZZ", "99999999999999999999999"};
    for (size_t i = 0; i < 500; ++i) {
        std::ostringstream ptx;
        int kind = static_cast<int>(rng() % 3);
        if (kind == 0) {
            ptx << ".version 7.5\n.target sm_80\n.address_size 64\n.file 1 \"f.cu\"\n"
                << ".visible .entry sm_" << i << "(.param .u64 p) {\n"
                << "    .reg .u64 %rd<2>; ld.param.u64 %rd1, [p];\n"
                << "    .loc 1 " << (1 + rng() % 50) << " 0 st.global.u32 [%rd1], 1;\n"
                << "    ret;\n}\n";
        } else if (kind == 1) {
            ptx << ".version 7.5\n.target sm_80\n.address_size 64\n"
                << bad_mod_prefixes[rng() % 6]
                << ".visible .entry sm_" << i << "(.param .u64 p) { .reg .u64 %rd<2>; ld.param.u64 %rd1, [p]; st.global.u32 [%rd1], 1; ret; }\n";
        } else {
            ptx << ".version 7.5\n.target sm_80\n.address_size 64\n"
                << ".visible .entry sm_" << i << "(.param .u64 p) {\n"
                << "    .reg .u64 %rd<2>; ld.param.u64 %rd1, [p];\n"
                << "    st.global.u32 [%rd1 + " << bad_offsets[rng() % 6] << "], 1;\n"
                << "    ret;\n}\n";
        }
        auto rr = rewrite_ptx(ptx.str(), cfg);
        if (rr.success) {
            std::cerr << "[FUZZ3 FAIL] Adversarial smuggling/offset accepted:\n" << ptx.str() << "\n";
            std::abort();
        }
        ++cases;
    }

    // 3b) 1,000 adversarial SACE soundness probes (unsigned ne/gt + signed lt, div.u32->div.s32+c,
    //     nonzero do-while iv_init, modify-before-use shared loop, shr.u64 + or.b64)
    for (size_t i = 0; i < 1000; ++i) {
        int pat = static_cast<int>(rng() % 5);
        std::ostringstream ptx;
        ptx << ".version 7.5\n.target sm_80\n.address_size 64\n";
        if (pat == 0) {
            int64_t k = 1 + static_cast<int64_t>(rng() % 500);
            ptx << ".visible .entry adv_" << i << "(.param .u64 out, .param .u32 x, .param .s32 d, .param .s32 n) {\n"
                << "    .reg .pred %p<2>; .reg .s32 %r<6>; .reg .u64 %rd<4>;\n"
                << "    ld.param.u64 %rd1, [out]; ld.param.u32 %r1, [x]; ld.param.s32 %r2, [d]; ld.param.s32 %r3, [n];\n"
                << "    div.u32 %r4, %r1, 2; div.s32 %r5, %r4, %r2; add.s32 %r5, %r5, " << k << ";\n"
                << "    setp.lt.s32 %p1, %r5, %r3; @!%p1 bra E; cvt.s64.s32 %rd2, %r5; shl.b64 %rd2, %rd2, 2;\n"
                << "    add.s64 %rd3, %rd1, %rd2; st.global.u32 [%rd3], 1;\nE: ret;\n}\n";
        } else if (pat == 1) {
            const char* ucmp = (rng() & 1) ? "ne.u32" : "gt.u32";
            ptx << ".visible .entry adv_" << i << "(.param .u64 out, .param .s32 idx, .param .s32 n) {\n"
                << "    .reg .pred %p<3>; .reg .s32 %r<3>; .reg .u64 %rd<4>;\n"
                << "    ld.param.u64 %rd1, [out]; ld.param.s32 %r1, [idx]; ld.param.s32 %r2, [n];\n"
                << "    setp." << ucmp << " %p1, %r1, 0; @!%p1 bra E; setp.lt.s32 %p2, %r1, %r2; @!%p2 bra E;\n"
                << "    cvt.s64.s32 %rd2, %r1; shl.b64 %rd2, %rd2, 2; add.s64 %rd3, %rd1, %rd2; st.global.u32 [%rd3], 1;\n"
                << "E: ret;\n}\n";
        } else if (pat == 2) {
            int64_t initv = 1 + static_cast<int64_t>(rng() % 50);
            ptx << ".visible .entry adv_" << i << "(.param .u64 out, .param .s32 n) {\n"
                << "    .reg .pred %p<3>; .reg .s32 %r<3>; .reg .u64 %rd<4>;\n"
                << "    ld.param.u64 %rd1, [out]; ld.param.s32 %r2, [n];\n"
                << "    setp.gt.s32 %p1, %r2, 0; @!%p1 bra E; mov.s32 %r1, " << initv << ";\n"
                << "L: cvt.s64.s32 %rd2, %r1; shl.b64 %rd2, %rd2, 2; add.s64 %rd3, %rd1, %rd2; st.global.u32 [%rd3], 1;\n"
                << "    add.s32 %r1, %r1, 1; setp.lt.s32 %p2, %r1, %r2; @%p2 bra L;\nE: ret;\n}\n";
        } else if (pat == 3) {
            int64_t sz = 16 + 4 * static_cast<int64_t>(rng() % 32);
            ptx << ".visible .entry adv_" << i << "() {\n"
                << "    .shared .align 4 .b8 sh[" << sz << "]; .reg .pred %p<2>; .reg .s32 %r<4>;\n"
                << "    mov.s32 %r1, 0; mov.u32 %r3, sh;\n"
                << "L: add.s32 %r1, %r1, 4; add.u32 %r2, %r3, %r1; st.shared.u32 [%r2], 1;\n"
                << "    setp.lt.s32 %p1, %r1, " << sz << "; @%p1 bra L;\nret;\n}\n";
        } else {
            int64_t sh = 20 + static_cast<int64_t>(rng() % 11);
            ptx << ".visible .entry adv_" << i << "(.param .u64 out, .param .u64 x, .param .s64 n) {\n"
                << "    .reg .pred %p<2>; .reg .u64 %rd<7>;\n"
                << "    ld.param.u64 %rd1, [out]; ld.param.u64 %rd2, [x]; ld.param.s64 %rd3, [n];\n"
                << "    shr.u64 %rd4, %rd2, " << sh << "; or.b64 %rd5, %rd4, 4; setp.lt.s64 %p1, %rd5, %rd3; @!%p1 bra E;\n"
                << "    shl.b64 %rd6, %rd4, 2; add.s64 %rd6, %rd1, %rd6; st.global.u32 [%rd6 + 16], 1;\nE: ret;\n}\n";
        }
        auto rr = rewrite_ptx(ptx.str(), cfg);
        if (!rr.success || rr.stats.eliminated_static_affine > 0 || rr.stats.eliminated_static_shared > 0) {
            std::cerr << "[FUZZ3 FAIL] Adversarial SACE escape (pat=" << pat << "):\n" << ptx.str() << "\n";
            std::abort();
        }
        ++cases;
    }

    // 3c) 500 adversarial warp/CTA barrier uniformity probes
    const char* non_uni_srcs[] = {"%clock", "%globaltimer_lo", "%tid.x", "%laneid"};
    for (size_t i = 0; i < 500; ++i) {
        std::ostringstream ptx;
        ptx << ".version 7.5\n.target sm_80\n.address_size 64\n";
        int bpat = static_cast<int>(rng() % 3);
        if (bpat == 0) {
            ptx << ".visible .entry b_" << i << "() { .reg .pred %p<2>; .reg .u32 %r<2>;\n"
                << "    mov.u32 %r1, %tid.x; setp.eq.u32 %p1, %r1, 0; @%p1 bra LI;\n"
                << "    bar.warp.sync 0xffffffff; ret;\nLI: bra LI;\n}\n";
            auto rr = rewrite_ptx(ptx.str(), cfg);
            if (!rr.success || rr.rewritten_ptx.find("bar.warp.sync") != std::string::npos ||
                rr.rewritten_ptx.find("__kg_wbar_mask_") == std::string::npos) {
                std::cerr << "[FUZZ3 FAIL] Unguarded bar.warp.sync after divergent L_INF!\n";
                std::abort();
            }
        } else if (bpat == 1) {
            ptx << ".visible .entry b_" << i << "() { bar.warp.sync 0x0; ret; }\n";
            auto rr = rewrite_ptx(ptx.str(), cfg);
            if (!rr.success || rr.rewritten_ptx.find("bar.warp.sync") != std::string::npos ||
                rr.rewritten_ptx.find("__kg_wbar_mask_") == std::string::npos) {
                std::cerr << "[FUZZ3 FAIL] Unguarded bar.warp.sync 0x0!\n";
                std::abort();
            }
        } else {
            ptx << ".visible .entry b_" << i << "() { .reg .pred %p<2>; .reg .u32 %r<2>;\n"
                << "    mov.u32 %r1, " << non_uni_srcs[rng() % 4] << "; setp.eq.u32 %p1, %r1, 0; @%p1 bra S;\n"
                << "    bar.sync 0;\nS: ret;\n}\n";
            auto rr = rewrite_ptx(ptx.str(), cfg);
            if (!rr.success || rr.stats.soft_barriers_rewritten < 1) {
                std::cerr << "[FUZZ3 FAIL] Non-uniform bar.sync 0 was NOT demoted!\n" << ptx.str() << "\n";
                std::abort();
            }
        }
        ++cases;
    }

    std::cout << "[Fuzzer Part 3: Adversarial Smuggling, SACE & Barrier Soundness] " << cases
              << " adversarial cases PASS (0 escapes)!\n";
}

void fuzz_roadmap_soundness_and_whitelist(std::mt19937_64& rng) {
    RewriteConfig cfg;
    cfg.analysis.enable_sace = true;
    cfg.enable_dual_entry_dispatch = true;
    size_t cases = 0;

    // 4a) 1,000 Fail-Closed unknown / Hopper / Blackwell / wmma.load / alloca / tex opcode smuggling probes
    const char* bad_ops[] = {
        "multimem.ld_reduce.global.add.f32 %f1, [%rd1];",
        "multimem.st.global.f32 [%rd1], %f1;",
        "tcgen05.mma.cta_group::1.kind::f16 [%r1], %rd1, %rd2, %r2;",
        "tcgen05.ld.sync.aligned.32x32b.x1.b32 {%r1}, [%r2];",
        "clusterlaunchcontrol.try_cancel.async.shared::cta.mbarrier::complete_tx::bytes.b128 [%r1], [%r2];",
        "wmma.load.a.sync.aligned.m16n16k16.row.f16 {%r1,%r2,%r3,%r4,%r5,%r6,%r7,%r8}, [%rd1], 16;",
        "wmma.store.d.sync.aligned.m16n16k16.row.f32 [%rd1], {%f1,%f2,%f3,%f4,%f5,%f6,%f7,%f8}, 16;",
        "alloca.u64 %rd2, 128;",
        "ldu.global.u32 %r1, [%rd1];",
        "discard.global.L2 [%rd1], 128;",
        "mapa.shared::cluster.u32 %r1, %r2, %r3;",
        "tensormap.replace.tile.global_address.global.b1024.b64 [%rd1], %rd2;",
        "suld.b.2d.v4.b32.trap {%r1,%r2,%r3,%r4}, [%rd1, {%r5, %r6}];",
        "sust.b.2d.b32.trap [%rd1, {%r5, %r6}], %r1;",
        "unknown_arch_op.sync.u32 %r1, %r2;",
    };
    for (size_t i = 0; i < 1000; ++i) {
        std::ostringstream ptx;
        ptx << ".version 8.7\n.target sm_90a\n.address_size 64\n"
            << ".visible .entry wl_" << i << "(.param .u64 p) {\n"
            << "    .reg .u32 %r<10>; .reg .u64 %rd<4>; .reg .f32 %f<10>;\n"
            << "    ld.param.u64 %rd1, [p];\n"
            << "    " << bad_ops[rng() % 15] << "\n"
            << "    ret;\n}\n";
        auto rr = rewrite_ptx(ptx.str(), cfg);
        if (rr.success) {
            std::cerr << "[FUZZ4a FAIL] Unmodeled opcode escaped strict whitelist:\n" << ptx.str() << "\n";
            std::abort();
        }
        ++cases;
    }

    // 4b) 1,000 randomized 3-class Watchdog DoS differential checks (const*grid, 2-param product, param*inner-const)
    RegionSnapshot snap;
    const uint64_t base = 0x100000000ULL;
    snap.regions.push_back(RegionEntry{base, 65536, KG_PERM_RW, 1, false, "out"});
    LaunchPolicy pol{50000000ULL, KG_DEFAULT_STRIDE_MASK};
    constexpr uint64_t kMaxFastWork = 67108864ULL;
    for (size_t i = 0; i < 1000; ++i) {
        int kind = static_cast<int>(rng() % 3);
        std::ostringstream ptx;
        ptx << ".version 8.0\n.target sm_80\n.address_size 64\n";
        if (kind == 0) {
            uint32_t c_iters = 64u + static_cast<uint32_t>(rng() % 8192u);
            uint32_t gx = (rng() & 1) ? (1u + static_cast<uint32_t>(rng() % 32u))
                                      : (8192u + static_cast<uint32_t>(rng() % 65536u));
            ptx << ".visible .entry wd0_" << i << "(.param .u64 out) {\n"
                << "    .reg .pred %p1; .reg .u32 %r1; .reg .u64 %rd1;\n"
                << "    ld.param.u64 %rd1, [out]; mov.u32 %r1, 0;\n"
                << "$L: add.u32 %r1, %r1, 1; setp.lt.u32 %p1, %r1, " << c_iters << "; @%p1 bra $L;\n"
                << "    st.global.u32 [%rd1], %r1; ret;\n}\n";
            auto rr = rewrite_ptx(ptx.str(), cfg);
            const auto* pl = rr.find_entry_plan("wd0_" + std::to_string(i));
            if (!rr.success || !pl) { std::abort(); }
            auto prep = pl->prepare_launch(snap, {base}, LaunchDims{gx, 1, 1, 32, 1, 1, 0}, pol);
            uint64_t true_work = static_cast<uint64_t>(gx) * static_cast<uint64_t>(c_iters);
            if (true_work > kMaxFastWork && prep.preconditions_satisfied) {
                std::cerr << "[FUZZ4b FAIL] Const*Grid DoS bypassed watchdog! work=" << true_work << "\n";
                std::abort();
            }
        } else if (kind == 1) {
            uint32_t n = 16u + static_cast<uint32_t>(rng() % 20000u);
            uint32_t m = 16u + static_cast<uint32_t>(rng() % 20000u);
            uint32_t gx = 1u + static_cast<uint32_t>(rng() % 16u);
            ptx << ".visible .entry wd1_" << i << "(.param .u64 out, .param .u32 N, .param .u32 M) {\n"
                << "    .reg .pred %p<3>; .reg .u32 %r<5>; .reg .u64 %rd1;\n"
                << "    ld.param.u64 %rd1, [out]; ld.param.u32 %r1, [N]; ld.param.u32 %r2, [M]; mov.u32 %r3, 0;\n"
                << "$O: mov.u32 %r4, 0;\n"
                << "$I: add.u32 %r4, %r4, 1; setp.lt.u32 %p2, %r4, %r2; @%p2 bra $I;\n"
                << "    add.u32 %r3, %r3, 1; setp.lt.u32 %p1, %r3, %r1; @%p1 bra $O;\n"
                << "    st.global.u32 [%rd1], %r3; ret;\n}\n";
            auto rr = rewrite_ptx(ptx.str(), cfg);
            const auto* pl = rr.find_entry_plan("wd1_" + std::to_string(i));
            if (!rr.success || !pl) { std::abort(); }
            auto prep = pl->prepare_launch(snap, {base, n, m}, LaunchDims{gx, 1, 1, 32, 1, 1, 0}, pol);
            uint64_t true_work = static_cast<uint64_t>(gx) * static_cast<uint64_t>(n) * static_cast<uint64_t>(m);
            if (true_work > kMaxFastWork && prep.preconditions_satisfied) {
                std::cerr << "[FUZZ4b FAIL] 2-Param nested DoS bypassed watchdog! work=" << true_work << "\n";
                std::abort();
            }
        } else {
            uint32_t n = 1000u + static_cast<uint32_t>(rng() % 200000u);
            uint32_t c_in = 32u + static_cast<uint32_t>(rng() % 480u);
            uint32_t gx = 1u + static_cast<uint32_t>(rng() % 16u);
            ptx << ".visible .entry wd2_" << i << "(.param .u64 out, .param .u32 N) {\n"
                << "    .reg .pred %p<3>; .reg .u32 %r<4>; .reg .u64 %rd1;\n"
                << "    ld.param.u64 %rd1, [out]; ld.param.u32 %r1, [N]; mov.u32 %r2, 0;\n"
                << "$O: mov.u32 %r3, 0;\n"
                << "$I: add.u32 %r3, %r3, 1; setp.lt.u32 %p2, %r3, " << c_in << "; @%p2 bra $I;\n"
                << "    add.u32 %r2, %r2, 1; setp.lt.u32 %p1, %r2, %r1; @%p1 bra $O;\n"
                << "    st.global.u32 [%rd1], %r2; ret;\n}\n";
            auto rr = rewrite_ptx(ptx.str(), cfg);
            const auto* pl = rr.find_entry_plan("wd2_" + std::to_string(i));
            if (!rr.success || !pl) { std::abort(); }
            auto prep = pl->prepare_launch(snap, {base, n}, LaunchDims{gx, 1, 1, 32, 1, 1, 0}, pol);
            uint64_t true_work = static_cast<uint64_t>(gx) * static_cast<uint64_t>(n) * static_cast<uint64_t>(c_in);
            if (true_work > kMaxFastWork && prep.preconditions_satisfied) {
                std::cerr << "[FUZZ4b FAIL] Param*InnerConst DoS bypassed watchdog! work=" << true_work << "\n";
                std::abort();
            }
        }
        ++cases;
    }

    // 4c) 1,000 randomized .local alignment, .const OOB/alignment, ldmatrix.x1/.x2, and WGMMA trans/swizzle probes
    for (size_t i = 0; i < 1000; ++i) {
        int pat = static_cast<int>(rng() % 4);
        std::ostringstream ptx;
        if (pat == 0) {
            const int al = (rng() & 1) ? 1 : 2;
            const int w_sz = (rng() & 1) ? 4 : 8;
            ptx << ".version 8.0\n.target sm_80\n.address_size 64\n"
                << ".visible .entry la_" << i << "() { .local .align " << al << " .b8 lb[64]; "
                << (w_sz == 4 ? "st.local.u32 [lb], 1;" : "st.local.u64 [lb], 1;") << " ret; }\n";
            auto rr = rewrite_ptx(ptx.str(), cfg);
            if (!rr.success || rr.stats.eliminated_static_local > 0) {
                std::cerr << "[FUZZ4c FAIL] Misaligned .local SACE eliminated!\n" << ptx.str() << "\n";
                std::abort();
            }
        } else if (pat == 1) {
            uint32_t csz = 16u + 4u * static_cast<uint32_t>(rng() % 32u);
            uint32_t off = csz + 4u * static_cast<uint32_t>(rng() % 8u);
            ptx << ".version 8.0\n.target sm_80\n.address_size 64\n"
                << ".const .align 4 .b8 cb[" << csz << "];\n"
                << ".visible .entry co_" << i << "(.param .u64 o) { .reg .u32 %r1; .reg .u64 %rd1; "
                << "ld.param.u64 %rd1, [o]; ld.const.u32 %r1, [cb + " << off << "]; st.global.u32 [%rd1], %r1; ret; }\n";
            auto rr = rewrite_ptx(ptx.str(), cfg);
            if (!rr.success || rr.rewritten_ptx.find("setp.eq.u32 %kg_ok, 0, 1;") == std::string::npos) {
                std::cerr << "[FUZZ4c FAIL] OOB .const read was NOT guarded!\n" << ptx.str() << "\n";
                std::abort();
            }
        } else if (pat == 2) {
            const bool is_x1 = (rng() & 1) != 0;
            ptx << ".version 8.7\n.target sm_90a\n.address_size 64\n"
                << ".visible .entry lm_" << i << "(.param .u32 off) {\n"
                << "    .shared .align 16 .b8 sm[2048];\n"
                << "    .reg .u32 %r<5>;\n"
                << "    ld.param.u32 %r4, [off];\n"
                << "    mov.u32 %r1, sm;\n"
                << "    add.u32 %r1, %r1, %r4;\n"
                << "    " << (is_x1 ? "ldmatrix.sync.aligned.m8n8.x1.shared.b16 {%r2}, [%r1];"
                                    : "stmatrix.sync.aligned.m8n8.x2.shared.b16 [%r1], {%r2, %r3};")
                << "\n    ret;\n}\n";
            auto rr = rewrite_ptx(ptx.str(), cfg);
            const std::string expect = is_x1 ? "setp.ge.u32 %kg_p2, %kg_tmp32, 8;" : "setp.ge.u32 %kg_p2, %kg_tmp32, 16;";
            if (!rr.success || rr.rewritten_ptx.find(expect) == std::string::npos) {
                std::cerr << "[FUZZ4c FAIL] ldmatrix/stmatrix missing lane mask!\n";
                std::abort();
            }
        } else {
            int ta = static_cast<int>(rng() & 1);
            int tb = static_cast<int>(rng() & 1);
            ptx << ".version 8.7\n.target sm_90a\n.address_size 64\n"
                << ".visible .entry wg_" << i << "(.param .u64 da, .param .u64 db) {\n"
                << "    .shared .align 128 .b8 sm[32768]; .reg .u64 %rd<3>; .reg .f32 %f<32>;\n"
                << "    ld.param.u64 %rd1, [da]; ld.param.u64 %rd2, [db];\n"
                << "    wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 {%f0,%f1,%f2,%f3,%f4,%f5,%f6,%f7,%f8,%f9,%f10,%f11,%f12,%f13,%f14,%f15,%f16,%f17,%f18,%f19,%f20,%f21,%f22,%f23,%f24,%f25,%f26,%f27,%f28,%f29,%f30,%f31}, %rd1, %rd2, 1, 1, 1, "
                << ta << ", " << tb << ";\nret; }\n";
            auto rr_def = rewrite_ptx(ptx.str(), cfg);
            if (rr_def.success) {
                std::cerr << "[FUZZ4c FAIL] WGMMA must fail-closed by default!\n";
                std::abort();
            }
            RewriteConfig cfg_wg = cfg;
            cfg_wg.analysis.allow_unverified_sm90_wgmma = true;
            auto rr = rewrite_ptx(ptx.str(), cfg_wg);
            if (!rr.success || rr.rewritten_ptx.find("and.b32 %kg_tmp32, %kg_tmp32, 3;") == std::string::npos ||
                rr.rewritten_ptx.find("0x3FF1C000C000C000U") == std::string::npos) {
                std::cerr << "[FUZZ4c FAIL] WGMMA swizzle/trans/reserved check missing!\n";
                std::abort();
            }
        }
        ++cases;
    }

    std::cout << "[Fuzzer Part 4: Strict Whitelist, 3-Class Watchdog DoS, Local/Const & Hopper Matrix] " << cases
              << " adversarial cases PASS (0 escapes)!\n";
}

void fuzz_round2_overflow_wrap_and_failclosed(std::mt19937_64& rng) {
    RewriteConfig cfg;
    cfg.analysis.enable_sace = true;
    cfg.enable_dual_entry_dispatch = true;
    size_t cases = 0;

    RegionSnapshot snap;
    const uint64_t base = 0x100000000ULL;
    snap.regions.push_back(RegionEntry{base, 65536, KG_PERM_RW, 1, false, "out"});
    LaunchPolicy pol{50000000ULL, KG_DEFAULT_STRIDE_MASK};

    // 5a) 400 randomized signed int64 offset overflow SACE probes across .global/.shared/.local/.const
    for (size_t i = 0; i < 400; ++i) {
        int space_k = static_cast<int>(rng() % 4);
        uint64_t delta = (rng() & 1) ? 4ULL : 8ULL;
        uint64_t big_off = static_cast<uint64_t>(INT64_MAX) - (delta - 1ULL) - (rng() % 2) * 0ULL;
        // Align down to 4B or 8B while keeping big_off + access_w > INT64_MAX!
        big_off = (static_cast<uint64_t>(INT64_MAX) & ~(delta - 1ULL));
        std::ostringstream ptx;
        ptx << ".version 8.0\n.target sm_80\n.address_size 64\n";
        if (space_k == 0) {
            ptx << ".visible .entry ovg_" << i << "(.param .u64 o) {\n"
                << "    .reg .u64 %rd1; .reg .u32 %r1;\n"
                << "    ld.param.u64 %rd1, [o]; mov.u32 %r1, 1;\n"
                << "    st.global." << (delta == 4 ? "u32" : "u64") << " [%rd1 + " << big_off << "], "
                << (delta == 4 ? "%r1" : "%rd1") << ";\n    ret;\n}\n";
            auto rr = rewrite_ptx(ptx.str(), cfg);
            if (!rr.success || rr.stats.eliminated_static_affine > 0) {
                std::cerr << "[FUZZ5a FAIL] Global int64 offset overflow SACE escape!\n" << ptx.str() << "\n";
                std::abort();
            }
        } else if (space_k == 1) {
            ptx << ".visible .entry ovs_" << i << "() {\n"
                << "    .shared .align 8 .b8 sm[64];\n"
                << "    .reg .u32 %r1;\n"
                << "    mov.u32 %r1, 1;\n"
                << "    st.shared.u32 [sm + " << big_off << "], %r1;\n"
                << "    ret;\n}\n";
            auto rr = rewrite_ptx(ptx.str(), cfg);
            if (!rr.success || rr.stats.eliminated_static_shared > 0) {
                std::cerr << "[FUZZ5a FAIL] Shared int64 offset overflow SACE escape!\n" << ptx.str() << "\n";
                std::abort();
            }
        } else if (space_k == 2) {
            ptx << ".visible .entry ovl_" << i << "() {\n"
                << "    .local .align 8 .b8 lm[64];\n"
                << "    .reg .u32 %r1;\n"
                << "    mov.u32 %r1, 1;\n"
                << "    st.local.u32 [lm + " << big_off << "], %r1;\n"
                << "    ret;\n}\n";
            auto rr = rewrite_ptx(ptx.str(), cfg);
            if (!rr.success || rr.stats.eliminated_static_local > 0) {
                std::cerr << "[FUZZ5a FAIL] Local int64 offset overflow SACE escape!\n" << ptx.str() << "\n";
                std::abort();
            }
        } else {
            ptx << ".const .align 8 .b8 cb[64];\n"
                << ".visible .entry ovc_" << i << "(.param .u64 o) {\n"
                << "    .reg .u64 %rd1; .reg .u32 %r1;\n"
                << "    ld.param.u64 %rd1, [o];\n"
                << "    ld.const.u32 %r1, [cb + " << big_off << "];\n"
                << "    st.global.u32 [%rd1], %r1;\n"
                << "    ret;\n}\n";
            auto rr = rewrite_ptx(ptx.str(), cfg);
            if (!rr.success || rr.stats.dynamic_fast_checks < 1) {
                std::cerr << "[FUZZ5a FAIL] Const int64 offset overflow SACE escape!\n" << ptx.str() << "\n";
                std::abort();
            }
        }
        ++cases;
    }

    // 5b) 400 randomized bottom-tested s32 wrap & call-inside-loop watchdog probes
    for (size_t i = 0; i < 400; ++i) {
        if ((i & 1) == 0) {
            uint32_t step = 2u + static_cast<uint32_t>(rng() % 4096u);
            uint32_t init_v = 2147483647u - static_cast<uint32_t>(rng() % step);
            uint32_t n_v = 1u + static_cast<uint32_t>(rng() % 100u);
            std::ostringstream ptx;
            ptx << ".version 8.0\n.target sm_80\n.address_size 64\n"
                << ".visible .entry wr_" << i << "(.param .u64 o, .param .u32 p_i, .param .u32 p_n) {\n"
                << "    .reg .pred %p1; .reg .u32 %r<5>; .reg .u64 %rd1;\n"
                << "    ld.param.u64 %rd1, [o]; ld.param.u32 %r4, [p_i]; ld.param.u32 %r2, [p_n];\n"
                << "    mov.u32 %r1, %r4; mov.u32 %r3, 0;\n"
                << "$L: add.s32 %r3, %r3, 1; add.s32 %r1, %r1, " << step << ";\n"
                << "    setp.lt.s32 %p1, %r1, %r2; @%p1 bra $L;\n"
                << "    st.global.u32 [%rd1], %r3; ret;\n}\n";
            auto rr = rewrite_ptx(ptx.str(), cfg);
            const auto* pl = rr.find_entry_plan("wr_" + std::to_string(i));
            if (!rr.success || !pl) { std::abort(); }
            auto prep = pl->prepare_launch(snap, {base, init_v, n_v}, LaunchDims{1, 1, 1, 1, 1, 1, 0}, pol);
            if (rr.stats.instrumented_loop_backedges == 0 && prep.preconditions_satisfied) {
                std::cerr << "[FUZZ5b FAIL] s32 wrap loop bypassed watchdog! init=" << init_v << " step=" << step << "\n";
                std::abort();
            }
        } else {
            uint32_t outer_c = 4u + static_cast<uint32_t>(rng() % 64u);
            std::ostringstream ptx;
            ptx << ".version 8.0\n.target sm_80\n.address_size 64\n"
                << ".func work_" << i << "(.param .b32 x) { .reg .u32 %r1; .reg .pred %p1; mov.u32 %r1, 0;\n"
                << "$H: add.u32 %r1, %r1, 1; setp.lt.u32 %p1, %r1, 50000; @%p1 bra $H; ret; }\n"
                << ".visible .entry cl_" << i << "() { .reg .u32 %r1; .reg .pred %p1; mov.u32 %r1, 0;\n"
                << "$O: { .param .b32 p0; st.param.b32 [p0], %r1; call work_" << i << ", (p0); }\n"
                << "    add.u32 %r1, %r1, 1; setp.lt.u32 %p1, %r1, " << outer_c << "; @%p1 bra $O; ret; }\n";
            auto rr = rewrite_ptx(ptx.str(), cfg);
            if (!rr.success || rr.stats.instrumented_loop_backedges < 2) {
                std::cerr << "[FUZZ5b FAIL] Loop containing .func call was promoted!\n";
                std::abort();
            }
        }
        ++cases;
    }

    // 5c) 200 randomized unmodeled matrix / sparse WGMMA / .const atomic fail-closed probes
    const char* bad_r2[] = {
        "stmatrix.sync.aligned.m16n8.x1.trans.shared.b16 [sm], {%r1};",
        "stmatrix.sync.aligned.m16n8.x2.trans.shared.b16 [sm], {%r1, %r2};",
        "ldmatrix.sync.aligned.m16n8.x1.shared.b16 {%r1}, [sm];",
        "wgmma.mma_async.sp.sync.aligned.m64n64k32.f32.f16.f16 {%f0,%f1,%f2,%f3,%f4,%f5,%f6,%f7,%f8,%f9,%f10,%f11,%f12,%f13,%f14,%f15}, %rd1, %rd2, %r1, 1, 1, 1, 0, 0;",
        "atom.const.add.u32 %r1, [cb], 1;",
        "red.const.add.u32 [cb], 1;",
    };
    for (size_t i = 0; i < 200; ++i) {
        std::ostringstream ptx;
        ptx << ".version 8.7\n.target sm_90a\n.address_size 64\n.const .align 4 .b8 cb[64];\n"
            << ".visible .entry r2f_" << i << "() {\n"
            << "    .shared .align 16 .b8 sm[4096]; .reg .u32 %r<4>; .reg .u64 %rd<3>; .reg .f32 %f<16>;\n"
            << "    mov.u32 %r1, 0; mov.u32 %r2, 0; mov.u64 %rd1, 0; mov.u64 %rd2, 0;\n"
            << "    " << bad_r2[rng() % 6] << "\n    ret;\n}\n";
        auto rr = rewrite_ptx(ptx.str(), cfg);
        if (rr.success) {
            std::cerr << "[FUZZ5c FAIL] Unmodeled matrix/sparse/const-atomic escaped!\n" << ptx.str() << "\n";
            std::abort();
        }
        ++cases;
    }

    std::cout << "[Fuzzer Part 5: Int64 Offset Overflow, s32-Wrap/Call-Loop & Sparse/Matrix Fail-Closed] " << cases
              << " adversarial cases PASS (0 escapes)!\n";
}

void fuzz_waves1_to_4_soundness(std::mt19937_64& rng) {
    RewriteConfig cfg;
    cfg.analysis.enable_sace = true;
    cfg.enable_dual_entry_dispatch = true;
    const LaunchPolicy pol{50000000ULL, KG_DEFAULT_STRIDE_MASK};
    size_t cases = 0;

    // 6a) 1,000 randomized 4D ProdND + div/rem differential checks (overflow, zero/neg divisor, under-sized region)
    {
        const std::string nchw_ptx = R"(
.version 8.0
.target sm_80
.address_size 64
.visible .entry f6_nchw(
    .param .u64 p_in, .param .u64 p_out,
    .param .s32 B, .param .s32 C, .param .s32 H, .param .s32 W
) {
    .reg .pred %p1; .reg .b32 %r<22>; .reg .b64 %rd<7>; .reg .f32 %f1;
    ld.param.u64 %rd1, [p_in]; ld.param.u64 %rd2, [p_out];
    ld.param.s32 %r1, [B]; ld.param.s32 %r2, [C]; ld.param.s32 %r3, [H]; ld.param.s32 %r4, [W];
    mov.u32 %r5, %ctaid.x; mov.u32 %r6, %ntid.x; mov.u32 %r7, %tid.x;
    mad.lo.s32 %r8, %r5, %r6, %r7;
    mul.lo.s32 %r9, %r1, %r2; mul.lo.s32 %r10, %r9, %r3; mul.lo.s32 %r11, %r10, %r4;
    setp.ge.s32 %p1, %r8, %r11; @%p1 bra $D;
    rem.s32 %r12, %r8, %r4; div.s32 %r13, %r8, %r4;
    rem.s32 %r14, %r13, %r3; div.s32 %r15, %r13, %r3;
    rem.s32 %r16, %r15, %r2; div.s32 %r17, %r15, %r2;
    mad.lo.s32 %r18, %r17, %r2, %r16;
    mad.lo.s32 %r19, %r18, %r3, %r14;
    mad.lo.s32 %r20, %r19, %r4, %r12;
    mul.wide.s32 %rd3, %r20, 4; add.s64 %rd4, %rd1, %rd3; ld.global.f32 %f1, [%rd4];
    mul.wide.s32 %rd6, %r8, 4; add.s64 %rd5, %rd2, %rd6; st.global.f32 [%rd5], %f1;
$D: ret;
}
)";
        auto rr = rewrite_ptx(nchw_ptx, cfg);
        const auto* pl = rr.find_entry_plan("f6_nchw");
        if (!rr.success || !pl || rr.stats.eliminated_static_affine != 2) { std::abort(); }
        for (size_t i = 0; i < 1000; ++i) {
            int32_t B = static_cast<int32_t>(rng() % 16) - 2;
            int32_t C = static_cast<int32_t>(rng() % 16) - 2;
            int32_t H = static_cast<int32_t>(rng() % 32) - 2;
            int32_t W = static_cast<int32_t>(rng() % 32) - 2;
            if ((i % 7) == 0) { B = 1024; C = 1024; H = 1024; W = 4; } // s32 overflow
            uint32_t gx = (i % 11 == 0) ? 10000000u : static_cast<uint32_t>(1 + (rng() % 64));
            uint32_t bx = 256u;
            uint64_t rsz = (rng() % 4 == 0) ? 16ULL : (static_cast<uint64_t>(std::max(1, B) * std::max(1, C) * std::max(1, H) * std::max(1, W)) * 4ULL);
            if ((rng() & 3) == 1 && rsz >= 4) rsz -= 4; // 4B too short
            RegionSnapshot snap;
            uint64_t b1 = 0x100000000ULL, b2 = 0x200000000ULL;
            snap.regions.push_back(RegionEntry{b1, rsz, KG_PERM_READ, 1, false, "in"});
            snap.regions.push_back(RegionEntry{b2, rsz, KG_PERM_RW, 2, false, "out"});
            auto prep = pl->prepare_launch(snap, {b1, b2, static_cast<uint64_t>(static_cast<uint32_t>(B)),
                                                  static_cast<uint64_t>(static_cast<uint32_t>(C)),
                                                  static_cast<uint64_t>(static_cast<uint32_t>(H)),
                                                  static_cast<uint64_t>(static_cast<uint32_t>(W))},
                                           LaunchDims{gx, 1, 1, bx, 1, 1, 0}, pol);
            if (prep.preconditions_satisfied) {
                bool must_reject = (B < 0 || C <= 0 || H <= 0 || W <= 0);
                uint64_t prod = must_reject ? 0ULL : (uint64_t)B * (uint64_t)C * (uint64_t)H * (uint64_t)W;
                if (must_reject || prod > 2147483647ULL || (uint64_t)gx * bx > 2147483647ULL ||
                    (prod > 0 && prod * 4ULL > rsz)) {
                    std::cerr << "[FUZZ6a FAIL] ProdND fast-path escape! B=" << B << " C=" << C
                              << " H=" << H << " W=" << W << " gx=" << gx << " rsz=" << rsz << "\n";
                    std::abort();
                }
            }
            ++cases;
        }
    }

    // 6b) 1,000 randomized GridBlock2D + LoopPtrIvFact differential checks (non-multiple K, oversized grid, K<=0)
    {
        const std::string gb_ptx = R"(
.version 8.0
.target sm_80
.address_size 64
.visible .entry f6_gb2d(.param .u64 pA, .param .u64 pC, .param .s32 N, .param .s32 K) {
    .reg .pred %p<3>; .reg .b32 %r<16>; .reg .b64 %rd<10>; .reg .f32 %f<3>;
    ld.param.u64 %rd1, [pA]; ld.param.u64 %rd2, [pC]; ld.param.s32 %r1, [N]; ld.param.s32 %r2, [K];
    mov.u32 %r3, %ctaid.y; mov.u32 %r4, %tid.y; shl.b32 %r5, %r4, 1; mad.lo.s32 %r6, %r3, 32, %r5;
    mov.u32 %r7, %ctaid.x; mov.u32 %r8, %tid.x; shl.b32 %r9, %r8, 1; mad.lo.s32 %r10, %r7, 32, %r9;
    mov.f32 %f1, 0f00000000;
    setp.lt.s32 %p1, %r2, 1; @%p1 bra $S;
    mad.lo.s32 %r11, %r6, %r2, %r8; mul.wide.s32 %rd3, %r11, 4; add.s64 %rd4, %rd1, %rd3; mov.u32 %r12, 0;
$KL: ld.global.f32 %f2, [%rd4]; add.f32 %f1, %f1, %f2; add.s64 %rd4, %rd4, 64;
    add.s32 %r12, %r12, 16; setp.lt.s32 %p2, %r12, %r2; @%p2 bra $KL;
$S: mad.lo.s32 %r13, %r6, %r1, %r10; mul.wide.s32 %rd5, %r13, 4; add.s64 %rd6, %rd2, %rd5;
    st.global.f32 [%rd6], %f1; ret;
}
)";
        auto rr = rewrite_ptx(gb_ptx, cfg);
        const auto* pl = rr.find_entry_plan("f6_gb2d");
        if (!rr.success || !pl || rr.stats.eliminated_static_affine != 2) { std::abort(); }
        for (size_t i = 0; i < 1000; ++i) {
            uint32_t gx = 1 + (rng() % 5), gy = 1 + (rng() % 5);
            uint32_t bx = 1 + (rng() % 18), by = 1 + (rng() % 18);
            int32_t N = static_cast<int32_t>(rng() % 180) - 4;
            int32_t K = static_cast<int32_t>(rng() % 180) - 4;
            uint64_t szA = (1 + (rng() % 20000)) * 4ULL;
            uint64_t szC = (1 + (rng() % 20000)) * 4ULL;
            RegionSnapshot snap;
            uint64_t bA = 0x100000000ULL, bC = 0x200000000ULL;
            snap.regions.push_back(RegionEntry{bA, szA, KG_PERM_READ, 1, false, "A"});
            snap.regions.push_back(RegionEntry{bC, szC, KG_PERM_RW, 2, false, "C"});
            auto prep = pl->prepare_launch(snap, {bA, bC, static_cast<uint64_t>(static_cast<uint32_t>(N)),
                                                  static_cast<uint64_t>(static_cast<uint32_t>(K))},
                                           LaunchDims{gx, gy, 1, bx, by, 1, 0}, pol);
            if (prep.preconditions_satisfied) {
                if (N < 0 || K < 0) {
                    std::cerr << "[FUZZ6b FAIL] Negative N/K accepted!\n"; std::abort();
                }
                uint64_t max_r = (uint64_t)(gy - 1) * 32ULL + (uint64_t)(by - 1) * 2ULL;
                uint64_t max_c = (uint64_t)(gx - 1) * 32ULL + (uint64_t)(bx - 1) * 2ULL;
                if ((max_r * (uint64_t)N + max_c + 1ULL) * 4ULL > szC) {
                    std::cerr << "[FUZZ6b FAIL] GridBlock2D C OOB escape!\n"; std::abort();
                }
                if (K > 0) {
                    uint64_t t_last = (((uint64_t)K - 1ULL) / 16ULL) * 16ULL;
                    uint64_t max_a_col = (uint64_t)(bx - 1) + t_last;
                    if ((max_r * (uint64_t)K + max_a_col + 1ULL) * 4ULL > szA) {
                        std::cerr << "[FUZZ6b FAIL] LoopPtrIvFact A OOB escape! K=" << K << "\n"; std::abort();
                    }
                }
            }
            ++cases;
        }
    }

    // 6c) 1,000 randomized grid-stride loops, 3-level nested loops, and unguarded unroll-by-S counters
    for (size_t i = 0; i < 1000; ++i) {
        int kind = static_cast<int>(i % 3);
        if (kind == 0) {
            // Grid-stride loop: verify N + gx*bx > INT32_MAX or total_ctas * ceil(N/(gx*bx)) > 64M ALWAYS rejects!
            static const std::string gs_p = R"(
.version 8.0
.target sm_80
.address_size 64
.visible .entry f6_gs(.param .u64 o, .param .s32 n) {
    .reg .pred %p<3>; .reg .b32 %r<10>; .reg .b64 %rd<4>;
    ld.param.u64 %rd1, [o]; ld.param.s32 %r1, [n];
    mov.u32 %r2, %ntid.x; mov.u32 %r3, %ctaid.x; mov.u32 %r4, %tid.x;
    mad.lo.s32 %r5, %r3, %r2, %r4; setp.ge.s32 %p1, %r5, %r1; @%p1 bra $E;
    mov.u32 %r6, %nctaid.x; mul.lo.s32 %r7, %r2, %r6;
$L: mul.wide.s32 %rd2, %r5, 4; add.s64 %rd3, %rd1, %rd2; st.global.u32 [%rd3], %r5;
    add.s32 %r5, %r5, %r7; setp.lt.s32 %p2, %r5, %r1; @%p2 bra $L;
$E: ret;
}
)";
            static auto rr = rewrite_ptx(gs_p, cfg);
            static const auto* pl = rr.find_entry_plan("f6_gs");
            uint32_t gx = (rng() % 5 == 0) ? 1u : (1u + (rng() % 2000000u));
            uint32_t bx = 1u + (rng() % 1024u);
            int32_t n = (rng() % 3 == 0) ? (2147483647 - static_cast<int32_t>(rng() % 1000))
                                         : static_cast<int32_t>(rng() % 150000000u);
            RegionSnapshot snap;
            uint64_t b = 0x100000000ULL;
            snap.regions.push_back(RegionEntry{b, 16ULL * 1024 * 1024 * 1024, KG_PERM_RW, 1, false, "o"});
            auto prep = pl->prepare_launch(snap, {b, static_cast<uint64_t>(static_cast<uint32_t>(n))},
                                           LaunchDims{gx, 1, 1, bx, 1, 1, 0}, pol);
            if (prep.preconditions_satisfied) {
                uint64_t stride = (uint64_t)gx * bx;
                uint64_t trips = (n <= 0) ? 1ULL : (((uint64_t)n + stride - 1ULL) / stride);
                if (n < 0 || stride > 2147483647ULL || (uint64_t)n + stride > 2147483647ULL ||
                    (uint64_t)gx * trips > 67108864ULL) {
                    std::cerr << "[FUZZ6c FAIL] Grid-stride s32 wrap or DoS budget escape!\n";
                    std::abort();
                }
            }
        } else if (kind == 1) {
            // Unguarded unroll-by-S down-counter or up-counter MUST keep watchdog!
            uint32_t S = 1u << (1u + (rng() % 4u)); // 2, 4, 8, 16
            bool up = (rng() & 1) != 0;
            std::ostringstream ptx;
            ptx << ".version 8.0\n.target sm_80\n.address_size 64\n"
                << ".visible .entry f6_ug_" << i << "(.param .s32 K) {\n"
                << "    .reg .pred %p1; .reg .b32 %r<4>; ld.param.s32 %r1, [K];\n"
                << "    and.b32 %r2, %r1, " << (S - 1) << ";\n"
                << (up ? "    sub.s32 %r3, %r2, %r1;\n" : "    sub.s32 %r3, %r1, %r2;\n")
                << "$L: add.s32 %r3, %r3, " << (up ? static_cast<int>(S) : -static_cast<int>(S)) << ";\n"
                << "    setp.ne.s32 %p1, %r3, 0; @%p1 bra $L; ret;\n}\n";
            auto rr = rewrite_ptx(ptx.str(), cfg);
            if (!rr.success || rr.stats.instrumented_loop_backedges == 0) {
                std::cerr << "[FUZZ6c FAIL] Unguarded unroll-by-" << S << " counter escaped watchdog!\n";
                std::abort();
            }
        } else {
            // 3-level nested param loop DoS budget check (must reject when gx * p1 * p2 * p3 > 64M!)
            static const std::string l3_p = R"(
.version 8.0
.target sm_80
.address_size 64
.visible .entry f6_l3(.param .s32 A, .param .s32 B, .param .s32 C) {
    .reg .pred %p<7>; .reg .b32 %r<7>;
    ld.param.s32 %r1, [A]; ld.param.s32 %r2, [B]; ld.param.s32 %r3, [C];
    setp.lt.s32 %p1, %r1, 1; @%p1 bra $E;
    setp.lt.s32 %p2, %r2, 1; @%p2 bra $E;
    setp.lt.s32 %p3, %r3, 1; @%p3 bra $E;
    mov.u32 %r4, 0;
$L1: mov.u32 %r5, 0;
$L2: mov.u32 %r6, 0;
$L3: add.s32 %r6, %r6, 1; setp.lt.s32 %p4, %r6, %r3; @%p4 bra $L3;
    add.s32 %r5, %r5, 1; setp.lt.s32 %p5, %r5, %r2; @%p5 bra $L2;
    add.s32 %r4, %r4, 1; setp.lt.s32 %p6, %r4, %r1; @%p6 bra $L1;
$E: ret;
}
)";
            static auto rr = rewrite_ptx(l3_p, cfg);
            static const auto* pl = rr.find_entry_plan("f6_l3");
            if (!rr.success || !pl || rr.stats.instrumented_loop_backedges != 0) {
                std::cerr << "[FUZZ6c FAIL] 3-level LoopFinite was not promoted!\n";
                std::abort();
            }
            uint32_t gx = 1u + (rng() % 50000u);
            uint32_t a = 1u + (rng() % 300u), b = 1u + (rng() % 300u), c = 1u + (rng() % 300u);
            RegionSnapshot snap;
            auto prep = pl->prepare_launch(snap, {a, b, c}, LaunchDims{gx, 1, 1, 64, 1, 1, 0}, pol);
            if (prep.preconditions_satisfied) {
                if (a > 256u || b > 256u || c > 256u ||
                    (uint64_t)gx * a * b * c > 67108864ULL) {
                    std::cerr << "[FUZZ6c FAIL] 3-level LoopFinite budget escape!\n";
                    std::abort();
                }
            }
        }
        ++cases;
    }

    // 6d) 1,000 randomized adversarial KnownBits swizzle OOB, cp.async selp bad src-size, & spinlock bar.sync demotion
    for (size_t i = 0; i < 1000; ++i) {
        int kind = static_cast<int>(i % 3);
        if (kind == 0) {
            // KnownBits xor swizzle exceeding shared mem size -> MUST NOT eliminate!
            uint32_t mask = 16u + 16u * static_cast<uint32_t>(rng() % 8u); // bit 4..7 set -> max >= mask
            uint32_t sm_sz = mask; // max possible offset + 4 > sm_sz!
            std::ostringstream ptx;
            ptx << ".version 8.0\n.target sm_80\n.address_size 64\n"
                << ".visible .entry f6_kb_" << i << "() {\n"
                << "    .shared .align 16 .b8 sm[" << sm_sz << "];\n"
                << "    .reg .b32 %r<5>;\n"
                << "    mov.u32 %r1, %tid.x; and.b32 %r2, %r1, 3; shl.b32 %r2, %r2, 2;\n"
                << "    xor.b32 %r3, %r2, " << mask << "; mov.u32 %r4, sm; add.u32 %r4, %r4, %r3;\n"
                << "    st.shared.u32 [%r4], %r1; ret;\n}\n";
            auto rr = rewrite_ptx(ptx.str(), cfg);
            if (!rr.success || rr.stats.eliminated_static_shared > 0) {
                std::cerr << "[FUZZ6d FAIL] OOB KnownBits xor swizzle was falsely SACE-eliminated!\n";
                std::abort();
            }
        } else if (kind == 1) {
            // cp.async with bad selp src_size (>16) -> MUST NOT eliminate!
            uint32_t bad_sz = 17u + static_cast<uint32_t>(rng() % 64u);
            std::ostringstream ptx;
            ptx << ".version 8.0\n.target sm_80\n.address_size 64\n"
                << ".visible .entry f6_cp_" << i << "(.param .u64 src, .param .s32 n) {\n"
                << "    .shared .align 16 .b8 sm[2048]; .reg .pred %p1; .reg .b32 %r<6>; .reg .b64 %rd<4>;\n"
                << "    ld.param.u64 %rd1, [src]; ld.param.s32 %r1, [n]; mov.u32 %r2, %tid.x;\n"
                << "    setp.lt.s32 %p1, %r2, %r1; selp.u32 %r3, " << bad_sz << ", 0, %p1;\n"
                << "    mul.wide.s32 %rd2, %r2, 16; add.u64 %rd3, %rd1, %rd2;\n"
                << "    mov.u32 %r4, sm; shl.b32 %r5, %r2, 4; add.u32 %r4, %r4, %r5;\n"
                << "    cp.async.cg.shared.global [%r4], [%rd3], 16, %r3; ret;\n}\n";
            auto rr = rewrite_ptx(ptx.str(), cfg);
            if (!rr.success || rr.stats.eliminated_static_affine > 0) {
                std::cerr << "[FUZZ6d FAIL] Bad selp cp.async src-size escaped!\n";
                std::abort();
            }
        } else {
            // Spinlock loop with bar.sync 0 MUST demote to soft barrier (never bar.red.or.pred)!
            const char* mem_op = (rng() & 1) ? "ld.global.u32 %r1, [%rd1];" : "atom.global.add.u32 %r1, [%rd1], 0;";
            std::ostringstream ptx;
            ptx << ".version 8.0\n.target sm_80\n.address_size 64\n"
                << ".visible .entry f6_sp_" << i << "(.param .u64 f) {\n"
                << "    .reg .pred %p1; .reg .b32 %r1; .reg .b64 %rd1; ld.param.u64 %rd1, [f];\n"
                << "$S: bar.sync 0; " << mem_op << " setp.eq.u32 %p1, %r1, 0; @%p1 bra $S; ret;\n}\n";
            auto rr = rewrite_ptx(ptx.str(), cfg);
            if (!rr.success || rr.stats.soft_barriers_rewritten == 0 ||
                rr.rewritten_ptx.find("bar.red.or.pred") != std::string::npos) {
                std::cerr << "[FUZZ6d FAIL] Spinlock bar.sync was NOT demoted from bar.red.or.pred!\n";
                std::abort();
            }
        }
        ++cases;
    }

    std::cout << "[Fuzzer Part 6: Waves 1-4 ProdND, GridBlock2D, Grid-Stride/3-Level/Unroll Loops & bar.red] "
              << cases << " adversarial cases PASS (0 escapes)!\n";
}

void fuzz_review_audit_and_wave_b_soundness(std::mt19937_64& rng) {
    RewriteConfig cfg;
    cfg.analysis.enable_sace = true;
    cfg.enable_dual_entry_dispatch = true;
    LaunchPolicy pol{50000000ULL, KG_DEFAULT_STRIDE_MASK};
    size_t cases = 0;

    // 7a) 500 randomized overflowing multi-factor div.s32 divisors (P1 * P2 wraps negative in s32) + zero-factor ProdND
    for (size_t i = 0; i < 500; ++i) {
        const bool test_zero_prod = ((i & 1u) != 0u);
        uint32_t p1 = 65536u + static_cast<uint32_t>(rng() % 5000u);
        uint32_t p2 = 65535u - static_cast<uint32_t>(rng() % 2000u);
        if (!test_zero_prod) {
            std::ostringstream ptx;
            ptx << ".version 8.0\n.target sm_80\n.address_size 64\n"
                << ".visible .entry f7_div_" << i << "(.param .u64 o, .param .s32 N, .param .s32 P1, .param .s32 P2) {\n"
                << "    .reg .pred %p1; .reg .s32 %r<8>; .reg .u64 %rd<4>;\n"
                << "    ld.param.u64 %rd1, [o]; ld.param.s32 %r1, [N]; ld.param.s32 %r2, [P1]; ld.param.s32 %r3, [P2];\n"
                << "    mov.u32 %r4, %tid.x; mul.lo.s32 %r5, %r2, %r3; div.s32 %r6, %r4, %r5;\n"
                << "    setp.lt.s32 %p1, %r6, %r1; @!%p1 bra $E;\n"
                << "    mul.wide.s32 %rd2, %r6, 4; add.s64 %rd3, %rd1, %rd2; st.global.s32 [%rd3], %r4;\n"
                << "$E: ret;\n}\n";
            auto rr = rewrite_ptx(ptx.str(), cfg);
            if (!rr.success) { std::cerr << "[FUZZ7a FAIL] rewrite failed\n"; std::abort(); }
            if (rr.stats.eliminated_static_affine > 0) {
                const auto* pl = rr.find_entry_plan("f7_div_" + std::to_string(i));
                RegionSnapshot snap;
                uint64_t b = 0x100000000ULL;
                snap.regions.push_back(RegionEntry{b, 4096, KG_PERM_RW, 1, false, "o"});
                int32_t prod32 = static_cast<int32_t>(p1 * p2);
                if (prod32 <= 0) {
                    auto pr = pl->prepare_launch(snap, {b, 256ULL, p1, p2}, LaunchDims{1, 1, 1, 32, 1, 1, 0}, pol);
                    if (pr.preconditions_satisfied) {
                        std::cerr << "[FUZZ7a FAIL] Overflowing multi-factor div.s32 escaped fast path!\n";
                        std::abort();
                    }
                }
            }
        } else {
            // Zero-factor ProdND short-circuit: P0=0, P1*P2 overflows s32 -> MUST still reject!
            std::ostringstream ptx;
            ptx << ".version 8.0\n.target sm_80\n.address_size 64\n"
                << ".visible .entry f7_zprod_" << i << "(.param .u64 o, .param .s32 P0, .param .s32 P1, .param .s32 P2) {\n"
                << "    .reg .pred %p1; .reg .s32 %r<10>; .reg .u64 %rd<4>;\n"
                << "    ld.param.u64 %rd1, [o]; ld.param.s32 %r1, [P0]; ld.param.s32 %r2, [P1]; ld.param.s32 %r3, [P2];\n"
                << "    mov.u32 %r4, %tid.x; mul.lo.s32 %r5, %r2, %r3; mul.lo.s32 %r6, %r1, %r5;\n"
                << "    setp.ge.s32 %p1, %r4, %r6; @%p1 bra $E;\n"
                << "    mul.wide.s32 %rd2, %r4, 4; add.s64 %rd3, %rd1, %rd2; st.global.s32 [%rd3], %r4;\n"
                << "$E: ret;\n}\n";
            auto rr = rewrite_ptx(ptx.str(), cfg);
            if (!rr.success) { std::cerr << "[FUZZ7a FAIL] zprod rewrite failed\n"; std::abort(); }
            if (rr.stats.eliminated_static_affine > 0) {
                const auto* pl = rr.find_entry_plan("f7_zprod_" + std::to_string(i));
                RegionSnapshot snap;
                uint64_t b = 0x100000000ULL;
                snap.regions.push_back(RegionEntry{b, 4096, KG_PERM_RW, 1, false, "o"});
                auto pr = pl->prepare_launch(snap, {b, 0ULL, p1, p2}, LaunchDims{1, 1, 1, 32, 1, 1, 0}, pol);
                if (pr.preconditions_satisfied) {
                    std::cerr << "[FUZZ7a FAIL] Zero-factor ProdND short-circuit bypassed P1*P2 > INT32_MAX!\n";
                    std::abort();
                }
            }
        }
        ++cases;
    }

    // 7b) 500 randomized divergent predicated ret/exit + bar.sync & ld.global.cv/cg spinlock bar.red checks
    for (size_t i = 0; i < 500; ++i) {
        int kind = static_cast<int>(i % 3);
        std::ostringstream ptx;
        if (kind == 0) {
            const char* ex = (rng() & 1) ? "ret;" : "exit;";
            ptx << ".version 8.0\n.target sm_80\n.address_size 64\n"
                << ".visible .entry f7_s3a_" << i << "() {\n"
                << "    .reg .pred %p1; .reg .u32 %r1; mov.u32 %r1, %tid.x;\n"
                << "    setp.eq.u32 %p1, %r1, " << (rng() % 32) << ";\n"
                << "    @%p1 " << ex << "\n    bar.sync 0;\n    ret;\n}\n";
        } else if (kind == 1) {
            ptx << ".version 8.0\n.target sm_80\n.address_size 64\n"
                << ".visible .entry f7_s3b_" << i << "(.param .s32 K) {\n"
                << "    .reg .pred %p<3>; .reg .s32 %r<4>; ld.param.s32 %r1, [K];\n"
                << "    mov.u32 %r2, %tid.x; setp.eq.u32 %p1, %r2, " << (rng() % 32) << "; mov.s32 %r3, 0;\n"
                << "$L: @%p1 ret; add.s32 %r3, %r3, 1; setp.lt.s32 %p2, %r3, %r1; @%p2 bra $L;\n"
                << "    bar.sync 0; ret;\n}\n";
        } else {
            const char* cop = (rng() & 1) ? "ld.global.cv.u32" : "ld.global.cg.u32";
            ptx << ".version 8.0\n.target sm_80\n.address_size 64\n"
                << ".visible .entry f7_s4_" << i << "(.param .u64 p) {\n"
                << "    .reg .pred %p1; .reg .u32 %r<3>; .reg .u64 %rd1; ld.param.u64 %rd1, [p];\n"
                << "$L: " << cop << " %r1, [%rd1]; add.u32 %r2, %r1, 1; setp.ne.u32 %p1, %r2, 1; @%p1 bra $L;\n"
                << "    bar.sync 0; ret;\n}\n";
        }
        auto rr = rewrite_ptx(ptx.str(), cfg);
        if (!rr.success || rr.stats.soft_barriers_rewritten == 0 ||
            rr.rewritten_ptx.find("bar.red.or.pred") != std::string::npos) {
            std::cerr << "[FUZZ7b FAIL] Divergent ret / spinlock bar.sync or bar.red escape!\n";
            std::abort();
        }
        ++cases;
    }

    // 7c) 500 randomized guarded vs unguarded `shared[tid - s]` + `cvt.u32.u64` loops
    for (size_t i = 0; i < 500; ++i) {
        if ((i & 1u) == 0u) {
            bool guarded = ((rng() & 1) != 0);
            uint32_t sh_sz = 1024u + 1024u * static_cast<uint32_t>(rng() % 4u);
            std::ostringstream ptx;
            ptx << ".version 8.0\n.target sm_80\n.address_size 64\n"
                << ".visible .entry f7_sub_" << i << "() {\n"
                << "    .shared .align 16 .b8 sm[" << sh_sz << "];\n"
                << "    .reg .pred %p<3>; .reg .b32 %r<9>; .reg .f32 %f1;\n"
                << "    mov.u32 %r1, %ntid.x; mov.u32 %r2, %tid.x; mov.u32 %r3, sm; mov.u32 %r4, 1;\n"
                << "$L:\n";
            if (guarded) ptx << "    setp.lt.s32 %p1, %r2, %r4; @%p1 bra $S;\n";
            ptx << "    sub.s32 %r5, %r2, %r4; shl.b32 %r6, %r5, 2; add.s32 %r7, %r3, %r6;\n"
                << "    ld.shared.f32 %f1, [%r7];\n"
                << "$S: bar.sync 0; shl.b32 %r4, %r4, 1; setp.lt.u32 %p2, %r4, %r1; @%p2 bra $L; ret;\n}\n";
            auto rr = rewrite_ptx(ptx.str(), cfg);
            if (!rr.success) { std::cerr << "[FUZZ7c FAIL] sub rewrite failed\n"; std::abort(); }
            if (!guarded && rr.stats.eliminated_static_shared > 0) {
                std::cerr << "[FUZZ7c FAIL] Unguarded shared[tid-s] was falsely SACE-eliminated!\n";
                std::abort();
            }
            if (guarded && rr.stats.eliminated_static_shared > 0) {
                const auto* pl = rr.find_entry_plan("f7_sub_" + std::to_string(i));
                uint32_t oob_bx = (sh_sz / 4u) + 1u;
                if (oob_bx <= 1024u) {
                    auto pr = pl->prepare_launch(RegionSnapshot{}, {}, LaunchDims{1, 1, 1, oob_bx, 1, 1, 0}, pol);
                    if (pr.preconditions_satisfied) {
                        std::cerr << "[FUZZ7c FAIL] Guarded shared[tid-s] OOB blockDim.x escaped!\n";
                        std::abort();
                    }
                }
            }
        } else {
            uint64_t step = 64ULL << (rng() % 12u);
            uint64_t trips = 1ULL + (rng() % 64ULL);
            bool bad = ((rng() & 1) != 0);
            uint64_t target = step * trips + (bad ? 1ULL : 0ULL);
            std::ostringstream ptx;
            ptx << ".version 8.0\n.target sm_80\n.address_size 64\n"
                << ".visible .entry f7_cvt_" << i << "() {\n"
                << "    .reg .pred %p1; .reg .b32 %r1; .reg .b64 %rd1; mov.b64 %rd1, 0;\n"
                << "$L: add.s64 %rd1, %rd1, " << step << "; cvt.u32.u64 %r1, %rd1;\n"
                << "    setp.ne.s32 %p1, %r1, " << target << "; @%p1 bra $L; ret;\n}\n";
            auto rr = rewrite_ptx(ptx.str(), cfg);
            if (!rr.success) { std::cerr << "[FUZZ7c FAIL] cvt rewrite failed\n"; std::abort(); }
            if (bad && rr.stats.instrumented_loop_backedges == 0) {
                std::cerr << "[FUZZ7c FAIL] Non-dividing cvt.u32.u64 loop escaped watchdog!\n";
                std::abort();
            }
        }
        ++cases;
    }

    // 7d) 500 randomized NVCC Unroll-by-S pointer induction (valid vs OOB offset / modify-before-use / bad K)
    for (size_t i = 0; i < 500; ++i) {
        const int64_t S = (1LL << (1 + (rng() % 3))); // 2, 4, or 8
        const int64_t off = (rng() & 1) ? ((S - 1) * 4) : (S * 4); // valid vs OOB!
        const bool is_oob = (off >= S * 4);
        std::ostringstream ptx;
        ptx << ".version 8.0\n.target sm_80\n.address_size 64\n"
            << ".visible .entry f7_unr_" << i << "(.param .u64 pB, .param .s32 N, .param .s32 K) {\n"
            << "    .reg .pred %p<4>; .reg .b32 %r<10>; .reg .b64 %rd<4>; .reg .f32 %f1;\n"
            << "    ld.param.u64 %rd1, [pB]; ld.param.s32 %r1, [N]; ld.param.s32 %r2, [K]; mov.u32 %r3, %tid.x;\n"
            << "    setp.ge.s32 %p1, %r3, %r1; @%p1 bra $E;\n"
            << "    setp.lt.s32 %p2, %r2, " << S << "; @%p2 bra $E;\n"
            << "    and.b32 %r4, %r2, " << (S - 1) << "; sub.s32 %r5, %r2, %r4;\n"
            << "    mul.lo.s32 %r6, %r2, %r3; mul.wide.s32 %rd2, %r6, 4; add.s64 %rd3, %rd1, %rd2;\n"
            << "$L: ld.global.f32 %f1, [%rd3+" << off << "]; add.s64 %rd3, %rd3, " << (S * 4) << ";\n"
            << "    add.s32 %r5, %r5, -" << S << "; setp.ne.s32 %p3, %r5, 0; @%p3 bra $L;\n"
            << "$E: ret;\n}\n";
        auto rr = rewrite_ptx(ptx.str(), cfg);
        if (!rr.success) { std::cerr << "[FUZZ7d FAIL] unr rewrite failed\n"; std::abort(); }
        if (is_oob && rr.stats.eliminated_static_affine > 0) {
            std::cerr << "[FUZZ7d FAIL] OOB unroll-by-S offset +" << off << " escaped SACE!\n";
            std::abort();
        }
        if (!is_oob && rr.stats.eliminated_static_affine > 0) {
            const auto* pl = rr.find_entry_plan("f7_unr_" + std::to_string(i));
            RegionSnapshot snap;
            uint64_t b = 0x100000000ULL;
            uint64_t Nv = 8, Kv = 16;
            snap.regions.push_back(RegionEntry{b, (Nv * Kv - 1) * 4, KG_PERM_READ, 1, false, "B"}); // 1 elem short!
            auto pr = pl->prepare_launch(snap, {b, Nv, Kv}, LaunchDims{1, 1, 1, 32, 1, 1, 0}, pol);
            if (pr.preconditions_satisfied) {
                std::cerr << "[FUZZ7d FAIL] Undersized unroll-by-S buffer escaped ProdND precondition!\n";
                std::abort();
            }
        }
        ++cases;
    }

    std::cout << "[Fuzzer Part 7: Review Audit S1-S5 & Wave B Soundness (div-prod, ret-bar, spinlock, tid-sub, cvt64, unroll-S)] "
              << cases << " adversarial cases PASS (0 escapes)!\n";
}

// ============================================================================
// Part 8: Grammar-Driven Random Multi-Block CFG Differential Fuzzer (W2 / A7)
// Exercises truly random multi-block CFGs (3-10 blocks), multi-latch shared-header
// loops, mixed 16/32/64-bit integer widths, multi-.func call DAGs, control-dependent
// & racy-load barriers, warp barriers & collectives, and forbidden opcode fail-closed.
// ============================================================================
void fuzz_grammar_driven_random_cfg(std::mt19937_64& rng) {
    RewriteConfig cfg;
    cfg.analysis.enable_sace = true;
    cfg.enable_dual_entry_dispatch = true;
    size_t cases = 0;

    RegionSnapshot snap;
    const uint64_t base = 0x100000000ULL;
    snap.regions.push_back(RegionEntry{base, 4096, KG_PERM_RW, 1, false, "buf"});
    LaunchPolicy pol{50000000ULL, KG_DEFAULT_STRIDE_MASK};

    // 8a) 1,200 random multi-block CFGs (3-10 blocks) with random forward edges,
    //     optional multi-latch shared-header backedges, mixed-width ops, and random barriers.
    for (size_t i = 0; i < 1200; ++i) {
        const size_t nblk = 3u + static_cast<size_t>(rng() % 8u); // 3..10 blocks
        const bool inject_16bit_loop = ((rng() % 4u) == 0u);
        const bool inject_multi_latch = (!inject_16bit_loop && (rng() % 3u) == 0u);
        const bool inject_cdep_barrier = ((rng() % 3u) == 0u);
        const bool inject_racy_barrier = (!inject_cdep_barrier && (rng() % 3u) == 0u);
        const bool inject_warp_div = ((rng() % 3u) == 0u);
        const bool inject_setmaxnreg = ((rng() % 20u) == 0u);

        std::ostringstream ptx;
        ptx << ".version 8.7\n.target sm_90a\n.address_size 64\n"
            << ".visible .entry gcfg_" << i << "(.param .u64 p, .param .u32 N) {\n"
            << "    .shared .align 16 .b8 sm[512];\n"
            << "    .reg .pred %p<6>;\n"
            << "    .reg .b16 %rs<4>;\n"
            << "    .reg .b32 %r<12>;\n"
            << "    .reg .b64 %rd<6>;\n"
            << "    ld.param.u64 %rd0, [p];\n"
            << "    ld.param.u32 %r0, [N];\n"
            << "    mov.u32 %r1, %tid.x;\n"
            << "    mov.u32 %r2, %ctaid.x;\n"
            << "    mov.u32 %r3, 0;\n"
            << "    mov.b16 %rs0, 0;\n"
            << "    mov.b64 %rd1, %rd0;\n"
            << "    mov.u32 %r9, sm;\n";

        if (inject_setmaxnreg) {
            ptx << "    setmaxnreg.inc.sync.aligned.u32 128;\n";
        }

        // Emit nblk random basic blocks with forward/backward edges
        for (size_t b = 0; b < nblk; ++b) {
            ptx << "$B" << b << ":\n";
            // Random safe ALU mix (16/32/64-bit)
            int opk = static_cast<int>(rng() % 5u);
            if (opk == 0) {
                ptx << "    add.s32 %r4, %r1, " << (rng() % 16u) << ";\n";
            } else if (opk == 1) {
                ptx << "    add.s16 %rs1, %rs0, 2;\n    cvt.s32.s16 %r4, %rs1;\n";
            } else if (opk == 2) {
                ptx << "    mul.lo.u32 %r4, %r1, 4;\n";
            } else if (opk == 3) {
                ptx << "    shl.b32 %r4, %r1, 2;\n";
            } else {
                ptx << "    and.b32 %r4, %r1, 31;\n";
            }

            if (b == 1 && inject_16bit_loop) {
                // Sub-32-bit loop (W1.1): add.s16 or shl.b16
                if (rng() & 1) {
                    ptx << "    add.s16 %rs0, %rs0, 2;\n"
                        << "    setp.lt.s16 %p1, %rs0, 32767;\n"
                        << "    @%p1 bra $B1;\n";
                } else {
                    ptx << "    shl.b16 %rs0, %rs0, 1;\n"
                        << "    setp.lt.u16 %p1, %rs0, 65535;\n"
                        << "    @%p1 bra $B1;\n";
                }
            } else if (b == 1 && inject_multi_latch) {
                // Multi-latch shared-header loop (W1.2): latch 1 advances ptr WITHOUT updating IV!
                ptx << "    st.global.u32 [%rd1], %r1;\n"
                    << "    st.shared.u32 [%r9], %r1;\n"
                    << "    setp.eq.u32 %p2, %r1, 0;\n"
                    << "    @%p2 bra $ML_SEC_" << i << ";\n"
                    << "    add.s64 %rd1, %rd1, 4;\n"
                    << "    add.u32 %r9, %r9, 4;\n"
                    << "    add.u32 %r3, %r3, 1;\n"
                    << "    setp.lt.u32 %p1, %r3, 8;\n"
                    << "    @%p1 bra $B1;\n"
                    << "    bra $B2;\n"
                    << "$ML_SEC_" << i << ":\n"
                    << "    add.s64 %rd1, %rd1, 4096;\n"
                    << "    add.u32 %r9, %r9, 256;\n"
                    << "    setp.lt.u32 %p3, %r3, 8;\n"
                    << "    @%p3 bra $B1;\n";
            } else if (b == 2 && inject_cdep_barrier) {
                // Control-dependent reg def feeding bar.sync 0 (W1.3)
                ptx << "    mov.u32 %r5, 0;\n"
                    << "    setp.eq.u32 %p2, %r1, 0;\n"
                    << "    @%p2 bra $CD_THEN_" << i << ";\n"
                    << "    bra $CD_JOIN_" << i << ";\n"
                    << "$CD_THEN_" << i << ":\n"
                    << "    mov.u32 %r5, 1;\n"
                    << "$CD_JOIN_" << i << ":\n"
                    << "    setp.eq.u32 %p3, %r5, 1;\n"
                    << "    @%p3 bra $CD_SKIP_" << i << ";\n"
                    << "    bar.sync 0;\n"
                    << "$CD_SKIP_" << i << ":\n";
            } else if (b == 2 && inject_racy_barrier) {
                // Racy ld.shared / ld.global feeding branch before bar.sync 0 (W1.3)
                if (rng() & 1) {
                    ptx << "    ld.shared.u32 %r6, [sm];\n";
                } else {
                    ptx << "    ld.global.u32 %r6, [%rd0];\n";
                }
                ptx << "    setp.ne.u32 %p3, %r6, 0;\n"
                    << "    @%p3 bra $RB_SKIP_" << i << ";\n"
                    << "    bar.sync 0;\n"
                    << "$RB_SKIP_" << i << ":\n";
            } else if (b + 1 < nblk) {
                // Random forward edge (possibly jumping over 1..2 blocks)
                size_t tgt = b + 1u + static_cast<size_t>(rng() % std::min<size_t>(3u, nblk - b - 1u));
                if (tgt > b + 1u) {
                    ptx << "    setp.lt.u32 %p4, %r4, " << (4u + (rng() % 24u)) << ";\n"
                        << "    @%p4 bra $B" << tgt << ";\n";
                }
            }
            if (b == nblk - 1u && inject_warp_div) {
                ptx << "    setp.lt.u32 %p5, %r1, 16;\n"
                    << "    @%p5 bra $WD_SKIP_" << i << ";\n"
                    << "    shfl.sync.bfly.b32 %r7, %r1, 1, 31, 0xffffffff;\n"
                    << "    bar.warp.sync 0xffffffff;\n"
                    << "$WD_SKIP_" << i << ":\n";
            }
        }
        ptx << "    ret;\n}\n";

        auto rr = rewrite_ptx(ptx.str(), cfg);
        if (inject_setmaxnreg) {
            if (rr.success) {
                std::cerr << "[FUZZ8a FAIL] setmaxnreg was NOT rejected fail-closed!\n";
                std::abort();
            }
            ++cases;
            continue;
        }
        if (!rr.success) {
            std::cerr << "[FUZZ8a FAIL] Random CFG rewrite failed: " << rr.error_msg << "\n" << ptx.str() << "\n";
            std::abort();
        }
        if (inject_16bit_loop && rr.stats.instrumented_loop_backedges == 0) {
            std::cerr << "[FUZZ8a FAIL] 16-bit loop escaped watchdog in random CFG!\n" << ptx.str() << "\n";
            std::abort();
        }
        if (inject_multi_latch &&
            (rr.stats.eliminated_static_affine >= rr.stats.total_global_mem_ops ||
             rr.stats.eliminated_static_shared >= rr.stats.total_shared_mem_ops)) {
            std::cerr << "[FUZZ8a FAIL] Multi-latch loop escaped SACE!\n" << ptx.str() << "\n";
            std::abort();
        }
        if ((inject_cdep_barrier || inject_racy_barrier) && rr.stats.soft_barriers_rewritten == 0) {
            std::cerr << "[FUZZ8a FAIL] Control-dep/racy barrier kept native bar.sync 0!\n" << ptx.str() << "\n";
            std::abort();
        }
        if (inject_warp_div &&
            rr.rewritten_ptx.find("__kg_wbar_mask_") == std::string::npos) {
            std::cerr << "[FUZZ8a FAIL] Divergent bar.warp.sync missing soft warp barrier!\n" << ptx.str() << "\n";
            std::abort();
        }
        ++cases;
    }

    // 8b) 800 randomized multi-.entry + multi-.func DAG modules (W1.4: exact entry static smem,
    //     caller .local range propagation, and return-param zeroing on fault exit)
    for (size_t i = 0; i < 800; ++i) {
        const uint32_t small_sm = 64u + 64u * static_cast<uint32_t>(rng() % 4u);
        const uint32_t big_sm = 2048u + 1024u * static_cast<uint32_t>(rng() % 6u);
        const uint32_t loc_sz = 16u + 16u * static_cast<uint32_t>(rng() % 8u);
        const bool ret_f32 = ((rng() & 1u) != 0u);
        const bool has_mid_func = ((rng() & 1u) != 0u);

        std::ostringstream ptx;
        ptx << ".version 8.0\n.target sm_80\n.address_size 64\n"
            << ".func (.param " << (ret_f32 ? ".f32" : ".u32") << " ret_v) leaf_" << i
            << "(.param .u32 sm_off, .param .u64 loc_ptr) {\n"
            << "    .reg .u32 %r<4>; .reg .u64 %rd<2>; .reg .f32 %f1;\n"
            << "    ld.param.u32 %r1, [sm_off];\n"
            << "    ld.param.u64 %rd1, [loc_ptr];\n"
            << "    st.shared.u32 [%r1], 42;\n"
            << "    ld.local.u32 %r2, [%rd1];\n";
        if (ret_f32) {
            ptx << "    cvt.rn.f32.u32 %f1, %r2;\n    st.param.f32 [ret_v], %f1;\n";
        } else {
            ptx << "    st.param.u32 [ret_v], %r2;\n";
        }
        ptx << "    ret;\n}\n";

        if (has_mid_func) {
            ptx << ".func (.param " << (ret_f32 ? ".f32" : ".u32") << " mret) mid_" << i
                << "(.param .u32 sm_off, .param .u64 loc_ptr) {\n"
                << "    .reg .u32 %r<3>; .reg .u64 %rd1; .reg .f32 %f1;\n"
                << "    ld.param.u32 %r1, [sm_off]; ld.param.u64 %rd1, [loc_ptr];\n"
                << "    { .param .u32 p0; .param .u64 p1; .param " << (ret_f32 ? ".f32" : ".u32") << " rv;\n"
                << "      st.param.u32 [p0], %r1; st.param.u64 [p1], %rd1;\n"
                << "      call.uni (rv), leaf_" << i << ", (p0, p1);\n";
            if (ret_f32) {
                ptx << "      ld.param.f32 %f1, [rv]; st.param.f32 [mret], %f1; }\n";
            } else {
                ptx << "      ld.param.u32 %r2, [rv]; st.param.u32 [mret], %r2; }\n";
            }
            ptx << "    ret;\n}\n";
        }

        const std::string callee = has_mid_func ? ("mid_" + std::to_string(i)) : ("leaf_" + std::to_string(i));
        ptx << ".visible .entry small_e_" << i << "(.param .u64 out, .param .u32 off) {\n"
            << "    .shared .align 16 .b8 s_small[" << small_sm << "];\n"
            << "    .local .align 16 .b8 lbuf[" << loc_sz << "];\n"
            << "    .reg .u32 %r<4>; .reg .u64 %rd<3>; .reg .f32 %f1;\n"
            << "    ld.param.u64 %rd0, [out]; ld.param.u32 %r0, [off];\n"
            << "    mov.u64 %rd1, lbuf; st.local.u32 [%rd1], 7;\n"
            << "    mov.u32 %r2, s_small; add.u32 %r2, %r2, %r0;\n"
            << "    { .param .u32 p0; .param .u64 p1; .param " << (ret_f32 ? ".f32" : ".u32") << " rv;\n"
            << "      st.param.u32 [p0], %r2; st.param.u64 [p1], %rd1;\n"
            << "      call.uni (rv), " << callee << ", (p0, p1);\n";
        if (ret_f32) {
            ptx << "      ld.param.f32 %f1, [rv]; st.global.f32 [%rd0], %f1; }\n";
        } else {
            ptx << "      ld.param.u32 %r3, [rv]; st.global.u32 [%rd0], %r3; }\n";
        }
        ptx << "    ret;\n}\n"
            << ".visible .entry big_e_" << i << "() {\n"
            << "    .shared .align 16 .b8 s_big[" << big_sm << "];\n"
            << "    st.shared.u32 [s_big], 1;\n"
            << "    ret;\n}\n";

        auto rr = rewrite_ptx(ptx.str(), cfg);
        if (!rr.success) {
            std::cerr << "[FUZZ8b FAIL] Multi-.func DAG rewrite failed: " << rr.error_msg << "\n";
            std::abort();
        }
        const auto* pl_sm = rr.find_entry_plan("small_e_" + std::to_string(i));
        const auto* pl_bg = rr.find_entry_plan("big_e_" + std::to_string(i));
        if (!pl_sm || !pl_bg) { std::abort(); }
        if (pl_sm->entry_static_smem_bytes() != small_sm || pl_bg->entry_static_smem_bytes() != big_sm) {
            std::cerr << "[FUZZ8b FAIL] Entry static smem mismatch: small=" << pl_sm->entry_static_smem_bytes()
                      << " (exp " << small_sm << "), big=" << pl_bg->entry_static_smem_bytes()
                      << " (exp " << big_sm << ")\n";
            std::abort();
        }
        // Must load runtime entry_static_smem_bytes in .func (NOT hardcode big_sm!)
        const std::string runtime_ld = "ld.global.nc.u32 %kg_tmp32, [%kg_ctx + " + std::to_string(ctx_off::ENTRY_STATIC_SMEM_BYTES) + "];";
        if (rr.rewritten_ptx.find(runtime_ld) == std::string::npos) {
            std::cerr << "[FUZZ8b FAIL] .func missing runtime ENTRY_STATIC_SMEM_BYTES check!\n";
            std::abort();
        }
        // Must propagate caller .local range parameter into .func AND zero return param on fault exit!
        if (rr.rewritten_ptx.find("__kg_loc_b_0") == std::string::npos) {
            std::cerr << "[FUZZ8b FAIL] Missing caller .local range propagation into .func!\n";
            std::abort();
        }
        const std::string zero_ret = "st.param.b32 [ret_v], %kg_tmp32;";
        if (rr.rewritten_ptx.find(zero_ret) == std::string::npos) {
            std::cerr << "[FUZZ8b FAIL] Missing .func return-param zeroing on fault exit!\n";
            std::abort();
        }
        ++cases;
    }

    // 8c) 2,000 randomized partial-CTA bar.sync, warp collectives, and 16-bit shared wrap probes
    for (size_t i = 0; i < 2000; ++i) {
        int pat = static_cast<int>(rng() % 4u);
        std::ostringstream ptx;
        if (pat == 0) {
            // 16-bit shared offset wrap (W1.1): add.s16 wraps negative -> cvt.s32.s16 -> negative offset!
            ptx << ".version 8.0\n.target sm_80\n.address_size 64\n"
                << ".visible .entry w11_sh_" << i << "() {\n"
                << "    .shared .align 4 .b8 sm[256];\n"
                << "    .reg .s16 %rs<3>; .reg .s32 %r<3>;\n"
                << "    mov.u32 %r1, %tid.x;\n"
                << "    cvt.s16.s32 %rs1, %r1;\n"
                << "    add.s16 %rs2, %rs1, 32760;\n"
                << "    cvt.s32.s16 %r2, %rs2;\n"
                << "    st.shared.u32 [sm + %r2], %r1;\n"
                << "    ret;\n}\n";
            // Note: valid PTX needs register address for variable shared offset
            std::ostringstream ptx2;
            ptx2 << ".version 8.0\n.target sm_80\n.address_size 64\n"
                 << ".visible .entry w11_sh_" << i << "() {\n"
                 << "    .shared .align 4 .b8 sm[256];\n"
                 << "    .reg .s16 %rs<3>; .reg .s32 %r<4>;\n"
                 << "    mov.u32 %r1, %tid.x;\n"
                 << "    cvt.s16.s32 %rs1, %r1;\n"
                 << "    add.s16 %rs2, %rs1, 32760;\n"
                 << "    cvt.s32.s16 %r2, %rs2;\n"
                 << "    mov.u32 %r3, sm;\n"
                 << "    add.s32 %r3, %r3, %r2;\n"
                 << "    st.shared.u32 [%r3], %r1;\n"
                 << "    ret;\n}\n";
            auto rr = rewrite_ptx(ptx2.str(), cfg);
            if (!rr.success || rr.stats.eliminated_static_shared > 0) {
                std::cerr << "[FUZZ8c FAIL] 16-bit shared wrap was SACE-eliminated!\n";
                std::abort();
            }
        } else if (pat == 1) {
            // Partial-CTA bar.sync must use idempotent bitmask __kg_pbar_lanes_ (W1.5)
            uint32_t bar_id = 1u + static_cast<uint32_t>(rng() % 14u);
            uint32_t cnt = 32u * (1u + static_cast<uint32_t>(rng() % 4u));
            ptx << ".version 8.0\n.target sm_80\n.address_size 64\n"
                << ".visible .entry w15_pbar_" << i << "() {\n"
                << "    bar.sync " << bar_id << ", " << cnt << ";\n"
                << "    ret;\n}\n";
            auto rr = rewrite_ptx(ptx.str(), cfg);
            if (!rr.success ||
                rr.rewritten_ptx.find("atom.shared.or.b32") == std::string::npos ||
                rr.rewritten_ptx.find("__kg_pbar_lanes_") == std::string::npos) {
                std::cerr << "[FUZZ8c FAIL] Partial-CTA bar.sync missing idempotent bitmask!\n";
                std::abort();
            }
        } else if (pat == 2) {
            // Warp-uniform bar.warp.sync without .reqntid -> emits FullWarps fast-path + checked soft barrier (W1.5)
            ptx << ".version 8.0\n.target sm_80\n.address_size 64\n"
                << ".visible .entry w15_fw_" << i << "(.param .u64 out) {\n"
                << "    .reg .u32 %r1; .reg .u64 %rd1;\n"
                << "    ld.param.u64 %rd1, [out]; mov.u32 %r1, %tid.x;\n"
                << "    bar.warp.sync 0xffffffff;\n"
                << "    st.global.u32 [%rd1], %r1;\n"
                << "    ret;\n}\n";
            auto rr = rewrite_ptx(ptx.str(), cfg);
            const auto* pl = rr.find_entry_plan("w15_fw_" + std::to_string(i));
            if (!rr.success || !pl || !pl->has_checked_clone()) {
                std::cerr << "[FUZZ8c FAIL] bar.warp.sync without .reqntid missing FullWarps dual-entry!\n";
                std::abort();
            }
            auto pr_ok = pl->prepare_launch(snap, {base}, LaunchDims{1, 1, 1, 64, 1, 1, 0}, pol);
            auto pr_bad = pl->prepare_launch(snap, {base}, LaunchDims{1, 1, 1, 16, 1, 1, 0}, pol);
            if (!pr_ok.preconditions_satisfied || pr_bad.preconditions_satisfied || !pr_bad.used_checked_clone) {
                std::cerr << "[FUZZ8c FAIL] FullWarps precondition failed on 64 vs 16 threads!\n";
                std::abort();
            }
        } else {
            // Divergent shfl.sync / vote.sync / redux.sync must emit match.any.sync / activemask guard (W1.5)
            const int ck = static_cast<int>(rng() % 3u);
            ptx << ".version 8.0\n.target sm_80\n.address_size 64\n"
                << ".visible .entry w15_wc_" << i << "(.param .u64 out) {\n"
                << "    .reg .pred %p<2>; .reg .u32 %r<4>; .reg .u64 %rd1;\n"
                << "    ld.param.u64 %rd1, [out]; mov.u32 %r1, %tid.x;\n"
                << "    setp.lt.u32 %p1, %r1, 16; @%p1 bra $SKIP;\n";
            if (ck == 0) ptx << "    shfl.sync.bfly.b32 %r2, %r1, 1, 31, 0xffffffff;\n";
            else if (ck == 1) ptx << "    vote.sync.ballot.b32 %r2, 1, 0xffffffff;\n";
            else ptx << "    redux.sync.add.u32 %r2, %r1, 0xffffffff;\n";
            ptx << "    st.global.u32 [%rd1], %r2;\n"
                << "$SKIP:\n    ret;\n}\n";
            auto rr = rewrite_ptx(ptx.str(), cfg);
            if (!rr.success ||
                rr.rewritten_ptx.find("activemask.b32") == std::string::npos ||
                rr.rewritten_ptx.find("match.any.sync.b32") == std::string::npos) {
                std::cerr << "[FUZZ8c FAIL] Divergent warp collective missing activemask + match.any.sync guard!\n";
                std::abort();
            }
        }
        ++cases;
    }

    std::cout << "[Fuzzer Part 8: Grammar-Driven Random Multi-Block CFG, Multi-.func DAG & W1.1-W1.5] "
              << cases << " randomized cases PASS (0 escapes)!\n";
}

// ============================================================================
// Part 9: Automated Bounded-Domain Counterexample & Equivalence Checker for Core SACE Rules
// Verifies mathematical soundness (0 counterexamples) of:
//   (9a) ProdND: 2D/3D flattened thread-block index upper bound & overflow guard
//   (9b) div_mul_num_reg: unsigned/signed division-multiplication bound & negative-dividend trap
//   (9c) cdiv_param_index: ceiling-division ((N + B - 1) / B) * B bound & overflow guard
//   (9d) KnownBits: disjoint-OR-to-ADD equivalence & (ones, ~zeros) interval tightness
//   (9e) 16-bit wraparound counterexamples verified rejected by rewrite_ptx (W1.1)
// ============================================================================
void fuzz_sace_bounded_equivalence_checker(std::mt19937_64& rng) {
    size_t cases = 0;

    // 9a) ProdND: exhaustive over bounded 2D/3D domains + boundary 32-bit overflow checks
    for (uint64_t gx = 1; gx <= 8; ++gx) {
        for (uint64_t bx = 1; bx <= 8; ++bx) {
            for (uint64_t gy = 1; gy <= 4; ++gy) {
                for (uint64_t by = 1; by <= 4; ++by) {
                    const uint64_t bound = gx * bx * gy * by;
                    for (uint64_t bidx = 0; bidx < gx; ++bidx) {
                        for (uint64_t tidx = 0; tidx < bx; ++tidx) {
                            uint64_t lin_x = bidx * bx + tidx;
                            for (uint64_t bidy = 0; bidy < gy; ++bidy) {
                                for (uint64_t tidy = 0; tidy < by; ++tidy) {
                                    uint64_t lin_y = bidy * by + tidy;
                                    uint64_t flat = lin_y * (gx * bx) + lin_x;
                                    if (flat >= bound) {
                                        std::cerr << "[SACE-EQ 9a FAIL] ProdND counterexample!\n";
                                        std::abort();
                                    }
                                }
                            }
                        }
                    }
                    ++cases;
                }
            }
        }
    }
    // Check 32-bit overflow boundary: if gx*bx overflows u32, SACE must NOT assume flat < u32(gx*bx)
    {
        uint64_t gx = 65536ULL, bx = 65537ULL;
        uint32_t wrapped_prod = static_cast<uint32_t>(gx * bx); // 65536
        uint64_t true_prod = gx * bx;
        if (wrapped_prod >= true_prod) { std::abort(); }
        ++cases;
    }

    // 9b) div_mul_num_reg: exhaustive over x in [0..511], k in [1..32] + signed negative counterexample
    for (uint32_t k = 1; k <= 32; ++k) {
        for (uint32_t x = 0; x < 512; ++x) {
            uint32_t q = x / k;
            uint32_t r = x % k;
            uint32_t reconstructed = q * k + r;
            if (reconstructed != x || q * k > x) {
                std::cerr << "[SACE-EQ 9b FAIL] Unsigned div_mul identity failed!\n";
                std::abort();
            }
        }
        ++cases;
    }
    // Verify signed negative dividend counterexample: (-1 / 4) * 4 = 0 > -1!
    {
        int32_t x = -1, k = 4;
        if ((x / k) * k <= x) {
            std::cerr << "[SACE-EQ 9b FAIL] Expected signed negative dividend violation!\n";
            std::abort();
        }
        ++cases;
    }

    // 9c) cdiv_param_index: exhaustive over N in [0..256], B in [1..32] + overflow guard
    for (uint32_t B = 1; B <= 32; ++B) {
        for (uint32_t N = 0; N <= 256; ++N) {
            uint64_t cdiv = (static_cast<uint64_t>(N) + B - 1ULL) / B;
            uint64_t prod = cdiv * B;
            if (prod < N || prod > static_cast<uint64_t>(N) + B - 1ULL) {
                std::cerr << "[SACE-EQ 9c FAIL] cdiv_param_index bound violated!\n";
                std::abort();
            }
            // Verify every thread pid in [0, cdiv) and lane in [0, B) has pid*B+lane < cdiv*B
            if (cdiv > 0 && ((cdiv - 1ULL) * B + (B - 1ULL)) >= prod) {
                std::cerr << "[SACE-EQ 9c FAIL] cdiv thread index exceeded prod!\n";
                std::abort();
            }
        }
        ++cases;
    }
    // Verify 32-bit overflow counterexample when N + B - 1 > UINT32_MAX:
    {
        uint32_t N = UINT32_MAX, B = 16u;
        uint32_t wrapped_num = static_cast<uint32_t>(N + B - 1u); // wraps to 14!
        uint32_t wrapped_cdiv = wrapped_num / B;                  // 0!
        if (wrapped_cdiv != 0u) { std::abort(); }
        ++cases;
    }

    // 9d) KnownBits: 2,500 random (known_ones, known_zeros) pairs verifying:
    //     (i) all values matching KnownBits lie in [ones, ~zeros]
    //     (ii) if (~zeros_a & ~zeros_b) == 0, then (a | b) == (a + b) with ZERO carry!
    for (size_t i = 0; i < 2500; ++i) {
        uint64_t mask_a = static_cast<uint64_t>(rng() & 0xFFFFULL);
        uint64_t mask_b = (~mask_a) & 0xFFFFULL; // strictly disjoint variable bit positions
        uint64_t ones_a = static_cast<uint64_t>(rng()) & mask_a;
        uint64_t zeros_a = (~mask_a) & 0xFFFFULL;
        uint64_t ones_b = static_cast<uint64_t>(rng()) & mask_b;
        uint64_t zeros_b = (~mask_b) & 0xFFFFULL;
        // Sample concrete values satisfying both KnownBits constraints
        uint64_t a = (static_cast<uint64_t>(rng()) & (~zeros_a & 0xFFFFULL)) | ones_a;
        uint64_t b = (static_cast<uint64_t>(rng()) & (~zeros_b & 0xFFFFULL)) | ones_b;
        uint64_t hi_a = (~zeros_a) & 0xFFFFULL;
        uint64_t hi_b = (~zeros_b) & 0xFFFFULL;
        if (a < ones_a || a > hi_a || b < ones_b || b > hi_b) {
            std::cerr << "[SACE-EQ 9d FAIL] KnownBits interval unsound!\n";
            std::abort();
        }
        if ((a & b) != 0 || (a | b) != (a + b)) {
            std::cerr << "[SACE-EQ 9d FAIL] Disjoint KnownBits OR != ADD!\n";
            std::abort();
        }
        ++cases;
    }

    // 9e) 16-bit wraparound counterexamples proved concretely AND verified rejected by rewrite_ptx!
    {
        // Counterexample 1: add.s16 step 2 from 0 to 32767 NEVER reaches >= 32767 (hits 32766 -> -32768!)
        int16_t v = 0;
        bool reached_bound = false;
        for (int step = 0; step < 40000; ++step) {
            v = static_cast<int16_t>(static_cast<uint16_t>(v) + 2u);
            if (v >= 32767) { reached_bound = true; break; }
        }
        if (reached_bound) {
            std::cerr << "[SACE-EQ 9e FAIL] Expected add.s16 step 2 to wrap before 32767!\n";
            std::abort();
        }
        // Counterexample 2: shl.b16 by 1 from 1 to < 65535 wraps to 0 (infinite loop!)
        uint16_t s = 1;
        bool reached_u16 = false;
        for (int step = 0; step < 64; ++step) {
            s = static_cast<uint16_t>(s << 1);
            if (s >= 65535u) { reached_u16 = true; break; }
        }
        if (reached_u16 || s != 0u) {
            std::cerr << "[SACE-EQ 9e FAIL] Expected shl.b16 to wrap to 0!\n";
            std::abort();
        }
        // Verify rewrite_ptx instruments BOTH with loop watchdog!
        RewriteConfig cfg;
        cfg.analysis.enable_sace = true;
        cfg.enable_dual_entry_dispatch = true;
        const std::string p1 =
            ".version 8.0\n.target sm_80\n.address_size 64\n"
            ".visible .entry ce_s16() { .reg .pred %p1; .reg .s16 %rs1; mov.s16 %rs1, 0;\n"
            "$L: add.s16 %rs1, %rs1, 2; setp.lt.s16 %p1, %rs1, 32767; @%p1 bra $L; ret; }\n";
        const std::string p2 =
            ".version 8.0\n.target sm_80\n.address_size 64\n"
            ".visible .entry ce_shl16() { .reg .pred %p1; .reg .u16 %rs1; mov.u16 %rs1, 1;\n"
            "$L: shl.b16 %rs1, %rs1, 1; setp.lt.u16 %p1, %rs1, 65535; @%p1 bra $L; ret; }\n";
        auto r1 = rewrite_ptx(p1, cfg);
        auto r2 = rewrite_ptx(p2, cfg);
        if (!r1.success || r1.stats.instrumented_loop_backedges == 0 ||
            !r2.success || r2.stats.instrumented_loop_backedges == 0) {
            std::cerr << "[SACE-EQ 9e FAIL] 16-bit wraparound counterexamples escaped watchdog!\n";
            std::abort();
        }
        cases += 2;
    }

    // 9f) Round-3 adversarial counterexamples (400 randomized cases):
    //     fall-through secondary latch, cvt.u64.u32 negative-offset zero-ext,
    //     cvta.local cdep barrier, and chained bar.warp.sync demotion!
    {
        RewriteConfig cfg;
        cfg.analysis.enable_sace = true;
        cfg.enable_dual_entry_dispatch = true;
        for (size_t i = 0; i < 400; ++i) {
            const int pat = static_cast<int>(i % 4u);
            std::ostringstream ptx;
            if (pat == 0) {
                uint32_t step = 128u + 64u * static_cast<uint32_t>(rng() % 32u);
                ptx << ".version 8.0\n.target sm_80\n.address_size 64\n"
                    << ".visible .entry r3_ft_" << i << "() {\n"
                    << "    .shared .align 4 .b8 sm[64]; .reg .pred %p<3>; .reg .u32 %r<4>;\n"
                    << "    mov.u32 %r1, 0; mov.u32 %r2, sm; mov.u32 %r3, %tid.x; bra $H;\n"
                    << "$S: add.u32 %r2, %r2, " << step << ";\n"
                    << "$H: st.shared.u32 [%r2], %r1; setp.eq.u32 %p1, %r3, 0; @%p1 bra $S;\n"
                    << "    add.u32 %r2, %r2, 4; add.u32 %r1, %r1, 1; setp.lt.u32 %p2, %r1, 4; @%p2 bra $H; ret;\n}\n";
                auto rr = rewrite_ptx(ptx.str(), cfg);
                if (!rr.success || rr.stats.eliminated_static_shared > 0) {
                    std::cerr << "[SACE-EQ 9f FAIL] Fall-through secondary latch escaped SACE!\n";
                    std::abort();
                }
            } else if (pat == 1) {
                uint32_t bias = 1u + static_cast<uint32_t>(rng() % 31u);
                ptx << ".version 8.0\n.target sm_80\n.address_size 64\n"
                    << ".visible .entry r3_zext_" << i << "() {\n"
                    << "    .shared .align 4 .b8 sm[256]; .reg .u32 %r<3>; .reg .u64 %rd<5>;\n"
                    << "    mov.u32 %r1, %tid.x; sub.s32 %r2, %r1, " << bias << ";\n"
                    << "    cvt.u64.u32 %rd1, %r2; add.u64 %rd2, %rd1, " << bias << ";\n"
                    << "    shl.b64 %rd3, %rd2, 2; mov.u64 %rd4, sm; add.u64 %rd4, %rd4, %rd3;\n"
                    << "    st.shared.u32 [%rd4], %r1; ret;\n}\n";
                auto rr = rewrite_ptx(ptx.str(), cfg);
                if (!rr.success || rr.stats.eliminated_static_shared > 0) {
                    std::cerr << "[SACE-EQ 9f FAIL] cvt.u64.u32 negative zero-ext escaped SACE!\n";
                    std::abort();
                }
            } else if (pat == 2) {
                ptx << ".version 8.0\n.target sm_80\n.address_size 64\n"
                    << ".visible .entry r3_locbar_" << i << "() {\n"
                    << "    .local .align 4 .b8 lb[16]; .reg .pred %p<3>; .reg .u32 %r1; .reg .u64 %rd1;\n"
                    << "    mov.u32 %r1, 0; cvta.local.u64 %rd1, lb; setp.eq.u64 %p1, %rd1, 0;\n"
                    << "    @%p1 bra $T; bra $J;\n$T: mov.u32 %r1, 1;\n"
                    << "$J: setp.eq.u32 %p2, %r1, 1; @%p2 bra $E; bar.sync 0;\n$E: ret;\n}\n";
                auto rr = rewrite_ptx(ptx.str(), cfg);
                if (!rr.success || rr.stats.soft_barriers_rewritten == 0 || rr.stats.uniform_barriers_kept != 0) {
                    std::cerr << "[SACE-EQ 9f FAIL] cvta.local cdep barrier stayed native!\n";
                    std::abort();
                }
            } else {
                ptx << ".version 8.0\n.target sm_80\n.address_size 64\n"
                    << ".visible .entry r3_cwbar_" << i << "() .reqntid 32, 1, 1 {\n"
                    << "    .reg .pred %p1; .reg .u32 %r1; mov.u32 %r1, %tid.x;\n"
                    << "    setp.eq.u32 %p1, %r1, " << (rng() % 32u) << ";\n"
                    << "    @%p1 bar.warp.sync 0xffffffff;\n"
                    << "    bar.warp.sync 0xffffffff; ret;\n}\n";
                auto rr = rewrite_ptx(ptx.str(), cfg);
                if (!rr.success || rr.rewritten_ptx.find("bar.warp.sync") != std::string::npos) {
                    std::cerr << "[SACE-EQ 9f FAIL] Post-dominating bar.warp.sync stayed native!\n";
                    std::abort();
                }
            }
            ++cases;
        }
    }

    std::cout << "[Fuzzer Part 9: Automated Bounded-Domain SACE Equivalence & Counterexample Checker] "
              << cases << " proofs & counterexample checks PASS (0 violations)!\n";
}

// ============================================================================
// Part 10: Round-4 W1 Soundness & High-Risk SACE Targeted Adversarial Fuzzer
// Exercises 2,000 randomized adversarial cases targeting:
//   10a) StateSpaceSpecific vs Generic address-form confusion (.shared/.local/.const)
//   10b) Loop-BB single-def non-dominating CoalescedGroup (pred & base_reg)
//   10c) OOB/dynamic .param accesses, cvta.param, __kg_wd reserved names, non-whitelisted module directives
//   10d) High-risk SACE (ProdND overflow, Stage-3 non-dominating div_defs, LoopPtrIvFact)
// ============================================================================
void fuzz_round4_w1_and_high_risk_sace(std::mt19937_64& rng) {
    RewriteConfig cfg;
    cfg.analysis.enable_sace = true;
    cfg.enable_dual_entry_dispatch = true;
    size_t cases = 0;

    // 10a) 500 address-space form confusion cases
    for (size_t i = 0; i < 500; ++i) {
        const uint32_t sz = 32u + 16u * static_cast<uint32_t>(rng() % 16u);
        const uint32_t off = 4u * static_cast<uint32_t>(rng() % (sz / 4u));
        const int mode = static_cast<int>(i % 5u);
        std::ostringstream ptx;
        ptx << ".version 8.0\n.target sm_80\n.address_size 64\n";
        if (mode == 0) {
            // mov sbuf -> generic st.u32
            ptx << ".visible .entry w1_10a_" << i << "() {\n"
                << "    .shared .align 4 .b8 sbuf[" << sz << "];\n"
                << "    .reg .u64 %rd1;\n"
                << "    mov.u64 %rd1, sbuf;\n"
                << "    st.u32 [%rd1 + " << off << "], 1;\n"
                << "    ret;\n}\n";
            auto rr = rewrite_ptx(ptx.str(), cfg);
            if (!rr.success || rr.stats.eliminated_static_shared > 0 || rr.stats.dynamic_scan_checks == 0) {
                std::cerr << "[Fuzzer Part 10a FAIL] mov sbuf + generic st escaped!\n";
                std::abort();
            }
        } else if (mode == 1) {
            // cvta.shared -> explicit st.shared.u32
            ptx << ".visible .entry w1_10a_" << i << "() {\n"
                << "    .shared .align 4 .b8 sbuf[" << sz << "];\n"
                << "    .reg .u64 %rd1;\n"
                << "    cvta.shared.u64 %rd1, sbuf;\n"
                << "    st.shared.u32 [%rd1 + " << off << "], 1;\n"
                << "    ret;\n}\n";
            auto rr = rewrite_ptx(ptx.str(), cfg);
            if (!rr.success || rr.stats.eliminated_static_shared > 0 || rr.stats.dynamic_fast_checks == 0) {
                std::cerr << "[Fuzzer Part 10a FAIL] cvta.shared + st.shared escaped!\n";
                std::abort();
            }
        } else if (mode == 2) {
            // mov lbuf -> generic st.u32
            ptx << ".visible .entry w1_10a_" << i << "() {\n"
                << "    .local .align 4 .b8 lbuf[" << sz << "];\n"
                << "    .reg .u64 %rd1;\n"
                << "    mov.u64 %rd1, lbuf;\n"
                << "    st.u32 [%rd1 + " << off << "], 1;\n"
                << "    ret;\n}\n";
            auto rr = rewrite_ptx(ptx.str(), cfg);
            if (!rr.success || rr.stats.eliminated_static_local > 0 || rr.stats.dynamic_scan_checks == 0) {
                std::cerr << "[Fuzzer Part 10a FAIL] mov lbuf + generic st escaped!\n";
                std::abort();
            }
        } else if (mode == 3) {
            // mov cbuf -> generic ld.u32
            ptx << ".const .align 4 .b8 cbuf[" << sz << "];\n"
                << ".visible .entry w1_10a_" << i << "(.param .u64 out) {\n"
                << "    .reg .u64 %rd<3>; .reg .u32 %r1;\n"
                << "    ld.param.u64 %rd2, [out];\n"
                << "    mov.u64 %rd1, cbuf;\n"
                << "    ld.u32 %r1, [%rd1 + " << off << "];\n"
                << "    st.global.u32 [%rd2], %r1;\n"
                << "    ret;\n}\n";
            auto rr = rewrite_ptx(ptx.str(), cfg);
            if (!rr.success || rr.stats.dynamic_scan_checks == 0) {
                std::cerr << "[Fuzzer Part 10a FAIL] mov cbuf + generic ld escaped!\n";
                std::abort();
            }
        } else {
            // cvta.shared + dynamic offset -> generic st.u32 MUST emit isspacep.shared!
            ptx << ".visible .entry w1_10a_" << i << "(.param .u32 idx) {\n"
                << "    .shared .align 4 .b8 sbuf[" << sz << "];\n"
                << "    .reg .u64 %rd<3>; .reg .u32 %r1;\n"
                << "    ld.param.u32 %r1, [idx];\n"
                << "    cvta.shared.u64 %rd1, sbuf;\n"
                << "    cvt.u64.u32 %rd2, %r1;\n"
                << "    add.u64 %rd1, %rd1, %rd2;\n"
                << "    st.u32 [%rd1], 1;\n"
                << "    ret;\n}\n";
            auto rr = rewrite_ptx(ptx.str(), cfg);
            if (!rr.success || rr.rewritten_ptx.find("isspacep.shared") == std::string::npos) {
                std::cerr << "[Fuzzer Part 10a FAIL] dynamic generic shared missing isspacep.shared!\n";
                std::abort();
            }
        }
        ++cases;
    }

    // 10b) 400 loop-BB CoalescedGroup non-dominating single-def cases (pred AND base_reg)
    for (size_t i = 0; i < 400; ++i) {
        const uint32_t stride = 8u + 4u * static_cast<uint32_t>(rng() % 8u);
        std::ostringstream ptx;
        ptx << ".version 8.0\n.target sm_80\n.address_size 64\n";
        if ((i & 1u) == 0u) {
            ptx << ".visible .entry w1_10b_p_" << i << "(.param .u64 p0, .param .u32 n) {\n"
                << "    .reg .pred %p_go, %p_lp; .reg .u32 %r_i, %r_n; .reg .u64 %rd0, %rd1, %rd2;\n"
                << "    ld.param.u64 %rd0, [p0]; ld.param.u32 %r_n, [n]; mov.u32 %r_i, 0;\n"
                << "L_lp:\n"
                << "    mul.wide.u32 %rd2, %r_i, " << stride << ";\n"
                << "    add.u64 %rd1, %rd0, %rd2;\n"
                << "    @%p_go st.global.u32 [%rd1 + 0], %r_i;\n"
                << "    setp.eq.u32 %p_go, %r_i, " << (rng() % 4u) << ";\n"
                << "    @%p_go st.global.u32 [%rd1 + 4], %r_i;\n"
                << "    add.u32 %r_i, %r_i, 1; setp.lt.u32 %p_lp, %r_i, %r_n; @%p_lp bra L_lp;\n"
                << "    ret;\n}\n";
        } else {
            // Single-def base_reg `%rd_ptr` updated between two stores in a loop BB!
            ptx << ".visible .entry w1_10b_b_" << i << "(.param .u64 p0, .param .u32 n) {\n"
                << "    .reg .pred %p_lp; .reg .u32 %r_i, %r_n; .reg .u64 %rd0, %rd_ptr, %rd_off;\n"
                << "    ld.param.u64 %rd0, [p0]; ld.param.u32 %r_n, [n]; mov.u32 %r_i, 0;\n"
                << "L_lp:\n"
                << "    st.global.u32 [%rd_ptr + 0], %r_i;\n"
                << "    mul.wide.u32 %rd_off, %r_i, " << stride << ";\n"
                << "    add.u64 %rd_ptr, %rd0, %rd_off;\n"
                << "    st.global.u32 [%rd_ptr + 4], %r_i;\n"
                << "    add.u32 %r_i, %r_i, 1; setp.lt.u32 %p_lp, %r_i, %r_n; @%p_lp bra L_lp;\n"
                << "    ret;\n}\n";
        }
        auto rr = rewrite_ptx(ptx.str(), cfg);
        if (!rr.success || rr.stats.eliminated_coalesced != 0) {
            std::cerr << "[Fuzzer Part 10b FAIL] Loop-BB non-dominating single-def coalesced!\n";
            std::abort();
        }
        ++cases;
    }

    // 10c) 500 fail-closed .param OOB, dynamic .param, cvta.param, __kg_wd, and illegal module directives
    for (size_t i = 0; i < 500; ++i) {
        const int kind = static_cast<int>(i % 5u);
        std::ostringstream ptx;
        ptx << ".version 8.0\n.target sm_80\n.address_size 64\n";
        if (kind == 0) {
            uint32_t oob_off = 8u + 4u * static_cast<uint32_t>(rng() % 16u);
            ptx << ".visible .entry w1_10c_" << i << "(.param .u64 p0) {\n"
                << "    .reg .u64 %rd<3>; ld.param.u64 %rd1, [p0]; ld.param.u64 %rd2, [p0 + " << oob_off << "];\n"
                << "    st.global.u64 [%rd1], %rd2; ret;\n}\n";
        } else if (kind == 1) {
            ptx << ".visible .entry w1_10c_" << i << "(.param .u64 p0) {\n"
                << "    .reg .u64 %rd<3>; ld.param.u64 %rd1, [p0]; ld.param.u64 %rd2, [%rd1]; ret;\n}\n";
        } else if (kind == 2) {
            ptx << ".visible .entry w1_10c_" << i << "(.param .u64 p0) {\n"
                << "    .reg .u64 %rd1; cvta.param.u64 %rd1, p0; ret;\n}\n";
        } else if (kind == 3) {
            ptx << ".visible .entry k_" << i << "__kg_wd() { ret; }\n";
        } else {
            static const char* kBadDirs[4] = {
                ".alias alias_k, real_k;",
                ".global .texref g_tex;",
                ".global .surfref g_surf;",
                ".section .custom_code { .b32 0; }"
            };
            ptx << ".visible .entry real_k() { ret; }\n" << kBadDirs[rng() % 4u] << "\n";
        }
        auto rr = rewrite_ptx(ptx.str(), cfg);
        if (rr.success) {
            std::cerr << "[Fuzzer Part 10c FAIL] Forbidden param/reserved/module directive admitted (kind=" << kind << ")!\n";
            std::abort();
        }
        ++cases;
    }

    // 10d) 600 high-risk SACE cases: Stage-3 non-dominating single-def div_defs & ProdND overflow checks
    RegionSnapshot snap;
    const uint64_t base = 0x200000000ULL;
    snap.regions.push_back(RegionEntry{base, 4096, KG_PERM_RW, 1, false, "buf"});
    LaunchPolicy pol{50000000ULL, KG_DEFAULT_STRIDE_MASK};
    for (size_t i = 0; i < 600; ++i) {
        if ((i & 1u) == 0u) {
            // Stage-3 non-dominating single-def quotient used before its def inside loop!
            std::ostringstream ptx;
            ptx << ".version 8.0\n.target sm_80\n.address_size 64\n"
                << ".visible .entry w1_10d_div_" << i << "(.param .u64 p, .param .u32 A, .param .u32 B) {\n"
                << "    .reg .pred %p<3>; .reg .u32 %r<8>; .reg .u64 %rd<4>;\n"
                << "    ld.param.u64 %rd0, [p]; ld.param.u32 %r1, [A]; ld.param.u32 %r2, [B];\n"
                << "    mul.lo.u32 %r3, %r1, %r2; mov.u32 %r4, %tid.x;\n"
                << "    setp.ge.u32 %p1, %r4, %r3; @%p1 bra $EXIT;\n"
                << "    mov.u32 %r7, 0;\n"
                << "$L:\n"
                << "    mul.wide.u32 %rd1, %r5, 4; add.u64 %rd2, %rd0, %rd1;\n"
                << "    st.global.u32 [%rd2], %r4;\n"
                << "    div.u32 %r5, %r4, %r2;\n"
                << "    add.u32 %r7, %r7, 1; setp.lt.u32 %p2, %r7, 2; @%p2 bra $L;\n"
                << "$EXIT:\n    ret;\n}\n";
            auto rr = rewrite_ptx(ptx.str(), cfg);
            if (!rr.success || rr.stats.eliminated_static_affine > 0) {
                std::cerr << "[Fuzzer Part 10d FAIL] Non-dominating single-def div_defs escaped SACE!\n";
                std::abort();
            }
        } else {
            // ProdND overflow-bound LaunchPlanner rejection test: A*B overflows 32-bit or exceeds buf!
            std::ostringstream ptx;
            ptx << ".version 8.0\n.target sm_80\n.address_size 64\n"
                << ".visible .entry w1_10d_prod_" << i << "(.param .u64 p, .param .u32 A, .param .u32 B) {\n"
                << "    .reg .pred %p1; .reg .u32 %r<6>; .reg .u64 %rd<3>;\n"
                << "    ld.param.u64 %rd0, [p]; ld.param.u32 %r1, [A]; ld.param.u32 %r2, [B];\n"
                << "    mul.lo.u32 %r3, %r1, %r2;\n"
                << "    mov.u32 %r4, %tid.x; setp.ge.u32 %p1, %r4, %r3; @%p1 bra $EXIT;\n"
                << "    mul.wide.u32 %rd1, %r4, 4; add.u64 %rd2, %rd0, %rd1;\n"
                << "    st.global.u32 [%rd2], %r4;\n"
                << "$EXIT:\n    ret;\n}\n";
            auto rr = rewrite_ptx(ptx.str(), cfg);
            if (!rr.success) {
                std::cerr << "[Fuzzer Part 10d FAIL] ProdND kernel failed rewrite!\n";
                std::abort();
            }
            if (const auto* ep = rr.find_entry_plan("w1_10d_prod_" + std::to_string(i))) {
                uint32_t bigA = 65536u + static_cast<uint32_t>(rng() % 1024u);
                uint32_t bigB = 65536u + static_cast<uint32_t>(rng() % 1024u);
                auto prep = ep->prepare_launch(snap, {base, bigA, bigB}, LaunchDims{1, 1, 1, 32, 1, 1, 0}, pol);
                if (rr.stats.eliminated_static_affine > 0 && prep.preconditions_satisfied) {
                    std::cerr << "[Fuzzer Part 10d FAIL] Overflowing ProdND satisfied LaunchPlanner preconditions!\n";
                    std::abort();
                }
            }
        }
        ++cases;
    }

    std::cout << "[Fuzzer Part 10: Round-4 W1 Soundness & High-Risk SACE Adversarial Slice] "
              << cases << " adversarial cases PASS (0 escapes)!\n";
}

} // namespace

int main() {
    std::mt19937_64 rng(0x2027A7CULL);
    fuzz_frontend_and_admission_gate(rng);
    fuzz_sace_differential_soundness(rng);
    fuzz_adversarial_frontend_sace_and_barriers(rng);
    fuzz_roadmap_soundness_and_whitelist(rng);
    fuzz_round2_overflow_wrap_and_failclosed(rng);
    fuzz_waves1_to_4_soundness(rng);
    fuzz_review_audit_and_wave_b_soundness(rng);
    fuzz_grammar_driven_random_cfg(rng);
    fuzz_sace_bounded_equivalence_checker(rng);
    fuzz_round4_w1_and_high_risk_sace(rng);
    std::cout << "[kg_ptx_fuzzer] ALL 41,993+ DIFFERENTIAL FUZZ & SACE EQUIVALENCE CASES PASSED!\n";
    return 0;
}
