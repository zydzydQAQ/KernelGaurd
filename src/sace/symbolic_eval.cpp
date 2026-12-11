#include "sace_internal.hpp"

#include <algorithm>
#include <climits>
#include <cstdlib>
#include <functional>

namespace kernelguard {

bool safe_add_i64(int64_t a, int64_t b, int64_t& out) {
    __int128 sum = static_cast<__int128>(a) + static_cast<__int128>(b);
    if (sum < static_cast<__int128>(INT64_MIN) || sum > static_cast<__int128>(INT64_MAX)) return false;
    out = static_cast<int64_t>(sum);
    return true;
}

bool safe_mul_i64(int64_t a, int64_t b, int64_t& out) {
    __int128 prod = static_cast<__int128>(a) * static_cast<__int128>(b);
    if (prod < static_cast<__int128>(INT64_MIN) || prod > static_cast<__int128>(INT64_MAX)) return false;
    out = static_cast<int64_t>(prod);
    return true;
}

bool is_special_thread_varying(const std::string& reg) {
    return reg.rfind("%tid", 0) == 0 ||
           reg.rfind("%laneid", 0) == 0 ||
           reg.rfind("%warpid", 0) == 0 ||
           reg.rfind("%lanemask", 0) == 0;
}

bool is_special_cta_uniform_nonneg(const std::string& reg) {
    return reg.rfind("%ctaid", 0) == 0 ||
           reg.rfind("%ntid", 0) == 0 ||
           reg.rfind("%nctaid", 0) == 0 ||
           reg == "%gridid" ||
           reg == "%dynamic_smem_size" ||
           reg == "%total_smem_size" ||
           reg == "%nwarpid";
}

bool is_inherently_non_uniform_inst(const PtxStmt& st) {
    if (st.mem.kind == PtxMemKind::Atomic) return true;
    // W1.3 Soundness: non-.param/.const loads (ld.shared, ld.global, ld.local, generic ld)
    // can observe racy concurrent writes across warps/CTAs -> conservatively non-uniform!
    if (st.mem.kind == PtxMemKind::Load &&
        st.mem.space != PtxSpace::Param && st.mem.space != PtxSpace::Const) {
        return true;
    }
    if (st.mem.space == PtxSpace::Local) return true;
    if (st.base_opcode == "cvta") {
        for (const auto& m : st.modifiers) {
            if (m == "local") return true;
        }
    }
    if (st.base_opcode == "shfl" || st.base_opcode == "activemask" ||
        st.base_opcode == "match" || st.base_opcode == "call" ||
        st.base_opcode == "vote" || st.base_opcode == "redux" ||
        st.base_opcode == "elect" || st.base_opcode == "nanosleep" ||
        st.base_opcode == "mma" || st.base_opcode == "wmma" ||
        st.base_opcode == "movmatrix" || st.base_opcode == "ldmatrix" ||
        st.base_opcode == "stmatrix" || st.base_opcode == "wgmma") {
        return true;
    }
    for (const auto& m : st.modifiers) {
        if (m == "volatile" || m == "acquire" || m == "relaxed" || m == "cv" || m == "cg") return true;
    }
    return false;
}

namespace {

int64_t next_bitmask(int64_t m) {
    if (m <= 0) return 0;
    uint64_t u = static_cast<uint64_t>(m);
    if (u >= (1ULL << 30)) return (1LL << 31) - 1;
    uint64_t mask = 1;
    while (mask < u) mask = (mask << 1) | 1ULL;
    return static_cast<int64_t>(mask);
}

inline uint32_t align_from_zero_bits(uint32_t kz) {
    uint32_t shift = 0;
    while (shift < 12u && ((kz >> shift) & 1u) != 0u) ++shift;
    return 1u << shift;
}

// Sound KnownBits inference from [0, max_val] range & power-of-2 alignment factor on pure integer values
inline void refine_known_zero_bits_from_range(SymbolicExpr& e) {
    if (e.prov != RegProvenanceKind::Unknown) return;
    if (e.has_const_range && e.min_val >= 0 && e.max_val <= 0x7FFFFFFFLL) {
        e.known_zero_bits |= ~static_cast<uint32_t>(next_bitmask(e.max_val));
    }
    if (e.known_align_mult > 1u && (e.known_align_mult & (e.known_align_mult - 1u)) == 0u) {
        e.known_zero_bits |= (e.known_align_mult - 1u);
    }
    uint32_t zb_align = align_from_zero_bits(e.known_zero_bits);
    if (zb_align > e.known_align_mult) {
        e.known_align_mult = zb_align;
    }
}


bool can_propagate_tid_affine(int64_t cx, int64_t cy, int64_t cz,
                              int64_t min_e, int64_t max_e, bool is32) {
    const int64_t coeff_lim = is32 ? 1048576LL : (1LL << 36);
    const int64_t extra_lim = is32 ? 0x1FFFFFFFLL : (1LL << 46);
    const int64_t total_lim = is32 ? 0x7FFFFFFFLL : (1LL << 48);
    if (std::abs(cx) > coeff_lim || std::abs(cy) > coeff_lim || std::abs(cz) > coeff_lim) return false;
    if (std::abs(min_e) > extra_lim || std::abs(max_e) > extra_lim) return false;
    int64_t max_abs_tid = 1023LL * (std::abs(cx) + std::abs(cy) + std::abs(cz));
    int64_t max_abs_extra = std::max(std::abs(min_e), std::abs(max_e));
    return (max_abs_tid + max_abs_extra) <= total_lim;
}

bool is_special_nonneg(const std::string& reg) {
    return is_special_thread_varying(reg) || is_special_cta_uniform_nonneg(reg);
}

bool is_float_ptx_op(const PtxStmt& st) {
    for (const auto& m : st.modifiers) {
        if (m == "f16" || m == "bf16" || m == "f32" || m == "f64" ||
            m == "f16x2" || m == "bf16x2" ||
            m == "rn" || m == "rz" || m == "rm" || m == "rp" ||
            m == "approx" || m == "ftz") {
            return true;
        }
    }
    return false;
}

bool is_mul_hi_op(const PtxStmt& st) {
    for (const auto& m : st.modifiers) {
        if (m == "hi") return true;
    }
    return false;
}

bool is_sub32_int_op(const PtxStmt& st) {
    for (const auto& m : st.modifiers) {
        if (m == "s16" || m == "u16" || m == "b16" ||
            m == "s8"  || m == "u8"  || m == "b8") {
            return true;
        }
    }
    return false;
}

bool is_32bit_narrow_int_op(const PtxStmt& st) {
    for (const auto& m : st.modifiers) {
        if (m == "wide" || m == "u64" || m == "s64" || m == "b64") return false;
    }
    for (const auto& m : st.modifiers) {
        if (m == "u32" || m == "s32" || m == "b32") {
            return true;
        }
    }
    return false;
}

bool is_signed_32bit_op(const PtxStmt& st) {
    for (const auto& m : st.modifiers) {
        if (m == "s32" || m == "s16" || m == "s8") return true;
    }
    return false;
}

int64_t normalize_const_for_op(int64_t v, const PtxStmt& st) {
    if (is_signed_32bit_op(st) && v >= 0x80000000LL && v <= 0xFFFFFFFFLL) {
        return static_cast<int64_t>(static_cast<int32_t>(static_cast<uint32_t>(v)));
    }
    return v;
}

int ptx_type_bits(const std::string& t) {
    if (t == "u8" || t == "s8" || t == "b8") return 8;
    if (t == "u16" || t == "s16" || t == "b16" || t == "f16" || t == "bf16") return 16;
    if (t == "u32" || t == "s32" || t == "b32" || t == "f32") return 32;
    if (t == "u64" || t == "s64" || t == "b64" || t == "f64") return 64;
    return 0;
}

bool is_ptx_float_type_tok(const std::string& t) {
    return t == "f16" || t == "bf16" || t == "f32" || t == "f64" || t == "f16x2" || t == "bf16x2";
}

bool is_ptx_unsigned_type_tok(const std::string& t) {
    return t == "u8" || t == "u16" || t == "u32" || t == "u64";
}

void parse_cvt_types(const PtxStmt& st, std::string& dtype, std::string& stype) {
    dtype.clear();
    stype.clear();
    for (const auto& m : st.modifiers) {
        if (ptx_type_bits(m) > 0) {
            if (dtype.empty()) dtype = m;
            else if (stype.empty()) { stype = m; break; }
        }
    }
}

void init_special_exprs(const PtxFunction& fn,
                        std::unordered_map<std::string, SymbolicExpr>& exprs) {
    auto add_tid = [&](const std::string& name, int axis, uint32_t req_bound, uint32_t max_total_bound) {
        SymbolicExpr e;
        e.is_known_nonneg = true;
        e.is_cta_uniform = false;
        e.is_warp_uniform = false;
        e.is_tid_affine = true;
        e.is_gb_affine = true;
        e.gb_tid_coeff[axis] = 1;
        e.ub_factor_count = 1;
        e.ub_factors[0] = (axis == 0) ? KG_FACTOR_NTD_X : ((axis == 1) ? KG_FACTOR_NTD_Y : KG_FACTOR_NTD_Z);
        e.s32_ub.valid = true;
        if (axis == 0) { e.tid_x_coeff = 1; e.s32_ub.ub_bx = 1; }
        else if (axis == 1) { e.tid_y_coeff = 1; e.s32_ub.ub_by = 1; }
        else { e.tid_z_coeff = 1; e.s32_ub.ub_bz = 1; }
        if (req_bound > 0) {
            // Soundness: .reqntid nx, ny, nz enforces exact per-axis blockDim.{x,y,z} == reqntid.{x,y,z}.
            e.has_const_range = true;
            e.min_val = 0;
            e.max_val = static_cast<int64_t>(req_bound) - 1;
            e.s32_ub = s32_ub_const(static_cast<uint64_t>(req_bound - 1));
            e.known_zero_bits = ~static_cast<uint32_t>(next_bitmask(e.max_val));
        } else if (max_total_bound > 0) {
            // Soundness (PTX ISA): .maxntid nx, ny, nz ONLY bounds total CTA threads
            // (blockDim.x * blockDim.y * blockDim.z <= nx * ny * nz), NOT individual axes!
            // Thus each axis soundly satisfies 0 <= tid.{x,y,z} < max_total_bound, while s32_ub
            // stays symbolic (ub_bx/ub_by/ub_bz) so runtime blockDim.{x,y,z} is verified on host.
            e.has_const_range = true;
            e.min_val = 0;
            e.max_val = static_cast<int64_t>(max_total_bound) - 1;
            e.known_zero_bits = ~static_cast<uint32_t>(next_bitmask(e.max_val));
        }
        exprs[name] = e;
    };
    uint32_t maxntid_total = 0;
    if (fn.maxntid[0] > 0) {
        const uint64_t m0 = static_cast<uint64_t>(fn.maxntid[0]);
        const uint64_t m1 = static_cast<uint64_t>(std::max<uint32_t>(1u, fn.maxntid[1]));
        const uint64_t m2 = static_cast<uint64_t>(std::max<uint32_t>(1u, fn.maxntid[2]));
        if (m0 <= 2147483647ULL / m1 && (m0 * m1) <= 2147483647ULL / m2) {
            maxntid_total = static_cast<uint32_t>(m0 * m1 * m2);
        }
    }
    add_tid("%tid.x", 0, fn.reqntid[0], maxntid_total);
    add_tid("%tid.y", 1, fn.reqntid[1], maxntid_total);
    add_tid("%tid.z", 2, fn.reqntid[2], maxntid_total);

    {
        SymbolicExpr e;
        e.is_known_nonneg = true;
        e.is_cta_uniform = false;
        e.is_warp_uniform = false;
        e.has_const_range = true;
        e.min_val = 0;
        e.max_val = 31;
        e.is_tid_affine = true;
        e.tid_min_extra = 0;
        e.tid_max_extra = 31;
        e.s32_ub = s32_ub_const(31);
        e.known_zero_bits = ~31u;
        exprs["%laneid"] = e;
    }
    {
        SymbolicExpr e;
        e.is_known_nonneg = true;
        e.is_cta_uniform = false;
        e.is_warp_uniform = true;
        e.has_const_range = true;
        e.min_val = 0;
        e.max_val = 31;
        e.s32_ub = s32_ub_const(31);
        exprs["%warpid"] = e;
    }

    auto add_cta_sreg = [&](const char* r, uint64_t S32UpperBound::*fld, int cta_axis = -1) {
        SymbolicExpr e;
        e.is_known_nonneg = true;
        e.is_cta_uniform = true;
        e.is_warp_uniform = true;
        e.s32_ub.valid = true;
        e.s32_ub.*fld = 1;
        if (cta_axis >= 0 && cta_axis < 3) {
            e.is_gb_affine = true;
            e.gb_ctaid_coeff[cta_axis] = 1;
            e.ub_factor_count = 1;
            e.ub_factors[0] = (cta_axis == 0) ? KG_FACTOR_NCT_X
                                              : ((cta_axis == 1) ? KG_FACTOR_NCT_Y : KG_FACTOR_NCT_Z);
        }
        exprs[r] = e;
    };
    add_cta_sreg("%ctaid.x", &S32UpperBound::ub_gx, 0);
    add_cta_sreg("%ctaid.y", &S32UpperBound::ub_gy, 1);
    add_cta_sreg("%ctaid.z", &S32UpperBound::ub_gz, 2);
    add_cta_sreg("%ntid.x", &S32UpperBound::ub_bx);
    add_cta_sreg("%ntid.y", &S32UpperBound::ub_by);
    add_cta_sreg("%ntid.z", &S32UpperBound::ub_bz);
    add_cta_sreg("%nctaid.x", &S32UpperBound::ub_gx);
    add_cta_sreg("%nctaid.y", &S32UpperBound::ub_gy);
    add_cta_sreg("%nctaid.z", &S32UpperBound::ub_gz);

    if (fn.reqntid[0] > 0) {
        exprs["%ntid.x"].is_const = true;
        exprs["%ntid.x"].const_val = fn.reqntid[0];
        exprs["%ntid.x"].has_const_range = true;
        exprs["%ntid.x"].min_val = exprs["%ntid.x"].max_val = fn.reqntid[0];
        exprs["%ntid.x"].s32_ub = s32_ub_const(fn.reqntid[0]);
    }
    if (fn.reqntid[1] > 0) {
        exprs["%ntid.y"].is_const = true;
        exprs["%ntid.y"].const_val = fn.reqntid[1];
        exprs["%ntid.y"].has_const_range = true;
        exprs["%ntid.y"].min_val = exprs["%ntid.y"].max_val = fn.reqntid[1];
        exprs["%ntid.y"].s32_ub = s32_ub_const(fn.reqntid[1]);
    }
    if (fn.reqntid[2] > 0) {
        exprs["%ntid.z"].is_const = true;
        exprs["%ntid.z"].const_val = fn.reqntid[2];
        exprs["%ntid.z"].has_const_range = true;
        exprs["%ntid.z"].min_val = exprs["%ntid.z"].max_val = fn.reqntid[2];
        exprs["%ntid.z"].s32_ub = s32_ub_const(fn.reqntid[2]);
    }

    {
        SymbolicExpr e;
        e.prov = RegProvenanceKind::LocalStack;
        e.addr_form = AddrSpaceForm::StateSpaceSpecific;
        e.is_cta_uniform = false;
        e.is_warp_uniform = false;
        exprs["%SPL"] = e;
    }
    {
        SymbolicExpr e;
        e.prov = RegProvenanceKind::LocalStack;
        e.addr_form = AddrSpaceForm::Generic;
        e.is_cta_uniform = false;
        e.is_warp_uniform = false;
        exprs["%SP"] = e;
    }
}

} // namespace

SymbolicExpr lookup_symbolic_expr(
    const std::string& op,
    const std::unordered_map<std::string, SymbolicExpr>& exprs,
    const std::unordered_map<std::string, PtxSharedDecl>& shared_map) {
    std::string s = trim_ws(op);
    int64_t imm = 0;
    if (parse_ptx_int64(s, imm)) {
        SymbolicExpr e;
        e.is_const = true;
        e.const_val = imm;
        e.is_known_nonneg = (imm >= 0);
        if (imm >= 0 && imm <= 2147483647LL) {
            e.s32_ub = s32_ub_const(static_cast<uint64_t>(imm));
        }
        e.is_cta_uniform = true;
        e.is_warp_uniform = true;
        e.has_const_range = true;
        e.min_val = e.max_val = imm;
        e.is_tid_affine = true;
        e.tid_min_extra = imm;
        e.tid_max_extra = imm;
        e.known_align_mult = low_pow2_factor(imm);
        e.known_zero_bits = ~static_cast<uint32_t>(imm);
        return e;
    }
    auto it = exprs.find(s);
    if (it != exprs.end()) return it->second;
    auto sit = shared_map.find(s);
    if (sit != shared_map.end()) {
        SymbolicExpr e;
        e.prov = sit->second.is_extern ? RegProvenanceKind::DynamicShared : RegProvenanceKind::SharedSymbol;
        e.addr_form = AddrSpaceForm::StateSpaceSpecific;
        e.symbol_name = s;
        e.is_cta_uniform = true;
        e.is_warp_uniform = true;
        e.is_known_nonneg = true;
        e.byte_offset = 0;
        e.is_exact_const_offset = true;
        e.has_const_range = true;
        e.min_val = 0;
        e.max_val = 0;
        e.is_tid_affine = true;
        e.known_align_mult = std::min<uint32_t>(16u, sit->second.is_extern ? 16u : std::max<uint32_t>(1u, sit->second.align));
        e.offset_align_mult = 4096u;
        return e;
    }
    SymbolicExpr unk;
    if (!s.empty() && s[0] == '%') {
        // Soundness: unknown registers / special regs (%clock, %globaltimer, %smid, %pm*, uninit) are NOT CTA-uniform!
        unk.is_cta_uniform = is_special_cta_uniform_nonneg(s);
        unk.is_warp_uniform = unk.is_cta_uniform || (s == "%warpid");
    } else {
        unk.is_cta_uniform = true;
        unk.is_warp_uniform = true;
    }
    unk.is_known_nonneg = is_special_nonneg(s);
    return unk;
}

namespace {

struct Widen32Entry {
    std::string src;
    int def_bb = -1;
    int def_stmt = -1;
};

struct ProvKey {
    RegProvenanceKind prov = RegProvenanceKind::Unknown;
    AddrSpaceForm addr_form = AddrSpaceForm::Unknown;
    int param_index = -1;
    std::string symbol_name;
    bool operator==(const ProvKey& o) const {
        return prov == o.prov && addr_form == o.addr_form &&
               param_index == o.param_index && symbol_name == o.symbol_name;
    }
    bool operator!=(const ProvKey& o) const { return !(*this == o); }
};

struct InLoopIvLinear {
    int loop_header = -1;
    std::string primary_iv;
    std::string base_reg;
    int64_t bias = 0;
};

struct IvRegLoc {
    std::string reg;
    int def_bb = -1;
    int def_stmt = -1;
};

std::string make_iv_lin_key(int hdr, const std::string& piv, const std::string& base, int64_t bias) {
    return std::to_string(hdr) + "|" + piv + "|" + base + "|" + std::to_string(bias);
}

bool safe_signed_delta(int64_t val, int64_t sgn, int64_t& res) {
    if (sgn >= 0) {
        res = val;
        return true;
    }
    if (val == INT64_MIN) return false;
    res = -val;
    return true;
}

void copy_gb1d(SymbolicExpr& dst_e, const SymbolicExpr& src_e) {
    if (!src_e.is_gb_affine) return;
    dst_e.is_gb_affine = true;
    for (int ax = 0; ax < 3; ++ax) {
        dst_e.gb_ctaid_coeff[ax] = src_e.gb_ctaid_coeff[ax];
        dst_e.gb_tid_coeff[ax] = src_e.gb_tid_coeff[ax];
    }
    dst_e.gb_const = src_e.gb_const;
}

void copy_gb2d(SymbolicExpr& dst_e, const SymbolicExpr& src_e) {
    if (!src_e.has_gb_2d) return;
    dst_e.has_gb_2d = true;
    dst_e.stride_param_index = src_e.stride_param_index;
    for (int ax = 0; ax < 3; ++ax) {
        dst_e.gb2_row_ctaid[ax] = src_e.gb2_row_ctaid[ax];
        dst_e.gb2_row_tid[ax] = src_e.gb2_row_tid[ax];
        dst_e.gb2_col_ctaid[ax] = src_e.gb2_col_ctaid[ax];
        dst_e.gb2_col_tid[ax] = src_e.gb2_col_tid[ax];
    }
    dst_e.gb2_row_const = src_e.gb2_row_const;
    dst_e.gb2_col_const = src_e.gb2_col_const;
}

void copy_ub_meta(SymbolicExpr& dst_e, const SymbolicExpr& src_e) {
    if (src_e.ub_factor_count <= 0) return;
    dst_e.ub_factor_count = src_e.ub_factor_count;
    for (int fi = 0; fi < src_e.ub_factor_count; ++fi) dst_e.ub_factors[fi] = src_e.ub_factors[fi];
    dst_e.ub_le_count = src_e.ub_le_count;
    for (int li = 0; li < src_e.ub_le_count; ++li) {
        dst_e.ub_le_lhs[li] = src_e.ub_le_lhs[li];
        dst_e.ub_le_rhs_param[li] = src_e.ub_le_rhs_param[li];
    }
    dst_e.ub_div_param = src_e.ub_div_param;
    dst_e.ub_div_const = src_e.ub_div_const;
}

void copy_sub_tid_unscaled(SymbolicExpr& dst_e, const SymbolicExpr& src_e) {
    if (src_e.sub_tid_axis < 0 || src_e.sub_tid_scale <= 0) return;
    dst_e.sub_tid_axis = src_e.sub_tid_axis;
    dst_e.sub_tid_scale = src_e.sub_tid_scale;
    dst_e.sub_tid_src_reg = src_e.sub_tid_src_reg;
    dst_e.sub_tid_sub_reg = src_e.sub_tid_sub_reg;
    dst_e.sub_tid_bb = src_e.sub_tid_bb;
    dst_e.sub_tid_stmt = src_e.sub_tid_stmt;
}

void propagate_tid_add(const SymbolicExpr& x, const SymbolicExpr& y, int64_t sgn, bool is32_add, SymbolicExpr& out) {
    if (!x.is_tid_affine || !y.is_tid_affine) return;
    int64_t cx = x.tid_x_coeff + sgn * y.tid_x_coeff;
    int64_t cy = x.tid_y_coeff + sgn * y.tid_y_coeff;
    int64_t cz = x.tid_z_coeff + sgn * y.tid_z_coeff;
    int64_t mn = (sgn == 1) ? (x.tid_min_extra + y.tid_min_extra) : (x.tid_min_extra - y.tid_max_extra);
    int64_t mx = (sgn == 1) ? (x.tid_max_extra + y.tid_max_extra) : (x.tid_max_extra - y.tid_min_extra);
    if (can_propagate_tid_affine(cx, cy, cz, mn, mx, is32_add)) {
        out.is_tid_affine = true;
        out.tid_x_coeff = cx;
        out.tid_y_coeff = cy;
        out.tid_z_coeff = cz;
        out.tid_min_extra = mn;
        out.tid_max_extra = mx;
    }
}

struct SymbolicEvalContext {
    const PtxFunction& fn;
    const std::vector<int>& stmt_to_bb;
    const std::unordered_map<std::string, int>& param_name_to_idx;
    const std::unordered_map<std::string, PtxSharedDecl>& shared_map;
    const std::unordered_map<std::string, PtxGlobalDecl>& global_map;
    const std::unordered_map<std::string, PtxConstDecl>& const_map;
    const std::unordered_map<std::string, int>& def_count;
    std::vector<NaturalLoop>& natural_loops;
    std::unordered_map<std::string, SymbolicExpr>& exprs;

    SymbolicPassOutput out_state;
    std::unordered_map<std::string, DivRemFact> div_defs;
    std::unordered_map<std::string, DivRemFact> mul_div_defs;
    std::unordered_map<std::string, DivRemFact> rem_defs;
    std::unordered_map<std::string, Widen32Entry> widen32_src;

    std::unordered_map<std::string, std::unordered_set<int>> reg_modified_in_blocks;
    std::unordered_map<std::string, std::unordered_map<int, int>> reg_def_count_in_bb;
    std::unordered_map<std::string, std::pair<int, int>> reg_single_def_loc;
    int n_blocks = 0;
    bool track_cfg_reach = false;
    std::vector<std::vector<uint8_t>> strictly_reaches;
    std::unordered_set<std::string> reg_defined_in_any_loop;
    std::unordered_set<std::string> reg_has_self_use_def;
    std::unordered_set<std::string> poisoned_prov;

    std::unordered_map<std::string, std::string> shr31_src;
    std::unordered_map<std::string, std::pair<std::string, int>> sdiv_bias_adj;
    std::unordered_map<std::string, std::pair<std::string, int>> sdiv_ready;

    std::unordered_map<std::string, bool> joint_cta_uni;
    std::unordered_map<std::string, bool> joint_warp_uni;
    std::vector<bool> joint_block_cta_uni;
    std::vector<bool> joint_block_warp_uni;

    // Per-pass mutable state
    int pass = 0;
    bool final_snap_pass = false;
    int active_cur_bb = -1;
    int prev_snap_bb = -1;
    std::unordered_map<std::string, ProvKey> pass_prov_seen;
    std::unordered_map<std::string, InLoopIvLinear> in_loop_iv_expr;
    std::unordered_map<std::string, IvRegLoc> iv_linear_to_reg;
    std::unordered_map<std::string, SymbolicExpr> converged_exprs;
    std::unordered_map<std::string, int> snap_last_def_bb;
    std::unordered_map<std::string, int> snap_def_seen_cnt;

    explicit SymbolicEvalContext(const SymbolicPassInput& in)
        : fn(in.fn),
          stmt_to_bb(in.stmt_to_bb),
          param_name_to_idx(in.param_name_to_idx),
          shared_map(in.shared_map),
          global_map(in.global_map),
          const_map(in.const_map),
          def_count(in.def_count),
          natural_loops(in.natural_loops),
          exprs(in.exprs),
          n_blocks(static_cast<int>(in.fn.blocks.size())),
          track_cfg_reach(n_blocks > 0 && n_blocks <= 1024) {}

    void seed_special_axis_maps() {
        out_state.reg_is_tid_axis = {{"%tid.x", 0}, {"%tid.y", 1}, {"%tid.z", 2}};
        out_state.reg_is_ctaid_axis = {{"%ctaid.x", 0}, {"%ctaid.y", 1}, {"%ctaid.z", 2}};
        out_state.reg_is_ntid_axis = {{"%ntid.x", 0}, {"%ntid.y", 1}, {"%ntid.z", 2}};
        out_state.reg_is_nctaid_axis = {{"%nctaid.x", 0}, {"%nctaid.y", 1}, {"%nctaid.z", 2}};
    }

    int def_cnt(const std::string& r) const {
        auto it = def_count.find(r);
        return (it != def_count.end()) ? it->second : 0;
    }

    bool reg_strictly_dom_stmt(const std::string& reg, int use_bb, int use_stmt) const {
        auto it = reg_single_def_loc.find(reg);
        if (it == reg_single_def_loc.end()) return false;
        int dbb = it->second.first;
        int dst = it->second.second;
        if (dbb == use_bb) return dst < use_stmt;
        return fn.dominates(dbb, use_bb);
    }

    bool can_other_def_reach(const std::string& r, int def_bb, int cur_bb) const {
        if (!track_cfg_reach || def_bb < 0 || def_bb >= n_blocks || cur_bb < 0 || cur_bb >= n_blocks) {
            return true;
        }
        if (strictly_reaches[def_bb][def_bb]) return true;
        auto c_it = reg_def_count_in_bb.find(r);
        if (c_it != reg_def_count_in_bb.end()) {
            auto bb_c = c_it->second.find(def_bb);
            if (bb_c != c_it->second.end() && bb_c->second > 1) return true;
        }
        auto m_it = reg_modified_in_blocks.find(r);
        if (m_it == reg_modified_in_blocks.end()) return false;
        for (int other_bb : m_it->second) {
            if (other_bb == def_bb) continue;
            if (other_bb == cur_bb) {
                if (strictly_reaches[cur_bb][cur_bb]) return true;
                continue;
            }
            if (strictly_reaches[other_bb][cur_bb]) return true;
        }
        return false;
    }

    bool is_reg_loop_mutated_at(const std::string& r, int bb_id) const {
        if (def_cnt(r) <= 1) return false;
        for (const auto& lp : natural_loops) {
            if (lp.body_blocks.count(bb_id)) {
                auto it = reg_modified_in_blocks.find(r);
                if (it != reg_modified_in_blocks.end()) {
                    for (int mbb : it->second) {
                        if (lp.body_blocks.count(mbb)) return true;
                    }
                }
            }
        }
        return false;
    }

    bool is_bb_in_loop_header(int bb_id, int hdr_bb) const {
        if (hdr_bb < 0) return true;
        for (const auto& lp : natural_loops) {
            if (lp.header_block == hdr_bb && lp.body_blocks.count(bb_id)) return true;
        }
        return false;
    }

    void clamp_joint_uni(const std::string& dst, SymbolicExpr& e) const {
        if (active_cur_bb >= 0 && active_cur_bb < static_cast<int>(joint_block_cta_uni.size())) {
            if (!joint_block_cta_uni[active_cur_bb]) e.is_cta_uniform = false;
            if (!joint_block_warp_uni[active_cur_bb]) e.is_warp_uniform = false;
        }
        auto cit = joint_cta_uni.find(dst);
        if (cit != joint_cta_uni.end() && !cit->second) e.is_cta_uniform = false;
        auto wit = joint_warp_uni.find(dst);
        if (wit != joint_warp_uni.end() && !wit->second) e.is_warp_uniform = false;
    }
};

void init_symbolic_eval_context(SymbolicEvalContext& ctx) {
    init_special_exprs(ctx.fn, ctx.exprs);
    ctx.seed_special_axis_maps();

    for (const auto& st : ctx.fn.stmts) {
        if (st.kind != PtxStmtKind::Instruction) continue;
        int bb = ctx.stmt_to_bb[st.id];
        for (const auto& d : st.defs) {
            ctx.reg_modified_in_blocks[d].insert(bb);
            ctx.reg_def_count_in_bb[d][bb]++;
            auto dcit = ctx.def_count.find(d);
            if (dcit != ctx.def_count.end() && dcit->second == 1) {
                ctx.reg_single_def_loc[d] = {bb, st.id};
            }
        }
    }

    // Sound non-empty CFG path reachability (`strictly_reaches[u][v]`): true iff u ->+ v (length >= 1).
    if (ctx.track_cfg_reach) {
        ctx.strictly_reaches.assign(ctx.n_blocks, std::vector<uint8_t>(ctx.n_blocks, 0));
        std::vector<int> q;
        q.reserve(ctx.n_blocks);
        for (int u = 0; u < ctx.n_blocks; ++u) {
            q.clear();
            for (int nxt : ctx.fn.blocks[u].succs) {
                if (nxt >= 0 && nxt < ctx.n_blocks && !ctx.strictly_reaches[u][nxt]) {
                    ctx.strictly_reaches[u][nxt] = 1;
                    q.push_back(nxt);
                }
            }
            for (size_t qi = 0; qi < q.size(); ++qi) {
                int cur = q[qi];
                for (int nxt : ctx.fn.blocks[cur].succs) {
                    if (nxt >= 0 && nxt < ctx.n_blocks && !ctx.strictly_reaches[u][nxt]) {
                        ctx.strictly_reaches[u][nxt] = 1;
                        q.push_back(nxt);
                    }
                }
            }
        }
    }

    for (const auto& st : ctx.fn.stmts) {
        if (st.kind != PtxStmtKind::Instruction) continue;
        int bb = ctx.stmt_to_bb[st.id];
        bool in_cyc = (ctx.track_cfg_reach && bb >= 0 && bb < ctx.n_blocks && ctx.strictly_reaches[bb][bb]);
        if (!in_cyc) {
            for (const auto& lp : ctx.natural_loops) {
                if (lp.body_blocks.count(bb)) {
                    in_cyc = true;
                    break;
                }
            }
        }
        for (const auto& d : st.defs) {
            if (in_cyc) ctx.reg_defined_in_any_loop.insert(d);
            for (const auto& u : st.uses) {
                if (u == d) {
                    ctx.reg_has_self_use_def.insert(d);
                    break;
                }
            }
        }
    }

    // W1.3 Soundness: Run exact joint control-dependence + dataflow uniformity fixed point ONCE
    // before symbolic passes so every register def in a non-uniform block or after a racy load
    // is permanently clamped non-uniform across all analysis stages!
    compute_joint_uniformity(
        ctx.fn, ctx.joint_cta_uni, ctx.joint_warp_uni, ctx.joint_block_cta_uni, ctx.joint_block_warp_uni);
}

void seed_iv_facts_into_exprs(SymbolicEvalContext& ctx) {
    for (const auto& kv : ctx.out_state.iv_facts) {
        auto& e = ctx.exprs[kv.first];
        e.is_known_nonneg = kv.second.is_nonneg;
        e.s32_ub = kv.second.s32_ub;
        e.known_align_mult = std::max(e.known_align_mult, kv.second.known_align_mult);
        if (kv.second.prov != RegProvenanceKind::Unknown && !ctx.poisoned_prov.count(kv.first)) {
            e.prov = kv.second.prov;
            e.addr_form = kv.second.addr_form;
            e.symbol_name = kv.second.symbol_name;
        }
        if (kv.second.has_const_range && kv.second.ring_loop_header < 0) {
            e.has_const_range = true;
            e.min_val = kv.second.min_val;
            e.max_val = kv.second.max_val;
            e.is_tid_affine = true;
            e.tid_x_coeff = e.tid_y_coeff = e.tid_z_coeff = 0;
            e.tid_min_extra = kv.second.min_val;
            e.tid_max_extra = kv.second.max_val;
            if (kv.second.min_val >= 0 && kv.second.max_val <= 2147483647LL) {
                e.s32_ub = s32_ub_const(static_cast<uint64_t>(kv.second.max_val));
            }
        }
        if (kv.second.bound_param_index >= 0) {
            e.iv_bound_param_index = kv.second.bound_param_index;
        }
    }
}

void clear_single_def_fields(SymbolicExpr& prev) {
    prev.is_const = false;
    prev.const_val = 0;
    prev.index_reg.clear();
    prev.index_scale = 0;
    prev.byte_offset = 0;
    prev.is_exact_const_offset = false;
    prev.is_2d_index = false;
    prev.row_reg.clear();
    prev.col_reg.clear();
    prev.stride_param_index = -1;
    prev.row_const_shift = 0;
    prev.bound_param_index = -1;
    prev.doubled_param_index = -1;
    prev.rope_denom_param_index = -1;
    prev.scaled_param_index = -1;
    prev.scaled_param_bytes = 0;
    prev.rem_num_align_mult = 1;
    prev.rem_denom_param = -1;
    prev.cdiv_param_index = -1;
    prev.cdiv_shift = 0;
    prev.cdiv_bias = 0;
    prev.sub_tid_axis = -1;
    prev.sub_tid_scale = 0;
    prev.sub_tid_src_reg.clear();
    prev.sub_tid_sub_reg.clear();
    prev.div_mul_num_reg.clear();
    prev.prod_count = 0;
    prev.ub_factor_count = 0;
    prev.ub_le_count = 0;
    prev.ub_div_param = -1;
    prev.ub_div_const = 1;
    prev.is_gb_affine = false;
    prev.has_gb_2d = false;
    prev.subtile_max_bytes = 0;
    prev.uses_32bit_byte_offset = false;
}

void merge_def_provenance(
    SymbolicEvalContext& ctx, const std::string& dst, const SymbolicExpr& cur, bool is_predicated, bool first_seen) {
    auto& prev = ctx.exprs[dst];
    ProvKey cur_pk{cur.prov, cur.addr_form, cur.param_index, cur.symbol_name};
    if (is_predicated || ctx.poisoned_prov.count(dst)) {
        ctx.poisoned_prov.insert(dst);
        prev.prov = RegProvenanceKind::Unknown;
        prev.addr_form = AddrSpaceForm::Unknown;
        prev.param_index = -1;
        prev.symbol_name.clear();
        prev.offset_align_mult = 1;
        ctx.pass_prov_seen[dst] = ProvKey{};
    } else if (first_seen) {
        ctx.pass_prov_seen[dst] = cur_pk;
        prev.prov = cur.prov;
        prev.addr_form = cur.addr_form;
        prev.param_index = cur.param_index;
        prev.symbol_name = cur.symbol_name;
        prev.offset_align_mult = (cur.prov == RegProvenanceKind::ParamPtr) ? cur.offset_align_mult : 1u;
    } else if (ctx.pass_prov_seen[dst] != cur_pk) {
        // Only poison once pass >= 1 (pass 0 may observe loop back-edge before init converges)
        if (ctx.pass >= 1) {
            ctx.poisoned_prov.insert(dst);
        }
        prev.prov = RegProvenanceKind::Unknown;
        prev.addr_form = AddrSpaceForm::Unknown;
        prev.param_index = -1;
        prev.symbol_name.clear();
        prev.offset_align_mult = 1;
        ctx.pass_prov_seen[dst] = ProvKey{};
    } else {
        prev.offset_align_mult =
            (cur.prov == RegProvenanceKind::ParamPtr) ? std::min(prev.offset_align_mult, cur.offset_align_mult) : 1u;
    }
}

void assign_or_merge_def(
    SymbolicEvalContext& ctx, const std::string& dst, const SymbolicExpr& cur_in, bool is_predicated) {
    SymbolicExpr cur = cur_in;
    ctx.clamp_joint_uni(dst, cur);
    const bool unique_reaching_in_snap =
        ctx.final_snap_pass && ctx.active_cur_bb >= 0 &&
        !ctx.is_reg_loop_mutated_at(dst, ctx.active_cur_bb) &&
        !ctx.can_other_def_reach(dst, ctx.active_cur_bb, ctx.active_cur_bb);
    if (!is_predicated && (ctx.def_cnt(dst) <= 1 || unique_reaching_in_snap) && !ctx.poisoned_prov.count(dst)) {
        ctx.exprs[dst] = cur;
        return;
    }
    const bool has_iv = (!is_predicated && ctx.out_state.iv_facts.count(dst) > 0);
    auto& prev = ctx.exprs[dst];
    bool first_seen = (ctx.pass_prov_seen.find(dst) == ctx.pass_prov_seen.end());
    if (first_seen) {
        prev.is_cta_uniform = cur.is_cta_uniform;
        prev.is_warp_uniform = cur.is_warp_uniform;
    } else {
        prev.is_cta_uniform &= cur.is_cta_uniform;
        prev.is_warp_uniform &= cur.is_warp_uniform;
    }
    ctx.clamp_joint_uni(dst, prev);
    // Clear all single-def affine/const/bound properties conservatively on multi-def or predicated def
    clear_single_def_fields(prev);

    const bool allow_nonloop_meet =
        !is_predicated && !has_iv && !ctx.poisoned_prov.count(dst) &&
        !ctx.reg_defined_in_any_loop.count(dst) && !ctx.reg_has_self_use_def.count(dst) &&
        cur.prov == RegProvenanceKind::Unknown;
    if (allow_nonloop_meet) {
        if (first_seen) {
            prev.known_align_mult = cur.known_align_mult;
            prev.known_zero_bits = cur.known_zero_bits;
            prev.is_known_nonneg = cur.is_known_nonneg;
            prev.has_const_range = cur.has_const_range;
            prev.min_val = cur.min_val;
            prev.max_val = cur.max_val;
        } else {
            prev.known_align_mult = std::min(prev.known_align_mult, cur.known_align_mult);
            prev.known_zero_bits &= cur.known_zero_bits;
            prev.is_known_nonneg &= cur.is_known_nonneg;
            if (prev.has_const_range && cur.has_const_range) {
                prev.min_val = std::min(prev.min_val, cur.min_val);
                prev.max_val = std::max(prev.max_val, cur.max_val);
            } else {
                prev.has_const_range = false;
            }
        }
        if (prev.has_const_range && prev.min_val >= 0 && prev.max_val <= 2147483647LL) {
            prev.s32_ub = s32_ub_const(static_cast<uint64_t>(prev.max_val));
            prev.is_tid_affine = true;
            prev.tid_x_coeff = prev.tid_y_coeff = prev.tid_z_coeff = 0;
            prev.tid_min_extra = prev.min_val;
            prev.tid_max_extra = prev.max_val;
        } else {
            prev.s32_ub = S32UpperBound{};
            prev.is_tid_affine = false;
        }
        prev.iv_bound_param_index = -1;
        prev.iv_require_positive = false;
        refine_known_zero_bits_from_range(prev);
    } else if (!has_iv) {
        prev.known_align_mult = 1;
        prev.known_zero_bits = 0;
        prev.is_known_nonneg = false;
        prev.s32_ub = S32UpperBound{};
        prev.has_const_range = false;
        prev.is_tid_affine = false;
        prev.iv_bound_param_index = -1;
        prev.iv_require_positive = false;
    } else {
        prev.known_align_mult = 1;
        prev.known_zero_bits = 0;
        const auto& ivf = ctx.out_state.iv_facts[dst];
        const bool ring_ok = (ivf.ring_loop_header < 0 ||
                              (ctx.active_cur_bb >= 0 && ctx.is_bb_in_loop_header(ctx.active_cur_bb, ivf.ring_loop_header)));
        prev.is_known_nonneg = ring_ok ? ivf.is_nonneg : false;
        prev.s32_ub = ring_ok ? ivf.s32_ub : S32UpperBound{};
        prev.known_align_mult = ivf.known_align_mult;
        if (ivf.bound_param_index >= 0) prev.iv_bound_param_index = ivf.bound_param_index;
        if (ring_ok && ivf.has_const_range) {
            prev.has_const_range = true;
            prev.min_val = ivf.min_val;
            prev.max_val = ivf.max_val;
            prev.is_tid_affine = true;
            prev.tid_x_coeff = prev.tid_y_coeff = prev.tid_z_coeff = 0;
            prev.tid_min_extra = ivf.min_val;
            prev.tid_max_extra = ivf.max_val;
            if (ivf.min_val >= 0 && ivf.max_val <= 2147483647LL) {
                prev.s32_ub = s32_ub_const(static_cast<uint64_t>(ivf.max_val));
            }
        } else if (!ring_ok) {
            prev.has_const_range = false;
            prev.is_tid_affine = false;
        }
    }

    // Provenance & offset-alignment meet: conflicting provenance/address-form (or any predicated def) MUST poison to Unknown!
    merge_def_provenance(ctx, dst, cur, is_predicated, first_seen);
}

bool resolve_co_evolving_const_iv(
    const SymbolicEvalContext& ctx, const std::string& r_tok, int64_t scaled_delta, int sid, SymbolicExpr& dst_e) {
    const int bb_id = ctx.active_cur_bb;
    std::string tr = trim_ws(r_tok);
    auto cit = ctx.out_state.co_evolving_ivs.find(tr);
    if (cit == ctx.out_state.co_evolving_ivs.end() || cit->second.is_param_stride) return false;
    const auto& cf = cit->second;
    if (!ctx.is_bb_in_loop_header(bb_id, cf.loop_header)) return false;
    if (cf.update_stmt_id >= 0 && ctx.stmt_to_bb[cf.update_stmt_id] == bb_id && sid > cf.update_stmt_id) return false;
    if (cf.scale_const <= 0 || (scaled_delta % cf.scale_const != 0)) return false;
    int64_t want_bias = cf.init_const - cf.primary_iv_init + (scaled_delta / cf.scale_const);
    std::string key = make_iv_lin_key(cf.loop_header, cf.primary_iv, cf.base_reg, want_bias);
    auto lit = ctx.iv_linear_to_reg.find(key);
    if (lit == ctx.iv_linear_to_reg.end()) return false;
    if (lit->second.def_bb != bb_id && !ctx.fn.dominates(lit->second.def_bb, bb_id)) return false;
    if (lit->second.def_bb == bb_id && lit->second.def_stmt >= sid) return false;
    dst_e.index_reg = lit->second.reg;
    dst_e.index_scale = cf.scale_const;
    dst_e.byte_offset = 0;
    dst_e.known_align_mult = std::max(dst_e.known_align_mult, low_pow2_factor(cf.scale_const));
    dst_e.uses_32bit_byte_offset = true;
    if (cf.s32_ub.valid) dst_e.s32_ub = cf.s32_ub;
    return true;
}

bool resolve_co_evolving_param_iv(
    const SymbolicEvalContext& ctx, const SymbolicExpr& pre_2d, const std::string& co_tok, int sid, SymbolicExpr& dst_e) {
    const int bb_id = ctx.active_cur_bb;
    if (!pre_2d.is_2d_index || !pre_2d.col_reg.empty() || pre_2d.stride_param_index < 0) return false;
    std::string tr = trim_ws(co_tok);
    auto cit = ctx.out_state.co_evolving_ivs.find(tr);
    if (cit == ctx.out_state.co_evolving_ivs.end() || !cit->second.is_param_stride) return false;
    const auto& cf = cit->second;
    if (cf.stride_param != pre_2d.stride_param_index) return false;
    if (!ctx.is_bb_in_loop_header(bb_id, cf.loop_header)) return false;
    if (cf.update_stmt_id >= 0 && ctx.stmt_to_bb[cf.update_stmt_id] == bb_id && sid > cf.update_stmt_id) return false;
    // Unwrap pre_2d.row_reg through or_const_alias / add_const_alias
    std::string r_base = pre_2d.row_reg;
    int64_t r_bias = pre_2d.row_const_shift;
    auto oit = ctx.out_state.or_const_alias.find(r_base);
    if (oit != ctx.out_state.or_const_alias.end()) {
        r_base = oit->second.first;
        r_bias += oit->second.second;
    } else {
        auto ait = ctx.out_state.add_const_alias.find(r_base);
        if (ait != ctx.out_state.add_const_alias.end()) {
            r_base = ait->second.first;
            r_bias += ait->second.second;
        }
    }
    if (!cf.base_reg.empty()) return false;
    int64_t want_bias = r_bias + cf.init_const - cf.primary_iv_init;
    std::string key = make_iv_lin_key(cf.loop_header, cf.primary_iv, r_base, want_bias);
    auto lit = ctx.iv_linear_to_reg.find(key);
    if (lit == ctx.iv_linear_to_reg.end()) return false;
    if (lit->second.def_bb != bb_id && !ctx.fn.dominates(lit->second.def_bb, bb_id)) return false;
    if (lit->second.def_bb == bb_id && lit->second.def_stmt >= sid) return false;
    dst_e.is_2d_index = true;
    dst_e.row_reg = lit->second.reg;
    dst_e.stride_param_index = cf.stride_param;
    dst_e.row_const_shift = 0;
    dst_e.uses_32bit_byte_offset = true;
    return true;
}

void reset_snap_block_exprs(SymbolicEvalContext& ctx, int cur_bb) {
    ctx.prev_snap_bb = cur_bb;
    for (auto& kv : ctx.exprs) {
        const std::string& r = kv.first;
        if (!r.empty() && r[0] == '%' &&
            (r.rfind("%tid.", 0) == 0 || r.rfind("%ntid.", 0) == 0 ||
             r.rfind("%ctaid.", 0) == 0 || r.rfind("%nctaid.", 0) == 0 ||
             r == "%laneid")) {
            continue;
        }
        const bool loop_mut = ctx.is_reg_loop_mutated_at(r, cur_bb);
        if (!loop_mut && ctx.def_cnt(r) <= 1) {
            continue;
        }
        auto ldit = ctx.snap_last_def_bb.find(r);
        const bool non_dom_def = (ldit != ctx.snap_last_def_bb.end() &&
                                  (!ctx.fn.dominates(ldit->second, cur_bb) ||
                                   ctx.can_other_def_reach(r, ldit->second, cur_bb)));
        if (loop_mut || non_dom_def) {
            ctx.out_state.reg_is_tid_axis.erase(r);
            ctx.out_state.reg_is_ctaid_axis.erase(r);
            ctx.out_state.reg_is_ntid_axis.erase(r);
            ctx.out_state.reg_is_nctaid_axis.erase(r);
            ctx.out_state.reg_is_grid_stride_axis.erase(r);
            SymbolicExpr clean_e;
            auto cit = ctx.converged_exprs.find(r);
            if (cit != ctx.converged_exprs.end()) {
                clean_e.is_cta_uniform = cit->second.is_cta_uniform;
                clean_e.is_warp_uniform = cit->second.is_warp_uniform;
                if (!ctx.poisoned_prov.count(r)) {
                    clean_e.prov = cit->second.prov;
                    clean_e.addr_form = cit->second.addr_form;
                    clean_e.param_index = cit->second.param_index;
                    clean_e.symbol_name = cit->second.symbol_name;
                    if (cit->second.prov == RegProvenanceKind::ParamPtr) {
                        clean_e.offset_align_mult = cit->second.offset_align_mult;
                    }
                    if (!loop_mut && cit->second.prov == RegProvenanceKind::Unknown &&
                        !ctx.reg_defined_in_any_loop.count(r) && !ctx.reg_has_self_use_def.count(r) &&
                        !ctx.out_state.iv_facts.count(r)) {
                        clean_e.known_align_mult = cit->second.known_align_mult;
                        clean_e.known_zero_bits = cit->second.known_zero_bits;
                        clean_e.is_known_nonneg = cit->second.is_known_nonneg;
                        clean_e.has_const_range = cit->second.has_const_range;
                        clean_e.min_val = cit->second.min_val;
                        clean_e.max_val = cit->second.max_val;
                        clean_e.s32_ub = cit->second.s32_ub;
                        clean_e.is_tid_affine = cit->second.is_tid_affine;
                        clean_e.tid_x_coeff = cit->second.tid_x_coeff;
                        clean_e.tid_y_coeff = cit->second.tid_y_coeff;
                        clean_e.tid_z_coeff = cit->second.tid_z_coeff;
                        clean_e.tid_min_extra = cit->second.tid_min_extra;
                        clean_e.tid_max_extra = cit->second.tid_max_extra;
                    }
                }
            }
            auto ivit = ctx.out_state.iv_facts.find(r);
            if (ivit != ctx.out_state.iv_facts.end()) {
                const bool ring_ok = (ivit->second.ring_loop_header < 0 ||
                                      ctx.is_bb_in_loop_header(cur_bb, ivit->second.ring_loop_header));
                clean_e.is_known_nonneg = ring_ok ? ivit->second.is_nonneg : false;
                clean_e.s32_ub = ring_ok ? ivit->second.s32_ub : S32UpperBound{};
                clean_e.known_align_mult = ivit->second.known_align_mult;
                if (ivit->second.prov != RegProvenanceKind::Unknown && !ctx.poisoned_prov.count(r)) {
                    clean_e.prov = ivit->second.prov;
                    clean_e.addr_form = ivit->second.addr_form;
                    clean_e.symbol_name = ivit->second.symbol_name;
                }
                if (loop_mut && ivit->second.bound_param_index >= 0) {
                    clean_e.iv_bound_param_index = ivit->second.bound_param_index;
                }
                if (loop_mut && ring_ok && ivit->second.has_const_range) {
                    clean_e.has_const_range = true;
                    clean_e.min_val = ivit->second.min_val;
                    clean_e.max_val = ivit->second.max_val;
                    clean_e.is_tid_affine = true;
                    clean_e.tid_min_extra = ivit->second.min_val;
                    clean_e.tid_max_extra = ivit->second.max_val;
                    if (ivit->second.min_val >= 0 && ivit->second.max_val <= 2147483647LL) {
                        clean_e.s32_ub = s32_ub_const(static_cast<uint64_t>(ivit->second.max_val));
                    }
                }
            }
            kv.second = clean_e;
        }
    }
}

void eval_predicated_stmt(SymbolicEvalContext& ctx, const PtxStmt& st) {
    if (st.defs.empty()) return;
    bool u_cta = !is_inherently_non_uniform_inst(st);
    bool u_warp = u_cta;
    auto gpe = lookup_symbolic_expr(st.guard_pred, ctx.exprs, ctx.shared_map);
    u_cta &= gpe.is_cta_uniform;
    u_warp &= gpe.is_warp_uniform;
    for (const auto& ur : st.uses) {
        auto ue = lookup_symbolic_expr(ur, ctx.exprs, ctx.shared_map);
        u_cta &= ue.is_cta_uniform;
        u_warp &= ue.is_warp_uniform;
    }
    SymbolicExpr unk;
    unk.is_cta_uniform = u_cta;
    unk.is_warp_uniform = u_warp;
    for (const auto& d : st.defs) {
        assign_or_merge_def(ctx, d, unk, /*is_predicated=*/true);
    }
}

void eval_param_load(SymbolicEvalContext& ctx, const PtxStmt& st) {
    const std::string& dst = st.defs[0];
    SymbolicExpr e;
    e.is_cta_uniform = true;
    e.is_warp_uniform = true;
    auto pit = ctx.param_name_to_idx.find(st.mem.base_reg);
    if (pit != ctx.param_name_to_idx.end()) {
        const auto& pp = ctx.fn.params[pit->second];
        if (pp.is_pointer_candidate && st.mem.const_offset == 0) {
            e.prov = RegProvenanceKind::ParamPtr;
            e.addr_form = AddrSpaceForm::Generic;
            e.param_index = pp.index;
            e.is_exact_const_offset = true;
            e.offset_align_mult = 4096u;
        } else {
            e.bound_param_index = pp.index;
            // Soundness: ONLY .u8 (0..255) and .u16 (0..65535) are unconditionally signed-nonneg!
            // A .u32 param can have bit 31 set (>= 2^31, negative under .s32), so it requires a
            // NoS32Overflow canonical precondition (param <= INT32_MAX) before signed use!
            if (pp.type == ".u8") {
                e.is_known_nonneg = true;
                e.has_const_range = true;
                e.min_val = 0;
                e.max_val = 255;
                e.s32_ub = s32_ub_const(255);
            } else if (pp.type == ".u16") {
                e.is_known_nonneg = true;
                e.has_const_range = true;
                e.min_val = 0;
                e.max_val = 65535;
                e.s32_ub = s32_ub_const(65535);
            } else if (pp.type == ".u32") {
                e.is_known_nonneg = false;
                e.s32_ub.valid = true;
                e.s32_ub.param_index = pp.index;
                e.s32_ub.param_scale = 1;
            } else {
                e.is_known_nonneg = false;
            }
        }
    }
    assign_or_merge_def(ctx, dst, e, false);
}

void eval_cvta_modifiers(const PtxStmt& st, SymbolicExpr& se) {
    bool is_to = false;
    bool m_shared = false, m_local = false, m_const = false, m_global = false;
    for (const auto& m : st.modifiers) {
        if (m == "to") is_to = true;
        else if (m == "shared") m_shared = true;
        else if (m == "local") m_local = true;
        else if (m == "const") m_const = true;
        else if (m == "global") m_global = true;
    }
    auto reset_cvta_unknown = [&](RegProvenanceKind p, AddrSpaceForm f, uint32_t align_m = 1u) {
        SymbolicExpr fresh;
        fresh.is_cta_uniform = se.is_cta_uniform;
        fresh.is_warp_uniform = se.is_warp_uniform;
        fresh.prov = p;
        fresh.addr_form = f;
        fresh.known_align_mult = align_m;
        se = fresh;
    };
    if (is_to) {
        // cvta.to.<space>: converts Generic VA -> StateSpaceSpecific offset!
        if (m_shared) {
            if (se.addr_form == AddrSpaceForm::Generic &&
                (se.prov == RegProvenanceKind::SharedSymbol || se.prov == RegProvenanceKind::DynamicShared)) {
                se.addr_form = AddrSpaceForm::StateSpaceSpecific;
            } else {
                reset_cvta_unknown(RegProvenanceKind::DynamicShared, AddrSpaceForm::StateSpaceSpecific, 1u);
            }
        } else if (m_local) {
            if (se.addr_form == AddrSpaceForm::Generic && se.prov == RegProvenanceKind::LocalStack) {
                se.addr_form = AddrSpaceForm::StateSpaceSpecific;
            } else {
                reset_cvta_unknown(RegProvenanceKind::LocalStack, AddrSpaceForm::StateSpaceSpecific, 1u);
            }
        } else if (m_const) {
            if (se.addr_form == AddrSpaceForm::Generic && se.prov == RegProvenanceKind::ConstAddr) {
                se.addr_form = AddrSpaceForm::StateSpaceSpecific;
            } else {
                reset_cvta_unknown(RegProvenanceKind::ConstAddr, AddrSpaceForm::StateSpaceSpecific, 1u);
            }
        } else if (m_global) {
            if (se.prov == RegProvenanceKind::ParamPtr || se.prov == RegProvenanceKind::GlobalSymbol) {
                se.addr_form = AddrSpaceForm::Generic; // Flat 64-bit global VA
            } else {
                reset_cvta_unknown(RegProvenanceKind::Unknown, AddrSpaceForm::Unknown, 1u);
            }
        }
    } else {
        // cvta.<space>: converts StateSpaceSpecific offset -> Generic VA!
        if (m_shared) {
            if (se.addr_form == AddrSpaceForm::StateSpaceSpecific &&
                (se.prov == RegProvenanceKind::SharedSymbol || se.prov == RegProvenanceKind::DynamicShared)) {
                se.addr_form = AddrSpaceForm::Generic;
            } else {
                reset_cvta_unknown(RegProvenanceKind::DynamicShared, AddrSpaceForm::Generic, 1u);
            }
        } else if (m_local) {
            if (se.addr_form == AddrSpaceForm::StateSpaceSpecific && se.prov == RegProvenanceKind::LocalStack) {
                se.addr_form = AddrSpaceForm::Generic;
            } else {
                reset_cvta_unknown(RegProvenanceKind::LocalStack, AddrSpaceForm::Generic, 1u);
            }
        } else if (m_const) {
            if (se.addr_form == AddrSpaceForm::StateSpaceSpecific && se.prov == RegProvenanceKind::ConstAddr) {
                se.addr_form = AddrSpaceForm::Generic;
            } else {
                reset_cvta_unknown(RegProvenanceKind::ConstAddr, AddrSpaceForm::Generic, 1u);
            }
        } else if (m_global) {
            if (se.prov == RegProvenanceKind::ParamPtr || se.prov == RegProvenanceKind::GlobalSymbol) {
                se.addr_form = AddrSpaceForm::Generic;
            } else {
                reset_cvta_unknown(RegProvenanceKind::Unknown, AddrSpaceForm::Generic, 1u);
            }
        }
    }
}

void eval_cvt_zext(const SymbolicEvalContext& ctx, const std::string& tsrc, int dbits, int sbits, SymbolicExpr& se) {
    const uint64_t src_max_u = (sbits >= 64) ? ~0ULL : ((1ULL << static_cast<unsigned>(sbits)) - 1ULL);
    bool src_fits_unsigned = false;
    if (se.is_const) {
        src_fits_unsigned = true; // exact masked constant computed below
    } else if (se.has_const_range) {
        src_fits_unsigned = (se.min_val >= 0 && static_cast<uint64_t>(se.max_val) <= src_max_u);
    } else if (sbits == 32) {
        const bool tid_nonneg = !se.is_tid_affine ||
                                (se.tid_x_coeff >= 0 && se.tid_y_coeff >= 0 &&
                                 se.tid_z_coeff >= 0 && se.tid_min_extra >= 0);
        const bool is_u32_param = (se.bound_param_index >= 0 &&
                                   se.bound_param_index < static_cast<int>(ctx.fn.params.size()) &&
                                   ctx.fn.params[se.bound_param_index].type == ".u32" &&
                                   !se.is_tid_affine);
        src_fits_unsigned = ((se.is_known_nonneg || se.s32_ub.valid) && tid_nonneg) || is_u32_param;
    }
    if (!src_fits_unsigned) {
        SymbolicExpr zext;
        zext.is_cta_uniform = se.is_cta_uniform;
        zext.is_warp_uniform = se.is_warp_uniform;
        zext.is_known_nonneg = true;
        if (sbits < 32) {
            zext.has_const_range = true;
            zext.min_val = 0;
            zext.max_val = static_cast<int64_t>(src_max_u);
            zext.s32_ub = s32_ub_const(src_max_u);
            zext.known_zero_bits = ~static_cast<uint32_t>(src_max_u);
        }
        se = zext;
    } else {
        if (se.index_reg.empty() && !tsrc.empty() && tsrc[0] == '%') {
            se.index_reg = tsrc;
            se.index_scale = 1;
            if (dbits == 64 && sbits == 32) se.uses_32bit_byte_offset = false;
        }
        // Soundness: if relational 32-bit facts survive solely on a conditional non-constant s32_ub,
        // do NOT mask NoS32Overflow emission by prematurely setting is_known_nonneg = true!
        const bool conditional_s32 =
            (sbits == 32 && !se.is_known_nonneg && se.s32_ub.valid && !se.s32_ub.is_pure_const());
        if (!conditional_s32) {
            se.is_known_nonneg = true;
        }
        if (se.is_const) {
            se.const_val = static_cast<int64_t>(static_cast<uint64_t>(se.const_val) & src_max_u);
            se.has_const_range = true;
            se.min_val = se.max_val = se.const_val;
            se.s32_ub = (se.const_val <= 0x7FFFFFFFLL) ? s32_ub_const(static_cast<uint64_t>(se.const_val))
                                                       : S32UpperBound{};
            se.is_tid_affine = (se.const_val <= 0x7FFFFFFFLL);
            se.tid_x_coeff = se.tid_y_coeff = se.tid_z_coeff = 0;
            se.tid_min_extra = se.tid_max_extra = se.const_val;
            se.known_align_mult = low_pow2_factor(se.const_val);
            se.known_zero_bits = ~static_cast<uint32_t>(se.const_val);
        }
        if (sbits < 32) {
            se.s32_ub = s32_ub_const(src_max_u);
            se.known_zero_bits |= ~static_cast<uint32_t>(src_max_u);
        }
    }
}

void eval_cvt_sext(const std::string& tsrc, int dbits, int sbits, SymbolicExpr& se) {
    // Sign extension from narrower type may set upper bits if sign bit is 1!
    se.known_zero_bits = 0;
    if (sbits > 0 && sbits < 32) {
        const int64_t s_max = (1LL << (sbits - 1)) - 1;
        const int64_t s_min = -(1LL << (sbits - 1));
        if (se.is_const) {
            uint64_t u = static_cast<uint64_t>(se.const_val) & ((1ULL << static_cast<unsigned>(sbits)) - 1ULL);
            if (u & (1ULL << static_cast<unsigned>(sbits - 1))) {
                se.const_val = static_cast<int64_t>(u) - (1LL << sbits);
            } else {
                se.const_val = static_cast<int64_t>(u);
            }
            se.has_const_range = true;
            se.min_val = se.max_val = se.const_val;
            se.is_known_nonneg = (se.const_val >= 0);
            se.s32_ub = (se.const_val >= 0) ? s32_ub_const(static_cast<uint64_t>(se.const_val)) : S32UpperBound{};
            se.is_tid_affine = true;
            se.tid_x_coeff = se.tid_y_coeff = se.tid_z_coeff = 0;
            se.tid_min_extra = se.tid_max_extra = se.const_val;
        } else if (!se.has_const_range || se.min_val < s_min || se.max_val > s_max) {
            SymbolicExpr wide;
            wide.is_cta_uniform = se.is_cta_uniform;
            wide.is_warp_uniform = se.is_warp_uniform;
            se = wide;
        } else if (se.index_reg.empty() && !tsrc.empty() && tsrc[0] == '%') {
            se.index_reg = tsrc;
            se.index_scale = 1;
        }
    } else {
        if (se.index_reg.empty() && !tsrc.empty() && tsrc[0] == '%' && (se.is_known_nonneg || dbits >= sbits)) {
            se.index_reg = tsrc;
            se.index_scale = 1;
            if (dbits == 64 && sbits == 32) se.uses_32bit_byte_offset = false;
        }
        if (sbits == 32 && dbits == 64 && se.is_const) {
            int32_t sv32 = static_cast<int32_t>(static_cast<uint32_t>(se.const_val));
            se.const_val = static_cast<int64_t>(sv32);
            se.has_const_range = true;
            se.min_val = se.max_val = se.const_val;
            se.is_known_nonneg = (sv32 >= 0);
            se.s32_ub = (sv32 >= 0) ? s32_ub_const(static_cast<uint64_t>(sv32)) : S32UpperBound{};
        }
    }
}

void eval_cvt_semantics(
    SymbolicEvalContext& ctx, const PtxStmt& st, const std::string& cvt_dtype, const std::string& cvt_stype,
    SymbolicExpr& se) {
    const std::string& dst = st.defs[0];
    const std::string tsrc = trim_ws(st.operands[1]);
    const int cur_bb = ctx.active_cur_bb;
    int dbits = ptx_type_bits(cvt_dtype);
    int sbits = ptx_type_bits(cvt_stype);
    bool has_sat = false;
    for (const auto& m : st.modifiers) {
        if (m == "sat") {
            has_sat = true;
            break;
        }
    }
    if (has_sat || (dbits > 0 && dbits < 32 && dbits == sbits)) {
        // Saturated or sub-32-bit same-width cvt may clamp/wrap: clear affine/bound facts!
        SymbolicExpr sat_e;
        sat_e.is_cta_uniform = se.is_cta_uniform;
        sat_e.is_warp_uniform = se.is_warp_uniform;
        if (is_ptx_unsigned_type_tok(cvt_dtype) && dbits > 0 && dbits < 32) {
            sat_e.is_known_nonneg = true;
            sat_e.has_const_range = true;
            sat_e.min_val = 0;
            sat_e.max_val = (1LL << dbits) - 1;
            sat_e.s32_ub = s32_ub_const(static_cast<uint64_t>(sat_e.max_val));
        }
        se = sat_e;
        return;
    }
    if (dbits == 64 && sbits == 32 && !tsrc.empty() && tsrc[0] == '%' &&
        ctx.def_cnt(dst) <= 1 && ctx.def_cnt(tsrc) <= 1 &&
        ctx.reg_strictly_dom_stmt(tsrc, cur_bb, st.id)) {
        ctx.widen32_src[dst] = Widen32Entry{tsrc, cur_bb, st.id};
    }
    if (dbits > 0 && sbits > 0 && dbits < sbits) {
        // Sound 32<->64 truncation identity: low 32 bits of sext/zext(r32) == r32,
        // strictly guarded by SSA dominance across loops so prev-iter values never alias!
        auto wit = (dbits == 32 && sbits == 64 && ctx.def_cnt(dst) <= 1) ? ctx.widen32_src.find(tsrc)
                                                                          : ctx.widen32_src.end();
        const bool widen_dom_ok =
            (wit != ctx.widen32_src.end() &&
             ctx.def_cnt(wit->second.src) <= 1 &&
             ((wit->second.def_bb == cur_bb && wit->second.def_stmt < st.id) ||
              (wit->second.def_bb != cur_bb && ctx.fn.dominates(wit->second.def_bb, cur_bb))) &&
             ctx.reg_strictly_dom_stmt(wit->second.src, cur_bb, st.id) &&
             (!ctx.is_reg_loop_mutated_at(wit->second.src, cur_bb) || wit->second.def_bb == cur_bb));
        if (widen_dom_ok) {
            se = lookup_symbolic_expr(wit->second.src, ctx.exprs, ctx.shared_map);
            ctx.out_state.reg_equiv[dst] = wit->second.src;
        } else {
            // Narrowing conversion (e.g. cvt.u32.u64): may truncate high bits -> clear affine/range facts!
            SymbolicExpr narrow;
            narrow.is_cta_uniform = se.is_cta_uniform;
            narrow.is_warp_uniform = se.is_warp_uniform;
            if (is_ptx_unsigned_type_tok(cvt_dtype) && dbits < 32) {
                narrow.is_known_nonneg = true;
                narrow.has_const_range = true;
                narrow.min_val = 0;
                narrow.max_val = (1LL << dbits) - 1;
                narrow.s32_ub = s32_ub_const(static_cast<uint64_t>(narrow.max_val));
            }
            se = narrow;
        }
        return;
    }
    // Soundness: ONLY zero-extension from a STRICTLY NARROWER unsigned type guarantees signed non-negativity,
    // and only when the source fits in [0, 2^sbits - 1] may prior affine/index/param relations survive.
    if (dbits > sbits && is_ptx_unsigned_type_tok(cvt_stype)) {
        eval_cvt_zext(ctx, tsrc, dbits, sbits, se);
    } else if (dbits > sbits && !is_ptx_unsigned_type_tok(cvt_stype)) {
        eval_cvt_sext(tsrc, dbits, sbits, se);
    } else if (se.index_reg.empty() && !tsrc.empty() && tsrc[0] == '%' &&
               (is_ptx_unsigned_type_tok(cvt_stype) || se.is_known_nonneg || dbits >= sbits)) {
        se.index_reg = tsrc;
        se.index_scale = 1;
    }
}

void eval_mov_cvt_cvta(SymbolicEvalContext& ctx, const PtxStmt& st) {
    const std::string& dst = st.defs[0];
    const std::string& src = st.operands[1];
    std::string tsrc = trim_ws(src);
    const int cur_bb = ctx.active_cur_bb;

    // Reject float cvt/mov and sub-32-bit mov from integer symbolic tracking (W1.1)
    std::string cvt_dtype, cvt_stype;
    bool is_cvt_float = false;
    if (st.base_opcode == "cvt") {
        parse_cvt_types(st, cvt_dtype, cvt_stype);
        is_cvt_float = is_ptx_float_type_tok(cvt_dtype) || is_ptx_float_type_tok(cvt_stype);
    } else if (is_float_ptx_op(st) || (st.base_opcode == "mov" && is_sub32_int_op(st))) {
        is_cvt_float = true;
    }
    if (is_cvt_float) {
        SymbolicExpr se = lookup_symbolic_expr(src, ctx.exprs, ctx.shared_map);
        SymbolicExpr flt;
        flt.is_cta_uniform = se.is_cta_uniform;
        flt.is_warp_uniform = se.is_warp_uniform;
        assign_or_merge_def(ctx, dst, flt, false);
        return;
    }

    if (st.base_opcode == "mov" &&
        (ctx.def_cnt(dst) <= 1 || (ctx.final_snap_pass && !ctx.can_other_def_reach(dst, cur_bb, cur_bb))) &&
        !ctx.is_reg_loop_mutated_at(dst, cur_bb)) {
        auto tit = ctx.out_state.reg_is_tid_axis.find(tsrc);
        if (tit != ctx.out_state.reg_is_tid_axis.end()) ctx.out_state.reg_is_tid_axis[dst] = tit->second;
        auto cit = ctx.out_state.reg_is_ctaid_axis.find(tsrc);
        if (cit != ctx.out_state.reg_is_ctaid_axis.end()) ctx.out_state.reg_is_ctaid_axis[dst] = cit->second;
        auto nit = ctx.out_state.reg_is_ntid_axis.find(tsrc);
        if (nit != ctx.out_state.reg_is_ntid_axis.end()) ctx.out_state.reg_is_ntid_axis[dst] = nit->second;
        auto gnit = ctx.out_state.reg_is_nctaid_axis.find(tsrc);
        if (gnit != ctx.out_state.reg_is_nctaid_axis.end()) ctx.out_state.reg_is_nctaid_axis[dst] = gnit->second;
        auto gsit = ctx.out_state.reg_is_grid_stride_axis.find(tsrc);
        if (gsit != ctx.out_state.reg_is_grid_stride_axis.end()) ctx.out_state.reg_is_grid_stride_axis[dst] = gsit->second;
    }
    SymbolicExpr se = lookup_symbolic_expr(src, ctx.exprs, ctx.shared_map);
    if (st.base_opcode == "mov" && is_32bit_narrow_int_op(st) && se.is_const) {
        int32_t sv32 = static_cast<int32_t>(static_cast<uint32_t>(se.const_val));
        se.const_val = static_cast<int64_t>(sv32);
        se.min_val = se.max_val = se.const_val;
        se.is_known_nonneg = (sv32 >= 0);
        se.s32_ub = (sv32 >= 0) ? s32_ub_const(static_cast<uint64_t>(sv32)) : S32UpperBound{};
        se.known_zero_bits = ~static_cast<uint32_t>(sv32);
    }
    if (ctx.out_state.iv_facts.count(dst) && ctx.out_state.iv_facts[dst].bound_param_index >= 0) {
        se.iv_bound_param_index = ctx.out_state.iv_facts[dst].bound_param_index;
    }
    if (ctx.fn.local_symbols.count(tsrc)) {
        se.prov = RegProvenanceKind::LocalStack;
        se.addr_form = AddrSpaceForm::StateSpaceSpecific;
        se.symbol_name = tsrc;
        se.byte_offset = 0;
        se.is_exact_const_offset = true;
        se.is_cta_uniform = false;
        se.is_warp_uniform = false;
    } else if (ctx.global_map.count(tsrc)) {
        se.prov = RegProvenanceKind::GlobalSymbol;
        se.addr_form = AddrSpaceForm::Generic;
        se.symbol_name = tsrc;
        se.byte_offset = 0;
        se.is_exact_const_offset = true;
        se.is_cta_uniform = true;
        se.is_warp_uniform = true;
    } else if (ctx.const_map.count(tsrc)) {
        se.prov = RegProvenanceKind::ConstAddr;
        se.addr_form = AddrSpaceForm::StateSpaceSpecific;
        se.symbol_name = tsrc;
        se.byte_offset = 0;
        se.is_exact_const_offset = true;
        se.is_cta_uniform = true;
        se.is_warp_uniform = true;
        se.known_align_mult = ctx.const_map.at(tsrc).align;
    }
    if (st.base_opcode == "cvta") {
        eval_cvta_modifiers(st, se);
    }
    if (st.base_opcode == "cvt") {
        eval_cvt_semantics(ctx, st, cvt_dtype, cvt_stype, se);
    }
    assign_or_merge_def(ctx, dst, se, false);
}

void eval_rem(SymbolicEvalContext& ctx, const PtxStmt& st) {
    const std::string& dst = st.defs[0];
    SymbolicExpr a = lookup_symbolic_expr(st.operands[1], ctx.exprs, ctx.shared_map);
    SymbolicExpr b = lookup_symbolic_expr(st.operands[2], ctx.exprs, ctx.shared_map);
    SymbolicExpr out;
    out.is_cta_uniform = a.is_cta_uniform && b.is_cta_uniform;
    out.is_warp_uniform = a.is_warp_uniform && b.is_warp_uniform;
    bool is_u = (!st.modifiers.empty() && (st.modifiers[0] == "u32" || st.modifiers[0] == "u64"));
    int64_t bv = b.is_const ? normalize_const_for_op(b.const_val, st) : 0;
    if (is_u) {
        // Soundness: rem.u32(a, b) can have bit 31 set unless b <= INT32_MAX!
        if (b.is_const && bv > 0 && bv <= 0x7FFFFFFFLL) {
            out.is_known_nonneg = true;
            out.has_const_range = true;
            out.min_val = 0;
            out.max_val = bv - 1;
            out.s32_ub = s32_ub_const(static_cast<uint64_t>(bv - 1));
        } else if (b.bound_param_index >= 0) {
            out.is_known_nonneg = false;
            out.iv_bound_param_index = b.bound_param_index;
            out.iv_require_positive = true;
            out.ub_factor_count = 1;
            out.ub_factors[0] = b.bound_param_index;
            out.s32_ub.valid = true;
            out.s32_ub.param_index = b.bound_param_index;
            out.s32_ub.param_scale = 1;
            out.s32_ub.add_req_pos(b.bound_param_index);
        } else if (b.prod_count >= 2) {
            S32UpperBound ru;
            ru.valid = true;
            ru.prod_count = b.prod_count;
            bool ok_rp = true;
            for (int fi = 0; fi < b.prod_count; ++fi) {
                ru.prod_factors[fi] = b.prod_params[fi];
                ok_rp = ok_rp && ru.add_req_pos(b.prod_params[fi]);
            }
            if (ok_rp) {
                out.s32_ub = ru;
                out.ub_factor_count = b.prod_count;
                for (int fi = 0; fi < b.prod_count; ++fi) out.ub_factors[fi] = b.prod_params[fi];
            }
        }
    } else {
        // Soundness: Signed rem.s32/s64 requires divisor proven non-zero (b != 0 or b > 0 param)!
        if (b.is_const && bv != 0) {
            if (a.is_known_nonneg) {
                out.is_known_nonneg = true;
                out.s32_ub = a.s32_ub;
                if (bv > 0 && bv <= 0x7FFFFFFFLL) {
                    out.has_const_range = true;
                    out.min_val = 0;
                    out.max_val = bv - 1;
                    out.s32_ub = s32_ub_const(static_cast<uint64_t>(bv - 1));
                }
            } else if (a.s32_ub.valid) {
                out.s32_ub = a.s32_ub;
            }
        } else if (b.bound_param_index >= 0 && (a.is_known_nonneg || a.s32_ub.valid)) {
            S32UpperBound ru;
            if (a.s32_ub.valid) {
                ru = a.s32_ub;
            } else {
                ru.valid = true;
                ru.param_index = b.bound_param_index;
                ru.param_scale = 1;
            }
            if (ru.add_req_pos(b.bound_param_index)) {
                out.s32_ub = ru;
                out.iv_bound_param_index = b.bound_param_index;
                out.iv_require_positive = true;
                out.ub_factor_count = 1;
                out.ub_factors[0] = b.bound_param_index;
                if (ctx.def_cnt(dst) <= 1) {
                    DivRemFact rf;
                    rf.num_reg = trim_ws(st.operands[1]);
                    rf.denom_param = b.bound_param_index;
                    rf.denom_params[0] = b.bound_param_index;
                    rf.denom_count = 1;
                    ctx.rem_defs[dst] = rf;
                }
            }
        } else if (b.prod_count >= 2 && (a.is_known_nonneg || a.s32_ub.valid)) {
            S32UpperBound ru;
            bool can_build = false;
            if (a.is_known_nonneg) {
                ru.valid = true;
                ru.prod_count = b.prod_count;
                for (int fi = 0; fi < b.prod_count; ++fi) ru.prod_factors[fi] = b.prod_params[fi];
                can_build = (!a.s32_ub.valid || ru.merge_req_pos_from(a.s32_ub));
            } else if (a.s32_ub.valid && a.s32_ub.param_index < 0 && a.s32_ub.prod_count == 0) {
                // Preserve dividend's linear grid/block s32_ub (e.g. gx*bx <= INT32_MAX) AND add prod_factors!
                ru = a.s32_ub;
                ru.prod_count = b.prod_count;
                for (int fi = 0; fi < b.prod_count; ++fi) ru.prod_factors[fi] = b.prod_params[fi];
                can_build = true;
            } else if (a.s32_ub.valid && a.s32_ub.prod_count >= b.prod_count) {
                bool used_a[KG_MAX_PROD_FACTORS] = {false, false, false, false, false};
                bool sub_ok = true;
                for (int bi = 0; bi < b.prod_count; ++bi) {
                    bool f = false;
                    for (int ai = 0; ai < a.s32_ub.prod_count; ++ai) {
                        if (!used_a[ai] && a.s32_ub.prod_factors[ai] == b.prod_params[bi]) {
                            used_a[ai] = true;
                            f = true;
                            break;
                        }
                    }
                    if (!f) {
                        sub_ok = false;
                        break;
                    }
                }
                if (sub_ok) {
                    ru = a.s32_ub;
                    can_build = true;
                    for (int ai = 0; ai < a.s32_ub.prod_count && can_build; ++ai) {
                        if (a.s32_ub.prod_factors[ai] >= 0) can_build = ru.add_req_pos(a.s32_ub.prod_factors[ai]);
                    }
                }
            }
            for (int fi = 0; fi < b.prod_count && can_build; ++fi) {
                can_build = ru.add_req_pos(b.prod_params[fi]);
            }
            if (can_build) {
                out.s32_ub = ru;
                out.ub_factor_count = b.prod_count;
                for (int fi = 0; fi < b.prod_count; ++fi) out.ub_factors[fi] = b.prod_params[fi];
            }
        }
    }
    assign_or_merge_def(ctx, dst, out, false);
}

void eval_shl(SymbolicEvalContext& ctx, const PtxStmt& st) {
    const std::string& dst = st.defs[0];
    SymbolicExpr lhs = lookup_symbolic_expr(st.operands[1], ctx.exprs, ctx.shared_map);
    SymbolicExpr rhs = lookup_symbolic_expr(st.operands[2], ctx.exprs, ctx.shared_map);
    SymbolicExpr out;
    out.is_cta_uniform = lhs.is_cta_uniform && rhs.is_cta_uniform;
    out.is_warp_uniform = lhs.is_warp_uniform && rhs.is_warp_uniform;
    const bool is32 = is_32bit_narrow_int_op(st);
    if (rhs.is_const && rhs.const_val == 0) {
        out.is_known_nonneg = lhs.is_known_nonneg;
        out.s32_ub = lhs.s32_ub;
    }
    if (rhs.is_const && rhs.const_val >= 0 && rhs.const_val <= 30) {
        int64_t mult = (1LL << rhs.const_val);
        if (lhs.is_const) {
            int64_t lv = normalize_const_for_op(lhs.const_val, st);
            int64_t val = is32 ? static_cast<int64_t>(static_cast<uint32_t>(lv) << rhs.const_val)
                               : static_cast<int64_t>(static_cast<uint64_t>(lv) << rhs.const_val);
            if (is32 && val >= 0x80000000LL) {
                val = static_cast<int64_t>(static_cast<int32_t>(static_cast<uint32_t>(val)));
            }
            out.is_const = true;
            out.const_val = val;
            out.has_const_range = true;
            out.min_val = out.max_val = out.const_val;
            out.is_known_nonneg = (out.const_val >= 0);
            if (out.const_val >= 0 && out.const_val <= 0x7FFFFFFFLL) {
                out.s32_ub = s32_ub_const(static_cast<uint64_t>(out.const_val));
            }
            out.is_tid_affine = can_propagate_tid_affine(0, 0, 0, out.const_val, out.const_val, is32);
            if (out.is_tid_affine) out.tid_min_extra = out.tid_max_extra = out.const_val;
            out.known_align_mult = low_pow2_factor(out.const_val);
            out.known_zero_bits = ~static_cast<uint32_t>(out.const_val);
        } else {
            int64_t base_scale = lhs.index_scale ? lhs.index_scale : 1;
            if (std::abs(base_scale) <= (1LL << 40) / mult &&
                std::abs(lhs.byte_offset) <= (1LL << 40) / mult) {
                out.index_reg = lhs.index_reg.empty() ? trim_ws(st.operands[1]) : lhs.index_reg;
                out.index_scale = base_scale * mult;
                out.byte_offset = lhs.byte_offset * mult;
            }
            out.uses_32bit_byte_offset = lhs.uses_32bit_byte_offset || (is32 && mult > 1);
            out.known_align_mult = std::min<uint32_t>(4096u, lhs.known_align_mult * low_pow2_factor(mult));
            out.known_zero_bits =
                (rhs.const_val == 0)
                    ? lhs.known_zero_bits
                    : ((lhs.known_zero_bits << static_cast<uint32_t>(rhs.const_val)) |
                       ((1u << static_cast<uint32_t>(rhs.const_val)) - 1u));
            if (lhs.s32_ub.valid) {
                out.s32_ub = s32_ub_scale(lhs.s32_ub, static_cast<uint64_t>(mult));
                if (out.s32_ub.is_pure_const()) out.is_known_nonneg = true;
            }
            if (lhs.is_2d_index) {
                out.is_2d_index = true;
                out.row_reg = lhs.row_reg;
                out.col_reg = lhs.col_reg;
                out.stride_param_index = lhs.stride_param_index;
                out.row_const_shift = lhs.row_const_shift;
            }
            if (!lhs.div_mul_num_reg.empty() && lhs.stride_param_index >= 0) {
                out.div_mul_num_reg = lhs.div_mul_num_reg;
                out.stride_param_index = lhs.stride_param_index;
            }
            if (lhs.sub_tid_axis >= 0 && lhs.sub_tid_scale > 0 && lhs.sub_tid_scale <= (1LL << 30) / mult) {
                out.sub_tid_axis = lhs.sub_tid_axis;
                out.sub_tid_scale = lhs.sub_tid_scale * mult;
                out.sub_tid_src_reg = lhs.sub_tid_src_reg;
                out.sub_tid_sub_reg = lhs.sub_tid_sub_reg;
                out.sub_tid_bb = lhs.sub_tid_bb;
                out.sub_tid_stmt = lhs.sub_tid_stmt;
            }
            if (lhs.has_const_range && lhs.min_val >= 0) {
                int64_t max_lim = is32 ? 0x7FFFFFFFLL : INT64_MAX;
                if (lhs.max_val <= max_lim / mult) {
                    out.has_const_range = true;
                    out.min_val = lhs.min_val * mult;
                    out.max_val = lhs.max_val * mult;
                    out.is_known_nonneg = true;
                    if (out.max_val <= 0x7FFFFFFFLL) {
                        out.s32_ub = s32_ub_const(static_cast<uint64_t>(out.max_val));
                    }
                }
            }
            if (lhs.is_tid_affine &&
                std::abs(lhs.tid_x_coeff) <= (1LL << 40) / mult &&
                std::abs(lhs.tid_y_coeff) <= (1LL << 40) / mult &&
                std::abs(lhs.tid_z_coeff) <= (1LL << 40) / mult &&
                std::abs(lhs.tid_min_extra) <= (1LL << 40) / mult &&
                std::abs(lhs.tid_max_extra) <= (1LL << 40) / mult &&
                can_propagate_tid_affine(lhs.tid_x_coeff * mult, lhs.tid_y_coeff * mult,
                                         lhs.tid_z_coeff * mult, lhs.tid_min_extra * mult,
                                         lhs.tid_max_extra * mult, is32)) {
                out.is_tid_affine = true;
                out.tid_x_coeff = lhs.tid_x_coeff * mult;
                out.tid_y_coeff = lhs.tid_y_coeff * mult;
                out.tid_z_coeff = lhs.tid_z_coeff * mult;
                out.tid_min_extra = lhs.tid_min_extra * mult;
                out.tid_max_extra = lhs.tid_max_extra * mult;
            }
            if (lhs.is_gb_affine && mult <= 1048576) {
                bool ok_gb = (lhs.gb_const >= 0 && lhs.gb_const <= 1048576 / mult);
                for (int a = 0; a < 3 && ok_gb; ++a) {
                    if (lhs.gb_ctaid_coeff[a] < 0 || lhs.gb_tid_coeff[a] < 0 ||
                        lhs.gb_ctaid_coeff[a] > 1048576 / mult ||
                        lhs.gb_tid_coeff[a] > 1048576 / mult) ok_gb = false;
                }
                if (ok_gb) {
                    out.is_gb_affine = true;
                    for (int a = 0; a < 3; ++a) {
                        out.gb_ctaid_coeff[a] = lhs.gb_ctaid_coeff[a] * mult;
                        out.gb_tid_coeff[a] = lhs.gb_tid_coeff[a] * mult;
                    }
                    out.gb_const = lhs.gb_const * mult;
                }
            }
            copy_gb2d(out, lhs);
            copy_ub_meta(out, lhs);
            if (lhs.bound_param_index >= 0) {
                out.scaled_param_index = lhs.bound_param_index;
                out.scaled_param_bytes = mult;
                if (mult == 2) out.doubled_param_index = lhs.bound_param_index;
            } else if (lhs.scaled_param_index >= 0 && lhs.scaled_param_bytes > 0 &&
                       lhs.scaled_param_bytes <= (1LL << 30) / mult) {
                out.scaled_param_index = lhs.scaled_param_index;
                out.scaled_param_bytes = lhs.scaled_param_bytes * mult;
            }
            if (lhs.rope_denom_param_index >= 0) {
                out.rope_denom_param_index = lhs.rope_denom_param_index;
            }
        }
    }
    refine_known_zero_bits_from_range(out);
    assign_or_merge_def(ctx, dst, out, false);
}

void eval_shr(SymbolicEvalContext& ctx, const PtxStmt& st) {
    const std::string& dst = st.defs[0];
    SymbolicExpr lhs = lookup_symbolic_expr(st.operands[1], ctx.exprs, ctx.shared_map);
    SymbolicExpr rhs = lookup_symbolic_expr(st.operands[2], ctx.exprs, ctx.shared_map);
    SymbolicExpr out;
    out.is_cta_uniform = lhs.is_cta_uniform && rhs.is_cta_uniform;
    out.is_warp_uniform = lhs.is_warp_uniform && rhs.is_warp_uniform;
    const bool is32 = is_32bit_narrow_int_op(st);
    bool is_u = (!st.modifiers.empty() &&
                 (st.modifiers[0] == "u32" || st.modifiers[0] == "u64" ||
                  st.modifiers[0] == "b32" || st.modifiers[0] == "b64"));
    // NVCC signed divide-by-power-of-2 `(P + B) / 2^k` tracker:
    //   t2 = shr.s32 t1, 31; t3 = shr.u32 t2, 32-k; t4 = add.s32 t1, t3; dst = shr.s32 t4, k;
    if (is32 && rhs.is_const && ctx.def_cnt(dst) <= 1) {
        std::string op1_s = trim_ws(st.operands[1]);
        if (!is_u && rhs.const_val == 31 && !op1_s.empty() && op1_s[0] == '%') {
            ctx.shr31_src[dst] = op1_s;
        } else if (is_u && rhs.const_val >= 16 && rhs.const_val <= 31) {
            auto s31 = ctx.shr31_src.find(op1_s);
            if (s31 != ctx.shr31_src.end()) {
                int k = static_cast<int>(32 - rhs.const_val);
                if (k >= 1 && k <= 16) ctx.sdiv_bias_adj[dst] = {s31->second, k};
            }
        } else if (!is_u && rhs.const_val >= 1 && rhs.const_val <= 16) {
            auto sr = ctx.sdiv_ready.find(op1_s);
            if (sr != ctx.sdiv_ready.end() && sr->second.second == static_cast<int>(rhs.const_val)) {
                const std::string& num_r = sr->second.first;
                int k = sr->second.second;
                auto ae_num = lookup_symbolic_expr(num_r, ctx.exprs, ctx.shared_map);
                if (ae_num.bound_param_index >= 0) {
                    out.cdiv_param_index = ae_num.bound_param_index;
                    out.cdiv_shift = k;
                    out.cdiv_bias = 0;
                } else {
                    auto ac = ctx.out_state.add_const_alias.find(num_r);
                    if (ac != ctx.out_state.add_const_alias.end() &&
                        ac->second.second >= 0 && ac->second.second < (1LL << k)) {
                        auto bp = lookup_symbolic_expr(ac->second.first, ctx.exprs, ctx.shared_map);
                        if (bp.bound_param_index >= 0) {
                            out.cdiv_param_index = bp.bound_param_index;
                            out.cdiv_shift = k;
                            out.cdiv_bias = ac->second.second;
                        }
                    }
                }
            }
        }
        if (out.cdiv_param_index < 0 && rhs.const_val >= 1 && rhs.const_val <= 16 &&
            (is_u || lhs.is_known_nonneg)) {
            int k = static_cast<int>(rhs.const_val);
            if (lhs.bound_param_index >= 0) {
                out.cdiv_param_index = lhs.bound_param_index;
                out.cdiv_shift = k;
                out.cdiv_bias = 0;
            } else {
                auto ac = ctx.out_state.add_const_alias.find(op1_s);
                if (ac != ctx.out_state.add_const_alias.end() &&
                    ac->second.second >= 0 && ac->second.second < (1LL << k)) {
                    auto bp = lookup_symbolic_expr(ac->second.first, ctx.exprs, ctx.shared_map);
                    if (bp.bound_param_index >= 0) {
                        out.cdiv_param_index = bp.bound_param_index;
                        out.cdiv_shift = k;
                        out.cdiv_bias = ac->second.second;
                    }
                }
            }
        }
    }
    if (rhs.is_const && rhs.const_val >= 0 && rhs.const_val <= 30 && (is_u || lhs.is_known_nonneg || lhs.s32_ub.valid)) {
        out.is_known_nonneg = (is_u && rhs.const_val >= 1) || lhs.is_known_nonneg;
        if (lhs.s32_ub.valid) out.s32_ub = lhs.s32_ub;
        // Soundness: known_zero_bits is 32-bit; shr.u64/b64 shifts upper bits 32..63 into bits 0..31!
        if (is_u && is32) {
            uint32_t sh = static_cast<uint32_t>(rhs.const_val);
            out.known_zero_bits = (sh == 0) ? lhs.known_zero_bits
                                            : ((lhs.known_zero_bits >> sh) | (~0u << (32u - sh)));
        }
        if (lhs.is_const && lhs.const_val >= 0 && lhs.const_val <= 0x7FFFFFFFLL) {
            out.is_const = true;
            out.const_val = lhs.const_val >> rhs.const_val;
            out.has_const_range = true;
            out.min_val = out.max_val = out.const_val;
            out.s32_ub = s32_ub_const(static_cast<uint64_t>(out.const_val));
            out.is_tid_affine = true;
            out.tid_min_extra = out.tid_max_extra = out.const_val;
            out.known_align_mult = low_pow2_factor(out.const_val);
            out.known_zero_bits = ~static_cast<uint32_t>(out.const_val);
        } else if (lhs.has_const_range && lhs.min_val >= 0) {
            out.has_const_range = true;
            out.min_val = lhs.min_val >> rhs.const_val;
            out.max_val = lhs.max_val >> rhs.const_val;
            if (out.max_val <= 0x7FFFFFFFLL) out.s32_ub = s32_ub_const(static_cast<uint64_t>(out.max_val));
            if (out.max_val <= 1048576) {
                out.is_gb_affine = true;
                out.gb_const = out.max_val;
            }
            out.is_tid_affine = can_propagate_tid_affine(0, 0, 0, out.min_val, out.max_val, is32);
            if (out.is_tid_affine) {
                out.tid_min_extra = out.min_val;
                out.tid_max_extra = out.max_val;
            }
            out.known_align_mult = std::max<uint32_t>(1u, lhs.known_align_mult >> std::min<int64_t>(rhs.const_val, 30));
        } else {
            out.known_align_mult = std::max<uint32_t>(1u, lhs.known_align_mult >> std::min<int64_t>(rhs.const_val, 30));
        }
    }
    refine_known_zero_bits_from_range(out);
    assign_or_merge_def(ctx, dst, out, false);
}

void eval_bfe(SymbolicEvalContext& ctx, const PtxStmt& st) {
    const std::string& dst = st.defs[0];
    SymbolicExpr a = lookup_symbolic_expr(st.operands[1], ctx.exprs, ctx.shared_map);
    SymbolicExpr pos = lookup_symbolic_expr(st.operands[2], ctx.exprs, ctx.shared_map);
    SymbolicExpr len = lookup_symbolic_expr(st.operands[3], ctx.exprs, ctx.shared_map);
    SymbolicExpr out;
    out.is_cta_uniform = a.is_cta_uniform && pos.is_cta_uniform && len.is_cta_uniform;
    out.is_warp_uniform = a.is_warp_uniform && pos.is_warp_uniform && len.is_warp_uniform;
    bool is_u = (!st.modifiers.empty() && (st.modifiers[0] == "u32" || st.modifiers[0] == "u64"));
    if (is_u && len.is_const && len.const_val >= 0 && len.const_val <= 30) {
        out.is_known_nonneg = true;
        out.has_const_range = true;
        out.min_val = 0;
        out.max_val = (1LL << len.const_val) - 1;
        out.s32_ub = s32_ub_const(static_cast<uint64_t>(out.max_val));
        out.is_tid_affine = true;
        out.tid_min_extra = 0;
        out.tid_max_extra = out.max_val;
        if (out.max_val <= 1048576) {
            out.is_gb_affine = true;
            out.gb_const = out.max_val;
        }
        if (len.const_val == 0) out.known_align_mult = 4096u;
        out.known_zero_bits = (len.const_val == 0)
            ? 0xFFFFFFFFu
            : ~((1u << static_cast<uint32_t>(len.const_val)) - 1u);
    }
    refine_known_zero_bits_from_range(out);
    assign_or_merge_def(ctx, dst, out, false);
}

void eval_div(SymbolicEvalContext& ctx, const PtxStmt& st) {
    const std::string& dst = st.defs[0];
    SymbolicExpr a = lookup_symbolic_expr(st.operands[1], ctx.exprs, ctx.shared_map);
    SymbolicExpr b = lookup_symbolic_expr(st.operands[2], ctx.exprs, ctx.shared_map);
    SymbolicExpr out;
    out.is_cta_uniform = a.is_cta_uniform && b.is_cta_uniform;
    out.is_warp_uniform = a.is_warp_uniform && b.is_warp_uniform;
    const bool is32 = is_32bit_narrow_int_op(st);
    const bool is_u = (!st.modifiers.empty() && (st.modifiers[0] == "u32" || st.modifiers[0] == "u64"));
    const int64_t bv = b.is_const ? normalize_const_for_op(b.const_val, st) : 0;
    const bool b_known_pos = (b.is_const && bv > 0 && (!is32 || bv <= 0x7FFFFFFFLL)) ||
                             (b.has_const_range && b.min_val > 0);
    // Soundness: div.s32 requires divisor strictly positive (D > 0) AND when D is a
    // multi-factor 32-bit product `P1 * ... * Pk`, we MUST ALSO prove `prod(P_i) <= INT32_MAX`
    // via `du.prod_factors` (preventing 65537 * 65535 = -1 negative wraparound!).
    auto handle_param_or_prod_div = [&]() {
        int d_params[KG_MAX_PROD_FACTORS] = {-1, -1, -1, -1, -1};
        int d_cnt = 0;
        if (b.bound_param_index >= 0) {
            d_params[0] = b.bound_param_index;
            d_cnt = 1;
        } else if (b.prod_count >= 2) {
            d_cnt = b.prod_count;
            for (int fi = 0; fi < d_cnt; ++fi) d_params[fi] = b.prod_params[fi];
        }
        if (d_cnt <= 0) return;
        S32UpperBound du;
        bool ok_rp = false;
        if (a.s32_ub.valid) {
            du = a.s32_ub;
            ok_rp = true;
        } else if (is32 && !is_u && a.is_known_nonneg) {
            du = s32_ub_const(0x7FFFFFFFULL);
            ok_rp = true;
        }
        if (ok_rp && d_cnt >= 2) {
            // Must prove prod(d_params) <= INT32_MAX inside du!
            if (du.param_index < 0 && du.prod_count == 0) {
                du.prod_count = d_cnt;
                for (int fi = 0; fi < d_cnt; ++fi) du.prod_factors[fi] = d_params[fi];
            } else if (du.prod_count >= d_cnt) {
                // Verify d_params is a sub-multiset of du.prod_factors (all req_pos >= 1,
                // and NoS32Overflow checks nonzero_prod <= INT32_MAX, hence prod(d_params) <= INT32_MAX!)
                bool used[KG_MAX_PROD_FACTORS] = {false, false, false, false, false};
                for (int di = 0; di < d_cnt && ok_rp; ++di) {
                    bool found = false;
                    for (int mi = 0; mi < du.prod_count; ++mi) {
                        if (!used[mi] && du.prod_factors[mi] == d_params[di]) {
                            used[mi] = true;
                            found = true;
                            break;
                        }
                    }
                    if (!found) ok_rp = false;
                }
            } else {
                ok_rp = false;
            }
        }
        for (int fi = 0; fi < d_cnt && ok_rp; ++fi) {
            ok_rp = du.add_req_pos(d_params[fi]);
        }
        if (ok_rp) {
            out.s32_ub = du;
        }
        if (ctx.def_cnt(dst) <= 1) {
            DivRemFact df;
            df.num_reg = trim_ws(st.operands[1]);
            df.denom_param = (d_cnt == 1) ? d_params[0] : -1;
            df.denom_count = d_cnt;
            for (int fi = 0; fi < d_cnt; ++fi) df.denom_params[fi] = d_params[fi];
            ctx.div_defs[dst] = df;
        }
        // Immediate quotient cancellation when dividend already carries ub_factors (e.g. (idx % (C*L)) / L)
        if (ok_rp && a.ub_factor_count > d_cnt) {
            bool used[KG_MAX_PROD_FACTORS] = {false, false, false, false, false};
            bool all_found = true;
            for (int di = 0; di < d_cnt; ++di) {
                bool found = false;
                for (int ai = 0; ai < a.ub_factor_count; ++ai) {
                    if (!used[ai] && a.ub_factors[ai] == d_params[di]) {
                        used[ai] = true;
                        found = true;
                        break;
                    }
                }
                if (!found) {
                    all_found = false;
                    break;
                }
            }
            if (all_found) {
                out.ub_factor_count = 0;
                for (int ai = 0; ai < a.ub_factor_count; ++ai) {
                    if (!used[ai]) out.ub_factors[out.ub_factor_count++] = a.ub_factors[ai];
                }
                if (out.ub_factor_count == 1 && out.ub_factors[0] >= 0) {
                    out.iv_bound_param_index = out.ub_factors[0];
                }
            }
        }
    };
    if (!is_u) {
        if (a.is_known_nonneg && b_known_pos) {
            out.is_known_nonneg = true;
            out.s32_ub = a.s32_ub;
        } else if (a.s32_ub.valid && b_known_pos) {
            out.s32_ub = a.s32_ub;
        } else if ((a.is_known_nonneg || a.s32_ub.valid) && (b.bound_param_index >= 0 || b.prod_count >= 2)) {
            handle_param_or_prod_div();
        }
    } else {
        if (b.is_const && bv >= 2 && (!is32 || bv <= 0xFFFFFFFFLL)) {
            out.is_known_nonneg = true;
            if (a.s32_ub.valid) out.s32_ub = a.s32_ub;
        } else if (a.is_known_nonneg && b_known_pos) {
            out.is_known_nonneg = true;
            out.s32_ub = a.s32_ub;
        } else if ((a.is_known_nonneg || a.s32_ub.valid) && (b.bound_param_index >= 0 || b.prod_count >= 2)) {
            handle_param_or_prod_div();
        }
    }
    assign_or_merge_def(ctx, dst, out, false);
}

void eval_mul_scale_by_const(
    const PtxStmt& st, const SymbolicExpr& x, const std::string& x_op, int64_t k, SymbolicExpr& out) {
    const bool is32 = is_32bit_narrow_int_op(st);
    int64_t base_scale = x.index_scale ? x.index_scale : 1;
    if (std::abs(base_scale) <= (1LL << 40) / k && std::abs(x.byte_offset) <= (1LL << 40) / k) {
        out.index_reg = x.index_reg.empty() ? trim_ws(x_op) : x.index_reg;
        out.index_scale = base_scale * k;
        out.byte_offset = x.byte_offset * k;
    }
    // Soundness: if `x` is an unscaled root index (index_reg empty, e.g. `row*N+col`
    // or `by*16+ty`) widened by 64-bit `mul.wide.s32` (!is32), the byte-offset
    // multiplication happens in 64-bit, NOT 32-bit! Only 32-bit scaling or already
    // 32-bit byte-scaled expressions taint `uses_32bit_byte_offset`.
    out.uses_32bit_byte_offset =
        (x.index_reg.empty() && !is32) ? false : (x.uses_32bit_byte_offset || (is32 && k > 1));
    out.known_align_mult = std::min<uint32_t>(4096u, x.known_align_mult * low_pow2_factor(k));
    if (x.s32_ub.valid) {
        out.s32_ub = s32_ub_scale(x.s32_ub, static_cast<uint64_t>(k));
        if (out.s32_ub.is_pure_const()) out.is_known_nonneg = true;
    }
    if (x.is_2d_index) {
        out.is_2d_index = true;
        out.row_reg = x.row_reg;
        out.col_reg = x.col_reg;
        out.stride_param_index = x.stride_param_index;
        out.row_const_shift = x.row_const_shift;
    }
    if (!x.div_mul_num_reg.empty() && x.stride_param_index >= 0) {
        out.div_mul_num_reg = x.div_mul_num_reg;
        out.stride_param_index = x.stride_param_index;
    }
    if (x.sub_tid_axis >= 0 && x.sub_tid_scale > 0 && x.sub_tid_scale <= (1LL << 30) / k) {
        out.sub_tid_axis = x.sub_tid_axis;
        out.sub_tid_scale = x.sub_tid_scale * k;
        out.sub_tid_src_reg = x.sub_tid_src_reg;
        out.sub_tid_sub_reg = x.sub_tid_sub_reg;
        out.sub_tid_bb = x.sub_tid_bb;
        out.sub_tid_stmt = x.sub_tid_stmt;
    }
    if (x.has_const_range && x.min_val >= 0) {
        int64_t max_lim = is32 ? 0x7FFFFFFFLL : INT64_MAX;
        if (x.max_val <= max_lim / k) {
            out.has_const_range = true;
            out.min_val = x.min_val * k;
            out.max_val = x.max_val * k;
            out.is_known_nonneg = true;
            if (out.max_val <= 0x7FFFFFFFLL) {
                out.s32_ub = s32_ub_const(static_cast<uint64_t>(out.max_val));
            }
        }
    }
    refine_known_zero_bits_from_range(out);
    if (x.is_tid_affine &&
        std::abs(x.tid_x_coeff) <= (1LL << 40) / k &&
        std::abs(x.tid_y_coeff) <= (1LL << 40) / k &&
        std::abs(x.tid_z_coeff) <= (1LL << 40) / k &&
        std::abs(x.tid_min_extra) <= (1LL << 40) / k &&
        std::abs(x.tid_max_extra) <= (1LL << 40) / k &&
        can_propagate_tid_affine(x.tid_x_coeff * k, x.tid_y_coeff * k,
                                 x.tid_z_coeff * k, x.tid_min_extra * k,
                                 x.tid_max_extra * k, is32)) {
        out.is_tid_affine = true;
        out.tid_x_coeff = x.tid_x_coeff * k;
        out.tid_y_coeff = x.tid_y_coeff * k;
        out.tid_z_coeff = x.tid_z_coeff * k;
        out.tid_min_extra = x.tid_min_extra * k;
        out.tid_max_extra = x.tid_max_extra * k;
    }
    if (x.is_gb_affine && k <= 1048576) {
        bool ok_gb = (x.gb_const >= 0 && x.gb_const <= 1048576 / k);
        for (int a = 0; a < 3 && ok_gb; ++a) {
            if (x.gb_ctaid_coeff[a] < 0 || x.gb_tid_coeff[a] < 0 ||
                x.gb_ctaid_coeff[a] > 1048576 / k ||
                x.gb_tid_coeff[a] > 1048576 / k) ok_gb = false;
        }
        if (ok_gb) {
            out.is_gb_affine = true;
            for (int a = 0; a < 3; ++a) {
                out.gb_ctaid_coeff[a] = x.gb_ctaid_coeff[a] * k;
                out.gb_tid_coeff[a] = x.gb_tid_coeff[a] * k;
            }
            out.gb_const = x.gb_const * k;
        }
    }
    copy_gb2d(out, x);
    copy_ub_meta(out, x);
    if (x.bound_param_index >= 0) {
        out.scaled_param_index = x.bound_param_index;
        out.scaled_param_bytes = k;
        if (k == 2) out.doubled_param_index = x.bound_param_index;
    } else if (x.scaled_param_index >= 0 && x.scaled_param_bytes > 0 &&
               x.scaled_param_bytes <= (1LL << 30) / k) {
        out.scaled_param_index = x.scaled_param_index;
        out.scaled_param_bytes = x.scaled_param_bytes * k;
    }
    if (x.rope_denom_param_index >= 0) {
        out.rope_denom_param_index = x.rope_denom_param_index;
    }
}

void eval_mul_non_const(
    SymbolicEvalContext& ctx, const PtxStmt& st, const SymbolicExpr& a, const SymbolicExpr& b, SymbolicExpr& out) {
    const std::string& dst = st.defs[0];
    const bool is32 = is_32bit_narrow_int_op(st);
    if (ctx.def_cnt(dst) <= 1) {
        std::string op1_s = trim_ws(st.operands[1]);
        std::string op2_s = trim_ws(st.operands[2]);
        auto nt1 = ctx.out_state.reg_is_ntid_axis.find(op1_s);
        auto gn2 = ctx.out_state.reg_is_nctaid_axis.find(op2_s);
        auto nt2 = ctx.out_state.reg_is_ntid_axis.find(op2_s);
        auto gn1 = ctx.out_state.reg_is_nctaid_axis.find(op1_s);
        if (nt1 != ctx.out_state.reg_is_ntid_axis.end() && gn2 != ctx.out_state.reg_is_nctaid_axis.end() &&
            nt1->second == gn2->second) {
            ctx.out_state.reg_is_grid_stride_axis[dst] = nt1->second;
        } else if (nt2 != ctx.out_state.reg_is_ntid_axis.end() && gn1 != ctx.out_state.reg_is_nctaid_axis.end() &&
                   nt2->second == gn1->second) {
            ctx.out_state.reg_is_grid_stride_axis[dst] = nt2->second;
        }
        auto matches_div_denom = [&](const DivRemFact& df, const SymbolicExpr& fac) -> bool {
            if (df.denom_count == 1 && df.denom_param >= 0 && fac.bound_param_index == df.denom_param) {
                return true;
            }
            if (df.denom_count >= 2 && fac.prod_count == df.denom_count) {
                bool used[KG_MAX_PROD_FACTORS] = {false, false, false, false, false};
                for (int fi = 0; fi < df.denom_count; ++fi) {
                    bool f = false;
                    for (int fj = 0; fj < fac.prod_count; ++fj) {
                        if (!used[fj] && fac.prod_params[fj] == df.denom_params[fi]) {
                            used[fj] = true;
                            f = true;
                            break;
                        }
                    }
                    if (!f) return false;
                }
                return true;
            }
            return false;
        };
        auto da = ctx.div_defs.find(op1_s);
        auto db = ctx.div_defs.find(op2_s);
        if (da != ctx.div_defs.end() && matches_div_denom(da->second, b)) {
            ctx.mul_div_defs[dst] = da->second;
        } else if (db != ctx.div_defs.end() && matches_div_denom(db->second, a)) {
            ctx.mul_div_defs[dst] = db->second;
        }
        // Generalized N-factor parameter product (`P0 * P1 * ... * Pk`, k <= 5)
        int af[KG_MAX_PROD_FACTORS], bf[KG_MAX_PROD_FACTORS];
        int ac = 0, bc = 0;
        if (a.bound_param_index >= 0) {
            af[0] = a.bound_param_index;
            ac = 1;
        } else if (a.prod_count >= 2) {
            ac = a.prod_count;
            for (int i = 0; i < ac; ++i) af[i] = a.prod_params[i];
        }
        if (b.bound_param_index >= 0) {
            bf[0] = b.bound_param_index;
            bc = 1;
        } else if (b.prod_count >= 2) {
            bc = b.prod_count;
            for (int i = 0; i < bc; ++i) bf[i] = b.prod_params[i];
        }
        if (ac > 0 && bc > 0 && ac + bc <= KG_MAX_PROD_FACTORS) {
            out.prod_count = ac + bc;
            for (int i = 0; i < ac; ++i) out.prod_params[i] = af[i];
            for (int i = 0; i < bc; ++i) out.prod_params[ac + i] = bf[i];
        }
    }
    if (b.bound_param_index >= 0) {
        out.is_2d_index = true;
        out.row_reg = trim_ws(st.operands[1]);
        out.stride_param_index = b.bound_param_index;
        if (a.is_gb_affine) {
            out.has_gb_2d = true;
            for (int ax = 0; ax < 3; ++ax) {
                out.gb2_row_ctaid[ax] = a.gb_ctaid_coeff[ax];
                out.gb2_row_tid[ax] = a.gb_tid_coeff[ax];
            }
            out.gb2_row_const = a.gb_const;
        }
    } else if (a.bound_param_index >= 0) {
        out.is_2d_index = true;
        out.row_reg = trim_ws(st.operands[2]);
        out.stride_param_index = a.bound_param_index;
        if (b.is_gb_affine) {
            out.has_gb_2d = true;
            for (int ax = 0; ax < 3; ++ax) {
                out.gb2_row_ctaid[ax] = b.gb_ctaid_coeff[ax];
                out.gb2_row_tid[ax] = b.gb_tid_coeff[ax];
            }
            out.gb2_row_const = b.gb_const;
        }
    }
    if (a.has_const_range && b.has_const_range && a.min_val >= 0 && b.min_val >= 0) {
        int64_t max_lim = is32 ? 0x7FFFFFFFLL : INT64_MAX;
        if (b.max_val == 0 || a.max_val <= max_lim / b.max_val) {
            out.has_const_range = true;
            out.min_val = a.min_val * b.min_val;
            out.max_val = a.max_val * b.max_val;
            out.is_known_nonneg = true;
            if (out.max_val <= 0x7FFFFFFFLL) {
                out.s32_ub = s32_ub_const(static_cast<uint64_t>(out.max_val));
            }
        }
    }
    refine_known_zero_bits_from_range(out);
}

void eval_mul(SymbolicEvalContext& ctx, const PtxStmt& st) {
    const std::string& dst = st.defs[0];
    SymbolicExpr a = lookup_symbolic_expr(st.operands[1], ctx.exprs, ctx.shared_map);
    SymbolicExpr b = lookup_symbolic_expr(st.operands[2], ctx.exprs, ctx.shared_map);
    if (a.index_reg.empty() && a.prov == RegProvenanceKind::Unknown) {
        resolve_co_evolving_const_iv(ctx, st.operands[1], 0, st.id, a);
    }
    if (b.index_reg.empty() && b.prov == RegProvenanceKind::Unknown) {
        resolve_co_evolving_const_iv(ctx, st.operands[2], 0, st.id, b);
    }
    auto apply_lockstep_2d_idx = [&](const std::string& r_op, SymbolicExpr& e) {
        if (e.is_2d_index || e.prov != RegProvenanceKind::Unknown) return;
        auto lit = ctx.out_state.lockstep_2d_facts.find(trim_ws(r_op));
        if (lit != ctx.out_state.lockstep_2d_facts.end() && !lit->second.is_ptr &&
            ctx.is_bb_in_loop_header(ctx.active_cur_bb, lit->second.loop_header)) {
            e.is_2d_index = true;
            e.row_reg = lit->second.row_reg;
            e.col_reg = lit->second.col_reg;
            e.stride_param_index = lit->second.stride_param_index;
            e.index_scale = 1;
            e.byte_offset = 0;
            auto ivit = ctx.out_state.iv_facts.find(lit->second.step_iv_reg);
            if (ivit != ctx.out_state.iv_facts.end() && ivit->second.s32_ub.valid) {
                e.s32_ub = ivit->second.s32_ub;
            }
        }
    };
    apply_lockstep_2d_idx(st.operands[1], a);
    apply_lockstep_2d_idx(st.operands[2], b);
    SymbolicExpr out;
    out.is_cta_uniform = a.is_cta_uniform && b.is_cta_uniform;
    out.is_warp_uniform = a.is_warp_uniform && b.is_warp_uniform;
    const bool is32 = is_32bit_narrow_int_op(st);
    const bool is_wide_s32 =
        (!st.modifiers.empty() &&
         std::find(st.modifiers.begin(), st.modifiers.end(), "wide") != st.modifiers.end() &&
         std::find(st.modifiers.begin(), st.modifiers.end(), "s32") != st.modifiers.end());
    const int64_t av = a.is_const ? normalize_const_for_op(a.const_val, st) : 0;
    const int64_t bv = b.is_const ? normalize_const_for_op(b.const_val, st) : 0;
    // Soundness: NEVER propagate is_known_nonneg unconditionally across overflowing 32-bit/64-bit mul!
    if (is_wide_s32 && a.is_known_nonneg && b.is_known_nonneg) {
        out.is_known_nonneg = true;
    }
    if (a.s32_ub.valid && b.s32_ub.valid) {
        out.s32_ub = s32_ub_mul(a.s32_ub, b.s32_ub);
        if (out.s32_ub.is_pure_const()) out.is_known_nonneg = true;
    }
    if (a.is_const && b.is_const) {
        int64_t prod = is32 ? static_cast<int64_t>(static_cast<int32_t>(static_cast<uint32_t>(av) * static_cast<uint32_t>(bv)))
                            : static_cast<int64_t>(static_cast<uint64_t>(av) * static_cast<uint64_t>(bv));
        out.is_const = true;
        out.const_val = prod;
        out.has_const_range = true;
        out.min_val = out.max_val = out.const_val;
        out.is_known_nonneg = (out.const_val >= 0);
        if (out.const_val >= 0 && out.const_val <= 0x7FFFFFFFLL) {
            out.s32_ub = s32_ub_const(static_cast<uint64_t>(out.const_val));
        }
        out.is_tid_affine = true;
        out.tid_min_extra = out.tid_max_extra = out.const_val;
        out.known_align_mult = low_pow2_factor(out.const_val);
    } else if (b.is_const && bv > 0 && bv < (1LL << 30)) {
        eval_mul_scale_by_const(st, a, st.operands[1], bv, out);
    } else if (a.is_const && av > 0 && av < (1LL << 30)) {
        eval_mul_scale_by_const(st, b, st.operands[2], av, out);
    } else {
        eval_mul_non_const(ctx, st, a, b, out);
    }
    assign_or_merge_def(ctx, dst, out, false);
}

void eval_add_sub_ptr_lhs(
    SymbolicEvalContext& ctx, const PtxStmt& st, const SymbolicExpr& a, const SymbolicExpr& b, SymbolicExpr& out) {
    const std::string& dst = st.defs[0];
    const int64_t sign = (st.base_opcode == "sub") ? -1 : 1;
    const bool is32_add = is_32bit_narrow_int_op(st);
    out.prov = a.prov;
    out.addr_form = a.addr_form;
    out.param_index = a.param_index;
    out.symbol_name = a.symbol_name;
    out.offset_align_mult = std::min(a.offset_align_mult, b.known_align_mult);
    if (b.is_const) {
        int64_t delta = 0, new_off = 0;
        if (safe_signed_delta(b.const_val, sign, delta) && safe_add_i64(a.byte_offset, delta, new_off)) {
            out.index_reg = a.index_reg;
            out.index_scale = a.index_scale;
            out.byte_offset = new_off;
            out.is_exact_const_offset = a.is_exact_const_offset;
            out.is_2d_index = a.is_2d_index;
            out.row_reg = a.row_reg;
            out.col_reg = a.col_reg;
            out.stride_param_index = a.stride_param_index;
            out.row_const_shift = a.row_const_shift;
            out.subtile_max_bytes = a.subtile_max_bytes;
            out.rope_denom_param_index = a.rope_denom_param_index;
            copy_gb1d(out, a);
            copy_gb2d(out, a);
            copy_ub_meta(out, a);
            copy_sub_tid_unscaled(out, a);
            if (a.s32_ub.valid) out.s32_ub = a.s32_ub;
        }
    } else if (sign == 1 && a.is_2d_index && a.col_reg.empty() && !b.is_2d_index &&
               !b.index_reg.empty() && b.index_scale == a.index_scale) {
        int64_t new_off = 0;
        if (safe_add_i64(a.byte_offset, b.byte_offset, new_off)) {
            out.is_2d_index = true;
            out.row_reg = a.row_reg;
            out.col_reg = b.index_reg;
            out.stride_param_index = a.stride_param_index;
            out.row_const_shift = a.row_const_shift;
            out.index_scale = a.index_scale;
            out.byte_offset = new_off;
            out.subtile_max_bytes = a.subtile_max_bytes;
            if (b.s32_ub.valid) out.s32_ub = b.s32_ub;
        }
    } else if (sign == 1 && !a.is_2d_index && !a.index_reg.empty() &&
               b.is_2d_index && b.col_reg.empty() && b.index_scale == a.index_scale) {
        int64_t new_off = 0;
        if (safe_add_i64(a.byte_offset, b.byte_offset, new_off)) {
            out.is_2d_index = true;
            out.row_reg = b.row_reg;
            out.col_reg = a.index_reg;
            out.stride_param_index = b.stride_param_index;
            out.row_const_shift = b.row_const_shift;
            out.index_scale = b.index_scale;
            out.byte_offset = new_off;
            out.subtile_max_bytes = b.subtile_max_bytes;
            if (b.s32_ub.valid) out.s32_ub = b.s32_ub;
        }
    } else if (sign == 1 && a.is_2d_index && !b.is_2d_index &&
               b.has_const_range && b.min_val >= 0 && b.max_val >= b.min_val &&
               b.max_val <= 1048576) {
        int64_t sm = 0;
        if (safe_add_i64(a.subtile_max_bytes, b.max_val, sm)) {
            out.is_2d_index = true;
            out.row_reg = a.row_reg;
            out.col_reg = a.col_reg;
            out.stride_param_index = a.stride_param_index;
            out.row_const_shift = a.row_const_shift;
            out.index_scale = a.index_scale;
            out.byte_offset = a.byte_offset;
            out.subtile_max_bytes = sm;
        }
    } else if (sign == 1 && a.rope_denom_param_index >= 0 &&
               b.scaled_param_index == a.rope_denom_param_index &&
               a.index_scale > 0 && b.scaled_param_bytes * 2 == a.index_scale) {
        out.index_reg = a.index_reg;
        out.index_scale = a.index_scale;
        out.byte_offset = a.byte_offset;
        out.rope_denom_param_index = a.rope_denom_param_index;
    } else if (sign == 1 && a.is_exact_const_offset && a.index_reg.empty() && !a.is_2d_index) {
        int64_t new_off = 0;
        if (safe_add_i64(a.byte_offset, b.byte_offset, new_off)) {
            out.index_reg = b.index_reg.empty() ? trim_ws(st.operands[2]) : b.index_reg;
            out.index_scale = b.index_scale ? b.index_scale : 1;
            out.byte_offset = new_off;
            out.rope_denom_param_index = b.rope_denom_param_index;
            if (b.is_2d_index) {
                out.is_2d_index = true;
                out.row_reg = b.row_reg;
                out.col_reg = b.col_reg;
                out.stride_param_index = b.stride_param_index;
                out.row_const_shift = b.row_const_shift;
            }
            copy_gb1d(out, b);
            copy_gb2d(out, b);
            copy_ub_meta(out, b);
            copy_sub_tid_unscaled(out, b);
            if (b.s32_ub.valid) out.s32_ub = b.s32_ub;
        }
    }
    if (sign == 1 && a.prov == RegProvenanceKind::ParamPtr && !b.is_const &&
        ctx.def_cnt(dst) <= 1 && !st.operands[1].empty() && st.operands[1][0] == '%' &&
        !st.operands[2].empty() && st.operands[2][0] == '%') {
        std::string a_r = trim_ws(st.operands[1]);
        std::string b_r = trim_ws(st.operands[2]);
        if (ctx.def_cnt(b_r) <= 1) {
            auto sc = ctx.out_state.strided_chain.find(a_r);
            if (sc != ctx.out_state.strided_chain.end() && sc->second.stride_reg == b_r) {
                ctx.out_state.strided_chain[dst] = {sc->second.root_reg, b_r, sc->second.step + 1};
            } else if (ctx.def_cnt(a_r) <= 1) {
                ctx.out_state.strided_chain[dst] = {a_r, b_r, 1};
            }
        }
    }
    propagate_tid_add(a, b, sign, is32_add, out);
    if (b.has_const_range && a.is_exact_const_offset && a.index_reg.empty() && !a.is_2d_index) {
        int64_t d_lo = 0, d_hi = 0, mn = 0, mx = 0;
        if (safe_signed_delta(sign == 1 ? b.min_val : b.max_val, sign, d_lo) &&
            safe_signed_delta(sign == 1 ? b.max_val : b.min_val, sign, d_hi) &&
            safe_add_i64(a.byte_offset, d_lo, mn) && safe_add_i64(a.byte_offset, d_hi, mx)) {
            out.has_const_range = true;
            out.min_val = mn;
            out.max_val = mx;
        }
    } else if (a.has_const_range && b.is_const) {
        int64_t delta = 0, mn = 0, mx = 0;
        if (safe_signed_delta(b.const_val, sign, delta) &&
            safe_add_i64(a.min_val, delta, mn) && safe_add_i64(a.max_val, delta, mx)) {
            out.has_const_range = true;
            out.min_val = mn;
            out.max_val = mx;
        }
    } else if (a.has_const_range && b.has_const_range) {
        int64_t d_lo = 0, d_hi = 0, mn = 0, mx = 0;
        if (safe_signed_delta(sign == 1 ? b.min_val : b.max_val, sign, d_lo) &&
            safe_signed_delta(sign == 1 ? b.max_val : b.min_val, sign, d_hi) &&
            safe_add_i64(a.min_val, d_lo, mn) && safe_add_i64(a.max_val, d_hi, mx)) {
            out.has_const_range = true;
            out.min_val = mn;
            out.max_val = mx;
        }
    }
}

void eval_add_sub_ptr_rhs(
    const PtxStmt& st, const SymbolicExpr& a, const SymbolicExpr& b, SymbolicExpr& out) {
    const bool is32_add = is_32bit_narrow_int_op(st);
    out.prov = b.prov;
    out.addr_form = b.addr_form;
    out.param_index = b.param_index;
    out.symbol_name = b.symbol_name;
    out.offset_align_mult = std::min(b.offset_align_mult, a.known_align_mult);
    if (a.is_const) {
        int64_t new_off = 0;
        if (safe_add_i64(b.byte_offset, a.const_val, new_off)) {
            out.index_reg = b.index_reg;
            out.index_scale = b.index_scale;
            out.byte_offset = new_off;
            out.is_exact_const_offset = b.is_exact_const_offset;
            out.is_2d_index = b.is_2d_index;
            out.row_reg = b.row_reg;
            out.col_reg = b.col_reg;
            out.stride_param_index = b.stride_param_index;
            out.row_const_shift = b.row_const_shift;
            out.subtile_max_bytes = b.subtile_max_bytes;
            out.rope_denom_param_index = b.rope_denom_param_index;
            copy_gb1d(out, b);
            copy_gb2d(out, b);
            copy_ub_meta(out, b);
            copy_sub_tid_unscaled(out, b);
            if (b.s32_ub.valid) out.s32_ub = b.s32_ub;
        }
    } else if (b.is_2d_index && b.col_reg.empty() && !a.is_2d_index &&
               !a.index_reg.empty() && a.index_scale == b.index_scale) {
        int64_t new_off = 0;
        if (safe_add_i64(b.byte_offset, a.byte_offset, new_off)) {
            out.is_2d_index = true;
            out.row_reg = b.row_reg;
            out.col_reg = a.index_reg;
            out.stride_param_index = b.stride_param_index;
            out.row_const_shift = b.row_const_shift;
            out.index_scale = b.index_scale;
            out.byte_offset = new_off;
            out.subtile_max_bytes = b.subtile_max_bytes;
            if (a.s32_ub.valid) out.s32_ub = a.s32_ub;
        }
    } else if (!b.is_2d_index && !b.index_reg.empty() &&
               a.is_2d_index && a.col_reg.empty() && a.index_scale == b.index_scale) {
        int64_t new_off = 0;
        if (safe_add_i64(b.byte_offset, a.byte_offset, new_off)) {
            out.is_2d_index = true;
            out.row_reg = a.row_reg;
            out.col_reg = b.index_reg;
            out.stride_param_index = a.stride_param_index;
            out.row_const_shift = a.row_const_shift;
            out.index_scale = a.index_scale;
            out.byte_offset = new_off;
            out.subtile_max_bytes = a.subtile_max_bytes;
            if (a.s32_ub.valid) out.s32_ub = a.s32_ub;
        }
    } else if (b.is_2d_index && !a.is_2d_index &&
               a.has_const_range && a.min_val >= 0 && a.max_val >= a.min_val &&
               a.max_val <= 1048576) {
        int64_t sm = 0;
        if (safe_add_i64(b.subtile_max_bytes, a.max_val, sm)) {
            out.is_2d_index = true;
            out.row_reg = b.row_reg;
            out.col_reg = b.col_reg;
            out.stride_param_index = b.stride_param_index;
            out.row_const_shift = b.row_const_shift;
            out.index_scale = b.index_scale;
            out.byte_offset = b.byte_offset;
            out.subtile_max_bytes = sm;
        }
    } else if (b.is_exact_const_offset && b.index_reg.empty() && !b.is_2d_index) {
        int64_t new_off = 0;
        if (safe_add_i64(b.byte_offset, a.byte_offset, new_off)) {
            out.index_reg = a.index_reg.empty() ? trim_ws(st.operands[1]) : a.index_reg;
            out.index_scale = a.index_scale ? a.index_scale : 1;
            out.byte_offset = new_off;
            out.rope_denom_param_index = a.rope_denom_param_index;
            if (a.is_2d_index) {
                out.is_2d_index = true;
                out.row_reg = a.row_reg;
                out.col_reg = a.col_reg;
                out.stride_param_index = a.stride_param_index;
                out.row_const_shift = a.row_const_shift;
            }
            copy_gb1d(out, a);
            copy_gb2d(out, a);
            copy_ub_meta(out, a);
            copy_sub_tid_unscaled(out, a);
            if (a.s32_ub.valid) out.s32_ub = a.s32_ub;
        }
    }
    propagate_tid_add(b, a, 1, is32_add, out);
    if (a.has_const_range && b.is_exact_const_offset && b.index_reg.empty() && !b.is_2d_index) {
        int64_t mn = 0, mx = 0;
        if (safe_add_i64(b.byte_offset, a.min_val, mn) && safe_add_i64(b.byte_offset, a.max_val, mx)) {
            out.has_const_range = true;
            out.min_val = mn;
            out.max_val = mx;
        }
    } else if (b.has_const_range && a.is_const) {
        int64_t mn = 0, mx = 0;
        if (safe_add_i64(b.min_val, a.const_val, mn) && safe_add_i64(b.max_val, a.const_val, mx)) {
            out.has_const_range = true;
            out.min_val = mn;
            out.max_val = mx;
        }
    } else if (a.has_const_range && b.has_const_range) {
        int64_t mn = 0, mx = 0;
        if (safe_add_i64(a.min_val, b.min_val, mn) && safe_add_i64(a.max_val, b.max_val, mx)) {
            out.has_const_range = true;
            out.min_val = mn;
            out.max_val = mx;
        }
    }
}

void eval_add_sub_sdiv_and_rem(
    SymbolicEvalContext& ctx, const PtxStmt& st, const SymbolicExpr& a, const SymbolicExpr& b, SymbolicExpr& out) {
    const std::string& dst = st.defs[0];
    const int64_t sign = (st.base_opcode == "sub") ? -1 : 1;
    const bool is32 = is_32bit_narrow_int_op(st);
    const int cur_bb = ctx.active_cur_bb;
    if (ctx.def_cnt(dst) <= 1) {
        std::string op1_s = trim_ws(st.operands[1]);
        std::string op2_s = trim_ws(st.operands[2]);
        if (sign == 1 && is32) {
            auto ba1 = ctx.sdiv_bias_adj.find(op1_s);
            auto ba2 = ctx.sdiv_bias_adj.find(op2_s);
            if (ba2 != ctx.sdiv_bias_adj.end() && ba2->second.first == op1_s) {
                ctx.sdiv_ready[dst] = ba2->second;
            } else if (ba1 != ctx.sdiv_bias_adj.end() && ba1->second.first == op2_s) {
                ctx.sdiv_ready[dst] = ba1->second;
            }
        }
        if (sign == -1 && is32 && !op1_s.empty() && op1_s[0] == '%' &&
            !op2_s.empty() && op2_s[0] == '%') {
            // 1) Guarded non-negative tid subtraction `tid.{x,y,z} - s` (e.g. HingeLoss `shared_sm[i - s]`)
            auto tit_ax = ctx.out_state.reg_is_tid_axis.find(op1_s);
            if (tit_ax != ctx.out_state.reg_is_tid_axis.end() && ctx.def_cnt(op1_s) <= 1) {
                out.sub_tid_axis = tit_ax->second;
                out.sub_tid_scale = 1;
                out.sub_tid_src_reg = op1_s;
                out.sub_tid_sub_reg = op2_s;
                out.sub_tid_bb = cur_bb;
                out.sub_tid_stmt = st.id;
            }
            // 2) NVCC exact `(idx / P) * P` computed as `idx - (idx % P)` (e.g. square/1D matmul)
            auto rmit = ctx.rem_defs.find(op2_s);
            if (rmit != ctx.rem_defs.end() && rmit->second.num_reg == op1_s &&
                rmit->second.denom_count == 1 && rmit->second.denom_param >= 0) {
                out.div_mul_num_reg = op1_s;
                out.stride_param_index = rmit->second.denom_param;
                out.index_scale = 1;
                out.byte_offset = 0;
                if (a.s32_ub.valid) {
                    out.s32_ub = a.s32_ub;
                    out.s32_ub.add_req_pos(rmit->second.denom_param);
                }
            }
        }
        if (!op1_s.empty() && op1_s[0] == '%' && b.is_const && ctx.def_cnt(op1_s) <= 1) {
            int64_t delta = 0;
            if (safe_signed_delta(b.const_val, sign, delta) && delta >= -1048576 && delta <= 1048576) {
                ctx.out_state.add_const_alias[dst] = {op1_s, delta};
            }
        } else if (sign == 1 && a.is_const && !op2_s.empty() && op2_s[0] == '%' && ctx.def_cnt(op2_s) <= 1) {
            if (a.const_val >= -1048576 && a.const_val <= 1048576) {
                ctx.out_state.add_const_alias[dst] = {op2_s, a.const_val};
            }
        }
    }
    if (sign == -1 && ctx.def_cnt(dst) <= 1) {
        auto mdit = ctx.mul_div_defs.find(trim_ws(st.operands[2]));
        if (mdit != ctx.mul_div_defs.end() && mdit->second.num_reg == trim_ws(st.operands[1])) {
            auto ne = lookup_symbolic_expr(mdit->second.num_reg, ctx.exprs, ctx.shared_map);
            if (ne.is_known_nonneg || ne.s32_ub.valid) {
                if (mdit->second.denom_count == 1 && mdit->second.denom_param >= 0) {
                    S32UpperBound ru;
                    if (ne.s32_ub.valid) {
                        ru = ne.s32_ub;
                    } else {
                        ru.valid = true;
                        ru.param_index = mdit->second.denom_param;
                        ru.param_scale = 1;
                    }
                    if (ru.add_req_pos(mdit->second.denom_param)) {
                        out.s32_ub = ru;
                        out.iv_bound_param_index = mdit->second.denom_param;
                        out.iv_require_positive = true;
                        out.ub_factor_count = 1;
                        out.ub_factors[0] = mdit->second.denom_param;
                        out.rem_num_align_mult = ne.known_align_mult;
                        out.rem_denom_param = mdit->second.denom_param;
                        ctx.rem_defs[dst] = mdit->second;
                    }
                } else if (mdit->second.denom_count >= 2) {
                    S32UpperBound ru;
                    bool can_build = false;
                    if (ne.is_known_nonneg) {
                        ru.valid = true;
                        ru.prod_count = mdit->second.denom_count;
                        for (int fi = 0; fi < mdit->second.denom_count; ++fi) {
                            ru.prod_factors[fi] = mdit->second.denom_params[fi];
                        }
                        can_build = (!ne.s32_ub.valid || ru.merge_req_pos_from(ne.s32_ub));
                    } else if (ne.s32_ub.valid && ne.s32_ub.param_index < 0 && ne.s32_ub.prod_count == 0) {
                        ru = ne.s32_ub;
                        ru.prod_count = mdit->second.denom_count;
                        for (int fi = 0; fi < mdit->second.denom_count; ++fi) {
                            ru.prod_factors[fi] = mdit->second.denom_params[fi];
                        }
                        can_build = true;
                    }
                    for (int fi = 0; fi < mdit->second.denom_count && can_build; ++fi) {
                        can_build = ru.add_req_pos(mdit->second.denom_params[fi]);
                    }
                    if (can_build) {
                        out.s32_ub = ru;
                        out.ub_factor_count = mdit->second.denom_count;
                        for (int fi = 0; fi < mdit->second.denom_count; ++fi) {
                            out.ub_factors[fi] = mdit->second.denom_params[fi];
                        }
                        ctx.rem_defs[dst] = mdit->second;
                    }
                }
            }
        }
    }
}

void eval_add_sub_iv_and_2d(
    SymbolicEvalContext& ctx, const PtxStmt& st, const SymbolicExpr& a, const SymbolicExpr& b, SymbolicExpr& out) {
    const std::string& dst = st.defs[0];
    const int64_t sign = (st.base_opcode == "sub") ? -1 : 1;
    const int cur_bb = ctx.active_cur_bb;
    if (ctx.def_cnt(dst) <= 1) {
        std::string op1_s = trim_ws(st.operands[1]);
        std::string op2_s = trim_ws(st.operands[2]);
        auto record_iv_lin = [&](const InLoopIvLinear& lin) {
            ctx.in_loop_iv_expr[dst] = lin;
            std::string lk = make_iv_lin_key(lin.loop_header, lin.primary_iv, lin.base_reg, lin.bias);
            if (ctx.iv_linear_to_reg.find(lk) == ctx.iv_linear_to_reg.end()) {
                ctx.iv_linear_to_reg[lk] = {dst, cur_bb, st.id};
            }
        };
        auto it_l1 = ctx.in_loop_iv_expr.find(op1_s);
        auto it_l2 = ctx.in_loop_iv_expr.find(op2_s);
        if (it_l1 != ctx.in_loop_iv_expr.end() && b.is_const) {
            int64_t delta = 0, nb = 0;
            if (safe_signed_delta(b.const_val, sign, delta) &&
                safe_add_i64(it_l1->second.bias, delta, nb)) {
                InLoopIvLinear nl = it_l1->second;
                nl.bias = nb;
                record_iv_lin(nl);
            }
        } else if (sign == 1 && it_l2 != ctx.in_loop_iv_expr.end() && a.is_const) {
            int64_t nb = 0;
            if (safe_add_i64(it_l2->second.bias, a.const_val, nb)) {
                InLoopIvLinear nl = it_l2->second;
                nl.bias = nb;
                record_iv_lin(nl);
            }
        } else if (sign == 1) {
            for (const auto& lp : ctx.natural_loops) {
                if (lp.iv_reg.empty() || !lp.body_blocks.count(cur_bb)) continue;
                if (op1_s == lp.iv_reg && b.is_const) {
                    record_iv_lin({lp.header_block, lp.iv_reg, "", b.const_val});
                    break;
                } else if (op2_s == lp.iv_reg && a.is_const) {
                    record_iv_lin({lp.header_block, lp.iv_reg, "", a.const_val});
                    break;
                } else if (op1_s == lp.iv_reg && !op2_s.empty() && op2_s[0] == '%' &&
                           !ctx.is_reg_loop_mutated_at(op2_s, cur_bb)) {
                    record_iv_lin({lp.header_block, lp.iv_reg, op2_s, 0});
                    break;
                } else if (op2_s == lp.iv_reg && !op1_s.empty() && op1_s[0] == '%' &&
                           !ctx.is_reg_loop_mutated_at(op1_s, cur_bb)) {
                    record_iv_lin({lp.header_block, lp.iv_reg, op1_s, 0});
                    break;
                }
            }
        } else if (sign == -1 && b.is_const && b.const_val != INT64_MIN) {
            for (const auto& lp : ctx.natural_loops) {
                if (lp.iv_reg == op1_s && lp.body_blocks.count(cur_bb)) {
                    record_iv_lin({lp.header_block, lp.iv_reg, "", -b.const_val});
                    break;
                }
            }
        }
        if (b.is_const) {
            int64_t delta = 0;
            if (safe_signed_delta(b.const_val, sign, delta)) {
                resolve_co_evolving_const_iv(ctx, op1_s, delta, st.id, out);
            }
        } else if (sign == 1 && a.is_const) {
            resolve_co_evolving_const_iv(ctx, op2_s, a.const_val, st.id, out);
        }
    }
    bool resolved_co_2d = false;
    if (sign == 1 && ctx.def_cnt(dst) <= 1) {
        if (resolve_co_evolving_param_iv(ctx, a, st.operands[2], st.id, out) ||
            resolve_co_evolving_param_iv(ctx, b, st.operands[1], st.id, out)) {
            resolved_co_2d = true;
        }
    }
    if (resolved_co_2d) {
        // Already resolved to canonical 2D row*stride index via co-evolving IV identity
    } else if (sign == 1 && a.is_2d_index && a.col_reg.empty() && !b.is_2d_index &&
               b.scaled_param_index == a.stride_param_index && b.scaled_param_bytes > 0 &&
               b.scaled_param_bytes <= 1048576) {
        int64_t rsh = 0;
        if (safe_add_i64(a.row_const_shift, b.scaled_param_bytes, rsh)) {
            out.is_2d_index = true;
            out.row_reg = a.row_reg;
            out.stride_param_index = a.stride_param_index;
            out.row_const_shift = rsh;
        }
    } else if (sign == 1 && b.is_2d_index && b.col_reg.empty() && !a.is_2d_index &&
               a.scaled_param_index == b.stride_param_index && a.scaled_param_bytes > 0 &&
               a.scaled_param_bytes <= 1048576) {
        int64_t rsh = 0;
        if (safe_add_i64(b.row_const_shift, a.scaled_param_bytes, rsh)) {
            out.is_2d_index = true;
            out.row_reg = b.row_reg;
            out.stride_param_index = b.stride_param_index;
            out.row_const_shift = rsh;
        }
    } else if (sign == 1 && a.is_2d_index && a.col_reg.empty() && !b.is_const && !b.is_2d_index) {
        out.is_2d_index = true;
        out.row_reg = a.row_reg;
        out.stride_param_index = a.stride_param_index;
        out.row_const_shift = a.row_const_shift;
        out.col_reg = (!b.index_reg.empty() && b.index_scale == 1 && b.byte_offset == 0)
                          ? b.index_reg
                          : trim_ws(st.operands[2]);
        if (a.index_scale <= 1 && b.index_scale <= 1) out.uses_32bit_byte_offset = false;
    } else if (sign == 1 && b.is_2d_index && b.col_reg.empty() && !a.is_const && !a.is_2d_index) {
        out.is_2d_index = true;
        out.row_reg = b.row_reg;
        out.stride_param_index = b.stride_param_index;
        out.row_const_shift = b.row_const_shift;
        out.col_reg = (!a.index_reg.empty() && a.index_scale == 1 && a.byte_offset == 0)
                          ? a.index_reg
                          : trim_ws(st.operands[1]);
        if (a.index_scale <= 1 && b.index_scale <= 1) out.uses_32bit_byte_offset = false;
    }
}

void eval_add_sub_gb_and_range(
    const PtxStmt& st, const SymbolicExpr& a, const SymbolicExpr& b, SymbolicExpr& out) {
    const int64_t sign = (st.base_opcode == "sub") ? -1 : 1;
    const bool is32 = is_32bit_narrow_int_op(st);
    // Grid-Block Affine & 2D Grid-Block Affine propagation
    if (sign == 1 && a.is_gb_affine && b.is_gb_affine) {
        bool ok_gb = (a.gb_const >= 0 && b.gb_const >= 0 && a.gb_const <= 1048576 - b.gb_const);
        for (int ax = 0; ax < 3 && ok_gb; ++ax) {
            if (a.gb_ctaid_coeff[ax] < 0 || b.gb_ctaid_coeff[ax] < 0 ||
                a.gb_tid_coeff[ax] < 0 || b.gb_tid_coeff[ax] < 0 ||
                a.gb_ctaid_coeff[ax] > 1048576 - b.gb_ctaid_coeff[ax] ||
                a.gb_tid_coeff[ax] > 1048576 - b.gb_tid_coeff[ax]) ok_gb = false;
        }
        if (ok_gb) {
            out.is_gb_affine = true;
            for (int ax = 0; ax < 3; ++ax) {
                out.gb_ctaid_coeff[ax] = a.gb_ctaid_coeff[ax] + b.gb_ctaid_coeff[ax];
                out.gb_tid_coeff[ax] = a.gb_tid_coeff[ax] + b.gb_tid_coeff[ax];
            }
            out.gb_const = a.gb_const + b.gb_const;
        }
    } else if (a.is_gb_affine && b.is_const) {
        int64_t delta = 0, nc = 0;
        // Soundness: gb_const is a non-negative upper bound (may over-approximate bitwise ops);
        // only non-negative constant additions preserve the 0 <= val <= ub invariant!
        if (safe_signed_delta(b.const_val, sign, delta) && delta >= 0 &&
            safe_add_i64(a.gb_const, delta, nc) && nc >= 0 && nc <= 1048576) {
            out.is_gb_affine = true;
            for (int ax = 0; ax < 3; ++ax) {
                out.gb_ctaid_coeff[ax] = a.gb_ctaid_coeff[ax];
                out.gb_tid_coeff[ax] = a.gb_tid_coeff[ax];
            }
            out.gb_const = nc;
        }
    } else if (sign == 1 && b.is_gb_affine && a.is_const) {
        int64_t nc = 0;
        if (safe_add_i64(b.gb_const, a.const_val, nc) && nc >= 0 && nc <= 1048576) {
            out.is_gb_affine = true;
            for (int ax = 0; ax < 3; ++ax) {
                out.gb_ctaid_coeff[ax] = b.gb_ctaid_coeff[ax];
                out.gb_tid_coeff[ax] = b.gb_tid_coeff[ax];
            }
            out.gb_const = nc;
        }
    }
    auto try_add_gb2d = [&](const SymbolicExpr& g2, const SymbolicExpr& o, int64_t sgn) {
        if (!g2.has_gb_2d) return;
        if (sgn == 1 && o.is_gb_affine) {
            bool ok_gb = (g2.gb2_col_const >= 0 && o.gb_const >= 0 &&
                          g2.gb2_col_const <= 1048576 - o.gb_const);
            for (int ax = 0; ax < 3 && ok_gb; ++ax) {
                if (g2.gb2_col_ctaid[ax] < 0 || o.gb_ctaid_coeff[ax] < 0 ||
                    g2.gb2_col_tid[ax] < 0 || o.gb_tid_coeff[ax] < 0 ||
                    g2.gb2_col_ctaid[ax] > 1048576 - o.gb_ctaid_coeff[ax] ||
                    g2.gb2_col_tid[ax] > 1048576 - o.gb_tid_coeff[ax]) ok_gb = false;
            }
            if (ok_gb) {
                copy_gb2d(out, g2);
                for (int ax = 0; ax < 3; ++ax) {
                    out.gb2_col_ctaid[ax] += o.gb_ctaid_coeff[ax];
                    out.gb2_col_tid[ax] += o.gb_tid_coeff[ax];
                }
                out.gb2_col_const += o.gb_const;
            }
        } else if (sgn == 1 && (o.bound_param_index == g2.stride_param_index ||
                                (o.scaled_param_index == g2.stride_param_index &&
                                 o.scaled_param_bytes > 0 && o.scaled_param_bytes <= 1048576))) {
            int64_t radd = (o.bound_param_index == g2.stride_param_index) ? 1 : o.scaled_param_bytes;
            if (g2.gb2_row_const >= 0 && g2.gb2_row_const <= 1048576 - radd) {
                copy_gb2d(out, g2);
                out.gb2_row_const += radd;
            }
        } else if (o.is_const) {
            int64_t delta = 0, nc = 0;
            if (safe_signed_delta(o.const_val, sgn, delta) && delta >= 0 &&
                safe_add_i64(g2.gb2_col_const, delta, nc) && nc >= 0 && nc <= 1048576) {
                copy_gb2d(out, g2);
                out.gb2_col_const = nc;
            }
        }
    };
    if (a.has_gb_2d && !b.has_gb_2d) try_add_gb2d(a, b, sign);
    else if (sign == 1 && b.has_gb_2d && !a.has_gb_2d) try_add_gb2d(b, a, 1);
    if (a.is_const && b.is_const) {
        const uint64_t ua = static_cast<uint64_t>(a.const_val);
        const uint64_t ub = static_cast<uint64_t>(b.const_val);
        const uint64_t ures = (sign == 1) ? (ua + ub) : (ua - ub);
        int64_t res_v = is32 ? static_cast<int64_t>(static_cast<int32_t>(static_cast<uint32_t>(ures)))
                             : static_cast<int64_t>(ures);
        out.is_const = true;
        out.const_val = res_v;
        out.has_const_range = true;
        out.min_val = out.max_val = out.const_val;
        out.is_known_nonneg = (out.const_val >= 0);
        if (out.const_val >= 0 && out.const_val <= 0x7FFFFFFFLL) {
            out.s32_ub = s32_ub_const(static_cast<uint64_t>(out.const_val));
        }
        out.known_align_mult = low_pow2_factor(out.const_val);
    } else if (a.has_const_range && b.has_const_range) {
        int64_t mn_lim = is32 ? -2147483648LL : (INT64_MIN / 2);
        int64_t mx_lim = is32 ? 2147483647LL : (INT64_MAX / 2);
        bool safe_range = (a.min_val >= mn_lim / 2 && a.max_val <= mx_lim / 2 &&
                           b.min_val >= mn_lim / 2 && b.max_val <= mx_lim / 2);
        if (safe_range) {
            int64_t lo = (sign == 1) ? (a.min_val + b.min_val) : (a.min_val - b.max_val);
            int64_t hi = (sign == 1) ? (a.max_val + b.max_val) : (a.max_val - b.min_val);
            if (lo >= mn_lim && hi <= mx_lim) {
                out.has_const_range = true;
                out.min_val = lo;
                out.max_val = hi;
                if (out.min_val >= 0) {
                    out.is_known_nonneg = true;
                    if (out.max_val <= 0x7FFFFFFFLL) {
                        out.s32_ub = s32_ub_const(static_cast<uint64_t>(out.max_val));
                    }
                }
            }
        }
    }
    refine_known_zero_bits_from_range(out);
}

void eval_add_sub(SymbolicEvalContext& ctx, const PtxStmt& st) {
    const std::string& dst = st.defs[0];
    SymbolicExpr a = lookup_symbolic_expr(st.operands[1], ctx.exprs, ctx.shared_map);
    SymbolicExpr b = lookup_symbolic_expr(st.operands[2], ctx.exprs, ctx.shared_map);
    if (a.is_const) a.const_val = normalize_const_for_op(a.const_val, st);
    if (b.is_const) b.const_val = normalize_const_for_op(b.const_val, st);
    SymbolicExpr out;
    out.is_cta_uniform = a.is_cta_uniform && b.is_cta_uniform;
    out.is_warp_uniform = a.is_warp_uniform && b.is_warp_uniform;
    out.known_align_mult = std::min(a.known_align_mult, b.known_align_mult);
    out.uses_32bit_byte_offset = a.uses_32bit_byte_offset || b.uses_32bit_byte_offset;
    const int64_t sign = (st.base_opcode == "sub") ? -1 : 1;

    if (a.prov != RegProvenanceKind::Unknown && b.prov == RegProvenanceKind::Unknown) {
        eval_add_sub_ptr_lhs(ctx, st, a, b, out);
    } else if (sign == 1 && b.prov != RegProvenanceKind::Unknown && a.prov == RegProvenanceKind::Unknown) {
        eval_add_sub_ptr_rhs(st, a, b, out);
    } else {
        // Soundness: NEVER unconditionally propagate is_known_nonneg across potentially overflowing add!
        if (sign == 1 && a.s32_ub.valid && b.s32_ub.valid) {
            out.s32_ub = s32_ub_add(a.s32_ub, b.s32_ub);
            if (out.s32_ub.is_pure_const()) out.is_known_nonneg = true;
        }
        eval_add_sub_sdiv_and_rem(ctx, st, a, b, out);
        propagate_tid_add(a, b, sign, is_32bit_narrow_int_op(st), out);
        eval_add_sub_iv_and_2d(ctx, st, a, b, out);
        eval_add_sub_gb_and_range(st, a, b, out);
    }
    assign_or_merge_def(ctx, dst, out, false);
}

struct MadOperands {
    SymbolicExpr a;
    SymbolicExpr b;
    SymbolicExpr c;
    int64_t av = 0;
    int64_t bv = 0;
    bool is32 = false;
};

void eval_mad_s32_and_affine(
    const SymbolicEvalContext& ctx, const PtxStmt& st, const MadOperands& ops, SymbolicExpr& out) {
    // Soundness: compute exact s32 upper bound (e.g. ctaid*ntid + tid < gridDim*blockDim!)
    // instead of blindly propagating is_known_nonneg across overflowing mad.lo.s32!
    std::string op1_s = trim_ws(st.operands[1]);
    std::string op2_s = trim_ws(st.operands[2]);
    std::string op3_s = trim_ws(st.operands[3]);
    auto c1 = ctx.out_state.reg_is_ctaid_axis.find(op1_s);
    auto n2 = ctx.out_state.reg_is_ntid_axis.find(op2_s);
    auto c2 = ctx.out_state.reg_is_ctaid_axis.find(op2_s);
    auto n1 = ctx.out_state.reg_is_ntid_axis.find(op1_s);
    auto t3 = ctx.out_state.reg_is_tid_axis.find(op3_s);
    int matched_ax = -1;
    if (t3 != ctx.out_state.reg_is_tid_axis.end()) {
        if (c1 != ctx.out_state.reg_is_ctaid_axis.end() && n2 != ctx.out_state.reg_is_ntid_axis.end() &&
            c1->second == n2->second && c1->second == t3->second) {
            matched_ax = c1->second;
        } else if (c2 != ctx.out_state.reg_is_ctaid_axis.end() && n1 != ctx.out_state.reg_is_ntid_axis.end() &&
                   c2->second == n1->second && c2->second == t3->second) {
            matched_ax = c2->second;
        }
    }
    if (matched_ax >= 0) {
        // (gridDim - 1) * blockDim + (blockDim - 1) = gridDim * blockDim - 1 < gridDim * blockDim
        out.s32_ub.valid = true;
        if (matched_ax == 0) out.s32_ub.ub_gx_bx = 1;
        else if (matched_ax == 1) out.s32_ub.ub_gy_by = 1;
        else out.s32_ub.ub_gz_bz = 1;
    } else if (ops.a.s32_ub.valid && ops.b.s32_ub.valid && ops.c.s32_ub.valid) {
        S32UpperBound prod = s32_ub_mul(ops.a.s32_ub, ops.b.s32_ub);
        if (prod.valid) {
            out.s32_ub = s32_ub_add(prod, ops.c.s32_ub);
            if (out.s32_ub.is_pure_const()) out.is_known_nonneg = true;
        }
    }

    auto propagate_tid_mad = [&](const SymbolicExpr& x, int64_t k, const SymbolicExpr& y) {
        if (x.is_tid_affine && y.is_tid_affine &&
            std::abs(x.tid_x_coeff) <= (1LL << 40) / k &&
            std::abs(x.tid_y_coeff) <= (1LL << 40) / k &&
            std::abs(x.tid_z_coeff) <= (1LL << 40) / k &&
            std::abs(x.tid_min_extra) <= (1LL << 40) / k &&
            std::abs(x.tid_max_extra) <= (1LL << 40) / k) {
            int64_t cx = x.tid_x_coeff * k + y.tid_x_coeff;
            int64_t cy = x.tid_y_coeff * k + y.tid_y_coeff;
            int64_t cz = x.tid_z_coeff * k + y.tid_z_coeff;
            int64_t mn = x.tid_min_extra * k + y.tid_min_extra;
            int64_t mx = x.tid_max_extra * k + y.tid_max_extra;
            if (can_propagate_tid_affine(cx, cy, cz, mn, mx, ops.is32)) {
                out.is_tid_affine = true;
                out.tid_x_coeff = cx;
                out.tid_y_coeff = cy;
                out.tid_z_coeff = cz;
                out.tid_min_extra = mn;
                out.tid_max_extra = mx;
            }
        }
    };
    auto propagate_gb_mad = [&](const SymbolicExpr& x, int64_t k, const SymbolicExpr& y) {
        if (!x.is_gb_affine || k <= 0 || k > 1048576) return;
        const bool y_ok = y.is_gb_affine || (y.is_const && y.const_val >= 0 && y.const_val <= 1048576);
        if (!y_ok) return;
        int64_t y_c0 = y.is_gb_affine ? y.gb_const : y.const_val;
        bool ok_gb = (x.gb_const >= 0 && x.gb_const <= 1048576 / k && x.gb_const * k <= 1048576 - y_c0);
        for (int ax = 0; ax < 3 && ok_gb; ++ax) {
            int64_t yc = y.is_gb_affine ? y.gb_ctaid_coeff[ax] : 0;
            int64_t yt = y.is_gb_affine ? y.gb_tid_coeff[ax] : 0;
            if (x.gb_ctaid_coeff[ax] < 0 || x.gb_tid_coeff[ax] < 0 || yc < 0 || yt < 0 ||
                x.gb_ctaid_coeff[ax] > 1048576 / k || x.gb_tid_coeff[ax] > 1048576 / k ||
                x.gb_ctaid_coeff[ax] * k > 1048576 - yc || x.gb_tid_coeff[ax] * k > 1048576 - yt) {
                ok_gb = false;
            }
        }
        if (ok_gb) {
            out.is_gb_affine = true;
            for (int ax = 0; ax < 3; ++ax) {
                int64_t yc = y.is_gb_affine ? y.gb_ctaid_coeff[ax] : 0;
                int64_t yt = y.is_gb_affine ? y.gb_tid_coeff[ax] : 0;
                out.gb_ctaid_coeff[ax] = x.gb_ctaid_coeff[ax] * k + yc;
                out.gb_tid_coeff[ax] = x.gb_tid_coeff[ax] * k + yt;
            }
            out.gb_const = x.gb_const * k + y_c0;
        }
    };
    if (ops.b.is_const && ops.bv > 0 && ops.bv < (1LL << 30)) {
        propagate_tid_mad(ops.a, ops.bv, ops.c);
        propagate_gb_mad(ops.a, ops.bv, ops.c);
    } else if (ops.a.is_const && ops.av > 0 && ops.av < (1LL << 30)) {
        propagate_tid_mad(ops.b, ops.av, ops.c);
        propagate_gb_mad(ops.b, ops.av, ops.c);
    }
}

void apply_mad_ptr_scaled_term(
    const SymbolicExpr& c, const SymbolicExpr& term, const std::string& term_op, int64_t k, SymbolicExpr& out) {
    int64_t base_scale = term.index_scale ? term.index_scale : 1;
    int64_t new_boff = 0;
    if (std::abs(base_scale) <= (1LL << 40) / k &&
        std::abs(term.byte_offset) <= (1LL << 40) / k &&
        safe_add_i64(c.byte_offset, term.byte_offset * k, new_boff)) {
        out.index_reg = term.index_reg.empty() ? trim_ws(term_op) : term.index_reg;
        out.index_scale = base_scale * k;
        out.byte_offset = new_boff;
    }
    if (term.is_2d_index) {
        out.is_2d_index = true;
        out.row_reg = term.row_reg;
        out.col_reg = term.col_reg;
        out.stride_param_index = term.stride_param_index;
        out.row_const_shift = term.row_const_shift;
    }
    if (term.is_gb_affine && k > 0 && k <= 1048576) {
        bool ok_gb = (term.gb_const >= 0 && term.gb_const <= 1048576 / k);
        for (int ax = 0; ax < 3 && ok_gb; ++ax) {
            if (term.gb_ctaid_coeff[ax] < 0 || term.gb_tid_coeff[ax] < 0 ||
                term.gb_ctaid_coeff[ax] > 1048576 / k || term.gb_tid_coeff[ax] > 1048576 / k) ok_gb = false;
        }
        if (ok_gb) {
            out.is_gb_affine = true;
            for (int ax = 0; ax < 3; ++ax) {
                out.gb_ctaid_coeff[ax] = term.gb_ctaid_coeff[ax] * k;
                out.gb_tid_coeff[ax] = term.gb_tid_coeff[ax] * k;
            }
            out.gb_const = term.gb_const * k;
        }
    }
    copy_gb2d(out, term);
    copy_ub_meta(out, term);
    if (term.s32_ub.valid) out.s32_ub = term.s32_ub;
    int64_t rmin = 0, rmax = 0;
    if (term.has_const_range && term.min_val >= 0 && term.max_val <= (0x7FFFFFFFLL / k) &&
        safe_add_i64(c.byte_offset, term.min_val * k, rmin) &&
        safe_add_i64(c.byte_offset, term.max_val * k, rmax)) {
        out.has_const_range = true;
        out.min_val = rmin;
        out.max_val = rmax;
    }
}

void eval_mad_non_ptr(
    const SymbolicEvalContext& ctx, const PtxStmt& st, const MadOperands& ops, SymbolicExpr& out) {
    std::string op1 = trim_ws(st.operands[1]);
    std::string op2 = trim_ws(st.operands[2]);
    std::string op3 = trim_ws(st.operands[3]);
    auto rit = ctx.rem_defs.find(op3);
    if (rit != ctx.rem_defs.end()) {
        int P = rit->second.denom_param;
        auto q2 = ctx.div_defs.find(op2);
        auto q1 = ctx.div_defs.find(op1);
        bool rope_hit = (ops.a.doubled_param_index == P && q2 != ctx.div_defs.end() &&
                         q2->second.denom_param == P && q2->second.num_reg == rit->second.num_reg) ||
                        (ops.b.doubled_param_index == P && q1 != ctx.div_defs.end() &&
                         q1->second.denom_param == P && q1->second.num_reg == rit->second.num_reg);
        if (rope_hit) {
            auto ne = lookup_symbolic_expr(rit->second.num_reg, ctx.exprs, ctx.shared_map);
            if (ne.s32_ub.valid) {
                S32UpperBound ru = s32_ub_scale(ne.s32_ub, 2);
                if (ru.valid && ru.add_req_pos(P)) {
                    out.s32_ub = ru;
                }
            }
            out.index_reg = rit->second.num_reg;
            out.index_scale = 2;
            out.rope_denom_param_index = P;
        }
    }
    auto try_set_mad_gb2d = [&](const SymbolicExpr& row_e, int stride_p, const SymbolicExpr& col_e) {
        if (!row_e.is_gb_affine) return;
        const bool col_ok = col_e.is_gb_affine ||
                            (col_e.is_const && col_e.const_val >= 0 && col_e.const_val <= 1048576);
        if (!col_ok) return;
        out.has_gb_2d = true;
        out.stride_param_index = stride_p;
        for (int ax = 0; ax < 3; ++ax) {
            out.gb2_row_ctaid[ax] = row_e.gb_ctaid_coeff[ax];
            out.gb2_row_tid[ax] = row_e.gb_tid_coeff[ax];
            out.gb2_col_ctaid[ax] = col_e.is_gb_affine ? col_e.gb_ctaid_coeff[ax] : 0;
            out.gb2_col_tid[ax] = col_e.is_gb_affine ? col_e.gb_tid_coeff[ax] : 0;
        }
        out.gb2_row_const = row_e.gb_const;
        out.gb2_col_const = col_e.is_gb_affine ? col_e.gb_const : col_e.const_val;
    };
    if (ops.b.bound_param_index >= 0) {
        out.is_2d_index = true;
        out.row_reg = op1;
        out.stride_param_index = ops.b.bound_param_index;
        out.col_reg = op3;
        out.uses_32bit_byte_offset = false;
        try_set_mad_gb2d(ops.a, ops.b.bound_param_index, ops.c);
    } else if (ops.a.bound_param_index >= 0) {
        out.is_2d_index = true;
        out.row_reg = op2;
        out.stride_param_index = ops.a.bound_param_index;
        out.col_reg = op3;
        out.uses_32bit_byte_offset = false;
        try_set_mad_gb2d(ops.b, ops.a.bound_param_index, ops.c);
    }
    if (ops.a.has_const_range && ops.b.has_const_range && ops.c.has_const_range &&
        ops.a.min_val >= 0 && ops.b.min_val >= 0 && ops.c.min_val >= 0) {
        int64_t max_lim = ops.is32 ? 0x7FFFFFFFLL : (INT64_MAX / 2);
        if ((ops.b.max_val == 0 || ops.a.max_val <= max_lim / ops.b.max_val) &&
            ops.c.max_val <= max_lim - ops.a.max_val * ops.b.max_val) {
            out.has_const_range = true;
            out.min_val = ops.a.min_val * ops.b.min_val + ops.c.min_val;
            out.max_val = ops.a.max_val * ops.b.max_val + ops.c.max_val;
            out.is_known_nonneg = true;
            if (out.max_val <= 0x7FFFFFFFLL) {
                out.s32_ub = s32_ub_const(static_cast<uint64_t>(out.max_val));
            }
        }
    }
}

void eval_mad(SymbolicEvalContext& ctx, const PtxStmt& st) {
    const std::string& dst = st.defs[0];
    MadOperands ops;
    ops.a = lookup_symbolic_expr(st.operands[1], ctx.exprs, ctx.shared_map);
    ops.b = lookup_symbolic_expr(st.operands[2], ctx.exprs, ctx.shared_map);
    ops.c = lookup_symbolic_expr(st.operands[3], ctx.exprs, ctx.shared_map);
    ops.av = ops.a.is_const ? normalize_const_for_op(ops.a.const_val, st) : 0;
    ops.bv = ops.b.is_const ? normalize_const_for_op(ops.b.const_val, st) : 0;
    ops.is32 = is_32bit_narrow_int_op(st);

    SymbolicExpr out;
    out.is_cta_uniform = ops.a.is_cta_uniform && ops.b.is_cta_uniform && ops.c.is_cta_uniform;
    out.is_warp_uniform = ops.a.is_warp_uniform && ops.b.is_warp_uniform && ops.c.is_warp_uniform;
    out.known_align_mult = std::min(
        std::min<uint32_t>(4096u, ops.a.known_align_mult * ops.b.known_align_mult),
        ops.c.known_align_mult);
    out.uses_32bit_byte_offset = ops.a.uses_32bit_byte_offset || ops.b.uses_32bit_byte_offset ||
                                 ops.c.uses_32bit_byte_offset ||
                                 (ops.is32 && ((ops.b.is_const && ops.bv > 1) || (ops.a.is_const && ops.av > 1)));

    eval_mad_s32_and_affine(ctx, st, ops, out);

    if (ops.c.prov != RegProvenanceKind::Unknown) {
        out.prov = ops.c.prov;
        out.addr_form = ops.c.addr_form;
        out.param_index = ops.c.param_index;
        out.symbol_name = ops.c.symbol_name;
        out.offset_align_mult = std::min(
            ops.c.offset_align_mult,
            std::min<uint32_t>(4096u, ops.a.known_align_mult * ops.b.known_align_mult));
        const bool c_exact_base = ops.c.is_exact_const_offset && !ops.c.is_2d_index && ops.c.index_reg.empty();
        if (c_exact_base && ops.b.is_const && ops.bv > 0 && ops.bv < (1LL << 30)) {
            apply_mad_ptr_scaled_term(ops.c, ops.a, st.operands[1], ops.bv, out);
        } else if (c_exact_base && ops.a.is_const && ops.av > 0 && ops.av < (1LL << 30)) {
            apply_mad_ptr_scaled_term(ops.c, ops.b, st.operands[2], ops.av, out);
        }
    } else {
        eval_mad_non_ptr(ctx, st, ops, out);
    }

    refine_known_zero_bits_from_range(out);
    assign_or_merge_def(ctx, dst, out, false);
}

void eval_bitwise(SymbolicEvalContext& ctx, const PtxStmt& st) {
    const std::string& dst = st.defs[0];
    SymbolicExpr a = lookup_symbolic_expr(st.operands[1], ctx.exprs, ctx.shared_map);
    SymbolicExpr b = lookup_symbolic_expr(st.operands[2], ctx.exprs, ctx.shared_map);
    SymbolicExpr out;
    out.is_cta_uniform = a.is_cta_uniform && b.is_cta_uniform;
    out.is_warp_uniform = a.is_warp_uniform && b.is_warp_uniform;
    const bool is32 = is_32bit_narrow_int_op(st);
    const bool a_nonneg = a.is_known_nonneg && (!is32 || !a.is_const || (a.const_val >= 0 && a.const_val <= 0x7FFFFFFFLL));
    const bool b_nonneg = b.is_known_nonneg && (!is32 || !b.is_const || (b.const_val >= 0 && b.const_val <= 0x7FFFFFFFLL));
    if (st.base_opcode == "and") {
        out.known_zero_bits = a.known_zero_bits | b.known_zero_bits;
        // Soundness: mask must clear bit 31 (<= 0x7FFFFFFF) to guarantee non-negative s32!
        // Masks like 0xfffffffc preserve negative values and only align low bits.
        if (b.is_const && b.const_val >= 0 && b.const_val <= 0x7FFFFFFFLL) {
            out.is_known_nonneg = true;
            out.has_const_range = true;
            out.min_val = 0;
            out.max_val = (a.has_const_range && a.min_val >= 0) ? std::min(a.max_val, b.const_val) : b.const_val;
            out.s32_ub = s32_ub_const(static_cast<uint64_t>(out.max_val));
            out.known_align_mult = std::max(a.known_align_mult, low_pow2_factor(b.const_val));
        } else if (a.is_const && a.const_val >= 0 && a.const_val <= 0x7FFFFFFFLL) {
            out.is_known_nonneg = true;
            out.has_const_range = true;
            out.min_val = 0;
            out.max_val = (b.has_const_range && b.min_val >= 0) ? std::min(b.max_val, a.const_val) : a.const_val;
            out.s32_ub = s32_ub_const(static_cast<uint64_t>(out.max_val));
            out.known_align_mult = std::max(b.known_align_mult, low_pow2_factor(a.const_val));
        } else {
            out.is_known_nonneg = a_nonneg && b_nonneg;
            if (b.is_const) out.known_align_mult = std::max(a.known_align_mult, low_pow2_factor(b.const_val));
            else if (a.is_const) out.known_align_mult = std::max(b.known_align_mult, low_pow2_factor(a.const_val));
        }
    } else if (st.base_opcode == "or") {
        out.known_zero_bits = a.known_zero_bits & b.known_zero_bits;
        out.is_known_nonneg = a_nonneg && b_nonneg;
        // Exact mathematical identity: for any non-negative integers a, b, 0 <= (a | b) <= a + b!
        if (a.s32_ub.valid && b.s32_ub.valid) {
            out.s32_ub = s32_ub_add(a.s32_ub, b.s32_ub);
            if (out.s32_ub.is_pure_const()) out.is_known_nonneg = true;
        }
        // Sound Triton tile-index rule: since 0 <= (a | b) <= a + b for non-negative integers,
        // propagate Grid-Block affine upper bounds across `or.b32 (ctaid << K), (tid & M)`!
        const bool a_gb_nn = a_nonneg || a.s32_ub.valid;
        const bool b_gb_nn = b_nonneg || b.s32_ub.valid;
        if (a_gb_nn && b_gb_nn) {
            auto gb_add_into = [](const SymbolicExpr& x, const SymbolicExpr& y, SymbolicExpr& dst_e) {
                bool ok = (x.gb_const >= 0 && y.gb_const >= 0 && x.gb_const <= 1048576 - y.gb_const);
                for (int ax = 0; ax < 3 && ok; ++ax) {
                    if (x.gb_ctaid_coeff[ax] < 0 || y.gb_ctaid_coeff[ax] < 0 ||
                        x.gb_tid_coeff[ax] < 0 || y.gb_tid_coeff[ax] < 0 ||
                        x.gb_ctaid_coeff[ax] > 1048576 - y.gb_ctaid_coeff[ax] ||
                        x.gb_tid_coeff[ax] > 1048576 - y.gb_tid_coeff[ax]) ok = false;
                }
                if (ok) {
                    dst_e.is_gb_affine = true;
                    for (int ax = 0; ax < 3; ++ax) {
                        dst_e.gb_ctaid_coeff[ax] = x.gb_ctaid_coeff[ax] + y.gb_ctaid_coeff[ax];
                        dst_e.gb_tid_coeff[ax] = x.gb_tid_coeff[ax] + y.gb_tid_coeff[ax];
                    }
                    dst_e.gb_const = x.gb_const + y.gb_const;
                }
            };
            if (a.is_gb_affine && b.is_gb_affine) {
                gb_add_into(a, b, out);
            } else if (a.is_gb_affine && b.has_const_range && b.min_val >= 0 && b.max_val <= 1048576) {
                SymbolicExpr bc;
                bc.is_gb_affine = true;
                bc.gb_const = b.max_val;
                gb_add_into(a, bc, out);
            } else if (b.is_gb_affine && a.has_const_range && a.min_val >= 0 && a.max_val <= 1048576) {
                SymbolicExpr ac;
                ac.is_gb_affine = true;
                ac.gb_const = a.max_val;
                gb_add_into(b, ac, out);
            }
            auto gb2d_or_col = [](const SymbolicExpr& g2, const SymbolicExpr& o, SymbolicExpr& dst_e) {
                if (!g2.has_gb_2d) return;
                if (o.is_gb_affine) {
                    bool ok = (g2.gb2_col_const >= 0 && o.gb_const >= 0 && g2.gb2_col_const <= 1048576 - o.gb_const);
                    for (int ax = 0; ax < 3 && ok; ++ax) {
                        if (g2.gb2_col_ctaid[ax] < 0 || o.gb_ctaid_coeff[ax] < 0 ||
                            g2.gb2_col_tid[ax] < 0 || o.gb_tid_coeff[ax] < 0 ||
                            g2.gb2_col_ctaid[ax] > 1048576 - o.gb_ctaid_coeff[ax] ||
                            g2.gb2_col_tid[ax] > 1048576 - o.gb_tid_coeff[ax]) ok = false;
                    }
                    if (ok) {
                        copy_gb2d(dst_e, g2);
                        for (int ax = 0; ax < 3; ++ax) {
                            dst_e.gb2_col_ctaid[ax] += o.gb_ctaid_coeff[ax];
                            dst_e.gb2_col_tid[ax] += o.gb_tid_coeff[ax];
                        }
                        dst_e.gb2_col_const += o.gb_const;
                    }
                } else if (o.has_const_range && o.min_val >= 0 && o.max_val <= 1048576 &&
                           g2.gb2_col_const >= 0 && g2.gb2_col_const <= 1048576 - o.max_val) {
                    copy_gb2d(dst_e, g2);
                    dst_e.gb2_col_const += o.max_val;
                }
            };
            if (a.has_gb_2d && !b.has_gb_2d) gb2d_or_col(a, b, out);
            else if (b.has_gb_2d && !a.has_gb_2d) gb2d_or_col(b, a, out);
        }
        // Sound bitwise-disjoint reg-reg OR == exact integer addition (`(a & b) == 0`)
        auto is_disjoint_pair = [&](const SymbolicExpr& x, const SymbolicExpr& y) -> bool {
            if (is32 && ((x.known_zero_bits | y.known_zero_bits) == 0xFFFFFFFFu)) return true;
            uint32_t ax = x.known_align_mult;
            if (ax > 1u && (ax & (ax - 1u)) == 0u && y.has_const_range && y.min_val >= 0 &&
                static_cast<uint64_t>(y.max_val) < static_cast<uint64_t>(ax)) {
                return true;
            }
            uint32_t ay = y.known_align_mult;
            if (ay > 1u && (ay & (ay - 1u)) == 0u && x.has_const_range && x.min_val >= 0 &&
                static_cast<uint64_t>(x.max_val) < static_cast<uint64_t>(ay)) {
                return true;
            }
            return false;
        };
        if (is_disjoint_pair(a, b)) {
            propagate_tid_add(a, b, 1, is32, out);
        }
        out.known_align_mult = std::min(a.known_align_mult, b.known_align_mult);
        if (b.is_const) out.known_align_mult = std::min(a.known_align_mult, low_pow2_factor(b.const_val));
        else if (a.is_const) out.known_align_mult = std::min(b.known_align_mult, low_pow2_factor(a.const_val));
        if (a.has_const_range && b.has_const_range && a.min_val >= 0 && b.min_val >= 0 &&
            a.max_val <= 0x3FFFFFFFLL && b.max_val <= 0x3FFFFFFFLL) {
            out.has_const_range = true;
            out.min_val = std::max(a.min_val, b.min_val);
            out.max_val = std::min(next_bitmask(std::max(a.max_val, b.max_val)), a.max_val + b.max_val);
            if (out.max_val <= 0x7FFFFFFFLL) out.s32_ub = s32_ub_const(static_cast<uint64_t>(out.max_val));
        }
        // Soundness: `(x | k) == (x + k)` iff `(x & k) == 0`, proven by either:
        //   (1) `known_align_mult` is a power of 2 strictly greater than `k`, OR
        //   (2) `KnownBits`: every 1-bit of `k` is in `x.known_zero_bits`!
        auto is_disjoint_or_const = [](const SymbolicExpr& x, int64_t k) -> bool {
            if (k <= 0 || k > 1048576) return false;
            uint32_t align_m = x.known_align_mult;
            if (align_m > 1u && (align_m & (align_m - 1u)) == 0u &&
                static_cast<uint64_t>(k) < static_cast<uint64_t>(align_m)) {
                return true;
            }
            uint32_t uk = static_cast<uint32_t>(k);
            return (x.known_zero_bits & uk) == uk;
        };
        if (ctx.def_cnt(dst) <= 1) {
            std::string op1_s = trim_ws(st.operands[1]);
            std::string op2_s = trim_ws(st.operands[2]);
            if (b.is_const && b.const_val > 0 && b.const_val <= 1048576 &&
                !op1_s.empty() && op1_s[0] == '%' && ctx.def_cnt(op1_s) <= 1 &&
                is_disjoint_or_const(a, b.const_val)) {
                ctx.out_state.or_const_alias[dst] = {op1_s, b.const_val};
                if (a.s32_ub.valid) out.s32_ub = s32_ub_add(a.s32_ub, s32_ub_const(static_cast<uint64_t>(b.const_val)));
            } else if (a.is_const && a.const_val > 0 && a.const_val <= 1048576 &&
                       !op2_s.empty() && op2_s[0] == '%' && ctx.def_cnt(op2_s) <= 1 &&
                       is_disjoint_or_const(b, a.const_val)) {
                ctx.out_state.or_const_alias[dst] = {op2_s, a.const_val};
                if (b.s32_ub.valid) out.s32_ub = s32_ub_add(b.s32_ub, s32_ub_const(static_cast<uint64_t>(a.const_val)));
            }
        }
    } else {
        out.known_zero_bits = a.known_zero_bits & b.known_zero_bits;
        out.known_align_mult = std::min(a.known_align_mult, b.known_align_mult);
        if (a.has_const_range && b.has_const_range && a.min_val >= 0 && b.min_val >= 0 &&
            a.max_val <= 0x3FFFFFFFLL && b.max_val <= 0x3FFFFFFFLL) {
            out.is_known_nonneg = true;
            out.has_const_range = true;
            out.min_val = 0;
            out.max_val = std::min(next_bitmask(std::max(a.max_val, b.max_val)), a.max_val + b.max_val);
            if (out.max_val <= 0x7FFFFFFFLL) out.s32_ub = s32_ub_const(static_cast<uint64_t>(out.max_val));
        }
    }
    // Sound KnownBits range tightening: if bit 31 is provably 0 on a 32-bit bitwise result,
    // ~known_zero_bits is an exact non-negative upper bound (e.g. xor of [0,56] values <= 56, not 63!).
    if (is32 && (out.known_zero_bits & 0x80000000u) != 0u) {
        int64_t kb_max = static_cast<int64_t>(~out.known_zero_bits);
        out.is_known_nonneg = true;
        if (!out.has_const_range) {
            out.has_const_range = true;
            out.min_val = 0;
            out.max_val = kb_max;
        } else if (out.min_val >= 0) {
            out.max_val = std::min(out.max_val, kb_max);
        }
        if (out.max_val <= 0x7FFFFFFFLL) {
            out.s32_ub = s32_ub_const(static_cast<uint64_t>(out.max_val));
        }
    }
    if (out.has_const_range && out.min_val >= 0) {
        out.is_tid_affine = true;
        out.tid_min_extra = out.min_val;
        out.tid_max_extra = out.max_val;
        if (!out.is_gb_affine && out.max_val <= 1048576) {
            out.is_gb_affine = true;
            out.gb_const = out.max_val;
        }
    }
    refine_known_zero_bits_from_range(out);
    assign_or_merge_def(ctx, dst, out, false);
}

void eval_selp(SymbolicEvalContext& ctx, const PtxStmt& st) {
    const std::string& dst = st.defs[0];
    SymbolicExpr a = lookup_symbolic_expr(st.operands[1], ctx.exprs, ctx.shared_map);
    SymbolicExpr b = lookup_symbolic_expr(st.operands[2], ctx.exprs, ctx.shared_map);
    std::string p_tok = trim_ws(st.operands[3]);
    bool p_neg = false;
    if (!p_tok.empty() && p_tok[0] == '!') {
        p_neg = true;
        p_tok = trim_ws(p_tok.substr(1));
    }
    SymbolicExpr pe = lookup_symbolic_expr(p_tok, ctx.exprs, ctx.shared_map);
    SymbolicExpr out;
    out.is_cta_uniform = a.is_cta_uniform && b.is_cta_uniform && pe.is_cta_uniform;
    out.is_warp_uniform = a.is_warp_uniform && b.is_warp_uniform && pe.is_warp_uniform;
    out.known_align_mult = std::min(a.known_align_mult, b.known_align_mult);
    out.known_zero_bits = a.known_zero_bits & b.known_zero_bits;
    out.is_known_nonneg = a.is_known_nonneg && b.is_known_nonneg;
    if (a.has_const_range && b.has_const_range) {
        out.has_const_range = true;
        out.min_val = std::min(a.min_val, b.min_val);
        out.max_val = std::max(a.max_val, b.max_val);
        if (out.min_val >= 0 && out.max_val <= 0x7FFFFFFFLL) {
            out.is_known_nonneg = true;
            out.s32_ub = s32_ub_const(static_cast<uint64_t>(out.max_val));
            out.is_tid_affine = true;
            out.tid_min_extra = out.min_val;
            out.tid_max_extra = out.max_val;
        }
    }
    if (a.prov != RegProvenanceKind::Unknown && a.prov == b.prov &&
        a.addr_form == b.addr_form &&
        a.param_index == b.param_index && a.symbol_name == b.symbol_name) {
        out.prov = a.prov;
        out.addr_form = a.addr_form;
        out.param_index = a.param_index;
        out.symbol_name = a.symbol_name;
        out.offset_align_mult = std::min(a.offset_align_mult, b.offset_align_mult);
    }
    if (ctx.def_cnt(dst) <= 1 && !p_tok.empty() && p_tok[0] == '%') {
        std::string op1_s = trim_ws(st.operands[1]);
        std::string op2_s = trim_ws(st.operands[2]);
        auto try_selp_zero = [&](const SymbolicExpr& val_e, const std::string& val_s,
                                 const SymbolicExpr& zero_e, bool want_true) {
            if (!zero_e.is_const || zero_e.const_val != 0) return;
            if (val_e.is_const && val_e.const_val >= 1 && val_e.const_val <= 16) {
                SelpZeroGuard sg;
                sg.max_bytes = static_cast<uint32_t>(val_e.const_val);
                sg.exact_non_zero = true;
                sg.preds.push_back({p_tok, want_true});
                ctx.out_state.selp_cp_guards[dst] = std::move(sg);
            } else {
                auto sit = ctx.out_state.selp_cp_guards.find(val_s);
                if (sit != ctx.out_state.selp_cp_guards.end() && sit->second.preds.size() < 8) {
                    SelpZeroGuard sg = sit->second;
                    sg.preds.push_back({p_tok, want_true});
                    ctx.out_state.selp_cp_guards[dst] = std::move(sg);
                }
            }
        };
        try_selp_zero(a, op1_s, b, !p_neg);
        try_selp_zero(b, op2_s, a, p_neg);
    }
    assign_or_merge_def(ctx, dst, out, !st.guard_pred.empty());
}

void eval_pred_logic(SymbolicEvalContext& ctx, const PtxStmt& st) {
    const std::string& p = st.defs[0];
    std::string p1 = trim_ws(st.operands[1]);
    std::string p2 = trim_ws(st.operands[2]);
    if (ctx.def_cnt(p) <= 1) {
        if (st.base_opcode == "and") ctx.out_state.pred_and_defs[p] = {p1, p2};
        else ctx.out_state.pred_or_defs[p] = {p1, p2};
    }
    std::string p1_clean = (!p1.empty() && p1[0] == '!') ? trim_ws(p1.substr(1)) : p1;
    std::string p2_clean = (!p2.empty() && p2[0] == '!') ? trim_ws(p2.substr(1)) : p2;
    SymbolicExpr e1 = lookup_symbolic_expr(p1_clean, ctx.exprs, ctx.shared_map);
    SymbolicExpr e2 = lookup_symbolic_expr(p2_clean, ctx.exprs, ctx.shared_map);
    SymbolicExpr out;
    out.is_cta_uniform = e1.is_cta_uniform && e2.is_cta_uniform;
    out.is_warp_uniform = e1.is_warp_uniform && e2.is_warp_uniform;
    assign_or_merge_def(ctx, p, out, false);
}

void eval_setp(SymbolicEvalContext& ctx, const PtxStmt& st) {
    const std::string& p = st.defs[0];
    SymbolicExpr lhs = lookup_symbolic_expr(st.operands[1], ctx.exprs, ctx.shared_map);
    SymbolicExpr rhs = lookup_symbolic_expr(st.operands[2], ctx.exprs, ctx.shared_map);
    SymbolicExpr out;
    out.is_cta_uniform = lhs.is_cta_uniform && rhs.is_cta_uniform;
    out.is_warp_uniform = lhs.is_warp_uniform && rhs.is_warp_uniform;
    bool has_bool_combiner = (st.operands.size() >= 4);
    if (has_bool_combiner) {
        std::string p3 = trim_ws(st.operands[3]);
        if (!p3.empty() && p3[0] == '!') p3 = trim_ws(p3.substr(1));
        SymbolicExpr c3 = lookup_symbolic_expr(p3, ctx.exprs, ctx.shared_map);
        out.is_cta_uniform &= c3.is_cta_uniform;
        out.is_warp_uniform &= c3.is_warp_uniform;
    }
    for (const auto& d : st.defs) {
        assign_or_merge_def(ctx, d, out, false);
    }
    if (!has_bool_combiner && !is_float_ptx_op(st) && !is_sub32_int_op(st) &&
        ctx.def_cnt(p) <= 1 && !st.modifiers.empty()) {
        SetpFact f;
        f.cmp = st.modifiers[0];
        for (const auto& m : st.modifiers) {
            if (m == "u32" || m == "u64" || m == "u16" || m == "u8") f.is_unsigned = true;
        }
        f.lhs = trim_ws(st.operands[1]);
        f.rhs = trim_ws(st.operands[2]);
        f.def_bb = ctx.active_cur_bb;
        f.def_stmt = st.id;
        if (ctx.final_snap_pass) {
            auto lt = ctx.out_state.reg_is_tid_axis.find(f.lhs);
            if (lt != ctx.out_state.reg_is_tid_axis.end()) f.lhs_tid_axis = lt->second;
            auto rt = ctx.out_state.reg_is_tid_axis.find(f.rhs);
            if (rt != ctx.out_state.reg_is_tid_axis.end()) f.rhs_tid_axis = rt->second;
        }
        ctx.out_state.pred_defs[p] = f;
    }
}

void eval_generic_uniformity(SymbolicEvalContext& ctx, const PtxStmt& st) {
    if (st.defs.empty()) return;
    bool u_cta = !is_inherently_non_uniform_inst(st);
    bool u_warp = u_cta;
    if (u_cta && (st.mem.kind == PtxMemKind::Load || st.mem.kind == PtxMemKind::Atomic)) {
        // Soundness (W1.3): only immutable .param / .const loads are CTA-uniform!
        if (st.mem.space != PtxSpace::Param && st.mem.space != PtxSpace::Const) {
            u_cta = false;
            u_warp = false;
        }
    }
    for (const auto& ur : st.uses) {
        auto ue = lookup_symbolic_expr(ur, ctx.exprs, ctx.shared_map);
        u_cta &= ue.is_cta_uniform;
        u_warp &= ue.is_warp_uniform;
    }
    SymbolicExpr e;
    e.is_cta_uniform = u_cta;
    e.is_warp_uniform = u_warp;
    for (const auto& d : st.defs) {
        assign_or_merge_def(ctx, d, e, false);
    }
}

} // namespace

// Stage 1: Symbolic affine, tid-affine, 2D-affine, RoPE div/rem, and IV fixed-point propagation
SymbolicPassOutput run_symbolic_propagation_pass(const SymbolicPassInput& in) {
    SymbolicEvalContext ctx(in);
    init_symbolic_eval_context(ctx);

    for (ctx.pass = 0; ctx.pass < 5; ++ctx.pass) {
        ctx.pass_prov_seen.clear();
        ctx.in_loop_iv_expr.clear();
        ctx.iv_linear_to_reg.clear();
        if (ctx.pass >= 1) {
            LoopAnalysisContext loop_ctx{
                ctx.fn, ctx.stmt_to_bb, ctx.shared_map, ctx.out_state.pred_defs,
                ctx.out_state.reg_is_tid_axis, ctx.out_state.reg_is_ntid_axis, ctx.out_state.reg_is_grid_stride_axis,
                ctx.exprs, ctx.natural_loops,
                ctx.out_state.iv_facts, ctx.out_state.co_evolving_ivs, ctx.out_state.loop_ptr_ivs,
                ctx.out_state.lockstep_2d_facts, ctx.out_state.unroll_ptr_facts};
            analyze_counted_loops(loop_ctx);
            seed_iv_facts_into_exprs(ctx);
        }

        ctx.final_snap_pass = (ctx.pass == 4);
        ctx.converged_exprs.clear();
        if (ctx.final_snap_pass) {
            ctx.converged_exprs = ctx.exprs;
            ctx.exprs.clear();
            init_special_exprs(ctx.fn, ctx.exprs);
            ctx.seed_special_axis_maps();
            seed_iv_facts_into_exprs(ctx);
        }

        ctx.active_cur_bb = -1;
        ctx.prev_snap_bb = -1;
        ctx.snap_last_def_bb.clear();
        ctx.snap_def_seen_cnt.clear();

        for (const auto& st : ctx.fn.stmts) {
            if (st.kind != PtxStmtKind::Instruction) continue;
            const int cur_bb = ctx.stmt_to_bb[st.id];
            ctx.active_cur_bb = cur_bb;

            if (ctx.final_snap_pass && cur_bb != ctx.prev_snap_bb) {
                reset_snap_block_exprs(ctx, cur_bb);
            }
            if (ctx.final_snap_pass && st.mem.kind != PtxMemKind::None) {
                if (!st.mem.base_reg.empty()) {
                    ctx.out_state.stmt_base_expr_snap[st.id] =
                        lookup_symbolic_expr(st.mem.base_reg, ctx.exprs, ctx.shared_map);
                }
                if (st.mem.kind == PtxMemKind::CpAsync && !st.mem.cp_src_reg.empty()) {
                    ctx.out_state.stmt_cpsrc_expr_snap[st.id] =
                        lookup_symbolic_expr(st.mem.cp_src_reg, ctx.exprs, ctx.shared_map);
                }
            }
            if (ctx.final_snap_pass) {
                for (const auto& dr : st.defs) {
                    ctx.snap_last_def_bb[dr] = cur_bb;
                    ctx.snap_def_seen_cnt[dr]++;
                }
            }

            // Soundness: predicated instructions (`@%p op dst, ...`) conditionally leave `dst` unmodified!
            if (!st.guard_pred.empty()) {
                eval_predicated_stmt(ctx, st);
            } else if (st.base_opcode == "ld" && st.mem.space == PtxSpace::Param && !st.defs.empty()) {
                eval_param_load(ctx, st);
            } else if ((st.base_opcode == "mov" || st.base_opcode == "cvt" || st.base_opcode == "cvta") &&
                       st.operands.size() >= 2 && !st.defs.empty()) {
                eval_mov_cvt_cvta(ctx, st);
            } else if (st.base_opcode == "rem" && st.operands.size() >= 3 && !st.defs.empty() &&
                       !is_float_ptx_op(st) && !is_sub32_int_op(st)) {
                eval_rem(ctx, st);
            } else if (st.base_opcode == "shl" && st.operands.size() >= 3 && !st.defs.empty() &&
                       !is_float_ptx_op(st) && !is_sub32_int_op(st)) {
                eval_shl(ctx, st);
            } else if (st.base_opcode == "shr" && st.operands.size() >= 3 && !st.defs.empty() &&
                       !is_float_ptx_op(st) && !is_sub32_int_op(st)) {
                eval_shr(ctx, st);
            } else if (st.base_opcode == "bfe" && st.operands.size() >= 4 && !st.defs.empty() &&
                       !is_sub32_int_op(st)) {
                eval_bfe(ctx, st);
            } else if (st.base_opcode == "div" && st.operands.size() >= 3 && !st.defs.empty() &&
                       !is_float_ptx_op(st) && !is_sub32_int_op(st)) {
                eval_div(ctx, st);
            } else if (st.base_opcode == "mul" && st.operands.size() >= 3 && !st.defs.empty() &&
                       !is_float_ptx_op(st) && !is_sub32_int_op(st) && !is_mul_hi_op(st)) {
                eval_mul(ctx, st);
            } else if ((st.base_opcode == "add" || st.base_opcode == "sub") &&
                       st.operands.size() >= 3 && !st.defs.empty() &&
                       !is_float_ptx_op(st) && !is_sub32_int_op(st)) {
                eval_add_sub(ctx, st);
            } else if (st.base_opcode == "mad" && st.operands.size() >= 4 && !st.defs.empty() &&
                       !is_float_ptx_op(st) && !is_sub32_int_op(st) && !is_mul_hi_op(st)) {
                eval_mad(ctx, st);
            } else if ((st.base_opcode == "and" || st.base_opcode == "or" || st.base_opcode == "xor") &&
                       st.operands.size() >= 3 && !st.defs.empty() && !is_sub32_int_op(st) &&
                       (st.modifiers.empty() || st.modifiers[0] != "pred")) {
                eval_bitwise(ctx, st);
            } else if (st.base_opcode == "selp" && st.operands.size() >= 4 && !st.defs.empty() &&
                       !is_float_ptx_op(st) && !is_sub32_int_op(st)) {
                eval_selp(ctx, st);
            } else if ((st.base_opcode == "and" || st.base_opcode == "or") &&
                       st.operands.size() >= 3 && !st.defs.empty() &&
                       !st.modifiers.empty() && st.modifiers[0] == "pred") {
                eval_pred_logic(ctx, st);
            } else if (st.base_opcode == "setp" && st.operands.size() >= 3 && !st.defs.empty()) {
                eval_setp(ctx, st);
            } else {
                eval_generic_uniformity(ctx, st);
            }
        }
    }

    // Soundness (W1.3): clamp every register's uniformity to the sound joint control-dependence +
    // dataflow fixed point so no back-edge or multi-block divergence can stay spuriously uniform!
    for (auto& kv : ctx.exprs) {
        auto jcit = ctx.joint_cta_uni.find(kv.first);
        if (jcit != ctx.joint_cta_uni.end() && !jcit->second) kv.second.is_cta_uniform = false;
        auto jwit = ctx.joint_warp_uni.find(kv.first);
        if (jwit != ctx.joint_warp_uni.end() && !jwit->second) kv.second.is_warp_uniform = false;
        if (kv.second.is_cta_uniform && !kv.second.is_warp_uniform) kv.second.is_cta_uniform = false;
    }

    LoopAnalysisContext final_loop_ctx{
        ctx.fn, ctx.stmt_to_bb, ctx.shared_map, ctx.out_state.pred_defs,
        ctx.out_state.reg_is_tid_axis, ctx.out_state.reg_is_ntid_axis, ctx.out_state.reg_is_grid_stride_axis,
        ctx.exprs, ctx.natural_loops,
        ctx.out_state.iv_facts, ctx.out_state.co_evolving_ivs, ctx.out_state.loop_ptr_ivs,
        ctx.out_state.lockstep_2d_facts, ctx.out_state.unroll_ptr_facts};
    analyze_counted_loops(final_loop_ctx);
    ctx.out_state.div_defs = std::move(ctx.div_defs);
    return ctx.out_state;
}

} // namespace kernelguard
