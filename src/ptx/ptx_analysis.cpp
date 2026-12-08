#include "ptx_analysis_internal.hpp"

#include <algorithm>
#include <climits>
#include <cstdlib>
#include <functional>

namespace kernelguard {

namespace {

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
    auto add_tid = [&](const std::string& name, int axis, uint32_t max_bound) {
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
        if (max_bound > 0) {
            e.has_const_range = true;
            e.min_val = 0;
            e.max_val = static_cast<int64_t>(max_bound) - 1;
            e.s32_ub = s32_ub_const(static_cast<uint64_t>(max_bound - 1));
            e.known_zero_bits = ~static_cast<uint32_t>(next_bitmask(e.max_val));
        }
        exprs[name] = e;
    };
    // Both .reqntid and .maxntid soundly bound %tid.{x,y,z} in [0, bound-1] (CUDA driver enforces blockDim <= maxntid)
    add_tid("%tid.x", 0, fn.reqntid[0] > 0 ? fn.reqntid[0] : fn.maxntid[0]);
    add_tid("%tid.y", 1, fn.reqntid[1] > 0 ? fn.reqntid[1] : fn.maxntid[1]);
    add_tid("%tid.z", 2, fn.reqntid[2] > 0 ? fn.reqntid[2] : fn.maxntid[2]);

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

struct StrideChainInfo {
    std::string root_reg;
    std::string stride_reg;
    int64_t step = 0;
};

struct DivRemFact {
    std::string num_reg;
    int denom_param = -1;
    int denom_params[KG_MAX_PROD_FACTORS] = {-1, -1, -1, -1, -1};
    int denom_count = 0;
};

struct SelpZeroGuard {
    uint32_t max_bytes = 0;
    bool exact_non_zero = false; // True iff every non-zero outcome equals max_bytes (e.g. selp(16, 0, p))
    std::vector<std::pair<std::string, bool>> preds;
};

struct SymbolicPassOutput {
    std::unordered_map<std::string, SetpFact> pred_defs;
    std::unordered_map<std::string, std::pair<std::string, std::string>> pred_and_defs;
    std::unordered_map<std::string, std::pair<std::string, std::string>> pred_or_defs;
    std::unordered_map<std::string, std::pair<std::string, int64_t>> or_const_alias;
    std::unordered_map<std::string, std::pair<std::string, int64_t>> add_const_alias;
    std::unordered_map<std::string, std::string> reg_equiv; // Bit-identical 32-bit aliases (e.g. trunc(widen(r)) == r)
    std::unordered_map<std::string, DivRemFact> div_defs;
    std::unordered_map<std::string, SelpZeroGuard> selp_cp_guards;
    std::unordered_map<std::string, int> reg_is_tid_axis;
    std::unordered_map<std::string, int> reg_is_ctaid_axis;
    std::unordered_map<std::string, int> reg_is_ntid_axis;
    std::unordered_map<std::string, int> reg_is_nctaid_axis;
    std::unordered_map<std::string, int> reg_is_grid_stride_axis;
    std::unordered_map<std::string, StrideChainInfo> strided_chain;
    std::unordered_map<int, SymbolicExpr> stmt_base_expr_snap;
    std::unordered_map<int, SymbolicExpr> stmt_cpsrc_expr_snap;
    std::unordered_map<std::string, IvFact> iv_facts;
    std::unordered_map<std::string, CoEvolvingIvFact> co_evolving_ivs;
    std::unordered_map<std::string, LoopPtrIvFact> loop_ptr_ivs;
    std::unordered_map<std::string, Lockstep2DFact> lockstep_2d_facts;
    std::unordered_map<std::string, UnrollPtrFact> unroll_ptr_facts;
};

class PreconditionTableBuilder {
public:
    PreconditionTableBuilder(const PtxFunction& fn, std::vector<EntryPrecondition>& table)
        : fn_(fn), table_(table) {}

    int add_1d(int ptr_pidx, int bound_pidx, int64_t scale, int64_t extra,
               bool is_write, uint32_t align_div = 1,
               bool require_pos = false, int align_pidx = -1) {
        for (size_t i = 0; i < table_.size(); ++i) {
            auto& ep = table_[i];
            if (ep.kind == EntryPrecondKind::Global1D &&
                ep.ptr_param_index == ptr_pidx &&
                ep.bound_param_index == bound_pidx &&
                ep.scale_bytes == scale &&
                ep.align_div == align_div &&
                ep.require_positive == require_pos &&
                ep.align_param_index == align_pidx) {
                ep.max_const_offset_plus_width = std::max(ep.max_const_offset_plus_width, extra);
                if (is_write) ep.is_write = true; else ep.is_read = true;
                return static_cast<int>(i);
            }
        }
        EntryPrecondition ep;
        ep.kind = EntryPrecondKind::Global1D;
        ep.ptr_param_index = ptr_pidx;
        ep.bound_param_index = bound_pidx;
        ep.bound_param_name = fn_.params[bound_pidx].name;
        ep.bound_param_type = fn_.params[bound_pidx].type;
        ep.scale_bytes = scale;
        ep.max_const_offset_plus_width = extra;
        ep.align_div = align_div;
        ep.require_positive = require_pos;
        ep.align_param_index = align_pidx;
        if (align_pidx >= 0 && align_pidx < static_cast<int>(fn_.params.size())) {
            ep.align_param_name = fn_.params[align_pidx].name;
            ep.align_param_type = fn_.params[align_pidx].type;
        }
        ep.is_write = is_write;
        ep.is_read = !is_write;
        table_.push_back(std::move(ep));
        return static_cast<int>(table_.size()) - 1;
    }

    int add_const(int ptr_pidx, int64_t end_bytes, bool is_write) {
        for (size_t i = 0; i < table_.size(); ++i) {
            auto& ep = table_[i];
            if (ep.kind == EntryPrecondKind::GlobalConstBound && ep.ptr_param_index == ptr_pidx) {
                ep.max_const_offset_plus_width = std::max(ep.max_const_offset_plus_width, end_bytes);
                if (is_write) ep.is_write = true; else ep.is_read = true;
                return static_cast<int>(i);
            }
        }
        EntryPrecondition ep;
        ep.kind = EntryPrecondKind::GlobalConstBound;
        ep.ptr_param_index = ptr_pidx;
        ep.max_const_offset_plus_width = end_bytes;
        ep.is_write = is_write;
        ep.is_read = !is_write;
        table_.push_back(std::move(ep));
        return static_cast<int>(table_.size()) - 1;
    }

    int add_1d_grid(int ptr_pidx, int gaxis, int64_t scale, int64_t extra, bool is_write) {
        for (size_t i = 0; i < table_.size(); ++i) {
            auto& ep = table_[i];
            if (ep.kind == EntryPrecondKind::Global1DGrid &&
                ep.ptr_param_index == ptr_pidx && ep.grid_axis == gaxis && ep.scale_bytes == scale) {
                ep.max_const_offset_plus_width = std::max(ep.max_const_offset_plus_width, extra);
                if (is_write) ep.is_write = true; else ep.is_read = true;
                return static_cast<int>(i);
            }
        }
        EntryPrecondition ep;
        ep.kind = EntryPrecondKind::Global1DGrid;
        ep.ptr_param_index = ptr_pidx;
        ep.grid_axis = gaxis;
        ep.scale_bytes = scale;
        ep.max_const_offset_plus_width = extra;
        ep.is_write = is_write;
        ep.is_read = !is_write;
        table_.push_back(std::move(ep));
        return static_cast<int>(table_.size()) - 1;
    }

    int add_2d_param(int ptr_pidx, int rows_pidx, int cols_pidx, int64_t scale,
                     int64_t extra, bool is_write, uint32_t align_div = 1) {
        for (size_t i = 0; i < table_.size(); ++i) {
            auto& ep = table_[i];
            if (ep.kind == EntryPrecondKind::Global2DParam &&
                ep.ptr_param_index == ptr_pidx &&
                ep.bound_param_index == rows_pidx &&
                ep.bound2_param_index == cols_pidx &&
                ep.scale_bytes == scale &&
                ep.align_div == align_div) {
                ep.max_const_offset_plus_width = std::max(ep.max_const_offset_plus_width, extra);
                if (is_write) ep.is_write = true; else ep.is_read = true;
                return static_cast<int>(i);
            }
        }
        EntryPrecondition ep;
        ep.kind = EntryPrecondKind::Global2DParam;
        ep.ptr_param_index = ptr_pidx;
        ep.bound_param_index = rows_pidx;
        ep.bound_param_name = fn_.params[rows_pidx].name;
        ep.bound_param_type = fn_.params[rows_pidx].type;
        ep.bound2_param_index = cols_pidx;
        ep.bound2_param_name = fn_.params[cols_pidx].name;
        ep.bound2_param_type = fn_.params[cols_pidx].type;
        ep.scale_bytes = scale;
        ep.max_const_offset_plus_width = extra;
        ep.align_div = align_div;
        ep.is_write = is_write;
        ep.is_read = !is_write;
        table_.push_back(std::move(ep));
        return static_cast<int>(table_.size()) - 1;
    }

    int add_2d_strided_param(int ptr_pidx, int rows_pidx, int cols_pidx, int stride_pidx,
                             int64_t scale, int64_t extra, bool is_write, uint32_t align_div = 1) {
        for (size_t i = 0; i < table_.size(); ++i) {
            auto& ep = table_[i];
            if (ep.kind == EntryPrecondKind::Global2DStridedParam &&
                ep.ptr_param_index == ptr_pidx &&
                ep.bound_param_index == rows_pidx &&
                ep.bound2_param_index == cols_pidx &&
                ep.stride_param_index == stride_pidx &&
                ep.scale_bytes == scale &&
                ep.align_div == align_div) {
                ep.max_const_offset_plus_width = std::max(ep.max_const_offset_plus_width, extra);
                if (is_write) ep.is_write = true; else ep.is_read = true;
                return static_cast<int>(i);
            }
        }
        EntryPrecondition ep;
        ep.kind = EntryPrecondKind::Global2DStridedParam;
        ep.ptr_param_index = ptr_pidx;
        ep.bound_param_index = rows_pidx;
        ep.bound_param_name = fn_.params[rows_pidx].name;
        ep.bound_param_type = fn_.params[rows_pidx].type;
        ep.bound2_param_index = cols_pidx;
        ep.bound2_param_name = fn_.params[cols_pidx].name;
        ep.bound2_param_type = fn_.params[cols_pidx].type;
        ep.stride_param_index = stride_pidx;
        ep.stride_param_name = fn_.params[stride_pidx].name;
        ep.stride_param_type = fn_.params[stride_pidx].type;
        ep.scale_bytes = scale;
        ep.max_const_offset_plus_width = extra;
        ep.align_div = align_div;
        ep.is_write = is_write;
        ep.is_read = !is_write;
        table_.push_back(std::move(ep));
        return static_cast<int>(table_.size()) - 1;
    }

    int add_2d_grid(int ptr_pidx, int gaxis, int stride_pidx, int cols_pidx,
                    int64_t scale, int64_t extra, bool is_write, uint32_t align_div = 1) {
        for (size_t i = 0; i < table_.size(); ++i) {
            auto& ep = table_[i];
            if (ep.kind == EntryPrecondKind::Global2DGrid &&
                ep.ptr_param_index == ptr_pidx && ep.grid_axis == gaxis &&
                ep.bound_param_index == stride_pidx && ep.bound2_param_index == cols_pidx &&
                ep.scale_bytes == scale && ep.align_div == align_div) {
                ep.max_const_offset_plus_width = std::max(ep.max_const_offset_plus_width, extra);
                if (is_write) ep.is_write = true; else ep.is_read = true;
                return static_cast<int>(i);
            }
        }
        EntryPrecondition ep;
        ep.kind = EntryPrecondKind::Global2DGrid;
        ep.ptr_param_index = ptr_pidx;
        ep.grid_axis = gaxis;
        ep.bound_param_index = stride_pidx;
        ep.bound_param_name = fn_.params[stride_pidx].name;
        ep.bound_param_type = fn_.params[stride_pidx].type;
        ep.bound2_param_index = cols_pidx;
        if (cols_pidx >= 0 && cols_pidx < static_cast<int>(fn_.params.size())) {
            ep.bound2_param_name = fn_.params[cols_pidx].name;
            ep.bound2_param_type = fn_.params[cols_pidx].type;
        }
        ep.scale_bytes = scale;
        ep.max_const_offset_plus_width = extra;
        ep.align_div = align_div;
        ep.is_write = is_write;
        ep.is_read = !is_write;
        table_.push_back(std::move(ep));
        return static_cast<int>(table_.size()) - 1;
    }

    int add_shared_tid(int64_t cx, int64_t cy, int64_t cz,
                       int64_t min_ex, int64_t max_ex_w, uint64_t sz) {
        for (size_t i = 0; i < table_.size(); ++i) {
            auto& ep = table_[i];
            if (ep.kind == EntryPrecondKind::SharedTidBound &&
                ep.tid_x_coeff == cx && ep.tid_y_coeff == cy && ep.tid_z_coeff == cz &&
                ep.shared_static_size == sz) {
                ep.tid_min_extra = std::min(ep.tid_min_extra, min_ex);
                ep.tid_max_extra_plus_w = std::max(ep.tid_max_extra_plus_w, max_ex_w);
                return static_cast<int>(i);
            }
        }
        EntryPrecondition ep;
        ep.kind = EntryPrecondKind::SharedTidBound;
        ep.tid_x_coeff = cx;
        ep.tid_y_coeff = cy;
        ep.tid_z_coeff = cz;
        ep.tid_min_extra = min_ex;
        ep.tid_max_extra_plus_w = max_ex_w;
        ep.shared_static_size = sz;
        table_.push_back(std::move(ep));
        return static_cast<int>(table_.size()) - 1;
    }

    int add_shared_dyn(int64_t cx, int64_t cy, int64_t cz,
                       int64_t min_ex, int64_t max_ex_w) {
        for (size_t i = 0; i < table_.size(); ++i) {
            auto& ep = table_[i];
            if (ep.kind == EntryPrecondKind::SharedDynamicBound &&
                ep.tid_x_coeff == cx && ep.tid_y_coeff == cy && ep.tid_z_coeff == cz) {
                ep.tid_min_extra = std::min(ep.tid_min_extra, min_ex);
                ep.tid_max_extra_plus_w = std::max(ep.tid_max_extra_plus_w, max_ex_w);
                return static_cast<int>(i);
            }
        }
        EntryPrecondition ep;
        ep.kind = EntryPrecondKind::SharedDynamicBound;
        ep.tid_x_coeff = cx;
        ep.tid_y_coeff = cy;
        ep.tid_z_coeff = cz;
        ep.tid_min_extra = min_ex;
        ep.tid_max_extra_plus_w = max_ex_w;
        table_.push_back(std::move(ep));
        return static_cast<int>(table_.size()) - 1;
    }

    int add_prod_nd(int ptr_pidx,
                    const int factors[KG_MAX_PROD_FACTORS], int fcount,
                    const int le_lhs[2], const int le_rhs[2], int le_cnt,
                    int div_param, uint32_t div_const,
                    int64_t scale, int64_t extra, bool is_write, uint32_t align_div = 1) {
        for (size_t i = 0; i < table_.size(); ++i) {
            auto& ep = table_[i];
            if (ep.kind == EntryPrecondKind::GlobalProdND &&
                ep.ptr_param_index == ptr_pidx &&
                ep.prod_count == fcount &&
                ep.le_count == le_cnt &&
                ep.div_check_param == div_param &&
                ep.div_check_const == div_const &&
                ep.scale_bytes == scale &&
                ep.align_div == align_div) {
                bool same = true;
                for (int k = 0; k < fcount; ++k) if (ep.prod_factors[k] != factors[k]) { same = false; break; }
                for (int k = 0; same && k < le_cnt; ++k) {
                    if (ep.le_lhs_factors[k] != le_lhs[k] || ep.le_rhs_params[k] != le_rhs[k]) same = false;
                }
                if (same) {
                    ep.max_const_offset_plus_width = std::max(ep.max_const_offset_plus_width, extra);
                    if (is_write) ep.is_write = true; else ep.is_read = true;
                    return static_cast<int>(i);
                }
            }
        }
        EntryPrecondition ep;
        ep.kind = EntryPrecondKind::GlobalProdND;
        ep.ptr_param_index = ptr_pidx;
        ep.prod_count = std::min(fcount, KG_MAX_PROD_FACTORS);
        for (int k = 0; k < ep.prod_count; ++k) ep.prod_factors[k] = factors[k];
        ep.le_count = std::min(le_cnt, 2);
        for (int k = 0; k < ep.le_count; ++k) {
            ep.le_lhs_factors[k] = le_lhs[k];
            ep.le_rhs_params[k] = le_rhs[k];
        }
        ep.div_check_param = div_param;
        ep.div_check_const = div_const;
        ep.scale_bytes = scale;
        ep.max_const_offset_plus_width = extra;
        ep.align_div = align_div;
        ep.is_write = is_write;
        ep.is_read = !is_write;
        table_.push_back(std::move(ep));
        return static_cast<int>(table_.size()) - 1;
    }

    int add_grid_block_2d(int ptr_pidx, int stride_pidx,
                          const int64_t row_c[3], const int64_t row_t[3], int64_t row_0,
                          const int64_t col_c[3], const int64_t col_t[3], int64_t col_0,
                          int loop_bound_pidx, int64_t loop_step, bool step_adv_row,
                          int64_t scale, int64_t extra, bool is_write) {
        for (size_t i = 0; i < table_.size(); ++i) {
            auto& ep = table_[i];
            if (ep.kind == EntryPrecondKind::GlobalGridBlock2D &&
                ep.ptr_param_index == ptr_pidx &&
                ep.stride_param_index == stride_pidx &&
                ep.bound_param_index == loop_bound_pidx &&
                ep.gb_loop_step == loop_step &&
                ep.gb_step_advances_row == step_adv_row &&
                ep.gb_row_const == row_0 && ep.gb_col_const == col_0 &&
                ep.scale_bytes == scale) {
                bool same = true;
                for (int a = 0; a < 3; ++a) {
                    if (ep.gb_row_ctaid[a] != row_c[a] || ep.gb_row_tid[a] != row_t[a] ||
                        ep.gb_col_ctaid[a] != col_c[a] || ep.gb_col_tid[a] != col_t[a]) {
                        same = false; break;
                    }
                }
                if (same) {
                    ep.max_const_offset_plus_width = std::max(ep.max_const_offset_plus_width, extra);
                    if (is_write) ep.is_write = true; else ep.is_read = true;
                    return static_cast<int>(i);
                }
            }
        }
        EntryPrecondition ep;
        ep.kind = EntryPrecondKind::GlobalGridBlock2D;
        ep.ptr_param_index = ptr_pidx;
        ep.stride_param_index = stride_pidx;
        if (stride_pidx >= 0 && stride_pidx < static_cast<int>(fn_.params.size())) {
            ep.stride_param_name = fn_.params[stride_pidx].name;
            ep.stride_param_type = fn_.params[stride_pidx].type;
        }
        ep.bound_param_index = loop_bound_pidx;
        if (loop_bound_pidx >= 0 && loop_bound_pidx < static_cast<int>(fn_.params.size())) {
            ep.bound_param_name = fn_.params[loop_bound_pidx].name;
            ep.bound_param_type = fn_.params[loop_bound_pidx].type;
        }
        for (int a = 0; a < 3; ++a) {
            ep.gb_row_ctaid[a] = row_c[a];
            ep.gb_row_tid[a] = row_t[a];
            ep.gb_col_ctaid[a] = col_c[a];
            ep.gb_col_tid[a] = col_t[a];
        }
        ep.gb_row_const = row_0;
        ep.gb_col_const = col_0;
        ep.gb_loop_step = loop_step;
        ep.gb_step_advances_row = step_adv_row;
        ep.scale_bytes = scale;
        ep.max_const_offset_plus_width = extra;
        ep.is_write = is_write;
        ep.is_read = !is_write;
        table_.push_back(std::move(ep));
        return static_cast<int>(table_.size()) - 1;
    }

    int add_loop_finite(int bound_pidx,
                        uint64_t max_loop_bound = 4194304ULL,
                        uint64_t step1 = 1ULL,
                        uint64_t bias1 = 0ULL,
                        bool is_shift1 = false,
                        int bound2_pidx = -1,
                        uint64_t max_loop_bound2 = 0ULL,
                        uint64_t step2 = 1ULL,
                        uint64_t bias2 = 0ULL,
                        bool is_shift2 = false,
                        uint64_t const_work_mult = 1ULL,
                        int gs_axis1 = -1,
                        int gs_axis2 = -1,
                        int bound3_pidx = -1,
                        uint64_t max_loop_bound3 = 0ULL,
                        uint64_t step3 = 1ULL,
                        uint64_t bias3 = 0ULL,
                        bool is_shift3 = false,
                        int gs_axis3 = -1) {
        step1 = std::max<uint64_t>(1ULL, step1);
        step2 = std::max<uint64_t>(1ULL, step2);
        step3 = std::max<uint64_t>(1ULL, step3);
        const_work_mult = std::max<uint64_t>(1ULL, const_work_mult);
        for (size_t i = 0; i < table_.size(); ++i) {
            auto& ep = table_[i];
            if (ep.kind == EntryPrecondKind::LoopFiniteBound &&
                ep.bound_param_index == bound_pidx &&
                ep.bound2_param_index == bound2_pidx &&
                ep.bound3_param_index == bound3_pidx &&
                ep.loop_step1 == step1 && ep.loop_step2 == step2 && ep.loop_step3 == step3 &&
                ep.loop_grid_stride_axis1 == gs_axis1 && ep.loop_grid_stride_axis2 == gs_axis2 &&
                ep.loop_grid_stride_axis3 == gs_axis3 &&
                ep.loop_bias1 == bias1 && ep.loop_bias2 == bias2 && ep.loop_bias3 == bias3 &&
                ep.loop_is_shift1 == is_shift1 && ep.loop_is_shift2 == is_shift2 && ep.loop_is_shift3 == is_shift3) {
                ep.max_loop_bound = std::min(ep.max_loop_bound, max_loop_bound);
                if (bound2_pidx >= 0) {
                    ep.max_loop_bound2 = std::min(ep.max_loop_bound2, max_loop_bound2);
                }
                if (bound3_pidx >= 0) {
                    ep.max_loop_bound3 = std::min(ep.max_loop_bound3, max_loop_bound3);
                }
                ep.loop_const_work_mult = std::max(ep.loop_const_work_mult, const_work_mult);
                return static_cast<int>(i);
            }
        }
        EntryPrecondition ep;
        ep.kind = EntryPrecondKind::LoopFiniteBound;
        ep.bound_param_index = bound_pidx;
        if (bound_pidx >= 0 && bound_pidx < static_cast<int>(fn_.params.size())) {
            ep.bound_param_name = fn_.params[bound_pidx].name;
            ep.bound_param_type = fn_.params[bound_pidx].type;
        }
        ep.max_loop_bound = max_loop_bound;
        ep.bound2_param_index = bound2_pidx;
        if (bound2_pidx >= 0 && bound2_pidx < static_cast<int>(fn_.params.size())) {
            ep.bound2_param_name = fn_.params[bound2_pidx].name;
            ep.bound2_param_type = fn_.params[bound2_pidx].type;
        }
        ep.max_loop_bound2 = max_loop_bound2;
        ep.bound3_param_index = bound3_pidx;
        if (bound3_pidx >= 0 && bound3_pidx < static_cast<int>(fn_.params.size())) {
            ep.bound3_param_name = fn_.params[bound3_pidx].name;
            ep.bound3_param_type = fn_.params[bound3_pidx].type;
        }
        ep.max_loop_bound3 = max_loop_bound3;
        ep.loop_step1 = step1;
        ep.loop_step2 = step2;
        ep.loop_step3 = step3;
        ep.loop_grid_stride_axis1 = gs_axis1;
        ep.loop_grid_stride_axis2 = gs_axis2;
        ep.loop_grid_stride_axis3 = gs_axis3;
        ep.loop_bias1 = bias1;
        ep.loop_bias2 = bias2;
        ep.loop_bias3 = bias3;
        ep.loop_is_shift1 = is_shift1;
        ep.loop_is_shift2 = is_shift2;
        ep.loop_is_shift3 = is_shift3;
        ep.loop_const_work_mult = const_work_mult;
        table_.push_back(std::move(ep));
        return static_cast<int>(table_.size()) - 1;
    }

    int add_no_s32_overflow(const S32UpperBound& u) {
        if (!u.valid || u.is_pure_const()) return -1;
        for (size_t i = 0; i < table_.size(); ++i) {
            if (table_[i].kind == EntryPrecondKind::NoS32Overflow && table_[i].s32_ub == u) {
                return static_cast<int>(i);
            }
        }
        EntryPrecondition ep;
        ep.kind = EntryPrecondKind::NoS32Overflow;
        ep.s32_ub = u;
        table_.push_back(std::move(ep));
        return static_cast<int>(table_.size()) - 1;
    }

private:
    const PtxFunction& fn_;
    std::vector<EntryPrecondition>& table_;
};

// Stage 1: Symbolic affine, tid-affine, 2D-affine, RoPE div/rem, and IV fixed-point propagation
SymbolicPassOutput run_symbolic_propagation_pass(
    const PtxFunction& fn,
    const std::vector<int>& stmt_to_bb,
    const std::unordered_map<std::string, int>& param_name_to_idx,
    const std::unordered_map<std::string, PtxSharedDecl>& shared_map,
    const std::unordered_map<std::string, PtxGlobalDecl>& global_map,
    const std::unordered_map<std::string, PtxConstDecl>& const_map,
    const std::unordered_map<std::string, int>& def_count,
    std::vector<NaturalLoop>& natural_loops,
    std::unordered_map<std::string, SymbolicExpr>& exprs) {

    SymbolicPassOutput out_state;
    init_special_exprs(fn, exprs);

    auto seed_special_axis_maps = [&]() {
        out_state.reg_is_tid_axis = {{"%tid.x", 0}, {"%tid.y", 1}, {"%tid.z", 2}};
        out_state.reg_is_ctaid_axis = {{"%ctaid.x", 0}, {"%ctaid.y", 1}, {"%ctaid.z", 2}};
        out_state.reg_is_ntid_axis = {{"%ntid.x", 0}, {"%ntid.y", 1}, {"%ntid.z", 2}};
        out_state.reg_is_nctaid_axis = {{"%nctaid.x", 0}, {"%nctaid.y", 1}, {"%nctaid.z", 2}};
    };
    seed_special_axis_maps();

    std::unordered_map<std::string, DivRemFact> div_defs;
    std::unordered_map<std::string, DivRemFact> mul_div_defs;
    std::unordered_map<std::string, DivRemFact> rem_defs;
    struct Widen32Entry {
        std::string src;
        int def_bb = -1;
        int def_stmt = -1;
    };
    std::unordered_map<std::string, Widen32Entry> widen32_src;

    std::unordered_map<std::string, std::unordered_set<int>> reg_modified_in_blocks;
    std::unordered_map<std::string, std::unordered_map<int, int>> reg_def_count_in_bb;
    std::unordered_map<std::string, std::pair<int, int>> reg_single_def_loc;
    for (const auto& st : fn.stmts) {
        if (st.kind != PtxStmtKind::Instruction) continue;
        int bb = stmt_to_bb[st.id];
        for (const auto& d : st.defs) {
            reg_modified_in_blocks[d].insert(bb);
            reg_def_count_in_bb[d][bb]++;
            auto dcit = def_count.find(d);
            if (dcit != def_count.end() && dcit->second == 1) {
                reg_single_def_loc[d] = {bb, st.id};
            }
        }
    }
    auto reg_strictly_dom_stmt = [&](const std::string& reg, int use_bb, int use_stmt) -> bool {
        auto it = reg_single_def_loc.find(reg);
        if (it == reg_single_def_loc.end()) return false;
        int dbb = it->second.first;
        int dst = it->second.second;
        if (dbb == use_bb) return dst < use_stmt;
        return fn.dominates(dbb, use_bb);
    };

    // Sound non-empty CFG path reachability (`strictly_reaches[u][v]`): true iff u ->+ v (length >= 1).
    const int n_blocks = static_cast<int>(fn.blocks.size());
    const bool track_cfg_reach = (n_blocks > 0 && n_blocks <= 1024);
    std::vector<std::vector<uint8_t>> strictly_reaches;
    if (track_cfg_reach) {
        strictly_reaches.assign(n_blocks, std::vector<uint8_t>(n_blocks, 0));
        std::vector<int> q;
        q.reserve(n_blocks);
        for (int u = 0; u < n_blocks; ++u) {
            q.clear();
            for (int nxt : fn.blocks[u].succs) {
                if (nxt >= 0 && nxt < n_blocks && !strictly_reaches[u][nxt]) {
                    strictly_reaches[u][nxt] = 1;
                    q.push_back(nxt);
                }
            }
            for (size_t qi = 0; qi < q.size(); ++qi) {
                int cur = q[qi];
                for (int nxt : fn.blocks[cur].succs) {
                    if (nxt >= 0 && nxt < n_blocks && !strictly_reaches[u][nxt]) {
                        strictly_reaches[u][nxt] = 1;
                        q.push_back(nxt);
                    }
                }
            }
        }
    }

    auto can_other_def_reach = [&](const std::string& r, int def_bb, int cur_bb) -> bool {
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
    };

    auto def_cnt = [&](const std::string& r) -> int {
        auto it = def_count.find(r);
        return (it != def_count.end()) ? it->second : 0;
    };

    auto is_reg_loop_mutated_at = [&](const std::string& r, int bb_id) -> bool {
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
    };

    std::unordered_set<std::string> reg_defined_in_any_loop;
    std::unordered_set<std::string> reg_has_self_use_def;
    for (const auto& st : fn.stmts) {
        if (st.kind != PtxStmtKind::Instruction) continue;
        int bb = stmt_to_bb[st.id];
        bool in_cyc = (track_cfg_reach && bb >= 0 && bb < n_blocks && strictly_reaches[bb][bb]);
        if (!in_cyc) {
            for (const auto& lp : natural_loops) {
                if (lp.body_blocks.count(bb)) { in_cyc = true; break; }
            }
        }
        for (const auto& d : st.defs) {
            if (in_cyc) reg_defined_in_any_loop.insert(d);
            for (const auto& u : st.uses) {
                if (u == d) { reg_has_self_use_def.insert(d); break; }
            }
        }
    }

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
    std::unordered_set<std::string> poisoned_prov;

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
    auto make_iv_lin_key = [](int hdr, const std::string& piv, const std::string& base, int64_t bias) -> std::string {
        return std::to_string(hdr) + "|" + piv + "|" + base + "|" + std::to_string(bias);
    };

    std::unordered_map<std::string, std::string> shr31_src;
    std::unordered_map<std::string, std::pair<std::string, int>> sdiv_bias_adj;
    std::unordered_map<std::string, std::pair<std::string, int>> sdiv_ready;

    // W1.3 Soundness: Run exact joint control-dependence + dataflow uniformity fixed point ONCE
    // before symbolic passes so every register def in a non-uniform block or after a racy load
    // is permanently clamped non-uniform across all analysis stages!
    std::unordered_map<std::string, bool> joint_cta_uni;
    std::unordered_map<std::string, bool> joint_warp_uni;
    std::vector<bool> joint_block_cta_uni;
    std::vector<bool> joint_block_warp_uni;
    compute_joint_uniformity(fn, joint_cta_uni, joint_warp_uni, joint_block_cta_uni, joint_block_warp_uni);

    for (int pass = 0; pass < 5; ++pass) {
        std::unordered_map<std::string, ProvKey> pass_prov_seen;
        std::unordered_map<std::string, InLoopIvLinear> in_loop_iv_expr;
        std::unordered_map<std::string, IvRegLoc> iv_linear_to_reg;
        if (pass >= 1) {
            analyze_counted_loops(fn, stmt_to_bb, shared_map, out_state.pred_defs,
                                  out_state.reg_is_tid_axis,
                                  out_state.reg_is_ntid_axis, out_state.reg_is_grid_stride_axis,
                                  exprs, natural_loops,
                                  out_state.iv_facts, out_state.co_evolving_ivs, out_state.loop_ptr_ivs,
                                  out_state.lockstep_2d_facts, out_state.unroll_ptr_facts);
            for (const auto& kv : out_state.iv_facts) {
                auto& e = exprs[kv.first];
                e.is_known_nonneg = kv.second.is_nonneg;
                e.s32_ub = kv.second.s32_ub;
                e.known_align_mult = std::max(e.known_align_mult, kv.second.known_align_mult);
                if (kv.second.prov != RegProvenanceKind::Unknown && !poisoned_prov.count(kv.first)) {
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

        const bool final_snap_pass = (pass == 4);
        std::unordered_map<std::string, SymbolicExpr> converged_exprs;
        if (final_snap_pass) {
            converged_exprs = exprs;
            exprs.clear();
            init_special_exprs(fn, exprs);
            seed_special_axis_maps();
            for (const auto& kv : out_state.iv_facts) {
                auto& e = exprs[kv.first];
                e.is_known_nonneg = kv.second.is_nonneg;
                e.s32_ub = kv.second.s32_ub;
                e.known_align_mult = std::max(e.known_align_mult, kv.second.known_align_mult);
                if (kv.second.prov != RegProvenanceKind::Unknown && !poisoned_prov.count(kv.first)) {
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

        auto is_bb_in_loop_header = [&](int bb_id, int hdr_bb) -> bool {
            if (hdr_bb < 0) return true;
            for (const auto& lp : natural_loops) {
                if (lp.header_block == hdr_bb && lp.body_blocks.count(bb_id)) return true;
            }
            return false;
        };

        int active_cur_bb = -1;
        auto clamp_joint_uni = [&](const std::string& dst, SymbolicExpr& e) {
            if (active_cur_bb >= 0 && active_cur_bb < static_cast<int>(joint_block_cta_uni.size())) {
                if (!joint_block_cta_uni[active_cur_bb]) e.is_cta_uniform = false;
                if (!joint_block_warp_uni[active_cur_bb]) e.is_warp_uniform = false;
            }
            auto cit = joint_cta_uni.find(dst);
            if (cit != joint_cta_uni.end() && !cit->second) e.is_cta_uniform = false;
            auto wit = joint_warp_uni.find(dst);
            if (wit != joint_warp_uni.end() && !wit->second) e.is_warp_uniform = false;
        };
        auto assign_or_merge_def = [&](const std::string& dst, const SymbolicExpr& cur_in, bool is_predicated) {
            SymbolicExpr cur = cur_in;
            clamp_joint_uni(dst, cur);
            const bool unique_reaching_in_snap =
                final_snap_pass && active_cur_bb >= 0 &&
                !is_reg_loop_mutated_at(dst, active_cur_bb) &&
                !can_other_def_reach(dst, active_cur_bb, active_cur_bb);
            if (!is_predicated && (def_cnt(dst) <= 1 || unique_reaching_in_snap) && !poisoned_prov.count(dst)) {
                exprs[dst] = cur;
                return;
            }
            const bool has_iv = (!is_predicated && out_state.iv_facts.count(dst) > 0);
            auto& prev = exprs[dst];
            bool first_seen = (pass_prov_seen.find(dst) == pass_prov_seen.end());
            if (first_seen) {
                prev.is_cta_uniform = cur.is_cta_uniform;
                prev.is_warp_uniform = cur.is_warp_uniform;
            } else {
                prev.is_cta_uniform &= cur.is_cta_uniform;
                prev.is_warp_uniform &= cur.is_warp_uniform;
            }
            clamp_joint_uni(dst, prev);
            // Clear all single-def affine/const/bound properties conservatively on multi-def or predicated def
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
            const bool allow_nonloop_meet =
                !is_predicated && !has_iv && !poisoned_prov.count(dst) &&
                !reg_defined_in_any_loop.count(dst) && !reg_has_self_use_def.count(dst) &&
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
                const auto& ivf = out_state.iv_facts[dst];
                const bool ring_ok = (ivf.ring_loop_header < 0 ||
                                      (active_cur_bb >= 0 && is_bb_in_loop_header(active_cur_bb, ivf.ring_loop_header)));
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
            ProvKey cur_pk{cur.prov, cur.addr_form, cur.param_index, cur.symbol_name};
            if (is_predicated || poisoned_prov.count(dst)) {
                poisoned_prov.insert(dst);
                prev.prov = RegProvenanceKind::Unknown;
                prev.addr_form = AddrSpaceForm::Unknown;
                prev.param_index = -1;
                prev.symbol_name.clear();
                prev.offset_align_mult = 1;
                pass_prov_seen[dst] = ProvKey{};
            } else if (first_seen) {
                pass_prov_seen[dst] = cur_pk;
                prev.prov = cur.prov;
                prev.addr_form = cur.addr_form;
                prev.param_index = cur.param_index;
                prev.symbol_name = cur.symbol_name;
                prev.offset_align_mult = (cur.prov == RegProvenanceKind::ParamPtr) ? cur.offset_align_mult : 1u;
            } else if (pass_prov_seen[dst] != cur_pk) {
                // Only poison once pass >= 1 (pass 0 may observe loop back-edge before init converges)
                if (pass >= 1) {
                    poisoned_prov.insert(dst);
                }
                prev.prov = RegProvenanceKind::Unknown;
                prev.addr_form = AddrSpaceForm::Unknown;
                prev.param_index = -1;
                prev.symbol_name.clear();
                prev.offset_align_mult = 1;
                pass_prov_seen[dst] = ProvKey{};
            } else {
                prev.offset_align_mult = (cur.prov == RegProvenanceKind::ParamPtr)
                                             ? std::min(prev.offset_align_mult, cur.offset_align_mult)
                                             : 1u;
            }
        };

        auto resolve_co_evolving_const_iv = [&](const std::string& r_tok, int64_t scaled_delta,
                                                int bb_id, int sid, SymbolicExpr& dst_e) -> bool {
            std::string tr = trim_ws(r_tok);
            auto cit = out_state.co_evolving_ivs.find(tr);
            if (cit == out_state.co_evolving_ivs.end() || cit->second.is_param_stride) return false;
            const auto& cf = cit->second;
            if (!is_bb_in_loop_header(bb_id, cf.loop_header)) return false;
            if (cf.update_stmt_id >= 0 && stmt_to_bb[cf.update_stmt_id] == bb_id && sid > cf.update_stmt_id) return false;
            if (cf.scale_const <= 0 || (scaled_delta % cf.scale_const != 0)) return false;
            int64_t want_bias = cf.init_const - cf.primary_iv_init + (scaled_delta / cf.scale_const);
            std::string key = make_iv_lin_key(cf.loop_header, cf.primary_iv, cf.base_reg, want_bias);
            auto lit = iv_linear_to_reg.find(key);
            if (lit == iv_linear_to_reg.end()) return false;
            if (lit->second.def_bb != bb_id && !fn.dominates(lit->second.def_bb, bb_id)) return false;
            if (lit->second.def_bb == bb_id && lit->second.def_stmt >= sid) return false;
            dst_e.index_reg = lit->second.reg;
            dst_e.index_scale = cf.scale_const;
            dst_e.byte_offset = 0;
            dst_e.known_align_mult = std::max(dst_e.known_align_mult, low_pow2_factor(cf.scale_const));
            dst_e.uses_32bit_byte_offset = true;
            if (cf.s32_ub.valid) dst_e.s32_ub = cf.s32_ub;
            return true;
        };

        auto resolve_co_evolving_param_iv = [&](const SymbolicExpr& pre_2d, const std::string& co_tok,
                                                int bb_id, int sid, SymbolicExpr& dst_e) -> bool {
            if (!pre_2d.is_2d_index || !pre_2d.col_reg.empty() || pre_2d.stride_param_index < 0) return false;
            std::string tr = trim_ws(co_tok);
            auto cit = out_state.co_evolving_ivs.find(tr);
            if (cit == out_state.co_evolving_ivs.end() || !cit->second.is_param_stride) return false;
            const auto& cf = cit->second;
            if (cf.stride_param != pre_2d.stride_param_index) return false;
            if (!is_bb_in_loop_header(bb_id, cf.loop_header)) return false;
            if (cf.update_stmt_id >= 0 && stmt_to_bb[cf.update_stmt_id] == bb_id && sid > cf.update_stmt_id) return false;
            // Unwrap pre_2d.row_reg through or_const_alias / add_const_alias
            std::string r_base = pre_2d.row_reg;
            int64_t r_bias = pre_2d.row_const_shift;
            auto oit = out_state.or_const_alias.find(r_base);
            if (oit != out_state.or_const_alias.end()) {
                r_base = oit->second.first;
                r_bias += oit->second.second;
            } else {
                auto ait = out_state.add_const_alias.find(r_base);
                if (ait != out_state.add_const_alias.end()) {
                    r_base = ait->second.first;
                    r_bias += ait->second.second;
                }
            }
            if (!cf.base_reg.empty()) return false;
            int64_t want_bias = r_bias + cf.init_const - cf.primary_iv_init;
            std::string key = make_iv_lin_key(cf.loop_header, cf.primary_iv, r_base, want_bias);
            auto lit = iv_linear_to_reg.find(key);
            if (lit == iv_linear_to_reg.end()) return false;
            if (lit->second.def_bb != bb_id && !fn.dominates(lit->second.def_bb, bb_id)) return false;
            if (lit->second.def_bb == bb_id && lit->second.def_stmt >= sid) return false;
            dst_e.is_2d_index = true;
            dst_e.row_reg = lit->second.reg;
            dst_e.stride_param_index = cf.stride_param;
            dst_e.row_const_shift = 0;
            dst_e.uses_32bit_byte_offset = true;
            return true;
        };

        int prev_snap_bb = -1;
        std::unordered_map<std::string, int> snap_last_def_bb;
        std::unordered_map<std::string, int> snap_def_seen_cnt;

        for (const auto& st : fn.stmts) {
            if (st.kind != PtxStmtKind::Instruction) continue;
            const int cur_bb = stmt_to_bb[st.id];
            active_cur_bb = cur_bb;

            if (final_snap_pass && cur_bb != prev_snap_bb) {
                prev_snap_bb = cur_bb;
                for (auto& kv : exprs) {
                    const std::string& r = kv.first;
                    if (!r.empty() && r[0] == '%' &&
                        (r.rfind("%tid.", 0) == 0 || r.rfind("%ntid.", 0) == 0 ||
                         r.rfind("%ctaid.", 0) == 0 || r.rfind("%nctaid.", 0) == 0 ||
                         r == "%laneid")) {
                        continue;
                    }
                    const bool loop_mut = is_reg_loop_mutated_at(r, cur_bb);
                    if (!loop_mut && def_cnt(r) <= 1) {
                        continue;
                    }
                    auto ldit = snap_last_def_bb.find(r);
                    const bool non_dom_def = (ldit != snap_last_def_bb.end() &&
                                              (!fn.dominates(ldit->second, cur_bb) ||
                                               can_other_def_reach(r, ldit->second, cur_bb)));
                    if (loop_mut || non_dom_def) {
                        out_state.reg_is_tid_axis.erase(r);
                        out_state.reg_is_ctaid_axis.erase(r);
                        out_state.reg_is_ntid_axis.erase(r);
                        out_state.reg_is_nctaid_axis.erase(r);
                        out_state.reg_is_grid_stride_axis.erase(r);
                        SymbolicExpr clean_e;
                        auto cit = converged_exprs.find(r);
                        if (cit != converged_exprs.end()) {
                            clean_e.is_cta_uniform = cit->second.is_cta_uniform;
                            clean_e.is_warp_uniform = cit->second.is_warp_uniform;
                            if (!poisoned_prov.count(r)) {
                                clean_e.prov = cit->second.prov;
                                clean_e.addr_form = cit->second.addr_form;
                                clean_e.param_index = cit->second.param_index;
                                clean_e.symbol_name = cit->second.symbol_name;
                                if (cit->second.prov == RegProvenanceKind::ParamPtr) {
                                    clean_e.offset_align_mult = cit->second.offset_align_mult;
                                }
                                if (!loop_mut && cit->second.prov == RegProvenanceKind::Unknown &&
                                    !reg_defined_in_any_loop.count(r) && !reg_has_self_use_def.count(r) &&
                                    !out_state.iv_facts.count(r)) {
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
                        auto ivit = out_state.iv_facts.find(r);
                        if (ivit != out_state.iv_facts.end()) {
                            const bool ring_ok = (ivit->second.ring_loop_header < 0 ||
                                                  is_bb_in_loop_header(cur_bb, ivit->second.ring_loop_header));
                            clean_e.is_known_nonneg = ring_ok ? ivit->second.is_nonneg : false;
                            clean_e.s32_ub = ring_ok ? ivit->second.s32_ub : S32UpperBound{};
                            clean_e.known_align_mult = ivit->second.known_align_mult;
                            if (ivit->second.prov != RegProvenanceKind::Unknown && !poisoned_prov.count(r)) {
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

            if (final_snap_pass && st.mem.kind != PtxMemKind::None) {
                if (!st.mem.base_reg.empty()) {
                    out_state.stmt_base_expr_snap[st.id] = lookup_symbolic_expr(st.mem.base_reg, exprs, shared_map);
                }
                if (st.mem.kind == PtxMemKind::CpAsync && !st.mem.cp_src_reg.empty()) {
                    out_state.stmt_cpsrc_expr_snap[st.id] = lookup_symbolic_expr(st.mem.cp_src_reg, exprs, shared_map);
                }
            }
            if (final_snap_pass) {
                for (const auto& dr : st.defs) {
                    snap_last_def_bb[dr] = cur_bb;
                    snap_def_seen_cnt[dr]++;
                }
            }

            // Soundness: predicated instructions (`@%p op dst, ...`) conditionally leave `dst` unmodified!
            // Never propagate exact symbolic/provenance/setp facts from predicated defs; fall through to conservative meet.
            if (!st.guard_pred.empty()) {
                if (!st.defs.empty()) {
                    bool u_cta = !is_inherently_non_uniform_inst(st);
                    bool u_warp = u_cta;
                    auto gpe = lookup_symbolic_expr(st.guard_pred, exprs, shared_map);
                    u_cta &= gpe.is_cta_uniform;
                    u_warp &= gpe.is_warp_uniform;
                    for (const auto& ur : st.uses) {
                        auto ue = lookup_symbolic_expr(ur, exprs, shared_map);
                        u_cta &= ue.is_cta_uniform;
                        u_warp &= ue.is_warp_uniform;
                    }
                    SymbolicExpr unk;
                    unk.is_cta_uniform = u_cta;
                    unk.is_warp_uniform = u_warp;
                    for (const auto& d : st.defs) {
                        assign_or_merge_def(d, unk, /*is_predicated=*/true);
                    }
                }
                continue;
            }

            // ld.param
            if (st.base_opcode == "ld" && st.mem.space == PtxSpace::Param && !st.defs.empty()) {
                const std::string& dst = st.defs[0];
                SymbolicExpr e;
                e.is_cta_uniform = true;
                e.is_warp_uniform = true;
                auto pit = param_name_to_idx.find(st.mem.base_reg);
                if (pit != param_name_to_idx.end()) {
                    const auto& pp = fn.params[pit->second];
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
                assign_or_merge_def(dst, e, false);
                continue;
            }

            // mov / cvt / cvta
            if ((st.base_opcode == "mov" || st.base_opcode == "cvt" || st.base_opcode == "cvta") &&
                st.operands.size() >= 2 && !st.defs.empty()) {
                const std::string& dst = st.defs[0];
                const std::string& src = st.operands[1];
                std::string tsrc = trim_ws(src);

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
                    SymbolicExpr se = lookup_symbolic_expr(src, exprs, shared_map);
                    SymbolicExpr flt;
                    flt.is_cta_uniform = se.is_cta_uniform;
                    flt.is_warp_uniform = se.is_warp_uniform;
                    assign_or_merge_def(dst, flt, false);
                    continue;
                }

                if (st.base_opcode == "mov" &&
                    (def_cnt(dst) <= 1 || (final_snap_pass && !can_other_def_reach(dst, cur_bb, cur_bb))) &&
                    !is_reg_loop_mutated_at(dst, cur_bb)) {
                    auto tit = out_state.reg_is_tid_axis.find(tsrc);
                    if (tit != out_state.reg_is_tid_axis.end()) out_state.reg_is_tid_axis[dst] = tit->second;
                    auto cit = out_state.reg_is_ctaid_axis.find(tsrc);
                    if (cit != out_state.reg_is_ctaid_axis.end()) out_state.reg_is_ctaid_axis[dst] = cit->second;
                    auto nit = out_state.reg_is_ntid_axis.find(tsrc);
                    if (nit != out_state.reg_is_ntid_axis.end()) out_state.reg_is_ntid_axis[dst] = nit->second;
                    auto gnit = out_state.reg_is_nctaid_axis.find(tsrc);
                    if (gnit != out_state.reg_is_nctaid_axis.end()) out_state.reg_is_nctaid_axis[dst] = gnit->second;
                    auto gsit = out_state.reg_is_grid_stride_axis.find(tsrc);
                    if (gsit != out_state.reg_is_grid_stride_axis.end()) out_state.reg_is_grid_stride_axis[dst] = gsit->second;
                }
                SymbolicExpr se = lookup_symbolic_expr(src, exprs, shared_map);
                if (st.base_opcode == "mov" && is_32bit_narrow_int_op(st) && se.is_const) {
                    int32_t sv32 = static_cast<int32_t>(static_cast<uint32_t>(se.const_val));
                    se.const_val = static_cast<int64_t>(sv32);
                    se.min_val = se.max_val = se.const_val;
                    se.is_known_nonneg = (sv32 >= 0);
                    se.s32_ub = (sv32 >= 0) ? s32_ub_const(static_cast<uint64_t>(sv32)) : S32UpperBound{};
                    se.known_zero_bits = ~static_cast<uint32_t>(sv32);
                }
                if (out_state.iv_facts.count(dst) && out_state.iv_facts[dst].bound_param_index >= 0) {
                    se.iv_bound_param_index = out_state.iv_facts[dst].bound_param_index;
                }
                if (fn.local_symbols.count(tsrc)) {
                    se.prov = RegProvenanceKind::LocalStack;
                    se.addr_form = AddrSpaceForm::StateSpaceSpecific;
                    se.symbol_name = tsrc;
                    se.byte_offset = 0;
                    se.is_exact_const_offset = true;
                    se.is_cta_uniform = false;
                    se.is_warp_uniform = false;
                } else if (global_map.count(tsrc)) {
                    se.prov = RegProvenanceKind::GlobalSymbol;
                    se.addr_form = AddrSpaceForm::Generic;
                    se.symbol_name = tsrc;
                    se.byte_offset = 0;
                    se.is_exact_const_offset = true;
                    se.is_cta_uniform = true;
                    se.is_warp_uniform = true;
                } else if (const_map.count(tsrc)) {
                    se.prov = RegProvenanceKind::ConstAddr;
                    se.addr_form = AddrSpaceForm::StateSpaceSpecific;
                    se.symbol_name = tsrc;
                    se.byte_offset = 0;
                    se.is_exact_const_offset = true;
                    se.is_cta_uniform = true;
                    se.is_warp_uniform = true;
                    se.known_align_mult = const_map.at(tsrc).align;
                }
                if (st.base_opcode == "cvta") {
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
                if (st.base_opcode == "cvt") {
                    int dbits = ptx_type_bits(cvt_dtype);
                    int sbits = ptx_type_bits(cvt_stype);
                    bool has_sat = false;
                    for (const auto& m : st.modifiers) {
                        if (m == "sat") { has_sat = true; break; }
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
                    } else if (dbits == 64 && sbits == 32 && !tsrc.empty() && tsrc[0] == '%' &&
                        def_cnt(dst) <= 1 && def_cnt(tsrc) <= 1 &&
                        reg_strictly_dom_stmt(tsrc, cur_bb, st.id)) {
                        widen32_src[dst] = Widen32Entry{tsrc, cur_bb, st.id};
                    }
                    if (has_sat || (dbits > 0 && dbits < 32 && dbits == sbits)) {
                        // already handled above
                    } else if (dbits > 0 && sbits > 0 && dbits < sbits) {
                        // Sound 32<->64 truncation identity: low 32 bits of sext/zext(r32) == r32,
                        // strictly guarded by SSA dominance across loops so prev-iter values never alias!
                        auto wit = (dbits == 32 && sbits == 64 && def_cnt(dst) <= 1)
                                       ? widen32_src.find(tsrc)
                                       : widen32_src.end();
                        const bool widen_dom_ok =
                            (wit != widen32_src.end() &&
                             def_cnt(wit->second.src) <= 1 &&
                             ((wit->second.def_bb == cur_bb && wit->second.def_stmt < st.id) ||
                              (wit->second.def_bb != cur_bb && fn.dominates(wit->second.def_bb, cur_bb))) &&
                             reg_strictly_dom_stmt(wit->second.src, cur_bb, st.id) &&
                             (!is_reg_loop_mutated_at(wit->second.src, cur_bb) ||
                              wit->second.def_bb == cur_bb));
                        if (widen_dom_ok) {
                            se = lookup_symbolic_expr(wit->second.src, exprs, shared_map);
                            out_state.reg_equiv[dst] = wit->second.src;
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
                    } else {
                        // Soundness: ONLY zero-extension from a STRICTLY NARROWER unsigned type
                        // (e.g. cvt.u64.u32, cvt.s64.u32, cvt.u32.u16) guarantees signed non-negativity,
                        // AND if the source value was NOT already proven in [0, 2^sbits - 1] (e.g. negative
                        // tid.x - 10 zero-extended to +4294967286), zero-extension computes (x mod 2^sbits) != x,
                        // so ALL prior affine/index/param symbolic relations MUST be cleared!
                        if (dbits > sbits && is_ptx_unsigned_type_tok(cvt_stype)) {
                            const uint64_t src_max_u = (sbits >= 64)
                                                           ? ~0ULL
                                                           : ((1ULL << static_cast<unsigned>(sbits)) - 1ULL);
                            bool src_fits_unsigned = false;
                            if (se.is_const) {
                                src_fits_unsigned = true; // exact masked constant computed below
                            } else if (se.has_const_range) {
                                src_fits_unsigned = (se.min_val >= 0 &&
                                                     static_cast<uint64_t>(se.max_val) <= src_max_u);
                            } else if (sbits == 32) {
                                const bool tid_nonneg =
                                    !se.is_tid_affine ||
                                    (se.tid_x_coeff >= 0 && se.tid_y_coeff >= 0 &&
                                     se.tid_z_coeff >= 0 && se.tid_min_extra >= 0);
                                const bool is_u32_param =
                                    (se.bound_param_index >= 0 &&
                                     se.bound_param_index < static_cast<int>(fn.params.size()) &&
                                     fn.params[se.bound_param_index].type == ".u32" &&
                                     !se.is_tid_affine);
                                src_fits_unsigned = ((se.is_known_nonneg || se.s32_ub.valid) && tid_nonneg) ||
                                                    is_u32_param;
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
                                se.is_known_nonneg = true;
                                if (se.is_const) {
                                    se.const_val = static_cast<int64_t>(static_cast<uint64_t>(se.const_val) & src_max_u);
                                    se.has_const_range = true;
                                    se.min_val = se.max_val = se.const_val;
                                    se.s32_ub = (se.const_val <= 0x7FFFFFFFLL)
                                                    ? s32_ub_const(static_cast<uint64_t>(se.const_val))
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
                        } else if (dbits > sbits && !is_ptx_unsigned_type_tok(cvt_stype)) {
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
                                if (se.index_reg.empty() && !tsrc.empty() && tsrc[0] == '%' &&
                                    (se.is_known_nonneg || dbits >= sbits)) {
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
                        } else {
                            if (se.index_reg.empty() && !tsrc.empty() && tsrc[0] == '%' &&
                                (is_ptx_unsigned_type_tok(cvt_stype) || se.is_known_nonneg || dbits >= sbits)) {
                                se.index_reg = tsrc;
                                se.index_scale = 1;
                            }
                        }
                    }
                }
                assign_or_merge_def(dst, se, false);
                continue;
            }

            // rem
            if (st.base_opcode == "rem" && st.operands.size() >= 3 && !st.defs.empty() &&
                !is_float_ptx_op(st) && !is_sub32_int_op(st)) {
                const std::string& dst = st.defs[0];
                SymbolicExpr a = lookup_symbolic_expr(st.operands[1], exprs, shared_map);
                SymbolicExpr b = lookup_symbolic_expr(st.operands[2], exprs, shared_map);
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
                            if (def_cnt(dst) <= 1) {
                                DivRemFact rf;
                                rf.num_reg = trim_ws(st.operands[1]);
                                rf.denom_param = b.bound_param_index;
                                rf.denom_params[0] = b.bound_param_index;
                                rf.denom_count = 1;
                                rem_defs[dst] = rf;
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
                                        used_a[ai] = true; f = true; break;
                                    }
                                }
                                if (!f) { sub_ok = false; break; }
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
                assign_or_merge_def(dst, out, false);
                continue;
            }

            // shl
            if (st.base_opcode == "shl" && st.operands.size() >= 3 && !st.defs.empty() &&
                !is_float_ptx_op(st) && !is_sub32_int_op(st)) {
                const std::string& dst = st.defs[0];
                SymbolicExpr lhs = lookup_symbolic_expr(st.operands[1], exprs, shared_map);
                SymbolicExpr rhs = lookup_symbolic_expr(st.operands[2], exprs, shared_map);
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
                        out.known_zero_bits = (rhs.const_val == 0)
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
                        if (lhs.has_gb_2d) {
                            out.has_gb_2d = true;
                            out.stride_param_index = lhs.stride_param_index;
                            for (int a = 0; a < 3; ++a) {
                                out.gb2_row_ctaid[a] = lhs.gb2_row_ctaid[a];
                                out.gb2_row_tid[a] = lhs.gb2_row_tid[a];
                                out.gb2_col_ctaid[a] = lhs.gb2_col_ctaid[a];
                                out.gb2_col_tid[a] = lhs.gb2_col_tid[a];
                            }
                            out.gb2_row_const = lhs.gb2_row_const;
                            out.gb2_col_const = lhs.gb2_col_const;
                        }
                        if (lhs.ub_factor_count > 0) {
                            out.ub_factor_count = lhs.ub_factor_count;
                            for (int fi = 0; fi < lhs.ub_factor_count; ++fi) out.ub_factors[fi] = lhs.ub_factors[fi];
                            out.ub_le_count = lhs.ub_le_count;
                            for (int li = 0; li < lhs.ub_le_count; ++li) {
                                out.ub_le_lhs[li] = lhs.ub_le_lhs[li];
                                out.ub_le_rhs_param[li] = lhs.ub_le_rhs_param[li];
                            }
                            out.ub_div_param = lhs.ub_div_param;
                            out.ub_div_const = lhs.ub_div_const;
                        }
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
                assign_or_merge_def(dst, out, false);
                continue;
            }

            // shr
            if (st.base_opcode == "shr" && st.operands.size() >= 3 && !st.defs.empty() &&
                !is_float_ptx_op(st) && !is_sub32_int_op(st)) {
                const std::string& dst = st.defs[0];
                SymbolicExpr lhs = lookup_symbolic_expr(st.operands[1], exprs, shared_map);
                SymbolicExpr rhs = lookup_symbolic_expr(st.operands[2], exprs, shared_map);
                SymbolicExpr out;
                out.is_cta_uniform = lhs.is_cta_uniform && rhs.is_cta_uniform;
                out.is_warp_uniform = lhs.is_warp_uniform && rhs.is_warp_uniform;
                const bool is32 = is_32bit_narrow_int_op(st);
                bool is_u = (!st.modifiers.empty() &&
                             (st.modifiers[0] == "u32" || st.modifiers[0] == "u64" ||
                              st.modifiers[0] == "b32" || st.modifiers[0] == "b64"));
                // NVCC signed divide-by-power-of-2 `(P + B) / 2^k` tracker:
                //   t2 = shr.s32 t1, 31; t3 = shr.u32 t2, 32-k; t4 = add.s32 t1, t3; dst = shr.s32 t4, k;
                if (is32 && rhs.is_const && def_cnt(dst) <= 1) {
                    std::string op1_s = trim_ws(st.operands[1]);
                    if (!is_u && rhs.const_val == 31 && !op1_s.empty() && op1_s[0] == '%') {
                        shr31_src[dst] = op1_s;
                    } else if (is_u && rhs.const_val >= 16 && rhs.const_val <= 31) {
                        auto s31 = shr31_src.find(op1_s);
                        if (s31 != shr31_src.end()) {
                            int k = static_cast<int>(32 - rhs.const_val);
                            if (k >= 1 && k <= 16) sdiv_bias_adj[dst] = {s31->second, k};
                        }
                    } else if (!is_u && rhs.const_val >= 1 && rhs.const_val <= 16) {
                        auto sr = sdiv_ready.find(op1_s);
                        if (sr != sdiv_ready.end() && sr->second.second == static_cast<int>(rhs.const_val)) {
                            const std::string& num_r = sr->second.first;
                            int k = sr->second.second;
                            auto ae_num = lookup_symbolic_expr(num_r, exprs, shared_map);
                            if (ae_num.bound_param_index >= 0) {
                                out.cdiv_param_index = ae_num.bound_param_index;
                                out.cdiv_shift = k;
                                out.cdiv_bias = 0;
                            } else {
                                auto ac = out_state.add_const_alias.find(num_r);
                                if (ac != out_state.add_const_alias.end() &&
                                    ac->second.second >= 0 && ac->second.second < (1LL << k)) {
                                    auto bp = lookup_symbolic_expr(ac->second.first, exprs, shared_map);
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
                            auto ac = out_state.add_const_alias.find(op1_s);
                            if (ac != out_state.add_const_alias.end() &&
                                ac->second.second >= 0 && ac->second.second < (1LL << k)) {
                                auto bp = lookup_symbolic_expr(ac->second.first, exprs, shared_map);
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
                assign_or_merge_def(dst, out, false);
                continue;
            }

            // bfe (unsigned bitfield extract: Triton shared memory swizzling!)
            if (st.base_opcode == "bfe" && st.operands.size() >= 4 && !st.defs.empty() && !is_sub32_int_op(st)) {
                const std::string& dst = st.defs[0];
                SymbolicExpr a = lookup_symbolic_expr(st.operands[1], exprs, shared_map);
                SymbolicExpr pos = lookup_symbolic_expr(st.operands[2], exprs, shared_map);
                SymbolicExpr len = lookup_symbolic_expr(st.operands[3], exprs, shared_map);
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
                    if (len.const_val == 0) out.known_align_mult = 4096u;
                    out.known_zero_bits = (len.const_val == 0)
                        ? 0xFFFFFFFFu
                        : ~((1u << static_cast<uint32_t>(len.const_val)) - 1u);
                }
                refine_known_zero_bits_from_range(out);
                assign_or_merge_def(dst, out, false);
                continue;
            }

            // div
            if (st.base_opcode == "div" && st.operands.size() >= 3 && !st.defs.empty() &&
                !is_float_ptx_op(st) && !is_sub32_int_op(st)) {
                const std::string& dst = st.defs[0];
                SymbolicExpr a = lookup_symbolic_expr(st.operands[1], exprs, shared_map);
                SymbolicExpr b = lookup_symbolic_expr(st.operands[2], exprs, shared_map);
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
                                        used[mi] = true; found = true; break;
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
                    if (def_cnt(dst) <= 1) {
                        DivRemFact df;
                        df.num_reg = trim_ws(st.operands[1]);
                        df.denom_param = (d_cnt == 1) ? d_params[0] : -1;
                        df.denom_count = d_cnt;
                        for (int fi = 0; fi < d_cnt; ++fi) df.denom_params[fi] = d_params[fi];
                        div_defs[dst] = df;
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
                            if (!found) { all_found = false; break; }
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
                assign_or_merge_def(dst, out, false);
                continue;
            }

            // mul (integer only; reject float, sub-32-bit, and mul.hi)
            if (st.base_opcode == "mul" && st.operands.size() >= 3 && !st.defs.empty() &&
                !is_float_ptx_op(st) && !is_sub32_int_op(st) && !is_mul_hi_op(st)) {
                const std::string& dst = st.defs[0];
                SymbolicExpr a = lookup_symbolic_expr(st.operands[1], exprs, shared_map);
                SymbolicExpr b = lookup_symbolic_expr(st.operands[2], exprs, shared_map);
                if (a.index_reg.empty() && a.prov == RegProvenanceKind::Unknown) {
                    resolve_co_evolving_const_iv(st.operands[1], 0, cur_bb, st.id, a);
                }
                if (b.index_reg.empty() && b.prov == RegProvenanceKind::Unknown) {
                    resolve_co_evolving_const_iv(st.operands[2], 0, cur_bb, st.id, b);
                }
                auto apply_lockstep_2d_idx = [&](const std::string& r_op, SymbolicExpr& e) {
                    if (e.is_2d_index || e.prov != RegProvenanceKind::Unknown) return;
                    auto lit = out_state.lockstep_2d_facts.find(trim_ws(r_op));
                    if (lit != out_state.lockstep_2d_facts.end() && !lit->second.is_ptr &&
                        is_bb_in_loop_header(cur_bb, lit->second.loop_header)) {
                        e.is_2d_index = true;
                        e.row_reg = lit->second.row_reg;
                        e.col_reg = lit->second.col_reg;
                        e.stride_param_index = lit->second.stride_param_index;
                        e.index_scale = 1;
                        e.byte_offset = 0;
                        auto ivit = out_state.iv_facts.find(lit->second.step_iv_reg);
                        if (ivit != out_state.iv_facts.end() && ivit->second.s32_ub.valid) {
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
                const bool is_wide_s32 = (!st.modifiers.empty() &&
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

                auto scale_by_const = [&](const SymbolicExpr& x, const std::string& x_op, int64_t k) {
                    int64_t base_scale = x.index_scale ? x.index_scale : 1;
                    if (std::abs(base_scale) <= (1LL << 40) / k &&
                        std::abs(x.byte_offset) <= (1LL << 40) / k) {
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
                    if (x.has_gb_2d) {
                        out.has_gb_2d = true;
                        out.stride_param_index = x.stride_param_index;
                        for (int a = 0; a < 3; ++a) {
                            out.gb2_row_ctaid[a] = x.gb2_row_ctaid[a];
                            out.gb2_row_tid[a] = x.gb2_row_tid[a];
                            out.gb2_col_ctaid[a] = x.gb2_col_ctaid[a];
                            out.gb2_col_tid[a] = x.gb2_col_tid[a];
                        }
                        out.gb2_row_const = x.gb2_row_const;
                        out.gb2_col_const = x.gb2_col_const;
                    }
                    if (x.ub_factor_count > 0) {
                        out.ub_factor_count = x.ub_factor_count;
                        for (int fi = 0; fi < x.ub_factor_count; ++fi) out.ub_factors[fi] = x.ub_factors[fi];
                        out.ub_le_count = x.ub_le_count;
                        for (int li = 0; li < x.ub_le_count; ++li) {
                            out.ub_le_lhs[li] = x.ub_le_lhs[li];
                            out.ub_le_rhs_param[li] = x.ub_le_rhs_param[li];
                        }
                        out.ub_div_param = x.ub_div_param;
                        out.ub_div_const = x.ub_div_const;
                    }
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
                };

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
                    scale_by_const(a, st.operands[1], bv);
                } else if (a.is_const && av > 0 && av < (1LL << 30)) {
                    scale_by_const(b, st.operands[2], av);
                } else {
                    if (def_cnt(dst) <= 1) {
                        std::string op1_s = trim_ws(st.operands[1]);
                        std::string op2_s = trim_ws(st.operands[2]);
                        auto nt1 = out_state.reg_is_ntid_axis.find(op1_s);
                        auto gn2 = out_state.reg_is_nctaid_axis.find(op2_s);
                        auto nt2 = out_state.reg_is_ntid_axis.find(op2_s);
                        auto gn1 = out_state.reg_is_nctaid_axis.find(op1_s);
                        if (nt1 != out_state.reg_is_ntid_axis.end() && gn2 != out_state.reg_is_nctaid_axis.end() &&
                            nt1->second == gn2->second) {
                            out_state.reg_is_grid_stride_axis[dst] = nt1->second;
                        } else if (nt2 != out_state.reg_is_ntid_axis.end() && gn1 != out_state.reg_is_nctaid_axis.end() &&
                                   nt2->second == gn1->second) {
                            out_state.reg_is_grid_stride_axis[dst] = nt2->second;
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
                                            used[fj] = true; f = true; break;
                                        }
                                    }
                                    if (!f) return false;
                                }
                                return true;
                            }
                            return false;
                        };
                        auto da = div_defs.find(op1_s);
                        auto db = div_defs.find(op2_s);
                        if (da != div_defs.end() && matches_div_denom(da->second, b)) {
                            mul_div_defs[dst] = da->second;
                        } else if (db != div_defs.end() && matches_div_denom(db->second, a)) {
                            mul_div_defs[dst] = db->second;
                        }
                    }
                    // Generalized N-factor parameter product (`P0 * P1 * ... * Pk`, k <= 5)
                    if (def_cnt(dst) <= 1) {
                        int af[KG_MAX_PROD_FACTORS], bf[KG_MAX_PROD_FACTORS];
                        int ac = 0, bc = 0;
                        if (a.bound_param_index >= 0) { af[0] = a.bound_param_index; ac = 1; }
                        else if (a.prod_count >= 2) { ac = a.prod_count; for (int i = 0; i < ac; ++i) af[i] = a.prod_params[i]; }
                        if (b.bound_param_index >= 0) { bf[0] = b.bound_param_index; bc = 1; }
                        else if (b.prod_count >= 2) { bc = b.prod_count; for (int i = 0; i < bc; ++i) bf[i] = b.prod_params[i]; }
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
                assign_or_merge_def(dst, out, false);
                continue;
            }

            // add / sub (32/64-bit integer only)
            if ((st.base_opcode == "add" || st.base_opcode == "sub") &&
                st.operands.size() >= 3 && !st.defs.empty() && !is_float_ptx_op(st) && !is_sub32_int_op(st)) {
                const std::string& dst = st.defs[0];
                SymbolicExpr a = lookup_symbolic_expr(st.operands[1], exprs, shared_map);
                SymbolicExpr b = lookup_symbolic_expr(st.operands[2], exprs, shared_map);
                if (a.is_const) a.const_val = normalize_const_for_op(a.const_val, st);
                if (b.is_const) b.const_val = normalize_const_for_op(b.const_val, st);
                SymbolicExpr out;
                out.is_cta_uniform = a.is_cta_uniform && b.is_cta_uniform;
                out.is_warp_uniform = a.is_warp_uniform && b.is_warp_uniform;
                out.known_align_mult = std::min(a.known_align_mult, b.known_align_mult);
                out.uses_32bit_byte_offset = a.uses_32bit_byte_offset || b.uses_32bit_byte_offset;
                int64_t sign = (st.base_opcode == "sub") ? -1 : 1;

                const bool is32_add = is_32bit_narrow_int_op(st);
                auto propagate_tid_add = [&](const SymbolicExpr& x, const SymbolicExpr& y, int64_t sgn) {
                    if (x.is_tid_affine && y.is_tid_affine) {
                        int64_t cx = x.tid_x_coeff + sgn * y.tid_x_coeff;
                        int64_t cy = x.tid_y_coeff + sgn * y.tid_y_coeff;
                        int64_t cz = x.tid_z_coeff + sgn * y.tid_z_coeff;
                        int64_t mn = (sgn == 1) ? (x.tid_min_extra + y.tid_min_extra)
                                                : (x.tid_min_extra - y.tid_max_extra);
                        int64_t mx = (sgn == 1) ? (x.tid_max_extra + y.tid_max_extra)
                                                : (x.tid_max_extra - y.tid_min_extra);
                        if (can_propagate_tid_affine(cx, cy, cz, mn, mx, is32_add)) {
                            out.is_tid_affine = true;
                            out.tid_x_coeff = cx;
                            out.tid_y_coeff = cy;
                            out.tid_z_coeff = cz;
                            out.tid_min_extra = mn;
                            out.tid_max_extra = mx;
                        }
                    }
                };

                auto copy_gb2d = [&](SymbolicExpr& dst_e, const SymbolicExpr& src_e) {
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
                };
                auto copy_ub_meta = [&](SymbolicExpr& dst_e, const SymbolicExpr& src_e) {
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
                };

                auto safe_signed_delta = [&](int64_t val, int sgn, int64_t& res) -> bool {
                    if (sgn >= 0) { res = val; return true; }
                    if (val == INT64_MIN) return false;
                    res = -val;
                    return true;
                };
                if (a.prov != RegProvenanceKind::Unknown && b.prov == RegProvenanceKind::Unknown) {
                    out.prov = a.prov;
                    out.addr_form = a.addr_form;
                    out.param_index = a.param_index;
                    out.symbol_name = a.symbol_name;
                    out.offset_align_mult = std::min(a.offset_align_mult, b.known_align_mult);
                    if (b.is_const) {
                        int64_t delta = 0, new_off = 0;
                        if (safe_signed_delta(b.const_val, sign, delta) &&
                            safe_add_i64(a.byte_offset, delta, new_off)) {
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
                            copy_gb2d(out, a);
                            copy_ub_meta(out, a);
                            if (a.sub_tid_axis >= 0 && a.sub_tid_scale > 0) {
                                out.sub_tid_axis = a.sub_tid_axis;
                                out.sub_tid_scale = a.sub_tid_scale;
                                out.sub_tid_src_reg = a.sub_tid_src_reg;
                                out.sub_tid_sub_reg = a.sub_tid_sub_reg;
                                out.sub_tid_bb = a.sub_tid_bb;
                                out.sub_tid_stmt = a.sub_tid_stmt;
                            }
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
                            copy_gb2d(out, b);
                            copy_ub_meta(out, b);
                            if (b.sub_tid_axis >= 0 && b.sub_tid_scale > 0) {
                                out.sub_tid_axis = b.sub_tid_axis;
                                out.sub_tid_scale = b.sub_tid_scale;
                                out.sub_tid_src_reg = b.sub_tid_src_reg;
                                out.sub_tid_sub_reg = b.sub_tid_sub_reg;
                                out.sub_tid_bb = b.sub_tid_bb;
                                out.sub_tid_stmt = b.sub_tid_stmt;
                            }
                            if (b.s32_ub.valid) out.s32_ub = b.s32_ub;
                        }
                    }
                    if (sign == 1 && a.prov == RegProvenanceKind::ParamPtr && !b.is_const &&
                        def_cnt(dst) <= 1 && !st.operands[1].empty() && st.operands[1][0] == '%' &&
                        !st.operands[2].empty() && st.operands[2][0] == '%') {
                        std::string a_r = trim_ws(st.operands[1]);
                        std::string b_r = trim_ws(st.operands[2]);
                        if (def_cnt(b_r) <= 1) {
                            auto sc = out_state.strided_chain.find(a_r);
                            if (sc != out_state.strided_chain.end() && sc->second.stride_reg == b_r) {
                                out_state.strided_chain[dst] = {sc->second.root_reg, b_r, sc->second.step + 1};
                            } else if (def_cnt(a_r) <= 1) {
                                out_state.strided_chain[dst] = {a_r, b_r, 1};
                            }
                        }
                    }
                    propagate_tid_add(a, b, sign);
                    if (b.has_const_range && a.is_exact_const_offset && a.index_reg.empty() && !a.is_2d_index) {
                        int64_t d_lo = 0, d_hi = 0, mn = 0, mx = 0;
                        if (safe_signed_delta(sign == 1 ? b.min_val : b.max_val, sign, d_lo) &&
                            safe_signed_delta(sign == 1 ? b.max_val : b.min_val, sign, d_hi) &&
                            safe_add_i64(a.byte_offset, d_lo, mn) &&
                            safe_add_i64(a.byte_offset, d_hi, mx)) {
                            out.has_const_range = true;
                            out.min_val = mn;
                            out.max_val = mx;
                        }
                    } else if (a.has_const_range && b.is_const) {
                        int64_t delta = 0, mn = 0, mx = 0;
                        if (safe_signed_delta(b.const_val, sign, delta) &&
                            safe_add_i64(a.min_val, delta, mn) &&
                            safe_add_i64(a.max_val, delta, mx)) {
                            out.has_const_range = true;
                            out.min_val = mn;
                            out.max_val = mx;
                        }
                    } else if (a.has_const_range && b.has_const_range) {
                        int64_t d_lo = 0, d_hi = 0, mn = 0, mx = 0;
                        if (safe_signed_delta(sign == 1 ? b.min_val : b.max_val, sign, d_lo) &&
                            safe_signed_delta(sign == 1 ? b.max_val : b.min_val, sign, d_hi) &&
                            safe_add_i64(a.min_val, d_lo, mn) &&
                            safe_add_i64(a.max_val, d_hi, mx)) {
                            out.has_const_range = true;
                            out.min_val = mn;
                            out.max_val = mx;
                        }
                    }
                } else if (sign == 1 && b.prov != RegProvenanceKind::Unknown && a.prov == RegProvenanceKind::Unknown) {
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
                            copy_gb2d(out, b);
                            copy_ub_meta(out, b);
                            if (b.sub_tid_axis >= 0 && b.sub_tid_scale > 0) {
                                out.sub_tid_axis = b.sub_tid_axis;
                                out.sub_tid_scale = b.sub_tid_scale;
                                out.sub_tid_src_reg = b.sub_tid_src_reg;
                                out.sub_tid_sub_reg = b.sub_tid_sub_reg;
                                out.sub_tid_bb = b.sub_tid_bb;
                                out.sub_tid_stmt = b.sub_tid_stmt;
                            }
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
                            copy_gb2d(out, a);
                            copy_ub_meta(out, a);
                            if (a.sub_tid_axis >= 0 && a.sub_tid_scale > 0) {
                                out.sub_tid_axis = a.sub_tid_axis;
                                out.sub_tid_scale = a.sub_tid_scale;
                                out.sub_tid_src_reg = a.sub_tid_src_reg;
                                out.sub_tid_sub_reg = a.sub_tid_sub_reg;
                                out.sub_tid_bb = a.sub_tid_bb;
                                out.sub_tid_stmt = a.sub_tid_stmt;
                            }
                            if (a.s32_ub.valid) out.s32_ub = a.s32_ub;
                        }
                    }
                    propagate_tid_add(b, a, 1);
                    if (a.has_const_range && b.is_exact_const_offset && b.index_reg.empty() && !b.is_2d_index) {
                        int64_t mn = 0, mx = 0;
                        if (safe_add_i64(b.byte_offset, a.min_val, mn) &&
                            safe_add_i64(b.byte_offset, a.max_val, mx)) {
                            out.has_const_range = true;
                            out.min_val = mn;
                            out.max_val = mx;
                        }
                    } else if (b.has_const_range && a.is_const) {
                        int64_t mn = 0, mx = 0;
                        if (safe_add_i64(b.min_val, a.const_val, mn) &&
                            safe_add_i64(b.max_val, a.const_val, mx)) {
                            out.has_const_range = true;
                            out.min_val = mn;
                            out.max_val = mx;
                        }
                    } else if (a.has_const_range && b.has_const_range) {
                        int64_t mn = 0, mx = 0;
                        if (safe_add_i64(a.min_val, b.min_val, mn) &&
                            safe_add_i64(a.max_val, b.max_val, mx)) {
                            out.has_const_range = true;
                            out.min_val = mn;
                            out.max_val = mx;
                        }
                    }
                } else {
                    const bool is32 = is_32bit_narrow_int_op(st);
                    // Soundness: NEVER unconditionally propagate is_known_nonneg across potentially overflowing add!
                    if (sign == 1 && a.s32_ub.valid && b.s32_ub.valid) {
                        out.s32_ub = s32_ub_add(a.s32_ub, b.s32_ub);
                        if (out.s32_ub.is_pure_const()) out.is_known_nonneg = true;
                    }
                    if (def_cnt(dst) <= 1) {
                        std::string op1_s = trim_ws(st.operands[1]);
                        std::string op2_s = trim_ws(st.operands[2]);
                        if (sign == 1 && is32) {
                            auto ba1 = sdiv_bias_adj.find(op1_s);
                            auto ba2 = sdiv_bias_adj.find(op2_s);
                            if (ba2 != sdiv_bias_adj.end() && ba2->second.first == op1_s) {
                                sdiv_ready[dst] = ba2->second;
                            } else if (ba1 != sdiv_bias_adj.end() && ba1->second.first == op2_s) {
                                sdiv_ready[dst] = ba1->second;
                            }
                        }
                        if (sign == -1 && is32 && !op1_s.empty() && op1_s[0] == '%' &&
                            !op2_s.empty() && op2_s[0] == '%') {
                            // 1) Guarded non-negative tid subtraction `tid.{x,y,z} - s` (e.g. HingeLoss `shared_sm[i - s]`)
                            auto tit_ax = out_state.reg_is_tid_axis.find(op1_s);
                            if (tit_ax != out_state.reg_is_tid_axis.end() && def_cnt(op1_s) <= 1) {
                                out.sub_tid_axis = tit_ax->second;
                                out.sub_tid_scale = 1;
                                out.sub_tid_src_reg = op1_s;
                                out.sub_tid_sub_reg = op2_s;
                                out.sub_tid_bb = cur_bb;
                                out.sub_tid_stmt = st.id;
                            }
                            // 2) NVCC exact `(idx / P) * P` computed as `idx - (idx % P)` (e.g. square/1D matmul)
                            auto rmit = rem_defs.find(op2_s);
                            if (rmit != rem_defs.end() && rmit->second.num_reg == op1_s &&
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
                        if (!op1_s.empty() && op1_s[0] == '%' && b.is_const && def_cnt(op1_s) <= 1) {
                            int64_t delta = 0;
                            if (safe_signed_delta(b.const_val, sign, delta) && delta >= -1048576 && delta <= 1048576) {
                                out_state.add_const_alias[dst] = {op1_s, delta};
                            }
                        } else if (sign == 1 && a.is_const && !op2_s.empty() && op2_s[0] == '%' && def_cnt(op2_s) <= 1) {
                            if (a.const_val >= -1048576 && a.const_val <= 1048576) {
                                out_state.add_const_alias[dst] = {op2_s, a.const_val};
                            }
                        }
                    }
                    if (sign == -1 && def_cnt(dst) <= 1) {
                        auto mdit = mul_div_defs.find(trim_ws(st.operands[2]));
                        if (mdit != mul_div_defs.end() && mdit->second.num_reg == trim_ws(st.operands[1])) {
                            auto ne = lookup_symbolic_expr(mdit->second.num_reg, exprs, shared_map);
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
                                        rem_defs[dst] = mdit->second;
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
                                        rem_defs[dst] = mdit->second;
                                    }
                                }
                            }
                        }
                    }
                    propagate_tid_add(a, b, sign);
                    if (def_cnt(dst) <= 1) {
                        std::string op1_s = trim_ws(st.operands[1]);
                        std::string op2_s = trim_ws(st.operands[2]);
                        auto record_iv_lin = [&](const InLoopIvLinear& lin) {
                            in_loop_iv_expr[dst] = lin;
                            std::string lk = make_iv_lin_key(lin.loop_header, lin.primary_iv, lin.base_reg, lin.bias);
                            if (iv_linear_to_reg.find(lk) == iv_linear_to_reg.end()) {
                                iv_linear_to_reg[lk] = {dst, cur_bb, st.id};
                            }
                        };
                        auto it_l1 = in_loop_iv_expr.find(op1_s);
                        auto it_l2 = in_loop_iv_expr.find(op2_s);
                        if (it_l1 != in_loop_iv_expr.end() && b.is_const) {
                            int64_t delta = 0, nb = 0;
                            if (safe_signed_delta(b.const_val, sign, delta) &&
                                safe_add_i64(it_l1->second.bias, delta, nb)) {
                                InLoopIvLinear nl = it_l1->second;
                                nl.bias = nb;
                                record_iv_lin(nl);
                            }
                        } else if (sign == 1 && it_l2 != in_loop_iv_expr.end() && a.is_const) {
                            int64_t nb = 0;
                            if (safe_add_i64(it_l2->second.bias, a.const_val, nb)) {
                                InLoopIvLinear nl = it_l2->second;
                                nl.bias = nb;
                                record_iv_lin(nl);
                            }
                        } else if (sign == 1) {
                            for (const auto& lp : natural_loops) {
                                if (lp.iv_reg.empty() || !lp.body_blocks.count(cur_bb)) continue;
                                if (op1_s == lp.iv_reg && b.is_const) {
                                    record_iv_lin({lp.header_block, lp.iv_reg, "", b.const_val});
                                    break;
                                } else if (op2_s == lp.iv_reg && a.is_const) {
                                    record_iv_lin({lp.header_block, lp.iv_reg, "", a.const_val});
                                    break;
                                } else if (op1_s == lp.iv_reg && !op2_s.empty() && op2_s[0] == '%' &&
                                           !is_reg_loop_mutated_at(op2_s, cur_bb)) {
                                    record_iv_lin({lp.header_block, lp.iv_reg, op2_s, 0});
                                    break;
                                } else if (op2_s == lp.iv_reg && !op1_s.empty() && op1_s[0] == '%' &&
                                           !is_reg_loop_mutated_at(op1_s, cur_bb)) {
                                    record_iv_lin({lp.header_block, lp.iv_reg, op1_s, 0});
                                    break;
                                }
                            }
                        } else if (sign == -1 && b.is_const && b.const_val != INT64_MIN) {
                            for (const auto& lp : natural_loops) {
                                if (lp.iv_reg == op1_s && lp.body_blocks.count(cur_bb)) {
                                    record_iv_lin({lp.header_block, lp.iv_reg, "", -b.const_val});
                                    break;
                                }
                            }
                        }
                        if (b.is_const) {
                            int64_t delta = 0;
                            if (safe_signed_delta(b.const_val, sign, delta)) {
                                resolve_co_evolving_const_iv(op1_s, delta, cur_bb, st.id, out);
                            }
                        } else if (sign == 1 && a.is_const) {
                            resolve_co_evolving_const_iv(op2_s, a.const_val, cur_bb, st.id, out);
                        }
                    }
                    bool resolved_co_2d = false;
                    if (sign == 1 && def_cnt(dst) <= 1) {
                        if (resolve_co_evolving_param_iv(a, st.operands[2], cur_bb, st.id, out) ||
                            resolve_co_evolving_param_iv(b, st.operands[1], cur_bb, st.id, out)) {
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
                        if (safe_signed_delta(b.const_val, sign, delta) &&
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
                            if (safe_signed_delta(o.const_val, static_cast<int>(sgn), delta) &&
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

                assign_or_merge_def(dst, out, false);
                continue;
            }

            // mad (32/64-bit integer only; reject float, sub-32-bit, and mad.hi)
            if (st.base_opcode == "mad" && st.operands.size() >= 4 && !st.defs.empty() &&
                !is_float_ptx_op(st) && !is_sub32_int_op(st) && !is_mul_hi_op(st)) {
                const std::string& dst = st.defs[0];
                SymbolicExpr a = lookup_symbolic_expr(st.operands[1], exprs, shared_map);
                SymbolicExpr b = lookup_symbolic_expr(st.operands[2], exprs, shared_map);
                SymbolicExpr c = lookup_symbolic_expr(st.operands[3], exprs, shared_map);
                const int64_t av = a.is_const ? normalize_const_for_op(a.const_val, st) : 0;
                const int64_t bv = b.is_const ? normalize_const_for_op(b.const_val, st) : 0;
                const bool is32 = is_32bit_narrow_int_op(st);
                SymbolicExpr out;
                out.is_cta_uniform = a.is_cta_uniform && b.is_cta_uniform && c.is_cta_uniform;
                out.is_warp_uniform = a.is_warp_uniform && b.is_warp_uniform && c.is_warp_uniform;
                out.known_align_mult = std::min(
                    std::min<uint32_t>(4096u, a.known_align_mult * b.known_align_mult),
                    c.known_align_mult);
                out.uses_32bit_byte_offset = a.uses_32bit_byte_offset || b.uses_32bit_byte_offset ||
                                             c.uses_32bit_byte_offset ||
                                             (is32 && ((b.is_const && bv > 1) || (a.is_const && av > 1)));

                // Soundness: compute exact s32 upper bound (e.g. ctaid*ntid + tid < gridDim*blockDim!)
                // instead of blindly propagating is_known_nonneg across overflowing mad.lo.s32!
                {
                    std::string op1_s = trim_ws(st.operands[1]);
                    std::string op2_s = trim_ws(st.operands[2]);
                    std::string op3_s = trim_ws(st.operands[3]);
                    auto c1 = out_state.reg_is_ctaid_axis.find(op1_s);
                    auto n2 = out_state.reg_is_ntid_axis.find(op2_s);
                    auto c2 = out_state.reg_is_ctaid_axis.find(op2_s);
                    auto n1 = out_state.reg_is_ntid_axis.find(op1_s);
                    auto t3 = out_state.reg_is_tid_axis.find(op3_s);
                    int matched_ax = -1;
                    if (t3 != out_state.reg_is_tid_axis.end()) {
                        if (c1 != out_state.reg_is_ctaid_axis.end() && n2 != out_state.reg_is_ntid_axis.end() &&
                            c1->second == n2->second && c1->second == t3->second) {
                            matched_ax = c1->second;
                        } else if (c2 != out_state.reg_is_ctaid_axis.end() && n1 != out_state.reg_is_ntid_axis.end() &&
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
                    } else if (a.s32_ub.valid && b.s32_ub.valid && c.s32_ub.valid) {
                        S32UpperBound prod = s32_ub_mul(a.s32_ub, b.s32_ub);
                        if (prod.valid) {
                            out.s32_ub = s32_ub_add(prod, c.s32_ub);
                            if (out.s32_ub.is_pure_const()) out.is_known_nonneg = true;
                        }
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
                        if (can_propagate_tid_affine(cx, cy, cz, mn, mx, is32)) {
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
                    bool ok_gb = (x.gb_const >= 0 && x.gb_const <= 1048576 / k &&
                                  x.gb_const * k <= 1048576 - y_c0);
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
                if (b.is_const && bv > 0 && bv < (1LL << 30)) {
                    propagate_tid_mad(a, bv, c);
                    propagate_gb_mad(a, bv, c);
                } else if (a.is_const && av > 0 && av < (1LL << 30)) {
                    propagate_tid_mad(b, av, c);
                    propagate_gb_mad(b, av, c);
                }

                if (c.prov != RegProvenanceKind::Unknown) {
                    out.prov = c.prov;
                    out.addr_form = c.addr_form;
                    out.param_index = c.param_index;
                    out.symbol_name = c.symbol_name;
                    out.offset_align_mult = std::min(
                        c.offset_align_mult,
                        std::min<uint32_t>(4096u, a.known_align_mult * b.known_align_mult));
                    const bool c_exact_base = c.is_exact_const_offset && !c.is_2d_index && c.index_reg.empty();
                    if (c_exact_base && b.is_const && bv > 0 && bv < (1LL << 30)) {
                        int64_t base_scale = a.index_scale ? a.index_scale : 1;
                        int64_t new_boff = 0;
                        if (std::abs(base_scale) <= (1LL << 40) / bv &&
                            std::abs(a.byte_offset) <= (1LL << 40) / bv &&
                            safe_add_i64(c.byte_offset, a.byte_offset * bv, new_boff)) {
                            out.index_reg = a.index_reg.empty() ? trim_ws(st.operands[1]) : a.index_reg;
                            out.index_scale = base_scale * bv;
                            out.byte_offset = new_boff;
                        }
                        if (a.is_2d_index) {
                            out.is_2d_index = true;
                            out.row_reg = a.row_reg;
                            out.col_reg = a.col_reg;
                            out.stride_param_index = a.stride_param_index;
                            out.row_const_shift = a.row_const_shift;
                        }
                        if (a.has_gb_2d) {
                            out.has_gb_2d = true;
                            out.stride_param_index = a.stride_param_index;
                            for (int ax = 0; ax < 3; ++ax) {
                                out.gb2_row_ctaid[ax] = a.gb2_row_ctaid[ax];
                                out.gb2_row_tid[ax] = a.gb2_row_tid[ax];
                                out.gb2_col_ctaid[ax] = a.gb2_col_ctaid[ax];
                                out.gb2_col_tid[ax] = a.gb2_col_tid[ax];
                            }
                            out.gb2_row_const = a.gb2_row_const;
                            out.gb2_col_const = a.gb2_col_const;
                        }
                        if (a.ub_factor_count > 0) {
                            out.ub_factor_count = a.ub_factor_count;
                            for (int fi = 0; fi < a.ub_factor_count; ++fi) out.ub_factors[fi] = a.ub_factors[fi];
                            out.ub_le_count = a.ub_le_count;
                            for (int li = 0; li < a.ub_le_count; ++li) {
                                out.ub_le_lhs[li] = a.ub_le_lhs[li];
                                out.ub_le_rhs_param[li] = a.ub_le_rhs_param[li];
                            }
                            out.ub_div_param = a.ub_div_param;
                            out.ub_div_const = a.ub_div_const;
                        }
                        if (a.s32_ub.valid) out.s32_ub = a.s32_ub;
                        int64_t rmin = 0, rmax = 0;
                        if (a.has_const_range && a.min_val >= 0 && a.max_val <= (0x7FFFFFFFLL / bv) &&
                            safe_add_i64(c.byte_offset, a.min_val * bv, rmin) &&
                            safe_add_i64(c.byte_offset, a.max_val * bv, rmax)) {
                            out.has_const_range = true;
                            out.min_val = rmin;
                            out.max_val = rmax;
                        }
                    } else if (c_exact_base && a.is_const && av > 0 && av < (1LL << 30)) {
                        int64_t base_scale = b.index_scale ? b.index_scale : 1;
                        int64_t new_boff = 0;
                        if (std::abs(base_scale) <= (1LL << 40) / av &&
                            std::abs(b.byte_offset) <= (1LL << 40) / av &&
                            safe_add_i64(c.byte_offset, b.byte_offset * av, new_boff)) {
                            out.index_reg = b.index_reg.empty() ? trim_ws(st.operands[2]) : b.index_reg;
                            out.index_scale = base_scale * av;
                            out.byte_offset = new_boff;
                        }
                        if (b.is_2d_index) {
                            out.is_2d_index = true;
                            out.row_reg = b.row_reg;
                            out.col_reg = b.col_reg;
                            out.stride_param_index = b.stride_param_index;
                            out.row_const_shift = b.row_const_shift;
                        }
                        if (b.has_gb_2d) {
                            out.has_gb_2d = true;
                            out.stride_param_index = b.stride_param_index;
                            for (int ax = 0; ax < 3; ++ax) {
                                out.gb2_row_ctaid[ax] = b.gb2_row_ctaid[ax];
                                out.gb2_row_tid[ax] = b.gb2_row_tid[ax];
                                out.gb2_col_ctaid[ax] = b.gb2_col_ctaid[ax];
                                out.gb2_col_tid[ax] = b.gb2_col_tid[ax];
                            }
                            out.gb2_row_const = b.gb2_row_const;
                            out.gb2_col_const = b.gb2_col_const;
                        }
                        if (b.ub_factor_count > 0) {
                            out.ub_factor_count = b.ub_factor_count;
                            for (int fi = 0; fi < b.ub_factor_count; ++fi) out.ub_factors[fi] = b.ub_factors[fi];
                            out.ub_le_count = b.ub_le_count;
                            for (int li = 0; li < b.ub_le_count; ++li) {
                                out.ub_le_lhs[li] = b.ub_le_lhs[li];
                                out.ub_le_rhs_param[li] = b.ub_le_rhs_param[li];
                            }
                            out.ub_div_param = b.ub_div_param;
                            out.ub_div_const = b.ub_div_const;
                        }
                        if (b.s32_ub.valid) out.s32_ub = b.s32_ub;
                        int64_t rmin = 0, rmax = 0;
                        if (b.has_const_range && b.min_val >= 0 && b.max_val <= (0x7FFFFFFFLL / av) &&
                            safe_add_i64(c.byte_offset, b.min_val * av, rmin) &&
                            safe_add_i64(c.byte_offset, b.max_val * av, rmax)) {
                            out.has_const_range = true;
                            out.min_val = rmin;
                            out.max_val = rmax;
                        }
                    }
                } else {
                    {
                        std::string op1 = trim_ws(st.operands[1]);
                        std::string op2 = trim_ws(st.operands[2]);
                        std::string op3 = trim_ws(st.operands[3]);
                        auto rit = rem_defs.find(op3);
                        if (rit != rem_defs.end()) {
                            int P = rit->second.denom_param;
                            auto q2 = div_defs.find(op2);
                            auto q1 = div_defs.find(op1);
                            bool rope_hit = (a.doubled_param_index == P && q2 != div_defs.end() &&
                                             q2->second.denom_param == P && q2->second.num_reg == rit->second.num_reg) ||
                                            (b.doubled_param_index == P && q1 != div_defs.end() &&
                                             q1->second.denom_param == P && q1->second.num_reg == rit->second.num_reg);
                            if (rope_hit) {
                                auto ne = lookup_symbolic_expr(rit->second.num_reg, exprs, shared_map);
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
                    if (b.bound_param_index >= 0) {
                        out.is_2d_index = true;
                        out.row_reg = trim_ws(st.operands[1]);
                        out.stride_param_index = b.bound_param_index;
                        out.col_reg = trim_ws(st.operands[3]);
                        out.uses_32bit_byte_offset = false;
                        try_set_mad_gb2d(a, b.bound_param_index, c);
                    } else if (a.bound_param_index >= 0) {
                        out.is_2d_index = true;
                        out.row_reg = trim_ws(st.operands[2]);
                        out.stride_param_index = a.bound_param_index;
                        out.col_reg = trim_ws(st.operands[3]);
                        out.uses_32bit_byte_offset = false;
                        try_set_mad_gb2d(b, a.bound_param_index, c);
                    }
                    if (a.has_const_range && b.has_const_range && c.has_const_range &&
                        a.min_val >= 0 && b.min_val >= 0 && c.min_val >= 0) {
                        int64_t max_lim = is32 ? 0x7FFFFFFFLL : (INT64_MAX / 2);
                        if ((b.max_val == 0 || a.max_val <= max_lim / b.max_val) &&
                            c.max_val <= max_lim - a.max_val * b.max_val) {
                            out.has_const_range = true;
                            out.min_val = a.min_val * b.min_val + c.min_val;
                            out.max_val = a.max_val * b.max_val + c.max_val;
                            out.is_known_nonneg = true;
                            if (out.max_val <= 0x7FFFFFFFLL) {
                                out.s32_ub = s32_ub_const(static_cast<uint64_t>(out.max_val));
                            }
                        }
                    }
                }

                refine_known_zero_bits_from_range(out);
                assign_or_merge_def(dst, out, false);
                continue;
            }

            // Bitwise integer ops: and / or / xor (32/64-bit only)
            if ((st.base_opcode == "and" || st.base_opcode == "or" || st.base_opcode == "xor") &&
                st.operands.size() >= 3 && !st.defs.empty() &&
                !is_sub32_int_op(st) &&
                (st.modifiers.empty() || st.modifiers[0] != "pred")) {
                const std::string& dst = st.defs[0];
                SymbolicExpr a = lookup_symbolic_expr(st.operands[1], exprs, shared_map);
                SymbolicExpr b = lookup_symbolic_expr(st.operands[2], exprs, shared_map);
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
                    if (def_cnt(dst) <= 1) {
                        std::string op1_s = trim_ws(st.operands[1]);
                        std::string op2_s = trim_ws(st.operands[2]);
                        if (b.is_const && b.const_val > 0 && b.const_val <= 1048576 &&
                            !op1_s.empty() && op1_s[0] == '%' && def_cnt(op1_s) <= 1 &&
                            is_disjoint_or_const(a, b.const_val)) {
                            out_state.or_const_alias[dst] = {op1_s, b.const_val};
                            if (a.s32_ub.valid) out.s32_ub = s32_ub_add(a.s32_ub, s32_ub_const(static_cast<uint64_t>(b.const_val)));
                        } else if (a.is_const && a.const_val > 0 && a.const_val <= 1048576 &&
                                   !op2_s.empty() && op2_s[0] == '%' && def_cnt(op2_s) <= 1 &&
                                   is_disjoint_or_const(b, a.const_val)) {
                            out_state.or_const_alias[dst] = {op2_s, a.const_val};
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
                }
                refine_known_zero_bits_from_range(out);
                assign_or_merge_def(dst, out, false);
                continue;
            }

            // selp: propagate uniformity, const range, and cp.async zero-guarded src-size predicate chains
            if (st.base_opcode == "selp" && st.operands.size() >= 4 && !st.defs.empty() &&
                !is_float_ptx_op(st) && !is_sub32_int_op(st)) {
                const std::string& dst = st.defs[0];
                SymbolicExpr a = lookup_symbolic_expr(st.operands[1], exprs, shared_map);
                SymbolicExpr b = lookup_symbolic_expr(st.operands[2], exprs, shared_map);
                std::string p_tok = trim_ws(st.operands[3]);
                bool p_neg = false;
                if (!p_tok.empty() && p_tok[0] == '!') {
                    p_neg = true;
                    p_tok = trim_ws(p_tok.substr(1));
                }
                SymbolicExpr pe = lookup_symbolic_expr(p_tok, exprs, shared_map);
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
                if (def_cnt(dst) <= 1 && !p_tok.empty() && p_tok[0] == '%') {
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
                            out_state.selp_cp_guards[dst] = std::move(sg);
                        } else {
                            auto sit = out_state.selp_cp_guards.find(val_s);
                            if (sit != out_state.selp_cp_guards.end() && sit->second.preds.size() < 8) {
                                SelpZeroGuard sg = sit->second;
                                sg.preds.push_back({p_tok, want_true});
                                out_state.selp_cp_guards[dst] = std::move(sg);
                            }
                        }
                    };
                    try_selp_zero(a, op1_s, b, !p_neg);
                    try_selp_zero(b, op2_s, a, p_neg);
                }
                assign_or_merge_def(dst, out, !st.guard_pred.empty());
                continue;
            }

            // and.pred / or.pred
            if ((st.base_opcode == "and" || st.base_opcode == "or") &&
                st.operands.size() >= 3 && !st.defs.empty() &&
                !st.modifiers.empty() && st.modifiers[0] == "pred") {
                const std::string& p = st.defs[0];
                std::string p1 = trim_ws(st.operands[1]);
                std::string p2 = trim_ws(st.operands[2]);
                if (def_cnt(p) <= 1) {
                    if (st.base_opcode == "and") out_state.pred_and_defs[p] = {p1, p2};
                    else out_state.pred_or_defs[p] = {p1, p2};
                }
                std::string p1_clean = (!p1.empty() && p1[0] == '!') ? trim_ws(p1.substr(1)) : p1;
                std::string p2_clean = (!p2.empty() && p2[0] == '!') ? trim_ws(p2.substr(1)) : p2;
                SymbolicExpr e1 = lookup_symbolic_expr(p1_clean, exprs, shared_map);
                SymbolicExpr e2 = lookup_symbolic_expr(p2_clean, exprs, shared_map);
                SymbolicExpr out;
                out.is_cta_uniform = e1.is_cta_uniform && e2.is_cta_uniform;
                out.is_warp_uniform = e1.is_warp_uniform && e2.is_warp_uniform;
                assign_or_merge_def(p, out, false);
                continue;
            }

            // setp (Soundness: handle 4-operand boolean combiners `.and`/`.or`/`.xor` & reject float setp from integer guards!)
            if (st.base_opcode == "setp" && st.operands.size() >= 3 && !st.defs.empty()) {
                const std::string& p = st.defs[0];
                SymbolicExpr lhs = lookup_symbolic_expr(st.operands[1], exprs, shared_map);
                SymbolicExpr rhs = lookup_symbolic_expr(st.operands[2], exprs, shared_map);
                SymbolicExpr out;
                out.is_cta_uniform = lhs.is_cta_uniform && rhs.is_cta_uniform;
                out.is_warp_uniform = lhs.is_warp_uniform && rhs.is_warp_uniform;
                bool has_bool_combiner = (st.operands.size() >= 4);
                if (has_bool_combiner) {
                    std::string p3 = trim_ws(st.operands[3]);
                    if (!p3.empty() && p3[0] == '!') p3 = trim_ws(p3.substr(1));
                    SymbolicExpr c3 = lookup_symbolic_expr(p3, exprs, shared_map);
                    out.is_cta_uniform &= c3.is_cta_uniform;
                    out.is_warp_uniform &= c3.is_warp_uniform;
                }
                for (const auto& d : st.defs) {
                    assign_or_merge_def(d, out, false);
                }
                if (!has_bool_combiner && !is_float_ptx_op(st) && !is_sub32_int_op(st) &&
                    def_cnt(p) <= 1 && !st.modifiers.empty()) {
                    SetpFact f;
                    f.cmp = st.modifiers[0];
                    for (const auto& m : st.modifiers) {
                        if (m == "u32" || m == "u64" || m == "u16" || m == "u8") f.is_unsigned = true;
                    }
                    f.lhs = trim_ws(st.operands[1]);
                    f.rhs = trim_ws(st.operands[2]);
                    f.def_bb = cur_bb;
                    f.def_stmt = st.id;
                    if (final_snap_pass) {
                        auto lt = out_state.reg_is_tid_axis.find(f.lhs);
                        if (lt != out_state.reg_is_tid_axis.end()) f.lhs_tid_axis = lt->second;
                        auto rt = out_state.reg_is_tid_axis.find(f.rhs);
                        if (rt != out_state.reg_is_tid_axis.end()) f.rhs_tid_axis = rt->second;
                    }
                    out_state.pred_defs[p] = f;
                }
                continue;
            }

            // Generic uniformity propagation (conservative invalidation on multi-def & thread-varying ops)
            if (!st.defs.empty()) {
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
                    auto ue = lookup_symbolic_expr(ur, exprs, shared_map);
                    u_cta &= ue.is_cta_uniform;
                    u_warp &= ue.is_warp_uniform;
                }
                SymbolicExpr e;
                e.is_cta_uniform = u_cta;
                e.is_warp_uniform = u_warp;
                for (const auto& d : st.defs) {
                    assign_or_merge_def(d, e, false);
                }
            }
        }
    }

    // Soundness (W1.3): clamp every register's uniformity to the sound joint control-dependence +
    // dataflow fixed point so no back-edge or multi-block divergence can stay spuriously uniform!
    for (auto& kv : exprs) {
        auto jcit = joint_cta_uni.find(kv.first);
        if (jcit != joint_cta_uni.end() && !jcit->second) kv.second.is_cta_uniform = false;
        auto jwit = joint_warp_uni.find(kv.first);
        if (jwit != joint_warp_uni.end() && !jwit->second) kv.second.is_warp_uniform = false;
        if (kv.second.is_cta_uniform && !kv.second.is_warp_uniform) kv.second.is_cta_uniform = false;
    }

    analyze_counted_loops(fn, stmt_to_bb, shared_map, out_state.pred_defs,
                          out_state.reg_is_tid_axis,
                          out_state.reg_is_ntid_axis, out_state.reg_is_grid_stride_axis,
                          exprs, natural_loops,
                          out_state.iv_facts, out_state.co_evolving_ivs, out_state.loop_ptr_ivs,
                          out_state.lockstep_2d_facts, out_state.unroll_ptr_facts);
    out_state.div_defs = std::move(div_defs);
    return out_state;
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

FunctionAnalysisResult analyze_ptx_function(
    const PtxModule& mod,
    const PtxFunction& fn,
    const AnalysisConfig& cfg) {

    FunctionAnalysisResult res;
    res.func_name = fn.name;

    std::unordered_map<std::string, int> param_name_to_idx;
    for (const auto& p : fn.params) param_name_to_idx[p.name] = p.index;

    std::unordered_map<std::string, PtxSharedDecl> shared_map;
    for (const auto& sd : mod.module_shared_decls) shared_map[sd.name] = sd;
    for (const auto& sd : fn.local_shared_decls) shared_map[sd.name] = sd;

    std::unordered_map<std::string, PtxGlobalDecl> global_map;
    for (const auto& gd : mod.module_global_decls) {
        if (!gd.is_extern && gd.byte_size > 0) global_map[gd.name] = gd;
    }

    std::unordered_map<std::string, PtxConstDecl> const_map;
    for (const auto& cd : mod.module_const_decls) {
        if (!cd.is_extern && cd.byte_size > 0) const_map[cd.name] = cd;
    }
    for (const auto& cd : fn.local_const_decls) {
        if (!cd.is_extern && cd.byte_size > 0) const_map[cd.name] = cd;
    }

    std::unordered_map<std::string, PtxLocalDecl> local_map;
    for (const auto& ld : fn.local_decls) {
        local_map[ld.name] = ld;
    }

    auto natural_loops = detect_natural_loops(fn);
    std::vector<int> stmt_to_bb(fn.stmts.size(), 0);
    for (const auto& bb : fn.blocks) {
        for (int s = bb.start_stmt; s < bb.end_stmt; ++s) stmt_to_bb[s] = bb.id;
    }

    std::unordered_map<std::string, int> def_count;
    std::unordered_map<std::string, std::unordered_set<int>> reg_def_bbs;
    std::unordered_map<std::string, std::unordered_map<int, std::vector<int>>> reg_def_stmts_in_bb;
    std::unordered_map<std::string, std::pair<int, int>> single_def_loc;
    for (const auto& st : fn.stmts) {
        if (st.kind != PtxStmtKind::Instruction) continue;
        int bb_id = stmt_to_bb[st.id];
        for (const auto& d : st.defs) {
            def_count[d]++;
            reg_def_bbs[d].insert(bb_id);
            reg_def_stmts_in_bb[d][bb_id].push_back(st.id);
            single_def_loc[d] = {bb_id, st.id};
        }
    }

    // Sound SSA single-def dominance query (W1): `def_count <= 1` alone is UNSOUND inside loops where
    // a register is used before its sole definition in the same basic block!
    auto reg_dom_stmt = [&](const std::string& r, int use_bb, int use_stmt_id) -> bool {
        if (r.empty() || r[0] != '%') return true;
        auto dcit = def_count.find(r);
        if (dcit == def_count.end() || dcit->second == 0) return true;
        if (dcit->second > 1) return false;
        auto loc = single_def_loc.find(r);
        if (loc == single_def_loc.end()) return false;
        int dbb = loc->second.first;
        int dstmt = loc->second.second;
        return (dbb == use_bb) ? (dstmt < use_stmt_id) : fn.dominates(dbb, use_bb);
    };

    // Stage 1: Symbolic propagation
    auto& exprs = res.reg_exprs;
    SymbolicPassOutput sym = run_symbolic_propagation_pass(
        fn, stmt_to_bb, param_name_to_idx, shared_map, global_map, const_map, def_count, natural_loops, exprs);

    // Sound def-kill query: returns true iff NO definition of `reg` can execute on ANY CFG path
    // from `(origin_bb, origin_stmt)` to `(dst_bb, dst_stmt)` without re-executing `origin_stmt`.
    // Prevents loop-IV "modify-before-use" guards from bypassing `after_iv_step`!
    const int n_cfg_blocks = static_cast<int>(fn.blocks.size());
    auto has_def_in_range = [&](const std::string& r, int bb_id, int lo_stmt, int hi_stmt) -> bool {
        auto it = reg_def_stmts_in_bb.find(r);
        if (it == reg_def_stmts_in_bb.end()) return false;
        auto bit = it->second.find(bb_id);
        if (bit == it->second.end()) return false;
        for (int sid : bit->second) {
            if (sid >= lo_stmt && sid < hi_stmt) return true;
        }
        return false;
    };
    auto is_reg_unmodified_since = [&](const std::string& r, int origin_bb, int origin_stmt,
                                       int dst_bb, int dst_stmt,
                                       const std::unordered_set<int>* ignore_blocks = nullptr) -> bool {
        if (r.empty() || r[0] != '%') return true;
        auto dit = reg_def_bbs.find(r);
        if (dit == reg_def_bbs.end() || dit->second.empty()) return true;
        if (origin_bb < 0 || origin_bb >= n_cfg_blocks || dst_bb < 0 || dst_bb >= n_cfg_blocks) return false;

        if (origin_bb == dst_bb && origin_stmt < dst_stmt) {
            return !has_def_in_range(r, origin_bb, origin_stmt + 1, dst_stmt);
        }
        // Check defs after origin_stmt in origin_bb
        if (has_def_in_range(r, origin_bb, origin_stmt + 1, fn.blocks[origin_bb].end_stmt)) return false;
        // Check defs before dst_stmt in dst_bb
        if (has_def_in_range(r, dst_bb, fn.blocks[dst_bb].start_stmt, dst_stmt)) return false;

        // Forward BFS from origin_bb's successors without re-entering origin_bb (or ignored loop blocks)
        std::vector<uint8_t> fwd(n_cfg_blocks, 0);
        std::vector<int> q;
        for (int nxt : fn.blocks[origin_bb].succs) {
            if (nxt != origin_bb && (!ignore_blocks || !ignore_blocks->count(nxt) || nxt == dst_bb) && !fwd[nxt]) {
                fwd[nxt] = 1;
                q.push_back(nxt);
            }
        }
        for (size_t qi = 0; qi < q.size(); ++qi) {
            int cur = q[qi];
            if (ignore_blocks && ignore_blocks->count(cur) && cur == dst_bb) continue;
            for (int nxt : fn.blocks[cur].succs) {
                if (nxt != origin_bb && (!ignore_blocks || !ignore_blocks->count(nxt) || nxt == dst_bb) && !fwd[nxt]) {
                    fwd[nxt] = 1;
                    q.push_back(nxt);
                }
            }
        }
        if (!fwd[dst_bb]) {
            // Unreachable from origin_bb without passing through origin_bb (shouldn't happen for dominating guard)
            return false;
        }
        // Backward BFS from dst_bb's predecessors without crossing origin_bb
        std::vector<uint8_t> bwd(n_cfg_blocks, 0);
        q.clear();
        for (int p : fn.blocks[dst_bb].preds) {
            if (p != origin_bb && (!ignore_blocks || !ignore_blocks->count(p)) && !bwd[p]) {
                bwd[p] = 1;
                q.push_back(p);
            }
        }
        for (size_t qi = 0; qi < q.size(); ++qi) {
            int cur = q[qi];
            for (int p : fn.blocks[cur].preds) {
                if (p != origin_bb && (!ignore_blocks || !ignore_blocks->count(p)) && !bwd[p]) {
                    bwd[p] = 1;
                    q.push_back(p);
                }
            }
        }
        for (int def_bb : dit->second) {
            if (ignore_blocks && ignore_blocks->count(def_bb)) continue;
            if (def_bb == origin_bb) continue;
            if (def_bb == dst_bb) {
                // If dst_bb lies on a cycle not passing through origin_bb, a def AFTER dst_stmt in dst_bb
                // loops back to dst_stmt without re-checking origin_stmt!
                if (bwd[dst_bb] && has_def_in_range(r, dst_bb, dst_stmt, fn.blocks[dst_bb].end_stmt)) {
                    return false;
                }
                continue;
            }
            if (fwd[def_bb] && bwd[def_bb]) return false;
        }
        return true;
    };

    auto guard_valid_at = [&](const DominatedGuard& g, int bb_id, int stmt_idx) -> bool {
        if (g.origin_bb < 0 || g.origin_stmt < 0) return false;
        if (!g.index_reg.empty() && !is_reg_unmodified_since(g.index_reg, g.origin_bb, g.origin_stmt, bb_id, stmt_idx)) {
            return false;
        }
        if (!g.bound_reg.empty() && !is_reg_unmodified_since(g.bound_reg, g.origin_bb, g.origin_stmt, bb_id, stmt_idx)) {
            return false;
        }
        return true;
    };

    // Stage 2: Path-sensitive dominator guards (with Boolean conjunction / De Morgan expansion)
    std::unordered_map<int, std::vector<DominatedGuard>> block_guards;

    auto extract_lt_guard_single = [&](const std::string& pred, bool pred_true_means_safe,
                                       DominatedGuard& out_g) -> bool {
        auto it = sym.pred_defs.find(pred);
        if (it == sym.pred_defs.end()) return false;
        const auto& f = it->second;
        out_g.origin_bb = f.def_bb;
        out_g.origin_stmt = f.def_stmt;

        // First check signed lower-bound >= 0 guards (e.g. !(idx < 0), idx >= 0, idx > 0 -> lb = 1)
        // Plus unsigned `ne 0` / `!(eq 0)` -> `>= 1` for pre-header `if (N == 0) goto exit;`!
        if (f.is_unsigned) {
            int64_t cval = 1;
            std::string pos_reg;
            if (pred_true_means_safe && f.cmp == "ne") {
                if (parse_ptx_int64(f.rhs, cval) && cval == 0) pos_reg = f.lhs;
                else if (parse_ptx_int64(f.lhs, cval) && cval == 0) pos_reg = f.rhs;
            } else if (!pred_true_means_safe && f.cmp == "eq") {
                if (parse_ptx_int64(f.rhs, cval) && cval == 0) pos_reg = f.lhs;
                else if (parse_ptx_int64(f.lhs, cval) && cval == 0) pos_reg = f.rhs;
            } else if (pred_true_means_safe && (f.cmp == "gt" || f.cmp == "hi") &&
                       parse_ptx_int64(f.rhs, cval) && cval >= 0 && cval < 0x7FFFFFFFLL) {
                pos_reg = f.lhs;
                out_g.min_lower_bound = cval + 1;
            } else if (!pred_true_means_safe && (f.cmp == "le" || f.cmp == "ls") &&
                       parse_ptx_int64(f.rhs, cval) && cval >= 0 && cval < 0x7FFFFFFFLL) {
                pos_reg = f.lhs;
                out_g.min_lower_bound = cval + 1;
            }
            if (!pos_reg.empty() && pos_reg[0] == '%' && def_count[pos_reg] <= 1) {
                out_g.index_reg = pos_reg;
                out_g.is_nonneg_lower_bound = true;
                out_g.is_unsigned_nonzero_only = true;
                if (out_g.min_lower_bound <= 0) out_g.min_lower_bound = 1;
                out_g.requires_nonneg = false;
                return true;
            }
        }
        if (!f.is_unsigned) {
            int64_t cval = 0;
            int64_t lb_val = -1;
            std::string nonneg_reg;
            if (pred_true_means_safe) {
                if ((f.cmp == "ge" || f.cmp == "hs") && parse_ptx_int64(f.rhs, cval) && cval >= 0) { nonneg_reg = f.lhs; lb_val = cval; }
                else if ((f.cmp == "gt" || f.cmp == "hi") && parse_ptx_int64(f.rhs, cval) && cval >= -1) { nonneg_reg = f.lhs; lb_val = cval + 1; }
                else if ((f.cmp == "le" || f.cmp == "ls") && parse_ptx_int64(f.lhs, cval) && cval >= 0) { nonneg_reg = f.rhs; lb_val = cval; }
                else if ((f.cmp == "lt" || f.cmp == "lo") && parse_ptx_int64(f.lhs, cval) && cval >= -1) { nonneg_reg = f.rhs; lb_val = cval + 1; }
            } else {
                if ((f.cmp == "lt" || f.cmp == "lo") && parse_ptx_int64(f.rhs, cval) && cval >= 0) { nonneg_reg = f.lhs; lb_val = cval; }
                else if ((f.cmp == "le" || f.cmp == "ls") && parse_ptx_int64(f.rhs, cval) && cval >= -1) { nonneg_reg = f.lhs; lb_val = cval + 1; }
                else if ((f.cmp == "gt" || f.cmp == "hi") && parse_ptx_int64(f.lhs, cval) && cval >= 0) { nonneg_reg = f.rhs; lb_val = cval; }
                else if ((f.cmp == "ge" || f.cmp == "hs") && parse_ptx_int64(f.lhs, cval) && cval >= -1) { nonneg_reg = f.rhs; lb_val = cval + 1; }
            }
            if (!nonneg_reg.empty() && nonneg_reg[0] == '%' && lb_val >= 0 &&
                (def_count[nonneg_reg] <= 1 || sym.iv_facts.count(nonneg_reg))) {
                out_g.index_reg = nonneg_reg;
                out_g.is_nonneg_lower_bound = true;
                out_g.min_lower_bound = lb_val;
                out_g.requires_nonneg = false;
                return true;
            }
        }

        bool valid = false;
        bool strict = true;
        std::string idx_r, bnd_r;

        if (pred_true_means_safe) {
            if (f.cmp == "lt" || f.cmp == "lo") { idx_r = f.lhs; bnd_r = f.rhs; strict = true; valid = true; }
            else if (f.cmp == "le" || f.cmp == "ls") { idx_r = f.lhs; bnd_r = f.rhs; strict = false; valid = true; }
            else if (f.cmp == "gt" || f.cmp == "hi") { idx_r = f.rhs; bnd_r = f.lhs; strict = true; valid = true; }
            else if (f.cmp == "ge" || f.cmp == "hs") { idx_r = f.rhs; bnd_r = f.lhs; strict = false; valid = true; }
            else if (f.cmp == "eq") {
                int64_t tmp_c = 0;
                if (parse_ptx_int64(f.rhs, tmp_c) && tmp_c >= 0 && tmp_c <= 0x7FFFFFFFLL) { idx_r = f.lhs; bnd_r = f.rhs; strict = false; valid = true; }
                else if (parse_ptx_int64(f.lhs, tmp_c) && tmp_c >= 0 && tmp_c <= 0x7FFFFFFFLL) { idx_r = f.rhs; bnd_r = f.lhs; strict = false; valid = true; }
            }
        } else {
            if (f.cmp == "ge" || f.cmp == "hs") { idx_r = f.lhs; bnd_r = f.rhs; strict = true; valid = true; }
            else if (f.cmp == "gt" || f.cmp == "hi") { idx_r = f.lhs; bnd_r = f.rhs; strict = false; valid = true; }
            else if (f.cmp == "le" || f.cmp == "ls") { idx_r = f.rhs; bnd_r = f.lhs; strict = true; valid = true; }
            else if (f.cmp == "lt" || f.cmp == "lo") { idx_r = f.rhs; bnd_r = f.lhs; strict = false; valid = true; }
        }
        if (!valid) return false;

        const int idx_tid_ax = (idx_r == f.lhs) ? f.lhs_tid_axis : ((idx_r == f.rhs) ? f.rhs_tid_axis : -1);
        // Canonicalize bit-identical 32-bit truncation aliases (e.g. cvt.u32.u64(cvt.s64.s32(r)) == r)
        if (def_count[idx_r] <= 1) {
            auto eqit = sym.reg_equiv.find(idx_r);
            if (eqit != sym.reg_equiv.end() && def_count[eqit->second] <= 1) {
                idx_r = eqit->second;
            }
        }
        const bool single_or_iv = (def_count[idx_r] <= 1 || sym.iv_facts.count(idx_r) > 0);
        if (!single_or_iv && idx_tid_ax < 0) return false;

        auto ie = exprs.find(idx_r);
        if (ie == exprs.end() && idx_tid_ax < 0) return false;
        const bool need_nonneg_guard = (idx_tid_ax >= 0) ? false : (!f.is_unsigned && !(ie != exprs.end() && ie->second.is_known_nonneg));

        if (single_or_iv) {
            auto be = exprs.find(bnd_r);
            if (be != exprs.end() && be->second.bound_param_index >= 0) {
                out_g.index_reg = idx_r;
                out_g.bound_reg = bnd_r;
                out_g.bound_param_index = be->second.bound_param_index;
                out_g.bound_param_delta = 0;
                out_g.tid_axis = idx_tid_ax;
                out_g.strict_lt = strict;
                out_g.requires_nonneg = need_nonneg_guard;
                return true;
            }
            if (be != exprs.end() && be->second.prod_count >= 2 && strict) {
                out_g.index_reg = idx_r;
                out_g.bound_reg = bnd_r;
                out_g.bound_param_index = be->second.prod_params[0];
                out_g.bound_prod_count = be->second.prod_count;
                for (int fi = 0; fi < be->second.prod_count && fi < KG_MAX_PROD_FACTORS; ++fi) {
                    out_g.bound_prod_params[fi] = be->second.prod_params[fi];
                }
                out_g.bound_param_delta = 0;
                out_g.tid_axis = idx_tid_ax;
                out_g.strict_lt = true;
                out_g.requires_nonneg = need_nonneg_guard;
                return true;
            }
            // Stencil / halo bound pattern: `idx < N - k` (signed compare only so N=0 cannot wrap unsigned!)
            if (!f.is_unsigned) {
                auto ait = sym.add_const_alias.find(bnd_r);
                if (ait != sym.add_const_alias.end() && ait->second.second <= 0) {
                    auto bpe = exprs.find(ait->second.first);
                    if (bpe != exprs.end() && bpe->second.bound_param_index >= 0) {
                        out_g.index_reg = idx_r;
                        out_g.bound_reg = bnd_r;
                        out_g.bound_param_index = bpe->second.bound_param_index;
                        out_g.bound_param_delta = ait->second.second;
                        out_g.tid_axis = idx_tid_ax;
                        out_g.strict_lt = strict;
                        out_g.requires_nonneg = need_nonneg_guard;
                        return true;
                    }
                }
            }
        }
        int64_t cb = 0;
        if (parse_ptx_int64(bnd_r, cb) && cb <= 0x7FFFFFFFLL && (strict ? (cb > 0) : (cb >= 0))) {
            out_g.index_reg = single_or_iv ? idx_r : std::string();
            out_g.tid_axis = idx_tid_ax;
            out_g.has_const_bound = true;
            out_g.const_bound = cb;
            out_g.strict_lt = strict;
            out_g.requires_nonneg = need_nonneg_guard;
            return true;
        }
        // Reg <= tid.{x,y,z} guard (e.g. HingeLoss `if (tid.x >= s)` -> `s <= tid.x`)
        if (single_or_iv && !bnd_r.empty() && bnd_r[0] == '%' &&
            sym.reg_is_tid_axis.count(bnd_r) > 0 && def_count[bnd_r] <= 1 &&
            (f.is_unsigned || (ie != exprs.end() && ie->second.is_known_nonneg))) {
            out_g.index_reg = idx_r;
            out_g.bound_reg = bnd_r;
            out_g.strict_lt = strict;
            out_g.is_reg_le_reg = true;
            out_g.requires_nonneg = !f.is_unsigned;
            return true;
        }
        return false;
    };

    std::function<void(const std::string&, bool, std::vector<DominatedGuard>&, int)> collect_guards;
    collect_guards = [&](const std::string& raw_pred, bool pred_true_means_safe,
                         std::vector<DominatedGuard>& out, int depth) {
        if (depth > 4) return;
        std::string pred = trim_ws(raw_pred);
        if (!pred.empty() && pred[0] == '!') {
            pred = trim_ws(pred.substr(1));
            pred_true_means_safe = !pred_true_means_safe;
        }
        DominatedGuard g;
        if (extract_lt_guard_single(pred, pred_true_means_safe, g)) {
            out.push_back(g);
            return;
        }
        if (pred_true_means_safe) {
            auto ait = sym.pred_and_defs.find(pred);
            if (ait != sym.pred_and_defs.end()) {
                collect_guards(ait->second.first, true, out, depth + 1);
                collect_guards(ait->second.second, true, out, depth + 1);
            }
        } else {
            auto oit = sym.pred_or_defs.find(pred);
            if (oit != sym.pred_or_defs.end()) {
                collect_guards(oit->second.first, false, out, depth + 1);
                collect_guards(oit->second.second, false, out, depth + 1);
            }
        }
    };

    for (const auto& bb : fn.blocks) {
        if (bb.succs.size() != 2) continue;
        int br_idx = -1;
        for (int i = bb.end_stmt - 1; i >= bb.start_stmt; --i) {
            if (fn.stmts[i].kind == PtxStmtKind::Instruction && fn.stmts[i].is_branch) {
                br_idx = i;
                break;
            }
        }
        if (br_idx < 0) continue;
        const auto& br = fn.stmts[br_idx];
        if (br.guard_pred.empty()) continue;

        auto tit = fn.label_to_block.find(br.branch_target);
        if (tit == fn.label_to_block.end()) continue;
        int taken_bb = tit->second;
        int fallthrough_bb = bb.id + 1;
        if (fallthrough_bb >= static_cast<int>(fn.blocks.size())) continue;

        if (fn.blocks[taken_bb].preds.size() == 1) {
            std::vector<DominatedGuard> gs;
            collect_guards(br.guard_pred, !br.guard_negated, gs, 0);
            for (const auto& g : gs) {
                for (const auto& other : fn.blocks) {
                    if (fn.dominates(taken_bb, other.id)) block_guards[other.id].push_back(g);
                }
            }
        }
        if (fn.blocks[fallthrough_bb].preds.size() == 1) {
            std::vector<DominatedGuard> gs;
            collect_guards(br.guard_pred, br.guard_negated, gs, 0);
            for (const auto& g : gs) {
                for (const auto& other : fn.blocks) {
                    if (fn.dominates(fallthrough_bb, other.id)) block_guards[other.id].push_back(g);
                }
            }
        }
    }

    // Soundness (bottom-tested do-while loops): ONLY grant loop IV upper bound for SACE
    // if a dominating pre-header guard proves `init < bound_param` BEFORE loop entry (iteration 0)!
    for (auto& lp : natural_loops) {
        if (lp.iv_param_upper < 0 || lp.header_block < 0) continue;
        auto git = block_guards.find(lp.header_block);
        if (git == block_guards.end()) continue;
        int hdr_start = fn.blocks[lp.header_block].start_stmt;
        for (const auto& g : git->second) {
            if (g.origin_bb < 0 || g.origin_stmt < 0 || lp.body_blocks.count(g.origin_bb)) continue;
            if (!g.is_nonneg_lower_bound &&
                g.bound_param_index == lp.iv_param_upper &&
                g.strict_lt && g.bound_param_delta <= 0 &&
                (g.index_reg == lp.iv_reg || (!lp.iv_init_src.empty() && g.index_reg == lp.iv_init_src))) {
                if (is_reg_unmodified_since(g.index_reg, g.origin_bb, g.origin_stmt,
                                            lp.header_block, hdr_start, &lp.body_blocks) &&
                    (g.bound_reg.empty() ||
                     is_reg_unmodified_since(g.bound_reg, g.origin_bb, g.origin_stmt,
                                             lp.header_block, hdr_start, &lp.body_blocks))) {
                    lp.has_entry_bound_guard = true;
                    break;
                }
            }
            if (lp.iv_init_is_const && g.is_nonneg_lower_bound &&
                !lp.iv_bound_reg.empty() && g.min_lower_bound >= lp.iv_init + 1) {
                bool same_bound = (g.index_reg == lp.iv_bound_reg);
                bool via_param_reload = false;
                if (!same_bound && lp.iv_param_upper >= 0 &&
                    def_count[g.index_reg] <= 1 && def_count[lp.iv_bound_reg] <= 1) {
                    auto ge = exprs.find(g.index_reg);
                    auto be = exprs.find(lp.iv_bound_reg);
                    if (ge != exprs.end() && be != exprs.end() &&
                        ge->second.bound_param_index == lp.iv_param_upper &&
                        be->second.bound_param_index == lp.iv_param_upper) {
                        same_bound = true;
                        via_param_reload = true;
                    }
                }
                if (same_bound) {
                    // Unsigned `N != 0` / `N > c` is ONLY sound as a signed lower bound for the
                    // host-verified non-negative bound parameter (where Global1D enforces 0 <= N <= INT32_MAX).
                    bool bound_ok = !g.is_unsigned_nonzero_only;
                    if (!bound_ok) {
                        auto bnd_it = exprs.find(lp.iv_bound_reg);
                        bound_ok = (bnd_it != exprs.end() && bnd_it->second.bound_param_index == lp.iv_param_upper);
                    }
                    if (bound_ok &&
                        (via_param_reload ||
                         is_reg_unmodified_since(lp.iv_bound_reg, g.origin_bb, g.origin_stmt,
                                                 lp.header_block, hdr_start, &lp.body_blocks))) {
                        lp.has_entry_bound_guard = true;
                        break;
                    }
                }
            }
        }
    }

    // Stage 3: Memory Access Classification, SACE & Coalescing
    PreconditionTableBuilder preconds(fn, res.entry_preconditions);

    auto get_min_lower_bound = [&](const std::string& reg, int bb_id, int stmt_idx,
                                   const std::vector<DominatedGuard>& inst_guards) -> int64_t {
        int64_t best = -1;
        auto ie = exprs.find(reg);
        if (ie != exprs.end()) {
            if (ie->second.has_const_range && ie->second.min_val >= 0) {
                best = std::max(best, ie->second.min_val);
            } else if (ie->second.is_known_nonneg) {
                best = std::max<int64_t>(best, 0);
            }
        }
        for (const auto& g : inst_guards) {
            if (g.is_nonneg_lower_bound && !g.is_unsigned_nonzero_only &&
                g.index_reg == reg && guard_valid_at(g, bb_id, stmt_idx)) {
                best = std::max(best, g.min_lower_bound);
            }
        }
        auto git = block_guards.find(bb_id);
        if (git != block_guards.end()) {
            for (const auto& g : git->second) {
                if (g.is_nonneg_lower_bound && !g.is_unsigned_nonzero_only &&
                    g.index_reg == reg && guard_valid_at(g, bb_id, stmt_idx)) {
                    best = std::max(best, g.min_lower_bound);
                }
            }
        }
        return best;
    };

    auto try_prove_nonneg = [&](const std::string& reg, int bb_id, int stmt_idx,
                                const std::vector<DominatedGuard>& inst_guards,
                                std::vector<S32UpperBound>& needed_ubs) -> bool {
        if (get_min_lower_bound(reg, bb_id, stmt_idx, inst_guards) >= 0) {
            // Still propagate any divisor req_pos_params if attached to reg's s32_ub!
            auto ie = exprs.find(reg);
            if (ie != exprs.end() && ie->second.s32_ub.valid && ie->second.s32_ub.req_pos_count > 0) {
                needed_ubs.push_back(ie->second.s32_ub);
            }
            return true;
        }
        auto ie = exprs.find(reg);
        if (ie != exprs.end() && ie->second.s32_ub.valid) {
            needed_ubs.push_back(ie->second.s32_ub);
            return true;
        }
        return false;
    };

    auto find_param_upper_bound = [&](const std::string& reg, int bb_id, int stmt_idx,
                                      const std::vector<DominatedGuard>& inst_guards,
                                      bool& out_strict, int64_t& out_delta,
                                      std::vector<S32UpperBound>& needed_ubs,
                                      int* out_prod_factors = nullptr,
                                      int* out_prod_count = nullptr) -> int {
        out_strict = true;
        out_delta = 0;
        if (out_prod_count) *out_prod_count = 0;
        int best_p = -1;
        bool best_strict = true;
        int64_t best_delta = 1; // prefer tighter (more negative) delta, e.g. idx < N - 1 over idx < N!
        std::vector<S32UpperBound> best_ubs;
        auto consider_guards = [&](const std::vector<DominatedGuard>& gs) {
            for (const auto& g : gs) {
                if (!g.is_nonneg_lower_bound && g.index_reg == reg &&
                    g.bound_param_index >= 0 && g.bound_prod_count < 2 &&
                    guard_valid_at(g, bb_id, stmt_idx)) {
                    std::vector<S32UpperBound> cand_ubs;
                    if (g.requires_nonneg && !try_prove_nonneg(reg, bb_id, stmt_idx, inst_guards, cand_ubs)) {
                        continue;
                    }
                    auto ie = exprs.find(reg);
                    if (ie != exprs.end() && ie->second.s32_ub.valid && ie->second.s32_ub.req_pos_count > 0) {
                        cand_ubs.push_back(ie->second.s32_ub);
                    }
                    if (best_p < 0 || g.bound_param_delta < best_delta ||
                        (g.bound_param_delta == best_delta && g.strict_lt && !best_strict)) {
                        best_p = g.bound_param_index;
                        best_strict = g.strict_lt;
                        best_delta = g.bound_param_delta;
                        best_ubs = std::move(cand_ubs);
                    }
                }
            }
        };
        consider_guards(inst_guards);
        auto git = block_guards.find(bb_id);
        if (git != block_guards.end()) consider_guards(git->second);
        if (best_p >= 0) {
            out_strict = best_strict;
            out_delta = best_delta;
            needed_ubs.insert(needed_ubs.end(), best_ubs.begin(), best_ubs.end());
            return best_p;
        }
        auto it = exprs.find(reg);
        if (it != exprs.end() && it->second.iv_bound_param_index >= 0 && reg_dom_stmt(reg, bb_id, stmt_idx)) {
            std::vector<S32UpperBound> cand_ubs;
            if (try_prove_nonneg(reg, bb_id, stmt_idx, inst_guards, cand_ubs)) {
                out_strict = true;
                out_delta = 0;
                needed_ubs.insert(needed_ubs.end(), cand_ubs.begin(), cand_ubs.end());
                return it->second.iv_bound_param_index;
            }
        }
        // Sound N-factor Quotient Cancellation Theorem (supports single-step AND chained `div_defs`):
        // If `reg == num / prod(S)` and `0 <= num < prod(M)` with multiset `S ⊂ M`, all `d in S` > 0,
        // and `prod(M) <= INT32_MAX`, then `0 <= reg < prod(M \ S)`!
        if (sym.div_defs.count(reg) && reg_dom_stmt(reg, bb_id, stmt_idx)) {
            int acc_denoms[KG_MAX_PROD_FACTORS];
            int acc_cnt = 0;
            std::string cur_r = reg;
            for (int hop = 0; hop < 4; ++hop) {
                auto dit = sym.div_defs.find(cur_r);
                if (dit == sym.div_defs.end() || !reg_dom_stmt(cur_r, bb_id, stmt_idx)) break;
                const auto& df = dit->second;
                if (df.denom_count <= 0 || acc_cnt + df.denom_count >= KG_MAX_PROD_FACTORS) break;
                for (int fi = 0; fi < df.denom_count; ++fi) {
                    acc_denoms[acc_cnt++] = df.denom_params[fi];
                }
                cur_r = df.num_reg;

                auto try_cancel_multiset = [&](const int m_fac[KG_MAX_PROD_FACTORS], int m_cnt,
                                               int rem_out[KG_MAX_PROD_FACTORS], int& rem_cnt) -> bool {
                    if (m_cnt <= acc_cnt) return false;
                    bool used[KG_MAX_PROD_FACTORS] = {false, false, false, false, false};
                    for (int di = 0; di < acc_cnt; ++di) {
                        bool found = false;
                        for (int mi = 0; mi < m_cnt; ++mi) {
                            if (!used[mi] && m_fac[mi] == acc_denoms[di] && m_fac[mi] >= 0) {
                                used[mi] = true; found = true; break;
                            }
                        }
                        if (!found) return false;
                    }
                    rem_cnt = 0;
                    for (int mi = 0; mi < m_cnt; ++mi) {
                        if (!used[mi]) {
                            if (m_fac[mi] < 0) return false;
                            rem_out[rem_cnt++] = m_fac[mi];
                        }
                    }
                    return rem_cnt >= 1;
                };

                auto try_div_guards = [&](const std::vector<DominatedGuard>& gs) -> int {
                    for (const auto& g : gs) {
                        if (g.is_nonneg_lower_bound || g.index_reg != cur_r ||
                            g.bound_prod_count <= acc_cnt || !g.strict_lt || g.bound_param_delta != 0) {
                            continue;
                        }
                        if (!guard_valid_at(g, bb_id, stmt_idx)) continue;
                        int rem_f[KG_MAX_PROD_FACTORS];
                        int rem_c = 0;
                        if (!try_cancel_multiset(g.bound_prod_params, g.bound_prod_count, rem_f, rem_c)) continue;
                        if (rem_c >= 2 && (!out_prod_factors || !out_prod_count)) continue;
                        std::vector<S32UpperBound> cand_ubs;
                        if (g.requires_nonneg && !try_prove_nonneg(cur_r, bb_id, stmt_idx, inst_guards, cand_ubs)) {
                            continue;
                        }
                        S32UpperBound prod_ub;
                        prod_ub.valid = true;
                        prod_ub.prod_count = g.bound_prod_count;
                        for (int mi = 0; mi < g.bound_prod_count; ++mi) prod_ub.prod_factors[mi] = g.bound_prod_params[mi];
                        bool ok_rp = true;
                        for (int di = 0; di < acc_cnt && ok_rp; ++di) ok_rp = prod_ub.add_req_pos(acc_denoms[di]);
                        if (!ok_rp) continue;
                        cand_ubs.push_back(prod_ub);
                        out_strict = true;
                        out_delta = 0;
                        if (rem_c >= 2) {
                            for (int ri = 0; ri < rem_c; ++ri) out_prod_factors[ri] = rem_f[ri];
                            *out_prod_count = rem_c;
                        }
                        needed_ubs.insert(needed_ubs.end(), cand_ubs.begin(), cand_ubs.end());
                        return rem_f[0];
                    }
                    return -1;
                };
                int qp = try_div_guards(inst_guards);
                if (qp < 0 && git != block_guards.end()) qp = try_div_guards(git->second);
                if (qp >= 0) return qp;

                // Also cancel against `cur_r`'s intrinsic `ub_factors` (e.g. `(idx % (C*H*W)) / (H*W) < C`)
                auto ce_it = exprs.find(cur_r);
                if (ce_it != exprs.end() && ce_it->second.ub_factor_count > acc_cnt && reg_dom_stmt(cur_r, bb_id, stmt_idx)) {
                    int rem_f[KG_MAX_PROD_FACTORS];
                    int rem_c = 0;
                    if (try_cancel_multiset(ce_it->second.ub_factors, ce_it->second.ub_factor_count, rem_f, rem_c) &&
                        (rem_c == 1 || (out_prod_factors && out_prod_count))) {
                        std::vector<S32UpperBound> cand_ubs;
                        if (try_prove_nonneg(cur_r, bb_id, stmt_idx, inst_guards, cand_ubs)) {
                            S32UpperBound prod_ub;
                            prod_ub.valid = true;
                            prod_ub.prod_count = ce_it->second.ub_factor_count;
                            for (int mi = 0; mi < ce_it->second.ub_factor_count; ++mi) {
                                prod_ub.prod_factors[mi] = ce_it->second.ub_factors[mi];
                            }
                            bool ok_rp = true;
                            for (int di = 0; di < acc_cnt && ok_rp; ++di) ok_rp = prod_ub.add_req_pos(acc_denoms[di]);
                            if (ok_rp) {
                                cand_ubs.push_back(prod_ub);
                                out_strict = true;
                                out_delta = 0;
                                if (rem_c >= 2) {
                                    for (int ri = 0; ri < rem_c; ++ri) out_prod_factors[ri] = rem_f[ri];
                                    *out_prod_count = rem_c;
                                }
                                needed_ubs.insert(needed_ubs.end(), cand_ubs.begin(), cand_ubs.end());
                                return rem_f[0];
                            }
                        }
                    }
                }
            }
        }
        // Compound-product guard (`reg < P0 * ... * P_{k-1}`, k in 2..5) when caller supports Rect2D / ProdND
        if (out_prod_factors && out_prod_count) {
            auto try_prod_guards = [&](const std::vector<DominatedGuard>& gs) -> int {
                for (const auto& g : gs) {
                    if (g.is_nonneg_lower_bound || g.index_reg != reg ||
                        g.bound_prod_count < 2 || !g.strict_lt || g.bound_param_delta != 0) {
                        continue;
                    }
                    if (!guard_valid_at(g, bb_id, stmt_idx)) continue;
                    std::vector<S32UpperBound> cand_ubs;
                    if (g.requires_nonneg && !try_prove_nonneg(reg, bb_id, stmt_idx, inst_guards, cand_ubs)) {
                        continue;
                    }
                    out_strict = true;
                    out_delta = 0;
                    for (int fi = 0; fi < g.bound_prod_count; ++fi) out_prod_factors[fi] = g.bound_prod_params[fi];
                    *out_prod_count = g.bound_prod_count;
                    needed_ubs.insert(needed_ubs.end(), cand_ubs.begin(), cand_ubs.end());
                    return g.bound_prod_params[0];
                }
                return -1;
            };
            int pp = try_prod_guards(inst_guards);
            if (pp < 0 && git != block_guards.end()) pp = try_prod_guards(git->second);
            if (pp >= 0) return pp;

            if (it != exprs.end() && it->second.ub_factor_count >= 2 && reg_dom_stmt(reg, bb_id, stmt_idx)) {
                std::vector<S32UpperBound> cand_ubs;
                if (try_prove_nonneg(reg, bb_id, stmt_idx, inst_guards, cand_ubs)) {
                    out_strict = true;
                    out_delta = 0;
                    for (int fi = 0; fi < it->second.ub_factor_count; ++fi) out_prod_factors[fi] = it->second.ub_factors[fi];
                    *out_prod_count = it->second.ub_factor_count;
                    needed_ubs.insert(needed_ubs.end(), cand_ubs.begin(), cand_ubs.end());
                    return it->second.ub_factors[0];
                }
            }
        }
        for (const auto& lp : natural_loops) {
            if (lp.iv_reg == reg && lp.iv_param_upper >= 0 && lp.has_entry_bound_guard &&
                lp.body_blocks.count(bb_id)) {
                // Soundness: check if ANY IV def inside lp.body_blocks can execute BEFORE (bb_id, stmt_idx)
                // within the same loop iteration (without passing back through lp.header_block)!
                bool after_iv_step = false;
                for (int step_bb : lp.body_blocks) {
                    const auto& sbb = fn.blocks[step_bb];
                    int first_def_si = -1;
                    for (int si = sbb.start_stmt; si < sbb.end_stmt; ++si) {
                        const auto& ls = fn.stmts[si];
                        if (ls.kind != PtxStmtKind::Instruction) continue;
                        for (const auto& dr : ls.defs) {
                            if (dr == reg) { first_def_si = si; break; }
                        }
                        if (first_def_si >= 0) break;
                    }
                    if (first_def_si < 0) continue;
                    if (step_bb == bb_id) {
                        if (first_def_si < stmt_idx) { after_iv_step = true; break; }
                    } else {
                        // BFS from step_bb within lp.body_blocks without traversing back into header_block
                        std::vector<int> q;
                        std::unordered_set<int> vis;
                        for (int nxt : fn.blocks[step_bb].succs) {
                            if (nxt != lp.header_block && lp.body_blocks.count(nxt) && vis.insert(nxt).second) {
                                q.push_back(nxt);
                            }
                        }
                        for (size_t qi = 0; qi < q.size(); ++qi) {
                            int cur = q[qi];
                            if (cur == bb_id) { after_iv_step = true; break; }
                            for (int nxt : fn.blocks[cur].succs) {
                                if (nxt != lp.header_block && lp.body_blocks.count(nxt) && vis.insert(nxt).second) {
                                    q.push_back(nxt);
                                }
                            }
                        }
                        if (after_iv_step) break;
                    }
                }
                if (!after_iv_step) {
                    std::vector<S32UpperBound> cand_ubs;
                    if (try_prove_nonneg(reg, bb_id, stmt_idx, inst_guards, cand_ubs)) {
                        out_strict = true;
                        out_delta = 0;
                        needed_ubs.insert(needed_ubs.end(), cand_ubs.begin(), cand_ubs.end());
                        return lp.iv_param_upper;
                    }
                }
            }
        }
        return -1;
    };

    auto find_shifted_param_upper_bound = [&](const std::string& base_idx_reg, int bb_id, int stmt_idx,
                                              const std::vector<DominatedGuard>& inst_guards,
                                              int64_t scale, int64_t total_const_off,
                                              bool& out_strict, int64_t& out_eff_const_off,
                                              std::vector<S32UpperBound>& needed_ubs) -> int {
        auto try_guard_list = [&](const std::vector<DominatedGuard>& gs) -> int {
            for (const auto& g : gs) {
                if (g.is_nonneg_lower_bound || g.bound_param_index < 0 || g.bound_prod_count >= 2) continue;
                if (!guard_valid_at(g, bb_id, stmt_idx)) continue;
                if (!is_reg_unmodified_since(base_idx_reg, g.origin_bb, g.origin_stmt, bb_id, stmt_idx)) continue;
                std::vector<S32UpperBound> cand_ubs;
                if (g.requires_nonneg && !try_prove_nonneg(g.index_reg, bb_id, stmt_idx, inst_guards, cand_ubs)) continue;
                int64_t bnd_adj = g.bound_param_delta * scale;
                auto oit = sym.or_const_alias.find(g.index_reg);
                if (oit != sym.or_const_alias.end() && oit->second.first == base_idx_reg) {
                    int64_t alias_bytes = oit->second.second * scale;
                    int64_t eff_off = total_const_off - alias_bytes + bnd_adj;
                    if (total_const_off >= alias_bytes && eff_off >= 0 &&
                        try_prove_nonneg(base_idx_reg, bb_id, stmt_idx, inst_guards, cand_ubs)) {
                        out_strict = g.strict_lt;
                        out_eff_const_off = eff_off;
                        needed_ubs.insert(needed_ubs.end(), cand_ubs.begin(), cand_ubs.end());
                        return g.bound_param_index;
                    }
                }
                auto ait = sym.add_const_alias.find(g.index_reg);
                if (ait != sym.add_const_alias.end() && ait->second.first == base_idx_reg) {
                    int64_t shift_bytes = ait->second.second * scale;
                    // For negative shift (e.g. idx - 3 < N with access at idx - 3), g.index_reg >= 0 proves base + shift >= 0
                    // AND base_idx_reg must not have wrapped negative in 32-bit signed!
                    if (total_const_off >= shift_bytes &&
                        try_prove_nonneg(base_idx_reg, bb_id, stmt_idx, inst_guards, cand_ubs)) {
                        int64_t eff_off = std::max<int64_t>(0, total_const_off - shift_bytes + bnd_adj);
                        out_strict = g.strict_lt;
                        out_eff_const_off = eff_off;
                        needed_ubs.insert(needed_ubs.end(), cand_ubs.begin(), cand_ubs.end());
                        return g.bound_param_index;
                    }
                }
            }
            return -1;
        };
        int bp = try_guard_list(inst_guards);
        if (bp >= 0) return bp;
        auto git = block_guards.find(bb_id);
        if (git != block_guards.end()) return try_guard_list(git->second);
        return -1;
    };

    struct UbFactorsResult {
        int factors[KG_MAX_PROD_FACTORS] = {-1, -1, -1, -1, -1};
        int count = 0;
        int le_lhs[2] = {-1, -1};
        int le_rhs[2] = {-1, -1};
        int le_count = 0;
        int div_param = -1;
        uint32_t div_const = 1;
        int step_iv_param = -1;
        int64_t step_iv_step = 0;
        int step_iv_stride_param = -1;
        std::vector<S32UpperBound> needed_ubs;

        bool add_le(int lhs_f, int rhs_p) {
            if (rhs_p < 0) return false;
            for (int i = 0; i < le_count; ++i) {
                if (le_lhs[i] == lhs_f && le_rhs[i] == rhs_p) return true;
            }
            if (le_count >= 2) return false;
            le_lhs[le_count] = lhs_f;
            le_rhs[le_count] = rhs_p;
            ++le_count;
            return true;
        }
        bool merge_constraints_from(const UbFactorsResult& o) {
            for (int i = 0; i < o.le_count; ++i) {
                if (!add_le(o.le_lhs[i], o.le_rhs[i])) return false;
            }
            if (o.div_param >= 0 && o.div_const > 1) {
                if (div_param < 0 || div_const <= 1) {
                    div_param = o.div_param;
                    div_const = o.div_const;
                } else if (div_param != o.div_param || div_const != o.div_const) {
                    return false;
                }
            }
            needed_ubs.insert(needed_ubs.end(), o.needed_ubs.begin(), o.needed_ubs.end());
            return true;
        }
    };

    std::function<bool(const std::string&, int, int, const std::vector<DominatedGuard>&, UbFactorsResult&, int)> resolve_reg_ub_factors;
    auto resolve_2d_ub_factors = [&](const std::string& row_reg, int stride_p, const std::string& col_reg,
                                     int bb_id, int stmt_idx, const std::vector<DominatedGuard>& inst_guards,
                                     UbFactorsResult& out, int depth) -> bool {
        if (depth > 5 || stride_p < 0 || row_reg.empty() || col_reg.empty()) return false;
        // D1: Standard N-D linearization `row * P + col` with `0 <= col < P` (or `col < grid/block <= P`)
        {
            UbFactorsResult rr, cr;
            if (resolve_reg_ub_factors(row_reg, bb_id, stmt_idx, inst_guards, rr, depth + 1) &&
                resolve_reg_ub_factors(col_reg, bb_id, stmt_idx, inst_guards, cr, depth + 1) &&
                rr.count >= 1 && rr.count < KG_MAX_PROD_FACTORS &&
                cr.count == 1 && (cr.factors[0] == stride_p || cr.factors[0] < 0)) {
                UbFactorsResult res_u;
                for (int i = 0; i < rr.count; ++i) res_u.factors[i] = rr.factors[i];
                res_u.factors[rr.count] = stride_p;
                res_u.count = rr.count + 1;
                if (res_u.merge_constraints_from(rr) && res_u.merge_constraints_from(cr) &&
                    (cr.factors[0] == stride_p || res_u.add_le(cr.factors[0], stride_p))) {
                    out = std::move(res_u);
                    return true;
                }
            }
        }
        // D2: 2-step Q/O linearization `(r0 * S) * P + (q * P + d)` where `q < F0 <= S` and `d < P`
        auto row_it = exprs.find(row_reg);
        if (row_it != exprs.end() && row_it->second.is_2d_index && row_it->second.col_reg.empty() &&
            row_it->second.row_const_shift == 0 && row_it->second.stride_param_index >= 0 &&
            !row_it->second.row_reg.empty()) {
            int S = row_it->second.stride_param_index;
            UbFactorsResult r0_r, cr;
            if (resolve_reg_ub_factors(row_it->second.row_reg, bb_id, stmt_idx, inst_guards, r0_r, depth + 1) &&
                resolve_reg_ub_factors(col_reg, bb_id, stmt_idx, inst_guards, cr, depth + 1) &&
                r0_r.count >= 1 && r0_r.count + 2 <= KG_MAX_PROD_FACTORS &&
                cr.count == 2 && cr.factors[1] == stride_p && (cr.factors[0] == S || cr.factors[0] < 0)) {
                UbFactorsResult res_u;
                for (int i = 0; i < r0_r.count; ++i) res_u.factors[i] = r0_r.factors[i];
                res_u.factors[r0_r.count] = S;
                res_u.factors[r0_r.count + 1] = stride_p;
                res_u.count = r0_r.count + 2;
                if (res_u.merge_constraints_from(r0_r) && res_u.merge_constraints_from(cr) &&
                    (cr.factors[0] == S || res_u.add_le(cr.factors[0], S))) {
                    out = std::move(res_u);
                    return true;
                }
            }
        }
        // D3: FlashAttn K/V loop pattern `iv * P + ((r0 * S) * P + d)` -> `(r0 * S + iv) * P + d`
        auto col_it = exprs.find(col_reg);
        if (col_it != exprs.end() && col_it->second.is_2d_index && col_it->second.stride_param_index == stride_p &&
            col_it->second.row_const_shift == 0 && !col_it->second.row_reg.empty() && !col_it->second.col_reg.empty()) {
            auto cr_it = exprs.find(col_it->second.row_reg);
            if (cr_it != exprs.end() && cr_it->second.is_2d_index && cr_it->second.col_reg.empty() &&
                cr_it->second.row_const_shift == 0 && cr_it->second.stride_param_index >= 0 &&
                !cr_it->second.row_reg.empty()) {
                int S = cr_it->second.stride_param_index;
                UbFactorsResult rr, r0_r, cc_r;
                if (resolve_reg_ub_factors(row_reg, bb_id, stmt_idx, inst_guards, rr, depth + 1) &&
                    resolve_reg_ub_factors(cr_it->second.row_reg, bb_id, stmt_idx, inst_guards, r0_r, depth + 1) &&
                    resolve_reg_ub_factors(col_it->second.col_reg, bb_id, stmt_idx, inst_guards, cc_r, depth + 1) &&
                    rr.count == 1 && rr.factors[0] == S &&
                    r0_r.count >= 1 && r0_r.count + 2 <= KG_MAX_PROD_FACTORS &&
                    cc_r.count == 1 && (cc_r.factors[0] == stride_p || cc_r.factors[0] < 0)) {
                    UbFactorsResult res_u;
                    for (int i = 0; i < r0_r.count; ++i) res_u.factors[i] = r0_r.factors[i];
                    res_u.factors[r0_r.count] = S;
                    res_u.factors[r0_r.count + 1] = stride_p;
                    res_u.count = r0_r.count + 2;
                    if (res_u.merge_constraints_from(rr) && res_u.merge_constraints_from(r0_r) &&
                        res_u.merge_constraints_from(cc_r) &&
                        (cc_r.factors[0] == stride_p || res_u.add_le(cc_r.factors[0], stride_p))) {
                        for (const auto& lp : natural_loops) {
                            if (lp.iv_reg == row_reg && lp.iv_init_is_const && lp.iv_init == 0 &&
                                lp.iv_step > 1 && lp.iv_param_upper == S && lp.has_entry_bound_guard &&
                                lp.body_blocks.count(bb_id)) {
                                // Soundness: verify row_reg was NOT already stepped before (bb_id, stmt_idx)
                                bool stepped_before = false;
                                for (int sbb_id : lp.body_blocks) {
                                    const auto& sblk = fn.blocks[sbb_id];
                                    int fdef = -1;
                                    for (int ssi = sblk.start_stmt; ssi < sblk.end_stmt; ++ssi) {
                                        const auto& ls = fn.stmts[ssi];
                                        if (ls.kind != PtxStmtKind::Instruction) continue;
                                        for (const auto& dr : ls.defs) {
                                            if (dr == row_reg) { fdef = ssi; break; }
                                        }
                                        if (fdef >= 0) break;
                                    }
                                    if (fdef < 0) continue;
                                    if (sbb_id == bb_id) {
                                        if (fdef < stmt_idx) { stepped_before = true; break; }
                                    } else {
                                        std::vector<int> bq;
                                        std::unordered_set<int> bvis;
                                        for (int nxt : fn.blocks[sbb_id].succs) {
                                            if (nxt != lp.header_block && lp.body_blocks.count(nxt) && bvis.insert(nxt).second) {
                                                bq.push_back(nxt);
                                            }
                                        }
                                        for (size_t qi = 0; qi < bq.size(); ++qi) {
                                            if (bq[qi] == bb_id) { stepped_before = true; break; }
                                            for (int nxt : fn.blocks[bq[qi]].succs) {
                                                if (nxt != lp.header_block && lp.body_blocks.count(nxt) && bvis.insert(nxt).second) {
                                                    bq.push_back(nxt);
                                                }
                                            }
                                        }
                                        if (stepped_before) break;
                                    }
                                }
                                if (!stepped_before) {
                                    res_u.step_iv_param = S;
                                    res_u.step_iv_step = lp.iv_step;
                                    res_u.step_iv_stride_param = stride_p;
                                }
                                break;
                            }
                        }
                        out = std::move(res_u);
                        return true;
                    }
                }
            }
        }
        return false;
    };

    resolve_reg_ub_factors = [&](const std::string& reg, int bb_id, int stmt_idx,
                                 const std::vector<DominatedGuard>& inst_guards,
                                 UbFactorsResult& out, int depth) -> bool {
        if (depth > 5 || reg.empty() || reg[0] != '%') return false;
        auto cit = sym.reg_is_ctaid_axis.find(reg);
        if (cit != sym.reg_is_ctaid_axis.end()) {
            out = UbFactorsResult{};
            out.factors[0] = (cit->second == 0) ? KG_FACTOR_NCT_X : ((cit->second == 1) ? KG_FACTOR_NCT_Y : KG_FACTOR_NCT_Z);
            out.count = 1;
            return true;
        }
        auto tit = sym.reg_is_tid_axis.find(reg);
        if (tit != sym.reg_is_tid_axis.end()) {
            out = UbFactorsResult{};
            out.factors[0] = (tit->second == 0) ? KG_FACTOR_NTD_X : ((tit->second == 1) ? KG_FACTOR_NTD_Y : KG_FACTOR_NTD_Z);
            out.count = 1;
            return true;
        }
        bool strict = true;
        int64_t delta = 0;
        int pf[KG_MAX_PROD_FACTORS];
        int pc = 0;
        std::vector<S32UpperBound> ubs;
        int p = find_param_upper_bound(reg, bb_id, stmt_idx, inst_guards, strict, delta, ubs, pf, &pc);
        if (p >= 0 && strict && delta == 0) {
            out = UbFactorsResult{};
            if (pc >= 2) {
                for (int i = 0; i < pc; ++i) out.factors[i] = pf[i];
                out.count = pc;
            } else {
                out.factors[0] = p;
                out.count = 1;
            }
            out.needed_ubs = std::move(ubs);
            return true;
        }
        auto eit = exprs.find(reg);
        if (eit != exprs.end() && eit->second.is_2d_index && eit->second.stride_param_index >= 0 &&
            eit->second.row_const_shift == 0 && !eit->second.row_reg.empty() && !eit->second.col_reg.empty()) {
            return resolve_2d_ub_factors(eit->second.row_reg, eit->second.stride_param_index, eit->second.col_reg,
                                         bb_id, stmt_idx, inst_guards, out, depth);
        }
        return false;
    };

    // Reusable Global SACE matcher for both regular global ops and cp.async global operands
    auto try_match_global_sace = [&](const SymbolicExpr& gexpr,
                                     const std::string& mem_base_reg,
                                     int64_t mem_const_off,
                                     uint32_t access_bytes,
                                     uint32_t req_align,
                                     bool is_write,
                                     int bb_id,
                                     int stmt_idx,
                                     const std::vector<DominatedGuard>& inst_guards,
                                     int& out_precond_id) -> bool {
        if (!cfg.enable_sace || !fn.is_entry ||
            gexpr.prov != RegProvenanceKind::ParamPtr || gexpr.param_index < 0) {
            return false;
        }
        int64_t total_const_off = 0;
        if (!safe_add_i64(gexpr.byte_offset, mem_const_off, total_const_off)) {
            return false;
        }
        int64_t w_bytes = static_cast<int64_t>(access_bytes);
        const uint32_t eff_req_align = std::max<uint32_t>(1u, req_align);
        const int64_t al_bytes = static_cast<int64_t>(eff_req_align);
        std::vector<S32UpperBound> needed_ubs;

        // 1. 1D Linear / Shifted / Stencil-Halo / Compound-Product Affine Proof
        if (!gexpr.index_reg.empty() && gexpr.index_scale > 0) {
            bool strict_lt = true;
            int bparam = -1;
            int bprod[KG_MAX_PROD_FACTORS] = {-1, -1, -1, -1, -1};
            int bprod_cnt = 0;
            int64_t bdelta = 0;
            int64_t eff_const_off = total_const_off;

            // Priority fix (stencil_4M): when total_const_off != 0, try shifted guard (e.g. `idx + 1 < N`)
            // BEFORE plain `idx < N` so we emit tight `extra = 0` instead of unsatisfiable `N*4 + 4`!
            if (total_const_off != 0) {
                bparam = find_shifted_param_upper_bound(
                    gexpr.index_reg, bb_id, stmt_idx, inst_guards,
                    gexpr.index_scale, total_const_off, strict_lt, eff_const_off, needed_ubs);
            }
            if (bparam < 0) {
                needed_ubs.clear();
                if (total_const_off >= 0) {
                    bparam = find_param_upper_bound(gexpr.index_reg, bb_id, stmt_idx, inst_guards,
                                                    strict_lt, bdelta, needed_ubs, bprod, &bprod_cnt);
                    if (bparam >= 0) {
                        int64_t delta_bytes = 0, adj_off = 0;
                        if (!safe_mul_i64(bdelta, gexpr.index_scale, delta_bytes) ||
                            !safe_add_i64(total_const_off, delta_bytes, adj_off)) {
                            bparam = -1;
                            bprod_cnt = 0;
                        } else {
                            eff_const_off = std::max<int64_t>(0, adj_off);
                        }
                    }
                } else {
                    // Negative halo offset (e.g. `in[idx - 1]` with `idx > 0` -> lb = 1, 1*4 - 4 = 0 >= 0)
                    int64_t lb = get_min_lower_bound(gexpr.index_reg, bb_id, stmt_idx, inst_guards);
                    int64_t lb_bytes = 0, lb_sum = 0;
                    if (lb >= 0 && safe_mul_i64(lb, gexpr.index_scale, lb_bytes) &&
                        safe_add_i64(lb_bytes, total_const_off, lb_sum) && lb_sum >= 0) {
                        bparam = find_param_upper_bound(gexpr.index_reg, bb_id, stmt_idx, inst_guards, strict_lt, bdelta, needed_ubs);
                        if (bparam >= 0) {
                            int64_t delta_bytes = 0, adj_off = 0;
                            if (!safe_mul_i64(bdelta, gexpr.index_scale, delta_bytes) ||
                                !safe_add_i64(total_const_off, delta_bytes, adj_off)) {
                                bparam = -1;
                            } else {
                                eff_const_off = std::max<int64_t>(0, adj_off);
                            }
                        }
                    }
                }
            }

            if (bparam >= 0 && eff_const_off >= 0) {
                auto ie_it = exprs.find(gexpr.index_reg);
                uint32_t idx_mult = (ie_it != exprs.end()) ? ie_it->second.known_align_mult : 1u;
                // Sound remainder alignment theorem: if A | x and A | D (x >= 0, D > 0), then A | (x % D)!
                // Only leverage rem_num_align_mult when bparam == rem_denom_param and align_div enforces A | D.
                uint32_t rem_eff_mult = idx_mult;
                bool used_rem_align = false;
                if (bprod_cnt < 2 && ie_it != exprs.end() &&
                    ie_it->second.rem_denom_param == bparam &&
                    ie_it->second.rem_num_align_mult > idx_mult &&
                    strict_lt && eff_const_off == 0 && (total_const_off % w_bytes == 0) &&
                    w_bytes > gexpr.index_scale && (w_bytes % gexpr.index_scale == 0)) {
                    rem_eff_mult = ie_it->second.rem_num_align_mult;
                    used_rem_align = true;
                }
                int64_t scaled_mult = 0;
                const bool has_scaled_mult = safe_mul_i64(gexpr.index_scale, static_cast<int64_t>(rem_eff_mult), scaled_mult);
                bool align_proven = (al_bytes <= 1) ||
                    ((total_const_off % al_bytes == 0) &&
                     has_scaled_mult &&
                     (scaled_mult % al_bytes == 0));
                int64_t extra = 0;
                bool extra_ok = true;
                uint32_t align_div = 1;
                if (strict_lt) {
                    if (eff_const_off == 0 &&
                        (total_const_off % w_bytes == 0) &&
                        w_bytes > gexpr.index_scale &&
                        (w_bytes % gexpr.index_scale == 0) &&
                        has_scaled_mult &&
                        (scaled_mult % w_bytes == 0)) {
                        align_div = static_cast<uint32_t>(w_bytes / gexpr.index_scale);
                        extra = 0;
                    } else {
                        int64_t sum_w = 0;
                        extra_ok = safe_add_i64(eff_const_off, w_bytes, sum_w);
                        if (extra_ok) {
                            int64_t tail = sum_w - gexpr.index_scale;
                            extra = std::max<int64_t>(0, tail);
                        }
                    }
                } else {
                    extra_ok = safe_add_i64(eff_const_off, w_bytes, extra);
                }
                if (used_rem_align && align_div <= 1) align_proven = false;
                if (align_proven && extra_ok) {
                    if (bprod_cnt == 2) {
                        // Compound product bound `0 <= idx < P0 * P1` -> Rect2D(ptr, P0, P1)
                        if (align_div == 1) {
                            for (const auto& u : needed_ubs) preconds.add_no_s32_overflow(u);
                            out_precond_id = preconds.add_2d_param(
                                gexpr.param_index, bprod[0], bprod[1], gexpr.index_scale, extra, is_write);
                            auto& ep_ref = res.entry_preconditions[out_precond_id];
                            ep_ref.req_ptr_align = std::max<uint32_t>(ep_ref.req_ptr_align, eff_req_align);
                            ep_ref.uses_32bit_byte_offset = ep_ref.uses_32bit_byte_offset || gexpr.uses_32bit_byte_offset;
                            return true;
                        }
                    } else if (bprod_cnt >= 3) {
                        // Generalized N-factor compound product bound `0 <= idx < P0 * ... * P_{k-1}` -> ProdND
                        if (align_div == 1) {
                            for (const auto& u : needed_ubs) preconds.add_no_s32_overflow(u);
                            int empty_le[2] = {-1, -1};
                            out_precond_id = preconds.add_prod_nd(
                                gexpr.param_index, bprod, bprod_cnt, empty_le, empty_le, 0,
                                -1, 1, gexpr.index_scale, extra, is_write);
                            auto& ep_ref = res.entry_preconditions[out_precond_id];
                            ep_ref.req_ptr_align = std::max<uint32_t>(ep_ref.req_ptr_align, eff_req_align);
                            ep_ref.uses_32bit_byte_offset = ep_ref.uses_32bit_byte_offset || gexpr.uses_32bit_byte_offset;
                            return true;
                        }
                    } else {
                        bool req_pos = (ie_it != exprs.end() && ie_it->second.iv_require_positive);
                        int align_p = gexpr.rope_denom_param_index;
                        if (align_p >= 0) req_pos = true;
                        for (const auto& u : needed_ubs) preconds.add_no_s32_overflow(u);
                        out_precond_id = preconds.add_1d(
                            gexpr.param_index, bparam, gexpr.index_scale, extra,
                            is_write, align_div, req_pos, align_p);
                        auto& ep_ref = res.entry_preconditions[out_precond_id];
                        ep_ref.req_ptr_align = std::max<uint32_t>(ep_ref.req_ptr_align, eff_req_align);
                        ep_ref.uses_32bit_byte_offset = ep_ref.uses_32bit_byte_offset || gexpr.uses_32bit_byte_offset;
                        return true;
                    }
                }
            }
        }

        // 2. 1D Grid-Indexed Proof (`ptr[blockIdx.*]`)
        if (total_const_off >= 0 && !gexpr.index_reg.empty() && gexpr.index_scale > 0 && !gexpr.is_2d_index) {
            auto cit = sym.reg_is_ctaid_axis.find(gexpr.index_reg);
            bool align_ok = (al_bytes <= 1) || ((total_const_off % al_bytes == 0) && (gexpr.index_scale % al_bytes == 0));
            int64_t extra = 0;
            if (cit != sym.reg_is_ctaid_axis.end() && align_ok && safe_add_i64(total_const_off, w_bytes, extra)) {
                out_precond_id = preconds.add_1d_grid(
                    gexpr.param_index, cit->second, gexpr.index_scale, extra, is_write);
                auto& ep_ref = res.entry_preconditions[out_precond_id];
                ep_ref.req_ptr_align = std::max<uint32_t>(ep_ref.req_ptr_align, eff_req_align);
                ep_ref.uses_32bit_byte_offset = ep_ref.uses_32bit_byte_offset || gexpr.uses_32bit_byte_offset;
                return true;
            }
        }

        // 3. Constant-Offset Proof (`ptr[const]`)
        if (gexpr.is_exact_const_offset &&
            gexpr.index_reg.empty() && !gexpr.is_2d_index &&
            gexpr.rope_denom_param_index < 0 && total_const_off >= 0 &&
            (al_bytes <= 1 || (total_const_off % al_bytes == 0))) {
            int64_t end_b = 0;
            if (safe_add_i64(total_const_off, w_bytes, end_b) && end_b >= w_bytes) {
                out_precond_id = preconds.add_const(gexpr.param_index, end_b, is_write);
                auto& ep_ref = res.entry_preconditions[out_precond_id];
                ep_ref.req_ptr_align = std::max<uint32_t>(ep_ref.req_ptr_align, eff_req_align);
                return true;
            }
        }

        // 4. 2D Param / Strided-Param / Grid Proof (`ptr[(row + rshift) * stride + col]`)
        if (gexpr.is_2d_index && gexpr.stride_param_index >= 0 &&
            !gexpr.row_reg.empty() && !gexpr.col_reg.empty()) {
            needed_ubs.clear();
            bool r_strict = true, c_strict = true;
            int64_t r_delta = 0, c_delta = 0;
            int r_bound = -1;
            if (gexpr.row_const_shift != 0) {
                int64_t r_eff_off = gexpr.row_const_shift;
                r_bound = find_shifted_param_upper_bound(
                    gexpr.row_reg, bb_id, stmt_idx, inst_guards, 1, gexpr.row_const_shift, r_strict, r_eff_off, needed_ubs);
                if (r_bound >= 0 && r_eff_off != 0) r_bound = -1;
            } else {
                r_bound = find_param_upper_bound(gexpr.row_reg, bb_id, stmt_idx, inst_guards, r_strict, r_delta, needed_ubs);
            }
            int c_bound = -1;
            int64_t eff_const_off = total_const_off;
            int64_t scale = gexpr.index_scale > 0 ? gexpr.index_scale : w_bytes;
            if (total_const_off != 0) {
                c_bound = find_shifted_param_upper_bound(
                    gexpr.col_reg, bb_id, stmt_idx, inst_guards, scale, total_const_off, c_strict, eff_const_off, needed_ubs);
            }
            if (c_bound < 0 && total_const_off >= 0) {
                c_bound = find_param_upper_bound(gexpr.col_reg, bb_id, stmt_idx, inst_guards, c_strict, c_delta, needed_ubs);
                if (c_bound >= 0) {
                    int64_t cd_bytes = 0, adj_off = 0;
                    if (!safe_mul_i64(c_delta, scale, cd_bytes) ||
                        !safe_add_i64(total_const_off, cd_bytes, adj_off)) {
                        c_bound = -1;
                    } else {
                        eff_const_off = std::max<int64_t>(0, adj_off);
                    }
                }
            }
            int64_t eff_with_sub = 0, eff_plus_w = 0;
            auto ce_it = exprs.find(gexpr.col_reg);
            uint32_t col_align_mult = (ce_it != exprs.end()) ? ce_it->second.known_align_mult : 1u;
            int64_t col_scaled_mult = 0;
            const bool has_col_scaled = safe_mul_i64(scale, static_cast<int64_t>(col_align_mult), col_scaled_mult);
            const bool scale_aligned = (al_bytes <= 1) || (scale % al_bytes == 0);
            const bool vec_col_aligned = (al_bytes > scale) && (al_bytes % scale == 0) &&
                                         has_col_scaled && (col_scaled_mult % al_bytes == 0);
            const uint32_t vec_align_div = (!scale_aligned && vec_col_aligned)
                                               ? static_cast<uint32_t>(al_bytes / scale)
                                               : 1u;
            const bool tight_vec_col_ok = (eff_const_off == 0) && (total_const_off % w_bytes == 0) &&
                                          (gexpr.subtile_max_bytes == 0) &&
                                          (w_bytes > scale) && (w_bytes % scale == 0) &&
                                          (w_bytes % al_bytes == 0) &&
                                          has_col_scaled && (col_scaled_mult % w_bytes == 0);
            bool align_ok = (eff_const_off >= 0) &&
                            safe_add_i64(eff_const_off, gexpr.subtile_max_bytes, eff_with_sub) &&
                            safe_add_i64(eff_with_sub, w_bytes, eff_plus_w) &&
                            ((al_bytes <= 1) ||
                             ((total_const_off % al_bytes == 0) &&
                              (gexpr.subtile_max_bytes == 0 || gexpr.offset_align_mult >= eff_req_align) &&
                              (scale_aligned || vec_col_aligned)));

            if (align_ok && r_bound >= 0 && r_delta == 0 && c_bound >= 0 && r_strict && c_strict) {
                for (const auto& u : needed_ubs) preconds.add_no_s32_overflow(u);
                if (gexpr.s32_ub.valid) preconds.add_no_s32_overflow(gexpr.s32_ub);
                uint32_t align_div = vec_align_div;
                int64_t extra = 0;
                if (tight_vec_col_ok) {
                    align_div = static_cast<uint32_t>(w_bytes / scale);
                    extra = 0;
                } else {
                    extra = std::max<int64_t>(0, eff_plus_w - scale);
                }
                if (c_bound == gexpr.stride_param_index) {
                    out_precond_id = preconds.add_2d_param(
                        gexpr.param_index, r_bound, c_bound, scale, extra, is_write, align_div);
                } else {
                    out_precond_id = preconds.add_2d_strided_param(
                        gexpr.param_index, r_bound, c_bound, gexpr.stride_param_index,
                        scale, extra, is_write, align_div);
                }
                auto& ep_ref = res.entry_preconditions[out_precond_id];
                ep_ref.req_ptr_align = std::max<uint32_t>(ep_ref.req_ptr_align, eff_req_align);
                ep_ref.uses_32bit_byte_offset = ep_ref.uses_32bit_byte_offset || gexpr.uses_32bit_byte_offset;
                return true;
            } else if (align_ok && gexpr.row_const_shift == 0) {
                auto cit = sym.reg_is_ctaid_axis.find(gexpr.row_reg);
                if (cit != sym.reg_is_ctaid_axis.end() && c_bound >= 0 && c_strict) {
                    for (const auto& u : needed_ubs) preconds.add_no_s32_overflow(u);
                    if (gexpr.s32_ub.valid) preconds.add_no_s32_overflow(gexpr.s32_ub);
                    uint32_t align_div = vec_align_div;
                    int64_t extra = 0;
                    if (tight_vec_col_ok) {
                        align_div = static_cast<uint32_t>(w_bytes / scale);
                        extra = 0;
                    } else {
                        extra = std::max<int64_t>(0, eff_plus_w - scale);
                    }
                    out_precond_id = preconds.add_2d_grid(
                        gexpr.param_index, cit->second, gexpr.stride_param_index,
                        c_bound, scale, extra, is_write, align_div);
                    auto& ep_ref = res.entry_preconditions[out_precond_id];
                    ep_ref.req_ptr_align = std::max<uint32_t>(ep_ref.req_ptr_align, eff_req_align);
                    ep_ref.uses_32bit_byte_offset = ep_ref.uses_32bit_byte_offset || gexpr.uses_32bit_byte_offset;
                    return true;
                }
            }
        }

        // 5. Loop-Carried 2D Grid-Block Pointer Induction (`A_ptr += step*scale`, `B_ptr += step*N*scale`)
        if (!mem_base_reg.empty()) {
            auto lpit = sym.loop_ptr_ivs.find(mem_base_reg);
            if (lpit != sym.loop_ptr_ivs.end()) {
                const auto& lpf = lpit->second;
                if (lpf.ptr_param_index == gexpr.param_index && lpf.stride_param_index >= 0 &&
                    lpf.bound_param_index >= 0 && lpf.elem_scale > 0 && lpf.loop_step_elems > 0) {
                    bool loop_guarded = false;
                    for (const auto& lp : natural_loops) {
                        if (lp.header_block == lpf.loop_header && lp.body_blocks.count(bb_id) &&
                            lp.has_entry_bound_guard) {
                            loop_guarded = true;
                            break;
                        }
                    }
                    int64_t eff_off = 0, extra = 0;
                    if (loop_guarded &&
                        safe_add_i64(lpf.init_byte_offset, mem_const_off, eff_off) && eff_off >= 0 &&
                        safe_add_i64(eff_off, w_bytes, extra) &&
                        (al_bytes <= 1 || ((eff_off % al_bytes == 0) &&
                                           (lpf.offset_align_mult >= eff_req_align) &&
                                           (lpf.elem_scale % al_bytes == 0)))) {
                        out_precond_id = preconds.add_grid_block_2d(
                            lpf.ptr_param_index, lpf.stride_param_index,
                            lpf.row_ctaid_coeff, lpf.row_tid_coeff, lpf.row_const,
                            lpf.col_ctaid_coeff, lpf.col_tid_coeff, lpf.col_const,
                            lpf.bound_param_index, lpf.loop_step_elems, lpf.step_advances_row,
                            lpf.elem_scale, extra, is_write);
                        auto& ep_ref = res.entry_preconditions[out_precond_id];
                        ep_ref.req_ptr_align = std::max<uint32_t>(ep_ref.req_ptr_align, eff_req_align);
                        ep_ref.uses_32bit_byte_offset = ep_ref.uses_32bit_byte_offset || lpf.uses_32bit_byte_offset;
                        return true;
                    }
                }
            }
        }

        // 6. Direct 2D Grid-Block Affine Proof (`ptr[(gb_row * stride + gb_col) * scale + const]`)
        if (gexpr.has_gb_2d && gexpr.stride_param_index >= 0 && total_const_off >= 0) {
            int64_t scale = gexpr.index_scale > 0 ? gexpr.index_scale : 1;
            int64_t extra = 0;
            if (safe_add_i64(total_const_off, w_bytes, extra) &&
                (al_bytes <= 1 || ((total_const_off % al_bytes == 0) && (scale % al_bytes == 0)))) {
                out_precond_id = preconds.add_grid_block_2d(
                    gexpr.param_index, gexpr.stride_param_index,
                    gexpr.gb2_row_ctaid, gexpr.gb2_row_tid, gexpr.gb2_row_const,
                    gexpr.gb2_col_ctaid, gexpr.gb2_col_tid, gexpr.gb2_col_const,
                    -1, 0, false, scale, extra, is_write);
                auto& ep_ref = res.entry_preconditions[out_precond_id];
                ep_ref.req_ptr_align = std::max<uint32_t>(ep_ref.req_ptr_align, eff_req_align);
                ep_ref.uses_32bit_byte_offset = ep_ref.uses_32bit_byte_offset || gexpr.uses_32bit_byte_offset;
                return true;
            }
        }

        // 7. Recursive N-D Tensor Linearization Proof (`ptr[(((f0*F1 + f1)*F2 + f2)...)*scale]`)
        if (total_const_off >= 0 && gexpr.index_scale > 0) {
            UbFactorsResult nd_ub;
            bool got_nd = false;
            if (!gexpr.index_reg.empty()) {
                got_nd = resolve_reg_ub_factors(gexpr.index_reg, bb_id, stmt_idx, inst_guards, nd_ub, 0);
            }
            if (!got_nd && gexpr.is_2d_index && gexpr.stride_param_index >= 0 &&
                gexpr.row_const_shift == 0 && !gexpr.row_reg.empty() && !gexpr.col_reg.empty()) {
                got_nd = resolve_2d_ub_factors(gexpr.row_reg, gexpr.stride_param_index, gexpr.col_reg,
                                               bb_id, stmt_idx, inst_guards, nd_ub, 0);
            }
            if (got_nd && nd_ub.count >= 2 && nd_ub.count <= KG_MAX_PROD_FACTORS) {
                int64_t scale = gexpr.index_scale;
                int64_t sum_w = 0;
                bool align_ok = (al_bytes <= 1) || ((total_const_off % al_bytes == 0) && (scale % al_bytes == 0));
                if (align_ok && safe_add_i64(total_const_off, w_bytes, sum_w)) {
                    int64_t extra = std::max<int64_t>(0, sum_w - scale);
                    for (const auto& u : nd_ub.needed_ubs) preconds.add_no_s32_overflow(u);
                    if (gexpr.s32_ub.valid) preconds.add_no_s32_overflow(gexpr.s32_ub);
                    out_precond_id = preconds.add_prod_nd(
                        gexpr.param_index, nd_ub.factors, nd_ub.count,
                        nd_ub.le_lhs, nd_ub.le_rhs, nd_ub.le_count,
                        nd_ub.div_param, nd_ub.div_const, scale, extra, is_write);
                    auto& ep_ref = res.entry_preconditions[out_precond_id];
                    ep_ref.req_ptr_align = std::max<uint32_t>(ep_ref.req_ptr_align, eff_req_align);
                    ep_ref.uses_32bit_byte_offset = ep_ref.uses_32bit_byte_offset || gexpr.uses_32bit_byte_offset;
                    return true;
                }
            }
        }

        // 8. Strided-Chain Unrolled Loop-Tile Proof (e.g. FlashAttn K/V `ptr_j = ptr_0 + j * (head_dim * scale)`)
        if (!mem_base_reg.empty()) {
            auto scit = sym.strided_chain.find(mem_base_reg);
            if (scit != sym.strided_chain.end() && scit->second.step >= 1) {
                const auto& sc = scit->second;
                SymbolicExpr root_e = lookup_symbolic_expr(sc.root_reg, exprs, shared_map);
                SymbolicExpr stride_e = lookup_symbolic_expr(sc.stride_reg, exprs, shared_map);
                if (root_e.prov == RegProvenanceKind::ParamPtr && root_e.param_index == gexpr.param_index &&
                    root_e.index_scale > 0 && stride_e.scaled_param_index >= 0 &&
                    stride_e.scaled_param_bytes == root_e.index_scale) {
                    UbFactorsResult r_ub;
                    bool got_r = false;
                    if (!root_e.index_reg.empty()) {
                        got_r = resolve_reg_ub_factors(root_e.index_reg, bb_id, stmt_idx, inst_guards, r_ub, 0);
                    }
                    if (!got_r && root_e.is_2d_index && root_e.stride_param_index >= 0 &&
                        root_e.row_const_shift == 0 && !root_e.row_reg.empty() && !root_e.col_reg.empty()) {
                        got_r = resolve_2d_ub_factors(root_e.row_reg, root_e.stride_param_index, root_e.col_reg,
                                                      bb_id, stmt_idx, inst_guards, r_ub, 0);
                    }
                    int64_t root_off = 0, sum_w = 0;
                    if (got_r && r_ub.count >= 2 && r_ub.step_iv_param >= 0 && r_ub.step_iv_step > 1 &&
                        r_ub.step_iv_stride_param == stride_e.scaled_param_index &&
                        sc.step < r_ub.step_iv_step &&
                        (r_ub.div_param < 0 || (r_ub.div_param == r_ub.step_iv_param &&
                                                r_ub.div_const == static_cast<uint32_t>(r_ub.step_iv_step))) &&
                        safe_add_i64(root_e.byte_offset, mem_const_off, root_off) && root_off >= 0 &&
                        safe_add_i64(root_off, w_bytes, sum_w) &&
                        (al_bytes <= 1 || ((root_off % al_bytes == 0) && (root_e.index_scale % al_bytes == 0)))) {
                        int64_t extra = std::max<int64_t>(0, sum_w - root_e.index_scale);
                        for (const auto& u : r_ub.needed_ubs) preconds.add_no_s32_overflow(u);
                        if (root_e.s32_ub.valid) preconds.add_no_s32_overflow(root_e.s32_ub);
                        out_precond_id = preconds.add_prod_nd(
                            gexpr.param_index, r_ub.factors, r_ub.count,
                            r_ub.le_lhs, r_ub.le_rhs, r_ub.le_count,
                            r_ub.step_iv_param, static_cast<uint32_t>(r_ub.step_iv_step),
                            root_e.index_scale, extra, is_write);
                        auto& ep_ref = res.entry_preconditions[out_precond_id];
                        ep_ref.req_ptr_align = std::max<uint32_t>(ep_ref.req_ptr_align, eff_req_align);
                        ep_ref.uses_32bit_byte_offset =
                            ep_ref.uses_32bit_byte_offset || root_e.uses_32bit_byte_offset || stride_e.uses_32bit_byte_offset;
                        return true;
                    }
                }
            }
        }

        // 9. Lockstep 2D Pointer Induction in Counted/Tiled Loop (e.g. `A_ptr += 16*4` locked to `%r40 += 16`)
        if (!mem_base_reg.empty()) {
            auto l2it = sym.lockstep_2d_facts.find(mem_base_reg);
            if (l2it != sym.lockstep_2d_facts.end() && l2it->second.is_ptr &&
                l2it->second.ptr_param_index == gexpr.param_index && l2it->second.elem_scale > 0) {
                const auto& lf = l2it->second;
                bool in_lp = false;
                for (const auto& lp : natural_loops) {
                    if (lp.header_block == lf.loop_header && lp.body_blocks.count(bb_id)) {
                        in_lp = true;
                        break;
                    }
                }
                int64_t sum_w = 0;
                if (in_lp && mem_const_off >= 0 && safe_add_i64(mem_const_off, w_bytes, sum_w) &&
                    (al_bytes <= 1 || ((mem_const_off % al_bytes == 0) &&
                                       (lf.elem_scale % al_bytes == 0) &&
                                       (lf.offset_align_mult >= eff_req_align)))) {
                    UbFactorsResult nd_ub;
                    if (resolve_2d_ub_factors(lf.row_reg, lf.stride_param_index, lf.col_reg,
                                              bb_id, stmt_idx, inst_guards, nd_ub, 0) &&
                        nd_ub.count >= 2 && nd_ub.count <= KG_MAX_PROD_FACTORS) {
                        int64_t extra = std::max<int64_t>(0, sum_w - lf.elem_scale);
                        for (const auto& u : nd_ub.needed_ubs) preconds.add_no_s32_overflow(u);
                        auto ivit = sym.iv_facts.find(lf.step_iv_reg);
                        if (ivit != sym.iv_facts.end() && ivit->second.s32_ub.valid) {
                            preconds.add_no_s32_overflow(ivit->second.s32_ub);
                        }
                        out_precond_id = preconds.add_prod_nd(
                            lf.ptr_param_index, nd_ub.factors, nd_ub.count,
                            nd_ub.le_lhs, nd_ub.le_rhs, nd_ub.le_count,
                            nd_ub.div_param, nd_ub.div_const, lf.elem_scale, extra, is_write);
                        auto& ep_ref = res.entry_preconditions[out_precond_id];
                        ep_ref.req_ptr_align = std::max<uint32_t>(ep_ref.req_ptr_align, eff_req_align);
                        ep_ref.uses_32bit_byte_offset = ep_ref.uses_32bit_byte_offset || lf.uses_32bit_byte_offset;
                        return true;
                    }
                }
            }
        }

        // 10. NVCC Unroll-by-S Main-Loop Pointer Induction (Contiguous row ptr U1 + Chained strided col ptr U2)
        if (!mem_base_reg.empty()) {
            auto ufit = sym.unroll_ptr_facts.find(mem_base_reg);
            if (ufit != sym.unroll_ptr_facts.end() &&
                ufit->second.ptr_param_index == gexpr.param_index &&
                ufit->second.elem_scale > 0 && ufit->second.unroll_S >= 2) {
                const auto& uf = ufit->second;
                bool in_lp = false;
                for (const auto& lp : natural_loops) {
                    if (lp.header_block == uf.loop_header && lp.body_blocks.count(bb_id)) {
                        in_lp = true;
                        break;
                    }
                }
                if (in_lp && w_bytes <= uf.elem_scale && (uf.elem_scale % al_bytes == 0)) {
                    if (!uf.is_strided_col) {
                        int64_t end_c = 0;
                        int64_t chunk_bytes = uf.unroll_S * uf.elem_scale;
                        if (mem_const_off >= 0 && safe_add_i64(mem_const_off, w_bytes, end_c) &&
                            end_c <= chunk_bytes && (al_bytes <= 1 || (mem_const_off % al_bytes == 0))) {
                            if (!uf.div_mul_num_reg.empty()) {
                                UbFactorsResult nd_ub;
                                if (resolve_reg_ub_factors(uf.div_mul_num_reg, bb_id, stmt_idx, inst_guards, nd_ub, 0) &&
                                    nd_ub.count >= 2 && nd_ub.count <= KG_MAX_PROD_FACTORS) {
                                    bool has_p = false;
                                    for (int fi = 0; fi < nd_ub.count; ++fi) {
                                        if (nd_ub.factors[fi] == uf.bound_param_index) { has_p = true; break; }
                                    }
                                    if (has_p) {
                                        for (const auto& u : nd_ub.needed_ubs) preconds.add_no_s32_overflow(u);
                                        out_precond_id = preconds.add_prod_nd(
                                            uf.ptr_param_index, nd_ub.factors, nd_ub.count,
                                            nd_ub.le_lhs, nd_ub.le_rhs, nd_ub.le_count,
                                            nd_ub.div_param, nd_ub.div_const, uf.elem_scale, 0, is_write);
                                        auto& ep_ref = res.entry_preconditions[out_precond_id];
                                        ep_ref.req_ptr_align = std::max<uint32_t>(ep_ref.req_ptr_align, eff_req_align);
                                        ep_ref.uses_32bit_byte_offset = ep_ref.uses_32bit_byte_offset || uf.uses_32bit_byte_offset;
                                        return true;
                                    }
                                }
                            } else if (!uf.row_reg.empty()) {
                                UbFactorsResult row_ub;
                                if (resolve_reg_ub_factors(uf.row_reg, bb_id, stmt_idx, inst_guards, row_ub, 0) &&
                                    row_ub.count >= 1 && row_ub.count + 1 <= KG_MAX_PROD_FACTORS) {
                                    int facs[KG_MAX_PROD_FACTORS];
                                    for (int fi = 0; fi < row_ub.count; ++fi) facs[fi] = row_ub.factors[fi];
                                    facs[row_ub.count] = uf.bound_param_index;
                                    for (const auto& u : row_ub.needed_ubs) preconds.add_no_s32_overflow(u);
                                    out_precond_id = preconds.add_prod_nd(
                                        uf.ptr_param_index, facs, row_ub.count + 1,
                                        row_ub.le_lhs, row_ub.le_rhs, row_ub.le_count,
                                        row_ub.div_param, row_ub.div_const, uf.elem_scale, 0, is_write);
                                    auto& ep_ref = res.entry_preconditions[out_precond_id];
                                    ep_ref.req_ptr_align = std::max<uint32_t>(ep_ref.req_ptr_align, eff_req_align);
                                    ep_ref.uses_32bit_byte_offset = ep_ref.uses_32bit_byte_offset || uf.uses_32bit_byte_offset;
                                    return true;
                                }
                            }
                        }
                    } else if (mem_const_off == 0 && uf.chain_step >= 0 && uf.chain_step < uf.unroll_S &&
                               !uf.col_reg.empty() && uf.stride_param_index >= 0) {
                        UbFactorsResult col_ub;
                        if (resolve_reg_ub_factors(uf.col_reg, bb_id, stmt_idx, inst_guards, col_ub, 0) &&
                            col_ub.count == 1 && col_ub.factors[0] == uf.stride_param_index) {
                            int facs[KG_MAX_PROD_FACTORS] = {uf.bound_param_index, uf.stride_param_index, -1, -1, -1};
                            for (const auto& u : col_ub.needed_ubs) preconds.add_no_s32_overflow(u);
                            out_precond_id = preconds.add_prod_nd(
                                uf.ptr_param_index, facs, 2,
                                col_ub.le_lhs, col_ub.le_rhs, col_ub.le_count,
                                col_ub.div_param, col_ub.div_const, uf.elem_scale, 0, is_write);
                            auto& ep_ref = res.entry_preconditions[out_precond_id];
                            ep_ref.req_ptr_align = std::max<uint32_t>(ep_ref.req_ptr_align, eff_req_align);
                            ep_ref.uses_32bit_byte_offset = ep_ref.uses_32bit_byte_offset || uf.uses_32bit_byte_offset;
                            return true;
                        }
                    }
                }
            }
        }
        return false;
    };

    // Reusable Shared SACE matcher (with Soundness alignment proof!) for both regular .shared and cp.async [sh]
    auto try_match_shared_sace = [&](const PtxStmt& st,
                                     const SymbolicExpr& sh_expr,
                                     const std::string& shared_symbol,
                                     uint64_t shared_static_size,
                                     uint32_t access_bytes,
                                     uint32_t req_align,
                                     int bb_id,
                                     int stmt_idx,
                                     bool& out_proven_const,
                                     bool& out_proven_precond,
                                     int& out_precond_id) {
        out_proven_const = false;
        out_proven_precond = false;
        if (!cfg.enable_sace || !fn.is_entry) return;
        const bool is_dyn_shared = (shared_static_size == 0) &&
            (sh_expr.prov == RegProvenanceKind::DynamicShared ||
             (st.mem.base_is_symbol && shared_map.count(st.mem.base_reg) && shared_map[st.mem.base_reg].is_extern));
        if (shared_static_size == 0 && !is_dyn_shared) return;

        int64_t sz = is_dyn_shared ? INT64_MAX : static_cast<int64_t>(shared_static_size);
        int64_t w = static_cast<int64_t>(access_bytes);
        const uint32_t eff_al = std::max<uint32_t>(1u, req_align);
        const int64_t al = static_cast<int64_t>(eff_al);

        // Soundness: prove shared alignment >= req_align before eliminating dynamic check!
        uint32_t decl_align = 16u;
        if (!is_dyn_shared) {
            std::string sym_nm = !shared_symbol.empty() ? shared_symbol : (st.mem.base_is_symbol ? st.mem.base_reg : "");
            auto sit = shared_map.find(sym_nm);
            if (sit != shared_map.end()) decl_align = std::max<uint32_t>(1u, sit->second.align);
            else decl_align = 1u;
        }
        if (eff_al > 1u && decl_align < eff_al) return;

        auto offset_aligned = [&]() -> bool {
            if (al <= 1) return true;
            if (st.mem.base_is_symbol) return (st.mem.const_offset % al) == 0;
            if ((st.mem.const_offset % al) != 0) return false;
            if (sh_expr.known_align_mult >= eff_al) return true;
            if (sh_expr.is_tid_affine &&
                (sh_expr.tid_x_coeff % al == 0) &&
                (sh_expr.tid_y_coeff % al == 0) &&
                (sh_expr.tid_z_coeff % al == 0) &&
                (sh_expr.tid_min_extra == sh_expr.tid_max_extra) &&
                ((sh_expr.tid_min_extra + st.mem.const_offset) % al == 0)) {
                return true;
            }
            if (sh_expr.sub_tid_axis >= 0 && sh_expr.sub_tid_scale > 0 &&
                (sh_expr.sub_tid_scale % al == 0) && ((sh_expr.byte_offset + st.mem.const_offset) % al == 0)) {
                return true;
            }
            return false;
        };
        if (!offset_aligned()) return;

        if (st.mem.base_is_symbol) {
            int64_t end_off = 0;
            if (st.mem.const_offset >= 0 && safe_add_i64(st.mem.const_offset, w, end_off) &&
                end_off >= st.mem.const_offset && end_off <= sz) {
                if (is_dyn_shared) {
                    out_precond_id = preconds.add_shared_dyn(0, 0, 0, st.mem.const_offset, end_off);
                    out_proven_precond = true;
                } else {
                    out_proven_const = true;
                }
            }
            return;
        }
        if (sh_expr.has_const_range && !(is_dyn_shared && sh_expr.is_tid_affine &&
                   (sh_expr.tid_x_coeff > 0 || sh_expr.tid_y_coeff > 0 || sh_expr.tid_z_coeff > 0))) {
            int64_t lo = 0, hi0 = 0, hi = 0;
            if (safe_add_i64(sh_expr.min_val, st.mem.const_offset, lo) &&
                safe_add_i64(sh_expr.max_val, st.mem.const_offset, hi0) &&
                safe_add_i64(hi0, w, hi) &&
                lo >= 0 && hi >= lo && hi <= sz) {
                if (is_dyn_shared) {
                    out_precond_id = preconds.add_shared_dyn(0, 0, 0, lo, hi);
                    out_proven_precond = true;
                } else {
                    out_proven_const = true;
                }
                return;
            }
        }
        // Guarded non-negative tid subtraction `shared_sm[(tid.{x,y,z} - s) * scale + const]`
        // Soundness: if dominating guard proves `s <= tid` and `s >= 0` (or unsigned `s <= tid`), then `0 <= tid - s <= tid`.
        if (sh_expr.sub_tid_axis >= 0 && sh_expr.sub_tid_axis < 3 &&
            sh_expr.sub_tid_scale > 0 && !sh_expr.sub_tid_src_reg.empty() && !sh_expr.sub_tid_sub_reg.empty() &&
            sh_expr.sub_tid_bb >= 0 && sh_expr.sub_tid_stmt >= 0 &&
            (w <= 1 || ((sh_expr.sub_tid_scale % w == 0) && ((sh_expr.byte_offset + st.mem.const_offset) % w == 0)))) {
            std::vector<DominatedGuard> igs;
            if (!st.guard_pred.empty()) {
                collect_guards(st.guard_pred, !st.guard_negated, igs, 0);
            }
            auto check_sub_guard_list = [&](const std::vector<DominatedGuard>& gs) -> bool {
                for (const auto& g : gs) {
                    if (!g.is_reg_le_reg) continue;
                    if (g.bound_reg != sh_expr.sub_tid_src_reg || g.index_reg != sh_expr.sub_tid_sub_reg) continue;
                    bool dom_sub = (g.origin_bb >= 0) &&
                                   ((g.origin_bb == sh_expr.sub_tid_bb)
                                        ? (g.origin_stmt < sh_expr.sub_tid_stmt)
                                        : fn.dominates(g.origin_bb, sh_expr.sub_tid_bb));
                    if (!dom_sub) continue;
                    if (!guard_valid_at(g, sh_expr.sub_tid_bb, sh_expr.sub_tid_stmt)) continue;
                    if (g.requires_nonneg) {
                        if (get_min_lower_bound(sh_expr.sub_tid_sub_reg, sh_expr.sub_tid_bb, sh_expr.sub_tid_stmt, gs) < 0) {
                            continue;
                        }
                        auto ivit = sym.iv_facts.find(sh_expr.sub_tid_sub_reg);
                        if (ivit != sym.iv_facts.end()) {
                            if (!ivit->second.has_const_range || ivit->second.min_val < 0 || ivit->second.max_val > 0x7FFFFFFFLL) {
                                continue;
                            }
                        }
                    }
                    return true;
                }
                return false;
            };
            bool sub_proven = check_sub_guard_list(igs);
            if (!sub_proven) {
                auto git = block_guards.find(sh_expr.sub_tid_bb);
                if (git != block_guards.end()) sub_proven = check_sub_guard_list(git->second);
            }
            if (sub_proven) {
                int64_t min_ex = 0, max_ex_w = 0;
                if (safe_add_i64(sh_expr.byte_offset, st.mem.const_offset, min_ex) &&
                    safe_add_i64(min_ex, w, max_ex_w) &&
                    min_ex >= 0 && max_ex_w >= min_ex && max_ex_w <= sz) {
                    int64_t cx = (sh_expr.sub_tid_axis == 0) ? sh_expr.sub_tid_scale : 0;
                    int64_t cy = (sh_expr.sub_tid_axis == 1) ? sh_expr.sub_tid_scale : 0;
                    int64_t cz = (sh_expr.sub_tid_axis == 2) ? sh_expr.sub_tid_scale : 0;
                    if (is_dyn_shared) {
                        out_precond_id = preconds.add_shared_dyn(cx, cy, cz, min_ex, max_ex_w);
                        out_proven_precond = true;
                    } else {
                        out_precond_id = preconds.add_shared_tid(cx, cy, cz, min_ex, max_ex_w, sz);
                        out_proven_precond = true;
                    }
                    return;
                }
            }
        }
        if (sh_expr.is_tid_affine &&
            sh_expr.tid_x_coeff >= 0 && sh_expr.tid_y_coeff >= 0 && sh_expr.tid_z_coeff >= 0) {
            int64_t min_ex = 0, max_ex0 = 0, max_ex_w = 0;
            if (safe_add_i64(sh_expr.tid_min_extra, st.mem.const_offset, min_ex) &&
                safe_add_i64(sh_expr.tid_max_extra, st.mem.const_offset, max_ex0) &&
                safe_add_i64(max_ex0, w, max_ex_w) &&
                min_ex >= 0 && max_ex_w >= min_ex && max_ex_w <= sz) {
                int64_t max_tid[3] = {-1, -1, -1};
                auto apply_const_tid_guards = [&](const std::vector<DominatedGuard>& gs) {
                    for (const auto& g : gs) {
                        if (g.is_nonneg_lower_bound || !g.has_const_bound) continue;
                        if (!guard_valid_at(g, bb_id, stmt_idx)) continue;
                        if (g.requires_nonneg && get_min_lower_bound(g.index_reg, bb_id, stmt_idx, gs) < 0) continue;
                        int ax = g.tid_axis;
                        if (ax < 0 && !g.index_reg.empty()) {
                            auto ait = sym.reg_is_tid_axis.find(g.index_reg);
                            if (ait != sym.reg_is_tid_axis.end()) ax = ait->second;
                        }
                        if (ax >= 0 && ax < 3) {
                            int64_t ub = g.strict_lt ? (g.const_bound - 1) : g.const_bound;
                            if (ub >= 0) {
                                if (max_tid[ax] < 0 || ub < max_tid[ax]) max_tid[ax] = ub;
                            }
                        }
                    }
                };
                if (!st.guard_pred.empty()) {
                    std::vector<DominatedGuard> igs;
                    collect_guards(st.guard_pred, !st.guard_negated, igs, 0);
                    apply_const_tid_guards(igs);
                }
                auto git = block_guards.find(bb_id);
                if (git != block_guards.end()) apply_const_tid_guards(git->second);
                int64_t cx = sh_expr.tid_x_coeff;
                int64_t cy = sh_expr.tid_y_coeff;
                int64_t cz = sh_expr.tid_z_coeff;
                int64_t eff_max_w = max_ex_w;
                bool tid_sum_ok = true;
                auto fold_tid_axis = [&](int64_t& coeff, int64_t mt) {
                    if (coeff > 0 && mt >= 0) {
                        int64_t p = 0, nxt = 0;
                        if (safe_mul_i64(coeff, mt, p) && safe_add_i64(eff_max_w, p, nxt)) {
                            eff_max_w = nxt;
                            coeff = 0;
                        } else {
                            tid_sum_ok = false;
                        }
                    }
                };
                fold_tid_axis(cx, max_tid[0]);
                fold_tid_axis(cy, max_tid[1]);
                fold_tid_axis(cz, max_tid[2]);

                if (tid_sum_ok && eff_max_w <= sz) {
                    if (is_dyn_shared) {
                        out_precond_id = preconds.add_shared_dyn(cx, cy, cz, min_ex, eff_max_w);
                        out_proven_precond = true;
                    } else if (cx == 0 && cy == 0 && cz == 0) {
                        out_proven_const = true;
                    } else {
                        out_precond_id = preconds.add_shared_tid(
                            cx, cy, cz, min_ex, eff_max_w, shared_static_size);
                        out_proven_precond = true;
                    }
                }
            }
        }
    };

    for (const auto& bb : fn.blocks) {
        struct CoalKey {
            std::string base_reg;
            int ptr_param;
            bool is_write;
            std::string pred;
            bool pred_neg;
            bool operator==(const CoalKey& o) const {
                return base_reg == o.base_reg && ptr_param == o.ptr_param &&
                       is_write == o.is_write && pred == o.pred && pred_neg == o.pred_neg;
            }
        };
        std::vector<std::pair<CoalKey, CoalescedGroup>> bb_groups;

        for (int s = bb.start_stmt; s < bb.end_stmt; ++s) {
            const auto& st = fn.stmts[s];
            if (st.kind == PtxStmtKind::Instruction && (st.is_trap_or_brkpt || st.is_assertfail_call)) {
                res.has_assert_or_trap = true;
                continue;
            }
            if (st.kind != PtxStmtKind::Instruction || st.mem.kind == PtxMemKind::None) continue;
            if (st.mem.is_warp_collective) res.has_warp_collective_mem = true;

            if (st.mem.space == PtxSpace::Param) {
                continue;
            }

            bool is_write = (st.mem.kind == PtxMemKind::Store ||
                             st.mem.kind == PtxMemKind::Atomic ||
                             st.mem.kind == PtxMemKind::Reduce);

            PtxSpace eff_space = st.mem.space;
            auto snap_it = sym.stmt_base_expr_snap.find(st.id);
            SymbolicExpr addr_expr = (snap_it != sym.stmt_base_expr_snap.end())
                                         ? snap_it->second
                                         : lookup_symbolic_expr(st.mem.base_reg, exprs, shared_map);
            // Soundness (W1): Only reclassify Generic memory ops into .const/.local/.shared when
            // `addr_expr.addr_form == AddrSpaceForm::Generic`! A state-space offset (e.g. `mov %rd, sbuf`)
            // used with a generic `st.u32` MUST stay on the dynamic global/arena check path!
            if (st.mem.must_be_shared_space) {
                // Soundness: ldmatrix/stmatrix/mbarrier/cp.async.mbarrier operate strictly on
                // shared memory even when `.shared` is omitted (Generic VA -> runtime isspacep.shared).
                eff_space = PtxSpace::Shared;
            } else if (eff_space == PtxSpace::Generic) {
                if (addr_expr.addr_form == AddrSpaceForm::Generic &&
                    addr_expr.prov == RegProvenanceKind::ConstAddr) {
                    eff_space = PtxSpace::Const;
                } else if (addr_expr.addr_form == AddrSpaceForm::Generic &&
                           addr_expr.prov == RegProvenanceKind::LocalStack) {
                    eff_space = PtxSpace::Local;
                } else if (addr_expr.addr_form == AddrSpaceForm::Generic &&
                           (addr_expr.prov == RegProvenanceKind::SharedSymbol ||
                            addr_expr.prov == RegProvenanceKind::DynamicShared)) {
                    eff_space = PtxSpace::Shared;
                } else {
                    eff_space = PtxSpace::Global;
                }
            }
            const bool space_form_ok =
                st.mem.base_is_symbol ||
                ((st.mem.space == PtxSpace::Generic)
                     ? (addr_expr.addr_form == AddrSpaceForm::Generic)
                     : (addr_expr.addr_form == AddrSpaceForm::StateSpaceSpecific));

            // Constant Memory Access (.const) — bounded against declared .const symbols (never unconditionally skipped!)
            if (eff_space == PtxSpace::Const) {
                if (cfg.write_only_sfi && !is_write) continue;
                MemAccessPlan plan;
                plan.stmt_id = st.id;
                plan.kind = st.mem.kind;
                plan.space = PtxSpace::Const;

                uint32_t const_decl_align = 1u;
                if (st.mem.base_is_symbol && const_map.count(st.mem.base_reg)) {
                    plan.const_symbol = st.mem.base_reg;
                    plan.const_static_size = const_map[st.mem.base_reg].byte_size;
                    const_decl_align = const_map[st.mem.base_reg].align;
                } else if (addr_expr.prov == RegProvenanceKind::ConstAddr &&
                           !addr_expr.symbol_name.empty() && const_map.count(addr_expr.symbol_name)) {
                    plan.const_symbol = addr_expr.symbol_name;
                    plan.const_static_size = const_map[addr_expr.symbol_name].byte_size;
                    const_decl_align = const_map[addr_expr.symbol_name].align;
                }

                bool proven_const_safe = false;
                if (!is_write && cfg.enable_sace && space_form_ok && plan.const_static_size > 0) {
                    int64_t sz = static_cast<int64_t>(plan.const_static_size);
                    int64_t w = static_cast<int64_t>(st.mem.access_bytes);
                    const bool base_align_ok = (w <= 1) || (static_cast<int64_t>(const_decl_align) >= w);
                    if (st.mem.base_is_symbol) {
                        int64_t end_off = 0;
                        if (base_align_ok && st.mem.const_offset >= 0 &&
                            safe_add_i64(st.mem.const_offset, w, end_off) &&
                            end_off >= st.mem.const_offset && end_off <= sz &&
                            (w <= 1 || (st.mem.const_offset % w == 0))) {
                            proven_const_safe = true;
                        }
                    } else if (addr_expr.is_exact_const_offset && addr_expr.index_reg.empty() && !addr_expr.is_2d_index) {
                        int64_t off = 0, end_off = 0;
                        if (base_align_ok &&
                            safe_add_i64(addr_expr.byte_offset, st.mem.const_offset, off) &&
                            off >= 0 && safe_add_i64(off, w, end_off) &&
                            end_off >= off && end_off <= sz && (w <= 1 || (off % w == 0))) {
                            proven_const_safe = true;
                        }
                    } else if (addr_expr.has_const_range) {
                        int64_t lo = 0, hi0 = 0, hi = 0;
                        if (base_align_ok &&
                            safe_add_i64(addr_expr.min_val, st.mem.const_offset, lo) &&
                            safe_add_i64(addr_expr.max_val, st.mem.const_offset, hi0) &&
                            safe_add_i64(hi0, w, hi) &&
                            lo >= 0 && hi >= lo && hi <= sz &&
                            (w <= 1 || (static_cast<int64_t>(addr_expr.known_align_mult) >= w && (st.mem.const_offset % w == 0)))) {
                            proven_const_safe = true;
                        }
                    }
                }

                if (proven_const_safe) {
                    plan.decision = MemCheckDecision::EliminatedStaticConst;
                } else {
                    plan.decision = MemCheckDecision::DynamicProvenanceCheck;
                    res.dynamic_fast_checks++;
                }
                res.mem_plans[st.id] = plan;
                continue;
            }

            // Local Stack Memory Access (.local)
            if (eff_space == PtxSpace::Local) {
                res.total_local_mem_ops++;
                if (!cfg.enable_local_checks) continue;
                if (cfg.write_only_sfi && !is_write) continue;

                MemAccessPlan plan;
                plan.stmt_id = st.id;
                plan.kind = st.mem.kind;
                plan.space = PtxSpace::Local;

                uint32_t local_decl_align = 1u;
                if (st.mem.base_is_symbol && local_map.count(st.mem.base_reg)) {
                    plan.local_symbol = st.mem.base_reg;
                    plan.local_static_size = local_map[st.mem.base_reg].byte_size;
                    local_decl_align = local_map[st.mem.base_reg].align;
                } else if (addr_expr.prov == RegProvenanceKind::LocalStack &&
                           !addr_expr.symbol_name.empty() && local_map.count(addr_expr.symbol_name)) {
                    plan.local_symbol = addr_expr.symbol_name;
                    plan.local_static_size = local_map[addr_expr.symbol_name].byte_size;
                    local_decl_align = local_map[addr_expr.symbol_name].align;
                }

                bool proven_local_safe = false;
                uint64_t l_sz_u = plan.local_static_size;
                if (cfg.enable_sace && space_form_ok && l_sz_u > 0) {
                    int64_t sz = static_cast<int64_t>(l_sz_u);
                    int64_t w = static_cast<int64_t>(st.mem.access_bytes);
                    const bool base_align_ok = (w <= 1) || (static_cast<int64_t>(local_decl_align) >= w);
                    if (st.mem.base_is_symbol) {
                        int64_t end_off = 0;
                        if (base_align_ok && st.mem.const_offset >= 0 &&
                            safe_add_i64(st.mem.const_offset, w, end_off) &&
                            end_off >= st.mem.const_offset && end_off <= sz &&
                            (w <= 1 || (st.mem.const_offset % w == 0))) {
                            proven_local_safe = true;
                        }
                    } else if (addr_expr.is_exact_const_offset && addr_expr.index_reg.empty() && !addr_expr.is_2d_index) {
                        int64_t off = 0, end_off = 0;
                        if (base_align_ok &&
                            safe_add_i64(addr_expr.byte_offset, st.mem.const_offset, off) &&
                            off >= 0 && safe_add_i64(off, w, end_off) &&
                            end_off >= off && end_off <= sz && (w <= 1 || (off % w == 0))) {
                            proven_local_safe = true;
                        }
                    } else if (addr_expr.has_const_range) {
                        int64_t lo = 0, hi0 = 0, hi = 0;
                        if (base_align_ok &&
                            safe_add_i64(addr_expr.min_val, st.mem.const_offset, lo) &&
                            safe_add_i64(addr_expr.max_val, st.mem.const_offset, hi0) &&
                            safe_add_i64(hi0, w, hi) &&
                            lo >= 0 && hi >= lo && hi <= sz && w <= 1) {
                            proven_local_safe = true;
                        }
                    }
                }

                if (proven_local_safe) {
                    plan.decision = MemCheckDecision::EliminatedStaticLocal;
                    res.eliminated_static_local++;
                } else {
                    plan.decision = MemCheckDecision::DynamicProvenanceCheck;
                    res.dynamic_fast_checks++;
                }
                res.mem_plans[st.id] = plan;
                continue;
            }

            if (st.mem.kind == PtxMemKind::CpAsync) {
                res.total_global_mem_ops++;
                res.total_shared_mem_ops++;
                MemAccessPlan plan;
                plan.stmt_id = st.id;
                plan.kind = PtxMemKind::CpAsync;
                plan.space = PtxSpace::Global;
                plan.check_cp_src_global = st.mem.is_cp_s2g ? true : !cfg.write_only_sfi;

                // Resolve shared destination/source metadata + static & dynamic .shared SACE for cp.async [sh]
                if ((addr_expr.prov == RegProvenanceKind::SharedSymbol ||
                     addr_expr.prov == RegProvenanceKind::DynamicShared) &&
                    !addr_expr.symbol_name.empty()) {
                    plan.shared_symbol = addr_expr.symbol_name;
                    auto sit = shared_map.find(addr_expr.symbol_name);
                    if (sit != shared_map.end()) plan.shared_static_size = sit->second.byte_size;
                } else if (st.mem.base_is_symbol && shared_map.count(st.mem.base_reg)) {
                    plan.shared_symbol = st.mem.base_reg;
                    plan.shared_static_size = shared_map[st.mem.base_reg].byte_size;
                }

                // Resolve cp.async.bulk 4th operand [mbar] shared metadata
                if (st.mem.cp_has_mbar) {
                    plan.check_cp_mbar_shared = cfg.enable_shared_checks;
                    if (st.mem.cp_mbar_is_symbol && shared_map.count(st.mem.cp_mbar_reg)) {
                        plan.cp_mbar_symbol = st.mem.cp_mbar_reg;
                        plan.cp_mbar_static_size = shared_map[st.mem.cp_mbar_reg].byte_size;
                    } else if (!st.mem.cp_mbar_reg.empty()) {
                        auto mb_e = lookup_symbolic_expr(st.mem.cp_mbar_reg, exprs, shared_map);
                        if ((mb_e.prov == RegProvenanceKind::SharedSymbol ||
                             mb_e.prov == RegProvenanceKind::DynamicShared) &&
                            !mb_e.symbol_name.empty()) {
                            plan.cp_mbar_symbol = mb_e.symbol_name;
                            auto sit = shared_map.find(mb_e.symbol_name);
                            if (sit != shared_map.end()) plan.cp_mbar_static_size = sit->second.byte_size;
                        }
                    }
                    if (plan.check_cp_mbar_shared) res.dynamic_fast_checks++;
                }

                int64_t const_cp_bytes = 0;
                const bool cp_has_const_size = st.mem.cp_size_operand.empty() ||
                                               parse_ptx_int64(st.mem.cp_size_operand, const_cp_bytes);
                bool cp_has_dyn_src_size = false;
                const SelpZeroGuard* cp_selp_guard = nullptr;
                if (!st.mem.is_cp_bulk && !st.mem.cp_src_size_operand.empty()) {
                    int64_t const_src_sz = -1;
                    if (parse_ptx_int64(st.mem.cp_src_size_operand, const_src_sz) &&
                        const_src_sz >= 0 && const_src_sz <= static_cast<int64_t>(st.mem.access_bytes)) {
                        plan.cp_src_size_bounded = true;
                    } else {
                        auto sgit = sym.selp_cp_guards.find(st.mem.cp_src_size_operand);
                        if (sgit != sym.selp_cp_guards.end() && sgit->second.max_bytes <= st.mem.access_bytes) {
                            cp_selp_guard = &sgit->second;
                            plan.cp_src_size_bounded = true;
                            if (sgit->second.exact_non_zero && sgit->second.max_bytes == st.mem.access_bytes) {
                                plan.cp_src_size_exact_or_zero = true;
                            }
                        } else {
                            cp_has_dyn_src_size = true;
                        }
                    }
                }
                bool sh_proven_const = false;
                bool sh_proven_precond = false;
                int sh_precond_id = -1;
                if (cp_has_const_size && space_form_ok) {
                    const uint32_t cp_sh_align = st.mem.is_cp_bulk ? 16u : st.mem.access_bytes;
                    try_match_shared_sace(st, addr_expr, plan.shared_symbol, plan.shared_static_size,
                                          st.mem.access_bytes, cp_sh_align, bb.id, s,
                                          sh_proven_const, sh_proven_precond, sh_precond_id);
                }
                if (sh_proven_const) {
                    plan.check_cp_dst_shared = false;
                    res.eliminated_static_shared++;
                } else if (sh_proven_precond) {
                    plan.check_cp_dst_shared = false;
                    plan.cp_dst_sace_precond = true;
                    res.eliminated_static_shared++;
                } else {
                    plan.check_cp_dst_shared = cfg.enable_shared_checks;
                }

                auto cp_snap = sym.stmt_cpsrc_expr_snap.find(st.id);
                SymbolicExpr src_e = (cp_snap != sym.stmt_cpsrc_expr_snap.end())
                                         ? cp_snap->second
                                         : lookup_symbolic_expr(st.mem.cp_src_reg, exprs, shared_map);
                if (src_e.prov == RegProvenanceKind::ParamPtr && src_e.param_index >= 0) {
                    plan.ptr_param_index = src_e.param_index;
                    plan.addr_offset_align_mult = src_e.offset_align_mult;
                    res.used_ptr_params.insert(src_e.param_index);
                    bool cp_gl_sace = false;
                    if (plan.check_cp_src_global && cp_has_const_size && !cp_has_dyn_src_size) {
                        std::vector<DominatedGuard> igs;
                        if (!st.guard_pred.empty()) {
                            collect_guards(st.guard_pred, !st.guard_negated, igs, 0);
                        }
                        if (cp_selp_guard) {
                            for (const auto& pr : cp_selp_guard->preds) {
                                collect_guards(pr.first, pr.second, igs, 0);
                            }
                        }
                        int gl_ep_id = -1;
                        const uint32_t cp_gl_align = st.mem.is_cp_bulk ? 16u : st.mem.access_bytes;
                        cp_gl_sace = try_match_global_sace(
                            src_e, st.mem.cp_src_reg, st.mem.cp_src_offset, st.mem.access_bytes, cp_gl_align,
                            st.mem.is_cp_s2g, bb.id, s, igs, gl_ep_id);
                        if (cp_gl_sace) {
                            plan.entry_precond_id = gl_ep_id;
                            plan.cp_src_sace_precond = true;
                            plan.check_cp_src_global = false;
                            plan.decision = MemCheckDecision::EliminatedStaticAffine;
                            res.eliminated_static_affine++;
                        }
                    }
                    if (!cp_gl_sace) {
                        plan.decision = MemCheckDecision::DynamicProvenanceCheck;
                        if (plan.check_cp_src_global) {
                            res.fast_path_ptr_params.insert(src_e.param_index);
                            res.dynamic_fast_checks++;
                        }
                    }
                } else {
                    plan.decision = MemCheckDecision::DynamicArenaScanCheck;
                    if (plan.check_cp_src_global) res.dynamic_scan_checks++;
                }
                if (plan.check_cp_dst_shared) res.dynamic_fast_checks++;
                res.mem_plans[st.id] = plan;
                continue;
            }

            if (cfg.write_only_sfi && !is_write && !st.mem.is_wgmma) {
                if (eff_space == PtxSpace::Global) res.total_global_mem_ops++;
                else if (eff_space == PtxSpace::Shared) res.total_shared_mem_ops++;
                continue;
            }

            // Shared Memory Access
            if (eff_space == PtxSpace::Shared) {
                res.total_shared_mem_ops++;
                if (!cfg.enable_shared_checks) continue;

                MemAccessPlan plan;
                plan.stmt_id = st.id;
                plan.kind = st.mem.kind;
                plan.space = PtxSpace::Shared;

                if ((addr_expr.prov == RegProvenanceKind::SharedSymbol || addr_expr.prov == RegProvenanceKind::DynamicShared) &&
                    !addr_expr.symbol_name.empty()) {
                    plan.shared_symbol = addr_expr.symbol_name;
                    auto sit = shared_map.find(addr_expr.symbol_name);
                    if (sit != shared_map.end()) plan.shared_static_size = sit->second.byte_size;
                } else if (st.mem.base_is_symbol && shared_map.count(st.mem.base_reg)) {
                    plan.shared_symbol = st.mem.base_reg;
                    plan.shared_static_size = shared_map[st.mem.base_reg].byte_size;
                }

                bool proven_const_safe = false;
                bool proven_tid_precond = false;
                if (!st.mem.is_tma_tensor && !st.mem.is_wgmma && space_form_ok) {
                    try_match_shared_sace(st, addr_expr, plan.shared_symbol, plan.shared_static_size,
                                          st.mem.access_bytes, st.mem.access_bytes, bb.id, s,
                                          proven_const_safe, proven_tid_precond, plan.entry_precond_id);
                }

                if (proven_const_safe) {
                    plan.decision = MemCheckDecision::EliminatedStaticShared;
                    res.eliminated_static_shared++;
                } else if (proven_tid_precond) {
                    plan.decision = MemCheckDecision::EliminatedStaticAffine;
                    res.eliminated_static_shared++;
                } else {
                    plan.decision = MemCheckDecision::DynamicProvenanceCheck;
                    res.dynamic_fast_checks++;
                }
                res.mem_plans[st.id] = plan;
                continue;
            }

            // Global Memory Access
            res.total_global_mem_ops++;
            MemAccessPlan plan;
            plan.stmt_id = st.id;
            plan.kind = st.mem.kind;
            plan.space = PtxSpace::Global;
            plan.is_warp_uniform_addr = addr_expr.is_warp_uniform;

            if (st.mem.base_is_symbol && global_map.count(st.mem.base_reg)) {
                plan.global_symbol = st.mem.base_reg;
                plan.global_static_size = global_map[st.mem.base_reg].byte_size;
                plan.decision = MemCheckDecision::DynamicProvenanceCheck;
                res.dynamic_fast_checks++;
                res.mem_plans[st.id] = plan;
                continue;
            }
            if (addr_expr.prov == RegProvenanceKind::GlobalSymbol && !addr_expr.symbol_name.empty() &&
                global_map.count(addr_expr.symbol_name)) {
                plan.global_symbol = addr_expr.symbol_name;
                plan.global_static_size = global_map[addr_expr.symbol_name].byte_size;
                plan.decision = MemCheckDecision::DynamicProvenanceCheck;
                res.dynamic_fast_checks++;
                res.mem_plans[st.id] = plan;
                continue;
            }

            if (fn.is_entry && addr_expr.prov == RegProvenanceKind::ParamPtr && addr_expr.param_index >= 0) {
                plan.ptr_param_index = addr_expr.param_index;
                plan.addr_offset_align_mult = addr_expr.offset_align_mult;
                res.used_ptr_params.insert(addr_expr.param_index);

                std::vector<DominatedGuard> inst_guards;
                if (!st.guard_pred.empty()) {
                    collect_guards(st.guard_pred, !st.guard_negated, inst_guards, 0);
                }

                bool sace_matched = try_match_global_sace(
                    addr_expr, st.mem.base_is_symbol ? std::string() : st.mem.base_reg,
                    st.mem.const_offset, st.mem.access_bytes, st.mem.access_bytes,
                    is_write, bb.id, s, inst_guards, plan.entry_precond_id);

                if (sace_matched) {
                    plan.decision = MemCheckDecision::EliminatedStaticAffine;
                    res.eliminated_static_affine++;
                } else {
                    bool coalesced = false;
                    bool created_strided_leader = false;
                    // Soundness (W1): Both guard_pred AND base_reg must strictly dominate statement `s`
                    // (single-def alone is UNSOUND in loop blocks where a register is used before its sole def!).
                    const bool guard_stable = (st.guard_pred.empty() || reg_dom_stmt(st.guard_pred, bb.id, s));
                    if (cfg.enable_uniform_hoisting && !st.mem.base_is_symbol &&
                        reg_dom_stmt(st.mem.base_reg, bb.id, s) && guard_stable) {
                        auto stride_dom_leader = [&](const std::string& sreg) -> bool {
                            if (def_count[sreg] != 1) return false;
                            std::string rt = fn.reg_type_of(sreg);
                            if (rt.find("64") == std::string::npos) return false;
                            return reg_dom_stmt(sreg, bb.id, s);
                        };
                        auto scit = sym.strided_chain.find(st.mem.base_reg);
                        if (st.mem.const_offset == 0) {
                            if (scit != sym.strided_chain.end() && scit->second.step <= 1048576 &&
                                reg_dom_stmt(scit->second.root_reg, bb.id, s) &&
                                reg_dom_stmt(scit->second.stride_reg, bb.id, s)) {
                                CoalKey skey{scit->second.root_reg + "|" + scit->second.stride_reg,
                                             addr_expr.param_index, is_write, st.guard_pred, st.guard_negated};
                                for (auto& kv : bb_groups) {
                                    if (kv.first == skey && kv.second.is_strided_chain &&
                                        kv.second.access_bytes == st.mem.access_bytes) {
                                        auto& grp = kv.second;
                                        grp.max_stride_steps = std::max(grp.max_stride_steps, scit->second.step);
                                        grp.member_stmt_ids.push_back(st.id);
                                        plan.decision = MemCheckDecision::EliminatedCoalesced;
                                        plan.coalesced_leader_stmt = grp.leader_stmt_id;
                                        res.eliminated_coalesced++;
                                        coalesced = true;
                                        break;
                                    }
                                }
                            }
                            if (!coalesced) {
                                std::unordered_map<std::string, int> stride_counts;
                                std::string best_stride;
                                int best_cnt = 0;
                                for (const auto& kv_sc : sym.strided_chain) {
                                    if (kv_sc.second.root_reg == st.mem.base_reg &&
                                        kv_sc.second.step <= 1048576 &&
                                        stride_dom_leader(kv_sc.second.stride_reg)) {
                                        int c = ++stride_counts[kv_sc.second.stride_reg];
                                        if (c > best_cnt) {
                                            best_cnt = c;
                                            best_stride = kv_sc.second.stride_reg;
                                        }
                                    }
                                }
                                if (!best_stride.empty()) {
                                    CoalKey skey{st.mem.base_reg + "|" + best_stride,
                                                 addr_expr.param_index, is_write, st.guard_pred, st.guard_negated};
                                    CoalescedGroup grp;
                                    grp.leader_stmt_id = st.id;
                                    grp.base_reg = st.mem.base_reg;
                                    grp.ptr_param_index = addr_expr.param_index;
                                    grp.space = PtxSpace::Global;
                                    grp.is_write = is_write;
                                    grp.is_strided_chain = true;
                                    grp.stride_reg = best_stride;
                                    grp.max_stride_steps = 0;
                                    grp.access_bytes = st.mem.access_bytes;
                                    grp.member_stmt_ids.push_back(st.id);
                                    bb_groups.push_back({skey, grp});
                                    created_strided_leader = true;
                                }
                            }
                        }

                        if (!coalesced && !created_strided_leader) {
                            int64_t cur_end_off = 0;
                            const bool cur_end_safe =
                                safe_add_i64(st.mem.const_offset, static_cast<int64_t>(st.mem.access_bytes), cur_end_off) &&
                                cur_end_off >= st.mem.const_offset;
                            if (cur_end_safe) {
                                CoalKey key{st.mem.base_reg, addr_expr.param_index, is_write,
                                            st.guard_pred, st.guard_negated};
                                for (auto& kv : bb_groups) {
                                    if (kv.first == key && !kv.second.is_strided_chain) {
                                        auto& grp = kv.second;
                                        int64_t new_min = std::min(grp.min_offset, st.mem.const_offset);
                                        int64_t new_max = std::max(grp.max_end_offset, cur_end_off);
                                        uint64_t new_align = std::max<uint64_t>(grp.access_bytes, st.mem.access_bytes);
                                        // Guard against signed 64-bit subtraction overflow in span or alignment delta!
                                        uint64_t span_u = static_cast<uint64_t>(new_max) - static_cast<uint64_t>(new_min);
                                        uint64_t st_delta_u = static_cast<uint64_t>(st.mem.const_offset) - static_cast<uint64_t>(new_min);
                                        uint64_t grp_delta_u = static_cast<uint64_t>(grp.min_offset) - static_cast<uint64_t>(new_min);
                                        if (span_u <= static_cast<uint64_t>(INT64_MAX) &&
                                            (st.mem.access_bytes <= 1 || (st_delta_u % static_cast<uint64_t>(st.mem.access_bytes) == 0ULL)) &&
                                            (grp.access_bytes <= 1 || (grp_delta_u % static_cast<uint64_t>(grp.access_bytes) == 0ULL))) {
                                            grp.min_offset = new_min;
                                            grp.access_bytes = new_align;
                                            grp.max_end_offset = new_max;
                                            grp.member_stmt_ids.push_back(st.id);
                                            plan.decision = MemCheckDecision::EliminatedCoalesced;
                                            plan.coalesced_leader_stmt = grp.leader_stmt_id;
                                            res.eliminated_coalesced++;
                                            coalesced = true;
                                            break;
                                        }
                                    }
                                }
                                if (!coalesced) {
                                    CoalescedGroup grp;
                                    grp.leader_stmt_id = st.id;
                                    grp.base_reg = st.mem.base_reg;
                                    grp.ptr_param_index = addr_expr.param_index;
                                    grp.space = PtxSpace::Global;
                                    grp.is_write = is_write;
                                    grp.min_offset = st.mem.const_offset;
                                    grp.max_end_offset = cur_end_off;
                                    grp.access_bytes = st.mem.access_bytes;
                                    grp.member_stmt_ids.push_back(st.id);
                                    bb_groups.push_back({key, grp});
                                }
                            }
                        }
                    }
                    if (!coalesced) {
                        plan.decision = MemCheckDecision::DynamicProvenanceCheck;
                        res.fast_path_ptr_params.insert(addr_expr.param_index);
                        res.dynamic_fast_checks++;
                    }
                }
            } else {
                plan.decision = MemCheckDecision::DynamicArenaScanCheck;
                res.dynamic_scan_checks++;
            }

            res.mem_plans[st.id] = plan;
        }

        for (auto& kv : bb_groups) {
            if (kv.second.member_stmt_ids.size() >= 2) {
                res.coalesced_groups[kv.second.leader_stmt_id] = std::move(kv.second);
            }
        }
    }

    // Stage 4: Natural Loops (including properly nested counted loops)
    if (cfg.enable_loop_watchdog) {
        auto is_subset = [](const std::unordered_set<int>& a, const std::unordered_set<int>& b) {
            if (a.size() > b.size()) return false;
            for (int x : a) {
                if (!b.count(x)) return false;
            }
            return true;
        };
        auto loop_self_finite = [&](const NaturalLoop& l) {
            return l.has_proven_finite_bound || (fn.is_entry && l.has_host_finite_precond && l.iv_finite_param_upper >= 0);
        };

        auto const_loop_trips = [](const NaturalLoop& l) -> int64_t {
            if (!l.has_proven_finite_bound) return -1;
            if (l.iv_exact_const_trips > 0) return l.iv_exact_const_trips;
            if (l.iv_is_shl_or_shr) return 64;
            if (l.iv_has_const_upper && l.iv_step > 0 && l.iv_const_upper >= l.iv_init) {
                return std::max<int64_t>(1, (l.iv_const_upper - l.iv_init + l.iv_step - 1) / l.iv_step);
            }
            return std::max<int64_t>(1, l.iv_init > 0 ? l.iv_init : 64);
        };

        auto sat_mul = [](int64_t a, int64_t b) -> int64_t {
            if (a <= 0 || b <= 0) return 1000000000LL;
            if (a > 1000000000LL / b) return 1000000000LL;
            return a * b;
        };
        auto sat_add = [](int64_t a, int64_t b) -> int64_t {
            if (a < 0 || b < 0) return 1000000000LL;
            if (a > 1000000000LL - b) return 1000000000LL;
            return a + b;
        };

        const size_t nl = natural_loops.size();
        std::vector<int> loop_parent(nl, -1);
        std::vector<std::vector<int>> loop_children(nl);
        std::vector<bool> loop_improper(nl, false);
        std::vector<bool> loop_is_param(nl, false);
        std::vector<bool> loop_has_call(nl, false);
        std::vector<int64_t> loop_body_weight(nl, 1);

        for (size_t li = 0; li < nl; ++li) {
            const auto& lp = natural_loops[li];
            loop_is_param[li] = (fn.is_entry && lp.has_host_finite_precond && lp.iv_finite_param_upper >= 0);
            if (lp.is_irreducible || lp.is_multi_latch) {
                loop_improper[li] = true;
            }
            int best_p = -1;
            size_t best_p_sz = SIZE_MAX;
            for (size_t lj = 0; lj < nl; ++lj) {
                if (li == lj) continue;
                const auto& other = natural_loops[lj];
                bool shares_any = false;
                for (int b_id : lp.body_blocks) {
                    if (other.body_blocks.count(b_id)) {
                        shares_any = true;
                        break;
                    }
                }
                if (!shares_any) continue;
                if (lp.header_block == other.header_block ||
                    lp.latch_branch_stmt == other.latch_branch_stmt ||
                    (!lp.iv_reg.empty() && lp.iv_reg == other.iv_reg) ||
                    (!is_subset(lp.body_blocks, other.body_blocks) && !is_subset(other.body_blocks, lp.body_blocks))) {
                    loop_improper[li] = true;
                    break;
                }
                if (other.body_blocks.count(lp.header_block) &&
                    is_subset(lp.body_blocks, other.body_blocks) &&
                    other.body_blocks.size() > lp.body_blocks.size()) {
                    if (other.body_blocks.size() < best_p_sz) {
                        best_p_sz = other.body_blocks.size();
                        best_p = static_cast<int>(lj);
                    }
                }
            }
            loop_parent[li] = best_p;
        }
        for (size_t li = 0; li < nl; ++li) {
            if (loop_parent[li] >= 0) {
                loop_children[loop_parent[li]].push_back(static_cast<int>(li));
            }
        }
        // Compute own-body instruction weight & detect any .func call per loop
        // (prevents unrolled giant-body and call-amplified loop DoS)
        for (size_t li = 0; li < nl; ++li) {
            std::unordered_set<int> child_blocks;
            for (int c : loop_children[li]) {
                child_blocks.insert(natural_loops[c].body_blocks.begin(), natural_loops[c].body_blocks.end());
            }
            int64_t own_insts = 0;
            for (int b_id : natural_loops[li].body_blocks) {
                if (b_id >= 0 && b_id < static_cast<int>(fn.blocks.size())) {
                    const auto& bb = fn.blocks[b_id];
                    for (int s = bb.start_stmt; s < bb.end_stmt; ++s) {
                        if (fn.stmts[s].kind == PtxStmtKind::Instruction) {
                            if (fn.stmts[s].is_call) loop_has_call[li] = true;
                            if (!child_blocks.count(b_id)) ++own_insts;
                        }
                    }
                }
            }
            loop_body_weight[li] = std::max<int64_t>(1, (own_insts + 63) / 64);
        }

        // Collect all top-level loop roots and classify each maximal loop nest atomically
        std::vector<int> top_roots;
        for (size_t li = 0; li < nl; ++li) {
            if (loop_parent[li] < 0) top_roots.push_back(static_cast<int>(li));
        }

        auto collect_subtree = [&](int root, std::vector<int>& out_nodes) {
            std::vector<int> stk = {root};
            while (!stk.empty()) {
                int u = stk.back();
                stk.pop_back();
                out_nodes.push_back(u);
                for (int c : loop_children[u]) stk.push_back(c);
            }
        };

        // Recursive tree-accurate constant work multiplier for a loop node:
        // multiplies nested constant loop trips and sums sequential sibling subtrees.
        std::function<int64_t(int)> calc_const_work = [&](int u) -> int64_t {
            const auto& lp = natural_loops[u];
            int64_t self_ct = (!loop_is_param[u] && lp.has_proven_finite_bound) ? const_loop_trips(lp) : 1;
            int64_t child_sum = 0;
            for (int c : loop_children[u]) {
                child_sum = sat_add(child_sum, calc_const_work(c));
            }
            int64_t body_plus_children = std::max<int64_t>(loop_body_weight[u], sat_add(loop_body_weight[u], child_sum));
            return sat_mul(self_ct, body_plus_children);
        };

        // Build sound s32 wrap-guard upper bound (`iv_init + max_step + cmp_neg_bias <= INT32_MAX`)
        // so bottom-tested loops can NEVER wrap past INT32_MAX to INT32_MIN on iteration 0!
        auto build_loop_wrap_ub = [&](const NaturalLoop& lp, S32UpperBound& out_ub) -> bool {
            // Soundness (W1.1): never certify finite loop wrap bounds on sub-32-bit or float IVs.
            if (!lp.iv_reg.empty()) {
                std::string rt = fn.reg_type_of(lp.iv_reg);
                if (!rt.empty() &&
                    rt != ".s32" && rt != ".u32" && rt != ".b32" &&
                    rt != ".s64" && rt != ".u64" && rt != ".b64") {
                    return false;
                }
            }
            if (lp.iv_is_shl_or_shr) {
                out_ub = lp.iv_init_s32_ub;
                return true;
            }
            if (!lp.iv_init_s32_ub.valid) return false;
            if (lp.iv_grid_stride_axis >= 0) {
                if (lp.iv_cmp_neg_bias > 0x3FFFFFFFULL) return false;
                S32UpperBound step_ub;
                step_ub.valid = true;
                if (lp.iv_grid_stride_axis == 0) step_ub.ub_gx_bx = 1;
                else if (lp.iv_grid_stride_axis == 1) step_ub.ub_gy_by = 1;
                else step_ub.ub_gz_bz = 1;
                step_ub.ub_const = lp.iv_cmp_neg_bias;
                out_ub = s32_ub_add(lp.iv_init_s32_ub, step_ub);
                return out_ub.valid;
            }
            uint64_t max_step = 1ULL;
            if (lp.iv_step > 0) max_step = std::max<uint64_t>(max_step, static_cast<uint64_t>(lp.iv_step));
            if (lp.iv_max_step > 0) max_step = std::max<uint64_t>(max_step, lp.iv_max_step);
            if (max_step > 0x3FFFFFFFULL || lp.iv_cmp_neg_bias > 0x3FFFFFFFULL) return false;
            out_ub = s32_ub_add(lp.iv_init_s32_ub, s32_ub_const(max_step + lp.iv_cmp_neg_bias));
            if (!out_ub.valid) return false;
            if (out_ub.is_pure_const() && out_ub.ub_const > 2147483647ULL) return false;
            return true;
        };

        // Default every loop to instrumented (has_host_finite_precond = false); promote ONLY proven nests
        std::vector<bool> loop_promoted(nl, false);
        int64_t total_pure_const_work = 0;
        std::vector<int> pure_const_nodes;
        std::vector<S32UpperBound> pure_const_wrap_ubs;
        const int64_t num_top_nests = std::max<int64_t>(1, static_cast<int64_t>(top_roots.size()));

        for (int root : top_roots) {
            std::vector<int> sub;
            collect_subtree(root, sub);
            bool nest_ok = cfg.enable_sace && fn.is_entry;
            std::vector<int> param_nodes;
            std::vector<S32UpperBound> nest_wrap_ubs;
            for (int u : sub) {
                if (loop_improper[u] || loop_has_call[u] || !loop_self_finite(natural_loops[u])) {
                    nest_ok = false;
                    break;
                }
                S32UpperBound wub;
                if (!build_loop_wrap_ub(natural_loops[u], wub)) {
                    nest_ok = false;
                    break;
                }
                if (wub.valid && !wub.is_pure_const()) {
                    nest_wrap_ubs.push_back(wub);
                }
                if (loop_is_param[u]) param_nodes.push_back(u);
            }
            if (!nest_ok || param_nodes.size() >= 4) continue;

            const int64_t nest_const_work = calc_const_work(root);
            if (param_nodes.empty()) {
                // Case 1 (Pure constant loop nest): NEVER silently skip! Enforce total_ctas * sum(const_work) <= 64M!
                if (nest_const_work <= 65536) {
                    total_pure_const_work = sat_add(total_pure_const_work, nest_const_work);
                    for (int u : sub) pure_const_nodes.push_back(u);
                    for (const auto& wub : nest_wrap_ubs) pure_const_wrap_ubs.push_back(wub);
                }
            } else if (param_nodes.size() == 1) {
                // Case 2 (Single param loop + optional enclosed/enclosing constant loops):
                // Enforce total_ctas * const_work * trips(param) <= 64M identically on host & device!
                const int p1_node = param_nodes[0];
                const auto& lp1 = natural_loops[p1_node];
                uint64_t cap1 = 0ULL;
                if (lp1.iv_grid_stride_axis >= 0) {
                    cap1 = (nest_const_work <= 512) ? 2147483647ULL : 0ULL;
                } else if (lp1.iv_is_shl_or_shr) {
                    cap1 = (nest_const_work <= 512) ? 65536ULL : 0ULL;
                } else if (sub.size() == 1) {
                    cap1 = (nest_const_work <= 64) ? 262144ULL : ((nest_const_work <= 512) ? 2048ULL : 0ULL);
                } else {
                    cap1 = (nest_const_work <= 1024) ? 2048ULL : 0ULL;
                }
                if (cap1 > 0ULL) {
                    for (const auto& wub : nest_wrap_ubs) {
                        preconds.add_no_s32_overflow(wub);
                    }
                    const uint64_t step1 = (lp1.iv_step > 1 && !lp1.iv_is_shl_or_shr)
                                               ? static_cast<uint64_t>(lp1.iv_step)
                                               : 1ULL;
                    const uint64_t eff_cmult = static_cast<uint64_t>(sat_mul(nest_const_work, num_top_nests));
                    preconds.add_loop_finite(
                        lp1.iv_finite_param_upper, cap1, step1, lp1.iv_cmp_neg_bias, lp1.iv_is_shl_or_shr,
                        -1, 0ULL, 1ULL, 0ULL, false, eff_cmult,
                        lp1.iv_grid_stride_axis, -1);
                    for (int u : sub) loop_promoted[u] = true;
                }
            } else if (param_nodes.size() == 2) {
                // Case 3 (2-level param loop nest):
                // Enforce combined PRODUCT total_ctas * const_work * trips(p1) * trips(p2) <= 64M!
                const int p1_node = param_nodes[0];
                const int p2_node = param_nodes[1];
                const auto& lp1 = natural_loops[p1_node];
                const auto& lp2 = natural_loops[p2_node];
                if (nest_const_work <= 16) {
                    for (const auto& wub : nest_wrap_ubs) {
                        preconds.add_no_s32_overflow(wub);
                    }
                    const uint64_t step1 = (lp1.iv_step > 1 && !lp1.iv_is_shl_or_shr)
                                               ? static_cast<uint64_t>(lp1.iv_step)
                                               : 1ULL;
                    const uint64_t step2 = (lp2.iv_step > 1 && !lp2.iv_is_shl_or_shr)
                                               ? static_cast<uint64_t>(lp2.iv_step)
                                               : 1ULL;
                    const uint64_t eff_cmult = static_cast<uint64_t>(sat_mul(nest_const_work, num_top_nests));
                    preconds.add_loop_finite(
                        lp1.iv_finite_param_upper, (lp1.iv_grid_stride_axis >= 0) ? 2147483647ULL : 256ULL,
                        step1, lp1.iv_cmp_neg_bias, lp1.iv_is_shl_or_shr,
                        lp2.iv_finite_param_upper, (lp2.iv_grid_stride_axis >= 0) ? 2147483647ULL : 256ULL,
                        step2, lp2.iv_cmp_neg_bias, lp2.iv_is_shl_or_shr,
                        eff_cmult, lp1.iv_grid_stride_axis, lp2.iv_grid_stride_axis);
                    for (int u : sub) loop_promoted[u] = true;
                }
            } else if (param_nodes.size() == 3) {
                // Case 4 (3-level param loop nest, e.g. Conv2D in_ch x ky x kx):
                // Enforce combined PRODUCT total_ctas * const_work * trips(p1) * trips(p2) * trips(p3) <= 64M!
                const auto& lp1 = natural_loops[param_nodes[0]];
                const auto& lp2 = natural_loops[param_nodes[1]];
                const auto& lp3 = natural_loops[param_nodes[2]];
                if (nest_const_work <= 8) {
                    for (const auto& wub : nest_wrap_ubs) {
                        preconds.add_no_s32_overflow(wub);
                    }
                    const uint64_t step1 = (lp1.iv_step > 1 && !lp1.iv_is_shl_or_shr) ? static_cast<uint64_t>(lp1.iv_step) : 1ULL;
                    const uint64_t step2 = (lp2.iv_step > 1 && !lp2.iv_is_shl_or_shr) ? static_cast<uint64_t>(lp2.iv_step) : 1ULL;
                    const uint64_t step3 = (lp3.iv_step > 1 && !lp3.iv_is_shl_or_shr) ? static_cast<uint64_t>(lp3.iv_step) : 1ULL;
                    const uint64_t eff_cmult = static_cast<uint64_t>(sat_mul(nest_const_work, num_top_nests));
                    preconds.add_loop_finite(
                        lp1.iv_finite_param_upper, (lp1.iv_grid_stride_axis >= 0) ? 2147483647ULL : 256ULL,
                        step1, lp1.iv_cmp_neg_bias, lp1.iv_is_shl_or_shr,
                        lp2.iv_finite_param_upper, (lp2.iv_grid_stride_axis >= 0) ? 2147483647ULL : 256ULL,
                        step2, lp2.iv_cmp_neg_bias, lp2.iv_is_shl_or_shr,
                        eff_cmult, lp1.iv_grid_stride_axis, lp2.iv_grid_stride_axis,
                        lp3.iv_finite_param_upper, (lp3.iv_grid_stride_axis >= 0) ? 2147483647ULL : 256ULL,
                        step3, lp3.iv_cmp_neg_bias, lp3.iv_is_shl_or_shr,
                        lp3.iv_grid_stride_axis);
                    for (int u : sub) loop_promoted[u] = true;
                }
            }
        }

        if (!pure_const_nodes.empty() && total_pure_const_work > 0 && total_pure_const_work <= 65536) {
            for (const auto& wub : pure_const_wrap_ubs) {
                preconds.add_no_s32_overflow(wub);
            }
            preconds.add_loop_finite(
                -1, 0ULL, 1ULL, 0ULL, false,
                -1, 0ULL, 1ULL, 0ULL, false,
                static_cast<uint64_t>(total_pure_const_work));
            for (int u : pure_const_nodes) loop_promoted[u] = true;
        }

        for (size_t li = 0; li < nl; ++li) {
            auto& lp = natural_loops[li];
            lp.has_host_finite_precond = loop_promoted[li];
            res.loops.push_back(lp);
            if (!lp.has_host_finite_precond) {
                res.instrumented_loop_backedges++;
            }
        }
    }

    // Stage 5: Barrier Uniformity & CTA-Uniform Hardware-Reduction Watchdog Eligibility
    {
        auto block_uniform = compute_cta_uniform_blocks(fn, exprs);
        // Soundness: prove that `lbr.guard_pred` is a PURE deterministic CTA-uniform function of
        // `.param`/`.const` loads, CTA-uniform special registers (%ctaid/%ntid/%nctaid), and pure ALU
        // (ZERO global/shared/local loads, ZERO atomics/calls/timers/predicated-divergent defs), with
        // at least one in-loop pure-ALU induction update and ZERO divergent early exits in the loop!
        auto is_pure_det_cta_slice = [&](const std::string& root_reg, const NaturalLoop& lp, bool& out_has_inloop_alu) -> bool {
            out_has_inloop_alu = false;
            std::vector<std::string> worklist;
            std::unordered_set<std::string> visited;
            auto enqueue = [&](const std::string& tok) -> bool {
                std::string t = trim_ws(tok);
                if (t.empty()) return true;
                if (t[0] == '!') t = trim_ws(t.substr(1));
                if (t.empty() || t[0] != '%') return true; // constant literal
                if (is_special_cta_uniform_nonneg(t)) return true;
                if (is_special_thread_varying(t)) return false;
                // Any other unknown special register (%clock, %clock64, %globaltimer, %smid, etc.)
                if (reg_def_stmts_in_bb.find(t) == reg_def_stmts_in_bb.end()) return false;
                if (visited.insert(t).second) {
                    if (visited.size() > 32) return false;
                    worklist.push_back(t);
                }
                return true;
            };
            if (!enqueue(root_reg)) return false;
            for (size_t wi = 0; wi < worklist.size(); ++wi) {
                const std::string& r = worklist[wi];
                auto it = reg_def_stmts_in_bb.find(r);
                if (it == reg_def_stmts_in_bb.end()) return false;
                for (const auto& kv : it->second) {
                    const int dbb = kv.first;
                    if (dbb < 0 || dbb >= static_cast<int>(block_uniform.size()) || !block_uniform[dbb]) {
                        return false;
                    }
                    const bool in_lp = (lp.body_blocks.count(dbb) > 0);
                    for (int sid : kv.second) {
                        const auto& ds = fn.stmts[sid];
                        if (ds.kind != PtxStmtKind::Instruction || ds.is_call || is_inherently_non_uniform_inst(ds)) {
                            return false;
                        }
                        if (!ds.guard_pred.empty()) {
                            auto gpit = exprs.find(ds.guard_pred);
                            if (gpit == exprs.end() || !gpit->second.is_cta_uniform) return false;
                            if (!enqueue(ds.guard_pred)) return false;
                        }
                        if (ds.mem.kind != PtxMemKind::None) {
                            // ONLY immutable .param / .const loads are deterministic across all threads & iterations!
                            if (ds.mem.kind != PtxMemKind::Load ||
                                (ds.mem.space != PtxSpace::Param && ds.mem.space != PtxSpace::Const)) {
                                return false;
                            }
                            for (const auto& u : ds.uses) {
                                if (!enqueue(u)) return false;
                            }
                            continue;
                        }
                        const std::string& op = ds.base_opcode;
                        const bool ok_alu = (op == "add" || op == "sub" || op == "mul" || op == "mad" ||
                                             op == "div" || op == "rem" || op == "shl" || op == "shr" ||
                                             op == "and" || op == "or"  || op == "xor" || op == "not" ||
                                             op == "neg" || op == "abs" || op == "min" || op == "max" ||
                                             op == "mov" || op == "cvt" || op == "selp" || op == "setp" ||
                                             op == "bfe" || op == "bfi");
                        if (!ok_alu) return false;
                        if (in_lp && op != "setp") out_has_inloop_alu = true;
                        for (const auto& u : ds.uses) {
                            if (!enqueue(u)) return false;
                        }
                    }
                }
            }
            return true;
        };

        bool all_active_wd_uni = true;
        bool all_wd_uni = true;
        for (auto& lp : res.loops) {
            bool uni_wd = false;
            if (fn.is_entry && !lp.is_irreducible && !lp.is_multi_latch &&
                lp.header_block >= 0 && lp.header_block < static_cast<int>(block_uniform.size()) &&
                lp.latch_block >= 0 && lp.latch_block < static_cast<int>(block_uniform.size()) &&
                block_uniform[lp.header_block] && block_uniform[lp.latch_block] &&
                lp.latch_branch_stmt >= 0 && lp.latch_branch_stmt < static_cast<int>(fn.stmts.size())) {
                // Reject any loop containing a divergent predicated ret/exit/trap/assert anywhere in its body!
                bool body_has_div_exit = false;
                for (int bbid : lp.body_blocks) {
                    const auto& blk = fn.blocks[bbid];
                    for (int si = blk.start_stmt; si < blk.end_stmt; ++si) {
                        const auto& st = fn.stmts[si];
                        if (st.kind == PtxStmtKind::Instruction &&
                            (st.is_ret_or_exit || st.is_trap_or_brkpt || st.is_assertfail_call)) {
                            if (st.guard_pred.empty()) {
                                if (!block_uniform[bbid]) { body_has_div_exit = true; break; }
                            } else {
                                auto gpit = exprs.find(st.guard_pred);
                                if (!block_uniform[bbid] || gpit == exprs.end() || !gpit->second.is_cta_uniform) {
                                    body_has_div_exit = true;
                                    break;
                                }
                            }
                        }
                    }
                    if (body_has_div_exit) break;
                }
                const auto& lbr = fn.stmts[lp.latch_branch_stmt];
                if (!body_has_div_exit && !lbr.is_brx_idx && !lbr.guard_pred.empty()) {
                    auto pit = exprs.find(lbr.guard_pred);
                    auto pdit = sym.pred_defs.find(lbr.guard_pred);
                    if (pit != exprs.end() && pit->second.is_cta_uniform && pdit != sym.pred_defs.end()) {
                        bool has_inloop_alu = false;
                        if (is_pure_det_cta_slice(lbr.guard_pred, lp, has_inloop_alu) && has_inloop_alu) {
                            bool enclosing_ok = true;
                            for (const auto& other : res.loops) {
                                if (!other.body_blocks.count(lp.latch_block)) continue;
                                if (other.is_irreducible || other.is_multi_latch) { enclosing_ok = false; break; }
                                const auto& olbr = fn.stmts[other.latch_branch_stmt];
                                if (olbr.is_brx_idx) { enclosing_ok = false; break; }
                                if (!olbr.guard_pred.empty()) {
                                    auto opit = exprs.find(olbr.guard_pred);
                                    if (opit == exprs.end() || !opit->second.is_cta_uniform) {
                                        enclosing_ok = false;
                                        break;
                                    }
                                }
                            }
                            uni_wd = enclosing_ok;
                        }
                    }
                }
            }
            lp.is_cta_uniform_counted_wd = uni_wd;
            if (!uni_wd) {
                all_wd_uni = false;
                if (!lp.has_host_finite_precond) {
                    all_active_wd_uni = false;
                }
            }
        }
        res.all_active_wd_loops_cta_uniform = all_active_wd_uni;
        res.all_loops_cta_uniform_wd = all_wd_uni;
    }

    const bool has_async_warp_abort =
        (cfg.enable_loop_watchdog && res.instrumented_loop_backedges > 0 && !res.all_active_wd_loops_cta_uniform) ||
        res.has_assert_or_trap;
    analyze_function_barriers(fn, cfg, natural_loops, exprs, res, has_async_warp_abort);

    if (fn.is_entry && res.needs_full_warps_precond) {
        EntryPrecondition fw;
        fw.kind = EntryPrecondKind::FullWarps;
        res.entry_preconditions.push_back(fw);
    }
    if (fn.is_entry && res.needs_full_warpgroups128_precond) {
        EntryPrecondition fwg;
        fwg.kind = EntryPrecondKind::FullWarpgroups128;
        res.entry_preconditions.push_back(fwg);
    }

    return res;
}

} // namespace kernelguard
