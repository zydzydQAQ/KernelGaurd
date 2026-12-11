#pragma once

#include "kernelguard/ptx_rewriter.hpp"
#include "ptx_ir_internal.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <ostream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace kernelguard {

enum class RegProvenanceKind {
    Unknown,
    ParamPtr,
    GlobalSymbol,
    SharedSymbol,
    DynamicShared,
    LocalStack,
    ConstAddr
};

// Explicit PTX address-space encoding form: prevents conflating state-space offsets
// (e.g. `mov.u64 %rd, sbuf` / `cvta.to.shared`) with 64-bit generic VAs (`cvta.shared`).
enum class AddrSpaceForm {
    Unknown,
    StateSpaceSpecific,
    Generic
};

constexpr int KG_MAX_PROD_FACTORS = 5;
constexpr int KG_FACTOR_NCT_X = -2;
constexpr int KG_FACTOR_NCT_Y = -3;
constexpr int KG_FACTOR_NCT_Z = -4;
constexpr int KG_FACTOR_NTD_X = -5;
constexpr int KG_FACTOR_NTD_Y = -6;
constexpr int KG_FACTOR_NTD_Z = -7;
inline int kg_const_factor(int64_t c) { return -100 - static_cast<int>(c); }

// Sound linear upper bound proving a 32-bit signed expression is non-negative and cannot wrap >= 2^31:
//   val <= ub_const + ub_gx*gridDim.x + ... + ub_gx_bx*(gridDim.x*blockDim.x) + ... + param_scale*param[param_index]
//   OR standalone N-factor product prod(prod_factors[0..prod_count-1]) <= INT32_MAX.
// When `valid == true` and verified <= INT32_MAX by CanonicalCheckKind::NoS32Overflow, signed 32-bit arithmetic cannot wrap negative!
struct S32UpperBound {
    bool valid = false;
    uint64_t ub_const = 0;
    uint64_t ub_gx = 0;
    uint64_t ub_gy = 0;
    uint64_t ub_gz = 0;
    uint64_t ub_bx = 0;
    uint64_t ub_by = 0;
    uint64_t ub_bz = 0;
    uint64_t ub_gx_bx = 0;
    uint64_t ub_gy_by = 0;
    uint64_t ub_gz_bz = 0;
    int param_index = -1;
    uint64_t param_scale = 0;
    int prod_factors[KG_MAX_PROD_FACTORS] = {-1, -1, -1, -1, -1};
    int prod_count = 0; // Standalone product of 2..5 factors <= INT32_MAX (mutually exclusive with param_index)
    int req_pos_params[KG_MAX_PROD_FACTORS] = {-1, -1, -1, -1, -1};
    int req_pos_count = 0;

    bool add_req_pos(int p) {
        if (p < 0) return true;
        for (int i = 0; i < req_pos_count; ++i) {
            if (req_pos_params[i] == p) return true;
        }
        if (req_pos_count >= KG_MAX_PROD_FACTORS) return false;
        req_pos_params[req_pos_count++] = p;
        return true;
    }

    bool merge_req_pos_from(const S32UpperBound& o) {
        for (int i = 0; i < o.req_pos_count; ++i) {
            if (!add_req_pos(o.req_pos_params[i])) return false;
        }
        return true;
    }

    bool is_pure_const() const {
        return valid && ub_gx == 0 && ub_gy == 0 && ub_gz == 0 &&
               ub_bx == 0 && ub_by == 0 && ub_bz == 0 &&
               ub_gx_bx == 0 && ub_gy_by == 0 && ub_gz_bz == 0 &&
               param_index < 0 && prod_count == 0 && req_pos_count == 0;
    }

    bool operator==(const S32UpperBound& o) const {
        if (valid != o.valid || ub_const != o.ub_const ||
            ub_gx != o.ub_gx || ub_gy != o.ub_gy || ub_gz != o.ub_gz ||
            ub_bx != o.ub_bx || ub_by != o.ub_by || ub_bz != o.ub_bz ||
            ub_gx_bx != o.ub_gx_bx || ub_gy_by != o.ub_gy_by || ub_gz_bz != o.ub_gz_bz ||
            param_index != o.param_index || param_scale != o.param_scale ||
            prod_count != o.prod_count || req_pos_count != o.req_pos_count) {
            return false;
        }
        for (int i = 0; i < prod_count; ++i) {
            if (prod_factors[i] != o.prod_factors[i]) return false;
        }
        for (int i = 0; i < req_pos_count; ++i) {
            if (req_pos_params[i] != o.req_pos_params[i]) return false;
        }
        return true;
    }
};

inline S32UpperBound s32_ub_const(uint64_t c) {
    S32UpperBound u;
    if (c <= 2147483647ULL) {
        u.valid = true;
        u.ub_const = c;
    }
    return u;
}

inline S32UpperBound s32_ub_add(const S32UpperBound& a, const S32UpperBound& b) {
    S32UpperBound out;
    if (!a.valid || !b.valid || a.prod_count > 0 || b.prod_count > 0) return out;
    constexpr uint64_t LIM = 2147483647ULL;
    auto sadd = [](uint64_t x, uint64_t y, uint64_t& dst) -> bool {
        if (x > LIM || y > LIM - x) return false;
        dst = x + y;
        return true;
    };
    if (!out.merge_req_pos_from(a) || !out.merge_req_pos_from(b)) return S32UpperBound{};
    if (a.param_index >= 0 && b.param_index >= 0) {
        if (a.param_index != b.param_index) return S32UpperBound{};
        out.param_index = a.param_index;
        if (!sadd(a.param_scale, b.param_scale, out.param_scale)) return S32UpperBound{};
    } else if (a.param_index >= 0) {
        out.param_index = a.param_index;
        out.param_scale = a.param_scale;
    } else if (b.param_index >= 0) {
        out.param_index = b.param_index;
        out.param_scale = b.param_scale;
    }
    if (!sadd(a.ub_const, b.ub_const, out.ub_const) ||
        !sadd(a.ub_gx, b.ub_gx, out.ub_gx) ||
        !sadd(a.ub_gy, b.ub_gy, out.ub_gy) ||
        !sadd(a.ub_gz, b.ub_gz, out.ub_gz) ||
        !sadd(a.ub_bx, b.ub_bx, out.ub_bx) ||
        !sadd(a.ub_by, b.ub_by, out.ub_by) ||
        !sadd(a.ub_bz, b.ub_bz, out.ub_bz) ||
        !sadd(a.ub_gx_bx, b.ub_gx_bx, out.ub_gx_bx) ||
        !sadd(a.ub_gy_by, b.ub_gy_by, out.ub_gy_by) ||
        !sadd(a.ub_gz_bz, b.ub_gz_bz, out.ub_gz_bz)) {
        return S32UpperBound{};
    }
    out.valid = true;
    return out;
}

inline S32UpperBound s32_ub_scale(const S32UpperBound& a, uint64_t k) {
    S32UpperBound out;
    if (!a.valid || a.prod_count > 0) return out;
    if (!out.merge_req_pos_from(a)) return S32UpperBound{};
    if (k == 0) {
        out.valid = true;
        return out;
    }
    constexpr uint64_t LIM = 2147483647ULL;
    auto smul = [&](uint64_t x, uint64_t& dst) -> bool {
        if (x == 0) { dst = 0; return true; }
        if (x > LIM / k) return false;
        dst = x * k;
        return true;
    };
    out.param_index = a.param_index;
    if (!smul(a.ub_const, out.ub_const) ||
        !smul(a.ub_gx, out.ub_gx) ||
        !smul(a.ub_gy, out.ub_gy) ||
        !smul(a.ub_gz, out.ub_gz) ||
        !smul(a.ub_bx, out.ub_bx) ||
        !smul(a.ub_by, out.ub_by) ||
        !smul(a.ub_bz, out.ub_bz) ||
        !smul(a.ub_gx_bx, out.ub_gx_bx) ||
        !smul(a.ub_gy_by, out.ub_gy_by) ||
        !smul(a.ub_gz_bz, out.ub_gz_bz) ||
        !smul(a.param_scale, out.param_scale)) {
        return S32UpperBound{};
    }
    out.valid = true;
    return out;
}

inline S32UpperBound s32_ub_mul(const S32UpperBound& a, const S32UpperBound& b) {
    if (!a.valid || !b.valid || a.prod_count > 0 || b.prod_count > 0) return S32UpperBound{};
    if (a.is_pure_const()) return s32_ub_scale(b, a.ub_const);
    if (b.is_pure_const()) return s32_ub_scale(a, b.ub_const);
    auto is_only = [](const S32UpperBound& u, uint64_t S32UpperBound::*fld) {
        return u.valid && u.ub_const == 0 && u.param_index < 0 &&
               u.ub_gx_bx == 0 && u.ub_gy_by == 0 && u.ub_gz_bz == 0 &&
               u.*fld > 0 &&
               (u.ub_gx + u.ub_gy + u.ub_gz + u.ub_bx + u.ub_by + u.ub_bz == u.*fld);
    };
    constexpr uint64_t LIM = 2147483647ULL;
    auto try_gb = [&](uint64_t S32UpperBound::*g, uint64_t S32UpperBound::*bl, uint64_t S32UpperBound::*gb) -> S32UpperBound {
        S32UpperBound res;
        uint64_t c1 = 0, c2 = 0;
        if (is_only(a, g) && is_only(b, bl)) { c1 = a.*g; c2 = b.*bl; }
        else if (is_only(b, g) && is_only(a, bl)) { c1 = b.*g; c2 = a.*bl; }
        else return res;
        if (c1 <= LIM / c2) {
            if (!res.merge_req_pos_from(a) || !res.merge_req_pos_from(b)) return S32UpperBound{};
            res.valid = true;
            res.*gb = c1 * c2;
        }
        return res;
    };
    auto rx = try_gb(&S32UpperBound::ub_gx, &S32UpperBound::ub_bx, &S32UpperBound::ub_gx_bx);
    if (rx.valid) return rx;
    auto ry = try_gb(&S32UpperBound::ub_gy, &S32UpperBound::ub_by, &S32UpperBound::ub_gy_by);
    if (ry.valid) return ry;
    auto rz = try_gb(&S32UpperBound::ub_gz, &S32UpperBound::ub_bz, &S32UpperBound::ub_gz_bz);
    if (rz.valid) return rz;
    return S32UpperBound{};
}

struct SymbolicExpr {
    bool is_known_nonneg = false;
    bool is_cta_uniform = true;
    bool is_warp_uniform = true;
    bool is_const = false;
    int64_t const_val = 0;

    RegProvenanceKind prov = RegProvenanceKind::Unknown;
    AddrSpaceForm addr_form = AddrSpaceForm::Unknown;
    int param_index = -1;
    std::string symbol_name;
    bool is_exact_const_offset = false;

    std::string index_reg;
    int64_t index_scale = 0;
    int64_t byte_offset = 0;

    bool is_2d_index = false;
    std::string row_reg;
    std::string col_reg;
    int stride_param_index = -1;
    int64_t row_const_shift = 0; // Set for `stride * (row + k)` when compiled as `stride*row + stride*k`

    bool is_tid_affine = false;
    int64_t tid_x_coeff = 0;
    int64_t tid_y_coeff = 0;
    int64_t tid_z_coeff = 0;
    int64_t tid_min_extra = 0;
    int64_t tid_max_extra = 0;

    bool has_const_range = false;
    int64_t min_val = 0;
    int64_t max_val = 0;

    int bound_param_index = -1;
    int doubled_param_index = -1;
    int rope_denom_param_index = -1;

    int iv_bound_param_index = -1;
    bool iv_require_positive = false;

    int scaled_param_index = -1;
    int64_t scaled_param_bytes = 0;

    uint32_t known_align_mult = 1;
    uint32_t offset_align_mult = 1; // Alignment of byte offset added to ParamPtr base (4096 at ld.param)
    uint32_t known_zero_bits = 0; // Bit i == 1 iff bit i of the 32-bit value is PROVABLY 0
    uint32_t rem_num_align_mult = 1; // Alignment of dividend x in `x % D` (soundly yields A|(x%D) iff A|D)
    int rem_denom_param = -1;
    // Exact integer product `reg == prod(param[prod_params[0..prod_count-1]])`
    int prod_params[KG_MAX_PROD_FACTORS] = {-1, -1, -1, -1, -1};
    int prod_count = 0;
    // Factored non-negative strict upper bound: `0 <= reg < prod(ub_factors[0..ub_factor_count-1])`
    int ub_factors[KG_MAX_PROD_FACTORS] = {-1, -1, -1, -1, -1};
    int ub_factor_count = 0;
    // Optional <= constraints required by ub_factors (e.g. nctaid.x <= seq_len, ntid.x <= head_dim)
    int ub_le_lhs[2] = {-1, -1};
    int ub_le_rhs_param[2] = {-1, -1};
    int ub_le_count = 0;
    // Optional param divisibility constraint (e.g. 32 | seq_len)
    int ub_div_param = -1;
    uint32_t ub_div_const = 1;
    // Non-negative Grid-Block Affine expression: sum(ctaid[a]*c + tid[a]*t) + gb_const
    bool is_gb_affine = false;
    int64_t gb_ctaid_coeff[3] = {0, 0, 0};
    int64_t gb_tid_coeff[3] = {0, 0, 0};
    int64_t gb_const = 0;
    // Non-negative 2D Grid-Block Affine index: (gb_row * param[stride_param_index] + gb_col) * index_scale
    bool has_gb_2d = false;
    int64_t gb2_row_ctaid[3] = {0, 0, 0};
    int64_t gb2_row_tid[3] = {0, 0, 0};
    int64_t gb2_row_const = 0;
    int64_t gb2_col_ctaid[3] = {0, 0, 0};
    int64_t gb2_col_tid[3] = {0, 0, 0};
    int64_t gb2_col_const = 0;
    int64_t subtile_max_bytes = 0; // Bounded non-negative sub-tile byte offset added to a 2D address
    bool uses_32bit_byte_offset = false;
    // NVCC signed ceil/floor div by power-of-2: (param[cdiv_param_index] + cdiv_bias) / (1 << cdiv_shift)
    int cdiv_param_index = -1;
    int cdiv_shift = 0;
    int64_t cdiv_bias = 0;
    // Guarded non-negative subtraction `(tid.{x,y,z} - sub_tid_sub_reg) * sub_tid_scale`
    int sub_tid_axis = -1;
    int64_t sub_tid_scale = 0;
    std::string sub_tid_src_reg;
    std::string sub_tid_sub_reg;
    int sub_tid_bb = -1;
    int sub_tid_stmt = -1;
    // Exact `(idx / P) * P` computed by NVCC as `idx - (idx % P)` (stride_param_index = P)
    std::string div_mul_num_reg;
    S32UpperBound s32_ub;
};

struct SetpFact {
    std::string cmp;
    bool is_unsigned = false;
    std::string lhs;
    std::string rhs;
    int lhs_tid_axis = -1;
    int rhs_tid_axis = -1;
    int def_bb = -1;
    int def_stmt = -1;
};

struct IvFact {
    bool is_nonneg = false;
    S32UpperBound s32_ub;
    bool has_const_range = false;
    int64_t min_val = 0;
    int64_t max_val = 0;
    int bound_param_index = -1;
    bool is_cta_uniform = false;
    uint32_t known_align_mult = 1;
    RegProvenanceKind prov = RegProvenanceKind::Unknown;
    AddrSpaceForm addr_form = AddrSpaceForm::Unknown;
    std::string symbol_name;
    int ring_loop_header = -1; // If >= 0, [min_val, max_val] holds ONLY inside the loop with this header
};

// Co-evolving strength-reduced loop IV locked to a counted primary loop IV:
//   !is_param_stride: r == (base_reg + (primary_iv - primary_iv_init) + init_const) * scale_const
//    is_param_stride: r == (base_reg + (primary_iv - primary_iv_init) + init_const) * param[stride_param]
struct CoEvolvingIvFact {
    int loop_header = -1;
    std::string primary_iv;
    int64_t primary_iv_init = 0;
    int64_t primary_iv_step = 0;
    bool is_param_stride = false;
    std::string base_reg;
    int64_t init_const = 0;
    int64_t scale_const = 1;
    int stride_param = -1;
    int update_stmt_id = -1;
    S32UpperBound s32_ub;
};

// Co-evolving loop-carried global pointer induction (e.g. `A_ptr += 16*4` or `B_ptr += 16*N*4`)
struct LoopPtrIvFact {
    int loop_header = -1;
    int ptr_param_index = -1;
    int stride_param_index = -1;
    int bound_param_index = -1;
    int64_t loop_step_elems = 0;
    int64_t elem_scale = 4;
    bool step_advances_row = false;
    int64_t row_ctaid_coeff[3] = {0, 0, 0};
    int64_t row_tid_coeff[3] = {0, 0, 0};
    int64_t row_const = 0;
    int64_t col_ctaid_coeff[3] = {0, 0, 0};
    int64_t col_tid_coeff[3] = {0, 0, 0};
    int64_t col_const = 0;
    int64_t init_byte_offset = 0;
    uint32_t offset_align_mult = 1;
    bool uses_32bit_byte_offset = false;
    int update_stmt_id = -1;
};

// Guarded lockstep 2D pointer or index inside a counted loop (e.g. tiled GEMM):
//   is_ptr=true:  reg == ParamPtr(ptr_param_index) + (stride_param_index * row_reg + step_iv_reg) * elem_scale
//   is_ptr=false: reg == step_iv_reg * stride_param_index + col_reg
struct Lockstep2DFact {
    int loop_header = -1;
    bool is_ptr = false;
    int ptr_param_index = -1;
    int stride_param_index = -1;
    int64_t elem_scale = 1;
    std::string row_reg;
    std::string col_reg;
    std::string step_iv_reg;
    int update_stmt_id = -1;
    int iv_update_stmt_id = -1;
    uint32_t offset_align_mult = 1;
    bool uses_32bit_byte_offset = false;
};

// NVCC unroll-by-S main-loop pointer induction (`cnt = P - (P & (S-1)); cnt -= S; while (cnt != 0)`):
//   !is_strided_col: contiguous ptr `p += S*elem_scale`, accessed at `[p + c]` (or `[p + row_bytes + c]`), 0 <= c, c+w <= S*elem_scale
//    is_strided_col: chained S-step strided ptr `p_{j+1} = p_j + stride_param*elem_scale`, accessed at `[p_j]` (j < S)
struct UnrollPtrFact {
    int loop_header = -1;
    bool is_strided_col = false;
    int ptr_param_index = -1;
    int bound_param_index = -1;
    int stride_param_index = -1;
    int64_t unroll_S = 0;
    int64_t elem_scale = 4;
    int64_t chain_step = 0;
    std::string row_reg;
    std::string div_mul_num_reg;
    bool needs_inloop_row_add = false;
    std::string col_reg;
    int update_stmt_id = -1;
    uint32_t offset_align_mult = 1;
    bool uses_32bit_byte_offset = false;
};

inline uint32_t low_pow2_factor(int64_t v) {
    if (v == 0) return 4096u;
    uint64_t u = static_cast<uint64_t>(v < 0 ? -v : v);
    uint64_t lb = u & (~u + 1ULL);
    if (lb > 4096ULL) lb = 4096ULL;
    return static_cast<uint32_t>(lb);
}

struct DominatedGuard {
    std::string index_reg;
    std::string bound_reg;
    int bound_param_index = -1;
    int bound_prod_params[KG_MAX_PROD_FACTORS] = {-1, -1, -1, -1, -1};
    int bound_prod_count = 0; // >= 2 for compound product guard `idx < P_0 * ... * P_{k-1}`
    int64_t bound_param_delta = 0; // e.g. idx < N + delta (delta = -1 for idx < N - 1)
    int tid_axis = -1;
    bool has_const_bound = false;
    int64_t const_bound = 0;
    bool strict_lt = true;
    bool requires_nonneg = true;
    bool is_nonneg_lower_bound = false;
    bool is_unsigned_nonzero_only = false; // Unsigned `!= 0` / `>_u c` does NOT prove signed `>= 0`!
    bool is_reg_le_reg = false; // `index_reg <= bound_reg` (or `<` if strict_lt) where bound_reg is single-def tid
    int64_t min_lower_bound = 0;   // e.g. 1 for idx > 0 / idx >= 1
    int origin_bb = -1;
    int origin_stmt = -1;
};

// ============================================================================
// Unified Single-Source Canonical Precondition IR
// Directly populated by SACE (PreconditionTableBuilder), finalized once by
// `bind_param_metadata`, and consumed identically by host LaunchPlanner and
// device PTX prologue emission.
// ============================================================================
enum class CanonicalSpanKind {
    ConstSpan,     // needed = extra_bytes
    Linear1D,      // needed = n1 * scale_bytes + extra_bytes
    Rect2D,        // needed = n1 * n2 * scale_bytes + extra_bytes
    StridedRect2D, // needed = (n1 == 0 || n2 == 0) ? 0 : ((n1 - 1) * stride + n2) * scale_bytes + extra_bytes
    ProdND,        // needed = prod(factors[0..k-1]) * scale_bytes + extra_bytes (with optional le & div checks)
    GridBlock2D,   // needed = (max_row * stride + max_col) * scale_bytes + extra_bytes (optional loop step)
    Grid1D,        // needed = (grid_dim[axis] - 1) * scale_bytes + extra_bytes
    Grid2D         // needed = ((grid_dim[axis] - 1) * stride + cols) * scale_bytes + extra_bytes
};

enum class CanonicalCheckKind {
    SharedBound,
    LoopFinite,
    PointerSpan,
    NoS32Overflow,
    FullWarps,
    FullWarpgroups128
};

struct CanonicalCheck {
    CanonicalCheckKind kind = CanonicalCheckKind::PointerSpan;

    // SharedBound fields
    bool shared_is_dynamic = false;
    uint64_t shared_static_size = 0;
    int64_t tid_x_coeff = 0;
    int64_t tid_y_coeff = 0;
    int64_t tid_z_coeff = 0;
    int64_t tid_max_extra_plus_w = 0;

    // LoopFinite / PointerSpan scalar parameter descriptors
    int ptr_param_index = -1;
    std::string ptr_param_name;
    uint32_t req_ptr_align = 1;
    bool is_read = false;
    bool is_write = false;

    CanonicalSpanKind span_kind = CanonicalSpanKind::Linear1D;
    int grid_axis = 0;

    int param1_index = -1;
    std::string param1_name;
    std::string param1_type;

    int param2_index = -1;
    std::string param2_name;
    std::string param2_type;

    int param3_index = -1;
    std::string param3_name;
    std::string param3_type;

    int stride_param_index = -1;
    std::string stride_param_name;
    std::string stride_param_type;

    int align_param_index = -1;
    std::string align_param_name;
    std::string align_param_type;

    uint32_t align_div = 1;
    bool require_positive = false;
    bool uses_32bit_byte_offset = false;
    uint64_t scale_bytes = 1;
    uint64_t extra_bytes = 0;
    uint64_t max_loop_bound = 4194304ULL;
    uint64_t max_loop_bound2 = 0ULL;
    uint64_t max_loop_bound3 = 0ULL;
    uint64_t loop_step1 = 1ULL;
    uint64_t loop_step2 = 1ULL;
    uint64_t loop_step3 = 1ULL;
    int loop_grid_stride_axis1 = -1;
    int loop_grid_stride_axis2 = -1;
    int loop_grid_stride_axis3 = -1;
    uint64_t loop_bias1 = 0ULL;
    uint64_t loop_bias2 = 0ULL;
    uint64_t loop_bias3 = 0ULL;
    bool loop_is_shift1 = false;
    bool loop_is_shift2 = false;
    bool loop_is_shift3 = false;
    uint64_t loop_const_work_mult = 1ULL;
    uint64_t loop_body_cycles = 4ULL;

    // ProdND & NoS32Overflow multi-factor descriptors
    int prod_factors[KG_MAX_PROD_FACTORS] = {-1, -1, -1, -1, -1};
    std::string prod_param_names[KG_MAX_PROD_FACTORS];
    std::string prod_param_types[KG_MAX_PROD_FACTORS];
    int prod_count = 0;

    int le_lhs_factors[2] = {-1, -1};
    std::string le_lhs_names[2];
    std::string le_lhs_types[2];
    int le_rhs_params[2] = {-1, -1};
    std::string le_rhs_names[2];
    std::string le_rhs_types[2];
    int le_count = 0;

    int div_check_param = -1;
    std::string div_check_name;
    std::string div_check_type;
    uint32_t div_check_const = 1;

    // GridBlock2D fields
    int64_t gb_row_ctaid[3] = {0, 0, 0};
    int64_t gb_row_tid[3] = {0, 0, 0};
    int64_t gb_row_const = 0;
    int64_t gb_col_ctaid[3] = {0, 0, 0};
    int64_t gb_col_tid[3] = {0, 0, 0};
    int64_t gb_col_const = 0;
    int64_t gb_loop_step = 0;
    bool gb_step_advances_row = false;

    // NoS32Overflow fields
    S32UpperBound s32_ub;
    std::string req_pos_param_names[KG_MAX_PROD_FACTORS];
    std::string req_pos_param_types[KG_MAX_PROD_FACTORS];
};

struct CanonicalPreconditionSet {
    std::vector<CanonicalCheck> checks;
};

struct CoalescedGroup {
    int leader_stmt_id = -1;
    std::string base_reg;
    int ptr_param_index = -1;
    PtxSpace space = PtxSpace::Global;
    bool is_write = false;
    int64_t min_offset = 0;
    int64_t max_end_offset = 0;
    bool is_strided_chain = false;
    std::string stride_reg;
    int64_t max_stride_steps = 0;
    uint64_t access_bytes = 4;
    std::vector<int> member_stmt_ids;
};

enum class MemCheckDecision {
    SkipNonTracked,
    EliminatedStaticShared,
    EliminatedStaticLocal,
    EliminatedStaticConst,
    EliminatedStaticAffine,
    EliminatedCoalesced,
    DynamicProvenanceCheck,
    DynamicArenaScanCheck
};

struct MemAccessPlan {
    int stmt_id = -1;
    MemCheckDecision decision = MemCheckDecision::SkipNonTracked;
    PtxMemKind kind = PtxMemKind::None;
    PtxSpace space = PtxSpace::Unknown;
    int ptr_param_index = -1;
    std::string shared_symbol;
    uint64_t shared_static_size = 0;
    std::string global_symbol;
    uint64_t global_static_size = 0;
    std::string local_symbol;
    uint64_t local_static_size = 0;
    std::string const_symbol;
    uint64_t const_static_size = 0;
    int coalesced_leader_stmt = -1;
    int entry_precond_id = -1;
    bool is_warp_uniform_addr = false;
    bool check_cp_src_global = false;
    bool check_cp_dst_shared = false;
    bool check_cp_mbar_shared = false;
    std::string cp_mbar_symbol;
    uint64_t cp_mbar_static_size = 0;
    bool cp_src_sace_precond = false;
    bool cp_dst_sace_precond = false;
    bool cp_src_size_bounded = false; // Proven 0 <= src_size <= access_bytes (via selp chain)
    bool cp_src_size_exact_or_zero = false; // Proven src_size in {0, access_bytes} (via selp chain)
    uint32_t addr_offset_align_mult = 1; // Proven alignment of offset relative to ParamPtr base
};

struct NaturalLoop {
    int header_block = -1;
    int latch_block = -1;
    int latch_branch_stmt = -1;
    std::unordered_set<int> body_blocks;
    bool is_irreducible = false;
    bool is_multi_latch = false;
    bool has_proven_finite_bound = false;
    bool has_host_finite_precond = false;
    bool is_cta_uniform_counted_wd = false; // CTA-uniform loop with loop-varying predicate -> safe for bar.red.or.pred watchdog!
    bool iv_is_shl_or_shr = false;
    int64_t iv_exact_const_trips = 0; // Exact proven constant trip upper bound for shift loops (0 = fallback)
    std::string iv_reg;
    std::string iv_init_src;
    std::string iv_bound_reg;
    int iv_init_bb = -1;
    int iv_update_bb = -1;
    bool iv_init_is_const = false;
    int64_t iv_init = 0;
    int64_t iv_step = 0;
    int iv_grid_stride_axis = -1; // 0=x, 1=y, 2=z when step == ntid.A * nctaid.A
    uint64_t iv_max_step = 0;
    uint64_t iv_cmp_neg_bias = 0;
    S32UpperBound iv_init_s32_ub;
    bool iv_has_const_upper = false;
    int64_t iv_const_upper = 0;
    int iv_param_upper = -1;
    int iv_finite_param_upper = -1;
    bool has_entry_bound_guard = false;
};

struct BarrierPlan {
    int stmt_id = -1;
    bool is_cta_uniform = false;
    bool is_partial_cta = false;
    int partial_bar_id = 0;
    std::string partial_count_expr;
    std::string reason;
};

struct FunctionAnalysisResult {
    std::string func_name;
    std::unordered_map<std::string, SymbolicExpr> reg_exprs;
    std::unordered_map<int, MemAccessPlan> mem_plans;
    std::shared_ptr<CanonicalPreconditionSet> preconditions;
    std::unordered_map<int, CoalescedGroup> coalesced_groups;
    std::vector<NaturalLoop> loops;
    std::unordered_map<int, BarrierPlan> barrier_plans;
    std::unordered_map<int, bool> warp_barrier_needs_guard;
    std::unordered_map<int, bool> warp_barrier_needs_guard_checked;
    std::unordered_map<int, bool> warp_collective_needs_guard;
    std::unordered_map<int, bool> warp_collective_needs_guard_checked;

    std::unordered_set<int> fast_path_ptr_params;
    std::unordered_set<int> used_ptr_params;

    uint32_t total_global_mem_ops = 0;
    uint32_t total_shared_mem_ops = 0;
    uint32_t total_local_mem_ops = 0;
    uint32_t eliminated_static_affine = 0;
    uint32_t eliminated_static_shared = 0;
    uint32_t eliminated_static_local = 0;
    uint32_t eliminated_coalesced = 0;
    uint32_t dynamic_fast_checks = 0;
    uint32_t dynamic_scan_checks = 0;
    uint32_t total_barriers = 0;
    uint32_t uniform_barriers_kept = 0;
    uint32_t soft_barriers_rewritten = 0;
    uint32_t partial_barriers_rewritten = 0;
    uint32_t instrumented_loop_backedges = 0;
    uint32_t global_fail_non_param_base = 0;
    uint32_t global_fail_non_affine_index = 0;
    uint32_t global_fail_missing_bound_guard = 0;
    uint32_t global_fail_s32_overflow = 0;
    uint32_t global_fail_alignment = 0;
    uint32_t global_fail_other = 0;
    bool has_assert_or_trap = false;
    bool has_warp_collective_mem = false;
    bool has_guarded_warp_barrier = false;
    bool has_guarded_warp_barrier_checked = false;
    bool has_guarded_warp_collective = false;
    bool has_guarded_warp_collective_checked = false;
    bool needs_full_warps_precond = false;
    bool needs_full_warpgroups128_precond = false;
    bool has_unsafe_divergent_wgmma = false;
    bool all_active_wd_loops_cta_uniform = false;
    bool all_loops_cta_uniform_wd = false;

    bool has_unsafe_device_ops() const {
        return total_global_mem_ops > 0 || total_shared_mem_ops > 0 || total_local_mem_ops > 0 ||
               dynamic_fast_checks > 0 || dynamic_scan_checks > 0 ||
               total_barriers > 0 || !loops.empty() || has_assert_or_trap ||
               has_guarded_warp_barrier || has_guarded_warp_barrier_checked ||
               has_guarded_warp_collective || has_guarded_warp_collective_checked;
    }
};

// ============================================================================
// Stage 1 Symbolic Propagation & Loop Analysis Context Structs
// ============================================================================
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

struct SymbolicPassInput {
    const PtxFunction& fn;
    const std::vector<int>& stmt_to_bb;
    const std::unordered_map<std::string, int>& param_name_to_idx;
    const std::unordered_map<std::string, PtxSharedDecl>& shared_map;
    const std::unordered_map<std::string, PtxGlobalDecl>& global_map;
    const std::unordered_map<std::string, PtxConstDecl>& const_map;
    const std::unordered_map<std::string, int>& def_count;
    std::vector<NaturalLoop>& natural_loops;
    std::unordered_map<std::string, SymbolicExpr>& exprs;
};

struct LoopAnalysisContext {
    const PtxFunction& fn;
    const std::vector<int>& stmt_to_bb;
    const std::unordered_map<std::string, PtxSharedDecl>& shared_map;
    const std::unordered_map<std::string, SetpFact>& pred_defs;
    const std::unordered_map<std::string, int>& reg_is_tid_axis;
    const std::unordered_map<std::string, int>& reg_is_ntid_axis;
    const std::unordered_map<std::string, int>& reg_is_grid_stride_axis;
    const std::unordered_map<std::string, SymbolicExpr>& exprs;
    std::vector<NaturalLoop>& natural_loops;
    std::unordered_map<std::string, IvFact>& iv_facts;
    std::unordered_map<std::string, CoEvolvingIvFact>& co_evolving_ivs;
    std::unordered_map<std::string, LoopPtrIvFact>& loop_ptr_ivs;
    std::unordered_map<std::string, Lockstep2DFact>& lockstep_2d_facts;
    std::unordered_map<std::string, UnrollPtrFact>& unroll_ptr_facts;
};

// ============================================================================
// Internal Modular SACE & Uniformity Passes
// ============================================================================

// Shared arithmetic & uniformity helpers (src/sace/symbolic_eval.cpp)
bool safe_add_i64(int64_t a, int64_t b, int64_t& out);
bool safe_mul_i64(int64_t a, int64_t b, int64_t& out);
bool is_special_thread_varying(const std::string& reg);
bool is_special_cta_uniform_nonneg(const std::string& reg);
bool is_inherently_non_uniform_inst(const PtxStmt& st);

SymbolicExpr lookup_symbolic_expr(
    const std::string& op,
    const std::unordered_map<std::string, SymbolicExpr>& exprs,
    const std::unordered_map<std::string, PtxSharedDecl>& shared_map);

SymbolicPassOutput run_symbolic_propagation_pass(const SymbolicPassInput& in);

// Loop detection & induction proving (src/sace/loop_prover.cpp)
std::vector<NaturalLoop> detect_natural_loops(const PtxFunction& fn);
void analyze_counted_loops(LoopAnalysisContext& ctx);

// CFG post-dominance, uniformity & barrier planning (src/ptx/cfg_uniformity.cpp)
std::vector<bool> compute_cta_uniform_blocks(
    const PtxFunction& fn,
    const std::unordered_map<std::string, SymbolicExpr>& exprs);

void compute_joint_uniformity(
    const PtxFunction& fn,
    std::unordered_map<std::string, bool>& out_cta_uni,
    std::unordered_map<std::string, bool>& out_warp_uni,
    std::vector<bool>& out_block_cta_uni,
    std::vector<bool>& out_block_warp_uni);

void analyze_function_barriers(
    const PtxFunction& fn,
    const AnalysisConfig& cfg,
    const std::vector<NaturalLoop>& natural_loops,
    const std::unordered_map<std::string, SymbolicExpr>& exprs,
    FunctionAnalysisResult& res,
    bool has_async_warp_abort = false);

// Full function SACE prover (src/sace/sace_prover.cpp)
FunctionAnalysisResult analyze_ptx_function(
    const PtxModule& mod,
    const PtxFunction& fn,
    const AnalysisConfig& cfg);

// Canonical precondition metadata binder, host evaluators & PTX prologue emitter (src/sace/precondition.cpp)
void bind_param_metadata(const PtxFunction& fn, std::vector<CanonicalCheck>& checks);

std::vector<ParamAbiDesc> lower_param_abi_descs(const PtxFunction& fn);

void evaluate_canonical_preconditions_split_host(
    const CanonicalPreconditionSet& pset,
    const KernelGuardCtx* opt_ctx,
    const KGRegionDesc* sorted_regions,
    size_t num_regions,
    const uint64_t* raw_param_bits,
    size_t num_params,
    const LaunchDims& dims,
    bool& out_mem_ok,
    bool& out_loop_ok) noexcept;

void evaluate_canonical_preconditions_split_host(
    const CanonicalPreconditionSet& pset,
    const KernelGuardCtx* opt_ctx,
    const std::vector<KGRegionDesc>& sorted_regions,
    const std::vector<uint64_t>& raw_param_bits,
    const LaunchDims& dims,
    bool& out_mem_ok,
    bool& out_loop_ok);

bool evaluate_canonical_preconditions_host(
    const CanonicalPreconditionSet& pset,
    const KernelGuardCtx& ctx,
    const std::vector<KGRegionDesc>& sorted_regions,
    const std::vector<uint64_t>& raw_param_bits,
    const LaunchDims& dims);

void emit_canonical_preconditions_ptx(
    std::ostream& out,
    int fid,
    const CanonicalPreconditionSet& pset,
    const std::string& slow_lbl,
    const std::string& fast_go_lbl);

} // namespace kernelguard
