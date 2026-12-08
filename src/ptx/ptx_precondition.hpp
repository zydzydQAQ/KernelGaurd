#pragma once

#include "kernelguard/ptx_rewriter.hpp"
#include "ptx_analysis_internal.hpp"
#include <ostream>
#include <string>
#include <vector>

namespace kernelguard {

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

std::vector<ParamAbiDesc> lower_param_abi_descs(const PtxFunction& fn);

std::shared_ptr<CanonicalPreconditionSet> lower_canonical_preconditions(
    const PtxFunction& fn,
    const std::vector<EntryPrecondition>& preconds);

// Host-side canonical precondition evaluator (optional ctx pointer; splits memory vs LoopFinite!)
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

// Device-side PTX prologue emitter generated from the exact same CanonicalPreconditionSet
void emit_canonical_preconditions_ptx(
    std::ostream& out,
    int fid,
    const CanonicalPreconditionSet& pset,
    const std::string& slow_lbl,
    const std::string& fast_go_lbl);

} // namespace kernelguard
