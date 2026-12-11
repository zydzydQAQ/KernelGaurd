#include "sace_internal.hpp"

#include <algorithm>
#include <climits>
#include <cstdlib>
#include <functional>

namespace kernelguard {

namespace {

// ABLATION-ONLY hook for the ADR-0005 P2 sensitivity study; not part of the user-facing surface.
// KG_ABLATION_LOOP_WEIGHTS = x0.5 | x2 | two_class (anything else: default weights).
enum class LoopWeightAblation { Default, Half, Double, TwoClass };
LoopWeightAblation loop_weight_ablation_mode() {
    static const LoopWeightAblation mode = [] {
        const char* e = std::getenv("KG_ABLATION_LOOP_WEIGHTS");
        if (!e) return LoopWeightAblation::Default;
        const std::string v(e);
        if (v == "x0.5") return LoopWeightAblation::Half;
        if (v == "x2") return LoopWeightAblation::Double;
        if (v == "two_class") return LoopWeightAblation::TwoClass;
        return LoopWeightAblation::Default;
    }();
    return mode;
}

struct Linear1DSpec {
    int ptr_pidx = -1;
    int bound_pidx = -1;
    int64_t scale = 1;
    int64_t extra = 0;
    bool is_write = false;
    uint32_t align_div = 1;
    bool require_pos = false;
    int align_pidx = -1;
};

struct Rect2DSpec {
    int ptr_pidx = -1;
    int rows_pidx = -1;
    int cols_pidx = -1;
    int stride_pidx = -1;
    int64_t scale = 1;
    int64_t extra = 0;
    bool is_write = false;
    uint32_t align_div = 1;
};

struct Grid2DSpec {
    int ptr_pidx = -1;
    int gaxis = 0;
    int stride_pidx = -1;
    int cols_pidx = -1;
    int64_t scale = 1;
    int64_t extra = 0;
    bool is_write = false;
    uint32_t align_div = 1;
};

struct SharedBoundSpec {
    int64_t cx = 0;
    int64_t cy = 0;
    int64_t cz = 0;
    int64_t max_ex_w = 0;
    uint64_t static_size = 0;
    bool is_dynamic = false;
};

struct ProdNDSpec {
    int ptr_pidx = -1;
    int factors[KG_MAX_PROD_FACTORS] = {-1, -1, -1, -1, -1};
    int fcount = 0;
    int le_lhs[2] = {-1, -1};
    int le_rhs[2] = {-1, -1};
    int le_cnt = 0;
    int div_param = -1;
    uint32_t div_const = 1;
    int64_t scale = 1;
    int64_t extra = 0;
    bool is_write = false;
    uint32_t align_div = 1;
};

struct GridBlock2DSpec {
    int ptr_pidx = -1;
    int stride_pidx = -1;
    int64_t row_c[3] = {0, 0, 0};
    int64_t row_t[3] = {0, 0, 0};
    int64_t row_0 = 0;
    int64_t col_c[3] = {0, 0, 0};
    int64_t col_t[3] = {0, 0, 0};
    int64_t col_0 = 0;
    int loop_bound_pidx = -1;
    int64_t loop_step = 0;
    bool step_adv_row = false;
    int64_t scale = 1;
    int64_t extra = 0;
    bool is_write = false;
};

struct LoopFiniteSpec {
    int bound1 = -1;
    uint64_t max1 = 4194304ULL;
    uint64_t step1 = 1ULL;
    uint64_t bias1 = 0ULL;
    bool is_shift1 = false;
    int gs_axis1 = -1;

    int bound2 = -1;
    uint64_t max2 = 0ULL;
    uint64_t step2 = 1ULL;
    uint64_t bias2 = 0ULL;
    bool is_shift2 = false;
    int gs_axis2 = -1;

    int bound3 = -1;
    uint64_t max3 = 0ULL;
    uint64_t step3 = 1ULL;
    uint64_t bias3 = 0ULL;
    bool is_shift3 = false;
    int gs_axis3 = -1;

    uint64_t const_work_mult = 1ULL;
    uint64_t body_cycles = 4ULL;
};

class PreconditionTableBuilder {
public:
    explicit PreconditionTableBuilder(std::vector<CanonicalCheck>& table)
        : table_(table) {}

    int add_1d(const Linear1DSpec& s) {
        const uint64_t u_scale = static_cast<uint64_t>(std::max<int64_t>(1, s.scale));
        const uint64_t u_extra = static_cast<uint64_t>(std::max<int64_t>(0, s.extra));
        for (size_t i = 0; i < table_.size(); ++i) {
            auto& c = table_[i];
            if (c.kind == CanonicalCheckKind::PointerSpan &&
                c.span_kind == CanonicalSpanKind::Linear1D &&
                c.ptr_param_index == s.ptr_pidx &&
                c.param1_index == s.bound_pidx &&
                c.scale_bytes == u_scale &&
                c.align_div == s.align_div &&
                c.require_positive == s.require_pos &&
                c.align_param_index == s.align_pidx) {
                c.extra_bytes = std::max(c.extra_bytes, u_extra);
                if (s.is_write) c.is_write = true; else c.is_read = true;
                return static_cast<int>(i);
            }
        }
        CanonicalCheck c;
        c.kind = CanonicalCheckKind::PointerSpan;
        c.span_kind = CanonicalSpanKind::Linear1D;
        c.ptr_param_index = s.ptr_pidx;
        c.param1_index = s.bound_pidx;
        c.scale_bytes = u_scale;
        c.extra_bytes = u_extra;
        c.align_div = s.align_div;
        c.require_positive = s.require_pos;
        c.align_param_index = s.align_pidx;
        c.is_write = s.is_write;
        c.is_read = !s.is_write;
        table_.push_back(std::move(c));
        return static_cast<int>(table_.size()) - 1;
    }

    int add_const(int ptr_pidx, int64_t end_bytes, bool is_write) {
        const uint64_t u_extra = static_cast<uint64_t>(std::max<int64_t>(0, end_bytes));
        for (size_t i = 0; i < table_.size(); ++i) {
            auto& c = table_[i];
            if (c.kind == CanonicalCheckKind::PointerSpan &&
                c.span_kind == CanonicalSpanKind::ConstSpan &&
                c.ptr_param_index == ptr_pidx) {
                c.extra_bytes = std::max(c.extra_bytes, u_extra);
                if (is_write) c.is_write = true; else c.is_read = true;
                return static_cast<int>(i);
            }
        }
        CanonicalCheck c;
        c.kind = CanonicalCheckKind::PointerSpan;
        c.span_kind = CanonicalSpanKind::ConstSpan;
        c.ptr_param_index = ptr_pidx;
        c.extra_bytes = u_extra;
        c.is_write = is_write;
        c.is_read = !is_write;
        table_.push_back(std::move(c));
        return static_cast<int>(table_.size()) - 1;
    }

    int add_1d_grid(int ptr_pidx, int gaxis, int64_t scale, int64_t extra, bool is_write) {
        const uint64_t u_scale = static_cast<uint64_t>(std::max<int64_t>(1, scale));
        const uint64_t u_extra = static_cast<uint64_t>(std::max<int64_t>(0, extra));
        for (size_t i = 0; i < table_.size(); ++i) {
            auto& c = table_[i];
            if (c.kind == CanonicalCheckKind::PointerSpan &&
                c.span_kind == CanonicalSpanKind::Grid1D &&
                c.ptr_param_index == ptr_pidx && c.grid_axis == gaxis && c.scale_bytes == u_scale) {
                c.extra_bytes = std::max(c.extra_bytes, u_extra);
                if (is_write) c.is_write = true; else c.is_read = true;
                return static_cast<int>(i);
            }
        }
        CanonicalCheck c;
        c.kind = CanonicalCheckKind::PointerSpan;
        c.span_kind = CanonicalSpanKind::Grid1D;
        c.ptr_param_index = ptr_pidx;
        c.grid_axis = gaxis;
        c.scale_bytes = u_scale;
        c.extra_bytes = u_extra;
        c.is_write = is_write;
        c.is_read = !is_write;
        table_.push_back(std::move(c));
        return static_cast<int>(table_.size()) - 1;
    }

    int add_2d_param(const Rect2DSpec& s) {
        const uint64_t u_scale = static_cast<uint64_t>(std::max<int64_t>(1, s.scale));
        const uint64_t u_extra = static_cast<uint64_t>(std::max<int64_t>(0, s.extra));
        for (size_t i = 0; i < table_.size(); ++i) {
            auto& c = table_[i];
            if (c.kind == CanonicalCheckKind::PointerSpan &&
                c.span_kind == CanonicalSpanKind::Rect2D &&
                c.ptr_param_index == s.ptr_pidx &&
                c.param1_index == s.rows_pidx &&
                c.param2_index == s.cols_pidx &&
                c.scale_bytes == u_scale &&
                c.align_div == s.align_div) {
                c.extra_bytes = std::max(c.extra_bytes, u_extra);
                if (s.is_write) c.is_write = true; else c.is_read = true;
                return static_cast<int>(i);
            }
        }
        CanonicalCheck c;
        c.kind = CanonicalCheckKind::PointerSpan;
        c.span_kind = CanonicalSpanKind::Rect2D;
        c.ptr_param_index = s.ptr_pidx;
        c.param1_index = s.rows_pidx;
        c.param2_index = s.cols_pidx;
        c.scale_bytes = u_scale;
        c.extra_bytes = u_extra;
        c.align_div = s.align_div;
        c.is_write = s.is_write;
        c.is_read = !s.is_write;
        table_.push_back(std::move(c));
        return static_cast<int>(table_.size()) - 1;
    }

    int add_2d_strided_param(const Rect2DSpec& s) {
        const uint64_t u_scale = static_cast<uint64_t>(std::max<int64_t>(1, s.scale));
        const uint64_t u_extra = static_cast<uint64_t>(std::max<int64_t>(0, s.extra));
        for (size_t i = 0; i < table_.size(); ++i) {
            auto& c = table_[i];
            if (c.kind == CanonicalCheckKind::PointerSpan &&
                c.span_kind == CanonicalSpanKind::StridedRect2D &&
                c.ptr_param_index == s.ptr_pidx &&
                c.param1_index == s.rows_pidx &&
                c.param2_index == s.cols_pidx &&
                c.stride_param_index == s.stride_pidx &&
                c.scale_bytes == u_scale &&
                c.align_div == s.align_div) {
                c.extra_bytes = std::max(c.extra_bytes, u_extra);
                if (s.is_write) c.is_write = true; else c.is_read = true;
                return static_cast<int>(i);
            }
        }
        CanonicalCheck c;
        c.kind = CanonicalCheckKind::PointerSpan;
        c.span_kind = CanonicalSpanKind::StridedRect2D;
        c.ptr_param_index = s.ptr_pidx;
        c.param1_index = s.rows_pidx;
        c.param2_index = s.cols_pidx;
        c.stride_param_index = s.stride_pidx;
        c.scale_bytes = u_scale;
        c.extra_bytes = u_extra;
        c.align_div = s.align_div;
        c.is_write = s.is_write;
        c.is_read = !s.is_write;
        table_.push_back(std::move(c));
        return static_cast<int>(table_.size()) - 1;
    }

    int add_2d_grid(const Grid2DSpec& s) {
        const uint64_t u_scale = static_cast<uint64_t>(std::max<int64_t>(1, s.scale));
        const uint64_t u_extra = static_cast<uint64_t>(std::max<int64_t>(0, s.extra));
        for (size_t i = 0; i < table_.size(); ++i) {
            auto& c = table_[i];
            if (c.kind == CanonicalCheckKind::PointerSpan &&
                c.span_kind == CanonicalSpanKind::Grid2D &&
                c.ptr_param_index == s.ptr_pidx && c.grid_axis == s.gaxis &&
                c.param1_index == s.stride_pidx && c.param2_index == s.cols_pidx &&
                c.scale_bytes == u_scale && c.align_div == s.align_div) {
                c.extra_bytes = std::max(c.extra_bytes, u_extra);
                if (s.is_write) c.is_write = true; else c.is_read = true;
                return static_cast<int>(i);
            }
        }
        CanonicalCheck c;
        c.kind = CanonicalCheckKind::PointerSpan;
        c.span_kind = CanonicalSpanKind::Grid2D;
        c.ptr_param_index = s.ptr_pidx;
        c.grid_axis = s.gaxis;
        c.param1_index = s.stride_pidx;
        c.param2_index = s.cols_pidx;
        c.scale_bytes = u_scale;
        c.extra_bytes = u_extra;
        c.align_div = s.align_div;
        c.is_write = s.is_write;
        c.is_read = !s.is_write;
        table_.push_back(std::move(c));
        return static_cast<int>(table_.size()) - 1;
    }

    int add_shared_bound(const SharedBoundSpec& s) {
        for (size_t i = 0; i < table_.size(); ++i) {
            auto& c = table_[i];
            if (c.kind == CanonicalCheckKind::SharedBound &&
                c.shared_is_dynamic == s.is_dynamic &&
                c.tid_x_coeff == s.cx && c.tid_y_coeff == s.cy && c.tid_z_coeff == s.cz &&
                (s.is_dynamic || c.shared_static_size == s.static_size)) {
                c.tid_max_extra_plus_w = std::max(c.tid_max_extra_plus_w, s.max_ex_w);
                return static_cast<int>(i);
            }
        }
        CanonicalCheck c;
        c.kind = CanonicalCheckKind::SharedBound;
        c.shared_is_dynamic = s.is_dynamic;
        c.tid_x_coeff = s.cx;
        c.tid_y_coeff = s.cy;
        c.tid_z_coeff = s.cz;
        c.tid_max_extra_plus_w = s.max_ex_w;
        if (!s.is_dynamic) c.shared_static_size = s.static_size;
        table_.push_back(std::move(c));
        return static_cast<int>(table_.size()) - 1;
    }

    int add_prod_nd(const ProdNDSpec& s) {
        const uint64_t u_scale = static_cast<uint64_t>(std::max<int64_t>(1, s.scale));
        const uint64_t u_extra = static_cast<uint64_t>(std::max<int64_t>(0, s.extra));
        const int clamped_fcount = std::min(s.fcount, KG_MAX_PROD_FACTORS);
        const int clamped_le = std::min(s.le_cnt, 2);
        for (size_t i = 0; i < table_.size(); ++i) {
            auto& c = table_[i];
            if (c.kind == CanonicalCheckKind::PointerSpan &&
                c.span_kind == CanonicalSpanKind::ProdND &&
                c.ptr_param_index == s.ptr_pidx &&
                c.prod_count == clamped_fcount &&
                c.le_count == clamped_le &&
                c.div_check_param == s.div_param &&
                c.div_check_const == s.div_const &&
                c.scale_bytes == u_scale &&
                c.align_div == s.align_div) {
                bool same = true;
                for (int k = 0; k < clamped_fcount; ++k) {
                    if (c.prod_factors[k] != s.factors[k]) { same = false; break; }
                }
                for (int k = 0; same && k < clamped_le; ++k) {
                    if (c.le_lhs_factors[k] != s.le_lhs[k] || c.le_rhs_params[k] != s.le_rhs[k]) same = false;
                }
                if (same) {
                    c.extra_bytes = std::max(c.extra_bytes, u_extra);
                    if (s.is_write) c.is_write = true; else c.is_read = true;
                    return static_cast<int>(i);
                }
            }
        }
        CanonicalCheck c;
        c.kind = CanonicalCheckKind::PointerSpan;
        c.span_kind = CanonicalSpanKind::ProdND;
        c.ptr_param_index = s.ptr_pidx;
        c.prod_count = clamped_fcount;
        for (int k = 0; k < c.prod_count; ++k) c.prod_factors[k] = s.factors[k];
        c.le_count = clamped_le;
        for (int k = 0; k < c.le_count; ++k) {
            c.le_lhs_factors[k] = s.le_lhs[k];
            c.le_rhs_params[k] = s.le_rhs[k];
        }
        c.div_check_param = s.div_param;
        c.div_check_const = s.div_const;
        c.scale_bytes = u_scale;
        c.extra_bytes = u_extra;
        c.align_div = s.align_div;
        c.is_write = s.is_write;
        c.is_read = !s.is_write;
        table_.push_back(std::move(c));
        return static_cast<int>(table_.size()) - 1;
    }

    int add_grid_block_2d(const GridBlock2DSpec& s) {
        const uint64_t u_scale = static_cast<uint64_t>(std::max<int64_t>(1, s.scale));
        const uint64_t u_extra = static_cast<uint64_t>(std::max<int64_t>(0, s.extra));
        for (size_t i = 0; i < table_.size(); ++i) {
            auto& c = table_[i];
            if (c.kind == CanonicalCheckKind::PointerSpan &&
                c.span_kind == CanonicalSpanKind::GridBlock2D &&
                c.ptr_param_index == s.ptr_pidx &&
                c.stride_param_index == s.stride_pidx &&
                c.param1_index == s.loop_bound_pidx &&
                c.gb_loop_step == s.loop_step &&
                c.gb_step_advances_row == s.step_adv_row &&
                c.gb_row_const == s.row_0 && c.gb_col_const == s.col_0 &&
                c.scale_bytes == u_scale) {
                bool same = true;
                for (int a = 0; a < 3; ++a) {
                    if (c.gb_row_ctaid[a] != s.row_c[a] || c.gb_row_tid[a] != s.row_t[a] ||
                        c.gb_col_ctaid[a] != s.col_c[a] || c.gb_col_tid[a] != s.col_t[a]) {
                        same = false; break;
                    }
                }
                if (same) {
                    c.extra_bytes = std::max(c.extra_bytes, u_extra);
                    if (s.is_write) c.is_write = true; else c.is_read = true;
                    return static_cast<int>(i);
                }
            }
        }
        CanonicalCheck c;
        c.kind = CanonicalCheckKind::PointerSpan;
        c.span_kind = CanonicalSpanKind::GridBlock2D;
        c.ptr_param_index = s.ptr_pidx;
        c.stride_param_index = s.stride_pidx;
        c.param1_index = s.loop_bound_pidx;
        for (int a = 0; a < 3; ++a) {
            c.gb_row_ctaid[a] = s.row_c[a];
            c.gb_row_tid[a] = s.row_t[a];
            c.gb_col_ctaid[a] = s.col_c[a];
            c.gb_col_tid[a] = s.col_t[a];
        }
        c.gb_row_const = s.row_0;
        c.gb_col_const = s.col_0;
        c.gb_loop_step = s.loop_step;
        c.gb_step_advances_row = s.step_adv_row;
        c.scale_bytes = u_scale;
        c.extra_bytes = u_extra;
        c.is_write = s.is_write;
        c.is_read = !s.is_write;
        table_.push_back(std::move(c));
        return static_cast<int>(table_.size()) - 1;
    }

    int add_loop_finite(const LoopFiniteSpec& s) {
        const uint64_t step1 = std::max<uint64_t>(1ULL, s.step1);
        const uint64_t step2 = std::max<uint64_t>(1ULL, s.step2);
        const uint64_t step3 = std::max<uint64_t>(1ULL, s.step3);
        const uint64_t cmult = std::max<uint64_t>(1ULL, s.const_work_mult);
        const uint64_t bcyc = std::max<uint64_t>(4ULL, s.body_cycles);
        for (size_t i = 0; i < table_.size(); ++i) {
            auto& c = table_[i];
            if (c.kind == CanonicalCheckKind::LoopFinite &&
                c.param1_index == s.bound1 &&
                c.param2_index == s.bound2 &&
                c.param3_index == s.bound3 &&
                c.loop_step1 == step1 && c.loop_step2 == step2 && c.loop_step3 == step3 &&
                c.loop_grid_stride_axis1 == s.gs_axis1 && c.loop_grid_stride_axis2 == s.gs_axis2 &&
                c.loop_grid_stride_axis3 == s.gs_axis3 &&
                c.loop_bias1 == s.bias1 && c.loop_bias2 == s.bias2 && c.loop_bias3 == s.bias3 &&
                c.loop_is_shift1 == s.is_shift1 && c.loop_is_shift2 == s.is_shift2 && c.loop_is_shift3 == s.is_shift3) {
                c.max_loop_bound = std::min(c.max_loop_bound, s.max1);
                if (s.bound2 >= 0) c.max_loop_bound2 = std::min(c.max_loop_bound2, s.max2);
                if (s.bound3 >= 0) c.max_loop_bound3 = std::min(c.max_loop_bound3, s.max3);
                c.loop_const_work_mult = std::max(c.loop_const_work_mult, cmult);
                c.loop_body_cycles = std::max(c.loop_body_cycles, bcyc);
                return static_cast<int>(i);
            }
        }
        CanonicalCheck c;
        c.kind = CanonicalCheckKind::LoopFinite;
        c.param1_index = s.bound1;
        c.max_loop_bound = s.max1;
        c.param2_index = s.bound2;
        c.max_loop_bound2 = s.max2;
        c.param3_index = s.bound3;
        c.max_loop_bound3 = s.max3;
        c.loop_step1 = step1;
        c.loop_step2 = step2;
        c.loop_step3 = step3;
        c.loop_grid_stride_axis1 = s.gs_axis1;
        c.loop_grid_stride_axis2 = s.gs_axis2;
        c.loop_grid_stride_axis3 = s.gs_axis3;
        c.loop_bias1 = s.bias1;
        c.loop_bias2 = s.bias2;
        c.loop_bias3 = s.bias3;
        c.loop_is_shift1 = s.is_shift1;
        c.loop_is_shift2 = s.is_shift2;
        c.loop_is_shift3 = s.is_shift3;
        c.loop_const_work_mult = cmult;
        c.loop_body_cycles = bcyc;
        table_.push_back(std::move(c));
        return static_cast<int>(table_.size()) - 1;
    }

    int add_no_s32_overflow(const S32UpperBound& u) {
        if (!u.valid || u.is_pure_const()) return -1;
        for (size_t i = 0; i < table_.size(); ++i) {
            if (table_[i].kind == CanonicalCheckKind::NoS32Overflow && table_[i].s32_ub == u) {
                return static_cast<int>(i);
            }
        }
        CanonicalCheck c;
        c.kind = CanonicalCheckKind::NoS32Overflow;
        c.s32_ub = u;
        table_.push_back(std::move(c));
        return static_cast<int>(table_.size()) - 1;
    }

private:
    std::vector<CanonicalCheck>& table_;
};

struct CfgSpan {
    int origin_bb = -1;
    int origin_stmt = -1;
    int dst_bb = -1;
    int dst_stmt = -1;
};

struct AccessSite {
    int bb_id = -1;
    int stmt_idx = -1;
    const std::vector<DominatedGuard>* inst_guards = nullptr;
};

struct ParamBoundQuery {
    bool strict = true;
    int64_t delta = 0;
    std::vector<S32UpperBound>* needed_ubs = nullptr;
    int* prod_factors = nullptr;
    int* prod_count = nullptr;
};

struct ShiftedBoundQuery {
    int64_t scale = 1;
    int64_t total_const_off = 0;
    bool strict = true;
    int64_t eff_const_off = 0;
    std::vector<S32UpperBound>* needed_ubs = nullptr;
};

struct Index2DDesc {
    std::string row_reg;
    int stride_p = -1;
    std::string col_reg;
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

struct GlobalSaceRequest {
    const SymbolicExpr* gexpr = nullptr;
    std::string mem_base_reg;
    int64_t mem_const_off = 0;
    uint32_t access_bytes = 0;
    uint32_t req_align = 1;
    bool is_write = false;
    AccessSite site;
};

struct SharedSaceRequest {
    const PtxStmt* st = nullptr;
    const SymbolicExpr* sh_expr = nullptr;
    std::string shared_symbol;
    uint64_t shared_static_size = 0;
    uint32_t access_bytes = 0;
    uint32_t req_align = 1;
    int bb_id = -1;
    int stmt_idx = -1;
};

struct SharedSaceResult {
    bool proven_const = false;
    bool proven_precond = false;
    int precond_id = -1;
};

struct StmtAccessCtx {
    const PtxStmt* st = nullptr;
    const SymbolicExpr* addr_expr = nullptr;
    int bb_id = -1;
    int stmt_idx = -1;
    bool space_form_ok = false;
    bool is_write = false;
};

struct CoalKey {
    std::string base_reg;
    int ptr_param = -1;
    bool is_write = false;
    std::string pred;
    bool pred_neg = false;
    bool operator==(const CoalKey& o) const {
        return base_reg == o.base_reg && ptr_param == o.ptr_param &&
               is_write == o.is_write && pred == o.pred && pred_neg == o.pred_neg;
    }
};

struct SaceProverContext {
    const PtxModule& mod;
    const PtxFunction& fn;
    const AnalysisConfig& cfg;

    FunctionAnalysisResult res;
    PreconditionTableBuilder preconds;
    std::unordered_map<std::string, int> param_name_to_idx;
    std::unordered_map<std::string, PtxSharedDecl> shared_map;
    std::unordered_map<std::string, PtxGlobalDecl> global_map;
    std::unordered_map<std::string, PtxConstDecl> const_map;
    std::unordered_map<std::string, PtxLocalDecl> local_map;
    std::vector<NaturalLoop> natural_loops;
    std::vector<int> stmt_to_bb;
    std::unordered_map<std::string, int> def_count;
    std::unordered_map<std::string, std::unordered_set<int>> reg_def_bbs;
    std::unordered_map<std::string, std::unordered_map<int, std::vector<int>>> reg_def_stmts_in_bb;
    std::unordered_map<std::string, std::pair<int, int>> single_def_loc;
    SymbolicPassOutput sym;
    std::unordered_map<int, std::vector<DominatedGuard>> block_guards;
    int n_cfg_blocks = 0;

    SaceProverContext(const PtxModule& m, const PtxFunction& f, const AnalysisConfig& c)
        : mod(m), fn(f), cfg(c), res(),
          preconds(init_precond_vec(res)),
          n_cfg_blocks(static_cast<int>(f.blocks.size())) {
        res.func_name = f.name;
    }

    static std::vector<CanonicalCheck>& init_precond_vec(FunctionAnalysisResult& r) {
        r.preconditions = std::make_shared<CanonicalPreconditionSet>();
        return r.preconditions->checks;
    }

    int def_cnt(const std::string& r) const {
        auto it = def_count.find(r);
        return (it != def_count.end()) ? it->second : 0;
    }

    // Sound SSA single-def dominance query (W1): `def_count <= 1` alone is UNSOUND inside loops where
    // a register is used before its sole definition in the same basic block!
    bool reg_dom_stmt(const std::string& r, int use_bb, int use_stmt_id) const {
        if (r.empty() || r[0] != '%') return true;
        auto dcit = def_count.find(r);
        if (dcit == def_count.end() || dcit->second == 0) return true;
        if (dcit->second > 1) return false;
        auto loc = single_def_loc.find(r);
        if (loc == single_def_loc.end()) return false;
        int dbb = loc->second.first;
        int dstmt = loc->second.second;
        return (dbb == use_bb) ? (dstmt < use_stmt_id) : fn.dominates(dbb, use_bb);
    }

    bool has_def_in_range(const std::string& r, int bb_id, int lo_stmt, int hi_stmt) const {
        auto it = reg_def_stmts_in_bb.find(r);
        if (it == reg_def_stmts_in_bb.end()) return false;
        auto bit = it->second.find(bb_id);
        if (bit == it->second.end()) return false;
        for (int sid : bit->second) {
            if (sid >= lo_stmt && sid < hi_stmt) return true;
        }
        return false;
    }

    // Sound def-kill query: returns true iff NO definition of `reg` can execute on ANY CFG path
    // from `(origin_bb, origin_stmt)` to `(dst_bb, dst_stmt)` without re-executing `origin_stmt`.
    bool is_reg_unmodified_since(
        const std::string& r, const CfgSpan& sp,
        const std::unordered_set<int>* ignore_blocks = nullptr) const {
        if (r.empty() || r[0] != '%') return true;
        auto dit = reg_def_bbs.find(r);
        if (dit == reg_def_bbs.end() || dit->second.empty()) return true;
        if (sp.origin_bb < 0 || sp.origin_bb >= n_cfg_blocks ||
            sp.dst_bb < 0 || sp.dst_bb >= n_cfg_blocks) return false;

        if (sp.origin_bb == sp.dst_bb && sp.origin_stmt < sp.dst_stmt) {
            return !has_def_in_range(r, sp.origin_bb, sp.origin_stmt + 1, sp.dst_stmt);
        }
        if (has_def_in_range(r, sp.origin_bb, sp.origin_stmt + 1, fn.blocks[sp.origin_bb].end_stmt)) return false;
        if (has_def_in_range(r, sp.dst_bb, fn.blocks[sp.dst_bb].start_stmt, sp.dst_stmt)) return false;

        std::vector<uint8_t> fwd(n_cfg_blocks, 0);
        std::vector<int> q;
        for (int nxt : fn.blocks[sp.origin_bb].succs) {
            if (nxt != sp.origin_bb && (!ignore_blocks || !ignore_blocks->count(nxt) || nxt == sp.dst_bb) && !fwd[nxt]) {
                fwd[nxt] = 1;
                q.push_back(nxt);
            }
        }
        for (size_t qi = 0; qi < q.size(); ++qi) {
            int cur = q[qi];
            if (ignore_blocks && ignore_blocks->count(cur) && cur == sp.dst_bb) continue;
            for (int nxt : fn.blocks[cur].succs) {
                if (nxt != sp.origin_bb && (!ignore_blocks || !ignore_blocks->count(nxt) || nxt == sp.dst_bb) && !fwd[nxt]) {
                    fwd[nxt] = 1;
                    q.push_back(nxt);
                }
            }
        }
        if (!fwd[sp.dst_bb]) return false;

        std::vector<uint8_t> bwd(n_cfg_blocks, 0);
        q.clear();
        for (int p : fn.blocks[sp.dst_bb].preds) {
            if (p != sp.origin_bb && (!ignore_blocks || !ignore_blocks->count(p)) && !bwd[p]) {
                bwd[p] = 1;
                q.push_back(p);
            }
        }
        for (size_t qi = 0; qi < q.size(); ++qi) {
            int cur = q[qi];
            for (int p : fn.blocks[cur].preds) {
                if (p != sp.origin_bb && (!ignore_blocks || !ignore_blocks->count(p)) && !bwd[p]) {
                    bwd[p] = 1;
                    q.push_back(p);
                }
            }
        }
        for (int def_bb : dit->second) {
            if (ignore_blocks && ignore_blocks->count(def_bb)) continue;
            if (def_bb == sp.origin_bb) continue;
            if (def_bb == sp.dst_bb) {
                if (bwd[sp.dst_bb] && has_def_in_range(r, sp.dst_bb, sp.dst_stmt, fn.blocks[sp.dst_bb].end_stmt)) {
                    return false;
                }
                continue;
            }
            if (fwd[def_bb] && bwd[def_bb]) return false;
        }
        return true;
    }

    bool guard_valid_at(const DominatedGuard& g, int bb_id, int stmt_idx) const {
        if (g.origin_bb < 0 || g.origin_stmt < 0) return false;
        CfgSpan sp{g.origin_bb, g.origin_stmt, bb_id, stmt_idx};
        if (!g.index_reg.empty() && !is_reg_unmodified_since(g.index_reg, sp)) return false;
        if (!g.bound_reg.empty() && !is_reg_unmodified_since(g.bound_reg, sp)) return false;
        return true;
    }
};

// ============================================================================
// Stage 2: Path-Sensitive Dominator Guard Collection
// ============================================================================

bool extract_lt_guard_single(
    const SaceProverContext& ctx, const std::string& pred, bool pred_true_means_safe, DominatedGuard& out_g) {
    auto it = ctx.sym.pred_defs.find(pred);
    if (it == ctx.sym.pred_defs.end()) return false;
    const auto& f = it->second;
    const auto& exprs = ctx.res.reg_exprs;
    out_g.origin_bb = f.def_bb;
    out_g.origin_stmt = f.def_stmt;

    // Unsigned `ne 0` / `!(eq 0)` / `> c` -> `>= 1` for pre-header `if (N == 0) goto exit;`!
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
        if (!pos_reg.empty() && pos_reg[0] == '%' && ctx.def_cnt(pos_reg) <= 1) {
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
            (ctx.def_cnt(nonneg_reg) <= 1 || ctx.sym.iv_facts.count(nonneg_reg))) {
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
    if (ctx.def_cnt(idx_r) <= 1) {
        auto eqit = ctx.sym.reg_equiv.find(idx_r);
        if (eqit != ctx.sym.reg_equiv.end() && ctx.def_cnt(eqit->second) <= 1) {
            idx_r = eqit->second;
        }
    }
    const bool single_or_iv = (ctx.def_cnt(idx_r) <= 1 || ctx.sym.iv_facts.count(idx_r) > 0);
    if (!single_or_iv && idx_tid_ax < 0) return false;

    auto ie = exprs.find(idx_r);
    if (ie == exprs.end() && idx_tid_ax < 0) return false;
    const bool need_nonneg_guard =
        (idx_tid_ax >= 0) ? false : (!f.is_unsigned && !(ie != exprs.end() && ie->second.is_known_nonneg));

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
            auto ait = ctx.sym.add_const_alias.find(bnd_r);
            if (ait != ctx.sym.add_const_alias.end() && ait->second.second <= 0) {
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
        ctx.sym.reg_is_tid_axis.count(bnd_r) > 0 && ctx.def_cnt(bnd_r) <= 1 &&
        (f.is_unsigned || (ie != exprs.end() && ie->second.is_known_nonneg))) {
        out_g.index_reg = idx_r;
        out_g.bound_reg = bnd_r;
        out_g.strict_lt = strict;
        out_g.is_reg_le_reg = true;
        out_g.requires_nonneg = !f.is_unsigned;
        return true;
    }
    return false;
}

void collect_pred_guards(
    const SaceProverContext& ctx, const std::string& raw_pred, bool pred_true_means_safe,
    std::vector<DominatedGuard>& out, int depth) {
    if (depth > 4) return;
    std::string pred = trim_ws(raw_pred);
    if (!pred.empty() && pred[0] == '!') {
        pred = trim_ws(pred.substr(1));
        pred_true_means_safe = !pred_true_means_safe;
    }
    DominatedGuard g;
    if (extract_lt_guard_single(ctx, pred, pred_true_means_safe, g)) {
        out.push_back(g);
        return;
    }
    if (pred_true_means_safe) {
        auto ait = ctx.sym.pred_and_defs.find(pred);
        if (ait != ctx.sym.pred_and_defs.end()) {
            collect_pred_guards(ctx, ait->second.first, true, out, depth + 1);
            collect_pred_guards(ctx, ait->second.second, true, out, depth + 1);
        }
    } else {
        auto oit = ctx.sym.pred_or_defs.find(pred);
        if (oit != ctx.sym.pred_or_defs.end()) {
            collect_pred_guards(ctx, oit->second.first, false, out, depth + 1);
            collect_pred_guards(ctx, oit->second.second, false, out, depth + 1);
        }
    }
}

void mark_loop_entry_bound_guards(SaceProverContext& ctx) {
    const auto& fn = ctx.fn;
    const auto& exprs = ctx.res.reg_exprs;
    // Soundness (bottom-tested do-while loops): ONLY grant loop IV upper bound for SACE
    // if a dominating pre-header guard proves `init < bound_param` BEFORE loop entry (iteration 0)!
    for (auto& lp : ctx.natural_loops) {
        if (lp.iv_param_upper < 0 || lp.header_block < 0) continue;
        auto git = ctx.block_guards.find(lp.header_block);
        if (git == ctx.block_guards.end()) continue;
        int hdr_start = fn.blocks[lp.header_block].start_stmt;
        for (const auto& g : git->second) {
            if (g.origin_bb < 0 || g.origin_stmt < 0 || lp.body_blocks.count(g.origin_bb)) continue;
            CfgSpan sp{g.origin_bb, g.origin_stmt, lp.header_block, hdr_start};
            if (!g.is_nonneg_lower_bound &&
                g.bound_param_index == lp.iv_param_upper &&
                g.strict_lt && g.bound_param_delta <= 0 &&
                (g.index_reg == lp.iv_reg || (!lp.iv_init_src.empty() && g.index_reg == lp.iv_init_src))) {
                if (ctx.is_reg_unmodified_since(g.index_reg, sp, &lp.body_blocks) &&
                    (g.bound_reg.empty() || ctx.is_reg_unmodified_since(g.bound_reg, sp, &lp.body_blocks))) {
                    lp.has_entry_bound_guard = true;
                    break;
                }
            }
            if (lp.iv_init_is_const && g.is_nonneg_lower_bound &&
                !lp.iv_bound_reg.empty() && g.min_lower_bound >= lp.iv_init + 1) {
                bool same_bound = (g.index_reg == lp.iv_bound_reg);
                bool via_param_reload = false;
                if (!same_bound && lp.iv_param_upper >= 0 &&
                    ctx.def_cnt(g.index_reg) <= 1 && ctx.def_cnt(lp.iv_bound_reg) <= 1) {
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
                        (via_param_reload || ctx.is_reg_unmodified_since(lp.iv_bound_reg, sp, &lp.body_blocks))) {
                        lp.has_entry_bound_guard = true;
                        break;
                    }
                }
            }
        }
    }
}

void collect_dominated_guards(SaceProverContext& ctx) {
    const auto& fn = ctx.fn;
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
            collect_pred_guards(ctx, br.guard_pred, !br.guard_negated, gs, 0);
            for (const auto& g : gs) {
                for (const auto& other : fn.blocks) {
                    if (fn.dominates(taken_bb, other.id)) ctx.block_guards[other.id].push_back(g);
                }
            }
        }
        if (fn.blocks[fallthrough_bb].preds.size() == 1) {
            std::vector<DominatedGuard> gs;
            collect_pred_guards(ctx, br.guard_pred, br.guard_negated, gs, 0);
            for (const auto& g : gs) {
                for (const auto& other : fn.blocks) {
                    if (fn.dominates(fallthrough_bb, other.id)) ctx.block_guards[other.id].push_back(g);
                }
            }
        }
    }
    mark_loop_entry_bound_guards(ctx);
}

// ============================================================================
// Stage 3 Helpers: Bound Queries & Recursive N-D Factor Resolution
// ============================================================================

int64_t get_min_lower_bound(const SaceProverContext& ctx, const std::string& reg, const AccessSite& site) {
    int64_t best = -1;
    const auto& exprs = ctx.res.reg_exprs;
    auto ie = exprs.find(reg);
    if (ie != exprs.end()) {
        if (ie->second.has_const_range && ie->second.min_val >= 0) {
            best = std::max(best, ie->second.min_val);
        } else if (ie->second.is_known_nonneg) {
            best = std::max<int64_t>(best, 0);
        }
    }
    if (site.inst_guards) {
        for (const auto& g : *site.inst_guards) {
            if (g.is_nonneg_lower_bound && !g.is_unsigned_nonzero_only &&
                g.index_reg == reg && ctx.guard_valid_at(g, site.bb_id, site.stmt_idx)) {
                best = std::max(best, g.min_lower_bound);
            }
        }
    }
    auto git = ctx.block_guards.find(site.bb_id);
    if (git != ctx.block_guards.end()) {
        for (const auto& g : git->second) {
            if (g.is_nonneg_lower_bound && !g.is_unsigned_nonzero_only &&
                g.index_reg == reg && ctx.guard_valid_at(g, site.bb_id, site.stmt_idx)) {
                best = std::max(best, g.min_lower_bound);
            }
        }
    }
    return best;
}

bool try_prove_nonneg(
    const SaceProverContext& ctx, const std::string& reg, const AccessSite& site,
    std::vector<S32UpperBound>& needed_ubs) {
    const auto& exprs = ctx.res.reg_exprs;
    if (get_min_lower_bound(ctx, reg, site) >= 0) {
        // Soundness: ALWAYS propagate any non-constant s32_ub attached to reg (including
        // conditional 32-bit wrap bounds and divisor req_pos_params), never let is_known_nonneg mask it!
        auto ie = exprs.find(reg);
        if (ie != exprs.end() && ie->second.s32_ub.valid && !ie->second.s32_ub.is_pure_const()) {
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
}

// Soundness: check if ANY def of `reg` inside `lp.body_blocks` can execute BEFORE `(bb_id, stmt_idx)`
// within the same loop iteration (without passing back through `lp.header_block`)!
bool is_iv_stepped_before_stmt(
    const SaceProverContext& ctx, const NaturalLoop& lp, const std::string& reg, int bb_id, int stmt_idx) {
    const auto& fn = ctx.fn;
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
            if (first_def_si < stmt_idx) return true;
        } else {
            std::vector<int> q;
            std::unordered_set<int> vis;
            for (int nxt : fn.blocks[step_bb].succs) {
                if (nxt != lp.header_block && lp.body_blocks.count(nxt) && vis.insert(nxt).second) {
                    q.push_back(nxt);
                }
            }
            for (size_t qi = 0; qi < q.size(); ++qi) {
                int cur = q[qi];
                if (cur == bb_id) return true;
                for (int nxt : fn.blocks[cur].succs) {
                    if (nxt != lp.header_block && lp.body_blocks.count(nxt) && vis.insert(nxt).second) {
                        q.push_back(nxt);
                    }
                }
            }
        }
    }
    return false;
}

// Sound N-factor Quotient Cancellation Theorem (supports single-step AND chained `div_defs`):
// If `reg == num / prod(S)` and `0 <= num < prod(M)` with multiset `S ⊂ M`, all `d in S` > 0,
// and `prod(M) <= INT32_MAX`, then `0 <= reg < prod(M \ S)`!
int find_div_quotient_bound(
    const SaceProverContext& ctx, const std::string& reg, const AccessSite& site, ParamBoundQuery& q) {
    if (!ctx.sym.div_defs.count(reg) || !ctx.reg_dom_stmt(reg, site.bb_id, site.stmt_idx)) return -1;
    const auto& exprs = ctx.res.reg_exprs;
    auto git = ctx.block_guards.find(site.bb_id);
    int acc_denoms[KG_MAX_PROD_FACTORS];
    int acc_cnt = 0;
    std::string cur_r = reg;

    for (int hop = 0; hop < 4; ++hop) {
        auto dit = ctx.sym.div_defs.find(cur_r);
        if (dit == ctx.sym.div_defs.end() || !ctx.reg_dom_stmt(cur_r, site.bb_id, site.stmt_idx)) break;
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
                        used[mi] = true;
                        found = true;
                        break;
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
                if (!ctx.guard_valid_at(g, site.bb_id, site.stmt_idx)) continue;
                int rem_f[KG_MAX_PROD_FACTORS];
                int rem_c = 0;
                if (!try_cancel_multiset(g.bound_prod_params, g.bound_prod_count, rem_f, rem_c)) continue;
                if (rem_c >= 2 && (!q.prod_factors || !q.prod_count)) continue;
                std::vector<S32UpperBound> cand_ubs;
                if (g.requires_nonneg && !try_prove_nonneg(ctx, cur_r, site, cand_ubs)) continue;
                S32UpperBound prod_ub;
                prod_ub.valid = true;
                prod_ub.prod_count = g.bound_prod_count;
                for (int mi = 0; mi < g.bound_prod_count; ++mi) prod_ub.prod_factors[mi] = g.bound_prod_params[mi];
                bool ok_rp = true;
                for (int di = 0; di < acc_cnt && ok_rp; ++di) ok_rp = prod_ub.add_req_pos(acc_denoms[di]);
                if (!ok_rp) continue;
                cand_ubs.push_back(prod_ub);
                q.strict = true;
                q.delta = 0;
                if (rem_c >= 2) {
                    for (int ri = 0; ri < rem_c; ++ri) q.prod_factors[ri] = rem_f[ri];
                    *q.prod_count = rem_c;
                }
                q.needed_ubs->insert(q.needed_ubs->end(), cand_ubs.begin(), cand_ubs.end());
                return rem_f[0];
            }
            return -1;
        };
        int qp = site.inst_guards ? try_div_guards(*site.inst_guards) : -1;
        if (qp < 0 && git != ctx.block_guards.end()) qp = try_div_guards(git->second);
        if (qp >= 0) return qp;

        // Also cancel against `cur_r`'s intrinsic `ub_factors` (e.g. `(idx % (C*H*W)) / (H*W) < C`)
        auto ce_it = exprs.find(cur_r);
        if (ce_it != exprs.end() && ce_it->second.ub_factor_count > acc_cnt &&
            ctx.reg_dom_stmt(cur_r, site.bb_id, site.stmt_idx)) {
            int rem_f[KG_MAX_PROD_FACTORS];
            int rem_c = 0;
            if (try_cancel_multiset(ce_it->second.ub_factors, ce_it->second.ub_factor_count, rem_f, rem_c) &&
                (rem_c == 1 || (q.prod_factors && q.prod_count))) {
                std::vector<S32UpperBound> cand_ubs;
                if (try_prove_nonneg(ctx, cur_r, site, cand_ubs)) {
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
                        q.strict = true;
                        q.delta = 0;
                        if (rem_c >= 2) {
                            for (int ri = 0; ri < rem_c; ++ri) q.prod_factors[ri] = rem_f[ri];
                            *q.prod_count = rem_c;
                        }
                        q.needed_ubs->insert(q.needed_ubs->end(), cand_ubs.begin(), cand_ubs.end());
                        return rem_f[0];
                    }
                }
            }
        }
    }
    return -1;
}

int find_param_upper_bound(
    const SaceProverContext& ctx, const std::string& reg, const AccessSite& site, ParamBoundQuery& q) {
    q.strict = true;
    q.delta = 0;
    if (q.prod_count) *q.prod_count = 0;
    const auto& exprs = ctx.res.reg_exprs;
    int best_p = -1;
    bool best_strict = true;
    int64_t best_delta = 1; // prefer tighter (more negative) delta, e.g. idx < N - 1 over idx < N!
    std::vector<S32UpperBound> best_ubs;

    auto consider_guards = [&](const std::vector<DominatedGuard>& gs) {
        for (const auto& g : gs) {
            if (!g.is_nonneg_lower_bound && g.index_reg == reg &&
                g.bound_param_index >= 0 && g.bound_prod_count < 2 &&
                ctx.guard_valid_at(g, site.bb_id, site.stmt_idx)) {
                std::vector<S32UpperBound> cand_ubs;
                if (g.requires_nonneg && !try_prove_nonneg(ctx, reg, site, cand_ubs)) continue;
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
    if (site.inst_guards) consider_guards(*site.inst_guards);
    auto git = ctx.block_guards.find(site.bb_id);
    if (git != ctx.block_guards.end()) consider_guards(git->second);
    if (best_p >= 0) {
        q.strict = best_strict;
        q.delta = best_delta;
        q.needed_ubs->insert(q.needed_ubs->end(), best_ubs.begin(), best_ubs.end());
        return best_p;
    }

    auto it = exprs.find(reg);
    if (it != exprs.end() && it->second.iv_bound_param_index >= 0 && ctx.reg_dom_stmt(reg, site.bb_id, site.stmt_idx)) {
        std::vector<S32UpperBound> cand_ubs;
        if (try_prove_nonneg(ctx, reg, site, cand_ubs)) {
            q.strict = true;
            q.delta = 0;
            q.needed_ubs->insert(q.needed_ubs->end(), cand_ubs.begin(), cand_ubs.end());
            return it->second.iv_bound_param_index;
        }
    }

    int div_p = find_div_quotient_bound(ctx, reg, site, q);
    if (div_p >= 0) return div_p;

    // Compound-product guard (`reg < P0 * ... * P_{k-1}`, k in 2..5) when caller supports Rect2D / ProdND
    if (q.prod_factors && q.prod_count) {
        auto try_prod_guards = [&](const std::vector<DominatedGuard>& gs) -> int {
            for (const auto& g : gs) {
                if (g.is_nonneg_lower_bound || g.index_reg != reg ||
                    g.bound_prod_count < 2 || !g.strict_lt || g.bound_param_delta != 0) continue;
                if (!ctx.guard_valid_at(g, site.bb_id, site.stmt_idx)) continue;
                std::vector<S32UpperBound> cand_ubs;
                if (g.requires_nonneg && !try_prove_nonneg(ctx, reg, site, cand_ubs)) continue;
                q.strict = true;
                q.delta = 0;
                for (int fi = 0; fi < g.bound_prod_count; ++fi) q.prod_factors[fi] = g.bound_prod_params[fi];
                *q.prod_count = g.bound_prod_count;
                q.needed_ubs->insert(q.needed_ubs->end(), cand_ubs.begin(), cand_ubs.end());
                return g.bound_prod_params[0];
            }
            return -1;
        };
        int pp = site.inst_guards ? try_prod_guards(*site.inst_guards) : -1;
        if (pp < 0 && git != ctx.block_guards.end()) pp = try_prod_guards(git->second);
        if (pp >= 0) return pp;

        if (it != exprs.end() && it->second.ub_factor_count >= 2 && ctx.reg_dom_stmt(reg, site.bb_id, site.stmt_idx)) {
            std::vector<S32UpperBound> cand_ubs;
            if (try_prove_nonneg(ctx, reg, site, cand_ubs)) {
                q.strict = true;
                q.delta = 0;
                for (int fi = 0; fi < it->second.ub_factor_count; ++fi) q.prod_factors[fi] = it->second.ub_factors[fi];
                *q.prod_count = it->second.ub_factor_count;
                q.needed_ubs->insert(q.needed_ubs->end(), cand_ubs.begin(), cand_ubs.end());
                return it->second.ub_factors[0];
            }
        }
    }

    for (const auto& lp : ctx.natural_loops) {
        if (lp.iv_reg == reg && lp.iv_param_upper >= 0 && lp.has_entry_bound_guard &&
            lp.body_blocks.count(site.bb_id) &&
            !is_iv_stepped_before_stmt(ctx, lp, reg, site.bb_id, site.stmt_idx)) {
            std::vector<S32UpperBound> cand_ubs;
            if (try_prove_nonneg(ctx, reg, site, cand_ubs)) {
                q.strict = true;
                q.delta = 0;
                q.needed_ubs->insert(q.needed_ubs->end(), cand_ubs.begin(), cand_ubs.end());
                return lp.iv_param_upper;
            }
        }
    }
    return -1;
}

int find_shifted_param_upper_bound(
    const SaceProverContext& ctx, const std::string& base_idx_reg, const AccessSite& site, ShiftedBoundQuery& q) {
    auto try_guard_list = [&](const std::vector<DominatedGuard>& gs) -> int {
        for (const auto& g : gs) {
            if (g.is_nonneg_lower_bound || g.bound_param_index < 0 || g.bound_prod_count >= 2) continue;
            if (!ctx.guard_valid_at(g, site.bb_id, site.stmt_idx)) continue;
            CfgSpan sp{g.origin_bb, g.origin_stmt, site.bb_id, site.stmt_idx};
            if (!ctx.is_reg_unmodified_since(base_idx_reg, sp)) continue;
            std::vector<S32UpperBound> cand_ubs;
            if (g.requires_nonneg && !try_prove_nonneg(ctx, g.index_reg, site, cand_ubs)) continue;
            int64_t bnd_adj = g.bound_param_delta * q.scale;
            auto oit = ctx.sym.or_const_alias.find(g.index_reg);
            if (oit != ctx.sym.or_const_alias.end() && oit->second.first == base_idx_reg) {
                int64_t alias_bytes = oit->second.second * q.scale;
                int64_t eff_off = q.total_const_off - alias_bytes + bnd_adj;
                if (q.total_const_off >= alias_bytes && eff_off >= 0 &&
                    try_prove_nonneg(ctx, base_idx_reg, site, cand_ubs)) {
                    q.strict = g.strict_lt;
                    q.eff_const_off = eff_off;
                    q.needed_ubs->insert(q.needed_ubs->end(), cand_ubs.begin(), cand_ubs.end());
                    return g.bound_param_index;
                }
            }
            auto ait = ctx.sym.add_const_alias.find(g.index_reg);
            if (ait != ctx.sym.add_const_alias.end() && ait->second.first == base_idx_reg) {
                int64_t shift_bytes = ait->second.second * q.scale;
                // For negative shift (e.g. idx - 3 < N with access at idx - 3), g.index_reg >= 0 proves base + shift >= 0
                // AND base_idx_reg must not have wrapped negative in 32-bit signed!
                if (q.total_const_off >= shift_bytes &&
                    try_prove_nonneg(ctx, base_idx_reg, site, cand_ubs)) {
                    int64_t eff_off = std::max<int64_t>(0, q.total_const_off - shift_bytes + bnd_adj);
                    q.strict = g.strict_lt;
                    q.eff_const_off = eff_off;
                    q.needed_ubs->insert(q.needed_ubs->end(), cand_ubs.begin(), cand_ubs.end());
                    return g.bound_param_index;
                }
            }
        }
        return -1;
    };
    int bp = site.inst_guards ? try_guard_list(*site.inst_guards) : -1;
    if (bp >= 0) return bp;
    auto git = ctx.block_guards.find(site.bb_id);
    if (git != ctx.block_guards.end()) return try_guard_list(git->second);
    return -1;
}

bool resolve_2d_ub_factors(
    const SaceProverContext& ctx, const Index2DDesc& d, const AccessSite& site, UbFactorsResult& out, int depth);

bool resolve_reg_ub_factors(
    const SaceProverContext& ctx, const std::string& reg, const AccessSite& site, UbFactorsResult& out, int depth) {
    if (depth > 5 || reg.empty() || reg[0] != '%') return false;
    auto cit = ctx.sym.reg_is_ctaid_axis.find(reg);
    if (cit != ctx.sym.reg_is_ctaid_axis.end()) {
        out = UbFactorsResult{};
        out.factors[0] = (cit->second == 0) ? KG_FACTOR_NCT_X : ((cit->second == 1) ? KG_FACTOR_NCT_Y : KG_FACTOR_NCT_Z);
        out.count = 1;
        return true;
    }
    auto tit = ctx.sym.reg_is_tid_axis.find(reg);
    if (tit != ctx.sym.reg_is_tid_axis.end()) {
        out = UbFactorsResult{};
        out.factors[0] = (tit->second == 0) ? KG_FACTOR_NTD_X : ((tit->second == 1) ? KG_FACTOR_NTD_Y : KG_FACTOR_NTD_Z);
        out.count = 1;
        return true;
    }
    int pf[KG_MAX_PROD_FACTORS];
    int pc = 0;
    std::vector<S32UpperBound> ubs;
    ParamBoundQuery pq;
    pq.needed_ubs = &ubs;
    pq.prod_factors = pf;
    pq.prod_count = &pc;
    int p = find_param_upper_bound(ctx, reg, site, pq);
    if (p >= 0 && pq.strict && pq.delta == 0) {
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
    const auto& exprs = ctx.res.reg_exprs;
    auto eit = exprs.find(reg);
    if (eit != exprs.end() && eit->second.is_2d_index && eit->second.stride_param_index >= 0 &&
        eit->second.row_const_shift == 0 && !eit->second.row_reg.empty() && !eit->second.col_reg.empty()) {
        Index2DDesc d{eit->second.row_reg, eit->second.stride_param_index, eit->second.col_reg};
        return resolve_2d_ub_factors(ctx, d, site, out, depth);
    }
    return false;
}

bool resolve_2d_ub_factors(
    const SaceProverContext& ctx, const Index2DDesc& d, const AccessSite& site, UbFactorsResult& out, int depth) {
    if (depth > 5 || d.stride_p < 0 || d.row_reg.empty() || d.col_reg.empty()) return false;
    const auto& exprs = ctx.res.reg_exprs;

    // D1: Standard N-D linearization `row * P + col` with `0 <= col < P` (or `col < grid/block <= P`)
    {
        UbFactorsResult rr, cr;
        if (resolve_reg_ub_factors(ctx, d.row_reg, site, rr, depth + 1) &&
            resolve_reg_ub_factors(ctx, d.col_reg, site, cr, depth + 1) &&
            rr.count >= 1 && rr.count < KG_MAX_PROD_FACTORS &&
            cr.count == 1 && (cr.factors[0] == d.stride_p || cr.factors[0] < 0)) {
            UbFactorsResult res_u;
            for (int i = 0; i < rr.count; ++i) res_u.factors[i] = rr.factors[i];
            res_u.factors[rr.count] = d.stride_p;
            res_u.count = rr.count + 1;
            if (res_u.merge_constraints_from(rr) && res_u.merge_constraints_from(cr) &&
                (cr.factors[0] == d.stride_p || res_u.add_le(cr.factors[0], d.stride_p))) {
                out = std::move(res_u);
                return true;
            }
        }
    }
    // D2: 2-step Q/O linearization `(r0 * S) * P + (q * P + d)` where `q < F0 <= S` and `d < P`
    auto row_it = exprs.find(d.row_reg);
    if (row_it != exprs.end() && row_it->second.is_2d_index && row_it->second.col_reg.empty() &&
        row_it->second.row_const_shift == 0 && row_it->second.stride_param_index >= 0 &&
        !row_it->second.row_reg.empty()) {
        int S = row_it->second.stride_param_index;
        UbFactorsResult r0_r, cr;
        if (resolve_reg_ub_factors(ctx, row_it->second.row_reg, site, r0_r, depth + 1) &&
            resolve_reg_ub_factors(ctx, d.col_reg, site, cr, depth + 1) &&
            r0_r.count >= 1 && r0_r.count + 2 <= KG_MAX_PROD_FACTORS &&
            cr.count == 2 && cr.factors[1] == d.stride_p && (cr.factors[0] == S || cr.factors[0] < 0)) {
            UbFactorsResult res_u;
            for (int i = 0; i < r0_r.count; ++i) res_u.factors[i] = r0_r.factors[i];
            res_u.factors[r0_r.count] = S;
            res_u.factors[r0_r.count + 1] = d.stride_p;
            res_u.count = r0_r.count + 2;
            if (res_u.merge_constraints_from(r0_r) && res_u.merge_constraints_from(cr) &&
                (cr.factors[0] == S || res_u.add_le(cr.factors[0], S))) {
                out = std::move(res_u);
                return true;
            }
        }
    }
    // D3: FlashAttn K/V loop pattern `iv * P + ((r0 * S) * P + d)` -> `(r0 * S + iv) * P + d`
    auto col_it = exprs.find(d.col_reg);
    if (col_it != exprs.end() && col_it->second.is_2d_index && col_it->second.stride_param_index == d.stride_p &&
        col_it->second.row_const_shift == 0 && !col_it->second.row_reg.empty() && !col_it->second.col_reg.empty()) {
        auto cr_it = exprs.find(col_it->second.row_reg);
        if (cr_it != exprs.end() && cr_it->second.is_2d_index && cr_it->second.col_reg.empty() &&
            cr_it->second.row_const_shift == 0 && cr_it->second.stride_param_index >= 0 &&
            !cr_it->second.row_reg.empty()) {
            int S = cr_it->second.stride_param_index;
            UbFactorsResult rr, r0_r, cc_r;
            if (resolve_reg_ub_factors(ctx, d.row_reg, site, rr, depth + 1) &&
                resolve_reg_ub_factors(ctx, cr_it->second.row_reg, site, r0_r, depth + 1) &&
                resolve_reg_ub_factors(ctx, col_it->second.col_reg, site, cc_r, depth + 1) &&
                rr.count == 1 && rr.factors[0] == S &&
                r0_r.count >= 1 && r0_r.count + 2 <= KG_MAX_PROD_FACTORS &&
                cc_r.count == 1 && (cc_r.factors[0] == d.stride_p || cc_r.factors[0] < 0)) {
                UbFactorsResult res_u;
                for (int i = 0; i < r0_r.count; ++i) res_u.factors[i] = r0_r.factors[i];
                res_u.factors[r0_r.count] = S;
                res_u.factors[r0_r.count + 1] = d.stride_p;
                res_u.count = r0_r.count + 2;
                if (res_u.merge_constraints_from(rr) && res_u.merge_constraints_from(r0_r) &&
                    res_u.merge_constraints_from(cc_r) &&
                    (cc_r.factors[0] == d.stride_p || res_u.add_le(cc_r.factors[0], d.stride_p))) {
                    for (const auto& lp : ctx.natural_loops) {
                        if (lp.iv_reg == d.row_reg && lp.iv_init_is_const && lp.iv_init == 0 &&
                            lp.iv_step > 1 && lp.iv_param_upper == S && lp.has_entry_bound_guard &&
                            lp.body_blocks.count(site.bb_id)) {
                            if (!is_iv_stepped_before_stmt(ctx, lp, d.row_reg, site.bb_id, site.stmt_idx)) {
                                res_u.step_iv_param = S;
                                res_u.step_iv_step = lp.iv_step;
                                res_u.step_iv_stride_param = d.stride_p;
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
}

// ============================================================================
// Stage 3A: Global Affine, Loop-Carried Pointer, and N-D Tensor Proofs
// ============================================================================

void finalize_global_precond_flags(
    SaceProverContext& ctx, int precond_id, uint32_t eff_req_align, bool uses_32bit_byte_offset) {
    auto& ep_ref = ctx.res.preconditions->checks[precond_id];
    ep_ref.req_ptr_align = std::max<uint32_t>(ep_ref.req_ptr_align, eff_req_align);
    ep_ref.uses_32bit_byte_offset = ep_ref.uses_32bit_byte_offset || uses_32bit_byte_offset;
}

bool prove_global_1d_and_const_access(
    SaceProverContext& ctx, const GlobalSaceRequest& req, int64_t total_const_off, int& out_precond_id) {
    const SymbolicExpr& gexpr = *req.gexpr;
    const auto& exprs = ctx.res.reg_exprs;
    int64_t w_bytes = static_cast<int64_t>(req.access_bytes);
    const uint32_t eff_req_align = std::max<uint32_t>(1u, req.req_align);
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
            ShiftedBoundQuery sq{gexpr.index_scale, total_const_off, true, eff_const_off, &needed_ubs};
            bparam = find_shifted_param_upper_bound(ctx, gexpr.index_reg, req.site, sq);
            if (bparam >= 0) {
                strict_lt = sq.strict;
                eff_const_off = sq.eff_const_off;
            }
        }
        if (bparam < 0) {
            needed_ubs.clear();
            if (total_const_off >= 0) {
                ParamBoundQuery pq{true, 0, &needed_ubs, bprod, &bprod_cnt};
                bparam = find_param_upper_bound(ctx, gexpr.index_reg, req.site, pq);
                strict_lt = pq.strict;
                bdelta = pq.delta;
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
                int64_t lb = get_min_lower_bound(ctx, gexpr.index_reg, req.site);
                int64_t lb_bytes = 0, lb_sum = 0;
                if (lb >= 0 && safe_mul_i64(lb, gexpr.index_scale, lb_bytes) &&
                    safe_add_i64(lb_bytes, total_const_off, lb_sum) && lb_sum >= 0) {
                    ParamBoundQuery pq{true, 0, &needed_ubs, nullptr, nullptr};
                    bparam = find_param_upper_bound(ctx, gexpr.index_reg, req.site, pq);
                    strict_lt = pq.strict;
                    bdelta = pq.delta;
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
            const bool has_scaled_mult =
                safe_mul_i64(gexpr.index_scale, static_cast<int64_t>(rem_eff_mult), scaled_mult);
            bool align_proven = (al_bytes <= 1) ||
                ((total_const_off % al_bytes == 0) && has_scaled_mult && (scaled_mult % al_bytes == 0));
            int64_t extra = 0;
            bool extra_ok = true;
            uint32_t align_div = 1;
            if (strict_lt) {
                if (eff_const_off == 0 && (total_const_off % w_bytes == 0) &&
                    w_bytes > gexpr.index_scale && (w_bytes % gexpr.index_scale == 0) &&
                    has_scaled_mult && (scaled_mult % w_bytes == 0)) {
                    align_div = static_cast<uint32_t>(w_bytes / gexpr.index_scale);
                    extra = 0;
                } else {
                    int64_t sum_w = 0;
                    extra_ok = safe_add_i64(eff_const_off, w_bytes, sum_w);
                    if (extra_ok) extra = std::max<int64_t>(0, sum_w - gexpr.index_scale);
                }
            } else {
                extra_ok = safe_add_i64(eff_const_off, w_bytes, extra);
            }
            if (used_rem_align && align_div <= 1) align_proven = false;
            if (align_proven && extra_ok) {
                if (bprod_cnt == 2) {
                    if (align_div == 1) {
                        for (const auto& u : needed_ubs) ctx.preconds.add_no_s32_overflow(u);
                        Rect2DSpec r2{gexpr.param_index, bprod[0], bprod[1], -1, gexpr.index_scale, extra, req.is_write, 1};
                        out_precond_id = ctx.preconds.add_2d_param(r2);
                        finalize_global_precond_flags(ctx, out_precond_id, eff_req_align, gexpr.uses_32bit_byte_offset);
                        return true;
                    }
                } else if (bprod_cnt >= 3) {
                    if (align_div == 1) {
                        for (const auto& u : needed_ubs) ctx.preconds.add_no_s32_overflow(u);
                        ProdNDSpec ps;
                        ps.ptr_pidx = gexpr.param_index;
                        ps.fcount = bprod_cnt;
                        for (int fi = 0; fi < bprod_cnt; ++fi) ps.factors[fi] = bprod[fi];
                        ps.scale = gexpr.index_scale;
                        ps.extra = extra;
                        ps.is_write = req.is_write;
                        out_precond_id = ctx.preconds.add_prod_nd(ps);
                        finalize_global_precond_flags(ctx, out_precond_id, eff_req_align, gexpr.uses_32bit_byte_offset);
                        return true;
                    }
                } else {
                    bool req_pos = (ie_it != exprs.end() && ie_it->second.iv_require_positive);
                    int align_p = gexpr.rope_denom_param_index;
                    if (align_p >= 0) req_pos = true;
                    for (const auto& u : needed_ubs) ctx.preconds.add_no_s32_overflow(u);
                    Linear1DSpec ls{
                        gexpr.param_index, bparam, gexpr.index_scale, extra,
                        req.is_write, align_div, req_pos, align_p};
                    out_precond_id = ctx.preconds.add_1d(ls);
                    finalize_global_precond_flags(ctx, out_precond_id, eff_req_align, gexpr.uses_32bit_byte_offset);
                    return true;
                }
            }
        }
    }

    // 2. 1D Grid-Indexed Proof (`ptr[blockIdx.*]`)
    if (total_const_off >= 0 && !gexpr.index_reg.empty() && gexpr.index_scale > 0 && !gexpr.is_2d_index) {
        auto cit = ctx.sym.reg_is_ctaid_axis.find(gexpr.index_reg);
        bool align_ok = (al_bytes <= 1) || ((total_const_off % al_bytes == 0) && (gexpr.index_scale % al_bytes == 0));
        int64_t extra = 0;
        if (cit != ctx.sym.reg_is_ctaid_axis.end() && align_ok && safe_add_i64(total_const_off, w_bytes, extra)) {
            out_precond_id = ctx.preconds.add_1d_grid(
                gexpr.param_index, cit->second, gexpr.index_scale, extra, req.is_write);
            finalize_global_precond_flags(ctx, out_precond_id, eff_req_align, gexpr.uses_32bit_byte_offset);
            return true;
        }
    }

    // 3. Constant-Offset Proof (`ptr[const]`)
    if (gexpr.is_exact_const_offset && gexpr.index_reg.empty() && !gexpr.is_2d_index &&
        gexpr.rope_denom_param_index < 0 && total_const_off >= 0 &&
        (al_bytes <= 1 || (total_const_off % al_bytes == 0))) {
        int64_t end_b = 0;
        if (safe_add_i64(total_const_off, w_bytes, end_b) && end_b >= w_bytes) {
            out_precond_id = ctx.preconds.add_const(gexpr.param_index, end_b, req.is_write);
            auto& ep_ref = ctx.res.preconditions->checks[out_precond_id];
            ep_ref.req_ptr_align = std::max<uint32_t>(ep_ref.req_ptr_align, eff_req_align);
            return true;
        }
    }
    return false;
}

bool prove_global_2d_param_access(
    SaceProverContext& ctx, const GlobalSaceRequest& req, int64_t total_const_off, int& out_precond_id) {
    const SymbolicExpr& gexpr = *req.gexpr;
    if (!gexpr.is_2d_index || gexpr.stride_param_index < 0 ||
        gexpr.row_reg.empty() || gexpr.col_reg.empty()) {
        return false;
    }
    const auto& exprs = ctx.res.reg_exprs;
    int64_t w_bytes = static_cast<int64_t>(req.access_bytes);
    const uint32_t eff_req_align = std::max<uint32_t>(1u, req.req_align);
    const int64_t al_bytes = static_cast<int64_t>(eff_req_align);
    std::vector<S32UpperBound> needed_ubs;

    bool r_strict = true, c_strict = true;
    int64_t r_delta = 0, c_delta = 0;
    int r_bound = -1;
    if (gexpr.row_const_shift != 0) {
        ShiftedBoundQuery rsq{1, gexpr.row_const_shift, true, gexpr.row_const_shift, &needed_ubs};
        r_bound = find_shifted_param_upper_bound(ctx, gexpr.row_reg, req.site, rsq);
        r_strict = rsq.strict;
        if (r_bound >= 0 && rsq.eff_const_off != 0) r_bound = -1;
    } else {
        ParamBoundQuery rpq{true, 0, &needed_ubs, nullptr, nullptr};
        r_bound = find_param_upper_bound(ctx, gexpr.row_reg, req.site, rpq);
        r_strict = rpq.strict;
        r_delta = rpq.delta;
    }
    int c_bound = -1;
    int64_t eff_const_off = total_const_off;
    int64_t scale = gexpr.index_scale > 0 ? gexpr.index_scale : w_bytes;
    if (total_const_off != 0) {
        ShiftedBoundQuery csq{scale, total_const_off, true, eff_const_off, &needed_ubs};
        c_bound = find_shifted_param_upper_bound(ctx, gexpr.col_reg, req.site, csq);
        if (c_bound >= 0) {
            c_strict = csq.strict;
            eff_const_off = csq.eff_const_off;
        }
    }
    if (c_bound < 0 && total_const_off >= 0) {
        ParamBoundQuery cpq{true, 0, &needed_ubs, nullptr, nullptr};
        c_bound = find_param_upper_bound(ctx, gexpr.col_reg, req.site, cpq);
        c_strict = cpq.strict;
        c_delta = cpq.delta;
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
    const uint32_t vec_align_div =
        (!scale_aligned && vec_col_aligned) ? static_cast<uint32_t>(al_bytes / scale) : 1u;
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
        for (const auto& u : needed_ubs) ctx.preconds.add_no_s32_overflow(u);
        if (gexpr.s32_ub.valid) ctx.preconds.add_no_s32_overflow(gexpr.s32_ub);
        uint32_t align_div = tight_vec_col_ok ? static_cast<uint32_t>(w_bytes / scale) : vec_align_div;
        int64_t extra = tight_vec_col_ok ? 0 : std::max<int64_t>(0, eff_plus_w - scale);
        Rect2DSpec r2{
            gexpr.param_index, r_bound, c_bound, gexpr.stride_param_index, scale, extra, req.is_write, align_div};
        out_precond_id = (c_bound == gexpr.stride_param_index)
                             ? ctx.preconds.add_2d_param(r2)
                             : ctx.preconds.add_2d_strided_param(r2);
        finalize_global_precond_flags(ctx, out_precond_id, eff_req_align, gexpr.uses_32bit_byte_offset);
        return true;
    }
    if (align_ok && gexpr.row_const_shift == 0) {
        auto cit = ctx.sym.reg_is_ctaid_axis.find(gexpr.row_reg);
        if (cit != ctx.sym.reg_is_ctaid_axis.end() && c_bound >= 0 && c_strict) {
            for (const auto& u : needed_ubs) ctx.preconds.add_no_s32_overflow(u);
            if (gexpr.s32_ub.valid) ctx.preconds.add_no_s32_overflow(gexpr.s32_ub);
            uint32_t align_div = tight_vec_col_ok ? static_cast<uint32_t>(w_bytes / scale) : vec_align_div;
            int64_t extra = tight_vec_col_ok ? 0 : std::max<int64_t>(0, eff_plus_w - scale);
            Grid2DSpec g2{
                gexpr.param_index, cit->second, gexpr.stride_param_index, c_bound, scale, extra, req.is_write, align_div};
            out_precond_id = ctx.preconds.add_2d_grid(g2);
            finalize_global_precond_flags(ctx, out_precond_id, eff_req_align, gexpr.uses_32bit_byte_offset);
            return true;
        }
    }
    return false;
}

bool prove_loop_ptr_and_gb2d_access(
    SaceProverContext& ctx, const GlobalSaceRequest& req, int64_t total_const_off, int& out_precond_id) {
    const SymbolicExpr& gexpr = *req.gexpr;
    int64_t w_bytes = static_cast<int64_t>(req.access_bytes);
    const uint32_t eff_req_align = std::max<uint32_t>(1u, req.req_align);
    const int64_t al_bytes = static_cast<int64_t>(eff_req_align);

    // 5. Loop-Carried 2D Grid-Block Pointer Induction (`A_ptr += step*scale`, `B_ptr += step*N*scale`)
    if (!req.mem_base_reg.empty()) {
        auto lpit = ctx.sym.loop_ptr_ivs.find(req.mem_base_reg);
        if (lpit != ctx.sym.loop_ptr_ivs.end()) {
            const auto& lpf = lpit->second;
            if (lpf.ptr_param_index == gexpr.param_index && lpf.stride_param_index >= 0 &&
                lpf.bound_param_index >= 0 && lpf.elem_scale > 0 && lpf.loop_step_elems > 0) {
                bool loop_guarded = false;
                for (const auto& lp : ctx.natural_loops) {
                    if (lp.header_block == lpf.loop_header && lp.body_blocks.count(req.site.bb_id) &&
                        lp.has_entry_bound_guard) {
                        loop_guarded = true;
                        break;
                    }
                }
                int64_t eff_off = 0, extra = 0;
                if (loop_guarded &&
                    safe_add_i64(lpf.init_byte_offset, req.mem_const_off, eff_off) && eff_off >= 0 &&
                    safe_add_i64(eff_off, w_bytes, extra) &&
                    (al_bytes <= 1 || ((eff_off % al_bytes == 0) &&
                                       (lpf.offset_align_mult >= eff_req_align) &&
                                       (lpf.elem_scale % al_bytes == 0)))) {
                    GridBlock2DSpec gbs;
                    gbs.ptr_pidx = lpf.ptr_param_index;
                    gbs.stride_pidx = lpf.stride_param_index;
                    for (int a = 0; a < 3; ++a) {
                        gbs.row_c[a] = lpf.row_ctaid_coeff[a];
                        gbs.row_t[a] = lpf.row_tid_coeff[a];
                        gbs.col_c[a] = lpf.col_ctaid_coeff[a];
                        gbs.col_t[a] = lpf.col_tid_coeff[a];
                    }
                    gbs.row_0 = lpf.row_const;
                    gbs.col_0 = lpf.col_const;
                    gbs.loop_bound_pidx = lpf.bound_param_index;
                    gbs.loop_step = lpf.loop_step_elems;
                    gbs.step_adv_row = lpf.step_advances_row;
                    gbs.scale = lpf.elem_scale;
                    gbs.extra = extra;
                    gbs.is_write = req.is_write;
                    out_precond_id = ctx.preconds.add_grid_block_2d(gbs);
                    finalize_global_precond_flags(ctx, out_precond_id, eff_req_align, lpf.uses_32bit_byte_offset);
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
            GridBlock2DSpec gbs;
            gbs.ptr_pidx = gexpr.param_index;
            gbs.stride_pidx = gexpr.stride_param_index;
            for (int a = 0; a < 3; ++a) {
                gbs.row_c[a] = gexpr.gb2_row_ctaid[a];
                gbs.row_t[a] = gexpr.gb2_row_tid[a];
                gbs.col_c[a] = gexpr.gb2_col_ctaid[a];
                gbs.col_t[a] = gexpr.gb2_col_tid[a];
            }
            gbs.row_0 = gexpr.gb2_row_const;
            gbs.col_0 = gexpr.gb2_col_const;
            gbs.scale = scale;
            gbs.extra = extra;
            gbs.is_write = req.is_write;
            out_precond_id = ctx.preconds.add_grid_block_2d(gbs);
            finalize_global_precond_flags(ctx, out_precond_id, eff_req_align, gexpr.uses_32bit_byte_offset);
            return true;
        }
    }

    // 6b. Direct 1D Grid-Block Affine Proof (`ptr[gb_byte_offset + const]`, e.g. Triton 1D tile `or.b32`)
    const bool has_gb_ctaid =
        (gexpr.gb_ctaid_coeff[0] > 0 || gexpr.gb_ctaid_coeff[1] > 0 || gexpr.gb_ctaid_coeff[2] > 0);
    if (gexpr.is_gb_affine && has_gb_ctaid && !gexpr.has_gb_2d && total_const_off >= 0) {
        int64_t extra = 0;
        if (safe_add_i64(total_const_off, w_bytes, extra) &&
            (al_bytes <= 1 || ((total_const_off % al_bytes == 0) &&
                               (gexpr.offset_align_mult >= eff_req_align)))) {
            GridBlock2DSpec gbs;
            gbs.ptr_pidx = gexpr.param_index;
            gbs.stride_pidx = -1;
            for (int a = 0; a < 3; ++a) {
                gbs.col_c[a] = gexpr.gb_ctaid_coeff[a];
                gbs.col_t[a] = gexpr.gb_tid_coeff[a];
            }
            gbs.col_0 = gexpr.gb_const;
            gbs.scale = 1;
            gbs.extra = extra;
            gbs.is_write = req.is_write;
            out_precond_id = ctx.preconds.add_grid_block_2d(gbs);
            finalize_global_precond_flags(ctx, out_precond_id, eff_req_align, gexpr.uses_32bit_byte_offset);
            return true;
        }
    }
    return false;
}

ProdNDSpec build_prod_nd_from_ub(
    int ptr_pidx, const UbFactorsResult& ub, int64_t scale, int64_t extra, bool is_write) {
    ProdNDSpec ps;
    ps.ptr_pidx = ptr_pidx;
    ps.fcount = ub.count;
    for (int fi = 0; fi < ub.count && fi < KG_MAX_PROD_FACTORS; ++fi) ps.factors[fi] = ub.factors[fi];
    ps.le_cnt = ub.le_count;
    for (int li = 0; li < ub.le_count && li < 2; ++li) {
        ps.le_lhs[li] = ub.le_lhs[li];
        ps.le_rhs[li] = ub.le_rhs[li];
    }
    ps.div_param = ub.div_param;
    ps.div_const = ub.div_const;
    ps.scale = scale;
    ps.extra = extra;
    ps.is_write = is_write;
    return ps;
}

bool prove_nd_and_strided_chain_access(
    SaceProverContext& ctx, const GlobalSaceRequest& req, int64_t total_const_off, int& out_precond_id) {
    const SymbolicExpr& gexpr = *req.gexpr;
    int64_t w_bytes = static_cast<int64_t>(req.access_bytes);
    const uint32_t eff_req_align = std::max<uint32_t>(1u, req.req_align);
    const int64_t al_bytes = static_cast<int64_t>(eff_req_align);

    // 7. Recursive N-D Tensor Linearization Proof (`ptr[(((f0*F1 + f1)*F2 + f2)...)*scale]`)
    if (total_const_off >= 0 && gexpr.index_scale > 0) {
        UbFactorsResult nd_ub;
        bool got_nd = false;
        if (!gexpr.index_reg.empty()) {
            got_nd = resolve_reg_ub_factors(ctx, gexpr.index_reg, req.site, nd_ub, 0);
        }
        if (!got_nd && gexpr.is_2d_index && gexpr.stride_param_index >= 0 &&
            gexpr.row_const_shift == 0 && !gexpr.row_reg.empty() && !gexpr.col_reg.empty()) {
            Index2DDesc d{gexpr.row_reg, gexpr.stride_param_index, gexpr.col_reg};
            got_nd = resolve_2d_ub_factors(ctx, d, req.site, nd_ub, 0);
        }
        if (got_nd && nd_ub.count >= 2 && nd_ub.count <= KG_MAX_PROD_FACTORS) {
            int64_t scale = gexpr.index_scale;
            int64_t sum_w = 0;
            bool align_ok = (al_bytes <= 1) || ((total_const_off % al_bytes == 0) && (scale % al_bytes == 0));
            if (align_ok && safe_add_i64(total_const_off, w_bytes, sum_w)) {
                int64_t extra = std::max<int64_t>(0, sum_w - scale);
                for (const auto& u : nd_ub.needed_ubs) ctx.preconds.add_no_s32_overflow(u);
                if (gexpr.s32_ub.valid) ctx.preconds.add_no_s32_overflow(gexpr.s32_ub);
                ProdNDSpec ps = build_prod_nd_from_ub(gexpr.param_index, nd_ub, scale, extra, req.is_write);
                out_precond_id = ctx.preconds.add_prod_nd(ps);
                finalize_global_precond_flags(ctx, out_precond_id, eff_req_align, gexpr.uses_32bit_byte_offset);
                return true;
            }
        }
    }

    // 8. Strided-Chain Unrolled Loop-Tile Proof (e.g. FlashAttn K/V `ptr_j = ptr_0 + j * (head_dim * scale)`)
    if (!req.mem_base_reg.empty()) {
        auto scit = ctx.sym.strided_chain.find(req.mem_base_reg);
        if (scit != ctx.sym.strided_chain.end() && scit->second.step >= 1) {
            const auto& sc = scit->second;
            SymbolicExpr root_e = lookup_symbolic_expr(sc.root_reg, ctx.res.reg_exprs, ctx.shared_map);
            SymbolicExpr stride_e = lookup_symbolic_expr(sc.stride_reg, ctx.res.reg_exprs, ctx.shared_map);
            if (root_e.prov == RegProvenanceKind::ParamPtr && root_e.param_index == gexpr.param_index &&
                root_e.index_scale > 0 && stride_e.scaled_param_index >= 0 &&
                stride_e.scaled_param_bytes == root_e.index_scale) {
                UbFactorsResult r_ub;
                bool got_r = false;
                if (!root_e.index_reg.empty()) {
                    got_r = resolve_reg_ub_factors(ctx, root_e.index_reg, req.site, r_ub, 0);
                }
                if (!got_r && root_e.is_2d_index && root_e.stride_param_index >= 0 &&
                    root_e.row_const_shift == 0 && !root_e.row_reg.empty() && !root_e.col_reg.empty()) {
                    Index2DDesc d{root_e.row_reg, root_e.stride_param_index, root_e.col_reg};
                    got_r = resolve_2d_ub_factors(ctx, d, req.site, r_ub, 0);
                }
                int64_t root_off = 0, sum_w = 0;
                if (got_r && r_ub.count >= 2 && r_ub.step_iv_param >= 0 && r_ub.step_iv_step > 1 &&
                    r_ub.step_iv_stride_param == stride_e.scaled_param_index &&
                    sc.step < r_ub.step_iv_step &&
                    (r_ub.div_param < 0 || (r_ub.div_param == r_ub.step_iv_param &&
                                            r_ub.div_const == static_cast<uint32_t>(r_ub.step_iv_step))) &&
                    safe_add_i64(root_e.byte_offset, req.mem_const_off, root_off) && root_off >= 0 &&
                    safe_add_i64(root_off, w_bytes, sum_w) &&
                    (al_bytes <= 1 || ((root_off % al_bytes == 0) && (root_e.index_scale % al_bytes == 0)))) {
                    int64_t extra = std::max<int64_t>(0, sum_w - root_e.index_scale);
                    for (const auto& u : r_ub.needed_ubs) ctx.preconds.add_no_s32_overflow(u);
                    if (root_e.s32_ub.valid) ctx.preconds.add_no_s32_overflow(root_e.s32_ub);
                    ProdNDSpec ps = build_prod_nd_from_ub(gexpr.param_index, r_ub, root_e.index_scale, extra, req.is_write);
                    ps.div_param = r_ub.step_iv_param;
                    ps.div_const = static_cast<uint32_t>(r_ub.step_iv_step);
                    out_precond_id = ctx.preconds.add_prod_nd(ps);
                    finalize_global_precond_flags(
                        ctx, out_precond_id, eff_req_align,
                        root_e.uses_32bit_byte_offset || stride_e.uses_32bit_byte_offset);
                    return true;
                }
            }
        }
    }
    return false;
}

bool prove_lockstep_and_unroll_access(
    SaceProverContext& ctx, const GlobalSaceRequest& req, int& out_precond_id) {
    if (req.mem_base_reg.empty()) return false;
    const SymbolicExpr& gexpr = *req.gexpr;
    int64_t w_bytes = static_cast<int64_t>(req.access_bytes);
    const uint32_t eff_req_align = std::max<uint32_t>(1u, req.req_align);
    const int64_t al_bytes = static_cast<int64_t>(eff_req_align);

    auto bb_in_loop = [&](int hdr_bb) -> bool {
        for (const auto& lp : ctx.natural_loops) {
            if (lp.header_block == hdr_bb && lp.body_blocks.count(req.site.bb_id)) return true;
        }
        return false;
    };

    // 9. Lockstep 2D Pointer Induction in Counted/Tiled Loop (e.g. `A_ptr += 16*4` locked to `%r40 += 16`)
    auto l2it = ctx.sym.lockstep_2d_facts.find(req.mem_base_reg);
    if (l2it != ctx.sym.lockstep_2d_facts.end() && l2it->second.is_ptr &&
        l2it->second.ptr_param_index == gexpr.param_index && l2it->second.elem_scale > 0) {
        const auto& lf = l2it->second;
        int64_t sum_w = 0;
        if (bb_in_loop(lf.loop_header) && req.mem_const_off >= 0 &&
            safe_add_i64(req.mem_const_off, w_bytes, sum_w) &&
            (al_bytes <= 1 || ((req.mem_const_off % al_bytes == 0) &&
                               (lf.elem_scale % al_bytes == 0) &&
                               (lf.offset_align_mult >= eff_req_align)))) {
            UbFactorsResult nd_ub;
            Index2DDesc d{lf.row_reg, lf.stride_param_index, lf.col_reg};
            if (resolve_2d_ub_factors(ctx, d, req.site, nd_ub, 0) &&
                nd_ub.count >= 2 && nd_ub.count <= KG_MAX_PROD_FACTORS) {
                int64_t extra = std::max<int64_t>(0, sum_w - lf.elem_scale);
                for (const auto& u : nd_ub.needed_ubs) ctx.preconds.add_no_s32_overflow(u);
                auto ivit = ctx.sym.iv_facts.find(lf.step_iv_reg);
                if (ivit != ctx.sym.iv_facts.end() && ivit->second.s32_ub.valid) {
                    ctx.preconds.add_no_s32_overflow(ivit->second.s32_ub);
                }
                ProdNDSpec ps = build_prod_nd_from_ub(lf.ptr_param_index, nd_ub, lf.elem_scale, extra, req.is_write);
                out_precond_id = ctx.preconds.add_prod_nd(ps);
                finalize_global_precond_flags(ctx, out_precond_id, eff_req_align, lf.uses_32bit_byte_offset);
                return true;
            }
        }
    }

    // 10. NVCC Unroll-by-S Main-Loop Pointer Induction (Contiguous row ptr U1 + Chained strided col ptr U2)
    auto ufit = ctx.sym.unroll_ptr_facts.find(req.mem_base_reg);
    if (ufit != ctx.sym.unroll_ptr_facts.end() &&
        ufit->second.ptr_param_index == gexpr.param_index &&
        ufit->second.elem_scale > 0 && ufit->second.unroll_S >= 2) {
        const auto& uf = ufit->second;
        if (bb_in_loop(uf.loop_header) && w_bytes <= uf.elem_scale && (uf.elem_scale % al_bytes == 0)) {
            if (!uf.is_strided_col) {
                int64_t end_c = 0;
                int64_t chunk_bytes = uf.unroll_S * uf.elem_scale;
                if (req.mem_const_off >= 0 && safe_add_i64(req.mem_const_off, w_bytes, end_c) &&
                    end_c <= chunk_bytes && (al_bytes <= 1 || (req.mem_const_off % al_bytes == 0))) {
                    if (!uf.div_mul_num_reg.empty()) {
                        UbFactorsResult nd_ub;
                        if (resolve_reg_ub_factors(ctx, uf.div_mul_num_reg, req.site, nd_ub, 0) &&
                            nd_ub.count >= 2 && nd_ub.count <= KG_MAX_PROD_FACTORS) {
                            bool has_p = false;
                            for (int fi = 0; fi < nd_ub.count; ++fi) {
                                if (nd_ub.factors[fi] == uf.bound_param_index) { has_p = true; break; }
                            }
                            if (has_p) {
                                for (const auto& u : nd_ub.needed_ubs) ctx.preconds.add_no_s32_overflow(u);
                                ProdNDSpec ps = build_prod_nd_from_ub(uf.ptr_param_index, nd_ub, uf.elem_scale, 0, req.is_write);
                                out_precond_id = ctx.preconds.add_prod_nd(ps);
                                finalize_global_precond_flags(ctx, out_precond_id, eff_req_align, uf.uses_32bit_byte_offset);
                                return true;
                            }
                        }
                    } else if (!uf.row_reg.empty()) {
                        UbFactorsResult row_ub;
                        if (resolve_reg_ub_factors(ctx, uf.row_reg, req.site, row_ub, 0) &&
                            row_ub.count >= 1 && row_ub.count + 1 <= KG_MAX_PROD_FACTORS) {
                            for (const auto& u : row_ub.needed_ubs) ctx.preconds.add_no_s32_overflow(u);
                            ProdNDSpec ps = build_prod_nd_from_ub(uf.ptr_param_index, row_ub, uf.elem_scale, 0, req.is_write);
                            ps.factors[row_ub.count] = uf.bound_param_index;
                            ps.fcount = row_ub.count + 1;
                            out_precond_id = ctx.preconds.add_prod_nd(ps);
                            finalize_global_precond_flags(ctx, out_precond_id, eff_req_align, uf.uses_32bit_byte_offset);
                            return true;
                        }
                    }
                }
            } else if (req.mem_const_off == 0 && uf.chain_step >= 0 && uf.chain_step < uf.unroll_S &&
                       !uf.col_reg.empty() && uf.stride_param_index >= 0) {
                UbFactorsResult col_ub;
                if (resolve_reg_ub_factors(ctx, uf.col_reg, req.site, col_ub, 0) &&
                    col_ub.count == 1 && col_ub.factors[0] == uf.stride_param_index) {
                    for (const auto& u : col_ub.needed_ubs) ctx.preconds.add_no_s32_overflow(u);
                    ProdNDSpec ps = build_prod_nd_from_ub(uf.ptr_param_index, col_ub, uf.elem_scale, 0, req.is_write);
                    ps.factors[0] = uf.bound_param_index;
                    ps.factors[1] = uf.stride_param_index;
                    ps.fcount = 2;
                    out_precond_id = ctx.preconds.add_prod_nd(ps);
                    finalize_global_precond_flags(ctx, out_precond_id, eff_req_align, uf.uses_32bit_byte_offset);
                    return true;
                }
            }
        }
    }
    return false;
}

bool prove_loop_and_nd_access(
    SaceProverContext& ctx, const GlobalSaceRequest& req, int64_t total_const_off, int& out_precond_id) {
    if (prove_loop_ptr_and_gb2d_access(ctx, req, total_const_off, out_precond_id)) return true;
    if (prove_nd_and_strided_chain_access(ctx, req, total_const_off, out_precond_id)) return true;
    return prove_lockstep_and_unroll_access(ctx, req, out_precond_id);
}

// Classify why an uneliminated .global access failed SACE proving for quantitative paper diagnostics
void record_global_sace_failure(
    SaceProverContext& ctx, const SymbolicExpr& gexpr, const GlobalSaceRequest& req) {
    if (!ctx.cfg.enable_sace || !ctx.fn.is_entry) {
        ctx.res.global_fail_other++;
        return;
    }
    if (gexpr.prov != RegProvenanceKind::ParamPtr || gexpr.param_index < 0) {
        ctx.res.global_fail_non_param_base++;
        return;
    }
    int64_t total_const_off = 0;
    if (!safe_add_i64(gexpr.byte_offset, req.mem_const_off, total_const_off)) {
        ctx.res.global_fail_other++;
        return;
    }
    const bool has_affine_form =
        (!gexpr.index_reg.empty() && gexpr.index_scale > 0) ||
        (gexpr.is_2d_index && gexpr.stride_param_index >= 0 && !gexpr.row_reg.empty() && !gexpr.col_reg.empty()) ||
        gexpr.is_exact_const_offset ||
        gexpr.has_gb_2d ||
        (!req.mem_base_reg.empty() &&
         (ctx.sym.loop_ptr_ivs.count(req.mem_base_reg) > 0 ||
          ctx.sym.lockstep_2d_facts.count(req.mem_base_reg) > 0 ||
          ctx.sym.unroll_ptr_facts.count(req.mem_base_reg) > 0 ||
          ctx.sym.strided_chain.count(req.mem_base_reg) > 0));
    if (!has_affine_form) {
        ctx.res.global_fail_non_affine_index++;
        return;
    }
    const int64_t al_bytes = static_cast<int64_t>(std::max<uint32_t>(1u, req.req_align));
    if (al_bytes > 1) {
        if ((total_const_off % al_bytes) != 0) {
            ctx.res.global_fail_alignment++;
            return;
        }
        if (!gexpr.index_reg.empty() && gexpr.index_scale > 0 && (gexpr.index_scale % al_bytes) != 0) {
            auto ie_it = ctx.res.reg_exprs.find(gexpr.index_reg);
            uint32_t idx_mult = (ie_it != ctx.res.reg_exprs.end()) ? ie_it->second.known_align_mult : 1u;
            int64_t sm = 0;
            if (!safe_mul_i64(gexpr.index_scale, static_cast<int64_t>(idx_mult), sm) || (sm % al_bytes) != 0) {
                // Check if an upper bound actually exists before blaming alignment
                std::vector<S32UpperBound> tmp_ubs;
                ParamBoundQuery pq{true, 0, &tmp_ubs, nullptr, nullptr};
                if (find_param_upper_bound(ctx, gexpr.index_reg, req.site, pq) >= 0) {
                    ctx.res.global_fail_alignment++;
                    return;
                }
            }
        }
    }
    if (!gexpr.index_reg.empty() && gexpr.index_scale > 0) {
        auto ie_it = ctx.res.reg_exprs.find(gexpr.index_reg);
        if (ie_it != ctx.res.reg_exprs.end() &&
            !ie_it->second.is_known_nonneg && !ie_it->second.s32_ub.valid &&
            get_min_lower_bound(ctx, gexpr.index_reg, req.site) < 0) {
            ctx.res.global_fail_s32_overflow++;
            return;
        }
    }
    ctx.res.global_fail_missing_bound_guard++;
}

// Reusable Global SACE matcher for both regular global ops and cp.async global operands
bool prove_global_affine_access(SaceProverContext& ctx, const GlobalSaceRequest& req, int& out_precond_id) {
    const SymbolicExpr& gexpr = *req.gexpr;
    if (!ctx.cfg.enable_sace || !ctx.fn.is_entry ||
        gexpr.prov != RegProvenanceKind::ParamPtr || gexpr.param_index < 0) {
        return false;
    }
    int64_t total_const_off = 0;
    if (!safe_add_i64(gexpr.byte_offset, req.mem_const_off, total_const_off)) {
        return false;
    }
    if (prove_global_1d_and_const_access(ctx, req, total_const_off, out_precond_id)) return true;
    if (prove_global_2d_param_access(ctx, req, total_const_off, out_precond_id)) return true;
    return prove_loop_and_nd_access(ctx, req, total_const_off, out_precond_id);
}

// ============================================================================
// Stage 3B: Shared, Local, Const, and cp.async Memory Access Proofs
// ============================================================================

bool try_match_shared_sub_tid(
    SaceProverContext& ctx, const SharedSaceRequest& req, bool is_dyn_shared, int64_t sz, SharedSaceResult& out) {
    const auto& st = *req.st;
    const auto& sh_expr = *req.sh_expr;
    int64_t w = static_cast<int64_t>(req.access_bytes);
    // Guarded non-negative tid subtraction `shared_sm[(tid.{x,y,z} - s) * scale + const]`
    if (sh_expr.sub_tid_axis < 0 || sh_expr.sub_tid_axis >= 3 ||
        sh_expr.sub_tid_scale <= 0 || sh_expr.sub_tid_src_reg.empty() || sh_expr.sub_tid_sub_reg.empty() ||
        sh_expr.sub_tid_bb < 0 || sh_expr.sub_tid_stmt < 0 ||
        (w > 1 && ((sh_expr.sub_tid_scale % w != 0) || ((sh_expr.byte_offset + st.mem.const_offset) % w != 0)))) {
        return false;
    }
    std::vector<DominatedGuard> igs;
    if (!st.guard_pred.empty()) {
        collect_pred_guards(ctx, st.guard_pred, !st.guard_negated, igs, 0);
    }
    auto check_sub_guard_list = [&](const std::vector<DominatedGuard>& gs) -> bool {
        AccessSite sub_site{sh_expr.sub_tid_bb, sh_expr.sub_tid_stmt, &gs};
        for (const auto& g : gs) {
            if (!g.is_reg_le_reg) continue;
            if (g.bound_reg != sh_expr.sub_tid_src_reg || g.index_reg != sh_expr.sub_tid_sub_reg) continue;
            bool dom_sub = (g.origin_bb >= 0) &&
                           ((g.origin_bb == sh_expr.sub_tid_bb)
                                ? (g.origin_stmt < sh_expr.sub_tid_stmt)
                                : ctx.fn.dominates(g.origin_bb, sh_expr.sub_tid_bb));
            if (!dom_sub || !ctx.guard_valid_at(g, sh_expr.sub_tid_bb, sh_expr.sub_tid_stmt)) continue;
            if (g.requires_nonneg) {
                if (get_min_lower_bound(ctx, sh_expr.sub_tid_sub_reg, sub_site) < 0) continue;
                auto ivit = ctx.sym.iv_facts.find(sh_expr.sub_tid_sub_reg);
                if (ivit != ctx.sym.iv_facts.end()) {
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
        auto git = ctx.block_guards.find(sh_expr.sub_tid_bb);
        if (git != ctx.block_guards.end()) sub_proven = check_sub_guard_list(git->second);
    }
    if (!sub_proven) return false;

    int64_t min_ex = 0, max_ex_w = 0;
    if (safe_add_i64(sh_expr.byte_offset, st.mem.const_offset, min_ex) &&
        safe_add_i64(min_ex, w, max_ex_w) && min_ex >= 0 && max_ex_w >= min_ex && max_ex_w <= sz) {
        SharedBoundSpec sb;
        sb.cx = (sh_expr.sub_tid_axis == 0) ? sh_expr.sub_tid_scale : 0;
        sb.cy = (sh_expr.sub_tid_axis == 1) ? sh_expr.sub_tid_scale : 0;
        sb.cz = (sh_expr.sub_tid_axis == 2) ? sh_expr.sub_tid_scale : 0;
        sb.max_ex_w = max_ex_w;
        sb.static_size = static_cast<uint64_t>(sz);
        sb.is_dynamic = is_dyn_shared;
        out.precond_id = ctx.preconds.add_shared_bound(sb);
        out.proven_precond = true;
        return true;
    }
    return false;
}

void try_match_shared_tid_affine(
    SaceProverContext& ctx, const SharedSaceRequest& req, bool is_dyn_shared, int64_t sz, SharedSaceResult& out) {
    const auto& st = *req.st;
    const auto& sh_expr = *req.sh_expr;
    int64_t w = static_cast<int64_t>(req.access_bytes);
    if (!sh_expr.is_tid_affine ||
        sh_expr.tid_x_coeff < 0 || sh_expr.tid_y_coeff < 0 || sh_expr.tid_z_coeff < 0) {
        return;
    }
    int64_t min_ex = 0, max_ex0 = 0, max_ex_w = 0;
    if (!safe_add_i64(sh_expr.tid_min_extra, st.mem.const_offset, min_ex) ||
        !safe_add_i64(sh_expr.tid_max_extra, st.mem.const_offset, max_ex0) ||
        !safe_add_i64(max_ex0, w, max_ex_w) ||
        min_ex < 0 || max_ex_w < min_ex || max_ex_w > sz) {
        return;
    }
    int64_t max_tid[3] = {-1, -1, -1};
    auto apply_const_tid_guards = [&](const std::vector<DominatedGuard>& gs) {
        AccessSite s{req.bb_id, req.stmt_idx, &gs};
        for (const auto& g : gs) {
            if (g.is_nonneg_lower_bound || !g.has_const_bound) continue;
            if (!ctx.guard_valid_at(g, req.bb_id, req.stmt_idx)) continue;
            if (g.requires_nonneg && get_min_lower_bound(ctx, g.index_reg, s) < 0) continue;
            int ax = g.tid_axis;
            if (ax < 0 && !g.index_reg.empty()) {
                auto ait = ctx.sym.reg_is_tid_axis.find(g.index_reg);
                if (ait != ctx.sym.reg_is_tid_axis.end()) ax = ait->second;
            }
            if (ax >= 0 && ax < 3) {
                int64_t ub = g.strict_lt ? (g.const_bound - 1) : g.const_bound;
                if (ub >= 0 && (max_tid[ax] < 0 || ub < max_tid[ax])) max_tid[ax] = ub;
            }
        }
    };
    if (!st.guard_pred.empty()) {
        std::vector<DominatedGuard> igs;
        collect_pred_guards(ctx, st.guard_pred, !st.guard_negated, igs, 0);
        apply_const_tid_guards(igs);
    }
    auto git = ctx.block_guards.find(req.bb_id);
    if (git != ctx.block_guards.end()) apply_const_tid_guards(git->second);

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
            out.precond_id = ctx.preconds.add_shared_bound({cx, cy, cz, eff_max_w, 0, true});
            out.proven_precond = true;
        } else if (cx == 0 && cy == 0 && cz == 0) {
            out.proven_const = true;
        } else {
            out.precond_id = ctx.preconds.add_shared_bound({cx, cy, cz, eff_max_w, req.shared_static_size, false});
            out.proven_precond = true;
        }
    }
}

// Reusable Shared SACE matcher (with Soundness alignment proof!) for both regular .shared and cp.async [sh]
SharedSaceResult try_match_shared_sace(SaceProverContext& ctx, const SharedSaceRequest& req) {
    SharedSaceResult out;
    if (!ctx.cfg.enable_sace || !ctx.fn.is_entry) return out;
    const auto& st = *req.st;
    const auto& sh_expr = *req.sh_expr;
    auto base_sit = ctx.shared_map.find(st.mem.base_reg);
    const bool is_dyn_shared = (req.shared_static_size == 0) &&
        (sh_expr.prov == RegProvenanceKind::DynamicShared ||
         (st.mem.base_is_symbol && base_sit != ctx.shared_map.end() && base_sit->second.is_extern));
    if (req.shared_static_size == 0 && !is_dyn_shared) return out;

    int64_t sz = is_dyn_shared ? INT64_MAX : static_cast<int64_t>(req.shared_static_size);
    int64_t w = static_cast<int64_t>(req.access_bytes);
    const uint32_t eff_al = std::max<uint32_t>(1u, req.req_align);
    const int64_t al = static_cast<int64_t>(eff_al);

    // Soundness: prove shared alignment >= req_align before eliminating dynamic check!
    uint32_t decl_align = 16u;
    if (!is_dyn_shared) {
        std::string sym_nm = !req.shared_symbol.empty() ? req.shared_symbol : (st.mem.base_is_symbol ? st.mem.base_reg : "");
        auto sit = ctx.shared_map.find(sym_nm);
        decl_align = (sit != ctx.shared_map.end()) ? std::max<uint32_t>(1u, sit->second.align) : 1u;
    }
    if (eff_al > 1u && decl_align < eff_al) return out;

    auto offset_aligned = [&]() -> bool {
        if (al <= 1) return true;
        if (st.mem.base_is_symbol) return (st.mem.const_offset % al) == 0;
        if ((st.mem.const_offset % al) != 0) return false;
        if (sh_expr.known_align_mult >= eff_al) return true;
        if (sh_expr.is_tid_affine &&
            (sh_expr.tid_x_coeff % al == 0) && (sh_expr.tid_y_coeff % al == 0) && (sh_expr.tid_z_coeff % al == 0) &&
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
    if (!offset_aligned()) return out;

    if (st.mem.base_is_symbol) {
        int64_t end_off = 0;
        if (st.mem.const_offset >= 0 && safe_add_i64(st.mem.const_offset, w, end_off) &&
            end_off >= st.mem.const_offset && end_off <= sz) {
            if (is_dyn_shared) {
                out.precond_id = ctx.preconds.add_shared_bound({0, 0, 0, end_off, 0, true});
                out.proven_precond = true;
            } else {
                out.proven_const = true;
            }
        }
        return out;
    }
    if (sh_expr.has_const_range && !(is_dyn_shared && sh_expr.is_tid_affine &&
               (sh_expr.tid_x_coeff > 0 || sh_expr.tid_y_coeff > 0 || sh_expr.tid_z_coeff > 0))) {
        int64_t lo = 0, hi0 = 0, hi = 0;
        if (safe_add_i64(sh_expr.min_val, st.mem.const_offset, lo) &&
            safe_add_i64(sh_expr.max_val, st.mem.const_offset, hi0) &&
            safe_add_i64(hi0, w, hi) && lo >= 0 && hi >= lo && hi <= sz) {
            if (is_dyn_shared) {
                out.precond_id = ctx.preconds.add_shared_bound({0, 0, 0, hi, 0, true});
                out.proven_precond = true;
            } else {
                out.proven_const = true;
            }
            return out;
        }
    }
    if (try_match_shared_sub_tid(ctx, req, is_dyn_shared, sz, out)) return out;
    try_match_shared_tid_affine(ctx, req, is_dyn_shared, sz, out);
    return out;
}

void prove_const_access(SaceProverContext& ctx, const StmtAccessCtx& ac) {
    if (ctx.cfg.write_only_sfi && !ac.is_write) return;
    const auto& st = *ac.st;
    const auto& addr_expr = *ac.addr_expr;
    MemAccessPlan plan;
    plan.stmt_id = st.id;
    plan.kind = st.mem.kind;
    plan.space = PtxSpace::Const;

    uint32_t const_decl_align = 1u;
    if (st.mem.base_is_symbol && ctx.const_map.count(st.mem.base_reg)) {
        plan.const_symbol = st.mem.base_reg;
        plan.const_static_size = ctx.const_map[st.mem.base_reg].byte_size;
        const_decl_align = ctx.const_map[st.mem.base_reg].align;
    } else if (addr_expr.prov == RegProvenanceKind::ConstAddr &&
               !addr_expr.symbol_name.empty() && ctx.const_map.count(addr_expr.symbol_name)) {
        plan.const_symbol = addr_expr.symbol_name;
        plan.const_static_size = ctx.const_map[addr_expr.symbol_name].byte_size;
        const_decl_align = ctx.const_map[addr_expr.symbol_name].align;
    }

    bool proven_const_safe = false;
    if (!ac.is_write && ctx.cfg.enable_sace && ac.space_form_ok && plan.const_static_size > 0) {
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
        ctx.res.dynamic_fast_checks++;
    }
    ctx.res.mem_plans[st.id] = plan;
}

void prove_local_access(SaceProverContext& ctx, const StmtAccessCtx& ac) {
    ctx.res.total_local_mem_ops++;
    if (!ctx.cfg.enable_local_checks) return;
    if (ctx.cfg.write_only_sfi && !ac.is_write) return;

    const auto& st = *ac.st;
    const auto& addr_expr = *ac.addr_expr;
    MemAccessPlan plan;
    plan.stmt_id = st.id;
    plan.kind = st.mem.kind;
    plan.space = PtxSpace::Local;

    uint32_t local_decl_align = 1u;
    if (st.mem.base_is_symbol && ctx.local_map.count(st.mem.base_reg)) {
        plan.local_symbol = st.mem.base_reg;
        plan.local_static_size = ctx.local_map[st.mem.base_reg].byte_size;
        local_decl_align = ctx.local_map[st.mem.base_reg].align;
    } else if (addr_expr.prov == RegProvenanceKind::LocalStack &&
               !addr_expr.symbol_name.empty() && ctx.local_map.count(addr_expr.symbol_name)) {
        plan.local_symbol = addr_expr.symbol_name;
        plan.local_static_size = ctx.local_map[addr_expr.symbol_name].byte_size;
        local_decl_align = ctx.local_map[addr_expr.symbol_name].align;
    }

    bool proven_local_safe = false;
    uint64_t l_sz_u = plan.local_static_size;
    if (ctx.cfg.enable_sace && ac.space_form_ok && l_sz_u > 0) {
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
        ctx.res.eliminated_static_local++;
    } else {
        plan.decision = MemCheckDecision::DynamicProvenanceCheck;
        ctx.res.dynamic_fast_checks++;
    }
    ctx.res.mem_plans[st.id] = plan;
}

void prove_shared_access(SaceProverContext& ctx, const StmtAccessCtx& ac) {
    ctx.res.total_shared_mem_ops++;
    if (!ctx.cfg.enable_shared_checks) return;

    const auto& st = *ac.st;
    const auto& addr_expr = *ac.addr_expr;
    MemAccessPlan plan;
    plan.stmt_id = st.id;
    plan.kind = st.mem.kind;
    plan.space = PtxSpace::Shared;

    if ((addr_expr.prov == RegProvenanceKind::SharedSymbol || addr_expr.prov == RegProvenanceKind::DynamicShared) &&
        !addr_expr.symbol_name.empty()) {
        plan.shared_symbol = addr_expr.symbol_name;
        auto sit = ctx.shared_map.find(addr_expr.symbol_name);
        if (sit != ctx.shared_map.end()) plan.shared_static_size = sit->second.byte_size;
    } else if (st.mem.base_is_symbol && ctx.shared_map.count(st.mem.base_reg)) {
        plan.shared_symbol = st.mem.base_reg;
        plan.shared_static_size = ctx.shared_map[st.mem.base_reg].byte_size;
    }

    SharedSaceResult sh_res;
    if (!st.mem.is_tma_tensor && !st.mem.is_wgmma && ac.space_form_ok) {
        SharedSaceRequest sreq{
            &st, &addr_expr, plan.shared_symbol, plan.shared_static_size,
            st.mem.access_bytes, st.mem.access_bytes, ac.bb_id, ac.stmt_idx};
        sh_res = try_match_shared_sace(ctx, sreq);
        plan.entry_precond_id = sh_res.precond_id;
    }

    if (sh_res.proven_const) {
        plan.decision = MemCheckDecision::EliminatedStaticShared;
        ctx.res.eliminated_static_shared++;
    } else if (sh_res.proven_precond) {
        plan.decision = MemCheckDecision::EliminatedStaticAffine;
        ctx.res.eliminated_static_shared++;
    } else {
        plan.decision = MemCheckDecision::DynamicProvenanceCheck;
        ctx.res.dynamic_fast_checks++;
    }
    ctx.res.mem_plans[st.id] = plan;
}

bool prove_shared_local_const_access(SaceProverContext& ctx, const StmtAccessCtx& ac, PtxSpace eff_space) {
    if (eff_space == PtxSpace::Const) {
        prove_const_access(ctx, ac);
        return true;
    }
    if (eff_space == PtxSpace::Local) {
        prove_local_access(ctx, ac);
        return true;
    }
    if (eff_space == PtxSpace::Shared) {
        prove_shared_access(ctx, ac);
        return true;
    }
    return false;
}

void prove_cp_async_access(SaceProverContext& ctx, const StmtAccessCtx& ac) {
    const auto& st = *ac.st;
    const auto& addr_expr = *ac.addr_expr;
    ctx.res.total_global_mem_ops++;
    ctx.res.total_shared_mem_ops++;
    MemAccessPlan plan;
    plan.stmt_id = st.id;
    plan.kind = PtxMemKind::CpAsync;
    plan.space = PtxSpace::Global;
    plan.check_cp_src_global = st.mem.is_cp_s2g ? true : !ctx.cfg.write_only_sfi;

    // Resolve shared destination/source metadata + static & dynamic .shared SACE for cp.async [sh]
    if ((addr_expr.prov == RegProvenanceKind::SharedSymbol || addr_expr.prov == RegProvenanceKind::DynamicShared) &&
        !addr_expr.symbol_name.empty()) {
        plan.shared_symbol = addr_expr.symbol_name;
        auto sit = ctx.shared_map.find(addr_expr.symbol_name);
        if (sit != ctx.shared_map.end()) plan.shared_static_size = sit->second.byte_size;
    } else if (st.mem.base_is_symbol && ctx.shared_map.count(st.mem.base_reg)) {
        plan.shared_symbol = st.mem.base_reg;
        plan.shared_static_size = ctx.shared_map[st.mem.base_reg].byte_size;
    }

    // Resolve cp.async.bulk 4th operand [mbar] shared metadata
    if (st.mem.cp_has_mbar) {
        plan.check_cp_mbar_shared = ctx.cfg.enable_shared_checks;
        if (st.mem.cp_mbar_is_symbol && ctx.shared_map.count(st.mem.cp_mbar_reg)) {
            plan.cp_mbar_symbol = st.mem.cp_mbar_reg;
            plan.cp_mbar_static_size = ctx.shared_map[st.mem.cp_mbar_reg].byte_size;
        } else if (!st.mem.cp_mbar_reg.empty()) {
            auto mb_e = lookup_symbolic_expr(st.mem.cp_mbar_reg, ctx.res.reg_exprs, ctx.shared_map);
            if ((mb_e.prov == RegProvenanceKind::SharedSymbol || mb_e.prov == RegProvenanceKind::DynamicShared) &&
                !mb_e.symbol_name.empty()) {
                plan.cp_mbar_symbol = mb_e.symbol_name;
                auto sit = ctx.shared_map.find(mb_e.symbol_name);
                if (sit != ctx.shared_map.end()) plan.cp_mbar_static_size = sit->second.byte_size;
            }
        }
        if (plan.check_cp_mbar_shared) ctx.res.dynamic_fast_checks++;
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
            auto sgit = ctx.sym.selp_cp_guards.find(st.mem.cp_src_size_operand);
            if (sgit != ctx.sym.selp_cp_guards.end() && sgit->second.max_bytes <= st.mem.access_bytes) {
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

    SharedSaceResult sh_res;
    if (cp_has_const_size && ac.space_form_ok) {
        const uint32_t cp_sh_align = st.mem.is_cp_bulk ? 16u : st.mem.access_bytes;
        SharedSaceRequest sreq{
            &st, &addr_expr, plan.shared_symbol, plan.shared_static_size,
            st.mem.access_bytes, cp_sh_align, ac.bb_id, ac.stmt_idx};
        sh_res = try_match_shared_sace(ctx, sreq);
    }
    if (sh_res.proven_const) {
        plan.check_cp_dst_shared = false;
        ctx.res.eliminated_static_shared++;
    } else if (sh_res.proven_precond) {
        plan.check_cp_dst_shared = false;
        plan.cp_dst_sace_precond = true;
        ctx.res.eliminated_static_shared++;
    } else {
        plan.check_cp_dst_shared = ctx.cfg.enable_shared_checks;
    }

    auto cp_snap = ctx.sym.stmt_cpsrc_expr_snap.find(st.id);
    SymbolicExpr src_e = (cp_snap != ctx.sym.stmt_cpsrc_expr_snap.end())
                             ? cp_snap->second
                             : lookup_symbolic_expr(st.mem.cp_src_reg, ctx.res.reg_exprs, ctx.shared_map);
    if (src_e.prov == RegProvenanceKind::ParamPtr && src_e.param_index >= 0) {
        plan.ptr_param_index = src_e.param_index;
        plan.addr_offset_align_mult = src_e.offset_align_mult;
        ctx.res.used_ptr_params.insert(src_e.param_index);
        bool cp_gl_sace = false;
        if (plan.check_cp_src_global && cp_has_const_size && !cp_has_dyn_src_size) {
            std::vector<DominatedGuard> igs;
            if (!st.guard_pred.empty()) {
                collect_pred_guards(ctx, st.guard_pred, !st.guard_negated, igs, 0);
            }
            if (cp_selp_guard) {
                for (const auto& pr : cp_selp_guard->preds) {
                    collect_pred_guards(ctx, pr.first, pr.second, igs, 0);
                }
            }
            int gl_ep_id = -1;
            const uint32_t cp_gl_align = st.mem.is_cp_bulk ? 16u : st.mem.access_bytes;
            GlobalSaceRequest greq{
                &src_e, st.mem.cp_src_reg, st.mem.cp_src_offset, st.mem.access_bytes, cp_gl_align,
                st.mem.is_cp_s2g, AccessSite{ac.bb_id, ac.stmt_idx, &igs}};
            cp_gl_sace = prove_global_affine_access(ctx, greq, gl_ep_id);
            if (cp_gl_sace) {
                plan.entry_precond_id = gl_ep_id;
                plan.cp_src_sace_precond = true;
                plan.check_cp_src_global = false;
                plan.decision = MemCheckDecision::EliminatedStaticAffine;
                ctx.res.eliminated_static_affine++;
            }
        }
        if (!cp_gl_sace) {
            plan.decision = MemCheckDecision::DynamicProvenanceCheck;
            if (plan.check_cp_src_global) {
                ctx.res.fast_path_ptr_params.insert(src_e.param_index);
                ctx.res.dynamic_fast_checks++;
                if (!cp_has_const_size || cp_has_dyn_src_size) {
                    ctx.res.global_fail_other++;
                } else {
                    std::vector<DominatedGuard> igs;
                    if (!st.guard_pred.empty()) {
                        collect_pred_guards(ctx, st.guard_pred, !st.guard_negated, igs, 0);
                    }
                    const uint32_t cp_gl_align = st.mem.is_cp_bulk ? 16u : st.mem.access_bytes;
                    GlobalSaceRequest greq{
                        &src_e, st.mem.cp_src_reg, st.mem.cp_src_offset, st.mem.access_bytes, cp_gl_align,
                        st.mem.is_cp_s2g, AccessSite{ac.bb_id, ac.stmt_idx, &igs}};
                    record_global_sace_failure(ctx, src_e, greq);
                }
            }
        }
    } else {
        plan.decision = MemCheckDecision::DynamicArenaScanCheck;
        if (plan.check_cp_src_global) {
            ctx.res.dynamic_scan_checks++;
            ctx.res.global_fail_non_param_base++;
        }
    }
    if (plan.check_cp_dst_shared) ctx.res.dynamic_fast_checks++;
    ctx.res.mem_plans[st.id] = plan;
}

// ============================================================================
// Stage 3C: Intra-Block Dynamic Check Coalescing
// ============================================================================

bool coalesce_dynamic_checks(
    SaceProverContext& ctx, const StmtAccessCtx& ac,
    std::vector<std::pair<CoalKey, CoalescedGroup>>& bb_groups, MemAccessPlan& plan) {
    const auto& st = *ac.st;
    const auto& addr_expr = *ac.addr_expr;
    bool coalesced = false;
    bool created_strided_leader = false;

    // Soundness (W1): Both guard_pred AND base_reg must strictly dominate statement `s`
    // (single-def alone is UNSOUND in loop blocks where a register is used before its sole def!).
    const bool guard_stable = (st.guard_pred.empty() || ctx.reg_dom_stmt(st.guard_pred, ac.bb_id, ac.stmt_idx));
    if (!ctx.cfg.enable_uniform_hoisting || st.mem.base_is_symbol ||
        !ctx.reg_dom_stmt(st.mem.base_reg, ac.bb_id, ac.stmt_idx) || !guard_stable) {
        return false;
    }

    auto stride_dom_leader = [&](const std::string& sreg) -> bool {
        if (ctx.def_cnt(sreg) != 1) return false;
        std::string rt = ctx.fn.reg_type_of(sreg);
        if (rt.find("64") == std::string::npos) return false;
        return ctx.reg_dom_stmt(sreg, ac.bb_id, ac.stmt_idx);
    };
    auto scit = ctx.sym.strided_chain.find(st.mem.base_reg);
    if (st.mem.const_offset == 0) {
        if (scit != ctx.sym.strided_chain.end() && scit->second.step <= 1048576 &&
            ctx.reg_dom_stmt(scit->second.root_reg, ac.bb_id, ac.stmt_idx) &&
            ctx.reg_dom_stmt(scit->second.stride_reg, ac.bb_id, ac.stmt_idx)) {
            CoalKey skey{scit->second.root_reg + "|" + scit->second.stride_reg,
                         addr_expr.param_index, ac.is_write, st.guard_pred, st.guard_negated};
            for (auto& kv : bb_groups) {
                if (kv.first == skey && kv.second.is_strided_chain &&
                    kv.second.access_bytes == st.mem.access_bytes) {
                    auto& grp = kv.second;
                    grp.max_stride_steps = std::max(grp.max_stride_steps, scit->second.step);
                    grp.member_stmt_ids.push_back(st.id);
                    plan.decision = MemCheckDecision::EliminatedCoalesced;
                    plan.coalesced_leader_stmt = grp.leader_stmt_id;
                    ctx.res.eliminated_coalesced++;
                    coalesced = true;
                    break;
                }
            }
        }
        if (!coalesced) {
            std::unordered_map<std::string, int> stride_counts;
            std::string best_stride;
            int best_cnt = 0;
            for (const auto& kv_sc : ctx.sym.strided_chain) {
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
                             addr_expr.param_index, ac.is_write, st.guard_pred, st.guard_negated};
                CoalescedGroup grp;
                grp.leader_stmt_id = st.id;
                grp.base_reg = st.mem.base_reg;
                grp.ptr_param_index = addr_expr.param_index;
                grp.space = PtxSpace::Global;
                grp.is_write = ac.is_write;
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
            CoalKey key{st.mem.base_reg, addr_expr.param_index, ac.is_write, st.guard_pred, st.guard_negated};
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
                        ctx.res.eliminated_coalesced++;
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
                grp.is_write = ac.is_write;
                grp.min_offset = st.mem.const_offset;
                grp.max_end_offset = cur_end_off;
                grp.access_bytes = st.mem.access_bytes;
                grp.member_stmt_ids.push_back(st.id);
                bb_groups.push_back({key, grp});
            }
        }
    }
    return coalesced;
}

// ============================================================================
// Stage 4 & 5: Loop Nest Watchdogs & Barrier Uniformity Finalization
// ============================================================================

    struct LoopNestHierarchy {
        std::vector<int> parent;
        std::vector<std::vector<int>> children;
        std::vector<bool> improper;
        std::vector<bool> is_param;
        std::vector<bool> has_call;
        std::vector<int64_t> body_weight;
        std::vector<int64_t> body_cycles;
        std::vector<int> top_roots;
    };

int64_t sat_mul_work(int64_t a, int64_t b) {
    if (a <= 0 || b <= 0) return 1000000000LL;
    if (a > 1000000000LL / b) return 1000000000LL;
    return a * b;
}

int64_t sat_add_work(int64_t a, int64_t b) {
    if (a < 0 || b < 0) return 1000000000LL;
    if (a > 1000000000LL - b) return 1000000000LL;
    return a + b;
}

int64_t const_loop_trips(const NaturalLoop& l) {
    if (!l.has_proven_finite_bound) return -1;
    if (l.iv_exact_const_trips > 0) return l.iv_exact_const_trips;
    if (l.iv_is_shl_or_shr) return 64;
    if (l.iv_has_const_upper && l.iv_step > 0 && l.iv_const_upper >= l.iv_init) {
        return std::max<int64_t>(1, (l.iv_const_upper - l.iv_init + l.iv_step - 1) / l.iv_step);
    }
    return std::max<int64_t>(1, l.iv_init > 0 ? l.iv_init : 64);
}

// Build sound s32 wrap-guard upper bound (`iv_init + max_step + cmp_neg_bias <= INT32_MAX`)
// so bottom-tested loops can NEVER wrap past INT32_MAX to INT32_MIN on iteration 0!
bool build_loop_wrap_ub(const PtxFunction& fn, const NaturalLoop& lp, S32UpperBound& out_ub) {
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
}

LoopNestHierarchy build_loop_nest_hierarchy(const SaceProverContext& ctx) {
    const auto& fn = ctx.fn;
    const auto& loops = ctx.natural_loops;
    const size_t nl = loops.size();
    LoopNestHierarchy h;
    h.parent.assign(nl, -1);
    h.children.resize(nl);
    h.improper.assign(nl, false);
    h.is_param.assign(nl, false);
    h.has_call.assign(nl, false);
    h.body_weight.assign(nl, 1);
    h.body_cycles.assign(nl, 4);

    auto is_subset = [](const std::unordered_set<int>& a, const std::unordered_set<int>& b) {
        if (a.size() > b.size()) return false;
        for (int x : a) {
            if (!b.count(x)) return false;
        }
        return true;
    };

    for (size_t li = 0; li < nl; ++li) {
        const auto& lp = loops[li];
        h.is_param[li] = (fn.is_entry && lp.has_host_finite_precond && lp.iv_finite_param_upper >= 0);
        if (lp.is_irreducible || lp.is_multi_latch) h.improper[li] = true;
        int best_p = -1;
        size_t best_p_sz = SIZE_MAX;
        for (size_t lj = 0; lj < nl; ++lj) {
            if (li == lj) continue;
            const auto& other = loops[lj];
            bool shares_any = false;
            for (int b_id : lp.body_blocks) {
                if (other.body_blocks.count(b_id)) { shares_any = true; break; }
            }
            if (!shares_any) continue;
            if (lp.header_block == other.header_block ||
                lp.latch_branch_stmt == other.latch_branch_stmt ||
                (!lp.iv_reg.empty() && lp.iv_reg == other.iv_reg) ||
                (!is_subset(lp.body_blocks, other.body_blocks) && !is_subset(other.body_blocks, lp.body_blocks))) {
                h.improper[li] = true;
                break;
            }
            if (other.body_blocks.count(lp.header_block) &&
                is_subset(lp.body_blocks, other.body_blocks) &&
                other.body_blocks.size() > lp.body_blocks.size() &&
                other.body_blocks.size() < best_p_sz) {
                best_p_sz = other.body_blocks.size();
                best_p = static_cast<int>(lj);
            }
        }
        h.parent[li] = best_p;
    }
    for (size_t li = 0; li < nl; ++li) {
        if (h.parent[li] >= 0) h.children[h.parent[li]].push_back(static_cast<int>(li));
        else h.top_roots.push_back(static_cast<int>(li));
    }
    // Compute own-body instruction weight, conservative cycle cost & detect calls/nanosleep per loop.
    // These latency weights affect PERFORMANCE ONLY (Fast vs. Watchdog entry via iters * body_cycles <=
    // cycle_budget); watchdog elision still requires a proven finite bound (ADR-0005 P2).
    const LoopWeightAblation wmode = loop_weight_ablation_mode();
    auto estimate_inst_cycles = [wmode](const PtxStmt& st) -> int64_t {
        int64_t w = 2;
        const std::string& op = st.base_opcode;
        if (st.mem.kind == PtxMemKind::Atomic || st.mem.kind == PtxMemKind::Reduce) {
            w = 512;
        } else if (op == "div" || op == "rem" || op == "sqrt" || op == "rsqrt" || op == "rcp" ||
                   op == "sin" || op == "cos" || op == "ex2" || op == "lg2" ||
                   std::find(st.modifiers.begin(), st.modifiers.end(), "f64") != st.modifiers.end()) {
            w = 64;
        } else if (st.mem.space == PtxSpace::Global || st.mem.kind == PtxMemKind::CpAsync ||
                   op == "bar" || op == "barrier" || op == "membar" || op == "fence") {
            w = 32;
        }
        switch (wmode) {
            case LoopWeightAblation::Half: return std::max<int64_t>(1, w / 2);
            case LoopWeightAblation::Double: return w * 2;
            case LoopWeightAblation::TwoClass: return w > 2 ? 512 : 2;  // conservative collapse
            default: return w;
        }
    };
    for (size_t li = 0; li < nl; ++li) {
        std::unordered_set<int> child_blocks;
        for (int c : h.children[li]) {
            child_blocks.insert(loops[c].body_blocks.begin(), loops[c].body_blocks.end());
        }
        int64_t own_insts = 0;
        int64_t own_cycles = 0;
        for (int b_id : loops[li].body_blocks) {
            if (b_id >= 0 && b_id < static_cast<int>(fn.blocks.size())) {
                const auto& bb = fn.blocks[b_id];
                for (int s = bb.start_stmt; s < bb.end_stmt; ++s) {
                    const auto& st = fn.stmts[s];
                    if (st.kind == PtxStmtKind::Instruction) {
                        if (st.is_call || st.base_opcode == "nanosleep") h.has_call[li] = true;
                        if (!child_blocks.count(b_id)) {
                            ++own_insts;
                            own_cycles = sat_add_work(own_cycles, estimate_inst_cycles(st));
                        }
                    }
                }
            }
        }
        h.body_weight[li] = std::max<int64_t>(1, (own_insts + 63) / 64);
        h.body_cycles[li] = std::max<int64_t>(4, own_cycles);
    }
    return h;
}

void classify_loop_nest_watchdogs(SaceProverContext& ctx) {
    if (!ctx.cfg.enable_loop_watchdog) return;
    const auto& fn = ctx.fn;
    auto& loops = ctx.natural_loops;
    const size_t nl = loops.size();
    LoopNestHierarchy h = build_loop_nest_hierarchy(ctx);

    auto loop_self_finite = [&](const NaturalLoop& l) {
        return l.has_proven_finite_bound || (fn.is_entry && l.has_host_finite_precond && l.iv_finite_param_upper >= 0);
    };
    auto collect_subtree = [&](int root, std::vector<int>& out_nodes) {
        std::vector<int> stk = {root};
        while (!stk.empty()) {
            int u = stk.back();
            stk.pop_back();
            out_nodes.push_back(u);
            for (int c : h.children[u]) stk.push_back(c);
        }
    };
    std::function<int64_t(int)> calc_const_work = [&](int u) -> int64_t {
        const auto& lp = loops[u];
        int64_t self_ct = (!h.is_param[u] && lp.has_proven_finite_bound) ? const_loop_trips(lp) : 1;
        int64_t child_sum = 0;
        for (int c : h.children[u]) child_sum = sat_add_work(child_sum, calc_const_work(c));
        int64_t body_plus_children = std::max<int64_t>(h.body_weight[u], sat_add_work(h.body_weight[u], child_sum));
        return sat_mul_work(self_ct, body_plus_children);
    };
    std::function<int64_t(int)> calc_const_cycles = [&](int u) -> int64_t {
        const auto& lp = loops[u];
        int64_t self_ct = (!h.is_param[u] && lp.has_proven_finite_bound) ? const_loop_trips(lp) : 1;
        int64_t child_sum = 0;
        for (int c : h.children[u]) child_sum = sat_add_work(child_sum, calc_const_cycles(c));
        int64_t body_plus_children = std::max<int64_t>(h.body_cycles[u], sat_add_work(h.body_cycles[u], child_sum));
        return sat_mul_work(self_ct, body_plus_children);
    };
    // ADR-0005 O5: no dead-nest special case. Side-effect-free nests go through the same LoopFinite
    // host precondition as every other nest (iters * body_cycles <= cycle_budget), so the cycle-budget
    // contract holds uniformly and ptxas DCE still applies on the watchdog-free Fast entry.
    std::vector<bool> loop_promoted(nl, false);
    int64_t total_pure_const_work = 0;
    int64_t total_pure_const_cycles = 0;
    std::vector<int> pure_const_nodes;
    std::vector<S32UpperBound> pure_const_wrap_ubs;
    const int64_t num_top_nests = std::max<int64_t>(1, static_cast<int64_t>(h.top_roots.size()));

    for (int root : h.top_roots) {
        std::vector<int> sub;
        collect_subtree(root, sub);
        bool nest_ok = ctx.cfg.enable_sace && fn.is_entry;
        std::vector<int> param_nodes;
        std::vector<S32UpperBound> nest_wrap_ubs;
        for (int u : sub) {
            if (h.improper[u] || h.has_call[u] || !loop_self_finite(loops[u])) {
                nest_ok = false;
                break;
            }
            S32UpperBound wub;
            if (!build_loop_wrap_ub(fn, loops[u], wub)) {
                nest_ok = false;
                break;
            }
            if (wub.valid && !wub.is_pure_const()) nest_wrap_ubs.push_back(wub);
            if (h.is_param[u]) param_nodes.push_back(u);
        }
        if (!nest_ok || param_nodes.size() >= 4) continue;

        const int64_t nest_const_work = calc_const_work(root);
        const int64_t nest_const_cycles = calc_const_cycles(root);
        auto step_of = [](const NaturalLoop& lp) -> uint64_t {
            return (lp.iv_step > 1 && !lp.iv_is_shl_or_shr) ? static_cast<uint64_t>(lp.iv_step) : 1ULL;
        };
        if (param_nodes.empty()) {
            // Case 1 (Pure constant loop nest): NEVER silently skip! Enforce total_ctas * sum(const_work) <= 64M
            // and cycle-weighted budget vs opt_ctx->cycle_budget!
            if (nest_const_work <= 65536) {
                total_pure_const_work = sat_add_work(total_pure_const_work, nest_const_work);
                total_pure_const_cycles = sat_add_work(total_pure_const_cycles, nest_const_cycles);
                for (int u : sub) pure_const_nodes.push_back(u);
                for (const auto& wub : nest_wrap_ubs) pure_const_wrap_ubs.push_back(wub);
            }
        } else if (param_nodes.size() == 1) {
            const auto& lp1 = loops[param_nodes[0]];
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
                for (const auto& wub : nest_wrap_ubs) ctx.preconds.add_no_s32_overflow(wub);
                LoopFiniteSpec lfs;
                lfs.bound1 = lp1.iv_finite_param_upper;
                lfs.max1 = cap1;
                lfs.step1 = step_of(lp1);
                lfs.bias1 = lp1.iv_cmp_neg_bias;
                lfs.is_shift1 = lp1.iv_is_shl_or_shr;
                lfs.gs_axis1 = lp1.iv_grid_stride_axis;
                lfs.const_work_mult = static_cast<uint64_t>(sat_mul_work(nest_const_work, num_top_nests));
                lfs.body_cycles = static_cast<uint64_t>(sat_mul_work(nest_const_cycles, num_top_nests));
                ctx.preconds.add_loop_finite(lfs);
                for (int u : sub) loop_promoted[u] = true;
            }
        } else if (param_nodes.size() == 2) {
            const auto& lp1 = loops[param_nodes[0]];
            const auto& lp2 = loops[param_nodes[1]];
            if (nest_const_work <= 16) {
                for (const auto& wub : nest_wrap_ubs) ctx.preconds.add_no_s32_overflow(wub);
                LoopFiniteSpec lfs;
                lfs.bound1 = lp1.iv_finite_param_upper;
                lfs.max1 = (lp1.iv_grid_stride_axis >= 0) ? 2147483647ULL : 256ULL;
                lfs.step1 = step_of(lp1);
                lfs.bias1 = lp1.iv_cmp_neg_bias;
                lfs.is_shift1 = lp1.iv_is_shl_or_shr;
                lfs.gs_axis1 = lp1.iv_grid_stride_axis;
                lfs.bound2 = lp2.iv_finite_param_upper;
                lfs.max2 = (lp2.iv_grid_stride_axis >= 0) ? 2147483647ULL : 256ULL;
                lfs.step2 = step_of(lp2);
                lfs.bias2 = lp2.iv_cmp_neg_bias;
                lfs.is_shift2 = lp2.iv_is_shl_or_shr;
                lfs.gs_axis2 = lp2.iv_grid_stride_axis;
                lfs.const_work_mult = static_cast<uint64_t>(sat_mul_work(nest_const_work, num_top_nests));
                lfs.body_cycles = static_cast<uint64_t>(sat_mul_work(nest_const_cycles, num_top_nests));
                ctx.preconds.add_loop_finite(lfs);
                for (int u : sub) loop_promoted[u] = true;
            }
        } else if (param_nodes.size() == 3) {
            const auto& lp1 = loops[param_nodes[0]];
            const auto& lp2 = loops[param_nodes[1]];
            const auto& lp3 = loops[param_nodes[2]];
            if (nest_const_work <= 8) {
                for (const auto& wub : nest_wrap_ubs) ctx.preconds.add_no_s32_overflow(wub);
                LoopFiniteSpec lfs;
                lfs.bound1 = lp1.iv_finite_param_upper;
                lfs.max1 = (lp1.iv_grid_stride_axis >= 0) ? 2147483647ULL : 256ULL;
                lfs.step1 = step_of(lp1);
                lfs.bias1 = lp1.iv_cmp_neg_bias;
                lfs.is_shift1 = lp1.iv_is_shl_or_shr;
                lfs.gs_axis1 = lp1.iv_grid_stride_axis;
                lfs.bound2 = lp2.iv_finite_param_upper;
                lfs.max2 = (lp2.iv_grid_stride_axis >= 0) ? 2147483647ULL : 256ULL;
                lfs.step2 = step_of(lp2);
                lfs.bias2 = lp2.iv_cmp_neg_bias;
                lfs.is_shift2 = lp2.iv_is_shl_or_shr;
                lfs.gs_axis2 = lp2.iv_grid_stride_axis;
                lfs.bound3 = lp3.iv_finite_param_upper;
                lfs.max3 = (lp3.iv_grid_stride_axis >= 0) ? 2147483647ULL : 256ULL;
                lfs.step3 = step_of(lp3);
                lfs.bias3 = lp3.iv_cmp_neg_bias;
                lfs.is_shift3 = lp3.iv_is_shl_or_shr;
                lfs.gs_axis3 = lp3.iv_grid_stride_axis;
                lfs.const_work_mult = static_cast<uint64_t>(sat_mul_work(nest_const_work, num_top_nests));
                lfs.body_cycles = static_cast<uint64_t>(sat_mul_work(nest_const_cycles, num_top_nests));
                ctx.preconds.add_loop_finite(lfs);
                for (int u : sub) loop_promoted[u] = true;
            }
        }
    }

    if (!pure_const_nodes.empty() && total_pure_const_work > 0 && total_pure_const_work <= 65536) {
        for (const auto& wub : pure_const_wrap_ubs) ctx.preconds.add_no_s32_overflow(wub);
        LoopFiniteSpec lfs;
        lfs.bound1 = -1;
        lfs.max1 = 0ULL;
        lfs.const_work_mult = static_cast<uint64_t>(total_pure_const_work);
        lfs.body_cycles = static_cast<uint64_t>(std::max<int64_t>(4, total_pure_const_cycles));
        ctx.preconds.add_loop_finite(lfs);
        for (int u : pure_const_nodes) loop_promoted[u] = true;
    }

    for (size_t li = 0; li < nl; ++li) {
        auto& lp = loops[li];
        lp.has_host_finite_precond = loop_promoted[li];
        ctx.res.loops.push_back(lp);
        if (!lp.has_host_finite_precond) ctx.res.instrumented_loop_backedges++;
    }
}

// Soundness: prove that `root_reg` is a PURE deterministic CTA-uniform function of
// `.param`/`.const` loads, CTA-uniform special registers, and pure ALU.
bool is_pure_det_cta_slice(
    const SaceProverContext& ctx, const std::vector<bool>& block_uniform,
    const std::string& root_reg, const NaturalLoop& lp, bool& out_has_inloop_alu) {
    out_has_inloop_alu = false;
    const auto& exprs = ctx.res.reg_exprs;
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
        if (ctx.reg_def_stmts_in_bb.find(t) == ctx.reg_def_stmts_in_bb.end()) return false;
        if (visited.insert(t).second) {
            if (visited.size() > 32) return false;
            worklist.push_back(t);
        }
        return true;
    };
    if (!enqueue(root_reg)) return false;
    for (size_t wi = 0; wi < worklist.size(); ++wi) {
        const std::string& r = worklist[wi];
        auto it = ctx.reg_def_stmts_in_bb.find(r);
        if (it == ctx.reg_def_stmts_in_bb.end()) return false;
        for (const auto& kv : it->second) {
            const int dbb = kv.first;
            if (dbb < 0 || dbb >= static_cast<int>(block_uniform.size()) || !block_uniform[dbb]) return false;
            const bool in_lp = (lp.body_blocks.count(dbb) > 0);
            for (int sid : kv.second) {
                const auto& ds = ctx.fn.stmts[sid];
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
}

void evaluate_cta_uniform_loop_watchdogs(SaceProverContext& ctx) {
    const auto& fn = ctx.fn;
    const auto& exprs = ctx.res.reg_exprs;
    auto block_uniform = compute_cta_uniform_blocks(fn, exprs);
    bool all_active_wd_uni = true;
    bool all_wd_uni = true;
    for (auto& lp : ctx.res.loops) {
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
                auto pdit = ctx.sym.pred_defs.find(lbr.guard_pred);
                if (pit != exprs.end() && pit->second.is_cta_uniform && pdit != ctx.sym.pred_defs.end()) {
                    bool has_inloop_alu = false;
                    if (is_pure_det_cta_slice(ctx, block_uniform, lbr.guard_pred, lp, has_inloop_alu) &&
                        has_inloop_alu) {
                        bool enclosing_ok = true;
                        for (const auto& other : ctx.res.loops) {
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
            if (!lp.has_host_finite_precond) all_active_wd_uni = false;
        }
    }
    ctx.res.all_active_wd_loops_cta_uniform = all_active_wd_uni;
    ctx.res.all_loops_cta_uniform_wd = all_wd_uni;
}

void finalize_loop_watchdogs_and_barriers(SaceProverContext& ctx) {
    classify_loop_nest_watchdogs(ctx);
    evaluate_cta_uniform_loop_watchdogs(ctx);

    const bool has_async_warp_abort =
        (ctx.cfg.enable_loop_watchdog && ctx.res.instrumented_loop_backedges > 0 &&
         !ctx.res.all_active_wd_loops_cta_uniform) ||
        ctx.res.has_assert_or_trap;
    analyze_function_barriers(
        ctx.fn, ctx.cfg, ctx.natural_loops, ctx.res.reg_exprs, ctx.res, has_async_warp_abort);

    if (ctx.fn.is_entry && ctx.res.needs_full_warps_precond) {
        CanonicalCheck fw;
        fw.kind = CanonicalCheckKind::FullWarps;
        ctx.res.preconditions->checks.push_back(std::move(fw));
    }
    if (ctx.fn.is_entry && ctx.res.needs_full_warpgroups128_precond) {
        CanonicalCheck fwg;
        fwg.kind = CanonicalCheckKind::FullWarpgroups128;
        ctx.res.preconditions->checks.push_back(std::move(fwg));
    }

    bind_param_metadata(ctx.fn, ctx.res.preconditions->checks);
}

} // namespace

FunctionAnalysisResult analyze_ptx_function(
    const PtxModule& mod,
    const PtxFunction& fn,
    const AnalysisConfig& cfg) {
    SaceProverContext ctx(mod, fn, cfg);

    // Stage 0: Build symbol maps, CFG block index, natural loops, and SSA def tables
    for (const auto& p : fn.params) ctx.param_name_to_idx[p.name] = p.index;
    for (const auto& sd : mod.module_shared_decls) ctx.shared_map[sd.name] = sd;
    for (const auto& sd : fn.local_shared_decls) ctx.shared_map[sd.name] = sd;
    for (const auto& gd : mod.module_global_decls) {
        if (!gd.is_extern && gd.byte_size > 0) ctx.global_map[gd.name] = gd;
    }
    for (const auto& cd : mod.module_const_decls) {
        if (!cd.is_extern && cd.byte_size > 0) ctx.const_map[cd.name] = cd;
    }
    for (const auto& cd : fn.local_const_decls) {
        if (!cd.is_extern && cd.byte_size > 0) ctx.const_map[cd.name] = cd;
    }
    for (const auto& ld : fn.local_decls) ctx.local_map[ld.name] = ld;

    ctx.natural_loops = detect_natural_loops(fn);
    ctx.stmt_to_bb.assign(fn.stmts.size(), 0);
    for (const auto& bb : fn.blocks) {
        for (int s = bb.start_stmt; s < bb.end_stmt; ++s) ctx.stmt_to_bb[s] = bb.id;
    }
    for (const auto& st : fn.stmts) {
        if (st.kind != PtxStmtKind::Instruction) continue;
        int bb_id = ctx.stmt_to_bb[st.id];
        for (const auto& d : st.defs) {
            ctx.def_count[d]++;
            ctx.reg_def_bbs[d].insert(bb_id);
            ctx.reg_def_stmts_in_bb[d][bb_id].push_back(st.id);
            ctx.single_def_loc[d] = {bb_id, st.id};
        }
    }

    // Stage 1: Symbolic propagation & counted-loop induction proving
    SymbolicPassInput sym_in{
        fn, ctx.stmt_to_bb, ctx.param_name_to_idx, ctx.shared_map,
        ctx.global_map, ctx.const_map, ctx.def_count, ctx.natural_loops, ctx.res.reg_exprs};
    ctx.sym = run_symbolic_propagation_pass(sym_in);

    // Stage 2: Path-sensitive dominator guards & pre-header loop entry bounds
    collect_dominated_guards(ctx);

    // Stage 3: Memory access classification, SACE proving, and intra-block coalescing
    for (const auto& bb : fn.blocks) {
        std::vector<std::pair<CoalKey, CoalescedGroup>> bb_groups;

        for (int s = bb.start_stmt; s < bb.end_stmt; ++s) {
            const auto& st = fn.stmts[s];
            if (st.kind == PtxStmtKind::Instruction && (st.is_trap_or_brkpt || st.is_assertfail_call)) {
                ctx.res.has_assert_or_trap = true;
                continue;
            }
            if (st.kind != PtxStmtKind::Instruction || st.mem.kind == PtxMemKind::None) continue;
            if (st.mem.is_warp_collective) ctx.res.has_warp_collective_mem = true;
            if (st.mem.space == PtxSpace::Param) continue;

            const bool is_write = (st.mem.kind == PtxMemKind::Store ||
                                   st.mem.kind == PtxMemKind::Atomic ||
                                   st.mem.kind == PtxMemKind::Reduce);
            PtxSpace eff_space = st.mem.space;
            auto snap_it = ctx.sym.stmt_base_expr_snap.find(st.id);
            SymbolicExpr addr_expr = (snap_it != ctx.sym.stmt_base_expr_snap.end())
                                         ? snap_it->second
                                         : lookup_symbolic_expr(st.mem.base_reg, ctx.res.reg_exprs, ctx.shared_map);
            // Soundness (W1): Only reclassify Generic memory ops into .const/.local/.shared when
            // `addr_expr.addr_form == AddrSpaceForm::Generic`!
            if (st.mem.must_be_shared_space) {
                eff_space = PtxSpace::Shared;
            } else if (eff_space == PtxSpace::Generic) {
                if (addr_expr.addr_form == AddrSpaceForm::Generic && addr_expr.prov == RegProvenanceKind::ConstAddr) {
                    eff_space = PtxSpace::Const;
                } else if (addr_expr.addr_form == AddrSpaceForm::Generic && addr_expr.prov == RegProvenanceKind::LocalStack) {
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

            StmtAccessCtx ac{&st, &addr_expr, bb.id, s, space_form_ok, is_write};
            if ((eff_space == PtxSpace::Const || eff_space == PtxSpace::Local) &&
                prove_shared_local_const_access(ctx, ac, eff_space)) {
                continue;
            }
            if (st.mem.kind == PtxMemKind::CpAsync) {
                prove_cp_async_access(ctx, ac);
                continue;
            }
            if (cfg.write_only_sfi && !is_write && !st.mem.is_wgmma) {
                if (eff_space == PtxSpace::Global) ctx.res.total_global_mem_ops++;
                else if (eff_space == PtxSpace::Shared) ctx.res.total_shared_mem_ops++;
                continue;
            }
            if (eff_space == PtxSpace::Shared && prove_shared_local_const_access(ctx, ac, eff_space)) {
                continue;
            }

            // Global Memory Access
            ctx.res.total_global_mem_ops++;
            MemAccessPlan plan;
            plan.stmt_id = st.id;
            plan.kind = st.mem.kind;
            plan.space = PtxSpace::Global;
            plan.is_warp_uniform_addr = addr_expr.is_warp_uniform;

            if (st.mem.base_is_symbol && ctx.global_map.count(st.mem.base_reg)) {
                plan.global_symbol = st.mem.base_reg;
                plan.global_static_size = ctx.global_map[st.mem.base_reg].byte_size;
                plan.decision = MemCheckDecision::DynamicProvenanceCheck;
                ctx.res.dynamic_fast_checks++;
                ctx.res.global_fail_other++;
                ctx.res.mem_plans[st.id] = plan;
                continue;
            }
            if (addr_expr.prov == RegProvenanceKind::GlobalSymbol && !addr_expr.symbol_name.empty() &&
                ctx.global_map.count(addr_expr.symbol_name)) {
                plan.global_symbol = addr_expr.symbol_name;
                plan.global_static_size = ctx.global_map[addr_expr.symbol_name].byte_size;
                plan.decision = MemCheckDecision::DynamicProvenanceCheck;
                ctx.res.dynamic_fast_checks++;
                ctx.res.global_fail_other++;
                ctx.res.mem_plans[st.id] = plan;
                continue;
            }

            if (fn.is_entry && addr_expr.prov == RegProvenanceKind::ParamPtr && addr_expr.param_index >= 0) {
                plan.ptr_param_index = addr_expr.param_index;
                plan.addr_offset_align_mult = addr_expr.offset_align_mult;
                ctx.res.used_ptr_params.insert(addr_expr.param_index);

                std::vector<DominatedGuard> inst_guards;
                if (!st.guard_pred.empty()) {
                    collect_pred_guards(ctx, st.guard_pred, !st.guard_negated, inst_guards, 0);
                }
                GlobalSaceRequest greq{
                    &addr_expr, st.mem.base_is_symbol ? std::string() : st.mem.base_reg,
                    st.mem.const_offset, st.mem.access_bytes, st.mem.access_bytes,
                    is_write, AccessSite{bb.id, s, &inst_guards}};
                if (prove_global_affine_access(ctx, greq, plan.entry_precond_id)) {
                    plan.decision = MemCheckDecision::EliminatedStaticAffine;
                    ctx.res.eliminated_static_affine++;
                } else if (!coalesce_dynamic_checks(ctx, ac, bb_groups, plan)) {
                    plan.decision = MemCheckDecision::DynamicProvenanceCheck;
                    ctx.res.fast_path_ptr_params.insert(addr_expr.param_index);
                    ctx.res.dynamic_fast_checks++;
                    record_global_sace_failure(ctx, addr_expr, greq);
                }
            } else {
                plan.decision = MemCheckDecision::DynamicArenaScanCheck;
                ctx.res.dynamic_scan_checks++;
                ctx.res.global_fail_non_param_base++;
            }
            ctx.res.mem_plans[st.id] = plan;
        }

        for (auto& kv : bb_groups) {
            if (kv.second.member_stmt_ids.size() >= 2) {
                ctx.res.coalesced_groups[kv.second.leader_stmt_id] = std::move(kv.second);
            }
        }
    }

    // Stage 4 & 5: Loop nest watchdogs, barrier uniformity, and precondition metadata binding
    finalize_loop_watchdogs_and_barriers(ctx);
    return ctx.res;
}

} // namespace kernelguard
