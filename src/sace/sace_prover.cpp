#include "sace_internal.hpp"

#include <algorithm>
#include <climits>
#include <cstdlib>
#include <functional>

namespace kernelguard {

namespace {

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
};

class PreconditionTableBuilder {
public:
    explicit PreconditionTableBuilder(std::vector<CanonicalCheck>& table)
        : table_(table) {}

    int add_1d(int ptr_pidx, int bound_pidx, int64_t scale, int64_t extra,
               bool is_write, uint32_t align_div = 1,
               bool require_pos = false, int align_pidx = -1) {
        const uint64_t u_scale = static_cast<uint64_t>(std::max<int64_t>(1, scale));
        const uint64_t u_extra = static_cast<uint64_t>(std::max<int64_t>(0, extra));
        for (size_t i = 0; i < table_.size(); ++i) {
            auto& c = table_[i];
            if (c.kind == CanonicalCheckKind::PointerSpan &&
                c.span_kind == CanonicalSpanKind::Linear1D &&
                c.ptr_param_index == ptr_pidx &&
                c.param1_index == bound_pidx &&
                c.scale_bytes == u_scale &&
                c.align_div == align_div &&
                c.require_positive == require_pos &&
                c.align_param_index == align_pidx) {
                c.extra_bytes = std::max(c.extra_bytes, u_extra);
                if (is_write) c.is_write = true; else c.is_read = true;
                return static_cast<int>(i);
            }
        }
        CanonicalCheck c;
        c.kind = CanonicalCheckKind::PointerSpan;
        c.span_kind = CanonicalSpanKind::Linear1D;
        c.ptr_param_index = ptr_pidx;
        c.param1_index = bound_pidx;
        c.scale_bytes = u_scale;
        c.extra_bytes = u_extra;
        c.align_div = align_div;
        c.require_positive = require_pos;
        c.align_param_index = align_pidx;
        c.is_write = is_write;
        c.is_read = !is_write;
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

    int add_2d_param(int ptr_pidx, int rows_pidx, int cols_pidx, int64_t scale,
                     int64_t extra, bool is_write, uint32_t align_div = 1) {
        const uint64_t u_scale = static_cast<uint64_t>(std::max<int64_t>(1, scale));
        const uint64_t u_extra = static_cast<uint64_t>(std::max<int64_t>(0, extra));
        for (size_t i = 0; i < table_.size(); ++i) {
            auto& c = table_[i];
            if (c.kind == CanonicalCheckKind::PointerSpan &&
                c.span_kind == CanonicalSpanKind::Rect2D &&
                c.ptr_param_index == ptr_pidx &&
                c.param1_index == rows_pidx &&
                c.param2_index == cols_pidx &&
                c.scale_bytes == u_scale &&
                c.align_div == align_div) {
                c.extra_bytes = std::max(c.extra_bytes, u_extra);
                if (is_write) c.is_write = true; else c.is_read = true;
                return static_cast<int>(i);
            }
        }
        CanonicalCheck c;
        c.kind = CanonicalCheckKind::PointerSpan;
        c.span_kind = CanonicalSpanKind::Rect2D;
        c.ptr_param_index = ptr_pidx;
        c.param1_index = rows_pidx;
        c.param2_index = cols_pidx;
        c.scale_bytes = u_scale;
        c.extra_bytes = u_extra;
        c.align_div = align_div;
        c.is_write = is_write;
        c.is_read = !is_write;
        table_.push_back(std::move(c));
        return static_cast<int>(table_.size()) - 1;
    }

    int add_2d_strided_param(int ptr_pidx, int rows_pidx, int cols_pidx, int stride_pidx,
                             int64_t scale, int64_t extra, bool is_write, uint32_t align_div = 1) {
        const uint64_t u_scale = static_cast<uint64_t>(std::max<int64_t>(1, scale));
        const uint64_t u_extra = static_cast<uint64_t>(std::max<int64_t>(0, extra));
        for (size_t i = 0; i < table_.size(); ++i) {
            auto& c = table_[i];
            if (c.kind == CanonicalCheckKind::PointerSpan &&
                c.span_kind == CanonicalSpanKind::StridedRect2D &&
                c.ptr_param_index == ptr_pidx &&
                c.param1_index == rows_pidx &&
                c.param2_index == cols_pidx &&
                c.stride_param_index == stride_pidx &&
                c.scale_bytes == u_scale &&
                c.align_div == align_div) {
                c.extra_bytes = std::max(c.extra_bytes, u_extra);
                if (is_write) c.is_write = true; else c.is_read = true;
                return static_cast<int>(i);
            }
        }
        CanonicalCheck c;
        c.kind = CanonicalCheckKind::PointerSpan;
        c.span_kind = CanonicalSpanKind::StridedRect2D;
        c.ptr_param_index = ptr_pidx;
        c.param1_index = rows_pidx;
        c.param2_index = cols_pidx;
        c.stride_param_index = stride_pidx;
        c.scale_bytes = u_scale;
        c.extra_bytes = u_extra;
        c.align_div = align_div;
        c.is_write = is_write;
        c.is_read = !is_write;
        table_.push_back(std::move(c));
        return static_cast<int>(table_.size()) - 1;
    }

    int add_2d_grid(int ptr_pidx, int gaxis, int stride_pidx, int cols_pidx,
                    int64_t scale, int64_t extra, bool is_write, uint32_t align_div = 1) {
        const uint64_t u_scale = static_cast<uint64_t>(std::max<int64_t>(1, scale));
        const uint64_t u_extra = static_cast<uint64_t>(std::max<int64_t>(0, extra));
        for (size_t i = 0; i < table_.size(); ++i) {
            auto& c = table_[i];
            if (c.kind == CanonicalCheckKind::PointerSpan &&
                c.span_kind == CanonicalSpanKind::Grid2D &&
                c.ptr_param_index == ptr_pidx && c.grid_axis == gaxis &&
                c.param1_index == stride_pidx && c.param2_index == cols_pidx &&
                c.scale_bytes == u_scale && c.align_div == align_div) {
                c.extra_bytes = std::max(c.extra_bytes, u_extra);
                if (is_write) c.is_write = true; else c.is_read = true;
                return static_cast<int>(i);
            }
        }
        CanonicalCheck c;
        c.kind = CanonicalCheckKind::PointerSpan;
        c.span_kind = CanonicalSpanKind::Grid2D;
        c.ptr_param_index = ptr_pidx;
        c.grid_axis = gaxis;
        c.param1_index = stride_pidx;
        c.param2_index = cols_pidx;
        c.scale_bytes = u_scale;
        c.extra_bytes = u_extra;
        c.align_div = align_div;
        c.is_write = is_write;
        c.is_read = !is_write;
        table_.push_back(std::move(c));
        return static_cast<int>(table_.size()) - 1;
    }

    int add_shared_tid(int64_t cx, int64_t cy, int64_t cz,
                       int64_t /*min_ex*/, int64_t max_ex_w, uint64_t sz) {
        for (size_t i = 0; i < table_.size(); ++i) {
            auto& c = table_[i];
            if (c.kind == CanonicalCheckKind::SharedBound && !c.shared_is_dynamic &&
                c.tid_x_coeff == cx && c.tid_y_coeff == cy && c.tid_z_coeff == cz &&
                c.shared_static_size == sz) {
                c.tid_max_extra_plus_w = std::max(c.tid_max_extra_plus_w, max_ex_w);
                return static_cast<int>(i);
            }
        }
        CanonicalCheck c;
        c.kind = CanonicalCheckKind::SharedBound;
        c.shared_is_dynamic = false;
        c.tid_x_coeff = cx;
        c.tid_y_coeff = cy;
        c.tid_z_coeff = cz;
        c.tid_max_extra_plus_w = max_ex_w;
        c.shared_static_size = sz;
        table_.push_back(std::move(c));
        return static_cast<int>(table_.size()) - 1;
    }

    int add_shared_dyn(int64_t cx, int64_t cy, int64_t cz,
                       int64_t /*min_ex*/, int64_t max_ex_w) {
        for (size_t i = 0; i < table_.size(); ++i) {
            auto& c = table_[i];
            if (c.kind == CanonicalCheckKind::SharedBound && c.shared_is_dynamic &&
                c.tid_x_coeff == cx && c.tid_y_coeff == cy && c.tid_z_coeff == cz) {
                c.tid_max_extra_plus_w = std::max(c.tid_max_extra_plus_w, max_ex_w);
                return static_cast<int>(i);
            }
        }
        CanonicalCheck c;
        c.kind = CanonicalCheckKind::SharedBound;
        c.shared_is_dynamic = true;
        c.tid_x_coeff = cx;
        c.tid_y_coeff = cy;
        c.tid_z_coeff = cz;
        c.tid_max_extra_plus_w = max_ex_w;
        table_.push_back(std::move(c));
        return static_cast<int>(table_.size()) - 1;
    }

    int add_prod_nd(int ptr_pidx,
                    const int factors[KG_MAX_PROD_FACTORS], int fcount,
                    const int le_lhs[2], const int le_rhs[2], int le_cnt,
                    int div_param, uint32_t div_const,
                    int64_t scale, int64_t extra, bool is_write, uint32_t align_div = 1) {
        const uint64_t u_scale = static_cast<uint64_t>(std::max<int64_t>(1, scale));
        const uint64_t u_extra = static_cast<uint64_t>(std::max<int64_t>(0, extra));
        const int clamped_fcount = std::min(fcount, KG_MAX_PROD_FACTORS);
        const int clamped_le = std::min(le_cnt, 2);
        for (size_t i = 0; i < table_.size(); ++i) {
            auto& c = table_[i];
            if (c.kind == CanonicalCheckKind::PointerSpan &&
                c.span_kind == CanonicalSpanKind::ProdND &&
                c.ptr_param_index == ptr_pidx &&
                c.prod_count == clamped_fcount &&
                c.le_count == clamped_le &&
                c.div_check_param == div_param &&
                c.div_check_const == div_const &&
                c.scale_bytes == u_scale &&
                c.align_div == align_div) {
                bool same = true;
                for (int k = 0; k < clamped_fcount; ++k) {
                    if (c.prod_factors[k] != factors[k]) { same = false; break; }
                }
                for (int k = 0; same && k < clamped_le; ++k) {
                    if (c.le_lhs_factors[k] != le_lhs[k] || c.le_rhs_params[k] != le_rhs[k]) same = false;
                }
                if (same) {
                    c.extra_bytes = std::max(c.extra_bytes, u_extra);
                    if (is_write) c.is_write = true; else c.is_read = true;
                    return static_cast<int>(i);
                }
            }
        }
        CanonicalCheck c;
        c.kind = CanonicalCheckKind::PointerSpan;
        c.span_kind = CanonicalSpanKind::ProdND;
        c.ptr_param_index = ptr_pidx;
        c.prod_count = clamped_fcount;
        for (int k = 0; k < c.prod_count; ++k) c.prod_factors[k] = factors[k];
        c.le_count = clamped_le;
        for (int k = 0; k < c.le_count; ++k) {
            c.le_lhs_factors[k] = le_lhs[k];
            c.le_rhs_params[k] = le_rhs[k];
        }
        c.div_check_param = div_param;
        c.div_check_const = div_const;
        c.scale_bytes = u_scale;
        c.extra_bytes = u_extra;
        c.align_div = align_div;
        c.is_write = is_write;
        c.is_read = !is_write;
        table_.push_back(std::move(c));
        return static_cast<int>(table_.size()) - 1;
    }

    int add_grid_block_2d(int ptr_pidx, int stride_pidx,
                          const int64_t row_c[3], const int64_t row_t[3], int64_t row_0,
                          const int64_t col_c[3], const int64_t col_t[3], int64_t col_0,
                          int loop_bound_pidx, int64_t loop_step, bool step_adv_row,
                          int64_t scale, int64_t extra, bool is_write) {
        const uint64_t u_scale = static_cast<uint64_t>(std::max<int64_t>(1, scale));
        const uint64_t u_extra = static_cast<uint64_t>(std::max<int64_t>(0, extra));
        for (size_t i = 0; i < table_.size(); ++i) {
            auto& c = table_[i];
            if (c.kind == CanonicalCheckKind::PointerSpan &&
                c.span_kind == CanonicalSpanKind::GridBlock2D &&
                c.ptr_param_index == ptr_pidx &&
                c.stride_param_index == stride_pidx &&
                c.param1_index == loop_bound_pidx &&
                c.gb_loop_step == loop_step &&
                c.gb_step_advances_row == step_adv_row &&
                c.gb_row_const == row_0 && c.gb_col_const == col_0 &&
                c.scale_bytes == u_scale) {
                bool same = true;
                for (int a = 0; a < 3; ++a) {
                    if (c.gb_row_ctaid[a] != row_c[a] || c.gb_row_tid[a] != row_t[a] ||
                        c.gb_col_ctaid[a] != col_c[a] || c.gb_col_tid[a] != col_t[a]) {
                        same = false; break;
                    }
                }
                if (same) {
                    c.extra_bytes = std::max(c.extra_bytes, u_extra);
                    if (is_write) c.is_write = true; else c.is_read = true;
                    return static_cast<int>(i);
                }
            }
        }
        CanonicalCheck c;
        c.kind = CanonicalCheckKind::PointerSpan;
        c.span_kind = CanonicalSpanKind::GridBlock2D;
        c.ptr_param_index = ptr_pidx;
        c.stride_param_index = stride_pidx;
        c.param1_index = loop_bound_pidx;
        for (int a = 0; a < 3; ++a) {
            c.gb_row_ctaid[a] = row_c[a];
            c.gb_row_tid[a] = row_t[a];
            c.gb_col_ctaid[a] = col_c[a];
            c.gb_col_tid[a] = col_t[a];
        }
        c.gb_row_const = row_0;
        c.gb_col_const = col_0;
        c.gb_loop_step = loop_step;
        c.gb_step_advances_row = step_adv_row;
        c.scale_bytes = u_scale;
        c.extra_bytes = u_extra;
        c.is_write = is_write;
        c.is_read = !is_write;
        table_.push_back(std::move(c));
        return static_cast<int>(table_.size()) - 1;
    }

    int add_loop_finite(const LoopFiniteSpec& s) {
        const uint64_t step1 = std::max<uint64_t>(1ULL, s.step1);
        const uint64_t step2 = std::max<uint64_t>(1ULL, s.step2);
        const uint64_t step3 = std::max<uint64_t>(1ULL, s.step3);
        const uint64_t cmult = std::max<uint64_t>(1ULL, s.const_work_mult);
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

} // namespace

FunctionAnalysisResult analyze_ptx_function(
    const PtxModule& mod,
    const PtxFunction& fn,
    const AnalysisConfig& cfg) {

    FunctionAnalysisResult res;
    res.func_name = fn.name;
    res.preconditions = std::make_shared<CanonicalPreconditionSet>();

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
    SymbolicPassInput sym_in{
        fn, stmt_to_bb, param_name_to_idx, shared_map, global_map, const_map, def_count, natural_loops, exprs};
    SymbolicPassOutput sym = run_symbolic_propagation_pass(sym_in);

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
    PreconditionTableBuilder preconds(res.preconditions->checks);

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
                            auto& ep_ref = res.preconditions->checks[out_precond_id];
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
                            auto& ep_ref = res.preconditions->checks[out_precond_id];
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
                        auto& ep_ref = res.preconditions->checks[out_precond_id];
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
                auto& ep_ref = res.preconditions->checks[out_precond_id];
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
                auto& ep_ref = res.preconditions->checks[out_precond_id];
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
                auto& ep_ref = res.preconditions->checks[out_precond_id];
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
                    auto& ep_ref = res.preconditions->checks[out_precond_id];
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
                        auto& ep_ref = res.preconditions->checks[out_precond_id];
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
                auto& ep_ref = res.preconditions->checks[out_precond_id];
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
                    auto& ep_ref = res.preconditions->checks[out_precond_id];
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
                        auto& ep_ref = res.preconditions->checks[out_precond_id];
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
                        auto& ep_ref = res.preconditions->checks[out_precond_id];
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
                                        auto& ep_ref = res.preconditions->checks[out_precond_id];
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
                                    auto& ep_ref = res.preconditions->checks[out_precond_id];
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
                            auto& ep_ref = res.preconditions->checks[out_precond_id];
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
                    LoopFiniteSpec lfs;
                    lfs.bound1 = lp1.iv_finite_param_upper;
                    lfs.max1 = cap1;
                    lfs.step1 = step1;
                    lfs.bias1 = lp1.iv_cmp_neg_bias;
                    lfs.is_shift1 = lp1.iv_is_shl_or_shr;
                    lfs.gs_axis1 = lp1.iv_grid_stride_axis;
                    lfs.const_work_mult = eff_cmult;
                    preconds.add_loop_finite(lfs);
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
                    LoopFiniteSpec lfs;
                    lfs.bound1 = lp1.iv_finite_param_upper;
                    lfs.max1 = (lp1.iv_grid_stride_axis >= 0) ? 2147483647ULL : 256ULL;
                    lfs.step1 = step1;
                    lfs.bias1 = lp1.iv_cmp_neg_bias;
                    lfs.is_shift1 = lp1.iv_is_shl_or_shr;
                    lfs.gs_axis1 = lp1.iv_grid_stride_axis;
                    lfs.bound2 = lp2.iv_finite_param_upper;
                    lfs.max2 = (lp2.iv_grid_stride_axis >= 0) ? 2147483647ULL : 256ULL;
                    lfs.step2 = step2;
                    lfs.bias2 = lp2.iv_cmp_neg_bias;
                    lfs.is_shift2 = lp2.iv_is_shl_or_shr;
                    lfs.gs_axis2 = lp2.iv_grid_stride_axis;
                    lfs.const_work_mult = eff_cmult;
                    preconds.add_loop_finite(lfs);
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
                    LoopFiniteSpec lfs;
                    lfs.bound1 = lp1.iv_finite_param_upper;
                    lfs.max1 = (lp1.iv_grid_stride_axis >= 0) ? 2147483647ULL : 256ULL;
                    lfs.step1 = step1;
                    lfs.bias1 = lp1.iv_cmp_neg_bias;
                    lfs.is_shift1 = lp1.iv_is_shl_or_shr;
                    lfs.gs_axis1 = lp1.iv_grid_stride_axis;
                    lfs.bound2 = lp2.iv_finite_param_upper;
                    lfs.max2 = (lp2.iv_grid_stride_axis >= 0) ? 2147483647ULL : 256ULL;
                    lfs.step2 = step2;
                    lfs.bias2 = lp2.iv_cmp_neg_bias;
                    lfs.is_shift2 = lp2.iv_is_shl_or_shr;
                    lfs.gs_axis2 = lp2.iv_grid_stride_axis;
                    lfs.bound3 = lp3.iv_finite_param_upper;
                    lfs.max3 = (lp3.iv_grid_stride_axis >= 0) ? 2147483647ULL : 256ULL;
                    lfs.step3 = step3;
                    lfs.bias3 = lp3.iv_cmp_neg_bias;
                    lfs.is_shift3 = lp3.iv_is_shl_or_shr;
                    lfs.gs_axis3 = lp3.iv_grid_stride_axis;
                    lfs.const_work_mult = eff_cmult;
                    preconds.add_loop_finite(lfs);
                    for (int u : sub) loop_promoted[u] = true;
                }
            }
        }

        if (!pure_const_nodes.empty() && total_pure_const_work > 0 && total_pure_const_work <= 65536) {
            for (const auto& wub : pure_const_wrap_ubs) {
                preconds.add_no_s32_overflow(wub);
            }
            LoopFiniteSpec lfs;
            lfs.bound1 = -1;
            lfs.max1 = 0ULL;
            lfs.const_work_mult = static_cast<uint64_t>(total_pure_const_work);
            preconds.add_loop_finite(lfs);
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
        CanonicalCheck fw;
        fw.kind = CanonicalCheckKind::FullWarps;
        res.preconditions->checks.push_back(std::move(fw));
    }
    if (fn.is_entry && res.needs_full_warpgroups128_precond) {
        CanonicalCheck fwg;
        fwg.kind = CanonicalCheckKind::FullWarpgroups128;
        res.preconditions->checks.push_back(std::move(fwg));
    }

    bind_param_metadata(fn, res.preconditions->checks);
    return res;
}

} // namespace kernelguard
