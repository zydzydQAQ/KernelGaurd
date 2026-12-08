#include "ptx_precondition.hpp"

#include <algorithm>
#include <cstring>
#include <utility>

namespace kernelguard {

namespace {

ParamScalarKind classify_ptx_param_kind(const PtxParam& p, uint32_t& out_bytes) {
    if (p.array_bytes > 0) {
        out_bytes = p.array_bytes;
        return ParamScalarKind::ByteArray;
    }
    const std::string& t = p.type;
    if (t.find(".v2") != std::string::npos || t.find(".v4") != std::string::npos || t.find(".v8") != std::string::npos) {
        uint32_t vec = 1u;
        uint32_t elem = 4u;
        size_t pos = 0;
        while (pos < t.size()) {
            if (t[pos] != '.') { ++pos; continue; }
            size_t next = t.find('.', pos + 1);
            std::string m = (next == std::string::npos) ? t.substr(pos) : t.substr(pos, next - pos);
            pos = (next == std::string::npos) ? t.size() : next;
            if (m == ".v2") { vec = 2u; continue; }
            if (m == ".v4") { vec = 4u; continue; }
            if (m == ".v8") { vec = 8u; continue; }
            if (m.find("128") != std::string::npos) elem = 16u;
            else if (m.find("64") != std::string::npos) elem = 8u;
            else if (m.find("32") != std::string::npos) elem = 4u;
            else if (m.find("16") != std::string::npos) elem = 2u;
            else if (m.find('8') != std::string::npos) elem = 1u;
        }
        out_bytes = elem * vec;
        return ParamScalarKind::ByteArray;
    }
    if (t == ".u8" || t == ".b8")   { out_bytes = 1; return ParamScalarKind::U8; }
    if (t == ".s8")                 { out_bytes = 1; return ParamScalarKind::S8; }
    if (t == ".u16" || t == ".b16") { out_bytes = 2; return ParamScalarKind::U16; }
    if (t == ".s16")                { out_bytes = 2; return ParamScalarKind::S16; }
    if (t == ".f16" || t == ".bf16"){ out_bytes = 2; return ParamScalarKind::F16; }
    if (t == ".s32")                { out_bytes = 4; return ParamScalarKind::S32; }
    if (t == ".f32")                { out_bytes = 4; return ParamScalarKind::F32; }
    if (t == ".u64" || t == ".b64") { out_bytes = 8; return ParamScalarKind::U64; }
    if (t == ".s64")                { out_bytes = 8; return ParamScalarKind::S64; }
    if (t == ".f64")                { out_bytes = 8; return ParamScalarKind::F64; }
    if (t == ".b128")               { out_bytes = 16; return ParamScalarKind::ByteArray; }
    out_bytes = 4;
    return ParamScalarKind::U32;
}

bool extract_nonneg_u64_host(const std::vector<uint64_t>& raw_param_bits,
                             int pidx,
                             const std::string& ptype,
                             uint64_t& out) {
    if (pidx < 0 || pidx >= static_cast<int>(raw_param_bits.size())) return false;
    uint64_t raw = raw_param_bits[pidx];
    // Soundness: NEVER clamp negative signed values to 0! A negative .s32/.s64 bound or stride
    // (e.g. N = -1 under unsigned setp.lt.u32, or stride = -1024 in 2D indexing) MUST fail the
    // fast precondition so execution falls back to __kg_checked dynamic SFI bounds checks.
    if (ptype == ".s32") {
        int32_t v = static_cast<int32_t>(raw & 0xFFFFFFFFu);
        if (v < 0) return false;
        out = static_cast<uint64_t>(v);
        return true;
    }
    if (ptype == ".s64") {
        int64_t v = static_cast<int64_t>(raw);
        if (v < 0) return false;
        out = static_cast<uint64_t>(v);
        return true;
    }
    if (ptype == ".s16") {
        int16_t v = static_cast<int16_t>(raw & 0xFFFFu);
        if (v < 0) return false;
        out = static_cast<uint64_t>(v);
        return true;
    }
    if (ptype == ".s8") {
        int8_t v = static_cast<int8_t>(raw & 0xFFu);
        if (v < 0) return false;
        out = static_cast<uint64_t>(v);
        return true;
    }
    if (ptype == ".u32" || ptype == ".b32") {
        out = raw & 0xFFFFFFFFULL;
        return true;
    }
    if (ptype == ".u16" || ptype == ".b16") {
        out = raw & 0xFFFFULL;
        return true;
    }
    if (ptype == ".u8" || ptype == ".b8") {
        out = raw & 0xFFULL;
        return true;
    }
    out = raw;
    return true;
}

void emit_load_param_nonneg_u64_ptx(std::ostream& out,
                                    const std::string& pname,
                                    const std::string& ptype,
                                    const std::string& dst_u64,
                                    const std::string& fail_lbl) {
    if (ptype == ".u64" || ptype == ".b64") {
        out << "    ld.param.u64 " << dst_u64 << ", [" << pname << "];\n";
    } else if (ptype == ".s64") {
        out << "    ld.param.s64 " << dst_u64 << ", [" << pname << "];\n";
        out << "    setp.lt.s64 %kg_p, " << dst_u64 << ", 0;\n";
        out << "    @%kg_p bra " << fail_lbl << ";\n";
    } else if (ptype == ".s32") {
        out << "    ld.param.s32 %kg_tmp32, [" << pname << "];\n";
        out << "    setp.lt.s32 %kg_p, %kg_tmp32, 0;\n";
        out << "    @%kg_p bra " << fail_lbl << ";\n";
        out << "    cvt.u64.u32 " << dst_u64 << ", %kg_tmp32;\n";
    } else if (ptype == ".s16") {
        out << "    ld.param.s16 %kg_tmp32, [" << pname << "];\n";
        out << "    setp.lt.s32 %kg_p, %kg_tmp32, 0;\n";
        out << "    @%kg_p bra " << fail_lbl << ";\n";
        out << "    cvt.u64.u32 " << dst_u64 << ", %kg_tmp32;\n";
    } else if (ptype == ".s8") {
        out << "    ld.param.s8 %kg_tmp32, [" << pname << "];\n";
        out << "    setp.lt.s32 %kg_p, %kg_tmp32, 0;\n";
        out << "    @%kg_p bra " << fail_lbl << ";\n";
        out << "    cvt.u64.u32 " << dst_u64 << ", %kg_tmp32;\n";
    } else if (ptype == ".u16" || ptype == ".b16") {
        out << "    ld.param.u16 %kg_tmp32, [" << pname << "];\n";
        out << "    cvt.u64.u32 " << dst_u64 << ", %kg_tmp32;\n";
    } else if (ptype == ".u8" || ptype == ".b8") {
        out << "    ld.param.u8 %kg_tmp32, [" << pname << "];\n";
        out << "    cvt.u64.u32 " << dst_u64 << ", %kg_tmp32;\n";
    } else {
        out << "    ld.param.u32 %kg_tmp32, [" << pname << "];\n";
        out << "    cvt.u64.u32 " << dst_u64 << ", %kg_tmp32;\n";
    }
}

// Emits overflow-checked 64-bit multiplication `dst = dst * rhs`, branching to `fail_lbl` on wrap!
void emit_checked_mul_u64_ptx(std::ostream& out,
                              const std::string& dst,
                              const std::string& rhs,
                              const std::string& hi_scratch,
                              const std::string& fail_lbl) {
    out << "    mul.hi.u64 " << hi_scratch << ", " << dst << ", " << rhs << ";\n";
    out << "    setp.ne.u64 %kg_p, " << hi_scratch << ", 0;\n";
    out << "    @%kg_p bra " << fail_lbl << ";\n";
    out << "    mul.lo.u64 " << dst << ", " << dst << ", " << rhs << ";\n";
}

void emit_checked_add_u64_ptx(std::ostream& out,
                              const std::string& dst,
                              const std::string& rhs,
                              const std::string& sum_scratch,
                              const std::string& fail_lbl) {
    out << "    add.u64 " << sum_scratch << ", " << dst << ", " << rhs << ";\n";
    out << "    setp.lt.u64 %kg_p, " << sum_scratch << ", " << dst << ";\n";
    out << "    @%kg_p bra " << fail_lbl << ";\n";
    out << "    mov.u64 " << dst << ", " << sum_scratch << ";\n";
}

bool eval_factor_host(int code,
                      const std::vector<uint64_t>& raw_param_bits,
                      const std::string& ptype,
                      const LaunchDims& dims,
                      uint64_t& out) {
    if (code >= 0) return extract_nonneg_u64_host(raw_param_bits, code, ptype, out);
    if (code == KG_FACTOR_NCT_X) { out = dims.grid_x; return dims.grid_x > 0; }
    if (code == KG_FACTOR_NCT_Y) { out = dims.grid_y; return dims.grid_y > 0; }
    if (code == KG_FACTOR_NCT_Z) { out = dims.grid_z; return dims.grid_z > 0; }
    if (code == KG_FACTOR_NTD_X) { out = dims.block_x; return dims.block_x > 0; }
    if (code == KG_FACTOR_NTD_Y) { out = dims.block_y; return dims.block_y > 0; }
    if (code == KG_FACTOR_NTD_Z) { out = dims.block_z; return dims.block_z > 0; }
    if (code <= -100) { out = static_cast<uint64_t>(-code - 100); return true; }
    return false;
}

void emit_load_factor_ptx(std::ostream& out,
                          int code,
                          const std::string& pname,
                          const std::string& ptype,
                          const std::string& dst_u64,
                          const std::string& fail_lbl) {
    if (code >= 0) {
        if (pname.empty()) {
            out << "    bra " << fail_lbl << ";\n";
            return;
        }
        emit_load_param_nonneg_u64_ptx(out, pname, ptype, dst_u64, fail_lbl);
        return;
    }
    const char* sreg = nullptr;
    if (code == KG_FACTOR_NCT_X) sreg = "%nctaid.x";
    else if (code == KG_FACTOR_NCT_Y) sreg = "%nctaid.y";
    else if (code == KG_FACTOR_NCT_Z) sreg = "%nctaid.z";
    else if (code == KG_FACTOR_NTD_X) sreg = "%ntid.x";
    else if (code == KG_FACTOR_NTD_Y) sreg = "%ntid.y";
    else if (code == KG_FACTOR_NTD_Z) sreg = "%ntid.z";
    if (sreg) {
        out << "    mov.u32 %kg_tmp32, " << sreg << ";\n";
        out << "    cvt.u64.u32 " << dst_u64 << ", %kg_tmp32;\n";
        return;
    }
    if (code <= -100) {
        out << "    mov.u64 " << dst_u64 << ", " << static_cast<uint64_t>(-code - 100) << ";\n";
        return;
    }
    out << "    bra " << fail_lbl << ";\n";
}

} // namespace

std::vector<ParamAbiDesc> lower_param_abi_descs(const PtxFunction& fn) {
    std::vector<ParamAbiDesc> out;
    out.reserve(fn.params.size());
    for (const auto& p : fn.params) {
        ParamAbiDesc d;
        d.name = p.name;
        d.ptx_type = p.type;
        d.kind = classify_ptx_param_kind(p, d.byte_size);
        uint32_t nat_align = 1;
        if (p.array_bytes > 0) {
            if (p.type.find("128") != std::string::npos) nat_align = 16;
            else if (p.type.find("64") != std::string::npos) nat_align = 8;
            else if (p.type.find("32") != std::string::npos) nat_align = 4;
            else if (p.type.find("16") != std::string::npos) nat_align = 2;
            else nat_align = 1;
        } else {
            nat_align = std::max<uint32_t>(1u, d.byte_size);
        }
        d.align = std::max<uint32_t>(nat_align, p.align);
        d.is_pointer = p.is_pointer_candidate;
        out.push_back(std::move(d));
    }
    return out;
}

std::shared_ptr<CanonicalPreconditionSet> lower_canonical_preconditions(
    const PtxFunction& fn,
    const std::vector<EntryPrecondition>& preconds) {
    auto pset = std::make_shared<CanonicalPreconditionSet>();
    pset->checks.reserve(preconds.size());

    for (const auto& ep : preconds) {
        CanonicalCheck c;
        if (ep.kind == EntryPrecondKind::FullWarps) {
            c.kind = CanonicalCheckKind::FullWarps;
            pset->checks.push_back(std::move(c));
            continue;
        }
        if (ep.kind == EntryPrecondKind::FullWarpgroups128) {
            c.kind = CanonicalCheckKind::FullWarpgroups128;
            pset->checks.push_back(std::move(c));
            continue;
        }
        if (ep.kind == EntryPrecondKind::SharedTidBound || ep.kind == EntryPrecondKind::SharedDynamicBound) {
            c.kind = CanonicalCheckKind::SharedBound;
            c.shared_is_dynamic = (ep.kind == EntryPrecondKind::SharedDynamicBound);
            c.shared_static_size = ep.shared_static_size;
            c.tid_x_coeff = ep.tid_x_coeff;
            c.tid_y_coeff = ep.tid_y_coeff;
            c.tid_z_coeff = ep.tid_z_coeff;
            c.tid_max_extra_plus_w = ep.tid_max_extra_plus_w;
            pset->checks.push_back(std::move(c));
            continue;
        }

        if (ep.kind == EntryPrecondKind::LoopFiniteBound) {
            c.kind = CanonicalCheckKind::LoopFinite;
            c.param1_index = ep.bound_param_index;
            c.param1_name = ep.bound_param_name;
            c.param1_type = ep.bound_param_type;
            c.max_loop_bound = ep.max_loop_bound;
            c.param2_index = ep.bound2_param_index;
            c.param2_name = ep.bound2_param_name;
            c.param2_type = ep.bound2_param_type;
            c.max_loop_bound2 = ep.max_loop_bound2;
            c.param3_index = ep.bound3_param_index;
            c.param3_name = ep.bound3_param_name;
            c.param3_type = ep.bound3_param_type;
            c.max_loop_bound3 = ep.max_loop_bound3;
            c.loop_step1 = std::max<uint64_t>(1ULL, ep.loop_step1);
            c.loop_step2 = std::max<uint64_t>(1ULL, ep.loop_step2);
            c.loop_step3 = std::max<uint64_t>(1ULL, ep.loop_step3);
            c.loop_grid_stride_axis1 = ep.loop_grid_stride_axis1;
            c.loop_grid_stride_axis2 = ep.loop_grid_stride_axis2;
            c.loop_grid_stride_axis3 = ep.loop_grid_stride_axis3;
            c.loop_bias1 = ep.loop_bias1;
            c.loop_bias2 = ep.loop_bias2;
            c.loop_bias3 = ep.loop_bias3;
            c.loop_is_shift1 = ep.loop_is_shift1;
            c.loop_is_shift2 = ep.loop_is_shift2;
            c.loop_is_shift3 = ep.loop_is_shift3;
            c.loop_const_work_mult = std::max<uint64_t>(1ULL, ep.loop_const_work_mult);
            pset->checks.push_back(std::move(c));
            continue;
        }

        if (ep.kind == EntryPrecondKind::NoS32Overflow) {
            c.kind = CanonicalCheckKind::NoS32Overflow;
            c.s32_ub = ep.s32_ub;
            if (ep.s32_ub.param_index >= 0 && ep.s32_ub.param_index < static_cast<int>(fn.params.size())) {
                c.param1_index = ep.s32_ub.param_index;
                c.param1_name = fn.params[ep.s32_ub.param_index].name;
                c.param1_type = fn.params[ep.s32_ub.param_index].type;
            } else if (ep.s32_ub.prod_count > 0 && ep.s32_ub.prod_count <= KG_MAX_PROD_FACTORS) {
                c.prod_count = ep.s32_ub.prod_count;
                for (int i = 0; i < ep.s32_ub.prod_count; ++i) {
                    int fc = ep.s32_ub.prod_factors[i];
                    c.prod_factors[i] = fc;
                    if (fc >= 0 && fc < static_cast<int>(fn.params.size())) {
                        c.prod_param_names[i] = fn.params[fc].name;
                        c.prod_param_types[i] = fn.params[fc].type;
                    }
                }
            }
            for (int i = 0; i < ep.s32_ub.req_pos_count && i < KG_MAX_PROD_FACTORS; ++i) {
                int rp = ep.s32_ub.req_pos_params[i];
                if (rp >= 0 && rp < static_cast<int>(fn.params.size())) {
                    c.req_pos_param_names[i] = fn.params[rp].name;
                    c.req_pos_param_types[i] = fn.params[rp].type;
                }
            }
            pset->checks.push_back(std::move(c));
            continue;
        }

        c.kind = CanonicalCheckKind::PointerSpan;
        c.ptr_param_index = ep.ptr_param_index;
        if (ep.ptr_param_index >= 0 && ep.ptr_param_index < static_cast<int>(fn.params.size())) {
            c.ptr_param_name = fn.params[ep.ptr_param_index].name;
        }
        c.req_ptr_align = ep.req_ptr_align;
        c.is_read = ep.is_read;
        c.is_write = ep.is_write;
        c.grid_axis = ep.grid_axis;
        c.param1_index = ep.bound_param_index;
        c.param1_name = ep.bound_param_name;
        c.param1_type = ep.bound_param_type;
        c.param2_index = ep.bound2_param_index;
        c.param2_name = ep.bound2_param_name;
        c.param2_type = ep.bound2_param_type;
        c.stride_param_index = ep.stride_param_index;
        c.stride_param_name = ep.stride_param_name;
        c.stride_param_type = ep.stride_param_type;
        c.align_param_index = ep.align_param_index;
        c.align_param_name = ep.align_param_name;
        c.align_param_type = ep.align_param_type;
        c.align_div = ep.align_div;
        c.require_positive = ep.require_positive;
        c.uses_32bit_byte_offset = ep.uses_32bit_byte_offset;
        c.scale_bytes = static_cast<uint64_t>(std::max<int64_t>(1, ep.scale_bytes));
        c.extra_bytes = static_cast<uint64_t>(std::max<int64_t>(0, ep.max_const_offset_plus_width));

        if (ep.kind == EntryPrecondKind::GlobalProdND) {
            c.prod_count = std::min(ep.prod_count, KG_MAX_PROD_FACTORS);
            for (int i = 0; i < c.prod_count; ++i) {
                int fc = ep.prod_factors[i];
                c.prod_factors[i] = fc;
                if (fc >= 0 && fc < static_cast<int>(fn.params.size())) {
                    c.prod_param_names[i] = fn.params[fc].name;
                    c.prod_param_types[i] = fn.params[fc].type;
                }
            }
            c.le_count = std::min(ep.le_count, 2);
            for (int i = 0; i < c.le_count; ++i) {
                int lf = ep.le_lhs_factors[i];
                c.le_lhs_factors[i] = lf;
                if (lf >= 0 && lf < static_cast<int>(fn.params.size())) {
                    c.le_lhs_names[i] = fn.params[lf].name;
                    c.le_lhs_types[i] = fn.params[lf].type;
                }
                int rp = ep.le_rhs_params[i];
                c.le_rhs_params[i] = rp;
                if (rp >= 0 && rp < static_cast<int>(fn.params.size())) {
                    c.le_rhs_names[i] = fn.params[rp].name;
                    c.le_rhs_types[i] = fn.params[rp].type;
                }
            }
            c.div_check_param = ep.div_check_param;
            c.div_check_const = ep.div_check_const;
            if (ep.div_check_param >= 0 && ep.div_check_param < static_cast<int>(fn.params.size())) {
                c.div_check_name = fn.params[ep.div_check_param].name;
                c.div_check_type = fn.params[ep.div_check_param].type;
            }
        } else if (ep.kind == EntryPrecondKind::GlobalGridBlock2D) {
            for (int a = 0; a < 3; ++a) {
                c.gb_row_ctaid[a] = ep.gb_row_ctaid[a];
                c.gb_row_tid[a] = ep.gb_row_tid[a];
                c.gb_col_ctaid[a] = ep.gb_col_ctaid[a];
                c.gb_col_tid[a] = ep.gb_col_tid[a];
            }
            c.gb_row_const = ep.gb_row_const;
            c.gb_col_const = ep.gb_col_const;
            c.gb_loop_step = ep.gb_loop_step;
            c.gb_step_advances_row = ep.gb_step_advances_row;
        }

        switch (ep.kind) {
            case EntryPrecondKind::GlobalConstBound:     c.span_kind = CanonicalSpanKind::ConstSpan; break;
            case EntryPrecondKind::Global1D:             c.span_kind = CanonicalSpanKind::Linear1D; break;
            case EntryPrecondKind::Global2DParam:        c.span_kind = CanonicalSpanKind::Rect2D; break;
            case EntryPrecondKind::Global2DStridedParam: c.span_kind = CanonicalSpanKind::StridedRect2D; break;
            case EntryPrecondKind::GlobalProdND:         c.span_kind = CanonicalSpanKind::ProdND; break;
            case EntryPrecondKind::GlobalGridBlock2D:    c.span_kind = CanonicalSpanKind::GridBlock2D; break;
            case EntryPrecondKind::Global1DGrid:         c.span_kind = CanonicalSpanKind::Grid1D; break;
            case EntryPrecondKind::Global2DGrid:         c.span_kind = CanonicalSpanKind::Grid2D; break;
            default:                                     c.span_kind = CanonicalSpanKind::Linear1D; break;
        }
        pset->checks.push_back(std::move(c));
    }
    return pset;
}

void evaluate_canonical_preconditions_split_host(
    const CanonicalPreconditionSet& pset,
    const KernelGuardCtx* opt_ctx,
    const std::vector<KGRegionDesc>& sorted_regions,
    const std::vector<uint64_t>& raw_param_bits,
    const LaunchDims& dims,
    bool& out_mem_ok,
    bool& out_loop_ok) {

    out_mem_ok = true;
    out_loop_ok = true;

    auto grid_dim_for_axis = [&](int ax) -> uint64_t {
        if (ax == 0) return dims.grid_x;
        if (ax == 1) return dims.grid_y;
        return dims.grid_z;
    };

    auto lookup_region = [&](int k, uint64_t& out_slice_off) -> const KGRegionDesc* {
        if (k < 0 || k >= static_cast<int>(raw_param_bits.size())) return nullptr;
        uint64_t ptr_val = raw_param_bits[k];
        const KGRegionDesc* reg = nullptr;
        if (opt_ctx != nullptr && k < static_cast<int>(KG_MAX_PARAMS) &&
            opt_ctx->param_region_map[k] < sorted_regions.size()) {
            const auto& cand = sorted_regions[opt_ctx->param_region_map[k]];
            uint64_t sz = std::max(cand.read_size, cand.write_size);
            if (ptr_val >= cand.base && ptr_val - cand.base < sz) {
                reg = &cand;
            }
        }
        if (!reg) {
            reg = find_region_sorted(sorted_regions, ptr_val, nullptr);
        }
        if (!reg || ptr_val < reg->base) return nullptr;
        out_slice_off = ptr_val - reg->base;
        return reg;
    };

    auto fail_mem = [&]() {
        out_mem_ok = false;
    };

    for (const auto& c : pset.checks) {
        if (c.kind == CanonicalCheckKind::FullWarps) {
            if (dims.block_x == 0 || dims.block_y == 0 || dims.block_z == 0) { fail_mem(); return; }
            const uint64_t total_threads =
                static_cast<uint64_t>(dims.block_x) *
                static_cast<uint64_t>(dims.block_y) *
                static_cast<uint64_t>(dims.block_z);
            if (total_threads == 0ULL || (total_threads & 31ULL) != 0ULL) { fail_mem(); return; }
            continue;
        }
        if (c.kind == CanonicalCheckKind::FullWarpgroups128) {
            if (dims.block_x == 0 || dims.block_y == 0 || dims.block_z == 0) { fail_mem(); return; }
            const uint64_t total_threads =
                static_cast<uint64_t>(dims.block_x) *
                static_cast<uint64_t>(dims.block_y) *
                static_cast<uint64_t>(dims.block_z);
            if (total_threads < 128ULL || (total_threads & 127ULL) != 0ULL) { fail_mem(); return; }
            continue;
        }
        if (c.kind == CanonicalCheckKind::SharedBound) {
            if (dims.block_x == 0 || dims.block_y == 0 || dims.block_z == 0) { fail_mem(); return; }
            uint64_t limit = c.shared_is_dynamic
                                 ? static_cast<uint64_t>(opt_ctx ? opt_ctx->smem_limit : dims.shared_mem_bytes)
                                 : c.shared_static_size;
            uint64_t max_b = static_cast<uint64_t>(std::max<int64_t>(0, c.tid_max_extra_plus_w));
            if (c.tid_x_coeff > 0 && dims.block_x > 1) max_b += static_cast<uint64_t>(dims.block_x - 1) * c.tid_x_coeff;
            if (c.tid_y_coeff > 0 && dims.block_y > 1) max_b += static_cast<uint64_t>(dims.block_y - 1) * c.tid_y_coeff;
            if (c.tid_z_coeff > 0 && dims.block_z > 1) max_b += static_cast<uint64_t>(dims.block_z - 1) * c.tid_z_coeff;
            if (max_b > limit) { fail_mem(); return; }
            continue;
        }

        if (c.kind == CanonicalCheckKind::LoopFinite) {
            if (!out_loop_ok) continue;
            auto eval_one_loop = [&]() -> bool {
                if (dims.block_x == 0 || dims.block_y == 0 || dims.block_z == 0) return false;
                constexpr uint64_t KG_MAX_GRID_LOOP_WORK = 67108864ULL; // 64M CTA-iters (<5ms on GPU)
                constexpr uint64_t KG_INT32_MAX_L = 2147483647ULL;
                auto grid_stride_for_axis = [&](int ax) -> uint64_t {
                    uint64_t g = (ax == 0) ? dims.grid_x : ((ax == 1) ? dims.grid_y : dims.grid_z);
                    uint64_t b = (ax == 0) ? dims.block_x : ((ax == 1) ? dims.block_y : dims.block_z);
                    if (g == 0 || b == 0 || g > KG_INT32_MAX_L / b) return 0ULL;
                    return g * b;
                };
                auto eval_param_trips = [&](int pidx, const std::string& ptype, uint64_t max_b,
                                            uint64_t step, int gs_axis, uint64_t bias, bool is_shift,
                                            uint64_t& out_trips) -> bool {
                    uint64_t n_lim = 0;
                    if (!extract_nonneg_u64_host(raw_param_bits, pidx, ptype, n_lim)) return false;
                    uint64_t eff_step = step;
                    uint64_t eff_max_b = max_b;
                    if (gs_axis >= 0) {
                        eff_step = grid_stride_for_axis(gs_axis);
                        if (eff_step == 0ULL) return false;
                        eff_max_b = KG_INT32_MAX_L;
                        if (n_lim > KG_INT32_MAX_L - eff_step) return false;
                    }
                    if (n_lim > eff_max_b) return false;
                    if (is_shift) {
                        out_trips = (n_lim == 0ULL) ? 1ULL : 32ULL;
                        return true;
                    }
                    if (bias > UINT64_MAX - n_lim) return false;
                    uint64_t eff_n = n_lim + bias;
                    if (eff_step > 1ULL) {
                        if (eff_step - 1ULL > UINT64_MAX - eff_n) return false;
                        eff_n = (eff_n + eff_step - 1ULL) / eff_step;
                    }
                    out_trips = std::max<uint64_t>(1ULL, eff_n);
                    return true;
                };

                uint64_t nest_work = std::max<uint64_t>(1ULL, c.loop_const_work_mult);
                if (nest_work > KG_MAX_GRID_LOOP_WORK) return false;
                if (c.param1_index >= 0) {
                    uint64_t t1 = 1ULL;
                    if (!eval_param_trips(c.param1_index, c.param1_type, c.max_loop_bound,
                                          c.loop_step1, c.loop_grid_stride_axis1, c.loop_bias1, c.loop_is_shift1, t1)) {
                        return false;
                    }
                    if (t1 > KG_MAX_GRID_LOOP_WORK / nest_work) return false;
                    nest_work *= t1;
                }
                if (c.param2_index >= 0) {
                    uint64_t t2 = 1ULL;
                    if (!eval_param_trips(c.param2_index, c.param2_type, c.max_loop_bound2,
                                          c.loop_step2, c.loop_grid_stride_axis2, c.loop_bias2, c.loop_is_shift2, t2)) {
                        return false;
                    }
                    if (t2 > KG_MAX_GRID_LOOP_WORK / nest_work) return false;
                    nest_work *= t2;
                }
                if (c.param3_index >= 0) {
                    uint64_t t3 = 1ULL;
                    if (!eval_param_trips(c.param3_index, c.param3_type, c.max_loop_bound3,
                                          c.loop_step3, c.loop_grid_stride_axis3, c.loop_bias3, c.loop_is_shift3, t3)) {
                        return false;
                    }
                    if (t3 > KG_MAX_GRID_LOOP_WORK / nest_work) return false;
                    nest_work *= t3;
                }
                uint64_t gx = dims.grid_x, gy = dims.grid_y, gz = dims.grid_z;
                if (gx == 0 || gy == 0 || gz == 0) return false;
                if (gx > KG_MAX_GRID_LOOP_WORK || gy > KG_MAX_GRID_LOOP_WORK / gx) return false;
                uint64_t gxy = gx * gy;
                if (gz > KG_MAX_GRID_LOOP_WORK / gxy) return false;
                uint64_t total_ctas = gxy * gz;
                if (nest_work > KG_MAX_GRID_LOOP_WORK / total_ctas) return false;
                return true;
            };
            if (!eval_one_loop()) out_loop_ok = false;
            continue;
        }

        auto eval_mem_check = [&]() -> bool {

        if (c.kind == CanonicalCheckKind::NoS32Overflow) {
            constexpr uint64_t KG_INT32_MAX = 2147483647ULL;
            const auto& u = c.s32_ub;
            if (!u.valid) return false;
            for (int ri = 0; ri < u.req_pos_count && ri < KG_MAX_PROD_FACTORS; ++ri) {
                uint64_t rp = 0;
                if (!extract_nonneg_u64_host(raw_param_bits, u.req_pos_params[ri], c.req_pos_param_types[ri], rp) ||
                    rp == 0 || rp > KG_INT32_MAX) {
                    return false;
                }
            }
            uint64_t acc = u.ub_const;
            if (acc > KG_INT32_MAX) return false;
            auto add_prod = [&](uint64_t coeff, uint64_t val) -> bool {
                if (coeff == 0 || val == 0) return true;
                if (coeff > KG_INT32_MAX / val) return false;
                uint64_t p = coeff * val;
                if (p > KG_INT32_MAX - acc) return false;
                acc += p;
                return true;
            };
            auto add_prod2 = [&](uint64_t coeff, uint64_t v1, uint64_t v2) -> bool {
                if (coeff == 0 || v1 == 0 || v2 == 0) return true;
                if (v1 > KG_INT32_MAX / v2) return false;
                return add_prod(coeff, v1 * v2);
            };
            if (!add_prod(u.ub_gx, dims.grid_x)) return false;
            if (!add_prod(u.ub_gy, dims.grid_y)) return false;
            if (!add_prod(u.ub_gz, dims.grid_z)) return false;
            if (!add_prod(u.ub_bx, dims.block_x)) return false;
            if (!add_prod(u.ub_by, dims.block_y)) return false;
            if (!add_prod(u.ub_bz, dims.block_z)) return false;
            if (!add_prod2(u.ub_gx_bx, dims.grid_x, dims.block_x)) return false;
            if (!add_prod2(u.ub_gy_by, dims.grid_y, dims.block_y)) return false;
            if (!add_prod2(u.ub_gz_bz, dims.grid_z, dims.block_z)) return false;
            if (u.param_index >= 0 && u.param_scale > 0) {
                uint64_t pv = 0;
                if (!extract_nonneg_u64_host(raw_param_bits, u.param_index, c.param1_type, pv)) return false;
                if (!add_prod(u.param_scale, pv)) return false;
            } else if (c.prod_count > 0) {
                uint64_t prod = 1ULL;
                uint64_t nz_prod = 1ULL;
                bool has_zero = false;
                for (int fi = 0; fi < c.prod_count && fi < KG_MAX_PROD_FACTORS; ++fi) {
                    uint64_t fv = 0;
                    if (!eval_factor_host(c.prod_factors[fi], raw_param_bits, c.prod_param_types[fi], dims, fv)) {
                        return false;
                    }
                    if (fv > KG_INT32_MAX) return false;
                    if (fv == 0ULL) {
                        has_zero = true;
                        continue;
                    }
                    if (nz_prod > KG_INT32_MAX / fv) return false;
                    nz_prod *= fv;
                }
                prod = has_zero ? 0ULL : nz_prod;
                if (!add_prod(1ULL, prod)) return false;
            }
            return true;
        }

        // PointerSpan: identical alignment, region lookup, overflow, and RW size check as device PTX!
        uint64_t slice_off = 0;
        const KGRegionDesc* reg = lookup_region(c.ptr_param_index, slice_off);
        if (!reg) return false;
        if (c.req_ptr_align > 1) {
            if ((c.req_ptr_align & (c.req_ptr_align - 1)) != 0 ||
                (raw_param_bits[c.ptr_param_index] & (c.req_ptr_align - 1)) != 0) {
                return false;
            }
        }

        // 32-bit signed index wrap guard: CUDA/Triton kernels routinely compute
        // `int idx = blockIdx.x * stride + col` in 32-bit signed arithmetic (`mul.lo.s32` /
        // `add.s32` + `mul.wide.s32`) before scaling by `sizeof(T)`. If element count (or
        // Grid1D byte span) exceeds INT32_MAX (2,147,483,647), 32-bit signed intermediate math
        // can wrap negative even when 64-bit unsigned byte span fits inside `reg->read_size`.
        // Fall back to `__kg_checked` whenever span exceeds INT32_MAX so 64-bit unsigned SFI
        // bounds checks catch any negative pointer wrap soundly.
        constexpr uint64_t KG_MAX_S32_INDEX_ELEMS = 2147483647ULL;

        uint64_t needed = 0;
        if (c.span_kind == CanonicalSpanKind::ConstSpan) {
            needed = c.extra_bytes;
        } else if (c.span_kind == CanonicalSpanKind::Grid1D) {
            uint64_t gdim = grid_dim_for_axis(c.grid_axis);
            if (gdim == 0) return true;
            uint64_t gm1 = gdim - 1ULL;
            if (gm1 > 0 && c.scale_bytes > (UINT64_MAX / gm1)) return false;
            uint64_t rows_span = gm1 * c.scale_bytes;
            if (rows_span > UINT64_MAX - c.extra_bytes) return false;
            needed = rows_span + c.extra_bytes;
            if (needed > KG_MAX_S32_INDEX_ELEMS) return false;
        } else if (c.span_kind == CanonicalSpanKind::Grid2D) {
            uint64_t gdim = grid_dim_for_axis(c.grid_axis);
            if (gdim == 0) return true;
            uint64_t stride = 0, cols = 0;
            if (!extract_nonneg_u64_host(raw_param_bits, c.param1_index, c.param1_type, stride)) return false;
            if (!extract_nonneg_u64_host(raw_param_bits, c.param2_index, c.param2_type, cols)) return false;
            if (c.align_div > 1 && ((stride % c.align_div) != 0 || (cols % c.align_div) != 0)) return false;
            uint64_t gm1 = gdim - 1ULL;
            if (gm1 > 0 && stride > (UINT64_MAX / gm1)) return false;
            uint64_t row_elems = gm1 * stride;
            if (row_elems > UINT64_MAX - cols) return false;
            uint64_t total_elems = row_elems + cols;
            if (total_elems > KG_MAX_S32_INDEX_ELEMS) return false;
            if (total_elems > 0 && c.scale_bytes > (UINT64_MAX / total_elems)) return false;
            needed = total_elems * c.scale_bytes;
            if (needed > UINT64_MAX - c.extra_bytes) return false;
            needed += c.extra_bytes;
            if (c.uses_32bit_byte_offset && needed > KG_MAX_S32_INDEX_ELEMS) return false;
        } else if (c.span_kind == CanonicalSpanKind::StridedRect2D) {
            uint64_t rows = 0, cols = 0, stride = 0;
            if (!extract_nonneg_u64_host(raw_param_bits, c.param1_index, c.param1_type, rows)) return false;
            if (!extract_nonneg_u64_host(raw_param_bits, c.param2_index, c.param2_type, cols)) return false;
            if (!extract_nonneg_u64_host(raw_param_bits, c.stride_param_index, c.stride_param_type, stride)) return false;
            if (c.align_div > 1 && ((stride % c.align_div) != 0 || (cols % c.align_div) != 0)) return false;
            if (rows == 0 || cols == 0) return true;
            uint64_t rm1 = rows - 1ULL;
            if (rm1 > 0 && stride > (UINT64_MAX / rm1)) return false;
            uint64_t row_elems = rm1 * stride;
            if (row_elems > UINT64_MAX - cols) return false;
            uint64_t total_elems = row_elems + cols;
            if (total_elems > KG_MAX_S32_INDEX_ELEMS) return false;
            if (total_elems > 0 && c.scale_bytes > (UINT64_MAX / total_elems)) return false;
            needed = total_elems * c.scale_bytes;
            if (needed > UINT64_MAX - c.extra_bytes) return false;
            needed += c.extra_bytes;
            if (c.uses_32bit_byte_offset && needed > KG_MAX_S32_INDEX_ELEMS) return false;
        } else if (c.span_kind == CanonicalSpanKind::ProdND) {
            if (c.prod_count <= 0) return false;
            for (int i = 0; i < c.le_count && i < 2; ++i) {
                uint64_t lv = 0, rv = 0;
                if (!eval_factor_host(c.le_lhs_factors[i], raw_param_bits, c.le_lhs_types[i], dims, lv)) return false;
                if (!extract_nonneg_u64_host(raw_param_bits, c.le_rhs_params[i], c.le_rhs_types[i], rv)) return false;
                if (lv > rv) return false;
            }
            if (c.div_check_param >= 0 && c.div_check_const > 1) {
                uint64_t dv = 0;
                if (!extract_nonneg_u64_host(raw_param_bits, c.div_check_param, c.div_check_type, dv)) return false;
                if ((dv % c.div_check_const) != 0) return false;
            }
            uint64_t nz_count = 1ULL;
            bool has_zero = false;
            for (int fi = 0; fi < c.prod_count && fi < KG_MAX_PROD_FACTORS; ++fi) {
                uint64_t fv = 0;
                if (!eval_factor_host(c.prod_factors[fi], raw_param_bits, c.prod_param_types[fi], dims, fv)) {
                    return false;
                }
                if (fi == c.prod_count - 1 && c.align_div > 1) {
                    if ((fv % c.align_div) != 0) return false;
                }
                if (fv > KG_MAX_S32_INDEX_ELEMS) return false;
                if (fv == 0ULL) {
                    has_zero = true;
                    continue;
                }
                if (nz_count > KG_MAX_S32_INDEX_ELEMS / fv) return false;
                nz_count *= fv;
            }
            uint64_t count = has_zero ? 0ULL : nz_count;
            if (count == 0ULL) return true;
            if (c.scale_bytes > (UINT64_MAX / count)) return false;
            needed = count * c.scale_bytes;
            if (needed > UINT64_MAX - c.extra_bytes) return false;
            needed += c.extra_bytes;
            if (c.uses_32bit_byte_offset && needed > KG_MAX_S32_INDEX_ELEMS) return false;
        } else if (c.span_kind == CanonicalSpanKind::GridBlock2D) {
            if (dims.grid_x == 0 || dims.grid_y == 0 || dims.grid_z == 0 ||
                dims.block_x == 0 || dims.block_y == 0 || dims.block_z == 0) return true;
            uint64_t stride = 0;
            if (!extract_nonneg_u64_host(raw_param_bits, c.stride_param_index, c.stride_param_type, stride)) return false;
            if (stride > KG_MAX_S32_INDEX_ELEMS) return false;
            auto eval_gb_max = [&](const int64_t cc[3], const int64_t tc[3], int64_t c0, uint64_t& out_m) -> bool {
                if (c0 < 0) return false;
                uint64_t acc = static_cast<uint64_t>(c0);
                const uint64_t gd[3] = {dims.grid_x, dims.grid_y, dims.grid_z};
                const uint64_t bd[3] = {dims.block_x, dims.block_y, dims.block_z};
                for (int a = 0; a < 3; ++a) {
                    if (cc[a] < 0 || tc[a] < 0) return false;
                    if (cc[a] > 0 && gd[a] > 1) {
                        uint64_t gm1 = gd[a] - 1ULL;
                        uint64_t uc = static_cast<uint64_t>(cc[a]);
                        if (gm1 > KG_MAX_S32_INDEX_ELEMS / uc) return false;
                        uint64_t term = gm1 * uc;
                        if (term > KG_MAX_S32_INDEX_ELEMS - acc) return false;
                        acc += term;
                    }
                    if (tc[a] > 0 && bd[a] > 1) {
                        uint64_t bm1 = bd[a] - 1ULL;
                        uint64_t ut = static_cast<uint64_t>(tc[a]);
                        if (bm1 > KG_MAX_S32_INDEX_ELEMS / ut) return false;
                        uint64_t term = bm1 * ut;
                        if (term > KG_MAX_S32_INDEX_ELEMS - acc) return false;
                        acc += term;
                    }
                }
                out_m = acc;
                return acc <= KG_MAX_S32_INDEX_ELEMS;
            };
            uint64_t max_row = 0, max_col = 0;
            if (!eval_gb_max(c.gb_row_ctaid, c.gb_row_tid, c.gb_row_const, max_row)) return false;
            if (!eval_gb_max(c.gb_col_ctaid, c.gb_col_tid, c.gb_col_const, max_col)) return false;
            if (c.param1_index >= 0 && c.gb_loop_step > 0) {
                uint64_t k_lim = 0;
                if (!extract_nonneg_u64_host(raw_param_bits, c.param1_index, c.param1_type, k_lim)) return false;
                if (k_lim == 0ULL) return true; // entry guard skips loop when K <= 0
                uint64_t step_u = static_cast<uint64_t>(c.gb_loop_step);
                uint64_t t_last = ((k_lim - 1ULL) / step_u) * step_u;
                if (c.gb_step_advances_row) {
                    if (t_last > KG_MAX_S32_INDEX_ELEMS - max_row) return false;
                    max_row += t_last;
                } else {
                    if (t_last > KG_MAX_S32_INDEX_ELEMS - max_col) return false;
                    max_col += t_last;
                }
            }
            if (max_row > 0 && stride > (KG_MAX_S32_INDEX_ELEMS / max_row)) return false;
            uint64_t row_elems = max_row * stride;
            if (row_elems > KG_MAX_S32_INDEX_ELEMS - max_col) return false;
            uint64_t max_idx = row_elems + max_col;
            if (max_idx > 0 && c.scale_bytes > (UINT64_MAX / max_idx)) return false;
            needed = max_idx * c.scale_bytes;
            if (needed > UINT64_MAX - c.extra_bytes) return false;
            needed += c.extra_bytes;
            if (c.uses_32bit_byte_offset && needed > KG_MAX_S32_INDEX_ELEMS) return false;
        } else {
            uint64_t n1 = 0;
            if (!extract_nonneg_u64_host(raw_param_bits, c.param1_index, c.param1_type, n1)) return false;
            if (c.require_positive && n1 == 0) return false;
            if (c.span_kind != CanonicalSpanKind::Rect2D && c.align_div > 1 && (n1 % c.align_div) != 0) return false;
            if (c.align_param_index >= 0) {
                uint64_t ap = 0;
                if (!extract_nonneg_u64_host(raw_param_bits, c.align_param_index, c.align_param_type, ap)) return false;
                if (ap == 0 || (n1 % ap) != 0) return false;
            }
            uint64_t count = n1;
            if (c.span_kind == CanonicalSpanKind::Rect2D) {
                uint64_t n2 = 0;
                if (!extract_nonneg_u64_host(raw_param_bits, c.param2_index, c.param2_type, n2)) return false;
                if (c.align_div > 1 && (n2 % c.align_div) != 0) return false;
                if (n1 > 0 && n2 > (UINT64_MAX / n1)) return false;
                count = n1 * n2;
                if (count > KG_MAX_S32_INDEX_ELEMS) return false;
            } else if (c.param1_type != ".u64" && c.param1_type != ".s64" && c.param1_type != ".b64") {
                if (count > KG_MAX_S32_INDEX_ELEMS) return false;
            }
            if (count > 0 && c.scale_bytes > (UINT64_MAX / count)) return false;
            needed = count * c.scale_bytes;
            if (needed > UINT64_MAX - c.extra_bytes) return false;
            needed += c.extra_bytes;
            if (c.uses_32bit_byte_offset && needed > KG_MAX_S32_INDEX_ELEMS) return false;
        }

        if (slice_off > UINT64_MAX - needed) return false;
        uint64_t end_off = slice_off + needed;
        if (c.is_read && end_off > reg->read_size) return false;
        if (c.is_write && end_off > reg->write_size) return false;
        return true;
        };
        if (!eval_mem_check()) {
            fail_mem();
            return;
        }
    }
}

bool evaluate_canonical_preconditions_host(
    const CanonicalPreconditionSet& pset,
    const KernelGuardCtx& ctx,
    const std::vector<KGRegionDesc>& sorted_regions,
    const std::vector<uint64_t>& raw_param_bits,
    const LaunchDims& dims) {
    bool mem_ok = true, loop_ok = true;
    evaluate_canonical_preconditions_split_host(pset, &ctx, sorted_regions, raw_param_bits, dims, mem_ok, loop_ok);
    return mem_ok && loop_ok;
}

void emit_canonical_preconditions_ptx(
    std::ostream& out,
    int fid,
    const CanonicalPreconditionSet& pset,
    const std::string& slow_lbl,
    const std::string& fast_go_lbl) {

    if (pset.checks.empty()) return;

    out << "    ld.global.nc.u32 %kg_tmp32, [%kg_ctx + " << ctx_off::HOST_PRECOND_OK << "];\n";
    out << "    setp.ne.u32 %kg_p, %kg_tmp32, 0;\n";
    out << "    @%kg_p bra " << fast_go_lbl << ";\n";
    out << "    ld.global.nc.u32 %kg_nreg, [%kg_ctx + " << ctx_off::NUM_REGIONS << "];\n";

    int cid = 0;
    for (const auto& c : pset.checks) {
        const std::string cpfx = "$KG_F" + std::to_string(fid) + "_EP" + std::to_string(cid++);

        if (c.kind == CanonicalCheckKind::FullWarps) {
            out << "    mov.u32 %kg_tmp32, %ntid.x;\n";
            out << "    mov.u32 %kg_i, %ntid.y;\n";
            out << "    mul.lo.u32 %kg_tmp32, %kg_tmp32, %kg_i;\n";
            out << "    mov.u32 %kg_i, %ntid.z;\n";
            out << "    mul.lo.u32 %kg_tmp32, %kg_tmp32, %kg_i;\n";
            out << "    and.b32 %kg_tmp32, %kg_tmp32, 31;\n";
            out << "    setp.ne.u32 %kg_p, %kg_tmp32, 0;\n";
            out << "    @%kg_p bra " << slow_lbl << ";\n";
            continue;
        }
        if (c.kind == CanonicalCheckKind::FullWarpgroups128) {
            out << "    mov.u32 %kg_tmp32, %ntid.x;\n";
            out << "    mov.u32 %kg_i, %ntid.y;\n";
            out << "    mul.lo.u32 %kg_tmp32, %kg_tmp32, %kg_i;\n";
            out << "    mov.u32 %kg_i, %ntid.z;\n";
            out << "    mul.lo.u32 %kg_tmp32, %kg_tmp32, %kg_i;\n";
            out << "    setp.lt.u32 %kg_p, %kg_tmp32, 128;\n";
            out << "    @%kg_p bra " << slow_lbl << ";\n";
            out << "    and.b32 %kg_tmp32, %kg_tmp32, 127;\n";
            out << "    setp.ne.u32 %kg_p, %kg_tmp32, 0;\n";
            out << "    @%kg_p bra " << slow_lbl << ";\n";
            continue;
        }

        if (c.kind == CanonicalCheckKind::SharedBound) {
            out << "    mov.u64 %kg_tmp64, " << std::max<int64_t>(0, c.tid_max_extra_plus_w) << ";\n";
            auto add_axis = [&](const char* nr, int64_t coeff) {
                if (coeff <= 0) return;
                out << "    mov.u32 %kg_tmp32, " << nr << ";\n";
                out << "    sub.u32 %kg_tmp32, %kg_tmp32, 1;\n";
                out << "    cvt.u64.u32 %kg_off, %kg_tmp32;\n";
                if (coeff > 1) out << "    mul.lo.u64 %kg_off, %kg_off, " << coeff << ";\n";
                out << "    add.u64 %kg_tmp64, %kg_tmp64, %kg_off;\n";
            };
            add_axis("%ntid.x", c.tid_x_coeff);
            add_axis("%ntid.y", c.tid_y_coeff);
            add_axis("%ntid.z", c.tid_z_coeff);
            if (!c.shared_is_dynamic) {
                out << "    setp.gt.u64 %kg_p, %kg_tmp64, " << c.shared_static_size << ";\n";
            } else {
                out << "    ld.global.nc.u32 %kg_slim, [%kg_ctx + " << ctx_off::SMEM_LIMIT << "];\n";
                out << "    cvt.u64.u32 %kg_lim, %kg_slim;\n";
                out << "    setp.gt.u64 %kg_p, %kg_tmp64, %kg_lim;\n";
            }
            out << "    @%kg_p bra " << slow_lbl << ";\n";
            continue;
        }

        if (c.kind == CanonicalCheckKind::LoopFinite) {
            constexpr uint64_t KG_MAX_GRID_LOOP_WORK = 67108864ULL;
            const uint64_t cmult = std::max<uint64_t>(1ULL, c.loop_const_work_mult);
            if (cmult > KG_MAX_GRID_LOOP_WORK) {
                out << "    bra " << slow_lbl << ";\n";
                continue;
            }
            out << "    mov.u64 %kg_tmp64, " << cmult << ";\n";
            auto emit_mul_param_trips = [&](int pidx, const std::string& pname, const std::string& ptype,
                                            uint64_t max_b, uint64_t step, int gs_axis,
                                            uint64_t bias, bool is_shift) {
                if (pidx < 0) return;
                if (pname.empty()) {
                    out << "    bra " << slow_lbl << ";\n";
                    return;
                }
                emit_load_param_nonneg_u64_ptx(out, pname, ptype, "%kg_off", slow_lbl);
                if (gs_axis >= 0) {
                    const char* gr = (gs_axis == 0) ? "%nctaid.x" : ((gs_axis == 1) ? "%nctaid.y" : "%nctaid.z");
                    const char* br = (gs_axis == 0) ? "%ntid.x" : ((gs_axis == 1) ? "%ntid.y" : "%ntid.z");
                    out << "    mov.u32 %kg_tmp32, " << gr << ";\n";
                    out << "    cvt.u64.u32 %kg_lim, %kg_tmp32;\n";
                    out << "    mov.u32 %kg_tmp32, " << br << ";\n";
                    out << "    cvt.u64.u32 %kg_scan_b, %kg_tmp32;\n";
                    emit_checked_mul_u64_ptx(out, "%kg_lim", "%kg_scan_b", "%kg_rb", slow_lbl);
                    out << "    setp.eq.u64 %kg_p, %kg_lim, 0;\n";
                    out << "    @%kg_p bra " << slow_lbl << ";\n";
                    out << "    setp.gt.u64 %kg_p, %kg_lim, 2147483647;\n";
                    out << "    @%kg_p bra " << slow_lbl << ";\n";
                    out << "    setp.gt.u64 %kg_p, %kg_off, 2147483647;\n";
                    out << "    @%kg_p bra " << slow_lbl << ";\n";
                    out << "    add.u64 %kg_scan_b, %kg_off, %kg_lim;\n";
                    out << "    setp.gt.u64 %kg_p, %kg_scan_b, 2147483647;\n";
                    out << "    @%kg_p bra " << slow_lbl << ";\n";
                    if (bias > 0ULL) {
                        out << "    mov.u64 %kg_scan_b, " << bias << ";\n";
                        emit_checked_add_u64_ptx(out, "%kg_off", "%kg_scan_b", "%kg_rb", slow_lbl);
                    }
                    out << "    sub.u64 %kg_scan_b, %kg_lim, 1;\n";
                    emit_checked_add_u64_ptx(out, "%kg_off", "%kg_scan_b", "%kg_rb", slow_lbl);
                    out << "    div.u64 %kg_off, %kg_off, %kg_lim;\n";
                    out << "    max.u64 %kg_off, %kg_off, 1;\n";
                } else {
                    out << "    setp.gt.u64 %kg_p, %kg_off, " << max_b << ";\n";
                    out << "    @%kg_p bra " << slow_lbl << ";\n";
                    if (is_shift) {
                        out << "    setp.eq.u64 %kg_p, %kg_off, 0;\n";
                        out << "    selp.u64 %kg_off, 1, 32, %kg_p;\n";
                    } else {
                        if (bias > 0ULL) {
                            out << "    mov.u64 %kg_lim, " << bias << ";\n";
                            emit_checked_add_u64_ptx(out, "%kg_off", "%kg_lim", "%kg_rb", slow_lbl);
                        }
                        if (step > 1ULL) {
                            out << "    mov.u64 %kg_lim, " << (step - 1ULL) << ";\n";
                            emit_checked_add_u64_ptx(out, "%kg_off", "%kg_lim", "%kg_rb", slow_lbl);
                            out << "    div.u64 %kg_off, %kg_off, " << step << ";\n";
                        }
                        out << "    max.u64 %kg_off, %kg_off, 1;\n";
                    }
                }
                emit_checked_mul_u64_ptx(out, "%kg_tmp64", "%kg_off", "%kg_rb", slow_lbl);
                out << "    setp.gt.u64 %kg_p, %kg_tmp64, " << KG_MAX_GRID_LOOP_WORK << ";\n";
                out << "    @%kg_p bra " << slow_lbl << ";\n";
            };
            emit_mul_param_trips(c.param1_index, c.param1_name, c.param1_type,
                                 c.max_loop_bound, c.loop_step1, c.loop_grid_stride_axis1, c.loop_bias1, c.loop_is_shift1);
            emit_mul_param_trips(c.param2_index, c.param2_name, c.param2_type,
                                 c.max_loop_bound2, c.loop_step2, c.loop_grid_stride_axis2, c.loop_bias2, c.loop_is_shift2);
            emit_mul_param_trips(c.param3_index, c.param3_name, c.param3_type,
                                 c.max_loop_bound3, c.loop_step3, c.loop_grid_stride_axis3, c.loop_bias3, c.loop_is_shift3);
            // Exact host/device parity: enforce total_ctas * nest_work <= 67,108,864 (64M CTA-iters)
            out << "    mov.u32 %kg_tmp32, %nctaid.x;\n";
            out << "    cvt.u64.u32 %kg_off, %kg_tmp32;\n";
            out << "    mov.u32 %kg_tmp32, %nctaid.y;\n";
            out << "    cvt.u64.u32 %kg_lim, %kg_tmp32;\n";
            emit_checked_mul_u64_ptx(out, "%kg_off", "%kg_lim", "%kg_rb", slow_lbl);
            out << "    mov.u32 %kg_tmp32, %nctaid.z;\n";
            out << "    cvt.u64.u32 %kg_lim, %kg_tmp32;\n";
            emit_checked_mul_u64_ptx(out, "%kg_off", "%kg_lim", "%kg_rb", slow_lbl);
            emit_checked_mul_u64_ptx(out, "%kg_tmp64", "%kg_off", "%kg_rb", slow_lbl);
            out << "    setp.gt.u64 %kg_p, %kg_tmp64, " << KG_MAX_GRID_LOOP_WORK << ";\n";
            out << "    @%kg_p bra " << slow_lbl << ";\n";
            continue;
        }

        if (c.kind == CanonicalCheckKind::NoS32Overflow) {
            constexpr uint64_t KG_INT32_MAX = 2147483647ULL;
            const auto& u = c.s32_ub;
            if (!u.valid || u.ub_const > KG_INT32_MAX) {
                out << "    bra " << slow_lbl << ";\n";
                continue;
            }
            bool missing_req = false;
            for (int ri = 0; ri < u.req_pos_count && ri < KG_MAX_PROD_FACTORS; ++ri) {
                if (c.req_pos_param_names[ri].empty()) {
                    missing_req = true;
                    break;
                }
                emit_load_param_nonneg_u64_ptx(out, c.req_pos_param_names[ri], c.req_pos_param_types[ri], "%kg_off", slow_lbl);
                out << "    setp.eq.u64 %kg_p, %kg_off, 0;\n";
                out << "    @%kg_p bra " << slow_lbl << ";\n";
                out << "    setp.gt.u64 %kg_p, %kg_off, " << KG_INT32_MAX << ";\n";
                out << "    @%kg_p bra " << slow_lbl << ";\n";
            }
            if (missing_req) {
                out << "    bra " << slow_lbl << ";\n";
                continue;
            }
            out << "    mov.u64 %kg_tmp64, " << u.ub_const << ";\n";
            auto emit_add_sreg = [&](uint64_t coeff, const char* sreg) {
                if (coeff == 0) return;
                out << "    mov.u32 %kg_tmp32, " << sreg << ";\n";
                out << "    cvt.u64.u32 %kg_off, %kg_tmp32;\n";
                if (coeff > 1) {
                    out << "    mov.u64 %kg_lim, " << coeff << ";\n";
                    emit_checked_mul_u64_ptx(out, "%kg_off", "%kg_lim", "%kg_rb", slow_lbl);
                }
                emit_checked_add_u64_ptx(out, "%kg_tmp64", "%kg_off", "%kg_rb", slow_lbl);
            };
            auto emit_add_sreg2 = [&](uint64_t coeff, const char* sr1, const char* sr2) {
                if (coeff == 0) return;
                out << "    mov.u32 %kg_tmp32, " << sr1 << ";\n";
                out << "    cvt.u64.u32 %kg_off, %kg_tmp32;\n";
                out << "    mov.u32 %kg_tmp32, " << sr2 << ";\n";
                out << "    cvt.u64.u32 %kg_lim, %kg_tmp32;\n";
                emit_checked_mul_u64_ptx(out, "%kg_off", "%kg_lim", "%kg_rb", slow_lbl);
                if (coeff > 1) {
                    out << "    mov.u64 %kg_lim, " << coeff << ";\n";
                    emit_checked_mul_u64_ptx(out, "%kg_off", "%kg_lim", "%kg_rb", slow_lbl);
                }
                emit_checked_add_u64_ptx(out, "%kg_tmp64", "%kg_off", "%kg_rb", slow_lbl);
            };
            emit_add_sreg(u.ub_gx, "%nctaid.x");
            emit_add_sreg(u.ub_gy, "%nctaid.y");
            emit_add_sreg(u.ub_gz, "%nctaid.z");
            emit_add_sreg(u.ub_bx, "%ntid.x");
            emit_add_sreg(u.ub_by, "%ntid.y");
            emit_add_sreg(u.ub_bz, "%ntid.z");
            emit_add_sreg2(u.ub_gx_bx, "%nctaid.x", "%ntid.x");
            emit_add_sreg2(u.ub_gy_by, "%nctaid.y", "%ntid.y");
            emit_add_sreg2(u.ub_gz_bz, "%nctaid.z", "%ntid.z");
            if (u.param_index >= 0 && u.param_scale > 0) {
                if (c.param1_name.empty()) {
                    out << "    bra " << slow_lbl << ";\n";
                    continue;
                }
                emit_load_param_nonneg_u64_ptx(out, c.param1_name, c.param1_type, "%kg_off", slow_lbl);
                if (u.param_scale > 1) {
                    out << "    mov.u64 %kg_lim, " << u.param_scale << ";\n";
                    emit_checked_mul_u64_ptx(out, "%kg_off", "%kg_lim", "%kg_rb", slow_lbl);
                }
                emit_checked_add_u64_ptx(out, "%kg_tmp64", "%kg_off", "%kg_rb", slow_lbl);
            } else if (c.prod_count > 0) {
                out << "    mov.u64 %kg_off, 1;\n";
                out << "    mov.u64 %kg_scan_b, 1;\n";
                for (int fi = 0; fi < c.prod_count && fi < KG_MAX_PROD_FACTORS; ++fi) {
                    emit_load_factor_ptx(out, c.prod_factors[fi], c.prod_param_names[fi],
                                         c.prod_param_types[fi], "%kg_lim", slow_lbl);
                    out << "    setp.gt.u64 %kg_p, %kg_lim, " << KG_INT32_MAX << ";\n";
                    out << "    @%kg_p bra " << slow_lbl << ";\n";
                    out << "    setp.eq.u64 %kg_p2, %kg_lim, 0;\n";
                    out << "    @%kg_p2 mov.u64 %kg_scan_b, 0;\n";
                    out << "    selp.u64 %kg_lim, 1, %kg_lim, %kg_p2;\n";
                    emit_checked_mul_u64_ptx(out, "%kg_off", "%kg_lim", "%kg_rb", slow_lbl);
                    out << "    setp.gt.u64 %kg_p, %kg_off, " << KG_INT32_MAX << ";\n";
                    out << "    @%kg_p bra " << slow_lbl << ";\n";
                }
                out << "    setp.eq.u64 %kg_p2, %kg_scan_b, 0;\n";
                out << "    @%kg_p2 mov.u64 %kg_off, 0;\n";
                emit_checked_add_u64_ptx(out, "%kg_tmp64", "%kg_off", "%kg_rb", slow_lbl);
            }
            out << "    setp.gt.u64 %kg_p, %kg_tmp64, " << KG_INT32_MAX << ";\n";
            out << "    @%kg_p bra " << slow_lbl << ";\n";
            continue;
        }

        if (c.ptr_param_index < 0 || c.ptr_param_name.empty()) {
            out << "    bra " << slow_lbl << ";\n";
            continue;
        }

        // 1. Load pointer param & enforce req_ptr_align (identical to host check; fail-closed if non-pow2!)
        out << "    ld.param.u64 %kg_addr, [" << c.ptr_param_name << "];\n";
        if (c.req_ptr_align > 1) {
            if ((c.req_ptr_align & (c.req_ptr_align - 1)) == 0) {
                out << "    and.b64 %kg_tmp64, %kg_addr, " << (c.req_ptr_align - 1) << ";\n";
                out << "    setp.ne.u64 %kg_p, %kg_tmp64, 0;\n";
                out << "    @%kg_p bra " << slow_lbl << ";\n";
            } else {
                out << "    bra " << slow_lbl << ";\n";
            }
        }

        // 2. Resolve region via PARAM_REGION_MAP O(1) fast-path with O(log N) binary search fallback
        //    over sorted `regions_dptr` so unbound params / >32 params stay fast on FAST_GO!
        const std::string bs_loop = cpfx + "_RBS";
        const std::string bs_done = cpfx + "_RBSDONE";
        const std::string hit_lbl = cpfx + "_RHIT";
        if (c.ptr_param_index < static_cast<int>(KG_MAX_PARAMS)) {
            out << "    ld.global.nc.u32 %kg_i, [%kg_ctx + " << (ctx_off::PARAM_REGION_MAP + 4u * c.ptr_param_index) << "];\n";
            out << "    setp.lt.u32 %kg_p, %kg_i, %kg_nreg;\n";
            out << "    @%kg_p bra " << hit_lbl << ";\n";
        }
        out << "    setp.eq.u32 %kg_p, %kg_nreg, 0;\n";
        out << "    @%kg_p bra " << slow_lbl << ";\n";
        out << "    ld.global.nc.u64 %kg_scan_p, [%kg_ctx + " << ctx_off::REGIONS_DPTR << "];\n";
        out << "    mov.u32 %kg_blo, 0;\n";
        out << "    mov.u32 %kg_bhi, %kg_nreg;\n";
        out << bs_loop << ":\n";
        out << "    setp.ge.u32 %kg_p, %kg_blo, %kg_bhi;\n";
        out << "    @%kg_p bra " << bs_done << ";\n";
        out << "    add.u32 %kg_bmid, %kg_blo, %kg_bhi;\n";
        out << "    shr.u32 %kg_bmid, %kg_bmid, 1;\n";
        out << "    cvt.u64.u32 %kg_tmp64, %kg_bmid;\n";
        out << "    shl.b64 %kg_tmp64, %kg_tmp64, 5;\n";
        out << "    add.u64 %kg_tmp64, %kg_scan_p, %kg_tmp64;\n";
        out << "    ld.global.nc.u64 %kg_scan_b, [%kg_tmp64 + 0];\n";
        out << "    setp.le.u64 %kg_p, %kg_scan_b, %kg_addr;\n";
        out << "    @%kg_p add.u32 %kg_blo, %kg_bmid, 1;\n";
        out << "    @!%kg_p mov.u32 %kg_bhi, %kg_bmid;\n";
        out << "    bra " << bs_loop << ";\n";
        out << bs_done << ":\n";
        out << "    setp.eq.u32 %kg_p, %kg_blo, 0;\n";
        out << "    @%kg_p bra " << slow_lbl << ";\n";
        out << "    sub.u32 %kg_i, %kg_blo, 1;\n";

        out << hit_lbl << ":\n";
        out << "    ld.global.nc.u64 %kg_scan_p, [%kg_ctx + " << ctx_off::REGIONS_DPTR << "];\n";
        out << "    cvt.u64.u32 %kg_tmp64, %kg_i;\n";
        out << "    shl.b64 %kg_tmp64, %kg_tmp64, 5;\n";
        out << "    add.u64 %kg_scan_p, %kg_scan_p, %kg_tmp64;\n";
        out << "    ld.global.nc.u64 %kg_scan_b, [%kg_scan_p + 0];\n";
        out << "    ld.global.nc.u64 %kg_scan_s, [%kg_scan_p + 8];\n";
        out << "    ld.global.nc.u64 %kg_tmp64, [%kg_scan_p + 16];\n";
        out << "    max.u64 %kg_scan_s, %kg_scan_s, %kg_tmp64;\n";
        out << "    sub.u64 %kg_off, %kg_addr, %kg_scan_b;\n";
        out << "    setp.ge.u64 %kg_p, %kg_off, %kg_scan_s;\n";
        out << "    @%kg_p bra " << slow_lbl << ";\n";

        // 3. Compute required byte span in %kg_tmp64 with 64-bit overflow & s32-wrap checks
        constexpr uint64_t KG_MAX_S32_INDEX_ELEMS = 2147483647ULL;
        if (c.span_kind == CanonicalSpanKind::ConstSpan) {
            out << "    mov.u64 %kg_tmp64, " << c.extra_bytes << ";\n";
        } else if (c.span_kind == CanonicalSpanKind::Grid1D) {
            const char* gr = (c.grid_axis == 0) ? "%nctaid.x" : ((c.grid_axis == 1) ? "%nctaid.y" : "%nctaid.z");
            out << "    mov.u32 %kg_tmp32, " << gr << ";\n";
            out << "    setp.eq.u32 %kg_p, %kg_tmp32, 0;\n";
            out << "    @%kg_p bra " << cpfx << "_DONE;\n";
            out << "    sub.u32 %kg_tmp32, %kg_tmp32, 1;\n";
            out << "    cvt.u64.u32 %kg_tmp64, %kg_tmp32;\n";
            if (c.scale_bytes > 1) {
                out << "    mov.u64 %kg_lim, " << c.scale_bytes << ";\n";
                emit_checked_mul_u64_ptx(out, "%kg_tmp64", "%kg_lim", "%kg_rb", slow_lbl);
            }
            if (c.extra_bytes > 0) {
                out << "    mov.u64 %kg_lim, " << c.extra_bytes << ";\n";
                emit_checked_add_u64_ptx(out, "%kg_tmp64", "%kg_lim", "%kg_rb", slow_lbl);
            }
            out << "    setp.gt.u64 %kg_p, %kg_tmp64, " << KG_MAX_S32_INDEX_ELEMS << ";\n";
            out << "    @%kg_p bra " << slow_lbl << ";\n";
        } else if (c.span_kind == CanonicalSpanKind::Grid2D) {
            const char* gr = (c.grid_axis == 0) ? "%nctaid.x" : ((c.grid_axis == 1) ? "%nctaid.y" : "%nctaid.z");
            out << "    mov.u32 %kg_tmp32, " << gr << ";\n";
            out << "    setp.eq.u32 %kg_p, %kg_tmp32, 0;\n";
            out << "    @%kg_p bra " << cpfx << "_DONE;\n";
            out << "    sub.u32 %kg_tmp32, %kg_tmp32, 1;\n";
            out << "    cvt.u64.u32 %kg_tmp64, %kg_tmp32;\n";
            emit_load_param_nonneg_u64_ptx(out, c.param1_name, c.param1_type, "%kg_lim", slow_lbl);
            if (c.align_div > 1) {
                out << "    rem.u64 %kg_scan_s, %kg_lim, " << c.align_div << ";\n";
                out << "    setp.ne.u64 %kg_p, %kg_scan_s, 0;\n";
                out << "    @%kg_p bra " << slow_lbl << ";\n";
            }
            emit_checked_mul_u64_ptx(out, "%kg_tmp64", "%kg_lim", "%kg_rb", slow_lbl);
            emit_load_param_nonneg_u64_ptx(out, c.param2_name, c.param2_type, "%kg_lim", slow_lbl);
            if (c.align_div > 1) {
                out << "    rem.u64 %kg_scan_s, %kg_lim, " << c.align_div << ";\n";
                out << "    setp.ne.u64 %kg_p, %kg_scan_s, 0;\n";
                out << "    @%kg_p bra " << slow_lbl << ";\n";
            }
            emit_checked_add_u64_ptx(out, "%kg_tmp64", "%kg_lim", "%kg_rb", slow_lbl);
            out << "    setp.gt.u64 %kg_p, %kg_tmp64, " << KG_MAX_S32_INDEX_ELEMS << ";\n";
            out << "    @%kg_p bra " << slow_lbl << ";\n";
            if (c.scale_bytes > 1) {
                out << "    mov.u64 %kg_lim, " << c.scale_bytes << ";\n";
                emit_checked_mul_u64_ptx(out, "%kg_tmp64", "%kg_lim", "%kg_rb", slow_lbl);
            }
            if (c.extra_bytes > 0) {
                out << "    mov.u64 %kg_lim, " << c.extra_bytes << ";\n";
                emit_checked_add_u64_ptx(out, "%kg_tmp64", "%kg_lim", "%kg_rb", slow_lbl);
            }
            if (c.uses_32bit_byte_offset) {
                out << "    setp.gt.u64 %kg_p, %kg_tmp64, " << KG_MAX_S32_INDEX_ELEMS << ";\n";
                out << "    @%kg_p bra " << slow_lbl << ";\n";
            }
        } else if (c.span_kind == CanonicalSpanKind::StridedRect2D) {
            emit_load_param_nonneg_u64_ptx(out, c.param1_name, c.param1_type, "%kg_tmp64", slow_lbl);
            emit_load_param_nonneg_u64_ptx(out, c.param2_name, c.param2_type, "%kg_lim", slow_lbl);
            if (c.align_div > 1) {
                out << "    rem.u64 %kg_scan_s, %kg_lim, " << c.align_div << ";\n";
                out << "    setp.ne.u64 %kg_p, %kg_scan_s, 0;\n";
                out << "    @%kg_p bra " << slow_lbl << ";\n";
            }
            emit_load_param_nonneg_u64_ptx(out, c.stride_param_name, c.stride_param_type, "%kg_scan_b", slow_lbl);
            if (c.align_div > 1) {
                out << "    rem.u64 %kg_scan_s, %kg_scan_b, " << c.align_div << ";\n";
                out << "    setp.ne.u64 %kg_p, %kg_scan_s, 0;\n";
                out << "    @%kg_p bra " << slow_lbl << ";\n";
            }
            out << "    setp.eq.u64 %kg_p, %kg_tmp64, 0;\n";
            out << "    setp.eq.u64 %kg_p2, %kg_lim, 0;\n";
            out << "    or.pred %kg_p, %kg_p, %kg_p2;\n";
            out << "    @%kg_p bra " << cpfx << "_DONE;\n";
            out << "    sub.u64 %kg_tmp64, %kg_tmp64, 1;\n";
            emit_checked_mul_u64_ptx(out, "%kg_tmp64", "%kg_scan_b", "%kg_rb", slow_lbl);
            emit_checked_add_u64_ptx(out, "%kg_tmp64", "%kg_lim", "%kg_rb", slow_lbl);
            out << "    setp.gt.u64 %kg_p, %kg_tmp64, " << KG_MAX_S32_INDEX_ELEMS << ";\n";
            out << "    @%kg_p bra " << slow_lbl << ";\n";
            if (c.scale_bytes > 1) {
                out << "    mov.u64 %kg_lim, " << c.scale_bytes << ";\n";
                emit_checked_mul_u64_ptx(out, "%kg_tmp64", "%kg_lim", "%kg_rb", slow_lbl);
            }
            if (c.extra_bytes > 0) {
                out << "    mov.u64 %kg_lim, " << c.extra_bytes << ";\n";
                emit_checked_add_u64_ptx(out, "%kg_tmp64", "%kg_lim", "%kg_rb", slow_lbl);
            }
            if (c.uses_32bit_byte_offset) {
                out << "    setp.gt.u64 %kg_p, %kg_tmp64, " << KG_MAX_S32_INDEX_ELEMS << ";\n";
                out << "    @%kg_p bra " << slow_lbl << ";\n";
            }
        } else if (c.span_kind == CanonicalSpanKind::ProdND) {
            if (c.prod_count <= 0) {
                out << "    bra " << slow_lbl << ";\n";
            } else {
                for (int i = 0; i < c.le_count && i < 2; ++i) {
                    emit_load_factor_ptx(out, c.le_lhs_factors[i], c.le_lhs_names[i], c.le_lhs_types[i], "%kg_tmp64", slow_lbl);
                    emit_load_param_nonneg_u64_ptx(out, c.le_rhs_names[i], c.le_rhs_types[i], "%kg_lim", slow_lbl);
                    out << "    setp.gt.u64 %kg_p, %kg_tmp64, %kg_lim;\n";
                    out << "    @%kg_p bra " << slow_lbl << ";\n";
                }
                if (c.div_check_param >= 0 && c.div_check_const > 1) {
                    emit_load_param_nonneg_u64_ptx(out, c.div_check_name, c.div_check_type, "%kg_lim", slow_lbl);
                    out << "    rem.u64 %kg_scan_s, %kg_lim, " << c.div_check_const << ";\n";
                    out << "    setp.ne.u64 %kg_p, %kg_scan_s, 0;\n";
                    out << "    @%kg_p bra " << slow_lbl << ";\n";
                }
                out << "    mov.u64 %kg_tmp64, 1;\n";
                out << "    mov.u64 %kg_scan_b, 1;\n";
                for (int fi = 0; fi < c.prod_count && fi < KG_MAX_PROD_FACTORS; ++fi) {
                    emit_load_factor_ptx(out, c.prod_factors[fi], c.prod_param_names[fi],
                                         c.prod_param_types[fi], "%kg_lim", slow_lbl);
                    if (fi == c.prod_count - 1 && c.align_div > 1) {
                        out << "    rem.u64 %kg_scan_s, %kg_lim, " << c.align_div << ";\n";
                        out << "    setp.ne.u64 %kg_p, %kg_scan_s, 0;\n";
                        out << "    @%kg_p bra " << slow_lbl << ";\n";
                    }
                    out << "    setp.gt.u64 %kg_p, %kg_lim, " << KG_MAX_S32_INDEX_ELEMS << ";\n";
                    out << "    @%kg_p bra " << slow_lbl << ";\n";
                    out << "    setp.eq.u64 %kg_p2, %kg_lim, 0;\n";
                    out << "    @%kg_p2 mov.u64 %kg_scan_b, 0;\n";
                    out << "    selp.u64 %kg_lim, 1, %kg_lim, %kg_p2;\n";
                    emit_checked_mul_u64_ptx(out, "%kg_tmp64", "%kg_lim", "%kg_rb", slow_lbl);
                    out << "    setp.gt.u64 %kg_p, %kg_tmp64, " << KG_MAX_S32_INDEX_ELEMS << ";\n";
                    out << "    @%kg_p bra " << slow_lbl << ";\n";
                }
                out << "    setp.eq.u64 %kg_p, %kg_scan_b, 0;\n";
                out << "    @%kg_p bra " << cpfx << "_DONE;\n";
                if (c.scale_bytes > 1) {
                    out << "    mov.u64 %kg_lim, " << c.scale_bytes << ";\n";
                    emit_checked_mul_u64_ptx(out, "%kg_tmp64", "%kg_lim", "%kg_rb", slow_lbl);
                }
                if (c.extra_bytes > 0) {
                    out << "    mov.u64 %kg_lim, " << c.extra_bytes << ";\n";
                    emit_checked_add_u64_ptx(out, "%kg_tmp64", "%kg_lim", "%kg_rb", slow_lbl);
                }
                if (c.uses_32bit_byte_offset) {
                    out << "    setp.gt.u64 %kg_p, %kg_tmp64, " << KG_MAX_S32_INDEX_ELEMS << ";\n";
                    out << "    @%kg_p bra " << slow_lbl << ";\n";
                }
            }
        } else if (c.span_kind == CanonicalSpanKind::GridBlock2D) {
            emit_load_param_nonneg_u64_ptx(out, c.stride_param_name, c.stride_param_type, "%kg_scan_b", slow_lbl);
            out << "    setp.gt.u64 %kg_p, %kg_scan_b, " << KG_MAX_S32_INDEX_ELEMS << ";\n";
            out << "    @%kg_p bra " << slow_lbl << ";\n";
            auto emit_gb_max_ptx = [&](const int64_t cc[3], const int64_t tc[3], int64_t c0, const char* dst_r) {
                const char* grs[3] = {"%nctaid.x", "%nctaid.y", "%nctaid.z"};
                const char* brs[3] = {"%ntid.x", "%ntid.y", "%ntid.z"};
                out << "    mov.u64 " << dst_r << ", " << std::max<int64_t>(0, c0) << ";\n";
                for (int a = 0; a < 3; ++a) {
                    if (cc[a] > 0) {
                        out << "    mov.u32 %kg_tmp32, " << grs[a] << ";\n";
                        out << "    sub.u32 %kg_tmp32, %kg_tmp32, 1;\n";
                        out << "    cvt.u64.u32 %kg_lim, %kg_tmp32;\n";
                        if (cc[a] > 1) {
                            out << "    mul.hi.u64 %kg_rb, %kg_lim, " << cc[a] << ";\n";
                            out << "    setp.ne.u64 %kg_p, %kg_rb, 0;\n";
                            out << "    @%kg_p bra " << slow_lbl << ";\n";
                            out << "    mul.lo.u64 %kg_lim, %kg_lim, " << cc[a] << ";\n";
                        }
                        emit_checked_add_u64_ptx(out, dst_r, "%kg_lim", "%kg_rb", slow_lbl);
                    }
                    if (tc[a] > 0) {
                        out << "    mov.u32 %kg_tmp32, " << brs[a] << ";\n";
                        out << "    sub.u32 %kg_tmp32, %kg_tmp32, 1;\n";
                        out << "    cvt.u64.u32 %kg_lim, %kg_tmp32;\n";
                        if (tc[a] > 1) {
                            out << "    mul.hi.u64 %kg_rb, %kg_lim, " << tc[a] << ";\n";
                            out << "    setp.ne.u64 %kg_p, %kg_rb, 0;\n";
                            out << "    @%kg_p bra " << slow_lbl << ";\n";
                            out << "    mul.lo.u64 %kg_lim, %kg_lim, " << tc[a] << ";\n";
                        }
                        emit_checked_add_u64_ptx(out, dst_r, "%kg_lim", "%kg_rb", slow_lbl);
                    }
                }
                out << "    setp.gt.u64 %kg_p, " << dst_r << ", " << KG_MAX_S32_INDEX_ELEMS << ";\n";
                out << "    @%kg_p bra " << slow_lbl << ";\n";
            };
            emit_gb_max_ptx(c.gb_row_ctaid, c.gb_row_tid, c.gb_row_const, "%kg_tmp64");
            emit_gb_max_ptx(c.gb_col_ctaid, c.gb_col_tid, c.gb_col_const, "%kg_scan_s");
            if (c.param1_index >= 0 && c.gb_loop_step > 0) {
                emit_load_param_nonneg_u64_ptx(out, c.param1_name, c.param1_type, "%kg_lim", slow_lbl);
                out << "    setp.eq.u64 %kg_p, %kg_lim, 0;\n";
                out << "    @%kg_p bra " << cpfx << "_DONE;\n";
                out << "    sub.u64 %kg_lim, %kg_lim, 1;\n";
                if (c.gb_loop_step > 1) {
                    out << "    div.u64 %kg_lim, %kg_lim, " << c.gb_loop_step << ";\n";
                    out << "    mul.lo.u64 %kg_lim, %kg_lim, " << c.gb_loop_step << ";\n";
                }
                if (c.gb_step_advances_row) {
                    emit_checked_add_u64_ptx(out, "%kg_tmp64", "%kg_lim", "%kg_rb", slow_lbl);
                    out << "    setp.gt.u64 %kg_p, %kg_tmp64, " << KG_MAX_S32_INDEX_ELEMS << ";\n";
                    out << "    @%kg_p bra " << slow_lbl << ";\n";
                } else {
                    emit_checked_add_u64_ptx(out, "%kg_scan_s", "%kg_lim", "%kg_rb", slow_lbl);
                    out << "    setp.gt.u64 %kg_p, %kg_scan_s, " << KG_MAX_S32_INDEX_ELEMS << ";\n";
                    out << "    @%kg_p bra " << slow_lbl << ";\n";
                }
            }
            emit_checked_mul_u64_ptx(out, "%kg_tmp64", "%kg_scan_b", "%kg_rb", slow_lbl);
            emit_checked_add_u64_ptx(out, "%kg_tmp64", "%kg_scan_s", "%kg_rb", slow_lbl);
            out << "    setp.gt.u64 %kg_p, %kg_tmp64, " << KG_MAX_S32_INDEX_ELEMS << ";\n";
            out << "    @%kg_p bra " << slow_lbl << ";\n";
            if (c.scale_bytes > 1) {
                out << "    mov.u64 %kg_lim, " << c.scale_bytes << ";\n";
                emit_checked_mul_u64_ptx(out, "%kg_tmp64", "%kg_lim", "%kg_rb", slow_lbl);
            }
            if (c.extra_bytes > 0) {
                out << "    mov.u64 %kg_lim, " << c.extra_bytes << ";\n";
                emit_checked_add_u64_ptx(out, "%kg_tmp64", "%kg_lim", "%kg_rb", slow_lbl);
            }
            if (c.uses_32bit_byte_offset) {
                out << "    setp.gt.u64 %kg_p, %kg_tmp64, " << KG_MAX_S32_INDEX_ELEMS << ";\n";
                out << "    @%kg_p bra " << slow_lbl << ";\n";
            }
        } else {
            emit_load_param_nonneg_u64_ptx(out, c.param1_name, c.param1_type, "%kg_tmp64", slow_lbl);
            if (c.require_positive) {
                out << "    setp.eq.u64 %kg_p, %kg_tmp64, 0;\n";
                out << "    @%kg_p bra " << slow_lbl << ";\n";
            }
            if (c.span_kind != CanonicalSpanKind::Rect2D && c.align_div > 1) {
                out << "    rem.u64 %kg_lim, %kg_tmp64, " << c.align_div << ";\n";
                out << "    setp.ne.u64 %kg_p, %kg_lim, 0;\n";
                out << "    @%kg_p bra " << slow_lbl << ";\n";
            }
            if (c.align_param_index >= 0) {
                emit_load_param_nonneg_u64_ptx(out, c.align_param_name, c.align_param_type, "%kg_lim", slow_lbl);
                out << "    setp.eq.u64 %kg_p, %kg_lim, 0;\n";
                out << "    @%kg_p bra " << slow_lbl << ";\n";
                out << "    rem.u64 %kg_scan_s, %kg_tmp64, %kg_lim;\n";
                out << "    setp.ne.u64 %kg_p, %kg_scan_s, 0;\n";
                out << "    @%kg_p bra " << slow_lbl << ";\n";
            }
            if (c.span_kind == CanonicalSpanKind::Rect2D) {
                emit_load_param_nonneg_u64_ptx(out, c.param2_name, c.param2_type, "%kg_lim", slow_lbl);
                if (c.align_div > 1) {
                    out << "    rem.u64 %kg_scan_s, %kg_lim, " << c.align_div << ";\n";
                    out << "    setp.ne.u64 %kg_p, %kg_scan_s, 0;\n";
                    out << "    @%kg_p bra " << slow_lbl << ";\n";
                }
                emit_checked_mul_u64_ptx(out, "%kg_tmp64", "%kg_lim", "%kg_rb", slow_lbl);
                out << "    setp.gt.u64 %kg_p, %kg_tmp64, " << KG_MAX_S32_INDEX_ELEMS << ";\n";
                out << "    @%kg_p bra " << slow_lbl << ";\n";
            } else if (c.param1_type != ".u64" && c.param1_type != ".s64" && c.param1_type != ".b64") {
                out << "    setp.gt.u64 %kg_p, %kg_tmp64, " << KG_MAX_S32_INDEX_ELEMS << ";\n";
                out << "    @%kg_p bra " << slow_lbl << ";\n";
            }
            if (c.scale_bytes > 1) {
                out << "    mov.u64 %kg_lim, " << c.scale_bytes << ";\n";
                emit_checked_mul_u64_ptx(out, "%kg_tmp64", "%kg_lim", "%kg_rb", slow_lbl);
            }
            if (c.extra_bytes > 0) {
                out << "    mov.u64 %kg_lim, " << c.extra_bytes << ";\n";
                emit_checked_add_u64_ptx(out, "%kg_tmp64", "%kg_lim", "%kg_rb", slow_lbl);
            }
            if (c.uses_32bit_byte_offset) {
                out << "    setp.gt.u64 %kg_p, %kg_tmp64, " << KG_MAX_S32_INDEX_ELEMS << ";\n";
                out << "    @%kg_p bra " << slow_lbl << ";\n";
            }
        }

        // 4. Verify slice_off + needed <= read_size / write_size without wrap
        out << "    add.u64 %kg_lim, %kg_off, %kg_tmp64;\n";
        out << "    setp.lt.u64 %kg_p, %kg_lim, %kg_off;\n";
        out << "    @%kg_p bra " << slow_lbl << ";\n";
        if (c.is_read) {
            out << "    ld.global.nc.u64 %kg_scan_s, [%kg_scan_p + 8];\n";
            out << "    setp.gt.u64 %kg_p, %kg_lim, %kg_scan_s;\n";
            out << "    @%kg_p bra " << slow_lbl << ";\n";
        }
        if (c.is_write) {
            out << "    ld.global.nc.u64 %kg_scan_s, [%kg_scan_p + 16];\n";
            out << "    setp.gt.u64 %kg_p, %kg_lim, %kg_scan_s;\n";
            out << "    @%kg_p bra " << slow_lbl << ";\n";
        }
        out << cpfx << "_DONE:\n";
    }
    out << fast_go_lbl << ":\n";
}

// ============================================================================
// RewrittenEntryPlan Implementation
// ============================================================================
RewrittenEntryPlan::RewrittenEntryPlan(std::string entry_name,
                                       std::string checked_entry_name,
                                       std::vector<ParamAbiDesc> params,
                                       std::shared_ptr<const CanonicalPreconditionSet> preconds,
                                       bool fast_entry_uses_ctx,
                                       std::string watchdog_entry_name,
                                       uint32_t entry_static_smem_bytes)
    : entry_name_(std::move(entry_name)),
      checked_entry_name_(std::move(checked_entry_name)),
      watchdog_entry_name_(std::move(watchdog_entry_name)),
      params_(std::move(params)),
      preconds_(std::move(preconds)),
      fast_entry_uses_ctx_(fast_entry_uses_ctx),
      entry_static_smem_bytes_(entry_static_smem_bytes) {}

size_t RewrittenEntryPlan::precondition_count() const {
    return preconds_ ? preconds_->checks.size() : 0;
}

std::vector<uint64_t> RewrittenEntryPlan::decode_cudart_args(void* const* kernel_params) const {
    std::vector<uint64_t> out(params_.size(), 0ULL);
    if (!kernel_params) return out;
    for (size_t i = 0; i < params_.size(); ++i) {
        const void* slot = kernel_params[i];
        if (!slot) continue;
        switch (params_[i].kind) {
            case ParamScalarKind::U8: {
                uint8_t v = 0;
                std::memcpy(&v, slot, 1);
                out[i] = v;
                break;
            }
            case ParamScalarKind::S8: {
                int8_t v = 0;
                std::memcpy(&v, slot, 1);
                out[i] = static_cast<uint64_t>(static_cast<int64_t>(v));
                break;
            }
            case ParamScalarKind::U16:
            case ParamScalarKind::F16: {
                uint16_t v = 0;
                std::memcpy(&v, slot, 2);
                out[i] = v;
                break;
            }
            case ParamScalarKind::S16: {
                int16_t v = 0;
                std::memcpy(&v, slot, 2);
                out[i] = static_cast<uint64_t>(static_cast<int64_t>(v));
                break;
            }
            case ParamScalarKind::U32:
            case ParamScalarKind::S32:
            case ParamScalarKind::F32: {
                uint32_t v = 0;
                std::memcpy(&v, slot, 4);
                out[i] = v;
                break;
            }
            case ParamScalarKind::U64:
            case ParamScalarKind::S64:
            case ParamScalarKind::F64: {
                uint64_t v = 0;
                std::memcpy(&v, slot, 8);
                out[i] = v;
                break;
            }
            case ParamScalarKind::ByteArray:
                out[i] = 0ULL;
                break;
        }
    }
    return out;
}

void RewrittenEntryPlan::prepare_launch_fast(const std::vector<KGRegionDesc>& sorted_regions,
                                             uint64_t ref_base,
                                             uint64_t ref_end,
                                             const std::vector<uint64_t>& raw_param_bits,
                                             const LaunchDims& dims,
                                             const LaunchPolicy& policy,
                                             KernelGuardCtx& out_ctx,
                                             bool& out_precond_ok,
                                             bool& out_used_checked_clone,
                                             bool* out_used_watchdog_clone,
                                             bool skip_ctx_if_fast_unused) const {
    auto assemble_ctx = [&]() {
        uint64_t param_ptrs_stack[KG_MAX_PARAMS];
        const size_t n_bound = std::min<size_t>(std::min(params_.size(), raw_param_bits.size()), KG_MAX_PARAMS);
        for (size_t i = 0; i < n_bound; ++i) {
            param_ptrs_stack[i] = params_[i].is_pointer ? raw_param_bits[i] : 0ULL;
        }
        assemble_guard_ctx_from_sorted(
            out_ctx, sorted_regions, ref_base, ref_end, policy, dims.shared_mem_bytes,
            n_bound > 0 ? param_ptrs_stack : nullptr, n_bound);
        out_ctx.entry_static_smem_bytes = entry_static_smem_bytes_;
    };

    const bool defer_ctx = (skip_ctx_if_fast_unused && !fast_entry_uses_ctx_);
    if (!defer_ctx) {
        assemble_ctx();
    }

    bool mem_ok = true;
    bool loop_ok = true;
    if (preconds_ && !preconds_->checks.empty()) {
        if (raw_param_bits.empty() && !params_.empty()) {
            mem_ok = false;
            loop_ok = false;
        } else {
            evaluate_canonical_preconditions_split_host(
                *preconds_, defer_ctx ? nullptr : &out_ctx,
                sorted_regions, raw_param_bits, dims, mem_ok, loop_ok);
        }
    }

    const bool ok = (mem_ok && loop_ok);
    const bool use_wd = (mem_ok && !loop_ok && has_watchdog_clone());
    if (defer_ctx && !ok) {
        assemble_ctx();
    }

    out_precond_ok = ok;
    if (!defer_ctx || !ok) {
        out_ctx.host_precond_ok = ok ? 1u : 0u;
    }
    out_used_checked_clone = (!ok && has_checked_clone());
    if (out_used_watchdog_clone != nullptr) {
        *out_used_watchdog_clone = use_wd;
    }
}

PreparedLaunch RewrittenEntryPlan::prepare_launch(const RegionSnapshot& snapshot,
                                                  const std::vector<uint64_t>& raw_param_bits,
                                                  const LaunchDims& dims,
                                                  const LaunchPolicy& policy) const {
    PreparedLaunch prep;
    uint64_t rbase = 0, rend = 0;
    prep.sorted_regions = build_sorted_region_table(snapshot, &rbase, &rend);
    bool ok = true;
    bool used_chk = false;
    bool used_wd = false;
    prepare_launch_fast(
        prep.sorted_regions, rbase, rend, raw_param_bits, dims, policy,
        prep.host_ctx, ok, used_chk, &used_wd, /*skip_ctx_if_fast_unused=*/false);
    prep.preconditions_satisfied = ok;
    prep.used_checked_clone = used_chk;
    prep.used_watchdog_clone = used_wd;
    prep.target_entry = used_wd ? watchdog_entry_name_ : (used_chk ? checked_entry_name_ : entry_name_);
    return prep;
}

PreparedLaunch RewrittenEntryPlan::prepare_launch_from_cudart(const RegionSnapshot& snapshot,
                                                              void* const* kernel_params,
                                                              const LaunchDims& dims,
                                                              const LaunchPolicy& policy) const {
    if (!kernel_params && !params_.empty()) {
        return prepare_launch(snapshot, {}, dims, policy);
    }
    return prepare_launch(snapshot, decode_cudart_args(kernel_params), dims, policy);
}

} // namespace kernelguard
