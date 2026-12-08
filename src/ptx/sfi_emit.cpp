#include "codegen_internal.hpp"

#include <algorithm>
#include <cctype>
#include <climits>

namespace kernelguard {

std::string zero_init_instruction_for_reg(const std::string& reg,
                                          const PtxFunction& fn,
                                          const std::vector<std::string>& op_mods) {
    std::string rtype = fn.reg_type_of(reg);
    if (rtype.find("64") != std::string::npos) return "mov.b64 " + reg + ", 0;";
    if (rtype.find("16") != std::string::npos) return "mov.b16 " + reg + ", 0;";
    if (rtype.find("32") != std::string::npos) return "mov.b32 " + reg + ", 0;";
    if (rtype.find("pred") != std::string::npos) return "setp.eq.u32 " + reg + ", 0, 1;";

    for (const auto& m : op_mods) {
        if (m == "u64" || m == "s64" || m == "b64" || m == "f64") return "mov.b64 " + reg + ", 0;";
        if (m == "u16" || m == "s16" || m == "b16" || m == "f16" || m == "bf16") return "mov.b16 " + reg + ", 0;";
    }
    return "mov.b32 " + reg + ", 0;";
}

bool is_reg_64bit(const std::string& reg, const PtxFunction& fn) {
    std::string rtype = fn.reg_type_of(reg);
    if (!rtype.empty()) return rtype.find("64") != std::string::npos;
    size_t pos = reg.size();
    while (pos > 0 && std::isdigit(static_cast<unsigned char>(reg[pos - 1]))) --pos;
    std::string prefix = reg.substr(0, pos);
    return (prefix == "%rd" || prefix == "%rl");
}

// Scan UPWARD from barrier id 1 so ptxas allocates minimal hardware barriers per CTA
// (scanning downward from 15 forces 16 barriers/CTA -> floor(64/16) = 4 CTAs/SM occupancy cliff!).
int pick_free_barrier_id(const PtxFunction& fn, std::unordered_set<int>& reserved) {
    for (int id = 1; id <= 15; ++id) {
        if (!fn.used_barrier_ids.count(id) && !reserved.count(id)) {
            reserved.insert(id);
            return id;
        }
    }
    if (!fn.used_barrier_ids.count(0) && !reserved.count(0)) {
        reserved.insert(0);
        return 0;
    }
    return -1;
}

std::string format_stmt_with_label_suffix(const PtxStmt& st,
                                          const std::unordered_set<std::string>& fn_labels,
                                          const std::string& suffix) {
    if (suffix.empty()) return st.raw_line;
    if (st.kind == PtxStmtKind::Label) {
        return st.label_name + suffix + ":";
    }
    if (st.kind == PtxStmtKind::Instruction && st.is_branch && fn_labels.count(st.branch_target)) {
        std::string res = st.raw_line;
        size_t pos = res.rfind(st.branch_target);
        if (pos != std::string::npos) {
            res.insert(pos + st.branch_target.size(), suffix);
        }
        return res;
    }
    return st.raw_line;
}

std::string replace_first_mem_bracket(const std::string& bare_inst, const std::string& new_addr_reg) {
    size_t lb = bare_inst.find('[');
    size_t rb = (lb != std::string::npos) ? bare_inst.find(']', lb + 1) : std::string::npos;
    if (lb == std::string::npos || rb == std::string::npos) return bare_inst;
    return bare_inst.substr(0, lb + 1) + new_addr_reg + bare_inst.substr(rb);
}

int parse_sm_version(const std::string& target_arch) {
    size_t pos = target_arch.find("sm_");
    if (pos == std::string::npos) pos = target_arch.find("compute_");
    if (pos == std::string::npos) return 0;
    while (pos < target_arch.size() && !std::isdigit(static_cast<unsigned char>(target_arch[pos]))) ++pos;
    int val = 0;
    while (pos < target_arch.size() && std::isdigit(static_cast<unsigned char>(target_arch[pos]))) {
        val = val * 10 + (target_arch[pos] - '0');
        ++pos;
    }
    return val;
}

std::string append_args_to_call_bare(const std::string& bare_inst,
                                     const std::string& call_target,
                                     const std::string& extra_args_csv) {
    if (extra_args_csv.empty()) return bare_inst;
    auto is_ident_ch = [](char c) {
        unsigned char uc = static_cast<unsigned char>(c);
        return std::isalnum(uc) || c == '_' || c == '$' || c == '%';
    };
    // Skip opcode and optional leading `(ret_params),` tuple so call_target never matches a return param name.
    size_t search_from = 0;
    while (search_from < bare_inst.size() && !std::isspace(static_cast<unsigned char>(bare_inst[search_from]))) {
        ++search_from;
    }
    while (search_from < bare_inst.size() && std::isspace(static_cast<unsigned char>(bare_inst[search_from]))) {
        ++search_from;
    }
    if (search_from < bare_inst.size() && bare_inst[search_from] == '(') {
        size_t close_ret = bare_inst.find(')', search_from + 1);
        if (close_ret != std::string::npos) search_from = close_ret + 1;
    }
    size_t tpos = std::string::npos;
    for (size_t pos = bare_inst.find(call_target, search_from);
         pos != std::string::npos;
         pos = bare_inst.find(call_target, pos + 1)) {
        const bool left_ok = (pos == 0 || !is_ident_ch(bare_inst[pos - 1]));
        const size_t end_p = pos + call_target.size();
        const bool right_ok = (end_p >= bare_inst.size() || !is_ident_ch(bare_inst[end_p]));
        if (left_ok && right_ok) {
            tpos = pos;
            break;
        }
    }
    if (tpos == std::string::npos) tpos = bare_inst.find(call_target);
    if (tpos == std::string::npos) return bare_inst;
    size_t lp = bare_inst.find('(', tpos + call_target.size());
    size_t rp = (lp != std::string::npos) ? bare_inst.rfind(')') : std::string::npos;
    if (lp != std::string::npos && rp != std::string::npos && rp > lp) {
        std::string inner = trim_ws(bare_inst.substr(lp + 1, rp - lp - 1));
        std::string repl = inner.empty() ? extra_args_csv : (inner + ", " + extra_args_csv);
        return bare_inst.substr(0, lp + 1) + repl + bare_inst.substr(rp);
    }
    size_t semi = bare_inst.rfind(';');
    if (semi != std::string::npos) {
        return bare_inst.substr(0, semi) + ", (" + extra_args_csv + ");";
    }
    return bare_inst;
}

void emit_zero_return_params(std::ostream& out, const PtxFunction& fn, bool has_kg_regs) {
    if (fn.is_entry || fn.return_params.empty()) return;
    bool zeroed_tmp32 = false;
    bool zeroed_tmp64 = false;
    auto ensure_z32 = [&]() {
        if (!zeroed_tmp32) {
            out << "    mov.u32 %kg_tmp32, 0;\n";
            zeroed_tmp32 = true;
        }
    };
    auto ensure_z64 = [&]() {
        if (!zeroed_tmp64) {
            out << "    mov.u64 %kg_tmp64, 0;\n";
            zeroed_tmp64 = true;
        }
    };
    for (const auto& rp : fn.return_params) {
        if (rp.name.empty()) continue;
        if (rp.is_reg_param) {
            if (rp.type == ".pred") {
                out << "    setp.eq.u32 " << rp.name << ", 0, 1;\n";
            } else if (rp.type.find("64") != std::string::npos) {
                out << "    mov.b64 " << rp.name << ", 0;\n";
            } else if (rp.type.find("16") != std::string::npos) {
                out << "    mov.b16 " << rp.name << ", 0;\n";
            } else {
                out << "    mov.b32 " << rp.name << ", 0;\n";
            }
            continue;
        }
        if (!has_kg_regs) continue;
        if (rp.array_bytes > 0) {
            uint32_t off = 0;
            const uint32_t al = std::max<uint32_t>(1u, rp.align);
            while (off < rp.array_bytes) {
                if (al >= 8u && (off % 8u == 0u) && (off + 8u <= rp.array_bytes)) {
                    ensure_z64();
                    out << "    st.param.b64 [" << rp.name << " + " << off << "], %kg_tmp64;\n";
                    off += 8u;
                } else if (al >= 4u && (off % 4u == 0u) && (off + 4u <= rp.array_bytes)) {
                    ensure_z32();
                    out << "    st.param.b32 [" << rp.name << " + " << off << "], %kg_tmp32;\n";
                    off += 4u;
                } else {
                    ensure_z32();
                    out << "    st.param.b8 [" << rp.name << " + " << off << "], %kg_tmp32;\n";
                    off += 1u;
                }
            }
        } else if (rp.type == ".u64" || rp.type == ".s64" || rp.type == ".b64" || rp.type == ".f64") {
            ensure_z64();
            out << "    st.param.b64 [" << rp.name << "], %kg_tmp64;\n";
        } else if (rp.type == ".u16" || rp.type == ".s16" || rp.type == ".b16" ||
                   rp.type == ".f16" || rp.type == ".bf16") {
            ensure_z32();
            out << "    st.param.b16 [" << rp.name << "], %kg_tmp32;\n";
        } else if (rp.type == ".u8" || rp.type == ".s8" || rp.type == ".b8") {
            ensure_z32();
            out << "    st.param.b8 [" << rp.name << "], %kg_tmp32;\n";
        } else {
            ensure_z32();
            out << "    st.param.b32 [" << rp.name << "], %kg_tmp32;\n";
        }
    }
}

std::unordered_map<int, ParamHoistPlan> compute_param_hoist_plans(
    const PtxFunction& fn,
    const FunctionAnalysisResult& ana,
    const RewriteConfig& cfg,
    bool include_fast_body,
    bool include_slow_body) {

    constexpr uint64_t kUnsetW = ~0ULL;
    constexpr uint32_t kUnsetA = ~0u;
    struct Acc {
        bool need_read = false;
        bool need_write = false;
        uint64_t rw = kUnsetW;
        uint64_t ww = kUnsetW;
        uint32_t ra = kUnsetA;
        uint32_t wa = kUnsetA;
    };
    std::unordered_map<int, Acc> accs;

    auto record = [&](int k, bool is_write, uint64_t w, bool is_dyn_w, uint32_t req_al, bool can_fold_al) {
        if (k < 0) return;
        auto& a = accs[k];
        if (is_write) {
            a.need_write = true;
            if (cfg.clamping_only_sfi || is_dyn_w || w == 0) {
                a.ww = 0;
            } else if (a.ww == kUnsetW) {
                a.ww = w;
            } else if (a.ww != w) {
                a.ww = 0;
            }
            if (cfg.clamping_only_sfi || !can_fold_al || req_al <= 1 || (req_al & (req_al - 1)) != 0) {
                a.wa = 0;
            } else if (a.wa == kUnsetA) {
                a.wa = req_al;
            } else if (a.wa != req_al) {
                a.wa = 0;
            }
        } else {
            a.need_read = true;
            if (cfg.clamping_only_sfi || is_dyn_w || w == 0) {
                a.rw = 0;
            } else if (a.rw == kUnsetW) {
                a.rw = w;
            } else if (a.rw != w) {
                a.rw = 0;
            }
            if (cfg.clamping_only_sfi || !can_fold_al || req_al <= 1 || (req_al & (req_al - 1)) != 0) {
                a.ra = 0;
            } else if (a.ra == kUnsetA) {
                a.ra = req_al;
            } else if (a.ra != req_al) {
                a.ra = 0;
            }
        }
    };

    auto scan_mode = [&](bool force_dynamic) {
        for (const auto& st : fn.stmts) {
            if (st.kind != PtxStmtKind::Instruction || st.mem.kind == PtxMemKind::None) continue;
            auto mit = ana.mem_plans.find(st.id);
            if (mit == ana.mem_plans.end()) continue;
            const auto& plan = mit->second;
            if (plan.ptr_param_index < 0) continue;

            if (st.mem.kind == PtxMemKind::CpAsync) {
                const bool chk_gl = plan.check_cp_src_global || (force_dynamic && plan.cp_src_sace_precond);
                if (!chk_gl) continue;
                const bool cp_is_w = st.mem.is_cp_s2g;
                const uint32_t cp_gl_align = st.mem.is_cp_bulk ? 16u : st.mem.access_bytes;
                int64_t dummy = 0;
                bool dyn_w = (!st.mem.cp_size_operand.empty() && !parse_ptx_int64(st.mem.cp_size_operand, dummy)) ||
                             (!st.mem.is_cp_bulk && !st.mem.cp_src_size_operand.empty() && !plan.cp_src_size_exact_or_zero);
                bool can_fold = !dyn_w &&
                                (cp_gl_align <= 1 ||
                                 (plan.addr_offset_align_mult >= cp_gl_align &&
                                  (st.mem.cp_src_offset % static_cast<int64_t>(cp_gl_align) == 0)));
                record(plan.ptr_param_index, cp_is_w, st.mem.access_bytes, dyn_w, cp_gl_align, can_fold);
                continue;
            }

            if (plan.space != PtxSpace::Global || (!plan.global_symbol.empty() && plan.global_static_size > 0)) continue;
            MemCheckDecision dec = plan.decision;
            if (force_dynamic && dec == MemCheckDecision::EliminatedStaticAffine) {
                dec = MemCheckDecision::DynamicProvenanceCheck;
            }
            if (dec != MemCheckDecision::DynamicProvenanceCheck) continue;

            const bool is_write = (st.mem.kind == PtxMemKind::Store ||
                                   st.mem.kind == PtxMemKind::Atomic ||
                                   st.mem.kind == PtxMemKind::Reduce);
            auto cgit = ana.coalesced_groups.find(st.id);
            const bool is_cg = (!force_dynamic && !cfg.clamping_only_sfi && cgit != ana.coalesced_groups.end());
            if (is_cg) {
                const auto& grp = cgit->second;
                if (grp.is_strided_chain) {
                    record(plan.ptr_param_index, is_write, 0, true, grp.access_bytes, false);
                } else {
                    int64_t span = grp.max_end_offset - grp.min_offset;
                    uint32_t req_al = static_cast<uint32_t>(std::max<uint64_t>(st.mem.access_bytes, grp.access_bytes));
                    bool can_fold = (req_al <= 1) ||
                                    (plan.addr_offset_align_mult >= req_al &&
                                     (grp.min_offset % static_cast<int64_t>(req_al) == 0));
                    record(plan.ptr_param_index, is_write, static_cast<uint64_t>(std::max<int64_t>(0, span)),
                           span <= 0, req_al, can_fold);
                }
            } else {
                uint32_t req_al = st.mem.access_bytes;
                bool can_fold = (req_al <= 1) ||
                                (plan.addr_offset_align_mult >= req_al &&
                                 (st.mem.const_offset % static_cast<int64_t>(req_al) == 0));
                record(plan.ptr_param_index, is_write, st.mem.access_bytes, false, req_al, can_fold);
            }
        }
    };

    if (include_fast_body) scan_mode(false);
    if (include_slow_body) scan_mode(true);

    std::unordered_map<int, ParamHoistPlan> out;
    for (const auto& kv : accs) {
        ParamHoistPlan hp;
        hp.need_read = kv.second.need_read;
        hp.need_write = kv.second.need_write;
        hp.common_read_w = (kv.second.rw == kUnsetW) ? 0ULL : kv.second.rw;
        hp.common_write_w = (kv.second.ww == kUnsetW) ? 0ULL : kv.second.ww;
        hp.folded_read_align = (kv.second.ra == kUnsetA) ? 0u : kv.second.ra;
        hp.folded_write_align = (kv.second.wa == kUnsetA) ? 0u : kv.second.wa;
        out[kv.first] = hp;
    }
    return out;
}

void emit_ptr_param_hoist_block(std::ostream& out,
                                std::ostream& cold,
                                const PtrHoistEmitSpec& spec) {
    if (spec.ptr_indices.empty()) return;
    for (int k : spec.ptr_indices) {
        if (k < 0 || k >= static_cast<int>(spec.fn.params.size())) continue;
        auto hpit = spec.hoist_plans.find(k);
        ParamHoistPlan hp = (hpit != spec.hoist_plans.end()) ? hpit->second : ParamHoistPlan{true, true, 0, 0, 0, 0};
        if (!hp.need_read && !hp.need_write) continue;

        const std::string& pname = spec.fn.params[k].name;
        const std::string cold_lbl   = "$KG_F" + std::to_string(spec.fid) + "_" + spec.tag + "_CRES_" + std::to_string(k);
        const std::string bs_lbl     = "$KG_F" + std::to_string(spec.fid) + "_" + spec.tag + "_BS_" + std::to_string(k);
        const std::string bsdone_lbl = "$KG_F" + std::to_string(spec.fid) + "_" + spec.tag + "_BSD_" + std::to_string(k);
        const std::string post_lbl   = "$KG_F" + std::to_string(spec.fid) + "_" + spec.tag + "_POST_" + std::to_string(k);

        out << "    ld.param.u64 %kg_addr, [" << pname << "];\n";
        if (k < static_cast<int>(KG_MAX_PARAMS)) {
            const uint32_t pb_off = ctx_off::PARAM_BOUNDS + 32u * static_cast<uint32_t>(k);
            // Hot path: issue BOTH loads from the same 32B L1 sector in parallel before branch!
            out << "    ld.global.nc.v2.u64 {%kg_tmp64, %kg_base_" << k << "}, [%kg_ctx + " << pb_off << "];\n";
            if (hp.need_read && hp.need_write) {
                out << "    ld.global.nc.v2.u64 {%kg_rsize_" << k << ", %kg_wsize_" << k
                    << "}, [%kg_ctx + " << (pb_off + 16u) << "];\n";
            } else if (hp.need_read) {
                out << "    ld.global.nc.u64 %kg_rsize_" << k << ", [%kg_ctx + " << (pb_off + 16u) << "];\n";
            } else {
                out << "    ld.global.nc.u64 %kg_wsize_" << k << ", [%kg_ctx + " << (pb_off + 24u) << "];\n";
            }
            out << "    setp.ne.u64 %kg_p, %kg_addr, %kg_tmp64;\n";
            out << "    @%kg_p bra " << cold_lbl << ";\n";
        } else {
            out << "    bra " << cold_lbl << ";\n";
        }
        out << post_lbl << ":\n";

        // Pre-subtract (common_w - 1) so every dynamic check collapses to 2 instructions (sub + setp.lt)!
        if (hp.need_read && hp.common_read_w > 1) {
            out << "    setp.ge.u64 %kg_p, %kg_rsize_" << k << ", " << hp.common_read_w << ";\n";
            out << "    sub.u64 %kg_tmp64, %kg_rsize_" << k << ", " << (hp.common_read_w - 1) << ";\n";
            out << "    selp.u64 %kg_rsize_" << k << ", %kg_tmp64, 0, %kg_p;\n";
        }
        if (hp.need_write && hp.common_write_w > 1) {
            out << "    setp.ge.u64 %kg_p, %kg_wsize_" << k << ", " << hp.common_write_w << ";\n";
            out << "    sub.u64 %kg_tmp64, %kg_wsize_" << k << ", " << (hp.common_write_w - 1) << ";\n";
            out << "    selp.u64 %kg_wsize_" << k << ", %kg_tmp64, 0, %kg_p;\n";
        }
        // Fold base-pointer alignment check into prologue when all offset deltas are statically aligned!
        if (hp.need_read && hp.folded_read_align > 1) {
            out << "    and.b64 %kg_tmp64, %kg_addr, " << (hp.folded_read_align - 1) << ";\n";
            out << "    setp.ne.u64 %kg_p, %kg_tmp64, 0;\n";
            out << "    @%kg_p mov.u64 %kg_rsize_" << k << ", 0;\n";
        }
        if (hp.need_write && hp.folded_write_align > 1) {
            out << "    and.b64 %kg_tmp64, %kg_addr, " << (hp.folded_write_align - 1) << ";\n";
            out << "    setp.ne.u64 %kg_p, %kg_tmp64, 0;\n";
            out << "    @%kg_p mov.u64 %kg_wsize_" << k << ", 0;\n";
        }

        // Out-of-line cold binary search fallback (never touches hot I-cache when host populated param_bounds!)
        cold << cold_lbl << ":\n";
        if (!spec.ctx_reload_inst.empty()) cold << spec.ctx_reload_inst;
        cold << "    mov.u64 %kg_base_" << k << ", 0;\n";
        if (hp.need_read)  cold << "    mov.u64 %kg_rsize_" << k << ", 0;\n";
        if (hp.need_write) cold << "    mov.u64 %kg_wsize_" << k << ", 0;\n";
        cold << "    ld.global.nc.u32 %kg_nreg, [%kg_ctx + " << ctx_off::NUM_REGIONS << "];\n";
        cold << "    setp.eq.u32 %kg_p, %kg_nreg, 0;\n";
        cold << "    @%kg_p bra " << post_lbl << ";\n";
        cold << "    ld.global.nc.u64 %kg_scan_p, [%kg_ctx + " << ctx_off::REGIONS_DPTR << "];\n";
        cold << "    mov.u32 %kg_blo, 0;\n";
        cold << "    mov.u32 %kg_bhi, %kg_nreg;\n";
        cold << bs_lbl << ":\n";
        cold << "    setp.ge.u32 %kg_p, %kg_blo, %kg_bhi;\n";
        cold << "    @%kg_p bra " << bsdone_lbl << ";\n";
        cold << "    add.u32 %kg_bmid, %kg_blo, %kg_bhi;\n";
        cold << "    shr.u32 %kg_bmid, %kg_bmid, 1;\n";
        cold << "    cvt.u64.u32 %kg_tmp64, %kg_bmid;\n";
        cold << "    shl.b64 %kg_tmp64, %kg_tmp64, 5;\n";
        cold << "    add.u64 %kg_tmp64, %kg_scan_p, %kg_tmp64;\n";
        cold << "    ld.global.nc.u64 %kg_scan_b, [%kg_tmp64 + 0];\n";
        cold << "    setp.le.u64 %kg_p, %kg_scan_b, %kg_addr;\n";
        cold << "    @%kg_p add.u32 %kg_blo, %kg_bmid, 1;\n";
        cold << "    @!%kg_p mov.u32 %kg_bhi, %kg_bmid;\n";
        cold << "    bra " << bs_lbl << ";\n";
        cold << bsdone_lbl << ":\n";
        cold << "    setp.eq.u32 %kg_p, %kg_blo, 0;\n";
        cold << "    @%kg_p bra " << post_lbl << ";\n";
        cold << "    sub.u32 %kg_i, %kg_blo, 1;\n";
        cold << "    cvt.u64.u32 %kg_tmp64, %kg_i;\n";
        cold << "    shl.b64 %kg_tmp64, %kg_tmp64, 5;\n";
        cold << "    add.u64 %kg_scan_p, %kg_scan_p, %kg_tmp64;\n";
        cold << "    ld.global.nc.u64 %kg_scan_b, [%kg_scan_p + 0];\n";
        cold << "    ld.global.nc.u64 %kg_scan_s, [%kg_scan_p + 8];\n";
        cold << "    ld.global.nc.u64 %kg_tmp64, [%kg_scan_p + 16];\n";
        cold << "    max.u64 %kg_off, %kg_scan_s, %kg_tmp64;\n";
        cold << "    sub.u64 %kg_lim, %kg_addr, %kg_scan_b;\n";
        cold << "    setp.ge.u64 %kg_p, %kg_lim, %kg_off;\n";
        cold << "    @%kg_p bra " << post_lbl << ";\n";
        cold << "    mov.u64 %kg_base_" << k << ", %kg_scan_b;\n";
        if (hp.need_read)  cold << "    mov.u64 %kg_rsize_" << k << ", %kg_scan_s;\n";
        if (hp.need_write) cold << "    mov.u64 %kg_wsize_" << k << ", %kg_tmp64;\n";
        cold << "    bra " << post_lbl << ";\n";
    }
}

void init_emit_context_derived_state(EmitContext& ctx) {
    ctx.pfx = "$KG_F" + std::to_string(ctx.fid) +
              (ctx.force_dynamic_for_sace ? "_S" : (ctx.force_watchdog_only ? "_W" : "_F"));
    ctx.safe_exit = "$KG_F" + std::to_string(ctx.fid) +
                    (ctx.force_dynamic_for_sace ? "_S_EXIT" : (ctx.force_watchdog_only ? "_W_EXIT" : "_SAFE_EXIT"));
    ctx.target_sm = parse_sm_version(ctx.mod.target_arch);

    ctx.kg_smem_total = 0;
    for (const auto& kr : ctx.kg_shared_regions) {
        ctx.kg_smem_total = (ctx.kg_smem_total + 7u) & ~7u;
        ctx.kg_smem_total += kr.byte_size;
    }

    ctx.user_shared_regions.clear();
    {
        std::unordered_set<std::string> seen_sh;
        for (const auto& d : ctx.fn.local_shared_decls) {
            if (seen_sh.insert(d.name).second && (d.is_extern || d.byte_size > 0)) {
                ctx.user_shared_regions.push_back({d.name, d.is_extern, d.byte_size});
            }
        }
        for (const auto& d : ctx.mod.module_shared_decls) {
            if (seen_sh.insert(d.name).second && (d.is_extern || d.byte_size > 0)) {
                ctx.user_shared_regions.push_back({d.name, d.is_extern, d.byte_size});
            }
        }
    }
    // Only enumerate user_shared_regions for .entry (in .func, a caller .entry may pass
    // a pointer to a caller-local .shared variable not visible in .func's scope!).
    ctx.can_enumerate_user_shared =
        ctx.fn.is_entry && !ctx.user_shared_regions.empty() && ctx.user_shared_regions.size() <= 16;

    ctx.all_const_decls.clear();
    for (const auto& d : ctx.mod.module_const_decls) {
        if (!d.is_extern && d.byte_size > 0) ctx.all_const_decls.push_back(d);
    }
    for (const auto& d : ctx.fn.local_const_decls) {
        if (!d.is_extern && d.byte_size > 0) ctx.all_const_decls.push_back(d);
    }

    ctx.latch_to_loop.clear();
    if (ctx.cfg.inject_soft_preemption && !ctx.cfg.clamping_only_sfi) {
        for (size_t li = 0; li < ctx.ana.loops.size(); ++li) {
            if (!ctx.force_dynamic_for_sace && !ctx.force_watchdog_only &&
                ctx.ana.loops[li].has_host_finite_precond) {
                continue;
            }
            ctx.latch_to_loop[ctx.ana.loops[li].latch_branch_stmt] = static_cast<int>(li);
        }
    }

    // NVIDIA ptxas (CUDA 13.0 sm_80) can drop register allocation drastically when per-site
    // atom.global / ld.global.cg fault-recording blocks proliferate in high-vreg MMA kernels
    // (>= 256 virtual regs). For those kernels, cold per-site fault recording uses lock-free
    // per-bit byte stores `st.global.u8 [%kg_ctx + FAULT_FLAGS + bit_idx], 1`.
    ctx.use_atomic_free_fault = (ctx.fn.virtual_reg_count >= 256ULL);
    ctx.bdepth = 0;
    ctx.pending_bb = PendingBbFault{};
}

void emit_set_local_abort_flags(const EmitContext& ctx, std::ostream& os) {
    if (ctx.has_soft_barriers) {
        os << "    st.volatile.shared.u32 [" << ctx.bar_state << " + 4], 1;\n";
    }
    if (ctx.has_soft_wbar) {
        os << "    st.volatile.shared.u32 [" << ctx.wbar_done << " + 128], 1;\n";
    }
}

namespace {

uint32_t fault_bit_index(uint32_t fb) {
    uint32_t idx = 0u;
    while (fb > 1u && idx < 15u) {
        fb >>= 1u;
        ++idx;
    }
    return idx;
}

void emit_load_fallback_smem_limit_u32(EmitContext& ctx) {
    ctx.body << "    ld.global.nc.u32 %kg_slim, [%kg_ctx + " << ctx_off::SMEM_LIMIT << "];\n";
    if (ctx.fn.is_entry) {
        uint32_t extra_smem = ctx.fn_static_smem_total + ctx.kg_smem_total;
        if (extra_smem > 0) {
            ctx.body << "    add.u32 %kg_slim, %kg_slim, " << extra_smem << ";\n";
        }
    } else {
        // W1.4a: read the launched .entry's exact static .shared size from KernelGuardCtx
        // instead of taking the max across all .entry functions in the module.
        ctx.body << "    ld.global.nc.u32 %kg_tmp32, [%kg_ctx + " << ctx_off::ENTRY_STATIC_SMEM_BYTES << "];\n";
        if (ctx.fn_static_smem_total > 0) {
            ctx.body << "    max.u32 %kg_tmp32, %kg_tmp32, " << ctx.fn_static_smem_total << ";\n";
        }
        if (ctx.kg_smem_total > 0) {
            ctx.body << "    add.u32 %kg_tmp32, %kg_tmp32, " << ctx.kg_smem_total << ";\n";
        }
        ctx.body << "    add.u32 %kg_slim, %kg_slim, %kg_tmp32;\n";
    }
}

void emit_cold_fault_impl(const EmitContext& ctx,
                          std::ostream& dst,
                          const std::string& fsite,
                          int site_id,
                          uint32_t fault_bit,
                          bool check_reward_tamper,
                          const std::string& cont_label,
                          bool check_generic_shared,
                          bool use_bbf_regs) {
    const std::string addr_reg = use_bbf_regs ? "%kg_bbf_addr" : "%kg_addr";
    if (ctx.use_atomic_free_fault) {
        const uint32_t base_bidx = fault_bit_index(fault_bit);
        dst << fsite << ":\n";
        if (!ctx.ctx_reload_inst.empty()) dst << ctx.ctx_reload_inst;
        if (check_generic_shared) {
            dst << "    isspacep.shared %kg_p, " << addr_reg << ";\n";
            dst << "    isspacep.local %kg_p2, " << addr_reg << ";\n";
            dst << "    @%kg_p st.global.u8 [%kg_ctx + " << (ctx_off::FAULT_FLAGS + 2u) << "], 1;\n";
            dst << "    @%kg_p2 st.global.u8 [%kg_ctx + " << (ctx_off::FAULT_FLAGS + 9u) << "], 1;\n";
            dst << "    or.pred %kg_p, %kg_p, %kg_p2;\n";
            dst << "    @!%kg_p st.global.u8 [%kg_ctx + " << (ctx_off::FAULT_FLAGS + base_bidx) << "], 1;\n";
        } else {
            dst << "    st.global.u8 [%kg_ctx + " << (ctx_off::FAULT_FLAGS + base_bidx) << "], 1;\n";
        }
        if (check_reward_tamper) {
            dst << "    ld.global.nc.u64 %kg_rb, [%kg_ctx + " << ctx_off::REF_BASE << "];\n";
            dst << "    ld.global.nc.u64 %kg_re, [%kg_ctx + " << ctx_off::REF_END << "];\n";
            dst << "    setp.ge.u64 %kg_p, " << addr_reg << ", %kg_rb;\n";
            dst << "    setp.lt.u64 %kg_p2, " << addr_reg << ", %kg_re;\n";
            dst << "    and.pred %kg_p, %kg_p, %kg_p2;\n";
            dst << "    @%kg_p st.global.u8 [%kg_ctx + " << (ctx_off::FAULT_FLAGS + 6u) << "], 1;\n";
        }
        dst << "    st.global.u32 [%kg_ctx + " << ctx_off::FAULT_COUNT << "], 1;\n";
        dst << "    st.global.u64 [%kg_ctx + " << ctx_off::FIRST_FAULT_ADDR << "], " << addr_reg << ";\n";
        if (use_bbf_regs) {
            dst << "    st.global.u32 [%kg_ctx + " << ctx_off::FIRST_FAULT_PC_ID << "], %kg_bbf_site;\n";
        } else {
            dst << "    st.global.u32 [%kg_ctx + " << ctx_off::FIRST_FAULT_PC_ID << "], " << site_id << ";\n";
        }
        dst << "    st.global.cg.u32 [%kg_ctx + " << ctx_off::ABORT_FLAG << "], 1;\n";
        dst << "    bra " << cont_label << ";\n";
        return;
    }
    dst << fsite << ":\n";
    if (!ctx.ctx_reload_inst.empty()) dst << ctx.ctx_reload_inst;
    dst << "    mov.u32 %kg_fbit, " << fault_bit << ";\n";
    if (check_generic_shared) {
        dst << "    isspacep.shared %kg_p, " << addr_reg << ";\n";
        dst << "    @%kg_p mov.u32 %kg_fbit, " << KG_FAULT_SHARED_OOB << ";\n";
        dst << "    isspacep.local %kg_p, " << addr_reg << ";\n";
        dst << "    @%kg_p mov.u32 %kg_fbit, " << KG_FAULT_LOCAL_OOB << ";\n";
    }
    if (check_reward_tamper) {
        dst << "    ld.global.nc.u64 %kg_rb, [%kg_ctx + " << ctx_off::REF_BASE << "];\n";
        dst << "    ld.global.nc.u64 %kg_re, [%kg_ctx + " << ctx_off::REF_END << "];\n";
        dst << "    setp.ge.u64 %kg_p, " << addr_reg << ", %kg_rb;\n";
        dst << "    setp.lt.u64 %kg_p2, " << addr_reg << ", %kg_re;\n";
        dst << "    and.pred %kg_p, %kg_p, %kg_p2;\n";
        dst << "    @%kg_p or.b32 %kg_fbit, %kg_fbit, " << KG_FAULT_REWARD_TAMPER << ";\n";
    }
    dst << "    ld.global.cg.u32 %kg_tmp32, [%kg_ctx + " << ctx_off::FAULT_COUNT << "];\n";
    dst << "    setp.lt.u32 %kg_p, %kg_tmp32, 4096;\n";
    dst << "    @%kg_p bra " << fsite << "_REC;\n";
    dst << "    ld.global.cg.u32 %kg_tmp32, [%kg_ctx + " << ctx_off::FAULT_BITMAP << "];\n";
    dst << "    and.b32 %kg_tmp32, %kg_tmp32, %kg_fbit;\n";
    dst << "    setp.eq.u32 %kg_p, %kg_tmp32, %kg_fbit;\n";
    dst << "    @%kg_p bra " << cont_label << ";\n";
    dst << fsite << "_REC:\n";
    dst << "    atom.global.or.b32 %kg_tmp32, [%kg_ctx + " << ctx_off::FAULT_BITMAP << "], %kg_fbit;\n";
    dst << "    atom.global.add.u32 %kg_tmp32, [%kg_ctx + " << ctx_off::FAULT_COUNT << "], 1;\n";
    dst << "    setp.eq.u32 %kg_p, %kg_tmp32, 0;\n";
    dst << "    @%kg_p st.global.u64 [%kg_ctx + " << ctx_off::FIRST_FAULT_ADDR << "], " << addr_reg << ";\n";
    if (use_bbf_regs) {
        dst << "    @%kg_p st.global.u32 [%kg_ctx + " << ctx_off::FIRST_FAULT_PC_ID << "], %kg_bbf_site;\n";
    } else {
        dst << "    @%kg_p st.global.u32 [%kg_ctx + " << ctx_off::FIRST_FAULT_PC_ID << "], " << site_id << ";\n";
    }
    dst << "    st.global.cg.u32 [%kg_ctx + " << ctx_off::ABORT_FLAG << "], 1;\n";
    dst << "    bra " << cont_label << ";\n";
}

void prepare_bb_fault_kind(EmitContext& ctx,
                           uint32_t fault_bit,
                           bool check_reward_tamper,
                           bool check_generic_shared) {
    if (ctx.pending_bb.active &&
        (ctx.pending_bb.fault_bit != fault_bit ||
         ctx.pending_bb.check_reward_tamper != check_reward_tamper ||
         ctx.pending_bb.check_generic_shared != check_generic_shared)) {
        flush_bb_fault(ctx);
    }
}

void record_bb_fault(EmitContext& ctx,
                     int site_id,
                     uint32_t fault_bit,
                     bool check_reward_tamper,
                     bool check_generic_shared) {
    if (!ctx.pending_bb.active) {
        ctx.pending_bb.active = true;
        ctx.pending_bb.fault_bit = fault_bit;
        ctx.pending_bb.first_site_id = site_id;
        ctx.pending_bb.check_reward_tamper = check_reward_tamper;
        ctx.pending_bb.check_generic_shared = check_generic_shared;
        ctx.pending_bb.count = 1;
        ctx.body << "    mov.pred %kg_bbf, %kg_p;\n";
        ctx.body << "    mov.u64 %kg_bbf_addr, %kg_addr;\n";
        ctx.body << "    mov.u32 %kg_bbf_site, " << site_id << ";\n";
    } else {
        ctx.pending_bb.count++;
        // Preserve FIRST faulting address & site_id in this BB (branchless)!
        ctx.body << "    not.pred %kg_p2, %kg_bbf;\n";
        ctx.body << "    and.pred %kg_p2, %kg_p2, %kg_p;\n";
        ctx.body << "    selp.u64 %kg_bbf_addr, %kg_addr, %kg_bbf_addr, %kg_p2;\n";
        ctx.body << "    selp.u32 %kg_bbf_site, " << site_id << ", %kg_bbf_site, %kg_p2;\n";
        ctx.body << "    or.pred %kg_bbf, %kg_bbf, %kg_p;\n";
    }
}

void emit_orig_pred_combine(EmitContext& ctx, const PtxStmt& st) {
    if (st.mem.is_warp_collective && st.mem.warp_addr_lane_limit < 32u) {
        // For ldmatrix.x1/.x2 and stmatrix.x1/.x2, only lanes [0..warp_addr_lane_limit-1]
        // supply valid shared addresses; higher lanes are ignored by hardware and must not
        // trigger false-positive faults or poison warp-wide vote.sync.all.pred!
        ctx.body << "    mov.u32 %kg_tmp32, %laneid;\n";
        ctx.body << "    setp.ge.u32 %kg_p2, %kg_tmp32, " << st.mem.warp_addr_lane_limit << ";\n";
        ctx.body << "    or.pred %kg_ok, %kg_ok, %kg_p2;\n";
    }
    if (st.guard_pred.empty()) {
        ctx.body << "    mov.pred %kg_eff, %kg_ok;\n";
        ctx.body << "    not.pred %kg_p, %kg_ok;\n";
    } else {
        if (st.guard_negated) {
            ctx.body << "    not.pred %kg_orig, " << st.guard_pred << ";\n";
        } else {
            ctx.body << "    mov.pred %kg_orig, " << st.guard_pred << ";\n";
        }
        ctx.body << "    and.pred %kg_eff, %kg_orig, %kg_ok;\n";
        ctx.body << "    not.pred %kg_p, %kg_ok;\n";
        ctx.body << "    and.pred %kg_p, %kg_orig, %kg_p;\n";
    }
}

void emit_reject_kg_shared_overlap_u32(EmitContext& ctx,
                                       const std::string& start_reg,
                                       const std::string& end_reg) {
    for (const auto& kr : ctx.kg_shared_regions) {
        ctx.body << "    mov.u32 %kg_sbase, " << kr.name << ";\n";
        ctx.body << "    add.u32 %kg_slim, %kg_sbase, " << kr.byte_size << ";\n";
        ctx.body << "    setp.le.u32 %kg_p2, " << end_reg << ", %kg_sbase;\n";
        ctx.body << "    setp.ge.u32 %kg_p, " << start_reg << ", %kg_slim;\n";
        ctx.body << "    or.pred %kg_p2, %kg_p2, %kg_p;\n";
        ctx.body << "    and.pred %kg_ok, %kg_ok, %kg_p2;\n";
    }
}

void emit_reject_kg_shared_overlap_u64(EmitContext& ctx,
                                       const std::string& start_reg,
                                       const std::string& end_reg) {
    for (const auto& kr : ctx.kg_shared_regions) {
        ctx.body << "    mov.u64 %kg_scan_b, " << kr.name << ";\n";
        ctx.body << "    add.u64 %kg_scan_s, %kg_scan_b, " << kr.byte_size << ";\n";
        ctx.body << "    setp.le.u64 %kg_p2, " << end_reg << ", %kg_scan_b;\n";
        ctx.body << "    setp.ge.u64 %kg_p, " << start_reg << ", %kg_scan_s;\n";
        ctx.body << "    or.pred %kg_p2, %kg_p2, %kg_p;\n";
        ctx.body << "    and.pred %kg_ok, %kg_ok, %kg_p2;\n";
    }
}

struct SharedRangeSpec {
    std::string base_reg;
    bool base_is_symbol = false;
    int64_t const_offset = 0;
    PtxSpace space = PtxSpace::Shared;
    uint32_t access_bytes = 4;
    uint32_t req_sh_align = 1;
    std::string dyn_sz_u32;
    std::string known_sym;
    uint64_t known_static_size = 0;
};

void emit_shared_range_check_into_ok(EmitContext& ctx, const SharedRangeSpec& r) {
    const bool has_dyn_sz = !r.dyn_sz_u32.empty();
    if (r.base_is_symbol) {
        uint32_t sym_decl_align = 1u;
        for (const auto& d : ctx.fn.local_shared_decls) {
            if (d.name == r.base_reg) { sym_decl_align = std::max(sym_decl_align, d.align); break; }
        }
        for (const auto& d : ctx.mod.module_shared_decls) {
            if (d.name == r.base_reg) { sym_decl_align = std::max(sym_decl_align, d.align); break; }
        }
        if (r.known_static_size > 0 && !has_dyn_sz && r.req_sh_align <= r.access_bytes &&
            (r.req_sh_align <= 1u || sym_decl_align >= r.req_sh_align)) {
            bool bounds_ok = (r.const_offset >= 0 &&
                              static_cast<uint64_t>(r.const_offset) <= r.known_static_size &&
                              static_cast<uint64_t>(r.access_bytes) <=
                                  r.known_static_size - static_cast<uint64_t>(r.const_offset));
            bool align_ok = (r.req_sh_align <= 1u) ||
                            ((static_cast<uint64_t>(r.const_offset) % static_cast<uint64_t>(r.req_sh_align)) == 0ULL);
            bool ok = bounds_ok && align_ok;
            ctx.body << "    setp.eq.u32 %kg_ok, 0, " << (ok ? "0" : "1") << ";\n";
            ctx.body << "    mov.u64 %kg_addr, " << static_cast<uint64_t>(r.const_offset) << ";\n";
        } else if (r.const_offset < 0 || static_cast<uint64_t>(r.const_offset) > UINT32_MAX) {
            ctx.body << "    setp.eq.u32 %kg_ok, 0, 1;\n";
            ctx.body << "    mov.u64 %kg_addr, " << static_cast<uint64_t>(r.const_offset) << ";\n";
        } else {
            ctx.body << "    mov.u32 %kg_sbase, " << r.base_reg << ";\n";
            ctx.body << "    mov.u32 %kg_soff, " << static_cast<uint32_t>(r.const_offset) << ";\n";
            if (r.known_static_size > 0) {
                ctx.body << "    mov.u32 %kg_slim, " << r.known_static_size << ";\n";
            } else {
                ctx.body << "    ld.global.nc.u32 %kg_slim, [%kg_ctx + " << ctx_off::SMEM_LIMIT << "];\n";
            }
            if (has_dyn_sz) {
                ctx.body << "    add.u32 %kg_tmp32, %kg_soff, " << r.dyn_sz_u32 << ";\n";
            } else {
                ctx.body << "    add.u32 %kg_tmp32, %kg_soff, " << r.access_bytes << ";\n";
            }
            ctx.body << "    setp.le.u32 %kg_ok, %kg_tmp32, %kg_slim;\n";
            ctx.body << "    setp.ge.u32 %kg_p2, %kg_tmp32, %kg_soff;\n";
            ctx.body << "    and.pred %kg_ok, %kg_ok, %kg_p2;\n";
            if (r.req_sh_align > 1 && (r.req_sh_align & (r.req_sh_align - 1)) == 0) {
                ctx.body << "    add.u32 %kg_tmp32, %kg_sbase, %kg_soff;\n";
                ctx.body << "    and.b32 %kg_tmp32, %kg_tmp32, " << (r.req_sh_align - 1) << ";\n";
                ctx.body << "    setp.eq.u32 %kg_p2, %kg_tmp32, 0;\n";
                ctx.body << "    and.pred %kg_ok, %kg_ok, %kg_p2;\n";
            }
            ctx.body << "    cvt.u64.u32 %kg_addr, %kg_soff;\n";
        }
        return;
    }

    const bool reg64 = is_reg_64bit(r.base_reg, ctx.fn);
    if (reg64) {
        if (r.space == PtxSpace::Generic) {
            // Soundness (W1): Guard `cvta.to.shared` with `isspacep.shared` to eliminate PTX UB!
            ctx.body << "    isspacep.shared %kg_p_sp, " << r.base_reg << ";\n";
            ctx.body << "    @%kg_p_sp cvta.to.shared.u64 %kg_addr, " << r.base_reg << ";\n";
            ctx.body << "    @!%kg_p_sp mov.u64 %kg_addr, 0xffffffffffffffff;\n";
        } else {
            ctx.body << "    mov.u64 %kg_addr, " << r.base_reg << ";\n";
        }
        if (r.const_offset != 0) {
            ctx.body << "    add.s64 %kg_addr, %kg_addr, " << r.const_offset << ";\n";
        }
        if (!r.known_sym.empty()) {
            ctx.body << "    mov.u64 %kg_tmp64, " << r.known_sym << ";\n";
            ctx.body << "    sub.u64 %kg_off, %kg_addr, %kg_tmp64;\n";
            if (r.known_static_size > 0) {
                ctx.body << "    mov.u64 %kg_lim, " << r.known_static_size << ";\n";
            } else {
                ctx.body << "    ld.global.nc.u32 %kg_slim, [%kg_ctx + " << ctx_off::SMEM_LIMIT << "];\n";
                ctx.body << "    cvt.u64.u32 %kg_lim, %kg_slim;\n";
            }
            if (has_dyn_sz) {
                ctx.body << "    cvt.u64.u32 %kg_tmp64, " << r.dyn_sz_u32 << ";\n";
                ctx.body << "    add.u64 %kg_tmp64, %kg_off, %kg_tmp64;\n";
            } else {
                ctx.body << "    add.u64 %kg_tmp64, %kg_off, " << r.access_bytes << ";\n";
            }
            ctx.body << "    setp.le.u64 %kg_ok, %kg_tmp64, %kg_lim;\n";
            ctx.body << "    setp.ge.u64 %kg_p2, %kg_tmp64, %kg_off;\n";
            ctx.body << "    and.pred %kg_ok, %kg_ok, %kg_p2;\n";
        } else if (ctx.can_enumerate_user_shared) {
            ctx.body << "    setp.eq.u32 %kg_ok, 0, 1;\n";
            bool loaded_dyn_lim = false;
            for (const auto& ur : ctx.user_shared_regions) {
                if (ur.is_extern && !loaded_dyn_lim) {
                    ctx.body << "    ld.global.nc.u32 %kg_slim, [%kg_ctx + " << ctx_off::SMEM_LIMIT << "];\n";
                    ctx.body << "    cvt.u64.u32 %kg_lim, %kg_slim;\n";
                    loaded_dyn_lim = true;
                }
                ctx.body << "    mov.u64 %kg_scan_b, " << ur.name << ";\n";
                ctx.body << "    sub.u64 %kg_off, %kg_addr, %kg_scan_b;\n";
                if (has_dyn_sz) {
                    ctx.body << "    cvt.u64.u32 %kg_tmp64, " << r.dyn_sz_u32 << ";\n";
                    ctx.body << "    add.u64 %kg_tmp64, %kg_off, %kg_tmp64;\n";
                } else {
                    ctx.body << "    add.u64 %kg_tmp64, %kg_off, " << r.access_bytes << ";\n";
                }
                if (ur.is_extern) {
                    ctx.body << "    setp.le.u64 %kg_p2, %kg_tmp64, %kg_lim;\n";
                } else {
                    ctx.body << "    setp.le.u64 %kg_p2, %kg_tmp64, " << ur.byte_size << ";\n";
                }
                ctx.body << "    setp.ge.u64 %kg_p, %kg_tmp64, %kg_off;\n";
                ctx.body << "    and.pred %kg_p2, %kg_p2, %kg_p;\n";
                ctx.body << "    or.pred %kg_ok, %kg_ok, %kg_p2;\n";
            }
        } else {
            ctx.body << "    mov.u64 %kg_off, %kg_addr;\n";
            emit_load_fallback_smem_limit_u32(ctx);
            ctx.body << "    cvt.u64.u32 %kg_lim, %kg_slim;\n";
            if (has_dyn_sz) {
                ctx.body << "    cvt.u64.u32 %kg_tmp64, " << r.dyn_sz_u32 << ";\n";
                ctx.body << "    add.u64 %kg_tmp64, %kg_off, %kg_tmp64;\n";
            } else {
                ctx.body << "    add.u64 %kg_tmp64, %kg_off, " << r.access_bytes << ";\n";
            }
            ctx.body << "    setp.le.u64 %kg_ok, %kg_tmp64, %kg_lim;\n";
            ctx.body << "    setp.ge.u64 %kg_p2, %kg_tmp64, %kg_off;\n";
            ctx.body << "    and.pred %kg_ok, %kg_ok, %kg_p2;\n";
            emit_reject_kg_shared_overlap_u64(ctx, "%kg_off", "%kg_tmp64");
        }
        if (r.req_sh_align > 1 && (r.req_sh_align & (r.req_sh_align - 1)) == 0) {
            ctx.body << "    and.b64 %kg_tmp64, %kg_addr, " << (r.req_sh_align - 1) << ";\n";
            ctx.body << "    setp.eq.u64 %kg_p2, %kg_tmp64, 0;\n";
            ctx.body << "    and.pred %kg_ok, %kg_ok, %kg_p2;\n";
        }
        if (r.space == PtxSpace::Generic) {
            ctx.body << "    and.pred %kg_ok, %kg_ok, %kg_p_sp;\n";
        }
    } else if (r.space == PtxSpace::Generic) {
        // Generic pointers in 64-bit PTX are 64-bit; a 32-bit base reg cannot be a valid generic shared VA.
        ctx.body << "    setp.eq.u32 %kg_ok, 0, 1;\n";
        ctx.body << "    cvt.u64.u32 %kg_addr, " << r.base_reg << ";\n";
    } else {
        if (r.const_offset != 0) {
            ctx.body << "    add.s32 %kg_soff, " << r.base_reg << ", " << r.const_offset << ";\n";
        } else {
            ctx.body << "    mov.u32 %kg_soff, " << r.base_reg << ";\n";
        }
        if (!r.known_sym.empty()) {
            ctx.body << "    mov.u32 %kg_sbase, " << r.known_sym << ";\n";
            ctx.body << "    sub.u32 %kg_i, %kg_soff, %kg_sbase;\n";
            if (r.known_static_size > 0) {
                ctx.body << "    mov.u32 %kg_slim, " << r.known_static_size << ";\n";
            } else {
                ctx.body << "    ld.global.nc.u32 %kg_slim, [%kg_ctx + " << ctx_off::SMEM_LIMIT << "];\n";
            }
            if (has_dyn_sz) {
                ctx.body << "    add.u32 %kg_tmp32, %kg_i, " << r.dyn_sz_u32 << ";\n";
            } else {
                ctx.body << "    add.u32 %kg_tmp32, %kg_i, " << r.access_bytes << ";\n";
            }
            ctx.body << "    setp.le.u32 %kg_ok, %kg_tmp32, %kg_slim;\n";
            ctx.body << "    setp.ge.u32 %kg_p2, %kg_tmp32, %kg_i;\n";
            ctx.body << "    and.pred %kg_ok, %kg_ok, %kg_p2;\n";
        } else if (ctx.can_enumerate_user_shared) {
            ctx.body << "    setp.eq.u32 %kg_ok, 0, 1;\n";
            bool loaded_dyn_lim = false;
            for (const auto& ur : ctx.user_shared_regions) {
                if (ur.is_extern && !loaded_dyn_lim) {
                    ctx.body << "    ld.global.nc.u32 %kg_slim, [%kg_ctx + " << ctx_off::SMEM_LIMIT << "];\n";
                    loaded_dyn_lim = true;
                }
                ctx.body << "    mov.u32 %kg_sbase, " << ur.name << ";\n";
                ctx.body << "    sub.u32 %kg_i, %kg_soff, %kg_sbase;\n";
                if (has_dyn_sz) {
                    ctx.body << "    add.u32 %kg_tmp32, %kg_i, " << r.dyn_sz_u32 << ";\n";
                } else {
                    ctx.body << "    add.u32 %kg_tmp32, %kg_i, " << r.access_bytes << ";\n";
                }
                if (ur.is_extern) {
                    ctx.body << "    setp.le.u32 %kg_p2, %kg_tmp32, %kg_slim;\n";
                } else {
                    ctx.body << "    setp.le.u32 %kg_p2, %kg_tmp32, " << static_cast<uint32_t>(ur.byte_size) << ";\n";
                }
                ctx.body << "    setp.ge.u32 %kg_p, %kg_tmp32, %kg_i;\n";
                ctx.body << "    and.pred %kg_p2, %kg_p2, %kg_p;\n";
                ctx.body << "    or.pred %kg_ok, %kg_ok, %kg_p2;\n";
            }
        } else {
            emit_load_fallback_smem_limit_u32(ctx);
            if (has_dyn_sz) {
                ctx.body << "    add.u32 %kg_tmp32, %kg_soff, " << r.dyn_sz_u32 << ";\n";
            } else {
                ctx.body << "    add.u32 %kg_tmp32, %kg_soff, " << r.access_bytes << ";\n";
            }
            ctx.body << "    setp.le.u32 %kg_ok, %kg_tmp32, %kg_slim;\n";
            ctx.body << "    setp.ge.u32 %kg_p2, %kg_tmp32, %kg_soff;\n";
            ctx.body << "    and.pred %kg_ok, %kg_ok, %kg_p2;\n";
            emit_reject_kg_shared_overlap_u32(ctx, "%kg_soff", "%kg_tmp32");
        }
        if (r.req_sh_align > 1 && (r.req_sh_align & (r.req_sh_align - 1)) == 0) {
            ctx.body << "    and.b32 %kg_tmp32, %kg_soff, " << (r.req_sh_align - 1) << ";\n";
            ctx.body << "    setp.eq.u32 %kg_p2, %kg_tmp32, 0;\n";
            ctx.body << "    and.pred %kg_ok, %kg_ok, %kg_p2;\n";
        }
        ctx.body << "    cvt.u64.u32 %kg_addr, %kg_soff;\n";
    }
}

void emit_shared_bounds_check_into_ok(EmitContext& ctx, const PtxStmt& st, const MemAccessPlan& plan) {
    if (st.mem.is_wgmma) {
        // Dynamic warpgroup alignment guard: require CTA threads >= 128 and divisible by 128
        ctx.body << "    mov.u32 %kg_tmp32, %ntid.x;\n";
        ctx.body << "    mov.u32 %kg_i, %ntid.y;\n";
        ctx.body << "    mul.lo.u32 %kg_tmp32, %kg_tmp32, %kg_i;\n";
        ctx.body << "    mov.u32 %kg_i, %ntid.z;\n";
        ctx.body << "    mul.lo.u32 %kg_tmp32, %kg_tmp32, %kg_i;\n";
        ctx.body << "    setp.ge.u32 %kg_ok, %kg_tmp32, 128;\n";
        ctx.body << "    and.b32 %kg_tmp32, %kg_tmp32, 127;\n";
        ctx.body << "    setp.eq.u32 %kg_p, %kg_tmp32, 0;\n";
        ctx.body << "    and.pred %kg_ok, %kg_ok, %kg_p;\n";
        ctx.body << "    mov.u64 %kg_addr, 0;\n";
        emit_load_fallback_smem_limit_u32(ctx);
        ctx.body << "    cvt.u64.u32 %kg_lim, %kg_slim;\n";
        for (const auto& ds : st.mem.wgmma_desc_spans) {
            // Hopper WGMMA 64-bit descriptor:
            //   bits[0..13]  = start >> 4
            //   bits[16..29] = LBO >> 4
            //   bits[32..45] = SBO >> 4
            //   bits[49..51] = matrix_base_offset (swizzle phase)
            //   bits[62..63] = swizzle_mode (0=none/16B/128B, 1=128B/1024B, 2=64B/512B, 3=32B/256B)
            //   reserved bits (14..15, 30..31, 46..48, 52..61) = 0x3FF1C000C000C000 must be 0!
            ctx.body << "    and.b64 %kg_tmp64, " << ds.reg << ", 0x3FF1C000C000C000U;\n";
            ctx.body << "    setp.eq.u64 %kg_p, %kg_tmp64, 0;\n";
            ctx.body << "    and.pred %kg_ok, %kg_ok, %kg_p;\n";
            ctx.body << "    and.b64 %kg_tmp64, " << ds.reg << ", 16383;\n";
            ctx.body << "    shl.b64 %kg_off, %kg_tmp64, 4;\n";
            ctx.body << "    shr.u64 %kg_scan_b, " << ds.reg << ", 16;\n";
            ctx.body << "    and.b64 %kg_scan_b, %kg_scan_b, 16383;\n";
            ctx.body << "    shl.b64 %kg_scan_b, %kg_scan_b, 4;\n";
            ctx.body << "    shr.u64 %kg_scan_s, " << ds.reg << ", 32;\n";
            ctx.body << "    and.b64 %kg_scan_s, %kg_scan_s, 16383;\n";
            ctx.body << "    shl.b64 %kg_scan_s, %kg_scan_s, 4;\n";
            ctx.body << "    shr.u64 %kg_rb, " << ds.reg << ", 62;\n";
            ctx.body << "    cvt.u32.u64 %kg_tmp32, %kg_rb;\n";
            ctx.body << "    and.b32 %kg_tmp32, %kg_tmp32, 3;\n";
            // Branchless decode of sw_line (%kg_rb) and sw_core (%kg_re) from swizzle_mode
            ctx.body << "    setp.eq.u32 %kg_p, %kg_tmp32, 1;\n";
            ctx.body << "    selp.u64 %kg_rb, 128, 16, %kg_p;\n";
            ctx.body << "    selp.u64 %kg_re, 1024, 128, %kg_p;\n";
            ctx.body << "    setp.eq.u32 %kg_p, %kg_tmp32, 2;\n";
            ctx.body << "    selp.u64 %kg_rb, 64, %kg_rb, %kg_p;\n";
            ctx.body << "    selp.u64 %kg_re, 512, %kg_re, %kg_p;\n";
            ctx.body << "    setp.eq.u32 %kg_p, %kg_tmp32, 3;\n";
            ctx.body << "    selp.u64 %kg_rb, 32, %kg_rb, %kg_p;\n";
            ctx.body << "    selp.u64 %kg_re, 256, %kg_re, %kg_p;\n";
            // Compute sound span with trans-aware sbo_mult/lbo_mult and swizzle tile size.
            // Per PTX ISA 8.x, K-major swizzled layouts (swizzle_mode != 0) ignore LBO;
            // zeroing LBO when swizzle != 0 avoids false positives on exact-sized 128B/64B/32B tiles.
            ctx.body << "    mul.lo.u64 %kg_scan_s, %kg_scan_s, " << (ds.sbo_mult > 1 ? (ds.sbo_mult - 1) : 0) << ";\n";
            ctx.body << "    mul.lo.u64 %kg_scan_b, %kg_scan_b, " << (ds.lbo_mult > 1 ? (ds.lbo_mult - 1) : 0) << ";\n";
            if (!ds.is_trans) {
                ctx.body << "    setp.ne.u32 %kg_p, %kg_tmp32, 0;\n";
                ctx.body << "    selp.u64 %kg_scan_b, 0, %kg_scan_b, %kg_p;\n";
            }
            ctx.body << "    add.u64 %kg_tmp64, %kg_scan_s, %kg_scan_b;\n";
            ctx.body << "    add.u64 %kg_tmp64, %kg_tmp64, %kg_re;\n";
            ctx.body << "    max.u64 %kg_tmp64, %kg_tmp64, " << ds.dense_bytes << ";\n";
            ctx.body << "    add.u64 %kg_tmp64, %kg_off, %kg_tmp64;\n";
            // Round end up & start down to sw_line boundary to bound XOR swizzling + base_offset
            ctx.body << "    sub.u64 %kg_re, %kg_rb, 1;\n";
            ctx.body << "    not.b64 %kg_scan_s, %kg_re;\n";
            ctx.body << "    and.b64 %kg_rb, %kg_off, %kg_scan_s;\n";
            ctx.body << "    add.u64 %kg_scan_b, %kg_tmp64, %kg_re;\n";
            ctx.body << "    setp.ge.u64 %kg_p, %kg_scan_b, %kg_off;\n";
            ctx.body << "    and.b64 %kg_tmp64, %kg_scan_b, %kg_scan_s;\n";
            ctx.body << "    setp.le.u64 %kg_p2, %kg_tmp64, %kg_lim;\n";
            ctx.body << "    and.pred %kg_p2, %kg_p2, %kg_p;\n";
            ctx.body << "    @!%kg_p2 mov.u64 %kg_addr, %kg_off;\n";
            ctx.body << "    and.pred %kg_ok, %kg_ok, %kg_p2;\n";
            emit_reject_kg_shared_overlap_u64(ctx, "%kg_rb", "%kg_tmp64");
        }
        return;
    }

    const uint32_t req_sh_align = st.mem.is_tma_tensor ? 128u : (st.mem.is_cp_bulk ? 16u : st.mem.access_bytes);
    int64_t dummy_cp_sz = 0;
    const std::string dyn_cp_sz = (st.mem.is_cp_bulk && !st.mem.cp_size_operand.empty() &&
                                   !parse_ptx_int64(st.mem.cp_size_operand, dummy_cp_sz))
                                      ? st.mem.cp_size_operand
                                      : "";
    SharedRangeSpec r;
    r.base_reg = st.mem.base_reg;
    r.base_is_symbol = st.mem.base_is_symbol;
    r.const_offset = st.mem.const_offset;
    r.space = st.mem.space;
    r.access_bytes = st.mem.access_bytes;
    r.req_sh_align = req_sh_align;
    r.dyn_sz_u32 = dyn_cp_sz;
    r.known_sym = plan.shared_symbol;
    r.known_static_size = plan.shared_static_size;
    emit_shared_range_check_into_ok(ctx, r);
}

void emit_const_bounds_check_into_ok(EmitContext& ctx,
                                     const PtxStmt& st,
                                     const MemAccessPlan& plan,
                                     bool is_write) {
    if (is_write) {
        // Soundness: writes to .const memory are ALWAYS illegal!
        ctx.body << "    setp.eq.u32 %kg_ok, 0, 1;\n";
        ctx.body << "    mov.u64 %kg_addr, 0;\n";
        return;
    }
    if (st.mem.base_is_symbol) {
        uint64_t c_sz = 0;
        uint32_t sym_decl_align = 1u;
        bool found = false;
        for (const auto& d : ctx.all_const_decls) {
            if (d.name == st.mem.base_reg) {
                c_sz = d.byte_size;
                sym_decl_align = std::max(sym_decl_align, d.align);
                found = true;
                break;
            }
        }
        bool bounds_ok = found && (st.mem.const_offset >= 0 &&
                          static_cast<uint64_t>(st.mem.const_offset) <= c_sz &&
                          static_cast<uint64_t>(st.mem.access_bytes) <=
                              c_sz - static_cast<uint64_t>(st.mem.const_offset));
        bool align_ok = (st.mem.access_bytes <= 1u) ||
                        ((static_cast<uint64_t>(st.mem.const_offset) % static_cast<uint64_t>(st.mem.access_bytes)) == 0ULL);
        if (!bounds_ok || st.mem.access_bytes <= 1u || sym_decl_align >= st.mem.access_bytes) {
            bool ok = bounds_ok && align_ok;
            ctx.body << "    setp.eq.u32 %kg_ok, 0, " << (ok ? "0" : "1") << ";\n";
            ctx.body << "    mov.u64 %kg_addr, " << static_cast<uint64_t>(st.mem.const_offset) << ";\n";
            return;
        }
        ctx.body << "    mov.u64 %kg_addr, " << st.mem.base_reg << ";\n";
        if (st.mem.const_offset != 0) {
            ctx.body << "    add.s64 %kg_addr, %kg_addr, " << st.mem.const_offset << ";\n";
        }
        ctx.body << "    and.b64 %kg_tmp64, %kg_addr, " << (st.mem.access_bytes - 1u) << ";\n";
        ctx.body << "    setp.eq.u64 %kg_ok, %kg_tmp64, 0;\n";
        return;
    }
    if (is_reg_64bit(st.mem.base_reg, ctx.fn)) {
        if (st.mem.space == PtxSpace::Generic) {
            // Soundness (W1): Guard `cvta.to.const` with `isspacep.const` to eliminate PTX UB!
            ctx.body << "    isspacep.const %kg_p_sp, " << st.mem.base_reg << ";\n";
            ctx.body << "    @%kg_p_sp cvta.to.const.u64 %kg_addr, " << st.mem.base_reg << ";\n";
            ctx.body << "    @!%kg_p_sp mov.u64 %kg_addr, 0xffffffffffffffff;\n";
        } else {
            ctx.body << "    mov.u64 %kg_addr, " << st.mem.base_reg << ";\n";
        }
        if (st.mem.const_offset != 0) {
            ctx.body << "    add.s64 %kg_addr, %kg_addr, " << st.mem.const_offset << ";\n";
        }
        ctx.body << "    setp.eq.u32 %kg_ok, 0, 1;\n";
        if (!plan.const_symbol.empty() && plan.const_static_size > 0) {
            ctx.body << "    mov.u64 %kg_scan_b, " << plan.const_symbol << ";\n";
            ctx.body << "    sub.u64 %kg_off, %kg_addr, %kg_scan_b;\n";
            ctx.body << "    add.u64 %kg_tmp64, %kg_off, " << st.mem.access_bytes << ";\n";
            ctx.body << "    setp.le.u64 %kg_ok, %kg_tmp64, " << plan.const_static_size << ";\n";
            ctx.body << "    setp.ge.u64 %kg_p2, %kg_tmp64, %kg_off;\n";
            ctx.body << "    and.pred %kg_ok, %kg_ok, %kg_p2;\n";
        } else {
            for (const auto& cd : ctx.all_const_decls) {
                ctx.body << "    mov.u64 %kg_scan_b, " << cd.name << ";\n";
                ctx.body << "    sub.u64 %kg_off, %kg_addr, %kg_scan_b;\n";
                ctx.body << "    add.u64 %kg_tmp64, %kg_off, " << st.mem.access_bytes << ";\n";
                ctx.body << "    setp.le.u64 %kg_p2, %kg_tmp64, " << cd.byte_size << ";\n";
                ctx.body << "    setp.ge.u64 %kg_p, %kg_tmp64, %kg_off;\n";
                ctx.body << "    and.pred %kg_p2, %kg_p2, %kg_p;\n";
                ctx.body << "    or.pred %kg_ok, %kg_ok, %kg_p2;\n";
            }
        }
        if (st.mem.access_bytes > 1 && (st.mem.access_bytes & (st.mem.access_bytes - 1)) == 0) {
            ctx.body << "    and.b64 %kg_tmp64, %kg_addr, " << (st.mem.access_bytes - 1) << ";\n";
            ctx.body << "    setp.eq.u64 %kg_p2, %kg_tmp64, 0;\n";
            ctx.body << "    and.pred %kg_ok, %kg_ok, %kg_p2;\n";
        }
        if (st.mem.space == PtxSpace::Generic) {
            ctx.body << "    and.pred %kg_ok, %kg_ok, %kg_p_sp;\n";
        }
    } else {
        if (st.mem.const_offset != 0) {
            ctx.body << "    add.s32 %kg_soff, " << st.mem.base_reg << ", " << st.mem.const_offset << ";\n";
        } else {
            ctx.body << "    mov.u32 %kg_soff, " << st.mem.base_reg << ";\n";
        }
        ctx.body << "    setp.eq.u32 %kg_ok, 0, 1;\n";
        if (!plan.const_symbol.empty() && plan.const_static_size > 0) {
            ctx.body << "    mov.u32 %kg_sbase, " << plan.const_symbol << ";\n";
            ctx.body << "    sub.u32 %kg_i, %kg_soff, %kg_sbase;\n";
            ctx.body << "    add.u32 %kg_tmp32, %kg_i, " << st.mem.access_bytes << ";\n";
            ctx.body << "    setp.le.u32 %kg_ok, %kg_tmp32, " << static_cast<uint32_t>(plan.const_static_size) << ";\n";
            ctx.body << "    setp.ge.u32 %kg_p2, %kg_tmp32, %kg_i;\n";
            ctx.body << "    and.pred %kg_ok, %kg_ok, %kg_p2;\n";
        } else {
            for (const auto& cd : ctx.all_const_decls) {
                ctx.body << "    mov.u32 %kg_sbase, " << cd.name << ";\n";
                ctx.body << "    sub.u32 %kg_i, %kg_soff, %kg_sbase;\n";
                ctx.body << "    add.u32 %kg_tmp32, %kg_i, " << st.mem.access_bytes << ";\n";
                ctx.body << "    setp.le.u32 %kg_p2, %kg_tmp32, " << static_cast<uint32_t>(cd.byte_size) << ";\n";
                ctx.body << "    setp.ge.u32 %kg_p, %kg_tmp32, %kg_i;\n";
                ctx.body << "    and.pred %kg_p2, %kg_p2, %kg_p;\n";
                ctx.body << "    or.pred %kg_ok, %kg_ok, %kg_p2;\n";
            }
        }
        if (st.mem.access_bytes > 1 && (st.mem.access_bytes & (st.mem.access_bytes - 1)) == 0) {
            ctx.body << "    and.b32 %kg_tmp32, %kg_soff, " << (st.mem.access_bytes - 1) << ";\n";
            ctx.body << "    setp.eq.u32 %kg_p2, %kg_tmp32, 0;\n";
            ctx.body << "    and.pred %kg_ok, %kg_ok, %kg_p2;\n";
        }
        ctx.body << "    cvt.u64.u32 %kg_addr, %kg_soff;\n";
    }
}

void emit_local_bounds_check_into_ok(EmitContext& ctx, const PtxStmt& st, const MemAccessPlan& plan) {
    if (st.mem.base_is_symbol) {
        uint64_t l_lim_bytes = 0;
        uint32_t sym_decl_align = 1u;
        bool found = false;
        for (const auto& d : ctx.fn.local_decls) {
            if (d.name == st.mem.base_reg) {
                l_lim_bytes = d.byte_size;
                sym_decl_align = std::max(sym_decl_align, d.align);
                found = true;
                break;
            }
        }
        bool bounds_ok = found && (st.mem.const_offset >= 0 &&
                          static_cast<uint64_t>(st.mem.const_offset) <= l_lim_bytes &&
                          static_cast<uint64_t>(st.mem.access_bytes) <=
                              l_lim_bytes - static_cast<uint64_t>(st.mem.const_offset));
        bool align_ok = (st.mem.access_bytes <= 1u) ||
                        ((static_cast<uint64_t>(st.mem.const_offset) % static_cast<uint64_t>(st.mem.access_bytes)) == 0ULL);
        if (!bounds_ok || st.mem.access_bytes <= 1u || sym_decl_align >= st.mem.access_bytes) {
            bool ok = bounds_ok && align_ok;
            ctx.body << "    setp.eq.u32 %kg_ok, 0, " << (ok ? "0" : "1") << ";\n";
            ctx.body << "    mov.u64 %kg_addr, " << static_cast<uint64_t>(st.mem.const_offset) << ";\n";
            return;
        }
        ctx.body << "    mov.u64 %kg_addr, " << st.mem.base_reg << ";\n";
        if (st.mem.const_offset != 0) {
            ctx.body << "    add.s64 %kg_addr, %kg_addr, " << st.mem.const_offset << ";\n";
        }
        ctx.body << "    and.b64 %kg_tmp64, %kg_addr, " << (st.mem.access_bytes - 1u) << ";\n";
        ctx.body << "    setp.eq.u64 %kg_ok, %kg_tmp64, 0;\n";
        return;
    }
    if (is_reg_64bit(st.mem.base_reg, ctx.fn)) {
        if (st.mem.space == PtxSpace::Generic) {
            // Soundness (W1): Guard `cvta.to.local` with `isspacep.local` to eliminate PTX UB!
            ctx.body << "    isspacep.local %kg_p_sp, " << st.mem.base_reg << ";\n";
            ctx.body << "    @%kg_p_sp cvta.to.local.u64 %kg_addr, " << st.mem.base_reg << ";\n";
            ctx.body << "    @!%kg_p_sp mov.u64 %kg_addr, 0xffffffffffffffff;\n";
        } else {
            ctx.body << "    mov.u64 %kg_addr, " << st.mem.base_reg << ";\n";
        }
        if (st.mem.const_offset != 0) {
            ctx.body << "    add.s64 %kg_addr, %kg_addr, " << st.mem.const_offset << ";\n";
        }
        ctx.body << "    setp.eq.u32 %kg_ok, 0, 1;\n";
        if (!plan.local_symbol.empty() && plan.local_static_size > 0) {
            ctx.body << "    mov.u64 %kg_tmp64, " << plan.local_symbol << ";\n";
            ctx.body << "    sub.u64 %kg_off, %kg_addr, %kg_tmp64;\n";
            ctx.body << "    mov.u64 %kg_lim, " << plan.local_static_size << ";\n";
            ctx.body << "    add.u64 %kg_tmp64, %kg_off, " << st.mem.access_bytes << ";\n";
            ctx.body << "    setp.le.u64 %kg_ok, %kg_tmp64, %kg_lim;\n";
            ctx.body << "    setp.ge.u64 %kg_p2, %kg_tmp64, %kg_off;\n";
            ctx.body << "    and.pred %kg_ok, %kg_ok, %kg_p2;\n";
        } else {
            // Soundness: enumerate declared .local symbols subtracting each symbol base so
            // ptxas register spill frames at low .local offsets can NEVER be accessed!
            for (const auto& ld : ctx.fn.local_decls) {
                if (ld.byte_size == 0) continue;
                ctx.body << "    mov.u64 %kg_scan_b, " << ld.name << ";\n";
                ctx.body << "    sub.u64 %kg_off, %kg_addr, %kg_scan_b;\n";
                ctx.body << "    add.u64 %kg_tmp64, %kg_off, " << st.mem.access_bytes << ";\n";
                ctx.body << "    setp.le.u64 %kg_p2, %kg_tmp64, " << ld.byte_size << ";\n";
                ctx.body << "    setp.ge.u64 %kg_p, %kg_tmp64, %kg_off;\n";
                ctx.body << "    and.pred %kg_p2, %kg_p2, %kg_p;\n";
                ctx.body << "    or.pred %kg_ok, %kg_ok, %kg_p2;\n";
            }
            // W1.4b: also validate propagated caller .local symbol ranges (still excluding spill frames!)
            for (int cs = 0; cs < ctx.my_caller_local_slots; ++cs) {
                ctx.body << "    sub.u64 %kg_off, %kg_addr, %kg_cloc_b_" << cs << ";\n";
                ctx.body << "    add.u64 %kg_tmp64, %kg_off, " << st.mem.access_bytes << ";\n";
                ctx.body << "    setp.le.u64 %kg_p2, %kg_tmp64, %kg_cloc_s_" << cs << ";\n";
                ctx.body << "    setp.ge.u64 %kg_p, %kg_tmp64, %kg_off;\n";
                ctx.body << "    and.pred %kg_p2, %kg_p2, %kg_p;\n";
                ctx.body << "    or.pred %kg_ok, %kg_ok, %kg_p2;\n";
            }
        }
        if (st.mem.access_bytes > 1 && (st.mem.access_bytes & (st.mem.access_bytes - 1)) == 0) {
            ctx.body << "    and.b64 %kg_tmp64, %kg_addr, " << (st.mem.access_bytes - 1) << ";\n";
            ctx.body << "    setp.eq.u64 %kg_p2, %kg_tmp64, 0;\n";
            ctx.body << "    and.pred %kg_ok, %kg_ok, %kg_p2;\n";
        }
        if (st.mem.space == PtxSpace::Generic) {
            ctx.body << "    and.pred %kg_ok, %kg_ok, %kg_p_sp;\n";
        }
    } else {
        if (st.mem.const_offset != 0) {
            ctx.body << "    add.s32 %kg_soff, " << st.mem.base_reg << ", " << st.mem.const_offset << ";\n";
        } else {
            ctx.body << "    mov.u32 %kg_soff, " << st.mem.base_reg << ";\n";
        }
        ctx.body << "    setp.eq.u32 %kg_ok, 0, 1;\n";
        if (!plan.local_symbol.empty() && plan.local_static_size > 0) {
            ctx.body << "    mov.u32 %kg_sbase, " << plan.local_symbol << ";\n";
            ctx.body << "    sub.u32 %kg_i, %kg_soff, %kg_sbase;\n";
            ctx.body << "    mov.u32 %kg_slim, " << static_cast<uint32_t>(plan.local_static_size) << ";\n";
            ctx.body << "    add.u32 %kg_tmp32, %kg_i, " << st.mem.access_bytes << ";\n";
            ctx.body << "    setp.le.u32 %kg_ok, %kg_tmp32, %kg_slim;\n";
            ctx.body << "    setp.ge.u32 %kg_p2, %kg_tmp32, %kg_i;\n";
            ctx.body << "    and.pred %kg_ok, %kg_ok, %kg_p2;\n";
        } else {
            for (const auto& ld : ctx.fn.local_decls) {
                if (ld.byte_size == 0) continue;
                ctx.body << "    mov.u32 %kg_sbase, " << ld.name << ";\n";
                ctx.body << "    sub.u32 %kg_i, %kg_soff, %kg_sbase;\n";
                ctx.body << "    add.u32 %kg_tmp32, %kg_i, " << st.mem.access_bytes << ";\n";
                ctx.body << "    setp.le.u32 %kg_p2, %kg_tmp32, " << static_cast<uint32_t>(ld.byte_size) << ";\n";
                ctx.body << "    setp.ge.u32 %kg_p, %kg_tmp32, %kg_i;\n";
                ctx.body << "    and.pred %kg_p2, %kg_p2, %kg_p;\n";
                ctx.body << "    or.pred %kg_ok, %kg_ok, %kg_p2;\n";
            }
            if (ctx.my_caller_local_slots > 0) {
                ctx.body << "    cvt.u64.u32 %kg_scan_b, %kg_soff;\n";
                for (int cs = 0; cs < ctx.my_caller_local_slots; ++cs) {
                    ctx.body << "    sub.u64 %kg_off, %kg_scan_b, %kg_cloc_b_" << cs << ";\n";
                    ctx.body << "    add.u64 %kg_tmp64, %kg_off, " << st.mem.access_bytes << ";\n";
                    ctx.body << "    setp.le.u64 %kg_p2, %kg_tmp64, %kg_cloc_s_" << cs << ";\n";
                    ctx.body << "    setp.ge.u64 %kg_p, %kg_tmp64, %kg_off;\n";
                    ctx.body << "    and.pred %kg_p2, %kg_p2, %kg_p;\n";
                    ctx.body << "    or.pred %kg_ok, %kg_ok, %kg_p2;\n";
                }
            }
        }
        if (st.mem.access_bytes > 1 && (st.mem.access_bytes & (st.mem.access_bytes - 1)) == 0) {
            ctx.body << "    and.b32 %kg_tmp32, %kg_soff, " << (st.mem.access_bytes - 1) << ";\n";
            ctx.body << "    setp.eq.u32 %kg_p2, %kg_tmp32, 0;\n";
            ctx.body << "    and.pred %kg_ok, %kg_ok, %kg_p2;\n";
        }
        ctx.body << "    cvt.u64.u32 %kg_addr, %kg_soff;\n";
    }
}

struct GlobalCheckSpec {
    int pidx = -1;
    bool is_write = false;
    uint64_t width_bytes = 4;
    int site_id = 0;
    uint64_t req_align = 1;
    std::string dyn_width_u32;
    std::string dyn_width_u64;
};

void emit_global_provenance_check(EmitContext& ctx, const GlobalCheckSpec& g) {
    auto emit_align_guard = [&]() {
        if (g.req_align > 1 && (g.req_align & (g.req_align - 1)) == 0) {
            ctx.body << "    and.b64 %kg_tmp64, %kg_addr, " << (g.req_align - 1) << ";\n";
            ctx.body << "    setp.eq.u64 %kg_p2, %kg_tmp64, 0;\n";
            ctx.body << "    and.pred %kg_ok, %kg_ok, %kg_p2;\n";
        }
    };
    if (ctx.hoisted_ptr_params.count(g.pidx) > 0) {
        auto hpit = ctx.hoist_plans.find(g.pidx);
        const uint64_t pre_w = (hpit != ctx.hoist_plans.end())
                                   ? (g.is_write ? hpit->second.common_write_w : hpit->second.common_read_w)
                                   : 0ULL;
        const uint32_t fold_al = (hpit != ctx.hoist_plans.end())
                                     ? (g.is_write ? hpit->second.folded_write_align : hpit->second.folded_read_align)
                                     : 0u;
        std::string base_r = "%kg_base_" + std::to_string(g.pidx);
        std::string size_r = (g.is_write ? "%kg_wsize_" : "%kg_rsize_") + std::to_string(g.pidx);
        ctx.body << "    sub.u64 %kg_off, %kg_addr, " << base_r << ";\n";
        if (!g.dyn_width_u64.empty()) {
            ctx.body << "    add.u64 %kg_tmp64, %kg_off, " << g.dyn_width_u64 << ";\n";
            ctx.body << "    setp.le.u64 %kg_ok, %kg_tmp64, " << size_r << ";\n";
            ctx.body << "    setp.ge.u64 %kg_p2, %kg_tmp64, %kg_off;\n";
            ctx.body << "    and.pred %kg_ok, %kg_ok, %kg_p2;\n";
        } else if (!g.dyn_width_u32.empty()) {
            ctx.body << "    cvt.u64.u32 %kg_tmp64, " << g.dyn_width_u32 << ";\n";
            ctx.body << "    add.u64 %kg_tmp64, %kg_off, %kg_tmp64;\n";
            ctx.body << "    setp.le.u64 %kg_ok, %kg_tmp64, " << size_r << ";\n";
            ctx.body << "    setp.ge.u64 %kg_p2, %kg_tmp64, %kg_off;\n";
            ctx.body << "    and.pred %kg_ok, %kg_ok, %kg_p2;\n";
        } else if (g.width_bytes <= 1 || (pre_w > 1 && g.width_bytes == pre_w)) {
            ctx.body << "    setp.lt.u64 %kg_ok, %kg_off, " << size_r << ";\n";
        } else {
            ctx.body << "    add.u64 %kg_tmp64, %kg_off, " << g.width_bytes << ";\n";
            ctx.body << "    setp.le.u64 %kg_ok, %kg_tmp64, " << size_r << ";\n";
            ctx.body << "    setp.ge.u64 %kg_p2, %kg_tmp64, %kg_off;\n";
            ctx.body << "    and.pred %kg_ok, %kg_ok, %kg_p2;\n";
        }
        if (fold_al == 0u || static_cast<uint64_t>(fold_al) != g.req_align) {
            emit_align_guard();
        }
        return;
    }

    // Spill-free On-Demand Direct Param Bounds (for high-register-pressure MMA/Attention kernels:
    // 0 persistent hoisted regs, 2 RO-cached loads from param_bounds[pidx], out-of-line cold binary search!)
    if (ctx.ondemand_direct_ptrs.count(g.pidx) > 0 && g.pidx >= 0 &&
        g.pidx < static_cast<int>(KG_MAX_PARAMS) && g.pidx < static_cast<int>(ctx.fn.params.size())) {
        const uint32_t pb_off = ctx_off::PARAM_BOUNDS + 32u * static_cast<uint32_t>(g.pidx);
        const uint32_t sz_pb_off = pb_off + (g.is_write ? 24u : 16u);
        const uint32_t size_off = g.is_write ? 16u : 8u;
        const std::string cold_od = ctx.pfx + "_ODC_" + std::to_string(g.site_id);
        const std::string bs_od   = ctx.pfx + "_ODBS_" + std::to_string(g.site_id);
        const std::string bsd_od  = ctx.pfx + "_ODBSD_" + std::to_string(g.site_id);
        const std::string chk_od  = ctx.pfx + "_ODCHK_" + std::to_string(g.site_id);

        auto emit_od_cold_search = [&](std::ostream& dst) {
            dst << cold_od << ":\n";
            dst << "    mov.u64 %kg_scan_b, 0;\n";
            dst << "    mov.u64 %kg_scan_s, 0;\n";
            dst << "    ld.global.nc.u32 %kg_nreg, [%kg_ctx + " << ctx_off::NUM_REGIONS << "];\n";
            dst << "    setp.eq.u32 %kg_p, %kg_nreg, 0;\n";
            dst << "    @%kg_p bra " << chk_od << ";\n";
            dst << "    ld.global.nc.u64 %kg_scan_p, [%kg_ctx + " << ctx_off::REGIONS_DPTR << "];\n";
            dst << "    mov.u32 %kg_blo, 0;\n";
            dst << "    mov.u32 %kg_bhi, %kg_nreg;\n";
            dst << bs_od << ":\n";
            dst << "    setp.ge.u32 %kg_p, %kg_blo, %kg_bhi;\n";
            dst << "    @%kg_p bra " << bsd_od << ";\n";
            dst << "    add.u32 %kg_bmid, %kg_blo, %kg_bhi;\n";
            dst << "    shr.u32 %kg_bmid, %kg_bmid, 1;\n";
            dst << "    cvt.u64.u32 %kg_tmp64, %kg_bmid;\n";
            dst << "    shl.b64 %kg_tmp64, %kg_tmp64, 5;\n";
            dst << "    add.u64 %kg_tmp64, %kg_scan_p, %kg_tmp64;\n";
            dst << "    ld.global.nc.u64 %kg_scan_b, [%kg_tmp64 + 0];\n";
            dst << "    setp.le.u64 %kg_p, %kg_scan_b, %kg_lim;\n";
            dst << "    @%kg_p add.u32 %kg_blo, %kg_bmid, 1;\n";
            dst << "    @!%kg_p mov.u32 %kg_bhi, %kg_bmid;\n";
            dst << "    bra " << bs_od << ";\n";
            dst << bsd_od << ":\n";
            dst << "    setp.eq.u32 %kg_p, %kg_blo, 0;\n";
            dst << "    @%kg_p bra " << chk_od << ";\n";
            dst << "    sub.u32 %kg_i, %kg_blo, 1;\n";
            dst << "    cvt.u64.u32 %kg_tmp64, %kg_i;\n";
            dst << "    shl.b64 %kg_tmp64, %kg_tmp64, 5;\n";
            dst << "    add.u64 %kg_scan_p, %kg_scan_p, %kg_tmp64;\n";
            dst << "    ld.global.nc.u64 %kg_scan_b, [%kg_scan_p + 0];\n";
            dst << "    ld.global.nc.u64 %kg_scan_s, [%kg_scan_p + 8];\n";
            dst << "    ld.global.nc.u64 %kg_tmp64, [%kg_scan_p + 16];\n";
            dst << "    max.u64 %kg_off, %kg_scan_s, %kg_tmp64;\n";
            dst << "    sub.u64 %kg_tmp64, %kg_lim, %kg_scan_b;\n";
            dst << "    setp.ge.u64 %kg_p, %kg_tmp64, %kg_off;\n";
            dst << "    @%kg_p mov.u64 %kg_scan_s, 0;\n";
            dst << "    @!%kg_p ld.global.nc.u64 %kg_scan_s, [%kg_scan_p + " << size_off << "];\n";
            dst << "    bra " << chk_od << ";\n";
        };

        ctx.body << "    ld.param.u64 %kg_lim, [" << ctx.fn.params[g.pidx].name << "];\n";
        ctx.body << "    ld.global.nc.v2.u64 {%kg_tmp64, %kg_scan_b}, [%kg_ctx + " << pb_off << "];\n";
        ctx.body << "    setp.ne.u64 %kg_p, %kg_lim, %kg_tmp64;\n";
        if (ctx.bdepth > 0) {
            ctx.body << "    @%kg_p bra " << cold_od << ";\n";
            ctx.body << "    ld.global.nc.u64 %kg_scan_s, [%kg_ctx + " << sz_pb_off << "];\n";
            ctx.body << "    bra " << chk_od << ";\n";
            emit_od_cold_search(ctx.body);
        } else {
            ctx.body << "    @%kg_p bra " << cold_od << ";\n";
            ctx.body << "    ld.global.nc.u64 %kg_scan_s, [%kg_ctx + " << sz_pb_off << "];\n";
            emit_od_cold_search(ctx.cold);
        }
        ctx.body << chk_od << ":\n";
        ctx.body << "    sub.u64 %kg_off, %kg_addr, %kg_scan_b;\n";
        if (!g.dyn_width_u64.empty()) {
            ctx.body << "    add.u64 %kg_tmp64, %kg_off, " << g.dyn_width_u64 << ";\n";
        } else if (!g.dyn_width_u32.empty()) {
            ctx.body << "    cvt.u64.u32 %kg_tmp64, " << g.dyn_width_u32 << ";\n";
            ctx.body << "    add.u64 %kg_tmp64, %kg_off, %kg_tmp64;\n";
        } else {
            ctx.body << "    add.u64 %kg_tmp64, %kg_off, " << g.width_bytes << ";\n";
        }
        ctx.body << "    setp.le.u64 %kg_ok, %kg_tmp64, %kg_scan_s;\n";
        ctx.body << "    setp.ge.u64 %kg_p2, %kg_tmp64, %kg_off;\n";
        ctx.body << "    and.pred %kg_ok, %kg_ok, %kg_p2;\n";
        emit_align_guard();
        return;
    }

    std::string hit_lbl    = ctx.pfx + "_OHIT_" + std::to_string(g.site_id);
    std::string bs_lbl     = ctx.pfx + "_OBS_" + std::to_string(g.site_id);
    std::string bsdone_lbl = ctx.pfx + "_OBSD_" + std::to_string(g.site_id);
    std::string done_lbl   = ctx.pfx + "_ODONE_" + std::to_string(g.site_id);
    uint32_t size_off = g.is_write ? 16 : 8;

    ctx.body << "    setp.eq.u32 %kg_ok, 0, 1;\n";
    ctx.body << "    ld.global.nc.u32 %kg_nreg, [%kg_ctx + " << ctx_off::NUM_REGIONS << "];\n";
    if (g.pidx >= 0 && g.pidx < static_cast<int>(KG_MAX_PARAMS)) {
        ctx.body << "    ld.global.nc.u32 %kg_i, [%kg_ctx + " << (ctx_off::PARAM_REGION_MAP + 4u * g.pidx) << "];\n";
        ctx.body << "    setp.lt.u32 %kg_p, %kg_i, %kg_nreg;\n";
        ctx.body << "    @%kg_p bra " << hit_lbl << ";\n";
    }
    ctx.body << "    setp.eq.u32 %kg_p, %kg_nreg, 0;\n";
    ctx.body << "    @%kg_p bra " << done_lbl << ";\n";
    ctx.body << "    ld.global.nc.u64 %kg_scan_p, [%kg_ctx + " << ctx_off::REGIONS_DPTR << "];\n";
    ctx.body << "    mov.u32 %kg_blo, 0;\n";
    ctx.body << "    mov.u32 %kg_bhi, %kg_nreg;\n";
    ctx.body << bs_lbl << ":\n";
    ctx.body << "    setp.ge.u32 %kg_p, %kg_blo, %kg_bhi;\n";
    ctx.body << "    @%kg_p bra " << bsdone_lbl << ";\n";
    ctx.body << "    add.u32 %kg_bmid, %kg_blo, %kg_bhi;\n";
    ctx.body << "    shr.u32 %kg_bmid, %kg_bmid, 1;\n";
    ctx.body << "    cvt.u64.u32 %kg_tmp64, %kg_bmid;\n";
    ctx.body << "    shl.b64 %kg_tmp64, %kg_tmp64, 5;\n";
    ctx.body << "    add.u64 %kg_tmp64, %kg_scan_p, %kg_tmp64;\n";
    ctx.body << "    ld.global.nc.u64 %kg_scan_b, [%kg_tmp64 + 0];\n";
    ctx.body << "    setp.le.u64 %kg_p, %kg_scan_b, %kg_addr;\n";
    ctx.body << "    @%kg_p add.u32 %kg_blo, %kg_bmid, 1;\n";
    ctx.body << "    @!%kg_p mov.u32 %kg_bhi, %kg_bmid;\n";
    ctx.body << "    bra " << bs_lbl << ";\n";
    ctx.body << bsdone_lbl << ":\n";
    ctx.body << "    setp.eq.u32 %kg_p, %kg_blo, 0;\n";
    ctx.body << "    @%kg_p bra " << done_lbl << ";\n";
    ctx.body << "    sub.u32 %kg_i, %kg_blo, 1;\n";
    ctx.body << hit_lbl << ":\n";
    ctx.body << "    ld.global.nc.u64 %kg_scan_p, [%kg_ctx + " << ctx_off::REGIONS_DPTR << "];\n";
    ctx.body << "    cvt.u64.u32 %kg_tmp64, %kg_i;\n";
    ctx.body << "    shl.b64 %kg_tmp64, %kg_tmp64, 5;\n";
    ctx.body << "    add.u64 %kg_scan_p, %kg_scan_p, %kg_tmp64;\n";
    ctx.body << "    ld.global.nc.u64 %kg_scan_b, [%kg_scan_p + 0];\n";
    ctx.body << "    ld.global.nc.u64 %kg_scan_s, [%kg_scan_p + " << size_off << "];\n";
    ctx.body << "    sub.u64 %kg_off, %kg_addr, %kg_scan_b;\n";
    if (!g.dyn_width_u64.empty()) {
        ctx.body << "    add.u64 %kg_tmp64, %kg_off, " << g.dyn_width_u64 << ";\n";
    } else if (!g.dyn_width_u32.empty()) {
        ctx.body << "    cvt.u64.u32 %kg_tmp64, " << g.dyn_width_u32 << ";\n";
        ctx.body << "    add.u64 %kg_tmp64, %kg_off, %kg_tmp64;\n";
    } else {
        ctx.body << "    add.u64 %kg_tmp64, %kg_off, " << g.width_bytes << ";\n";
    }
    ctx.body << "    setp.le.u64 %kg_ok, %kg_tmp64, %kg_scan_s;\n";
    ctx.body << "    setp.ge.u64 %kg_p2, %kg_tmp64, %kg_off;\n";
    ctx.body << "    and.pred %kg_ok, %kg_ok, %kg_p2;\n";
    ctx.body << done_lbl << ":\n";
    emit_align_guard();
}

void emit_global_arena_scan_check(EmitContext& ctx,
                                  int site_id,
                                  bool is_write,
                                  uint64_t width_bytes,
                                  bool allow_local_space,
                                  uint64_t req_align = 1,
                                  const std::string& dyn_width_u32 = "") {
    std::string gscan_lbl  = ctx.pfx + "_GSCAN_" + std::to_string(site_id);
    std::string bs_lbl     = ctx.pfx + "_ABS_" + std::to_string(site_id);
    std::string bsdone_lbl = ctx.pfx + "_ABSD_" + std::to_string(site_id);
    std::string modg_lbl   = ctx.pfx + "_MODG_" + std::to_string(site_id);
    std::string done_lbl   = ctx.pfx + "_ADONE_" + std::to_string(site_id);
    uint32_t size_off = is_write ? 16 : 8;
    ctx.body << "    setp.eq.u32 %kg_ok, 0, 1;\n";
    if (allow_local_space) {
        std::string nloc_lbl = ctx.pfx + "_NLOC_" + std::to_string(site_id);
        ctx.body << "    isspacep.local %kg_p, %kg_addr;\n";
        if (ctx.cfg.analysis.enable_local_checks) {
            ctx.body << "    @!%kg_p bra " << nloc_lbl << ";\n";
            ctx.body << "    cvta.to.local.u64 %kg_off, %kg_addr;\n";
            // Soundness: subtract each declared .local symbol base so generic pointers can NEVER
            // access ptxas register spill frames! If no .local symbols exist, %kg_ok remains false.
            for (const auto& ld : ctx.fn.local_decls) {
                if (ld.byte_size == 0) continue;
                ctx.body << "    mov.u64 %kg_scan_b, " << ld.name << ";\n";
                ctx.body << "    sub.u64 %kg_scan_s, %kg_off, %kg_scan_b;\n";
                ctx.body << "    add.u64 %kg_tmp64, %kg_scan_s, " << width_bytes << ";\n";
                ctx.body << "    setp.le.u64 %kg_p2, %kg_tmp64, " << ld.byte_size << ";\n";
                ctx.body << "    setp.ge.u64 %kg_p, %kg_tmp64, %kg_scan_s;\n";
                ctx.body << "    and.pred %kg_p2, %kg_p2, %kg_p;\n";
                ctx.body << "    or.pred %kg_ok, %kg_ok, %kg_p2;\n";
            }
            for (int cs = 0; cs < ctx.my_caller_local_slots; ++cs) {
                ctx.body << "    sub.u64 %kg_scan_s, %kg_off, %kg_cloc_b_" << cs << ";\n";
                ctx.body << "    add.u64 %kg_tmp64, %kg_scan_s, " << width_bytes << ";\n";
                ctx.body << "    setp.le.u64 %kg_p2, %kg_tmp64, %kg_cloc_s_" << cs << ";\n";
                ctx.body << "    setp.ge.u64 %kg_p, %kg_tmp64, %kg_scan_s;\n";
                ctx.body << "    and.pred %kg_p2, %kg_p2, %kg_p;\n";
                ctx.body << "    or.pred %kg_ok, %kg_ok, %kg_p2;\n";
            }
            ctx.body << "    bra " << done_lbl << ";\n";
            ctx.body << nloc_lbl << ":\n";
        } else {
            ctx.body << "    @%kg_p setp.eq.u32 %kg_ok, 0, 0;\n";
            ctx.body << "    @%kg_p bra " << done_lbl << ";\n";
        }
        if (!is_write) {
            std::string nconst_lbl = ctx.pfx + "_NCONST_" + std::to_string(site_id);
            ctx.body << "    isspacep.const %kg_p, %kg_addr;\n";
            ctx.body << "    @!%kg_p bra " << nconst_lbl << ";\n";
            ctx.body << "    cvta.to.const.u64 %kg_off, %kg_addr;\n";
            // Soundness: validate .const read against declared .const symbol bounds (never blind allow!)
            for (const auto& cd : ctx.all_const_decls) {
                ctx.body << "    mov.u64 %kg_scan_b, " << cd.name << ";\n";
                ctx.body << "    sub.u64 %kg_scan_s, %kg_off, %kg_scan_b;\n";
                ctx.body << "    add.u64 %kg_tmp64, %kg_scan_s, " << width_bytes << ";\n";
                ctx.body << "    setp.le.u64 %kg_p2, %kg_tmp64, " << cd.byte_size << ";\n";
                ctx.body << "    setp.ge.u64 %kg_p, %kg_tmp64, %kg_scan_s;\n";
                ctx.body << "    and.pred %kg_p2, %kg_p2, %kg_p;\n";
                ctx.body << "    or.pred %kg_ok, %kg_ok, %kg_p2;\n";
            }
            ctx.body << "    bra " << done_lbl << ";\n";
            ctx.body << nconst_lbl << ":\n";
        }
        ctx.body << "    isspacep.shared %kg_p, %kg_addr;\n";
        ctx.body << "    @!%kg_p bra " << gscan_lbl << ";\n";
        ctx.body << "    cvta.to.shared.u64 %kg_off, %kg_addr;\n";
        if (ctx.can_enumerate_user_shared) {
            bool loaded_dyn_lim = false;
            for (const auto& ur : ctx.user_shared_regions) {
                if (ur.is_extern && !loaded_dyn_lim) {
                    ctx.body << "    ld.global.nc.u32 %kg_slim, [%kg_ctx + " << ctx_off::SMEM_LIMIT << "];\n";
                    ctx.body << "    cvt.u64.u32 %kg_lim, %kg_slim;\n";
                    loaded_dyn_lim = true;
                }
                ctx.body << "    mov.u64 %kg_scan_b, " << ur.name << ";\n";
                ctx.body << "    sub.u64 %kg_scan_s, %kg_off, %kg_scan_b;\n";
                ctx.body << "    add.u64 %kg_tmp64, %kg_scan_s, " << width_bytes << ";\n";
                if (ur.is_extern) {
                    ctx.body << "    setp.le.u64 %kg_p2, %kg_tmp64, %kg_lim;\n";
                } else {
                    ctx.body << "    setp.le.u64 %kg_p2, %kg_tmp64, " << ur.byte_size << ";\n";
                }
                ctx.body << "    setp.ge.u64 %kg_p, %kg_tmp64, %kg_scan_s;\n";
                ctx.body << "    and.pred %kg_p2, %kg_p2, %kg_p;\n";
                ctx.body << "    or.pred %kg_ok, %kg_ok, %kg_p2;\n";
            }
        } else {
            emit_load_fallback_smem_limit_u32(ctx);
            ctx.body << "    cvt.u64.u32 %kg_lim, %kg_slim;\n";
            ctx.body << "    add.u64 %kg_tmp64, %kg_off, " << width_bytes << ";\n";
            ctx.body << "    setp.le.u64 %kg_ok, %kg_tmp64, %kg_lim;\n";
            ctx.body << "    setp.ge.u64 %kg_p2, %kg_tmp64, %kg_off;\n";
            ctx.body << "    and.pred %kg_ok, %kg_ok, %kg_p2;\n";
            emit_reject_kg_shared_overlap_u64(ctx, "%kg_off", "%kg_tmp64");
        }
        ctx.body << "    bra " << done_lbl << ";\n";
        ctx.body << gscan_lbl << ":\n";
    }
    ctx.body << "    ld.global.nc.u32 %kg_nreg, [%kg_ctx + " << ctx_off::NUM_REGIONS << "];\n";
    ctx.body << "    setp.eq.u32 %kg_p, %kg_nreg, 0;\n";
    ctx.body << "    @%kg_p bra " << modg_lbl << ";\n";
    ctx.body << "    ld.global.nc.u64 %kg_scan_p, [%kg_ctx + " << ctx_off::REGIONS_DPTR << "];\n";
    ctx.body << "    mov.u32 %kg_blo, 0;\n";
    ctx.body << "    mov.u32 %kg_bhi, %kg_nreg;\n";
    ctx.body << bs_lbl << ":\n";
    ctx.body << "    setp.ge.u32 %kg_p, %kg_blo, %kg_bhi;\n";
    ctx.body << "    @%kg_p bra " << bsdone_lbl << ";\n";
    ctx.body << "    add.u32 %kg_bmid, %kg_blo, %kg_bhi;\n";
    ctx.body << "    shr.u32 %kg_bmid, %kg_bmid, 1;\n";
    ctx.body << "    cvt.u64.u32 %kg_tmp64, %kg_bmid;\n";
    ctx.body << "    shl.b64 %kg_tmp64, %kg_tmp64, 5;\n";
    ctx.body << "    add.u64 %kg_tmp64, %kg_scan_p, %kg_tmp64;\n";
    ctx.body << "    ld.global.nc.u64 %kg_scan_b, [%kg_tmp64 + 0];\n";
    ctx.body << "    setp.le.u64 %kg_p, %kg_scan_b, %kg_addr;\n";
    ctx.body << "    @%kg_p add.u32 %kg_blo, %kg_bmid, 1;\n";
    ctx.body << "    @!%kg_p mov.u32 %kg_bhi, %kg_bmid;\n";
    ctx.body << "    bra " << bs_lbl << ";\n";
    ctx.body << bsdone_lbl << ":\n";
    ctx.body << "    setp.eq.u32 %kg_p, %kg_blo, 0;\n";
    ctx.body << "    @%kg_p bra " << modg_lbl << ";\n";
    ctx.body << "    sub.u32 %kg_i, %kg_blo, 1;\n";
    ctx.body << "    cvt.u64.u32 %kg_tmp64, %kg_i;\n";
    ctx.body << "    shl.b64 %kg_tmp64, %kg_tmp64, 5;\n";
    ctx.body << "    add.u64 %kg_scan_p, %kg_scan_p, %kg_tmp64;\n";
    ctx.body << "    ld.global.nc.u64 %kg_scan_b, [%kg_scan_p + 0];\n";
    ctx.body << "    ld.global.nc.u64 %kg_scan_s, [%kg_scan_p + " << size_off << "];\n";
    ctx.body << "    sub.u64 %kg_off, %kg_addr, %kg_scan_b;\n";
    if (!dyn_width_u32.empty()) {
        ctx.body << "    cvt.u64.u32 %kg_tmp64, " << dyn_width_u32 << ";\n";
        ctx.body << "    add.u64 %kg_tmp64, %kg_off, %kg_tmp64;\n";
    } else {
        ctx.body << "    add.u64 %kg_tmp64, %kg_off, " << width_bytes << ";\n";
    }
    ctx.body << "    setp.le.u64 %kg_ok, %kg_tmp64, %kg_scan_s;\n";
    ctx.body << "    setp.ge.u64 %kg_p2, %kg_tmp64, %kg_off;\n";
    ctx.body << "    and.pred %kg_ok, %kg_ok, %kg_p2;\n";
    ctx.body << modg_lbl << ":\n";
    if (!ctx.mod.module_global_decls.empty() && ctx.mod.module_global_decls.size() <= 16) {
        for (const auto& gd : ctx.mod.module_global_decls) {
            if (gd.is_extern || gd.byte_size == 0) continue;
            if (allow_local_space) {
                ctx.body << "    cvta.global.u64 %kg_scan_b, " << gd.name << ";\n";
            } else {
                ctx.body << "    mov.u64 %kg_scan_b, " << gd.name << ";\n";
            }
            ctx.body << "    sub.u64 %kg_off, %kg_addr, %kg_scan_b;\n";
            if (!dyn_width_u32.empty()) {
                ctx.body << "    cvt.u64.u32 %kg_tmp64, " << dyn_width_u32 << ";\n";
                ctx.body << "    add.u64 %kg_tmp64, %kg_off, %kg_tmp64;\n";
            } else {
                ctx.body << "    add.u64 %kg_tmp64, %kg_off, " << width_bytes << ";\n";
            }
            ctx.body << "    setp.le.u64 %kg_p2, %kg_tmp64, " << gd.byte_size << ";\n";
            ctx.body << "    setp.ge.u64 %kg_p, %kg_tmp64, %kg_off;\n";
            ctx.body << "    and.pred %kg_p2, %kg_p2, %kg_p;\n";
            ctx.body << "    or.pred %kg_ok, %kg_ok, %kg_p2;\n";
        }
    }
    ctx.body << done_lbl << ":\n";
    if (req_align > 1 && (req_align & (req_align - 1)) == 0) {
        ctx.body << "    and.b64 %kg_tmp64, %kg_addr, " << (req_align - 1) << ";\n";
        ctx.body << "    setp.eq.u64 %kg_p2, %kg_tmp64, 0;\n";
        ctx.body << "    and.pred %kg_ok, %kg_ok, %kg_p2;\n";
    }
}

void emit_guarded_mem_exec(EmitContext& ctx,
                           const PtxStmt& st,
                           bool is_load,
                           const std::string& bare_inst,
                           bool require_full_warp_conv = false) {
    const bool has_dst_regs = is_load || !st.mem.dst_regs.empty();
    if (st.mem.is_warp_collective) {
        if (require_full_warp_conv) {
            const int wcid = ctx.site_counter++;
            const std::string wcflt_lbl = ctx.pfx + "_MWCFLT_" + std::to_string(wcid);
            ctx.body << "    activemask.b32 %kg_amask;\n";
            ctx.body << "    setp.eq.u32 %kg_p2, %kg_amask, 4294967295;\n";
            if (st.guard_pred.empty()) {
                ctx.body << "    vote.sync.all.pred %kg_wok, %kg_ok, %kg_amask;\n";
                ctx.body << "    and.pred %kg_wok, %kg_wok, %kg_p2;\n";
                ctx.body << "    @%kg_wok " << bare_inst << "\n";
                if (has_dst_regs && !st.mem.is_wgmma) {
                    for (const auto& dr : st.mem.dst_regs) {
                        if (dr == "_") continue;
                        ctx.body << "    @!%kg_wok "
                                 << zero_init_instruction_for_reg(dr, ctx.fn, st.modifiers) << "\n";
                    }
                }
                ctx.body << "    @!%kg_p2 bra " << wcflt_lbl << ";\n";
            } else {
                ctx.body << "    vote.sync.all.pred %kg_wok, %kg_orig, %kg_amask;\n";
                ctx.body << "    and.pred %kg_p2, %kg_p2, %kg_wok;\n";
                ctx.body << "    not.pred %kg_wok, %kg_orig;\n";
                ctx.body << "    or.pred %kg_wok, %kg_wok, %kg_ok;\n";
                ctx.body << "    vote.sync.all.pred %kg_wok, %kg_wok, %kg_amask;\n";
                ctx.body << "    and.pred %kg_wok, %kg_wok, %kg_orig;\n";
                ctx.body << "    and.pred %kg_wok, %kg_wok, %kg_p2;\n";
                ctx.body << "    @%kg_wok " << bare_inst << "\n";
                if (has_dst_regs && !st.mem.is_wgmma) {
                    for (const auto& dr : st.mem.dst_regs) {
                        if (dr == "_") continue;
                        ctx.body << "    @!%kg_wok "
                                 << zero_init_instruction_for_reg(dr, ctx.fn, st.modifiers) << "\n";
                    }
                }
                ctx.body << "    not.pred %kg_p2, %kg_p2;\n";
                ctx.body << "    and.pred %kg_p2, %kg_orig, %kg_p2;\n";
                ctx.body << "    @%kg_p2 bra " << wcflt_lbl << ";\n";
            }
            ctx.cold << wcflt_lbl << ":\n";
            if (!ctx.ctx_reload_inst.empty()) ctx.cold << ctx.ctx_reload_inst;
            if (ctx.use_atomic_free_fault) {
                ctx.cold << "    st.global.u8 [%kg_ctx + " << (ctx_off::FAULT_FLAGS + 4u) << "], 1;\n";
                ctx.cold << "    st.global.u32 [%kg_ctx + " << ctx_off::FAULT_COUNT << "], 1;\n";
            } else {
                ctx.cold << "    atom.global.or.b32 %kg_tmp32, [%kg_ctx + " << ctx_off::FAULT_BITMAP
                         << "], " << KG_FAULT_BARRIER_DIVERGENT << ";\n";
                ctx.cold << "    atom.global.add.u32 %kg_tmp32, [%kg_ctx + " << ctx_off::FAULT_COUNT << "], 1;\n";
            }
            ctx.cold << "    st.global.cg.u32 [%kg_ctx + " << ctx_off::ABORT_FLAG << "], 1;\n";
            emit_set_local_abort_flags(ctx, ctx.cold);
            ctx.cold << "    bra " << ctx.safe_exit << ";\n";
            return;
        }
        if (st.guard_pred.empty()) {
            ctx.body << "    activemask.b32 %kg_amask;\n";
            ctx.body << "    vote.sync.all.pred %kg_wok, %kg_ok, %kg_amask;\n";
            ctx.body << "    @%kg_wok " << bare_inst << "\n";
        } else {
            ctx.body << "    not.pred %kg_wok, %kg_orig;\n";
            ctx.body << "    or.pred %kg_wok, %kg_wok, %kg_ok;\n";
            ctx.body << "    activemask.b32 %kg_amask;\n";
            ctx.body << "    vote.sync.all.pred %kg_wok, %kg_wok, %kg_amask;\n";
            ctx.body << "    and.pred %kg_wok, %kg_wok, %kg_orig;\n";
            ctx.body << "    @%kg_wok " << bare_inst << "\n";
        }
        if (has_dst_regs && !st.mem.is_wgmma) {
            for (const auto& dr : st.mem.dst_regs) {
                if (dr == "_") continue;
                ctx.body << "    @!%kg_wok "
                         << zero_init_instruction_for_reg(dr, ctx.fn, st.modifiers) << "\n";
            }
        }
    } else {
        ctx.body << "    @%kg_eff " << bare_inst << "\n";
        if (has_dst_regs) {
            for (const auto& dr : st.mem.dst_regs) {
                if (dr == "_") continue;
                ctx.body << "    @%kg_p "
                         << zero_init_instruction_for_reg(dr, ctx.fn, st.modifiers) << "\n";
            }
        }
    }
}

void emit_cp_async_instruction(EmitContext& ctx,
                               const PtxStmt& st,
                               const MemAccessPlan& plan,
                               MemCheckDecision dec) {
    const bool eff_check_sh = plan.check_cp_dst_shared || (ctx.force_dynamic_for_sace && plan.cp_dst_sace_precond);
    const bool eff_check_gl = plan.check_cp_src_global || (ctx.force_dynamic_for_sace && plan.cp_src_sace_precond);
    const bool eff_check_mbar = plan.check_cp_mbar_shared;
    if (!eff_check_sh && !eff_check_gl && !eff_check_mbar) {
        ctx.body << st.raw_line << "\n";
        return;
    }
    int64_t dummy_cp_sz = 0;
    const std::string dyn_cp_sz = (st.mem.is_cp_bulk && !st.mem.cp_size_operand.empty() &&
                                   !parse_ptx_int64(st.mem.cp_size_operand, dummy_cp_sz))
                                      ? st.mem.cp_size_operand
                                      : "";
    const bool cp_gl_write = st.mem.is_cp_s2g;
    const uint32_t cp_gl_fbit = cp_gl_write ? KG_FAULT_GLOBAL_WRITE_OOB : KG_FAULT_GLOBAL_READ_OOB;
    const std::string& bare_inst = st.bare_instruction;

    ctx.body << "    setp.eq.u32 %kg_sh_ok, 0, 0;\n";
    if (eff_check_sh) {
        int sh_site = ctx.site_counter++;
        if (!ctx.cfg.clamping_only_sfi) prepare_bb_fault_kind(ctx, KG_FAULT_SHARED_OOB, false, false);
        emit_shared_bounds_check_into_ok(ctx, st, plan);
        ctx.body << "    mov.pred %kg_sh_ok, %kg_ok;\n";
        emit_orig_pred_combine(ctx, st);
        if (!ctx.cfg.clamping_only_sfi) {
            record_bb_fault(ctx, sh_site, KG_FAULT_SHARED_OOB, false, false);
        }
    }
    if (eff_check_mbar) {
        int mb_site = ctx.site_counter++;
        if (!ctx.cfg.clamping_only_sfi) prepare_bb_fault_kind(ctx, KG_FAULT_SHARED_OOB, false, false);
        SharedRangeSpec mbr;
        mbr.base_reg = st.mem.cp_mbar_reg;
        mbr.base_is_symbol = st.mem.cp_mbar_is_symbol;
        mbr.const_offset = st.mem.cp_mbar_offset;
        mbr.space = PtxSpace::Shared;
        mbr.access_bytes = 8u;
        mbr.req_sh_align = 8u;
        mbr.known_sym = plan.cp_mbar_symbol;
        mbr.known_static_size = plan.cp_mbar_static_size;
        emit_shared_range_check_into_ok(ctx, mbr);
        ctx.body << "    and.pred %kg_sh_ok, %kg_sh_ok, %kg_ok;\n";
        emit_orig_pred_combine(ctx, st);
        if (!ctx.cfg.clamping_only_sfi) {
            record_bb_fault(ctx, mb_site, KG_FAULT_SHARED_OOB, false, false);
        }
    }
    if (eff_check_gl) {
        int gl_site = ctx.site_counter++;
        if (!ctx.cfg.clamping_only_sfi) prepare_bb_fault_kind(ctx, cp_gl_fbit, true, false);
        if (st.mem.cp_src_offset != 0) {
            ctx.body << "    add.s64 %kg_addr, " << st.mem.cp_src_reg << ", " << st.mem.cp_src_offset << ";\n";
        } else {
            ctx.body << "    mov.u64 %kg_addr, " << st.mem.cp_src_reg << ";\n";
        }
        const bool has_nonbulk_src_sz = !st.mem.is_cp_bulk && !st.mem.cp_src_size_operand.empty();
        int64_t const_src_sz = 0;
        const bool src_sz_is_const = has_nonbulk_src_sz && parse_ptx_int64(st.mem.cp_src_size_operand, const_src_sz);
        if (has_nonbulk_src_sz && src_sz_is_const) {
            if (const_src_sz < 0 || const_src_sz > static_cast<int64_t>(st.mem.access_bytes)) {
                ctx.body << "    setp.eq.u32 %kg_ok, 0, 1;\n";
            } else if (const_src_sz == 0) {
                ctx.body << "    setp.eq.u32 %kg_ok, 0, 0;\n";
            } else {
                uint64_t eff_w = static_cast<uint64_t>(const_src_sz);
                if ((dec == MemCheckDecision::DynamicProvenanceCheck || ctx.force_dynamic_for_sace) &&
                    plan.ptr_param_index >= 0) {
                    emit_global_provenance_check(
                        ctx, GlobalCheckSpec{plan.ptr_param_index, cp_gl_write, eff_w, gl_site, st.mem.access_bytes, "", ""});
                } else {
                    emit_global_arena_scan_check(ctx, gl_site, cp_gl_write, eff_w, false, st.mem.access_bytes);
                }
            }
        } else if (has_nonbulk_src_sz) {
            const std::string& sz_op = st.mem.cp_src_size_operand;
            if (plan.cp_src_size_exact_or_zero) {
                if ((dec == MemCheckDecision::DynamicProvenanceCheck || ctx.force_dynamic_for_sace) &&
                    plan.ptr_param_index >= 0) {
                    emit_global_provenance_check(
                        ctx, GlobalCheckSpec{plan.ptr_param_index, cp_gl_write, st.mem.access_bytes, gl_site, st.mem.access_bytes, "", ""});
                } else {
                    emit_global_arena_scan_check(ctx, gl_site, cp_gl_write, st.mem.access_bytes, false, st.mem.access_bytes);
                }
                ctx.body << "    setp.eq.u32 %kg_p2, " << sz_op << ", 0;\n";
                ctx.body << "    or.pred %kg_ok, %kg_ok, %kg_p2;\n";
            } else {
                if ((dec == MemCheckDecision::DynamicProvenanceCheck || ctx.force_dynamic_for_sace) &&
                    plan.ptr_param_index >= 0) {
                    emit_global_provenance_check(
                        ctx, GlobalCheckSpec{plan.ptr_param_index, cp_gl_write, st.mem.access_bytes, gl_site, st.mem.access_bytes, sz_op, ""});
                } else {
                    emit_global_arena_scan_check(ctx, gl_site, cp_gl_write, st.mem.access_bytes, false, st.mem.access_bytes, sz_op);
                }
                ctx.body << "    setp.le.u32 %kg_p2, " << sz_op << ", " << st.mem.access_bytes << ";\n";
                ctx.body << "    and.pred %kg_ok, %kg_ok, %kg_p2;\n";
                ctx.body << "    setp.eq.u32 %kg_p2, " << sz_op << ", 0;\n";
                ctx.body << "    or.pred %kg_ok, %kg_ok, %kg_p2;\n";
            }
        } else {
            const uint32_t cp_gl_align = st.mem.is_cp_bulk ? 16u : st.mem.access_bytes;
            if ((dec == MemCheckDecision::DynamicProvenanceCheck || ctx.force_dynamic_for_sace) &&
                plan.ptr_param_index >= 0) {
                emit_global_provenance_check(
                    ctx, GlobalCheckSpec{plan.ptr_param_index, cp_gl_write, st.mem.access_bytes, gl_site, cp_gl_align, dyn_cp_sz, ""});
            } else {
                emit_global_arena_scan_check(ctx, gl_site, cp_gl_write, st.mem.access_bytes, false, cp_gl_align, dyn_cp_sz);
            }
            if (st.mem.is_cp_bulk && !dyn_cp_sz.empty()) {
                ctx.body << "    and.b32 %kg_tmp32, " << dyn_cp_sz << ", 15;\n";
                ctx.body << "    setp.eq.u32 %kg_p2, %kg_tmp32, 0;\n";
                ctx.body << "    and.pred %kg_ok, %kg_ok, %kg_p2;\n";
            }
        }
        emit_orig_pred_combine(ctx, st);
        ctx.body << "    and.pred %kg_eff, %kg_eff, %kg_sh_ok;\n";
        ctx.body << "    @%kg_eff " << bare_inst << "\n";
        if (!ctx.cfg.clamping_only_sfi) {
            record_bb_fault(ctx, gl_site, cp_gl_fbit, true, false);
        }
    } else {
        ctx.body << "    mov.pred %kg_ok, %kg_sh_ok;\n";
        if (st.mem.is_cp_bulk && !dyn_cp_sz.empty()) {
            int bulk_sz_site = ctx.site_counter++;
            if (!ctx.cfg.clamping_only_sfi) prepare_bb_fault_kind(ctx, KG_FAULT_SHARED_OOB, false, false);
            ctx.body << "    and.b32 %kg_tmp32, " << dyn_cp_sz << ", 15;\n";
            ctx.body << "    setp.eq.u32 %kg_p2, %kg_tmp32, 0;\n";
            ctx.body << "    and.pred %kg_ok, %kg_ok, %kg_p2;\n";
            emit_orig_pred_combine(ctx, st);
            ctx.body << "    @%kg_eff " << bare_inst << "\n";
            if (!ctx.cfg.clamping_only_sfi) {
                record_bb_fault(ctx, bulk_sz_site, KG_FAULT_SHARED_OOB, false, false);
            }
        } else {
            emit_orig_pred_combine(ctx, st);
            ctx.body << "    @%kg_eff " << bare_inst << "\n";
        }
    }
}

} // namespace

void flush_bb_fault(EmitContext& ctx) {
    if (!ctx.pending_bb.active) return;
    int fid_site = ctx.pending_bb.first_site_id;
    std::string cont_lbl = ctx.pfx + "_BBCONT_" + std::to_string(fid_site);
    std::string fsite_lbl = ctx.pfx + "_BBFSITE_" + std::to_string(fid_site);
    if (ctx.bdepth > 0) {
        // Inside nested `{ ... }` PTX scope: labels defined inside `{ ... }` are lexically
        // scoped and unreachable from function-bottom `cold`, so emit inline inside this scope!
        ctx.body << "    @!%kg_bbf bra " << cont_lbl << ";\n";
        emit_cold_fault_impl(ctx, ctx.body, fsite_lbl, fid_site, ctx.pending_bb.fault_bit,
                             ctx.pending_bb.check_reward_tamper, cont_lbl,
                             ctx.pending_bb.check_generic_shared, /*use_bbf_regs=*/true);
        ctx.body << cont_lbl << ":\n";
    } else {
        ctx.body << "    @%kg_bbf bra " << fsite_lbl << ";\n";
        ctx.body << cont_lbl << ":\n";
        emit_cold_fault_impl(ctx, ctx.cold, fsite_lbl, fid_site, ctx.pending_bb.fault_bit,
                             ctx.pending_bb.check_reward_tamper, cont_lbl,
                             ctx.pending_bb.check_generic_shared, /*use_bbf_regs=*/true);
    }
    ctx.pending_bb = PendingBbFault{};
}

void emit_memory_instruction(EmitContext& ctx, const PtxStmt& st, bool wcoll_guard_here) {
    auto mit = ctx.ana.mem_plans.find(st.id);
    if (mit == ctx.ana.mem_plans.end()) {
        ctx.body << format_stmt_with_label_suffix(st, ctx.fn_labels, ctx.label_suffix) << "\n";
        return;
    }

    const auto& plan = mit->second;
    MemCheckDecision dec = plan.decision;
    if (ctx.force_dynamic_for_sace && dec == MemCheckDecision::EliminatedStaticAffine) {
        dec = MemCheckDecision::DynamicProvenanceCheck;
    }

    if (st.mem.kind != PtxMemKind::CpAsync &&
        (dec == MemCheckDecision::SkipNonTracked ||
         dec == MemCheckDecision::EliminatedStaticAffine ||
         dec == MemCheckDecision::EliminatedStaticShared ||
         dec == MemCheckDecision::EliminatedStaticLocal ||
         dec == MemCheckDecision::EliminatedStaticConst)) {
        if (wcoll_guard_here && st.mem.is_warp_collective) {
            ctx.body << "    setp.eq.u32 %kg_ok, 0, 0;\n";
            if (!st.guard_pred.empty()) {
                if (st.guard_negated) {
                    ctx.body << "    not.pred %kg_orig, " << st.guard_pred << ";\n";
                } else {
                    ctx.body << "    mov.pred %kg_orig, " << st.guard_pred << ";\n";
                }
            }
            emit_guarded_mem_exec(ctx, st, (st.mem.kind == PtxMemKind::Load), st.bare_instruction,
                                  /*require_full_warp_conv=*/true);
        } else {
            ctx.body << st.raw_line << "\n";
        }
        return;
    }

    const std::string& bare_inst = st.bare_instruction;
    const bool is_write = (st.mem.kind == PtxMemKind::Store ||
                           st.mem.kind == PtxMemKind::Atomic ||
                           st.mem.kind == PtxMemKind::Reduce);
    const bool is_load = (st.mem.kind == PtxMemKind::Load);

    if (dec == MemCheckDecision::EliminatedCoalesced && plan.coalesced_leader_stmt >= 0 &&
        !ctx.force_dynamic_for_sace && !ctx.cfg.clamping_only_sfi) {
        std::string cg_pred = "%kg_cg_" + std::to_string(plan.coalesced_leader_stmt);
        std::string cg_flt  = "%kg_cgf_" + std::to_string(plan.coalesced_leader_stmt);
        ctx.body << "    @" << cg_pred << " " << bare_inst << "\n";
        if (is_load) {
            for (const auto& dr : st.mem.dst_regs) {
                ctx.body << "    @" << cg_flt << " "
                         << zero_init_instruction_for_reg(dr, ctx.fn, st.modifiers) << "\n";
            }
        }
        return;
    }

    // Constant Memory Dynamic Check (.const)
    if (plan.space == PtxSpace::Const) {
        int site_id = ctx.site_counter++;
        uint32_t fbit = is_write ? KG_FAULT_GLOBAL_WRITE_OOB : KG_FAULT_GLOBAL_READ_OOB;
        if (!ctx.cfg.clamping_only_sfi) prepare_bb_fault_kind(ctx, fbit, false, false);

        emit_const_bounds_check_into_ok(ctx, st, plan, is_write);
        emit_orig_pred_combine(ctx, st);
        emit_guarded_mem_exec(ctx, st, is_load, bare_inst);
        if (!ctx.cfg.clamping_only_sfi) {
            record_bb_fault(ctx, site_id, fbit, false, false);
        }
        return;
    }

    // Local Stack Dynamic Check (.local)
    if (plan.space == PtxSpace::Local) {
        int site_id = ctx.site_counter++;
        if (!ctx.cfg.clamping_only_sfi) prepare_bb_fault_kind(ctx, KG_FAULT_LOCAL_OOB, false, false);

        emit_local_bounds_check_into_ok(ctx, st, plan);
        emit_orig_pred_combine(ctx, st);
        emit_guarded_mem_exec(ctx, st, is_load, bare_inst);
        if (!ctx.cfg.clamping_only_sfi) {
            record_bb_fault(ctx, site_id, KG_FAULT_LOCAL_OOB, false, false);
        }
        return;
    }

    // Shared Memory Dynamic Check (F3)
    if (plan.space == PtxSpace::Shared) {
        if (ctx.cfg.clamping_only_sfi && !st.mem.is_wgmma && !st.mem.is_tma_tensor &&
            !st.mem.base_is_symbol && !is_reg_64bit(st.mem.base_reg, ctx.fn)) {
            if (st.mem.const_offset != 0) {
                ctx.body << "    add.s32 %kg_soff, " << st.mem.base_reg << ", " << st.mem.const_offset << ";\n";
            } else {
                ctx.body << "    mov.u32 %kg_soff, " << st.mem.base_reg << ";\n";
            }
            if (!plan.shared_symbol.empty()) {
                ctx.body << "    mov.u32 %kg_sbase, " << plan.shared_symbol << ";\n";
                ctx.body << "    sub.u32 %kg_soff, %kg_soff, %kg_sbase;\n";
            } else {
                ctx.body << "    mov.u32 %kg_sbase, 0;\n";
            }
            if (plan.shared_static_size > 0) {
                ctx.body << "    mov.u32 %kg_slim, " << plan.shared_static_size << ";\n";
            } else {
                ctx.body << "    ld.global.nc.u32 %kg_slim, [%kg_ctx + " << ctx_off::SMEM_LIMIT << "];\n";
                if (ctx.fn.is_entry) {
                    if (ctx.fn_static_smem_total > 0) {
                        ctx.body << "    max.u32 %kg_slim, %kg_slim, " << ctx.fn_static_smem_total << ";\n";
                    }
                } else {
                    ctx.body << "    ld.global.nc.u32 %kg_tmp32, [%kg_ctx + " << ctx_off::ENTRY_STATIC_SMEM_BYTES << "];\n";
                    if (ctx.fn_static_smem_total > 0) {
                        ctx.body << "    max.u32 %kg_tmp32, %kg_tmp32, " << ctx.fn_static_smem_total << ";\n";
                    }
                    ctx.body << "    max.u32 %kg_slim, %kg_slim, %kg_tmp32;\n";
                }
            }
            ctx.body << "    setp.ge.u32 %kg_ok, %kg_slim, " << st.mem.access_bytes << ";\n";
            ctx.body << "    sub.u32 %kg_tmp32, %kg_slim, " << st.mem.access_bytes << ";\n";
            ctx.body << "    min.u32 %kg_soff, %kg_soff, %kg_tmp32;\n";
            ctx.body << "    max.u32 %kg_soff, %kg_soff, 0;\n";
            ctx.body << "    add.u32 %kg_soff, %kg_soff, %kg_sbase;\n";
            if (st.mem.access_bytes > 1 && (st.mem.access_bytes & (st.mem.access_bytes - 1)) == 0) {
                ctx.body << "    and.b32 %kg_tmp32, %kg_soff, " << (st.mem.access_bytes - 1) << ";\n";
                ctx.body << "    sub.u32 %kg_soff, %kg_soff, %kg_tmp32;\n";
            }
            emit_orig_pred_combine(ctx, st);
            emit_guarded_mem_exec(ctx, st, is_load, replace_first_mem_bracket(bare_inst, "%kg_soff"), wcoll_guard_here);
            return;
        }

        int site_id = ctx.site_counter++;
        if (!ctx.cfg.clamping_only_sfi) prepare_bb_fault_kind(ctx, KG_FAULT_SHARED_OOB, false, false);

        emit_shared_bounds_check_into_ok(ctx, st, plan);
        emit_orig_pred_combine(ctx, st);
        emit_guarded_mem_exec(ctx, st, is_load, bare_inst, wcoll_guard_here);
        if (!ctx.cfg.clamping_only_sfi) {
            record_bb_fault(ctx, site_id, KG_FAULT_SHARED_OOB, false, false);
        }
        return;
    }

    // cp.async & Hopper cp.async.bulk Dual-Space Check (Shared + [mbar] + Optional Global)
    if (st.mem.kind == PtxMemKind::CpAsync) {
        emit_cp_async_instruction(ctx, st, plan, dec);
        return;
    }

    // Global Memory Dynamic Check
    int site_id = ctx.site_counter++;
    uint32_t fbit = is_write ? KG_FAULT_GLOBAL_WRITE_OOB : KG_FAULT_GLOBAL_READ_OOB;

    auto cgit = ctx.ana.coalesced_groups.find(st.id);
    bool is_cg_leader = (!ctx.force_dynamic_for_sace &&
                         !ctx.cfg.clamping_only_sfi &&
                         cgit != ctx.ana.coalesced_groups.end() &&
                         dec == MemCheckDecision::DynamicProvenanceCheck &&
                         plan.ptr_param_index >= 0);

    if (is_cg_leader) {
        prepare_bb_fault_kind(ctx, fbit, true, false);
        const auto& grp = cgit->second;
        if (grp.is_strided_chain) {
            ctx.body << "    mov.u64 %kg_addr, " << grp.base_reg << ";\n";
            if (ctx.hoisted_ptr_params.count(plan.ptr_param_index) > 0) {
                std::string base_r = "%kg_base_" + std::to_string(plan.ptr_param_index);
                std::string size_r = (is_write ? "%kg_wsize_" : "%kg_rsize_") + std::to_string(plan.ptr_param_index);
                ctx.body << "    sub.u64 %kg_off, %kg_addr, " << base_r << ";\n";
                ctx.body << "    mul.lo.u64 %kg_tmp64, " << grp.stride_reg << ", " << grp.max_stride_steps << ";\n";
                ctx.body << "    add.u64 %kg_tmp64, %kg_tmp64, " << grp.access_bytes << ";\n";
                ctx.body << "    add.u64 %kg_lim, %kg_off, %kg_tmp64;\n";
                ctx.body << "    setp.le.u64 %kg_ok, %kg_lim, " << size_r << ";\n";
                ctx.body << "    setp.ge.u64 %kg_p2, %kg_lim, %kg_off;\n";
                ctx.body << "    and.pred %kg_ok, %kg_ok, %kg_p2;\n";
                ctx.body << "    setp.lt.u64 %kg_p2, " << grp.stride_reg << ", 4294967296;\n";
                ctx.body << "    and.pred %kg_ok, %kg_ok, %kg_p2;\n";
                if (grp.access_bytes > 1 && (grp.access_bytes & (grp.access_bytes - 1)) == 0) {
                    ctx.body << "    or.b64 %kg_tmp64, %kg_addr, " << grp.stride_reg << ";\n";
                    ctx.body << "    and.b64 %kg_tmp64, %kg_tmp64, " << (grp.access_bytes - 1) << ";\n";
                    ctx.body << "    setp.eq.u64 %kg_p2, %kg_tmp64, 0;\n";
                    ctx.body << "    and.pred %kg_ok, %kg_ok, %kg_p2;\n";
                }
            } else {
                ctx.body << "    mul.lo.u64 %kg_rb, " << grp.stride_reg << ", " << grp.max_stride_steps << ";\n";
                ctx.body << "    add.u64 %kg_rb, %kg_rb, " << grp.access_bytes << ";\n";
                emit_global_provenance_check(
                    ctx, GlobalCheckSpec{plan.ptr_param_index, is_write, 0, site_id, grp.access_bytes, "", "%kg_rb"});
                ctx.body << "    setp.lt.u64 %kg_p2, " << grp.stride_reg << ", 4294967296;\n";
                ctx.body << "    and.pred %kg_ok, %kg_ok, %kg_p2;\n";
                if (grp.access_bytes > 1 && (grp.access_bytes & (grp.access_bytes - 1)) == 0) {
                    ctx.body << "    and.b64 %kg_tmp64, " << grp.stride_reg << ", " << (grp.access_bytes - 1) << ";\n";
                    ctx.body << "    setp.eq.u64 %kg_p2, %kg_tmp64, 0;\n";
                    ctx.body << "    and.pred %kg_ok, %kg_ok, %kg_p2;\n";
                }
            }
        } else {
            int64_t span = grp.max_end_offset - grp.min_offset;
            if (grp.min_offset != 0) {
                ctx.body << "    add.s64 %kg_addr, " << grp.base_reg << ", " << grp.min_offset << ";\n";
            } else {
                ctx.body << "    mov.u64 %kg_addr, " << grp.base_reg << ";\n";
            }
            uint64_t req_al = std::max<uint64_t>(st.mem.access_bytes, grp.access_bytes);
            emit_global_provenance_check(
                ctx, GlobalCheckSpec{plan.ptr_param_index, is_write, static_cast<uint64_t>(span), site_id, req_al, "", ""});
        }
        emit_orig_pred_combine(ctx, st);
        std::string cg_pred = "%kg_cg_" + std::to_string(st.id);
        std::string cg_flt  = "%kg_cgf_" + std::to_string(st.id);
        ctx.body << "    mov.pred " << cg_pred << ", %kg_eff;\n";
        ctx.body << "    mov.pred " << cg_flt << ", %kg_p;\n";
        ctx.body << "    @" << cg_pred << " " << bare_inst << "\n";
        if (is_load) {
            for (const auto& dr : st.mem.dst_regs) {
                ctx.body << "    @" << cg_flt << " "
                         << zero_init_instruction_for_reg(dr, ctx.fn, st.modifiers) << "\n";
            }
        }
        record_bb_fault(ctx, site_id, fbit, true, false);
        return;
    }

    if (!ctx.cfg.clamping_only_sfi) {
        prepare_bb_fault_kind(ctx, fbit, true, (st.mem.space == PtxSpace::Generic));
    }

    if (st.mem.base_is_symbol) {
        ctx.body << "    mov.u64 %kg_addr, " << st.mem.base_reg << ";\n";
        if (st.mem.const_offset != 0) {
            ctx.body << "    add.s64 %kg_addr, %kg_addr, " << st.mem.const_offset << ";\n";
        }
    } else {
        if (st.mem.const_offset != 0) {
            ctx.body << "    add.s64 %kg_addr, " << st.mem.base_reg << ", " << st.mem.const_offset << ";\n";
        } else {
            ctx.body << "    mov.u64 %kg_addr, " << st.mem.base_reg << ";\n";
        }
    }

    if (ctx.cfg.clamping_only_sfi) {
        if (dec == MemCheckDecision::DynamicProvenanceCheck && plan.ptr_param_index >= 0 &&
            ctx.hoisted_ptr_params.count(plan.ptr_param_index) > 0) {
            std::string base_r = "%kg_base_" + std::to_string(plan.ptr_param_index);
            std::string size_r = (is_write ? "%kg_wsize_" : "%kg_rsize_") + std::to_string(plan.ptr_param_index);
            ctx.body << "    setp.ge.u64 %kg_ok, " << size_r << ", " << st.mem.access_bytes << ";\n";
            ctx.body << "    sub.u64 %kg_tmp64, " << size_r << ", " << st.mem.access_bytes << ";\n";
            ctx.body << "    add.u64 %kg_lim, " << base_r << ", %kg_tmp64;\n";
            ctx.body << "    min.u64 %kg_addr, %kg_addr, %kg_lim;\n";
            ctx.body << "    max.u64 %kg_addr, %kg_addr, " << base_r << ";\n";
            if (st.mem.access_bytes > 1 && (st.mem.access_bytes & (st.mem.access_bytes - 1)) == 0) {
                ctx.body << "    and.b64 %kg_tmp64, %kg_addr, " << (st.mem.access_bytes - 1) << ";\n";
                ctx.body << "    sub.u64 %kg_addr, %kg_addr, %kg_tmp64;\n";
                ctx.body << "    max.u64 %kg_addr, %kg_addr, " << base_r << ";\n";
            }
        } else {
            bool allow_local = (st.mem.space == PtxSpace::Generic);
            emit_global_arena_scan_check(ctx, site_id, is_write, st.mem.access_bytes, allow_local, 1);
            ctx.body << "    setp.ge.u64 %kg_p2, %kg_scan_s, " << st.mem.access_bytes << ";\n";
            ctx.body << "    @%kg_p2 sub.u64 %kg_tmp64, %kg_scan_s, " << st.mem.access_bytes << ";\n";
            ctx.body << "    @%kg_p2 add.u64 %kg_lim, %kg_scan_b, %kg_tmp64;\n";
            ctx.body << "    @%kg_p2 min.u64 %kg_addr, %kg_addr, %kg_lim;\n";
            ctx.body << "    @%kg_p2 max.u64 %kg_addr, %kg_addr, %kg_scan_b;\n";
            ctx.body << "    mov.pred %kg_ok, %kg_p2;\n";
            if (st.mem.access_bytes > 1 && (st.mem.access_bytes & (st.mem.access_bytes - 1)) == 0) {
                ctx.body << "    @%kg_ok and.b64 %kg_tmp64, %kg_addr, " << (st.mem.access_bytes - 1) << ";\n";
                ctx.body << "    @%kg_ok sub.u64 %kg_addr, %kg_addr, %kg_tmp64;\n";
                ctx.body << "    @%kg_ok max.u64 %kg_addr, %kg_addr, %kg_scan_b;\n";
            }
        }
        emit_orig_pred_combine(ctx, st);
        emit_guarded_mem_exec(ctx, st, is_load, replace_first_mem_bracket(bare_inst, "%kg_addr"));
        return;
    }

    if (!plan.global_symbol.empty() && plan.global_static_size > 0) {
        // Static module-defined .global variable bounds check
        if (st.mem.space == PtxSpace::Generic) {
            ctx.body << "    cvta.global.u64 %kg_scan_b, " << plan.global_symbol << ";\n";
        } else {
            ctx.body << "    mov.u64 %kg_scan_b, " << plan.global_symbol << ";\n";
        }
        ctx.body << "    sub.u64 %kg_off, %kg_addr, %kg_scan_b;\n";
        ctx.body << "    add.u64 %kg_tmp64, %kg_off, " << st.mem.access_bytes << ";\n";
        ctx.body << "    setp.le.u64 %kg_ok, %kg_tmp64, " << plan.global_static_size << ";\n";
        ctx.body << "    setp.ge.u64 %kg_p2, %kg_tmp64, %kg_off;\n";
        ctx.body << "    and.pred %kg_ok, %kg_ok, %kg_p2;\n";
        if (st.mem.access_bytes > 1 && (st.mem.access_bytes & (st.mem.access_bytes - 1)) == 0) {
            ctx.body << "    and.b64 %kg_tmp64, %kg_addr, " << (st.mem.access_bytes - 1) << ";\n";
            ctx.body << "    setp.eq.u64 %kg_p2, %kg_tmp64, 0;\n";
            ctx.body << "    and.pred %kg_ok, %kg_ok, %kg_p2;\n";
        }
    } else if (dec == MemCheckDecision::DynamicProvenanceCheck && plan.ptr_param_index >= 0) {
        emit_global_provenance_check(
            ctx, GlobalCheckSpec{plan.ptr_param_index, is_write, st.mem.access_bytes, site_id, st.mem.access_bytes, "", ""});
    } else {
        bool allow_local = (st.mem.space == PtxSpace::Generic);
        emit_global_arena_scan_check(ctx, site_id, is_write, st.mem.access_bytes, allow_local, st.mem.access_bytes);
    }

    emit_orig_pred_combine(ctx, st);
    emit_guarded_mem_exec(ctx, st, is_load, bare_inst, wcoll_guard_here);
    record_bb_fault(ctx, site_id, fbit, true, (st.mem.space == PtxSpace::Generic));
}

} // namespace kernelguard
