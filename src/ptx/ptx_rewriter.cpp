#include "kernelguard/ptx_rewriter.hpp"
#include "ptx_analysis_internal.hpp"
#include "ptx_precondition.hpp"

#include <algorithm>
#include <chrono>
#include <sstream>
#include <unordered_map>
#include <unordered_set>

namespace kernelguard {

namespace {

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

constexpr int KG_MAX_CALLER_LOCAL_SLOTS = 4;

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

struct KgSharedRegion {
    std::string name;
    uint32_t byte_size = 0;
};

struct UserSharedRegion {
    std::string name;
    bool is_extern = false;
    uint64_t byte_size = 0;
};

bool is_ptx_ident_start_ch(char c) {
    unsigned char uc = static_cast<unsigned char>(c);
    return std::isalpha(uc) || c == '_' || c == '%' || c == '$';
}

bool is_ptx_ident_body_ch(char c) {
    unsigned char uc = static_cast<unsigned char>(c);
    return std::isalnum(uc) || c == '_' || c == '$' || c == '%';
}

bool find_reserved_namespace_token(const std::string& ptx_source, std::string& offending_token) {
    const size_t n = ptx_source.size();
    size_t i = 0;
    while (i < n) {
        char c = ptx_source[i];
        if (c == '/' && i + 1 < n && ptx_source[i + 1] == '/') {
            i += 2;
            while (i < n && ptx_source[i] != '\n') ++i;
            continue;
        }
        if (c == '/' && i + 1 < n && ptx_source[i + 1] == '*') {
            i += 2;
            while (i + 1 < n && !(ptx_source[i] == '*' && ptx_source[i + 1] == '/')) ++i;
            i = (i + 1 < n) ? (i + 2) : n;
            continue;
        }
        if (c == '"') {
            ++i;
            while (i < n) {
                if (ptx_source[i] == '\\' && i + 1 < n) { i += 2; continue; }
                if (ptx_source[i] == '"') { ++i; break; }
                ++i;
            }
            continue;
        }
        if (is_ptx_ident_start_ch(c)) {
            size_t start = i;
            ++i;
            while (i < n && is_ptx_ident_body_ch(ptx_source[i])) ++i;
            std::string tok = ptx_source.substr(start, i - start);
            const bool is_reserved =
                (tok.rfind("%kg_", 0) == 0) ||
                (tok.rfind("%__kg_", 0) == 0) ||
                (tok.rfind("__kg_", 0) == 0) ||
                (tok.rfind("$KG_", 0) == 0) ||
                (tok.rfind("$kg_", 0) == 0) ||
                (tok.size() >= 12 && tok.compare(tok.size() - 12, 12, "__kg_checked") == 0) ||
                (tok.size() >= 7 && tok.compare(tok.size() - 7, 7, "__kg_wd") == 0);
            if (is_reserved) {
                offending_token = std::move(tok);
                return true;
            }
            continue;
        }
        ++i;
    }
    return false;
}

struct ParamHoistPlan {
    bool need_read = false;
    bool need_write = false;
    uint64_t common_read_w = 0;   // > 1 => %kg_rsize_k stores pre-subtracted (rsize >= w ? rsize - (w-1) : 0)
    uint64_t common_write_w = 0;  // > 1 => %kg_wsize_k stores pre-subtracted (wsize >= w ? wsize - (w-1) : 0)
    uint32_t folded_read_align = 0;  // > 1 => param alignment already verified in prologue (rsize=0 if misaligned)
    uint32_t folded_write_align = 0; // > 1 => param alignment already verified in prologue (wsize=0 if misaligned)
};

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
                                int fid,
                                const std::string& tag,
                                const PtxFunction& fn,
                                const std::vector<int>& ptr_indices,
                                const std::unordered_map<int, ParamHoistPlan>& hoist_plans,
                                const std::string& ctx_reload_inst = "") {
    if (ptr_indices.empty()) return;
    for (int k : ptr_indices) {
        if (k < 0 || k >= static_cast<int>(fn.params.size())) continue;
        auto hpit = hoist_plans.find(k);
        ParamHoistPlan hp = (hpit != hoist_plans.end()) ? hpit->second : ParamHoistPlan{true, true, 0, 0, 0, 0};
        if (!hp.need_read && !hp.need_write) continue;

        const std::string& pname = fn.params[k].name;
        const std::string cold_lbl   = "$KG_F" + std::to_string(fid) + "_" + tag + "_CRES_" + std::to_string(k);
        const std::string bs_lbl     = "$KG_F" + std::to_string(fid) + "_" + tag + "_BS_" + std::to_string(k);
        const std::string bsdone_lbl = "$KG_F" + std::to_string(fid) + "_" + tag + "_BSD_" + std::to_string(k);
        const std::string post_lbl   = "$KG_F" + std::to_string(fid) + "_" + tag + "_POST_" + std::to_string(k);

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
        if (!ctx_reload_inst.empty()) cold << ctx_reload_inst;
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

void emit_function_body(
    std::ostringstream& body,
    std::ostringstream& cold,
    int fid,
    const std::string& bar_state,
    const std::string& bar_lanes,
    const std::string& pbar_state,
    const std::string& pbar_lanes,
    const std::unordered_map<int, int>& partial_bar_id_to_slot,
    const std::string& wbar_mask,
    const std::string& wbar_done,
    bool has_soft_barriers,
    bool has_soft_wbar,
    bool use_mod_bar_state,
    uint32_t eff_uniform_bars_kept,
    bool force_demote_all_bars,
    bool enable_checked_warp_guards,
    int wd_bar_id,
    const std::vector<KgSharedRegion>& kg_shared_regions,
    uint32_t fn_static_smem_total,
    int my_caller_local_slots,
    const std::unordered_map<std::string, int>& func_caller_local_slots,
    const PtxModule& mod,
    const PtxFunction& fn,
    const FunctionAnalysisResult& ana,
    const RewriteConfig& cfg,
    bool force_dynamic_for_sace,
    bool force_watchdog_only,
    const std::string& ctx_reload_inst,
    const std::unordered_set<int>& hoisted_ptr_params,
    const std::unordered_map<int, ParamHoistPlan>& hoist_plans,
    const std::unordered_set<int>& ondemand_direct_ptrs,
    const std::string& label_suffix,
    const std::unordered_set<std::string>& fn_labels,
    const std::unordered_set<std::string>& instrumented_funcs,
    const std::unordered_map<std::string, bool>& func_uses_reg_params,
    int& site_counter) {

    const std::string pfx = "$KG_F" + std::to_string(fid) +
                            (force_dynamic_for_sace ? "_S" : (force_watchdog_only ? "_W" : "_F"));
    const std::string safe_exit = "$KG_F" + std::to_string(fid) +
                                  (force_dynamic_for_sace ? "_S_EXIT" : (force_watchdog_only ? "_W_EXIT" : "_SAFE_EXIT"));
    const int target_sm = parse_sm_version(mod.target_arch);

    const uint32_t static_smem_total = fn_static_smem_total;

    uint32_t kg_smem_total = 0;
    for (const auto& kr : kg_shared_regions) {
        kg_smem_total = (kg_smem_total + 7u) & ~7u;
        kg_smem_total += kr.byte_size;
    }

    auto emit_load_fallback_smem_limit_u32 = [&]() {
        body << "    ld.global.nc.u32 %kg_slim, [%kg_ctx + " << ctx_off::SMEM_LIMIT << "];\n";
        if (fn.is_entry) {
            uint32_t extra_smem = static_smem_total + kg_smem_total;
            if (extra_smem > 0) {
                body << "    add.u32 %kg_slim, %kg_slim, " << extra_smem << ";\n";
            }
        } else {
            // W1.4a: read the launched .entry's exact static .shared size from KernelGuardCtx
            // instead of taking the max across all .entry functions in the module.
            body << "    ld.global.nc.u32 %kg_tmp32, [%kg_ctx + " << ctx_off::ENTRY_STATIC_SMEM_BYTES << "];\n";
            if (static_smem_total > 0) {
                body << "    max.u32 %kg_tmp32, %kg_tmp32, " << static_smem_total << ";\n";
            }
            if (kg_smem_total > 0) {
                body << "    add.u32 %kg_tmp32, %kg_tmp32, " << kg_smem_total << ";\n";
            }
            body << "    add.u32 %kg_slim, %kg_slim, %kg_tmp32;\n";
        }
    };

    auto emit_set_local_abort_flags = [&](std::ostream& os) {
        if (has_soft_barriers) {
            os << "    st.volatile.shared.u32 [" << bar_state << " + 4], 1;\n";
        }
        if (has_soft_wbar) {
            os << "    st.volatile.shared.u32 [" << wbar_done << " + 128], 1;\n";
        }
    };

    std::vector<UserSharedRegion> user_shared_regions;
    {
        std::unordered_set<std::string> seen_sh;
        for (const auto& d : fn.local_shared_decls) {
            if (seen_sh.insert(d.name).second && (d.is_extern || d.byte_size > 0)) {
                user_shared_regions.push_back({d.name, d.is_extern, d.byte_size});
            }
        }
        for (const auto& d : mod.module_shared_decls) {
            if (seen_sh.insert(d.name).second && (d.is_extern || d.byte_size > 0)) {
                user_shared_regions.push_back({d.name, d.is_extern, d.byte_size});
            }
        }
    }
    // Only enumerate user_shared_regions for .entry (in .func, a caller .entry may pass
    // a pointer to a caller-local .shared variable not visible in .func's scope!).
    const bool can_enumerate_user_shared =
        fn.is_entry && !user_shared_regions.empty() && user_shared_regions.size() <= 16;

    std::vector<PtxConstDecl> all_const_decls;
    for (const auto& d : mod.module_const_decls) {
        if (!d.is_extern && d.byte_size > 0) all_const_decls.push_back(d);
    }
    for (const auto& d : fn.local_const_decls) {
        if (!d.is_extern && d.byte_size > 0) all_const_decls.push_back(d);
    }

    std::unordered_map<int, int> latch_to_loop;
    if (cfg.inject_soft_preemption && !cfg.clamping_only_sfi) {
        for (size_t li = 0; li < ana.loops.size(); ++li) {
            if (!force_dynamic_for_sace && !force_watchdog_only && ana.loops[li].has_host_finite_precond) continue;
            latch_to_loop[ana.loops[li].latch_branch_stmt] = static_cast<int>(li);
        }
    }

    // NVIDIA ptxas (CUDA 13.0 sm_80) can drop register allocation drastically when per-site
    // atom.global / ld.global.cg fault-recording blocks proliferate in high-vreg MMA kernels
    // (>= 256 virtual regs). For those kernels, cold per-site fault recording uses lock-free
    // per-bit byte stores `st.global.u8 [%kg_ctx + FAULT_FLAGS + bit_idx], 1` (lossless OR
    // semantics without per-site atom.global / ld.global.cg; note that prologue wall-timeout
    // CAS and watchdog/drain ABORT_FLAG loads remain active only when loops/barriers require them).
    const bool use_atomic_free_fault = (fn.virtual_reg_count >= 256ULL);
    auto fault_bit_index = [](uint32_t fb) -> uint32_t {
        uint32_t idx = 0u;
        while (fb > 1u && idx < 15u) {
            fb >>= 1u;
            ++idx;
        }
        return idx;
    };

    int bdepth = 0;

    auto emit_cold_fault_impl = [&](std::ostream& dst,
                                    const std::string& fsite,
                                    int site_id,
                                    uint32_t fault_bit,
                                    bool check_reward_tamper,
                                    const std::string& cont_label,
                                    bool check_generic_shared,
                                    bool use_bbf_regs) {
        const std::string addr_reg = use_bbf_regs ? "%kg_bbf_addr" : "%kg_addr";
        if (use_atomic_free_fault) {
            const uint32_t base_bidx = fault_bit_index(fault_bit);
            dst << fsite << ":\n";
            if (!ctx_reload_inst.empty()) dst << ctx_reload_inst;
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
        if (!ctx_reload_inst.empty()) dst << ctx_reload_inst;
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
    };

    // Per-Basic-Block Fault Coalescing: accumulates straight-line checked fault predicates
    // within a single basic block and emits ONE cold branch at BB boundaries / kind switches.
    // Prevents CFG explosion (and ptxas 32-reg allocator bailout) on high-register MMA kernels
    // with 32-192 consecutive cp.async / st.global checks while keeping every op individually guarded!
    struct PendingBbFault {
        bool active = false;
        uint32_t fault_bit = 0;
        int first_site_id = 0;
        bool check_reward_tamper = false;
        bool check_generic_shared = false;
        int count = 0;
    };
    PendingBbFault pending_bb{};

    auto flush_bb_fault = [&]() {
        if (!pending_bb.active) return;
        int fid_site = pending_bb.first_site_id;
        std::string cont_lbl = pfx + "_BBCONT_" + std::to_string(fid_site);
        std::string fsite_lbl = pfx + "_BBFSITE_" + std::to_string(fid_site);
        if (bdepth > 0) {
            // Inside nested `{ ... }` PTX scope: labels defined inside `{ ... }` are lexically
            // scoped and unreachable from function-bottom `cold`, so emit inline inside this scope!
            body << "    @!%kg_bbf bra " << cont_lbl << ";\n";
            emit_cold_fault_impl(body, fsite_lbl, fid_site, pending_bb.fault_bit, pending_bb.check_reward_tamper,
                                 cont_lbl, pending_bb.check_generic_shared, /*use_bbf_regs=*/true);
            body << cont_lbl << ":\n";
        } else {
            body << "    @%kg_bbf bra " << fsite_lbl << ";\n";
            body << cont_lbl << ":\n";
            emit_cold_fault_impl(cold, fsite_lbl, fid_site, pending_bb.fault_bit, pending_bb.check_reward_tamper,
                                 cont_lbl, pending_bb.check_generic_shared, /*use_bbf_regs=*/true);
        }
        pending_bb = PendingBbFault{};
    };

    auto prepare_bb_fault_kind = [&](uint32_t fault_bit, bool check_reward_tamper, bool check_generic_shared) {
        if (pending_bb.active &&
            (pending_bb.fault_bit != fault_bit ||
             pending_bb.check_reward_tamper != check_reward_tamper ||
             pending_bb.check_generic_shared != check_generic_shared)) {
            flush_bb_fault();
        }
    };

    auto record_bb_fault = [&](int site_id, uint32_t fault_bit, bool check_reward_tamper, bool check_generic_shared) {
        if (!pending_bb.active) {
            pending_bb.active = true;
            pending_bb.fault_bit = fault_bit;
            pending_bb.first_site_id = site_id;
            pending_bb.check_reward_tamper = check_reward_tamper;
            pending_bb.check_generic_shared = check_generic_shared;
            pending_bb.count = 1;
            body << "    mov.pred %kg_bbf, %kg_p;\n";
            body << "    mov.u64 %kg_bbf_addr, %kg_addr;\n";
            body << "    mov.u32 %kg_bbf_site, " << site_id << ";\n";
        } else {
            pending_bb.count++;
            // Preserve FIRST faulting address & site_id in this BB (branchless)!
            body << "    not.pred %kg_p2, %kg_bbf;\n";
            body << "    and.pred %kg_p2, %kg_p2, %kg_p;\n";
            body << "    selp.u64 %kg_bbf_addr, %kg_addr, %kg_bbf_addr, %kg_p2;\n";
            body << "    selp.u32 %kg_bbf_site, " << site_id << ", %kg_bbf_site, %kg_p2;\n";
            body << "    or.pred %kg_bbf, %kg_bbf, %kg_p;\n";
        }
    };

    auto emit_orig_pred_combine = [&](const PtxStmt& st) {
        if (st.mem.is_warp_collective && st.mem.warp_addr_lane_limit < 32u) {
            // For ldmatrix.x1/.x2 and stmatrix.x1/.x2, only lanes [0..warp_addr_lane_limit-1]
            // supply valid shared addresses; higher lanes are ignored by hardware and must not
            // trigger false-positive faults or poison warp-wide vote.sync.all.pred!
            body << "    mov.u32 %kg_tmp32, %laneid;\n";
            body << "    setp.ge.u32 %kg_p2, %kg_tmp32, " << st.mem.warp_addr_lane_limit << ";\n";
            body << "    or.pred %kg_ok, %kg_ok, %kg_p2;\n";
        }
        if (st.guard_pred.empty()) {
            body << "    mov.pred %kg_eff, %kg_ok;\n";
            body << "    not.pred %kg_p, %kg_ok;\n";
        } else {
            if (st.guard_negated) {
                body << "    not.pred %kg_orig, " << st.guard_pred << ";\n";
            } else {
                body << "    mov.pred %kg_orig, " << st.guard_pred << ";\n";
            }
            body << "    and.pred %kg_eff, %kg_orig, %kg_ok;\n";
            body << "    not.pred %kg_p, %kg_ok;\n";
            body << "    and.pred %kg_p, %kg_orig, %kg_p;\n";
        }
    };

    // Helper: reject overlap of shared byte range [start_reg, end_reg) with every KG internal .shared symbol.
    auto emit_reject_kg_shared_overlap_u32 = [&](const std::string& start_reg, const std::string& end_reg) {
        for (const auto& kr : kg_shared_regions) {
            body << "    mov.u32 %kg_sbase, " << kr.name << ";\n";
            body << "    add.u32 %kg_slim, %kg_sbase, " << kr.byte_size << ";\n";
            body << "    setp.le.u32 %kg_p2, " << end_reg << ", %kg_sbase;\n";
            body << "    setp.ge.u32 %kg_p, " << start_reg << ", %kg_slim;\n";
            body << "    or.pred %kg_p2, %kg_p2, %kg_p;\n";
            body << "    and.pred %kg_ok, %kg_ok, %kg_p2;\n";
        }
    };
    auto emit_reject_kg_shared_overlap_u64 = [&](const std::string& start_reg, const std::string& end_reg) {
        for (const auto& kr : kg_shared_regions) {
            body << "    mov.u64 %kg_scan_b, " << kr.name << ";\n";
            body << "    add.u64 %kg_scan_s, %kg_scan_b, " << kr.byte_size << ";\n";
            body << "    setp.le.u64 %kg_p2, " << end_reg << ", %kg_scan_b;\n";
            body << "    setp.ge.u64 %kg_p, " << start_reg << ", %kg_scan_s;\n";
            body << "    or.pred %kg_p2, %kg_p2, %kg_p;\n";
            body << "    and.pred %kg_ok, %kg_ok, %kg_p2;\n";
        }
    };

    auto emit_shared_range_check_into_ok = [&](const std::string& base_reg,
                                               bool base_is_symbol,
                                               int64_t const_offset,
                                               PtxSpace space,
                                               uint32_t access_bytes,
                                               uint32_t req_sh_align,
                                               const std::string& dyn_sz_u32,
                                               const std::string& known_sym,
                                               uint64_t known_static_size) {
        const bool has_dyn_sz = !dyn_sz_u32.empty();
        if (base_is_symbol) {
            uint32_t sym_decl_align = 1u;
            for (const auto& d : fn.local_shared_decls) {
                if (d.name == base_reg) { sym_decl_align = std::max(sym_decl_align, d.align); break; }
            }
            for (const auto& d : mod.module_shared_decls) {
                if (d.name == base_reg) { sym_decl_align = std::max(sym_decl_align, d.align); break; }
            }
            if (known_static_size > 0 && !has_dyn_sz && req_sh_align <= access_bytes &&
                (req_sh_align <= 1u || sym_decl_align >= req_sh_align)) {
                bool bounds_ok = (const_offset >= 0 &&
                                  static_cast<uint64_t>(const_offset) <= known_static_size &&
                                  static_cast<uint64_t>(access_bytes) <=
                                      known_static_size - static_cast<uint64_t>(const_offset));
                bool align_ok = (req_sh_align <= 1u) ||
                                ((static_cast<uint64_t>(const_offset) % static_cast<uint64_t>(req_sh_align)) == 0ULL);
                bool ok = bounds_ok && align_ok;
                body << "    setp.eq.u32 %kg_ok, 0, " << (ok ? "0" : "1") << ";\n";
                body << "    mov.u64 %kg_addr, " << static_cast<uint64_t>(const_offset) << ";\n";
            } else if (const_offset < 0 || static_cast<uint64_t>(const_offset) > UINT32_MAX) {
                body << "    setp.eq.u32 %kg_ok, 0, 1;\n";
                body << "    mov.u64 %kg_addr, " << static_cast<uint64_t>(const_offset) << ";\n";
            } else {
                body << "    mov.u32 %kg_sbase, " << base_reg << ";\n";
                body << "    mov.u32 %kg_soff, " << static_cast<uint32_t>(const_offset) << ";\n";
                if (known_static_size > 0) {
                    body << "    mov.u32 %kg_slim, " << known_static_size << ";\n";
                } else {
                    body << "    ld.global.nc.u32 %kg_slim, [%kg_ctx + " << ctx_off::SMEM_LIMIT << "];\n";
                }
                if (has_dyn_sz) {
                    body << "    add.u32 %kg_tmp32, %kg_soff, " << dyn_sz_u32 << ";\n";
                } else {
                    body << "    add.u32 %kg_tmp32, %kg_soff, " << access_bytes << ";\n";
                }
                body << "    setp.le.u32 %kg_ok, %kg_tmp32, %kg_slim;\n";
                body << "    setp.ge.u32 %kg_p2, %kg_tmp32, %kg_soff;\n";
                body << "    and.pred %kg_ok, %kg_ok, %kg_p2;\n";
                if (req_sh_align > 1 && (req_sh_align & (req_sh_align - 1)) == 0) {
                    body << "    add.u32 %kg_tmp32, %kg_sbase, %kg_soff;\n";
                    body << "    and.b32 %kg_tmp32, %kg_tmp32, " << (req_sh_align - 1) << ";\n";
                    body << "    setp.eq.u32 %kg_p2, %kg_tmp32, 0;\n";
                    body << "    and.pred %kg_ok, %kg_ok, %kg_p2;\n";
                }
                body << "    cvt.u64.u32 %kg_addr, %kg_soff;\n";
            }
            return;
        }

        bool reg64 = is_reg_64bit(base_reg, fn);
        if (reg64) {
            if (space == PtxSpace::Generic) {
                // Soundness (W1): Guard `cvta.to.shared` with `isspacep.shared` to eliminate PTX UB!
                body << "    isspacep.shared %kg_p_sp, " << base_reg << ";\n";
                body << "    @%kg_p_sp cvta.to.shared.u64 %kg_addr, " << base_reg << ";\n";
                body << "    @!%kg_p_sp mov.u64 %kg_addr, 0xffffffffffffffff;\n";
            } else {
                body << "    mov.u64 %kg_addr, " << base_reg << ";\n";
            }
            if (const_offset != 0) {
                body << "    add.s64 %kg_addr, %kg_addr, " << const_offset << ";\n";
            }
            if (!known_sym.empty()) {
                body << "    mov.u64 %kg_tmp64, " << known_sym << ";\n";
                body << "    sub.u64 %kg_off, %kg_addr, %kg_tmp64;\n";
                if (known_static_size > 0) {
                    body << "    mov.u64 %kg_lim, " << known_static_size << ";\n";
                } else {
                    body << "    ld.global.nc.u32 %kg_slim, [%kg_ctx + " << ctx_off::SMEM_LIMIT << "];\n";
                    body << "    cvt.u64.u32 %kg_lim, %kg_slim;\n";
                }
                if (has_dyn_sz) {
                    body << "    cvt.u64.u32 %kg_tmp64, " << dyn_sz_u32 << ";\n";
                    body << "    add.u64 %kg_tmp64, %kg_off, %kg_tmp64;\n";
                } else {
                    body << "    add.u64 %kg_tmp64, %kg_off, " << access_bytes << ";\n";
                }
                body << "    setp.le.u64 %kg_ok, %kg_tmp64, %kg_lim;\n";
                body << "    setp.ge.u64 %kg_p2, %kg_tmp64, %kg_off;\n";
                body << "    and.pred %kg_ok, %kg_ok, %kg_p2;\n";
            } else if (can_enumerate_user_shared) {
                body << "    setp.eq.u32 %kg_ok, 0, 1;\n";
                bool loaded_dyn_lim = false;
                for (const auto& ur : user_shared_regions) {
                    if (ur.is_extern && !loaded_dyn_lim) {
                        body << "    ld.global.nc.u32 %kg_slim, [%kg_ctx + " << ctx_off::SMEM_LIMIT << "];\n";
                        body << "    cvt.u64.u32 %kg_lim, %kg_slim;\n";
                        loaded_dyn_lim = true;
                    }
                    body << "    mov.u64 %kg_scan_b, " << ur.name << ";\n";
                    body << "    sub.u64 %kg_off, %kg_addr, %kg_scan_b;\n";
                    if (has_dyn_sz) {
                        body << "    cvt.u64.u32 %kg_tmp64, " << dyn_sz_u32 << ";\n";
                        body << "    add.u64 %kg_tmp64, %kg_off, %kg_tmp64;\n";
                    } else {
                        body << "    add.u64 %kg_tmp64, %kg_off, " << access_bytes << ";\n";
                    }
                    if (ur.is_extern) {
                        body << "    setp.le.u64 %kg_p2, %kg_tmp64, %kg_lim;\n";
                    } else {
                        body << "    setp.le.u64 %kg_p2, %kg_tmp64, " << ur.byte_size << ";\n";
                    }
                    body << "    setp.ge.u64 %kg_p, %kg_tmp64, %kg_off;\n";
                    body << "    and.pred %kg_p2, %kg_p2, %kg_p;\n";
                    body << "    or.pred %kg_ok, %kg_ok, %kg_p2;\n";
                }
            } else {
                body << "    mov.u64 %kg_off, %kg_addr;\n";
                emit_load_fallback_smem_limit_u32();
                body << "    cvt.u64.u32 %kg_lim, %kg_slim;\n";
                if (has_dyn_sz) {
                    body << "    cvt.u64.u32 %kg_tmp64, " << dyn_sz_u32 << ";\n";
                    body << "    add.u64 %kg_tmp64, %kg_off, %kg_tmp64;\n";
                } else {
                    body << "    add.u64 %kg_tmp64, %kg_off, " << access_bytes << ";\n";
                }
                body << "    setp.le.u64 %kg_ok, %kg_tmp64, %kg_lim;\n";
                body << "    setp.ge.u64 %kg_p2, %kg_tmp64, %kg_off;\n";
                body << "    and.pred %kg_ok, %kg_ok, %kg_p2;\n";
                emit_reject_kg_shared_overlap_u64("%kg_off", "%kg_tmp64");
            }
            if (req_sh_align > 1 && (req_sh_align & (req_sh_align - 1)) == 0) {
                body << "    and.b64 %kg_tmp64, %kg_addr, " << (req_sh_align - 1) << ";\n";
                body << "    setp.eq.u64 %kg_p2, %kg_tmp64, 0;\n";
                body << "    and.pred %kg_ok, %kg_ok, %kg_p2;\n";
            }
            if (space == PtxSpace::Generic) {
                body << "    and.pred %kg_ok, %kg_ok, %kg_p_sp;\n";
            }
        } else if (space == PtxSpace::Generic) {
            // Generic pointers in 64-bit PTX are 64-bit; a 32-bit base reg cannot be a valid generic shared VA.
            body << "    setp.eq.u32 %kg_ok, 0, 1;\n";
            body << "    cvt.u64.u32 %kg_addr, " << base_reg << ";\n";
        } else {
            if (const_offset != 0) {
                body << "    add.s32 %kg_soff, " << base_reg << ", " << const_offset << ";\n";
            } else {
                body << "    mov.u32 %kg_soff, " << base_reg << ";\n";
            }
            if (!known_sym.empty()) {
                body << "    mov.u32 %kg_sbase, " << known_sym << ";\n";
                body << "    sub.u32 %kg_i, %kg_soff, %kg_sbase;\n";
                if (known_static_size > 0) {
                    body << "    mov.u32 %kg_slim, " << known_static_size << ";\n";
                } else {
                    body << "    ld.global.nc.u32 %kg_slim, [%kg_ctx + " << ctx_off::SMEM_LIMIT << "];\n";
                }
                if (has_dyn_sz) {
                    body << "    add.u32 %kg_tmp32, %kg_i, " << dyn_sz_u32 << ";\n";
                } else {
                    body << "    add.u32 %kg_tmp32, %kg_i, " << access_bytes << ";\n";
                }
                body << "    setp.le.u32 %kg_ok, %kg_tmp32, %kg_slim;\n";
                body << "    setp.ge.u32 %kg_p2, %kg_tmp32, %kg_i;\n";
                body << "    and.pred %kg_ok, %kg_ok, %kg_p2;\n";
            } else if (can_enumerate_user_shared) {
                body << "    setp.eq.u32 %kg_ok, 0, 1;\n";
                bool loaded_dyn_lim = false;
                for (const auto& ur : user_shared_regions) {
                    if (ur.is_extern && !loaded_dyn_lim) {
                        body << "    ld.global.nc.u32 %kg_slim, [%kg_ctx + " << ctx_off::SMEM_LIMIT << "];\n";
                        loaded_dyn_lim = true;
                    }
                    body << "    mov.u32 %kg_sbase, " << ur.name << ";\n";
                    body << "    sub.u32 %kg_i, %kg_soff, %kg_sbase;\n";
                    if (has_dyn_sz) {
                        body << "    add.u32 %kg_tmp32, %kg_i, " << dyn_sz_u32 << ";\n";
                    } else {
                        body << "    add.u32 %kg_tmp32, %kg_i, " << access_bytes << ";\n";
                    }
                    if (ur.is_extern) {
                        body << "    setp.le.u32 %kg_p2, %kg_tmp32, %kg_slim;\n";
                    } else {
                        body << "    setp.le.u32 %kg_p2, %kg_tmp32, " << static_cast<uint32_t>(ur.byte_size) << ";\n";
                    }
                    body << "    setp.ge.u32 %kg_p, %kg_tmp32, %kg_i;\n";
                    body << "    and.pred %kg_p2, %kg_p2, %kg_p;\n";
                    body << "    or.pred %kg_ok, %kg_ok, %kg_p2;\n";
                }
            } else {
                emit_load_fallback_smem_limit_u32();
                if (has_dyn_sz) {
                    body << "    add.u32 %kg_tmp32, %kg_soff, " << dyn_sz_u32 << ";\n";
                } else {
                    body << "    add.u32 %kg_tmp32, %kg_soff, " << access_bytes << ";\n";
                }
                body << "    setp.le.u32 %kg_ok, %kg_tmp32, %kg_slim;\n";
                body << "    setp.ge.u32 %kg_p2, %kg_tmp32, %kg_soff;\n";
                body << "    and.pred %kg_ok, %kg_ok, %kg_p2;\n";
                emit_reject_kg_shared_overlap_u32("%kg_soff", "%kg_tmp32");
            }
            if (req_sh_align > 1 && (req_sh_align & (req_sh_align - 1)) == 0) {
                body << "    and.b32 %kg_tmp32, %kg_soff, " << (req_sh_align - 1) << ";\n";
                body << "    setp.eq.u32 %kg_p2, %kg_tmp32, 0;\n";
                body << "    and.pred %kg_ok, %kg_ok, %kg_p2;\n";
            }
            body << "    cvt.u64.u32 %kg_addr, %kg_soff;\n";
        }
    };

    auto emit_shared_bounds_check_into_ok = [&](const PtxStmt& st, const MemAccessPlan& plan) {
        if (st.mem.is_wgmma) {
            // Dynamic warpgroup alignment guard: require CTA threads >= 128 and divisible by 128
            body << "    mov.u32 %kg_tmp32, %ntid.x;\n";
            body << "    mov.u32 %kg_i, %ntid.y;\n";
            body << "    mul.lo.u32 %kg_tmp32, %kg_tmp32, %kg_i;\n";
            body << "    mov.u32 %kg_i, %ntid.z;\n";
            body << "    mul.lo.u32 %kg_tmp32, %kg_tmp32, %kg_i;\n";
            body << "    setp.ge.u32 %kg_ok, %kg_tmp32, 128;\n";
            body << "    and.b32 %kg_tmp32, %kg_tmp32, 127;\n";
            body << "    setp.eq.u32 %kg_p, %kg_tmp32, 0;\n";
            body << "    and.pred %kg_ok, %kg_ok, %kg_p;\n";
            body << "    mov.u64 %kg_addr, 0;\n";
            emit_load_fallback_smem_limit_u32();
            body << "    cvt.u64.u32 %kg_lim, %kg_slim;\n";
            for (const auto& ds : st.mem.wgmma_desc_spans) {
                // Hopper WGMMA 64-bit descriptor:
                //   bits[0..13]  = start >> 4
                //   bits[16..29] = LBO >> 4
                //   bits[32..45] = SBO >> 4
                //   bits[49..51] = matrix_base_offset (swizzle phase)
                //   bits[62..63] = swizzle_mode (0=none/16B/128B, 1=128B/1024B, 2=64B/512B, 3=32B/256B)
                //   reserved bits (14..15, 30..31, 46..48, 52..61) = 0x3FF1C000C000C000 must be 0!
                body << "    and.b64 %kg_tmp64, " << ds.reg << ", 0x3FF1C000C000C000U;\n";
                body << "    setp.eq.u64 %kg_p, %kg_tmp64, 0;\n";
                body << "    and.pred %kg_ok, %kg_ok, %kg_p;\n";
                body << "    and.b64 %kg_tmp64, " << ds.reg << ", 16383;\n";
                body << "    shl.b64 %kg_off, %kg_tmp64, 4;\n";
                body << "    shr.u64 %kg_scan_b, " << ds.reg << ", 16;\n";
                body << "    and.b64 %kg_scan_b, %kg_scan_b, 16383;\n";
                body << "    shl.b64 %kg_scan_b, %kg_scan_b, 4;\n";
                body << "    shr.u64 %kg_scan_s, " << ds.reg << ", 32;\n";
                body << "    and.b64 %kg_scan_s, %kg_scan_s, 16383;\n";
                body << "    shl.b64 %kg_scan_s, %kg_scan_s, 4;\n";
                body << "    shr.u64 %kg_rb, " << ds.reg << ", 62;\n";
                body << "    cvt.u32.u64 %kg_tmp32, %kg_rb;\n";
                body << "    and.b32 %kg_tmp32, %kg_tmp32, 3;\n";
                // Branchless decode of sw_line (%kg_rb) and sw_core (%kg_re) from swizzle_mode
                body << "    setp.eq.u32 %kg_p, %kg_tmp32, 1;\n";
                body << "    selp.u64 %kg_rb, 128, 16, %kg_p;\n";
                body << "    selp.u64 %kg_re, 1024, 128, %kg_p;\n";
                body << "    setp.eq.u32 %kg_p, %kg_tmp32, 2;\n";
                body << "    selp.u64 %kg_rb, 64, %kg_rb, %kg_p;\n";
                body << "    selp.u64 %kg_re, 512, %kg_re, %kg_p;\n";
                body << "    setp.eq.u32 %kg_p, %kg_tmp32, 3;\n";
                body << "    selp.u64 %kg_rb, 32, %kg_rb, %kg_p;\n";
                body << "    selp.u64 %kg_re, 256, %kg_re, %kg_p;\n";
                // Compute sound span with trans-aware sbo_mult/lbo_mult and swizzle tile size.
                // Per PTX ISA 8.x, K-major swizzled layouts (swizzle_mode != 0) ignore LBO;
                // zeroing LBO when swizzle != 0 avoids false positives on exact-sized 128B/64B/32B tiles.
                body << "    mul.lo.u64 %kg_scan_s, %kg_scan_s, " << (ds.sbo_mult > 1 ? (ds.sbo_mult - 1) : 0) << ";\n";
                body << "    mul.lo.u64 %kg_scan_b, %kg_scan_b, " << (ds.lbo_mult > 1 ? (ds.lbo_mult - 1) : 0) << ";\n";
                if (!ds.is_trans) {
                    body << "    setp.ne.u32 %kg_p, %kg_tmp32, 0;\n";
                    body << "    selp.u64 %kg_scan_b, 0, %kg_scan_b, %kg_p;\n";
                }
                body << "    add.u64 %kg_tmp64, %kg_scan_s, %kg_scan_b;\n";
                body << "    add.u64 %kg_tmp64, %kg_tmp64, %kg_re;\n";
                body << "    max.u64 %kg_tmp64, %kg_tmp64, " << ds.dense_bytes << ";\n";
                body << "    add.u64 %kg_tmp64, %kg_off, %kg_tmp64;\n";
                // Round end up & start down to sw_line boundary to bound XOR swizzling + base_offset
                body << "    sub.u64 %kg_re, %kg_rb, 1;\n";
                body << "    not.b64 %kg_scan_s, %kg_re;\n";
                body << "    and.b64 %kg_rb, %kg_off, %kg_scan_s;\n";
                body << "    add.u64 %kg_scan_b, %kg_tmp64, %kg_re;\n";
                body << "    setp.ge.u64 %kg_p, %kg_scan_b, %kg_off;\n";
                body << "    and.b64 %kg_tmp64, %kg_scan_b, %kg_scan_s;\n";
                body << "    setp.le.u64 %kg_p2, %kg_tmp64, %kg_lim;\n";
                body << "    and.pred %kg_p2, %kg_p2, %kg_p;\n";
                body << "    @!%kg_p2 mov.u64 %kg_addr, %kg_off;\n";
                body << "    and.pred %kg_ok, %kg_ok, %kg_p2;\n";
                emit_reject_kg_shared_overlap_u64("%kg_rb", "%kg_tmp64");
            }
            return;
        }

        const uint32_t req_sh_align = st.mem.is_tma_tensor ? 128u : (st.mem.is_cp_bulk ? 16u : st.mem.access_bytes);
        int64_t dummy_cp_sz = 0;
        const std::string dyn_cp_sz = (st.mem.is_cp_bulk && !st.mem.cp_size_operand.empty() &&
                                       !parse_ptx_int64(st.mem.cp_size_operand, dummy_cp_sz))
                                          ? st.mem.cp_size_operand
                                          : "";
        emit_shared_range_check_into_ok(
            st.mem.base_reg, st.mem.base_is_symbol, st.mem.const_offset, st.mem.space,
            st.mem.access_bytes, req_sh_align, dyn_cp_sz, plan.shared_symbol, plan.shared_static_size);
    };

    auto emit_const_bounds_check_into_ok = [&](const PtxStmt& st, const MemAccessPlan& plan, bool is_write) {
        if (is_write) {
            // Soundness: writes to .const memory are ALWAYS illegal!
            body << "    setp.eq.u32 %kg_ok, 0, 1;\n";
            body << "    mov.u64 %kg_addr, 0;\n";
            return;
        }
        if (st.mem.base_is_symbol) {
            uint64_t c_sz = 0;
            uint32_t sym_decl_align = 1u;
            bool found = false;
            for (const auto& d : all_const_decls) {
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
                body << "    setp.eq.u32 %kg_ok, 0, " << (ok ? "0" : "1") << ";\n";
                body << "    mov.u64 %kg_addr, " << static_cast<uint64_t>(st.mem.const_offset) << ";\n";
                return;
            }
            body << "    mov.u64 %kg_addr, " << st.mem.base_reg << ";\n";
            if (st.mem.const_offset != 0) {
                body << "    add.s64 %kg_addr, %kg_addr, " << st.mem.const_offset << ";\n";
            }
            body << "    and.b64 %kg_tmp64, %kg_addr, " << (st.mem.access_bytes - 1u) << ";\n";
            body << "    setp.eq.u64 %kg_ok, %kg_tmp64, 0;\n";
            return;
        }
        if (is_reg_64bit(st.mem.base_reg, fn)) {
            if (st.mem.space == PtxSpace::Generic) {
                // Soundness (W1): Guard `cvta.to.const` with `isspacep.const` to eliminate PTX UB!
                body << "    isspacep.const %kg_p_sp, " << st.mem.base_reg << ";\n";
                body << "    @%kg_p_sp cvta.to.const.u64 %kg_addr, " << st.mem.base_reg << ";\n";
                body << "    @!%kg_p_sp mov.u64 %kg_addr, 0xffffffffffffffff;\n";
            } else {
                body << "    mov.u64 %kg_addr, " << st.mem.base_reg << ";\n";
            }
            if (st.mem.const_offset != 0) {
                body << "    add.s64 %kg_addr, %kg_addr, " << st.mem.const_offset << ";\n";
            }
            body << "    setp.eq.u32 %kg_ok, 0, 1;\n";
            if (!plan.const_symbol.empty() && plan.const_static_size > 0) {
                body << "    mov.u64 %kg_scan_b, " << plan.const_symbol << ";\n";
                body << "    sub.u64 %kg_off, %kg_addr, %kg_scan_b;\n";
                body << "    add.u64 %kg_tmp64, %kg_off, " << st.mem.access_bytes << ";\n";
                body << "    setp.le.u64 %kg_ok, %kg_tmp64, " << plan.const_static_size << ";\n";
                body << "    setp.ge.u64 %kg_p2, %kg_tmp64, %kg_off;\n";
                body << "    and.pred %kg_ok, %kg_ok, %kg_p2;\n";
            } else {
                for (const auto& cd : all_const_decls) {
                    body << "    mov.u64 %kg_scan_b, " << cd.name << ";\n";
                    body << "    sub.u64 %kg_off, %kg_addr, %kg_scan_b;\n";
                    body << "    add.u64 %kg_tmp64, %kg_off, " << st.mem.access_bytes << ";\n";
                    body << "    setp.le.u64 %kg_p2, %kg_tmp64, " << cd.byte_size << ";\n";
                    body << "    setp.ge.u64 %kg_p, %kg_tmp64, %kg_off;\n";
                    body << "    and.pred %kg_p2, %kg_p2, %kg_p;\n";
                    body << "    or.pred %kg_ok, %kg_ok, %kg_p2;\n";
                }
            }
            if (st.mem.access_bytes > 1 && (st.mem.access_bytes & (st.mem.access_bytes - 1)) == 0) {
                body << "    and.b64 %kg_tmp64, %kg_addr, " << (st.mem.access_bytes - 1) << ";\n";
                body << "    setp.eq.u64 %kg_p2, %kg_tmp64, 0;\n";
                body << "    and.pred %kg_ok, %kg_ok, %kg_p2;\n";
            }
            if (st.mem.space == PtxSpace::Generic) {
                body << "    and.pred %kg_ok, %kg_ok, %kg_p_sp;\n";
            }
        } else {
            if (st.mem.const_offset != 0) {
                body << "    add.s32 %kg_soff, " << st.mem.base_reg << ", " << st.mem.const_offset << ";\n";
            } else {
                body << "    mov.u32 %kg_soff, " << st.mem.base_reg << ";\n";
            }
            body << "    setp.eq.u32 %kg_ok, 0, 1;\n";
            if (!plan.const_symbol.empty() && plan.const_static_size > 0) {
                body << "    mov.u32 %kg_sbase, " << plan.const_symbol << ";\n";
                body << "    sub.u32 %kg_i, %kg_soff, %kg_sbase;\n";
                body << "    add.u32 %kg_tmp32, %kg_i, " << st.mem.access_bytes << ";\n";
                body << "    setp.le.u32 %kg_ok, %kg_tmp32, " << static_cast<uint32_t>(plan.const_static_size) << ";\n";
                body << "    setp.ge.u32 %kg_p2, %kg_tmp32, %kg_i;\n";
                body << "    and.pred %kg_ok, %kg_ok, %kg_p2;\n";
            } else {
                for (const auto& cd : all_const_decls) {
                    body << "    mov.u32 %kg_sbase, " << cd.name << ";\n";
                    body << "    sub.u32 %kg_i, %kg_soff, %kg_sbase;\n";
                    body << "    add.u32 %kg_tmp32, %kg_i, " << st.mem.access_bytes << ";\n";
                    body << "    setp.le.u32 %kg_p2, %kg_tmp32, " << static_cast<uint32_t>(cd.byte_size) << ";\n";
                    body << "    setp.ge.u32 %kg_p, %kg_tmp32, %kg_i;\n";
                    body << "    and.pred %kg_p2, %kg_p2, %kg_p;\n";
                    body << "    or.pred %kg_ok, %kg_ok, %kg_p2;\n";
                }
            }
            if (st.mem.access_bytes > 1 && (st.mem.access_bytes & (st.mem.access_bytes - 1)) == 0) {
                body << "    and.b32 %kg_tmp32, %kg_soff, " << (st.mem.access_bytes - 1) << ";\n";
                body << "    setp.eq.u32 %kg_p2, %kg_tmp32, 0;\n";
                body << "    and.pred %kg_ok, %kg_ok, %kg_p2;\n";
            }
            body << "    cvt.u64.u32 %kg_addr, %kg_soff;\n";
        }
    };

    auto emit_local_bounds_check_into_ok = [&](const PtxStmt& st, const MemAccessPlan& plan) {
        if (st.mem.base_is_symbol) {
            uint64_t l_lim_bytes = 0;
            uint32_t sym_decl_align = 1u;
            bool found = false;
            for (const auto& d : fn.local_decls) {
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
                body << "    setp.eq.u32 %kg_ok, 0, " << (ok ? "0" : "1") << ";\n";
                body << "    mov.u64 %kg_addr, " << static_cast<uint64_t>(st.mem.const_offset) << ";\n";
                return;
            }
            body << "    mov.u64 %kg_addr, " << st.mem.base_reg << ";\n";
            if (st.mem.const_offset != 0) {
                body << "    add.s64 %kg_addr, %kg_addr, " << st.mem.const_offset << ";\n";
            }
            body << "    and.b64 %kg_tmp64, %kg_addr, " << (st.mem.access_bytes - 1u) << ";\n";
            body << "    setp.eq.u64 %kg_ok, %kg_tmp64, 0;\n";
            return;
        }
        if (is_reg_64bit(st.mem.base_reg, fn)) {
            if (st.mem.space == PtxSpace::Generic) {
                // Soundness (W1): Guard `cvta.to.local` with `isspacep.local` to eliminate PTX UB!
                body << "    isspacep.local %kg_p_sp, " << st.mem.base_reg << ";\n";
                body << "    @%kg_p_sp cvta.to.local.u64 %kg_addr, " << st.mem.base_reg << ";\n";
                body << "    @!%kg_p_sp mov.u64 %kg_addr, 0xffffffffffffffff;\n";
            } else {
                body << "    mov.u64 %kg_addr, " << st.mem.base_reg << ";\n";
            }
            if (st.mem.const_offset != 0) {
                body << "    add.s64 %kg_addr, %kg_addr, " << st.mem.const_offset << ";\n";
            }
            body << "    setp.eq.u32 %kg_ok, 0, 1;\n";
            if (!plan.local_symbol.empty() && plan.local_static_size > 0) {
                body << "    mov.u64 %kg_tmp64, " << plan.local_symbol << ";\n";
                body << "    sub.u64 %kg_off, %kg_addr, %kg_tmp64;\n";
                body << "    mov.u64 %kg_lim, " << plan.local_static_size << ";\n";
                body << "    add.u64 %kg_tmp64, %kg_off, " << st.mem.access_bytes << ";\n";
                body << "    setp.le.u64 %kg_ok, %kg_tmp64, %kg_lim;\n";
                body << "    setp.ge.u64 %kg_p2, %kg_tmp64, %kg_off;\n";
                body << "    and.pred %kg_ok, %kg_ok, %kg_p2;\n";
            } else {
                // Soundness: enumerate declared .local symbols subtracting each symbol base so
                // ptxas register spill frames at low .local offsets can NEVER be accessed!
                for (const auto& ld : fn.local_decls) {
                    if (ld.byte_size == 0) continue;
                    body << "    mov.u64 %kg_scan_b, " << ld.name << ";\n";
                    body << "    sub.u64 %kg_off, %kg_addr, %kg_scan_b;\n";
                    body << "    add.u64 %kg_tmp64, %kg_off, " << st.mem.access_bytes << ";\n";
                    body << "    setp.le.u64 %kg_p2, %kg_tmp64, " << ld.byte_size << ";\n";
                    body << "    setp.ge.u64 %kg_p, %kg_tmp64, %kg_off;\n";
                    body << "    and.pred %kg_p2, %kg_p2, %kg_p;\n";
                    body << "    or.pred %kg_ok, %kg_ok, %kg_p2;\n";
                }
                // W1.4b: also validate propagated caller .local symbol ranges (still excluding spill frames!)
                for (int cs = 0; cs < my_caller_local_slots; ++cs) {
                    body << "    sub.u64 %kg_off, %kg_addr, %kg_cloc_b_" << cs << ";\n";
                    body << "    add.u64 %kg_tmp64, %kg_off, " << st.mem.access_bytes << ";\n";
                    body << "    setp.le.u64 %kg_p2, %kg_tmp64, %kg_cloc_s_" << cs << ";\n";
                    body << "    setp.ge.u64 %kg_p, %kg_tmp64, %kg_off;\n";
                    body << "    and.pred %kg_p2, %kg_p2, %kg_p;\n";
                    body << "    or.pred %kg_ok, %kg_ok, %kg_p2;\n";
                }
            }
            if (st.mem.access_bytes > 1 && (st.mem.access_bytes & (st.mem.access_bytes - 1)) == 0) {
                body << "    and.b64 %kg_tmp64, %kg_addr, " << (st.mem.access_bytes - 1) << ";\n";
                body << "    setp.eq.u64 %kg_p2, %kg_tmp64, 0;\n";
                body << "    and.pred %kg_ok, %kg_ok, %kg_p2;\n";
            }
            if (st.mem.space == PtxSpace::Generic) {
                body << "    and.pred %kg_ok, %kg_ok, %kg_p_sp;\n";
            }
        } else {
            if (st.mem.const_offset != 0) {
                body << "    add.s32 %kg_soff, " << st.mem.base_reg << ", " << st.mem.const_offset << ";\n";
            } else {
                body << "    mov.u32 %kg_soff, " << st.mem.base_reg << ";\n";
            }
            body << "    setp.eq.u32 %kg_ok, 0, 1;\n";
            if (!plan.local_symbol.empty() && plan.local_static_size > 0) {
                body << "    mov.u32 %kg_sbase, " << plan.local_symbol << ";\n";
                body << "    sub.u32 %kg_i, %kg_soff, %kg_sbase;\n";
                body << "    mov.u32 %kg_slim, " << static_cast<uint32_t>(plan.local_static_size) << ";\n";
                body << "    add.u32 %kg_tmp32, %kg_i, " << st.mem.access_bytes << ";\n";
                body << "    setp.le.u32 %kg_ok, %kg_tmp32, %kg_slim;\n";
                body << "    setp.ge.u32 %kg_p2, %kg_tmp32, %kg_i;\n";
                body << "    and.pred %kg_ok, %kg_ok, %kg_p2;\n";
            } else {
                for (const auto& ld : fn.local_decls) {
                    if (ld.byte_size == 0) continue;
                    body << "    mov.u32 %kg_sbase, " << ld.name << ";\n";
                    body << "    sub.u32 %kg_i, %kg_soff, %kg_sbase;\n";
                    body << "    add.u32 %kg_tmp32, %kg_i, " << st.mem.access_bytes << ";\n";
                    body << "    setp.le.u32 %kg_p2, %kg_tmp32, " << static_cast<uint32_t>(ld.byte_size) << ";\n";
                    body << "    setp.ge.u32 %kg_p, %kg_tmp32, %kg_i;\n";
                    body << "    and.pred %kg_p2, %kg_p2, %kg_p;\n";
                    body << "    or.pred %kg_ok, %kg_ok, %kg_p2;\n";
                }
                if (my_caller_local_slots > 0) {
                    body << "    cvt.u64.u32 %kg_scan_b, %kg_soff;\n";
                    for (int cs = 0; cs < my_caller_local_slots; ++cs) {
                        body << "    sub.u64 %kg_off, %kg_scan_b, %kg_cloc_b_" << cs << ";\n";
                        body << "    add.u64 %kg_tmp64, %kg_off, " << st.mem.access_bytes << ";\n";
                        body << "    setp.le.u64 %kg_p2, %kg_tmp64, %kg_cloc_s_" << cs << ";\n";
                        body << "    setp.ge.u64 %kg_p, %kg_tmp64, %kg_off;\n";
                        body << "    and.pred %kg_p2, %kg_p2, %kg_p;\n";
                        body << "    or.pred %kg_ok, %kg_ok, %kg_p2;\n";
                    }
                }
            }
            if (st.mem.access_bytes > 1 && (st.mem.access_bytes & (st.mem.access_bytes - 1)) == 0) {
                body << "    and.b32 %kg_tmp32, %kg_soff, " << (st.mem.access_bytes - 1) << ";\n";
                body << "    setp.eq.u32 %kg_p2, %kg_tmp32, 0;\n";
                body << "    and.pred %kg_ok, %kg_ok, %kg_p2;\n";
            }
            body << "    cvt.u64.u32 %kg_addr, %kg_soff;\n";
        }
    };

    auto emit_global_provenance_check = [&](int pidx, bool is_write, uint64_t width_bytes, int site_id,
                                            uint64_t req_align = 1, const std::string& dyn_width_u32 = "",
                                            const std::string& dyn_width_u64 = "") {
        auto emit_align_guard = [&]() {
            if (req_align > 1 && (req_align & (req_align - 1)) == 0) {
                body << "    and.b64 %kg_tmp64, %kg_addr, " << (req_align - 1) << ";\n";
                body << "    setp.eq.u64 %kg_p2, %kg_tmp64, 0;\n";
                body << "    and.pred %kg_ok, %kg_ok, %kg_p2;\n";
            }
        };
        if (hoisted_ptr_params.count(pidx) > 0) {
            auto hpit = hoist_plans.find(pidx);
            const uint64_t pre_w = (hpit != hoist_plans.end())
                                       ? (is_write ? hpit->second.common_write_w : hpit->second.common_read_w)
                                       : 0ULL;
            const uint32_t fold_al = (hpit != hoist_plans.end())
                                         ? (is_write ? hpit->second.folded_write_align : hpit->second.folded_read_align)
                                         : 0u;
            std::string base_r = "%kg_base_" + std::to_string(pidx);
            std::string size_r = (is_write ? "%kg_wsize_" : "%kg_rsize_") + std::to_string(pidx);
            body << "    sub.u64 %kg_off, %kg_addr, " << base_r << ";\n";
            if (!dyn_width_u64.empty()) {
                body << "    add.u64 %kg_tmp64, %kg_off, " << dyn_width_u64 << ";\n";
                body << "    setp.le.u64 %kg_ok, %kg_tmp64, " << size_r << ";\n";
                body << "    setp.ge.u64 %kg_p2, %kg_tmp64, %kg_off;\n";
                body << "    and.pred %kg_ok, %kg_ok, %kg_p2;\n";
            } else if (!dyn_width_u32.empty()) {
                body << "    cvt.u64.u32 %kg_tmp64, " << dyn_width_u32 << ";\n";
                body << "    add.u64 %kg_tmp64, %kg_off, %kg_tmp64;\n";
                body << "    setp.le.u64 %kg_ok, %kg_tmp64, " << size_r << ";\n";
                body << "    setp.ge.u64 %kg_p2, %kg_tmp64, %kg_off;\n";
                body << "    and.pred %kg_ok, %kg_ok, %kg_p2;\n";
            } else if (width_bytes <= 1 || (pre_w > 1 && width_bytes == pre_w)) {
                body << "    setp.lt.u64 %kg_ok, %kg_off, " << size_r << ";\n";
            } else {
                body << "    add.u64 %kg_tmp64, %kg_off, " << width_bytes << ";\n";
                body << "    setp.le.u64 %kg_ok, %kg_tmp64, " << size_r << ";\n";
                body << "    setp.ge.u64 %kg_p2, %kg_tmp64, %kg_off;\n";
                body << "    and.pred %kg_ok, %kg_ok, %kg_p2;\n";
            }
            if (fold_al == 0u || static_cast<uint64_t>(fold_al) != req_align) {
                emit_align_guard();
            }
            return;
        }

        // Spill-free On-Demand Direct Param Bounds (for high-register-pressure MMA/Attention kernels:
        // 0 persistent hoisted regs, 2 RO-cached loads from param_bounds[pidx], out-of-line cold binary search!)
        if (ondemand_direct_ptrs.count(pidx) > 0 && pidx >= 0 &&
            pidx < static_cast<int>(KG_MAX_PARAMS) && pidx < static_cast<int>(fn.params.size())) {
            const uint32_t pb_off = ctx_off::PARAM_BOUNDS + 32u * static_cast<uint32_t>(pidx);
            const uint32_t sz_pb_off = pb_off + (is_write ? 24u : 16u);
            const uint32_t size_off = is_write ? 16u : 8u;
            const std::string cold_od = pfx + "_ODC_" + std::to_string(site_id);
            const std::string bs_od   = pfx + "_ODBS_" + std::to_string(site_id);
            const std::string bsd_od  = pfx + "_ODBSD_" + std::to_string(site_id);
            const std::string chk_od  = pfx + "_ODCHK_" + std::to_string(site_id);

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

            body << "    ld.param.u64 %kg_lim, [" << fn.params[pidx].name << "];\n";
            body << "    ld.global.nc.v2.u64 {%kg_tmp64, %kg_scan_b}, [%kg_ctx + " << pb_off << "];\n";
            body << "    setp.ne.u64 %kg_p, %kg_lim, %kg_tmp64;\n";
            if (bdepth > 0) {
                // Inside nested `{ ... }` scope: `chk_od` is lexically scoped, so emit fallback inline!
                body << "    @%kg_p bra " << cold_od << ";\n";
                body << "    ld.global.nc.u64 %kg_scan_s, [%kg_ctx + " << sz_pb_off << "];\n";
                body << "    bra " << chk_od << ";\n";
                emit_od_cold_search(body);
            } else {
                body << "    @%kg_p bra " << cold_od << ";\n";
                body << "    ld.global.nc.u64 %kg_scan_s, [%kg_ctx + " << sz_pb_off << "];\n";
                emit_od_cold_search(cold);
            }
            body << chk_od << ":\n";
            body << "    sub.u64 %kg_off, %kg_addr, %kg_scan_b;\n";
            if (!dyn_width_u64.empty()) {
                body << "    add.u64 %kg_tmp64, %kg_off, " << dyn_width_u64 << ";\n";
            } else if (!dyn_width_u32.empty()) {
                body << "    cvt.u64.u32 %kg_tmp64, " << dyn_width_u32 << ";\n";
                body << "    add.u64 %kg_tmp64, %kg_off, %kg_tmp64;\n";
            } else {
                body << "    add.u64 %kg_tmp64, %kg_off, " << width_bytes << ";\n";
            }
            body << "    setp.le.u64 %kg_ok, %kg_tmp64, %kg_scan_s;\n";
            body << "    setp.ge.u64 %kg_p2, %kg_tmp64, %kg_off;\n";
            body << "    and.pred %kg_ok, %kg_ok, %kg_p2;\n";
            emit_align_guard();
            return;
        }

        std::string hit_lbl    = pfx + "_OHIT_" + std::to_string(site_id);
        std::string bs_lbl     = pfx + "_OBS_" + std::to_string(site_id);
        std::string bsdone_lbl = pfx + "_OBSD_" + std::to_string(site_id);
        std::string done_lbl   = pfx + "_ODONE_" + std::to_string(site_id);
        uint32_t size_off = is_write ? 16 : 8;

        body << "    setp.eq.u32 %kg_ok, 0, 1;\n";
        body << "    ld.global.nc.u32 %kg_nreg, [%kg_ctx + " << ctx_off::NUM_REGIONS << "];\n";
        if (pidx >= 0 && pidx < static_cast<int>(KG_MAX_PARAMS)) {
            body << "    ld.global.nc.u32 %kg_i, [%kg_ctx + " << (ctx_off::PARAM_REGION_MAP + 4u * pidx) << "];\n";
            body << "    setp.lt.u32 %kg_p, %kg_i, %kg_nreg;\n";
            body << "    @%kg_p bra " << hit_lbl << ";\n";
        }
        body << "    setp.eq.u32 %kg_p, %kg_nreg, 0;\n";
        body << "    @%kg_p bra " << done_lbl << ";\n";
        body << "    ld.global.nc.u64 %kg_scan_p, [%kg_ctx + " << ctx_off::REGIONS_DPTR << "];\n";
        body << "    mov.u32 %kg_blo, 0;\n";
        body << "    mov.u32 %kg_bhi, %kg_nreg;\n";
        body << bs_lbl << ":\n";
        body << "    setp.ge.u32 %kg_p, %kg_blo, %kg_bhi;\n";
        body << "    @%kg_p bra " << bsdone_lbl << ";\n";
        body << "    add.u32 %kg_bmid, %kg_blo, %kg_bhi;\n";
        body << "    shr.u32 %kg_bmid, %kg_bmid, 1;\n";
        body << "    cvt.u64.u32 %kg_tmp64, %kg_bmid;\n";
        body << "    shl.b64 %kg_tmp64, %kg_tmp64, 5;\n";
        body << "    add.u64 %kg_tmp64, %kg_scan_p, %kg_tmp64;\n";
        body << "    ld.global.nc.u64 %kg_scan_b, [%kg_tmp64 + 0];\n";
        body << "    setp.le.u64 %kg_p, %kg_scan_b, %kg_addr;\n";
        body << "    @%kg_p add.u32 %kg_blo, %kg_bmid, 1;\n";
        body << "    @!%kg_p mov.u32 %kg_bhi, %kg_bmid;\n";
        body << "    bra " << bs_lbl << ";\n";
        body << bsdone_lbl << ":\n";
        body << "    setp.eq.u32 %kg_p, %kg_blo, 0;\n";
        body << "    @%kg_p bra " << done_lbl << ";\n";
        body << "    sub.u32 %kg_i, %kg_blo, 1;\n";
        body << hit_lbl << ":\n";
        body << "    ld.global.nc.u64 %kg_scan_p, [%kg_ctx + " << ctx_off::REGIONS_DPTR << "];\n";
        body << "    cvt.u64.u32 %kg_tmp64, %kg_i;\n";
        body << "    shl.b64 %kg_tmp64, %kg_tmp64, 5;\n";
        body << "    add.u64 %kg_scan_p, %kg_scan_p, %kg_tmp64;\n";
        body << "    ld.global.nc.u64 %kg_scan_b, [%kg_scan_p + 0];\n";
        body << "    ld.global.nc.u64 %kg_scan_s, [%kg_scan_p + " << size_off << "];\n";
        body << "    sub.u64 %kg_off, %kg_addr, %kg_scan_b;\n";
        if (!dyn_width_u64.empty()) {
            body << "    add.u64 %kg_tmp64, %kg_off, " << dyn_width_u64 << ";\n";
        } else if (!dyn_width_u32.empty()) {
            body << "    cvt.u64.u32 %kg_tmp64, " << dyn_width_u32 << ";\n";
            body << "    add.u64 %kg_tmp64, %kg_off, %kg_tmp64;\n";
        } else {
            body << "    add.u64 %kg_tmp64, %kg_off, " << width_bytes << ";\n";
        }
        body << "    setp.le.u64 %kg_ok, %kg_tmp64, %kg_scan_s;\n";
        body << "    setp.ge.u64 %kg_p2, %kg_tmp64, %kg_off;\n";
        body << "    and.pred %kg_ok, %kg_ok, %kg_p2;\n";
        body << done_lbl << ":\n";
        emit_align_guard();
    };

    auto emit_global_arena_scan_check = [&](int site_id, bool is_write, uint64_t width_bytes, bool allow_local_space,
                                            uint64_t req_align = 1, const std::string& dyn_width_u32 = "") {
        std::string gscan_lbl  = pfx + "_GSCAN_" + std::to_string(site_id);
        std::string bs_lbl     = pfx + "_ABS_" + std::to_string(site_id);
        std::string bsdone_lbl = pfx + "_ABSD_" + std::to_string(site_id);
        std::string modg_lbl   = pfx + "_MODG_" + std::to_string(site_id);
        std::string done_lbl   = pfx + "_ADONE_" + std::to_string(site_id);
        uint32_t size_off = is_write ? 16 : 8;
        body << "    setp.eq.u32 %kg_ok, 0, 1;\n";
        if (allow_local_space) {
            std::string nloc_lbl = pfx + "_NLOC_" + std::to_string(site_id);
            body << "    isspacep.local %kg_p, %kg_addr;\n";
            if (cfg.analysis.enable_local_checks) {
                body << "    @!%kg_p bra " << nloc_lbl << ";\n";
                body << "    cvta.to.local.u64 %kg_off, %kg_addr;\n";
                // Soundness: subtract each declared .local symbol base so generic pointers can NEVER
                // access ptxas register spill frames! If no .local symbols exist, %kg_ok remains false.
                for (const auto& ld : fn.local_decls) {
                    if (ld.byte_size == 0) continue;
                    body << "    mov.u64 %kg_scan_b, " << ld.name << ";\n";
                    body << "    sub.u64 %kg_scan_s, %kg_off, %kg_scan_b;\n";
                    body << "    add.u64 %kg_tmp64, %kg_scan_s, " << width_bytes << ";\n";
                    body << "    setp.le.u64 %kg_p2, %kg_tmp64, " << ld.byte_size << ";\n";
                    body << "    setp.ge.u64 %kg_p, %kg_tmp64, %kg_scan_s;\n";
                    body << "    and.pred %kg_p2, %kg_p2, %kg_p;\n";
                    body << "    or.pred %kg_ok, %kg_ok, %kg_p2;\n";
                }
                for (int cs = 0; cs < my_caller_local_slots; ++cs) {
                    body << "    sub.u64 %kg_scan_s, %kg_off, %kg_cloc_b_" << cs << ";\n";
                    body << "    add.u64 %kg_tmp64, %kg_scan_s, " << width_bytes << ";\n";
                    body << "    setp.le.u64 %kg_p2, %kg_tmp64, %kg_cloc_s_" << cs << ";\n";
                    body << "    setp.ge.u64 %kg_p, %kg_tmp64, %kg_scan_s;\n";
                    body << "    and.pred %kg_p2, %kg_p2, %kg_p;\n";
                    body << "    or.pred %kg_ok, %kg_ok, %kg_p2;\n";
                }
                body << "    bra " << done_lbl << ";\n";
                body << nloc_lbl << ":\n";
            } else {
                body << "    @%kg_p setp.eq.u32 %kg_ok, 0, 0;\n";
                body << "    @%kg_p bra " << done_lbl << ";\n";
            }
            if (!is_write) {
                std::string nconst_lbl = pfx + "_NCONST_" + std::to_string(site_id);
                body << "    isspacep.const %kg_p, %kg_addr;\n";
                body << "    @!%kg_p bra " << nconst_lbl << ";\n";
                body << "    cvta.to.const.u64 %kg_off, %kg_addr;\n";
                // Soundness: validate .const read against declared .const symbol bounds (never blind allow!)
                for (const auto& cd : all_const_decls) {
                    body << "    mov.u64 %kg_scan_b, " << cd.name << ";\n";
                    body << "    sub.u64 %kg_scan_s, %kg_off, %kg_scan_b;\n";
                    body << "    add.u64 %kg_tmp64, %kg_scan_s, " << width_bytes << ";\n";
                    body << "    setp.le.u64 %kg_p2, %kg_tmp64, " << cd.byte_size << ";\n";
                    body << "    setp.ge.u64 %kg_p, %kg_tmp64, %kg_scan_s;\n";
                    body << "    and.pred %kg_p2, %kg_p2, %kg_p;\n";
                    body << "    or.pred %kg_ok, %kg_ok, %kg_p2;\n";
                }
                body << "    bra " << done_lbl << ";\n";
                body << nconst_lbl << ":\n";
            }
            body << "    isspacep.shared %kg_p, %kg_addr;\n";
            body << "    @!%kg_p bra " << gscan_lbl << ";\n";
            body << "    cvta.to.shared.u64 %kg_off, %kg_addr;\n";
            if (can_enumerate_user_shared) {
                bool loaded_dyn_lim = false;
                for (const auto& ur : user_shared_regions) {
                    if (ur.is_extern && !loaded_dyn_lim) {
                        body << "    ld.global.nc.u32 %kg_slim, [%kg_ctx + " << ctx_off::SMEM_LIMIT << "];\n";
                        body << "    cvt.u64.u32 %kg_lim, %kg_slim;\n";
                        loaded_dyn_lim = true;
                    }
                    body << "    mov.u64 %kg_scan_b, " << ur.name << ";\n";
                    body << "    sub.u64 %kg_scan_s, %kg_off, %kg_scan_b;\n";
                    body << "    add.u64 %kg_tmp64, %kg_scan_s, " << width_bytes << ";\n";
                    if (ur.is_extern) {
                        body << "    setp.le.u64 %kg_p2, %kg_tmp64, %kg_lim;\n";
                    } else {
                        body << "    setp.le.u64 %kg_p2, %kg_tmp64, " << ur.byte_size << ";\n";
                    }
                    body << "    setp.ge.u64 %kg_p, %kg_tmp64, %kg_scan_s;\n";
                    body << "    and.pred %kg_p2, %kg_p2, %kg_p;\n";
                    body << "    or.pred %kg_ok, %kg_ok, %kg_p2;\n";
                }
            } else {
                emit_load_fallback_smem_limit_u32();
                body << "    cvt.u64.u32 %kg_lim, %kg_slim;\n";
                body << "    add.u64 %kg_tmp64, %kg_off, " << width_bytes << ";\n";
                body << "    setp.le.u64 %kg_ok, %kg_tmp64, %kg_lim;\n";
                body << "    setp.ge.u64 %kg_p2, %kg_tmp64, %kg_off;\n";
                body << "    and.pred %kg_ok, %kg_ok, %kg_p2;\n";
                emit_reject_kg_shared_overlap_u64("%kg_off", "%kg_tmp64");
            }
            body << "    bra " << done_lbl << ";\n";
            body << gscan_lbl << ":\n";
        }
        body << "    ld.global.nc.u32 %kg_nreg, [%kg_ctx + " << ctx_off::NUM_REGIONS << "];\n";
        body << "    setp.eq.u32 %kg_p, %kg_nreg, 0;\n";
        body << "    @%kg_p bra " << modg_lbl << ";\n";
        body << "    ld.global.nc.u64 %kg_scan_p, [%kg_ctx + " << ctx_off::REGIONS_DPTR << "];\n";
        body << "    mov.u32 %kg_blo, 0;\n";
        body << "    mov.u32 %kg_bhi, %kg_nreg;\n";
        body << bs_lbl << ":\n";
        body << "    setp.ge.u32 %kg_p, %kg_blo, %kg_bhi;\n";
        body << "    @%kg_p bra " << bsdone_lbl << ";\n";
        body << "    add.u32 %kg_bmid, %kg_blo, %kg_bhi;\n";
        body << "    shr.u32 %kg_bmid, %kg_bmid, 1;\n";
        body << "    cvt.u64.u32 %kg_tmp64, %kg_bmid;\n";
        body << "    shl.b64 %kg_tmp64, %kg_tmp64, 5;\n";
        body << "    add.u64 %kg_tmp64, %kg_scan_p, %kg_tmp64;\n";
        body << "    ld.global.nc.u64 %kg_scan_b, [%kg_tmp64 + 0];\n";
        body << "    setp.le.u64 %kg_p, %kg_scan_b, %kg_addr;\n";
        body << "    @%kg_p add.u32 %kg_blo, %kg_bmid, 1;\n";
        body << "    @!%kg_p mov.u32 %kg_bhi, %kg_bmid;\n";
        body << "    bra " << bs_lbl << ";\n";
        body << bsdone_lbl << ":\n";
        body << "    setp.eq.u32 %kg_p, %kg_blo, 0;\n";
        body << "    @%kg_p bra " << modg_lbl << ";\n";
        body << "    sub.u32 %kg_i, %kg_blo, 1;\n";
        body << "    cvt.u64.u32 %kg_tmp64, %kg_i;\n";
        body << "    shl.b64 %kg_tmp64, %kg_tmp64, 5;\n";
        body << "    add.u64 %kg_scan_p, %kg_scan_p, %kg_tmp64;\n";
        body << "    ld.global.nc.u64 %kg_scan_b, [%kg_scan_p + 0];\n";
        body << "    ld.global.nc.u64 %kg_scan_s, [%kg_scan_p + " << size_off << "];\n";
        body << "    sub.u64 %kg_off, %kg_addr, %kg_scan_b;\n";
        if (!dyn_width_u32.empty()) {
            body << "    cvt.u64.u32 %kg_tmp64, " << dyn_width_u32 << ";\n";
            body << "    add.u64 %kg_tmp64, %kg_off, %kg_tmp64;\n";
        } else {
            body << "    add.u64 %kg_tmp64, %kg_off, " << width_bytes << ";\n";
        }
        body << "    setp.le.u64 %kg_ok, %kg_tmp64, %kg_scan_s;\n";
        body << "    setp.ge.u64 %kg_p2, %kg_tmp64, %kg_off;\n";
        body << "    and.pred %kg_ok, %kg_ok, %kg_p2;\n";
        body << modg_lbl << ":\n";
        if (!mod.module_global_decls.empty() && mod.module_global_decls.size() <= 16) {
            for (const auto& gd : mod.module_global_decls) {
                if (gd.is_extern || gd.byte_size == 0) continue;
                if (allow_local_space) {
                    body << "    cvta.global.u64 %kg_scan_b, " << gd.name << ";\n";
                } else {
                    body << "    mov.u64 %kg_scan_b, " << gd.name << ";\n";
                }
                body << "    sub.u64 %kg_off, %kg_addr, %kg_scan_b;\n";
                if (!dyn_width_u32.empty()) {
                    body << "    cvt.u64.u32 %kg_tmp64, " << dyn_width_u32 << ";\n";
                    body << "    add.u64 %kg_tmp64, %kg_off, %kg_tmp64;\n";
                } else {
                    body << "    add.u64 %kg_tmp64, %kg_off, " << width_bytes << ";\n";
                }
                body << "    setp.le.u64 %kg_p2, %kg_tmp64, " << gd.byte_size << ";\n";
                body << "    setp.ge.u64 %kg_p, %kg_tmp64, %kg_off;\n";
                body << "    and.pred %kg_p2, %kg_p2, %kg_p;\n";
                body << "    or.pred %kg_ok, %kg_ok, %kg_p2;\n";
            }
        }
        body << done_lbl << ":\n";
        if (req_align > 1 && (req_align & (req_align - 1)) == 0) {
            body << "    and.b64 %kg_tmp64, %kg_addr, " << (req_align - 1) << ";\n";
            body << "    setp.eq.u64 %kg_p2, %kg_tmp64, 0;\n";
            body << "    and.pred %kg_ok, %kg_ok, %kg_p2;\n";
        }
    };

    auto emit_guarded_mem_exec = [&](const PtxStmt& st, bool is_load, const std::string& bare_inst,
                                     bool require_full_warp_conv = false) {
        const bool has_dst_regs = is_load || !st.mem.dst_regs.empty();
        if (st.mem.is_warp_collective) {
            if (require_full_warp_conv) {
                const int wcid = site_counter++;
                const std::string wcflt_lbl = pfx + "_MWCFLT_" + std::to_string(wcid);
                body << "    activemask.b32 %kg_amask;\n";
                body << "    setp.eq.u32 %kg_p2, %kg_amask, 4294967295;\n";
                if (st.guard_pred.empty()) {
                    body << "    vote.sync.all.pred %kg_wok, %kg_ok, %kg_amask;\n";
                    body << "    and.pred %kg_wok, %kg_wok, %kg_p2;\n";
                    body << "    @%kg_wok " << bare_inst << "\n";
                    if (has_dst_regs && !st.mem.is_wgmma) {
                        for (const auto& dr : st.mem.dst_regs) {
                            if (dr == "_") continue;
                            body << "    @!%kg_wok "
                                 << zero_init_instruction_for_reg(dr, fn, st.modifiers) << "\n";
                        }
                    }
                    body << "    @!%kg_p2 bra " << wcflt_lbl << ";\n";
                } else {
                    body << "    vote.sync.all.pred %kg_wok, %kg_orig, %kg_amask;\n";
                    body << "    and.pred %kg_p2, %kg_p2, %kg_wok;\n";
                    body << "    not.pred %kg_wok, %kg_orig;\n";
                    body << "    or.pred %kg_wok, %kg_wok, %kg_ok;\n";
                    body << "    vote.sync.all.pred %kg_wok, %kg_wok, %kg_amask;\n";
                    body << "    and.pred %kg_wok, %kg_wok, %kg_orig;\n";
                    body << "    and.pred %kg_wok, %kg_wok, %kg_p2;\n";
                    body << "    @%kg_wok " << bare_inst << "\n";
                    if (has_dst_regs && !st.mem.is_wgmma) {
                        for (const auto& dr : st.mem.dst_regs) {
                            if (dr == "_") continue;
                            body << "    @!%kg_wok "
                                 << zero_init_instruction_for_reg(dr, fn, st.modifiers) << "\n";
                        }
                    }
                    body << "    not.pred %kg_p2, %kg_p2;\n";
                    body << "    and.pred %kg_p2, %kg_orig, %kg_p2;\n";
                    body << "    @%kg_p2 bra " << wcflt_lbl << ";\n";
                }
                cold << wcflt_lbl << ":\n";
                if (!ctx_reload_inst.empty()) cold << ctx_reload_inst;
                if (use_atomic_free_fault) {
                    cold << "    st.global.u8 [%kg_ctx + " << (ctx_off::FAULT_FLAGS + 4u) << "], 1;\n";
                    cold << "    st.global.u32 [%kg_ctx + " << ctx_off::FAULT_COUNT << "], 1;\n";
                } else {
                    cold << "    atom.global.or.b32 %kg_tmp32, [%kg_ctx + " << ctx_off::FAULT_BITMAP
                         << "], " << KG_FAULT_BARRIER_DIVERGENT << ";\n";
                    cold << "    atom.global.add.u32 %kg_tmp32, [%kg_ctx + " << ctx_off::FAULT_COUNT << "], 1;\n";
                }
                cold << "    st.global.cg.u32 [%kg_ctx + " << ctx_off::ABORT_FLAG << "], 1;\n";
                emit_set_local_abort_flags(cold);
                cold << "    bra " << safe_exit << ";\n";
                return;
            }
            if (st.guard_pred.empty()) {
                body << "    activemask.b32 %kg_amask;\n";
                body << "    vote.sync.all.pred %kg_wok, %kg_ok, %kg_amask;\n";
                body << "    @%kg_wok " << bare_inst << "\n";
            } else {
                body << "    not.pred %kg_wok, %kg_orig;\n";
                body << "    or.pred %kg_wok, %kg_wok, %kg_ok;\n";
                body << "    activemask.b32 %kg_amask;\n";
                body << "    vote.sync.all.pred %kg_wok, %kg_wok, %kg_amask;\n";
                body << "    and.pred %kg_wok, %kg_wok, %kg_orig;\n";
                body << "    @%kg_wok " << bare_inst << "\n";
            }
            if (has_dst_regs && !st.mem.is_wgmma) {
                for (const auto& dr : st.mem.dst_regs) {
                    if (dr == "_") continue;
                    body << "    @!%kg_wok "
                         << zero_init_instruction_for_reg(dr, fn, st.modifiers) << "\n";
                }
            }
        } else {
            body << "    @%kg_eff " << bare_inst << "\n";
            if (has_dst_regs) {
                for (const auto& dr : st.mem.dst_regs) {
                    if (dr == "_") continue;
                    body << "    @%kg_p "
                         << zero_init_instruction_for_reg(dr, fn, st.modifiers) << "\n";
                }
            }
        }
    };

    bdepth = 0;
    for (const auto& st : fn.stmts) {
        if (st.kind == PtxStmtKind::BlockOpen) { flush_bb_fault(); ++bdepth; body << st.raw_line << "\n"; continue; }
        if (st.kind == PtxStmtKind::BlockClose) { flush_bb_fault(); --bdepth; body << st.raw_line << "\n"; continue; }

        if (bdepth == 0 && st.kind == PtxStmtKind::Directive && st.is_hoistable_decl) {
            continue;
        }

        if (st.kind != PtxStmtKind::Instruction) {
            if (st.kind == PtxStmtKind::Label) flush_bb_fault();
            body << format_stmt_with_label_suffix(st, fn_labels, label_suffix) << "\n";
            continue;
        }

        // Flush any coalesced BB fault before any CFG boundary, call, barrier, warp collective, exit, trap, or watchdog!
        if (st.is_branch || st.is_brx_idx || st.is_ret_or_exit || st.is_call ||
            st.is_barrier || st.is_cta_barrier || st.is_warp_barrier || st.is_warp_collective_op ||
            st.is_trap_or_brkpt || st.is_assertfail_call ||
            latch_to_loop.count(st.id) > 0) {
            flush_bb_fault();
        }

        // 1) Loop Back-Edge Watchdog (F4)
        auto lit = latch_to_loop.find(st.id);
        if (lit != latch_to_loop.end()) {
            int wd_id = site_counter++;
            std::string wd_lbl = pfx + "_WD_" + std::to_string(wd_id);
            std::string wd_ret = pfx + "_WD_RET_" + std::to_string(wd_id);
            std::string wd_noab = pfx + "_WD_NOAB_" + std::to_string(wd_id);
            body << "    add.u32 %kg_loop_cnt, %kg_loop_cnt, 1;\n";
            body << "    and.b32 %kg_tmp32, %kg_loop_cnt, %kg_stride_mask;\n";
            body << "    setp.eq.u32 %kg_p, %kg_tmp32, 0;\n";
            std::ostream& wd_dst = (bdepth > 0) ? body : cold;
            if (bdepth > 0) {
                body << "    @!%kg_p bra " << wd_ret << ";\n";
            } else {
                body << "    @%kg_p bra " << wd_lbl << ";\n";
                body << wd_ret << ":\n";
            }

            wd_dst << wd_lbl << ":\n";
            if (!ctx_reload_inst.empty()) wd_dst << ctx_reload_inst;
            if (wd_bar_id >= 0 && eff_uniform_bars_kept > 0 && !has_soft_barriers) {
                // CTA-Uniform Hardware Reduction Watchdog: all threads in the CTA agree on abort
                // via 1-instruction `bar.red.or.pred`, keeping all CTA-uniform `bar.sync` native!
                std::string wd_red = pfx + "_WD_RED_" + std::to_string(wd_id);
                wd_dst << "    ld.global.cg.u32 %kg_tmp32, [%kg_ctx + " << ctx_off::ABORT_FLAG << "];\n";
                wd_dst << "    setp.ne.u32 %kg_p, %kg_tmp32, 0;\n";
                wd_dst << "    setp.eq.u32 %kg_p2, 0, 1;\n";
                wd_dst << "    setp.eq.u64 %kg_ok, %kg_budget, 0;\n";
                wd_dst << "    @%kg_ok bra " << wd_red << ";\n";
                wd_dst << "    mov.u64 %kg_tmp64, %clock64;\n";
                wd_dst << "    sub.u64 %kg_tmp64, %kg_tmp64, %kg_t0;\n";
                wd_dst << "    setp.gt.u64 %kg_p2, %kg_tmp64, %kg_budget;\n";
                wd_dst << "    or.pred %kg_p, %kg_p, %kg_p2;\n";
                wd_dst << wd_red << ":\n";
                wd_dst << "    bar.red.or.pred %kg_p, " << wd_bar_id << ", %kg_p;\n";
                wd_dst << "    @!%kg_p bra " << wd_ret << ";\n";
                if (use_atomic_free_fault) {
                    wd_dst << "    @%kg_p2 st.global.u8 [%kg_ctx + " << (ctx_off::FAULT_FLAGS + 3u) << "], 1;\n";
                } else {
                    wd_dst << "    @%kg_p2 atom.global.or.b32 %kg_tmp32, [%kg_ctx + " << ctx_off::FAULT_BITMAP
                           << "], " << KG_FAULT_TIMEOUT << ";\n";
                }
                wd_dst << "    @%kg_p2 st.global.cg.u32 [%kg_ctx + " << ctx_off::ABORT_FLAG << "], 1;\n";
                wd_dst << "    bra " << safe_exit << ";\n";
            } else {
                if (eff_uniform_bars_kept == 0) {
                    wd_dst << "    ld.global.cg.u32 %kg_tmp32, [%kg_ctx + " << ctx_off::ABORT_FLAG << "];\n";
                    wd_dst << "    setp.ne.u32 %kg_p, %kg_tmp32, 0;\n";
                    if (has_soft_barriers || has_soft_wbar) {
                        wd_dst << "    @!%kg_p bra " << wd_noab << ";\n";
                        emit_set_local_abort_flags(wd_dst);
                        wd_dst << "    bra " << safe_exit << ";\n";
                        wd_dst << wd_noab << ":\n";
                    } else {
                        wd_dst << "    @%kg_p bra " << safe_exit << ";\n";
                    }
                }
                wd_dst << "    setp.eq.u64 %kg_p, %kg_budget, 0;\n";
                wd_dst << "    @%kg_p bra " << wd_ret << ";\n";
                wd_dst << "    mov.u64 %kg_tmp64, %clock64;\n";
                wd_dst << "    sub.u64 %kg_tmp64, %kg_tmp64, %kg_t0;\n";
                wd_dst << "    setp.gt.u64 %kg_p, %kg_tmp64, %kg_budget;\n";
                wd_dst << "    @!%kg_p bra " << wd_ret << ";\n";
                if (use_atomic_free_fault) {
                    wd_dst << "    st.global.u8 [%kg_ctx + " << (ctx_off::FAULT_FLAGS + 3u) << "], 1;\n";
                } else {
                    wd_dst << "    atom.global.or.b32 %kg_tmp32, [%kg_ctx + " << ctx_off::FAULT_BITMAP
                           << "], " << KG_FAULT_TIMEOUT << ";\n";
                }
                wd_dst << "    st.global.cg.u32 [%kg_ctx + " << ctx_off::ABORT_FLAG << "], 1;\n";
                emit_set_local_abort_flags(wd_dst);
                wd_dst << "    bra " << safe_exit << ";\n";
            }
            if (bdepth > 0) {
                body << wd_ret << ":\n";
            }
        }

        // 1b) Soft Device Assert / Trap / Brkpt Rewriting (prevents sticky CUDA_ERROR_ASSERT)
        if (!cfg.clamping_only_sfi && (st.is_trap_or_brkpt || st.is_assertfail_call)) {
            int aid = site_counter++;
            std::string af_lbl = pfx + "_ASSERT_" + std::to_string(aid);
            if (st.guard_pred.empty()) {
                body << "    bra " << af_lbl << ";\n";
            } else {
                body << "    @" << (st.guard_negated ? "!" : "") << st.guard_pred << " bra " << af_lbl << ";\n";
            }
            cold << af_lbl << ":\n";
            if (!ctx_reload_inst.empty()) cold << ctx_reload_inst;
            if (use_atomic_free_fault) {
                cold << "    st.global.u8 [%kg_ctx + " << (ctx_off::FAULT_FLAGS + 7u) << "], 1;\n";
                cold << "    st.global.u32 [%kg_ctx + " << ctx_off::FAULT_COUNT << "], 1;\n";
                cold << "    st.global.u32 [%kg_ctx + " << ctx_off::FIRST_FAULT_PC_ID << "], " << aid << ";\n";
            } else {
                cold << "    atom.global.or.b32 %kg_tmp32, [%kg_ctx + " << ctx_off::FAULT_BITMAP
                     << "], " << KG_FAULT_DEVICE_ASSERT << ";\n";
                cold << "    atom.global.add.u32 %kg_tmp32, [%kg_ctx + " << ctx_off::FAULT_COUNT << "], 1;\n";
                cold << "    setp.eq.u32 %kg_p, %kg_tmp32, 0;\n";
                cold << "    @%kg_p st.global.u32 [%kg_ctx + " << ctx_off::FIRST_FAULT_PC_ID << "], " << aid << ";\n";
            }
            cold << "    st.global.cg.u32 [%kg_ctx + " << ctx_off::ABORT_FLAG << "], 1;\n";
            emit_set_local_abort_flags(cold);
            cold << "    bra " << safe_exit << ";\n";
            continue;
        }

        // 1c) .func Call Rewriting (ExtraParam %kg_ctx + W1.4b caller .local valid range propagation)
        if (st.is_call) {
            const bool pass_ctx =
                (cfg.abi_mode == CtxAbiMode::ExtraParam) && instrumented_funcs.count(st.call_target) > 0;
            int callee_loc_slots = 0;
            {
                auto lcit = func_caller_local_slots.find(st.call_target);
                if (lcit != func_caller_local_slots.end()) callee_loc_slots = lcit->second;
            }
            if (pass_ctx || callee_loc_slots > 0) {
                bool reg_abi = false;
                auto fit = func_uses_reg_params.find(st.call_target);
                if (fit != func_uses_reg_params.end()) reg_abi = fit->second;
                std::string gprefix;
                if (!st.guard_pred.empty()) {
                    gprefix = "@" + std::string(st.guard_negated ? "!" : "") + st.guard_pred + " ";
                }
                // Build caller local range sources: own non-zero .local decls, then incoming %kg_cloc_*
                struct LocalSrc {
                    bool is_sym = false;
                    bool is_incoming = false;
                    std::string sym_name;
                    uint64_t sym_size = 0;
                    int incoming_idx = -1;
                };
                std::vector<LocalSrc> loc_srcs;
                for (const auto& ld : fn.local_decls) {
                    if (ld.byte_size == 0) continue;
                    loc_srcs.push_back({true, false, ld.name, ld.byte_size, -1});
                    if (static_cast<int>(loc_srcs.size()) >= callee_loc_slots) break;
                }
                for (int cs = 0; cs < my_caller_local_slots && static_cast<int>(loc_srcs.size()) < callee_loc_slots; ++cs) {
                    loc_srcs.push_back({false, true, "", 0, cs});
                }

                if (reg_abi && callee_loc_slots == 0) {
                    body << "    " << gprefix
                         << append_args_to_call_bare(st.bare_instruction, st.call_target, "%kg_ctx") << "\n";
                } else {
                    int cid = site_counter++;
                    std::vector<std::string> extra_args;
                    body << "    {\n";
                    if (reg_abi) {
                        if (pass_ctx) extra_args.push_back("%kg_ctx");
                        for (int s = 0; s < callee_loc_slots; ++s) {
                            std::string rb = "%kg_clb_" + std::to_string(cid) + "_" + std::to_string(s);
                            std::string rs = "%kg_cls_" + std::to_string(cid) + "_" + std::to_string(s);
                            body << "        .reg .u64 " << rb << ", " << rs << ";\n";
                            if (s < static_cast<int>(loc_srcs.size())) {
                                const auto& ls = loc_srcs[s];
                                if (ls.is_sym) {
                                    body << "        mov.u64 " << rb << ", " << ls.sym_name << ";\n";
                                    body << "        mov.u64 " << rs << ", " << ls.sym_size << ";\n";
                                } else {
                                    body << "        mov.u64 " << rb << ", %kg_cloc_b_" << ls.incoming_idx << ";\n";
                                    body << "        mov.u64 " << rs << ", %kg_cloc_s_" << ls.incoming_idx << ";\n";
                                }
                            } else {
                                body << "        mov.u64 " << rb << ", 0;\n";
                                body << "        mov.u64 " << rs << ", 0;\n";
                            }
                            extra_args.push_back(rb);
                            extra_args.push_back(rs);
                        }
                    } else {
                        if (pass_ctx) {
                            std::string cp_name = "__kg_call_ctx_" + std::to_string(cid);
                            body << "        .param .u64 " << cp_name << ";\n";
                            body << "        st.param.u64 [" << cp_name << "], %kg_ctx;\n";
                            extra_args.push_back(cp_name);
                        }
                        for (int s = 0; s < callee_loc_slots; ++s) {
                            std::string pb = "__kg_call_lb_" + std::to_string(cid) + "_" + std::to_string(s);
                            std::string ps = "__kg_call_ls_" + std::to_string(cid) + "_" + std::to_string(s);
                            body << "        .param .u64 " << pb << ";\n";
                            body << "        .param .u64 " << ps << ";\n";
                            if (s < static_cast<int>(loc_srcs.size())) {
                                const auto& ls = loc_srcs[s];
                                if (ls.is_sym) {
                                    body << "        mov.u64 %kg_tmp64, " << ls.sym_name << ";\n";
                                    body << "        st.param.u64 [" << pb << "], %kg_tmp64;\n";
                                    body << "        mov.u64 %kg_tmp64, " << ls.sym_size << ";\n";
                                    body << "        st.param.u64 [" << ps << "], %kg_tmp64;\n";
                                } else {
                                    body << "        st.param.u64 [" << pb << "], %kg_cloc_b_" << ls.incoming_idx << ";\n";
                                    body << "        st.param.u64 [" << ps << "], %kg_cloc_s_" << ls.incoming_idx << ";\n";
                                }
                            } else {
                                body << "        mov.u64 %kg_tmp64, 0;\n";
                                body << "        st.param.u64 [" << pb << "], %kg_tmp64;\n";
                                body << "        st.param.u64 [" << ps << "], %kg_tmp64;\n";
                            }
                            extra_args.push_back(pb);
                            extra_args.push_back(ps);
                        }
                    }
                    std::string csv;
                    for (size_t ei = 0; ei < extra_args.size(); ++ei) {
                        if (ei > 0) csv += ", ";
                        csv += extra_args[ei];
                    }
                    body << "        " << gprefix
                         << append_args_to_call_bare(st.bare_instruction, st.call_target, csv) << "\n";
                    body << "    }\n";
                }
                continue;
            }
        }

        // 1d) Bounded-Timeout Per-Warp Soft Barrier (`bar.warp.sync mask`, W1.5a)
        // Zero false positives on Volta+ ITS reconvergence, catches missing lanes & mismatched masks!
        const bool wbar_guard_here =
            st.is_warp_barrier && cfg.inject_barrier_guards && !cfg.clamping_only_sfi &&
            (ana.warp_barrier_needs_guard.count(st.id) > 0 ||
             (enable_checked_warp_guards && ana.warp_barrier_needs_guard_checked.count(st.id) > 0));
        if (wbar_guard_here) {
            int wbid = site_counter++;
            std::string wskip_lbl  = pfx + "_WBSKIP_" + std::to_string(wbid);
            std::string wspin_lbl  = pfx + "_WBSPIN_" + std::to_string(wbid);
            std::string wchk_lbl   = pfx + "_WBCHK_"  + std::to_string(wbid);
            std::string wrel_lbl   = pfx + "_WBREL_"  + std::to_string(wbid);
            std::string wclr_lbl   = pfx + "_WBCLR_"  + std::to_string(wbid);
            std::string wrgo_lbl   = pfx + "_WBRGO_"  + std::to_string(wbid);
            std::string wslp_lbl   = pfx + "_WBSLP_"  + std::to_string(wbid);
            std::string wexit_lbl  = pfx + "_WBEX_"   + std::to_string(wbid);
            std::string wdone_lbl  = pfx + "_WBDN_"   + std::to_string(wbid);
            std::string wflt_lbl   = pfx + "_WBFLT_"  + std::to_string(wbid);
            if (!st.guard_pred.empty()) {
                body << "    @" << (st.guard_negated ? "" : "!") << st.guard_pred << " bra " << wskip_lbl << ";\n";
            }
            // Immediate abort check
            body << "    ld.volatile.shared.u32 %kg_tmp32, [" << wbar_done << " + 128];\n";
            body << "    setp.ne.u32 %kg_p, %kg_tmp32, 0;\n";
            body << "    @%kg_p bra " << safe_exit << ";\n";
            // Validate mask: own lane bit set AND no lane bits outside %kg_wmask
            body << "    mov.u32 %kg_amask, " << st.warp_barrier_mask_expr << ";\n";
            body << "    and.b32 %kg_tmp32, %kg_amask, %kg_lane_bit;\n";
            body << "    setp.eq.u32 %kg_p, %kg_tmp32, 0;\n";
            body << "    not.b32 %kg_i, %kg_wmask;\n";
            body << "    and.b32 %kg_i, %kg_amask, %kg_i;\n";
            body << "    setp.ne.u32 %kg_p2, %kg_i, 0;\n";
            body << "    or.pred %kg_p, %kg_p, %kg_p2;\n";
            body << "    @%kg_p bra " << wflt_lbl << ";\n";
            // Single-lane mask fast path
            body << "    setp.eq.u32 %kg_p, %kg_amask, %kg_lane_bit;\n";
            body << "    @%kg_p bra " << wdone_lbl << ";\n";
            // Publish this lane's desired mask to wbar_mask[ltid]
            body << "    membar.cta;\n";
            body << "    shl.b32 %kg_soff, %kg_warp_idx, 5;\n";
            body << "    mov.u32 %kg_i, %laneid;\n";
            body << "    add.u32 %kg_soff, %kg_soff, %kg_i;\n";
            body << "    shl.b32 %kg_soff, %kg_soff, 2;\n";
            body << "    mov.u64 %kg_tmp64, " << wbar_mask << ";\n";
            body << "    cvt.u64.u32 %kg_off, %kg_soff;\n";
            body << "    add.u64 %kg_tmp64, %kg_tmp64, %kg_off;\n";
            body << "    st.volatile.shared.u32 [%kg_tmp64], %kg_amask;\n";
            body << "    membar.cta;\n";
            // Compute %kg_scan_p = &wbar_done[warp_idx]
            body << "    shl.b32 %kg_soff, %kg_warp_idx, 2;\n";
            body << "    mov.u64 %kg_scan_p, " << wbar_done << ";\n";
            body << "    cvt.u64.u32 %kg_off, %kg_soff;\n";
            body << "    add.u64 %kg_scan_p, %kg_scan_p, %kg_off;\n";
            // Bounded spin loop
            body << wspin_lbl << ":\n";
            body << "    ld.volatile.shared.u32 %kg_tmp32, [%kg_scan_p];\n";
            body << "    and.b32 %kg_i, %kg_tmp32, %kg_lane_bit;\n";
            body << "    setp.ne.u32 %kg_p, %kg_i, 0;\n";
            body << "    @%kg_p bra " << wexit_lbl << ";\n";
            body << "    ld.volatile.shared.u32 %kg_i, [" << wbar_done << " + 128];\n";
            body << "    setp.ne.u32 %kg_p, %kg_i, 0;\n";
            body << "    @%kg_p bra " << safe_exit << ";\n";
            // Lowest-set-bit leader checks if all lanes in %kg_amask have arrived with matching mask & cleared prior done bits
            body << "    sub.u32 %kg_i, %kg_lane_bit, 1;\n";
            body << "    and.b32 %kg_i, %kg_amask, %kg_i;\n";
            body << "    setp.ne.u32 %kg_p, %kg_i, 0;\n";
            body << "    @%kg_p bra " << wslp_lbl << ";\n";
            body << "    and.b32 %kg_i, %kg_tmp32, %kg_amask;\n";
            body << "    setp.ne.u32 %kg_p, %kg_i, 0;\n";
            body << "    @%kg_p bra " << wslp_lbl << ";\n";
            body << "    mov.u32 %kg_blo, %kg_amask;\n";
            body << wchk_lbl << ":\n";
            body << "    setp.eq.u32 %kg_p, %kg_blo, 0;\n";
            body << "    @%kg_p bra " << wrel_lbl << ";\n";
            body << "    bfind.u32 %kg_bmid, %kg_blo;\n";
            body << "    shl.b32 %kg_bhi, 1, %kg_bmid;\n";
            body << "    xor.b32 %kg_blo, %kg_blo, %kg_bhi;\n";
            body << "    shl.b32 %kg_soff, %kg_warp_idx, 5;\n";
            body << "    add.u32 %kg_soff, %kg_soff, %kg_bmid;\n";
            body << "    shl.b32 %kg_soff, %kg_soff, 2;\n";
            body << "    mov.u64 %kg_tmp64, " << wbar_mask << ";\n";
            body << "    cvt.u64.u32 %kg_off, %kg_soff;\n";
            body << "    add.u64 %kg_tmp64, %kg_tmp64, %kg_off;\n";
            body << "    ld.volatile.shared.u32 %kg_tmp32, [%kg_tmp64];\n";
            body << "    setp.ne.u32 %kg_p, %kg_tmp32, %kg_amask;\n";
            body << "    @%kg_p bra " << wslp_lbl << ";\n";
            body << "    bra " << wchk_lbl << ";\n";
            body << wrel_lbl << ":\n";
            body << "    mov.u32 %kg_blo, %kg_amask;\n";
            body << wclr_lbl << ":\n";
            body << "    setp.eq.u32 %kg_p, %kg_blo, 0;\n";
            body << "    @%kg_p bra " << wrgo_lbl << ";\n";
            body << "    bfind.u32 %kg_bmid, %kg_blo;\n";
            body << "    shl.b32 %kg_bhi, 1, %kg_bmid;\n";
            body << "    xor.b32 %kg_blo, %kg_blo, %kg_bhi;\n";
            body << "    shl.b32 %kg_soff, %kg_warp_idx, 5;\n";
            body << "    add.u32 %kg_soff, %kg_soff, %kg_bmid;\n";
            body << "    shl.b32 %kg_soff, %kg_soff, 2;\n";
            body << "    mov.u64 %kg_tmp64, " << wbar_mask << ";\n";
            body << "    cvt.u64.u32 %kg_off, %kg_soff;\n";
            body << "    add.u64 %kg_tmp64, %kg_tmp64, %kg_off;\n";
            body << "    st.volatile.shared.u32 [%kg_tmp64], 0;\n";
            body << "    bra " << wclr_lbl << ";\n";
            body << wrgo_lbl << ":\n";
            body << "    membar.cta;\n";
            body << "    atom.shared.or.b32 %kg_tmp32, [%kg_scan_p], %kg_amask;\n";
            body << "    bra " << wexit_lbl << ";\n";
            body << wslp_lbl << ":\n";
            body << "    setp.eq.u64 %kg_p, %kg_budget, 0;\n";
            body << "    @%kg_p bra " << wspin_lbl << ";\n";
            body << "    mov.u64 %kg_tmp64, %clock64;\n";
            body << "    sub.u64 %kg_tmp64, %kg_tmp64, %kg_t0;\n";
            body << "    setp.gt.u64 %kg_p, %kg_tmp64, %kg_budget;\n";
            body << "    @%kg_p bra " << wflt_lbl << ";\n";
            body << "    nanosleep.u32 32;\n";
            body << "    bra " << wspin_lbl << ";\n";
            body << wexit_lbl << ":\n";
            body << "    not.b32 %kg_i, %kg_lane_bit;\n";
            body << "    atom.shared.and.b32 %kg_tmp32, [%kg_scan_p], %kg_i;\n";
            body << wdone_lbl << ":\n";
            body << "    membar.cta;\n";
            if (!st.guard_pred.empty()) body << wskip_lbl << ":\n";

            cold << wflt_lbl << ":\n";
            if (!ctx_reload_inst.empty()) cold << ctx_reload_inst;
            if (use_atomic_free_fault) {
                cold << "    st.global.u8 [%kg_ctx + " << (ctx_off::FAULT_FLAGS + 4u) << "], 1;\n";
                cold << "    st.global.u32 [%kg_ctx + " << ctx_off::FAULT_COUNT << "], 1;\n";
            } else {
                cold << "    atom.global.or.b32 %kg_tmp32, [%kg_ctx + " << ctx_off::FAULT_BITMAP
                     << "], " << KG_FAULT_BARRIER_DIVERGENT << ";\n";
                cold << "    atom.global.add.u32 %kg_tmp32, [%kg_ctx + " << ctx_off::FAULT_COUNT << "], 1;\n";
            }
            cold << "    st.global.cg.u32 [%kg_ctx + " << ctx_off::ABORT_FLAG << "], 1;\n";
            emit_set_local_abort_flags(cold);
            cold << "    bra " << safe_exit << ";\n";
            continue;
        }

        // 1e) Dynamic Warp-Collective Convergence Guard (W1.5b: shfl/vote/match/redux/elect/mma/wmma/movmatrix)
        const bool wcoll_guard_here =
            st.is_warp_collective_op && cfg.inject_barrier_guards && !cfg.clamping_only_sfi &&
            (ana.warp_collective_needs_guard.count(st.id) > 0 ||
             (enable_checked_warp_guards && ana.warp_collective_needs_guard_checked.count(st.id) > 0));
        if (wcoll_guard_here && st.mem.kind == PtxMemKind::None) {
            int wcid = site_counter++;
            std::string wcskip_lbl = pfx + "_WCSKIP_" + std::to_string(wcid);
            std::string wcflt_lbl  = pfx + "_WCFLT_"  + std::to_string(wcid);
            body << "    activemask.b32 %kg_amask;\n";
            if (st.warp_collective_has_mask && !st.warp_collective_mask_expr.empty()) {
                body << "    mov.u32 %kg_tmp32, " << st.warp_collective_mask_expr << ";\n";
                if (!st.guard_pred.empty()) {
                    if (st.guard_negated) {
                        body << "    not.pred %kg_orig, " << st.guard_pred << ";\n";
                    } else {
                        body << "    mov.pred %kg_orig, " << st.guard_pred << ";\n";
                    }
                    body << "    selp.u32 %kg_tmp32, %kg_tmp32, 0, %kg_orig;\n";
                }
                if (target_sm == 0 || target_sm >= 70) {
                    body << "    match.any.sync.b32 %kg_i, %kg_tmp32, %kg_amask;\n";
                } else {
                    body << "    mov.u32 %kg_i, %kg_amask;\n";
                }
                body << "    mov.u32 %kg_soff, %laneid;\n";
                body << "    shl.b32 %kg_soff, 1, %kg_soff;\n";
                body << "    and.b32 %kg_soff, %kg_tmp32, %kg_soff;\n";
                body << "    setp.ne.u32 %kg_ok, %kg_soff, 0;\n";
                body << "    and.b32 %kg_i, %kg_i, %kg_tmp32;\n";
                body << "    setp.eq.u32 %kg_p2, %kg_i, %kg_tmp32;\n";
                body << "    and.pred %kg_ok, %kg_ok, %kg_p2;\n";
                if (st.guard_pred.empty()) {
                    body << "    mov.pred %kg_eff, %kg_ok;\n";
                    body << "    not.pred %kg_p, %kg_ok;\n";
                } else {
                    body << "    and.pred %kg_eff, %kg_orig, %kg_ok;\n";
                    body << "    not.pred %kg_p, %kg_ok;\n";
                    body << "    and.pred %kg_p, %kg_orig, %kg_p;\n";
                }
            } else {
                // Implicit full-warp collective (mma, wmma.mma, movmatrix, legacy non-.sync shfl/vote)
                body << "    setp.eq.u32 %kg_ok, %kg_amask, 4294967295;\n";
                if (st.guard_pred.empty()) {
                    body << "    mov.pred %kg_eff, %kg_ok;\n";
                    body << "    not.pred %kg_p, %kg_ok;\n";
                } else {
                    if (st.guard_negated) {
                        body << "    not.pred %kg_orig, " << st.guard_pred << ";\n";
                    } else {
                        body << "    mov.pred %kg_orig, " << st.guard_pred << ";\n";
                    }
                    body << "    vote.sync.all.pred %kg_p2, %kg_orig, %kg_amask;\n";
                    body << "    and.pred %kg_ok, %kg_ok, %kg_p2;\n";
                    body << "    and.pred %kg_eff, %kg_orig, %kg_ok;\n";
                    body << "    not.pred %kg_p, %kg_ok;\n";
                    body << "    and.pred %kg_p, %kg_orig, %kg_p;\n";
                }
            }
            body << "    @!%kg_eff bra " << wcskip_lbl << ";\n";
            body << "    " << st.bare_instruction << "\n";
            body << wcskip_lbl << ":\n";
            for (const auto& dr : st.defs) {
                if (dr.empty() || dr == "_") continue;
                body << "    @%kg_p " << zero_init_instruction_for_reg(dr, fn, st.modifiers) << "\n";
            }
            body << "    @%kg_p bra " << wcflt_lbl << ";\n";

            cold << wcflt_lbl << ":\n";
            if (!ctx_reload_inst.empty()) cold << ctx_reload_inst;
            if (use_atomic_free_fault) {
                cold << "    st.global.u8 [%kg_ctx + " << (ctx_off::FAULT_FLAGS + 4u) << "], 1;\n";
                cold << "    st.global.u32 [%kg_ctx + " << ctx_off::FAULT_COUNT << "], 1;\n";
            } else {
                cold << "    atom.global.or.b32 %kg_tmp32, [%kg_ctx + " << ctx_off::FAULT_BITMAP
                     << "], " << KG_FAULT_BARRIER_DIVERGENT << ";\n";
                cold << "    atom.global.add.u32 %kg_tmp32, [%kg_ctx + " << ctx_off::FAULT_COUNT << "], 1;\n";
            }
            cold << "    st.global.cg.u32 [%kg_ctx + " << ctx_off::ABORT_FLAG << "], 1;\n";
            emit_set_local_abort_flags(cold);
            cold << "    bra " << safe_exit << ";\n";
            continue;
        }

        // 2) CTA & Partial-CTA Barrier Rewriting (F5, including idempotent partial-CTA `bar.sync`/`bar.arrive`)
        if (st.is_cta_barrier && cfg.inject_barrier_guards && !cfg.clamping_only_sfi) {
            auto bit = ana.barrier_plans.find(st.id);
            const bool force_demote =
                force_demote_all_bars || (force_dynamic_for_sace && !latch_to_loop.empty() && wd_bar_id < 0);
            if (bit != ana.barrier_plans.end() && (!bit->second.is_cta_uniform || force_demote)) {
                int bid = site_counter++;
                std::string wait_lbl = pfx + "_BWAIT_" + std::to_string(bid);
                std::string done_lbl = pfx + "_BDONE_" + std::to_string(bid);
                std::string skip_lbl = pfx + "_BSKIP_" + std::to_string(bid);
                std::string bto_lbl  = pfx + "_BTO_" + std::to_string(bid);

                if (!st.guard_pred.empty()) {
                    body << "    @" << (st.guard_negated ? "" : "!") << st.guard_pred << " bra " << skip_lbl << ";\n";
                }
                if (bit->second.is_partial_cta) {
                    // W1.5c: Idempotent double-buffered per-thread arrival bitmask + completed epoch
                    int pbid = bit->second.partial_bar_id;
                    int pslot = 0;
                    auto psit = partial_bar_id_to_slot.find(pbid);
                    if (psit != partial_bar_id_to_slot.end()) pslot = psit->second;
                    std::string tgt_reg = "%kg_pbar_tgt_" + std::to_string(pbid);
                    std::string ep_slot = pbar_state + " + " + std::to_string(16 * pslot);
                    std::string pclr_lp = pfx + "_PCLR_" + std::to_string(bid);
                    std::string pclr_dn = pfx + "_PCLD_" + std::to_string(bid);
                    std::string par_end = st.is_barrier_arrive ? done_lbl : wait_lbl;

                    body << "    ld.volatile.shared.u32 %kg_tmp32, [" << bar_state << " + 4];\n";
                    body << "    setp.ne.u32 %kg_p, %kg_tmp32, 0;\n";
                    body << "    @%kg_p bra " << safe_exit << ";\n";
                    body << "    mov.u32 %kg_sbase, " << bit->second.partial_count_expr << ";\n";
                    body << "    setp.eq.u32 %kg_p, %kg_sbase, 0;\n";
                    body << "    setp.gt.u32 %kg_p2, %kg_sbase, %kg_total_threads;\n";
                    body << "    or.pred %kg_p, %kg_p, %kg_p2;\n";
                    body << "    @%kg_p bra " << bto_lbl << ";\n";
                    body << "    ld.volatile.shared.u32 " << tgt_reg << ", [" << ep_slot << "];\n";
                    body << "    add.u32 " << tgt_reg << ", " << tgt_reg << ", 1;\n";
                    body << "    membar.cta;\n";
                    body << "    and.b32 %kg_i, " << tgt_reg << ", 1;\n";
                    body << "    shl.b32 %kg_soff, %kg_i, 5;\n";
                    body << "    add.u32 %kg_soff, %kg_soff, %kg_warp_idx;\n";
                    body << "    shl.b32 %kg_soff, %kg_soff, 2;\n";
                    if (pslot > 0) {
                        body << "    add.u32 %kg_soff, %kg_soff, " << (256 * pslot) << ";\n";
                    }
                    body << "    mov.u64 %kg_tmp64, " << pbar_lanes << ";\n";
                    body << "    cvt.u64.u32 %kg_off, %kg_soff;\n";
                    body << "    add.u64 %kg_tmp64, %kg_tmp64, %kg_off;\n";
                    body << "    atom.shared.or.b32 %kg_tmp32, [%kg_tmp64], %kg_lane_bit;\n";
                    body << "    and.b32 %kg_tmp32, %kg_tmp32, %kg_lane_bit;\n";
                    body << "    setp.ne.u32 %kg_p, %kg_tmp32, 0;\n";
                    body << "    @%kg_p bra " << par_end << ";\n";
                    body << "    shl.b32 %kg_soff, %kg_i, 2;\n";
                    body << "    add.u32 %kg_soff, %kg_soff, " << (16 * pslot + 8) << ";\n";
                    body << "    mov.u64 %kg_tmp64, " << pbar_state << ";\n";
                    body << "    cvt.u64.u32 %kg_off, %kg_soff;\n";
                    body << "    add.u64 %kg_tmp64, %kg_tmp64, %kg_off;\n";
                    body << "    atom.shared.add.u32 %kg_slim, [%kg_tmp64], 1;\n";
                    body << "    add.u32 %kg_slim, %kg_slim, 1;\n";
                    body << "    setp.eq.u32 %kg_p, %kg_slim, %kg_sbase;\n";
                    body << "    @!%kg_p bra " << par_end << ";\n";
                    body << "    st.shared.u32 [%kg_tmp64], 0;\n";
                    body << "    mov.u32 %kg_blo, 0;\n";
                    body << "    shl.b32 %kg_soff, %kg_i, 7;\n";
                    if (pslot > 0) {
                        body << "    add.u32 %kg_soff, %kg_soff, " << (256 * pslot) << ";\n";
                    }
                    body << "    mov.u64 %kg_tmp64, " << pbar_lanes << ";\n";
                    body << "    cvt.u64.u32 %kg_off, %kg_soff;\n";
                    body << "    add.u64 %kg_tmp64, %kg_tmp64, %kg_off;\n";
                    body << pclr_lp << ":\n";
                    body << "    setp.ge.u32 %kg_p, %kg_blo, 32;\n";
                    body << "    @%kg_p bra " << pclr_dn << ";\n";
                    body << "    st.shared.u32 [%kg_tmp64], 0;\n";
                    body << "    add.u64 %kg_tmp64, %kg_tmp64, 4;\n";
                    body << "    add.u32 %kg_blo, %kg_blo, 1;\n";
                    body << "    bra " << pclr_lp << ";\n";
                    body << pclr_dn << ":\n";
                    body << "    membar.cta;\n";
                    body << "    st.volatile.shared.u32 [" << ep_slot << "], " << tgt_reg << ";\n";
                    if (st.is_barrier_arrive) {
                        body << done_lbl << ":\n";
                        if (!st.guard_pred.empty()) body << skip_lbl << ":\n";
                        cold << bto_lbl << ":\n";
                        if (!ctx_reload_inst.empty()) cold << ctx_reload_inst;
                        emit_set_local_abort_flags(cold);
                        if (use_atomic_free_fault) {
                            cold << "    st.global.u8 [%kg_ctx + " << (ctx_off::FAULT_FLAGS + 4u) << "], 1;\n";
                            cold << "    st.global.u32 [%kg_ctx + " << ctx_off::FAULT_COUNT << "], 1;\n";
                        } else {
                            cold << "    atom.global.or.b32 %kg_tmp32, [%kg_ctx + " << ctx_off::FAULT_BITMAP
                                 << "], " << KG_FAULT_BARRIER_DIVERGENT << ";\n";
                            cold << "    atom.global.add.u32 %kg_tmp32, [%kg_ctx + " << ctx_off::FAULT_COUNT << "], 1;\n";
                        }
                        cold << "    st.global.cg.u32 [%kg_ctx + " << ctx_off::ABORT_FLAG << "], 1;\n";
                        cold << "    bra " << safe_exit << ";\n";
                        continue;
                    }
                    body << wait_lbl << ":\n";
                    body << "    ld.volatile.shared.u32 %kg_tmp32, [" << ep_slot << "];\n";
                    body << "    sub.u32 %kg_tmp32, %kg_tmp32, " << tgt_reg << ";\n";
                    body << "    setp.lt.u32 %kg_p, %kg_tmp32, 2147483648;\n";
                } else {
                    if (use_mod_bar_state) {
                        // Reload shared CTA epoch before each barrier so .entry <-> .func calls stay synchronized,
                        // and abort immediately if another thread already tripped the shared barrier abort flag.
                        body << "    ld.volatile.shared.u32 %kg_tmp32, [" << bar_state << " + 4];\n";
                        body << "    setp.ne.u32 %kg_p, %kg_tmp32, 0;\n";
                        body << "    @%kg_p bra " << safe_exit << ";\n";
                        body << "    ld.volatile.shared.u32 %kg_bar_target, [" << bar_state << "];\n";
                    }
                    // Idempotent double-buffered per-thread-bitmask soft barrier
                    body << "    add.u32 %kg_bar_target, %kg_bar_target, 1;\n";
                    body << "    membar.cta;\n";
                    body << "    and.b32 %kg_i, %kg_bar_target, 1;\n";
                    body << "    shl.b32 %kg_soff, %kg_i, 5;\n";
                    body << "    add.u32 %kg_soff, %kg_soff, %kg_warp_idx;\n";
                    body << "    shl.b32 %kg_soff, %kg_soff, 2;\n";
                    body << "    mov.u64 %kg_tmp64, " << bar_lanes << ";\n";
                    body << "    cvt.u64.u32 %kg_off, %kg_soff;\n";
                    body << "    add.u64 %kg_tmp64, %kg_tmp64, %kg_off;\n";
                    body << "    atom.shared.or.b32 %kg_tmp32, [%kg_tmp64], %kg_lane_bit;\n";
                    body << "    or.b32 %kg_slim, %kg_tmp32, %kg_lane_bit;\n";
                    body << "    setp.ne.u32 %kg_p, %kg_tmp32, %kg_wmask;\n";
                    body << "    setp.eq.u32 %kg_p2, %kg_slim, %kg_wmask;\n";
                    body << "    and.pred %kg_p, %kg_p, %kg_p2;\n";
                    body << "    @!%kg_p bra " << wait_lbl << ";\n";
                    body << "    st.shared.u32 [%kg_tmp64], 0;\n";
                    body << "    shl.b32 %kg_soff, %kg_i, 2;\n";
                    body << "    add.u32 %kg_soff, %kg_soff, 8;\n";
                    body << "    mov.u64 %kg_tmp64, " << bar_state << ";\n";
                    body << "    cvt.u64.u32 %kg_off, %kg_soff;\n";
                    body << "    add.u64 %kg_tmp64, %kg_tmp64, %kg_off;\n";
                    body << "    sub.u32 %kg_tmp32, %kg_cta_size, 1;\n";
                    body << "    atom.shared.inc.u32 %kg_slim, [%kg_tmp64], %kg_tmp32;\n";
                    body << "    setp.eq.u32 %kg_p, %kg_slim, %kg_tmp32;\n";
                    body << "    @%kg_p membar.cta;\n";
                    body << "    @%kg_p st.volatile.shared.u32 [" << bar_state << "], %kg_bar_target;\n";
                    body << wait_lbl << ":\n";
                    body << "    ld.volatile.shared.u32 %kg_tmp32, [" << bar_state << "];\n";
                    body << "    sub.u32 %kg_tmp32, %kg_tmp32, %kg_bar_target;\n";
                    body << "    setp.lt.u32 %kg_p, %kg_tmp32, 2147483648;\n";
                }
                body << "    @%kg_p bra " << done_lbl << ";\n";
                body << "    ld.volatile.shared.u32 %kg_tmp32, [" << bar_state << " + 4];\n";
                body << "    setp.ne.u32 %kg_p, %kg_tmp32, 0;\n";
                body << "    @%kg_p bra " << safe_exit << ";\n";
                body << "    setp.eq.u64 %kg_p, %kg_budget, 0;\n";
                body << "    @%kg_p bra " << wait_lbl << ";\n";
                body << "    mov.u64 %kg_tmp64, %clock64;\n";
                body << "    sub.u64 %kg_tmp64, %kg_tmp64, %kg_t0;\n";
                body << "    setp.gt.u64 %kg_p, %kg_tmp64, %kg_budget;\n";
                body << "    @%kg_p bra " << bto_lbl << ";\n";
                body << "    nanosleep.u32 32;\n";
                body << "    bra " << wait_lbl << ";\n";
                body << done_lbl << ":\n";
                body << "    membar.cta;\n";
                if (!st.guard_pred.empty()) body << skip_lbl << ":\n";

                cold << bto_lbl << ":\n";
                if (!ctx_reload_inst.empty()) cold << ctx_reload_inst;
                emit_set_local_abort_flags(cold);
                if (use_atomic_free_fault) {
                    cold << "    st.global.u8 [%kg_ctx + " << (ctx_off::FAULT_FLAGS + 4u) << "], 1;\n";
                    cold << "    st.global.u32 [%kg_ctx + " << ctx_off::FAULT_COUNT << "], 1;\n";
                } else {
                    cold << "    atom.global.or.b32 %kg_tmp32, [%kg_ctx + " << ctx_off::FAULT_BITMAP
                         << "], " << KG_FAULT_BARRIER_DIVERGENT << ";\n";
                    cold << "    atom.global.add.u32 %kg_tmp32, [%kg_ctx + " << ctx_off::FAULT_COUNT << "], 1;\n";
                }
                cold << "    st.global.cg.u32 [%kg_ctx + " << ctx_off::ABORT_FLAG << "], 1;\n";
                cold << "    bra " << safe_exit << ";\n";
                continue;
            }
        }

        // 3) Memory Instructions
        auto mit = ana.mem_plans.find(st.id);
        if (mit == ana.mem_plans.end()) {
            body << format_stmt_with_label_suffix(st, fn_labels, label_suffix) << "\n";
            continue;
        }

        const auto& plan = mit->second;
        MemCheckDecision dec = plan.decision;
        if (force_dynamic_for_sace && dec == MemCheckDecision::EliminatedStaticAffine) {
            dec = MemCheckDecision::DynamicProvenanceCheck;
        }

        if (st.mem.kind != PtxMemKind::CpAsync &&
            (dec == MemCheckDecision::SkipNonTracked ||
             dec == MemCheckDecision::EliminatedStaticAffine ||
             dec == MemCheckDecision::EliminatedStaticShared ||
             dec == MemCheckDecision::EliminatedStaticLocal ||
             dec == MemCheckDecision::EliminatedStaticConst)) {
            if (wcoll_guard_here && st.mem.is_warp_collective) {
                // Memory check eliminated, but warp convergence of ldmatrix/stmatrix must still be checked!
                body << "    setp.eq.u32 %kg_ok, 0, 0;\n";
                if (!st.guard_pred.empty()) {
                    if (st.guard_negated) {
                        body << "    not.pred %kg_orig, " << st.guard_pred << ";\n";
                    } else {
                        body << "    mov.pred %kg_orig, " << st.guard_pred << ";\n";
                    }
                }
                emit_guarded_mem_exec(st, (st.mem.kind == PtxMemKind::Load), st.bare_instruction,
                                      /*require_full_warp_conv=*/true);
            } else {
                body << st.raw_line << "\n";
            }
            continue;
        }

        const std::string& bare_inst = st.bare_instruction;
        const bool is_write = (st.mem.kind == PtxMemKind::Store ||
                               st.mem.kind == PtxMemKind::Atomic ||
                               st.mem.kind == PtxMemKind::Reduce);
        const bool is_load = (st.mem.kind == PtxMemKind::Load);

        if (dec == MemCheckDecision::EliminatedCoalesced && plan.coalesced_leader_stmt >= 0 &&
            !force_dynamic_for_sace && !cfg.clamping_only_sfi) {
            std::string cg_pred = "%kg_cg_" + std::to_string(plan.coalesced_leader_stmt);
            std::string cg_flt  = "%kg_cgf_" + std::to_string(plan.coalesced_leader_stmt);
            body << "    @" << cg_pred << " " << bare_inst << "\n";
            if (is_load) {
                for (const auto& dr : st.mem.dst_regs) {
                    body << "    @" << cg_flt << " "
                         << zero_init_instruction_for_reg(dr, fn, st.modifiers) << "\n";
                }
            }
            continue;
        }

        // Constant Memory Dynamic Check (.const)
        if (plan.space == PtxSpace::Const) {
            int site_id = site_counter++;
            uint32_t fbit = is_write ? KG_FAULT_GLOBAL_WRITE_OOB : KG_FAULT_GLOBAL_READ_OOB;
            if (!cfg.clamping_only_sfi) prepare_bb_fault_kind(fbit, false, false);

            emit_const_bounds_check_into_ok(st, plan, is_write);
            emit_orig_pred_combine(st);
            emit_guarded_mem_exec(st, is_load, bare_inst);
            if (!cfg.clamping_only_sfi) {
                record_bb_fault(site_id, fbit, false, false);
            }
            continue;
        }

        // Local Stack Dynamic Check (.local)
        if (plan.space == PtxSpace::Local) {
            int site_id = site_counter++;
            if (!cfg.clamping_only_sfi) prepare_bb_fault_kind(KG_FAULT_LOCAL_OOB, false, false);

            emit_local_bounds_check_into_ok(st, plan);
            emit_orig_pred_combine(st);
            emit_guarded_mem_exec(st, is_load, bare_inst);
            if (!cfg.clamping_only_sfi) {
                record_bb_fault(site_id, KG_FAULT_LOCAL_OOB, false, false);
            }
            continue;
        }

        // Shared Memory Dynamic Check (F3)
        if (plan.space == PtxSpace::Shared) {
            if (cfg.clamping_only_sfi && !st.mem.is_wgmma && !st.mem.is_tma_tensor &&
                !st.mem.base_is_symbol && !is_reg_64bit(st.mem.base_reg, fn)) {
                if (st.mem.const_offset != 0) {
                    body << "    add.s32 %kg_soff, " << st.mem.base_reg << ", " << st.mem.const_offset << ";\n";
                } else {
                    body << "    mov.u32 %kg_soff, " << st.mem.base_reg << ";\n";
                }
                if (!plan.shared_symbol.empty()) {
                    body << "    mov.u32 %kg_sbase, " << plan.shared_symbol << ";\n";
                    body << "    sub.u32 %kg_soff, %kg_soff, %kg_sbase;\n";
                } else {
                    body << "    mov.u32 %kg_sbase, 0;\n";
                }
                if (plan.shared_static_size > 0) {
                    body << "    mov.u32 %kg_slim, " << plan.shared_static_size << ";\n";
                } else {
                    body << "    ld.global.nc.u32 %kg_slim, [%kg_ctx + " << ctx_off::SMEM_LIMIT << "];\n";
                    if (fn.is_entry) {
                        if (static_smem_total > 0) {
                            body << "    max.u32 %kg_slim, %kg_slim, " << static_smem_total << ";\n";
                        }
                    } else {
                        body << "    ld.global.nc.u32 %kg_tmp32, [%kg_ctx + " << ctx_off::ENTRY_STATIC_SMEM_BYTES << "];\n";
                        if (static_smem_total > 0) {
                            body << "    max.u32 %kg_tmp32, %kg_tmp32, " << static_smem_total << ";\n";
                        }
                        body << "    max.u32 %kg_slim, %kg_slim, %kg_tmp32;\n";
                    }
                }
                body << "    setp.ge.u32 %kg_ok, %kg_slim, " << st.mem.access_bytes << ";\n";
                body << "    sub.u32 %kg_tmp32, %kg_slim, " << st.mem.access_bytes << ";\n";
                body << "    min.u32 %kg_soff, %kg_soff, %kg_tmp32;\n";
                body << "    max.u32 %kg_soff, %kg_soff, 0;\n";
                body << "    add.u32 %kg_soff, %kg_soff, %kg_sbase;\n";
                if (st.mem.access_bytes > 1 && (st.mem.access_bytes & (st.mem.access_bytes - 1)) == 0) {
                    body << "    and.b32 %kg_tmp32, %kg_soff, " << (st.mem.access_bytes - 1) << ";\n";
                    body << "    sub.u32 %kg_soff, %kg_soff, %kg_tmp32;\n";
                }
                emit_orig_pred_combine(st);
                emit_guarded_mem_exec(st, is_load, replace_first_mem_bracket(bare_inst, "%kg_soff"), wcoll_guard_here);
                continue;
            }

            int site_id = site_counter++;
            if (!cfg.clamping_only_sfi) prepare_bb_fault_kind(KG_FAULT_SHARED_OOB, false, false);

            emit_shared_bounds_check_into_ok(st, plan);
            emit_orig_pred_combine(st);
            emit_guarded_mem_exec(st, is_load, bare_inst, wcoll_guard_here);
            if (!cfg.clamping_only_sfi) {
                record_bb_fault(site_id, KG_FAULT_SHARED_OOB, false, false);
            }
            continue;
        }

        // cp.async & Hopper cp.async.bulk Dual-Space Check (Shared + [mbar] + Optional Global)
        if (st.mem.kind == PtxMemKind::CpAsync) {
            const bool eff_check_sh = plan.check_cp_dst_shared || (force_dynamic_for_sace && plan.cp_dst_sace_precond);
            const bool eff_check_gl = plan.check_cp_src_global || (force_dynamic_for_sace && plan.cp_src_sace_precond);
            const bool eff_check_mbar = plan.check_cp_mbar_shared;
            if (!eff_check_sh && !eff_check_gl && !eff_check_mbar) {
                body << st.raw_line << "\n";
                continue;
            }
            int64_t dummy_cp_sz = 0;
            const std::string dyn_cp_sz = (st.mem.is_cp_bulk && !st.mem.cp_size_operand.empty() &&
                                           !parse_ptx_int64(st.mem.cp_size_operand, dummy_cp_sz))
                                              ? st.mem.cp_size_operand
                                              : "";
            const bool cp_gl_write = st.mem.is_cp_s2g;
            const uint32_t cp_gl_fbit = cp_gl_write ? KG_FAULT_GLOBAL_WRITE_OOB : KG_FAULT_GLOBAL_READ_OOB;

            body << "    setp.eq.u32 %kg_sh_ok, 0, 0;\n";
            if (eff_check_sh) {
                int sh_site = site_counter++;
                if (!cfg.clamping_only_sfi) prepare_bb_fault_kind(KG_FAULT_SHARED_OOB, false, false);
                emit_shared_bounds_check_into_ok(st, plan);
                body << "    mov.pred %kg_sh_ok, %kg_ok;\n";
                emit_orig_pred_combine(st);
                if (!cfg.clamping_only_sfi) {
                    record_bb_fault(sh_site, KG_FAULT_SHARED_OOB, false, false);
                }
            }
            if (eff_check_mbar) {
                int mb_site = site_counter++;
                if (!cfg.clamping_only_sfi) prepare_bb_fault_kind(KG_FAULT_SHARED_OOB, false, false);
                emit_shared_range_check_into_ok(
                    st.mem.cp_mbar_reg, st.mem.cp_mbar_is_symbol, st.mem.cp_mbar_offset, PtxSpace::Shared,
                    /*access_bytes=*/8u, /*req_sh_align=*/8u, /*dyn_sz_u32=*/"",
                    plan.cp_mbar_symbol, plan.cp_mbar_static_size);
                body << "    and.pred %kg_sh_ok, %kg_sh_ok, %kg_ok;\n";
                emit_orig_pred_combine(st);
                if (!cfg.clamping_only_sfi) {
                    record_bb_fault(mb_site, KG_FAULT_SHARED_OOB, false, false);
                }
            }
            if (eff_check_gl) {
                int gl_site = site_counter++;
                if (!cfg.clamping_only_sfi) prepare_bb_fault_kind(cp_gl_fbit, true, false);
                if (st.mem.cp_src_offset != 0) {
                    body << "    add.s64 %kg_addr, " << st.mem.cp_src_reg << ", " << st.mem.cp_src_offset << ";\n";
                } else {
                    body << "    mov.u64 %kg_addr, " << st.mem.cp_src_reg << ";\n";
                }
                const bool has_nonbulk_src_sz = !st.mem.is_cp_bulk && !st.mem.cp_src_size_operand.empty();
                int64_t const_src_sz = 0;
                const bool src_sz_is_const = has_nonbulk_src_sz && parse_ptx_int64(st.mem.cp_src_size_operand, const_src_sz);
                if (has_nonbulk_src_sz && src_sz_is_const) {
                    if (const_src_sz < 0 || const_src_sz > static_cast<int64_t>(st.mem.access_bytes)) {
                        // Invalid src-size (> cp-size or negative): fail-closed fault!
                        body << "    setp.eq.u32 %kg_ok, 0, 1;\n";
                    } else if (const_src_sz == 0) {
                        // src-size == 0 performs zero global reads (only zero-fills shared dst).
                        body << "    setp.eq.u32 %kg_ok, 0, 0;\n";
                    } else {
                        uint64_t eff_w = static_cast<uint64_t>(const_src_sz);
                        if ((dec == MemCheckDecision::DynamicProvenanceCheck || force_dynamic_for_sace) && plan.ptr_param_index >= 0) {
                            emit_global_provenance_check(plan.ptr_param_index, cp_gl_write, eff_w, gl_site, st.mem.access_bytes);
                        } else {
                            emit_global_arena_scan_check(gl_site, cp_gl_write, eff_w, false, st.mem.access_bytes);
                        }
                    }
                } else if (has_nonbulk_src_sz) {
                    // Dynamic 4th operand src-size: bounds-check width == src-size, require src-size <= cp-size,
                    // and permit src-size == 0 without touching global memory.
                    const std::string& sz_op = st.mem.cp_src_size_operand;
                    if (plan.cp_src_size_exact_or_zero) {
                        // Proven src-size in {0, access_bytes} via selp chain -> use 2-inst pre-subtracted fast check!
                        if ((dec == MemCheckDecision::DynamicProvenanceCheck || force_dynamic_for_sace) && plan.ptr_param_index >= 0) {
                            emit_global_provenance_check(plan.ptr_param_index, cp_gl_write, st.mem.access_bytes, gl_site, st.mem.access_bytes);
                        } else {
                            emit_global_arena_scan_check(gl_site, cp_gl_write, st.mem.access_bytes, false, st.mem.access_bytes);
                        }
                        body << "    setp.eq.u32 %kg_p2, " << sz_op << ", 0;\n";
                        body << "    or.pred %kg_ok, %kg_ok, %kg_p2;\n";
                    } else {
                        if ((dec == MemCheckDecision::DynamicProvenanceCheck || force_dynamic_for_sace) && plan.ptr_param_index >= 0) {
                            emit_global_provenance_check(plan.ptr_param_index, cp_gl_write, st.mem.access_bytes, gl_site, st.mem.access_bytes, sz_op);
                        } else {
                            emit_global_arena_scan_check(gl_site, cp_gl_write, st.mem.access_bytes, false, st.mem.access_bytes, sz_op);
                        }
                        body << "    setp.le.u32 %kg_p2, " << sz_op << ", " << st.mem.access_bytes << ";\n";
                        body << "    and.pred %kg_ok, %kg_ok, %kg_p2;\n";
                        body << "    setp.eq.u32 %kg_p2, " << sz_op << ", 0;\n";
                        body << "    or.pred %kg_ok, %kg_ok, %kg_p2;\n";
                    }
                } else {
                    const uint32_t cp_gl_align = st.mem.is_cp_bulk ? 16u : st.mem.access_bytes;
                    if ((dec == MemCheckDecision::DynamicProvenanceCheck || force_dynamic_for_sace) && plan.ptr_param_index >= 0) {
                        emit_global_provenance_check(plan.ptr_param_index, cp_gl_write, st.mem.access_bytes, gl_site, cp_gl_align, dyn_cp_sz);
                    } else {
                        emit_global_arena_scan_check(gl_site, cp_gl_write, st.mem.access_bytes, false, cp_gl_align, dyn_cp_sz);
                    }
                    if (st.mem.is_cp_bulk && !dyn_cp_sz.empty()) {
                        // PTX ISA requires cp.async.bulk size to be a multiple of 16 bytes AND
                        // global/shared addresses to be 16-byte aligned (even when dyn_cp_sz == 0).
                        // Never OR `dyn_cp_sz == 0` over the alignment/bounds predicate!
                        body << "    and.b32 %kg_tmp32, " << dyn_cp_sz << ", 15;\n";
                        body << "    setp.eq.u32 %kg_p2, %kg_tmp32, 0;\n";
                        body << "    and.pred %kg_ok, %kg_ok, %kg_p2;\n";
                    }
                }
                emit_orig_pred_combine(st);
                body << "    and.pred %kg_eff, %kg_eff, %kg_sh_ok;\n";
                body << "    @%kg_eff " << bare_inst << "\n";
                if (!cfg.clamping_only_sfi) {
                    record_bb_fault(gl_site, cp_gl_fbit, true, false);
                }
            } else {
                // Shared/mbar-only check: combine final %kg_sh_ok with st.guard_pred,
                // and STILL enforce cp.async.bulk dynamic 16-byte size multiple even under write_only_sfi!
                body << "    mov.pred %kg_ok, %kg_sh_ok;\n";
                if (st.mem.is_cp_bulk && !dyn_cp_sz.empty()) {
                    int bulk_sz_site = site_counter++;
                    if (!cfg.clamping_only_sfi) prepare_bb_fault_kind(KG_FAULT_SHARED_OOB, false, false);
                    body << "    and.b32 %kg_tmp32, " << dyn_cp_sz << ", 15;\n";
                    body << "    setp.eq.u32 %kg_p2, %kg_tmp32, 0;\n";
                    body << "    and.pred %kg_ok, %kg_ok, %kg_p2;\n";
                    emit_orig_pred_combine(st);
                    body << "    @%kg_eff " << bare_inst << "\n";
                    if (!cfg.clamping_only_sfi) {
                        record_bb_fault(bulk_sz_site, KG_FAULT_SHARED_OOB, false, false);
                    }
                } else {
                    emit_orig_pred_combine(st);
                    body << "    @%kg_eff " << bare_inst << "\n";
                }
            }
            continue;
        }

        // Global Memory Dynamic Check
        int site_id = site_counter++;
        uint32_t fbit = is_write ? KG_FAULT_GLOBAL_WRITE_OOB : KG_FAULT_GLOBAL_READ_OOB;

        auto cgit = ana.coalesced_groups.find(st.id);
        bool is_cg_leader = (!force_dynamic_for_sace &&
                             !cfg.clamping_only_sfi &&
                             cgit != ana.coalesced_groups.end() &&
                             dec == MemCheckDecision::DynamicProvenanceCheck &&
                             plan.ptr_param_index >= 0);

        if (is_cg_leader) {
            prepare_bb_fault_kind(fbit, true, false);
            const auto& grp = cgit->second;
            if (grp.is_strided_chain) {
                body << "    mov.u64 %kg_addr, " << grp.base_reg << ";\n";
                if (hoisted_ptr_params.count(plan.ptr_param_index) > 0) {
                    std::string base_r = "%kg_base_" + std::to_string(plan.ptr_param_index);
                    std::string size_r = (is_write ? "%kg_wsize_" : "%kg_rsize_") + std::to_string(plan.ptr_param_index);
                    body << "    sub.u64 %kg_off, %kg_addr, " << base_r << ";\n";
                    body << "    mul.lo.u64 %kg_tmp64, " << grp.stride_reg << ", " << grp.max_stride_steps << ";\n";
                    body << "    add.u64 %kg_tmp64, %kg_tmp64, " << grp.access_bytes << ";\n";
                    body << "    add.u64 %kg_lim, %kg_off, %kg_tmp64;\n";
                    body << "    setp.le.u64 %kg_ok, %kg_lim, " << size_r << ";\n";
                    body << "    setp.ge.u64 %kg_p2, %kg_lim, %kg_off;\n";
                    body << "    and.pred %kg_ok, %kg_ok, %kg_p2;\n";
                    body << "    setp.lt.u64 %kg_p2, " << grp.stride_reg << ", 4294967296;\n";
                    body << "    and.pred %kg_ok, %kg_ok, %kg_p2;\n";
                    if (grp.access_bytes > 1 && (grp.access_bytes & (grp.access_bytes - 1)) == 0) {
                        body << "    or.b64 %kg_tmp64, %kg_addr, " << grp.stride_reg << ";\n";
                        body << "    and.b64 %kg_tmp64, %kg_tmp64, " << (grp.access_bytes - 1) << ";\n";
                        body << "    setp.eq.u64 %kg_p2, %kg_tmp64, 0;\n";
                        body << "    and.pred %kg_ok, %kg_ok, %kg_p2;\n";
                    }
                } else {
                    // Sound non-hoisted strided-chain fallback (e.g. pointer param index >= 32):
                    // NEVER fall through to constant span (which would be 0)!
                    body << "    mul.lo.u64 %kg_rb, " << grp.stride_reg << ", " << grp.max_stride_steps << ";\n";
                    body << "    add.u64 %kg_rb, %kg_rb, " << grp.access_bytes << ";\n";
                    emit_global_provenance_check(plan.ptr_param_index, is_write, 0, site_id, grp.access_bytes, "", "%kg_rb");
                    body << "    setp.lt.u64 %kg_p2, " << grp.stride_reg << ", 4294967296;\n";
                    body << "    and.pred %kg_ok, %kg_ok, %kg_p2;\n";
                    if (grp.access_bytes > 1 && (grp.access_bytes & (grp.access_bytes - 1)) == 0) {
                        body << "    and.b64 %kg_tmp64, " << grp.stride_reg << ", " << (grp.access_bytes - 1) << ";\n";
                        body << "    setp.eq.u64 %kg_p2, %kg_tmp64, 0;\n";
                        body << "    and.pred %kg_ok, %kg_ok, %kg_p2;\n";
                    }
                }
            } else {
                int64_t span = grp.max_end_offset - grp.min_offset;
                if (grp.min_offset != 0) {
                    body << "    add.s64 %kg_addr, " << grp.base_reg << ", " << grp.min_offset << ";\n";
                } else {
                    body << "    mov.u64 %kg_addr, " << grp.base_reg << ";\n";
                }
                uint64_t req_al = std::max<uint64_t>(st.mem.access_bytes, grp.access_bytes);
                emit_global_provenance_check(plan.ptr_param_index, is_write, static_cast<uint64_t>(span), site_id, req_al);
            }
            emit_orig_pred_combine(st);
            std::string cg_pred = "%kg_cg_" + std::to_string(st.id);
            std::string cg_flt  = "%kg_cgf_" + std::to_string(st.id);
            body << "    mov.pred " << cg_pred << ", %kg_eff;\n";
            body << "    mov.pred " << cg_flt << ", %kg_p;\n";
            body << "    @" << cg_pred << " " << bare_inst << "\n";
            if (is_load) {
                for (const auto& dr : st.mem.dst_regs) {
                    body << "    @" << cg_flt << " "
                         << zero_init_instruction_for_reg(dr, fn, st.modifiers) << "\n";
                }
            }
            record_bb_fault(site_id, fbit, true, false);
            continue;
        }

        if (!cfg.clamping_only_sfi) {
            prepare_bb_fault_kind(fbit, true, (st.mem.space == PtxSpace::Generic));
        }

        if (st.mem.base_is_symbol) {
            body << "    mov.u64 %kg_addr, " << st.mem.base_reg << ";\n";
            if (st.mem.const_offset != 0) {
                body << "    add.s64 %kg_addr, %kg_addr, " << st.mem.const_offset << ";\n";
            }
        } else {
            if (st.mem.const_offset != 0) {
                body << "    add.s64 %kg_addr, " << st.mem.base_reg << ", " << st.mem.const_offset << ";\n";
            } else {
                body << "    mov.u64 %kg_addr, " << st.mem.base_reg << ";\n";
            }
        }

        if (cfg.clamping_only_sfi) {
            if (dec == MemCheckDecision::DynamicProvenanceCheck && plan.ptr_param_index >= 0 &&
                hoisted_ptr_params.count(plan.ptr_param_index) > 0) {
                std::string base_r = "%kg_base_" + std::to_string(plan.ptr_param_index);
                std::string size_r = (is_write ? "%kg_wsize_" : "%kg_rsize_") + std::to_string(plan.ptr_param_index);
                body << "    setp.ge.u64 %kg_ok, " << size_r << ", " << st.mem.access_bytes << ";\n";
                body << "    sub.u64 %kg_tmp64, " << size_r << ", " << st.mem.access_bytes << ";\n";
                body << "    add.u64 %kg_lim, " << base_r << ", %kg_tmp64;\n";
                body << "    min.u64 %kg_addr, %kg_addr, %kg_lim;\n";
                body << "    max.u64 %kg_addr, %kg_addr, " << base_r << ";\n";
                if (st.mem.access_bytes > 1 && (st.mem.access_bytes & (st.mem.access_bytes - 1)) == 0) {
                    body << "    and.b64 %kg_tmp64, %kg_addr, " << (st.mem.access_bytes - 1) << ";\n";
                    body << "    sub.u64 %kg_addr, %kg_addr, %kg_tmp64;\n";
                    body << "    max.u64 %kg_addr, %kg_addr, " << base_r << ";\n";
                }
            } else {
                bool allow_local = (st.mem.space == PtxSpace::Generic);
                emit_global_arena_scan_check(site_id, is_write, st.mem.access_bytes, allow_local, 1);
                body << "    setp.ge.u64 %kg_p2, %kg_scan_s, " << st.mem.access_bytes << ";\n";
                body << "    @%kg_p2 sub.u64 %kg_tmp64, %kg_scan_s, " << st.mem.access_bytes << ";\n";
                body << "    @%kg_p2 add.u64 %kg_lim, %kg_scan_b, %kg_tmp64;\n";
                body << "    @%kg_p2 min.u64 %kg_addr, %kg_addr, %kg_lim;\n";
                body << "    @%kg_p2 max.u64 %kg_addr, %kg_addr, %kg_scan_b;\n";
                body << "    mov.pred %kg_ok, %kg_p2;\n";
                if (st.mem.access_bytes > 1 && (st.mem.access_bytes & (st.mem.access_bytes - 1)) == 0) {
                    body << "    @%kg_ok and.b64 %kg_tmp64, %kg_addr, " << (st.mem.access_bytes - 1) << ";\n";
                    body << "    @%kg_ok sub.u64 %kg_addr, %kg_addr, %kg_tmp64;\n";
                    body << "    @%kg_ok max.u64 %kg_addr, %kg_addr, %kg_scan_b;\n";
                }
            }
            emit_orig_pred_combine(st);
            emit_guarded_mem_exec(st, is_load, replace_first_mem_bracket(bare_inst, "%kg_addr"));
            continue;
        }

        if (!plan.global_symbol.empty() && plan.global_static_size > 0) {
            // Static module-defined .global variable bounds check
            if (st.mem.space == PtxSpace::Generic) {
                body << "    cvta.global.u64 %kg_scan_b, " << plan.global_symbol << ";\n";
            } else {
                body << "    mov.u64 %kg_scan_b, " << plan.global_symbol << ";\n";
            }
            body << "    sub.u64 %kg_off, %kg_addr, %kg_scan_b;\n";
            body << "    add.u64 %kg_tmp64, %kg_off, " << st.mem.access_bytes << ";\n";
            body << "    setp.le.u64 %kg_ok, %kg_tmp64, " << plan.global_static_size << ";\n";
            body << "    setp.ge.u64 %kg_p2, %kg_tmp64, %kg_off;\n";
            body << "    and.pred %kg_ok, %kg_ok, %kg_p2;\n";
            if (st.mem.access_bytes > 1 && (st.mem.access_bytes & (st.mem.access_bytes - 1)) == 0) {
                body << "    and.b64 %kg_tmp64, %kg_addr, " << (st.mem.access_bytes - 1) << ";\n";
                body << "    setp.eq.u64 %kg_p2, %kg_tmp64, 0;\n";
                body << "    and.pred %kg_ok, %kg_ok, %kg_p2;\n";
            }
        } else if (dec == MemCheckDecision::DynamicProvenanceCheck && plan.ptr_param_index >= 0) {
            emit_global_provenance_check(plan.ptr_param_index, is_write, st.mem.access_bytes, site_id, st.mem.access_bytes);
        } else {
            bool allow_local = (st.mem.space == PtxSpace::Generic);
            emit_global_arena_scan_check(site_id, is_write, st.mem.access_bytes, allow_local, st.mem.access_bytes);
        }

        emit_orig_pred_combine(st);
        emit_guarded_mem_exec(st, is_load, bare_inst, wcoll_guard_here);
        record_bb_fault(site_id, fbit, true, (st.mem.space == PtxSpace::Generic));
    }
    flush_bb_fault();
}

std::string emit_one_function(
    int fid,
    const std::string& emitted_name,
    const PtxModule& mod,
    const PtxFunction& fn,
    const FunctionAnalysisResult& ana,
    const CanonicalPreconditionSet& canon_preconds,
    const RewriteConfig& cfg,
    bool force_checked_mode,
    bool inline_slow_fallback,
    bool calls_instrumented_func,
    bool calls_bar_func,
    bool calls_wbar_func,
    bool calls_async_abort_func,
    bool module_needs_shared_bar_state,
    bool module_needs_shared_wbar_state,
    uint32_t fn_static_smem_bytes,
    int my_caller_local_slots,
    const std::unordered_map<std::string, int>& func_caller_local_slots,
    const std::unordered_set<std::string>& instrumented_funcs,
    const std::unordered_map<std::string, bool>& func_uses_reg_params,
    bool* out_used_ctx = nullptr,
    bool force_watchdog_only = false) {

    std::ostringstream out;

    std::string hdr = fn.pre_param_header;
    if (emitted_name != fn.name) {
        size_t pos = hdr.rfind(fn.name);
        if (pos != std::string::npos) {
            hdr.replace(pos, fn.name.size(), emitted_name);
        }
    }
    out << hdr << "\n";
    const bool is_inst_func = !fn.is_entry && instrumented_funcs.count(fn.name) > 0;
    const bool is_inst_func_extra = is_inst_func && (cfg.abi_mode == CtxAbiMode::ExtraParam);
    bool fn_reg_abi = false;
    if (!fn.is_entry) {
        auto rit = func_uses_reg_params.find(fn.name);
        if (rit != func_uses_reg_params.end()) fn_reg_abi = rit->second;
    }
    const bool append_extra_ctx = (fn.is_entry && (cfg.abi_mode == CtxAbiMode::ExtraParam)) || is_inst_func_extra;
    const int n_extra_loc_params = (!fn.is_entry && my_caller_local_slots > 0) ? (my_caller_local_slots * 2) : 0;
    const bool has_any_extra_param = append_extra_ctx || (n_extra_loc_params > 0);
    for (size_t i = 0; i < fn.params.size(); ++i) {
        out << "    " << fn.params[i].raw_decl;
        if (i + 1 < fn.params.size() || has_any_extra_param) out << ",";
        out << "\n";
    }
    if (append_extra_ctx) {
        if (is_inst_func_extra && fn_reg_abi) {
            out << "    .reg .u64 %__kg_fctx";
        } else {
            out << "    .param .u64 __kg_ctx";
        }
        if (n_extra_loc_params > 0) out << ",";
        out << "\n";
    }
    if (!fn.is_entry && my_caller_local_slots > 0) {
        for (int s = 0; s < my_caller_local_slots; ++s) {
            const bool is_last = (s + 1 == my_caller_local_slots);
            if (fn_reg_abi) {
                out << "    .reg .u64 %__kg_flb_" << s << ",\n";
                out << "    .reg .u64 %__kg_fls_" << s << (is_last ? "" : ",") << "\n";
            } else {
                out << "    .param .u64 __kg_loc_b_" << s << ",\n";
                out << "    .param .u64 __kg_loc_s_" << s << (is_last ? "" : ",") << "\n";
            }
        }
    }
    out << ")";
    if (!fn.post_param_directives.empty()) out << "\n" << fn.post_param_directives;
    out << "\n{\n";

    const bool has_inline_slow = inline_slow_fallback && !canon_preconds.checks.empty();
    std::unordered_set<int> raw_prologue_set =
        (force_checked_mode || cfg.clamping_only_sfi) ? ana.used_ptr_params : ana.fast_path_ptr_params;

    // Adaptive Spill-Free On-Demand Direct Bounds for truly high-register-pressure MMA/Attention kernels:
    // avoids pinning 20-42 persistent 32-bit hoisted regs across 255-reg MMA loops (fixes context_attn_nopad spills!)
    // without regressing 80-reg 2-3 pointer Triton GEMM/Attention kernels that fit comfortably in registers!
    const bool use_ondemand_direct =
        cfg.analysis.enable_uniform_hoisting && !cfg.clamping_only_sfi && fn.is_entry &&
        ((raw_prologue_set.size() >= 5 && fn.virtual_reg_count >= 500) ||
         (raw_prologue_set.size() >= 4 && fn.virtual_reg_count >= 1200) ||
         (force_checked_mode && raw_prologue_set.size() >= 5 && fn.virtual_reg_count >= 300));

    std::unordered_set<int> ondemand_direct_ptrs;
    std::unordered_set<int> prologue_hoist_set;
    if (use_ondemand_direct) {
        for (int p : raw_prologue_set) {
            if (p >= 0 && p < static_cast<int>(KG_MAX_PARAMS)) {
                ondemand_direct_ptrs.insert(p);
            } else {
                prologue_hoist_set.insert(p);
            }
        }
    } else {
        prologue_hoist_set = raw_prologue_set;
    }

    auto hoist_plans = compute_param_hoist_plans(
        fn, ana, cfg,
        /*include_fast_body=*/!force_checked_mode,
        /*include_slow_body=*/force_checked_mode || has_inline_slow);

    std::vector<int> prologue_ptrs(prologue_hoist_set.begin(), prologue_hoist_set.end());
    std::sort(prologue_ptrs.begin(), prologue_ptrs.end());

    std::unordered_set<int> all_decl_ptrs = prologue_hoist_set;
    std::vector<int> slow_only_ptrs;
    if (has_inline_slow) {
        for (int p : ana.used_ptr_params) {
            if (use_ondemand_direct && p >= 0 && p < static_cast<int>(KG_MAX_PARAMS)) {
                ondemand_direct_ptrs.insert(p);
                continue;
            }
            all_decl_ptrs.insert(p);
            if (!prologue_hoist_set.count(p)) {
                slow_only_ptrs.push_back(p);
            }
        }
        std::sort(slow_only_ptrs.begin(), slow_only_ptrs.end());
    }
    std::vector<int> decl_ptrs(all_decl_ptrs.begin(), all_decl_ptrs.end());
    std::sort(decl_ptrs.begin(), decl_ptrs.end());

    bool has_loops = false;
    if (cfg.inject_soft_preemption && !cfg.clamping_only_sfi) {
        for (const auto& lp : ana.loops) {
            if (force_checked_mode || force_watchdog_only || !lp.has_host_finite_precond) {
                has_loops = true;
                break;
            }
        }
    }
    const bool has_loop_precond = [&]() {
        for (const auto& c : canon_preconds.checks) {
            if (c.kind == CanonicalCheckKind::LoopFinite) return true;
        }
        return false;
    }();
    const bool func_uses_mod_bar =
        !fn.is_entry && module_needs_shared_bar_state && (ana.total_barriers > 0 || calls_bar_func);
    const bool entry_uses_mod_bar =
        fn.is_entry && module_needs_shared_bar_state && calls_bar_func;
    const bool use_mod_bar_state = func_uses_mod_bar || entry_uses_mod_bar;

    const bool check_wbar_in_main =
        force_checked_mode || (force_watchdog_only && has_loops && !ana.all_loops_cta_uniform_wd);
    const bool func_uses_mod_wbar =
        !fn.is_entry && module_needs_shared_wbar_state &&
        (ana.has_guarded_warp_barrier || ana.has_guarded_warp_barrier_checked || calls_wbar_func);
    const bool entry_uses_mod_wbar =
        fn.is_entry && module_needs_shared_wbar_state && calls_wbar_func;
    const bool use_mod_wbar_state = func_uses_mod_wbar || entry_uses_mod_wbar;

    const bool has_soft_wbar = !cfg.clamping_only_sfi && cfg.inject_barrier_guards &&
                               (ana.has_guarded_warp_barrier ||
                                (check_wbar_in_main && ana.has_guarded_warp_barrier_checked) ||
                                use_mod_wbar_state);
    const bool slow_has_soft_wbar = has_inline_slow && !cfg.clamping_only_sfi && cfg.inject_barrier_guards &&
                                    (ana.has_guarded_warp_barrier ||
                                     ana.has_guarded_warp_barrier_checked ||
                                     use_mod_wbar_state);
    const bool declare_soft_wbar_state = has_soft_wbar || slow_has_soft_wbar;

    const bool need_warp_coll_guard = !cfg.clamping_only_sfi && cfg.inject_barrier_guards &&
                                      (ana.has_guarded_warp_collective ||
                                       (check_wbar_in_main && ana.has_guarded_warp_collective_checked));
    const bool slow_needs_warp_coll_guard = has_inline_slow && !cfg.clamping_only_sfi && cfg.inject_barrier_guards &&
                                            (ana.has_guarded_warp_collective ||
                                             ana.has_guarded_warp_collective_checked);

    const bool checked_has_async_warp =
        (has_loops && !ana.all_loops_cta_uniform_wd) ||
        ana.has_guarded_warp_barrier || ana.has_guarded_warp_collective || ana.has_assert_or_trap ||
        (check_wbar_in_main && (ana.has_guarded_warp_barrier_checked || ana.has_guarded_warp_collective_checked));
    const bool demote_checked_bars = (force_checked_mode || force_watchdog_only) && checked_has_async_warp &&
                                     cfg.inject_barrier_guards && !cfg.clamping_only_sfi && (ana.total_barriers > 0);
    const bool force_demote_all_bars = !cfg.clamping_only_sfi && cfg.inject_barrier_guards &&
                                       (demote_checked_bars || calls_bar_func || calls_async_abort_func || !fn.is_entry);
    const bool has_soft_barriers = !cfg.clamping_only_sfi && cfg.inject_barrier_guards &&
                                   ((ana.soft_barriers_rewritten > 0) ||
                                    (force_demote_all_bars && ana.total_barriers > 0) ||
                                    use_mod_bar_state);
    const uint32_t eff_uniform_bars_kept = force_demote_all_bars ? 0u : ana.uniform_barriers_kept;

    const bool slow_has_async_warp =
        (cfg.inject_soft_preemption && !ana.loops.empty() && !ana.all_loops_cta_uniform_wd) ||
        ana.has_guarded_warp_barrier || ana.has_guarded_warp_collective || ana.has_assert_or_trap ||
        ana.has_guarded_warp_barrier_checked || ana.has_guarded_warp_collective_checked;
    const bool slow_demote_bars = has_inline_slow &&
                                  cfg.inject_barrier_guards && !cfg.clamping_only_sfi &&
                                  slow_has_async_warp && (ana.total_barriers > 0);
    const bool slow_has_soft_barriers = has_soft_barriers || slow_demote_bars;
    const uint32_t slow_eff_uniform_bars = (force_demote_all_bars || slow_demote_bars) ? 0u : eff_uniform_bars_kept;
    const bool declare_soft_bar_state = has_soft_barriers || slow_demote_bars;

    const bool need_watchdog = !cfg.clamping_only_sfi && (has_loops || has_soft_barriers || has_soft_wbar);
    const bool need_wall_timeout = !cfg.clamping_only_sfi &&
        (need_watchdog || (has_loop_precond && (force_checked_mode || force_watchdog_only)));
    const bool has_any_dynamic_mem = force_checked_mode || (ana.dynamic_fast_checks > 0) || (ana.dynamic_scan_checks > 0);
    const bool need_warp_bar_guard = has_soft_wbar;
    const bool need_entry_abort_drain =
        !cfg.clamping_only_sfi &&
        (need_watchdog || need_wall_timeout || has_soft_barriers || ana.has_assert_or_trap ||
         need_warp_bar_guard || need_warp_coll_guard || calls_instrumented_func);
    const bool slow_needs_wd_init =
        has_inline_slow &&
        ((!need_watchdog && cfg.inject_soft_preemption && !cfg.clamping_only_sfi && !ana.loops.empty()) ||
         (!has_soft_barriers && slow_demote_bars) ||
         (!has_soft_wbar && slow_has_soft_wbar));
    const bool need_uabort_state =
        !cfg.clamping_only_sfi &&
        ((need_entry_abort_drain && eff_uniform_bars_kept > 0) ||
         (slow_needs_wd_init && slow_eff_uniform_bars > 0));
    const bool need_ctx = is_inst_func || calls_instrumented_func || is_inst_func_extra ||
                          (!cfg.clamping_only_sfi && ana.has_assert_or_trap) ||
                          need_warp_bar_guard || need_warp_coll_guard ||
                          slow_has_soft_wbar || slow_needs_warp_coll_guard ||
                          has_any_dynamic_mem || need_wall_timeout || has_inline_slow;
    if (out_used_ctx != nullptr) {
        *out_used_ctx = need_ctx;
    }

    std::unordered_set<int> reserved_bars;
    const int uabort_bar_id = need_uabort_state ? pick_free_barrier_id(fn, reserved_bars) : -1;
    const int soft_bar_init_id =
        ((has_soft_barriers || has_soft_wbar) && fn.is_entry) ? pick_free_barrier_id(fn, reserved_bars) : -1;
    const int slow_bar_init_id =
        (((!has_soft_barriers && slow_demote_bars) || (!has_soft_wbar && slow_has_soft_wbar)) && fn.is_entry)
            ? pick_free_barrier_id(fn, reserved_bars)
            : -1;
    const int main_wd_bar_id =
        (has_loops && !has_soft_barriers && !has_soft_wbar &&
         !need_warp_coll_guard && !ana.has_assert_or_trap && !calls_async_abort_func &&
         eff_uniform_bars_kept > 0 && uabort_bar_id >= 0 &&
         ((force_checked_mode || force_watchdog_only) ? ana.all_loops_cta_uniform_wd : ana.all_active_wd_loops_cta_uniform))
            ? pick_free_barrier_id(fn, reserved_bars)
            : -1;
    const int slow_wd_bar_id =
        (has_inline_slow && cfg.inject_soft_preemption && !cfg.clamping_only_sfi && uabort_bar_id >= 0 &&
         !ana.loops.empty() && !slow_has_soft_barriers && !slow_has_soft_wbar &&
         !slow_needs_warp_coll_guard && !ana.has_assert_or_trap && !calls_async_abort_func &&
         slow_eff_uniform_bars > 0 && ana.all_loops_cta_uniform_wd)
            ? (main_wd_bar_id >= 0 ? main_wd_bar_id : pick_free_barrier_id(fn, reserved_bars))
            : -1;

    const std::string sym_sfx = force_checked_mode ? "_s" : (force_watchdog_only ? "_w" : "");
    const std::string bar_state = use_mod_bar_state
        ? std::string("__kg_mod_bar_state")
        : ("__kg_bar_state_" + std::to_string(fid) + sym_sfx);
    const std::string bar_lanes = use_mod_bar_state
        ? std::string("__kg_mod_bar_lanes")
        : ("__kg_bar_lanes_" + std::to_string(fid) + sym_sfx);
    const std::string pbar_state = "__kg_pbar_state_" + std::to_string(fid) + sym_sfx;
    const std::string pbar_lanes = "__kg_pbar_lanes_" + std::to_string(fid) + sym_sfx;
    const std::string wbar_mask = use_mod_wbar_state
        ? std::string("__kg_mod_wbar_mask")
        : ("__kg_wbar_mask_" + std::to_string(fid) + sym_sfx);
    const std::string wbar_done = use_mod_wbar_state
        ? std::string("__kg_mod_wbar_done")
        : ("__kg_wbar_done_" + std::to_string(fid) + sym_sfx);
    const std::string uabort_sym = "__kg_uabort_" + std::to_string(fid) + sym_sfx;
    const std::string safe_exit = "$KG_F" + std::to_string(fid) +
                                  (force_checked_mode ? "_S_EXIT" : (force_watchdog_only ? "_W_EXIT" : "_SAFE_EXIT"));

    std::vector<int> partial_bar_ids;
    std::unordered_map<int, int> partial_bar_id_to_slot;
    if (declare_soft_bar_state && ana.partial_barriers_rewritten > 0) {
        std::unordered_set<int> pb_set;
        for (const auto& kv : ana.barrier_plans) {
            if (kv.second.is_partial_cta) pb_set.insert(kv.second.partial_bar_id);
        }
        partial_bar_ids.assign(pb_set.begin(), pb_set.end());
        std::sort(partial_bar_ids.begin(), partial_bar_ids.end());
        for (size_t idx = 0; idx < partial_bar_ids.size(); ++idx) {
            partial_bar_id_to_slot[partial_bar_ids[idx]] = static_cast<int>(idx);
        }
    }

    // Collect all KG internal .shared symbols in scope so dynamic .shared checks can NEVER tamper with them!
    std::vector<KgSharedRegion> kg_shared_regions;
    if (module_needs_shared_bar_state) {
        kg_shared_regions.push_back({"__kg_mod_bar_state", 16u});
        kg_shared_regions.push_back({"__kg_mod_bar_lanes", 256u});
    }
    if (module_needs_shared_wbar_state) {
        kg_shared_regions.push_back({"__kg_mod_wbar_mask", 4096u});
        kg_shared_regions.push_back({"__kg_mod_wbar_done", 144u});
    }
    if (need_ctx && declare_soft_bar_state && !use_mod_bar_state) {
        kg_shared_regions.push_back({bar_state, 16u});
        kg_shared_regions.push_back({bar_lanes, 256u});
    }
    if (need_ctx && declare_soft_wbar_state && !use_mod_wbar_state) {
        kg_shared_regions.push_back({wbar_mask, 4096u});
        kg_shared_regions.push_back({wbar_done, 144u});
    }
    if (need_ctx && declare_soft_bar_state && !partial_bar_ids.empty()) {
        const uint32_t npb = static_cast<uint32_t>(partial_bar_ids.size());
        kg_shared_regions.push_back({pbar_state, npb * 16u});
        kg_shared_regions.push_back({pbar_lanes, npb * 256u});
    }
    if (need_ctx && need_uabort_state) {
        kg_shared_regions.push_back({uabort_sym, 4u});
    }

    std::string ctx_reload_inst;
    if (need_ctx) {
        if (append_extra_ctx) {
            if (is_inst_func_extra && fn_reg_abi) {
                ctx_reload_inst = "    mov.u64 %kg_ctx, %__kg_fctx;\n";
            } else {
                ctx_reload_inst = "    ld.param.u64 %kg_ctx, [__kg_ctx];\n";
            }
        } else {
            ctx_reload_inst = "    ld.global.nc.u64 %kg_ctx, [__kg_ctx_global];\n";
        }
    }

    if (need_ctx) {
        out << "    .reg .u64 %kg_ctx, %kg_t0, %kg_budget, %kg_tmp64, %kg_addr, %kg_off, %kg_lim;\n";
        out << "    .reg .u64 %kg_scan_p, %kg_scan_b, %kg_scan_s, %kg_rb, %kg_re, %kg_bbf_addr;\n";
        out << "    .reg .u32 %kg_tmp32, %kg_i, %kg_nreg, %kg_blo, %kg_bhi, %kg_bmid, %kg_loop_cnt, %kg_stride_mask;\n";
        out << "    .reg .u32 %kg_cta_size, %kg_bar_target, %kg_fbit, %kg_sbase, %kg_soff, %kg_slim, %kg_bbf_site;\n";
        out << "    .reg .pred %kg_p, %kg_p2, %kg_p_sp, %kg_ok, %kg_eff, %kg_orig, %kg_sh_ok, %kg_bbf;\n";
        if (declare_soft_bar_state || declare_soft_wbar_state) {
            out << "    .reg .u32 %kg_warp_idx, %kg_lane_bit, %kg_wmask, %kg_total_threads;\n";
        }
        if (ana.has_warp_collective_mem || declare_soft_wbar_state || need_warp_coll_guard || slow_needs_warp_coll_guard) {
            out << "    .reg .u32 %kg_amask;\n";
        }
        if (ana.has_warp_collective_mem) {
            out << "    .reg .pred %kg_wok;\n";
        }
        for (int pbid : partial_bar_ids) {
            out << "    .reg .u32 %kg_pbar_tgt_" << pbid << ";\n";
        }
        if (!fn.is_entry && my_caller_local_slots > 0) {
            for (int s = 0; s < my_caller_local_slots; ++s) {
                out << "    .reg .u64 %kg_cloc_b_" << s << ", %kg_cloc_s_" << s << ";\n";
            }
        }
        for (int k : decl_ptrs) {
            auto hpit = hoist_plans.find(k);
            const bool nr = (hpit != hoist_plans.end()) ? hpit->second.need_read : true;
            const bool nw = (hpit != hoist_plans.end()) ? hpit->second.need_write : true;
            if (!nr && !nw) continue;
            out << "    .reg .u64 %kg_base_" << k;
            if (nr) out << ", %kg_rsize_" << k;
            if (nw) out << ", %kg_wsize_" << k;
            out << ";\n";
        }
        if (!force_checked_mode && !cfg.clamping_only_sfi) {
            for (const auto& kv : ana.coalesced_groups) {
                out << "    .reg .pred %kg_cg_" << kv.first << ", %kg_cgf_" << kv.first << ";\n";
            }
        }
        if (declare_soft_bar_state) {
            if (!use_mod_bar_state) {
                out << "    .shared .align 8 .u32 " << bar_state << "[4];\n";
                out << "    .shared .align 8 .u32 " << bar_lanes << "[64];\n";
            }
            if (!partial_bar_ids.empty()) {
                const uint32_t npb = static_cast<uint32_t>(partial_bar_ids.size());
                out << "    .shared .align 8 .u32 " << pbar_state << "[" << (npb * 4u) << "];\n";
                out << "    .shared .align 8 .u32 " << pbar_lanes << "[" << (npb * 64u) << "];\n";
            }
        }
        if (declare_soft_wbar_state && !use_mod_wbar_state) {
            out << "    .shared .align 8 .u32 " << wbar_mask << "[1024];\n";
            out << "    .shared .align 8 .u32 " << wbar_done << "[36];\n";
        }
        if (need_uabort_state) {
            out << "    .shared .align 4 .u32 " << uabort_sym << ";\n";
        }
    }

    // Hoist original top-level .reg / .shared / .local directives via structured AST flag
    {
        int bdepth = 0;
        for (const auto& st : fn.stmts) {
            if (st.kind == PtxStmtKind::BlockOpen) { ++bdepth; continue; }
            if (st.kind == PtxStmtKind::BlockClose) { --bdepth; continue; }
            if (bdepth == 0 && st.kind == PtxStmtKind::Directive && st.is_hoistable_decl) {
                out << st.raw_line << "\n";
            }
        }
    }

    if (need_ctx) {
        if (append_extra_ctx) {
            if (is_inst_func_extra && fn_reg_abi) {
                out << "    mov.u64 %kg_ctx, %__kg_fctx;\n";
            } else {
                out << "    ld.param.u64 %kg_ctx, [__kg_ctx];\n";
            }
        } else {
            out << "    ld.global.nc.u64 %kg_ctx, [__kg_ctx_global];\n";
        }
        if (!fn.is_entry && my_caller_local_slots > 0) {
            for (int s = 0; s < my_caller_local_slots; ++s) {
                if (fn_reg_abi) {
                    out << "    mov.u64 %kg_cloc_b_" << s << ", %__kg_flb_" << s << ";\n";
                    out << "    mov.u64 %kg_cloc_s_" << s << ", %__kg_fls_" << s << ";\n";
                } else {
                    out << "    ld.param.u64 %kg_cloc_b_" << s << ", [__kg_loc_b_" << s << "];\n";
                    out << "    ld.param.u64 %kg_cloc_s_" << s << ", [__kg_loc_s_" << s << "];\n";
                }
            }
        }
    }

    auto emit_soft_bar_init = [&](std::ostream& os, const std::string& tag,
                                  bool init_cta_bar, bool init_wbar,
                                  bool init_shared_mem, int init_bar_id) {
        // Compute linear_tid in %kg_soff and total_threads in %kg_total_threads (pure ALU, zero sync)
        os << "    mov.u32 %kg_tmp32, %ntid.x;\n";
        os << "    mov.u32 %kg_i, %ntid.y;\n";
        os << "    mov.u32 %kg_soff, %tid.z;\n";
        os << "    mul.lo.u32 %kg_soff, %kg_soff, %kg_i;\n";
        os << "    mov.u32 %kg_slim, %tid.y;\n";
        os << "    add.u32 %kg_soff, %kg_soff, %kg_slim;\n";
        os << "    mul.lo.u32 %kg_soff, %kg_soff, %kg_tmp32;\n";
        os << "    mov.u32 %kg_slim, %tid.x;\n";
        os << "    add.u32 %kg_soff, %kg_soff, %kg_slim;\n";
        // total_threads = ntid.x * ntid.y * ntid.z in %kg_slim and %kg_total_threads
        os << "    mul.lo.u32 %kg_slim, %kg_tmp32, %kg_i;\n";
        os << "    mov.u32 %kg_i, %ntid.z;\n";
        os << "    mul.lo.u32 %kg_slim, %kg_slim, %kg_i;\n";
        os << "    mov.u32 %kg_total_threads, %kg_slim;\n";
        // warp_idx = ltid >> 5, lane_bit = 1u << (ltid & 31)
        os << "    shr.u32 %kg_warp_idx, %kg_soff, 5;\n";
        os << "    and.b32 %kg_tmp32, %kg_soff, 31;\n";
        os << "    shl.b32 %kg_lane_bit, 1, %kg_tmp32;\n";
        // num_warps = (total_threads + 31) >> 5 stored in %kg_cta_size
        os << "    add.u32 %kg_cta_size, %kg_slim, 31;\n";
        os << "    shr.u32 %kg_cta_size, %kg_cta_size, 5;\n";
        // Expected warp bitmask %kg_wmask: 0xFFFFFFFF for full warp, (1u << rem) - 1u for partial tail warp
        os << "    shl.b32 %kg_tmp32, %kg_warp_idx, 5;\n";
        os << "    sub.u32 %kg_tmp32, %kg_slim, %kg_tmp32;\n";
        os << "    setp.ge.u32 %kg_p, %kg_tmp32, 32;\n";
        os << "    shl.b32 %kg_i, 1, %kg_tmp32;\n";
        os << "    sub.u32 %kg_i, %kg_i, 1;\n";
        os << "    selp.u32 %kg_wmask, 4294967295, %kg_i, %kg_p;\n";
        if (init_cta_bar) {
            os << "    mov.u32 %kg_bar_target, 0;\n";
            for (int pbid : partial_bar_ids) {
                os << "    mov.u32 %kg_pbar_tgt_" << pbid << ", 0;\n";
            }
        }
        // Only .entry initializes shared barrier state and runs init bar.sync (NEVER inside .func!).
        if (init_shared_mem && (init_cta_bar || init_wbar)) {
            auto emit_zero_u32_arr = [&](const std::string& sym, uint32_t count, const std::string& ltag) {
                const std::string lp = tag + "_" + ltag + "I";
                const std::string dn = tag + "_" + ltag + "D";
                os << "    mov.u32 %kg_i, %kg_soff;\n";
                os << lp << ":\n";
                os << "    setp.ge.u32 %kg_p, %kg_i, " << count << ";\n";
                os << "    @%kg_p bra " << dn << ";\n";
                os << "    shl.b32 %kg_tmp32, %kg_i, 2;\n";
                os << "    mov.u64 %kg_tmp64, " << sym << ";\n";
                os << "    cvt.u64.u32 %kg_off, %kg_tmp32;\n";
                os << "    add.u64 %kg_tmp64, %kg_tmp64, %kg_off;\n";
                os << "    st.shared.u32 [%kg_tmp64], 0;\n";
                os << "    add.u32 %kg_i, %kg_i, %kg_slim;\n";
                os << "    bra " << lp << ";\n";
                os << dn << ":\n";
            };
            if (init_cta_bar) {
                emit_zero_u32_arr(bar_lanes, 64u, "BL");
                os << "    setp.eq.u32 %kg_p, %kg_soff, 0;\n";
                os << "    @%kg_p st.shared.u32 [" << bar_state << "], 0;\n";
                os << "    @%kg_p st.shared.u32 [" << bar_state << " + 4], 0;\n";
                os << "    @%kg_p st.shared.u32 [" << bar_state << " + 8], 0;\n";
                os << "    @%kg_p st.shared.u32 [" << bar_state << " + 12], 0;\n";
                if (!partial_bar_ids.empty()) {
                    const uint32_t npb = static_cast<uint32_t>(partial_bar_ids.size());
                    emit_zero_u32_arr(pbar_lanes, npb * 64u, "PBL");
                    emit_zero_u32_arr(pbar_state, npb * 4u, "PBS");
                }
            }
            if (init_wbar) {
                emit_zero_u32_arr(wbar_mask, 1024u, "WBM");
                emit_zero_u32_arr(wbar_done, 36u, "WBD");
            }
            os << "    bar.sync " << (init_bar_id >= 0 ? init_bar_id : 0) << ";\n";
        }
    };

    const bool prologue_atomic_free_fault = (fn.virtual_reg_count >= 256ULL);
    auto emit_grid_drain_and_watchdog_init = [&](std::ostream& os, const std::string& tag, const std::string& exit_lbl,
                                                 bool init_wd, bool init_wall_to,
                                                 uint32_t body_uniform_bars, bool body_has_soft_bars,
                                                 bool body_has_soft_wbar) {
        if (cfg.clamping_only_sfi) return;
        if (body_uniform_bars == 0) {
            os << "    ld.global.cg.u32 %kg_tmp32, [%kg_ctx + " << ctx_off::ABORT_FLAG << "];\n";
            os << "    setp.ne.u32 %kg_p, %kg_tmp32, 0;\n";
            if (body_has_soft_bars || body_has_soft_wbar) {
                os << "    @!%kg_p bra " << tag << "_NOAB;\n";
                if (body_has_soft_bars) os << "    st.volatile.shared.u32 [" << bar_state << " + 4], 1;\n";
                if (body_has_soft_wbar) os << "    st.volatile.shared.u32 [" << wbar_done << " + 128], 1;\n";
                os << "    bra " << exit_lbl << ";\n";
                os << tag << "_NOAB:\n";
            } else {
                os << "    @%kg_p bra " << exit_lbl << ";\n";
            }
            if (init_wd) {
                os << "    mov.u64 %kg_t0, %clock64;\n";
                os << "    ld.global.nc.u64 %kg_budget, [%kg_ctx + " << ctx_off::CYCLE_BUDGET << "];\n";
                os << "    ld.global.nc.u32 %kg_stride_mask, [%kg_ctx + " << ctx_off::CHECK_STRIDE_MASK << "];\n";
                os << "    mov.u32 %kg_loop_cnt, 0;\n";
            }
            if (init_wall_to) {
                os << "    ld.global.nc.u64 %kg_rb, [%kg_ctx + " << ctx_off::WALL_TIMEOUT_NS << "];\n";
                os << "    setp.eq.u64 %kg_p, %kg_rb, 0;\n";
                os << "    @%kg_p bra " << tag << "_GTOK;\n";
                os << "    mov.u64 %kg_tmp64, %globaltimer;\n";
                os << "    ld.global.cg.u64 %kg_lim, [%kg_ctx + " << ctx_off::GRID_START_GTIMER << "];\n";
                os << "    setp.ne.u64 %kg_p, %kg_lim, 0;\n";
                os << "    @%kg_p bra " << tag << "_GTCHK;\n";
                os << "    atom.global.cas.b64 %kg_lim, [%kg_ctx + " << ctx_off::GRID_START_GTIMER << "], 0, %kg_tmp64;\n";
                os << "    setp.ne.u64 %kg_p, %kg_lim, 0;\n";
                os << "    @!%kg_p mov.u64 %kg_lim, %kg_tmp64;\n";
                os << tag << "_GTCHK:\n";
                // Guard against unsigned underflow when another SM won CAS with a slightly later %globaltimer!
                os << "    setp.le.u64 %kg_p, %kg_tmp64, %kg_lim;\n";
                os << "    @%kg_p bra " << tag << "_GTOK;\n";
                os << "    sub.u64 %kg_tmp64, %kg_tmp64, %kg_lim;\n";
                os << "    setp.gt.u64 %kg_p, %kg_tmp64, %kg_rb;\n";
                os << "    @!%kg_p bra " << tag << "_GTOK;\n";
                if (prologue_atomic_free_fault) {
                    os << "    st.global.u8 [%kg_ctx + " << (ctx_off::FAULT_FLAGS + 3u) << "], 1;\n";
                } else {
                    os << "    atom.global.or.b32 %kg_tmp32, [%kg_ctx + " << ctx_off::FAULT_BITMAP << "], " << KG_FAULT_TIMEOUT << ";\n";
                }
                os << "    st.global.cg.u32 [%kg_ctx + " << ctx_off::ABORT_FLAG << "], 1;\n";
                if (body_has_soft_bars) {
                    os << "    st.volatile.shared.u32 [" << bar_state << " + 4], 1;\n";
                }
                if (body_has_soft_wbar) {
                    os << "    st.volatile.shared.u32 [" << wbar_done << " + 128], 1;\n";
                }
                os << "    bra " << exit_lbl << ";\n";
                os << tag << "_GTOK:\n";
            }
        } else {
            os << "    mov.u32 %kg_tmp32, %tid.x;\n";
            os << "    mov.u32 %kg_i, %tid.y;\n";
            os << "    or.b32 %kg_tmp32, %kg_tmp32, %kg_i;\n";
            os << "    mov.u32 %kg_i, %tid.z;\n";
            os << "    or.b32 %kg_tmp32, %kg_tmp32, %kg_i;\n";
            os << "    setp.ne.u32 %kg_p, %kg_tmp32, 0;\n";
            os << "    @%kg_p bra " << tag << "_UAB_SYNC;\n";
            os << "    ld.global.cg.u32 %kg_tmp32, [%kg_ctx + " << ctx_off::ABORT_FLAG << "];\n";
            if (init_wall_to) {
                os << "    setp.ne.u32 %kg_p, %kg_tmp32, 0;\n";
                os << "    @%kg_p bra " << tag << "_UAB_ST;\n";
                os << "    ld.global.nc.u64 %kg_rb, [%kg_ctx + " << ctx_off::WALL_TIMEOUT_NS << "];\n";
                os << "    setp.eq.u64 %kg_p, %kg_rb, 0;\n";
                os << "    @%kg_p bra " << tag << "_UAB_ST;\n";
                os << "    mov.u64 %kg_tmp64, %globaltimer;\n";
                os << "    ld.global.cg.u64 %kg_lim, [%kg_ctx + " << ctx_off::GRID_START_GTIMER << "];\n";
                os << "    setp.ne.u64 %kg_p, %kg_lim, 0;\n";
                os << "    @%kg_p bra " << tag << "_UAB_GTC;\n";
                os << "    atom.global.cas.b64 %kg_lim, [%kg_ctx + " << ctx_off::GRID_START_GTIMER << "], 0, %kg_tmp64;\n";
                os << "    setp.ne.u64 %kg_p, %kg_lim, 0;\n";
                os << "    @!%kg_p mov.u64 %kg_lim, %kg_tmp64;\n";
                os << tag << "_UAB_GTC:\n";
                os << "    setp.le.u64 %kg_p, %kg_tmp64, %kg_lim;\n";
                os << "    @%kg_p bra " << tag << "_UAB_ST;\n";
                os << "    sub.u64 %kg_tmp64, %kg_tmp64, %kg_lim;\n";
                os << "    setp.gt.u64 %kg_p, %kg_tmp64, %kg_rb;\n";
                os << "    @!%kg_p bra " << tag << "_UAB_ST;\n";
                if (prologue_atomic_free_fault) {
                    os << "    st.global.u8 [%kg_ctx + " << (ctx_off::FAULT_FLAGS + 3u) << "], 1;\n";
                } else {
                    os << "    atom.global.or.b32 %kg_tmp32, [%kg_ctx + " << ctx_off::FAULT_BITMAP << "], " << KG_FAULT_TIMEOUT << ";\n";
                }
                os << "    st.global.cg.u32 [%kg_ctx + " << ctx_off::ABORT_FLAG << "], 1;\n";
                os << "    mov.u32 %kg_tmp32, 1;\n";
                os << tag << "_UAB_ST:\n";
            }
            os << "    st.shared.u32 [" << uabort_sym << "], %kg_tmp32;\n";
            os << tag << "_UAB_SYNC:\n";
            os << "    bar.sync " << (uabort_bar_id >= 0 ? uabort_bar_id : 0) << ";\n";
            os << "    ld.shared.u32 %kg_tmp32, [" << uabort_sym << "];\n";
            os << "    setp.ne.u32 %kg_p, %kg_tmp32, 0;\n";
            os << "    @%kg_p bra " << exit_lbl << ";\n";
            if (init_wd) {
                os << "    mov.u64 %kg_t0, %clock64;\n";
                os << "    ld.global.nc.u64 %kg_budget, [%kg_ctx + " << ctx_off::CYCLE_BUDGET << "];\n";
                os << "    ld.global.nc.u32 %kg_stride_mask, [%kg_ctx + " << ctx_off::CHECK_STRIDE_MASK << "];\n";
                os << "    mov.u32 %kg_loop_cnt, 0;\n";
            }
        }
    };

    // CRITICAL ORDERING: Initialize soft-barrier shared state (and run init bar.sync in .entry)
    // BEFORE emit_grid_drain_and_watchdog_init so NO thread can early-exit before soft_bar_init_id,
    // and abort flags are safely zeroed before any early-exit sets them!
    const std::string tag_sfx = force_checked_mode ? "_S" : (force_watchdog_only ? "_W" : "_F");
    if (has_soft_barriers || has_soft_wbar) {
        emit_soft_bar_init(
            out, "$KG_F" + std::to_string(fid) + tag_sfx,
            has_soft_barriers, has_soft_wbar,
            /*init_shared_mem=*/fn.is_entry, soft_bar_init_id);
    }

    std::ostringstream body_s, slow_s, cold_s;

    if (need_ctx && need_entry_abort_drain) {
        emit_grid_drain_and_watchdog_init(
            out, "$KG_F" + std::to_string(fid) + (force_checked_mode ? "_SP" : (force_watchdog_only ? "_WP" : "_FP")),
            safe_exit, need_watchdog, need_wall_timeout, eff_uniform_bars_kept, has_soft_barriers, has_soft_wbar);
    }

    emit_ptr_param_hoist_block(
        out, cold_s, fid,
        force_checked_mode ? "CP" : (force_watchdog_only ? "WP" : "FP"),
        fn, prologue_ptrs, hoist_plans, ctx_reload_inst);

    if (has_inline_slow) {
        std::string slow_lbl = "$KG_F" + std::to_string(fid) + "_SLOW_BODY";
        std::string fast_go  = "$KG_F" + std::to_string(fid) + "_FAST_GO";
        emit_canonical_preconditions_ptx(out, fid, canon_preconds, slow_lbl, fast_go);
    }

    std::unordered_set<std::string> fn_labels;
    for (const auto& st : fn.stmts) {
        if (st.kind == PtxStmtKind::Label) fn_labels.insert(st.label_name);
    }

    int site_counter = 1;
    emit_function_body(body_s, cold_s, fid, bar_state, bar_lanes, pbar_state, pbar_lanes, partial_bar_id_to_slot,
                       wbar_mask, wbar_done, has_soft_barriers, has_soft_wbar,
                       use_mod_bar_state, eff_uniform_bars_kept, force_demote_all_bars, check_wbar_in_main,
                       main_wd_bar_id, kg_shared_regions, fn_static_smem_bytes,
                       my_caller_local_slots, func_caller_local_slots,
                       mod, fn, ana, cfg, force_checked_mode, force_watchdog_only, ctx_reload_inst,
                       prologue_hoist_set, hoist_plans, ondemand_direct_ptrs,
                       "", fn_labels, instrumented_funcs, func_uses_reg_params, site_counter);

    out << body_s.str();
    out << safe_exit << ":\n";
    emit_zero_return_params(out, fn, need_ctx);
    out << "    ret;\n";

    if (has_inline_slow) {
        const std::string slow_exit = "$KG_F" + std::to_string(fid) + "_S_EXIT";
        out << "$KG_F" << fid << "_SLOW_BODY:\n";
        const bool need_slow_cta_init = (!has_soft_barriers && slow_demote_bars);
        const bool need_slow_wbar_init = (!has_soft_wbar && slow_has_soft_wbar);
        if (need_slow_cta_init || need_slow_wbar_init) {
            emit_soft_bar_init(
                out, "$KG_F" + std::to_string(fid) + "_SLB",
                need_slow_cta_init, need_slow_wbar_init,
                /*init_shared_mem=*/fn.is_entry, slow_bar_init_id);
        }
        if (slow_needs_wd_init) {
            emit_grid_drain_and_watchdog_init(
                out, "$KG_F" + std::to_string(fid) + "_SLWP", slow_exit,
                /*init_wd=*/true, /*init_wall_to=*/true,
                slow_eff_uniform_bars, slow_has_soft_barriers, slow_has_soft_wbar);
        }
        emit_ptr_param_hoist_block(out, cold_s, fid, "SL", fn, slow_only_ptrs, hoist_plans, ctx_reload_inst);
        emit_function_body(slow_s, cold_s, fid, bar_state, bar_lanes, pbar_state, pbar_lanes, partial_bar_id_to_slot,
                           wbar_mask, wbar_done, slow_has_soft_barriers, slow_has_soft_wbar,
                           use_mod_bar_state, slow_eff_uniform_bars, force_demote_all_bars || slow_demote_bars,
                           /*enable_checked_warp_guards=*/true,
                           slow_wd_bar_id, kg_shared_regions, fn_static_smem_bytes,
                           my_caller_local_slots, func_caller_local_slots,
                           mod, fn, ana, cfg, /*force_dynamic_for_sace=*/true, /*force_watchdog_only=*/false,
                           ctx_reload_inst, all_decl_ptrs, hoist_plans,
                           ondemand_direct_ptrs, "_KGSLOW", fn_labels,
                           instrumented_funcs, func_uses_reg_params, site_counter);
        out << slow_s.str();
        out << slow_exit << ":\n";
        emit_zero_return_params(out, fn, need_ctx);
        out << "    ret;\n";
    }

    out << cold_s.str();
    out << "}\n";
    return out.str();
}

} // namespace

RewriteResult rewrite_ptx(const std::string& ptx_source, const RewriteConfig& cfg) {
    RewriteResult res;
    auto t0 = std::chrono::steady_clock::now();

    if (cfg.max_source_bytes > 0 && ptx_source.size() > cfg.max_source_bytes) {
        res.success = false;
        res.error_msg = "KernelGuard PTX Admission Gate: source bytes (" +
                        std::to_string(ptx_source.size()) + ") exceed limit (" +
                        std::to_string(cfg.max_source_bytes) + ")";
        return res;
    }

    // Admission Gate: strictly reject any reserved KernelGuard namespace identifiers in user PTX
    {
        std::string bad_tok;
        if (find_reserved_namespace_token(ptx_source, bad_tok)) {
            res.success = false;
            res.error_msg = "KernelGuard PTX Admission Gate: reserved KernelGuard namespace identifier '" +
                            bad_tok + "' is forbidden in user PTX";
            return res;
        }
    }

    PtxModule mod = parse_ptx_module(ptx_source);
    auto t1 = std::chrono::steady_clock::now();

    if (mod.has_parse_error) {
        res.success = false;
        res.error_msg = "KernelGuard PTX Admission Gate: PTX parse error: " + mod.parse_error_msg;
        return res;
    }

    if (cfg.max_virtual_regs > 0 && mod.total_virtual_regs > cfg.max_virtual_regs) {
        res.success = false;
        res.error_msg = "KernelGuard PTX Admission Gate: virtual registers (" +
                        std::to_string(mod.total_virtual_regs) + ") exceed limit (" +
                        std::to_string(cfg.max_virtual_regs) + ")";
        return res;
    }

    for (const auto& gd : mod.module_global_decls) {
        if (gd.is_extern) {
            res.success = false;
            res.error_msg = "KernelGuard PTX Admission Gate: .extern .global symbol '" + gd.name + "' is unsupported";
            return res;
        }
        if (gd.byte_size == 0) {
            res.success = false;
            res.error_msg = "KernelGuard PTX Admission Gate: unsized .global symbol '" + gd.name + "' is unsupported";
            return res;
        }
    }

    for (const auto& cd : mod.module_const_decls) {
        if (cd.is_extern) {
            res.success = false;
            res.error_msg = "KernelGuard PTX Admission Gate: .extern .const symbol '" + cd.name + "' is unsupported";
            return res;
        }
        if (cd.byte_size == 0) {
            res.success = false;
            res.error_msg = "KernelGuard PTX Admission Gate: unsized .const symbol '" + cd.name + "' is unsupported";
            return res;
        }
    }

    std::unordered_set<std::string> defined_funcs;
    for (const auto& fn : mod.functions) {
        if (!fn.is_entry) defined_funcs.insert(fn.name);
    }

    auto is_disallowed_heap_or_cdp = [](const std::string& sym) {
        return sym == "malloc" || sym == "free" || sym == "__nv_malloc" || sym == "__nv_free" ||
               sym == "_Znwm" || sym == "_Znam" || sym == "_ZdlPv" || sym == "_ZdaPv" ||
               sym.rfind("cudaLaunchDevice", 0) == 0 || sym.rfind("cudaGetParameterBuffer", 0) == 0;
    };

    for (const auto& ef : mod.extern_funcs) {
        if (is_disallowed_heap_or_cdp(ef)) {
            res.success = false;
            res.error_msg = "KernelGuard PTX Admission Gate: unmanaged device heap or CDP '" + ef + "' is unsupported";
            return res;
        }
    }

    // Build .func call graph and Fail-Closed reject direct or mutual recursion!
    std::unordered_map<std::string, std::vector<std::string>> func_call_adj;
    for (const auto& fn : mod.functions) {
        if (fn.is_entry) continue;
        auto& adj = func_call_adj[fn.name];
        for (const auto& st : fn.stmts) {
            if (st.kind == PtxStmtKind::Instruction && st.is_call && !st.is_indirect_call &&
                defined_funcs.count(st.call_target)) {
                adj.push_back(st.call_target);
            }
        }
    }
    {
        std::unordered_map<std::string, int> color; // 0=unvisited, 1=visiting, 2=done
        std::string cycle_sym;
        auto dfs_cycle = [&](auto& self, const std::string& u) -> bool {
            color[u] = 1;
            auto it = func_call_adj.find(u);
            if (it != func_call_adj.end()) {
                for (const auto& v : it->second) {
                    int c = color[v];
                    if (c == 1) {
                        cycle_sym = v;
                        return true;
                    }
                    if (c == 0 && self(self, v)) return true;
                }
            }
            color[u] = 2;
            return false;
        };
        for (const auto& fn : mod.functions) {
            if (!fn.is_entry && color[fn.name] == 0) {
                if (dfs_cycle(dfs_cycle, fn.name)) {
                    res.success = false;
                    res.error_msg = "KernelGuard PTX Admission Gate: recursive .func call cycle involving '" +
                                    cycle_sym + "' is unsupported";
                    return res;
                }
            }
        }
    }

    std::vector<FunctionAnalysisResult> analyses;
    std::vector<std::shared_ptr<CanonicalPreconditionSet>> canon_sets;
    analyses.reserve(mod.functions.size());
    canon_sets.reserve(mod.functions.size());

    AnalysisConfig eff_analysis_cfg = cfg.analysis;
    if (cfg.clamping_only_sfi) {
        eff_analysis_cfg.enable_sace = false;
    }

    std::unordered_set<std::string> instrumented_funcs;
    std::unordered_set<std::string> func_has_barrier;
    std::unordered_set<std::string> func_has_wbar;
    std::unordered_set<std::string> func_has_async_abort;
    std::unordered_set<std::string> func_needs_caller_locals;
    std::unordered_map<std::string, bool> func_uses_reg_params;
    std::unordered_map<std::string, size_t> fn_name_to_idx;
    for (size_t fi = 0; fi < mod.functions.size(); ++fi) {
        fn_name_to_idx[mod.functions[fi].name] = fi;
    }

    auto accum_smem_decls = [](uint32_t cur, const std::vector<PtxSharedDecl>& decls) -> uint32_t {
        for (const auto& d : decls) {
            if (!d.is_extern && d.byte_size > 0) {
                uint32_t al = std::max<uint32_t>(1u, d.align);
                cur = (cur + al - 1u) & ~(al - 1u);
                cur += static_cast<uint32_t>(d.byte_size);
            }
        }
        return cur;
    };
    const uint32_t mod_static_smem = accum_smem_decls(0u, mod.module_shared_decls);
    std::vector<uint32_t> fn_static_smem_bytes(mod.functions.size(), mod_static_smem);
    for (size_t fi = 0; fi < mod.functions.size(); ++fi) {
        const auto& fn = mod.functions[fi];
        uint32_t tot = accum_smem_decls(mod_static_smem, fn.local_shared_decls);
        if (fn.is_entry) {
            // W1.4a: accumulate static .shared of ONLY transitively called .func callees of THIS .entry!
            std::unordered_set<std::string> vis_callees;
            std::vector<std::string> stk;
            for (const auto& st : fn.stmts) {
                if (st.kind == PtxStmtKind::Instruction && st.is_call && !st.is_indirect_call &&
                    defined_funcs.count(st.call_target) && vis_callees.insert(st.call_target).second) {
                    stk.push_back(st.call_target);
                }
            }
            while (!stk.empty()) {
                std::string cur_f = stk.back();
                stk.pop_back();
                auto fidx_it = fn_name_to_idx.find(cur_f);
                if (fidx_it != fn_name_to_idx.end()) {
                    tot = accum_smem_decls(tot, mod.functions[fidx_it->second].local_shared_decls);
                }
                auto adj_it = func_call_adj.find(cur_f);
                if (adj_it != func_call_adj.end()) {
                    for (const auto& nxt : adj_it->second) {
                        if (vis_callees.insert(nxt).second) stk.push_back(nxt);
                    }
                }
            }
        }
        fn_static_smem_bytes[fi] = tot;
    }

    for (const auto& fn : mod.functions) {
        if (!fn.is_entry) {
            func_uses_reg_params[fn.name] = (!fn.params.empty() && fn.params[0].is_reg_param);
        }
        if (fn.has_unresolved_indirect_branch) {
            res.success = false;
            res.error_msg = "KernelGuard PTX Admission Gate: unresolved indirect branch in '" + fn.name + "' is unsupported";
            return res;
        }
        for (const auto& st : fn.stmts) {
            if (st.kind == PtxStmtKind::Instruction && st.is_unsupported_unsafe_op) {
                res.success = false;
                res.error_msg = "KernelGuard PTX Admission Gate: " + st.unsafe_op_reason + " in '" + fn.name + "'";
                return res;
            }
            if (st.kind == PtxStmtKind::Instruction && !cfg.analysis.allow_unverified_sm90_wgmma &&
                (st.base_opcode == "wgmma" || st.mem.is_wgmma)) {
                res.success = false;
                res.error_msg = "KernelGuard PTX Admission Gate: Hopper sm_90a '" + st.full_opcode +
                                "' is fail-closed pending H100 silicon validation in '" + fn.name + "'";
                return res;
            }
            if (!fn.is_entry && st.kind == PtxStmtKind::Instruction &&
                st.is_cta_barrier && st.is_partial_cta_barrier) {
                res.success = false;
                res.error_msg = "KernelGuard PTX Admission Gate: partial-CTA barrier inside .func '" + fn.name + "' is unsupported";
                return res;
            }
            if (st.kind == PtxStmtKind::Instruction && st.is_call) {
                if (st.is_indirect_call) {
                    res.success = false;
                    res.error_msg = "KernelGuard PTX Admission Gate: indirect register call '" + st.call_target + "' in '" + fn.name + "' is unsupported";
                    return res;
                }
                if (!st.call_target.empty() &&
                    !defined_funcs.count(st.call_target) &&
                    !(cfg.allow_vprintf && st.call_target == "vprintf") &&
                    st.call_target != "__assertfail") {
                    res.success = false;
                    res.error_msg = "KernelGuard PTX Admission Gate: unresolved external .func call '" + st.call_target + "' is unsupported";
                    return res;
                }
            }
        }
        auto ana = analyze_ptx_function(mod, fn, eff_analysis_cfg);
        if (ana.has_unsafe_divergent_wgmma) {
            res.success = false;
            res.error_msg = "KernelGuard PTX Admission Gate: non-CTA-uniform or misaligned 128-thread warpgroup wgmma.mma_async in '" +
                            fn.name + "'";
            return res;
        }
        if (!fn.is_entry) {
            if (ana.has_unsafe_device_ops()) instrumented_funcs.insert(fn.name);
            if (ana.total_barriers > 0) func_has_barrier.insert(fn.name);
            if (ana.has_guarded_warp_barrier || ana.has_guarded_warp_barrier_checked) {
                func_has_wbar.insert(fn.name);
            }
            if (ana.total_barriers > 0 || !ana.loops.empty() || ana.has_assert_or_trap ||
                ana.has_guarded_warp_barrier || ana.has_guarded_warp_barrier_checked ||
                ana.has_guarded_warp_collective || ana.has_guarded_warp_collective_checked) {
                func_has_async_abort.insert(fn.name);
            }
            // W1.4b: check if .func performs any dynamic .local or generic memory check
            for (const auto& st : fn.stmts) {
                if (st.kind != PtxStmtKind::Instruction || st.mem.kind == PtxMemKind::None) continue;
                auto mit = ana.mem_plans.find(st.id);
                if (mit == ana.mem_plans.end()) continue;
                const auto& pl = mit->second;
                if (pl.decision == MemCheckDecision::SkipNonTracked ||
                    pl.decision == MemCheckDecision::EliminatedStaticLocal ||
                    pl.decision == MemCheckDecision::EliminatedStaticShared ||
                    pl.decision == MemCheckDecision::EliminatedStaticConst ||
                    pl.decision == MemCheckDecision::EliminatedStaticAffine) {
                    continue;
                }
                if (pl.space == PtxSpace::Local || st.mem.space == PtxSpace::Generic) {
                    func_needs_caller_locals.insert(fn.name);
                    break;
                }
            }
        }

        auto cset = lower_canonical_preconditions(fn, ana.entry_preconditions);
        analyses.push_back(std::move(ana));
        canon_sets.push_back(std::move(cset));
    }

    // Transitive call-graph propagation for .func needing %kg_ctx, barriers, wbar, caller locals, or async aborts
    bool prop_changed = true;
    while (prop_changed) {
        prop_changed = false;
        for (const auto& fn : mod.functions) {
            if (fn.is_entry) continue;
            for (const auto& st : fn.stmts) {
                if (st.kind != PtxStmtKind::Instruction || !st.is_call) continue;
                if (instrumented_funcs.count(st.call_target) && !instrumented_funcs.count(fn.name)) {
                    instrumented_funcs.insert(fn.name);
                    prop_changed = true;
                }
                if (func_has_barrier.count(st.call_target) && !func_has_barrier.count(fn.name)) {
                    func_has_barrier.insert(fn.name);
                    prop_changed = true;
                }
                if (func_has_wbar.count(st.call_target) && !func_has_wbar.count(fn.name)) {
                    func_has_wbar.insert(fn.name);
                    prop_changed = true;
                }
                if (func_has_async_abort.count(st.call_target) && !func_has_async_abort.count(fn.name)) {
                    func_has_async_abort.insert(fn.name);
                    prop_changed = true;
                }
                if (func_needs_caller_locals.count(st.call_target) && !func_needs_caller_locals.count(fn.name)) {
                    func_needs_caller_locals.insert(fn.name);
                    prop_changed = true;
                }
            }
        }
    }

    // W1.4b: Top-down DAG propagation of caller .local slot count (0..KG_MAX_CALLER_LOCAL_SLOTS)
    std::unordered_map<std::string, int> func_caller_local_slots;
    if (cfg.analysis.enable_local_checks && !func_needs_caller_locals.empty()) {
        bool loc_changed = true;
        while (loc_changed) {
            loc_changed = false;
            for (const auto& fn : mod.functions) {
                int own_loc = 0;
                for (const auto& ld : fn.local_decls) {
                    if (ld.byte_size > 0) ++own_loc;
                }
                int incoming = fn.is_entry ? 0 : func_caller_local_slots[fn.name];
                int avail = std::min(KG_MAX_CALLER_LOCAL_SLOTS, own_loc + incoming);
                if (avail <= 0) continue;
                for (const auto& st : fn.stmts) {
                    if (st.kind != PtxStmtKind::Instruction || !st.is_call) continue;
                    if (!func_needs_caller_locals.count(st.call_target)) continue;
                    int& cur_s = func_caller_local_slots[st.call_target];
                    if (avail > cur_s) {
                        cur_s = avail;
                        loc_changed = true;
                    }
                }
            }
        }
    }

    const bool module_needs_shared_bar_state =
        !cfg.clamping_only_sfi && cfg.inject_barrier_guards && !func_has_barrier.empty();
    const bool module_needs_shared_wbar_state =
        !cfg.clamping_only_sfi && cfg.inject_barrier_guards && !func_has_wbar.empty();

    // Demote barriers in any .entry that calls a barrier/async-abort .func before collecting stats
    for (size_t fi = 0; fi < mod.functions.size(); ++fi) {
        const auto& fn = mod.functions[fi];
        auto& ana = analyses[fi];
        const auto& cset = *canon_sets[fi];
        bool calls_async = false;
        for (const auto& st : fn.stmts) {
            if (st.kind == PtxStmtKind::Instruction && st.is_call &&
                (func_has_barrier.count(st.call_target) || func_has_async_abort.count(st.call_target))) {
                calls_async = true;
                break;
            }
        }
        if (fn.is_entry && calls_async) {
            if (ana.uniform_barriers_kept > 0) {
                for (auto& kv : ana.barrier_plans) {
                    if (kv.second.is_cta_uniform) {
                        kv.second.is_cta_uniform = false;
                        kv.second.reason = "demoted_due_to_callee_func_barrier_or_abort";
                        ana.uniform_barriers_kept--;
                        ana.soft_barriers_rewritten++;
                    }
                }
            }
            for (const auto& st : fn.stmts) {
                if (st.kind != PtxStmtKind::Instruction) continue;
                if (st.is_warp_barrier && ana.warp_barrier_needs_guard.count(st.id) == 0) {
                    ana.warp_barrier_needs_guard[st.id] = true;
                    ana.warp_barrier_needs_guard_checked.erase(st.id);
                    ana.has_guarded_warp_barrier = true;
                }
                if (st.is_warp_collective_op && ana.warp_collective_needs_guard.count(st.id) == 0) {
                    ana.warp_collective_needs_guard[st.id] = true;
                    ana.warp_collective_needs_guard_checked.erase(st.id);
                    ana.has_guarded_warp_collective = true;
                }
            }
            ana.has_guarded_warp_barrier_checked = !ana.warp_barrier_needs_guard_checked.empty();
            ana.has_guarded_warp_collective_checked = !ana.warp_collective_needs_guard_checked.empty();
        }
        if (fn.is_entry) {
            res.entry_names.push_back(fn.name);
            res.stats.num_entries++;
            res.stats.entry_preconditions += static_cast<uint32_t>(cset.checks.size());
        }
        if (fn.is_entry || ana.has_unsafe_device_ops()) {
            res.stats.total_global_mem_ops += ana.total_global_mem_ops;
            res.stats.total_shared_mem_ops += ana.total_shared_mem_ops;
            res.stats.total_local_mem_ops += ana.total_local_mem_ops;
            res.stats.eliminated_static_affine += ana.eliminated_static_affine;
            res.stats.eliminated_static_shared += ana.total_shared_mem_ops > 0 ? ana.eliminated_static_shared : 0;
            res.stats.eliminated_static_local += ana.eliminated_static_local;
            res.stats.eliminated_coalesced += ana.eliminated_coalesced;
            res.stats.dynamic_fast_checks += ana.dynamic_fast_checks;
            res.stats.dynamic_scan_checks += ana.dynamic_scan_checks;
            res.stats.total_barriers += ana.total_barriers;
            res.stats.uniform_barriers_kept += ana.uniform_barriers_kept;
            res.stats.soft_barriers_rewritten += ana.soft_barriers_rewritten;
            res.stats.instrumented_loop_backedges += ana.instrumented_loop_backedges;
        }
    }

    auto t2 = std::chrono::steady_clock::now();

    std::ostringstream out;
    bool injected_const_sym = false;
    bool injected_mod_bar_sym = false;
    bool injected_mod_wbar_sym = false;
    const bool need_global_ctx_sym = (cfg.abi_mode == CtxAbiMode::ConstSymbol);
    int cur_line = 0;
    const int nlines = static_cast<int>(mod.lines.size());

    auto inject_module_decls = [&]() {
        if (!injected_const_sym && need_global_ctx_sym) {
            out << ".visible .global .align 8 .u64 __kg_ctx_global;\n";
            injected_const_sym = true;
        }
        if (!injected_mod_bar_sym && module_needs_shared_bar_state) {
            out << ".shared .align 8 .u32 __kg_mod_bar_state[4];\n";
            out << ".shared .align 8 .u32 __kg_mod_bar_lanes[64];\n";
            injected_mod_bar_sym = true;
        }
        if (!injected_mod_wbar_sym && module_needs_shared_wbar_state) {
            out << ".shared .align 8 .u32 __kg_mod_wbar_mask[1024];\n";
            out << ".shared .align 8 .u32 __kg_mod_wbar_done[36];\n";
            injected_mod_wbar_sym = true;
        }
    };

    auto maybe_inject_const_global = [&](const std::string& line) {
        if ((!injected_const_sym && need_global_ctx_sym) ||
            (!injected_mod_bar_sym && module_needs_shared_bar_state) ||
            (!injected_mod_wbar_sym && module_needs_shared_wbar_state)) {
            std::string cl = trim_ws(line);
            if (cl.rfind(".address_size", 0) == 0) {
                inject_module_decls();
            }
        }
    };

    for (size_t fi = 0; fi < mod.functions.size(); ++fi) {
        const auto& fn = mod.functions[fi];
        const auto& ana = analyses[fi];
        const auto& cset = *canon_sets[fi];
        bool calls_inst_func = false;
        bool calls_bar_func = false;
        bool calls_wbar_func = false;
        bool calls_async_abort_func = false;
        for (const auto& st : fn.stmts) {
            if (st.kind == PtxStmtKind::Instruction && st.is_call) {
                if (instrumented_funcs.count(st.call_target)) calls_inst_func = true;
                if (func_has_barrier.count(st.call_target)) calls_bar_func = true;
                if (func_has_wbar.count(st.call_target)) calls_wbar_func = true;
                if (func_has_async_abort.count(st.call_target)) calls_async_abort_func = true;
            }
        }
        int my_loc_slots = 0;
        if (!fn.is_entry) {
            auto lsit = func_caller_local_slots.find(fn.name);
            if (lsit != func_caller_local_slots.end()) my_loc_slots = lsit->second;
        }

        while (cur_line < fn.header_start_line && cur_line < nlines) {
            out << mod.lines[cur_line] << "\n";
            maybe_inject_const_global(mod.lines[cur_line]);
            ++cur_line;
        }
        inject_module_decls();

        if (!fn.is_entry) {
            if (!instrumented_funcs.count(fn.name)) {
                for (int ln = fn.header_start_line; ln <= fn.body_close_line && ln < nlines; ++ln) {
                    out << mod.lines[ln] << "\n";
                }
            } else {
                out << emit_one_function(static_cast<int>(fi), fn.name, mod, fn, ana, cset, cfg,
                                         /*force_checked_mode=*/true,
                                         /*inline_slow_fallback=*/false,
                                         calls_inst_func, calls_bar_func, calls_wbar_func, calls_async_abort_func,
                                         module_needs_shared_bar_state, module_needs_shared_wbar_state,
                                         fn_static_smem_bytes[fi], my_loc_slots, func_caller_local_slots,
                                         instrumented_funcs, func_uses_reg_params);
            }
            cur_line = fn.body_close_line + 1;
            continue;
        }

        // Fail-Closed: SingleFastOnly MUST keep dual-entry metadata (checked_name / watchdog_name)
        // whenever preconditions exist, even if a caller omitted `enable_dual_entry_dispatch = true`.
        const bool effective_dual =
            cfg.enable_dual_entry_dispatch || (cfg.entry_emit_mode == EntryEmitMode::SingleFastOnly);
        bool use_dual = effective_dual && !cfg.clamping_only_sfi && !cset.checks.empty();
        std::string checked_name;
        std::string watchdog_name;
        bool fast_uses_ctx = true;

        bool has_loop_precond = false;
        for (const auto& ck : cset.checks) {
            if (ck.kind == CanonicalCheckKind::LoopFinite) {
                has_loop_precond = true;
                break;
            }
        }
        const bool sace_saved_mem =
            (ana.eliminated_static_affine + ana.eliminated_static_shared +
             ana.eliminated_static_local + ana.eliminated_coalesced) > 0;
        const bool emit_wd_clone = use_dual && has_loop_precond && sace_saved_mem &&
                                   cfg.inject_soft_preemption && fn.stmts.size() <= 6000;

        if (cfg.entry_emit_mode == EntryEmitMode::SingleFastOnly) {
            // Stage-1 Lazy Single-Entry Compilation: emit ONLY the lean Fast entry (1x PTX size!),
            // while keeping checked_name / watchdog_name in RewrittenEntryPlan so LaunchPlanner
            // triggers on-demand fallback compilation only on precondition misses!
            if (use_dual) {
                checked_name = fn.name + "__kg_checked";
                if (emit_wd_clone) watchdog_name = fn.name + "__kg_wd";
            }
            out << emit_one_function(static_cast<int>(fi), fn.name, mod, fn, ana, cset, cfg,
                                     /*force_checked_mode=*/false,
                                     /*inline_slow_fallback=*/false,
                                     calls_inst_func, calls_bar_func, calls_wbar_func, calls_async_abort_func,
                                     module_needs_shared_bar_state, module_needs_shared_wbar_state,
                                     fn_static_smem_bytes[fi], 0, func_caller_local_slots,
                                     instrumented_funcs, func_uses_reg_params, &fast_uses_ctx,
                                     /*force_watchdog_only=*/false);
        } else if (cfg.entry_emit_mode == EntryEmitMode::SingleWatchdogOnly) {
            out << emit_one_function(static_cast<int>(fi), fn.name, mod, fn, ana, cset, cfg,
                                     /*force_checked_mode=*/false,
                                     /*inline_slow_fallback=*/false,
                                     calls_inst_func, calls_bar_func, calls_wbar_func, calls_async_abort_func,
                                     module_needs_shared_bar_state, module_needs_shared_wbar_state,
                                     fn_static_smem_bytes[fi], 0, func_caller_local_slots,
                                     instrumented_funcs, func_uses_reg_params, &fast_uses_ctx,
                                     /*force_watchdog_only=*/true);
        } else if (cfg.entry_emit_mode == EntryEmitMode::SingleCheckedOnly) {
            out << emit_one_function(static_cast<int>(fi), fn.name, mod, fn, ana, cset, cfg,
                                     /*force_checked_mode=*/true,
                                     /*inline_slow_fallback=*/false,
                                     calls_inst_func, calls_bar_func, calls_wbar_func, calls_async_abort_func,
                                     module_needs_shared_bar_state, module_needs_shared_wbar_state,
                                     fn_static_smem_bytes[fi], 0, func_caller_local_slots,
                                     instrumented_funcs, func_uses_reg_params, &fast_uses_ctx,
                                     /*force_watchdog_only=*/false);
        } else if (use_dual) {
            checked_name = fn.name + "__kg_checked";
            out << emit_one_function(static_cast<int>(fi), fn.name, mod, fn, ana, cset, cfg,
                                     /*force_checked_mode=*/false,
                                     /*inline_slow_fallback=*/false,
                                     calls_inst_func, calls_bar_func, calls_wbar_func, calls_async_abort_func,
                                     module_needs_shared_bar_state, module_needs_shared_wbar_state,
                                     fn_static_smem_bytes[fi], 0, func_caller_local_slots,
                                     instrumented_funcs, func_uses_reg_params, &fast_uses_ctx,
                                     /*force_watchdog_only=*/false);
            if (emit_wd_clone) {
                watchdog_name = fn.name + "__kg_wd";
                out << "\n";
                out << emit_one_function(static_cast<int>(fi), watchdog_name, mod, fn, ana, cset, cfg,
                                         /*force_checked_mode=*/false,
                                         /*inline_slow_fallback=*/false,
                                         calls_inst_func, calls_bar_func, calls_wbar_func, calls_async_abort_func,
                                         module_needs_shared_bar_state, module_needs_shared_wbar_state,
                                         fn_static_smem_bytes[fi], 0, func_caller_local_slots,
                                         instrumented_funcs, func_uses_reg_params, nullptr,
                                         /*force_watchdog_only=*/true);
            }
            out << "\n";
            out << emit_one_function(static_cast<int>(fi), checked_name, mod, fn, ana, cset, cfg,
                                     /*force_checked_mode=*/true,
                                     /*inline_slow_fallback=*/false,
                                     calls_inst_func, calls_bar_func, calls_wbar_func, calls_async_abort_func,
                                     module_needs_shared_bar_state, module_needs_shared_wbar_state,
                                     fn_static_smem_bytes[fi], 0, func_caller_local_slots,
                                     instrumented_funcs, func_uses_reg_params);
        } else {
            bool inline_fb = !cfg.clamping_only_sfi && !cset.checks.empty() && fn.stmts.size() <= 12000;
            out << emit_one_function(static_cast<int>(fi), fn.name, mod, fn, ana, cset, cfg,
                                     /*force_checked_mode=*/!inline_fb && !cset.checks.empty(),
                                     /*inline_slow_fallback=*/inline_fb,
                                     calls_inst_func, calls_bar_func, calls_wbar_func, calls_async_abort_func,
                                     module_needs_shared_bar_state, module_needs_shared_wbar_state,
                                     fn_static_smem_bytes[fi], 0, func_caller_local_slots,
                                     instrumented_funcs, func_uses_reg_params, &fast_uses_ctx);
        }

        res.entry_plans.emplace(
            fn.name,
            RewrittenEntryPlan(fn.name, checked_name, lower_param_abi_descs(fn),
                               canon_sets[fi], fast_uses_ctx, watchdog_name,
                               fn_static_smem_bytes[fi]));
        cur_line = fn.body_close_line + 1;
    }

    while (cur_line < nlines) {
        out << mod.lines[cur_line] << "\n";
        maybe_inject_const_global(mod.lines[cur_line]);
        ++cur_line;
    }

    res.rewritten_ptx = out.str();
    if (cfg.max_rewritten_bytes > 0 && res.rewritten_ptx.size() > cfg.max_rewritten_bytes) {
        res.rewritten_ptx.clear();
        res.success = false;
        res.error_msg = "KernelGuard PTX Admission Gate: rewritten PTX bytes (" +
                        std::to_string(out.str().size()) + ") exceed limit (" +
                        std::to_string(cfg.max_rewritten_bytes) + ")";
        return res;
    }

    auto t3 = std::chrono::steady_clock::now();
    res.stats.parse_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    res.stats.analysis_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
    res.stats.rewrite_ms = std::chrono::duration<double, std::milli>(t3 - t2).count();
    res.stats.total_ms = std::chrono::duration<double, std::milli>(t3 - t0).count();
    res.success = true;
    return res;
}

} // namespace kernelguard
