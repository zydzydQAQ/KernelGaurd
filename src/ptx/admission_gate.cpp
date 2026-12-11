#include "codegen_internal.hpp"

#include <algorithm>
#include <cctype>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace kernelguard {

namespace {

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

bool is_disallowed_heap_or_cdp(const std::string& sym) {
    return sym == "malloc" || sym == "free" || sym == "__nv_malloc" || sym == "__nv_free" ||
           sym == "_Znwm" || sym == "_Znam" || sym == "_ZdlPv" || sym == "_ZdaPv" ||
           sym.rfind("cudaLaunchDevice", 0) == 0 || sym.rfind("cudaGetParameterBuffer", 0) == 0;
}

uint32_t accum_smem_decls(uint32_t cur, const std::vector<PtxSharedDecl>& decls) {
    for (const auto& d : decls) {
        if (!d.is_extern && d.byte_size > 0) {
            const uint32_t al = std::max<uint32_t>(1u, d.align);
            cur = (cur + al - 1u) & ~(al - 1u);
            cur += static_cast<uint32_t>(d.byte_size);
        }
    }
    return cur;
}

} // namespace

bool check_source_admission(const std::string& ptx_source,
                            const RewriteConfig& cfg,
                            std::string& out_error) {
    if (cfg.max_source_bytes > 0 && ptx_source.size() > cfg.max_source_bytes) {
        out_error = "KernelGuard PTX Admission Gate: source bytes (" +
                    std::to_string(ptx_source.size()) + ") exceed limit (" +
                    std::to_string(cfg.max_source_bytes) + ")";
        return false;
    }

    // Admission Gate: strictly reject any reserved KernelGuard namespace identifiers in user PTX
    std::string bad_tok;
    if (find_reserved_namespace_token(ptx_source, bad_tok)) {
        out_error = "KernelGuard PTX Admission Gate: reserved KernelGuard namespace identifier '" +
                    bad_tok + "' is forbidden in user PTX";
        return false;
    }
    return true;
}

bool run_module_admission_gate(const PtxModule& mod,
                               const RewriteConfig& cfg,
                               ModuleCallGraphInfo& out_cg,
                               std::string& out_error) {
    if (mod.has_parse_error) {
        out_error = "KernelGuard PTX Admission Gate: PTX parse error: " + mod.parse_error_msg;
        return false;
    }

    if (cfg.max_virtual_regs > 0 && mod.total_virtual_regs > cfg.max_virtual_regs) {
        out_error = "KernelGuard PTX Admission Gate: virtual registers (" +
                    std::to_string(mod.total_virtual_regs) + ") exceed limit (" +
                    std::to_string(cfg.max_virtual_regs) + ")";
        return false;
    }

    for (const auto& gd : mod.module_global_decls) {
        if (gd.is_extern) {
            out_error = "KernelGuard PTX Admission Gate: .extern .global symbol '" + gd.name + "' is unsupported";
            return false;
        }
        if (gd.byte_size == 0) {
            out_error = "KernelGuard PTX Admission Gate: unsized .global symbol '" + gd.name + "' is unsupported";
            return false;
        }
    }

    for (const auto& cd : mod.module_const_decls) {
        if (cd.is_extern) {
            out_error = "KernelGuard PTX Admission Gate: .extern .const symbol '" + cd.name + "' is unsupported";
            return false;
        }
        if (cd.byte_size == 0) {
            out_error = "KernelGuard PTX Admission Gate: unsized .const symbol '" + cd.name + "' is unsupported";
            return false;
        }
    }

    for (const auto& fn : mod.functions) {
        if (!fn.is_entry) out_cg.defined_funcs.insert(fn.name);
    }

    for (const auto& ef : mod.extern_funcs) {
        if (is_disallowed_heap_or_cdp(ef)) {
            out_error = "KernelGuard PTX Admission Gate: unmanaged device heap or CDP '" + ef + "' is unsupported";
            return false;
        }
    }

    // Build .func call graph and Fail-Closed reject direct or mutual recursion!
    for (const auto& fn : mod.functions) {
        if (fn.is_entry) continue;
        auto& adj = out_cg.func_call_adj[fn.name];
        for (const auto& st : fn.stmts) {
            if (st.kind == PtxStmtKind::Instruction && st.is_call && !st.is_indirect_call &&
                out_cg.defined_funcs.count(st.call_target)) {
                adj.push_back(st.call_target);
            }
        }
    }
    {
        std::unordered_map<std::string, int> color; // 0=unvisited, 1=visiting, 2=done
        std::string cycle_sym;
        auto dfs_cycle = [&](auto& self, const std::string& u) -> bool {
            color[u] = 1;
            auto it = out_cg.func_call_adj.find(u);
            if (it != out_cg.func_call_adj.end()) {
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
                    out_error = "KernelGuard PTX Admission Gate: recursive .func call cycle involving '" +
                                cycle_sym + "' is unsupported";
                    return false;
                }
            }
        }
    }

    std::unordered_map<std::string, size_t> fn_name_to_idx;
    for (size_t fi = 0; fi < mod.functions.size(); ++fi) {
        fn_name_to_idx[mod.functions[fi].name] = fi;
    }

    const uint32_t mod_static_smem = accum_smem_decls(0u, mod.module_shared_decls);
    out_cg.fn_static_smem_bytes.assign(mod.functions.size(), mod_static_smem);
    for (size_t fi = 0; fi < mod.functions.size(); ++fi) {
        const auto& fn = mod.functions[fi];
        uint32_t tot = accum_smem_decls(mod_static_smem, fn.local_shared_decls);
        if (fn.is_entry) {
            // W1.4a: accumulate static .shared of ONLY transitively called .func callees of THIS .entry!
            std::unordered_set<std::string> vis_callees;
            std::vector<std::string> stk;
            for (const auto& st : fn.stmts) {
                if (st.kind == PtxStmtKind::Instruction && st.is_call && !st.is_indirect_call &&
                    out_cg.defined_funcs.count(st.call_target) && vis_callees.insert(st.call_target).second) {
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
                auto adj_it = out_cg.func_call_adj.find(cur_f);
                if (adj_it != out_cg.func_call_adj.end()) {
                    for (const auto& nxt : adj_it->second) {
                        if (vis_callees.insert(nxt).second) stk.push_back(nxt);
                    }
                }
            }
        }
        out_cg.fn_static_smem_bytes[fi] = tot;
    }

    for (const auto& fn : mod.functions) {
        if (!fn.is_entry) {
            out_cg.func_uses_reg_params[fn.name] = (!fn.params.empty() && fn.params[0].is_reg_param);
        }
        if (fn.has_unresolved_indirect_branch) {
            out_error = "KernelGuard PTX Admission Gate: unresolved indirect branch in '" + fn.name + "' is unsupported";
            return false;
        }
        for (const auto& st : fn.stmts) {
            if (st.kind == PtxStmtKind::Instruction && st.is_unsupported_unsafe_op) {
                out_error = "KernelGuard PTX Admission Gate: " + st.unsafe_op_reason + " in '" + fn.name + "'";
                return false;
            }
            if (st.kind == PtxStmtKind::Instruction && !cfg.analysis.allow_unverified_sm90_wgmma &&
                (st.base_opcode == "wgmma" || st.mem.is_wgmma)) {
                out_error = "KernelGuard PTX Admission Gate: Hopper sm_90a '" + st.full_opcode +
                            "' is fail-closed pending H100 silicon validation in '" + fn.name + "'";
                return false;
            }
            if (!fn.is_entry && st.kind == PtxStmtKind::Instruction &&
                st.is_cta_barrier && st.is_partial_cta_barrier) {
                out_error = "KernelGuard PTX Admission Gate: partial-CTA barrier inside .func '" + fn.name + "' is unsupported";
                return false;
            }
            if (st.kind == PtxStmtKind::Instruction && st.is_call) {
                if (st.is_indirect_call) {
                    out_error = "KernelGuard PTX Admission Gate: indirect register call '" + st.call_target +
                                "' in '" + fn.name + "' is unsupported";
                    return false;
                }
                if (!st.call_target.empty() &&
                    !out_cg.defined_funcs.count(st.call_target) &&
                    !(cfg.allow_vprintf && st.call_target == "vprintf") &&
                    st.call_target != "__assertfail") {
                    out_error = "KernelGuard PTX Admission Gate: unresolved external .func call '" +
                                st.call_target + "' is unsupported";
                    return false;
                }
            }
        }
    }
    return true;
}

void propagate_interprocedural_func_effects(const PtxModule& mod,
                                            const std::vector<FunctionAnalysisResult>& analyses,
                                            const RewriteConfig& cfg,
                                            ModuleCallGraphInfo& cg) {
    for (size_t fi = 0; fi < mod.functions.size(); ++fi) {
        const auto& fn = mod.functions[fi];
        const auto& ana = analyses[fi];
        if (fn.is_entry) continue;

        if (ana.has_unsafe_device_ops()) cg.instrumented_funcs.insert(fn.name);
        if (ana.total_barriers > 0) cg.func_has_barrier.insert(fn.name);
        if (ana.has_guarded_warp_barrier || ana.has_guarded_warp_barrier_checked) {
            cg.func_has_wbar.insert(fn.name);
        }
        if (ana.has_guarded_warp_collective || ana.has_guarded_warp_collective_checked) {
            cg.func_has_its_wcoll.insert(fn.name);
        }
        if (ana.total_barriers > 0 || !ana.loops.empty() || ana.has_assert_or_trap ||
            ana.has_guarded_warp_barrier || ana.has_guarded_warp_barrier_checked ||
            ana.has_guarded_warp_collective || ana.has_guarded_warp_collective_checked) {
            cg.func_has_async_abort.insert(fn.name);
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
                cg.func_needs_caller_locals.insert(fn.name);
                break;
            }
        }
    }

    // Transitive call-graph propagation for .func needing %kg_ctx, barriers, wbar, caller locals, or async aborts
    bool prop_changed = true;
    while (prop_changed) {
        prop_changed = false;
        for (const auto& fn : mod.functions) {
            if (fn.is_entry) continue;
            for (const auto& st : fn.stmts) {
                if (st.kind != PtxStmtKind::Instruction || !st.is_call) continue;
                if (cg.instrumented_funcs.count(st.call_target) && !cg.instrumented_funcs.count(fn.name)) {
                    cg.instrumented_funcs.insert(fn.name);
                    prop_changed = true;
                }
                if (cg.func_has_barrier.count(st.call_target) && !cg.func_has_barrier.count(fn.name)) {
                    cg.func_has_barrier.insert(fn.name);
                    prop_changed = true;
                }
                if (cg.func_has_wbar.count(st.call_target) && !cg.func_has_wbar.count(fn.name)) {
                    cg.func_has_wbar.insert(fn.name);
                    prop_changed = true;
                }
                if (cg.func_has_its_wcoll.count(st.call_target) && !cg.func_has_its_wcoll.count(fn.name)) {
                    cg.func_has_its_wcoll.insert(fn.name);
                    prop_changed = true;
                }
                if (cg.func_has_async_abort.count(st.call_target) && !cg.func_has_async_abort.count(fn.name)) {
                    cg.func_has_async_abort.insert(fn.name);
                    prop_changed = true;
                }
                if (cg.func_needs_caller_locals.count(st.call_target) && !cg.func_needs_caller_locals.count(fn.name)) {
                    cg.func_needs_caller_locals.insert(fn.name);
                    prop_changed = true;
                }
            }
        }
    }

    // W1.4b: Top-down DAG propagation of caller .local slot count (0..KG_MAX_CALLER_LOCAL_SLOTS)
    if (cfg.analysis.enable_local_checks && !cg.func_needs_caller_locals.empty()) {
        bool loc_changed = true;
        while (loc_changed) {
            loc_changed = false;
            for (const auto& fn : mod.functions) {
                int own_loc = 0;
                for (const auto& ld : fn.local_decls) {
                    if (ld.byte_size > 0) ++own_loc;
                }
                int incoming = fn.is_entry ? 0 : cg.func_caller_local_slots[fn.name];
                int avail = std::min(KG_MAX_CALLER_LOCAL_SLOTS, own_loc + incoming);
                if (avail <= 0) continue;
                for (const auto& st : fn.stmts) {
                    if (st.kind != PtxStmtKind::Instruction || !st.is_call) continue;
                    if (!cg.func_needs_caller_locals.count(st.call_target)) continue;
                    int& cur_s = cg.func_caller_local_slots[st.call_target];
                    if (avail > cur_s) {
                        cur_s = avail;
                        loc_changed = true;
                    }
                }
            }
        }
    }

    cg.module_needs_shared_bar_state =
        !cfg.clamping_only_sfi && cfg.inject_barrier_guards && !cg.func_has_barrier.empty();
    cg.module_needs_shared_wbar_state =
        !cfg.clamping_only_sfi && cfg.inject_barrier_guards && !cg.func_has_wbar.empty();
    uint32_t max_entry_smem = 0u;
    for (size_t fi = 0; fi < mod.functions.size() && fi < cg.fn_static_smem_bytes.size(); ++fi) {
        if (mod.functions[fi].is_entry && cg.fn_static_smem_bytes[fi] > max_entry_smem) {
            max_entry_smem = cg.fn_static_smem_bytes[fi];
        }
    }
    const int mod_sm = parse_sm_version(mod.target_arch);
    cg.module_needs_shared_its_state =
        !cfg.clamping_only_sfi && cfg.inject_barrier_guards &&
        (mod_sm == 0 || mod_sm >= 70) &&
        (max_entry_smem + 528u <= 49152u) &&
        !cg.func_has_its_wcoll.empty();
}

void demote_caller_barriers_for_async_callees(const PtxModule& mod,
                                              const ModuleCallGraphInfo& cg,
                                              std::vector<FunctionAnalysisResult>& analyses) {
    for (size_t fi = 0; fi < mod.functions.size(); ++fi) {
        const auto& fn = mod.functions[fi];
        auto& ana = analyses[fi];
        if (!fn.is_entry) continue;
        bool calls_async = false;
        for (const auto& st : fn.stmts) {
            if (st.kind == PtxStmtKind::Instruction && st.is_call &&
                (cg.func_has_barrier.count(st.call_target) || cg.func_has_async_abort.count(st.call_target))) {
                calls_async = true;
                break;
            }
        }
        if (!calls_async) continue;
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
}

} // namespace kernelguard
