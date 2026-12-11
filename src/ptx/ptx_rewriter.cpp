#include "kernelguard/ptx_rewriter.hpp"
#include "codegen_internal.hpp"

#include <algorithm>
#include <chrono>
#include <memory>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace kernelguard {

namespace {

void emit_function_body(EmitContext& ctx) {
    init_emit_context_derived_state(ctx);
    ctx.bdepth = 0;

    for (const auto& st : ctx.fn.stmts) {
        if (st.kind == PtxStmtKind::BlockOpen) {
            flush_bb_fault(ctx);
            ++ctx.bdepth;
            ctx.body << st.raw_line << "\n";
            continue;
        }
        if (st.kind == PtxStmtKind::BlockClose) {
            flush_bb_fault(ctx);
            --ctx.bdepth;
            ctx.body << st.raw_line << "\n";
            continue;
        }

        if (ctx.bdepth == 0 && st.kind == PtxStmtKind::Directive && st.is_hoistable_decl) {
            continue;
        }

        if (st.kind != PtxStmtKind::Instruction) {
            if (st.kind == PtxStmtKind::Label) flush_bb_fault(ctx);
            ctx.body << format_stmt_with_label_suffix(st, ctx.fn_labels, ctx.label_suffix) << "\n";
            continue;
        }

        // Flush any coalesced BB fault before any CFG boundary, call, barrier, warp collective, exit, trap, or watchdog!
        if (st.is_branch || st.is_brx_idx || st.is_ret_or_exit || st.is_call ||
            st.is_barrier || st.is_cta_barrier || st.is_warp_barrier || st.is_warp_collective_op ||
            st.is_trap_or_brkpt || st.is_assertfail_call ||
            ctx.latch_to_loop.count(st.id) > 0) {
            flush_bb_fault(ctx);
        }

        // 1) Loop Back-Edge Watchdog (F4) — falls through to emit the latch branch itself
        emit_loop_watchdog(ctx, st);

        // 1b) Soft Device Assert / Trap / Brkpt Rewriting (prevents sticky CUDA_ERROR_ASSERT)
        if (!ctx.cfg.clamping_only_sfi && (st.is_trap_or_brkpt || st.is_assertfail_call)) {
            emit_soft_assert_or_trap(ctx, st);
            continue;
        }

        // 1c) .func Call Rewriting (ExtraParam %kg_ctx + W1.4b caller .local valid range propagation)
        if (st.is_call && emit_func_call_rewriting(ctx, st)) {
            continue;
        }

        // 1d) Bounded-Timeout Per-Warp Soft Barrier (`bar.warp.sync mask`, W1.5a)
        const bool wbar_guard_here =
            st.is_warp_barrier && ctx.cfg.inject_barrier_guards && !ctx.cfg.clamping_only_sfi &&
            (ctx.ana.warp_barrier_needs_guard.count(st.id) > 0 ||
             (ctx.enable_checked_warp_guards && ctx.ana.warp_barrier_needs_guard_checked.count(st.id) > 0));
        if (wbar_guard_here) {
            emit_soft_warp_barrier(ctx, st);
            continue;
        }

        // 1e) Dynamic Warp-Collective Convergence Guard (W1.5b: shfl/vote/match/redux/elect/mma/wmma/movmatrix)
        const bool wcoll_guard_here =
            st.is_warp_collective_op && ctx.cfg.inject_barrier_guards && !ctx.cfg.clamping_only_sfi &&
            (ctx.ana.warp_collective_needs_guard.count(st.id) > 0 ||
             (ctx.enable_checked_warp_guards && ctx.ana.warp_collective_needs_guard_checked.count(st.id) > 0));
        if (wcoll_guard_here && st.mem.kind == PtxMemKind::None) {
            emit_warp_collective_guard(ctx, st);
            continue;
        }

        // 2) CTA & Partial-CTA Barrier Rewriting (F5, including idempotent partial-CTA `bar.sync`/`bar.arrive`)
        if (st.is_cta_barrier && ctx.cfg.inject_barrier_guards && !ctx.cfg.clamping_only_sfi) {
            auto bit = ctx.ana.barrier_plans.find(st.id);
            const bool force_demote =
                ctx.force_demote_all_bars ||
                (ctx.force_dynamic_for_sace && !ctx.latch_to_loop.empty() && ctx.wd_bar_id < 0);
            if (bit != ctx.ana.barrier_plans.end() && (!bit->second.is_cta_uniform || force_demote)) {
                emit_soft_cta_barrier(ctx, st, bit->second);
                continue;
            }
        }

        // 3) Memory Instructions (or fallback emission for non-memory instructions)
        emit_memory_instruction(ctx, st, wcoll_guard_here);
    }

    flush_bb_fault(ctx);
}

std::string emit_one_function(const EmitFunctionRequest& req, bool* out_used_ctx = nullptr) {
    const auto& mod = req.mod;
    const auto& fn = req.fn;
    const auto& ana = req.ana;
    const auto& canon_preconds = req.canon_preconds;
    const auto& cfg = req.cfg;
    const auto& cg = req.cg;

    std::ostringstream out;

    std::string hdr = fn.pre_param_header;
    if (req.emitted_name != fn.name) {
        size_t pos = hdr.rfind(fn.name);
        if (pos != std::string::npos) {
            hdr.replace(pos, fn.name.size(), req.emitted_name);
        }
    }
    out << hdr << "\n";
    const bool is_inst_func = !fn.is_entry && cg.instrumented_funcs.count(fn.name) > 0;
    const bool is_inst_func_extra = is_inst_func && (cfg.abi_mode == CtxAbiMode::ExtraParam);
    bool fn_reg_abi = false;
    if (!fn.is_entry) {
        auto rit = cg.func_uses_reg_params.find(fn.name);
        if (rit != cg.func_uses_reg_params.end()) fn_reg_abi = rit->second;
    }
    const bool append_extra_ctx = (fn.is_entry && (cfg.abi_mode == CtxAbiMode::ExtraParam)) || is_inst_func_extra;
    const int n_extra_loc_params = (!fn.is_entry && req.my_caller_local_slots > 0) ? (req.my_caller_local_slots * 2) : 0;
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
    if (!fn.is_entry && req.my_caller_local_slots > 0) {
        for (int s = 0; s < req.my_caller_local_slots; ++s) {
            const bool is_last = (s + 1 == req.my_caller_local_slots);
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

    const bool has_inline_slow = req.inline_slow_fallback && !canon_preconds.checks.empty();
    // ADR-0005 O5: kernel-tuned on-demand direct-bounds thresholds removed; every prologue pointer is hoisted.
    const std::unordered_set<int> prologue_hoist_set =
        (req.force_checked_mode || cfg.clamping_only_sfi) ? ana.used_ptr_params : ana.fast_path_ptr_params;

    auto hoist_plans = compute_param_hoist_plans(
        fn, ana, cfg,
        /*include_fast_body=*/!req.force_checked_mode,
        /*include_slow_body=*/req.force_checked_mode || has_inline_slow);

    std::vector<int> prologue_ptrs(prologue_hoist_set.begin(), prologue_hoist_set.end());
    std::sort(prologue_ptrs.begin(), prologue_ptrs.end());

    std::unordered_set<int> all_decl_ptrs = prologue_hoist_set;
    std::vector<int> slow_only_ptrs;
    if (has_inline_slow) {
        for (int p : ana.used_ptr_params) {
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
            if (req.force_checked_mode || req.force_watchdog_only || !lp.has_host_finite_precond) {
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
        !fn.is_entry && cg.module_needs_shared_bar_state && (ana.total_barriers > 0 || req.calls_bar_func);
    const bool entry_uses_mod_bar =
        fn.is_entry && cg.module_needs_shared_bar_state && req.calls_bar_func;
    const bool use_mod_bar_state = func_uses_mod_bar || entry_uses_mod_bar;

    const bool check_wbar_in_main =
        req.force_checked_mode || (req.force_watchdog_only && has_loops && !ana.all_loops_cta_uniform_wd);
    const bool func_uses_mod_wbar =
        !fn.is_entry && cg.module_needs_shared_wbar_state &&
        (ana.has_guarded_warp_barrier || ana.has_guarded_warp_barrier_checked || req.calls_wbar_func);
    const bool entry_uses_mod_wbar =
        fn.is_entry && cg.module_needs_shared_wbar_state && req.calls_wbar_func;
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

    const int mod_target_sm = parse_sm_version(mod.target_arch);
    const bool its_smem_ok =
        (mod_target_sm == 0 || mod_target_sm >= 70) &&
        (req.fn_static_smem_bytes + 528u <= 49152u);
    const bool func_uses_mod_its =
        !fn.is_entry && cg.module_needs_shared_its_state &&
        (ana.has_guarded_warp_collective || ana.has_guarded_warp_collective_checked || req.calls_its_wcoll_func);
    const bool entry_uses_mod_its =
        fn.is_entry && cg.module_needs_shared_its_state && req.calls_its_wcoll_func;
    const bool use_mod_its_state = func_uses_mod_its || entry_uses_mod_its;
    const bool has_its_wcoll = !cfg.clamping_only_sfi && cfg.inject_barrier_guards && its_smem_ok &&
                               ((need_warp_coll_guard && fn.is_entry) || use_mod_its_state);
    const bool slow_has_its_wcoll = has_inline_slow && !cfg.clamping_only_sfi && cfg.inject_barrier_guards &&
                                    its_smem_ok &&
                                    ((slow_needs_warp_coll_guard && fn.is_entry) || use_mod_its_state);
    const bool declare_its_state = has_its_wcoll || slow_has_its_wcoll;

    const bool checked_has_async_warp =
        (has_loops && !ana.all_loops_cta_uniform_wd) ||
        ana.has_guarded_warp_barrier || ana.has_guarded_warp_collective || ana.has_assert_or_trap ||
        (check_wbar_in_main && (ana.has_guarded_warp_barrier_checked || ana.has_guarded_warp_collective_checked));
    const bool demote_checked_bars = (req.force_checked_mode || req.force_watchdog_only) && checked_has_async_warp &&
                                     cfg.inject_barrier_guards && !cfg.clamping_only_sfi && (ana.total_barriers > 0);
    const bool force_demote_all_bars = !cfg.clamping_only_sfi && cfg.inject_barrier_guards &&
                                       (demote_checked_bars || req.calls_bar_func || req.calls_async_abort_func || !fn.is_entry);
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

    const bool need_watchdog = !cfg.clamping_only_sfi && (has_loops || has_soft_barriers || has_soft_wbar || has_its_wcoll);
    const bool need_wall_timeout = !cfg.clamping_only_sfi &&
        (need_watchdog || (has_loop_precond && (req.force_checked_mode || req.force_watchdog_only)));
    const bool has_any_dynamic_mem = req.force_checked_mode || (ana.dynamic_fast_checks > 0) || (ana.dynamic_scan_checks > 0);
    const bool need_warp_bar_guard = has_soft_wbar;
    const bool need_entry_abort_drain =
        !cfg.clamping_only_sfi &&
        (need_watchdog || need_wall_timeout || has_soft_barriers || ana.has_assert_or_trap ||
         need_warp_bar_guard || need_warp_coll_guard || has_its_wcoll || req.calls_instrumented_func);
    const bool slow_needs_wd_init =
        has_inline_slow &&
        ((!need_watchdog && cfg.inject_soft_preemption && !cfg.clamping_only_sfi && !ana.loops.empty()) ||
         (!has_soft_barriers && slow_demote_bars) ||
         (!has_soft_wbar && slow_has_soft_wbar) ||
         (!has_its_wcoll && slow_has_its_wcoll));
    const bool need_uabort_state =
        !cfg.clamping_only_sfi &&
        ((need_entry_abort_drain && eff_uniform_bars_kept > 0) ||
         (slow_needs_wd_init && slow_eff_uniform_bars > 0));
    const bool need_ctx = is_inst_func || req.calls_instrumented_func || is_inst_func_extra ||
                          (!cfg.clamping_only_sfi && ana.has_assert_or_trap) ||
                          need_warp_bar_guard || need_warp_coll_guard || has_its_wcoll ||
                          slow_has_soft_wbar || slow_needs_warp_coll_guard || slow_has_its_wcoll ||
                          has_any_dynamic_mem || need_wall_timeout || has_inline_slow;
    if (out_used_ctx != nullptr) {
        *out_used_ctx = need_ctx;
    }

    std::unordered_set<int> reserved_bars;
    const int uabort_bar_id = need_uabort_state ? pick_free_barrier_id(fn, reserved_bars) : -1;
    const int soft_bar_init_id =
        ((has_soft_barriers || has_soft_wbar || has_its_wcoll) && fn.is_entry) ? pick_free_barrier_id(fn, reserved_bars) : -1;
    const int slow_bar_init_id =
        (((!has_soft_barriers && slow_demote_bars) || (!has_soft_wbar && slow_has_soft_wbar) ||
          (!has_its_wcoll && slow_has_its_wcoll)) && fn.is_entry)
            ? pick_free_barrier_id(fn, reserved_bars)
            : -1;
    const int main_wd_bar_id =
        (has_loops && !has_soft_barriers && !has_soft_wbar &&
         !need_warp_coll_guard && !ana.has_assert_or_trap && !req.calls_async_abort_func &&
         eff_uniform_bars_kept > 0 && uabort_bar_id >= 0 &&
         ((req.force_checked_mode || req.force_watchdog_only) ? ana.all_loops_cta_uniform_wd : ana.all_active_wd_loops_cta_uniform))
            ? pick_free_barrier_id(fn, reserved_bars)
            : -1;
    const int slow_wd_bar_id =
        (has_inline_slow && cfg.inject_soft_preemption && !cfg.clamping_only_sfi && uabort_bar_id >= 0 &&
         !ana.loops.empty() && !slow_has_soft_barriers && !slow_has_soft_wbar &&
         !slow_needs_warp_coll_guard && !ana.has_assert_or_trap && !req.calls_async_abort_func &&
         slow_eff_uniform_bars > 0 && ana.all_loops_cta_uniform_wd)
            ? (main_wd_bar_id >= 0 ? main_wd_bar_id : pick_free_barrier_id(fn, reserved_bars))
            : -1;

    const std::string fid_str = std::to_string(req.fid);
    const std::string sym_sfx = req.force_checked_mode ? "_s" : (req.force_watchdog_only ? "_w" : "");
    const std::string bar_state = use_mod_bar_state
        ? std::string("__kg_mod_bar_state")
        : ("__kg_bar_state_" + fid_str + sym_sfx);
    const std::string bar_lanes = use_mod_bar_state
        ? std::string("__kg_mod_bar_lanes")
        : ("__kg_bar_lanes_" + fid_str + sym_sfx);
    const std::string pbar_state = "__kg_pbar_state_" + fid_str + sym_sfx;
    const std::string pbar_lanes = "__kg_pbar_lanes_" + fid_str + sym_sfx;
    const std::string wbar_mask = use_mod_wbar_state
        ? std::string("__kg_mod_wbar_mask")
        : ("__kg_wbar_mask_" + fid_str + sym_sfx);
    const std::string wbar_done = use_mod_wbar_state
        ? std::string("__kg_mod_wbar_done")
        : ("__kg_wbar_done_" + fid_str + sym_sfx);
    const std::string its_state = use_mod_its_state
        ? std::string("__kg_mod_its_state")
        : ("__kg_its_state_" + fid_str + sym_sfx);
    const std::string uabort_sym = "__kg_uabort_" + fid_str + sym_sfx;
    const std::string safe_exit = "$KG_F" + fid_str +
                                  (req.force_checked_mode ? "_S_EXIT" : (req.force_watchdog_only ? "_W_EXIT" : "_SAFE_EXIT"));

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
    if (cg.module_needs_shared_bar_state) {
        kg_shared_regions.push_back({"__kg_mod_bar_state", 16u});
        kg_shared_regions.push_back({"__kg_mod_bar_lanes", 256u});
    }
    if (cg.module_needs_shared_wbar_state) {
        kg_shared_regions.push_back({"__kg_mod_wbar_mask", 4096u});
        kg_shared_regions.push_back({"__kg_mod_wbar_done", 144u});
    }
    if (cg.module_needs_shared_its_state) {
        kg_shared_regions.push_back({"__kg_mod_its_state", 528u});
    }
    if (need_ctx && declare_soft_bar_state && !use_mod_bar_state) {
        kg_shared_regions.push_back({bar_state, 16u});
        kg_shared_regions.push_back({bar_lanes, 256u});
    }
    if (need_ctx && declare_soft_wbar_state && !use_mod_wbar_state) {
        kg_shared_regions.push_back({wbar_mask, 4096u});
        kg_shared_regions.push_back({wbar_done, 144u});
    }
    if (need_ctx && declare_its_state && !use_mod_its_state) {
        kg_shared_regions.push_back({its_state, 528u});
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
        if (declare_soft_bar_state || declare_soft_wbar_state || declare_its_state) {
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
        if (!fn.is_entry && req.my_caller_local_slots > 0) {
            for (int s = 0; s < req.my_caller_local_slots; ++s) {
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
        if (!req.force_checked_mode && !cfg.clamping_only_sfi) {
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
        if (declare_its_state && !use_mod_its_state) {
            out << "    .shared .align 8 .u32 " << its_state << "[132];\n";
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
        out << ctx_reload_inst;
        if (!fn.is_entry && req.my_caller_local_slots > 0) {
            for (int s = 0; s < req.my_caller_local_slots; ++s) {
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

    const bool prologue_atomic_free_fault = (fn.virtual_reg_count >= 256ULL);

    auto make_soft_bar_spec = [&](const std::string& tag, bool init_cta, bool init_wb, bool init_its, int init_bar_id) {
        SoftBarInitSpec spec{partial_bar_ids};
        spec.tag = tag;
        spec.bar_state = bar_state;
        spec.bar_lanes = bar_lanes;
        spec.pbar_state = pbar_state;
        spec.pbar_lanes = pbar_lanes;
        spec.wbar_mask = wbar_mask;
        spec.wbar_done = wbar_done;
        spec.its_state = its_state;
        spec.init_cta_bar = init_cta;
        spec.init_wbar = init_wb;
        spec.init_its_wcoll = init_its;
        spec.init_shared_mem = fn.is_entry;
        spec.init_bar_id = init_bar_id;
        return spec;
    };

    auto make_grid_drain_spec = [&](const std::string& tag, const std::string& exit_lbl,
                                    bool init_wd, bool init_wall_to,
                                    uint32_t body_uniform_bars, bool body_has_soft_bars,
                                    bool body_has_soft_wbar, bool body_has_its_wcoll) {
        GridDrainInitSpec spec{};
        spec.tag = tag;
        spec.exit_lbl = exit_lbl;
        spec.bar_state = bar_state;
        spec.wbar_done = wbar_done;
        spec.its_state = its_state;
        spec.uabort_sym = uabort_sym;
        spec.uabort_bar_id = uabort_bar_id;
        spec.clamping_only_sfi = cfg.clamping_only_sfi;
        spec.atomic_free_fault = prologue_atomic_free_fault;
        spec.init_wd = init_wd;
        spec.init_wall_to = init_wall_to;
        spec.body_uniform_bars = body_uniform_bars;
        spec.body_has_soft_bars = body_has_soft_bars;
        spec.body_has_soft_wbar = body_has_soft_wbar;
        spec.body_has_its_wcoll = body_has_its_wcoll;
        return spec;
    };

    // CRITICAL ORDERING: Initialize soft-barrier shared state (and run init bar.sync in .entry)
    // BEFORE emit_grid_drain_and_watchdog_init so NO thread can early-exit before soft_bar_init_id,
    // and abort flags are safely zeroed before any early-exit sets them!
    const std::string tag_sfx = req.force_checked_mode ? "_S" : (req.force_watchdog_only ? "_W" : "_F");
    if (has_soft_barriers || has_soft_wbar || has_its_wcoll) {
        emit_soft_bar_init(
            out, make_soft_bar_spec("$KG_F" + fid_str + tag_sfx,
                                    has_soft_barriers, has_soft_wbar, has_its_wcoll, soft_bar_init_id));
    }

    std::ostringstream body_s, slow_s, cold_s;

    if (need_ctx && need_entry_abort_drain) {
        emit_grid_drain_and_watchdog_init(
            out, make_grid_drain_spec(
                     "$KG_F" + fid_str + (req.force_checked_mode ? "_SP" : (req.force_watchdog_only ? "_WP" : "_FP")),
                     safe_exit, need_watchdog, need_wall_timeout,
                     eff_uniform_bars_kept, has_soft_barriers, has_soft_wbar, has_its_wcoll));
    }

    {
        PtrHoistEmitSpec hspec{fn, prologue_ptrs, hoist_plans};
        hspec.fid = req.fid;
        hspec.tag = req.force_checked_mode ? "CP" : (req.force_watchdog_only ? "WP" : "FP");
        hspec.ctx_reload_inst = ctx_reload_inst;
        emit_ptr_param_hoist_block(out, cold_s, hspec);
    }

    if (has_inline_slow) {
        std::string slow_lbl = "$KG_F" + fid_str + "_SLOW_BODY";
        std::string fast_go  = "$KG_F" + fid_str + "_FAST_GO";
        emit_canonical_preconditions_ptx(out, req.fid, canon_preconds, slow_lbl, fast_go);
    }

    std::unordered_set<std::string> fn_labels;
    for (const auto& st : fn.stmts) {
        if (st.kind == PtxStmtKind::Label) fn_labels.insert(st.label_name);
    }

    int site_counter = 1;
    {
        EmitContext ctx{
            body_s, cold_s, mod, fn, ana, cfg, cg,
            partial_bar_id_to_slot, kg_shared_regions,
            prologue_hoist_set, hoist_plans, fn_labels,
            site_counter};
        ctx.fid = req.fid;
        ctx.bar_state = bar_state;
        ctx.bar_lanes = bar_lanes;
        ctx.pbar_state = pbar_state;
        ctx.pbar_lanes = pbar_lanes;
        ctx.wbar_mask = wbar_mask;
        ctx.wbar_done = wbar_done;
        ctx.its_state = its_state;
        ctx.has_soft_barriers = has_soft_barriers;
        ctx.has_soft_wbar = has_soft_wbar;
        ctx.has_its_wcoll = has_its_wcoll;
        ctx.use_mod_bar_state = use_mod_bar_state;
        ctx.eff_uniform_bars_kept = eff_uniform_bars_kept;
        ctx.force_demote_all_bars = force_demote_all_bars;
        ctx.enable_checked_warp_guards = check_wbar_in_main;
        ctx.wd_bar_id = main_wd_bar_id;
        ctx.fn_static_smem_total = req.fn_static_smem_bytes;
        ctx.my_caller_local_slots = req.my_caller_local_slots;
        ctx.force_dynamic_for_sace = req.force_checked_mode;
        ctx.force_watchdog_only = req.force_watchdog_only;
        ctx.ctx_reload_inst = ctx_reload_inst;
        ctx.label_suffix = "";
        emit_function_body(ctx);
    }

    out << body_s.str();
    out << safe_exit << ":\n";
    emit_zero_return_params(out, fn, need_ctx);
    out << "    ret;\n";

    if (has_inline_slow) {
        const std::string slow_exit = "$KG_F" + fid_str + "_S_EXIT";
        out << "$KG_F" << req.fid << "_SLOW_BODY:\n";
        const bool need_slow_cta_init = (!has_soft_barriers && slow_demote_bars);
        const bool need_slow_wbar_init = (!has_soft_wbar && slow_has_soft_wbar);
        const bool need_slow_its_init = (!has_its_wcoll && slow_has_its_wcoll);
        if (need_slow_cta_init || need_slow_wbar_init || need_slow_its_init) {
            emit_soft_bar_init(
                out, make_soft_bar_spec("$KG_F" + fid_str + "_SLB",
                                        need_slow_cta_init, need_slow_wbar_init, need_slow_its_init, slow_bar_init_id));
        }
        if (slow_needs_wd_init) {
            emit_grid_drain_and_watchdog_init(
                out, make_grid_drain_spec(
                         "$KG_F" + fid_str + "_SLWP", slow_exit,
                         /*init_wd=*/true, /*init_wall_to=*/true,
                         slow_eff_uniform_bars, slow_has_soft_barriers, slow_has_soft_wbar, slow_has_its_wcoll));
        }
        {
            PtrHoistEmitSpec sl_hspec{fn, slow_only_ptrs, hoist_plans};
            sl_hspec.fid = req.fid;
            sl_hspec.tag = "SL";
            sl_hspec.ctx_reload_inst = ctx_reload_inst;
            emit_ptr_param_hoist_block(out, cold_s, sl_hspec);
        }
        {
            EmitContext sctx{
                slow_s, cold_s, mod, fn, ana, cfg, cg,
                partial_bar_id_to_slot, kg_shared_regions,
                all_decl_ptrs, hoist_plans, fn_labels,
                site_counter};
            sctx.fid = req.fid;
            sctx.bar_state = bar_state;
            sctx.bar_lanes = bar_lanes;
            sctx.pbar_state = pbar_state;
            sctx.pbar_lanes = pbar_lanes;
            sctx.wbar_mask = wbar_mask;
            sctx.wbar_done = wbar_done;
            sctx.its_state = its_state;
            sctx.has_soft_barriers = slow_has_soft_barriers;
            sctx.has_soft_wbar = slow_has_soft_wbar;
            sctx.has_its_wcoll = slow_has_its_wcoll;
            sctx.use_mod_bar_state = use_mod_bar_state;
            sctx.eff_uniform_bars_kept = slow_eff_uniform_bars;
            sctx.force_demote_all_bars = force_demote_all_bars || slow_demote_bars;
            sctx.enable_checked_warp_guards = true;
            sctx.wd_bar_id = slow_wd_bar_id;
            sctx.fn_static_smem_total = req.fn_static_smem_bytes;
            sctx.my_caller_local_slots = req.my_caller_local_slots;
            sctx.force_dynamic_for_sace = true;
            sctx.force_watchdog_only = false;
            sctx.ctx_reload_inst = ctx_reload_inst;
            sctx.label_suffix = "_KGSLOW";
            emit_function_body(sctx);
        }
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

    if (!check_source_admission(ptx_source, cfg, res.error_msg)) {
        res.success = false;
        return res;
    }

    PtxModule mod = parse_ptx_module(ptx_source);
    auto t1 = std::chrono::steady_clock::now();

    ModuleCallGraphInfo cg;
    if (!run_module_admission_gate(mod, cfg, cg, res.error_msg)) {
        res.success = false;
        return res;
    }

    AnalysisConfig eff_analysis_cfg = cfg.analysis;
    if (cfg.clamping_only_sfi) {
        eff_analysis_cfg.enable_sace = false;
    }

    std::vector<FunctionAnalysisResult> analyses;
    analyses.reserve(mod.functions.size());
    for (const auto& fn : mod.functions) {
        auto ana = analyze_ptx_function(mod, fn, eff_analysis_cfg);
        if (ana.has_unsafe_divergent_wgmma) {
            res.success = false;
            res.error_msg = "KernelGuard PTX Admission Gate: non-CTA-uniform or misaligned 128-thread warpgroup wgmma.mma_async in '" +
                            fn.name + "'";
            return res;
        }
        if (!ana.preconditions) {
            ana.preconditions = std::make_shared<CanonicalPreconditionSet>();
        }
        analyses.push_back(std::move(ana));
    }

    propagate_interprocedural_func_effects(mod, analyses, cfg, cg);
    demote_caller_barriers_for_async_callees(mod, cg, analyses);

    for (size_t fi = 0; fi < mod.functions.size(); ++fi) {
        const auto& fn = mod.functions[fi];
        const auto& ana = analyses[fi];
        const auto& cset = *ana.preconditions;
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
            res.stats.global_fail_non_param_base += ana.global_fail_non_param_base;
            res.stats.global_fail_non_affine_index += ana.global_fail_non_affine_index;
            res.stats.global_fail_missing_bound_guard += ana.global_fail_missing_bound_guard;
            res.stats.global_fail_s32_overflow += ana.global_fail_s32_overflow;
            res.stats.global_fail_alignment += ana.global_fail_alignment;
            res.stats.global_fail_other += ana.global_fail_other;
        }
    }

    auto t2 = std::chrono::steady_clock::now();

    std::ostringstream out;
    bool injected_const_sym = false;
    bool injected_mod_bar_sym = false;
    bool injected_mod_wbar_sym = false;
    bool injected_mod_its_sym = false;
    const bool need_global_ctx_sym = (cfg.abi_mode == CtxAbiMode::ConstSymbol);
    int cur_line = 0;
    const int nlines = static_cast<int>(mod.lines.size());

    auto inject_module_decls = [&]() {
        if (!injected_const_sym && need_global_ctx_sym) {
            out << ".visible .global .align 8 .u64 __kg_ctx_global;\n";
            injected_const_sym = true;
        }
        if (!injected_mod_bar_sym && cg.module_needs_shared_bar_state) {
            out << ".shared .align 8 .u32 __kg_mod_bar_state[4];\n";
            out << ".shared .align 8 .u32 __kg_mod_bar_lanes[64];\n";
            injected_mod_bar_sym = true;
        }
        if (!injected_mod_wbar_sym && cg.module_needs_shared_wbar_state) {
            out << ".shared .align 8 .u32 __kg_mod_wbar_mask[1024];\n";
            out << ".shared .align 8 .u32 __kg_mod_wbar_done[36];\n";
            injected_mod_wbar_sym = true;
        }
        if (!injected_mod_its_sym && cg.module_needs_shared_its_state) {
            out << ".shared .align 8 .u32 __kg_mod_its_state[132];\n";
            injected_mod_its_sym = true;
        }
    };

    auto maybe_inject_const_global = [&](const std::string& line) {
        if ((!injected_const_sym && need_global_ctx_sym) ||
            (!injected_mod_bar_sym && cg.module_needs_shared_bar_state) ||
            (!injected_mod_wbar_sym && cg.module_needs_shared_wbar_state) ||
            (!injected_mod_its_sym && cg.module_needs_shared_its_state)) {
            std::string cl = trim_ws(line);
            if (cl.rfind(".address_size", 0) == 0) {
                inject_module_decls();
            }
        }
    };

    for (size_t fi = 0; fi < mod.functions.size(); ++fi) {
        const auto& fn = mod.functions[fi];
        const auto& ana = analyses[fi];
        const auto& cset = *ana.preconditions;

        EmitFunctionRequest base_req{mod, fn, ana, cset, cfg, cg};
        base_req.fid = static_cast<int>(fi);
        base_req.emitted_name = fn.name;
        base_req.fn_static_smem_bytes = cg.fn_static_smem_bytes[fi];
        for (const auto& st : fn.stmts) {
            if (st.kind == PtxStmtKind::Instruction && st.is_call) {
                if (cg.instrumented_funcs.count(st.call_target)) base_req.calls_instrumented_func = true;
                if (cg.func_has_barrier.count(st.call_target)) base_req.calls_bar_func = true;
                if (cg.func_has_wbar.count(st.call_target)) base_req.calls_wbar_func = true;
                if (cg.func_has_its_wcoll.count(st.call_target)) base_req.calls_its_wcoll_func = true;
                if (cg.func_has_async_abort.count(st.call_target)) base_req.calls_async_abort_func = true;
            }
        }
        if (!fn.is_entry) {
            auto lsit = cg.func_caller_local_slots.find(fn.name);
            if (lsit != cg.func_caller_local_slots.end()) base_req.my_caller_local_slots = lsit->second;
        }

        while (cur_line < fn.header_start_line && cur_line < nlines) {
            out << mod.lines[cur_line] << "\n";
            maybe_inject_const_global(mod.lines[cur_line]);
            ++cur_line;
        }
        inject_module_decls();

        if (!fn.is_entry) {
            if (!cg.instrumented_funcs.count(fn.name)) {
                for (int ln = fn.header_start_line; ln <= fn.body_close_line && ln < nlines; ++ln) {
                    out << mod.lines[ln] << "\n";
                }
            } else {
                EmitFunctionRequest req = base_req;
                req.force_checked_mode = true;
                out << emit_one_function(req);
            }
            cur_line = fn.body_close_line + 1;
            continue;
        }

        // Fail-Closed: SingleFastOnly MUST keep dual-entry metadata (checked_name / watchdog_name)
        // whenever preconditions exist, even if a caller omitted `enable_dual_entry_dispatch = true`.
        const bool effective_dual =
            cfg.enable_dual_entry_dispatch || (cfg.entry_emit_mode == EntryEmitMode::SingleFastOnly);
        const bool use_dual = effective_dual && !cfg.clamping_only_sfi && !cset.checks.empty();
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
            out << emit_one_function(base_req, &fast_uses_ctx);
        } else if (cfg.entry_emit_mode == EntryEmitMode::SingleWatchdogOnly) {
            EmitFunctionRequest req = base_req;
            req.force_watchdog_only = true;
            out << emit_one_function(req, &fast_uses_ctx);
        } else if (cfg.entry_emit_mode == EntryEmitMode::SingleCheckedOnly) {
            EmitFunctionRequest req = base_req;
            req.force_checked_mode = true;
            out << emit_one_function(req, &fast_uses_ctx);
        } else if (use_dual) {
            checked_name = fn.name + "__kg_checked";
            out << emit_one_function(base_req, &fast_uses_ctx);
            if (emit_wd_clone) {
                watchdog_name = fn.name + "__kg_wd";
                out << "\n";
                EmitFunctionRequest wd_req = base_req;
                wd_req.emitted_name = watchdog_name;
                wd_req.force_watchdog_only = true;
                out << emit_one_function(wd_req);
            }
            out << "\n";
            EmitFunctionRequest chk_req = base_req;
            chk_req.emitted_name = checked_name;
            chk_req.force_checked_mode = true;
            out << emit_one_function(chk_req);
        } else {
            const bool inline_fb = !cfg.clamping_only_sfi && !cset.checks.empty() && fn.stmts.size() <= 12000;
            EmitFunctionRequest req = base_req;
            req.force_checked_mode = !inline_fb && !cset.checks.empty();
            req.inline_slow_fallback = inline_fb;
            out << emit_one_function(req, &fast_uses_ctx);
        }

        res.entry_plans.emplace(
            fn.name,
            RewrittenEntryPlan(fn.name, checked_name, lower_param_abi_descs(fn),
                               ana.preconditions, fast_uses_ctx, watchdog_name,
                               cg.fn_static_smem_bytes[fi]));
        cur_line = fn.body_close_line + 1;
    }

    while (cur_line < nlines) {
        out << mod.lines[cur_line] << "\n";
        maybe_inject_const_global(mod.lines[cur_line]);
        ++cur_line;
    }

    res.rewritten_ptx = out.str();
    if (cfg.max_rewritten_bytes > 0 && res.rewritten_ptx.size() > cfg.max_rewritten_bytes) {
        const size_t rewritten_sz = res.rewritten_ptx.size();
        res.rewritten_ptx.clear();
        res.success = false;
        res.error_msg = "KernelGuard PTX Admission Gate: rewritten PTX bytes (" +
                        std::to_string(rewritten_sz) + ") exceed limit (" +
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
