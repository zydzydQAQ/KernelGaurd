#include "codegen_internal.hpp"

#include <string>
#include <vector>

namespace kernelguard {

void emit_soft_bar_init(std::ostream& os, const SoftBarInitSpec& spec) {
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
    if (spec.init_cta_bar) {
        os << "    mov.u32 %kg_bar_target, 0;\n";
        for (int pbid : spec.partial_bar_ids) {
            os << "    mov.u32 %kg_pbar_tgt_" << pbid << ", 0;\n";
        }
    }
    // Only .entry initializes shared barrier state and runs init bar.sync (NEVER inside .func!).
    if (spec.init_shared_mem && (spec.init_cta_bar || spec.init_wbar || spec.init_its_wcoll)) {
        auto emit_zero_u32_arr = [&](const std::string& sym, uint32_t count, const std::string& ltag) {
            const std::string lp = spec.tag + "_" + ltag + "I";
            const std::string dn = spec.tag + "_" + ltag + "D";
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
        if (spec.init_cta_bar) {
            emit_zero_u32_arr(spec.bar_lanes, 64u, "BL");
            os << "    setp.eq.u32 %kg_p, %kg_soff, 0;\n";
            os << "    @%kg_p st.shared.u32 [" << spec.bar_state << "], 0;\n";
            os << "    @%kg_p st.shared.u32 [" << spec.bar_state << " + 4], 0;\n";
            os << "    @%kg_p st.shared.u32 [" << spec.bar_state << " + 8], 0;\n";
            os << "    @%kg_p st.shared.u32 [" << spec.bar_state << " + 12], 0;\n";
            if (!spec.partial_bar_ids.empty()) {
                const uint32_t npb = static_cast<uint32_t>(spec.partial_bar_ids.size());
                emit_zero_u32_arr(spec.pbar_lanes, npb * 64u, "PBL");
                emit_zero_u32_arr(spec.pbar_state, npb * 4u, "PBS");
            }
        }
        if (spec.init_wbar) {
            emit_zero_u32_arr(spec.wbar_mask, 1024u, "WBM");
            emit_zero_u32_arr(spec.wbar_done, 36u, "WBD");
        }
        if (spec.init_its_wcoll) {
            emit_zero_u32_arr(spec.its_state, 132u, "ITS");
        }
        os << "    bar.sync " << (spec.init_bar_id >= 0 ? spec.init_bar_id : 0) << ";\n";
    }
}

void emit_grid_drain_and_watchdog_init(std::ostream& os, const GridDrainInitSpec& spec) {
    if (spec.clamping_only_sfi) return;
    if (spec.body_uniform_bars == 0) {
        os << "    ld.global.cg.u32 %kg_tmp32, [%kg_ctx + " << ctx_off::ABORT_FLAG << "];\n";
        os << "    setp.ne.u32 %kg_p, %kg_tmp32, 0;\n";
        if (spec.body_has_soft_bars || spec.body_has_soft_wbar || spec.body_has_its_wcoll) {
            os << "    @!%kg_p bra " << spec.tag << "_NOAB;\n";
            if (spec.body_has_soft_bars) os << "    st.volatile.shared.u32 [" << spec.bar_state << " + 4], 1;\n";
            if (spec.body_has_soft_wbar) os << "    st.volatile.shared.u32 [" << spec.wbar_done << " + 128], 1;\n";
            if (spec.body_has_its_wcoll) os << "    st.volatile.shared.u32 [" << spec.its_state << " + 512], 1;\n";
            os << "    bra " << spec.exit_lbl << ";\n";
            os << spec.tag << "_NOAB:\n";
        } else {
            os << "    @%kg_p bra " << spec.exit_lbl << ";\n";
        }
        if (spec.init_wd) {
            os << "    mov.u64 %kg_t0, %clock64;\n";
            os << "    ld.global.nc.u64 %kg_budget, [%kg_ctx + " << ctx_off::CYCLE_BUDGET << "];\n";
            os << "    ld.global.nc.u32 %kg_stride_mask, [%kg_ctx + " << ctx_off::CHECK_STRIDE_MASK << "];\n";
            os << "    mov.u32 %kg_loop_cnt, 0;\n";
        }
        if (spec.init_wall_to) {
            os << "    ld.global.nc.u64 %kg_rb, [%kg_ctx + " << ctx_off::WALL_TIMEOUT_NS << "];\n";
            os << "    setp.eq.u64 %kg_p, %kg_rb, 0;\n";
            os << "    @%kg_p bra " << spec.tag << "_GTOK;\n";
            os << "    mov.u64 %kg_tmp64, %globaltimer;\n";
            os << "    ld.global.cg.u64 %kg_lim, [%kg_ctx + " << ctx_off::GRID_START_GTIMER << "];\n";
            os << "    setp.ne.u64 %kg_p, %kg_lim, 0;\n";
            os << "    @%kg_p bra " << spec.tag << "_GTCHK;\n";
            os << "    atom.global.cas.b64 %kg_lim, [%kg_ctx + " << ctx_off::GRID_START_GTIMER << "], 0, %kg_tmp64;\n";
            os << "    setp.ne.u64 %kg_p, %kg_lim, 0;\n";
            os << "    @!%kg_p mov.u64 %kg_lim, %kg_tmp64;\n";
            os << spec.tag << "_GTCHK:\n";
            // Guard against unsigned underflow when another SM won CAS with a slightly later %globaltimer!
            os << "    setp.le.u64 %kg_p, %kg_tmp64, %kg_lim;\n";
            os << "    @%kg_p bra " << spec.tag << "_GTOK;\n";
            os << "    sub.u64 %kg_tmp64, %kg_tmp64, %kg_lim;\n";
            os << "    setp.gt.u64 %kg_p, %kg_tmp64, %kg_rb;\n";
            os << "    @!%kg_p bra " << spec.tag << "_GTOK;\n";
            if (spec.atomic_free_fault) {
                os << "    st.global.u8 [%kg_ctx + " << (ctx_off::FAULT_FLAGS + 3u) << "], 1;\n";
            } else {
                os << "    atom.global.or.b32 %kg_tmp32, [%kg_ctx + " << ctx_off::FAULT_BITMAP
                   << "], " << KG_FAULT_TIMEOUT << ";\n";
            }
            os << "    st.global.cg.u32 [%kg_ctx + " << ctx_off::ABORT_FLAG << "], 1;\n";
            if (spec.body_has_soft_bars) {
                os << "    st.volatile.shared.u32 [" << spec.bar_state << " + 4], 1;\n";
            }
            if (spec.body_has_soft_wbar) {
                os << "    st.volatile.shared.u32 [" << spec.wbar_done << " + 128], 1;\n";
            }
            if (spec.body_has_its_wcoll) {
                os << "    st.volatile.shared.u32 [" << spec.its_state << " + 512], 1;\n";
            }
            os << "    bra " << spec.exit_lbl << ";\n";
            os << spec.tag << "_GTOK:\n";
        }
    } else {
        os << "    mov.u32 %kg_tmp32, %tid.x;\n";
        os << "    mov.u32 %kg_i, %tid.y;\n";
        os << "    or.b32 %kg_tmp32, %kg_tmp32, %kg_i;\n";
        os << "    mov.u32 %kg_i, %tid.z;\n";
        os << "    or.b32 %kg_tmp32, %kg_tmp32, %kg_i;\n";
        os << "    setp.ne.u32 %kg_p, %kg_tmp32, 0;\n";
        os << "    @%kg_p bra " << spec.tag << "_UAB_SYNC;\n";
        os << "    ld.global.cg.u32 %kg_tmp32, [%kg_ctx + " << ctx_off::ABORT_FLAG << "];\n";
        if (spec.init_wall_to) {
            os << "    setp.ne.u32 %kg_p, %kg_tmp32, 0;\n";
            os << "    @%kg_p bra " << spec.tag << "_UAB_ST;\n";
            os << "    ld.global.nc.u64 %kg_rb, [%kg_ctx + " << ctx_off::WALL_TIMEOUT_NS << "];\n";
            os << "    setp.eq.u64 %kg_p, %kg_rb, 0;\n";
            os << "    @%kg_p bra " << spec.tag << "_UAB_ST;\n";
            os << "    mov.u64 %kg_tmp64, %globaltimer;\n";
            os << "    ld.global.cg.u64 %kg_lim, [%kg_ctx + " << ctx_off::GRID_START_GTIMER << "];\n";
            os << "    setp.ne.u64 %kg_p, %kg_lim, 0;\n";
            os << "    @%kg_p bra " << spec.tag << "_UAB_GTC;\n";
            os << "    atom.global.cas.b64 %kg_lim, [%kg_ctx + " << ctx_off::GRID_START_GTIMER << "], 0, %kg_tmp64;\n";
            os << "    setp.ne.u64 %kg_p, %kg_lim, 0;\n";
            os << "    @!%kg_p mov.u64 %kg_lim, %kg_tmp64;\n";
            os << spec.tag << "_UAB_GTC:\n";
            os << "    setp.le.u64 %kg_p, %kg_tmp64, %kg_lim;\n";
            os << "    @%kg_p bra " << spec.tag << "_UAB_ST;\n";
            os << "    sub.u64 %kg_tmp64, %kg_tmp64, %kg_lim;\n";
            os << "    setp.gt.u64 %kg_p, %kg_tmp64, %kg_rb;\n";
            os << "    @!%kg_p bra " << spec.tag << "_UAB_ST;\n";
            if (spec.atomic_free_fault) {
                os << "    st.global.u8 [%kg_ctx + " << (ctx_off::FAULT_FLAGS + 3u) << "], 1;\n";
            } else {
                os << "    atom.global.or.b32 %kg_tmp32, [%kg_ctx + " << ctx_off::FAULT_BITMAP
                   << "], " << KG_FAULT_TIMEOUT << ";\n";
            }
            os << "    st.global.cg.u32 [%kg_ctx + " << ctx_off::ABORT_FLAG << "], 1;\n";
            os << "    mov.u32 %kg_tmp32, 1;\n";
            os << spec.tag << "_UAB_ST:\n";
        }
        os << "    st.shared.u32 [" << spec.uabort_sym << "], %kg_tmp32;\n";
        os << spec.tag << "_UAB_SYNC:\n";
        os << "    bar.sync " << (spec.uabort_bar_id >= 0 ? spec.uabort_bar_id : 0) << ";\n";
        os << "    ld.shared.u32 %kg_tmp32, [" << spec.uabort_sym << "];\n";
        os << "    setp.ne.u32 %kg_p, %kg_tmp32, 0;\n";
        os << "    @%kg_p bra " << spec.exit_lbl << ";\n";
        if (spec.init_wd) {
            os << "    mov.u64 %kg_t0, %clock64;\n";
            os << "    ld.global.nc.u64 %kg_budget, [%kg_ctx + " << ctx_off::CYCLE_BUDGET << "];\n";
            os << "    ld.global.nc.u32 %kg_stride_mask, [%kg_ctx + " << ctx_off::CHECK_STRIDE_MASK << "];\n";
            os << "    mov.u32 %kg_loop_cnt, 0;\n";
        }
    }
}

void emit_loop_watchdog(EmitContext& ctx, const PtxStmt& st) {
    if (ctx.latch_to_loop.find(st.id) == ctx.latch_to_loop.end()) return;

    const int wd_id = ctx.site_counter++;
    const std::string wd_lbl  = ctx.pfx + "_WD_" + std::to_string(wd_id);
    const std::string wd_ret  = ctx.pfx + "_WD_RET_" + std::to_string(wd_id);
    const std::string wd_noab = ctx.pfx + "_WD_NOAB_" + std::to_string(wd_id);
    ctx.body << "    add.u32 %kg_loop_cnt, %kg_loop_cnt, 1;\n";
    ctx.body << "    and.b32 %kg_tmp32, %kg_loop_cnt, %kg_stride_mask;\n";
    ctx.body << "    setp.eq.u32 %kg_p, %kg_tmp32, 0;\n";
    std::ostream& wd_dst = (ctx.bdepth > 0) ? ctx.body : ctx.cold;
    if (ctx.bdepth > 0) {
        ctx.body << "    @!%kg_p bra " << wd_ret << ";\n";
    } else {
        ctx.body << "    @%kg_p bra " << wd_lbl << ";\n";
        ctx.body << wd_ret << ":\n";
    }

    wd_dst << wd_lbl << ":\n";
    if (!ctx.ctx_reload_inst.empty()) wd_dst << ctx.ctx_reload_inst;
    if (ctx.wd_bar_id >= 0 && ctx.eff_uniform_bars_kept > 0 && !ctx.has_soft_barriers) {
        // CTA-Uniform Hardware Reduction Watchdog: all threads in the CTA agree on abort
        // via 1-instruction `bar.red.or.pred`, keeping all CTA-uniform `bar.sync` native!
        const std::string wd_red = ctx.pfx + "_WD_RED_" + std::to_string(wd_id);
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
        wd_dst << "    bar.red.or.pred %kg_p, " << ctx.wd_bar_id << ", %kg_p;\n";
        wd_dst << "    @!%kg_p bra " << wd_ret << ";\n";
        if (ctx.use_atomic_free_fault) {
            wd_dst << "    @%kg_p2 st.global.u8 [%kg_ctx + " << (ctx_off::FAULT_FLAGS + 3u) << "], 1;\n";
        } else {
            wd_dst << "    @%kg_p2 atom.global.or.b32 %kg_tmp32, [%kg_ctx + " << ctx_off::FAULT_BITMAP
                   << "], " << KG_FAULT_TIMEOUT << ";\n";
        }
        wd_dst << "    @%kg_p2 st.global.cg.u32 [%kg_ctx + " << ctx_off::ABORT_FLAG << "], 1;\n";
        wd_dst << "    bra " << ctx.safe_exit << ";\n";
    } else {
        if (ctx.eff_uniform_bars_kept == 0) {
            wd_dst << "    ld.global.cg.u32 %kg_tmp32, [%kg_ctx + " << ctx_off::ABORT_FLAG << "];\n";
            wd_dst << "    setp.ne.u32 %kg_p, %kg_tmp32, 0;\n";
            if (ctx.has_soft_barriers || ctx.has_soft_wbar || ctx.has_its_wcoll) {
                wd_dst << "    @!%kg_p bra " << wd_noab << ";\n";
                emit_set_local_abort_flags(ctx, wd_dst);
                wd_dst << "    bra " << ctx.safe_exit << ";\n";
                wd_dst << wd_noab << ":\n";
            } else {
                wd_dst << "    @%kg_p bra " << ctx.safe_exit << ";\n";
            }
        }
        wd_dst << "    setp.eq.u64 %kg_p, %kg_budget, 0;\n";
        wd_dst << "    @%kg_p bra " << wd_ret << ";\n";
        wd_dst << "    mov.u64 %kg_tmp64, %clock64;\n";
        wd_dst << "    sub.u64 %kg_tmp64, %kg_tmp64, %kg_t0;\n";
        wd_dst << "    setp.gt.u64 %kg_p, %kg_tmp64, %kg_budget;\n";
        wd_dst << "    @!%kg_p bra " << wd_ret << ";\n";
        if (ctx.use_atomic_free_fault) {
            wd_dst << "    st.global.u8 [%kg_ctx + " << (ctx_off::FAULT_FLAGS + 3u) << "], 1;\n";
        } else {
            wd_dst << "    atom.global.or.b32 %kg_tmp32, [%kg_ctx + " << ctx_off::FAULT_BITMAP
                   << "], " << KG_FAULT_TIMEOUT << ";\n";
        }
        wd_dst << "    st.global.cg.u32 [%kg_ctx + " << ctx_off::ABORT_FLAG << "], 1;\n";
        emit_set_local_abort_flags(ctx, wd_dst);
        wd_dst << "    bra " << ctx.safe_exit << ";\n";
    }
    if (ctx.bdepth > 0) {
        ctx.body << wd_ret << ":\n";
    }
}

void emit_soft_assert_or_trap(EmitContext& ctx, const PtxStmt& st) {
    const int aid = ctx.site_counter++;
    const std::string af_lbl = ctx.pfx + "_ASSERT_" + std::to_string(aid);
    if (st.guard_pred.empty()) {
        ctx.body << "    bra " << af_lbl << ";\n";
    } else {
        ctx.body << "    @" << (st.guard_negated ? "!" : "") << st.guard_pred << " bra " << af_lbl << ";\n";
    }
    ctx.cold << af_lbl << ":\n";
    if (!ctx.ctx_reload_inst.empty()) ctx.cold << ctx.ctx_reload_inst;
    if (ctx.use_atomic_free_fault) {
        ctx.cold << "    st.global.u8 [%kg_ctx + " << (ctx_off::FAULT_FLAGS + 7u) << "], 1;\n";
        ctx.cold << "    st.global.u32 [%kg_ctx + " << ctx_off::FAULT_COUNT << "], 1;\n";
        ctx.cold << "    st.global.u32 [%kg_ctx + " << ctx_off::FIRST_FAULT_PC_ID << "], " << aid << ";\n";
    } else {
        ctx.cold << "    atom.global.or.b32 %kg_tmp32, [%kg_ctx + " << ctx_off::FAULT_BITMAP
                 << "], " << KG_FAULT_DEVICE_ASSERT << ";\n";
        ctx.cold << "    atom.global.add.u32 %kg_tmp32, [%kg_ctx + " << ctx_off::FAULT_COUNT << "], 1;\n";
        ctx.cold << "    setp.eq.u32 %kg_p, %kg_tmp32, 0;\n";
        ctx.cold << "    @%kg_p st.global.u32 [%kg_ctx + " << ctx_off::FIRST_FAULT_PC_ID << "], " << aid << ";\n";
    }
    ctx.cold << "    st.global.cg.u32 [%kg_ctx + " << ctx_off::ABORT_FLAG << "], 1;\n";
    emit_set_local_abort_flags(ctx, ctx.cold);
    ctx.cold << "    bra " << ctx.safe_exit << ";\n";
}

bool emit_func_call_rewriting(EmitContext& ctx, const PtxStmt& st) {
    const bool pass_ctx =
        (ctx.cfg.abi_mode == CtxAbiMode::ExtraParam) && ctx.cg.instrumented_funcs.count(st.call_target) > 0;
    int callee_loc_slots = 0;
    {
        auto lcit = ctx.cg.func_caller_local_slots.find(st.call_target);
        if (lcit != ctx.cg.func_caller_local_slots.end()) callee_loc_slots = lcit->second;
    }
    if (!pass_ctx && callee_loc_slots <= 0) {
        return false;
    }

    bool reg_abi = false;
    auto fit = ctx.cg.func_uses_reg_params.find(st.call_target);
    if (fit != ctx.cg.func_uses_reg_params.end()) reg_abi = fit->second;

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
    for (const auto& ld : ctx.fn.local_decls) {
        if (ld.byte_size == 0) continue;
        loc_srcs.push_back({true, false, ld.name, ld.byte_size, -1});
        if (static_cast<int>(loc_srcs.size()) >= callee_loc_slots) break;
    }
    for (int cs = 0; cs < ctx.my_caller_local_slots && static_cast<int>(loc_srcs.size()) < callee_loc_slots; ++cs) {
        loc_srcs.push_back({false, true, "", 0, cs});
    }

    if (reg_abi && callee_loc_slots == 0) {
        ctx.body << "    " << gprefix
                 << append_args_to_call_bare(st.bare_instruction, st.call_target, "%kg_ctx") << "\n";
        return true;
    }

    const int cid = ctx.site_counter++;
    std::vector<std::string> extra_args;
    ctx.body << "    {\n";
    if (reg_abi) {
        if (pass_ctx) extra_args.push_back("%kg_ctx");
        for (int s = 0; s < callee_loc_slots; ++s) {
            const std::string rb = "%kg_clb_" + std::to_string(cid) + "_" + std::to_string(s);
            const std::string rs = "%kg_cls_" + std::to_string(cid) + "_" + std::to_string(s);
            ctx.body << "        .reg .u64 " << rb << ", " << rs << ";\n";
            if (s < static_cast<int>(loc_srcs.size())) {
                const auto& ls = loc_srcs[s];
                if (ls.is_sym) {
                    ctx.body << "        mov.u64 " << rb << ", " << ls.sym_name << ";\n";
                    ctx.body << "        mov.u64 " << rs << ", " << ls.sym_size << ";\n";
                } else {
                    ctx.body << "        mov.u64 " << rb << ", %kg_cloc_b_" << ls.incoming_idx << ";\n";
                    ctx.body << "        mov.u64 " << rs << ", %kg_cloc_s_" << ls.incoming_idx << ";\n";
                }
            } else {
                ctx.body << "        mov.u64 " << rb << ", 0;\n";
                ctx.body << "        mov.u64 " << rs << ", 0;\n";
            }
            extra_args.push_back(rb);
            extra_args.push_back(rs);
        }
    } else {
        if (pass_ctx) {
            const std::string cp_name = "__kg_call_ctx_" + std::to_string(cid);
            ctx.body << "        .param .u64 " << cp_name << ";\n";
            ctx.body << "        st.param.u64 [" << cp_name << "], %kg_ctx;\n";
            extra_args.push_back(cp_name);
        }
        for (int s = 0; s < callee_loc_slots; ++s) {
            const std::string pb = "__kg_call_lb_" + std::to_string(cid) + "_" + std::to_string(s);
            const std::string ps = "__kg_call_ls_" + std::to_string(cid) + "_" + std::to_string(s);
            ctx.body << "        .param .u64 " << pb << ";\n";
            ctx.body << "        .param .u64 " << ps << ";\n";
            if (s < static_cast<int>(loc_srcs.size())) {
                const auto& ls = loc_srcs[s];
                if (ls.is_sym) {
                    ctx.body << "        mov.u64 %kg_tmp64, " << ls.sym_name << ";\n";
                    ctx.body << "        st.param.u64 [" << pb << "], %kg_tmp64;\n";
                    ctx.body << "        mov.u64 %kg_tmp64, " << ls.sym_size << ";\n";
                    ctx.body << "        st.param.u64 [" << ps << "], %kg_tmp64;\n";
                } else {
                    ctx.body << "        st.param.u64 [" << pb << "], %kg_cloc_b_" << ls.incoming_idx << ";\n";
                    ctx.body << "        st.param.u64 [" << ps << "], %kg_cloc_s_" << ls.incoming_idx << ";\n";
                }
            } else {
                ctx.body << "        mov.u64 %kg_tmp64, 0;\n";
                ctx.body << "        st.param.u64 [" << pb << "], %kg_tmp64;\n";
                ctx.body << "        st.param.u64 [" << ps << "], %kg_tmp64;\n";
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
    ctx.body << "        " << gprefix
             << append_args_to_call_bare(st.bare_instruction, st.call_target, csv) << "\n";
    ctx.body << "    }\n";
    return true;
}

void emit_soft_warp_barrier(EmitContext& ctx, const PtxStmt& st) {
    const int wbid = ctx.site_counter++;
    const std::string wskip_lbl = ctx.pfx + "_WBSKIP_" + std::to_string(wbid);
    const std::string wspin_lbl = ctx.pfx + "_WBSPIN_" + std::to_string(wbid);
    const std::string wchk_lbl  = ctx.pfx + "_WBCHK_"  + std::to_string(wbid);
    const std::string wrel_lbl  = ctx.pfx + "_WBREL_"  + std::to_string(wbid);
    const std::string wclr_lbl  = ctx.pfx + "_WBCLR_"  + std::to_string(wbid);
    const std::string wrgo_lbl  = ctx.pfx + "_WBRGO_"  + std::to_string(wbid);
    const std::string wslp_lbl  = ctx.pfx + "_WBSLP_"  + std::to_string(wbid);
    const std::string wexit_lbl = ctx.pfx + "_WBEX_"   + std::to_string(wbid);
    const std::string wdone_lbl = ctx.pfx + "_WBDN_"   + std::to_string(wbid);
    const std::string wflt_lbl  = ctx.pfx + "_WBFLT_"  + std::to_string(wbid);
    if (!st.guard_pred.empty()) {
        ctx.body << "    @" << (st.guard_negated ? "" : "!") << st.guard_pred << " bra " << wskip_lbl << ";\n";
    }
    // Immediate abort check
    ctx.body << "    ld.volatile.shared.u32 %kg_tmp32, [" << ctx.wbar_done << " + 128];\n";
    ctx.body << "    setp.ne.u32 %kg_p, %kg_tmp32, 0;\n";
    ctx.body << "    @%kg_p bra " << ctx.safe_exit << ";\n";
    // Validate mask: own lane bit set AND no lane bits outside %kg_wmask
    ctx.body << "    mov.u32 %kg_amask, " << st.warp_barrier_mask_expr << ";\n";
    ctx.body << "    and.b32 %kg_tmp32, %kg_amask, %kg_lane_bit;\n";
    ctx.body << "    setp.eq.u32 %kg_p, %kg_tmp32, 0;\n";
    ctx.body << "    not.b32 %kg_i, %kg_wmask;\n";
    ctx.body << "    and.b32 %kg_i, %kg_amask, %kg_i;\n";
    ctx.body << "    setp.ne.u32 %kg_p2, %kg_i, 0;\n";
    ctx.body << "    or.pred %kg_p, %kg_p, %kg_p2;\n";
    ctx.body << "    @%kg_p bra " << wflt_lbl << ";\n";
    // Single-lane mask fast path
    ctx.body << "    setp.eq.u32 %kg_p, %kg_amask, %kg_lane_bit;\n";
    ctx.body << "    @%kg_p bra " << wdone_lbl << ";\n";
    // Publish this lane's desired mask to wbar_mask[ltid]
    ctx.body << "    membar.cta;\n";
    ctx.body << "    shl.b32 %kg_soff, %kg_warp_idx, 5;\n";
    ctx.body << "    mov.u32 %kg_i, %laneid;\n";
    ctx.body << "    add.u32 %kg_soff, %kg_soff, %kg_i;\n";
    ctx.body << "    shl.b32 %kg_soff, %kg_soff, 2;\n";
    ctx.body << "    mov.u64 %kg_tmp64, " << ctx.wbar_mask << ";\n";
    ctx.body << "    cvt.u64.u32 %kg_off, %kg_soff;\n";
    ctx.body << "    add.u64 %kg_tmp64, %kg_tmp64, %kg_off;\n";
    ctx.body << "    st.volatile.shared.u32 [%kg_tmp64], %kg_amask;\n";
    ctx.body << "    membar.cta;\n";
    // Compute %kg_scan_p = &wbar_done[warp_idx]
    ctx.body << "    shl.b32 %kg_soff, %kg_warp_idx, 2;\n";
    ctx.body << "    mov.u64 %kg_scan_p, " << ctx.wbar_done << ";\n";
    ctx.body << "    cvt.u64.u32 %kg_off, %kg_soff;\n";
    ctx.body << "    add.u64 %kg_scan_p, %kg_scan_p, %kg_off;\n";
    // Bounded spin loop
    ctx.body << wspin_lbl << ":\n";
    ctx.body << "    ld.volatile.shared.u32 %kg_tmp32, [%kg_scan_p];\n";
    ctx.body << "    and.b32 %kg_i, %kg_tmp32, %kg_lane_bit;\n";
    ctx.body << "    setp.ne.u32 %kg_p, %kg_i, 0;\n";
    ctx.body << "    @%kg_p bra " << wexit_lbl << ";\n";
    ctx.body << "    ld.volatile.shared.u32 %kg_i, [" << ctx.wbar_done << " + 128];\n";
    ctx.body << "    setp.ne.u32 %kg_p, %kg_i, 0;\n";
    ctx.body << "    @%kg_p bra " << ctx.safe_exit << ";\n";
    // Lowest-set-bit leader checks if all lanes in %kg_amask have arrived with matching mask & cleared prior done bits
    ctx.body << "    sub.u32 %kg_i, %kg_lane_bit, 1;\n";
    ctx.body << "    and.b32 %kg_i, %kg_amask, %kg_i;\n";
    ctx.body << "    setp.ne.u32 %kg_p, %kg_i, 0;\n";
    ctx.body << "    @%kg_p bra " << wslp_lbl << ";\n";
    ctx.body << "    and.b32 %kg_i, %kg_tmp32, %kg_amask;\n";
    ctx.body << "    setp.ne.u32 %kg_p, %kg_i, 0;\n";
    ctx.body << "    @%kg_p bra " << wslp_lbl << ";\n";
    ctx.body << "    mov.u32 %kg_blo, %kg_amask;\n";
    ctx.body << wchk_lbl << ":\n";
    ctx.body << "    setp.eq.u32 %kg_p, %kg_blo, 0;\n";
    ctx.body << "    @%kg_p bra " << wrel_lbl << ";\n";
    ctx.body << "    bfind.u32 %kg_bmid, %kg_blo;\n";
    ctx.body << "    shl.b32 %kg_bhi, 1, %kg_bmid;\n";
    ctx.body << "    xor.b32 %kg_blo, %kg_blo, %kg_bhi;\n";
    ctx.body << "    shl.b32 %kg_soff, %kg_warp_idx, 5;\n";
    ctx.body << "    add.u32 %kg_soff, %kg_soff, %kg_bmid;\n";
    ctx.body << "    shl.b32 %kg_soff, %kg_soff, 2;\n";
    ctx.body << "    mov.u64 %kg_tmp64, " << ctx.wbar_mask << ";\n";
    ctx.body << "    cvt.u64.u32 %kg_off, %kg_soff;\n";
    ctx.body << "    add.u64 %kg_tmp64, %kg_tmp64, %kg_off;\n";
    ctx.body << "    ld.volatile.shared.u32 %kg_tmp32, [%kg_tmp64];\n";
    ctx.body << "    setp.ne.u32 %kg_p, %kg_tmp32, %kg_amask;\n";
    ctx.body << "    @%kg_p bra " << wslp_lbl << ";\n";
    ctx.body << "    bra " << wchk_lbl << ";\n";
    ctx.body << wrel_lbl << ":\n";
    ctx.body << "    mov.u32 %kg_blo, %kg_amask;\n";
    ctx.body << wclr_lbl << ":\n";
    ctx.body << "    setp.eq.u32 %kg_p, %kg_blo, 0;\n";
    ctx.body << "    @%kg_p bra " << wrgo_lbl << ";\n";
    ctx.body << "    bfind.u32 %kg_bmid, %kg_blo;\n";
    ctx.body << "    shl.b32 %kg_bhi, 1, %kg_bmid;\n";
    ctx.body << "    xor.b32 %kg_blo, %kg_blo, %kg_bhi;\n";
    ctx.body << "    shl.b32 %kg_soff, %kg_warp_idx, 5;\n";
    ctx.body << "    add.u32 %kg_soff, %kg_soff, %kg_bmid;\n";
    ctx.body << "    shl.b32 %kg_soff, %kg_soff, 2;\n";
    ctx.body << "    mov.u64 %kg_tmp64, " << ctx.wbar_mask << ";\n";
    ctx.body << "    cvt.u64.u32 %kg_off, %kg_soff;\n";
    ctx.body << "    add.u64 %kg_tmp64, %kg_tmp64, %kg_off;\n";
    ctx.body << "    st.volatile.shared.u32 [%kg_tmp64], 0;\n";
    ctx.body << "    bra " << wclr_lbl << ";\n";
    ctx.body << wrgo_lbl << ":\n";
    ctx.body << "    membar.cta;\n";
    ctx.body << "    atom.shared.or.b32 %kg_tmp32, [%kg_scan_p], %kg_amask;\n";
    ctx.body << "    bra " << wexit_lbl << ";\n";
    ctx.body << wslp_lbl << ":\n";
    ctx.body << "    setp.eq.u64 %kg_p, %kg_budget, 0;\n";
    ctx.body << "    @%kg_p bra " << wspin_lbl << ";\n";
    ctx.body << "    mov.u64 %kg_tmp64, %clock64;\n";
    ctx.body << "    sub.u64 %kg_tmp64, %kg_tmp64, %kg_t0;\n";
    ctx.body << "    setp.gt.u64 %kg_p, %kg_tmp64, %kg_budget;\n";
    ctx.body << "    @%kg_p bra " << wflt_lbl << ";\n";
    ctx.body << "    nanosleep.u32 32;\n";
    ctx.body << "    bra " << wspin_lbl << ";\n";
    ctx.body << wexit_lbl << ":\n";
    ctx.body << "    not.b32 %kg_i, %kg_lane_bit;\n";
    ctx.body << "    atom.shared.and.b32 %kg_tmp32, [%kg_scan_p], %kg_i;\n";
    ctx.body << wdone_lbl << ":\n";
    ctx.body << "    membar.cta;\n";
    if (!st.guard_pred.empty()) ctx.body << wskip_lbl << ":\n";

    ctx.cold << wflt_lbl << ":\n";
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
}

void emit_warp_collective_guard(EmitContext& ctx, const PtxStmt& st) {
    const int wcid = ctx.site_counter++;
    const std::string wcrun_lbl  = ctx.pfx + "_WCRUN_"  + std::to_string(wcid);
    const std::string wcskip_lbl = ctx.pfx + "_WCSKIP_" + std::to_string(wcid);
    const std::string wcflt_lbl  = ctx.pfx + "_WCFLT_"  + std::to_string(wcid);
    const bool is_sync_wcoll = (st.full_opcode.find(".sync") != std::string::npos);
    const bool enable_its =
        ctx.has_its_wcoll && is_sync_wcoll && (ctx.target_sm == 0 || ctx.target_sm >= 70);
    const std::string wcits_lbl  = ctx.pfx + "_WCITS_"  + std::to_string(wcid);

    // 1. Guarded predicate skip: non-participating lanes bypass cleanly without faulting.
    if (!st.guard_pred.empty()) {
        if (st.guard_negated) {
            ctx.body << "    not.pred %kg_orig, " << st.guard_pred << ";\n";
        } else {
            ctx.body << "    mov.pred %kg_orig, " << st.guard_pred << ";\n";
        }
        ctx.body << "    @!%kg_orig bra " << wcskip_lbl << ";\n";
    }

    // 2. Zero-overhead fast path for already-converged warps.
    ctx.body << "    activemask.b32 %kg_tmp32;\n";
    if (st.warp_collective_has_mask && !st.warp_collective_mask_expr.empty()) {
        // Preserve target membermask M in %kg_amask for potential ITS slow path.
        ctx.body << "    mov.u32 %kg_amask, " << st.warp_collective_mask_expr << ";\n";
        // Own lane bit MUST be set in M; otherwise fail immediately without spinning.
        ctx.body << "    mov.u32 %kg_soff, %laneid;\n";
        ctx.body << "    shl.b32 %kg_soff, 1, %kg_soff;\n";
        ctx.body << "    and.b32 %kg_soff, %kg_amask, %kg_soff;\n";
        ctx.body << "    setp.eq.u32 %kg_p, %kg_soff, 0;\n";
        ctx.body << "    @%kg_p bra " << wcflt_lbl << ";\n";
        if (ctx.target_sm == 0 || ctx.target_sm >= 70) {
            ctx.body << "    match.any.sync.b32 %kg_i, %kg_amask, %kg_tmp32;\n";
        } else {
            ctx.body << "    mov.u32 %kg_i, %kg_tmp32;\n";
        }
        ctx.body << "    and.b32 %kg_i, %kg_i, %kg_amask;\n";
        ctx.body << "    setp.eq.u32 %kg_ok, %kg_i, %kg_amask;\n";
    } else {
        // Implicit full-warp collective (mma, wmma.mma, movmatrix, legacy non-.sync shfl/vote)
        ctx.body << "    mov.u32 %kg_amask, 4294967295;\n";
        ctx.body << "    setp.eq.u32 %kg_ok, %kg_tmp32, 4294967295;\n";
    }

    if (enable_its) {
        ctx.body << "    @!%kg_ok bra " << wcits_lbl << ";\n";
    } else {
        ctx.body << "    @!%kg_ok bra " << wcflt_lbl << ";\n";
    }

    ctx.body << wcrun_lbl << ":\n";
    ctx.body << "    " << st.bare_instruction << "\n";

    if (enable_its) {
        if (ctx.bdepth > 0) {
            ctx.body << "    bra " << wcskip_lbl << ";\n";
        }
        // Volta+ ITS cooperative reconvergence slow path (O(1) arrival/release via 528B its_state):
        // Prevents false positives when Independent Thread Scheduling staggers lanes of a valid
        // .sync collective, while still catching truly divergent warps under the watchdog budget.
        std::ostream& its_dst = (ctx.bdepth > 0) ? ctx.body : ctx.cold;
        const std::string wown_lbl    = ctx.pfx + "_WIO_"  + std::to_string(wcid);
        const std::string wchkown_lbl = ctx.pfx + "_WICO_" + std::to_string(wcid);
        const std::string wownslp_lbl = ctx.pfx + "_WIOS_" + std::to_string(wcid);
        const std::string warr_lbl    = ctx.pfx + "_WIA_"  + std::to_string(wcid);
        const std::string wsp_lbl     = ctx.pfx + "_WIS_"  + std::to_string(wcid);
        const std::string wex_lbl     = ctx.pfx + "_WIE_"  + std::to_string(wcid);
        const uint32_t site_tag =
            1u + ((static_cast<uint32_t>(ctx.fid + 1) & 0x7FFFu) << 16) +
            (static_cast<uint32_t>(wcid) & 0xFFFFu);

        its_dst << wcits_lbl << ":\n";
        // Reject masks referencing non-existent tail-warp lanes immediately.
        its_dst << "    not.b32 %kg_i, %kg_wmask;\n";
        its_dst << "    and.b32 %kg_i, %kg_amask, %kg_i;\n";
        its_dst << "    setp.ne.u32 %kg_p, %kg_i, 0;\n";
        its_dst << "    @%kg_p bra " << wcflt_lbl << ";\n";
        // %kg_scan_p = &its_state[warp_idx] (owner:+0, mask:+128, arr:+256, done:+384, abort:base+512)
        its_dst << "    shl.b32 %kg_soff, %kg_warp_idx, 2;\n";
        its_dst << "    mov.u64 %kg_scan_p, " << ctx.its_state << ";\n";
        its_dst << "    cvt.u64.u32 %kg_off, %kg_soff;\n";
        its_dst << "    add.u64 %kg_scan_p, %kg_scan_p, %kg_off;\n";
        // Step A: Acquire or join site ownership for (site_tag, %kg_amask).
        its_dst << wown_lbl << ":\n";
        its_dst << "    ld.volatile.shared.u32 %kg_tmp32, [" << ctx.its_state << " + 512];\n";
        its_dst << "    setp.ne.u32 %kg_p, %kg_tmp32, 0;\n";
        its_dst << "    @%kg_p bra " << ctx.safe_exit << ";\n";
        its_dst << "    atom.shared.cas.b32 %kg_i, [%kg_scan_p], 0, 4294967295;\n";
        its_dst << "    setp.eq.u32 %kg_p, %kg_i, 0;\n";
        its_dst << "    @!%kg_p bra " << wchkown_lbl << ";\n";
        // Founder lane: publish mask, fence, then publish site_tag.
        its_dst << "    st.volatile.shared.u32 [%kg_scan_p + 128], %kg_amask;\n";
        its_dst << "    membar.cta;\n";
        its_dst << "    st.volatile.shared.u32 [%kg_scan_p], " << site_tag << ";\n";
        its_dst << "    membar.cta;\n";
        its_dst << "    bra " << warr_lbl << ";\n";
        its_dst << wchkown_lbl << ":\n";
        its_dst << "    setp.eq.u32 %kg_p, %kg_i, " << site_tag << ";\n";
        its_dst << "    @!%kg_p bra " << wownslp_lbl << ";\n";
        its_dst << "    ld.volatile.shared.u32 %kg_tmp32, [%kg_scan_p + 128];\n";
        its_dst << "    setp.eq.u32 %kg_p, %kg_tmp32, %kg_amask;\n";
        its_dst << "    @%kg_p bra " << warr_lbl << ";\n";
        its_dst << wownslp_lbl << ":\n";
        its_dst << "    setp.eq.u64 %kg_p, %kg_budget, 0;\n";
        its_dst << "    @%kg_p bra " << wown_lbl << ";\n";
        its_dst << "    mov.u64 %kg_tmp64, %clock64;\n";
        its_dst << "    sub.u64 %kg_tmp64, %kg_tmp64, %kg_t0;\n";
        its_dst << "    setp.gt.u64 %kg_p, %kg_tmp64, %kg_budget;\n";
        its_dst << "    @%kg_p bra " << wcflt_lbl << ";\n";
        its_dst << "    nanosleep.u32 32;\n";
        its_dst << "    bra " << wown_lbl << ";\n";
        // Step B: Record arrival bit; last lane (now == %kg_amask) resets & releases all lanes in M.
        its_dst << warr_lbl << ":\n";
        its_dst << "    atom.shared.or.b32 %kg_tmp32, [%kg_scan_p + 256], %kg_lane_bit;\n";
        its_dst << "    or.b32 %kg_slim, %kg_tmp32, %kg_lane_bit;\n";
        its_dst << "    setp.eq.u32 %kg_p, %kg_slim, %kg_amask;\n";
        its_dst << "    setp.ne.u32 %kg_p2, %kg_tmp32, %kg_amask;\n";
        its_dst << "    and.pred %kg_p, %kg_p, %kg_p2;\n";
        its_dst << "    @!%kg_p bra " << wsp_lbl << ";\n";
        its_dst << "    st.volatile.shared.u32 [%kg_scan_p + 256], 0;\n";
        its_dst << "    st.volatile.shared.u32 [%kg_scan_p + 128], 0;\n";
        its_dst << "    membar.cta;\n";
        its_dst << "    st.volatile.shared.u32 [%kg_scan_p], 0;\n";
        its_dst << "    membar.cta;\n";
        its_dst << "    atom.shared.or.b32 %kg_tmp32, [%kg_scan_p + 384], %kg_amask;\n";
        its_dst << "    bra " << wex_lbl << ";\n";
        // Step C: Bounded spin waiting for release bit (or abort / watchdog timeout).
        its_dst << wsp_lbl << ":\n";
        its_dst << "    ld.volatile.shared.u32 %kg_tmp32, [%kg_scan_p + 384];\n";
        its_dst << "    and.b32 %kg_i, %kg_tmp32, %kg_lane_bit;\n";
        its_dst << "    setp.ne.u32 %kg_p, %kg_i, 0;\n";
        its_dst << "    @%kg_p bra " << wex_lbl << ";\n";
        its_dst << "    ld.volatile.shared.u32 %kg_tmp32, [" << ctx.its_state << " + 512];\n";
        its_dst << "    setp.ne.u32 %kg_p, %kg_tmp32, 0;\n";
        its_dst << "    @%kg_p bra " << ctx.safe_exit << ";\n";
        its_dst << "    setp.eq.u64 %kg_p, %kg_budget, 0;\n";
        its_dst << "    @%kg_p bra " << wsp_lbl << ";\n";
        its_dst << "    mov.u64 %kg_tmp64, %clock64;\n";
        its_dst << "    sub.u64 %kg_tmp64, %kg_tmp64, %kg_t0;\n";
        its_dst << "    setp.gt.u64 %kg_p, %kg_tmp64, %kg_budget;\n";
        its_dst << "    @%kg_p bra " << wcflt_lbl << ";\n";
        its_dst << "    nanosleep.u32 32;\n";
        its_dst << "    bra " << wsp_lbl << ";\n";
        // Step D: Clear own done bit before executing the hardware .sync collective at wcrun_lbl.
        its_dst << wex_lbl << ":\n";
        its_dst << "    not.b32 %kg_i, %kg_lane_bit;\n";
        its_dst << "    atom.shared.and.b32 %kg_tmp32, [%kg_scan_p + 384], %kg_i;\n";
        its_dst << "    membar.cta;\n";
        its_dst << "    bra " << wcrun_lbl << ";\n";
    }

    ctx.body << wcskip_lbl << ":\n";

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
}

void emit_soft_cta_barrier(EmitContext& ctx, const PtxStmt& st, const BarrierPlan& bplan) {
    const int bid = ctx.site_counter++;
    const std::string wait_lbl = ctx.pfx + "_BWAIT_" + std::to_string(bid);
    const std::string done_lbl = ctx.pfx + "_BDONE_" + std::to_string(bid);
    const std::string skip_lbl = ctx.pfx + "_BSKIP_" + std::to_string(bid);
    const std::string bto_lbl  = ctx.pfx + "_BTO_" + std::to_string(bid);

    if (!st.guard_pred.empty()) {
        ctx.body << "    @" << (st.guard_negated ? "" : "!") << st.guard_pred << " bra " << skip_lbl << ";\n";
    }
    if (bplan.is_partial_cta) {
        // W1.5c: Idempotent double-buffered per-thread arrival bitmask + completed epoch
        const int pbid = bplan.partial_bar_id;
        int pslot = 0;
        auto psit = ctx.partial_bar_id_to_slot.find(pbid);
        if (psit != ctx.partial_bar_id_to_slot.end()) pslot = psit->second;
        const std::string tgt_reg = "%kg_pbar_tgt_" + std::to_string(pbid);
        const std::string ep_slot = ctx.pbar_state + " + " + std::to_string(16 * pslot);
        const std::string pclr_lp = ctx.pfx + "_PCLR_" + std::to_string(bid);
        const std::string pclr_dn = ctx.pfx + "_PCLD_" + std::to_string(bid);
        const std::string ppre_wt = ctx.pfx + "_PPWT_" + std::to_string(bid);
        const std::string ppre_go = ctx.pfx + "_PPGO_" + std::to_string(bid);
        const std::string par_end = st.is_barrier_arrive ? done_lbl : wait_lbl;

        ctx.body << "    mov.u32 %kg_sbase, " << bplan.partial_count_expr << ";\n";
        ctx.body << "    setp.eq.u32 %kg_p, %kg_sbase, 0;\n";
        ctx.body << "    setp.gt.u32 %kg_p2, %kg_sbase, %kg_total_threads;\n";
        ctx.body << "    or.pred %kg_p, %kg_p, %kg_p2;\n";
        ctx.body << "    @%kg_p bra " << bto_lbl << ";\n";
        // Pre-wait on per-thread last arrived epoch `tgt_reg`: if a producer thread invokes a
        // 2nd `bar.arrive` (or subsequent `bar.sync`) before its prior epoch completed, wait
        // (under abort + watchdog budget) until `[ep_slot] >= tgt_reg` so the 2nd arrival is
        // never silently dropped and can never race with the prior epoch's double-buffer clear.
        ctx.body << ppre_wt << ":\n";
        ctx.body << "    ld.volatile.shared.u32 %kg_tmp32, [" << ctx.bar_state << " + 4];\n";
        ctx.body << "    setp.ne.u32 %kg_p, %kg_tmp32, 0;\n";
        ctx.body << "    @%kg_p bra " << ctx.safe_exit << ";\n";
        ctx.body << "    ld.volatile.shared.u32 %kg_i, [" << ep_slot << "];\n";
        ctx.body << "    sub.u32 %kg_tmp32, %kg_i, " << tgt_reg << ";\n";
        ctx.body << "    setp.lt.u32 %kg_p, %kg_tmp32, 2147483648;\n";
        ctx.body << "    @%kg_p bra " << ppre_go << ";\n";
        ctx.body << "    setp.eq.u64 %kg_p, %kg_budget, 0;\n";
        ctx.body << "    @%kg_p bra " << ppre_wt << ";\n";
        ctx.body << "    mov.u64 %kg_tmp64, %clock64;\n";
        ctx.body << "    sub.u64 %kg_tmp64, %kg_tmp64, %kg_t0;\n";
        ctx.body << "    setp.gt.u64 %kg_p, %kg_tmp64, %kg_budget;\n";
        ctx.body << "    @%kg_p bra " << bto_lbl << ";\n";
        ctx.body << "    nanosleep.u32 32;\n";
        ctx.body << "    bra " << ppre_wt << ";\n";
        ctx.body << ppre_go << ":\n";
        ctx.body << "    add.u32 " << tgt_reg << ", %kg_i, 1;\n";
        ctx.body << "    membar.cta;\n";
        ctx.body << "    and.b32 %kg_i, " << tgt_reg << ", 1;\n";
        ctx.body << "    shl.b32 %kg_soff, %kg_i, 5;\n";
        ctx.body << "    add.u32 %kg_soff, %kg_soff, %kg_warp_idx;\n";
        ctx.body << "    shl.b32 %kg_soff, %kg_soff, 2;\n";
        if (pslot > 0) {
            ctx.body << "    add.u32 %kg_soff, %kg_soff, " << (256 * pslot) << ";\n";
        }
        ctx.body << "    mov.u64 %kg_tmp64, " << ctx.pbar_lanes << ";\n";
        ctx.body << "    cvt.u64.u32 %kg_off, %kg_soff;\n";
        ctx.body << "    add.u64 %kg_tmp64, %kg_tmp64, %kg_off;\n";
        ctx.body << "    atom.shared.or.b32 %kg_tmp32, [%kg_tmp64], %kg_lane_bit;\n";
        ctx.body << "    and.b32 %kg_tmp32, %kg_tmp32, %kg_lane_bit;\n";
        ctx.body << "    setp.ne.u32 %kg_p, %kg_tmp32, 0;\n";
        ctx.body << "    @%kg_p bra " << par_end << ";\n";
        ctx.body << "    shl.b32 %kg_soff, %kg_i, 2;\n";
        ctx.body << "    add.u32 %kg_soff, %kg_soff, " << (16 * pslot + 8) << ";\n";
        ctx.body << "    mov.u64 %kg_tmp64, " << ctx.pbar_state << ";\n";
        ctx.body << "    cvt.u64.u32 %kg_off, %kg_soff;\n";
        ctx.body << "    add.u64 %kg_tmp64, %kg_tmp64, %kg_off;\n";
        ctx.body << "    atom.shared.add.u32 %kg_slim, [%kg_tmp64], 1;\n";
        ctx.body << "    add.u32 %kg_slim, %kg_slim, 1;\n";
        ctx.body << "    setp.eq.u32 %kg_p, %kg_slim, %kg_sbase;\n";
        ctx.body << "    @!%kg_p bra " << par_end << ";\n";
        ctx.body << "    st.shared.u32 [%kg_tmp64], 0;\n";
        ctx.body << "    mov.u32 %kg_blo, 0;\n";
        ctx.body << "    shl.b32 %kg_soff, %kg_i, 7;\n";
        if (pslot > 0) {
            ctx.body << "    add.u32 %kg_soff, %kg_soff, " << (256 * pslot) << ";\n";
        }
        ctx.body << "    mov.u64 %kg_tmp64, " << ctx.pbar_lanes << ";\n";
        ctx.body << "    cvt.u64.u32 %kg_off, %kg_soff;\n";
        ctx.body << "    add.u64 %kg_tmp64, %kg_tmp64, %kg_off;\n";
        ctx.body << pclr_lp << ":\n";
        ctx.body << "    setp.ge.u32 %kg_p, %kg_blo, 32;\n";
        ctx.body << "    @%kg_p bra " << pclr_dn << ";\n";
        ctx.body << "    st.shared.u32 [%kg_tmp64], 0;\n";
        ctx.body << "    add.u64 %kg_tmp64, %kg_tmp64, 4;\n";
        ctx.body << "    add.u32 %kg_blo, %kg_blo, 1;\n";
        ctx.body << "    bra " << pclr_lp << ";\n";
        ctx.body << pclr_dn << ":\n";
        ctx.body << "    membar.cta;\n";
        ctx.body << "    st.volatile.shared.u32 [" << ep_slot << "], " << tgt_reg << ";\n";
        if (st.is_barrier_arrive) {
            ctx.body << done_lbl << ":\n";
            if (!st.guard_pred.empty()) ctx.body << skip_lbl << ":\n";
            ctx.cold << bto_lbl << ":\n";
            if (!ctx.ctx_reload_inst.empty()) ctx.cold << ctx.ctx_reload_inst;
            emit_set_local_abort_flags(ctx, ctx.cold);
            if (ctx.use_atomic_free_fault) {
                ctx.cold << "    st.global.u8 [%kg_ctx + " << (ctx_off::FAULT_FLAGS + 4u) << "], 1;\n";
                ctx.cold << "    st.global.u32 [%kg_ctx + " << ctx_off::FAULT_COUNT << "], 1;\n";
            } else {
                ctx.cold << "    atom.global.or.b32 %kg_tmp32, [%kg_ctx + " << ctx_off::FAULT_BITMAP
                         << "], " << KG_FAULT_BARRIER_DIVERGENT << ";\n";
                ctx.cold << "    atom.global.add.u32 %kg_tmp32, [%kg_ctx + " << ctx_off::FAULT_COUNT << "], 1;\n";
            }
            ctx.cold << "    st.global.cg.u32 [%kg_ctx + " << ctx_off::ABORT_FLAG << "], 1;\n";
            ctx.cold << "    bra " << ctx.safe_exit << ";\n";
            return;
        }
        ctx.body << wait_lbl << ":\n";
        ctx.body << "    ld.volatile.shared.u32 %kg_tmp32, [" << ep_slot << "];\n";
        ctx.body << "    sub.u32 %kg_tmp32, %kg_tmp32, " << tgt_reg << ";\n";
        ctx.body << "    setp.lt.u32 %kg_p, %kg_tmp32, 2147483648;\n";
    } else {
        if (ctx.use_mod_bar_state) {
            // Reload shared CTA epoch before each barrier so .entry <-> .func calls stay synchronized,
            // and abort immediately if another thread already tripped the shared barrier abort flag.
            ctx.body << "    ld.volatile.shared.u32 %kg_tmp32, [" << ctx.bar_state << " + 4];\n";
            ctx.body << "    setp.ne.u32 %kg_p, %kg_tmp32, 0;\n";
            ctx.body << "    @%kg_p bra " << ctx.safe_exit << ";\n";
            ctx.body << "    ld.volatile.shared.u32 %kg_bar_target, [" << ctx.bar_state << "];\n";
        }
        // Idempotent double-buffered per-thread-bitmask soft barrier
        ctx.body << "    add.u32 %kg_bar_target, %kg_bar_target, 1;\n";
        ctx.body << "    membar.cta;\n";
        ctx.body << "    and.b32 %kg_i, %kg_bar_target, 1;\n";
        ctx.body << "    shl.b32 %kg_soff, %kg_i, 5;\n";
        ctx.body << "    add.u32 %kg_soff, %kg_soff, %kg_warp_idx;\n";
        ctx.body << "    shl.b32 %kg_soff, %kg_soff, 2;\n";
        ctx.body << "    mov.u64 %kg_tmp64, " << ctx.bar_lanes << ";\n";
        ctx.body << "    cvt.u64.u32 %kg_off, %kg_soff;\n";
        ctx.body << "    add.u64 %kg_tmp64, %kg_tmp64, %kg_off;\n";
        ctx.body << "    atom.shared.or.b32 %kg_tmp32, [%kg_tmp64], %kg_lane_bit;\n";
        ctx.body << "    or.b32 %kg_slim, %kg_tmp32, %kg_lane_bit;\n";
        ctx.body << "    setp.ne.u32 %kg_p, %kg_tmp32, %kg_wmask;\n";
        ctx.body << "    setp.eq.u32 %kg_p2, %kg_slim, %kg_wmask;\n";
        ctx.body << "    and.pred %kg_p, %kg_p, %kg_p2;\n";
        ctx.body << "    @!%kg_p bra " << wait_lbl << ";\n";
        ctx.body << "    st.shared.u32 [%kg_tmp64], 0;\n";
        ctx.body << "    shl.b32 %kg_soff, %kg_i, 2;\n";
        ctx.body << "    add.u32 %kg_soff, %kg_soff, 8;\n";
        ctx.body << "    mov.u64 %kg_tmp64, " << ctx.bar_state << ";\n";
        ctx.body << "    cvt.u64.u32 %kg_off, %kg_soff;\n";
        ctx.body << "    add.u64 %kg_tmp64, %kg_tmp64, %kg_off;\n";
        ctx.body << "    sub.u32 %kg_tmp32, %kg_cta_size, 1;\n";
        ctx.body << "    atom.shared.inc.u32 %kg_slim, [%kg_tmp64], %kg_tmp32;\n";
        ctx.body << "    setp.eq.u32 %kg_p, %kg_slim, %kg_tmp32;\n";
        ctx.body << "    @%kg_p membar.cta;\n";
        ctx.body << "    @%kg_p st.volatile.shared.u32 [" << ctx.bar_state << "], %kg_bar_target;\n";
        ctx.body << wait_lbl << ":\n";
        ctx.body << "    ld.volatile.shared.u32 %kg_tmp32, [" << ctx.bar_state << "];\n";
        ctx.body << "    sub.u32 %kg_tmp32, %kg_tmp32, %kg_bar_target;\n";
        ctx.body << "    setp.lt.u32 %kg_p, %kg_tmp32, 2147483648;\n";
    }
    ctx.body << "    @%kg_p bra " << done_lbl << ";\n";
    ctx.body << "    ld.volatile.shared.u32 %kg_tmp32, [" << ctx.bar_state << " + 4];\n";
    ctx.body << "    setp.ne.u32 %kg_p, %kg_tmp32, 0;\n";
    ctx.body << "    @%kg_p bra " << ctx.safe_exit << ";\n";
    ctx.body << "    setp.eq.u64 %kg_p, %kg_budget, 0;\n";
    ctx.body << "    @%kg_p bra " << wait_lbl << ";\n";
    ctx.body << "    mov.u64 %kg_tmp64, %clock64;\n";
    ctx.body << "    sub.u64 %kg_tmp64, %kg_tmp64, %kg_t0;\n";
    ctx.body << "    setp.gt.u64 %kg_p, %kg_tmp64, %kg_budget;\n";
    ctx.body << "    @%kg_p bra " << bto_lbl << ";\n";
    ctx.body << "    nanosleep.u32 32;\n";
    ctx.body << "    bra " << wait_lbl << ";\n";
    ctx.body << done_lbl << ":\n";
    ctx.body << "    membar.cta;\n";
    if (!st.guard_pred.empty()) ctx.body << skip_lbl << ":\n";

    ctx.cold << bto_lbl << ":\n";
    if (!ctx.ctx_reload_inst.empty()) ctx.cold << ctx.ctx_reload_inst;
    emit_set_local_abort_flags(ctx, ctx.cold);
    if (ctx.use_atomic_free_fault) {
        ctx.cold << "    st.global.u8 [%kg_ctx + " << (ctx_off::FAULT_FLAGS + 4u) << "], 1;\n";
        ctx.cold << "    st.global.u32 [%kg_ctx + " << ctx_off::FAULT_COUNT << "], 1;\n";
    } else {
        ctx.cold << "    atom.global.or.b32 %kg_tmp32, [%kg_ctx + " << ctx_off::FAULT_BITMAP
                 << "], " << KG_FAULT_BARRIER_DIVERGENT << ";\n";
        ctx.cold << "    atom.global.add.u32 %kg_tmp32, [%kg_ctx + " << ctx_off::FAULT_COUNT << "], 1;\n";
    }
    ctx.cold << "    st.global.cg.u32 [%kg_ctx + " << ctx_off::ABORT_FLAG << "], 1;\n";
    ctx.cold << "    bra " << ctx.safe_exit << ";\n";
}

} // namespace kernelguard
