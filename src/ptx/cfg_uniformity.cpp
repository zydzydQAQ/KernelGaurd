#include "sace_internal.hpp"

#include <algorithm>
#include <climits>
#include <queue>

namespace kernelguard {

namespace {

struct PdomInfo {
    bool ok = false;
    int n = 0;
    int words = 0;
    std::vector<std::vector<uint64_t>> pdom;
    bool post_dominates(int a, int b) const {
        return (pdom[b][a / 64] & (1ULL << (a % 64))) != 0;
    }
};

PdomInfo build_pdom_info(const PtxFunction& fn) {
    PdomInfo info;
    int n = static_cast<int>(fn.blocks.size());
    info.n = n;
    if (n <= 0 || n > 4096) return info;

    int exit_node = n;
    std::vector<std::vector<int>> rpred(n + 1);
    std::vector<std::vector<int>> rev_rpred(n + 1);

    for (int u = 0; u < n; ++u) {
        bool block_has_pred_exit = false;
        for (int si = fn.blocks[u].start_stmt; si < fn.blocks[u].end_stmt; ++si) {
            const auto& st = fn.stmts[si];
            if (st.kind == PtxStmtKind::Instruction &&
                (st.is_ret_or_exit || st.is_trap_or_brkpt || st.is_assertfail_call) &&
                !st.guard_pred.empty()) {
                block_has_pred_exit = true;
            }
        }
        if (fn.blocks[u].succs.empty()) {
            rpred[u].push_back(exit_node);
            rev_rpred[exit_node].push_back(u);
        } else {
            for (int v : fn.blocks[u].succs) {
                rpred[u].push_back(v);
                rev_rpred[v].push_back(u);
            }
            if (block_has_pred_exit) {
                rpred[u].push_back(exit_node);
                rev_rpred[exit_node].push_back(u);
            }
        }
    }

    int words = (n + 1 + 63) / 64;
    info.words = words;
    info.pdom.assign(n + 1, std::vector<uint64_t>(words, 0ULL));
    if (n == 1) {
        info.pdom[0][0] |= 1ULL;
        info.pdom[exit_node][exit_node / 64] |= (1ULL << (exit_node % 64));
        info.ok = true;
        return info;
    }

    std::vector<bool> reaches_exit(n + 1, false);
    {
        std::queue<int> q;
        reaches_exit[exit_node] = true;
        q.push(exit_node);
        while (!q.empty()) {
            int cur = q.front();
            q.pop();
            for (int p : rev_rpred[cur]) {
                if (!reaches_exit[p]) {
                    reaches_exit[p] = true;
                    q.push(p);
                }
            }
        }
    }

    for (int u = 0; u < n; ++u) {
        if (reaches_exit[u]) {
            info.pdom[u].assign(words, ~0ULL);
        } else {
            info.pdom[u][u / 64] |= (1ULL << (u % 64));
        }
    }
    info.pdom[exit_node][exit_node / 64] |= (1ULL << (exit_node % 64));

    const int max_iters = std::max(512, n * 4);
    bool changed = true;
    int iter = 0;
    while (changed && iter < max_iters) {
        ++iter;
        changed = false;
        for (int u = n - 1; u >= 0; --u) {
            if (!reaches_exit[u]) continue;
            std::vector<uint64_t> next(words, ~0ULL);
            bool has_out = false;
            bool has_non_exiting_succ = false;
            for (int v : rpred[u]) {
                if (!reaches_exit[v]) {
                    has_non_exiting_succ = true;
                    continue;
                }
                has_out = true;
                for (int w = 0; w < words; ++w) next[w] &= info.pdom[v][w];
            }
            if (!has_out || has_non_exiting_succ) next.assign(words, 0ULL);
            next[u / 64] |= (1ULL << (u % 64));
            if (next != info.pdom[u]) {
                info.pdom[u] = std::move(next);
                changed = true;
            }
        }
    }
    info.ok = !changed;
    return info;
}

template <typename PredUniFn>
std::vector<bool> compute_uniform_blocks_with_pdom(
    const PtxFunction& fn,
    const PdomInfo& pinfo,
    PredUniFn&& is_pred_uniform) {
    int n = static_cast<int>(fn.blocks.size());
    if (n <= 0) return {};
    if (!pinfo.ok || n > 4096) return std::vector<bool>(n, false);

    std::vector<bool> block_uniform(n, true);
    std::vector<bool> has_div_pred_exit(n, false);

    for (int u = 0; u < n; ++u) {
        for (int si = fn.blocks[u].start_stmt; si < fn.blocks[u].end_stmt; ++si) {
            const auto& st = fn.stmts[si];
            if (st.kind == PtxStmtKind::Instruction &&
                (st.is_ret_or_exit || st.is_trap_or_brkpt || st.is_assertfail_call) &&
                !st.guard_pred.empty()) {
                if (!is_pred_uniform(st.guard_pred)) {
                    has_div_pred_exit[u] = true;
                }
            }
        }
    }

    // Strict post-dominance (`nxt != u && post_dominates(nxt, u)`):
    // handles both non-loop diamonds AND 1-block/multi-block divergent loops (marking latch block `u` non-uniform)!
    auto mark_nonuniform_from = [&](int u) {
        std::queue<int> q;
        std::vector<bool> vis(n, false);
        for (int s : fn.blocks[u].succs) {
            if ((s == u || !pinfo.post_dominates(s, u)) && !vis[s]) {
                vis[s] = true;
                q.push(s);
            }
        }
        while (!q.empty()) {
            int cur = q.front();
            q.pop();
            block_uniform[cur] = false;
            for (int nxt : fn.blocks[cur].succs) {
                if ((nxt == u || !pinfo.post_dominates(nxt, u)) && !vis[nxt]) {
                    vis[nxt] = true;
                    q.push(nxt);
                }
            }
        }
    };

    auto mark_all_reachable_nonuniform_from = [&](int u) {
        std::queue<int> q;
        std::vector<bool> vis(n, false);
        for (int s : fn.blocks[u].succs) {
            if (!vis[s]) {
                vis[s] = true;
                q.push(s);
            }
        }
        while (!q.empty()) {
            int cur = q.front();
            q.pop();
            block_uniform[cur] = false;
            for (int nxt : fn.blocks[cur].succs) {
                if (!vis[nxt]) {
                    vis[nxt] = true;
                    q.push(nxt);
                }
            }
        }
    };

    for (int u = 0; u < n; ++u) {
        if (has_div_pred_exit[u]) {
            mark_all_reachable_nonuniform_from(u);
        }
        std::string pred;
        bool is_brx = false;
        bool has_cond_br = false;
        for (int i = fn.blocks[u].end_stmt - 1; i >= fn.blocks[u].start_stmt; --i) {
            if (fn.stmts[i].kind == PtxStmtKind::Instruction && fn.stmts[i].is_branch) {
                pred = fn.stmts[i].guard_pred;
                is_brx = fn.stmts[i].is_brx_idx;
                has_cond_br = (!pred.empty() || is_brx);
                break;
            }
        }
        if (fn.blocks[u].succs.size() < 2 && !(has_cond_br && !fn.blocks[u].succs.empty())) {
            continue;
        }
        if (!is_brx && !pred.empty() && is_pred_uniform(pred)) continue;
        if (!has_cond_br && fn.blocks[u].succs.size() < 2) continue;
        mark_nonuniform_from(u);
    }
    return block_uniform;
}

std::vector<bool> compute_uniform_blocks_impl(
    const PtxFunction& fn,
    const std::unordered_map<std::string, SymbolicExpr>& exprs,
    bool warp_level) {
    PdomInfo pinfo = build_pdom_info(fn);
    return compute_uniform_blocks_with_pdom(fn, pinfo, [&](const std::string& pred) -> bool {
        if (pred.empty()) return false;
        auto it = exprs.find(pred);
        if (it == exprs.end()) return false;
        return warp_level ? it->second.is_warp_uniform : it->second.is_cta_uniform;
    });
}

bool is_uni_special_cta(const std::string& reg) {
    return reg.rfind("%ctaid", 0) == 0 ||
           reg.rfind("%ntid", 0) == 0 ||
           reg.rfind("%nctaid", 0) == 0 ||
           reg == "%gridid" ||
           reg == "%dynamic_smem_size" ||
           reg == "%total_smem_size" ||
           reg == "%nwarpid";
}

bool is_uni_non_uniform_inst(const PtxStmt& st, bool is_entry) {
    if (st.mem.kind == PtxMemKind::Atomic) return true;
    // W1.3 Soundness: conservatively treat all non-.param/.const loads (ld.shared, ld.global,
    // ld.local, generic ld) as non-uniform to prevent racy loads from keeping native bar.sync!
    if (st.mem.kind == PtxMemKind::Load) {
        if (st.mem.space == PtxSpace::Param) {
            return !is_entry; // .func params may vary per thread!
        }
        if (st.mem.space == PtxSpace::Const) {
            return false; // immutable .const; operand uniformity still checked via st.uses
        }
        return true;
    }
    if (st.mem.space == PtxSpace::Local) return true;
    if (st.base_opcode == "cvta") {
        for (const auto& m : st.modifiers) {
            if (m == "local") return true;
        }
    }
    if (st.base_opcode == "shfl" || st.base_opcode == "activemask" ||
        st.base_opcode == "match" || st.base_opcode == "call" ||
        st.base_opcode == "vote" || st.base_opcode == "redux" ||
        st.base_opcode == "elect" || st.base_opcode == "nanosleep" ||
        st.base_opcode == "mma" || st.base_opcode == "wmma" ||
        st.base_opcode == "movmatrix" || st.base_opcode == "ldmatrix" ||
        st.base_opcode == "stmatrix" || st.base_opcode == "wgmma") {
        return true;
    }
    for (const auto& m : st.modifiers) {
        if (m == "volatile" || m == "acquire" || m == "relaxed" || m == "cv" || m == "cg") return true;
    }
    return false;
}

} // namespace

std::vector<bool> compute_cta_uniform_blocks(
    const PtxFunction& fn,
    const std::unordered_map<std::string, SymbolicExpr>& exprs) {
    return compute_uniform_blocks_impl(fn, exprs, /*warp_level=*/false);
}

// W1.3 Soundness: Joint control-dependence + dataflow uniformity fixed point!
// Monotonically propagates non-uniformity from thread-varying special regs, racy loads
// (ld.shared/ld.global/generic), and non-uniform CFG branches/exits back into every
// control-dependent register definition until exact convergence.
void compute_joint_uniformity(
    const PtxFunction& fn,
    std::unordered_map<std::string, bool>& out_cta_uni,
    std::unordered_map<std::string, bool>& out_warp_uni,
    std::vector<bool>& out_block_cta_uni,
    std::vector<bool>& out_block_warp_uni) {
    out_cta_uni.clear();
    out_warp_uni.clear();
    const int n = static_cast<int>(fn.blocks.size());
    out_block_cta_uni.assign(n, false);
    out_block_warp_uni.assign(n, false);
    if (n <= 0) return;

    PdomInfo pinfo = build_pdom_info(fn);
    if (!pinfo.ok || n > 4096) {
        // Fail-Closed: all blocks and defined regs remain non-uniform
        for (const auto& st : fn.stmts) {
            if (st.kind != PtxStmtKind::Instruction) continue;
            for (const auto& d : st.defs) {
                out_cta_uni[d] = false;
                out_warp_uni[d] = false;
            }
        }
        return;
    }

    for (const auto& st : fn.stmts) {
        if (st.kind != PtxStmtKind::Instruction) continue;
        for (const auto& d : st.defs) {
            out_cta_uni[d] = true;
            out_warp_uni[d] = true;
        }
    }
    if (!fn.is_entry) {
        for (const auto& p : fn.params) {
            if (p.is_reg_param && !p.name.empty()) {
                out_cta_uni[p.name] = false;
                out_warp_uni[p.name] = false;
            }
        }
    }

    auto lookup_reg_uni = [&](const std::string& raw, bool warp_level) -> bool {
        std::string s = trim_ws(raw);
        if (!s.empty() && s[0] == '!') s = trim_ws(s.substr(1));
        if (s.empty() || s[0] != '%') return true; // constant or symbol
        if (is_uni_special_cta(s)) return true;
        if (s == "%warpid") return warp_level;
        if (s.rfind("%tid", 0) == 0 || s.rfind("%laneid", 0) == 0 ||
            s.rfind("%lanemask", 0) == 0 || s == "%SP" || s == "%SPL") {
            return false;
        }
        const auto& m = warp_level ? out_warp_uni : out_cta_uni;
        auto it = m.find(s);
        if (it != m.end()) return it->second;
        return false; // unknown special reg (%clock, %globaltimer, %smid, uninit) -> non-uniform!
    };

    out_block_cta_uni.assign(n, true);
    out_block_warp_uni.assign(n, true);

    constexpr int kMaxUniIters = 256;
    bool changed = true;
    int iter = 0;
    while (changed && iter < kMaxUniIters) {
        ++iter;
        changed = false;

        auto next_b_cta = compute_uniform_blocks_with_pdom(
            fn, pinfo, [&](const std::string& p) { return lookup_reg_uni(p, false); });
        auto next_b_warp = compute_uniform_blocks_with_pdom(
            fn, pinfo, [&](const std::string& p) { return lookup_reg_uni(p, true); });
        if (next_b_cta != out_block_cta_uni) {
            out_block_cta_uni = std::move(next_b_cta);
            changed = true;
        }
        if (next_b_warp != out_block_warp_uni) {
            out_block_warp_uni = std::move(next_b_warp);
            changed = true;
        }

        for (int u = 0; u < n; ++u) {
            bool seen_div_cta_exit = false;
            bool seen_div_warp_exit = false;
            const auto& blk = fn.blocks[u];
            for (int si = blk.start_stmt; si < blk.end_stmt; ++si) {
                const auto& st = fn.stmts[si];
                if (st.kind != PtxStmtKind::Instruction) continue;

                if ((st.is_ret_or_exit || st.is_trap_or_brkpt || st.is_assertfail_call) &&
                    !st.guard_pred.empty()) {
                    if (!lookup_reg_uni(st.guard_pred, false)) seen_div_cta_exit = true;
                    if (!lookup_reg_uni(st.guard_pred, true)) seen_div_warp_exit = true;
                }

                if (st.defs.empty()) continue;

                bool u_cta = out_block_cta_uni[u] && !seen_div_cta_exit &&
                             !is_uni_non_uniform_inst(st, fn.is_entry);
                bool u_warp = out_block_warp_uni[u] && !seen_div_warp_exit &&
                              !is_uni_non_uniform_inst(st, fn.is_entry);

                if (!st.guard_pred.empty()) {
                    u_cta &= lookup_reg_uni(st.guard_pred, false);
                    u_warp &= lookup_reg_uni(st.guard_pred, true);
                }
                for (size_t oi = 1; oi < st.operands.size(); ++oi) {
                    if (fn.local_symbols.count(trim_ws(st.operands[oi])) > 0) {
                        u_cta = false;
                        u_warp = false;
                        break;
                    }
                }
                for (const auto& ur : st.uses) {
                    u_cta &= lookup_reg_uni(ur, false);
                    u_warp &= lookup_reg_uni(ur, true);
                }
                for (const auto& d : st.defs) {
                    auto cit = out_cta_uni.find(d);
                    if (cit != out_cta_uni.end() && cit->second && !u_cta) {
                        cit->second = false;
                        changed = true;
                    }
                    auto wit = out_warp_uni.find(d);
                    if (wit != out_warp_uni.end() && wit->second && !u_warp) {
                        wit->second = false;
                        changed = true;
                    }
                }
            }
        }
    }

    if (changed) {
        // Unconverged after iteration cap -> Fail-Closed!
        out_block_cta_uni.assign(n, false);
        out_block_warp_uni.assign(n, false);
        for (auto& kv : out_cta_uni) kv.second = false;
        for (auto& kv : out_warp_uni) kv.second = false;
    }
}

void analyze_function_barriers(
    const PtxFunction& fn,
    const AnalysisConfig& cfg,
    const std::vector<NaturalLoop>& natural_loops,
    const std::unordered_map<std::string, SymbolicExpr>& exprs,
    FunctionAnalysisResult& res,
    bool has_async_warp_abort) {
    auto block_uniform = compute_uniform_blocks_impl(fn, exprs, /*warp_level=*/false);
    auto block_warp_uniform = compute_uniform_blocks_impl(fn, exprs, /*warp_level=*/true);

    const uint64_t req_threads = static_cast<uint64_t>(fn.reqntid[0]) *
                                 static_cast<uint64_t>(std::max(1u, fn.reqntid[1])) *
                                 static_cast<uint64_t>(std::max(1u, fn.reqntid[2]));
    const bool static_full_warps = (fn.reqntid[0] > 0 && (req_threads % 32ULL) == 0ULL);
    const bool static_full_warpgroups128 = (fn.reqntid[0] > 0 && req_threads >= 128ULL && (req_threads % 128ULL) == 0ULL);
    const bool can_use_full_warps_precond = (fn.is_entry && cfg.enable_sace && !static_full_warps);
    const bool can_use_full_wg128_precond = (fn.is_entry && cfg.enable_sace && !static_full_warpgroups128);
    const std::unordered_map<std::string, PtxSharedDecl> empty_shared;

    auto is_full_warp_mask_expr = [&](const std::string& mask_expr) -> bool {
        int64_t mv = 0;
        if (parse_ptx_int64(mask_expr, mv) && (static_cast<uint32_t>(mv) == 0xFFFFFFFFu)) {
            return true;
        }
        auto me = lookup_symbolic_expr(mask_expr, exprs, empty_shared);
        return me.is_const && (static_cast<uint32_t>(me.const_val) == 0xFFFFFFFFu);
    };

    for (const auto& bb : fn.blocks) {
        bool seen_div_cta_exit_in_bb = false;
        bool seen_div_warp_exit_in_bb = false;
        for (int s = bb.start_stmt; s < bb.end_stmt; ++s) {
            const auto& st = fn.stmts[s];
            if (st.kind != PtxStmtKind::Instruction) continue;

            // Track intra-block divergent predicated exit (`@%p_div ret; bar.sync 0;` in same BB!)
            if ((st.is_ret_or_exit || st.is_trap_or_brkpt || st.is_assertfail_call) && !st.guard_pred.empty()) {
                auto pit = exprs.find(st.guard_pred);
                if (pit == exprs.end() || !pit->second.is_cta_uniform) seen_div_cta_exit_in_bb = true;
                if (pit == exprs.end() || !pit->second.is_warp_uniform) seen_div_warp_exit_in_bb = true;
            }

            // W1.5: Warp-level synchronization (`bar.warp.sync mask`):
            // Static proof first: elide soft warp barrier when block & pred are warp-uniform,
            // mask is provably 0xFFFFFFFF, and either .reqntid % 32 == 0 OR host CanonicalCheck
            // FullWarps (ntid % 32 == 0) is enforced (keeping __kg_checked guarded on partial warps!).
            if (st.is_warp_barrier) {
                bool base_warp_uni = !has_async_warp_abort && fn.is_entry &&
                                     block_warp_uniform[bb.id] && !seen_div_warp_exit_in_bb;
                if (base_warp_uni && !st.guard_pred.empty()) {
                    auto pit = exprs.find(st.guard_pred);
                    base_warp_uni = (pit != exprs.end() && pit->second.is_warp_uniform);
                }
                const bool full_mask = is_full_warp_mask_expr(st.warp_barrier_mask_expr);
                if (base_warp_uni && full_mask) {
                    if (static_full_warps) {
                        // Statically proven full warps: zero runtime guard on fast OR checked!
                    } else if (can_use_full_warps_precond) {
                        res.needs_full_warps_precond = true;
                        res.warp_barrier_needs_guard_checked[st.id] = true;
                        res.has_guarded_warp_barrier_checked = true;
                    } else {
                        res.warp_barrier_needs_guard[st.id] = true;
                        res.has_guarded_warp_barrier = true;
                    }
                } else {
                    res.warp_barrier_needs_guard[st.id] = true;
                    res.has_guarded_warp_barrier = true;
                }
                continue;
            }

            // W1.5: Warp collectives (shfl, vote, match, redux, elect, mma, wmma.mma, movmatrix, ldmatrix, stmatrix)
            // and 128-thread warpgroup collectives (wgmma.mma_async):
            // Static proof first (0% overhead when uniform + aligned via .reqntid or precondition);
            // otherwise guard dynamically (or fail closed for divergent 128-thread warpgroup wgmma)!
            if (st.is_warp_collective_op) {
                if (st.mem.is_wgmma) {
                    // Soundness (Hopper sm_90a): wgmma.mma_async is a 128-thread (4-warp) warpgroup collective.
                    // Warp-uniform branches (e.g. (tid.x >> 5) == 0) diverge across the 4 warps of a warpgroup
                    // and CANNOT be guarded by single-warp activemask == 0xFFFFFFFF. Require full CTA-uniform
                    // execution and 128-thread alignment (ntid % 128 == 0, >= 128).
                    bool wgmma_cta_uni = !has_async_warp_abort && fn.is_entry &&
                                         block_uniform[bb.id] && !seen_div_cta_exit_in_bb;
                    if (wgmma_cta_uni && !st.guard_pred.empty()) {
                        auto pit = exprs.find(st.guard_pred);
                        wgmma_cta_uni = (pit != exprs.end() && pit->second.is_cta_uniform);
                    }
                    if (wgmma_cta_uni) {
                        for (const auto& lp : natural_loops) {
                            if (lp.body_blocks.count(bb.id)) {
                                const auto& lbr = fn.stmts[lp.latch_branch_stmt];
                                if (!lbr.guard_pred.empty()) {
                                    auto pit = exprs.find(lbr.guard_pred);
                                    if (pit == exprs.end() || !pit->second.is_cta_uniform) {
                                        wgmma_cta_uni = false;
                                        break;
                                    }
                                }
                            }
                        }
                    }
                    const bool static_bad_reqntid = (fn.reqntid[0] > 0 && !static_full_warpgroups128);
                    if (!wgmma_cta_uni || static_bad_reqntid) {
                        res.has_unsafe_divergent_wgmma = true;
                        res.warp_collective_needs_guard[st.id] = true;
                        res.has_guarded_warp_collective = true;
                    } else if (static_full_warpgroups128) {
                        // Statically proven CTA-uniform + 128-thread warpgroup multiple via .reqntid
                    } else if (can_use_full_wg128_precond) {
                        res.needs_full_warpgroups128_precond = true;
                        res.warp_collective_needs_guard_checked[st.id] = true;
                        res.has_guarded_warp_collective_checked = true;
                    } else {
                        res.warp_collective_needs_guard[st.id] = true;
                        res.has_guarded_warp_collective = true;
                    }
                } else {
                    bool base_warp_uni = !has_async_warp_abort && fn.is_entry &&
                                         block_warp_uniform[bb.id] && !seen_div_warp_exit_in_bb;
                    if (base_warp_uni && !st.guard_pred.empty()) {
                        auto pit = exprs.find(st.guard_pred);
                        base_warp_uni = (pit != exprs.end() && pit->second.is_warp_uniform);
                    }
                    const bool mask_proven_full =
                        !st.warp_collective_has_mask || is_full_warp_mask_expr(st.warp_collective_mask_expr);
                    if (base_warp_uni && mask_proven_full) {
                        if (static_full_warps) {
                            // Proven statically safe: zero dynamic guard!
                        } else if (can_use_full_warps_precond) {
                            res.needs_full_warps_precond = true;
                            res.warp_collective_needs_guard_checked[st.id] = true;
                            res.has_guarded_warp_collective_checked = true;
                        } else {
                            res.warp_collective_needs_guard[st.id] = true;
                            res.has_guarded_warp_collective = true;
                        }
                    } else {
                        res.warp_collective_needs_guard[st.id] = true;
                        res.has_guarded_warp_collective = true;
                    }
                }
            }

            if (!st.is_cta_barrier) continue;
            res.total_barriers++;

            BarrierPlan bp;
            bp.stmt_id = st.id;
            if (st.is_partial_cta_barrier) {
                bp.is_cta_uniform = false;
                bp.is_partial_cta = true;
                int64_t bid = 0;
                if (parse_ptx_int64(st.barrier_id_expr, bid) && bid >= 0 && bid < 16) {
                    bp.partial_bar_id = static_cast<int>(bid);
                }
                bp.partial_count_expr = st.barrier_count_expr;
                bp.reason = st.is_barrier_arrive ? "partial_cta_named_barrier_arrive" : "partial_cta_named_barrier";
                res.soft_barriers_rewritten++;
                res.partial_barriers_rewritten++;
                res.barrier_plans[st.id] = std::move(bp);
                continue;
            }
            if (!fn.is_entry) {
                // Soundness: helper .func may be called from a divergent CTA context -> always demote!
                bp.is_cta_uniform = false;
                bp.reason = "device_func_barrier_conservative_demote";
            } else if (has_async_warp_abort) {
                bp.is_cta_uniform = false;
                bp.reason = "demoted_for_async_watchdog_or_trap_abort";
            } else if (!cfg.enable_static_barrier_proof) {
                bp.is_cta_uniform = false;
                bp.reason = "static_barrier_proof_disabled";
            } else if (!st.guard_pred.empty()) {
                auto pit = exprs.find(st.guard_pred);
                bool p_uni = (pit != exprs.end() && pit->second.is_cta_uniform);
                bp.is_cta_uniform = p_uni && block_uniform[bb.id] && !seen_div_cta_exit_in_bb;
                bp.reason = bp.is_cta_uniform ? "cta_uniform_pred_and_block" : "divergent_predicated_barrier";
            } else if (!block_uniform[bb.id] || seen_div_cta_exit_in_bb) {
                bp.is_cta_uniform = false;
                bp.reason = seen_div_cta_exit_in_bb ? "after_divergent_exit_in_same_block"
                                                    : "control_dependent_on_thread_varying_branch";
            } else {
                bool inside_nonuniform_loop = false;
                for (const auto& lp : natural_loops) {
                    if (lp.body_blocks.count(bb.id)) {
                        const auto& lbr = fn.stmts[lp.latch_branch_stmt];
                        if (!lbr.guard_pred.empty()) {
                            auto pit = exprs.find(lbr.guard_pred);
                            if (pit == exprs.end() || !pit->second.is_cta_uniform) {
                                inside_nonuniform_loop = true;
                                break;
                            }
                        }
                    }
                }
                bp.is_cta_uniform = !inside_nonuniform_loop;
                bp.reason = bp.is_cta_uniform ? "proven_cta_uniform" : "inside_thread_varying_loop";
            }

            if (bp.is_cta_uniform) res.uniform_barriers_kept++;
            else res.soft_barriers_rewritten++;
            res.barrier_plans[st.id] = std::move(bp);
        }
    }

    // Soundness invariant: if ANY native CTA barrier, native/checked-only bar.warp.sync, or
    // native/checked-only warp collective is reachable in the CFG AFTER any soft barrier,
    // guarded bar.warp.sync, or guarded warp collective (which can asynchronously time out/fault
    // and branch a subset of threads/lanes to safe_exit), keeping it native could deadlock or
    // trigger undefined warp behavior. Run exact CFG reachability to a fixed point and demote all!
    if (res.soft_barriers_rewritten > 0 || res.has_guarded_warp_barrier || res.has_guarded_warp_collective) {
        const int n = static_cast<int>(fn.blocks.size());
        bool demote_changed = true;
        while (demote_changed) {
            demote_changed = false;
            std::vector<int> first_async_stmt_in_bb(n, INT_MAX);
            std::vector<bool> bb_fully_reachable_from_async(n, false);
            std::queue<int> q;
            for (const auto& bb : fn.blocks) {
                bool bb_has_async = false;
                for (int s = bb.start_stmt; s < bb.end_stmt; ++s) {
                    const auto& st = fn.stmts[s];
                    if (st.kind != PtxStmtKind::Instruction) continue;
                    bool is_async = (res.warp_barrier_needs_guard.count(st.id) > 0) ||
                                    (res.warp_collective_needs_guard.count(st.id) > 0);
                    if (!is_async && st.is_cta_barrier) {
                        auto bit = res.barrier_plans.find(st.id);
                        if (bit != res.barrier_plans.end() && !bit->second.is_cta_uniform) {
                            is_async = true;
                        }
                    }
                    if (is_async) {
                        if (s < first_async_stmt_in_bb[bb.id]) first_async_stmt_in_bb[bb.id] = s;
                        bb_has_async = true;
                    }
                }
                if (bb_has_async) {
                    for (int nxt : bb.succs) {
                        if (nxt >= 0 && nxt < n && !bb_fully_reachable_from_async[nxt]) {
                            bb_fully_reachable_from_async[nxt] = true;
                            q.push(nxt);
                        }
                    }
                }
            }
            while (!q.empty()) {
                int cur = q.front();
                q.pop();
                for (int nxt : fn.blocks[cur].succs) {
                    if (nxt >= 0 && nxt < n && !bb_fully_reachable_from_async[nxt]) {
                        bb_fully_reachable_from_async[nxt] = true;
                        q.push(nxt);
                    }
                }
            }
            for (const auto& bb : fn.blocks) {
                for (int s = bb.start_stmt; s < bb.end_stmt; ++s) {
                    const auto& st = fn.stmts[s];
                    if (st.kind != PtxStmtKind::Instruction) continue;
                    if (!(bb_fully_reachable_from_async[bb.id] || s > first_async_stmt_in_bb[bb.id])) continue;
                    if (st.is_cta_barrier) {
                        auto bit = res.barrier_plans.find(st.id);
                        if (bit != res.barrier_plans.end() && bit->second.is_cta_uniform) {
                            bit->second.is_cta_uniform = false;
                            bit->second.reason = "demoted_reachable_after_soft_or_warp_barrier";
                            res.uniform_barriers_kept--;
                            res.soft_barriers_rewritten++;
                            demote_changed = true;
                        }
                    }
                    if (st.is_warp_barrier && res.warp_barrier_needs_guard.count(st.id) == 0) {
                        res.warp_barrier_needs_guard[st.id] = true;
                        res.warp_barrier_needs_guard_checked.erase(st.id);
                        res.has_guarded_warp_barrier = true;
                        demote_changed = true;
                    }
                    if (st.is_warp_collective_op && res.warp_collective_needs_guard.count(st.id) == 0) {
                        res.warp_collective_needs_guard[st.id] = true;
                        res.warp_collective_needs_guard_checked.erase(st.id);
                        res.has_guarded_warp_collective = true;
                        demote_changed = true;
                    }
                }
            }
        }
        res.has_guarded_warp_barrier_checked = !res.warp_barrier_needs_guard_checked.empty();
        res.has_guarded_warp_collective_checked = !res.warp_collective_needs_guard_checked.empty();
    }
}

} // namespace kernelguard
