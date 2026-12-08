#include "ptx_analysis_internal.hpp"

#include <algorithm>
#include <climits>
#include <functional>
#include <queue>

namespace kernelguard {

namespace {

// W1.1 Soundness: counted-loop termination and IvFact/S32UpperBound proofs assume
// >= 32-bit integer arithmetic (wrap checked against INT32_MAX). Reject float AND
// sub-32-bit integer ops (.s8/.u8/.b8/.s16/.u16/.b16) or ops lacking a 32/64-bit int type!
bool is_non_32_64_int_loop_op(const PtxStmt& st) {
    bool has_32_or_64_int = false;
    for (const auto& m : st.modifiers) {
        if (m == "f16" || m == "bf16" || m == "f32" || m == "f64" ||
            m == "f16x2" || m == "bf16x2" ||
            m == "s8" || m == "u8" || m == "b8" ||
            m == "s16" || m == "u16" || m == "b16" || m == "pred") {
            return true;
        }
        if (m == "s32" || m == "u32" || m == "b32" ||
            m == "s64" || m == "u64" || m == "b64") {
            has_32_or_64_int = true;
        }
    }
    return !has_32_or_64_int;
}

bool is_reg_32_or_64_int(const PtxFunction& fn, const std::string& reg) {
    if (reg.empty() || reg[0] != '%') return true;
    std::string rt = fn.reg_type_of(reg);
    if (rt.empty()) return true; // special register (e.g. %tid.x)
    return (rt == ".s32" || rt == ".u32" || rt == ".b32" ||
            rt == ".s64" || rt == ".u64" || rt == ".b64");
}

bool stmt_defs_reg(const PtxStmt& st, const std::string& reg) {
    for (const auto& d : st.defs) {
        if (d == reg) return true;
    }
    return false;
}

} // namespace

std::vector<NaturalLoop> detect_natural_loops(const PtxFunction& fn) {
    std::vector<NaturalLoop> loops;
    std::unordered_set<uint64_t> covered_edges;
    auto edge_key = [](int u, int v) -> uint64_t {
        return (static_cast<uint64_t>(static_cast<uint32_t>(u)) << 32) |
               static_cast<uint32_t>(v);
    };

    auto find_last_branch = [&](int bb_id) -> int {
        const auto& bb = fn.blocks[bb_id];
        for (int i = bb.end_stmt - 1; i >= bb.start_stmt; --i) {
            if (fn.stmts[i].kind == PtxStmtKind::Instruction && fn.stmts[i].is_branch) {
                return i;
            }
        }
        return -1;
    };

    std::vector<std::pair<int, int>> fallthrough_backedges;
    for (const auto& bb : fn.blocks) {
        int latch_stmt = find_last_branch(bb.id);

        for (int succ : bb.succs) {
            if (fn.dominates(succ, bb.id)) {
                if (latch_stmt < 0) {
                    // Fall-through back-edge (no branch in bb, e.g. B0: bra B2; B1: ... /* falls into B2 */).
                    // Record for multi-latch & body union; Tarjan SCC will still cover the cycle's branch edge.
                    fallthrough_backedges.emplace_back(bb.id, succ);
                    continue;
                }
                NaturalLoop lp;
                lp.header_block = succ;
                lp.latch_block = bb.id;
                lp.latch_branch_stmt = latch_stmt;
                lp.body_blocks.insert(succ);
                lp.body_blocks.insert(bb.id);

                std::queue<int> q;
                if (bb.id != succ) q.push(bb.id);
                while (!q.empty()) {
                    int cur = q.front();
                    q.pop();
                    for (int p : fn.blocks[cur].preds) {
                        if (lp.body_blocks.insert(p).second) {
                            q.push(p);
                        }
                    }
                }
                covered_edges.insert(edge_key(bb.id, succ));
                loops.push_back(std::move(lp));
            }
        }
    }

    // Soundness: Tarjan SCC detection over residual CFG catches irreducible multi-entry cycles
    // (where no single node dominates the latch) so every cyclic path gets a loop watchdog!
    const int n = static_cast<int>(fn.blocks.size());
    if (n > 0) {
        std::vector<int> index(n, -1), lowlink(n, -1), stk;
        std::vector<bool> on_stack(n, false);
        int cur_idx = 0;
        std::vector<std::vector<int>> sccs;

        std::function<void(int)> strongconnect = [&](int v) {
            index[v] = lowlink[v] = cur_idx++;
            stk.push_back(v);
            on_stack[v] = true;
            for (int w : fn.blocks[v].succs) {
                if (covered_edges.count(edge_key(v, w))) continue;
                if (index[w] == -1) {
                    strongconnect(w);
                    lowlink[v] = std::min(lowlink[v], lowlink[w]);
                } else if (on_stack[w]) {
                    lowlink[v] = std::min(lowlink[v], index[w]);
                }
            }
            if (lowlink[v] == index[v]) {
                std::vector<int> comp;
                while (true) {
                    int w = stk.back();
                    stk.pop_back();
                    on_stack[w] = false;
                    comp.push_back(w);
                    if (w == v) break;
                }
                if (comp.size() >= 2) {
                    sccs.push_back(std::move(comp));
                } else if (comp.size() == 1) {
                    int u = comp[0];
                    for (int w : fn.blocks[u].succs) {
                        if (w == u && !covered_edges.count(edge_key(u, u))) {
                            sccs.push_back(std::move(comp));
                            break;
                        }
                    }
                }
            }
        };

        for (int v = 0; v < n; ++v) {
            if (index[v] == -1) strongconnect(v);
        }

        for (const auto& comp : sccs) {
            std::unordered_set<int> comp_set(comp.begin(), comp.end());
            for (int u : comp) {
                int latch_stmt = find_last_branch(u);
                if (latch_stmt < 0) continue;
                for (int v : fn.blocks[u].succs) {
                    if (comp_set.count(v) && v <= u && !covered_edges.count(edge_key(u, v))) {
                        NaturalLoop lp;
                        lp.header_block = v;
                        lp.latch_block = u;
                        lp.latch_branch_stmt = latch_stmt;
                        lp.body_blocks = comp_set;
                        lp.is_irreducible = true;
                        covered_edges.insert(edge_key(u, v));
                        loops.push_back(std::move(lp));
                    }
                }
            }
        }
    }

    // W1.2 Soundness: detect multi-latch shared-header loops (including fall-through back-edges)!
    // Multiple back-edges targeting the same header_block can advance pointers or skip IV updates
    // on a secondary latch. Mark all such loops `is_multi_latch = true` AND union their body_blocks
    // so dataflow mutation checks (`is_reg_loop_mutated_at`) see mutations across ALL latches!
    auto collect_backedge_body = [&](int latch_bb, int hdr_bb, std::unordered_set<int>& out_body) {
        out_body.insert(hdr_bb);
        out_body.insert(latch_bb);
        std::queue<int> q;
        if (latch_bb != hdr_bb) q.push(latch_bb);
        while (!q.empty()) {
            int cur = q.front();
            q.pop();
            for (int p : fn.blocks[cur].preds) {
                if (out_body.insert(p).second) {
                    q.push(p);
                }
            }
        }
    };

    std::unordered_map<int, std::vector<size_t>> hdr_to_loops;
    for (size_t i = 0; i < loops.size(); ++i) {
        if (loops[i].header_block >= 0) {
            hdr_to_loops[loops[i].header_block].push_back(i);
        }
    }
    std::unordered_map<int, size_t> hdr_ft_count;
    std::unordered_map<int, std::unordered_set<int>> hdr_ft_body;
    for (const auto& ft : fallthrough_backedges) {
        hdr_ft_count[ft.second]++;
        collect_backedge_body(ft.first, ft.second, hdr_ft_body[ft.second]);
    }
    for (const auto& kv : hdr_to_loops) {
        const int hdr = kv.first;
        const size_t ft_n = hdr_ft_count.count(hdr) ? hdr_ft_count[hdr] : 0;
        if (kv.second.size() + ft_n > 1) {
            std::unordered_set<int> merged_body;
            for (size_t idx : kv.second) {
                merged_body.insert(loops[idx].body_blocks.begin(), loops[idx].body_blocks.end());
            }
            if (ft_n > 0) {
                const auto& fb = hdr_ft_body[hdr];
                merged_body.insert(fb.begin(), fb.end());
            }
            for (size_t idx : kv.second) {
                loops[idx].is_multi_latch = true;
                loops[idx].body_blocks = merged_body;
            }
        }
    }
    // Defense-in-depth: mark multi-latch if ANY other predecessor `p != lp.latch_block` of
    // `lp.header_block` is already in `lp.body_blocks` OR dominated by `lp.header_block`
    // (catching any branchless/fall-through secondary latch), and union its body blocks too!
    for (auto& lp : loops) {
        if (lp.header_block >= 0 && lp.header_block < static_cast<int>(fn.blocks.size())) {
            for (int p : fn.blocks[lp.header_block].preds) {
                if (p != lp.latch_block &&
                    (lp.body_blocks.count(p) > 0 || fn.dominates(lp.header_block, p))) {
                    lp.is_multi_latch = true;
                    collect_backedge_body(p, lp.header_block, lp.body_blocks);
                }
            }
        }
    }

    return loops;
}

void analyze_counted_loops(
    const PtxFunction& fn,
    const std::vector<int>& stmt_to_bb,
    const std::unordered_map<std::string, PtxSharedDecl>& shared_map,
    const std::unordered_map<std::string, SetpFact>& pred_defs,
    const std::unordered_map<std::string, int>& reg_is_tid_axis,
    const std::unordered_map<std::string, int>& reg_is_ntid_axis,
    const std::unordered_map<std::string, int>& reg_is_grid_stride_axis,
    const std::unordered_map<std::string, SymbolicExpr>& exprs,
    std::vector<NaturalLoop>& natural_loops,
    std::unordered_map<std::string, IvFact>& iv_facts,
    std::unordered_map<std::string, CoEvolvingIvFact>& co_evolving_ivs,
    std::unordered_map<std::string, LoopPtrIvFact>& loop_ptr_ivs,
    std::unordered_map<std::string, Lockstep2DFact>& lockstep_2d_facts,
    std::unordered_map<std::string, UnrollPtrFact>& unroll_ptr_facts) {

    for (auto& lp : natural_loops) {
        if (lp.is_irreducible || lp.is_multi_latch) continue;
        const auto& br = fn.stmts[lp.latch_branch_stmt];
        if (br.guard_pred.empty() || br.is_brx_idx) continue;

        // Soundness: verify latch branch actually controls continuation to lp.header_block!
        auto tit = fn.label_to_block.find(br.branch_target);
        if (tit == fn.label_to_block.end()) continue;
        int taken_bb = tit->second;
        bool cond_true_continues = false;
        if (taken_bb == lp.header_block) {
            cond_true_continues = !br.guard_negated;
        } else if (lp.latch_block + 1 == lp.header_block && !br.is_unconditional_branch) {
            cond_true_continues = br.guard_negated;
        } else {
            continue;
        }

        // Helper: check if `reg` is used AFTER its in-loop update within the SAME iteration
        auto reg_used_after_update = [&](const std::string& reg, int upd_bb, int upd_sid,
                                         int ignore_sid1, int ignore_sid2) -> bool {
            if (upd_bb < 0 || upd_sid < 0) return true;
            auto stmt_uses_reg = [&](const PtxStmt& s) -> bool {
                if (s.kind != PtxStmtKind::Instruction) return false;
                if (s.id == ignore_sid1 || s.id == ignore_sid2) return false;
                for (const auto& u : s.uses) {
                    if (u == reg) return true;
                }
                if (s.mem.kind != PtxMemKind::None) {
                    if (s.mem.base_reg == reg || s.mem.cp_src_reg == reg || s.mem.cp_mbar_reg == reg) return true;
                }
                return false;
            };
            const auto& ubb = fn.blocks[upd_bb];
            for (int si = ubb.start_stmt; si < ubb.end_stmt; ++si) {
                if (fn.stmts[si].id > upd_sid && stmt_uses_reg(fn.stmts[si])) return true;
            }
            std::queue<int> q;
            std::unordered_set<int> vis;
            for (int nxt : ubb.succs) {
                if (lp.body_blocks.count(nxt) && nxt != lp.header_block && !vis.count(nxt)) {
                    vis.insert(nxt);
                    q.push(nxt);
                }
            }
            while (!q.empty()) {
                int cur = q.front();
                q.pop();
                const auto& cbb = fn.blocks[cur];
                for (int si = cbb.start_stmt; si < cbb.end_stmt; ++si) {
                    if (stmt_uses_reg(fn.stmts[si])) return true;
                }
                for (int nxt : cbb.succs) {
                    if (lp.body_blocks.count(nxt) && nxt != lp.header_block && !vis.count(nxt)) {
                        vis.insert(nxt);
                        q.push(nxt);
                    }
                }
            }
            return false;
        };

        // Soundness (W1.2): a block inside `lp.body_blocks` that can reach itself without
        // passing through `lp.header_block` lies in an inner cycle (natural or irreducible)
        // and may execute multiple times per outer iteration!
        auto is_in_inner_cycle = [&](int check_bb) -> bool {
            if (check_bb == lp.header_block) return false;
            std::unordered_set<int> vis;
            std::queue<int> q;
            for (int nxt : fn.blocks[check_bb].succs) {
                if (nxt == check_bb) return true;
                if (lp.body_blocks.count(nxt) && nxt != lp.header_block && vis.insert(nxt).second) {
                    q.push(nxt);
                }
            }
            while (!q.empty()) {
                int cur = q.front();
                q.pop();
                for (int nxt : fn.blocks[cur].succs) {
                    if (nxt == check_bb) return true;
                    if (lp.body_blocks.count(nxt) && nxt != lp.header_block && vis.insert(nxt).second) {
                        q.push(nxt);
                    }
                }
            }
            return false;
        };

        auto in_nested_inner_loop_fn = [&](int check_bb) -> bool {
            if (is_in_inner_cycle(check_bb)) return true;
            for (const auto& other : natural_loops) {
                if (&other == &lp) continue;
                if (other.is_irreducible && other.body_blocks.count(check_bb)) {
                    return true;
                }
                if (other.header_block != lp.header_block &&
                    lp.body_blocks.count(other.header_block) &&
                    other.body_blocks.count(check_bb)) {
                    return true;
                }
            }
            return false;
        };

        auto reg_is_loop_invar = [&](const std::string& r) -> bool {
            if (r.empty() || r[0] != '%') return true;
            for (const auto& s_chk : fn.stmts) {
                if (s_chk.kind == PtxStmtKind::Instruction && stmt_defs_reg(s_chk, r) &&
                    lp.body_blocks.count(stmt_to_bb[s_chk.id])) {
                    return false;
                }
            }
            return true;
        };

        // Detect NVCC unroll-by-S main-loop pointer induction (Shapes U1 contiguous + U2 strided-col chain)
        auto detect_unroll_main_ptrs = [&](int bound_p, int64_t unroll_S) {
            if (bound_p < 0 || unroll_S < 2 || unroll_S > 16 || (unroll_S & (unroll_S - 1)) != 0) return;
            auto is_valid_esc = [](int64_t esc) {
                return esc == 1 || esc == 2 || esc == 4 || esc == 8 || esc == 16;
            };
            auto dom_before = [&](int b1, int s1, int b2, int s2) {
                if (b1 < 0 || b2 < 0) return false;
                return (b1 == b2) ? (s1 < s2) : fn.dominates(b1, b2);
            };
            auto find_single_fn_def = [&](const std::string& r) -> const PtxStmt* {
                const PtxStmt* d = nullptr;
                for (const auto& s_u : fn.stmts) {
                    if (s_u.kind != PtxStmtKind::Instruction || !stmt_defs_reg(s_u, r)) continue;
                    if (d) return nullptr;
                    d = &s_u;
                }
                return d;
            };
            for (int bb_id : lp.body_blocks) {
                if (in_nested_inner_loop_fn(bb_id)) continue;
                const auto& blk = fn.blocks[bb_id];
                for (int si = blk.start_stmt; si < blk.end_stmt; ++si) {
                    const auto& cs = fn.stmts[si];
                    if (cs.kind != PtxStmtKind::Instruction || !cs.guard_pred.empty() ||
                        cs.base_opcode != "add" || is_non_32_64_int_loop_op(cs) ||
                        cs.operands.size() < 3 || cs.defs.empty()) continue;
                    const std::string& p = cs.defs[0];
                    if (!fn.dominates(bb_id, lp.latch_block)) continue;

                    // Verify p has exact 1 in-loop def (cs) and exact 1 dominating out-of-loop def (s_init)
                    int p_in = 0, p_out = 0, p_init_bb = -1, p_init_sid = -1;
                    for (const auto& s2 : fn.stmts) {
                        if (s2.kind != PtxStmtKind::Instruction || !stmt_defs_reg(s2, p)) continue;
                        int s2bb = stmt_to_bb[s2.id];
                        if (lp.body_blocks.count(s2bb)) ++p_in;
                        else { ++p_out; p_init_bb = s2bb; p_init_sid = s2.id; }
                    }
                    if (p_in != 1 || p_out != 1 || p_init_bb < 0 || p_init_sid < 0) continue;
                    if (!fn.dominates(p_init_bb, lp.header_block)) continue;
                    const auto& s_init = fn.stmts[p_init_sid];
                    if (!s_init.guard_pred.empty() || is_non_32_64_int_loop_op(s_init)) continue;
                    if (reg_used_after_update(p, bb_id, cs.id, -1, -1)) continue;

                    std::string op1 = trim_ws(cs.operands[1]);
                    std::string op2 = trim_ws(cs.operands[2]);

                    // Shape U1: contiguous row pointer `add.s64 p, p, S * elem_scale`
                    if (op1 == p) {
                        auto se = lookup_symbolic_expr(op2, exprs, shared_map);
                        if (se.is_const && se.const_val > 0 && (se.const_val % unroll_S == 0)) {
                            int64_t esc = se.const_val / unroll_S;
                            if (!is_valid_esc(esc)) continue;
                            // U1a: s_init is `add p, ParamPtr(base), row_bytes`
                            if (s_init.base_opcode == "add" && s_init.operands.size() >= 3) {
                                auto ia = lookup_symbolic_expr(s_init.operands[1], exprs, shared_map);
                                auto ib = lookup_symbolic_expr(s_init.operands[2], exprs, shared_map);
                                auto try_u1a = [&](const SymbolicExpr& bp, const SymbolicExpr& ro) -> bool {
                                    if (bp.prov != RegProvenanceKind::ParamPtr || !bp.is_exact_const_offset ||
                                        bp.byte_offset != 0 || bp.param_index < 0) return false;
                                    if (ro.stride_param_index != bound_p || ro.index_scale != esc ||
                                        ro.byte_offset != 0) return false;
                                    bool is_row2d = ro.is_2d_index && ro.col_reg.empty() &&
                                                    ro.row_const_shift == 0 && !ro.row_reg.empty() &&
                                                    reg_is_loop_invar(ro.row_reg);
                                    bool is_divmul = !ro.div_mul_num_reg.empty() &&
                                                     reg_is_loop_invar(ro.div_mul_num_reg);
                                    if (!is_row2d && !is_divmul) return false;
                                    UnrollPtrFact uf;
                                    uf.loop_header = lp.header_block;
                                    uf.is_strided_col = false;
                                    uf.ptr_param_index = bp.param_index;
                                    uf.bound_param_index = bound_p;
                                    uf.stride_param_index = bound_p;
                                    uf.unroll_S = unroll_S;
                                    uf.elem_scale = esc;
                                    if (is_row2d) uf.row_reg = ro.row_reg;
                                    if (is_divmul) uf.div_mul_num_reg = ro.div_mul_num_reg;
                                    uf.update_stmt_id = cs.id;
                                    uf.offset_align_mult = std::min(bp.offset_align_mult, ro.known_align_mult);
                                    uf.uses_32bit_byte_offset = ro.uses_32bit_byte_offset;
                                    unroll_ptr_facts[p] = std::move(uf);
                                    return true;
                                };
                                if (try_u1a(ia, ib) || try_u1a(ib, ia)) continue;
                            }
                            // U1b: s_init is `mov p, ParamPtr(base)` and in-loop `add q, p, row_bytes`
                            if (s_init.base_opcode == "mov" && s_init.operands.size() >= 2) {
                                auto bp = lookup_symbolic_expr(s_init.operands[1], exprs, shared_map);
                                if (bp.prov == RegProvenanceKind::ParamPtr && bp.is_exact_const_offset &&
                                    bp.byte_offset == 0 && bp.param_index >= 0) {
                                    for (int qbb : lp.body_blocks) {
                                        if (in_nested_inner_loop_fn(qbb)) continue;
                                        const auto& qblk = fn.blocks[qbb];
                                        for (int qi = qblk.start_stmt; qi < qblk.end_stmt; ++qi) {
                                            const auto& qs = fn.stmts[qi];
                                            if (qs.kind != PtxStmtKind::Instruction || !qs.guard_pred.empty() ||
                                                qs.base_opcode != "add" || is_non_32_64_int_loop_op(qs) ||
                                                qs.operands.size() < 3 || qs.defs.empty()) continue;
                                            const std::string& q = qs.defs[0];
                                            if (q == p || find_single_fn_def(q) != &qs) continue;
                                            std::string qo1 = trim_ws(qs.operands[1]);
                                            std::string qo2 = trim_ws(qs.operands[2]);
                                            std::string ro_tok;
                                            if (qo1 == p) ro_tok = qo2;
                                            else if (qo2 == p) ro_tok = qo1;
                                            else continue;
                                            if (!reg_is_loop_invar(ro_tok)) continue;
                                            auto ro = lookup_symbolic_expr(ro_tok, exprs, shared_map);
                                            if (ro.stride_param_index != bound_p || ro.index_scale != esc ||
                                                ro.byte_offset != 0) continue;
                                            bool is_row2d = ro.is_2d_index && ro.col_reg.empty() &&
                                                            ro.row_const_shift == 0 && !ro.row_reg.empty() &&
                                                            reg_is_loop_invar(ro.row_reg);
                                            bool is_divmul = !ro.div_mul_num_reg.empty() &&
                                                             reg_is_loop_invar(ro.div_mul_num_reg);
                                            if (!is_row2d && !is_divmul) continue;
                                            UnrollPtrFact uf;
                                            uf.loop_header = lp.header_block;
                                            uf.is_strided_col = false;
                                            uf.ptr_param_index = bp.param_index;
                                            uf.bound_param_index = bound_p;
                                            uf.stride_param_index = bound_p;
                                            uf.unroll_S = unroll_S;
                                            uf.elem_scale = esc;
                                            if (is_row2d) uf.row_reg = ro.row_reg;
                                            if (is_divmul) uf.div_mul_num_reg = ro.div_mul_num_reg;
                                            uf.needs_inloop_row_add = true;
                                            uf.update_stmt_id = cs.id;
                                            uf.offset_align_mult = std::min(bp.offset_align_mult, ro.known_align_mult);
                                            uf.uses_32bit_byte_offset = ro.uses_32bit_byte_offset;
                                            unroll_ptr_facts[q] = std::move(uf);
                                        }
                                    }
                                    continue;
                                }
                            }
                        }
                    }

                    // Shape U2: chained S-step strided column pointer
                    //   `p_1 = p + stride; ...; p_{S-1} = p_{S-2} + stride; p = p_{S-1} + stride;`
                    auto try_u2 = [&](const std::string& prev_r, const std::string& stride_r) -> bool {
                        if (prev_r.empty() || prev_r[0] != '%' || prev_r == p) return false;
                        if (stride_r.empty() || stride_r[0] != '%' || !reg_is_loop_invar(stride_r)) return false;
                        auto st_e = lookup_symbolic_expr(stride_r, exprs, shared_map);
                        if (st_e.scaled_param_index < 0 || !is_valid_esc(st_e.scaled_param_bytes)) return false;
                        const int stride_M = st_e.scaled_param_index;
                        const int64_t esc = st_e.scaled_param_bytes;

                        // Walk back S - 1 single-def unpredicated adds of the exact same stride_r
                        std::vector<std::string> chain(static_cast<size_t>(unroll_S));
                        std::string cur = prev_r;
                        int next_bb = bb_id;
                        int next_sid = cs.id;
                        for (int64_t step_i = unroll_S - 1; step_i >= 1; --step_i) {
                            const PtxStmt* sd = find_single_fn_def(cur);
                            if (!sd || !sd->guard_pred.empty() || sd->base_opcode != "add" ||
                                is_non_32_64_int_loop_op(*sd) || sd->operands.size() < 3) return false;
                            int sdbb = stmt_to_bb[sd->id];
                            if (!lp.body_blocks.count(sdbb) || in_nested_inner_loop_fn(sdbb)) return false;
                            if (!dom_before(sdbb, sd->id, next_bb, next_sid)) return false;
                            std::string a1 = trim_ws(sd->operands[1]);
                            std::string a2 = trim_ws(sd->operands[2]);
                            std::string parent;
                            if (a2 == stride_r) parent = a1;
                            else if (a1 == stride_r) parent = a2;
                            else return false;
                            chain[static_cast<size_t>(step_i)] = cur;
                            cur = parent;
                            next_bb = sdbb;
                            next_sid = sd->id;
                        }
                        if (cur != p) return false;
                        chain[0] = p;

                        // Verify s_init is `add p, ParamPtr(base), col_off`
                        if (s_init.base_opcode != "add" || s_init.operands.size() < 3) return false;
                        auto ia = lookup_symbolic_expr(s_init.operands[1], exprs, shared_map);
                        auto ib = lookup_symbolic_expr(s_init.operands[2], exprs, shared_map);
                        auto match_col_init = [&](const SymbolicExpr& bp, const SymbolicExpr& co,
                                                  int& out_ptr_p, std::string& out_col,
                                                  uint32_t& out_align, bool& out_u32) -> bool {
                            if (bp.prov != RegProvenanceKind::ParamPtr || !bp.is_exact_const_offset ||
                                bp.byte_offset != 0 || bp.param_index < 0) return false;
                            if (co.index_reg.empty() || co.is_2d_index || co.index_scale != esc ||
                                co.byte_offset != 0 || !reg_is_loop_invar(co.index_reg)) return false;
                            out_ptr_p = bp.param_index;
                            out_col = co.index_reg;
                            out_align = std::min(bp.offset_align_mult, std::min(co.known_align_mult, low_pow2_factor(esc)));
                            out_u32 = co.uses_32bit_byte_offset;
                            return true;
                        };
                        int ptr_p = -1;
                        std::string col_r;
                        uint32_t aln = 1u;
                        bool u32off = false;
                        if (!match_col_init(ia, ib, ptr_p, col_r, aln, u32off) &&
                            !match_col_init(ib, ia, ptr_p, col_r, aln, u32off)) {
                            return false;
                        }
                        for (int64_t j = 0; j < unroll_S; ++j) {
                            UnrollPtrFact uf;
                            uf.loop_header = lp.header_block;
                            uf.is_strided_col = true;
                            uf.ptr_param_index = ptr_p;
                            uf.bound_param_index = bound_p;
                            uf.stride_param_index = stride_M;
                            uf.unroll_S = unroll_S;
                            uf.elem_scale = esc;
                            uf.chain_step = j;
                            uf.col_reg = col_r;
                            uf.update_stmt_id = cs.id;
                            uf.offset_align_mult = aln;
                            uf.uses_32bit_byte_offset = u32off;
                            unroll_ptr_facts[chain[static_cast<size_t>(j)]] = std::move(uf);
                        }
                        return true;
                    };
                    if (!try_u2(op1, op2)) try_u2(op2, op1);
                }
            }
        };

        auto pit = pred_defs.find(br.guard_pred);
        if (pit == pred_defs.end()) continue;
        const auto& f = pit->second;
        if (f.def_stmt < 0 || f.def_stmt >= static_cast<int>(fn.stmts.size()) ||
            is_non_32_64_int_loop_op(fn.stmts[f.def_stmt])) {
            continue;
        }

        bool is_upward_lt = false;
        bool is_exact_ne = false;
        bool is_downward_gt0 = false;
        std::string iv_cand, bound_cand;

        if (cond_true_continues) {
            if (f.cmp == "lt" || f.cmp == "lo") { iv_cand = f.lhs; bound_cand = f.rhs; is_upward_lt = true; }
            else if (f.cmp == "gt" || f.cmp == "hi") { iv_cand = f.rhs; bound_cand = f.lhs; is_upward_lt = true; }
            else if (f.cmp == "ne") { iv_cand = f.lhs; bound_cand = f.rhs; is_exact_ne = true; }
        } else {
            if (f.cmp == "ge" || f.cmp == "hs") { iv_cand = f.lhs; bound_cand = f.rhs; is_upward_lt = true; }
            else if (f.cmp == "le" || f.cmp == "ls") { iv_cand = f.rhs; bound_cand = f.lhs; is_upward_lt = true; }
            else if (f.cmp == "eq") { iv_cand = f.lhs; bound_cand = f.rhs; is_exact_ne = true; }
        }

        if (!is_upward_lt && !is_exact_ne) {
            int64_t z = 1;
            if (cond_true_continues && (f.cmp == "gt" || f.cmp == "ne") && parse_ptx_int64(f.rhs, z) && z == 0) {
                iv_cand = f.lhs;
                is_downward_gt0 = true;
            } else if (!cond_true_continues && (f.cmp == "le" || f.cmp == "eq") && parse_ptx_int64(f.rhs, z) && z == 0) {
                iv_cand = f.lhs;
                is_downward_gt0 = true;
            }
        }
        if (iv_cand.empty()) continue;
        if (!is_reg_32_or_64_int(fn, iv_cand) || !is_reg_32_or_64_int(fn, bound_cand)) continue;

        // Handle LLVM/Triton shifted loop latch comparison:
        //   add.s32 %r_cmp, %r_iv, C_bias; setp.lt.s32 %p, %r_cmp, %bound;
        // Trace back single-def in-loop shifted comparison register to the true loop IV `%r_iv`.
        const int latch_setp_id = f.def_stmt;
        int shifted_cmp_stmt_id = -1;
        int64_t iv_cmp_bias = 0;
        bool unwrapped_u64_to_u32_cmp = false;
        {
            int cmp_in_defs = 0;
            int cmp_out_defs = 0;
            std::string shifted_src;
            int64_t shifted_bias = 0;
            int shifted_sid = -1;
            bool shifted_ok = false;
            bool cvt_narrow_ok = false;
            for (const auto& s_sh : fn.stmts) {
                if (s_sh.kind != PtxStmtKind::Instruction || !stmt_defs_reg(s_sh, iv_cand)) continue;
                int sbb = stmt_to_bb[s_sh.id];
                if (lp.body_blocks.count(sbb)) {
                    ++cmp_in_defs;
                    if (s_sh.guard_pred.empty() && s_sh.base_opcode == "add" &&
                        !is_non_32_64_int_loop_op(s_sh) && s_sh.operands.size() >= 3) {
                        std::string o1 = trim_ws(s_sh.operands[1]);
                        int64_t bval = 0;
                        if (!o1.empty() && o1[0] == '%' && o1 != iv_cand &&
                            parse_ptx_int64(s_sh.operands[2], bval) && std::abs(bval) <= 4096) {
                            shifted_src = o1;
                            shifted_bias = bval;
                            shifted_sid = s_sh.id;
                            shifted_ok = true;
                        }
                    } else if (is_exact_ne && s_sh.guard_pred.empty() && s_sh.base_opcode == "cvt" &&
                               s_sh.operands.size() >= 2 && s_sh.modifiers.size() >= 2 &&
                               (s_sh.modifiers[0] == "u32" || s_sh.modifiers[0] == "s32" || s_sh.modifiers[0] == "b32") &&
                               (s_sh.modifiers[1] == "u64" || s_sh.modifiers[1] == "s64" || s_sh.modifiers[1] == "b64")) {
                        std::string o1 = trim_ws(s_sh.operands[1]);
                        if (!o1.empty() && o1[0] == '%' && o1 != iv_cand) {
                            shifted_src = o1;
                            shifted_bias = 0;
                            shifted_sid = s_sh.id;
                            cvt_narrow_ok = true;
                        }
                    }
                } else {
                    ++cmp_out_defs;
                }
            }
            if (cmp_in_defs == 1 && cmp_out_defs == 0 && (shifted_ok || cvt_narrow_ok)) {
                int sh_bb = stmt_to_bb[shifted_sid];
                bool doms_setp = (f.def_bb >= 0) &&
                                 ((sh_bb == f.def_bb) ? (shifted_sid < f.def_stmt) : fn.dominates(sh_bb, f.def_bb));
                if (doms_setp && fn.dominates(sh_bb, lp.latch_block)) {
                    iv_cand = shifted_src;
                    iv_cmp_bias = shifted_bias;
                    shifted_cmp_stmt_id = shifted_sid;
                    unwrapped_u64_to_u32_cmp = cvt_narrow_ok;
                }
            }
        }

        // Pattern 2b: NVCC unroll-by-S shifted-from-zero counter:
        //   `r_neg = (P & (S-1)) - P` (loop-invariant), `r_iv = 0`, `r_iv += S`, `r_cmp = r_neg + r_iv`, `while (r_cmp != 0)`
        //   with dominating pre-header guard proving `P >= S`!
        if (is_exact_ne) {
            auto b0 = lookup_symbolic_expr(bound_cand, exprs, shared_map);
            if (b0.is_const && b0.const_val == 0) {
                int c_in = 0, c_out = 0;
                const PtxStmt* s_cmp_add = nullptr;
                for (const auto& s_c : fn.stmts) {
                    if (s_c.kind != PtxStmtKind::Instruction || !stmt_defs_reg(s_c, iv_cand)) continue;
                    if (lp.body_blocks.count(stmt_to_bb[s_c.id])) { ++c_in; s_cmp_add = &s_c; }
                    else ++c_out;
                }
                const bool cmp_add_doms =
                    s_cmp_add != nullptr &&
                    fn.dominates(stmt_to_bb[s_cmp_add->id], lp.latch_block) &&
                    (f.def_bb >= 0) &&
                    ((stmt_to_bb[s_cmp_add->id] == f.def_bb)
                         ? (s_cmp_add->id < f.def_stmt)
                         : fn.dominates(stmt_to_bb[s_cmp_add->id], f.def_bb));
                if (c_in == 1 && c_out == 0 && cmp_add_doms && s_cmp_add->guard_pred.empty() &&
                    s_cmp_add->base_opcode == "add" && !is_non_32_64_int_loop_op(*s_cmp_add) &&
                    s_cmp_add->operands.size() >= 3) {
                    auto find_unique_def = [&](const std::string& r) -> const PtxStmt* {
                        if (r.empty() || r[0] != '%') return nullptr;
                        const PtxStmt* found = nullptr;
                        for (const auto& su : fn.stmts) {
                            if (su.kind != PtxStmtKind::Instruction || !stmt_defs_reg(su, r)) continue;
                            if (found) return nullptr;
                            found = &su;
                        }
                        return (found && found->guard_pred.empty()) ? found : nullptr;
                    };
                    auto is_param_reg = [&](const std::string& r, int& out_p) -> bool {
                        if (!find_unique_def(r)) return false;
                        auto it = exprs.find(r);
                        if (it != exprs.end() && it->second.bound_param_index >= 0) {
                            out_p = it->second.bound_param_index;
                            return true;
                        }
                        return false;
                    };
                    auto try_pair = [&](const std::string& r_neg, const std::string& r_iv) -> bool {
                        const PtxStmt* s_neg = find_unique_def(r_neg);
                        if (!s_neg || lp.body_blocks.count(stmt_to_bb[s_neg->id]) ||
                            !fn.dominates(stmt_to_bb[s_neg->id], lp.header_block) ||
                            s_neg->base_opcode != "sub" || is_non_32_64_int_loop_op(*s_neg) ||
                            s_neg->operands.size() < 3) return false;
                        int iv_in = 0, iv_out = 0, iv_upd_bb = -1;
                        int64_t S = 0;
                        bool all_out_zero = true, has_dom_init = false;
                        for (const auto& si : fn.stmts) {
                            if (si.kind != PtxStmtKind::Instruction || !stmt_defs_reg(si, r_iv)) continue;
                            int sbb = stmt_to_bb[si.id];
                            if (lp.body_blocks.count(sbb)) {
                                ++iv_in;
                                iv_upd_bb = sbb;
                                int64_t stp = 0;
                                if (si.guard_pred.empty() && si.base_opcode == "add" && !is_non_32_64_int_loop_op(si) &&
                                    si.operands.size() >= 3 && trim_ws(si.operands[1]) == r_iv &&
                                    parse_ptx_int64(si.operands[2], stp) && stp >= 2 && stp <= 16 &&
                                    (stp & (stp - 1)) == 0) {
                                    S = stp;
                                }
                            } else {
                                ++iv_out;
                                int64_t z = -1;
                                if (!si.guard_pred.empty() || si.base_opcode != "mov" || is_non_32_64_int_loop_op(si) ||
                                    si.operands.size() < 2 || !parse_ptx_int64(si.operands[1], z) || z != 0) {
                                    all_out_zero = false;
                                }
                                if (fn.dominates(sbb, lp.header_block)) has_dom_init = true;
                            }
                        }
                        if (iv_in != 1 || iv_out < 1 || !all_out_zero || !has_dom_init || S == 0 ||
                            iv_upd_bb < 0 || !fn.dominates(iv_upd_bb, lp.latch_block)) return false;
                        int P = -1;
                        if (!is_param_reg(trim_ws(s_neg->operands[2]), P)) return false;
                        // Find unique reaching def of r_rem at s_neg (allows r_rem to be reused as epilogue counter later!)
                        std::string r_rem = trim_ws(s_neg->operands[1]);
                        int neg_bb = stmt_to_bb[s_neg->id];
                        const PtxStmt* s_rem = nullptr;
                        std::unordered_set<int> other_rem_bbs;
                        for (const auto& sr : fn.stmts) {
                            if (sr.kind != PtxStmtKind::Instruction || !stmt_defs_reg(sr, r_rem)) continue;
                            int sbb = stmt_to_bb[sr.id];
                            bool doms_neg = (sbb == neg_bb) ? (sr.id < s_neg->id) : fn.dominates(sbb, neg_bb);
                            if (doms_neg && sr.guard_pred.empty() && sr.base_opcode == "and" &&
                                !is_non_32_64_int_loop_op(sr) && sr.operands.size() >= 3) {
                                s_rem = &sr;
                            } else {
                                other_rem_bbs.insert(sbb);
                            }
                        }
                        if (!s_rem) return false;
                        int rem_bb = stmt_to_bb[s_rem->id];
                        bool clobbered = false;
                        for (const auto& sr : fn.stmts) {
                            if (sr.kind != PtxStmtKind::Instruction || &sr == s_rem || !stmt_defs_reg(sr, r_rem)) continue;
                            int sbb = stmt_to_bb[sr.id];
                            if (sbb == rem_bb && sr.id > s_rem->id && (rem_bb != neg_bb || sr.id < s_neg->id)) clobbered = true;
                            if (sbb == neg_bb && sbb != rem_bb && sr.id < s_neg->id) clobbered = true;
                        }
                        if (!clobbered && rem_bb != neg_bb && !other_rem_bbs.empty()) {
                            std::queue<int> bq;
                            std::unordered_set<int> bvis;
                            for (int pr : fn.blocks[neg_bb].preds) {
                                if (pr != rem_bb && bvis.insert(pr).second) bq.push(pr);
                            }
                            while (!bq.empty() && !clobbered) {
                                int cur = bq.front(); bq.pop();
                                if (other_rem_bbs.count(cur)) { clobbered = true; break; }
                                for (int pr : fn.blocks[cur].preds) {
                                    if (pr != rem_bb && bvis.insert(pr).second) bq.push(pr);
                                }
                            }
                        }
                        if (clobbered) return false;
                        int p_r = -1;
                        int64_t m_r = 0;
                        bool rem_ok = (is_param_reg(trim_ws(s_rem->operands[1]), p_r) && p_r == P &&
                                       parse_ptx_int64(s_rem->operands[2], m_r) && m_r == S - 1) ||
                                      (is_param_reg(trim_ws(s_rem->operands[2]), p_r) && p_r == P &&
                                       parse_ptx_int64(s_rem->operands[1], m_r) && m_r == S - 1);
                        if (!rem_ok) return false;
                        // Verify dominating P >= S pre-header guard
                        auto is_p_minus_1 = [&](const std::string& r) -> bool {
                            const PtxStmt* sd = find_unique_def(r);
                            if (!sd || sd->operands.size() < 3) return false;
                            int p1 = -1; int64_t cv = 0;
                            if (sd->base_opcode == "add" && is_param_reg(trim_ws(sd->operands[1]), p1) &&
                                p1 == P && parse_ptx_int64(sd->operands[2], cv) &&
                                (cv == -1 || static_cast<uint32_t>(cv) == 0xFFFFFFFFu)) return true;
                            if (sd->base_opcode == "sub" && is_param_reg(trim_ws(sd->operands[1]), p1) &&
                                p1 == P && parse_ptx_int64(sd->operands[2], cv) && cv == 1) return true;
                            return false;
                        };
                        bool has_ge_S = false, has_ge_1 = false, has_u_pm1 = false;
                        auto chk = [&](const std::string& raw_p, bool t_dom) {
                            auto pit = pred_defs.find(raw_p);
                            if (pit == pred_defs.end()) return;
                            const auto& pf = pit->second;
                            int64_t cv = 0;
                            if (!pf.is_unsigned) {
                                int rp = -1; int64_t lb = -1;
                                if (t_dom) {
                                    if ((pf.cmp == "ge" || pf.cmp == "hs") && is_param_reg(pf.lhs, rp) && rp == P && parse_ptx_int64(pf.rhs, cv)) lb = cv;
                                    else if ((pf.cmp == "gt" || pf.cmp == "hi") && is_param_reg(pf.lhs, rp) && rp == P && parse_ptx_int64(pf.rhs, cv)) lb = cv + 1;
                                } else {
                                    if ((pf.cmp == "lt" || pf.cmp == "lo") && is_param_reg(pf.lhs, rp) && rp == P && parse_ptx_int64(pf.rhs, cv)) lb = cv;
                                    else if ((pf.cmp == "le" || pf.cmp == "ls") && is_param_reg(pf.lhs, rp) && rp == P && parse_ptx_int64(pf.rhs, cv)) lb = cv + 1;
                                }
                                if (lb >= S) has_ge_S = true;
                                if (lb >= 1) has_ge_1 = true;
                            } else {
                                if (!t_dom && (pf.cmp == "lt" || pf.cmp == "lo") && is_p_minus_1(pf.lhs) && parse_ptx_int64(pf.rhs, cv) && cv >= S - 1) has_u_pm1 = true;
                                else if (t_dom && (pf.cmp == "ge" || pf.cmp == "hs") && is_p_minus_1(pf.lhs) && parse_ptx_int64(pf.rhs, cv) && cv >= S - 1) has_u_pm1 = true;
                            }
                        };
                        for (const auto& bd : fn.blocks) {
                            if (bd.succs.size() != 2 || lp.body_blocks.count(bd.id)) continue;
                            int bi = -1;
                            for (int si = bd.end_stmt - 1; si >= bd.start_stmt; --si) {
                                if (fn.stmts[si].kind == PtxStmtKind::Instruction && fn.stmts[si].is_branch) { bi = si; break; }
                            }
                            if (bi < 0) continue;
                            const auto& br = fn.stmts[bi];
                            if (br.guard_pred.empty()) continue;
                            auto tit = fn.label_to_block.find(br.branch_target);
                            if (tit == fn.label_to_block.end()) continue;
                            int t_bb = tit->second, f_bb = bd.id + 1;
                            if (f_bb >= static_cast<int>(fn.blocks.size())) continue;
                            if (fn.blocks[t_bb].preds.size() == 1 && fn.dominates(t_bb, lp.header_block)) chk(br.guard_pred, !br.guard_negated);
                            if (fn.blocks[f_bb].preds.size() == 1 && fn.dominates(f_bb, lp.header_block)) chk(br.guard_pred, br.guard_negated);
                        }
                        if (has_ge_S || (has_ge_1 && has_u_pm1)) {
                            lp.iv_reg = r_iv;
                            lp.iv_finite_param_upper = P;
                            lp.iv_step = S;
                            lp.iv_init_s32_ub = s32_ub_const(0);
                            lp.has_host_finite_precond = true;
                            detect_unroll_main_ptrs(P, S);
                            return true;
                        }
                        return false;
                    };
                    if (try_pair(trim_ws(s_cmp_add->operands[1]), trim_ws(s_cmp_add->operands[2])) ||
                        try_pair(trim_ws(s_cmp_add->operands[2]), trim_ws(s_cmp_add->operands[1]))) {
                        continue;
                    }
                }
            }
        }

        // Helper for LLVM/Triton 2-step phi-copy update: `add tmp, iv, step; ...; mov iv, tmp;`
        auto find_single_loop_add_src = [&](const std::string& tmp_reg, const std::string& target_iv,
                                            std::string& out_step_op, int& out_add_bb) -> bool {
            int t_defs = 0;
            bool ok = false;
            out_add_bb = -1;
            for (const auto& s_t : fn.stmts) {
                if (s_t.kind != PtxStmtKind::Instruction || !stmt_defs_reg(s_t, tmp_reg)) continue;
                ++t_defs;
                int sbb = stmt_to_bb[s_t.id];
                if (lp.body_blocks.count(sbb) && s_t.guard_pred.empty() &&
                    s_t.base_opcode == "add" && !is_non_32_64_int_loop_op(s_t) &&
                    s_t.operands.size() >= 3 && trim_ws(s_t.operands[1]) == target_iv) {
                    out_step_op = trim_ws(s_t.operands[2]);
                    out_add_bb = sbb;
                    ok = true;
                }
            }
            return t_defs == 1 && ok;
        };

        bool init_ok = false;
        S32UpperBound init_s32_ub;
        std::string init_src = iv_cand;
        bool init_is_const = false;
        int64_t init_const_val = 0;
        bool init_cta_uni = true;
        bool update_ok = false;
        int update_bb = -1;
        int update_stmt_id = -1;
        int phi_add_bb = -1;
        bool update_is_shr = false;
        bool update_shr_unsigned = false;
        int64_t shr_amt = 1;
        bool update_is_shl = false;
        int64_t shl_amt = 0;
        bool update_is_pos_const_step = false;
        bool update_is_neg_const_step = false;
        bool update_is_pos_uniform_step = false;
        bool update_is_ntid_step = false;
        int grid_stride_step_axis = -1;
        int64_t step_const = 0;
        int64_t step_max_bound = 0;
        int in_loop_defs = 0;
        int out_loop_defs = 0;
        int init_bb = -1;
        int init_stmt_id = -1;
        bool bound_mutated_in_loop = false;

        // Soundness: recognize bit-exact 32->64->32 roundtrip of `iv_cand` inside the loop body:
        //   cvt.{s64,u64}.{s32,u32} %rd_w, iv_cand; ... cvt.{u32,s32,b32}.{u64,s64,b64} %r_n, %rd_w;
        // Both defs must be single-def, unpredicated, and dominate the IV update statement.
        auto is_iv_self_or_roundtrip = [&](const std::string& op_r, int upd_bb_id, int upd_sid) -> bool {
            if (op_r == iv_cand) return true;
            if (op_r.empty() || op_r[0] != '%') return false;
            auto is_32_tok = [](const std::string& m) { return m == "u32" || m == "s32" || m == "b32"; };
            auto is_64_tok = [](const std::string& m) { return m == "u64" || m == "s64" || m == "b64"; };
            auto dom_stmt = [&](int dbb, int dsid, int tbb, int tsid) {
                if (dbb < 0 || tbb < 0) return false;
                return (dbb == tbb) ? (dsid < tsid) : fn.dominates(dbb, tbb);
            };
            int n_defs = 0, n_bb = -1, n_sid = -1;
            std::string wide_r;
            for (const auto& s1 : fn.stmts) {
                if (s1.kind != PtxStmtKind::Instruction || !stmt_defs_reg(s1, op_r)) continue;
                ++n_defs;
                if (s1.guard_pred.empty() && s1.base_opcode == "cvt" && s1.operands.size() >= 2 &&
                    s1.modifiers.size() >= 2 && is_32_tok(s1.modifiers[0]) && is_64_tok(s1.modifiers[1])) {
                    wide_r = trim_ws(s1.operands[1]);
                    n_bb = stmt_to_bb[s1.id];
                    n_sid = s1.id;
                }
            }
            if (n_defs != 1 || wide_r.empty() || wide_r[0] != '%' || !lp.body_blocks.count(n_bb) ||
                !dom_stmt(n_bb, n_sid, upd_bb_id, upd_sid)) {
                return false;
            }
            int w_defs = 0, w_bb = -1, w_sid = -1;
            bool w_ok = false;
            for (const auto& s2 : fn.stmts) {
                if (s2.kind != PtxStmtKind::Instruction || !stmt_defs_reg(s2, wide_r)) continue;
                ++w_defs;
                if (s2.guard_pred.empty() && s2.base_opcode == "cvt" && s2.operands.size() >= 2 &&
                    s2.modifiers.size() >= 2 && is_64_tok(s2.modifiers[0]) && is_32_tok(s2.modifiers[1]) &&
                    trim_ws(s2.operands[1]) == iv_cand) {
                    w_bb = stmt_to_bb[s2.id];
                    w_sid = s2.id;
                    w_ok = true;
                }
            }
            return w_defs == 1 && w_ok && lp.body_blocks.count(w_bb) && dom_stmt(w_bb, w_sid, n_bb, n_sid);
        };

        int bound_total_defs = 0;
        bool bound_only_param_ld = true;
        if (!bound_cand.empty() && bound_cand[0] == '%') {
            for (const auto& s_chk : fn.stmts) {
                if (s_chk.kind != PtxStmtKind::Instruction) continue;
                for (const auto& dr : s_chk.defs) {
                    if (dr == bound_cand) {
                        ++bound_total_defs;
                        if (!(s_chk.base_opcode == "ld" && s_chk.mem.space == PtxSpace::Param && s_chk.guard_pred.empty())) {
                            bound_only_param_ld = false;
                        }
                    }
                }
            }
        }

        for (const auto& st : fn.stmts) {
            if (st.kind != PtxStmtKind::Instruction || st.defs.empty()) continue;
            int bb = stmt_to_bb[st.id];
            if (!bound_cand.empty() && bound_cand[0] == '%' && lp.body_blocks.count(bb)) {
                for (const auto& dr : st.defs) {
                    if (dr == bound_cand && !(bound_total_defs == 1 && bound_only_param_ld)) {
                        bound_mutated_in_loop = true;
                    }
                }
            }
            if (!stmt_defs_reg(st, iv_cand)) continue;
            if (!lp.body_blocks.count(bb)) {
                out_loop_defs++;
                init_bb = bb;
                init_stmt_id = st.id;
                if (!st.guard_pred.empty()) { init_ok = false; continue; }
                if (st.base_opcode == "mov" && st.operands.size() >= 2 && !is_non_32_64_int_loop_op(st)) {
                    std::string msrc = trim_ws(st.operands[1]);
                    if (!msrc.empty() && msrc[0] == '%') init_src = msrc;
                    auto se = lookup_symbolic_expr(st.operands[1], exprs, shared_map);
                    if (se.is_const && se.const_val >= 0 && se.const_val < (1LL << 31)) {
                        init_ok = true;
                        init_s32_ub = s32_ub_const(static_cast<uint64_t>(se.const_val));
                        init_is_const = true;
                        init_const_val = se.const_val;
                        init_cta_uni = true;
                    } else if (se.is_known_nonneg) {
                        init_ok = true;
                        init_s32_ub = se.s32_ub;
                        init_cta_uni = se.is_cta_uniform;
                    } else if (se.s32_ub.valid) {
                        init_ok = true;
                        init_s32_ub = se.s32_ub;
                        init_cta_uni = se.is_cta_uniform;
                    }
                } else if (!is_non_32_64_int_loop_op(st)) {
                    // For multi-def IVs (e.g. grid-stride `mad.lo.s32 %i, %ctaid.x, %ntid.x, %tid.x`),
                    // `exprs[iv_cand]` may have been conservatively cleared; reconstruct `s32_ub` from init operands!
                    auto it = exprs.find(iv_cand);
                    if (it != exprs.end() && (it->second.is_known_nonneg || it->second.s32_ub.valid)) {
                        init_ok = true;
                        init_s32_ub = it->second.s32_ub;
                        init_cta_uni = it->second.is_cta_uniform;
                    } else if (st.base_opcode == "mad" && st.operands.size() >= 4) {
                        auto ea = lookup_symbolic_expr(st.operands[1], exprs, shared_map);
                        auto eb = lookup_symbolic_expr(st.operands[2], exprs, shared_map);
                        auto ec = lookup_symbolic_expr(st.operands[3], exprs, shared_map);
                        if (ea.s32_ub.valid && eb.s32_ub.valid && ec.s32_ub.valid) {
                            S32UpperBound prod = s32_ub_mul(ea.s32_ub, eb.s32_ub);
                            S32UpperBound sum = prod.valid ? s32_ub_add(prod, ec.s32_ub) : S32UpperBound{};
                            if (sum.valid) {
                                init_ok = true;
                                init_s32_ub = sum;
                                init_cta_uni = ea.is_cta_uniform && eb.is_cta_uniform && ec.is_cta_uniform;
                            }
                        }
                    } else if (st.base_opcode == "add" && st.operands.size() >= 3) {
                        auto ea = lookup_symbolic_expr(st.operands[1], exprs, shared_map);
                        auto eb = lookup_symbolic_expr(st.operands[2], exprs, shared_map);
                        if (ea.s32_ub.valid && eb.s32_ub.valid) {
                            S32UpperBound sum = s32_ub_add(ea.s32_ub, eb.s32_ub);
                            if (sum.valid) {
                                init_ok = true;
                                init_s32_ub = sum;
                                init_cta_uni = ea.is_cta_uniform && eb.is_cta_uniform;
                            }
                        }
                    } else if (st.base_opcode == "mul" && st.operands.size() >= 3) {
                        auto ea = lookup_symbolic_expr(st.operands[1], exprs, shared_map);
                        auto eb = lookup_symbolic_expr(st.operands[2], exprs, shared_map);
                        if (ea.s32_ub.valid && eb.s32_ub.valid) {
                            S32UpperBound prod = s32_ub_mul(ea.s32_ub, eb.s32_ub);
                            if (prod.valid) {
                                init_ok = true;
                                init_s32_ub = prod;
                                init_cta_uni = ea.is_cta_uniform && eb.is_cta_uniform;
                            }
                        }
                    } else if (st.base_opcode == "shl" && st.operands.size() >= 3) {
                        auto ea = lookup_symbolic_expr(st.operands[1], exprs, shared_map);
                        auto eb = lookup_symbolic_expr(st.operands[2], exprs, shared_map);
                        if (ea.s32_ub.valid && eb.is_const && eb.const_val >= 0 && eb.const_val <= 30) {
                            S32UpperBound sc = s32_ub_scale(ea.s32_ub, 1ULL << eb.const_val);
                            if (sc.valid) {
                                init_ok = true;
                                init_s32_ub = sc;
                                init_cta_uni = ea.is_cta_uniform;
                            }
                        }
                    }
                }
            } else {
                in_loop_defs++;
                update_bb = bb;
                update_stmt_id = st.id;
                if (!st.guard_pred.empty() || is_non_32_64_int_loop_op(st)) { update_ok = false; continue; }
                if (st.base_opcode == "add" && st.operands.size() >= 3 &&
                    is_iv_self_or_roundtrip(trim_ws(st.operands[1]), bb, st.id)) {
                    std::string op2 = trim_ws(st.operands[2]);
                    if (op2 == iv_cand && trim_ws(st.operands[1]) == iv_cand) {
                        // `add.s32 s, s, s` is `s *= 2` (`shl 1`) common in reduction loops!
                        update_ok = true;
                        update_is_shl = true;
                        shl_amt = 1;
                    } else {
                        auto se = lookup_symbolic_expr(st.operands[2], exprs, shared_map);
                        if (se.is_const && se.const_val > 0 && se.const_val < (1LL << 30)) {
                            update_ok = true;
                            update_is_pos_const_step = true;
                            step_const = se.const_val;
                            step_max_bound = se.const_val;
                        } else if (se.is_const && se.const_val < 0 && -se.const_val <= 16 &&
                                   ((-se.const_val) & ((-se.const_val) - 1)) == 0) {
                            update_ok = true;
                            update_is_neg_const_step = true;
                            step_const = -se.const_val;
                            step_max_bound = step_const;
                        } else if (reg_is_ntid_axis.count(op2) > 0) {
                            update_ok = true;
                            update_is_pos_uniform_step = true;
                            update_is_ntid_step = true;
                            step_max_bound = 1024;
                        } else if (reg_is_grid_stride_axis.count(op2) > 0) {
                            update_ok = true;
                            update_is_pos_uniform_step = true;
                            grid_stride_step_axis = reg_is_grid_stride_axis.at(op2);
                            step_max_bound = 0;
                        } else if (se.has_const_range && se.min_val > 0 && se.max_val < (1LL << 30) && se.is_cta_uniform) {
                            update_ok = true;
                            update_is_pos_uniform_step = true;
                            step_max_bound = se.max_val;
                        }
                    }
                } else if (st.base_opcode == "sub" && st.operands.size() >= 3 &&
                           trim_ws(st.operands[1]) == iv_cand) {
                    auto se = lookup_symbolic_expr(st.operands[2], exprs, shared_map);
                    if (se.is_const && se.const_val >= 1 && se.const_val <= 16 &&
                        (se.const_val & (se.const_val - 1)) == 0) {
                        update_ok = true;
                        update_is_neg_const_step = true;
                        step_const = se.const_val;
                        step_max_bound = step_const;
                    }
                } else if (st.base_opcode == "shr" && st.operands.size() >= 3 &&
                           trim_ws(st.operands[1]) == iv_cand) {
                    int64_t sh = 0;
                    if (parse_ptx_int64(st.operands[2], sh) && sh >= 1 && sh <= 16) {
                        update_ok = true;
                        update_is_shr = true;
                        shr_amt = sh;
                        update_shr_unsigned = (!st.modifiers.empty() &&
                                               (st.modifiers[0] == "u32" || st.modifiers[0] == "b32" ||
                                                st.modifiers[0] == "u64" || st.modifiers[0] == "b64"));
                    }
                } else if (st.base_opcode == "mov" && st.operands.size() >= 2) {
                    std::string step_op;
                    std::string msrc = trim_ws(st.operands[1]);
                    if (!msrc.empty() && msrc[0] == '%' && msrc != iv_cand &&
                        find_single_loop_add_src(msrc, iv_cand, step_op, phi_add_bb)) {
                        auto se = lookup_symbolic_expr(step_op, exprs, shared_map);
                        if (se.is_const && se.const_val > 0 && se.const_val < (1LL << 30)) {
                            update_ok = true;
                            update_is_pos_const_step = true;
                            step_const = se.const_val;
                            step_max_bound = se.const_val;
                        } else if (reg_is_ntid_axis.count(step_op) > 0) {
                            update_ok = true;
                            update_is_pos_uniform_step = true;
                            update_is_ntid_step = true;
                            step_max_bound = 1024;
                        } else if (reg_is_grid_stride_axis.count(step_op) > 0) {
                            update_ok = true;
                            update_is_pos_uniform_step = true;
                            grid_stride_step_axis = reg_is_grid_stride_axis.at(step_op);
                            step_max_bound = 0;
                        }
                    }
                } else if (st.base_opcode == "shl" && st.operands.size() >= 3 &&
                           trim_ws(st.operands[1]) == iv_cand) {
                    int64_t sh = 0;
                    if (parse_ptx_int64(st.operands[2], sh) && sh >= 1 && sh <= 14) {
                        update_ok = true;
                        update_is_shl = true;
                        shl_amt = sh;
                    }
                }
            }
        }

        // Soundness: IV update MUST dominate the loop latch (cannot hide behind a conditional branch inside the loop!)
        if (!update_ok || in_loop_defs != 1 || out_loop_defs != 1 ||
            bound_mutated_in_loop || !fn.dominates(init_bb, lp.header_block) ||
            update_bb < 0 || !fn.dominates(update_bb, lp.latch_block) ||
            (phi_add_bb >= 0 && !fn.dominates(phi_add_bb, update_bb))) {
            continue;
        }
        const bool is_unroll_zero_cand =
            is_exact_ne && iv_cmp_bias == 0 && (update_is_pos_const_step || update_is_neg_const_step) &&
            step_const >= 1 && step_const <= 16 && (step_const & (step_const - 1)) == 0;
        if (!init_ok && !(is_downward_gt0 && update_is_shr && update_shr_unsigned) && !is_unroll_zero_cand) {
            continue;
        }

        lp.iv_init_bb = init_bb;
        lp.iv_update_bb = update_bb;
        lp.iv_init_src = init_src;
        lp.iv_init_is_const = init_is_const;
        if (init_is_const) lp.iv_init = init_const_val;
        lp.iv_bound_reg = bound_cand;
        lp.iv_init_s32_ub = init_s32_ub;

        // Soundness: check if `reg` is used AFTER its in-loop update within the SAME iteration
        // (modify-before-use pattern: e.g. `add i, i, 4; st.shared [i], x; setp.lt i, 64;`).
        auto used_after_update_in_loop = [&](const std::string& reg, int upd_bb, int upd_sid,
                                             int ignore_sid1, int ignore_sid2) -> bool {
            if (upd_bb < 0 || upd_sid < 0) return true;
            auto stmt_uses_reg = [&](const PtxStmt& s) -> bool {
                if (s.kind != PtxStmtKind::Instruction) return false;
                if (s.id == ignore_sid1 || s.id == ignore_sid2) return false;
                for (const auto& u : s.uses) {
                    if (u == reg) return true;
                }
                if (s.mem.kind != PtxMemKind::None) {
                    if (s.mem.base_reg == reg || s.mem.cp_src_reg == reg || s.mem.cp_mbar_reg == reg) return true;
                }
                return false;
            };
            const auto& ubb = fn.blocks[upd_bb];
            for (int si = ubb.start_stmt; si < ubb.end_stmt; ++si) {
                if (fn.stmts[si].id > upd_sid && stmt_uses_reg(fn.stmts[si])) return true;
            }
            std::queue<int> q;
            std::unordered_set<int> vis;
            for (int nxt : ubb.succs) {
                if (lp.body_blocks.count(nxt) && nxt != lp.header_block && !vis.count(nxt)) {
                    vis.insert(nxt);
                    q.push(nxt);
                }
            }
            while (!q.empty()) {
                int cur = q.front();
                q.pop();
                const auto& cbb = fn.blocks[cur];
                for (int si = cbb.start_stmt; si < cbb.end_stmt; ++si) {
                    if (stmt_uses_reg(fn.stmts[si])) return true;
                }
                for (int nxt : cbb.succs) {
                    if (lp.body_blocks.count(nxt) && nxt != lp.header_block && !vis.count(nxt)) {
                        vis.insert(nxt);
                        q.push(nxt);
                    }
                }
            }
            return false;
        };

        const bool iv_used_after_upd = used_after_update_in_loop(
            iv_cand, update_bb, update_stmt_id, latch_setp_id, shifted_cmp_stmt_id);

        auto bound_coevolving_shared_ptrs = [&](int64_t max_trips) {
            if (max_trips <= 0 || max_trips > 4096) return;
            for (int bb_id : lp.body_blocks) {
                if (in_nested_inner_loop_fn(bb_id)) continue;
                const auto& bb = fn.blocks[bb_id];
                for (int si = bb.start_stmt; si < bb.end_stmt; ++si) {
                    const auto& st = fn.stmts[si];
                    if (st.kind != PtxStmtKind::Instruction || st.base_opcode != "add" ||
                        is_non_32_64_int_loop_op(st) || st.operands.size() < 3 || st.defs.empty() || !st.guard_pred.empty()) continue;
                    const std::string& r = st.defs[0];
                    if (r == iv_cand || trim_ws(st.operands[1]) != r) continue;
                    int64_t pstep = 0;
                    if (!parse_ptx_int64(st.operands[2], pstep) || pstep <= 0 || pstep >= (1LL << 30)) continue;

                    int in_defs = 0;
                    int out_defs = 0;
                    int r_init_bb = -1;
                    SymbolicExpr init_e;
                    bool found_init = false;
                    for (const auto& s2 : fn.stmts) {
                        if (s2.kind != PtxStmtKind::Instruction || !stmt_defs_reg(s2, r)) continue;
                        int s2_bb = stmt_to_bb[s2.id];
                        if (lp.body_blocks.count(s2_bb)) {
                            ++in_defs;
                        } else {
                            ++out_defs;
                            r_init_bb = s2_bb;
                            if (!s2.guard_pred.empty()) { found_init = false; continue; }
                            if (s2.base_opcode == "add" && s2.operands.size() >= 3 && !is_non_32_64_int_loop_op(s2)) {
                                auto ea = lookup_symbolic_expr(s2.operands[1], exprs, shared_map);
                                auto eb = lookup_symbolic_expr(s2.operands[2], exprs, shared_map);
                                if (ea.prov == RegProvenanceKind::SharedSymbol && eb.is_const && ea.has_const_range) {
                                    init_e = ea;
                                    init_e.min_val += eb.const_val;
                                    init_e.max_val += eb.const_val;
                                    init_e.known_align_mult = std::min(ea.known_align_mult, low_pow2_factor(eb.const_val));
                                    found_init = true;
                                }
                            } else if (s2.base_opcode == "mov" && s2.operands.size() >= 2 && !is_non_32_64_int_loop_op(s2)) {
                                auto ea = lookup_symbolic_expr(s2.operands[1], exprs, shared_map);
                                if (ea.prov == RegProvenanceKind::SharedSymbol && ea.has_const_range) {
                                    init_e = ea;
                                    found_init = true;
                                }
                            }
                        }
                    }
                    if (in_defs == 1 && out_defs == 1 && found_init && fn.dominates(r_init_bb, lp.header_block)) {
                        const bool ptr_used_after_upd = used_after_update_in_loop(r, bb_id, st.id, -1, -1);
                        const int64_t step_mult = ptr_used_after_upd ? max_trips : (max_trips - 1);
                        if (init_e.max_val <= 0x7FFFFFFFLL && step_mult <= (0x7FFFFFFFLL - init_e.max_val) / pstep) {
                            IvFact pf;
                            pf.is_nonneg = (init_e.min_val >= 0);
                            pf.has_const_range = true;
                            pf.min_val = init_e.min_val;
                            pf.max_val = init_e.max_val + step_mult * pstep;
                            pf.known_align_mult = std::min(init_e.known_align_mult, low_pow2_factor(pstep));
                            pf.prov = init_e.prov;
                            pf.addr_form = init_e.addr_form;
                            pf.symbol_name = init_e.symbol_name;
                            iv_facts[r] = pf;
                        }
                    }
                }
            }
        };

        // 1. Downward bit-shift reduction loops: `for (s = init; s > 0; s >>= sh)` (<= 32/64 iters)
        if (is_downward_gt0 && update_is_shr && (update_shr_unsigned || init_ok)) {
            lp.has_proven_finite_bound = true;
            lp.iv_is_shl_or_shr = true;
            lp.iv_reg = iv_cand;
            lp.iv_init = init_is_const ? init_const_val : 64;
            const int64_t s_amt = std::max<int64_t>(1, shr_amt);
            if (init_is_const && init_const_val > 0 && init_const_val <= 65536) {
                int64_t v = init_const_val, t = 0;
                while (v > 0 && t < 64) { v >>= s_amt; ++t; }
                lp.iv_exact_const_trips = std::max<int64_t>(1, t);
            } else if (reg_is_ntid_axis.count(init_src) > 0) {
                int64_t v = 1024, t = 0;
                while (v > 0 && t < 64) { v >>= s_amt; ++t; }
                lp.iv_exact_const_trips = std::max<int64_t>(1, t);
            }
            IvFact ivf;
            ivf.is_nonneg = true;
            ivf.is_cta_uniform = init_cta_uni;
            if (init_is_const && init_const_val > 0 && init_const_val <= 65536) {
                ivf.has_const_range = true;
                ivf.min_val = 0;
                ivf.max_val = init_const_val;
            }
            iv_facts[iv_cand] = ivf;
            continue;
        }

        // 2. Upward power-of-2 doubling reduction loops: `for (s = 1; s < blockDim.x / bound; s <<= sh)`
        if (is_upward_lt && update_is_shl && init_is_const && init_const_val > 0 && init_const_val <= 65536) {
            auto be = lookup_symbolic_expr(bound_cand, exprs, shared_map);
            const bool bound_is_ntid = (reg_is_ntid_axis.count(bound_cand) > 0);
            if ((bound_is_ntid && init_const_val <= 1023) ||
                (be.is_const && be.const_val > init_const_val && be.const_val <= 65536)) {
                lp.has_proven_finite_bound = true;
                lp.iv_is_shl_or_shr = true;
                lp.iv_reg = iv_cand;
                lp.iv_init = init_const_val;
                int64_t lim_excl = be.is_const ? be.const_val : 1024;
                int64_t v = init_const_val, t = 0;
                const int64_t s_amt = std::max<int64_t>(1, shl_amt);
                while (v < lim_excl && t < 64) { v <<= s_amt; ++t; }
                lp.iv_exact_const_trips = std::max<int64_t>(1, t);
                IvFact ivf;
                ivf.is_nonneg = true;
                ivf.has_const_range = true;
                ivf.min_val = init_const_val;
                int64_t base_max = be.is_const ? (be.const_val - 1) : 1023;
                ivf.max_val = iv_used_after_upd ? (base_max << shl_amt) : base_max;
                ivf.is_cta_uniform = init_cta_uni;
                iv_facts[iv_cand] = ivf;
                continue;
            } else if (be.bound_param_index >= 0 && shl_amt == 1) {
                lp.iv_reg = iv_cand;
                lp.iv_param_upper = be.bound_param_index;
                lp.iv_finite_param_upper = be.bound_param_index;
                lp.has_host_finite_precond = true;
                lp.iv_is_shl_or_shr = true;
                IvFact ivf;
                ivf.is_nonneg = true;
                // Do NOT grant bound_param_index here unconditionally; Stage 2 requires entry guard!
                ivf.is_cta_uniform = init_cta_uni;
                iv_facts[iv_cand] = ivf;
                continue;
            }
        }

        if (is_exact_ne && init_is_const && update_is_pos_const_step && iv_cmp_bias == 0) {
            auto be = lookup_symbolic_expr(bound_cand, exprs, shared_map);
            const bool cvt_range_ok = !unwrapped_u64_to_u32_cmp ||
                                      (init_const_val >= 0 && be.const_val <= 0x7FFFFFFFLL);
            if (be.is_const && cvt_range_ok && be.const_val > init_const_val &&
                ((be.const_val - init_const_val) % step_const == 0)) {
                int64_t trips = (be.const_val - init_const_val) / step_const;
                if (trips > 0 && trips <= 4096) {
                    lp.has_proven_finite_bound = true;
                    lp.iv_reg = iv_cand;
                    lp.iv_init = init_const_val;
                    lp.iv_step = step_const;
                    lp.iv_has_const_upper = true;
                    lp.iv_const_upper = be.const_val;

                    IvFact ivf;
                    ivf.is_nonneg = (init_const_val >= 0);
                    ivf.has_const_range = true;
                    ivf.min_val = init_const_val;
                    ivf.max_val = iv_used_after_upd ? be.const_val : (be.const_val - step_const);
                    ivf.is_cta_uniform = init_cta_uni;
                    ivf.known_align_mult = std::min(low_pow2_factor(init_const_val), low_pow2_factor(step_const));
                    iv_facts[iv_cand] = ivf;
                    bound_coevolving_shared_ptrs(trips);
                    continue;
                }
            }
        }

        // NVCC/LLVM unroll-by-S remainder epilogue & zero-terminated counters:
        //   (A) Remainder epilogue down-counter: `cnt = x & M` (M in [1, 4095]), dominating `cnt != 0`, `cnt -= 1`, `while (cnt != 0)`
        //   (B) Unroll-by-S (S in {2,4,8,16}) zero-terminated counter:
        //       Down-counter: `cnt = P - (P & (S-1))` (or `P & -S`), `cnt -= S`, `while (cnt != 0)`
        //       Up-counter:   `cnt = (P & (S-1)) - P`,               `cnt += S`, `while (cnt != 0)`
        //       Requires dominating pre-header guard proving `P >= S`!
        if (is_unroll_zero_cand && init_stmt_id >= 0 && init_stmt_id < static_cast<int>(fn.stmts.size())) {
            auto be = lookup_symbolic_expr(bound_cand, exprs, shared_map);
            if (be.is_const && be.const_val == 0) {
                auto find_unique_def = [&](const std::string& r) -> const PtxStmt* {
                    if (r.empty() || r[0] != '%') return nullptr;
                    const PtxStmt* found = nullptr;
                    for (const auto& s_u : fn.stmts) {
                        if (s_u.kind != PtxStmtKind::Instruction || !stmt_defs_reg(s_u, r)) continue;
                        if (found) return nullptr;
                        found = &s_u;
                    }
                    return (found && found->guard_pred.empty()) ? found : nullptr;
                };
                // Sound unique reaching definition at `(target_bb, target_sid)`:
                // handles NVCC register reuse in post-loop epilogues (e.g. `%r31 = K & 3` before main loop,
                // later decremented `add %r31, %r31, -1` in the post-loop epilogue block that cannot reach `target_bb`!).
                auto find_unique_reaching_def_at = [&](const std::string& r, int target_bb, int target_sid) -> const PtxStmt* {
                    if (r.empty() || r[0] != '%' || target_bb < 0) return nullptr;
                    std::vector<const PtxStmt*> defs;
                    for (const auto& s_u : fn.stmts) {
                        if (s_u.kind == PtxStmtKind::Instruction && stmt_defs_reg(s_u, r)) {
                            defs.push_back(&s_u);
                        }
                    }
                    if (defs.empty()) return nullptr;
                    if (defs.size() == 1) {
                        const PtxStmt* d = defs[0];
                        int dbb = stmt_to_bb[d->id];
                        bool dom = (dbb == target_bb) ? (d->id < target_sid) : fn.dominates(dbb, target_bb);
                        return (dom && d->guard_pred.empty()) ? d : nullptr;
                    }
                    // Find unique unpredicated dominating def `best` in same BB (< target_sid) or strictly dominating target_bb
                    const PtxStmt* best = nullptr;
                    int best_bb = -1;
                    for (const PtxStmt* d : defs) {
                        int dbb = stmt_to_bb[d->id];
                        if (dbb == target_bb) {
                            if (d->id < target_sid) {
                                if (!best || d->id > best->id) { best = d; best_bb = dbb; }
                            }
                        } else if (fn.dominates(dbb, target_bb)) {
                            if (!best || (best_bb != target_bb && fn.dominates(best_bb, dbb)) ||
                                (best_bb == dbb && d->id > best->id)) {
                                best = d;
                                best_bb = dbb;
                            }
                        }
                    }
                    if (!best || !best->guard_pred.empty()) return nullptr;
                    // Reverse BFS from target_bb's predecessors stopping at best_bb to verify NO other def can reach target_bb
                    std::vector<uint8_t> vis(fn.blocks.size(), 0);
                    std::queue<int> bq;
                    if (best_bb != target_bb) {
                        for (int p : fn.blocks[target_bb].preds) {
                            if (p != best_bb && !vis[p]) { vis[p] = 1; bq.push(p); }
                        }
                        while (!bq.empty()) {
                            int cur = bq.front(); bq.pop();
                            for (int p : fn.blocks[cur].preds) {
                                if (p != best_bb && !vis[p]) { vis[p] = 1; bq.push(p); }
                            }
                        }
                    }
                    for (const PtxStmt* d : defs) {
                        if (d == best) continue;
                        int dbb = stmt_to_bb[d->id];
                        if (dbb == target_bb) {
                            if (d->id < target_sid && (best_bb != target_bb || d->id > best->id)) return nullptr;
                            if (vis[target_bb]) return nullptr;
                        } else if (dbb == best_bb) {
                            if (d->id > best->id) return nullptr;
                        } else if (vis[dbb]) {
                            return nullptr;
                        }
                    }
                    return best;
                };
                // (A) Constant-masked down-counter (`cnt = x & M`, M in [1, 4095], `cnt != 0` preheader, `cnt -= 1`)
                if (update_is_neg_const_step && step_const == 1) {
                    const PtxStmt* s_init = &fn.stmts[init_stmt_id];
                    int64_t max_mask = -1;
                    if (s_init->base_opcode == "and" && s_init->operands.size() >= 3) {
                        int64_t cv = 0;
                        if (parse_ptx_int64(s_init->operands[2], cv) && cv >= 1 && cv <= 4095) max_mask = cv;
                        else if (parse_ptx_int64(s_init->operands[1], cv) && cv >= 1 && cv <= 4095) max_mask = cv;
                    }
                    if (max_mask >= 1) {
                        bool has_nz = false;
                        auto check_nz = [&](const std::string& raw_p, bool pred_true_means_dom, int br_bb) {
                            auto pit = pred_defs.find(raw_p);
                            if (pit == pred_defs.end()) return;
                            const auto& pf = pit->second;
                            // Soundness: the `cnt != 0` comparison & branch MUST occur strictly AFTER `cnt = x & M`!
                            if (pf.def_bb < 0 || lp.body_blocks.count(pf.def_bb)) return;
                            const bool init_doms_pf = (init_bb == pf.def_bb)
                                                          ? (init_stmt_id < pf.def_stmt)
                                                          : fn.dominates(init_bb, pf.def_bb);
                            if (!init_doms_pf || !fn.dominates(init_bb, br_bb)) return;
                            int64_t cv = 0;
                            if (!pred_true_means_dom && pf.cmp == "eq") {
                                if ((pf.lhs == iv_cand && parse_ptx_int64(pf.rhs, cv) && cv == 0) ||
                                    (pf.rhs == iv_cand && parse_ptx_int64(pf.lhs, cv) && cv == 0)) has_nz = true;
                            } else if (pred_true_means_dom && pf.cmp == "ne") {
                                if ((pf.lhs == iv_cand && parse_ptx_int64(pf.rhs, cv) && cv == 0) ||
                                    (pf.rhs == iv_cand && parse_ptx_int64(pf.lhs, cv) && cv == 0)) has_nz = true;
                            } else if (!pf.is_unsigned) {
                                if (pred_true_means_dom && (pf.cmp == "gt" || pf.cmp == "hi") &&
                                    pf.lhs == iv_cand && parse_ptx_int64(pf.rhs, cv) && cv >= 0) has_nz = true;
                                if (pred_true_means_dom && (pf.cmp == "ge" || pf.cmp == "hs") &&
                                    pf.lhs == iv_cand && parse_ptx_int64(pf.rhs, cv) && cv >= 1) has_nz = true;
                                if (!pred_true_means_dom && (pf.cmp == "le" || pf.cmp == "ls") &&
                                    pf.lhs == iv_cand && parse_ptx_int64(pf.rhs, cv) && cv >= 0) has_nz = true;
                                if (!pred_true_means_dom && (pf.cmp == "lt" || pf.cmp == "lo") &&
                                    pf.lhs == iv_cand && parse_ptx_int64(pf.rhs, cv) && cv >= 1) has_nz = true;
                            }
                        };
                        for (const auto& b_dom : fn.blocks) {
                            if (b_dom.succs.size() != 2 || lp.body_blocks.count(b_dom.id)) continue;
                            int br_i = -1;
                            for (int si = b_dom.end_stmt - 1; si >= b_dom.start_stmt; --si) {
                                if (fn.stmts[si].kind == PtxStmtKind::Instruction && fn.stmts[si].is_branch) {
                                    br_i = si; break;
                                }
                            }
                            if (br_i < 0) continue;
                            const auto& br = fn.stmts[br_i];
                            if (br.guard_pred.empty()) continue;
                            auto tit = fn.label_to_block.find(br.branch_target);
                            if (tit == fn.label_to_block.end()) continue;
                            int t_bb = tit->second;
                            int f_bb = b_dom.id + 1;
                            if (f_bb >= static_cast<int>(fn.blocks.size())) continue;
                            if (fn.blocks[t_bb].preds.size() == 1 && fn.dominates(t_bb, lp.header_block)) {
                                check_nz(br.guard_pred, !br.guard_negated, b_dom.id);
                            }
                            if (fn.blocks[f_bb].preds.size() == 1 && fn.dominates(f_bb, lp.header_block)) {
                                check_nz(br.guard_pred, br.guard_negated, b_dom.id);
                            }
                        }
                        if (has_nz) {
                            lp.has_proven_finite_bound = true;
                            lp.iv_reg = iv_cand;
                            lp.iv_init = 0;
                            lp.iv_step = 1;
                            lp.iv_has_const_upper = true;
                            lp.iv_const_upper = max_mask;
                            lp.iv_init_s32_ub = s32_ub_const(0);
                            continue;
                        }
                    }
                }
                if (step_const < 2) continue;
                auto is_param_reg = [&](const std::string& r, int& out_p) -> bool {
                    if (!find_unique_def(r)) return false;
                    auto it = exprs.find(r);
                    if (it != exprs.end() && it->second.bound_param_index >= 0) {
                        out_p = it->second.bound_param_index;
                        return true;
                    }
                    return false;
                };
                auto is_and_mask_of_param = [&](const std::string& r, int target_p, int64_t mask, int use_bb, int use_sid) -> bool {
                    const PtxStmt* sd = find_unique_reaching_def_at(r, use_bb, use_sid);
                    if (!sd || sd->base_opcode != "and" || sd->operands.size() < 3) return false;
                    int p1 = -1, p2 = -1;
                    int64_t c1 = 0, c2 = 0;
                    if (is_param_reg(trim_ws(sd->operands[1]), p1) && p1 == target_p &&
                        parse_ptx_int64(sd->operands[2], c2) && c2 == mask) return true;
                    if (is_param_reg(trim_ws(sd->operands[2]), p2) && p2 == target_p &&
                        parse_ptx_int64(sd->operands[1], c1) && c1 == mask) return true;
                    return false;
                };
                const PtxStmt* s_init = &fn.stmts[init_stmt_id];
                if (s_init->base_opcode == "mov" && s_init->operands.size() >= 2) {
                    const PtxStmt* src_d = find_unique_reaching_def_at(trim_ws(s_init->operands[1]), init_bb, init_stmt_id);
                    if (src_d && !lp.body_blocks.count(stmt_to_bb[src_d->id]) &&
                        fn.dominates(stmt_to_bb[src_d->id], init_bb)) {
                        s_init = src_d;
                    }
                }
                const int s_init_bb = stmt_to_bb[s_init->id];
                int matched_p = -1;
                const int64_t rem_mask = step_const - 1;
                if (update_is_neg_const_step) {
                    if (s_init->base_opcode == "sub" && s_init->operands.size() >= 3) {
                        int p_cand = -1;
                        if (is_param_reg(trim_ws(s_init->operands[1]), p_cand) &&
                            is_and_mask_of_param(trim_ws(s_init->operands[2]), p_cand, rem_mask, s_init_bb, s_init->id)) {
                            matched_p = p_cand;
                        }
                    } else if (s_init->base_opcode == "and" && s_init->operands.size() >= 3) {
                        int p_cand = -1;
                        int64_t cval = 0;
                        uint32_t neg_mask = static_cast<uint32_t>(-step_const);
                        if (is_param_reg(trim_ws(s_init->operands[1]), p_cand) &&
                            parse_ptx_int64(s_init->operands[2], cval) &&
                            (static_cast<uint32_t>(cval) == neg_mask)) {
                            matched_p = p_cand;
                        }
                    }
                } else if (update_is_pos_const_step) {
                    if (s_init->base_opcode == "sub" && s_init->operands.size() >= 3) {
                        int p_cand = -1;
                        if (is_param_reg(trim_ws(s_init->operands[2]), p_cand) &&
                            is_and_mask_of_param(trim_ws(s_init->operands[1]), p_cand, rem_mask, s_init_bb, s_init->id)) {
                            matched_p = p_cand;
                        }
                    }
                }
                if (matched_p >= 0) {
                    auto is_param_minus_1 = [&](const std::string& r) -> bool {
                        const PtxStmt* sd = find_unique_def(r);
                        if (!sd || sd->operands.size() < 3) return false;
                        int p1 = -1;
                        int64_t cv = 0;
                        if (sd->base_opcode == "add" && is_param_reg(trim_ws(sd->operands[1]), p1) &&
                            p1 == matched_p && parse_ptx_int64(sd->operands[2], cv) &&
                            (cv == -1 || static_cast<uint32_t>(cv) == 0xFFFFFFFFu)) {
                            return true;
                        }
                        if (sd->base_opcode == "sub" && is_param_reg(trim_ws(sd->operands[1]), p1) &&
                            p1 == matched_p && parse_ptx_int64(sd->operands[2], cv) && cv == 1) {
                            return true;
                        }
                        return false;
                    };
                    bool has_ge_S = false;
                    bool has_ge_1 = false;
                    bool has_u_pm1_ge_Sm1 = false;
                    auto check_dom_branch = [&](const std::string& raw_p, bool pred_true_means_dom) {
                        auto pit = pred_defs.find(raw_p);
                        if (pit == pred_defs.end()) return;
                        const auto& pf = pit->second;
                        int64_t cv = 0;
                        if (!pf.is_unsigned) {
                            int rp = -1;
                            int64_t lb = -1;
                            if (pred_true_means_dom) {
                                if ((pf.cmp == "ge" || pf.cmp == "hs") && is_param_reg(pf.lhs, rp) &&
                                    rp == matched_p && parse_ptx_int64(pf.rhs, cv)) lb = cv;
                                else if ((pf.cmp == "gt" || pf.cmp == "hi") && is_param_reg(pf.lhs, rp) &&
                                         rp == matched_p && parse_ptx_int64(pf.rhs, cv)) lb = cv + 1;
                            } else {
                                if ((pf.cmp == "lt" || pf.cmp == "lo") && is_param_reg(pf.lhs, rp) &&
                                    rp == matched_p && parse_ptx_int64(pf.rhs, cv)) lb = cv;
                                else if ((pf.cmp == "le" || pf.cmp == "ls") && is_param_reg(pf.lhs, rp) &&
                                         rp == matched_p && parse_ptx_int64(pf.rhs, cv)) lb = cv + 1;
                            }
                            if (lb >= step_const) has_ge_S = true;
                            if (lb >= 1) has_ge_1 = true;
                        } else {
                            if (!pred_true_means_dom && (pf.cmp == "lt" || pf.cmp == "lo") &&
                                is_param_minus_1(pf.lhs) && parse_ptx_int64(pf.rhs, cv) && cv >= rem_mask) {
                                has_u_pm1_ge_Sm1 = true;
                            } else if (pred_true_means_dom && (pf.cmp == "ge" || pf.cmp == "hs") &&
                                       is_param_minus_1(pf.lhs) && parse_ptx_int64(pf.rhs, cv) && cv >= rem_mask) {
                                has_u_pm1_ge_Sm1 = true;
                            }
                        }
                    };
                    for (const auto& b_dom : fn.blocks) {
                        if (b_dom.succs.size() != 2 || lp.body_blocks.count(b_dom.id)) continue;
                        int br_i = -1;
                        for (int si = b_dom.end_stmt - 1; si >= b_dom.start_stmt; --si) {
                            if (fn.stmts[si].kind == PtxStmtKind::Instruction && fn.stmts[si].is_branch) {
                                br_i = si; break;
                            }
                        }
                        if (br_i < 0) continue;
                        const auto& br = fn.stmts[br_i];
                        if (br.guard_pred.empty()) continue;
                        auto tit = fn.label_to_block.find(br.branch_target);
                        if (tit == fn.label_to_block.end()) continue;
                        int t_bb = tit->second;
                        int f_bb = b_dom.id + 1;
                        if (f_bb >= static_cast<int>(fn.blocks.size())) continue;
                        if (fn.blocks[t_bb].preds.size() == 1 && fn.dominates(t_bb, lp.header_block)) {
                            check_dom_branch(br.guard_pred, !br.guard_negated);
                        }
                        if (fn.blocks[f_bb].preds.size() == 1 && fn.dominates(f_bb, lp.header_block)) {
                            check_dom_branch(br.guard_pred, br.guard_negated);
                        }
                    }
                    if (has_ge_S || (has_ge_1 && has_u_pm1_ge_Sm1)) {
                        lp.iv_reg = iv_cand;
                        lp.iv_finite_param_upper = matched_p;
                        lp.iv_step = step_const;
                        lp.iv_init_s32_ub = s32_ub_const(0);
                        lp.has_host_finite_precond = true;
                        detect_unroll_main_ptrs(matched_p, step_const);
                        continue;
                    }
                }
            }
        }

        if (is_upward_lt && (update_is_pos_const_step || update_is_pos_uniform_step)) {
            auto be = lookup_symbolic_expr(bound_cand, exprs, shared_map);
            if (be.is_const && be.const_val > 0 && be.const_val <= 65536 && update_is_pos_const_step) {
                int64_t eff_upper = be.const_val - iv_cmp_bias;
                if (init_is_const && init_const_val >= 0 && eff_upper > 0 && eff_upper <= 65536 && init_const_val < eff_upper) {
                    int64_t trips = (eff_upper - init_const_val + step_const - 1) / step_const;
                    lp.has_proven_finite_bound = true;
                    lp.iv_reg = iv_cand;
                    lp.iv_init = init_const_val;
                    lp.iv_step = step_const;
                    lp.iv_has_const_upper = true;
                    lp.iv_const_upper = eff_upper;

                    IvFact ivf;
                    ivf.is_nonneg = true;
                    ivf.has_const_range = true;
                    ivf.min_val = init_const_val;
                    ivf.max_val = iv_used_after_upd ? (eff_upper - 1 + step_const) : (eff_upper - 1);
                    ivf.is_cta_uniform = init_cta_uni;
                    ivf.known_align_mult = std::min(low_pow2_factor(init_const_val), low_pow2_factor(step_const));
                    iv_facts[iv_cand] = ivf;
                    bound_coevolving_shared_ptrs(trips);
                }
            } else if (be.bound_param_index >= 0) {
                lp.iv_reg = iv_cand;
                lp.iv_finite_param_upper = be.bound_param_index;
                lp.iv_param_upper = (iv_cmp_bias >= 0) ? be.bound_param_index : -1;
                lp.iv_max_step = (step_max_bound > 0) ? static_cast<uint64_t>(step_max_bound) : 0ULL;
                lp.iv_cmp_neg_bias = (iv_cmp_bias < 0) ? static_cast<uint64_t>(-iv_cmp_bias) : 0ULL;
                if (init_ok && update_is_pos_const_step && step_const > 0) {
                    lp.iv_step = step_const;
                }
                if (grid_stride_step_axis >= 0) {
                    lp.iv_grid_stride_axis = grid_stride_step_axis;
                }
                if (init_ok && (update_is_pos_const_step || update_is_ntid_step || grid_stride_step_axis >= 0)) {
                    lp.has_host_finite_precond = true;
                }
                IvFact ivf;
                // Soundness: bottom-tested loops can wrap 32-bit signed if init or (N + step) > INT32_MAX,
                // and can violate iv < N on iter 0 unless pre-header proves init < N!
                // Therefore NEVER drop init_s32_ub; carry init_s32_ub + step_ub so NoS32Overflow enforces both!
                ivf.is_nonneg = false;
                if (init_s32_ub.valid && (lp.iv_max_step > 0 || grid_stride_step_axis >= 0)) {
                    S32UpperBound step_ub;
                    step_ub.valid = true;
                    step_ub.param_index = be.bound_param_index;
                    step_ub.param_scale = 1;
                    uint64_t extra_bias = (iv_cmp_bias < 0) ? static_cast<uint64_t>(-iv_cmp_bias) : 0ULL;
                    if (grid_stride_step_axis >= 0) {
                        step_ub.ub_const = extra_bias;
                        if (grid_stride_step_axis == 0) step_ub.ub_gx_bx = 1;
                        else if (grid_stride_step_axis == 1) step_ub.ub_gy_by = 1;
                        else step_ub.ub_gz_bz = 1;
                    } else {
                        step_ub.ub_const = lp.iv_max_step + extra_bias;
                    }
                    ivf.s32_ub = s32_ub_add(init_s32_ub, step_ub);
                }
                ivf.is_cta_uniform = init_cta_uni;
                if (init_is_const && update_is_pos_const_step) {
                    ivf.known_align_mult = std::min(low_pow2_factor(init_const_val), low_pow2_factor(step_const));
                }
                iv_facts[iv_cand] = ivf;

                // Co-evolving strength-reduced loop IV detection (e.g. Triton FlashAttn `%r778 += 2048`
                // and Triton GEMM `%r613 += 32 * stride_bk` advancing in 1:1 lockstep with `iv_cand += step_const`).
                if (init_is_const && init_const_val >= 0 && update_is_pos_const_step &&
                    step_const > 0 && !iv_used_after_upd && !in_nested_inner_loop_fn(update_bb)) {
                    for (int bb_id : lp.body_blocks) {
                        if (in_nested_inner_loop_fn(bb_id)) continue;
                        const auto& blk = fn.blocks[bb_id];
                        for (int si = blk.start_stmt; si < blk.end_stmt; ++si) {
                            const auto& cs = fn.stmts[si];
                            if (cs.kind != PtxStmtKind::Instruction || !cs.guard_pred.empty() ||
                                cs.base_opcode != "add" || is_non_32_64_int_loop_op(cs) ||
                                cs.operands.size() < 3 || cs.defs.empty()) continue;
                            const std::string& cr = cs.defs[0];
                            if (cr == iv_cand || trim_ws(cs.operands[1]) != cr) continue;
                            if (!fn.dominates(bb_id, lp.latch_block)) continue;

                            // Verify cr has exact 1 in-loop def (this add) and 1 dominating out-of-loop def
                            int cr_in = 0, cr_out = 0, cr_init_bb = -1, cr_init_sid = -1;
                            for (const auto& s2 : fn.stmts) {
                                if (s2.kind != PtxStmtKind::Instruction || !stmt_defs_reg(s2, cr)) continue;
                                int s2bb = stmt_to_bb[s2.id];
                                if (lp.body_blocks.count(s2bb)) {
                                    ++cr_in;
                                } else {
                                    ++cr_out;
                                    cr_init_bb = s2bb;
                                    cr_init_sid = s2.id;
                                }
                            }
                            if (cr_in != 1 || cr_out != 1 || cr_init_bb < 0 || cr_init_sid < 0) continue;
                            if (!fn.dominates(cr_init_bb, lp.header_block)) continue;
                            const auto& s_init = fn.stmts[cr_init_sid];
                            if (!s_init.guard_pred.empty() || is_non_32_64_int_loop_op(s_init)) continue;
                            if (used_after_update_in_loop(cr, bb_id, cs.id, -1, -1)) continue;

                            SymbolicExpr step_e = lookup_symbolic_expr(cs.operands[2], exprs, shared_map);
                            // Case A: Constant-scaled co-evolving IV (`cr += step_const * K`)
                            if (step_e.is_const && step_e.const_val > step_const &&
                                (step_e.const_val % step_const == 0)) {
                                int64_t K = step_e.const_val / step_const;
                                if (K < 2 || K > 65536) continue;
                                std::string b_reg;
                                int64_t init_unscaled_c = 0;
                                bool init_matched = false;
                                auto match_scaled_operand = [&](const SymbolicExpr& oe, int64_t extra_c) -> bool {
                                    if (oe.index_scale == K && !oe.index_reg.empty() &&
                                        ((oe.byte_offset + extra_c) % K == 0)) {
                                        b_reg = oe.index_reg;
                                        init_unscaled_c = (oe.byte_offset + extra_c) / K;
                                        return true;
                                    }
                                    return false;
                                };
                                if (s_init.base_opcode == "mov" && s_init.operands.size() >= 2) {
                                    auto ie = lookup_symbolic_expr(s_init.operands[1], exprs, shared_map);
                                    if (ie.is_const && (ie.const_val % K == 0)) {
                                        init_unscaled_c = ie.const_val / K;
                                        init_matched = true;
                                    } else {
                                        init_matched = match_scaled_operand(ie, 0);
                                    }
                                } else if ((s_init.base_opcode == "add" || s_init.base_opcode == "or") &&
                                           s_init.operands.size() >= 3) {
                                    auto ea = lookup_symbolic_expr(s_init.operands[1], exprs, shared_map);
                                    auto eb = lookup_symbolic_expr(s_init.operands[2], exprs, shared_map);
                                    auto is_disj = [&](const SymbolicExpr& x, int64_t c) -> bool {
                                        if (s_init.base_opcode == "add") return true;
                                        if (c < 0 || c > 0x7FFFFFFFLL) return false;
                                        uint32_t uc = static_cast<uint32_t>(c);
                                        if ((x.known_zero_bits & uc) == uc) return true;
                                        return x.known_align_mult > 1u &&
                                               (x.known_align_mult & (x.known_align_mult - 1u)) == 0u &&
                                               static_cast<uint64_t>(c) < static_cast<uint64_t>(x.known_align_mult);
                                    };
                                    if (eb.is_const && is_disj(ea, eb.const_val)) {
                                        init_matched = match_scaled_operand(ea, eb.const_val);
                                    } else if (ea.is_const && is_disj(eb, ea.const_val)) {
                                        init_matched = match_scaled_operand(eb, ea.const_val);
                                    }
                                } else if (s_init.base_opcode == "shl" && s_init.operands.size() >= 3) {
                                    auto eb = lookup_symbolic_expr(s_init.operands[2], exprs, shared_map);
                                    if (eb.is_const && eb.const_val >= 1 && eb.const_val <= 16 &&
                                        (1LL << eb.const_val) == K) {
                                        b_reg = trim_ws(s_init.operands[1]);
                                        init_unscaled_c = 0;
                                        init_matched = !b_reg.empty() && b_reg[0] == '%';
                                    }
                                }
                                if (init_matched) {
                                    // Verify b_reg is loop-invariant
                                    bool b_invar = true;
                                    if (!b_reg.empty()) {
                                        for (const auto& s3 : fn.stmts) {
                                            if (s3.kind == PtxStmtKind::Instruction && stmt_defs_reg(s3, b_reg) &&
                                                lp.body_blocks.count(stmt_to_bb[s3.id])) {
                                                b_invar = false;
                                                break;
                                            }
                                        }
                                    }
                                    if (b_invar) {
                                        CoEvolvingIvFact cf;
                                        cf.loop_header = lp.header_block;
                                        cf.primary_iv = iv_cand;
                                        cf.primary_iv_init = init_const_val;
                                        cf.primary_iv_step = step_const;
                                        cf.is_param_stride = false;
                                        cf.base_reg = b_reg;
                                        cf.init_const = init_unscaled_c;
                                        cf.scale_const = K;
                                        cf.update_stmt_id = cs.id;
                                        S32UpperBound base_ub = b_reg.empty()
                                            ? s32_ub_const(0)
                                            : lookup_symbolic_expr(b_reg, exprs, shared_map).s32_ub;
                                        if (base_ub.valid && ivf.s32_ub.valid && init_unscaled_c >= 0) {
                                            S32UpperBound tot = s32_ub_add(
                                                base_ub,
                                                s32_ub_add(ivf.s32_ub, s32_ub_const(static_cast<uint64_t>(init_unscaled_c))));
                                            cf.s32_ub = s32_ub_scale(tot, static_cast<uint64_t>(K));
                                        }
                                        co_evolving_ivs[cr] = std::move(cf);
                                    }
                                }
                            }
                            // Case B: Param-stride scaled co-evolving IV (`cr += step_const * param[P]`)
                            else if (step_e.scaled_param_index >= 0 && step_e.scaled_param_bytes == step_const) {
                                int P = step_e.scaled_param_index;
                                int64_t init_unscaled_c = 0;
                                bool init_matched = false;
                                if (s_init.base_opcode == "mov" && s_init.operands.size() >= 2) {
                                    auto ie = lookup_symbolic_expr(s_init.operands[1], exprs, shared_map);
                                    if (ie.is_const && ie.const_val == 0) {
                                        init_unscaled_c = 0;
                                        init_matched = true;
                                    } else if (ie.scaled_param_index == P) {
                                        init_unscaled_c = ie.scaled_param_bytes;
                                        init_matched = true;
                                    }
                                } else if ((s_init.base_opcode == "mul" || s_init.base_opcode == "shl") &&
                                           s_init.operands.size() >= 3) {
                                    auto ie = lookup_symbolic_expr(cr, exprs, shared_map);
                                    if (ie.scaled_param_index == P) {
                                        init_unscaled_c = ie.scaled_param_bytes;
                                        init_matched = true;
                                    }
                                }
                                if (init_matched) {
                                    CoEvolvingIvFact cf;
                                    cf.loop_header = lp.header_block;
                                    cf.primary_iv = iv_cand;
                                    cf.primary_iv_init = init_const_val;
                                    cf.primary_iv_step = step_const;
                                    cf.is_param_stride = true;
                                    cf.init_const = init_unscaled_c;
                                    cf.stride_param = P;
                                    cf.update_stmt_id = cs.id;
                                    co_evolving_ivs[cr] = std::move(cf);
                                }
                            }
                            // Case C: Co-evolving 64-bit ParamPtr induction (`add.s64 p, p, S*elem_scale` or `S*stride*elem_scale`)
                            if (init_const_val == 0 && iv_cmp_bias == 0 && lp.iv_param_upper >= 0 &&
                                s_init.base_opcode == "add" && s_init.operands.size() >= 3) {
                                // Reconstruct preheader expression of cr from s_init's operands
                                auto ia = lookup_symbolic_expr(s_init.operands[1], exprs, shared_map);
                                auto ib = lookup_symbolic_expr(s_init.operands[2], exprs, shared_map);
                                SymbolicExpr init_pe;
                                bool has_gb2_ptr = false;
                                if (ia.prov == RegProvenanceKind::ParamPtr && ia.has_gb_2d && ib.is_const) {
                                    init_pe = ia;
                                    init_pe.byte_offset += ib.const_val;
                                    has_gb2_ptr = true;
                                } else if (ia.prov == RegProvenanceKind::ParamPtr && ia.is_exact_const_offset &&
                                           ib.has_gb_2d && ib.stride_param_index >= 0) {
                                    init_pe = ib;
                                    init_pe.prov = ia.prov;
                                    init_pe.param_index = ia.param_index;
                                    init_pe.byte_offset = ia.byte_offset + ib.byte_offset;
                                    init_pe.offset_align_mult = std::min(ia.offset_align_mult, ib.known_align_mult);
                                    has_gb2_ptr = true;
                                } else if (ib.prov == RegProvenanceKind::ParamPtr && ib.is_exact_const_offset &&
                                           ia.has_gb_2d && ia.stride_param_index >= 0) {
                                    init_pe = ia;
                                    init_pe.prov = ib.prov;
                                    init_pe.param_index = ib.param_index;
                                    init_pe.byte_offset = ib.byte_offset + ia.byte_offset;
                                    init_pe.offset_align_mult = std::min(ib.offset_align_mult, ia.known_align_mult);
                                    has_gb2_ptr = true;
                                }
                                if (has_gb2_ptr && init_pe.param_index >= 0 && init_pe.stride_param_index >= 0 &&
                                    init_pe.index_scale > 0) {
                                    int64_t esc = init_pe.index_scale;
                                    bool matched_ptr_step = false;
                                    bool adv_row = false;
                                    uint32_t step_align = 1u;
                                    if (step_e.is_const && step_e.const_val == step_const * esc) {
                                        matched_ptr_step = true;
                                        adv_row = false;
                                        step_align = low_pow2_factor(step_e.const_val);
                                    } else if (step_e.scaled_param_index == init_pe.stride_param_index &&
                                               step_e.scaled_param_bytes == step_const * esc) {
                                        matched_ptr_step = true;
                                        adv_row = true;
                                        step_align = low_pow2_factor(step_e.scaled_param_bytes);
                                    }
                                    if (matched_ptr_step) {
                                        LoopPtrIvFact lpf;
                                        lpf.loop_header = lp.header_block;
                                        lpf.ptr_param_index = init_pe.param_index;
                                        lpf.stride_param_index = init_pe.stride_param_index;
                                        lpf.bound_param_index = lp.iv_param_upper;
                                        lpf.loop_step_elems = step_const;
                                        lpf.elem_scale = esc;
                                        lpf.step_advances_row = adv_row;
                                        for (int a = 0; a < 3; ++a) {
                                            lpf.row_ctaid_coeff[a] = init_pe.gb2_row_ctaid[a];
                                            lpf.row_tid_coeff[a] = init_pe.gb2_row_tid[a];
                                            lpf.col_ctaid_coeff[a] = init_pe.gb2_col_ctaid[a];
                                            lpf.col_tid_coeff[a] = init_pe.gb2_col_tid[a];
                                        }
                                        lpf.row_const = init_pe.gb2_row_const;
                                        lpf.col_const = init_pe.gb2_col_const;
                                        lpf.init_byte_offset = init_pe.byte_offset;
                                        lpf.offset_align_mult = std::min(init_pe.offset_align_mult, step_align);
                                        lpf.uses_32bit_byte_offset = init_pe.uses_32bit_byte_offset;
                                        lpf.update_stmt_id = cs.id;
                                        loop_ptr_ivs[cr] = std::move(lpf);
                                    }
                                }
                            }
                        }
                    }
                }
            } else if (be.cdiv_param_index >= 0 && be.cdiv_shift >= 1 && be.cdiv_shift <= 16 &&
                       init_is_const && init_const_val == 0 && update_is_pos_const_step &&
                       step_const == 1 && iv_cmp_bias == 0 && !iv_used_after_upd) {
                // Tiled loop `for (m = 0; m < (K + B) / 2^k; ++m)`:
                // trips <= (K + B) / 2^k <= (K + B + 2^k - 1) / 2^k (exact host+device LoopFinite parity!).
                const int64_t tile_D = (1LL << be.cdiv_shift);
                lp.iv_reg = iv_cand;
                lp.iv_finite_param_upper = be.cdiv_param_index;
                lp.iv_step = tile_D;
                lp.iv_max_step = static_cast<uint64_t>(tile_D);
                lp.iv_cmp_neg_bias = (be.cdiv_bias > 0) ? static_cast<uint64_t>(be.cdiv_bias) : 0ULL;
                lp.iv_init_s32_ub = s32_ub_const(0);
                lp.has_host_finite_precond = true;

                // Detect co-evolving secondary tid-initialized IVs (`r_k = tid.{x,y,z}; r_k += S_k`)
                // and lockstep 2D pointers/indices (`p += S_k*scale` / `idx += S_k*stride`).
                struct SecIvInfo {
                    std::string reg;
                    int64_t step = 0;
                    int upd_bb = -1;
                    int upd_sid = -1;
                };
                std::unordered_map<std::string, SecIvInfo> sec_ivs;
                for (int bb_id : lp.body_blocks) {
                    if (in_nested_inner_loop_fn(bb_id)) continue;
                    const auto& blk = fn.blocks[bb_id];
                    for (int si = blk.start_stmt; si < blk.end_stmt; ++si) {
                        const auto& cs = fn.stmts[si];
                        if (cs.kind != PtxStmtKind::Instruction || !cs.guard_pred.empty() ||
                            cs.base_opcode != "add" || is_non_32_64_int_loop_op(cs) ||
                            cs.operands.size() < 3 || cs.defs.empty()) continue;
                        const std::string& rk = cs.defs[0];
                        if (rk == iv_cand || trim_ws(cs.operands[1]) != rk) continue;
                        if (!fn.dominates(bb_id, lp.latch_block)) continue;
                        auto se = lookup_symbolic_expr(cs.operands[2], exprs, shared_map);
                        if (!se.is_const || se.const_val < 1 || se.const_val > 256) continue;
                        int r_in = 0, r_out = 0, r_init_bb = -1, r_init_sid = -1;
                        for (const auto& s2 : fn.stmts) {
                            if (s2.kind != PtxStmtKind::Instruction || !stmt_defs_reg(s2, rk)) continue;
                            int s2bb = stmt_to_bb[s2.id];
                            if (lp.body_blocks.count(s2bb)) ++r_in;
                            else { ++r_out; r_init_bb = s2bb; r_init_sid = s2.id; }
                        }
                        if (r_in != 1 || r_out != 1 || r_init_bb < 0 || r_init_sid < 0) continue;
                        if (!fn.dominates(r_init_bb, lp.header_block)) continue;
                        const auto& s_init = fn.stmts[r_init_sid];
                        if (!s_init.guard_pred.empty() || s_init.base_opcode != "mov" ||
                            is_non_32_64_int_loop_op(s_init) || s_init.operands.size() < 2) continue;
                        std::string msrc = trim_ws(s_init.operands[1]);
                        int64_t ic = 0;
                        bool is_tid_or_const = (msrc == "%tid.x" || msrc == "%tid.y" || msrc == "%tid.z" ||
                                                reg_is_tid_axis.count(msrc) > 0 ||
                                                (parse_ptx_int64(msrc, ic) && ic >= 0 && ic <= 1024));
                        if (!is_tid_or_const) continue;
                        if (reg_used_after_update(rk, bb_id, cs.id, -1, -1)) continue;
                        // Max value of rk across ((K + bias) / tile_D) iterations:
                        //   1024 + ((K + bias + tile_D - 1) / tile_D) * S_k
                        uint64_t p_scale = static_cast<uint64_t>((se.const_val + tile_D - 1) / tile_D);
                        S32UpperBound rkub;
                        rkub.valid = true;
                        rkub.param_index = be.cdiv_param_index;
                        rkub.param_scale = p_scale;
                        rkub.ub_const = static_cast<uint64_t>(1024 + std::max<int64_t>(0, be.cdiv_bias) + tile_D + se.const_val);
                        IvFact rk_ivf;
                        rk_ivf.is_nonneg = false;
                        rk_ivf.s32_ub = rkub;
                        rk_ivf.is_cta_uniform = false;
                        iv_facts[rk] = rk_ivf;
                        sec_ivs[rk] = SecIvInfo{rk, se.const_val, bb_id, cs.id};
                    }
                }
                if (!sec_ivs.empty()) {
                    // Find dominating single-def `add r_sum, a, b` outside loop to match reassociated `(rk*N + a) + b`
                    auto find_reassoc_sum = [&](const std::string& a_tok, const std::string& b_tok) -> std::string {
                        if (a_tok.empty() || b_tok.empty()) return "";
                        for (const auto& s_a : fn.stmts) {
                            if (s_a.kind != PtxStmtKind::Instruction || !s_a.guard_pred.empty() ||
                                s_a.base_opcode != "add" || is_non_32_64_int_loop_op(s_a) ||
                                s_a.operands.size() < 3 || s_a.defs.empty()) continue;
                            int sbb = stmt_to_bb[s_a.id];
                            if (lp.body_blocks.count(sbb) || !fn.dominates(sbb, lp.header_block)) continue;
                            std::string o1 = trim_ws(s_a.operands[1]);
                            std::string o2 = trim_ws(s_a.operands[2]);
                            if (!((o1 == a_tok && o2 == b_tok) || (o1 == b_tok && o2 == a_tok))) continue;
                            const std::string& cand = s_a.defs[0];
                            int cdefs = 0;
                            for (const auto& sc2 : fn.stmts) {
                                if (sc2.kind == PtxStmtKind::Instruction && stmt_defs_reg(sc2, cand)) ++cdefs;
                            }
                            if (cdefs == 1) return cand;
                        }
                        return "";
                    };
                    for (int bb_id : lp.body_blocks) {
                        if (in_nested_inner_loop_fn(bb_id)) continue;
                        const auto& blk = fn.blocks[bb_id];
                        for (int si = blk.start_stmt; si < blk.end_stmt; ++si) {
                            const auto& cs = fn.stmts[si];
                            if (cs.kind != PtxStmtKind::Instruction || !cs.guard_pred.empty() ||
                                cs.base_opcode != "add" || is_non_32_64_int_loop_op(cs) ||
                                cs.operands.size() < 3 || cs.defs.empty()) continue;
                            const std::string& cr = cs.defs[0];
                            if (cr == iv_cand || sec_ivs.count(cr) || trim_ws(cs.operands[1]) != cr) continue;
                            if (!fn.dominates(bb_id, lp.latch_block)) continue;
                            int cr_in = 0, cr_out = 0, cr_init_bb = -1, cr_init_sid = -1;
                            for (const auto& s2 : fn.stmts) {
                                if (s2.kind != PtxStmtKind::Instruction || !stmt_defs_reg(s2, cr)) continue;
                                int s2bb = stmt_to_bb[s2.id];
                                if (lp.body_blocks.count(s2bb)) ++cr_in;
                                else { ++cr_out; cr_init_bb = s2bb; cr_init_sid = s2.id; }
                            }
                            if (cr_in != 1 || cr_out != 1 || cr_init_bb < 0 || cr_init_sid < 0) continue;
                            if (!fn.dominates(cr_init_bb, lp.header_block)) continue;
                            const auto& s_init = fn.stmts[cr_init_sid];
                            if (!s_init.guard_pred.empty() || is_non_32_64_int_loop_op(s_init)) continue;
                            if (reg_used_after_update(cr, bb_id, cs.id, -1, -1)) continue;

                            auto step_e = lookup_symbolic_expr(cs.operands[2], exprs, shared_map);
                            // Case L1: lockstep 2D pointer `cr = ParamPtr + (stride*row + rk)*scale; cr += S_k*scale`
                            if (step_e.is_const && step_e.const_val > 0 &&
                                s_init.base_opcode == "add" && s_init.operands.size() >= 3) {
                                auto ia = lookup_symbolic_expr(s_init.operands[1], exprs, shared_map);
                                auto ib = lookup_symbolic_expr(s_init.operands[2], exprs, shared_map);
                                auto try_l1 = [&](const SymbolicExpr& bp, const SymbolicExpr& off) -> bool {
                                    if (bp.prov != RegProvenanceKind::ParamPtr || !bp.is_exact_const_offset ||
                                        bp.byte_offset != 0 || bp.param_index < 0) return false;
                                    if (!off.is_2d_index || off.stride_param_index < 0 || off.index_scale <= 0 ||
                                        off.byte_offset != 0 || off.row_const_shift != 0) return false;
                                    auto sit = sec_ivs.find(off.col_reg);
                                    if (sit == sec_ivs.end()) return false;
                                    if (step_e.const_val != sit->second.step * off.index_scale) return false;
                                    if (off.row_reg.empty() || !reg_is_loop_invar(off.row_reg)) return false;
                                    if (reg_used_after_update(cr, sit->second.upd_bb, sit->second.upd_sid, cs.id, -1)) return false;
                                    Lockstep2DFact lf;
                                    lf.loop_header = lp.header_block;
                                    lf.is_ptr = true;
                                    lf.ptr_param_index = bp.param_index;
                                    lf.stride_param_index = off.stride_param_index;
                                    lf.elem_scale = off.index_scale;
                                    lf.row_reg = off.row_reg;
                                    lf.col_reg = off.col_reg;
                                    lf.step_iv_reg = off.col_reg;
                                    lf.update_stmt_id = cs.id;
                                    lf.iv_update_stmt_id = sit->second.upd_sid;
                                    lf.offset_align_mult = std::min(bp.offset_align_mult,
                                                                    std::min(off.known_align_mult, low_pow2_factor(step_e.const_val)));
                                    lf.uses_32bit_byte_offset = off.uses_32bit_byte_offset;
                                    lockstep_2d_facts[cr] = std::move(lf);
                                    return true;
                                };
                                if (try_l1(ia, ib) || try_l1(ib, ia)) continue;
                            }
                            // Case L2b: 32-bit lockstep 2D index with constant step `cr = mad(stride, row, rk); cr += S_k`
                            if (step_e.is_const && step_e.const_val > 0 &&
                                s_init.base_opcode == "mad" && s_init.operands.size() >= 4) {
                                std::string m1 = trim_ws(s_init.operands[1]);
                                std::string m2 = trim_ws(s_init.operands[2]);
                                std::string m3 = trim_ws(s_init.operands[3]);
                                auto sit = sec_ivs.find(m3);
                                if (sit != sec_ivs.end() && sit->second.step == step_e.const_val) {
                                    auto em1 = lookup_symbolic_expr(m1, exprs, shared_map);
                                    auto em2 = lookup_symbolic_expr(m2, exprs, shared_map);
                                    int stride_P = -1;
                                    std::string row_r;
                                    if (em1.bound_param_index >= 0 && reg_is_loop_invar(m2)) {
                                        stride_P = em1.bound_param_index; row_r = m2;
                                    } else if (em2.bound_param_index >= 0 && reg_is_loop_invar(m1)) {
                                        stride_P = em2.bound_param_index; row_r = m1;
                                    }
                                    if (stride_P >= 0 && !row_r.empty() &&
                                        !reg_used_after_update(cr, sit->second.upd_bb, sit->second.upd_sid, cs.id, -1)) {
                                        Lockstep2DFact lf;
                                        lf.loop_header = lp.header_block;
                                        lf.is_ptr = false;
                                        lf.stride_param_index = stride_P;
                                        lf.elem_scale = 1;
                                        lf.row_reg = row_r;
                                        lf.col_reg = m3;
                                        lf.step_iv_reg = m3;
                                        lf.update_stmt_id = cs.id;
                                        lf.iv_update_stmt_id = sit->second.upd_sid;
                                        lockstep_2d_facts[cr] = std::move(lf);
                                        continue;
                                    }
                                }
                            }
                            // Case L2: lockstep 2D index `cr = rk * stride + col; cr += S_k * stride`
                            if (step_e.scaled_param_index >= 0 && step_e.scaled_param_bytes >= 1) {
                                const int stride_P = step_e.scaled_param_index;
                                const int64_t step_S = step_e.scaled_param_bytes;
                                std::string matched_rk, matched_col;
                                if (s_init.base_opcode == "mad" && s_init.operands.size() >= 4) {
                                    std::string m1 = trim_ws(s_init.operands[1]);
                                    std::string m2 = trim_ws(s_init.operands[2]);
                                    std::string m3 = trim_ws(s_init.operands[3]);
                                    auto em1 = lookup_symbolic_expr(m1, exprs, shared_map);
                                    auto em2 = lookup_symbolic_expr(m2, exprs, shared_map);
                                    if (em2.bound_param_index == stride_P && sec_ivs.count(m1) &&
                                        sec_ivs[m1].step == step_S && reg_is_loop_invar(m3)) {
                                        matched_rk = m1; matched_col = m3;
                                    } else if (em1.bound_param_index == stride_P && sec_ivs.count(m2) &&
                                               sec_ivs[m2].step == step_S && reg_is_loop_invar(m3)) {
                                        matched_rk = m2; matched_col = m3;
                                    }
                                } else if (s_init.base_opcode == "add" && s_init.operands.size() >= 3) {
                                    auto try_add_l2 = [&](const std::string& t2d, const std::string& toth) {
                                        auto e2 = lookup_symbolic_expr(t2d, exprs, shared_map);
                                        if (!e2.is_2d_index || e2.stride_param_index != stride_P ||
                                            (e2.index_scale != 0 && e2.index_scale != 1) ||
                                            e2.byte_offset != 0 || e2.row_const_shift != 0) return;
                                        auto sit = sec_ivs.find(e2.row_reg);
                                        if (sit == sec_ivs.end() || sit->second.step != step_S) return;
                                        if (e2.col_reg.empty()) {
                                            if (reg_is_loop_invar(toth)) { matched_rk = e2.row_reg; matched_col = toth; }
                                        } else {
                                            std::string rs = find_reassoc_sum(e2.col_reg, toth);
                                            if (!rs.empty() && reg_is_loop_invar(rs)) {
                                                matched_rk = e2.row_reg; matched_col = rs;
                                            }
                                        }
                                    };
                                    std::string a1 = trim_ws(s_init.operands[1]);
                                    std::string a2 = trim_ws(s_init.operands[2]);
                                    try_add_l2(a1, a2);
                                    if (matched_rk.empty()) try_add_l2(a2, a1);
                                }
                                if (!matched_rk.empty() && !matched_col.empty()) {
                                    const auto& si_info = sec_ivs[matched_rk];
                                    if (!reg_used_after_update(cr, si_info.upd_bb, si_info.upd_sid, cs.id, -1)) {
                                        Lockstep2DFact lf;
                                        lf.loop_header = lp.header_block;
                                        lf.is_ptr = false;
                                        lf.stride_param_index = stride_P;
                                        lf.elem_scale = 1;
                                        lf.row_reg = matched_rk;
                                        lf.col_reg = matched_col;
                                        lf.step_iv_reg = matched_rk;
                                        lf.update_stmt_id = cs.id;
                                        lf.iv_update_stmt_id = si_info.upd_sid;
                                        lockstep_2d_facts[cr] = std::move(lf);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // Modular software-pipeline ring-buffer counter detection (e.g. Triton multi-stage smem staging):
    //   mov.b32 r, c_init;  ... loop:  add.s32 t, r, step;  setp.gt.s32 p, t, K;  selp.b32 r, 0, t, p;
    // Inductive proof: if c_init + step >= 0 && c_init <= K && step >= 1, then after selp, r in [0, K] always!
    for (const auto& lp : natural_loops) {
        if (lp.is_irreducible || lp.is_multi_latch || lp.header_block < 0) continue;
        for (int sb : lp.body_blocks) {
            const auto& blk = fn.blocks[sb];
            for (int si = blk.start_stmt; si < blk.end_stmt; ++si) {
                const auto& st = fn.stmts[si];
                if (st.kind != PtxStmtKind::Instruction || !st.guard_pred.empty()) continue;
                if (st.base_opcode != "selp" || st.operands.size() < 4 || st.defs.empty()) continue;
                if (is_non_32_64_int_loop_op(st)) continue;
                const std::string& r = st.defs[0];
                if (iv_facts.count(r) || !is_reg_32_or_64_int(fn, r)) continue;

                int64_t z1 = 1, z2 = 1;
                std::string op1 = trim_ws(st.operands[1]);
                std::string op2 = trim_ws(st.operands[2]);
                std::string p_tok = trim_ws(st.operands[3]);
                bool p_neg = false;
                if (!p_tok.empty() && p_tok[0] == '!') {
                    p_neg = true;
                    p_tok = trim_ws(p_tok.substr(1));
                }
                bool reset_on_true = false;
                std::string t_reg;
                if (parse_ptx_int64(op1, z1) && z1 == 0 && !op2.empty() && op2[0] == '%') {
                    reset_on_true = !p_neg;
                    t_reg = op2;
                } else if (parse_ptx_int64(op2, z2) && z2 == 0 && !op1.empty() && op1[0] == '%') {
                    reset_on_true = p_neg;
                    t_reg = op1;
                } else {
                    continue;
                }

                // Verify r has exact 1 def inside lp (this selp) and exact 1 dominating const mov outside lp
                int in_defs = 0, out_defs = 0, init_bb = -1;
                int64_t c_init = 0;
                bool init_ok = false;
                for (const auto& s2 : fn.stmts) {
                    if (s2.kind != PtxStmtKind::Instruction || !stmt_defs_reg(s2, r)) continue;
                    int s2_bb = stmt_to_bb[s2.id];
                    if (lp.body_blocks.count(s2_bb)) {
                        ++in_defs;
                    } else {
                        ++out_defs;
                        init_bb = s2_bb;
                        if (s2.guard_pred.empty() && s2.base_opcode == "mov" && s2.operands.size() >= 2 &&
                            !is_non_32_64_int_loop_op(s2) && parse_ptx_int64(s2.operands[1], c_init)) {
                            init_ok = true;
                        } else {
                            init_ok = false;
                        }
                    }
                }
                if (in_defs != 1 || out_defs != 1 || !init_ok || !fn.dominates(init_bb, lp.header_block)) {
                    continue;
                }

                // Verify t_reg has exact 1 def in function: unpredicated `add t_reg, r, c_step` before selp in sb
                int t_defs = 0;
                int add_si = -1;
                int64_t c_step = 0;
                for (const auto& s2 : fn.stmts) {
                    if (s2.kind != PtxStmtKind::Instruction || !stmt_defs_reg(s2, t_reg)) continue;
                    ++t_defs;
                    if (stmt_to_bb[s2.id] == sb && s2.id < si && s2.guard_pred.empty() &&
                        s2.base_opcode == "add" && s2.operands.size() >= 3 && !is_non_32_64_int_loop_op(s2)) {
                        std::string a1 = trim_ws(s2.operands[1]);
                        std::string a2 = trim_ws(s2.operands[2]);
                        int64_t sv = 0;
                        if (a1 == r && parse_ptx_int64(a2, sv) && sv >= 1 && sv <= 65535) {
                            add_si = s2.id;
                            c_step = sv;
                        } else if (a2 == r && parse_ptx_int64(a1, sv) && sv >= 1 && sv <= 65535) {
                            add_si = s2.id;
                            c_step = sv;
                        }
                    }
                }
                if (t_defs != 1 || add_si < 0) continue;

                // Match signed comparison `p_tok` between t_reg and constant K in sb between add_si and si
                auto pit = pred_defs.find(p_tok);
                if (pit == pred_defs.end()) continue;
                const auto& pf = pit->second;
                if (pf.is_unsigned || pf.def_bb != sb || pf.def_stmt <= add_si || pf.def_stmt >= si ||
                    is_non_32_64_int_loop_op(fn.stmts[pf.def_stmt])) continue;

                bool matched_k = false;
                int64_t max_k = -1;
                int64_t kv = 0;
                if (pf.lhs == t_reg && parse_ptx_int64(pf.rhs, kv)) {
                    if (reset_on_true) {
                        if (pf.cmp == "gt") { max_k = kv; matched_k = true; }
                        else if (pf.cmp == "ge") { max_k = kv - 1; matched_k = true; }
                        else if (pf.cmp == "eq" && c_step == 1 && c_init < kv) { max_k = kv - 1; matched_k = true; }
                    } else {
                        if (pf.cmp == "le") { max_k = kv; matched_k = true; }
                        else if (pf.cmp == "lt") { max_k = kv - 1; matched_k = true; }
                    }
                } else if (pf.rhs == t_reg && parse_ptx_int64(pf.lhs, kv)) {
                    if (reset_on_true) {
                        if (pf.cmp == "lt") { max_k = kv; matched_k = true; }
                        else if (pf.cmp == "le") { max_k = kv - 1; matched_k = true; }
                        else if (pf.cmp == "eq" && c_step == 1 && c_init < kv) { max_k = kv - 1; matched_k = true; }
                    } else {
                        if (pf.cmp == "ge") { max_k = kv; matched_k = true; }
                        else if (pf.cmp == "gt") { max_k = kv - 1; matched_k = true; }
                    }
                }
                if (!matched_k || max_k < 0 || max_k > 65535) continue;
                if (c_init + c_step < 0 || c_init > max_k) continue;

                // Soundness: if c_init < 0 (e.g. Triton's -1 pre-init), every in-loop use of r OTHER than
                // `add t_reg, r, c_step` must be strictly dominated by this selp!
                if (c_init < 0) {
                    bool safe_uses = true;
                    for (int ubb : lp.body_blocks) {
                        const auto& ublk = fn.blocks[ubb];
                        for (int usi = ublk.start_stmt; usi < ublk.end_stmt; ++usi) {
                            if (usi == add_si) continue;
                            const auto& ust = fn.stmts[usi];
                            if (ust.kind != PtxStmtKind::Instruction) continue;
                            bool uses_r = false;
                            for (const auto& u : ust.uses) {
                                if (u == r) { uses_r = true; break; }
                            }
                            if (!uses_r) continue;
                            if (ubb == sb) {
                                if (usi <= si) { safe_uses = false; break; }
                            } else if (!fn.dominates(sb, ubb)) {
                                safe_uses = false;
                                break;
                            }
                        }
                        if (!safe_uses) break;
                    }
                    if (!safe_uses) continue;
                }

                IvFact rf;
                rf.is_nonneg = true;
                rf.has_const_range = true;
                rf.min_val = 0;
                rf.max_val = max_k;
                rf.is_cta_uniform = true;
                rf.known_align_mult = 1;
                rf.ring_loop_header = (c_init < 0) ? lp.header_block : -1;
                iv_facts[r] = rf;
            }
        }
    }
}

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

std::vector<bool> compute_warp_uniform_blocks(
    const PtxFunction& fn,
    const std::unordered_map<std::string, SymbolicExpr>& exprs) {
    return compute_uniform_blocks_impl(fn, exprs, /*warp_level=*/true);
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
            // mask is provably 0xFFFFFFFF, and either .reqntid % 32 == 0 OR host EntryPrecondition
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
