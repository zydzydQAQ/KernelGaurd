#pragma once

#include "kernelguard/ptx_rewriter.hpp"
#include "ptx_ir_internal.hpp"
#include "sace_internal.hpp"

#include <cstdint>
#include <ostream>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace kernelguard {

constexpr int KG_MAX_CALLER_LOCAL_SLOTS = 4;

struct KgSharedRegion {
    std::string name;
    uint32_t byte_size = 0;
};

struct UserSharedRegion {
    std::string name;
    bool is_extern = false;
    uint64_t byte_size = 0;
};

struct ParamHoistPlan {
    bool need_read = false;
    bool need_write = false;
    uint64_t common_read_w = 0;   // > 1 => %kg_rsize_k stores pre-subtracted (rsize >= w ? rsize - (w-1) : 0)
    uint64_t common_write_w = 0;  // > 1 => %kg_wsize_k stores pre-subtracted (wsize >= w ? wsize - (w-1) : 0)
    uint32_t folded_read_align = 0;  // > 1 => param alignment already verified in prologue (rsize=0 if misaligned)
    uint32_t folded_write_align = 0; // > 1 => param alignment already verified in prologue (wsize=0 if misaligned)
};

struct PendingBbFault {
    bool active = false;
    uint32_t fault_bit = 0;
    int first_site_id = 0;
    bool check_reward_tamper = false;
    bool check_generic_shared = false;
    int count = 0;
};

struct ModuleCallGraphInfo {
    std::unordered_set<std::string> defined_funcs;
    std::unordered_map<std::string, std::vector<std::string>> func_call_adj;
    std::unordered_map<std::string, bool> func_uses_reg_params;
    std::vector<uint32_t> fn_static_smem_bytes;

    // Inter-procedural properties propagated after per-function SACE analysis
    std::unordered_set<std::string> instrumented_funcs;
    std::unordered_set<std::string> func_has_barrier;
    std::unordered_set<std::string> func_has_wbar;
    std::unordered_set<std::string> func_has_its_wcoll;
    std::unordered_set<std::string> func_has_async_abort;
    std::unordered_set<std::string> func_needs_caller_locals;
    std::unordered_map<std::string, int> func_caller_local_slots;
    bool module_needs_shared_bar_state = false;
    bool module_needs_shared_wbar_state = false;
    bool module_needs_shared_its_state = false;
};

struct EmitContext {
    std::ostringstream& body;
    std::ostringstream& cold;
    const PtxModule& mod;
    const PtxFunction& fn;
    const FunctionAnalysisResult& ana;
    const RewriteConfig& cfg;
    const ModuleCallGraphInfo& cg;
    const std::unordered_map<int, int>& partial_bar_id_to_slot;
    const std::vector<KgSharedRegion>& kg_shared_regions;
    const std::unordered_set<int>& hoisted_ptr_params;
    const std::unordered_map<int, ParamHoistPlan>& hoist_plans;
    const std::unordered_set<std::string>& fn_labels;
    int& site_counter;

    int fid = 0;
    std::string pfx{};
    std::string safe_exit{};
    int target_sm = 0;

    std::string bar_state{};
    std::string bar_lanes{};
    std::string pbar_state{};
    std::string pbar_lanes{};
    std::string wbar_mask{};
    std::string wbar_done{};
    std::string its_state{};

    bool has_soft_barriers = false;
    bool has_soft_wbar = false;
    bool has_its_wcoll = false;
    bool use_mod_bar_state = false;
    uint32_t eff_uniform_bars_kept = 0;
    bool force_demote_all_bars = false;
    bool enable_checked_warp_guards = false;
    int wd_bar_id = -1;

    uint32_t fn_static_smem_total = 0;
    uint32_t kg_smem_total = 0;
    int my_caller_local_slots = 0;

    bool force_dynamic_for_sace = false;
    bool force_watchdog_only = false;
    std::string ctx_reload_inst{};
    std::string label_suffix{};

    // Derived per-body state populated by init_emit_context_derived_state
    std::vector<UserSharedRegion> user_shared_regions{};
    bool can_enumerate_user_shared = false;
    std::vector<PtxConstDecl> all_const_decls{};
    std::unordered_map<int, int> latch_to_loop{};
    bool use_atomic_free_fault = false;

    // Mutable statement-cursor state
    int bdepth = 0;
    PendingBbFault pending_bb{};
};

struct EmitFunctionRequest {
    const PtxModule& mod;
    const PtxFunction& fn;
    const FunctionAnalysisResult& ana;
    const CanonicalPreconditionSet& canon_preconds;
    const RewriteConfig& cfg;
    const ModuleCallGraphInfo& cg;

    int fid = 0;
    std::string emitted_name{};
    uint32_t fn_static_smem_bytes = 0;
    int my_caller_local_slots = 0;
    bool force_checked_mode = false;
    bool inline_slow_fallback = false;
    bool force_watchdog_only = false;
    bool calls_instrumented_func = false;
    bool calls_bar_func = false;
    bool calls_wbar_func = false;
    bool calls_its_wcoll_func = false;
    bool calls_async_abort_func = false;
};

struct PtrHoistEmitSpec {
    const PtxFunction& fn;
    const std::vector<int>& ptr_indices;
    const std::unordered_map<int, ParamHoistPlan>& hoist_plans;

    int fid = 0;
    std::string tag{};
    std::string ctx_reload_inst{};
};

struct SoftBarInitSpec {
    const std::vector<int>& partial_bar_ids;

    std::string tag{};
    std::string bar_state{};
    std::string bar_lanes{};
    std::string pbar_state{};
    std::string pbar_lanes{};
    std::string wbar_mask{};
    std::string wbar_done{};
    std::string its_state{};
    bool init_cta_bar = false;
    bool init_wbar = false;
    bool init_its_wcoll = false;
    bool init_shared_mem = false;
    int init_bar_id = -1;
};

struct GridDrainInitSpec {
    std::string tag{};
    std::string exit_lbl{};
    std::string bar_state{};
    std::string wbar_done{};
    std::string its_state{};
    std::string uabort_sym{};
    int uabort_bar_id = -1;
    bool clamping_only_sfi = false;
    bool atomic_free_fault = false;
    bool init_wd = false;
    bool init_wall_to = false;
    uint32_t body_uniform_bars = 0;
    bool body_has_soft_bars = false;
    bool body_has_soft_wbar = false;
    bool body_has_its_wcoll = false;
};

// Admission Gate & Inter-Procedural `.func` Call-Graph Pass (src/ptx/admission_gate.cpp)
bool check_source_admission(const std::string& ptx_source,
                            const RewriteConfig& cfg,
                            std::string& out_error);

bool run_module_admission_gate(const PtxModule& mod,
                               const RewriteConfig& cfg,
                               ModuleCallGraphInfo& out_cg,
                               std::string& out_error);

void propagate_interprocedural_func_effects(const PtxModule& mod,
                                            const std::vector<FunctionAnalysisResult>& analyses,
                                            const RewriteConfig& cfg,
                                            ModuleCallGraphInfo& cg);

void demote_caller_barriers_for_async_callees(const PtxModule& mod,
                                              const ModuleCallGraphInfo& cg,
                                              std::vector<FunctionAnalysisResult>& analyses);

// Shared Codegen Utilities (src/ptx/sfi_emit.cpp)
std::string zero_init_instruction_for_reg(const std::string& reg,
                                          const PtxFunction& fn,
                                          const std::vector<std::string>& op_mods);
bool is_reg_64bit(const std::string& reg, const PtxFunction& fn);
int pick_free_barrier_id(const PtxFunction& fn, std::unordered_set<int>& reserved);
std::string format_stmt_with_label_suffix(const PtxStmt& st,
                                          const std::unordered_set<std::string>& fn_labels,
                                          const std::string& suffix);
std::string replace_first_mem_bracket(const std::string& bare_inst, const std::string& new_addr_reg);
int parse_sm_version(const std::string& target_arch);
std::string append_args_to_call_bare(const std::string& bare_inst,
                                     const std::string& call_target,
                                     const std::string& extra_args_csv);
void emit_zero_return_params(std::ostream& out, const PtxFunction& fn, bool has_kg_regs);

// Memory SFI, Hoisted Bounds, cp.async, TMA & WGMMA Emission (src/ptx/sfi_emit.cpp)
void init_emit_context_derived_state(EmitContext& ctx);

std::unordered_map<int, ParamHoistPlan> compute_param_hoist_plans(
    const PtxFunction& fn,
    const FunctionAnalysisResult& ana,
    const RewriteConfig& cfg,
    bool include_fast_body,
    bool include_slow_body);

void emit_ptr_param_hoist_block(std::ostream& out,
                                std::ostream& cold,
                                const PtrHoistEmitSpec& spec);

void emit_set_local_abort_flags(const EmitContext& ctx, std::ostream& os);
void flush_bb_fault(EmitContext& ctx);
void emit_memory_instruction(EmitContext& ctx, const PtxStmt& st, bool wcoll_guard_here);

// Soft Barriers, Warp Collectives, Watchdogs, Traps & Call Rewriting (src/ptx/barrier_watchdog_emit.cpp)
void emit_soft_bar_init(std::ostream& os, const SoftBarInitSpec& spec);
void emit_grid_drain_and_watchdog_init(std::ostream& os, const GridDrainInitSpec& spec);
void emit_loop_watchdog(EmitContext& ctx, const PtxStmt& st);
void emit_soft_assert_or_trap(EmitContext& ctx, const PtxStmt& st);
bool emit_func_call_rewriting(EmitContext& ctx, const PtxStmt& st);
void emit_soft_warp_barrier(EmitContext& ctx, const PtxStmt& st);
void emit_warp_collective_guard(EmitContext& ctx, const PtxStmt& st);
void emit_soft_cta_barrier(EmitContext& ctx, const PtxStmt& st, const BarrierPlan& bplan);

} // namespace kernelguard
