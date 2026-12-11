#pragma once

#include "kernelguard/abi.hpp"
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace kernelguard {

enum class CtxAbiMode {
    ExtraParam,   // Default: append `.param .u64 __kg_ctx` (multi-stream safe)
    ConstSymbol   // Module-scope `.visible .global .align 8 .u64 __kg_ctx_global` (zero ABI change)
};

enum class EntryEmitMode {
    EagerMultiVersion,  // Default (hot operators): Fast + [__kg_wd] + __kg_checked in one PTX
    SingleFastOnly,     // Stage-1 Lazy: emit ONLY the lean SACE Fast entry (zero clones)
    SingleWatchdogOnly, // Stage-1 Lazy on-demand: emit ONLY the watchdog-only entry
    SingleCheckedOnly   // Stage-1 Lazy on-demand: emit ONLY the full dynamic checked entry
};

struct AnalysisConfig {
    bool enable_sace = true;
    bool enable_uniform_hoisting = true;
    bool enable_static_barrier_proof = true;
    bool enable_loop_watchdog = true;
    bool enable_shared_checks = true;
    bool enable_local_checks = true;
    bool write_only_sfi = false;
    bool allow_unverified_sm90_wgmma = false; // Fail-closed on Hopper sm_90a wgmma.* pending H100 silicon validation
};

struct RewriteConfig {
    AnalysisConfig analysis;
    CtxAbiMode abi_mode = CtxAbiMode::ExtraParam;
    bool inject_soft_preemption = true;
    bool inject_barrier_guards = true;
    bool emit_debug_comments = false;
    // Deliberately false at this raw layer: with dual entry, the kernel's own symbol is the unchecked Fast
    // entry, which is only safe when launched through the Launch Planner. Planner-backed facades (Python,
    // SandboxRuntime) opt in explicitly. Safe-by-default (ADR-0005 Implementation Notes).
    bool enable_dual_entry_dispatch = false;
    EntryEmitMode entry_emit_mode = EntryEmitMode::EagerMultiVersion;
    bool clamping_only_sfi = false;
    bool allow_vprintf = false;

    // PTX Admission Gate sanity caps (0 = unlimited); see limits.hpp
    size_t max_source_bytes = KG_ADMISSION_MAX_SOURCE_BYTES;
    uint32_t max_virtual_regs = KG_ADMISSION_MAX_VIRTUAL_REGS;
    size_t max_rewritten_bytes = KG_ADMISSION_MAX_REWRITTEN_BYTES;
};

enum class ParamScalarKind {
    U8,
    S8,
    U16,
    S16,
    U32,
    S32,
    U64,
    S64,
    F16,
    F32,
    F64,
    ByteArray
};

struct ParamAbiDesc {
    std::string name;
    std::string ptx_type;
    ParamScalarKind kind = ParamScalarKind::U32;
    uint32_t byte_size = 4;
    uint32_t align = 1;
    bool is_pointer = false;
};

enum class DispatchTier : uint8_t {
    Fast = 0,
    Watchdog = 1,
    Checked = 2
};

struct LaunchRegionsView {
    const KGRegionDesc* data = nullptr;
    size_t count = 0;
    uint64_t ref_base = 0;
    uint64_t ref_end = 0;
};

struct LaunchRequest {
    const uint64_t* raw_params = nullptr;
    size_t count = 0;
    LaunchDims dims{};
    LaunchPolicy policy{};
    bool skip_ctx_if_unused = false;
};

struct FastLaunchDecision {
    DispatchTier tier = DispatchTier::Fast;
    bool preconditions_satisfied = true;
    bool needs_ctx_upload = true;
};

struct PreparedLaunch {
    KernelGuardCtx host_ctx{};
    std::vector<KGRegionDesc> sorted_regions;
    std::string target_entry;
    bool preconditions_satisfied = true;
    bool used_checked_clone = false;
    bool used_watchdog_clone = false;
};

struct CanonicalPreconditionSet;

// Cohesive, immutable per-entry launch plan encapsulating lowered `.param` ABI layouts,
// canonical SACE preconditions, and 3-tier fast / watchdog-only / checked entry selection.
class RewrittenEntryPlan {
public:
    RewrittenEntryPlan() = default;
    RewrittenEntryPlan(std::string entry_name,
                       std::string checked_entry_name,
                       std::vector<ParamAbiDesc> params,
                       std::shared_ptr<const CanonicalPreconditionSet> preconds,
                       bool fast_entry_uses_ctx = true,
                       std::string watchdog_entry_name = "",
                       uint32_t entry_static_smem_bytes = 0);

    const std::string& entry_name() const { return entry_name_; }
    const std::string& checked_entry_name() const { return checked_entry_name_; }
    const std::string& watchdog_entry_name() const { return watchdog_entry_name_; }
    bool has_checked_clone() const { return !checked_entry_name_.empty(); }
    bool has_watchdog_clone() const { return !watchdog_entry_name_.empty(); }
    bool fast_entry_uses_ctx() const { return fast_entry_uses_ctx_; }
    uint32_t entry_static_smem_bytes() const { return entry_static_smem_bytes_; }
    size_t orig_param_count() const { return params_.size(); }
    const std::vector<ParamAbiDesc>& params() const { return params_; }
    size_t precondition_count() const;

    // Decode `void** kernelParams` (CUDA Runtime / Driver launch ABI) into raw 64-bit slots
    std::vector<uint64_t> decode_cudart_args(void* const* kernel_params) const;

    // Pure-CPU launch planner: builds KernelGuardCtx, binds param_region_map, verifies canonical
    // SACE preconditions in ~30 ns, sets host_precond_ok, and selects fast vs watchdog vs checked entry.
    PreparedLaunch prepare_launch(const RegionSnapshot& snapshot,
                                  const std::vector<uint64_t>& raw_param_bits,
                                  const LaunchDims& dims = {},
                                  const LaunchPolicy& policy = {}) const;

    // Caller-optimized zero-allocation hot-path planner returning an unambiguous 3-tier verdict.
    FastLaunchDecision prepare_launch_fast(const LaunchRegionsView& regions,
                                           const LaunchRequest& request,
                                           KernelGuardCtx& out_ctx) const noexcept;

    // Legacy compatibility overload forwarding to the structured prepare_launch_fast above.
    void prepare_launch_fast(const std::vector<KGRegionDesc>& sorted_regions,
                             uint64_t ref_base,
                             uint64_t ref_end,
                             const std::vector<uint64_t>& raw_param_bits,
                             const LaunchDims& dims,
                             const LaunchPolicy& policy,
                             KernelGuardCtx& out_ctx,
                             bool& out_precond_ok,
                             bool& out_used_checked_clone,
                             bool* out_used_watchdog_clone = nullptr,
                             bool skip_ctx_if_fast_unused = false) const;

    PreparedLaunch prepare_launch_from_cudart(const RegionSnapshot& snapshot,
                                              void* const* kernel_params,
                                              const LaunchDims& dims = {},
                                              const LaunchPolicy& policy = {}) const;

private:
    std::string entry_name_;
    std::string checked_entry_name_;
    std::string watchdog_entry_name_;
    std::vector<ParamAbiDesc> params_;
    std::shared_ptr<const CanonicalPreconditionSet> preconds_;
    bool fast_entry_uses_ctx_ = true;
    uint32_t entry_static_smem_bytes_ = 0;
};

struct RewriteStats {
    double parse_ms = 0.0;
    double analysis_ms = 0.0;
    double rewrite_ms = 0.0;
    double total_ms = 0.0;

    uint32_t num_entries = 0;
    uint32_t total_global_mem_ops = 0;
    uint32_t total_shared_mem_ops = 0;
    uint32_t total_local_mem_ops = 0;
    uint32_t eliminated_static_affine = 0;
    uint32_t eliminated_static_shared = 0;
    uint32_t eliminated_static_local = 0;
    uint32_t eliminated_coalesced = 0;
    uint32_t dynamic_fast_checks = 0;
    uint32_t dynamic_scan_checks = 0;
    uint32_t entry_preconditions = 0;
    uint32_t total_barriers = 0;
    uint32_t uniform_barriers_kept = 0;
    uint32_t soft_barriers_rewritten = 0;
    uint32_t instrumented_loop_backedges = 0;

    // Disaggregated .global SACE failure attribution counters (sum == uneliminated .global ops)
    uint32_t global_fail_non_param_base = 0;
    uint32_t global_fail_non_affine_index = 0;
    uint32_t global_fail_missing_bound_guard = 0;
    uint32_t global_fail_s32_overflow = 0;
    uint32_t global_fail_alignment = 0;
    uint32_t global_fail_other = 0;

    double elimination_ratio() const {
        uint32_t total = total_global_mem_ops + total_shared_mem_ops;
        if (total == 0) return 0.0;
        uint32_t elim = eliminated_static_affine + eliminated_static_shared + eliminated_coalesced;
        return static_cast<double>(elim) / static_cast<double>(total);
    }
};

struct RewriteResult {
    std::string rewritten_ptx;
    RewriteStats stats;
    std::vector<std::string> entry_names;
    std::unordered_map<std::string, RewrittenEntryPlan> entry_plans;
    bool success = true;
    std::string error_msg;

    const RewrittenEntryPlan* find_entry_plan(const std::string& name) const {
        auto it = entry_plans.find(name);
        return (it != entry_plans.end()) ? &it->second : nullptr;
    }
};

RewriteResult rewrite_ptx(const std::string& ptx_source, const RewriteConfig& cfg = {});

// Pure-CPU PTX / Fatbin container inspectors (zero CUDA driver dependency)
bool looks_like_ptx_image(const void* image, std::string& out_ptx);
bool extract_ptx_from_fatbin(const void* fat_cubin, std::string& out_ptx, int target_sm = 0);
bool fatbin_has_any_code(const void* fat_cubin);

} // namespace kernelguard
