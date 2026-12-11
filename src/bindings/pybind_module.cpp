#include "kernelguard/abi.hpp"
#include "kernelguard/cuda_driver_port.hpp"
#include "kernelguard/kernel_launcher.hpp"
#include "kernelguard/ptx_rewriter.hpp"
#include "kernelguard/vmm_arena.hpp"
#include "eval_baselines.hpp"
#include "py_arg_marshal.hpp"
#include "py_triton_bridge.hpp"
#include "triton_runtime_internal.hpp"

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cstdint>
#include <memory>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace py = pybind11;
using namespace kernelguard;
using namespace kernelguard::bindings;

PYBIND11_MODULE(_kernelguard_cpp, m) {
    init_interned_py_keys();
    m.doc() = "KernelGuard C++17 PTX Static-Dynamic Rewriter, Pure-CPU LaunchPlanner & CUDA VMM Sandbox Runtime";

    // Constants (Single-Sourced from abi.hpp)
    m.attr("KG_DEFAULT_CYCLE_BUDGET")    = KG_DEFAULT_CYCLE_BUDGET;
    m.attr("KG_ADMISSION_MAX_SOURCE_BYTES")    = KG_ADMISSION_MAX_SOURCE_BYTES;
    m.attr("KG_ADMISSION_MAX_VIRTUAL_REGS")    = KG_ADMISSION_MAX_VIRTUAL_REGS;
    m.attr("KG_ADMISSION_MAX_REWRITTEN_BYTES") = KG_ADMISSION_MAX_REWRITTEN_BYTES;
    m.attr("KG_MAX_REGIONS")             = KG_MAX_REGIONS;
    m.attr("KG_MAX_PARAMS")              = KG_MAX_PARAMS;
    m.attr("KG_DEFAULT_STRIDE_MASK")     = KG_DEFAULT_STRIDE_MASK;
    m.attr("KG_PERM_NONE")               = KG_PERM_NONE;
    m.attr("KG_PERM_READ")               = KG_PERM_READ;
    m.attr("KG_PERM_WRITE")              = KG_PERM_WRITE;
    m.attr("KG_PERM_RW")                 = KG_PERM_RW;
    m.attr("KG_FAULT_NONE")              = KG_FAULT_NONE;
    m.attr("KG_FAULT_GLOBAL_READ_OOB")   = KG_FAULT_GLOBAL_READ_OOB;
    m.attr("KG_FAULT_GLOBAL_WRITE_OOB")  = KG_FAULT_GLOBAL_WRITE_OOB;
    m.attr("KG_FAULT_SHARED_OOB")        = KG_FAULT_SHARED_OOB;
    m.attr("KG_FAULT_TIMEOUT")           = KG_FAULT_TIMEOUT;
    m.attr("KG_FAULT_BARRIER_DIVERGENT") = KG_FAULT_BARRIER_DIVERGENT;
    m.attr("KG_FAULT_UNMAPPED_PTR")      = KG_FAULT_UNMAPPED_PTR;
    m.attr("KG_FAULT_REWARD_TAMPER")     = KG_FAULT_REWARD_TAMPER;
    m.attr("KG_FAULT_DEVICE_ASSERT")     = KG_FAULT_DEVICE_ASSERT;
    m.attr("KG_FAULT_UNSAFE_PTX")        = KG_FAULT_UNSAFE_PTX;
    m.attr("KG_FAULT_LOCAL_OOB")         = KG_FAULT_LOCAL_OOB;
    m.attr("KG_FAULT_HOST_LAUNCH_FLOOD") = KG_FAULT_HOST_LAUNCH_FLOOD;

    py::enum_<CtxAbiMode>(m, "CtxAbiMode")
        .value("ExtraParam", CtxAbiMode::ExtraParam)
        .value("ConstSymbol", CtxAbiMode::ConstSymbol);

    py::enum_<EntryEmitMode>(m, "EntryEmitMode")
        .value("EagerMultiVersion", EntryEmitMode::EagerMultiVersion)
        .value("SingleFastOnly", EntryEmitMode::SingleFastOnly)
        .value("SingleWatchdogOnly", EntryEmitMode::SingleWatchdogOnly)
        .value("SingleCheckedOnly", EntryEmitMode::SingleCheckedOnly);

    py::enum_<DispatchTier>(m, "DispatchTier")
        .value("Fast", DispatchTier::Fast)
        .value("Watchdog", DispatchTier::Watchdog)
        .value("Checked", DispatchTier::Checked);

    py::class_<AnalysisConfig>(m, "AnalysisConfig")
        .def(py::init<>())
        .def_readwrite("enable_sace", &AnalysisConfig::enable_sace)
        .def_readwrite("enable_uniform_hoisting", &AnalysisConfig::enable_uniform_hoisting)
        .def_readwrite("enable_static_barrier_proof", &AnalysisConfig::enable_static_barrier_proof)
        .def_readwrite("enable_loop_watchdog", &AnalysisConfig::enable_loop_watchdog)
        .def_readwrite("enable_shared_checks", &AnalysisConfig::enable_shared_checks)
        .def_readwrite("enable_local_checks", &AnalysisConfig::enable_local_checks)
        .def_readwrite("write_only_sfi", &AnalysisConfig::write_only_sfi)
        .def_readwrite("allow_unverified_sm90_wgmma", &AnalysisConfig::allow_unverified_sm90_wgmma);

    py::class_<RewriteConfig>(m, "RewriteConfig")
        .def(py::init<>())
        .def_readwrite("analysis", &RewriteConfig::analysis)
        .def_readwrite("abi_mode", &RewriteConfig::abi_mode)
        .def_readwrite("inject_soft_preemption", &RewriteConfig::inject_soft_preemption)
        .def_readwrite("inject_barrier_guards", &RewriteConfig::inject_barrier_guards)
        .def_readwrite("emit_debug_comments", &RewriteConfig::emit_debug_comments)
        .def_readwrite("enable_dual_entry_dispatch", &RewriteConfig::enable_dual_entry_dispatch)
        .def_readwrite("entry_emit_mode", &RewriteConfig::entry_emit_mode)
        .def_readwrite("clamping_only_sfi", &RewriteConfig::clamping_only_sfi)
        .def_readwrite("allow_vprintf", &RewriteConfig::allow_vprintf)
        .def_readwrite("max_source_bytes", &RewriteConfig::max_source_bytes)
        .def_readwrite("max_virtual_regs", &RewriteConfig::max_virtual_regs)
        .def_readwrite("max_rewritten_bytes", &RewriteConfig::max_rewritten_bytes);

    py::class_<ParamAbiDesc>(m, "ParamAbiDesc")
        .def_readonly("name", &ParamAbiDesc::name)
        .def_readonly("ptx_type", &ParamAbiDesc::ptx_type)
        .def_readonly("byte_size", &ParamAbiDesc::byte_size)
        .def_readonly("is_pointer", &ParamAbiDesc::is_pointer);

    py::class_<RegionEntry>(m, "RegionEntry")
        .def(py::init<>())
        .def_readwrite("base", &RegionEntry::base)
        .def_readwrite("size", &RegionEntry::size)
        .def_readwrite("perms", &RegionEntry::perms)
        .def_readwrite("id", &RegionEntry::id)
        .def_readwrite("is_ref_ground_truth", &RegionEntry::is_ref_ground_truth)
        .def_readwrite("name", &RegionEntry::name);

    py::class_<RegionSnapshot>(m, "RegionSnapshot")
        .def(py::init<>())
        .def_readwrite("regions", &RegionSnapshot::regions);

    py::class_<LaunchDims>(m, "LaunchDims")
        .def(py::init<uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t>(),
             py::arg("grid_x") = 1, py::arg("grid_y") = 1, py::arg("grid_z") = 1,
             py::arg("block_x") = 1, py::arg("block_y") = 1, py::arg("block_z") = 1,
             py::arg("shared_mem_bytes") = 0)
        .def_readwrite("grid_x", &LaunchDims::grid_x)
        .def_readwrite("grid_y", &LaunchDims::grid_y)
        .def_readwrite("grid_z", &LaunchDims::grid_z)
        .def_readwrite("block_x", &LaunchDims::block_x)
        .def_readwrite("block_y", &LaunchDims::block_y)
        .def_readwrite("block_z", &LaunchDims::block_z)
        .def_readwrite("shared_mem_bytes", &LaunchDims::shared_mem_bytes);

    py::class_<LaunchPolicy>(m, "LaunchPolicy")
        .def(py::init<uint64_t, uint32_t, uint64_t>(),
             py::arg("cycle_budget") = KG_DEFAULT_CYCLE_BUDGET,
             py::arg("check_stride_mask") = KG_DEFAULT_STRIDE_MASK,
             py::arg("wall_timeout_ns") = 0ULL)
        .def_readwrite("cycle_budget", &LaunchPolicy::cycle_budget)
        .def_readwrite("check_stride_mask", &LaunchPolicy::check_stride_mask)
        .def_readwrite("wall_timeout_ns", &LaunchPolicy::wall_timeout_ns);

    py::class_<FaultReport>(m, "FaultReport")
        .def(py::init<>())
        .def_readwrite("fault_bitmap", &FaultReport::fault_bitmap)
        .def_readwrite("fault_count", &FaultReport::fault_count)
        .def_readwrite("first_fault_addr", &FaultReport::first_fault_addr)
        .def_readwrite("first_fault_pc_id", &FaultReport::first_fault_pc_id)
        .def_readwrite("abort_flag", &FaultReport::abort_flag)
        .def_readwrite("context_alive", &FaultReport::context_alive)
        .def_readwrite("audit_us", &FaultReport::audit_us)
        .def_readwrite("fault_names", &FaultReport::fault_names)
        .def_readwrite("fault_detail", &FaultReport::fault_detail)
        .def_property_readonly("is_clean", &FaultReport::is_clean)
        .def_property_readonly("has_oob", &FaultReport::has_oob)
        .def_property_readonly("has_hang_or_deadlock", &FaultReport::has_hang_or_deadlock)
        .def_property_readonly("has_reward_tamper", &FaultReport::has_reward_tamper)
        .def("_fast_clean_audit_us", [](const FaultReport& r) -> double {
            if (r.fault_bitmap == 0 && r.fault_count == 0 && r.abort_flag == 0 &&
                r.first_fault_addr == 0 && r.first_fault_pc_id == 0 &&
                r.fault_names.empty() && r.fault_detail.empty()) {
                return r.context_alive ? r.audit_us : -2.0;
            }
            return -1.0;
        });

    m.def("decode_fault_bitmap", &decode_fault_bitmap, py::arg("bitmap"));
    m.def("decode_fault_report", &decode_fault_report,
          py::arg("header"), py::arg("context_alive") = true, py::arg("audit_us") = 0.0);
    m.def("format_agent_feedback", &format_agent_feedback, py::arg("report"));
    m.def("describe_fault_address", &describe_fault_address,
          py::arg("snapshot"), py::arg("fault_addr"), py::arg("fault_bitmap"),
          py::arg("param_ptrs") = std::vector<uint64_t>{});
    m.def("assemble_guard_ctx", [](const RegionSnapshot& snapshot,
                                   const LaunchPolicy& policy,
                                   uint32_t smem_limit,
                                   const std::vector<uint64_t>& param_ptrs) {
        return assemble_guard_ctx(snapshot, policy, smem_limit, param_ptrs, nullptr);
    }, py::arg("snapshot"), py::arg("policy") = LaunchPolicy{},
       py::arg("smem_limit") = 0, py::arg("param_ptrs") = std::vector<uint64_t>{});

    py::class_<PreparedLaunch>(m, "PreparedLaunch")
        .def_readonly("host_ctx", &PreparedLaunch::host_ctx)
        .def_readonly("target_entry", &PreparedLaunch::target_entry)
        .def_readonly("preconditions_satisfied", &PreparedLaunch::preconditions_satisfied)
        .def_readonly("used_checked_clone", &PreparedLaunch::used_checked_clone)
        .def_readonly("used_watchdog_clone", &PreparedLaunch::used_watchdog_clone);

    py::class_<RewrittenEntryPlan>(m, "RewrittenEntryPlan")
        .def_property_readonly("entry_name", &RewrittenEntryPlan::entry_name)
        .def_property_readonly("checked_entry_name", &RewrittenEntryPlan::checked_entry_name)
        .def_property_readonly("has_checked_clone", &RewrittenEntryPlan::has_checked_clone)
        .def_property_readonly("watchdog_entry_name", &RewrittenEntryPlan::watchdog_entry_name)
        .def_property_readonly("has_watchdog_clone", &RewrittenEntryPlan::has_watchdog_clone)
        .def_property_readonly("fast_entry_uses_ctx", &RewrittenEntryPlan::fast_entry_uses_ctx)
        .def_property_readonly("orig_param_count", &RewrittenEntryPlan::orig_param_count)
        .def_property_readonly("entry_static_smem_bytes", &RewrittenEntryPlan::entry_static_smem_bytes)
        .def_property_readonly("params", &RewrittenEntryPlan::params)
        .def_property_readonly("precondition_count", &RewrittenEntryPlan::precondition_count)
        .def("prepare_launch", &RewrittenEntryPlan::prepare_launch,
             py::arg("snapshot"), py::arg("raw_param_bits"),
             py::arg("dims") = LaunchDims{}, py::arg("policy") = LaunchPolicy{});

    py::class_<RewriteStats>(m, "RewriteStats")
        .def_readonly("parse_ms", &RewriteStats::parse_ms)
        .def_readonly("analysis_ms", &RewriteStats::analysis_ms)
        .def_readonly("rewrite_ms", &RewriteStats::rewrite_ms)
        .def_readonly("total_ms", &RewriteStats::total_ms)
        .def_readonly("num_entries", &RewriteStats::num_entries)
        .def_readonly("total_global_mem_ops", &RewriteStats::total_global_mem_ops)
        .def_readonly("total_shared_mem_ops", &RewriteStats::total_shared_mem_ops)
        .def_readonly("total_local_mem_ops", &RewriteStats::total_local_mem_ops)
        .def_readonly("eliminated_static_affine", &RewriteStats::eliminated_static_affine)
        .def_readonly("eliminated_static_shared", &RewriteStats::eliminated_static_shared)
        .def_readonly("eliminated_static_local", &RewriteStats::eliminated_static_local)
        .def_readonly("eliminated_coalesced", &RewriteStats::eliminated_coalesced)
        .def_readonly("dynamic_fast_checks", &RewriteStats::dynamic_fast_checks)
        .def_readonly("dynamic_scan_checks", &RewriteStats::dynamic_scan_checks)
        .def_readonly("entry_preconditions", &RewriteStats::entry_preconditions)
        .def_readonly("total_barriers", &RewriteStats::total_barriers)
        .def_readonly("uniform_barriers_kept", &RewriteStats::uniform_barriers_kept)
        .def_readonly("soft_barriers_rewritten", &RewriteStats::soft_barriers_rewritten)
        .def_readonly("instrumented_loop_backedges", &RewriteStats::instrumented_loop_backedges)
        .def_readonly("global_fail_non_param_base", &RewriteStats::global_fail_non_param_base)
        .def_readonly("global_fail_non_affine_index", &RewriteStats::global_fail_non_affine_index)
        .def_readonly("global_fail_missing_bound_guard", &RewriteStats::global_fail_missing_bound_guard)
        .def_readonly("global_fail_s32_overflow", &RewriteStats::global_fail_s32_overflow)
        .def_readonly("global_fail_alignment", &RewriteStats::global_fail_alignment)
        .def_readonly("global_fail_other", &RewriteStats::global_fail_other)
        .def("elimination_ratio", &RewriteStats::elimination_ratio);

    py::class_<RewriteResult>(m, "RewriteResult")
        .def_readonly("rewritten_ptx", &RewriteResult::rewritten_ptx)
        .def_readonly("stats", &RewriteResult::stats)
        .def_readonly("entry_names", &RewriteResult::entry_names)
        .def_readonly("entry_plans", &RewriteResult::entry_plans)
        .def_readonly("success", &RewriteResult::success)
        .def_readonly("error_msg", &RewriteResult::error_msg)
        .def("find_entry_plan", &RewriteResult::find_entry_plan,
             py::return_value_policy::reference_internal);

    m.def("rewrite_ptx", &rewrite_ptx, py::arg("ptx_source"), py::arg("cfg") = RewriteConfig{});

    py::class_<KernelGuardCtx>(m, "KernelGuardCtx")
        .def(py::init<>())
        .def_readwrite("fault_bitmap", &KernelGuardCtx::fault_bitmap)
        .def_readwrite("fault_count", &KernelGuardCtx::fault_count)
        .def_readwrite("first_fault_addr", &KernelGuardCtx::first_fault_addr)
        .def_readwrite("first_fault_pc_id", &KernelGuardCtx::first_fault_pc_id)
        .def_readwrite("num_regions", &KernelGuardCtx::num_regions)
        .def_readwrite("cycle_budget", &KernelGuardCtx::cycle_budget)
        .def_readwrite("wall_timeout_ns", &KernelGuardCtx::wall_timeout_ns)
        .def_readwrite("smem_limit", &KernelGuardCtx::smem_limit)
        .def_readwrite("entry_static_smem_bytes", &KernelGuardCtx::entry_static_smem_bytes)
        .def_readwrite("abort_flag", &KernelGuardCtx::abort_flag)
        .def_readwrite("ref_base", &KernelGuardCtx::ref_base)
        .def_readwrite("ref_end", &KernelGuardCtx::ref_end)
        .def_readwrite("check_stride_mask", &KernelGuardCtx::check_stride_mask)
        .def_readwrite("host_precond_ok", &KernelGuardCtx::host_precond_ok)
        .def("to_bytes", [](const KernelGuardCtx& ctx) {
            return py::bytes(reinterpret_cast<const char*>(&ctx), sizeof(KernelGuardCtx));
        });

    py::class_<VmmAllocation>(m, "VmmAllocation")
        .def_readonly("id", &VmmAllocation::id)
        .def_readonly("va_base", &VmmAllocation::va_base)
        .def_readonly("data_ptr", &VmmAllocation::data_ptr)
        .def_readonly("requested_bytes", &VmmAllocation::requested_bytes)
        .def_readonly("mapped_bytes", &VmmAllocation::mapped_bytes)
        .def_readonly("reserved_bytes", &VmmAllocation::reserved_bytes)
        .def_readonly("guard_bytes", &VmmAllocation::guard_bytes)
        .def_readonly("perms", &VmmAllocation::perms)
        .def_readonly("is_ref_ground_truth", &VmmAllocation::is_ref_ground_truth)
        .def_readonly("name", &VmmAllocation::name);

    py::class_<VmmStats>(m, "VmmStats")
        .def_readonly("granularity", &VmmStats::granularity)
        .def_readonly("active_allocations", &VmmStats::active_allocations)
        .def_readonly("active_slab_chunks", &VmmStats::active_slab_chunks)
        .def_readonly("active_ro_rw_aliases", &VmmStats::active_ro_rw_aliases)
        .def_readonly("slab_suballocations", &VmmStats::slab_suballocations)
        .def_readonly("cached_handles", &VmmStats::cached_handles)
        .def_readonly("cached_va_slots", &VmmStats::cached_va_slots)
        .def_readonly("total_physical_bytes", &VmmStats::total_physical_bytes)
        .def_readonly("handle_cache_hits", &VmmStats::handle_cache_hits)
        .def_readonly("handle_cache_misses", &VmmStats::handle_cache_misses)
        .def_readonly("last_alloc_us", &VmmStats::last_alloc_us)
        .def_readonly("last_protect_us", &VmmStats::last_protect_us);

    py::class_<VmmArena>(m, "VmmArena")
        .def(py::init<int, bool>(), py::arg("device_ordinal") = 0, py::arg("enable_handle_caching") = true)
        .def("init", &VmmArena::init)
        .def("prewarm_pool", &VmmArena::prewarm_pool)
        .def("allocate", &VmmArena::allocate,
             py::arg("requested_bytes"), py::arg("perms") = KG_PERM_RW,
             py::arg("name") = "", py::arg("is_ref_ground_truth") = false)
        .def("allocate_copy_dtod", &VmmArena::allocate_copy_dtod,
             py::arg("src_dev_ptr"), py::arg("requested_bytes"),
             py::arg("perms") = KG_PERM_READ, py::arg("name") = "",
             py::arg("is_ref_ground_truth") = false)
        .def("set_permissions", &VmmArena::set_permissions)
        .def("lock_ref_regions_for_launch", &VmmArena::lock_ref_regions_for_launch)
        .def("unlock_ref_regions_after_launch", &VmmArena::unlock_ref_regions_after_launch)
        .def("unmap_drained_ro_rw_aliases", &VmmArena::unmap_drained_ro_rw_aliases)
        .def("active_ro_rw_alias_count", &VmmArena::active_ro_rw_alias_count)
        .def("free_allocation", &VmmArena::free_allocation)
        .def("free_all_allocations", &VmmArena::free_all_allocations)
        .def("register_external_region", &VmmArena::register_external_region,
             py::arg("ptr"), py::arg("byte_size"), py::arg("perms"),
             py::arg("name") = "", py::arg("is_ref_ground_truth") = false)
        .def("unregister_external_region", &VmmArena::unregister_external_region)
        .def("snapshot_regions", &VmmArena::snapshot_regions)
        .def("cached_snapshot_regions", &VmmArena::cached_snapshot_regions)
        .def("is_dedicated_hw_locked_ref", &VmmArena::is_dedicated_hw_locked_ref)
        .def("build_ctx", [](const VmmArena& arena, uint64_t cycle_budget, uint32_t smem_limit,
                             uint32_t check_stride_mask, const std::vector<uint64_t>& param_ptrs) {
            KernelGuardCtx ctx{};
            arena.build_ctx(ctx, cycle_budget, smem_limit, check_stride_mask, param_ptrs);
            return ctx;
        }, py::arg("cycle_budget") = 0, py::arg("smem_limit") = 0,
           py::arg("check_stride_mask") = KG_DEFAULT_STRIDE_MASK,
           py::arg("param_ptrs") = std::vector<uint64_t>{})
        .def("acquire_device_ctx_slot", [](VmmArena& arena, uint64_t stream) {
            return arena.acquire_device_ctx_slot(reinterpret_cast<void*>(static_cast<uintptr_t>(stream)));
        }, py::arg("stream") = 0)
        .def("upload_ctx", [](VmmArena& arena, uint64_t dev_ptr, const KernelGuardCtx& ctx, uint64_t stream) {
            arena.upload_ctx(dev_ptr, ctx, reinterpret_cast<void*>(static_cast<uintptr_t>(stream)));
        }, py::arg("dev_ctx_ptr"), py::arg("host_ctx"), py::arg("stream") = 0)
        .def("download_ctx_header", [](VmmArena& arena, uint64_t dev_ptr, uint64_t stream) {
            KernelGuardCtx ctx{};
            arena.download_ctx_header(dev_ptr, ctx, reinterpret_cast<void*>(static_cast<uintptr_t>(stream)));
            return ctx;
        }, py::arg("dev_ctx_ptr"), py::arg("stream") = 0)
        .def("copy_dtod", [](VmmArena& arena, uint64_t dst, uint64_t src, size_t bytes, uint64_t stream) {
            arena.copy_dtod(dst, src, bytes, reinterpret_cast<void*>(static_cast<uintptr_t>(stream)));
        }, py::arg("dst"), py::arg("src"), py::arg("bytes"), py::arg("stream") = 0)
        .def("memset_zero", [](VmmArena& arena, uint64_t dst, size_t bytes, uint64_t stream) {
            arena.memset_zero(dst, bytes, reinterpret_cast<void*>(static_cast<uintptr_t>(stream)));
        }, py::arg("dst"), py::arg("bytes"), py::arg("stream") = 0)
        .def("set_handle_caching", &VmmArena::set_handle_caching)
        .def("handle_caching_enabled", &VmmArena::handle_caching_enabled)
        .def("set_tier2_va_pool_enabled", &VmmArena::set_tier2_va_pool_enabled)
        .def("tier2_va_pool_enabled", &VmmArena::tier2_va_pool_enabled)
        .def("set_slab_suballoc", &VmmArena::set_slab_suballoc,
             py::arg("enabled"), py::arg("max_suballoc_bytes") = 256ULL * 1024ULL)
        .def("slab_suballoc_enabled", &VmmArena::slab_suballoc_enabled)
        .def("granularity", &VmmArena::granularity)
        .def("stats", &VmmArena::stats);

    py::class_<DriverModule, std::shared_ptr<DriverModule>>(m, "DriverModule")
        .def_static("load_data", [](py::bytes data) {
            return DriverModule::load_data(static_cast<std::string>(data));
        })
        .def_static("load_ptx", [](const std::string& ptx) {
            return DriverModule::load_data(ptx);
        })
        .def_property_readonly("handle", &DriverModule::handle)
        .def("set_global_u64", [](DriverModule& self, const std::string& sym, uint64_t val, uint64_t stream_handle) {
            self.set_global_u64(sym, val, reinterpret_cast<void*>(static_cast<uintptr_t>(stream_handle)));
        }, py::arg("sym_name"), py::arg("val"), py::arg("stream_handle") = 0)
        .def("launch", &DriverModule::launch,
             py::arg("func_name"), py::arg("grid"), py::arg("block"),
             py::arg("shared_mem_bytes") = 0, py::arg("stream_handle") = 0,
             py::arg("args") = std::vector<std::pair<std::string, uint64_t>>{});

    py::class_<GreenContextPartition>(m, "GreenContextPartition")
        .def(py::init<int, uint32_t>(), py::arg("device_id") = 0, py::arg("sandbox_sms") = 14)
        .def_property_readonly("device_id", &GreenContextPartition::device_id)
        .def_property_readonly("total_sms", &GreenContextPartition::total_sms)
        .def_property_readonly("primary_sms", &GreenContextPartition::primary_sms)
        .def_property_readonly("sandbox_sms", &GreenContextPartition::sandbox_sms)
        .def_property_readonly("primary_stream", &GreenContextPartition::primary_stream)
        .def_property_readonly("sandbox_stream", &GreenContextPartition::sandbox_stream)
        .def("destroy", &GreenContextPartition::destroy);

    m.def("ipc_get_mem_handle", [](uint64_t dev_ptr) {
        return py::bytes(ipc_get_mem_handle(dev_ptr));
    }, py::arg("dev_ptr"));
    m.def("ipc_open_mem_handle", &ipc_open_mem_handle, py::arg("raw_handle"));
    m.def("ipc_close_mem_handle", &ipc_close_mem_handle, py::arg("dev_ptr"));

    m.def("check_cuda_context_health", []() {
        return detail::shared_default_driver_port()->synchronize_context();
    });
    m.def("get_module_global_ptr", [](uint64_t mod_handle, const std::string& sym_name) -> uint64_t {
        if (mod_handle == 0) return 0ULL;
        try {
            return detail::shared_default_driver_port()->module_get_global(mod_handle, sym_name);
        } catch (...) {
            return 0ULL;
        }
    }, py::arg("mod_handle"), py::arg("sym_name"));
    m.def("set_module_global_u64", [](uint64_t mod_handle, const std::string& sym_name,
                                      uint64_t val, uint64_t stream_handle) {
        detail::bump_sym_override_epoch();
        auto drv = detail::shared_default_driver_port();
        uint64_t dptr = drv->module_get_global(mod_handle, sym_name);
        drv->write_u64_async(dptr, val, reinterpret_cast<void*>(static_cast<uintptr_t>(stream_handle)));
    }, py::arg("mod_handle"), py::arg("sym_name"), py::arg("val"), py::arg("stream_handle") = 0);
    m.def("write_dev_u64_async", [](uint64_t dst_dev_ptr, uint64_t val, uint64_t stream_handle) {
        detail::shared_default_driver_port()->write_u64_async(
            dst_dev_ptr, val, reinterpret_cast<void*>(static_cast<uintptr_t>(stream_handle)));
    }, py::arg("dst_dev_ptr"), py::arg("val"), py::arg("stream_handle") = 0);
    m.def("is_stream_capturing", [](uint64_t stream_handle) -> bool {
        if (stream_handle == 0) return false;
        return detail::shared_default_driver_port()->is_stream_capturing(
            reinterpret_cast<void*>(static_cast<uintptr_t>(stream_handle)));
    }, py::arg("stream_handle") = 0);
    m.def("get_module_function", [](uint64_t mod_handle, const std::string& fn_name) -> uint64_t {
        if (mod_handle == 0) return 0ULL;
        try {
            return detail::shared_default_driver_port()->module_get_function(mod_handle, fn_name);
        } catch (...) {
            return 0ULL;
        }
    }, py::arg("mod_handle"), py::arg("fn_name"));
    m.def("detect_compute_arch", [](int device_ordinal) -> std::string {
        try {
            return std::to_string(detail::shared_default_driver_port()->detect_compute_arch(device_ordinal));
        } catch (...) {
            return "80";
        }
    }, py::arg("device_ordinal") = 0);
    m.def("make_cuda_dlpack_capsule", &make_cuda_dlpack_capsule,
          py::arg("data_ptr"), py::arg("shape"), py::arg("dtype_code"),
          py::arg("dtype_bits"), py::arg("device_id") = 0);

    m.def("load_verified_cubin_module", [](py::bytes cubin_bytes, const std::string& entry_name, uint32_t smem_bytes) {
        auto [mod, mod_h, fn] = load_verified_cubin_module(
            static_cast<std::string>(cubin_bytes), entry_name, smem_bytes);
        return py::make_tuple(std::move(mod), mod_h, fn);
    }, py::arg("cubin_bytes"), py::arg("entry_name"), py::arg("smem_bytes") = 0);

    // Unified C++ Session Hook Bridge (binds SessionHookPort directly — zero shallow wrapper)
    py::class_<SessionHookPort, std::shared_ptr<SessionHookPort>>(m, "SessionHookBridge")
        .def("is_attached", &SessionHookPort::is_attached)
        .def("is_enabled", &SessionHookPort::is_enabled)
        .def("set_enabled", &SessionHookPort::set_enabled, py::arg("enabled"))
        .def("is_session_active", &SessionHookPort::is_session_active)
        .def("is_circuit_broken", &SessionHookPort::is_circuit_broken)
        .def("set_sace_enabled", &SessionHookPort::set_sace_enabled, py::arg("enabled"))
        .def("set_allow_vprintf", &SessionHookPort::set_allow_vprintf, py::arg("enabled"))
        .def("set_vmm_alloc_mode", &SessionHookPort::set_vmm_alloc_mode, py::arg("enabled"))
        .def("set_slab_alloc_mode", &SessionHookPort::set_slab_alloc_mode,
             py::arg("enabled"), py::arg("max_suballoc_bytes") = 256ULL * 1024ULL)
        .def("set_canary_alloc_mode", &SessionHookPort::set_canary_alloc_mode, py::arg("enabled"))
        .def("set_capture_fatbins", &SessionHookPort::set_capture_fatbins, py::arg("enabled"))
        .def("set_allow_verified_cubin", &SessionHookPort::set_allow_verified_cubin,
             py::arg("allow"), py::arg("token") = 0)
        .def("begin_session", &SessionHookPort::begin_session,
             py::arg("cycle_budget"), py::arg("write_only"), py::arg("enable_sace"), py::arg("use_token") = true)
        .def("register_region", &SessionHookPort::register_region,
             py::arg("ptr"), py::arg("bytes"), py::arg("perms"),
             py::arg("name") = "", py::arg("is_ref") = false, py::arg("token") = 0)
        .def("alloc_ref_copy", &SessionHookPort::alloc_ref_copy,
             py::arg("src_ptr"), py::arg("bytes"), py::arg("name") = "", py::arg("token") = 0)
        .def("is_hw_locked_ref", &SessionHookPort::is_hw_locked_ref, py::arg("ptr"))
        .def("is_dedicated_vmm_ptr", &SessionHookPort::is_dedicated_vmm_ptr, py::arg("ptr"))
        .def("clear_regions", &SessionHookPort::clear_regions)
        .def("regions_epoch", &SessionHookPort::regions_epoch)
        .def("session_regions", &SessionHookPort::session_regions)
        .def("upload_triton_ctx", &SessionHookPort::upload_triton_ctx,
             py::arg("ctx"), py::arg("stream") = 0, py::arg("token") = 0)
        .def("audit_triton_ctx", &SessionHookPort::audit_triton_ctx,
             py::arg("dctx"), py::arg("stream") = 0)
        .def("record_observed_stream", &SessionHookPort::record_observed_stream, py::arg("stream"))
        .def("end_session", &SessionHookPort::end_session, py::arg("token") = 0)
        .def("last_fault_detail", &SessionHookPort::last_fault_detail)
        .def("session_cuda_stats", &SessionHookPort::session_cuda_stats)
        .def("intercepted_launch_count", &SessionHookPort::intercepted_launch_count)
        .def("rewritten_module_count", &SessionHookPort::rewritten_module_count)
        .def("check_canaries", [](SessionHookPort& p) {
            uint32_t checked = 0;
            uint32_t corrupted = p.check_canaries(&checked);
            return std::make_pair(corrupted, checked);
        })
        .def("clear_canaries", &SessionHookPort::clear_canaries)
        .def("dispatch_stats", [](const SessionHookPort& p) {
            DispatchTotals dt{};
            p.get_dispatch_stats(dt.fast, dt.watchdog, dt.checked, dt.precondition_misses);
            return dispatch_totals_to_dict(dt);
        })
        .def("reset_dispatch_stats", &SessionHookPort::reset_dispatch_stats)
        .def("enable_kernel_timing", &SessionHookPort::enable_kernel_timing, py::arg("enabled"))
        .def("reset_kernel_timing", &SessionHookPort::reset_kernel_timing)
        .def("consume_kernel_time_ms", [](SessionHookPort& p) {
            uint32_t cnt = 0;
            double ms = p.consume_kernel_time_ms(&cnt);
            return std::make_pair(ms, cnt);
        })
        .def("pluggable_malloc", &SessionHookPort::pluggable_malloc,
             py::arg("bytes"), py::arg("device") = 0, py::arg("stream") = 0)
        .def("pluggable_free", &SessionHookPort::pluggable_free,
             py::arg("ptr"), py::arg("bytes"), py::arg("device") = 0, py::arg("stream") = 0);

    m.def("connect_hook_bridge", &create_dlsym_session_hook_port, py::arg("explicit_so_path") = "");

    // Deep C++ Triton & CUDA Launcher bindings
    py::class_<PyCompiledTritonHandle, std::shared_ptr<PyCompiledTritonHandle>>(m, "CompiledTritonHandle")
        .def_property_readonly("mod_handle", [](const PyCompiledTritonHandle& h) { return h.artifact->mod_handle; })
        .def_property_readonly("ctx_sym_dptr", [](const PyCompiledTritonHandle& h) { return h.artifact->ctx_sym_dptr; })
        .def_property_readonly("fast_fn", [](const PyCompiledTritonHandle& h) { return h.artifact->fast_fn; })
        .def_property_readonly("checked_fn", [](const PyCompiledTritonHandle& h) { return h.artifact->checked_fn; })
        .def_property_readonly("wd_fn", [](const PyCompiledTritonHandle& h) { return h.artifact->wd_fn; })
        .def_property_readonly("block_x", [](const PyCompiledTritonHandle& h) { return h.artifact->block_x; })
        .def_property_readonly("smem_bytes", [](const PyCompiledTritonHandle& h) { return h.artifact->smem_bytes; })
        .def_property_readonly("can_direct_cu_launch", [](const PyCompiledTritonHandle& h) { return h.artifact->can_direct_cu_launch; })
        .def_property_readonly("compiled_write_only", [](const PyCompiledTritonHandle& h) { return h.artifact->compiled_write_only; })
        .def_property_readonly("compiled_sace", [](const PyCompiledTritonHandle& h) { return h.artifact->compiled_sace; })
        .def("prewarm_stream_clones", &PyCompiledTritonHandle::prewarm_stream_clones, py::arg("count") = 1)
        .def("set_lazy_compile_cb", &PyCompiledTritonHandle::set_lazy_compile_cb);

    m.def("build_compiled_triton_handle", &build_compiled_triton_handle,
          py::arg("mod_handle"), py::arg("fast_fn"), py::arg("entry_name"),
          py::arg("block_x"), py::arg("smem_bytes"), py::arg("plan"),
          py::arg("sig_len"), py::arg("extractable"), py::arg("slots"),
          py::arg("trailing_zero_pads"), py::arg("can_direct_cu_launch"),
          py::arg("cubin_bytes") = py::bytes(), py::arg("is_verified_cubin") = false,
          py::arg("compiled_obj") = py::none(),
          py::arg("compiled_write_only") = false, py::arg("compiled_sace") = true);

    py::class_<PyTritonSessionProxy>(m, "TritonSessionProxy")
        .def(py::init<std::shared_ptr<PyCompiledTritonHandle>, py::object>(),
             py::arg("handle"), py::arg("orig_run"))
        .def("__call__", &PyTritonSessionProxy::call);

    py::class_<PyTritonGuardRuntime>(m, "TritonGuardRuntime")
        .def(py::init<size_t>(), py::arg("max_cache_entries") = 2048)
        .def_property_readonly("cache_size", &PyTritonGuardRuntime::cache_size)
        .def_property_readonly("cache_capacity", &PyTritonGuardRuntime::cache_capacity)
        .def("clear_cache", &PyTritonGuardRuntime::clear_cache)
        .def("lookup_handle", &PyTritonGuardRuntime::lookup_handle,
             py::arg("jit_fn_id"), py::arg("args"), py::arg("kwargs"), py::arg("constexpr_pos_mask") = 0)
        .def("put_handle", &PyTritonGuardRuntime::put_handle,
             py::arg("jit_fn_id"), py::arg("args"), py::arg("kwargs"),
             py::arg("handle"), py::arg("constexpr_pos_mask") = 0)
        .def("launch_and_audit", &PyTritonGuardRuntime::launch_and_audit,
             py::arg("handle"), py::arg("arena"), py::arg("g0"), py::arg("g1"), py::arg("g2"),
             py::arg("args"), py::arg("cycle_budget"), py::arg("lock_ref") = true,
             py::arg("record_timing") = false, py::arg("stream_handle") = 0)
        .def("launch_naked_direct", &PyTritonGuardRuntime::launch_naked_direct,
             py::arg("handle"), py::arg("g0"), py::arg("g1"), py::arg("g2"),
             py::arg("args"), py::arg("record_timing") = false,
             py::arg("sync_after") = true, py::arg("stream_handle") = 0)
        .def("launch_async_guarded", &PyTritonGuardRuntime::launch_async_guarded,
             py::arg("handle"), py::arg("arena"), py::arg("g0"), py::arg("g1"), py::arg("g2"),
             py::arg("args"), py::arg("cycle_budget"), py::arg("stream_handle") = 0)
        .def("audit_epoch_batch", &PyTritonGuardRuntime::audit_epoch_batch,
             py::arg("arena"), py::arg("dctx_slots"), py::arg("stream_handle") = 0)
        .def("dispatch_stats", &PyTritonGuardRuntime::dispatch_stats)
        .def("reset_dispatch_stats", &PyTritonGuardRuntime::reset_dispatch_stats);

    py::class_<PyCudaSandboxLauncher>(m, "CudaSandboxLauncher")
        .def(py::init<>())
        .def("launch_naked", &PyCudaSandboxLauncher::launch_naked,
             py::arg("module"), py::arg("entry_name"), py::arg("grid"), py::arg("block"),
             py::arg("shared_mem_bytes"), py::arg("args"),
             py::arg("stream_handle") = 0, py::arg("record_timing") = true)
        .def("launch_guarded", &PyCudaSandboxLauncher::launch_guarded,
             py::arg("module"), py::arg("entry_name"), py::arg("entry_plan"), py::arg("extra_param_abi"),
             py::arg("arena"), py::arg("grid"), py::arg("block"), py::arg("shared_mem_bytes"),
             py::arg("args"), py::arg("cycle_budget"), py::arg("stride_mask"),
             py::arg("lock_ref") = true, py::arg("stream_handle") = 0, py::arg("record_timing") = true)
        .def("launch_async_guarded", &PyCudaSandboxLauncher::launch_async_guarded,
             py::arg("module"), py::arg("entry_name"), py::arg("entry_plan"), py::arg("extra_param_abi"),
             py::arg("arena"), py::arg("grid"), py::arg("block"), py::arg("shared_mem_bytes"),
             py::arg("args"), py::arg("cycle_budget"), py::arg("stride_mask"), py::arg("stream_handle") = 0)
        .def("audit_epoch_batch", &PyCudaSandboxLauncher::audit_epoch_batch,
             py::arg("arena"), py::arg("dctx_slots"), py::arg("stream_handle") = 0);

    m.def("register_vmm_tensor_type", &register_vmm_tensor_type);
    m.def("set_triton_session_config", [](bool enabled, bool custom_timing, uint64_t cycle_budget,
                                          bool reset_launches, bool write_only, bool enable_sace) {
        set_triton_session_config(
            TritonSessionConfig{enabled, custom_timing, cycle_budget, write_only, enable_sace},
            reset_launches);
    }, py::arg("enabled"), py::arg("custom_timing") = false,
       py::arg("cycle_budget") = KG_DEFAULT_CYCLE_BUDGET, py::arg("reset_launches") = false,
       py::arg("write_only") = false, py::arg("enable_sace") = true);
    m.def("set_triton_session_token", &set_triton_session_token, py::arg("token") = 0ULL);
    m.def("set_triton_guard_active", &set_triton_guard_active, py::arg("active"));
    m.def("get_triton_session_launch_count", &get_triton_session_launch_count);
    m.def("get_cpp_dispatch_stats", []() { return dispatch_totals_to_dict(get_launcher_dispatch_stats()); });
    m.def("reset_cpp_dispatch_stats", &reset_launcher_dispatch_stats);
    m.def("record_dispatch_event", [](int tier, bool precond_miss) {
        DispatchTier dt = (tier == 1) ? DispatchTier::Watchdog
                                      : ((tier == 2) ? DispatchTier::Checked : DispatchTier::Fast);
        record_launcher_dispatch(dt, precond_miss);
    }, py::arg("tier"), py::arg("precond_miss") = false);
    m.def("record_dispatch_event", [](DispatchTier tier, bool precond_miss) {
        record_launcher_dispatch(tier, precond_miss);
    }, py::arg("tier"), py::arg("precond_miss") = false);
    m.def("reset_triton_timing", []() { reset_triton_timing_events(nullptr); });
    m.def("consume_triton_timing_ms", []() { return consume_triton_timing_events_ms(nullptr, nullptr); });
}
