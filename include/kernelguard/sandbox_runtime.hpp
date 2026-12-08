#pragma once

#include "kernelguard/abi.hpp"
#include "kernelguard/cuda_driver_port.hpp"
#include "kernelguard/ptx_rewriter.hpp"
#include "kernelguard/vmm_arena.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace kernelguard {

// Instantiable C++ runtime controller encapsulating VmmArena, deferred async VMM unmapping,
// fatbin/module SACE dual-entry caching with LRU eviction, CUevent kernel timing, and Canary tracking.
class SandboxRuntime {
public:
    explicit SandboxRuntime(std::shared_ptr<CudaDriverPort> driver = nullptr,
                            size_t max_cached_fatbins = 64);
    ~SandboxRuntime();

    SandboxRuntime(const SandboxRuntime&) = delete;
    SandboxRuntime& operator=(const SandboxRuntime&) = delete;

    // Singleton used by LD_PRELOAD C shims in driver_hook.cpp
    static SandboxRuntime& instance();

    CudaDriverPort& driver() { return *driver_; }

    // Mode toggles
    void set_enabled(bool enabled) { hook_enabled_.store(enabled ? 1 : 0); }
    bool is_enabled() const { return hook_enabled_.load() != 0; }
    bool session_active() const { return session_active_.load() != 0; }
    bool session_write_only() const { return session_write_only_.load(std::memory_order_acquire) != 0; }
    void set_sace_enabled(bool enabled) { sace_enabled_.store(enabled ? 1 : 0); }
    bool sace_enabled() const { return sace_enabled_.load() != 0; }
    void set_allow_vprintf(bool enabled) { allow_vprintf_.store(enabled ? 1 : 0); }
    bool allow_vprintf() const { return allow_vprintf_.load() != 0; }
    void set_vmm_alloc_mode(bool enabled) { vmm_alloc_mode_.store(enabled ? 1 : 0); }
    void set_slab_suballoc_mode(bool enabled, size_t max_suballoc_bytes = 256ULL * 1024ULL);
    void set_canary_alloc_mode(bool enabled) { canary_alloc_mode_.store(enabled ? 1 : 0); }
    void set_capture_fatbins(bool enabled) { capture_fatbins_.store(enabled ? 1 : 0); }

    uint64_t rewritten_module_count() const { return rewritten_modules_.load(); }
    uint64_t intercepted_launch_count() const { return intercepted_launches_.load(); }

    struct DispatchStats {
        uint64_t fast = 0;
        uint64_t watchdog = 0;
        uint64_t checked = 0;
        uint64_t precondition_misses = 0;
    };
    DispatchStats dispatch_stats() const {
        return DispatchStats{
            dispatch_fast_count_.load(std::memory_order_relaxed),
            dispatch_watchdog_count_.load(std::memory_order_relaxed),
            dispatch_checked_count_.load(std::memory_order_relaxed),
            precondition_miss_count_.load(std::memory_order_relaxed),
        };
    }
    void reset_dispatch_stats() {
        dispatch_fast_count_.store(0, std::memory_order_relaxed);
        dispatch_watchdog_count_.store(0, std::memory_order_relaxed);
        dispatch_checked_count_.store(0, std::memory_order_relaxed);
        precondition_miss_count_.store(0, std::memory_order_relaxed);
    }

    // Thread-local explicit context binding for raw Driver API ExtraParam callers
    static void set_thread_active_ctx(uint64_t dev_ctx_ptr);
    static uint64_t get_thread_active_ctx();

    // PyTorch CUDAPluggableAllocator router (VMM / Canary / Raw)
    void* pluggable_malloc(size_t size, int device, void* stream);
    void pluggable_free(void* ptr, size_t size, int device, void* stream);
    size_t drain_vmm_async_frees(bool force_sync = false);
    uint64_t vmm_async_reclaimed_count() const;
    size_t vmm_pending_free_count() const;

    // Benchmark Canary oracle (0x5A5A5A5A head & tail 1 KiB pads)
    uint32_t check_canaries(uint32_t* out_checked_blocks = nullptr);
    void clear_canaries();

    // Session lifecycle (transparent ModelNew CUDA & Triton)
    void begin_session(uint64_t cycle_budget, bool write_only, bool enable_sace);
    uint64_t register_session_region(uint64_t ptr,
                                     size_t bytes,
                                     uint32_t perms,
                                     const std::string& name = "",
                                     bool is_ref_ground_truth = false);
    void clear_session_regions();
    uint64_t alloc_session_ref_copy(uint64_t src_ptr, size_t bytes, const std::string& name = "");
    void record_session_fault(uint32_t fault_bit, uint64_t fault_addr = 0, const std::string& detail = "");
    bool validate_host_mem_write(uint64_t dst_ptr, size_t bytes);
    bool validate_host_mem_read(uint64_t src_ptr, size_t bytes);
    bool validate_tensor_map_region(uint64_t global_addr, size_t span_bytes, bool is_write = false);
    bool check_session_launch_budget(uint64_t max_launches = 16384);
    bool is_session_circuit_broken() const {
        return session_circuit_broken_.load(std::memory_order_acquire) != 0;
    }
    void record_observed_stream(void* stream);
    uint64_t prepare_triton_ctx(uint32_t smem_bytes, uint64_t stream_handle = 0);
    uint64_t upload_prepared_triton_ctx(const KernelGuardCtx& prepared_ctx, uint64_t stream_handle = 0);
    uint64_t session_regions_epoch();
    RegionSnapshot session_region_snapshot();
    void audit_triton_ctx(uint64_t dctx, uint64_t stream_handle = 0);
    FaultReport end_session();
    std::string last_session_fault_detail() const;
    RewriteStats session_cuda_rewrite_stats() const;
    VmmStats arena_stats();
    VmmArena& ensure_arena(int device = -1);

    // Hardware CUevent custom-kernel-only timing
    void enable_kernel_timing(bool enabled);
    void reset_kernel_timing();
    double consume_kernel_time_ms(uint32_t* out_launch_count = nullptr);
    bool should_time_custom_func(const void* host_func) const;
    void record_timed_event_pair(uint64_t ev0, uint64_t ev1);

    // CUDA Runtime API fatbin registration & sandboxed Dual-Entry launch dispatch
    void register_fatbin(void** fatbin_handle, const void* fat_cubin);
    void unregister_fatbin(void** fatbin_handle);
    void register_host_function(void** fatbin_handle, const void* host_fun, const std::string& device_name);
    void alias_kernel_handle(const void* kernel_handle, const void* host_fun);

    int dispatch_cudart_launch(const void* host_or_kernel_func,
                               const LaunchDims& dims,
                               void** args,
                               void* stream,
                               bool& out_handled);

    // CUDA Driver API ExtraParam interception helpers
    static constexpr uint8_t kDriverTrustUntrusted = 0;
    static constexpr uint8_t kDriverTrustWriteOnly = 1;
    static constexpr uint8_t kDriverTrustFull = 2;

    struct DriverFuncMeta {
        size_t orig_param_count = 0;
        uint32_t entry_static_smem_bytes = 0;
        bool write_only = false;
        std::vector<ParamAbiDesc> params;
    };

    void record_driver_rewritten_module(uint64_t mod_handle, const RewriteResult& rr, bool write_only = false);
    void record_trusted_driver_module(uint64_t mod_handle, uint8_t verified_mode = kDriverTrustFull);
    uint8_t driver_module_trust_mode(uint64_t mod_handle) const;
    void unregister_driver_module(uint64_t mod_handle);
    void alias_driver_module(uint64_t dst_mod_handle, uint64_t src_mod_handle);
    void record_driver_function(uint64_t fn_handle, uint64_t mod_handle, const char* name);
    void alias_driver_function(uint64_t dst_fn_handle, uint64_t src_fn_handle);
    bool lookup_driver_function_param_count(uint64_t fn_handle, size_t& out_orig_params) const;
    bool lookup_driver_function_meta(uint64_t fn_handle, DriverFuncMeta& out_meta) const;
    bool is_trusted_driver_function(uint64_t fn_handle) const;
    bool is_tracked_cudart_func(const void* host_or_kernel_func) const;
    bool is_hw_locked_ref_ptr(uint64_t ptr) const;
    bool is_dedicated_vmm_ptr(uint64_t ptr) const;
    uint64_t prepare_driver_launch_ctx(uint32_t smem_bytes,
                                       const std::vector<uint64_t>& param_ptrs,
                                       void* stream,
                                       uint32_t entry_static_smem_bytes = 0,
                                       bool force_graph_pin = false);
    void refresh_active_ctx_launch_fields(uint64_t active_ctx,
                                          uint32_t smem_bytes,
                                          const std::vector<uint64_t>& param_ptrs,
                                          bool refresh_param_map,
                                          void* stream,
                                          uint32_t entry_static_smem_bytes = 0);

    // CUDA Graph lifecycle tracking, replay auditing & slot reclamation (W1.6)
    struct TrackedGraphMemSpan {
        uint64_t addr = 0;
        size_t bytes = 0;
        bool is_write = true; // true = destination write (memcpy dst / memset), false = source read (memcpy src)
    };

    void record_graph_node_owner(uint64_t graph_handle, uint64_t node_handle);
    void record_graph_clone_node_mapping(uint64_t cloned_graph_handle,
                                         uint64_t orig_node_handle,
                                         uint64_t cloned_node_handle);
    void record_embedded_child_graph(uint64_t child_node_handle, uint64_t embedded_graph_handle);
    void destroy_graph_node(uint64_t node_handle);
    bool has_orphan_graph_node_mutations() const {
        return orphan_node_mutation_count_.load(std::memory_order_acquire) != 0;
    }
    void sync_graph_node_owners(uint64_t graph_handle, const std::vector<uint64_t>& node_handles);
    std::vector<uint64_t> get_embedded_child_graphs(uint64_t graph_handle) const;
    void record_graph_kernel_node(uint64_t graph_handle,
                                  uint64_t node_handle,
                                  uint64_t dctx,
                                  const std::vector<uint64_t>& param_ptrs,
                                  bool owned_by_graph = true,
                                  uint32_t smem_bytes = 0,
                                  uint32_t entry_static_smem_bytes = 0);
    void update_graph_kernel_node(uint64_t node_handle,
                                  uint64_t new_dctx,
                                  const std::vector<uint64_t>& param_ptrs,
                                  bool owned_by_graph = true,
                                  uint32_t smem_bytes = 0,
                                  uint32_t entry_static_smem_bytes = 0);
    void record_graph_mem_node(uint64_t graph_handle,
                               uint64_t node_handle,
                               const std::vector<TrackedGraphMemSpan>& spans);
    void update_graph_mem_node(uint64_t node_handle,
                               const std::vector<TrackedGraphMemSpan>& spans);
    void update_graph_exec_mem_node(uint64_t exec_handle,
                                    uint64_t node_handle,
                                    const std::vector<TrackedGraphMemSpan>& spans);
    void record_stream_capture_mem_ops(uint64_t capture_id,
                                       const std::vector<TrackedGraphMemSpan>& spans);
    void mark_graph_has_untrusted_node(uint64_t graph_handle);
    void mark_graph_node_untrusted(uint64_t node_handle);
    void mark_graph_exec_has_untrusted_node(uint64_t exec_handle);
    void mark_stream_capture_untrusted(uint64_t capture_id);
    bool graph_exec_has_untrusted_node(uint64_t exec_handle) const;
    bool validate_graph_exec_mem_ops(uint64_t exec_handle);
    void record_graph_clone(uint64_t cloned_graph_handle, uint64_t src_graph_handle);
    void record_graph_child(uint64_t parent_graph_handle,
                            uint64_t child_graph_handle,
                            uint64_t child_node_handle = 0);
    void record_graph_node_child(uint64_t node_handle, uint64_t child_graph_handle);
    void record_graph_exec_child(uint64_t exec_handle,
                                 uint64_t child_graph_handle,
                                 uint64_t child_node_handle = 0);
    void record_stream_capture_begin(uint64_t capture_id);
    void bind_stream_capture_to_graph(uint64_t capture_id, uint64_t graph_handle);
    void record_graph_instantiate(uint64_t exec_handle, uint64_t graph_handle);
    void update_graph_exec_kernel_node(uint64_t exec_handle,
                                       uint64_t node_handle,
                                       uint64_t new_dctx,
                                       const std::vector<uint64_t>& param_ptrs,
                                       bool owned_by_graph = true,
                                       uint32_t smem_bytes = 0,
                                       uint32_t entry_static_smem_bytes = 0);
    void prepare_graph_exec_launch(uint64_t exec_handle, void* stream);
    void audit_graph_exec_launch(uint64_t exec_handle, void* stream);
    void destroy_graph(uint64_t graph_handle);
    void destroy_graph_exec(uint64_t exec_handle);
    void release_orphan_graph_dctx(uint64_t dctx);
    void pinned_graph_slot_counts(size_t& out_ctx_slots, size_t& out_region_slots);
    size_t max_audit_window() const { return max_audit_window_; }
    size_t current_audit_window() const;

    void note_intercepted_launch() { intercepted_launches_.fetch_add(1, std::memory_order_relaxed); }
    void note_rewritten_module() { rewritten_modules_.fetch_add(1, std::memory_order_relaxed); }

private:
    struct CompiledModeArtifact {
        uint64_t mod_handle = 0;
        uint64_t ctx_global_dptr = 0;
        RewriteStats stats{};
        std::unordered_map<std::string, RewrittenEntryPlan> plans;
    };

    struct RuntimeFatbinEntry {
        std::string orig_ptx;
        bool unrewritable = false;
        std::string unrewritable_reason;
        CompiledModeArtifact modes[4];
        uint64_t last_use_tick = 0;
        bool has_any_loaded_module() const {
            return modes[0].mod_handle != 0 || modes[1].mod_handle != 0 ||
                   modes[2].mod_handle != 0 || modes[3].mod_handle != 0;
        }
    };

    struct RuntimeHostFuncEntry {
        void** fatbin_handle = nullptr;
        std::string device_name;
        uint64_t cached_fast_fn[4] = {0, 0, 0, 0};
        uint64_t cached_wd_fn[4] = {0, 0, 0, 0};
        uint64_t cached_checked_fn[4] = {0, 0, 0, 0};
    };

    struct CanaryBlockInfo {
        uint64_t raw_base = 0;
        size_t size_up4 = 0;
    };

    struct PendingLaunchAudit {
        int device = 0;
        uint64_t dctx = 0;
        uint64_t done_ev = 0;
        uint64_t enqueue_ns = 0;
        std::vector<uint64_t> param_ptrs;
    };

    int active_device() const;
    VmmArena& ensure_arena_unlocked(int device = -1);
    uint64_t acquire_audit_event();
    void release_audit_event(uint64_t ev);
    void record_ctx_faults(const KernelGuardCtx& out_ctx, const std::vector<uint64_t>& param_ptrs = {});
    void drain_one_audit_synced(const PendingLaunchAudit& item);
    void probe_pending_audits(bool force_sync_oldest);
    void drain_pending_audits_synced();
    void unload_fatbin_modules_unlocked(void** fb_handle, RuntimeFatbinEntry& fb);
    void evict_lru_fatbins_unlocked();

    std::shared_ptr<CudaDriverPort> driver_;
    size_t max_cached_fatbins_ = 64;

    std::atomic<int> hook_enabled_{1};
    std::atomic<int> sace_enabled_{1};
    std::atomic<int> allow_vprintf_{0};
    std::atomic<int> capture_fatbins_{0};
    std::atomic<int> vmm_alloc_mode_{0};
    std::atomic<int> slab_alloc_mode_{0};
    std::atomic<size_t> slab_max_bytes_{256ULL * 1024ULL};
    std::atomic<int> canary_alloc_mode_{0};
    std::atomic<int> session_active_{0};
    std::atomic<int> session_write_only_{0};
    std::atomic<uint64_t> session_cycle_budget_{15000000ULL};
    std::atomic<uint64_t> session_total_launches_{0};
    std::atomic<int> session_circuit_broken_{0};
    std::atomic<uint64_t> session_start_ns_{0};
    std::atomic<uint64_t> session_wall_limit_ns_{0};
    std::atomic<uint64_t> rewritten_modules_{0};
    std::atomic<uint64_t> intercepted_launches_{0};
    std::atomic<uint64_t> dispatch_fast_count_{0};
    std::atomic<uint64_t> dispatch_watchdog_count_{0};
    std::atomic<uint64_t> dispatch_checked_count_{0};
    std::atomic<uint64_t> precondition_miss_count_{0};
    std::atomic<int> kernel_timing_enabled_{0};

    struct TrackedGraphNode {
        int device = 0;
        uint64_t dctx = 0;
        std::vector<uint64_t> param_ptrs;
        bool owned_by_graph = true;
        uint32_t smem_bytes = 0;
        uint32_t entry_static_smem_bytes = 0;
        uint64_t uploaded_regions_epoch = 0;
        uint64_t uploaded_cycle_budget = 0;
    };

    struct TrackedGraphState {
        std::unordered_map<uint64_t, TrackedGraphNode> nodes; // node_handle -> kernel node
        std::vector<TrackedGraphNode> capture_nodes;          // stream-captured / cloned / child kernel nodes
        std::unordered_map<uint64_t, std::vector<TrackedGraphMemSpan>> mem_nodes; // node_handle -> memcpy/memset/child spans
        std::unordered_map<uint64_t, std::vector<TrackedGraphMemSpan>> cloned_orig_mem_nodes; // orig_node_handle -> spans inherited via Clone until mapped by FindInClone
        std::vector<TrackedGraphMemSpan> capture_mem_ops;     // stream-captured / cloned / child mem spans
        std::unordered_set<uint64_t> owned_nodes;             // all recorded node handles belonging to this graph
        std::unordered_set<uint64_t> recorded_child_nodes;    // dedup child node handles across cudart->driver reentrancy
        std::unordered_map<uint64_t, uint64_t> embedded_child_graphs; // child_node_handle -> internal child CUgraph (ChildGraphNodeGetGraph)
        bool has_untrusted_node = false;
    };

    void retain_graph_dctx_unlocked(int dev, uint64_t dctx);
    void release_graph_dctx_unlocked(uint64_t dctx, std::vector<std::pair<int, uint64_t>>& to_free_out);
    void update_orphan_mutation_count_unlocked();
    void register_node_owner_unlocked(uint64_t graph_handle,
                                      uint64_t node_handle,
                                      std::vector<std::pair<int, uint64_t>>& to_free_out);
    void drain_orphan_node_unlocked(uint64_t graph_handle,
                                    uint64_t node_handle,
                                    std::vector<std::pair<int, uint64_t>>& to_free_out);
    void collect_graph_subtree_unlocked(uint64_t graph_handle,
                                        std::vector<TrackedGraphNode>& out_nodes,
                                        std::vector<TrackedGraphMemSpan>& out_mem_spans,
                                        bool& out_untrusted,
                                        std::unordered_set<uint64_t>& visited) const;
    void destroy_graph_recursive_unlocked(uint64_t graph_handle,
                                          std::vector<std::pair<int, uint64_t>>& to_free_out,
                                          std::unordered_set<uint64_t>& visited);
    void record_stream_capture_dctx(uint64_t cap_id,
                                    int dev,
                                    uint64_t dctx,
                                    const std::vector<uint64_t>& param_ptrs,
                                    uint32_t smem_bytes = 0,
                                    uint32_t entry_static_smem_bytes = 0,
                                    uint64_t regions_epoch = 0,
                                    uint64_t cycle_budget = 0);
    void drain_pending_audits_for_dctxs(const std::unordered_set<uint64_t>& dctxs);
    void release_freed_graph_dctxs(const std::vector<std::pair<int, uint64_t>>& to_free);

    mutable std::mutex reg_mu_;
    uint64_t use_clock_ = 0;
    std::unordered_map<uint64_t, std::unordered_map<std::string, DriverFuncMeta>> driver_mod_meta_;
    std::unordered_map<uint64_t, DriverFuncMeta> driver_fn_meta_;
    std::unordered_map<uint64_t, uint8_t> trusted_driver_modules_;
    std::unordered_map<uint64_t, uint8_t> trusted_driver_funcs_;
    std::unordered_map<uint64_t, std::vector<uint64_t>> driver_mod_to_funcs_;
    std::unordered_map<void**, std::shared_ptr<RuntimeFatbinEntry>> rt_fatbins_;
    std::unordered_map<const void*, RuntimeHostFuncEntry> rt_host_funcs_;

    mutable std::mutex graph_mu_;
    std::unordered_map<uint64_t, TrackedGraphState> tracked_graphs_;
    std::unordered_map<uint64_t, TrackedGraphState> tracked_graph_execs_;
    std::unordered_map<uint64_t, uint64_t> node_to_graph_; // node_handle -> owning graph_handle
    std::unordered_map<uint64_t, std::vector<TrackedGraphMemSpan>> orphan_node_mem_spans_;
    std::unordered_map<uint64_t, TrackedGraphNode> orphan_node_kernels_;
    std::unordered_set<uint64_t> orphan_untrusted_nodes_;
    std::unordered_map<uint64_t, uint64_t> orphan_node_children_;
    std::unordered_map<uint64_t, uint64_t> orphan_embedded_child_graphs_;
    std::atomic<uint32_t> orphan_node_mutation_count_{0};
    std::unordered_map<uint64_t, std::vector<TrackedGraphNode>> active_captures_;
    std::unordered_map<uint64_t, std::vector<TrackedGraphMemSpan>> active_capture_mem_ops_;
    std::unordered_set<uint64_t> active_capture_untrusted_;
    std::unordered_map<uint64_t, std::pair<int, size_t>> graph_dctx_refs_; // dctx -> (device, refcount)

    struct PendingAsyncVmmFree {
        int device = 0;
        uint64_t alloc_id = 0;
        uint64_t done_ev = 0;
        bool from_active_session = false;
        bool captured_in_graph = false;
        bool needs_ctx_sync = false;
    };

    bool has_live_graphs() const;
    uint64_t acquire_vmm_event_unlocked();
    void release_vmm_event_unlocked(uint64_t ev);
    size_t reclaim_ready_vmm_frees(std::unique_lock<std::mutex>& lk,
                                   bool force_sync_all,
                                   bool allow_in_session_reclaim,
                                   bool live_graphs);

    mutable std::mutex vmm_mu_;
    std::unordered_map<int, std::unique_ptr<VmmArena>> arenas_by_dev_;
    std::unordered_map<uint64_t, std::pair<int, uint64_t>> ptr_to_vmm_id_;
    std::deque<PendingAsyncVmmFree> pending_async_vmm_frees_;
    std::vector<uint64_t> free_vmm_events_;
    std::unordered_set<void*> session_active_streams_;
    std::atomic<uint64_t> vmm_async_reclaimed_{0};
    std::vector<std::pair<int, uint64_t>> session_ext_region_ids_;
    std::vector<std::pair<int, uint64_t>> session_ref_alloc_ids_;
    std::vector<std::pair<int, uint64_t>> session_hw_locked_ptrs_;
    std::unordered_map<uint64_t, CanaryBlockInfo> canary_blocks_;
    std::vector<CanaryBlockInfo> freed_canary_blocks_;

    mutable std::mutex sess_mu_;
    uint32_t sess_fault_bitmap_ = 0;
    uint32_t sess_fault_count_ = 0;
    uint64_t sess_first_addr_ = 0;
    uint32_t sess_first_pc_ = 0;
    std::vector<uint64_t> sess_first_param_ptrs_;
    std::string sess_last_fault_detail_;
    std::deque<PendingLaunchAudit> sess_pending_audits_;
    std::vector<uint64_t> free_audit_events_;
    size_t max_audit_window_ = 8;
    size_t sess_audit_window_ = 4;
    RewriteStats sess_cuda_stats_{};
    std::unordered_set<void**> sess_cuda_stats_counted_fbs_;

    mutable std::mutex kt_mu_;
    std::vector<std::pair<uint64_t, uint64_t>> kt_events_;
};

} // namespace kernelguard
