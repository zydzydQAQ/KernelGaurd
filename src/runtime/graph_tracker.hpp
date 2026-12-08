#pragma once

#include "kernelguard/sandbox_runtime.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace kernelguard {

// Focused CUDA Graph / GraphExec / StreamCapture / Orphan-Node / Child-Graph state machine
// extracted from SandboxRuntime (zero <cuda.h> dependency).
class GraphTracker {
public:
    using TrackedGraphMemSpan = SandboxRuntime::TrackedGraphMemSpan;

    explicit GraphTracker(SandboxRuntime& rt);
    ~GraphTracker() = default;

    GraphTracker(const GraphTracker&) = delete;
    GraphTracker& operator=(const GraphTracker&) = delete;

    bool has_live_graphs() const;
    bool has_orphan_graph_node_mutations() const {
        return orphan_node_mutation_count_.load(std::memory_order_acquire) != 0;
    }

    void record_stream_capture_dctx(uint64_t cap_id,
                                    int dev,
                                    uint64_t dctx,
                                    const std::vector<uint64_t>& param_ptrs,
                                    uint32_t smem_bytes = 0,
                                    uint32_t entry_static_smem_bytes = 0,
                                    uint64_t regions_epoch = 0,
                                    uint64_t cycle_budget = 0);

    void record_graph_node_owner(uint64_t graph_handle, uint64_t node_handle);
    void record_graph_clone_node_mapping(uint64_t cloned_graph_handle,
                                         uint64_t orig_node_handle,
                                         uint64_t cloned_node_handle);
    void record_embedded_child_graph(uint64_t child_node_handle, uint64_t embedded_graph_handle);
    void destroy_graph_node(uint64_t node_handle);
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

private:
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
        std::unordered_map<uint64_t, TrackedGraphNode> nodes;
        std::vector<TrackedGraphNode> capture_nodes;
        std::unordered_map<uint64_t, std::vector<TrackedGraphMemSpan>> mem_nodes;
        std::unordered_map<uint64_t, std::vector<TrackedGraphMemSpan>> cloned_orig_mem_nodes;
        std::vector<TrackedGraphMemSpan> capture_mem_ops;
        std::unordered_set<uint64_t> owned_nodes;
        std::unordered_set<uint64_t> recorded_child_nodes;
        std::unordered_map<uint64_t, uint64_t> embedded_child_graphs;
        bool has_untrusted_node = false;
    };

    void retain_graph_dctx_unlocked(int dev, uint64_t dctx);
    void release_graph_dctx_unlocked(uint64_t dctx, std::vector<std::pair<int, uint64_t>>& to_free_out);
    void update_orphan_mutation_count_unlocked();
    void collect_graph_subtree_unlocked(uint64_t graph_handle,
                                        std::vector<TrackedGraphNode>& out_nodes,
                                        std::vector<TrackedGraphMemSpan>& out_mem_spans,
                                        bool& out_untrusted,
                                        std::unordered_set<uint64_t>& visited) const;
    void destroy_graph_recursive_unlocked(uint64_t graph_handle,
                                          std::vector<std::pair<int, uint64_t>>& to_free_out,
                                          std::unordered_set<uint64_t>& visited);
    void drain_orphan_node_unlocked(uint64_t graph_handle,
                                    uint64_t node_handle,
                                    std::vector<std::pair<int, uint64_t>>& to_free_out);
    void register_node_owner_unlocked(uint64_t graph_handle,
                                      uint64_t node_handle,
                                      std::vector<std::pair<int, uint64_t>>& to_free_out);

    SandboxRuntime& rt_;
    mutable std::mutex graph_mu_;
    std::unordered_map<uint64_t, TrackedGraphState> tracked_graphs_;
    std::unordered_map<uint64_t, TrackedGraphState> tracked_graph_execs_;
    std::unordered_map<uint64_t, uint64_t> node_to_graph_;
    std::unordered_map<uint64_t, std::vector<TrackedGraphMemSpan>> orphan_node_mem_spans_;
    std::unordered_map<uint64_t, TrackedGraphNode> orphan_node_kernels_;
    std::unordered_set<uint64_t> orphan_untrusted_nodes_;
    std::unordered_map<uint64_t, uint64_t> orphan_node_children_;
    std::unordered_map<uint64_t, uint64_t> orphan_embedded_child_graphs_;
    std::atomic<uint32_t> orphan_node_mutation_count_{0};
    std::unordered_map<uint64_t, std::vector<TrackedGraphNode>> active_captures_;
    std::unordered_map<uint64_t, std::vector<TrackedGraphMemSpan>> active_capture_mem_ops_;
    std::unordered_set<uint64_t> active_capture_untrusted_;
    std::unordered_map<uint64_t, std::pair<int, uint32_t>> graph_dctx_refs_;
};

} // namespace kernelguard
