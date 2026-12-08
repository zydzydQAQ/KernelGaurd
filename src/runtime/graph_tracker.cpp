#include "graph_tracker.hpp"

#include <chrono>

namespace kernelguard {

namespace {

uint64_t graph_monotonic_now_ns() {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch())
            .count());
}

void append_unique_mem_spans(std::vector<SandboxRuntime::TrackedGraphMemSpan>& dst,
                             const std::vector<SandboxRuntime::TrackedGraphMemSpan>& src) {
    for (const auto& s : src) {
        if (s.bytes == 0) continue;
        bool exists = false;
        for (const auto& d : dst) {
            if (d.addr == s.addr && d.bytes == s.bytes && d.is_write == s.is_write) {
                exists = true;
                break;
            }
        }
        if (!exists) dst.push_back(s);
    }
}

} // namespace

GraphTracker::GraphTracker(SandboxRuntime& rt) : rt_(rt) {}

bool GraphTracker::has_live_graphs() const {
    std::lock_guard<std::mutex> lk(graph_mu_);
    return !tracked_graphs_.empty() || !tracked_graph_execs_.empty() || !active_captures_.empty();
}

void GraphTracker::retain_graph_dctx_unlocked(int dev, uint64_t dctx) {
    if (dctx == 0) return;
    auto it = graph_dctx_refs_.find(dctx);
    if (it == graph_dctx_refs_.end()) {
        graph_dctx_refs_[dctx] = {dev, 1};
    } else {
        it->second.second++;
    }
}

void GraphTracker::release_graph_dctx_unlocked(uint64_t dctx,
                                               std::vector<std::pair<int, uint64_t>>& to_free_out) {
    if (dctx == 0) return;
    auto it = graph_dctx_refs_.find(dctx);
    if (it == graph_dctx_refs_.end()) return;
    if (it->second.second > 1) {
        it->second.second--;
    } else {
        to_free_out.emplace_back(it->second.first, dctx);
        graph_dctx_refs_.erase(it);
    }
}

void GraphTracker::record_stream_capture_dctx(uint64_t cap_id,
                                              int dev,
                                              uint64_t dctx,
                                              const std::vector<uint64_t>& param_ptrs,
                                              uint32_t smem_bytes,
                                              uint32_t entry_static_smem_bytes,
                                              uint64_t regions_epoch,
                                              uint64_t cycle_budget) {
    if (cap_id == 0 || dctx == 0) return;
    std::lock_guard<std::mutex> lk(graph_mu_);
    retain_graph_dctx_unlocked(dev, dctx);
    active_captures_[cap_id].push_back(TrackedGraphNode{
        dev, dctx, param_ptrs, true, smem_bytes, entry_static_smem_bytes, regions_epoch, cycle_budget});
}

void GraphTracker::update_orphan_mutation_count_unlocked() {
    const size_t cnt = orphan_node_mem_spans_.size() + orphan_node_kernels_.size() +
                       orphan_untrusted_nodes_.size() + orphan_node_children_.size() +
                       orphan_embedded_child_graphs_.size();
    orphan_node_mutation_count_.store(static_cast<uint32_t>(cnt), std::memory_order_release);
}

void GraphTracker::collect_graph_subtree_unlocked(uint64_t graph_handle,
                                                  std::vector<TrackedGraphNode>& out_nodes,
                                                  std::vector<TrackedGraphMemSpan>& out_mem_spans,
                                                  bool& out_untrusted,
                                                  std::unordered_set<uint64_t>& visited) const {
    if (graph_handle == 0 || !visited.insert(graph_handle).second) return;
    auto it = tracked_graphs_.find(graph_handle);
    if (it == tracked_graphs_.end()) return;
    const auto& st = it->second;
    if (st.has_untrusted_node) out_untrusted = true;
    for (const auto& kv : st.nodes) out_nodes.push_back(kv.second);
    for (const auto& n : st.capture_nodes) out_nodes.push_back(n);
    for (const auto& kv : st.mem_nodes) append_unique_mem_spans(out_mem_spans, kv.second);
    for (const auto& kv : st.cloned_orig_mem_nodes) append_unique_mem_spans(out_mem_spans, kv.second);
    append_unique_mem_spans(out_mem_spans, st.capture_mem_ops);
    for (const auto& kv : st.embedded_child_graphs) {
        collect_graph_subtree_unlocked(kv.second, out_nodes, out_mem_spans, out_untrusted, visited);
    }
}

void GraphTracker::destroy_graph_recursive_unlocked(uint64_t graph_handle,
                                                    std::vector<std::pair<int, uint64_t>>& to_free_out,
                                                    std::unordered_set<uint64_t>& visited) {
    if (graph_handle == 0 || !visited.insert(graph_handle).second) return;
    auto it = tracked_graphs_.find(graph_handle);
    if (it == tracked_graphs_.end()) return;
    TrackedGraphState doomed = std::move(it->second);
    tracked_graphs_.erase(it);

    for (const auto& kv : doomed.nodes) {
        if (kv.second.owned_by_graph) release_graph_dctx_unlocked(kv.second.dctx, to_free_out);
    }
    for (const auto& n : doomed.capture_nodes) {
        if (n.owned_by_graph) release_graph_dctx_unlocked(n.dctx, to_free_out);
    }
    for (uint64_t nh : doomed.owned_nodes) {
        auto nit = node_to_graph_.find(nh);
        if (nit != node_to_graph_.end() && nit->second == graph_handle) {
            node_to_graph_.erase(nit);
        }
    }
    for (const auto& kv : doomed.embedded_child_graphs) {
        destroy_graph_recursive_unlocked(kv.second, to_free_out, visited);
    }
}

void GraphTracker::drain_orphan_node_unlocked(uint64_t graph_handle,
                                              uint64_t node_handle,
                                              std::vector<std::pair<int, uint64_t>>& to_free_out) {
    if (graph_handle == 0 || node_handle == 0) return;
    bool changed = false;
    auto& st = tracked_graphs_[graph_handle];

    auto mit = orphan_node_mem_spans_.find(node_handle);
    if (mit != orphan_node_mem_spans_.end()) {
        st.mem_nodes[node_handle] = std::move(mit->second);
        orphan_node_mem_spans_.erase(mit);
        changed = true;
    }
    auto kit = orphan_node_kernels_.find(node_handle);
    if (kit != orphan_node_kernels_.end()) {
        auto prev = st.nodes.find(node_handle);
        if (prev != st.nodes.end() && prev->second.owned_by_graph) {
            release_graph_dctx_unlocked(prev->second.dctx, to_free_out);
        }
        st.nodes[node_handle] = std::move(kit->second);
        orphan_node_kernels_.erase(kit);
        changed = true;
    }
    if (orphan_untrusted_nodes_.erase(node_handle) > 0) {
        st.has_untrusted_node = true;
        changed = true;
    }
    auto eit = orphan_embedded_child_graphs_.find(node_handle);
    if (eit != orphan_embedded_child_graphs_.end()) {
        st.embedded_child_graphs[node_handle] = eit->second;
        orphan_embedded_child_graphs_.erase(eit);
        changed = true;
    }
    auto cit = orphan_node_children_.find(node_handle);
    if (cit != orphan_node_children_.end()) {
        const uint64_t child_gh = cit->second;
        orphan_node_children_.erase(cit);
        changed = true;
        std::vector<TrackedGraphNode> sub_nodes;
        std::vector<TrackedGraphMemSpan> sub_spans;
        bool sub_untrusted = false;
        std::unordered_set<uint64_t> visited;
        collect_graph_subtree_unlocked(child_gh, sub_nodes, sub_spans, sub_untrusted, visited);
        auto& parent = tracked_graphs_[graph_handle];
        if (sub_untrusted) parent.has_untrusted_node = true;
        parent.mem_nodes[node_handle] = std::move(sub_spans);
        for (const auto& n : sub_nodes) {
            if (n.owned_by_graph) retain_graph_dctx_unlocked(n.device, n.dctx);
            parent.capture_nodes.push_back(n);
        }
    }
    if (changed) update_orphan_mutation_count_unlocked();
}

void GraphTracker::register_node_owner_unlocked(uint64_t graph_handle,
                                                uint64_t node_handle,
                                                std::vector<std::pair<int, uint64_t>>& to_free_out) {
    if (graph_handle == 0 || node_handle == 0) return;
    auto old_it = node_to_graph_.find(node_handle);
    if (old_it != node_to_graph_.end() && old_it->second != graph_handle) {
        // Node handle was reused by CUDA across graphs after destruction: purge stale owner entry!
        auto ogit = tracked_graphs_.find(old_it->second);
        if (ogit != tracked_graphs_.end()) {
            ogit->second.owned_nodes.erase(node_handle);
            ogit->second.mem_nodes.erase(node_handle);
            ogit->second.recorded_child_nodes.erase(node_handle);
            auto onit = ogit->second.nodes.find(node_handle);
            if (onit != ogit->second.nodes.end()) {
                if (onit->second.owned_by_graph) release_graph_dctx_unlocked(onit->second.dctx, to_free_out);
                ogit->second.nodes.erase(onit);
            }
            auto oeit = ogit->second.embedded_child_graphs.find(node_handle);
            if (oeit != ogit->second.embedded_child_graphs.end()) {
                uint64_t stale_emb = oeit->second;
                ogit->second.embedded_child_graphs.erase(oeit);
                std::unordered_set<uint64_t> visited;
                destroy_graph_recursive_unlocked(stale_emb, to_free_out, visited);
            }
        }
    }
    node_to_graph_[node_handle] = graph_handle;
    tracked_graphs_[graph_handle].owned_nodes.insert(node_handle);
    drain_orphan_node_unlocked(graph_handle, node_handle, to_free_out);
}

void GraphTracker::record_graph_node_owner(uint64_t graph_handle, uint64_t node_handle) {
    if (graph_handle == 0 || node_handle == 0) return;
    std::vector<std::pair<int, uint64_t>> to_free;
    {
        std::lock_guard<std::mutex> lk(graph_mu_);
        register_node_owner_unlocked(graph_handle, node_handle, to_free);
    }
    rt_.release_freed_graph_dctxs(to_free);
}

void GraphTracker::record_graph_clone_node_mapping(uint64_t cloned_graph_handle,
                                                   uint64_t orig_node_handle,
                                                   uint64_t cloned_node_handle) {
    if (cloned_graph_handle == 0 || cloned_node_handle == 0) return;
    std::vector<std::pair<int, uint64_t>> to_free;
    {
        std::lock_guard<std::mutex> lk(graph_mu_);
        register_node_owner_unlocked(cloned_graph_handle, cloned_node_handle, to_free);
        if (orig_node_handle != 0) {
            auto& st = tracked_graphs_[cloned_graph_handle];
            auto oit = st.cloned_orig_mem_nodes.find(orig_node_handle);
            if (oit != st.cloned_orig_mem_nodes.end()) {
                if (st.mem_nodes.find(cloned_node_handle) == st.mem_nodes.end()) {
                    st.mem_nodes[cloned_node_handle] = std::move(oit->second);
                }
                st.cloned_orig_mem_nodes.erase(oit);
            }
        }
    }
    rt_.release_freed_graph_dctxs(to_free);
}

void GraphTracker::record_embedded_child_graph(uint64_t child_node_handle, uint64_t embedded_graph_handle) {
    if (child_node_handle == 0 || embedded_graph_handle == 0) return;
    std::lock_guard<std::mutex> lk(graph_mu_);
    auto it = node_to_graph_.find(child_node_handle);
    if (it != node_to_graph_.end()) {
        tracked_graphs_[it->second].embedded_child_graphs[child_node_handle] = embedded_graph_handle;
    } else {
        orphan_embedded_child_graphs_[child_node_handle] = embedded_graph_handle;
        update_orphan_mutation_count_unlocked();
    }
}

void GraphTracker::destroy_graph_node(uint64_t node_handle) {
    if (node_handle == 0) return;
    std::vector<std::pair<int, uint64_t>> to_free;
    {
        std::lock_guard<std::mutex> lk(graph_mu_);
        bool orphan_changed = false;
        if (orphan_node_mem_spans_.erase(node_handle) > 0) orphan_changed = true;
        auto okit = orphan_node_kernels_.find(node_handle);
        if (okit != orphan_node_kernels_.end()) {
            if (okit->second.owned_by_graph) release_graph_dctx_unlocked(okit->second.dctx, to_free);
            orphan_node_kernels_.erase(okit);
            orphan_changed = true;
        }
        if (orphan_untrusted_nodes_.erase(node_handle) > 0) orphan_changed = true;
        if (orphan_node_children_.erase(node_handle) > 0) orphan_changed = true;
        auto oeit = orphan_embedded_child_graphs_.find(node_handle);
        if (oeit != orphan_embedded_child_graphs_.end()) {
            uint64_t emb_gh = oeit->second;
            orphan_embedded_child_graphs_.erase(oeit);
            orphan_changed = true;
            std::unordered_set<uint64_t> visited;
            destroy_graph_recursive_unlocked(emb_gh, to_free, visited);
        }
        if (orphan_changed) update_orphan_mutation_count_unlocked();

        auto nit = node_to_graph_.find(node_handle);
        if (nit != node_to_graph_.end()) {
            uint64_t gh = nit->second;
            node_to_graph_.erase(nit);
            auto git = tracked_graphs_.find(gh);
            if (git != tracked_graphs_.end()) {
                auto& st = git->second;
                st.owned_nodes.erase(node_handle);
                st.recorded_child_nodes.erase(node_handle);
                st.mem_nodes.erase(node_handle);
                auto kit = st.nodes.find(node_handle);
                if (kit != st.nodes.end()) {
                    if (kit->second.owned_by_graph) release_graph_dctx_unlocked(kit->second.dctx, to_free);
                    st.nodes.erase(kit);
                }
                auto eit = st.embedded_child_graphs.find(node_handle);
                if (eit != st.embedded_child_graphs.end()) {
                    uint64_t emb_gh = eit->second;
                    st.embedded_child_graphs.erase(eit);
                    std::unordered_set<uint64_t> visited;
                    destroy_graph_recursive_unlocked(emb_gh, to_free, visited);
                }
            }
        }
    }
    rt_.release_freed_graph_dctxs(to_free);
}

void GraphTracker::sync_graph_node_owners(uint64_t graph_handle, const std::vector<uint64_t>& node_handles) {
    if (graph_handle == 0 || node_handles.empty()) return;
    std::vector<std::pair<int, uint64_t>> to_free;
    {
        std::lock_guard<std::mutex> lk(graph_mu_);
        for (uint64_t nh : node_handles) {
            if (nh != 0) register_node_owner_unlocked(graph_handle, nh, to_free);
        }
    }
    rt_.release_freed_graph_dctxs(to_free);
}

std::vector<uint64_t> GraphTracker::get_embedded_child_graphs(uint64_t graph_handle) const {
    std::vector<uint64_t> out;
    if (graph_handle == 0) return out;
    std::lock_guard<std::mutex> lk(graph_mu_);
    auto it = tracked_graphs_.find(graph_handle);
    if (it == tracked_graphs_.end()) return out;
    out.reserve(it->second.embedded_child_graphs.size());
    for (const auto& kv : it->second.embedded_child_graphs) {
        if (kv.second != 0) out.push_back(kv.second);
    }
    return out;
}

void GraphTracker::record_graph_kernel_node(uint64_t graph_handle,
                                            uint64_t node_handle,
                                            uint64_t dctx,
                                            const std::vector<uint64_t>& param_ptrs,
                                            bool owned_by_graph,
                                            uint32_t smem_bytes,
                                            uint32_t entry_static_smem_bytes) {
    if (graph_handle == 0 || dctx == 0) return;
    int dev = rt_.active_device();
    uint64_t cur_epoch = 0;
    {
        std::lock_guard<std::mutex> lk(rt_.vmm_mu_);
        auto it = rt_.arenas_by_dev_.find(dev);
        if (it != rt_.arenas_by_dev_.end() && it->second) cur_epoch = it->second->regions_epoch();
    }
    const uint64_t cur_budget = rt_.session_cycle_budget_.load();
    std::vector<std::pair<int, uint64_t>> to_free;
    {
        std::lock_guard<std::mutex> lk(graph_mu_);
        if (node_handle != 0) {
            register_node_owner_unlocked(graph_handle, node_handle, to_free);
        }
        auto& st = tracked_graphs_[graph_handle];
        if (owned_by_graph) retain_graph_dctx_unlocked(dev, dctx);
        TrackedGraphNode tn{dev, dctx, param_ptrs, owned_by_graph, smem_bytes, entry_static_smem_bytes,
                            cur_epoch, cur_budget};
        if (node_handle != 0) {
            auto prev = st.nodes.find(node_handle);
            if (prev != st.nodes.end() && prev->second.owned_by_graph) {
                release_graph_dctx_unlocked(prev->second.dctx, to_free);
            }
            st.nodes[node_handle] = std::move(tn);
        } else {
            st.capture_nodes.push_back(std::move(tn));
        }
    }
    rt_.release_freed_graph_dctxs(to_free);
}

void GraphTracker::update_graph_kernel_node(uint64_t node_handle,
                                            uint64_t new_dctx,
                                            const std::vector<uint64_t>& param_ptrs,
                                            bool owned_by_graph,
                                            uint32_t smem_bytes,
                                            uint32_t entry_static_smem_bytes) {
    if (node_handle == 0 || new_dctx == 0) return;
    int dev = rt_.active_device();
    uint64_t cur_epoch = 0;
    {
        std::lock_guard<std::mutex> lk(rt_.vmm_mu_);
        auto it = rt_.arenas_by_dev_.find(dev);
        if (it != rt_.arenas_by_dev_.end() && it->second) cur_epoch = it->second->regions_epoch();
    }
    const uint64_t cur_budget = rt_.session_cycle_budget_.load();
    std::vector<std::pair<int, uint64_t>> to_free;
    {
        std::lock_guard<std::mutex> lk(graph_mu_);
        if (owned_by_graph) retain_graph_dctx_unlocked(dev, new_dctx);
        TrackedGraphNode tn{dev, new_dctx, param_ptrs, owned_by_graph,
                            smem_bytes, entry_static_smem_bytes, cur_epoch, cur_budget};
        auto git_map = node_to_graph_.find(node_handle);
        if (git_map != node_to_graph_.end()) {
            auto& st = tracked_graphs_[git_map->second];
            auto nit = st.nodes.find(node_handle);
            if (nit != st.nodes.end() && nit->second.owned_by_graph) {
                release_graph_dctx_unlocked(nit->second.dctx, to_free);
            }
            st.nodes[node_handle] = std::move(tn);
        } else {
            // Node owner not yet observed (e.g. retrieved via GetEdges/GetDependencies) -> store orphan mutation!
            auto oit = orphan_node_kernels_.find(node_handle);
            if (oit != orphan_node_kernels_.end() && oit->second.owned_by_graph) {
                release_graph_dctx_unlocked(oit->second.dctx, to_free);
            }
            orphan_node_kernels_[node_handle] = std::move(tn);
            update_orphan_mutation_count_unlocked();
        }
    }
    rt_.release_freed_graph_dctxs(to_free);
}

void GraphTracker::record_graph_mem_node(uint64_t graph_handle,
                                         uint64_t node_handle,
                                         const std::vector<TrackedGraphMemSpan>& spans) {
    if (graph_handle == 0) return;
    std::vector<std::pair<int, uint64_t>> to_free;
    {
        std::lock_guard<std::mutex> lk(graph_mu_);
        if (node_handle != 0) {
            register_node_owner_unlocked(graph_handle, node_handle, to_free);
            std::vector<TrackedGraphMemSpan> dedup;
            append_unique_mem_spans(dedup, spans);
            tracked_graphs_[graph_handle].mem_nodes[node_handle] = std::move(dedup);
        } else {
            append_unique_mem_spans(tracked_graphs_[graph_handle].capture_mem_ops, spans);
        }
    }
    rt_.release_freed_graph_dctxs(to_free);
}

void GraphTracker::update_graph_mem_node(uint64_t node_handle,
                                         const std::vector<TrackedGraphMemSpan>& spans) {
    if (node_handle == 0) return;
    std::lock_guard<std::mutex> lk(graph_mu_);
    std::vector<TrackedGraphMemSpan> dedup;
    append_unique_mem_spans(dedup, spans);
    auto git_map = node_to_graph_.find(node_handle);
    if (git_map != node_to_graph_.end()) {
        tracked_graphs_[git_map->second].mem_nodes[node_handle] = std::move(dedup);
    } else {
        orphan_node_mem_spans_[node_handle] = std::move(dedup);
        update_orphan_mutation_count_unlocked();
    }
}

void GraphTracker::update_graph_exec_mem_node(uint64_t exec_handle,
                                              uint64_t node_handle,
                                              const std::vector<TrackedGraphMemSpan>& spans) {
    if (exec_handle == 0) return;
    std::lock_guard<std::mutex> lk(graph_mu_);
    auto& st = tracked_graph_execs_[exec_handle];
    if (node_handle != 0) {
        std::vector<TrackedGraphMemSpan> dedup;
        append_unique_mem_spans(dedup, spans);
        st.mem_nodes[node_handle] = std::move(dedup);
    } else {
        append_unique_mem_spans(st.capture_mem_ops, spans);
    }
}

void GraphTracker::record_stream_capture_mem_ops(uint64_t capture_id,
                                                 const std::vector<TrackedGraphMemSpan>& spans) {
    if (capture_id == 0 || spans.empty()) return;
    std::lock_guard<std::mutex> lk(graph_mu_);
    append_unique_mem_spans(active_capture_mem_ops_[capture_id], spans);
}

void GraphTracker::mark_graph_has_untrusted_node(uint64_t graph_handle) {
    if (graph_handle == 0) return;
    std::lock_guard<std::mutex> lk(graph_mu_);
    tracked_graphs_[graph_handle].has_untrusted_node = true;
}

void GraphTracker::mark_graph_node_untrusted(uint64_t node_handle) {
    if (node_handle == 0) return;
    std::lock_guard<std::mutex> lk(graph_mu_);
    auto git_map = node_to_graph_.find(node_handle);
    if (git_map != node_to_graph_.end()) {
        tracked_graphs_[git_map->second].has_untrusted_node = true;
    } else {
        orphan_untrusted_nodes_.insert(node_handle);
        update_orphan_mutation_count_unlocked();
    }
}

void GraphTracker::mark_graph_exec_has_untrusted_node(uint64_t exec_handle) {
    if (exec_handle == 0) return;
    std::lock_guard<std::mutex> lk(graph_mu_);
    tracked_graph_execs_[exec_handle].has_untrusted_node = true;
}

void GraphTracker::mark_stream_capture_untrusted(uint64_t capture_id) {
    if (capture_id == 0) return;
    std::lock_guard<std::mutex> lk(graph_mu_);
    active_capture_untrusted_.insert(capture_id);
}

bool GraphTracker::graph_exec_has_untrusted_node(uint64_t exec_handle) const {
    if (exec_handle == 0) return false;
    std::lock_guard<std::mutex> lk(graph_mu_);
    auto it = tracked_graph_execs_.find(exec_handle);
    return (it != tracked_graph_execs_.end() && it->second.has_untrusted_node);
}

bool GraphTracker::validate_graph_exec_mem_ops(uint64_t exec_handle) {
    if (exec_handle == 0 || !rt_.is_enabled() || !rt_.session_active()) return true;
    std::vector<TrackedGraphMemSpan> spans;
    {
        std::lock_guard<std::mutex> lk(graph_mu_);
        auto it = tracked_graph_execs_.find(exec_handle);
        if (it == tracked_graph_execs_.end()) return true;
        for (const auto& kv : it->second.mem_nodes) {
            append_unique_mem_spans(spans, kv.second);
        }
        for (const auto& kv : it->second.cloned_orig_mem_nodes) {
            append_unique_mem_spans(spans, kv.second);
        }
        append_unique_mem_spans(spans, it->second.capture_mem_ops);
    }
    for (const auto& s : spans) {
        if (s.bytes == 0) continue;
        if (s.is_write) {
            if (!rt_.validate_host_mem_write(s.addr, s.bytes)) return false;
        } else {
            if (!rt_.validate_host_mem_read(s.addr, s.bytes)) return false;
        }
    }
    return true;
}

void GraphTracker::record_graph_clone(uint64_t cloned_graph_handle, uint64_t src_graph_handle) {
    if (cloned_graph_handle == 0 || src_graph_handle == 0 || cloned_graph_handle == src_graph_handle) return;
    std::vector<std::pair<int, uint64_t>> to_free;
    {
        std::lock_guard<std::mutex> lk(graph_mu_);
        std::unordered_set<uint64_t> destroy_visited;
        destroy_graph_recursive_unlocked(cloned_graph_handle, to_free, destroy_visited);

        auto sit = tracked_graphs_.find(src_graph_handle);
        if (sit != tracked_graphs_.end()) {
            TrackedGraphState cloned;
            cloned.has_untrusted_node = sit->second.has_untrusted_node;
            for (const auto& kv : sit->second.nodes) {
                if (kv.second.owned_by_graph) retain_graph_dctx_unlocked(kv.second.device, kv.second.dctx);
                cloned.capture_nodes.push_back(kv.second);
            }
            for (const auto& n : sit->second.capture_nodes) {
                if (n.owned_by_graph) retain_graph_dctx_unlocked(n.device, n.dctx);
                cloned.capture_nodes.push_back(n);
            }
            for (const auto& kv : sit->second.mem_nodes) {
                std::vector<TrackedGraphMemSpan> dedup;
                append_unique_mem_spans(dedup, kv.second);
                cloned.cloned_orig_mem_nodes[kv.first] = std::move(dedup);
            }
            for (const auto& kv : sit->second.cloned_orig_mem_nodes) {
                append_unique_mem_spans(cloned.capture_mem_ops, kv.second);
            }
            append_unique_mem_spans(cloned.capture_mem_ops, sit->second.capture_mem_ops);
            for (const auto& kv : sit->second.embedded_child_graphs) {
                std::vector<TrackedGraphNode> sub_nodes;
                std::vector<TrackedGraphMemSpan> sub_spans;
                bool sub_untrusted = false;
                std::unordered_set<uint64_t> visited;
                visited.insert(src_graph_handle);
                collect_graph_subtree_unlocked(kv.second, sub_nodes, sub_spans, sub_untrusted, visited);
                if (sub_untrusted) cloned.has_untrusted_node = true;
                append_unique_mem_spans(cloned.capture_mem_ops, sub_spans);
                for (const auto& n : sub_nodes) {
                    if (n.owned_by_graph) retain_graph_dctx_unlocked(n.device, n.dctx);
                    cloned.capture_nodes.push_back(n);
                }
            }
            tracked_graphs_[cloned_graph_handle] = std::move(cloned);
        }
    }
    rt_.release_freed_graph_dctxs(to_free);
}

void GraphTracker::record_graph_child(uint64_t parent_graph_handle,
                                      uint64_t child_graph_handle,
                                      uint64_t child_node_handle) {
    if (parent_graph_handle == 0 || child_graph_handle == 0) return;
    std::vector<std::pair<int, uint64_t>> to_free;
    {
        std::lock_guard<std::mutex> lk(graph_mu_);
        if (child_node_handle != 0) {
            register_node_owner_unlocked(parent_graph_handle, child_node_handle, to_free);
        }
        std::vector<TrackedGraphNode> sub_nodes;
        std::vector<TrackedGraphMemSpan> sub_spans;
        bool sub_untrusted = false;
        std::unordered_set<uint64_t> visited;
        collect_graph_subtree_unlocked(child_graph_handle, sub_nodes, sub_spans, sub_untrusted, visited);
        if (!sub_nodes.empty() || !sub_spans.empty() || sub_untrusted) {
            auto& parent = tracked_graphs_[parent_graph_handle];
            if (sub_untrusted) parent.has_untrusted_node = true;
            if (child_node_handle != 0) {
                parent.mem_nodes[child_node_handle] = std::move(sub_spans);
            } else {
                append_unique_mem_spans(parent.capture_mem_ops, sub_spans);
            }
            if (child_node_handle == 0 || parent.recorded_child_nodes.insert(child_node_handle).second) {
                for (const auto& n : sub_nodes) {
                    if (n.owned_by_graph) retain_graph_dctx_unlocked(n.device, n.dctx);
                    parent.capture_nodes.push_back(n);
                }
            }
        }
    }
    rt_.release_freed_graph_dctxs(to_free);
}

void GraphTracker::record_graph_node_child(uint64_t node_handle, uint64_t child_graph_handle) {
    if (node_handle == 0 || child_graph_handle == 0) return;
    std::vector<std::pair<int, uint64_t>> to_free;
    {
        std::lock_guard<std::mutex> lk(graph_mu_);
        auto git_map = node_to_graph_.find(node_handle);
        if (git_map == node_to_graph_.end()) {
            orphan_node_children_[node_handle] = child_graph_handle;
            update_orphan_mutation_count_unlocked();
            return;
        }
        auto pit = tracked_graphs_.find(git_map->second);
        if (pit == tracked_graphs_.end()) return;
        std::vector<TrackedGraphNode> sub_nodes;
        std::vector<TrackedGraphMemSpan> sub_spans;
        bool sub_untrusted = false;
        std::unordered_set<uint64_t> visited;
        collect_graph_subtree_unlocked(child_graph_handle, sub_nodes, sub_spans, sub_untrusted, visited);
        auto& parent = pit->second;
        auto eit = parent.embedded_child_graphs.find(node_handle);
        if (eit != parent.embedded_child_graphs.end() && eit->second != child_graph_handle) {
            std::unordered_set<uint64_t> dvis;
            destroy_graph_recursive_unlocked(eit->second, to_free, dvis);
        }
        if (sub_untrusted) parent.has_untrusted_node = true;
        if (sub_spans.empty()) {
            parent.mem_nodes.erase(node_handle);
        } else {
            parent.mem_nodes[node_handle] = std::move(sub_spans);
        }
        for (const auto& n : sub_nodes) {
            if (n.owned_by_graph) retain_graph_dctx_unlocked(n.device, n.dctx);
            parent.capture_nodes.push_back(n);
        }
    }
    rt_.release_freed_graph_dctxs(to_free);
}

void GraphTracker::record_graph_exec_child(uint64_t exec_handle,
                                           uint64_t child_graph_handle,
                                           uint64_t child_node_handle) {
    if (exec_handle == 0 || child_graph_handle == 0) return;
    std::lock_guard<std::mutex> lk(graph_mu_);
    std::vector<TrackedGraphNode> sub_nodes;
    std::vector<TrackedGraphMemSpan> sub_spans;
    bool sub_untrusted = false;
    std::unordered_set<uint64_t> visited;
    collect_graph_subtree_unlocked(child_graph_handle, sub_nodes, sub_spans, sub_untrusted, visited);
    auto& parent = tracked_graph_execs_[exec_handle];
    if (sub_untrusted) parent.has_untrusted_node = true;
    if (child_node_handle != 0) {
        if (sub_spans.empty()) parent.mem_nodes.erase(child_node_handle);
        else parent.mem_nodes[child_node_handle] = std::move(sub_spans);
    } else {
        append_unique_mem_spans(parent.capture_mem_ops, sub_spans);
    }
    for (const auto& n : sub_nodes) {
        if (n.owned_by_graph) retain_graph_dctx_unlocked(n.device, n.dctx);
        parent.capture_nodes.push_back(n);
    }
}

void GraphTracker::record_stream_capture_begin(uint64_t capture_id) {
    if (capture_id == 0) return;
    std::lock_guard<std::mutex> lk(graph_mu_);
    (void)active_captures_[capture_id];
}

void GraphTracker::bind_stream_capture_to_graph(uint64_t capture_id, uint64_t graph_handle) {
    if (capture_id == 0) return;
    std::vector<std::pair<int, uint64_t>> to_free;
    {
        std::lock_guard<std::mutex> lk(graph_mu_);
        if (graph_handle != 0) {
            (void)tracked_graphs_[graph_handle];
        }
        const bool had_untrusted = (active_capture_untrusted_.erase(capture_id) > 0);
        if (had_untrusted && graph_handle != 0) {
            tracked_graphs_[graph_handle].has_untrusted_node = true;
        }
        auto mit = active_capture_mem_ops_.find(capture_id);
        if (mit != active_capture_mem_ops_.end()) {
            if (graph_handle != 0) {
                append_unique_mem_spans(tracked_graphs_[graph_handle].capture_mem_ops, mit->second);
            }
            active_capture_mem_ops_.erase(mit);
        }
        auto it = active_captures_.find(capture_id);
        if (it != active_captures_.end()) {
            if (graph_handle == 0) {
                for (const auto& n : it->second) {
                    if (n.owned_by_graph) release_graph_dctx_unlocked(n.dctx, to_free);
                }
            } else {
                auto& st = tracked_graphs_[graph_handle];
                for (auto& n : it->second) {
                    st.capture_nodes.push_back(std::move(n));
                }
            }
            active_captures_.erase(it);
        }
    }
    rt_.release_freed_graph_dctxs(to_free);
}

void GraphTracker::record_graph_instantiate(uint64_t exec_handle, uint64_t graph_handle) {
    if (exec_handle == 0 || graph_handle == 0) return;
    std::unordered_set<uint64_t> old_dctxs;
    {
        std::lock_guard<std::mutex> lk(graph_mu_);
        auto old_it = tracked_graph_execs_.find(exec_handle);
        if (old_it != tracked_graph_execs_.end()) {
            for (const auto& kv : old_it->second.nodes) {
                if (kv.second.dctx != 0) old_dctxs.insert(kv.second.dctx);
            }
            for (const auto& n : old_it->second.capture_nodes) {
                if (n.dctx != 0) old_dctxs.insert(n.dctx);
            }
        }
    }
    rt_.drain_pending_audits_for_dctxs(old_dctxs);

    std::vector<std::pair<int, uint64_t>> to_free;
    {
        std::lock_guard<std::mutex> lk(graph_mu_);
        auto old_it = tracked_graph_execs_.find(exec_handle);
        if (old_it != tracked_graph_execs_.end()) {
            for (const auto& kv : old_it->second.nodes) {
                if (kv.second.owned_by_graph) release_graph_dctx_unlocked(kv.second.dctx, to_free);
            }
            for (const auto& n : old_it->second.capture_nodes) {
                if (n.owned_by_graph) release_graph_dctx_unlocked(n.dctx, to_free);
            }
            tracked_graph_execs_.erase(old_it);
        }
        auto git = tracked_graphs_.find(graph_handle);
        if (git != tracked_graphs_.end()) {
            TrackedGraphState cloned = git->second;
            for (const auto& kv : cloned.nodes) {
                if (kv.second.owned_by_graph) retain_graph_dctx_unlocked(kv.second.device, kv.second.dctx);
            }
            for (const auto& n : cloned.capture_nodes) {
                if (n.owned_by_graph) retain_graph_dctx_unlocked(n.device, n.dctx);
            }
            for (const auto& kv : git->second.embedded_child_graphs) {
                std::vector<TrackedGraphNode> sub_nodes;
                std::vector<TrackedGraphMemSpan> sub_spans;
                bool sub_untrusted = false;
                std::unordered_set<uint64_t> visited;
                visited.insert(graph_handle);
                collect_graph_subtree_unlocked(kv.second, sub_nodes, sub_spans, sub_untrusted, visited);
                if (sub_untrusted) cloned.has_untrusted_node = true;
                append_unique_mem_spans(cloned.mem_nodes[kv.first], sub_spans);
                for (const auto& n : sub_nodes) {
                    if (n.owned_by_graph) retain_graph_dctx_unlocked(n.device, n.dctx);
                    cloned.capture_nodes.push_back(n);
                }
            }
            cloned.owned_nodes.clear();
            cloned.embedded_child_graphs.clear();
            tracked_graph_execs_[exec_handle] = std::move(cloned);
        } else {
            tracked_graph_execs_[exec_handle] = TrackedGraphState{};
        }
    }
    rt_.release_freed_graph_dctxs(to_free);
}

void GraphTracker::update_graph_exec_kernel_node(uint64_t exec_handle,
                                                 uint64_t node_handle,
                                                 uint64_t new_dctx,
                                                 const std::vector<uint64_t>& param_ptrs,
                                                 bool owned_by_graph,
                                                 uint32_t smem_bytes,
                                                 uint32_t entry_static_smem_bytes) {
    if (exec_handle == 0 || node_handle == 0 || new_dctx == 0) return;
    std::unordered_set<uint64_t> old_dctxs;
    {
        std::lock_guard<std::mutex> lk(graph_mu_);
        auto eit = tracked_graph_execs_.find(exec_handle);
        if (eit != tracked_graph_execs_.end()) {
            auto nit = eit->second.nodes.find(node_handle);
            if (nit != eit->second.nodes.end() && nit->second.dctx != 0) {
                old_dctxs.insert(nit->second.dctx);
            }
        }
    }
    rt_.drain_pending_audits_for_dctxs(old_dctxs);

    int dev = rt_.active_device();
    uint64_t cur_epoch = 0;
    {
        std::lock_guard<std::mutex> lk(rt_.vmm_mu_);
        auto it = rt_.arenas_by_dev_.find(dev);
        if (it != rt_.arenas_by_dev_.end() && it->second) cur_epoch = it->second->regions_epoch();
    }
    const uint64_t cur_budget = rt_.session_cycle_budget_.load();
    std::vector<std::pair<int, uint64_t>> to_free;
    {
        std::lock_guard<std::mutex> lk(graph_mu_);
        auto& st = tracked_graph_execs_[exec_handle];
        if (owned_by_graph) retain_graph_dctx_unlocked(dev, new_dctx);
        auto nit = st.nodes.find(node_handle);
        if (nit != st.nodes.end() && nit->second.owned_by_graph) {
            release_graph_dctx_unlocked(nit->second.dctx, to_free);
        }
        st.nodes[node_handle] = TrackedGraphNode{dev, new_dctx, param_ptrs, owned_by_graph,
                                                 smem_bytes, entry_static_smem_bytes, cur_epoch, cur_budget};
    }
    rt_.release_freed_graph_dctxs(to_free);
}

void GraphTracker::prepare_graph_exec_launch(uint64_t exec_handle, void* stream) {
    if (exec_handle == 0) return;
    if (stream != nullptr && rt_.driver_->is_stream_capturing(stream)) return;
    {
        std::lock_guard<std::mutex> lk(rt_.vmm_mu_);
        for (auto& kv : rt_.arenas_by_dev_) {
            if (kv.second) {
                kv.second->unmap_drained_ro_rw_aliases();
            }
        }
    }
    std::vector<TrackedGraphNode> nodes_snap;
    std::unordered_set<uint64_t> dctx_set;
    {
        std::lock_guard<std::mutex> lk(graph_mu_);
        auto it = tracked_graph_execs_.find(exec_handle);
        if (it == tracked_graph_execs_.end()) return;
        for (const auto& kv : it->second.nodes) {
            if (kv.second.dctx != 0) {
                nodes_snap.push_back(kv.second);
                dctx_set.insert(kv.second.dctx);
            }
        }
        for (const auto& n : it->second.capture_nodes) {
            if (n.dctx != 0) {
                nodes_snap.push_back(n);
                dctx_set.insert(n.dctx);
            }
        }
    }
    if (nodes_snap.empty()) return;
    rt_.drain_pending_audits_for_dctxs(dctx_set);

    const uint64_t cur_budget = rt_.session_cycle_budget_.load();
    std::unordered_map<uint64_t, std::pair<uint64_t, uint64_t>> refreshed_meta;
    std::unordered_set<uint64_t> seen_dctx;
    for (const auto& n : nodes_snap) {
        if (!seen_dctx.insert(n.dctx).second) continue;
        bool need_full_refresh = false;
        uint64_t cur_epoch = 0;
        {
            std::lock_guard<std::mutex> lk(rt_.vmm_mu_);
            auto it = rt_.arenas_by_dev_.find(n.device);
            if (it != rt_.arenas_by_dev_.end() && it->second) {
                cur_epoch = it->second->regions_epoch();
                if (n.uploaded_regions_epoch == 0 || cur_epoch != n.uploaded_regions_epoch ||
                    cur_budget != n.uploaded_cycle_budget) {
                    need_full_refresh = true;
                    auto cs = it->second->cached_sorted_regions_ptr();
                    KernelGuardCtx hctx{};
                    assemble_guard_ctx_from_sorted(
                        hctx,
                        cs->table,
                        cs->ref_base,
                        cs->ref_end,
                        LaunchPolicy{cur_budget, KG_DEFAULT_STRIDE_MASK},
                        n.smem_bytes,
                        n.param_ptrs.empty() ? nullptr : n.param_ptrs.data(),
                        n.param_ptrs.size());
                    hctx.entry_static_smem_bytes = n.entry_static_smem_bytes;
                    try {
                        it->second->invalidate_ctx_slot_cache(n.dctx);
                        it->second->upload_ctx(n.dctx, hctx, stream, /*force_graph_pin=*/true);
                        refreshed_meta[n.dctx] = {cur_epoch, cur_budget};
                    } catch (...) {
                    }
                }
            }
        }
        if (!need_full_refresh) {
            try {
                rt_.driver_->memset_d8(n.dctx, 0, 64, stream);
            } catch (...) {
            }
        }
    }
    if (!refreshed_meta.empty()) {
        std::lock_guard<std::mutex> lk(graph_mu_);
        auto it = tracked_graph_execs_.find(exec_handle);
        if (it != tracked_graph_execs_.end()) {
            for (auto& kv : it->second.nodes) {
                auto rit = refreshed_meta.find(kv.second.dctx);
                if (rit != refreshed_meta.end()) {
                    kv.second.uploaded_regions_epoch = rit->second.first;
                    kv.second.uploaded_cycle_budget = rit->second.second;
                }
            }
            for (auto& n : it->second.capture_nodes) {
                auto rit = refreshed_meta.find(n.dctx);
                if (rit != refreshed_meta.end()) {
                    n.uploaded_regions_epoch = rit->second.first;
                    n.uploaded_cycle_budget = rit->second.second;
                }
            }
        }
    }
}

void GraphTracker::audit_graph_exec_launch(uint64_t exec_handle, void* stream) {
    if (exec_handle == 0) return;
    const bool is_capturing = (stream != nullptr && rt_.is_enabled() && rt_.driver_->is_stream_capturing(stream));
    if (!is_capturing && !rt_.session_active()) return;
    std::vector<TrackedGraphNode> nodes_snap;
    std::vector<TrackedGraphMemSpan> mem_spans_snap;
    bool has_untrusted = false;
    {
        std::lock_guard<std::mutex> lk(graph_mu_);
        auto it = tracked_graph_execs_.find(exec_handle);
        if (it == tracked_graph_execs_.end()) return;
        has_untrusted = it->second.has_untrusted_node;
        for (const auto& kv : it->second.nodes) {
            if (kv.second.dctx != 0) nodes_snap.push_back(kv.second);
        }
        for (const auto& n : it->second.capture_nodes) {
            if (n.dctx != 0) nodes_snap.push_back(n);
        }
        if (is_capturing) {
            for (const auto& kv : it->second.mem_nodes) {
                append_unique_mem_spans(mem_spans_snap, kv.second);
            }
            for (const auto& kv : it->second.cloned_orig_mem_nodes) {
                append_unique_mem_spans(mem_spans_snap, kv.second);
            }
            append_unique_mem_spans(mem_spans_snap, it->second.capture_mem_ops);
        }
    }
    if (is_capturing) {
        const uint64_t cap_id = rt_.driver_->stream_capture_id(stream);
        if (cap_id != 0) {
            if (has_untrusted) mark_stream_capture_untrusted(cap_id);
            if (!mem_spans_snap.empty()) record_stream_capture_mem_ops(cap_id, mem_spans_snap);
            for (const auto& n : nodes_snap) {
                record_stream_capture_dctx(cap_id, n.device, n.dctx, n.param_ptrs,
                                           n.smem_bytes, n.entry_static_smem_bytes,
                                           n.uploaded_regions_epoch, n.uploaded_cycle_budget);
            }
        }
        return;
    }
    if (nodes_snap.empty()) return;
    for (const auto& n : nodes_snap) {
        uint64_t done_ev = rt_.acquire_audit_event();
        if (done_ev != 0) {
            try {
                rt_.driver_->event_record(done_ev, stream);
            } catch (...) {
                rt_.release_audit_event(done_ev);
                done_ev = 0;
            }
        }
        size_t pending_sz = 0;
        size_t win = 4;
        {
            std::lock_guard<std::mutex> lk(rt_.sess_mu_);
            rt_.sess_pending_audits_.push_back(
                SandboxRuntime::PendingLaunchAudit{n.device, n.dctx, done_ev, graph_monotonic_now_ns(), n.param_ptrs});
            pending_sz = rt_.sess_pending_audits_.size();
            win = rt_.sess_audit_window_;
        }
        if (pending_sz >= 480) {
            rt_.driver_->synchronize_context();
            rt_.drain_pending_audits_synced();
        } else if (pending_sz >= win) {
            rt_.probe_pending_audits(true);
        }
    }
}

void GraphTracker::destroy_graph(uint64_t graph_handle) {
    if (graph_handle == 0) return;
    std::vector<std::pair<int, uint64_t>> to_free;
    {
        std::lock_guard<std::mutex> lk(graph_mu_);
        std::unordered_set<uint64_t> visited;
        destroy_graph_recursive_unlocked(graph_handle, to_free, visited);
    }
    rt_.release_freed_graph_dctxs(to_free);
}

void GraphTracker::destroy_graph_exec(uint64_t exec_handle) {
    if (exec_handle == 0) return;
    std::unordered_set<uint64_t> exec_dctxs;
    {
        std::lock_guard<std::mutex> lk(graph_mu_);
        auto it = tracked_graph_execs_.find(exec_handle);
        if (it == tracked_graph_execs_.end()) return;
        for (const auto& kv : it->second.nodes) exec_dctxs.insert(kv.second.dctx);
        for (const auto& n : it->second.capture_nodes) exec_dctxs.insert(n.dctx);
    }
    rt_.drain_pending_audits_for_dctxs(exec_dctxs);
    std::vector<std::pair<int, uint64_t>> to_free;
    {
        std::lock_guard<std::mutex> lk(graph_mu_);
        auto it = tracked_graph_execs_.find(exec_handle);
        if (it == tracked_graph_execs_.end()) return;
        for (const auto& kv : it->second.nodes) {
            if (kv.second.owned_by_graph) release_graph_dctx_unlocked(kv.second.dctx, to_free);
        }
        for (const auto& n : it->second.capture_nodes) {
            if (n.owned_by_graph) release_graph_dctx_unlocked(n.dctx, to_free);
        }
        tracked_graph_execs_.erase(it);
    }
    rt_.release_freed_graph_dctxs(to_free);
}

void GraphTracker::release_orphan_graph_dctx(uint64_t dctx) {
    if (dctx == 0) return;
    const int dev = rt_.active_device();
    std::vector<std::pair<int, uint64_t>> to_free = {{dev, dctx}};
    rt_.release_freed_graph_dctxs(to_free);
}

} // namespace kernelguard
