#include "hook_internal.hpp"

#include <unordered_set>

namespace {

using namespace kernelguard::interpose;
using kernelguard::KG_FAULT_GLOBAL_READ_OOB;
using kernelguard::KG_FAULT_GLOBAL_WRITE_OOB;
using kernelguard::KG_FAULT_UNSAFE_PTX;
using kernelguard::SandboxRuntime;

void sync_graph_nodes_if_needed(uint64_t root_gh, bool use_cudart) {
    if (root_gh == 0) return;
    auto& rt = SandboxRuntime::instance();
    if (!rt.has_orphan_graph_node_mutations()) return;
    using CuGetNodesFn = CUresult (*)(CUgraph, CUgraphNode*, size_t*);
    using CudaGetNodesFn = int (*)(void*, void**, size_t*);
    static CuGetNodesFn real_cu_get_nodes = resolve_next<CuGetNodesFn>("cuGraphGetNodes");
    static CudaGetNodesFn real_cuda_get_nodes = resolve_next<CudaGetNodesFn>("cudaGraphGetNodes");
    std::vector<uint64_t> worklist = {root_gh};
    std::unordered_set<uint64_t> visited;
    while (!worklist.empty() && rt.has_orphan_graph_node_mutations()) {
        uint64_t gh = worklist.back();
        worklist.pop_back();
        if (gh == 0 || !visited.insert(gh).second) continue;
        std::vector<uint64_t> nhs;
        bool ok = false;
        if (use_cudart && real_cuda_get_nodes) {
            size_t cnt = 0;
            if (real_cuda_get_nodes(reinterpret_cast<void*>(gh), nullptr, &cnt) == 0 && cnt > 0) {
                std::vector<void*> nodes(cnt, nullptr);
                if (real_cuda_get_nodes(reinterpret_cast<void*>(gh), nodes.data(), &cnt) == 0) {
                    nhs.reserve(cnt);
                    for (size_t i = 0; i < cnt; ++i) {
                        if (nodes[i]) nhs.push_back(reinterpret_cast<uint64_t>(nodes[i]));
                    }
                    ok = true;
                }
            }
        }
        if (!ok && real_cu_get_nodes) {
            size_t cnt = 0;
            if (real_cu_get_nodes(reinterpret_cast<CUgraph>(gh), nullptr, &cnt) == CUDA_SUCCESS && cnt > 0) {
                std::vector<CUgraphNode> nodes(cnt, nullptr);
                if (real_cu_get_nodes(reinterpret_cast<CUgraph>(gh), nodes.data(), &cnt) == CUDA_SUCCESS) {
                    nhs.reserve(cnt);
                    for (size_t i = 0; i < cnt; ++i) {
                        if (nodes[i]) nhs.push_back(reinterpret_cast<uint64_t>(nodes[i]));
                    }
                }
            }
        }
        if (!nhs.empty()) {
            rt.sync_graph_node_owners(gh, nhs);
        }
        for (uint64_t emb : rt.get_embedded_child_graphs(gh)) {
            if (visited.count(emb) == 0) worklist.push_back(emb);
        }
    }
}

template <typename ParamsT>
uint64_t extract_kernel_node_fn_key(const ParamsT* nodeParams) {
    uint64_t fn_key = reinterpret_cast<uint64_t>(nodeParams->func);
#if defined(CUDA_VERSION) && CUDA_VERSION >= 12000
    if constexpr (std::is_same_v<ParamsT, CUDA_KERNEL_NODE_PARAMS>) {
        if (fn_key == 0 && nodeParams->kern != nullptr) {
            fn_key = reinterpret_cast<uint64_t>(nodeParams->kern);
        }
    }
#endif
    return fn_key;
}

template <typename ParamsT, typename RealFnT>
CUresult cu_graph_add_kernel_node_impl(RealFnT real_fn,
                                       CUgraphNode* phGraphNode,
                                       CUgraph hGraph,
                                       const CUgraphNode* dependencies,
                                       size_t numDependencies,
                                       const ParamsT* nodeParams,
                                       void* caller_ra,
                                       const char* reject_msg) {
    auto& rt = SandboxRuntime::instance();
    bool mark_untrusted_on_success = false;
    if (rt.is_enabled() && nodeParams) {
        const uint64_t fn_key = extract_kernel_node_fn_key(nodeParams);
        PatchedDriverLaunchArgs patched;
        CUresult prep_rc = build_patched_driver_launch(
            fn_key, nodeParams->sharedMemBytes, nullptr,
            nodeParams->kernelParams, nodeParams->extra, patched, /*for_explicit_graph=*/true);
        if (prep_rc != CUDA_SUCCESS) return prep_rc;
        if (patched.patched) {
            ParamsT copy_params = *nodeParams;
            copy_params.kernelParams = patched.use_extra ? nullptr : patched.params_vec.data();
            copy_params.extra = patched.use_extra ? patched.extra_arr : nodeParams->extra;
            rt.note_intercepted_launch();
            CUresult r = real_fn ? real_fn(phGraphNode, hGraph, dependencies, numDependencies, &copy_params)
                                 : CUDA_ERROR_NOT_SUPPORTED;
            if (r == CUDA_SUCCESS) {
                uint64_t node_h = (phGraphNode && *phGraphNode) ? reinterpret_cast<uint64_t>(*phGraphNode) : 0ULL;
                rt.record_graph_kernel_node(reinterpret_cast<uint64_t>(hGraph), node_h,
                                            patched.eff_ctx, patched.param_ptrs, patched.owned_by_graph,
                                            patched.smem_bytes, patched.entry_static_smem_bytes);
            } else if (patched.owned_by_graph) {
                rt.release_orphan_graph_dctx(patched.eff_ctx);
            }
            return r;
        } else if (!rt.is_trusted_driver_function(fn_key) &&
                   !is_trusted_system_cuda_caller(caller_ra)) {
            if (rt.session_active()) {
                rt.record_session_fault(KG_FAULT_UNSAFE_PTX, 0, reject_msg);
                return CUDA_ERROR_INVALID_VALUE;
            }
            mark_untrusted_on_success = true;
        }
    }
    CUresult r = real_fn ? real_fn(phGraphNode, hGraph, dependencies, numDependencies, nodeParams)
                         : CUDA_ERROR_NOT_SUPPORTED;
    if (r == CUDA_SUCCESS && hGraph) {
        if (phGraphNode && *phGraphNode) {
            rt.record_graph_node_owner(reinterpret_cast<uint64_t>(hGraph),
                                       reinterpret_cast<uint64_t>(*phGraphNode));
        }
        if (mark_untrusted_on_success) {
            rt.mark_graph_has_untrusted_node(reinterpret_cast<uint64_t>(hGraph));
        }
    }
    return r;
}

template <typename ParamsT, typename RealFnT>
CUresult cu_graph_kernel_node_set_params_impl(RealFnT real_fn,
                                              CUgraphNode hNode,
                                              const ParamsT* nodeParams,
                                              void* caller_ra,
                                              const char* reject_msg) {
    auto& rt = SandboxRuntime::instance();
    bool mark_untrusted_on_success = false;
    if (rt.is_enabled() && nodeParams) {
        const uint64_t fn_key = extract_kernel_node_fn_key(nodeParams);
        PatchedDriverLaunchArgs patched;
        CUresult prep_rc = build_patched_driver_launch(
            fn_key, nodeParams->sharedMemBytes, nullptr,
            nodeParams->kernelParams, nodeParams->extra, patched, /*for_explicit_graph=*/true);
        if (prep_rc != CUDA_SUCCESS) return prep_rc;
        if (patched.patched) {
            ParamsT copy_params = *nodeParams;
            copy_params.kernelParams = patched.use_extra ? nullptr : patched.params_vec.data();
            copy_params.extra = patched.use_extra ? patched.extra_arr : nodeParams->extra;
            CUresult r = real_fn ? real_fn(hNode, &copy_params) : CUDA_ERROR_NOT_SUPPORTED;
            if (r == CUDA_SUCCESS) {
                rt.update_graph_kernel_node(reinterpret_cast<uint64_t>(hNode),
                                            patched.eff_ctx, patched.param_ptrs, patched.owned_by_graph,
                                            patched.smem_bytes, patched.entry_static_smem_bytes);
            } else if (patched.owned_by_graph) {
                rt.release_orphan_graph_dctx(patched.eff_ctx);
            }
            return r;
        } else if (!rt.is_trusted_driver_function(fn_key) &&
                   !is_trusted_system_cuda_caller(caller_ra)) {
            if (rt.session_active()) {
                rt.record_session_fault(KG_FAULT_UNSAFE_PTX, 0, reject_msg);
                return CUDA_ERROR_INVALID_VALUE;
            }
            mark_untrusted_on_success = true;
        }
    }
    CUresult r = real_fn ? real_fn(hNode, nodeParams) : CUDA_ERROR_NOT_SUPPORTED;
    if (r == CUDA_SUCCESS && mark_untrusted_on_success && hNode) {
        rt.mark_graph_node_untrusted(reinterpret_cast<uint64_t>(hNode));
    }
    return r;
}

template <typename ParamsT, typename RealFnT>
CUresult cu_graph_exec_kernel_node_set_params_impl(RealFnT real_fn,
                                                   CUgraphExec hGraphExec,
                                                   CUgraphNode hNode,
                                                   const ParamsT* nodeParams,
                                                   void* caller_ra,
                                                   const char* reject_msg) {
    auto& rt = SandboxRuntime::instance();
    bool mark_untrusted_on_success = false;
    if (rt.is_enabled() && nodeParams) {
        const uint64_t fn_key = extract_kernel_node_fn_key(nodeParams);
        PatchedDriverLaunchArgs patched;
        CUresult prep_rc = build_patched_driver_launch(
            fn_key, nodeParams->sharedMemBytes, nullptr,
            nodeParams->kernelParams, nodeParams->extra, patched, /*for_explicit_graph=*/true);
        if (prep_rc != CUDA_SUCCESS) return prep_rc;
        if (patched.patched) {
            ParamsT copy_params = *nodeParams;
            copy_params.kernelParams = patched.use_extra ? nullptr : patched.params_vec.data();
            copy_params.extra = patched.use_extra ? patched.extra_arr : nodeParams->extra;
            CUresult r = real_fn ? real_fn(hGraphExec, hNode, &copy_params) : CUDA_ERROR_NOT_SUPPORTED;
            if (r == CUDA_SUCCESS) {
                rt.update_graph_exec_kernel_node(reinterpret_cast<uint64_t>(hGraphExec),
                                                 reinterpret_cast<uint64_t>(hNode),
                                                 patched.eff_ctx, patched.param_ptrs, patched.owned_by_graph,
                                                 patched.smem_bytes, patched.entry_static_smem_bytes);
            } else if (patched.owned_by_graph) {
                rt.release_orphan_graph_dctx(patched.eff_ctx);
            }
            return r;
        } else if (!rt.is_trusted_driver_function(fn_key) &&
                   !is_trusted_system_cuda_caller(caller_ra)) {
            if (rt.session_active()) {
                rt.record_session_fault(KG_FAULT_UNSAFE_PTX, 0, reject_msg);
                return CUDA_ERROR_INVALID_VALUE;
            }
            mark_untrusted_on_success = true;
        }
    }
    CUresult r = real_fn ? real_fn(hGraphExec, hNode, nodeParams) : CUDA_ERROR_NOT_SUPPORTED;
    if (r == CUDA_SUCCESS && mark_untrusted_on_success && hGraphExec) {
        rt.mark_graph_exec_has_untrusted_node(reinterpret_cast<uint64_t>(hGraphExec));
    }
    return r;
}

#if defined(CUDA_VERSION) && CUDA_VERSION >= 12020
CUresult validate_cu_graph_node_params(const CUgraphNodeParams* nodeParams,
                                       void* caller_ra,
                                       bool& out_mark_untrusted,
                                       std::vector<TrackedGraphMemSpan>& out_mem_spans) {
    out_mark_untrusted = false;
    out_mem_spans.clear();
    if (!nodeParams) return CUDA_SUCCESS;
    auto& rt = SandboxRuntime::instance();
    if (!rt.is_enabled()) return CUDA_SUCCESS;
    switch (nodeParams->type) {
        case CU_GRAPH_NODE_TYPE_MEMCPY:
            if (!validate_cu_memcpy3d(&nodeParams->memcpy.copyParams, &out_mem_spans)) return CUDA_ERROR_INVALID_VALUE;
            break;
        case CU_GRAPH_NODE_TYPE_MEMSET:
            if (!validate_cu_memset_node_params(&nodeParams->memset, &out_mem_spans)) return CUDA_ERROR_INVALID_VALUE;
            break;
        case CU_GRAPH_NODE_TYPE_KERNEL:
            if (!is_trusted_system_cuda_caller(caller_ra)) {
                if (rt.session_active()) {
                    rt.record_session_fault(KG_FAULT_UNSAFE_PTX, 0,
                                            "Fail-Closed: untrusted kernel node via cuGraphAddNode/SetParams blocked");
                    return CUDA_ERROR_INVALID_VALUE;
                }
                out_mark_untrusted = true;
            }
            break;
        case CU_GRAPH_NODE_TYPE_BATCH_MEM_OP:
            if (!validate_cu_batch_mem_ops(nodeParams->memOp.count, nodeParams->memOp.paramArray, &out_mem_spans)) {
                return CUDA_ERROR_INVALID_VALUE;
            }
            if (!is_trusted_system_cuda_caller(caller_ra)) {
                if (rt.session_active()) {
                    rt.record_session_fault(KG_FAULT_UNSAFE_PTX, 0,
                                            "Fail-Closed: untrusted batch-memop graph node blocked");
                    return CUDA_ERROR_INVALID_VALUE;
                }
                out_mark_untrusted = true;
            }
            break;
        case CU_GRAPH_NODE_TYPE_CONDITIONAL:
            if (!is_trusted_system_cuda_caller(caller_ra)) {
                if (rt.session_active()) {
                    rt.record_session_fault(KG_FAULT_UNSAFE_PTX, 0,
                                            "Fail-Closed: untrusted conditional graph node blocked");
                    return CUDA_ERROR_INVALID_VALUE;
                }
                out_mark_untrusted = true;
            }
            break;
        default:
            break;
    }
    return CUDA_SUCCESS;
}

int validate_cuda_graph_node_params(const struct cudaGraphNodeParams* nodeParams,
                                    void* caller_ra,
                                    bool& out_mark_untrusted,
                                    std::vector<TrackedGraphMemSpan>& out_mem_spans) {
    out_mark_untrusted = false;
    out_mem_spans.clear();
    if (!nodeParams) return 0;
    auto& rt = SandboxRuntime::instance();
    if (!rt.is_enabled()) return 0;
    switch (nodeParams->type) {
        case cudaGraphNodeTypeMemcpy:
            if (!validate_cuda_memcpy3d(&nodeParams->memcpy.copyParams, &out_mem_spans)) return 1;
            break;
        case cudaGraphNodeTypeMemset:
            if (!validate_cuda_memset_node_params(&nodeParams->memset, &out_mem_spans)) return 1;
            break;
        case cudaGraphNodeTypeKernel:
            if (rt.is_tracked_cudart_func(nodeParams->kernel.func) ||
                !is_trusted_system_cuda_caller(caller_ra)) {
                if (rt.session_active()) {
                    rt.record_session_fault(KG_FAULT_UNSAFE_PTX, 0,
                                            "Fail-Closed: untrusted kernel node via cudaGraphAddNode/SetParams blocked");
                    return 1;
                }
                out_mark_untrusted = true;
            }
            break;
#if CUDA_VERSION >= 12040
        case cudaGraphNodeTypeConditional:
            if (!is_trusted_system_cuda_caller(caller_ra)) {
                if (rt.session_active()) {
                    rt.record_session_fault(KG_FAULT_UNSAFE_PTX, 0,
                                            "Fail-Closed: untrusted conditional graph node via cudaGraphAddNode/SetParams blocked");
                    return 1;
                }
                out_mark_untrusted = true;
            }
            break;
#endif
        default:
            break;
    }
    return 0;
}
#endif

CUresult cu_graph_launch_impl(CUresult (*real_fn)(CUgraphExec, CUstream),
                              CUgraphExec hGraphExec,
                              CUstream hStream,
                              const char* reject_msg) {
    if (t_in_cudart_graph_launch > 0) {
        return real_fn ? real_fn(hGraphExec, hStream) : CUDA_ERROR_NOT_SUPPORTED;
    }
    auto& rt = SandboxRuntime::instance();
    rt.record_observed_stream(reinterpret_cast<void*>(hStream));
    if (!rt.check_session_launch_budget()) return CUDA_ERROR_INVALID_VALUE;
    const uint64_t exec_h = reinterpret_cast<uint64_t>(hGraphExec);
    if (rt.is_enabled() && rt.session_active()) {
        if (rt.graph_exec_has_untrusted_node(exec_h)) {
            rt.record_session_fault(KG_FAULT_UNSAFE_PTX, 0, reject_msg);
            return CUDA_ERROR_INVALID_VALUE;
        }
        if (!rt.validate_graph_exec_mem_ops(exec_h)) {
            return CUDA_ERROR_INVALID_VALUE;
        }
    }
    rt.prepare_graph_exec_launch(exec_h, reinterpret_cast<void*>(hStream));
    CUresult r = real_fn ? real_fn(hGraphExec, hStream) : CUDA_ERROR_NOT_SUPPORTED;
    if (r == CUDA_SUCCESS) {
        rt.audit_graph_exec_launch(exec_h, reinterpret_cast<void*>(hStream));
    }
    return r;
}

int cuda_graph_launch_impl(int (*real_fn)(void*, void*),
                           void* graphExec,
                           void* stream,
                           const char* reject_msg) {
    auto& rt = SandboxRuntime::instance();
    if (!rt.check_session_launch_budget()) return 9;
    const uint64_t exec_h = reinterpret_cast<uint64_t>(graphExec);
    if (rt.is_enabled() && rt.session_active()) {
        if (rt.graph_exec_has_untrusted_node(exec_h)) {
            rt.record_session_fault(KG_FAULT_UNSAFE_PTX, 0, reject_msg);
            return 1;
        }
        if (!rt.validate_graph_exec_mem_ops(exec_h)) {
            return 1;
        }
    }
    rt.prepare_graph_exec_launch(exec_h, stream);
    int r = 1;
    {
        ScopedThreadCounter guard(t_in_cudart_graph_launch);
        r = real_fn ? real_fn(graphExec, stream) : 1;
    }
    if (r == 0) {
        rt.audit_graph_exec_launch(exec_h, stream);
    }
    return r;
}

} // namespace

extern "C" {

// ============================================================================
// CUDA Driver Graph / GraphExec / StreamCapture Interceptors
// ============================================================================
#ifdef cuGraphAddKernelNode
#undef cuGraphAddKernelNode
#endif
KG_HOOK_EXPORT CUresult cuGraphAddKernelNode_v2(CUgraphNode* phGraphNode,
                                                CUgraph hGraph,
                                                const CUgraphNode* dependencies,
                                                size_t numDependencies,
                                                const CUDA_KERNEL_NODE_PARAMS* nodeParams) {
    using FnT = CUresult (*)(CUgraphNode*, CUgraph, const CUgraphNode*, size_t, const CUDA_KERNEL_NODE_PARAMS*);
    static FnT real_fn = resolve_next<FnT>("cuGraphAddKernelNode_v2");
    if (!real_fn) real_fn = resolve_next<FnT>("cuGraphAddKernelNode");
    return cu_graph_add_kernel_node_impl(
        real_fn, phGraphNode, hGraph, dependencies, numDependencies, nodeParams,
        __builtin_return_address(0),
        "Fail-Closed: untracked kernel node blocked in cuGraphAddKernelNode_v2");
}

KG_HOOK_EXPORT CUresult cuGraphAddKernelNode(CUgraphNode* phGraphNode,
                                             CUgraph hGraph,
                                             const CUgraphNode* dependencies,
                                             size_t numDependencies,
                                             const CUDA_KERNEL_NODE_PARAMS_v1* nodeParams) {
    using FnT = CUresult (*)(CUgraphNode*, CUgraph, const CUgraphNode*, size_t, const CUDA_KERNEL_NODE_PARAMS_v1*);
    static FnT real_fn = resolve_next<FnT>("cuGraphAddKernelNode");
    return cu_graph_add_kernel_node_impl(
        real_fn, phGraphNode, hGraph, dependencies, numDependencies, nodeParams,
        __builtin_return_address(0),
        "Fail-Closed: untracked kernel node blocked in cuGraphAddKernelNode");
}

#ifdef cuGraphKernelNodeSetParams
#undef cuGraphKernelNodeSetParams
#endif
KG_HOOK_EXPORT CUresult cuGraphKernelNodeSetParams_v2(CUgraphNode hNode,
                                                      const CUDA_KERNEL_NODE_PARAMS* nodeParams) {
    using FnT = CUresult (*)(CUgraphNode, const CUDA_KERNEL_NODE_PARAMS*);
    static FnT real_fn = resolve_next<FnT>("cuGraphKernelNodeSetParams_v2");
    if (!real_fn) real_fn = resolve_next<FnT>("cuGraphKernelNodeSetParams");
    return cu_graph_kernel_node_set_params_impl(
        real_fn, hNode, nodeParams, __builtin_return_address(0),
        "Fail-Closed: untracked kernel blocked in cuGraphKernelNodeSetParams_v2");
}

KG_HOOK_EXPORT CUresult cuGraphKernelNodeSetParams(CUgraphNode hNode,
                                                   const CUDA_KERNEL_NODE_PARAMS_v1* nodeParams) {
    using FnT = CUresult (*)(CUgraphNode, const CUDA_KERNEL_NODE_PARAMS_v1*);
    static FnT real_fn = resolve_next<FnT>("cuGraphKernelNodeSetParams");
    return cu_graph_kernel_node_set_params_impl(
        real_fn, hNode, nodeParams, __builtin_return_address(0),
        "Fail-Closed: untracked kernel blocked in cuGraphKernelNodeSetParams");
}

#ifdef cuGraphExecKernelNodeSetParams
#undef cuGraphExecKernelNodeSetParams
#endif
KG_HOOK_EXPORT CUresult cuGraphExecKernelNodeSetParams_v2(CUgraphExec hGraphExec,
                                                          CUgraphNode hNode,
                                                          const CUDA_KERNEL_NODE_PARAMS* nodeParams) {
    using FnT = CUresult (*)(CUgraphExec, CUgraphNode, const CUDA_KERNEL_NODE_PARAMS*);
    static FnT real_fn = resolve_next<FnT>("cuGraphExecKernelNodeSetParams_v2");
    if (!real_fn) real_fn = resolve_next<FnT>("cuGraphExecKernelNodeSetParams");
    return cu_graph_exec_kernel_node_set_params_impl(
        real_fn, hGraphExec, hNode, nodeParams, __builtin_return_address(0),
        "Fail-Closed: untracked kernel blocked in cuGraphExecKernelNodeSetParams_v2");
}

KG_HOOK_EXPORT CUresult cuGraphExecKernelNodeSetParams(CUgraphExec hGraphExec,
                                                       CUgraphNode hNode,
                                                       const CUDA_KERNEL_NODE_PARAMS_v1* nodeParams) {
    using FnT = CUresult (*)(CUgraphExec, CUgraphNode, const CUDA_KERNEL_NODE_PARAMS_v1*);
    static FnT real_fn = resolve_next<FnT>("cuGraphExecKernelNodeSetParams");
    return cu_graph_exec_kernel_node_set_params_impl(
        real_fn, hGraphExec, hNode, nodeParams, __builtin_return_address(0),
        "Fail-Closed: untracked kernel blocked in cuGraphExecKernelNodeSetParams");
}

KG_HOOK_EXPORT CUresult cuGraphAddMemcpyNode(CUgraphNode* phGraphNode,
                                             CUgraph hGraph,
                                             const CUgraphNode* dependencies,
                                             size_t numDependencies,
                                             const CUDA_MEMCPY3D* copyParams,
                                             CUcontext ctx) {
    std::vector<TrackedGraphMemSpan> spans;
    if (!validate_cu_memcpy3d(copyParams, &spans)) return CUDA_ERROR_INVALID_VALUE;
    using FnT = CUresult (*)(CUgraphNode*, CUgraph, const CUgraphNode*, size_t, const CUDA_MEMCPY3D*, CUcontext);
    static FnT real_fn = resolve_next<FnT>("cuGraphAddMemcpyNode");
    CUresult r = real_fn ? real_fn(phGraphNode, hGraph, dependencies, numDependencies, copyParams, ctx)
                         : CUDA_ERROR_NOT_SUPPORTED;
    if (r == CUDA_SUCCESS && hGraph) {
        const uint64_t nh = (phGraphNode && *phGraphNode) ? reinterpret_cast<uint64_t>(*phGraphNode) : 0ULL;
        SandboxRuntime::instance().record_graph_mem_node(reinterpret_cast<uint64_t>(hGraph), nh, spans);
    }
    return r;
}

KG_HOOK_EXPORT CUresult cuGraphMemcpyNodeSetParams(CUgraphNode hNode, const CUDA_MEMCPY3D* nodeParams) {
    std::vector<TrackedGraphMemSpan> spans;
    if (!validate_cu_memcpy3d(nodeParams, &spans)) return CUDA_ERROR_INVALID_VALUE;
    using FnT = CUresult (*)(CUgraphNode, const CUDA_MEMCPY3D*);
    static FnT real_fn = resolve_next<FnT>("cuGraphMemcpyNodeSetParams");
    CUresult r = real_fn ? real_fn(hNode, nodeParams) : CUDA_ERROR_NOT_SUPPORTED;
    if (r == CUDA_SUCCESS && hNode) {
        SandboxRuntime::instance().update_graph_mem_node(reinterpret_cast<uint64_t>(hNode), spans);
    }
    return r;
}

KG_HOOK_EXPORT CUresult cuGraphExecMemcpyNodeSetParams(CUgraphExec hGraphExec,
                                                       CUgraphNode hNode,
                                                       const CUDA_MEMCPY3D* copyParams,
                                                       CUcontext ctx) {
    std::vector<TrackedGraphMemSpan> spans;
    if (!validate_cu_memcpy3d(copyParams, &spans)) return CUDA_ERROR_INVALID_VALUE;
    using FnT = CUresult (*)(CUgraphExec, CUgraphNode, const CUDA_MEMCPY3D*, CUcontext);
    static FnT real_fn = resolve_next<FnT>("cuGraphExecMemcpyNodeSetParams");
    CUresult r = real_fn ? real_fn(hGraphExec, hNode, copyParams, ctx) : CUDA_ERROR_NOT_SUPPORTED;
    if (r == CUDA_SUCCESS && hGraphExec) {
        SandboxRuntime::instance().update_graph_exec_mem_node(
            reinterpret_cast<uint64_t>(hGraphExec), reinterpret_cast<uint64_t>(hNode), spans);
    }
    return r;
}

KG_HOOK_EXPORT CUresult cuGraphAddMemsetNode(CUgraphNode* phGraphNode,
                                             CUgraph hGraph,
                                             const CUgraphNode* dependencies,
                                             size_t numDependencies,
                                             const CUDA_MEMSET_NODE_PARAMS* memsetParams,
                                             CUcontext ctx) {
    std::vector<TrackedGraphMemSpan> spans;
    if (!validate_cu_memset_node_params(memsetParams, &spans)) return CUDA_ERROR_INVALID_VALUE;
    using FnT = CUresult (*)(CUgraphNode*, CUgraph, const CUgraphNode*, size_t, const CUDA_MEMSET_NODE_PARAMS*, CUcontext);
    static FnT real_fn = resolve_next<FnT>("cuGraphAddMemsetNode");
    CUresult r = real_fn ? real_fn(phGraphNode, hGraph, dependencies, numDependencies, memsetParams, ctx)
                         : CUDA_ERROR_NOT_SUPPORTED;
    if (r == CUDA_SUCCESS && hGraph) {
        const uint64_t nh = (phGraphNode && *phGraphNode) ? reinterpret_cast<uint64_t>(*phGraphNode) : 0ULL;
        SandboxRuntime::instance().record_graph_mem_node(reinterpret_cast<uint64_t>(hGraph), nh, spans);
    }
    return r;
}

KG_HOOK_EXPORT CUresult cuGraphMemsetNodeSetParams(CUgraphNode hNode, const CUDA_MEMSET_NODE_PARAMS* nodeParams) {
    std::vector<TrackedGraphMemSpan> spans;
    if (!validate_cu_memset_node_params(nodeParams, &spans)) return CUDA_ERROR_INVALID_VALUE;
    using FnT = CUresult (*)(CUgraphNode, const CUDA_MEMSET_NODE_PARAMS*);
    static FnT real_fn = resolve_next<FnT>("cuGraphMemsetNodeSetParams");
    CUresult r = real_fn ? real_fn(hNode, nodeParams) : CUDA_ERROR_NOT_SUPPORTED;
    if (r == CUDA_SUCCESS && hNode) {
        SandboxRuntime::instance().update_graph_mem_node(reinterpret_cast<uint64_t>(hNode), spans);
    }
    return r;
}

KG_HOOK_EXPORT CUresult cuGraphExecMemsetNodeSetParams(CUgraphExec hGraphExec,
                                                       CUgraphNode hNode,
                                                       const CUDA_MEMSET_NODE_PARAMS* memsetParams,
                                                       CUcontext ctx) {
    std::vector<TrackedGraphMemSpan> spans;
    if (!validate_cu_memset_node_params(memsetParams, &spans)) return CUDA_ERROR_INVALID_VALUE;
    using FnT = CUresult (*)(CUgraphExec, CUgraphNode, const CUDA_MEMSET_NODE_PARAMS*, CUcontext);
    static FnT real_fn = resolve_next<FnT>("cuGraphExecMemsetNodeSetParams");
    CUresult r = real_fn ? real_fn(hGraphExec, hNode, memsetParams, ctx) : CUDA_ERROR_NOT_SUPPORTED;
    if (r == CUDA_SUCCESS && hGraphExec) {
        SandboxRuntime::instance().update_graph_exec_mem_node(
            reinterpret_cast<uint64_t>(hGraphExec), reinterpret_cast<uint64_t>(hNode), spans);
    }
    return r;
}

KG_HOOK_EXPORT CUresult cuGraphAddChildGraphNode(CUgraphNode* phGraphNode,
                                                 CUgraph hGraph,
                                                 const CUgraphNode* dependencies,
                                                 size_t numDependencies,
                                                 CUgraph childGraph) {
    using FnT = CUresult (*)(CUgraphNode*, CUgraph, const CUgraphNode*, size_t, CUgraph);
    static FnT real_fn = resolve_next<FnT>("cuGraphAddChildGraphNode");
    CUresult r = real_fn ? real_fn(phGraphNode, hGraph, dependencies, numDependencies, childGraph)
                         : CUDA_ERROR_NOT_SUPPORTED;
    if (r == CUDA_SUCCESS && hGraph && childGraph) {
        const uint64_t ch = reinterpret_cast<uint64_t>(childGraph);
        sync_graph_nodes_if_needed(ch, false);
        const uint64_t nh = (phGraphNode && *phGraphNode) ? reinterpret_cast<uint64_t>(*phGraphNode) : 0ULL;
        SandboxRuntime::instance().record_graph_child(reinterpret_cast<uint64_t>(hGraph), ch, nh);
    }
    return r;
}

KG_HOOK_EXPORT CUresult cuGraphChildGraphNodeGetGraph(CUgraphNode hNode, CUgraph* phGraph) {
    using FnT = CUresult (*)(CUgraphNode, CUgraph*);
    static FnT real_fn = resolve_next<FnT>("cuGraphChildGraphNodeGetGraph");
    CUresult r = real_fn ? real_fn(hNode, phGraph) : CUDA_ERROR_NOT_SUPPORTED;
    if (r == CUDA_SUCCESS && hNode && phGraph && *phGraph) {
        SandboxRuntime::instance().record_embedded_child_graph(
            reinterpret_cast<uint64_t>(hNode), reinterpret_cast<uint64_t>(*phGraph));
    }
    return r;
}

KG_HOOK_EXPORT CUresult cuGraphExecChildGraphNodeSetParams(CUgraphExec hGraphExec,
                                                           CUgraphNode hNode,
                                                           CUgraph childGraph) {
    using FnT = CUresult (*)(CUgraphExec, CUgraphNode, CUgraph);
    static FnT real_fn = resolve_next<FnT>("cuGraphExecChildGraphNodeSetParams");
    CUresult r = real_fn ? real_fn(hGraphExec, hNode, childGraph) : CUDA_ERROR_NOT_SUPPORTED;
    if (r == CUDA_SUCCESS && hGraphExec && childGraph && t_in_cudart_graph_exec_child == 0) {
        const uint64_t ch = reinterpret_cast<uint64_t>(childGraph);
        sync_graph_nodes_if_needed(ch, false);
        SandboxRuntime::instance().record_graph_exec_child(
            reinterpret_cast<uint64_t>(hGraphExec), ch, reinterpret_cast<uint64_t>(hNode));
    }
    return r;
}

KG_HOOK_EXPORT CUresult cuGraphClone(CUgraph* phGraphClone, CUgraph originalGraph) {
    using FnT = CUresult (*)(CUgraph*, CUgraph);
    static FnT real_fn = resolve_next<FnT>("cuGraphClone");
    CUresult r = real_fn ? real_fn(phGraphClone, originalGraph) : CUDA_ERROR_NOT_SUPPORTED;
    if (r == CUDA_SUCCESS && phGraphClone && *phGraphClone && originalGraph) {
        const uint64_t src_h = reinterpret_cast<uint64_t>(originalGraph);
        sync_graph_nodes_if_needed(src_h, false);
        SandboxRuntime::instance().record_graph_clone(
            reinterpret_cast<uint64_t>(*phGraphClone), src_h);
    }
    return r;
}

KG_HOOK_EXPORT CUresult cuGraphNodeFindInClone(CUgraphNode* phNode,
                                               CUgraphNode hOriginalNode,
                                               CUgraph hClonedGraph) {
    using FnT = CUresult (*)(CUgraphNode*, CUgraphNode, CUgraph);
    static FnT real_fn = resolve_next<FnT>("cuGraphNodeFindInClone");
    CUresult r = real_fn ? real_fn(phNode, hOriginalNode, hClonedGraph) : CUDA_ERROR_NOT_SUPPORTED;
    if (r == CUDA_SUCCESS && phNode && *phNode && hClonedGraph) {
        SandboxRuntime::instance().record_graph_clone_node_mapping(
            reinterpret_cast<uint64_t>(hClonedGraph),
            reinterpret_cast<uint64_t>(hOriginalNode),
            reinterpret_cast<uint64_t>(*phNode));
    }
    return r;
}

KG_HOOK_EXPORT CUresult cuGraphGetNodes(CUgraph hGraph, CUgraphNode* nodes, size_t* numNodes) {
    using FnT = CUresult (*)(CUgraph, CUgraphNode*, size_t*);
    static FnT real_fn = resolve_next<FnT>("cuGraphGetNodes");
    CUresult r = real_fn ? real_fn(hGraph, nodes, numNodes) : CUDA_ERROR_NOT_SUPPORTED;
    if (r == CUDA_SUCCESS && hGraph && nodes && numNodes) {
        auto& rt = SandboxRuntime::instance();
        const uint64_t gh = reinterpret_cast<uint64_t>(hGraph);
        for (size_t i = 0; i < *numNodes; ++i) {
            if (nodes[i]) rt.record_graph_node_owner(gh, reinterpret_cast<uint64_t>(nodes[i]));
        }
    }
    return r;
}

KG_HOOK_EXPORT CUresult cuGraphGetRootNodes(CUgraph hGraph, CUgraphNode* rootNodes, size_t* numRootNodes) {
    using FnT = CUresult (*)(CUgraph, CUgraphNode*, size_t*);
    static FnT real_fn = resolve_next<FnT>("cuGraphGetRootNodes");
    CUresult r = real_fn ? real_fn(hGraph, rootNodes, numRootNodes) : CUDA_ERROR_NOT_SUPPORTED;
    if (r == CUDA_SUCCESS && hGraph && rootNodes && numRootNodes) {
        auto& rt = SandboxRuntime::instance();
        const uint64_t gh = reinterpret_cast<uint64_t>(hGraph);
        for (size_t i = 0; i < *numRootNodes; ++i) {
            if (rootNodes[i]) rt.record_graph_node_owner(gh, reinterpret_cast<uint64_t>(rootNodes[i]));
        }
    }
    return r;
}

KG_HOOK_EXPORT CUresult cuGraphDestroyNode(CUgraphNode hNode) {
    using FnT = CUresult (*)(CUgraphNode);
    static FnT real_fn = resolve_next<FnT>("cuGraphDestroyNode");
    CUresult r = real_fn ? real_fn(hNode) : CUDA_ERROR_NOT_SUPPORTED;
    if (r == CUDA_SUCCESS && hNode) {
        SandboxRuntime::instance().destroy_graph_node(reinterpret_cast<uint64_t>(hNode));
    }
    return r;
}

#if defined(CUDA_VERSION) && CUDA_VERSION >= 11070
KG_HOOK_EXPORT CUresult cuGraphAddBatchMemOpNode(CUgraphNode* phGraphNode,
                                                 CUgraph hGraph,
                                                 const CUgraphNode* dependencies,
                                                 size_t numDependencies,
                                                 const CUDA_BATCH_MEM_OP_NODE_PARAMS* nodeParams) {
    auto& rt = SandboxRuntime::instance();
    std::vector<TrackedGraphMemSpan> spans;
    bool mark_untrusted = false;
    if (rt.is_enabled()) {
        if (nodeParams && !validate_cu_batch_mem_ops(nodeParams->count, nodeParams->paramArray, &spans)) {
            return CUDA_ERROR_INVALID_VALUE;
        }
        if (!is_trusted_system_cuda_caller(__builtin_return_address(0))) {
            if (rt.session_active()) {
                rt.record_session_fault(KG_FAULT_UNSAFE_PTX, 0,
                                        "Fail-Closed: untrusted cuGraphAddBatchMemOpNode blocked during active session");
                return CUDA_ERROR_INVALID_VALUE;
            }
            mark_untrusted = true;
        }
    }
    using FnT = CUresult (*)(CUgraphNode*, CUgraph, const CUgraphNode*, size_t, const CUDA_BATCH_MEM_OP_NODE_PARAMS*);
    static FnT real_fn = resolve_next<FnT>("cuGraphAddBatchMemOpNode");
    CUresult r = real_fn ? real_fn(phGraphNode, hGraph, dependencies, numDependencies, nodeParams)
                         : CUDA_ERROR_NOT_SUPPORTED;
    if (r == CUDA_SUCCESS && hGraph) {
        const uint64_t gh = reinterpret_cast<uint64_t>(hGraph);
        const uint64_t nh = (phGraphNode && *phGraphNode) ? reinterpret_cast<uint64_t>(*phGraphNode) : 0ULL;
        rt.record_graph_mem_node(gh, nh, spans);
        if (mark_untrusted) rt.mark_graph_has_untrusted_node(gh);
    }
    return r;
}

KG_HOOK_EXPORT CUresult cuGraphBatchMemOpNodeSetParams(CUgraphNode hNode,
                                                       const CUDA_BATCH_MEM_OP_NODE_PARAMS* nodeParams) {
    auto& rt = SandboxRuntime::instance();
    std::vector<TrackedGraphMemSpan> spans;
    bool mark_untrusted = false;
    if (rt.is_enabled()) {
        if (nodeParams && !validate_cu_batch_mem_ops(nodeParams->count, nodeParams->paramArray, &spans)) {
            return CUDA_ERROR_INVALID_VALUE;
        }
        if (!is_trusted_system_cuda_caller(__builtin_return_address(0))) {
            if (rt.session_active()) {
                rt.record_session_fault(KG_FAULT_UNSAFE_PTX, 0,
                                        "Fail-Closed: untrusted cuGraphBatchMemOpNodeSetParams blocked during active session");
                return CUDA_ERROR_INVALID_VALUE;
            }
            mark_untrusted = true;
        }
    }
    using FnT = CUresult (*)(CUgraphNode, const CUDA_BATCH_MEM_OP_NODE_PARAMS*);
    static FnT real_fn = resolve_next<FnT>("cuGraphBatchMemOpNodeSetParams");
    CUresult r = real_fn ? real_fn(hNode, nodeParams) : CUDA_ERROR_NOT_SUPPORTED;
    if (r == CUDA_SUCCESS && hNode) {
        const uint64_t nh = reinterpret_cast<uint64_t>(hNode);
        rt.update_graph_mem_node(nh, spans);
        if (mark_untrusted) rt.mark_graph_node_untrusted(nh);
    }
    return r;
}

KG_HOOK_EXPORT CUresult cuGraphExecBatchMemOpNodeSetParams(CUgraphExec hGraphExec,
                                                           CUgraphNode hNode,
                                                           const CUDA_BATCH_MEM_OP_NODE_PARAMS* nodeParams) {
    auto& rt = SandboxRuntime::instance();
    std::vector<TrackedGraphMemSpan> spans;
    bool mark_untrusted = false;
    if (rt.is_enabled()) {
        if (nodeParams && !validate_cu_batch_mem_ops(nodeParams->count, nodeParams->paramArray, &spans)) {
            return CUDA_ERROR_INVALID_VALUE;
        }
        if (!is_trusted_system_cuda_caller(__builtin_return_address(0))) {
            if (rt.session_active()) {
                rt.record_session_fault(KG_FAULT_UNSAFE_PTX, 0,
                                        "Fail-Closed: untrusted cuGraphExecBatchMemOpNodeSetParams blocked during active session");
                return CUDA_ERROR_INVALID_VALUE;
            }
            mark_untrusted = true;
        }
    }
    using FnT = CUresult (*)(CUgraphExec, CUgraphNode, const CUDA_BATCH_MEM_OP_NODE_PARAMS*);
    static FnT real_fn = resolve_next<FnT>("cuGraphExecBatchMemOpNodeSetParams");
    CUresult r = real_fn ? real_fn(hGraphExec, hNode, nodeParams) : CUDA_ERROR_NOT_SUPPORTED;
    if (r == CUDA_SUCCESS && hGraphExec) {
        const uint64_t eh = reinterpret_cast<uint64_t>(hGraphExec);
        rt.update_graph_exec_mem_node(eh, reinterpret_cast<uint64_t>(hNode), spans);
        if (mark_untrusted) rt.mark_graph_exec_has_untrusted_node(eh);
    }
    return r;
}
#endif

#if defined(CUDA_VERSION) && CUDA_VERSION >= 12020
#ifdef cuGraphAddNode
#undef cuGraphAddNode
#endif
#if CUDA_VERSION >= 12030
KG_HOOK_EXPORT CUresult cuGraphAddNode_v2(CUgraphNode* phGraphNode,
                                          CUgraph hGraph,
                                          const CUgraphNode* dependencies,
                                          const CUgraphEdgeData* dependencyData,
                                          size_t numDependencies,
                                          CUgraphNodeParams* nodeParams) {
    bool mark_untrusted = false;
    std::vector<TrackedGraphMemSpan> mem_spans;
    CUresult vrc = validate_cu_graph_node_params(nodeParams, __builtin_return_address(0), mark_untrusted, mem_spans);
    if (vrc != CUDA_SUCCESS) return vrc;
    using FnT = CUresult (*)(CUgraphNode*, CUgraph, const CUgraphNode*, const CUgraphEdgeData*, size_t, CUgraphNodeParams*);
    static FnT real_fn = resolve_next<FnT>("cuGraphAddNode_v2");
    CUresult r = real_fn ? real_fn(phGraphNode, hGraph, dependencies, dependencyData, numDependencies, nodeParams)
                         : CUDA_ERROR_NOT_SUPPORTED;
    if (r == CUDA_SUCCESS && hGraph && nodeParams) {
        auto& rt = SandboxRuntime::instance();
        const uint64_t gh = reinterpret_cast<uint64_t>(hGraph);
        const uint64_t nh = (phGraphNode && *phGraphNode) ? reinterpret_cast<uint64_t>(*phGraphNode) : 0ULL;
        if (nh != 0) rt.record_graph_node_owner(gh, nh);
        if (mark_untrusted) rt.mark_graph_has_untrusted_node(gh);
        if (nodeParams->type == CU_GRAPH_NODE_TYPE_MEMCPY ||
            nodeParams->type == CU_GRAPH_NODE_TYPE_MEMSET ||
            nodeParams->type == CU_GRAPH_NODE_TYPE_BATCH_MEM_OP) {
            rt.record_graph_mem_node(gh, nh, mem_spans);
        }
        if (nodeParams->type == CU_GRAPH_NODE_TYPE_GRAPH && nodeParams->graph.graph) {
            const uint64_t ch = reinterpret_cast<uint64_t>(nodeParams->graph.graph);
            sync_graph_nodes_if_needed(ch, false);
            rt.record_graph_child(gh, ch, nh);
        }
    }
    return r;
}
#endif

KG_HOOK_EXPORT CUresult cuGraphAddNode(CUgraphNode* phGraphNode,
                                       CUgraph hGraph,
                                       const CUgraphNode* dependencies,
                                       size_t numDependencies,
                                       CUgraphNodeParams* nodeParams) {
    bool mark_untrusted = false;
    std::vector<TrackedGraphMemSpan> mem_spans;
    CUresult vrc = validate_cu_graph_node_params(nodeParams, __builtin_return_address(0), mark_untrusted, mem_spans);
    if (vrc != CUDA_SUCCESS) return vrc;
    using FnT = CUresult (*)(CUgraphNode*, CUgraph, const CUgraphNode*, size_t, CUgraphNodeParams*);
    static FnT real_fn = resolve_next<FnT>("cuGraphAddNode");
    CUresult r = real_fn ? real_fn(phGraphNode, hGraph, dependencies, numDependencies, nodeParams)
                         : CUDA_ERROR_NOT_SUPPORTED;
    if (r == CUDA_SUCCESS && hGraph && nodeParams) {
        auto& rt = SandboxRuntime::instance();
        const uint64_t gh = reinterpret_cast<uint64_t>(hGraph);
        const uint64_t nh = (phGraphNode && *phGraphNode) ? reinterpret_cast<uint64_t>(*phGraphNode) : 0ULL;
        if (nh != 0) rt.record_graph_node_owner(gh, nh);
        if (mark_untrusted) rt.mark_graph_has_untrusted_node(gh);
        if (nodeParams->type == CU_GRAPH_NODE_TYPE_MEMCPY ||
            nodeParams->type == CU_GRAPH_NODE_TYPE_MEMSET ||
            nodeParams->type == CU_GRAPH_NODE_TYPE_BATCH_MEM_OP) {
            rt.record_graph_mem_node(gh, nh, mem_spans);
        }
        if (nodeParams->type == CU_GRAPH_NODE_TYPE_GRAPH && nodeParams->graph.graph) {
            const uint64_t ch = reinterpret_cast<uint64_t>(nodeParams->graph.graph);
            sync_graph_nodes_if_needed(ch, false);
            rt.record_graph_child(gh, ch, nh);
        }
    }
    return r;
}

KG_HOOK_EXPORT CUresult cuGraphNodeSetParams(CUgraphNode hNode, CUgraphNodeParams* nodeParams) {
    bool mark_untrusted = false;
    std::vector<TrackedGraphMemSpan> mem_spans;
    CUresult vrc = validate_cu_graph_node_params(nodeParams, __builtin_return_address(0), mark_untrusted, mem_spans);
    if (vrc != CUDA_SUCCESS) return vrc;
    using FnT = CUresult (*)(CUgraphNode, CUgraphNodeParams*);
    static FnT real_fn = resolve_next<FnT>("cuGraphNodeSetParams");
    CUresult r = real_fn ? real_fn(hNode, nodeParams) : CUDA_ERROR_NOT_SUPPORTED;
    if (r == CUDA_SUCCESS && hNode && nodeParams) {
        auto& rt = SandboxRuntime::instance();
        const uint64_t nh = reinterpret_cast<uint64_t>(hNode);
        if (mark_untrusted) rt.mark_graph_node_untrusted(nh);
        if (nodeParams->type == CU_GRAPH_NODE_TYPE_MEMCPY ||
            nodeParams->type == CU_GRAPH_NODE_TYPE_MEMSET ||
            nodeParams->type == CU_GRAPH_NODE_TYPE_BATCH_MEM_OP) {
            rt.update_graph_mem_node(nh, mem_spans);
        }
        if (nodeParams->type == CU_GRAPH_NODE_TYPE_GRAPH && nodeParams->graph.graph) {
            const uint64_t ch = reinterpret_cast<uint64_t>(nodeParams->graph.graph);
            sync_graph_nodes_if_needed(ch, false);
            rt.record_graph_node_child(nh, ch);
        }
    }
    return r;
}

KG_HOOK_EXPORT CUresult cuGraphExecNodeSetParams(CUgraphExec hGraphExec,
                                                 CUgraphNode hNode,
                                                 CUgraphNodeParams* nodeParams) {
    bool mark_untrusted = false;
    std::vector<TrackedGraphMemSpan> mem_spans;
    CUresult vrc = validate_cu_graph_node_params(nodeParams, __builtin_return_address(0), mark_untrusted, mem_spans);
    if (vrc != CUDA_SUCCESS) return vrc;
    using FnT = CUresult (*)(CUgraphExec, CUgraphNode, CUgraphNodeParams*);
    static FnT real_fn = resolve_next<FnT>("cuGraphExecNodeSetParams");
    CUresult r = real_fn ? real_fn(hGraphExec, hNode, nodeParams) : CUDA_ERROR_NOT_SUPPORTED;
    if (r == CUDA_SUCCESS && hGraphExec && nodeParams) {
        auto& rt = SandboxRuntime::instance();
        const uint64_t eh = reinterpret_cast<uint64_t>(hGraphExec);
        const uint64_t nh = reinterpret_cast<uint64_t>(hNode);
        if (mark_untrusted) rt.mark_graph_exec_has_untrusted_node(eh);
        if (nodeParams->type == CU_GRAPH_NODE_TYPE_MEMCPY ||
            nodeParams->type == CU_GRAPH_NODE_TYPE_MEMSET ||
            nodeParams->type == CU_GRAPH_NODE_TYPE_BATCH_MEM_OP) {
            rt.update_graph_exec_mem_node(eh, nh, mem_spans);
        }
        if (nodeParams->type == CU_GRAPH_NODE_TYPE_GRAPH && nodeParams->graph.graph &&
            t_in_cudart_graph_exec_child == 0) {
            const uint64_t ch = reinterpret_cast<uint64_t>(nodeParams->graph.graph);
            sync_graph_nodes_if_needed(ch, false);
            rt.record_graph_exec_child(eh, ch, nh);
        }
    }
    return r;
}
#endif

#ifdef cuStreamBeginCapture
#undef cuStreamBeginCapture
#endif
#ifdef cuStreamBeginCaptureToGraph
#undef cuStreamBeginCaptureToGraph
#endif

KG_HOOK_EXPORT CUresult cuStreamBeginCapture(CUstream hStream) {
    using FnT = CUresult (*)(CUstream);
    static FnT real_fn = resolve_next<FnT>("cuStreamBeginCapture");
    CUresult r = real_fn ? real_fn(hStream) : CUDA_ERROR_NOT_SUPPORTED;
    if (r == CUDA_SUCCESS) {
        auto& rt = SandboxRuntime::instance();
        const uint64_t cap_id = rt.driver().stream_capture_id(reinterpret_cast<void*>(hStream));
        if (cap_id != 0) rt.record_stream_capture_begin(cap_id);
    }
    return r;
}

KG_HOOK_EXPORT CUresult cuStreamBeginCapture_ptsz(CUstream hStream) {
    using FnT = CUresult (*)(CUstream);
    static FnT real_fn = resolve_next<FnT>("cuStreamBeginCapture_ptsz");
    if (!real_fn) real_fn = resolve_next<FnT>("cuStreamBeginCapture");
    CUresult r = real_fn ? real_fn(hStream) : CUDA_ERROR_NOT_SUPPORTED;
    if (r == CUDA_SUCCESS) {
        auto& rt = SandboxRuntime::instance();
        const uint64_t cap_id = rt.driver().stream_capture_id(reinterpret_cast<void*>(hStream));
        if (cap_id != 0) rt.record_stream_capture_begin(cap_id);
    }
    return r;
}

KG_HOOK_EXPORT CUresult cuStreamBeginCapture_v2(CUstream hStream, CUstreamCaptureMode mode) {
    using FnT = CUresult (*)(CUstream, CUstreamCaptureMode);
    static FnT real_fn = resolve_next<FnT>("cuStreamBeginCapture_v2");
    CUresult r = real_fn ? real_fn(hStream, mode) : CUDA_ERROR_NOT_SUPPORTED;
    if (r == CUDA_SUCCESS) {
        auto& rt = SandboxRuntime::instance();
        const uint64_t cap_id = rt.driver().stream_capture_id(reinterpret_cast<void*>(hStream));
        if (cap_id != 0) rt.record_stream_capture_begin(cap_id);
    }
    return r;
}

KG_HOOK_EXPORT CUresult cuStreamBeginCapture_v2_ptsz(CUstream hStream, CUstreamCaptureMode mode) {
    using FnT = CUresult (*)(CUstream, CUstreamCaptureMode);
    static FnT real_fn = resolve_next<FnT>("cuStreamBeginCapture_v2_ptsz");
    if (!real_fn) real_fn = resolve_next<FnT>("cuStreamBeginCapture_v2");
    CUresult r = real_fn ? real_fn(hStream, mode) : CUDA_ERROR_NOT_SUPPORTED;
    if (r == CUDA_SUCCESS) {
        auto& rt = SandboxRuntime::instance();
        const uint64_t cap_id = rt.driver().stream_capture_id(reinterpret_cast<void*>(hStream));
        if (cap_id != 0) rt.record_stream_capture_begin(cap_id);
    }
    return r;
}

#if defined(CUDA_VERSION) && CUDA_VERSION >= 12030
KG_HOOK_EXPORT CUresult cuStreamBeginCaptureToGraph(CUstream hStream,
                                                    CUgraph hGraph,
                                                    const CUgraphNode* dependencies,
                                                    const CUgraphEdgeData* dependencyData,
                                                    size_t numDependencies,
                                                    CUstreamCaptureMode mode) {
    using FnT = CUresult (*)(CUstream, CUgraph, const CUgraphNode*, const CUgraphEdgeData*, size_t, CUstreamCaptureMode);
    static FnT real_fn = resolve_next<FnT>("cuStreamBeginCaptureToGraph");
    CUresult r = real_fn ? real_fn(hStream, hGraph, dependencies, dependencyData, numDependencies, mode)
                         : CUDA_ERROR_NOT_SUPPORTED;
    if (r == CUDA_SUCCESS) {
        auto& rt = SandboxRuntime::instance();
        const uint64_t cap_id = rt.driver().stream_capture_id(reinterpret_cast<void*>(hStream));
        if (cap_id != 0) rt.record_stream_capture_begin(cap_id);
    }
    return r;
}

KG_HOOK_EXPORT CUresult cuStreamBeginCaptureToGraph_ptsz(CUstream hStream,
                                                         CUgraph hGraph,
                                                         const CUgraphNode* dependencies,
                                                         const CUgraphEdgeData* dependencyData,
                                                         size_t numDependencies,
                                                         CUstreamCaptureMode mode) {
    using FnT = CUresult (*)(CUstream, CUgraph, const CUgraphNode*, const CUgraphEdgeData*, size_t, CUstreamCaptureMode);
    static FnT real_fn = resolve_next<FnT>("cuStreamBeginCaptureToGraph_ptsz");
    if (!real_fn) real_fn = resolve_next<FnT>("cuStreamBeginCaptureToGraph");
    CUresult r = real_fn ? real_fn(hStream, hGraph, dependencies, dependencyData, numDependencies, mode)
                         : CUDA_ERROR_NOT_SUPPORTED;
    if (r == CUDA_SUCCESS) {
        auto& rt = SandboxRuntime::instance();
        const uint64_t cap_id = rt.driver().stream_capture_id(reinterpret_cast<void*>(hStream));
        if (cap_id != 0) rt.record_stream_capture_begin(cap_id);
    }
    return r;
}
#endif

KG_HOOK_EXPORT CUresult cuStreamEndCapture(CUstream hStream, CUgraph* phGraph) {
    using FnT = CUresult (*)(CUstream, CUgraph*);
    static FnT real_fn = resolve_next<FnT>("cuStreamEndCapture");
    auto& rt = SandboxRuntime::instance();
    const uint64_t cap_id = rt.driver().stream_capture_id(reinterpret_cast<void*>(hStream));
    CUresult r = real_fn ? real_fn(hStream, phGraph) : CUDA_ERROR_NOT_SUPPORTED;
    if (cap_id != 0) {
        const uint64_t gh = (r == CUDA_SUCCESS && phGraph && *phGraph) ? reinterpret_cast<uint64_t>(*phGraph) : 0ULL;
        rt.bind_stream_capture_to_graph(cap_id, gh);
    }
    return r;
}

KG_HOOK_EXPORT CUresult cuStreamEndCapture_ptsz(CUstream hStream, CUgraph* phGraph) {
    using FnT = CUresult (*)(CUstream, CUgraph*);
    static FnT real_fn = resolve_next<FnT>("cuStreamEndCapture_ptsz");
    if (!real_fn) real_fn = resolve_next<FnT>("cuStreamEndCapture");
    auto& rt = SandboxRuntime::instance();
    const uint64_t cap_id = rt.driver().stream_capture_id(reinterpret_cast<void*>(hStream));
    CUresult r = real_fn ? real_fn(hStream, phGraph) : CUDA_ERROR_NOT_SUPPORTED;
    if (cap_id != 0) {
        const uint64_t gh = (r == CUDA_SUCCESS && phGraph && *phGraph) ? reinterpret_cast<uint64_t>(*phGraph) : 0ULL;
        rt.bind_stream_capture_to_graph(cap_id, gh);
    }
    return r;
}

KG_HOOK_EXPORT CUresult cuGraphInstantiateWithFlags(CUgraphExec* phGraphExec, CUgraph hGraph, unsigned long long flags) {
    using FnT = CUresult (*)(CUgraphExec*, CUgraph, unsigned long long);
    static FnT real_fn = resolve_next<FnT>("cuGraphInstantiateWithFlags");
    CUresult r = real_fn ? real_fn(phGraphExec, hGraph, flags) : CUDA_ERROR_NOT_SUPPORTED;
    if (r == CUDA_SUCCESS && phGraphExec && *phGraphExec && hGraph) {
        const uint64_t gh = reinterpret_cast<uint64_t>(hGraph);
        sync_graph_nodes_if_needed(gh, false);
        SandboxRuntime::instance().record_graph_instantiate(reinterpret_cast<uint64_t>(*phGraphExec), gh);
    }
    return r;
}

#if defined(CUDA_VERSION) && CUDA_VERSION >= 12000
KG_HOOK_EXPORT CUresult cuGraphInstantiateWithParams(CUgraphExec* phGraphExec,
                                                     CUgraph hGraph,
                                                     CUDA_GRAPH_INSTANTIATE_PARAMS* instantiateParams) {
    using FnT = CUresult (*)(CUgraphExec*, CUgraph, CUDA_GRAPH_INSTANTIATE_PARAMS*);
    static FnT real_fn = resolve_next<FnT>("cuGraphInstantiateWithParams");
    CUresult r = real_fn ? real_fn(phGraphExec, hGraph, instantiateParams) : CUDA_ERROR_NOT_SUPPORTED;
    if (r == CUDA_SUCCESS && phGraphExec && *phGraphExec && hGraph) {
        const uint64_t gh = reinterpret_cast<uint64_t>(hGraph);
        sync_graph_nodes_if_needed(gh, false);
        SandboxRuntime::instance().record_graph_instantiate(reinterpret_cast<uint64_t>(*phGraphExec), gh);
    }
    return r;
}

KG_HOOK_EXPORT CUresult cuGraphInstantiateWithParams_ptsz(CUgraphExec* phGraphExec,
                                                          CUgraph hGraph,
                                                          CUDA_GRAPH_INSTANTIATE_PARAMS* instantiateParams) {
    using FnT = CUresult (*)(CUgraphExec*, CUgraph, CUDA_GRAPH_INSTANTIATE_PARAMS*);
    static FnT real_fn = resolve_next<FnT>("cuGraphInstantiateWithParams_ptsz");
    if (!real_fn) real_fn = resolve_next<FnT>("cuGraphInstantiateWithParams");
    CUresult r = real_fn ? real_fn(phGraphExec, hGraph, instantiateParams) : CUDA_ERROR_NOT_SUPPORTED;
    if (r == CUDA_SUCCESS && phGraphExec && *phGraphExec && hGraph) {
        const uint64_t gh = reinterpret_cast<uint64_t>(hGraph);
        sync_graph_nodes_if_needed(gh, false);
        SandboxRuntime::instance().record_graph_instantiate(reinterpret_cast<uint64_t>(*phGraphExec), gh);
    }
    return r;
}
#endif

#ifdef cuGraphInstantiate
#undef cuGraphInstantiate
#endif
KG_HOOK_EXPORT CUresult cuGraphInstantiate_v2(CUgraphExec* phGraphExec,
                                              CUgraph hGraph,
                                              CUgraphNode* phErrorNode,
                                              char* logBuffer,
                                              size_t bufferSize) {
    using FnT = CUresult (*)(CUgraphExec*, CUgraph, CUgraphNode*, char*, size_t);
    static FnT real_fn = resolve_next<FnT>("cuGraphInstantiate_v2");
    if (!real_fn) real_fn = resolve_next<FnT>("cuGraphInstantiate");
    CUresult r = real_fn ? real_fn(phGraphExec, hGraph, phErrorNode, logBuffer, bufferSize)
                         : CUDA_ERROR_NOT_SUPPORTED;
    if (r == CUDA_SUCCESS && phGraphExec && *phGraphExec && hGraph) {
        const uint64_t gh = reinterpret_cast<uint64_t>(hGraph);
        sync_graph_nodes_if_needed(gh, false);
        SandboxRuntime::instance().record_graph_instantiate(reinterpret_cast<uint64_t>(*phGraphExec), gh);
    }
    return r;
}

KG_HOOK_EXPORT CUresult cuGraphInstantiate(CUgraphExec* phGraphExec,
                                           CUgraph hGraph,
                                           CUgraphNode* phErrorNode,
                                           char* logBuffer,
                                           size_t bufferSize) {
    using FnT = CUresult (*)(CUgraphExec*, CUgraph, CUgraphNode*, char*, size_t);
    static FnT real_fn = resolve_next<FnT>("cuGraphInstantiate");
    if (!real_fn) real_fn = resolve_next<FnT>("cuGraphInstantiate_v2");
    CUresult r = real_fn ? real_fn(phGraphExec, hGraph, phErrorNode, logBuffer, bufferSize)
                         : CUDA_ERROR_NOT_SUPPORTED;
    if (r == CUDA_SUCCESS && phGraphExec && *phGraphExec && hGraph) {
        const uint64_t gh = reinterpret_cast<uint64_t>(hGraph);
        sync_graph_nodes_if_needed(gh, false);
        SandboxRuntime::instance().record_graph_instantiate(reinterpret_cast<uint64_t>(*phGraphExec), gh);
    }
    return r;
}

#ifdef cuGraphExecUpdate
#undef cuGraphExecUpdate
#endif
#if defined(CUDA_VERSION) && CUDA_VERSION >= 12000
KG_HOOK_EXPORT CUresult cuGraphExecUpdate_v2(CUgraphExec hGraphExec,
                                             CUgraph hGraph,
                                             CUgraphExecUpdateResultInfo* resultInfo) {
    using FnT = CUresult (*)(CUgraphExec, CUgraph, CUgraphExecUpdateResultInfo*);
    static FnT real_fn = resolve_next<FnT>("cuGraphExecUpdate_v2");
    CUresult r = real_fn ? real_fn(hGraphExec, hGraph, resultInfo) : CUDA_ERROR_NOT_SUPPORTED;
    if (r == CUDA_SUCCESS && hGraphExec && hGraph &&
        (!resultInfo || resultInfo->result == CU_GRAPH_EXEC_UPDATE_SUCCESS)) {
        const uint64_t gh = reinterpret_cast<uint64_t>(hGraph);
        sync_graph_nodes_if_needed(gh, false);
        SandboxRuntime::instance().record_graph_instantiate(reinterpret_cast<uint64_t>(hGraphExec), gh);
    }
    return r;
}
#endif

KG_HOOK_EXPORT CUresult cuGraphExecUpdate(CUgraphExec hGraphExec,
                                          CUgraph hGraph,
                                          CUgraphNode* hErrorNode_out,
                                          CUgraphExecUpdateResult* updateResult_out) {
    using FnT = CUresult (*)(CUgraphExec, CUgraph, CUgraphNode*, CUgraphExecUpdateResult*);
    static FnT real_fn = resolve_next<FnT>("cuGraphExecUpdate");
    CUresult r = real_fn ? real_fn(hGraphExec, hGraph, hErrorNode_out, updateResult_out)
                         : CUDA_ERROR_NOT_SUPPORTED;
    if (r == CUDA_SUCCESS && hGraphExec && hGraph &&
        (!updateResult_out || *updateResult_out == CU_GRAPH_EXEC_UPDATE_SUCCESS)) {
        const uint64_t gh = reinterpret_cast<uint64_t>(hGraph);
        sync_graph_nodes_if_needed(gh, false);
        SandboxRuntime::instance().record_graph_instantiate(reinterpret_cast<uint64_t>(hGraphExec), gh);
    }
    return r;
}

KG_HOOK_EXPORT CUresult cuGraphLaunch(CUgraphExec hGraphExec, CUstream hStream) {
    using FnT = CUresult (*)(CUgraphExec, CUstream);
    static FnT real_fn = resolve_next<FnT>("cuGraphLaunch");
    return cu_graph_launch_impl(
        real_fn, hGraphExec, hStream,
        "Fail-Closed: CUDA Graph exec containing untrusted pre-session kernel blocked in cuGraphLaunch");
}

KG_HOOK_EXPORT CUresult cuGraphLaunch_ptsz(CUgraphExec hGraphExec, CUstream hStream) {
    using FnT = CUresult (*)(CUgraphExec, CUstream);
    static FnT real_fn = resolve_next<FnT>("cuGraphLaunch_ptsz");
    if (!real_fn) real_fn = resolve_next<FnT>("cuGraphLaunch");
    return cu_graph_launch_impl(
        real_fn, hGraphExec, hStream,
        "Fail-Closed: CUDA Graph exec containing untrusted pre-session kernel blocked in cuGraphLaunch_ptsz");
}

KG_HOOK_EXPORT CUresult cuGraphDestroy(CUgraph hGraph) {
    using FnT = CUresult (*)(CUgraph);
    static FnT real_fn = resolve_next<FnT>("cuGraphDestroy");
    CUresult r = real_fn ? real_fn(hGraph) : CUDA_ERROR_NOT_SUPPORTED;
    if (hGraph) {
        SandboxRuntime::instance().destroy_graph(reinterpret_cast<uint64_t>(hGraph));
    }
    return r;
}

KG_HOOK_EXPORT CUresult cuGraphExecDestroy(CUgraphExec hGraphExec) {
    using FnT = CUresult (*)(CUgraphExec);
    static FnT real_fn = resolve_next<FnT>("cuGraphExecDestroy");
    CUresult r = real_fn ? real_fn(hGraphExec) : CUDA_ERROR_NOT_SUPPORTED;
    if (hGraphExec) {
        SandboxRuntime::instance().destroy_graph_exec(reinterpret_cast<uint64_t>(hGraphExec));
    }
    return r;
}

// ============================================================================
// CUDA Runtime Graph / GraphExec / StreamCapture Interceptors
// ============================================================================
KG_HOOK_EXPORT int cudaStreamBeginCapture(void* stream, int mode) {
    using FnT = int (*)(void*, int);
    static FnT real_fn = resolve_next<FnT>("cudaStreamBeginCapture");
    int r = real_fn ? real_fn(stream, mode) : 1;
    if (r == 0) {
        auto& rt = SandboxRuntime::instance();
        const uint64_t cap_id = rt.driver().stream_capture_id(stream);
        if (cap_id != 0) rt.record_stream_capture_begin(cap_id);
    }
    return r;
}

KG_HOOK_EXPORT int cudaStreamBeginCapture_ptsz(void* stream, int mode) {
    using FnT = int (*)(void*, int);
    static FnT real_fn = resolve_next<FnT>("cudaStreamBeginCapture_ptsz");
    if (!real_fn) real_fn = resolve_next<FnT>("cudaStreamBeginCapture");
    int r = real_fn ? real_fn(stream, mode) : 1;
    if (r == 0) {
        auto& rt = SandboxRuntime::instance();
        const uint64_t cap_id = rt.driver().stream_capture_id(stream);
        if (cap_id != 0) rt.record_stream_capture_begin(cap_id);
    }
    return r;
}

KG_HOOK_EXPORT int cudaStreamBeginCaptureToGraph(void* stream,
                                                 void* graph,
                                                 const void* dependencies,
                                                 const void* dependencyData,
                                                 size_t numDependencies,
                                                 int mode) {
    using FnT = int (*)(void*, void*, const void*, const void*, size_t, int);
    static FnT real_fn = resolve_next<FnT>("cudaStreamBeginCaptureToGraph");
    int r = real_fn ? real_fn(stream, graph, dependencies, dependencyData, numDependencies, mode) : 1;
    if (r == 0) {
        auto& rt = SandboxRuntime::instance();
        const uint64_t cap_id = rt.driver().stream_capture_id(stream);
        if (cap_id != 0) rt.record_stream_capture_begin(cap_id);
    }
    return r;
}

KG_HOOK_EXPORT int cudaStreamBeginCaptureToGraph_ptsz(void* stream,
                                                      void* graph,
                                                      const void* dependencies,
                                                      const void* dependencyData,
                                                      size_t numDependencies,
                                                      int mode) {
    using FnT = int (*)(void*, void*, const void*, const void*, size_t, int);
    static FnT real_fn = resolve_next<FnT>("cudaStreamBeginCaptureToGraph_ptsz");
    if (!real_fn) real_fn = resolve_next<FnT>("cudaStreamBeginCaptureToGraph");
    int r = real_fn ? real_fn(stream, graph, dependencies, dependencyData, numDependencies, mode) : 1;
    if (r == 0) {
        auto& rt = SandboxRuntime::instance();
        const uint64_t cap_id = rt.driver().stream_capture_id(stream);
        if (cap_id != 0) rt.record_stream_capture_begin(cap_id);
    }
    return r;
}

KG_HOOK_EXPORT int cudaStreamEndCapture(void* stream, void** pGraph) {
    using FnT = int (*)(void*, void**);
    static FnT real_fn = resolve_next<FnT>("cudaStreamEndCapture");
    auto& rt = SandboxRuntime::instance();
    const uint64_t cap_id = rt.driver().stream_capture_id(stream);
    int r = real_fn ? real_fn(stream, pGraph) : 1;
    if (cap_id != 0) {
        const uint64_t gh = (r == 0 && pGraph && *pGraph) ? reinterpret_cast<uint64_t>(*pGraph) : 0ULL;
        rt.bind_stream_capture_to_graph(cap_id, gh);
    }
    return r;
}

KG_HOOK_EXPORT int cudaStreamEndCapture_ptsz(void* stream, void** pGraph) {
    using FnT = int (*)(void*, void**);
    static FnT real_fn = resolve_next<FnT>("cudaStreamEndCapture_ptsz");
    if (!real_fn) real_fn = resolve_next<FnT>("cudaStreamEndCapture");
    auto& rt = SandboxRuntime::instance();
    const uint64_t cap_id = rt.driver().stream_capture_id(stream);
    int r = real_fn ? real_fn(stream, pGraph) : 1;
    if (cap_id != 0) {
        const uint64_t gh = (r == 0 && pGraph && *pGraph) ? reinterpret_cast<uint64_t>(*pGraph) : 0ULL;
        rt.bind_stream_capture_to_graph(cap_id, gh);
    }
    return r;
}

KG_HOOK_EXPORT int cudaGraphInstantiate(void** pGraphExec, void* graph, unsigned long long flags) {
    using FnT = int (*)(void**, void*, unsigned long long);
    static FnT real_fn = resolve_next<FnT>("cudaGraphInstantiate");
    int r = real_fn ? real_fn(pGraphExec, graph, flags) : 1;
    if (r == 0 && pGraphExec && *pGraphExec && graph) {
        const uint64_t gh = reinterpret_cast<uint64_t>(graph);
        sync_graph_nodes_if_needed(gh, true);
        SandboxRuntime::instance().record_graph_instantiate(reinterpret_cast<uint64_t>(*pGraphExec), gh);
    }
    return r;
}

KG_HOOK_EXPORT int cudaGraphInstantiateWithFlags(void** pGraphExec, void* graph, unsigned long long flags) {
    using FnT = int (*)(void**, void*, unsigned long long);
    static FnT real_fn = resolve_next<FnT>("cudaGraphInstantiateWithFlags");
    int r = real_fn ? real_fn(pGraphExec, graph, flags) : 1;
    if (r == 0 && pGraphExec && *pGraphExec && graph) {
        const uint64_t gh = reinterpret_cast<uint64_t>(graph);
        sync_graph_nodes_if_needed(gh, true);
        SandboxRuntime::instance().record_graph_instantiate(reinterpret_cast<uint64_t>(*pGraphExec), gh);
    }
    return r;
}

KG_HOOK_EXPORT int cudaGraphInstantiateWithParams(void** pGraphExec, void* graph, void* instantiateParams) {
    using FnT = int (*)(void**, void*, void*);
    static FnT real_fn = resolve_next<FnT>("cudaGraphInstantiateWithParams");
    int r = real_fn ? real_fn(pGraphExec, graph, instantiateParams) : 1;
    if (r == 0 && pGraphExec && *pGraphExec && graph) {
        const uint64_t gh = reinterpret_cast<uint64_t>(graph);
        sync_graph_nodes_if_needed(gh, true);
        SandboxRuntime::instance().record_graph_instantiate(reinterpret_cast<uint64_t>(*pGraphExec), gh);
    }
    return r;
}

KG_HOOK_EXPORT int cudaGraphInstantiateWithParams_ptsz(void** pGraphExec, void* graph, void* instantiateParams) {
    using FnT = int (*)(void**, void*, void*);
    static FnT real_fn = resolve_next<FnT>("cudaGraphInstantiateWithParams_ptsz");
    if (!real_fn) real_fn = resolve_next<FnT>("cudaGraphInstantiateWithParams");
    int r = real_fn ? real_fn(pGraphExec, graph, instantiateParams) : 1;
    if (r == 0 && pGraphExec && *pGraphExec && graph) {
        const uint64_t gh = reinterpret_cast<uint64_t>(graph);
        sync_graph_nodes_if_needed(gh, true);
        SandboxRuntime::instance().record_graph_instantiate(reinterpret_cast<uint64_t>(*pGraphExec), gh);
    }
    return r;
}

KG_HOOK_EXPORT int cudaGraphExecUpdate(void* hGraphExec, void* hGraph, void* resultInfo) {
    using FnT = int (*)(void*, void*, void*);
    static FnT real_fn = resolve_next<FnT>("cudaGraphExecUpdate");
    int r = real_fn ? real_fn(hGraphExec, hGraph, resultInfo) : 1;
    bool update_ok = (r == 0 && hGraphExec && hGraph);
#if defined(CUDA_VERSION) && CUDA_VERSION >= 12000
    if (update_ok && resultInfo != nullptr) {
        const auto* info = reinterpret_cast<const cudaGraphExecUpdateResultInfo*>(resultInfo);
        update_ok = (info->result == cudaGraphExecUpdateSuccess);
    }
#endif
    if (update_ok) {
        const uint64_t gh = reinterpret_cast<uint64_t>(hGraph);
        sync_graph_nodes_if_needed(gh, true);
        SandboxRuntime::instance().record_graph_instantiate(reinterpret_cast<uint64_t>(hGraphExec), gh);
    }
    return r;
}

KG_HOOK_EXPORT int cudaGraphClone(void** pGraphClone, void* originalGraph) {
    using FnT = int (*)(void**, void*);
    static FnT real_fn = resolve_next<FnT>("cudaGraphClone");
    int r = real_fn ? real_fn(pGraphClone, originalGraph) : 1;
    if (r == 0 && pGraphClone && *pGraphClone && originalGraph) {
        const uint64_t src_h = reinterpret_cast<uint64_t>(originalGraph);
        sync_graph_nodes_if_needed(src_h, true);
        SandboxRuntime::instance().record_graph_clone(reinterpret_cast<uint64_t>(*pGraphClone), src_h);
    }
    return r;
}

KG_HOOK_EXPORT int cudaGraphNodeFindInClone(void** pNode, void* originalNode, void* clonedGraph) {
    using FnT = int (*)(void**, void*, void*);
    static FnT real_fn = resolve_next<FnT>("cudaGraphNodeFindInClone");
    int r = real_fn ? real_fn(pNode, originalNode, clonedGraph) : 1;
    if (r == 0 && pNode && *pNode && clonedGraph) {
        SandboxRuntime::instance().record_graph_clone_node_mapping(
            reinterpret_cast<uint64_t>(clonedGraph),
            reinterpret_cast<uint64_t>(originalNode),
            reinterpret_cast<uint64_t>(*pNode));
    }
    return r;
}

KG_HOOK_EXPORT int cudaGraphGetNodes(void* graph, void** nodes, size_t* numNodes) {
    using FnT = int (*)(void*, void**, size_t*);
    static FnT real_fn = resolve_next<FnT>("cudaGraphGetNodes");
    int r = real_fn ? real_fn(graph, nodes, numNodes) : 1;
    if (r == 0 && graph && nodes && numNodes) {
        auto& rt = SandboxRuntime::instance();
        const uint64_t gh = reinterpret_cast<uint64_t>(graph);
        for (size_t i = 0; i < *numNodes; ++i) {
            if (nodes[i]) rt.record_graph_node_owner(gh, reinterpret_cast<uint64_t>(nodes[i]));
        }
    }
    return r;
}

KG_HOOK_EXPORT int cudaGraphGetRootNodes(void* graph, void** pRootNodes, size_t* pNumRootNodes) {
    using FnT = int (*)(void*, void**, size_t*);
    static FnT real_fn = resolve_next<FnT>("cudaGraphGetRootNodes");
    int r = real_fn ? real_fn(graph, pRootNodes, pNumRootNodes) : 1;
    if (r == 0 && graph && pRootNodes && pNumRootNodes) {
        auto& rt = SandboxRuntime::instance();
        const uint64_t gh = reinterpret_cast<uint64_t>(graph);
        for (size_t i = 0; i < *pNumRootNodes; ++i) {
            if (pRootNodes[i]) rt.record_graph_node_owner(gh, reinterpret_cast<uint64_t>(pRootNodes[i]));
        }
    }
    return r;
}

KG_HOOK_EXPORT int cudaGraphChildGraphNodeGetGraph(void* node, void** pGraph) {
    using FnT = int (*)(void*, void**);
    static FnT real_fn = resolve_next<FnT>("cudaGraphChildGraphNodeGetGraph");
    int r = real_fn ? real_fn(node, pGraph) : 1;
    if (r == 0 && node && pGraph && *pGraph) {
        SandboxRuntime::instance().record_embedded_child_graph(
            reinterpret_cast<uint64_t>(node), reinterpret_cast<uint64_t>(*pGraph));
    }
    return r;
}

KG_HOOK_EXPORT int cudaGraphDestroyNode(void* node) {
    using FnT = int (*)(void*);
    static FnT real_fn = resolve_next<FnT>("cudaGraphDestroyNode");
    int r = real_fn ? real_fn(node) : 1;
    if (r == 0 && node) {
        SandboxRuntime::instance().destroy_graph_node(reinterpret_cast<uint64_t>(node));
    }
    return r;
}

KG_HOOK_EXPORT int cudaGraphAddChildGraphNode(void** pGraphNode,
                                              void* graph,
                                              void* const* pDependencies,
                                              size_t numDependencies,
                                              void* childGraph) {
    using FnT = int (*)(void**, void*, void* const*, size_t, void*);
    static FnT real_fn = resolve_next<FnT>("cudaGraphAddChildGraphNode");
    int r = real_fn ? real_fn(pGraphNode, graph, pDependencies, numDependencies, childGraph) : 1;
    if (r == 0 && graph && childGraph) {
        const uint64_t ch = reinterpret_cast<uint64_t>(childGraph);
        sync_graph_nodes_if_needed(ch, true);
        const uint64_t nh = (pGraphNode && *pGraphNode) ? reinterpret_cast<uint64_t>(*pGraphNode) : 0ULL;
        SandboxRuntime::instance().record_graph_child(reinterpret_cast<uint64_t>(graph), ch, nh);
    }
    return r;
}

KG_HOOK_EXPORT int cudaGraphExecChildGraphNodeSetParams(void* hGraphExec, void* node, void* childGraph) {
    using FnT = int (*)(void*, void*, void*);
    static FnT real_fn = resolve_next<FnT>("cudaGraphExecChildGraphNodeSetParams");
    int r = 1;
    {
        ScopedThreadCounter guard(t_in_cudart_graph_exec_child);
        r = real_fn ? real_fn(hGraphExec, node, childGraph) : 1;
    }
    if (r == 0 && hGraphExec && childGraph) {
        const uint64_t ch = reinterpret_cast<uint64_t>(childGraph);
        sync_graph_nodes_if_needed(ch, true);
        SandboxRuntime::instance().record_graph_exec_child(
            reinterpret_cast<uint64_t>(hGraphExec), ch, reinterpret_cast<uint64_t>(node));
    }
    return r;
}

KG_HOOK_EXPORT int cudaGraphAddMemcpyNode(void** pGraphNode,
                                          void* graph,
                                          void* const* pDependencies,
                                          size_t numDependencies,
                                          const struct cudaMemcpy3DParms* pCopyParams) {
    std::vector<TrackedGraphMemSpan> spans;
    if (!validate_cuda_memcpy3d(pCopyParams, &spans)) return 1;
    using FnT = int (*)(void**, void*, void* const*, size_t, const struct cudaMemcpy3DParms*);
    static FnT real_fn = resolve_next<FnT>("cudaGraphAddMemcpyNode");
    int r = real_fn ? real_fn(pGraphNode, graph, pDependencies, numDependencies, pCopyParams) : 1;
    if (r == 0 && graph) {
        const uint64_t nh = (pGraphNode && *pGraphNode) ? reinterpret_cast<uint64_t>(*pGraphNode) : 0ULL;
        SandboxRuntime::instance().record_graph_mem_node(reinterpret_cast<uint64_t>(graph), nh, spans);
    }
    return r;
}

KG_HOOK_EXPORT int cudaGraphMemcpyNodeSetParams(void* node, const struct cudaMemcpy3DParms* pNodeParams) {
    std::vector<TrackedGraphMemSpan> spans;
    if (!validate_cuda_memcpy3d(pNodeParams, &spans)) return 1;
    using FnT = int (*)(void*, const struct cudaMemcpy3DParms*);
    static FnT real_fn = resolve_next<FnT>("cudaGraphMemcpyNodeSetParams");
    int r = real_fn ? real_fn(node, pNodeParams) : 1;
    if (r == 0 && node) {
        SandboxRuntime::instance().update_graph_mem_node(reinterpret_cast<uint64_t>(node), spans);
    }
    return r;
}

KG_HOOK_EXPORT int cudaGraphExecMemcpyNodeSetParams(void* hGraphExec,
                                                    void* node,
                                                    const struct cudaMemcpy3DParms* pNodeParams) {
    std::vector<TrackedGraphMemSpan> spans;
    if (!validate_cuda_memcpy3d(pNodeParams, &spans)) return 1;
    using FnT = int (*)(void*, void*, const struct cudaMemcpy3DParms*);
    static FnT real_fn = resolve_next<FnT>("cudaGraphExecMemcpyNodeSetParams");
    int r = real_fn ? real_fn(hGraphExec, node, pNodeParams) : 1;
    if (r == 0 && hGraphExec) {
        SandboxRuntime::instance().update_graph_exec_mem_node(
            reinterpret_cast<uint64_t>(hGraphExec), reinterpret_cast<uint64_t>(node), spans);
    }
    return r;
}

KG_HOOK_EXPORT int cudaGraphAddMemcpyNode1D(void** pGraphNode,
                                            void* graph,
                                            void* const* pDependencies,
                                            size_t numDependencies,
                                            void* dst,
                                            const void* src,
                                            size_t count,
                                            int kind) {
    std::vector<TrackedGraphMemSpan> spans;
    if (!validate_cuda_memcpy_1d(dst, src, count, kind, &spans)) return 1;
    using FnT = int (*)(void**, void*, void* const*, size_t, void*, const void*, size_t, int);
    static FnT real_fn = resolve_next<FnT>("cudaGraphAddMemcpyNode1D");
    int r = real_fn ? real_fn(pGraphNode, graph, pDependencies, numDependencies, dst, src, count, kind) : 1;
    if (r == 0 && graph) {
        const uint64_t nh = (pGraphNode && *pGraphNode) ? reinterpret_cast<uint64_t>(*pGraphNode) : 0ULL;
        SandboxRuntime::instance().record_graph_mem_node(reinterpret_cast<uint64_t>(graph), nh, spans);
    }
    return r;
}

KG_HOOK_EXPORT int cudaGraphMemcpyNodeSetParams1D(void* node, void* dst, const void* src, size_t count, int kind) {
    std::vector<TrackedGraphMemSpan> spans;
    if (!validate_cuda_memcpy_1d(dst, src, count, kind, &spans)) return 1;
    using FnT = int (*)(void*, void*, const void*, size_t, int);
    static FnT real_fn = resolve_next<FnT>("cudaGraphMemcpyNodeSetParams1D");
    int r = real_fn ? real_fn(node, dst, src, count, kind) : 1;
    if (r == 0 && node) {
        SandboxRuntime::instance().update_graph_mem_node(reinterpret_cast<uint64_t>(node), spans);
    }
    return r;
}

KG_HOOK_EXPORT int cudaGraphExecMemcpyNodeSetParams1D(void* hGraphExec,
                                                      void* node,
                                                      void* dst,
                                                      const void* src,
                                                      size_t count,
                                                      int kind) {
    std::vector<TrackedGraphMemSpan> spans;
    if (!validate_cuda_memcpy_1d(dst, src, count, kind, &spans)) return 1;
    using FnT = int (*)(void*, void*, void*, const void*, size_t, int);
    static FnT real_fn = resolve_next<FnT>("cudaGraphExecMemcpyNodeSetParams1D");
    int r = real_fn ? real_fn(hGraphExec, node, dst, src, count, kind) : 1;
    if (r == 0 && hGraphExec) {
        SandboxRuntime::instance().update_graph_exec_mem_node(
            reinterpret_cast<uint64_t>(hGraphExec), reinterpret_cast<uint64_t>(node), spans);
    }
    return r;
}

KG_HOOK_EXPORT int cudaGraphAddMemcpyNodeToSymbol(void** pGraphNode,
                                                  void* graph,
                                                  void* const* pDependencies,
                                                  size_t numDependencies,
                                                  const void* symbol,
                                                  const void* src,
                                                  size_t count,
                                                  size_t offset,
                                                  int kind) {
    auto& rt = SandboxRuntime::instance();
    bool mark_untrusted_on_success = false;
    if (rt.is_enabled() && !is_trusted_system_cuda_caller(__builtin_return_address(0))) {
        if (rt.session_active()) {
            rt.record_session_fault(KG_FAULT_GLOBAL_WRITE_OOB, 0,
                                    "Fail-Closed: untrusted cudaGraphAddMemcpyNodeToSymbol blocked");
            return 1;
        }
        mark_untrusted_on_success = true;
    }
    using FnT = int (*)(void**, void*, void* const*, size_t, const void*, const void*, size_t, size_t, int);
    static FnT real_fn = resolve_next<FnT>("cudaGraphAddMemcpyNodeToSymbol");
    int r = real_fn ? real_fn(pGraphNode, graph, pDependencies, numDependencies, symbol, src, count, offset, kind) : 1;
    if (r == 0 && graph) {
        if (pGraphNode && *pGraphNode) {
            rt.record_graph_node_owner(reinterpret_cast<uint64_t>(graph), reinterpret_cast<uint64_t>(*pGraphNode));
        }
        if (mark_untrusted_on_success) rt.mark_graph_has_untrusted_node(reinterpret_cast<uint64_t>(graph));
    }
    return r;
}

KG_HOOK_EXPORT int cudaGraphAddMemcpyNodeFromSymbol(void** pGraphNode,
                                                    void* graph,
                                                    void* const* pDependencies,
                                                    size_t numDependencies,
                                                    void* dst,
                                                    const void* symbol,
                                                    size_t count,
                                                    size_t offset,
                                                    int kind) {
    auto& rt = SandboxRuntime::instance();
    bool mark_untrusted_on_success = false;
    if (rt.is_enabled() && !is_trusted_system_cuda_caller(__builtin_return_address(0))) {
        if (rt.session_active()) {
            rt.record_session_fault(KG_FAULT_GLOBAL_READ_OOB, 0,
                                    "Fail-Closed: untrusted cudaGraphAddMemcpyNodeFromSymbol blocked");
            return 1;
        }
        mark_untrusted_on_success = true;
    }
    using FnT = int (*)(void**, void*, void* const*, size_t, void*, const void*, size_t, size_t, int);
    static FnT real_fn = resolve_next<FnT>("cudaGraphAddMemcpyNodeFromSymbol");
    int r = real_fn ? real_fn(pGraphNode, graph, pDependencies, numDependencies, dst, symbol, count, offset, kind) : 1;
    if (r == 0 && graph) {
        if (pGraphNode && *pGraphNode) {
            rt.record_graph_node_owner(reinterpret_cast<uint64_t>(graph), reinterpret_cast<uint64_t>(*pGraphNode));
        }
        if (mark_untrusted_on_success) rt.mark_graph_has_untrusted_node(reinterpret_cast<uint64_t>(graph));
    }
    return r;
}

KG_HOOK_EXPORT int cudaGraphMemcpyNodeSetParamsToSymbol(void* node,
                                                        const void* symbol,
                                                        const void* src,
                                                        size_t count,
                                                        size_t offset,
                                                        int kind) {
    auto& rt = SandboxRuntime::instance();
    bool mark_untrusted_on_success = false;
    if (rt.is_enabled() && !is_trusted_system_cuda_caller(__builtin_return_address(0))) {
        if (rt.session_active()) {
            rt.record_session_fault(KG_FAULT_GLOBAL_WRITE_OOB, 0,
                                    "Fail-Closed: untrusted cudaGraphMemcpyNodeSetParamsToSymbol blocked");
            return 1;
        }
        mark_untrusted_on_success = true;
    }
    using FnT = int (*)(void*, const void*, const void*, size_t, size_t, int);
    static FnT real_fn = resolve_next<FnT>("cudaGraphMemcpyNodeSetParamsToSymbol");
    int r = real_fn ? real_fn(node, symbol, src, count, offset, kind) : 1;
    if (r == 0 && mark_untrusted_on_success && node) {
        rt.mark_graph_node_untrusted(reinterpret_cast<uint64_t>(node));
    }
    return r;
}

KG_HOOK_EXPORT int cudaGraphMemcpyNodeSetParamsFromSymbol(void* node,
                                                          void* dst,
                                                          const void* symbol,
                                                          size_t count,
                                                          size_t offset,
                                                          int kind) {
    auto& rt = SandboxRuntime::instance();
    bool mark_untrusted_on_success = false;
    if (rt.is_enabled() && !is_trusted_system_cuda_caller(__builtin_return_address(0))) {
        if (rt.session_active()) {
            rt.record_session_fault(KG_FAULT_GLOBAL_READ_OOB, 0,
                                    "Fail-Closed: untrusted cudaGraphMemcpyNodeSetParamsFromSymbol blocked");
            return 1;
        }
        mark_untrusted_on_success = true;
    }
    using FnT = int (*)(void*, void*, const void*, size_t, size_t, int);
    static FnT real_fn = resolve_next<FnT>("cudaGraphMemcpyNodeSetParamsFromSymbol");
    int r = real_fn ? real_fn(node, dst, symbol, count, offset, kind) : 1;
    if (r == 0 && mark_untrusted_on_success && node) {
        rt.mark_graph_node_untrusted(reinterpret_cast<uint64_t>(node));
    }
    return r;
}

KG_HOOK_EXPORT int cudaGraphExecMemcpyNodeSetParamsToSymbol(void* hGraphExec,
                                                            void* node,
                                                            const void* symbol,
                                                            const void* src,
                                                            size_t count,
                                                            size_t offset,
                                                            int kind) {
    auto& rt = SandboxRuntime::instance();
    bool mark_untrusted_on_success = false;
    if (rt.is_enabled() && !is_trusted_system_cuda_caller(__builtin_return_address(0))) {
        if (rt.session_active()) {
            rt.record_session_fault(KG_FAULT_GLOBAL_WRITE_OOB, 0,
                                    "Fail-Closed: untrusted cudaGraphExecMemcpyNodeSetParamsToSymbol blocked");
            return 1;
        }
        mark_untrusted_on_success = true;
    }
    using FnT = int (*)(void*, void*, const void*, const void*, size_t, size_t, int);
    static FnT real_fn = resolve_next<FnT>("cudaGraphExecMemcpyNodeSetParamsToSymbol");
    int r = real_fn ? real_fn(hGraphExec, node, symbol, src, count, offset, kind) : 1;
    if (r == 0 && mark_untrusted_on_success && hGraphExec) {
        rt.mark_graph_exec_has_untrusted_node(reinterpret_cast<uint64_t>(hGraphExec));
    }
    return r;
}

KG_HOOK_EXPORT int cudaGraphExecMemcpyNodeSetParamsFromSymbol(void* hGraphExec,
                                                              void* node,
                                                              void* dst,
                                                              const void* symbol,
                                                              size_t count,
                                                              size_t offset,
                                                              int kind) {
    auto& rt = SandboxRuntime::instance();
    bool mark_untrusted_on_success = false;
    if (rt.is_enabled() && !is_trusted_system_cuda_caller(__builtin_return_address(0))) {
        if (rt.session_active()) {
            rt.record_session_fault(KG_FAULT_GLOBAL_READ_OOB, 0,
                                    "Fail-Closed: untrusted cudaGraphExecMemcpyNodeSetParamsFromSymbol blocked");
            return 1;
        }
        mark_untrusted_on_success = true;
    }
    using FnT = int (*)(void*, void*, void*, const void*, size_t, size_t, int);
    static FnT real_fn = resolve_next<FnT>("cudaGraphExecMemcpyNodeSetParamsFromSymbol");
    int r = real_fn ? real_fn(hGraphExec, node, dst, symbol, count, offset, kind) : 1;
    if (r == 0 && mark_untrusted_on_success && hGraphExec) {
        rt.mark_graph_exec_has_untrusted_node(reinterpret_cast<uint64_t>(hGraphExec));
    }
    return r;
}

KG_HOOK_EXPORT int cudaGraphAddMemsetNode(void** pGraphNode,
                                          void* graph,
                                          void* const* pDependencies,
                                          size_t numDependencies,
                                          const struct cudaMemsetParams* pMemsetParams) {
    std::vector<TrackedGraphMemSpan> spans;
    if (!validate_cuda_memset_node_params(pMemsetParams, &spans)) return 1;
    using FnT = int (*)(void**, void*, void* const*, size_t, const struct cudaMemsetParams*);
    static FnT real_fn = resolve_next<FnT>("cudaGraphAddMemsetNode");
    int r = real_fn ? real_fn(pGraphNode, graph, pDependencies, numDependencies, pMemsetParams) : 1;
    if (r == 0 && graph) {
        const uint64_t nh = (pGraphNode && *pGraphNode) ? reinterpret_cast<uint64_t>(*pGraphNode) : 0ULL;
        SandboxRuntime::instance().record_graph_mem_node(reinterpret_cast<uint64_t>(graph), nh, spans);
    }
    return r;
}

KG_HOOK_EXPORT int cudaGraphMemsetNodeSetParams(void* node, const struct cudaMemsetParams* pNodeParams) {
    std::vector<TrackedGraphMemSpan> spans;
    if (!validate_cuda_memset_node_params(pNodeParams, &spans)) return 1;
    using FnT = int (*)(void*, const struct cudaMemsetParams*);
    static FnT real_fn = resolve_next<FnT>("cudaGraphMemsetNodeSetParams");
    int r = real_fn ? real_fn(node, pNodeParams) : 1;
    if (r == 0 && node) {
        SandboxRuntime::instance().update_graph_mem_node(reinterpret_cast<uint64_t>(node), spans);
    }
    return r;
}

KG_HOOK_EXPORT int cudaGraphExecMemsetNodeSetParams(void* hGraphExec,
                                                    void* node,
                                                    const struct cudaMemsetParams* pNodeParams) {
    std::vector<TrackedGraphMemSpan> spans;
    if (!validate_cuda_memset_node_params(pNodeParams, &spans)) return 1;
    using FnT = int (*)(void*, void*, const struct cudaMemsetParams*);
    static FnT real_fn = resolve_next<FnT>("cudaGraphExecMemsetNodeSetParams");
    int r = real_fn ? real_fn(hGraphExec, node, pNodeParams) : 1;
    if (r == 0 && hGraphExec) {
        SandboxRuntime::instance().update_graph_exec_mem_node(
            reinterpret_cast<uint64_t>(hGraphExec), reinterpret_cast<uint64_t>(node), spans);
    }
    return r;
}

KG_HOOK_EXPORT int cudaGraphAddKernelNode(void** pGraphNode,
                                          void* graph,
                                          void* const* pDependencies,
                                          size_t numDependencies,
                                          const void* pNodeParams) {
    auto& rt = SandboxRuntime::instance();
    bool mark_untrusted_on_success = false;
    if (rt.is_enabled()) {
        const void* func_ptr = pNodeParams ? *reinterpret_cast<const void* const*>(pNodeParams) : nullptr;
        if (rt.is_tracked_cudart_func(func_ptr) || !is_trusted_system_cuda_caller(__builtin_return_address(0))) {
            if (rt.session_active()) {
                rt.record_session_fault(KG_FAULT_UNSAFE_PTX, 0,
                                        "Fail-Closed: explicit cudaGraphAddKernelNode blocked during active sandbox session");
                return 1;
            }
            mark_untrusted_on_success = true;
        }
    }
    using FnT = int (*)(void**, void*, void* const*, size_t, const void*);
    static FnT real_fn = resolve_next<FnT>("cudaGraphAddKernelNode");
    int r = real_fn ? real_fn(pGraphNode, graph, pDependencies, numDependencies, pNodeParams) : 1;
    if (r == 0 && graph) {
        if (pGraphNode && *pGraphNode) {
            rt.record_graph_node_owner(reinterpret_cast<uint64_t>(graph), reinterpret_cast<uint64_t>(*pGraphNode));
        }
        if (mark_untrusted_on_success) {
            rt.mark_graph_has_untrusted_node(reinterpret_cast<uint64_t>(graph));
        }
    }
    return r;
}

KG_HOOK_EXPORT int cudaGraphKernelNodeSetParams(void* node, const void* pNodeParams) {
    auto& rt = SandboxRuntime::instance();
    bool mark_untrusted_on_success = false;
    if (rt.is_enabled()) {
        const void* func_ptr = pNodeParams ? *reinterpret_cast<const void* const*>(pNodeParams) : nullptr;
        if (rt.is_tracked_cudart_func(func_ptr) || !is_trusted_system_cuda_caller(__builtin_return_address(0))) {
            if (rt.session_active()) {
                rt.record_session_fault(KG_FAULT_UNSAFE_PTX, 0,
                                        "Fail-Closed: explicit cudaGraphKernelNodeSetParams blocked during active sandbox session");
                return 1;
            }
            mark_untrusted_on_success = true;
        }
    }
    using FnT = int (*)(void*, const void*);
    static FnT real_fn = resolve_next<FnT>("cudaGraphKernelNodeSetParams");
    int r = real_fn ? real_fn(node, pNodeParams) : 1;
    if (r == 0 && mark_untrusted_on_success && node) {
        rt.mark_graph_node_untrusted(reinterpret_cast<uint64_t>(node));
    }
    return r;
}

KG_HOOK_EXPORT int cudaGraphExecKernelNodeSetParams(void* hGraphExec, void* node, const void* pNodeParams) {
    auto& rt = SandboxRuntime::instance();
    bool mark_untrusted_on_success = false;
    if (rt.is_enabled()) {
        const void* func_ptr = pNodeParams ? *reinterpret_cast<const void* const*>(pNodeParams) : nullptr;
        if (rt.is_tracked_cudart_func(func_ptr) || !is_trusted_system_cuda_caller(__builtin_return_address(0))) {
            if (rt.session_active()) {
                rt.record_session_fault(KG_FAULT_UNSAFE_PTX, 0,
                                        "Fail-Closed: explicit cudaGraphExecKernelNodeSetParams blocked during active sandbox session");
                return 1;
            }
            mark_untrusted_on_success = true;
        }
    }
    using FnT = int (*)(void*, void*, const void*);
    static FnT real_fn = resolve_next<FnT>("cudaGraphExecKernelNodeSetParams");
    int r = real_fn ? real_fn(hGraphExec, node, pNodeParams) : 1;
    if (r == 0 && mark_untrusted_on_success && hGraphExec) {
        rt.mark_graph_exec_has_untrusted_node(reinterpret_cast<uint64_t>(hGraphExec));
    }
    return r;
}

#if defined(CUDA_VERSION) && CUDA_VERSION >= 12020
#if CUDA_VERSION >= 13000
KG_HOOK_EXPORT int cudaGraphAddNode(void** pGraphNode,
                                    void* graph,
                                    void* const* pDependencies,
                                    const void* dependencyData,
                                    size_t numDependencies,
                                    struct cudaGraphNodeParams* nodeParams) {
    bool mark_untrusted = false;
    std::vector<TrackedGraphMemSpan> mem_spans;
    int vrc = validate_cuda_graph_node_params(nodeParams, __builtin_return_address(0), mark_untrusted, mem_spans);
    if (vrc != 0) return vrc;
    using FnT = int (*)(void**, void*, void* const*, const void*, size_t, struct cudaGraphNodeParams*);
    static FnT real_fn = resolve_next<FnT>("cudaGraphAddNode");
    int r = real_fn ? real_fn(pGraphNode, graph, pDependencies, dependencyData, numDependencies, nodeParams) : 1;
    if (r == 0 && graph && nodeParams) {
        auto& rt = SandboxRuntime::instance();
        const uint64_t gh = reinterpret_cast<uint64_t>(graph);
        const uint64_t nh = (pGraphNode && *pGraphNode) ? reinterpret_cast<uint64_t>(*pGraphNode) : 0ULL;
        if (nh != 0) rt.record_graph_node_owner(gh, nh);
        if (mark_untrusted) rt.mark_graph_has_untrusted_node(gh);
        if (nodeParams->type == cudaGraphNodeTypeMemcpy || nodeParams->type == cudaGraphNodeTypeMemset) {
            rt.record_graph_mem_node(gh, nh, mem_spans);
        }
        if (nodeParams->type == cudaGraphNodeTypeGraph && nodeParams->graph.graph) {
            const uint64_t ch = reinterpret_cast<uint64_t>(nodeParams->graph.graph);
            sync_graph_nodes_if_needed(ch, true);
            rt.record_graph_child(gh, ch, nh);
        }
    }
    return r;
}
#else
#if CUDA_VERSION >= 12030
KG_HOOK_EXPORT int cudaGraphAddNode_v2(void** pGraphNode,
                                       void* graph,
                                       void* const* pDependencies,
                                       const void* dependencyData,
                                       size_t numDependencies,
                                       struct cudaGraphNodeParams* nodeParams) {
    bool mark_untrusted = false;
    std::vector<TrackedGraphMemSpan> mem_spans;
    int vrc = validate_cuda_graph_node_params(nodeParams, __builtin_return_address(0), mark_untrusted, mem_spans);
    if (vrc != 0) return vrc;
    using FnT = int (*)(void**, void*, void* const*, const void*, size_t, struct cudaGraphNodeParams*);
    static FnT real_fn = resolve_next<FnT>("cudaGraphAddNode_v2");
    int r = real_fn ? real_fn(pGraphNode, graph, pDependencies, dependencyData, numDependencies, nodeParams) : 1;
    if (r == 0 && graph && nodeParams) {
        auto& rt = SandboxRuntime::instance();
        const uint64_t gh = reinterpret_cast<uint64_t>(graph);
        const uint64_t nh = (pGraphNode && *pGraphNode) ? reinterpret_cast<uint64_t>(*pGraphNode) : 0ULL;
        if (nh != 0) rt.record_graph_node_owner(gh, nh);
        if (mark_untrusted) rt.mark_graph_has_untrusted_node(gh);
        if (nodeParams->type == cudaGraphNodeTypeMemcpy || nodeParams->type == cudaGraphNodeTypeMemset) {
            rt.record_graph_mem_node(gh, nh, mem_spans);
        }
        if (nodeParams->type == cudaGraphNodeTypeGraph && nodeParams->graph.graph) {
            const uint64_t ch = reinterpret_cast<uint64_t>(nodeParams->graph.graph);
            sync_graph_nodes_if_needed(ch, true);
            rt.record_graph_child(gh, ch, nh);
        }
    }
    return r;
}
#endif

KG_HOOK_EXPORT int cudaGraphAddNode(void** pGraphNode,
                                    void* graph,
                                    void* const* pDependencies,
                                    size_t numDependencies,
                                    struct cudaGraphNodeParams* nodeParams) {
    bool mark_untrusted = false;
    std::vector<TrackedGraphMemSpan> mem_spans;
    int vrc = validate_cuda_graph_node_params(nodeParams, __builtin_return_address(0), mark_untrusted, mem_spans);
    if (vrc != 0) return vrc;
    using FnT = int (*)(void**, void*, void* const*, size_t, struct cudaGraphNodeParams*);
    static FnT real_fn = resolve_next<FnT>("cudaGraphAddNode");
    int r = real_fn ? real_fn(pGraphNode, graph, pDependencies, numDependencies, nodeParams) : 1;
    if (r == 0 && graph && nodeParams) {
        auto& rt = SandboxRuntime::instance();
        const uint64_t gh = reinterpret_cast<uint64_t>(graph);
        const uint64_t nh = (pGraphNode && *pGraphNode) ? reinterpret_cast<uint64_t>(*pGraphNode) : 0ULL;
        if (nh != 0) rt.record_graph_node_owner(gh, nh);
        if (mark_untrusted) rt.mark_graph_has_untrusted_node(gh);
        if (nodeParams->type == cudaGraphNodeTypeMemcpy || nodeParams->type == cudaGraphNodeTypeMemset) {
            rt.record_graph_mem_node(gh, nh, mem_spans);
        }
        if (nodeParams->type == cudaGraphNodeTypeGraph && nodeParams->graph.graph) {
            const uint64_t ch = reinterpret_cast<uint64_t>(nodeParams->graph.graph);
            sync_graph_nodes_if_needed(ch, true);
            rt.record_graph_child(gh, ch, nh);
        }
    }
    return r;
}
#endif

KG_HOOK_EXPORT int cudaGraphNodeSetParams(void* node, struct cudaGraphNodeParams* nodeParams) {
    bool mark_untrusted = false;
    std::vector<TrackedGraphMemSpan> mem_spans;
    int vrc = validate_cuda_graph_node_params(nodeParams, __builtin_return_address(0), mark_untrusted, mem_spans);
    if (vrc != 0) return vrc;
    using FnT = int (*)(void*, struct cudaGraphNodeParams*);
    static FnT real_fn = resolve_next<FnT>("cudaGraphNodeSetParams");
    int r = real_fn ? real_fn(node, nodeParams) : 1;
    if (r == 0 && node && nodeParams) {
        auto& rt = SandboxRuntime::instance();
        const uint64_t nh = reinterpret_cast<uint64_t>(node);
        if (mark_untrusted) rt.mark_graph_node_untrusted(nh);
        if (nodeParams->type == cudaGraphNodeTypeMemcpy || nodeParams->type == cudaGraphNodeTypeMemset) {
            rt.update_graph_mem_node(nh, mem_spans);
        }
        if (nodeParams->type == cudaGraphNodeTypeGraph && nodeParams->graph.graph) {
            const uint64_t ch = reinterpret_cast<uint64_t>(nodeParams->graph.graph);
            sync_graph_nodes_if_needed(ch, true);
            rt.record_graph_node_child(nh, ch);
        }
    }
    return r;
}

KG_HOOK_EXPORT int cudaGraphExecNodeSetParams(void* graphExec, void* node, struct cudaGraphNodeParams* nodeParams) {
    bool mark_untrusted = false;
    std::vector<TrackedGraphMemSpan> mem_spans;
    int vrc = validate_cuda_graph_node_params(nodeParams, __builtin_return_address(0), mark_untrusted, mem_spans);
    if (vrc != 0) return vrc;
    using FnT = int (*)(void*, void*, struct cudaGraphNodeParams*);
    static FnT real_fn = resolve_next<FnT>("cudaGraphExecNodeSetParams");
    int r = 1;
    {
        ScopedThreadCounter guard(t_in_cudart_graph_exec_child);
        r = real_fn ? real_fn(graphExec, node, nodeParams) : 1;
    }
    if (r == 0 && graphExec && nodeParams) {
        auto& rt = SandboxRuntime::instance();
        const uint64_t eh = reinterpret_cast<uint64_t>(graphExec);
        const uint64_t nh = reinterpret_cast<uint64_t>(node);
        if (mark_untrusted) rt.mark_graph_exec_has_untrusted_node(eh);
        if (nodeParams->type == cudaGraphNodeTypeMemcpy || nodeParams->type == cudaGraphNodeTypeMemset) {
            rt.update_graph_exec_mem_node(eh, nh, mem_spans);
        }
        if (nodeParams->type == cudaGraphNodeTypeGraph && nodeParams->graph.graph) {
            const uint64_t ch = reinterpret_cast<uint64_t>(nodeParams->graph.graph);
            sync_graph_nodes_if_needed(ch, true);
            rt.record_graph_exec_child(eh, ch, nh);
        }
    }
    return r;
}
#endif

KG_HOOK_EXPORT int cudaGraphLaunch(void* graphExec, void* stream) {
    using FnT = int (*)(void*, void*);
    static FnT real_fn = resolve_next<FnT>("cudaGraphLaunch");
    return cuda_graph_launch_impl(
        real_fn, graphExec, stream,
        "Fail-Closed: CUDA Graph exec containing untrusted pre-session kernel blocked in cudaGraphLaunch");
}

KG_HOOK_EXPORT int cudaGraphLaunch_ptsz(void* graphExec, void* stream) {
    using FnT = int (*)(void*, void*);
    static FnT real_fn = resolve_next<FnT>("cudaGraphLaunch_ptsz");
    if (!real_fn) real_fn = resolve_next<FnT>("cudaGraphLaunch");
    return cuda_graph_launch_impl(
        real_fn, graphExec, stream,
        "Fail-Closed: CUDA Graph exec containing untrusted pre-session kernel blocked in cudaGraphLaunch_ptsz");
}

KG_HOOK_EXPORT int cudaGraphDestroy(void* graph) {
    using FnT = int (*)(void*);
    static FnT real_fn = resolve_next<FnT>("cudaGraphDestroy");
    int r = real_fn ? real_fn(graph) : 1;
    if (graph) {
        SandboxRuntime::instance().destroy_graph(reinterpret_cast<uint64_t>(graph));
    }
    return r;
}

KG_HOOK_EXPORT int cudaGraphExecDestroy(void* graphExec) {
    using FnT = int (*)(void*);
    static FnT real_fn = resolve_next<FnT>("cudaGraphExecDestroy");
    int r = real_fn ? real_fn(graphExec) : 1;
    if (graphExec) {
        SandboxRuntime::instance().destroy_graph_exec(reinterpret_cast<uint64_t>(graphExec));
    }
    return r;
}

} // extern "C"
