#include "hook_internal.hpp"

#include <string_view>
#include <unordered_map>

// Undefine <cuda.h> macro aliases where we explicitly reference both v1 and _v2 ELF symbols
#ifdef cuGetProcAddress
#undef cuGetProcAddress
#endif
#ifdef cuGraphAddKernelNode
#undef cuGraphAddKernelNode
#endif
#ifdef cuGraphKernelNodeSetParams
#undef cuGraphKernelNodeSetParams
#endif
#ifdef cuGraphExecKernelNodeSetParams
#undef cuGraphExecKernelNodeSetParams
#endif
#ifdef cuGraphAddNode
#undef cuGraphAddNode
#endif
#ifdef cuGraphExecUpdate
#undef cuGraphExecUpdate
#endif
#ifdef cuGraphInstantiate
#undef cuGraphInstantiate
#endif
#ifdef cuStreamBeginCapture
#undef cuStreamBeginCapture
#endif
#ifdef cuStreamBeginCaptureToGraph
#undef cuStreamBeginCaptureToGraph
#endif
#ifdef cuStreamWriteValue32
#undef cuStreamWriteValue32
#endif
#ifdef cuStreamWriteValue64
#undef cuStreamWriteValue64
#endif
#ifdef cuStreamBatchMemOp
#undef cuStreamBatchMemOp
#endif
#ifdef cuMemcpyBatchAsync
#undef cuMemcpyBatchAsync
#endif
#ifdef cuMemcpy3DBatchAsync
#undef cuMemcpy3DBatchAsync
#endif
#ifdef cuMemcpy2DUnaligned
#undef cuMemcpy2DUnaligned
#endif
#ifdef cuIpcOpenMemHandle
#undef cuIpcOpenMemHandle
#endif
#ifdef cuMemcpyDtoA
#undef cuMemcpyDtoA
#endif
#ifdef cuMemcpyAtoD
#undef cuMemcpyAtoD
#endif
#ifdef cuMemcpyHtoA
#undef cuMemcpyHtoA
#endif
#ifdef cuMemcpyHtoAAsync
#undef cuMemcpyHtoAAsync
#endif
#ifdef cuMemcpyAtoH
#undef cuMemcpyAtoH
#endif
#ifdef cuMemcpyAtoHAsync
#undef cuMemcpyAtoHAsync
#endif
#ifdef cuMemcpyAtoA
#undef cuMemcpyAtoA
#endif

// Forward declarations for interposed Driver API ELF symbols not declared in <cuda.h>
// when CUDA_API_PER_THREAD_DEFAULT_STREAM is disabled (plus v1 compatibility symbols).
extern "C" {

CUresult cuLaunchKernel_ptsz(CUfunction, unsigned int, unsigned int, unsigned int,
                             unsigned int, unsigned int, unsigned int, unsigned int,
                             CUstream, void**, void**);
CUresult cuLaunchCooperativeKernel_ptsz(CUfunction, unsigned int, unsigned int, unsigned int,
                                        unsigned int, unsigned int, unsigned int, unsigned int,
                                        CUstream, void**);
#if defined(CUDA_VERSION) && CUDA_VERSION >= 11080
CUresult cuLaunchKernelEx_ptsz(const CUlaunchConfig*, CUfunction, void**, void**);
#endif
#if defined(CUDA_VERSION) && CUDA_VERSION >= 11070
CUresult cuMemMapArrayAsync_ptsz(CUarrayMapInfo*, unsigned int, CUstream);
#endif

CUresult cuIpcOpenMemHandle(CUdeviceptr*, CUipcMemHandle, unsigned int);
CUresult cuMemcpyDtoA(CUarray, size_t, CUdeviceptr, size_t);
CUresult cuMemcpyDtoA_v2_ptds(CUarray, size_t, CUdeviceptr, size_t);
CUresult cuMemcpyAtoD(CUdeviceptr, CUarray, size_t, size_t);
CUresult cuMemcpyAtoD_v2_ptds(CUdeviceptr, CUarray, size_t, size_t);
CUresult cuMemcpyHtoA(CUarray, size_t, const void*, size_t);
CUresult cuMemcpyHtoA_v2_ptds(CUarray, size_t, const void*, size_t);
CUresult cuMemcpyHtoAAsync(CUarray, size_t, const void*, size_t, CUstream);
CUresult cuMemcpyHtoAAsync_v2_ptsz(CUarray, size_t, const void*, size_t, CUstream);
CUresult cuMemcpyAtoH(void*, CUarray, size_t, size_t);
CUresult cuMemcpyAtoH_v2_ptds(void*, CUarray, size_t, size_t);
CUresult cuMemcpyAtoHAsync(void*, CUarray, size_t, size_t, CUstream);
CUresult cuMemcpyAtoHAsync_v2_ptsz(void*, CUarray, size_t, size_t, CUstream);
CUresult cuMemcpyAtoA(CUarray, size_t, CUarray, size_t, size_t);
CUresult cuMemcpyAtoA_v2_ptds(CUarray, size_t, CUarray, size_t, size_t);

CUresult cuGraphAddKernelNode(CUgraphNode*, CUgraph, const CUgraphNode*, size_t, const CUDA_KERNEL_NODE_PARAMS_v1*);
CUresult cuGraphKernelNodeSetParams(CUgraphNode, const CUDA_KERNEL_NODE_PARAMS_v1*);
CUresult cuGraphExecKernelNodeSetParams(CUgraphExec, CUgraphNode, const CUDA_KERNEL_NODE_PARAMS_v1*);
CUresult cuGraphInstantiate(CUgraphExec*, CUgraph, CUgraphNode*, char*, size_t);
CUresult cuGraphInstantiate_v2(CUgraphExec*, CUgraph, CUgraphNode*, char*, size_t);
#if defined(CUDA_VERSION) && CUDA_VERSION >= 12000
CUresult cuGraphInstantiateWithParams_ptsz(CUgraphExec*, CUgraph, CUDA_GRAPH_INSTANTIATE_PARAMS*);
#endif
CUresult cuGraphExecUpdate(CUgraphExec, CUgraph, CUgraphNode*, CUgraphExecUpdateResult*);
#if defined(CUDA_VERSION) && CUDA_VERSION >= 12020
CUresult cuGraphAddNode(CUgraphNode*, CUgraph, const CUgraphNode*, size_t, CUgraphNodeParams*);
#endif

CUresult cuStreamBeginCapture(CUstream);
CUresult cuStreamBeginCapture_ptsz(CUstream);
CUresult cuStreamBeginCapture_v2_ptsz(CUstream, CUstreamCaptureMode);
#if defined(CUDA_VERSION) && CUDA_VERSION >= 12030
CUresult cuStreamBeginCaptureToGraph_ptsz(CUstream, CUgraph, const CUgraphNode*, const CUgraphEdgeData*, size_t, CUstreamCaptureMode);
#endif
CUresult cuStreamEndCapture_ptsz(CUstream, CUgraph*);
CUresult cuGraphLaunch_ptsz(CUgraphExec, CUstream);

CUresult cuStreamWriteValue32(CUstream, CUdeviceptr, cuuint32_t, unsigned int);
CUresult cuStreamWriteValue32_ptsz(CUstream, CUdeviceptr, cuuint32_t, unsigned int);
CUresult cuStreamWriteValue32_v2_ptsz(CUstream, CUdeviceptr, cuuint32_t, unsigned int);
CUresult cuStreamWriteValue64(CUstream, CUdeviceptr, cuuint64_t, unsigned int);
CUresult cuStreamWriteValue64_ptsz(CUstream, CUdeviceptr, cuuint64_t, unsigned int);
CUresult cuStreamWriteValue64_v2_ptsz(CUstream, CUdeviceptr, cuuint64_t, unsigned int);
CUresult cuStreamBatchMemOp(CUstream, unsigned int, CUstreamBatchMemOpParams*, unsigned int);
CUresult cuStreamBatchMemOp_ptsz(CUstream, unsigned int, CUstreamBatchMemOpParams*, unsigned int);
CUresult cuStreamBatchMemOp_v2_ptsz(CUstream, unsigned int, CUstreamBatchMemOpParams*, unsigned int);

CUresult cuMemcpyPeer_ptds(CUdeviceptr, CUcontext, CUdeviceptr, CUcontext, size_t);
CUresult cuMemcpyPeerAsync_ptsz(CUdeviceptr, CUcontext, CUdeviceptr, CUcontext, size_t, CUstream);
CUresult cuMemcpy3DPeer_ptds(const CUDA_MEMCPY3D_PEER*);
CUresult cuMemcpy3DPeerAsync_ptsz(const CUDA_MEMCPY3D_PEER*, CUstream);
CUresult cuMemcpy_ptds(CUdeviceptr, CUdeviceptr, size_t);
CUresult cuMemcpyAsync_ptsz(CUdeviceptr, CUdeviceptr, size_t, CUstream);

CUresult cuMemcpyHtoD_v2_ptds(CUdeviceptr, const void*, size_t);
CUresult cuMemcpyHtoDAsync_v2_ptsz(CUdeviceptr, const void*, size_t, CUstream);
CUresult cuMemcpyDtoH_v2_ptds(void*, CUdeviceptr, size_t);
CUresult cuMemcpyDtoHAsync_v2_ptsz(void*, CUdeviceptr, size_t, CUstream);
CUresult cuMemcpyDtoD_v2_ptds(CUdeviceptr, CUdeviceptr, size_t);
CUresult cuMemcpyDtoDAsync_v2_ptsz(CUdeviceptr, CUdeviceptr, size_t, CUstream);
CUresult cuMemcpy2D_v2_ptds(const CUDA_MEMCPY2D*);
CUresult cuMemcpy2DAsync_v2_ptsz(const CUDA_MEMCPY2D*, CUstream);
CUresult cuMemcpy2DUnaligned_v2_ptds(const CUDA_MEMCPY2D*);
CUresult cuMemcpy3D_v2_ptds(const CUDA_MEMCPY3D*);
CUresult cuMemcpy3DAsync_v2_ptsz(const CUDA_MEMCPY3D*, CUstream);

CUresult cuMemsetD8_v2_ptds(CUdeviceptr, unsigned char, size_t);
CUresult cuMemsetD8Async_ptsz(CUdeviceptr, unsigned char, size_t, CUstream);
CUresult cuMemsetD16_v2_ptds(CUdeviceptr, unsigned short, size_t);
CUresult cuMemsetD16Async_ptsz(CUdeviceptr, unsigned short, size_t, CUstream);
CUresult cuMemsetD32_v2_ptds(CUdeviceptr, unsigned int, size_t);
CUresult cuMemsetD32Async_ptsz(CUdeviceptr, unsigned int, size_t, CUstream);
CUresult cuMemsetD2D8_v2_ptds(CUdeviceptr, size_t, unsigned char, size_t, size_t);
CUresult cuMemsetD2D8Async_ptsz(CUdeviceptr, size_t, unsigned char, size_t, size_t, CUstream);
CUresult cuMemsetD2D16_v2_ptds(CUdeviceptr, size_t, unsigned short, size_t, size_t);
CUresult cuMemsetD2D16Async_ptsz(CUdeviceptr, size_t, unsigned short, size_t, size_t, CUstream);
CUresult cuMemsetD2D32_v2_ptds(CUdeviceptr, size_t, unsigned int, size_t, size_t);
CUresult cuMemsetD2D32Async_ptsz(CUdeviceptr, size_t, unsigned int, size_t, size_t, CUstream);

#if defined(CUDA_VERSION) && CUDA_VERSION >= 12080
CUresult cuMemcpyBatchAsync(CUdeviceptr*, CUdeviceptr*, size_t*, size_t,
                            CUmemcpyAttributes*, size_t*, size_t, size_t*, CUstream);
CUresult cuMemcpyBatchAsync_ptsz(CUdeviceptr*, CUdeviceptr*, size_t*, size_t,
                                 CUmemcpyAttributes*, size_t*, size_t, size_t*, CUstream);
CUresult cuMemcpy3DBatchAsync(size_t, CUDA_MEMCPY3D_BATCH_OP*, size_t*, unsigned long long, CUstream);
CUresult cuMemcpy3DBatchAsync_ptsz(size_t, CUDA_MEMCPY3D_BATCH_OP*, size_t*, unsigned long long, CUstream);
#if CUDA_VERSION >= 13000
CUresult cuMemcpyBatchAsync_v2_ptsz(CUdeviceptr*, CUdeviceptr*, size_t*, size_t,
                                    CUmemcpyAttributes*, size_t*, size_t, CUstream);
CUresult cuMemcpy3DBatchAsync_v2_ptsz(size_t, CUDA_MEMCPY3D_BATCH_OP*, unsigned long long, CUstream);
#endif
#endif

// ============================================================================
// Dynamic Symbol Lookup Interceptors (Closes cuGetProcAddress / cudaGetDriverEntryPoint bypass)
// ============================================================================
#if defined(CUDA_VERSION) && CUDA_VERSION >= 12000
KG_HOOK_EXPORT CUresult cuGetProcAddress_v2(const char* symbol,
                                            void** pfn,
                                            int cudaVersion,
                                            cuuint64_t flags,
                                            CUdriverProcAddressQueryResult* symbolStatus) {
    using FnT = CUresult (*)(const char*, void**, int, cuuint64_t, CUdriverProcAddressQueryResult*);
    static FnT real_fn = kernelguard::interpose::resolve_next<FnT>("cuGetProcAddress_v2");
    CUresult r = real_fn ? real_fn(symbol, pfn, cudaVersion, flags, symbolStatus) : CUDA_ERROR_NOT_SUPPORTED;
    if (r == CUDA_SUCCESS && symbol && pfn && *pfn) {
        if (void* hook = kernelguard::interpose::lookup_interposed_driver_sym(
                symbol, cudaVersion, static_cast<uint64_t>(flags))) {
            *pfn = hook;
        }
    }
    return r;
}
#endif

KG_HOOK_EXPORT CUresult cuGetProcAddress(const char* symbol,
                                         void** pfn,
                                         int cudaVersion,
                                         cuuint64_t flags) {
    using FnT = CUresult (*)(const char*, void**, int, cuuint64_t);
    static FnT real_fn = kernelguard::interpose::resolve_next<FnT>("cuGetProcAddress");
    CUresult r = real_fn ? real_fn(symbol, pfn, cudaVersion, flags) : CUDA_ERROR_NOT_SUPPORTED;
    if (r == CUDA_SUCCESS && symbol && pfn && *pfn) {
        if (void* hook = kernelguard::interpose::lookup_interposed_driver_sym(
                symbol, cudaVersion, static_cast<uint64_t>(flags))) {
            *pfn = hook;
        }
    }
    return r;
}

KG_HOOK_EXPORT int cudaGetDriverEntryPoint(const char* symbol,
                                           void** funcPtr,
                                           unsigned long long flags,
                                           int* driverStatus) {
    using FnT = int (*)(const char*, void**, unsigned long long, int*);
    static FnT real_fn = kernelguard::interpose::resolve_next<FnT>("cudaGetDriverEntryPoint");
    int r = real_fn ? real_fn(symbol, funcPtr, flags, driverStatus) : 1;
    if (r == 0 && symbol && funcPtr && *funcPtr) {
#if defined(CUDA_VERSION)
        const int rt_ver = CUDA_VERSION;
#else
        const int rt_ver = 12000;
#endif
        if (void* hook = kernelguard::interpose::lookup_interposed_driver_sym(
                symbol, rt_ver, static_cast<uint64_t>(flags))) {
            *funcPtr = hook;
        }
    }
    return r;
}

KG_HOOK_EXPORT int cudaGetDriverEntryPointByVersion(const char* symbol,
                                                    void** funcPtr,
                                                    unsigned int cudaVersion,
                                                    unsigned long long flags,
                                                    int* driverStatus) {
    using FnT = int (*)(const char*, void**, unsigned int, unsigned long long, int*);
    static FnT real_fn = kernelguard::interpose::resolve_next<FnT>("cudaGetDriverEntryPointByVersion");
    int r = real_fn ? real_fn(symbol, funcPtr, cudaVersion, flags, driverStatus) : 1;
    if (r == 0 && symbol && funcPtr && *funcPtr) {
        if (void* hook = kernelguard::interpose::lookup_interposed_driver_sym(
                symbol, static_cast<int>(cudaVersion), static_cast<uint64_t>(flags))) {
            *funcPtr = hook;
        }
    }
    return r;
}

} // extern "C"

namespace kernelguard::interpose {

namespace {

// O(1) hash-table dispatch entry supporting direct, _ptsz/_ptds, and version-gated driver APIs.
struct DriverDispatchEntry {
    void* legacy_fn = nullptr;
    void* ptsz_fn = nullptr;
    int version_gate = 0;
    void* v2_legacy_fn = nullptr;
    void* v2_ptsz_fn = nullptr;

    void* resolve(int cuda_version, bool want_ptsz) const noexcept {
        if (version_gate > 0 && cuda_version >= version_gate) {
            return (want_ptsz && v2_ptsz_fn) ? v2_ptsz_fn : v2_legacy_fn;
        }
        return (want_ptsz && ptsz_fn) ? ptsz_fn : legacy_fn;
    }
};

template <typename FnT>
inline void* fn_ptr(FnT f) {
    return reinterpret_cast<void*>(f);
}

inline DriverDispatchEntry stream_pair(void* legacy, void* ptsz) {
    return DriverDispatchEntry{legacy, ptsz, 0, nullptr, nullptr};
}

inline DriverDispatchEntry versioned(int min_ver, void* v1, void* v2) {
    return DriverDispatchEntry{v1, nullptr, min_ver, v2, nullptr};
}

inline DriverDispatchEntry versioned_stream(int min_ver, void* v1, void* v1_ptsz, void* v2, void* v2_ptsz) {
    return DriverDispatchEntry{v1, v1_ptsz, min_ver, v2, v2_ptsz};
}

void* multi_device_coop_launch_ptr() {
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
    return fn_ptr(&cuLaunchCooperativeKernelMultiDevice);
#pragma GCC diagnostic pop
}

// Single-shot O(1) direct symbol table (for version- and stream-independent symbols)
const std::unordered_map<std::string_view, void*>& direct_driver_sym_table() {
    static const std::unordered_map<std::string_view, void*> kTable = {
        // Module & Linker
        {"cuModuleLoadData", fn_ptr(&cuModuleLoadData)},
        {"cuModuleLoadDataEx", fn_ptr(&cuModuleLoadDataEx)},
        {"cuModuleLoadFatBinary", fn_ptr(&cuModuleLoadFatBinary)},
        {"cuModuleLoad", fn_ptr(&cuModuleLoad)},
        {"cuModuleUnload", fn_ptr(&cuModuleUnload)},
        {"cuModuleGetFunction", fn_ptr(&cuModuleGetFunction)},
        {"cuLinkCreate", fn_ptr(&cuLinkCreate_v2)},
        {"cuLinkCreate_v2", fn_ptr(&cuLinkCreate_v2)},
        {"cuLinkAddData", fn_ptr(&cuLinkAddData_v2)},
        {"cuLinkAddData_v2", fn_ptr(&cuLinkAddData_v2)},
        {"cuLinkAddFile", fn_ptr(&cuLinkAddFile_v2)},
        {"cuLinkAddFile_v2", fn_ptr(&cuLinkAddFile_v2)},
        {"cuLinkComplete", fn_ptr(&cuLinkComplete)},
        {"cuLinkDestroy", fn_ptr(&cuLinkDestroy)},
        // Kernel Launch exact variants
        {"cuLaunchKernel_ptsz", fn_ptr(&cuLaunchKernel_ptsz)},
        {"cuLaunchCooperativeKernel_ptsz", fn_ptr(&cuLaunchCooperativeKernel_ptsz)},
        {"cuLaunchCooperativeKernelMultiDevice", multi_device_coop_launch_ptr()},
#if defined(CUDA_VERSION) && CUDA_VERSION >= 11080
        {"cuLaunchKernelEx_ptsz", fn_ptr(&cuLaunchKernelEx_ptsz)},
#endif
        // VMM & IPC
        {"cuMemSetAccess", fn_ptr(&cuMemSetAccess)},
        {"cuMemMap", fn_ptr(&cuMemMap)},
        {"cuMemUnmap", fn_ptr(&cuMemUnmap)},
        {"cuMemExportToShareableHandle", fn_ptr(&cuMemExportToShareableHandle)},
        {"cuMemImportFromShareableHandle", fn_ptr(&cuMemImportFromShareableHandle)},
#if defined(CUDA_VERSION) && CUDA_VERSION >= 11070
        {"cuMemMapArrayAsync_ptsz", fn_ptr(&cuMemMapArrayAsync_ptsz)},
#endif
        {"cuIpcOpenMemHandle", fn_ptr(&cuIpcOpenMemHandle_v2)},
        {"cuIpcOpenMemHandle_v2", fn_ptr(&cuIpcOpenMemHandle_v2)},
        // Array DMA _ptds/_ptsz exact variants
        {"cuMemcpyDtoA_v2_ptds", fn_ptr(&cuMemcpyDtoA_v2_ptds)},
        {"cuMemcpyAtoD_v2_ptds", fn_ptr(&cuMemcpyAtoD_v2_ptds)},
        {"cuMemcpyHtoA_v2_ptds", fn_ptr(&cuMemcpyHtoA_v2_ptds)},
        {"cuMemcpyHtoAAsync_v2_ptsz", fn_ptr(&cuMemcpyHtoAAsync_v2_ptsz)},
        {"cuMemcpyAtoH_v2_ptds", fn_ptr(&cuMemcpyAtoH_v2_ptds)},
        {"cuMemcpyAtoHAsync_v2_ptsz", fn_ptr(&cuMemcpyAtoHAsync_v2_ptsz)},
        {"cuMemcpyAtoA_v2_ptds", fn_ptr(&cuMemcpyAtoA_v2_ptds)},
#if defined(CUDA_VERSION) && CUDA_VERSION >= 12000
        // CUDA 12+ Library, TMA, Graph & GetProcAddress_v2
        {"cuLibraryLoadData", fn_ptr(&cuLibraryLoadData)},
        {"cuLibraryLoadFromFile", fn_ptr(&cuLibraryLoadFromFile)},
        {"cuLibraryUnload", fn_ptr(&cuLibraryUnload)},
        {"cuLibraryGetKernel", fn_ptr(&cuLibraryGetKernel)},
        {"cuLibraryGetModule", fn_ptr(&cuLibraryGetModule)},
        {"cuKernelGetFunction", fn_ptr(&cuKernelGetFunction)},
        {"cuTensorMapEncodeTiled", fn_ptr(&cuTensorMapEncodeTiled)},
        {"cuTensorMapEncodeIm2col", fn_ptr(&cuTensorMapEncodeIm2col)},
        {"cuTensorMapReplaceAddress", fn_ptr(&cuTensorMapReplaceAddress)},
        {"cuGraphInstantiateWithParams_ptsz", fn_ptr(&cuGraphInstantiateWithParams_ptsz)},
        {"cuGetProcAddress_v2", fn_ptr(&cuGetProcAddress_v2)},
        {"cuGraphExecUpdate_v2", fn_ptr(&cuGraphExecUpdate_v2)},
#else
        {"cuGetProcAddress", fn_ptr(&cuGetProcAddress)},
        {"cuGraphExecUpdate", fn_ptr(&cuGraphExecUpdate)},
#endif
        // Graph exact variants
        {"cuGraphAddKernelNode_v2", fn_ptr(&cuGraphAddKernelNode_v2)},
        {"cuGraphKernelNodeSetParams_v2", fn_ptr(&cuGraphKernelNodeSetParams_v2)},
        {"cuGraphExecKernelNodeSetParams_v2", fn_ptr(&cuGraphExecKernelNodeSetParams_v2)},
        {"cuGraphAddMemcpyNode", fn_ptr(&cuGraphAddMemcpyNode)},
        {"cuGraphMemcpyNodeSetParams", fn_ptr(&cuGraphMemcpyNodeSetParams)},
        {"cuGraphExecMemcpyNodeSetParams", fn_ptr(&cuGraphExecMemcpyNodeSetParams)},
        {"cuGraphAddMemsetNode", fn_ptr(&cuGraphAddMemsetNode)},
        {"cuGraphMemsetNodeSetParams", fn_ptr(&cuGraphMemsetNodeSetParams)},
        {"cuGraphExecMemsetNodeSetParams", fn_ptr(&cuGraphExecMemsetNodeSetParams)},
        {"cuGraphAddChildGraphNode", fn_ptr(&cuGraphAddChildGraphNode)},
        {"cuGraphChildGraphNodeGetGraph", fn_ptr(&cuGraphChildGraphNodeGetGraph)},
        {"cuGraphExecChildGraphNodeSetParams", fn_ptr(&cuGraphExecChildGraphNodeSetParams)},
        {"cuGraphClone", fn_ptr(&cuGraphClone)},
        {"cuGraphNodeFindInClone", fn_ptr(&cuGraphNodeFindInClone)},
        {"cuGraphGetNodes", fn_ptr(&cuGraphGetNodes)},
        {"cuGraphGetRootNodes", fn_ptr(&cuGraphGetRootNodes)},
        {"cuGraphDestroyNode", fn_ptr(&cuGraphDestroyNode)},
#if defined(CUDA_VERSION) && CUDA_VERSION >= 11070
        {"cuGraphAddBatchMemOpNode", fn_ptr(&cuGraphAddBatchMemOpNode)},
        {"cuGraphBatchMemOpNodeSetParams", fn_ptr(&cuGraphBatchMemOpNodeSetParams)},
        {"cuGraphExecBatchMemOpNodeSetParams", fn_ptr(&cuGraphExecBatchMemOpNodeSetParams)},
#endif
#if defined(CUDA_VERSION) && CUDA_VERSION >= 12020
#if CUDA_VERSION >= 12030
        {"cuGraphAddNode_v2", fn_ptr(&cuGraphAddNode_v2)},
#else
        {"cuGraphAddNode", fn_ptr(&cuGraphAddNode)},
#endif
        {"cuGraphNodeSetParams", fn_ptr(&cuGraphNodeSetParams)},
        {"cuGraphExecNodeSetParams", fn_ptr(&cuGraphExecNodeSetParams)},
#endif
        {"cuStreamBeginCapture_v2_ptsz", fn_ptr(&cuStreamBeginCapture_v2_ptsz)},
        {"cuStreamBeginCapture_v2", fn_ptr(&cuStreamBeginCapture_v2)},
        {"cuStreamBeginCapture_ptsz", fn_ptr(&cuStreamBeginCapture_ptsz)},
#if defined(CUDA_VERSION) && CUDA_VERSION >= 12030
        {"cuStreamBeginCaptureToGraph_ptsz", fn_ptr(&cuStreamBeginCaptureToGraph_ptsz)},
#endif
        {"cuStreamEndCapture_ptsz", fn_ptr(&cuStreamEndCapture_ptsz)},
        {"cuGraphInstantiateWithFlags", fn_ptr(&cuGraphInstantiateWithFlags)},
        {"cuGraphInstantiate_v2", fn_ptr(&cuGraphInstantiate_v2)},
        {"cuGraphLaunch_ptsz", fn_ptr(&cuGraphLaunch_ptsz)},
        {"cuGraphDestroy", fn_ptr(&cuGraphDestroy)},
        {"cuGraphExecDestroy", fn_ptr(&cuGraphExecDestroy)},
        // Stream WriteValue / BatchMemOp exact variants
        {"cuStreamWriteValue32_v2_ptsz", fn_ptr(&cuStreamWriteValue32_v2_ptsz)},
        {"cuStreamWriteValue32_v2", fn_ptr(&cuStreamWriteValue32_v2)},
        {"cuStreamWriteValue32_ptsz", fn_ptr(&cuStreamWriteValue32_ptsz)},
        {"cuStreamWriteValue64_v2_ptsz", fn_ptr(&cuStreamWriteValue64_v2_ptsz)},
        {"cuStreamWriteValue64_v2", fn_ptr(&cuStreamWriteValue64_v2)},
        {"cuStreamWriteValue64_ptsz", fn_ptr(&cuStreamWriteValue64_ptsz)},
        {"cuStreamBatchMemOp_v2_ptsz", fn_ptr(&cuStreamBatchMemOp_v2_ptsz)},
        {"cuStreamBatchMemOp_v2", fn_ptr(&cuStreamBatchMemOp_v2)},
        {"cuStreamBatchMemOp_ptsz", fn_ptr(&cuStreamBatchMemOp_ptsz)},
        // Peer / Memcpy / Memset exact _ptds/_ptsz variants
        {"cuMemcpyPeer_ptds", fn_ptr(&cuMemcpyPeer_ptds)},
        {"cuMemcpyPeerAsync_ptsz", fn_ptr(&cuMemcpyPeerAsync_ptsz)},
        {"cuMemcpy3DPeer_ptds", fn_ptr(&cuMemcpy3DPeer_ptds)},
        {"cuMemcpy3DPeerAsync_ptsz", fn_ptr(&cuMemcpy3DPeerAsync_ptsz)},
        {"cuMemcpy_ptds", fn_ptr(&cuMemcpy_ptds)},
        {"cuMemcpyAsync_ptsz", fn_ptr(&cuMemcpyAsync_ptsz)},
        {"cuMemsetD8Async_ptsz", fn_ptr(&cuMemsetD8Async_ptsz)},
        {"cuMemsetD16Async_ptsz", fn_ptr(&cuMemsetD16Async_ptsz)},
        {"cuMemsetD32Async_ptsz", fn_ptr(&cuMemsetD32Async_ptsz)},
        {"cuMemsetD2D8Async_ptsz", fn_ptr(&cuMemsetD2D8Async_ptsz)},
        {"cuMemsetD2D16Async_ptsz", fn_ptr(&cuMemsetD2D16Async_ptsz)},
        {"cuMemsetD2D32Async_ptsz", fn_ptr(&cuMemsetD2D32Async_ptsz)},
#if defined(CUDA_VERSION) && CUDA_VERSION >= 12080
        {"cuMemcpyBatchAsync_ptsz", fn_ptr(&cuMemcpyBatchAsync_ptsz)},
        {"cuMemcpy3DBatchAsync_ptsz", fn_ptr(&cuMemcpy3DBatchAsync_ptsz)},
#if CUDA_VERSION >= 13000
        {"cuMemcpyBatchAsync_v2_ptsz", fn_ptr(&cuMemcpyBatchAsync_v2_ptsz)},
        {"cuMemcpyBatchAsync_v2", fn_ptr(&cuMemcpyBatchAsync_v2)},
        {"cuMemcpy3DBatchAsync_v2_ptsz", fn_ptr(&cuMemcpy3DBatchAsync_v2_ptsz)},
        {"cuMemcpy3DBatchAsync_v2", fn_ptr(&cuMemcpy3DBatchAsync_v2)},
#endif
#endif
        {"cuMemcpyHtoD_v2_ptds", fn_ptr(&cuMemcpyHtoD_v2_ptds)},
        {"cuMemcpyHtoDAsync_v2_ptsz", fn_ptr(&cuMemcpyHtoDAsync_v2_ptsz)},
        {"cuMemcpyDtoH_v2_ptds", fn_ptr(&cuMemcpyDtoH_v2_ptds)},
        {"cuMemcpyDtoHAsync_v2_ptsz", fn_ptr(&cuMemcpyDtoHAsync_v2_ptsz)},
        {"cuMemcpyDtoD_v2_ptds", fn_ptr(&cuMemcpyDtoD_v2_ptds)},
        {"cuMemcpyDtoDAsync_v2_ptsz", fn_ptr(&cuMemcpyDtoDAsync_v2_ptsz)},
        {"cuMemcpy2D_v2_ptds", fn_ptr(&cuMemcpy2D_v2_ptds)},
        {"cuMemcpy2DAsync_v2_ptsz", fn_ptr(&cuMemcpy2DAsync_v2_ptsz)},
        {"cuMemcpy2DUnaligned_v2_ptds", fn_ptr(&cuMemcpy2DUnaligned_v2_ptds)},
        {"cuMemcpy3D_v2_ptds", fn_ptr(&cuMemcpy3D_v2_ptds)},
        {"cuMemcpy3DAsync_v2_ptsz", fn_ptr(&cuMemcpy3DAsync_v2_ptsz)},
        {"cuMemsetD8_v2_ptds", fn_ptr(&cuMemsetD8_v2_ptds)},
        {"cuMemsetD16_v2_ptds", fn_ptr(&cuMemsetD16_v2_ptds)},
        {"cuMemsetD32_v2_ptds", fn_ptr(&cuMemsetD32_v2_ptds)},
        {"cuMemsetD2D8_v2_ptds", fn_ptr(&cuMemsetD2D8_v2_ptds)},
        {"cuMemsetD2D16_v2_ptds", fn_ptr(&cuMemsetD2D16_v2_ptds)},
        {"cuMemsetD2D32_v2_ptds", fn_ptr(&cuMemsetD2D32_v2_ptds)},
    };
    return kTable;
}

// Single-shot O(1) table for stream-mode (_ptsz/_ptds) and CUDA-version-dispatched symbols
const std::unordered_map<std::string_view, DriverDispatchEntry>& dynamic_driver_sym_table() {
    static const std::unordered_map<std::string_view, DriverDispatchEntry> kTable = {
        {"cuLaunchKernel", stream_pair(fn_ptr(&cuLaunchKernel), fn_ptr(&cuLaunchKernel_ptsz))},
        {"cuLaunchCooperativeKernel",
         stream_pair(fn_ptr(&cuLaunchCooperativeKernel), fn_ptr(&cuLaunchCooperativeKernel_ptsz))},
#if defined(CUDA_VERSION) && CUDA_VERSION >= 11080
        {"cuLaunchKernelEx", stream_pair(fn_ptr(&cuLaunchKernelEx), fn_ptr(&cuLaunchKernelEx_ptsz))},
#endif
#if defined(CUDA_VERSION) && CUDA_VERSION >= 11070
        {"cuMemMapArrayAsync", stream_pair(fn_ptr(&cuMemMapArrayAsync), fn_ptr(&cuMemMapArrayAsync_ptsz))},
#endif
        // Array DMA
        {"cuMemcpyDtoA", stream_pair(fn_ptr(&cuMemcpyDtoA_v2), fn_ptr(&cuMemcpyDtoA_v2_ptds))},
        {"cuMemcpyDtoA_v2", stream_pair(fn_ptr(&cuMemcpyDtoA_v2), fn_ptr(&cuMemcpyDtoA_v2_ptds))},
        {"cuMemcpyAtoD", stream_pair(fn_ptr(&cuMemcpyAtoD_v2), fn_ptr(&cuMemcpyAtoD_v2_ptds))},
        {"cuMemcpyAtoD_v2", stream_pair(fn_ptr(&cuMemcpyAtoD_v2), fn_ptr(&cuMemcpyAtoD_v2_ptds))},
        {"cuMemcpyHtoA", stream_pair(fn_ptr(&cuMemcpyHtoA_v2), fn_ptr(&cuMemcpyHtoA_v2_ptds))},
        {"cuMemcpyHtoA_v2", stream_pair(fn_ptr(&cuMemcpyHtoA_v2), fn_ptr(&cuMemcpyHtoA_v2_ptds))},
        {"cuMemcpyHtoAAsync", stream_pair(fn_ptr(&cuMemcpyHtoAAsync_v2), fn_ptr(&cuMemcpyHtoAAsync_v2_ptsz))},
        {"cuMemcpyHtoAAsync_v2", stream_pair(fn_ptr(&cuMemcpyHtoAAsync_v2), fn_ptr(&cuMemcpyHtoAAsync_v2_ptsz))},
        {"cuMemcpyAtoH", stream_pair(fn_ptr(&cuMemcpyAtoH_v2), fn_ptr(&cuMemcpyAtoH_v2_ptds))},
        {"cuMemcpyAtoH_v2", stream_pair(fn_ptr(&cuMemcpyAtoH_v2), fn_ptr(&cuMemcpyAtoH_v2_ptds))},
        {"cuMemcpyAtoHAsync", stream_pair(fn_ptr(&cuMemcpyAtoHAsync_v2), fn_ptr(&cuMemcpyAtoHAsync_v2_ptsz))},
        {"cuMemcpyAtoHAsync_v2", stream_pair(fn_ptr(&cuMemcpyAtoHAsync_v2), fn_ptr(&cuMemcpyAtoHAsync_v2_ptsz))},
        {"cuMemcpyAtoA", stream_pair(fn_ptr(&cuMemcpyAtoA_v2), fn_ptr(&cuMemcpyAtoA_v2_ptds))},
        {"cuMemcpyAtoA_v2", stream_pair(fn_ptr(&cuMemcpyAtoA_v2), fn_ptr(&cuMemcpyAtoA_v2_ptds))},
#if defined(CUDA_VERSION) && CUDA_VERSION >= 12000
        {"cuGraphInstantiateWithParams",
         stream_pair(fn_ptr(&cuGraphInstantiateWithParams), fn_ptr(&cuGraphInstantiateWithParams_ptsz))},
        {"cuGetProcAddress", versioned(12000, fn_ptr(&cuGetProcAddress), fn_ptr(&cuGetProcAddress_v2))},
        {"cuGraphExecUpdate", versioned(12000, fn_ptr(&cuGraphExecUpdate), fn_ptr(&cuGraphExecUpdate_v2))},
#endif
        {"cuGraphAddKernelNode",
         versioned(12000, fn_ptr(&cuGraphAddKernelNode), fn_ptr(&cuGraphAddKernelNode_v2))},
        {"cuGraphKernelNodeSetParams",
         versioned(12000, fn_ptr(&cuGraphKernelNodeSetParams), fn_ptr(&cuGraphKernelNodeSetParams_v2))},
        {"cuGraphExecKernelNodeSetParams",
         versioned(12000, fn_ptr(&cuGraphExecKernelNodeSetParams), fn_ptr(&cuGraphExecKernelNodeSetParams_v2))},
#if defined(CUDA_VERSION) && CUDA_VERSION >= 12030
        {"cuGraphAddNode", versioned(12030, fn_ptr(&cuGraphAddNode), fn_ptr(&cuGraphAddNode_v2))},
        {"cuStreamBeginCaptureToGraph",
         stream_pair(fn_ptr(&cuStreamBeginCaptureToGraph), fn_ptr(&cuStreamBeginCaptureToGraph_ptsz))},
#endif
        {"cuStreamBeginCapture",
         versioned_stream(10010, fn_ptr(&cuStreamBeginCapture), fn_ptr(&cuStreamBeginCapture_ptsz),
                          fn_ptr(&cuStreamBeginCapture_v2), fn_ptr(&cuStreamBeginCapture_v2_ptsz))},
        {"cuStreamEndCapture", stream_pair(fn_ptr(&cuStreamEndCapture), fn_ptr(&cuStreamEndCapture_ptsz))},
        {"cuGraphInstantiate",
         versioned(12000, fn_ptr(&cuGraphInstantiate), fn_ptr(&cuGraphInstantiateWithFlags))},
        {"cuGraphLaunch", stream_pair(fn_ptr(&cuGraphLaunch), fn_ptr(&cuGraphLaunch_ptsz))},
        // Stream WriteValue32/64 & BatchMemOp
        {"cuStreamWriteValue32",
         versioned_stream(11070, fn_ptr(&cuStreamWriteValue32), fn_ptr(&cuStreamWriteValue32_ptsz),
                          fn_ptr(&cuStreamWriteValue32_v2), fn_ptr(&cuStreamWriteValue32_v2_ptsz))},
        {"cuStreamWriteValue64",
         versioned_stream(11070, fn_ptr(&cuStreamWriteValue64), fn_ptr(&cuStreamWriteValue64_ptsz),
                          fn_ptr(&cuStreamWriteValue64_v2), fn_ptr(&cuStreamWriteValue64_v2_ptsz))},
        {"cuStreamBatchMemOp",
         versioned_stream(11070, fn_ptr(&cuStreamBatchMemOp), fn_ptr(&cuStreamBatchMemOp_ptsz),
                          fn_ptr(&cuStreamBatchMemOp_v2), fn_ptr(&cuStreamBatchMemOp_v2_ptsz))},
        // Peer / Memcpy / Memset
        {"cuMemcpyPeer", stream_pair(fn_ptr(&cuMemcpyPeer), fn_ptr(&cuMemcpyPeer_ptds))},
        {"cuMemcpyPeerAsync", stream_pair(fn_ptr(&cuMemcpyPeerAsync), fn_ptr(&cuMemcpyPeerAsync_ptsz))},
        {"cuMemcpy3DPeer", stream_pair(fn_ptr(&cuMemcpy3DPeer), fn_ptr(&cuMemcpy3DPeer_ptds))},
        {"cuMemcpy3DPeerAsync", stream_pair(fn_ptr(&cuMemcpy3DPeerAsync), fn_ptr(&cuMemcpy3DPeerAsync_ptsz))},
        {"cuMemcpy", stream_pair(fn_ptr(&cuMemcpy), fn_ptr(&cuMemcpy_ptds))},
        {"cuMemcpyAsync", stream_pair(fn_ptr(&cuMemcpyAsync), fn_ptr(&cuMemcpyAsync_ptsz))},
        {"cuMemsetD8Async", stream_pair(fn_ptr(&cuMemsetD8Async), fn_ptr(&cuMemsetD8Async_ptsz))},
        {"cuMemsetD16Async", stream_pair(fn_ptr(&cuMemsetD16Async), fn_ptr(&cuMemsetD16Async_ptsz))},
        {"cuMemsetD32Async", stream_pair(fn_ptr(&cuMemsetD32Async), fn_ptr(&cuMemsetD32Async_ptsz))},
        {"cuMemsetD2D8Async", stream_pair(fn_ptr(&cuMemsetD2D8Async), fn_ptr(&cuMemsetD2D8Async_ptsz))},
        {"cuMemsetD2D16Async", stream_pair(fn_ptr(&cuMemsetD2D16Async), fn_ptr(&cuMemsetD2D16Async_ptsz))},
        {"cuMemsetD2D32Async", stream_pair(fn_ptr(&cuMemsetD2D32Async), fn_ptr(&cuMemsetD2D32Async_ptsz))},
#if defined(CUDA_VERSION) && CUDA_VERSION >= 12080
#if CUDA_VERSION >= 13000
        {"cuMemcpyBatchAsync",
         versioned_stream(13000, fn_ptr(&cuMemcpyBatchAsync), fn_ptr(&cuMemcpyBatchAsync_ptsz),
                          fn_ptr(&cuMemcpyBatchAsync_v2), fn_ptr(&cuMemcpyBatchAsync_v2_ptsz))},
        {"cuMemcpy3DBatchAsync",
         versioned_stream(13000, fn_ptr(&cuMemcpy3DBatchAsync), fn_ptr(&cuMemcpy3DBatchAsync_ptsz),
                          fn_ptr(&cuMemcpy3DBatchAsync_v2), fn_ptr(&cuMemcpy3DBatchAsync_v2_ptsz))},
#else
        {"cuMemcpyBatchAsync", stream_pair(fn_ptr(&cuMemcpyBatchAsync), fn_ptr(&cuMemcpyBatchAsync_ptsz))},
        {"cuMemcpy3DBatchAsync", stream_pair(fn_ptr(&cuMemcpy3DBatchAsync), fn_ptr(&cuMemcpy3DBatchAsync_ptsz))},
#endif
#endif
        // Always intercept cuMemcpy*/cuMemset* regardless of requested cudaVersion
        {"cuMemcpyHtoD", stream_pair(fn_ptr(&cuMemcpyHtoD_v2), fn_ptr(&cuMemcpyHtoD_v2_ptds))},
        {"cuMemcpyHtoD_v2", stream_pair(fn_ptr(&cuMemcpyHtoD_v2), fn_ptr(&cuMemcpyHtoD_v2_ptds))},
        {"cuMemcpyHtoDAsync", stream_pair(fn_ptr(&cuMemcpyHtoDAsync_v2), fn_ptr(&cuMemcpyHtoDAsync_v2_ptsz))},
        {"cuMemcpyHtoDAsync_v2", stream_pair(fn_ptr(&cuMemcpyHtoDAsync_v2), fn_ptr(&cuMemcpyHtoDAsync_v2_ptsz))},
        {"cuMemcpyDtoH", stream_pair(fn_ptr(&cuMemcpyDtoH_v2), fn_ptr(&cuMemcpyDtoH_v2_ptds))},
        {"cuMemcpyDtoH_v2", stream_pair(fn_ptr(&cuMemcpyDtoH_v2), fn_ptr(&cuMemcpyDtoH_v2_ptds))},
        {"cuMemcpyDtoHAsync", stream_pair(fn_ptr(&cuMemcpyDtoHAsync_v2), fn_ptr(&cuMemcpyDtoHAsync_v2_ptsz))},
        {"cuMemcpyDtoHAsync_v2", stream_pair(fn_ptr(&cuMemcpyDtoHAsync_v2), fn_ptr(&cuMemcpyDtoHAsync_v2_ptsz))},
        {"cuMemcpyDtoD", stream_pair(fn_ptr(&cuMemcpyDtoD_v2), fn_ptr(&cuMemcpyDtoD_v2_ptds))},
        {"cuMemcpyDtoD_v2", stream_pair(fn_ptr(&cuMemcpyDtoD_v2), fn_ptr(&cuMemcpyDtoD_v2_ptds))},
        {"cuMemcpyDtoDAsync", stream_pair(fn_ptr(&cuMemcpyDtoDAsync_v2), fn_ptr(&cuMemcpyDtoDAsync_v2_ptsz))},
        {"cuMemcpyDtoDAsync_v2", stream_pair(fn_ptr(&cuMemcpyDtoDAsync_v2), fn_ptr(&cuMemcpyDtoDAsync_v2_ptsz))},
        {"cuMemcpy2D", stream_pair(fn_ptr(&cuMemcpy2D_v2), fn_ptr(&cuMemcpy2D_v2_ptds))},
        {"cuMemcpy2D_v2", stream_pair(fn_ptr(&cuMemcpy2D_v2), fn_ptr(&cuMemcpy2D_v2_ptds))},
        {"cuMemcpy2DAsync", stream_pair(fn_ptr(&cuMemcpy2DAsync_v2), fn_ptr(&cuMemcpy2DAsync_v2_ptsz))},
        {"cuMemcpy2DAsync_v2", stream_pair(fn_ptr(&cuMemcpy2DAsync_v2), fn_ptr(&cuMemcpy2DAsync_v2_ptsz))},
        {"cuMemcpy2DUnaligned", stream_pair(fn_ptr(&cuMemcpy2DUnaligned_v2), fn_ptr(&cuMemcpy2DUnaligned_v2_ptds))},
        {"cuMemcpy2DUnaligned_v2", stream_pair(fn_ptr(&cuMemcpy2DUnaligned_v2), fn_ptr(&cuMemcpy2DUnaligned_v2_ptds))},
        {"cuMemcpy3D", stream_pair(fn_ptr(&cuMemcpy3D_v2), fn_ptr(&cuMemcpy3D_v2_ptds))},
        {"cuMemcpy3D_v2", stream_pair(fn_ptr(&cuMemcpy3D_v2), fn_ptr(&cuMemcpy3D_v2_ptds))},
        {"cuMemcpy3DAsync", stream_pair(fn_ptr(&cuMemcpy3DAsync_v2), fn_ptr(&cuMemcpy3DAsync_v2_ptsz))},
        {"cuMemcpy3DAsync_v2", stream_pair(fn_ptr(&cuMemcpy3DAsync_v2), fn_ptr(&cuMemcpy3DAsync_v2_ptsz))},
        {"cuMemsetD8", stream_pair(fn_ptr(&cuMemsetD8_v2), fn_ptr(&cuMemsetD8_v2_ptds))},
        {"cuMemsetD8_v2", stream_pair(fn_ptr(&cuMemsetD8_v2), fn_ptr(&cuMemsetD8_v2_ptds))},
        {"cuMemsetD16", stream_pair(fn_ptr(&cuMemsetD16_v2), fn_ptr(&cuMemsetD16_v2_ptds))},
        {"cuMemsetD16_v2", stream_pair(fn_ptr(&cuMemsetD16_v2), fn_ptr(&cuMemsetD16_v2_ptds))},
        {"cuMemsetD32", stream_pair(fn_ptr(&cuMemsetD32_v2), fn_ptr(&cuMemsetD32_v2_ptds))},
        {"cuMemsetD32_v2", stream_pair(fn_ptr(&cuMemsetD32_v2), fn_ptr(&cuMemsetD32_v2_ptds))},
        {"cuMemsetD2D8", stream_pair(fn_ptr(&cuMemsetD2D8_v2), fn_ptr(&cuMemsetD2D8_v2_ptds))},
        {"cuMemsetD2D8_v2", stream_pair(fn_ptr(&cuMemsetD2D8_v2), fn_ptr(&cuMemsetD2D8_v2_ptds))},
        {"cuMemsetD2D16", stream_pair(fn_ptr(&cuMemsetD2D16_v2), fn_ptr(&cuMemsetD2D16_v2_ptds))},
        {"cuMemsetD2D16_v2", stream_pair(fn_ptr(&cuMemsetD2D16_v2), fn_ptr(&cuMemsetD2D16_v2_ptds))},
        {"cuMemsetD2D32", stream_pair(fn_ptr(&cuMemsetD2D32_v2), fn_ptr(&cuMemsetD2D32_v2_ptds))},
        {"cuMemsetD2D32_v2", stream_pair(fn_ptr(&cuMemsetD2D32_v2), fn_ptr(&cuMemsetD2D32_v2_ptds))},
    };
    return kTable;
}

} // namespace

void* lookup_interposed_driver_sym(const char* symbol, int cudaVersion, uint64_t flags) {
    if (!symbol) return nullptr;
    const std::string_view key(symbol);
    const auto& direct_tbl = direct_driver_sym_table();
    if (auto it = direct_tbl.find(key); it != direct_tbl.end()) {
        return it->second;
    }
    const auto& dyn_tbl = dynamic_driver_sym_table();
    if (auto it = dyn_tbl.find(key); it != dyn_tbl.end()) {
        const bool want_ptsz = (flags & 2ULL) != 0; // CU_GET_PROC_ADDRESS_PER_THREAD_DEFAULT_STREAM
        return it->second.resolve(cudaVersion, want_ptsz);
    }
    return nullptr;
}

} // namespace kernelguard::interpose
