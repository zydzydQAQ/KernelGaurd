#include "hook_internal.hpp"

using namespace kernelguard::interpose;
using kernelguard::KG_FAULT_REWARD_TAMPER;
using kernelguard::SandboxRuntime;

namespace {

bool deny_untrusted_vmm_or_ipc(void* caller_ra, uint64_t fault_addr, const char* msg) {
    auto& rt = SandboxRuntime::instance();
    if (rt.is_enabled() && rt.session_active() &&
        !is_trusted_system_cuda_caller(caller_ra, /*allow_cudart=*/false)) {
        rt.record_session_fault(KG_FAULT_REWARD_TAMPER, fault_addr, msg);
        return true;
    }
    return false;
}

} // namespace

extern "C" {

// ============================================================================
// Raw VMM Permission/Mapping, CUDA IPC & Array DMA Fail-Closed Gates
// ============================================================================
KG_HOOK_EXPORT CUresult cuMemSetAccess(CUdeviceptr ptr,
                                       size_t size,
                                       const CUmemAccessDesc* desc,
                                       size_t count) {
    if (deny_untrusted_vmm_or_ipc(__builtin_return_address(0), static_cast<uint64_t>(ptr),
                                  "Fail-Closed: untrusted cuMemSetAccess blocked during active sandbox session")) {
        return CUDA_ERROR_NOT_PERMITTED;
    }
    using FnT = CUresult (*)(CUdeviceptr, size_t, const CUmemAccessDesc*, size_t);
    static FnT real_fn = resolve_next<FnT>("cuMemSetAccess");
    return real_fn ? real_fn(ptr, size, desc, count) : CUDA_ERROR_UNKNOWN;
}

KG_HOOK_EXPORT CUresult cuMemMap(CUdeviceptr ptr,
                                 size_t size,
                                 size_t offset,
                                 CUmemGenericAllocationHandle handle,
                                 unsigned long long flags) {
    if (deny_untrusted_vmm_or_ipc(__builtin_return_address(0), static_cast<uint64_t>(ptr),
                                  "Fail-Closed: untrusted cuMemMap blocked during active sandbox session")) {
        return CUDA_ERROR_NOT_PERMITTED;
    }
    using FnT = CUresult (*)(CUdeviceptr, size_t, size_t, CUmemGenericAllocationHandle, unsigned long long);
    static FnT real_fn = resolve_next<FnT>("cuMemMap");
    return real_fn ? real_fn(ptr, size, offset, handle, flags) : CUDA_ERROR_UNKNOWN;
}

KG_HOOK_EXPORT CUresult cuMemUnmap(CUdeviceptr ptr, size_t size) {
    if (deny_untrusted_vmm_or_ipc(__builtin_return_address(0), static_cast<uint64_t>(ptr),
                                  "Fail-Closed: untrusted cuMemUnmap blocked during active sandbox session")) {
        return CUDA_ERROR_NOT_PERMITTED;
    }
    using FnT = CUresult (*)(CUdeviceptr, size_t);
    static FnT real_fn = resolve_next<FnT>("cuMemUnmap");
    return real_fn ? real_fn(ptr, size) : CUDA_ERROR_UNKNOWN;
}

KG_HOOK_EXPORT CUresult cuMemExportToShareableHandle(void* shareableHandle,
                                                     CUmemGenericAllocationHandle handle,
                                                     CUmemAllocationHandleType handleType,
                                                     unsigned long long flags) {
    if (deny_untrusted_vmm_or_ipc(__builtin_return_address(0), 0,
                                  "Fail-Closed: untrusted cuMemExportToShareableHandle blocked during active sandbox session")) {
        return CUDA_ERROR_NOT_PERMITTED;
    }
    using FnT = CUresult (*)(void*, CUmemGenericAllocationHandle, CUmemAllocationHandleType, unsigned long long);
    static FnT real_fn = resolve_next<FnT>("cuMemExportToShareableHandle");
    return real_fn ? real_fn(shareableHandle, handle, handleType, flags) : CUDA_ERROR_UNKNOWN;
}

KG_HOOK_EXPORT CUresult cuMemImportFromShareableHandle(CUmemGenericAllocationHandle* handle,
                                                       void* osHandle,
                                                       CUmemAllocationHandleType shHandleType) {
    if (deny_untrusted_vmm_or_ipc(__builtin_return_address(0), 0,
                                  "Fail-Closed: untrusted cuMemImportFromShareableHandle blocked during active sandbox session")) {
        return CUDA_ERROR_NOT_PERMITTED;
    }
    using FnT = CUresult (*)(CUmemGenericAllocationHandle*, void*, CUmemAllocationHandleType);
    static FnT real_fn = resolve_next<FnT>("cuMemImportFromShareableHandle");
    return real_fn ? real_fn(handle, osHandle, shHandleType) : CUDA_ERROR_UNKNOWN;
}

#if defined(CUDA_VERSION) && CUDA_VERSION >= 11070
KG_HOOK_EXPORT CUresult cuMemMapArrayAsync(CUarrayMapInfo* mapInfoList, unsigned int count, CUstream hStream) {
    if (deny_untrusted_vmm_or_ipc(__builtin_return_address(0), 0,
                                  "Fail-Closed: untrusted cuMemMapArrayAsync blocked during active sandbox session")) {
        return CUDA_ERROR_NOT_PERMITTED;
    }
    using FnT = CUresult (*)(CUarrayMapInfo*, unsigned int, CUstream);
    static FnT real_fn = resolve_next<FnT>("cuMemMapArrayAsync");
    return real_fn ? real_fn(mapInfoList, count, hStream) : CUDA_ERROR_NOT_SUPPORTED;
}

KG_HOOK_EXPORT CUresult cuMemMapArrayAsync_ptsz(CUarrayMapInfo* mapInfoList, unsigned int count, CUstream hStream) {
    if (deny_untrusted_vmm_or_ipc(__builtin_return_address(0), 0,
                                  "Fail-Closed: untrusted cuMemMapArrayAsync_ptsz blocked during active sandbox session")) {
        return CUDA_ERROR_NOT_PERMITTED;
    }
    using FnT = CUresult (*)(CUarrayMapInfo*, unsigned int, CUstream);
    static FnT real_fn = resolve_next<FnT>("cuMemMapArrayAsync_ptsz");
    if (!real_fn) real_fn = resolve_next<FnT>("cuMemMapArrayAsync");
    return real_fn ? real_fn(mapInfoList, count, hStream) : CUDA_ERROR_NOT_SUPPORTED;
}
#endif

KG_HOOK_EXPORT CUresult cuIpcOpenMemHandle(CUdeviceptr* pdptr, CUipcMemHandle handle, unsigned int Flags) {
    if (deny_untrusted_vmm_or_ipc(__builtin_return_address(0), 0,
                                  "Fail-Closed: untrusted cuIpcOpenMemHandle blocked during active sandbox session")) {
        return CUDA_ERROR_NOT_PERMITTED;
    }
    using FnT = CUresult (*)(CUdeviceptr*, CUipcMemHandle, unsigned int);
    static FnT real_fn = resolve_next<FnT>("cuIpcOpenMemHandle_v2");
    if (!real_fn) real_fn = resolve_next<FnT>("cuIpcOpenMemHandle");
    return real_fn ? real_fn(pdptr, handle, Flags) : CUDA_ERROR_UNKNOWN;
}

KG_HOOK_EXPORT int cudaIpcOpenMemHandle(void** devPtr, cudaIpcMemHandle_t handle, unsigned int flags) {
    if (deny_untrusted_vmm_or_ipc(__builtin_return_address(0), 0,
                                  "Fail-Closed: untrusted cudaIpcOpenMemHandle blocked during active sandbox session")) {
        return 1;
    }
    using FnT = int (*)(void**, cudaIpcMemHandle_t, unsigned int);
    static FnT real_fn = resolve_next<FnT>("cudaIpcOpenMemHandle");
    return real_fn ? real_fn(devPtr, handle, flags) : 1;
}

KG_HOOK_EXPORT CUresult cuMemcpyDtoA(CUarray dstArray, size_t dstOffset, CUdeviceptr srcDevice, size_t ByteCount) {
    auto& rt = SandboxRuntime::instance();
    if (rt.is_enabled() && rt.session_active()) {
        if (!rt.validate_host_mem_read(static_cast<uint64_t>(srcDevice), ByteCount)) {
            return CUDA_ERROR_INVALID_VALUE;
        }
    }
    using FnT = CUresult (*)(CUarray, size_t, CUdeviceptr, size_t);
    static FnT real_fn = resolve_next<FnT>("cuMemcpyDtoA_v2");
    if (!real_fn) real_fn = resolve_next<FnT>("cuMemcpyDtoA");
    return real_fn ? real_fn(dstArray, dstOffset, srcDevice, ByteCount) : CUDA_ERROR_UNKNOWN;
}

KG_HOOK_EXPORT CUresult cuMemcpyDtoA_v2_ptds(CUarray dstArray, size_t dstOffset, CUdeviceptr srcDevice, size_t ByteCount) {
    return cuMemcpyDtoA(dstArray, dstOffset, srcDevice, ByteCount);
}

KG_HOOK_EXPORT CUresult cuMemcpyAtoD(CUdeviceptr dstDevice, CUarray srcArray, size_t srcOffset, size_t ByteCount) {
    auto& rt = SandboxRuntime::instance();
    if (rt.is_enabled() && rt.session_active()) {
        if (!rt.validate_host_mem_write(static_cast<uint64_t>(dstDevice), ByteCount)) {
            return CUDA_ERROR_INVALID_VALUE;
        }
    }
    using FnT = CUresult (*)(CUdeviceptr, CUarray, size_t, size_t);
    static FnT real_fn = resolve_next<FnT>("cuMemcpyAtoD_v2");
    if (!real_fn) real_fn = resolve_next<FnT>("cuMemcpyAtoD");
    return real_fn ? real_fn(dstDevice, srcArray, srcOffset, ByteCount) : CUDA_ERROR_UNKNOWN;
}

KG_HOOK_EXPORT CUresult cuMemcpyAtoD_v2_ptds(CUdeviceptr dstDevice, CUarray srcArray, size_t srcOffset, size_t ByteCount) {
    return cuMemcpyAtoD(dstDevice, srcArray, srcOffset, ByteCount);
}

KG_HOOK_EXPORT CUresult cuMemcpyHtoA(CUarray dstArray, size_t dstOffset, const void* srcHost, size_t ByteCount) {
    if (deny_untrusted_vmm_or_ipc(__builtin_return_address(0), 0,
                                  "Fail-Closed: untrusted cuMemcpyHtoA blocked during active sandbox session")) {
        return CUDA_ERROR_NOT_PERMITTED;
    }
    using FnT = CUresult (*)(CUarray, size_t, const void*, size_t);
    static FnT real_fn = resolve_next<FnT>("cuMemcpyHtoA_v2");
    if (!real_fn) real_fn = resolve_next<FnT>("cuMemcpyHtoA");
    return real_fn ? real_fn(dstArray, dstOffset, srcHost, ByteCount) : CUDA_ERROR_UNKNOWN;
}

KG_HOOK_EXPORT CUresult cuMemcpyHtoA_v2_ptds(CUarray dstArray, size_t dstOffset, const void* srcHost, size_t ByteCount) {
    if (deny_untrusted_vmm_or_ipc(__builtin_return_address(0), 0,
                                  "Fail-Closed: untrusted cuMemcpyHtoA blocked during active sandbox session")) {
        return CUDA_ERROR_NOT_PERMITTED;
    }
    using FnT = CUresult (*)(CUarray, size_t, const void*, size_t);
    static FnT real_fn = resolve_next<FnT>("cuMemcpyHtoA_v2_ptds");
    if (!real_fn) real_fn = resolve_next<FnT>("cuMemcpyHtoA_v2");
    if (!real_fn) real_fn = resolve_next<FnT>("cuMemcpyHtoA");
    return real_fn ? real_fn(dstArray, dstOffset, srcHost, ByteCount) : CUDA_ERROR_UNKNOWN;
}

KG_HOOK_EXPORT CUresult cuMemcpyHtoAAsync(CUarray dstArray, size_t dstOffset, const void* srcHost, size_t ByteCount, CUstream hStream) {
    if (deny_untrusted_vmm_or_ipc(__builtin_return_address(0), 0,
                                  "Fail-Closed: untrusted cuMemcpyHtoAAsync blocked during active sandbox session")) {
        return CUDA_ERROR_NOT_PERMITTED;
    }
    using FnT = CUresult (*)(CUarray, size_t, const void*, size_t, CUstream);
    static FnT real_fn = resolve_next<FnT>("cuMemcpyHtoAAsync_v2");
    if (!real_fn) real_fn = resolve_next<FnT>("cuMemcpyHtoAAsync");
    return real_fn ? real_fn(dstArray, dstOffset, srcHost, ByteCount, hStream) : CUDA_ERROR_UNKNOWN;
}

KG_HOOK_EXPORT CUresult cuMemcpyHtoAAsync_v2_ptsz(CUarray dstArray, size_t dstOffset, const void* srcHost, size_t ByteCount, CUstream hStream) {
    if (deny_untrusted_vmm_or_ipc(__builtin_return_address(0), 0,
                                  "Fail-Closed: untrusted cuMemcpyHtoAAsync blocked during active sandbox session")) {
        return CUDA_ERROR_NOT_PERMITTED;
    }
    using FnT = CUresult (*)(CUarray, size_t, const void*, size_t, CUstream);
    static FnT real_fn = resolve_next<FnT>("cuMemcpyHtoAAsync_v2_ptsz");
    if (!real_fn) real_fn = resolve_next<FnT>("cuMemcpyHtoAAsync_v2");
    if (!real_fn) real_fn = resolve_next<FnT>("cuMemcpyHtoAAsync");
    return real_fn ? real_fn(dstArray, dstOffset, srcHost, ByteCount, hStream) : CUDA_ERROR_UNKNOWN;
}

KG_HOOK_EXPORT CUresult cuMemcpyAtoH(void* dstHost, CUarray srcArray, size_t srcOffset, size_t ByteCount) {
    if (deny_untrusted_vmm_or_ipc(__builtin_return_address(0), 0,
                                  "Fail-Closed: untrusted cuMemcpyAtoH blocked during active sandbox session")) {
        return CUDA_ERROR_NOT_PERMITTED;
    }
    using FnT = CUresult (*)(void*, CUarray, size_t, size_t);
    static FnT real_fn = resolve_next<FnT>("cuMemcpyAtoH_v2");
    if (!real_fn) real_fn = resolve_next<FnT>("cuMemcpyAtoH");
    return real_fn ? real_fn(dstHost, srcArray, srcOffset, ByteCount) : CUDA_ERROR_UNKNOWN;
}

KG_HOOK_EXPORT CUresult cuMemcpyAtoH_v2_ptds(void* dstHost, CUarray srcArray, size_t srcOffset, size_t ByteCount) {
    if (deny_untrusted_vmm_or_ipc(__builtin_return_address(0), 0,
                                  "Fail-Closed: untrusted cuMemcpyAtoH blocked during active sandbox session")) {
        return CUDA_ERROR_NOT_PERMITTED;
    }
    using FnT = CUresult (*)(void*, CUarray, size_t, size_t);
    static FnT real_fn = resolve_next<FnT>("cuMemcpyAtoH_v2_ptds");
    if (!real_fn) real_fn = resolve_next<FnT>("cuMemcpyAtoH_v2");
    if (!real_fn) real_fn = resolve_next<FnT>("cuMemcpyAtoH");
    return real_fn ? real_fn(dstHost, srcArray, srcOffset, ByteCount) : CUDA_ERROR_UNKNOWN;
}

KG_HOOK_EXPORT CUresult cuMemcpyAtoHAsync(void* dstHost, CUarray srcArray, size_t srcOffset, size_t ByteCount, CUstream hStream) {
    if (deny_untrusted_vmm_or_ipc(__builtin_return_address(0), 0,
                                  "Fail-Closed: untrusted cuMemcpyAtoHAsync blocked during active sandbox session")) {
        return CUDA_ERROR_NOT_PERMITTED;
    }
    using FnT = CUresult (*)(void*, CUarray, size_t, size_t, CUstream);
    static FnT real_fn = resolve_next<FnT>("cuMemcpyAtoHAsync_v2");
    if (!real_fn) real_fn = resolve_next<FnT>("cuMemcpyAtoHAsync");
    return real_fn ? real_fn(dstHost, srcArray, srcOffset, ByteCount, hStream) : CUDA_ERROR_UNKNOWN;
}

KG_HOOK_EXPORT CUresult cuMemcpyAtoHAsync_v2_ptsz(void* dstHost, CUarray srcArray, size_t srcOffset, size_t ByteCount, CUstream hStream) {
    if (deny_untrusted_vmm_or_ipc(__builtin_return_address(0), 0,
                                  "Fail-Closed: untrusted cuMemcpyAtoHAsync blocked during active sandbox session")) {
        return CUDA_ERROR_NOT_PERMITTED;
    }
    using FnT = CUresult (*)(void*, CUarray, size_t, size_t, CUstream);
    static FnT real_fn = resolve_next<FnT>("cuMemcpyAtoHAsync_v2_ptsz");
    if (!real_fn) real_fn = resolve_next<FnT>("cuMemcpyAtoHAsync_v2");
    if (!real_fn) real_fn = resolve_next<FnT>("cuMemcpyAtoHAsync");
    return real_fn ? real_fn(dstHost, srcArray, srcOffset, ByteCount, hStream) : CUDA_ERROR_UNKNOWN;
}

KG_HOOK_EXPORT CUresult cuMemcpyAtoA(CUarray dstArray, size_t dstOffset, CUarray srcArray, size_t srcOffset, size_t ByteCount) {
    if (deny_untrusted_vmm_or_ipc(__builtin_return_address(0), 0,
                                  "Fail-Closed: untrusted cuMemcpyAtoA blocked during active sandbox session")) {
        return CUDA_ERROR_NOT_PERMITTED;
    }
    using FnT = CUresult (*)(CUarray, size_t, CUarray, size_t, size_t);
    static FnT real_fn = resolve_next<FnT>("cuMemcpyAtoA_v2");
    if (!real_fn) real_fn = resolve_next<FnT>("cuMemcpyAtoA");
    return real_fn ? real_fn(dstArray, dstOffset, srcArray, srcOffset, ByteCount) : CUDA_ERROR_UNKNOWN;
}

KG_HOOK_EXPORT CUresult cuMemcpyAtoA_v2_ptds(CUarray dstArray, size_t dstOffset, CUarray srcArray, size_t srcOffset, size_t ByteCount) {
    if (deny_untrusted_vmm_or_ipc(__builtin_return_address(0), 0,
                                  "Fail-Closed: untrusted cuMemcpyAtoA blocked during active sandbox session")) {
        return CUDA_ERROR_NOT_PERMITTED;
    }
    using FnT = CUresult (*)(CUarray, size_t, CUarray, size_t, size_t);
    static FnT real_fn = resolve_next<FnT>("cuMemcpyAtoA_v2_ptds");
    if (!real_fn) real_fn = resolve_next<FnT>("cuMemcpyAtoA_v2");
    if (!real_fn) real_fn = resolve_next<FnT>("cuMemcpyAtoA");
    return real_fn ? real_fn(dstArray, dstOffset, srcArray, srcOffset, ByteCount) : CUDA_ERROR_UNKNOWN;
}

// Export unversioned v1 symbols alongside _v2 macros so direct dlsym("cuMemcpyDtoA") etc. hit our hooks
#ifdef cuIpcOpenMemHandle
#undef cuIpcOpenMemHandle
KG_HOOK_EXPORT CUresult cuIpcOpenMemHandle(CUdeviceptr* pdptr, CUipcMemHandle handle, unsigned int Flags) {
    return cuIpcOpenMemHandle_v2(pdptr, handle, Flags);
}
#endif
#ifdef cuMemcpyDtoA
#undef cuMemcpyDtoA
KG_HOOK_EXPORT CUresult cuMemcpyDtoA(CUarray dstArray, size_t dstOffset, CUdeviceptr srcDevice, size_t ByteCount) {
    return cuMemcpyDtoA_v2(dstArray, dstOffset, srcDevice, ByteCount);
}
#endif
#ifdef cuMemcpyAtoD
#undef cuMemcpyAtoD
KG_HOOK_EXPORT CUresult cuMemcpyAtoD(CUdeviceptr dstDevice, CUarray srcArray, size_t srcOffset, size_t ByteCount) {
    return cuMemcpyAtoD_v2(dstDevice, srcArray, srcOffset, ByteCount);
}
#endif
#ifdef cuMemcpyHtoA
#undef cuMemcpyHtoA
KG_HOOK_EXPORT CUresult cuMemcpyHtoA(CUarray dstArray, size_t dstOffset, const void* srcHost, size_t ByteCount) {
    return cuMemcpyHtoA_v2(dstArray, dstOffset, srcHost, ByteCount);
}
#endif
#ifdef cuMemcpyHtoAAsync
#undef cuMemcpyHtoAAsync
KG_HOOK_EXPORT CUresult cuMemcpyHtoAAsync(CUarray dstArray, size_t dstOffset, const void* srcHost, size_t ByteCount, CUstream hStream) {
    return cuMemcpyHtoAAsync_v2(dstArray, dstOffset, srcHost, ByteCount, hStream);
}
#endif
#ifdef cuMemcpyAtoH
#undef cuMemcpyAtoH
KG_HOOK_EXPORT CUresult cuMemcpyAtoH(void* dstHost, CUarray srcArray, size_t srcOffset, size_t ByteCount) {
    return cuMemcpyAtoH_v2(dstHost, srcArray, srcOffset, ByteCount);
}
#endif
#ifdef cuMemcpyAtoHAsync
#undef cuMemcpyAtoHAsync
KG_HOOK_EXPORT CUresult cuMemcpyAtoHAsync(void* dstHost, CUarray srcArray, size_t srcOffset, size_t ByteCount, CUstream hStream) {
    return cuMemcpyAtoHAsync_v2(dstHost, srcArray, srcOffset, ByteCount, hStream);
}
#endif
#ifdef cuMemcpyAtoA
#undef cuMemcpyAtoA
KG_HOOK_EXPORT CUresult cuMemcpyAtoA(CUarray dstArray, size_t dstOffset, CUarray srcArray, size_t srcOffset, size_t ByteCount) {
    return cuMemcpyAtoA_v2(dstArray, dstOffset, srcArray, srcOffset, ByteCount);
}
#endif

// CUDA Runtime Array transfer fail-closed gates
KG_HOOK_EXPORT int cudaMemcpyToArray(void* dst, size_t wOffset, size_t hOffset,
                                     const void* src, size_t count, int kind) {
    if (deny_untrusted_vmm_or_ipc(__builtin_return_address(0), 0,
                                  "Fail-Closed: cudaMemcpyToArray blocked during active sandbox session")) {
        return 1;
    }
    using FnT = int (*)(void*, size_t, size_t, const void*, size_t, int);
    static FnT real_fn = resolve_next<FnT>("cudaMemcpyToArray");
    return real_fn ? real_fn(dst, wOffset, hOffset, src, count, kind) : 1;
}

KG_HOOK_EXPORT int cudaMemcpyToArrayAsync(void* dst, size_t wOffset, size_t hOffset,
                                          const void* src, size_t count, int kind, void* stream) {
    if (deny_untrusted_vmm_or_ipc(__builtin_return_address(0), 0,
                                  "Fail-Closed: cudaMemcpyToArrayAsync blocked during active sandbox session")) {
        return 1;
    }
    using FnT = int (*)(void*, size_t, size_t, const void*, size_t, int, void*);
    static FnT real_fn = resolve_next<FnT>("cudaMemcpyToArrayAsync");
    return real_fn ? real_fn(dst, wOffset, hOffset, src, count, kind, stream) : 1;
}

KG_HOOK_EXPORT int cudaMemcpyFromArray(void* dst, const void* src, size_t wOffset, size_t hOffset,
                                       size_t count, int kind) {
    if (deny_untrusted_vmm_or_ipc(__builtin_return_address(0), 0,
                                  "Fail-Closed: cudaMemcpyFromArray blocked during active sandbox session")) {
        return 1;
    }
    using FnT = int (*)(void*, const void*, size_t, size_t, size_t, int);
    static FnT real_fn = resolve_next<FnT>("cudaMemcpyFromArray");
    return real_fn ? real_fn(dst, src, wOffset, hOffset, count, kind) : 1;
}

KG_HOOK_EXPORT int cudaMemcpyFromArrayAsync(void* dst, const void* src, size_t wOffset, size_t hOffset,
                                            size_t count, int kind, void* stream) {
    if (deny_untrusted_vmm_or_ipc(__builtin_return_address(0), 0,
                                  "Fail-Closed: cudaMemcpyFromArrayAsync blocked during active sandbox session")) {
        return 1;
    }
    using FnT = int (*)(void*, const void*, size_t, size_t, size_t, int, void*);
    static FnT real_fn = resolve_next<FnT>("cudaMemcpyFromArrayAsync");
    return real_fn ? real_fn(dst, src, wOffset, hOffset, count, kind, stream) : 1;
}

KG_HOOK_EXPORT int cudaMemcpy2DToArray(void* dst, size_t wOffset, size_t hOffset,
                                       const void* src, size_t spitch, size_t width, size_t height, int kind) {
    if (deny_untrusted_vmm_or_ipc(__builtin_return_address(0), 0,
                                  "Fail-Closed: cudaMemcpy2DToArray blocked during active sandbox session")) {
        return 1;
    }
    using FnT = int (*)(void*, size_t, size_t, const void*, size_t, size_t, size_t, int);
    static FnT real_fn = resolve_next<FnT>("cudaMemcpy2DToArray");
    return real_fn ? real_fn(dst, wOffset, hOffset, src, spitch, width, height, kind) : 1;
}

KG_HOOK_EXPORT int cudaMemcpy2DToArrayAsync(void* dst, size_t wOffset, size_t hOffset,
                                            const void* src, size_t spitch, size_t width, size_t height, int kind, void* stream) {
    if (deny_untrusted_vmm_or_ipc(__builtin_return_address(0), 0,
                                  "Fail-Closed: cudaMemcpy2DToArrayAsync blocked during active sandbox session")) {
        return 1;
    }
    using FnT = int (*)(void*, size_t, size_t, const void*, size_t, size_t, size_t, int, void*);
    static FnT real_fn = resolve_next<FnT>("cudaMemcpy2DToArrayAsync");
    return real_fn ? real_fn(dst, wOffset, hOffset, src, spitch, width, height, kind, stream) : 1;
}

KG_HOOK_EXPORT int cudaMemcpy2DFromArray(void* dst, size_t dpitch, const void* src,
                                         size_t wOffset, size_t hOffset, size_t width, size_t height, int kind) {
    if (deny_untrusted_vmm_or_ipc(__builtin_return_address(0), 0,
                                  "Fail-Closed: cudaMemcpy2DFromArray blocked during active sandbox session")) {
        return 1;
    }
    using FnT = int (*)(void*, size_t, const void*, size_t, size_t, size_t, size_t, int);
    static FnT real_fn = resolve_next<FnT>("cudaMemcpy2DFromArray");
    return real_fn ? real_fn(dst, dpitch, src, wOffset, hOffset, width, height, kind) : 1;
}

KG_HOOK_EXPORT int cudaMemcpy2DFromArrayAsync(void* dst, size_t dpitch, const void* src,
                                              size_t wOffset, size_t hOffset, size_t width, size_t height, int kind, void* stream) {
    if (deny_untrusted_vmm_or_ipc(__builtin_return_address(0), 0,
                                  "Fail-Closed: cudaMemcpy2DFromArrayAsync blocked during active sandbox session")) {
        return 1;
    }
    using FnT = int (*)(void*, size_t, const void*, size_t, size_t, size_t, size_t, int, void*);
    static FnT real_fn = resolve_next<FnT>("cudaMemcpy2DFromArrayAsync");
    return real_fn ? real_fn(dst, dpitch, src, wOffset, hOffset, width, height, kind, stream) : 1;
}

KG_HOOK_EXPORT int cudaMemcpyArrayToArray(void* dst, size_t wOffsetDst, size_t hOffsetDst,
                                          const void* src, size_t wOffsetSrc, size_t hOffsetSrc,
                                          size_t count, int kind) {
    if (deny_untrusted_vmm_or_ipc(__builtin_return_address(0), 0,
                                  "Fail-Closed: cudaMemcpyArrayToArray blocked during active sandbox session")) {
        return 1;
    }
    using FnT = int (*)(void*, size_t, size_t, const void*, size_t, size_t, size_t, int);
    static FnT real_fn = resolve_next<FnT>("cudaMemcpyArrayToArray");
    return real_fn ? real_fn(dst, wOffsetDst, hOffsetDst, src, wOffsetSrc, hOffsetSrc, count, kind) : 1;
}

KG_HOOK_EXPORT int cudaMemcpy2DArrayToArray(void* dst, size_t wOffsetDst, size_t hOffsetDst,
                                            const void* src, size_t wOffsetSrc, size_t hOffsetSrc,
                                            size_t width, size_t height, int kind) {
    if (deny_untrusted_vmm_or_ipc(__builtin_return_address(0), 0,
                                  "Fail-Closed: cudaMemcpy2DArrayToArray blocked during active sandbox session")) {
        return 1;
    }
    using FnT = int (*)(void*, size_t, size_t, const void*, size_t, size_t, size_t, size_t, int);
    static FnT real_fn = resolve_next<FnT>("cudaMemcpy2DArrayToArray");
    return real_fn ? real_fn(dst, wOffsetDst, hOffsetDst, src, wOffsetSrc, hOffsetSrc, width, height, kind) : 1;
}

} // extern "C"
