#pragma once

#include "kernelguard/driver_hook.hpp"
#include "kernelguard/ptx_rewriter.hpp"
#include "kernelguard/sandbox_runtime.hpp"

#include <cuda.h>
#include <dlfcn.h>
#include <driver_types.h>
#include <vector_types.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace kernelguard::interpose {

using TrackedGraphMemSpan = SandboxRuntime::TrackedGraphMemSpan;

struct KgCudaLaunchConfig {
    dim3 gridDim;
    dim3 blockDim;
    size_t dynamicSmemBytes;
    void* stream;
    void* attrs;
    unsigned int numAttrs;
};

struct PatchedDriverLaunchArgs {
    bool patched = false;
    bool use_extra = false;
    bool need_audit = false;
    bool owned_by_graph = false;
    uint64_t eff_ctx = 0;
    uint32_t smem_bytes = 0;
    uint32_t entry_static_smem_bytes = 0;
    std::vector<uint64_t> param_ptrs;
    std::vector<void*> params_vec;
    std::vector<uint8_t> extra_buf;
    size_t extra_buf_size = 0;
    void* extra_arr[5] = {nullptr, nullptr, nullptr, nullptr, nullptr};
};

struct ScopedThreadCounter {
    int& ref;
    explicit ScopedThreadCounter(int& r) : ref(r) { ++ref; }
    ~ScopedThreadCounter() { --ref; }
};

// Shared thread-local re-entrancy & verified-CUBIN state (defined in hook_control.cpp)
extern thread_local int t_in_hook;
extern thread_local int t_allow_verified_cubin;
extern thread_local int t_in_cudart_graph_launch;
extern thread_local int t_in_cudart_graph_exec_child;

// Shared symbol resolution and caller-trust checks (defined in hook_control.cpp)
void* resolve_next_raw(const char* sym);

template <typename FnT>
inline FnT resolve_next(const char* sym) {
    return reinterpret_cast<FnT>(resolve_next_raw(sym));
}

template <typename FnT>
inline FnT resolve_next_sym(const char* sym) {
    return resolve_next<FnT>(sym);
}

void refresh_trusted_elf_snapshot();
bool is_trusted_system_cuda_caller(void* ret_addr, bool allow_cudart = true);

// Overflow-safe arithmetic helpers
inline bool safe_mul_u64(uint64_t a, uint64_t b, uint64_t& out) {
    if (a != 0 && b > (std::numeric_limits<uint64_t>::max() / a)) return false;
    out = a * b;
    return true;
}

inline bool safe_add_u64(uint64_t a, uint64_t b, uint64_t& out) {
    if (a > (std::numeric_limits<uint64_t>::max() - b)) return false;
    out = a + b;
    return true;
}

inline LaunchDims to_launch_dims(dim3 g, dim3 b, size_t smem) {
    return LaunchDims{g.x, g.y, g.z, b.x, b.y, b.z, static_cast<uint32_t>(smem)};
}

// Unified Driver API ExtraParam patcher (defined in hook_module_launch.cpp)
CUresult build_patched_driver_launch(uint64_t fn_handle,
                                     unsigned int sharedMemBytes,
                                     CUstream hStream,
                                     void** kernelParams,
                                     void** extra,
                                     PatchedDriverLaunchArgs& out,
                                     bool for_explicit_graph = false);

// Shared DMA / Memset span validation helpers (defined in hook_memory_dma.cpp)
void maybe_record_captured_mem_spans(void* stream, const std::vector<TrackedGraphMemSpan>& spans);

bool validate_cu_memcpy2d(const CUDA_MEMCPY2D* p,
                          std::vector<TrackedGraphMemSpan>* out_spans = nullptr);

template <typename Memcpy3DT>
inline bool validate_cu_memcpy3d(const Memcpy3DT* p,
                                 std::vector<TrackedGraphMemSpan>* out_spans = nullptr) {
    if (out_spans) out_spans->clear();
    if (!p) return true;
    auto& rt = SandboxRuntime::instance();
    if (p->Depth == 0 || p->Height == 0 || p->WidthInBytes == 0) return true;
    auto calc_bounds = [&](CUdeviceptr base_dev,
                           size_t x_in_bytes,
                           size_t y_off,
                           size_t z_off,
                           size_t pitch,
                           size_t height_stride,
                           uint64_t& out_start_addr,
                           uint64_t& out_span) -> bool {
        if (pitch != 0 && pitch < p->WidthInBytes &&
            (p->Height > 1 || p->Depth > 1 || y_off > 0 || z_off > 0)) {
            return false;
        }
        if (height_stride != 0 && height_stride < p->Height && (p->Depth > 1 || z_off > 0)) {
            return false;
        }
        const uint64_t ep = std::max<uint64_t>(pitch, p->WidthInBytes);
        const uint64_t eh = std::max<uint64_t>(height_stride, p->Height);
        uint64_t plane = 0;
        if (!safe_mul_u64(ep, eh, plane)) return false;

        uint64_t z_bytes = 0, y_bytes = 0, start_off = 0;
        if (!safe_mul_u64(z_off, plane, z_bytes)) return false;
        if (!safe_mul_u64(y_off, ep, y_bytes)) return false;
        if (!safe_add_u64(z_bytes, y_bytes, start_off)) return false;
        if (!safe_add_u64(start_off, x_in_bytes, start_off)) return false;

        uint64_t d_off = 0, h_off = 0, total = 0;
        if (!safe_mul_u64(p->Depth - 1, plane, d_off)) return false;
        if (!safe_mul_u64(p->Height - 1, ep, h_off)) return false;
        if (!safe_add_u64(d_off, h_off, total)) return false;
        if (!safe_add_u64(total, p->WidthInBytes, out_span)) return false;

        uint64_t end_addr = 0;
        if (!safe_add_u64(static_cast<uint64_t>(base_dev), start_off, out_start_addr)) return false;
        if (!safe_add_u64(out_start_addr, out_span, end_addr)) return false;
        (void)end_addr;
        return true;
    };
    if (rt.is_enabled() && rt.session_active() &&
        (p->dstMemoryType == CU_MEMORYTYPE_ARRAY || p->srcMemoryType == CU_MEMORYTYPE_ARRAY)) {
        rt.record_session_fault(KG_FAULT_REWARD_TAMPER, 0,
                                "Fail-Closed: CU_MEMORYTYPE_ARRAY 3D copy blocked during active sandbox session");
        return false;
    }
    if (p->dstMemoryType == CU_MEMORYTYPE_DEVICE || p->dstMemoryType == CU_MEMORYTYPE_UNIFIED) {
        uint64_t start_addr = 0, span = 0;
        if (!calc_bounds(p->dstDevice, p->dstXInBytes, p->dstY, p->dstZ,
                         p->dstPitch, p->dstHeight, start_addr, span)) {
            return false;
        }
        if (out_spans) out_spans->push_back(TrackedGraphMemSpan{start_addr, static_cast<size_t>(span), true});
        if (!rt.validate_host_mem_write(start_addr, static_cast<size_t>(span))) return false;
    }
    if (p->srcMemoryType == CU_MEMORYTYPE_DEVICE || p->srcMemoryType == CU_MEMORYTYPE_UNIFIED) {
        uint64_t start_addr = 0, span = 0;
        if (!calc_bounds(p->srcDevice, p->srcXInBytes, p->srcY, p->srcZ,
                         p->srcPitch, p->srcHeight, start_addr, span)) {
            return false;
        }
        if (out_spans) out_spans->push_back(TrackedGraphMemSpan{start_addr, static_cast<size_t>(span), false});
        if (!rt.validate_host_mem_read(start_addr, static_cast<size_t>(span))) return false;
    }
    return true;
}

bool validate_cu_memset_d2d(CUdeviceptr dstDevice,
                            size_t dstPitch,
                            size_t widthElems,
                            size_t elemBytes,
                            size_t height,
                            std::vector<TrackedGraphMemSpan>* out_spans = nullptr);

template <typename MemsetParamsT>
inline bool validate_cu_memset_node_params(const MemsetParamsT* p,
                                           std::vector<TrackedGraphMemSpan>* out_spans = nullptr) {
    if (out_spans) out_spans->clear();
    if (!p) return true;
    return validate_cu_memset_d2d(p->dst, p->pitch, p->width, p->elementSize, p->height, out_spans);
}

template <typename CudaMemsetParamsT>
inline bool validate_cuda_memset_node_params(const CudaMemsetParamsT* p,
                                             std::vector<TrackedGraphMemSpan>* out_spans = nullptr) {
    if (out_spans) out_spans->clear();
    if (!p) return true;
    return validate_cu_memset_d2d(reinterpret_cast<CUdeviceptr>(p->dst), p->pitch,
                                  p->width, p->elementSize, p->height, out_spans);
}

bool validate_cu_batch_mem_ops(unsigned int count,
                               const CUstreamBatchMemOpParams* paramArray,
                               std::vector<TrackedGraphMemSpan>* out_spans = nullptr);

bool validate_cuda_memcpy_1d(void* dst,
                             const void* src,
                             size_t count,
                             int kind,
                             std::vector<TrackedGraphMemSpan>* out_spans = nullptr);

bool validate_cuda_memset3d(struct cudaPitchedPtr pitchedDevPtr,
                            struct cudaExtent extent,
                            std::vector<TrackedGraphMemSpan>* out_spans = nullptr);

bool validate_cuda_memcpy3d(const struct cudaMemcpy3DParms* p,
                            std::vector<TrackedGraphMemSpan>* out_spans = nullptr);

bool validate_cuda_memcpy3d_peer(const struct cudaMemcpy3DPeerParms* p,
                                 std::vector<TrackedGraphMemSpan>* out_spans = nullptr);

// O(1) Driver API dispatch lookup (defined in hook_dispatch_table.cpp)
void* lookup_interposed_driver_sym(const char* symbol, int cudaVersion, uint64_t flags = 0);

} // namespace kernelguard::interpose
