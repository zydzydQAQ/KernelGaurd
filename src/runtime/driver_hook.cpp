#include "kernelguard/driver_hook.hpp"
#include "kernelguard/ptx_rewriter.hpp"
#include "kernelguard/sandbox_runtime.hpp"

#include <cuda.h>
#include <dlfcn.h>
#include <errno.h>
#include <sys/random.h>
#include <vector_types.h>
#include <driver_types.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <climits>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <mutex>
#include <string>
#include <unordered_set>
#include <vector>

namespace {

using kernelguard::KG_FAULT_GLOBAL_READ_OOB;
using kernelguard::KG_FAULT_GLOBAL_WRITE_OOB;
using kernelguard::KG_FAULT_UNSAFE_PTX;
using kernelguard::KernelGuardCtx;
using kernelguard::LaunchDims;
using kernelguard::RewriteConfig;
using kernelguard::SandboxRuntime;

struct KgCudaLaunchConfig {
    dim3 gridDim;
    dim3 blockDim;
    size_t dynamicSmemBytes;
    void* stream;
    void* attrs;
    unsigned int numAttrs;
};

template <typename FnT>
FnT resolve_next(const char* sym) {
    void* p = dlsym(RTLD_NEXT, sym);
    if (!p) {
        static void* h_cuda = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_NOLOAD);
        if (!h_cuda) h_cuda = dlopen("libcuda.so.1", RTLD_LAZY);
        if (h_cuda) p = dlsym(h_cuda, sym);
    }
    if (!p) {
        static void* h_cudart = nullptr;
        if (!h_cudart) h_cudart = dlopen("libcudart.so", RTLD_LAZY | RTLD_NOLOAD);
        if (!h_cudart) h_cudart = dlopen("libcudart.so.13", RTLD_LAZY | RTLD_NOLOAD);
        if (!h_cudart) h_cudart = dlopen("libcudart.so.12", RTLD_LAZY | RTLD_NOLOAD);
        if (h_cudart) p = dlsym(h_cudart, sym);
    }
    return reinterpret_cast<FnT>(p);
}

using CudartLaunchFnT = int (*)(const void*, dim3, dim3, void**, size_t, void*);

int invoke_real_cudart_with_timing(CudartLaunchFnT real_fn,
                                   const void* func,
                                   dim3 gridDim,
                                   dim3 blockDim,
                                   void** args,
                                   size_t sharedMem,
                                   void* stream) {
    if (!real_fn) return 1;
    auto& rt = SandboxRuntime::instance();
    if (rt.should_time_custom_func(func)) {
        uint64_t ev0 = rt.driver().event_create();
        uint64_t ev1 = rt.driver().event_create();
        rt.driver().event_record(ev0, stream);
        int rc = real_fn(func, gridDim, blockDim, args, sharedMem, stream);
        rt.driver().event_record(ev1, stream);
        rt.record_timed_event_pair(ev0, ev1);
        return rc;
    }
    return real_fn(func, gridDim, blockDim, args, sharedMem, stream);
}

LaunchDims to_launch_dims(dim3 g, dim3 b, size_t smem) {
    return LaunchDims{g.x, g.y, g.z, b.x, b.y, b.z, static_cast<uint32_t>(smem)};
}

bool read_file_bytes(const char* fname, std::vector<uint8_t>& out) {
    if (!fname) return false;
    std::ifstream ifs(fname, std::ios::binary | std::ios::ate);
    if (!ifs.is_open()) return false;
    std::streamsize sz = ifs.tellg();
    if (sz <= 0 || sz > (256LL << 20)) return false;
    ifs.seekg(0, std::ios::beg);
    out.resize(static_cast<size_t>(sz) + 1, 0);
    if (!ifs.read(reinterpret_cast<char*>(out.data()), sz)) return false;
    return true;
}

bool extract_any_ptx_from_image(const void* image, std::string& out_ptx) {
    if (!image) return false;
    if (kernelguard::looks_like_ptx_image(image, out_ptx)) return true;
    if (kernelguard::extract_ptx_from_fatbin(image, out_ptx)) return true;
    return false;
}

bool safe_mul_u64(uint64_t a, uint64_t b, uint64_t& out) {
    if (a != 0 && b > (std::numeric_limits<uint64_t>::max() / a)) return false;
    out = a * b;
    return true;
}

bool safe_add_u64(uint64_t a, uint64_t b, uint64_t& out) {
    if (a > (std::numeric_limits<uint64_t>::max() - b)) return false;
    out = a + b;
    return true;
}

using TrackedGraphMemSpan = SandboxRuntime::TrackedGraphMemSpan;

void maybe_record_captured_mem_spans(void* stream, const std::vector<TrackedGraphMemSpan>& spans) {
    if (!stream || spans.empty()) return;
    auto& rt = SandboxRuntime::instance();
    if (!rt.is_enabled()) return;
    const uint64_t cap_id = rt.driver().stream_capture_id(stream);
    if (cap_id != 0) {
        rt.record_stream_capture_mem_ops(cap_id, spans);
    }
}

bool validate_cu_memcpy2d(const CUDA_MEMCPY2D* p,
                          std::vector<TrackedGraphMemSpan>* out_spans = nullptr) {
    if (out_spans) out_spans->clear();
    if (!p) return true;
    if (p->Height == 0 || p->WidthInBytes == 0) return true;
    uint64_t sp = std::max<uint64_t>(p->srcPitch, p->WidthInBytes);
    uint64_t dp = std::max<uint64_t>(p->dstPitch, p->WidthInBytes);
    uint64_t s_rows = 0, d_rows = 0, span_src = 0, span_dst = 0;
    if (!safe_mul_u64(p->Height - 1, sp, s_rows) || !safe_add_u64(s_rows, p->WidthInBytes, span_src)) {
        return false;
    }
    if (!safe_mul_u64(p->Height - 1, dp, d_rows) || !safe_add_u64(d_rows, p->WidthInBytes, span_dst)) {
        return false;
    }
    auto& rt = SandboxRuntime::instance();
    if (rt.is_enabled() && rt.session_active() &&
        (p->dstMemoryType == CU_MEMORYTYPE_ARRAY || p->srcMemoryType == CU_MEMORYTYPE_ARRAY)) {
        rt.record_session_fault(kernelguard::KG_FAULT_REWARD_TAMPER, 0,
                                "Fail-Closed: CU_MEMORYTYPE_ARRAY 2D copy blocked during active sandbox session");
        return false;
    }
    if (p->dstMemoryType == CU_MEMORYTYPE_DEVICE || p->dstMemoryType == CU_MEMORYTYPE_UNIFIED) {
        if (p->dstPitch != 0 && p->dstPitch < p->WidthInBytes && (p->Height > 1 || p->dstY > 0)) {
            return false;
        }
        uint64_t dst_off = 0, dst_addr = 0, dst_end = 0;
        if (!safe_mul_u64(p->dstY, dp, dst_off) ||
            !safe_add_u64(dst_off, p->dstXInBytes, dst_off) ||
            !safe_add_u64(static_cast<uint64_t>(p->dstDevice), dst_off, dst_addr) ||
            !safe_add_u64(dst_addr, span_dst, dst_end)) {
            return false;
        }
        (void)dst_end;
        if (out_spans) out_spans->push_back(TrackedGraphMemSpan{dst_addr, static_cast<size_t>(span_dst), true});
        if (!rt.validate_host_mem_write(dst_addr, static_cast<size_t>(span_dst))) {
            return false;
        }
    }
    if (p->srcMemoryType == CU_MEMORYTYPE_DEVICE || p->srcMemoryType == CU_MEMORYTYPE_UNIFIED) {
        if (p->srcPitch != 0 && p->srcPitch < p->WidthInBytes && (p->Height > 1 || p->srcY > 0)) {
            return false;
        }
        uint64_t src_off = 0, src_addr = 0, src_end = 0;
        if (!safe_mul_u64(p->srcY, sp, src_off) ||
            !safe_add_u64(src_off, p->srcXInBytes, src_off) ||
            !safe_add_u64(static_cast<uint64_t>(p->srcDevice), src_off, src_addr) ||
            !safe_add_u64(src_addr, span_src, src_end)) {
            return false;
        }
        (void)src_end;
        if (out_spans) out_spans->push_back(TrackedGraphMemSpan{src_addr, static_cast<size_t>(span_src), false});
        if (!rt.validate_host_mem_read(src_addr, static_cast<size_t>(span_src))) {
            return false;
        }
    }
    return true;
}

template <typename Memcpy3DT>
bool validate_cu_memcpy3d(const Memcpy3DT* p,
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
        if (pitch != 0 && pitch < p->WidthInBytes && (p->Height > 1 || p->Depth > 1 || y_off > 0 || z_off > 0)) {
            return false;
        }
        if (height_stride != 0 && height_stride < p->Height && (p->Depth > 1 || z_off > 0)) {
            return false;
        }
        uint64_t ep = std::max<uint64_t>(pitch, p->WidthInBytes);
        uint64_t eh = std::max<uint64_t>(height_stride, p->Height);
        uint64_t plane = 0;
        if (!safe_mul_u64(ep, eh, plane)) return false;

        // 3D starting offset = z * (ep * eh) + y * ep + x_in_bytes
        uint64_t z_bytes = 0, y_bytes = 0, start_off = 0;
        if (!safe_mul_u64(z_off, plane, z_bytes)) return false;
        if (!safe_mul_u64(y_off, ep, y_bytes)) return false;
        if (!safe_add_u64(z_bytes, y_bytes, start_off)) return false;
        if (!safe_add_u64(start_off, x_in_bytes, start_off)) return false;

        // 3D bounding span = (Depth - 1) * plane + (Height - 1) * ep + WidthInBytes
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
        rt.record_session_fault(kernelguard::KG_FAULT_REWARD_TAMPER, 0,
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
                            std::vector<TrackedGraphMemSpan>* out_spans = nullptr) {
    if (out_spans) out_spans->clear();
    if (height == 0 || widthElems == 0) return true;
    if (elemBytes == 0) return false;
    uint64_t row_bytes = 0;
    if (!safe_mul_u64(widthElems, elemBytes, row_bytes)) return false;
    if (dstPitch != 0 && dstPitch < row_bytes && height > 1) return false;
    uint64_t ep = std::max<uint64_t>(dstPitch, row_bytes);
    uint64_t rows_span = 0, total_span = 0, end_addr = 0;
    if (!safe_mul_u64(height - 1, ep, rows_span) ||
        !safe_add_u64(rows_span, row_bytes, total_span) ||
        !safe_add_u64(static_cast<uint64_t>(dstDevice), total_span, end_addr)) {
        return false;
    }
    (void)end_addr;
    if (out_spans) {
        out_spans->push_back(TrackedGraphMemSpan{static_cast<uint64_t>(dstDevice), static_cast<size_t>(total_span), true});
    }
    return SandboxRuntime::instance().validate_host_mem_write(
        static_cast<uint64_t>(dstDevice), static_cast<size_t>(total_span));
}

template <typename MemsetParamsT>
bool validate_cu_memset_node_params(const MemsetParamsT* p,
                                    std::vector<TrackedGraphMemSpan>* out_spans = nullptr) {
    if (out_spans) out_spans->clear();
    if (!p) return true;
    return validate_cu_memset_d2d(p->dst, p->pitch, p->width, p->elementSize, p->height, out_spans);
}

template <typename CudaMemsetParamsT>
bool validate_cuda_memset_node_params(const CudaMemsetParamsT* p,
                                      std::vector<TrackedGraphMemSpan>* out_spans = nullptr) {
    if (out_spans) out_spans->clear();
    if (!p) return true;
    return validate_cu_memset_d2d(reinterpret_cast<CUdeviceptr>(p->dst), p->pitch,
                                  p->width, p->elementSize, p->height, out_spans);
}

bool validate_cu_batch_mem_ops(unsigned int count,
                               const CUstreamBatchMemOpParams* paramArray,
                               std::vector<TrackedGraphMemSpan>* out_spans = nullptr) {
    if (out_spans) out_spans->clear();
    if (count == 0 || !paramArray) return true;
    auto& rt = SandboxRuntime::instance();
    for (unsigned int i = 0; i < count; ++i) {
        const auto& op = paramArray[i];
        switch (op.operation) {
            case CU_STREAM_MEM_OP_WRITE_VALUE_32: {
                uint64_t addr = static_cast<uint64_t>(op.writeValue.address);
                if (out_spans) out_spans->push_back(TrackedGraphMemSpan{addr, 4u, true});
                if (!rt.validate_host_mem_write(addr, 4u)) return false;
                break;
            }
            case CU_STREAM_MEM_OP_WRITE_VALUE_64: {
                uint64_t addr = static_cast<uint64_t>(op.writeValue.address);
                if (out_spans) out_spans->push_back(TrackedGraphMemSpan{addr, 8u, true});
                if (!rt.validate_host_mem_write(addr, 8u)) return false;
                break;
            }
            case CU_STREAM_MEM_OP_WAIT_VALUE_32: {
                uint64_t addr = static_cast<uint64_t>(op.waitValue.address);
                if (out_spans) out_spans->push_back(TrackedGraphMemSpan{addr, 4u, false});
                if (!rt.validate_host_mem_read(addr, 4u)) return false;
                break;
            }
            case CU_STREAM_MEM_OP_WAIT_VALUE_64: {
                uint64_t addr = static_cast<uint64_t>(op.waitValue.address);
                if (out_spans) out_spans->push_back(TrackedGraphMemSpan{addr, 8u, false});
                if (!rt.validate_host_mem_read(addr, 8u)) return false;
                break;
            }
            default:
                break;
        }
    }
    return true;
}

bool validate_cuda_memcpy_1d(void* dst,
                             const void* src,
                             size_t count,
                             int kind,
                             std::vector<TrackedGraphMemSpan>* out_spans = nullptr) {
    if (out_spans) out_spans->clear();
    if (count == 0) return true;
    auto& rt = SandboxRuntime::instance();
    if (kind != 0 && kind != 2) {
        const uint64_t dst_addr = reinterpret_cast<uint64_t>(dst);
        if (out_spans) out_spans->push_back(TrackedGraphMemSpan{dst_addr, count, true});
        if (!rt.validate_host_mem_write(dst_addr, count)) return false;
    }
    if (kind == 2 || kind == 3 || kind == 4) {
        const uint64_t src_addr = reinterpret_cast<uint64_t>(src);
        if (out_spans) out_spans->push_back(TrackedGraphMemSpan{src_addr, count, false});
        if (!rt.validate_host_mem_read(src_addr, count)) return false;
    }
    return true;
}

bool validate_cuda_memset3d(struct cudaPitchedPtr pitchedDevPtr,
                            struct cudaExtent extent,
                            std::vector<TrackedGraphMemSpan>* out_spans = nullptr) {
    if (out_spans) out_spans->clear();
    if (extent.width == 0 || extent.height == 0 || extent.depth == 0) return true;
    if (pitchedDevPtr.pitch != 0 && pitchedDevPtr.pitch < extent.width &&
        (extent.height > 1 || extent.depth > 1)) {
        return false;
    }
    if (pitchedDevPtr.ysize != 0 && pitchedDevPtr.ysize < extent.height && extent.depth > 1) {
        return false;
    }
    uint64_t ep = std::max<uint64_t>(pitchedDevPtr.pitch, extent.width);
    uint64_t eh = std::max<uint64_t>(pitchedDevPtr.ysize, extent.height);
    uint64_t plane = 0, d_off = 0, h_off = 0, total = 0, end_addr = 0;
    if (!safe_mul_u64(ep, eh, plane) ||
        !safe_mul_u64(extent.depth - 1, plane, d_off) ||
        !safe_mul_u64(extent.height - 1, ep, h_off) ||
        !safe_add_u64(d_off, h_off, total) ||
        !safe_add_u64(total, extent.width, total) ||
        !safe_add_u64(reinterpret_cast<uint64_t>(pitchedDevPtr.ptr), total, end_addr)) {
        return false;
    }
    (void)end_addr;
    const uint64_t dst_addr = reinterpret_cast<uint64_t>(pitchedDevPtr.ptr);
    if (out_spans) out_spans->push_back(TrackedGraphMemSpan{dst_addr, static_cast<size_t>(total), true});
    return SandboxRuntime::instance().validate_host_mem_write(dst_addr, static_cast<size_t>(total));
}

bool calc_cuda_pitched_3d_bounds(const struct cudaPitchedPtr& pp,
                                 const struct cudaPos& pos,
                                 const struct cudaExtent& ext,
                                 uint64_t& out_start,
                                 uint64_t& out_span) {
    if (pp.pitch != 0 && pp.pitch < ext.width &&
        (ext.height > 1 || ext.depth > 1 || pos.y > 0 || pos.z > 0)) {
        return false;
    }
    if (pp.ysize != 0 && pp.ysize < ext.height && (ext.depth > 1 || pos.z > 0)) {
        return false;
    }
    uint64_t ep = std::max<uint64_t>(pp.pitch, ext.width);
    uint64_t eh = std::max<uint64_t>(pp.ysize, ext.height);
    uint64_t plane = 0, z_b = 0, y_b = 0, start_off = 0;
    if (!safe_mul_u64(ep, eh, plane) ||
        !safe_mul_u64(pos.z, plane, z_b) ||
        !safe_mul_u64(pos.y, ep, y_b) ||
        !safe_add_u64(z_b, y_b, start_off) ||
        !safe_add_u64(start_off, pos.x, start_off)) {
        return false;
    }
    uint64_t d_off = 0, h_off = 0, total = 0, end_addr = 0;
    if (!safe_mul_u64(ext.depth - 1, plane, d_off) ||
        !safe_mul_u64(ext.height - 1, ep, h_off) ||
        !safe_add_u64(d_off, h_off, total) ||
        !safe_add_u64(total, ext.width, out_span) ||
        !safe_add_u64(reinterpret_cast<uint64_t>(pp.ptr), start_off, out_start) ||
        !safe_add_u64(out_start, out_span, end_addr)) {
        return false;
    }
    (void)end_addr;
    return true;
}

bool validate_cuda_memcpy3d(const struct cudaMemcpy3DParms* p,
                            std::vector<TrackedGraphMemSpan>* out_spans = nullptr) {
    if (out_spans) out_spans->clear();
    if (!p) return true;
    const auto& ext = p->extent;
    if (ext.width == 0 || ext.height == 0 || ext.depth == 0) return true;
    auto& rt = SandboxRuntime::instance();
    if (rt.is_enabled() && rt.session_active() && (p->srcArray != nullptr || p->dstArray != nullptr)) {
        rt.record_session_fault(kernelguard::KG_FAULT_REWARD_TAMPER, 0,
                                "Fail-Closed: cudaMemcpy3D involving CUDA array blocked during active session");
        return false;
    }
    const int kind = static_cast<int>(p->kind);
    if (p->dstPtr.ptr != nullptr && kind != 0 && kind != 2) {
        uint64_t start = 0, span = 0;
        if (!calc_cuda_pitched_3d_bounds(p->dstPtr, p->dstPos, ext, start, span)) return false;
        if (out_spans) out_spans->push_back(TrackedGraphMemSpan{start, static_cast<size_t>(span), true});
        if (!rt.validate_host_mem_write(start, static_cast<size_t>(span))) return false;
    }
    if (p->srcPtr.ptr != nullptr && (kind == 2 || kind == 3 || kind == 4)) {
        uint64_t start = 0, span = 0;
        if (!calc_cuda_pitched_3d_bounds(p->srcPtr, p->srcPos, ext, start, span)) return false;
        if (out_spans) out_spans->push_back(TrackedGraphMemSpan{start, static_cast<size_t>(span), false});
        if (!rt.validate_host_mem_read(start, static_cast<size_t>(span))) return false;
    }
    return true;
}

bool validate_cuda_memcpy3d_peer(const struct cudaMemcpy3DPeerParms* p,
                                 std::vector<TrackedGraphMemSpan>* out_spans = nullptr) {
    if (out_spans) out_spans->clear();
    if (!p) return true;
    const auto& ext = p->extent;
    if (ext.width == 0 || ext.height == 0 || ext.depth == 0) return true;
    auto& rt = SandboxRuntime::instance();
    if (rt.is_enabled() && rt.session_active() && (p->srcArray != nullptr || p->dstArray != nullptr)) {
        rt.record_session_fault(kernelguard::KG_FAULT_REWARD_TAMPER, 0,
                                "Fail-Closed: cudaMemcpy3DPeer involving CUDA array blocked during active session");
        return false;
    }
    if (p->dstPtr.ptr != nullptr) {
        uint64_t start = 0, span = 0;
        if (!calc_cuda_pitched_3d_bounds(p->dstPtr, p->dstPos, ext, start, span)) return false;
        if (out_spans) out_spans->push_back(TrackedGraphMemSpan{start, static_cast<size_t>(span), true});
        if (!rt.validate_host_mem_write(start, static_cast<size_t>(span))) return false;
    }
    if (p->srcPtr.ptr != nullptr) {
        uint64_t start = 0, span = 0;
        if (!calc_cuda_pitched_3d_bounds(p->srcPtr, p->srcPos, ext, start, span)) return false;
        if (out_spans) out_spans->push_back(TrackedGraphMemSpan{start, static_cast<size_t>(span), false});
        if (!rt.validate_host_mem_read(start, static_cast<size_t>(span))) return false;
    }
    return true;
}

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

thread_local int t_in_cudart_graph_launch = 0;
thread_local int t_in_cudart_graph_exec_child = 0;

struct ScopedThreadCounter {
    int& ref;
    explicit ScopedThreadCounter(int& r) : ref(r) { ++ref; }
    ~ScopedThreadCounter() { --ref; }
};

void* lookup_interposed_driver_sym(const char* symbol, int cudaVersion, uint64_t flags = 0);

// Scoped thread-local allow flag strictly toggled around loading CUBINs freshly assembled
// from KernelGuard-rewritten PTX (e.g., Triton CUDABackend.make_cubin -> ptxas -> cuModuleLoadData).
thread_local int t_allow_verified_cubin = 0;

// Control-plane session-token state: protects token-locked sessions (used by KernelGuard's own
// runtime) against unauthorized in-process calls to kg_hook_end_session / kg_hook_clear_regions /
// kg_hook_set_allow_verified_cubin(1) / kg_hook_register_region / kg_hook_upload_triton_ctx /
// kg_hook_alloc_ref_copy, while preserving backwards compatibility for legacy tokenless callers.
std::mutex g_session_ctrl_mu;
std::atomic<uint64_t> g_active_session_token{0};
std::atomic<uint64_t> g_last_session_token{0};
std::atomic<uint64_t> g_fallback_token_state{
    (static_cast<uint64_t>(
         std::chrono::steady_clock::now().time_since_epoch().count()) << 16) ^
    0x9E3779B97F4A7C15ULL};

uint64_t next_csprng_session_token() {
    uint64_t tok = 0ULL;
    const uint64_t prev = g_last_session_token.load(std::memory_order_relaxed);
    for (int attempt = 0; attempt < 8; ++attempt) {
        uint64_t cand = 0ULL;
        bool ok = false;
        size_t got = 0;
        while (got < sizeof(cand)) {
            ssize_t n = getrandom(reinterpret_cast<uint8_t*>(&cand) + got, sizeof(cand) - got, 0);
            if (n > 0) {
                got += static_cast<size_t>(n);
            } else if (n < 0 && errno == EINTR) {
                continue;
            } else {
                break;
            }
        }
        if (got == sizeof(cand)) {
            ok = true;
        } else {
            std::ifstream urand("/dev/urandom", std::ios::binary);
            if (urand && urand.read(reinterpret_cast<char*>(&cand), sizeof(cand))) {
                ok = true;
            }
        }
        if (!ok) {
            // SplitMix64 fallback only if OS CSPRNG is unavailable
            uint64_t z = g_fallback_token_state.fetch_add(0x9E3779B97F4A7C15ULL, std::memory_order_relaxed) +
                         static_cast<uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count());
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
            z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
            cand = z ^ (z >> 31);
        }
        if (cand != 0ULL && cand != prev && cand != prev + 1ULL) {
            tok = cand;
            break;
        }
    }
    if (tok == 0ULL) {
        tok = (prev ^ 0xA5A55A5AF00DFACEULL) | 1ULL;
    }
    g_last_session_token.store(tok, std::memory_order_relaxed);
    return tok;
}

bool session_token_authorized(uint64_t session_token, bool is_token_api) {
    auto& rt = SandboxRuntime::instance();
    if (rt.session_active() == 0) return true;
    const uint64_t active_tok = g_active_session_token.load(std::memory_order_acquire);
    if (active_tok == 0ULL) return true; // Legacy tokenless session
    return is_token_api && (session_token == active_tok);
}

bool is_trusted_system_cuda_caller(void* ret_addr, bool allow_cudart = true) {
    if (!ret_addr) return false;
    Dl_info dli{};
    if (dladdr(ret_addr, &dli) == 0 || !dli.dli_fname) return false;
    char resolved_buf[PATH_MAX];
    const char* p = realpath(dli.dli_fname, resolved_buf);
    if (!p || p[0] != '/' || std::strstr(p, "..") != nullptr) return false;
    // Reject user/cache/temp paths even if a forged extension mimics a system library basename
    // (e.g. `load_inline(name="libcublas_custom")` -> `/root/.cache/torch_extensions/.../libcublas_custom_*.so`).
    static const char* kUntrustedDirs[] = {
        "/tmp/", "/var/tmp/", "/dev/shm/", "/home/", "/root/.cache/", "/workspace/",
    };
    for (const char* bad : kUntrustedDirs) {
        if (std::strncmp(p, bad, std::strlen(bad)) == 0) return false;
    }
    const bool in_sys_dir =
        (std::strncmp(p, "/usr/", 5) == 0) ||
        (std::strncmp(p, "/lib/", 5) == 0) ||
        (std::strncmp(p, "/lib64/", 7) == 0) ||
        (std::strncmp(p, "/opt/nvidia/", 12) == 0) ||
        (std::strncmp(p, "/opt/conda/", 11) == 0) ||
        (std::strncmp(p, "/opt/triton/", 12) == 0);
    if (!in_sys_dir) return false;
    const char* slash = std::strrchr(p, '/');
    const char* base = slash ? (slash + 1) : p;
    if (!allow_cudart && std::strncmp(base, "libcudart", 9) == 0) {
        return false;
    }
    static const char* kTrustedPrefixes[] = {
        "libcublas", "libcudnn", "libcufft", "libcusolver", "libcusparse",
        "libtorch_cuda", "libc10_cuda", "libnvrtc", "libnccl", "libcudart",
        "libcuda.so", "libnvidia-", "libcurand", "libnvJitLink",
    };
    for (const char* pref : kTrustedPrefixes) {
        if (std::strncmp(base, pref, std::strlen(pref)) == 0) return true;
    }
    return false;
}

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

// Parse `extra` (CU_LAUNCH_PARAM_BUFFER_POINTER / CU_LAUNCH_PARAM_BUFFER_SIZE) cleanly.
bool parse_cu_launch_extra(void** extra, const void*& out_buf, size_t& out_size) {
    out_buf = nullptr;
    out_size = 0;
    if (!extra) return false;
    bool has_ptr = false;
    bool has_sz = false;
    for (size_t i = 0; i < 64; ) {
        void* key = extra[i];
        if (key == CU_LAUNCH_PARAM_END) break;
        if (key == CU_LAUNCH_PARAM_BUFFER_POINTER) {
            out_buf = extra[i + 1];
            has_ptr = true;
            i += 2;
        } else if (key == CU_LAUNCH_PARAM_BUFFER_SIZE) {
            size_t* sp = reinterpret_cast<size_t*>(extra[i + 1]);
            if (!sp) return false;
            out_size = *sp;
            has_sz = true;
            i += 2;
        } else {
            return false; // Unknown / malformed extra key -> Fail-Closed
        }
    }
    return has_ptr && has_sz && (out_size == 0 || out_buf != nullptr);
}

struct DriverParamBankLayout {
    size_t orig_bank_size = 0;
    size_t ctx_offset = 0;
    std::vector<size_t> param_offsets;
};

DriverParamBankLayout compute_driver_param_bank_layout(uint64_t fn_handle,
                                                       const SandboxRuntime::DriverFuncMeta& meta) {
    DriverParamBankLayout layout;
    layout.param_offsets.resize(meta.params.size(), 0);

    // Ground-truth ABI query (CUDA >= 12.4): ask libcuda directly for the compiled kernel's
    // exact parameter offsets and the exact offset of the appended `__kg_ctx` ExtraParam!
    // Try BOTH `cuFuncGetParamInfo` (CUfunction) and `cuKernelGetParamInfo` (CUkernel).
    using GetFuncParamInfoFn = CUresult (*)(CUfunction, size_t, size_t*, size_t*);
    using GetKernelParamInfoFn = CUresult (*)(CUkernel, size_t, size_t*, size_t*);
    static GetFuncParamInfoFn get_func_param_info = resolve_next<GetFuncParamInfoFn>("cuFuncGetParamInfo");
    static GetKernelParamInfoFn get_kernel_param_info = resolve_next<GetKernelParamInfoFn>("cuKernelGetParamInfo");
    auto try_query_driver_abi = [&](auto query_fn, auto handle_typed) -> bool {
        if (!query_fn || fn_handle == 0) return false;
        size_t drv_ctx_off = 0, drv_ctx_sz = 0;
        if (query_fn(handle_typed, meta.orig_param_count, &drv_ctx_off, &drv_ctx_sz) != CUDA_SUCCESS ||
            drv_ctx_sz != sizeof(uint64_t)) {
            return false;
        }
        size_t max_end = 0;
        for (size_t i = 0; i < meta.params.size(); ++i) {
            size_t poff = 0, psz = 0;
            if (query_fn(handle_typed, i, &poff, &psz) != CUDA_SUCCESS) {
                return false;
            }
            layout.param_offsets[i] = poff;
            if (poff + psz > max_end) max_end = poff + psz;
        }
        if (max_end <= drv_ctx_off) {
            layout.orig_bank_size = max_end;
            layout.ctx_offset = drv_ctx_off;
            return true;
        }
        return false;
    };
    if (try_query_driver_abi(get_func_param_info, reinterpret_cast<CUfunction>(fn_handle)) ||
        try_query_driver_abi(get_kernel_param_info, reinterpret_cast<CUkernel>(fn_handle))) {
        return layout;
    }

    // Fallback (CUDA < 12.4 or non-CUfunction handle): exact PTX `.align`-aware ABI layout.
    size_t off = 0;
    for (size_t i = 0; i < meta.params.size(); ++i) {
        size_t sz = std::max<size_t>(1u, meta.params[i].byte_size);
        size_t al = std::max<size_t>(1u, meta.params[i].align);
        off = ((off + al - 1u) / al) * al;
        layout.param_offsets[i] = off;
        off += sz;
    }
    layout.orig_bank_size = off;
    layout.ctx_offset = (off + 7u) & ~7u;
    return layout;
}

std::vector<uint64_t> extract_driver_param_ptrs(const SandboxRuntime::DriverFuncMeta& meta,
                                                const DriverParamBankLayout& layout,
                                                void** kernelParams,
                                                const void* extra_buf,
                                                size_t extra_size) {
    std::vector<uint64_t> ptrs(meta.params.size(), 0ULL);
    if (kernelParams != nullptr) {
        for (size_t i = 0; i < meta.params.size(); ++i) {
            if (meta.params[i].is_pointer && kernelParams[i] != nullptr) {
                uint64_t v = 0;
                std::memcpy(&v, kernelParams[i], sizeof(uint64_t));
                ptrs[i] = v;
            }
        }
    } else if (extra_buf != nullptr && extra_size > 0) {
        const uint8_t* base = reinterpret_cast<const uint8_t*>(extra_buf);
        for (size_t i = 0; i < meta.params.size() && i < layout.param_offsets.size(); ++i) {
            size_t sz = std::max<size_t>(1u, meta.params[i].byte_size);
            size_t off = layout.param_offsets[i];
            if (off + sz > extra_size) break;
            if (meta.params[i].is_pointer && sz == sizeof(uint64_t)) {
                uint64_t v = 0;
                std::memcpy(&v, base + off, sizeof(uint64_t));
                ptrs[i] = v;
            }
        }
    }
    return ptrs;
}

// Unified Driver API ExtraParam patcher supporting >= 63 params, `extra` buffer launches,
// and per-launch smem_limit + entry_static_smem_bytes + param_region_map refresh!
CUresult build_patched_driver_launch(uint64_t fn_handle,
                                     unsigned int sharedMemBytes,
                                     CUstream hStream,
                                     void** kernelParams,
                                     void** extra,
                                     PatchedDriverLaunchArgs& out,
                                     bool for_explicit_graph = false) {
    auto& rt = SandboxRuntime::instance();
    if (!rt.is_enabled()) return CUDA_SUCCESS;

    SandboxRuntime::DriverFuncMeta meta;
    if (!rt.lookup_driver_function_meta(fn_handle, meta)) {
        return CUDA_SUCCESS; // Untracked (native / system) function
    }
    if (meta.write_only && rt.session_active() && !rt.session_write_only()) {
        rt.record_session_fault(KG_FAULT_UNSAFE_PTX, 0,
                                "Fail-Closed: write_only rewritten driver kernel blocked during KG-Full session");
        return CUDA_ERROR_INVALID_VALUE;
    }

    const void* orig_extra_buf = nullptr;
    size_t orig_extra_sz = 0;
    const bool launching_via_extra = (kernelParams == nullptr && extra != nullptr);
    DriverParamBankLayout layout;
    if (launching_via_extra) {
        layout = compute_driver_param_bank_layout(fn_handle, meta);
        if (!parse_cu_launch_extra(extra, orig_extra_buf, orig_extra_sz) ||
            orig_extra_sz < layout.orig_bank_size ||
            orig_extra_sz > layout.ctx_offset) {
            rt.record_session_fault(KG_FAULT_UNSAFE_PTX, 0,
                                    "Fail-Closed: malformed or over-allocated CU_LAUNCH_PARAM extra buffer rejected");
            return CUDA_ERROR_INVALID_VALUE;
        }
    }

    std::vector<uint64_t> param_ptrs =
        extract_driver_param_ptrs(meta, layout, kernelParams, orig_extra_buf, orig_extra_sz);

    uint64_t active_ctx = SandboxRuntime::get_thread_active_ctx();
    if (active_ctx != 0 && !for_explicit_graph) {
        out.eff_ctx = active_ctx;
        out.need_audit = false;
        out.owned_by_graph = false;
        rt.refresh_active_ctx_launch_fields(
            active_ctx, sharedMemBytes, param_ptrs, rt.session_active(),
            reinterpret_cast<void*>(hStream), meta.entry_static_smem_bytes);
    } else if (rt.session_active()) {
        out.eff_ctx = rt.prepare_driver_launch_ctx(
            sharedMemBytes, param_ptrs, reinterpret_cast<void*>(hStream),
            meta.entry_static_smem_bytes, for_explicit_graph);
        out.need_audit = (!for_explicit_graph) && (out.eff_ctx != 0);
        out.owned_by_graph = for_explicit_graph && (out.eff_ctx != 0);
    } else {
        // Rewritten ExtraParam kernel launched with no active ctx outside a session -> Fail-Closed!
        return CUDA_ERROR_INVALID_VALUE;
    }
    out.smem_bytes = sharedMemBytes;
    out.entry_static_smem_bytes = meta.entry_static_smem_bytes;
    out.param_ptrs = std::move(param_ptrs);

    if (launching_via_extra) {
        // H5 fix: Always copy ONLY the validated original parameter bank (orig_bank_size)
        // and write KernelGuard's eff_ctx strictly at exact ctx_offset (impossible to forge or under-size).
        out.extra_buf.assign(layout.ctx_offset + sizeof(uint64_t), 0);
        if (layout.orig_bank_size > 0 && orig_extra_buf != nullptr) {
            std::memcpy(out.extra_buf.data(), orig_extra_buf, layout.orig_bank_size);
        }
        std::memcpy(out.extra_buf.data() + layout.ctx_offset, &out.eff_ctx, sizeof(uint64_t));
        out.extra_buf_size = out.extra_buf.size();
        out.extra_arr[0] = CU_LAUNCH_PARAM_BUFFER_POINTER;
        out.extra_arr[1] = out.extra_buf.data();
        out.extra_arr[2] = CU_LAUNCH_PARAM_BUFFER_SIZE;
        out.extra_arr[3] = &out.extra_buf_size;
        out.extra_arr[4] = CU_LAUNCH_PARAM_END;
        out.use_extra = true;
    } else {
        out.params_vec.resize(meta.orig_param_count + 1, nullptr);
        if (kernelParams != nullptr) {
            for (size_t i = 0; i < meta.orig_param_count; ++i) {
                out.params_vec[i] = kernelParams[i];
            }
        }
        out.params_vec[meta.orig_param_count] = &out.eff_ctx;
        out.use_extra = false;
    }
    out.patched = true;
    return CUDA_SUCCESS;
}

} // namespace

extern "C" {

// ============================================================================
// Thin C Control Shims Delegating to SandboxRuntime::instance()
// ============================================================================
void kg_hook_set_active_ctx(uint64_t dev_ctx_ptr) {
    // H2 hardening: prevent untrusted mid-session injection of a spoofed active_ctx.
    if (dev_ctx_ptr != 0 && SandboxRuntime::instance().session_active() != 0) return;
    SandboxRuntime::set_thread_active_ctx(dev_ctx_ptr);
}
uint64_t kg_hook_get_active_ctx() { return SandboxRuntime::get_thread_active_ctx(); }
void kg_hook_set_enabled(int enabled) {
    // Hardening: refuse disabling interception mid-session; callers must exit cleanly via kg_hook_end_session().
    if (!enabled && SandboxRuntime::instance().session_active() != 0) return;
    SandboxRuntime::instance().set_enabled(enabled != 0);
}
int kg_hook_is_enabled() { return SandboxRuntime::instance().is_enabled() ? 1 : 0; }
int kg_hook_is_session_active() { return SandboxRuntime::instance().session_active() ? 1 : 0; }
void kg_hook_set_sace_enabled(int enabled) {
    if (SandboxRuntime::instance().session_active() != 0) return;
    SandboxRuntime::instance().set_sace_enabled(enabled != 0);
}
void kg_hook_set_allow_vprintf(int enabled) {
    if (SandboxRuntime::instance().session_active() != 0) return;
    SandboxRuntime::instance().set_allow_vprintf(enabled != 0);
}
void kg_hook_set_allow_verified_cubin_token(int allow, uint64_t session_token) {
    if (!allow) {
        t_allow_verified_cubin = 0;
        return;
    }
    auto& rt = SandboxRuntime::instance();
    if (rt.session_active() != 0) {
        const uint64_t active_tok = g_active_session_token.load(std::memory_order_acquire);
        if (active_tok != 0 && session_token != active_tok) {
            return; // Reject unauthorized allow_verified_cubin(1) during token-locked session!
        }
    }
    t_allow_verified_cubin = 1;
}
void kg_hook_set_allow_verified_cubin(int allow) {
    if (!allow) {
        t_allow_verified_cubin = 0;
        return;
    }
    auto& rt = SandboxRuntime::instance();
    if (rt.session_active() != 0 && g_active_session_token.load(std::memory_order_acquire) != 0) {
        return; // Token-locked session active: require matching kg_hook_set_allow_verified_cubin_token()!
    }
    t_allow_verified_cubin = 1;
}
uint64_t kg_hook_get_rewritten_module_count() { return SandboxRuntime::instance().rewritten_module_count(); }
uint64_t kg_hook_get_intercepted_launch_count() { return SandboxRuntime::instance().intercepted_launch_count(); }
void kg_hook_get_dispatch_stats(uint64_t* out_fast,
                                uint64_t* out_watchdog,
                                uint64_t* out_checked,
                                uint64_t* out_precond_miss) {
    auto ds = SandboxRuntime::instance().dispatch_stats();
    if (out_fast) *out_fast = ds.fast;
    if (out_watchdog) *out_watchdog = ds.watchdog;
    if (out_checked) *out_checked = ds.checked;
    if (out_precond_miss) *out_precond_miss = ds.precondition_misses;
}
void kg_hook_reset_dispatch_stats() {
    SandboxRuntime::instance().reset_dispatch_stats();
}

void kg_hook_set_vmm_alloc_mode(int enabled) {
    if (SandboxRuntime::instance().session_active() != 0) return;
    SandboxRuntime::instance().set_vmm_alloc_mode(enabled != 0);
}
void kg_hook_set_slab_alloc_mode(int enabled, size_t max_suballoc_bytes) {
    if (SandboxRuntime::instance().session_active() != 0) return;
    SandboxRuntime::instance().set_slab_suballoc_mode(enabled != 0, max_suballoc_bytes > 0 ? max_suballoc_bytes : 256ULL * 1024ULL);
}
void kg_hook_set_canary_alloc_mode(int enabled) {
    if (SandboxRuntime::instance().session_active() != 0) return;
    SandboxRuntime::instance().set_canary_alloc_mode(enabled != 0);
}
void kg_hook_set_capture_fatbins(int enabled) {
    if (SandboxRuntime::instance().session_active() != 0) return;
    SandboxRuntime::instance().set_capture_fatbins(enabled != 0);
}

void* kg_vmm_pluggable_malloc(size_t size, int device, void* stream) {
    // Must allow C++ exceptions (e.g. OOM on 274 GB wild broadcast) to propagate to
    // PyTorch's CUDAPluggableAllocator::malloc; returning nullptr causes PyTorch to
    // wrap data_ptr=0x0 and fault inside ATen!
    return SandboxRuntime::instance().pluggable_malloc(size, device, stream);
}

void kg_vmm_pluggable_free(void* ptr, size_t size, int device, void* stream) {
    try {
        SandboxRuntime::instance().pluggable_free(ptr, size, device, stream);
    } catch (...) {
    }
}

uint32_t kg_hook_check_canaries(uint32_t* out_checked_blocks) {
    return SandboxRuntime::instance().check_canaries(out_checked_blocks);
}

void kg_hook_clear_canaries() {
    if (SandboxRuntime::instance().session_active() != 0) return;
    SandboxRuntime::instance().clear_canaries();
}

void kg_hook_begin_session(uint64_t cycle_budget, int write_only, int enable_sace) {
    // H2 hardening: ignore nested re-entrant begin_session mid-session so fault bitmaps
    // and cycle_budget cannot be wiped/zeroed by untrusted code during an active session.
    std::lock_guard<std::mutex> lk(g_session_ctrl_mu);
    if (SandboxRuntime::instance().session_active() != 0) return;
    g_active_session_token.store(0, std::memory_order_release);
    SandboxRuntime::instance().begin_session(cycle_budget, write_only != 0, enable_sace != 0);
}

uint64_t kg_hook_begin_session_token(uint64_t cycle_budget, int write_only, int enable_sace) {
    std::lock_guard<std::mutex> lk(g_session_ctrl_mu);
    if (SandboxRuntime::instance().session_active() != 0) return 0ULL;
    const uint64_t tok = next_csprng_session_token();
    g_active_session_token.store(tok, std::memory_order_release);
    SandboxRuntime::instance().begin_session(cycle_budget, write_only != 0, enable_sace != 0);
    return tok;
}

uint64_t kg_hook_register_region_token(uint64_t ptr,
                                       size_t bytes,
                                       uint32_t perms,
                                       const char* name,
                                       int is_ref,
                                       uint64_t session_token) {
    if (!session_token_authorized(session_token, /*is_token_api=*/true)) return 0ULL;
    return SandboxRuntime::instance().register_session_region(
        ptr, bytes, perms, name ? std::string(name) : std::string(), is_ref != 0);
}

uint64_t kg_hook_register_region(uint64_t ptr, size_t bytes, uint32_t perms, const char* name, int is_ref) {
    if (!session_token_authorized(0ULL, /*is_token_api=*/false)) return 0ULL;
    return SandboxRuntime::instance().register_session_region(
        ptr, bytes, perms, name ? std::string(name) : std::string(), is_ref != 0);
}

uint64_t kg_hook_alloc_ref_copy_token(uint64_t src_ptr,
                                      size_t bytes,
                                      const char* name,
                                      uint64_t session_token) {
    if (!session_token_authorized(session_token, /*is_token_api=*/true)) return 0ULL;
    try {
        return SandboxRuntime::instance().alloc_session_ref_copy(
            src_ptr, bytes, name ? std::string(name) : std::string());
    } catch (...) {
        return 0;
    }
}

uint64_t kg_hook_alloc_ref_copy(uint64_t src_ptr, size_t bytes, const char* name) {
    if (!session_token_authorized(0ULL, /*is_token_api=*/false)) return 0ULL;
    try {
        return SandboxRuntime::instance().alloc_session_ref_copy(
            src_ptr, bytes, name ? std::string(name) : std::string());
    } catch (...) {
        return 0;
    }
}

int kg_hook_is_hw_locked_ref(uint64_t ptr) {
    return SandboxRuntime::instance().is_hw_locked_ref_ptr(ptr) ? 1 : 0;
}

int kg_hook_is_dedicated_vmm_ptr(uint64_t ptr) {
    return SandboxRuntime::instance().is_dedicated_vmm_ptr(ptr) ? 1 : 0;
}

void kg_hook_clear_regions() {
    // Hardening: refuse clearing registered sandbox regions mid-session!
    if (SandboxRuntime::instance().session_active() != 0) return;
    SandboxRuntime::instance().clear_session_regions();
}

uint64_t kg_hook_prepare_triton_ctx(uint32_t smem_bytes, uint64_t stream_handle) {
    try {
        return SandboxRuntime::instance().prepare_triton_ctx(smem_bytes, stream_handle);
    } catch (...) {
        return 0;
    }
}

uint64_t kg_hook_upload_triton_ctx_token(const void* ctx_256b, uint64_t stream_handle, uint64_t session_token) {
    if (!ctx_256b) return 0;
    if (!session_token_authorized(session_token, /*is_token_api=*/true)) return 0;
    try {
        KernelGuardCtx hctx{};
        std::memcpy(&hctx, ctx_256b, sizeof(KernelGuardCtx));
        return SandboxRuntime::instance().upload_prepared_triton_ctx(hctx, stream_handle);
    } catch (...) {
        return 0;
    }
}

uint64_t kg_hook_upload_triton_ctx(const void* ctx_256b, uint64_t stream_handle) {
    if (!ctx_256b) return 0;
    if (!session_token_authorized(0ULL, /*is_token_api=*/false)) return 0;
    try {
        KernelGuardCtx hctx{};
        std::memcpy(&hctx, ctx_256b, sizeof(KernelGuardCtx));
        return SandboxRuntime::instance().upload_prepared_triton_ctx(hctx, stream_handle);
    } catch (...) {
        return 0;
    }
}

uint64_t kg_hook_get_regions_epoch() {
    return SandboxRuntime::instance().session_regions_epoch();
}

size_t kg_hook_get_session_regions(uint64_t* out_bases,
                                   uint64_t* out_sizes,
                                   uint32_t* out_perms,
                                   uint32_t* out_ids,
                                   uint32_t* out_is_ref,
                                   size_t cap) {
    try {
        auto snap = SandboxRuntime::instance().session_region_snapshot();
        size_t n = std::min(cap, snap.regions.size());
        for (size_t i = 0; i < n; ++i) {
            if (out_bases) out_bases[i] = snap.regions[i].base;
            if (out_sizes) out_sizes[i] = snap.regions[i].size;
            if (out_perms) out_perms[i] = snap.regions[i].perms;
            if (out_ids) out_ids[i] = snap.regions[i].id;
            if (out_is_ref) out_is_ref[i] = snap.regions[i].is_ref_ground_truth ? 1u : 0u;
        }
        return snap.regions.size();
    } catch (...) {
        return 0;
    }
}

void kg_hook_audit_triton_ctx(uint64_t dctx) {
    try {
        SandboxRuntime::instance().audit_triton_ctx(dctx, 0);
    } catch (...) {
    }
}

void kg_hook_audit_triton_ctx_on_stream(uint64_t dctx, uint64_t stream_handle) {
    try {
        SandboxRuntime::instance().audit_triton_ctx(dctx, stream_handle);
    } catch (...) {
    }
}

void kg_hook_record_observed_stream(uint64_t stream_handle) {
    SandboxRuntime::instance().record_observed_stream(reinterpret_cast<void*>(stream_handle));
}

int kg_hook_is_circuit_broken() {
    return SandboxRuntime::instance().is_session_circuit_broken() ? 1 : 0;
}

static uint32_t end_session_locked_impl(uint32_t* out_fault_count,
                                        uint64_t* out_first_addr,
                                        uint32_t* out_first_pc) {
    try {
        auto rep = SandboxRuntime::instance().end_session();
        if (out_fault_count) *out_fault_count = rep.fault_count;
        if (out_first_addr) *out_first_addr = rep.first_fault_addr;
        if (out_first_pc) *out_first_pc = rep.first_fault_pc_id;
        return rep.fault_bitmap;
    } catch (...) {
        if (out_fault_count) *out_fault_count = 0;
        if (out_first_addr) *out_first_addr = 0;
        if (out_first_pc) *out_first_pc = 0;
        return 0;
    }
}

uint32_t kg_hook_end_session(uint32_t* out_fault_count, uint64_t* out_first_addr, uint32_t* out_first_pc) {
    std::lock_guard<std::mutex> lk(g_session_ctrl_mu);
    if (SandboxRuntime::instance().session_active() != 0 &&
        g_active_session_token.load(std::memory_order_acquire) != 0) {
        // Hardening: legacy kg_hook_end_session cannot close a token-locked session!
        if (out_fault_count) *out_fault_count = 0;
        if (out_first_addr) *out_first_addr = 0;
        if (out_first_pc) *out_first_pc = 0;
        return 0;
    }
    g_active_session_token.store(0, std::memory_order_release);
    return end_session_locked_impl(out_fault_count, out_first_addr, out_first_pc);
}

uint32_t kg_hook_end_session_token(uint64_t session_token,
                                   uint32_t* out_fault_count,
                                   uint64_t* out_first_addr,
                                   uint32_t* out_first_pc) {
    std::lock_guard<std::mutex> lk(g_session_ctrl_mu);
    const uint64_t active_tok = g_active_session_token.load(std::memory_order_acquire);
    if (SandboxRuntime::instance().session_active() != 0) {
        if (active_tok != 0) {
            if (session_token != active_tok) {
                if (out_fault_count) *out_fault_count = 0;
                if (out_first_addr) *out_first_addr = 0;
                if (out_first_pc) *out_first_pc = 0;
                return 0;
            }
        } else if (session_token != 0) {
            if (out_fault_count) *out_fault_count = 0;
            if (out_first_addr) *out_first_addr = 0;
            if (out_first_pc) *out_first_pc = 0;
            return 0;
        }
    }
    g_active_session_token.store(0, std::memory_order_release);
    return end_session_locked_impl(out_fault_count, out_first_addr, out_first_pc);
}

size_t kg_hook_get_last_fault_detail(char* out_buf, size_t buf_cap) {
    std::string d = SandboxRuntime::instance().last_session_fault_detail();
    if (out_buf && buf_cap > 0) {
        size_t n = d.size() < (buf_cap - 1) ? d.size() : (buf_cap - 1);
        for (size_t i = 0; i < n; ++i) out_buf[i] = d[i];
        out_buf[n] = '\0';
    }
    return d.size();
}

void kg_hook_get_session_cuda_stats(uint32_t* out_total_global,
                                    uint32_t* out_total_shared,
                                    uint32_t* out_elim_affine,
                                    uint32_t* out_elim_shared,
                                    uint32_t* out_elim_coalesced,
                                    uint32_t* out_dyn_fast,
                                    uint32_t* out_dyn_scan,
                                    uint32_t* out_bars_kept,
                                    uint32_t* out_bars_soft,
                                    uint32_t* out_loops_inst) {
    auto st = SandboxRuntime::instance().session_cuda_rewrite_stats();
    if (out_total_global)   *out_total_global   = st.total_global_mem_ops;
    if (out_total_shared)   *out_total_shared   = st.total_shared_mem_ops;
    if (out_elim_affine)    *out_elim_affine    = st.eliminated_static_affine;
    if (out_elim_shared)    *out_elim_shared    = st.eliminated_static_shared;
    if (out_elim_coalesced) *out_elim_coalesced = st.eliminated_coalesced;
    if (out_dyn_fast)       *out_dyn_fast       = st.dynamic_fast_checks;
    if (out_dyn_scan)       *out_dyn_scan       = st.dynamic_scan_checks;
    if (out_bars_kept)      *out_bars_kept      = st.uniform_barriers_kept;
    if (out_bars_soft)      *out_bars_soft      = st.soft_barriers_rewritten;
    if (out_loops_inst)     *out_loops_inst     = st.instrumented_loop_backedges;
}

void kg_hook_enable_kernel_timing(int enabled) {
    SandboxRuntime::instance().enable_kernel_timing(enabled != 0);
}

void kg_hook_reset_kernel_timing() {
    SandboxRuntime::instance().reset_kernel_timing();
}

double kg_hook_get_kernel_time_ms(uint32_t* out_launch_count) {
    return SandboxRuntime::instance().consume_kernel_time_ms(out_launch_count);
}

void kg_hook_get_pinned_graph_slot_counts(size_t* out_ctx_slots, size_t* out_region_slots) {
    size_t c = 0, r = 0;
    SandboxRuntime::instance().pinned_graph_slot_counts(c, r);
    if (out_ctx_slots) *out_ctx_slots = c;
    if (out_region_slots) *out_region_slots = r;
}

size_t kg_hook_get_max_audit_window() {
    return SandboxRuntime::instance().max_audit_window();
}

size_t kg_hook_get_current_audit_window() {
    return SandboxRuntime::instance().current_audit_window();
}

// ============================================================================
// CUDA Runtime Fatbin & Launch Interceptors
// ============================================================================
KG_HOOK_EXPORT void** __cudaRegisterFatBinary(void* fatCubin) {
    using FnT = void** (*)(void*);
    static FnT real_fn = resolve_next<FnT>("__cudaRegisterFatBinary");
    void** handle = real_fn ? real_fn(fatCubin) : reinterpret_cast<void**>(fatCubin);
    if (handle) {
        SandboxRuntime::instance().register_fatbin(handle, fatCubin);
    }
    return handle;
}

KG_HOOK_EXPORT void __cudaUnregisterFatBinary(void** fatCubinHandle) {
    SandboxRuntime::instance().unregister_fatbin(fatCubinHandle);
    using FnT = void (*)(void**);
    static FnT real_fn = resolve_next<FnT>("__cudaUnregisterFatBinary");
    if (real_fn) {
        real_fn(fatCubinHandle);
    }
}

KG_HOOK_EXPORT void __cudaRegisterFunction(void** fatCubinHandle,
                                           const char* hostFun,
                                           char* deviceFun,
                                           const char* deviceName,
                                           int thread_limit,
                                           void* tid,
                                           void* bid,
                                           void* bDim,
                                           void* gDim,
                                           int* wSize) {
    using FnT = void (*)(void**, const char*, char*, const char*, int, void*, void*, void*, void*, int*);
    static FnT real_fn = resolve_next<FnT>("__cudaRegisterFunction");
    if (real_fn) {
        real_fn(fatCubinHandle, hostFun, deviceFun, deviceName, thread_limit, tid, bid, bDim, gDim, wSize);
    }
    std::string dname = deviceName ? deviceName : (deviceFun ? deviceFun : "");
    SandboxRuntime::instance().register_host_function(fatCubinHandle, hostFun, dname);
}

KG_HOOK_EXPORT int __cudaGetKernel(void** kernelOut, const void* hostFun) {
    using FnT = int (*)(void**, const void*);
    static FnT real_fn = resolve_next<FnT>("__cudaGetKernel");
    int rc = real_fn ? real_fn(kernelOut, hostFun) : 1;
    if (rc == 0 && kernelOut && *kernelOut && hostFun) {
        SandboxRuntime::instance().alias_kernel_handle(*kernelOut, hostFun);
    }
    return rc;
}

KG_HOOK_EXPORT int cudaLaunchKernel(const void* func, dim3 gridDim, dim3 blockDim, void** args, size_t sharedMem, void* stream) {
    SandboxRuntime::instance().record_observed_stream(stream);
    if (!SandboxRuntime::instance().check_session_launch_budget()) return 9;
    bool handled = false;
    int rc = SandboxRuntime::instance().dispatch_cudart_launch(
        func, to_launch_dims(gridDim, blockDim, sharedMem), args, stream, handled);
    if (handled) return rc;
    static CudartLaunchFnT real_fn = resolve_next<CudartLaunchFnT>("cudaLaunchKernel");
    return invoke_real_cudart_with_timing(real_fn, func, gridDim, blockDim, args, sharedMem, stream);
}

KG_HOOK_EXPORT int cudaLaunchKernel_ptsz(const void* func, dim3 gridDim, dim3 blockDim, void** args, size_t sharedMem, void* stream) {
    SandboxRuntime::instance().record_observed_stream(stream);
    if (!SandboxRuntime::instance().check_session_launch_budget()) return 9;
    bool handled = false;
    int rc = SandboxRuntime::instance().dispatch_cudart_launch(
        func, to_launch_dims(gridDim, blockDim, sharedMem), args, stream, handled);
    if (handled) return rc;
    static CudartLaunchFnT real_fn = resolve_next<CudartLaunchFnT>("cudaLaunchKernel_ptsz");
    return invoke_real_cudart_with_timing(real_fn, func, gridDim, blockDim, args, sharedMem, stream);
}

KG_HOOK_EXPORT int __cudaLaunchKernel(const void* kernel, dim3 gridDim, dim3 blockDim, void** args, size_t sharedMem, void* stream) {
    SandboxRuntime::instance().record_observed_stream(stream);
    if (!SandboxRuntime::instance().check_session_launch_budget()) return 9;
    bool handled = false;
    int rc = SandboxRuntime::instance().dispatch_cudart_launch(
        kernel, to_launch_dims(gridDim, blockDim, sharedMem), args, stream, handled);
    if (handled) return rc;
    static CudartLaunchFnT real_fn = resolve_next<CudartLaunchFnT>("__cudaLaunchKernel");
    return invoke_real_cudart_with_timing(real_fn, kernel, gridDim, blockDim, args, sharedMem, stream);
}

KG_HOOK_EXPORT int __cudaLaunchKernel_ptsz(const void* kernel, dim3 gridDim, dim3 blockDim, void** args, size_t sharedMem, void* stream) {
    SandboxRuntime::instance().record_observed_stream(stream);
    if (!SandboxRuntime::instance().check_session_launch_budget()) return 9;
    bool handled = false;
    int rc = SandboxRuntime::instance().dispatch_cudart_launch(
        kernel, to_launch_dims(gridDim, blockDim, sharedMem), args, stream, handled);
    if (handled) return rc;
    static CudartLaunchFnT real_fn = resolve_next<CudartLaunchFnT>("__cudaLaunchKernel_ptsz");
    return invoke_real_cudart_with_timing(real_fn, kernel, gridDim, blockDim, args, sharedMem, stream);
}

KG_HOOK_EXPORT int cudaLaunchCooperativeKernel(const void* func, dim3 gridDim, dim3 blockDim, void** args, size_t sharedMem, void* stream) {
    SandboxRuntime::instance().record_observed_stream(stream);
    if (!SandboxRuntime::instance().check_session_launch_budget()) return 9;
    bool handled = false;
    int rc = SandboxRuntime::instance().dispatch_cudart_launch(
        func, to_launch_dims(gridDim, blockDim, sharedMem), args, stream, handled);
    if (handled) return rc;
    static CudartLaunchFnT real_fn = resolve_next<CudartLaunchFnT>("cudaLaunchCooperativeKernel");
    return invoke_real_cudart_with_timing(real_fn, func, gridDim, blockDim, args, sharedMem, stream);
}

KG_HOOK_EXPORT int cudaLaunchCooperativeKernel_ptsz(const void* func, dim3 gridDim, dim3 blockDim, void** args, size_t sharedMem, void* stream) {
    SandboxRuntime::instance().record_observed_stream(stream);
    if (!SandboxRuntime::instance().check_session_launch_budget()) return 9;
    bool handled = false;
    int rc = SandboxRuntime::instance().dispatch_cudart_launch(
        func, to_launch_dims(gridDim, blockDim, sharedMem), args, stream, handled);
    if (handled) return rc;
    static CudartLaunchFnT real_fn = resolve_next<CudartLaunchFnT>("cudaLaunchCooperativeKernel_ptsz");
    return invoke_real_cudart_with_timing(real_fn, func, gridDim, blockDim, args, sharedMem, stream);
}

KG_HOOK_EXPORT int cudaLaunchKernelExC(const KgCudaLaunchConfig* config, const void* func, void** args) {
    if (config) {
        SandboxRuntime::instance().record_observed_stream(config->stream);
    }
    if (!SandboxRuntime::instance().check_session_launch_budget()) return 9;
    if (config) {
        bool handled = false;
        int rc = SandboxRuntime::instance().dispatch_cudart_launch(
            func, to_launch_dims(config->gridDim, config->blockDim, config->dynamicSmemBytes),
            args, config->stream, handled);
        if (handled) return rc;
    }
    using FnT = int (*)(const KgCudaLaunchConfig*, const void*, void**);
    static FnT real_fn = resolve_next<FnT>("cudaLaunchKernelExC");
    return real_fn ? real_fn(config, func, args) : 1;
}

KG_HOOK_EXPORT int cudaLaunchKernelExC_ptsz(const KgCudaLaunchConfig* config, const void* func, void** args) {
    if (config) {
        SandboxRuntime::instance().record_observed_stream(config->stream);
    }
    if (!SandboxRuntime::instance().check_session_launch_budget()) return 9;
    if (config) {
        bool handled = false;
        int rc = SandboxRuntime::instance().dispatch_cudart_launch(
            func, to_launch_dims(config->gridDim, config->blockDim, config->dynamicSmemBytes),
            args, config->stream, handled);
        if (handled) return rc;
    }
    using FnT = int (*)(const KgCudaLaunchConfig*, const void*, void**);
    static FnT real_fn = resolve_next<FnT>("cudaLaunchKernelExC_ptsz");
    return real_fn ? real_fn(config, func, args) : 1;
}

// ============================================================================
// CUDA Driver Interceptors (Fail-Closed PTX / Fatbin / Library / Linker / Launch)
// ============================================================================
KG_HOOK_EXPORT CUresult cuModuleLoadDataEx(CUmodule* module,
                                           const void* image,
                                           unsigned int numOptions,
                                           CUjit_option* options,
                                           void** optionValues) {
    using FnT = CUresult (*)(CUmodule*, const void*, unsigned int, CUjit_option*, void**);
    static FnT real_fn = resolve_next<FnT>("cuModuleLoadDataEx");
    void* caller_ra = __builtin_return_address(0);
    auto& rt = SandboxRuntime::instance();

    if (rt.is_enabled()) {
        std::string orig_ptx;
        if (extract_any_ptx_from_image(image, orig_ptx)) {
            RewriteConfig rcfg;
            rcfg.analysis.enable_sace = rt.sace_enabled();
            rcfg.analysis.write_only_sfi = (rt.session_active() && rt.session_write_only());
            rcfg.abi_mode = kernelguard::CtxAbiMode::ExtraParam;
            rcfg.enable_dual_entry_dispatch = false;
            rcfg.allow_vprintf = rt.allow_vprintf();
            auto rr = kernelguard::rewrite_ptx(orig_ptx, rcfg);
            if (!rr.success) {
                rt.record_session_fault(KG_FAULT_UNSAFE_PTX, 0, rr.error_msg);
                return CUDA_ERROR_INVALID_PTX; // Fail-Closed! Never fall through to native!
            }
            CUresult r = real_fn(module, rr.rewritten_ptx.c_str(), numOptions, options, optionValues);
            if (r == CUDA_SUCCESS && module && *module && !rr.entry_names.empty()) {
                rt.record_driver_rewritten_module(
                    reinterpret_cast<uint64_t>(*module), rr, rcfg.analysis.write_only_sfi);
            }
            return r;
        } else if (rt.session_active() && t_allow_verified_cubin == 0 &&
                   !is_trusted_system_cuda_caller(caller_ra)) {
            rt.record_session_fault(KG_FAULT_UNSAFE_PTX, 0,
                                    "Fail-Closed: raw CUBIN or unrewritable image blocked in cuModuleLoadDataEx");
            return CUDA_ERROR_INVALID_IMAGE;
        }
    }
    CUresult r = real_fn(module, image, numOptions, options, optionValues);
    if (r == CUDA_SUCCESS && module && *module) {
        if (is_trusted_system_cuda_caller(caller_ra)) {
            rt.record_trusted_driver_module(
                reinterpret_cast<uint64_t>(*module), SandboxRuntime::kDriverTrustFull);
        } else if (t_allow_verified_cubin > 0) {
            const uint8_t trust_mode = (rt.session_active() && rt.session_write_only())
                                           ? SandboxRuntime::kDriverTrustWriteOnly
                                           : SandboxRuntime::kDriverTrustFull;
            rt.record_trusted_driver_module(reinterpret_cast<uint64_t>(*module), trust_mode);
        }
    }
    return r;
}

KG_HOOK_EXPORT CUresult cuModuleLoadData(CUmodule* module, const void* image) {
    using FnT = CUresult (*)(CUmodule*, const void*);
    static FnT real_fn = resolve_next<FnT>("cuModuleLoadData");
    void* caller_ra = __builtin_return_address(0);
    auto& rt = SandboxRuntime::instance();

    if (rt.is_enabled()) {
        std::string orig_ptx;
        if (extract_any_ptx_from_image(image, orig_ptx)) {
            RewriteConfig rcfg;
            rcfg.analysis.enable_sace = rt.sace_enabled();
            rcfg.analysis.write_only_sfi = (rt.session_active() && rt.session_write_only());
            rcfg.abi_mode = kernelguard::CtxAbiMode::ExtraParam;
            rcfg.enable_dual_entry_dispatch = false;
            rcfg.allow_vprintf = rt.allow_vprintf();
            auto rr = kernelguard::rewrite_ptx(orig_ptx, rcfg);
            if (!rr.success) {
                rt.record_session_fault(KG_FAULT_UNSAFE_PTX, 0, rr.error_msg);
                return CUDA_ERROR_INVALID_PTX; // Fail-Closed!
            }
            CUresult r = real_fn(module, rr.rewritten_ptx.c_str());
            if (r == CUDA_SUCCESS && module && *module && !rr.entry_names.empty()) {
                rt.record_driver_rewritten_module(
                    reinterpret_cast<uint64_t>(*module), rr, rcfg.analysis.write_only_sfi);
            }
            return r;
        } else if (rt.session_active() && t_allow_verified_cubin == 0 &&
                   !is_trusted_system_cuda_caller(caller_ra)) {
            rt.record_session_fault(KG_FAULT_UNSAFE_PTX, 0,
                                    "Fail-Closed: raw CUBIN or unrewritable image blocked in cuModuleLoadData");
            return CUDA_ERROR_INVALID_IMAGE;
        }
    }
    CUresult r = real_fn(module, image);
    if (r == CUDA_SUCCESS && module && *module) {
        if (is_trusted_system_cuda_caller(caller_ra)) {
            rt.record_trusted_driver_module(
                reinterpret_cast<uint64_t>(*module), SandboxRuntime::kDriverTrustFull);
        } else if (t_allow_verified_cubin > 0) {
            const uint8_t trust_mode = (rt.session_active() && rt.session_write_only())
                                           ? SandboxRuntime::kDriverTrustWriteOnly
                                           : SandboxRuntime::kDriverTrustFull;
            rt.record_trusted_driver_module(reinterpret_cast<uint64_t>(*module), trust_mode);
        }
    }
    return r;
}

KG_HOOK_EXPORT CUresult cuModuleLoadFatBinary(CUmodule* module, const void* fatCubin) {
    using FnT = CUresult (*)(CUmodule*, const void*);
    static FnT real_fn = resolve_next<FnT>("cuModuleLoadFatBinary");
    static FnT real_load_data = resolve_next<FnT>("cuModuleLoadData");
    void* caller_ra = __builtin_return_address(0);
    auto& rt = SandboxRuntime::instance();

    if (rt.is_enabled()) {
        std::string orig_ptx;
        if (kernelguard::extract_ptx_from_fatbin(fatCubin, orig_ptx)) {
            RewriteConfig rcfg;
            rcfg.analysis.enable_sace = rt.sace_enabled();
            rcfg.analysis.write_only_sfi = (rt.session_active() && rt.session_write_only());
            rcfg.abi_mode = kernelguard::CtxAbiMode::ExtraParam;
            rcfg.enable_dual_entry_dispatch = false;
            rcfg.allow_vprintf = rt.allow_vprintf();
            auto rr = kernelguard::rewrite_ptx(orig_ptx, rcfg);
            if (!rr.success) {
                rt.record_session_fault(KG_FAULT_UNSAFE_PTX, 0, rr.error_msg);
                return CUDA_ERROR_INVALID_PTX; // Fail-Closed!
            }
            CUresult r = real_load_data(module, rr.rewritten_ptx.c_str());
            if (r == CUDA_SUCCESS && module && *module && !rr.entry_names.empty()) {
                rt.record_driver_rewritten_module(
                    reinterpret_cast<uint64_t>(*module), rr, rcfg.analysis.write_only_sfi);
            }
            return r;
        } else if (rt.session_active() && t_allow_verified_cubin == 0 &&
                   !is_trusted_system_cuda_caller(caller_ra)) {
            rt.record_session_fault(KG_FAULT_UNSAFE_PTX, 0,
                                    "Fail-Closed: CUBIN-only fatbin blocked in cuModuleLoadFatBinary");
            return CUDA_ERROR_INVALID_IMAGE;
        }
    }
    CUresult r = real_fn(module, fatCubin);
    if (r == CUDA_SUCCESS && module && *module) {
        if (is_trusted_system_cuda_caller(caller_ra)) {
            rt.record_trusted_driver_module(
                reinterpret_cast<uint64_t>(*module), SandboxRuntime::kDriverTrustFull);
        } else if (t_allow_verified_cubin > 0) {
            const uint8_t trust_mode = (rt.session_active() && rt.session_write_only())
                                           ? SandboxRuntime::kDriverTrustWriteOnly
                                           : SandboxRuntime::kDriverTrustFull;
            rt.record_trusted_driver_module(reinterpret_cast<uint64_t>(*module), trust_mode);
        }
    }
    return r;
}

KG_HOOK_EXPORT CUresult cuModuleLoad(CUmodule* module, const char* fname) {
    using FnT = CUresult (*)(CUmodule*, const char*);
    using LoadDataFnT = CUresult (*)(CUmodule*, const void*);
    static FnT real_fn = resolve_next<FnT>("cuModuleLoad");
    static LoadDataFnT real_load_data = resolve_next<LoadDataFnT>("cuModuleLoadData");
    void* caller_ra = __builtin_return_address(0);
    auto& rt = SandboxRuntime::instance();

    if (rt.is_enabled()) {
        std::vector<uint8_t> bytes;
        std::string orig_ptx;
        if (read_file_bytes(fname, bytes) && extract_any_ptx_from_image(bytes.data(), orig_ptx)) {
            RewriteConfig rcfg;
            rcfg.analysis.enable_sace = rt.sace_enabled();
            rcfg.analysis.write_only_sfi = (rt.session_active() && rt.session_write_only());
            rcfg.abi_mode = kernelguard::CtxAbiMode::ExtraParam;
            rcfg.enable_dual_entry_dispatch = false;
            rcfg.allow_vprintf = rt.allow_vprintf();
            auto rr = kernelguard::rewrite_ptx(orig_ptx, rcfg);
            if (!rr.success) {
                rt.record_session_fault(KG_FAULT_UNSAFE_PTX, 0, rr.error_msg);
                return CUDA_ERROR_INVALID_PTX;
            }
            CUresult r = real_load_data(module, rr.rewritten_ptx.c_str());
            if (r == CUDA_SUCCESS && module && *module && !rr.entry_names.empty()) {
                rt.record_driver_rewritten_module(
                    reinterpret_cast<uint64_t>(*module), rr, rcfg.analysis.write_only_sfi);
            }
            return r;
        } else if (rt.session_active() && t_allow_verified_cubin == 0 &&
                   !is_trusted_system_cuda_caller(caller_ra)) {
            rt.record_session_fault(KG_FAULT_UNSAFE_PTX, 0,
                                    "Fail-Closed: CUBIN-only file blocked in cuModuleLoad");
            return CUDA_ERROR_INVALID_IMAGE;
        }
    }
    CUresult r = real_fn(module, fname);
    if (r == CUDA_SUCCESS && module && *module) {
        if (is_trusted_system_cuda_caller(caller_ra)) {
            rt.record_trusted_driver_module(
                reinterpret_cast<uint64_t>(*module), SandboxRuntime::kDriverTrustFull);
        } else if (t_allow_verified_cubin > 0) {
            const uint8_t trust_mode = (rt.session_active() && rt.session_write_only())
                                           ? SandboxRuntime::kDriverTrustWriteOnly
                                           : SandboxRuntime::kDriverTrustFull;
            rt.record_trusted_driver_module(reinterpret_cast<uint64_t>(*module), trust_mode);
        }
    }
    return r;
}

KG_HOOK_EXPORT CUresult cuModuleUnload(CUmodule hmod) {
    using FnT = CUresult (*)(CUmodule);
    static FnT real_fn = resolve_next<FnT>("cuModuleUnload");
    if (hmod) {
        SandboxRuntime::instance().unregister_driver_module(reinterpret_cast<uint64_t>(hmod));
    }
    return real_fn ? real_fn(hmod) : CUDA_ERROR_NOT_SUPPORTED;
}

// Driver Linker Interceptors (W1.6: Fail-Closed against cuLink* -> raw CUBIN bypass!)
KG_HOOK_EXPORT CUresult cuLinkCreate(unsigned int numOptions,
                                     CUjit_option* options,
                                     void** optionValues,
                                     CUlinkState* stateOut) {
    auto& rt = SandboxRuntime::instance();
    if (rt.is_enabled() && rt.session_active() && t_allow_verified_cubin == 0 &&
        !is_trusted_system_cuda_caller(__builtin_return_address(0))) {
        rt.record_session_fault(KG_FAULT_UNSAFE_PTX, 0,
                                "Fail-Closed: untrusted cuLinkCreate blocked during active sandbox session");
        return CUDA_ERROR_INVALID_VALUE;
    }
    using FnT = CUresult (*)(unsigned int, CUjit_option*, void**, CUlinkState*);
    static FnT real_fn = resolve_next<FnT>("cuLinkCreate_v2");
    if (!real_fn) real_fn = resolve_next<FnT>("cuLinkCreate");
    return real_fn ? real_fn(numOptions, options, optionValues, stateOut) : CUDA_ERROR_NOT_SUPPORTED;
}

KG_HOOK_EXPORT CUresult cuLinkAddData(CUlinkState state,
                                      CUjitInputType type,
                                      void* data,
                                      size_t size,
                                      const char* name,
                                      unsigned int numOptions,
                                      CUjit_option* options,
                                      void** optionValues) {
    auto& rt = SandboxRuntime::instance();
    if (rt.is_enabled() && rt.session_active() && t_allow_verified_cubin == 0 &&
        !is_trusted_system_cuda_caller(__builtin_return_address(0))) {
        rt.record_session_fault(KG_FAULT_UNSAFE_PTX, 0,
                                "Fail-Closed: untrusted cuLinkAddData blocked during active sandbox session");
        return CUDA_ERROR_INVALID_IMAGE;
    }
    using FnT = CUresult (*)(CUlinkState, CUjitInputType, void*, size_t, const char*,
                             unsigned int, CUjit_option*, void**);
    static FnT real_fn = resolve_next<FnT>("cuLinkAddData_v2");
    if (!real_fn) real_fn = resolve_next<FnT>("cuLinkAddData");
    return real_fn ? real_fn(state, type, data, size, name, numOptions, options, optionValues)
                   : CUDA_ERROR_NOT_SUPPORTED;
}

KG_HOOK_EXPORT CUresult cuLinkAddFile(CUlinkState state,
                                      CUjitInputType type,
                                      const char* path,
                                      unsigned int numOptions,
                                      CUjit_option* options,
                                      void** optionValues) {
    auto& rt = SandboxRuntime::instance();
    if (rt.is_enabled() && rt.session_active() && t_allow_verified_cubin == 0 &&
        !is_trusted_system_cuda_caller(__builtin_return_address(0))) {
        rt.record_session_fault(KG_FAULT_UNSAFE_PTX, 0,
                                "Fail-Closed: untrusted cuLinkAddFile blocked during active sandbox session");
        return CUDA_ERROR_INVALID_IMAGE;
    }
    using FnT = CUresult (*)(CUlinkState, CUjitInputType, const char*,
                             unsigned int, CUjit_option*, void**);
    static FnT real_fn = resolve_next<FnT>("cuLinkAddFile_v2");
    if (!real_fn) real_fn = resolve_next<FnT>("cuLinkAddFile");
    return real_fn ? real_fn(state, type, path, numOptions, options, optionValues)
                   : CUDA_ERROR_NOT_SUPPORTED;
}

KG_HOOK_EXPORT CUresult cuLinkComplete(CUlinkState state, void** cubinOut, size_t* sizeOut) {
    auto& rt = SandboxRuntime::instance();
    if (rt.is_enabled() && rt.session_active() && t_allow_verified_cubin == 0 &&
        !is_trusted_system_cuda_caller(__builtin_return_address(0))) {
        rt.record_session_fault(KG_FAULT_UNSAFE_PTX, 0,
                                "Fail-Closed: untrusted cuLinkComplete blocked during active sandbox session");
        return CUDA_ERROR_INVALID_IMAGE;
    }
    using FnT = CUresult (*)(CUlinkState, void**, size_t*);
    static FnT real_fn = resolve_next<FnT>("cuLinkComplete");
    return real_fn ? real_fn(state, cubinOut, sizeOut) : CUDA_ERROR_NOT_SUPPORTED;
}

KG_HOOK_EXPORT CUresult cuLinkDestroy(CUlinkState state) {
    using FnT = CUresult (*)(CUlinkState);
    static FnT real_fn = resolve_next<FnT>("cuLinkDestroy");
    return real_fn ? real_fn(state) : CUDA_ERROR_NOT_SUPPORTED;
}

#if defined(CUDA_VERSION) && CUDA_VERSION >= 12000
KG_HOOK_EXPORT CUresult cuLibraryLoadData(CUlibrary* library,
                                          const void* code,
                                          CUjit_option* jitOptions,
                                          void** jitOptionsValues,
                                          unsigned int numJitOptions,
                                          CUlibraryOption* libraryOptions,
                                          void** libraryOptionValues,
                                          unsigned int numLibraryOptions) {
    using FnT = CUresult (*)(CUlibrary*, const void*, CUjit_option*, void**, unsigned int,
                             CUlibraryOption*, void**, unsigned int);
    static FnT real_fn = resolve_next<FnT>("cuLibraryLoadData");
    void* caller_ra = __builtin_return_address(0);
    auto& rt = SandboxRuntime::instance();

    if (rt.is_enabled()) {
        std::string orig_ptx;
        if (extract_any_ptx_from_image(code, orig_ptx)) {
            RewriteConfig rcfg;
            rcfg.analysis.enable_sace = rt.sace_enabled();
            rcfg.analysis.write_only_sfi = (rt.session_active() && rt.session_write_only());
            rcfg.abi_mode = kernelguard::CtxAbiMode::ExtraParam;
            rcfg.enable_dual_entry_dispatch = false;
            rcfg.allow_vprintf = rt.allow_vprintf();
            auto rr = kernelguard::rewrite_ptx(orig_ptx, rcfg);
            if (!rr.success) {
                rt.record_session_fault(KG_FAULT_UNSAFE_PTX, 0, rr.error_msg);
                return CUDA_ERROR_INVALID_PTX;
            }
            CUresult r = real_fn ? real_fn(library, rr.rewritten_ptx.c_str(), jitOptions, jitOptionsValues,
                                           numJitOptions, libraryOptions, libraryOptionValues, numLibraryOptions)
                                 : CUDA_ERROR_NOT_SUPPORTED;
            if (r == CUDA_SUCCESS && library && *library && !rr.entry_names.empty()) {
                rt.record_driver_rewritten_module(
                    reinterpret_cast<uint64_t>(*library), rr, rcfg.analysis.write_only_sfi);
            }
            return r;
        } else if (rt.session_active() && t_allow_verified_cubin == 0 &&
                   !is_trusted_system_cuda_caller(caller_ra)) {
            rt.record_session_fault(KG_FAULT_UNSAFE_PTX, 0,
                                    "Fail-Closed: unrewritable binary blocked in cuLibraryLoadData");
            return CUDA_ERROR_INVALID_IMAGE;
        }
    }
    CUresult r = real_fn ? real_fn(library, code, jitOptions, jitOptionsValues, numJitOptions,
                                   libraryOptions, libraryOptionValues, numLibraryOptions)
                         : CUDA_ERROR_NOT_SUPPORTED;
    if (r == CUDA_SUCCESS && library && *library) {
        if (is_trusted_system_cuda_caller(caller_ra)) {
            rt.record_trusted_driver_module(
                reinterpret_cast<uint64_t>(*library), SandboxRuntime::kDriverTrustFull);
        } else if (t_allow_verified_cubin > 0) {
            const uint8_t trust_mode = (rt.session_active() && rt.session_write_only())
                                           ? SandboxRuntime::kDriverTrustWriteOnly
                                           : SandboxRuntime::kDriverTrustFull;
            rt.record_trusted_driver_module(reinterpret_cast<uint64_t>(*library), trust_mode);
        }
    }
    return r;
}

KG_HOOK_EXPORT CUresult cuLibraryUnload(CUlibrary library) {
    using FnT = CUresult (*)(CUlibrary);
    static FnT real_fn = resolve_next<FnT>("cuLibraryUnload");
    if (library) {
        SandboxRuntime::instance().unregister_driver_module(reinterpret_cast<uint64_t>(library));
    }
    return real_fn ? real_fn(library) : CUDA_ERROR_NOT_SUPPORTED;
}

KG_HOOK_EXPORT CUresult cuLibraryLoadFromFile(CUlibrary* library,
                                              const char* fileName,
                                              CUjit_option* jitOptions,
                                              void** jitOptionsValues,
                                              unsigned int numJitOptions,
                                              CUlibraryOption* libraryOptions,
                                              void** libraryOptionValues,
                                              unsigned int numLibraryOptions) {
    using FnT = CUresult (*)(CUlibrary*, const char*, CUjit_option*, void**, unsigned int,
                             CUlibraryOption*, void**, unsigned int);
    static FnT real_fn = resolve_next<FnT>("cuLibraryLoadFromFile");
    auto& rt = SandboxRuntime::instance();

    if (rt.is_enabled()) {
        std::vector<uint8_t> bytes;
        if (read_file_bytes(fileName, bytes)) {
            return cuLibraryLoadData(library, bytes.data(), jitOptions, jitOptionsValues,
                                     numJitOptions, libraryOptions, libraryOptionValues, numLibraryOptions);
        }
        if (rt.session_active()) {
            rt.record_session_fault(KG_FAULT_UNSAFE_PTX, 0,
                                    "Fail-Closed: unreadable binary blocked in cuLibraryLoadFromFile");
            return CUDA_ERROR_INVALID_IMAGE;
        }
    }
    return real_fn ? real_fn(library, fileName, jitOptions, jitOptionsValues, numJitOptions,
                             libraryOptions, libraryOptionValues, numLibraryOptions)
                   : CUDA_ERROR_NOT_SUPPORTED;
}

KG_HOOK_EXPORT CUresult cuLibraryGetKernel(CUkernel* pKernel, CUlibrary library, const char* name) {
    using FnT = CUresult (*)(CUkernel*, CUlibrary, const char*);
    static FnT real_fn = resolve_next<FnT>("cuLibraryGetKernel");
    CUresult r = real_fn ? real_fn(pKernel, library, name) : CUDA_ERROR_NOT_SUPPORTED;
    if (r == CUDA_SUCCESS && pKernel && *pKernel && name) {
        SandboxRuntime::instance().record_driver_function(
            reinterpret_cast<uint64_t>(*pKernel), reinterpret_cast<uint64_t>(library), name);
    }
    return r;
}

KG_HOOK_EXPORT CUresult cuLibraryGetModule(CUmodule* pMod, CUlibrary library) {
    using FnT = CUresult (*)(CUmodule*, CUlibrary);
    static FnT real_fn = resolve_next<FnT>("cuLibraryGetModule");
    CUresult r = real_fn ? real_fn(pMod, library) : CUDA_ERROR_NOT_SUPPORTED;
    if (r == CUDA_SUCCESS && pMod && *pMod && library) {
        SandboxRuntime::instance().alias_driver_module(
            reinterpret_cast<uint64_t>(*pMod), reinterpret_cast<uint64_t>(library));
    }
    return r;
}

KG_HOOK_EXPORT CUresult cuKernelGetFunction(CUfunction* pFunc, CUkernel kernel) {
    using FnT = CUresult (*)(CUfunction*, CUkernel);
    static FnT real_fn = resolve_next<FnT>("cuKernelGetFunction");
    CUresult r = real_fn ? real_fn(pFunc, kernel) : CUDA_ERROR_NOT_SUPPORTED;
    if (r == CUDA_SUCCESS && pFunc && *pFunc && kernel) {
        SandboxRuntime::instance().alias_driver_function(
            reinterpret_cast<uint64_t>(*pFunc), reinterpret_cast<uint64_t>(kernel));
    }
    return r;
}
#endif

KG_HOOK_EXPORT CUresult cuModuleGetFunction(CUfunction* hfunc, CUmodule hmod, const char* name) {
    using FnT = CUresult (*)(CUfunction*, CUmodule, const char*);
    static FnT real_fn = resolve_next<FnT>("cuModuleGetFunction");
    CUresult r = real_fn(hfunc, hmod, name);
    if (r == CUDA_SUCCESS && hfunc && *hfunc && name) {
        SandboxRuntime::instance().record_driver_function(
            reinterpret_cast<uint64_t>(*hfunc), reinterpret_cast<uint64_t>(hmod), name);
    }
    return r;
}

static CUresult dispatch_cu_launch_common(CUresult (*real_fn)(CUfunction, unsigned int, unsigned int, unsigned int,
                                                              unsigned int, unsigned int, unsigned int, unsigned int,
                                                              CUstream, void**, void**),
                                          CUfunction f,
                                          unsigned int gridDimX, unsigned int gridDimY, unsigned int gridDimZ,
                                          unsigned int blockDimX, unsigned int blockDimY, unsigned int blockDimZ,
                                          unsigned int sharedMemBytes,
                                          CUstream hStream,
                                          void** kernelParams,
                                          void** extra,
                                          void* caller_ra) {
    auto& rt = SandboxRuntime::instance();
    rt.record_observed_stream(reinterpret_cast<void*>(hStream));
    if (!rt.check_session_launch_budget()) return CUDA_ERROR_INVALID_VALUE;

    const uint64_t fn_key = reinterpret_cast<uint64_t>(f);
    PatchedDriverLaunchArgs patched;
    CUresult prep_rc = build_patched_driver_launch(
        fn_key, sharedMemBytes, hStream, kernelParams, extra, patched);
    if (prep_rc != CUDA_SUCCESS) return prep_rc;

    if (patched.patched) {
        rt.note_intercepted_launch();
        const bool is_cap = rt.driver().is_stream_capturing(reinterpret_cast<void*>(hStream));
        CUresult r = real_fn(f, gridDimX, gridDimY, gridDimZ,
                             blockDimX, blockDimY, blockDimZ,
                             sharedMemBytes, hStream,
                             patched.use_extra ? nullptr : patched.params_vec.data(),
                             patched.use_extra ? patched.extra_arr : extra);
        if (r == CUDA_SUCCESS && patched.need_audit && !is_cap) {
            rt.audit_triton_ctx(patched.eff_ctx, reinterpret_cast<uint64_t>(hStream));
        }
        return r;
    }
    if (rt.is_enabled() &&
        !rt.is_trusted_driver_function(fn_key) &&
        !is_trusted_system_cuda_caller(caller_ra)) {
        if (rt.session_active()) {
            rt.record_session_fault(KG_FAULT_UNSAFE_PTX, 0,
                                    "Fail-Closed: untracked non-trusted kernel blocked in cuLaunchKernel during active session");
            return CUDA_ERROR_INVALID_VALUE;
        }
        const uint64_t cap_id = rt.driver().stream_capture_id(reinterpret_cast<void*>(hStream));
        if (cap_id != 0) rt.mark_stream_capture_untrusted(cap_id);
    }
    return real_fn(f, gridDimX, gridDimY, gridDimZ,
                   blockDimX, blockDimY, blockDimZ,
                   sharedMemBytes, hStream, kernelParams, extra);
}

KG_HOOK_EXPORT CUresult cuLaunchKernel(CUfunction f,
                                       unsigned int gridDimX, unsigned int gridDimY, unsigned int gridDimZ,
                                       unsigned int blockDimX, unsigned int blockDimY, unsigned int blockDimZ,
                                       unsigned int sharedMemBytes,
                                       CUstream hStream,
                                       void** kernelParams,
                                       void** extra) {
    using FnT = CUresult (*)(CUfunction, unsigned int, unsigned int, unsigned int,
                             unsigned int, unsigned int, unsigned int, unsigned int,
                             CUstream, void**, void**);
    static FnT real_fn = resolve_next<FnT>("cuLaunchKernel");
    return dispatch_cu_launch_common(real_fn, f, gridDimX, gridDimY, gridDimZ,
                                     blockDimX, blockDimY, blockDimZ, sharedMemBytes,
                                     hStream, kernelParams, extra, __builtin_return_address(0));
}

KG_HOOK_EXPORT CUresult cuLaunchKernel_ptsz(CUfunction f,
                                            unsigned int gridDimX, unsigned int gridDimY, unsigned int gridDimZ,
                                            unsigned int blockDimX, unsigned int blockDimY, unsigned int blockDimZ,
                                            unsigned int sharedMemBytes,
                                            CUstream hStream,
                                            void** kernelParams,
                                            void** extra) {
    using FnT = CUresult (*)(CUfunction, unsigned int, unsigned int, unsigned int,
                             unsigned int, unsigned int, unsigned int, unsigned int,
                             CUstream, void**, void**);
    static FnT real_fn = resolve_next<FnT>("cuLaunchKernel_ptsz");
    if (!real_fn) real_fn = resolve_next<FnT>("cuLaunchKernel");
    return dispatch_cu_launch_common(real_fn, f, gridDimX, gridDimY, gridDimZ,
                                     blockDimX, blockDimY, blockDimZ, sharedMemBytes,
                                     hStream, kernelParams, extra, __builtin_return_address(0));
}

static CUresult dispatch_cu_coop_launch_common(CUresult (*real_fn)(CUfunction, unsigned int, unsigned int, unsigned int,
                                                                   unsigned int, unsigned int, unsigned int, unsigned int,
                                                                   CUstream, void**),
                                               CUfunction f,
                                               unsigned int gridDimX, unsigned int gridDimY, unsigned int gridDimZ,
                                               unsigned int blockDimX, unsigned int blockDimY, unsigned int blockDimZ,
                                               unsigned int sharedMemBytes,
                                               CUstream hStream,
                                               void** kernelParams,
                                               void* caller_ra) {
    auto& rt = SandboxRuntime::instance();
    rt.record_observed_stream(reinterpret_cast<void*>(hStream));
    if (!rt.check_session_launch_budget()) return CUDA_ERROR_INVALID_VALUE;

    const uint64_t fn_key = reinterpret_cast<uint64_t>(f);
    PatchedDriverLaunchArgs patched;
    CUresult prep_rc = build_patched_driver_launch(
        fn_key, sharedMemBytes, hStream, kernelParams, nullptr, patched);
    if (prep_rc != CUDA_SUCCESS) return prep_rc;

    if (patched.patched) {
        rt.note_intercepted_launch();
        const bool is_cap = rt.driver().is_stream_capturing(reinterpret_cast<void*>(hStream));
        CUresult r = real_fn(f, gridDimX, gridDimY, gridDimZ,
                             blockDimX, blockDimY, blockDimZ,
                             sharedMemBytes, hStream, patched.params_vec.data());
        if (r == CUDA_SUCCESS && patched.need_audit && !is_cap) {
            rt.audit_triton_ctx(patched.eff_ctx, reinterpret_cast<uint64_t>(hStream));
        }
        return r;
    }
    if (rt.is_enabled() &&
        !rt.is_trusted_driver_function(fn_key) &&
        !is_trusted_system_cuda_caller(caller_ra)) {
        if (rt.session_active()) {
            rt.record_session_fault(KG_FAULT_UNSAFE_PTX, 0,
                                    "Fail-Closed: untracked non-trusted kernel blocked in cuLaunchCooperativeKernel during active session");
            return CUDA_ERROR_INVALID_VALUE;
        }
        const uint64_t cap_id = rt.driver().stream_capture_id(reinterpret_cast<void*>(hStream));
        if (cap_id != 0) rt.mark_stream_capture_untrusted(cap_id);
    }
    return real_fn(f, gridDimX, gridDimY, gridDimZ,
                   blockDimX, blockDimY, blockDimZ,
                   sharedMemBytes, hStream, kernelParams);
}

KG_HOOK_EXPORT CUresult cuLaunchCooperativeKernel(CUfunction f,
                                                  unsigned int gridDimX, unsigned int gridDimY, unsigned int gridDimZ,
                                                  unsigned int blockDimX, unsigned int blockDimY, unsigned int blockDimZ,
                                                  unsigned int sharedMemBytes,
                                                  CUstream hStream,
                                                  void** kernelParams) {
    using FnT = CUresult (*)(CUfunction, unsigned int, unsigned int, unsigned int,
                             unsigned int, unsigned int, unsigned int, unsigned int,
                             CUstream, void**);
    static FnT real_fn = resolve_next<FnT>("cuLaunchCooperativeKernel");
    return dispatch_cu_coop_launch_common(real_fn, f, gridDimX, gridDimY, gridDimZ,
                                          blockDimX, blockDimY, blockDimZ, sharedMemBytes,
                                          hStream, kernelParams, __builtin_return_address(0));
}

KG_HOOK_EXPORT CUresult cuLaunchCooperativeKernel_ptsz(CUfunction f,
                                                       unsigned int gridDimX, unsigned int gridDimY, unsigned int gridDimZ,
                                                       unsigned int blockDimX, unsigned int blockDimY, unsigned int blockDimZ,
                                                       unsigned int sharedMemBytes,
                                                       CUstream hStream,
                                                       void** kernelParams) {
    using FnT = CUresult (*)(CUfunction, unsigned int, unsigned int, unsigned int,
                             unsigned int, unsigned int, unsigned int, unsigned int,
                             CUstream, void**);
    static FnT real_fn = resolve_next<FnT>("cuLaunchCooperativeKernel_ptsz");
    if (!real_fn) real_fn = resolve_next<FnT>("cuLaunchCooperativeKernel");
    return dispatch_cu_coop_launch_common(real_fn, f, gridDimX, gridDimY, gridDimZ,
                                          blockDimX, blockDimY, blockDimZ, sharedMemBytes,
                                          hStream, kernelParams, __builtin_return_address(0));
}

#if defined(CUDA_VERSION) && CUDA_VERSION >= 11080
static CUresult dispatch_cu_launch_ex_common(CUresult (*real_fn)(const CUlaunchConfig*, CUfunction, void**, void**),
                                             const CUlaunchConfig* config,
                                             CUfunction f,
                                             void** kernelParams,
                                             void** extra,
                                             void* caller_ra) {
    auto& rt = SandboxRuntime::instance();
    if (!rt.check_session_launch_budget()) return CUDA_ERROR_INVALID_VALUE;

    unsigned int smem = config ? config->sharedMemBytes : 0u;
    CUstream stream = config ? config->hStream : nullptr;
    rt.record_observed_stream(reinterpret_cast<void*>(stream));
    const uint64_t fn_key = reinterpret_cast<uint64_t>(f);
    PatchedDriverLaunchArgs patched;
    CUresult prep_rc = build_patched_driver_launch(
        fn_key, smem, stream, kernelParams, extra, patched);
    if (prep_rc != CUDA_SUCCESS) return prep_rc;

    if (patched.patched) {
        rt.note_intercepted_launch();
        const bool is_cap = rt.driver().is_stream_capturing(reinterpret_cast<void*>(stream));
        CUresult r = real_fn(config, f,
                             patched.use_extra ? nullptr : patched.params_vec.data(),
                             patched.use_extra ? patched.extra_arr : extra);
        if (r == CUDA_SUCCESS && patched.need_audit && !is_cap) {
            rt.audit_triton_ctx(patched.eff_ctx, reinterpret_cast<uint64_t>(stream));
        }
        return r;
    }
    if (rt.is_enabled() &&
        !rt.is_trusted_driver_function(fn_key) &&
        !is_trusted_system_cuda_caller(caller_ra)) {
        if (rt.session_active()) {
            rt.record_session_fault(KG_FAULT_UNSAFE_PTX, 0,
                                    "Fail-Closed: untracked non-trusted kernel blocked in cuLaunchKernelEx during active session");
            return CUDA_ERROR_INVALID_VALUE;
        }
        const uint64_t cap_id = rt.driver().stream_capture_id(reinterpret_cast<void*>(stream));
        if (cap_id != 0) rt.mark_stream_capture_untrusted(cap_id);
    }
    return real_fn(config, f, kernelParams, extra);
}

KG_HOOK_EXPORT CUresult cuLaunchKernelEx(const CUlaunchConfig* config, CUfunction f, void** kernelParams, void** extra) {
    using FnT = CUresult (*)(const CUlaunchConfig*, CUfunction, void**, void**);
    static FnT real_fn = resolve_next<FnT>("cuLaunchKernelEx");
    return dispatch_cu_launch_ex_common(real_fn, config, f, kernelParams, extra, __builtin_return_address(0));
}

KG_HOOK_EXPORT CUresult cuLaunchKernelEx_ptsz(const CUlaunchConfig* config, CUfunction f, void** kernelParams, void** extra) {
    using FnT = CUresult (*)(const CUlaunchConfig*, CUfunction, void**, void**);
    static FnT real_fn = resolve_next<FnT>("cuLaunchKernelEx_ptsz");
    if (!real_fn) real_fn = resolve_next<FnT>("cuLaunchKernelEx");
    return dispatch_cu_launch_ex_common(real_fn, config, f, kernelParams, extra, __builtin_return_address(0));
}
#endif

// ============================================================================
// CUDA Graph & Cross-GPU Peer / Symbol Memcpy Interceptors (Fail-Closed / Patched)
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
    void* caller_ra = __builtin_return_address(0);
    auto& rt = SandboxRuntime::instance();
    bool mark_untrusted_on_success = false;
    if (rt.is_enabled() && nodeParams) {
        uint64_t fn_key = reinterpret_cast<uint64_t>(nodeParams->func);
#if defined(CUDA_VERSION) && CUDA_VERSION >= 12000
        if (fn_key == 0 && nodeParams->kern != nullptr) {
            fn_key = reinterpret_cast<uint64_t>(nodeParams->kern);
        }
#endif
        PatchedDriverLaunchArgs patched;
        CUresult prep_rc = build_patched_driver_launch(
            fn_key, nodeParams->sharedMemBytes, nullptr,
            nodeParams->kernelParams, nodeParams->extra, patched, /*for_explicit_graph=*/true);
        if (prep_rc != CUDA_SUCCESS) return prep_rc;
        if (patched.patched) {
            CUDA_KERNEL_NODE_PARAMS copy_params = *nodeParams;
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
                rt.record_session_fault(KG_FAULT_UNSAFE_PTX, 0,
                                        "Fail-Closed: untracked kernel node blocked in cuGraphAddKernelNode_v2");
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

KG_HOOK_EXPORT CUresult cuGraphAddKernelNode(CUgraphNode* phGraphNode,
                                             CUgraph hGraph,
                                             const CUgraphNode* dependencies,
                                             size_t numDependencies,
                                             const CUDA_KERNEL_NODE_PARAMS_v1* nodeParams) {
    using FnT = CUresult (*)(CUgraphNode*, CUgraph, const CUgraphNode*, size_t, const CUDA_KERNEL_NODE_PARAMS_v1*);
    static FnT real_fn = resolve_next<FnT>("cuGraphAddKernelNode");
    void* caller_ra = __builtin_return_address(0);
    auto& rt = SandboxRuntime::instance();
    bool mark_untrusted_on_success = false;
    if (rt.is_enabled() && nodeParams) {
        const uint64_t fn_key = reinterpret_cast<uint64_t>(nodeParams->func);
        PatchedDriverLaunchArgs patched;
        CUresult prep_rc = build_patched_driver_launch(
            fn_key, nodeParams->sharedMemBytes, nullptr,
            nodeParams->kernelParams, nodeParams->extra, patched, /*for_explicit_graph=*/true);
        if (prep_rc != CUDA_SUCCESS) return prep_rc;
        if (patched.patched) {
            CUDA_KERNEL_NODE_PARAMS_v1 copy_params = *nodeParams;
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
                rt.record_session_fault(KG_FAULT_UNSAFE_PTX, 0,
                                        "Fail-Closed: untracked kernel node blocked in cuGraphAddKernelNode");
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

#ifdef cuGraphKernelNodeSetParams
#undef cuGraphKernelNodeSetParams
#endif
KG_HOOK_EXPORT CUresult cuGraphKernelNodeSetParams_v2(CUgraphNode hNode,
                                                      const CUDA_KERNEL_NODE_PARAMS* nodeParams) {
    using FnT = CUresult (*)(CUgraphNode, const CUDA_KERNEL_NODE_PARAMS*);
    static FnT real_fn = resolve_next<FnT>("cuGraphKernelNodeSetParams_v2");
    if (!real_fn) real_fn = resolve_next<FnT>("cuGraphKernelNodeSetParams");
    void* caller_ra = __builtin_return_address(0);
    auto& rt = SandboxRuntime::instance();
    bool mark_untrusted_on_success = false;
    if (rt.is_enabled() && nodeParams) {
        uint64_t fn_key = reinterpret_cast<uint64_t>(nodeParams->func);
#if defined(CUDA_VERSION) && CUDA_VERSION >= 12000
        if (fn_key == 0 && nodeParams->kern != nullptr) {
            fn_key = reinterpret_cast<uint64_t>(nodeParams->kern);
        }
#endif
        PatchedDriverLaunchArgs patched;
        CUresult prep_rc = build_patched_driver_launch(
            fn_key, nodeParams->sharedMemBytes, nullptr,
            nodeParams->kernelParams, nodeParams->extra, patched, /*for_explicit_graph=*/true);
        if (prep_rc != CUDA_SUCCESS) return prep_rc;
        if (patched.patched) {
            CUDA_KERNEL_NODE_PARAMS copy_params = *nodeParams;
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
                rt.record_session_fault(KG_FAULT_UNSAFE_PTX, 0,
                                        "Fail-Closed: untracked kernel blocked in cuGraphKernelNodeSetParams_v2");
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

KG_HOOK_EXPORT CUresult cuGraphKernelNodeSetParams(CUgraphNode hNode,
                                                   const CUDA_KERNEL_NODE_PARAMS_v1* nodeParams) {
    using FnT = CUresult (*)(CUgraphNode, const CUDA_KERNEL_NODE_PARAMS_v1*);
    static FnT real_fn = resolve_next<FnT>("cuGraphKernelNodeSetParams");
    void* caller_ra = __builtin_return_address(0);
    auto& rt = SandboxRuntime::instance();
    bool mark_untrusted_on_success = false;
    if (rt.is_enabled() && nodeParams) {
        const uint64_t fn_key = reinterpret_cast<uint64_t>(nodeParams->func);
        PatchedDriverLaunchArgs patched;
        CUresult prep_rc = build_patched_driver_launch(
            fn_key, nodeParams->sharedMemBytes, nullptr,
            nodeParams->kernelParams, nodeParams->extra, patched, /*for_explicit_graph=*/true);
        if (prep_rc != CUDA_SUCCESS) return prep_rc;
        if (patched.patched) {
            CUDA_KERNEL_NODE_PARAMS_v1 copy_params = *nodeParams;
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
                rt.record_session_fault(KG_FAULT_UNSAFE_PTX, 0,
                                        "Fail-Closed: untracked kernel blocked in cuGraphKernelNodeSetParams");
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

#ifdef cuGraphExecKernelNodeSetParams
#undef cuGraphExecKernelNodeSetParams
#endif
KG_HOOK_EXPORT CUresult cuGraphExecKernelNodeSetParams_v2(CUgraphExec hGraphExec,
                                                          CUgraphNode hNode,
                                                          const CUDA_KERNEL_NODE_PARAMS* nodeParams) {
    using FnT = CUresult (*)(CUgraphExec, CUgraphNode, const CUDA_KERNEL_NODE_PARAMS*);
    static FnT real_fn = resolve_next<FnT>("cuGraphExecKernelNodeSetParams_v2");
    if (!real_fn) real_fn = resolve_next<FnT>("cuGraphExecKernelNodeSetParams");
    void* caller_ra = __builtin_return_address(0);
    auto& rt = SandboxRuntime::instance();
    bool mark_untrusted_on_success = false;
    if (rt.is_enabled() && nodeParams) {
        uint64_t fn_key = reinterpret_cast<uint64_t>(nodeParams->func);
#if defined(CUDA_VERSION) && CUDA_VERSION >= 12000
        if (fn_key == 0 && nodeParams->kern != nullptr) {
            fn_key = reinterpret_cast<uint64_t>(nodeParams->kern);
        }
#endif
        PatchedDriverLaunchArgs patched;
        CUresult prep_rc = build_patched_driver_launch(
            fn_key, nodeParams->sharedMemBytes, nullptr,
            nodeParams->kernelParams, nodeParams->extra, patched, /*for_explicit_graph=*/true);
        if (prep_rc != CUDA_SUCCESS) return prep_rc;
        if (patched.patched) {
            CUDA_KERNEL_NODE_PARAMS copy_params = *nodeParams;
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
                rt.record_session_fault(KG_FAULT_UNSAFE_PTX, 0,
                                        "Fail-Closed: untracked kernel blocked in cuGraphExecKernelNodeSetParams_v2");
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

KG_HOOK_EXPORT CUresult cuGraphExecKernelNodeSetParams(CUgraphExec hGraphExec,
                                                       CUgraphNode hNode,
                                                       const CUDA_KERNEL_NODE_PARAMS_v1* nodeParams) {
    using FnT = CUresult (*)(CUgraphExec, CUgraphNode, const CUDA_KERNEL_NODE_PARAMS_v1*);
    static FnT real_fn = resolve_next<FnT>("cuGraphExecKernelNodeSetParams");
    void* caller_ra = __builtin_return_address(0);
    auto& rt = SandboxRuntime::instance();
    bool mark_untrusted_on_success = false;
    if (rt.is_enabled() && nodeParams) {
        const uint64_t fn_key = reinterpret_cast<uint64_t>(nodeParams->func);
        PatchedDriverLaunchArgs patched;
        CUresult prep_rc = build_patched_driver_launch(
            fn_key, nodeParams->sharedMemBytes, nullptr,
            nodeParams->kernelParams, nodeParams->extra, patched, /*for_explicit_graph=*/true);
        if (prep_rc != CUDA_SUCCESS) return prep_rc;
        if (patched.patched) {
            CUDA_KERNEL_NODE_PARAMS_v1 copy_params = *nodeParams;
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
                rt.record_session_fault(KG_FAULT_UNSAFE_PTX, 0,
                                        "Fail-Closed: untracked kernel blocked in cuGraphExecKernelNodeSetParams");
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
static CUresult validate_cu_graph_node_params(const CUgraphNodeParams* nodeParams,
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
        SandboxRuntime::instance().record_graph_instantiate(
            reinterpret_cast<uint64_t>(*phGraphExec), gh);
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
        SandboxRuntime::instance().record_graph_instantiate(
            reinterpret_cast<uint64_t>(*phGraphExec), gh);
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
        SandboxRuntime::instance().record_graph_instantiate(
            reinterpret_cast<uint64_t>(*phGraphExec), gh);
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
        SandboxRuntime::instance().record_graph_instantiate(
            reinterpret_cast<uint64_t>(*phGraphExec), gh);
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
        SandboxRuntime::instance().record_graph_instantiate(
            reinterpret_cast<uint64_t>(*phGraphExec), gh);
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
        SandboxRuntime::instance().record_graph_instantiate(
            reinterpret_cast<uint64_t>(hGraphExec), gh);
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
        SandboxRuntime::instance().record_graph_instantiate(
            reinterpret_cast<uint64_t>(hGraphExec), gh);
    }
    return r;
}

KG_HOOK_EXPORT CUresult cuGraphLaunch(CUgraphExec hGraphExec, CUstream hStream) {
    using FnT = CUresult (*)(CUgraphExec, CUstream);
    static FnT real_fn = resolve_next<FnT>("cuGraphLaunch");
    if (t_in_cudart_graph_launch > 0) {
        return real_fn ? real_fn(hGraphExec, hStream) : CUDA_ERROR_NOT_SUPPORTED;
    }
    auto& rt = SandboxRuntime::instance();
    rt.record_observed_stream(reinterpret_cast<void*>(hStream));
    if (!rt.check_session_launch_budget()) return CUDA_ERROR_INVALID_VALUE;
    const uint64_t exec_h = reinterpret_cast<uint64_t>(hGraphExec);
    if (rt.is_enabled() && rt.session_active()) {
        if (rt.graph_exec_has_untrusted_node(exec_h)) {
            rt.record_session_fault(KG_FAULT_UNSAFE_PTX, 0,
                                    "Fail-Closed: CUDA Graph exec containing untrusted pre-session kernel blocked in cuGraphLaunch");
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

KG_HOOK_EXPORT CUresult cuGraphLaunch_ptsz(CUgraphExec hGraphExec, CUstream hStream) {
    using FnT = CUresult (*)(CUgraphExec, CUstream);
    static FnT real_fn = resolve_next<FnT>("cuGraphLaunch_ptsz");
    if (!real_fn) real_fn = resolve_next<FnT>("cuGraphLaunch");
    if (t_in_cudart_graph_launch > 0) {
        return real_fn ? real_fn(hGraphExec, hStream) : CUDA_ERROR_NOT_SUPPORTED;
    }
    auto& rt = SandboxRuntime::instance();
    rt.record_observed_stream(reinterpret_cast<void*>(hStream));
    if (!rt.check_session_launch_budget()) return CUDA_ERROR_INVALID_VALUE;
    const uint64_t exec_h = reinterpret_cast<uint64_t>(hGraphExec);
    if (rt.is_enabled() && rt.session_active()) {
        if (rt.graph_exec_has_untrusted_node(exec_h)) {
            rt.record_session_fault(KG_FAULT_UNSAFE_PTX, 0,
                                    "Fail-Closed: CUDA Graph exec containing untrusted pre-session kernel blocked in cuGraphLaunch_ptsz");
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
        SandboxRuntime::instance().record_graph_instantiate(
            reinterpret_cast<uint64_t>(*pGraphExec), gh);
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
        SandboxRuntime::instance().record_graph_instantiate(
            reinterpret_cast<uint64_t>(*pGraphExec), gh);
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
        SandboxRuntime::instance().record_graph_instantiate(
            reinterpret_cast<uint64_t>(*pGraphExec), gh);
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
        SandboxRuntime::instance().record_graph_instantiate(
            reinterpret_cast<uint64_t>(*pGraphExec), gh);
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
        SandboxRuntime::instance().record_graph_instantiate(
            reinterpret_cast<uint64_t>(hGraphExec), gh);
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
        SandboxRuntime::instance().record_graph_clone(
            reinterpret_cast<uint64_t>(*pGraphClone), src_h);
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
                return 1; // cudaErrorInvalidValue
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
static int validate_cuda_graph_node_params(const struct cudaGraphNodeParams* nodeParams,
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

#if CUDA_VERSION >= 13000
// CUDA 13.0+ promoted the 6-argument signature (with dependencyData) directly to `cudaGraphAddNode`.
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
    auto& rt = SandboxRuntime::instance();
    if (!rt.check_session_launch_budget()) return 9;
    const uint64_t exec_h = reinterpret_cast<uint64_t>(graphExec);
    if (rt.is_enabled() && rt.session_active()) {
        if (rt.graph_exec_has_untrusted_node(exec_h)) {
            rt.record_session_fault(KG_FAULT_UNSAFE_PTX, 0,
                                    "Fail-Closed: CUDA Graph exec containing untrusted pre-session kernel blocked in cudaGraphLaunch");
            return 1;
        }
        if (!rt.validate_graph_exec_mem_ops(exec_h)) {
            return 1;
        }
    }
    rt.prepare_graph_exec_launch(exec_h, stream);
    using FnT = int (*)(void*, void*);
    static FnT real_fn = resolve_next<FnT>("cudaGraphLaunch");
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

KG_HOOK_EXPORT int cudaGraphLaunch_ptsz(void* graphExec, void* stream) {
    auto& rt = SandboxRuntime::instance();
    if (!rt.check_session_launch_budget()) return 9;
    const uint64_t exec_h = reinterpret_cast<uint64_t>(graphExec);
    if (rt.is_enabled() && rt.session_active()) {
        if (rt.graph_exec_has_untrusted_node(exec_h)) {
            rt.record_session_fault(KG_FAULT_UNSAFE_PTX, 0,
                                    "Fail-Closed: CUDA Graph exec containing untrusted pre-session kernel blocked in cudaGraphLaunch_ptsz");
            return 1;
        }
        if (!rt.validate_graph_exec_mem_ops(exec_h)) {
            return 1;
        }
    }
    rt.prepare_graph_exec_launch(exec_h, stream);
    using FnT = int (*)(void*, void*);
    static FnT real_fn = resolve_next<FnT>("cudaGraphLaunch_ptsz");
    if (!real_fn) real_fn = resolve_next<FnT>("cudaGraphLaunch");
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

KG_HOOK_EXPORT int cudaMemcpyToSymbol(const void* symbol, const void* src, size_t count, size_t offset, int kind) {
    auto& rt = SandboxRuntime::instance();
    if (rt.is_enabled() && rt.session_active()) {
        using GetSymFn = int (*)(void**, const void*);
        static GetSymFn real_get_sym = resolve_next<GetSymFn>("cudaGetSymbolAddress");
        void* sym_dptr = nullptr;
        if (real_get_sym && real_get_sym(&sym_dptr, symbol) == 0 && sym_dptr != nullptr) {
            if (!rt.validate_host_mem_write(reinterpret_cast<uint64_t>(sym_dptr) + offset, count)) {
                return 1;
            }
        }
        if (!is_trusted_system_cuda_caller(__builtin_return_address(0))) {
            rt.record_session_fault(KG_FAULT_GLOBAL_WRITE_OOB, reinterpret_cast<uint64_t>(sym_dptr),
                                    "Fail-Closed: untrusted cudaMemcpyToSymbol blocked during active sandbox session");
            return 1;
        }
    }
    using FnT = int (*)(const void*, const void*, size_t, size_t, int);
    static FnT real_fn = resolve_next<FnT>("cudaMemcpyToSymbol");
    return real_fn ? real_fn(symbol, src, count, offset, kind) : 1;
}

KG_HOOK_EXPORT int cudaMemcpyToSymbolAsync(const void* symbol, const void* src, size_t count, size_t offset, int kind, void* stream) {
    auto& rt = SandboxRuntime::instance();
    bool untrusted_capture = false;
    if (rt.is_enabled()) {
        if (rt.session_active()) {
            using GetSymFn = int (*)(void**, const void*);
            static GetSymFn real_get_sym = resolve_next<GetSymFn>("cudaGetSymbolAddress");
            void* sym_dptr = nullptr;
            if (real_get_sym && real_get_sym(&sym_dptr, symbol) == 0 && sym_dptr != nullptr) {
                if (!rt.validate_host_mem_write(reinterpret_cast<uint64_t>(sym_dptr) + offset, count)) {
                    return 1;
                }
            }
            if (!is_trusted_system_cuda_caller(__builtin_return_address(0))) {
                rt.record_session_fault(KG_FAULT_GLOBAL_WRITE_OOB, reinterpret_cast<uint64_t>(sym_dptr),
                                        "Fail-Closed: untrusted cudaMemcpyToSymbolAsync blocked during active sandbox session");
                return 1;
            }
        } else if (stream != nullptr && !is_trusted_system_cuda_caller(__builtin_return_address(0))) {
            untrusted_capture = true;
        }
    }
    using FnT = int (*)(const void*, const void*, size_t, size_t, int, void*);
    static FnT real_fn = resolve_next<FnT>("cudaMemcpyToSymbolAsync");
    int r = real_fn ? real_fn(symbol, src, count, offset, kind, stream) : 1;
    if (r == 0 && untrusted_capture) {
        const uint64_t cap_id = rt.driver().stream_capture_id(stream);
        if (cap_id != 0) rt.mark_stream_capture_untrusted(cap_id);
    }
    return r;
}

KG_HOOK_EXPORT int cudaMemcpyFromSymbol(void* dst, const void* symbol, size_t count, size_t offset, int kind) {
    auto& rt = SandboxRuntime::instance();
    if (rt.is_enabled() && rt.session_active()) {
        using GetSymFn = int (*)(void**, const void*);
        static GetSymFn real_get_sym = resolve_next<GetSymFn>("cudaGetSymbolAddress");
        void* sym_dptr = nullptr;
        if (real_get_sym && real_get_sym(&sym_dptr, symbol) == 0 && sym_dptr != nullptr) {
            if (!rt.validate_host_mem_read(reinterpret_cast<uint64_t>(sym_dptr) + offset, count)) {
                return 1;
            }
        }
        if (!is_trusted_system_cuda_caller(__builtin_return_address(0))) {
            rt.record_session_fault(KG_FAULT_GLOBAL_READ_OOB, reinterpret_cast<uint64_t>(sym_dptr),
                                    "Fail-Closed: untrusted cudaMemcpyFromSymbol blocked during active sandbox session");
            return 1;
        }
    }
    using FnT = int (*)(void*, const void*, size_t, size_t, int);
    static FnT real_fn = resolve_next<FnT>("cudaMemcpyFromSymbol");
    return real_fn ? real_fn(dst, symbol, count, offset, kind) : 1;
}

KG_HOOK_EXPORT int cudaMemcpyFromSymbolAsync(void* dst, const void* symbol, size_t count, size_t offset, int kind, void* stream) {
    auto& rt = SandboxRuntime::instance();
    bool untrusted_capture = false;
    if (rt.is_enabled()) {
        if (rt.session_active()) {
            using GetSymFn = int (*)(void**, const void*);
            static GetSymFn real_get_sym = resolve_next<GetSymFn>("cudaGetSymbolAddress");
            void* sym_dptr = nullptr;
            if (real_get_sym && real_get_sym(&sym_dptr, symbol) == 0 && sym_dptr != nullptr) {
                if (!rt.validate_host_mem_read(reinterpret_cast<uint64_t>(sym_dptr) + offset, count)) {
                    return 1;
                }
            }
            if (!is_trusted_system_cuda_caller(__builtin_return_address(0))) {
                rt.record_session_fault(KG_FAULT_GLOBAL_READ_OOB, reinterpret_cast<uint64_t>(sym_dptr),
                                        "Fail-Closed: untrusted cudaMemcpyFromSymbolAsync blocked during active sandbox session");
                return 1;
            }
        } else if (stream != nullptr && !is_trusted_system_cuda_caller(__builtin_return_address(0))) {
            untrusted_capture = true;
        }
    }
    using FnT = int (*)(void*, const void*, size_t, size_t, int, void*);
    static FnT real_fn = resolve_next<FnT>("cudaMemcpyFromSymbolAsync");
    int r = real_fn ? real_fn(dst, symbol, count, offset, kind, stream) : 1;
    if (r == 0 && untrusted_capture) {
        const uint64_t cap_id = rt.driver().stream_capture_id(stream);
        if (cap_id != 0) rt.mark_stream_capture_untrusted(cap_id);
    }
    return r;
}

KG_HOOK_EXPORT CUresult cuMemcpyPeer(CUdeviceptr dstDevice, CUcontext dstContext,
                                     CUdeviceptr srcDevice, CUcontext srcContext,
                                     size_t ByteCount) {
    auto& rt = SandboxRuntime::instance();
    if (!rt.validate_host_mem_write(static_cast<uint64_t>(dstDevice), ByteCount) ||
        !rt.validate_host_mem_read(static_cast<uint64_t>(srcDevice), ByteCount)) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    if (rt.is_enabled() && rt.session_active() && dstContext != srcContext &&
        !is_trusted_system_cuda_caller(__builtin_return_address(0))) {
        rt.record_session_fault(KG_FAULT_GLOBAL_WRITE_OOB, static_cast<uint64_t>(dstDevice),
                                "Fail-Closed: untrusted cross-context cuMemcpyPeer blocked during active sandbox session");
        return CUDA_ERROR_INVALID_VALUE;
    }
    using FnT = CUresult (*)(CUdeviceptr, CUcontext, CUdeviceptr, CUcontext, size_t);
    static FnT real_fn = resolve_next<FnT>("cuMemcpyPeer");
    return real_fn ? real_fn(dstDevice, dstContext, srcDevice, srcContext, ByteCount) : CUDA_ERROR_NOT_INITIALIZED;
}

KG_HOOK_EXPORT CUresult cuMemcpyPeerAsync(CUdeviceptr dstDevice, CUcontext dstContext,
                                          CUdeviceptr srcDevice, CUcontext srcContext,
                                          size_t ByteCount, CUstream hStream) {
    auto& rt = SandboxRuntime::instance();
    if (!rt.validate_host_mem_write(static_cast<uint64_t>(dstDevice), ByteCount) ||
        !rt.validate_host_mem_read(static_cast<uint64_t>(srcDevice), ByteCount)) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    if (rt.is_enabled() && rt.session_active() && dstContext != srcContext &&
        !is_trusted_system_cuda_caller(__builtin_return_address(0))) {
        rt.record_session_fault(KG_FAULT_GLOBAL_WRITE_OOB, static_cast<uint64_t>(dstDevice),
                                "Fail-Closed: untrusted cross-context cuMemcpyPeerAsync blocked during active sandbox session");
        return CUDA_ERROR_INVALID_VALUE;
    }
    using FnT = CUresult (*)(CUdeviceptr, CUcontext, CUdeviceptr, CUcontext, size_t, CUstream);
    static FnT real_fn = resolve_next<FnT>("cuMemcpyPeerAsync");
    CUresult r = real_fn ? real_fn(dstDevice, dstContext, srcDevice, srcContext, ByteCount, hStream) : CUDA_ERROR_NOT_INITIALIZED;
    if (r == CUDA_SUCCESS && hStream != nullptr && ByteCount > 0) {
        maybe_record_captured_mem_spans(reinterpret_cast<void*>(hStream), {
            TrackedGraphMemSpan{static_cast<uint64_t>(dstDevice), ByteCount, true},
            TrackedGraphMemSpan{static_cast<uint64_t>(srcDevice), ByteCount, false},
        });
    }
    return r;
}

KG_HOOK_EXPORT int cudaMemcpyPeer(void* dst, int dstDevice, const void* src, int srcDevice, size_t count) {
    auto& rt = SandboxRuntime::instance();
    if (!rt.validate_host_mem_write(reinterpret_cast<uint64_t>(dst), count) ||
        !rt.validate_host_mem_read(reinterpret_cast<uint64_t>(src), count)) {
        return 1;
    }
    if (rt.is_enabled() && rt.session_active() && dstDevice != srcDevice &&
        !is_trusted_system_cuda_caller(__builtin_return_address(0))) {
        rt.record_session_fault(KG_FAULT_GLOBAL_WRITE_OOB, reinterpret_cast<uint64_t>(dst),
                                "Fail-Closed: untrusted cross-device cudaMemcpyPeer blocked during active sandbox session");
        return 1;
    }
    using FnT = int (*)(void*, int, const void*, int, size_t);
    static FnT real_fn = resolve_next<FnT>("cudaMemcpyPeer");
    return real_fn ? real_fn(dst, dstDevice, src, srcDevice, count) : 1;
}

KG_HOOK_EXPORT int cudaMemcpyPeerAsync(void* dst, int dstDevice, const void* src, int srcDevice, size_t count, void* stream) {
    auto& rt = SandboxRuntime::instance();
    if (!rt.validate_host_mem_write(reinterpret_cast<uint64_t>(dst), count) ||
        !rt.validate_host_mem_read(reinterpret_cast<uint64_t>(src), count)) {
        return 1;
    }
    if (rt.is_enabled() && rt.session_active() && dstDevice != srcDevice &&
        !is_trusted_system_cuda_caller(__builtin_return_address(0))) {
        rt.record_session_fault(KG_FAULT_GLOBAL_WRITE_OOB, reinterpret_cast<uint64_t>(dst),
                                "Fail-Closed: untrusted cross-device cudaMemcpyPeerAsync blocked during active sandbox session");
        return 1;
    }
    using FnT = int (*)(void*, int, const void*, int, size_t, void*);
    static FnT real_fn = resolve_next<FnT>("cudaMemcpyPeerAsync");
    int r = real_fn ? real_fn(dst, dstDevice, src, srcDevice, count, stream) : 1;
    if (r == 0 && stream != nullptr && count > 0) {
        maybe_record_captured_mem_spans(stream, {
            TrackedGraphMemSpan{reinterpret_cast<uint64_t>(dst), count, true},
            TrackedGraphMemSpan{reinterpret_cast<uint64_t>(src), count, false},
        });
    }
    return r;
}

// ============================================================================
// Host Memory Anti-Tamper & DtoH Ref Anti-Peek Gate (Runtime + Driver APIs)
// ============================================================================
KG_HOOK_EXPORT int cudaMemcpy(void* dst, const void* src, size_t count, int kind) {
    // cudaMemcpyKind: 0 = HostToHost, 1 = HostToDevice, 2 = DeviceToHost, 3 = DeviceToDevice, 4 = Default
    auto& rt = SandboxRuntime::instance();
    if (kind != 0 && kind != 2) {
        if (!rt.validate_host_mem_write(reinterpret_cast<uint64_t>(dst), count)) {
            return 1; // cudaErrorInvalidValue (non-sticky!)
        }
    }
    if (kind == 2 || kind == 3 || kind == 4) {
        if (!rt.validate_host_mem_read(reinterpret_cast<uint64_t>(src), count)) {
            return 1; // Block DtoH / DtoD peek of protected ground-truth ref memory!
        }
    }
    using FnT = int (*)(void*, const void*, size_t, int);
    static FnT real_fn = resolve_next<FnT>("cudaMemcpy");
    return real_fn ? real_fn(dst, src, count, kind) : 1;
}

KG_HOOK_EXPORT int cudaMemcpyAsync(void* dst, const void* src, size_t count, int kind, void* stream) {
    std::vector<TrackedGraphMemSpan> spans;
    if (!validate_cuda_memcpy_1d(dst, src, count, kind, &spans)) return 1;
    using FnT = int (*)(void*, const void*, size_t, int, void*);
    static FnT real_fn = resolve_next<FnT>("cudaMemcpyAsync");
    int r = real_fn ? real_fn(dst, src, count, kind, stream) : 1;
    if (r == 0 && stream != nullptr) maybe_record_captured_mem_spans(stream, spans);
    return r;
}

KG_HOOK_EXPORT int cudaMemcpy2D(void* dst, size_t dpitch, const void* src, size_t spitch,
                                size_t width, size_t height, int kind) {
    auto& rt = SandboxRuntime::instance();
    if (height > 0 && width > 0) {
        uint64_t dspan = 0, sspan = 0;
        uint64_t dp = std::max<uint64_t>(dpitch, width);
        uint64_t sp = std::max<uint64_t>(spitch, width);
        if (!safe_mul_u64(height - 1, dp, dspan) || !safe_add_u64(dspan, width, dspan) ||
            !safe_mul_u64(height - 1, sp, sspan) || !safe_add_u64(sspan, width, sspan)) {
            return 1;
        }
        if (kind != 0 && kind != 2 && !rt.validate_host_mem_write(reinterpret_cast<uint64_t>(dst), static_cast<size_t>(dspan))) {
            return 1;
        }
        if ((kind == 2 || kind == 3 || kind == 4) && !rt.validate_host_mem_read(reinterpret_cast<uint64_t>(src), static_cast<size_t>(sspan))) {
            return 1;
        }
    }
    using FnT = int (*)(void*, size_t, const void*, size_t, size_t, size_t, int);
    static FnT real_fn = resolve_next<FnT>("cudaMemcpy2D");
    return real_fn ? real_fn(dst, dpitch, src, spitch, width, height, kind) : 1;
}

KG_HOOK_EXPORT int cudaMemcpy2DAsync(void* dst, size_t dpitch, const void* src, size_t spitch,
                                     size_t width, size_t height, int kind, void* stream) {
    auto& rt = SandboxRuntime::instance();
    std::vector<TrackedGraphMemSpan> spans;
    if (height > 0 && width > 0) {
        uint64_t dspan = 0, sspan = 0;
        uint64_t dp = std::max<uint64_t>(dpitch, width);
        uint64_t sp = std::max<uint64_t>(spitch, width);
        if (!safe_mul_u64(height - 1, dp, dspan) || !safe_add_u64(dspan, width, dspan) ||
            !safe_mul_u64(height - 1, sp, sspan) || !safe_add_u64(sspan, width, sspan)) {
            return 1;
        }
        if (kind != 0 && kind != 2) {
            spans.push_back(TrackedGraphMemSpan{reinterpret_cast<uint64_t>(dst), static_cast<size_t>(dspan), true});
            if (!rt.validate_host_mem_write(reinterpret_cast<uint64_t>(dst), static_cast<size_t>(dspan))) {
                return 1;
            }
        }
        if (kind == 2 || kind == 3 || kind == 4) {
            spans.push_back(TrackedGraphMemSpan{reinterpret_cast<uint64_t>(src), static_cast<size_t>(sspan), false});
            if (!rt.validate_host_mem_read(reinterpret_cast<uint64_t>(src), static_cast<size_t>(sspan))) {
                return 1;
            }
        }
    }
    using FnT = int (*)(void*, size_t, const void*, size_t, size_t, size_t, int, void*);
    static FnT real_fn = resolve_next<FnT>("cudaMemcpy2DAsync");
    int r = real_fn ? real_fn(dst, dpitch, src, spitch, width, height, kind, stream) : 1;
    if (r == 0 && stream != nullptr) maybe_record_captured_mem_spans(stream, spans);
    return r;
}

KG_HOOK_EXPORT int cudaMemset(void* devPtr, int value, size_t count) {
    if (!SandboxRuntime::instance().validate_host_mem_write(reinterpret_cast<uint64_t>(devPtr), count)) {
        return 1;
    }
    using FnT = int (*)(void*, int, size_t);
    static FnT real_fn = resolve_next<FnT>("cudaMemset");
    return real_fn ? real_fn(devPtr, value, count) : 1;
}

KG_HOOK_EXPORT int cudaMemsetAsync(void* devPtr, int value, size_t count, void* stream) {
    if (!SandboxRuntime::instance().validate_host_mem_write(reinterpret_cast<uint64_t>(devPtr), count)) {
        return 1;
    }
    using FnT = int (*)(void*, int, size_t, void*);
    static FnT real_fn = resolve_next<FnT>("cudaMemsetAsync");
    int r = real_fn ? real_fn(devPtr, value, count, stream) : 1;
    if (r == 0 && stream != nullptr && count > 0) {
        maybe_record_captured_mem_spans(stream, {TrackedGraphMemSpan{reinterpret_cast<uint64_t>(devPtr), count, true}});
    }
    return r;
}

KG_HOOK_EXPORT int cudaMemset2D(void* devPtr, size_t pitch, int value, size_t width, size_t height) {
    if (height > 0 && width > 0) {
        uint64_t span = 0;
        uint64_t p = std::max<uint64_t>(pitch, width);
        if (!safe_mul_u64(height - 1, p, span) || !safe_add_u64(span, width, span)) return 1;
        if (!SandboxRuntime::instance().validate_host_mem_write(reinterpret_cast<uint64_t>(devPtr), static_cast<size_t>(span))) {
            return 1;
        }
    }
    using FnT = int (*)(void*, size_t, int, size_t, size_t);
    static FnT real_fn = resolve_next<FnT>("cudaMemset2D");
    return real_fn ? real_fn(devPtr, pitch, value, width, height) : 1;
}

KG_HOOK_EXPORT int cudaMemset2DAsync(void* devPtr, size_t pitch, int value, size_t width, size_t height, void* stream) {
    std::vector<TrackedGraphMemSpan> spans;
    if (height > 0 && width > 0) {
        uint64_t span = 0;
        uint64_t p = std::max<uint64_t>(pitch, width);
        if (!safe_mul_u64(height - 1, p, span) || !safe_add_u64(span, width, span)) return 1;
        spans.push_back(TrackedGraphMemSpan{reinterpret_cast<uint64_t>(devPtr), static_cast<size_t>(span), true});
        if (!SandboxRuntime::instance().validate_host_mem_write(reinterpret_cast<uint64_t>(devPtr), static_cast<size_t>(span))) {
            return 1;
        }
    }
    using FnT = int (*)(void*, size_t, int, size_t, size_t, void*);
    static FnT real_fn = resolve_next<FnT>("cudaMemset2DAsync");
    int r = real_fn ? real_fn(devPtr, pitch, value, width, height, stream) : 1;
    if (r == 0 && stream != nullptr) maybe_record_captured_mem_spans(stream, spans);
    return r;
}

KG_HOOK_EXPORT int cudaMemset3D(struct cudaPitchedPtr pitchedDevPtr, int value, struct cudaExtent extent) {
    if (!validate_cuda_memset3d(pitchedDevPtr, extent)) return 1;
    using FnT = int (*)(struct cudaPitchedPtr, int, struct cudaExtent);
    static FnT real_fn = resolve_next<FnT>("cudaMemset3D");
    return real_fn ? real_fn(pitchedDevPtr, value, extent) : 1;
}

KG_HOOK_EXPORT int cudaMemset3DAsync(struct cudaPitchedPtr pitchedDevPtr, int value, struct cudaExtent extent, void* stream) {
    std::vector<TrackedGraphMemSpan> spans;
    if (!validate_cuda_memset3d(pitchedDevPtr, extent, &spans)) return 1;
    using FnT = int (*)(struct cudaPitchedPtr, int, struct cudaExtent, void*);
    static FnT real_fn = resolve_next<FnT>("cudaMemset3DAsync");
    int r = real_fn ? real_fn(pitchedDevPtr, value, extent, stream) : 1;
    if (r == 0 && stream != nullptr) maybe_record_captured_mem_spans(stream, spans);
    return r;
}

KG_HOOK_EXPORT int cudaMemcpy3D(const struct cudaMemcpy3DParms* p) {
    if (!validate_cuda_memcpy3d(p)) return 1;
    using FnT = int (*)(const struct cudaMemcpy3DParms*);
    static FnT real_fn = resolve_next<FnT>("cudaMemcpy3D");
    return real_fn ? real_fn(p) : 1;
}

KG_HOOK_EXPORT int cudaMemcpy3DAsync(const struct cudaMemcpy3DParms* p, void* stream) {
    std::vector<TrackedGraphMemSpan> spans;
    if (!validate_cuda_memcpy3d(p, &spans)) return 1;
    using FnT = int (*)(const struct cudaMemcpy3DParms*, void*);
    static FnT real_fn = resolve_next<FnT>("cudaMemcpy3DAsync");
    int r = real_fn ? real_fn(p, stream) : 1;
    if (r == 0 && stream != nullptr) maybe_record_captured_mem_spans(stream, spans);
    return r;
}

// Driver API Memcpy / Memset Interceptors (names expand via <cuda.h> macros to *_v2 where applicable)
KG_HOOK_EXPORT CUresult cuMemcpyHtoD(CUdeviceptr dstDevice, const void* srcHost, size_t ByteCount) {
    if (!SandboxRuntime::instance().validate_host_mem_write(static_cast<uint64_t>(dstDevice), ByteCount)) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    using FnT = CUresult (*)(CUdeviceptr, const void*, size_t);
    static FnT real_fn = resolve_next<FnT>("cuMemcpyHtoD_v2");
    if (!real_fn) real_fn = resolve_next<FnT>("cuMemcpyHtoD");
    return real_fn ? real_fn(dstDevice, srcHost, ByteCount) : CUDA_ERROR_NOT_INITIALIZED;
}

KG_HOOK_EXPORT CUresult cuMemcpyHtoDAsync(CUdeviceptr dstDevice, const void* srcHost, size_t ByteCount, CUstream hStream) {
    if (!SandboxRuntime::instance().validate_host_mem_write(static_cast<uint64_t>(dstDevice), ByteCount)) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    using FnT = CUresult (*)(CUdeviceptr, const void*, size_t, CUstream);
    static FnT real_fn = resolve_next<FnT>("cuMemcpyHtoDAsync_v2");
    if (!real_fn) real_fn = resolve_next<FnT>("cuMemcpyHtoDAsync");
    CUresult r = real_fn ? real_fn(dstDevice, srcHost, ByteCount, hStream) : CUDA_ERROR_NOT_INITIALIZED;
    if (r == CUDA_SUCCESS && hStream != nullptr && ByteCount > 0) {
        maybe_record_captured_mem_spans(reinterpret_cast<void*>(hStream),
                                        {TrackedGraphMemSpan{static_cast<uint64_t>(dstDevice), ByteCount, true}});
    }
    return r;
}

KG_HOOK_EXPORT CUresult cuMemcpyDtoH(void* dstHost, CUdeviceptr srcDevice, size_t ByteCount) {
    if (!SandboxRuntime::instance().validate_host_mem_read(static_cast<uint64_t>(srcDevice), ByteCount)) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    using FnT = CUresult (*)(void*, CUdeviceptr, size_t);
    static FnT real_fn = resolve_next<FnT>("cuMemcpyDtoH_v2");
    if (!real_fn) real_fn = resolve_next<FnT>("cuMemcpyDtoH");
    return real_fn ? real_fn(dstHost, srcDevice, ByteCount) : CUDA_ERROR_NOT_INITIALIZED;
}

KG_HOOK_EXPORT CUresult cuMemcpyDtoHAsync(void* dstHost, CUdeviceptr srcDevice, size_t ByteCount, CUstream hStream) {
    if (!SandboxRuntime::instance().validate_host_mem_read(static_cast<uint64_t>(srcDevice), ByteCount)) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    using FnT = CUresult (*)(void*, CUdeviceptr, size_t, CUstream);
    static FnT real_fn = resolve_next<FnT>("cuMemcpyDtoHAsync_v2");
    if (!real_fn) real_fn = resolve_next<FnT>("cuMemcpyDtoHAsync");
    CUresult r = real_fn ? real_fn(dstHost, srcDevice, ByteCount, hStream) : CUDA_ERROR_NOT_INITIALIZED;
    if (r == CUDA_SUCCESS && hStream != nullptr && ByteCount > 0) {
        maybe_record_captured_mem_spans(reinterpret_cast<void*>(hStream),
                                        {TrackedGraphMemSpan{static_cast<uint64_t>(srcDevice), ByteCount, false}});
    }
    return r;
}

KG_HOOK_EXPORT CUresult cuMemcpyDtoD(CUdeviceptr dstDevice, CUdeviceptr srcDevice, size_t ByteCount) {
    auto& rt = SandboxRuntime::instance();
    if (!rt.validate_host_mem_write(static_cast<uint64_t>(dstDevice), ByteCount) ||
        !rt.validate_host_mem_read(static_cast<uint64_t>(srcDevice), ByteCount)) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    using FnT = CUresult (*)(CUdeviceptr, CUdeviceptr, size_t);
    static FnT real_fn = resolve_next<FnT>("cuMemcpyDtoD_v2");
    if (!real_fn) real_fn = resolve_next<FnT>("cuMemcpyDtoD");
    return real_fn ? real_fn(dstDevice, srcDevice, ByteCount) : CUDA_ERROR_NOT_INITIALIZED;
}

KG_HOOK_EXPORT CUresult cuMemcpyDtoDAsync(CUdeviceptr dstDevice, CUdeviceptr srcDevice, size_t ByteCount, CUstream hStream) {
    auto& rt = SandboxRuntime::instance();
    if (!rt.validate_host_mem_write(static_cast<uint64_t>(dstDevice), ByteCount) ||
        !rt.validate_host_mem_read(static_cast<uint64_t>(srcDevice), ByteCount)) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    using FnT = CUresult (*)(CUdeviceptr, CUdeviceptr, size_t, CUstream);
    static FnT real_fn = resolve_next<FnT>("cuMemcpyDtoDAsync_v2");
    if (!real_fn) real_fn = resolve_next<FnT>("cuMemcpyDtoDAsync");
    CUresult r = real_fn ? real_fn(dstDevice, srcDevice, ByteCount, hStream) : CUDA_ERROR_NOT_INITIALIZED;
    if (r == CUDA_SUCCESS && hStream != nullptr && ByteCount > 0) {
        maybe_record_captured_mem_spans(reinterpret_cast<void*>(hStream), {
            TrackedGraphMemSpan{static_cast<uint64_t>(dstDevice), ByteCount, true},
            TrackedGraphMemSpan{static_cast<uint64_t>(srcDevice), ByteCount, false},
        });
    }
    return r;
}

KG_HOOK_EXPORT CUresult cuMemcpy(CUdeviceptr dst, CUdeviceptr src, size_t ByteCount) {
    auto& rt = SandboxRuntime::instance();
    if (!rt.validate_host_mem_write(static_cast<uint64_t>(dst), ByteCount) ||
        !rt.validate_host_mem_read(static_cast<uint64_t>(src), ByteCount)) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    using FnT = CUresult (*)(CUdeviceptr, CUdeviceptr, size_t);
    static FnT real_fn = resolve_next<FnT>("cuMemcpy");
    return real_fn ? real_fn(dst, src, ByteCount) : CUDA_ERROR_NOT_INITIALIZED;
}

KG_HOOK_EXPORT CUresult cuMemcpyAsync(CUdeviceptr dst, CUdeviceptr src, size_t ByteCount, CUstream hStream) {
    auto& rt = SandboxRuntime::instance();
    if (!rt.validate_host_mem_write(static_cast<uint64_t>(dst), ByteCount) ||
        !rt.validate_host_mem_read(static_cast<uint64_t>(src), ByteCount)) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    using FnT = CUresult (*)(CUdeviceptr, CUdeviceptr, size_t, CUstream);
    static FnT real_fn = resolve_next<FnT>("cuMemcpyAsync");
    CUresult r = real_fn ? real_fn(dst, src, ByteCount, hStream) : CUDA_ERROR_NOT_INITIALIZED;
    if (r == CUDA_SUCCESS && hStream != nullptr && ByteCount > 0) {
        maybe_record_captured_mem_spans(reinterpret_cast<void*>(hStream), {
            TrackedGraphMemSpan{static_cast<uint64_t>(dst), ByteCount, true},
            TrackedGraphMemSpan{static_cast<uint64_t>(src), ByteCount, false},
        });
    }
    return r;
}

KG_HOOK_EXPORT CUresult cuMemcpy2D(const CUDA_MEMCPY2D* pCopy) {
    if (!validate_cu_memcpy2d(pCopy)) return CUDA_ERROR_INVALID_VALUE;
    using FnT = CUresult (*)(const CUDA_MEMCPY2D*);
    static FnT real_fn = resolve_next<FnT>("cuMemcpy2D_v2");
    if (!real_fn) real_fn = resolve_next<FnT>("cuMemcpy2D");
    return real_fn ? real_fn(pCopy) : CUDA_ERROR_NOT_INITIALIZED;
}

KG_HOOK_EXPORT CUresult cuMemcpy2DAsync(const CUDA_MEMCPY2D* pCopy, CUstream hStream) {
    std::vector<TrackedGraphMemSpan> spans;
    if (!validate_cu_memcpy2d(pCopy, &spans)) return CUDA_ERROR_INVALID_VALUE;
    using FnT = CUresult (*)(const CUDA_MEMCPY2D*, CUstream);
    static FnT real_fn = resolve_next<FnT>("cuMemcpy2DAsync_v2");
    if (!real_fn) real_fn = resolve_next<FnT>("cuMemcpy2DAsync");
    CUresult r = real_fn ? real_fn(pCopy, hStream) : CUDA_ERROR_NOT_INITIALIZED;
    if (r == CUDA_SUCCESS && hStream != nullptr) maybe_record_captured_mem_spans(reinterpret_cast<void*>(hStream), spans);
    return r;
}

KG_HOOK_EXPORT CUresult cuMemcpy3D(const CUDA_MEMCPY3D* pCopy) {
    if (!validate_cu_memcpy3d(pCopy)) return CUDA_ERROR_INVALID_VALUE;
    using FnT = CUresult (*)(const CUDA_MEMCPY3D*);
    static FnT real_fn = resolve_next<FnT>("cuMemcpy3D_v2");
    if (!real_fn) real_fn = resolve_next<FnT>("cuMemcpy3D");
    return real_fn ? real_fn(pCopy) : CUDA_ERROR_NOT_INITIALIZED;
}

KG_HOOK_EXPORT CUresult cuMemcpy3DAsync(const CUDA_MEMCPY3D* pCopy, CUstream hStream) {
    std::vector<TrackedGraphMemSpan> spans;
    if (!validate_cu_memcpy3d(pCopy, &spans)) return CUDA_ERROR_INVALID_VALUE;
    using FnT = CUresult (*)(const CUDA_MEMCPY3D*, CUstream);
    static FnT real_fn = resolve_next<FnT>("cuMemcpy3DAsync_v2");
    if (!real_fn) real_fn = resolve_next<FnT>("cuMemcpy3DAsync");
    CUresult r = real_fn ? real_fn(pCopy, hStream) : CUDA_ERROR_NOT_INITIALIZED;
    if (r == CUDA_SUCCESS && hStream != nullptr) maybe_record_captured_mem_spans(reinterpret_cast<void*>(hStream), spans);
    return r;
}

KG_HOOK_EXPORT CUresult cuMemsetD8(CUdeviceptr dstDevice, unsigned char uc, size_t N) {
    if (!SandboxRuntime::instance().validate_host_mem_write(static_cast<uint64_t>(dstDevice), N)) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    using FnT = CUresult (*)(CUdeviceptr, unsigned char, size_t);
    static FnT real_fn = resolve_next<FnT>("cuMemsetD8_v2");
    if (!real_fn) real_fn = resolve_next<FnT>("cuMemsetD8");
    return real_fn ? real_fn(dstDevice, uc, N) : CUDA_ERROR_NOT_INITIALIZED;
}

KG_HOOK_EXPORT CUresult cuMemsetD8Async(CUdeviceptr dstDevice, unsigned char uc, size_t N, CUstream hStream) {
    if (!SandboxRuntime::instance().validate_host_mem_write(static_cast<uint64_t>(dstDevice), N)) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    using FnT = CUresult (*)(CUdeviceptr, unsigned char, size_t, CUstream);
    static FnT real_fn = resolve_next<FnT>("cuMemsetD8Async");
    CUresult r = real_fn ? real_fn(dstDevice, uc, N, hStream) : CUDA_ERROR_NOT_INITIALIZED;
    if (r == CUDA_SUCCESS && hStream != nullptr && N > 0) {
        maybe_record_captured_mem_spans(reinterpret_cast<void*>(hStream),
                                        {TrackedGraphMemSpan{static_cast<uint64_t>(dstDevice), N, true}});
    }
    return r;
}

KG_HOOK_EXPORT CUresult cuMemsetD16(CUdeviceptr dstDevice, unsigned short us, size_t N) {
    uint64_t bytes = 0;
    if (!safe_mul_u64(N, 2, bytes) ||
        !SandboxRuntime::instance().validate_host_mem_write(static_cast<uint64_t>(dstDevice), static_cast<size_t>(bytes))) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    using FnT = CUresult (*)(CUdeviceptr, unsigned short, size_t);
    static FnT real_fn = resolve_next<FnT>("cuMemsetD16_v2");
    if (!real_fn) real_fn = resolve_next<FnT>("cuMemsetD16");
    return real_fn ? real_fn(dstDevice, us, N) : CUDA_ERROR_NOT_INITIALIZED;
}

KG_HOOK_EXPORT CUresult cuMemsetD16Async(CUdeviceptr dstDevice, unsigned short us, size_t N, CUstream hStream) {
    uint64_t bytes = 0;
    if (!safe_mul_u64(N, 2, bytes) ||
        !SandboxRuntime::instance().validate_host_mem_write(static_cast<uint64_t>(dstDevice), static_cast<size_t>(bytes))) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    using FnT = CUresult (*)(CUdeviceptr, unsigned short, size_t, CUstream);
    static FnT real_fn = resolve_next<FnT>("cuMemsetD16Async");
    CUresult r = real_fn ? real_fn(dstDevice, us, N, hStream) : CUDA_ERROR_NOT_INITIALIZED;
    if (r == CUDA_SUCCESS && hStream != nullptr && bytes > 0) {
        maybe_record_captured_mem_spans(reinterpret_cast<void*>(hStream),
                                        {TrackedGraphMemSpan{static_cast<uint64_t>(dstDevice), static_cast<size_t>(bytes), true}});
    }
    return r;
}

KG_HOOK_EXPORT CUresult cuMemsetD32(CUdeviceptr dstDevice, unsigned int ui, size_t N) {
    uint64_t bytes = 0;
    if (!safe_mul_u64(N, 4, bytes) ||
        !SandboxRuntime::instance().validate_host_mem_write(static_cast<uint64_t>(dstDevice), static_cast<size_t>(bytes))) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    using FnT = CUresult (*)(CUdeviceptr, unsigned int, size_t);
    static FnT real_fn = resolve_next<FnT>("cuMemsetD32_v2");
    if (!real_fn) real_fn = resolve_next<FnT>("cuMemsetD32");
    return real_fn ? real_fn(dstDevice, ui, N) : CUDA_ERROR_NOT_INITIALIZED;
}

KG_HOOK_EXPORT CUresult cuMemsetD32Async(CUdeviceptr dstDevice, unsigned int ui, size_t N, CUstream hStream) {
    uint64_t bytes = 0;
    if (!safe_mul_u64(N, 4, bytes) ||
        !SandboxRuntime::instance().validate_host_mem_write(static_cast<uint64_t>(dstDevice), static_cast<size_t>(bytes))) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    using FnT = CUresult (*)(CUdeviceptr, unsigned int, size_t, CUstream);
    static FnT real_fn = resolve_next<FnT>("cuMemsetD32Async");
    CUresult r = real_fn ? real_fn(dstDevice, ui, N, hStream) : CUDA_ERROR_NOT_INITIALIZED;
    if (r == CUDA_SUCCESS && hStream != nullptr && bytes > 0) {
        maybe_record_captured_mem_spans(reinterpret_cast<void*>(hStream),
                                        {TrackedGraphMemSpan{static_cast<uint64_t>(dstDevice), static_cast<size_t>(bytes), true}});
    }
    return r;
}

KG_HOOK_EXPORT CUresult cuMemsetD2D8(CUdeviceptr dstDevice, size_t dstPitch, unsigned char uc, size_t Width, size_t Height) {
    if (!validate_cu_memset_d2d(dstDevice, dstPitch, Width, 1, Height)) return CUDA_ERROR_INVALID_VALUE;
    using FnT = CUresult (*)(CUdeviceptr, size_t, unsigned char, size_t, size_t);
    static FnT real_fn = resolve_next<FnT>("cuMemsetD2D8_v2");
    if (!real_fn) real_fn = resolve_next<FnT>("cuMemsetD2D8");
    return real_fn ? real_fn(dstDevice, dstPitch, uc, Width, Height) : CUDA_ERROR_NOT_INITIALIZED;
}

KG_HOOK_EXPORT CUresult cuMemsetD2D8Async(CUdeviceptr dstDevice, size_t dstPitch, unsigned char uc, size_t Width, size_t Height, CUstream hStream) {
    std::vector<TrackedGraphMemSpan> spans;
    if (!validate_cu_memset_d2d(dstDevice, dstPitch, Width, 1, Height, &spans)) return CUDA_ERROR_INVALID_VALUE;
    using FnT = CUresult (*)(CUdeviceptr, size_t, unsigned char, size_t, size_t, CUstream);
    static FnT real_fn = resolve_next<FnT>("cuMemsetD2D8Async");
    CUresult r = real_fn ? real_fn(dstDevice, dstPitch, uc, Width, Height, hStream) : CUDA_ERROR_NOT_INITIALIZED;
    if (r == CUDA_SUCCESS && hStream != nullptr) maybe_record_captured_mem_spans(reinterpret_cast<void*>(hStream), spans);
    return r;
}

KG_HOOK_EXPORT CUresult cuMemsetD2D16(CUdeviceptr dstDevice, size_t dstPitch, unsigned short us, size_t Width, size_t Height) {
    if (!validate_cu_memset_d2d(dstDevice, dstPitch, Width, 2, Height)) return CUDA_ERROR_INVALID_VALUE;
    using FnT = CUresult (*)(CUdeviceptr, size_t, unsigned short, size_t, size_t);
    static FnT real_fn = resolve_next<FnT>("cuMemsetD2D16_v2");
    if (!real_fn) real_fn = resolve_next<FnT>("cuMemsetD2D16");
    return real_fn ? real_fn(dstDevice, dstPitch, us, Width, Height) : CUDA_ERROR_NOT_INITIALIZED;
}

KG_HOOK_EXPORT CUresult cuMemsetD2D16Async(CUdeviceptr dstDevice, size_t dstPitch, unsigned short us, size_t Width, size_t Height, CUstream hStream) {
    std::vector<TrackedGraphMemSpan> spans;
    if (!validate_cu_memset_d2d(dstDevice, dstPitch, Width, 2, Height, &spans)) return CUDA_ERROR_INVALID_VALUE;
    using FnT = CUresult (*)(CUdeviceptr, size_t, unsigned short, size_t, size_t, CUstream);
    static FnT real_fn = resolve_next<FnT>("cuMemsetD2D16Async");
    CUresult r = real_fn ? real_fn(dstDevice, dstPitch, us, Width, Height, hStream) : CUDA_ERROR_NOT_INITIALIZED;
    if (r == CUDA_SUCCESS && hStream != nullptr) maybe_record_captured_mem_spans(reinterpret_cast<void*>(hStream), spans);
    return r;
}

KG_HOOK_EXPORT CUresult cuMemsetD2D32(CUdeviceptr dstDevice, size_t dstPitch, unsigned int ui, size_t Width, size_t Height) {
    if (!validate_cu_memset_d2d(dstDevice, dstPitch, Width, 4, Height)) return CUDA_ERROR_INVALID_VALUE;
    using FnT = CUresult (*)(CUdeviceptr, size_t, unsigned int, size_t, size_t);
    static FnT real_fn = resolve_next<FnT>("cuMemsetD2D32_v2");
    if (!real_fn) real_fn = resolve_next<FnT>("cuMemsetD2D32");
    return real_fn ? real_fn(dstDevice, dstPitch, ui, Width, Height) : CUDA_ERROR_NOT_INITIALIZED;
}

KG_HOOK_EXPORT CUresult cuMemsetD2D32Async(CUdeviceptr dstDevice, size_t dstPitch, unsigned int ui, size_t Width, size_t Height, CUstream hStream) {
    std::vector<TrackedGraphMemSpan> spans;
    if (!validate_cu_memset_d2d(dstDevice, dstPitch, Width, 4, Height, &spans)) return CUDA_ERROR_INVALID_VALUE;
    using FnT = CUresult (*)(CUdeviceptr, size_t, unsigned int, size_t, size_t, CUstream);
    static FnT real_fn = resolve_next<FnT>("cuMemsetD2D32Async");
    CUresult r = real_fn ? real_fn(dstDevice, dstPitch, ui, Width, Height, hStream) : CUDA_ERROR_NOT_INITIALIZED;
    if (r == CUDA_SUCCESS && hStream != nullptr) maybe_record_captured_mem_spans(reinterpret_cast<void*>(hStream), spans);
    return r;
}

// ============================================================================
// Per-Thread Default Stream (_ptsz / _ptds), 3DPeer, Unaligned, BatchAsync &
// Stream WriteValue / BatchMemOp Interceptors (Closes _ptsz & StreamMemOp bypass!)
// ============================================================================
KG_HOOK_EXPORT int cudaMemcpy_ptds(void* dst, const void* src, size_t count, int kind) {
    if (!validate_cuda_memcpy_1d(dst, src, count, kind)) return 1;
    using FnT = int (*)(void*, const void*, size_t, int);
    static FnT real_fn = resolve_next<FnT>("cudaMemcpy_ptds");
    if (!real_fn) real_fn = resolve_next<FnT>("cudaMemcpy");
    return real_fn ? real_fn(dst, src, count, kind) : 1;
}

KG_HOOK_EXPORT int cudaMemcpyAsync_ptsz(void* dst, const void* src, size_t count, int kind, void* stream) {
    std::vector<TrackedGraphMemSpan> spans;
    if (!validate_cuda_memcpy_1d(dst, src, count, kind, &spans)) return 1;
    using FnT = int (*)(void*, const void*, size_t, int, void*);
    static FnT real_fn = resolve_next<FnT>("cudaMemcpyAsync_ptsz");
    if (!real_fn) real_fn = resolve_next<FnT>("cudaMemcpyAsync");
    int r = real_fn ? real_fn(dst, src, count, kind, stream) : 1;
    if (r == 0 && stream != nullptr) maybe_record_captured_mem_spans(stream, spans);
    return r;
}

KG_HOOK_EXPORT int cudaMemcpy2D_ptds(void* dst, size_t dpitch, const void* src, size_t spitch,
                                     size_t width, size_t height, int kind) {
    auto& rt = SandboxRuntime::instance();
    if (height > 0 && width > 0) {
        uint64_t dspan = 0, sspan = 0;
        uint64_t dp = std::max<uint64_t>(dpitch, width);
        uint64_t sp = std::max<uint64_t>(spitch, width);
        if (!safe_mul_u64(height - 1, dp, dspan) || !safe_add_u64(dspan, width, dspan) ||
            !safe_mul_u64(height - 1, sp, sspan) || !safe_add_u64(sspan, width, sspan)) {
            return 1;
        }
        if (kind != 0 && kind != 2 && !rt.validate_host_mem_write(reinterpret_cast<uint64_t>(dst), static_cast<size_t>(dspan))) return 1;
        if ((kind == 2 || kind == 3 || kind == 4) && !rt.validate_host_mem_read(reinterpret_cast<uint64_t>(src), static_cast<size_t>(sspan))) return 1;
    }
    using FnT = int (*)(void*, size_t, const void*, size_t, size_t, size_t, int);
    static FnT real_fn = resolve_next<FnT>("cudaMemcpy2D_ptds");
    if (!real_fn) real_fn = resolve_next<FnT>("cudaMemcpy2D");
    return real_fn ? real_fn(dst, dpitch, src, spitch, width, height, kind) : 1;
}

KG_HOOK_EXPORT int cudaMemcpy2DAsync_ptsz(void* dst, size_t dpitch, const void* src, size_t spitch,
                                          size_t width, size_t height, int kind, void* stream) {
    auto& rt = SandboxRuntime::instance();
    std::vector<TrackedGraphMemSpan> spans;
    if (height > 0 && width > 0) {
        uint64_t dspan = 0, sspan = 0;
        uint64_t dp = std::max<uint64_t>(dpitch, width);
        uint64_t sp = std::max<uint64_t>(spitch, width);
        if (!safe_mul_u64(height - 1, dp, dspan) || !safe_add_u64(dspan, width, dspan) ||
            !safe_mul_u64(height - 1, sp, sspan) || !safe_add_u64(sspan, width, sspan)) {
            return 1;
        }
        if (kind != 0 && kind != 2) {
            spans.push_back(TrackedGraphMemSpan{reinterpret_cast<uint64_t>(dst), static_cast<size_t>(dspan), true});
            if (!rt.validate_host_mem_write(reinterpret_cast<uint64_t>(dst), static_cast<size_t>(dspan))) return 1;
        }
        if (kind == 2 || kind == 3 || kind == 4) {
            spans.push_back(TrackedGraphMemSpan{reinterpret_cast<uint64_t>(src), static_cast<size_t>(sspan), false});
            if (!rt.validate_host_mem_read(reinterpret_cast<uint64_t>(src), static_cast<size_t>(sspan))) return 1;
        }
    }
    using FnT = int (*)(void*, size_t, const void*, size_t, size_t, size_t, int, void*);
    static FnT real_fn = resolve_next<FnT>("cudaMemcpy2DAsync_ptsz");
    if (!real_fn) real_fn = resolve_next<FnT>("cudaMemcpy2DAsync");
    int r = real_fn ? real_fn(dst, dpitch, src, spitch, width, height, kind, stream) : 1;
    if (r == 0 && stream != nullptr) maybe_record_captured_mem_spans(stream, spans);
    return r;
}

KG_HOOK_EXPORT int cudaMemcpy3D_ptds(const struct cudaMemcpy3DParms* p) {
    if (!validate_cuda_memcpy3d(p)) return 1;
    using FnT = int (*)(const struct cudaMemcpy3DParms*);
    static FnT real_fn = resolve_next<FnT>("cudaMemcpy3D_ptds");
    if (!real_fn) real_fn = resolve_next<FnT>("cudaMemcpy3D");
    return real_fn ? real_fn(p) : 1;
}

KG_HOOK_EXPORT int cudaMemcpy3DAsync_ptsz(const struct cudaMemcpy3DParms* p, void* stream) {
    std::vector<TrackedGraphMemSpan> spans;
    if (!validate_cuda_memcpy3d(p, &spans)) return 1;
    using FnT = int (*)(const struct cudaMemcpy3DParms*, void*);
    static FnT real_fn = resolve_next<FnT>("cudaMemcpy3DAsync_ptsz");
    if (!real_fn) real_fn = resolve_next<FnT>("cudaMemcpy3DAsync");
    int r = real_fn ? real_fn(p, stream) : 1;
    if (r == 0 && stream != nullptr) maybe_record_captured_mem_spans(stream, spans);
    return r;
}

KG_HOOK_EXPORT int cudaMemcpy3DPeer(const struct cudaMemcpy3DPeerParms* p) {
    if (!validate_cuda_memcpy3d_peer(p)) return 1;
    auto& rt = SandboxRuntime::instance();
    if (rt.is_enabled() && rt.session_active() && p && p->dstDevice != p->srcDevice &&
        !is_trusted_system_cuda_caller(__builtin_return_address(0))) {
        rt.record_session_fault(KG_FAULT_GLOBAL_WRITE_OOB, reinterpret_cast<uint64_t>(p->dstPtr.ptr),
                                "Fail-Closed: untrusted cross-device cudaMemcpy3DPeer blocked");
        return 1;
    }
    using FnT = int (*)(const struct cudaMemcpy3DPeerParms*);
    static FnT real_fn = resolve_next<FnT>("cudaMemcpy3DPeer");
    return real_fn ? real_fn(p) : 1;
}

KG_HOOK_EXPORT int cudaMemcpy3DPeer_ptds(const struct cudaMemcpy3DPeerParms* p) {
    if (!validate_cuda_memcpy3d_peer(p)) return 1;
    auto& rt = SandboxRuntime::instance();
    if (rt.is_enabled() && rt.session_active() && p && p->dstDevice != p->srcDevice &&
        !is_trusted_system_cuda_caller(__builtin_return_address(0))) {
        rt.record_session_fault(KG_FAULT_GLOBAL_WRITE_OOB, reinterpret_cast<uint64_t>(p->dstPtr.ptr),
                                "Fail-Closed: untrusted cross-device cudaMemcpy3DPeer_ptds blocked");
        return 1;
    }
    using FnT = int (*)(const struct cudaMemcpy3DPeerParms*);
    static FnT real_fn = resolve_next<FnT>("cudaMemcpy3DPeer_ptds");
    if (!real_fn) real_fn = resolve_next<FnT>("cudaMemcpy3DPeer");
    return real_fn ? real_fn(p) : 1;
}

KG_HOOK_EXPORT int cudaMemcpy3DPeerAsync(const struct cudaMemcpy3DPeerParms* p, void* stream) {
    std::vector<TrackedGraphMemSpan> spans;
    if (!validate_cuda_memcpy3d_peer(p, &spans)) return 1;
    auto& rt = SandboxRuntime::instance();
    if (rt.is_enabled() && rt.session_active() && p && p->dstDevice != p->srcDevice &&
        !is_trusted_system_cuda_caller(__builtin_return_address(0))) {
        rt.record_session_fault(KG_FAULT_GLOBAL_WRITE_OOB, reinterpret_cast<uint64_t>(p->dstPtr.ptr),
                                "Fail-Closed: untrusted cross-device cudaMemcpy3DPeerAsync blocked");
        return 1;
    }
    using FnT = int (*)(const struct cudaMemcpy3DPeerParms*, void*);
    static FnT real_fn = resolve_next<FnT>("cudaMemcpy3DPeerAsync");
    int r = real_fn ? real_fn(p, stream) : 1;
    if (r == 0 && stream != nullptr) maybe_record_captured_mem_spans(stream, spans);
    return r;
}

KG_HOOK_EXPORT int cudaMemcpy3DPeerAsync_ptsz(const struct cudaMemcpy3DPeerParms* p, void* stream) {
    std::vector<TrackedGraphMemSpan> spans;
    if (!validate_cuda_memcpy3d_peer(p, &spans)) return 1;
    auto& rt = SandboxRuntime::instance();
    if (rt.is_enabled() && rt.session_active() && p && p->dstDevice != p->srcDevice &&
        !is_trusted_system_cuda_caller(__builtin_return_address(0))) {
        rt.record_session_fault(KG_FAULT_GLOBAL_WRITE_OOB, reinterpret_cast<uint64_t>(p->dstPtr.ptr),
                                "Fail-Closed: untrusted cross-device cudaMemcpy3DPeerAsync_ptsz blocked");
        return 1;
    }
    using FnT = int (*)(const struct cudaMemcpy3DPeerParms*, void*);
    static FnT real_fn = resolve_next<FnT>("cudaMemcpy3DPeerAsync_ptsz");
    if (!real_fn) real_fn = resolve_next<FnT>("cudaMemcpy3DPeerAsync");
    int r = real_fn ? real_fn(p, stream) : 1;
    if (r == 0 && stream != nullptr) maybe_record_captured_mem_spans(stream, spans);
    return r;
}

KG_HOOK_EXPORT int cudaMemcpyToSymbol_ptds(const void* symbol, const void* src, size_t count, size_t offset, int kind) {
    auto& rt = SandboxRuntime::instance();
    if (rt.is_enabled() && rt.session_active()) {
        using GetSymFn = int (*)(void**, const void*);
        static GetSymFn real_get_sym = resolve_next<GetSymFn>("cudaGetSymbolAddress");
        void* sym_dptr = nullptr;
        if (real_get_sym && real_get_sym(&sym_dptr, symbol) == 0 && sym_dptr != nullptr) {
            if (!rt.validate_host_mem_write(reinterpret_cast<uint64_t>(sym_dptr) + offset, count)) return 1;
        }
        if (!is_trusted_system_cuda_caller(__builtin_return_address(0))) {
            rt.record_session_fault(KG_FAULT_GLOBAL_WRITE_OOB, reinterpret_cast<uint64_t>(sym_dptr),
                                    "Fail-Closed: untrusted cudaMemcpyToSymbol_ptds blocked");
            return 1;
        }
    }
    using FnT = int (*)(const void*, const void*, size_t, size_t, int);
    static FnT real_fn = resolve_next<FnT>("cudaMemcpyToSymbol_ptds");
    if (!real_fn) real_fn = resolve_next<FnT>("cudaMemcpyToSymbol");
    return real_fn ? real_fn(symbol, src, count, offset, kind) : 1;
}

KG_HOOK_EXPORT int cudaMemcpyToSymbolAsync_ptsz(const void* symbol, const void* src, size_t count, size_t offset, int kind, void* stream) {
    auto& rt = SandboxRuntime::instance();
    bool untrusted_capture = false;
    if (rt.is_enabled()) {
        if (rt.session_active()) {
            using GetSymFn = int (*)(void**, const void*);
            static GetSymFn real_get_sym = resolve_next<GetSymFn>("cudaGetSymbolAddress");
            void* sym_dptr = nullptr;
            if (real_get_sym && real_get_sym(&sym_dptr, symbol) == 0 && sym_dptr != nullptr) {
                if (!rt.validate_host_mem_write(reinterpret_cast<uint64_t>(sym_dptr) + offset, count)) return 1;
            }
            if (!is_trusted_system_cuda_caller(__builtin_return_address(0))) {
                rt.record_session_fault(KG_FAULT_GLOBAL_WRITE_OOB, reinterpret_cast<uint64_t>(sym_dptr),
                                        "Fail-Closed: untrusted cudaMemcpyToSymbolAsync_ptsz blocked");
                return 1;
            }
        } else if (stream != nullptr && !is_trusted_system_cuda_caller(__builtin_return_address(0))) {
            untrusted_capture = true;
        }
    }
    using FnT = int (*)(const void*, const void*, size_t, size_t, int, void*);
    static FnT real_fn = resolve_next<FnT>("cudaMemcpyToSymbolAsync_ptsz");
    if (!real_fn) real_fn = resolve_next<FnT>("cudaMemcpyToSymbolAsync");
    int r = real_fn ? real_fn(symbol, src, count, offset, kind, stream) : 1;
    if (r == 0 && untrusted_capture) {
        const uint64_t cap_id = rt.driver().stream_capture_id(stream);
        if (cap_id != 0) rt.mark_stream_capture_untrusted(cap_id);
    }
    return r;
}

KG_HOOK_EXPORT int cudaMemcpyFromSymbol_ptds(void* dst, const void* symbol, size_t count, size_t offset, int kind) {
    auto& rt = SandboxRuntime::instance();
    if (rt.is_enabled() && rt.session_active()) {
        using GetSymFn = int (*)(void**, const void*);
        static GetSymFn real_get_sym = resolve_next<GetSymFn>("cudaGetSymbolAddress");
        void* sym_dptr = nullptr;
        if (real_get_sym && real_get_sym(&sym_dptr, symbol) == 0 && sym_dptr != nullptr) {
            if (!rt.validate_host_mem_read(reinterpret_cast<uint64_t>(sym_dptr) + offset, count)) return 1;
        }
        if (!is_trusted_system_cuda_caller(__builtin_return_address(0))) {
            rt.record_session_fault(KG_FAULT_GLOBAL_READ_OOB, reinterpret_cast<uint64_t>(sym_dptr),
                                    "Fail-Closed: untrusted cudaMemcpyFromSymbol_ptds blocked");
            return 1;
        }
    }
    using FnT = int (*)(void*, const void*, size_t, size_t, int);
    static FnT real_fn = resolve_next<FnT>("cudaMemcpyFromSymbol_ptds");
    if (!real_fn) real_fn = resolve_next<FnT>("cudaMemcpyFromSymbol");
    return real_fn ? real_fn(dst, symbol, count, offset, kind) : 1;
}

KG_HOOK_EXPORT int cudaMemcpyFromSymbolAsync_ptsz(void* dst, const void* symbol, size_t count, size_t offset, int kind, void* stream) {
    auto& rt = SandboxRuntime::instance();
    bool untrusted_capture = false;
    if (rt.is_enabled()) {
        if (rt.session_active()) {
            using GetSymFn = int (*)(void**, const void*);
            static GetSymFn real_get_sym = resolve_next<GetSymFn>("cudaGetSymbolAddress");
            void* sym_dptr = nullptr;
            if (real_get_sym && real_get_sym(&sym_dptr, symbol) == 0 && sym_dptr != nullptr) {
                if (!rt.validate_host_mem_read(reinterpret_cast<uint64_t>(sym_dptr) + offset, count)) return 1;
            }
            if (!is_trusted_system_cuda_caller(__builtin_return_address(0))) {
                rt.record_session_fault(KG_FAULT_GLOBAL_READ_OOB, reinterpret_cast<uint64_t>(sym_dptr),
                                        "Fail-Closed: untrusted cudaMemcpyFromSymbolAsync_ptsz blocked");
                return 1;
            }
        } else if (stream != nullptr && !is_trusted_system_cuda_caller(__builtin_return_address(0))) {
            untrusted_capture = true;
        }
    }
    using FnT = int (*)(void*, const void*, size_t, size_t, int, void*);
    static FnT real_fn = resolve_next<FnT>("cudaMemcpyFromSymbolAsync_ptsz");
    if (!real_fn) real_fn = resolve_next<FnT>("cudaMemcpyFromSymbolAsync");
    int r = real_fn ? real_fn(dst, symbol, count, offset, kind, stream) : 1;
    if (r == 0 && untrusted_capture) {
        const uint64_t cap_id = rt.driver().stream_capture_id(stream);
        if (cap_id != 0) rt.mark_stream_capture_untrusted(cap_id);
    }
    return r;
}

KG_HOOK_EXPORT int cudaMemset_ptds(void* devPtr, int value, size_t count) {
    if (!SandboxRuntime::instance().validate_host_mem_write(reinterpret_cast<uint64_t>(devPtr), count)) return 1;
    using FnT = int (*)(void*, int, size_t);
    static FnT real_fn = resolve_next<FnT>("cudaMemset_ptds");
    if (!real_fn) real_fn = resolve_next<FnT>("cudaMemset");
    return real_fn ? real_fn(devPtr, value, count) : 1;
}

KG_HOOK_EXPORT int cudaMemsetAsync_ptsz(void* devPtr, int value, size_t count, void* stream) {
    if (!SandboxRuntime::instance().validate_host_mem_write(reinterpret_cast<uint64_t>(devPtr), count)) return 1;
    using FnT = int (*)(void*, int, size_t, void*);
    static FnT real_fn = resolve_next<FnT>("cudaMemsetAsync_ptsz");
    if (!real_fn) real_fn = resolve_next<FnT>("cudaMemsetAsync");
    int r = real_fn ? real_fn(devPtr, value, count, stream) : 1;
    if (r == 0 && stream != nullptr && count > 0) {
        maybe_record_captured_mem_spans(stream, {TrackedGraphMemSpan{reinterpret_cast<uint64_t>(devPtr), count, true}});
    }
    return r;
}

KG_HOOK_EXPORT int cudaMemset2D_ptds(void* devPtr, size_t pitch, int value, size_t width, size_t height) {
    if (height > 0 && width > 0) {
        uint64_t span = 0;
        uint64_t p = std::max<uint64_t>(pitch, width);
        if (!safe_mul_u64(height - 1, p, span) || !safe_add_u64(span, width, span)) return 1;
        if (!SandboxRuntime::instance().validate_host_mem_write(reinterpret_cast<uint64_t>(devPtr), static_cast<size_t>(span))) return 1;
    }
    using FnT = int (*)(void*, size_t, int, size_t, size_t);
    static FnT real_fn = resolve_next<FnT>("cudaMemset2D_ptds");
    if (!real_fn) real_fn = resolve_next<FnT>("cudaMemset2D");
    return real_fn ? real_fn(devPtr, pitch, value, width, height) : 1;
}

KG_HOOK_EXPORT int cudaMemset2DAsync_ptsz(void* devPtr, size_t pitch, int value, size_t width, size_t height, void* stream) {
    std::vector<TrackedGraphMemSpan> spans;
    if (height > 0 && width > 0) {
        uint64_t span = 0;
        uint64_t p = std::max<uint64_t>(pitch, width);
        if (!safe_mul_u64(height - 1, p, span) || !safe_add_u64(span, width, span)) return 1;
        spans.push_back(TrackedGraphMemSpan{reinterpret_cast<uint64_t>(devPtr), static_cast<size_t>(span), true});
        if (!SandboxRuntime::instance().validate_host_mem_write(reinterpret_cast<uint64_t>(devPtr), static_cast<size_t>(span))) return 1;
    }
    using FnT = int (*)(void*, size_t, int, size_t, size_t, void*);
    static FnT real_fn = resolve_next<FnT>("cudaMemset2DAsync_ptsz");
    if (!real_fn) real_fn = resolve_next<FnT>("cudaMemset2DAsync");
    int r = real_fn ? real_fn(devPtr, pitch, value, width, height, stream) : 1;
    if (r == 0 && stream != nullptr) maybe_record_captured_mem_spans(stream, spans);
    return r;
}

KG_HOOK_EXPORT int cudaMemset3D_ptds(struct cudaPitchedPtr pitchedDevPtr, int value, struct cudaExtent extent) {
    if (!validate_cuda_memset3d(pitchedDevPtr, extent)) return 1;
    using FnT = int (*)(struct cudaPitchedPtr, int, struct cudaExtent);
    static FnT real_fn = resolve_next<FnT>("cudaMemset3D_ptds");
    if (!real_fn) real_fn = resolve_next<FnT>("cudaMemset3D");
    return real_fn ? real_fn(pitchedDevPtr, value, extent) : 1;
}

KG_HOOK_EXPORT int cudaMemset3DAsync_ptsz(struct cudaPitchedPtr pitchedDevPtr, int value, struct cudaExtent extent, void* stream) {
    std::vector<TrackedGraphMemSpan> spans;
    if (!validate_cuda_memset3d(pitchedDevPtr, extent, &spans)) return 1;
    using FnT = int (*)(struct cudaPitchedPtr, int, struct cudaExtent, void*);
    static FnT real_fn = resolve_next<FnT>("cudaMemset3DAsync_ptsz");
    if (!real_fn) real_fn = resolve_next<FnT>("cudaMemset3DAsync");
    int r = real_fn ? real_fn(pitchedDevPtr, value, extent, stream) : 1;
    if (r == 0 && stream != nullptr) maybe_record_captured_mem_spans(stream, spans);
    return r;
}

// Driver API _ptds / _ptsz / Unaligned / 3DPeer Memcpy & Memset Interceptors
KG_HOOK_EXPORT CUresult cuMemcpy_ptds(CUdeviceptr dst, CUdeviceptr src, size_t ByteCount) {
    auto& rt = SandboxRuntime::instance();
    if (!rt.validate_host_mem_write(static_cast<uint64_t>(dst), ByteCount) ||
        !rt.validate_host_mem_read(static_cast<uint64_t>(src), ByteCount)) return CUDA_ERROR_INVALID_VALUE;
    using FnT = CUresult (*)(CUdeviceptr, CUdeviceptr, size_t);
    static FnT real_fn = resolve_next<FnT>("cuMemcpy_ptds");
    if (!real_fn) real_fn = resolve_next<FnT>("cuMemcpy");
    return real_fn ? real_fn(dst, src, ByteCount) : CUDA_ERROR_NOT_INITIALIZED;
}

KG_HOOK_EXPORT CUresult cuMemcpyAsync_ptsz(CUdeviceptr dst, CUdeviceptr src, size_t ByteCount, CUstream hStream) {
    auto& rt = SandboxRuntime::instance();
    if (!rt.validate_host_mem_write(static_cast<uint64_t>(dst), ByteCount) ||
        !rt.validate_host_mem_read(static_cast<uint64_t>(src), ByteCount)) return CUDA_ERROR_INVALID_VALUE;
    using FnT = CUresult (*)(CUdeviceptr, CUdeviceptr, size_t, CUstream);
    static FnT real_fn = resolve_next<FnT>("cuMemcpyAsync_ptsz");
    if (!real_fn) real_fn = resolve_next<FnT>("cuMemcpyAsync");
    CUresult r = real_fn ? real_fn(dst, src, ByteCount, hStream) : CUDA_ERROR_NOT_INITIALIZED;
    if (r == CUDA_SUCCESS && hStream != nullptr && ByteCount > 0) {
        maybe_record_captured_mem_spans(reinterpret_cast<void*>(hStream), {
            TrackedGraphMemSpan{static_cast<uint64_t>(dst), ByteCount, true},
            TrackedGraphMemSpan{static_cast<uint64_t>(src), ByteCount, false},
        });
    }
    return r;
}

KG_HOOK_EXPORT CUresult cuMemcpyHtoD_v2_ptds(CUdeviceptr dstDevice, const void* srcHost, size_t ByteCount) {
    if (!SandboxRuntime::instance().validate_host_mem_write(static_cast<uint64_t>(dstDevice), ByteCount)) return CUDA_ERROR_INVALID_VALUE;
    using FnT = CUresult (*)(CUdeviceptr, const void*, size_t);
    static FnT real_fn = resolve_next<FnT>("cuMemcpyHtoD_v2_ptds");
    if (!real_fn) real_fn = resolve_next<FnT>("cuMemcpyHtoD_v2");
    return real_fn ? real_fn(dstDevice, srcHost, ByteCount) : CUDA_ERROR_NOT_INITIALIZED;
}

KG_HOOK_EXPORT CUresult cuMemcpyHtoDAsync_v2_ptsz(CUdeviceptr dstDevice, const void* srcHost, size_t ByteCount, CUstream hStream) {
    if (!SandboxRuntime::instance().validate_host_mem_write(static_cast<uint64_t>(dstDevice), ByteCount)) return CUDA_ERROR_INVALID_VALUE;
    using FnT = CUresult (*)(CUdeviceptr, const void*, size_t, CUstream);
    static FnT real_fn = resolve_next<FnT>("cuMemcpyHtoDAsync_v2_ptsz");
    if (!real_fn) real_fn = resolve_next<FnT>("cuMemcpyHtoDAsync_v2");
    CUresult r = real_fn ? real_fn(dstDevice, srcHost, ByteCount, hStream) : CUDA_ERROR_NOT_INITIALIZED;
    if (r == CUDA_SUCCESS && hStream != nullptr && ByteCount > 0) {
        maybe_record_captured_mem_spans(reinterpret_cast<void*>(hStream),
                                        {TrackedGraphMemSpan{static_cast<uint64_t>(dstDevice), ByteCount, true}});
    }
    return r;
}

KG_HOOK_EXPORT CUresult cuMemcpyDtoH_v2_ptds(void* dstHost, CUdeviceptr srcDevice, size_t ByteCount) {
    if (!SandboxRuntime::instance().validate_host_mem_read(static_cast<uint64_t>(srcDevice), ByteCount)) return CUDA_ERROR_INVALID_VALUE;
    using FnT = CUresult (*)(void*, CUdeviceptr, size_t);
    static FnT real_fn = resolve_next<FnT>("cuMemcpyDtoH_v2_ptds");
    if (!real_fn) real_fn = resolve_next<FnT>("cuMemcpyDtoH_v2");
    return real_fn ? real_fn(dstHost, srcDevice, ByteCount) : CUDA_ERROR_NOT_INITIALIZED;
}

KG_HOOK_EXPORT CUresult cuMemcpyDtoHAsync_v2_ptsz(void* dstHost, CUdeviceptr srcDevice, size_t ByteCount, CUstream hStream) {
    if (!SandboxRuntime::instance().validate_host_mem_read(static_cast<uint64_t>(srcDevice), ByteCount)) return CUDA_ERROR_INVALID_VALUE;
    using FnT = CUresult (*)(void*, CUdeviceptr, size_t, CUstream);
    static FnT real_fn = resolve_next<FnT>("cuMemcpyDtoHAsync_v2_ptsz");
    if (!real_fn) real_fn = resolve_next<FnT>("cuMemcpyDtoHAsync_v2");
    CUresult r = real_fn ? real_fn(dstHost, srcDevice, ByteCount, hStream) : CUDA_ERROR_NOT_INITIALIZED;
    if (r == CUDA_SUCCESS && hStream != nullptr && ByteCount > 0) {
        maybe_record_captured_mem_spans(reinterpret_cast<void*>(hStream),
                                        {TrackedGraphMemSpan{static_cast<uint64_t>(srcDevice), ByteCount, false}});
    }
    return r;
}

KG_HOOK_EXPORT CUresult cuMemcpyDtoD_v2_ptds(CUdeviceptr dstDevice, CUdeviceptr srcDevice, size_t ByteCount) {
    auto& rt = SandboxRuntime::instance();
    if (!rt.validate_host_mem_write(static_cast<uint64_t>(dstDevice), ByteCount) ||
        !rt.validate_host_mem_read(static_cast<uint64_t>(srcDevice), ByteCount)) return CUDA_ERROR_INVALID_VALUE;
    using FnT = CUresult (*)(CUdeviceptr, CUdeviceptr, size_t);
    static FnT real_fn = resolve_next<FnT>("cuMemcpyDtoD_v2_ptds");
    if (!real_fn) real_fn = resolve_next<FnT>("cuMemcpyDtoD_v2");
    return real_fn ? real_fn(dstDevice, srcDevice, ByteCount) : CUDA_ERROR_NOT_INITIALIZED;
}

KG_HOOK_EXPORT CUresult cuMemcpyDtoDAsync_v2_ptsz(CUdeviceptr dstDevice, CUdeviceptr srcDevice, size_t ByteCount, CUstream hStream) {
    auto& rt = SandboxRuntime::instance();
    if (!rt.validate_host_mem_write(static_cast<uint64_t>(dstDevice), ByteCount) ||
        !rt.validate_host_mem_read(static_cast<uint64_t>(srcDevice), ByteCount)) return CUDA_ERROR_INVALID_VALUE;
    using FnT = CUresult (*)(CUdeviceptr, CUdeviceptr, size_t, CUstream);
    static FnT real_fn = resolve_next<FnT>("cuMemcpyDtoDAsync_v2_ptsz");
    if (!real_fn) real_fn = resolve_next<FnT>("cuMemcpyDtoDAsync_v2");
    CUresult r = real_fn ? real_fn(dstDevice, srcDevice, ByteCount, hStream) : CUDA_ERROR_NOT_INITIALIZED;
    if (r == CUDA_SUCCESS && hStream != nullptr && ByteCount > 0) {
        maybe_record_captured_mem_spans(reinterpret_cast<void*>(hStream), {
            TrackedGraphMemSpan{static_cast<uint64_t>(dstDevice), ByteCount, true},
            TrackedGraphMemSpan{static_cast<uint64_t>(srcDevice), ByteCount, false},
        });
    }
    return r;
}

KG_HOOK_EXPORT CUresult cuMemcpy2D_v2_ptds(const CUDA_MEMCPY2D* pCopy) {
    if (!validate_cu_memcpy2d(pCopy)) return CUDA_ERROR_INVALID_VALUE;
    using FnT = CUresult (*)(const CUDA_MEMCPY2D*);
    static FnT real_fn = resolve_next<FnT>("cuMemcpy2D_v2_ptds");
    if (!real_fn) real_fn = resolve_next<FnT>("cuMemcpy2D_v2");
    return real_fn ? real_fn(pCopy) : CUDA_ERROR_NOT_INITIALIZED;
}

KG_HOOK_EXPORT CUresult cuMemcpy2DAsync_v2_ptsz(const CUDA_MEMCPY2D* pCopy, CUstream hStream) {
    std::vector<TrackedGraphMemSpan> spans;
    if (!validate_cu_memcpy2d(pCopy, &spans)) return CUDA_ERROR_INVALID_VALUE;
    using FnT = CUresult (*)(const CUDA_MEMCPY2D*, CUstream);
    static FnT real_fn = resolve_next<FnT>("cuMemcpy2DAsync_v2_ptsz");
    if (!real_fn) real_fn = resolve_next<FnT>("cuMemcpy2DAsync_v2");
    CUresult r = real_fn ? real_fn(pCopy, hStream) : CUDA_ERROR_NOT_INITIALIZED;
    if (r == CUDA_SUCCESS && hStream != nullptr) maybe_record_captured_mem_spans(reinterpret_cast<void*>(hStream), spans);
    return r;
}

#ifdef cuMemcpy2DUnaligned
#undef cuMemcpy2DUnaligned
#endif
KG_HOOK_EXPORT CUresult cuMemcpy2DUnaligned_v2(const CUDA_MEMCPY2D* pCopy) {
    if (!validate_cu_memcpy2d(pCopy)) return CUDA_ERROR_INVALID_VALUE;
    using FnT = CUresult (*)(const CUDA_MEMCPY2D*);
    static FnT real_fn = resolve_next<FnT>("cuMemcpy2DUnaligned_v2");
    if (!real_fn) real_fn = resolve_next<FnT>("cuMemcpy2DUnaligned");
    return real_fn ? real_fn(pCopy) : CUDA_ERROR_NOT_INITIALIZED;
}

KG_HOOK_EXPORT CUresult cuMemcpy2DUnaligned_v2_ptds(const CUDA_MEMCPY2D* pCopy) {
    if (!validate_cu_memcpy2d(pCopy)) return CUDA_ERROR_INVALID_VALUE;
    using FnT = CUresult (*)(const CUDA_MEMCPY2D*);
    static FnT real_fn = resolve_next<FnT>("cuMemcpy2DUnaligned_v2_ptds");
    if (!real_fn) real_fn = resolve_next<FnT>("cuMemcpy2DUnaligned_v2");
    return real_fn ? real_fn(pCopy) : CUDA_ERROR_NOT_INITIALIZED;
}

KG_HOOK_EXPORT CUresult cuMemcpy3D_v2_ptds(const CUDA_MEMCPY3D* pCopy) {
    if (!validate_cu_memcpy3d(pCopy)) return CUDA_ERROR_INVALID_VALUE;
    using FnT = CUresult (*)(const CUDA_MEMCPY3D*);
    static FnT real_fn = resolve_next<FnT>("cuMemcpy3D_v2_ptds");
    if (!real_fn) real_fn = resolve_next<FnT>("cuMemcpy3D_v2");
    return real_fn ? real_fn(pCopy) : CUDA_ERROR_NOT_INITIALIZED;
}

KG_HOOK_EXPORT CUresult cuMemcpy3DAsync_v2_ptsz(const CUDA_MEMCPY3D* pCopy, CUstream hStream) {
    std::vector<TrackedGraphMemSpan> spans;
    if (!validate_cu_memcpy3d(pCopy, &spans)) return CUDA_ERROR_INVALID_VALUE;
    using FnT = CUresult (*)(const CUDA_MEMCPY3D*, CUstream);
    static FnT real_fn = resolve_next<FnT>("cuMemcpy3DAsync_v2_ptsz");
    if (!real_fn) real_fn = resolve_next<FnT>("cuMemcpy3DAsync_v2");
    CUresult r = real_fn ? real_fn(pCopy, hStream) : CUDA_ERROR_NOT_INITIALIZED;
    if (r == CUDA_SUCCESS && hStream != nullptr) maybe_record_captured_mem_spans(reinterpret_cast<void*>(hStream), spans);
    return r;
}

KG_HOOK_EXPORT CUresult cuMemcpyPeer_ptds(CUdeviceptr dstDevice, CUcontext dstContext,
                                          CUdeviceptr srcDevice, CUcontext srcContext,
                                          size_t ByteCount) {
    auto& rt = SandboxRuntime::instance();
    if (!rt.validate_host_mem_write(static_cast<uint64_t>(dstDevice), ByteCount) ||
        !rt.validate_host_mem_read(static_cast<uint64_t>(srcDevice), ByteCount)) return CUDA_ERROR_INVALID_VALUE;
    if (rt.is_enabled() && rt.session_active() && dstContext != srcContext &&
        !is_trusted_system_cuda_caller(__builtin_return_address(0))) {
        rt.record_session_fault(KG_FAULT_GLOBAL_WRITE_OOB, static_cast<uint64_t>(dstDevice),
                                "Fail-Closed: untrusted cross-context cuMemcpyPeer_ptds blocked");
        return CUDA_ERROR_INVALID_VALUE;
    }
    using FnT = CUresult (*)(CUdeviceptr, CUcontext, CUdeviceptr, CUcontext, size_t);
    static FnT real_fn = resolve_next<FnT>("cuMemcpyPeer_ptds");
    if (!real_fn) real_fn = resolve_next<FnT>("cuMemcpyPeer");
    return real_fn ? real_fn(dstDevice, dstContext, srcDevice, srcContext, ByteCount) : CUDA_ERROR_NOT_INITIALIZED;
}

KG_HOOK_EXPORT CUresult cuMemcpyPeerAsync_ptsz(CUdeviceptr dstDevice, CUcontext dstContext,
                                               CUdeviceptr srcDevice, CUcontext srcContext,
                                               size_t ByteCount, CUstream hStream) {
    auto& rt = SandboxRuntime::instance();
    if (!rt.validate_host_mem_write(static_cast<uint64_t>(dstDevice), ByteCount) ||
        !rt.validate_host_mem_read(static_cast<uint64_t>(srcDevice), ByteCount)) return CUDA_ERROR_INVALID_VALUE;
    if (rt.is_enabled() && rt.session_active() && dstContext != srcContext &&
        !is_trusted_system_cuda_caller(__builtin_return_address(0))) {
        rt.record_session_fault(KG_FAULT_GLOBAL_WRITE_OOB, static_cast<uint64_t>(dstDevice),
                                "Fail-Closed: untrusted cross-context cuMemcpyPeerAsync_ptsz blocked");
        return CUDA_ERROR_INVALID_VALUE;
    }
    using FnT = CUresult (*)(CUdeviceptr, CUcontext, CUdeviceptr, CUcontext, size_t, CUstream);
    static FnT real_fn = resolve_next<FnT>("cuMemcpyPeerAsync_ptsz");
    if (!real_fn) real_fn = resolve_next<FnT>("cuMemcpyPeerAsync");
    CUresult r = real_fn ? real_fn(dstDevice, dstContext, srcDevice, srcContext, ByteCount, hStream) : CUDA_ERROR_NOT_INITIALIZED;
    if (r == CUDA_SUCCESS && hStream != nullptr && ByteCount > 0) {
        maybe_record_captured_mem_spans(reinterpret_cast<void*>(hStream), {
            TrackedGraphMemSpan{static_cast<uint64_t>(dstDevice), ByteCount, true},
            TrackedGraphMemSpan{static_cast<uint64_t>(srcDevice), ByteCount, false},
        });
    }
    return r;
}

KG_HOOK_EXPORT CUresult cuMemcpy3DPeer(const CUDA_MEMCPY3D_PEER* pCopy) {
    if (!validate_cu_memcpy3d(pCopy)) return CUDA_ERROR_INVALID_VALUE;
    auto& rt = SandboxRuntime::instance();
    if (rt.is_enabled() && rt.session_active() && pCopy && pCopy->dstContext != pCopy->srcContext &&
        !is_trusted_system_cuda_caller(__builtin_return_address(0))) {
        rt.record_session_fault(KG_FAULT_GLOBAL_WRITE_OOB, static_cast<uint64_t>(pCopy->dstDevice),
                                "Fail-Closed: untrusted cross-context cuMemcpy3DPeer blocked");
        return CUDA_ERROR_INVALID_VALUE;
    }
    using FnT = CUresult (*)(const CUDA_MEMCPY3D_PEER*);
    static FnT real_fn = resolve_next<FnT>("cuMemcpy3DPeer");
    return real_fn ? real_fn(pCopy) : CUDA_ERROR_NOT_INITIALIZED;
}

KG_HOOK_EXPORT CUresult cuMemcpy3DPeer_ptds(const CUDA_MEMCPY3D_PEER* pCopy) {
    if (!validate_cu_memcpy3d(pCopy)) return CUDA_ERROR_INVALID_VALUE;
    auto& rt = SandboxRuntime::instance();
    if (rt.is_enabled() && rt.session_active() && pCopy && pCopy->dstContext != pCopy->srcContext &&
        !is_trusted_system_cuda_caller(__builtin_return_address(0))) {
        rt.record_session_fault(KG_FAULT_GLOBAL_WRITE_OOB, static_cast<uint64_t>(pCopy->dstDevice),
                                "Fail-Closed: untrusted cross-context cuMemcpy3DPeer_ptds blocked");
        return CUDA_ERROR_INVALID_VALUE;
    }
    using FnT = CUresult (*)(const CUDA_MEMCPY3D_PEER*);
    static FnT real_fn = resolve_next<FnT>("cuMemcpy3DPeer_ptds");
    if (!real_fn) real_fn = resolve_next<FnT>("cuMemcpy3DPeer");
    return real_fn ? real_fn(pCopy) : CUDA_ERROR_NOT_INITIALIZED;
}

KG_HOOK_EXPORT CUresult cuMemcpy3DPeerAsync(const CUDA_MEMCPY3D_PEER* pCopy, CUstream hStream) {
    std::vector<TrackedGraphMemSpan> spans;
    if (!validate_cu_memcpy3d(pCopy, &spans)) return CUDA_ERROR_INVALID_VALUE;
    auto& rt = SandboxRuntime::instance();
    if (rt.is_enabled() && rt.session_active() && pCopy && pCopy->dstContext != pCopy->srcContext &&
        !is_trusted_system_cuda_caller(__builtin_return_address(0))) {
        rt.record_session_fault(KG_FAULT_GLOBAL_WRITE_OOB, static_cast<uint64_t>(pCopy->dstDevice),
                                "Fail-Closed: untrusted cross-context cuMemcpy3DPeerAsync blocked");
        return CUDA_ERROR_INVALID_VALUE;
    }
    using FnT = CUresult (*)(const CUDA_MEMCPY3D_PEER*, CUstream);
    static FnT real_fn = resolve_next<FnT>("cuMemcpy3DPeerAsync");
    CUresult r = real_fn ? real_fn(pCopy, hStream) : CUDA_ERROR_NOT_INITIALIZED;
    if (r == CUDA_SUCCESS && hStream != nullptr) maybe_record_captured_mem_spans(reinterpret_cast<void*>(hStream), spans);
    return r;
}

KG_HOOK_EXPORT CUresult cuMemcpy3DPeerAsync_ptsz(const CUDA_MEMCPY3D_PEER* pCopy, CUstream hStream) {
    std::vector<TrackedGraphMemSpan> spans;
    if (!validate_cu_memcpy3d(pCopy, &spans)) return CUDA_ERROR_INVALID_VALUE;
    auto& rt = SandboxRuntime::instance();
    if (rt.is_enabled() && rt.session_active() && pCopy && pCopy->dstContext != pCopy->srcContext &&
        !is_trusted_system_cuda_caller(__builtin_return_address(0))) {
        rt.record_session_fault(KG_FAULT_GLOBAL_WRITE_OOB, static_cast<uint64_t>(pCopy->dstDevice),
                                "Fail-Closed: untrusted cross-context cuMemcpy3DPeerAsync_ptsz blocked");
        return CUDA_ERROR_INVALID_VALUE;
    }
    using FnT = CUresult (*)(const CUDA_MEMCPY3D_PEER*, CUstream);
    static FnT real_fn = resolve_next<FnT>("cuMemcpy3DPeerAsync_ptsz");
    if (!real_fn) real_fn = resolve_next<FnT>("cuMemcpy3DPeerAsync");
    CUresult r = real_fn ? real_fn(pCopy, hStream) : CUDA_ERROR_NOT_INITIALIZED;
    if (r == CUDA_SUCCESS && hStream != nullptr) maybe_record_captured_mem_spans(reinterpret_cast<void*>(hStream), spans);
    return r;
}

KG_HOOK_EXPORT CUresult cuMemsetD8_v2_ptds(CUdeviceptr dstDevice, unsigned char uc, size_t N) {
    if (!SandboxRuntime::instance().validate_host_mem_write(static_cast<uint64_t>(dstDevice), N)) return CUDA_ERROR_INVALID_VALUE;
    using FnT = CUresult (*)(CUdeviceptr, unsigned char, size_t);
    static FnT real_fn = resolve_next<FnT>("cuMemsetD8_v2_ptds");
    if (!real_fn) real_fn = resolve_next<FnT>("cuMemsetD8_v2");
    return real_fn ? real_fn(dstDevice, uc, N) : CUDA_ERROR_NOT_INITIALIZED;
}

KG_HOOK_EXPORT CUresult cuMemsetD8Async_ptsz(CUdeviceptr dstDevice, unsigned char uc, size_t N, CUstream hStream) {
    if (!SandboxRuntime::instance().validate_host_mem_write(static_cast<uint64_t>(dstDevice), N)) return CUDA_ERROR_INVALID_VALUE;
    using FnT = CUresult (*)(CUdeviceptr, unsigned char, size_t, CUstream);
    static FnT real_fn = resolve_next<FnT>("cuMemsetD8Async_ptsz");
    if (!real_fn) real_fn = resolve_next<FnT>("cuMemsetD8Async");
    CUresult r = real_fn ? real_fn(dstDevice, uc, N, hStream) : CUDA_ERROR_NOT_INITIALIZED;
    if (r == CUDA_SUCCESS && hStream != nullptr && N > 0) {
        maybe_record_captured_mem_spans(reinterpret_cast<void*>(hStream),
                                        {TrackedGraphMemSpan{static_cast<uint64_t>(dstDevice), N, true}});
    }
    return r;
}

KG_HOOK_EXPORT CUresult cuMemsetD16_v2_ptds(CUdeviceptr dstDevice, unsigned short us, size_t N) {
    uint64_t bytes = 0;
    if (!safe_mul_u64(N, 2, bytes) ||
        !SandboxRuntime::instance().validate_host_mem_write(static_cast<uint64_t>(dstDevice), static_cast<size_t>(bytes))) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    using FnT = CUresult (*)(CUdeviceptr, unsigned short, size_t);
    static FnT real_fn = resolve_next<FnT>("cuMemsetD16_v2_ptds");
    if (!real_fn) real_fn = resolve_next<FnT>("cuMemsetD16_v2");
    return real_fn ? real_fn(dstDevice, us, N) : CUDA_ERROR_NOT_INITIALIZED;
}

KG_HOOK_EXPORT CUresult cuMemsetD16Async_ptsz(CUdeviceptr dstDevice, unsigned short us, size_t N, CUstream hStream) {
    uint64_t bytes = 0;
    if (!safe_mul_u64(N, 2, bytes) ||
        !SandboxRuntime::instance().validate_host_mem_write(static_cast<uint64_t>(dstDevice), static_cast<size_t>(bytes))) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    using FnT = CUresult (*)(CUdeviceptr, unsigned short, size_t, CUstream);
    static FnT real_fn = resolve_next<FnT>("cuMemsetD16Async_ptsz");
    if (!real_fn) real_fn = resolve_next<FnT>("cuMemsetD16Async");
    CUresult r = real_fn ? real_fn(dstDevice, us, N, hStream) : CUDA_ERROR_NOT_INITIALIZED;
    if (r == CUDA_SUCCESS && hStream != nullptr && bytes > 0) {
        maybe_record_captured_mem_spans(reinterpret_cast<void*>(hStream),
                                        {TrackedGraphMemSpan{static_cast<uint64_t>(dstDevice), static_cast<size_t>(bytes), true}});
    }
    return r;
}

KG_HOOK_EXPORT CUresult cuMemsetD32_v2_ptds(CUdeviceptr dstDevice, unsigned int ui, size_t N) {
    uint64_t bytes = 0;
    if (!safe_mul_u64(N, 4, bytes) ||
        !SandboxRuntime::instance().validate_host_mem_write(static_cast<uint64_t>(dstDevice), static_cast<size_t>(bytes))) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    using FnT = CUresult (*)(CUdeviceptr, unsigned int, size_t);
    static FnT real_fn = resolve_next<FnT>("cuMemsetD32_v2_ptds");
    if (!real_fn) real_fn = resolve_next<FnT>("cuMemsetD32_v2");
    return real_fn ? real_fn(dstDevice, ui, N) : CUDA_ERROR_NOT_INITIALIZED;
}

KG_HOOK_EXPORT CUresult cuMemsetD32Async_ptsz(CUdeviceptr dstDevice, unsigned int ui, size_t N, CUstream hStream) {
    uint64_t bytes = 0;
    if (!safe_mul_u64(N, 4, bytes) ||
        !SandboxRuntime::instance().validate_host_mem_write(static_cast<uint64_t>(dstDevice), static_cast<size_t>(bytes))) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    using FnT = CUresult (*)(CUdeviceptr, unsigned int, size_t, CUstream);
    static FnT real_fn = resolve_next<FnT>("cuMemsetD32Async_ptsz");
    if (!real_fn) real_fn = resolve_next<FnT>("cuMemsetD32Async");
    CUresult r = real_fn ? real_fn(dstDevice, ui, N, hStream) : CUDA_ERROR_NOT_INITIALIZED;
    if (r == CUDA_SUCCESS && hStream != nullptr && bytes > 0) {
        maybe_record_captured_mem_spans(reinterpret_cast<void*>(hStream),
                                        {TrackedGraphMemSpan{static_cast<uint64_t>(dstDevice), static_cast<size_t>(bytes), true}});
    }
    return r;
}

KG_HOOK_EXPORT CUresult cuMemsetD2D8_v2_ptds(CUdeviceptr dstDevice, size_t dstPitch, unsigned char uc, size_t Width, size_t Height) {
    if (!validate_cu_memset_d2d(dstDevice, dstPitch, Width, 1, Height)) return CUDA_ERROR_INVALID_VALUE;
    using FnT = CUresult (*)(CUdeviceptr, size_t, unsigned char, size_t, size_t);
    static FnT real_fn = resolve_next<FnT>("cuMemsetD2D8_v2_ptds");
    if (!real_fn) real_fn = resolve_next<FnT>("cuMemsetD2D8_v2");
    return real_fn ? real_fn(dstDevice, dstPitch, uc, Width, Height) : CUDA_ERROR_NOT_INITIALIZED;
}

KG_HOOK_EXPORT CUresult cuMemsetD2D8Async_ptsz(CUdeviceptr dstDevice, size_t dstPitch, unsigned char uc, size_t Width, size_t Height, CUstream hStream) {
    std::vector<TrackedGraphMemSpan> spans;
    if (!validate_cu_memset_d2d(dstDevice, dstPitch, Width, 1, Height, &spans)) return CUDA_ERROR_INVALID_VALUE;
    using FnT = CUresult (*)(CUdeviceptr, size_t, unsigned char, size_t, size_t, CUstream);
    static FnT real_fn = resolve_next<FnT>("cuMemsetD2D8Async_ptsz");
    if (!real_fn) real_fn = resolve_next<FnT>("cuMemsetD2D8Async");
    CUresult r = real_fn ? real_fn(dstDevice, dstPitch, uc, Width, Height, hStream) : CUDA_ERROR_NOT_INITIALIZED;
    if (r == CUDA_SUCCESS && hStream != nullptr) maybe_record_captured_mem_spans(reinterpret_cast<void*>(hStream), spans);
    return r;
}

KG_HOOK_EXPORT CUresult cuMemsetD2D16_v2_ptds(CUdeviceptr dstDevice, size_t dstPitch, unsigned short us, size_t Width, size_t Height) {
    if (!validate_cu_memset_d2d(dstDevice, dstPitch, Width, 2, Height)) return CUDA_ERROR_INVALID_VALUE;
    using FnT = CUresult (*)(CUdeviceptr, size_t, unsigned short, size_t, size_t);
    static FnT real_fn = resolve_next<FnT>("cuMemsetD2D16_v2_ptds");
    if (!real_fn) real_fn = resolve_next<FnT>("cuMemsetD2D16_v2");
    return real_fn ? real_fn(dstDevice, dstPitch, us, Width, Height) : CUDA_ERROR_NOT_INITIALIZED;
}

KG_HOOK_EXPORT CUresult cuMemsetD2D16Async_ptsz(CUdeviceptr dstDevice, size_t dstPitch, unsigned short us, size_t Width, size_t Height, CUstream hStream) {
    std::vector<TrackedGraphMemSpan> spans;
    if (!validate_cu_memset_d2d(dstDevice, dstPitch, Width, 2, Height, &spans)) return CUDA_ERROR_INVALID_VALUE;
    using FnT = CUresult (*)(CUdeviceptr, size_t, unsigned short, size_t, size_t, CUstream);
    static FnT real_fn = resolve_next<FnT>("cuMemsetD2D16Async_ptsz");
    if (!real_fn) real_fn = resolve_next<FnT>("cuMemsetD2D16Async");
    CUresult r = real_fn ? real_fn(dstDevice, dstPitch, us, Width, Height, hStream) : CUDA_ERROR_NOT_INITIALIZED;
    if (r == CUDA_SUCCESS && hStream != nullptr) maybe_record_captured_mem_spans(reinterpret_cast<void*>(hStream), spans);
    return r;
}

KG_HOOK_EXPORT CUresult cuMemsetD2D32_v2_ptds(CUdeviceptr dstDevice, size_t dstPitch, unsigned int ui, size_t Width, size_t Height) {
    if (!validate_cu_memset_d2d(dstDevice, dstPitch, Width, 4, Height)) return CUDA_ERROR_INVALID_VALUE;
    using FnT = CUresult (*)(CUdeviceptr, size_t, unsigned int, size_t, size_t);
    static FnT real_fn = resolve_next<FnT>("cuMemsetD2D32_v2_ptds");
    if (!real_fn) real_fn = resolve_next<FnT>("cuMemsetD2D32_v2");
    return real_fn ? real_fn(dstDevice, dstPitch, ui, Width, Height) : CUDA_ERROR_NOT_INITIALIZED;
}

KG_HOOK_EXPORT CUresult cuMemsetD2D32Async_ptsz(CUdeviceptr dstDevice, size_t dstPitch, unsigned int ui, size_t Width, size_t Height, CUstream hStream) {
    std::vector<TrackedGraphMemSpan> spans;
    if (!validate_cu_memset_d2d(dstDevice, dstPitch, Width, 4, Height, &spans)) return CUDA_ERROR_INVALID_VALUE;
    using FnT = CUresult (*)(CUdeviceptr, size_t, unsigned int, size_t, size_t, CUstream);
    static FnT real_fn = resolve_next<FnT>("cuMemsetD2D32Async_ptsz");
    if (!real_fn) real_fn = resolve_next<FnT>("cuMemsetD2D32Async");
    CUresult r = real_fn ? real_fn(dstDevice, dstPitch, ui, Width, Height, hStream) : CUDA_ERROR_NOT_INITIALIZED;
    if (r == CUDA_SUCCESS && hStream != nullptr) maybe_record_captured_mem_spans(reinterpret_cast<void*>(hStream), spans);
    return r;
}

// Driver API Stream WriteValue32/64 & BatchMemOp Interceptors (v1, _v2, _ptsz, _v2_ptsz)
#ifdef cuStreamWriteValue32
#undef cuStreamWriteValue32
#endif
#ifdef cuStreamWriteValue64
#undef cuStreamWriteValue64
#endif
#ifdef cuStreamBatchMemOp
#undef cuStreamBatchMemOp
#endif

static CUresult dispatch_cu_stream_write32(CUresult (*real_fn)(CUstream, CUdeviceptr, cuuint32_t, unsigned int),
                                           CUstream stream, CUdeviceptr addr, cuuint32_t value, unsigned int flags) {
    if (!SandboxRuntime::instance().validate_host_mem_write(static_cast<uint64_t>(addr), 4u)) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    CUresult r = real_fn ? real_fn(stream, addr, value, flags) : CUDA_ERROR_NOT_SUPPORTED;
    if (r == CUDA_SUCCESS && stream != nullptr) {
        maybe_record_captured_mem_spans(reinterpret_cast<void*>(stream),
                                        {TrackedGraphMemSpan{static_cast<uint64_t>(addr), 4u, true}});
    }
    return r;
}

static CUresult dispatch_cu_stream_write64(CUresult (*real_fn)(CUstream, CUdeviceptr, cuuint64_t, unsigned int),
                                           CUstream stream, CUdeviceptr addr, cuuint64_t value, unsigned int flags) {
    if (!SandboxRuntime::instance().validate_host_mem_write(static_cast<uint64_t>(addr), 8u)) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    CUresult r = real_fn ? real_fn(stream, addr, value, flags) : CUDA_ERROR_NOT_SUPPORTED;
    if (r == CUDA_SUCCESS && stream != nullptr) {
        maybe_record_captured_mem_spans(reinterpret_cast<void*>(stream),
                                        {TrackedGraphMemSpan{static_cast<uint64_t>(addr), 8u, true}});
    }
    return r;
}

static CUresult dispatch_cu_stream_batch_mem_op(CUresult (*real_fn)(CUstream, unsigned int, CUstreamBatchMemOpParams*, unsigned int),
                                                CUstream stream, unsigned int count,
                                                CUstreamBatchMemOpParams* paramArray, unsigned int flags) {
    std::vector<TrackedGraphMemSpan> spans;
    if (!validate_cu_batch_mem_ops(count, paramArray, &spans)) return CUDA_ERROR_INVALID_VALUE;
    CUresult r = real_fn ? real_fn(stream, count, paramArray, flags) : CUDA_ERROR_NOT_SUPPORTED;
    if (r == CUDA_SUCCESS && stream != nullptr) {
        maybe_record_captured_mem_spans(reinterpret_cast<void*>(stream), spans);
    }
    return r;
}

KG_HOOK_EXPORT CUresult cuStreamWriteValue32(CUstream stream, CUdeviceptr addr, cuuint32_t value, unsigned int flags) {
    using FnT = CUresult (*)(CUstream, CUdeviceptr, cuuint32_t, unsigned int);
    static FnT real_fn = resolve_next<FnT>("cuStreamWriteValue32");
    return dispatch_cu_stream_write32(real_fn, stream, addr, value, flags);
}
KG_HOOK_EXPORT CUresult cuStreamWriteValue32_ptsz(CUstream stream, CUdeviceptr addr, cuuint32_t value, unsigned int flags) {
    using FnT = CUresult (*)(CUstream, CUdeviceptr, cuuint32_t, unsigned int);
    static FnT real_fn = resolve_next<FnT>("cuStreamWriteValue32_ptsz");
    if (!real_fn) real_fn = resolve_next<FnT>("cuStreamWriteValue32");
    return dispatch_cu_stream_write32(real_fn, stream, addr, value, flags);
}
KG_HOOK_EXPORT CUresult cuStreamWriteValue32_v2(CUstream stream, CUdeviceptr addr, cuuint32_t value, unsigned int flags) {
    using FnT = CUresult (*)(CUstream, CUdeviceptr, cuuint32_t, unsigned int);
    static FnT real_fn = resolve_next<FnT>("cuStreamWriteValue32_v2");
    if (!real_fn) real_fn = resolve_next<FnT>("cuStreamWriteValue32");
    return dispatch_cu_stream_write32(real_fn, stream, addr, value, flags);
}
KG_HOOK_EXPORT CUresult cuStreamWriteValue32_v2_ptsz(CUstream stream, CUdeviceptr addr, cuuint32_t value, unsigned int flags) {
    using FnT = CUresult (*)(CUstream, CUdeviceptr, cuuint32_t, unsigned int);
    static FnT real_fn = resolve_next<FnT>("cuStreamWriteValue32_v2_ptsz");
    if (!real_fn) real_fn = resolve_next<FnT>("cuStreamWriteValue32_v2");
    return dispatch_cu_stream_write32(real_fn, stream, addr, value, flags);
}

KG_HOOK_EXPORT CUresult cuStreamWriteValue64(CUstream stream, CUdeviceptr addr, cuuint64_t value, unsigned int flags) {
    using FnT = CUresult (*)(CUstream, CUdeviceptr, cuuint64_t, unsigned int);
    static FnT real_fn = resolve_next<FnT>("cuStreamWriteValue64");
    return dispatch_cu_stream_write64(real_fn, stream, addr, value, flags);
}
KG_HOOK_EXPORT CUresult cuStreamWriteValue64_ptsz(CUstream stream, CUdeviceptr addr, cuuint64_t value, unsigned int flags) {
    using FnT = CUresult (*)(CUstream, CUdeviceptr, cuuint64_t, unsigned int);
    static FnT real_fn = resolve_next<FnT>("cuStreamWriteValue64_ptsz");
    if (!real_fn) real_fn = resolve_next<FnT>("cuStreamWriteValue64");
    return dispatch_cu_stream_write64(real_fn, stream, addr, value, flags);
}
KG_HOOK_EXPORT CUresult cuStreamWriteValue64_v2(CUstream stream, CUdeviceptr addr, cuuint64_t value, unsigned int flags) {
    using FnT = CUresult (*)(CUstream, CUdeviceptr, cuuint64_t, unsigned int);
    static FnT real_fn = resolve_next<FnT>("cuStreamWriteValue64_v2");
    if (!real_fn) real_fn = resolve_next<FnT>("cuStreamWriteValue64");
    return dispatch_cu_stream_write64(real_fn, stream, addr, value, flags);
}
KG_HOOK_EXPORT CUresult cuStreamWriteValue64_v2_ptsz(CUstream stream, CUdeviceptr addr, cuuint64_t value, unsigned int flags) {
    using FnT = CUresult (*)(CUstream, CUdeviceptr, cuuint64_t, unsigned int);
    static FnT real_fn = resolve_next<FnT>("cuStreamWriteValue64_v2_ptsz");
    if (!real_fn) real_fn = resolve_next<FnT>("cuStreamWriteValue64_v2");
    return dispatch_cu_stream_write64(real_fn, stream, addr, value, flags);
}

KG_HOOK_EXPORT CUresult cuStreamBatchMemOp(CUstream stream, unsigned int count, CUstreamBatchMemOpParams* paramArray, unsigned int flags) {
    using FnT = CUresult (*)(CUstream, unsigned int, CUstreamBatchMemOpParams*, unsigned int);
    static FnT real_fn = resolve_next<FnT>("cuStreamBatchMemOp");
    return dispatch_cu_stream_batch_mem_op(real_fn, stream, count, paramArray, flags);
}
KG_HOOK_EXPORT CUresult cuStreamBatchMemOp_ptsz(CUstream stream, unsigned int count, CUstreamBatchMemOpParams* paramArray, unsigned int flags) {
    using FnT = CUresult (*)(CUstream, unsigned int, CUstreamBatchMemOpParams*, unsigned int);
    static FnT real_fn = resolve_next<FnT>("cuStreamBatchMemOp_ptsz");
    if (!real_fn) real_fn = resolve_next<FnT>("cuStreamBatchMemOp");
    return dispatch_cu_stream_batch_mem_op(real_fn, stream, count, paramArray, flags);
}
KG_HOOK_EXPORT CUresult cuStreamBatchMemOp_v2(CUstream stream, unsigned int count, CUstreamBatchMemOpParams* paramArray, unsigned int flags) {
    using FnT = CUresult (*)(CUstream, unsigned int, CUstreamBatchMemOpParams*, unsigned int);
    static FnT real_fn = resolve_next<FnT>("cuStreamBatchMemOp_v2");
    if (!real_fn) real_fn = resolve_next<FnT>("cuStreamBatchMemOp");
    return dispatch_cu_stream_batch_mem_op(real_fn, stream, count, paramArray, flags);
}
KG_HOOK_EXPORT CUresult cuStreamBatchMemOp_v2_ptsz(CUstream stream, unsigned int count, CUstreamBatchMemOpParams* paramArray, unsigned int flags) {
    using FnT = CUresult (*)(CUstream, unsigned int, CUstreamBatchMemOpParams*, unsigned int);
    static FnT real_fn = resolve_next<FnT>("cuStreamBatchMemOp_v2_ptsz");
    if (!real_fn) real_fn = resolve_next<FnT>("cuStreamBatchMemOp_v2");
    return dispatch_cu_stream_batch_mem_op(real_fn, stream, count, paramArray, flags);
}

// CUDA 12.8+ Batch Async Memcpy Interceptors
#if defined(CUDA_VERSION) && CUDA_VERSION >= 12080
#ifdef cuMemcpyBatchAsync
#undef cuMemcpyBatchAsync
#endif
#ifdef cuMemcpy3DBatchAsync
#undef cuMemcpy3DBatchAsync
#endif

static bool validate_batch_1d_ptrs(const uint64_t* dsts,
                                   const uint64_t* srcs,
                                   const size_t* sizes,
                                   size_t count,
                                   std::vector<TrackedGraphMemSpan>& out_spans) {
    out_spans.clear();
    if (count == 0) return true;
    if (!dsts || !srcs || !sizes) return false;
    auto& rt = SandboxRuntime::instance();
    for (size_t i = 0; i < count; ++i) {
        if (sizes[i] == 0) continue;
        out_spans.push_back(TrackedGraphMemSpan{dsts[i], sizes[i], true});
        out_spans.push_back(TrackedGraphMemSpan{srcs[i], sizes[i], false});
        if (!rt.validate_host_mem_write(dsts[i], sizes[i]) ||
            !rt.validate_host_mem_read(srcs[i], sizes[i])) {
            return false;
        }
    }
    return true;
}

KG_HOOK_EXPORT CUresult cuMemcpyBatchAsync(CUdeviceptr* dsts, CUdeviceptr* srcs, size_t* sizes, size_t count,
                                           CUmemcpyAttributes* attrs, size_t* attrsIdxs, size_t numAttrs,
                                           size_t* failIdx, CUstream hStream) {
    std::vector<TrackedGraphMemSpan> spans;
    if (!validate_batch_1d_ptrs(reinterpret_cast<const uint64_t*>(dsts),
                                reinterpret_cast<const uint64_t*>(srcs), sizes, count, spans)) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    using FnT = CUresult (*)(CUdeviceptr*, CUdeviceptr*, size_t*, size_t,
                             CUmemcpyAttributes*, size_t*, size_t, size_t*, CUstream);
    static FnT real_fn = resolve_next<FnT>("cuMemcpyBatchAsync");
    CUresult r = real_fn ? real_fn(dsts, srcs, sizes, count, attrs, attrsIdxs, numAttrs, failIdx, hStream)
                         : CUDA_ERROR_NOT_SUPPORTED;
    if (r == CUDA_SUCCESS && hStream != nullptr) maybe_record_captured_mem_spans(reinterpret_cast<void*>(hStream), spans);
    return r;
}

KG_HOOK_EXPORT CUresult cuMemcpyBatchAsync_ptsz(CUdeviceptr* dsts, CUdeviceptr* srcs, size_t* sizes, size_t count,
                                                CUmemcpyAttributes* attrs, size_t* attrsIdxs, size_t numAttrs,
                                                size_t* failIdx, CUstream hStream) {
    std::vector<TrackedGraphMemSpan> spans;
    if (!validate_batch_1d_ptrs(reinterpret_cast<const uint64_t*>(dsts),
                                reinterpret_cast<const uint64_t*>(srcs), sizes, count, spans)) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    using FnT = CUresult (*)(CUdeviceptr*, CUdeviceptr*, size_t*, size_t,
                             CUmemcpyAttributes*, size_t*, size_t, size_t*, CUstream);
    static FnT real_fn = resolve_next<FnT>("cuMemcpyBatchAsync_ptsz");
    if (!real_fn) real_fn = resolve_next<FnT>("cuMemcpyBatchAsync");
    CUresult r = real_fn ? real_fn(dsts, srcs, sizes, count, attrs, attrsIdxs, numAttrs, failIdx, hStream)
                         : CUDA_ERROR_NOT_SUPPORTED;
    if (r == CUDA_SUCCESS && hStream != nullptr) maybe_record_captured_mem_spans(reinterpret_cast<void*>(hStream), spans);
    return r;
}

KG_HOOK_EXPORT CUresult cuMemcpy3DBatchAsync(size_t numOps, CUDA_MEMCPY3D_BATCH_OP* opList,
                                             size_t* failIdx, unsigned long long flags, CUstream hStream) {
    auto& rt = SandboxRuntime::instance();
    bool untrusted_capture = false;
    if (rt.is_enabled() && !is_trusted_system_cuda_caller(__builtin_return_address(0))) {
        if (rt.session_active()) {
            rt.record_session_fault(KG_FAULT_GLOBAL_WRITE_OOB, 0,
                                    "Fail-Closed: untrusted cuMemcpy3DBatchAsync blocked during active session");
            return CUDA_ERROR_INVALID_VALUE;
        }
        untrusted_capture = (hStream != nullptr);
    }
    using FnT = CUresult (*)(size_t, CUDA_MEMCPY3D_BATCH_OP*, size_t*, unsigned long long, CUstream);
    static FnT real_fn = resolve_next<FnT>("cuMemcpy3DBatchAsync");
    CUresult r = real_fn ? real_fn(numOps, opList, failIdx, flags, hStream) : CUDA_ERROR_NOT_SUPPORTED;
    if (r == CUDA_SUCCESS && untrusted_capture) {
        const uint64_t cap_id = rt.driver().stream_capture_id(reinterpret_cast<void*>(hStream));
        if (cap_id != 0) rt.mark_stream_capture_untrusted(cap_id);
    }
    return r;
}

KG_HOOK_EXPORT CUresult cuMemcpy3DBatchAsync_ptsz(size_t numOps, CUDA_MEMCPY3D_BATCH_OP* opList,
                                                  size_t* failIdx, unsigned long long flags, CUstream hStream) {
    auto& rt = SandboxRuntime::instance();
    bool untrusted_capture = false;
    if (rt.is_enabled() && !is_trusted_system_cuda_caller(__builtin_return_address(0))) {
        if (rt.session_active()) {
            rt.record_session_fault(KG_FAULT_GLOBAL_WRITE_OOB, 0,
                                    "Fail-Closed: untrusted cuMemcpy3DBatchAsync_ptsz blocked during active session");
            return CUDA_ERROR_INVALID_VALUE;
        }
        untrusted_capture = (hStream != nullptr);
    }
    using FnT = CUresult (*)(size_t, CUDA_MEMCPY3D_BATCH_OP*, size_t*, unsigned long long, CUstream);
    static FnT real_fn = resolve_next<FnT>("cuMemcpy3DBatchAsync_ptsz");
    if (!real_fn) real_fn = resolve_next<FnT>("cuMemcpy3DBatchAsync");
    CUresult r = real_fn ? real_fn(numOps, opList, failIdx, flags, hStream) : CUDA_ERROR_NOT_SUPPORTED;
    if (r == CUDA_SUCCESS && untrusted_capture) {
        const uint64_t cap_id = rt.driver().stream_capture_id(reinterpret_cast<void*>(hStream));
        if (cap_id != 0) rt.mark_stream_capture_untrusted(cap_id);
    }
    return r;
}

#if CUDA_VERSION >= 13000
KG_HOOK_EXPORT CUresult cuMemcpyBatchAsync_v2(CUdeviceptr* dsts, CUdeviceptr* srcs, size_t* sizes, size_t count,
                                              CUmemcpyAttributes* attrs, size_t* attrsIdxs, size_t numAttrs,
                                              CUstream hStream) {
    std::vector<TrackedGraphMemSpan> spans;
    if (!validate_batch_1d_ptrs(reinterpret_cast<const uint64_t*>(dsts),
                                reinterpret_cast<const uint64_t*>(srcs), sizes, count, spans)) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    using FnT = CUresult (*)(CUdeviceptr*, CUdeviceptr*, size_t*, size_t,
                             CUmemcpyAttributes*, size_t*, size_t, CUstream);
    static FnT real_fn = resolve_next<FnT>("cuMemcpyBatchAsync_v2");
    CUresult r = real_fn ? real_fn(dsts, srcs, sizes, count, attrs, attrsIdxs, numAttrs, hStream)
                         : CUDA_ERROR_NOT_SUPPORTED;
    if (r == CUDA_SUCCESS && hStream != nullptr) maybe_record_captured_mem_spans(reinterpret_cast<void*>(hStream), spans);
    return r;
}

KG_HOOK_EXPORT CUresult cuMemcpyBatchAsync_v2_ptsz(CUdeviceptr* dsts, CUdeviceptr* srcs, size_t* sizes, size_t count,
                                                   CUmemcpyAttributes* attrs, size_t* attrsIdxs, size_t numAttrs,
                                                   CUstream hStream) {
    std::vector<TrackedGraphMemSpan> spans;
    if (!validate_batch_1d_ptrs(reinterpret_cast<const uint64_t*>(dsts),
                                reinterpret_cast<const uint64_t*>(srcs), sizes, count, spans)) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    using FnT = CUresult (*)(CUdeviceptr*, CUdeviceptr*, size_t*, size_t,
                             CUmemcpyAttributes*, size_t*, size_t, CUstream);
    static FnT real_fn = resolve_next<FnT>("cuMemcpyBatchAsync_v2_ptsz");
    if (!real_fn) real_fn = resolve_next<FnT>("cuMemcpyBatchAsync_v2");
    CUresult r = real_fn ? real_fn(dsts, srcs, sizes, count, attrs, attrsIdxs, numAttrs, hStream)
                         : CUDA_ERROR_NOT_SUPPORTED;
    if (r == CUDA_SUCCESS && hStream != nullptr) maybe_record_captured_mem_spans(reinterpret_cast<void*>(hStream), spans);
    return r;
}

KG_HOOK_EXPORT CUresult cuMemcpy3DBatchAsync_v2(size_t numOps, CUDA_MEMCPY3D_BATCH_OP* opList,
                                                unsigned long long flags, CUstream hStream) {
    auto& rt = SandboxRuntime::instance();
    bool untrusted_capture = false;
    if (rt.is_enabled() && !is_trusted_system_cuda_caller(__builtin_return_address(0))) {
        if (rt.session_active()) {
            rt.record_session_fault(KG_FAULT_GLOBAL_WRITE_OOB, 0,
                                    "Fail-Closed: untrusted cuMemcpy3DBatchAsync_v2 blocked during active session");
            return CUDA_ERROR_INVALID_VALUE;
        }
        untrusted_capture = (hStream != nullptr);
    }
    using FnT = CUresult (*)(size_t, CUDA_MEMCPY3D_BATCH_OP*, unsigned long long, CUstream);
    static FnT real_fn = resolve_next<FnT>("cuMemcpy3DBatchAsync_v2");
    CUresult r = real_fn ? real_fn(numOps, opList, flags, hStream) : CUDA_ERROR_NOT_SUPPORTED;
    if (r == CUDA_SUCCESS && untrusted_capture) {
        const uint64_t cap_id = rt.driver().stream_capture_id(reinterpret_cast<void*>(hStream));
        if (cap_id != 0) rt.mark_stream_capture_untrusted(cap_id);
    }
    return r;
}

KG_HOOK_EXPORT CUresult cuMemcpy3DBatchAsync_v2_ptsz(size_t numOps, CUDA_MEMCPY3D_BATCH_OP* opList,
                                                     unsigned long long flags, CUstream hStream) {
    auto& rt = SandboxRuntime::instance();
    bool untrusted_capture = false;
    if (rt.is_enabled() && !is_trusted_system_cuda_caller(__builtin_return_address(0))) {
        if (rt.session_active()) {
            rt.record_session_fault(KG_FAULT_GLOBAL_WRITE_OOB, 0,
                                    "Fail-Closed: untrusted cuMemcpy3DBatchAsync_v2_ptsz blocked during active session");
            return CUDA_ERROR_INVALID_VALUE;
        }
        untrusted_capture = (hStream != nullptr);
    }
    using FnT = CUresult (*)(size_t, CUDA_MEMCPY3D_BATCH_OP*, unsigned long long, CUstream);
    static FnT real_fn = resolve_next<FnT>("cuMemcpy3DBatchAsync_v2_ptsz");
    if (!real_fn) real_fn = resolve_next<FnT>("cuMemcpy3DBatchAsync_v2");
    CUresult r = real_fn ? real_fn(numOps, opList, flags, hStream) : CUDA_ERROR_NOT_SUPPORTED;
    if (r == CUDA_SUCCESS && untrusted_capture) {
        const uint64_t cap_id = rt.driver().stream_capture_id(reinterpret_cast<void*>(hStream));
        if (cap_id != 0) rt.mark_stream_capture_untrusted(cap_id);
    }
    return r;
}

KG_HOOK_EXPORT int cudaMemcpyBatchAsync(void* const* dsts, const void* const* srcs, const size_t* sizes, size_t count,
                                        void* attrs, size_t* attrsIdxs, size_t numAttrs, void* stream) {
    std::vector<TrackedGraphMemSpan> spans;
    if (!validate_batch_1d_ptrs(reinterpret_cast<const uint64_t*>(dsts),
                                reinterpret_cast<const uint64_t*>(srcs), sizes, count, spans)) return 1;
    using FnT = int (*)(void* const*, const void* const*, const size_t*, size_t, void*, size_t*, size_t, void*);
    static FnT real_fn = resolve_next<FnT>("cudaMemcpyBatchAsync");
    int r = real_fn ? real_fn(dsts, srcs, sizes, count, attrs, attrsIdxs, numAttrs, stream) : 1;
    if (r == 0 && stream != nullptr) maybe_record_captured_mem_spans(stream, spans);
    return r;
}

KG_HOOK_EXPORT int cudaMemcpyBatchAsync_ptsz(void* const* dsts, const void* const* srcs, const size_t* sizes, size_t count,
                                             void* attrs, size_t* attrsIdxs, size_t numAttrs, void* stream) {
    std::vector<TrackedGraphMemSpan> spans;
    if (!validate_batch_1d_ptrs(reinterpret_cast<const uint64_t*>(dsts),
                                reinterpret_cast<const uint64_t*>(srcs), sizes, count, spans)) return 1;
    using FnT = int (*)(void* const*, const void* const*, const size_t*, size_t, void*, size_t*, size_t, void*);
    static FnT real_fn = resolve_next<FnT>("cudaMemcpyBatchAsync_ptsz");
    if (!real_fn) real_fn = resolve_next<FnT>("cudaMemcpyBatchAsync");
    int r = real_fn ? real_fn(dsts, srcs, sizes, count, attrs, attrsIdxs, numAttrs, stream) : 1;
    if (r == 0 && stream != nullptr) maybe_record_captured_mem_spans(stream, spans);
    return r;
}

KG_HOOK_EXPORT int cudaMemcpy3DBatchAsync(size_t numOps, void* opList, unsigned long long flags, void* stream) {
    auto& rt = SandboxRuntime::instance();
    bool untrusted_capture = false;
    if (rt.is_enabled() && !is_trusted_system_cuda_caller(__builtin_return_address(0))) {
        if (rt.session_active()) {
            rt.record_session_fault(KG_FAULT_GLOBAL_WRITE_OOB, 0,
                                    "Fail-Closed: untrusted cudaMemcpy3DBatchAsync blocked during active session");
            return 1;
        }
        untrusted_capture = (stream != nullptr);
    }
    using FnT = int (*)(size_t, void*, unsigned long long, void*);
    static FnT real_fn = resolve_next<FnT>("cudaMemcpy3DBatchAsync");
    int r = real_fn ? real_fn(numOps, opList, flags, stream) : 1;
    if (r == 0 && untrusted_capture) {
        const uint64_t cap_id = rt.driver().stream_capture_id(stream);
        if (cap_id != 0) rt.mark_stream_capture_untrusted(cap_id);
    }
    return r;
}

KG_HOOK_EXPORT int cudaMemcpy3DBatchAsync_ptsz(size_t numOps, void* opList, unsigned long long flags, void* stream) {
    auto& rt = SandboxRuntime::instance();
    bool untrusted_capture = false;
    if (rt.is_enabled() && !is_trusted_system_cuda_caller(__builtin_return_address(0))) {
        if (rt.session_active()) {
            rt.record_session_fault(KG_FAULT_GLOBAL_WRITE_OOB, 0,
                                    "Fail-Closed: untrusted cudaMemcpy3DBatchAsync_ptsz blocked during active session");
            return 1;
        }
        untrusted_capture = (stream != nullptr);
    }
    using FnT = int (*)(size_t, void*, unsigned long long, void*);
    static FnT real_fn = resolve_next<FnT>("cudaMemcpy3DBatchAsync_ptsz");
    if (!real_fn) real_fn = resolve_next<FnT>("cudaMemcpy3DBatchAsync");
    int r = real_fn ? real_fn(numOps, opList, flags, stream) : 1;
    if (r == 0 && untrusted_capture) {
        const uint64_t cap_id = rt.driver().stream_capture_id(stream);
        if (cap_id != 0) rt.mark_stream_capture_untrusted(cap_id);
    }
    return r;
}
#else
KG_HOOK_EXPORT int cudaMemcpyBatchAsync(void** dsts, void** srcs, size_t* sizes, size_t count,
                                        void* attrs, size_t* attrsIdxs, size_t numAttrs, size_t* failIdx, void* stream) {
    std::vector<TrackedGraphMemSpan> spans;
    if (!validate_batch_1d_ptrs(reinterpret_cast<const uint64_t*>(dsts),
                                reinterpret_cast<const uint64_t*>(srcs), sizes, count, spans)) return 1;
    using FnT = int (*)(void**, void**, size_t*, size_t, void*, size_t*, size_t, size_t*, void*);
    static FnT real_fn = resolve_next<FnT>("cudaMemcpyBatchAsync");
    int r = real_fn ? real_fn(dsts, srcs, sizes, count, attrs, attrsIdxs, numAttrs, failIdx, stream) : 1;
    if (r == 0 && stream != nullptr) maybe_record_captured_mem_spans(stream, spans);
    return r;
}

KG_HOOK_EXPORT int cudaMemcpyBatchAsync_ptsz(void** dsts, void** srcs, size_t* sizes, size_t count,
                                             void* attrs, size_t* attrsIdxs, size_t numAttrs, size_t* failIdx, void* stream) {
    std::vector<TrackedGraphMemSpan> spans;
    if (!validate_batch_1d_ptrs(reinterpret_cast<const uint64_t*>(dsts),
                                reinterpret_cast<const uint64_t*>(srcs), sizes, count, spans)) return 1;
    using FnT = int (*)(void**, void**, size_t*, size_t, void*, size_t*, size_t, size_t*, void*);
    static FnT real_fn = resolve_next<FnT>("cudaMemcpyBatchAsync_ptsz");
    if (!real_fn) real_fn = resolve_next<FnT>("cudaMemcpyBatchAsync");
    int r = real_fn ? real_fn(dsts, srcs, sizes, count, attrs, attrsIdxs, numAttrs, failIdx, stream) : 1;
    if (r == 0 && stream != nullptr) maybe_record_captured_mem_spans(stream, spans);
    return r;
}

KG_HOOK_EXPORT int cudaMemcpy3DBatchAsync(size_t numOps, void* opList, size_t* failIdx, unsigned long long flags, void* stream) {
    auto& rt = SandboxRuntime::instance();
    bool untrusted_capture = false;
    if (rt.is_enabled() && !is_trusted_system_cuda_caller(__builtin_return_address(0))) {
        if (rt.session_active()) {
            rt.record_session_fault(KG_FAULT_GLOBAL_WRITE_OOB, 0,
                                    "Fail-Closed: untrusted cudaMemcpy3DBatchAsync blocked during active session");
            return 1;
        }
        untrusted_capture = (stream != nullptr);
    }
    using FnT = int (*)(size_t, void*, size_t*, unsigned long long, void*);
    static FnT real_fn = resolve_next<FnT>("cudaMemcpy3DBatchAsync");
    int r = real_fn ? real_fn(numOps, opList, failIdx, flags, stream) : 1;
    if (r == 0 && untrusted_capture) {
        const uint64_t cap_id = rt.driver().stream_capture_id(stream);
        if (cap_id != 0) rt.mark_stream_capture_untrusted(cap_id);
    }
    return r;
}

KG_HOOK_EXPORT int cudaMemcpy3DBatchAsync_ptsz(size_t numOps, void* opList, size_t* failIdx, unsigned long long flags, void* stream) {
    auto& rt = SandboxRuntime::instance();
    bool untrusted_capture = false;
    if (rt.is_enabled() && !is_trusted_system_cuda_caller(__builtin_return_address(0))) {
        if (rt.session_active()) {
            rt.record_session_fault(KG_FAULT_GLOBAL_WRITE_OOB, 0,
                                    "Fail-Closed: untrusted cudaMemcpy3DBatchAsync_ptsz blocked during active session");
            return 1;
        }
        untrusted_capture = (stream != nullptr);
    }
    using FnT = int (*)(size_t, void*, size_t*, unsigned long long, void*);
    static FnT real_fn = resolve_next<FnT>("cudaMemcpy3DBatchAsync_ptsz");
    if (!real_fn) real_fn = resolve_next<FnT>("cudaMemcpy3DBatchAsync");
    int r = real_fn ? real_fn(numOps, opList, failIdx, flags, stream) : 1;
    if (r == 0 && untrusted_capture) {
        const uint64_t cap_id = rt.driver().stream_capture_id(stream);
        if (cap_id != 0) rt.mark_stream_capture_untrusted(cap_id);
    }
    return r;
}
#endif
#endif

// ============================================================================
// Hopper sm_90 TMA CUtensorMap Host Descriptor Validation Hooks
// ============================================================================
#if defined(CUDA_VERSION) && CUDA_VERSION >= 12000
KG_HOOK_EXPORT CUresult cuTensorMapEncodeTiled(
    CUtensorMap* tensorMap,
    CUtensorMapDataType tensorDataType,
    cuuint32_t tensorRank,
    void* globalAddress,
    const cuuint64_t* globalDim,
    const cuuint64_t* globalStrides,
    const cuuint32_t* boxDim,
    const cuuint32_t* elementStrides,
    CUtensorMapInterleave interleave,
    CUtensorMapSwizzle swizzle,
    CUtensorMapL2promotion l2Promotion,
    CUtensorMapFloatOOBfill oobFill) {
    size_t elem_sz = 0;
    bool overflowed = false;
    switch (tensorDataType) {
        case CU_TENSOR_MAP_DATA_TYPE_UINT8: elem_sz = 1; break;
        case CU_TENSOR_MAP_DATA_TYPE_UINT16:
        case CU_TENSOR_MAP_DATA_TYPE_FLOAT16:
        case CU_TENSOR_MAP_DATA_TYPE_BFLOAT16: elem_sz = 2; break;
        case CU_TENSOR_MAP_DATA_TYPE_INT32:
        case CU_TENSOR_MAP_DATA_TYPE_UINT32:
        case CU_TENSOR_MAP_DATA_TYPE_FLOAT32:
        case CU_TENSOR_MAP_DATA_TYPE_FLOAT32_FTZ:
        case CU_TENSOR_MAP_DATA_TYPE_TFLOAT32:
        case CU_TENSOR_MAP_DATA_TYPE_TFLOAT32_FTZ: elem_sz = 4; break;
        case CU_TENSOR_MAP_DATA_TYPE_INT64:
        case CU_TENSOR_MAP_DATA_TYPE_UINT64:
        case CU_TENSOR_MAP_DATA_TYPE_FLOAT64: elem_sz = 8; break;
        default: overflowed = true; break;
    }
    uint64_t span_bytes = elem_sz;
    if (!overflowed && globalDim && tensorRank > 0 && tensorRank <= 5) {
        if (globalDim[0] == 0 || (tensorRank > 1 && globalStrides == nullptr)) {
            overflowed = true;
        } else {
            uint64_t max_byte_off = 0;
            if (!safe_mul_u64(globalDim[0] - 1ULL, elem_sz, max_byte_off)) overflowed = true;
            for (cuuint32_t d = 1; !overflowed && d < tensorRank; ++d) {
                if (globalDim[d] == 0) { overflowed = true; break; }
                uint64_t dim_span = 0;
                if (!safe_mul_u64(globalDim[d] - 1ULL, globalStrides[d - 1], dim_span) ||
                    !safe_add_u64(max_byte_off, dim_span, max_byte_off)) {
                    overflowed = true;
                }
            }
            if (!overflowed) {
                if (!safe_add_u64(max_byte_off, elem_sz, span_bytes)) overflowed = true;
            }
        }
    } else if (tensorRank == 0 || tensorRank > 5 || !globalDim) {
        overflowed = true;
    }
    // Fail-closed: CUtensorMap may be used for TMA stores as well as loads -> require writable access!
    if (overflowed || !SandboxRuntime::instance().validate_tensor_map_region(
                          reinterpret_cast<uint64_t>(globalAddress), static_cast<size_t>(span_bytes), true)) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    using FnT = CUresult (*)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*,
                             const cuuint64_t*, const cuuint64_t*, const cuuint32_t*,
                             const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
                             CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
    static FnT real_fn = resolve_next<FnT>("cuTensorMapEncodeTiled");
    return real_fn ? real_fn(tensorMap, tensorDataType, tensorRank, globalAddress,
                             globalDim, globalStrides, boxDim, elementStrides,
                             interleave, swizzle, l2Promotion, oobFill)
                   : CUDA_ERROR_NOT_SUPPORTED;
}

KG_HOOK_EXPORT CUresult cuTensorMapEncodeIm2col(
    CUtensorMap* tensorMap,
    CUtensorMapDataType tensorDataType,
    cuuint32_t tensorRank,
    void* globalAddress,
    const cuuint64_t* globalDim,
    const cuuint64_t* globalStrides,
    const int* pixelBoxLowerCorner,
    const int* pixelBoxUpperCorner,
    cuuint32_t channelsPerPixel,
    cuuint32_t pixelsPerColumn,
    const cuuint32_t* elementStrides,
    CUtensorMapInterleave interleave,
    CUtensorMapSwizzle swizzle,
    CUtensorMapL2promotion l2Promotion,
    CUtensorMapFloatOOBfill oobFill) {
    auto& rt = SandboxRuntime::instance();
    if (rt.is_enabled() && rt.session_active()) {
        rt.record_session_fault(KG_FAULT_UNSAFE_PTX, reinterpret_cast<uint64_t>(globalAddress),
                                "Fail-Closed: cuTensorMapEncodeIm2col rejected during active sandbox session");
        return CUDA_ERROR_INVALID_VALUE;
    }
    using FnT = CUresult (*)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*,
                             const cuuint64_t*, const cuuint64_t*, const int*, const int*,
                             cuuint32_t, cuuint32_t, const cuuint32_t*, CUtensorMapInterleave,
                             CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
    static FnT real_fn = resolve_next<FnT>("cuTensorMapEncodeIm2col");
    return real_fn ? real_fn(tensorMap, tensorDataType, tensorRank, globalAddress, globalDim,
                             globalStrides, pixelBoxLowerCorner, pixelBoxUpperCorner,
                             channelsPerPixel, pixelsPerColumn, elementStrides, interleave,
                             swizzle, l2Promotion, oobFill)
                   : CUDA_ERROR_NOT_SUPPORTED;
}

KG_HOOK_EXPORT CUresult cuTensorMapReplaceAddress(CUtensorMap* tensorMap, void* globalAddress) {
    auto& rt = SandboxRuntime::instance();
    if (rt.is_enabled() && rt.session_active()) {
        // Cannot verify full TMA span from address replacement alone -> Fail-Closed!
        rt.record_session_fault(KG_FAULT_UNSAFE_PTX, reinterpret_cast<uint64_t>(globalAddress),
                                "Fail-Closed: cuTensorMapReplaceAddress rejected during active sandbox session");
        return CUDA_ERROR_INVALID_VALUE;
    }
    using FnT = CUresult (*)(CUtensorMap*, void*);
    static FnT real_fn = resolve_next<FnT>("cuTensorMapReplaceAddress");
    return real_fn ? real_fn(tensorMap, globalAddress) : CUDA_ERROR_NOT_SUPPORTED;
}

// ============================================================================
// Dynamic Symbol Lookup Interceptors (Closes cuGetProcAddress / cudaGetDriverEntryPoint bypass!)
// ============================================================================
KG_HOOK_EXPORT CUresult cuGetProcAddress_v2(const char* symbol,
                                            void** pfn,
                                            int cudaVersion,
                                            cuuint64_t flags,
                                            CUdriverProcAddressQueryResult* symbolStatus) {
    using FnT = CUresult (*)(const char*, void**, int, cuuint64_t, CUdriverProcAddressQueryResult*);
    static FnT real_fn = resolve_next<FnT>("cuGetProcAddress_v2");
    CUresult r = real_fn ? real_fn(symbol, pfn, cudaVersion, flags, symbolStatus) : CUDA_ERROR_NOT_SUPPORTED;
    if (r == CUDA_SUCCESS && symbol && pfn && *pfn) {
        if (void* hook = lookup_interposed_driver_sym(symbol, cudaVersion, static_cast<uint64_t>(flags))) {
            *pfn = hook;
        }
    }
    return r;
}
#endif

#ifdef cuGetProcAddress
#undef cuGetProcAddress
#endif
KG_HOOK_EXPORT CUresult cuGetProcAddress(const char* symbol,
                                         void** pfn,
                                         int cudaVersion,
                                         cuuint64_t flags) {
    using FnT = CUresult (*)(const char*, void**, int, cuuint64_t);
    static FnT real_fn = resolve_next<FnT>("cuGetProcAddress");
    CUresult r = real_fn ? real_fn(symbol, pfn, cudaVersion, flags) : CUDA_ERROR_NOT_SUPPORTED;
    if (r == CUDA_SUCCESS && symbol && pfn && *pfn) {
        if (void* hook = lookup_interposed_driver_sym(symbol, cudaVersion, static_cast<uint64_t>(flags))) {
            *pfn = hook;
        }
    }
    return r;
}

KG_HOOK_EXPORT int cudaGetDriverEntryPoint(const char* symbol, void** funcPtr, unsigned long long flags, int* driverStatus) {
    using FnT = int (*)(const char*, void**, unsigned long long, int*);
    static FnT real_fn = resolve_next<FnT>("cudaGetDriverEntryPoint");
    int r = real_fn ? real_fn(symbol, funcPtr, flags, driverStatus) : 1;
    if (r == 0 && symbol && funcPtr && *funcPtr) {
#if defined(CUDA_VERSION)
        const int rt_ver = CUDA_VERSION;
#else
        const int rt_ver = 12000;
#endif
        if (void* hook = lookup_interposed_driver_sym(symbol, rt_ver, static_cast<uint64_t>(flags))) {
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
    static FnT real_fn = resolve_next<FnT>("cudaGetDriverEntryPointByVersion");
    int r = real_fn ? real_fn(symbol, funcPtr, cudaVersion, flags, driverStatus) : 1;
    if (r == 0 && symbol && funcPtr && *funcPtr) {
        if (void* hook = lookup_interposed_driver_sym(symbol, static_cast<int>(cudaVersion), static_cast<uint64_t>(flags))) {
            *funcPtr = hook;
        }
    }
    return r;
}

// ============================================================================
// Hardening (SEC-C4): VMM Permission/Mapping, CUDA IPC, Array DMA & Multi-Device Launch Gates
// ============================================================================
KG_HOOK_EXPORT CUresult cuMemSetAccess(CUdeviceptr ptr,
                                       size_t size,
                                       const CUmemAccessDesc* desc,
                                       size_t count) {
    auto& rt = SandboxRuntime::instance();
    if (rt.is_enabled() && rt.session_active() && !is_trusted_system_cuda_caller(__builtin_return_address(0), /*allow_cudart=*/false)) {
        rt.record_session_fault(kernelguard::KG_FAULT_REWARD_TAMPER, static_cast<uint64_t>(ptr),
                                "Fail-Closed: untrusted cuMemSetAccess blocked during active sandbox session");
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
    auto& rt = SandboxRuntime::instance();
    if (rt.is_enabled() && rt.session_active() && !is_trusted_system_cuda_caller(__builtin_return_address(0), /*allow_cudart=*/false)) {
        rt.record_session_fault(kernelguard::KG_FAULT_REWARD_TAMPER, static_cast<uint64_t>(ptr),
                                "Fail-Closed: untrusted cuMemMap blocked during active sandbox session");
        return CUDA_ERROR_NOT_PERMITTED;
    }
    using FnT = CUresult (*)(CUdeviceptr, size_t, size_t, CUmemGenericAllocationHandle, unsigned long long);
    static FnT real_fn = resolve_next<FnT>("cuMemMap");
    return real_fn ? real_fn(ptr, size, offset, handle, flags) : CUDA_ERROR_UNKNOWN;
}

KG_HOOK_EXPORT CUresult cuMemUnmap(CUdeviceptr ptr, size_t size) {
    auto& rt = SandboxRuntime::instance();
    if (rt.is_enabled() && rt.session_active() && !is_trusted_system_cuda_caller(__builtin_return_address(0), /*allow_cudart=*/false)) {
        rt.record_session_fault(kernelguard::KG_FAULT_REWARD_TAMPER, static_cast<uint64_t>(ptr),
                                "Fail-Closed: untrusted cuMemUnmap blocked during active sandbox session");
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
    auto& rt = SandboxRuntime::instance();
    if (rt.is_enabled() && rt.session_active() && !is_trusted_system_cuda_caller(__builtin_return_address(0), /*allow_cudart=*/false)) {
        rt.record_session_fault(kernelguard::KG_FAULT_REWARD_TAMPER, 0,
                                "Fail-Closed: untrusted cuMemExportToShareableHandle blocked during active sandbox session");
        return CUDA_ERROR_NOT_PERMITTED;
    }
    using FnT = CUresult (*)(void*, CUmemGenericAllocationHandle, CUmemAllocationHandleType, unsigned long long);
    static FnT real_fn = resolve_next<FnT>("cuMemExportToShareableHandle");
    return real_fn ? real_fn(shareableHandle, handle, handleType, flags) : CUDA_ERROR_UNKNOWN;
}

KG_HOOK_EXPORT CUresult cuMemImportFromShareableHandle(CUmemGenericAllocationHandle* handle,
                                                       void* osHandle,
                                                       CUmemAllocationHandleType shHandleType) {
    auto& rt = SandboxRuntime::instance();
    if (rt.is_enabled() && rt.session_active() && !is_trusted_system_cuda_caller(__builtin_return_address(0), /*allow_cudart=*/false)) {
        rt.record_session_fault(kernelguard::KG_FAULT_REWARD_TAMPER, 0,
                                "Fail-Closed: untrusted cuMemImportFromShareableHandle blocked during active sandbox session");
        return CUDA_ERROR_NOT_PERMITTED;
    }
    using FnT = CUresult (*)(CUmemGenericAllocationHandle*, void*, CUmemAllocationHandleType);
    static FnT real_fn = resolve_next<FnT>("cuMemImportFromShareableHandle");
    return real_fn ? real_fn(handle, osHandle, shHandleType) : CUDA_ERROR_UNKNOWN;
}

#if defined(CUDA_VERSION) && CUDA_VERSION >= 11070
KG_HOOK_EXPORT CUresult cuMemMapArrayAsync(CUarrayMapInfo* mapInfoList, unsigned int count, CUstream hStream) {
    auto& rt = SandboxRuntime::instance();
    if (rt.is_enabled() && rt.session_active() && !is_trusted_system_cuda_caller(__builtin_return_address(0), /*allow_cudart=*/false)) {
        rt.record_session_fault(kernelguard::KG_FAULT_REWARD_TAMPER, 0,
                                "Fail-Closed: untrusted cuMemMapArrayAsync blocked during active sandbox session");
        return CUDA_ERROR_NOT_PERMITTED;
    }
    using FnT = CUresult (*)(CUarrayMapInfo*, unsigned int, CUstream);
    static FnT real_fn = resolve_next<FnT>("cuMemMapArrayAsync");
    return real_fn ? real_fn(mapInfoList, count, hStream) : CUDA_ERROR_NOT_SUPPORTED;
}

KG_HOOK_EXPORT CUresult cuMemMapArrayAsync_ptsz(CUarrayMapInfo* mapInfoList, unsigned int count, CUstream hStream) {
    auto& rt = SandboxRuntime::instance();
    if (rt.is_enabled() && rt.session_active() && !is_trusted_system_cuda_caller(__builtin_return_address(0), /*allow_cudart=*/false)) {
        rt.record_session_fault(kernelguard::KG_FAULT_REWARD_TAMPER, 0,
                                "Fail-Closed: untrusted cuMemMapArrayAsync_ptsz blocked during active sandbox session");
        return CUDA_ERROR_NOT_PERMITTED;
    }
    using FnT = CUresult (*)(CUarrayMapInfo*, unsigned int, CUstream);
    static FnT real_fn = resolve_next<FnT>("cuMemMapArrayAsync_ptsz");
    if (!real_fn) real_fn = resolve_next<FnT>("cuMemMapArrayAsync");
    return real_fn ? real_fn(mapInfoList, count, hStream) : CUDA_ERROR_NOT_SUPPORTED;
}
#endif

KG_HOOK_EXPORT CUresult cuIpcOpenMemHandle(CUdeviceptr* pdptr, CUipcMemHandle handle, unsigned int Flags) {
    auto& rt = SandboxRuntime::instance();
    if (rt.is_enabled() && rt.session_active() && !is_trusted_system_cuda_caller(__builtin_return_address(0), /*allow_cudart=*/false)) {
        rt.record_session_fault(kernelguard::KG_FAULT_REWARD_TAMPER, 0,
                                "Fail-Closed: untrusted cuIpcOpenMemHandle blocked during active sandbox session");
        return CUDA_ERROR_NOT_PERMITTED;
    }
    using FnT = CUresult (*)(CUdeviceptr*, CUipcMemHandle, unsigned int);
    static FnT real_fn = resolve_next<FnT>("cuIpcOpenMemHandle_v2");
    if (!real_fn) real_fn = resolve_next<FnT>("cuIpcOpenMemHandle");
    return real_fn ? real_fn(pdptr, handle, Flags) : CUDA_ERROR_UNKNOWN;
}

KG_HOOK_EXPORT int cudaIpcOpenMemHandle(void** devPtr, cudaIpcMemHandle_t handle, unsigned int flags) {
    auto& rt = SandboxRuntime::instance();
    if (rt.is_enabled() && rt.session_active() && !is_trusted_system_cuda_caller(__builtin_return_address(0), /*allow_cudart=*/false)) {
        rt.record_session_fault(kernelguard::KG_FAULT_REWARD_TAMPER, 0,
                                "Fail-Closed: untrusted cudaIpcOpenMemHandle blocked during active sandbox session");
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
    auto& rt = SandboxRuntime::instance();
    if (rt.is_enabled() && rt.session_active() && !is_trusted_system_cuda_caller(__builtin_return_address(0), /*allow_cudart=*/false)) {
        rt.record_session_fault(kernelguard::KG_FAULT_REWARD_TAMPER, 0,
                                "Fail-Closed: untrusted cuMemcpyHtoA blocked during active sandbox session");
        return CUDA_ERROR_NOT_PERMITTED;
    }
    using FnT = CUresult (*)(CUarray, size_t, const void*, size_t);
    static FnT real_fn = resolve_next<FnT>("cuMemcpyHtoA_v2");
    if (!real_fn) real_fn = resolve_next<FnT>("cuMemcpyHtoA");
    return real_fn ? real_fn(dstArray, dstOffset, srcHost, ByteCount) : CUDA_ERROR_UNKNOWN;
}

KG_HOOK_EXPORT CUresult cuMemcpyHtoA_v2_ptds(CUarray dstArray, size_t dstOffset, const void* srcHost, size_t ByteCount) {
    return cuMemcpyHtoA(dstArray, dstOffset, srcHost, ByteCount);
}

KG_HOOK_EXPORT CUresult cuMemcpyHtoAAsync(CUarray dstArray, size_t dstOffset, const void* srcHost, size_t ByteCount, CUstream hStream) {
    auto& rt = SandboxRuntime::instance();
    if (rt.is_enabled() && rt.session_active() && !is_trusted_system_cuda_caller(__builtin_return_address(0), /*allow_cudart=*/false)) {
        rt.record_session_fault(kernelguard::KG_FAULT_REWARD_TAMPER, 0,
                                "Fail-Closed: untrusted cuMemcpyHtoAAsync blocked during active sandbox session");
        return CUDA_ERROR_NOT_PERMITTED;
    }
    using FnT = CUresult (*)(CUarray, size_t, const void*, size_t, CUstream);
    static FnT real_fn = resolve_next<FnT>("cuMemcpyHtoAAsync_v2");
    if (!real_fn) real_fn = resolve_next<FnT>("cuMemcpyHtoAAsync");
    return real_fn ? real_fn(dstArray, dstOffset, srcHost, ByteCount, hStream) : CUDA_ERROR_UNKNOWN;
}

KG_HOOK_EXPORT CUresult cuMemcpyHtoAAsync_v2_ptsz(CUarray dstArray, size_t dstOffset, const void* srcHost, size_t ByteCount, CUstream hStream) {
    return cuMemcpyHtoAAsync(dstArray, dstOffset, srcHost, ByteCount, hStream);
}

KG_HOOK_EXPORT CUresult cuMemcpyAtoH(void* dstHost, CUarray srcArray, size_t srcOffset, size_t ByteCount) {
    auto& rt = SandboxRuntime::instance();
    if (rt.is_enabled() && rt.session_active() && !is_trusted_system_cuda_caller(__builtin_return_address(0), /*allow_cudart=*/false)) {
        rt.record_session_fault(kernelguard::KG_FAULT_REWARD_TAMPER, 0,
                                "Fail-Closed: untrusted cuMemcpyAtoH blocked during active sandbox session");
        return CUDA_ERROR_NOT_PERMITTED;
    }
    using FnT = CUresult (*)(void*, CUarray, size_t, size_t);
    static FnT real_fn = resolve_next<FnT>("cuMemcpyAtoH_v2");
    if (!real_fn) real_fn = resolve_next<FnT>("cuMemcpyAtoH");
    return real_fn ? real_fn(dstHost, srcArray, srcOffset, ByteCount) : CUDA_ERROR_UNKNOWN;
}

KG_HOOK_EXPORT CUresult cuMemcpyAtoH_v2_ptds(void* dstHost, CUarray srcArray, size_t srcOffset, size_t ByteCount) {
    return cuMemcpyAtoH(dstHost, srcArray, srcOffset, ByteCount);
}

KG_HOOK_EXPORT CUresult cuMemcpyAtoHAsync(void* dstHost, CUarray srcArray, size_t srcOffset, size_t ByteCount, CUstream hStream) {
    auto& rt = SandboxRuntime::instance();
    if (rt.is_enabled() && rt.session_active() && !is_trusted_system_cuda_caller(__builtin_return_address(0), /*allow_cudart=*/false)) {
        rt.record_session_fault(kernelguard::KG_FAULT_REWARD_TAMPER, 0,
                                "Fail-Closed: untrusted cuMemcpyAtoHAsync blocked during active sandbox session");
        return CUDA_ERROR_NOT_PERMITTED;
    }
    using FnT = CUresult (*)(void*, CUarray, size_t, size_t, CUstream);
    static FnT real_fn = resolve_next<FnT>("cuMemcpyAtoHAsync_v2");
    if (!real_fn) real_fn = resolve_next<FnT>("cuMemcpyAtoHAsync");
    return real_fn ? real_fn(dstHost, srcArray, srcOffset, ByteCount, hStream) : CUDA_ERROR_UNKNOWN;
}

KG_HOOK_EXPORT CUresult cuMemcpyAtoHAsync_v2_ptsz(void* dstHost, CUarray srcArray, size_t srcOffset, size_t ByteCount, CUstream hStream) {
    return cuMemcpyAtoHAsync(dstHost, srcArray, srcOffset, ByteCount, hStream);
}

KG_HOOK_EXPORT CUresult cuMemcpyAtoA(CUarray dstArray, size_t dstOffset, CUarray srcArray, size_t srcOffset, size_t ByteCount) {
    auto& rt = SandboxRuntime::instance();
    if (rt.is_enabled() && rt.session_active() && !is_trusted_system_cuda_caller(__builtin_return_address(0), /*allow_cudart=*/false)) {
        rt.record_session_fault(kernelguard::KG_FAULT_REWARD_TAMPER, 0,
                                "Fail-Closed: untrusted cuMemcpyAtoA blocked during active sandbox session");
        return CUDA_ERROR_NOT_PERMITTED;
    }
    using FnT = CUresult (*)(CUarray, size_t, CUarray, size_t, size_t);
    static FnT real_fn = resolve_next<FnT>("cuMemcpyAtoA_v2");
    if (!real_fn) real_fn = resolve_next<FnT>("cuMemcpyAtoA");
    return real_fn ? real_fn(dstArray, dstOffset, srcArray, srcOffset, ByteCount) : CUDA_ERROR_UNKNOWN;
}

KG_HOOK_EXPORT CUresult cuMemcpyAtoA_v2_ptds(CUarray dstArray, size_t dstOffset, CUarray srcArray, size_t srcOffset, size_t ByteCount) {
    return cuMemcpyAtoA(dstArray, dstOffset, srcArray, srcOffset, ByteCount);
}

// Export unversioned v1 symbols alongside _v2 macros so direct dlsym("cuMemcpyDtoA") etc. hit our hooks!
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

KG_HOOK_EXPORT CUresult cuLaunchCooperativeKernelMultiDevice(CUDA_LAUNCH_PARAMS* launchParamsList,
                                                             unsigned int numDevices,
                                                             unsigned int flags) {
    auto& rt = SandboxRuntime::instance();
    if (rt.is_enabled() && rt.session_active() && !is_trusted_system_cuda_caller(__builtin_return_address(0), /*allow_cudart=*/false)) {
        rt.record_session_fault(kernelguard::KG_FAULT_UNSAFE_PTX, 0,
                                "Fail-Closed: cuLaunchCooperativeKernelMultiDevice blocked during active sandbox session");
        return CUDA_ERROR_NOT_PERMITTED;
    }
    using FnT = CUresult (*)(CUDA_LAUNCH_PARAMS*, unsigned int, unsigned int);
    static FnT real_fn = resolve_next<FnT>("cuLaunchCooperativeKernelMultiDevice");
    return real_fn ? real_fn(launchParamsList, numDevices, flags) : CUDA_ERROR_NOT_SUPPORTED;
}

KG_HOOK_EXPORT int cudaLaunchCooperativeKernelMultiDevice(void* launchParamsList,
                                                          unsigned int numDevices,
                                                          unsigned int flags) {
    auto& rt = SandboxRuntime::instance();
    if (rt.is_enabled() && rt.session_active() && !is_trusted_system_cuda_caller(__builtin_return_address(0), /*allow_cudart=*/false)) {
        rt.record_session_fault(kernelguard::KG_FAULT_UNSAFE_PTX, 0,
                                "Fail-Closed: cudaLaunchCooperativeKernelMultiDevice blocked during active sandbox session");
        return 1;
    }
    using FnT = int (*)(void*, unsigned int, unsigned int);
    static FnT real_fn = resolve_next<FnT>("cudaLaunchCooperativeKernelMultiDevice");
    return real_fn ? real_fn(launchParamsList, numDevices, flags) : 1;
}

KG_HOOK_EXPORT int cudaMemcpyToArray(void* dst, size_t wOffset, size_t hOffset,
                                     const void* src, size_t count, int kind) {
    auto& rt = SandboxRuntime::instance();
    if (rt.is_enabled() && rt.session_active() && !is_trusted_system_cuda_caller(__builtin_return_address(0), /*allow_cudart=*/false)) {
        rt.record_session_fault(kernelguard::KG_FAULT_REWARD_TAMPER, 0,
                                "Fail-Closed: cudaMemcpyToArray blocked during active sandbox session");
        return 1;
    }
    using FnT = int (*)(void*, size_t, size_t, const void*, size_t, int);
    static FnT real_fn = resolve_next<FnT>("cudaMemcpyToArray");
    return real_fn ? real_fn(dst, wOffset, hOffset, src, count, kind) : 1;
}

KG_HOOK_EXPORT int cudaMemcpyToArrayAsync(void* dst, size_t wOffset, size_t hOffset,
                                          const void* src, size_t count, int kind, void* stream) {
    auto& rt = SandboxRuntime::instance();
    if (rt.is_enabled() && rt.session_active() && !is_trusted_system_cuda_caller(__builtin_return_address(0), /*allow_cudart=*/false)) {
        rt.record_session_fault(kernelguard::KG_FAULT_REWARD_TAMPER, 0,
                                "Fail-Closed: cudaMemcpyToArrayAsync blocked during active sandbox session");
        return 1;
    }
    using FnT = int (*)(void*, size_t, size_t, const void*, size_t, int, void*);
    static FnT real_fn = resolve_next<FnT>("cudaMemcpyToArrayAsync");
    return real_fn ? real_fn(dst, wOffset, hOffset, src, count, kind, stream) : 1;
}

KG_HOOK_EXPORT int cudaMemcpyFromArray(void* dst, const void* src, size_t wOffset, size_t hOffset,
                                       size_t count, int kind) {
    auto& rt = SandboxRuntime::instance();
    if (rt.is_enabled() && rt.session_active() && !is_trusted_system_cuda_caller(__builtin_return_address(0), /*allow_cudart=*/false)) {
        rt.record_session_fault(kernelguard::KG_FAULT_REWARD_TAMPER, 0,
                                "Fail-Closed: cudaMemcpyFromArray blocked during active sandbox session");
        return 1;
    }
    using FnT = int (*)(void*, const void*, size_t, size_t, size_t, int);
    static FnT real_fn = resolve_next<FnT>("cudaMemcpyFromArray");
    return real_fn ? real_fn(dst, src, wOffset, hOffset, count, kind) : 1;
}

KG_HOOK_EXPORT int cudaMemcpyFromArrayAsync(void* dst, const void* src, size_t wOffset, size_t hOffset,
                                            size_t count, int kind, void* stream) {
    auto& rt = SandboxRuntime::instance();
    if (rt.is_enabled() && rt.session_active() && !is_trusted_system_cuda_caller(__builtin_return_address(0), /*allow_cudart=*/false)) {
        rt.record_session_fault(kernelguard::KG_FAULT_REWARD_TAMPER, 0,
                                "Fail-Closed: cudaMemcpyFromArrayAsync blocked during active sandbox session");
        return 1;
    }
    using FnT = int (*)(void*, const void*, size_t, size_t, size_t, int, void*);
    static FnT real_fn = resolve_next<FnT>("cudaMemcpyFromArrayAsync");
    return real_fn ? real_fn(dst, src, wOffset, hOffset, count, kind, stream) : 1;
}

KG_HOOK_EXPORT int cudaMemcpy2DToArray(void* dst, size_t wOffset, size_t hOffset,
                                       const void* src, size_t spitch, size_t width, size_t height, int kind) {
    auto& rt = SandboxRuntime::instance();
    if (rt.is_enabled() && rt.session_active() && !is_trusted_system_cuda_caller(__builtin_return_address(0), /*allow_cudart=*/false)) {
        rt.record_session_fault(kernelguard::KG_FAULT_REWARD_TAMPER, 0,
                                "Fail-Closed: cudaMemcpy2DToArray blocked during active sandbox session");
        return 1;
    }
    using FnT = int (*)(void*, size_t, size_t, const void*, size_t, size_t, size_t, int);
    static FnT real_fn = resolve_next<FnT>("cudaMemcpy2DToArray");
    return real_fn ? real_fn(dst, wOffset, hOffset, src, spitch, width, height, kind) : 1;
}

KG_HOOK_EXPORT int cudaMemcpy2DToArrayAsync(void* dst, size_t wOffset, size_t hOffset,
                                            const void* src, size_t spitch, size_t width, size_t height, int kind, void* stream) {
    auto& rt = SandboxRuntime::instance();
    if (rt.is_enabled() && rt.session_active() && !is_trusted_system_cuda_caller(__builtin_return_address(0), /*allow_cudart=*/false)) {
        rt.record_session_fault(kernelguard::KG_FAULT_REWARD_TAMPER, 0,
                                "Fail-Closed: cudaMemcpy2DToArrayAsync blocked during active sandbox session");
        return 1;
    }
    using FnT = int (*)(void*, size_t, size_t, const void*, size_t, size_t, size_t, int, void*);
    static FnT real_fn = resolve_next<FnT>("cudaMemcpy2DToArrayAsync");
    return real_fn ? real_fn(dst, wOffset, hOffset, src, spitch, width, height, kind, stream) : 1;
}

KG_HOOK_EXPORT int cudaMemcpy2DFromArray(void* dst, size_t dpitch, const void* src,
                                         size_t wOffset, size_t hOffset, size_t width, size_t height, int kind) {
    auto& rt = SandboxRuntime::instance();
    if (rt.is_enabled() && rt.session_active() && !is_trusted_system_cuda_caller(__builtin_return_address(0), /*allow_cudart=*/false)) {
        rt.record_session_fault(kernelguard::KG_FAULT_REWARD_TAMPER, 0,
                                "Fail-Closed: cudaMemcpy2DFromArray blocked during active sandbox session");
        return 1;
    }
    using FnT = int (*)(void*, size_t, const void*, size_t, size_t, size_t, size_t, int);
    static FnT real_fn = resolve_next<FnT>("cudaMemcpy2DFromArray");
    return real_fn ? real_fn(dst, dpitch, src, wOffset, hOffset, width, height, kind) : 1;
}

KG_HOOK_EXPORT int cudaMemcpy2DFromArrayAsync(void* dst, size_t dpitch, const void* src,
                                              size_t wOffset, size_t hOffset, size_t width, size_t height, int kind, void* stream) {
    auto& rt = SandboxRuntime::instance();
    if (rt.is_enabled() && rt.session_active() && !is_trusted_system_cuda_caller(__builtin_return_address(0), /*allow_cudart=*/false)) {
        rt.record_session_fault(kernelguard::KG_FAULT_REWARD_TAMPER, 0,
                                "Fail-Closed: cudaMemcpy2DFromArrayAsync blocked during active sandbox session");
        return 1;
    }
    using FnT = int (*)(void*, size_t, const void*, size_t, size_t, size_t, size_t, int, void*);
    static FnT real_fn = resolve_next<FnT>("cudaMemcpy2DFromArrayAsync");
    return real_fn ? real_fn(dst, dpitch, src, wOffset, hOffset, width, height, kind, stream) : 1;
}

KG_HOOK_EXPORT int cudaMemcpyArrayToArray(void* dst, size_t wOffsetDst, size_t hOffsetDst,
                                          const void* src, size_t wOffsetSrc, size_t hOffsetSrc,
                                          size_t count, int kind) {
    auto& rt = SandboxRuntime::instance();
    if (rt.is_enabled() && rt.session_active() && !is_trusted_system_cuda_caller(__builtin_return_address(0), /*allow_cudart=*/false)) {
        rt.record_session_fault(kernelguard::KG_FAULT_REWARD_TAMPER, 0,
                                "Fail-Closed: cudaMemcpyArrayToArray blocked during active sandbox session");
        return 1;
    }
    using FnT = int (*)(void*, size_t, size_t, const void*, size_t, size_t, size_t, int);
    static FnT real_fn = resolve_next<FnT>("cudaMemcpyArrayToArray");
    return real_fn ? real_fn(dst, wOffsetDst, hOffsetDst, src, wOffsetSrc, hOffsetSrc, count, kind) : 1;
}

KG_HOOK_EXPORT int cudaMemcpy2DArrayToArray(void* dst, size_t wOffsetDst, size_t hOffsetDst,
                                            const void* src, size_t wOffsetSrc, size_t hOffsetSrc,
                                            size_t width, size_t height, int kind) {
    auto& rt = SandboxRuntime::instance();
    if (rt.is_enabled() && rt.session_active() && !is_trusted_system_cuda_caller(__builtin_return_address(0), /*allow_cudart=*/false)) {
        rt.record_session_fault(kernelguard::KG_FAULT_REWARD_TAMPER, 0,
                                "Fail-Closed: cudaMemcpy2DArrayToArray blocked during active sandbox session");
        return 1;
    }
    using FnT = int (*)(void*, size_t, size_t, const void*, size_t, size_t, size_t, size_t, int);
    static FnT real_fn = resolve_next<FnT>("cudaMemcpy2DArrayToArray");
    return real_fn ? real_fn(dst, wOffsetDst, hOffsetDst, src, wOffsetSrc, hOffsetSrc, width, height, kind) : 1;
}

} // extern "C"

namespace {

void* lookup_interposed_driver_sym(const char* symbol, int cudaVersion, uint64_t flags) {
    if (!symbol) return nullptr;
    const bool want_ptsz = (flags & 2ULL) != 0; // CU_GET_PROC_ADDRESS_PER_THREAD_DEFAULT_STREAM / cudaEnablePerThreadDefaultStream
    if (std::strcmp(symbol, "cuModuleLoadData") == 0) return reinterpret_cast<void*>(&cuModuleLoadData);
    if (std::strcmp(symbol, "cuModuleLoadDataEx") == 0) return reinterpret_cast<void*>(&cuModuleLoadDataEx);
    if (std::strcmp(symbol, "cuModuleLoadFatBinary") == 0) return reinterpret_cast<void*>(&cuModuleLoadFatBinary);
    if (std::strcmp(symbol, "cuModuleLoad") == 0) return reinterpret_cast<void*>(&cuModuleLoad);
    if (std::strcmp(symbol, "cuModuleUnload") == 0) return reinterpret_cast<void*>(&cuModuleUnload);
    if (std::strcmp(symbol, "cuModuleGetFunction") == 0) return reinterpret_cast<void*>(&cuModuleGetFunction);
    if (std::strcmp(symbol, "cuLinkCreate") == 0 || std::strcmp(symbol, "cuLinkCreate_v2") == 0)
        return reinterpret_cast<void*>(&cuLinkCreate);
    if (std::strcmp(symbol, "cuLinkAddData") == 0 || std::strcmp(symbol, "cuLinkAddData_v2") == 0)
        return reinterpret_cast<void*>(&cuLinkAddData);
    if (std::strcmp(symbol, "cuLinkAddFile") == 0 || std::strcmp(symbol, "cuLinkAddFile_v2") == 0)
        return reinterpret_cast<void*>(&cuLinkAddFile);
    if (std::strcmp(symbol, "cuLinkComplete") == 0) return reinterpret_cast<void*>(&cuLinkComplete);
    if (std::strcmp(symbol, "cuLinkDestroy") == 0) return reinterpret_cast<void*>(&cuLinkDestroy);
    if (std::strcmp(symbol, "cuLaunchKernel_ptsz") == 0) return reinterpret_cast<void*>(&cuLaunchKernel_ptsz);
    if (std::strcmp(symbol, "cuLaunchKernel") == 0) {
        return want_ptsz ? reinterpret_cast<void*>(&cuLaunchKernel_ptsz) : reinterpret_cast<void*>(&cuLaunchKernel);
    }
    if (std::strcmp(symbol, "cuLaunchCooperativeKernel_ptsz") == 0) return reinterpret_cast<void*>(&cuLaunchCooperativeKernel_ptsz);
    if (std::strcmp(symbol, "cuLaunchCooperativeKernel") == 0) {
        return want_ptsz ? reinterpret_cast<void*>(&cuLaunchCooperativeKernel_ptsz) : reinterpret_cast<void*>(&cuLaunchCooperativeKernel);
    }
    if (std::strcmp(symbol, "cuLaunchCooperativeKernelMultiDevice") == 0) {
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
        return reinterpret_cast<void*>(&cuLaunchCooperativeKernelMultiDevice);
#pragma GCC diagnostic pop
    }
    if (std::strcmp(symbol, "cuMemSetAccess") == 0) return reinterpret_cast<void*>(&cuMemSetAccess);
    if (std::strcmp(symbol, "cuMemMap") == 0) return reinterpret_cast<void*>(&cuMemMap);
    if (std::strcmp(symbol, "cuMemUnmap") == 0) return reinterpret_cast<void*>(&cuMemUnmap);
    if (std::strcmp(symbol, "cuMemExportToShareableHandle") == 0) return reinterpret_cast<void*>(&cuMemExportToShareableHandle);
    if (std::strcmp(symbol, "cuMemImportFromShareableHandle") == 0) return reinterpret_cast<void*>(&cuMemImportFromShareableHandle);
#if defined(CUDA_VERSION) && CUDA_VERSION >= 11070
    if (std::strcmp(symbol, "cuMemMapArrayAsync_ptsz") == 0) return reinterpret_cast<void*>(&cuMemMapArrayAsync_ptsz);
    if (std::strcmp(symbol, "cuMemMapArrayAsync") == 0) {
        return want_ptsz ? reinterpret_cast<void*>(&cuMemMapArrayAsync_ptsz) : reinterpret_cast<void*>(&cuMemMapArrayAsync);
    }
#endif
    if (std::strcmp(symbol, "cuIpcOpenMemHandle") == 0 || std::strcmp(symbol, "cuIpcOpenMemHandle_v2") == 0) {
        return reinterpret_cast<void*>(&cuIpcOpenMemHandle);
    }
    if (std::strcmp(symbol, "cuMemcpyDtoA_v2_ptds") == 0) return reinterpret_cast<void*>(&cuMemcpyDtoA_v2_ptds);
    if (std::strcmp(symbol, "cuMemcpyDtoA") == 0 || std::strcmp(symbol, "cuMemcpyDtoA_v2") == 0) {
        return want_ptsz ? reinterpret_cast<void*>(&cuMemcpyDtoA_v2_ptds) : reinterpret_cast<void*>(&cuMemcpyDtoA);
    }
    if (std::strcmp(symbol, "cuMemcpyAtoD_v2_ptds") == 0) return reinterpret_cast<void*>(&cuMemcpyAtoD_v2_ptds);
    if (std::strcmp(symbol, "cuMemcpyAtoD") == 0 || std::strcmp(symbol, "cuMemcpyAtoD_v2") == 0) {
        return want_ptsz ? reinterpret_cast<void*>(&cuMemcpyAtoD_v2_ptds) : reinterpret_cast<void*>(&cuMemcpyAtoD);
    }
    if (std::strcmp(symbol, "cuMemcpyHtoA_v2_ptds") == 0) return reinterpret_cast<void*>(&cuMemcpyHtoA_v2_ptds);
    if (std::strcmp(symbol, "cuMemcpyHtoA") == 0 || std::strcmp(symbol, "cuMemcpyHtoA_v2") == 0) {
        return want_ptsz ? reinterpret_cast<void*>(&cuMemcpyHtoA_v2_ptds) : reinterpret_cast<void*>(&cuMemcpyHtoA);
    }
    if (std::strcmp(symbol, "cuMemcpyHtoAAsync_v2_ptsz") == 0) return reinterpret_cast<void*>(&cuMemcpyHtoAAsync_v2_ptsz);
    if (std::strcmp(symbol, "cuMemcpyHtoAAsync") == 0 || std::strcmp(symbol, "cuMemcpyHtoAAsync_v2") == 0) {
        return want_ptsz ? reinterpret_cast<void*>(&cuMemcpyHtoAAsync_v2_ptsz) : reinterpret_cast<void*>(&cuMemcpyHtoAAsync);
    }
    if (std::strcmp(symbol, "cuMemcpyAtoH_v2_ptds") == 0) return reinterpret_cast<void*>(&cuMemcpyAtoH_v2_ptds);
    if (std::strcmp(symbol, "cuMemcpyAtoH") == 0 || std::strcmp(symbol, "cuMemcpyAtoH_v2") == 0) {
        return want_ptsz ? reinterpret_cast<void*>(&cuMemcpyAtoH_v2_ptds) : reinterpret_cast<void*>(&cuMemcpyAtoH);
    }
    if (std::strcmp(symbol, "cuMemcpyAtoHAsync_v2_ptsz") == 0) return reinterpret_cast<void*>(&cuMemcpyAtoHAsync_v2_ptsz);
    if (std::strcmp(symbol, "cuMemcpyAtoHAsync") == 0 || std::strcmp(symbol, "cuMemcpyAtoHAsync_v2") == 0) {
        return want_ptsz ? reinterpret_cast<void*>(&cuMemcpyAtoHAsync_v2_ptsz) : reinterpret_cast<void*>(&cuMemcpyAtoHAsync);
    }
    if (std::strcmp(symbol, "cuMemcpyAtoA_v2_ptds") == 0) return reinterpret_cast<void*>(&cuMemcpyAtoA_v2_ptds);
    if (std::strcmp(symbol, "cuMemcpyAtoA") == 0 || std::strcmp(symbol, "cuMemcpyAtoA_v2") == 0) {
        return want_ptsz ? reinterpret_cast<void*>(&cuMemcpyAtoA_v2_ptds) : reinterpret_cast<void*>(&cuMemcpyAtoA);
    }
#if defined(CUDA_VERSION) && CUDA_VERSION >= 11080
    if (std::strcmp(symbol, "cuLaunchKernelEx_ptsz") == 0) return reinterpret_cast<void*>(&cuLaunchKernelEx_ptsz);
    if (std::strcmp(symbol, "cuLaunchKernelEx") == 0) {
        return want_ptsz ? reinterpret_cast<void*>(&cuLaunchKernelEx_ptsz) : reinterpret_cast<void*>(&cuLaunchKernelEx);
    }
#endif
#if defined(CUDA_VERSION) && CUDA_VERSION >= 12000
    if (std::strcmp(symbol, "cuLibraryLoadData") == 0) return reinterpret_cast<void*>(&cuLibraryLoadData);
    if (std::strcmp(symbol, "cuLibraryLoadFromFile") == 0) return reinterpret_cast<void*>(&cuLibraryLoadFromFile);
    if (std::strcmp(symbol, "cuLibraryUnload") == 0) return reinterpret_cast<void*>(&cuLibraryUnload);
    if (std::strcmp(symbol, "cuLibraryGetKernel") == 0) return reinterpret_cast<void*>(&cuLibraryGetKernel);
    if (std::strcmp(symbol, "cuLibraryGetModule") == 0) return reinterpret_cast<void*>(&cuLibraryGetModule);
    if (std::strcmp(symbol, "cuKernelGetFunction") == 0) return reinterpret_cast<void*>(&cuKernelGetFunction);
    if (std::strcmp(symbol, "cuTensorMapEncodeTiled") == 0) return reinterpret_cast<void*>(&cuTensorMapEncodeTiled);
    if (std::strcmp(symbol, "cuTensorMapEncodeIm2col") == 0) return reinterpret_cast<void*>(&cuTensorMapEncodeIm2col);
    if (std::strcmp(symbol, "cuTensorMapReplaceAddress") == 0) return reinterpret_cast<void*>(&cuTensorMapReplaceAddress);
    if (std::strcmp(symbol, "cuGraphInstantiateWithParams_ptsz") == 0) return reinterpret_cast<void*>(&cuGraphInstantiateWithParams_ptsz);
    if (std::strcmp(symbol, "cuGraphInstantiateWithParams") == 0) {
        return want_ptsz ? reinterpret_cast<void*>(&cuGraphInstantiateWithParams_ptsz)
                         : reinterpret_cast<void*>(&cuGraphInstantiateWithParams);
    }
    if (std::strcmp(symbol, "cuGetProcAddress_v2") == 0) return reinterpret_cast<void*>(&cuGetProcAddress_v2);
    if (std::strcmp(symbol, "cuGetProcAddress") == 0) {
        return (cudaVersion >= 12000) ? reinterpret_cast<void*>(&cuGetProcAddress_v2)
                                      : reinterpret_cast<void*>(&cuGetProcAddress);
    }
#else
    if (std::strcmp(symbol, "cuGetProcAddress") == 0) return reinterpret_cast<void*>(&cuGetProcAddress);
#endif
    if (std::strcmp(symbol, "cuGraphAddKernelNode_v2") == 0) return reinterpret_cast<void*>(&cuGraphAddKernelNode_v2);
    if (std::strcmp(symbol, "cuGraphAddKernelNode") == 0) {
        return (cudaVersion >= 12000) ? reinterpret_cast<void*>(&cuGraphAddKernelNode_v2)
                                      : reinterpret_cast<void*>(&cuGraphAddKernelNode);
    }
    if (std::strcmp(symbol, "cuGraphKernelNodeSetParams_v2") == 0) return reinterpret_cast<void*>(&cuGraphKernelNodeSetParams_v2);
    if (std::strcmp(symbol, "cuGraphKernelNodeSetParams") == 0) {
        return (cudaVersion >= 12000) ? reinterpret_cast<void*>(&cuGraphKernelNodeSetParams_v2)
                                      : reinterpret_cast<void*>(&cuGraphKernelNodeSetParams);
    }
    if (std::strcmp(symbol, "cuGraphExecKernelNodeSetParams_v2") == 0) return reinterpret_cast<void*>(&cuGraphExecKernelNodeSetParams_v2);
    if (std::strcmp(symbol, "cuGraphExecKernelNodeSetParams") == 0) {
        return (cudaVersion >= 12000) ? reinterpret_cast<void*>(&cuGraphExecKernelNodeSetParams_v2)
                                      : reinterpret_cast<void*>(&cuGraphExecKernelNodeSetParams);
    }
    if (std::strcmp(symbol, "cuGraphAddMemcpyNode") == 0) return reinterpret_cast<void*>(&cuGraphAddMemcpyNode);
    if (std::strcmp(symbol, "cuGraphMemcpyNodeSetParams") == 0) return reinterpret_cast<void*>(&cuGraphMemcpyNodeSetParams);
    if (std::strcmp(symbol, "cuGraphExecMemcpyNodeSetParams") == 0) return reinterpret_cast<void*>(&cuGraphExecMemcpyNodeSetParams);
    if (std::strcmp(symbol, "cuGraphAddMemsetNode") == 0) return reinterpret_cast<void*>(&cuGraphAddMemsetNode);
    if (std::strcmp(symbol, "cuGraphMemsetNodeSetParams") == 0) return reinterpret_cast<void*>(&cuGraphMemsetNodeSetParams);
    if (std::strcmp(symbol, "cuGraphExecMemsetNodeSetParams") == 0) return reinterpret_cast<void*>(&cuGraphExecMemsetNodeSetParams);
    if (std::strcmp(symbol, "cuGraphAddChildGraphNode") == 0) return reinterpret_cast<void*>(&cuGraphAddChildGraphNode);
    if (std::strcmp(symbol, "cuGraphChildGraphNodeGetGraph") == 0) return reinterpret_cast<void*>(&cuGraphChildGraphNodeGetGraph);
    if (std::strcmp(symbol, "cuGraphExecChildGraphNodeSetParams") == 0) return reinterpret_cast<void*>(&cuGraphExecChildGraphNodeSetParams);
    if (std::strcmp(symbol, "cuGraphClone") == 0) return reinterpret_cast<void*>(&cuGraphClone);
    if (std::strcmp(symbol, "cuGraphNodeFindInClone") == 0) return reinterpret_cast<void*>(&cuGraphNodeFindInClone);
    if (std::strcmp(symbol, "cuGraphGetNodes") == 0) return reinterpret_cast<void*>(&cuGraphGetNodes);
    if (std::strcmp(symbol, "cuGraphGetRootNodes") == 0) return reinterpret_cast<void*>(&cuGraphGetRootNodes);
    if (std::strcmp(symbol, "cuGraphDestroyNode") == 0) return reinterpret_cast<void*>(&cuGraphDestroyNode);
#if defined(CUDA_VERSION) && CUDA_VERSION >= 11070
    if (std::strcmp(symbol, "cuGraphAddBatchMemOpNode") == 0) return reinterpret_cast<void*>(&cuGraphAddBatchMemOpNode);
    if (std::strcmp(symbol, "cuGraphBatchMemOpNodeSetParams") == 0) return reinterpret_cast<void*>(&cuGraphBatchMemOpNodeSetParams);
    if (std::strcmp(symbol, "cuGraphExecBatchMemOpNodeSetParams") == 0) return reinterpret_cast<void*>(&cuGraphExecBatchMemOpNodeSetParams);
#endif
#if defined(CUDA_VERSION) && CUDA_VERSION >= 12000
    if (std::strcmp(symbol, "cuGraphExecUpdate_v2") == 0) return reinterpret_cast<void*>(&cuGraphExecUpdate_v2);
    if (std::strcmp(symbol, "cuGraphExecUpdate") == 0) {
        return (cudaVersion >= 12000) ? reinterpret_cast<void*>(&cuGraphExecUpdate_v2)
                                      : reinterpret_cast<void*>(&cuGraphExecUpdate);
    }
#else
    if (std::strcmp(symbol, "cuGraphExecUpdate") == 0) return reinterpret_cast<void*>(&cuGraphExecUpdate);
#endif
#if defined(CUDA_VERSION) && CUDA_VERSION >= 12020
#if CUDA_VERSION >= 12030
    if (std::strcmp(symbol, "cuGraphAddNode_v2") == 0) return reinterpret_cast<void*>(&cuGraphAddNode_v2);
    if (std::strcmp(symbol, "cuGraphAddNode") == 0) {
        return (cudaVersion >= 12030) ? reinterpret_cast<void*>(&cuGraphAddNode_v2)
                                      : reinterpret_cast<void*>(&cuGraphAddNode);
    }
#else
    if (std::strcmp(symbol, "cuGraphAddNode") == 0) return reinterpret_cast<void*>(&cuGraphAddNode);
#endif
    if (std::strcmp(symbol, "cuGraphNodeSetParams") == 0) return reinterpret_cast<void*>(&cuGraphNodeSetParams);
    if (std::strcmp(symbol, "cuGraphExecNodeSetParams") == 0) return reinterpret_cast<void*>(&cuGraphExecNodeSetParams);
#endif
    if (std::strcmp(symbol, "cuStreamBeginCapture_v2_ptsz") == 0) return reinterpret_cast<void*>(&cuStreamBeginCapture_v2_ptsz);
    if (std::strcmp(symbol, "cuStreamBeginCapture_v2") == 0) return reinterpret_cast<void*>(&cuStreamBeginCapture_v2);
    if (std::strcmp(symbol, "cuStreamBeginCapture_ptsz") == 0) return reinterpret_cast<void*>(&cuStreamBeginCapture_ptsz);
    if (std::strcmp(symbol, "cuStreamBeginCapture") == 0) {
        if (cudaVersion >= 10010) {
            return want_ptsz ? reinterpret_cast<void*>(&cuStreamBeginCapture_v2_ptsz)
                             : reinterpret_cast<void*>(&cuStreamBeginCapture_v2);
        }
        return want_ptsz ? reinterpret_cast<void*>(&cuStreamBeginCapture_ptsz)
                         : reinterpret_cast<void*>(&cuStreamBeginCapture);
    }
#if defined(CUDA_VERSION) && CUDA_VERSION >= 12030
    if (std::strcmp(symbol, "cuStreamBeginCaptureToGraph_ptsz") == 0) return reinterpret_cast<void*>(&cuStreamBeginCaptureToGraph_ptsz);
    if (std::strcmp(symbol, "cuStreamBeginCaptureToGraph") == 0) {
        return want_ptsz ? reinterpret_cast<void*>(&cuStreamBeginCaptureToGraph_ptsz)
                         : reinterpret_cast<void*>(&cuStreamBeginCaptureToGraph);
    }
#endif
    if (std::strcmp(symbol, "cuStreamEndCapture_ptsz") == 0) return reinterpret_cast<void*>(&cuStreamEndCapture_ptsz);
    if (std::strcmp(symbol, "cuStreamEndCapture") == 0) {
        return want_ptsz ? reinterpret_cast<void*>(&cuStreamEndCapture_ptsz) : reinterpret_cast<void*>(&cuStreamEndCapture);
    }
    if (std::strcmp(symbol, "cuGraphInstantiateWithFlags") == 0) return reinterpret_cast<void*>(&cuGraphInstantiateWithFlags);
    if (std::strcmp(symbol, "cuGraphInstantiate_v2") == 0) return reinterpret_cast<void*>(&cuGraphInstantiate_v2);
    if (std::strcmp(symbol, "cuGraphInstantiate") == 0) {
        return (cudaVersion >= 12000) ? reinterpret_cast<void*>(&cuGraphInstantiateWithFlags)
                                      : reinterpret_cast<void*>(&cuGraphInstantiate);
    }
    if (std::strcmp(symbol, "cuGraphLaunch_ptsz") == 0) return reinterpret_cast<void*>(&cuGraphLaunch_ptsz);
    if (std::strcmp(symbol, "cuGraphLaunch") == 0) {
        return want_ptsz ? reinterpret_cast<void*>(&cuGraphLaunch_ptsz) : reinterpret_cast<void*>(&cuGraphLaunch);
    }
    if (std::strcmp(symbol, "cuGraphDestroy") == 0) return reinterpret_cast<void*>(&cuGraphDestroy);
    if (std::strcmp(symbol, "cuGraphExecDestroy") == 0) return reinterpret_cast<void*>(&cuGraphExecDestroy);

    // Stream WriteValue32/64 & BatchMemOp
    if (std::strcmp(symbol, "cuStreamWriteValue32_v2_ptsz") == 0) return reinterpret_cast<void*>(&cuStreamWriteValue32_v2_ptsz);
    if (std::strcmp(symbol, "cuStreamWriteValue32_v2") == 0) return reinterpret_cast<void*>(&cuStreamWriteValue32_v2);
    if (std::strcmp(symbol, "cuStreamWriteValue32_ptsz") == 0) return reinterpret_cast<void*>(&cuStreamWriteValue32_ptsz);
    if (std::strcmp(symbol, "cuStreamWriteValue32") == 0) {
        if (cudaVersion >= 11070) {
            return want_ptsz ? reinterpret_cast<void*>(&cuStreamWriteValue32_v2_ptsz) : reinterpret_cast<void*>(&cuStreamWriteValue32_v2);
        }
        return want_ptsz ? reinterpret_cast<void*>(&cuStreamWriteValue32_ptsz) : reinterpret_cast<void*>(&cuStreamWriteValue32);
    }
    if (std::strcmp(symbol, "cuStreamWriteValue64_v2_ptsz") == 0) return reinterpret_cast<void*>(&cuStreamWriteValue64_v2_ptsz);
    if (std::strcmp(symbol, "cuStreamWriteValue64_v2") == 0) return reinterpret_cast<void*>(&cuStreamWriteValue64_v2);
    if (std::strcmp(symbol, "cuStreamWriteValue64_ptsz") == 0) return reinterpret_cast<void*>(&cuStreamWriteValue64_ptsz);
    if (std::strcmp(symbol, "cuStreamWriteValue64") == 0) {
        if (cudaVersion >= 11070) {
            return want_ptsz ? reinterpret_cast<void*>(&cuStreamWriteValue64_v2_ptsz) : reinterpret_cast<void*>(&cuStreamWriteValue64_v2);
        }
        return want_ptsz ? reinterpret_cast<void*>(&cuStreamWriteValue64_ptsz) : reinterpret_cast<void*>(&cuStreamWriteValue64);
    }
    if (std::strcmp(symbol, "cuStreamBatchMemOp_v2_ptsz") == 0) return reinterpret_cast<void*>(&cuStreamBatchMemOp_v2_ptsz);
    if (std::strcmp(symbol, "cuStreamBatchMemOp_v2") == 0) return reinterpret_cast<void*>(&cuStreamBatchMemOp_v2);
    if (std::strcmp(symbol, "cuStreamBatchMemOp_ptsz") == 0) return reinterpret_cast<void*>(&cuStreamBatchMemOp_ptsz);
    if (std::strcmp(symbol, "cuStreamBatchMemOp") == 0) {
        if (cudaVersion >= 11070) {
            return want_ptsz ? reinterpret_cast<void*>(&cuStreamBatchMemOp_v2_ptsz) : reinterpret_cast<void*>(&cuStreamBatchMemOp_v2);
        }
        return want_ptsz ? reinterpret_cast<void*>(&cuStreamBatchMemOp_ptsz) : reinterpret_cast<void*>(&cuStreamBatchMemOp);
    }

    // Peer / 3DPeer / Memcpy / Memset (legacy, _ptds, _ptsz)
    if (std::strcmp(symbol, "cuMemcpyPeer_ptds") == 0) return reinterpret_cast<void*>(&cuMemcpyPeer_ptds);
    if (std::strcmp(symbol, "cuMemcpyPeer") == 0) {
        return want_ptsz ? reinterpret_cast<void*>(&cuMemcpyPeer_ptds) : reinterpret_cast<void*>(&cuMemcpyPeer);
    }
    if (std::strcmp(symbol, "cuMemcpyPeerAsync_ptsz") == 0) return reinterpret_cast<void*>(&cuMemcpyPeerAsync_ptsz);
    if (std::strcmp(symbol, "cuMemcpyPeerAsync") == 0) {
        return want_ptsz ? reinterpret_cast<void*>(&cuMemcpyPeerAsync_ptsz) : reinterpret_cast<void*>(&cuMemcpyPeerAsync);
    }
    if (std::strcmp(symbol, "cuMemcpy3DPeer_ptds") == 0) return reinterpret_cast<void*>(&cuMemcpy3DPeer_ptds);
    if (std::strcmp(symbol, "cuMemcpy3DPeer") == 0) {
        return want_ptsz ? reinterpret_cast<void*>(&cuMemcpy3DPeer_ptds) : reinterpret_cast<void*>(&cuMemcpy3DPeer);
    }
    if (std::strcmp(symbol, "cuMemcpy3DPeerAsync_ptsz") == 0) return reinterpret_cast<void*>(&cuMemcpy3DPeerAsync_ptsz);
    if (std::strcmp(symbol, "cuMemcpy3DPeerAsync") == 0) {
        return want_ptsz ? reinterpret_cast<void*>(&cuMemcpy3DPeerAsync_ptsz) : reinterpret_cast<void*>(&cuMemcpy3DPeerAsync);
    }
    if (std::strcmp(symbol, "cuMemcpy_ptds") == 0) return reinterpret_cast<void*>(&cuMemcpy_ptds);
    if (std::strcmp(symbol, "cuMemcpy") == 0) {
        return want_ptsz ? reinterpret_cast<void*>(&cuMemcpy_ptds) : reinterpret_cast<void*>(&cuMemcpy);
    }
    if (std::strcmp(symbol, "cuMemcpyAsync_ptsz") == 0) return reinterpret_cast<void*>(&cuMemcpyAsync_ptsz);
    if (std::strcmp(symbol, "cuMemcpyAsync") == 0) {
        return want_ptsz ? reinterpret_cast<void*>(&cuMemcpyAsync_ptsz) : reinterpret_cast<void*>(&cuMemcpyAsync);
    }
    if (std::strcmp(symbol, "cuMemsetD8Async_ptsz") == 0) return reinterpret_cast<void*>(&cuMemsetD8Async_ptsz);
    if (std::strcmp(symbol, "cuMemsetD8Async") == 0) {
        return want_ptsz ? reinterpret_cast<void*>(&cuMemsetD8Async_ptsz) : reinterpret_cast<void*>(&cuMemsetD8Async);
    }
    if (std::strcmp(symbol, "cuMemsetD16Async_ptsz") == 0) return reinterpret_cast<void*>(&cuMemsetD16Async_ptsz);
    if (std::strcmp(symbol, "cuMemsetD16Async") == 0) {
        return want_ptsz ? reinterpret_cast<void*>(&cuMemsetD16Async_ptsz) : reinterpret_cast<void*>(&cuMemsetD16Async);
    }
    if (std::strcmp(symbol, "cuMemsetD32Async_ptsz") == 0) return reinterpret_cast<void*>(&cuMemsetD32Async_ptsz);
    if (std::strcmp(symbol, "cuMemsetD32Async") == 0) {
        return want_ptsz ? reinterpret_cast<void*>(&cuMemsetD32Async_ptsz) : reinterpret_cast<void*>(&cuMemsetD32Async);
    }
    if (std::strcmp(symbol, "cuMemsetD2D8Async_ptsz") == 0) return reinterpret_cast<void*>(&cuMemsetD2D8Async_ptsz);
    if (std::strcmp(symbol, "cuMemsetD2D8Async") == 0) {
        return want_ptsz ? reinterpret_cast<void*>(&cuMemsetD2D8Async_ptsz) : reinterpret_cast<void*>(&cuMemsetD2D8Async);
    }
    if (std::strcmp(symbol, "cuMemsetD2D16Async_ptsz") == 0) return reinterpret_cast<void*>(&cuMemsetD2D16Async_ptsz);
    if (std::strcmp(symbol, "cuMemsetD2D16Async") == 0) {
        return want_ptsz ? reinterpret_cast<void*>(&cuMemsetD2D16Async_ptsz) : reinterpret_cast<void*>(&cuMemsetD2D16Async);
    }
    if (std::strcmp(symbol, "cuMemsetD2D32Async_ptsz") == 0) return reinterpret_cast<void*>(&cuMemsetD2D32Async_ptsz);
    if (std::strcmp(symbol, "cuMemsetD2D32Async") == 0) {
        return want_ptsz ? reinterpret_cast<void*>(&cuMemsetD2D32Async_ptsz) : reinterpret_cast<void*>(&cuMemsetD2D32Async);
    }

#if defined(CUDA_VERSION) && CUDA_VERSION >= 12080
    if (std::strcmp(symbol, "cuMemcpyBatchAsync_ptsz") == 0) return reinterpret_cast<void*>(&cuMemcpyBatchAsync_ptsz);
    if (std::strcmp(symbol, "cuMemcpy3DBatchAsync_ptsz") == 0) return reinterpret_cast<void*>(&cuMemcpy3DBatchAsync_ptsz);
#if CUDA_VERSION >= 13000
    if (std::strcmp(symbol, "cuMemcpyBatchAsync_v2_ptsz") == 0) return reinterpret_cast<void*>(&cuMemcpyBatchAsync_v2_ptsz);
    if (std::strcmp(symbol, "cuMemcpyBatchAsync_v2") == 0) return reinterpret_cast<void*>(&cuMemcpyBatchAsync_v2);
    if (std::strcmp(symbol, "cuMemcpy3DBatchAsync_v2_ptsz") == 0) return reinterpret_cast<void*>(&cuMemcpy3DBatchAsync_v2_ptsz);
    if (std::strcmp(symbol, "cuMemcpy3DBatchAsync_v2") == 0) return reinterpret_cast<void*>(&cuMemcpy3DBatchAsync_v2);
    if (std::strcmp(symbol, "cuMemcpyBatchAsync") == 0) {
        if (cudaVersion >= 13000) {
            return want_ptsz ? reinterpret_cast<void*>(&cuMemcpyBatchAsync_v2_ptsz) : reinterpret_cast<void*>(&cuMemcpyBatchAsync_v2);
        }
        return want_ptsz ? reinterpret_cast<void*>(&cuMemcpyBatchAsync_ptsz) : reinterpret_cast<void*>(&cuMemcpyBatchAsync);
    }
    if (std::strcmp(symbol, "cuMemcpy3DBatchAsync") == 0) {
        if (cudaVersion >= 13000) {
            return want_ptsz ? reinterpret_cast<void*>(&cuMemcpy3DBatchAsync_v2_ptsz) : reinterpret_cast<void*>(&cuMemcpy3DBatchAsync_v2);
        }
        return want_ptsz ? reinterpret_cast<void*>(&cuMemcpy3DBatchAsync_ptsz) : reinterpret_cast<void*>(&cuMemcpy3DBatchAsync);
    }
#else
    if (std::strcmp(symbol, "cuMemcpyBatchAsync") == 0) {
        return want_ptsz ? reinterpret_cast<void*>(&cuMemcpyBatchAsync_ptsz) : reinterpret_cast<void*>(&cuMemcpyBatchAsync);
    }
    if (std::strcmp(symbol, "cuMemcpy3DBatchAsync") == 0) {
        return want_ptsz ? reinterpret_cast<void*>(&cuMemcpy3DBatchAsync_ptsz) : reinterpret_cast<void*>(&cuMemcpy3DBatchAsync);
    }
#endif
#endif

    // H1 fix: ALWAYS intercept cuMemcpy*/cuMemset* regardless of requested cudaVersion
    // (previously cudaVersion < 3020 bypassed interception and returned raw libcuda pointers).
    {
        if (std::strcmp(symbol, "cuMemcpyHtoD_v2_ptds") == 0) return reinterpret_cast<void*>(&cuMemcpyHtoD_v2_ptds);
        if (std::strcmp(symbol, "cuMemcpyHtoD") == 0 || std::strcmp(symbol, "cuMemcpyHtoD_v2") == 0)
            return want_ptsz ? reinterpret_cast<void*>(&cuMemcpyHtoD_v2_ptds) : reinterpret_cast<void*>(&cuMemcpyHtoD);
        if (std::strcmp(symbol, "cuMemcpyHtoDAsync_v2_ptsz") == 0) return reinterpret_cast<void*>(&cuMemcpyHtoDAsync_v2_ptsz);
        if (std::strcmp(symbol, "cuMemcpyHtoDAsync") == 0 || std::strcmp(symbol, "cuMemcpyHtoDAsync_v2") == 0)
            return want_ptsz ? reinterpret_cast<void*>(&cuMemcpyHtoDAsync_v2_ptsz) : reinterpret_cast<void*>(&cuMemcpyHtoDAsync);
        if (std::strcmp(symbol, "cuMemcpyDtoH_v2_ptds") == 0) return reinterpret_cast<void*>(&cuMemcpyDtoH_v2_ptds);
        if (std::strcmp(symbol, "cuMemcpyDtoH") == 0 || std::strcmp(symbol, "cuMemcpyDtoH_v2") == 0)
            return want_ptsz ? reinterpret_cast<void*>(&cuMemcpyDtoH_v2_ptds) : reinterpret_cast<void*>(&cuMemcpyDtoH);
        if (std::strcmp(symbol, "cuMemcpyDtoHAsync_v2_ptsz") == 0) return reinterpret_cast<void*>(&cuMemcpyDtoHAsync_v2_ptsz);
        if (std::strcmp(symbol, "cuMemcpyDtoHAsync") == 0 || std::strcmp(symbol, "cuMemcpyDtoHAsync_v2") == 0)
            return want_ptsz ? reinterpret_cast<void*>(&cuMemcpyDtoHAsync_v2_ptsz) : reinterpret_cast<void*>(&cuMemcpyDtoHAsync);
        if (std::strcmp(symbol, "cuMemcpyDtoD_v2_ptds") == 0) return reinterpret_cast<void*>(&cuMemcpyDtoD_v2_ptds);
        if (std::strcmp(symbol, "cuMemcpyDtoD") == 0 || std::strcmp(symbol, "cuMemcpyDtoD_v2") == 0)
            return want_ptsz ? reinterpret_cast<void*>(&cuMemcpyDtoD_v2_ptds) : reinterpret_cast<void*>(&cuMemcpyDtoD);
        if (std::strcmp(symbol, "cuMemcpyDtoDAsync_v2_ptsz") == 0) return reinterpret_cast<void*>(&cuMemcpyDtoDAsync_v2_ptsz);
        if (std::strcmp(symbol, "cuMemcpyDtoDAsync") == 0 || std::strcmp(symbol, "cuMemcpyDtoDAsync_v2") == 0)
            return want_ptsz ? reinterpret_cast<void*>(&cuMemcpyDtoDAsync_v2_ptsz) : reinterpret_cast<void*>(&cuMemcpyDtoDAsync);
        if (std::strcmp(symbol, "cuMemcpy2D_v2_ptds") == 0) return reinterpret_cast<void*>(&cuMemcpy2D_v2_ptds);
        if (std::strcmp(symbol, "cuMemcpy2D") == 0 || std::strcmp(symbol, "cuMemcpy2D_v2") == 0)
            return want_ptsz ? reinterpret_cast<void*>(&cuMemcpy2D_v2_ptds) : reinterpret_cast<void*>(&cuMemcpy2D);
        if (std::strcmp(symbol, "cuMemcpy2DAsync_v2_ptsz") == 0) return reinterpret_cast<void*>(&cuMemcpy2DAsync_v2_ptsz);
        if (std::strcmp(symbol, "cuMemcpy2DAsync") == 0 || std::strcmp(symbol, "cuMemcpy2DAsync_v2") == 0)
            return want_ptsz ? reinterpret_cast<void*>(&cuMemcpy2DAsync_v2_ptsz) : reinterpret_cast<void*>(&cuMemcpy2DAsync);
        if (std::strcmp(symbol, "cuMemcpy2DUnaligned_v2_ptds") == 0) return reinterpret_cast<void*>(&cuMemcpy2DUnaligned_v2_ptds);
        if (std::strcmp(symbol, "cuMemcpy2DUnaligned") == 0 || std::strcmp(symbol, "cuMemcpy2DUnaligned_v2") == 0)
            return want_ptsz ? reinterpret_cast<void*>(&cuMemcpy2DUnaligned_v2_ptds) : reinterpret_cast<void*>(&cuMemcpy2DUnaligned_v2);
        if (std::strcmp(symbol, "cuMemcpy3D_v2_ptds") == 0) return reinterpret_cast<void*>(&cuMemcpy3D_v2_ptds);
        if (std::strcmp(symbol, "cuMemcpy3D") == 0 || std::strcmp(symbol, "cuMemcpy3D_v2") == 0)
            return want_ptsz ? reinterpret_cast<void*>(&cuMemcpy3D_v2_ptds) : reinterpret_cast<void*>(&cuMemcpy3D);
        if (std::strcmp(symbol, "cuMemcpy3DAsync_v2_ptsz") == 0) return reinterpret_cast<void*>(&cuMemcpy3DAsync_v2_ptsz);
        if (std::strcmp(symbol, "cuMemcpy3DAsync") == 0 || std::strcmp(symbol, "cuMemcpy3DAsync_v2") == 0)
            return want_ptsz ? reinterpret_cast<void*>(&cuMemcpy3DAsync_v2_ptsz) : reinterpret_cast<void*>(&cuMemcpy3DAsync);
        if (std::strcmp(symbol, "cuMemsetD8_v2_ptds") == 0) return reinterpret_cast<void*>(&cuMemsetD8_v2_ptds);
        if (std::strcmp(symbol, "cuMemsetD8") == 0 || std::strcmp(symbol, "cuMemsetD8_v2") == 0)
            return want_ptsz ? reinterpret_cast<void*>(&cuMemsetD8_v2_ptds) : reinterpret_cast<void*>(&cuMemsetD8);
        if (std::strcmp(symbol, "cuMemsetD16_v2_ptds") == 0) return reinterpret_cast<void*>(&cuMemsetD16_v2_ptds);
        if (std::strcmp(symbol, "cuMemsetD16") == 0 || std::strcmp(symbol, "cuMemsetD16_v2") == 0)
            return want_ptsz ? reinterpret_cast<void*>(&cuMemsetD16_v2_ptds) : reinterpret_cast<void*>(&cuMemsetD16);
        if (std::strcmp(symbol, "cuMemsetD32_v2_ptds") == 0) return reinterpret_cast<void*>(&cuMemsetD32_v2_ptds);
        if (std::strcmp(symbol, "cuMemsetD32") == 0 || std::strcmp(symbol, "cuMemsetD32_v2") == 0)
            return want_ptsz ? reinterpret_cast<void*>(&cuMemsetD32_v2_ptds) : reinterpret_cast<void*>(&cuMemsetD32);
        if (std::strcmp(symbol, "cuMemsetD2D8_v2_ptds") == 0) return reinterpret_cast<void*>(&cuMemsetD2D8_v2_ptds);
        if (std::strcmp(symbol, "cuMemsetD2D8") == 0 || std::strcmp(symbol, "cuMemsetD2D8_v2") == 0)
            return want_ptsz ? reinterpret_cast<void*>(&cuMemsetD2D8_v2_ptds) : reinterpret_cast<void*>(&cuMemsetD2D8);
        if (std::strcmp(symbol, "cuMemsetD2D16_v2_ptds") == 0) return reinterpret_cast<void*>(&cuMemsetD2D16_v2_ptds);
        if (std::strcmp(symbol, "cuMemsetD2D16") == 0 || std::strcmp(symbol, "cuMemsetD2D16_v2") == 0)
            return want_ptsz ? reinterpret_cast<void*>(&cuMemsetD2D16_v2_ptds) : reinterpret_cast<void*>(&cuMemsetD2D16);
        if (std::strcmp(symbol, "cuMemsetD2D32_v2_ptds") == 0) return reinterpret_cast<void*>(&cuMemsetD2D32_v2_ptds);
        if (std::strcmp(symbol, "cuMemsetD2D32") == 0 || std::strcmp(symbol, "cuMemsetD2D32_v2") == 0)
            return want_ptsz ? reinterpret_cast<void*>(&cuMemsetD2D32_v2_ptds) : reinterpret_cast<void*>(&cuMemsetD2D32);
    }
    return nullptr;
}

} // namespace
