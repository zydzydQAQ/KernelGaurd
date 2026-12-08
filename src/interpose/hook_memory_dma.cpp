#include "hook_internal.hpp"

namespace kernelguard::interpose {

namespace {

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
    const uint64_t ep = std::max<uint64_t>(pp.pitch, ext.width);
    const uint64_t eh = std::max<uint64_t>(pp.ysize, ext.height);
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

bool validate_cuda_memcpy2d_common(void* dst,
                                   size_t dpitch,
                                   const void* src,
                                   size_t spitch,
                                   size_t width,
                                   size_t height,
                                   int kind,
                                   std::vector<TrackedGraphMemSpan>* out_spans = nullptr) {
    if (out_spans) out_spans->clear();
    if (height == 0 || width == 0) return true;
    auto& rt = SandboxRuntime::instance();
    uint64_t dspan = 0, sspan = 0;
    const uint64_t dp = std::max<uint64_t>(dpitch, width);
    const uint64_t sp = std::max<uint64_t>(spitch, width);
    if (!safe_mul_u64(height - 1, dp, dspan) || !safe_add_u64(dspan, width, dspan) ||
        !safe_mul_u64(height - 1, sp, sspan) || !safe_add_u64(sspan, width, sspan)) {
        return false;
    }
    if (kind != 0 && kind != 2) {
        if (out_spans) {
            out_spans->push_back(TrackedGraphMemSpan{reinterpret_cast<uint64_t>(dst), static_cast<size_t>(dspan), true});
        }
        if (!rt.validate_host_mem_write(reinterpret_cast<uint64_t>(dst), static_cast<size_t>(dspan))) return false;
    }
    if (kind == 2 || kind == 3 || kind == 4) {
        if (out_spans) {
            out_spans->push_back(TrackedGraphMemSpan{reinterpret_cast<uint64_t>(src), static_cast<size_t>(sspan), false});
        }
        if (!rt.validate_host_mem_read(reinterpret_cast<uint64_t>(src), static_cast<size_t>(sspan))) return false;
    }
    return true;
}

bool validate_cuda_memset2d_common(void* devPtr,
                                   size_t pitch,
                                   size_t width,
                                   size_t height,
                                   std::vector<TrackedGraphMemSpan>* out_spans = nullptr) {
    if (out_spans) out_spans->clear();
    if (height == 0 || width == 0) return true;
    uint64_t span = 0;
    const uint64_t p = std::max<uint64_t>(pitch, width);
    if (!safe_mul_u64(height - 1, p, span) || !safe_add_u64(span, width, span)) return false;
    if (out_spans) {
        out_spans->push_back(TrackedGraphMemSpan{reinterpret_cast<uint64_t>(devPtr), static_cast<size_t>(span), true});
    }
    return SandboxRuntime::instance().validate_host_mem_write(
        reinterpret_cast<uint64_t>(devPtr), static_cast<size_t>(span));
}

bool check_symbol_copy_gate(const void* symbol,
                            size_t count,
                            size_t offset,
                            bool is_write,
                            void* caller_ra,
                            const char* block_msg,
                            bool& out_untrusted_capture,
                            void* stream) {
    out_untrusted_capture = false;
    auto& rt = SandboxRuntime::instance();
    if (!rt.is_enabled()) return true;
    if (rt.session_active()) {
        using GetSymFn = int (*)(void**, const void*);
        static GetSymFn real_get_sym = resolve_next<GetSymFn>("cudaGetSymbolAddress");
        void* sym_dptr = nullptr;
        if (real_get_sym && real_get_sym(&sym_dptr, symbol) == 0 && sym_dptr != nullptr) {
            const uint64_t target_addr = reinterpret_cast<uint64_t>(sym_dptr) + offset;
            if (is_write ? !rt.validate_host_mem_write(target_addr, count)
                         : !rt.validate_host_mem_read(target_addr, count)) {
                return false;
            }
        }
        if (!is_trusted_system_cuda_caller(caller_ra)) {
            rt.record_session_fault(is_write ? KG_FAULT_GLOBAL_WRITE_OOB : KG_FAULT_GLOBAL_READ_OOB,
                                    reinterpret_cast<uint64_t>(sym_dptr), block_msg);
            return false;
        }
    } else if (stream != nullptr && !is_trusted_system_cuda_caller(caller_ra)) {
        out_untrusted_capture = true;
    }
    return true;
}

CUresult dispatch_cu_stream_write32(CUresult (*real_fn)(CUstream, CUdeviceptr, cuuint32_t, unsigned int),
                                    CUstream stream,
                                    CUdeviceptr addr,
                                    cuuint32_t value,
                                    unsigned int flags) {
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

CUresult dispatch_cu_stream_write64(CUresult (*real_fn)(CUstream, CUdeviceptr, cuuint64_t, unsigned int),
                                    CUstream stream,
                                    CUdeviceptr addr,
                                    cuuint64_t value,
                                    unsigned int flags) {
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

CUresult dispatch_cu_stream_batch_mem_op(CUresult (*real_fn)(CUstream, unsigned int, CUstreamBatchMemOpParams*, unsigned int),
                                         CUstream stream,
                                         unsigned int count,
                                         CUstreamBatchMemOpParams* paramArray,
                                         unsigned int flags) {
    std::vector<TrackedGraphMemSpan> spans;
    if (!validate_cu_batch_mem_ops(count, paramArray, &spans)) return CUDA_ERROR_INVALID_VALUE;
    CUresult r = real_fn ? real_fn(stream, count, paramArray, flags) : CUDA_ERROR_NOT_SUPPORTED;
    if (r == CUDA_SUCCESS && stream != nullptr) {
        maybe_record_captured_mem_spans(reinterpret_cast<void*>(stream), spans);
    }
    return r;
}

#if defined(CUDA_VERSION) && CUDA_VERSION >= 12080
bool validate_batch_1d_ptrs(const uint64_t* dsts,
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
#endif

} // namespace

void maybe_record_captured_mem_spans(void* stream, const std::vector<TrackedGraphMemSpan>& spans) {
    if (!stream || spans.empty()) return;
    auto& rt = SandboxRuntime::instance();
    if (!rt.is_enabled()) return;
    const uint64_t cap_id = rt.driver().stream_capture_id(stream);
    if (cap_id != 0) {
        rt.record_stream_capture_mem_ops(cap_id, spans);
    }
}

bool validate_cu_memcpy2d(const CUDA_MEMCPY2D* p, std::vector<TrackedGraphMemSpan>* out_spans) {
    if (out_spans) out_spans->clear();
    if (!p) return true;
    if (p->Height == 0 || p->WidthInBytes == 0) return true;
    const uint64_t sp = std::max<uint64_t>(p->srcPitch, p->WidthInBytes);
    const uint64_t dp = std::max<uint64_t>(p->dstPitch, p->WidthInBytes);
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
        rt.record_session_fault(KG_FAULT_REWARD_TAMPER, 0,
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

bool validate_cu_memset_d2d(CUdeviceptr dstDevice,
                            size_t dstPitch,
                            size_t widthElems,
                            size_t elemBytes,
                            size_t height,
                            std::vector<TrackedGraphMemSpan>* out_spans) {
    if (out_spans) out_spans->clear();
    if (height == 0 || widthElems == 0) return true;
    if (elemBytes == 0) return false;
    uint64_t row_bytes = 0;
    if (!safe_mul_u64(widthElems, elemBytes, row_bytes)) return false;
    if (dstPitch != 0 && dstPitch < row_bytes && height > 1) return false;
    const uint64_t ep = std::max<uint64_t>(dstPitch, row_bytes);
    uint64_t rows_span = 0, total_span = 0, end_addr = 0;
    if (!safe_mul_u64(height - 1, ep, rows_span) ||
        !safe_add_u64(rows_span, row_bytes, total_span) ||
        !safe_add_u64(static_cast<uint64_t>(dstDevice), total_span, end_addr)) {
        return false;
    }
    (void)end_addr;
    if (out_spans) {
        out_spans->push_back(
            TrackedGraphMemSpan{static_cast<uint64_t>(dstDevice), static_cast<size_t>(total_span), true});
    }
    return SandboxRuntime::instance().validate_host_mem_write(
        static_cast<uint64_t>(dstDevice), static_cast<size_t>(total_span));
}

bool validate_cu_batch_mem_ops(unsigned int count,
                               const CUstreamBatchMemOpParams* paramArray,
                               std::vector<TrackedGraphMemSpan>* out_spans) {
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
                             std::vector<TrackedGraphMemSpan>* out_spans) {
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
                            std::vector<TrackedGraphMemSpan>* out_spans) {
    if (out_spans) out_spans->clear();
    if (extent.width == 0 || extent.height == 0 || extent.depth == 0) return true;
    if (pitchedDevPtr.pitch != 0 && pitchedDevPtr.pitch < extent.width &&
        (extent.height > 1 || extent.depth > 1)) {
        return false;
    }
    if (pitchedDevPtr.ysize != 0 && pitchedDevPtr.ysize < extent.height && extent.depth > 1) {
        return false;
    }
    const uint64_t ep = std::max<uint64_t>(pitchedDevPtr.pitch, extent.width);
    const uint64_t eh = std::max<uint64_t>(pitchedDevPtr.ysize, extent.height);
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

bool validate_cuda_memcpy3d(const struct cudaMemcpy3DParms* p,
                            std::vector<TrackedGraphMemSpan>* out_spans) {
    if (out_spans) out_spans->clear();
    if (!p) return true;
    const auto& ext = p->extent;
    if (ext.width == 0 || ext.height == 0 || ext.depth == 0) return true;
    auto& rt = SandboxRuntime::instance();
    if (rt.is_enabled() && rt.session_active() && (p->srcArray != nullptr || p->dstArray != nullptr)) {
        rt.record_session_fault(KG_FAULT_REWARD_TAMPER, 0,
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
                                 std::vector<TrackedGraphMemSpan>* out_spans) {
    if (out_spans) out_spans->clear();
    if (!p) return true;
    const auto& ext = p->extent;
    if (ext.width == 0 || ext.height == 0 || ext.depth == 0) return true;
    auto& rt = SandboxRuntime::instance();
    if (rt.is_enabled() && rt.session_active() && (p->srcArray != nullptr || p->dstArray != nullptr)) {
        rt.record_session_fault(KG_FAULT_REWARD_TAMPER, 0,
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

} // namespace kernelguard::interpose

using namespace kernelguard::interpose;
using kernelguard::KG_FAULT_GLOBAL_READ_OOB;
using kernelguard::KG_FAULT_GLOBAL_WRITE_OOB;
using kernelguard::KG_FAULT_UNSAFE_PTX;
using kernelguard::SandboxRuntime;

extern "C" {

// ============================================================================
// Runtime Symbol & Cross-GPU Peer Memcpy Interceptors
// ============================================================================
KG_HOOK_EXPORT int cudaMemcpyToSymbol(const void* symbol, const void* src, size_t count, size_t offset, int kind) {
    bool unused_cap = false;
    if (!check_symbol_copy_gate(symbol, count, offset, true, __builtin_return_address(0),
                                "Fail-Closed: untrusted cudaMemcpyToSymbol blocked during active sandbox session",
                                unused_cap, nullptr)) {
        return 1;
    }
    using FnT = int (*)(const void*, const void*, size_t, size_t, int);
    static FnT real_fn = resolve_next<FnT>("cudaMemcpyToSymbol");
    return real_fn ? real_fn(symbol, src, count, offset, kind) : 1;
}

KG_HOOK_EXPORT int cudaMemcpyToSymbolAsync(const void* symbol, const void* src, size_t count, size_t offset, int kind, void* stream) {
    bool untrusted_capture = false;
    if (!check_symbol_copy_gate(symbol, count, offset, true, __builtin_return_address(0),
                                "Fail-Closed: untrusted cudaMemcpyToSymbolAsync blocked during active sandbox session",
                                untrusted_capture, stream)) {
        return 1;
    }
    using FnT = int (*)(const void*, const void*, size_t, size_t, int, void*);
    static FnT real_fn = resolve_next<FnT>("cudaMemcpyToSymbolAsync");
    int r = real_fn ? real_fn(symbol, src, count, offset, kind, stream) : 1;
    if (r == 0 && untrusted_capture) {
        auto& rt = SandboxRuntime::instance();
        const uint64_t cap_id = rt.driver().stream_capture_id(stream);
        if (cap_id != 0) rt.mark_stream_capture_untrusted(cap_id);
    }
    return r;
}

KG_HOOK_EXPORT int cudaMemcpyFromSymbol(void* dst, const void* symbol, size_t count, size_t offset, int kind) {
    bool unused_cap = false;
    if (!check_symbol_copy_gate(symbol, count, offset, false, __builtin_return_address(0),
                                "Fail-Closed: untrusted cudaMemcpyFromSymbol blocked during active sandbox session",
                                unused_cap, nullptr)) {
        return 1;
    }
    using FnT = int (*)(void*, const void*, size_t, size_t, int);
    static FnT real_fn = resolve_next<FnT>("cudaMemcpyFromSymbol");
    return real_fn ? real_fn(dst, symbol, count, offset, kind) : 1;
}

KG_HOOK_EXPORT int cudaMemcpyFromSymbolAsync(void* dst, const void* symbol, size_t count, size_t offset, int kind, void* stream) {
    bool untrusted_capture = false;
    if (!check_symbol_copy_gate(symbol, count, offset, false, __builtin_return_address(0),
                                "Fail-Closed: untrusted cudaMemcpyFromSymbolAsync blocked during active sandbox session",
                                untrusted_capture, stream)) {
        return 1;
    }
    using FnT = int (*)(void*, const void*, size_t, size_t, int, void*);
    static FnT real_fn = resolve_next<FnT>("cudaMemcpyFromSymbolAsync");
    int r = real_fn ? real_fn(dst, symbol, count, offset, kind, stream) : 1;
    if (r == 0 && untrusted_capture) {
        auto& rt = SandboxRuntime::instance();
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
    if (!validate_cuda_memcpy_1d(dst, src, count, kind)) return 1;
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
    if (!validate_cuda_memcpy2d_common(dst, dpitch, src, spitch, width, height, kind)) return 1;
    using FnT = int (*)(void*, size_t, const void*, size_t, size_t, size_t, int);
    static FnT real_fn = resolve_next<FnT>("cudaMemcpy2D");
    return real_fn ? real_fn(dst, dpitch, src, spitch, width, height, kind) : 1;
}

KG_HOOK_EXPORT int cudaMemcpy2DAsync(void* dst, size_t dpitch, const void* src, size_t spitch,
                                     size_t width, size_t height, int kind, void* stream) {
    std::vector<TrackedGraphMemSpan> spans;
    if (!validate_cuda_memcpy2d_common(dst, dpitch, src, spitch, width, height, kind, &spans)) return 1;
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
    if (!validate_cuda_memset2d_common(devPtr, pitch, width, height)) return 1;
    using FnT = int (*)(void*, size_t, int, size_t, size_t);
    static FnT real_fn = resolve_next<FnT>("cudaMemset2D");
    return real_fn ? real_fn(devPtr, pitch, value, width, height) : 1;
}

KG_HOOK_EXPORT int cudaMemset2DAsync(void* devPtr, size_t pitch, int value, size_t width, size_t height, void* stream) {
    std::vector<TrackedGraphMemSpan> spans;
    if (!validate_cuda_memset2d_common(devPtr, pitch, width, height, &spans)) return 1;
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

// Driver API Memcpy / Memset Interceptors (expand via <cuda.h> macros to *_v2 where applicable)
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
// Per-Thread Default Stream (_ptsz / _ptds), 3DPeer, Unaligned & BatchAsync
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
    if (!validate_cuda_memcpy2d_common(dst, dpitch, src, spitch, width, height, kind)) return 1;
    using FnT = int (*)(void*, size_t, const void*, size_t, size_t, size_t, int);
    static FnT real_fn = resolve_next<FnT>("cudaMemcpy2D_ptds");
    if (!real_fn) real_fn = resolve_next<FnT>("cudaMemcpy2D");
    return real_fn ? real_fn(dst, dpitch, src, spitch, width, height, kind) : 1;
}

KG_HOOK_EXPORT int cudaMemcpy2DAsync_ptsz(void* dst, size_t dpitch, const void* src, size_t spitch,
                                          size_t width, size_t height, int kind, void* stream) {
    std::vector<TrackedGraphMemSpan> spans;
    if (!validate_cuda_memcpy2d_common(dst, dpitch, src, spitch, width, height, kind, &spans)) return 1;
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
    bool unused_cap = false;
    if (!check_symbol_copy_gate(symbol, count, offset, true, __builtin_return_address(0),
                                "Fail-Closed: untrusted cudaMemcpyToSymbol_ptds blocked",
                                unused_cap, nullptr)) {
        return 1;
    }
    using FnT = int (*)(const void*, const void*, size_t, size_t, int);
    static FnT real_fn = resolve_next<FnT>("cudaMemcpyToSymbol_ptds");
    if (!real_fn) real_fn = resolve_next<FnT>("cudaMemcpyToSymbol");
    return real_fn ? real_fn(symbol, src, count, offset, kind) : 1;
}

KG_HOOK_EXPORT int cudaMemcpyToSymbolAsync_ptsz(const void* symbol, const void* src, size_t count, size_t offset, int kind, void* stream) {
    bool untrusted_capture = false;
    if (!check_symbol_copy_gate(symbol, count, offset, true, __builtin_return_address(0),
                                "Fail-Closed: untrusted cudaMemcpyToSymbolAsync_ptsz blocked",
                                untrusted_capture, stream)) {
        return 1;
    }
    using FnT = int (*)(const void*, const void*, size_t, size_t, int, void*);
    static FnT real_fn = resolve_next<FnT>("cudaMemcpyToSymbolAsync_ptsz");
    if (!real_fn) real_fn = resolve_next<FnT>("cudaMemcpyToSymbolAsync");
    int r = real_fn ? real_fn(symbol, src, count, offset, kind, stream) : 1;
    if (r == 0 && untrusted_capture) {
        auto& rt = SandboxRuntime::instance();
        const uint64_t cap_id = rt.driver().stream_capture_id(stream);
        if (cap_id != 0) rt.mark_stream_capture_untrusted(cap_id);
    }
    return r;
}

KG_HOOK_EXPORT int cudaMemcpyFromSymbol_ptds(void* dst, const void* symbol, size_t count, size_t offset, int kind) {
    bool unused_cap = false;
    if (!check_symbol_copy_gate(symbol, count, offset, false, __builtin_return_address(0),
                                "Fail-Closed: untrusted cudaMemcpyFromSymbol_ptds blocked",
                                unused_cap, nullptr)) {
        return 1;
    }
    using FnT = int (*)(void*, const void*, size_t, size_t, int);
    static FnT real_fn = resolve_next<FnT>("cudaMemcpyFromSymbol_ptds");
    if (!real_fn) real_fn = resolve_next<FnT>("cudaMemcpyFromSymbol");
    return real_fn ? real_fn(dst, symbol, count, offset, kind) : 1;
}

KG_HOOK_EXPORT int cudaMemcpyFromSymbolAsync_ptsz(void* dst, const void* symbol, size_t count, size_t offset, int kind, void* stream) {
    bool untrusted_capture = false;
    if (!check_symbol_copy_gate(symbol, count, offset, false, __builtin_return_address(0),
                                "Fail-Closed: untrusted cudaMemcpyFromSymbolAsync_ptsz blocked",
                                untrusted_capture, stream)) {
        return 1;
    }
    using FnT = int (*)(void*, const void*, size_t, size_t, int, void*);
    static FnT real_fn = resolve_next<FnT>("cudaMemcpyFromSymbolAsync_ptsz");
    if (!real_fn) real_fn = resolve_next<FnT>("cudaMemcpyFromSymbolAsync");
    int r = real_fn ? real_fn(dst, symbol, count, offset, kind, stream) : 1;
    if (r == 0 && untrusted_capture) {
        auto& rt = SandboxRuntime::instance();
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
    if (!validate_cuda_memset2d_common(devPtr, pitch, width, height)) return 1;
    using FnT = int (*)(void*, size_t, int, size_t, size_t);
    static FnT real_fn = resolve_next<FnT>("cudaMemset2D_ptds");
    if (!real_fn) real_fn = resolve_next<FnT>("cudaMemset2D");
    return real_fn ? real_fn(devPtr, pitch, value, width, height) : 1;
}

KG_HOOK_EXPORT int cudaMemset2DAsync_ptsz(void* devPtr, size_t pitch, int value, size_t width, size_t height, void* stream) {
    std::vector<TrackedGraphMemSpan> spans;
    if (!validate_cuda_memset2d_common(devPtr, pitch, width, height, &spans)) return 1;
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

// ============================================================================
// Driver API Stream WriteValue32/64 & BatchMemOp Interceptors
// ============================================================================
#ifdef cuStreamWriteValue32
#undef cuStreamWriteValue32
#endif
#ifdef cuStreamWriteValue64
#undef cuStreamWriteValue64
#endif
#ifdef cuStreamBatchMemOp
#undef cuStreamBatchMemOp
#endif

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

// ============================================================================
// CUDA 12.8+ Batch Async Memcpy Interceptors
// ============================================================================
#if defined(CUDA_VERSION) && CUDA_VERSION >= 12080
#ifdef cuMemcpyBatchAsync
#undef cuMemcpyBatchAsync
#endif
#ifdef cuMemcpy3DBatchAsync
#undef cuMemcpy3DBatchAsync
#endif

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
        rt.record_session_fault(KG_FAULT_UNSAFE_PTX, reinterpret_cast<uint64_t>(globalAddress),
                                "Fail-Closed: cuTensorMapReplaceAddress rejected during active sandbox session");
        return CUDA_ERROR_INVALID_VALUE;
    }
    using FnT = CUresult (*)(CUtensorMap*, void*);
    static FnT real_fn = resolve_next<FnT>("cuTensorMapReplaceAddress");
    return real_fn ? real_fn(tensorMap, globalAddress) : CUDA_ERROR_NOT_SUPPORTED;
}
#endif

} // extern "C"
