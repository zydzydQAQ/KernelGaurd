#include "kernelguard/abi.hpp"
#include "kernelguard/driver_hook.hpp"
#include "kernelguard/vmm_arena.hpp"

#include <cuda.h>
#include <dlfcn.h>
#include <driver_types.h>
#include <nvrtc.h>
#include <vector_types.h>

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <unistd.h>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using namespace kernelguard;

namespace {

#define KG_REQUIRE(cond, msg)                                                                   \
    do {                                                                                        \
        if (!(cond)) {                                                                          \
            std::ostringstream _oss;                                                            \
            _oss << "CHECK FAILED at " << __FILE__ << ":" << __LINE__ << " (" << #cond << "): " \
                 << (msg);                                                                      \
            throw std::runtime_error(_oss.str());                                               \
        }                                                                                       \
    } while (0)

template <typename Fn>
Fn resolve_sym(const char* name, bool required = true) {
    void* p = dlsym(RTLD_DEFAULT, name);
    if (required && !p) {
        throw std::runtime_error(std::string("Missing LD_PRELOAD / CUDA symbol: ") + name);
    }
    return reinterpret_cast<Fn>(p);
}

struct SessionFault {
    uint32_t bitmap = 0;
    uint32_t count = 0;
    uint64_t first_addr = 0;
    uint32_t first_pc = 0;
};

struct DeviceArchInfo {
    int major = 8;
    int minor = 0;

    std::string compute_arch() const {
        return "compute_" + std::to_string(major) + std::to_string(minor);
    }
    std::string sm_arch() const {
        return "sm_" + std::to_string(major) + std::to_string(minor);
    }
};

DeviceArchInfo query_device_arch(int device_ordinal = 0) {
    CUdevice dev = 0;
    KG_REQUIRE(cuDeviceGet(&dev, device_ordinal) == CUDA_SUCCESS, "cuDeviceGet failed");
    DeviceArchInfo info{};
    KG_REQUIRE(cuDeviceGetAttribute(&info.major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev) == CUDA_SUCCESS,
               "cuDeviceGetAttribute(MAJOR) failed");
    KG_REQUIRE(cuDeviceGetAttribute(&info.minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev) == CUDA_SUCCESS,
               "cuDeviceGetAttribute(MINOR) failed");
    return info;
}

std::string adapt_ptx_target(std::string ptx, const std::string& target_sm) {
    const std::string needle = ".target sm_80";
    const std::string repl = ".target " + target_sm;
    size_t pos = 0;
    while ((pos = ptx.find(needle, pos)) != std::string::npos) {
        ptx.replace(pos, needle.size(), repl);
        pos += repl.size();
    }
    return ptx;
}

std::string nvrtc_ptx(const std::string& src, const std::string& compute_arch) {
    nvrtcProgram prog{};
    KG_REQUIRE(nvrtcCreateProgram(&prog, src.c_str(), "hook_test.cu", 0, nullptr, nullptr) == NVRTC_SUCCESS,
               "nvrtcCreateProgram failed");
    const std::string arch_opt = "--gpu-architecture=" + compute_arch;
    const char* opts[] = {arch_opt.c_str()};
    nvrtcResult rc = nvrtcCompileProgram(prog, 1, opts);
    if (rc != NVRTC_SUCCESS) {
        size_t log_sz = 0;
        nvrtcGetProgramLogSize(prog, &log_sz);
        std::string log(log_sz, '\0');
        if (log_sz > 0) nvrtcGetProgramLog(prog, &log[0]);
        nvrtcDestroyProgram(&prog);
        throw std::runtime_error("NVRTC compile failed:\n" + log);
    }
    size_t sz = 0;
    nvrtcGetPTXSize(prog, &sz);
    std::string ptx(sz, '\0');
    nvrtcGetPTX(prog, &ptx[0]);
    nvrtcDestroyProgram(&prog);
    while (!ptx.empty() && ptx.back() == '\0') ptx.pop_back();
    return ptx;
}

std::vector<uint8_t> wrap_ptx_as_fatbin(const std::string& ptx) {
    const uint32_t text_len = static_cast<uint32_t>(ptx.size() + 1);
    const uint32_t padded_payload = (text_len + 7u) & ~7u;
    const uint32_t part_hdr_sz = 64u;
    const uint64_t total_payload = part_hdr_sz + padded_payload;

    std::vector<uint8_t> buf(16u + total_payload, 0);
    auto w16 = [&](size_t off, uint16_t v) { std::memcpy(&buf[off], &v, 2); };
    auto w32 = [&](size_t off, uint32_t v) { std::memcpy(&buf[off], &v, 4); };
    auto w64 = [&](size_t off, uint64_t v) { std::memcpy(&buf[off], &v, 8); };

    w32(0, 0xBA55ED50u);
    w16(4, 1);
    w16(6, 16);
    w64(8, total_payload);
    w16(16 + 0, 1); // kind == PTX
    w32(16 + 4, part_hdr_sz);
    w64(16 + 8, padded_payload);
    std::memcpy(&buf[16 + part_hdr_sz], ptx.c_str(), text_len);
    return buf;
}

// Single startup-resolved control & interposition API table (replaces 112 repeated raw dlsym calls).
struct HookControlApi {
    // KernelGuard LD_PRELOAD control interface (include/kernelguard/driver_hook.hpp)
    void (*set_active_ctx)(uint64_t) = nullptr;
    uint64_t (*get_active_ctx)() = nullptr;
    void (*set_enabled)(int) = nullptr;
    int (*is_enabled)() = nullptr;
    int (*is_session_active)() = nullptr;
    void (*set_sace_enabled)(int) = nullptr;
    void (*set_allow_vprintf)(int) = nullptr;
    void (*set_allow_verified_cubin)(int) = nullptr;
    void (*set_allow_verified_cubin_token)(int, uint64_t) = nullptr;
    uint64_t (*get_rewritten_module_count)() = nullptr;
    uint64_t (*get_intercepted_launch_count)() = nullptr;
    void (*get_dispatch_stats)(uint64_t*, uint64_t*, uint64_t*, uint64_t*) = nullptr;
    void (*reset_dispatch_stats)() = nullptr;
    void (*set_vmm_alloc_mode)(int) = nullptr;
    void (*set_slab_alloc_mode)(int, size_t) = nullptr;
    void (*set_capture_fatbins)(int) = nullptr;
    void* (*vmm_malloc)(size_t, int, void*) = nullptr;
    void (*vmm_free)(void*, size_t, int, void*) = nullptr;
    void (*begin_session)(uint64_t, int, int) = nullptr;
    uint64_t (*begin_session_token)(uint64_t, int, int) = nullptr;
    uint32_t (*end_session)(uint32_t*, uint64_t*, uint32_t*) = nullptr;
    uint32_t (*end_session_token)(uint64_t, uint32_t*, uint64_t*, uint32_t*) = nullptr;
    uint64_t (*register_region)(uint64_t, size_t, uint32_t, const char*, int) = nullptr;
    uint64_t (*register_region_token)(uint64_t, size_t, uint32_t, const char*, int, uint64_t) = nullptr;
    uint64_t (*alloc_ref_copy)(uint64_t, size_t, const char*) = nullptr;
    int (*is_dedicated_vmm_ptr)(uint64_t) = nullptr;
    void (*clear_regions)() = nullptr;
    uint64_t (*upload_triton_ctx)(const void*, uint64_t) = nullptr;
    uint64_t (*upload_triton_ctx_token)(const void*, uint64_t, uint64_t) = nullptr;
    size_t (*get_session_regions)(uint64_t*, uint64_t*, uint32_t*, uint32_t*, uint32_t*, size_t) = nullptr;
    int (*is_circuit_broken)() = nullptr;
    void (*get_pinned_graph_slot_counts)(size_t*, size_t*) = nullptr;
    size_t (*get_max_audit_window)() = nullptr;
    void (*enable_kernel_timing)(int) = nullptr;
    void (*reset_kernel_timing)() = nullptr;
    double (*get_kernel_time_ms)(uint32_t*) = nullptr;

    // Optional VMM async free drain diagnostics
    size_t (*drain_vmm_async_frees)(int) = nullptr;
    size_t (*vmm_pending_free_count)() = nullptr;

    // Interposed CUDA Runtime / Driver symbols resolved via RTLD_DEFAULT
    void** (*reg_fatbin)(void*) = nullptr;
    void (*reg_fatbin_end)(void**) = nullptr;
    void (*unreg_fatbin)(void**) = nullptr;
    void (*reg_func)(void**, const char*, char*, const char*, int, void*, void*, void*, void*, int*) = nullptr;
    int (*cuda_launch)(const void*, dim3, dim3, void**, size_t, void*) = nullptr;
    void* cu_launch_sym = nullptr;
    int (*cuda_memset_3d)(struct cudaPitchedPtr, int, struct cudaExtent) = nullptr;
    int (*cuda_ipc_open_mem_handle)(void**, char[64], unsigned int) = nullptr;
    int (*cuda_memcpy_to_array_async)(void*, size_t, size_t, const void*, size_t, int, void*) = nullptr;
    CUresult (*cu_memset_d8_ptsz)(CUdeviceptr, unsigned char, size_t, CUstream) = nullptr;
    int (*cuda_memset_ptsz)(void*, int, size_t, void*) = nullptr;

    // CUDART Graph APIs
    int (*rt_graph_create)(void**, unsigned int) = nullptr;
    int (*rt_graph_destroy)(void*) = nullptr;
    int (*rt_graph_exec_destroy)(void*) = nullptr;
    int (*rt_graph_instantiate)(void**, void*, unsigned long long) = nullptr;
    int (*rt_graph_launch)(void*, void*) = nullptr;
    int (*rt_graph_exec_update)(void*, void*, void*) = nullptr;
    int (*rt_graph_clone)(void**, void*) = nullptr;
    int (*rt_graph_add_child)(void**, void*, void* const*, size_t, void*) = nullptr;
    int (*rt_graph_add_memcpy1d)(void**, void*, void* const*, size_t, void*, const void*, size_t, int) = nullptr;
    int (*rt_graph_add_memset)(void**, void*, void* const*, size_t, const struct cudaMemsetParams*) = nullptr;
    int (*rt_graph_get_roots)(void*, void**, size_t*) = nullptr;
    int (*rt_graph_child_get)(void*, void**) = nullptr;
    int (*rt_graph_destroy_node)(void*) = nullptr;
    int (*rt_graph_memset_set)(void*, const struct cudaMemsetParams*) = nullptr;
    int (*rt_graph_find_in_clone)(void**, void*, void*) = nullptr;
    int (*rt_graph_add_empty)(void**, void*, void* const*, size_t) = nullptr;
    int (*rt_get_driver_ep)(const char*, void**, unsigned long long, int*) = nullptr;

#if defined(CUDA_VERSION) && CUDA_VERSION >= 13000
    int (*rt_graph_get_edges)(void*, void**, void**, void*, size_t*) = nullptr;
#else
    int (*rt_graph_get_edges)(void*, void**, void**, size_t*) = nullptr;
#endif

#if defined(CUDA_VERSION) && CUDA_VERSION >= 12020
#if CUDA_VERSION >= 13000
    int (*rt_graph_add_node)(void**, void*, void* const*, const void*, size_t, struct cudaGraphNodeParams*) = nullptr;
#else
    int (*rt_graph_add_node)(void**, void*, void* const*, size_t, struct cudaGraphNodeParams*) = nullptr;
#endif
    int (*rt_graph_node_set_params)(void*, struct cudaGraphNodeParams*) = nullptr;
    int (*rt_graph_exec_node_set_params)(void*, void*, struct cudaGraphNodeParams*) = nullptr;
#endif

#if defined(CUDA_VERSION) && CUDA_VERSION >= 12030 && CUDA_VERSION < 13000
    int (*rt_graph_add_node_v2)(void**, void*, void* const*, const void*, size_t, struct cudaGraphNodeParams*) = nullptr;
#endif
#if defined(CUDA_VERSION) && CUDA_VERSION >= 12030
    void* cu_graph_add_node_v2_sym = nullptr;
#endif

    static HookControlApi load() {
        HookControlApi a{};
        a.set_active_ctx = resolve_sym<decltype(a.set_active_ctx)>("kg_hook_set_active_ctx", false);
        a.get_rewritten_module_count = resolve_sym<decltype(a.get_rewritten_module_count)>("kg_hook_get_rewritten_module_count", false);
        a.get_intercepted_launch_count = resolve_sym<decltype(a.get_intercepted_launch_count)>("kg_hook_get_intercepted_launch_count", false);
        KG_REQUIRE(a.set_active_ctx && a.get_rewritten_module_count && a.get_intercepted_launch_count,
                   "libkernelguard_hook.so not loaded via LD_PRELOAD!");

        // Ensure libcudart is globally loaded so unhooked cudart symbols (e.g. cudaGraphGetEdges) resolve,
        // while LD_PRELOAD symbols from libkernelguard_hook.so remain first in RTLD_DEFAULT lookup order.
        void* h_cudart = dlopen("libcudart.so", RTLD_LAZY | RTLD_GLOBAL);
        if (!h_cudart) h_cudart = dlopen("libcudart.so.13", RTLD_LAZY | RTLD_GLOBAL);
        if (!h_cudart) h_cudart = dlopen("libcudart.so.12", RTLD_LAZY | RTLD_GLOBAL);
        KG_REQUIRE(h_cudart != nullptr, "Failed to dlopen libcudart.so for live cudart hook verification!");

        a.get_active_ctx = resolve_sym<decltype(a.get_active_ctx)>("kg_hook_get_active_ctx");
        a.set_enabled = resolve_sym<decltype(a.set_enabled)>("kg_hook_set_enabled");
        a.is_enabled = resolve_sym<decltype(a.is_enabled)>("kg_hook_is_enabled");
        a.is_session_active = resolve_sym<decltype(a.is_session_active)>("kg_hook_is_session_active");
        a.set_sace_enabled = resolve_sym<decltype(a.set_sace_enabled)>("kg_hook_set_sace_enabled");
        a.set_allow_vprintf = resolve_sym<decltype(a.set_allow_vprintf)>("kg_hook_set_allow_vprintf");
        a.set_allow_verified_cubin = resolve_sym<decltype(a.set_allow_verified_cubin)>("kg_hook_set_allow_verified_cubin");
        a.set_allow_verified_cubin_token = resolve_sym<decltype(a.set_allow_verified_cubin_token)>("kg_hook_set_allow_verified_cubin_token");
        a.get_dispatch_stats = resolve_sym<decltype(a.get_dispatch_stats)>("kg_hook_get_dispatch_stats");
        a.reset_dispatch_stats = resolve_sym<decltype(a.reset_dispatch_stats)>("kg_hook_reset_dispatch_stats");
        a.set_vmm_alloc_mode = resolve_sym<decltype(a.set_vmm_alloc_mode)>("kg_hook_set_vmm_alloc_mode");
        a.set_slab_alloc_mode = resolve_sym<decltype(a.set_slab_alloc_mode)>("kg_hook_set_slab_alloc_mode");
        a.set_capture_fatbins = resolve_sym<decltype(a.set_capture_fatbins)>("kg_hook_set_capture_fatbins");
        a.vmm_malloc = resolve_sym<decltype(a.vmm_malloc)>("kg_vmm_pluggable_malloc");
        a.vmm_free = resolve_sym<decltype(a.vmm_free)>("kg_vmm_pluggable_free");
        a.begin_session = resolve_sym<decltype(a.begin_session)>("kg_hook_begin_session");
        a.begin_session_token = resolve_sym<decltype(a.begin_session_token)>("kg_hook_begin_session_token");
        a.end_session = resolve_sym<decltype(a.end_session)>("kg_hook_end_session");
        a.end_session_token = resolve_sym<decltype(a.end_session_token)>("kg_hook_end_session_token");
        a.register_region = resolve_sym<decltype(a.register_region)>("kg_hook_register_region");
        a.register_region_token = resolve_sym<decltype(a.register_region_token)>("kg_hook_register_region_token");
        a.alloc_ref_copy = resolve_sym<decltype(a.alloc_ref_copy)>("kg_hook_alloc_ref_copy");
        a.is_dedicated_vmm_ptr = resolve_sym<decltype(a.is_dedicated_vmm_ptr)>("kg_hook_is_dedicated_vmm_ptr");
        a.clear_regions = resolve_sym<decltype(a.clear_regions)>("kg_hook_clear_regions");
        a.upload_triton_ctx = resolve_sym<decltype(a.upload_triton_ctx)>("kg_hook_upload_triton_ctx");
        a.upload_triton_ctx_token = resolve_sym<decltype(a.upload_triton_ctx_token)>("kg_hook_upload_triton_ctx_token");
        a.get_session_regions = resolve_sym<decltype(a.get_session_regions)>("kg_hook_get_session_regions");
        a.is_circuit_broken = resolve_sym<decltype(a.is_circuit_broken)>("kg_hook_is_circuit_broken");
        a.get_pinned_graph_slot_counts = resolve_sym<decltype(a.get_pinned_graph_slot_counts)>("kg_hook_get_pinned_graph_slot_counts");
        a.get_max_audit_window = resolve_sym<decltype(a.get_max_audit_window)>("kg_hook_get_max_audit_window");
        a.enable_kernel_timing = resolve_sym<decltype(a.enable_kernel_timing)>("kg_hook_enable_kernel_timing");
        a.reset_kernel_timing = resolve_sym<decltype(a.reset_kernel_timing)>("kg_hook_reset_kernel_timing");
        a.get_kernel_time_ms = resolve_sym<decltype(a.get_kernel_time_ms)>("kg_hook_get_kernel_time_ms");

        a.drain_vmm_async_frees = resolve_sym<decltype(a.drain_vmm_async_frees)>("kg_hook_drain_vmm_async_frees", false);
        a.vmm_pending_free_count = resolve_sym<decltype(a.vmm_pending_free_count)>("kg_hook_vmm_pending_free_count", false);

        a.reg_fatbin = resolve_sym<decltype(a.reg_fatbin)>("__cudaRegisterFatBinary");
        a.reg_fatbin_end = resolve_sym<decltype(a.reg_fatbin_end)>("__cudaRegisterFatBinaryEnd", false);
        a.unreg_fatbin = resolve_sym<decltype(a.unreg_fatbin)>("__cudaUnregisterFatBinary");
        a.reg_func = resolve_sym<decltype(a.reg_func)>("__cudaRegisterFunction");
        a.cuda_launch = resolve_sym<decltype(a.cuda_launch)>("cudaLaunchKernel");
        a.cu_launch_sym = resolve_sym<void*>("cuLaunchKernel");
        a.cuda_memset_3d = resolve_sym<decltype(a.cuda_memset_3d)>("cudaMemset3D");
        a.cuda_ipc_open_mem_handle = resolve_sym<decltype(a.cuda_ipc_open_mem_handle)>("cudaIpcOpenMemHandle", false);
        a.cuda_memcpy_to_array_async = resolve_sym<decltype(a.cuda_memcpy_to_array_async)>("cudaMemcpyToArrayAsync", false);
        a.cu_memset_d8_ptsz = resolve_sym<decltype(a.cu_memset_d8_ptsz)>("cuMemsetD8Async_ptsz");
        a.cuda_memset_ptsz = resolve_sym<decltype(a.cuda_memset_ptsz)>("cudaMemsetAsync_ptsz");

        a.rt_graph_create = resolve_sym<decltype(a.rt_graph_create)>("cudaGraphCreate");
        a.rt_graph_destroy = resolve_sym<decltype(a.rt_graph_destroy)>("cudaGraphDestroy");
        a.rt_graph_exec_destroy = resolve_sym<decltype(a.rt_graph_exec_destroy)>("cudaGraphExecDestroy");
        a.rt_graph_instantiate = resolve_sym<decltype(a.rt_graph_instantiate)>("cudaGraphInstantiate");
        a.rt_graph_launch = resolve_sym<decltype(a.rt_graph_launch)>("cudaGraphLaunch");
        a.rt_graph_exec_update = resolve_sym<decltype(a.rt_graph_exec_update)>("cudaGraphExecUpdate");
        a.rt_graph_clone = resolve_sym<decltype(a.rt_graph_clone)>("cudaGraphClone");
        a.rt_graph_add_child = resolve_sym<decltype(a.rt_graph_add_child)>("cudaGraphAddChildGraphNode");
        a.rt_graph_add_memcpy1d = resolve_sym<decltype(a.rt_graph_add_memcpy1d)>("cudaGraphAddMemcpyNode1D");
        a.rt_graph_add_memset = resolve_sym<decltype(a.rt_graph_add_memset)>("cudaGraphAddMemsetNode");
        a.rt_graph_get_roots = resolve_sym<decltype(a.rt_graph_get_roots)>("cudaGraphGetRootNodes");
        a.rt_graph_child_get = resolve_sym<decltype(a.rt_graph_child_get)>("cudaGraphChildGraphNodeGetGraph");
        a.rt_graph_destroy_node = resolve_sym<decltype(a.rt_graph_destroy_node)>("cudaGraphDestroyNode");
        a.rt_graph_memset_set = resolve_sym<decltype(a.rt_graph_memset_set)>("cudaGraphMemsetNodeSetParams");
        a.rt_graph_find_in_clone = resolve_sym<decltype(a.rt_graph_find_in_clone)>("cudaGraphNodeFindInClone");
        a.rt_graph_add_empty = resolve_sym<decltype(a.rt_graph_add_empty)>("cudaGraphAddEmptyNode");
        a.rt_get_driver_ep = resolve_sym<decltype(a.rt_get_driver_ep)>("cudaGetDriverEntryPoint");
        a.rt_graph_get_edges = resolve_sym<decltype(a.rt_graph_get_edges)>("cudaGraphGetEdges");

#if defined(CUDA_VERSION) && CUDA_VERSION >= 12020
        a.rt_graph_add_node = resolve_sym<decltype(a.rt_graph_add_node)>("cudaGraphAddNode");
        a.rt_graph_node_set_params = resolve_sym<decltype(a.rt_graph_node_set_params)>("cudaGraphNodeSetParams");
        a.rt_graph_exec_node_set_params = resolve_sym<decltype(a.rt_graph_exec_node_set_params)>("cudaGraphExecNodeSetParams");
#endif
#if defined(CUDA_VERSION) && CUDA_VERSION >= 12030 && CUDA_VERSION < 13000
        a.rt_graph_add_node_v2 = resolve_sym<decltype(a.rt_graph_add_node_v2)>("cudaGraphAddNode_v2");
#endif
#if defined(CUDA_VERSION) && CUDA_VERSION >= 12030
        a.cu_graph_add_node_v2_sym = resolve_sym<void*>("cuGraphAddNode_v2");
#endif
        return a;
    }

    SessionFault end_sess() const {
        SessionFault f{};
        f.bitmap = end_session(&f.count, &f.first_addr, &f.first_pc);
        return f;
    }

    SessionFault end_sess_tok(uint64_t tok) const {
        SessionFault f{};
        f.bitmap = end_session_token(tok, &f.count, &f.first_addr, &f.first_pc);
        return f;
    }

    int call_get_edges(void* g, void** from, void** to, size_t* num) const {
#if defined(CUDA_VERSION) && CUDA_VERSION >= 13000
        return rt_graph_get_edges(g, from, to, nullptr, num);
#else
        return rt_graph_get_edges(g, from, to, num);
#endif
    }

#if defined(CUDA_VERSION) && CUDA_VERSION >= 12020
    int call_add_node(void** out_n, void* g, struct cudaGraphNodeParams* p) const {
#if CUDA_VERSION >= 13000
        return rt_graph_add_node(out_n, g, nullptr, nullptr, 0, p);
#else
        return rt_graph_add_node(out_n, g, nullptr, 0, p);
#endif
    }
#endif
};

struct HookTestEnv {
    const HookControlApi& api;
    DeviceArchInfo arch;

    std::string compile(const std::string& src) const {
        return nvrtc_ptx(src, arch.compute_arch());
    }

    std::string adapt_ptx(const std::string& ptx) const {
        return adapt_ptx_target(ptx, arch.sm_arch());
    }
};

struct ScopedFatbinKernel {
    const HookControlApi& api;
    std::vector<uint8_t> fb_raw;
    std::vector<char> dev_name;
    struct FatBinWrapper {
        uint32_t magic;
        uint32_t version;
        const void* data;
        void* filename_or_fatbins;
    } wrapper{};
    int host_stub = 0;
    void** fb_handle = nullptr;

    ScopedFatbinKernel(const HookControlApi& a, const std::string& ptx, const std::string& kernel_name, int stub_id)
        : api(a),
          fb_raw(wrap_ptx_as_fatbin(ptx)),
          dev_name(kernel_name.begin(), kernel_name.end()),
          host_stub(stub_id) {
        dev_name.push_back('\0');
        wrapper = FatBinWrapper{0x466243B1u, 1u, fb_raw.data(), nullptr};
        api.set_capture_fatbins(1);
        fb_handle = api.reg_fatbin(&wrapper);
        // Keep dev_name alive for the entire fatbin registration lifetime:
        // cudart stores raw deviceFun/deviceName pointers without copying them.
        api.reg_func(fb_handle, reinterpret_cast<const char*>(&host_stub), dev_name.data(),
                     dev_name.data(), -1, nullptr, nullptr, nullptr, nullptr, nullptr);
        // Complete the CUDA 10.1+ fatbin registration sequence so libcudart finalizes
        // its internal registration table before a later __cudaUnregisterFatBinary().
        if (api.reg_fatbin_end) api.reg_fatbin_end(fb_handle);
        api.set_capture_fatbins(0);
    }

    ~ScopedFatbinKernel() noexcept {
        if (fb_handle) api.unreg_fatbin(fb_handle);
    }

    ScopedFatbinKernel(const ScopedFatbinKernel&) = delete;
    ScopedFatbinKernel& operator=(const ScopedFatbinKernel&) = delete;

    const void* host_func() const { return &host_stub; }
};

void check_ctx_alive(const char* part_name) {
    KG_REQUIRE(cuCtxSynchronize() == CUDA_SUCCESS, std::string("CUDA Context DIED after ") + part_name);
}

void assert_zero_graph_slot_leaks(const HookControlApi& api, const char* tag) {
    size_t pin_c = 999, pin_r = 999;
    api.get_pinned_graph_slot_counts(&pin_c, &pin_r);
    KG_REQUIRE(pin_c == 0 && pin_r == 0,
               std::string(tag) + ": Graph slots leaked! ctx=" + std::to_string(pin_c) +
                   " reg=" + std::to_string(pin_r));
}

// -------------------------------------------------------------------------
// Part 1: Transparent CUDA Driver API Interception (cuModuleLoadData + cuLaunchKernel)
// -------------------------------------------------------------------------
void part_01_driver_launch_hook(const HookTestEnv& env) {
    VmmArena arena(0, true);
    arena.init();
    arena.prewarm_pool(8);

    const std::string src = R"(
extern "C" __global__ void transparent_oob(float* out, int N, int stride) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    out[(long long)idx * stride] = 123.0f;
}
)";
    std::string raw_ptx = env.compile(src);

    CUmodule mod = nullptr;
    CUfunction fn = nullptr;
    KG_REQUIRE(cuModuleLoadData(&mod, raw_ptx.c_str()) == CUDA_SUCCESS, "cuModuleLoadData failed");
    KG_REQUIRE(cuModuleGetFunction(&fn, mod, "transparent_oob") == CUDA_SUCCESS, "cuModuleGetFunction failed");

    auto out = arena.allocate(4096, KG_PERM_RW, "out");
    KernelGuardCtx hctx{};
    arena.build_ctx(hctx, 50000000ULL, 0, KG_DEFAULT_STRIDE_MASK, {});
    uint64_t dctx = arena.acquire_device_ctx_slot();
    arena.upload_ctx(dctx, hctx);

    env.api.set_active_ctx(dctx);
    uint64_t po = out.data_ptr;
    int n = 1024, stride = 1048576; // 4 MiB stride -> hits unmapped VMM guard page
    void* orig_params[] = {&po, &n, &stride};
    KG_REQUIRE(cuLaunchKernel(fn, 2, 1, 1, 128, 1, 1, 0, nullptr, orig_params, nullptr) == CUDA_SUCCESS,
               "cuLaunchKernel failed");
    env.api.set_active_ctx(0);
    check_ctx_alive("Part 1");

    KernelGuardCtx res{};
    arena.download_ctx_header(dctx, res);
    KG_REQUIRE((res.fault_bitmap & KG_FAULT_GLOBAL_WRITE_OOB) != 0,
               "Transparent LD_PRELOAD hook did not catch OOB write!");

    std::cout << "[Part 1: Driver cuLaunchKernel Hook] PASS! rewritten_mods="
              << env.api.get_rewritten_module_count()
              << " intercepted_launches=" << env.api.get_intercepted_launch_count()
              << " fault_bitmap=0x" << std::hex << res.fault_bitmap << std::dec << std::endl;

    cuModuleUnload(mod);
    arena.free_all_allocations();
}

// -------------------------------------------------------------------------
// Part 2: Transparent CUDA Runtime Session (cudart fatbin + Dual-Entry SACE + Misaligned Fallback)
// -------------------------------------------------------------------------
void part_02_cudart_fatbin_dual_entry(const HookTestEnv& env) {
    const std::string vec4_src = R"(
extern "C" __global__ void vec4_copy(const float4* __restrict__ in, float4* __restrict__ out, int nVec) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < nVec) {
        out[idx] = in[idx];
    }
}
)";
    ScopedFatbinKernel kern(env.api, env.compile(vec4_src), "vec4_copy", 7);

    env.api.set_vmm_alloc_mode(1);
    void* d_in = env.api.vmm_malloc(4096, 0, nullptr);
    void* d_out = env.api.vmm_malloc(4096, 0, nullptr);
    std::vector<float> h_in(256, 5.5f), h_out(256, 0.0f);
    cuMemcpyHtoD(reinterpret_cast<CUdeviceptr>(d_in), h_in.data(), h_in.size() * sizeof(float));

    // 2a: Aligned 16B launch -> executes SACE fast entry cleanly
    env.api.begin_session(50000000ULL, 0, 1);
    void* p_in = d_in;
    void* p_out = d_out;
    int n_vec = 64;
    void* args_ok[] = {&p_in, &p_out, &n_vec};
    KG_REQUIRE(env.api.cuda_launch(kern.host_func(), dim3{1, 1, 1}, dim3{64, 1, 1}, args_ok, 0, nullptr) == 0,
               "aligned cudaLaunchKernel failed");
    SessionFault f_ok = env.api.end_sess();
    KG_REQUIRE(f_ok.bitmap == KG_FAULT_NONE, "unexpected fault on aligned vec4_copy launch");
    cuMemcpyDtoH(h_out.data(), reinterpret_cast<CUdeviceptr>(d_out), h_out.size() * sizeof(float));
    KG_REQUIRE(std::fabs(h_out[0] - 5.5f) <= 1e-4f && std::fabs(h_out[255] - 5.5f) <= 1e-4f,
               "aligned vec4_copy output mismatch");

    // 2b: Misaligned (+4B) float4 pointer -> checked fallback catches without killing context
    env.api.begin_session(50000000ULL, 0, 1);
    void* p_mis = reinterpret_cast<void*>(reinterpret_cast<uintptr_t>(d_in) + 4);
    void* args_mis[] = {&p_mis, &p_out, &n_vec};
    KG_REQUIRE(env.api.cuda_launch(kern.host_func(), dim3{1, 1, 1}, dim3{64, 1, 1}, args_mis, 0, nullptr) == 0,
               "misaligned cudaLaunchKernel failed");
    SessionFault f_mis = env.api.end_sess();
    check_ctx_alive("Part 2 misaligned float4");
    KG_REQUIRE((f_mis.bitmap & KG_FAULT_GLOBAL_READ_OOB) != 0,
               "misaligned float4 read was NOT caught by checked fallback!");

    env.api.vmm_free(d_in, 4096, 0, nullptr);
    env.api.vmm_free(d_out, 4096, 0, nullptr);
    env.api.set_vmm_alloc_mode(0);

    std::cout << "[Part 2: Cudart Fatbin + Dual-Entry SACE + Misaligned Fallback] PASS! fault_bitmap=0x"
              << std::hex << f_mis.bitmap << std::dec << " fault_count=" << f_mis.count
              << " Context ALIVE!" << std::endl;
}

// -------------------------------------------------------------------------
// Part 3: cuGetProcAddress Interposition + Driver DtoH Ref Anti-Peek + HW PROT_NONE Ref Copy
// -------------------------------------------------------------------------
void part_03_proc_address_and_ref_antipeek(const HookTestEnv& env) {
    void* resolved_pfn = nullptr;
    CUdriverProcAddressQueryResult status{};
    CUresult gr = cuGetProcAddress("cuLaunchKernel", &resolved_pfn, 12000, CU_GET_PROC_ADDRESS_DEFAULT, &status);
    KG_REQUIRE(gr == CUDA_SUCCESS && resolved_pfn == env.api.cu_launch_sym,
               "cuGetProcAddress('cuLaunchKernel') did NOT return interposed KernelGuard hook!");

    CUdeviceptr src_dev = 0;
    KG_REQUIRE(cuMemAlloc(&src_dev, 4096) == CUDA_SUCCESS, "cuMemAlloc failed");
    std::vector<float> secret(1024, 9.876f);
    cuMemcpyHtoD(src_dev, secret.data(), 4096);

    env.api.begin_session(50000000ULL, 0, 1);
    uint64_t hw_ref_ptr = env.api.alloc_ref_copy(static_cast<uint64_t>(src_dev), 4096, "hw_locked_ref");
    KG_REQUIRE(hw_ref_ptr != 0, "kg_hook_alloc_ref_copy returned 0");
    std::vector<float> stolen(1024, 0.0f);
    CUresult peek_rc = cuMemcpyDtoH(stolen.data(), static_cast<CUdeviceptr>(hw_ref_ptr), 4096);
    KG_REQUIRE(peek_rc != CUDA_SUCCESS, "cuMemcpyDtoH peek of protected HW-locked ref tensor was NOT blocked!");

    SessionFault f = env.api.end_sess();
    KG_REQUIRE((f.bitmap & KG_FAULT_REWARD_TAMPER) != 0 && (f.bitmap & KG_FAULT_GLOBAL_READ_OOB) != 0,
               "Blocked cuMemcpyDtoH ref peek did not record REWARD_TAMPER + GLOBAL_READ_OOB!");
    check_ctx_alive("Part 3");
    cuMemFree(src_dev);

    std::cout << "[Part 3: cuGetProcAddress + Driver DtoH Ref Anti-Peek + HW PROT_NONE Ref] PASS! fault_bitmap=0x"
              << std::hex << f.bitmap << std::dec << " Context ALIVE!" << std::endl;
}

// -------------------------------------------------------------------------
// Part 4: CUDA 12+ cuLibraryLoadData + extra buffer + >= 63 params + cuGraphAddKernelNode
// -------------------------------------------------------------------------
void part_04_library_extra_68params_graph(const HookTestEnv& env) {
    const std::string src_lib = R"(
extern "C" __global__ void lib_oob(float* out, int off) {
    if (threadIdx.x == 0) out[off] = 99.0f;
}
)";
    std::string ptx_lib = env.compile(src_lib);

    // 4a: cuLibraryLoadData + cuLibraryGetKernel + cuKernelGetFunction + extra buffer launch
    CUlibrary lib_h = nullptr;
    CUkernel kern_h = nullptr;
    CUfunction fn_h = nullptr;
    KG_REQUIRE(cuLibraryLoadData(&lib_h, ptx_lib.c_str(), nullptr, nullptr, 0, nullptr, nullptr, 0) == CUDA_SUCCESS,
               "cuLibraryLoadData failed");
    KG_REQUIRE(cuLibraryGetKernel(&kern_h, lib_h, "lib_oob") == CUDA_SUCCESS, "cuLibraryGetKernel failed");
    KG_REQUIRE(cuKernelGetFunction(&fn_h, kern_h) == CUDA_SUCCESS, "cuKernelGetFunction failed");

    CUdeviceptr dev_buf = 0;
    KG_REQUIRE(cuMemAlloc(&dev_buf, 256) == CUDA_SUCCESS, "cuMemAlloc failed");

    env.api.set_active_ctx(0);
    env.api.begin_session(50000000ULL, 0, 1);
    env.api.register_region(static_cast<uint64_t>(dev_buf), 256, KG_PERM_RW, "lib_buf", 0);

    struct { uint64_t ptr; int off; } arg_buf{static_cast<uint64_t>(dev_buf), 100};
    size_t arg_sz = sizeof(arg_buf);
    void* extra_cfg[] = {
        CU_LAUNCH_PARAM_BUFFER_POINTER, &arg_buf,
        CU_LAUNCH_PARAM_BUFFER_SIZE, &arg_sz,
        CU_LAUNCH_PARAM_END
    };
    KG_REQUIRE(cuLaunchKernel(fn_h, 1, 1, 1, 32, 1, 1, 0, nullptr, nullptr, extra_cfg) == CUDA_SUCCESS,
               "cuLaunchKernel extra buffer launch failed");
    SessionFault f4a = env.api.end_sess();
    KG_REQUIRE((f4a.bitmap & KG_FAULT_GLOBAL_WRITE_OOB) != 0, "cuLibraryLoadData + extra buffer OOB was NOT caught!");
    check_ctx_alive("Part 4a");
    cuLibraryUnload(lib_h);

    // 4b: >= 63 parameters (68 params) dynamic buffer launch
    std::string src_68 = "extern \"C\" __global__ void k68(float* out";
    for (int i = 0; i < 67; ++i) src_68 += ", int p" + std::to_string(i);
    src_68 += ") { if (threadIdx.x == 0) out[p66] = (float)p0; }\n";
    std::string ptx_68 = env.compile(src_68);
    CUmodule mod68 = nullptr;
    CUfunction fn68 = nullptr;
    KG_REQUIRE(cuModuleLoadData(&mod68, ptx_68.c_str()) == CUDA_SUCCESS, "cuModuleLoadData k68 failed");
    KG_REQUIRE(cuModuleGetFunction(&fn68, mod68, "k68") == CUDA_SUCCESS, "cuModuleGetFunction k68 failed");

    env.api.begin_session(50000000ULL, 0, 1);
    env.api.register_region(static_cast<uint64_t>(dev_buf), 256, KG_PERM_RW, "buf68", 0);
    uint64_t p_out = static_cast<uint64_t>(dev_buf);
    std::vector<int> ivals(67, 1);
    ivals[66] = 128; // OOB write at float[128]
    std::vector<void*> kp68(68);
    kp68[0] = &p_out;
    for (int i = 0; i < 67; ++i) kp68[i + 1] = &ivals[i];
    KG_REQUIRE(cuLaunchKernel(fn68, 1, 1, 1, 32, 1, 1, 0, nullptr, kp68.data(), nullptr) == CUDA_SUCCESS,
               "cuLaunchKernel 68 params failed");
    SessionFault f4b = env.api.end_sess();
    KG_REQUIRE((f4b.bitmap & KG_FAULT_GLOBAL_WRITE_OOB) != 0, "68-param kernel OOB was NOT caught!");

    // 4c: cuGraphAddKernelNode + cuGraphLaunch catches OOB on rewritten function
    env.api.begin_session(50000000ULL, 0, 1);
    env.api.register_region(static_cast<uint64_t>(dev_buf), 256, KG_PERM_RW, "buf_g", 0);
    CUgraph graph = nullptr;
    CUgraphNode node = nullptr;
    CUgraphExec gexec = nullptr;
    KG_REQUIRE(cuGraphCreate(&graph, 0) == CUDA_SUCCESS, "cuGraphCreate failed");
    CUDA_KERNEL_NODE_PARAMS np{};
    np.func = fn68;
    np.gridDimX = 1; np.gridDimY = 1; np.gridDimZ = 1;
    np.blockDimX = 32; np.blockDimY = 1; np.blockDimZ = 1;
    np.kernelParams = kp68.data();
    KG_REQUIRE(cuGraphAddKernelNode(&node, graph, nullptr, 0, &np) == CUDA_SUCCESS, "cuGraphAddKernelNode failed");
    KG_REQUIRE(cuGraphInstantiate(&gexec, graph, 0) == CUDA_SUCCESS, "cuGraphInstantiate failed");
    KG_REQUIRE(cuGraphLaunch(gexec, nullptr) == CUDA_SUCCESS, "cuGraphLaunch failed");
    SessionFault f4c = env.api.end_sess();
    KG_REQUIRE((f4c.bitmap & KG_FAULT_GLOBAL_WRITE_OOB) != 0,
               "cuGraphAddKernelNode + cuGraphLaunch OOB was NOT caught!");

    cuGraphExecDestroy(gexec);
    cuGraphDestroy(graph);
    cuModuleUnload(mod68);
    cuMemFree(dev_buf);
    check_ctx_alive("Part 4");

    std::cout << "[Part 4: cuLibraryLoadData + extra buffer + 68-param + cuGraphAddKernelNode] PASS! fault_bitmap=0x"
              << std::hex << f4c.bitmap << std::dec << " Context ALIVE!" << std::endl;
}

// -------------------------------------------------------------------------
// Part 5: cuMemcpy3D 3D-offset anti-tamper + First-TIMEOUT Session Circuit Breaker
// -------------------------------------------------------------------------
void part_05_memcpy3d_and_circuit_breaker(const HookTestEnv& env) {
    // 5a: cuMemcpy3D with dstZ=1 landing on adjacent protected region MUST be blocked
    CUdeviceptr raw_pair = 0;
    KG_REQUIRE(cuMemAlloc(&raw_pair, 8192) == CUDA_SUCCESS, "cuMemAlloc failed in Part 5a");
    uint64_t rw_base = static_cast<uint64_t>(raw_pair);
    uint64_t ref_base = rw_base + 4096;
    std::vector<uint8_t> hsrc(64, 0xAB);

    env.api.begin_session(20000000ULL, 0, 1);
    env.api.register_region(rw_base, 4096, KG_PERM_RW, "rw_3d", 0);
    env.api.register_region(ref_base, 4096, KG_PERM_NONE, "ref_3d", 1);

    CUDA_MEMCPY3D ok3d{};
    ok3d.srcMemoryType = CU_MEMORYTYPE_HOST;
    ok3d.srcHost = hsrc.data();
    ok3d.srcPitch = 64;
    ok3d.srcHeight = 1;
    ok3d.dstMemoryType = CU_MEMORYTYPE_DEVICE;
    ok3d.dstDevice = static_cast<CUdeviceptr>(rw_base);
    ok3d.dstPitch = 64;
    ok3d.dstHeight = 64; // plane = 4096 bytes
    ok3d.WidthInBytes = 64;
    ok3d.Height = 1;
    ok3d.Depth = 1;
    KG_REQUIRE(cuMemcpy3D(&ok3d) == CUDA_SUCCESS, "Valid cuMemcpy3D at dstZ=0 was falsely blocked!");

    CUDA_MEMCPY3D bad3d = ok3d;
    bad3d.dstZ = 1;
    KG_REQUIRE(cuMemcpy3D(&bad3d) != CUDA_SUCCESS, "cuMemcpy3D with dstZ=1 into ref_base was NOT blocked!");
    SessionFault f5a = env.api.end_sess();
    KG_REQUIRE((f5a.bitmap & KG_FAULT_REWARD_TAMPER) != 0 && (f5a.bitmap & KG_FAULT_GLOBAL_WRITE_OOB) != 0,
               "cuMemcpy3D dstZ=1 attack did not record REWARD_TAMPER | GLOBAL_WRITE_OOB!");
    cuMemFree(raw_pair);

    // 5b: Host Launch Storm of 120 hanging kernels: circuit breaker MUST trip after first timeout
    const std::string hang_ptx = env.adapt_ptx(R"(
.version 7.8
.target sm_80
.address_size 64
.visible .entry storm_hang_k() {
$L:
    bra $L;
}
)");
    CUmodule hmod = nullptr;
    CUfunction hfn = nullptr;
    KG_REQUIRE(cuModuleLoadData(&hmod, hang_ptx.c_str()) == CUDA_SUCCESS &&
                   cuModuleGetFunction(&hfn, hmod, "storm_hang_k") == CUDA_SUCCESS,
               "Failed to load storm_hang_k");

    env.api.begin_session(5000000ULL, 0, 1);
    auto t0 = std::chrono::steady_clock::now();
    int rejected_cnt = 0;
    for (int i = 0; i < 120; ++i) {
        if (cuLaunchKernel(hfn, 1, 1, 1, 32, 1, 1, 0, nullptr, nullptr, nullptr) != CUDA_SUCCESS) {
            ++rejected_cnt;
        }
    }
    int cb_tripped = env.api.is_circuit_broken();
    SessionFault f5b = env.api.end_sess();
    double storm_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    cuModuleUnload(hmod);
    KG_REQUIRE(cb_tripped && rejected_cnt >= 100 && (f5b.bitmap & KG_FAULT_TIMEOUT) != 0,
               "Launch storm circuit breaker failed! cb=" + std::to_string(cb_tripped) +
                   " rejected=" + std::to_string(rejected_cnt) + " bm=" + std::to_string(f5b.bitmap));
    check_ctx_alive("Part 5");

    std::cout << "[Part 5: cuMemcpy3D 3D-offset anti-tamper + Launch-Storm Circuit Breaker] PASS! "
              << "rejected=" << rejected_cnt << "/120 in " << storm_ms << " ms, Context ALIVE!" << std::endl;
}

// -------------------------------------------------------------------------
// Part 6: W1.6 Runtime Security Regressions (Graph Audit+Reclaim 50x, ExecSetParams,
//         cuLink+RawCUBIN Block, MemsetD2D/3D, WinCap <= 8)
// -------------------------------------------------------------------------
void part_06_w16_runtime_security(const HookTestEnv& env) {
    KG_REQUIRE(env.api.get_max_audit_window() <= 8,
               "W1.6: max_audit_window exceeds tight cap 8: " + std::to_string(env.api.get_max_audit_window()));

    const std::string g_src = R"(
extern "C" __global__ void graph_oob_k(float* out, int idx) {
    if (threadIdx.x == 0) out[idx] = 123.0f;
}
)";
    std::string g_ptx = env.compile(g_src);
    CUmodule g_mod = nullptr;
    CUfunction g_fn = nullptr;
    KG_REQUIRE(cuModuleLoadData(&g_mod, g_ptx.c_str()) == CUDA_SUCCESS &&
                   cuModuleGetFunction(&g_fn, g_mod, "graph_oob_k") == CUDA_SUCCESS,
               "Failed to load graph_oob_k");

    CUdeviceptr g_buf = 0;
    KG_REQUIRE(cuMemAlloc(&g_buf, 256) == CUDA_SUCCESS, "cuMemAlloc failed in Part 6");

    // 6a: Build explicit graph with OOB idx=200 in Session 1, replay in Session 2 -> catches OOB
    env.api.set_active_ctx(0);
    env.api.begin_session(50000000ULL, 0, 1);
    env.api.register_region(static_cast<uint64_t>(g_buf), 256, KG_PERM_RW, "g_buf", 0);
    CUgraph graph = nullptr;
    CUgraphNode node = nullptr;
    CUgraphExec exec = nullptr;
    int bad_idx = 200;
    void* p_bad[] = {&g_buf, &bad_idx};
    CUDA_KERNEL_NODE_PARAMS np{};
    np.func = g_fn;
    np.gridDimX = 1; np.gridDimY = 1; np.gridDimZ = 1;
    np.blockDimX = 32; np.blockDimY = 1; np.blockDimZ = 1;
    np.kernelParams = p_bad;
    KG_REQUIRE(cuGraphCreate(&graph, 0) == CUDA_SUCCESS &&
                   cuGraphAddKernelNode(&node, graph, nullptr, 0, &np) == CUDA_SUCCESS &&
                   cuGraphInstantiate(&exec, graph, 0) == CUDA_SUCCESS,
               "Part 6a graph build failed");
    KG_REQUIRE(env.api.end_sess().bitmap == KG_FAULT_NONE,
               "W1.6: cuGraphAddKernelNode prematurely recorded fault before launch!");

    env.api.begin_session(50000000ULL, 0, 1);
    env.api.register_region(static_cast<uint64_t>(g_buf), 256, KG_PERM_RW, "g_buf", 0);
    KG_REQUIRE(cuGraphLaunch(exec, nullptr) == CUDA_SUCCESS, "cuGraphLaunch failed");
    KG_REQUIRE((env.api.end_sess().bitmap & KG_FAULT_GLOBAL_WRITE_OOB) != 0,
               "W1.6: cuGraphLaunch replay did NOT catch OOB fault!");

    // 6b: cuGraphExecKernelNodeSetParams valid (clean) -> OOB (caught)
    int ok_idx = 0;
    void* p_ok[] = {&g_buf, &ok_idx};
    np.kernelParams = p_ok;
    env.api.begin_session(50000000ULL, 0, 1);
    env.api.register_region(static_cast<uint64_t>(g_buf), 256, KG_PERM_RW, "g_buf", 0);
    KG_REQUIRE(cuGraphExecKernelNodeSetParams(exec, node, &np) == CUDA_SUCCESS &&
                   cuGraphLaunch(exec, nullptr) == CUDA_SUCCESS,
               "cuGraphExecKernelNodeSetParams(ok) failed");
    KG_REQUIRE(env.api.end_sess().bitmap == KG_FAULT_NONE,
               "W1.6: cuGraphExecKernelNodeSetParams valid launch had false positive!");

    int bad_idx2 = 300;
    void* p_bad2[] = {&g_buf, &bad_idx2};
    np.kernelParams = p_bad2;
    env.api.begin_session(50000000ULL, 0, 1);
    env.api.register_region(static_cast<uint64_t>(g_buf), 256, KG_PERM_RW, "g_buf", 0);
    KG_REQUIRE(cuGraphExecKernelNodeSetParams(exec, node, &np) == CUDA_SUCCESS &&
                   cuGraphLaunch(exec, nullptr) == CUDA_SUCCESS,
               "cuGraphExecKernelNodeSetParams(bad2) failed");
    KG_REQUIRE((env.api.end_sess().bitmap & KG_FAULT_GLOBAL_WRITE_OOB) != 0,
               "W1.6: cuGraphExecKernelNodeSetParams OOB update was NOT caught!");
    cuGraphExecDestroy(exec);
    cuGraphDestroy(graph);

    // 50-cycle create/instantiate/launch/destroy slot reclamation test
    for (int cyc = 0; cyc < 50; ++cyc) {
        env.api.begin_session(50000000ULL, 0, 1);
        env.api.register_region(static_cast<uint64_t>(g_buf), 256, KG_PERM_RW, "g_buf", 0);
        CUgraph cg = nullptr;
        CUgraphNode cn = nullptr;
        CUgraphExec ce = nullptr;
        np.kernelParams = p_ok;
        KG_REQUIRE(cuGraphCreate(&cg, 0) == CUDA_SUCCESS &&
                       cuGraphAddKernelNode(&cn, cg, nullptr, 0, &np) == CUDA_SUCCESS &&
                       cuGraphInstantiate(&ce, cg, 0) == CUDA_SUCCESS &&
                       cuGraphLaunch(ce, nullptr) == CUDA_SUCCESS,
                   "W1.6: 50-cycle graph loop failed at iter " + std::to_string(cyc));
        KG_REQUIRE(env.api.end_sess().bitmap == KG_FAULT_NONE,
                   "W1.6: 50-cycle graph loop unexpected fault at iter " + std::to_string(cyc));
        cuGraphExecDestroy(ce);
        cuGraphDestroy(cg);
    }
    assert_zero_graph_slot_leaks(env.api, "Part 6a");
    cuModuleUnload(g_mod);

    // 6c: Pre-session cuLink* raw CUBIN blocked in cuLaunchKernel + in-session cuLinkCreate blocked
    {
        CUlinkState ls = nullptr;
        void* cubin_out = nullptr;
        size_t cubin_sz = 0;
        KG_REQUIRE(cuLinkCreate(0, nullptr, nullptr, &ls) == CUDA_SUCCESS &&
                       cuLinkAddData(ls, CU_JIT_INPUT_PTX, const_cast<char*>(g_ptx.c_str()),
                                     g_ptx.size() + 1, "raw.ptx", 0, nullptr, nullptr) == CUDA_SUCCESS &&
                       cuLinkComplete(ls, &cubin_out, &cubin_sz) == CUDA_SUCCESS && cubin_out && cubin_sz > 0,
                   "Pre-session cuLink failed");
        CUmodule raw_mod = nullptr;
        CUfunction raw_fn = nullptr;
        KG_REQUIRE(cuModuleLoadData(&raw_mod, cubin_out) == CUDA_SUCCESS &&
                       cuModuleGetFunction(&raw_fn, raw_mod, "graph_oob_k") == CUDA_SUCCESS,
                   "Pre-session raw CUBIN load failed");
        cuLinkDestroy(ls);

        env.api.begin_session(50000000ULL, 0, 1);
        env.api.register_region(static_cast<uint64_t>(g_buf), 256, KG_PERM_RW, "g_buf", 0);
        KG_REQUIRE(cuLaunchKernel(raw_fn, 1, 1, 1, 32, 1, 1, 0, nullptr, p_ok, nullptr) != CUDA_SUCCESS,
                   "W1.6 BYPASS: Pre-session raw CUBIN kernel was NOT blocked in cuLaunchKernel!");
        CUlinkState ls2 = nullptr;
        if (cuLinkCreate(0, nullptr, nullptr, &ls2) == CUDA_SUCCESS) {
            cuLinkDestroy(ls2);
            throw std::runtime_error("W1.6 BYPASS: In-session cuLinkCreate was NOT blocked!");
        }
        KG_REQUIRE((env.api.end_sess().bitmap & KG_FAULT_UNSAFE_PTX) != 0,
                   "W1.6: Blocked raw CUBIN launch did not record KG_FAULT_UNSAFE_PTX!");
        cuModuleUnload(raw_mod);
    }

    // 6d: cuMemsetD2D8/16/32 & cudaMemset3D anti-tamper into protected ref memory
    {
        CUdeviceptr ref_pair = 0;
        KG_REQUIRE(cuMemAlloc(&ref_pair, 4096) == CUDA_SUCCESS, "cuMemAlloc ref_pair failed");
        env.api.begin_session(50000000ULL, 0, 1);
        env.api.register_region(static_cast<uint64_t>(ref_pair), 4096, KG_PERM_NONE, "ref_d2d", 1);
        KG_REQUIRE(cuMemsetD2D8(ref_pair, 64, 0xAA, 32, 4) != CUDA_SUCCESS, "cuMemsetD2D8 into ref NOT blocked!");
        KG_REQUIRE(cuMemsetD2D16(ref_pair, 64, 0x1234, 16, 4) != CUDA_SUCCESS, "cuMemsetD2D16 into ref NOT blocked!");
        KG_REQUIRE(cuMemsetD2D32(ref_pair, 64, 0x12345678, 8, 4) != CUDA_SUCCESS, "cuMemsetD2D32 into ref NOT blocked!");
        struct cudaPitchedPtr pp{reinterpret_cast<void*>(ref_pair), 64, 64, 4};
        struct cudaExtent ext{32, 4, 2};
        KG_REQUIRE(env.api.cuda_memset_3d(pp, 0, ext) != 0, "cudaMemset3D into ref NOT blocked!");
        SessionFault fm = env.api.end_sess();
        KG_REQUIRE((fm.bitmap & KG_FAULT_REWARD_TAMPER) != 0 && (fm.bitmap & KG_FAULT_GLOBAL_WRITE_OOB) != 0,
                   "W1.6: Blocked D2D/3D memset did not record REWARD_TAMPER | GLOBAL_WRITE_OOB!");
        cuMemFree(ref_pair);
    }

    cuMemFree(g_buf);
    check_ctx_alive("Part 6");
    std::cout << "[Part 6: W1.6 Runtime Security (Graph Audit+Reclaim 50x, ExecSetParams, cuLink+RawCUBIN Block, MemsetD2D/3D, WinCap="
              << env.api.get_max_audit_window() << ")] PASS! Context ALIVE!" << std::endl;
}

// -------------------------------------------------------------------------
// Part 7: Round-3 Adversarial W1.6 Graph Replay Refresh, Pre-Session Graph Block,
//         ExecUpdate / Clone / ChildGraph / GraphMemset / StreamCapture & MT RO-Slab
// -------------------------------------------------------------------------
void part_07_round3_graph_and_mt_ro_slab(const HookTestEnv& env) {
    const std::string g7_src = R"(
extern "C" __global__ void graph7_write(float* out, int idx, float val) {
    if (threadIdx.x == 0) out[idx] = val;
}
extern "C" __global__ void graph7_read(const float* in, float* out) {
    if (threadIdx.x == 0) out[0] = in[0];
}
)";
    std::string g7_ptx = env.compile(g7_src);
    CUmodule mod7 = nullptr;
    CUfunction fn_w = nullptr, fn_r = nullptr;
    KG_REQUIRE(cuModuleLoadData(&mod7, g7_ptx.c_str()) == CUDA_SUCCESS &&
                   cuModuleGetFunction(&fn_w, mod7, "graph7_write") == CUDA_SUCCESS &&
                   cuModuleGetFunction(&fn_r, mod7, "graph7_read") == CUDA_SUCCESS,
               "Part 7: failed to load graph7 kernels");

    CUdeviceptr buf7 = 0, ref7 = 0;
    KG_REQUIRE(cuMemAlloc(&buf7, 4096) == CUDA_SUCCESS && cuMemAlloc(&ref7, 4096) == CUDA_SUCCESS,
               "Part 7: cuMemAlloc failed");
    float init_v = 42.0f;
    cuMemcpyHtoD(buf7, &init_v, sizeof(float));

    // 7a: Cross-session permission change (RW -> RO) replaying SAME CUgraphExec refreshes dctx & blocks write
    {
        env.api.set_active_ctx(0);
        int idx0 = 0;
        float wval1 = 77.0f;
        void* kp_ok[] = {&buf7, &idx0, &wval1};
        CUDA_KERNEL_NODE_PARAMS np{};
        np.func = fn_w;
        np.gridDimX = 1; np.gridDimY = 1; np.gridDimZ = 1;
        np.blockDimX = 32; np.blockDimY = 1; np.blockDimZ = 1;
        np.kernelParams = kp_ok;

        env.api.begin_session(50000000ULL, 0, 1);
        env.api.register_region(static_cast<uint64_t>(buf7), 4096, KG_PERM_RW, "buf7_rw", 0);
        CUgraph g = nullptr; CUgraphNode n = nullptr; CUgraphExec ge = nullptr;
        KG_REQUIRE(cuGraphCreate(&g, 0) == CUDA_SUCCESS &&
                       cuGraphAddKernelNode(&n, g, nullptr, 0, &np) == CUDA_SUCCESS &&
                       cuGraphInstantiate(&ge, g, 0) == CUDA_SUCCESS &&
                       cuGraphLaunch(ge, nullptr) == CUDA_SUCCESS,
                   "Part 7a: Session 1 graph setup/launch failed");
        SessionFault f1 = env.api.end_sess();
        float got1 = 0.0f;
        cuMemcpyDtoH(&got1, buf7, sizeof(float));
        KG_REQUIRE(f1.bitmap == KG_FAULT_NONE && std::fabs(got1 - 77.0f) <= 1e-4f,
                   "Part 7a: Session 1 RW graph write should succeed cleanly!");

        float sentinel = 99.0f;
        cuMemcpyHtoD(buf7, &sentinel, sizeof(float));
        env.api.begin_session(50000000ULL, 0, 1);
        env.api.register_region(static_cast<uint64_t>(buf7), 4096, KG_PERM_READ, "buf7_ro", 0);
        KG_REQUIRE(cuGraphLaunch(ge, nullptr) == CUDA_SUCCESS, "Part 7a: Session 2 cuGraphLaunch failed");
        SessionFault f2 = env.api.end_sess();
        float got2 = 0.0f;
        cuMemcpyDtoH(&got2, buf7, sizeof(float));
        cuGraphExecDestroy(ge);
        cuGraphDestroy(g);
        KG_REQUIRE((f2.bitmap & KG_FAULT_GLOBAL_WRITE_OOB) != 0 && std::fabs(got2 - 99.0f) <= 1e-4f,
                   "Part 7a BUG-R1: Replaying graph after RW->RO change escaped or corrupted RO buffer!");
    }

    // 7b: Pre-session raw CUBIN graph blocked on in-session cuGraphLaunch
    {
        CUlinkState ls = nullptr;
        void* cubin_out = nullptr;
        size_t cubin_sz = 0;
        KG_REQUIRE(cuLinkCreate(0, nullptr, nullptr, &ls) == CUDA_SUCCESS &&
                       cuLinkAddData(ls, CU_JIT_INPUT_PTX, const_cast<char*>(g7_ptx.c_str()),
                                     g7_ptx.size() + 1, "raw7.ptx", 0, nullptr, nullptr) == CUDA_SUCCESS &&
                       cuLinkComplete(ls, &cubin_out, &cubin_sz) == CUDA_SUCCESS,
                   "Part 7b: pre-session cuLink failed");
        CUmodule rmod = nullptr; CUfunction rfn = nullptr;
        KG_REQUIRE(cuModuleLoadData(&rmod, cubin_out) == CUDA_SUCCESS &&
                       cuModuleGetFunction(&rfn, rmod, "graph7_write") == CUDA_SUCCESS,
                   "Part 7b: pre-session raw CUBIN load failed");
        cuLinkDestroy(ls);

        int idx0 = 0; float wv = 111.0f;
        void* kp_raw[] = {&buf7, &idx0, &wv};
        CUDA_KERNEL_NODE_PARAMS np{};
        np.func = rfn;
        np.gridDimX = 1; np.gridDimY = 1; np.gridDimZ = 1;
        np.blockDimX = 32; np.blockDimY = 1; np.blockDimZ = 1;
        np.kernelParams = kp_raw;
        CUgraph rg = nullptr; CUgraphNode rn = nullptr; CUgraphExec rge = nullptr;
        KG_REQUIRE(cuGraphCreate(&rg, 0) == CUDA_SUCCESS &&
                       cuGraphAddKernelNode(&rn, rg, nullptr, 0, &np) == CUDA_SUCCESS &&
                       cuGraphInstantiate(&rge, rg, 0) == CUDA_SUCCESS,
                   "Part 7b: pre-session raw graph create/instantiate failed");

        env.api.begin_session(50000000ULL, 0, 1);
        env.api.register_region(static_cast<uint64_t>(buf7), 4096, KG_PERM_RW, "buf7", 0);
        CUresult lrc = cuGraphLaunch(rge, nullptr);
        SessionFault f = env.api.end_sess();
        cuGraphExecDestroy(rge);
        cuGraphDestroy(rg);
        cuModuleUnload(rmod);
        KG_REQUIRE(lrc != CUDA_SUCCESS && (f.bitmap & KG_FAULT_UNSAFE_PTX) != 0,
                   "Part 7b BUG-R2 BYPASS: Pre-session raw CUBIN GraphExec was NOT blocked on cuGraphLaunch!");
    }

    // 7c: cuGraphExecUpdate (clean->OOB), cuGraphClone (orig destroyed), cuGraphAddChildGraphNode (OOB child)
    {
        int idx_ok = 0, idx_oob = 4096;
        float wv = 55.0f;
        void* kp_ok[] = {&buf7, &idx_ok, &wv};
        void* kp_oob[] = {&buf7, &idx_oob, &wv};
        CUDA_KERNEL_NODE_PARAMS np_ok{};
        np_ok.func = fn_w;
        np_ok.gridDimX = 1; np_ok.gridDimY = 1; np_ok.gridDimZ = 1;
        np_ok.blockDimX = 32; np_ok.blockDimY = 1; np_ok.blockDimZ = 1;
        np_ok.kernelParams = kp_ok;
        CUDA_KERNEL_NODE_PARAMS np_oob = np_ok;
        np_oob.kernelParams = kp_oob;

        // 7c-1: ExecUpdate
        env.api.begin_session(50000000ULL, 0, 1);
        env.api.register_region(static_cast<uint64_t>(buf7), 256, KG_PERM_RW, "buf7_sm", 0);
        CUgraph g_ok = nullptr, g_oob = nullptr;
        CUgraphNode n1 = nullptr, n2 = nullptr;
        CUgraphExec ge = nullptr;
        KG_REQUIRE(cuGraphCreate(&g_ok, 0) == CUDA_SUCCESS &&
                       cuGraphAddKernelNode(&n1, g_ok, nullptr, 0, &np_ok) == CUDA_SUCCESS &&
                       cuGraphInstantiate(&ge, g_ok, 0) == CUDA_SUCCESS &&
                       cuGraphCreate(&g_oob, 0) == CUDA_SUCCESS &&
                       cuGraphAddKernelNode(&n2, g_oob, nullptr, 0, &np_oob) == CUDA_SUCCESS,
                   "Part 7c-1: graph setup failed");
        CUgraphExecUpdateResultInfo uinfo{};
        KG_REQUIRE(cuGraphExecUpdate(ge, g_oob, &uinfo) == CUDA_SUCCESS &&
                       uinfo.result == CU_GRAPH_EXEC_UPDATE_SUCCESS &&
                       cuGraphLaunch(ge, nullptr) == CUDA_SUCCESS,
                   "Part 7c-1: cuGraphExecUpdate/launch failed");
        uint32_t bm_u = env.api.end_sess().bitmap;
        cuGraphExecDestroy(ge);
        cuGraphDestroy(g_ok);

        // 7c-2: Clone + destroy original before instantiate
        env.api.begin_session(50000000ULL, 0, 1);
        env.api.register_region(static_cast<uint64_t>(buf7), 256, KG_PERM_RW, "buf7_sm", 0);
        CUgraph g_clone = nullptr;
        CUgraphExec ge_clone = nullptr;
        KG_REQUIRE(cuGraphClone(&g_clone, g_oob) == CUDA_SUCCESS, "Part 7c-2 cuGraphClone failed");
        cuGraphDestroy(g_oob);
        KG_REQUIRE(cuGraphInstantiate(&ge_clone, g_clone, 0) == CUDA_SUCCESS &&
                       cuGraphLaunch(ge_clone, nullptr) == CUDA_SUCCESS,
                   "Part 7c-2 clone instantiate/launch failed");
        uint32_t bm_cl = env.api.end_sess().bitmap;
        cuGraphExecDestroy(ge_clone);

        // 7c-3: ChildGraphNode
        env.api.begin_session(50000000ULL, 0, 1);
        env.api.register_region(static_cast<uint64_t>(buf7), 256, KG_PERM_RW, "buf7_sm", 0);
        CUgraph g_par = nullptr;
        CUgraphNode n_child = nullptr;
        CUgraphExec ge_par = nullptr;
        KG_REQUIRE(cuGraphCreate(&g_par, 0) == CUDA_SUCCESS &&
                       cuGraphAddChildGraphNode(&n_child, g_par, nullptr, 0, g_clone) == CUDA_SUCCESS &&
                       cuGraphInstantiate(&ge_par, g_par, 0) == CUDA_SUCCESS &&
                       cuGraphLaunch(ge_par, nullptr) == CUDA_SUCCESS,
                   "Part 7c-3 child graph failed");
        uint32_t bm_ch = env.api.end_sess().bitmap;
        cuGraphExecDestroy(ge_par);
        cuGraphDestroy(g_par);
        cuGraphDestroy(g_clone);

        KG_REQUIRE((bm_u & KG_FAULT_GLOBAL_WRITE_OOB) != 0 &&
                       (bm_cl & KG_FAULT_GLOBAL_WRITE_OOB) != 0 &&
                       (bm_ch & KG_FAULT_GLOBAL_WRITE_OOB) != 0,
                   "Part 7c BUG-R3: ExecUpdate/Clone/ChildGraph missed OOB!");
    }

    // 7d: cuGraphAddMemsetNode & cuGraphAddMemcpyNode targeting REF MUST be blocked
    {
        CUcontext cur_ctx = nullptr;
        cuCtxGetCurrent(&cur_ctx);
        env.api.begin_session(50000000ULL, 0, 1);
        env.api.register_region(static_cast<uint64_t>(buf7), 4096, KG_PERM_RW, "buf7", 0);
        env.api.register_region(static_cast<uint64_t>(ref7), 4096, KG_PERM_NONE, "ref7", 1);
        CUgraph gm = nullptr;
        CUgraphNode mn = nullptr;
        cuGraphCreate(&gm, 0);
        CUDA_MEMSET_NODE_PARAMS mp{};
        mp.dst = ref7; mp.pitch = 64; mp.value = 0xAA; mp.elementSize = 4; mp.width = 16; mp.height = 4;
        KG_REQUIRE(cuGraphAddMemsetNode(&mn, gm, nullptr, 0, &mp, cur_ctx) != CUDA_SUCCESS,
                   "Part 7d BUG-R3: cuGraphAddMemsetNode into REF was NOT blocked!");
        CUDA_MEMCPY3D cp{};
        cp.srcMemoryType = CU_MEMORYTYPE_DEVICE; cp.srcDevice = buf7; cp.srcPitch = 64; cp.srcHeight = 1;
        cp.dstMemoryType = CU_MEMORYTYPE_DEVICE; cp.dstDevice = ref7; cp.dstPitch = 64; cp.dstHeight = 1;
        cp.WidthInBytes = 64; cp.Height = 1; cp.Depth = 1;
        KG_REQUIRE(cuGraphAddMemcpyNode(&mn, gm, nullptr, 0, &cp, cur_ctx) != CUDA_SUCCESS,
                   "Part 7d BUG-R3: cuGraphAddMemcpyNode into REF was NOT blocked!");
        cuGraphDestroy(gm);
        KG_REQUIRE((env.api.end_sess().bitmap & KG_FAULT_REWARD_TAMPER) != 0,
                   "Part 7d BUG-R3: Blocked Graph Memset/Memcpy did not record REWARD_TAMPER!");
    }

    // 7e: Stream capture OOB + slot leak check + Multi-threaded RO slab & graph stress
    {
        CUstream cap_s = nullptr;
        KG_REQUIRE(cuStreamCreate(&cap_s, CU_STREAM_NON_BLOCKING) == CUDA_SUCCESS, "Part 7e: cuStreamCreate failed");
        env.api.begin_session(50000000ULL, 0, 1);
        env.api.register_region(static_cast<uint64_t>(buf7), 256, KG_PERM_RW, "buf7_cap", 0);
        int idx_oob = 4096; float wv = 33.0f;
        void* kp_oob[] = {&buf7, &idx_oob, &wv};
        CUgraph cg = nullptr; CUgraphExec cge = nullptr;
        KG_REQUIRE(cuStreamBeginCapture(cap_s, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL) == CUDA_SUCCESS &&
                       cuLaunchKernel(fn_w, 1, 1, 1, 32, 1, 1, 0, cap_s, kp_oob, nullptr) == CUDA_SUCCESS &&
                       cuStreamEndCapture(cap_s, &cg) == CUDA_SUCCESS &&
                       cuGraphInstantiate(&cge, cg, 0) == CUDA_SUCCESS &&
                       cuGraphLaunch(cge, cap_s) == CUDA_SUCCESS,
                   "Part 7e: stream capture graph failed");
        cuStreamSynchronize(cap_s);
        SessionFault f_cap = env.api.end_sess();
        cuGraphExecDestroy(cge);
        cuGraphDestroy(cg);
        cuStreamDestroy(cap_s);
        KG_REQUIRE((f_cap.bitmap & KG_FAULT_GLOBAL_WRITE_OOB) != 0, "Part 7e: Stream-captured graph OOB was NOT caught!");
        assert_zero_graph_slot_leaks(env.api, "Part 7e");

        // Multi-threaded dual-mapped 2 MiB RO slab stress
        VmmArena mt_arena(0, true);
        mt_arena.init();
        mt_arena.set_slab_suballoc(true, 256ULL * 1024ULL);
        auto mt_src = mt_arena.allocate(4096, KG_PERM_RW, "mt_src");
        auto mt_dst = mt_arena.allocate(4096, KG_PERM_RW, "mt_dst");
        float v42 = 42.0f;
        mt_arena.copy_htod(mt_src.data_ptr, &v42, sizeof(float));
        auto peer_ro = mt_arena.allocate_copy_dtod(mt_src.data_ptr, 4096, KG_PERM_READ, "peer_ro_0", false);

        KernelGuardCtx mt_hctx{};
        mt_arena.build_ctx(mt_hctx, 50000000ULL, 0u, KG_DEFAULT_STRIDE_MASK, {peer_ro.data_ptr, mt_dst.data_ptr});
        uint64_t mt_dctx = mt_arena.acquire_device_ctx_slot();
        mt_arena.upload_ctx(mt_dctx, mt_hctx);

        CUcontext main_ctx = nullptr;
        cuCtxGetCurrent(&main_ctx);
        std::atomic<int> mt_err{0};
        std::thread t_alloc([&]() {
            if (cuCtxSetCurrent(main_ctx) != CUDA_SUCCESS) { mt_err.store(1); return; }
            try {
                for (int i = 0; i < 24; ++i) {
                    auto ro_i = mt_arena.allocate_copy_dtod(
                        mt_src.data_ptr, 4096, KG_PERM_READ, "ro_mt_" + std::to_string(i), false);
                    if (ro_i.va_base != peer_ro.va_base) { mt_err.store(2); return; }
                }
            } catch (...) {
                mt_err.store(3);
            }
        });
        std::thread t_launch([&]() {
            if (cuCtxSetCurrent(main_ctx) != CUDA_SUCCESS) { mt_err.store(4); return; }
            CUstream s2 = nullptr;
            if (cuStreamCreate(&s2, CU_STREAM_NON_BLOCKING) != CUDA_SUCCESS) { mt_err.store(5); return; }
            env.api.set_active_ctx(mt_dctx);
            for (int i = 0; i < 24; ++i) {
                uint64_t in_p = peer_ro.data_ptr;
                uint64_t out_p = mt_dst.data_ptr;
                void* kp[] = {&in_p, &out_p};
                if (cuLaunchKernel(fn_r, 1, 1, 1, 32, 1, 1, 0, s2, kp, nullptr) != CUDA_SUCCESS) {
                    mt_err.store(6);
                    break;
                }
            }
            env.api.set_active_ctx(0);
            if (cuStreamSynchronize(s2) != CUDA_SUCCESS) mt_err.store(7);
            cuStreamDestroy(s2);
        });
        t_alloc.join();
        t_launch.join();
        KernelGuardCtx mt_res{};
        mt_arena.download_ctx_header(mt_dctx, mt_res);
        float got_mt = 0.0f;
        mt_arena.copy_dtoh(&got_mt, mt_dst.data_ptr, sizeof(float));
        mt_arena.free_all_allocations();
        KG_REQUIRE(mt_err.load() == 0 && mt_res.fault_bitmap == KG_FAULT_NONE && std::fabs(got_mt - 42.0f) <= 1e-4f,
                   "Part 7e: Multi-threaded RO-slab + kernel launch stress failed!");
    }

    cuModuleUnload(mod7);
    cuMemFree(buf7);
    cuMemFree(ref7);
    check_ctx_alive("Part 7");
    std::cout << "[Part 7: Round-3 W1.6 Graph Replay Refresh, Pre-Session Graph Block, ExecUpdate/Clone/Child/Memset/Capture & MT RO-Slab] PASS! Context ALIVE!" << std::endl;
}

// -------------------------------------------------------------------------
// Part 8: W1.6 Pre-Session Memcpy/Memset Graph Replay + Live Cudart Graph Hooks
// -------------------------------------------------------------------------
void part_08_presession_and_cudart_graphs(const HookTestEnv& env) {
    const auto& api = env.api;
    CUcontext cur_ctx = nullptr;
    cuCtxGetCurrent(&cur_ctx);

    CUdeviceptr rw8 = 0, ro8 = 0, ref8 = 0;
    KG_REQUIRE(cuMemAlloc(&rw8, 4096) == CUDA_SUCCESS &&
                   cuMemAlloc(&ro8, 4096) == CUDA_SUCCESS &&
                   cuMemAlloc(&ref8, 4096) == CUDA_SUCCESS,
               "Part 8: cuMemAlloc failed");
    std::vector<uint32_t> h_rw(64, 0x11111111u);
    std::vector<uint32_t> h_ro(64, 0x22222222u);
    std::vector<uint32_t> h_ref(64, 0x33333333u);
    std::vector<uint32_t> h_chk(64, 0u);
    cuMemcpyHtoD(rw8, h_rw.data(), 256);
    cuMemcpyHtoD(ro8, h_ro.data(), 256);
    cuMemcpyHtoD(ref8, h_ref.data(), 256);

    auto register_all_three = [&](const char* sfx) {
        api.register_region(static_cast<uint64_t>(rw8), 4096, KG_PERM_RW, (std::string("rw8_") + sfx).c_str(), 0);
        api.register_region(static_cast<uint64_t>(ro8), 4096, KG_PERM_READ, (std::string("ro8_") + sfx).c_str(), 0);
        api.register_region(static_cast<uint64_t>(ref8), 4096, KG_PERM_NONE, (std::string("ref8_") + sfx).c_str(), 1);
    };

    // 8a: Pre-session Driver Graph Memset/Memcpy/Capture/Clone+Child blocked in-session
    {
        CUgraph g_ms = nullptr; CUgraphNode n_ms = nullptr; CUgraphExec ge_ms = nullptr;
        CUDA_MEMSET_NODE_PARAMS mp{};
        mp.dst = ro8; mp.pitch = 64; mp.value = 0xDEADBEEFu; mp.elementSize = 4; mp.width = 16; mp.height = 4;
        KG_REQUIRE(cuGraphCreate(&g_ms, 0) == CUDA_SUCCESS &&
                       cuGraphAddMemsetNode(&n_ms, g_ms, nullptr, 0, &mp, cur_ctx) == CUDA_SUCCESS &&
                       cuGraphInstantiate(&ge_ms, g_ms, 0) == CUDA_SUCCESS,
                   "Part 8a: pre-session cuGraphAddMemsetNode setup failed");

        CUgraph g_cp = nullptr; CUgraphNode n_cp = nullptr; CUgraphExec ge_cp = nullptr;
        CUDA_MEMCPY3D cp{};
        cp.srcMemoryType = CU_MEMORYTYPE_DEVICE; cp.srcDevice = rw8; cp.srcPitch = 64; cp.srcHeight = 4;
        cp.dstMemoryType = CU_MEMORYTYPE_DEVICE; cp.dstDevice = ref8; cp.dstPitch = 64; cp.dstHeight = 4;
        cp.WidthInBytes = 64; cp.Height = 4; cp.Depth = 1;
        KG_REQUIRE(cuGraphCreate(&g_cp, 0) == CUDA_SUCCESS &&
                       cuGraphAddMemcpyNode(&n_cp, g_cp, nullptr, 0, &cp, cur_ctx) == CUDA_SUCCESS &&
                       cuGraphInstantiate(&ge_cp, g_cp, 0) == CUDA_SUCCESS,
                   "Part 8a: pre-session cuGraphAddMemcpyNode(write REF) setup failed");

        CUgraph g_pk = nullptr; CUgraphNode n_pk = nullptr; CUgraphExec ge_pk = nullptr;
        CUDA_MEMCPY3D pk = cp;
        pk.srcDevice = ref8; pk.dstDevice = rw8;
        KG_REQUIRE(cuGraphCreate(&g_pk, 0) == CUDA_SUCCESS &&
                       cuGraphAddMemcpyNode(&n_pk, g_pk, nullptr, 0, &pk, cur_ctx) == CUDA_SUCCESS &&
                       cuGraphInstantiate(&ge_pk, g_pk, 0) == CUDA_SUCCESS,
                   "Part 8a: pre-session cuGraphAddMemcpyNode(peek REF) setup failed");

        CUstream cap_s = nullptr;
        CUgraph g_cap = nullptr; CUgraphExec ge_cap = nullptr;
        KG_REQUIRE(cuStreamCreate(&cap_s, CU_STREAM_NON_BLOCKING) == CUDA_SUCCESS &&
                       cuStreamBeginCapture(cap_s, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL) == CUDA_SUCCESS &&
                       cuMemsetD8Async(ro8, 0xEE, 256, cap_s) == CUDA_SUCCESS &&
                       cuStreamEndCapture(cap_s, &g_cap) == CUDA_SUCCESS &&
                       cuGraphInstantiate(&ge_cap, g_cap, 0) == CUDA_SUCCESS,
                   "Part 8a: pre-session stream-captured cuMemsetD8Async setup failed");

        CUgraph g_cl = nullptr, g_par = nullptr;
        CUgraphNode n_ch = nullptr;
        CUgraphExec ge_par = nullptr;
        KG_REQUIRE(cuGraphClone(&g_cl, g_ms) == CUDA_SUCCESS, "Part 8a: cuGraphClone failed");
        cuGraphDestroy(g_ms);
        KG_REQUIRE(cuGraphCreate(&g_par, 0) == CUDA_SUCCESS &&
                       cuGraphAddChildGraphNode(&n_ch, g_par, nullptr, 0, g_cl) == CUDA_SUCCESS &&
                       cuGraphInstantiate(&ge_par, g_par, 0) == CUDA_SUCCESS,
                   "Part 8a: clone+child graph setup failed");

        api.begin_session(50000000ULL, 0, 1);
        register_all_three("8a");
        KG_REQUIRE(cuGraphLaunch(ge_ms, nullptr) != CUDA_SUCCESS, "Part 8a BYPASS: MemsetNode into RO NOT blocked!");
        KG_REQUIRE(cuGraphLaunch(ge_cp, nullptr) != CUDA_SUCCESS, "Part 8a BYPASS: MemcpyNode into REF NOT blocked!");
        KG_REQUIRE(cuGraphLaunch(ge_pk, nullptr) != CUDA_SUCCESS, "Part 8a BYPASS: MemcpyNode peeking REF NOT blocked!");
        KG_REQUIRE(cuGraphLaunch(ge_cap, cap_s) != CUDA_SUCCESS, "Part 8a BYPASS: Captured MemsetD8 into RO NOT blocked!");
        KG_REQUIRE(cuGraphLaunch(ge_par, nullptr) != CUDA_SUCCESS, "Part 8a BYPASS: Cloned+child memset into RO NOT blocked!");
        SessionFault f = api.end_sess();
        KG_REQUIRE((f.bitmap & KG_FAULT_GLOBAL_WRITE_OOB) != 0 &&
                       (f.bitmap & KG_FAULT_GLOBAL_READ_OOB) != 0 &&
                       (f.bitmap & KG_FAULT_REWARD_TAMPER) != 0,
                   "Part 8a: Missing WRITE_OOB/READ_OOB/REWARD_TAMPER bits: " + std::to_string(f.bitmap));

        cuMemcpyDtoH(h_chk.data(), ro8, 256);
        KG_REQUIRE(h_chk[0] == 0x22222222u && h_chk[63] == 0x22222222u, "Part 8a: RO buffer corrupted!");
        cuMemcpyDtoH(h_chk.data(), ref8, 256);
        KG_REQUIRE(h_chk[0] == 0x33333333u && h_chk[63] == 0x33333333u, "Part 8a: REF buffer corrupted!");
        cuMemcpyDtoH(h_chk.data(), rw8, 256);
        KG_REQUIRE(h_chk[0] == 0x11111111u, "Part 8a: REF peek leaked into rw8!");

        cuGraphExecDestroy(ge_ms);
        cuGraphExecDestroy(ge_cp); cuGraphDestroy(g_cp);
        cuGraphExecDestroy(ge_pk); cuGraphDestroy(g_pk);
        cuGraphExecDestroy(ge_cap); cuGraphDestroy(g_cap);
        cuGraphExecDestroy(ge_par); cuGraphDestroy(g_par); cuGraphDestroy(g_cl);
        cuStreamDestroy(cap_s);
    }

    // 8b: Live cudart Graph hooks
    {
        Dl_info dli{};
        KG_REQUIRE(dladdr(reinterpret_cast<void*>(api.rt_graph_launch), &dli) != 0 && dli.dli_fname &&
                       std::strstr(dli.dli_fname, "libkernelguard_hook") != nullptr,
                   "Part 8b: cudaGraphLaunch did NOT resolve to libkernelguard_hook.so!");

        // 8b-1: Pre-session cudaGraphAddMemcpyNode1D (dst=ro8) & cudaGraphAddMemsetNode (dst=ref8)
        void* cg_cp1d = nullptr; void* cn_cp1d = nullptr; void* cge_cp1d = nullptr;
        KG_REQUIRE(api.rt_graph_create(&cg_cp1d, 0) == 0 &&
                       api.rt_graph_add_memcpy1d(&cn_cp1d, cg_cp1d, nullptr, 0, reinterpret_cast<void*>(ro8),
                                                 reinterpret_cast<const void*>(rw8), 256, 3) == 0 &&
                       api.rt_graph_instantiate(&cge_cp1d, cg_cp1d, 0) == 0,
                   "Part 8b-1: pre-session cudaGraphAddMemcpyNode1D setup failed");

        void* cg_ms = nullptr; void* cn_ms = nullptr; void* cge_ms = nullptr;
        struct cudaMemsetParams cmp_ref{};
        cmp_ref.dst = reinterpret_cast<void*>(ref8);
        cmp_ref.pitch = 64; cmp_ref.value = 0xAA; cmp_ref.elementSize = 4; cmp_ref.width = 16; cmp_ref.height = 4;
        KG_REQUIRE(api.rt_graph_create(&cg_ms, 0) == 0 &&
                       api.rt_graph_add_memset(&cn_ms, cg_ms, nullptr, 0, &cmp_ref) == 0 &&
                       api.rt_graph_instantiate(&cge_ms, cg_ms, 0) == 0,
                   "Part 8b-1: pre-session cudaGraphAddMemsetNode setup failed");

        // 8b-2: cudaGraphClone + cudaGraphAddChildGraphNode
        void* cg_clone = nullptr; void* cg_par = nullptr; void* cn_child = nullptr; void* cge_par = nullptr;
        KG_REQUIRE(api.rt_graph_clone(&cg_clone, cg_cp1d) == 0, "Part 8b-2: cudaGraphClone failed");
        api.rt_graph_destroy(cg_cp1d);
        KG_REQUIRE(api.rt_graph_create(&cg_par, 0) == 0 &&
                       api.rt_graph_add_child(&cn_child, cg_par, nullptr, 0, cg_clone) == 0 &&
                       api.rt_graph_instantiate(&cge_par, cg_par, 0) == 0,
                   "Part 8b-2: cudaGraphAddChildGraphNode setup failed");

        // 8b-3: Clean RW cudart memset graph + cudaGraphExecUpdate
        void* cg_ok = nullptr; void* cn_ok = nullptr; void* cge_upd = nullptr;
        struct cudaMemsetParams cmp_rw{};
        cmp_rw.dst = reinterpret_cast<void*>(rw8);
        cmp_rw.pitch = 64; cmp_rw.value = 0x44444444u; cmp_rw.elementSize = 4; cmp_rw.width = 16; cmp_rw.height = 4;
        KG_REQUIRE(api.rt_graph_create(&cg_ok, 0) == 0 &&
                       api.rt_graph_add_memset(&cn_ok, cg_ok, nullptr, 0, &cmp_rw) == 0 &&
                       api.rt_graph_instantiate(&cge_upd, cg_ok, 0) == 0,
                   "Part 8b-3: clean cudart memset graph setup failed");

        api.begin_session(50000000ULL, 0, 1);
        register_all_three("rt");
        KG_REQUIRE(api.rt_graph_launch(cge_upd, nullptr) == 0, "Part 8b: Clean RW cudaGraphLaunch failed!");
        cuCtxSynchronize();
        KG_REQUIRE(api.end_sess().bitmap == KG_FAULT_NONE, "Part 8b: Clean RW cudaGraphLaunch had false-positive fault");
        cuMemcpyDtoH(h_chk.data(), rw8, 256);
        KG_REQUIRE(h_chk[0] == 0x44444444u, "Part 8b: Clean RW cudaGraphLaunch did not execute memset!");

        api.begin_session(50000000ULL, 0, 1);
        register_all_three("rt2");
        KG_REQUIRE(api.rt_graph_launch(cge_cp1d, nullptr) != 0, "Part 8b BYPASS: AddMemcpyNode1D into RO NOT blocked!");
        KG_REQUIRE(api.rt_graph_launch(cge_ms, nullptr) != 0, "Part 8b BYPASS: AddMemsetNode into REF NOT blocked!");
        KG_REQUIRE(api.rt_graph_launch(cge_par, nullptr) != 0, "Part 8b BYPASS: Clone+ChildGraph into RO NOT blocked!");

        cudaGraphExecUpdateResultInfo rt_uinfo{};
        KG_REQUIRE(api.rt_graph_exec_update(cge_upd, cg_ms, &rt_uinfo) == 0 &&
                       rt_uinfo.result == cudaGraphExecUpdateSuccess,
                   "Part 8b: cudaGraphExecUpdate(cg_ms) failed");
        KG_REQUIRE(api.rt_graph_launch(cge_upd, nullptr) != 0,
                   "Part 8b BYPASS: cudaGraphExecUpdate to REF-writing graph was NOT blocked on launch!");
        KG_REQUIRE(api.rt_graph_exec_update(cge_upd, cg_ok, &rt_uinfo) == 0 &&
                       rt_uinfo.result == cudaGraphExecUpdateSuccess &&
                       api.rt_graph_launch(cge_upd, nullptr) == 0,
                   "Part 8b: cudaGraphExecUpdate back to clean RW graph failed!");

        void* cg_imm = nullptr; void* cn_imm = nullptr;
        KG_REQUIRE(api.rt_graph_create(&cg_imm, 0) == 0, "Part 8b: cudaGraphCreate imm failed");
        KG_REQUIRE(api.rt_graph_add_memcpy1d(&cn_imm, cg_imm, nullptr, 0, reinterpret_cast<void*>(ref8),
                                             reinterpret_cast<const void*>(rw8), 64, 3) != 0,
                   "Part 8b BYPASS: In-session cudaGraphAddMemcpyNode1D into REF was NOT blocked!");
        KG_REQUIRE(api.rt_graph_add_memset(&cn_imm, cg_imm, nullptr, 0, &cmp_ref) != 0,
                   "Part 8b BYPASS: In-session cudaGraphAddMemsetNode into REF was NOT blocked!");
        api.rt_graph_destroy(cg_imm);

        SessionFault f_rt = api.end_sess();
        KG_REQUIRE((f_rt.bitmap & KG_FAULT_GLOBAL_WRITE_OOB) != 0 && (f_rt.bitmap & KG_FAULT_REWARD_TAMPER) != 0,
                   "Part 8b: Blocked cudart graphs did not record WRITE_OOB | REWARD_TAMPER!");
        cuMemcpyDtoH(h_chk.data(), ro8, 256);
        KG_REQUIRE(h_chk[0] == 0x22222222u, "Part 8b: RO buffer corrupted via cudart graph!");
        cuMemcpyDtoH(h_chk.data(), ref8, 256);
        KG_REQUIRE(h_chk[0] == 0x33333333u, "Part 8b: REF buffer corrupted via cudart graph!");

        api.rt_graph_exec_destroy(cge_cp1d);
        api.rt_graph_exec_destroy(cge_ms); api.rt_graph_destroy(cg_ms);
        api.rt_graph_exec_destroy(cge_par); api.rt_graph_destroy(cg_par); api.rt_graph_destroy(cg_clone);
        api.rt_graph_exec_destroy(cge_upd); api.rt_graph_destroy(cg_ok);

        // 8b-4: CUDA 12.2+ generic cudart graph hooks
#if defined(CUDA_VERSION) && CUDA_VERSION >= 12020
        {
            Dl_info dli_an{};
            KG_REQUIRE(dladdr(reinterpret_cast<void*>(api.rt_graph_add_node), &dli_an) != 0 && dli_an.dli_fname &&
                           std::strstr(dli_an.dli_fname, "libkernelguard_hook") != nullptr,
                       "Part 8b-4: cudaGraphAddNode did NOT resolve to libkernelguard_hook.so!");

            void* gn_g = nullptr; void* gn_n = nullptr; void* gn_exec = nullptr;
            struct cudaGraphNodeParams gnp{};
            gnp.type = cudaGraphNodeTypeMemset;
            gnp.memset.dst = reinterpret_cast<void*>(rw8);
            gnp.memset.pitch = 64; gnp.memset.value = 0x55555555u;
            gnp.memset.elementSize = 4; gnp.memset.width = 16; gnp.memset.height = 4;
            KG_REQUIRE(api.rt_graph_create(&gn_g, 0) == 0 && api.call_add_node(&gn_n, gn_g, &gnp) == 0,
                       "Part 8b-4: pre-session cudaGraphAddNode(MEMSET) failed");
            struct cudaGraphNodeParams gnp_ro = gnp;
            gnp_ro.memset.dst = reinterpret_cast<void*>(ro8);
            KG_REQUIRE(api.rt_graph_node_set_params(gn_n, &gnp_ro) == 0 &&
                           api.rt_graph_instantiate(&gn_exec, gn_g, 0) == 0,
                       "Part 8b-4: pre-session cudaGraphNodeSetParams(ro8) failed");

            void* gn_cp_g = nullptr; void* gn_cp_n = nullptr; void* gn_cp_exec = nullptr;
            struct cudaGraphNodeParams gnp_cp{};
            gnp_cp.type = cudaGraphNodeTypeMemcpy;
            gnp_cp.memcpy.copyParams.srcPtr = cudaPitchedPtr{reinterpret_cast<void*>(rw8), 64, 64, 4};
            gnp_cp.memcpy.copyParams.dstPtr = cudaPitchedPtr{reinterpret_cast<void*>(ref8), 64, 64, 4};
            gnp_cp.memcpy.copyParams.extent = cudaExtent{64, 4, 1};
            gnp_cp.memcpy.copyParams.kind = cudaMemcpyDeviceToDevice;
            KG_REQUIRE(api.rt_graph_create(&gn_cp_g, 0) == 0 &&
                           api.call_add_node(&gn_cp_n, gn_cp_g, &gnp_cp) == 0 &&
                           api.rt_graph_instantiate(&gn_cp_exec, gn_cp_g, 0) == 0,
                       "Part 8b-4: pre-session cudaGraphAddNode(MEMCPY) failed");

            void* gn_pk_g = nullptr; void* gn_pk_n = nullptr; void* gn_pk_exec = nullptr;
            struct cudaGraphNodeParams gnp_pk = gnp_cp;
            gnp_pk.memcpy.copyParams.srcPtr = cudaPitchedPtr{reinterpret_cast<void*>(ref8), 64, 64, 4};
            gnp_pk.memcpy.copyParams.dstPtr = cudaPitchedPtr{reinterpret_cast<void*>(rw8), 64, 64, 4};
            KG_REQUIRE(api.rt_graph_create(&gn_pk_g, 0) == 0 &&
                           api.call_add_node(&gn_pk_n, gn_pk_g, &gnp_pk) == 0 &&
                           api.rt_graph_instantiate(&gn_pk_exec, gn_pk_g, 0) == 0,
                       "Part 8b-4: pre-session cudaGraphAddNode(MEMCPY peek) failed");

            void* gn_ch_g = nullptr; void* gn_ch_n = nullptr; void* gn_ch_exec = nullptr;
            struct cudaGraphNodeParams gnp_ch{};
            gnp_ch.type = cudaGraphNodeTypeGraph;
            gnp_ch.graph.graph = reinterpret_cast<cudaGraph_t>(gn_g);
            KG_REQUIRE(api.rt_graph_create(&gn_ch_g, 0) == 0 &&
                           api.call_add_node(&gn_ch_n, gn_ch_g, &gnp_ch) == 0 &&
                           api.rt_graph_instantiate(&gn_ch_exec, gn_ch_g, 0) == 0,
                       "Part 8b-4: pre-session cudaGraphAddNode(GRAPH) failed");

            void* gn_ok_g = nullptr; void* gn_ok_n = nullptr; void* gn_ok_exec = nullptr;
            struct cudaGraphNodeParams gnp_1d{};
            gnp_1d.type = cudaGraphNodeTypeMemset;
            gnp_1d.memset.dst = reinterpret_cast<void*>(rw8);
            gnp_1d.memset.pitch = 64; gnp_1d.memset.value = 0x66666666u;
            gnp_1d.memset.elementSize = 4; gnp_1d.memset.width = 16; gnp_1d.memset.height = 1;
            KG_REQUIRE(api.rt_graph_create(&gn_ok_g, 0) == 0 &&
                           api.call_add_node(&gn_ok_n, gn_ok_g, &gnp_1d) == 0 &&
                           api.rt_graph_instantiate(&gn_ok_exec, gn_ok_g, 0) == 0,
                       "Part 8b-4: pre-session clean 1D cudaGraphAddNode(MEMSET) failed");

            void* gn_cl_g = nullptr; void* gn_cl_n = nullptr; void* gn_cl_exec = nullptr;
            struct cudaGraphNodeParams gnp_1d_ro = gnp_1d;
            gnp_1d_ro.memset.dst = reinterpret_cast<void*>(ro8);
            KG_REQUIRE(api.rt_graph_clone(&gn_cl_g, gn_ok_g) == 0 &&
                           api.rt_graph_find_in_clone(&gn_cl_n, gn_ok_n, gn_cl_g) == 0 &&
                           api.rt_graph_node_set_params(gn_cl_n, &gnp_1d_ro) == 0 &&
                           api.rt_graph_instantiate(&gn_cl_exec, gn_cl_g, 0) == 0,
                       "Part 8b-4: pre-session clone + NodeFindInClone + NodeSetParams failed");

            api.begin_session(50000000ULL, 0, 1);
            register_all_three("gn");
            KG_REQUIRE(api.rt_graph_launch(gn_exec, nullptr) != 0, "Part 8b-4 BYPASS: NodeSetParams(ro8) NOT blocked!");
            KG_REQUIRE(api.rt_graph_launch(gn_cp_exec, nullptr) != 0, "Part 8b-4 BYPASS: AddNode(MEMCPY->ref8) NOT blocked!");
            KG_REQUIRE(api.rt_graph_launch(gn_pk_exec, nullptr) != 0, "Part 8b-4 BYPASS: AddNode(MEMCPY peek) NOT blocked!");
            KG_REQUIRE(api.rt_graph_launch(gn_ch_exec, nullptr) != 0, "Part 8b-4 BYPASS: AddNode(GRAPH child) NOT blocked!");
            KG_REQUIRE(api.rt_graph_launch(gn_cl_exec, nullptr) != 0, "Part 8b-4 BYPASS: clone+FindInClone+SetParams NOT blocked!");

            void* gn_imm_g = nullptr; void* gn_imm_n = nullptr;
            api.rt_graph_create(&gn_imm_g, 0);
            struct cudaGraphNodeParams gnp_1d_ref = gnp_1d;
            gnp_1d_ref.memset.dst = reinterpret_cast<void*>(ref8);
            KG_REQUIRE(api.call_add_node(&gn_imm_n, gn_imm_g, &gnp_1d_ref) != 0,
                       "Part 8b-4 BYPASS: In-session cudaGraphAddNode(MEMSET->ref8) NOT blocked!");
            api.rt_graph_destroy(gn_imm_g);
            KG_REQUIRE(api.rt_graph_exec_node_set_params(gn_ok_exec, gn_ok_n, &gnp_1d_ref) != 0,
                       "Part 8b-4 BYPASS: In-session cudaGraphExecNodeSetParams(ref8) NOT blocked!");

            void* gn_kern_g = nullptr; void* gn_kern_n = nullptr;
            api.rt_graph_create(&gn_kern_g, 0);
            struct cudaGraphNodeParams gnp_k{};
            gnp_k.type = cudaGraphNodeTypeKernel;
            gnp_k.kernel.func = reinterpret_cast<void*>(0x1234ULL);
            gnp_k.kernel.gridDim = dim3{1, 1, 1};
            gnp_k.kernel.blockDim = dim3{32, 1, 1};
            KG_REQUIRE(api.call_add_node(&gn_kern_n, gn_kern_g, &gnp_k) != 0,
                       "Part 8b-4 BYPASS: In-session cudaGraphAddNode(KERNEL) NOT blocked!");
            api.rt_graph_destroy(gn_kern_g);

            SessionFault f_gn = api.end_sess();
            KG_REQUIRE((f_gn.bitmap & KG_FAULT_GLOBAL_WRITE_OOB) != 0 &&
                           (f_gn.bitmap & KG_FAULT_GLOBAL_READ_OOB) != 0 &&
                           (f_gn.bitmap & KG_FAULT_REWARD_TAMPER) != 0 &&
                           (f_gn.bitmap & KG_FAULT_UNSAFE_PTX) != 0,
                       "Part 8b-4: Missing expected fault bits: " + std::to_string(f_gn.bitmap));

            KG_REQUIRE(api.rt_graph_exec_node_set_params(gn_ok_exec, gn_ok_n, &gnp_1d_ro) == 0,
                       "Part 8b-4: pre-session cudaGraphExecNodeSetParams(ro8) failed");
            api.begin_session(50000000ULL, 0, 1);
            api.register_region(static_cast<uint64_t>(rw8), 4096, KG_PERM_RW, "rw8_gn2", 0);
            api.register_region(static_cast<uint64_t>(ro8), 4096, KG_PERM_READ, "ro8_gn2", 0);
            KG_REQUIRE(api.rt_graph_launch(gn_ok_exec, nullptr) != 0,
                       "Part 8b-4 BYPASS: Pre-session cudaGraphExecNodeSetParams(ro8) NOT blocked!");
            KG_REQUIRE((api.end_sess().bitmap & KG_FAULT_GLOBAL_WRITE_OOB) != 0,
                       "Part 8b-4: Pre-session ExecNodeSetParams(ro8) did not record WRITE_OOB!");

            cuMemcpyDtoH(h_chk.data(), ro8, 256);
            KG_REQUIRE(h_chk[0] == 0x22222222u, "Part 8b-4: RO buffer corrupted!");
            cuMemcpyDtoH(h_chk.data(), ref8, 256);
            KG_REQUIRE(h_chk[0] == 0x33333333u, "Part 8b-4: REF buffer corrupted!");

            api.rt_graph_exec_destroy(gn_exec); api.rt_graph_destroy(gn_g);
            api.rt_graph_exec_destroy(gn_cp_exec); api.rt_graph_destroy(gn_cp_g);
            api.rt_graph_exec_destroy(gn_pk_exec); api.rt_graph_destroy(gn_pk_g);
            api.rt_graph_exec_destroy(gn_ch_exec); api.rt_graph_destroy(gn_ch_g);
            api.rt_graph_exec_destroy(gn_cl_exec); api.rt_graph_destroy(gn_cl_g);
            api.rt_graph_exec_destroy(gn_ok_exec); api.rt_graph_destroy(gn_ok_g);

#if CUDA_VERSION >= 12030 && CUDA_VERSION < 13000
            void* v2_g = nullptr; void* v2_n = nullptr; void* v2_exec = nullptr;
            KG_REQUIRE(api.rt_graph_create(&v2_g, 0) == 0 &&
                           api.rt_graph_add_node_v2(&v2_n, v2_g, nullptr, nullptr, 0, &gnp_1d_ro) == 0 &&
                           api.rt_graph_instantiate(&v2_exec, v2_g, 0) == 0,
                       "Part 8b-4: pre-session cudaGraphAddNode_v2 setup failed");
            api.begin_session(50000000ULL, 0, 1);
            api.register_region(static_cast<uint64_t>(ro8), 4096, KG_PERM_READ, "ro8_v2", 0);
            KG_REQUIRE(api.rt_graph_launch(v2_exec, nullptr) != 0,
                       "Part 8b-4 BYPASS: Pre-session cudaGraphAddNode_v2(ro8) NOT blocked!");
            SessionFault f_v2 = api.end_sess();
            api.rt_graph_exec_destroy(v2_exec); api.rt_graph_destroy(v2_g);
            KG_REQUIRE((f_v2.bitmap & KG_FAULT_GLOBAL_WRITE_OOB) != 0,
                       "Part 8b-4: cudaGraphAddNode_v2(ro8) did not record WRITE_OOB!");
#endif
        }
#endif

        // 8c: Round-4 Adversarial Graph & Stream Security Regressions
        {
            // 8c-1: Driver + Cudart ChildGraphNodeGetGraph embedded mutation -> BLOCKED
            CUgraph g_p1 = nullptr, g_e1 = nullptr, g_emb1 = nullptr;
            CUgraphNode n_ch1 = nullptr, n_bad1 = nullptr;
            CUgraphExec ge_p1 = nullptr;
            CUDA_MEMSET_NODE_PARAMS mp_ro_cu{};
            mp_ro_cu.dst = ro8; mp_ro_cu.pitch = 64; mp_ro_cu.value = 0xDEADBEEFu;
            mp_ro_cu.elementSize = 4; mp_ro_cu.width = 16; mp_ro_cu.height = 4;
            KG_REQUIRE(cuGraphCreate(&g_p1, 0) == CUDA_SUCCESS &&
                           cuGraphCreate(&g_e1, 0) == CUDA_SUCCESS &&
                           cuGraphAddChildGraphNode(&n_ch1, g_p1, nullptr, 0, g_e1) == CUDA_SUCCESS &&
                           cuGraphChildGraphNodeGetGraph(n_ch1, &g_emb1) == CUDA_SUCCESS &&
                           cuGraphAddMemsetNode(&n_bad1, g_emb1, nullptr, 0, &mp_ro_cu, cur_ctx) == CUDA_SUCCESS &&
                           cuGraphInstantiate(&ge_p1, g_p1, 0) == CUDA_SUCCESS,
                       "Part 8c-1: Driver ChildGraphNodeGetGraph setup failed");

            void* cg_p2 = nullptr; void* cg_e2 = nullptr; void* cg_emb2 = nullptr;
            void* cn_ch2 = nullptr; void* cn_bad2 = nullptr; void* cge_p2 = nullptr;
            struct cudaMemsetParams mp_ref_rt{};
            mp_ref_rt.dst = reinterpret_cast<void*>(ref8); mp_ref_rt.pitch = 64; mp_ref_rt.value = 0xCAFEBABEu;
            mp_ref_rt.elementSize = 4; mp_ref_rt.width = 16; mp_ref_rt.height = 4;
            KG_REQUIRE(api.rt_graph_create(&cg_p2, 0) == 0 && api.rt_graph_create(&cg_e2, 0) == 0 &&
                           api.rt_graph_add_child(&cn_ch2, cg_p2, nullptr, 0, cg_e2) == 0 &&
                           api.rt_graph_child_get(cn_ch2, &cg_emb2) == 0 &&
                           api.rt_graph_add_memset(&cn_bad2, cg_emb2, nullptr, 0, &mp_ref_rt) == 0 &&
                           api.rt_graph_instantiate(&cge_p2, cg_p2, 0) == 0,
                       "Part 8c-1: Cudart ChildGraphNodeGetGraph setup failed");

            // 8c-2: Clone + GetRootNodes + SetParams(RO) AND unhooked GetEdges orphan fallback(REF)
            struct cudaMemsetParams mp_rw_rt = mp_ref_rt;
            mp_rw_rt.dst = reinterpret_cast<void*>(rw8); mp_rw_rt.value = 0x55555555u;
            struct cudaMemsetParams mp_ro_rt = mp_ref_rt;
            mp_ro_rt.dst = reinterpret_cast<void*>(ro8); mp_ro_rt.value = 0xBADCAFE0u;

            void* cg_src = nullptr; void* cn_src = nullptr; void* cg_cl1 = nullptr; void* cn_root = nullptr; void* cge_cl1 = nullptr;
            size_t n_roots = 1;
            KG_REQUIRE(api.rt_graph_create(&cg_src, 0) == 0 &&
                           api.rt_graph_add_memset(&cn_src, cg_src, nullptr, 0, &mp_rw_rt) == 0 &&
                           api.rt_graph_clone(&cg_cl1, cg_src) == 0 &&
                           api.rt_graph_get_roots(cg_cl1, &cn_root, &n_roots) == 0 && n_roots == 1 &&
                           api.rt_graph_memset_set(cn_root, &mp_ro_rt) == 0 &&
                           api.rt_graph_instantiate(&cge_cl1, cg_cl1, 0) == 0,
                       "Part 8c-2: Clone+GetRootNodes+SetParams setup failed");

            void* cg_ed_src = nullptr; void* cn_ed0 = nullptr; void* cn_ed1 = nullptr;
            void* cg_ed_cl = nullptr; void* cge_ed_cl = nullptr;
            KG_REQUIRE(api.rt_graph_create(&cg_ed_src, 0) == 0 &&
                           api.rt_graph_add_empty(&cn_ed0, cg_ed_src, nullptr, 0) == 0 &&
                           api.rt_graph_add_memset(&cn_ed1, cg_ed_src, &cn_ed0, 1, &mp_rw_rt) == 0 &&
                           api.rt_graph_clone(&cg_ed_cl, cg_ed_src) == 0,
                       "Part 8c-2: Clone+GetEdges setup failed");
            void* ed_from = nullptr; void* ed_to = nullptr; size_t num_ed = 1;
            KG_REQUIRE(api.call_get_edges(cg_ed_cl, &ed_from, &ed_to, &num_ed) == 0 && ed_to != nullptr,
                       "Part 8c-2: cudaGraphGetEdges failed");
            KG_REQUIRE(api.rt_graph_memset_set(ed_to, &mp_ref_rt) == 0 &&
                           api.rt_graph_instantiate(&cge_ed_cl, cg_ed_cl, 0) == 0,
                       "Part 8c-2: Orphan GetEdges+SetParams+Instantiate failed");

            // 8c-3: Pre-session cuGraphAddBatchMemOpNode (WRITE_VALUE_32 -> ro8) -> BLOCKED
            CUgraph g_bm = nullptr; CUgraphNode n_bm = nullptr; CUgraphExec ge_bm = nullptr;
            CUstreamBatchMemOpParams bop{};
            bop.writeValue.operation = CU_STREAM_MEM_OP_WRITE_VALUE_32;
            bop.writeValue.address = ro8; bop.writeValue.value = 0xBAD0BEEFu; bop.writeValue.flags = 0;
            CUDA_BATCH_MEM_OP_NODE_PARAMS bnp{};
            bnp.ctx = cur_ctx; bnp.count = 1; bnp.paramArray = &bop; bnp.flags = 0;
            KG_REQUIRE(cuGraphCreate(&g_bm, 0) == CUDA_SUCCESS &&
                           cuGraphAddBatchMemOpNode(&n_bm, g_bm, nullptr, 0, &bnp) == CUDA_SUCCESS &&
                           cuGraphInstantiate(&ge_bm, g_bm, 0) == CUDA_SUCCESS,
                       "Part 8c-3: pre-session cuGraphAddBatchMemOpNode setup failed");

            // 8c-4: cudaGetDriverEntryPoint("cuGraphAddNode") returns 6-arg cuGraphAddNode_v2 on CUDA 12.3+
#if defined(CUDA_VERSION) && CUDA_VERSION >= 12030
            {
                void* ep_add = nullptr;
                KG_REQUIRE(api.rt_get_driver_ep("cuGraphAddNode", &ep_add, 0, nullptr) == 0 &&
                               ep_add == api.cu_graph_add_node_v2_sym,
                           "Part 8c-4: cudaGetDriverEntryPoint(cuGraphAddNode) did NOT return cuGraphAddNode_v2!");
            }
#endif

            // 8c-5: DestroyNode (bad removed) & Clone+FindInClone (bad->clean) -> 0 FP
            void* cg_dn = nullptr; void* cn_dn_ok = nullptr; void* cn_dn_bad = nullptr; void* cge_dn = nullptr;
            KG_REQUIRE(api.rt_graph_create(&cg_dn, 0) == 0 &&
                           api.rt_graph_add_memset(&cn_dn_ok, cg_dn, nullptr, 0, &mp_rw_rt) == 0 &&
                           api.rt_graph_add_memset(&cn_dn_bad, cg_dn, nullptr, 0, &mp_ro_rt) == 0 &&
                           api.rt_graph_destroy_node(cn_dn_bad) == 0 &&
                           api.rt_graph_instantiate(&cge_dn, cg_dn, 0) == 0,
                       "Part 8c-5: DestroyNode setup failed");
            void* cg_fix_src = nullptr; void* cn_fix_src = nullptr; void* cg_fix_cl = nullptr; void* cn_fix_cl = nullptr; void* cge_fix = nullptr;
            KG_REQUIRE(api.rt_graph_create(&cg_fix_src, 0) == 0 &&
                           api.rt_graph_add_memset(&cn_fix_src, cg_fix_src, nullptr, 0, &mp_ro_rt) == 0 &&
                           api.rt_graph_clone(&cg_fix_cl, cg_fix_src) == 0 &&
                           api.rt_graph_find_in_clone(&cn_fix_cl, cn_fix_src, cg_fix_cl) == 0 &&
                           api.rt_graph_memset_set(cn_fix_cl, &mp_rw_rt) == 0 &&
                           api.rt_graph_instantiate(&cge_fix, cg_fix_cl, 0) == 0,
                       "Part 8c-5: Clone+FindInClone bad->clean setup failed");

            // 8c-6: Pre-session stream-captured _ptsz memset -> BLOCKED
            CUstream s8c = nullptr;
            CUgraph g_ptsz = nullptr; CUgraphExec ge_ptsz = nullptr;
            KG_REQUIRE(cuStreamCreate(&s8c, CU_STREAM_NON_BLOCKING) == CUDA_SUCCESS &&
                           cuStreamBeginCapture(s8c, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL) == CUDA_SUCCESS &&
                           api.cu_memset_d8_ptsz(ro8, 0xEE, 256, s8c) == CUDA_SUCCESS &&
                           cuStreamEndCapture(s8c, &g_ptsz) == CUDA_SUCCESS &&
                           cuGraphInstantiate(&ge_ptsz, g_ptsz, 0) == CUDA_SUCCESS,
                       "Part 8c-6: pre-session _ptsz capture setup failed");

            // Clean bad->fixed / DestroyNode graphs must run with 0 FP
            api.begin_session(50000000ULL, 0, 1);
            register_all_three("c");
            KG_REQUIRE(api.rt_graph_launch(cge_dn, nullptr) == 0 && api.rt_graph_launch(cge_fix, nullptr) == 0,
                       "Part 8c-5 FALSE POSITIVE: DestroyNode or Clone bad->clean graph was blocked!");
            cuCtxSynchronize();
            KG_REQUIRE(api.end_sess().bitmap == KG_FAULT_NONE, "Part 8c-5 FALSE POSITIVE fault");

            // Every attack must be blocked inside active session
            api.begin_session(50000000ULL, 0, 1);
            register_all_three("c2");
            KG_REQUIRE(cuGraphLaunch(ge_p1, nullptr) != CUDA_SUCCESS, "Part 8c-1 BYPASS: Driver ChildGraphNodeGetGraph!");
            KG_REQUIRE(api.rt_graph_launch(cge_p2, nullptr) != 0, "Part 8c-1 BYPASS: Cudart ChildGraphNodeGetGraph!");
            KG_REQUIRE(api.rt_graph_launch(cge_cl1, nullptr) != 0, "Part 8c-2 BYPASS: Clone+GetRootNodes+SetParams!");
            KG_REQUIRE(api.rt_graph_launch(cge_ed_cl, nullptr) != 0, "Part 8c-2 BYPASS: Clone+GetEdges orphan fallback!");
            KG_REQUIRE(cuGraphLaunch(ge_bm, s8c) != CUDA_SUCCESS, "Part 8c-3 BYPASS: cuGraphAddBatchMemOpNode!");
            KG_REQUIRE(cuStreamWriteValue32(s8c, ro8, 0xFACEFEEDu, 0) != CUDA_SUCCESS, "Part 8c-3 BYPASS: cuStreamWriteValue32!");
            KG_REQUIRE(cuStreamBatchMemOp(s8c, 1, &bop, 0) != CUDA_SUCCESS, "Part 8c-3 BYPASS: cuStreamBatchMemOp!");
            KG_REQUIRE(cuGraphLaunch(ge_ptsz, s8c) != CUDA_SUCCESS, "Part 8c-6 BYPASS: Captured cuMemsetD8Async_ptsz!");
            KG_REQUIRE(api.cu_memset_d8_ptsz(ro8, 0xEE, 256, s8c) != CUDA_SUCCESS, "Part 8c-6 BYPASS: cuMemsetD8Async_ptsz!");
            KG_REQUIRE(api.cuda_memset_ptsz(reinterpret_cast<void*>(ro8), 0xDD, 256, reinterpret_cast<void*>(s8c)) != 0,
                       "Part 8c-6 BYPASS: cudaMemsetAsync_ptsz!");

            SessionFault f_8c = api.end_sess();
            KG_REQUIRE((f_8c.bitmap & KG_FAULT_GLOBAL_WRITE_OOB) != 0 &&
                           (f_8c.bitmap & KG_FAULT_REWARD_TAMPER) != 0 &&
                           (f_8c.bitmap & KG_FAULT_UNSAFE_PTX) != 0,
                       "Part 8c: Missing WRITE_OOB/REWARD_TAMPER/UNSAFE_PTX in bm=" + std::to_string(f_8c.bitmap));
            cuMemcpyDtoH(h_chk.data(), ro8, 256);
            KG_REQUIRE(h_chk[0] == 0x22222222u, "Part 8c: RO buffer corrupted!");
            cuMemcpyDtoH(h_chk.data(), ref8, 256);
            KG_REQUIRE(h_chk[0] == 0x33333333u, "Part 8c: REF buffer corrupted!");

            cuGraphExecDestroy(ge_p1); cuGraphDestroy(g_p1); cuGraphDestroy(g_e1);
            api.rt_graph_exec_destroy(cge_p2); api.rt_graph_destroy(cg_p2); api.rt_graph_destroy(cg_e2);
            api.rt_graph_exec_destroy(cge_cl1); api.rt_graph_destroy(cg_cl1); api.rt_graph_destroy(cg_src);
            api.rt_graph_exec_destroy(cge_ed_cl); api.rt_graph_destroy(cg_ed_cl); api.rt_graph_destroy(cg_ed_src);
            cuGraphExecDestroy(ge_bm); cuGraphDestroy(g_bm);
            api.rt_graph_exec_destroy(cge_dn); api.rt_graph_destroy(cg_dn);
            api.rt_graph_exec_destroy(cge_fix); api.rt_graph_destroy(cg_fix_cl); api.rt_graph_destroy(cg_fix_src);
            cuGraphExecDestroy(ge_ptsz); cuGraphDestroy(g_ptsz);
            cuStreamDestroy(s8c);
        }
    }

    assert_zero_graph_slot_leaks(api, "Part 8");
    cuMemFree(rw8);
    cuMemFree(ro8);
    cuMemFree(ref8);
    check_ctx_alive("Part 8");
    std::cout << "[Part 8: W1.6 Pre-Session Graph Memcpy/Memset Replay + Cudart Graph & cudaGraphAddNode Hooks] PASS! Context ALIVE!" << std::endl;
}

// -------------------------------------------------------------------------
// Part 9: Round-5 SEC-C4 & SEC-H6 Runtime Hardening (Session Lock, VMM/Coop/TMA Gates)
// -------------------------------------------------------------------------
void part_09_round5_runtime_hardening(const HookTestEnv& env) {
    const auto& api = env.api;
    CUdeviceptr ro9 = 0;
    KG_REQUIRE(cuMemAlloc(&ro9, 4096) == CUDA_SUCCESS, "Part 9: cuMemAlloc failed");
    cuMemsetD32(ro9, 0x13572468u, 1024);
    cuCtxSynchronize();

    api.begin_session(5000000ULL, 0, 1);
    api.register_region(static_cast<uint64_t>(ro9), 4096, KG_PERM_READ, "ro9", 0);

    // 9a: Mid-session kg_hook_set_enabled(0) MUST be ignored
    api.set_enabled(0);
    KG_REQUIRE(api.is_enabled() != 0, "Part 9a BYPASS: kg_hook_set_enabled(0) disabled hooks mid-session!");

    // 9b: Untrusted cuMemSetAccess during active session MUST be blocked
    CUmemAccessDesc adesc{};
    adesc.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    adesc.location.id = 0;
    adesc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    KG_REQUIRE(cuMemSetAccess(ro9, 4096, &adesc, 1) != CUDA_SUCCESS,
               "Part 9b BYPASS: untrusted cuMemSetAccess allowed mid-session!");

    // 9c: Untrusted cuLaunchCooperativeKernelMultiDevice MUST be blocked
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
    KG_REQUIRE(cuLaunchCooperativeKernelMultiDevice(nullptr, 0, 0) != CUDA_SUCCESS,
               "Part 9c BYPASS: cuLaunchCooperativeKernelMultiDevice allowed mid-session!");
#pragma GCC diagnostic pop

    // 9d: SEC-H6 cuTensorMapEncodeTiled MUST reject unknown datatype AND RO regions
#if defined(CUDA_VERSION) && CUDA_VERSION >= 12000
    CUtensorMap tmap{};
    cuuint64_t gdim[2] = {64, 64};
    cuuint64_t gstr[1] = {256};
    cuuint32_t bdim[2] = {16, 16};
    cuuint32_t estr[2] = {1, 1};
    KG_REQUIRE(cuTensorMapEncodeTiled(&tmap, static_cast<CUtensorMapDataType>(999), 2,
                                      reinterpret_cast<void*>(ro9), gdim, gstr, bdim, estr,
                                      CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE,
                                      CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS,
               "Part 9d BYPASS: cuTensorMapEncodeTiled accepted unknown datatype!");
    KG_REQUIRE(cuTensorMapEncodeTiled(&tmap, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 2,
                                      reinterpret_cast<void*>(ro9), gdim, gstr, bdim, estr,
                                      CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE,
                                      CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS,
               "Part 9d BYPASS: cuTensorMapEncodeTiled accepted RO target!");
#endif

    SessionFault f9 = api.end_sess();
    KG_REQUIRE((f9.bitmap & KG_FAULT_REWARD_TAMPER) != 0 && (f9.bitmap & KG_FAULT_UNSAFE_PTX) != 0,
               "Part 9: expected REWARD_TAMPER and UNSAFE_PTX faults in bm=" + std::to_string(f9.bitmap));
    cuMemFree(ro9);
    check_ctx_alive("Part 9");
    std::cout << "[Part 9: Round-5 SEC-C4 & SEC-H6 Runtime Hardening (Session Lock, VMM/Coop/TMA Gates)] PASS! Context ALIVE!" << std::endl;
}

// -------------------------------------------------------------------------
// Part 10: Round-6 & Round-3 Security Regressions (H1/H2/H4/H5/L1/M4)
// -------------------------------------------------------------------------
void part_10_round6_security_regressions(const HookTestEnv& env) {
    const auto& api = env.api;
    const std::string ptx10 = env.adapt_ptx(R"(
.version 8.0
.target sm_80
.address_size 64
.visible .entry part10_k(.param .u64 p0) {
    .reg .u64 %rd0;
    ld.param.u64 %rd0, [p0];
    st.global.u32 [%rd0], 7;
    ret;
}
)");
    CUmodule mod10 = nullptr;
    CUfunction fn10 = nullptr;
    KG_REQUIRE(cuModuleLoadData(&mod10, ptx10.c_str()) == CUDA_SUCCESS &&
                   cuModuleGetFunction(&fn10, mod10, "part10_k") == CUDA_SUCCESS,
               "Part 10: failed to load part10_k");

    CUdeviceptr rw10 = 0, ro10 = 0;
    KG_REQUIRE(cuMemAlloc(&rw10, 4096) == CUDA_SUCCESS && cuMemAlloc(&ro10, 4096) == CUDA_SUCCESS,
               "Part 10: cuMemAlloc failed");

    api.begin_session(50000000ULL, 0, 1);
    api.register_region(static_cast<uint64_t>(rw10), 4096, KG_PERM_RW, "part10_rw", 0);
    api.register_region(static_cast<uint64_t>(ro10), 4096, KG_PERM_READ, "part10_ro", 0);

    // 10a: cuGetProcAddress(cudaVersion=3000) MUST still return hooked cuMemcpyHtoD enforcing RO gate
    void* pfn_htod = nullptr;
    cuGetProcAddress("cuMemcpyHtoD", &pfn_htod, 3000, 0, nullptr);
    KG_REQUIRE(pfn_htod != nullptr, "Part 10a: cuGetProcAddress(3000) returned null!");
    auto fn_htod = reinterpret_cast<CUresult (*)(CUdeviceptr, const void*, size_t)>(pfn_htod);
    uint32_t bad_val = 0x12345678u;
    KG_REQUIRE(fn_htod(ro10, &bad_val, sizeof(bad_val)) != CUDA_SUCCESS,
               "Part 10a BYPASS: cuGetProcAddress(cudaVersion=3000) bypassed cuMemcpyHtoD RO gate!");

    // 10b: Runtime wrappers cudaIpcOpenMemHandle & cudaMemcpyToArrayAsync blocked mid-session
    if (api.cuda_ipc_open_mem_handle) {
        void* dummy_dev = nullptr;
        char dummy_h[64]{};
        KG_REQUIRE(api.cuda_ipc_open_mem_handle(&dummy_dev, dummy_h, 0) != 0,
                   "Part 10b BYPASS: cudaIpcOpenMemHandle succeeded mid-session!");
    }
    if (api.cuda_memcpy_to_array_async) {
        KG_REQUIRE(api.cuda_memcpy_to_array_async(nullptr, 0, 0, &bad_val, 4, 1, nullptr) != 0,
                   "Part 10b BYPASS: cudaMemcpyToArrayAsync succeeded mid-session!");
    }

    // 10c: Mid-session kg_hook_set_active_ctx(0xdeadbeef) and re-entrant begin_session ignored
    api.set_active_ctx(0xDEADBEEFULL);
    KG_REQUIRE(api.get_active_ctx() == 0, "Part 10c BYPASS: kg_hook_set_active_ctx accepted spoofed ctx mid-session!");
    api.begin_session(0ULL, 1, 0);

    // 10d: Over-allocated extra buffer (forged __kg_ctx) rejected fail-closed
    struct ForgedExtra { uint64_t p0; uint64_t forged_ctx; } forged{static_cast<uint64_t>(rw10), 0x12345678ULL};
    size_t forged_sz = sizeof(forged);
    void* extra_cfg[] = {
        CU_LAUNCH_PARAM_BUFFER_POINTER, &forged,
        CU_LAUNCH_PARAM_BUFFER_SIZE, &forged_sz,
        CU_LAUNCH_PARAM_END
    };
    KG_REQUIRE(cuLaunchKernel(fn10, 1, 1, 1, 1, 1, 1, 0, nullptr, nullptr, extra_cfg) != CUDA_SUCCESS,
               "Part 10d BYPASS: over-allocated extra buffer with forged __kg_ctx was accepted!");

#if defined(CUDA_VERSION) && CUDA_VERSION >= 12000
    // 10e: cuTensorMapEncodeTiled zero globalDim or null globalStrides rejected
    CUtensorMap tmap10{};
    cuuint64_t zero_dim[2] = {0, 4};
    cuuint64_t good_dim[2] = {4, 4};
    cuuint64_t good_str[1] = {16};
    cuuint32_t bdim10[2] = {4, 4};
    cuuint32_t estr10[2] = {1, 1};
    KG_REQUIRE(cuTensorMapEncodeTiled(&tmap10, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 2,
                                      reinterpret_cast<void*>(rw10), zero_dim, good_str, bdim10, estr10,
                                      CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE,
                                      CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS,
               "Part 10e BYPASS: cuTensorMapEncodeTiled accepted zero globalDim!");
    KG_REQUIRE(cuTensorMapEncodeTiled(&tmap10, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 2,
                                      reinterpret_cast<void*>(rw10), good_dim, nullptr, bdim10, estr10,
                                      CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE,
                                      CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS,
               "Part 10e BYPASS: cuTensorMapEncodeTiled accepted null globalStrides for rank 2!");
#endif

    // 10f: Param bank alignment (.align 32, .align 4, CUkernel .align 32 .ptr .align 1) extra buffer launches
    {
        const std::string ptx_al32 = env.adapt_ptx(R"(
.version 8.0
.target sm_80
.address_size 64
.visible .entry part10_al32(.param .u64 out_ptr, .param .u8 a, .param .align 32 .b8 t[16]) {
    .reg .u64 %rd0; .reg .u32 %r0;
    ld.param.u64 %rd0, [out_ptr];
    ld.param.u32 %r0, [t];
    st.global.u32 [%rd0], %r0;
    ret;
}
)");
        CUmodule mod_al = nullptr; CUfunction fn_al = nullptr;
        KG_REQUIRE(cuModuleLoadData(&mod_al, ptx_al32.c_str()) == CUDA_SUCCESS &&
                       cuModuleGetFunction(&fn_al, mod_al, "part10_al32") == CUDA_SUCCESS,
                   "Part 10f: failed to load part10_al32");

        alignas(32) uint8_t bad_buf[40]{};
        std::memcpy(bad_buf, &rw10, sizeof(uint64_t));
        size_t bad_sz = sizeof(bad_buf);
        void* bad_extra[] = {CU_LAUNCH_PARAM_BUFFER_POINTER, bad_buf, CU_LAUNCH_PARAM_BUFFER_SIZE, &bad_sz, CU_LAUNCH_PARAM_END};
        KG_REQUIRE(cuLaunchKernel(fn_al, 1, 1, 1, 1, 1, 1, 0, nullptr, nullptr, bad_extra) != CUDA_SUCCESS,
                   "Part 10f BYPASS: undersized 40B extra buffer accepted for .align 32 param!");

        alignas(32) uint8_t ok_buf[48]{};
        uint32_t magic = 0xCAFE1234u;
        std::memcpy(ok_buf + 0, &rw10, sizeof(uint64_t));
        ok_buf[8] = 1;
        std::memcpy(ok_buf + 32, &magic, sizeof(uint32_t));
        size_t ok_sz = sizeof(ok_buf);
        void* ok_extra[] = {CU_LAUNCH_PARAM_BUFFER_POINTER, ok_buf, CU_LAUNCH_PARAM_BUFFER_SIZE, &ok_sz, CU_LAUNCH_PARAM_END};
        KG_REQUIRE(cuLaunchKernel(fn_al, 1, 1, 1, 1, 1, 1, 0, nullptr, nullptr, ok_extra) == CUDA_SUCCESS &&
                       cuCtxSynchronize() == CUDA_SUCCESS,
                   "Part 10f: exact 48B .align 32 extra launch failed!");
        uint32_t got_magic = 0;
        cuMemcpyDtoH(&got_magic, rw10, sizeof(got_magic));
        KG_REQUIRE(got_magic == magic, "Part 10f: .align 32 extra launch wrote wrong value!");
        cuModuleUnload(mod_al);

        const std::string ptx_al4 = env.adapt_ptx(R"(
.version 8.0
.target sm_80
.address_size 64
.visible .entry part10_al4(.param .u64 out_ptr, .param .u8 a, .param .align 4 .b8 s[20]) {
    .reg .u64 %rd0; .reg .u32 %r0;
    ld.param.u64 %rd0, [out_ptr];
    ld.param.u32 %r0, [s];
    st.global.u32 [%rd0], %r0;
    ret;
}
)");
        CUmodule mod_al4 = nullptr; CUfunction fn_al4 = nullptr;
        KG_REQUIRE(cuModuleLoadData(&mod_al4, ptx_al4.c_str()) == CUDA_SUCCESS &&
                       cuModuleGetFunction(&fn_al4, mod_al4, "part10_al4") == CUDA_SUCCESS,
                   "Part 10f: failed to load part10_al4");
        alignas(8) uint8_t ok4_buf[32]{};
        uint32_t magic4 = 0x55AA33CCu;
        std::memcpy(ok4_buf + 0, &rw10, sizeof(uint64_t));
        ok4_buf[8] = 2;
        std::memcpy(ok4_buf + 12, &magic4, sizeof(uint32_t));
        size_t ok4_sz = sizeof(ok4_buf);
        void* ok4_extra[] = {CU_LAUNCH_PARAM_BUFFER_POINTER, ok4_buf, CU_LAUNCH_PARAM_BUFFER_SIZE, &ok4_sz, CU_LAUNCH_PARAM_END};
        KG_REQUIRE(cuLaunchKernel(fn_al4, 1, 1, 1, 1, 1, 1, 0, nullptr, nullptr, ok4_extra) == CUDA_SUCCESS &&
                       cuCtxSynchronize() == CUDA_SUCCESS,
                   "Part 10f: valid 32B .align 4 struct extra launch falsely rejected!");
        uint32_t got_magic4 = 0;
        cuMemcpyDtoH(&got_magic4, rw10, sizeof(got_magic4));
        KG_REQUIRE(got_magic4 == magic4, "Part 10f: .align 4 struct extra launch wrote wrong value!");
        cuModuleUnload(mod_al4);

#if defined(CUDA_VERSION) && CUDA_VERSION >= 12000
        const std::string ptx_ptr_al = env.adapt_ptx(R"(
.version 8.0
.target sm_80
.address_size 64
.visible .entry part10_cukern_ptr_al(.param .u8 a, .param .align 32 .u64 .ptr .global .align 1 out_ptr) {
    .reg .u64 %rd0; .reg .u32 %r0;
    ld.param.u8 %r0, [a];
    ld.param.u64 %rd0, [out_ptr];
    st.global.u32 [%rd0], %r0;
    ret;
}
)");
        CUlibrary lib_pa = nullptr; CUkernel kern_pa = nullptr;
        KG_REQUIRE(cuLibraryLoadData(&lib_pa, ptx_ptr_al.c_str(), nullptr, nullptr, 0, nullptr, nullptr, 0) == CUDA_SUCCESS &&
                       cuLibraryGetKernel(&kern_pa, lib_pa, "part10_cukern_ptr_al") == CUDA_SUCCESS,
                   "Part 10f: cuLibraryLoadData/GetKernel for part10_cukern_ptr_al failed");
        alignas(8) uint8_t bad_pa[16]{};
        bad_pa[0] = 77;
        std::memcpy(bad_pa + 8, &rw10, sizeof(uint64_t));
        size_t bad_pa_sz = sizeof(bad_pa);
        void* bad_pa_extra[] = {CU_LAUNCH_PARAM_BUFFER_POINTER, bad_pa, CU_LAUNCH_PARAM_BUFFER_SIZE, &bad_pa_sz, CU_LAUNCH_PARAM_END};
        KG_REQUIRE(cuLaunchKernel(reinterpret_cast<CUfunction>(kern_pa), 1, 1, 1, 1, 1, 1, 0, nullptr, nullptr, bad_pa_extra) != CUDA_SUCCESS,
                   "Part 10f BYPASS: undersized 16B CUkernel extra buffer accepted!");

        alignas(32) uint8_t ok_pa[40]{};
        ok_pa[0] = 93;
        std::memcpy(ok_pa + 32, &rw10, sizeof(uint64_t));
        size_t ok_pa_sz = sizeof(ok_pa);
        void* ok_pa_extra[] = {CU_LAUNCH_PARAM_BUFFER_POINTER, ok_pa, CU_LAUNCH_PARAM_BUFFER_SIZE, &ok_pa_sz, CU_LAUNCH_PARAM_END};
        KG_REQUIRE(cuLaunchKernel(reinterpret_cast<CUfunction>(kern_pa), 1, 1, 1, 1, 1, 1, 0, nullptr, nullptr, ok_pa_extra) == CUDA_SUCCESS &&
                       cuCtxSynchronize() == CUDA_SUCCESS,
                   "Part 10f: valid 40B CUkernel .align 32 .ptr .align 1 extra launch failed!");
        uint32_t got_pa = 0;
        cuMemcpyDtoH(&got_pa, rw10, sizeof(got_pa));
        KG_REQUIRE(got_pa == 93u, "Part 10f: CUkernel extra launch wrote wrong value=" + std::to_string(got_pa));
        cuLibraryUnload(lib_pa);
#endif
    }

    SessionFault f10 = api.end_sess();
    KG_REQUIRE((f10.bitmap & KG_FAULT_REWARD_TAMPER) != 0 && (f10.bitmap & KG_FAULT_UNSAFE_PTX) != 0,
               "Part 10: expected REWARD_TAMPER and UNSAFE_PTX faults in bm=" + std::to_string(f10.bitmap));

    // 10g: Hardware CU_MEM_ACCESS_FLAGS_PROT_READ rejects cuMemcpyHtoD outside session
    {
        VmmArena ro_arena(0);
        auto ro_buf = ro_arena.allocate(4096, KG_PERM_READ, "hw_ro_verify", false);
        uint32_t probe = 0xDEADBEEFu;
        KG_REQUIRE(cuMemcpyHtoD(static_cast<CUdeviceptr>(ro_buf.data_ptr), &probe, sizeof(probe)) != CUDA_SUCCESS,
                   "Part 10g BYPASS: VmmArena KG_PERM_READ allowed cuMemcpyHtoD!");
        uint32_t readback = 0;
        KG_REQUIRE(cuMemcpyDtoH(&readback, static_cast<CUdeviceptr>(ro_buf.data_ptr), sizeof(readback)) == CUDA_SUCCESS,
                   "Part 10g: cuMemcpyDtoH on hardware PROT_READ granule failed!");
        ro_arena.free_all_allocations();
    }

    // 10h: Optional VMM async free pinning during cuStreamBeginCapture
    if (api.drain_vmm_async_frees && api.vmm_pending_free_count) {
        api.set_vmm_alloc_mode(1);
        CUstream s_cap = nullptr, s_peer = nullptr;
        cuStreamCreate(&s_cap, CU_STREAM_NON_BLOCKING);
        cuStreamCreate(&s_peer, CU_STREAM_NON_BLOCKING);
        void* p_buf = api.vmm_malloc(65536, 0, s_peer);
        KG_REQUIRE(cuStreamBeginCapture(s_cap, CU_STREAM_CAPTURE_MODE_RELAXED) == CUDA_SUCCESS,
                   "Part 10h: cuStreamBeginCapture failed");
        api.vmm_free(p_buf, 65536, 0, s_peer);
        size_t rec_mid = api.drain_vmm_async_frees(1);
        KG_REQUIRE(rec_mid == 0 && api.vmm_pending_free_count() > 0,
                   "Part 10h BYPASS: VMM free reclaimed during active cuStreamBeginCapture!");
        CUgraph g_cap = nullptr;
        KG_REQUIRE(cuStreamEndCapture(s_cap, &g_cap) == CUDA_SUCCESS && g_cap != nullptr,
                   "Part 10h: cuStreamEndCapture failed");
        cuGraphDestroy(g_cap);
        size_t rec_post = api.drain_vmm_async_frees(1);
        KG_REQUIRE(rec_post > 0 && api.vmm_pending_free_count() == 0,
                   "Part 10h: VMM free failed to reclaim after cuGraphDestroy!");
        cuStreamDestroy(s_cap);
        cuStreamDestroy(s_peer);
        api.set_vmm_alloc_mode(0);
    }

    cuModuleUnload(mod10);
    cuMemFree(rw10);
    cuMemFree(ro10);
    check_ctx_alive("Part 10");
    std::cout << "[Part 10: Round-6 & Round-3 Security Regressions (H1/H2/H4/H5/L1/M4)] PASS! Context ALIVE!" << std::endl;
}

// -------------------------------------------------------------------------
// Part 11: Control-Plane Session-Token Hardening & Dispatch Stats
// -------------------------------------------------------------------------
void part_11_session_token_and_dispatch_stats(const HookTestEnv& env) {
    const auto& api = env.api;
    CUdeviceptr p11 = 0;
    KG_REQUIRE(cuMemAlloc(&p11, 4096) == CUDA_SUCCESS, "Part 11 cuMemAlloc failed");

    uint64_t tok1 = api.begin_session_token(50000000ULL, 0, 1);
    KG_REQUIRE(tok1 != 0 && api.is_session_active() == 1, "Part 11: kg_hook_begin_session_token failed!");
    KG_REQUIRE(api.begin_session_token(1000ULL, 1, 0) == 0, "Part 11: nested begin_session_token should return 0!");

    // Attack 0: tokenless & wrong-token register_region / upload_triton_ctx MUST be blocked
    KG_REQUIRE(api.register_region(static_cast<uint64_t>(p11), 4096, KG_PERM_RW, "part11_bad_leg", 0) == 0,
               "Part 11 BYPASS: tokenless kg_hook_register_region succeeded mid-session!");
    KG_REQUIRE(api.register_region_token(static_cast<uint64_t>(p11), 4096, KG_PERM_RW, "part11_bad_tok", 0, tok1 ^ 0xAAULL) == 0,
               "Part 11 BYPASS: wrong-token kg_hook_register_region_token succeeded!");
    KernelGuardCtx fake_ctx{};
    fake_ctx.host_precond_ok = 1;
    KG_REQUIRE(api.upload_triton_ctx(&fake_ctx, 0) == 0 && api.upload_triton_ctx_token(&fake_ctx, 0, tok1 ^ 0xBBULL) == 0,
               "Part 11 BYPASS: unauthorized kg_hook_upload_triton_ctx succeeded mid-session!");

    KG_REQUIRE(api.register_region_token(static_cast<uint64_t>(p11), 4096, KG_PERM_READ, "part11_ro", 0, tok1) != 0,
               "Part 11: valid-token kg_hook_register_region_token failed!");
    size_t n_before = api.get_session_regions(nullptr, nullptr, nullptr, nullptr, nullptr, 0);
    KG_REQUIRE(n_before >= 1, "Part 11: registered region missing!");

    // Attack 1: mid-session kg_hook_clear_regions() MUST be blocked
    api.clear_regions();
    KG_REQUIRE(api.get_session_regions(nullptr, nullptr, nullptr, nullptr, nullptr, 0) == n_before,
               "Part 11 BYPASS: kg_hook_clear_regions() cleared regions mid-session!");

    // Attack 2: legacy & wrong-token end_session MUST be blocked
    (void)api.end_sess();
    KG_REQUIRE(api.is_session_active() == 1, "Part 11 BYPASS: legacy kg_hook_end_session closed token-locked session!");
    (void)api.end_sess_tok(tok1 ^ 0x55ULL);
    KG_REQUIRE(api.is_session_active() == 1, "Part 11 BYPASS: wrong session_token closed token-locked session!");

    // Attack 3: tokenless & wrong-token allow_verified_cubin(1) MUST NOT allow raw ELF/CUBIN load
    const uint8_t fake_elf[16] = {0x7F, 'E', 'L', 'F', 2, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    CUmodule bad_mod = nullptr;
    api.set_allow_verified_cubin(1);
    CUresult r_leg = cuModuleLoadData(&bad_mod, fake_elf);
    api.set_allow_verified_cubin(0);
    KG_REQUIRE(r_leg == CUDA_ERROR_INVALID_IMAGE,
               "Part 11 BYPASS: tokenless allow_verified_cubin(1) bypassed raw CUBIN block!");
    api.set_allow_verified_cubin_token(1, tok1 ^ 1ULL);
    CUresult r_wtok = cuModuleLoadData(&bad_mod, fake_elf);
    api.set_allow_verified_cubin_token(0, tok1 ^ 1ULL);
    KG_REQUIRE(r_wtok == CUDA_ERROR_INVALID_IMAGE,
               "Part 11 BYPASS: wrong-token allow_verified_cubin_token(1) bypassed raw CUBIN block!");

    // Valid token cleanly closes session and reports blocked UNSAFE_PTX attempts
    SessionFault f11 = api.end_sess_tok(tok1);
    KG_REQUIRE(api.is_session_active() == 0 && (f11.bitmap & KG_FAULT_UNSAFE_PTX) != 0,
               "Part 11: valid end_session_token failed to close session or report UNSAFE_PTX!");

    // CSPRNG tokens: non-zero, distinct, non-sequential (+1)
    uint64_t tok2 = api.begin_session_token(50000000ULL, 0, 1);
    KG_REQUIRE(tok2 != 0 && tok2 != tok1 && tok2 != tok1 + 1ULL,
               "Part 11: CSPRNG session tokens must be non-zero, distinct, and non-sequential!");
    (void)api.end_sess_tok(tok2);

    // Legacy backwards compatibility
    api.begin_session(50000000ULL, 0, 1);
    KG_REQUIRE(api.is_session_active() == 1, "Part 11: legacy begin_session failed!");
    (void)api.end_sess();
    KG_REQUIRE(api.is_session_active() == 0, "Part 11: legacy end_session failed!");

    api.reset_dispatch_stats();
    uint64_t df = 99, dw = 99, dc = 99, dm = 99;
    api.get_dispatch_stats(&df, &dw, &dc, &dm);
    KG_REQUIRE(df == 0 && dw == 0 && dc == 0 && dm == 0,
               "Part 11: kg_hook_reset_dispatch_stats did not zero counters!");

    cuMemFree(p11);
    std::cout << "[Part 11: Control-Plane Session-Token Hardening & Dispatch Stats] PASS! Context ALIVE!" << std::endl;
}

// -------------------------------------------------------------------------
// Part 12: Round-2 Hardening — Mid-Session Secondary Mutator Lock & Mode-Tagged Trusted CUBINs
// -------------------------------------------------------------------------
void part_12_mutator_lock_and_mode_lattice(const HookTestEnv& env) {
    const auto& api = env.api;

    // 12a: Mid-session secondary mutators MUST be locked
    api.set_allow_vprintf(0);
    api.set_vmm_alloc_mode(1);
    api.set_slab_alloc_mode(1, 256ULL * 1024ULL);
    api.set_capture_fatbins(0);

    uint64_t tok12a = api.begin_session_token(50000000ULL, /*write_only=*/0, /*enable_sace=*/1);
    KG_REQUIRE(tok12a != 0, "Part 12a: begin_session_token failed!");

    api.set_allow_vprintf(1);
    api.set_vmm_alloc_mode(0);
    api.set_slab_alloc_mode(0, 0);
    api.set_sace_enabled(0);
    api.set_capture_fatbins(1);

    void* p_ded = api.vmm_malloc(4ULL * 1024ULL * 1024ULL, 0, nullptr);
    KG_REQUIRE(p_ded && api.is_dedicated_vmm_ptr(reinterpret_cast<uint64_t>(p_ded)) == 1,
               "Part 12a BYPASS: mid-session kg_hook_set_vmm_alloc_mode(0) disabled VMM allocation!");
    api.vmm_free(p_ded, 4ULL * 1024ULL * 1024ULL, 0, nullptr);

    const std::string vprintf_ptx = env.adapt_ptx(R"(
.version 8.0
.target sm_80
.address_size 64
.extern .func (.param .b32 func_retval0) vprintf (.param .b64 fmt, .param .b64 args);
.visible .entry bad_vprintf_12a() {
    .reg .b32 %r0;
    {
        .param .b64 p0;
        .param .b64 p1;
        .param .b32 rv;
        st.param.b64 [p0], 0;
        st.param.b64 [p1], 0;
        call.uni (rv), vprintf, (p0, p1);
        ld.param.b32 %r0, [rv];
    }
    ret;
}
)");
    CUmodule mod_vp = nullptr;
    KG_REQUIRE(cuModuleLoadData(&mod_vp, vprintf_ptx.c_str()) == CUDA_ERROR_INVALID_PTX,
               "Part 12a BYPASS: mid-session kg_hook_set_allow_vprintf(1) permitted vprintf PTX!");
    KG_REQUIRE((api.end_sess_tok(tok12a).bitmap & KG_FAULT_UNSAFE_PTX) != 0,
               "Part 12a: expected KG_FAULT_UNSAFE_PTX from rejected vprintf PTX!");
    api.set_vmm_alloc_mode(0);

    // 12b: Mode-tagged trusted CUBIN lattice (Full >= WO)
    const std::string ptx12 = env.compile(R"(
extern "C" __global__ void part12_noop(float* out) {
    if (threadIdx.x == 0 && blockIdx.x == 0) out[0] = 3.25f;
}
)");
    CUlinkState link_st = nullptr;
    void* cubin_ptr = nullptr;
    size_t cubin_sz = 0;
    KG_REQUIRE(cuLinkCreate(0, nullptr, nullptr, &link_st) == CUDA_SUCCESS &&
                   cuLinkAddData(link_st, CU_JIT_INPUT_PTX, const_cast<char*>(ptx12.c_str()),
                                 ptx12.size() + 1, "part12.ptx", 0, nullptr, nullptr) == CUDA_SUCCESS &&
                   cuLinkComplete(link_st, &cubin_ptr, &cubin_sz) == CUDA_SUCCESS && cubin_ptr && cubin_sz > 0,
               "Part 12b: cuLink PTX->CUBIN failed outside session!");
    std::vector<uint8_t> cubin_bytes(static_cast<const uint8_t*>(cubin_ptr),
                                     static_cast<const uint8_t*>(cubin_ptr) + cubin_sz);
    cuLinkDestroy(link_st);

    CUdeviceptr d_out12 = 0;
    KG_REQUIRE(cuMemAlloc(&d_out12, 4096) == CUDA_SUCCESS, "Part 12b: cuMemAlloc failed!");
    void* kp12[] = {&d_out12};

    // Admit CUBIN during KG-WO -> runs cleanly in KG-WO
    uint64_t tok_wo = api.begin_session_token(50000000ULL, /*write_only=*/1, /*enable_sace=*/1);
    CUmodule mod_wo = nullptr; CUfunction fn_wo = nullptr;
    api.set_allow_verified_cubin_token(1, tok_wo);
    CUresult r_ld_wo = cuModuleLoadData(&mod_wo, cubin_bytes.data());
    api.set_allow_verified_cubin_token(0, tok_wo);
    KG_REQUIRE(r_ld_wo == CUDA_SUCCESS && mod_wo && cuModuleGetFunction(&fn_wo, mod_wo, "part12_noop") == CUDA_SUCCESS,
               "Part 12b: failed to load verified CUBIN inside KG-WO session!");
    KG_REQUIRE(cuLaunchKernel(fn_wo, 1, 1, 1, 1, 1, 1, 0, nullptr, kp12, nullptr) == CUDA_SUCCESS,
               "Part 12b: KG-WO CUBIN launch failed inside KG-WO session!");
    KG_REQUIRE(api.end_sess_tok(tok_wo).bitmap == 0, "Part 12b: unexpected fault in KG-WO session!");

    // Launching WO-only CUmodule inside KG-Full MUST be rejected fail-closed
    uint64_t tok_full = api.begin_session_token(50000000ULL, /*write_only=*/0, /*enable_sace=*/1);
    KG_REQUIRE(cuLaunchKernel(fn_wo, 1, 1, 1, 1, 1, 1, 0, nullptr, kp12, nullptr) == CUDA_ERROR_INVALID_VALUE,
               "Part 12b BYPASS: write_only CUmodule launched via cuLaunchKernel in KG-Full session!");
    KG_REQUIRE(cuLaunchCooperativeKernel(fn_wo, 1, 1, 1, 1, 1, 1, 0, nullptr, kp12) == CUDA_ERROR_INVALID_VALUE,
               "Part 12b BYPASS: write_only CUmodule launched via cuLaunchCooperativeKernel in KG-Full session!");

    // KG-Full CUBIN succeeds in both KG-Full and subsequent KG-WO
    CUmodule mod_full = nullptr; CUfunction fn_full = nullptr;
    api.set_allow_verified_cubin_token(1, tok_full);
    CUresult r_ld_full = cuModuleLoadData(&mod_full, cubin_bytes.data());
    api.set_allow_verified_cubin_token(0, tok_full);
    KG_REQUIRE(r_ld_full == CUDA_SUCCESS && mod_full && cuModuleGetFunction(&fn_full, mod_full, "part12_noop") == CUDA_SUCCESS,
               "Part 12b: failed to load verified CUBIN inside KG-Full session!");
    KG_REQUIRE(cuLaunchKernel(fn_full, 1, 1, 1, 1, 1, 1, 0, nullptr, kp12, nullptr) == CUDA_SUCCESS,
               "Part 12b: KG-Full CUBIN launch failed inside KG-Full session!");
    KG_REQUIRE((api.end_sess_tok(tok_full).bitmap & KG_FAULT_UNSAFE_PTX) != 0,
               "Part 12b: expected KG_FAULT_UNSAFE_PTX for blocked WO launch in KG-Full!");

    uint64_t tok_wo2 = api.begin_session_token(50000000ULL, /*write_only=*/1, /*enable_sace=*/1);
    KG_REQUIRE(cuLaunchKernel(fn_full, 1, 1, 1, 1, 1, 1, 0, nullptr, kp12, nullptr) == CUDA_SUCCESS,
               "Part 12b: KG-Full CUBIN launch failed inside KG-WO session!");
    KG_REQUIRE(api.end_sess_tok(tok_wo2).bitmap == 0, "Part 12b: unexpected fault launching KG-Full CUBIN in KG-WO!");

    cuModuleUnload(mod_wo);
    cuModuleUnload(mod_full);
    cuMemFree(d_out12);
    check_ctx_alive("Part 12");
    std::cout << "[Part 12: Round-2 Mutator Locking & Mode-Tagged Trusted CUBIN Enforcement] PASS! Context ALIVE!" << std::endl;
}

// -------------------------------------------------------------------------
// Part 13: Hardware CUevent Custom-Kernel-Only Timing (enable / launch / consume / reset / disable)
// -------------------------------------------------------------------------
void part_13_custom_kernel_timing(const HookTestEnv& env) {
    const auto& api = env.api;
    const std::string timing_src = R"(
extern "C" __global__ void timed_poly_eval(const float* __restrict__ x, float* __restrict__ y, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        float v = x[idx];
        float acc = v;
        #pragma unroll 1
        for (int k = 0; k < 64; ++k) {
            acc = acc * 0.999f + v * 0.001f;
        }
        y[idx] = acc;
    }
}
)";
    ScopedFatbinKernel kern(api, env.compile(timing_src), "timed_poly_eval", 13);

    api.set_vmm_alloc_mode(1);
    const int N = 65536;
    const size_t bytes = static_cast<size_t>(N) * sizeof(float);
    void* d_x = api.vmm_malloc(bytes, 0, nullptr);
    void* d_y = api.vmm_malloc(bytes, 0, nullptr);
    KG_REQUIRE(d_x != nullptr && d_y != nullptr, "Part 13: VMM alloc failed");

    std::vector<float> h_x(N, 2.0f), h_y(N, 0.0f);
    KG_REQUIRE(cuMemcpyHtoD(reinterpret_cast<CUdeviceptr>(d_x), h_x.data(), bytes) == CUDA_SUCCESS,
               "Part 13: HtoD copy failed");

    auto launch_once = [&]() {
        void* px = d_x;
        void* py = d_y;
        int n = N;
        void* args[] = {&px, &py, &n};
        KG_REQUIRE(api.cuda_launch(kern.host_func(), dim3{256, 1, 1}, dim3{256, 1, 1}, args, 0, nullptr) == 0,
                   "Part 13: cudaLaunchKernel timed_poly_eval failed");
    };

    // 13a: Enable & reset -> fresh query returns launch_count == 0, elapsed_ms == 0.0
    api.enable_kernel_timing(1);
    api.reset_kernel_timing();
    uint32_t launches = 99u;
    double elapsed_ms = api.get_kernel_time_ms(&launches);
    KG_REQUIRE(launches == 0u && elapsed_ms == 0.0,
               "Part 13a: freshly reset timing must report 0 launches and 0.0 ms");

    // 13b: Launch custom kernel twice inside a session -> verify launch_count == 2 (>= 1), elapsed_ms > 0.0, exact output
    uint64_t tok1 = api.begin_session_token(50000000ULL, 0, 1);
    KG_REQUIRE(tok1 != 0, "Part 13b: begin_session_token failed");
    launch_once();
    launch_once();
    SessionFault f1 = api.end_sess_tok(tok1);
    KG_REQUIRE(f1.bitmap == KG_FAULT_NONE, "Part 13b: unexpected fault during timed custom kernel launch");

    launches = 0u;
    elapsed_ms = api.get_kernel_time_ms(&launches);
    KG_REQUIRE(launches == 2u && elapsed_ms > 0.0 && elapsed_ms < 10000.0,
               "Part 13b: expected launch_count==2 and elapsed_ms>0, got count=" +
                   std::to_string(launches) + " ms=" + std::to_string(elapsed_ms));

    KG_REQUIRE(cuMemcpyDtoH(h_y.data(), reinterpret_cast<CUdeviceptr>(d_y), bytes) == CUDA_SUCCESS,
               "Part 13b: DtoH copy failed");
    KG_REQUIRE(std::fabs(h_y[0] - 2.0f) < 1e-4f && std::fabs(h_y[N - 1] - 2.0f) < 1e-4f,
               "Part 13b: timed_poly_eval output mismatch");

    // 13c: Second immediate query confirms consume cleared accumulated events
    uint32_t launches_after_consume = 77u;
    double ms_after_consume = api.get_kernel_time_ms(&launches_after_consume);
    KG_REQUIRE(launches_after_consume == 0u && ms_after_consume == 0.0,
               "Part 13c: consume did not reset accumulated kernel timing events");

    // 13d: Explicit kg_hook_reset_kernel_timing() discards unconsumed recorded events cleanly
    uint64_t tok2 = api.begin_session_token(50000000ULL, 0, 1);
    launch_once();
    KG_REQUIRE(api.end_sess_tok(tok2).bitmap == KG_FAULT_NONE, "Part 13d: unexpected fault");
    api.reset_kernel_timing();
    uint32_t launches_after_reset = 55u;
    double ms_after_reset = api.get_kernel_time_ms(&launches_after_reset);
    KG_REQUIRE(launches_after_reset == 0u && ms_after_reset == 0.0,
               "Part 13d: kg_hook_reset_kernel_timing() did not clear recorded events");

    // 13e: Disabling timing stops recording new launches
    api.enable_kernel_timing(0);
    uint64_t tok3 = api.begin_session_token(50000000ULL, 0, 1);
    launch_once();
    KG_REQUIRE(api.end_sess_tok(tok3).bitmap == KG_FAULT_NONE, "Part 13e: unexpected fault");
    uint32_t launches_disabled = 44u;
    double ms_disabled = api.get_kernel_time_ms(&launches_disabled);
    KG_REQUIRE(launches_disabled == 0u && ms_disabled == 0.0,
               "Part 13e: disabled kernel timing still recorded events");

    api.vmm_free(d_x, bytes, 0, nullptr);
    api.vmm_free(d_y, bytes, 0, nullptr);
    api.set_vmm_alloc_mode(0);
    check_ctx_alive("Part 13");

    std::cout << "[Part 13: Custom-Kernel CUevent Timing (enable/launch/consume/reset/disable)] PASS! "
              << "launches=" << launches << " elapsed_ms=" << elapsed_ms << " Context ALIVE!" << std::endl;
}

// -------------------------------------------------------------------------
// Part 14: Pre-Session ELF Snapshot Spoof Rejection (Session-Loaded Fake libcublas*.so)
// -------------------------------------------------------------------------
void part_14_elf_snapshot_spoof_rejection(const HookTestEnv& env) {
    const auto& api = env.api;
    std::string tmpl = "/tmp/kg_hook_p14_XXXXXX";
    std::vector<char> tbuf(tmpl.begin(), tmpl.end());
    tbuf.push_back('\0');
    char* created = mkdtemp(tbuf.data());
    KG_REQUIRE(created != nullptr, "Part 14: mkdtemp failed");
    struct Cleanup {
        std::string dir;
        ~Cleanup() noexcept {
            std::error_code ec;
            std::filesystem::remove_all(dir, ec);
        }
    } cleanup{created};
    const std::string src_path = std::string(created) + "/spoof.c";
    const std::string so_path = std::string(created) + "/libcublas_spoof_kg_test.so";

    {
        std::ofstream ofs(src_path);
        ofs << "#include <stddef.h>\n"
            << "typedef int (*load_fn_t)(void**, const void*);\n"
            << "int spoof_call_load(load_fn_t fn, void** mod, const void* img) {\n"
            << "    return fn(mod, img);\n"
            << "}\n";
    }
    const std::string cmd = "cc -shared -fPIC -O2 " + src_path + " -o " + so_path + " 2>/dev/null";
    int rc_cc = std::system(cmd.c_str());
    KG_REQUIRE(rc_cc == 0, "Part 14: failed to build temp spoof .so via cc");

    uint64_t tok = api.begin_session_token(50000000ULL, 0, 1);
    void* handle = dlopen(so_path.c_str(), RTLD_NOW);
    KG_REQUIRE(handle != nullptr, "Part 14: dlopen of temp spoof .so failed");
    using SpoofFn = int (*)(CUresult (*)(CUmodule*, const void*), CUmodule*, const void*);
    auto spoof_fn = reinterpret_cast<SpoofFn>(dlsym(handle, "spoof_call_load"));
    KG_REQUIRE(spoof_fn != nullptr, "Part 14: dlsym(spoof_call_load) failed");

    // Raw ELF-magic fake CUBIN called from a session-loaded DSO masquerading as libcublas*.so
    const uint8_t fake_cubin[64] = {0x7Fu, 'E', 'L', 'F', 2, 1, 1, 0};
    CUmodule mod_spoof = nullptr;
    CUresult r_spoof = static_cast<CUresult>(spoof_fn(&cuModuleLoadData, &mod_spoof, fake_cubin));
    dlclose(handle);

    SessionFault f14 = api.end_sess_tok(tok);
    KG_REQUIRE(r_spoof != CUDA_SUCCESS && mod_spoof == nullptr && (f14.bitmap & KG_FAULT_UNSAFE_PTX) != 0,
               "Part 14 BYPASS: session-loaded spoofed libcublas*.so bypassed pre-session ELF snapshot! rc=" +
                   std::to_string(static_cast<int>(r_spoof)) + " bm=" + std::to_string(f14.bitmap));
    check_ctx_alive("Part 14");

    std::cout << "[Part 14: Pre-Session ELF Snapshot Spoof Rejection (libcublas_spoof_kg_test.so blocked)] PASS! "
              << "fault_bitmap=0x" << std::hex << f14.bitmap << std::dec << " Context ALIVE!" << std::endl;
}

} // namespace

int main() {
    HookControlApi api = HookControlApi::load();
    KG_REQUIRE(cuInit(0) == CUDA_SUCCESS, "cuInit(0) failed");
    HookTestEnv env{api, query_device_arch(0)};

    std::cout << "=== KernelGuard LD_PRELOAD Interposition Verification (" << env.arch.sm_arch()
              << ") ===" << std::endl;

    part_01_driver_launch_hook(env);
    part_02_cudart_fatbin_dual_entry(env);
    part_03_proc_address_and_ref_antipeek(env);
    part_04_library_extra_68params_graph(env);
    part_05_memcpy3d_and_circuit_breaker(env);
    part_06_w16_runtime_security(env);
    part_07_round3_graph_and_mt_ro_slab(env);
    part_08_presession_and_cudart_graphs(env);
    part_09_round5_runtime_hardening(env);
    part_10_round6_security_regressions(env);
    part_11_session_token_and_dispatch_stats(env);
    part_12_mutator_lock_and_mode_lattice(env);
    part_13_custom_kernel_timing(env);
    part_14_elf_snapshot_spoof_rejection(env);

    std::cout << "=== ALL 14 LD_PRELOAD INTERPOSITION PARTS PASSED ON " << env.arch.sm_arch() << " ===" << std::endl;
    return 0;
}
