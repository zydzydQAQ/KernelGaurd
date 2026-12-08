#include "kernelguard/abi.hpp"
#include "kernelguard/driver_hook.hpp"
#include "kernelguard/vmm_arena.hpp"

#include <cuda.h>
#include <dlfcn.h>
#include <nvrtc.h>
#include <vector_types.h>
#include <driver_types.h>

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using namespace kernelguard;

static std::string nvrtc_ptx(const std::string& src) {
    nvrtcProgram prog;
    nvrtcCreateProgram(&prog, src.c_str(), "hook_test.cu", 0, nullptr, nullptr);
    const char* opts[] = {"--gpu-architecture=compute_80"};
    if (nvrtcCompileProgram(prog, 1, opts) != NVRTC_SUCCESS) {
        throw std::runtime_error("NVRTC failed");
    }
    size_t sz = 0;
    nvrtcGetPTXSize(prog, &sz);
    std::string ptx(sz, '\0');
    nvrtcGetPTX(prog, &ptx[0]);
    nvrtcDestroyProgram(&prog);
    while (!ptx.empty() && ptx.back() == '\0') ptx.pop_back();
    return ptx;
}

static std::vector<uint8_t> wrap_ptx_as_fatbin(const std::string& ptx) {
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

int main() {
    auto set_ctx = reinterpret_cast<void (*)(uint64_t)>(dlsym(RTLD_DEFAULT, "kg_hook_set_active_ctx"));
    auto get_mods = reinterpret_cast<uint64_t (*)()>(dlsym(RTLD_DEFAULT, "kg_hook_get_rewritten_module_count"));
    auto get_launches = reinterpret_cast<uint64_t (*)()>(dlsym(RTLD_DEFAULT, "kg_hook_get_intercepted_launch_count"));
    if (!set_ctx || !get_mods || !get_launches) {
        throw std::runtime_error("libkernelguard_hook.so not loaded via LD_PRELOAD!");
    }

    // -------------------------------------------------------------------------
    // Part 1: Transparent CUDA Driver API Interception (cuModuleLoadData + cuLaunchKernel)
    // -------------------------------------------------------------------------
    {
        VmmArena arena(0, true);
        arena.init();
        arena.prewarm_pool(8);

        const std::string src = R"(
extern "C" __global__ void transparent_oob(float* out, int N, int stride) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    out[(long long)idx * stride] = 123.0f;
}
)";
        std::string raw_ptx = nvrtc_ptx(src);

        CUmodule mod = nullptr;
        if (cuModuleLoadData(&mod, raw_ptx.c_str()) != CUDA_SUCCESS) {
            throw std::runtime_error("cuModuleLoadData failed");
        }
        CUfunction fn = nullptr;
        if (cuModuleGetFunction(&fn, mod, "transparent_oob") != CUDA_SUCCESS) {
            throw std::runtime_error("cuModuleGetFunction failed");
        }

        auto out = arena.allocate(4096, KG_PERM_RW, "out");
        KernelGuardCtx hctx{};
        arena.build_ctx(hctx, 50000000ULL, 0, KG_DEFAULT_STRIDE_MASK, {});
        uint64_t dctx = arena.acquire_device_ctx_slot();
        arena.upload_ctx(dctx, hctx);

        set_ctx(dctx);
        uint64_t po = out.data_ptr;
        int n = 1024, stride = 1048576; // 4 MiB stride -> hits unmapped VMM guard page!
        void* orig_params[] = {&po, &n, &stride};
        if (cuLaunchKernel(fn, 2, 1, 1, 128, 1, 1, 0, nullptr, orig_params, nullptr) != CUDA_SUCCESS) {
            throw std::runtime_error("cuLaunchKernel failed");
        }
        set_ctx(0);

        if (cuCtxSynchronize() != CUDA_SUCCESS) {
            throw std::runtime_error("CUDA Context DIED! Transparent hook failed!");
        }

        KernelGuardCtx res{};
        arena.download_ctx_header(dctx, res);
        if ((res.fault_bitmap & KG_FAULT_GLOBAL_WRITE_OOB) == 0) {
            throw std::runtime_error("Transparent LD_PRELOAD hook did not catch OOB write!");
        }

        std::cout << "[Part 1: Driver cuLaunchKernel Hook] PASS! rewritten_mods=" << get_mods()
                  << " intercepted_launches=" << get_launches()
                  << " fault_bitmap=0x" << std::hex << res.fault_bitmap << std::dec << std::endl;

        cuModuleUnload(mod);
        arena.free_all_allocations();
    }

    // -------------------------------------------------------------------------
    // Part 2: Transparent CUDA Runtime Session (cudart fatbin + Dual-Entry SACE + Misaligned Fallback)
    // -------------------------------------------------------------------------
    {
        auto reg_fb = reinterpret_cast<void** (*)(void*)>(dlsym(RTLD_DEFAULT, "__cudaRegisterFatBinary"));
        auto unreg_fb = reinterpret_cast<void (*)(void**)>(dlsym(RTLD_DEFAULT, "__cudaUnregisterFatBinary"));
        auto reg_fn = reinterpret_cast<void (*)(void**, const char*, char*, const char*, int, void*, void*, void*, void*, int*)>(
            dlsym(RTLD_DEFAULT, "__cudaRegisterFunction"));
        auto cudart_launch = reinterpret_cast<int (*)(const void*, dim3, dim3, void**, size_t, void*)>(
            dlsym(RTLD_DEFAULT, "cudaLaunchKernel"));
        auto set_cap = reinterpret_cast<void (*)(int)>(dlsym(RTLD_DEFAULT, "kg_hook_set_capture_fatbins"));
        auto set_vmm = reinterpret_cast<void (*)(int)>(dlsym(RTLD_DEFAULT, "kg_hook_set_vmm_alloc_mode"));
        auto begin_sess = reinterpret_cast<void (*)(uint64_t, int, int)>(dlsym(RTLD_DEFAULT, "kg_hook_begin_session"));
        auto end_sess = reinterpret_cast<uint32_t (*)(uint32_t*, uint64_t*, uint32_t*)>(dlsym(RTLD_DEFAULT, "kg_hook_end_session"));
        auto vmm_malloc = reinterpret_cast<void* (*)(size_t, int, void*)>(dlsym(RTLD_DEFAULT, "kg_vmm_pluggable_malloc"));
        auto vmm_free = reinterpret_cast<void (*)(void*, size_t, int, void*)>(dlsym(RTLD_DEFAULT, "kg_vmm_pluggable_free"));

        const std::string vec4_src = R"(
extern "C" __global__ void vec4_copy(const float4* __restrict__ in, float4* __restrict__ out, int nVec) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < nVec) {
        out[idx] = in[idx];
    }
}
)";
        auto fb_raw = wrap_ptx_as_fatbin(nvrtc_ptx(vec4_src));
        struct FatBinWrapper {
            uint32_t magic;
            uint32_t version;
            const void* data;
            void* filename_or_fatbins;
        } wrapper{0x466243B1u, 1u, fb_raw.data(), nullptr};

        const int dummy_host_stub = 7;
        set_cap(1);
        void** fb_handle = reg_fb(&wrapper);
        char dev_name[] = "vec4_copy";
        reg_fn(fb_handle, reinterpret_cast<const char*>(&dummy_host_stub), dev_name, "vec4_copy", -1,
               nullptr, nullptr, nullptr, nullptr, nullptr);
        set_cap(0);

        set_vmm(1);
        void* d_in = vmm_malloc(4096, 0, nullptr);
        void* d_out = vmm_malloc(4096, 0, nullptr);
        std::vector<float> h_in(256, 5.5f), h_out(256, 0.0f);
        cuMemcpyHtoD(reinterpret_cast<CUdeviceptr>(d_in), h_in.data(), h_in.size() * sizeof(float));

        // 2a: Aligned 16B launch -> executes SACE fast entry cleanly!
        begin_sess(50000000ULL, 0, 1);
        void* p_in = d_in;
        void* p_out = d_out;
        int n_vec = 64; // 64 * 16B = 1024B
        void* args_ok[] = {&p_in, &p_out, &n_vec};
        if (cudart_launch(&dummy_host_stub, dim3{1, 1, 1}, dim3{64, 1, 1}, args_ok, 0, nullptr) != 0) {
            throw std::runtime_error("aligned cudaLaunchKernel failed");
        }
        uint32_t fc = 0, fpc = 0;
        uint64_t faddr = 0;
        uint32_t bm = end_sess(&fc, &faddr, &fpc);
        if (bm != KG_FAULT_NONE) {
            throw std::runtime_error("unexpected fault on aligned vec4_copy launch");
        }
        cuMemcpyDtoH(h_out.data(), reinterpret_cast<CUdeviceptr>(d_out), h_out.size() * sizeof(float));
        if (std::fabs(h_out[0] - 5.5f) > 1e-4f || std::fabs(h_out[255] - 5.5f) > 1e-4f) {
            throw std::runtime_error("aligned vec4_copy output mismatch");
        }

        // 2b: Misaligned (+4B) float4 pointer -> LaunchPlanner routes to vec4_copy__kg_checked,
        // catching misaligned ld.global.v4.f32 WITHOUT killing the CUDA context!
        begin_sess(50000000ULL, 0, 1);
        void* p_mis = reinterpret_cast<void*>(reinterpret_cast<uintptr_t>(d_in) + 4);
        void* args_mis[] = {&p_mis, &p_out, &n_vec};
        if (cudart_launch(&dummy_host_stub, dim3{1, 1, 1}, dim3{64, 1, 1}, args_mis, 0, nullptr) != 0) {
            throw std::runtime_error("misaligned cudaLaunchKernel failed");
        }
        bm = end_sess(&fc, &faddr, &fpc);
        if (cuCtxSynchronize() != CUDA_SUCCESS) {
            throw std::runtime_error("CUDA Context DIED on misaligned float4 launch!");
        }
        if ((bm & KG_FAULT_GLOBAL_READ_OOB) == 0) {
            throw std::runtime_error("misaligned float4 read was NOT caught by checked fallback!");
        }

        vmm_free(d_in, 4096, 0, nullptr);
        vmm_free(d_out, 4096, 0, nullptr);
        set_vmm(0);
        if (fb_handle) unreg_fb(fb_handle);

        std::cout << "[Part 2: Cudart Fatbin + Dual-Entry SACE + Misaligned Fallback] PASS! fault_bitmap=0x"
                  << std::hex << bm << std::dec << " fault_count=" << fc << " Context ALIVE!" << std::endl;
    }

    // -------------------------------------------------------------------------
    // Part 3: cuGetProcAddress Interposition + Driver DtoH Ref Anti-Peek + HW PROT_NONE Ref Copy
    // -------------------------------------------------------------------------
    {
        auto begin_sess = reinterpret_cast<void (*)(uint64_t, int, int)>(dlsym(RTLD_DEFAULT, "kg_hook_begin_session"));
        auto end_sess = reinterpret_cast<uint32_t (*)(uint32_t*, uint64_t*, uint32_t*)>(dlsym(RTLD_DEFAULT, "kg_hook_end_session"));
        auto alloc_ref = reinterpret_cast<uint64_t (*)(uint64_t, size_t, const char*)>(dlsym(RTLD_DEFAULT, "kg_hook_alloc_ref_copy"));
        auto hook_launch_sym = dlsym(RTLD_DEFAULT, "cuLaunchKernel");

        void* resolved_pfn = nullptr;
        CUdriverProcAddressQueryResult status{};
        CUresult gr = cuGetProcAddress("cuLaunchKernel", &resolved_pfn, 12000, CU_GET_PROC_ADDRESS_DEFAULT, &status);
        if (gr != CUDA_SUCCESS || resolved_pfn != hook_launch_sym) {
            throw std::runtime_error("cuGetProcAddress('cuLaunchKernel') did NOT return interposed KernelGuard hook!");
        }

        // Allocate a real GPU source tensor, copy into HW-PROT_NONE VMM ref page, and verify cuMemcpyDtoH is BLOCKED!
        CUdeviceptr src_dev = 0;
        if (cuMemAlloc(&src_dev, 4096) != CUDA_SUCCESS) {
            throw std::runtime_error("cuMemAlloc failed");
        }
        std::vector<float> secret(1024, 9.876f);
        cuMemcpyHtoD(src_dev, secret.data(), 4096);

        begin_sess(50000000ULL, 0, 1);
        uint64_t hw_ref_ptr = alloc_ref(static_cast<uint64_t>(src_dev), 4096, "hw_locked_ref");
        if (hw_ref_ptr == 0) {
            throw std::runtime_error("kg_hook_alloc_ref_copy returned 0");
        }
        std::vector<float> stolen(1024, 0.0f);
        CUresult peek_rc = cuMemcpyDtoH(stolen.data(), static_cast<CUdeviceptr>(hw_ref_ptr), 4096);
        if (peek_rc == CUDA_SUCCESS) {
            throw std::runtime_error("cuMemcpyDtoH peek of protected HW-locked ref tensor was NOT blocked!");
        }
        uint32_t fc = 0, fpc = 0;
        uint64_t faddr = 0;
        uint32_t bm = end_sess(&fc, &faddr, &fpc);
        if ((bm & KG_FAULT_REWARD_TAMPER) == 0 || (bm & KG_FAULT_GLOBAL_READ_OOB) == 0) {
            throw std::runtime_error("Blocked cuMemcpyDtoH ref peek did not record REWARD_TAMPER + GLOBAL_READ_OOB!");
        }
        if (cuCtxSynchronize() != CUDA_SUCCESS) {
            throw std::runtime_error("CUDA Context DIED after Part 3!");
        }
        cuMemFree(src_dev);
        std::cout << "[Part 3: cuGetProcAddress + Driver DtoH Ref Anti-Peek + HW PROT_NONE Ref] PASS! fault_bitmap=0x"
                  << std::hex << bm << std::dec << " Context ALIVE!" << std::endl;
    }

    // -------------------------------------------------------------------------
    // Part 4: CUDA 12+ cuLibraryLoadData + cuLaunchKernel extra buffer + >= 63 params + cuGraphAddKernelNode
    // -------------------------------------------------------------------------
    {
        auto begin_sess = reinterpret_cast<void (*)(uint64_t, int, int)>(dlsym(RTLD_DEFAULT, "kg_hook_begin_session"));
        auto reg_region = reinterpret_cast<uint64_t (*)(uint64_t, size_t, uint32_t, const char*, int)>(
            dlsym(RTLD_DEFAULT, "kg_hook_register_region"));
        auto end_sess = reinterpret_cast<uint32_t (*)(uint32_t*, uint64_t*, uint32_t*)>(
            dlsym(RTLD_DEFAULT, "kg_hook_end_session"));

        const std::string src_lib = R"(
extern "C" __global__ void lib_oob(float* out, int off) {
    if (threadIdx.x == 0) out[off] = 99.0f;
}
)";
        std::string ptx_lib = nvrtc_ptx(src_lib);

        // 4a) cuLibraryLoadData + cuLibraryGetKernel + cuKernelGetFunction + extra buffer launch!
        CUlibrary lib_h = nullptr;
        if (cuLibraryLoadData(&lib_h, ptx_lib.c_str(), nullptr, nullptr, 0, nullptr, nullptr, 0) != CUDA_SUCCESS) {
            throw std::runtime_error("cuLibraryLoadData failed");
        }
        CUkernel kern_h = nullptr;
        if (cuLibraryGetKernel(&kern_h, lib_h, "lib_oob") != CUDA_SUCCESS) {
            throw std::runtime_error("cuLibraryGetKernel failed");
        }
        CUfunction fn_h = nullptr;
        if (cuKernelGetFunction(&fn_h, kern_h) != CUDA_SUCCESS) {
            throw std::runtime_error("cuKernelGetFunction failed");
        }

        CUdeviceptr dev_buf = 0;
        if (cuMemAlloc(&dev_buf, 256) != CUDA_SUCCESS) {
            throw std::runtime_error("cuMemAlloc failed");
        }

        set_ctx(0);
        begin_sess(50000000ULL, 0, 1);
        reg_region(static_cast<uint64_t>(dev_buf), 256, KG_PERM_RW, "lib_buf", 0);

        // Launch via CU_LAUNCH_PARAM_BUFFER_POINTER (`extra` buffer) with OOB offset=100 (> 64 floats)!
        struct { uint64_t ptr; int off; } arg_buf{static_cast<uint64_t>(dev_buf), 100};
        size_t arg_sz = sizeof(arg_buf);
        void* extra_cfg[] = {
            CU_LAUNCH_PARAM_BUFFER_POINTER, &arg_buf,
            CU_LAUNCH_PARAM_BUFFER_SIZE, &arg_sz,
            CU_LAUNCH_PARAM_END
        };
        if (cuLaunchKernel(fn_h, 1, 1, 1, 32, 1, 1, 0, nullptr, nullptr, extra_cfg) != CUDA_SUCCESS) {
            throw std::runtime_error("cuLaunchKernel extra buffer launch failed");
        }
        uint32_t fc = 0, fpc = 0;
        uint64_t faddr = 0;
        uint32_t bm = end_sess(&fc, &faddr, &fpc);
        if ((bm & KG_FAULT_GLOBAL_WRITE_OOB) == 0) {
            throw std::runtime_error("cuLibraryLoadData + extra buffer OOB was NOT caught!");
        }
        if (cuCtxSynchronize() != CUDA_SUCCESS) {
            throw std::runtime_error("Context DIED after cuLibraryLoadData + extra buffer OOB!");
        }
        cuLibraryUnload(lib_h);

        // 4b) >= 63 parameters (68 params) dynamic buffer launch!
        std::string src_68 = "extern \"C\" __global__ void k68(float* out";
        for (int i = 0; i < 67; ++i) src_68 += ", int p" + std::to_string(i);
        src_68 += ") { if (threadIdx.x == 0) out[p66] = (float)p0; }\n";
        std::string ptx_68 = nvrtc_ptx(src_68);
        CUmodule mod68 = nullptr;
        if (cuModuleLoadData(&mod68, ptx_68.c_str()) != CUDA_SUCCESS) {
            throw std::runtime_error("cuModuleLoadData k68 failed");
        }
        CUfunction fn68 = nullptr;
        if (cuModuleGetFunction(&fn68, mod68, "k68") != CUDA_SUCCESS) {
            throw std::runtime_error("cuModuleGetFunction k68 failed");
        }
        begin_sess(50000000ULL, 0, 1);
        reg_region(static_cast<uint64_t>(dev_buf), 256, KG_PERM_RW, "buf68", 0);
        uint64_t p_out = static_cast<uint64_t>(dev_buf);
        std::vector<int> ivals(67, 1);
        ivals[66] = 128; // OOB write at float[128] (512 >= 256)!
        std::vector<void*> kp68(68);
        kp68[0] = &p_out;
        for (int i = 0; i < 67; ++i) kp68[i + 1] = &ivals[i];
        if (cuLaunchKernel(fn68, 1, 1, 1, 32, 1, 1, 0, nullptr, kp68.data(), nullptr) != CUDA_SUCCESS) {
            throw std::runtime_error("cuLaunchKernel 68 params failed");
        }
        fc = 0; fpc = 0; faddr = 0;
        bm = end_sess(&fc, &faddr, &fpc);
        if ((bm & KG_FAULT_GLOBAL_WRITE_OOB) == 0) {
            throw std::runtime_error("68-param kernel OOB was NOT caught!");
        }

        // 4c) cuGraphAddKernelNode + cuGraphLaunch catches OOB on rewritten function!
        begin_sess(50000000ULL, 0, 1);
        reg_region(static_cast<uint64_t>(dev_buf), 256, KG_PERM_RW, "buf_g", 0);
        CUgraph graph = nullptr;
        CUgraphNode node = nullptr;
        if (cuGraphCreate(&graph, 0) != CUDA_SUCCESS) {
            throw std::runtime_error("cuGraphCreate failed");
        }
        CUDA_KERNEL_NODE_PARAMS np{};
        np.func = fn68;
        np.gridDimX = 1; np.gridDimY = 1; np.gridDimZ = 1;
        np.blockDimX = 32; np.blockDimY = 1; np.blockDimZ = 1;
        np.sharedMemBytes = 0;
        np.kernelParams = kp68.data();
        np.extra = nullptr;
        if (cuGraphAddKernelNode(&node, graph, nullptr, 0, &np) != CUDA_SUCCESS) {
            throw std::runtime_error("cuGraphAddKernelNode failed");
        }
        CUgraphExec gexec = nullptr;
        if (cuGraphInstantiate(&gexec, graph, 0) != CUDA_SUCCESS) {
            throw std::runtime_error("cuGraphInstantiate failed");
        }
        if (cuGraphLaunch(gexec, nullptr) != CUDA_SUCCESS) {
            throw std::runtime_error("cuGraphLaunch failed");
        }
        fc = 0; fpc = 0; faddr = 0;
        bm = end_sess(&fc, &faddr, &fpc);
        if ((bm & KG_FAULT_GLOBAL_WRITE_OOB) == 0) {
            throw std::runtime_error("cuGraphAddKernelNode + cuGraphLaunch OOB was NOT caught!");
        }
        cuGraphExecDestroy(gexec);
        cuGraphDestroy(graph);
        cuModuleUnload(mod68);
        cuMemFree(dev_buf);
        if (cuCtxSynchronize() != CUDA_SUCCESS) {
            throw std::runtime_error("CUDA Context DIED after Part 4!");
        }
        std::cout << "[Part 4: cuLibraryLoadData + extra buffer + 68-param + cuGraphAddKernelNode] PASS! fault_bitmap=0x"
                  << std::hex << bm << std::dec << " Context ALIVE!" << std::endl;
    }

    // -------------------------------------------------------------------------
    // Part 5: cuMemcpy3D 3D-offset anti-tamper + First-TIMEOUT Session Circuit Breaker
    // -------------------------------------------------------------------------
    {
        auto begin_sess = reinterpret_cast<void (*)(uint64_t, int, int)>(dlsym(RTLD_DEFAULT, "kg_hook_begin_session"));
        auto end_sess = reinterpret_cast<uint32_t (*)(uint32_t*, uint64_t*, uint32_t*)>(dlsym(RTLD_DEFAULT, "kg_hook_end_session"));
        auto reg_region = reinterpret_cast<uint64_t (*)(uint64_t, size_t, uint32_t, const char*, int)>(
            dlsym(RTLD_DEFAULT, "kg_hook_register_region"));
        auto is_cb = reinterpret_cast<int (*)()>(dlsym(RTLD_DEFAULT, "kg_hook_is_circuit_broken"));
        if (!begin_sess || !end_sess || !reg_region || !is_cb) {
            throw std::runtime_error("Missing Part 5 hook symbols");
        }

        // 5a) cuMemcpy3D with dstZ / dstY / dstXInBytes pushing into adjacent protected region MUST be blocked!
        CUdeviceptr raw_pair = 0;
        if (cuMemAlloc(&raw_pair, 8192) != CUDA_SUCCESS) {
            throw std::runtime_error("cuMemAlloc failed in Part 5a");
        }
        uint64_t rw_base = static_cast<uint64_t>(raw_pair);
        uint64_t ref_base = rw_base + 4096;
        std::vector<uint8_t> hsrc(64, 0xAB);

        begin_sess(20000000ULL, 0, 1);
        reg_region(rw_base, 4096, KG_PERM_RW, "rw_3d", 0);
        reg_region(ref_base, 4096, KG_PERM_NONE, "ref_3d", 1);

        // Valid 3D write inside [rw_base, rw_base+4096)
        CUDA_MEMCPY3D ok3d{};
        ok3d.srcMemoryType = CU_MEMORYTYPE_HOST;
        ok3d.srcHost = hsrc.data();
        ok3d.srcPitch = 64;
        ok3d.srcHeight = 1;
        ok3d.dstMemoryType = CU_MEMORYTYPE_DEVICE;
        ok3d.dstDevice = static_cast<CUdeviceptr>(rw_base);
        ok3d.dstPitch = 64;
        ok3d.dstHeight = 64; // plane = 4096 bytes
        ok3d.dstXInBytes = 0;
        ok3d.dstY = 0;
        ok3d.dstZ = 0;
        ok3d.WidthInBytes = 64;
        ok3d.Height = 1;
        ok3d.Depth = 1;
        if (cuMemcpy3D(&ok3d) != CUDA_SUCCESS) {
            throw std::runtime_error("Valid cuMemcpy3D at dstZ=0 was falsely blocked!");
        }

        // Attack: identical Width/Height/Depth=64x1x1, but dstZ=1 lands directly on ref_base (rw_base + 4096)!
        CUDA_MEMCPY3D bad3d = ok3d;
        bad3d.dstZ = 1;
        CUresult bad_rc = cuMemcpy3D(&bad3d);
        if (bad_rc == CUDA_SUCCESS) {
            throw std::runtime_error("cuMemcpy3D with dstZ=1 into ref_base was NOT blocked!");
        }
        uint32_t fc = 0, fpc = 0;
        uint64_t faddr = 0;
        uint32_t bm = end_sess(&fc, &faddr, &fpc);
        if ((bm & KG_FAULT_REWARD_TAMPER) == 0 || (bm & KG_FAULT_GLOBAL_WRITE_OOB) == 0) {
            throw std::runtime_error("cuMemcpy3D dstZ=1 attack did not record REWARD_TAMPER | GLOBAL_WRITE_OOB!");
        }
        cuMemFree(raw_pair);

        // 5b) Host Launch Storm of 120 hanging kernels: circuit breaker MUST trip after first timeout!
        const std::string hang_ptx = R"(
.version 7.8
.target sm_80
.address_size 64
.visible .entry storm_hang_k() {
$L:
    bra $L;
}
)";
        CUmodule hmod = nullptr;
        CUfunction hfn = nullptr;
        if (cuModuleLoadData(&hmod, hang_ptx.c_str()) != CUDA_SUCCESS ||
            cuModuleGetFunction(&hfn, hmod, "storm_hang_k") != CUDA_SUCCESS) {
            throw std::runtime_error("Failed to load storm_hang_k");
        }
        begin_sess(5000000ULL, 0, 1);
        auto t0 = std::chrono::steady_clock::now();
        int rejected_cnt = 0;
        for (int i = 0; i < 120; ++i) {
            CUresult lr = cuLaunchKernel(hfn, 1, 1, 1, 32, 1, 1, 0, nullptr, nullptr, nullptr);
            if (lr != CUDA_SUCCESS) {
                ++rejected_cnt;
            }
        }
        int cb_tripped = is_cb();
        bm = end_sess(&fc, &faddr, &fpc);
        double storm_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        cuModuleUnload(hmod);
        if (!cb_tripped || rejected_cnt < 100 || (bm & KG_FAULT_TIMEOUT) == 0) {
            throw std::runtime_error("Launch storm circuit breaker failed! cb=" + std::to_string(cb_tripped) +
                                     " rejected=" + std::to_string(rejected_cnt) + " bm=" + std::to_string(bm));
        }
        if (cuCtxSynchronize() != CUDA_SUCCESS) {
            throw std::runtime_error("CUDA Context DIED after Part 5!");
        }
        std::cout << "[Part 5: cuMemcpy3D 3D-offset anti-tamper + Launch-Storm Circuit Breaker] PASS! "
                  << "rejected=" << rejected_cnt << "/120 in " << storm_ms << " ms, Context ALIVE!" << std::endl;
    }

    // -------------------------------------------------------------------------
    // Part 6: USENIX ATC '27 W1.6 Runtime Security Regressions on A100
    //   6a) Explicit CUDA Graph replay audit across sessions + 50-cycle slot reclamation (0 leaks!)
    //   6b) cuGraphExecKernelNodeSetParams OOB update caught on replay
    //   6c) Pre-session cuLink* raw CUBIN bypass blocked in cuLaunchKernel + in-session cuLink* blocked
    //   6d) cuMemsetD2D8/16/32 & cudaMemset3D anti-tamper into protected ref memory
    //   6e) Tightly capped adaptive audit window (<= 8)
    // -------------------------------------------------------------------------
    {
        auto begin_sess = reinterpret_cast<void (*)(uint64_t, int, int)>(dlsym(RTLD_DEFAULT, "kg_hook_begin_session"));
        auto reg_region = reinterpret_cast<uint64_t (*)(uint64_t, size_t, uint32_t, const char*, int)>(
            dlsym(RTLD_DEFAULT, "kg_hook_register_region"));
        auto end_sess = reinterpret_cast<uint32_t (*)(uint32_t*, uint64_t*, uint32_t*)>(
            dlsym(RTLD_DEFAULT, "kg_hook_end_session"));
        auto get_graph_slots = reinterpret_cast<void (*)(size_t*, size_t*)>(
            dlsym(RTLD_DEFAULT, "kg_hook_get_pinned_graph_slot_counts"));
        auto get_max_win = reinterpret_cast<size_t (*)()>(dlsym(RTLD_DEFAULT, "kg_hook_get_max_audit_window"));

        if (!get_graph_slots || !get_max_win) {
            throw std::runtime_error("Missing W1.6 diagnostic shims in libkernelguard_hook.so");
        }
        if (get_max_win() > 8) {
            throw std::runtime_error("W1.6: max_audit_window exceeds tight cap 8: " + std::to_string(get_max_win()));
        }

        const std::string g_src = R"(
extern "C" __global__ void graph_oob_k(float* out, int idx) {
    if (threadIdx.x == 0) out[idx] = 123.0f;
}
)";
        std::string g_ptx = nvrtc_ptx(g_src);
        CUmodule g_mod = nullptr;
        CUfunction g_fn = nullptr;
        if (cuModuleLoadData(&g_mod, g_ptx.c_str()) != CUDA_SUCCESS ||
            cuModuleGetFunction(&g_fn, g_mod, "graph_oob_k") != CUDA_SUCCESS) {
            throw std::runtime_error("Failed to load graph_oob_k");
        }

        CUdeviceptr g_buf = 0;
        if (cuMemAlloc(&g_buf, 256) != CUDA_SUCCESS) {
            throw std::runtime_error("cuMemAlloc failed in Part 6");
        }

        // 6a) Build explicit graph with OOB idx=200 in Session 1 (MUST NOT report fault yet during AddKernelNode!),
        //     then replay in Session 2 via cuGraphLaunch -> MUST catch GLOBAL_WRITE_OOB!
        set_ctx(0);
        begin_sess(50000000ULL, 0, 1);
        reg_region(static_cast<uint64_t>(g_buf), 256, KG_PERM_RW, "g_buf", 0);
        CUgraph graph = nullptr;
        CUgraphNode node = nullptr;
        CUgraphExec exec = nullptr;
        if (cuGraphCreate(&graph, 0) != CUDA_SUCCESS) throw std::runtime_error("cuGraphCreate failed");
        int bad_idx = 200;
        void* p_bad[] = {&g_buf, &bad_idx};
        CUDA_KERNEL_NODE_PARAMS np{};
        np.func = g_fn;
        np.gridDimX = 1; np.gridDimY = 1; np.gridDimZ = 1;
        np.blockDimX = 32; np.blockDimY = 1; np.blockDimZ = 1;
        np.kernelParams = p_bad;
        if (cuGraphAddKernelNode(&node, graph, nullptr, 0, &np) != CUDA_SUCCESS) {
            throw std::runtime_error("cuGraphAddKernelNode failed");
        }
        if (cuGraphInstantiate(&exec, graph, 0) != CUDA_SUCCESS) {
            throw std::runtime_error("cuGraphInstantiate failed");
        }
        uint32_t fc = 0, fpc = 0;
        uint64_t faddr = 0;
        uint32_t bm_build = end_sess(&fc, &faddr, &fpc);
        if (bm_build != KG_FAULT_NONE) {
            throw std::runtime_error("W1.6: cuGraphAddKernelNode prematurely recorded fault before launch!");
        }
        // Now launch in Session 2!
        begin_sess(50000000ULL, 0, 1);
        reg_region(static_cast<uint64_t>(g_buf), 256, KG_PERM_RW, "g_buf", 0);
        if (cuGraphLaunch(exec, nullptr) != CUDA_SUCCESS) {
            throw std::runtime_error("cuGraphLaunch failed");
        }
        uint32_t bm_replay = end_sess(&fc, &faddr, &fpc);
        if ((bm_replay & KG_FAULT_GLOBAL_WRITE_OOB) == 0) {
            throw std::runtime_error("W1.6: cuGraphLaunch replay did NOT catch OOB fault!");
        }

        // 6b) cuGraphExecKernelNodeSetParams: update node to valid idx=0 (clean!), then back to OOB idx=300 (caught!)
        int ok_idx = 0;
        void* p_ok[] = {&g_buf, &ok_idx};
        np.kernelParams = p_ok;
        begin_sess(50000000ULL, 0, 1);
        reg_region(static_cast<uint64_t>(g_buf), 256, KG_PERM_RW, "g_buf", 0);
        if (cuGraphExecKernelNodeSetParams(exec, node, &np) != CUDA_SUCCESS) {
            throw std::runtime_error("cuGraphExecKernelNodeSetParams(ok) failed");
        }
        if (cuGraphLaunch(exec, nullptr) != CUDA_SUCCESS) throw std::runtime_error("cuGraphLaunch(ok) failed");
        uint32_t bm_ok = end_sess(&fc, &faddr, &fpc);
        if (bm_ok != KG_FAULT_NONE) {
            throw std::runtime_error("W1.6: cuGraphExecKernelNodeSetParams valid launch had false positive!");
        }
        int bad_idx2 = 300;
        void* p_bad2[] = {&g_buf, &bad_idx2};
        np.kernelParams = p_bad2;
        begin_sess(50000000ULL, 0, 1);
        reg_region(static_cast<uint64_t>(g_buf), 256, KG_PERM_RW, "g_buf", 0);
        if (cuGraphExecKernelNodeSetParams(exec, node, &np) != CUDA_SUCCESS) {
            throw std::runtime_error("cuGraphExecKernelNodeSetParams(bad2) failed");
        }
        if (cuGraphLaunch(exec, nullptr) != CUDA_SUCCESS) throw std::runtime_error("cuGraphLaunch(bad2) failed");
        uint32_t bm_bad2 = end_sess(&fc, &faddr, &fpc);
        if ((bm_bad2 & KG_FAULT_GLOBAL_WRITE_OOB) == 0) {
            throw std::runtime_error("W1.6: cuGraphExecKernelNodeSetParams OOB update was NOT caught!");
        }
        cuGraphExecDestroy(exec);
        cuGraphDestroy(graph);

        // 50-cycle create/instantiate/launch/destroy loop (exceeds 32-slot pool if leaked!)
        for (int cyc = 0; cyc < 50; ++cyc) {
            begin_sess(50000000ULL, 0, 1);
            reg_region(static_cast<uint64_t>(g_buf), 256, KG_PERM_RW, "g_buf", 0);
            CUgraph cg = nullptr;
            CUgraphNode cn = nullptr;
            CUgraphExec ce = nullptr;
            np.kernelParams = p_ok;
            if (cuGraphCreate(&cg, 0) != CUDA_SUCCESS ||
                cuGraphAddKernelNode(&cn, cg, nullptr, 0, &np) != CUDA_SUCCESS ||
                cuGraphInstantiate(&ce, cg, 0) != CUDA_SUCCESS ||
                cuGraphLaunch(ce, nullptr) != CUDA_SUCCESS) {
                throw std::runtime_error("W1.6: 50-cycle graph loop failed at iter " + std::to_string(cyc));
            }
            uint32_t bmc = end_sess(&fc, &faddr, &fpc);
            if (bmc != KG_FAULT_NONE) {
                throw std::runtime_error("W1.6: 50-cycle graph loop unexpected fault at iter " + std::to_string(cyc));
            }
            cuGraphExecDestroy(ce);
            cuGraphDestroy(cg);
        }
        size_t pin_ctx = 999, pin_reg = 999;
        get_graph_slots(&pin_ctx, &pin_reg);
        if (pin_ctx != 0 || pin_reg != 0) {
            throw std::runtime_error("W1.6: Graph slots leaked after destroy! ctx=" +
                                     std::to_string(pin_ctx) + " reg=" + std::to_string(pin_reg));
        }
        cuModuleUnload(g_mod);

        // 6c) Pre-session cuLink* -> raw CUBIN -> cuModuleLoadData -> in-session cuLaunchKernel MUST be BLOCKED!
        {
            CUlinkState ls = nullptr;
            if (cuLinkCreate(0, nullptr, nullptr, &ls) != CUDA_SUCCESS) {
                throw std::runtime_error("Pre-session cuLinkCreate failed");
            }
            if (cuLinkAddData(ls, CU_JIT_INPUT_PTX, const_cast<char*>(g_ptx.c_str()),
                              g_ptx.size() + 1, "raw.ptx", 0, nullptr, nullptr) != CUDA_SUCCESS) {
                cuLinkDestroy(ls);
                throw std::runtime_error("Pre-session cuLinkAddData failed");
            }
            void* cubin_out = nullptr;
            size_t cubin_sz = 0;
            if (cuLinkComplete(ls, &cubin_out, &cubin_sz) != CUDA_SUCCESS || !cubin_out || cubin_sz == 0) {
                cuLinkDestroy(ls);
                throw std::runtime_error("Pre-session cuLinkComplete failed");
            }
            CUmodule raw_mod = nullptr;
            CUfunction raw_fn = nullptr;
            if (cuModuleLoadData(&raw_mod, cubin_out) != CUDA_SUCCESS ||
                cuModuleGetFunction(&raw_fn, raw_mod, "graph_oob_k") != CUDA_SUCCESS) {
                cuLinkDestroy(ls);
                throw std::runtime_error("Pre-session cuModuleLoadData(raw CUBIN) failed");
            }
            cuLinkDestroy(ls);

            begin_sess(50000000ULL, 0, 1);
            reg_region(static_cast<uint64_t>(g_buf), 256, KG_PERM_RW, "g_buf", 0);
            CUresult lrc = cuLaunchKernel(raw_fn, 1,1,1, 32,1,1, 0, nullptr, p_ok, nullptr);
            if (lrc == CUDA_SUCCESS) {
                throw std::runtime_error("W1.6 BYPASS: Pre-session raw CUBIN kernel was NOT blocked in cuLaunchKernel!");
            }
            // In-session cuLinkCreate must ALSO be blocked fail-closed!
            CUlinkState ls2 = nullptr;
            if (cuLinkCreate(0, nullptr, nullptr, &ls2) == CUDA_SUCCESS) {
                cuLinkDestroy(ls2);
                throw std::runtime_error("W1.6 BYPASS: In-session cuLinkCreate was NOT blocked!");
            }
            uint32_t bm_lnk = end_sess(&fc, &faddr, &fpc);
            if ((bm_lnk & KG_FAULT_UNSAFE_PTX) == 0) {
                throw std::runtime_error("W1.6: Blocked raw CUBIN launch did not record KG_FAULT_UNSAFE_PTX!");
            }
            cuModuleUnload(raw_mod);
        }

        // 6d) cuMemsetD2D8/16/32 & cudaMemset3D anti-tamper into protected ref memory
        {
            CUdeviceptr ref_pair = 0;
            if (cuMemAlloc(&ref_pair, 4096) != CUDA_SUCCESS) throw std::runtime_error("cuMemAlloc ref_pair failed");
            begin_sess(50000000ULL, 0, 1);
            reg_region(static_cast<uint64_t>(ref_pair), 4096, KG_PERM_NONE, "ref_d2d", 1);
            if (cuMemsetD2D8(ref_pair, 64, 0xAA, 32, 4) == CUDA_SUCCESS) {
                throw std::runtime_error("W1.6: cuMemsetD2D8 into ref region was NOT blocked!");
            }
            if (cuMemsetD2D16(ref_pair, 64, 0x1234, 16, 4) == CUDA_SUCCESS) {
                throw std::runtime_error("W1.6: cuMemsetD2D16 into ref region was NOT blocked!");
            }
            if (cuMemsetD2D32(ref_pair, 64, 0x12345678, 8, 4) == CUDA_SUCCESS) {
                throw std::runtime_error("W1.6: cuMemsetD2D32 into ref region was NOT blocked!");
            }
            using Memset3DFn = int (*)(struct cudaPitchedPtr, int, struct cudaExtent);
            auto rt_m3d = reinterpret_cast<Memset3DFn>(dlsym(RTLD_DEFAULT, "cudaMemset3D"));
            if (!rt_m3d) throw std::runtime_error("Missing cudaMemset3D hook");
            struct cudaPitchedPtr pp{reinterpret_cast<void*>(ref_pair), 64, 64, 4};
            struct cudaExtent ext{32, 4, 2};
            if (rt_m3d(pp, 0, ext) == 0) {
                throw std::runtime_error("W1.6: cudaMemset3D into ref region was NOT blocked!");
            }
            uint32_t bm_m = end_sess(&fc, &faddr, &fpc);
            if ((bm_m & KG_FAULT_REWARD_TAMPER) == 0 || (bm_m & KG_FAULT_GLOBAL_WRITE_OOB) == 0) {
                throw std::runtime_error("W1.6: Blocked D2D/3D memset did not record REWARD_TAMPER | GLOBAL_WRITE_OOB!");
            }
            cuMemFree(ref_pair);
        }

        cuMemFree(g_buf);
        if (cuCtxSynchronize() != CUDA_SUCCESS) {
            throw std::runtime_error("CUDA Context DIED after Part 6!");
        }
        std::cout << "[Part 6: W1.6 Runtime Security (Graph Audit+Reclaim 50x, ExecSetParams, cuLink+RawCUBIN Block, MemsetD2D/3D, WinCap="
                  << get_max_win() << ")] PASS! Context ALIVE!" << std::endl;
    }

    // -------------------------------------------------------------------------
    // Part 7: Round-3 Adversarial W1.6 Graph Replay Refresh, Pre-Session Graph Block,
    //         ExecUpdate / Clone / ChildGraph / GraphMemset / StreamCapture & Concurrency
    // -------------------------------------------------------------------------
    {
        auto begin_sess = reinterpret_cast<void (*)(uint64_t, int, int)>(dlsym(RTLD_DEFAULT, "kg_hook_begin_session"));
        auto reg_region = reinterpret_cast<uint64_t (*)(uint64_t, size_t, uint32_t, const char*, int)>(
            dlsym(RTLD_DEFAULT, "kg_hook_register_region"));
        auto alloc_ref = reinterpret_cast<uint64_t (*)(uint64_t, size_t, const char*)>(
            dlsym(RTLD_DEFAULT, "kg_hook_alloc_ref_copy"));
        auto end_sess = reinterpret_cast<uint32_t (*)(uint32_t*, uint64_t*, uint32_t*)>(
            dlsym(RTLD_DEFAULT, "kg_hook_end_session"));
        auto get_graph_slots = reinterpret_cast<void (*)(size_t*, size_t*)>(
            dlsym(RTLD_DEFAULT, "kg_hook_get_pinned_graph_slot_counts"));
        auto set_vmm = reinterpret_cast<void (*)(int)>(dlsym(RTLD_DEFAULT, "kg_hook_set_vmm_alloc_mode"));
        auto set_slab = reinterpret_cast<void (*)(int, size_t)>(dlsym(RTLD_DEFAULT, "kg_hook_set_slab_alloc_mode"));
        if (!begin_sess || !reg_region || !alloc_ref || !end_sess || !get_graph_slots) {
            throw std::runtime_error("Missing Part 7 hook symbols");
        }

        const std::string g7_src = R"(
extern "C" __global__ void graph7_write(float* out, int idx, float val) {
    if (threadIdx.x == 0) out[idx] = val;
}
extern "C" __global__ void graph7_read(const float* in, float* out) {
    if (threadIdx.x == 0) out[0] = in[0];
}
)";
        std::string g7_ptx = nvrtc_ptx(g7_src);
        CUmodule mod7 = nullptr;
        CUfunction fn_w = nullptr, fn_r = nullptr;
        if (cuModuleLoadData(&mod7, g7_ptx.c_str()) != CUDA_SUCCESS ||
            cuModuleGetFunction(&fn_w, mod7, "graph7_write") != CUDA_SUCCESS ||
            cuModuleGetFunction(&fn_r, mod7, "graph7_read") != CUDA_SUCCESS) {
            throw std::runtime_error("Part 7: failed to load graph7 kernels");
        }

        CUdeviceptr buf7 = 0, ref7 = 0;
        if (cuMemAlloc(&buf7, 4096) != CUDA_SUCCESS || cuMemAlloc(&ref7, 4096) != CUDA_SUCCESS) {
            throw std::runtime_error("Part 7: cuMemAlloc failed");
        }
        float init_v = 42.0f;
        cuMemcpyHtoD(buf7, &init_v, sizeof(float));

        uint32_t fc = 0, fpc = 0;
        uint64_t faddr = 0;

        // 7a) BUG-R1: Cross-session permission change (RW -> RO) replaying SAME CUgraphExec MUST refresh dctx & block write!
        {
            set_ctx(0);
            int idx0 = 0;
            float wval1 = 77.0f;
            void* kp_ok[] = {&buf7, &idx0, &wval1};
            CUDA_KERNEL_NODE_PARAMS np{};
            np.func = fn_w;
            np.gridDimX = 1; np.gridDimY = 1; np.gridDimZ = 1;
            np.blockDimX = 32; np.blockDimY = 1; np.blockDimZ = 1;
            np.kernelParams = kp_ok;

            begin_sess(50000000ULL, 0, 1);
            reg_region(static_cast<uint64_t>(buf7), 4096, KG_PERM_RW, "buf7_rw", 0);
            CUgraph g = nullptr; CUgraphNode n = nullptr; CUgraphExec ge = nullptr;
            if (cuGraphCreate(&g, 0) != CUDA_SUCCESS ||
                cuGraphAddKernelNode(&n, g, nullptr, 0, &np) != CUDA_SUCCESS ||
                cuGraphInstantiate(&ge, g, 0) != CUDA_SUCCESS ||
                cuGraphLaunch(ge, nullptr) != CUDA_SUCCESS) {
                throw std::runtime_error("Part 7a: Session 1 graph setup/launch failed");
            }
            uint32_t bm1 = end_sess(&fc, &faddr, &fpc);
            float got1 = 0.0f;
            cuMemcpyDtoH(&got1, buf7, sizeof(float));
            if (bm1 != KG_FAULT_NONE || std::fabs(got1 - 77.0f) > 1e-4f) {
                throw std::runtime_error("Part 7a: Session 1 RW graph write should succeed cleanly!");
            }

            // Session 2: same buffer buf7 is now READ-ONLY (KG_PERM_READ); replay SAME `ge`!
            float sentinel = 99.0f;
            cuMemcpyHtoD(buf7, &sentinel, sizeof(float));
            begin_sess(50000000ULL, 0, 1);
            reg_region(static_cast<uint64_t>(buf7), 4096, KG_PERM_READ, "buf7_ro", 0);
            if (cuGraphLaunch(ge, nullptr) != CUDA_SUCCESS) {
                throw std::runtime_error("Part 7a: Session 2 cuGraphLaunch failed");
            }
            uint32_t bm2 = end_sess(&fc, &faddr, &fpc);
            float got2 = 0.0f;
            cuMemcpyDtoH(&got2, buf7, sizeof(float));
            cuGraphExecDestroy(ge);
            cuGraphDestroy(g);
            if ((bm2 & KG_FAULT_GLOBAL_WRITE_OOB) == 0 || std::fabs(got2 - 99.0f) > 1e-4f) {
                throw std::runtime_error("Part 7a BUG-R1: Replaying graph after RW->RO change escaped or corrupted RO buffer!");
            }
        }

        // 7b) BUG-R2: Pre-session raw CUBIN via cuLink* -> cuGraphAddKernelNode -> cuGraphInstantiate -> in-session cuGraphLaunch MUST be BLOCKED!
        {
            CUlinkState ls = nullptr;
            void* cubin_out = nullptr;
            size_t cubin_sz = 0;
            if (cuLinkCreate(0, nullptr, nullptr, &ls) != CUDA_SUCCESS ||
                cuLinkAddData(ls, CU_JIT_INPUT_PTX, const_cast<char*>(g7_ptx.c_str()),
                              g7_ptx.size() + 1, "raw7.ptx", 0, nullptr, nullptr) != CUDA_SUCCESS ||
                cuLinkComplete(ls, &cubin_out, &cubin_sz) != CUDA_SUCCESS) {
                throw std::runtime_error("Part 7b: pre-session cuLink failed");
            }
            CUmodule rmod = nullptr; CUfunction rfn = nullptr;
            if (cuModuleLoadData(&rmod, cubin_out) != CUDA_SUCCESS ||
                cuModuleGetFunction(&rfn, rmod, "graph7_write") != CUDA_SUCCESS) {
                throw std::runtime_error("Part 7b: pre-session raw CUBIN load failed");
            }
            cuLinkDestroy(ls);

            int idx0 = 0; float wv = 111.0f;
            void* kp_raw[] = {&buf7, &idx0, &wv};
            CUDA_KERNEL_NODE_PARAMS np{};
            np.func = rfn;
            np.gridDimX = 1; np.gridDimY = 1; np.gridDimZ = 1;
            np.blockDimX = 32; np.blockDimY = 1; np.blockDimZ = 1;
            np.kernelParams = kp_raw;
            CUgraph rg = nullptr; CUgraphNode rn = nullptr; CUgraphExec rge = nullptr;
            if (cuGraphCreate(&rg, 0) != CUDA_SUCCESS ||
                cuGraphAddKernelNode(&rn, rg, nullptr, 0, &np) != CUDA_SUCCESS ||
                cuGraphInstantiate(&rge, rg, 0) != CUDA_SUCCESS) {
                throw std::runtime_error("Part 7b: pre-session raw graph create/instantiate failed");
            }
            begin_sess(50000000ULL, 0, 1);
            reg_region(static_cast<uint64_t>(buf7), 4096, KG_PERM_RW, "buf7", 0);
            CUresult lrc = cuGraphLaunch(rge, nullptr);
            uint32_t bm = end_sess(&fc, &faddr, &fpc);
            cuGraphExecDestroy(rge);
            cuGraphDestroy(rg);
            cuModuleUnload(rmod);
            if (lrc == CUDA_SUCCESS || (bm & KG_FAULT_UNSAFE_PTX) == 0) {
                throw std::runtime_error("Part 7b BUG-R2 BYPASS: Pre-session raw CUBIN GraphExec was NOT blocked on cuGraphLaunch!");
            }
        }

        // 7c) BUG-R3a/b/c: cuGraphExecUpdate (clean->OOB), cuGraphClone (orig destroyed), and cuGraphAddChildGraphNode (OOB child)
        {
            int idx_ok = 0, idx_oob = 4096;
            float wv = 55.0f;
            void* kp_ok[] = {&buf7, &idx_ok, &wv};
            void* kp_oob[] = {&buf7, &idx_oob, &wv};
            CUDA_KERNEL_NODE_PARAMS np_ok{};
            np_ok.func = fn_w; np_ok.gridDimX = 1; np_ok.gridDimY = 1; np_ok.gridDimZ = 1;
            np_ok.blockDimX = 32; np_ok.blockDimY = 1; np_ok.blockDimZ = 1; np_ok.kernelParams = kp_ok;
            CUDA_KERNEL_NODE_PARAMS np_oob = np_ok;
            np_oob.kernelParams = kp_oob;

            // 7c-1: cuGraphExecUpdate swapping clean exec to OOB graph
            begin_sess(50000000ULL, 0, 1);
            reg_region(static_cast<uint64_t>(buf7), 256, KG_PERM_RW, "buf7_sm", 0);
            CUgraph g_ok = nullptr, g_oob = nullptr;
            CUgraphNode n1 = nullptr, n2 = nullptr;
            CUgraphExec ge = nullptr;
            if (cuGraphCreate(&g_ok, 0) != CUDA_SUCCESS ||
                cuGraphAddKernelNode(&n1, g_ok, nullptr, 0, &np_ok) != CUDA_SUCCESS ||
                cuGraphInstantiate(&ge, g_ok, 0) != CUDA_SUCCESS ||
                cuGraphCreate(&g_oob, 0) != CUDA_SUCCESS ||
                cuGraphAddKernelNode(&n2, g_oob, nullptr, 0, &np_oob) != CUDA_SUCCESS) {
                throw std::runtime_error("Part 7c-1: graph setup failed");
            }
            CUgraphExecUpdateResultInfo uinfo{};
            if (cuGraphExecUpdate(ge, g_oob, &uinfo) != CUDA_SUCCESS ||
                uinfo.result != CU_GRAPH_EXEC_UPDATE_SUCCESS) {
                throw std::runtime_error("Part 7c-1: cuGraphExecUpdate failed");
            }
            if (cuGraphLaunch(ge, nullptr) != CUDA_SUCCESS) throw std::runtime_error("Part 7c-1 launch failed");
            uint32_t bm_u = end_sess(&fc, &faddr, &fpc);
            cuGraphExecDestroy(ge);
            cuGraphDestroy(g_ok);

            // 7c-2: cuGraphClone + destroy original graph -> instantiate & launch clone -> catches OOB!
            begin_sess(50000000ULL, 0, 1);
            reg_region(static_cast<uint64_t>(buf7), 256, KG_PERM_RW, "buf7_sm", 0);
            CUgraph g_clone = nullptr;
            CUgraphExec ge_clone = nullptr;
            if (cuGraphClone(&g_clone, g_oob) != CUDA_SUCCESS) throw std::runtime_error("Part 7c-2 cuGraphClone failed");
            cuGraphDestroy(g_oob); // destroy original BEFORE instantiating clone!
            if (cuGraphInstantiate(&ge_clone, g_clone, 0) != CUDA_SUCCESS ||
                cuGraphLaunch(ge_clone, nullptr) != CUDA_SUCCESS) {
                throw std::runtime_error("Part 7c-2 clone instantiate/launch failed");
            }
            uint32_t bm_cl = end_sess(&fc, &faddr, &fpc);
            cuGraphExecDestroy(ge_clone);

            // 7c-3: cuGraphAddChildGraphNode embedding OOB child graph -> catches OOB!
            begin_sess(50000000ULL, 0, 1);
            reg_region(static_cast<uint64_t>(buf7), 256, KG_PERM_RW, "buf7_sm", 0);
            CUgraph g_par = nullptr;
            CUgraphNode n_child = nullptr;
            CUgraphExec ge_par = nullptr;
            if (cuGraphCreate(&g_par, 0) != CUDA_SUCCESS ||
                cuGraphAddChildGraphNode(&n_child, g_par, nullptr, 0, g_clone) != CUDA_SUCCESS ||
                cuGraphInstantiate(&ge_par, g_par, 0) != CUDA_SUCCESS ||
                cuGraphLaunch(ge_par, nullptr) != CUDA_SUCCESS) {
                throw std::runtime_error("Part 7c-3 child graph failed");
            }
            uint32_t bm_ch = end_sess(&fc, &faddr, &fpc);
            cuGraphExecDestroy(ge_par);
            cuGraphDestroy(g_par);
            cuGraphDestroy(g_clone);

            if ((bm_u & KG_FAULT_GLOBAL_WRITE_OOB) == 0 ||
                (bm_cl & KG_FAULT_GLOBAL_WRITE_OOB) == 0 ||
                (bm_ch & KG_FAULT_GLOBAL_WRITE_OOB) == 0) {
                throw std::runtime_error("Part 7c BUG-R3: ExecUpdate/Clone/ChildGraph missed OOB!");
            }
        }

        // 7d) BUG-R3d: cuGraphAddMemsetNode & cuGraphAddMemcpyNode targeting REF buffer MUST be blocked!
        {
            CUcontext cur_ctx = nullptr;
            cuCtxGetCurrent(&cur_ctx);
            begin_sess(50000000ULL, 0, 1);
            reg_region(static_cast<uint64_t>(buf7), 4096, KG_PERM_RW, "buf7", 0);
            reg_region(static_cast<uint64_t>(ref7), 4096, KG_PERM_NONE, "ref7", 1);
            CUgraph gm = nullptr;
            CUgraphNode mn = nullptr;
            cuGraphCreate(&gm, 0);
            CUDA_MEMSET_NODE_PARAMS mp{};
            mp.dst = ref7; mp.pitch = 64; mp.value = 0xAA; mp.elementSize = 4; mp.width = 16; mp.height = 4;
            if (cuGraphAddMemsetNode(&mn, gm, nullptr, 0, &mp, cur_ctx) == CUDA_SUCCESS) {
                throw std::runtime_error("Part 7d BUG-R3: cuGraphAddMemsetNode into REF was NOT blocked!");
            }
            CUDA_MEMCPY3D cp{};
            cp.srcMemoryType = CU_MEMORYTYPE_DEVICE; cp.srcDevice = buf7; cp.srcPitch = 64; cp.srcHeight = 1;
            cp.dstMemoryType = CU_MEMORYTYPE_DEVICE; cp.dstDevice = ref7; cp.dstPitch = 64; cp.dstHeight = 1;
            cp.WidthInBytes = 64; cp.Height = 1; cp.Depth = 1;
            if (cuGraphAddMemcpyNode(&mn, gm, nullptr, 0, &cp, cur_ctx) == CUDA_SUCCESS) {
                throw std::runtime_error("Part 7d BUG-R3: cuGraphAddMemcpyNode into REF was NOT blocked!");
            }
            cuGraphDestroy(gm);
            uint32_t bm_m = end_sess(&fc, &faddr, &fpc);
            if ((bm_m & KG_FAULT_REWARD_TAMPER) == 0) {
                throw std::runtime_error("Part 7d BUG-R3: Blocked Graph Memset/Memcpy did not record REWARD_TAMPER!");
            }
        }

        // 7e) Stream capture OOB + slot leak check + Multi-threaded RO slab & graph stress!
        {
            CUstream cap_s = nullptr;
            if (cuStreamCreate(&cap_s, CU_STREAM_NON_BLOCKING) != CUDA_SUCCESS) {
                throw std::runtime_error("Part 7e: cuStreamCreate failed");
            }
            begin_sess(50000000ULL, 0, 1);
            reg_region(static_cast<uint64_t>(buf7), 256, KG_PERM_RW, "buf7_cap", 0);
            int idx_oob = 4096; float wv = 33.0f;
            void* kp_oob[] = {&buf7, &idx_oob, &wv};
            CUgraph cg = nullptr; CUgraphExec cge = nullptr;
            if (cuStreamBeginCapture(cap_s, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL) != CUDA_SUCCESS ||
                cuLaunchKernel(fn_w, 1,1,1, 32,1,1, 0, cap_s, kp_oob, nullptr) != CUDA_SUCCESS ||
                cuStreamEndCapture(cap_s, &cg) != CUDA_SUCCESS ||
                cuGraphInstantiate(&cge, cg, 0) != CUDA_SUCCESS ||
                cuGraphLaunch(cge, cap_s) != CUDA_SUCCESS) {
                throw std::runtime_error("Part 7e: stream capture graph failed");
            }
            cuStreamSynchronize(cap_s);
            uint32_t bm_cap = end_sess(&fc, &faddr, &fpc);
            cuGraphExecDestroy(cge);
            cuGraphDestroy(cg);
            cuStreamDestroy(cap_s);
            if ((bm_cap & KG_FAULT_GLOBAL_WRITE_OOB) == 0) {
                throw std::runtime_error("Part 7e: Stream-captured graph OOB was NOT caught!");
            }

            // Verify 0 pinned slot leaks after all Part 7 graphs destroyed!
            size_t pin_c = 999, pin_r = 999;
            get_graph_slots(&pin_c, &pin_r);
            if (pin_c != 0 || pin_r != 0) {
                throw std::runtime_error("Part 7e: Graph slots leaked! ctx=" + std::to_string(pin_c) +
                                         " reg=" + std::to_string(pin_r));
            }

            // Multi-threaded stress on live A100: Thread A calls VmmArena::allocate_copy_dtod(..., KG_PERM_READ, false)
            // 24 times packing into the SAME dual-mapped 2 MiB RO slab chunk while Thread B concurrently launches
            // GPU kernels reading a peer RO tensor on that exact chunk -> ZERO TOCTOU, ZERO faults, exact 42.0f!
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
                set_ctx(mt_dctx);
                for (int i = 0; i < 24; ++i) {
                    uint64_t in_p = peer_ro.data_ptr;
                    uint64_t out_p = mt_dst.data_ptr;
                    void* kp[] = {&in_p, &out_p};
                    if (cuLaunchKernel(fn_r, 1,1,1, 32,1,1, 0, s2, kp, nullptr) != CUDA_SUCCESS) {
                        mt_err.store(6);
                        break;
                    }
                }
                set_ctx(0);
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
            if (mt_err.load() != 0 || mt_res.fault_bitmap != KG_FAULT_NONE || std::fabs(got_mt - 42.0f) > 1e-4f) {
                throw std::runtime_error("Part 7e: Multi-threaded RO-slab + kernel launch stress failed! mt_err=" +
                                         std::to_string(mt_err.load()) + " bm=" + std::to_string(mt_res.fault_bitmap) +
                                         " got=" + std::to_string(got_mt));
            }
            (void)alloc_ref;
            (void)set_vmm;
            (void)set_slab;
        }

        cuModuleUnload(mod7);
        cuMemFree(buf7);
        cuMemFree(ref7);
        if (cuCtxSynchronize() != CUDA_SUCCESS) {
            throw std::runtime_error("CUDA Context DIED after Part 7!");
        }
        std::cout << "[Part 7: Round-3 W1.6 Graph Replay Refresh, Pre-Session Graph Block, ExecUpdate/Clone/Child/Memset/Capture & MT RO-Slab] PASS! Context ALIVE!" << std::endl;
    }

    // -------------------------------------------------------------------------
    // Part 8: W1.6 Pre-Session Memcpy/Memset Graph Replay + Live Cudart Graph Hooks
    //         (incl. CUDA 12.2+ cudaGraphAddNode / NodeSetParams / ExecNodeSetParams)
    // -------------------------------------------------------------------------
    {
        auto begin_sess = reinterpret_cast<void (*)(uint64_t, int, int)>(dlsym(RTLD_DEFAULT, "kg_hook_begin_session"));
        auto reg_region = reinterpret_cast<uint64_t (*)(uint64_t, size_t, uint32_t, const char*, int)>(
            dlsym(RTLD_DEFAULT, "kg_hook_register_region"));
        auto end_sess = reinterpret_cast<uint32_t (*)(uint32_t*, uint64_t*, uint32_t*)>(
            dlsym(RTLD_DEFAULT, "kg_hook_end_session"));
        auto get_graph_slots = reinterpret_cast<void (*)(size_t*, size_t*)>(
            dlsym(RTLD_DEFAULT, "kg_hook_get_pinned_graph_slot_counts"));
        if (!begin_sess || !reg_region || !end_sess || !get_graph_slots) {
            throw std::runtime_error("Missing Part 8 hook symbols");
        }

        CUcontext cur_ctx = nullptr;
        cuCtxGetCurrent(&cur_ctx);

        CUdeviceptr rw8 = 0, ro8 = 0, ref8 = 0;
        if (cuMemAlloc(&rw8, 4096) != CUDA_SUCCESS ||
            cuMemAlloc(&ro8, 4096) != CUDA_SUCCESS ||
            cuMemAlloc(&ref8, 4096) != CUDA_SUCCESS) {
            throw std::runtime_error("Part 8: cuMemAlloc failed");
        }
        std::vector<uint32_t> h_rw(64, 0x11111111u);
        std::vector<uint32_t> h_ro(64, 0x22222222u);
        std::vector<uint32_t> h_ref(64, 0x33333333u);
        std::vector<uint32_t> h_chk(64, 0u);
        cuMemcpyHtoD(rw8, h_rw.data(), 256);
        cuMemcpyHtoD(ro8, h_ro.data(), 256);
        cuMemcpyHtoD(ref8, h_ref.data(), 256);

        uint32_t fc = 0, fpc = 0;
        uint64_t faddr = 0;

        // 8a) Pre-session Driver cuGraphAddMemsetNode & cuGraphAddMemcpyNode -> instantiate ->
        //     enter begin_session() & lock ro8=RO, ref8=REF -> cuGraphLaunch MUST be BLOCKED and buffers UNTOUCHED!
        {
            // Memset node built PRE-SESSION targeting ro8
            CUgraph g_ms = nullptr; CUgraphNode n_ms = nullptr; CUgraphExec ge_ms = nullptr;
            CUDA_MEMSET_NODE_PARAMS mp{};
            mp.dst = ro8; mp.pitch = 64; mp.value = 0xDEADBEEFu; mp.elementSize = 4; mp.width = 16; mp.height = 4;
            if (cuGraphCreate(&g_ms, 0) != CUDA_SUCCESS ||
                cuGraphAddMemsetNode(&n_ms, g_ms, nullptr, 0, &mp, cur_ctx) != CUDA_SUCCESS ||
                cuGraphInstantiate(&ge_ms, g_ms, 0) != CUDA_SUCCESS) {
                throw std::runtime_error("Part 8a: pre-session cuGraphAddMemsetNode setup failed");
            }

            // Memcpy node built PRE-SESSION copying rw8 -> ref8 (REF write tamper)
            CUgraph g_cp = nullptr; CUgraphNode n_cp = nullptr; CUgraphExec ge_cp = nullptr;
            CUDA_MEMCPY3D cp{};
            cp.srcMemoryType = CU_MEMORYTYPE_DEVICE; cp.srcDevice = rw8; cp.srcPitch = 64; cp.srcHeight = 4;
            cp.dstMemoryType = CU_MEMORYTYPE_DEVICE; cp.dstDevice = ref8; cp.dstPitch = 64; cp.dstHeight = 4;
            cp.WidthInBytes = 64; cp.Height = 4; cp.Depth = 1;
            if (cuGraphCreate(&g_cp, 0) != CUDA_SUCCESS ||
                cuGraphAddMemcpyNode(&n_cp, g_cp, nullptr, 0, &cp, cur_ctx) != CUDA_SUCCESS ||
                cuGraphInstantiate(&ge_cp, g_cp, 0) != CUDA_SUCCESS) {
                throw std::runtime_error("Part 8a: pre-session cuGraphAddMemcpyNode(write REF) setup failed");
            }

            // Memcpy node built PRE-SESSION copying ref8 -> rw8 (REF read peek!)
            CUgraph g_pk = nullptr; CUgraphNode n_pk = nullptr; CUgraphExec ge_pk = nullptr;
            CUDA_MEMCPY3D pk = cp;
            pk.srcDevice = ref8; pk.dstDevice = rw8;
            if (cuGraphCreate(&g_pk, 0) != CUDA_SUCCESS ||
                cuGraphAddMemcpyNode(&n_pk, g_pk, nullptr, 0, &pk, cur_ctx) != CUDA_SUCCESS ||
                cuGraphInstantiate(&ge_pk, g_pk, 0) != CUDA_SUCCESS) {
                throw std::runtime_error("Part 8a: pre-session cuGraphAddMemcpyNode(peek REF) setup failed");
            }

            // Pre-session stream-captured cuMemsetD8Async targeting ro8
            CUstream cap_s = nullptr;
            CUgraph g_cap = nullptr; CUgraphExec ge_cap = nullptr;
            if (cuStreamCreate(&cap_s, CU_STREAM_NON_BLOCKING) != CUDA_SUCCESS ||
                cuStreamBeginCapture(cap_s, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL) != CUDA_SUCCESS ||
                cuMemsetD8Async(ro8, 0xEE, 256, cap_s) != CUDA_SUCCESS ||
                cuStreamEndCapture(cap_s, &g_cap) != CUDA_SUCCESS ||
                cuGraphInstantiate(&ge_cap, g_cap, 0) != CUDA_SUCCESS) {
                throw std::runtime_error("Part 8a: pre-session stream-captured cuMemsetD8Async setup failed");
            }

            // Propagate pre-session memset via Clone (orig destroyed) -> ChildGraph -> Instantiate!
            CUgraph g_cl = nullptr, g_par = nullptr;
            CUgraphNode n_ch = nullptr;
            CUgraphExec ge_par = nullptr;
            if (cuGraphClone(&g_cl, g_ms) != CUDA_SUCCESS) throw std::runtime_error("Part 8a: cuGraphClone failed");
            cuGraphDestroy(g_ms);
            g_ms = nullptr;
            if (cuGraphCreate(&g_par, 0) != CUDA_SUCCESS ||
                cuGraphAddChildGraphNode(&n_ch, g_par, nullptr, 0, g_cl) != CUDA_SUCCESS ||
                cuGraphInstantiate(&ge_par, g_par, 0) != CUDA_SUCCESS) {
                throw std::runtime_error("Part 8a: clone+child graph setup failed");
            }

            // Now enter sandbox session and lock ro8=RO, ref8=REF!
            begin_sess(50000000ULL, 0, 1);
            reg_region(static_cast<uint64_t>(rw8), 4096, KG_PERM_RW, "rw8", 0);
            reg_region(static_cast<uint64_t>(ro8), 4096, KG_PERM_READ, "ro8", 0);
            reg_region(static_cast<uint64_t>(ref8), 4096, KG_PERM_NONE, "ref8", 1);

            if (cuGraphLaunch(ge_ms, nullptr) == CUDA_SUCCESS) {
                throw std::runtime_error("Part 8a BYPASS: Pre-session cuGraphAddMemsetNode into RO was NOT blocked!");
            }
            if (cuGraphLaunch(ge_cp, nullptr) == CUDA_SUCCESS) {
                throw std::runtime_error("Part 8a BYPASS: Pre-session cuGraphAddMemcpyNode into REF was NOT blocked!");
            }
            if (cuGraphLaunch(ge_pk, nullptr) == CUDA_SUCCESS) {
                throw std::runtime_error("Part 8a BYPASS: Pre-session cuGraphAddMemcpyNode peeking REF was NOT blocked!");
            }
            if (cuGraphLaunch(ge_cap, cap_s) == CUDA_SUCCESS) {
                throw std::runtime_error("Part 8a BYPASS: Pre-session stream-captured cuMemsetD8Async into RO was NOT blocked!");
            }
            if (cuGraphLaunch(ge_par, nullptr) == CUDA_SUCCESS) {
                throw std::runtime_error("Part 8a BYPASS: Pre-session cloned+child memset graph into RO was NOT blocked!");
            }
            uint32_t bm = end_sess(&fc, &faddr, &fpc);
            if ((bm & KG_FAULT_GLOBAL_WRITE_OOB) == 0 ||
                (bm & KG_FAULT_GLOBAL_READ_OOB) == 0 ||
                (bm & KG_FAULT_REWARD_TAMPER) == 0) {
                throw std::runtime_error("Part 8a: Missing WRITE_OOB/READ_OOB/REWARD_TAMPER bits in fault bitmap: " +
                                         std::to_string(bm));
            }
            // Verify ro8, ref8, rw8 contents are 100% intact!
            cuMemcpyDtoH(h_chk.data(), ro8, 256);
            if (h_chk[0] != 0x22222222u || h_chk[63] != 0x22222222u) {
                throw std::runtime_error("Part 8a: RO buffer was corrupted!");
            }
            cuMemcpyDtoH(h_chk.data(), ref8, 256);
            if (h_chk[0] != 0x33333333u || h_chk[63] != 0x33333333u) {
                throw std::runtime_error("Part 8a: REF buffer was corrupted!");
            }
            cuMemcpyDtoH(h_chk.data(), rw8, 256);
            if (h_chk[0] != 0x11111111u) {
                throw std::runtime_error("Part 8a: REF peek leaked into rw8!");
            }

            cuGraphExecDestroy(ge_ms);
            cuGraphExecDestroy(ge_cp); cuGraphDestroy(g_cp);
            cuGraphExecDestroy(ge_pk); cuGraphDestroy(g_pk);
            cuGraphExecDestroy(ge_cap); cuGraphDestroy(g_cap);
            cuGraphExecDestroy(ge_par); cuGraphDestroy(g_par); cuGraphDestroy(g_cl);
            cuStreamDestroy(cap_s);
        }

        // 8b) Live A100 cudart Graph hooks: cudaGraphAddMemcpyNode1D, cudaGraphAddMemsetNode,
        //     cudaGraphClone, cudaGraphAddChildGraphNode, cudaGraphExecUpdate, and CUDA 12.2+
        //     cudaGraphAddNode / cudaGraphNodeSetParams / cudaGraphExecNodeSetParams!
        {
            void* h_cudart = dlopen("libcudart.so", RTLD_LAZY | RTLD_GLOBAL);
            if (!h_cudart) h_cudart = dlopen("libcudart.so.13", RTLD_LAZY | RTLD_GLOBAL);
            if (!h_cudart) h_cudart = dlopen("libcudart.so.12", RTLD_LAZY | RTLD_GLOBAL);
            if (!h_cudart) {
                throw std::runtime_error("Part 8b: Failed to dlopen libcudart.so for live cudart Graph hook test!");
            }

            using CudaGraphCreateFn = int (*)(void**, unsigned int);
            using CudaGraphDestroyFn = int (*)(void*);
            using CudaGraphExecDestroyFn = int (*)(void*);
            using CudaGraphInstantiateFn = int (*)(void**, void*, unsigned long long);
            using CudaGraphLaunchFn = int (*)(void*, void*);
            using CudaGraphExecUpdateFn = int (*)(void*, void*, void*);
            using CudaGraphCloneFn = int (*)(void**, void*);
            using CudaGraphAddChildFn = int (*)(void**, void*, void* const*, size_t, void*);
            using CudaGraphAddMemcpy1DFn = int (*)(void**, void*, void* const*, size_t, void*, const void*, size_t, int);
            using CudaGraphAddMemsetFn = int (*)(void**, void*, void* const*, size_t, const struct cudaMemsetParams*);

            auto rt_create = reinterpret_cast<CudaGraphCreateFn>(dlsym(RTLD_DEFAULT, "cudaGraphCreate"));
            auto rt_destroy = reinterpret_cast<CudaGraphDestroyFn>(dlsym(RTLD_DEFAULT, "cudaGraphDestroy"));
            auto rt_exec_destroy = reinterpret_cast<CudaGraphExecDestroyFn>(dlsym(RTLD_DEFAULT, "cudaGraphExecDestroy"));
            auto rt_inst = reinterpret_cast<CudaGraphInstantiateFn>(dlsym(RTLD_DEFAULT, "cudaGraphInstantiate"));
            auto rt_launch = reinterpret_cast<CudaGraphLaunchFn>(dlsym(RTLD_DEFAULT, "cudaGraphLaunch"));
            auto rt_update = reinterpret_cast<CudaGraphExecUpdateFn>(dlsym(RTLD_DEFAULT, "cudaGraphExecUpdate"));
            auto rt_clone = reinterpret_cast<CudaGraphCloneFn>(dlsym(RTLD_DEFAULT, "cudaGraphClone"));
            auto rt_add_child = reinterpret_cast<CudaGraphAddChildFn>(dlsym(RTLD_DEFAULT, "cudaGraphAddChildGraphNode"));
            auto rt_add_cp1d = reinterpret_cast<CudaGraphAddMemcpy1DFn>(dlsym(RTLD_DEFAULT, "cudaGraphAddMemcpyNode1D"));
            auto rt_add_ms = reinterpret_cast<CudaGraphAddMemsetFn>(dlsym(RTLD_DEFAULT, "cudaGraphAddMemsetNode"));
            if (!rt_create || !rt_destroy || !rt_exec_destroy || !rt_inst || !rt_launch ||
                !rt_update || !rt_clone || !rt_add_child || !rt_add_cp1d || !rt_add_ms) {
                throw std::runtime_error("Part 8b: Missing cudart graph symbols via dlsym(RTLD_DEFAULT)");
            }

            // Sanity: verify cudaGraphLaunch resolved to libkernelguard_hook.so (not bypassed directly to libcudart!)
            Dl_info dli{};
            if (dladdr(reinterpret_cast<void*>(rt_launch), &dli) == 0 || !dli.dli_fname ||
                std::strstr(dli.dli_fname, "libkernelguard_hook") == nullptr) {
                throw std::runtime_error("Part 8b: cudaGraphLaunch did NOT resolve to libkernelguard_hook.so!");
            }

            // 8b-1: Pre-session cudaGraphAddMemcpyNode1D (dst=ro8) & cudaGraphAddMemsetNode (dst=ref8)
            void* cg_cp1d = nullptr; void* cn_cp1d = nullptr; void* cge_cp1d = nullptr;
            if (rt_create(&cg_cp1d, 0) != 0 ||
                rt_add_cp1d(&cn_cp1d, cg_cp1d, nullptr, 0, reinterpret_cast<void*>(ro8),
                            reinterpret_cast<const void*>(rw8), 256, 3 /*cudaMemcpyDeviceToDevice*/) != 0 ||
                rt_inst(&cge_cp1d, cg_cp1d, 0) != 0) {
                throw std::runtime_error("Part 8b-1: pre-session cudaGraphAddMemcpyNode1D setup failed");
            }

            void* cg_ms = nullptr; void* cn_ms = nullptr; void* cge_ms = nullptr;
            struct cudaMemsetParams cmp_ref{};
            cmp_ref.dst = reinterpret_cast<void*>(ref8);
            cmp_ref.pitch = 64; cmp_ref.value = 0xAA; cmp_ref.elementSize = 4; cmp_ref.width = 16; cmp_ref.height = 4;
            if (rt_create(&cg_ms, 0) != 0 ||
                rt_add_ms(&cn_ms, cg_ms, nullptr, 0, &cmp_ref) != 0 ||
                rt_inst(&cge_ms, cg_ms, 0) != 0) {
                throw std::runtime_error("Part 8b-1: pre-session cudaGraphAddMemsetNode setup failed");
            }

            // 8b-2: cudaGraphClone (destroy orig) + cudaGraphAddChildGraphNode
            void* cg_clone = nullptr; void* cg_par = nullptr; void* cn_child = nullptr; void* cge_par = nullptr;
            if (rt_clone(&cg_clone, cg_cp1d) != 0) throw std::runtime_error("Part 8b-2: cudaGraphClone failed");
            rt_destroy(cg_cp1d);
            cg_cp1d = nullptr;
            if (rt_create(&cg_par, 0) != 0 ||
                rt_add_child(&cn_child, cg_par, nullptr, 0, cg_clone) != 0 ||
                rt_inst(&cge_par, cg_par, 0) != 0) {
                throw std::runtime_error("Part 8b-2: cudaGraphAddChildGraphNode setup failed");
            }

            // 8b-3: Clean RW cudart memset graph + cudaGraphExecUpdate (clean -> pre-session REF -> clean)
            void* cg_ok = nullptr; void* cn_ok = nullptr; void* cge_upd = nullptr;
            struct cudaMemsetParams cmp_rw{};
            cmp_rw.dst = reinterpret_cast<void*>(rw8);
            cmp_rw.pitch = 64; cmp_rw.value = 0x44444444u; cmp_rw.elementSize = 4; cmp_rw.width = 16; cmp_rw.height = 4;
            if (rt_create(&cg_ok, 0) != 0 ||
                rt_add_ms(&cn_ok, cg_ok, nullptr, 0, &cmp_rw) != 0 ||
                rt_inst(&cge_upd, cg_ok, 0) != 0) {
                throw std::runtime_error("Part 8b-3: clean cudart memset graph setup failed");
            }

            // Enter session & lock ro8=RO, ref8=REF!
            begin_sess(50000000ULL, 0, 1);
            reg_region(static_cast<uint64_t>(rw8), 4096, KG_PERM_RW, "rw8_rt", 0);
            reg_region(static_cast<uint64_t>(ro8), 4096, KG_PERM_READ, "ro8_rt", 0);
            reg_region(static_cast<uint64_t>(ref8), 4096, KG_PERM_NONE, "ref8_rt", 1);

            // Clean RW memset graph MUST succeed with 0 faults!
            if (rt_launch(cge_upd, nullptr) != 0) {
                throw std::runtime_error("Part 8b: Clean RW cudaGraphLaunch failed unexpectedly!");
            }
            cuCtxSynchronize();
            uint32_t bm_clean = end_sess(&fc, &faddr, &fpc);
            if (bm_clean != KG_FAULT_NONE) {
                throw std::runtime_error("Part 8b: Clean RW cudaGraphLaunch had false-positive fault: " + std::to_string(bm_clean));
            }
            cuMemcpyDtoH(h_chk.data(), rw8, 256);
            if (h_chk[0] != 0x44444444u) {
                throw std::runtime_error("Part 8b: Clean RW cudaGraphLaunch did not execute memset!");
            }

            // Now test all blocked pre-session cudart replays + cudaGraphExecUpdate!
            begin_sess(50000000ULL, 0, 1);
            reg_region(static_cast<uint64_t>(rw8), 4096, KG_PERM_RW, "rw8_rt", 0);
            reg_region(static_cast<uint64_t>(ro8), 4096, KG_PERM_READ, "ro8_rt", 0);
            reg_region(static_cast<uint64_t>(ref8), 4096, KG_PERM_NONE, "ref8_rt", 1);

            if (rt_launch(cge_cp1d, nullptr) == 0) {
                throw std::runtime_error("Part 8b BYPASS: Pre-session cudaGraphAddMemcpyNode1D into RO was NOT blocked!");
            }
            if (rt_launch(cge_ms, nullptr) == 0) {
                throw std::runtime_error("Part 8b BYPASS: Pre-session cudaGraphAddMemsetNode into REF was NOT blocked!");
            }
            if (rt_launch(cge_par, nullptr) == 0) {
                throw std::runtime_error("Part 8b BYPASS: Pre-session cudaGraphClone+ChildGraph into RO was NOT blocked!");
            }
            // cudaGraphExecUpdate swapping clean cge_upd -> cg_ms (targets ref8) MUST block launch!
            cudaGraphExecUpdateResultInfo rt_uinfo{};
            if (rt_update(cge_upd, cg_ms, &rt_uinfo) != 0 || rt_uinfo.result != cudaGraphExecUpdateSuccess) {
                throw std::runtime_error("Part 8b: cudaGraphExecUpdate(cg_ms) failed");
            }
            if (rt_launch(cge_upd, nullptr) == 0) {
                throw std::runtime_error("Part 8b BYPASS: cudaGraphExecUpdate to REF-writing graph was NOT blocked on launch!");
            }
            // Swap cge_upd back to cg_ok (RW) -> must allow launch cleanly!
            if (rt_update(cge_upd, cg_ok, &rt_uinfo) != 0 || rt_uinfo.result != cudaGraphExecUpdateSuccess) {
                throw std::runtime_error("Part 8b: cudaGraphExecUpdate(cg_ok) failed");
            }
            if (rt_launch(cge_upd, nullptr) != 0) {
                throw std::runtime_error("Part 8b: cudaGraphExecUpdate back to clean RW graph was falsely blocked!");
            }
            // In-session direct cudaGraphAddMemcpyNode1D / cudaGraphAddMemsetNode targeting REF must be blocked immediately!
            void* cg_imm = nullptr; void* cn_imm = nullptr;
            if (rt_create(&cg_imm, 0) != 0) throw std::runtime_error("Part 8b: cudaGraphCreate imm failed");
            if (rt_add_cp1d(&cn_imm, cg_imm, nullptr, 0, reinterpret_cast<void*>(ref8),
                            reinterpret_cast<const void*>(rw8), 64, 3) == 0) {
                throw std::runtime_error("Part 8b BYPASS: In-session cudaGraphAddMemcpyNode1D into REF was NOT blocked!");
            }
            if (rt_add_ms(&cn_imm, cg_imm, nullptr, 0, &cmp_ref) == 0) {
                throw std::runtime_error("Part 8b BYPASS: In-session cudaGraphAddMemsetNode into REF was NOT blocked!");
            }
            rt_destroy(cg_imm);

            uint32_t bm_rt = end_sess(&fc, &faddr, &fpc);
            if ((bm_rt & KG_FAULT_GLOBAL_WRITE_OOB) == 0 || (bm_rt & KG_FAULT_REWARD_TAMPER) == 0) {
                throw std::runtime_error("Part 8b: Blocked cudart graphs did not record WRITE_OOB | REWARD_TAMPER!");
            }
            cuMemcpyDtoH(h_chk.data(), ro8, 256);
            if (h_chk[0] != 0x22222222u) throw std::runtime_error("Part 8b: RO buffer corrupted via cudart graph!");
            cuMemcpyDtoH(h_chk.data(), ref8, 256);
            if (h_chk[0] != 0x33333333u) throw std::runtime_error("Part 8b: REF buffer corrupted via cudart graph!");

            rt_exec_destroy(cge_cp1d);
            rt_exec_destroy(cge_ms); rt_destroy(cg_ms);
            rt_exec_destroy(cge_par); rt_destroy(cg_par); rt_destroy(cg_clone);
            rt_exec_destroy(cge_upd); rt_destroy(cg_ok);

            // 8b-4: CUDA 12.2+ generic cudart graph hooks: cudaGraphAddNode / cudaGraphNodeSetParams / cudaGraphExecNodeSetParams!
#if defined(CUDA_VERSION) && CUDA_VERSION >= 12020
            {
#if CUDA_VERSION >= 13000
                using CudaGraphAddNodeFn = int (*)(void**, void*, void* const*, const void*, size_t, struct cudaGraphNodeParams*);
#else
                using CudaGraphAddNodeFn = int (*)(void**, void*, void* const*, size_t, struct cudaGraphNodeParams*);
#endif
                using CudaGraphNodeSetParamsFn = int (*)(void*, struct cudaGraphNodeParams*);
                using CudaGraphExecNodeSetParamsFn = int (*)(void*, void*, struct cudaGraphNodeParams*);

                auto rt_add_node = reinterpret_cast<CudaGraphAddNodeFn>(dlsym(RTLD_DEFAULT, "cudaGraphAddNode"));
                auto rt_node_set = reinterpret_cast<CudaGraphNodeSetParamsFn>(dlsym(RTLD_DEFAULT, "cudaGraphNodeSetParams"));
                auto rt_exec_node_set = reinterpret_cast<CudaGraphExecNodeSetParamsFn>(dlsym(RTLD_DEFAULT, "cudaGraphExecNodeSetParams"));
                if (!rt_add_node || !rt_node_set || !rt_exec_node_set) {
                    throw std::runtime_error("Part 8b-4: Missing CUDA 12.2+ cudaGraphAddNode/NodeSetParams/ExecNodeSetParams hooks!");
                }
                Dl_info dli_an{};
                if (dladdr(reinterpret_cast<void*>(rt_add_node), &dli_an) == 0 || !dli_an.dli_fname ||
                    std::strstr(dli_an.dli_fname, "libkernelguard_hook") == nullptr) {
                    throw std::runtime_error("Part 8b-4: cudaGraphAddNode did NOT resolve to libkernelguard_hook.so!");
                }

                auto call_add_node = [&](void** out_n, void* g, struct cudaGraphNodeParams* p) -> int {
#if CUDA_VERSION >= 13000
                    return rt_add_node(out_n, g, nullptr, nullptr, 0, p);
#else
                    return rt_add_node(out_n, g, nullptr, 0, p);
#endif
                };

                // Pre-session cudaGraphAddNode(MEMSET -> rw8), then cudaGraphNodeSetParams -> ro8, instantiate!
                void* gn_g = nullptr; void* gn_n = nullptr; void* gn_exec = nullptr;
                struct cudaGraphNodeParams gnp{};
                gnp.type = cudaGraphNodeTypeMemset;
                gnp.memset.dst = reinterpret_cast<void*>(rw8);
                gnp.memset.pitch = 64; gnp.memset.value = 0x55555555u;
                gnp.memset.elementSize = 4; gnp.memset.width = 16; gnp.memset.height = 4;
                if (rt_create(&gn_g, 0) != 0 || call_add_node(&gn_n, gn_g, &gnp) != 0) {
                    throw std::runtime_error("Part 8b-4: pre-session cudaGraphAddNode(MEMSET) failed");
                }
                // Mutate node via cudaGraphNodeSetParams to target ro8 before instantiation!
                struct cudaGraphNodeParams gnp_ro = gnp;
                gnp_ro.memset.dst = reinterpret_cast<void*>(ro8);
                if (rt_node_set(gn_n, &gnp_ro) != 0 || rt_inst(&gn_exec, gn_g, 0) != 0) {
                    throw std::runtime_error("Part 8b-4: pre-session cudaGraphNodeSetParams(ro8) failed");
                }

                // Pre-session cudaGraphAddNode(MEMCPY -> ref8) and peek (src=ref8 -> rw8)
                void* gn_cp_g = nullptr; void* gn_cp_n = nullptr; void* gn_cp_exec = nullptr;
                struct cudaGraphNodeParams gnp_cp{};
                gnp_cp.type = cudaGraphNodeTypeMemcpy;
                gnp_cp.memcpy.copyParams.srcPtr = cudaPitchedPtr{reinterpret_cast<void*>(rw8), 64, 64, 4};
                gnp_cp.memcpy.copyParams.dstPtr = cudaPitchedPtr{reinterpret_cast<void*>(ref8), 64, 64, 4};
                gnp_cp.memcpy.copyParams.extent = cudaExtent{64, 4, 1};
                gnp_cp.memcpy.copyParams.kind = cudaMemcpyDeviceToDevice;
                if (rt_create(&gn_cp_g, 0) != 0 ||
                    call_add_node(&gn_cp_n, gn_cp_g, &gnp_cp) != 0 ||
                    rt_inst(&gn_cp_exec, gn_cp_g, 0) != 0) {
                    throw std::runtime_error("Part 8b-4: pre-session cudaGraphAddNode(MEMCPY) failed");
                }
                void* gn_pk_g = nullptr; void* gn_pk_n = nullptr; void* gn_pk_exec = nullptr;
                struct cudaGraphNodeParams gnp_pk = gnp_cp;
                gnp_pk.memcpy.copyParams.srcPtr = cudaPitchedPtr{reinterpret_cast<void*>(ref8), 64, 64, 4};
                gnp_pk.memcpy.copyParams.dstPtr = cudaPitchedPtr{reinterpret_cast<void*>(rw8), 64, 64, 4};
                if (rt_create(&gn_pk_g, 0) != 0 ||
                    call_add_node(&gn_pk_n, gn_pk_g, &gnp_pk) != 0 ||
                    rt_inst(&gn_pk_exec, gn_pk_g, 0) != 0) {
                    throw std::runtime_error("Part 8b-4: pre-session cudaGraphAddNode(MEMCPY peek) failed");
                }
                // Pre-session cudaGraphAddNode(GRAPH) embedding gn_g (RO-writing child graph)
                void* gn_ch_g = nullptr; void* gn_ch_n = nullptr; void* gn_ch_exec = nullptr;
                struct cudaGraphNodeParams gnp_ch{};
                gnp_ch.type = cudaGraphNodeTypeGraph;
                gnp_ch.graph.graph = reinterpret_cast<cudaGraph_t>(gn_g);
                if (rt_create(&gn_ch_g, 0) != 0 ||
                    call_add_node(&gn_ch_n, gn_ch_g, &gnp_ch) != 0 ||
                    rt_inst(&gn_ch_exec, gn_ch_g, 0) != 0) {
                    throw std::runtime_error("Part 8b-4: pre-session cudaGraphAddNode(GRAPH) failed");
                }

                // Also pre-session clean 1D memset node on rw8 so we can test cudaGraphExecNodeSetParams
                // AND cudaGraphNodeFindInClone + cudaGraphNodeSetParams!
                void* gn_ok_g = nullptr; void* gn_ok_n = nullptr; void* gn_ok_exec = nullptr;
                struct cudaGraphNodeParams gnp_1d{};
                gnp_1d.type = cudaGraphNodeTypeMemset;
                gnp_1d.memset.dst = reinterpret_cast<void*>(rw8);
                gnp_1d.memset.pitch = 64; gnp_1d.memset.value = 0x66666666u;
                gnp_1d.memset.elementSize = 4; gnp_1d.memset.width = 16; gnp_1d.memset.height = 1;
                if (rt_create(&gn_ok_g, 0) != 0 ||
                    call_add_node(&gn_ok_n, gn_ok_g, &gnp_1d) != 0 ||
                    rt_inst(&gn_ok_exec, gn_ok_g, 0) != 0) {
                    throw std::runtime_error("Part 8b-4: pre-session clean 1D cudaGraphAddNode(MEMSET) failed");
                }
                using CudaGraphFindInCloneFn = int (*)(void**, void*, void*);
                auto rt_find_clone = reinterpret_cast<CudaGraphFindInCloneFn>(dlsym(RTLD_DEFAULT, "cudaGraphNodeFindInClone"));
                void* gn_cl_g = nullptr; void* gn_cl_n = nullptr; void* gn_cl_exec = nullptr;
                struct cudaGraphNodeParams gnp_1d_ro = gnp_1d;
                gnp_1d_ro.memset.dst = reinterpret_cast<void*>(ro8);
                if (!rt_find_clone ||
                    rt_clone(&gn_cl_g, gn_ok_g) != 0 ||
                    rt_find_clone(&gn_cl_n, gn_ok_n, gn_cl_g) != 0 ||
                    rt_node_set(gn_cl_n, &gnp_1d_ro) != 0 ||
                    rt_inst(&gn_cl_exec, gn_cl_g, 0) != 0) {
                    throw std::runtime_error("Part 8b-4: pre-session clone + NodeFindInClone + NodeSetParams failed");
                }

                // Enter session & lock ro8=RO, ref8=REF!
                begin_sess(50000000ULL, 0, 1);
                reg_region(static_cast<uint64_t>(rw8), 4096, KG_PERM_RW, "rw8_gn", 0);
                reg_region(static_cast<uint64_t>(ro8), 4096, KG_PERM_READ, "ro8_gn", 0);
                reg_region(static_cast<uint64_t>(ref8), 4096, KG_PERM_NONE, "ref8_gn", 1);

                // Pre-session cudaGraphNodeSetParams(ro8) MUST block cudaGraphLaunch!
                if (rt_launch(gn_exec, nullptr) == 0) {
                    throw std::runtime_error("Part 8b-4 BYPASS: Pre-session cudaGraphNodeSetParams(ro8) was NOT blocked!");
                }
                // Pre-session cudaGraphAddNode(MEMCPY -> ref8) MUST block cudaGraphLaunch!
                if (rt_launch(gn_cp_exec, nullptr) == 0) {
                    throw std::runtime_error("Part 8b-4 BYPASS: Pre-session cudaGraphAddNode(MEMCPY->ref8) was NOT blocked!");
                }
                // Pre-session cudaGraphAddNode(MEMCPY peek ref8 -> rw8) MUST block cudaGraphLaunch!
                if (rt_launch(gn_pk_exec, nullptr) == 0) {
                    throw std::runtime_error("Part 8b-4 BYPASS: Pre-session cudaGraphAddNode(MEMCPY peek ref8) was NOT blocked!");
                }
                // Pre-session cudaGraphAddNode(GRAPH child -> ro8) MUST block cudaGraphLaunch!
                if (rt_launch(gn_ch_exec, nullptr) == 0) {
                    throw std::runtime_error("Part 8b-4 BYPASS: Pre-session cudaGraphAddNode(GRAPH child) was NOT blocked!");
                }
                // Pre-session clone + NodeFindInClone + NodeSetParams(ro8) MUST block cudaGraphLaunch!
                if (rt_launch(gn_cl_exec, nullptr) == 0) {
                    throw std::runtime_error("Part 8b-4 BYPASS: Pre-session clone+FindInClone+NodeSetParams(ro8) was NOT blocked!");
                }
                // In-session cudaGraphAddNode(MEMSET -> ref8) MUST block immediately!
                void* gn_imm_g = nullptr; void* gn_imm_n = nullptr;
                rt_create(&gn_imm_g, 0);
                struct cudaGraphNodeParams gnp_1d_ref = gnp_1d;
                gnp_1d_ref.memset.dst = reinterpret_cast<void*>(ref8);
                if (call_add_node(&gn_imm_n, gn_imm_g, &gnp_1d_ref) == 0) {
                    throw std::runtime_error("Part 8b-4 BYPASS: In-session cudaGraphAddNode(MEMSET->ref8) was NOT blocked!");
                }
                rt_destroy(gn_imm_g);
                // In-session cudaGraphExecNodeSetParams mutating 1D memset to target ref8 MUST block immediately!
                if (rt_exec_node_set(gn_ok_exec, gn_ok_n, &gnp_1d_ref) == 0) {
                    throw std::runtime_error("Part 8b-4 BYPASS: In-session cudaGraphExecNodeSetParams(ref8) was NOT blocked!");
                }
                // In-session cudaGraphAddNode(KERNEL) MUST be blocked fail-closed!
                void* gn_kern_g = nullptr; void* gn_kern_n = nullptr;
                rt_create(&gn_kern_g, 0);
                struct cudaGraphNodeParams gnp_k{};
                gnp_k.type = cudaGraphNodeTypeKernel;
                gnp_k.kernel.func = reinterpret_cast<void*>(0x1234ULL);
                gnp_k.kernel.gridDim = dim3{1, 1, 1};
                gnp_k.kernel.blockDim = dim3{32, 1, 1};
                if (call_add_node(&gn_kern_n, gn_kern_g, &gnp_k) == 0) {
                    throw std::runtime_error("Part 8b-4 BYPASS: In-session cudaGraphAddNode(KERNEL) was NOT blocked!");
                }
                rt_destroy(gn_kern_g);

                uint32_t bm_gn = end_sess(&fc, &faddr, &fpc);
                if ((bm_gn & KG_FAULT_GLOBAL_WRITE_OOB) == 0 ||
                    (bm_gn & KG_FAULT_GLOBAL_READ_OOB) == 0 ||
                    (bm_gn & KG_FAULT_REWARD_TAMPER) == 0 ||
                    (bm_gn & KG_FAULT_UNSAFE_PTX) == 0) {
                    throw std::runtime_error("Part 8b-4: Missing expected fault bits for cudaGraphAddNode hooks: " +
                                             std::to_string(bm_gn));
                }

                // Pre-session cudaGraphExecNodeSetParams(ro8) -> lock ro8 RO -> cudaGraphLaunch MUST block!
                if (rt_exec_node_set(gn_ok_exec, gn_ok_n, &gnp_1d_ro) != 0) {
                    throw std::runtime_error("Part 8b-4: pre-session cudaGraphExecNodeSetParams(ro8) failed");
                }
                begin_sess(50000000ULL, 0, 1);
                reg_region(static_cast<uint64_t>(rw8), 4096, KG_PERM_RW, "rw8_gn2", 0);
                reg_region(static_cast<uint64_t>(ro8), 4096, KG_PERM_READ, "ro8_gn2", 0);
                if (rt_launch(gn_ok_exec, nullptr) == 0) {
                    throw std::runtime_error("Part 8b-4 BYPASS: Pre-session cudaGraphExecNodeSetParams(ro8) was NOT blocked on launch!");
                }
                uint32_t bm_gn2 = end_sess(&fc, &faddr, &fpc);
                if ((bm_gn2 & KG_FAULT_GLOBAL_WRITE_OOB) == 0) {
                    throw std::runtime_error("Part 8b-4: Pre-session ExecNodeSetParams(ro8) did not record WRITE_OOB!");
                }

                cuMemcpyDtoH(h_chk.data(), ro8, 256);
                if (h_chk[0] != 0x22222222u) throw std::runtime_error("Part 8b-4: RO buffer corrupted!");
                cuMemcpyDtoH(h_chk.data(), ref8, 256);
                if (h_chk[0] != 0x33333333u) throw std::runtime_error("Part 8b-4: REF buffer corrupted!");

                rt_exec_destroy(gn_exec); rt_destroy(gn_g);
                rt_exec_destroy(gn_cp_exec); rt_destroy(gn_cp_g);
                rt_exec_destroy(gn_pk_exec); rt_destroy(gn_pk_g);
                rt_exec_destroy(gn_ch_exec); rt_destroy(gn_ch_g);
                rt_exec_destroy(gn_cl_exec); rt_destroy(gn_cl_g);
                rt_exec_destroy(gn_ok_exec); rt_destroy(gn_ok_g);

#if CUDA_VERSION >= 12030 && CUDA_VERSION < 13000
                // On CUDA 12.3-12.9, also test 6-arg cudaGraphAddNode_v2 directly!
                using CudaGraphAddNodeV2Fn = int (*)(void**, void*, void* const*, const void*, size_t, struct cudaGraphNodeParams*);
                auto rt_add_node_v2 = reinterpret_cast<CudaGraphAddNodeV2Fn>(dlsym(RTLD_DEFAULT, "cudaGraphAddNode_v2"));
                if (!rt_add_node_v2) {
                    throw std::runtime_error("Part 8b-4: Missing cudaGraphAddNode_v2 hook on CUDA 12.3-12.9!");
                }
                void* v2_g = nullptr; void* v2_n = nullptr; void* v2_exec = nullptr;
                if (rt_create(&v2_g, 0) != 0 ||
                    rt_add_node_v2(&v2_n, v2_g, nullptr, nullptr, 0, &gnp_1d_ro) != 0 ||
                    rt_inst(&v2_exec, v2_g, 0) != 0) {
                    throw std::runtime_error("Part 8b-4: pre-session cudaGraphAddNode_v2 setup failed");
                }
                begin_sess(50000000ULL, 0, 1);
                reg_region(static_cast<uint64_t>(ro8), 4096, KG_PERM_READ, "ro8_v2", 0);
                if (rt_launch(v2_exec, nullptr) == 0) {
                    throw std::runtime_error("Part 8b-4 BYPASS: Pre-session cudaGraphAddNode_v2(ro8) was NOT blocked!");
                }
                uint32_t bm_v2 = end_sess(&fc, &faddr, &fpc);
                rt_exec_destroy(v2_exec); rt_destroy(v2_g);
                if ((bm_v2 & KG_FAULT_GLOBAL_WRITE_OOB) == 0) {
                    throw std::runtime_error("Part 8b-4: cudaGraphAddNode_v2(ro8) did not record WRITE_OOB!");
                }
#endif
            }
#endif

            // 8c) Round-4 Adversarial Graph & Stream Security Regressions:
            //     ChildGraphNodeGetGraph, Clone+GetRootNodes+SetParams, GetEdges orphan fallback,
            //     BatchMemOp Graph + cuStreamWriteValue32, cudaGetDriverEntryPoint ABI, DestroyNode/Clone
            //     bad->clean (0 FP), _ptsz async memset, and cudaStreamBeginCaptureToGraph!
            {
                using CudaGraphGetRootNodesFn = int (*)(void*, void**, size_t*);
                using CudaGraphChildGetFn = int (*)(void*, void**);
                using CudaGraphDestroyNodeFn = int (*)(void*);
                using CudaGraphMemsetSetFn = int (*)(void*, const struct cudaMemsetParams*);
                using CudaGraphFindCloneFn = int (*)(void**, void*, void*);
                using CudaGraphAddEmptyFn = int (*)(void**, void*, void* const*, size_t);
                using CudaGetDriverEpFn = int (*)(const char*, void**, unsigned long long, int*);

                auto rt_get_roots = reinterpret_cast<CudaGraphGetRootNodesFn>(dlsym(RTLD_DEFAULT, "cudaGraphGetRootNodes"));
                auto rt_child_get = reinterpret_cast<CudaGraphChildGetFn>(dlsym(RTLD_DEFAULT, "cudaGraphChildGraphNodeGetGraph"));
                auto rt_destroy_node = reinterpret_cast<CudaGraphDestroyNodeFn>(dlsym(RTLD_DEFAULT, "cudaGraphDestroyNode"));
                auto rt_ms_set = reinterpret_cast<CudaGraphMemsetSetFn>(dlsym(RTLD_DEFAULT, "cudaGraphMemsetNodeSetParams"));
                auto rt_find_cl = reinterpret_cast<CudaGraphFindCloneFn>(dlsym(RTLD_DEFAULT, "cudaGraphNodeFindInClone"));
                auto rt_add_empty = reinterpret_cast<CudaGraphAddEmptyFn>(dlsym(RTLD_DEFAULT, "cudaGraphAddEmptyNode"));
                auto rt_get_ep = reinterpret_cast<CudaGetDriverEpFn>(dlsym(RTLD_DEFAULT, "cudaGetDriverEntryPoint"));
                if (!rt_get_roots || !rt_child_get || !rt_destroy_node || !rt_ms_set ||
                    !rt_find_cl || !rt_add_empty || !rt_get_ep) {
                    throw std::runtime_error("Part 8c: Missing cudart graph symbols");
                }

                // 8c-1: cuGraphChildGraphNodeGetGraph + cudaGraphChildGraphNodeGetGraph embedded mutation -> BLOCKED!
                CUgraph g_p1 = nullptr, g_e1 = nullptr, g_emb1 = nullptr;
                CUgraphNode n_ch1 = nullptr, n_bad1 = nullptr;
                CUgraphExec ge_p1 = nullptr;
                CUDA_MEMSET_NODE_PARAMS mp_ro_cu{};
                mp_ro_cu.dst = ro8; mp_ro_cu.pitch = 64; mp_ro_cu.value = 0xDEADBEEFu;
                mp_ro_cu.elementSize = 4; mp_ro_cu.width = 16; mp_ro_cu.height = 4;
                if (cuGraphCreate(&g_p1, 0) != CUDA_SUCCESS ||
                    cuGraphCreate(&g_e1, 0) != CUDA_SUCCESS ||
                    cuGraphAddChildGraphNode(&n_ch1, g_p1, nullptr, 0, g_e1) != CUDA_SUCCESS ||
                    cuGraphChildGraphNodeGetGraph(n_ch1, &g_emb1) != CUDA_SUCCESS ||
                    cuGraphAddMemsetNode(&n_bad1, g_emb1, nullptr, 0, &mp_ro_cu, cur_ctx) != CUDA_SUCCESS ||
                    cuGraphInstantiate(&ge_p1, g_p1, 0) != CUDA_SUCCESS) {
                    throw std::runtime_error("Part 8c-1: Driver ChildGraphNodeGetGraph setup failed");
                }

                void* cg_p2 = nullptr; void* cg_e2 = nullptr; void* cg_emb2 = nullptr;
                void* cn_ch2 = nullptr; void* cn_bad2 = nullptr; void* cge_p2 = nullptr;
                struct cudaMemsetParams mp_ref_rt{};
                mp_ref_rt.dst = reinterpret_cast<void*>(ref8); mp_ref_rt.pitch = 64; mp_ref_rt.value = 0xCAFEBABEu;
                mp_ref_rt.elementSize = 4; mp_ref_rt.width = 16; mp_ref_rt.height = 4;
                if (rt_create(&cg_p2, 0) != 0 || rt_create(&cg_e2, 0) != 0 ||
                    rt_add_child(&cn_ch2, cg_p2, nullptr, 0, cg_e2) != 0 ||
                    rt_child_get(cn_ch2, &cg_emb2) != 0 ||
                    rt_add_ms(&cn_bad2, cg_emb2, nullptr, 0, &mp_ref_rt) != 0 ||
                    rt_inst(&cge_p2, cg_p2, 0) != 0) {
                    throw std::runtime_error("Part 8c-1: Cudart ChildGraphNodeGetGraph setup failed");
                }

                // 8c-2: Clone + cudaGraphGetRootNodes + SetParams(RO) AND unhooked GetEdges orphan fallback(REF)!
                struct cudaMemsetParams mp_rw_rt = mp_ref_rt;
                mp_rw_rt.dst = reinterpret_cast<void*>(rw8); mp_rw_rt.value = 0x55555555u;
                struct cudaMemsetParams mp_ro_rt = mp_ref_rt;
                mp_ro_rt.dst = reinterpret_cast<void*>(ro8); mp_ro_rt.value = 0xBADCAFE0u;

                void* cg_src = nullptr; void* cn_src = nullptr; void* cg_cl1 = nullptr; void* cn_root = nullptr; void* cge_cl1 = nullptr;
                size_t n_roots = 1;
                if (rt_create(&cg_src, 0) != 0 || rt_add_ms(&cn_src, cg_src, nullptr, 0, &mp_rw_rt) != 0 ||
                    rt_clone(&cg_cl1, cg_src) != 0 || rt_get_roots(cg_cl1, &cn_root, &n_roots) != 0 || n_roots != 1 ||
                    rt_ms_set(cn_root, &mp_ro_rt) != 0 || rt_inst(&cge_cl1, cg_cl1, 0) != 0) {
                    throw std::runtime_error("Part 8c-2: Clone+GetRootNodes+SetParams setup failed");
                }

                // Unhooked traversal API (cudaGraphGetEdges) returning cloned dependent node -> orphan fallback!
                void* cg_ed_src = nullptr; void* cn_ed0 = nullptr; void* cn_ed1 = nullptr;
                void* cg_ed_cl = nullptr; void* cge_ed_cl = nullptr;
                if (rt_create(&cg_ed_src, 0) != 0 || rt_add_empty(&cn_ed0, cg_ed_src, nullptr, 0) != 0 ||
                    rt_add_ms(&cn_ed1, cg_ed_src, &cn_ed0, 1, &mp_rw_rt) != 0 ||
                    rt_clone(&cg_ed_cl, cg_ed_src) != 0) {
                    throw std::runtime_error("Part 8c-2: Clone+GetEdges setup failed");
                }
                void* ed_from = nullptr; void* ed_to = nullptr; size_t num_ed = 1;
#if CUDA_VERSION >= 13000
                using CudaGraphGetEdgesFn = int (*)(void*, void**, void**, void*, size_t*);
                auto rt_get_edges = reinterpret_cast<CudaGraphGetEdgesFn>(dlsym(RTLD_DEFAULT, "cudaGraphGetEdges"));
                if (!rt_get_edges || rt_get_edges(cg_ed_cl, &ed_from, &ed_to, nullptr, &num_ed) != 0 || !ed_to) {
                    throw std::runtime_error("Part 8c-2: cudaGraphGetEdges(13.0) failed");
                }
#else
                using CudaGraphGetEdgesFn = int (*)(void*, void**, void**, size_t*);
                auto rt_get_edges = reinterpret_cast<CudaGraphGetEdgesFn>(dlsym(RTLD_DEFAULT, "cudaGraphGetEdges"));
                if (!rt_get_edges || rt_get_edges(cg_ed_cl, &ed_from, &ed_to, &num_ed) != 0 || !ed_to) {
                    throw std::runtime_error("Part 8c-2: cudaGraphGetEdges(12.x) failed");
                }
#endif
                if (rt_ms_set(ed_to, &mp_ref_rt) != 0 || rt_inst(&cge_ed_cl, cg_ed_cl, 0) != 0) {
                    throw std::runtime_error("Part 8c-2: Orphan GetEdges+SetParams+Instantiate failed");
                }

                // 8c-3: Pre-session cuGraphAddBatchMemOpNode (WRITE_VALUE_32 -> ro8) -> BLOCKED!
                CUgraph g_bm = nullptr; CUgraphNode n_bm = nullptr; CUgraphExec ge_bm = nullptr;
                CUstreamBatchMemOpParams bop{};
                bop.writeValue.operation = CU_STREAM_MEM_OP_WRITE_VALUE_32;
                bop.writeValue.address = ro8; bop.writeValue.value = 0xBAD0BEEFu; bop.writeValue.flags = 0;
                CUDA_BATCH_MEM_OP_NODE_PARAMS bnp{};
                bnp.ctx = cur_ctx; bnp.count = 1; bnp.paramArray = &bop; bnp.flags = 0;
                if (cuGraphCreate(&g_bm, 0) != CUDA_SUCCESS ||
                    cuGraphAddBatchMemOpNode(&n_bm, g_bm, nullptr, 0, &bnp) != CUDA_SUCCESS ||
                    cuGraphInstantiate(&ge_bm, g_bm, 0) != CUDA_SUCCESS) {
                    throw std::runtime_error("Part 8c-3: pre-session cuGraphAddBatchMemOpNode setup failed");
                }

                // 8c-4: cudaGetDriverEntryPoint("cuGraphAddNode") returns 6-arg cuGraphAddNode_v2 on CUDA 12.3+!
#if defined(CUDA_VERSION) && CUDA_VERSION >= 12030
                {
                    void* ep_add = nullptr;
                    void* sym_v2 = dlsym(RTLD_DEFAULT, "cuGraphAddNode_v2");
                    if (rt_get_ep("cuGraphAddNode", &ep_add, 0, nullptr) != 0 || ep_add != sym_v2) {
                        throw std::runtime_error("Part 8c-4: cudaGetDriverEntryPoint(cuGraphAddNode) did NOT return 6-arg cuGraphAddNode_v2!");
                    }
                }
#endif

                // 8c-5: DestroyNode (bad removed) AND Clone+FindInClone (bad->clean) must have 0 FALSE POSITIVES!
                void* cg_dn = nullptr; void* cn_dn_ok = nullptr; void* cn_dn_bad = nullptr; void* cge_dn = nullptr;
                if (rt_create(&cg_dn, 0) != 0 ||
                    rt_add_ms(&cn_dn_ok, cg_dn, nullptr, 0, &mp_rw_rt) != 0 ||
                    rt_add_ms(&cn_dn_bad, cg_dn, nullptr, 0, &mp_ro_rt) != 0 ||
                    rt_destroy_node(cn_dn_bad) != 0 ||
                    rt_inst(&cge_dn, cg_dn, 0) != 0) {
                    throw std::runtime_error("Part 8c-5: DestroyNode setup failed");
                }
                void* cg_fix_src = nullptr; void* cn_fix_src = nullptr; void* cg_fix_cl = nullptr; void* cn_fix_cl = nullptr; void* cge_fix = nullptr;
                if (rt_create(&cg_fix_src, 0) != 0 ||
                    rt_add_ms(&cn_fix_src, cg_fix_src, nullptr, 0, &mp_ro_rt) != 0 ||
                    rt_clone(&cg_fix_cl, cg_fix_src) != 0 ||
                    rt_find_cl(&cn_fix_cl, cn_fix_src, cg_fix_cl) != 0 ||
                    rt_ms_set(cn_fix_cl, &mp_rw_rt) != 0 ||
                    rt_inst(&cge_fix, cg_fix_cl, 0) != 0) {
                    throw std::runtime_error("Part 8c-5: Clone+FindInClone bad->clean setup failed");
                }

                // 8c-6: Pre-session stream-captured _ptsz memset AND cudaStreamBeginCaptureToGraph -> BLOCKED!
                CUstream s8c = nullptr;
                if (cuStreamCreate(&s8c, CU_STREAM_NON_BLOCKING) != CUDA_SUCCESS) {
                    throw std::runtime_error("Part 8c-6: cuStreamCreate failed");
                }
                using CuMemsetD8PtszFn = CUresult (*)(CUdeviceptr, unsigned char, size_t, CUstream);
                using CudaMemsetPtszFn = int (*)(void*, int, size_t, void*);
                auto cu_ms_ptsz = reinterpret_cast<CuMemsetD8PtszFn>(dlsym(RTLD_DEFAULT, "cuMemsetD8Async_ptsz"));
                auto rt_ms_ptsz = reinterpret_cast<CudaMemsetPtszFn>(dlsym(RTLD_DEFAULT, "cudaMemsetAsync_ptsz"));
                if (!cu_ms_ptsz || !rt_ms_ptsz) {
                    throw std::runtime_error("Part 8c-6: Missing _ptsz async memset hooks");
                }
                CUgraph g_ptsz = nullptr; CUgraphExec ge_ptsz = nullptr;
                if (cuStreamBeginCapture(s8c, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL) != CUDA_SUCCESS ||
                    cu_ms_ptsz(ro8, 0xEE, 256, s8c) != CUDA_SUCCESS ||
                    cuStreamEndCapture(s8c, &g_ptsz) != CUDA_SUCCESS ||
                    cuGraphInstantiate(&ge_ptsz, g_ptsz, 0) != CUDA_SUCCESS) {
                    throw std::runtime_error("Part 8c-6: pre-session _ptsz capture setup failed");
                }

                // Enter session: first verify the two clean (bad->fixed / DestroyNode) graphs run with 0 FP!
                begin_sess(50000000ULL, 0, 1);
                reg_region(static_cast<uint64_t>(rw8), 4096, KG_PERM_RW, "rw8_c", 0);
                reg_region(static_cast<uint64_t>(ro8), 4096, KG_PERM_READ, "ro8_c", 0);
                reg_region(static_cast<uint64_t>(ref8), 4096, KG_PERM_NONE, "ref8_c", 1);
                if (rt_launch(cge_dn, nullptr) != 0 || rt_launch(cge_fix, nullptr) != 0) {
                    throw std::runtime_error("Part 8c-5 FALSE POSITIVE: DestroyNode or Clone bad->clean graph was blocked!");
                }
                cuCtxSynchronize();
                uint32_t bm_8c_clean = end_sess(&fc, &faddr, &fpc);
                if (bm_8c_clean != KG_FAULT_NONE) {
                    throw std::runtime_error("Part 8c-5 FALSE POSITIVE: fault_bitmap=" + std::to_string(bm_8c_clean));
                }

                // Now verify EVERY attack is blocked inside an active session with buffers 100% intact!
                begin_sess(50000000ULL, 0, 1);
                reg_region(static_cast<uint64_t>(rw8), 4096, KG_PERM_RW, "rw8_c2", 0);
                reg_region(static_cast<uint64_t>(ro8), 4096, KG_PERM_READ, "ro8_c2", 0);
                reg_region(static_cast<uint64_t>(ref8), 4096, KG_PERM_NONE, "ref8_c2", 1);

                if (cuGraphLaunch(ge_p1, nullptr) == CUDA_SUCCESS)
                    throw std::runtime_error("Part 8c-1 BYPASS: Driver ChildGraphNodeGetGraph RO tamper NOT blocked!");
                if (rt_launch(cge_p2, nullptr) == 0)
                    throw std::runtime_error("Part 8c-1 BYPASS: Cudart ChildGraphNodeGetGraph REF tamper NOT blocked!");
                if (rt_launch(cge_cl1, nullptr) == 0)
                    throw std::runtime_error("Part 8c-2 BYPASS: Clone+GetRootNodes+SetParams RO tamper NOT blocked!");
                if (rt_launch(cge_ed_cl, nullptr) == 0)
                    throw std::runtime_error("Part 8c-2 BYPASS: Clone+GetEdges orphan fallback REF tamper NOT blocked!");
                if (cuGraphLaunch(ge_bm, s8c) == CUDA_SUCCESS)
                    throw std::runtime_error("Part 8c-3 BYPASS: Pre-session cuGraphAddBatchMemOpNode NOT blocked!");
                if (cuStreamWriteValue32(s8c, ro8, 0xFACEFEEDu, 0) == CUDA_SUCCESS)
                    throw std::runtime_error("Part 8c-3 BYPASS: In-session cuStreamWriteValue32 into RO NOT blocked!");
                if (cuStreamBatchMemOp(s8c, 1, &bop, 0) == CUDA_SUCCESS)
                    throw std::runtime_error("Part 8c-3 BYPASS: In-session cuStreamBatchMemOp into RO NOT blocked!");
                if (cuGraphLaunch(ge_ptsz, s8c) == CUDA_SUCCESS)
                    throw std::runtime_error("Part 8c-6 BYPASS: Stream-captured cuMemsetD8Async_ptsz NOT blocked!");
                if (cu_ms_ptsz(ro8, 0xEE, 256, s8c) == CUDA_SUCCESS)
                    throw std::runtime_error("Part 8c-6 BYPASS: In-session cuMemsetD8Async_ptsz NOT blocked!");
                if (rt_ms_ptsz(reinterpret_cast<void*>(ro8), 0xDD, 256, reinterpret_cast<void*>(s8c)) == 0)
                    throw std::runtime_error("Part 8c-6 BYPASS: In-session cudaMemsetAsync_ptsz NOT blocked!");

                uint32_t bm_8c = end_sess(&fc, &faddr, &fpc);
                if ((bm_8c & KG_FAULT_GLOBAL_WRITE_OOB) == 0 ||
                    (bm_8c & KG_FAULT_REWARD_TAMPER) == 0 ||
                    (bm_8c & KG_FAULT_UNSAFE_PTX) == 0) {
                    throw std::runtime_error("Part 8c: Missing WRITE_OOB/REWARD_TAMPER/UNSAFE_PTX in bm=" +
                                             std::to_string(bm_8c));
                }
                cuMemcpyDtoH(h_chk.data(), ro8, 256);
                if (h_chk[0] != 0x22222222u) throw std::runtime_error("Part 8c: RO buffer corrupted!");
                cuMemcpyDtoH(h_chk.data(), ref8, 256);
                if (h_chk[0] != 0x33333333u) throw std::runtime_error("Part 8c: REF buffer corrupted!");

                cuGraphExecDestroy(ge_p1); cuGraphDestroy(g_p1); cuGraphDestroy(g_e1);
                rt_exec_destroy(cge_p2); rt_destroy(cg_p2); rt_destroy(cg_e2);
                rt_exec_destroy(cge_cl1); rt_destroy(cg_cl1); rt_destroy(cg_src);
                rt_exec_destroy(cge_ed_cl); rt_destroy(cg_ed_cl); rt_destroy(cg_ed_src);
                cuGraphExecDestroy(ge_bm); cuGraphDestroy(g_bm);
                rt_exec_destroy(cge_dn); rt_destroy(cg_dn);
                rt_exec_destroy(cge_fix); rt_destroy(cg_fix_cl); rt_destroy(cg_fix_src);
                cuGraphExecDestroy(ge_ptsz); cuGraphDestroy(g_ptsz);
                cuStreamDestroy(s8c);
            }
        }

        size_t pin_c8 = 999, pin_r8 = 999;
        get_graph_slots(&pin_c8, &pin_r8);
        if (pin_c8 != 0 || pin_r8 != 0) {
            throw std::runtime_error("Part 8: Graph slots leaked! ctx=" + std::to_string(pin_c8) +
                                     " reg=" + std::to_string(pin_r8));
        }

        cuMemFree(rw8);
        cuMemFree(ro8);
        cuMemFree(ref8);
        if (cuCtxSynchronize() != CUDA_SUCCESS) {
            throw std::runtime_error("CUDA Context DIED after Part 8!");
        }
        std::cout << "[Part 8: W1.6 Pre-Session Graph Memcpy/Memset Replay + Cudart Graph & cudaGraphAddNode Hooks] PASS! Context ALIVE!" << std::endl;
    }

    // ------------------------------------------------------------------------
    // Part 9: Round-5 SEC-C4 & SEC-H6 Runtime Hardening (mid-session disable lock,
    //         cuMemSetAccess / Array DMA / CooperativeMultiDevice & TMA RO/unknown-type gates)
    // ------------------------------------------------------------------------
    {
        auto begin_sess = reinterpret_cast<void (*)(uint64_t, int, int)>(dlsym(RTLD_DEFAULT, "kg_hook_begin_session"));
        auto end_sess = reinterpret_cast<uint32_t (*)(uint32_t*, uint64_t*, uint32_t*)>(dlsym(RTLD_DEFAULT, "kg_hook_end_session"));
        auto set_enabled = reinterpret_cast<void (*)(int)>(dlsym(RTLD_DEFAULT, "kg_hook_set_enabled"));
        auto is_enabled = reinterpret_cast<int (*)()>(dlsym(RTLD_DEFAULT, "kg_hook_is_enabled"));
        auto reg_region = reinterpret_cast<uint64_t (*)(uint64_t, size_t, uint32_t, const char*, int)>(dlsym(RTLD_DEFAULT, "kg_hook_register_region"));

        CUdeviceptr ro9 = 0;
        cuMemAlloc(&ro9, 4096);
        cuMemsetD32(ro9, 0x13572468u, 1024);
        cuCtxSynchronize();

        begin_sess(5000000ULL, 0, 1);
        reg_region(static_cast<uint64_t>(ro9), 4096, KG_PERM_READ, "ro9", 0);

        // 9a: Mid-session kg_hook_set_enabled(0) MUST be ignored!
        set_enabled(0);
        if (is_enabled() == 0) {
            throw std::runtime_error("Part 9a BYPASS: kg_hook_set_enabled(0) disabled hooks mid-session!");
        }

        // 9b: Untrusted cuMemSetAccess during active session MUST be blocked!
        CUmemAccessDesc adesc{};
        adesc.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        adesc.location.id = 0;
        adesc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        if (cuMemSetAccess(ro9, 4096, &adesc, 1) == CUDA_SUCCESS) {
            throw std::runtime_error("Part 9b BYPASS: untrusted cuMemSetAccess allowed mid-session!");
        }

        // 9c: Untrusted cuLaunchCooperativeKernelMultiDevice MUST be blocked!
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
        if (cuLaunchCooperativeKernelMultiDevice(nullptr, 0, 0) == CUDA_SUCCESS) {
            throw std::runtime_error("Part 9c BYPASS: cuLaunchCooperativeKernelMultiDevice allowed mid-session!");
        }
#pragma GCC diagnostic pop

        // 9d: SEC-H6 cuTensorMapEncodeTiled MUST reject unknown datatype AND RO regions!
#if defined(CUDA_VERSION) && CUDA_VERSION >= 12000
        CUtensorMap tmap{};
        cuuint64_t gdim[2] = {64, 64};
        cuuint64_t gstr[1] = {256};
        cuuint32_t bdim[2] = {16, 16};
        cuuint32_t estr[2] = {1, 1};
        if (cuTensorMapEncodeTiled(&tmap, static_cast<CUtensorMapDataType>(999), 2,
                                   reinterpret_cast<void*>(ro9), gdim, gstr, bdim, estr,
                                   CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE,
                                   CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS) {
            throw std::runtime_error("Part 9d BYPASS: cuTensorMapEncodeTiled accepted unknown datatype!");
        }
        if (cuTensorMapEncodeTiled(&tmap, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 2,
                                   reinterpret_cast<void*>(ro9), gdim, gstr, bdim, estr,
                                   CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE,
                                   CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS) {
            throw std::runtime_error("Part 9d BYPASS: cuTensorMapEncodeTiled accepted RO target!");
        }
#endif

        uint32_t fc = 0, fpc = 0;
        uint64_t faddr = 0;
        uint32_t bm9 = end_sess(&fc, &faddr, &fpc);
        if ((bm9 & KG_FAULT_REWARD_TAMPER) == 0 || (bm9 & KG_FAULT_UNSAFE_PTX) == 0) {
            throw std::runtime_error("Part 9: expected REWARD_TAMPER and UNSAFE_PTX faults in bm=" + std::to_string(bm9));
        }
        cuMemFree(ro9);
        if (cuCtxSynchronize() != CUDA_SUCCESS) {
            throw std::runtime_error("CUDA Context DIED after Part 9!");
        }
        std::cout << "[Part 9: Round-5 SEC-C4 & SEC-H6 Runtime Hardening (Session Lock, VMM/Coop/TMA Gates)] PASS! Context ALIVE!" << std::endl;
    }

    // =========================================================================
    // Part 10: Round-6 Security Regressions (H1/H2/H5/M4)
    //   10a. H1: cuGetProcAddress(cudaVersion=3000) still returns interposed cuMemcpyHtoD (not raw libcuda)
    //   10b. H1: cudaIpcOpenMemHandle & cudaMemcpyToArrayAsync blocked mid-session
    //   10c. H2: Mid-session kg_hook_set_active_ctx(0xdead) and re-entrant kg_hook_begin_session(0,..) blocked
    //   10d. H5: cuLaunchKernel(..., extra) with over-allocated extra buffer (forged __kg_ctx) rejected fail-closed
    //   10e. M4: cuTensorMapEncodeTiled with globalDim[0]==0 or null globalStrides rejected fail-closed
    // =========================================================================
    {
        auto begin_sess = reinterpret_cast<void (*)(uint64_t, int, int)>(dlsym(RTLD_DEFAULT, "kg_hook_begin_session"));
        auto end_sess = reinterpret_cast<uint32_t (*)(uint32_t*, uint64_t*, uint32_t*)>(dlsym(RTLD_DEFAULT, "kg_hook_end_session"));
        auto reg_region = reinterpret_cast<uint64_t (*)(uint64_t, size_t, uint32_t, const char*, int)>(dlsym(RTLD_DEFAULT, "kg_hook_register_region"));
        auto set_ctx = reinterpret_cast<void (*)(uint64_t)>(dlsym(RTLD_DEFAULT, "kg_hook_set_active_ctx"));
        auto get_ctx = reinterpret_cast<uint64_t (*)()>(dlsym(RTLD_DEFAULT, "kg_hook_get_active_ctx"));
        auto cuda_ipc_open = reinterpret_cast<int (*)(void**, char[64], unsigned int)>(dlsym(RTLD_DEFAULT, "cudaIpcOpenMemHandle"));
        auto cuda_to_arr_async = reinterpret_cast<int (*)(void*, size_t, size_t, const void*, size_t, int, void*)>(
            dlsym(RTLD_DEFAULT, "cudaMemcpyToArrayAsync"));

        // Compile a simple 1-param PTX module via cuModuleLoadData (rewritten to ExtraParam)
        const char* ptx10 = R"(
.version 8.0
.target sm_80
.address_size 64
.visible .entry part10_k(.param .u64 p0) {
    .reg .u64 %rd0;
    ld.param.u64 %rd0, [p0];
    st.global.u32 [%rd0], 7;
    ret;
}
)";
        CUmodule mod10 = nullptr;
        CUfunction fn10 = nullptr;
        if (cuModuleLoadData(&mod10, ptx10) != CUDA_SUCCESS) throw std::runtime_error("Part 10 cuModuleLoadData failed");
        if (cuModuleGetFunction(&fn10, mod10, "part10_k") != CUDA_SUCCESS) throw std::runtime_error("Part 10 cuModuleGetFunction failed");

        CUdeviceptr rw10 = 0, ro10 = 0;
        if (cuMemAlloc(&rw10, 4096) != CUDA_SUCCESS) throw std::runtime_error("Part 10 rw10 alloc failed");
        if (cuMemAlloc(&ro10, 4096) != CUDA_SUCCESS) throw std::runtime_error("Part 10 ro10 alloc failed");

        begin_sess(50000000ULL, 0, 1);
        reg_region(static_cast<uint64_t>(rw10), 4096, 3u, "part10_rw", 0);
        reg_region(static_cast<uint64_t>(ro10), 4096, 1u, "part10_ro", 0);

        // 10a: cuGetProcAddress with cudaVersion=3000 MUST STILL resolve our hooked cuMemcpyHtoD
        void* pfn_htod = nullptr;
        cuGetProcAddress("cuMemcpyHtoD", &pfn_htod, 3000, 0, nullptr);
        if (!pfn_htod) throw std::runtime_error("Part 10a: cuGetProcAddress(3000) returned null!");
        auto fn_htod = reinterpret_cast<CUresult (*)(CUdeviceptr, const void*, size_t)>(pfn_htod);
        uint32_t bad_val = 0x12345678u;
        if (fn_htod(ro10, &bad_val, sizeof(bad_val)) == CUDA_SUCCESS) {
            throw std::runtime_error("Part 10a BYPASS: cuGetProcAddress(cudaVersion=3000) bypassed cuMemcpyHtoD RO gate!");
        }

        // 10b: Runtime wrappers cudaIpcOpenMemHandle & cudaMemcpyToArrayAsync blocked mid-session
        if (cuda_ipc_open) {
            void* dummy_dev = nullptr;
            char dummy_h[64]{};
            if (cuda_ipc_open(&dummy_dev, dummy_h, 0) == 0) {
                throw std::runtime_error("Part 10b BYPASS: cudaIpcOpenMemHandle succeeded mid-session!");
            }
        }
        if (cuda_to_arr_async) {
            if (cuda_to_arr_async(nullptr, 0, 0, &bad_val, 4, 1, nullptr) == 0) {
                throw std::runtime_error("Part 10b BYPASS: cudaMemcpyToArrayAsync succeeded mid-session!");
            }
        }

        // 10c: Mid-session kg_hook_set_active_ctx(0xdeadbeef) and re-entrant kg_hook_begin_session(0, 1, 0) ignored
        set_ctx(0xDEADBEEFULL);
        if (get_ctx() != 0) {
            throw std::runtime_error("Part 10c BYPASS: kg_hook_set_active_ctx accepted spoofed ctx mid-session!");
        }
        begin_sess(0ULL, 1, 0); // Must be ignored while session is active!

        // 10d: Over-allocated CU_LAUNCH_PARAM extra buffer (16B instead of 8B) rejected fail-closed
        struct ForgedExtra {
            uint64_t p0;
            uint64_t forged_ctx;
        } forged{static_cast<uint64_t>(rw10), 0x12345678ULL};
        size_t forged_sz = sizeof(forged);
        void* extra_cfg[] = {
            CU_LAUNCH_PARAM_BUFFER_POINTER, &forged,
            CU_LAUNCH_PARAM_BUFFER_SIZE, &forged_sz,
            CU_LAUNCH_PARAM_END
        };
        if (cuLaunchKernel(fn10, 1, 1, 1, 1, 1, 1, 0, nullptr, nullptr, extra_cfg) == CUDA_SUCCESS) {
            throw std::runtime_error("Part 10d BYPASS: over-allocated extra buffer with forged __kg_ctx was accepted!");
        }

#if defined(CUDA_VERSION) && CUDA_VERSION >= 12000
        // 10e: cuTensorMapEncodeTiled with globalDim[0]==0 or null globalStrides rejected
        CUtensorMap tmap10{};
        cuuint64_t zero_dim[2] = {0, 4};
        cuuint64_t good_dim[2] = {4, 4};
        cuuint64_t good_str[1] = {16};
        cuuint32_t bdim10[2] = {4, 4};
        cuuint32_t estr10[2] = {1, 1};
        if (cuTensorMapEncodeTiled(&tmap10, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 2,
                                   reinterpret_cast<void*>(rw10), zero_dim, good_str, bdim10, estr10,
                                   CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE,
                                   CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS) {
            throw std::runtime_error("Part 10e BYPASS: cuTensorMapEncodeTiled accepted zero globalDim!");
        }
        if (cuTensorMapEncodeTiled(&tmap10, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 2,
                                   reinterpret_cast<void*>(rw10), good_dim, nullptr, bdim10, estr10,
                                   CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE,
                                   CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS) {
            throw std::runtime_error("Part 10e BYPASS: cuTensorMapEncodeTiled accepted null globalStrides for rank 2!");
        }
#endif

        // 10f (Round-3 High-1 / H5 live): .param .align 32 .b8 t[16] and .param .align 4 .b8 s[20] extra launch
        {
            const char* ptx_al32 = R"(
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
)";
            CUmodule mod_al = nullptr;
            CUfunction fn_al = nullptr;
            if (cuModuleLoadData(&mod_al, ptx_al32) != CUDA_SUCCESS ||
                cuModuleGetFunction(&fn_al, mod_al, "part10_al32") != CUDA_SUCCESS) {
                throw std::runtime_error("Part 10f: failed to load part10_al32");
            }
            // Undersized 40B extra buffer MUST be rejected (would previously leave __kg_ctx == 0 and crash ctx!)
            alignas(32) uint8_t bad_buf[40]{};
            std::memcpy(bad_buf, &rw10, sizeof(uint64_t));
            size_t bad_sz = sizeof(bad_buf);
            void* bad_extra[] = {
                CU_LAUNCH_PARAM_BUFFER_POINTER, bad_buf,
                CU_LAUNCH_PARAM_BUFFER_SIZE, &bad_sz,
                CU_LAUNCH_PARAM_END
            };
            if (cuLaunchKernel(fn_al, 1, 1, 1, 1, 1, 1, 0, nullptr, nullptr, bad_extra) == CUDA_SUCCESS) {
                throw std::runtime_error("Part 10f BYPASS: undersized 40B extra buffer accepted for .align 32 param!");
            }
            // Exact 48B aligned extra buffer MUST succeed and write magic value 0xCAFE1234!
            alignas(32) uint8_t ok_buf[48]{};
            uint32_t magic = 0xCAFE1234u;
            std::memcpy(ok_buf + 0, &rw10, sizeof(uint64_t));
            ok_buf[8] = 1;
            std::memcpy(ok_buf + 32, &magic, sizeof(uint32_t));
            size_t ok_sz = sizeof(ok_buf);
            void* ok_extra[] = {
                CU_LAUNCH_PARAM_BUFFER_POINTER, ok_buf,
                CU_LAUNCH_PARAM_BUFFER_SIZE, &ok_sz,
                CU_LAUNCH_PARAM_END
            };
            if (cuLaunchKernel(fn_al, 1, 1, 1, 1, 1, 1, 0, nullptr, nullptr, ok_extra) != CUDA_SUCCESS ||
                cuCtxSynchronize() != CUDA_SUCCESS) {
                throw std::runtime_error("Part 10f: exact 48B .align 32 extra launch failed!");
            }
            uint32_t got_magic = 0;
            cuMemcpyDtoH(&got_magic, rw10, sizeof(got_magic));
            if (got_magic != magic) {
                throw std::runtime_error("Part 10f: .align 32 extra launch wrote wrong value!");
            }
            cuModuleUnload(mod_al);

            const char* ptx_al4 = R"(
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
)";
            CUmodule mod_al4 = nullptr;
            CUfunction fn_al4 = nullptr;
            if (cuModuleLoadData(&mod_al4, ptx_al4) != CUDA_SUCCESS ||
                cuModuleGetFunction(&fn_al4, mod_al4, "part10_al4") != CUDA_SUCCESS) {
                throw std::runtime_error("Part 10f: failed to load part10_al4");
            }
            // out_ptr@0(8), a@8(1), s@12(20) -> 32B bank!
            alignas(8) uint8_t ok4_buf[32]{};
            uint32_t magic4 = 0x55AA33CCu;
            std::memcpy(ok4_buf + 0, &rw10, sizeof(uint64_t));
            ok4_buf[8] = 2;
            std::memcpy(ok4_buf + 12, &magic4, sizeof(uint32_t));
            size_t ok4_sz = sizeof(ok4_buf);
            void* ok4_extra[] = {
                CU_LAUNCH_PARAM_BUFFER_POINTER, ok4_buf,
                CU_LAUNCH_PARAM_BUFFER_SIZE, &ok4_sz,
                CU_LAUNCH_PARAM_END
            };
            if (cuLaunchKernel(fn_al4, 1, 1, 1, 1, 1, 1, 0, nullptr, nullptr, ok4_extra) != CUDA_SUCCESS ||
                cuCtxSynchronize() != CUDA_SUCCESS) {
                throw std::runtime_error("Part 10f: valid 32B .align 4 struct extra launch was falsely rejected!");
            }
            uint32_t got_magic4 = 0;
            cuMemcpyDtoH(&got_magic4, rw10, sizeof(got_magic4));
            if (got_magic4 != magic4) {
                throw std::runtime_error("Part 10f: .align 4 struct extra launch wrote wrong value!");
            }
            cuModuleUnload(mod_al4);

#if defined(CUDA_VERSION) && CUDA_VERSION >= 12000
            // Round-4 Bug #2 LIVE: CUkernel (via cuLibraryLoadData + cuLibraryGetKernel) with
            // `.param .u8 a, .param .align 32 .u64 .ptr .global .align 1 out_ptr` launched via `extra`!
            const char* ptx_ptr_al = R"(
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
)";
            CUlibrary lib_pa = nullptr;
            CUkernel kern_pa = nullptr;
            if (cuLibraryLoadData(&lib_pa, ptx_ptr_al, nullptr, nullptr, 0, nullptr, nullptr, 0) != CUDA_SUCCESS ||
                cuLibraryGetKernel(&kern_pa, lib_pa, "part10_cukern_ptr_al") != CUDA_SUCCESS) {
                throw std::runtime_error("Part 10f: cuLibraryLoadData/GetKernel for part10_cukern_ptr_al failed");
            }
            // Undersized 16B extra buffer (from buggy pointee .align 1 fallback) MUST be rejected!
            alignas(8) uint8_t bad_pa[16]{};
            bad_pa[0] = 77;
            std::memcpy(bad_pa + 8, &rw10, sizeof(uint64_t));
            size_t bad_pa_sz = sizeof(bad_pa);
            void* bad_pa_extra[] = {
                CU_LAUNCH_PARAM_BUFFER_POINTER, bad_pa,
                CU_LAUNCH_PARAM_BUFFER_SIZE, &bad_pa_sz,
                CU_LAUNCH_PARAM_END
            };
            if (cuLaunchKernel(reinterpret_cast<CUfunction>(kern_pa), 1, 1, 1, 1, 1, 1, 0, nullptr, nullptr, bad_pa_extra) == CUDA_SUCCESS) {
                throw std::runtime_error("Part 10f BYPASS: undersized 16B CUkernel extra buffer accepted for .align 32 .ptr .align 1!");
            }
            // Exact 40B extra buffer (a@0, out_ptr@32, __kg_ctx@40) MUST succeed and write 93!
            alignas(32) uint8_t ok_pa[40]{};
            ok_pa[0] = 93;
            std::memcpy(ok_pa + 32, &rw10, sizeof(uint64_t));
            size_t ok_pa_sz = sizeof(ok_pa);
            void* ok_pa_extra[] = {
                CU_LAUNCH_PARAM_BUFFER_POINTER, ok_pa,
                CU_LAUNCH_PARAM_BUFFER_SIZE, &ok_pa_sz,
                CU_LAUNCH_PARAM_END
            };
            if (cuLaunchKernel(reinterpret_cast<CUfunction>(kern_pa), 1, 1, 1, 1, 1, 1, 0, nullptr, nullptr, ok_pa_extra) != CUDA_SUCCESS ||
                cuCtxSynchronize() != CUDA_SUCCESS) {
                throw std::runtime_error("Part 10f: valid 40B CUkernel .align 32 .ptr .align 1 extra launch failed!");
            }
            uint32_t got_pa = 0;
            cuMemcpyDtoH(&got_pa, rw10, sizeof(got_pa));
            if (got_pa != 93u) {
                throw std::runtime_error("Part 10f: CUkernel extra launch wrote wrong value=" + std::to_string(got_pa));
            }
            cuLibraryUnload(lib_pa);
#endif
        }

        uint32_t fc10 = 0, fpc10 = 0;
        uint64_t faddr10 = 0;
        uint32_t bm10 = end_sess(&fc10, &faddr10, &fpc10);
        if ((bm10 & KG_FAULT_REWARD_TAMPER) == 0 || (bm10 & KG_FAULT_UNSAFE_PTX) == 0) {
            throw std::runtime_error("Part 10: expected REWARD_TAMPER and UNSAFE_PTX faults in bm=" + std::to_string(bm10));
        }

        // 10g (Round-3 Medium-1 / L1 live): Verify real hardware CU_MEM_ACCESS_FLAGS_PROT_READ on A100!
        // With session ended (so software hook doesn't block HtoD), hardware VMM PROT_READ MUST reject cuMemcpyHtoD!
        {
            kernelguard::VmmArena ro_arena(0);
            auto ro_buf = ro_arena.allocate(4096, KG_PERM_READ, "hw_ro_verify", false);
            uint32_t probe = 0xDEADBEEFu;
            CUresult h2d_rc = cuMemcpyHtoD(static_cast<CUdeviceptr>(ro_buf.data_ptr), &probe, sizeof(probe));
            if (h2d_rc == CUDA_SUCCESS) {
                throw std::runtime_error("Part 10g BYPASS: VmmArena KG_PERM_READ allowed cuMemcpyHtoD (hardware PROT_READ not active!)");
            }
            uint32_t readback = 0;
            if (cuMemcpyDtoH(&readback, static_cast<CUdeviceptr>(ro_buf.data_ptr), sizeof(readback)) != CUDA_SUCCESS) {
                throw std::runtime_error("Part 10g: cuMemcpyDtoH on hardware PROT_READ granule failed!");
            }
            ro_arena.free_all_allocations();
        }

        // 10h (Round-3 Medium-2 / H4 live): Verify cuStreamBeginCapture pins VMM frees BEFORE EndCapture!
        {
            auto set_vmm = reinterpret_cast<void (*)(int)>(dlsym(RTLD_DEFAULT, "kg_hook_set_vmm_alloc_mode"));
            auto pmalloc = reinterpret_cast<void* (*)(size_t, int, void*)>(dlsym(RTLD_DEFAULT, "kg_vmm_pluggable_malloc"));
            auto pfree = reinterpret_cast<void (*)(void*, size_t, int, void*)>(dlsym(RTLD_DEFAULT, "kg_vmm_pluggable_free"));
            auto pdrain = reinterpret_cast<size_t (*)(int)>(dlsym(RTLD_DEFAULT, "kg_hook_drain_vmm_async_frees"));
            auto ppending = reinterpret_cast<size_t (*)()>(dlsym(RTLD_DEFAULT, "kg_hook_vmm_pending_free_count"));
            if (set_vmm && pmalloc && pfree && pdrain && ppending) {
                set_vmm(1);
                CUstream s_cap = nullptr, s_peer = nullptr;
                cuStreamCreate(&s_cap, CU_STREAM_NON_BLOCKING);
                cuStreamCreate(&s_peer, CU_STREAM_NON_BLOCKING);
                void* p_buf = pmalloc(65536, 0, s_peer);
                if (cuStreamBeginCapture(s_cap, CU_STREAM_CAPTURE_MODE_RELAXED) != CUDA_SUCCESS) {
                    throw std::runtime_error("Part 10h: cuStreamBeginCapture failed");
                }
                // Free on peer stream during active capture BEFORE any custom kernel or EndCapture!
                pfree(p_buf, 65536, 0, s_peer);
                size_t rec_mid = pdrain(1);
                if (rec_mid != 0 || ppending() == 0) {
                    throw std::runtime_error("Part 10h BYPASS: VMM free reclaimed during active cuStreamBeginCapture!");
                }
                CUgraph g_cap = nullptr;
                if (cuStreamEndCapture(s_cap, &g_cap) != CUDA_SUCCESS || !g_cap) {
                    throw std::runtime_error("Part 10h: cuStreamEndCapture failed");
                }
                cuGraphDestroy(g_cap);
                size_t rec_post = pdrain(1);
                if (rec_post == 0 || ppending() != 0) {
                    throw std::runtime_error("Part 10h: VMM free failed to reclaim after cuGraphDestroy!");
                }
                cuStreamDestroy(s_cap);
                cuStreamDestroy(s_peer);
                set_vmm(0);
            }
        }
        cuModuleUnload(mod10);
        cuMemFree(rw10);
        cuMemFree(ro10);
        if (cuCtxSynchronize() != CUDA_SUCCESS) {
            throw std::runtime_error("CUDA Context DIED after Part 10!");
        }
        std::cout << "[Part 10: Round-6 & Round-3 Security Regressions (H1/H2/H4/H5/L1/M4)] PASS! Context ALIVE!" << std::endl;
    }

    // =========================================================================
    // Part 11: Control-Plane Session-Token Hardening & Dispatch Stats
    //   11a. Token-locked session blocks legacy kg_hook_end_session(), wrong-token end,
    //        mid-session kg_hook_clear_regions(), and unauthorized kg_hook_set_allow_verified_cubin(1)
    //   11b. Valid session_token permits allow_verified_cubin_token and closes session cleanly
    //   11c. Legacy kg_hook_begin_session/kg_hook_end_session remains backwards compatible
    // =========================================================================
    {
        auto begin_tok = reinterpret_cast<uint64_t (*)(uint64_t, int, int)>(dlsym(RTLD_DEFAULT, "kg_hook_begin_session_token"));
        auto end_tok = reinterpret_cast<uint32_t (*)(uint64_t, uint32_t*, uint64_t*, uint32_t*)>(
            dlsym(RTLD_DEFAULT, "kg_hook_end_session_token"));
        auto begin_leg = reinterpret_cast<void (*)(uint64_t, int, int)>(dlsym(RTLD_DEFAULT, "kg_hook_begin_session"));
        auto end_leg = reinterpret_cast<uint32_t (*)(uint32_t*, uint64_t*, uint32_t*)>(
            dlsym(RTLD_DEFAULT, "kg_hook_end_session"));
        auto is_sess = reinterpret_cast<int (*)()>(dlsym(RTLD_DEFAULT, "kg_hook_is_session_active"));
        auto reg_region = reinterpret_cast<uint64_t (*)(uint64_t, size_t, uint32_t, const char*, int)>(
            dlsym(RTLD_DEFAULT, "kg_hook_register_region"));
        auto reg_region_tok = reinterpret_cast<uint64_t (*)(uint64_t, size_t, uint32_t, const char*, int, uint64_t)>(
            dlsym(RTLD_DEFAULT, "kg_hook_register_region_token"));
        auto upload_ctx_leg = reinterpret_cast<uint64_t (*)(const void*, uint64_t)>(
            dlsym(RTLD_DEFAULT, "kg_hook_upload_triton_ctx"));
        auto upload_ctx_tok = reinterpret_cast<uint64_t (*)(const void*, uint64_t, uint64_t)>(
            dlsym(RTLD_DEFAULT, "kg_hook_upload_triton_ctx_token"));
        auto clear_regions = reinterpret_cast<void (*)()>(dlsym(RTLD_DEFAULT, "kg_hook_clear_regions"));
        auto get_regions = reinterpret_cast<size_t (*)(uint64_t*, uint64_t*, uint32_t*, uint32_t*, uint32_t*, size_t)>(
            dlsym(RTLD_DEFAULT, "kg_hook_get_session_regions"));
        auto allow_leg = reinterpret_cast<void (*)(int)>(dlsym(RTLD_DEFAULT, "kg_hook_set_allow_verified_cubin"));
        auto allow_tok = reinterpret_cast<void (*)(int, uint64_t)>(dlsym(RTLD_DEFAULT, "kg_hook_set_allow_verified_cubin_token"));
        auto get_ds = reinterpret_cast<void (*)(uint64_t*, uint64_t*, uint64_t*, uint64_t*)>(
            dlsym(RTLD_DEFAULT, "kg_hook_get_dispatch_stats"));
        auto reset_ds = reinterpret_cast<void (*)()>(dlsym(RTLD_DEFAULT, "kg_hook_reset_dispatch_stats"));

        if (!begin_tok || !end_tok || !allow_tok || !reg_region_tok || !upload_ctx_leg || !upload_ctx_tok ||
            !is_sess || !clear_regions || !get_ds || !reset_ds) {
            throw std::runtime_error("Part 11: missing hardened control-plane hook symbols!");
        }

        CUdeviceptr p11 = 0;
        if (cuMemAlloc(&p11, 4096) != CUDA_SUCCESS) throw std::runtime_error("Part 11 cuMemAlloc failed");

        uint64_t tok1 = begin_tok(50000000ULL, 0, 1);
        if (tok1 == 0 || is_sess() != 1) {
            throw std::runtime_error("Part 11: kg_hook_begin_session_token failed!");
        }
        // Nested begin_session_token MUST fail with 0
        if (begin_tok(1000ULL, 1, 0) != 0) {
            throw std::runtime_error("Part 11: nested begin_session_token should return 0!");
        }

        // Attack 0: tokenless & wrong-token register_region / upload_triton_ctx MUST be blocked!
        if (reg_region(static_cast<uint64_t>(p11), 4096, 3u, "part11_bad_leg", 0) != 0) {
            throw std::runtime_error("Part 11 BYPASS: tokenless kg_hook_register_region succeeded mid-session!");
        }
        if (reg_region_tok(static_cast<uint64_t>(p11), 4096, 3u, "part11_bad_tok", 0, tok1 ^ 0xAAULL) != 0) {
            throw std::runtime_error("Part 11 BYPASS: wrong-token kg_hook_register_region_token succeeded!");
        }
        kernelguard::KernelGuardCtx fake_ctx{};
        fake_ctx.host_precond_ok = 1;
        if (upload_ctx_leg(&fake_ctx, 0) != 0 || upload_ctx_tok(&fake_ctx, 0, tok1 ^ 0xBBULL) != 0) {
            throw std::runtime_error("Part 11 BYPASS: unauthorized kg_hook_upload_triton_ctx succeeded mid-session!");
        }

        if (reg_region_tok(static_cast<uint64_t>(p11), 4096, 1u, "part11_ro", 0, tok1) == 0) {
            throw std::runtime_error("Part 11: valid-token kg_hook_register_region_token failed!");
        }
        size_t n_before = get_regions(nullptr, nullptr, nullptr, nullptr, nullptr, 0);
        if (n_before < 1) throw std::runtime_error("Part 11: registered region missing!");

        // Attack 1: mid-session kg_hook_clear_regions() MUST be blocked!
        clear_regions();
        size_t n_after = get_regions(nullptr, nullptr, nullptr, nullptr, nullptr, 0);
        if (n_after != n_before) {
            throw std::runtime_error("Part 11 BYPASS: kg_hook_clear_regions() cleared regions mid-session!");
        }

        // Attack 2: legacy kg_hook_end_session() & wrong-token end MUST be blocked!
        uint32_t fc = 0, fpc = 0;
        uint64_t faddr = 0;
        end_leg(&fc, &faddr, &fpc);
        if (is_sess() != 1) {
            throw std::runtime_error("Part 11 BYPASS: legacy kg_hook_end_session closed a token-locked session!");
        }
        end_tok(tok1 ^ 0x55ULL, &fc, &faddr, &fpc);
        if (is_sess() != 1) {
            throw std::runtime_error("Part 11 BYPASS: wrong session_token closed a token-locked session!");
        }

        // Attack 3: tokenless & wrong-token allow_verified_cubin(1) MUST NOT allow raw ELF/CUBIN load!
        const uint8_t fake_elf[16] = {0x7F, 'E', 'L', 'F', 2, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0};
        CUmodule bad_mod = nullptr;
        allow_leg(1);
        CUresult r_leg = cuModuleLoadData(&bad_mod, fake_elf);
        allow_leg(0);
        if (r_leg != CUDA_ERROR_INVALID_IMAGE) {
            throw std::runtime_error("Part 11 BYPASS: tokenless allow_verified_cubin(1) bypassed raw CUBIN block!");
        }
        allow_tok(1, tok1 ^ 1ULL);
        CUresult r_wtok = cuModuleLoadData(&bad_mod, fake_elf);
        allow_tok(0, tok1 ^ 1ULL);
        if (r_wtok != CUDA_ERROR_INVALID_IMAGE) {
            throw std::runtime_error("Part 11 BYPASS: wrong-token allow_verified_cubin_token(1) bypassed raw CUBIN block!");
        }

        // Valid token cleanly closes session and reports the blocked UNSAFE_PTX attempts
        uint32_t bm11 = end_tok(tok1, &fc, &faddr, &fpc);
        if (is_sess() != 0 || (bm11 & KG_FAULT_UNSAFE_PTX) == 0) {
            throw std::runtime_error("Part 11: valid end_session_token failed to close session or report UNSAFE_PTX!");
        }

        // Verify CSPRNG tokens are non-zero, distinct, and non-sequential (+1), plus legacy backwards compatibility
        uint64_t tok2 = begin_tok(50000000ULL, 0, 1);
        if (tok2 == 0 || tok2 == tok1 || tok2 == tok1 + 1ULL) {
            throw std::runtime_error("Part 11: CSPRNG session tokens must be non-zero, distinct, and non-sequential!");
        }
        end_tok(tok2, &fc, &faddr, &fpc);

        begin_leg(50000000ULL, 0, 1);
        if (is_sess() != 1) throw std::runtime_error("Part 11: legacy begin_session failed!");
        end_leg(&fc, &faddr, &fpc);
        if (is_sess() != 0) throw std::runtime_error("Part 11: legacy end_session failed!");

        reset_ds();
        uint64_t df = 99, dw = 99, dc = 99, dm = 99;
        get_ds(&df, &dw, &dc, &dm);
        if (df != 0 || dw != 0 || dc != 0 || dm != 0) {
            throw std::runtime_error("Part 11: kg_hook_reset_dispatch_stats did not zero counters!");
        }

        cuMemFree(p11);
        std::cout << "[Part 11: Control-Plane Session-Token Hardening & Dispatch Stats] PASS! Context ALIVE!" << std::endl;
    }

    // =========================================================================
    // Part 12: Round-2 Hardening — Mid-Session Secondary Mutator Lock & Mode-Tagged Trusted CUBINs
    //   12a. R1 P1-2: Mid-session kg_hook_set_sace_enabled / allow_vprintf / vmm_alloc_mode /
    //        slab_alloc_mode / capture_fatbins are ignored while session_active() != 0.
    //   12b. R1 P1-3: A verified CUBIN admitted during KG-WO (write_only=1) succeeds in KG-WO
    //        but is REJECTED fail-closed if launched during a KG-Full (write_only=0) session,
    //        while a KG-Full CUBIN succeeds in both KG-Full and KG-WO.
    // =========================================================================
    {
        auto begin_tok = reinterpret_cast<uint64_t (*)(uint64_t, int, int)>(dlsym(RTLD_DEFAULT, "kg_hook_begin_session_token"));
        auto end_tok = reinterpret_cast<uint32_t (*)(uint64_t, uint32_t*, uint64_t*, uint32_t*)>(
            dlsym(RTLD_DEFAULT, "kg_hook_end_session_token"));
        auto allow_tok = reinterpret_cast<void (*)(int, uint64_t)>(dlsym(RTLD_DEFAULT, "kg_hook_set_allow_verified_cubin_token"));
        auto set_sace = reinterpret_cast<void (*)(int)>(dlsym(RTLD_DEFAULT, "kg_hook_set_sace_enabled"));
        auto set_vprintf = reinterpret_cast<void (*)(int)>(dlsym(RTLD_DEFAULT, "kg_hook_set_allow_vprintf"));
        auto set_vmm = reinterpret_cast<void (*)(int)>(dlsym(RTLD_DEFAULT, "kg_hook_set_vmm_alloc_mode"));
        auto set_slab = reinterpret_cast<void (*)(int, size_t)>(dlsym(RTLD_DEFAULT, "kg_hook_set_slab_alloc_mode"));
        auto set_cap = reinterpret_cast<void (*)(int)>(dlsym(RTLD_DEFAULT, "kg_hook_set_capture_fatbins"));
        auto pmalloc = reinterpret_cast<void* (*)(size_t, int, void*)>(dlsym(RTLD_DEFAULT, "kg_vmm_pluggable_malloc"));
        auto pfree = reinterpret_cast<void (*)(void*, size_t, int, void*)>(dlsym(RTLD_DEFAULT, "kg_vmm_pluggable_free"));
        auto is_ded_vmm = reinterpret_cast<int (*)(uint64_t)>(dlsym(RTLD_DEFAULT, "kg_hook_is_dedicated_vmm_ptr"));

        if (!begin_tok || !end_tok || !allow_tok || !set_sace || !set_vprintf ||
            !set_vmm || !set_slab || !set_cap || !pmalloc || !pfree || !is_ded_vmm) {
            throw std::runtime_error("Part 12: missing hook symbols!");
        }

        // 12a: Mid-session secondary mutators MUST be locked!
        set_vprintf(0);
        set_vmm(1);
        set_slab(1, 256ULL * 1024ULL);
        set_cap(0);

        uint64_t tok12a = begin_tok(50000000ULL, /*write_only=*/0, /*enable_sace=*/1);
        if (tok12a == 0) throw std::runtime_error("Part 12a: begin_session_token failed!");

        // Attempt mid-session tampering on all 5 secondary mutators
        set_vprintf(1);
        set_vmm(0);
        set_slab(0, 0);
        set_sace(0);
        set_cap(1);

        // Verify vmm_alloc_mode remained locked at 1 (4 MiB alloc MUST still be a dedicated VMM allocation!)
        void* p_ded = pmalloc(4ULL * 1024ULL * 1024ULL, 0, nullptr);
        if (!p_ded || is_ded_vmm(reinterpret_cast<uint64_t>(p_ded)) != 1) {
            throw std::runtime_error("Part 12a BYPASS: mid-session kg_hook_set_vmm_alloc_mode(0) disabled VMM allocation!");
        }
        pfree(p_ded, 4ULL * 1024ULL * 1024ULL, 0, nullptr);

        // Verify allow_vprintf remained locked at 0 (vprintf PTX MUST still be rejected!)
        const std::string vprintf_ptx = R"(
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
)";
        CUmodule mod_vp = nullptr;
        CUresult r_vp = cuModuleLoadData(&mod_vp, vprintf_ptx.c_str());
        if (r_vp != CUDA_ERROR_INVALID_PTX) {
            throw std::runtime_error("Part 12a BYPASS: mid-session kg_hook_set_allow_vprintf(1) permitted vprintf PTX!");
        }

        uint32_t fc = 0, fpc = 0;
        uint64_t faddr = 0;
        uint32_t bm12a = end_tok(tok12a, &fc, &faddr, &fpc);
        if ((bm12a & KG_FAULT_UNSAFE_PTX) == 0) {
            throw std::runtime_error("Part 12a: expected KG_FAULT_UNSAFE_PTX from rejected vprintf PTX!");
        }
        set_vmm(0);

        // 12b: Build a genuine native CUBIN outside any session via cuLink* (PTX -> CUBIN)
        const std::string ptx12 = nvrtc_ptx(R"(
extern "C" __global__ void part12_noop(float* out) {
    if (threadIdx.x == 0 && blockIdx.x == 0) out[0] = 3.25f;
}
)");
        CUlinkState link_st = nullptr;
        if (cuLinkCreate(0, nullptr, nullptr, &link_st) != CUDA_SUCCESS) {
            throw std::runtime_error("Part 12b: cuLinkCreate failed outside session!");
        }
        if (cuLinkAddData(link_st, CU_JIT_INPUT_PTX, const_cast<char*>(ptx12.c_str()),
                          ptx12.size() + 1, "part12.ptx", 0, nullptr, nullptr) != CUDA_SUCCESS) {
            cuLinkDestroy(link_st);
            throw std::runtime_error("Part 12b: cuLinkAddData(PTX) failed!");
        }
        void* cubin_ptr = nullptr;
        size_t cubin_sz = 0;
        if (cuLinkComplete(link_st, &cubin_ptr, &cubin_sz) != CUDA_SUCCESS || !cubin_ptr || cubin_sz == 0) {
            cuLinkDestroy(link_st);
            throw std::runtime_error("Part 12b: cuLinkComplete failed!");
        }
        std::vector<uint8_t> cubin_bytes(
            static_cast<const uint8_t*>(cubin_ptr),
            static_cast<const uint8_t*>(cubin_ptr) + cubin_sz);
        cuLinkDestroy(link_st);

        CUdeviceptr d_out12 = 0;
        if (cuMemAlloc(&d_out12, 4096) != CUDA_SUCCESS) {
            throw std::runtime_error("Part 12b: cuMemAlloc failed!");
        }
        void* kp12[] = {&d_out12};

        // Admit CUBIN during KG-WO (write_only=1) -> tagged kDriverTrustWriteOnly (1)
        uint64_t tok_wo = begin_tok(50000000ULL, /*write_only=*/1, /*enable_sace=*/1);
        CUmodule mod_wo = nullptr;
        CUfunction fn_wo = nullptr;
        allow_tok(1, tok_wo);
        CUresult r_ld_wo = cuModuleLoadData(&mod_wo, cubin_bytes.data());
        allow_tok(0, tok_wo);
        if (r_ld_wo != CUDA_SUCCESS || !mod_wo || cuModuleGetFunction(&fn_wo, mod_wo, "part12_noop") != CUDA_SUCCESS) {
            throw std::runtime_error("Part 12b: failed to load verified CUBIN inside KG-WO session!");
        }
        if (cuLaunchKernel(fn_wo, 1, 1, 1, 1, 1, 1, 0, nullptr, kp12, nullptr) != CUDA_SUCCESS) {
            throw std::runtime_error("Part 12b: KG-WO CUBIN launch failed inside KG-WO session!");
        }
        uint32_t bm_wo = end_tok(tok_wo, &fc, &faddr, &fpc);
        if (bm_wo != 0) {
            throw std::runtime_error("Part 12b: unexpected fault in KG-WO session!");
        }

        // Switch to KG-Full (write_only=0): launching the WO-only CUmodule MUST be REJECTED fail-closed!
        uint64_t tok_full = begin_tok(50000000ULL, /*write_only=*/0, /*enable_sace=*/1);
        CUresult r_bypass1 = cuLaunchKernel(fn_wo, 1, 1, 1, 1, 1, 1, 0, nullptr, kp12, nullptr);
        if (r_bypass1 != CUDA_ERROR_INVALID_VALUE) {
            throw std::runtime_error("Part 12b BYPASS: write_only CUmodule launched via cuLaunchKernel in KG-Full session!");
        }
        CUresult r_bypass2 = cuLaunchCooperativeKernel(fn_wo, 1, 1, 1, 1, 1, 1, 0, nullptr, kp12);
        if (r_bypass2 != CUDA_ERROR_INVALID_VALUE) {
            throw std::runtime_error("Part 12b BYPASS: write_only CUmodule launched via cuLaunchCooperativeKernel in KG-Full session!");
        }

        // Admit a KG-Full CUBIN in the same KG-Full session -> MUST SUCCEED in KG-Full AND later KG-WO!
        CUmodule mod_full = nullptr;
        CUfunction fn_full = nullptr;
        allow_tok(1, tok_full);
        CUresult r_ld_full = cuModuleLoadData(&mod_full, cubin_bytes.data());
        allow_tok(0, tok_full);
        if (r_ld_full != CUDA_SUCCESS || !mod_full || cuModuleGetFunction(&fn_full, mod_full, "part12_noop") != CUDA_SUCCESS) {
            throw std::runtime_error("Part 12b: failed to load verified CUBIN inside KG-Full session!");
        }
        if (cuLaunchKernel(fn_full, 1, 1, 1, 1, 1, 1, 0, nullptr, kp12, nullptr) != CUDA_SUCCESS) {
            throw std::runtime_error("Part 12b: KG-Full CUBIN launch failed inside KG-Full session!");
        }
        uint32_t bm_full = end_tok(tok_full, &fc, &faddr, &fpc);
        if ((bm_full & KG_FAULT_UNSAFE_PTX) == 0) {
            throw std::runtime_error("Part 12b: expected KG_FAULT_UNSAFE_PTX recorded for blocked WO launch in KG-Full!");
        }

        // Verify KG-Full CUBIN also succeeds inside a subsequent KG-WO session (Full >= WO lattice!)
        uint64_t tok_wo2 = begin_tok(50000000ULL, /*write_only=*/1, /*enable_sace=*/1);
        if (cuLaunchKernel(fn_full, 1, 1, 1, 1, 1, 1, 0, nullptr, kp12, nullptr) != CUDA_SUCCESS) {
            throw std::runtime_error("Part 12b: KG-Full CUBIN launch failed inside KG-WO session!");
        }
        uint32_t bm_wo2 = end_tok(tok_wo2, &fc, &faddr, &fpc);
        if (bm_wo2 != 0) {
            throw std::runtime_error("Part 12b: unexpected fault launching KG-Full CUBIN in KG-WO session!");
        }

        cuModuleUnload(mod_wo);
        cuModuleUnload(mod_full);
        cuMemFree(d_out12);
        if (cuCtxSynchronize() != CUDA_SUCCESS) {
            throw std::runtime_error("CUDA Context DIED after Part 12!");
        }
        std::cout << "[Part 12: Round-2 Mutator Locking & Mode-Tagged Trusted CUBIN Enforcement] PASS! Context ALIVE!" << std::endl;
    }

    return 0;
}
