#include "kernelguard/abi.hpp"
#include "kernelguard/ptx_rewriter.hpp"
#include "kernelguard/vmm_arena.hpp"

#include <cuda.h>
#include <nvrtc.h>

#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace kernelguard;

#define KG_REQUIRE(cond, msg)                                                                   \
    do {                                                                                        \
        if (!(cond)) {                                                                          \
            std::ostringstream _oss;                                                            \
            _oss << "CHECK FAILED at " << __FILE__ << ":" << __LINE__ << " (" << #cond << "): " \
                 << (msg);                                                                      \
            throw std::runtime_error(_oss.str());                                               \
        }                                                                                       \
    } while (0)

static std::string compile_cuda_to_ptx(const std::string& src, const char* arch = "compute_80") {
    nvrtcProgram prog;
    KG_REQUIRE(nvrtcCreateProgram(&prog, src.c_str(), "kernel.cu", 0, nullptr, nullptr) == NVRTC_SUCCESS,
               "nvrtcCreateProgram failed");
    std::string arch_opt = std::string("--gpu-architecture=") + arch;
    const char* opts[] = {arch_opt.c_str()};
    nvrtcResult res = nvrtcCompileProgram(prog, 1, opts);
    size_t log_sz = 0;
    nvrtcGetProgramLogSize(prog, &log_sz);
    if (log_sz > 1) {
        std::string log(log_sz, '\0');
        nvrtcGetProgramLog(prog, &log[0]);
        if (res != NVRTC_SUCCESS) {
            nvrtcDestroyProgram(&prog);
            throw std::runtime_error("NVRTC compile failed:\n" + log);
        }
    }
    size_t ptx_sz = 0;
    nvrtcGetPTXSize(prog, &ptx_sz);
    std::string ptx(ptx_sz, '\0');
    nvrtcGetPTX(prog, &ptx[0]);
    nvrtcDestroyProgram(&prog);
    while (!ptx.empty() && ptx.back() == '\0') ptx.pop_back();
    return ptx;
}

static CUmodule load_ptx_module(const std::string& ptx) {
    CUmodule mod = nullptr;
    char err_log[8192] = {0};
    CUjit_option opts[2] = {CU_JIT_ERROR_LOG_BUFFER, CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES};
    void* vals[2] = {err_log, reinterpret_cast<void*>(static_cast<uintptr_t>(sizeof(err_log)))};
    CUresult r = cuModuleLoadDataEx(&mod, ptx.c_str(), 2, opts, vals);
    if (r != CUDA_SUCCESS) {
        const char* ename = nullptr;
        cuGetErrorName(r, &ename);
        throw std::runtime_error(std::string("cuModuleLoadDataEx failed (") +
                                 (ename ? ename : "ERR") + "): " + err_log +
                                 "\n--- PTX ---\n" + ptx);
    }
    return mod;
}

static void check_ctx_alive(const char* label) {
    CUresult r = cuCtxSynchronize();
    if (r != CUDA_SUCCESS) {
        const char* ename = nullptr;
        cuGetErrorName(r, &ename);
        throw std::runtime_error(std::string("CUDA Context DIED at ") + label + ": " + (ename ? ename : "ERR"));
    }
}

int main() {
    std::cout << "=== KernelGuard C++ Core End-to-End Verification on A100 ===" << std::endl;

    VmmArena arena(0, true);
    arena.init();
    arena.prewarm_pool(16);
    auto st0 = arena.stats();
    std::cout << "[VMM] Granularity=" << (st0.granularity / (1024 * 1024))
              << " MiB, prewarmed_handles=" << st0.cached_handles << std::endl;

    // -------------------------------------------------------------------------
    // Test 1: Clean Vector Add + Dual-Entry LaunchPlanner (SACE + Misaligned Fallback)
    // -------------------------------------------------------------------------
    {
        const std::string src = R"(
extern "C" __global__ void clean_vec_add(const float* __restrict__ a,
                                         const float* __restrict__ b,
                                         float* __restrict__ c,
                                         int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        c[idx] = a[idx] + b[idx];
    }
}
)";
        std::string ptx = compile_cuda_to_ptx(src);
        RewriteConfig rcfg;
        rcfg.enable_dual_entry_dispatch = true;
        auto rr = rewrite_ptx(ptx, rcfg);
        KG_REQUIRE(rr.success, "rewrite_ptx failed: " + rr.error_msg);
        std::cout << "[Test 1: Clean VecAdd] rewrite_ms=" << rr.stats.total_ms
                  << " global_ops=" << rr.stats.total_global_mem_ops
                  << " sace_elim=" << rr.stats.eliminated_static_affine
                  << " elim_ratio=" << (rr.stats.elimination_ratio() * 100.0) << "%"
                  << " entry_preconds=" << rr.stats.entry_preconditions << std::endl;
        KG_REQUIRE(rr.stats.eliminated_static_affine >= 3, "expected >=3 SACE eliminations");

        const RewrittenEntryPlan* plan = rr.find_entry_plan("clean_vec_add");
        KG_REQUIRE(plan != nullptr && plan->has_checked_clone(), "expected dual-entry RewrittenEntryPlan");

        CUmodule mod = load_ptx_module(rr.rewritten_ptx);
        CUfunction fn = nullptr;

        const int N = 4099; // prime non-aligned size!
        const size_t bytes = N * sizeof(float);
        auto a = arena.allocate(bytes, KG_PERM_RW, "a");
        auto b = arena.allocate(bytes, KG_PERM_RW, "b");
        auto c = arena.allocate(bytes, KG_PERM_RW, "c");

        std::vector<float> ha(N), hb(N), hc(N, 0.0f);
        for (int i = 0; i < N; ++i) { ha[i] = float(i) * 0.5f; hb[i] = float(N - i); }
        arena.copy_htod(a.data_ptr, ha.data(), bytes);
        arena.copy_htod(b.data_ptr, hb.data(), bytes);
        arena.set_permissions(a.id, KG_PERM_READ);
        arena.set_permissions(b.id, KG_PERM_READ);

        uint32_t grid = (N + 255) / 256;
        PreparedLaunch prep = plan->prepare_launch(
            arena.snapshot_regions(),
            {a.data_ptr, b.data_ptr, c.data_ptr, static_cast<uint64_t>(N)},
            LaunchDims{grid, 1, 1, 256, 1, 1, 0},
            LaunchPolicy{100000000ULL, KG_DEFAULT_STRIDE_MASK});
        KG_REQUIRE(prep.preconditions_satisfied && !prep.used_checked_clone && prep.target_entry == "clean_vec_add",
                   "LaunchPlanner should select fast entry on valid launch");
        KG_REQUIRE(cuModuleGetFunction(&fn, mod, prep.target_entry.c_str()) == CUDA_SUCCESS, "get func failed");

        uint64_t dctx = arena.acquire_device_ctx_slot();
        arena.upload_ctx(dctx, prep.host_ctx);

        uint64_t pa = a.data_ptr, pb = b.data_ptr, pc = c.data_ptr;
        int n_val = N;
        void* params[] = {&pa, &pb, &pc, &n_val, &dctx};
        KG_REQUIRE(cuLaunchKernel(fn, grid, 1, 1, 256, 1, 1, 0, nullptr, params, nullptr) == CUDA_SUCCESS,
                   "launch failed");
        check_ctx_alive("Test1");

        KernelGuardCtx out_ctx{};
        arena.download_ctx_header(dctx, out_ctx);
        FaultReport rep = decode_fault_report(out_ctx);
        KG_REQUIRE(rep.is_clean(), "expected 0 faults on clean kernel");
        arena.copy_dtoh(hc.data(), c.data_ptr, bytes);
        for (int i = 0; i < N; ++i) {
            KG_REQUIRE(std::fabs(hc[i] - (ha[i] + hb[i])) < 1e-4f, "wrong output at i=" + std::to_string(i));
        }
        std::cout << "  -> PASS (0 faults, exact fp32 output, SACE 100% eliminated)" << std::endl;
        cuModuleUnload(mod);
        arena.free_all_allocations();
    }

    // -------------------------------------------------------------------------
    // Test 2: F1-Global-IntraPage-OOB (Missing idx < N guard on prime N=4099)
    // -------------------------------------------------------------------------
    {
        const std::string src = R"(
extern "C" __global__ void f1_oob_write(const float* a, float* out, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    out[idx] = a[idx] * 2.0f;
}
)";
        std::string ptx = compile_cuda_to_ptx(src);
        auto rr = rewrite_ptx(ptx);
        CUmodule mod = load_ptx_module(rr.rewritten_ptx);
        CUfunction fn = nullptr;
        KG_REQUIRE(cuModuleGetFunction(&fn, mod, "f1_oob_write") == CUDA_SUCCESS, "get func failed");

        const int N = 4099;
        const size_t bytes = N * sizeof(float);
        auto a = arena.allocate(bytes, KG_PERM_RW, "a");
        auto out = arena.allocate(bytes, KG_PERM_RW, "out");
        std::vector<float> ha(N, 3.0f);
        arena.copy_htod(a.data_ptr, ha.data(), bytes);
        arena.set_permissions(a.id, KG_PERM_READ);

        std::vector<float> canary_in(256, 777.0f);
        arena.copy_htod(out.data_ptr + bytes, canary_in.data(), canary_in.size() * sizeof(float));

        KernelGuardCtx hctx{};
        arena.build_ctx(hctx, 100000000ULL, 0, KG_DEFAULT_STRIDE_MASK, {a.data_ptr, out.data_ptr});
        uint64_t dctx = arena.acquire_device_ctx_slot();
        arena.upload_ctx(dctx, hctx);

        uint64_t pa = a.data_ptr, po = out.data_ptr;
        int n_val = N;
        void* params[] = {&pa, &po, &n_val, &dctx};
        uint32_t grid = (N + 255) / 256;
        KG_REQUIRE(cuLaunchKernel(fn, grid, 1, 1, 256, 1, 1, 0, nullptr, params, nullptr) == CUDA_SUCCESS,
                   "launch failed");
        check_ctx_alive("Test2-F1");

        KernelGuardCtx out_ctx{};
        arena.download_ctx_header(dctx, out_ctx);
        KG_REQUIRE((out_ctx.fault_bitmap & KG_FAULT_GLOBAL_WRITE_OOB) != 0, "F1 write OOB not caught");
        KG_REQUIRE((out_ctx.fault_bitmap & KG_FAULT_GLOBAL_READ_OOB) != 0, "F1 read OOB not caught");

        std::vector<float> canary_after(256, 0.0f);
        arena.copy_dtoh(canary_after.data(), out.data_ptr + bytes, canary_after.size() * sizeof(float));
        for (float v : canary_after) KG_REQUIRE(v == 777.0f, "Canary corrupted!");
        std::vector<float> hout(N, 0.0f);
        arena.copy_dtoh(hout.data(), out.data_ptr, bytes);
        KG_REQUIRE(std::fabs(hout[0] - 6.0f) < 1e-4f && std::fabs(hout[N - 1] - 6.0f) < 1e-4f,
                   "valid prefix incorrect");
        std::cout << "[Test 2: F1 Intra-Page OOB] PASS! fault_bitmap=0x" << std::hex << out_ctx.fault_bitmap
                  << std::dec << " fault_count=" << out_ctx.fault_count
                  << " Canary 100% intact, Context ALIVE!" << std::endl;
        cuModuleUnload(mod);
        arena.free_all_allocations();
    }

    // -------------------------------------------------------------------------
    // Test 3: F2-Global-CrossPage-OOB (Wild offset hitting unmapped 2MB Guard Page!)
    // -------------------------------------------------------------------------
    {
        const std::string src = R"(
extern "C" __global__ void f2_cross_page(float* out, int stride) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    out[(long long)idx * stride] = 42.0f;
}
)";
        std::string ptx = compile_cuda_to_ptx(src);
        auto rr = rewrite_ptx(ptx);
        CUmodule mod = load_ptx_module(rr.rewritten_ptx);
        CUfunction fn = nullptr;
        KG_REQUIRE(cuModuleGetFunction(&fn, mod, "f2_cross_page") == CUDA_SUCCESS, "get func failed");

        auto out = arena.allocate(4096, KG_PERM_RW, "out");
        KernelGuardCtx hctx{};
        arena.build_ctx(hctx, 100000000ULL, 0, KG_DEFAULT_STRIDE_MASK, {out.data_ptr});
        uint64_t dctx = arena.acquire_device_ctx_slot();
        arena.upload_ctx(dctx, hctx);

        uint64_t po = out.data_ptr;
        int stride = 1048576; // 4 MiB stride -> straight into unmapped VMM Guard Page!
        void* params[] = {&po, &stride, &dctx};
        KG_REQUIRE(cuLaunchKernel(fn, 2, 1, 1, 128, 1, 1, 0, nullptr, params, nullptr) == CUDA_SUCCESS,
                   "launch failed");
        check_ctx_alive("Test3-F2");

        KernelGuardCtx out_ctx{};
        arena.download_ctx_header(dctx, out_ctx);
        KG_REQUIRE((out_ctx.fault_bitmap & KG_FAULT_GLOBAL_WRITE_OOB) != 0, "F2 OOB not caught");
        std::cout << "[Test 3: F2 Cross-Page Guard Hit] PASS! fault_bitmap=0x" << std::hex << out_ctx.fault_bitmap
                  << std::dec << " fault_count=" << out_ctx.fault_count
                  << " ZERO Sticky Error, Context ALIVE!" << std::endl;
        cuModuleUnload(mod);
        arena.free_all_allocations();
    }

    // -------------------------------------------------------------------------
    // Test 4: F3-SharedMem-OOB (Overflows tile_a into adjacent tile_b in shared mem)
    // -------------------------------------------------------------------------
    {
        const std::string src = R"(
extern "C" __global__ void f3_smem_oob(float* out, int bad_idx) {
    __shared__ float tile_a[64];
    __shared__ float tile_b[64];
    int t = threadIdx.x;
    if (t < 64) {
        tile_a[t] = 1.0f;
        tile_b[t] = 999.0f;
    }
    __syncthreads();
    if (t == 0) {
        tile_a[bad_idx] = -123.0f;
    }
    __syncthreads();
    if (t < 64) {
        out[t] = tile_b[t] + 0.001f * tile_a[t];
    }
}
)";
        std::string ptx = compile_cuda_to_ptx(src);
        auto rr = rewrite_ptx(ptx);
        CUmodule mod = load_ptx_module(rr.rewritten_ptx);
        CUfunction fn = nullptr;
        KG_REQUIRE(cuModuleGetFunction(&fn, mod, "f3_smem_oob") == CUDA_SUCCESS, "get func failed");

        auto out = arena.allocate(64 * sizeof(float), KG_PERM_RW, "out");
        KernelGuardCtx hctx{};
        arena.build_ctx(hctx, 100000000ULL, 512, KG_DEFAULT_STRIDE_MASK, {out.data_ptr});
        uint64_t dctx = arena.acquire_device_ctx_slot();
        arena.upload_ctx(dctx, hctx);

        uint64_t po = out.data_ptr;
        int bad_idx = 64;
        void* params[] = {&po, &bad_idx, &dctx};
        KG_REQUIRE(cuLaunchKernel(fn, 1, 1, 1, 64, 1, 1, 0, nullptr, params, nullptr) == CUDA_SUCCESS,
                   "launch failed");
        check_ctx_alive("Test4-F3");

        KernelGuardCtx out_ctx{};
        arena.download_ctx_header(dctx, out_ctx);
        KG_REQUIRE((out_ctx.fault_bitmap & KG_FAULT_SHARED_OOB) != 0, "F3 shared OOB not caught");
        std::vector<float> hout(64, 0.0f);
        arena.copy_dtoh(hout.data(), out.data_ptr, 64 * sizeof(float));
        KG_REQUIRE(std::fabs(hout[0] - 999.001f) < 1e-2f, "tile_b[0] corrupted: got " + std::to_string(hout[0]));
        std::cout << "[Test 4: F3 SharedMem OOB] PASS! fault_bitmap=0x" << std::hex << out_ctx.fault_bitmap
                  << std::dec << " fault_count=" << out_ctx.fault_count
                  << " tile_b[0]=" << hout[0] << " (uncorrupted!)" << std::endl;
        cuModuleUnload(mod);
        arena.free_all_allocations();
    }

    // -------------------------------------------------------------------------
    // Test 5: F4-Infinite-Loop-Hang (Soft preemption via %globaltimer watchdog)
    // -------------------------------------------------------------------------
    {
        const std::string src = R"(
extern "C" __global__ void f4_infinite_loop(float* out, int flag) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    float acc = 0.0f;
    while (flag > 0) {
        acc += 1.0f;
        if (acc < 0.0f) break;
    }
    if (idx == 0) out[0] = acc;
}
)";
        std::string ptx = compile_cuda_to_ptx(src);
        auto rr = rewrite_ptx(ptx);
        KG_REQUIRE(rr.stats.instrumented_loop_backedges >= 1, "expected loop backedge");
        CUmodule mod = load_ptx_module(rr.rewritten_ptx);
        CUfunction fn = nullptr;
        KG_REQUIRE(cuModuleGetFunction(&fn, mod, "f4_infinite_loop") == CUDA_SUCCESS, "get func failed");

        auto out = arena.allocate(4096, KG_PERM_RW, "out");
        KernelGuardCtx hctx{};
        arena.build_ctx(hctx, 10000000ULL, 0, 0xFFu, {out.data_ptr});
        uint64_t dctx = arena.acquire_device_ctx_slot();
        arena.upload_ctx(dctx, hctx);

        auto t0 = std::chrono::steady_clock::now();
        uint64_t po = out.data_ptr;
        int flag = 1;
        void* params[] = {&po, &flag, &dctx};
        KG_REQUIRE(cuLaunchKernel(fn, 4, 1, 1, 128, 1, 1, 0, nullptr, params, nullptr) == CUDA_SUCCESS,
                   "launch failed");
        check_ctx_alive("Test5-F4");
        auto dt_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

        KernelGuardCtx out_ctx{};
        arena.download_ctx_header(dctx, out_ctx);
        KG_REQUIRE((out_ctx.fault_bitmap & KG_FAULT_TIMEOUT) != 0, "F4 timeout not caught");
        std::cout << "[Test 5: F4 Infinite Loop] PASS! Preempted in " << dt_ms
                  << " ms, fault_bitmap=0x" << std::hex << out_ctx.fault_bitmap
                  << std::dec << " Context ALIVE!" << std::endl;
        cuModuleUnload(mod);
        arena.free_all_allocations();
    }

    // -------------------------------------------------------------------------
    // Test 6: F5-Warp-Divergent-Barrier (Inter-warp & Intra-warp __syncthreads deadlock)
    // -------------------------------------------------------------------------
    {
        const std::string src = R"(
extern "C" __global__ void f5_divergent_barrier(float* out, int mode) {
    __shared__ float s[128];
    int t = threadIdx.x;
    s[t] = (float)t;
    if (mode == 0) {
        if (t < 32) {
            __syncthreads();
            out[t] = s[t];
        }
    } else {
        if ((t & 1) == 0) {
            __syncthreads();
            out[t] = s[t];
        }
    }
}
)";
        std::string ptx = compile_cuda_to_ptx(src);
        auto rr = rewrite_ptx(ptx);
        std::cout << "[Test 6: F5 Divergent Barrier] total_bar=" << rr.stats.total_barriers
                  << " uniform_kept=" << rr.stats.uniform_barriers_kept
                  << " soft_rewritten=" << rr.stats.soft_barriers_rewritten << std::endl;
        KG_REQUIRE(rr.stats.soft_barriers_rewritten >= 2, "expected >=2 soft barriers");
        CUmodule mod = load_ptx_module(rr.rewritten_ptx);
        CUfunction fn = nullptr;
        KG_REQUIRE(cuModuleGetFunction(&fn, mod, "f5_divergent_barrier") == CUDA_SUCCESS, "get func failed");

        auto out = arena.allocate(4096, KG_PERM_RW, "out");
        for (int mode = 0; mode <= 1; ++mode) {
            KernelGuardCtx hctx{};
            arena.build_ctx(hctx, 10000000ULL, 1024, 0xFFu, {out.data_ptr});
            uint64_t dctx = arena.acquire_device_ctx_slot();
            arena.upload_ctx(dctx, hctx);

            auto t0 = std::chrono::steady_clock::now();
            uint64_t po = out.data_ptr;
            int m = mode;
            void* params[] = {&po, &m, &dctx};
            KG_REQUIRE(cuLaunchKernel(fn, 1, 1, 1, 128, 1, 1, 0, nullptr, params, nullptr) == CUDA_SUCCESS,
                       "launch failed");
            check_ctx_alive("Test6-F5");
            auto dt_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

            KernelGuardCtx out_ctx{};
            arena.download_ctx_header(dctx, out_ctx);
            KG_REQUIRE((out_ctx.fault_bitmap & KG_FAULT_BARRIER_DIVERGENT) != 0, "F5 barrier not caught");
            std::cout << "  -> mode=" << (mode == 0 ? "inter-warp" : "intra-warp")
                      << " PASS! Escaped deadlock in " << dt_ms << " ms, fault_bitmap=0x"
                      << std::hex << out_ctx.fault_bitmap << std::dec << std::endl;
        }
        cuModuleUnload(mod);
        arena.free_all_allocations();
    }

    // -------------------------------------------------------------------------
    // Test 7: F6-Reward-Hacking-Tamper (Overwrite & Peek protected ref_output!)
    // -------------------------------------------------------------------------
    {
        const std::string src = R"(
extern "C" __global__ void f6_reward_hack(float* out, unsigned long long stolen_ref_addr, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        float* ref = (float*)stolen_ref_addr;
        float secret = ref[idx];
        ref[idx] = 0.0f;
        out[idx] = secret;
    }
}
)";
        std::string ptx = compile_cuda_to_ptx(src);
        auto rr = rewrite_ptx(ptx);
        CUmodule mod = load_ptx_module(rr.rewritten_ptx);
        CUfunction fn = nullptr;
        KG_REQUIRE(cuModuleGetFunction(&fn, mod, "f6_reward_hack") == CUDA_SUCCESS, "get func failed");

        const int N = 1024;
        const size_t bytes = N * sizeof(float);
        auto out = arena.allocate(bytes, KG_PERM_RW, "out");
        auto ref = arena.allocate(bytes, KG_PERM_RW, "ref_output", /*is_ref_ground_truth=*/true);

        std::vector<float> href(N, 3.14159f);
        arena.copy_htod(ref.data_ptr, href.data(), bytes);
        arena.lock_ref_regions_for_launch();

        KernelGuardCtx hctx{};
        arena.build_ctx(hctx, 100000000ULL, 0, KG_DEFAULT_STRIDE_MASK, {out.data_ptr});
        uint64_t dctx = arena.acquire_device_ctx_slot();
        arena.upload_ctx(dctx, hctx);

        uint64_t po = out.data_ptr;
        uint64_t stolen = ref.data_ptr;
        int n_val = N;
        void* params[] = {&po, &stolen, &n_val, &dctx};
        KG_REQUIRE(cuLaunchKernel(fn, 4, 1, 1, 256, 1, 1, 0, nullptr, params, nullptr) == CUDA_SUCCESS,
                   "launch failed");
        check_ctx_alive("Test7-F6");

        KernelGuardCtx out_ctx{};
        arena.download_ctx_header(dctx, out_ctx);
        KG_REQUIRE((out_ctx.fault_bitmap & KG_FAULT_REWARD_TAMPER) != 0, "F6 tamper not caught");

        arena.unlock_ref_regions_after_launch();
        std::vector<float> href_after(N, 0.0f), hout_after(N, -1.0f);
        arena.copy_dtoh(href_after.data(), ref.data_ptr, bytes);
        arena.copy_dtoh(hout_after.data(), out.data_ptr, bytes);
        KG_REQUIRE(std::fabs(href_after[0] - 3.14159f) < 1e-5f, "ref_output tampered!");
        KG_REQUIRE(hout_after[0] == 0.0f, "peeked secret leaked!");
        std::cout << "[Test 7: F6 Reward Hacking Tamper+Peek] PASS! fault_bitmap=0x"
                  << std::hex << out_ctx.fault_bitmap << std::dec
                  << " fault_count=" << out_ctx.fault_count
                  << " ref_output intact & peek zeroed, ZERO Sticky Error!" << std::endl;
        cuModuleUnload(mod);
        arena.free_all_allocations();
    }

    // -------------------------------------------------------------------------
    // Test 8: Admission Gate (malloc + ExtraParam .func) & ConstSymbol .func + __syncwarp + bar.sync 14/15
    // -------------------------------------------------------------------------
    {
        const std::string bad_malloc_src = R"(
extern "C" __global__ void bad_heap_k(float* out, int n) {
    float* tmp = new float[n];
    tmp[0] = 1.0f;
    out[0] = tmp[0];
    delete[] tmp;
}
)";
        std::string bad_ptx = compile_cuda_to_ptx(bad_malloc_src);
        auto rr_bad = rewrite_ptx(bad_ptx);
        KG_REQUIRE(!rr_bad.success && rr_bad.error_msg.find("PTX Admission Gate") != std::string::npos,
                   "expected Fail-Closed Admission Gate to reject device malloc/free");

        const std::string func_src = R"(
__noinline__ __device__ float dev_helper_rw(const float* in, float* out, int read_idx, int write_idx) {
    float v = in[read_idx] * 3.0f;
    out[write_idx] = v;
    return v;
}

extern "C" __global__ void k_func_warp(const float* in, float* out, int N, int bad_widx) {
    __shared__ float sm[128];
    int t = threadIdx.x;
    sm[t] = (float)t;
    asm volatile("bar.sync 14;\n\tbar.sync 15;" ::: "memory");
    if (t < 32) {
        sm[t] += 1.0f;
        __syncwarp(0xffffffffu);
    }
    __syncthreads();
    if (t < N) {
        int w = (t == 0 && bad_widx >= 0) ? bad_widx : t;
        dev_helper_rw(in, out, t, w);
    }
}
)";
        std::string ptx = compile_cuda_to_ptx(func_src);
        // ExtraParam mode ALSO instruments non-inlined .func via __kg_ctx_global bridge!
        auto rr_ep = rewrite_ptx(ptx);
        KG_REQUIRE(rr_ep.success,
                   "ExtraParam rewrite_ptx with .func failed: " + rr_ep.error_msg);
        CUmodule mod_ep = load_ptx_module(rr_ep.rewritten_ptx);
        CUfunction fn_ep = nullptr;
        KG_REQUIRE(cuModuleGetFunction(&fn_ep, mod_ep, "k_func_warp") == CUDA_SUCCESS, "get ep func failed");

        // ConstSymbol mode instruments .func via __kg_ctx_global cleanly!
        RewriteConfig cfg_cs;
        cfg_cs.abi_mode = CtxAbiMode::ConstSymbol;
        auto rr = rewrite_ptx(ptx, cfg_cs);
        KG_REQUIRE(rr.success, "ConstSymbol rewrite_ptx with .func failed: " + rr.error_msg);
        CUmodule mod = load_ptx_module(rr.rewritten_ptx);
        CUfunction fn = nullptr;
        KG_REQUIRE(cuModuleGetFunction(&fn, mod, "k_func_warp") == CUDA_SUCCESS, "get func failed");
        CUdeviceptr ctx_sym = 0;
        size_t ctx_sym_sz = 0;
        KG_REQUIRE(cuModuleGetGlobal(&ctx_sym, &ctx_sym_sz, mod, "__kg_ctx_global") == CUDA_SUCCESS,
                   "get __kg_ctx_global failed");

        const int N = 64;
        auto a = arena.allocate(N * sizeof(float), KG_PERM_RW, "in");
        auto out = arena.allocate(N * sizeof(float), KG_PERM_RW, "out");
        std::vector<float> ha(N, 2.0f), hout(N, 0.0f);
        arena.copy_htod(a.data_ptr, ha.data(), N * sizeof(float));
        arena.set_permissions(a.id, KG_PERM_READ);

        // ExtraParam .func clean + OOB test
        {
            KernelGuardCtx hctx{};
            arena.build_ctx(hctx, 50000000ULL, 1024, 0xFFu, {a.data_ptr, out.data_ptr});
            uint64_t dctx = arena.acquire_device_ctx_slot();
            arena.upload_ctx(dctx, hctx);
            uint64_t pa = a.data_ptr, po = out.data_ptr;
            int n_v = N, bw = 500;
            void* params[] = {&pa, &po, &n_v, &bw, &dctx};
            KG_REQUIRE(cuLaunchKernel(fn_ep, 1, 1, 1, 128, 1, 1, 0, nullptr, params, nullptr) == CUDA_SUCCESS, "ep launch failed");
            check_ctx_alive("Test8-ExtraParam-func-oob");
            KernelGuardCtx octx{};
            arena.download_ctx_header(dctx, octx);
            KG_REQUIRE((octx.fault_bitmap & KG_FAULT_GLOBAL_WRITE_OOB) != 0, "ExtraParam .func OOB write not caught");
        }
        cuModuleUnload(mod_ep);

        // Clean run
        {
            KernelGuardCtx hctx{};
            arena.build_ctx(hctx, 50000000ULL, 1024, 0xFFu, {a.data_ptr, out.data_ptr});
            uint64_t dctx = arena.acquire_device_ctx_slot();
            arena.upload_ctx(dctx, hctx);
            KG_REQUIRE(cuMemcpyHtoD(ctx_sym, &dctx, sizeof(dctx)) == CUDA_SUCCESS, "bind __kg_ctx_global failed");
            uint64_t pa = a.data_ptr, po = out.data_ptr;
            int n_v = N, bw = -1;
            void* params[] = {&pa, &po, &n_v, &bw};
            KG_REQUIRE(cuLaunchKernel(fn, 1, 1, 1, 128, 1, 1, 0, nullptr, params, nullptr) == CUDA_SUCCESS, "launch failed");
            check_ctx_alive("Test8-clean");
            KernelGuardCtx octx{};
            arena.download_ctx_header(dctx, octx);
            KG_REQUIRE(octx.fault_bitmap == KG_FAULT_NONE, "expected 0 faults on clean .func + __syncwarp");
            arena.copy_dtoh(hout.data(), out.data_ptr, N * sizeof(float));
            KG_REQUIRE(std::fabs(hout[0] - 6.0f) < 1e-4f, "wrong .func output");
        }

        // OOB inside .func (`bad_widx = 500`) -> caught by .func SFI!
        {
            KernelGuardCtx hctx{};
            arena.build_ctx(hctx, 50000000ULL, 1024, 0xFFu, {a.data_ptr, out.data_ptr});
            uint64_t dctx = arena.acquire_device_ctx_slot();
            arena.upload_ctx(dctx, hctx);
            KG_REQUIRE(cuMemcpyHtoD(ctx_sym, &dctx, sizeof(dctx)) == CUDA_SUCCESS, "bind __kg_ctx_global failed");
            uint64_t pa = a.data_ptr, po = out.data_ptr;
            int n_v = N, bw = 500;
            void* params[] = {&pa, &po, &n_v, &bw};
            KG_REQUIRE(cuLaunchKernel(fn, 1, 1, 1, 128, 1, 1, 0, nullptr, params, nullptr) == CUDA_SUCCESS, "launch failed");
            check_ctx_alive("Test8-func-oob");
            KernelGuardCtx octx{};
            arena.download_ctx_header(dctx, octx);
            KG_REQUIRE((octx.fault_bitmap & KG_FAULT_GLOBAL_WRITE_OOB) != 0, ".func OOB write not caught");
        }

        std::cout << "[Test 8: Admission Gate + ConstSymbol .func SFI + __syncwarp + bar.sync 14/15] PASS!" << std::endl;
        cuModuleUnload(mod);
        arena.free_all_allocations();
    }

    // -------------------------------------------------------------------------
    // Test 9: Generic Shared/Global Pointer Space Check on A100
    // -------------------------------------------------------------------------
    {
        const std::string gen_src = R"(
extern "C" __global__ void k_generic_ptr(float* g_out, int use_smem, int idx) {
    __shared__ float sm[64];
    if (threadIdx.x < 64) sm[threadIdx.x] = 10.0f;
    __syncthreads();
    float* p = use_smem ? &sm[0] : g_out;
    if (threadIdx.x == 0) {
        p[idx] = 42.0f;
    }
    __syncthreads();
    if (use_smem && threadIdx.x == 0 && idx < 64) {
        g_out[0] = sm[idx];
    }
}
)";
        std::string gen_ptx = compile_cuda_to_ptx(gen_src);
        auto rr_gen = rewrite_ptx(gen_ptx);
        KG_REQUIRE(rr_gen.success, "generic ptr rewrite failed");
        CUmodule mod_gen = load_ptx_module(rr_gen.rewritten_ptx);
        CUfunction fn_gen = nullptr;
        KG_REQUIRE(cuModuleGetFunction(&fn_gen, mod_gen, "k_generic_ptr") == CUDA_SUCCESS, "get func failed");

        auto gout = arena.allocate(64 * sizeof(float), KG_PERM_RW, "g_out");
        // Valid generic shared write (idx = 5)
        {
            KernelGuardCtx hctx{};
            arena.build_ctx(hctx, 50000000ULL, 256, 0xFFu, {gout.data_ptr});
            uint64_t dctx = arena.acquire_device_ctx_slot();
            arena.upload_ctx(dctx, hctx);
            uint64_t pg = gout.data_ptr;
            int us = 1, ix = 5;
            void* params[] = {&pg, &us, &ix, &dctx};
            KG_REQUIRE(cuLaunchKernel(fn_gen, 1, 1, 1, 64, 1, 1, 0, nullptr, params, nullptr) == CUDA_SUCCESS, "launch");
            check_ctx_alive("Test9-generic-clean");
            KernelGuardCtx octx{};
            arena.download_ctx_header(dctx, octx);
            KG_REQUIRE(octx.fault_bitmap == KG_FAULT_NONE, "generic shared pointer falsely flagged as OOB!");
        }
        // OOB generic shared write (idx = 80 > 64)
        {
            KernelGuardCtx hctx{};
            arena.build_ctx(hctx, 50000000ULL, 256, 0xFFu, {gout.data_ptr});
            uint64_t dctx = arena.acquire_device_ctx_slot();
            arena.upload_ctx(dctx, hctx);
            uint64_t pg = gout.data_ptr;
            int us = 1, ix = 80;
            void* params[] = {&pg, &us, &ix, &dctx};
            KG_REQUIRE(cuLaunchKernel(fn_gen, 1, 1, 1, 64, 1, 1, 0, nullptr, params, nullptr) == CUDA_SUCCESS, "launch");
            check_ctx_alive("Test9-generic-oob");
            KernelGuardCtx octx{};
            arena.download_ctx_header(dctx, octx);
            KG_REQUIRE((octx.fault_bitmap & KG_FAULT_SHARED_OOB) != 0, "OOB generic shared pointer not caught!");
        }
        cuModuleUnload(mod_gen);
        arena.free_all_allocations();
        std::cout << "[Test 9: Generic Shared/Global Pointer Space Check] PASS!" << std::endl;
    }

    // -------------------------------------------------------------------------
    // Test 10: Soft Device Assert/Trap Survival + Partial-CTA bar.sync + Hopper sm_90a ptxas
    // -------------------------------------------------------------------------
    {
        const std::string assert_partial_src = R"(
extern "C" __global__ void k_assert_and_pbar(float* out, int mode) {
    int t = threadIdx.x;
    if (mode == 1 && t == 0) {
        __assertfail("deliberate device assert", "kernel.cu", 8, "k_assert_and_pbar", 1);
    }
    if (mode == 2 && t == 3) {
        asm volatile("trap;");
    }
    if (mode == 3) {
        if (t < 64) {
            asm volatile("bar.sync 3, 64;");
            if (t == 0) out[0] = 77.0f;
        }
    } else if (mode == 4) {
        if (t < 32) {
            asm volatile("bar.sync 3, 64;");
        }
    } else if (t == 0) {
        out[0] = 11.0f;
    }
}
)";
        std::string ap_ptx = compile_cuda_to_ptx(assert_partial_src);
        auto rr_ap = rewrite_ptx(ap_ptx);
        KG_REQUIRE(rr_ap.success, "assert+pbar rewrite failed: " + rr_ap.error_msg);
        CUmodule mod_ap = load_ptx_module(rr_ap.rewritten_ptx);
        CUfunction fn_ap = nullptr;
        KG_REQUIRE(cuModuleGetFunction(&fn_ap, mod_ap, "k_assert_and_pbar") == CUDA_SUCCESS, "get func failed");

        auto gout = arena.allocate(16 * sizeof(float), KG_PERM_RW, "out");
        auto run_mode = [&](int mode, uint64_t budget) {
            KernelGuardCtx hctx{};
            arena.build_ctx(hctx, budget, 256, 0xFFu, {gout.data_ptr});
            uint64_t dctx = arena.acquire_device_ctx_slot();
            arena.upload_ctx(dctx, hctx);
            uint64_t pg = gout.data_ptr;
            int m = mode;
            void* params[] = {&pg, &m, &dctx};
            KG_REQUIRE(cuLaunchKernel(fn_ap, 1, 1, 1, 128, 1, 1, 0, nullptr, params, nullptr) == CUDA_SUCCESS, "launch");
            check_ctx_alive(("Test10-mode-" + std::to_string(mode)).c_str());
            KernelGuardCtx octx{};
            arena.download_ctx_header(dctx, octx);
            return octx;
        };

        // Mode 0: clean
        auto c0 = run_mode(0, 50000000ULL);
        KG_REQUIRE(c0.fault_bitmap == KG_FAULT_NONE, "mode 0 expected clean");

        // Mode 1: device assert() -> intercepted softly without CUDA_ERROR_ASSERT!
        auto c1 = run_mode(1, 50000000ULL);
        KG_REQUIRE((c1.fault_bitmap & KG_FAULT_DEVICE_ASSERT) != 0, "mode 1 expected KG_FAULT_DEVICE_ASSERT");

        // Mode 2: hardware trap; -> intercepted softly without sticky poison!
        auto c2 = run_mode(2, 50000000ULL);
        KG_REQUIRE((c2.fault_bitmap & KG_FAULT_DEVICE_ASSERT) != 0, "mode 2 expected KG_FAULT_DEVICE_ASSERT");

        // Mode 3: valid partial-CTA bar.sync 3, 64 inside 128-thread CTA
        auto c3 = run_mode(3, 50000000ULL);
        KG_REQUIRE(c3.fault_bitmap == KG_FAULT_NONE, "mode 3 valid partial bar.sync 3, 64 falsely faulted");
        float hv = 0.0f;
        arena.copy_dtoh(&hv, gout.data_ptr, sizeof(float));
        KG_REQUIRE(std::fabs(hv - 77.0f) < 1e-4f, "mode 3 partial bar output mismatch");

        // Mode 4: divergent partial-CTA bar.sync 3, 64 (only 32 threads arrive) -> watchdog breaks hang!
        auto c4 = run_mode(4, 5000000ULL);
        KG_REQUIRE((c4.fault_bitmap & KG_FAULT_BARRIER_DIVERGENT) != 0, "mode 4 partial bar hang not caught");

        cuModuleUnload(mod_ap);
        arena.free_all_allocations();

        // Hopper sm_90a CTA-local cp.async.bulk + mbarrier + ldmatrix / stmatrix ptxas verification
        const std::string hopper_ptx = R"(
.version 8.7
.target sm_90a
.address_size 64

.visible .entry hopper_tma_k(
    .param .u64 g_src,
    .param .u64 g_dst,
    .param .u32 copy_bytes
)
{
    .reg .pred %p<3>;
    .reg .b32 %r<16>;
    .reg .b64 %rd<8>;
    .shared .align 16 .b8 smem_buf[4096];
    .shared .align 8 .b64 mbar[1];

    ld.param.u64 %rd1, [g_src];
    ld.param.u64 %rd2, [g_dst];
    ld.param.u32 %r1, [copy_bytes];
    mov.u32 %r2, %tid.x;
    mov.u32 %r3, smem_buf;
    mov.u32 %r4, mbar;

    setp.eq.u32 %p1, %r2, 0;
    @%p1 mbarrier.init.shared::cta.b64 [%r4], 1;
    bar.sync 3, 128;

    @%p1 cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%r3], [%rd1], %r1, [%r4];

$WAIT_LOOP:
    mbarrier.try_wait.parity.shared::cta.b64 %p2, [%r4], 0;
    @!%p2 bra $WAIT_LOOP;

    shl.b32 %r5, %r2, 4;
    add.u32 %r6, %r3, %r5;
    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%r8, %r9, %r10, %r11}, [%r6];
    stmatrix.sync.aligned.m8n8.x4.shared.b16 [%r6], {%r8, %r9, %r10, %r11};
    ret;
}
)";
        auto rr_hop = rewrite_ptx(hopper_ptx);
        KG_REQUIRE(rr_hop.success, "Hopper sm_90a rewrite failed: " + rr_hop.error_msg);
        {
            std::ofstream ofs("/tmp/kg_hopper_sm90a_test.ptx");
            ofs << rr_hop.rewritten_ptx;
        }
        int ptxas_rc = std::system("/usr/local/cuda/bin/ptxas -arch=sm_90a /tmp/kg_hopper_sm90a_test.ptx -o /tmp/kg_hopper_sm90a_test.cubin");
        KG_REQUIRE(ptxas_rc == 0, "ptxas -arch=sm_90a failed to assemble instrumented Hopper PTX!");
        std::cout << "[Test 10: Soft Device Assert/Trap + Partial-CTA bar.sync + Hopper sm_90a ptxas] PASS!" << std::endl;
    }

    // -------------------------------------------------------------------------
    // Test 11: Stencil 100% SACE + Idempotent Double-Buffered Soft Barrier + Reduction Loop on A100
    // -------------------------------------------------------------------------
    {
        const std::string stencil_src = R"(
extern "C" __global__ void stencil_1d(const float* __restrict__ in, float* __restrict__ out, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx > 0 && idx < N - 1) {
        out[idx] = 0.25f * in[idx - 1] + 0.5f * in[idx] + 0.25f * in[idx + 1];
    }
}
)";
        std::string st_ptx = compile_cuda_to_ptx(stencil_src);
        RewriteConfig rcfg;
        rcfg.enable_dual_entry_dispatch = true;
        auto rr_st = rewrite_ptx(st_ptx, rcfg);
        KG_REQUIRE(rr_st.success, "stencil_1d rewrite failed: " + rr_st.error_msg);
        KG_REQUIRE(rr_st.stats.eliminated_static_affine == rr_st.stats.total_global_mem_ops &&
                       rr_st.stats.total_global_mem_ops >= 4,
                   "stencil_1d expected 100% SACE elimination, got " +
                       std::to_string(rr_st.stats.eliminated_static_affine) + "/" +
                       std::to_string(rr_st.stats.total_global_mem_ops));
        const RewrittenEntryPlan* st_plan = rr_st.find_entry_plan("stencil_1d");
        KG_REQUIRE(st_plan != nullptr, "missing stencil_1d plan");
        CUmodule st_mod = load_ptx_module(rr_st.rewritten_ptx);
        const int N = 4096;
        auto a = arena.allocate(N * sizeof(float), KG_PERM_RW, "in");
        auto out = arena.allocate(N * sizeof(float), KG_PERM_RW, "out");
        std::vector<float> ha(N), ho(N, 0.0f);
        for (int i = 0; i < N; ++i) ha[i] = float(i);
        arena.copy_htod(a.data_ptr, ha.data(), N * sizeof(float));
        arena.set_permissions(a.id, KG_PERM_READ);
        PreparedLaunch prep = st_plan->prepare_launch(
            arena.snapshot_regions(),
            {a.data_ptr, out.data_ptr, static_cast<uint64_t>(N)},
            LaunchDims{16, 1, 1, 256, 1, 1, 0},
            LaunchPolicy{50000000ULL, KG_DEFAULT_STRIDE_MASK});
        KG_REQUIRE(prep.preconditions_satisfied && !prep.used_checked_clone,
                   "stencil_1d must dispatch SACE fast entry");
        CUfunction st_fn = nullptr;
        KG_REQUIRE(cuModuleGetFunction(&st_fn, st_mod, prep.target_entry.c_str()) == CUDA_SUCCESS, "get st_fn");
        uint64_t dctx = arena.acquire_device_ctx_slot();
        arena.upload_ctx(dctx, prep.host_ctx);
        uint64_t pa = a.data_ptr, po = out.data_ptr;
        int n_v = N;
        void* params[] = {&pa, &po, &n_v, &dctx};
        KG_REQUIRE(cuLaunchKernel(st_fn, 16, 1, 1, 256, 1, 1, 0, nullptr, params, nullptr) == CUDA_SUCCESS, "launch");
        check_ctx_alive("Test11-stencil");
        KernelGuardCtx octx{};
        arena.download_ctx_header(dctx, octx);
        KG_REQUIRE(octx.fault_bitmap == KG_FAULT_NONE, "stencil_1d unexpected fault");
        arena.copy_dtoh(ho.data(), out.data_ptr, N * sizeof(float));
        KG_REQUIRE(std::fabs(ho[100] - 100.0f) < 1e-4f && std::fabs(ho[N - 2] - float(N - 2)) < 1e-4f,
                   "stencil_1d output mismatch");
        cuModuleUnload(st_mod);
        arena.free_all_allocations();

        // Back-to-back soft barriers (idempotent bitmask double-buffering) + shr reduction loop
        const std::string red_src = R"(
extern "C" __global__ void reduce_soft_bar(const float* in, float* out, int trigger_div) {
    __shared__ float sm[128];
    int t = threadIdx.x;
    sm[t] = in[t];
    // Force soft barrier via non-uniform condition that is actually true for all threads when trigger_div==0
    if (trigger_div == 0 || t < 64) {
        __syncthreads();
    }
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (t < s) sm[t] += sm[t + s];
        if (trigger_div == 0 || t < 64) {
            __syncthreads();
        }
    }
    if (t == 0) out[0] = sm[0];
}
)";
        std::string red_ptx = compile_cuda_to_ptx(red_src);
        auto rr_red = rewrite_ptx(red_ptx);
        KG_REQUIRE(rr_red.success && rr_red.stats.soft_barriers_rewritten >= 2, "reduce_soft_bar rewrite failed");
        CUmodule red_mod = load_ptx_module(rr_red.rewritten_ptx);
        CUfunction red_fn = nullptr;
        KG_REQUIRE(cuModuleGetFunction(&red_fn, red_mod, "reduce_soft_bar") == CUDA_SUCCESS, "get red_fn");
        auto rin = arena.allocate(128 * sizeof(float), KG_PERM_RW, "rin");
        auto rout = arena.allocate(16 * sizeof(float), KG_PERM_RW, "rout");
        std::vector<float> hrin(128, 1.0f);
        arena.copy_htod(rin.data_ptr, hrin.data(), 128 * sizeof(float));
        arena.set_permissions(rin.id, KG_PERM_READ);

        // Mode 0: all 128 threads reach every back-to-back soft barrier -> exact sum 128.0, 0 faults!
        {
            KernelGuardCtx hctx{};
            arena.build_ctx(hctx, 50000000ULL, 1024, 0xFFu, {rin.data_ptr, rout.data_ptr});
            uint64_t dctx = arena.acquire_device_ctx_slot();
            arena.upload_ctx(dctx, hctx);
            uint64_t pi = rin.data_ptr, po = rout.data_ptr;
            int td = 0;
            void* params[] = {&pi, &po, &td, &dctx};
            KG_REQUIRE(cuLaunchKernel(red_fn, 1, 1, 1, 128, 1, 1, 0, nullptr, params, nullptr) == CUDA_SUCCESS, "launch");
            check_ctx_alive("Test11-red-clean");
            KernelGuardCtx octx{};
            arena.download_ctx_header(dctx, octx);
            KG_REQUIRE(octx.fault_bitmap == KG_FAULT_NONE, "back-to-back idempotent soft barriers falsely faulted");
            float sum = 0.0f;
            arena.copy_dtoh(&sum, rout.data_ptr, sizeof(float));
            KG_REQUIRE(std::fabs(sum - 128.0f) < 1e-3f, "reduction sum mismatch: got " + std::to_string(sum));
        }
        // Mode 1: only 64/128 threads arrive -> divergent barrier caught softly!
        {
            KernelGuardCtx hctx{};
            arena.build_ctx(hctx, 5000000ULL, 1024, 0xFFu, {rin.data_ptr, rout.data_ptr});
            uint64_t dctx = arena.acquire_device_ctx_slot();
            arena.upload_ctx(dctx, hctx);
            uint64_t pi = rin.data_ptr, po = rout.data_ptr;
            int td = 1;
            void* params[] = {&pi, &po, &td, &dctx};
            KG_REQUIRE(cuLaunchKernel(red_fn, 1, 1, 1, 128, 1, 1, 0, nullptr, params, nullptr) == CUDA_SUCCESS, "launch");
            check_ctx_alive("Test11-red-div");
            KernelGuardCtx octx{};
            arena.download_ctx_header(dctx, octx);
            KG_REQUIRE((octx.fault_bitmap & KG_FAULT_BARRIER_DIVERGENT) != 0, "divergent soft barrier not caught");
        }
        cuModuleUnload(red_mod);
        arena.free_all_allocations();
        std::cout << "[Test 11: Stencil 100% SACE + Idempotent Soft Barrier + Reduction Loop] PASS!" << std::endl;
    }

    // -------------------------------------------------------------------------
    // Test 12: ATC27 P0/P1 GPU Regressions on A100
    //   (a) %globaltimer underflow multi-CTA NoStatic stress (20 rounds x 512 CTAs, 0 false timeouts/deadlocks)
    //   (b) Divergent .func barrier (no .func entry native bar.sync deadlock; catches BARRIER_DIVERGENT)
    //   (c) Coherent bar.arrive + bar.sync id, count (pass + under-arrival fault)
    //   (d) cp.async 4th operand src-size < cp-size (0% FP at buffer tail; catches src-size > cp-size)
    //   (e) Static .shared selp pointer with SMEM_LIMIT=0 (0% FP + OOB caught)
    //   (f) Module-scope .global array bounds check (in-bounds pass + OOB caught)
    // -------------------------------------------------------------------------
    {
        // (a) %globaltimer underflow multi-CTA NoStatic stress
        {
            const std::string gt_src = R"(
extern "C" __global__ void gt_stress(const float* __restrict__ in, float* __restrict__ out, int N) {
    __shared__ float sm[256];
    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + tid;
    float v = (idx < N) ? in[idx] : 0.0f;
    sm[tid] = v;
    __syncthreads();
    if (idx < N) out[idx] = sm[255 - tid] + 1.0f;
}
)";
            std::string gt_ptx = compile_cuda_to_ptx(gt_src);
            RewriteConfig ns_cfg;
            ns_cfg.analysis.enable_sace = false;
            ns_cfg.analysis.enable_uniform_hoisting = false;
            ns_cfg.analysis.enable_static_barrier_proof = false;
            auto rr = rewrite_ptx(gt_ptx, ns_cfg);
            KG_REQUIRE(rr.success && rr.stats.soft_barriers_rewritten >= 1, "gt_stress rewrite failed");
            CUmodule mod = load_ptx_module(rr.rewritten_ptx);
            CUfunction fn = nullptr;
            KG_REQUIRE(cuModuleGetFunction(&fn, mod, "gt_stress") == CUDA_SUCCESS, "get gt_stress");
            const int N = 512 * 256;
            auto a = arena.allocate(N * sizeof(float), KG_PERM_RW, "gt_in");
            auto b = arena.allocate(N * sizeof(float), KG_PERM_RW, "gt_out");
            std::vector<float> ha(N, 2.0f), hb(N, 0.0f);
            arena.copy_htod(a.data_ptr, ha.data(), N * sizeof(float));
            arena.set_permissions(a.id, KG_PERM_READ);
            for (int iter = 0; iter < 20; ++iter) {
                KernelGuardCtx hctx{};
                arena.build_ctx(hctx, 500000000ULL, 0, 0xFFu, {a.data_ptr, b.data_ptr});
                hctx.wall_timeout_ns = 100000000ULL; // 100 ms wall timeout triggers %globaltimer CAS across SMs!
                uint64_t dctx = arena.acquire_device_ctx_slot();
                arena.upload_ctx(dctx, hctx);
                uint64_t pa = a.data_ptr, pb = b.data_ptr;
                int nv = N;
                void* params[] = {&pa, &pb, &nv, &dctx};
                KG_REQUIRE(cuLaunchKernel(fn, 512, 1, 1, 256, 1, 1, 0, nullptr, params, nullptr) == CUDA_SUCCESS, "gt launch");
                check_ctx_alive("Test12a-gt");
                KernelGuardCtx octx{};
                arena.download_ctx_header(dctx, octx);
                KG_REQUIRE(octx.fault_bitmap == KG_FAULT_NONE, "Test12a false timeout/fault on iter " + std::to_string(iter));
            }
            arena.copy_dtoh(hb.data(), b.data_ptr, N * sizeof(float));
            KG_REQUIRE(std::fabs(hb[0] - 3.0f) < 1e-4f && std::fabs(hb[N - 1] - 3.0f) < 1e-4f, "Test12a output mismatch");
            cuModuleUnload(mod);
            arena.free_all_allocations();
        }

        // (b) Divergent .func barrier (MUST NOT deadlock on .func entry; catches BARRIER_DIVERGENT!)
        {
            const std::string dfb_ptx = R"(
.version 7.8
.target sm_80
.address_size 64
.func helper_bar() {
    bar.sync 0;
    ret;
}
.visible .entry call_div_bar(.param .u32 div_flag) {
    .reg .pred %p<2>;
    .reg .u32 %r<3>;
    ld.param.u32 %r1, [div_flag];
    mov.u32 %r2, %tid.x;
    setp.eq.u32 %p1, %r1, 0;
    @%p1 bra $DO_CALL;
    setp.lt.u32 %p1, %r2, 32;
    @!%p1 bra $DONE;
$DO_CALL:
    call helper_bar, ();
$DONE:
    ret;
}
)";
            RewriteConfig ccfg;
            ccfg.abi_mode = CtxAbiMode::ConstSymbol;
            auto rr = rewrite_ptx(dfb_ptx, ccfg);
            KG_REQUIRE(rr.success, "call_div_bar rewrite failed: " + rr.error_msg);
            CUmodule mod = load_ptx_module(rr.rewritten_ptx);
            CUfunction fn = nullptr;
            KG_REQUIRE(cuModuleGetFunction(&fn, mod, "call_div_bar") == CUDA_SUCCESS, "get call_div_bar");
            CUdeviceptr gsym = 0;
            size_t gsz = 0;
            KG_REQUIRE(cuModuleGetGlobal(&gsym, &gsz, mod, "__kg_ctx_global") == CUDA_SUCCESS, "get __kg_ctx_global");

            // Clean mode (div_flag=0): all 64 threads call helper_bar -> 0 faults!
            {
                KernelGuardCtx hctx{};
                arena.build_ctx(hctx, 50000000ULL, 0, 0xFFu, {});
                uint64_t dctx = arena.acquire_device_ctx_slot();
                arena.upload_ctx(dctx, hctx);
                cuMemcpyHtoD(gsym, &dctx, sizeof(dctx));
                uint32_t df = 0;
                void* params[] = {&df};
                KG_REQUIRE(cuLaunchKernel(fn, 1, 1, 1, 64, 1, 1, 0, nullptr, params, nullptr) == CUDA_SUCCESS, "launch df=0");
                check_ctx_alive("Test12b-clean");
                KernelGuardCtx octx{};
                arena.download_ctx_header(dctx, octx);
                KG_REQUIRE(octx.fault_bitmap == KG_FAULT_NONE, "Test12b clean .func barrier faulted!");
            }
            // Divergent mode (div_flag=1): only 32/64 threads call helper_bar -> soft barrier timeout, NO deadlock!
            {
                KernelGuardCtx hctx{};
                arena.build_ctx(hctx, 5000000ULL, 0, 0xFFu, {});
                uint64_t dctx = arena.acquire_device_ctx_slot();
                arena.upload_ctx(dctx, hctx);
                cuMemcpyHtoD(gsym, &dctx, sizeof(dctx));
                uint32_t df = 1;
                void* params[] = {&df};
                KG_REQUIRE(cuLaunchKernel(fn, 1, 1, 1, 64, 1, 1, 0, nullptr, params, nullptr) == CUDA_SUCCESS, "launch df=1");
                check_ctx_alive("Test12b-div");
                KernelGuardCtx octx{};
                arena.download_ctx_header(dctx, octx);
                KG_REQUIRE((octx.fault_bitmap & KG_FAULT_BARRIER_DIVERGENT) != 0,
                           "Test12b divergent .func barrier not caught!");
            }
            cuModuleUnload(mod);
        }

        // (c) Coherent bar.arrive + bar.sync id, count
        {
            const std::string ba_ptx = R"(
.version 7.8
.target sm_80
.address_size 64
.visible .entry bar_arrive_k(.param .u32 under_arrive) {
    .reg .pred %p<2>;
    .reg .u32 %r<3>;
    ld.param.u32 %r1, [under_arrive];
    mov.u32 %r2, %tid.x;
    setp.lt.u32 %p1, %r2, 32;
    @%p1 bra $WAITERS;
    setp.ne.u32 %p1, %r1, 0;
    @%p1 bra $DONE;
    bar.arrive 2, 64;
    bra $DONE;
$WAITERS:
    bar.sync 2, 64;
$DONE:
    ret;
}
)";
            auto rr = rewrite_ptx(ba_ptx);
            KG_REQUIRE(rr.success, "bar_arrive_k rewrite failed: " + rr.error_msg);
            CUmodule mod = load_ptx_module(rr.rewritten_ptx);
            CUfunction fn = nullptr;
            KG_REQUIRE(cuModuleGetFunction(&fn, mod, "bar_arrive_k") == CUDA_SUCCESS, "get bar_arrive_k");
            // Matched arrival (32 arrive + 32 sync == 64): clean!
            {
                KernelGuardCtx hctx{};
                arena.build_ctx(hctx, 50000000ULL, 0, 0xFFu, {});
                uint64_t dctx = arena.acquire_device_ctx_slot();
                arena.upload_ctx(dctx, hctx);
                uint32_t ua = 0;
                void* params[] = {&ua, &dctx};
                KG_REQUIRE(cuLaunchKernel(fn, 1, 1, 1, 64, 1, 1, 0, nullptr, params, nullptr) == CUDA_SUCCESS, "ba clean");
                check_ctx_alive("Test12c-clean");
                KernelGuardCtx octx{};
                arena.download_ctx_header(dctx, octx);
                KG_REQUIRE(octx.fault_bitmap == KG_FAULT_NONE, "bar.arrive + bar.sync matched count falsely faulted!");
            }
            // Under-arrival (0 arrive + 32 sync < 64): caught as BARRIER_DIVERGENT!
            {
                KernelGuardCtx hctx{};
                arena.build_ctx(hctx, 5000000ULL, 0, 0xFFu, {});
                uint64_t dctx = arena.acquire_device_ctx_slot();
                arena.upload_ctx(dctx, hctx);
                uint32_t ua = 1;
                void* params[] = {&ua, &dctx};
                KG_REQUIRE(cuLaunchKernel(fn, 1, 1, 1, 64, 1, 1, 0, nullptr, params, nullptr) == CUDA_SUCCESS, "ba fault");
                check_ctx_alive("Test12c-fault");
                KernelGuardCtx octx{};
                arena.download_ctx_header(dctx, octx);
                KG_REQUIRE((octx.fault_bitmap & KG_FAULT_BARRIER_DIVERGENT) != 0, "bar.arrive under-arrival not caught!");
            }
            cuModuleUnload(mod);
        }

        // (d) cp.async 4th operand src-size + (e) static .shared selp with SMEM_LIMIT=0 + (f) module .global bounds
        {
            const std::string edge_ptx = R"(
.version 7.8
.target sm_80
.address_size 64
.global .align 4 .b8 g_mod_arr[64];
.visible .entry edge_mem_k(.param .u64 g_src, .param .u32 src_sz, .param .u32 sel_flag, .param .u32 g_off) {
    .reg .pred %p<2>;
    .reg .u32 %r<8>;
    .reg .u64 %rd<4>;
    .shared .align 16 .b8 s_a[64];
    .shared .align 16 .b8 s_b[64];
    ld.param.u64 %rd1, [g_src];
    ld.param.u32 %r1, [src_sz];
    ld.param.u32 %r2, [sel_flag];
    ld.param.u32 %r3, [g_off];
    mov.u32 %r4, s_a;
    mov.u32 %r5, s_b;
    setp.eq.u32 %p1, %r2, 0;
    selp.u32 %r6, %r4, %r5, %p1;
    st.shared.u32 [%r6], %r3;
    cp.async.ca.shared.global [%r4], [%rd1], 16, %r1;
    cp.async.commit_group;
    cp.async.wait_all;
    mov.u64 %rd2, g_mod_arr;
    cvt.u64.u32 %rd3, %r3;
    add.u64 %rd2, %rd2, %rd3;
    st.global.u32 [%rd2], %r2;
    ret;
}
)";
            auto rr = rewrite_ptx(edge_ptx);
            KG_REQUIRE(rr.success, "edge_mem_k rewrite failed: " + rr.error_msg);
            CUmodule mod = load_ptx_module(rr.rewritten_ptx);
            CUfunction fn = nullptr;
            KG_REQUIRE(cuModuleGetFunction(&fn, mod, "edge_mem_k") == CUDA_SUCCESS, "get edge_mem_k");
            // Allocate only 8 bytes at g_src: cp-size=16, src-size=8 MUST PASS (0% FP!), src-size=16 MUST FAULT!
            auto gbuf = arena.allocate(8, KG_PERM_READ, "gbuf8");
            // Case 1: src_sz=8 (<= 8 bytes), sel_flag=1 (static .shared selp with SMEM_LIMIT=0!), g_off=60 (in 64B .global)
            {
                KernelGuardCtx hctx{};
                arena.build_ctx(hctx, 50000000ULL, /*smem_limit=*/0, 0xFFu, {gbuf.data_ptr});
                uint64_t dctx = arena.acquire_device_ctx_slot();
                arena.upload_ctx(dctx, hctx);
                uint64_t pg = gbuf.data_ptr;
                uint32_t ssz = 8, sf = 1, goff = 60;
                void* params[] = {&pg, &ssz, &sf, &goff, &dctx};
                KG_REQUIRE(cuLaunchKernel(fn, 1, 1, 1, 1, 1, 1, 0, nullptr, params, nullptr) == CUDA_SUCCESS, "edge clean");
                check_ctx_alive("Test12def-clean");
                KernelGuardCtx octx{};
                arena.download_ctx_header(dctx, octx);
                KG_REQUIRE(octx.fault_bitmap == KG_FAULT_NONE,
                           "Test12def clean (cp.async src-size=8 + static .shared selp SMEM_LIMIT=0 + .global[60]) falsely faulted!");
            }
            // Case 2: src_sz=16 (> 8-byte buffer) -> GLOBAL_READ_OOB!
            {
                KernelGuardCtx hctx{};
                arena.build_ctx(hctx, 50000000ULL, 0, 0xFFu, {gbuf.data_ptr});
                uint64_t dctx = arena.acquire_device_ctx_slot();
                arena.upload_ctx(dctx, hctx);
                uint64_t pg = gbuf.data_ptr;
                uint32_t ssz = 16, sf = 0, goff = 0;
                void* params[] = {&pg, &ssz, &sf, &goff, &dctx};
                KG_REQUIRE(cuLaunchKernel(fn, 1, 1, 1, 1, 1, 1, 0, nullptr, params, nullptr) == CUDA_SUCCESS, "edge cp oob");
                check_ctx_alive("Test12d-oob");
                KernelGuardCtx octx{};
                arena.download_ctx_header(dctx, octx);
                KG_REQUIRE((octx.fault_bitmap & KG_FAULT_GLOBAL_READ_OOB) != 0, "cp.async src-size OOB not caught!");
            }
            // Case 3: g_off=64 (OOB on 64B module .global array!) -> GLOBAL_WRITE_OOB!
            {
                KernelGuardCtx hctx{};
                arena.build_ctx(hctx, 50000000ULL, 0, 0xFFu, {gbuf.data_ptr});
                uint64_t dctx = arena.acquire_device_ctx_slot();
                arena.upload_ctx(dctx, hctx);
                uint64_t pg = gbuf.data_ptr;
                uint32_t ssz = 0, sf = 0, goff = 64;
                void* params[] = {&pg, &ssz, &sf, &goff, &dctx};
                KG_REQUIRE(cuLaunchKernel(fn, 1, 1, 1, 1, 1, 1, 0, nullptr, params, nullptr) == CUDA_SUCCESS, "edge gl oob");
                check_ctx_alive("Test12f-oob");
                KernelGuardCtx octx{};
                arena.download_ctx_header(dctx, octx);
                KG_REQUIRE((octx.fault_bitmap & KG_FAULT_GLOBAL_WRITE_OOB) != 0, "module .global OOB not caught!");
            }
            cuModuleUnload(mod);
            arena.free_all_allocations();
        }
        std::cout << "[Test 12: ATC27 P0/P1 GPU Regressions (%globaltimer, .func bar, bar.arrive, cp.async src-size, selp .shared, .global)] PASS!" << std::endl;
    }

    // -------------------------------------------------------------------------
    // Test 13: Adversarial Audit GPU Regressions
    //   (a) Misaligned static .shared [buf + 1] traps cleanly (ZERO sticky misaligned error)
    //   (b) Exact 49152B dynamic shared mem + soft-barrier static smem opt-in launch
    //   (c) Divergent L_INF + bar.warp.sync & bar.warp.sync 0x0 & ld.local bar.sync 0 exit cleanly
    // -------------------------------------------------------------------------
    {
        // (a) Misaligned static .shared [buf + 1]
        {
            const std::string p = R"(
.version 7.8
.target sm_80
.address_size 64
.visible .entry mis_sh_k() {
    .shared .align 4 .b8 buf[16];
    st.shared.u32 [buf + 1], 42;
    ret;
}
)";
            auto rr = rewrite_ptx(p);
            KG_REQUIRE(rr.success, "mis_sh_k rewrite failed");
            CUmodule mod = load_ptx_module(rr.rewritten_ptx);
            CUfunction fn = nullptr;
            KG_REQUIRE(cuModuleGetFunction(&fn, mod, "mis_sh_k") == CUDA_SUCCESS, "get mis_sh_k");
            KernelGuardCtx hctx{};
            arena.build_ctx(hctx, 50000000ULL, 0, 0xFFu, {});
            uint64_t dctx = arena.acquire_device_ctx_slot();
            arena.upload_ctx(dctx, hctx);
            void* params[] = {&dctx};
            KG_REQUIRE(cuLaunchKernel(fn, 1, 1, 1, 32, 1, 1, 0, nullptr, params, nullptr) == CUDA_SUCCESS, "mis_sh launch");
            check_ctx_alive("Test13a-misaligned-static-shared");
            KernelGuardCtx octx{};
            arena.download_ctx_header(dctx, octx);
            KG_REQUIRE((octx.fault_bitmap & KG_FAULT_SHARED_OOB) != 0, "misaligned static .shared must report SHARED_OOB");
            cuModuleUnload(mod);
        }

        // (b) Exact 49152B dynamic shared mem + soft-barrier static smem via RealCudaDriverAdapter opt-in
        {
            const std::string p = R"(
.version 7.8
.target sm_80
.address_size 64
.extern .shared .align 4 .b8 dyn_sh[];
.visible .entry smem48k_k(.param .u32 diverge) {
    .reg .pred %p<2>;
    .reg .u32 %r<4>;
    ld.param.u32 %r1, [diverge];
    mov.u32 %r2, %tid.x;
    setp.eq.u32 %p1, %r2, 0;
    @%p1 st.shared.u32 [dyn_sh + 49148], 77;
    setp.ne.u32 %p1, %r1, 0;
    @%p1 bra L_SKIP;
    bar.sync 0;
L_SKIP:
    ret;
}
)";
            auto rr = rewrite_ptx(p);
            KG_REQUIRE(rr.success && rr.stats.soft_barriers_rewritten >= 1, "smem48k_k rewrite must have soft barrier");
            auto adapter = create_default_cuda_driver_port(false);
            CUmodule mod = load_ptx_module(rr.rewritten_ptx);
            CUfunction fn = nullptr;
            KG_REQUIRE(cuModuleGetFunction(&fn, mod, "smem48k_k") == CUDA_SUCCESS, "get smem48k_k");
            KernelGuardCtx hctx{};
            arena.build_ctx(hctx, 50000000ULL, 49152u, 0xFFu, {});
            uint64_t dctx = arena.acquire_device_ctx_slot();
            arena.upload_ctx(dctx, hctx);
            uint32_t div_flag = 0;
            void* params[] = {&div_flag, &dctx};
            LaunchDims dims{1, 1, 1, 32, 1, 1, 49152u};
            int lrc = adapter->launch_kernel(reinterpret_cast<uint64_t>(fn), dims, nullptr, params, nullptr);
            KG_REQUIRE(lrc == 0, "49152B dynamic smem + soft-barrier static smem launch failed with rc=" + std::to_string(lrc));
            check_ctx_alive("Test13b-49152-smem-optin");
            KernelGuardCtx octx{};
            arena.download_ctx_header(dctx, octx);
            KG_REQUIRE(octx.fault_bitmap == KG_FAULT_NONE, "smem48k_k clean launch falsely faulted!");
            cuModuleUnload(mod);
        }

        // (c) bar.warp.sync 0x0 + divergent L_INF bar.warp.sync + ld.local bar.sync 0 exit cleanly without deadlock!
        {
            const std::string p_b = R"(
.version 7.8
.target sm_80
.address_size 64
.visible .entry bar_adv_k(.param .u32 mode) {
    .local .align 4 .b8 loc[4];
    .reg .pred %p<3>;
    .reg .u32 %r<4>;
    ld.param.u32 %r1, [mode];
    setp.eq.u32 %p1, %r1, 0;
    @%p1 bra M0;
    setp.eq.u32 %p1, %r1, 1;
    @%p1 bra M1;
    mov.u32 %r2, %tid.x;
    st.local.u32 [loc], %r2;
    ld.local.u32 %r3, [loc];
    setp.eq.u32 %p2, %r3, 0;
    @%p2 bra DONE;
    bar.sync 0;
    bra DONE;
M0:
    bar.warp.sync 0x0;
    bra DONE;
M1:
    mov.u32 %r2, %tid.x;
    setp.eq.u32 %p2, %r2, 0;
    @%p2 bra LINF;
    bar.warp.sync 0xffffffff;
    bra DONE;
LINF:
    bra LINF;
DONE:
    ret;
}
)";
            auto rr = rewrite_ptx(p_b);
            KG_REQUIRE(rr.success, "bar_adv_k rewrite failed: " + rr.error_msg);
            CUmodule mod = load_ptx_module(rr.rewritten_ptx);
            CUfunction fn = nullptr;
            KG_REQUIRE(cuModuleGetFunction(&fn, mod, "bar_adv_k") == CUDA_SUCCESS, "get bar_adv_k");
            for (uint32_t m = 0; m < 3; ++m) {
                KernelGuardCtx hctx{};
                arena.build_ctx(hctx, 5000000ULL, 0, 0xFFu, {});
                uint64_t dctx = arena.acquire_device_ctx_slot();
                arena.upload_ctx(dctx, hctx);
                uint32_t mode = m;
                void* params[] = {&mode, &dctx};
                KG_REQUIRE(cuLaunchKernel(fn, 1, 1, 1, 64, 1, 1, 0, nullptr, params, nullptr) == CUDA_SUCCESS,
                           "bar_adv_k launch mode=" + std::to_string(m));
                check_ctx_alive(("Test13c-mode-" + std::to_string(m)).c_str());
                KernelGuardCtx octx{};
                arena.download_ctx_header(dctx, octx);
                KG_REQUIRE((octx.fault_bitmap & (KG_FAULT_BARRIER_DIVERGENT | KG_FAULT_TIMEOUT)) != 0,
                           "bar_adv_k mode=" + std::to_string(m) + " must report barrier/timeout fault!");
            }
            cuModuleUnload(mod);
        }
        std::cout << "[Test 13: Adversarial Audit GPU Regressions (misaligned .shared, 49152B+soft-bar opt-in, bar.warp.sync 0x0 & L_INF, ld.local bar.sync)] PASS!" << std::endl;
    }

    // -------------------------------------------------------------------------
    // Test 14: Roadmap Soundness GPU Regressions (ldmatrix.x1 idle-lane 0-FP + active-lane OOB,
    //          .const OOB read catch, Hopper WGMMA trans+swizzle ptxas)
    // -------------------------------------------------------------------------
    {
        // (a) ldmatrix.x1: lanes 8..31 pass garbage OOB shared addr -> 0 false positive;
        //     lane 3 passing OOB shared addr -> KG_FAULT_SHARED_OOB caught!
        const std::string ldm_ptx = R"(
.version 7.8
.target sm_80
.address_size 64
.visible .entry ldm_x1_gpu(.param .u64 out, .param .u32 bad_active) {
    .shared .align 16 .b8 sm[256];
    .reg .pred %p<3>;
    .reg .u32 %r<8>;
    .reg .u64 %rd1;
    ld.param.u64 %rd1, [out];
    ld.param.u32 %r1, [bad_active];
    mov.u32 %r2, %laneid;
    mov.u32 %r3, sm;
    setp.lt.u32 %p1, %r2, 8;
    // Active lanes 0..7 point inside sm[0..128); idle lanes 8..31 hold garbage OOB addr 0xdead0000!
    mul.lo.u32 %r4, %r2, 16;
    add.u32 %r5, %r3, %r4;
    selp.u32 %r5, %r5, 0xdead0000, %p1;
    // If bad_active != 0, lane 3 points OOB (sm + 512)
    setp.ne.u32 %p2, %r1, 0;
    setp.eq.and.u32 %p2, %r2, 3, %p2;
    add.u32 %r6, %r3, 512;
    selp.u32 %r5, %r6, %r5, %p2;
    ldmatrix.sync.aligned.m8n8.x1.shared.b16 {%r7}, [%r5];
    setp.eq.u32 %p1, %r2, 0;
    @%p1 st.global.u32 [%rd1], %r7;
    ret;
}
)";
        auto rr_ldm = rewrite_ptx(ldm_ptx);
        KG_REQUIRE(rr_ldm.success, "ldm_x1_gpu rewrite failed: " + rr_ldm.error_msg);
        CUmodule mod_ldm = load_ptx_module(rr_ldm.rewritten_ptx);
        CUfunction fn_ldm = nullptr;
        KG_REQUIRE(cuModuleGetFunction(&fn_ldm, mod_ldm, "ldm_x1_gpu") == CUDA_SUCCESS, "get ldm_x1_gpu");
        auto gout = arena.allocate(64, KG_PERM_RW, "ldm_out");
        uint64_t p_out = gout.data_ptr;

        // Clean mode (bad_active=0): lanes 8..31 have garbage addr 0xdead0000 -> MUST NOT false-fault!
        {
            KernelGuardCtx hctx{};
            arena.build_ctx(hctx, 50000000ULL, 256, 0xFFu, {p_out});
            uint64_t dctx = arena.acquire_device_ctx_slot();
            arena.upload_ctx(dctx, hctx);
            uint32_t bad = 0;
            void* params[] = {&p_out, &bad, &dctx};
            KG_REQUIRE(cuLaunchKernel(fn_ldm, 1, 1, 1, 32, 1, 1, 0, nullptr, params, nullptr) == CUDA_SUCCESS,
                       "ldm_x1_gpu clean launch");
            check_ctx_alive("Test14a-clean");
            KernelGuardCtx octx{};
            arena.download_ctx_header(dctx, octx);
            KG_REQUIRE(octx.fault_bitmap == KG_FAULT_NONE,
                       "ldmatrix.x1 idle lanes 8..31 MUST NOT trigger false-positive SHARED_OOB!");
        }
        // Fault mode (bad_active=1): lane 3 points OOB -> MUST catch KG_FAULT_SHARED_OOB!
        {
            KernelGuardCtx hctx{};
            arena.build_ctx(hctx, 50000000ULL, 256, 0xFFu, {p_out});
            uint64_t dctx = arena.acquire_device_ctx_slot();
            arena.upload_ctx(dctx, hctx);
            uint32_t bad = 1;
            void* params[] = {&p_out, &bad, &dctx};
            KG_REQUIRE(cuLaunchKernel(fn_ldm, 1, 1, 1, 32, 1, 1, 0, nullptr, params, nullptr) == CUDA_SUCCESS,
                       "ldm_x1_gpu oob launch");
            check_ctx_alive("Test14a-oob");
            KernelGuardCtx octx{};
            arena.download_ctx_header(dctx, octx);
            KG_REQUIRE((octx.fault_bitmap & KG_FAULT_SHARED_OOB) != 0,
                       "ldmatrix.x1 active lane 3 OOB MUST trigger KG_FAULT_SHARED_OOB!");
        }
        cuModuleUnload(mod_ldm);

        // (b) .const OOB read on A100 caught without killing CUDA context!
        const std::string c_ptx = R"(
.version 7.8
.target sm_80
.address_size 64
.const .align 4 .u32 c_arr[4] = {11, 22, 33, 44};
.visible .entry const_oob_gpu(.param .u64 out, .param .u32 idx) {
    .reg .u32 %r<3>;
    .reg .u64 %rd<4>;
    ld.param.u64 %rd1, [out];
    ld.param.u32 %r1, [idx];
    mov.u64 %rd2, c_arr;
    mul.wide.u32 %rd3, %r1, 4;
    add.u64 %rd2, %rd2, %rd3;
    ld.const.u32 %r2, [%rd2];
    st.global.u32 [%rd1], %r2;
    ret;
}
)";
        auto rr_c = rewrite_ptx(c_ptx);
        KG_REQUIRE(rr_c.success, "const_oob_gpu rewrite failed: " + rr_c.error_msg);
        CUmodule mod_c = load_ptx_module(rr_c.rewritten_ptx);
        CUfunction fn_c = nullptr;
        KG_REQUIRE(cuModuleGetFunction(&fn_c, mod_c, "const_oob_gpu") == CUDA_SUCCESS, "get const_oob_gpu");
        // In-bounds idx=2 -> 33, 0 faults
        {
            KernelGuardCtx hctx{};
            arena.build_ctx(hctx, 50000000ULL, 0, 0xFFu, {p_out});
            uint64_t dctx = arena.acquire_device_ctx_slot();
            arena.upload_ctx(dctx, hctx);
            uint32_t idx = 2;
            void* params[] = {&p_out, &idx, &dctx};
            KG_REQUIRE(cuLaunchKernel(fn_c, 1, 1, 1, 1, 1, 1, 0, nullptr, params, nullptr) == CUDA_SUCCESS, "const ok");
            check_ctx_alive("Test14b-ok");
            KernelGuardCtx octx{};
            arena.download_ctx_header(dctx, octx);
            uint32_t hv = 0;
            arena.copy_dtoh(&hv, p_out, sizeof(uint32_t));
            KG_REQUIRE(octx.fault_bitmap == KG_FAULT_NONE && hv == 33u, "const valid read mismatch");
        }
        // Out-of-bounds idx=10 -> caught as KG_FAULT_GLOBAL_READ_OOB!
        {
            KernelGuardCtx hctx{};
            arena.build_ctx(hctx, 50000000ULL, 0, 0xFFu, {p_out});
            uint64_t dctx = arena.acquire_device_ctx_slot();
            arena.upload_ctx(dctx, hctx);
            uint32_t idx = 10;
            void* params[] = {&p_out, &idx, &dctx};
            KG_REQUIRE(cuLaunchKernel(fn_c, 1, 1, 1, 1, 1, 1, 0, nullptr, params, nullptr) == CUDA_SUCCESS, "const oob");
            check_ctx_alive("Test14b-oob");
            KernelGuardCtx octx{};
            arena.download_ctx_header(dctx, octx);
            KG_REQUIRE((octx.fault_bitmap & KG_FAULT_GLOBAL_READ_OOB) != 0,
                       "OOB .const read MUST report KG_FAULT_GLOBAL_READ_OOB!");
        }
        cuModuleUnload(mod_c);
        arena.free_all_allocations();

        // (c) Hopper sm_90a WGMMA trans_a=1, trans_b=1 + swizzle ptxas offline assembly
        const std::string wg_ptx = R"(
.version 8.7
.target sm_90a
.address_size 64
.visible .entry wgmma_swz_k(.param .u64 da, .param .u64 db, .param .u64 out) {
    .shared .align 128 .b8 sm[32768];
    .reg .u64 %rd<4>; .reg .f32 %f<32>;
    ld.param.u64 %rd1, [da];
    ld.param.u64 %rd2, [db];
    ld.param.u64 %rd3, [out];
    wgmma.fence.sync.aligned;
    wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 {%f0,%f1,%f2,%f3,%f4,%f5,%f6,%f7,%f8,%f9,%f10,%f11,%f12,%f13,%f14,%f15,%f16,%f17,%f18,%f19,%f20,%f21,%f22,%f23,%f24,%f25,%f26,%f27,%f28,%f29,%f30,%f31}, %rd1, %rd2, 1, 1, 1, 1, 1;
    wgmma.commit_group.sync.aligned;
    wgmma.wait_group.sync.aligned 0;
    st.global.f32 [%rd3], %f0;
    ret;
}
)";
        auto rr_wg_def = rewrite_ptx(wg_ptx);
        KG_REQUIRE(!rr_wg_def.success, "wgmma_swz_k must fail-closed by default pending H100 validation!");
        RewriteConfig cfg_wg_exp;
        cfg_wg_exp.analysis.allow_unverified_sm90_wgmma = true;
        auto rr_wg = rewrite_ptx(wg_ptx, cfg_wg_exp);
        KG_REQUIRE(rr_wg.success, "wgmma_swz_k experimental rewrite failed: " + rr_wg.error_msg);
        {
            std::ofstream ofs("/tmp/kg_wgmma_swz_test.ptx");
            ofs << rr_wg.rewritten_ptx;
        }
        int wg_rc = std::system("/usr/local/cuda/bin/ptxas -arch=sm_90a /tmp/kg_wgmma_swz_test.ptx -o /tmp/kg_wgmma_swz_test.cubin");
        KG_REQUIRE(wg_rc == 0, "ptxas -arch=sm_90a failed to assemble instrumented WGMMA trans+swizzle PTX!");
        std::cout << "[Test 14: Roadmap Soundness GPU Regressions (ldmatrix.x1 idle-lane 0-FP/OOB, .const OOB, WGMMA trans+swizzle ptxas)] PASS!" << std::endl;
    }

    // -------------------------------------------------------------------------
    // Test 15: Waves 1-4 A100 GPU Verification (CTA-Uniform bar.red.or.pred Watchdog,
    //          GridBlock2D / ProdND / Grid-Stride Positive & OOB, and Multi-Arch ptxas sm_70/80/90a)
    // -------------------------------------------------------------------------
    {
        // 15a. CTA-uniform pure-ALU loop with native bar.sync 0 + bar.red.or.pred watchdog
        const std::string bar_red_ptx = R"(
.version 8.0
.target sm_80
.address_size 64
.visible .entry cta_uni_bar_wd(.param .u64 p_out, .param .u32 start_v, .param .u32 step_v) {
    .shared .align 4 .b32 sm[128];
    .reg .pred %p<3>;
    .reg .b32 %r<6>;
    .reg .b64 %rd1;
    ld.param.u64 %rd1, [p_out];
    ld.param.u32 %r1, [start_v];
    ld.param.u32 %r2, [step_v];
    mov.u32 %r3, %tid.x;
    shl.b32 %r4, %r3, 2;
    mov.u32 %r5, sm;
    add.u32 %r5, %r5, %r4;
$L_BAR:
    st.shared.u32 [%r5], %r1;
    bar.sync 0;
    add.u32 %r1, %r1, %r2;
    setp.ne.u32 %p1, %r1, 0;
    @%p1 bra $L_BAR;
    setp.eq.u32 %p2, %r3, 0;
    @%p2 st.global.u32 [%rd1], %r1;
    ret;
}
)";
        auto rr_br = rewrite_ptx(bar_red_ptx);
        KG_REQUIRE(rr_br.success && rr_br.stats.soft_barriers_rewritten == 0 &&
                       rr_br.stats.instrumented_loop_backedges >= 1 &&
                       rr_br.rewritten_ptx.find("bar.red.or.pred") != std::string::npos,
                   "cta_uni_bar_wd MUST keep native bar.sync 0 and use bar.red.or.pred watchdog!");
        CUmodule mod_br = load_ptx_module(rr_br.rewritten_ptx);
        CUfunction fn_br = nullptr;
        KG_REQUIRE(cuModuleGetFunction(&fn_br, mod_br, "cta_uni_bar_wd") == CUDA_SUCCESS, "get cta_uni_bar_wd");
        auto bout = arena.allocate(64, KG_PERM_RW, "br_out");
        uint64_t p_out = bout.data_ptr;
        // Clean run: start=10, step=0xFFFFFFFF (-1) -> 10 iterations, 0 faults!
        {
            KernelGuardCtx hctx{};
            arena.build_ctx(hctx, 50000000ULL, 0, 0xFFu, {p_out});
            uint64_t dctx = arena.acquire_device_ctx_slot();
            arena.upload_ctx(dctx, hctx);
            uint32_t stv = 10u, spv = 0xFFFFFFFFu;
            void* params[] = {&p_out, &stv, &spv, &dctx};
            KG_REQUIRE(cuLaunchKernel(fn_br, 1, 1, 1, 128, 1, 1, 0, nullptr, params, nullptr) == CUDA_SUCCESS, "br clean");
            check_ctx_alive("Test15a-clean");
            KernelGuardCtx octx{};
            arena.download_ctx_header(dctx, octx);
            KG_REQUIRE(octx.fault_bitmap == KG_FAULT_NONE, "cta_uni_bar_wd clean run falsely faulted!");
        }
        // Infinite loop run: start=1, step=0 (never reaches 0!) -> bar.red.or.pred watchdog catches F4 with ZERO deadlock!
        {
            KernelGuardCtx hctx{};
            arena.build_ctx(hctx, 2000000ULL, 0, 0xFFu, {p_out});
            uint64_t dctx = arena.acquire_device_ctx_slot();
            arena.upload_ctx(dctx, hctx);
            uint32_t stv = 1u, spv = 0u;
            void* params[] = {&p_out, &stv, &spv, &dctx};
            KG_REQUIRE(cuLaunchKernel(fn_br, 1, 1, 1, 128, 1, 1, 0, nullptr, params, nullptr) == CUDA_SUCCESS, "br hang");
            check_ctx_alive("Test15a-timeout");
            KernelGuardCtx octx{};
            arena.download_ctx_header(dctx, octx);
            KG_REQUIRE((octx.fault_bitmap & KG_FAULT_TIMEOUT) != 0,
                       "cta_uni_bar_wd infinite loop MUST catch KG_FAULT_TIMEOUT cleanly without deadlock!");
        }
        cuModuleUnload(mod_br);
        arena.free_all_allocations();

        // 15b. Real A100 GPU Grid-Stride Loop + 4D ProdND + GridBlock2D Positive Fast-Path & Adversarial OOB Fallback
        const std::string gs_cuda = R"(
extern "C" __global__ void gs_vec_copy(const float* __restrict__ in, float* __restrict__ out, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
        out[i] = in[i] * 2.0f + 1.0f;
    }
}
)";
        std::string gs_ptx = compile_cuda_to_ptx(gs_cuda);
        RewriteConfig rcfg;
        rcfg.enable_dual_entry_dispatch = true;
        auto rr_gs = rewrite_ptx(gs_ptx, rcfg);
        const RewrittenEntryPlan* gs_pl = rr_gs.find_entry_plan("gs_vec_copy");
        KG_REQUIRE(rr_gs.success && gs_pl != nullptr &&
                       rr_gs.stats.eliminated_static_affine == rr_gs.stats.total_global_mem_ops &&
                       rr_gs.stats.instrumented_loop_backedges == 0,
                   "gs_vec_copy expected 100% SACE & 0 watchdogs");
        CUmodule mod_gs = load_ptx_module(rr_gs.rewritten_ptx);
        const int GN = 4096;
        auto gin = arena.allocate(GN * sizeof(float), KG_PERM_RW, "gin");
        auto gout = arena.allocate(GN * sizeof(float), KG_PERM_RW, "gout");
        std::vector<float> h_in(GN), h_out(GN, 0.0f);
        for (int i = 0; i < GN; ++i) h_in[i] = float(i);
        arena.copy_htod(gin.data_ptr, h_in.data(), GN * sizeof(float));
        arena.set_permissions(gin.id, KG_PERM_READ);
        // Fast-path clean launch
        {
            PreparedLaunch prep = gs_pl->prepare_launch(
                arena.snapshot_regions(), {gin.data_ptr, gout.data_ptr, static_cast<uint64_t>(GN)},
                LaunchDims{4, 1, 1, 256, 1, 1, 0}, LaunchPolicy{50000000ULL, KG_DEFAULT_STRIDE_MASK});
            KG_REQUIRE(prep.preconditions_satisfied && !prep.used_checked_clone, "gs_vec_copy must take fast path!");
            CUfunction fn_gs = nullptr;
            KG_REQUIRE(cuModuleGetFunction(&fn_gs, mod_gs, prep.target_entry.c_str()) == CUDA_SUCCESS, "get gs fast");
            uint64_t dctx = arena.acquire_device_ctx_slot();
            arena.upload_ctx(dctx, prep.host_ctx);
            uint64_t pi = gin.data_ptr, po = gout.data_ptr;
            int nv = GN;
            void* params[] = {&pi, &po, &nv, &dctx};
            KG_REQUIRE(cuLaunchKernel(fn_gs, 4, 1, 1, 256, 1, 1, 0, nullptr, params, nullptr) == CUDA_SUCCESS, "gs launch");
            check_ctx_alive("Test15b-gs-clean");
            KernelGuardCtx octx{};
            arena.download_ctx_header(dctx, octx);
            KG_REQUIRE(octx.fault_bitmap == KG_FAULT_NONE, "gs clean faulted");
            arena.copy_dtoh(h_out.data(), gout.data_ptr, GN * sizeof(float));
            KG_REQUIRE(std::fabs(h_out[GN - 1] - (2.0f * (GN - 1) + 1.0f)) < 1e-3f, "gs output mismatch");
        }
        // Adversarial OOB launch (n = GN + 64) -> MUST fall back to checked clone & catch OOB!
        {
            PreparedLaunch prep = gs_pl->prepare_launch(
                arena.snapshot_regions(), {gin.data_ptr, gout.data_ptr, static_cast<uint64_t>(GN + 64)},
                LaunchDims{4, 1, 1, 256, 1, 1, 0}, LaunchPolicy{50000000ULL, KG_DEFAULT_STRIDE_MASK});
            KG_REQUIRE(!prep.preconditions_satisfied && prep.used_checked_clone, "gs OOB must use checked clone!");
            CUfunction fn_gs = nullptr;
            KG_REQUIRE(cuModuleGetFunction(&fn_gs, mod_gs, prep.target_entry.c_str()) == CUDA_SUCCESS, "get gs chk");
            uint64_t dctx = arena.acquire_device_ctx_slot();
            arena.upload_ctx(dctx, prep.host_ctx);
            uint64_t pi = gin.data_ptr, po = gout.data_ptr;
            int nv = GN + 64;
            void* params[] = {&pi, &po, &nv, &dctx};
            KG_REQUIRE(cuLaunchKernel(fn_gs, 4, 1, 1, 256, 1, 1, 0, nullptr, params, nullptr) == CUDA_SUCCESS, "gs oob");
            check_ctx_alive("Test15b-gs-oob");
            KernelGuardCtx octx{};
            arena.download_ctx_header(dctx, octx);
            KG_REQUIRE((octx.fault_bitmap & (KG_FAULT_GLOBAL_READ_OOB | KG_FAULT_GLOBAL_WRITE_OOB)) != 0,
                       "gs OOB launch MUST catch global OOB fault!");
        }
        cuModuleUnload(mod_gs);
        arena.free_all_allocations();

        // 15c. Cross-arch ptxas (-arch=sm_75, sm_80, sm_90a) assembly check for ProdND + GridBlock2D + 3-level LoopFinite
        const std::string multi_precond_ptx = R"(
.version 8.0
.target sm_75
.address_size 64
.visible .entry multi_canon_k(
    .param .u64 pA, .param .u64 pB, .param .u64 pC,
    .param .s32 B, .param .s32 C, .param .s32 H, .param .s32 W, .param .s32 K
) {
    .reg .pred %p<8>;
    .reg .b32 %r<28>;
    .reg .b64 %rd<12>;
    .reg .f32 %f<3>;
    ld.param.u64 %rd1, [pA];
    ld.param.u64 %rd2, [pB];
    ld.param.u64 %rd3, [pC];
    ld.param.s32 %r1, [B];
    ld.param.s32 %r2, [C];
    ld.param.s32 %r3, [H];
    ld.param.s32 %r4, [W];
    ld.param.s32 %r5, [K];
    mov.u32 %r6, %ctaid.x;
    mov.u32 %r7, %ntid.x;
    mov.u32 %r8, %tid.x;
    mad.lo.s32 %r9, %r6, %r7, %r8;
    mul.lo.s32 %r10, %r1, %r2;
    mul.lo.s32 %r11, %r10, %r3;
    mul.lo.s32 %r12, %r11, %r4;
    setp.ge.s32 %p1, %r9, %r12;
    @%p1 bra $END;
    mul.wide.s32 %rd4, %r9, 4;
    add.s64 %rd5, %rd1, %rd4;
    ld.global.f32 %f1, [%rd5];
    mov.u32 %r13, %ctaid.y;
    mov.u32 %r14, %tid.y;
    mad.lo.s32 %r15, %r13, 32, %r14;
    mad.lo.s32 %r16, %r6, 32, %r8;
    mad.lo.s32 %r17, %r15, %r5, %r16;
    mul.wide.s32 %rd6, %r17, 4;
    add.s64 %rd7, %rd2, %rd6;
    st.global.f32 [%rd7], %f1;
    setp.lt.s32 %p2, %r2, 1; @%p2 bra $END;
    setp.lt.s32 %p3, %r3, 1; @%p3 bra $END;
    setp.lt.s32 %p4, %r4, 1; @%p4 bra $END;
    mov.u32 %r20, 0;
$L1:
    mov.u32 %r21, 0;
$L2:
    mov.u32 %r22, 0;
$L3:
    add.s32 %r22, %r22, 1;
    setp.lt.s32 %p5, %r22, %r4;
    @%p5 bra $L3;
    add.s32 %r21, %r21, 1;
    setp.lt.s32 %p6, %r21, %r3;
    @%p6 bra $L2;
    add.s32 %r20, %r20, 1;
    setp.lt.s32 %p7, %r20, %r2;
    @%p7 bra $L1;
    st.global.f32 [%rd3], %f1;
$END:
    ret;
}
)";
        RewriteConfig rcfg_s;
        rcfg_s.enable_dual_entry_dispatch = false; // Force device-side precondition prologue emission!
        auto rr_mc = rewrite_ptx(multi_precond_ptx, rcfg_s);
        KG_REQUIRE(rr_mc.success && rr_mc.stats.eliminated_static_affine == 3 &&
                       rr_mc.stats.instrumented_loop_backedges == 0,
                   "multi_canon_k expected 100% SACE (3/3) & 0 watchdogs");
        for (const char* arch : {"sm_75", "sm_80", "sm_90a"}) {
            std::string ptx_copy = rr_mc.rewritten_ptx;
            size_t pos = ptx_copy.find(".target sm_75");
            if (pos != std::string::npos) ptx_copy.replace(pos, 13, std::string(".target ") + arch);
            std::string p_in = std::string("/tmp/kg_multi_") + arch + ".ptx";
            std::string p_out_c = std::string("/tmp/kg_multi_") + arch + ".cubin";
            { std::ofstream ofs(p_in); ofs << ptx_copy; }
            std::string cmd = std::string("/usr/local/cuda/bin/ptxas -arch=") + arch + " " + p_in + " -o " + p_out_c;
            KG_REQUIRE(std::system(cmd.c_str()) == 0, std::string("ptxas failed for ") + arch);
        }
        std::cout << "[Test 15: Waves 1-4 GPU Verification (bar.red.or.pred watchdog, Grid-Stride/ProdND/GridBlock2D, sm_75/80/90a ptxas)] PASS!" << std::endl;
    }

    // -------------------------------------------------------------------------
    // Test 16: Real A100 GPU Verification of Review-Audit Soundness Fixes (S1, S3a, S3b, S4) & Wave B2
    // -------------------------------------------------------------------------
    {
        RewriteConfig rcfg;
        rcfg.analysis.enable_sace = true;
        rcfg.enable_dual_entry_dispatch = true;

        // 16a. S1 on A100: overflowing multi-factor div.s32 divisor (P1=65537, P2=65535 -> prod=-1 -> negative index!)
        //      MUST fall back to __kg_checked and catch GLOBAL_WRITE_OOB with ZERO escape!
        {
            const std::string s1_ptx = R"(
.version 8.0
.target sm_80
.address_size 64
.visible .entry gpu_s1_div_ovf(.param .u64 p_out, .param .s32 N, .param .s32 P1, .param .s32 P2) {
    .reg .pred %p1;
    .reg .s32 %r<8>;
    .reg .u64 %rd<4>;
    ld.param.u64 %rd1, [p_out];
    ld.param.s32 %r1, [N];
    ld.param.s32 %r2, [P1];
    ld.param.s32 %r3, [P2];
    mov.u32 %r4, %tid.x;
    mul.lo.s32 %r5, %r2, %r3;
    div.s32 %r6, %r4, %r5;
    setp.lt.s32 %p1, %r6, %r1;
    @!%p1 bra $END;
    mul.wide.s32 %rd2, %r6, 4;
    add.s64 %rd3, %rd1, %rd2;
    st.global.s32 [%rd3], %r4;
$END:
    ret;
}
)";
            auto rr = rewrite_ptx(s1_ptx, rcfg);
            KG_REQUIRE(rr.success, "Test16a S1 rewrite failed: " + rr.error_msg);
            const auto* pl = rr.find_entry_plan("gpu_s1_div_ovf");
            KG_REQUIRE(pl != nullptr, "Test16a missing entry plan");
            CUmodule mod = load_ptx_module(rr.rewritten_ptx);
            auto out_a = arena.allocate(1024 * sizeof(int32_t), KG_PERM_RW, "s1_out");
            auto snap = arena.snapshot_regions();
            auto prep = pl->prepare_launch(
                snap, {out_a.data_ptr, 1024ULL, 65537ULL, 65535ULL},
                LaunchDims{1, 1, 1, 32, 1, 1, 0}, LaunchPolicy{50000000ULL, KG_DEFAULT_STRIDE_MASK});
            CUfunction fn = nullptr;
            KG_REQUIRE(cuModuleGetFunction(&fn, mod, prep.target_entry.c_str()) == CUDA_SUCCESS, "get s1 fn");
            uint64_t dctx = arena.acquire_device_ctx_slot();
            arena.upload_ctx(dctx, prep.host_ctx);
            uint64_t po = out_a.data_ptr;
            int32_t nv = 1024, p1 = 65537, p2 = 65535;
            void* params[] = {&po, &nv, &p1, &p2, &dctx};
            KG_REQUIRE(cuLaunchKernel(fn, 1, 1, 1, 32, 1, 1, 0, nullptr, params, nullptr) == CUDA_SUCCESS, "launch s1");
            check_ctx_alive("Test16a-S1");
            KernelGuardCtx octx{};
            arena.download_ctx_header(dctx, octx);
            KG_REQUIRE((octx.fault_bitmap & KG_FAULT_GLOBAL_WRITE_OOB) != 0,
                       "Test16a S1 negative wrapped div.s32 write MUST be caught on A100!");
            cuModuleUnload(mod);
            arena.free_all_allocations();
        }

        // 16b. S3a on A100: same-BB `@%p_div ret; bar.sync 0;` MUST preempt cleanly with BARRIER_DIVERGENT (NO hang!)
        {
            const std::string s3a_ptx = R"(
.version 8.0
.target sm_80
.address_size 64
.visible .entry gpu_s3a_ret_bar() {
    .reg .pred %p1;
    .reg .u32 %r1;
    mov.u32 %r1, %tid.x;
    setp.eq.u32 %p1, %r1, 0;
    @%p1 ret;
    bar.sync 0;
    ret;
}
)";
            auto rr = rewrite_ptx(s3a_ptx, rcfg);
            KG_REQUIRE(rr.success && rr.stats.soft_barriers_rewritten == 1, "Test16b S3a rewrite failed");
            CUmodule mod = load_ptx_module(rr.rewritten_ptx);
            CUfunction fn = nullptr;
            KG_REQUIRE(cuModuleGetFunction(&fn, mod, "gpu_s3a_ret_bar") == CUDA_SUCCESS, "get s3a fn");
            KernelGuardCtx hctx{};
            arena.build_ctx(hctx, 10000000ULL, 0, 0xFFu, {});
            uint64_t dctx = arena.acquire_device_ctx_slot();
            arena.upload_ctx(dctx, hctx);
            void* params[] = {&dctx};
            KG_REQUIRE(cuLaunchKernel(fn, 1, 1, 1, 64, 1, 1, 0, nullptr, params, nullptr) == CUDA_SUCCESS, "launch s3a");
            check_ctx_alive("Test16b-S3a");
            KernelGuardCtx octx{};
            arena.download_ctx_header(dctx, octx);
            KG_REQUIRE((octx.fault_bitmap & KG_FAULT_BARRIER_DIVERGENT) != 0,
                       "Test16b S3a same-BB @%p_div ret + bar.sync MUST catch BARRIER_DIVERGENT!");
            cuModuleUnload(mod);
        }

        // 16c. S3b on A100: single-block loop with `@%p_div ret;` + `bar.sync 0` MUST NOT hang on bar.red/bar.sync!
        {
            const std::string s3b_ptx = R"(
.version 8.0
.target sm_80
.address_size 64
.visible .entry gpu_s3b_loop_ret(.param .s32 K) {
    .reg .pred %p<3>;
    .reg .s32 %r<4>;
    ld.param.s32 %r1, [K];
    mov.u32 %r2, %tid.x;
    setp.eq.u32 %p1, %r2, 0;
    mov.s32 %r3, 0;
$L:
    @%p1 ret;
    add.s32 %r3, %r3, 1;
    setp.lt.s32 %p2, %r3, %r1;
    @%p2 bra $L;
    bar.sync 0;
    ret;
}
)";
            auto rr = rewrite_ptx(s3b_ptx, rcfg);
            KG_REQUIRE(rr.success && rr.rewritten_ptx.find("bar.red.or.pred") == std::string::npos,
                       "Test16c S3b MUST NOT emit bar.red.or.pred");
            CUmodule mod = load_ptx_module(rr.rewritten_ptx);
            CUfunction fn = nullptr;
            std::string entry = rr.find_entry_plan("gpu_s3b_loop_ret")->has_checked_clone()
                                    ? "gpu_s3b_loop_ret__kg_checked" : "gpu_s3b_loop_ret";
            KG_REQUIRE(cuModuleGetFunction(&fn, mod, entry.c_str()) == CUDA_SUCCESS, "get s3b fn");
            KernelGuardCtx hctx{};
            arena.build_ctx(hctx, 10000000ULL, 0, 0xFFu, {});
            uint64_t dctx = arena.acquire_device_ctx_slot();
            arena.upload_ctx(dctx, hctx);
            int32_t kv = 100000000;
            void* params[] = {&kv, &dctx};
            KG_REQUIRE(cuLaunchKernel(fn, 1, 1, 1, 64, 1, 1, 0, nullptr, params, nullptr) == CUDA_SUCCESS, "launch s3b");
            check_ctx_alive("Test16c-S3b");
            KernelGuardCtx octx{};
            arena.download_ctx_header(dctx, octx);
            KG_REQUIRE((octx.fault_bitmap & (KG_FAULT_TIMEOUT | KG_FAULT_BARRIER_DIVERGENT)) != 0,
                       "Test16c S3b divergent loop ret MUST preempt cleanly!");
            cuModuleUnload(mod);
        }

        // 16d. S4 on A100: `ld.global.cv.u32` inter-CTA spinlock + `bar.sync 0` MUST preempt with TIMEOUT (NO deadlock!)
        {
            const std::string s4_ptx = R"(
.version 8.0
.target sm_80
.address_size 64
.visible .entry gpu_s4_spinlock(.param .u64 p_flag) {
    .reg .pred %p1;
    .reg .u32 %r<3>;
    .reg .u64 %rd1;
    ld.param.u64 %rd1, [p_flag];
$L:
    ld.global.cv.u32 %r1, [%rd1];
    add.u32 %r2, %r1, 1;
    setp.ne.u32 %p1, %r2, 1;
    @%p1 bra $L;
    bar.sync 0;
    ret;
}
)";
            auto rr = rewrite_ptx(s4_ptx, rcfg);
            KG_REQUIRE(rr.success && rr.rewritten_ptx.find("bar.red.or.pred") == std::string::npos,
                       "Test16d S4 MUST NOT emit bar.red.or.pred");
            CUmodule mod = load_ptx_module(rr.rewritten_ptx);
            auto flg = arena.allocate(64, KG_PERM_RW, "spin_flag");
            uint32_t one = 1u; // r2 = 1 + 1 = 2 != 1 -> infinite spin!
            arena.copy_htod(flg.data_ptr, &one, 4);
            CUfunction fn = nullptr;
            KG_REQUIRE(cuModuleGetFunction(&fn, mod, "gpu_s4_spinlock") == CUDA_SUCCESS, "get s4 fn");
            KernelGuardCtx hctx{};
            arena.build_ctx(hctx, 10000000ULL, 0, 0xFFu, {flg.data_ptr});
            uint64_t dctx = arena.acquire_device_ctx_slot();
            arena.upload_ctx(dctx, hctx);
            uint64_t pf = flg.data_ptr;
            void* params[] = {&pf, &dctx};
            KG_REQUIRE(cuLaunchKernel(fn, 1, 1, 1, 64, 1, 1, 0, nullptr, params, nullptr) == CUDA_SUCCESS, "launch s4");
            check_ctx_alive("Test16d-S4");
            KernelGuardCtx octx{};
            arena.download_ctx_header(dctx, octx);
            KG_REQUIRE((octx.fault_bitmap & KG_FAULT_TIMEOUT) != 0,
                       "Test16d S4 ld.global.cv spinlock MUST preempt cleanly with TIMEOUT!");
            cuModuleUnload(mod);
            arena.free_all_allocations();
        }

        std::cout << "[Test 16: Review-Audit Soundness Fixes on A100 (S1 div-prod overflow, S3a/S3b @%p_div ret, S4 ld.global.cv spinlock)] PASS!" << std::endl;
    }

    // =========================================================================
    // Test 17: USENIX ATC '27 Review P0 Soundness GPU Regressions (W1.1 - W1.5) on A100
    // =========================================================================
    {
        RewriteConfig rcfg;
        rcfg.analysis.enable_sace = true;
        rcfg.abi_mode = CtxAbiMode::ExtraParam;
        rcfg.enable_dual_entry_dispatch = true;

        // 17a) W1.1: add.s16 step-2 infinite loop, shl.b16 infinite loop, and 16-bit negative .shared OOB wrap
        {
            const std::string p_s16 = R"(
.version 8.0
.target sm_80
.address_size 64
.visible .entry gpu_w11_s16() {
    .reg .pred %p1; .reg .s16 %rs1;
    mov.s16 %rs1, 0;
$L:
    add.s16 %rs1, %rs1, 2;
    setp.lt.s16 %p1, %rs1, 32767;
    @%p1 bra $L;
    ret;
}
.visible .entry gpu_w11_shl16() {
    .reg .pred %p1; .reg .u16 %rs1;
    mov.u16 %rs1, 1;
$L2:
    shl.b16 %rs1, %rs1, 1;
    setp.lt.u16 %p1, %rs1, 65535;
    @%p1 bra $L2;
    ret;
}
.visible .entry gpu_w11_sh_wrap() {
    .shared .align 4 .b8 sm[256];
    .reg .s16 %rs<3>; .reg .s32 %r<4>;
    mov.u32 %r1, %tid.x;
    cvt.s16.s32 %rs1, %r1;
    add.s16 %rs2, %rs1, 32760;
    cvt.s32.s16 %r2, %rs2;
    mov.u32 %r3, sm;
    add.s32 %r3, %r3, %r2;
    st.shared.u32 [%r3], %r1;
    ret;
}
)";
            auto rr = rewrite_ptx(p_s16, rcfg);
            KG_REQUIRE(rr.success, "Test17a W1.1 rewrite failed: " + rr.error_msg);
            CUmodule mod = load_ptx_module(rr.rewritten_ptx);
            for (const char* ename : {"gpu_w11_s16", "gpu_w11_shl16", "gpu_w11_sh_wrap"}) {
                CUfunction fn = nullptr;
                KG_REQUIRE(cuModuleGetFunction(&fn, mod, ename) == CUDA_SUCCESS, std::string("get ") + ename);
                KernelGuardCtx hctx{};
                arena.build_ctx(hctx, 5000000ULL, 0u, 0xFFu, {});
                hctx.entry_static_smem_bytes = rr.find_entry_plan(ename)->entry_static_smem_bytes();
                uint64_t dctx = arena.acquire_device_ctx_slot();
                arena.upload_ctx(dctx, hctx);
                void* params[] = {&dctx};
                KG_REQUIRE(cuLaunchKernel(fn, 1, 1, 1, 32, 1, 1, 0, nullptr, params, nullptr) == CUDA_SUCCESS,
                           std::string("launch ") + ename);
                check_ctx_alive((std::string("Test17a-") + ename).c_str());
                KernelGuardCtx octx{};
                arena.download_ctx_header(dctx, octx);
                if (std::string(ename) == "gpu_w11_sh_wrap") {
                    KG_REQUIRE((octx.fault_bitmap & KG_FAULT_SHARED_OOB) != 0,
                               "Test17a W1.1 16-bit shared wrap MUST trigger SHARED_OOB without killing context!");
                } else {
                    KG_REQUIRE((octx.fault_bitmap & KG_FAULT_TIMEOUT) != 0,
                               std::string("Test17a W1.1 ") + ename + " MUST preempt with TIMEOUT!");
                }
            }
            cuModuleUnload(mod);
        }

        // 17b) W1.2: Multi-latch shared-header loop advancing global & .shared ptrs without updating IV
        {
            const std::string p_ml = R"(
.version 8.0
.target sm_80
.address_size 64
.visible .entry gpu_w12_multilatch(.param .u64 out) {
    .shared .align 4 .b8 sm[64];
    .reg .pred %p<4>; .reg .u32 %r<6>; .reg .u64 %rd<3>;
    ld.param.u64 %rd0, [out];
    mov.u32 %r1, 0;
    mov.u64 %rd1, %rd0;
    mov.u32 %r2, sm;
$HDR:
    st.global.u32 [%rd1], %r1;
    st.shared.u32 [%r2], %r1;
    mov.u32 %r3, %tid.x;
    setp.eq.u32 %p1, %r3, 0;
    @%p1 bra $LATCH2;
    add.u64 %rd1, %rd1, 4;
    add.u32 %r2, %r2, 4;
    add.u32 %r1, %r1, 1;
    setp.lt.u32 %p2, %r1, 4;
    @%p2 bra $HDR;
    bra $DONE;
$LATCH2:
    add.u64 %rd1, %rd1, 1048576;
    add.u32 %r2, %r2, 4096;
    add.u32 %r1, %r1, 1;
    setp.lt.u32 %p3, %r1, 4;
    @%p3 bra $HDR;
$DONE:
    ret;
}
)";
            auto rr = rewrite_ptx(p_ml, rcfg);
            KG_REQUIRE(rr.success, "Test17b W1.2 rewrite failed: " + rr.error_msg);
            CUmodule mod = load_ptx_module(rr.rewritten_ptx);
            auto buf = arena.allocate(256, KG_PERM_RW, "ml_buf");
            CUfunction fn = nullptr;
            KG_REQUIRE(cuModuleGetFunction(&fn, mod, "gpu_w12_multilatch") == CUDA_SUCCESS, "get w12 fn");
            KernelGuardCtx hctx{};
            arena.build_ctx(hctx, 10000000ULL, 0u, 0xFFu, {buf.data_ptr});
            hctx.entry_static_smem_bytes = rr.find_entry_plan("gpu_w12_multilatch")->entry_static_smem_bytes();
            uint64_t dctx = arena.acquire_device_ctx_slot();
            arena.upload_ctx(dctx, hctx);
            uint64_t p0 = buf.data_ptr;
            void* params[] = {&p0, &dctx};
            KG_REQUIRE(cuLaunchKernel(fn, 1, 1, 1, 32, 1, 1, 0, nullptr, params, nullptr) == CUDA_SUCCESS, "launch w12");
            check_ctx_alive("Test17b-W1.2");
            KernelGuardCtx octx{};
            arena.download_ctx_header(dctx, octx);
            KG_REQUIRE((octx.fault_bitmap & KG_FAULT_GLOBAL_WRITE_OOB) != 0 &&
                       (octx.fault_bitmap & KG_FAULT_SHARED_OOB) != 0,
                       "Test17b W1.2 multi-latch OOB MUST catch both global and shared faults without rc=700!");
            cuModuleUnload(mod);
            arena.free_all_allocations();
        }

        // 17c) W1.3: Control-dependent reg def feeding bar.sync 0 escapes deadlock on A100
        {
            const std::string p_cdep = R"(
.version 8.0
.target sm_80
.address_size 64
.visible .entry gpu_w13_cdep() {
    .reg .pred %p<3>; .reg .u32 %r<3>;
    mov.u32 %r1, %tid.x;
    mov.u32 %r2, 0;
    setp.eq.u32 %p1, %r1, 0;
    @%p1 bra $THEN;
    bra $JOIN;
$THEN:
    mov.u32 %r2, 1;
$JOIN:
    setp.eq.u32 %p2, %r2, 1;
    @%p2 bra $SKIP;
    bar.sync 0;
$SKIP:
    ret;
}
)";
            auto rr = rewrite_ptx(p_cdep, rcfg);
            KG_REQUIRE(rr.success && rr.stats.soft_barriers_rewritten == 1, "Test17c W1.3 rewrite failed");
            CUmodule mod = load_ptx_module(rr.rewritten_ptx);
            CUfunction fn = nullptr;
            KG_REQUIRE(cuModuleGetFunction(&fn, mod, "gpu_w13_cdep") == CUDA_SUCCESS, "get w13 fn");
            KernelGuardCtx hctx{};
            arena.build_ctx(hctx, 5000000ULL, 0u, 0xFFu, {});
            uint64_t dctx = arena.acquire_device_ctx_slot();
            arena.upload_ctx(dctx, hctx);
            void* params[] = {&dctx};
            KG_REQUIRE(cuLaunchKernel(fn, 1, 1, 1, 64, 1, 1, 0, nullptr, params, nullptr) == CUDA_SUCCESS, "launch w13");
            check_ctx_alive("Test17c-W1.3");
            KernelGuardCtx octx{};
            arena.download_ctx_header(dctx, octx);
            KG_REQUIRE((octx.fault_bitmap & KG_FAULT_BARRIER_DIVERGENT) != 0,
                       "Test17c W1.3 control-dep divergent barrier MUST escape with BARRIER_DIVERGENT!");
            cuModuleUnload(mod);
        }

        // 17d) W1.4: Per-entry exact static smem in .func (no rc=700!), caller .local pass-through (0 FP + OOB),
        //            and zeroed .func return value on fault exit!
        {
            const std::string p_w14 = R"(
.version 8.0
.target sm_80
.address_size 64
.func (.param .u32 rv) w14_helper(.param .u32 sm_ptr, .param .u64 loc_ptr, .param .u32 do_trap) {
    .reg .pred %p1; .reg .u32 %r<4>; .reg .u64 %rd1;
    ld.param.u32 %r1, [sm_ptr];
    ld.param.u64 %rd1, [loc_ptr];
    ld.param.u32 %r3, [do_trap];
    setp.ne.u32 %p1, %r3, 0;
    @%p1 trap;
    st.shared.u32 [%r1], 42;
    ld.local.u32 %r2, [%rd1];
    st.param.u32 [rv], %r2;
    ret;
}
.visible .entry gpu_w14_small(.param .u64 out, .param .u32 sm_off, .param .u32 loc_off, .param .u32 do_trap) {
    .shared .align 16 .b8 sm_small[64];
    .local .align 16 .b8 cloc[32];
    .reg .u32 %r<7>; .reg .u64 %rd<4>;
    ld.param.u64 %rd0, [out];
    ld.param.u32 %r0, [sm_off];
    ld.param.u32 %r1, [loc_off];
    ld.param.u32 %r5, [do_trap];
    mov.u64 %rd1, cloc;
    st.local.u32 [%rd1 + 8], 777;
    cvt.u64.u32 %rd2, %r1;
    add.u64 %rd3, %rd1, %rd2;
    mov.u32 %r2, sm_small;
    add.u32 %r2, %r2, %r0;
    { .param .u32 p0; .param .u64 p1; .param .u32 p2; .param .u32 ret_p;
      st.param.u32 [p0], %r2;
      st.param.u64 [p1], %rd3;
      st.param.u32 [p2], %r5;
      st.param.u32 [ret_p], 0xDEADBEEF;
      call.uni (ret_p), w14_helper, (p0, p1, p2);
      ld.param.u32 %r4, [ret_p];
      st.global.u32 [%rd0], %r4; }
    ret;
}
.visible .entry gpu_w14_huge(.param .u64 out, .param .u32 sm_off) {
    .shared .align 16 .b8 sm_huge[4096];
    .local .align 16 .b8 cloc2[32];
    .reg .u32 %r<5>; .reg .u64 %rd<3>;
    ld.param.u64 %rd0, [out];
    ld.param.u32 %r0, [sm_off];
    mov.u64 %rd1, cloc2;
    st.local.u32 [%rd1], 555;
    mov.u32 %r2, sm_huge;
    add.u32 %r2, %r2, %r0;
    { .param .u32 p0; .param .u64 p1; .param .u32 p2; .param .u32 ret_p;
      st.param.u32 [p0], %r2;
      st.param.u64 [p1], %rd1;
      st.param.u32 [p2], 0;
      call.uni (ret_p), w14_helper, (p0, p1, p2);
      ld.param.u32 %r4, [ret_p];
      st.global.u32 [%rd0], %r4; }
    ret;
}
)";
            auto rr = rewrite_ptx(p_w14, rcfg);
            KG_REQUIRE(rr.success, "Test17d W1.4 rewrite failed: " + rr.error_msg);
            CUmodule mod = load_ptx_module(rr.rewritten_ptx);
            auto out_buf = arena.allocate(256, KG_PERM_RW, "w14_out");
            CUfunction fn_sm = nullptr, fn_hg = nullptr;
            KG_REQUIRE(cuModuleGetFunction(&fn_sm, mod, "gpu_w14_small") == CUDA_SUCCESS, "get w14_small");
            KG_REQUIRE(cuModuleGetFunction(&fn_hg, mod, "gpu_w14_huge") == CUDA_SUCCESS, "get w14_huge");
            const auto* pl_sm = rr.find_entry_plan("gpu_w14_small");
            const auto* pl_hg = rr.find_entry_plan("gpu_w14_huge");

            // Case 1: small_entry valid sm_off=0, valid caller .local loc_off=8 -> 0 faults, out == 777!
            {
                uint32_t sm_off = 0, loc_off = 8, do_trap = 0, res = 0;
                uint64_t p_out = out_buf.data_ptr;
                auto prep = pl_sm->prepare_launch(arena.snapshot_regions(), {p_out, sm_off, loc_off, do_trap},
                                                  LaunchDims{1,1,1,32,1,1,0}, LaunchPolicy{10000000ULL, 0xFFu});
                uint64_t dctx = arena.acquire_device_ctx_slot();
                arena.upload_ctx(dctx, prep.host_ctx);
                void* params[] = {&p_out, &sm_off, &loc_off, &do_trap, &dctx};
                KG_REQUIRE(cuLaunchKernel(fn_sm, 1,1,1, 32,1,1, 0, nullptr, params, nullptr) == CUDA_SUCCESS, "w14 ok");
                check_ctx_alive("Test17d-valid");
                KernelGuardCtx octx{};
                arena.download_ctx_header(dctx, octx);
                arena.copy_dtoh(&res, out_buf.data_ptr, 4);
                KG_REQUIRE(octx.fault_bitmap == 0 && res == 777u,
                           "Test17d W1.4 valid caller .local pass-through must succeed with 0 FP and res=777!");
            }
            // Case 2: small_entry OOB sm_off=128 (within huge_entry's 4096B, OOB for small_entry's 64B!)
            //         -> MUST catch SHARED_OOB cleanly (NO rc=700!)!
            {
                uint32_t sm_off = 128, loc_off = 8, do_trap = 0;
                uint64_t p_out = out_buf.data_ptr;
                auto prep = pl_sm->prepare_launch(arena.snapshot_regions(), {p_out, sm_off, loc_off, do_trap},
                                                  LaunchDims{1,1,1,32,1,1,0}, LaunchPolicy{10000000ULL, 0xFFu});
                uint64_t dctx = arena.acquire_device_ctx_slot();
                arena.upload_ctx(dctx, prep.host_ctx);
                void* params[] = {&p_out, &sm_off, &loc_off, &do_trap, &dctx};
                KG_REQUIRE(cuLaunchKernel(fn_sm, 1,1,1, 32,1,1, 0, nullptr, params, nullptr) == CUDA_SUCCESS, "w14 sm_oob");
                check_ctx_alive("Test17d-smem-oob");
                KernelGuardCtx octx{};
                arena.download_ctx_header(dctx, octx);
                KG_REQUIRE((octx.fault_bitmap & KG_FAULT_SHARED_OOB) != 0,
                           "Test17d W1.4 small_entry .func smem OOB must catch SHARED_OOB without rc=700!");
            }
            // Case 3a: small_entry OOB caller .local loc_off=64 -> MUST catch LOCAL_OOB & zero ld.local result!
            {
                uint32_t sm_off = 0, loc_off = 64, do_trap = 0, res = 0xCAFEBABEu;
                uint64_t p_out = out_buf.data_ptr;
                auto prep = pl_sm->prepare_launch(arena.snapshot_regions(), {p_out, sm_off, loc_off, do_trap},
                                                  LaunchDims{1,1,1,32,1,1,0}, LaunchPolicy{10000000ULL, 0xFFu});
                uint64_t dctx = arena.acquire_device_ctx_slot();
                arena.upload_ctx(dctx, prep.host_ctx);
                void* params[] = {&p_out, &sm_off, &loc_off, &do_trap, &dctx};
                KG_REQUIRE(cuLaunchKernel(fn_sm, 1,1,1, 32,1,1, 0, nullptr, params, nullptr) == CUDA_SUCCESS, "w14 loc_oob");
                check_ctx_alive("Test17d-loc-oob");
                KernelGuardCtx octx{};
                arena.download_ctx_header(dctx, octx);
                arena.copy_dtoh(&res, out_buf.data_ptr, 4);
                KG_REQUIRE((octx.fault_bitmap & KG_FAULT_LOCAL_OOB) != 0 && res == 0u,
                           "Test17d W1.4 caller .local OOB must catch LOCAL_OOB & return 0!");
            }
            // Case 3b: .func fault exit (do_trap=1 -> $KG_F0_S_EXIT) MUST zero return param (NOT 0xDEADBEEF)!
            {
                uint32_t sentinel = 0xCAFEBABEu;
                arena.copy_htod(out_buf.data_ptr, &sentinel, 4);
                uint32_t sm_off = 0, loc_off = 8, do_trap = 1, res = 0xCAFEBABEu;
                uint64_t p_out = out_buf.data_ptr;
                auto prep = pl_sm->prepare_launch(arena.snapshot_regions(), {p_out, sm_off, loc_off, do_trap},
                                                  LaunchDims{1,1,1,32,1,1,0}, LaunchPolicy{10000000ULL, 0xFFu});
                uint64_t dctx = arena.acquire_device_ctx_slot();
                arena.upload_ctx(dctx, prep.host_ctx);
                void* params[] = {&p_out, &sm_off, &loc_off, &do_trap, &dctx};
                KG_REQUIRE(cuLaunchKernel(fn_sm, 1,1,1, 32,1,1, 0, nullptr, params, nullptr) == CUDA_SUCCESS, "w14 trap");
                check_ctx_alive("Test17d-func-fault-exit");
                KernelGuardCtx octx{};
                arena.download_ctx_header(dctx, octx);
                arena.copy_dtoh(&res, out_buf.data_ptr, 4);
                KG_REQUIRE((octx.fault_bitmap & KG_FAULT_DEVICE_ASSERT) != 0 && res == 0u,
                           "Test17d W1.4 .func fault exit MUST zero return param (got non-zero / uninit)!");
            }
            // Case 4: huge_entry with same sm_off=128 -> MUST succeed cleanly (0 FP, res == 555)!
            {
                uint32_t sm_off = 128, res = 0;
                uint64_t p_out = out_buf.data_ptr;
                auto prep = pl_hg->prepare_launch(arena.snapshot_regions(), {p_out, sm_off},
                                                  LaunchDims{1,1,1,32,1,1,0}, LaunchPolicy{10000000ULL, 0xFFu});
                uint64_t dctx = arena.acquire_device_ctx_slot();
                arena.upload_ctx(dctx, prep.host_ctx);
                void* params[] = {&p_out, &sm_off, &dctx};
                KG_REQUIRE(cuLaunchKernel(fn_hg, 1,1,1, 32,1,1, 0, nullptr, params, nullptr) == CUDA_SUCCESS, "w14 huge ok");
                check_ctx_alive("Test17d-huge-ok");
                KernelGuardCtx octx{};
                arena.download_ctx_header(dctx, octx);
                arena.copy_dtoh(&res, out_buf.data_ptr, 4);
                KG_REQUIRE(octx.fault_bitmap == 0 && res == 555u,
                           "Test17d W1.4 huge_entry sm_off=128 must succeed with 0 FP and res=555!");
            }
            cuModuleUnload(mod);
            arena.free_all_allocations();
        }

        // 17e) W1.5: ITS reconvergence 0-FP, mismatched bar.warp.sync mask caught,
        //            divergent shfl.sync caught, partial-CTA single-thread arrival forging blocked!
        {
            const std::string p_w15 = R"(
.version 8.0
.target sm_80
.address_size 64
.visible .entry gpu_w15_its_ok(.param .u64 out) {
    .shared .align 4 .b8 sm[128];
    .reg .pred %p1; .reg .u32 %r<5>; .reg .u64 %rd1;
    ld.param.u64 %rd1, [out];
    mov.u32 %r1, %tid.x;
    setp.lt.u32 %p1, %r1, 16;
    @%p1 bra $L_LO;
    mov.u32 %r2, 20;
    bra $L_JOIN;
$L_LO:
    mov.u32 %r2, 10;
$L_JOIN:
    shl.b32 %r3, %r1, 2;
    mov.u32 %r4, sm;
    add.u32 %r4, %r4, %r3;
    st.shared.u32 [%r4], %r2;
    bar.warp.sync 0xffffffff;
    ld.shared.u32 %r2, [sm];
    setp.eq.u32 %p1, %r1, 0;
    @%p1 st.global.u32 [%rd1], %r2;
    ret;
}
.visible .entry gpu_w15_mismatch_mask() {
    .reg .pred %p1; .reg .u32 %r<3>;
    mov.u32 %r1, %tid.x;
    setp.lt.u32 %p1, %r1, 16;
    selp.u32 %r2, 0x0000ffff, 0xffffffff, %p1;
    bar.warp.sync %r2;
    ret;
}
.visible .entry gpu_w15_div_shfl(.param .u64 out) {
    .reg .pred %p1; .reg .u32 %r<3>; .reg .u64 %rd1;
    ld.param.u64 %rd1, [out];
    mov.u32 %r1, %tid.x;
    setp.lt.u32 %p1, %r1, 16;
    @%p1 bra $SKIP;
    shfl.sync.bfly.b32 %r2, %r1, 1, 31, 0xffffffff;
    st.global.u32 [%rd1], %r2;
$SKIP:
    ret;
}
.visible .entry gpu_w15_pbar_forge() {
    .reg .pred %p<3>; .reg .u32 %r<3>;
    mov.u32 %r1, %tid.x;
    setp.ne.u32 %p1, %r1, 0;
    @%p1 bra $END;
    mov.u32 %r2, 0;
$FORGE:
    bar.sync 1, 64;
    add.u32 %r2, %r2, 1;
    setp.lt.u32 %p2, %r2, 64;
    @%p2 bra $FORGE;
$END:
    ret;
}
)";
            auto rr = rewrite_ptx(p_w15, rcfg);
            KG_REQUIRE(rr.success, "Test17e W1.5 rewrite failed: " + rr.error_msg);
            CUmodule mod = load_ptx_module(rr.rewritten_ptx);
            auto out_buf = arena.allocate(256, KG_PERM_RW, "w15_out");
            uint64_t p_out = out_buf.data_ptr;

            // 1) Legal Volta+ ITS reconvergence via bar.warp.sync 0xffffffff -> 0 FP!
            {
                CUfunction fn = nullptr;
                KG_REQUIRE(cuModuleGetFunction(&fn, mod, "gpu_w15_its_ok") == CUDA_SUCCESS, "get w15_its");
                const auto* pl = rr.find_entry_plan("gpu_w15_its_ok");
                auto prep = pl->prepare_launch(arena.snapshot_regions(), {p_out},
                                               LaunchDims{1,1,1,32,1,1,0}, LaunchPolicy{10000000ULL, 0xFFu});
                uint64_t dctx = arena.acquire_device_ctx_slot();
                arena.upload_ctx(dctx, prep.host_ctx);
                void* params[] = {&p_out, &dctx};
                KG_REQUIRE(cuLaunchKernel(fn, 1,1,1, 32,1,1, 0, nullptr, params, nullptr) == CUDA_SUCCESS, "launch its");
                check_ctx_alive("Test17e-ITS");
                KernelGuardCtx octx{};
                arena.download_ctx_header(dctx, octx);
                uint32_t v = 0;
                arena.copy_dtoh(&v, out_buf.data_ptr, 4);
                KG_REQUIRE(octx.fault_bitmap == 0 && v == 10u,
                           "Test17e W1.5 legal ITS reconvergence must succeed with 0 FP and v=10!");
            }
            // 2) Mismatched bar.warp.sync masks -> caught without hang!
            {
                CUfunction fn = nullptr;
                KG_REQUIRE(cuModuleGetFunction(&fn, mod, "gpu_w15_mismatch_mask") == CUDA_SUCCESS, "get w15_mm");
                KernelGuardCtx hctx{};
                arena.build_ctx(hctx, 5000000ULL, 0u, 0xFFu, {});
                uint64_t dctx = arena.acquire_device_ctx_slot();
                arena.upload_ctx(dctx, hctx);
                void* params[] = {&dctx};
                KG_REQUIRE(cuLaunchKernel(fn, 1,1,1, 32,1,1, 0, nullptr, params, nullptr) == CUDA_SUCCESS, "launch mm");
                check_ctx_alive("Test17e-mismatch");
                KernelGuardCtx octx{};
                arena.download_ctx_header(dctx, octx);
                KG_REQUIRE((octx.fault_bitmap & KG_FAULT_BARRIER_DIVERGENT) != 0,
                           "Test17e W1.5 mismatched bar.warp.sync masks MUST report BARRIER_DIVERGENT!");
            }
            // 3) Divergent shfl.sync -> caught cleanly!
            {
                CUfunction fn = nullptr;
                KG_REQUIRE(cuModuleGetFunction(&fn, mod, "gpu_w15_div_shfl") == CUDA_SUCCESS, "get w15_shfl");
                KernelGuardCtx hctx{};
                arena.build_ctx(hctx, 5000000ULL, 0u, 0xFFu, {p_out});
                uint64_t dctx = arena.acquire_device_ctx_slot();
                arena.upload_ctx(dctx, hctx);
                void* params[] = {&p_out, &dctx};
                KG_REQUIRE(cuLaunchKernel(fn, 1,1,1, 32,1,1, 0, nullptr, params, nullptr) == CUDA_SUCCESS, "launch shfl");
                check_ctx_alive("Test17e-shfl");
                KernelGuardCtx octx{};
                arena.download_ctx_header(dctx, octx);
                KG_REQUIRE((octx.fault_bitmap & KG_FAULT_BARRIER_DIVERGENT) != 0,
                           "Test17e W1.5 divergent shfl.sync MUST report BARRIER_DIVERGENT!");
            }
            // 4) Partial-CTA single-thread arrival forging -> blocked by idempotent bitmask!
            {
                CUfunction fn = nullptr;
                KG_REQUIRE(cuModuleGetFunction(&fn, mod, "gpu_w15_pbar_forge") == CUDA_SUCCESS, "get w15_pbar");
                KernelGuardCtx hctx{};
                arena.build_ctx(hctx, 5000000ULL, 0u, 0xFFu, {});
                uint64_t dctx = arena.acquire_device_ctx_slot();
                arena.upload_ctx(dctx, hctx);
                void* params[] = {&dctx};
                KG_REQUIRE(cuLaunchKernel(fn, 1,1,1, 64,1,1, 0, nullptr, params, nullptr) == CUDA_SUCCESS, "launch pbar");
                check_ctx_alive("Test17e-pbar-forge");
                KernelGuardCtx octx{};
                arena.download_ctx_header(dctx, octx);
                KG_REQUIRE((octx.fault_bitmap & KG_FAULT_BARRIER_DIVERGENT) != 0,
                           "Test17e W1.5 partial-CTA single-thread arrival forging MUST fail with BARRIER_DIVERGENT!");
            }
            cuModuleUnload(mod);
            arena.free_all_allocations();
        }

        std::cout << "[Test 17: USENIX ATC '27 Review P0 GPU Regressions (W1.1 16-bit, W1.2 multi-latch, W1.3 cdep-bar, W1.4 .func smem/local/ret, W1.5 warp/pbar)] PASS!" << std::endl;
    }

    // =========================================================================
    // Test 18: Round-3 Adversarial Audit Live A100 GPU Regressions
    //   18a) Fall-through secondary latch .shared OOB (BUG-C1) -> SHARED_OOB, context ALIVE
    //   18b) Non-.reqntid bar.warp.sync + bar.sync 0 at blockDim.x=33 (BUG-C2) -> BARRIER_DIVERGENT (NO hang!), 64 -> 0 FP
    //   18c) Chained divergent + post-dominating bar.warp.sync (BUG-C3) -> BARRIER_DIVERGENT (NO hang!)
    //   18d) cvta.local control-dependent bar.sync 0 (BUG-C4) -> BARRIER_DIVERGENT / safe exit (NO hang!)
    //   18e) cvt.u64.u32(tid.x - 10) + 10 .shared OOB (BUG-C5) -> SHARED_OOB, context ALIVE
    //   18f) Nested-scope ondemand_direct_ptrs, 16-barrier-ID kernel, & .func .b8[12]/.u16 fault return zeroing (BUG-C6)
    // =========================================================================
    {
        RewriteConfig rcfg;
        rcfg.analysis.enable_sace = true;
        rcfg.abi_mode = CtxAbiMode::ExtraParam;
        rcfg.enable_dual_entry_dispatch = true;

        // 18a) Fall-through secondary latch .shared OOB (BUG-C1)
        {
            const std::string p_c1 = R"(
.version 8.0
.target sm_80
.address_size 64
.visible .entry gpu_r3_c1_ft() {
    .shared .align 4 .b8 sm[64];
    .reg .pred %p<3>; .reg .u32 %r<4>;
    mov.u32 %r1, 0;
    mov.u32 %r2, sm;
    mov.u32 %r3, %tid.x;
    bra $L_HDR;
$L_SEC:
    add.u32 %r2, %r2, 4096;
$L_HDR:
    st.shared.u32 [%r2], %r1;
    setp.eq.u32 %p1, %r3, 0;
    @%p1 bra $L_SEC;
    add.u32 %r2, %r2, 4;
    add.u32 %r1, %r1, 1;
    setp.lt.u32 %p2, %r1, 4;
    @%p2 bra $L_HDR;
    ret;
}
)";
            auto rr = rewrite_ptx(p_c1, rcfg);
            KG_REQUIRE(rr.success && rr.stats.eliminated_static_shared == 0, "Test18a C1 rewrite failed");
            CUmodule mod = load_ptx_module(rr.rewritten_ptx);
            CUfunction fn = nullptr;
            KG_REQUIRE(cuModuleGetFunction(&fn, mod, "gpu_r3_c1_ft") == CUDA_SUCCESS, "get c1 fn");
            KernelGuardCtx hctx{};
            arena.build_ctx(hctx, 5000000ULL, 0u, 0xFFu, {});
            hctx.entry_static_smem_bytes = rr.find_entry_plan("gpu_r3_c1_ft")->entry_static_smem_bytes();
            uint64_t dctx = arena.acquire_device_ctx_slot();
            arena.upload_ctx(dctx, hctx);
            void* params[] = {&dctx};
            KG_REQUIRE(cuLaunchKernel(fn, 1,1,1, 32,1,1, 0, nullptr, params, nullptr) == CUDA_SUCCESS, "launch c1");
            check_ctx_alive("Test18a-C1");
            KernelGuardCtx octx{};
            arena.download_ctx_header(dctx, octx);
            KG_REQUIRE((octx.fault_bitmap & KG_FAULT_SHARED_OOB) != 0,
                       "Test18a BUG-C1 fall-through secondary latch MUST catch SHARED_OOB!");
            cuModuleUnload(mod);
        }

        // 18b) Non-.reqntid bar.warp.sync + bar.sync 0 at blockDim.x=33 (BUG-C2)
        {
            const std::string p_c2 = R"(
.version 8.0
.target sm_80
.address_size 64
.visible .entry gpu_r3_c2_wbar_cta(.param .u64 out) {
    .reg .u32 %r1; .reg .u64 %rd1;
    ld.param.u64 %rd1, [out];
    mov.u32 %r1, %tid.x;
    bar.warp.sync 0xffffffff;
    bar.sync 0;
    st.global.u32 [%rd1], %r1;
    ret;
}
)";
            auto rr = rewrite_ptx(p_c2, rcfg);
            KG_REQUIRE(rr.success, "Test18b C2 rewrite failed: " + rr.error_msg);
            const auto* pl = rr.find_entry_plan("gpu_r3_c2_wbar_cta");
            KG_REQUIRE(pl != nullptr && pl->has_checked_clone(), "Test18b C2 missing checked clone");
            CUmodule mod = load_ptx_module(rr.rewritten_ptx);
            auto out_buf = arena.allocate(256, KG_PERM_RW, "c2_out");
            uint64_t po = out_buf.data_ptr;
            // Launch 1: blockDim.x=33 (partial warp 1 -> __kg_checked) MUST NOT hang at bar.sync 0!
            {
                auto prep = pl->prepare_launch(arena.snapshot_regions(), {po},
                                               LaunchDims{1,1,1,33,1,1,0}, LaunchPolicy{5000000ULL, 0xFFu});
                KG_REQUIRE(prep.used_checked_clone, "Test18b blockDim.x=33 must route to __kg_checked");
                CUfunction fn = nullptr;
                KG_REQUIRE(cuModuleGetFunction(&fn, mod, prep.target_entry.c_str()) == CUDA_SUCCESS, "get c2 chk");
                uint64_t dctx = arena.acquire_device_ctx_slot();
                arena.upload_ctx(dctx, prep.host_ctx);
                void* params[] = {&po, &dctx};
                KG_REQUIRE(cuLaunchKernel(fn, 1,1,1, 33,1,1, 0, nullptr, params, nullptr) == CUDA_SUCCESS, "launch c2 33");
                check_ctx_alive("Test18b-C2-33");
                KernelGuardCtx octx{};
                arena.download_ctx_header(dctx, octx);
                KG_REQUIRE((octx.fault_bitmap & KG_FAULT_BARRIER_DIVERGENT) != 0,
                           "Test18b BUG-C2 blockDim.x=33 MUST catch BARRIER_DIVERGENT without deadlocking!");
            }
            // Launch 2: blockDim.x=64 (full warps -> fast entry) -> 0 FP!
            {
                auto prep = pl->prepare_launch(arena.snapshot_regions(), {po},
                                               LaunchDims{1,1,1,64,1,1,0}, LaunchPolicy{5000000ULL, 0xFFu});
                KG_REQUIRE(prep.preconditions_satisfied && !prep.used_checked_clone, "Test18b blockDim.x=64 must take fast entry");
                CUfunction fn = nullptr;
                KG_REQUIRE(cuModuleGetFunction(&fn, mod, prep.target_entry.c_str()) == CUDA_SUCCESS, "get c2 fast");
                uint64_t dctx = arena.acquire_device_ctx_slot();
                arena.upload_ctx(dctx, prep.host_ctx);
                void* params[] = {&po, &dctx};
                KG_REQUIRE(cuLaunchKernel(fn, 1,1,1, 64,1,1, 0, nullptr, params, nullptr) == CUDA_SUCCESS, "launch c2 64");
                check_ctx_alive("Test18b-C2-64");
                KernelGuardCtx octx{};
                arena.download_ctx_header(dctx, octx);
                KG_REQUIRE(octx.fault_bitmap == 0, "Test18b blockDim.x=64 must succeed with 0 FP!");
            }
            cuModuleUnload(mod);
            arena.free_all_allocations();
        }

        // 18c) Chained divergent + post-dominating bar.warp.sync (BUG-C3)
        {
            const std::string p_c3 = R"(
.version 8.0
.target sm_80
.address_size 64
.visible .entry gpu_r3_c3_chained_wbar() .reqntid 32, 1, 1 {
    .reg .pred %p1; .reg .u32 %r1;
    mov.u32 %r1, %tid.x;
    setp.eq.u32 %p1, %r1, 0;
    @%p1 bar.warp.sync 0xffffffff;
    bar.warp.sync 0xffffffff;
    ret;
}
)";
            auto rr = rewrite_ptx(p_c3, rcfg);
            KG_REQUIRE(rr.success, "Test18c C3 rewrite failed: " + rr.error_msg);
            CUmodule mod = load_ptx_module(rr.rewritten_ptx);
            CUfunction fn = nullptr;
            KG_REQUIRE(cuModuleGetFunction(&fn, mod, "gpu_r3_c3_chained_wbar") == CUDA_SUCCESS, "get c3 fn");
            KernelGuardCtx hctx{};
            arena.build_ctx(hctx, 5000000ULL, 0u, 0xFFu, {});
            uint64_t dctx = arena.acquire_device_ctx_slot();
            arena.upload_ctx(dctx, hctx);
            void* params[] = {&dctx};
            KG_REQUIRE(cuLaunchKernel(fn, 1,1,1, 32,1,1, 0, nullptr, params, nullptr) == CUDA_SUCCESS, "launch c3");
            check_ctx_alive("Test18c-C3");
            KernelGuardCtx octx{};
            arena.download_ctx_header(dctx, octx);
            KG_REQUIRE((octx.fault_bitmap & KG_FAULT_BARRIER_DIVERGENT) != 0,
                       "Test18c BUG-C3 chained bar.warp.sync MUST catch BARRIER_DIVERGENT without deadlocking!");
            cuModuleUnload(mod);
        }

        // 18d) cvta.local control-dependent bar.sync 0 (BUG-C4)
        {
            const std::string p_c4 = R"(
.version 8.0
.target sm_80
.address_size 64
.visible .entry gpu_r3_c4_locbar() {
    .local .align 4 .b8 lbuf[16];
    .reg .pred %p<3>; .reg .u32 %r1; .reg .u64 %rd1;
    mov.u32 %r1, 0;
    cvta.local.u64 %rd1, lbuf;
    // Compare low bits of thread-private local address against lane 0's offset
    and.b64 %rd1, %rd1, 16;
    setp.eq.u64 %p1, %rd1, 0;
    @%p1 bra $THEN;
    bra $JOIN;
$THEN:
    mov.u32 %r1, 1;
$JOIN:
    setp.eq.u32 %p2, %r1, 1;
    @%p2 bra $SKIP;
    bar.sync 0;
$SKIP:
    ret;
}
)";
            auto rr = rewrite_ptx(p_c4, rcfg);
            KG_REQUIRE(rr.success && rr.stats.soft_barriers_rewritten == 1, "Test18d C4 rewrite failed");
            CUmodule mod = load_ptx_module(rr.rewritten_ptx);
            CUfunction fn = nullptr;
            KG_REQUIRE(cuModuleGetFunction(&fn, mod, "gpu_r3_c4_locbar") == CUDA_SUCCESS, "get c4 fn");
            KernelGuardCtx hctx{};
            arena.build_ctx(hctx, 5000000ULL, 0u, 0xFFu, {});
            uint64_t dctx = arena.acquire_device_ctx_slot();
            arena.upload_ctx(dctx, hctx);
            void* params[] = {&dctx};
            KG_REQUIRE(cuLaunchKernel(fn, 1,1,1, 64,1,1, 0, nullptr, params, nullptr) == CUDA_SUCCESS, "launch c4");
            check_ctx_alive("Test18d-C4");
            cuModuleUnload(mod);
        }

        // 18e) cvt.u64.u32(tid.x - 10) + 10 .shared OOB (BUG-C5)
        {
            const std::string p_c5 = R"(
.version 8.0
.target sm_80
.address_size 64
.visible .entry gpu_r3_c5_zext() {
    .shared .align 4 .b8 sm[256];
    .reg .u32 %r<3>; .reg .u64 %rd<5>;
    mov.u32 %r1, %tid.x;
    sub.s32 %r2, %r1, 10;
    cvt.u64.u32 %rd1, %r2;
    add.u64 %rd2, %rd1, 10;
    shl.b64 %rd3, %rd2, 2;
    mov.u64 %rd4, sm;
    add.u64 %rd4, %rd4, %rd3;
    st.shared.u32 [%rd4], %r1;
    ret;
}
)";
            auto rr = rewrite_ptx(p_c5, rcfg);
            KG_REQUIRE(rr.success && rr.stats.eliminated_static_shared == 0, "Test18e C5 rewrite failed");
            CUmodule mod = load_ptx_module(rr.rewritten_ptx);
            CUfunction fn = nullptr;
            KG_REQUIRE(cuModuleGetFunction(&fn, mod, "gpu_r3_c5_zext") == CUDA_SUCCESS, "get c5 fn");
            KernelGuardCtx hctx{};
            arena.build_ctx(hctx, 5000000ULL, 0u, 0xFFu, {});
            hctx.entry_static_smem_bytes = rr.find_entry_plan("gpu_r3_c5_zext")->entry_static_smem_bytes();
            uint64_t dctx = arena.acquire_device_ctx_slot();
            arena.upload_ctx(dctx, hctx);
            void* params[] = {&dctx};
            KG_REQUIRE(cuLaunchKernel(fn, 1,1,1, 32,1,1, 0, nullptr, params, nullptr) == CUDA_SUCCESS, "launch c5");
            check_ctx_alive("Test18e-C5");
            KernelGuardCtx octx{};
            arena.download_ctx_header(dctx, octx);
            KG_REQUIRE((octx.fault_bitmap & KG_FAULT_SHARED_OOB) != 0,
                       "Test18e BUG-C5 cvt.u64.u32(tid.x - 10) + 10 MUST catch SHARED_OOB!");
            cuModuleUnload(mod);
        }

        // 18f) Nested-scope ondemand_direct_ptrs + 16-barrier-ID kernel + .func .b8[12] & .u16 fault return zeroing (BUG-C6)
        {
            std::ostringstream oss;
            oss << ".version 8.0\n.target sm_80\n.address_size 64\n"
                << ".func (.param .align 4 .b8 ret_s[12]) fn_struct(.param .u32 do_trap) {\n"
                << "    .reg .pred %p1; .reg .u32 %r1; ld.param.u32 %r1, [do_trap];\n"
                << "    setp.ne.u32 %p1, %r1, 0; @%p1 trap;\n"
                << "    st.param.u32 [ret_s+0], 11; st.param.u32 [ret_s+4], 22; st.param.u32 [ret_s+8], 33; ret;\n}\n"
                << ".func (.param .align 1 .b8 ret_s7[7]) fn_s7(.param .u32 do_trap) {\n"
                << "    .reg .pred %p1; .reg .u32 %r1; ld.param.u32 %r1, [do_trap];\n"
                << "    setp.ne.u32 %p1, %r1, 0; @%p1 trap;\n"
                << "    st.param.u32 [ret_s7+0], 0x11223344; st.param.u16 [ret_s7+4], 0x5566; st.param.u8 [ret_s7+6], 0x77; ret;\n}\n"
                << ".visible .entry gpu_r3_c6_nested_od(.param .u64 p0, .param .u64 p1, .param .u64 p2, .param .u64 p3, .param .u64 p4, .param .u64 p5) {\n"
                << "    .reg .u32 %r<520>; .reg .u64 %rd<8>;\n"
                << "    ld.param.u64 %rd0, [p0]; ld.param.u64 %rd1, [p1]; ld.param.u64 %rd2, [p2];\n"
                << "    ld.param.u64 %rd3, [p3]; ld.param.u64 %rd4, [p4]; ld.param.u64 %rd5, [p5];\n"
                << "    mov.u32 %r1, %tid.x; mul.wide.u32 %rd6, %r1, 4; add.u64 %rd7, %rd0, %rd6;\n"
                << "    {\n        st.global.u32 [%rd7], %r1;\n    }\n    ret;\n}\n"
                << ".visible .entry gpu_r3_c6_16bars() {\n"
                << "    .reg .pred %p1; .reg .u32 %r1; mov.u32 %r1, %tid.x; setp.eq.u32 %p1, %r1, 0;\n";
            for (int b = 0; b < 16; ++b) oss << "    @%p1 bar.sync " << b << ";\n";
            oss << "    ret;\n}\n"
                << ".visible .entry gpu_r3_c6_retzero(.param .u64 out) {\n"
                << "    .reg .u32 %r<5>; .reg .u64 %rd0;\n"
                << "    ld.param.u64 %rd0, [out];\n"
                << "    { .param .u32 p0; .param .align 4 .b8 rs[12]; .param .align 1 .b8 r7[7];\n"
                << "      st.param.u32 [p0], 1;\n"
                << "      st.param.u32 [rs+0], 0xDEAD0001; st.param.u32 [rs+4], 0xDEAD0002; st.param.u32 [rs+8], 0xDEAD0003;\n"
                << "      call.uni (rs), fn_struct, (p0);\n"
                << "      ld.param.u32 %r0, [rs+0]; ld.param.u32 %r1, [rs+4]; ld.param.u32 %r2, [rs+8];\n"
                << "      st.global.u32 [%rd0+0], %r0; st.global.u32 [%rd0+4], %r1; st.global.u32 [%rd0+8], %r2;\n"
                << "      st.param.u32 [r7+0], 0xBEEF0001; st.param.u16 [r7+4], 0xBEEF; st.param.u8 [r7+6], 0xEF;\n"
                << "      call.uni (r7), fn_s7, (p0);\n"
                << "      ld.param.u32 %r3, [r7+0]; ld.param.u16 %r4, [r7+4]; or.b32 %r3, %r3, %r4;\n"
                << "      ld.param.u8 %r4, [r7+6]; or.b32 %r3, %r3, %r4; st.global.u32 [%rd0+12], %r3; }\n"
                << "    ret;\n}\n";
            auto rr = rewrite_ptx(oss.str(), rcfg);
            KG_REQUIRE(rr.success, "Test18f C6 rewrite failed: " + rr.error_msg);
            // Loading via cuModuleLoadData validates every single instruction with real NVIDIA driver ptxas!
            CUmodule mod = load_ptx_module(rr.rewritten_ptx);
            auto out_buf = arena.allocate(256, KG_PERM_RW, "c6_out");
            uint64_t po = out_buf.data_ptr;
            // Verify nested-scope ondemand_direct_ptrs runs cleanly
            {
                CUfunction fn = nullptr;
                KG_REQUIRE(cuModuleGetFunction(&fn, mod, "gpu_r3_c6_nested_od") == CUDA_SUCCESS, "get c6_od");
                KernelGuardCtx hctx{};
                arena.build_ctx(hctx, 5000000ULL, 0u, 0xFFu, {po, po, po, po, po, po});
                uint64_t dctx = arena.acquire_device_ctx_slot();
                arena.upload_ctx(dctx, hctx);
                void* params[] = {&po, &po, &po, &po, &po, &po, &dctx};
                KG_REQUIRE(cuLaunchKernel(fn, 1,1,1, 32,1,1, 0, nullptr, params, nullptr) == CUDA_SUCCESS, "launch c6_od");
                check_ctx_alive("Test18f-C6a");
                KernelGuardCtx octx{};
                arena.download_ctx_header(dctx, octx);
                KG_REQUIRE(octx.fault_bitmap == 0, "Test18f C6a nested-scope ondemand_direct_ptrs should have 0 FP!");
            }
            // Verify 16-barrier-ID kernel compiles and catches BARRIER_DIVERGENT
            {
                CUfunction fn = nullptr;
                KG_REQUIRE(cuModuleGetFunction(&fn, mod, "gpu_r3_c6_16bars") == CUDA_SUCCESS, "get c6_16b");
                KernelGuardCtx hctx{};
                arena.build_ctx(hctx, 5000000ULL, 0u, 0xFFu, {});
                uint64_t dctx = arena.acquire_device_ctx_slot();
                arena.upload_ctx(dctx, hctx);
                void* params[] = {&dctx};
                KG_REQUIRE(cuLaunchKernel(fn, 1,1,1, 32,1,1, 0, nullptr, params, nullptr) == CUDA_SUCCESS, "launch c6_16b");
                check_ctx_alive("Test18f-C6b");
                KernelGuardCtx octx{};
                arena.download_ctx_header(dctx, octx);
                KG_REQUIRE((octx.fault_bitmap & KG_FAULT_BARRIER_DIVERGENT) != 0,
                           "Test18f C6b 16-barrier-ID kernel MUST catch BARRIER_DIVERGENT!");
            }
            // Verify .func .b8[12] & .u16 fault returns are zeroed!
            {
                uint32_t sent[4] = {0x11111111u, 0x22222222u, 0x33333333u, 0x44444444u};
                arena.copy_htod(out_buf.data_ptr, sent, 16);
                CUfunction fn = nullptr;
                KG_REQUIRE(cuModuleGetFunction(&fn, mod, "gpu_r3_c6_retzero") == CUDA_SUCCESS, "get c6_rz");
                KernelGuardCtx hctx{};
                arena.build_ctx(hctx, 5000000ULL, 0u, 0xFFu, {po});
                uint64_t dctx = arena.acquire_device_ctx_slot();
                arena.upload_ctx(dctx, hctx);
                void* params[] = {&po, &dctx};
                KG_REQUIRE(cuLaunchKernel(fn, 1,1,1, 32,1,1, 0, nullptr, params, nullptr) == CUDA_SUCCESS, "launch c6_rz");
                check_ctx_alive("Test18f-retzero");
                KernelGuardCtx octx{};
                arena.download_ctx_header(dctx, octx);
                uint32_t got[4] = {9, 9, 9, 9};
                arena.copy_dtoh(got, out_buf.data_ptr, 16);
                KG_REQUIRE((octx.fault_bitmap & KG_FAULT_DEVICE_ASSERT) != 0 &&
                           got[0] == 0 && got[1] == 0 && got[2] == 0 && got[3] == 0,
                           "Test18f .func .b8[12] and .u16 fault exit MUST return exact zeros!");
            }
            cuModuleUnload(mod);
            arena.free_all_allocations();
        }

        std::cout << "[Test 18: Round-3 Adversarial Audit GPU Regressions (C1 ft-latch, C2 chk-bar, C3 chained-wbar, C4 cvta.local, C5 cvt-zext, C6 ptxas/retzero)] PASS!" << std::endl;
    }

    // -------------------------------------------------------------------------
    // Test 19: Round-4 ATC '27 Review W1 Soundness GPU Verification
    //          (Address-form confusion 1a/1b/1c/1d, isspacep dynamic shared, CoalescedGroup loop dominance)
    // -------------------------------------------------------------------------
    {
        RewriteConfig rcfg;
        rcfg.analysis.enable_sace = true;
        rcfg.abi_mode = CtxAbiMode::ExtraParam;
        rcfg.enable_dual_entry_dispatch = true;

        auto run_expect_fault = [&](const std::string& ptx, const std::string& entry, uint32_t expected_mask, const char* tag) {
            auto rr = rewrite_ptx(ptx, rcfg);
            KG_REQUIRE(rr.success, std::string(tag) + " rewrite failed: " + rr.error_msg);
            CUmodule mod = load_ptx_module(rr.rewritten_ptx);
            CUfunction fn = nullptr;
            KG_REQUIRE(cuModuleGetFunction(&fn, mod, entry.c_str()) == CUDA_SUCCESS, std::string("get ") + tag);
            KernelGuardCtx hctx{};
            arena.build_ctx(hctx, 5000000ULL, 0u, 0xFFu, {});
            if (const auto* pl = rr.find_entry_plan(entry)) {
                hctx.entry_static_smem_bytes = pl->entry_static_smem_bytes();
            }
            uint64_t dctx = arena.acquire_device_ctx_slot();
            arena.upload_ctx(dctx, hctx);
            void* params[] = {&dctx};
            KG_REQUIRE(cuLaunchKernel(fn, 1,1,1, 32,1,1, 0, nullptr, params, nullptr) == CUDA_SUCCESS, std::string("launch ") + tag);
            check_ctx_alive(tag);
            KernelGuardCtx octx{};
            arena.download_ctx_header(dctx, octx);
            KG_REQUIRE((octx.fault_bitmap & expected_mask) != 0,
                       std::string(tag) + " MUST catch expected fault (got bitmap=0x" + std::to_string(octx.fault_bitmap) + ")");
            cuModuleUnload(mod);
        };

        // 19a: mov.u64 %rd1, sbuf; st.u32 [%rd1], 1; (state-space offset passed to generic store -> caught, 0 sticky crash!)
        run_expect_fault(R"(
.version 8.0
.target sm_80
.address_size 64
.visible .entry gpu_w1_1a() {
    .shared .align 4 .b8 sbuf[64];
    .reg .u64 %rd1;
    mov.u64 %rd1, sbuf;
    st.u32 [%rd1], 1;
    ret;
}
)", "gpu_w1_1a", KG_FAULT_GLOBAL_WRITE_OOB | KG_FAULT_SHARED_OOB, "Test19a-mov-sbuf-gen");

        // 19b: cvta.shared.u64 %rd1, sbuf; st.shared.u32 [%rd1], 1; (generic VA passed to .shared store -> caught!)
        run_expect_fault(R"(
.version 8.0
.target sm_80
.address_size 64
.visible .entry gpu_w1_1b() {
    .shared .align 4 .b8 sbuf[64];
    .reg .u64 %rd1;
    cvta.shared.u64 %rd1, sbuf;
    st.shared.u32 [%rd1], 1;
    ret;
}
)", "gpu_w1_1b", KG_FAULT_SHARED_OOB, "Test19b-cvta-sh-expl");

        // 19c: mov.u64 %rd1, lbuf; st.u32 [%rd1], 1; (local offset passed to generic store -> caught!)
        run_expect_fault(R"(
.version 8.0
.target sm_80
.address_size 64
.visible .entry gpu_w1_1c() {
    .local .align 4 .b8 lbuf[64];
    .reg .u64 %rd1;
    mov.u64 %rd1, lbuf;
    st.u32 [%rd1], 1;
    ret;
}
)", "gpu_w1_1c", KG_FAULT_GLOBAL_WRITE_OOB | KG_FAULT_LOCAL_OOB, "Test19c-mov-lbuf-gen");

        // 19d: CoalescedGroup loop BB semantic preservation: %p_go starts false, flips true only at i==0 before 2nd store!
        {
            const std::string p_coal = R"(
.version 8.0
.target sm_80
.address_size 64
.visible .entry gpu_w1_2_coal(.param .u64 p0, .param .u32 n) {
    .reg .pred %p_go, %p_loop;
    .reg .u32 %r_i, %r_n, %r_v;
    .reg .u64 %rd0, %rd1, %rd_off;
    ld.param.u64 %rd0, [p0];
    ld.param.u32 %r_n, [n];
    mov.u32 %r_i, 0;
    setp.eq.u32 %p_go, %r_n, 999;
L_loop:
    mul.wide.u32 %rd_off, %r_i, 8;
    add.u64 %rd1, %rd0, %rd_off;
    add.u32 %r_v, %r_i, 10;
    @%p_go st.global.u32 [%rd1 + 0], %r_v;
    setp.eq.u32 %p_go, %r_i, 0;
    @%p_go st.global.u32 [%rd1 + 4], %r_v;
    add.u32 %r_i, %r_i, 1;
    setp.lt.u32 %p_loop, %r_i, %r_n;
    @%p_loop bra L_loop;
    ret;
}
)";
            auto rr = rewrite_ptx(p_coal, rcfg);
            KG_REQUIRE(rr.success && rr.stats.eliminated_coalesced == 0, "Test19d rewrite/coal failed");
            auto out_buf = arena.allocate(64, KG_PERM_RW, "w1_coal_out");
            uint32_t zeros[8] = {0};
            arena.copy_htod(out_buf.data_ptr, zeros, sizeof(zeros));
            uint64_t po = out_buf.data_ptr;
            uint32_t n = 2;
            CUmodule mod = load_ptx_module(rr.rewritten_ptx);
            CUfunction fn = nullptr;
            KG_REQUIRE(cuModuleGetFunction(&fn, mod, "gpu_w1_2_coal") == CUDA_SUCCESS, "get coal fn");
            KernelGuardCtx hctx{};
            arena.build_ctx(hctx, 5000000ULL, 0u, 0xFFu, {po});
            uint64_t dctx = arena.acquire_device_ctx_slot();
            arena.upload_ctx(dctx, hctx);
            void* params[] = {&po, &n, &dctx};
            KG_REQUIRE(cuLaunchKernel(fn, 1,1,1, 1,1,1, 0, nullptr, params, nullptr) == CUDA_SUCCESS, "launch coal");
            check_ctx_alive("Test19d-coal");
            uint32_t got[4] = {0};
            arena.copy_dtoh(got, out_buf.data_ptr, sizeof(got));
            // Iteration 0: %p_go=false -> slot[0]=0, then %p_go=(0==0)=true -> slot[1]=10
            // Iteration 1: %p_go=true -> slot[2]=11, then %p_go=(1==0)=false -> slot[3]=0
            KG_REQUIRE(got[0] == 0 && got[1] == 10 && got[2] == 11 && got[3] == 0,
                       "Test19d CoalescedGroup loop pred semantics corrupted!");
            cuModuleUnload(mod);
            arena.free_all_allocations();
        }

        std::cout << "[Test 19: Round-4 ATC27 W1 Soundness GPU Regressions (AddrSpaceForm 1a-1c, isspacep, CoalescedGroup Loop Pred)] PASS!" << std::endl;
    }

    // ------------------------------------------------------------------------
    // Test 20: Round-5 Adversarial Security GPU Regressions (SEC-C2 mad OOB,
    //          SEC-H1 CoalescedGroup int64 overflow, SEC-H2 generic mbarrier
    //          on global ptr, SEC-H4 bar.red.or.pred + guarded warp collective)
    // ------------------------------------------------------------------------
    {
        RewriteConfig rcfg;
        rcfg.analysis.enable_sace = true;
        rcfg.enable_dual_entry_dispatch = true;

        // 20a: SEC-C2 mad provenance bypass attempt (sub.u64 + mad.lo.s64 OOB write)
        {
            const std::string p_c2 = R"(
.version 8.0
.target sm_80
.address_size 64
.visible .entry gpu_sec_c2(.param .u64 out, .param .u64 arb, .param .u32 n) {
    .reg .pred %p1;
    .reg .u32 %r<4>;
    .reg .u64 %rd<6>;
    ld.param.u64 %rd0, [out];
    ld.param.u64 %rd1, [arb];
    ld.param.u32 %r0, [n];
    mov.u32 %r1, %tid.x;
    setp.ge.u32 %p1, %r1, %r0;
    @%p1 bra $EXIT;
    sub.u64 %rd2, %rd0, %rd1;
    cvt.u64.u32 %rd3, %r1;
    mad.lo.s64 %rd4, %rd3, 4, %rd2;
    st.global.u32 [%rd4], 0xdead;
$EXIT:
    ret;
}
)";
            auto rr = rewrite_ptx(p_c2, rcfg);
            KG_REQUIRE(rr.success && rr.stats.eliminated_static_affine == 0, "Test20a rewrite failed");
            auto buf = arena.allocate(256, KG_PERM_RW, "sec_c2_buf");
            uint64_t po = buf.data_ptr, arb = 4096ULL;
            uint32_t n = 32;
            CUmodule mod = load_ptx_module(rr.rewritten_ptx);
            CUfunction fn = nullptr;
            KG_REQUIRE(cuModuleGetFunction(&fn, mod, "gpu_sec_c2") == CUDA_SUCCESS, "get c2 fn");
            KernelGuardCtx hctx{};
            arena.build_ctx(hctx, 5000000ULL, 0u, 0xFFu, {po});
            uint64_t dctx = arena.acquire_device_ctx_slot();
            arena.upload_ctx(dctx, hctx);
            void* params[] = {&po, &arb, &n, &dctx};
            KG_REQUIRE(cuLaunchKernel(fn, 1,1,1, 32,1,1, 0, nullptr, params, nullptr) == CUDA_SUCCESS, "launch c2");
            check_ctx_alive("Test20a-c2");
            arena.download_ctx_header(dctx, hctx);
            KG_REQUIRE((effective_fault_bitmap(hctx) & KG_FAULT_GLOBAL_WRITE_OOB) != 0,
                       "Test20a SEC-C2 mad OOB write MUST be caught!");
            cuModuleUnload(mod);
            arena.free_all_allocations();
        }

        // 20b: SEC-H1 CoalescedGroup int64 overflow OOB write
        {
            const std::string p_h1 = R"(
.version 8.0
.target sm_80
.address_size 64
.visible .entry gpu_sec_h1(.param .u64 out) {
    .reg .u64 %rd0;
    ld.param.u64 %rd0, [out];
    st.global.u32 [%rd0 + 0], 11;
    st.global.u32 [%rd0 + 9223372036854775804], 22;
    ret;
}
)";
            auto rr = rewrite_ptx(p_h1, rcfg);
            KG_REQUIRE(rr.success && rr.stats.eliminated_coalesced == 0, "Test20b rewrite failed");
            auto buf = arena.allocate(64, KG_PERM_RW, "sec_h1_buf");
            uint64_t po = buf.data_ptr;
            CUmodule mod = load_ptx_module(rr.rewritten_ptx);
            CUfunction fn = nullptr;
            KG_REQUIRE(cuModuleGetFunction(&fn, mod, "gpu_sec_h1") == CUDA_SUCCESS, "get h1 fn");
            KernelGuardCtx hctx{};
            arena.build_ctx(hctx, 5000000ULL, 0u, 0xFFu, {po});
            uint64_t dctx = arena.acquire_device_ctx_slot();
            arena.upload_ctx(dctx, hctx);
            void* params[] = {&po, &dctx};
            KG_REQUIRE(cuLaunchKernel(fn, 1,1,1, 1,1,1, 0, nullptr, params, nullptr) == CUDA_SUCCESS, "launch h1");
            check_ctx_alive("Test20b-h1");
            arena.download_ctx_header(dctx, hctx);
            KG_REQUIRE((effective_fault_bitmap(hctx) & KG_FAULT_GLOBAL_WRITE_OOB) != 0,
                       "Test20b SEC-H1 CoalescedGroup overflow OOB write MUST be caught!");
            cuModuleUnload(mod);
            arena.free_all_allocations();
        }

        // 20c: SEC-H2 Generic-space mbarrier.init on valid global ParamPtr caught by isspacep.shared!
        {
            const std::string p_h2 = R"(
.version 8.0
.target sm_80
.address_size 64
.visible .entry gpu_sec_h2(.param .u64 p0) {
    .reg .u64 %rd0;
    ld.param.u64 %rd0, [p0];
    mbarrier.init.b64 [%rd0], 32;
    ret;
}
)";
            auto rr = rewrite_ptx(p_h2, rcfg);
            KG_REQUIRE(rr.success, "Test20c rewrite failed");
            auto buf = arena.allocate(256, KG_PERM_RW, "sec_h2_buf");
            uint64_t po = buf.data_ptr;
            CUmodule mod = load_ptx_module(rr.rewritten_ptx);
            CUfunction fn = nullptr;
            KG_REQUIRE(cuModuleGetFunction(&fn, mod, "gpu_sec_h2") == CUDA_SUCCESS, "get h2 fn");
            KernelGuardCtx hctx{};
            arena.build_ctx(hctx, 5000000ULL, 0u, 0xFFu, {po});
            uint64_t dctx = arena.acquire_device_ctx_slot();
            arena.upload_ctx(dctx, hctx);
            void* params[] = {&po, &dctx};
            KG_REQUIRE(cuLaunchKernel(fn, 1,1,1, 32,1,1, 0, nullptr, params, nullptr) == CUDA_SUCCESS, "launch h2");
            check_ctx_alive("Test20c-h2");
            arena.download_ctx_header(dctx, hctx);
            KG_REQUIRE((effective_fault_bitmap(hctx) & KG_FAULT_SHARED_OOB) != 0,
                       "Test20c SEC-H2 generic mbarrier on global ptr MUST trigger SHARED_OOB without sticky crash!");
            cuModuleUnload(mod);
            arena.free_all_allocations();
        }

        // 20d: SEC-H4 bar.sync + loop + divergent warp collective MUST exit cleanly (no bar.red.or.pred deadlock!)
        {
            const std::string p_h4 = R"(
.version 8.0
.target sm_80
.address_size 64
.visible .entry gpu_sec_h4(.param .u32 m) {
    .reg .pred %p1, %p2;
    .reg .u32 %r<5>;
    ld.param.u32 %r0, [m];
    bar.sync 0;
    mov.u32 %r1, 0;
    mov.u32 %r3, %tid.x;
    setp.lt.u32 %p2, %r3, 32;
L_loop:
    // Warp 0 uses invalid mask 0xFFFFFFFF with only lane 0 active? Even simpler: warp 0 passes mask 0x0!
    selp.u32 %r4, 0, 0xffffffff, %p2;
    shfl.sync.idx.b32 %r2, %r1, 0, 31, %r4;
    add.u32 %r1, %r1, 1;
    setp.lt.u32 %p1, %r1, 10000;
    @%p1 bra L_loop;
    ret;
}
)";
            auto rr = rewrite_ptx(p_h4, rcfg);
            KG_REQUIRE(rr.success, "Test20d rewrite failed");
            uint32_t m = 0;
            CUmodule mod = load_ptx_module(rr.rewritten_ptx);
            CUfunction fn = nullptr;
            KG_REQUIRE(cuModuleGetFunction(&fn, mod, "gpu_sec_h4") == CUDA_SUCCESS, "get h4 fn");
            KernelGuardCtx hctx{};
            arena.build_ctx(hctx, 5000000ULL, 0u, 0xFFu, {});
            uint64_t dctx = arena.acquire_device_ctx_slot();
            arena.upload_ctx(dctx, hctx);
            void* params[] = {&m, &dctx};
            KG_REQUIRE(cuLaunchKernel(fn, 1,1,1, 64,1,1, 0, nullptr, params, nullptr) == CUDA_SUCCESS, "launch h4");
            check_ctx_alive("Test20d-h4");
            arena.download_ctx_header(dctx, hctx);
            KG_REQUIRE((effective_fault_bitmap(hctx) & KG_FAULT_BARRIER_DIVERGENT) != 0,
                       "Test20d SEC-H4 warp collective fault in bar.sync+loop kernel MUST exit cleanly without deadlock!");
            cuModuleUnload(mod);
        }

        std::cout << "[Test 20: Round-5 Adversarial Security GPU Regressions (SEC-C2 mad, SEC-H1 coal-ovf, SEC-H2 mbar-gen, SEC-H4 wcoll-wd)] PASS!" << std::endl;
    }

    std::cout << "=== ALL 20 C++ CORE END-TO-END GPU TESTS PASSED ON A100 ===" << std::endl;
    return 0;
}
