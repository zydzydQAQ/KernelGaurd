#include "kernelguard/abi.hpp"
#include "kernelguard/kernel_launcher.hpp"
#include "kernelguard/ptx_rewriter.hpp"
#include "kernelguard/sandbox_runtime.hpp"
#include "kernelguard/vmm_arena.hpp"
#include "direct_runtime_hook_adapter.hpp"
#include "fake_cuda_driver_adapter.hpp"
#include "test_common.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <tuple>
#include <vector>

using namespace kernelguard;

namespace {

std::vector<uint8_t> make_synthetic_fatbin(const std::string& ptx_payload) {
    const uint16_t fat_hdr_size = 16;
    const uint32_t sec_hdr_size = 64;
    const uint64_t payload_size = ((ptx_payload.size() + 1 + 7ULL) & ~7ULL);
    const uint64_t fat_size = sec_hdr_size + payload_size;

    std::vector<uint8_t> buf(fat_hdr_size + fat_size, 0);
    const uint32_t magic = 0xBA55ED50u;
    const uint16_t version = 1;
    std::memcpy(buf.data() + 0, &magic, 4);
    std::memcpy(buf.data() + 4, &version, 2);
    std::memcpy(buf.data() + 6, &fat_hdr_size, 2);
    std::memcpy(buf.data() + 8, &fat_size, 8);

    const uint16_t kind_ptx = 1;
    std::memcpy(buf.data() + fat_hdr_size + 0, &kind_ptx, 2);
    std::memcpy(buf.data() + fat_hdr_size + 4, &sec_hdr_size, 4);
    std::memcpy(buf.data() + fat_hdr_size + 8, &payload_size, 8);
    std::memcpy(buf.data() + fat_hdr_size + sec_hdr_size, ptx_payload.c_str(), ptx_payload.size() + 1);
    return buf;
}

const std::string kVec4Ptx = R"(
.version 8.0
.target sm_80
.address_size 64
.visible .entry vec4_k(.param .u64 p0, .param .u64 p1, .param .s32 n)
{
    .reg .pred %p<2>;
    .reg .b32 %r<6>;
    .reg .b64 %rd<6>;
    .reg .f32 %f<5>;
    ld.param.u64 %rd1, [p0];
    ld.param.u64 %rd2, [p1];
    ld.param.s32 %r1, [n];
    mov.u32 %r2, %tid.x;
    setp.ge.s32 %p1, %r2, %r1;
    @%p1 bra $EXIT;
    mul.wide.s32 %rd3, %r2, 16;
    add.s64 %rd4, %rd1, %rd3;
    ld.global.v4.f32 {%f1, %f2, %f3, %f4}, [%rd4];
    add.s64 %rd5, %rd2, %rd3;
    st.global.v4.f32 [%rd5], {%f1, %f2, %f3, %f4};
$EXIT:
    ret;
}
)";

const std::string kThreeTierPtx = R"(
.version 8.0
.target sm_80
.address_size 64
.visible .entry vec_loop_k(
    .param .u64 p_in,
    .param .u64 p_out,
    .param .s32 N,
    .param .s32 K
) {
    .reg .pred %p<3>;
    .reg .b32 %r<8>;
    .reg .b64 %rd<6>;
    .reg .f32 %f<3>;
    ld.param.u64 %rd0, [p_in];
    ld.param.u64 %rd1, [p_out];
    ld.param.s32 %r0, [N];
    ld.param.s32 %r1, [K];
    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %ntid.x;
    mov.u32 %r4, %tid.x;
    mad.lo.s32 %r5, %r2, %r3, %r4;
    setp.ge.s32 %p0, %r5, %r0;
    @%p0 bra $EXIT;
    mul.wide.s32 %rd2, %r5, 4;
    add.s64 %rd3, %rd0, %rd2;
    ld.global.f32 %f0, [%rd3];
    mov.s32 %r6, 0;
    setp.ge.s32 %p1, %r6, %r1;
    @%p1 bra $STORE;
$LOOP:
    add.f32 %f0, %f0, 0f3f800000;
    add.s32 %r6, %r6, 1;
    setp.lt.s32 %p2, %r6, %r1;
    @%p2 bra $LOOP;
$STORE:
    add.s64 %rd4, %rd1, %rd2;
    st.global.f32 [%rd4], %f0;
$EXIT:
    ret;
}
)";

struct ScopedTritonGlobalReset {
    CudaDriverPort* drv = nullptr;
    ~ScopedTritonGlobalReset() {
        set_triton_guard_active(false);
        set_triton_session_token(0ULL);
        set_triton_session_config(TritonSessionConfig{}, /*reset_launches=*/true);
        reset_launcher_dispatch_stats();
        reset_triton_timing_events(drv);
    }
};

void test_sandbox_runtime_cudart_dispatch_lru_multistream_and_stats() {
    auto fake = std::make_shared<FakeCudaDriverAdapter>();
    SandboxRuntime rt(fake, /*max_cached_fatbins=*/3);
    rt.set_vmm_alloc_mode(true);
    rt.reset_dispatch_stats();

    KG_ASSERT(rt.max_audit_window() <= 8 && rt.current_audit_window() <= 8,
              "default audit window must be tightly bounded at <= 8");

    auto fb_bytes = make_synthetic_fatbin(kVec4Ptx);
    void* fake_fb_slot = nullptr;
    const int dummy_host_fn = 42;
    rt.set_capture_fatbins(true);
    rt.register_fatbin(&fake_fb_slot, fb_bytes.data());
    rt.register_host_function(&fake_fb_slot, &dummy_host_fn, "vec4_k");
    rt.set_capture_fatbins(false);

    // 1. SACE fast vs misaligned checked cudart dispatch + deferred free inside session
    rt.begin_session(20000000ULL, /*write_only=*/false, /*enable_sace=*/true);
    void* d_in = rt.pluggable_malloc(4096, 0, nullptr);
    void* d_out = rt.pluggable_malloc(4096, 0, nullptr);
    uint64_t p_in = reinterpret_cast<uint64_t>(d_in);
    uint64_t p_out = reinterpret_cast<uint64_t>(d_out);
    int32_t n_vec = 64;
    void* launch_args[3] = {&p_in, &p_out, &n_vec};

    bool handled = false;
    int rc = rt.dispatch_cudart_launch(&dummy_host_fn, LaunchDims{1, 1, 1, 64, 1, 1, 0}, launch_args, nullptr, handled);
    KG_ASSERT(handled && rc == 0 && fake->last_launched_func_name() == "vec4_k",
              "aligned cudart launch must dispatch SACE fast entry vec4_k");

    uint64_t p_mis = p_in + 4;
    void* mis_args[3] = {&p_mis, &p_out, &n_vec};
    rc = rt.dispatch_cudart_launch(&dummy_host_fn, LaunchDims{1, 1, 1, 64, 1, 1, 0}, mis_args, nullptr, handled);
    KG_ASSERT(handled && rc == 0 && fake->last_launched_func_name() == "vec4_k__kg_checked",
              "misaligned cudart launch must dispatch vec4_k__kg_checked");

    auto ds = rt.dispatch_stats();
    KG_ASSERT(ds.fast == 1 && ds.checked == 1 && ds.precondition_misses == 1,
              "dispatch_stats must track fast=1, checked=1, misses=1");
    rt.reset_dispatch_stats();
    auto ds0 = rt.dispatch_stats();
    KG_ASSERT(ds0.fast == 0 && ds0.watchdog == 0 && ds0.checked == 0 && ds0.precondition_misses == 0,
              "reset_dispatch_stats must zero all counters");

    // Multi-stream ExtraParam dispatch: distinct dctx slots on Stream A and Stream B
    void* stream_a = reinterpret_cast<void*>(0xA001ULL);
    void* stream_b = reinterpret_cast<void*>(0xB002ULL);
    rc = rt.dispatch_cudart_launch(&dummy_host_fn, LaunchDims{1, 1, 1, 64, 1, 1, 0}, mis_args, stream_a, handled);
    uint64_t ctx_a = fake->last_launched_extra_u64_param(3);
    rc |= rt.dispatch_cudart_launch(&dummy_host_fn, LaunchDims{1, 1, 1, 64, 1, 1, 0}, mis_args, stream_b, handled);
    uint64_t ctx_b = fake->last_launched_extra_u64_param(3);
    KG_ASSERT(rc == 0 && ctx_a != 0 && ctx_b != 0 && ctx_a != ctx_b,
              "concurrent multi-stream launches must pass distinct ExtraParam dctx slots");

    // Deferred VMM free stays mapped until end_session()
    rt.pluggable_free(d_in, 4096, 0, nullptr);
    KG_ASSERT(fake->query_va_perms(p_in) == KG_PERM_RW,
              "pluggable_free inside session must defer unmap until end_session");
    FaultReport srep = rt.end_session();
    KG_ASSERT(srep.is_clean() && fake->query_va_perms(p_in) == KG_PERM_NONE,
              "end_session must be clean and unmap deferred VMM allocations");
    rt.pluggable_free(d_out, 4096, 0, nullptr);
    rt.drain_vmm_async_frees(true);

    // 2. Async multi-launch session incurs 0 per-launch synchronize_stream calls
    {
        void* s_async = reinterpret_cast<void*>(0x1234ULL);
        fake->reset_counters();
        rt.begin_session(20000000ULL, false, true);
        void* a0 = rt.pluggable_malloc(4096, 0, s_async);
        void* a1 = rt.pluggable_malloc(4096, 0, s_async);
        uint64_t u0 = reinterpret_cast<uint64_t>(a0);
        uint64_t u1 = reinterpret_cast<uint64_t>(a1);
        void* kargs[3] = {&u0, &u1, &n_vec};
        for (int step = 0; step < 8; ++step) {
            bool h = false;
            int r = rt.dispatch_cudart_launch(&dummy_host_fn, LaunchDims{1, 1, 1, 64, 1, 1, 0}, kargs, s_async, h);
            KG_ASSERT(h && r == 0, "async launch failed");
        }
        KG_ASSERT(fake->synchronize_stream_calls() == 0,
                  "SandboxRuntime must not call synchronize_stream on every kernel launch");
        KG_ASSERT(rt.end_session().is_clean(), "async session must be clean");
        rt.pluggable_free(a0, 4096, 0, nullptr);
        rt.pluggable_free(a1, 4096, 0, nullptr);
        rt.drain_vmm_async_frees(true);
    }

    // 3. LRU CUmodule eviction (max_cached_fatbins == 3) + unregister_fatbin
    {
        void* fb_slots[5] = {};
        int host_fns[5] = {1, 2, 3, 4, 5};
        for (int i = 0; i < 5; ++i) {
            rt.set_capture_fatbins(true);
            rt.register_fatbin(&fb_slots[i], fb_bytes.data());
            rt.register_host_function(&fb_slots[i], &host_fns[i], "vec4_k");
            rt.set_capture_fatbins(false);
            rt.begin_session(20000000ULL, false, true);
            bool h = false;
            rt.dispatch_cudart_launch(&host_fns[i], LaunchDims{1, 1, 1, 64, 1, 1, 0}, nullptr, nullptr, h);
            (void)rt.end_session();
        }
        KG_ASSERT(fake->loaded_module_count() <= 3, "LRU eviction must cap loaded modules at <= 3");
        const size_t before_unreg = fake->loaded_module_count();
        rt.unregister_fatbin(&fb_slots[4]);
        KG_ASSERT(fake->loaded_module_count() + 1 == before_unreg,
                  "unregister_fatbin must unload cached CUmodule immediately");
    }

    // 4. Multi-GPU routing + CUBIN-only fatbin Fail-Closed
    {
        fake->set_current_device(0);
        void* p_dev0 = rt.pluggable_malloc(4096, 0, nullptr);
        fake->set_current_device(1);
        void* p_dev1 = rt.pluggable_malloc(4096, 1, nullptr);
        KG_ASSERT(p_dev0 != nullptr && p_dev1 != nullptr && p_dev0 != p_dev1,
                  "Multi-GPU SandboxRuntime must allocate independently on device 0 and device 1");
        rt.pluggable_free(p_dev1, 4096, 1, nullptr);
        fake->set_current_device(0);
        rt.pluggable_free(p_dev0, 4096, 0, nullptr);

        std::vector<uint8_t> elf_fb(16 + 64 + 16, 0);
        uint32_t m = 0xBA55ED50u;
        uint16_t v = 1u, hs = 16u, k_elf = 2u;
        uint32_t shs = 64u;
        uint64_t fs = 80ULL, ps = 16ULL;
        std::memcpy(&elf_fb[0], &m, 4);
        std::memcpy(&elf_fb[4], &v, 2);
        std::memcpy(&elf_fb[6], &hs, 2);
        std::memcpy(&elf_fb[8], &fs, 8);
        std::memcpy(&elf_fb[16], &k_elf, 2);
        std::memcpy(&elf_fb[20], &shs, 4);
        std::memcpy(&elf_fb[24], &ps, 8);
        elf_fb[80] = 0x7F; elf_fb[81] = 'E'; elf_fb[82] = 'L'; elf_fb[83] = 'F';

        void* fbh_cubin = nullptr;
        int stub_cubin = 99;
        rt.set_capture_fatbins(true);
        rt.register_fatbin(&fbh_cubin, elf_fb.data());
        rt.register_host_function(&fbh_cubin, &stub_cubin, "cubin_only_k");
        rt.set_capture_fatbins(false);
        rt.begin_session(20000000ULL, false, true);
        bool h = false;
        int crc = rt.dispatch_cudart_launch(&stub_cubin, LaunchDims{1, 1, 1, 32, 1, 1, 0}, nullptr, nullptr, h);
        KG_ASSERT(h && crc != 0, "CUBIN-only fatbin must fail-closed during active session");
        FaultReport rep = rt.end_session();
        KG_ASSERT((rep.fault_bitmap & KG_FAULT_UNSAFE_PTX) != 0,
                  "CUBIN-only block must record KG_FAULT_UNSAFE_PTX");
    }
}

void test_csprng_session_token_hardening_and_circuit_breaker() {
    auto fake = std::make_shared<FakeCudaDriverAdapter>();
    SandboxRuntime rt(fake, 8);
    DirectRuntimeHookAdapter hook(rt);

    // 1. CSPRNG token authority directly on SandboxRuntime
    const uint64_t tok1 = rt.begin_session_with_token(20000000ULL, false, true);
    KG_ASSERT(tok1 != 0ULL && rt.session_active() && rt.active_session_token() == tok1,
              "begin_session_with_token must mint non-zero CSPRNG token");
    KG_ASSERT(rt.begin_session_with_token(20000000ULL, false, true) == 0ULL,
              "nested begin_session_with_token while active must be rejected (return 0)");

    KG_ASSERT(rt.is_session_token_authorized(tok1, /*is_token_api=*/true), "matching token must authorize");
    KG_ASSERT(!rt.is_session_token_authorized(tok1 ^ 1ULL, /*is_token_api=*/true), "wrong token must reject");
    KG_ASSERT(!rt.is_session_token_authorized(0ULL, /*is_token_api=*/true), "zero token must reject");
    KG_ASSERT(!rt.is_session_token_authorized(tok1, /*is_token_api=*/false),
              "legacy tokenless API must be rejected while session is token-locked");

    FaultReport dummy{};
    KG_ASSERT(!rt.end_session_with_token(tok1 ^ 0xFFULL, true, dummy) && rt.session_active(),
              "wrong token must NOT close active session");
    KG_ASSERT(!rt.end_session_with_token(0ULL, false, dummy) && rt.session_active(),
              "legacy tokenless end_session must NOT close token-locked session");
    KG_ASSERT(rt.end_session_with_token(tok1, true, dummy) && !rt.session_active() &&
                  rt.active_session_token() == 0ULL,
              "matching token must close session and clear active_session_token");

    // 2. Token-gated DirectRuntimeHookAdapter operations (register_region, alloc_ref_copy, upload_triton_ctx, end_session)
    const uint64_t tok2 = hook.begin_session(20000000ULL, false, true, /*use_token=*/true);
    KG_ASSERT(tok2 != 0ULL && tok2 != tok1 && hook.is_session_active(),
              "second session must mint a fresh distinct CSPRNG token");

    // Mid-session mode-tamper attempts must be ignored
    hook.set_enabled(false);
    hook.set_sace_enabled(false);
    hook.set_allow_vprintf(true);
    KG_ASSERT(hook.is_enabled() && rt.sace_enabled() && !rt.allow_vprintf(),
              "DirectRuntimeHookAdapter must refuse disabling guard or weakening policy mid-session");

    // Wrong/missing token rejected on register_region, alloc_ref_copy, upload_triton_ctx
    const uint64_t bad_tok = tok2 ^ 0xABCDULL;
    KG_ASSERT(hook.register_region(0x100000ULL, 4096, KG_PERM_RW, "bad", false, bad_tok) == 0ULL,
              "register_region with wrong token must fail");
    KG_ASSERT(hook.register_region(0x100000ULL, 4096, KG_PERM_RW, "zero", false, 0ULL) == 0ULL,
              "register_region with zero token must fail");
    KG_ASSERT(hook.alloc_ref_copy(0x100000ULL, 4096, "bad_ref", bad_tok) == 0ULL,
              "alloc_ref_copy with wrong token must fail");
    KernelGuardCtx kctx{};
    KG_ASSERT(hook.upload_triton_ctx(kctx, 0ULL, bad_tok) == 0ULL,
              "upload_triton_ctx with wrong token must fail");

    // Valid token succeeds on register_region, alloc_ref_copy, upload_triton_ctx
    KG_ASSERT(hook.register_region(0x100000ULL, 4096, KG_PERM_RW, "good", false, tok2) != 0ULL,
              "register_region with valid token must succeed");
    const uint64_t ref_ptr = hook.alloc_ref_copy(0x100000ULL, 4096, "good_ref", tok2);
    KG_ASSERT(ref_ptr != 0ULL && hook.is_hw_locked_ref(ref_ptr),
              "alloc_ref_copy with valid token must allocate hardware-locked ref copy");
    const uint64_t dctx = hook.upload_triton_ctx(kctx, 0ULL, tok2);
    KG_ASSERT(dctx != 0ULL, "upload_triton_ctx with valid token must succeed");
    hook.audit_triton_ctx(dctx, 0ULL);

    // Wrong token on end_session leaves session active; right token closes cleanly
    (void)hook.end_session(bad_tok);
    KG_ASSERT(hook.is_session_active(), "end_session with wrong token must leave session active");
    FaultReport rep2 = hook.end_session(tok2);
    KG_ASSERT(!hook.is_session_active() && rep2.is_clean(),
              "end_session with matching token must close session cleanly");

    // 3. Session Circuit Breaker: first TIMEOUT immediately rejects further launches & resets next session
    rt.begin_session(20000000ULL, false, true);
    KG_ASSERT(!rt.is_session_circuit_broken() && rt.check_session_launch_budget(),
              "circuit breaker must start clear");
    rt.record_session_fault(KG_FAULT_TIMEOUT, 0, "first hang timeout");
    KG_ASSERT(rt.is_session_circuit_broken() && !rt.check_session_launch_budget(),
              "KG_FAULT_TIMEOUT must trip Session Circuit Breaker");
    FaultReport cb_rep = rt.end_session();
    KG_ASSERT(cb_rep.has_hang_or_deadlock(), "end_session must report timeout fault");
    rt.begin_session(20000000ULL, false, true);
    KG_ASSERT(!rt.is_session_circuit_broken() && rt.check_session_launch_budget(),
              "new session must reset circuit breaker");
    KG_ASSERT(rt.session_wall_limit_ns() == 8000000000ULL,
              "20M cycle_budget must clamp wall limit to 8s floor");
    rt.end_session();

    // 4. Dynamic wall-time scaling with cycle_budget + Split Trusted vs Untrusted Quotas + HOST_LAUNCH_FLOOD
    rt.begin_session(15000000000ULL, false, true);
    KG_ASSERT(rt.session_wall_limit_ns() == 30000000000ULL,
              "15B cycle_budget must scale session wall limit to 30s");
    rt.end_session();

    rt.begin_session(100000000000ULL, false, true);
    KG_ASSERT(rt.session_wall_limit_ns() == 120000000000ULL,
              "100B cycle_budget must clamp session wall limit to 120s ceiling");
    rt.end_session();

    rt.set_session_launch_quotas(/*max_untrusted=*/8ULL, /*max_trusted=*/24ULL);
    rt.begin_session(20000000ULL, false, true);
    for (int i = 0; i < 16; ++i) {
        KG_ASSERT(rt.check_session_launch_budget(/*is_trusted=*/true),
                  "trusted launches within trusted quota must pass even above untrusted quota");
    }
    for (int i = 0; i < 8; ++i) {
        KG_ASSERT(rt.check_session_launch_budget(/*is_trusted=*/false),
                  "untrusted launches within untrusted quota must pass");
    }
    KG_ASSERT(!rt.check_session_launch_budget(/*is_trusted=*/false),
              "9th untrusted launch exceeding quota=8 must fail");
    KG_ASSERT(rt.is_session_circuit_broken(),
              "HOST_LAUNCH_FLOOD must trip session circuit breaker");
    FaultReport flood_rep = rt.end_session();
    KG_ASSERT((flood_rep.fault_bitmap & KG_FAULT_HOST_LAUNCH_FLOOD) != 0 &&
                  (flood_rep.fault_bitmap & KG_FAULT_TIMEOUT) == 0 &&
                  flood_rep.has_hang_or_deadlock(),
              "launch quota breach must report distinct KG_FAULT_HOST_LAUNCH_FLOOD");
    rt.set_session_launch_quotas(16384ULL, 131072ULL);

    // 5. Tier-2 VA Block Pool toggle evicts cached VA slots while retaining physical handle caching
    {
        auto fake_va = std::make_shared<FakeCudaDriverAdapter>(2ULL * 1024ULL * 1024ULL);
        VmmArena va_arena(0, true, fake_va);
        va_arena.init();
        auto a1 = va_arena.allocate(4ULL * 1024ULL * 1024ULL, KG_PERM_RW, "t2_blk");
        va_arena.free_allocation(a1.id);
        KG_ASSERT(va_arena.stats().cached_va_slots == 1,
                  "Tier-2 VA block pool ON must retain freed 4 MiB VA slot");
        va_arena.set_tier2_va_pool_enabled(false);
        KG_ASSERT(!va_arena.tier2_va_pool_enabled() && va_arena.stats().cached_va_slots == 0 &&
                      va_arena.stats().cached_handles >= 2,
                  "Disabling Tier-2 VA pool must evict VA slots while returning handles to handle cache");
        auto a2 = va_arena.allocate(4ULL * 1024ULL * 1024ULL, KG_PERM_RW, "t2_blk2");
        va_arena.free_allocation(a2.id);
        KG_ASSERT(va_arena.stats().cached_va_slots == 0,
                  "Freed Tier-2 block must not enter VA pool while disabled");
        va_arena.free_all_allocations();
    }
}

void test_host_dma_tma_async_vmm_canaries_and_driver_trust() {
    auto fake = std::make_shared<FakeCudaDriverAdapter>(2ULL * 1024ULL * 1024ULL);
    SandboxRuntime rt(fake, 8);
    rt.set_vmm_alloc_mode(true);
    rt.set_slab_suballoc_mode(true, 256ULL * 1024ULL);

    // 1. Host DMA anti-tamper & Hopper TMA CUtensorMap validation
    {
        rt.begin_session(20000000ULL, false, true);
        void* rw_buf = rt.pluggable_malloc(2048, 0, nullptr);
        const uint64_t rw_ptr = reinterpret_cast<uint64_t>(rw_buf);
        const uint64_t ro_ptr = 0x500000000ULL;
        const uint64_t ref_ptr = 0x600000000ULL;
        rt.register_session_region(ro_ptr, 2048, KG_PERM_READ, "ro_in", false);
        rt.register_session_region(ref_ptr, 2048, KG_PERM_NONE, "ref_gt", true);

        KG_ASSERT(rt.validate_host_mem_write(rw_ptr, 2048), "in-bounds RW write must pass");
        KG_ASSERT(!rt.validate_host_mem_write(rw_ptr + 1024, 2048), "overflow RW write must block");
        KG_ASSERT(!rt.validate_host_mem_write(ro_ptr, 64), "write to RO tensor must block");
        KG_ASSERT(!rt.validate_host_mem_write(ref_ptr, 64), "write to ref tensor must block");
        KG_ASSERT(!rt.validate_host_mem_read(ref_ptr, 64), "DtoH read of ref tensor must block");

        KG_ASSERT(rt.validate_tensor_map_region(ro_ptr, 1024, false), "16B-aligned in-bounds TMA must pass");
        KG_ASSERT(!rt.validate_tensor_map_region(ro_ptr + 8, 512, false), "+8B misaligned TMA must block");
        KG_ASSERT(!rt.validate_tensor_map_region(ro_ptr, 4096, false), "OOB TMA span must block");

        FaultReport rep = rt.end_session();
        KG_ASSERT(rep.has_oob() && rep.has_reward_tamper(),
                  "blocked host DMA & TMA must record OOB and REWARD_TAMPER");
        rt.pluggable_free(rw_buf, 2048, 0, nullptr);
        rt.drain_vmm_async_frees(true);
    }

    // 2. CanaryAllocator 0x5A5A5A5A corruption oracle (including freed intermediate blocks)
    {
        rt.set_vmm_alloc_mode(false);
        rt.set_canary_alloc_mode(true);
        void* c_ptr = rt.pluggable_malloc(256, 0, nullptr);
        uint32_t checked = 0;
        KG_ASSERT(rt.check_canaries(&checked) == 0 && checked == 1, "fresh canary block must be clean");
        const uint32_t bad_word = 0xDEADC0DEu;
        fake->memcpy_htod(reinterpret_cast<uint64_t>(c_ptr) + 256, &bad_word, 4, nullptr);
        rt.pluggable_free(c_ptr, 256, 0, nullptr);
        KG_ASSERT(rt.check_canaries(&checked) == 1 && checked == 1,
                  "trailing canary smash on freed intermediate tensor must be detected");
        rt.clear_canaries();
        rt.set_canary_alloc_mode(false);
        rt.set_vmm_alloc_mode(true);
    }

    // 3. Async VMM reclamation: bounded VRAM under 40-granule cap, capture safety, graph-pin survival, peer streams
    {
        auto fake_v = std::make_shared<FakeCudaDriverAdapter>(2ULL * 1024ULL * 1024ULL);
        SandboxRuntime rt_v(fake_v, 4);
        rt_v.set_vmm_alloc_mode(true);

        void* p0 = rt_v.pluggable_malloc(4ULL * 1024ULL * 1024ULL, 0, nullptr);
        rt_v.pluggable_free(p0, 4ULL * 1024ULL * 1024ULL, 0, nullptr);
        rt_v.drain_vmm_async_frees(true);
        fake_v->set_max_granules(40);
        fake_v->reset_counters();

        for (int it = 0; it < 40; ++it) {
            void* p = rt_v.pluggable_malloc(4ULL * 1024ULL * 1024ULL, 0, nullptr);
            KG_ASSERT(p != nullptr, "out-of-session async VMM malloc failed");
            rt_v.pluggable_free(p, 4ULL * 1024ULL * 1024ULL, 0, nullptr);
        }
        KG_ASSERT(fake_v->synchronize_stream_calls() == 0 && rt_v.vmm_async_reclaimed_count() >= 30,
                  "out-of-session async VMM reclamation must recycle without synchronize_stream");

        rt_v.begin_session(20000000ULL, false, true);
        for (int it = 0; it < 30; ++it) {
            void* p = rt_v.pluggable_malloc(4ULL * 1024ULL * 1024ULL, 0, nullptr);
            KG_ASSERT(p != nullptr, "in-session multi-step async VMM malloc OOM");
            rt_v.pluggable_free(p, 4ULL * 1024ULL * 1024ULL, 0, nullptr);
        }
        KG_ASSERT(rt_v.end_session().is_clean() && rt_v.vmm_pending_free_count() == 0,
                  "end_session must drain pending async VMM frees");
        fake_v->set_max_granules(0);

        // Stream capture free: zero queries/syncs during capture; stays pinned until force_sync ctx sync
        void* s_cap = reinterpret_cast<void*>(0xCAFEBABEULL);
        void* p1 = rt_v.pluggable_malloc(65536, 0, nullptr);
        fake_v->set_stream_capturing(s_cap, true);
        fake_v->reset_counters();
        rt_v.pluggable_free(p1, 65536, 0, s_cap);
        KG_ASSERT(fake_v->event_query_calls_during_capture() == 0 &&
                      fake_v->event_sync_calls_during_capture() == 0 &&
                      rt_v.vmm_pending_free_count() == 1,
                  "capture-time free must defer with 0 event queries/syncs");
        fake_v->set_stream_capturing(s_cap, false);
        KG_ASSERT(rt_v.drain_vmm_async_frees(false) == 0 && rt_v.vmm_pending_free_count() == 1,
                  "non-forcing drain after capture end must defer until context sync");
        const uint32_t sc_pre = fake_v->synchronize_context_calls();
        KG_ASSERT(rt_v.drain_vmm_async_frees(true) == 1 && fake_v->synchronize_context_calls() > sc_pre,
                  "force_sync drain must synchronize_context before unmapping");

        // Graph-pin survival across end_session + BeginCapture pinning + unobserved peer stream deferral
        void* s1 = reinterpret_cast<void*>(0x3001ULL);
        void* s2 = reinterpret_cast<void*>(0x3002ULL);
        rt_v.begin_session(1000000ULL, false, true);
        void* pg = rt_v.pluggable_malloc(65536, 0, s1);
        rt_v.record_stream_capture_begin(9001ULL);
        rt_v.pluggable_free(pg, 65536, 0, s1);
        KG_ASSERT(rt_v.drain_vmm_async_frees(true) == 0 && rt_v.vmm_pending_free_count() == 1,
                  "VMM free must stay pinned during active BeginCapture window");
        rt_v.bind_stream_capture_to_graph(9001ULL, 0x8888ULL);
        rt_v.record_graph_instantiate(0x9001ULL, 0x8888ULL);
        KG_ASSERT(rt_v.end_session().is_clean() && rt_v.vmm_pending_free_count() == 1,
                  "graph-pinned VMM free must survive end_session while graph is live");
        rt_v.destroy_graph_exec(0x9001ULL);
        rt_v.destroy_graph(0x8888ULL);
        KG_ASSERT(rt_v.drain_vmm_async_frees(true) == 1 && rt_v.vmm_pending_free_count() == 0,
                  "VMM free must reclaim cleanly after graph and exec are destroyed");

        rt_v.begin_session(1000000ULL, false, true);
        void* pms = rt_v.pluggable_malloc(65536, 0, s1);
        rt_v.record_observed_stream(s2);
        rt_v.pluggable_free(pms, 65536, 0, s1);
        KG_ASSERT(rt_v.drain_vmm_async_frees(false) == 0 && rt_v.vmm_pending_free_count() == 1,
                  "multi-stream session free must defer until context sync");
        KG_ASSERT(rt_v.end_session().is_clean() && rt_v.vmm_pending_free_count() == 0,
                  "end_session must reclaim multi-stream pending free");
    }

    // 4. refresh_active_ctx_launch_fields preserves cycle_budget & mode-tagged trusted_driver_modules_
    {
        uint64_t actx = fake->mem_alloc(sizeof(KernelGuardCtx));
        KernelGuardCtx init{};
        init.smem_limit = 1024;
        init.cycle_budget = 0x1122334455667788ULL;
        fake->memcpy_htod(actx, &init, sizeof(init), nullptr);
        rt.refresh_active_ctx_launch_fields(actx, 4096u, {}, false, nullptr, 256u);
        KernelGuardCtx after{};
        fake->memcpy_dtoh(&after, actx, sizeof(after), nullptr);
        KG_ASSERT(after.smem_limit == 4096u && after.entry_static_smem_bytes == 256u &&
                      after.cycle_budget == 0x1122334455667788ULL,
                  "refresh_active_ctx_launch_fields must update smem fields without clobbering cycle_budget");
        fake->mem_free(actx);

        const uint64_t mod_wo = 0x88001ULL, mod_wo_alias = 0x88002ULL;
        const uint64_t fn_wo = 0x88101ULL, fn_wo_alias = 0x88102ULL;
        const uint64_t mod_full = 0x88003ULL, fn_full = 0x88103ULL;
        rt.record_trusted_driver_module(mod_wo, SandboxRuntime::kDriverTrustWriteOnly);
        rt.alias_driver_module(mod_wo_alias, mod_wo);
        rt.record_driver_function(fn_wo, mod_wo, "k_wo");
        rt.alias_driver_function(fn_wo_alias, fn_wo);
        rt.record_trusted_driver_module(mod_full, SandboxRuntime::kDriverTrustFull);
        rt.record_driver_function(fn_full, mod_full, "k_full");

        rt.begin_session(50000000ULL, /*write_only=*/true, true);
        KG_ASSERT(rt.is_trusted_driver_function(fn_wo) && rt.is_trusted_driver_function(fn_wo_alias) &&
                      rt.is_trusted_driver_function(fn_full),
                  "both WO and Full modules trusted during KG-WO session");
        rt.end_session();

        rt.begin_session(50000000ULL, /*write_only=*/false, true);
        KG_ASSERT(!rt.is_trusted_driver_function(fn_wo) && !rt.is_trusted_driver_function(fn_wo_alias) &&
                      rt.is_trusted_driver_function(fn_full),
                  "WO-only driver module must be rejected during KG-Full session");
        rt.end_session();

        rt.unregister_driver_module(mod_wo);
        KG_ASSERT(rt.driver_module_trust_mode(mod_wo) == SandboxRuntime::kDriverTrustUntrusted &&
                      !rt.is_trusted_driver_function(fn_wo),
                  "unregister_driver_module must revoke trust");
    }
}

void test_graph_tracker_lifecycle_clones_children_orphans_and_reclamation() {
    auto fake = std::make_shared<FakeCudaDriverAdapter>();
    SandboxRuntime rt(fake, 8);
    rt.set_slab_suballoc_mode(true, 256ULL * 1024ULL);

    // 1. Aborted stream capture releases 100% of pinned graph slots
    {
        rt.begin_session(1000000ULL, false, true);
        void* cap_s = reinterpret_cast<void*>(0xC555ULL);
        fake->set_stream_capturing(cap_s, true);
        uint64_t cap_id = fake->stream_capture_id(cap_s);
        uint64_t cap_dctx = rt.prepare_driver_launch_ctx(0, {}, cap_s, 0, false);
        KG_ASSERT(cap_dctx != 0, "capture prepare_driver_launch_ctx failed");
        fake->set_stream_capturing(cap_s, false);
        rt.bind_stream_capture_to_graph(cap_id, 0ULL);
        size_t pc = 99, pr = 99;
        rt.pinned_graph_slot_counts(pc, pr);
        KG_ASSERT(pc == 0 && pr == 0, "aborted capture must release all pinned graph slots");
        rt.end_session();
    }

    // 2. Untrusted propagation across clone -> child -> instantiate
    {
        rt.mark_graph_has_untrusted_node(0x101ULL);
        rt.record_graph_clone(0x102ULL, 0x101ULL);
        rt.record_graph_child(0x103ULL, 0x102ULL);
        rt.record_graph_instantiate(0x201ULL, 0x103ULL);
        KG_ASSERT(rt.graph_exec_has_untrusted_node(0x201ULL),
                  "untrusted flag must propagate across clone -> child -> instantiate");
        rt.destroy_graph_exec(0x201ULL);
        rt.destroy_graph(0x103ULL);
        rt.destroy_graph(0x102ULL);
        rt.destroy_graph(0x101ULL);
    }

    // 3. Mem-node tracking across clone, child, capture, ExecUpdate, embedded child, orphans, destroy & reuse
    {
        const uint64_t rw_va = 0x500000000ULL;
        const uint64_t ro_va = 0x500010000ULL;
        const uint64_t ref_va = 0x500020000ULL;

        rt.record_graph_mem_node(0x301ULL, 0xA01ULL, {SandboxRuntime::TrackedGraphMemSpan{ro_va, 256, true}});
        rt.record_graph_mem_node(0x302ULL, 0xA02ULL,
                                 {SandboxRuntime::TrackedGraphMemSpan{rw_va, 256, true},
                                  SandboxRuntime::TrackedGraphMemSpan{ref_va, 256, false}});
        rt.record_graph_mem_node(0x303ULL, 0xA03ULL, {SandboxRuntime::TrackedGraphMemSpan{rw_va, 256, true}});

        rt.record_graph_clone(0x311ULL, 0x301ULL);
        rt.destroy_graph(0x301ULL);
        rt.record_graph_child(0x312ULL, 0x311ULL, 0xB01ULL);
        rt.record_graph_instantiate(0x401ULL, 0x312ULL);
        rt.record_graph_instantiate(0x402ULL, 0x302ULL);
        rt.record_graph_instantiate(0x403ULL, 0x303ULL);

        rt.record_stream_capture_mem_ops(0xCA99ULL, {SandboxRuntime::TrackedGraphMemSpan{ro_va, 128, true}});
        rt.bind_stream_capture_to_graph(0xCA99ULL, 0x313ULL);
        rt.record_graph_instantiate(0x404ULL, 0x313ULL);

        // Nested embedded child graph + orphan mutation + destroy_graph_node reuse + FindInClone clear
        rt.record_graph_child(0x501ULL, 0x500ULL, 0xC01ULL);
        rt.record_embedded_child_graph(0xC01ULL, 0x511ULL);
        rt.record_graph_child(0x511ULL, 0x500ULL, 0xC02ULL);
        rt.record_embedded_child_graph(0xC02ULL, 0x512ULL);
        rt.record_graph_mem_node(0x512ULL, 0xC03ULL, {SandboxRuntime::TrackedGraphMemSpan{ro_va, 128, true}});
        rt.record_graph_instantiate(0x601ULL, 0x501ULL);
        rt.record_graph_clone(0x502ULL, 0x501ULL);
        rt.record_graph_instantiate(0x602ULL, 0x502ULL);

        rt.record_graph_mem_node(0x503ULL, 0xC10ULL, {SandboxRuntime::TrackedGraphMemSpan{rw_va, 64, true}});
        rt.record_graph_clone(0x504ULL, 0x503ULL);
        rt.update_graph_mem_node(0xC11ULL, {SandboxRuntime::TrackedGraphMemSpan{ref_va, 64, true}});
        KG_ASSERT(rt.has_orphan_graph_node_mutations(), "unowned node mutation must queue in orphan fallback");
        rt.sync_graph_node_owners(0x504ULL, {0xC11ULL});
        KG_ASSERT(!rt.has_orphan_graph_node_mutations(), "sync_graph_node_owners must drain orphan queue");
        rt.record_graph_instantiate(0x603ULL, 0x504ULL);

        rt.record_graph_mem_node(0x505ULL, 0xC20ULL, {SandboxRuntime::TrackedGraphMemSpan{ro_va, 64, true}});
        rt.record_graph_mem_node(0x505ULL, 0xC21ULL, {SandboxRuntime::TrackedGraphMemSpan{rw_va, 64, true}});
        rt.destroy_graph_node(0xC20ULL);
        rt.record_graph_instantiate(0x604ULL, 0x505ULL);
        rt.record_graph_mem_node(0x506ULL, 0xC20ULL, {SandboxRuntime::TrackedGraphMemSpan{rw_va, 64, true}});
        rt.update_graph_mem_node(0xC20ULL, {SandboxRuntime::TrackedGraphMemSpan{ref_va, 64, true}});
        rt.record_graph_instantiate(0x605ULL, 0x506ULL);

        rt.record_graph_mem_node(0x507ULL, 0xC30ULL, {SandboxRuntime::TrackedGraphMemSpan{ro_va, 64, true}});
        rt.record_graph_clone(0x508ULL, 0x507ULL);
        rt.record_graph_clone_node_mapping(0x508ULL, 0xC30ULL, 0xC31ULL);
        rt.update_graph_mem_node(0xC31ULL, {SandboxRuntime::TrackedGraphMemSpan{rw_va, 64, true}});
        rt.record_graph_instantiate(0x606ULL, 0x508ULL);

        rt.begin_session(1000000ULL, false, true);
        rt.register_session_region(rw_va, 4096, KG_PERM_RW, "rw", false);
        rt.register_session_region(ro_va, 4096, KG_PERM_READ, "ro", false);
        rt.register_session_region(ref_va, 4096, KG_PERM_NONE, "ref", true);

        KG_ASSERT(rt.validate_graph_exec_mem_ops(0x403ULL), "clean RW exec must pass");
        KG_ASSERT(!rt.validate_graph_exec_mem_ops(0x401ULL), "cloned+child RO write must block");
        KG_ASSERT(!rt.validate_graph_exec_mem_ops(0x402ULL), "REF read must block");
        KG_ASSERT(!rt.validate_graph_exec_mem_ops(0x404ULL), "captured RO write must block");

        rt.record_graph_instantiate(0x403ULL, 0x312ULL);
        KG_ASSERT(!rt.validate_graph_exec_mem_ops(0x403ULL), "ExecUpdate to RO writer must block");
        rt.record_graph_instantiate(0x403ULL, 0x303ULL);
        KG_ASSERT(rt.validate_graph_exec_mem_ops(0x403ULL), "ExecUpdate back to clean RW must pass");
        rt.update_graph_exec_mem_node(0x403ULL, 0xA03ULL, {SandboxRuntime::TrackedGraphMemSpan{ref_va, 64, true}});
        KG_ASSERT(!rt.validate_graph_exec_mem_ops(0x403ULL), "ExecMemNodeSetParams targeting REF must block");

        KG_ASSERT(!rt.validate_graph_exec_mem_ops(0x601ULL), "nested embedded child RO write must block");
        KG_ASSERT(!rt.validate_graph_exec_mem_ops(0x602ULL), "nested embedded child RO write must propagate on clone");
        KG_ASSERT(!rt.validate_graph_exec_mem_ops(0x603ULL), "drained orphan mutation must block");
        KG_ASSERT(rt.validate_graph_exec_mem_ops(0x604ULL), "destroy_graph_node must clear bad node with 0 FP");
        KG_ASSERT(!rt.validate_graph_exec_mem_ops(0x605ULL), "reused node handle mutated to REF must block");
        KG_ASSERT(rt.validate_graph_exec_mem_ops(0x606ULL), "FindInClone + clean SetParams must clear old RO span");

        FaultReport rep = rt.end_session();
        KG_ASSERT((rep.fault_bitmap & KG_FAULT_GLOBAL_WRITE_OOB) != 0 &&
                      (rep.fault_bitmap & KG_FAULT_GLOBAL_READ_OOB) != 0 &&
                      (rep.fault_bitmap & KG_FAULT_REWARD_TAMPER) != 0,
                  "blocked graph mem ops must record WRITE_OOB, READ_OOB, and REWARD_TAMPER");

        for (uint64_t eh : {0x401ULL, 0x402ULL, 0x403ULL, 0x404ULL, 0x601ULL, 0x602ULL, 0x603ULL, 0x604ULL, 0x605ULL, 0x606ULL}) {
            rt.destroy_graph_exec(eh);
        }
        for (uint64_t gh : {0x302ULL, 0x303ULL, 0x311ULL, 0x312ULL, 0x313ULL, 0x501ULL, 0x502ULL, 0x503ULL, 0x504ULL, 0x505ULL, 0x506ULL, 0x507ULL, 0x508ULL}) {
            rt.destroy_graph(gh);
        }
    }

    // 4. prepare_graph_exec_launch & refresh_active_ctx_launch_fields lazily drain RO rw_alias_va (capture-safe!)
    {
        auto& arena = rt.ensure_arena(0);
        auto src_buf = arena.allocate(4096, KG_PERM_RW, "r2_src", false);
        rt.begin_session(50000000ULL, false, true);
        const uint64_t gh = 0x71001ULL, nh = 0x71002ULL, eh = 0x71003ULL;
        const uint64_t dctx = rt.prepare_driver_launch_ctx(0, {src_buf.data_ptr}, nullptr, 0, true);
        rt.record_graph_kernel_node(gh, nh, dctx, {src_buf.data_ptr}, true, 0, 0);
        rt.record_graph_instantiate(eh, gh);

        (void)arena.allocate_copy_dtod(src_buf.data_ptr, 4096, KG_PERM_READ, "r2_ro1", false);
        KG_ASSERT(arena.active_ro_rw_alias_count() == 1, "RO copy must map rw_alias_va");

        void* cap_s = reinterpret_cast<void*>(0xC001ULL);
        fake->set_stream_capturing(cap_s, true);
        rt.prepare_graph_exec_launch(eh, cap_s);
        KG_ASSERT(arena.active_ro_rw_alias_count() == 1, "must not unmap RO alias during capture");
        rt.prepare_graph_exec_launch(eh, nullptr);
        KG_ASSERT(arena.active_ro_rw_alias_count() == 0, "prepare_graph_exec_launch must drain RO alias");

        (void)arena.allocate_copy_dtod(src_buf.data_ptr, 4096, KG_PERM_READ, "r2_ro2", false);
        rt.refresh_active_ctx_launch_fields(dctx, 128, {src_buf.data_ptr}, false, cap_s, 0);
        KG_ASSERT(arena.active_ro_rw_alias_count() == 1, "refresh must not unmap RO alias during capture");
        fake->set_stream_capturing(cap_s, false);
        rt.refresh_active_ctx_launch_fields(dctx, 128, {src_buf.data_ptr}, true, nullptr, 0);
        KG_ASSERT(arena.active_ro_rw_alias_count() == 0, "refresh outside capture must drain RO alias");

        rt.destroy_graph_exec(eh);
        rt.destroy_graph(gh);
        rt.end_session();
        arena.free_all_allocations();
    }
}

void test_driver_module_and_cuda_kernel_runner_cpu_contracts() {
    auto fake = std::make_shared<FakeCudaDriverAdapter>();
    fake->set_event_elapsed_ms(0.25);

    RewriteConfig cfg;
    cfg.abi_mode = CtxAbiMode::ExtraParam;
    cfg.enable_dual_entry_dispatch = true;
    auto rr = rewrite_ptx(kVec4Ptx, cfg);
    KG_ASSERT(rr.success, "vec4 rewrite failed");
    const RewrittenEntryPlan* plan = rr.find_entry_plan("vec4_k");
    KG_ASSERT(plan != nullptr && plan->has_checked_clone(), "missing vec4_k entry plan");

    // 1. DriverModule lifecycle: load, cached function/global, dynamic smem opt-in >40 KiB, launch, unload
    {
        auto mod = DriverModule::load_data(rr.rewritten_ptx, fake);
        KG_ASSERT(mod->handle() != 0 && fake->loaded_module_count() == 1, "DriverModule load failed");
        const uint64_t fn1 = mod->get_cached_function("vec4_k");
        const uint64_t fn2 = mod->get_cached_function("vec4_k");
        KG_ASSERT(fn1 != 0 && fn1 == fn2, "get_cached_function must return cached handle");

        const uint64_t g1 = mod->get_cached_global("__kg_ctx_global");
        const uint64_t g2 = mod->get_cached_global("__kg_ctx_global");
        KG_ASSERT(g1 != 0 && g1 == g2, "get_cached_global must return cached symbol");
        mod->set_global_u64("__kg_ctx_global", 0xBEEF1234ULL);
        KG_ASSERT(fake->last_ctx_global_value(mod->handle()) == 0xBEEF1234ULL,
                  "set_global_u64 must write __kg_ctx_global");

        mod->launch("vec4_k", {1, 1, 1}, {64, 1, 1}, /*shared_mem_bytes=*/65536u, 0ULL,
                    {{"ptr", 0x1000ULL}, {"ptr", 0x2000ULL}, {"i32", 16ULL}, {"u64", 0ULL}});
        KG_ASSERT(fake->launch_count() == 1 && fake->last_launched_func_name() == "vec4_k" &&
                      fake->max_dynamic_smem_for(fn1) == 65536u,
                  "DriverModule::launch must configure dynamic smem >40 KiB and dispatch kernel");
    }
    KG_ASSERT(fake->loaded_module_count() == 0, "destroying DriverModule must unload CUmodule");

    // 2. CudaKernelRunner: launch_naked, launch_guarded (clean + fault injection), launch_async_guarded + audit_epoch_batch
    {
        VmmArena arena(0, true, fake);
        arena.init();
        auto a_in = arena.allocate(4096, KG_PERM_READ, "x_in", false);
        auto a_out = arena.allocate(4096, KG_PERM_RW, "y_out", false);
        auto a_ref = arena.allocate(4096, KG_PERM_READ, "ref_gt", true);

        auto mod = DriverModule::load_data(rr.rewritten_ptx, fake);
        CudaKernelRunner runner(fake);
        reset_launcher_dispatch_stats();

        std::vector<PackedKernelArg> valid_args = {
            {a_in.data_ptr, 8, true},
            {a_out.data_ptr, 8, true},
            {256ULL, 4, false},
        };
        LaunchDims dims{1, 1, 1, 256, 1, 1, 0};
        LaunchPolicy pol{50000000ULL, KG_DEFAULT_STRIDE_MASK};

        // (a) launch_naked: healthy + dead-context error simulation
        CudaLaunchOptions launch_opts;
        launch_opts.plan = plan;
        launch_opts.extra_param_abi = true;
        launch_opts.dims = dims;
        launch_opts.policy = pol;
        launch_opts.lock_ref = true;
        launch_opts.stream_handle = 0ULL;
        launch_opts.record_timing = true;

        auto [naked_ms, naked_alive] = runner.launch_naked(*mod, "vec4_k", valid_args, launch_opts);
        KG_ASSERT(naked_alive && std::fabs(naked_ms - 0.25) < 1e-6,
                  "launch_naked must return elapsed timing and context_alive==true");
        fake->set_sync_error_code(700);
        auto [dead_ms, dead_alive] = runner.launch_naked(*mod, "vec4_k", valid_args, launch_opts);
        fake->set_sync_error_code(0);
        KG_ASSERT(!dead_alive && dead_ms < 0.0, "launch_naked must report dead context when sync fails");

        // (b) launch_guarded: aligned valid -> Fast path (0 ctx upload, ref locked & unlocked cleanly!)
        auto [rep_fast, ms_fast] = runner.launch_guarded(*mod, "vec4_k", arena, valid_args, launch_opts);
        KG_ASSERT(rep_fast.is_clean() && std::fabs(ms_fast - 0.25) < 1e-6 &&
                      fake->last_launched_func_name() == "vec4_k" &&
                      fake->query_va_perms(a_ref.data_ptr) == KG_PERM_READ,
                  "launch_guarded fast launch must succeed and restore ref permissions");

        // (c) launch_guarded: misaligned ptr -> Checked clone + injected fault -> semantic fault_detail!
        std::vector<PackedKernelArg> mis_args = {
            {a_in.data_ptr + 4ULL, 8, true},
            {a_out.data_ptr, 8, true},
            {256ULL, 4, false},
        };
        fake->set_next_launch_fault(KG_FAULT_GLOBAL_WRITE_OOB, a_out.data_ptr + 4096ULL + 4ULL, 77u);
        auto [rep_fault, ms_fault] = runner.launch_guarded(*mod, "vec4_k", arena, mis_args, launch_opts);
        KG_ASSERT(!rep_fault.is_clean() && rep_fault.has_oob() &&
                      rep_fault.first_fault_pc_id == 77u &&
                      fake->last_launched_func_name() == "vec4_k__kg_checked" &&
                      rep_fault.fault_detail.find("y_out") != std::string::npos &&
                      rep_fault.fault_detail.find("+4 B past end") != std::string::npos &&
                      ms_fault >= 0.0,
                  "launch_guarded checked launch must catch injected fault with semantic diagnosis: " +
                      rep_fault.fault_detail);

        auto dt = get_launcher_dispatch_stats();
        KG_ASSERT(dt.fast == 1 && dt.checked == 1 && dt.precondition_misses == 1,
                  "launcher dispatch stats mismatch");

        // (d) launch_async_guarded + audit_epoch_batch (clean + injected fault in 3-launch epoch)
        fake->reset_counters();
        std::vector<uint64_t> epoch_slots;
        epoch_slots.push_back(runner.launch_async_guarded(*mod, "vec4_k", arena, valid_args, launch_opts));
        fake->set_next_launch_fault(KG_FAULT_GLOBAL_READ_OOB, a_in.data_ptr + 4096ULL + 8ULL, 33u);
        epoch_slots.push_back(runner.launch_async_guarded(*mod, "vec4_k", arena, mis_args, launch_opts));
        epoch_slots.push_back(runner.launch_async_guarded(*mod, "vec4_k", arena, valid_args, launch_opts));
        KG_ASSERT(fake->synchronize_stream_calls() == 0,
                  "launch_async_guarded must enqueue with 0 per-launch stream syncs");
        FaultReport batch_rep = runner.audit_epoch_batch(arena, epoch_slots, 0ULL);
        KG_ASSERT(!batch_rep.is_clean() && (batch_rep.fault_bitmap & KG_FAULT_GLOBAL_READ_OOB) != 0 &&
                      batch_rep.first_fault_pc_id == 33u &&
                      batch_rep.fault_detail.find("x_in") != std::string::npos,
                  "audit_epoch_batch must detect faulted async launch with semantic diagnosis");
        arena.free_all_allocations();
    }
}

void test_triton_kernel_artifact_runner_and_verified_cubin_contracts() {
    auto fake = std::make_shared<FakeCudaDriverAdapter>();
    fake->set_event_elapsed_ms(0.15);
    ScopedTritonGlobalReset global_cleanup{fake.get()};

    // Compile 3 variants of vec_loop_k in ConstSymbol ABI:
    //   - SingleFastOnly (for Stage-1 Lazy on-demand compilation tests)
    //   - SingleWatchdogOnly (returned by lazy_compile_cb("watchdog"))
    //   - SingleCheckedOnly (returned by lazy_compile_cb("checked"))
    //   - EagerMultiVersion (for eager standalone/multi-stream clone tests)
    RewriteConfig c_fast;
    c_fast.abi_mode = CtxAbiMode::ConstSymbol;
    c_fast.enable_dual_entry_dispatch = true;
    c_fast.entry_emit_mode = EntryEmitMode::SingleFastOnly;
    auto r_fast = rewrite_ptx(kThreeTierPtx, c_fast);

    RewriteConfig c_wd = c_fast;
    c_wd.entry_emit_mode = EntryEmitMode::SingleWatchdogOnly;
    auto r_wd = rewrite_ptx(kThreeTierPtx, c_wd);

    RewriteConfig c_chk = c_fast;
    c_chk.entry_emit_mode = EntryEmitMode::SingleCheckedOnly;
    auto r_chk = rewrite_ptx(kThreeTierPtx, c_chk);

    RewriteConfig c_eager = c_fast;
    c_eager.entry_emit_mode = EntryEmitMode::EagerMultiVersion;
    auto r_eager = rewrite_ptx(kThreeTierPtx, c_eager);

    KG_ASSERT(r_fast.success && r_wd.success && r_chk.success && r_eager.success,
              "Triton ConstSymbol test PTX rewrites failed");

    // 1. TritonKernelArtifact symbol resolution & per-stream clone isolation
    {
        auto eager_mod = DriverModule::load_data(r_eager.rewritten_ptx, fake);
        TritonKernelArtifact art(fake);
        art.mod_handle = eager_mod->handle();
        art.entry_name = "vec_loop_k";
        art.block_x = 128;
        art.smem_bytes = 49152u; // >= 40960 triggers func_set_max_dynamic_smem
        art.cubin_bytes = r_eager.rewritten_ptx;
        art.plan = std::make_shared<RewrittenEntryPlan>(*r_eager.find_entry_plan("vec_loop_k"));
        art.can_direct_cu_launch = true;
        art.resolve_module_symbols();

        KG_ASSERT(art.ctx_sym_dptr != 0 && art.fast_fn != 0 && art.wd_fn != 0 && art.checked_fn != 0 &&
                      fake->max_dynamic_smem_for(art.fast_fn) == 49152u &&
                      fake->max_dynamic_smem_for(art.wd_fn) == 49152u &&
                      fake->max_dynamic_smem_for(art.checked_fn) == 49152u,
                  "resolve_module_symbols must resolve all 3 tiers + configure dynamic smem >= 40 KiB");

        const size_t warmed = art.prewarm_stream_clones(2);
        KG_ASSERT(warmed == 2, "prewarm_stream_clones(2) must load 2 standby clones");

        auto t_s1 = art.resolve_stream_target(0x1001ULL);
        auto t_s2 = art.resolve_stream_target(0x2002ULL);
        KG_ASSERT(t_s1.ctx_sym_dptr != 0 && t_s2.ctx_sym_dptr != 0 &&
                      t_s1.ctx_sym_dptr != t_s2.ctx_sym_dptr && t_s1.fast_fn != t_s2.fast_fn,
                  "distinct streams must receive isolated __kg_ctx_global module clones");

        // Capturing on an uninitialized secondary stream with empty cubin_bytes (no standby) throws fail-closed
        TritonKernelArtifact no_clone_art(fake);
        no_clone_art.mod_handle = eager_mod->handle();
        no_clone_art.entry_name = "vec_loop_k";
        no_clone_art.resolve_module_symbols();
        (void)no_clone_art.resolve_stream_target(0x1001ULL); // binds primary
        void* cap_s2 = reinterpret_cast<void*>(0x2999ULL);
        fake->set_stream_capturing(cap_s2, true);
        KG_ASSERT_THROWS(no_clone_art.resolve_stream_target(reinterpret_cast<uint64_t>(cap_s2)),
                         "capturing on uninitialized secondary stream without standby clones must fail-closed");
        fake->set_stream_capturing(cap_s2, false);
    }

    // 2. TritonKernelRunner::launch_in_session with DirectRuntimeHookAdapter:
    //    Fast / Watchdog (lazy!) / Checked (lazy!), custom-kernel timing, cross-session guards, H2 cubin blocking!
    {
        SandboxRuntime rt(fake, 8);
        auto hook = std::make_shared<DirectRuntimeHookAdapter>(rt);
        TritonKernelRunner runner(fake, hook);

        auto fast_mod = DriverModule::load_data(r_fast.rewritten_ptx, fake);
        TritonKernelArtifact lazy_art(fake);
        lazy_art.mod_handle = fast_mod->handle();
        lazy_art.entry_name = "vec_loop_k";
        lazy_art.block_x = 128;
        lazy_art.cubin_bytes = r_fast.rewritten_ptx;
        lazy_art.plan = std::make_shared<RewrittenEntryPlan>(*r_fast.find_entry_plan("vec_loop_k"));
        lazy_art.can_direct_cu_launch = true;
        lazy_art.compiled_write_only = false;
        lazy_art.compiled_sace = true;
        lazy_art.resolve_module_symbols();

        int wd_compile_calls = 0;
        int chk_compile_calls = 0;
        lazy_art.lazy_compile_cb = [&](const std::string& variant) -> std::pair<std::string, std::string> {
            if (variant == "watchdog") {
                ++wd_compile_calls;
                return {r_wd.rewritten_ptx, "vec_loop_k"};
            }
            ++chk_compile_calls;
            return {r_chk.rewritten_ptx, "vec_loop_k"};
        };

        // Outside session: load_verified_cubin_module succeeds!
        auto [pre_mod, pre_h, pre_fn] = load_verified_cubin_module(
            r_eager.rewritten_ptx, "vec_loop_k", 49152u, fake, hook.get());
        KG_ASSERT(pre_mod != nullptr && pre_h != 0 && pre_fn != 0 &&
                      fake->max_dynamic_smem_for(pre_fn) == 49152u,
                  "load_verified_cubin_module must succeed outside active session");

        // Begin token-locked KG-Full session with custom timing enabled
        const uint64_t tok = hook->begin_session(50000000ULL, /*write_only=*/false, /*enable_sace=*/true, true);
        set_triton_session_token(tok);
        set_triton_session_config(TritonSessionConfig{true, /*custom_timing=*/true, 50000000ULL, false, true}, true);
        reset_triton_timing_events(fake.get());

        // H2: mid-session load_verified_cubin_module blocked when !is_triton_guard_active()
        KG_ASSERT_THROWS(load_verified_cubin_module(r_eager.rewritten_ptx, "vec_loop_k", 0u, fake, hook.get()),
                         "H2: load_verified_cubin_module must be blocked during active session");
        set_triton_guard_active(true);
        auto [guard_mod, guard_h, guard_fn] = load_verified_cubin_module(
            r_eager.rewritten_ptx, "vec_loop_k", 0u, fake, hook.get());
        set_triton_guard_active(false);
        KG_ASSERT(guard_mod != nullptr && guard_h != 0 && guard_fn != 0,
                  "load_verified_cubin_module must succeed inside trusted triton_guard_active window");

        const uint64_t b_in = 0x100000000ULL, b_out = 0x200000000ULL;
        KG_ASSERT(hook->register_region(b_in, 512, KG_PERM_READ, "t_in", false, tok) != 0ULL &&
                      hook->register_region(b_out, 512, KG_PERM_RW, "t_out", false, tok) != 0ULL,
                  "session region registration failed");

        // (a) Tier 1 Fast: valid memory (N=128) + finite loop (K=32) -> 0 lazy compiles!
        std::vector<PackedKernelArg> fast_args = {{b_in, 8, true}, {b_out, 8, true}, {128ULL, 4, false}, {32ULL, 4, false}};
        KG_ASSERT(runner.launch_in_session(lazy_art, LaunchDims{1, 1, 1, 128, 1, 1, 0}, fast_args, 0ULL),
                  "Fast tier launch_in_session must return true");
        KG_ASSERT(wd_compile_calls == 0 && chk_compile_calls == 0,
                  "Fast tier must NOT trigger lazy compilation");

        // (b) Tier 2 Watchdog (Stage-1 Lazy): valid memory (N=128) + loop budget miss (K=100000, grid_x=1024)
        std::vector<PackedKernelArg> wd_args = {{b_in, 8, true}, {b_out, 8, true}, {128ULL, 4, false}, {100000ULL, 4, false}};
        KG_ASSERT(runner.launch_in_session(lazy_art, LaunchDims{1024, 1, 1, 128, 1, 1, 0}, wd_args, 0ULL),
                  "Watchdog tier launch_in_session must succeed via lazy compile");
        KG_ASSERT(runner.launch_in_session(lazy_art, LaunchDims{1024, 1, 1, 128, 1, 1, 0}, wd_args, 0ULL),
                  "Second Watchdog launch must reuse cached lazy module");
        KG_ASSERT(wd_compile_calls == 1 && chk_compile_calls == 0,
                  "Watchdog lazy callback must fire exactly once and be cached");

        // (c) Tier 3 Checked (Stage-1 Lazy): OOB memory miss (N=256 > 512B)
        std::vector<PackedKernelArg> chk_args = {{b_in, 8, true}, {b_out, 8, true}, {256ULL, 4, false}, {16ULL, 4, false}};
        KG_ASSERT(runner.launch_in_session(lazy_art, LaunchDims{2, 1, 1, 128, 1, 1, 0}, chk_args, 0ULL),
                  "Checked tier launch_in_session must succeed via lazy compile");
        KG_ASSERT(chk_compile_calls == 1, "Checked lazy callback must fire once");

        auto tds = runner.dispatch_stats();
        KG_ASSERT(tds.fast == 1 && tds.watchdog == 2 && tds.checked == 1 && tds.precondition_misses == 3 &&
                      get_triton_session_launch_count() == 4,
                  "TritonKernelRunner dispatch_stats & launch count mismatch");

        // Custom-kernel timing recorded 4 event pairs (4 * 0.15 ms = 0.60 ms)
        uint32_t timed_n = 0;
        const double total_ms = consume_triton_timing_events_ms(fake.get(), &timed_n);
        KG_ASSERT(timed_n == 4 && std::fabs(total_ms - 0.60) < 1e-6,
                  "custom-kernel timing must aggregate 4 event pairs = 0.60 ms");

        // (d) Cross-session downgrade & uninstrumented rejection guards
        lazy_art.compiled_write_only = true;
        KG_ASSERT_THROWS(runner.launch_in_session(lazy_art, LaunchDims{1, 1, 1, 128, 1, 1, 0}, fast_args, 0ULL),
                         "write-only Triton cubin must be blocked during KG-Full session");
        lazy_art.compiled_write_only = false;

        set_triton_session_config(TritonSessionConfig{true, false, 50000000ULL, false, /*enable_sace=*/false}, false);
        KG_ASSERT_THROWS(runner.launch_in_session(lazy_art, LaunchDims{1, 1, 1, 128, 1, 1, 0}, fast_args, 0ULL),
                         "SACE-optimized Triton cubin must be blocked when enable_sace=false");
        set_triton_session_config(TritonSessionConfig{true, false, 50000000ULL, false, true}, false);

        TritonKernelArtifact uninst_art(fake);
        uninst_art.ctx_sym_dptr = 0;
        KG_ASSERT_THROWS(runner.launch_in_session(uninst_art, LaunchDims{1, 1, 1, 128, 1, 1, 0}, fast_args, 0ULL),
                         "uninstrumented pre-session Triton kernel must be blocked during session");

        // Tripped circuit breaker blocks launch_in_session
        rt.record_session_fault(KG_FAULT_TIMEOUT, 0, "simulated hang");
        KG_ASSERT_THROWS(runner.launch_in_session(lazy_art, LaunchDims{1, 1, 1, 128, 1, 1, 0}, fast_args, 0ULL),
                         "tripped circuit breaker must reject Triton launch_in_session");

        FaultReport srep = hook->end_session(tok);
        KG_ASSERT(srep.has_hang_or_deadlock(), "session must report timeout fault");
        set_triton_session_config(TritonSessionConfig{}, true);
        set_triton_session_token(0ULL);
    }

    // 3. Standalone TritonKernelRunner: launch_and_audit, launch_naked_direct, launch_async_guarded + audit_epoch_batch
    {
        VmmArena arena(0, true, fake);
        arena.init();
        auto a_in = arena.allocate(512, KG_PERM_READ, "tr_in", false);
        auto a_out = arena.allocate(512, KG_PERM_RW, "tr_out", false);

        auto eager_mod = DriverModule::load_data(r_eager.rewritten_ptx, fake);
        TritonKernelArtifact art(fake);
        art.mod_handle = eager_mod->handle();
        art.entry_name = "vec_loop_k";
        art.block_x = 128;
        art.cubin_bytes = r_eager.rewritten_ptx;
        art.plan = std::make_shared<RewrittenEntryPlan>(*r_eager.find_entry_plan("vec_loop_k"));
        art.can_direct_cu_launch = true;
        art.resolve_module_symbols();

        TritonKernelRunner runner(fake, nullptr);
        std::vector<PackedKernelArg> ok_args = {{a_in.data_ptr, 8, true}, {a_out.data_ptr, 8, true}, {128ULL, 4, false}, {16ULL, 4, false}};
        std::vector<PackedKernelArg> oob_args = {{a_in.data_ptr, 8, true}, {a_out.data_ptr, 8, true}, {256ULL, 4, false}, {16ULL, 4, false}};

        // launch_naked_direct: timing + dead-context negative return
        TritonLaunchOptions t_ok_opts;
        t_ok_opts.dims = LaunchDims{1, 1, 1, 128, 1, 1, 0};
        t_ok_opts.cycle_budget = 50000000ULL;
        t_ok_opts.lock_ref = true;
        t_ok_opts.record_timing = true;
        t_ok_opts.sync_after = true;
        t_ok_opts.stream_handle = 0ULL;

        const double naked_ms = runner.launch_naked_direct(art, ok_args, t_ok_opts);
        KG_ASSERT(std::fabs(naked_ms - 0.15) < 1e-6, "launch_naked_direct timing mismatch");
        fake->set_sync_error_code(700);
        KG_ASSERT(runner.launch_naked_direct(art, ok_args, t_ok_opts) < 0.0,
                  "launch_naked_direct must return -1.0 when context sync fails");
        fake->set_sync_error_code(0);

        // launch_and_audit: clean Fast + faulted Checked
        auto [r_ok, ms_ok] = runner.launch_and_audit(art, arena, ok_args, t_ok_opts);
        KG_ASSERT(r_ok.is_clean() && std::fabs(ms_ok - 0.15) < 1e-6, "launch_and_audit clean fast failed");

        TritonLaunchOptions t_oob_opts = t_ok_opts;
        t_oob_opts.dims = LaunchDims{2, 1, 1, 128, 1, 1, 0};
        fake->set_next_launch_fault(KG_FAULT_GLOBAL_WRITE_OOB, a_out.data_ptr + 512ULL + 4ULL, 55u);
        auto [r_bad, ms_bad] = runner.launch_and_audit(art, arena, oob_args, t_oob_opts);
        KG_ASSERT(!r_bad.is_clean() && r_bad.has_oob() && r_bad.first_fault_pc_id == 55u &&
                      r_bad.fault_detail.find("tr_out") != std::string::npos && ms_bad >= 0.0,
                  "launch_and_audit checked fault injection must report semantic diagnosis");

        // launch_async_guarded + audit_epoch_batch
        uint64_t s_fast = runner.launch_async_guarded(art, arena, ok_args, t_ok_opts);
        KG_ASSERT(s_fast == 0ULL, "100% SACE fast async Triton launch elides ctx slot (returns 0)");
        fake->set_next_launch_fault(KG_FAULT_GLOBAL_READ_OOB, a_in.data_ptr + 512ULL + 12ULL, 88u);
        uint64_t s_chk = runner.launch_async_guarded(art, arena, oob_args, t_oob_opts);
        KG_ASSERT(s_chk != 0ULL, "Checked async Triton launch must return non-zero dctx slot");
        FaultReport batch = runner.audit_epoch_batch(arena, {s_fast, s_chk}, 0ULL);
        KG_ASSERT(!batch.is_clean() && (batch.fault_bitmap & KG_FAULT_GLOBAL_READ_OOB) != 0 &&
                      batch.first_fault_pc_id == 88u &&
                      batch.fault_detail.find("tr_in") != std::string::npos,
                  "Triton audit_epoch_batch must detect fault and diagnose tr_in");
        arena.free_all_allocations();
    }
}

} // namespace

int main() {
    return kernelguard::test::run_suite("kg_runtime_launchers_test", {
        {"sandbox_runtime_cudart_dispatch_lru_multistream_and_stats", test_sandbox_runtime_cudart_dispatch_lru_multistream_and_stats},
        {"csprng_session_token_hardening_and_circuit_breaker", test_csprng_session_token_hardening_and_circuit_breaker},
        {"host_dma_tma_async_vmm_canaries_and_driver_trust", test_host_dma_tma_async_vmm_canaries_and_driver_trust},
        {"graph_tracker_lifecycle_clones_children_orphans_and_reclamation", test_graph_tracker_lifecycle_clones_children_orphans_and_reclamation},
        {"driver_module_and_cuda_kernel_runner_cpu_contracts", test_driver_module_and_cuda_kernel_runner_cpu_contracts},
        {"triton_kernel_artifact_runner_and_verified_cubin_contracts", test_triton_kernel_artifact_runner_and_verified_cubin_contracts},
    });
}
