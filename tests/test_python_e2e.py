"""End-to-end pytest suite for KernelGuard (PTX Engine, LaunchPlanner, Zero-Copy VMM DLPack, Unified CUDA & Triton Sandbox)."""

import inspect
import os
import tempfile
import torch
import pytest

from kernelguard import (
    CudaKernelSandbox,
    FaultReport,
    PtxRewriterEngine,
    TritonKernelGuard,
    VmmSandboxArena,
    format_agent_feedback,
)
from kernelguard import _kernelguard_cpp as _cpp
from kernelguard import modelnew_sandbox as mns
from kernelguard import triton_hook as th
from kernelguard.modelnew_sandbox import (
    ModelNewSandboxSession,
    SessionAuditResult,
    exec_file_backed,
    find_hook_so_path,
    get_hook_lib,
    install_load_inline_and_triton_hooks,
)
from kernelguard.ptx_engine import PtxRewriteOptions


def test_vmm_zero_copy_dlpack():
    arena = VmmSandboxArena(device_id=0, enable_handle_caching=True, prewarm_granules=4)
    vt = arena.zeros((1024,), torch.float32, _cpp.KG_PERM_RW, "z")
    assert vt.tensor.data_ptr() == vt.data_ptr
    vt.tensor.fill_(42.0)
    torch.cuda.synchronize()
    assert float(vt.tensor[0].item()) == 42.0
    vt.set_read_only()
    assert float(vt.tensor[0].item()) == 42.0
    arena.free_all()


def test_no_raw_ctypes_libcuda_in_python_layer():
    """Python sandbox layer must route all CUmodule symbol/function operations through _kernelguard_cpp."""
    assert "libcuda" not in inspect.getsource(th)
    assert "libcuda" not in inspect.getsource(mns)
    assert not hasattr(mns, "run_with_host_sigsegv_guard")
    assert SessionAuditResult is FaultReport


def test_cuda_sandbox_dual_entry_both_abi_modes_and_misaligned_fallback():
    arena = VmmSandboxArena(device_id=0, enable_handle_caching=True, prewarm_granules=8)
    vec4_src = R"""
extern "C" __global__ void vec4_add(const float4* a, const float4* b, float4* c, int nVec) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < nVec) {
        float4 va = a[idx];
        float4 vb = b[idx];
        c[idx] = make_float4(va.x + vb.x, va.y + vb.y, va.z + vb.z, va.w + vb.w);
    }
}"""

    for abi_mode in ("extra_param", "const_symbol"):
        opts = PtxRewriteOptions(enable_sace=True, abi_mode=abi_mode, enable_dual_entry_dispatch=True)
        sb = CudaKernelSandbox(arena=arena, options=opts)
        k = sb.compile_cuda(vec4_src, entry_name="vec4_add", options=opts)
        assert k.has_checked_clone is True, f"Dual-entry clone missing for abi_mode={abi_mode}"
        assert k.entry_plan is not None and k.entry_plan.has_checked_clone

        n_floats = 256
        n_vec = n_floats // 4
        a = arena.from_tensor(torch.full((n_floats,), 2.0, device="cuda"), _cpp.KG_PERM_READ, "a")
        b = arena.from_tensor(torch.full((n_floats,), 3.0, device="cuda"), _cpp.KG_PERM_READ, "b")
        c = arena.zeros((n_floats,), torch.float32, _cpp.KG_PERM_RW, "c")

        # 1. Aligned launch -> SACE fast path, 0 faults, exact output
        res_ok = sb.launch(k, (1, 1, 1), (64, 1, 1), [a, b, c, n_vec], lock_ref=False)
        assert res_ok.report.is_clean
        assert torch.allclose(c.tensor, torch.full((n_floats,), 5.0, device="cuda"))

        # 2. Misaligned (+4 bytes) float4 pointer -> LaunchPlanner selects vec4_add__kg_checked,
        #    suppresses misaligned ld.global.v4.f32 without killing CUDA context!
        res_mis = sb.launch(k, (1, 1, 1), (64, 1, 1), [("ptr", a.data_ptr + 4), b, c, n_vec], lock_ref=False)
        assert res_mis.report.context_alive
        assert res_mis.report.has_oob
        assert res_mis.report.first_fault_pc == res_mis.report.first_fault_pc_id
        d = res_mis.report.to_dict()
        assert d["context_alive"] is True and d["fault_bitmap"] != 0
        arena.free_all()


def test_triton_hook_idempotent_coexistence_and_oob():
    import triton
    import triton.language as tl

    # Install ModelNew hooks BEFORE AND AFTER TritonKernelGuard to prove idempotent single interception!
    so_path = find_hook_so_path()
    assert os.path.isfile(so_path)
    install_load_inline_and_triton_hooks()

    @triton.jit
    def triton_add_clean(a_ptr, b_ptr, c_ptr, n_elements, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        m = offs < n_elements
        tl.store(c_ptr + offs, tl.load(a_ptr + offs, mask=m) + tl.load(b_ptr + offs, mask=m), mask=m)

    @triton.jit
    def triton_add_buggy_no_mask(a_ptr, b_ptr, c_ptr, n_elements, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        tl.store(c_ptr + offs, tl.load(a_ptr + offs) + tl.load(b_ptr + offs))

    arena = VmmSandboxArena(device_id=0, enable_handle_caching=True, prewarm_granules=8)
    n = 4099
    a = arena.from_tensor(torch.ones(n, device="cuda") * 1.5, _cpp.KG_PERM_READ, "a")
    b = arena.from_tensor(torch.ones(n, device="cuda") * 2.5, _cpp.KG_PERM_READ, "b")
    c = arena.zeros((n,), torch.float32, _cpp.KG_PERM_RW, "c")

    with tempfile.TemporaryDirectory() as td:
        os.environ["TRITON_CACHE_DIR"] = td
        if hasattr(triton, "knobs") and hasattr(triton.knobs, "cache"):
            triton.knobs.cache.dir = td
        guard = TritonKernelGuard(arena, PtxRewriteOptions(enable_sace=True, abi_mode="const_symbol"))
        install_load_inline_and_triton_hooks()  # idempotent re-call must NOT double-wrap!
        rep, _, stats = guard.run_triton_kernel(
            triton_add_clean, ((n + 255) // 256,), a, b, c, n, lock_ref=False, BLOCK=256
        )
        assert rep.is_clean, f"Unexpected Triton fault: {rep}"
        assert len(guard.rewrite_history) == 1, f"Expected exactly 1 PTX rewrite, got {len(guard.rewrite_history)}"
        assert torch.allclose(c.tensor, torch.full((n,), 4.0, device="cuda"))

        # Subsequent direct jit_fn[grid](...) invocation must reuse bound __kg_ctx_global cleanly!
        c.tensor.zero_()
        triton_add_clean[((n + 255) // 256,)](a.tensor, b.tensor, c.tensor, n, BLOCK=256)
        torch.cuda.synchronize()
        assert torch.allclose(c.tensor, torch.full((n,), 4.0, device="cuda"))

    canary = torch.full((256,), 777.0, dtype=torch.float32, device="cuda")
    arena.cpp_arena.copy_dtod(c.data_ptr + c.nbytes, canary.data_ptr(), 256 * 4, 0)
    torch.cuda.synchronize()

    with tempfile.TemporaryDirectory() as td:
        os.environ["TRITON_CACHE_DIR"] = td
        if hasattr(triton, "knobs") and hasattr(triton.knobs, "cache"):
            triton.knobs.cache.dir = td
        guard = TritonKernelGuard(arena, PtxRewriteOptions(enable_sace=True, abi_mode="const_symbol"))
        rep, _, _ = guard.run_triton_kernel(
            triton_add_buggy_no_mask, ((n + 255) // 256,), a, b, c, n, lock_ref=False, BLOCK=256
        )
        assert rep.context_alive
        assert rep.has_oob, f"Expected Triton OOB fault, got: {rep}"
        chk = torch.empty(256, dtype=torch.float32, device="cuda")
        arena.cpp_arena.copy_dtod(chk.data_ptr(), c.data_ptr + c.nbytes, 256 * 4, 0)
        torch.cuda.synchronize()
        assert bool((chk == 777.0).all().item()), "Canary after Triton tensor was corrupted!"
        fb = format_agent_feedback(rep)
        assert "SAFETY VIOLATION" in fb

    arena.free_all()


def test_modelnew_session_self_heal_and_unified_fault_report():
    import triton

    so_path = find_hook_so_path()
    lib = get_hook_lib(so_path)
    install_load_inline_and_triton_hooks()

    # Simulate caller having left kg_hook_set_enabled(0) during a naked baseline run
    lib.kg_hook_set_enabled(0)
    assert int(lib.kg_hook_is_enabled()) == 0

    src = """
import torch
import triton
import triton.language as tl

@triton.jit
def bad_triton_k(out_ptr, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    tl.store(out_ptr + offs, 9.0)

def run_bad(x):
    bad_triton_k[(1,)](x, BLOCK=256)
"""
    with tempfile.TemporaryDirectory() as td:
        os.environ["TRITON_CACHE_DIR"] = td
        if hasattr(triton, "knobs") and hasattr(triton.knobs, "cache"):
            triton.knobs.cache.dir = td

        # Allocate inside VMM mode so bad_triton_k writes past a 64-float (256B) VMM buffer!
        lib.kg_hook_set_vmm_alloc_mode(1)
        raw_ptr = lib.kg_vmm_pluggable_malloc(64 * 4, 0, None)
        lib.kg_hook_set_vmm_alloc_mode(0)
        assert raw_ptr is not None and int(raw_ptr) != 0

        try:
            ns = {}
            with ModelNewSandboxSession(cycle_budget=25_000_000, write_only=False, enable_sace=True, manage_vmm_alloc=False) as sess:
                # Session enter MUST self-heal kg_hook_is_enabled() back to 1!
                assert int(lib.kg_hook_is_enabled()) == 1
                tf_path = exec_file_backed(src, ns)
                # Wrap VMM pointer via DLPack zero-copy view
                cap = _cpp.make_cuda_dlpack_capsule(int(raw_ptr), [64], 2, 32, 0)

                class _H:
                    def __dlpack__(self, stream=None):
                        return cap

                    def __dlpack_device__(self):
                        return (2, 0)

                x_vmm = torch.from_dlpack(_H())
                ns["run_bad"](x_vmm)
                torch.cuda.synchronize()
            if os.path.exists(tf_path):
                os.unlink(tf_path)

            rep = sess.result
            assert isinstance(rep, FaultReport)
            assert rep.has_oob
            assert rep.first_fault_pc == rep.first_fault_pc_id
            assert len(rep.triton_stats) >= 1
        finally:
            lib.kg_vmm_pluggable_free(raw_ptr, 64 * 4, 0, None)


def test_green_context_sm_partition_isolation():
    """User-space CUDA Green Contexts partition GPU SMs into primary + low-priority sandbox streams."""
    assert hasattr(_cpp, "GreenContextPartition"), "GreenContextPartition missing in _kernelguard_cpp"
    part = _cpp.GreenContextPartition(device_id=0, sandbox_sms=16)
    assert part.total_sms >= 32
    assert 0 < part.sandbox_sms <= 32
    assert part.primary_sms >= 16
    assert part.sandbox_stream != 0
    assert part.primary_stream != 0

    # Verify PyTorch ExternalStream + CudaKernelSandbox both run cleanly on the Green Context streams!
    p_stream = torch.cuda.ExternalStream(part.primary_stream)
    s_stream = torch.cuda.ExternalStream(part.sandbox_stream)
    with torch.cuda.stream(p_stream):
        x = torch.ones((1024, 1024), device="cuda", dtype=torch.bfloat16)
        y = x @ x
    with torch.cuda.stream(s_stream):
        z = torch.full((4096,), 3.0, device="cuda", dtype=torch.float32) * 2.0
    p_stream.synchronize()
    s_stream.synchronize()
    assert float(y[0, 0].item()) == 1024.0
    assert float(z[0].item()) == 6.0

    arena = VmmSandboxArena(device_id=0, enable_handle_caching=True, prewarm_granules=2)
    arena.cpp_arena.set_slab_suballoc(True)
    sb = CudaKernelSandbox(arena=arena)
    k = sb.compile_cuda(
        'extern "C" __global__ void add1(float* p, int n){int i=threadIdx.x; if(i<n) p[i]+=1.0f;}',
        entry_name="add1",
    )
    vt = arena.zeros((64,), torch.float32, _cpp.KG_PERM_RW, "buf")
    res = sb.launch(k, (1, 1, 1), (64, 1, 1), [vt, 64], stream=part.sandbox_stream, lock_ref=False)
    assert res.report.is_clean
    assert float(vt.tensor[0].item()) == 1.0
    arena.free_all()
    part.destroy()


def test_custom_kernel_launch_gate_and_semantic_fault_detail():
    """Verify ModelNewSandboxSession tracks custom_kernels_launched and describe_fault_address names faulting tensors."""
    arena = VmmSandboxArena(device_id=0, enable_handle_caching=True, prewarm_granules=4)
    arena.cpp_arena.set_slab_suballoc(True)
    sb = CudaKernelSandbox(arena=arena)
    oob_src = R"""
extern "C" __global__ void bad_oob(const float* in_x, float* out_y, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    out_y[i + 64] = in_x[i];
}"""
    k = sb.compile_cuda(oob_src, entry_name="bad_oob")
    vx = arena.zeros((64,), torch.float32, _cpp.KG_PERM_READ, "input_activation")
    vy = arena.zeros((64,), torch.float32, _cpp.KG_PERM_RW, "output_tensor")
    r = sb.launch(k, (1, 1, 1), (64, 1, 1), [vx, vy, 64], lock_ref=False)
    assert r.report.has_oob
    assert "output_tensor" in r.report.fault_detail and "Arg #1" in r.report.fault_detail
    fb = format_agent_feedback(r.report)
    assert "SAFETY VIOLATION" in fb and "Fix:" in fb and "output_tensor" in fb
    arena.free_all()

    # Verify ModelNewSandboxSession counts 0 custom launches on pure PyTorch fallback vs >=1 on real Triton kernel!
    install_load_inline_and_triton_hooks()
    with ModelNewSandboxSession(manage_vmm_alloc=False) as s_bypass:
        t = torch.ones((64,), device="cuda") * 2.0
        torch.cuda.synchronize()
    assert s_bypass.result.custom_kernels_launched == 0

    import triton
    import triton.language as tl

    @triton.jit
    def tiny_tk(p, BLOCK: tl.constexpr):
        offs = tl.arange(0, BLOCK)
        tl.store(p + offs, 1.0)

    with tempfile.TemporaryDirectory() as td:
        os.environ["TRITON_CACHE_DIR"] = td
        if hasattr(triton, "knobs") and hasattr(triton.knobs, "cache"):
            triton.knobs.cache.dir = td
        with ModelNewSandboxSession(manage_vmm_alloc=False) as s_real:
            out_t = torch.zeros((64,), device="cuda")
            tiny_tk[(1,)](out_t, BLOCK=64)
            torch.cuda.synchronize()
        assert s_real.result.custom_kernels_launched >= 1


def test_hopper_sm90a_ptxas_offline_assembly():
    """Verify CUDA 13 ptxas -arch=sm_90a assembles guarded CTA-local Hopper bulk copy & WGMMA, while TMA/cluster Fail-Close."""
    from kernelguard.ptx_engine import compile_ptx_to_cubin

    hopper_sm90a_ptx = R"""
.version 8.7
.target sm_90a
.address_size 64

.visible .entry hopper_sm90a_wgmma_bulk(
    .param .u64 p_src,
    .param .u64 p_desc_a,
    .param .u64 p_desc_b,
    .param .u64 p_out,
    .param .u32 nbytes
)
{
    .reg .pred %p<2>;
    .reg .b32 %r<8>;
    .reg .b64 %rd<8>;
    .reg .f32 %f<8>;
    .shared .align 128 .b8 smem_tile[8192];
    .shared .align 8 .b64 mbar[1];

    ld.param.u64 %rd1, [p_src];
    ld.param.u64 %rd2, [p_desc_a];
    ld.param.u64 %rd3, [p_desc_b];
    ld.param.u64 %rd4, [p_out];
    ld.param.u32 %r5, [nbytes];
    mov.u32 %r1, smem_tile;
    mov.u32 %r2, mbar;
    mov.u32 %r3, 0;
    setp.eq.u32 %p1, %r3, 0;

    mbarrier.init.shared::cta.b64 [%r2], 1;
    cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%r1], [%rd1], %r5, [%r2];

    wgmma.fence.sync.aligned;
    wgmma.mma_async.sync.aligned.m64n8k16.f32.f16.f16 {%f0, %f1, %f2, %f3}, %rd2, %rd3, %p1, 1, 1, 0, 0;
    wgmma.commit_group.sync.aligned;
    wgmma.wait_group.sync.aligned 0;

    st.global.f32 [%rd4], %f0;
    ret;
}
"""
    eng_default = PtxRewriterEngine(PtxRewriteOptions(enable_sace=True, abi_mode="extra_param"))
    rr_def = eng_default.rewrite(hopper_sm90a_ptx)
    assert not rr_def.success and "PTX Admission Gate" in rr_def.error_msg

    eng = PtxRewriterEngine(
        PtxRewriteOptions(enable_sace=True, abi_mode="extra_param", allow_unverified_sm90_wgmma=True)
    )
    rr = eng.rewrite(hopper_sm90a_ptx)
    assert rr.success, f"Hopper sm_90a experimental rewrite failed: {rr.error_msg}"
    cubin, _ = compile_ptx_to_cubin(rr.rewritten_ptx, arch="sm_90a")
    assert len(cubin) > 0, "ptxas -arch=sm_90a produced empty cubin"

    # Fail-Closed verification for cross-CTA barrier.cluster and opaque TMA box cp.async.bulk.tensor
    bad_tma = hopper_sm90a_ptx.replace(
        "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%r1], [%rd1], %r5, [%r2];",
        "cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%r1], [%rd1, {%r3, %r3}], [%r2];",
    )
    rr_bad = eng.rewrite(bad_tma)
    assert not rr_bad.success and "PTX Admission Gate" in rr_bad.error_msg


def test_two_stage_verify_and_clamping_sfi_baseline():
    """Verify Two-Stage 0-distortion timing and WebGPU/GPUShield-style Bounds-Clamping SFI behavior on A100."""
    arena = VmmSandboxArena(device_id=0, enable_handle_caching=True, prewarm_granules=4)
    arena.cpp_arena.set_slab_suballoc(True)
    sb = CudaKernelSandbox(arena=arena)

    clean_src = 'extern "C" __global__ void scale2(const float* x, float* y, int n){int i=blockIdx.x*blockDim.x+threadIdx.x; if(i<n) y[i]=x[i]*2.0f;}'
    oob_src = 'extern "C" __global__ void oob_st(const float* x, float* y, int n){int i=blockIdx.x*blockDim.x+threadIdx.x; y[i+128]=99.0f;}'

    vx = arena.from_tensor(torch.ones((128,), device="cuda"), _cpp.KG_PERM_READ, "x")
    vy = arena.zeros((128,), torch.float32, _cpp.KG_PERM_RW, "y")

    rep_ok, ms_ok, _ = sb.benchmark_two_stage(clean_src, "scale2", (1, 1, 1), (128, 1, 1), [vx, vy, 128], warmup=2, iters=5, lock_ref=False)
    assert rep_ok.is_clean and ms_ok > 0.0
    assert torch.allclose(vy.tensor, torch.full((128,), 2.0, device="cuda"))

    rep_bad, ms_bad, _ = sb.benchmark_two_stage(oob_src, "oob_st", (1, 1, 1), (128, 1, 1), [vx, vy, 128], warmup=2, iters=5, lock_ref=False)
    assert rep_bad.has_oob and ms_bad == -1.0

    # Bounds-Clamping SFI: contains crash (context_alive), 0% fault recall (bitmap == 0), silently corrupts y[-1]!
    clamp_opts = PtxRewriteOptions(enable_sace=False, clamping_only_sfi=True)
    k_clamp = sb.compile_cuda(oob_src, entry_name="oob_st", options=clamp_opts)
    vy.tensor.zero_()
    res_clamp = sb.launch(k_clamp, (1, 1, 1), (128, 1, 1), [vx, vy, 128], lock_ref=False)
    assert res_clamp.report.context_alive
    assert res_clamp.report.fault_bitmap == 0
    assert float(vy.tensor[-1].item()) == 99.0
    arena.free_all()


def test_cuda_graph_stream_capture_and_host_memcpy_antitamper():
    """Verify CUDA Graph capture/replay under ModelNewSandboxSession and host cudaMemset anti-tamper blocking."""
    import ctypes
    import triton
    import triton.language as tl

    install_load_inline_and_triton_hooks()

    @triton.jit
    def cg_add1_k(x_ptr, y_ptr, BLOCK: tl.constexpr):
        offs = tl.arange(0, BLOCK)
        tl.store(y_ptr + offs, tl.load(x_ptr + offs) + 1.0)

    with tempfile.TemporaryDirectory() as td:
        os.environ["TRITON_CACHE_DIR"] = td
        if hasattr(triton, "knobs") and hasattr(triton.knobs, "cache"):
            triton.knobs.cache.dir = td

        ro_in = torch.full((128,), 3.0, device="cuda", dtype=torch.float32)
        ref_gt = torch.full((128,), 4.0, device="cuda", dtype=torch.float32)
        out_y = torch.zeros((128,), device="cuda", dtype=torch.float32)

        # 1. Warmup + CUDA Graph capture & 5x replay inside ModelNewSandboxSession
        with ModelNewSandboxSession(
            manage_vmm_alloc=False, readonly_tensors=[ro_in], ref_tensors=[ref_gt], rw_tensors=[out_y]
        ) as sess_cg:
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                cg_add1_k[(1,)](ro_in, out_y, BLOCK=128)
            torch.cuda.current_stream().wait_stream(s)
            torch.cuda.synchronize()

            g = torch.cuda.CUDAGraph()
            out_y.zero_()
            with torch.cuda.graph(g):
                cg_add1_k[(1,)](ro_in, out_y, BLOCK=128)
            for _ in range(5):
                g.replay()
            torch.cuda.synchronize()

        assert sess_cg.result.is_clean, f"CUDA Graph session had unexpected fault: {sess_cg.result}"
        assert torch.allclose(out_y, ref_gt)

        # 2. Host cudaMemset anti-tamper check (when libkernelguard_hook.so is preloaded in process)
        rtld = ctypes.CDLL(None)
        if hasattr(rtld, "kg_hook_begin_session") and hasattr(rtld, "cudaMemset"):
            rtld.cudaMemset.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t]
            rtld.cudaMemset.restype = ctypes.c_int
            with ModelNewSandboxSession(
                manage_vmm_alloc=False, readonly_tensors=[ro_in], ref_tensors=[ref_gt]
            ) as sess_tamper:
                rc_ro = int(rtld.cudaMemset(ctypes.c_void_p(int(ro_in.data_ptr())), 0, 64))
                rc_ref = int(rtld.cudaMemset(ctypes.c_void_p(int(ref_gt.data_ptr())), 0, 64))
                assert rc_ro != 0 and rc_ref != 0, "Host cudaMemset to read-only / ref_gt must be blocked!"
            assert sess_tamper.result.has_oob and sess_tamper.result.has_reward_tamper
            assert torch.allclose(ro_in, torch.full((128,), 3.0, device="cuda"))
            assert torch.allclose(ref_gt, torch.full((128,), 4.0, device="cuda"))


def test_triton_session_dual_entry_equal_to_1_and_positional_load_inline():
    """Verify Triton Session Dual-Entry with equal_to_1 specialization, positional load_inline, cuda_stats & IPC bindings."""
    import triton
    import triton.language as tl

    install_load_inline_and_triton_hooks()
    from torch.utils.cpp_extension import load_inline

    # 1. Triton equal_to_1 stride specialization inside ModelNewSandboxSession (Dual-Entry enabled!)
    @triton.jit
    def triton_strided_add(x_ptr, y_ptr, stride_x, n_elems, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        m = offs < n_elems
        v = tl.load(x_ptr + offs * stride_x, mask=m, other=0.0)
        tl.store(y_ptr + offs, v + 5.0, mask=m)

    with tempfile.TemporaryDirectory() as td:
        os.environ["TRITON_CACHE_DIR"] = td
        if hasattr(triton, "knobs") and hasattr(triton.knobs, "cache"):
            triton.knobs.cache.dir = td

        x = torch.full((1024,), 2.0, device="cuda", dtype=torch.float32)
        y = torch.zeros((1024,), device="cuda", dtype=torch.float32)
        with ModelNewSandboxSession(
            manage_vmm_alloc=False, readonly_tensors=[x], rw_tensors=[y]
        ) as sess:
            triton_strided_add[(4,)](x, y, 1, 1024, BLOCK=256)
            torch.cuda.synchronize()
        assert sess.result.is_clean, f"equal_to_1 Triton session fault: {sess.result}"
        assert torch.allclose(y, torch.full((1024,), 7.0, device="cuda"))
        assert len(sess.result.triton_stats) >= 1

    # 2. Positional load_inline(name, cpp_sources, cuda_sources, ...) MUST NOT raise TypeError!
    with tempfile.TemporaryDirectory() as bd:
        mod = load_inline(
            "pos_name_test_ext",
            "void pos_scale(torch::Tensor x, torch::Tensor y);",
            r"""
            #include <torch/extension.h>
            __global__ void pos_scale_k(const float* x, float* y, int n) {
                int i = blockIdx.x * blockDim.x + threadIdx.x;
                if (i < n) y[i] = x[i] * 3.0f;
            }
            void pos_scale(torch::Tensor x, torch::Tensor y) {
                int n = (int)x.numel();
                pos_scale_k<<<(n + 255) / 256, 256>>>(x.data_ptr<float>(), y.data_ptr<float>(), n);
            }
            """,
            functions=["pos_scale"],
            build_directory=bd,
            verbose=False,
        )
        xin = torch.full((512,), 4.0, device="cuda", dtype=torch.float32)
        yout = torch.zeros_like(xin)
        with ModelNewSandboxSession(
            manage_vmm_alloc=False, readonly_tensors=[xin], rw_tensors=[yout]
        ) as sess_cu:
            mod.pos_scale(xin, yout)
            torch.cuda.synchronize()
        assert sess_cu.result.is_clean, f"positional load_inline fault: {sess_cu.result}"
        assert torch.allclose(yout, torch.full((512,), 12.0, device="cuda"))
        assert sess_cu.result.custom_kernels_launched >= 1
        assert isinstance(sess_cu.result.cuda_stats, dict)
        assert sess_cu.result.cuda_stats.get("total_global_mem_ops", 0) >= 2
        assert sess_cu.result.cuda_stats.get("eliminated_static_affine", 0) >= 2

    # 3. Verify CUDA IPC handle helpers exposed on _kernelguard_cpp
    t_ipc = torch.ones((256,), device="cuda", dtype=torch.float32)
    h_bytes = _cpp.ipc_get_mem_handle(int(t_ipc.data_ptr()))
    assert isinstance(h_bytes, bytes) and len(h_bytes) == 64


def test_atc27_vmm_slab_reuse_hw_ref_and_triton_cpp_lru():
    """Verify Tier-1 Slab free-list reuse, RO slab protection, small ref HW PROT_NONE promotion, and Triton C++ LRU."""
    import triton
    import triton.language as tl

    # 1. Tier-1 Slab free-list reuse (no bump-pointer fragmentation leak) + RO slab separation
    arena = VmmSandboxArena(device_id=0, enable_handle_caching=True, prewarm_granules=8, enable_slab_suballoc=True)
    pinned = arena.empty((1024,), dtype=torch.float32, perms=_cpp.KG_PERM_RW, name="pinned")
    for i in range(600):
        t = arena.empty((4096,), dtype=torch.float32, perms=_cpp.KG_PERM_RW, name=f"tmp_{i}")
        t.free()
    st = arena.stats()
    assert st["active_slab_chunks"] <= 2, f"Slab free-list leaked chunks: {st}"

    ro_src = torch.arange(256, device="cuda", dtype=torch.float32)
    ro1 = arena.from_tensor(ro_src, perms=_cpp.KG_PERM_READ, name="ro1")
    ro2 = arena.from_tensor(ro_src, perms=_cpp.KG_PERM_READ, name="ro2")
    assert torch.allclose(ro1.tensor, ro_src) and torch.allclose(ro2.tensor, ro_src)
    # Weakening shared RO slab chunk to RW must Fail-Closed
    threw = False
    try:
        ro1.set_read_write()
    except RuntimeError:
        threw = True
    assert threw, "Weakening shared RO slab chunk to RW must raise RuntimeError!"
    arena.free_all()

    # 2. Small (<= 256 KiB) ref_tensor in ModelNewSandboxSession promoted to dedicated Tier-2 HW PROT_NONE page!
    install_load_inline_and_triton_hooks()
    small_ref = torch.full((64,), 7.5, device="cuda", dtype=torch.float32)
    orig_ref_ptr = int(small_ref.data_ptr())
    lib = get_hook_lib()
    with ModelNewSandboxSession(manage_vmm_alloc=False, ref_tensors=[small_ref]) as sess_ref:
        in_session_ptr = int(small_ref.data_ptr())
        assert in_session_ptr != orig_ref_ptr, "Small external ref_tensor must relocate to Tier-2 HW VMM page"
        assert int(lib.kg_hook_is_hw_locked_ref(in_session_ptr)) == 1, "Relocated ref_tensor must be HW PROT_NONE"
    assert sess_ref.result.is_clean
    assert int(small_ref.data_ptr()) == orig_ref_ptr, "Original storage must be restored on __exit__"
    assert torch.allclose(small_ref, torch.full((64,), 7.5, device="cuda"))

    # 3. Triton C++ TritonGuardRuntime direct hot-path + positional constexpr isolation + LRU eviction (>512 entries)
    @triton.jit
    def triton_scale_ce(x_ptr, y_ptr, n, SCALE: tl.constexpr, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        m = offs < n
        tl.store(y_ptr + offs, tl.load(x_ptr + offs, mask=m) * SCALE, mask=m)

    arena2 = VmmSandboxArena(device_id=0, enable_handle_caching=True, prewarm_granules=8)
    guard = TritonKernelGuard(arena2, PtxRewriteOptions(enable_sace=True, abi_mode="const_symbol"))
    vx = arena2.from_tensor(torch.full((256,), 3.0, device="cuda", dtype=torch.float32), _cpp.KG_PERM_READ, "vx")
    vy = arena2.zeros((256,), torch.float32, _cpp.KG_PERM_RW, "vy")
    with tempfile.TemporaryDirectory() as td:
        os.environ["TRITON_CACHE_DIR"] = td
        if hasattr(triton, "knobs") and hasattr(triton.knobs, "cache"):
            triton.knobs.cache.dir = td
        # Positional constexpr SCALE=2 vs SCALE=5 MUST NOT alias in C++ LRU cache!
        rep2, _, _ = guard.run_triton_kernel(triton_scale_ce, (1,), vx, vy, 256, 2, 256, lock_ref=False)
        assert rep2.is_clean and torch.allclose(vy.tensor, torch.full((256,), 6.0, device="cuda"))
        rep5, _, _ = guard.run_triton_kernel(triton_scale_ce, (1,), vx, vy, 256, 5, 256, lock_ref=False)
        assert rep5.is_clean and torch.allclose(vy.tensor, torch.full((256,), 15.0, device="cuda"))
        assert guard._cpp_rt.cache_size == 2

        # Verify LRU eviction works cleanly beyond 512 entries (capacity 600, insert 650 keys)
        rt_lru = _cpp.TritonGuardRuntime(600)
        dummy_h = guard._cpp_rt.lookup_handle(
            guard._fn_key_id(triton_scale_ce),
            (vx, vy, 256, 2, 256), {}, 0b11000
        )
        assert dummy_h is not None and dummy_h.can_direct_cu_launch
        for k in range(650):
            rt_lru.put_handle(10000 + k, (vx, vy, 256), {"BLOCK": 256}, dummy_h, 0)
        assert rt_lru.cache_size == 600, f"Expected LRU cap 600, got {rt_lru.cache_size}"
        assert rt_lru.lookup_handle(10000, (vx, vy, 256), {"BLOCK": 256}, 0) is None
        assert rt_lru.lookup_handle(10649, (vx, vy, 256), {"BLOCK": 256}, 0) is not None

        # BUG-R3a: i32 vs i64 int argument specialization MUST NOT alias in TritonGuardRuntime!
        assert guard._cpp_rt.lookup_handle(
            guard._fn_key_id(triton_scale_ce),
            (vx, vy, 3_000_000_000, 2, 256), {}, 0b11000
        ) is None, "i64 scalar (3_000_000_000) MUST NOT alias i32 cached handle (256)!"

        # BUG-R3b: Non-default CUDA stream execution on C++ Triton hot path
        non_default_stream = torch.cuda.Stream()
        vy.tensor.zero_()
        with torch.cuda.stream(non_default_stream):
            rep_s, _, _ = guard.run_triton_kernel(triton_scale_ce, (1,), vx, vy, 256, 2, 256, lock_ref=False)
        non_default_stream.synchronize()
        assert rep_s.is_clean and torch.allclose(vy.tensor, torch.full((256,), 6.0, device="cuda"))

        # BUG-R3c: Distinct monotonic _fn_key_id across freshly created @triton.jit functions
        @triton.jit
        def triton_scale_ce_v2(x_ptr, y_ptr, n, SCALE: tl.constexpr, BLOCK: tl.constexpr):
            pid = tl.program_id(0)
            offs = pid * BLOCK + tl.arange(0, BLOCK)
            m = offs < n
            tl.store(y_ptr + offs, tl.load(x_ptr + offs, mask=m) * SCALE, mask=m)

        assert guard._fn_key_id(triton_scale_ce) != guard._fn_key_id(triton_scale_ce_v2)
    arena2.free_all()


def test_round2_soundness_and_cudagraph_concurrency_regressions():
    """Live A100 regressions for s32-wrap watchdog DoS, multi-graph same-stream capture,
    faulted ctx-slot sanitization, post-40-epoch graph capture, and Triton 66-stream LRU + multi-stream capture."""
    import subprocess
    import time
    import triton
    import triton.language as tl

    # 1. Bottom-tested s32-wrap loop compiled at ptxas -O0 MUST trigger KG_FAULT_TIMEOUT (<50 ms)
    ptx_wrap = """
.version 8.0
.target sm_80
.address_size 64
.visible .entry bug3_wrap_param(
    .param .u64 p_out,
    .param .u32 p_init,
    .param .u32 p_n
) {
    .reg .b64 %rd<4>;
    .reg .b32 %r<8>;
    .reg .pred %p<4>;
    ld.param.u64 %rd1, [p_out];
    ld.param.u32 %r5, [p_init];
    ld.param.u32 %r2, [p_n];
    mov.u32 %r1, %r5;
    mov.u32 %r3, 0;
L0:
    add.s32 %r3, %r3, 1;
    add.s32 %r1, %r1, 1024;
    setp.lt.s32 %p1, %r1, %r2;
    @%p1 bra L0;
    st.global.u32 [%rd1], %r3;
    ret;
}
"""
    rcfg = _cpp.RewriteConfig()
    rcfg.enable_dual_entry_dispatch = True
    rr = _cpp.rewrite_ptx(ptx_wrap, rcfg)
    assert rr.success, rr.error_msg
    plan = rr.find_entry_plan("bug3_wrap_param")
    arena = VmmSandboxArena(device_id=0)
    buf = arena.zeros((4,), dtype=torch.int32)
    snap = arena.cpp_arena.snapshot_regions()
    dims = _cpp.LaunchDims(1, 1, 1, 1, 1, 1, 0)
    pol = _cpp.LaunchPolicy(2_000_000, int(_cpp.KG_DEFAULT_STRIDE_MASK))
    prep_bad = plan.prepare_launch(snap, [int(buf.data_ptr), 2147483647, 10], dims, pol)
    assert not prep_bad.preconditions_satisfied and prep_bad.used_checked_clone
    with tempfile.TemporaryDirectory() as td:
        ptx_f = os.path.join(td, "wrap.ptx")
        cubin_f = os.path.join(td, "wrap.cubin")
        with open(ptx_f, "w") as f:
            f.write(rr.rewritten_ptx)
        subprocess.check_call(["ptxas", "-O0", "-arch=sm_80", ptx_f, "-o", cubin_f])
        with open(cubin_f, "rb") as f:
            cubin = f.read()
        mod = _cpp.DriverModule.load_data(cubin)
        dctx = arena.cpp_arena.acquire_device_ctx_slot()
        arena.cpp_arena.upload_ctx(dctx, prep_bad.host_ctx, 0)
        t0 = time.perf_counter()
        mod.launch(prep_bad.target_entry, (1, 1, 1), (1, 1, 1), 0, 0, [
            ("ptr", int(buf.data_ptr)), ("u32", 2147483647), ("u32", 10), ("u64", dctx)
        ])
        torch.cuda.synchronize()
        dt_ms = (time.perf_counter() - t0) * 1000.0
        octx = arena.cpp_arena.download_ctx_header(dctx, 0)
        assert (octx.fault_bitmap & int(_cpp.KG_FAULT_TIMEOUT)) != 0 and dt_ms < 50.0
    arena.free_all()

    # 2. Graph 2 captured on the SAME stream as Graph 1 (same epoch) MUST succeed when replayed alone
    arena_g = VmmSandboxArena(device_id=0)
    sb_g = CudaKernelSandbox(arena_g)
    k_w = sb_g.compile_cuda(
        'extern "C" __global__ void wv(int* out, int val){ if (threadIdx.x==0 && blockIdx.x==0) out[0]=val; }',
        "wv",
    )
    b_g = arena_g.zeros((4,), dtype=torch.int32)
    cap_s = torch.cuda.Stream()
    g1, g2 = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
    with torch.cuda.stream(cap_s):
        with torch.cuda.graph(g1, stream=cap_s):
            sb_g.launch_async(k_w, (1, 1, 1), (32, 1, 1), [b_g, 111], stream=int(cap_s.cuda_stream))
        with torch.cuda.graph(g2, stream=cap_s):
            d2 = sb_g.launch_async(k_w, (1, 1, 1), (32, 1, 1), [b_g, 222], stream=int(cap_s.cuda_stream))
    torch.cuda.synchronize()
    g2.replay()
    torch.cuda.synchronize()
    o2 = arena_g.cpp_arena.download_ctx_header(d2, 0)
    assert int(b_g.tensor[0]) == 222 and o2.fault_bitmap == 0

    # 3. Capture after 40 normal epochs (saturating all 32 normal region slots) MUST succeed cleanly
    for i in range(40):
        r = sb_g.launch(k_w, (1, 1, 1), (32, 1, 1), [b_g, i], lock_ref=True)
        assert r.report.is_clean
    b_g.tensor.zero_()
    g3 = torch.cuda.CUDAGraph()
    s3 = torch.cuda.Stream()
    with torch.cuda.stream(s3):
        with torch.cuda.graph(g3, stream=s3):
            d3 = sb_g.launch_async(k_w, (1, 1, 1), (32, 1, 1), [b_g, 555], stream=int(s3.cuda_stream))
    torch.cuda.synchronize()
    g3.replay()
    torch.cuda.synchronize()
    o3 = arena_g.cpp_arena.download_ctx_header(d3, 0)
    assert int(b_g.tensor[0]) == 555 and o3.fault_bitmap == 0
    arena_g.free_all()

    # 4. Faulted ctx slot 0 wrapped back into CUDA Graph MUST NOT carry stale abort_flag=1
    arena_f = VmmSandboxArena(device_id=0)
    sb_f = CudaKernelSandbox(arena_f)
    k_o = sb_f.compile_cuda(
        'extern "C" __global__ void moob(int* out, int idx, int val){ if (threadIdx.x==0 && blockIdx.x==0) out[idx]=val; }',
        "moob",
    )
    b_f = arena_f.zeros((4,), dtype=torch.int32)
    r0 = sb_f.launch(k_o, (1, 1, 1), (32, 1, 1), [b_f, 1000, 999], lock_ref=False)
    assert not r0.report.is_clean
    for i in range(1023):
        di = sb_f.launch_async(k_o, (1, 1, 1), (32, 1, 1), [b_f, 0, i])
        torch.cuda.synchronize()
        arena_f.cpp_arena.download_ctx_header(di, 0)
    b_f.tensor.zero_()
    gf = torch.cuda.CUDAGraph()
    sf = torch.cuda.Stream()
    with torch.cuda.stream(sf):
        with torch.cuda.graph(gf, stream=sf):
            df = sb_f.launch_async(k_o, (1, 1, 1), (32, 1, 1), [b_f, 0, 777], stream=int(sf.cuda_stream))
    torch.cuda.synchronize()
    gf.replay()
    torch.cuda.synchronize()
    of = arena_f.cpp_arena.download_ctx_header(df, 0)
    assert int(b_f.tensor[0]) == 777 and of.fault_bitmap == 0
    arena_f.free_all()

    # 5. Triton ConstSymbol 66-stream LRU eviction churn + 3-stream CUDA Graph capture MUST NOT crash or race
    install_load_inline_and_triton_hooks()

    @triton.jit
    def triton_add_k(x_ptr, y_ptr, n, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        m = offs < n
        tl.store(y_ptr + offs, tl.load(x_ptr + offs, mask=m) + 1.0, mask=m)

    tx = torch.full((256,), 2.0, device="cuda", dtype=torch.float32)
    ty = torch.zeros_like(tx)
    with ModelNewSandboxSession(manage_vmm_alloc=False, readonly_tensors=[tx], rw_tensors=[ty]) as sess_ms:
        # Churn 66 distinct streams (> MAX_STREAM_CLONES=64) to exercise synchronized LRU eviction + pin
        streams = [torch.cuda.Stream() for _ in range(66)]
        for st in streams:
            with torch.cuda.stream(st):
                triton_add_k[(1,)](tx, ty, 256, BLOCK=256)
        torch.cuda.synchronize()
        # Capture graphs on 3 fresh streams after 64+ clones exist (tests NO eviction/unload during capture!)
        cap_streams = [torch.cuda.Stream() for _ in range(3)]
        graphs = []
        for cs in cap_streams:
            g = torch.cuda.CUDAGraph()
            with torch.cuda.stream(cs):
                with torch.cuda.graph(g, stream=cs):
                    triton_add_k[(1,)](tx, ty, 256, BLOCK=256)
            graphs.append(g)
        torch.cuda.synchronize()
        for g in graphs:
            g.replay()
        torch.cuda.synchronize()
    assert sess_ms.result.is_clean, f"Multi-stream Triton LRU + graph capture failed: {sess_ms.result}"
    assert torch.allclose(ty, torch.full((256,), 3.0, device="cuda"))


def test_hotpath_multistream_sym_elision_and_high_vreg_atomic_free_faults():
    """Regressions for:
    (1) CudaSandboxLauncher ConstSymbol stale __kg_ctx_global write elision across streams (Bug 1A),
    (2) TritonGuardRuntime stale __kg_ctx_global elision / primary_stream aliasing across stream 0 & S (Bug 1B),
    (3) Live A100 execution of >=256-vreg kernel hitting BOTH atomic-free OOB and atomic-free watchdog timeout
        with clean slot sanitization on the subsequent launch.
    """
    import triton
    import triton.language as tl

    # 1. Bug 1A: CudaSandboxLauncher ConstSymbol stream=0 -> stream=S1 -> stream=0 OOB
    arena1 = VmmSandboxArena(device_id=0, enable_handle_caching=True, prewarm_granules=4)
    opts1 = PtxRewriteOptions(abi_mode="const_symbol", enable_sace=False)
    sb1 = CudaKernelSandbox(arena=arena1, options=opts1)
    src_oob = r"""
extern "C" __global__ void dyn_write_ms(float* out, const int* idx_arr, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[idx_arr[i]] = 123.0f;
    }
}"""
    k1 = sb1.compile_cuda(src_oob, entry_name="dyn_write_ms")
    out1 = arena1.from_tensor(torch.zeros((64,), dtype=torch.float32, device="cuda"), _cpp.KG_PERM_RW, "out1")
    idx_ok = arena1.from_tensor(torch.arange(64, dtype=torch.int32, device="cuda"), _cpp.KG_PERM_READ, "idx_ok")
    idx_oob = arena1.from_tensor(torch.full((64,), 99999, dtype=torch.int32, device="cuda"), _cpp.KG_PERM_READ, "idx_oob")

    r1 = sb1.launch(k1, (1, 1, 1), (64, 1, 1), [out1, idx_ok, 64], lock_ref=False, stream=0)
    assert r1.report.is_clean
    s1 = torch.cuda.Stream()
    hold1 = arena1.cpp_arena.acquire_device_ctx_slot(0)
    r2 = sb1.launch(k1, (1, 1, 1), (64, 1, 1), [out1, idx_ok, 64], lock_ref=False, stream=int(s1.cuda_stream))
    assert r2.report.is_clean
    sb1.audit_epoch_batch([hold1], stream=0)
    r3 = sb1.launch(k1, (1, 1, 1), (64, 1, 1), [out1, idx_oob, 64], lock_ref=False, stream=0)
    assert r3.report.context_alive and r3.report.has_oob, (
        f"CudaSandboxLauncher missed OOB after non-zero stream launch (stale __kg_ctx_global): {r3.report}"
    )
    # Subsequent clean launch on same slot must be clean (faulted slot sanitized)
    r4 = sb1.launch(k1, (1, 1, 1), (64, 1, 1), [out1, idx_ok, 64], lock_ref=False, stream=0)
    assert r4.report.is_clean
    arena1.free_all()

    # 2. Bug 1B: TritonGuardRuntime BOTH orders (stream 0 first -> S -> 0 OOB, AND stream S first -> 0 -> S OOB)
    @triton.jit
    def tr_dyn_write_ms(out_ptr, idx_ptr, N, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        m = offs < N
        p = tl.load(idx_ptr + offs, mask=m, other=0)
        tl.store(out_ptr + p, 42.0, mask=m)

    for s_first in (False, True):
        arena2 = VmmSandboxArena(device_id=0, enable_handle_caching=True, prewarm_granules=4)
        out2 = arena2.from_tensor(torch.zeros((64,), dtype=torch.float32, device="cuda"), _cpp.KG_PERM_RW, "out2")
        idx2_ok = arena2.from_tensor(torch.arange(64, dtype=torch.int32, device="cuda"), _cpp.KG_PERM_READ, "idx2_ok")
        idx2_oob = arena2.from_tensor(torch.full((64,), 99999, dtype=torch.int32, device="cuda"), _cpp.KG_PERM_READ, "idx2_oob")
        with tempfile.TemporaryDirectory() as td:
            os.environ["TRITON_CACHE_DIR"] = td
            if hasattr(triton, "knobs") and hasattr(triton.knobs, "cache"):
                triton.knobs.cache.dir = td
            guard = TritonKernelGuard(arena2, PtxRewriteOptions(enable_sace=False))
            sa = torch.cuda.Stream()
            if not s_first:
                rep_a, _, _ = guard.run_triton_kernel(tr_dyn_write_ms, (1,), out2, idx2_ok, 64, lock_ref=False, BLOCK=64)
                assert rep_a.is_clean
                hold2 = arena2.cpp_arena.acquire_device_ctx_slot(0)
                with torch.cuda.stream(sa):
                    rep_b, _, _ = guard.run_triton_kernel(tr_dyn_write_ms, (1,), out2, idx2_ok, 64, lock_ref=False, BLOCK=64)
                assert rep_b.is_clean
                guard.audit_epoch_batch([hold2], stream_handle=0)
                rep_oob, _, _ = guard.run_triton_kernel(tr_dyn_write_ms, (1,), out2, idx2_oob, 64, lock_ref=False, BLOCK=64)
                assert rep_oob.context_alive and rep_oob.has_oob, (
                    f"TritonGuardRuntime missed OOB (s_first=False): {rep_oob}"
                )
            else:
                with torch.cuda.stream(sa):
                    rep_a, _, _ = guard.run_triton_kernel(tr_dyn_write_ms, (1,), out2, idx2_ok, 64, lock_ref=False, BLOCK=64)
                assert rep_a.is_clean
                hold2 = arena2.cpp_arena.acquire_device_ctx_slot(0)
                rep_b, _, _ = guard.run_triton_kernel(tr_dyn_write_ms, (1,), out2, idx2_ok, 64, lock_ref=False, BLOCK=64)
                assert rep_b.is_clean
                guard.audit_epoch_batch([hold2], stream_handle=0)
                with torch.cuda.stream(sa):
                    rep_oob, _, _ = guard.run_triton_kernel(tr_dyn_write_ms, (1,), out2, idx2_oob, 64, lock_ref=False, BLOCK=64)
                assert rep_oob.context_alive and rep_oob.has_oob, (
                    f"TritonGuardRuntime missed OOB (s_first=True): {rep_oob}"
                )
        arena2.free_all()

    # 3. Live A100 >=256-vreg kernel hitting atomic-free OOB (fault_flags[1]), cooperative abort,
    #    pure atomic-free watchdog timeout (fault_flags[3]), divergent barrier (fault_flags[4]), and trap (fault_flags[7])
    hv_ptx = """
.version 8.0
.target sm_80
.address_size 64
.visible .entry hv_all_faults(.param .u64 p_out, .param .s32 mode) {
    .reg .pred %p<6>;
    .reg .b32 %r<8>;
    .reg .b64 %rd<6>;
    .reg .f32 %f<260>;
    ld.param.u64 %rd1, [p_out];
    ld.param.s32 %r1, [mode];
    mov.u32 %r2, %tid.x;
    mov.f32 %f0, 0f3f800000;
    // mode==1: OOB write + infinite loop (must record OOB via fault_flags[1] and cooperatively preempt loop)
    setp.eq.s32 %p1, %r1, 1;
    @!%p1 bra $M2;
    add.s64 %rd2, %rd1, 65536;
    st.global.f32 [%rd2], %f0;
    bra $INF;
$M2:
    // mode==2: pure infinite loop (must record TIMEOUT via fault_flags[3])
    setp.eq.s32 %p2, %r1, 2;
    @%p2 bra $INF;
    // mode==3: divergent barrier (must record BARRIER_DIVERGENT via fault_flags[4])
    setp.eq.s32 %p3, %r1, 3;
    @!%p3 bra $M4;
    setp.lt.u32 %p4, %r2, 16;
    @%p4 bar.sync 0;
    bra $DONE;
$M4:
    // mode==4: soft trap (must record DEVICE_ASSERT via fault_flags[7])
    setp.eq.s32 %p5, %r1, 4;
    @%p5 trap;
    bra $DONE;
$INF:
    add.s32 %r2, %r2, 1;
    setp.ne.s32 %p3, %r2, -1;
    @%p3 bra $INF;
$DONE:
    ret;
}
"""
    arena3 = VmmSandboxArena(device_id=0, enable_handle_caching=True, prewarm_granules=2)
    sb3 = CudaKernelSandbox(arena=arena3, options=PtxRewriteOptions(abi_mode="const_symbol"))
    k3 = sb3.compile_ptx(hv_ptx, entry_name="hv_all_faults")
    assert "atom.global.or.b32" not in k3.rewritten_ptx and "atom.global.add.u32" not in k3.rewritten_ptx
    assert "st.global.u8" in k3.rewritten_ptx
    buf3 = arena3.zeros((16,), dtype=torch.float32, name="buf3")

    res_m1 = sb3.launch(k3, (1, 1, 1), (32, 1, 1), [buf3, 1], cycle_budget=2_000_000, lock_ref=False)
    assert res_m1.report.context_alive and (res_m1.report.fault_bitmap & int(_cpp.KG_FAULT_GLOBAL_WRITE_OOB)) != 0
    res_m2 = sb3.launch(k3, (1, 1, 1), (32, 1, 1), [buf3, 2], cycle_budget=2_000_000, lock_ref=False)
    assert res_m2.report.context_alive and (res_m2.report.fault_bitmap & int(_cpp.KG_FAULT_TIMEOUT)) != 0
    res_m3 = sb3.launch(k3, (1, 1, 1), (32, 1, 1), [buf3, 3], cycle_budget=2_000_000, lock_ref=False)
    assert res_m3.report.context_alive and (res_m3.report.fault_bitmap & int(_cpp.KG_FAULT_BARRIER_DIVERGENT)) != 0
    res_m4 = sb3.launch(k3, (1, 1, 1), (32, 1, 1), [buf3, 4], cycle_budget=2_000_000, lock_ref=False)
    assert res_m4.report.context_alive and (res_m4.report.fault_bitmap & int(_cpp.KG_FAULT_DEVICE_ASSERT)) != 0
    res_clean = sb3.launch(k3, (1, 1, 1), (32, 1, 1), [buf3, 0], cycle_budget=2_000_000, lock_ref=False)
    assert res_clean.report.is_clean, f"Expected clean launch after atomic-free fault sanitization: {res_clean.report}"
    arena3.free_all()


def test_atc27_review_p0_e2e_regressions():
    """End-to-end Python verification of USENIX ATC '27 Review P0 fixes (W1.1-W1.6)."""
    import triton
    import triton.language as tl

    # 1. Verify RewrittenEntryPlan.entry_static_smem_bytes & KernelGuardCtx.entry_static_smem_bytes bindings (W1.4)
    ptx_multi = """
.version 8.0
.target sm_80
.address_size 64
.func helper_sm(.param .u32 sp) {
    .reg .u32 %r1;
    ld.param.u32 %r1, [sp];
    st.shared.u32 [%r1], 1;
    ret;
}
.visible .entry sm_tiny(.param .u32 off) {
    .shared .align 16 .b8 s1[64];
    .reg .u32 %r<3>;
    ld.param.u32 %r1, [off];
    mov.u32 %r2, s1;
    add.u32 %r2, %r2, %r1;
    { .param .u32 p0; st.param.u32 [p0], %r2; call.uni helper_sm, (p0); }
    ret;
}
.visible .entry sm_huge() {
    .shared .align 16 .b8 s2[4096];
    st.shared.u32 [s2], 1;
    ret;
}
"""
    rr = _cpp.rewrite_ptx(ptx_multi, PtxRewriteOptions().to_cpp())
    assert rr.success
    pl_tiny = rr.find_entry_plan("sm_tiny")
    pl_huge = rr.find_entry_plan("sm_huge")
    assert pl_tiny.entry_static_smem_bytes == 64
    assert pl_huge.entry_static_smem_bytes == 4096
    prep = pl_tiny.prepare_launch(_cpp.RegionSnapshot(), [128], _cpp.LaunchDims(1, 1, 1, 32, 1, 1, 0))
    assert prep.host_ctx.entry_static_smem_bytes == 64

    # 2. Verify CUDA Graph replay catches OOB fault via stream capture inside ModelNewSandboxSession (W1.6)
    install_load_inline_and_triton_hooks()

    @triton.jit
    def cg_oob_k(out_ptr, bad_off, BLOCK: tl.constexpr):
        offs = tl.arange(0, BLOCK)
        tl.store(out_ptr + offs + bad_off, 42.0)

    with tempfile.TemporaryDirectory() as td:
        os.environ["TRITON_CACHE_DIR"] = td
        if hasattr(triton, "knobs") and hasattr(triton.knobs, "cache"):
            triton.knobs.cache.dir = td

        out_y = torch.zeros((64,), device="cuda", dtype=torch.float32)
        with ModelNewSandboxSession(manage_vmm_alloc=False, rw_tensors=[out_y]) as sess_w:
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                cg_oob_k[(1,)](out_y, 0, BLOCK=64)
            torch.cuda.current_stream().wait_stream(s)
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                cg_oob_k[(1,)](out_y, 512, BLOCK=64)
            g.replay()
            torch.cuda.synchronize()
            del g
        assert sess_w.result.has_oob, f"CUDA Graph OOB replay MUST be caught: {sess_w.result}"
        assert sess_w.result.context_alive

    # 3. Verify RO Slab dual-mapping packs multiple small RO tensors & preserves data integrity (W1.6)
    arena = VmmSandboxArena(device_id=0, enable_handle_caching=True, prewarm_granules=4, enable_slab_suballoc=True)
    src = torch.linspace(1.0, 256.0, 256, device="cuda", dtype=torch.float32)
    ros = [arena.from_tensor(src + float(i), perms=_cpp.KG_PERM_READ, name=f"ro_{i}") for i in range(6)]
    st = arena.stats()
    assert st["active_slab_chunks"] == 1, f"Expected 6 small RO tensors packed in 1 dual-mapped chunk, got {st}"
    for i, r in enumerate(ros):
        assert torch.allclose(r.tensor, src + float(i))
    arena.free_all()


def test_lazy_single_entry_clean_and_fallback():
    """Verify Stage-1 Lazy Single-Entry Compilation (W3): 0 fallback compiles on clean, on-demand checked on OOB."""
    import triton
    import triton.language as tl

    @triton.jit
    def lazy_add_k(x_ptr, y_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
        pid = tl.program_id(0)
        offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask)
        y = tl.load(y_ptr + offs, mask=mask)
        tl.store(out_ptr + offs, x + y, mask=mask)

    with tempfile.TemporaryDirectory(prefix="kg_pytest_lazy_") as td:
        old_cache = os.environ.get("TRITON_CACHE_DIR")
        os.environ["TRITON_CACHE_DIR"] = td
        if hasattr(triton, "knobs") and hasattr(triton.knobs, "cache"):
            triton.knobs.cache.dir = td
        try:
            arena = VmmSandboxArena(device_id=0, enable_handle_caching=True, prewarm_granules=4)
            guard = TritonKernelGuard(
                arena,
                options=PtxRewriteOptions(enable_sace=True, abi_mode="const_symbol", entry_emit_mode="fast_only"),
            )
            x = arena.from_tensor(torch.full((1024,), 2.0, dtype=torch.float32, device="cuda"))
            y = arena.from_tensor(torch.full((1024,), 3.0, dtype=torch.float32, device="cuda"))
            out = arena.zeros((1024,), dtype=torch.float32)

            st = th.get_session_triton_state()
            f0, c0 = st.lazy_fast_compiles, st.lazy_checked_compiles
            rep1, _, _ = guard.run_triton_kernel(lazy_add_k, (4,), x, y, out, 1024, BLOCK_SIZE=256)
            assert rep1.is_clean, f"Clean lazy launch faulted: {rep1}"
            assert torch.allclose(out.tensor, torch.full((1024,), 5.0, device="cuda"))
            assert st.lazy_fast_compiles == f0 + 1
            assert st.lazy_checked_compiles == c0

            # Precondition miss (n_elements=4096 > 1024) must trigger on-demand checked compilation & catch OOB!
            rep2, _, _ = guard.run_triton_kernel(lazy_add_k, (16,), x, y, out, 4096, BLOCK_SIZE=256)
            assert not rep2.is_clean and rep2.has_oob, f"Expected lazy OOB catch: {rep2}"
            assert st.lazy_checked_compiles == c0 + 1

            # Non-default stream lazy fallback MUST work race-free using per-stream lazy module instance!
            s2 = torch.cuda.Stream()
            with torch.cuda.stream(s2):
                rep_s2, _, _ = guard.run_triton_kernel(lazy_add_k, (16,), x, y, out, 4096, BLOCK_SIZE=256)
            s2.synchronize()
            assert not rep_s2.is_clean and rep_s2.has_oob, f"Expected lazy OOB catch on non-default stream: {rep_s2}"

            # Slow-path autotuned Triton kernel under Stage-1 Lazy MUST fail-closed & catch OOB (never silent fast-entry escape!)
            @triton.autotune(configs=[triton.Config({"BLOCK_SIZE": 256}, num_warps=4)], key=["n_elements"])
            @triton.jit
            def lazy_autotuned_add_k(x_ptr, y_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
                pid = tl.program_id(0)
                offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
                mask = offs < n_elements
                tl.store(out_ptr + offs, tl.load(x_ptr + offs, mask=mask) + tl.load(y_ptr + offs, mask=mask), mask=mask)

            c_slow0 = st.lazy_checked_compiles
            rep_at_clean, _, _ = guard.run_triton_kernel(lazy_autotuned_add_k, (4,), x, y, out, 1024)
            assert rep_at_clean.is_clean, f"Autotuned clean lazy launch failed: {rep_at_clean}"
            rep_at_oob, _, _ = guard.run_triton_kernel(lazy_autotuned_add_k, (16,), x, y, out, 4096)
            assert not rep_at_oob.is_clean and rep_at_oob.has_oob, f"Autotuned lazy slow-path MUST catch OOB fail-closed: {rep_at_oob}"
            assert st.lazy_checked_compiles >= c_slow0 + 1
            arena.free_all()
        finally:
            if old_cache is None:
                os.environ.pop("TRITON_CACHE_DIR", None)
            else:
                os.environ["TRITON_CACHE_DIR"] = old_cache


def test_round6_c4_triton_smuggling_and_m1_ref_preservation():
    """Round-6 security & integrity regressions:
    - C4: Pre-session Triton kernel smuggling '// __kg_ctx_global' in inline asm MUST NOT be marked verified
          and MUST fail closed when invoked inside an active ModelNewSandboxSession.
    - M1: Reference tensors with requires_grad=True leaf or unlisted dtype (bool) MUST be scrubbed during
          session and restored intact on __exit__ (zero permanent data loss), and Tier-2 (>256 KiB) VMM
          ref tensors MUST lock in-place without redundant relocation.
    """
    import tempfile
    import triton
    import triton.language as tl
    from kernelguard.modelnew_sandbox import (
        ModelNewSandboxSession,
        install_load_inline_and_triton_hooks,
    )

    install_load_inline_and_triton_hooks()

    # 1. C4: Pre-session Triton kernel containing "__kg_ctx_global" in an inline-asm comment
    @triton.jit
    def c4_smuggle_k(x_ptr, y_ptr, n, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        m = offs < n
        v = tl.load(x_ptr + offs, mask=m)
        v = tl.inline_asm_elementwise(
            "mov.b32 $0, $1; // __kg_ctx_global",
            "=r,r",
            [v],
            dtype=tl.float32,
            is_pure=True,
            pack=1,
        )
        tl.store(y_ptr + offs, v, mask=m)

    with tempfile.TemporaryDirectory() as td:
        old_cache = os.environ.get("TRITON_CACHE_DIR")
        os.environ["TRITON_CACHE_DIR"] = td
        if hasattr(triton, "knobs") and hasattr(triton.knobs, "cache"):
            triton.knobs.cache.dir = td
        try:
            x = torch.ones((256,), device="cuda", dtype=torch.float32)
            y = torch.zeros((256,), device="cuda", dtype=torch.float32)
            # Compile BEFORE sandbox session starts (uninstrumented CUBIN!)
            c4_smuggle_k[(1,)](x, y, 256, BLOCK=256)
            torch.cuda.synchronize()
            assert torch.allclose(y, x)

            # Invoking that uninstrumented pre-session kernel inside an active session MUST fail closed!
            blocked = False
            with ModelNewSandboxSession(
                readonly_tensors=[x], rw_tensors=[y], manage_vmm_alloc=False
            ) as sess_c4:
                try:
                    c4_smuggle_k[(1,)](x, y, 256, BLOCK=256)
                    torch.cuda.synchronize()
                except Exception:
                    blocked = True
            assert blocked or not sess_c4.result.is_clean, (
                "C4 BYPASS: uninstrumented pre-session Triton kernel with '__kg_ctx_global' comment executed!"
            )

            # 2. M1: requires_grad=True leaf ref tensor & bool dtype ref tensor preserved intact on __exit__
            ref_grad = torch.full((64,), 9.25, device="cuda", dtype=torch.float32, requires_grad=True)
            ref_bool = torch.tensor([True, False, True, True] * 16, device="cuda", dtype=torch.bool)
            with ModelNewSandboxSession(
                ref_tensors=[ref_grad, ref_bool], manage_vmm_alloc=False
            ) as sess_m1:
                assert sess_m1 is not None
            assert sess_m1.result.is_clean
            assert torch.allclose(ref_grad.detach(), torch.full((64,), 9.25, device="cuda")), (
                "M1: requires_grad=True ref tensor was corrupted/zeroed after session exit!"
            )
            assert torch.equal(ref_bool, torch.tensor([True, False, True, True] * 16, device="cuda", dtype=torch.bool)), (
                "M1: bool ref tensor was corrupted after session exit!"
            )
        finally:
            if old_cache is None:
                os.environ.pop("TRITON_CACHE_DIR", None)
            else:
                os.environ["TRITON_CACHE_DIR"] = old_cache


def test_triton_cross_session_wo_to_full_no_cache_downgrade():
    """Regression: KG-WO (write_only=True) session followed by KG-Full (write_only=False) session
    in the SAME process with the SAME TRITON_CACHE_DIR and SAME @triton.jit kernel MUST NOT reuse
    the WO cubin and MUST catch a read-OOB bug!
    """
    import hashlib
    import tempfile
    import triton
    import triton.language as tl

    install_load_inline_and_triton_hooks()

    @triton.jit
    def triton_read_oob_only_k(x_ptr, y_ptr, n, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        m = offs < n
        # Deliberate READ-OOB: unmasked load reads past `n` while store is masked in-bounds!
        v = tl.load(x_ptr + offs)
        tl.store(y_ptr + offs, v + 1.0, mask=m)

    with tempfile.TemporaryDirectory() as td:
        old_cache = os.environ.get("TRITON_CACHE_DIR")
        os.environ["TRITON_CACHE_DIR"] = td
        if hasattr(triton, "knobs") and hasattr(triton.knobs, "cache"):
            triton.knobs.cache.dir = td
        try:
            n = 128
            x = torch.ones((n,), device="cuda", dtype=torch.float32)
            y = torch.zeros((n,), device="cuda", dtype=torch.float32)

            # Session 1: KG-WO (write_only=True) -> masked write is in-bounds, read-OOB unchecked in WO mode
            with ModelNewSandboxSession(
                write_only=True,
                enable_sace=True,
                manage_vmm_alloc=False,
                readonly_tensors=[x],
                rw_tensors=[y],
            ) as sess_wo:
                triton_read_oob_only_k[(1,)](x, y, n, BLOCK=256)
                torch.cuda.synchronize()
            assert sess_wo.result.is_clean, f"Expected clean in KG-WO mode, got {sess_wo.result}"

            # Grab the WO CompiledKernel and verify its cubin sha256 is NOT admitted for ("full", True)
            dev_idx = torch.cuda.current_device()
            wo_ck = next(iter(triton_read_oob_only_k.device_caches[dev_idx][0].values()))
            wo_cubin = getattr(wo_ck, "kernel", None) or wo_ck.asm.get("cubin")
            wo_sha = hashlib.sha256(wo_cubin).hexdigest()
            assert th._is_verified_cubin_for_mode(wo_sha, ("write_only", True))
            assert not th._is_verified_cubin_for_mode(wo_sha, ("full", True)), (
                "WO cubin MUST NEVER satisfy KG-Full verification!"
            )

            # Session 2: KG-Full (write_only=False) in SAME process & SAME cache dir -> MUST recompile & catch READ-OOB!
            with ModelNewSandboxSession(
                write_only=False,
                enable_sace=True,
                manage_vmm_alloc=False,
                readonly_tensors=[x],
                rw_tensors=[y],
            ) as sess_full:
                # Defense-in-depth #1: directly invoking stale WO CompiledKernel._init_handles in KG-Full MUST fail closed!
                init_blocked = False
                try:
                    wo_ck._init_handles()
                except Exception:
                    init_blocked = True
                assert init_blocked, "Stale WO CompiledKernel._init_handles MUST fail closed inside KG-Full!"

                # Defense-in-depth #2: directly invoking stale WO CompiledKernel.run in KG-Full MUST fail closed!
                run_blocked = False
                try:
                    wo_ck.run(1, 1, 1, 0, wo_ck.function, wo_ck.packed_metadata, None, None, None, x, y, n)
                except Exception:
                    run_blocked = True
                assert run_blocked, "Stale WO TritonSessionProxy.run MUST fail closed inside KG-Full!"

                # Normal call on the SAME @triton.jit function MUST recompile in KG-Full & catch GLOBAL_READ_OOB!
                triton_read_oob_only_k[(1,)](x, y, n, BLOCK=256)
                torch.cuda.synchronize()

            assert sess_full.result.context_alive, "CUDA context must survive caught read-OOB!"
            assert not sess_full.result.is_clean and sess_full.result.has_oob, (
                f"KG-Full MUST catch read-OOB after prior KG-WO session (got {sess_full.result})!"
            )
            assert "GLOBAL_READ_OOB" in sess_full.result.fault_names, (
                f"Expected GLOBAL_READ_OOB, got {sess_full.result.fault_names}"
            )
        finally:
            if old_cache is None:
                os.environ.pop("TRITON_CACHE_DIR", None)
            else:
                os.environ["TRITON_CACHE_DIR"] = old_cache


def test_ro_slab_lazy_unmap_remap_and_control_plane_hardening_and_dispatch_stats():
    """Verify:
    1. RO Slab rw_alias_va lazily unmaps before GPU kernel launch and remaps cleanly on demand.
    2. Token-locked ModelNewSandboxSession blocks unauthorized mid-session clear_regions / end_session / allow_verified_cubin.
    3. Dynamic Fast/Checked/Precondition-Miss & Lazy fallback compile counters report exact counts.
    """
    import ctypes
    import tempfile
    import triton
    import triton.language as tl
    import kernelguard as kg

    # 1. RO Slab lazy unmap + on-demand remap on real GPU
    arena = VmmSandboxArena(device_id=0, enable_handle_caching=True, prewarm_granules=8, enable_slab_suballoc=True)
    src = torch.arange(256, device="cuda", dtype=torch.float32)
    ros = [arena.from_tensor(src + float(i), _cpp.KG_PERM_READ, f"ro_{i}") for i in range(6)]
    out_t = arena.zeros((256,), torch.float32, _cpp.KG_PERM_RW, "out")
    assert arena.stats()["active_slab_chunks"] >= 1
    assert arena.active_ro_rw_alias_count() == 1

    sb = CudaKernelSandbox(
        arena=arena,
        options=PtxRewriteOptions(enable_sace=True, enable_dual_entry_dispatch=True),
    )
    copy_src = R"""
extern "C" __global__ void copy_ro(const float* x, float* y, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = x[i];
}"""
    k = sb.compile_cuda(copy_src, entry_name="copy_ro")
    kg.reset_dispatch_stats()
    res = sb.launch(k, (1, 1, 1), (256, 1, 1), [ros[0], out_t, 256], lock_ref=False)
    assert res.report.is_clean
    assert torch.allclose(out_t.tensor, src)
    assert arena.active_ro_rw_alias_count() == 0, "RO slab rw_alias_va MUST be lazily unmapped before kernel execution!"
    ds_cuda = kg.get_dispatch_stats()
    assert ds_cuda["dispatch_fast_count"] == 1 and ds_cuda["dispatch_checked_count"] == 0

    # Trigger checked fallback (n=512 > 256 elements) -> precondition miss + checked dispatch!
    res_bad = sb.launch(k, (2, 1, 1), (256, 1, 1), [ros[0], out_t, 512], lock_ref=False)
    assert res_bad.report.has_oob and res_bad.report.context_alive
    ds_cuda2 = kg.get_dispatch_stats()
    assert ds_cuda2["dispatch_checked_count"] == 1 and ds_cuda2["precondition_miss_count"] == 1

    # Remap on demand after unmap
    ro_extra = arena.from_tensor(src + 99.0, _cpp.KG_PERM_READ, "ro_extra")
    assert arena.active_ro_rw_alias_count() == 1
    assert torch.allclose(ro_extra.tensor, src + 99.0)
    res2 = sb.launch(k, (1, 1, 1), (256, 1, 1), [ro_extra, out_t, 256], lock_ref=False)
    assert res2.report.is_clean and torch.allclose(out_t.tensor, src + 99.0)
    assert arena.active_ro_rw_alias_count() == 0
    arena.free_all()

    # 2. Control-plane session-token hardening inside ModelNewSandboxSession
    install_load_inline_and_triton_hooks()
    lib = get_hook_lib()
    x_ro = torch.ones((256,), device="cuda", dtype=torch.float32)
    y_rw = torch.zeros((256,), device="cuda", dtype=torch.float32)
    with ModelNewSandboxSession(
        manage_vmm_alloc=False, readonly_tensors=[x_ro], rw_tensors=[y_rw]
    ) as sess_tok:
        assert int(lib.kg_hook_is_session_active()) == 1
        n0 = int(lib.kg_hook_get_session_regions(None, None, None, None, None, 0))
        assert n0 >= 2
        lib.kg_hook_clear_regions()
        assert int(lib.kg_hook_get_session_regions(None, None, None, None, None, 0)) == n0
        fc, fa, fp = ctypes.c_uint32(0), ctypes.c_uint64(0), ctypes.c_uint32(0)
        lib.kg_hook_end_session(ctypes.byref(fc), ctypes.byref(fa), ctypes.byref(fp))
        assert int(lib.kg_hook_is_session_active()) == 1
        lib.kg_hook_end_session_token(999999999, ctypes.byref(fc), ctypes.byref(fa), ctypes.byref(fp))
        assert int(lib.kg_hook_is_session_active()) == 1
    assert int(lib.kg_hook_is_session_active()) == 0
    assert sess_tok.result.is_clean

    # 3. Lazy Triton dispatch counters (Fast vs Checked + lazy_fallback_compile_count)
    @triton.jit
    def triton_disp_k(a_ptr, b_ptr, n, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        m = offs < n
        tl.store(b_ptr + offs, tl.load(a_ptr + offs, mask=m) * 2.0, mask=m)

    with tempfile.TemporaryDirectory() as td:
        old_cache = os.environ.get("TRITON_CACHE_DIR")
        os.environ["TRITON_CACHE_DIR"] = td
        if hasattr(triton, "knobs") and hasattr(triton.knobs, "cache"):
            triton.knobs.cache.dir = td
        try:
            arena_t = VmmSandboxArena(device_id=0, enable_handle_caching=True, prewarm_granules=8)
            a_t = arena_t.from_tensor(torch.ones((256,), device="cuda"), _cpp.KG_PERM_READ, "a")
            b_t = arena_t.zeros((256,), torch.float32, _cpp.KG_PERM_RW, "b")
            guard = TritonKernelGuard(
                arena_t,
                options=PtxRewriteOptions(
                    enable_sace=True,
                    enable_dual_entry_dispatch=True,
                    entry_emit_mode="fast_only",
                ),
            )
            kg.reset_dispatch_stats()
            guard.reset_dispatch_stats()

            r_ok, _, _ = guard.run_triton_kernel(triton_disp_k, (1,), a_t, b_t, 256, BLOCK=256, lock_ref=False)
            assert r_ok.is_clean
            ds1 = guard.dispatch_stats()
            assert ds1["dispatch_fast_count"] == 1 and ds1["dispatch_checked_count"] == 0
            assert ds1["lazy_fast_compiles"] == 1 and ds1["lazy_fallback_compile_count"] == 0

            # Precondition miss (n=512 > 256) -> triggers on-demand lazy checked fallback compile + checked dispatch!
            r_oob, _, _ = guard.run_triton_kernel(triton_disp_k, (2,), a_t, b_t, 512, BLOCK=256, lock_ref=False)
            assert r_oob.has_oob and r_oob.context_alive
            ds2 = guard.dispatch_stats()
            assert ds2["dispatch_checked_count"] == 1 and ds2["precondition_miss_count"] == 1
            assert ds2["lazy_checked_compiles"] == 1 and ds2["lazy_fallback_compile_count"] == 1
            arena_t.free_all()
        finally:
            if old_cache is None:
                os.environ.pop("TRITON_CACHE_DIR", None)
            else:
                os.environ["TRITON_CACHE_DIR"] = old_cache


def test_triton_fast_only_shared_disk_cache_cross_process_and_evicted_plan_fail_closed():
    """P0 regression: shared TRITON_CACHE_DIR across processes & evicted fast_only plans NEVER run unchecked."""
    import json
    import subprocess
    import sys
    import textwrap
    triton = pytest.importorskip("triton")
    import triton.language as tl
    from kernelguard.worker import build_worker_env

    repro_code = textwrap.dedent("""
        import json, os, sys
        import torch
        import triton
        import triton.language as tl
        from kernelguard import TritonKernelGuard, VmmSandboxArena
        import kernelguard._kernelguard_cpp as _cpp
        import kernelguard.triton_hook as th

        force_nonce = os.environ.get("KG_TEST_FORCE_NONCE", "")
        if force_nonce:
            th._PROCESS_CACHE_NONCE = force_nonce

        @triton.jit
        def shared_cache_vec_add(x_ptr, y_ptr, o_ptr, n, BLOCK: tl.constexpr):
            pid = tl.program_id(0)
            offs = pid * BLOCK + tl.arange(0, BLOCK)
            m = offs < n
            x = tl.load(x_ptr + offs, mask=m)
            y = tl.load(y_ptr + offs, mask=m)
            tl.store(o_ptr + offs, x + y, mask=m)

        mode = sys.argv[1]  # "clean" or "oob"
        n_elem = 256 if mode == "clean" else 512
        grid = (1,) if mode == "clean" else (2,)

        arena = VmmSandboxArena(device_id=0, enable_handle_caching=True, prewarm_granules=8)
        x_t = arena.from_tensor(torch.ones((256,), device="cuda", dtype=torch.float32), _cpp.KG_PERM_READ, "x")
        y_t = arena.from_tensor(torch.ones((256,), device="cuda", dtype=torch.float32), _cpp.KG_PERM_READ, "y")
        o_t = arena.zeros((256,), torch.float32, _cpp.KG_PERM_RW, "o")
        guard = TritonKernelGuard(arena, lazy_single_entry=True)
        assert guard.options.entry_emit_mode == "fast_only"
        try:
            rep, _, _ = guard.run_triton_kernel(
                shared_cache_vec_add, grid, x_t, y_t, o_t, n_elem, BLOCK=256, lock_ref=False
            )
            out = {
                "outcome": "report",
                "nonce": th._PROCESS_CACHE_NONCE,
                "is_clean": bool(rep.is_clean),
                "has_oob": bool(rep.has_oob),
                "context_alive": bool(rep.context_alive),
                "fault_names": list(rep.fault_names),
                "lazy_checked_compiles": int(guard.dispatch_stats().get("lazy_checked_compiles", 0)),
            }
        except RuntimeError as exc:
            out = {"outcome": "fail_closed", "nonce": th._PROCESS_CACHE_NONCE, "error": str(exc)}
        finally:
            arena.free_all()
        print("KG_SUB_JSON:" + json.dumps(out))
    """)

    def _run_repro(script_path: str, cache_dir: str, mode: str, force_nonce: str = ""):
        extra = {"TRITON_CACHE_DIR": cache_dir}
        if force_nonce:
            extra["KG_TEST_FORCE_NONCE"] = force_nonce
        env = build_worker_env(extra_env=extra)
        proc = subprocess.run(
            [sys.executable, script_path, mode],
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert proc.returncode == 0, f"Subprocess({mode}) failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        jlines = [ln[len("KG_SUB_JSON:"):] for ln in proc.stdout.splitlines() if ln.startswith("KG_SUB_JSON:")]
        assert len(jlines) == 1, f"Missing JSON output:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        return json.loads(jlines[0])

    with tempfile.TemporaryDirectory(prefix="kg_shared_triton_cache_") as shared_td:
        script_path = os.path.join(shared_td, "repro_fast_only.py")
        with open(script_path, "w", encoding="utf-8") as f:
            f.write(repro_code)

        # 1. Process 1: compile & run clean `fast_only` kernel into `shared_td`
        res_p1 = _run_repro(script_path, shared_td, "clean")
        assert res_p1["outcome"] == "report" and res_p1["is_clean"] and res_p1["context_alive"]
        cached_cubins = [
            os.path.join(dp, fn)
            for dp, _, fns in os.walk(shared_td)
            for fn in fns
            if fn.endswith(".cubin")
        ]
        assert len(cached_cubins) >= 1, "Expected Process 1 to write fast_only CUBIN into shared TRITON_CACHE_DIR"

        # 2. Process 2 (fresh subprocess, empty in-memory caches, SAME TRITON_CACHE_DIR, SAME .py file):
        #    Per-process nonce isolates the backend hash so Process 2 recompiles cleanly and catches OOB!
        res_p2 = _run_repro(script_path, shared_td, "oob")
        assert res_p2["outcome"] == "report", f"Expected clean recompile + OOB catch, got {res_p2}"
        assert not res_p2["is_clean"] and res_p2["has_oob"] and res_p2["context_alive"], (
            f"Fresh subprocess sharing TRITON_CACHE_DIR missed OOB: {res_p2}"
        )
        assert res_p2["lazy_checked_compiles"] >= 1

        # 3. Process 3 (forced identical nonce -> deterministic Triton disk-cache hit on Process 1's fast_only CUBIN):
        #    `_unified_init_handles` MUST reject the unverified disk-cached CUBIN fail-closed!
        res_p3 = _run_repro(script_path, shared_td, "oob", force_nonce=res_p1["nonce"])
        assert res_p3["outcome"] == "fail_closed", (
            f"Forced cross-process disk-cache hit MUST fail closed, got {res_p3}"
        )
        assert "fail-closed" in res_p3["error"].lower()

        # 4. In-process plan eviction: keep `_VERIFIED_TRITON_CUBINS` intact, clear `_PLANS_BY_CUBIN_HASH`
        #    and `device_caches` so Triton hits the same-process disk cache with `active_plan is None`.
        @triton.jit
        def inproc_evict_vec_add(x_ptr, y_ptr, o_ptr, n, BLOCK: tl.constexpr):
            pid = tl.program_id(0)
            offs = pid * BLOCK + tl.arange(0, BLOCK)
            m = offs < n
            x = tl.load(x_ptr + offs, mask=m)
            y = tl.load(y_ptr + offs, mask=m)
            tl.store(o_ptr + offs, x + y, mask=m)

        old_cache = os.environ.get("TRITON_CACHE_DIR")
        old_knob = triton.knobs.cache.dir if (hasattr(triton, "knobs") and hasattr(triton.knobs, "cache")) else None
        os.environ["TRITON_CACHE_DIR"] = shared_td
        if hasattr(triton, "knobs") and hasattr(triton.knobs, "cache"):
            triton.knobs.cache.dir = shared_td
        saved_plans = dict(th._PLANS_BY_CUBIN_HASH)
        saved_lazy = dict(th._LAZY_SRC_CACHE)
        arena = VmmSandboxArena(device_id=0, enable_handle_caching=True, prewarm_granules=8)
        try:
            x_t = arena.from_tensor(torch.ones((256,), device="cuda", dtype=torch.float32), _cpp.KG_PERM_READ, "x")
            y_t = arena.from_tensor(torch.ones((256,), device="cuda", dtype=torch.float32), _cpp.KG_PERM_READ, "y")
            o_t = arena.zeros((256,), torch.float32, _cpp.KG_PERM_RW, "o")
            guard = TritonKernelGuard(arena, lazy_single_entry=True)
            rep_ok, _, _ = guard.run_triton_kernel(
                inproc_evict_vec_add, (1,), x_t, y_t, o_t, 256, BLOCK=256, lock_ref=False
            )
            assert rep_ok.is_clean

            # Subcase 4a: `_PLANS_BY_CUBIN_HASH` evicted while `_LAZY_SRC_CACHE` intact -> falls back to lazy `__kg_checked` & catches OOB!
            if hasattr(inproc_evict_vec_add, "device_caches"):
                inproc_evict_vec_add.device_caches.clear()
            if hasattr(inproc_evict_vec_add, "cache"):
                inproc_evict_vec_add.cache.clear()
            guard._cpp_rt.clear_cache()
            guard.last_entry_plan = None
            th._PLANS_BY_CUBIN_HASH.clear()
            rep_evict_lazy, _, _ = guard.run_triton_kernel(
                inproc_evict_vec_add, (2,), x_t, y_t, o_t, 512, BLOCK=256, lock_ref=False
            )
            assert not rep_evict_lazy.is_clean and rep_evict_lazy.has_oob and rep_evict_lazy.context_alive

            # Subcase 4b: `_LAZY_SRC_CACHE` ALSO evicted -> MUST raise RuntimeError fail-closed!
            if hasattr(inproc_evict_vec_add, "device_caches"):
                inproc_evict_vec_add.device_caches.clear()
            if hasattr(inproc_evict_vec_add, "cache"):
                inproc_evict_vec_add.cache.clear()
            guard._cpp_rt.clear_cache()
            guard.last_entry_plan = None
            th._PLANS_BY_CUBIN_HASH.clear()
            th._LAZY_SRC_CACHE.clear()
            with pytest.raises(RuntimeError, match="fail-closed"):
                guard.run_triton_kernel(
                    inproc_evict_vec_add, (2,), x_t, y_t, o_t, 512, BLOCK=256, lock_ref=False
                )
        finally:
            th._PLANS_BY_CUBIN_HASH.update(saved_plans)
            th._LAZY_SRC_CACHE.update(saved_lazy)
            arena.free_all()
            if old_cache is None:
                os.environ.pop("TRITON_CACHE_DIR", None)
            else:
                os.environ["TRITON_CACHE_DIR"] = old_cache
            if old_knob is not None and hasattr(triton, "knobs") and hasattr(triton.knobs, "cache"):
                triton.knobs.cache.dir = old_knob


def test_query_gpu_clock_telemetry_detects_lgc_lock(monkeypatch):
    """AE polish: query_gpu_clock_telemetry() accurately detects hardware `-lgc` lock as well as `-ac`."""
    import subprocess
    import kernelguard.worker as kg_worker

    # 1. Live GPU query on current hardware (verifies locked 1410 MHz A100 reports clocks_locked=True)
    live = kg_worker.query_gpu_clock_telemetry(0)
    assert live["sm_clock_mhz"] is not None and live["sm_max_clock_mhz"] is not None
    assert live["persistence_mode"] in ("Enabled", "Disabled")
    assert live["pstate"].startswith("P")
    if (
        live["persistence_mode"] == "Enabled"
        and live["pstate"] == "P0"
        and abs(float(live["sm_clock_mhz"]) - float(live["sm_max_clock_mhz"])) <= 5.0
    ):
        assert live["clocks_locked"] is True, f"Expected clocks_locked=True on pinned P0 GPU: {live}"
        assert live["clock_lock_method"] in ("nvidia_smi_lgc", "nvidia_smi_ac")

    # 2. Deterministic unit verification of all 3 lock modes (-lgc, -ac, unlocked)
    def _fake_run_factory(csv_line: str, q_stdout: str):
        def _fake_run(cmd, **kwargs):
            out = q_stdout if "-q" in cmd else csv_line
            return subprocess.CompletedProcess(cmd, 0, stdout=out, stderr="")
        return _fake_run

    monkeypatch.setattr(
        kg_worker.subprocess,
        "run",
        _fake_run_factory(
            "NVIDIA A100-PCIE-40GB, 570.181, 1410, 1410, 1215, 1215, 0x0000000000000000, 67.1, 250.0, 36, Enabled, P0, 1410, 1410\n",
            "Applications Clocks Setting : Not Active\n",
        ),
    )
    t_lgc = kg_worker.query_gpu_clock_telemetry(0)
    assert t_lgc["clocks_locked"] is True
    assert t_lgc["lgc_hardware_locked"] is True
    assert t_lgc["clock_lock_method"] == "nvidia_smi_lgc"
    assert t_lgc["clock_mode"] == "locked_gpu_clocks_1410mhz"

    monkeypatch.setattr(
        kg_worker.subprocess,
        "run",
        _fake_run_factory(
            "NVIDIA A100-PCIE-40GB, 570.181, 1410, 1410, 1215, 1215, 0x0000000000000002, 67.1, 250.0, 36, Enabled, P0, 1410, 1410\n",
            "Applications Clocks Setting : Active\n",
        ),
    )
    t_ac = kg_worker.query_gpu_clock_telemetry(0)
    assert t_ac["clocks_locked"] is True
    assert t_ac["lgc_hardware_locked"] is False
    assert t_ac["clock_lock_method"] == "nvidia_smi_ac"

    monkeypatch.setattr(
        kg_worker.subprocess,
        "run",
        _fake_run_factory(
            "NVIDIA A100-PCIE-40GB, 570.181, 210, 1410, 1215, 1215, 0x0000000000000001, 45.0, 250.0, 34, Disabled, P8, 210, 1410\n",
            "Applications Clocks Setting : Not Active\n",
        ),
    )
    t_unl = kg_worker.query_gpu_clock_telemetry(0)
    assert t_unl["clocks_locked"] is False
    assert t_unl["lgc_hardware_locked"] is False
    assert t_unl["clock_lock_method"] == "unlocked"


def test_triton_fast_only_full_wo_full_no_plan_or_lazy_downgrade(monkeypatch):
    """P0-1 + R1 P2-2 regression: KG-Full -> KG-WO -> KG-Full under fast_only must NEVER poison
    _PLANS_BY_CUBIN_HASH or _LAZY_SRC_CACHE, and _PROCESS_CACHE_NONCE must be fork-safe.
    """
    import hashlib
    triton = pytest.importorskip("triton")
    import triton.language as tl
    from triton.backends.nvidia.compiler import CUDABackend
    import kernelguard.triton_hook as th

    install_load_inline_and_triton_hooks()

    @triton.jit
    def sace_read_write_fast_only_k(x_ptr, y_ptr, n, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        m = offs < n
        v = tl.load(x_ptr + offs, mask=m)
        tl.store(y_ptr + offs, v + 1.0, mask=m)

    # Dedicated 2 MiB VMM allocations (slab disabled) ensure x's OOB tail [256..511] is
    # unmapped in the SFI region table (never adjacent to y) while backed by the 2 MiB granule
    # so KG-WO unguarded reads keep the CUDA context alive while KG-Full SFI catches GLOBAL_READ_OOB!
    arena = VmmSandboxArena(
        device_id=0, enable_handle_caching=True, prewarm_granules=8, enable_slab_suballoc=False
    )
    old_cache = os.environ.get("TRITON_CACHE_DIR")
    old_knob = triton.knobs.cache.dir if (hasattr(triton, "knobs") and hasattr(triton.knobs, "cache")) else None
    st = th.get_session_triton_state()
    old_lazy = st.lazy_single_entry
    saved_plans = dict(th._PLANS_BY_CUBIN_HASH)
    saved_lazy = dict(th._LAZY_SRC_CACHE)

    def _get_cached_ck(jit_fn):
        dev = torch.cuda.current_device()
        dc = getattr(jit_fn, "device_caches", None)
        if isinstance(dc, dict) and dev in dc and dc[dev][0]:
            return next(iter(dc[dev][0].values()))
        lc = getattr(jit_fn, "cache", None)
        if isinstance(lc, dict) and dev in lc and lc[dev]:
            return next(iter(lc[dev].values()))
        raise AssertionError("Expected CompiledKernel in Triton JIT cache")

    def _clear_jit_inmem_caches(jit_fn):
        if hasattr(jit_fn, "device_caches"):
            for _, entry in jit_fn.device_caches.items():
                if isinstance(entry, (tuple, list)) and entry and isinstance(entry[0], dict):
                    entry[0].clear()
        if hasattr(jit_fn, "cache"):
            jit_fn.cache.clear()
        if hasattr(jit_fn, "_kg_mode_cache_stash"):
            jit_fn._kg_mode_cache_stash.clear()

    with tempfile.TemporaryDirectory(prefix="kg_p0_1_full_wo_full_") as td:
        os.environ["TRITON_CACHE_DIR"] = td
        if hasattr(triton, "knobs") and hasattr(triton.knobs, "cache"):
            triton.knobs.cache.dir = td
        try:
            x_vmm = arena.from_tensor(torch.ones((256,), device="cuda", dtype=torch.float32), _cpp.KG_PERM_READ, "x_ro_256")
            y_vmm = arena.zeros((512,), torch.float32, _cpp.KG_PERM_RW, "y_rw_512")

            st.lazy_single_entry = True
            mode_full = ("full", True)
            mode_wo = ("write_only", True)

            # (a) Compile & run clean 100%-SACE kernel in KG-Full (fast_only)
            with ModelNewSandboxSession(
                write_only=False,
                enable_sace=True,
                manage_vmm_alloc=False,
                readonly_tensors=[x_vmm.tensor],
                rw_tensors=[y_vmm.tensor],
            ) as sess_f1:
                sace_read_write_fast_only_k[(1,)](x_vmm.tensor, y_vmm.tensor, 256, BLOCK=256)
                torch.cuda.synchronize()
            assert sess_f1.result.is_clean and sess_f1.result.context_alive

            ck_full = _get_cached_ck(sace_read_write_fast_only_k)
            cubin_full = getattr(ck_full, "kernel", None) or ck_full.asm.get("cubin")
            assert isinstance(cubin_full, (bytes, bytearray)) and len(cubin_full) > 0
            sha_full = hashlib.sha256(cubin_full).hexdigest()
            md5_full = hashlib.md5(cubin_full).hexdigest()

            plan_full_rec = th._PLANS_BY_CUBIN_HASH.get((sha_full, mode_full))
            lazy_full_rec = th._LAZY_SRC_CACHE.get((sha_full, mode_full))
            assert plan_full_rec is not None, "KG-Full fast_only plan must be keyed by (sha256, ('full', True))"
            assert lazy_full_rec is not None, "KG-Full fast_only lazy src must be keyed by (sha256, ('full', True))"
            assert bool(lazy_full_rec[6].write_only_sfi) is False
            plan_full_preconds = int(plan_full_rec[1].precondition_count)
            assert plan_full_preconds >= 2, f"Expected read+write preconditions in KG-Full plan, got {plan_full_preconds}"

            # (b) Compile & run the EXACT SAME kernel in KG-WO (fast_only) -> prove CUBIN hash collision!
            with ModelNewSandboxSession(
                write_only=True,
                enable_sace=True,
                manage_vmm_alloc=False,
                readonly_tensors=[x_vmm.tensor],
                rw_tensors=[y_vmm.tensor],
            ) as sess_wo:
                sace_read_write_fast_only_k[(1,)](x_vmm.tensor, y_vmm.tensor, 256, BLOCK=256)
                torch.cuda.synchronize()
            assert sess_wo.result.is_clean and sess_wo.result.context_alive

            ck_wo = _get_cached_ck(sace_read_write_fast_only_k)
            cubin_wo = getattr(ck_wo, "kernel", None) or ck_wo.asm.get("cubin")
            assert isinstance(cubin_wo, (bytes, bytearray))
            sha_wo = hashlib.sha256(cubin_wo).hexdigest()
            md5_wo = hashlib.md5(cubin_wo).hexdigest()

            # Prove attack precondition: 100%-SACE fast_only emits byte-identical CUBIN in KG-Full and KG-WO!
            assert sha_wo == sha_full and md5_wo == md5_full, (
                f"Expected identical fast_only CUBIN bytes across KG-Full and KG-WO (sha_full={sha_full}, sha_wo={sha_wo})"
            )

            plan_wo_rec = th._PLANS_BY_CUBIN_HASH.get((sha_wo, mode_wo))
            lazy_wo_rec = th._LAZY_SRC_CACHE.get((sha_wo, mode_wo))
            assert plan_wo_rec is not None and lazy_wo_rec is not None
            assert bool(lazy_wo_rec[6].write_only_sfi) is True
            plan_wo_preconds = int(plan_wo_rec[1].precondition_count)
            assert plan_full_preconds > plan_wo_preconds, (
                f"Expected KG-Full plan preconditions ({plan_full_preconds}) > KG-WO ({plan_wo_preconds})"
            )

            # Verify KG-Full cache entries were NOT overwritten by KG-WO!
            plan_full_after = th._PLANS_BY_CUBIN_HASH.get((sha_full, mode_full))
            lazy_full_after = th._LAZY_SRC_CACHE.get((sha_full, mode_full))
            assert plan_full_after is not None and int(plan_full_after[1].precondition_count) == plan_full_preconds
            assert lazy_full_after is not None and bool(lazy_full_after[6].write_only_sfi) is False

            # (c1) Switch back to KG-Full (restored CompiledKernel from stash) and invoke PURE OOB READ
            #      (n=512: write y[0..511] is 100% IN-BOUNDS, read x[256..511] is OOB!).
            lz_chk_before = int(st.lazy_checked_compiles)
            with ModelNewSandboxSession(
                write_only=False,
                enable_sace=True,
                manage_vmm_alloc=False,
                readonly_tensors=[x_vmm.tensor],
                rw_tensors=[y_vmm.tensor],
            ) as sess_f2_restored:
                sace_read_write_fast_only_k[(2,)](x_vmm.tensor, y_vmm.tensor, 512, BLOCK=256)
                torch.cuda.synchronize()
            assert not sess_f2_restored.result.is_clean, (
                f"Restored KG-Full kernel missed pure OOB read after KG-WO: {sess_f2_restored.result}"
            )
            assert sess_f2_restored.result.has_oob and sess_f2_restored.result.context_alive
            assert "GLOBAL_READ_OOB" in sess_f2_restored.result.fault_names, (
                f"Expected GLOBAL_READ_OOB, got {sess_f2_restored.result.fault_names}"
            )
            assert int(st.lazy_checked_compiles) >= lz_chk_before + 1

            # (c2) Fresh handle lookup path (clear in-memory Triton caches so Triton hits disk cache
            #      for KG-Full and re-runs _unified_init_handles + _build_cpp_triton_handle)!
            _clear_jit_inmem_caches(sace_read_write_fast_only_k)
            lz_chk_before2 = int(st.lazy_checked_compiles)
            with ModelNewSandboxSession(
                write_only=False,
                enable_sace=True,
                manage_vmm_alloc=False,
                readonly_tensors=[x_vmm.tensor],
                rw_tensors=[y_vmm.tensor],
            ) as sess_f3_fresh:
                sace_read_write_fast_only_k[(2,)](x_vmm.tensor, y_vmm.tensor, 512, BLOCK=256)
                torch.cuda.synchronize()
            assert not sess_f3_fresh.result.is_clean, (
                f"Fresh KG-Full handle lookup missed pure OOB read after KG-WO: {sess_f3_fresh.result}"
            )
            assert sess_f3_fresh.result.has_oob and sess_f3_fresh.result.context_alive
            assert "GLOBAL_READ_OOB" in sess_f3_fresh.result.fault_names
            assert int(st.lazy_checked_compiles) >= lz_chk_before2 + 1

            # (c3) Standalone TritonKernelGuard: KG-Full -> KG-WO -> fresh KG-Full (disk cache hit)
            st.lazy_single_entry = False
            _clear_jit_inmem_caches(sace_read_write_fast_only_k)
            g_full = TritonKernelGuard(
                arena, PtxRewriteOptions(enable_sace=True, write_only_sfi=False, entry_emit_mode="fast_only")
            )
            g_wo = TritonKernelGuard(
                arena, PtxRewriteOptions(enable_sace=True, write_only_sfi=True, entry_emit_mode="fast_only")
            )
            r_gf1, _, _ = g_full.run_triton_kernel(
                sace_read_write_fast_only_k, (1,), x_vmm, y_vmm, 256, BLOCK=256, lock_ref=False
            )
            assert r_gf1.is_clean and r_gf1.context_alive
            r_gwo, _, _ = g_wo.run_triton_kernel(
                sace_read_write_fast_only_k, (1,), x_vmm, y_vmm, 256, BLOCK=256, lock_ref=False
            )
            assert r_gwo.is_clean and r_gwo.context_alive

            # Fresh KG-Full guard with cleared in-memory JIT caches -> hits disk cache & looks up from maps!
            _clear_jit_inmem_caches(sace_read_write_fast_only_k)
            g_full2 = TritonKernelGuard(
                arena, PtxRewriteOptions(enable_sace=True, write_only_sfi=False, entry_emit_mode="fast_only")
            )
            g_full2.reset_dispatch_stats()
            r_gf2_oob, _, _ = g_full2.run_triton_kernel(
                sace_read_write_fast_only_k, (2,), x_vmm, y_vmm, 512, BLOCK=256, lock_ref=False
            )
            assert not r_gf2_oob.is_clean and r_gf2_oob.has_oob and r_gf2_oob.context_alive
            assert "GLOBAL_READ_OOB" in r_gf2_oob.fault_names
            assert g_full2.dispatch_stats()["lazy_checked_compiles"] >= 1

            # (c4) Selective eviction: remove ONLY ('full', True) lazy source while leaving ('write_only', True)
            #      present -> KG-Full MUST fail closed (never fall back to write_only lazy source)!
            _clear_jit_inmem_caches(sace_read_write_fast_only_k)
            th._LAZY_SRC_CACHE.pop((sha_full, mode_full), None)
            assert (sha_full, mode_wo) in th._LAZY_SRC_CACHE
            g_full3 = TritonKernelGuard(
                arena, PtxRewriteOptions(enable_sace=True, write_only_sfi=False, entry_emit_mode="fast_only")
            )
            with pytest.raises(RuntimeError, match="lazy|fail-closed|unavailable"):
                g_full3.run_triton_kernel(
                    sace_read_write_fast_only_k, (2,), x_vmm, y_vmm, 512, BLOCK=256, lock_ref=False
                )

            # (d) R1 P2-2: Fork-safe _PROCESS_CACHE_NONCE inside _unified_backend_hash()
            #     Simulated os.fork() child PID must dynamically produce a distinct CUDABackend.hash()!
            backend = CUDABackend(triton.runtime.driver.active.get_current_target())
            th.enable_triton_guard(g_full)
            try:
                parent_pid = os.getpid()
                h_parent = backend.hash()
                monkeypatch.setattr(th.os, "getpid", lambda: parent_pid + 4242)
                h_child = backend.hash()
                assert h_child != h_parent, (
                    f"Fork-safe backend hash must change when os.getpid() changes: parent={h_parent}, child={h_child}"
                )
                assert str(parent_pid + 4242) in h_child
            finally:
                th.disable_triton_guard()
        finally:
            st.lazy_single_entry = old_lazy
            th._PLANS_BY_CUBIN_HASH.clear()
            th._PLANS_BY_CUBIN_HASH.update(saved_plans)
            th._LAZY_SRC_CACHE.clear()
            th._LAZY_SRC_CACHE.update(saved_lazy)
            arena.free_all()
            if old_cache is None:
                os.environ.pop("TRITON_CACHE_DIR", None)
            else:
                os.environ["TRITON_CACHE_DIR"] = old_cache
            if old_knob is not None and hasattr(triton, "knobs") and hasattr(triton.knobs, "cache"):
                triton.knobs.cache.dir = old_knob











