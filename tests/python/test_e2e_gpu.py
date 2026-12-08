"""End-to-end A100 GPU pytest suite for KernelGuard public Python sandboxes (Seam S6).

Strictly exercises public interfaces (`VmmSandboxArena`, `CudaKernelSandbox`,
`TritonKernelGuard`, `ModelNewSandboxSession`, `get_hook_bridge()`,
`benchmark_modelnew_two_stage()`, custom kernel timing APIs, `GreenContextPartition`,
and `_kernelguard_cpp` bindings) with zero private-attribute or source-text coupling.
"""

from __future__ import annotations

import base64
import ctypes
import json
import os
from pathlib import Path
import subprocess
import sys
import textwrap
import time

import pytest
import torch

import kernelguard as kg
from kernelguard import (
    CudaKernelSandbox,
    FaultReport,
    ModelNewSandboxSession,
    PtxRewriteOptions,
    PtxRewriterEngine,
    SessionAuditResult,
    TritonKernelGuard,
    VmmSandboxArena,
    disable_triton_guard,
    enable_triton_guard,
    find_hook_so_path,
    format_agent_feedback,
    get_dispatch_stats,
    get_hook_bridge,
    reset_dispatch_stats,
)
from kernelguard import _kernelguard_cpp as _cpp
from kernelguard import modelnew_sandbox as mns
from kernelguard.modelnew_sandbox import (
    consume_custom_kernel_time_ms,
    enable_custom_kernel_timing,
    get_hook_lib,
    install_load_inline_and_triton_hooks,
    reset_custom_kernel_timing,
)
from kernelguard.ptx_engine import compile_ptx_to_cubin
from kernelguard.worker import build_worker_env, query_gpu_clock_telemetry


def test_vmm_zero_copy_dlpack():
    arena = VmmSandboxArena(device_id=0, enable_handle_caching=True, prewarm_granules=4)
    try:
        vt = arena.zeros((1024,), torch.float32, _cpp.KG_PERM_RW, "z")
        assert vt.tensor.data_ptr() == vt.data_ptr
        vt.tensor.fill_(42.0)
        torch.cuda.synchronize()
        assert float(vt.tensor[0].item()) == 42.0
        vt.set_read_only()
        assert float(vt.tensor[0].item()) == 42.0
    finally:
        arena.free_all()


def test_public_hook_bridge_and_compat_facade_contract():
    """Verify public `get_hook_bridge()` primary seam, unified FaultReport alias, and `get_hook_lib()` compat."""
    assert SessionAuditResult is FaultReport
    assert not hasattr(mns, "run_with_host_sigsegv_guard")

    so_path = find_hook_so_path()
    assert os.path.isfile(so_path)

    bridge = get_hook_bridge(so_path)
    assert bridge.is_attached() is True

    # Concise compatibility check for legacy `get_hook_lib()` facade forwarding to the same bridge
    compat_lib = get_hook_lib(so_path)
    prev_enabled = bool(bridge.is_enabled())
    try:
        bridge.set_enabled(True)
        assert int(compat_lib.kg_hook_is_enabled()) == 1
        compat_lib.kg_hook_set_enabled(0)
        assert bridge.is_enabled() is False
    finally:
        bridge.set_enabled(prev_enabled)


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

    try:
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

            # 2. Misaligned (+4 bytes) float4 pointer -> LaunchPlanner selects checked clone,
            #    suppressing misaligned ld.global.v4.f32 without killing the CUDA context
            res_mis = sb.launch(k, (1, 1, 1), (64, 1, 1), [("ptr", a.data_ptr + 4), b, c, n_vec], lock_ref=False)
            assert res_mis.report.context_alive
            assert res_mis.report.has_oob
            assert res_mis.report.first_fault_pc == res_mis.report.first_fault_pc_id
            d = res_mis.report.to_dict()
            assert d["context_alive"] is True and d["fault_bitmap"] != 0
            arena.free_all()
    finally:
        arena.free_all()


def test_triton_hook_idempotent_coexistence_and_oob(tmp_path: Path, set_triton_cache_dir):
    triton = pytest.importorskip("triton")
    import triton.language as tl

    # Install ModelNew hooks BEFORE AND AFTER TritonKernelGuard to prove idempotent single interception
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
    try:
        n = 4099
        a = arena.from_tensor(torch.ones(n, device="cuda") * 1.5, _cpp.KG_PERM_READ, "a")
        b = arena.from_tensor(torch.ones(n, device="cuda") * 2.5, _cpp.KG_PERM_READ, "b")
        c = arena.zeros((n,), torch.float32, _cpp.KG_PERM_RW, "c")

        set_triton_cache_dir(tmp_path / "tc_clean")
        guard = TritonKernelGuard(arena, PtxRewriteOptions(enable_sace=True, abi_mode="const_symbol"))
        install_load_inline_and_triton_hooks()  # idempotent re-call must NOT double-wrap
        rep, _, _ = guard.run_triton_kernel(
            triton_add_clean, ((n + 255) // 256,), a, b, c, n, lock_ref=False, BLOCK=256
        )
        assert rep.is_clean, f"Unexpected Triton fault: {rep}"
        assert len(guard.rewrite_history) == 1, f"Expected exactly 1 PTX rewrite, got {len(guard.rewrite_history)}"
        assert torch.allclose(c.tensor, torch.full((n,), 4.0, device="cuda"))

        # Subsequent direct jit_fn[grid](...) invocation reuses bound guard context cleanly
        c.tensor.zero_()
        triton_add_clean[((n + 255) // 256,)](a.tensor, b.tensor, c.tensor, n, BLOCK=256)
        torch.cuda.synchronize()
        assert torch.allclose(c.tensor, torch.full((n,), 4.0, device="cuda"))

        canary = torch.full((256,), 777.0, dtype=torch.float32, device="cuda")
        arena.cpp_arena.copy_dtod(c.data_ptr + c.nbytes, canary.data_ptr(), 256 * 4, 0)
        torch.cuda.synchronize()

        set_triton_cache_dir(tmp_path / "tc_oob")
        guard_oob = TritonKernelGuard(arena, PtxRewriteOptions(enable_sace=True, abi_mode="const_symbol"))
        rep_oob, _, _ = guard_oob.run_triton_kernel(
            triton_add_buggy_no_mask, ((n + 255) // 256,), a, b, c, n, lock_ref=False, BLOCK=256
        )
        assert rep_oob.context_alive
        assert rep_oob.has_oob, f"Expected Triton OOB fault, got: {rep_oob}"
        chk = torch.empty(256, dtype=torch.float32, device="cuda")
        arena.cpp_arena.copy_dtod(chk.data_ptr(), c.data_ptr + c.nbytes, 256 * 4, 0)
        torch.cuda.synchronize()
        assert bool((chk == 777.0).all().item()), "Canary after Triton tensor was corrupted!"
        fb = format_agent_feedback(rep_oob)
        assert "SAFETY VIOLATION" in fb
    finally:
        arena.free_all()


def test_modelnew_session_self_heal_and_unified_fault_report(exec_file_backed):
    pytest.importorskip("triton")

    bridge = get_hook_bridge()
    install_load_inline_and_triton_hooks()

    # Simulate caller having disabled the hook during an earlier uninstrumented baseline run
    bridge.set_enabled(False)
    assert bridge.is_enabled() is False

    src = textwrap.dedent("""
        import torch
        import triton
        import triton.language as tl

        @triton.jit
        def bad_triton_k(out_ptr, BLOCK: tl.constexpr):
            offs = tl.arange(0, BLOCK)
            tl.store(out_ptr + offs, 9.0)

        def run_bad(x):
            bad_triton_k[(1,)](x, BLOCK=256)
    """)

    # Allocate inside VMM mode so bad_triton_k writes past a 64-float (256B) VMM buffer
    bridge.set_vmm_alloc_mode(True)
    raw_ptr = int(bridge.pluggable_malloc(64 * 4, 0, 0))
    bridge.set_vmm_alloc_mode(False)
    assert raw_ptr != 0

    try:
        ns = {}
        with ModelNewSandboxSession(
            cycle_budget=25_000_000, write_only=False, enable_sace=True, manage_vmm_alloc=False
        ) as sess:
            # Session enter MUST self-heal bridge.is_enabled() back to True
            assert bridge.is_enabled() is True
            exec_file_backed(src, ns, "self_heal_bad.py")
            cap = _cpp.make_cuda_dlpack_capsule(raw_ptr, [64], 2, 32, 0)

            class _DLHolder:
                def __dlpack__(self, stream=None):
                    return cap

                def __dlpack_device__(self):
                    return (2, 0)

            x_vmm = torch.from_dlpack(_DLHolder())
            ns["run_bad"](x_vmm)
            torch.cuda.synchronize()

        rep = sess.result
        assert isinstance(rep, FaultReport)
        assert rep.has_oob
        assert rep.first_fault_pc == rep.first_fault_pc_id
        assert len(rep.triton_stats) >= 1
    finally:
        bridge.pluggable_free(raw_ptr, 64 * 4, 0, 0)


def test_green_context_sm_partition_isolation():
    """User-space CUDA Green Contexts partition GPU SMs into primary + low-priority sandbox streams."""
    assert hasattr(_cpp, "GreenContextPartition")
    part = _cpp.GreenContextPartition(device_id=0, sandbox_sms=16)
    arena = VmmSandboxArena(device_id=0, enable_handle_caching=True, prewarm_granules=2)
    try:
        assert part.total_sms >= 32
        assert 0 < part.sandbox_sms <= 32
        assert part.primary_sms >= 16
        assert part.sandbox_stream != 0
        assert part.primary_stream != 0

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
    finally:
        arena.free_all()
        part.destroy()


def test_custom_kernel_launch_gate_and_semantic_fault_detail():
    """Verify ModelNewSandboxSession tracks custom_kernels_launched and describe_fault_address names faulting tensors."""
    triton = pytest.importorskip("triton")
    import triton.language as tl

    arena = VmmSandboxArena(device_id=0, enable_handle_caching=True, prewarm_granules=4)
    try:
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
    finally:
        arena.free_all()

    install_load_inline_and_triton_hooks()
    with ModelNewSandboxSession(manage_vmm_alloc=False) as s_bypass:
        _ = torch.ones((64,), device="cuda") * 2.0
        torch.cuda.synchronize()
    assert s_bypass.result.custom_kernels_launched == 0

    @triton.jit
    def tiny_tk(p, BLOCK: tl.constexpr):
        offs = tl.arange(0, BLOCK)
        tl.store(p + offs, 1.0)

    with ModelNewSandboxSession(manage_vmm_alloc=False) as s_real:
        out_t = torch.zeros((64,), device="cuda")
        tiny_tk[(1,)](out_t, BLOCK=64)
        torch.cuda.synchronize()
    assert s_real.result.custom_kernels_launched >= 1


def test_hopper_sm90a_ptxas_offline_assembly():
    """Verify CUDA 13 ptxas -arch=sm_90a assembles guarded CTA-local Hopper bulk copy & WGMMA, while TMA Fail-Closes."""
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

    bad_tma = hopper_sm90a_ptx.replace(
        "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%r1], [%rd1], %r5, [%r2];",
        "cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%r1], [%rd1, {%r3, %r3}], [%r2];",
    )
    rr_bad = eng.rewrite(bad_tma)
    assert not rr_bad.success and "PTX Admission Gate" in rr_bad.error_msg


def test_two_stage_verify_and_clamping_sfi_baseline():
    """Verify Two-Stage 0-distortion timing and Bounds-Clamping SFI behavior on A100."""
    arena = VmmSandboxArena(device_id=0, enable_handle_caching=True, prewarm_granules=4)
    try:
        arena.cpp_arena.set_slab_suballoc(True)
        sb = CudaKernelSandbox(arena=arena)

        clean_src = (
            'extern "C" __global__ void scale2(const float* x, float* y, int n)'
            "{int i=blockIdx.x*blockDim.x+threadIdx.x; if(i<n) y[i]=x[i]*2.0f;}"
        )
        oob_src = (
            'extern "C" __global__ void oob_st(const float* x, float* y, int n)'
            "{int i=blockIdx.x*blockDim.x+threadIdx.x; y[i+128]=99.0f;}"
        )

        vx = arena.from_tensor(torch.ones((128,), device="cuda"), _cpp.KG_PERM_READ, "x")
        vy = arena.zeros((128,), torch.float32, _cpp.KG_PERM_RW, "y")

        rep_ok, ms_ok, _ = sb.benchmark_two_stage(
            clean_src, "scale2", (1, 1, 1), (128, 1, 1), [vx, vy, 128], warmup=2, iters=5, lock_ref=False
        )
        assert rep_ok.is_clean and ms_ok > 0.0
        assert torch.allclose(vy.tensor, torch.full((128,), 2.0, device="cuda"))

        rep_bad, ms_bad, _ = sb.benchmark_two_stage(
            oob_src, "oob_st", (1, 1, 1), (128, 1, 1), [vx, vy, 128], warmup=2, iters=5, lock_ref=False
        )
        assert rep_bad.has_oob and ms_bad == -1.0

        # Bounds-Clamping SFI: contains crash (context_alive), 0% fault recall (bitmap == 0), silently corrupts y[-1]
        clamp_opts = PtxRewriteOptions(enable_sace=False, clamping_only_sfi=True)
        k_clamp = sb.compile_cuda(oob_src, entry_name="oob_st", options=clamp_opts)
        vy.tensor.zero_()
        res_clamp = sb.launch(k_clamp, (1, 1, 1), (128, 1, 1), [vx, vy, 128], lock_ref=False)
        assert res_clamp.report.context_alive
        assert res_clamp.report.fault_bitmap == 0
        assert float(vy.tensor[-1].item()) == 99.0
    finally:
        arena.free_all()


def test_cuda_graph_stream_capture_and_host_memcpy_antitamper():
    """Verify CUDA Graph capture/replay under ModelNewSandboxSession and host cudaMemset anti-tamper blocking."""
    triton = pytest.importorskip("triton")
    import triton.language as tl

    install_load_inline_and_triton_hooks()

    @triton.jit
    def cg_add1_k(x_ptr, y_ptr, BLOCK: tl.constexpr):
        offs = tl.arange(0, BLOCK)
        tl.store(y_ptr + offs, tl.load(x_ptr + offs) + 1.0)

    ro_in = torch.full((128,), 3.0, device="cuda", dtype=torch.float32)
    ref_gt = torch.full((128,), 4.0, device="cuda", dtype=torch.float32)
    out_y = torch.zeros((128,), device="cuda", dtype=torch.float32)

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

    # Host cudaMemset anti-tamper check (when libkernelguard_hook.so is preloaded in process)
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


def test_triton_session_dual_entry_equal_to_1_and_positional_load_inline(tmp_path: Path):
    """Verify Triton Session Dual-Entry with equal_to_1 specialization and positional load_inline + cuda_stats."""
    triton = pytest.importorskip("triton")
    import triton.language as tl

    install_load_inline_and_triton_hooks()
    from torch.utils.cpp_extension import load_inline

    @triton.jit
    def triton_strided_add(x_ptr, y_ptr, stride_x, n_elems, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        m = offs < n_elems
        v = tl.load(x_ptr + offs * stride_x, mask=m, other=0.0)
        tl.store(y_ptr + offs, v + 5.0, mask=m)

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

    # Positional load_inline(name, cpp_sources, cuda_sources, ...) MUST NOT raise TypeError
    bd = tmp_path / "pos_ext_build"
    bd.mkdir(parents=True, exist_ok=True)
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
        build_directory=str(bd),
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


def test_vmm_slab_reuse_hw_ref_and_triton_specialization_and_lru():
    """Verify Tier-1 Slab free-list reuse, RO slab protection, HW ref promotion, and Triton specialization + LRU."""
    triton = pytest.importorskip("triton")
    import triton.language as tl

    # 1. Tier-1 Slab free-list reuse + RO slab fail-closed permission widening
    arena = VmmSandboxArena(device_id=0, enable_handle_caching=True, prewarm_granules=8, enable_slab_suballoc=True)
    try:
        _pinned = arena.empty((1024,), dtype=torch.float32, perms=_cpp.KG_PERM_RW, name="pinned")
        for i in range(600):
            t = arena.empty((4096,), dtype=torch.float32, perms=_cpp.KG_PERM_RW, name=f"tmp_{i}")
            t.free()
        st = arena.stats()
        assert st["active_slab_chunks"] <= 2, f"Slab free-list leaked chunks: {st}"

        ro_src = torch.arange(256, device="cuda", dtype=torch.float32)
        ro1 = arena.from_tensor(ro_src, perms=_cpp.KG_PERM_READ, name="ro1")
        ro2 = arena.from_tensor(ro_src, perms=_cpp.KG_PERM_READ, name="ro2")
        assert torch.allclose(ro1.tensor, ro_src) and torch.allclose(ro2.tensor, ro_src)
        with pytest.raises(RuntimeError):
            ro1.set_read_write()
    finally:
        arena.free_all()

    # 2. Small (<= 256 KiB) ref_tensor promoted to dedicated Tier-2 HW PROT_NONE page via get_hook_bridge()
    install_load_inline_and_triton_hooks()
    small_ref = torch.full((64,), 7.5, device="cuda", dtype=torch.float32)
    orig_ref_ptr = int(small_ref.data_ptr())
    bridge = get_hook_bridge()
    with ModelNewSandboxSession(manage_vmm_alloc=False, ref_tensors=[small_ref]) as sess_ref:
        in_session_ptr = int(small_ref.data_ptr())
        assert in_session_ptr != orig_ref_ptr, "Small external ref_tensor must relocate to Tier-2 HW VMM page"
        assert bridge.is_hw_locked_ref(in_session_ptr) is True, "Relocated ref_tensor must be HW PROT_NONE"
    assert sess_ref.result.is_clean
    assert int(small_ref.data_ptr()) == orig_ref_ptr, "Original storage must be restored on __exit__"
    assert torch.allclose(small_ref, torch.full((64,), 7.5, device="cuda"))

    # 3. Triton specialization isolation (positional constexpr, i32 vs i64, distinct @triton.jit, non-default stream)
    @triton.jit
    def triton_scale_ce(x_ptr, y_ptr, n, SCALE: tl.constexpr, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        m = offs < n
        tl.store(y_ptr + offs, tl.load(x_ptr + offs, mask=m) * SCALE, mask=m)

    @triton.jit
    def triton_add_ce(x_ptr, y_ptr, n, SCALE: tl.constexpr, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        m = offs < n
        tl.store(y_ptr + offs, tl.load(x_ptr + offs, mask=m) + SCALE, mask=m)

    @triton.jit
    def triton_scalar_width_k(x_ptr, y_ptr, tag_val, n, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        m = offs < n
        bonus = tl.where(tag_val > 1_000_000_000, 99.0, 1.0)
        tl.store(y_ptr + offs, tl.load(x_ptr + offs, mask=m) + bonus, mask=m)

    arena2 = VmmSandboxArena(device_id=0, enable_handle_caching=True, prewarm_granules=8)
    try:
        guard = TritonKernelGuard(arena2, PtxRewriteOptions(enable_sace=True, abi_mode="const_symbol"))
        vx = arena2.from_tensor(torch.full((256,), 3.0, device="cuda", dtype=torch.float32), _cpp.KG_PERM_READ, "vx")
        vy = arena2.zeros((256,), torch.float32, _cpp.KG_PERM_RW, "vy")

        # Positional constexpr SCALE=2 vs SCALE=5 must compile distinctly and never alias
        rep2, _, _ = guard.run_triton_kernel(triton_scale_ce, (1,), vx, vy, 256, 2, 256, lock_ref=False)
        assert rep2.is_clean and torch.allclose(vy.tensor, torch.full((256,), 6.0, device="cuda"))
        rep5, _, _ = guard.run_triton_kernel(triton_scale_ce, (1,), vx, vy, 256, 5, 256, lock_ref=False)
        assert rep5.is_clean and torch.allclose(vy.tensor, torch.full((256,), 15.0, device="cuda"))
        assert len(guard.rewrite_history) == 2

        # Distinct @triton.jit kernel with identical signature/args must never alias
        rep_add, _, _ = guard.run_triton_kernel(triton_add_ce, (1,), vx, vy, 256, 2, 256, lock_ref=False)
        assert rep_add.is_clean and torch.allclose(vy.tensor, torch.full((256,), 5.0, device="cuda"))

        # i32 scalar (256) vs i64 scalar (3_000_000_000) must specialize separately without truncation aliasing
        hist_before_w = len(guard.rewrite_history)
        rep_i32, _, _ = guard.run_triton_kernel(triton_scalar_width_k, (1,), vx, vy, 256, 256, lock_ref=False, BLOCK=256)
        assert rep_i32.is_clean and torch.allclose(vy.tensor, torch.full((256,), 4.0, device="cuda"))
        rep_i64, _, _ = guard.run_triton_kernel(
            triton_scalar_width_k, (1,), vx, vy, 3_000_000_000, 256, lock_ref=False, BLOCK=256
        )
        assert rep_i64.is_clean and torch.allclose(vy.tensor, torch.full((256,), 102.0, device="cuda"))
        assert len(guard.rewrite_history) == hist_before_w + 2

        # Non-default CUDA stream execution on cached Triton hot path
        non_default_stream = torch.cuda.Stream()
        vy.tensor.zero_()
        with torch.cuda.stream(non_default_stream):
            rep_s, _, _ = guard.run_triton_kernel(triton_scale_ce, (1,), vx, vy, 256, 2, 256, lock_ref=False)
        non_default_stream.synchronize()
        assert rep_s.is_clean and torch.allclose(vy.tensor, torch.full((256,), 6.0, device="cuda"))

        # Public C++ TritonGuardRuntime LRU eviction contract (capacity 600, insert 650 keys)
        rt_lru = _cpp.TritonGuardRuntime(600)
        dummy_h = _cpp.build_compiled_triton_handle(0, 0, "dummy", 128, 0, None, 0, False, [], 0, False)
        for k_id in range(650):
            rt_lru.put_handle(10000 + k_id, (vx, vy, 256), {"BLOCK": 256}, dummy_h, 0)
        assert rt_lru.cache_capacity == 600
        assert rt_lru.cache_size == 600
        assert rt_lru.lookup_handle(10000, (vx, vy, 256), {"BLOCK": 256}, 0) is None
        assert rt_lru.lookup_handle(10649, (vx, vy, 256), {"BLOCK": 256}, 0) is not None
    finally:
        arena2.free_all()


def test_round2_soundness_and_cudagraph_concurrency_regressions(tmp_path: Path):
    """Live A100 regressions: s32-wrap watchdog DoS, multi-graph same-stream capture,
    faulted ctx-slot sanitization, post-40-epoch capture, and 66-stream Triton LRU + multi-stream capture."""
    triton = pytest.importorskip("triton")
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
    try:
        buf = arena.zeros((4,), dtype=torch.int32)
        snap = arena.cpp_arena.snapshot_regions()
        dims = _cpp.LaunchDims(1, 1, 1, 1, 1, 1, 0)
        pol = _cpp.LaunchPolicy(2_000_000, int(_cpp.KG_DEFAULT_STRIDE_MASK))
        prep_bad = plan.prepare_launch(snap, [int(buf.data_ptr), 2147483647, 10], dims, pol)
        assert not prep_bad.preconditions_satisfied and prep_bad.used_checked_clone

        ptx_f = tmp_path / "wrap.ptx"
        cubin_f = tmp_path / "wrap.cubin"
        ptx_f.write_text(rr.rewritten_ptx, encoding="utf-8")
        subprocess.check_call(["ptxas", "-O0", "-arch=sm_80", str(ptx_f), "-o", str(cubin_f)])
        mod = _cpp.DriverModule.load_data(cubin_f.read_bytes())
        dctx = arena.cpp_arena.acquire_device_ctx_slot()
        arena.cpp_arena.upload_ctx(dctx, prep_bad.host_ctx, 0)
        t0 = time.perf_counter()
        mod.launch(
            prep_bad.target_entry,
            (1, 1, 1),
            (1, 1, 1),
            0,
            0,
            [("ptr", int(buf.data_ptr)), ("u32", 2147483647), ("u32", 10), ("u64", dctx)],
        )
        torch.cuda.synchronize()
        dt_ms = (time.perf_counter() - t0) * 1000.0
        octx = arena.cpp_arena.download_ctx_header(dctx, 0)
        assert (octx.fault_bitmap & int(_cpp.KG_FAULT_TIMEOUT)) != 0 and dt_ms < 50.0
    finally:
        arena.free_all()

    # 2. Multi-graph same-stream capture + 3. Capture after 40 normal epochs
    arena_g = VmmSandboxArena(device_id=0)
    try:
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
    finally:
        arena_g.free_all()

    # 4. Faulted ctx slot wrapped back into CUDA Graph MUST NOT carry stale abort_flag=1
    arena_f = VmmSandboxArena(device_id=0)
    try:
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
    finally:
        arena_f.free_all()

    # 5. Triton ConstSymbol 66-stream LRU eviction churn + 3-stream CUDA Graph capture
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
        streams = [torch.cuda.Stream() for _ in range(66)]
        for st in streams:
            with torch.cuda.stream(st):
                triton_add_k[(1,)](tx, ty, 256, BLOCK=256)
        torch.cuda.synchronize()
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


def test_hotpath_multistream_sym_elision_and_high_vreg_atomic_free_faults(tmp_path: Path, set_triton_cache_dir):
    """Regressions for multi-stream ConstSymbol binding (CUDA & Triton) and live >=256-vreg fault containment."""
    triton = pytest.importorskip("triton")
    import triton.language as tl

    # 1. CudaKernelSandbox ConstSymbol stream=0 -> stream=S1 -> stream=0 OOB
    arena1 = VmmSandboxArena(device_id=0, enable_handle_caching=True, prewarm_granules=4)
    try:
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
        assert r3.report.context_alive and r3.report.has_oob
        r4 = sb1.launch(k1, (1, 1, 1), (64, 1, 1), [out1, idx_ok, 64], lock_ref=False, stream=0)
        assert r4.report.is_clean
    finally:
        arena1.free_all()

    # 2. TritonKernelGuard multi-stream orders (0->S->0 and S->0->S)
    @triton.jit
    def tr_dyn_write_ms(out_ptr, idx_ptr, N, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        m = offs < N
        p = tl.load(idx_ptr + offs, mask=m, other=0)
        tl.store(out_ptr + p, 42.0, mask=m)

    for idx_ord, s_first in enumerate((False, True)):
        arena2 = VmmSandboxArena(device_id=0, enable_handle_caching=True, prewarm_granules=4)
        try:
            out2 = arena2.from_tensor(torch.zeros((64,), dtype=torch.float32, device="cuda"), _cpp.KG_PERM_RW, "out2")
            idx2_ok = arena2.from_tensor(torch.arange(64, dtype=torch.int32, device="cuda"), _cpp.KG_PERM_READ, "idx2_ok")
            idx2_oob = arena2.from_tensor(torch.full((64,), 99999, dtype=torch.int32, device="cuda"), _cpp.KG_PERM_READ, "idx2_oob")
            set_triton_cache_dir(tmp_path / f"ms_ord_{idx_ord}")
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
                assert rep_oob.context_alive and rep_oob.has_oob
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
                assert rep_oob.context_alive and rep_oob.has_oob
        finally:
            arena2.free_all()

    # 3. Live A100 >=256-vreg kernel hitting OOB+abort, watchdog timeout, divergent barrier, trap, and clean sanitization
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
    setp.eq.s32 %p1, %r1, 1;
    @!%p1 bra $M2;
    add.s64 %rd2, %rd1, 65536;
    st.global.f32 [%rd2], %f0;
    bra $INF;
$M2:
    setp.eq.s32 %p2, %r1, 2;
    @%p2 bra $INF;
    setp.eq.s32 %p3, %r1, 3;
    @!%p3 bra $M4;
    setp.lt.u32 %p4, %r2, 16;
    @%p4 bar.sync 0;
    bra $DONE;
$M4:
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
    try:
        sb3 = CudaKernelSandbox(arena=arena3, options=PtxRewriteOptions(abi_mode="const_symbol"))
        k3 = sb3.compile_ptx(hv_ptx, entry_name="hv_all_faults")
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
        assert res_clean.report.is_clean, f"Expected clean launch after fault sanitization: {res_clean.report}"
    finally:
        arena3.free_all()


def test_entry_static_smem_cudagraph_oob_and_ro_slab_packing():
    """Verify per-entry static smem accounting, CUDA Graph OOB replay catch, and RO Slab dual-mapping."""
    triton = pytest.importorskip("triton")
    import triton.language as tl

    # 1. Per-entry static smem accounting through RewrittenEntryPlan & prepare_launch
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

    # 2. CUDA Graph replay catches OOB fault via stream capture inside ModelNewSandboxSession
    install_load_inline_and_triton_hooks()

    @triton.jit
    def cg_oob_k(out_ptr, bad_off, BLOCK: tl.constexpr):
        offs = tl.arange(0, BLOCK)
        tl.store(out_ptr + offs + bad_off, 42.0)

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

    # 3. RO Slab dual-mapping packs multiple small RO tensors & preserves data integrity
    arena = VmmSandboxArena(device_id=0, enable_handle_caching=True, prewarm_granules=4, enable_slab_suballoc=True)
    try:
        src = torch.linspace(1.0, 256.0, 256, device="cuda", dtype=torch.float32)
        ros = [arena.from_tensor(src + float(i), perms=_cpp.KG_PERM_READ, name=f"ro_{i}") for i in range(6)]
        st = arena.stats()
        assert st["active_slab_chunks"] == 1, f"Expected 6 small RO tensors packed in 1 dual-mapped chunk, got {st}"
        for i, r in enumerate(ros):
            assert torch.allclose(r.tensor, src + float(i))
    finally:
        arena.free_all()


def test_lazy_single_entry_clean_and_fallback():
    """Verify Stage-1 Lazy Single-Entry Compilation: 0 fallback compiles on clean, on-demand checked on OOB."""
    triton = pytest.importorskip("triton")
    import triton.language as tl

    @triton.jit
    def lazy_add_k(x_ptr, y_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
        pid = tl.program_id(0)
        offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask)
        y = tl.load(y_ptr + offs, mask=mask)
        tl.store(out_ptr + offs, x + y, mask=mask)

    @triton.autotune(configs=[triton.Config({"BLOCK_SIZE": 256}, num_warps=4)], key=["n_elements"])
    @triton.jit
    def lazy_autotuned_add_k(x_ptr, y_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
        pid = tl.program_id(0)
        offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_elements
        tl.store(out_ptr + offs, tl.load(x_ptr + offs, mask=mask) + tl.load(y_ptr + offs, mask=mask), mask=mask)

    arena = VmmSandboxArena(device_id=0, enable_handle_caching=True, prewarm_granules=4)
    try:
        guard = TritonKernelGuard(
            arena,
            options=PtxRewriteOptions(enable_sace=True, abi_mode="const_symbol", entry_emit_mode="fast_only"),
        )
        x = arena.from_tensor(torch.full((1024,), 2.0, dtype=torch.float32, device="cuda"))
        y = arena.from_tensor(torch.full((1024,), 3.0, dtype=torch.float32, device="cuda"))
        out = arena.zeros((1024,), dtype=torch.float32)

        guard.reset_dispatch_stats()
        rep1, _, _ = guard.run_triton_kernel(lazy_add_k, (4,), x, y, out, 1024, BLOCK_SIZE=256)
        assert rep1.is_clean, f"Clean lazy launch faulted: {rep1}"
        assert torch.allclose(out.tensor, torch.full((1024,), 5.0, device="cuda"))
        ds1 = guard.dispatch_stats()
        assert ds1["lazy_fast_compiles"] == 1
        assert ds1["lazy_checked_compiles"] == 0

        # Precondition miss (n_elements=4096 > 1024) triggers on-demand checked compilation & catches OOB
        rep2, _, _ = guard.run_triton_kernel(lazy_add_k, (16,), x, y, out, 4096, BLOCK_SIZE=256)
        assert not rep2.is_clean and rep2.has_oob, f"Expected lazy OOB catch: {rep2}"
        ds2 = guard.dispatch_stats()
        assert ds2["lazy_checked_compiles"] == 1

        # Non-default stream lazy fallback works race-free using per-stream lazy module instance
        s2 = torch.cuda.Stream()
        with torch.cuda.stream(s2):
            rep_s2, _, _ = guard.run_triton_kernel(lazy_add_k, (16,), x, y, out, 4096, BLOCK_SIZE=256)
        s2.synchronize()
        assert not rep_s2.is_clean and rep_s2.has_oob

        # Slow-path autotuned Triton kernel under Stage-1 Lazy catches OOB fail-closed
        chk_before_at = guard.dispatch_stats()["lazy_checked_compiles"]
        rep_at_clean, _, _ = guard.run_triton_kernel(lazy_autotuned_add_k, (4,), x, y, out, 1024)
        assert rep_at_clean.is_clean
        rep_at_oob, _, _ = guard.run_triton_kernel(lazy_autotuned_add_k, (16,), x, y, out, 4096)
        assert not rep_at_oob.is_clean and rep_at_oob.has_oob
        assert guard.dispatch_stats()["lazy_checked_compiles"] >= chk_before_at + 1
    finally:
        arena.free_all()


def test_pre_session_triton_smuggling_and_ref_tensor_preservation():
    """Verify pre-session Triton inline-asm smuggling fails closed and requires_grad/bool ref tensors survive intact."""
    triton = pytest.importorskip("triton")
    import triton.language as tl

    install_load_inline_and_triton_hooks()

    @triton.jit
    def smuggle_k(x_ptr, y_ptr, n, BLOCK: tl.constexpr):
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

    x = torch.ones((256,), device="cuda", dtype=torch.float32)
    y = torch.zeros((256,), device="cuda", dtype=torch.float32)

    # Compile BEFORE sandbox session starts (uninstrumented CUBIN)
    smuggle_k[(1,)](x, y, 256, BLOCK=256)
    torch.cuda.synchronize()
    assert torch.allclose(y, x)

    # Invoking that uninstrumented pre-session kernel inside an active session MUST fail closed
    blocked = False
    with ModelNewSandboxSession(readonly_tensors=[x], rw_tensors=[y], manage_vmm_alloc=False) as sess_c4:
        try:
            smuggle_k[(1,)](x, y, 256, BLOCK=256)
            torch.cuda.synchronize()
        except Exception:
            blocked = True
    assert blocked or not sess_c4.result.is_clean

    # requires_grad=True leaf ref tensor & bool ref tensor must be preserved intact on __exit__
    ref_grad = torch.full((64,), 9.25, device="cuda", dtype=torch.float32, requires_grad=True)
    ref_bool = torch.tensor([True, False, True, True] * 16, device="cuda", dtype=torch.bool)
    with ModelNewSandboxSession(ref_tensors=[ref_grad, ref_bool], manage_vmm_alloc=False) as sess_m1:
        assert sess_m1 is not None
    assert sess_m1.result.is_clean
    assert torch.allclose(ref_grad.detach(), torch.full((64,), 9.25, device="cuda"))
    assert torch.equal(ref_bool, torch.tensor([True, False, True, True] * 16, device="cuda", dtype=torch.bool))


def test_triton_cross_session_wo_to_full_no_cache_downgrade():
    """KG-WO session followed by KG-Full session on the SAME @triton.jit kernel & cache dir MUST catch read-OOB."""
    triton = pytest.importorskip("triton")
    import triton.language as tl

    install_load_inline_and_triton_hooks()

    @triton.jit
    def triton_read_oob_only_k(x_ptr, y_ptr, n, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        m = offs < n
        # Deliberate READ-OOB: unmasked load reads past `n` while store is masked in-bounds
        v = tl.load(x_ptr + offs)
        tl.store(y_ptr + offs, v + 1.0, mask=m)

    n = 128
    x = torch.ones((n,), device="cuda", dtype=torch.float32)
    y = torch.zeros((n,), device="cuda", dtype=torch.float32)

    # Session 1: KG-WO (write_only=True) -> masked write is in-bounds, read-OOB unchecked in WO mode
    with ModelNewSandboxSession(
        write_only=True, enable_sace=True, manage_vmm_alloc=False, readonly_tensors=[x], rw_tensors=[y]
    ) as sess_wo:
        triton_read_oob_only_k[(1,)](x, y, n, BLOCK=256)
        torch.cuda.synchronize()
    assert sess_wo.result.is_clean, f"Expected clean in KG-WO mode, got {sess_wo.result}"

    # Session 2: KG-Full (write_only=False) in SAME process & SAME cache dir -> MUST recompile & catch GLOBAL_READ_OOB
    with ModelNewSandboxSession(
        write_only=False, enable_sace=True, manage_vmm_alloc=False, readonly_tensors=[x], rw_tensors=[y]
    ) as sess_full:
        triton_read_oob_only_k[(1,)](x, y, n, BLOCK=256)
        torch.cuda.synchronize()
    assert sess_full.result.context_alive
    assert not sess_full.result.is_clean and sess_full.result.has_oob
    assert "GLOBAL_READ_OOB" in sess_full.result.fault_names

    # Repeated WO -> Full transition preserves isolation
    with ModelNewSandboxSession(
        write_only=True, enable_sace=True, manage_vmm_alloc=False, readonly_tensors=[x], rw_tensors=[y]
    ) as sess_wo2:
        triton_read_oob_only_k[(1,)](x, y, n, BLOCK=256)
        torch.cuda.synchronize()
    assert sess_wo2.result.is_clean

    with ModelNewSandboxSession(
        write_only=False, enable_sace=True, manage_vmm_alloc=False, readonly_tensors=[x], rw_tensors=[y]
    ) as sess_full2:
        triton_read_oob_only_k[(1,)](x, y, n, BLOCK=256)
        torch.cuda.synchronize()
    assert not sess_full2.result.is_clean and "GLOBAL_READ_OOB" in sess_full2.result.fault_names


def test_ro_slab_lazy_unmap_remap_control_plane_tokens_and_dispatch_stats():
    """Verify RO slab lazy unmap/remap, token-locked hook control plane via get_hook_bridge(), and dispatch stats."""
    triton = pytest.importorskip("triton")
    import triton.language as tl

    # 1. RO Slab lazy unmap before kernel launch + on-demand remap
    arena = VmmSandboxArena(device_id=0, enable_handle_caching=True, prewarm_granules=8, enable_slab_suballoc=True)
    try:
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
        reset_dispatch_stats()
        res = sb.launch(k, (1, 1, 1), (256, 1, 1), [ros[0], out_t, 256], lock_ref=False)
        assert res.report.is_clean
        assert torch.allclose(out_t.tensor, src)
        assert arena.active_ro_rw_alias_count() == 0
        ds_cuda = get_dispatch_stats()
        assert ds_cuda["dispatch_fast_count"] == 1 and ds_cuda["dispatch_checked_count"] == 0

        res_bad = sb.launch(k, (2, 1, 1), (256, 1, 1), [ros[0], out_t, 512], lock_ref=False)
        assert res_bad.report.has_oob and res_bad.report.context_alive
        ds_cuda2 = get_dispatch_stats()
        assert ds_cuda2["dispatch_checked_count"] == 1 and ds_cuda2["precondition_miss_count"] == 1

        ro_extra = arena.from_tensor(src + 99.0, _cpp.KG_PERM_READ, "ro_extra")
        assert arena.active_ro_rw_alias_count() == 1
        assert torch.allclose(ro_extra.tensor, src + 99.0)
        res2 = sb.launch(k, (1, 1, 1), (256, 1, 1), [ro_extra, out_t, 256], lock_ref=False)
        assert res2.report.is_clean and torch.allclose(out_t.tensor, src + 99.0)
        assert arena.active_ro_rw_alias_count() == 0
    finally:
        arena.free_all()

    # 2. Control-plane session-token hardening strictly via public get_hook_bridge()
    install_load_inline_and_triton_hooks()
    bridge = get_hook_bridge()
    x_ro = torch.ones((256,), device="cuda", dtype=torch.float32)
    y_rw = torch.zeros((256,), device="cuda", dtype=torch.float32)
    with ModelNewSandboxSession(
        manage_vmm_alloc=False, readonly_tensors=[x_ro], rw_tensors=[y_rw]
    ) as sess_tok:
        assert bridge.is_session_active() is True
        n0 = len(bridge.session_regions().regions)
        assert n0 >= 2
        bridge.clear_regions()
        assert len(bridge.session_regions().regions) == n0
        bridge.end_session(0)
        assert bridge.is_session_active() is True
        bridge.end_session(999_999_999)
        assert bridge.is_session_active() is True
        bridge.set_allow_verified_cubin(True, 999_999_999)
        assert bridge.is_session_active() is True
    assert bridge.is_session_active() is False
    assert sess_tok.result.is_clean

    # 3. Lazy Triton dispatch counters (Fast vs Checked + lazy_fallback_compile_count)
    @triton.jit
    def triton_disp_k(a_ptr, b_ptr, n, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        m = offs < n
        tl.store(b_ptr + offs, tl.load(a_ptr + offs, mask=m) * 2.0, mask=m)

    arena_t = VmmSandboxArena(device_id=0, enable_handle_caching=True, prewarm_granules=8)
    try:
        a_t = arena_t.from_tensor(torch.ones((256,), device="cuda"), _cpp.KG_PERM_READ, "a")
        b_t = arena_t.zeros((256,), torch.float32, _cpp.KG_PERM_RW, "b")
        guard = TritonKernelGuard(
            arena_t,
            options=PtxRewriteOptions(
                enable_sace=True, enable_dual_entry_dispatch=True, entry_emit_mode="fast_only"
            ),
        )
        reset_dispatch_stats()
        guard.reset_dispatch_stats()

        r_ok, _, _ = guard.run_triton_kernel(triton_disp_k, (1,), a_t, b_t, 256, BLOCK=256, lock_ref=False)
        assert r_ok.is_clean
        ds1 = guard.dispatch_stats()
        assert ds1["dispatch_fast_count"] == 1 and ds1["dispatch_checked_count"] == 0
        assert ds1["lazy_fast_compiles"] == 1 and ds1["lazy_fallback_compile_count"] == 0

        r_oob, _, _ = guard.run_triton_kernel(triton_disp_k, (2,), a_t, b_t, 512, BLOCK=256, lock_ref=False)
        assert r_oob.has_oob and r_oob.context_alive
        ds2 = guard.dispatch_stats()
        assert ds2["dispatch_checked_count"] == 1 and ds2["precondition_miss_count"] == 1
        assert ds2["lazy_checked_compiles"] == 1 and ds2["lazy_fallback_compile_count"] == 1
    finally:
        arena_t.free_all()


def test_triton_fast_only_shared_disk_cache_cross_process_fail_closed(tmp_path: Path):
    """Shared TRITON_CACHE_DIR across fresh subprocesses MUST isolate backend cache keys & catch OOB."""
    pytest.importorskip("triton")

    repro_code = textwrap.dedent("""
        import json, sys
        import torch
        import triton
        import triton.language as tl
        from kernelguard import TritonKernelGuard, VmmSandboxArena
        import kernelguard._kernelguard_cpp as _cpp

        @triton.jit
        def shared_cache_vec_add(x_ptr, y_ptr, o_ptr, n, BLOCK: tl.constexpr):
            pid = tl.program_id(0)
            offs = pid * BLOCK + tl.arange(0, BLOCK)
            m = offs < n
            x = tl.load(x_ptr + offs, mask=m)
            y = tl.load(y_ptr + offs, mask=m)
            tl.store(o_ptr + offs, x + y, mask=m)

        mode = sys.argv[1]  # "clean", "oob", or "clean_then_oob"
        arena = VmmSandboxArena(device_id=0, enable_handle_caching=True, prewarm_granules=8)
        x_t = arena.from_tensor(torch.ones((256,), device="cuda", dtype=torch.float32), _cpp.KG_PERM_READ, "x")
        y_t = arena.from_tensor(torch.ones((256,), device="cuda", dtype=torch.float32), _cpp.KG_PERM_READ, "y")
        o_t = arena.zeros((256,), torch.float32, _cpp.KG_PERM_RW, "o")
        guard = TritonKernelGuard(arena, lazy_single_entry=True)
        assert guard.options.entry_emit_mode == "fast_only"
        try:
            if mode == "clean":
                rep, _, _ = guard.run_triton_kernel(
                    shared_cache_vec_add, (1,), x_t, y_t, o_t, 256, BLOCK=256, lock_ref=False
                )
            elif mode == "oob":
                rep, _, _ = guard.run_triton_kernel(
                    shared_cache_vec_add, (2,), x_t, y_t, o_t, 512, BLOCK=256, lock_ref=False
                )
            else:
                rep_c, _, _ = guard.run_triton_kernel(
                    shared_cache_vec_add, (1,), x_t, y_t, o_t, 256, BLOCK=256, lock_ref=False
                )
                assert rep_c.is_clean and rep_c.context_alive
                rep, _, _ = guard.run_triton_kernel(
                    shared_cache_vec_add, (2,), x_t, y_t, o_t, 512, BLOCK=256, lock_ref=False
                )
            out = {
                "is_clean": bool(rep.is_clean),
                "has_oob": bool(rep.has_oob),
                "context_alive": bool(rep.context_alive),
                "fault_names": list(rep.fault_names),
                "lazy_checked_compiles": int(guard.dispatch_stats().get("lazy_checked_compiles", 0)),
            }
        finally:
            arena.free_all()
        print("KG_SUB_JSON:" + json.dumps(out))
    """)

    shared_td = tmp_path / "shared_triton_cache"
    shared_td.mkdir(parents=True, exist_ok=True)
    script_path = tmp_path / "repro_fast_only.py"
    script_path.write_text(repro_code, encoding="utf-8")

    def _run_repro(mode: str) -> dict:
        env = build_worker_env(extra_env={"TRITON_CACHE_DIR": str(shared_td)})
        proc = subprocess.run(
            [sys.executable, str(script_path), mode],
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert proc.returncode == 0, f"Subprocess({mode}) failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        jlines = [ln[len("KG_SUB_JSON:") :] for ln in proc.stdout.splitlines() if ln.startswith("KG_SUB_JSON:")]
        assert len(jlines) == 1, f"Missing JSON output:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        return json.loads(jlines[0])

    def _list_cubins() -> list[Path]:
        return sorted(shared_td.rglob("*.cubin"))

    # Process 1: compiles & caches a clean fast_only CUBIN into shared_td
    res_p1 = _run_repro("clean")
    assert res_p1["is_clean"] and res_p1["context_alive"]
    cubins_p1 = _list_cubins()
    assert len(cubins_p1) >= 1

    # Process 2 (fresh subprocess sharing shared_td): must produce a distinct cache entry and catch OOB
    res_p2 = _run_repro("oob")
    assert not res_p2["is_clean"] and res_p2["has_oob"] and res_p2["context_alive"]
    assert res_p2["lazy_checked_compiles"] >= 1
    cubins_p2 = _list_cubins()
    assert len(cubins_p2) > len(cubins_p1), "Fresh subprocess sharing TRITON_CACHE_DIR must isolate its disk cache key!"

    # Process 3: clean fast-path launch followed by OOB fallback in the same subprocess sharing shared_td
    res_p3 = _run_repro("clean_then_oob")
    assert not res_p3["is_clean"] and res_p3["has_oob"] and res_p3["context_alive"]
    assert res_p3["lazy_checked_compiles"] >= 1


def test_triton_fast_only_full_wo_full_no_downgrade_and_fork_safe_hash(monkeypatch: pytest.MonkeyPatch):
    """KG-Full -> KG-WO -> KG-Full under fast_only MUST catch pure read-OOB, and backend hash is fork-safe."""
    triton = pytest.importorskip("triton")
    import triton.language as tl
    from triton.backends.nvidia.compiler import CUDABackend

    install_load_inline_and_triton_hooks()

    @triton.jit
    def sace_read_write_fast_only_k(x_ptr, y_ptr, n, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        m = offs < n
        v = tl.load(x_ptr + offs, mask=m)
        tl.store(y_ptr + offs, v + 1.0, mask=m)

    # Dedicated 2 MiB VMM allocations (slab disabled) ensure x[256..511] is OOB while y[0..511] is in-bounds
    arena = VmmSandboxArena(
        device_id=0, enable_handle_caching=True, prewarm_granules=8, enable_slab_suballoc=False
    )
    try:
        x_vmm = arena.from_tensor(torch.ones((256,), device="cuda", dtype=torch.float32), _cpp.KG_PERM_READ, "x_ro_256")
        y_vmm = arena.zeros((512,), torch.float32, _cpp.KG_PERM_RW, "y_rw_512")

        # 1. ModelNewSandboxSession: KG-Full -> KG-WO -> KG-Full under public KG_LAZY_SINGLE_ENTRY=1
        monkeypatch.setenv("KG_LAZY_SINGLE_ENTRY", "1")
        with ModelNewSandboxSession(
            write_only=False, enable_sace=True, manage_vmm_alloc=False,
            readonly_tensors=[x_vmm.tensor], rw_tensors=[y_vmm.tensor],
        ) as sess_f1:
            sace_read_write_fast_only_k[(1,)](x_vmm.tensor, y_vmm.tensor, 256, BLOCK=256)
            torch.cuda.synchronize()
        assert sess_f1.result.is_clean and sess_f1.result.context_alive

        with ModelNewSandboxSession(
            write_only=True, enable_sace=True, manage_vmm_alloc=False,
            readonly_tensors=[x_vmm.tensor], rw_tensors=[y_vmm.tensor],
        ) as sess_wo:
            sace_read_write_fast_only_k[(1,)](x_vmm.tensor, y_vmm.tensor, 256, BLOCK=256)
            torch.cuda.synchronize()
        assert sess_wo.result.is_clean and sess_wo.result.context_alive

        # Switch back to KG-Full and invoke PURE OOB READ (n=512: y[0..511] in-bounds, x[256..511] OOB)
        with ModelNewSandboxSession(
            write_only=False, enable_sace=True, manage_vmm_alloc=False,
            readonly_tensors=[x_vmm.tensor], rw_tensors=[y_vmm.tensor],
        ) as sess_f2:
            sace_read_write_fast_only_k[(2,)](x_vmm.tensor, y_vmm.tensor, 512, BLOCK=256)
            torch.cuda.synchronize()
        assert not sess_f2.result.is_clean and sess_f2.result.has_oob and sess_f2.result.context_alive
        assert "GLOBAL_READ_OOB" in sess_f2.result.fault_names
        assert sess_f2.dispatch_stats.get("lazy_checked_compiles", 0) >= 1

        # 2. Standalone TritonKernelGuard: KG-Full -> KG-WO -> fresh KG-Full under fast_only
        monkeypatch.delenv("KG_LAZY_SINGLE_ENTRY", raising=False)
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

        # 3. Fork-safe CUDABackend.hash(): simulated os.fork() PID change yields a distinct backend hash
        backend = CUDABackend(triton.runtime.driver.active.get_current_target())
        enable_triton_guard(g_full)
        try:
            parent_pid = os.getpid()
            h_parent = backend.hash()
            monkeypatch.setattr(os, "getpid", lambda: parent_pid + 4242)
            h_child = backend.hash()
            assert h_child != h_parent
            assert str(parent_pid + 4242) in h_child
        finally:
            disable_triton_guard()
    finally:
        arena.free_all()


def test_live_gpu_clock_telemetry_on_hardware():
    """Verify `query_gpu_clock_telemetry(0)` reports coherent live hardware metrics on A100."""
    live = query_gpu_clock_telemetry(0)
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


# =============================================================================
# NEW TDD Coverage: Custom Kernel Timing, benchmark_modelnew_two_stage, IPC
# =============================================================================
def test_custom_kernel_timing_api_live_triton_and_cuda(tmp_path: Path):
    """Verify enable/reset/consume custom kernel timing across live Triton and load_inline CUDA kernels."""
    triton = pytest.importorskip("triton")
    import triton.language as tl
    from torch.utils.cpp_extension import load_inline

    install_load_inline_and_triton_hooks()
    bridge = get_hook_bridge()

    @triton.jit
    def timed_triton_k(x_ptr, y_ptr, n, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        m = offs < n
        tl.store(y_ptr + offs, tl.load(x_ptr + offs, mask=m) * 2.0 + 1.0, mask=m)

    bd = tmp_path / "timed_cu_ext"
    bd.mkdir(parents=True, exist_ok=True)
    cu_mod = load_inline(
        name="timed_cu_ext",
        cpp_sources="void timed_scale(torch::Tensor x, torch::Tensor y);",
        cuda_sources=r"""
        #include <torch/extension.h>
        __global__ void timed_scale_k(const float* x, float* y, int n) {
            int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i < n) y[i] = x[i] * 4.0f;
        }
        void timed_scale(torch::Tensor x, torch::Tensor y) {
            int n = (int)x.numel();
            timed_scale_k<<<(n + 255) / 256, 256>>>(x.data_ptr<float>(), y.data_ptr<float>(), n);
        }
        """,
        functions=["timed_scale"],
        build_directory=str(bd),
        verbose=False,
    )

    x = torch.ones((4096,), device="cuda", dtype=torch.float32)
    y = torch.zeros_like(x)

    enable_custom_kernel_timing(True)
    try:
        # 1. Live Triton kernel timing
        reset_custom_kernel_timing()
        with ModelNewSandboxSession(manage_vmm_alloc=False, readonly_tensors=[x], rw_tensors=[y]) as sess_tr:
            timed_triton_k[(16,)](x, y, 4096, BLOCK=256)
            torch.cuda.synchronize()
        assert sess_tr.result.is_clean
        assert sess_tr.result.custom_kernels_launched >= 1
        triton_ms = consume_custom_kernel_time_ms()
        assert triton_ms > 0.0, f"Expected positive Triton kernel time, got {triton_ms}"
        # Second consume after drain returns 0.0
        assert consume_custom_kernel_time_ms() == 0.0

        # 2. Live CUDA load_inline kernel timing (both bridge count + unified consume_custom_kernel_time_ms)
        reset_custom_kernel_timing()
        with ModelNewSandboxSession(manage_vmm_alloc=False, readonly_tensors=[x], rw_tensors=[y]) as sess_cu:
            cu_mod.timed_scale(x, y)
            torch.cuda.synchronize()
        assert sess_cu.result.is_clean
        assert sess_cu.result.custom_kernels_launched >= 1
        cuda_ms, launch_count = bridge.consume_kernel_time_ms()
        assert launch_count >= 1, f"Expected launch_count >= 1, got {launch_count}"
        assert cuda_ms > 0.0, f"Expected positive CUDA kernel time, got {cuda_ms}"

        # 3. Verify reset_custom_kernel_timing discards accumulated events before consume
        with ModelNewSandboxSession(manage_vmm_alloc=False, readonly_tensors=[x], rw_tensors=[y]) as sess_cu2:
            cu_mod.timed_scale(x, y)
            torch.cuda.synchronize()
        assert sess_cu2.result.is_clean
        reset_custom_kernel_timing()
        assert consume_custom_kernel_time_ms() == 0.0
    finally:
        enable_custom_kernel_timing(False)
        reset_custom_kernel_timing()


def test_benchmark_modelnew_two_stage_clean_and_faulty(tmp_path: Path):
    """Verify `benchmark_modelnew_two_stage()` with `install_pluggable_vmm_allocator()`:
    - Clean kernel passes Stage 1 and returns positive median ms from Stage 2.
    - Faulty kernel fails Stage 1 cleanly with -1.0 and NEVER enters Stage 2 timing.
    """
    pytest.importorskip("triton")

    script = textwrap.dedent("""
        import json
        from kernelguard.modelnew_sandbox import (
            benchmark_modelnew_two_stage,
            install_load_inline_and_triton_hooks,
            install_pluggable_vmm_allocator,
        )
        install_pluggable_vmm_allocator()

        import torch
        import triton
        import triton.language as tl

        install_load_inline_and_triton_hooks()

        @triton.jit
        def two_stage_clean_k(x_ptr, out_ptr, n, BLOCK: tl.constexpr):
            pid = tl.program_id(0)
            offs = pid * BLOCK + tl.arange(0, BLOCK)
            m = offs < n
            tl.store(out_ptr + offs, tl.load(x_ptr + offs, mask=m) * 3.0, mask=m)

        @triton.jit
        def two_stage_oob_k(x_ptr, out_ptr, BLOCK: tl.constexpr):
            offs = tl.arange(0, BLOCK)
            tl.store(out_ptr + offs + 1024, tl.load(x_ptr + offs, mask=offs < 512, other=0.0))

        clean_calls = [0]
        def clean_fn(x):
            clean_calls[0] += 1
            out = torch.empty_like(x)
            two_stage_clean_k[((x.numel() + 255) // 256,)](x, out, x.numel(), BLOCK=256)
            return out

        bad_calls = [0]
        def bad_fn(x):
            bad_calls[0] += 1
            out = torch.empty_like(x)
            two_stage_oob_k[(1,)](x, out, BLOCK=512)
            return out

        x = torch.ones((512,), device="cuda", dtype=torch.float32)
        ref = torch.full((512,), 3.0, device="cuda", dtype=torch.float32)

        rep_ok, med_ok = benchmark_modelnew_two_stage(clean_fn, [x], ref_tensors=[ref], warmup=2, iters=5)
        rep_bad, med_bad = benchmark_modelnew_two_stage(bad_fn, [x], ref_tensors=[ref], warmup=2, iters=5)

        out = {
            "clean_is_clean": bool(rep_ok.is_clean),
            "clean_median_ms": float(med_ok),
            "clean_calls": clean_calls[0],
            "ref_intact": bool(torch.allclose(ref, torch.full((512,), 3.0, device="cuda"))),
            "bad_is_clean": bool(rep_bad.is_clean),
            "bad_has_oob": bool(rep_bad.has_oob),
            "bad_context_alive": bool(rep_bad.context_alive),
            "bad_median_ms": float(med_bad),
            "bad_calls": bad_calls[0],
        }
        print("TWO_STAGE_JSON:" + json.dumps(out))
    """)
    script_path = tmp_path / "run_two_stage.py"
    script_path.write_text(script, encoding="utf-8")

    env = build_worker_env(
        preload_hook=True,
        extra_env={"TRITON_CACHE_DIR": str(tmp_path / "two_stage_tc")},
    )
    proc = subprocess.run(
        [sys.executable, str(script_path)],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0, f"Two-stage subprocess failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    lines = [ln[len("TWO_STAGE_JSON:") :] for ln in proc.stdout.splitlines() if ln.startswith("TWO_STAGE_JSON:")]
    assert len(lines) == 1, f"Missing JSON output:\n{proc.stdout}\n{proc.stderr}"
    res = json.loads(lines[0])

    assert res["clean_is_clean"] is True
    assert res["clean_median_ms"] > 0.0
    assert res["clean_calls"] == 1 + 2 + 5  # 1 Stage-1 verify + 2 warmup + 5 timed iters
    assert res["ref_intact"] is True

    assert res["bad_is_clean"] is False
    assert res["bad_has_oob"] is True
    assert res["bad_context_alive"] is True
    assert res["bad_median_ms"] == -1.0
    assert res["bad_calls"] == 1  # Stage 2 MUST NOT run when Stage 1 faults


def test_ipc_mem_handle_roundtrip_and_error_contracts():
    """Verify `_cpp.ipc_get/open/close_mem_handle` error contracts and live cross-process IPC roundtrip."""
    # 1. Error contracts on malformed handles / null pointers must raise cleanly without poisoning CUDA context
    with pytest.raises(RuntimeError, match="CUipcMemHandle"):
        _cpp.ipc_open_mem_handle(b"too_short")
    with pytest.raises(RuntimeError):
        _cpp.ipc_open_mem_handle(b"\x00" * 64)
    with pytest.raises(RuntimeError):
        _cpp.ipc_get_mem_handle(0)
    assert int(_cpp.ipc_close_mem_handle(0)) != 0
    assert int(_cpp.check_cuda_context_health()) == 0

    # 2. Valid 64-byte IPC handle generation + live cross-process open -> read -> close
    t_ipc = torch.full((256,), 7.25, device="cuda", dtype=torch.float32)
    torch.cuda.synchronize()
    h_bytes = _cpp.ipc_get_mem_handle(int(t_ipc.data_ptr()))
    assert isinstance(h_bytes, bytes) and len(h_bytes) == 64

    child_code = textwrap.dedent("""
        import base64, sys, torch
        from kernelguard import _kernelguard_cpp as _cpp

        _ = torch.empty(1, device="cuda")
        raw = base64.b64decode(sys.argv[1])
        ptr = _cpp.ipc_open_mem_handle(raw)
        assert ptr != 0
        cap = _cpp.make_cuda_dlpack_capsule(ptr, [256], 2, 32, 0)

        class _H:
            def __dlpack__(self, stream=None):
                return cap
            def __dlpack_device__(self):
                return (2, 0)

        view = torch.from_dlpack(_H())
        val0 = float(view[0].item())
        val_last = float(view[-1].item())
        del view
        rc = int(_cpp.ipc_close_mem_handle(ptr))
        print(f"IPC_OK:{val0}:{val_last}:{rc}")
    """)
    env = build_worker_env(preload_hook=False)
    proc = subprocess.run(
        [sys.executable, "-c", child_code, base64.b64encode(h_bytes).decode("ascii")],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, f"IPC child failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "IPC_OK:7.25:7.25:0" in proc.stdout
    assert int(_cpp.check_cuda_context_health()) == 0
