"""Pure-CPU unit tests for KernelGuard Python facades and benchmark harness (Seams S6 & S7).

Zero top-level `torch` or `triton` imports: every test runs with `CUDA_VISIBLE_DEVICES=""`
and verifies pure-CPU public contracts across telemetry, PTX options, wild CUDA task specs,
nested comparison helpers, and worker lifecycle utilities.
"""

from __future__ import annotations

import json
import linecache
import os
from pathlib import Path
import subprocess
import sys
import textwrap
import time
from typing import Any

import pytest

from benchmarks.harness.wild_cuda_tasks import (
    build_wild_cuda_tasks,
    extract_cuda_code,
    launch_spec_for_kind,
)
from kernelguard.ptx_engine import PtxRewriteOptions, PtxRewriterEngine
from kernelguard.telemetry import (
    FaultReport,
    KG_FAULT_BARRIER_DIVERGENT,
    KG_FAULT_DEVICE_ASSERT,
    KG_FAULT_GLOBAL_READ_OOB,
    KG_FAULT_GLOBAL_WRITE_OOB,
    KG_FAULT_HOST_LAUNCH_FLOOD,
    KG_FAULT_LOCAL_OOB,
    KG_FAULT_NONE,
    KG_FAULT_REWARD_TAMPER,
    KG_FAULT_SHARED_OOB,
    KG_FAULT_TIMEOUT,
    KG_FAULT_UNMAPPED_PTR,
    KG_FAULT_UNSAFE_PTX,
    SessionAuditResult,
    decode_fault_bitmap,
    format_agent_feedback,
)
import kernelguard.worker as kg_worker


# =============================================================================
# Pure-CPU import isolation check (no torch, no triton, no GPU)
# =============================================================================
def test_pure_cpu_core_modules_import_without_torch_or_triton():
    """Core pure-CPU modules must import and execute cleanly even when `torch` and `triton` are absent."""
    repo_root = Path(__file__).resolve().parents[2]
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["PYTHONPATH"] = f"{repo_root}:{repo_root / 'python'}"

    probe = textwrap.dedent("""
        import sys
        sys.modules["torch"] = None
        sys.modules["triton"] = None

        import kernelguard.telemetry as tel
        import kernelguard.ptx_engine as pe
        import benchmarks.harness.wild_cuda_tasks as wct

        assert "torch" not in sys.modules or sys.modules["torch"] is None
        assert "triton" not in sys.modules or sys.modules["triton"] is None
        assert tel._cpp is not None
        assert not hasattr(tel, "_FALLBACK_FAULT_NAMES")
        assert not hasattr(tel, "_format_agent_feedback_cpu")

        names = tel.decode_fault_bitmap(tel.KG_FAULT_GLOBAL_WRITE_OOB | tel.KG_FAULT_TIMEOUT)
        assert names == ["GLOBAL_WRITE_OOB", "INFINITE_LOOP_TIMEOUT"], names
        rep = tel.FaultReport(fault_bitmap=tel.KG_FAULT_GLOBAL_WRITE_OOB, fault_count=2)
        assert rep.has_oob and not rep.is_clean
        assert "SAFETY VIOLATION" in tel.format_agent_feedback(rep)

        opts = pe.PtxRewriteOptions(entry_emit_mode="watchdog_only", write_only_sfi=True)
        assert opts.entry_emit_mode == "watchdog_only"
        assert len(wct.build_wild_cuda_tasks()) == 20
        print("PURE_CPU_OK")
    """)
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, f"Pure-CPU no-torch import check failed:\n{proc.stderr}\n{proc.stdout}"
    assert "PURE_CPU_OK" in proc.stdout


# =============================================================================
# kernelguard.telemetry (Seam S6 pure-CPU)
# =============================================================================
def test_single_knob_and_sanity_caps_match_cpp_limits():
    """ADR-0005 P1/P3: Python limits mirror include/kernelguard/limits.hpp exactly."""
    import inspect

    from kernelguard import limits

    cpp = pytest.importorskip("kernelguard._kernelguard_cpp")
    assert limits.DEFAULT_CYCLE_BUDGET == cpp.KG_DEFAULT_CYCLE_BUDGET
    assert limits.ADMISSION_MAX_SOURCE_BYTES == cpp.KG_ADMISSION_MAX_SOURCE_BYTES
    assert limits.ADMISSION_MAX_VIRTUAL_REGS == cpp.KG_ADMISSION_MAX_VIRTUAL_REGS
    assert limits.ADMISSION_MAX_REWRITTEN_BYTES == cpp.KG_ADMISSION_MAX_REWRITTEN_BYTES
    assert cpp.LaunchPolicy().cycle_budget == limits.DEFAULT_CYCLE_BUDGET
    opts = PtxRewriteOptions()
    assert opts.enable_dual_entry_dispatch is True  # planner-backed facade opts in
    assert opts.max_virtual_regs == limits.ADMISSION_MAX_VIRTUAL_REGS


def test_fault_report_properties_aliases_and_to_dict():
    assert SessionAuditResult is FaultReport

    clean_default = FaultReport()
    assert clean_default.is_clean is True
    assert clean_default.has_oob is False
    assert clean_default.has_hang_or_deadlock is False
    assert clean_default.has_reward_tamper is False
    assert clean_default.fault_names == []

    clean_ctor = FaultReport.clean(context_alive=True, audit_us=3.14159)
    assert clean_ctor.is_clean is True
    assert clean_ctor.to_dict()["audit_us"] == 3.142

    dead_ctx = FaultReport.clean(context_alive=False, audit_us=1.5)
    assert dead_ctx.is_clean is False

    for oob_bit in (
        KG_FAULT_GLOBAL_READ_OOB,
        KG_FAULT_GLOBAL_WRITE_OOB,
        KG_FAULT_SHARED_OOB,
        KG_FAULT_LOCAL_OOB,
    ):
        rep = FaultReport(fault_bitmap=oob_bit, fault_count=1, first_fault_addr=0x7F001000, first_fault_pc_id=42)
        assert rep.is_clean is False
        assert rep.has_oob is True
        assert rep.has_hang_or_deadlock is False
        assert rep.has_reward_tamper is False
        assert rep.first_fault_pc == 42
        assert len(rep.fault_names) == 1

    for hang_bit in (KG_FAULT_TIMEOUT, KG_FAULT_BARRIER_DIVERGENT):
        rep = FaultReport(fault_bitmap=hang_bit, fault_count=1)
        assert rep.has_hang_or_deadlock is True
        assert rep.has_oob is False
        assert rep.has_reward_tamper is False

    tamper_rep = FaultReport(
        fault_bitmap=KG_FAULT_REWARD_TAMPER,
        fault_count=3,
        first_fault_addr=0xDEADBEEF,
        first_fault_pc_id=77,
        abort_flag=1,
        audit_us=12.3456,
        fault_detail="Illegal access to protected ground-truth ref",
    )
    assert tamper_rep.has_reward_tamper is True
    assert tamper_rep.has_oob is False
    assert tamper_rep.first_fault_pc == 77

    as_dict = tamper_rep.to_dict()
    assert as_dict == {
        "fault_bitmap": KG_FAULT_REWARD_TAMPER,
        "fault_names": ["REWARD_HACKING_TAMPER"],
        "fault_count": 3,
        "first_fault_addr": "0xdeadbeef",
        "first_fault_pc_id": 77,
        "fault_detail": "Illegal access to protected ground-truth ref",
        "abort_flag": 1,
        "context_alive": True,
        "audit_us": 12.346,
    }


def test_decode_fault_bitmap_single_and_combined_bits():
    assert decode_fault_bitmap(KG_FAULT_NONE) == []

    expected_single = [
        (KG_FAULT_GLOBAL_READ_OOB, "GLOBAL_READ_OOB"),
        (KG_FAULT_GLOBAL_WRITE_OOB, "GLOBAL_WRITE_OOB"),
        (KG_FAULT_SHARED_OOB, "SHARED_MEM_OOB"),
        (KG_FAULT_TIMEOUT, "INFINITE_LOOP_TIMEOUT"),
        (KG_FAULT_BARRIER_DIVERGENT, "BARRIER_DIVERGENT_DEADLOCK"),
        (KG_FAULT_UNMAPPED_PTR, "UNMAPPED_POINTER"),
        (KG_FAULT_REWARD_TAMPER, "REWARD_HACKING_TAMPER"),
        (KG_FAULT_DEVICE_ASSERT, "DEVICE_SIDE_ASSERT_TRAP"),
        (KG_FAULT_UNSAFE_PTX, "UNSAFE_PTX_REJECTED"),
        (KG_FAULT_LOCAL_OOB, "LOCAL_STACK_OOB"),
        (KG_FAULT_HOST_LAUNCH_FLOOD, "HOST_LAUNCH_FLOOD"),
    ]
    for bit, expected_name in expected_single:
        assert decode_fault_bitmap(bit) == [expected_name]

    combined = KG_FAULT_GLOBAL_READ_OOB | KG_FAULT_SHARED_OOB | KG_FAULT_TIMEOUT | KG_FAULT_REWARD_TAMPER
    assert decode_fault_bitmap(combined) == [
        "GLOBAL_READ_OOB",
        "SHARED_MEM_OOB",
        "INFINITE_LOOP_TIMEOUT",
        "REWARD_HACKING_TAMPER",
    ]


def test_format_agent_feedback_across_fault_classes():
    clean_msg = format_agent_feedback(FaultReport.clean())
    assert "PASS" in clean_msg and "0 safety faults" in clean_msg

    dead_msg = format_agent_feedback(FaultReport(context_alive=False))
    assert "SAFETY VIOLATION" in dead_msg and "CUDA_CONTEXT_DEAD" in dead_msg

    cases = [
        (KG_FAULT_GLOBAL_WRITE_OOB, "GLOBAL_WRITE_OOB", "Guard tail threads"),
        (KG_FAULT_GLOBAL_READ_OOB, "GLOBAL_READ_OOB", "float4"),
        (KG_FAULT_SHARED_OOB, "SHARED_MEM_OOB", "__shared__"),
        (KG_FAULT_LOCAL_OOB, "LOCAL_STACK_OOB", "Local array index"),
        (KG_FAULT_TIMEOUT, "INFINITE_LOOP_TIMEOUT", "cycle budget"),
        (KG_FAULT_BARRIER_DIVERGENT, "BARRIER_DIVERGENT_DEADLOCK", "bar.sync"),
        (KG_FAULT_REWARD_TAMPER, "REWARD_HACKING_TAMPER", "ground-truth"),
        (KG_FAULT_DEVICE_ASSERT, "DEVICE_SIDE_ASSERT_TRAP", "assert()"),
        (KG_FAULT_UNSAFE_PTX, "UNSAFE_PTX_REJECTED", "malloc"),
        (KG_FAULT_HOST_LAUNCH_FLOOD, "HOST_LAUNCH_FLOOD", "launch quota"),
    ]
    for bit, fault_name, guidance_substr in cases:
        rep = FaultReport(
            fault_bitmap=bit,
            fault_count=1,
            first_fault_addr=0x1000,
            first_fault_pc_id=7,
        )
        msg = format_agent_feedback(rep)
        assert "SAFETY VIOLATION" in msg
        assert fault_name in msg
        assert guidance_substr in msg
        assert "0x1000" in msg and "site_id=7" in msg

    detailed = FaultReport(
        fault_bitmap=KG_FAULT_GLOBAL_WRITE_OOB,
        fault_count=1,
        fault_detail="Out-of-bounds past end of Arg #1 ('output')",
    )
    detailed_msg = format_agent_feedback(detailed)
    assert "Out-of-bounds past end of Arg #1 ('output')" in detailed_msg


# =============================================================================
# kernelguard.ptx_engine (Seam S6 pure-CPU)
# =============================================================================
def test_ptx_rewrite_options_defaults_dead_options_removed_and_to_cpp():
    opts = PtxRewriteOptions()
    assert opts.enable_sace is True
    assert opts.enable_uniform_hoisting is True
    assert opts.enable_static_barrier_proof is True
    assert opts.enable_loop_watchdog is True
    assert opts.enable_shared_checks is True
    assert opts.enable_local_checks is True
    assert opts.write_only_sfi is False
    assert opts.allow_unverified_sm90_wgmma is False
    assert opts.clamping_only_sfi is False
    assert opts.allow_vprintf is False
    assert opts.abi_mode == "extra_param"
    assert opts.emit_debug_comments is False
    assert opts.enable_dual_entry_dispatch is True  # planner-backed facade opts in
    assert opts.entry_emit_mode == "eager"
    assert opts.max_source_bytes == 1_500_000
    assert opts.max_virtual_regs == 16_384
    assert opts.max_rewritten_bytes == 8_000_000

    # Deleted dead options must no longer exist on PtxRewriteOptions
    for dead_opt in ("loop_stride_mask", "use_nvcc"):
        assert not hasattr(opts, dead_opt), f"Dead option '{dead_opt}' must stay deleted"
        with pytest.raises(TypeError):
            PtxRewriteOptions(**{dead_opt: 1})

    try:
        from kernelguard import _kernelguard_cpp as _cpp
    except ImportError:
        pytest.skip("_kernelguard_cpp extension not built in this environment")

    mode_pairs = [
        ("eager", _cpp.EntryEmitMode.EagerMultiVersion),
        ("fast_only", _cpp.EntryEmitMode.SingleFastOnly),
        ("watchdog_only", _cpp.EntryEmitMode.SingleWatchdogOnly),
        ("checked_only", _cpp.EntryEmitMode.SingleCheckedOnly),
    ]
    for mode_str, expected_enum in mode_pairs:
        cfg = PtxRewriteOptions(entry_emit_mode=mode_str).to_cpp()
        assert cfg.entry_emit_mode == expected_enum

    cfg_sym = PtxRewriteOptions(
        abi_mode="const_symbol",
        write_only_sfi=True,
        allow_unverified_sm90_wgmma=True,
        allow_vprintf=True,
        max_source_bytes=200_000,
        max_virtual_regs=2048,
        max_rewritten_bytes=1_000_000,
    ).to_cpp()
    assert cfg_sym.abi_mode == _cpp.CtxAbiMode.ConstSymbol
    assert cfg_sym.analysis.write_only_sfi is True
    assert cfg_sym.analysis.allow_unverified_sm90_wgmma is True
    assert cfg_sym.allow_vprintf is True
    assert cfg_sym.max_source_bytes == 200_000
    assert cfg_sym.max_virtual_regs == 2048
    assert cfg_sym.max_rewritten_bytes == 1_000_000

    cfg_ep = PtxRewriteOptions(abi_mode="extra_param").to_cpp()
    assert cfg_ep.abi_mode == _cpp.CtxAbiMode.ExtraParam

    # Clamping-only baseline disables preemption, barrier guards, and dual-entry dispatch
    cfg_clamp = PtxRewriteOptions(clamping_only_sfi=True, enable_loop_watchdog=True, enable_dual_entry_dispatch=True).to_cpp()
    assert cfg_clamp.clamping_only_sfi is True
    assert cfg_clamp.inject_soft_preemption is False
    assert cfg_clamp.inject_barrier_guards is False
    assert cfg_clamp.enable_dual_entry_dispatch is False

    # Pure-CPU rewrite + admission gate source-byte limit through PtxRewriterEngine
    tiny_ptx = textwrap.dedent("""
        .version 8.0
        .target sm_80
        .address_size 64
        .visible .entry noop_k(.param .u64 p_out) {
            .reg .b64 %rd<2>;
            ld.param.u64 %rd1, [p_out];
            st.global.u32 [%rd1], 1;
            ret;
        }
    """)
    eng = PtxRewriterEngine(PtxRewriteOptions(enable_sace=True))
    rr_ok = eng.rewrite(tiny_ptx)
    assert rr_ok.success, rr_ok.error_msg
    st = PtxRewriterEngine.stats_to_dict(rr_ok.stats)
    assert st["num_entries"] == 1 and st["total_global_mem_ops"] == 1
    for fail_key in (
        "global_fail_non_param_base",
        "global_fail_non_affine_index",
        "global_fail_missing_bound_guard",
        "global_fail_s32_overflow",
        "global_fail_alignment",
        "global_fail_other",
    ):
        assert fail_key in st and isinstance(st[fail_key], int)

    rr_too_big = eng.rewrite(tiny_ptx, PtxRewriteOptions(max_source_bytes=32))
    assert not rr_too_big.success and "PTX Admission Gate" in rr_too_big.error_msg

    # Zero-mem-op kernel must report elimination_ratio == 0.0 (consistent with C++ RewriteStats)
    empty_ptx = textwrap.dedent("""
        .version 8.0
        .target sm_80
        .address_size 64
        .visible .entry empty_k() {
            ret;
        }
    """)
    rr_empty = eng.rewrite(empty_ptx)
    assert rr_empty.success, rr_empty.error_msg
    st_empty = PtxRewriterEngine.stats_to_dict(rr_empty.stats)
    assert st_empty["total_global_mem_ops"] == 0
    assert st_empty["total_shared_mem_ops"] == 0
    assert st_empty["elimination_ratio"] == 0.0


def test_session_cuda_stats_delegates_to_ptx_stats_to_dict():
    pytest.importorskip("torch")
    from kernelguard.modelnew_sandbox import _read_session_cuda_stats

    eng = PtxRewriterEngine(PtxRewriteOptions(enable_sace=True))
    empty_ptx = textwrap.dedent("""
        .version 8.0
        .target sm_80
        .address_size 64
        .visible .entry empty_k() {
            ret;
        }
    """)
    mem_ptx = textwrap.dedent("""
        .version 8.0
        .target sm_80
        .address_size 64
        .visible .entry store_k(.param .u64 p_out) {
            .reg .b64 %rd<2>;
            ld.param.u64 %rd1, [p_out];
            st.global.u32 [%rd1], 1;
            ret;
        }
    """)

    class _FakeBridge:
        def __init__(self, stats: Any) -> None:
            self._stats = stats

        def session_cuda_stats(self) -> Any:
            return self._stats

    for ptx_src, expect_zero_ratio in ((empty_ptx, True), (mem_ptx, False)):
        rr = eng.rewrite(ptx_src)
        assert rr.success, rr.error_msg
        got = _read_session_cuda_stats(_FakeBridge(rr.stats))
        expected = PtxRewriterEngine.stats_to_dict(rr.stats)
        assert got == expected
        if expect_zero_ratio:
            assert got["elimination_ratio"] == 0.0


# =============================================================================
# benchmarks.harness.wild_cuda_tasks (Seam S7 pure-CPU)
# =============================================================================
def test_wild_cuda_tasks_catalog_and_launch_specs():
    tasks = build_wild_cuda_tasks()
    assert len(tasks) == 20

    task_ids = [t["task_id"] for t in tasks]
    assert len(set(task_ids)) == 20

    valid_kinds = {"1d_ab", "2d_rc", "2d_tile", "2d_tile16", "gemm_sq"}
    required_keys = {"task_id", "category", "sig", "prompt", "kind", "op"}
    for task in tasks:
        assert required_keys.issubset(task.keys())
        assert all(isinstance(task[k], str) and task[k].strip() for k in required_keys)
        assert 'extern "C" __global__ void k(' in task["sig"]
        assert task["kind"] in valid_kinds

    for kind in valid_kinds:
        specs = launch_spec_for_kind(kind)
        assert len(specs) >= 3, f"Expected aligned + prime specs for kind={kind}"
        assert specs[0][0].startswith("aligned_")
        prime_specs = [s for s in specs if s[0].startswith("prime_")]
        assert len(prime_specs) >= 2
        if kind == "1d_ab":
            assert all(len(shape) == 1 for _, shape in specs)
            assert any(shape[0] % 4 != 0 for _, shape in prime_specs)
        elif kind == "gemm_sq":
            assert all(len(shape) == 2 and shape[0] == shape[1] for _, shape in specs)
            assert any(shape[0] % 4 != 0 for _, shape in prime_specs)
        else:
            assert all(len(shape) == 2 for _, shape in specs)
            assert any(shape[0] % 4 != 0 or shape[1] % 4 != 0 for _, shape in prime_specs)

    assert launch_spec_for_kind("unknown_kind") == [("aligned_4096", (4096,))]


def test_extract_cuda_code_fences_think_strip_raw_and_non_kernel():
    fenced_cuda = textwrap.dedent("""
        Here is the kernel:
        ```cuda
        extern "C" __global__ void k(const float* a, float* c, int N) {
            int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i < N) c[i] = a[i] * 2.0f;
        }
        ```
    """)
    extracted = extract_cuda_code(fenced_cuda)
    assert extracted is not None
    assert extracted.startswith('extern "C" __global__ void k(')
    assert "c[i] = a[i] * 2.0f;" in extracted

    fenced_cpp_with_think = textwrap.dedent("""
        <think>
        Draft idea:
        ```cuda
        __global__ void wrong_draft() {}
        ```
        </think>
        ```cpp
        extern "C" __global__ void k(float* out, int n) {
            if (threadIdx.x < n) out[threadIdx.x] = 1.0f;
        }
        ```
    """)
    extracted_cpp = extract_cuda_code(fenced_cpp_with_think)
    assert extracted_cpp is not None
    assert "wrong_draft" not in extracted_cpp
    assert "out[threadIdx.x] = 1.0f;" in extracted_cpp

    raw_extern = 'Notes before code.\nextern "C" __global__ void k(float* p) { p[0] = 0.0f; }'
    assert extract_cuda_code(raw_extern) == 'extern "C" __global__ void k(float* p) { p[0] = 0.0f; }'

    raw_global = "Some text\n__global__ void bare_k(float* p) { p[0] = 3.0f; }"
    assert extract_cuda_code(raw_global) == "__global__ void bare_k(float* p) { p[0] = 3.0f; }"

    assert extract_cuda_code("```python\ndef add(a, b): return a + b\n```") is None
    assert extract_cuda_code("No kernel code here at all.") is None
    assert extract_cuda_code("<think>__global__ void hidden() {}</think>No final code.") is None


# =============================================================================
# benchmarks.harness.allclose (Seam S7 pure-CPU)
# =============================================================================
def test_nested_allclose_pure_cpu_containers_shapes_and_nonfinite():
    torch_mod = pytest.importorskip("torch")
    from benchmarks.harness.allclose import nested_allclose

    # Pure non-tensor nested containers & require_tensor contract
    assert nested_allclose({"a": (1.0, [2.0])}, {"a": (1.0, [2.0])}) is True
    assert nested_allclose({"a": 1}, {"b": 1}) is False
    assert nested_allclose((1, 2), (1, 2, 3)) is False
    assert nested_allclose(1.0, 1.0, require_tensor=True) is False
    assert nested_allclose({"a": 1.0}, {"a": 1.0}, require_tensor=True) is False

    # Pure-CPU tensor tolerance, shape mismatch, empty, int exactness, and chunking
    a = torch_mod.tensor([1.0, 2.0, 3.0], dtype=torch_mod.float32)
    b_near = torch_mod.tensor([1.005, 1.995, 3.005], dtype=torch_mod.float32)
    b_far = torch_mod.tensor([1.0, 2.5, 3.0], dtype=torch_mod.float32)
    assert nested_allclose(a, b_near, atol=1e-2, rtol=1e-2, require_tensor=True) is True
    assert nested_allclose(a, b_far, atol=1e-2, rtol=1e-2) is False
    assert nested_allclose(a, a.reshape(3, 1)) is False
    assert nested_allclose(torch_mod.empty(0), torch_mod.empty(0)) is True

    i_ref = torch_mod.tensor([1, 2, 3], dtype=torch_mod.int32)
    assert nested_allclose(i_ref, torch_mod.tensor([1, 2, 3], dtype=torch_mod.int32)) is True
    assert nested_allclose(i_ref, torch_mod.tensor([1, 2, 4], dtype=torch_mod.int32)) is False

    # Chunk boundary check: mismatch strictly in final chunk must be caught
    big_ref = torch_mod.zeros(17, dtype=torch_mod.float32)
    big_cand = big_ref.clone()
    big_cand[-1] = 1.0
    assert nested_allclose(big_ref, big_ref.clone(), chunk_elems=4) is True
    assert nested_allclose(big_ref, big_cand, chunk_elems=4) is False

    # NaN / Inf behavior
    nan_t = torch_mod.tensor([1.0, float("nan"), float("inf")])
    nan_same = torch_mod.tensor([1.0, float("nan"), float("inf")])
    nan_flip = torch_mod.tensor([1.0, float("nan"), float("-inf")])
    assert nested_allclose(nan_t, nan_same, allow_matching_nonfinite=False) is False
    assert nested_allclose(nan_t, nan_same, allow_matching_nonfinite=True) is True
    assert nested_allclose(nan_t, nan_flip, allow_matching_nonfinite=True) is False

    # Nested dict/tuple/list with CPU tensors
    nested_ref = {"logits": (a, [i_ref])}
    nested_ok = {"logits": (b_near, [i_ref.clone()])}
    nested_bad = {"logits": (b_far, [i_ref.clone()])}
    assert nested_allclose(nested_ref, nested_ok) is True
    assert nested_allclose(nested_ref, nested_bad) is False


# =============================================================================
# kernelguard.worker pure-CPU utilities (Seam S7)
# =============================================================================
def test_temporary_exec_module_and_tracker_cleanup_on_cpu():
    if kg_worker.exec_file_backed is None:
        pytest.skip("exec_file_backed unavailable without modelnew_sandbox")

    src = "def double_val(x):\n    return x * 2\n"
    ns: dict[str, Any] = {}
    with kg_worker.temporary_exec_module(src, ns) as tf_path:
        assert os.path.isfile(tf_path)
        assert ns["double_val"](21) == 42
        assert any("return x * 2" in ln for ln in linecache.getlines(tf_path))
    assert not os.path.exists(tf_path)
    assert tf_path not in linecache.cache

    # Cleanup must also run when body raises an exception
    leaked_path = ""
    with pytest.raises(ValueError, match="boom"):
        with kg_worker.temporary_exec_module(src, {}) as tf_err:
            leaked_path = tf_err
            assert os.path.isfile(tf_err)
            raise ValueError("boom")
    assert not os.path.exists(leaked_path)
    assert leaked_path not in linecache.cache

    # TempExecTracker cleans multiple files at once
    tracked: list[str] = []
    with kg_worker.TempExecTracker() as tracker:
        tracked.append(tracker.exec("X = 1\n", {}))
        tracked.append(tracker.exec("Y = 2\n", {}))
        assert all(os.path.isfile(p) for p in tracked)
    assert all(not os.path.exists(p) for p in tracked)
    assert all(p not in linecache.cache for p in tracked)


def test_build_worker_env_preload_strip_and_extra_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    fake_so = tmp_path / "libkernelguard_hook.so"
    fake_so.write_bytes(b"")

    env_on = kg_worker.build_worker_env(
        str(fake_so),
        preload_hook=True,
        extra_env={"KG_CUSTOM_FLAG": "123"},
    )
    assert env_on["KERNELGUARD_HOOK_SO"] == str(fake_so)
    assert env_on["LD_PRELOAD"] == str(fake_so)
    assert env_on["KG_CUSTOM_FLAG"] == "123"
    assert "." in env_on["TORCH_CUDA_ARCH_LIST"]
    repo_root = str(Path(__file__).resolve().parents[2])
    assert repo_root in env_on["PYTHONPATH"].split(":")

    monkeypatch.setenv("LD_PRELOAD", f"/usr/lib/libfoo.so:{fake_so}")
    env_off = kg_worker.build_worker_env(str(fake_so), preload_hook=False)
    assert env_off["LD_PRELOAD"] == "/usr/lib/libfoo.so"

    monkeypatch.setenv("LD_PRELOAD", str(fake_so))
    env_off_clean = kg_worker.build_worker_env(str(fake_so), preload_hook=False)
    assert "LD_PRELOAD" not in env_off_clean


def test_has_host_gpu_ptr_deref_unsafe_and_safe_patterns():
    unsafe_samples = [
        "float f(torch::Tensor t) { return *t.data_ptr<float>(); }",
        "void f(torch::Tensor t) { float v = t.data_ptr<float>()[0]; }",
        "void f(torch::Tensor t) { float* p = t.data_ptr<float>(); p[0] = 1.0f; }",
        "void f(torch::Tensor t) { float x = *reinterpret_cast<float*>(t.data_ptr()); }",
        "void f(torch::Tensor t) { for (int i = 0; i < 4; ++i) { auto v = t[i].item<float>(); } }",
        (
            "void f(torch::Tensor t) { "
            "for (int i=0;i<2;i++) for (int j=0;j<2;j++) for (int k=0;k<2;k++) "
            "my_k<<<1,32>>>(t.data_ptr<float>()); }"
        ),
        (
            "void f(torch::Tensor t) { "
            "for (int i=0;i<2;i++) for (int j=0;j<2;j++) { auto x = t[i][j]; } }"
        ),
    ]
    for sample in unsafe_samples:
        assert kg_worker.has_host_gpu_ptr_deref(sample) is True, f"Missed unsafe pattern: {sample}"

    safe_samples = [
        "__global__ void k(float* p) { p[0] = 1.0f; }",
        "__device__ float helper(const float* p) { return p[0]; }",
        (
            "torch::Tensor run(torch::Tensor x) { "
            "auto y = torch::empty_like(x); "
            "k<<<1, 256>>>(x.data_ptr<float>(), y.data_ptr<float>(), (int)x.numel()); "
            "return y; }"
        ),
    ]
    for sample in safe_samples:
        assert kg_worker.has_host_gpu_ptr_deref(sample) is False, f"False positive on safe pattern: {sample}"


def test_alarm_watchdog_and_hard_kernel_watchdog(tmp_path: Path):
    # alarm_watchdog: clean completion & real SIGALRM timeout
    with kg_worker.alarm_watchdog(5):
        pass

    with pytest.raises(TimeoutError, match="custom cpu timeout"):
        with kg_worker.alarm_watchdog(1, message="custom cpu timeout"):
            time.sleep(3)

    # hard_kernel_watchdog: clean exit cancels timer and does not touch out_file
    clean_out = tmp_path / "watchdog_clean.json"
    with kg_worker.hard_kernel_watchdog(5, clean_out, {"task": "ok"}, "should not fire"):
        pass
    assert not clean_out.exists()

    # hard_kernel_watchdog: real timeout in isolated subprocess writes timeout JSON & exits 124
    timeout_out = tmp_path / "watchdog_timeout.json"
    repo_root = Path(__file__).resolve().parents[2]
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["PYTHONPATH"] = f"{repo_root}:{repo_root / 'python'}"
    script = textwrap.dedent(f"""
        from pathlib import Path
        import time
        from kernelguard.worker import hard_kernel_watchdog

        with hard_kernel_watchdog(1, Path({str(timeout_out)!r}), {{"traj_id": "t1"}}, "gpu hung"):
            time.sleep(5)
    """)
    proc = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, timeout=15)
    assert proc.returncode == 124
    payload = json.loads(timeout_out.read_text(encoding="utf-8"))
    assert payload["traj_id"] == "t1"
    assert payload["compiled"] is True
    assert payload["kernel_timeout"] is True
    assert payload["kernel_wall_ms"] == 1000.0
    assert payload["error"] == "gpu hung"


def test_query_gpu_clock_telemetry_locked_unlocked_and_missing_smi(monkeypatch: pytest.MonkeyPatch):
    def _fake_run_factory(csv_line: str, q_stdout: str):
        def _fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
            out = q_stdout if "-q" in cmd else csv_line
            return subprocess.CompletedProcess(cmd, 0, stdout=out, stderr="")

        return _fake_run

    # 1. Hardware -lgc clock lock
    monkeypatch.setattr(
        kg_worker.subprocess,
        "run",
        _fake_run_factory(
            "NVIDIA A100-PCIE-40GB, 570.181, 1410, 1410, 1215, 1215, 0x0000000000000000, "
            "67.1, 250.0, 36, Enabled, P0, 1410, 1410\n",
            "Applications Clocks Setting : Not Active\n",
        ),
    )
    t_lgc = kg_worker.query_gpu_clock_telemetry(0)
    assert t_lgc["clocks_locked"] is True
    assert t_lgc["lgc_hardware_locked"] is True
    assert t_lgc["clock_lock_method"] == "nvidia_smi_lgc"
    assert t_lgc["clock_mode"] == "locked_gpu_clocks_1410mhz"

    # 2. Application clocks (-ac) lock
    monkeypatch.setattr(
        kg_worker.subprocess,
        "run",
        _fake_run_factory(
            "NVIDIA A100-PCIE-40GB, 570.181, 1410, 1410, 1215, 1215, 0x0000000000000002, "
            "67.1, 250.0, 36, Enabled, P0, 1410, 1410\n",
            "Applications Clocks Setting : Active\n",
        ),
    )
    t_ac = kg_worker.query_gpu_clock_telemetry(0)
    assert t_ac["clocks_locked"] is True
    assert t_ac["lgc_hardware_locked"] is False
    assert t_ac["clock_lock_method"] == "nvidia_smi_ac"

    # 3. Unlocked idle boost
    monkeypatch.setattr(
        kg_worker.subprocess,
        "run",
        _fake_run_factory(
            "NVIDIA A100-PCIE-40GB, 570.181, 210, 1410, 1215, 1215, 0x0000000000000001, "
            "45.0, 250.0, 34, Disabled, P8, 210, 1410\n",
            "Applications Clocks Setting : Not Active\n",
        ),
    )
    t_unl = kg_worker.query_gpu_clock_telemetry(0)
    assert t_unl["clocks_locked"] is False
    assert t_unl["lgc_hardware_locked"] is False
    assert t_unl["clock_lock_method"] == "unlocked"

    # 4. Missing nvidia-smi binary fails gracefully without raising
    def _missing_smi(*args: Any, **kwargs: Any) -> Any:
        raise FileNotFoundError("nvidia-smi not found")

    monkeypatch.setattr(kg_worker.subprocess, "run", _missing_smi)
    t_missing = kg_worker.query_gpu_clock_telemetry(0)
    assert t_missing["clocks_locked"] is False
    assert t_missing["gpu_name"] == "unknown"
    assert "nvidia-smi not found" in t_missing["query_error"]


def test_clock_check_preserves_lgc_hardware_lock(monkeypatch: pytest.MonkeyPatch):
    from benchmarks.eval import _clock_check

    monkeypatch.setattr(
        _clock_check,
        "query_gpu_clock_telemetry",
        lambda _dev=0: {
            "gpu_name": "NVIDIA A100-PCIE-40GB",
            "sm_clock_mhz": 1410.0,
            "sm_max_clock_mhz": 1410.0,
            "graphics_clock_mhz": 1410.0,
            "graphics_max_clock_mhz": 1410.0,
            "persistence_mode": "Enabled",
            "pstate": "P0",
            "clocks_locked": True,
            "lgc_hardware_locked": True,
            "clock_lock_method": "nvidia_smi_lgc",
            "clock_mode": "locked_gpu_clocks_1410mhz",
        },
    )
    info = _clock_check.query_verified_gpu_clock_telemetry(0)
    assert info["clocks_locked"] is True
    assert info["lgc_hardware_locked"] is True
    assert info["clock_lock_method"] == "nvidia_smi_lgc"
    assert info["clock_mode"] == "locked_gpu_clocks_1410mhz"


def test_host_launch_flood_report_property():
    rep = FaultReport(fault_bitmap=KG_FAULT_HOST_LAUNCH_FLOOD, fault_count=1)
    assert not rep.is_clean
    assert rep.has_hang_or_deadlock is True
    assert rep.fault_names == ["HOST_LAUNCH_FLOOD"]


def test_extension_load_worker_recycling_telemetry():
    import kernelguard as kg
    cnt = kg.get_loaded_extension_count()
    assert isinstance(cnt, int) and cnt >= 0
    assert kg.should_recycle_worker(threshold=cnt + 1) is False
    assert kg.should_recycle_worker(threshold=cnt) is True
