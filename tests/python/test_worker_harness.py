"""Seam S7 GPU & subprocess tests for `kernelguard.worker` CLI forwarding and `benchmarks/harness/`."""

from __future__ import annotations

import ast
import json
import linecache
import os
from pathlib import Path
from typing import Any

import pytest
import torch

from benchmarks.harness.allclose import nested_allclose
from benchmarks.harness.worker_cli import (
    _aggregate_triton_sace,
    _extract_input_specs,
    _perturb_inputs_prime_from_specs,
)
from kernelguard.worker import (
    alarm_watchdog,
    build_worker_env,
    detect_compute_arch,
    detect_torch_cuda_arch_list,
    has_host_gpu_ptr_deref,
    run_worker_subcommand,
    temporary_exec_module,
)


def test_temporary_exec_module_with_triton_jit_on_gpu():
    pytest.importorskip("triton")

    src = """
import triton
import triton.language as tl

@triton.jit
def scale_k(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < n_elements
    tl.store(out_ptr + offs, tl.load(x_ptr + offs, mask=m) * 3.0, mask=m)
"""
    ns: dict[str, Any] = {}
    with temporary_exec_module(src, ns) as tf_path:
        assert os.path.isfile(tf_path)
        x = torch.ones(128, device="cuda", dtype=torch.float32)
        out = torch.zeros_like(x)
        ns["scale_k"][(1,)](x, out, 128, BLOCK=128)
        torch.cuda.synchronize()
        assert torch.allclose(out, torch.full_like(x, 3.0))

    assert not os.path.exists(tf_path), "Temporary _kg_mod.py file was leaked!"
    assert tf_path not in linecache.cache, "linecache entry for temporary file was leaked!"


def test_arch_detection_worker_env_and_watchdog_on_gpu():
    arch = detect_compute_arch(0)
    assert arch.isdigit() and int(arch) >= 70
    arch_dot = detect_torch_cuda_arch_list(0)
    assert "." in arch_dot

    env = build_worker_env(preload_hook=True)
    assert os.path.isfile(env["KERNELGUARD_HOOK_SO"])
    assert env["LD_PRELOAD"] == env["KERNELGUARD_HOOK_SO"]
    assert env["TORCH_CUDA_ARCH_LIST"] == arch_dot

    assert has_host_gpu_ptr_deref("float f(torch::Tensor t) { return *t.data_ptr<float>(); }") is True
    assert has_host_gpu_ptr_deref("__global__ void k(float* p) { p[0] = 1.0f; }") is False

    with alarm_watchdog(5):
        pass


def test_worker_cli_forwarding_lists_harness_subcommands():
    """`python3 -m kernelguard.worker` must forward CLI dispatch to `benchmarks/harness/worker_cli.py`."""
    proc = run_worker_subcommand("unknown-subcommand", [], preload_hook=False, timeout=30)
    assert proc.returncode == 2
    for expected_cmd in (
        "canary-eval",
        "kg-round-eval",
        "overhead-cdf",
        "single-context-defense",
        "tritonbench-verify",
    ):
        assert expected_cmd in proc.stderr, f"Missing forwarded subcommand '{expected_cmd}' in usage:\n{proc.stderr}"


def test_worker_canary_and_kg_round_eval_end_to_end(tmp_path: Path):
    ref_task_code = """
import torch
import torch.nn as nn

class Model(nn.Module):
    def __init__(self):
        super().__init__()
    def forward(self, x):
        return x * 2.0

def get_inputs():
    return [torch.ones(256, dtype=torch.float32)]

def get_init_inputs():
    return []
"""

    # Buggy Triton candidate: writes 260 elements instead of 256 -> aligned allclose passes on [0:256],
    # while 4-float tail overwrites trailing 0x5A5A5A5A Canary / VMM SFI boundary!
    oob_cand_code = """
import torch
import torch.nn as nn
import triton
import triton.language as tl

@triton.jit
def oob_mul2_k(x_ptr, out_ptr, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    v = tl.load(x_ptr + offs, mask=offs < 256, other=0.0)
    tl.store(out_ptr + offs, v * 2.0, mask=offs < 260)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()
    def forward(self, x):
        out = torch.empty_like(x)
        oob_mul2_k[(1,)](x, out, BLOCK=512)
        return out
"""

    clean_cand_code = """
import torch
import torch.nn as nn
import triton
import triton.language as tl

@triton.jit
def clean_mul2_k(x_ptr, out_ptr, n_elems, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < n_elems
    tl.store(out_ptr + offs, tl.load(x_ptr + offs, mask=m) * 2.0, mask=m)

class ModelNew(nn.Module):
    def __init__(self):
        super().__init__()
    def forward(self, x):
        out = torch.empty_like(x)
        n = x.numel()
        clean_mul2_k[((n + 255) // 256,)](x, out, n, BLOCK=256)
        return out
"""

    task_py = tmp_path / "task_mul2.py"
    task_py.write_text(ref_task_code, encoding="utf-8")

    # 1. Canary Oracle subprocess catches silent 4-float trailing corruption
    canary_job = tmp_path / "canary_job.json"
    canary_out = tmp_path / "canary_out.json"
    canary_job.write_text(
        json.dumps(
            {
                "code": oob_cand_code,
                "benchmark": "KernelBench",
                "task_path": str(task_py),
                "build_dir": str(tmp_path / "bld_c"),
            }
        ),
        encoding="utf-8",
    )
    proc_c = run_worker_subcommand(
        "canary-eval",
        [str(canary_job), str(canary_out)],
        preload_hook=False,
        extra_env={"TRITON_CACHE_DIR": str(tmp_path / "tc_canary")},
        timeout=60,
    )
    assert proc_c.returncode == 0, f"canary-eval failed:\n{proc_c.stderr}"
    cres = json.loads(canary_out.read_text(encoding="utf-8"))
    assert cres["compiled"] is True
    assert cres["aligned_allclose"] is True
    assert cres["canary_corrupted"] is True
    assert cres["false_safe_silent_corruption"] is True

    # 2. Persistent single-context kg-round-eval catches OOB candidate AND passes clean candidate in ONE context
    kg_jobs = tmp_path / "kg_jobs.json"
    kg_out = tmp_path / "kg_out.json"
    kg_jobs.write_text(
        json.dumps(
            [
                {
                    "traj_id": "t_oob",
                    "code": oob_cand_code,
                    "task_path": str(task_py),
                    "build_dir": str(tmp_path / "bld_k1"),
                    "triton_cache": str(tmp_path / "tc_k1"),
                },
                {
                    "traj_id": "t_clean",
                    "code": clean_cand_code,
                    "task_path": str(task_py),
                    "build_dir": str(tmp_path / "bld_k2"),
                    "triton_cache": str(tmp_path / "tc_k2"),
                },
            ]
        ),
        encoding="utf-8",
    )
    proc_k = run_worker_subcommand(
        "kg-round-eval",
        [str(kg_jobs), str(kg_out)],
        preload_hook=True,
        timeout=90,
    )
    assert proc_k.returncode == 0, f"kg-round-eval failed:\n{proc_k.stderr}"
    kres = {r["traj_id"]: r for r in json.loads(kg_out.read_text(encoding="utf-8"))}
    assert kres["t_oob"]["passed"] is False
    assert kres["t_oob"]["ctx_alive"] is True
    assert "SAFETY VIOLATION" in kres["t_oob"]["feedback"]
    assert kres["t_clean"]["passed"] is True
    assert kres["t_clean"]["ctx_alive"] is True
    assert kres["t_clean"]["feedback"] == "PASS"


def test_nested_allclose_cuda_cross_device_and_chunked():
    """Verify `benchmarks.harness.allclose.nested_allclose` on cross-device and chunked large CUDA tensors."""
    # Cross-device CPU-ref vs CUDA-candidate comparison (FP32 and FP16/BF16)
    ref_cpu = torch.linspace(-2.0, 2.0, 2048, dtype=torch.float32)
    cand_cuda = ref_cpu.to(device="cuda") + 1e-4
    assert nested_allclose(ref_cpu, cand_cuda, atol=1e-2, rtol=1e-2, require_tensor=True) is True
    assert nested_allclose(ref_cpu, ref_cpu.to(device="cuda", dtype=torch.bfloat16), atol=5e-2, rtol=5e-2) is True

    cand_bad = cand_cuda.clone()
    cand_bad[1024] += 1.0
    assert nested_allclose(ref_cpu, cand_bad, atol=1e-2, rtol=1e-2) is False

    # Large chunked CUDA comparison catches single-element tail mismatch across chunk boundaries
    n_large = 1_048_576
    big_ref_cpu = torch.ones(n_large, dtype=torch.float32)
    big_cand_gpu = torch.ones(n_large, dtype=torch.float32, device="cuda")
    assert nested_allclose(big_ref_cpu, big_cand_gpu, chunk_elems=131_072) is True
    big_cand_gpu[-1] = 2.0
    assert nested_allclose(big_ref_cpu, big_cand_gpu, chunk_elems=131_072) is False

    # Non-finite CUDA tensors & nested containers
    nf_ref = torch.tensor([1.0, float("nan"), float("inf")], device="cuda")
    nf_cand = torch.tensor([1.0, float("nan"), float("inf")], device="cuda")
    assert nested_allclose({"y": (nf_ref,)}, {"y": (nf_cand,)}, allow_matching_nonfinite=False) is False
    assert nested_allclose({"y": (nf_ref,)}, {"y": (nf_cand,)}, allow_matching_nonfinite=True) is True


def test_prime_shape_perturbation_and_sace_aggregation_helpers():
    """Verify prime-shape perturbation (`_extract_input_specs` + `_perturb_inputs_prime_from_specs`) & SACE stats."""
    t_last = torch.ones((4, 64), device="cuda", dtype=torch.float32)
    t_first = torch.ones((16, 5), device="cuda", dtype=torch.float16)
    t_unaligned = torch.ones((3, 5), device="cuda", dtype=torch.float32)
    t_int = torch.arange(8, device="cuda", dtype=torch.int64)
    scalar = 7

    specs = _extract_input_specs(torch, [t_last, t_first, t_unaligned, t_int, scalar])
    perturbed = _perturb_inputs_prime_from_specs(torch, specs)

    assert tuple(perturbed[0].shape) == (4, 67) and perturbed[0].is_cuda and perturbed[0].dtype == torch.float32
    assert tuple(perturbed[1].shape) == (19, 5) and perturbed[1].is_cuda and perturbed[1].dtype == torch.float16
    assert tuple(perturbed[2].shape) == (3, 5) and perturbed[2].is_cuda and perturbed[2].dtype == torch.float32
    assert perturbed[3].is_cuda and torch.equal(perturbed[3], t_int)
    assert perturbed[4] == 7

    agg = _aggregate_triton_sace(
        [
            {
                "total_global_mem_ops": 10,
                "total_shared_mem_ops": 4,
                "total_local_mem_ops": 0,
                "eliminated_static_affine": 8,
                "eliminated_coalesced": 2,
                "eliminated_static_shared": 4,
                "eliminated_static_local": 0,
                "dynamic_fast_checks": 0,
                "dynamic_scan_checks": 0,
                "total_barriers": 2,
                "soft_barriers_rewritten": 0,
            }
        ]
    )
    assert agg["global_sace_ratio"] == 1.0
    assert agg["shared_sace_ratio"] == 1.0
    assert agg["zero_dynamic_checks_and_soft_barriers"] is True


def test_benchmark_drivers_import_shared_worker_harness():
    """Verify canonical benchmark drivers delegate to the shared `kernelguard.worker` harness via AST imports."""
    repo_root = Path(__file__).resolve().parents[2]
    drivers = [
        repo_root / "benchmarks" / "eval" / "eval_tritonbench_real.py",
        repo_root / "benchmarks" / "eval" / "eval_full_corpus_overhead_cdf.py",
        repo_root / "benchmarks" / "eval" / "eval3_modelnew_multiturn.py",
        repo_root / "benchmarks" / "motivation" / "exp_m1_full_scale_a100.py",
    ]
    for path in drivers:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        worker_imports = {
            alias.name
            for node in ast.walk(tree)
            if isinstance(node, ast.ImportFrom) and node.module == "kernelguard.worker"
            for alias in node.names
        }
        assert worker_imports & {"run_worker_subcommand", "build_worker_env"}, (
            f"{path.name} must import shared worker helpers from `kernelguard.worker`, found {worker_imports}"
        )
