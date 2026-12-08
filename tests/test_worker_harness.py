"""Seam 5 tests for first-class `kernelguard.worker` subprocess harness and string-worker elimination."""

import inspect
import json
import linecache
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import torch

from kernelguard.worker import (
    alarm_watchdog,
    build_worker_env,
    detect_compute_arch,
    detect_torch_cuda_arch_list,
    has_host_gpu_ptr_deref,
    run_worker_subcommand,
    temporary_exec_module,
)


def test_temporary_exec_module_cleans_up_tempfile_and_linecache():
    import triton
    import triton.language as tl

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
    ns = {}
    with tempfile.TemporaryDirectory() as td:
        os.environ["TRITON_CACHE_DIR"] = td
        if hasattr(triton, "knobs") and hasattr(triton.knobs, "cache"):
            triton.knobs.cache.dir = td

        with temporary_exec_module(src, ns) as tf_path:
            assert os.path.isfile(tf_path)
            x = torch.ones(128, device="cuda", dtype=torch.float32)
            out = torch.zeros_like(x)
            ns["scale_k"][(1,)](x, out, 128, BLOCK=128)
            torch.cuda.synchronize()
            assert torch.allclose(out, torch.full_like(x, 3.0))

        assert not os.path.exists(tf_path), "Temporary _kg_mod.py file was leaked!"
        assert tf_path not in linecache.cache, "linecache entry for temporary file was leaked!"


def test_arch_detection_watchdog_and_host_static_gate():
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


def test_worker_canary_and_kg_round_eval_end_to_end():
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

    # Buggy Triton candidate: writes 260 elements instead of 256 ->aligned allclose passes on [0:256],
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
    # BUG: stores 260 elements into a 256-element output tensor!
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

    with tempfile.TemporaryDirectory(prefix="kg_wh_test_") as td:
        td_path = Path(td)
        task_py = td_path / "task_mul2.py"
        task_py.write_text(ref_task_code)

        # 1. Canary Oracle subprocess catches silent 4-float trailing corruption!
        canary_job = td_path / "canary_job.json"
        canary_out = td_path / "canary_out.json"
        canary_job.write_text(json.dumps({
            "code": oob_cand_code,
            "benchmark": "KernelBench",
            "task_path": str(task_py),
            "build_dir": str(td_path / "bld_c"),
        }))
        proc_c = run_worker_subcommand(
            "canary-eval",
            [str(canary_job), str(canary_out)],
            preload_hook=False,
            extra_env={"TRITON_CACHE_DIR": str(td_path / "tc_canary")},
            timeout=60,
        )
        assert proc_c.returncode == 0, f"canary-eval failed:\n{proc_c.stderr}"
        cres = json.loads(canary_out.read_text())
        assert cres["compiled"] is True
        assert cres["aligned_allclose"] is True
        assert cres["canary_corrupted"] is True
        assert cres["false_safe_silent_corruption"] is True

        # 2. Persistent single-context kg-round-eval catches OOB candidate AND passes clean candidate in ONE context!
        kg_jobs = td_path / "kg_jobs.json"
        kg_out = td_path / "kg_out.json"
        kg_jobs.write_text(json.dumps([
            {
                "traj_id": "t_oob",
                "code": oob_cand_code,
                "task_path": str(task_py),
                "build_dir": str(td_path / "bld_k1"),
                "triton_cache": str(td_path / "tc_k1"),
            },
            {
                "traj_id": "t_clean",
                "code": clean_cand_code,
                "task_path": str(task_py),
                "build_dir": str(td_path / "bld_k2"),
                "triton_cache": str(td_path / "tc_k2"),
            },
        ]))
        proc_k = run_worker_subcommand(
            "kg-round-eval",
            [str(kg_jobs), str(kg_out)],
            preload_hook=True,
            timeout=90,
        )
        assert proc_k.returncode == 0, f"kg-round-eval failed:\n{proc_k.stderr}"
        kres = {r["traj_id"]: r for r in json.loads(kg_out.read_text())}
        assert kres["t_oob"]["passed"] is False
        assert kres["t_oob"]["ctx_alive"] is True
        assert "SAFETY VIOLATION" in kres["t_oob"]["feedback"]
        assert kres["t_clean"]["passed"] is True
        assert kres["t_clean"]["ctx_alive"] is True
        assert kres["t_clean"]["feedback"] == "PASS"


def test_benchmark_scripts_contain_no_embedded_worker_string_blobs():
    repo_root = Path(__file__).resolve().parent.parent
    targets = [
        repo_root / "benchmarks" / "eval" / "eval_tritonbench_real.py",
        repo_root / "benchmarks" / "eval" / "eval_full_corpus_overhead_cdf.py",
        repo_root / "benchmarks" / "eval" / "eval3_modelnew_multiturn.py",
        repo_root / "benchmarks" / "motivation" / "exp_m1_full_scale_a100.py",
    ]
    forbidden_markers = (
        "WORKER_SNIPPET = r\"\"\"",
        "BENCH_WORKER_PY = r\"\"\"",
        "KG_ROUND_WORKER_PY = r\"\"\"",
        "CANARY_EVAL_WORKER = r\"\"\"",
        "SINGLE_CONTEXT_LIVE_DEFENSE_WORKER = r\"\"\"",
        "run_with_host_sigsegv_guard",
    )
    for path in targets:
        text = path.read_text(encoding="utf-8")
        for marker in forbidden_markers:
            assert marker not in text, f"Found legacy embedded worker / dead symbol '{marker}' in {path.name}"
