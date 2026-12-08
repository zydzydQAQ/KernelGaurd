"""Curated Tier-3 fault containment and Tier-4 clean performance benchmark suites."""

from benchmarks.suites.tier3_fault import build_tier3_suite
from benchmarks.suites.tier4_perf import build_cuda_tier4_kernels, build_triton_tier4_kernels

__all__ = [
    "build_tier3_suite",
    "build_cuda_tier4_kernels",
    "build_triton_tier4_kernels",
]
