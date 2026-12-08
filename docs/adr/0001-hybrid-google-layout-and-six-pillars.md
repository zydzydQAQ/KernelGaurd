# Hybrid Google Repository Layout and Six Deep Technical Pillars

Status: accepted

We organize `KernelGuard` using a Google-style top-level taxonomy (`include/`, `src/`, `python/`, `tests/`, `benchmarks/`, `tools/`, `docs/`, `results/`, `third_party/`) while keeping public C++ headers under `include/kernelguard/` separated from pillar implementations under `src/{abi,ptx,sace,vmm,runtime,interpose,bindings}/`. Keeping `include/kernelguard/` intact avoids breaking downstream CMake targets and external `#include "kernelguard/..."` paths while still giving every academic technical point a single, cohesive deep-module home.
