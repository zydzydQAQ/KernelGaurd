# KernelGuard Refactoring Specification

This specification records the exact scope, target Google-style directory layout, six-pillar deep-module architecture, testing seams, and cleanup criteria agreed upon during the `/grill-me` and Design-It-Twice sessions. It serves as the authoritative **Spec** reference for the final parallel `/code-review`.

## 1. Functional Invariant (Zero Behavioral Regression)

- Preserve **100%** of ACM SIGOPS ATC '27 functionality: F1–F7 safety containment, 14 SACE precondition kinds, Eager and Stage-1 Lazy 3-tier (`SingleFastOnly`, `SingleWatchdogOnly`, `SingleCheckedOnly`) dispatch, Two-Tier CUDA VMM (redzoned dual-mapped RO/RW slabs, Tier-2 guard pages, warm VA cache), `LD_PRELOAD` interposition (Driver/Runtime/CUDA Graph/DMA/TMA/VMM/IPC, CSPRNG session tokens, Session Circuit Breaker), Z3 SMT verification (16/16 checks), and all canonical AE benchmark scripts.
- Eliminate verified dead code, duplicate cross-language fallbacks, shallow pass-through wrappers, stale names, and memory leaks (`g_pinned_u64_bufs`, static capture vectors, O(N log N) TMA region re-sorting).

## 2. Google-Style Directory Layout (Hybrid CMake `include/` + `src/`)

```text
KernelGuard/
├── CMakeLists.txt
├── Dockerfile / .dockerignore / .gitignore / pyproject.toml
├── README.md
├── GLOSSARY.md
├── include/kernelguard/         # Narrow public C++ headers only (no test-only FakeAdapter)
│   ├── abi.hpp
│   ├── cuda_driver_port.hpp
│   ├── driver_hook.hpp
│   ├── guard_ctx_pool.hpp
│   ├── kernel_launcher.hpp
│   ├── ptx_rewriter.hpp
│   ├── sandbox_runtime.hpp
│   └── vmm_arena.hpp
├── src/
│   ├── abi/                     # Pillar 1: Host/Device Guard Context ABI & Fault Telemetry
│   ├── ptx/                     # Pillar 2: PTX Frontend, Admission Gate, CFG/Uniformity & SFI Codegen
│   ├── sace/                    # Pillar 3: SACE Symbolic/Loop Analysis, Canonical Preconditions & LaunchPlanner
│   ├── vmm/                     # Pillar 4: Two-Tier VMM Arena, GuardCtxPool & RealCudaDriverAdapter
│   ├── runtime/                 # Pillar 5: SandboxRuntime, GraphTracker, CanaryAllocator, Launchers, EvalBaselines
│   ├── interpose/               # Pillar 6: Domain-split LD_PRELOAD shims + O(1) symbol dispatch table
│   └── bindings/                # Thin Pybind11 adapter (~600 LOC, zero raw <cuda.h> runtime logic)
├── python/kernelguard/          # Lean Python facade (single C++ hook bridge, no duplicated fallbacks)
├── tests/
│   ├── support/                 # FakeCudaDriverAdapter (isolated from production headers)
│   ├── unit/                    # Pure-CPU CTest targets by technical pillar
│   ├── fuzzer/                  # Differential PTX CFG & SACE soundness fuzzer (no tautologies)
│   ├── gpu/                     # Live A100 GPU C++ core verification
│   ├── hook/                    # Live A100 LD_PRELOAD interposition verification
│   └── python/                  # conftest.py + pure-CPU & A100 E2E pytest suites (zero private-attr coupling)
├── benchmarks/
│   ├── suites/                  # Tier-3 fault suite & Tier-4 perf suite
│   ├── motivation/              # Exp-M1..M3
│   ├── eval/                    # Eval-1..6, CDF, Lazy, MIG, Triton-IR, Cross-Arch
│   └── harness/                 # Relocated worker CLI & shared wild-task helpers (single allclose)
├── tools/                       # Canonical AE runner, figure generator, Z3 verifier, clock/MIG/docker/model helpers
├── docs/
│   ├── CODING_STANDARDS.md
│   ├── REFACTOR_SPEC.md
│   ├── architecture.md
│   ├── experiments.md
│   └── adr/                     # Crisp architectural decision records
├── results/                     # Canonical ATC '27 JSON outputs, traces, and 14 generated figures only
└── third_party/                 # Pinned KernelBench & TritonBench (gitignored)
```

## 3. Architectural Deepening Decisions (Approved Hybrid Designs)

### Seam A — PTX Frontend, SACE & Multi-Version Rewriter (`src/ptx/` + `src/sace/`)
- Keep `include/kernelguard/ptx_rewriter.hpp` narrow and deep; add structured `LaunchRegionsView`, `LaunchRequest`, `DispatchTier`, and `FastLaunchDecision` while forwarding legacy `prepare_launch_fast` overloads.
- Collapse `EntryPrecondition` and shadow middleman `CanonicalCheck` into **one** canonical IR (`CanonicalCheck` / `CanonicalPreconditionSet`) directly produced by SACE and consumed identically by host evaluation and device PTX prologue codegen.
- Promote `src/abi/` out of `src/ptx/`.
- Break monolithic files into focused passes: `src/ptx/` (`fatbin_utils.cpp`, `ptx_ir.cpp`, `admission_gate.cpp`, `cfg_uniformity.cpp`, `sfi_emit.cpp`, `barrier_watchdog_emit.cpp`, `ptx_rewriter.cpp` with `EmitContext` replacing 35-param `emit_function_body`) and `src/sace/` (`symbolic_eval.cpp`, `loop_prover.cpp`, `sace_prover.cpp`, `precondition.cpp`), removing dead `compute_warp_uniform_blocks`.

### Seam B — Two-Tier VMM Arena, `GuardCtxPool` & `CudaDriverPort` (`src/vmm/`)
- Extract `GuardCtxPool` (`include/kernelguard/guard_ctx_pool.hpp`, `src/vmm/guard_ctx_pool.cpp`) with its own `ctx_mu_` lock so allocation never contends with kernel launch/audit; compose it cleanly in `VmmArena` (`arena.ctx_pool()`).
- Isolate `FakeCudaDriverAdapter` from `include/kernelguard/cuda_driver_port.hpp` into `tests/support/fake_cuda_driver_adapter.{hpp,cpp}`.
- Extend `CudaDriverPort` with `synchronize_stream_rc`, `func_set_max_dynamic_smem`, `detect_compute_arch`, and make `RealCudaDriverAdapter` build one uniform dispatch table honoring `bypass_interposed_` across all VMM, DMA, module, and launch ops.

### Seam C — Runtime, `GraphTracker`, Launchers, Interpose & Python (`src/runtime/`, `src/interpose/`, `src/bindings/`, `python/`)
- Rescue ~2,860 LOC of core runtime (`DriverModule`, `CudaSandboxLauncher`, `CompiledTritonHandle`, `TritonSessionProxy`, `TritonGuardRuntime`) from `src/bindings/pybind_module.cpp` into `src/runtime/` backed by `CudaDriverPort` and two-adapter `SessionHookPort` (`DlSymHookAdapter` for `LD_PRELOAD` + `DirectRuntimeHookAdapter` for in-process CPU tests).
- Isolate evaluation-only baselines (`GreenContextPartition`, `ipc_*_mem_handle`) in `src/runtime/eval_baselines.{hpp,cpp}` and `CanaryAllocator` in `src/runtime/canary_allocator.{hpp,cpp}`.
- Extract 1,100-LOC CUDA Graph FSM into `src/runtime/graph_tracker.{hpp,cpp}`, move CSPRNG session-token authority into `SandboxRuntime`, fix `validate_tensor_map_region` to use `cached_sorted_regions_ptr()`, and fix pinned-memory capture leaks.
- Split `src/interpose/` by domain (`hook_control.cpp`, `hook_module_launch.cpp`, `hook_memory_dma.cpp`, `hook_graph.cpp`, `hook_vmm_ipc.cpp`, `hook_dispatch_table.cpp` with O(1) hash/sorted table replacing the 360-LOC `strcmp` chain, deduplicating module-load and CUDART launch shims).
- Shrink `src/bindings/pybind_module.cpp` to a thin adapter (~600–800 LOC).
- In `python/kernelguard/`: delete dead fields/options (`loop_stride_mask`, `use_nvcc`, 6 dead `_SessionTritonState` callbacks, tautological `or True` guard), delete duplicated Python launch fallbacks (`cuda_sandbox.py`, `triton_hook.py`), replace 140-LOC manual `ctypes` bridge in `modelnew_sandbox.py` with the unified C++ hook bridge & unified dispatch/timing store, and move the 2,250-LOC `worker.py` CLI to `benchmarks/harness/` (leaving a thin `kernelguard.worker` compat shim).

## 4. Expired Asset Cleanup

- Delete `results_backup_pre_atc27_fix/`, `results_backup_pre_atc27_v2/`, `build_dev/`, `build_cpu/`, `Testing/`, `.z3_pkg/`, `.pytest_cache/`, stale `cpython-310.so`, and `__pycache__/`.
- Delete stale files in `results/`: 4 ungenerated figure pairs (`fig_eval3_multimodel_evolution`, `fig_exp_m1_full_scale_census`, `fig_exp_m1_wild_toxicity`, `fig_exp_m2_recovery_tax`), superseded early JSONs (`exp_m1_kernelllm_live_smoke.json`, `exp_m1_wild_probe.json`, `exp_m1_wild_a100_study.json`, `exp_m1_wild_candidates.json`, `eval3_agent_search_throughput.json`, `eval4_live_serving_hotplug.json`, `eval_sace_bottleneck_analysis.json`, `wild_scale/kg_def_shard_{0,1}_v2.json`), and aborted `results/eval3_kevin_state/`.
- Delete superseded benchmark scripts (`eval3_agent_search_throughput.py`, `eval4_live_serving_hotplug.py`, `exp_m1_wild_probe.py`, and `exp_m1_wild_a100_study.py` after extracting its 4 shared helpers to `benchmarks/harness/wild_cuda_tasks.py`).
- Delete 6 one-off overnight / legacy 8×A100 scripts (`run_phase_d_overnight.sh`, `run_four_pillar_overnight.sh`, `run_final_pillars_finish.sh`, `reaudit_idle_a100.py`, `deploy_8xa100_vllm.sh`, `build_and_export_image.sh`) and rename `scripts/` → `tools/`.
- Update `.gitignore`, `.dockerignore`, `Dockerfile`, `README.md`, `GLOSSARY.md`, `docs/architecture.md`, `docs/experiments.md`, and `docs/adr/`.

## 5. TDD Test Suite Seams (Confirmed S1–S7)

- **S1**: ABI & Fault Telemetry (`abi.hpp`) — CTest CPU target
- **S2**: PTX Compiler, Admission Gate, SACE & LaunchPlanner (`ptx_rewriter.hpp` + differential fuzzer + Z3 SMT) — CTest CPU targets
- **S3**: VMM Arena & GuardCtxPool (`vmm_arena.hpp`, `guard_ctx_pool.hpp` via `FakeCudaDriverAdapter`) — CTest CPU target
- **S4**: SandboxRuntime, GraphTracker & extracted C++ Launchers (`sandbox_runtime.hpp`, `kernel_launcher.hpp` via `FakeCudaDriverAdapter` + `DirectRuntimeHookAdapter`) — CTest CPU target
- **S5**: Live A100 GPU Core & `LD_PRELOAD` Interposition (`tests/gpu/`, `tests/hook/`)
- **S6**: Python Public Sandboxes (`tests/python/conftest.py`, pure-CPU unit suite + A100 E2E pytest)
- **S7**: Benchmark Harness & Formal Verifier (`benchmarks/harness/` + `tools/verify_sace_z3.py`)
- Eliminate brittle emitted-PTX substring checks, private-attribute Python test coupling (`inspect.getsource`, `._cpp_rt`, etc.), and tautological fuzzer Parts 9a–9d; add vertical-slice TDD tests for `SingleWatchdogOnly`, Admission Gate byte limits, `looks_like_ptx_image`, CPU-tested C++ launchers, custom-kernel timing, pure-CPU Python telemetry/options, and harness helpers.
