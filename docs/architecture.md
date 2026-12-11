# KernelGuard Architecture

KernelGuard is organized into **six deep technical pillars** behind narrow, CUDA-free public headers in [include/kernelguard/](file:///home/zyd/code/KernelGuard/include/kernelguard/), paired with a thin Pybind11 adapter and lean Python facades.

```mermaid
flowchart TB
  PY["python/kernelguard/\n(Thin Facades + DLPack VmmTensor)"] --> PB["src/bindings/pybind_module.cpp\n(Thin Pybind11 Adapter, zero cuda.h)"]
  PB --> RT["Pillar 5: src/runtime/\nSandboxRuntime · GraphTracker\nCudaKernelRunner · TritonKernelRunner"]
  HOOK["Pillar 6: src/interpose/\nLD_PRELOAD Shims + ELF Snapshot + O(1) Dispatch"] --> RT
  RT -->|"SessionHookPort\n(DlSym | Direct)"| HOOK
  RT --> VMM["Pillar 4: src/vmm/\nVmmArena · GuardCtxPool"]
  RT --> PTX["Pillars 2–3: src/ptx/ + src/sace/\nFrontend · Admission · SACE · Rewriter"]
  PTX --> ABI["Pillar 1: src/abi/\nGuard Context ABI & Fault Telemetry"]
  VMM --> ABI
  VMM -->|"CudaDriverPort"| REAL["RealCudaDriverAdapter (GPU)"]
  VMM -.->|"CudaDriverPort (CPU tests)"| FAKE["tests/support/FakeCudaDriverAdapter"]
```

## Six Deep Technical Pillars

1. **Pillar 1 — Guard Context ABI & Fault Telemetry** ([abi.hpp](file:///home/zyd/code/KernelGuard/include/kernelguard/abi.hpp), [src/abi/abi.cpp](file:///home/zyd/code/KernelGuard/src/abi/abi.cpp))
   - Single source of truth for the 1,280-byte cache-line-split `KernelGuardCtx`, 32-byte `KGRegionDesc`, and 32-byte `KGParamBound` layouts.
   - Pure-CPU sweep-line region merger (`DENY > RO > RW > WO`), binary search, fault bitmap + lock-free `fault_flags[16]` decoding (including distinct `KG_FAULT_HOST_LAUNCH_FLOOD`), and semantic address reverse-mapping.

2. **Pillar 2 — PTX Frontend, Fail-Closed Admission Gate & Multi-Version SFI Codegen** ([ptx_rewriter.hpp](file:///home/zyd/code/KernelGuard/include/kernelguard/ptx_rewriter.hpp), [src/ptx/](file:///home/zyd/code/KernelGuard/src/ptx/))
   - `fatbin_utils.cpp`: Pure-C++ NVIDIA Fatbin v2 parser with embedded LZ4 and dynamic Zstd decompression.
   - `ptx_ir.cpp`: PTX lexer, instruction decoder (`ld`/`st`/`atom`/`red`/`cp.async`/TMA/`wgmma`/barriers/collectives), CFG, and Cooper-Harvey-Kennedy dominator tree.
   - `admission_gate.cpp`: Strict safe-opcode and top-level directive whitelist, `.param` bounds checks, namespace hygiene, `.func` recursion DAG rejection, and inter-procedural `.shared`/`.local` propagation.
   - `cfg_uniformity.cpp`: Post-dominator tree, joint control-dependence + dataflow CTA/warp uniformity fixed point, and barrier classification.
   - `sfi_emit.cpp`, `barrier_watchdog_emit.cpp`, `ptx_rewriter.cpp`: Stateful `EmitContext` codegen emitting 2-instruction `param_bounds[32]` SFI checks, lock-free high-vreg `fault_flags[16]` writes, double-buffered soft CTA barriers with per-thread epoch pre-wait (preventing `bar.arrive` epoch races), compact 528-byte cooperative Volta+ ITS warp-collective reconvergence slow paths (zero `bar.warp.sync`, zero fast-path overhead), loop watchdogs, and Eager / Stage-1 Lazy (`SingleFastOnly`, `SingleWatchdogOnly`, `SingleCheckedOnly`) entry versions.

3. **Pillar 3 — SACE Static Analysis, Canonical Preconditions & Launch Planner** ([src/sace/](file:///home/zyd/code/KernelGuard/src/sace/))
   - `symbolic_eval.cpp`: Forward symbolic propagation tracking provenance, explicit `AddrSpaceForm`, alignment, KnownBits, Triton bitfield/shift/mask (`bfe`/`shr`/`and`/`or`/`GridBlock1D`) idioms, sound `.reqntid` vs. `.maxntid` total-CTA bounds, and `S32UpperBound` overflow bounds (including guarded `cvt` zero-extension).
   - `loop_prover.cpp`: Natural loop detection, counted/nested/grid-stride/lockstep-2D/unroll-by-`S` induction proving, cycle-weighted `body_cycles` coupled to `cycle_budget`, and side-effect-free dead-loop DCE preservation via `LoopAnalysisContext`.
   - `sace_prover.cpp`: Path-sensitive dominator guards, 14-family affine/2D/ND proof rules, dominated coalescing, and conserved 6-bucket `.global` SACE failure-attribution counters (`non_param_base`, `non_affine_index`, `missing_bound_guard`, `s32_overflow`, `alignment`, `other`).
   - `precondition.cpp`: Single-source `CanonicalCheck` / `CanonicalPreconditionSet` IR directly driving both ~30 ns zero-allocation host `RewrittenEntryPlan::prepare_launch_fast` (`LaunchRegionsView` + `LaunchRequest` → `FastLaunchDecision`) and device PTX prologues with zero semantic drift.

4. **Pillar 4 — Two-Tier CUDA VMM Arena, Guard Context Pool & CUDA Driver Port** ([cuda_driver_port.hpp](file:///home/zyd/code/KernelGuard/include/kernelguard/cuda_driver_port.hpp), [vmm_arena.hpp](file:///home/zyd/code/KernelGuard/include/kernelguard/vmm_arena.hpp), [guard_ctx_pool.hpp](file:///home/zyd/code/KernelGuard/include/kernelguard/guard_ctx_pool.hpp), [src/vmm/](file:///home/zyd/code/KernelGuard/src/vmm/))
   - `vmm_arena.cpp`: Tier-1 Hybrid Redzoned Sub-Granule Slab Pool (4 KiB redzones, TOCTOU-free dual-mapped RO/RW aliases) + Tier-2 2 MiB guard-paged blocks with bounded warm VA block pool (runtime-toggleable via `set_tier2_va_pool_enabled` / `KG_DISABLE_TIER2_VA_POOL=1` for ablation) and `PROT_NONE` session sweep.
   - `guard_ctx_pool.cpp`: Independently locked (`ctx_mu_`) 16,384-slot chunked `KernelGuardCtx` pool, 64-slot normal/graph `KGRegionDesc` ring, diff-upload elision (`SkipAll`/`Header64Only`/`Full1280`), and single-sync batched 64-byte header auditing.
   - `real_cuda_driver_adapter.cpp`: Uniform `bypass_interposed_` dispatch table across all VMM, DMA, module, and launch driver calls, cached >48 KiB dynamic shared-memory opt-in, and bounded zero-leak `write_u64_async`.

5. **Pillar 5 — Sandbox Runtime, Graph Tracker & Pure-C++ Kernel Launchers** ([sandbox_runtime.hpp](file:///home/zyd/code/KernelGuard/include/kernelguard/sandbox_runtime.hpp), [kernel_launcher.hpp](file:///home/zyd/code/KernelGuard/include/kernelguard/kernel_launcher.hpp), [src/runtime/](file:///home/zyd/code/KernelGuard/src/runtime/))
   - `sandbox_runtime.cpp`: Multi-device session controller owning CSPRNG session-token authority, adaptive audit windows, split untrusted (`16,384`) vs. trusted (`131,072`) launch quotas with dynamic `clamp(cycle_budget * 2, 8s, 120s)` wall-time scaling and `KG_FAULT_HOST_LAUNCH_FLOOD` circuit breaking, cached O(log N) DMA/TMA validation, and 4-mode LRU fatbin rewrite caching.
   - `graph_tracker.cpp`: Dedicated shadow FSM for CUDA Graph capture, cloning, child graphs, node mutations, replay memory-span re-validation, and refcounted `dctx` reclamation.
   - `kernel_launcher.cpp` & `triton_runtime.cpp`: Pure-C++ `DriverModule`, `CudaKernelRunner`, `TritonKernelArtifact`, and `TritonKernelRunner` backed strictly by `CudaDriverPort` and two-adapter `SessionHookPort` (`DlSymSessionHookAdapter` + `DirectRuntimeHookAdapter`) — 100% CPU-testable with zero `<cuda.h>` or `<Python.h>`.
   - Isolated evaluation-only modules: `canary_allocator.cpp` (benchmark canary oracle) and `eval_baselines.cpp` (`GreenContextPartition` + CUDA IPC helpers).

6. **Pillar 6 — Domain-Split `LD_PRELOAD` Interposition & Thin Python Adapter** ([driver_hook.hpp](file:///home/zyd/code/KernelGuard/include/kernelguard/driver_hook.hpp), [src/interpose/](file:///home/zyd/code/KernelGuard/src/interpose/), [src/bindings/pybind_module.cpp](file:///home/zyd/code/KernelGuard/src/bindings/pybind_module.cpp), [python/kernelguard/](file:///home/zyd/code/KernelGuard/python/kernelguard/))
   - `src/interpose/`: Six domain modules (`hook_control`, `hook_module_launch`, `hook_memory_dma`, `hook_graph`, `hook_vmm_ipc`, `hook_dispatch_table`) with `-fvisibility=hidden`, an O(1) `unordered_map<std::string_view, ...>` driver symbol dispatch table, and a pre-session `dl_iterate_phdr` ELF `PF_X` executable-range snapshot (`O(log N)` binary search under `std::shared_mutex`) replacing path-blacklist heuristics.
   - `src/bindings/pybind_module.cpp`: Pure pybind11 binding + DLPack + `PyObject* -> PackedKernelArg` marshalling (zero `<cuda.h>`).
   - `python/kernelguard/`: Thin Python facades (`VmmTensor`, `CudaKernelSandbox`, `TritonKernelGuard`, `ModelNewSandboxSession`, plus `PTHREAD_KEYS_MAX=1024` extension-load telemetry `get_loaded_extension_count()` / `should_recycle_worker()`) routing through one C++ `SessionHookBridge` with zero `ctypes` boilerplate; paper benchmark CLIs live cleanly under [benchmarks/harness/](file:///home/zyd/code/KernelGuard/benchmarks/harness/).

## Key Architectural Decisions

See [docs/adr/](file:///home/zyd/code/KernelGuard/docs/adr/) for recorded architectural decisions (`0001`–`0004`).
