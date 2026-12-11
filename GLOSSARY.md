# KernelGuard Domain Glossary

Canonical domain vocabulary for the KernelGuard PTX compiler, CUDA VMM runtime, driver interposition hook, and Python execution sandboxes.

## PTX Compiler & SACE

**SACE (Static Affine Check Elimination)**:
Compile-time PTX static analysis that proves global, shared, local, and constant memory accesses safe modulo runtime preconditions so inner-loop checks can be hoisted or elided.
_Avoid_: bounds optimizer, affine pass

**PTX Admission Gate**:
Fail-closed static resource and ISA filter run before rewriting that rejects unsupported opcodes, malformed syntax, recursion, dynamic parallelism, and reserved-namespace collisions.
_Avoid_: PTX validator, sanitizer gate

**Canonical Precondition**:
Single-source algebraic constraint over kernel parameters, pointer bounds, and launch geometry shared identically between host dispatch planning and device PTX prologue emission.
_Avoid_: EntryPrecondition copy, runtime check rule

**Rewritten Entry Plan**:
Immutable per-entry compiler artifact holding lowered parameter ABI metadata, canonical preconditions, and fast/watchdog/checked entry symbols for a rewritten kernel.
_Avoid_: kernel plan cache entry, launch metadata

**Launch Planner**:
Pure-CPU decision logic on a Rewritten Entry Plan that evaluates Canonical Preconditions against a Region Snapshot and selects the dispatch tier (`Fast`, `Watchdog`, or `Checked`).
_Avoid_: host dispatcher, precondition runner

**Dual-Entry Dispatch**:
PTX multi-versioning scheme emitting a lean SACE fast entry alongside guarded watchdog and dynamic SFI fallback entries selected on the host at launch time.
_Avoid_: multi-clone codegen, fast/slow path

**Write-Only SFI**:
Relaxed instrumentation policy that elides read-only bounds checks while preserving all write, barrier, and watchdog guards; guarantees memory integrity but not OOB read containment. Paper role: ablation point only (ADR-0005 N9).
_Avoid_: fast-SFI mode, unsafe read mode

**Cycle Budget**:
The single user-facing knob (`cycle_budget`): maximum device cycles a launch may run before the watchdog fires; also drives Fast-vs-Watchdog entry selection and the derived session wall limit.
_Avoid_: watchdog threshold, timeout

**Sanity Cap**:
Fail-closed resource ceiling (source/rewritten bytes, virtual registers, region count, pool sizes) that is not tuned for performance; exceeding it rejects the kernel.
_Avoid_: tuning parameter, heuristic limit

## Corpora & Evaluation Protocol

**Curated-30**:
The 18 CUDA + 12 Triton author-written affine kernels; reported only as the SACE upper bound.
_Avoid_: Tier-4 suite

**Development Corpus**:
Corpora used while designing SACE rules (Curated-30, TritonBench-G v1, KernelBench-derived LLM-Gen kernels, the wild census).
_Avoid_: test set

**Held-Out Corpus**:
Corpora never seen before the `sace-freeze-v1` tag (TritonBench-T v1, LLM-Gen-HO); results reported as-is, post-hoc changes reported separately.
_Avoid_: extra benchmark

**Fault Classes**:
Paper-level grouping of F1–F7: memory (F1–F3, F6), liveness (F4, F5), escape (F7).
_Avoid_: Tier-A/Tier-B faults

## Memory Isolation & Guard Context

**Guard Context**:
Cache-line-split host/device telemetry and bounds structure shared with instrumented kernels to carry region metadata, pre-resolved parameter bounds, and lock-free fault flags.
_Avoid_: sandbox context, device header

**Region Descriptor**:
Base-sorted device table entry defining one accessible memory interval's virtual base address, readable length, writable length, and permission flags.
_Avoid_: memory entry, arena slot

**Region Snapshot**:
Hardware-independent CPU view of all active arena allocations, external regions, and protected reference ground-truth tensors at a given epoch.
_Avoid_: arena dump, memory map

**VMM Arena**:
Zero-root user-space CUDA Virtual Memory Management allocator combining redzone slabs for small tensors with guard-paged blocks for large and reference tensors.
_Avoid_: GPU heap, VMM pool, Tier-1/Tier-2 (in prose)

**Guard Context Pool**:
Independently locked device pool managing chunked Guard Context slots, normal and CUDA-Graph-pinned Region Descriptor rings, diff-upload elision, and batched header auditing.
_Avoid_: ctx ring inside arena

## Execution Runtime & Interposition

**CUDA Driver Port**:
Narrow hardware seam abstracting CUDA VMM, module loading, kernel launching, and event timing across production (`RealCudaDriverAdapter`) and CPU-test (`FakeCudaDriverAdapter`) adapters.
_Avoid_: CUDA wrapper, driver abstraction

**Session Hook Port**:
Two-adapter control-plane seam connecting C++ launchers and Python sessions to either an attached `LD_PRELOAD` interposition library or an in-process `SandboxRuntime`.
_Avoid_: ctypes bridge, hook wrapper

**Sandbox Runtime**:
Process-level session controller coordinating per-device VMM Arenas, CSPRNG session-token authority, adaptive fault auditing, host DMA/TMA validation, and fatbin rewrite caching.
_Avoid_: hook singleton, runtime service

**Graph Tracker**:
Shadow state machine inside Sandbox Runtime tracking CUDA Graph capture, cloning, child graphs, node mutations, and replay-time memory-span validation and slot reclamation.
_Avoid_: graph hook state

**Session Circuit Breaker**:
Fail-fast runtime latch tripped by the first timeout, divergent barrier, or sustained launch storm that rejects subsequent session launches cleanly without poisoning the CUDA context.
_Avoid_: hang killer, launch limiter

**Async Epoch Batch Auditing**:
Multi-layer serving dispatch mode that enqueues guarded launches asynchronously and audits all Guard Context fault headers in one end-of-epoch batched transfer.
_Avoid_: deferred sync mode

**Fault Report**:
Structured post-launch safety verdict decoded from a Guard Context's fault bitmap and telemetry fields, unified across C++ and Python sandboxes.
_Avoid_: SessionAuditResult, error summary

**GPU-Side Threat Model Scope**:
Security boundary guaranteeing device-side memory safety, non-faulting SFI containment, and hang preemption inside a persistent CUDA context while delegating host CPU/Python escapes to OS or container isolation. Two settings: *trusted-harness* (untrusted kernel/PTX only) and *untrusted-script* (untrusted Python/C++ `ModelNew`).
_Avoid_: full host sandbox, Tier-A/Tier-B
