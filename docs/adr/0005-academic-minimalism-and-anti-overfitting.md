# Academic Minimalism, Single-Knob Surface, and Held-Out Evaluation Protocol

Status: accepted (2026-12-11)

## Context

A grilling review of the ATC '27 framing found three problems:

1. **Narrative sprawl.** Six code "pillars" were being presented as paper contributions. W1–W6 rebuttal patches were promoted to body text, the abstract carried 30+ two-decimal numbers, and "Tier" meant four different things.
2. **Parameter sprawl.** There are 17 `PtxRewriteOptions` fields, 10 `kg_hook_set_*` toggles and 7 env vars. `cycle_budget` defaults disagreed across entry points (20M / 50M / 200M / 3B). `enable_dual_entry_dispatch` defaulted to `false` in C++ and `true` in Python. Most other thresholds are underived powers of two.
3. **Overfitting risk.** There is no held-out split anywhere. Each of the following was tuned on the same corpus that is later used to report results:
   - The 3B-cycle watchdog: chosen and reported on the same first-80 benign-slow and first-35 hang census subset.
   - The hoisting thresholds: tuned for `context_attn_nopad`.
   - The Triton `bfe/shr/and/or/GridBlock1D` rules: tuned on TritonBench-G.
   - The `or.pred` pre-header unwrap: tuned for `80_Gemm_Max_Subtract_GELU`.
   - One SACE branch: kept only to preserve fuzzer behaviour.

## Decisions

### Narrative

- **N1 Thesis.** *Static affine proofs (SACE) plus dual-entry dispatch make SFI near-free in the common case inside a persistent CUDA context, with microsecond fault recovery.* The impossibility triangle is motivation only.
- **N2 At most three contributions.**
  - (a) SACE and Canonical-Precondition-driven Dual-Entry Dispatch.
  - (b) A guard-paged/redzoned user-space VMM Arena with persistent-context recovery.
  - (c) A real-corpus evaluation, including the intra-pool `compute-sanitizer` blind-spot finding (N10).
  - Demoted to implementation detail or appendix: the ITS slow path, `bar.arrive` epoch, ELF `PF_X` snapshot, split quotas and `PTHREAD_KEYS` recycling. The six pillars remain in `docs/architecture.md` only.
- **N3 One primary deployment.** Offline RL / agentic kernel search (Stage-1 KG-Full vetting, Stage-2 native timing). Eval-4 (Llama hot-plug) shrinks to a half-page case study.
- **N4 Headline numbers.** The real-corpus CDF is the headline. Curated-30 (formerly "Tier-4") is labelled explicitly as the SACE upper bound.
- **N5 Number hygiene.**
  - At most 5 numbers in the abstract, and 2–3 significant figures in the body.
  - Drop strawman ratios (cold-disk `383,230×`, 32 B PCIe `127,377×`). Compare only against the strongest baseline (warm-IPC / subprocess respawn).
- **N6 Terminology: "Tier" is retired from the paper.**
  - Threat model: *trusted-harness* / *untrusted-script*.
  - VMM: *redzone slab* / *guard-paged block*.
  - Corpora: *Curated-30*, *TritonBench-G*, *TritonBench-T*, *LLM-Gen*.
  - Stage-1/2 is kept.
- **N7 Fault taxonomy in the body.** Three classes: **memory** (F1–F3, F6), **liveness** (F4, F5) and **escape** (F7). F1–F7 survive only in the Eval-1 table.
- **N8 At most seven body experiments.**
  1. Motivation
  2. Safety recall/FPR
  3. Overhead: CDF plus upper bound, vs. Triton-FE masking and clamping
  4. Compiler ablation
  5. RL-loop crash-rate sweep
  6. Held-out generalization
  7. Eval-4 case study

  ncu, V100, MIG/GreenCtx/Warm-IPC, VA-pool micro and multi-turn LLM runs move to the appendix or artifact.
- **N9 Single paper mode.** KG-Full plus one knob (`cycle_budget`). KG-WO stays in the API but appears in the paper only as an ablation point ("relaxed read checks").
- **N10 Elevated finding.** Stock `compute-sanitizer` under the PyTorch caching allocator catches 1/20; `NO_CACHING=1` catches 16/20; KernelGuard per-parameter provenance catches 19/20 OOB plus 1 flood. State fairly that `NO_CACHING=1` is a known configuration and that 3 cross-tensor OOBs are only visible with provenance.
- **N11 Verification wording.** Write "lemma-level SMT verification plus differential testing". The counts (16 lemmas, 87,765 bounded checks, 38,602 fuzzer cases) appear once, in §Implementation. Never write "verified".
- **N12 LoopFinite limitation.** Atomics under heavy contention can exceed the 512-cycle weight, so a proven-finite loop may outlive `cycle_budget`. The host wall-limit circuit breaker is the backstop: detection is delayed, but the kernel never hangs. This goes in §Limitations.

### Parameters

- **P1 One knob.**
  - `cycle_budget` has a single definition and a single default, in `include/kernelguard/limits.hpp`.
  - `session_wall_limit` is derived from `cycle_budget` using the **measured** SM clock instead of an implicit 1 GHz.
  - `enable_dual_entry_dispatch`: Python facades default to `true`. The raw C++ layer stays `false` so that it is safe by default (see Implementation Notes).
  - All other options and toggles are ablation-internal and are not described in the paper.
- **P2 LoopFinite weights affect performance, not safety.** A watchdog is elided only for loops with a proven finite bound or a host-checked finite precondition (`loop_self_finite`, `src/sace/sace_prover.cpp`). Weights only choose Fast vs. Watchdog entry via `iters * body_cycles <= cycle_budget`.
  - Report sensitivity at ×0.5 and ×2.
  - Collapse the weights to two classes ("long-latency" vs. "other") where results are unchanged.
- **P3 Sanity caps.** Admission Gate byte/vreg caps, `KG_MAX_REGIONS`, pool sizes and fatbin limits are *resource ceilings, not tuned values*: exceeding them fails closed. They are centralized in `include/kernelguard/limits.hpp` and covered by one sentence in the paper.

### Anti-overfitting protocol

- **O1 Freeze.** Tag `sace-freeze-v1` before touching any held-out corpus. Held-out results are reported as-is. Any rule changed afterwards is labelled **post-hoc** and reported separately, never overwriting the frozen numbers.
- **O2 Held-out corpora.**
  - **TritonBench-T (held-out)**: 593 Triton scripts from 4 unseen frontier models (`o1`, `claude-3.5-sonnet`, `DeepSeek-R1`, `gpt-4o`, upstream `LLM_generated/Bench_T_general_purpose/`) paired 1-to-1 with the 166 unseen `TritonBench_T_v1` test harnesses via `tools/materialize_tritonbench_t.py` (0 task overlap with `TritonBench_G_v1`, 0 model overlap with dev models).
  - **LLM-Gen-HO**: CUDA kernels freshly generated by a model never used before, on KernelBench L1–L3 (via OpenAI-compatible API or vLLM). The tasks have been seen; the code is new. State this explicitly.
- **O3 Watchdog budget by rule, not by point.**
  - Use *all* census hangs and benign-slow kernels, split 50/50 with a fixed seed.
  - Fit `k` in `cycle_budget = k × P99(benign cycles)` on the dev half. Report recall/FPR on the test half and plot the full budget sweep.
- **O4 Principle-mapped SACE.** The paper presents SACE as four principles:
  - (a) affine index plus interval arithmetic
  - (b) guard dominance
  - (c) induction-variable bounds
  - (d) zero-extension and s32 no-overflow

  Every code rule must be an instance of one of them. Rules that are not are deleted if the held-out SACE hit-rate drop is under 1 pp **and** the CDF median shift is under 1 pp; otherwise they are generalized.
- **O5 Benchmark-shaped code removed.**
  - The kernel-tuned hoisting thresholds are deleted. A single register-pressure criterion returns only if held-out spills regress.
  - The fuzzer-shape gate in loop-nest classification is generalized.
- **O6 Clean re-run.** Re-run the CDF on an exclusive, clock-locked A100 (target 0 OOM, n ≈ 282), using the same harness as the held-out runs.

## Implementation Notes (2026-12-11)

- **P1 wall limit.**
  - Changed: `derive_session_wall_limit_ns()` in `limits.hpp` now names the derivation (`KG_MIN_ASSUMED_SM_CLOCK_HZ = 1 GHz`, ×2 safety factor, so it stays correct down to a 500 MHz SM clock).
  - Unchanged: the result is the same number as before.
  - Deviation from the plan: the device-reported clock is deliberately *not* used. It is the boost clock, which overestimates the real clock under `-lgc` locking or throttling and would trip the breaker before the device watchdog.
- **P1 single knob.**
  - `KG_DEFAULT_CYCLE_BUDGET = 200M` is now the only default. It is used by `LaunchPolicy`, `TritonLaunchOptions`, `TritonSessionConfig`, pybind, `cuda_sandbox.py`, `triton_hook.py` and `modelnew_sandbox.py`; `python/kernelguard/limits.py` mirrors it, with a parity test.
  - **Reverted on purpose:** the C++ `enable_dual_entry_dispatch` default stays `false`.
    - With dual entry, the kernel's own symbol is the unchecked Fast entry, which is safe only when launched through the Launch Planner.
    - A `true` default made raw `rewrite_ptx` + direct symbol launch unsafe; A100 `kg_cpp_test` Test 7 (F6 tamper) died with `CUDA_ERROR_ILLEGAL_ADDRESS`.
    - The C++/Python mismatch is therefore justified as layering: the raw layer is safe by default, and planner-backed facades opt in.
- **O5 hoisting.**
  - The kernel-tuned `use_ondemand_direct` heuristic is deleted, together with the on-demand emitter it was the only user of (about 80 LOC in `sfi_emit.cpp`).
  - Every prologue pointer is now hoisted. A held-out spill check is still pending.
- **O5 dead nests.** The whole dead-nest special path was removed (about 60 LOC), not just generalized:
  - With it removed, side-effect-free nests take the ordinary LoopFinite host-precondition path, so the cycle-budget contract now holds uniformly.
  - The `80_Gemm_Max_Subtract_GELU` pattern test still gets 0 Fast-entry watchdogs, thanks to the principle-(b) `or.pred` guard unwrap.
  - The fuzzer still passes 38,602/38,602.
  - The real-kernel CDF impact still has to be confirmed in the `cdf-rerun` step.
- **P2.** `KG_ABLATION_LOOP_WEIGHTS={x0.5,x2,two_class}` is an ablation-only hook in `sace_prover.cpp`. It is not documented as a user knob.
- **P3.** Sanity caps are centralized in `include/kernelguard/limits.hpp`; the class-level constants now alias them.
- **O1–O3, O6, P2 driver.** `tools/run_heldout_protocol.sh` (freeze check, TritonBench-T materialization + CDF, LLM-Gen-HO via API or vLLM, watchdog split, loop weights, exclusive-GPU re-run), `tools/materialize_tritonbench_t.py`, and `exp_m1_full_scale_a100.py --stage watchdog-split` / `--api-base`.
- **Open (O4).** Per-rule leave-one-out needs a rule-ID registry in `src/sace`, so that each numbered rule can be disabled individually. Not implemented yet.

## Consequences

The paper becomes thinner but harder to attack. Some headline numbers may get worse (held-out SACE hit-rate, watchdog FPR on the test split); they are reported anyway. The code exposes one documented knob. Every remaining constant is either derived or explicitly a fail-closed ceiling.
