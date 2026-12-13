# KernelGuard ATC '27 Paper (`.tex`) & Rebuttal Revision Checklist

This checklist maps every ATC '27 peer-review weakness (**W1–W6**) to the exact code fixes implemented in this repository, freshly verified locked-clock A100 metrics (`clocks_locked: true`, `lgc_hardware_locked: true`, `1410 MHz`), regenerated figures (`results/figures/`), and concrete edits to apply to the external `.tex` manuscript.

---

## W1. SACE Soundness, `LoopFinite` Cycle Cost & Formal Verification Claims

### Code Changes Implemented & Verified
- **`.maxntid` vs. `.reqntid` soundness** ([symbolic_eval.cpp](file:///home/zyd/code/KernelGuard/src/sace/symbolic_eval.cpp), [sace_prover.cpp](file:///home/zyd/code/KernelGuard/src/sace/sace_prover.cpp)): `.reqntid` bounds per-axis `tid.{x,y,z}`; `.maxntid` bounds only total CTA threads with symbolic `s32_ub` / host `SharedBound` preconditions (`4*(bx-1)+1024*(by-1)+4 <= sz`). Verified by 200 new `.maxntid` 2D `.shared` + `.global` `s32` fuzzer cases (`38,602/38,602` total) and live A100 GPU test `test_21` (`SHARED_MEM_OOB` caught on 2D `(16,16,1)` launch).
- **`eval_cvt_zext` & `try_prove_nonneg` `s32_ub` propagation** ([symbolic_eval.cpp](file:///home/zyd/code/KernelGuard/src/sace/symbolic_eval.cpp)): Preserves guarded `s32_ub` / non-negativity conditions so negative `s32` values widened via `cvt.u64.u32` cannot slip past SACE.
- **Cycle-weighted `LoopFinite` coupled to `cycle_budget`** ([loop_prover.cpp](file:///home/zyd/code/KernelGuard/src/sace/loop_prover.cpp), [precondition.cpp](file:///home/zyd/code/KernelGuard/src/sace/precondition.cpp)): Replaces coarse `100M` instruction-weight threshold with per-instruction latency weights (`body_cycles`, e.g., `div.f64` / `sqrt` / `atom` weighted higher) checked directly against the runtime `cycle_budget` (`iters * body_cycles <= cycle_budget`).
- **Dead-loop DCE preservation** ([loop_prover.cpp](file:///home/zyd/code/KernelGuard/src/sace/loop_prover.cpp)): Unwraps `or.pred`/`and.pred` pre-header entry guards so provably-terminating side-effect-free loops keep `0` watchdogs, preserving `ptxas` DCE.
  - **Measured impact**: Eliminated the `80_Gemm_Max_Subtract_GELU` **10,133× (`+1,013,262%`)** regression; `llm_clean_cuda` max overhead dropped to **`+413.26%`** (geomean **`+25.29%`**, median **`+1.89%`**).

### `.tex` Edits Required
- [ ] **§4 (SACE Design)**: Document `.reqntid` vs. `.maxntid` distinction, cycle-weighted `LoopFinite` coupling (`iters * body_cycles <= cycle_budget`), and DCE-preserving dead-loop elision.
- [ ] **§4 / §7 (Verification Claims)**: Update Z3 version to **`z3-solver` 5.5.0** (`16/16` isolated SMT lemmas + `87,765` bounded checks) and differential fuzzer count to **`38,602`** real PTX cases; explicitly state that Z3 verifies the abstract arithmetic/CFG lemmas while the fuzzer & C++/GPU tests validate the C++ implementation end-to-end (never claim full verified compilation).

---

## W2. Runtime Quotas, Caller Trust & Barrier/ITS Corner Cases

### Code Changes Implemented & Verified
- **Split launch quotas + dynamic wall limit + `KG_FAULT_HOST_LAUNCH_FLOOD`** ([abi.hpp](file:///home/zyd/code/KernelGuard/include/kernelguard/abi.hpp), [sandbox_runtime.cpp](file:///home/zyd/code/KernelGuard/src/runtime/sandbox_runtime.cpp), [hook_module_launch.cpp](file:///home/zyd/code/KernelGuard/src/interpose/hook_module_launch.cpp)): Split untrusted (`16,384`, `KG_MAX_UNTRUSTED_LAUNCHES`) vs. trusted (`131,072`, `KG_MAX_TRUSTED_LAUNCHES`) quotas; dynamic `session_wall_limit_ns = clamp(cycle_budget * 2, 8s, 120s)`; distinct `KG_FAULT_HOST_LAUNCH_FLOOD` (`1 << 10`) fault bit so launch floods are never misattributed to device hangs.
- **Pre-session `dl_iterate_phdr` ELF `PF_X` snapshot** ([hook_control.cpp](file:///home/zyd/code/KernelGuard/src/interpose/hook_control.cpp)): Replaces `/home/` path-blacklist heuristic with a frozen `PF_X` `PT_LOAD` range snapshot (`O(log N)` binary search under `std::shared_mutex`) captured at session start. Allows `/home/` conda/venv PyTorch/CUDA libraries while rejecting mid-session spoofed DSOs (verified by `kg_hook_test` Part 14).
- **`bar.arrive` double-buffer epoch pre-wait & Volta+ ITS warp-collective slow path** ([barrier_watchdog_emit.cpp](file:///home/zyd/code/KernelGuard/src/ptx/barrier_watchdog_emit.cpp), [sfi_emit.cpp](file:///home/zyd/code/KernelGuard/src/ptx/sfi_emit.cpp)):
  - Per-thread last-arrived epoch pre-wait prevents rapid back-to-back `bar.arrive` double-buffer epoch races (verified on A100 in `kg_cpp_test` `test_21`: 6 consecutive rapid epochs, 0 faults).
  - Compact 528-byte `its_state[132]` cooperative ITS reconvergence slow path for `sm_70+` `.sync` warp collectives eliminates false positives on legitimately staggered `shfl.sync` warps while catching truly divergent warps under the watchdog, emitting zero `bar.warp.sync` and adding zero fast-path overhead (`kg_cpp_test` `test_21`).
- **`PTHREAD_KEYS_MAX=1024` extension-load telemetry** ([modelnew_sandbox.py](file:///home/zyd/code/KernelGuard/python/kernelguard/modelnew_sandbox.py)): Added `get_loaded_extension_count()`, `should_recycle_worker(threshold=150)`, and one-time `ResourceWarning`.

### `.tex` Edits Required
- [ ] **§5 (Interposition & Barriers)**: Replace any mention of `/home/` path blacklisting with the pre-session `dl_iterate_phdr` ELF `PF_X` snapshot; describe split trusted/untrusted launch quotas (`131,072` vs. `16,384`), `KG_FAULT_HOST_LAUNCH_FLOOD`, the `bar.arrive` epoch pre-wait, and the 528-byte Volta+ ITS cooperative reconvergence slow path.
- [ ] **§6 / §8 (Deployment & Limitations)**: Add a short operational paragraph explaining `PTHREAD_KEYS_MAX=1024` (`dlclose` cannot unload CUDA C++ extensions) and recommended worker recycling every ~150–200 compiled extensions via `should_recycle_worker()`.

---

## W3. Triton `.global` SACE Gap & Quantitative Root-Cause Attribution

### Code Changes & Fresh Measurements
- **Triton SACE rules** ([symbolic_eval.cpp](file:///home/zyd/code/KernelGuard/src/sace/symbolic_eval.cpp), [sace_prover.cpp](file:///home/zyd/code/KernelGuard/src/sace/sace_prover.cpp)): Added `bfe`/`shr`/`and`/`or`/`GridBlock1D` propagation, lifting Tier-2 `TritonBench_G_v1` (`1,072/1,077 = 99.54%` admitted) `.global` SACE to **`16.58%` affine / `17.28%` with coalesced** (per-kernel mean **`33.63%`**, `.shared` **`98.38%`**).
- **Conserved 6-bucket `.global` SACE failure-reason attribution** ([eval_tier2_tritonbench.json](file:///home/zyd/code/KernelGuard/results/eval_tier2_tritonbench.json), 17,769 uneliminated `.global` ops across 1,072 kernels; exact conservation `3,561 + 151 + 17,769 = 21,481`):
  - `missing_bound_guard`: **8,872 (49.93%)** — Triton block-pointer / folded predicate masks
  - `non_affine_index`: **4,032 (22.69%)** — indirect / swizzled / nonlinear indices
  - `s32_overflow`: **3,966 (22.32%)** — unproven non-negative / no-wrap 32-bit indices
  - `non_param_base`: **482 (2.71%)** — pointer-of-pointer / memory-loaded base addresses
  - `other`: **417 (2.35%)** — static `.global` symbols / dynamic `cp.async` sizes
  - `alignment`: **0 (0.00%)**

### `.tex` Edits Required
- [ ] **§7.3 (Tier-2 TritonBench & CDF)**: Add a compact breakdown table or paragraph presenting the 6-bucket `.global` SACE failure attribution so reviewers see *why* `.global` SACE is 17.3% on TritonBench vs. 61.6% on LLM CUDA and 98.2% on Tier-4 CUDA, while `.shared` SACE stays 98.4%–99.4%.
- [ ] Update Tier-2 compile metrics (`1,072/1,077 = 99.54%`, 5 fail-closed by Admission Gate vreg/byte caps; Stage-1 Lazy PTX expansion `3.99× → 1.54×` P50 and `ptxas` `2.28×` P50 / `2.59×` mean / `4.01×` P90 / `8.03×` P99; Lazy prime-miss `69.47 ms` P50 fallback compile).

---

## W4. Telemetry Integrity, Eval-5 Ablations & Eval-4 Positioning / Zero-Copy I/O

### Code Changes & Fresh Measurements
- **Hardware clock-lock telemetry fix** ([_clock_check.py](file:///home/zyd/code/KernelGuard/benchmarks/eval/_clock_check.py), [eval5_ablations.py](file:///home/zyd/code/KernelGuard/benchmarks/eval/eval5_ablations.py), [eval4_live_llm_hotplug.py](file:///home/zyd/code/KernelGuard/benchmarks/eval/eval4_live_llm_hotplug.py)): All 9 core timing JSONs now accurately verify **`clocks_locked: true`**, **`lgc_hardware_locked: true`**, **`clock_lock_method: "nvidia_smi_lgc"`**, **`sm_clock_mhz: 1410.0`**.
- **Eval-5 Async VMM inversion fixed + Tier-2 VA Block Pool explicitly ablated** ([vmm_arena.cpp](file:///home/zyd/code/KernelGuard/src/vmm/vmm_arena.cpp), [eval5_ablations.json](file:///home/zyd/code/KernelGuard/results/eval5_ablations.json)):
  - **Compiler ablations (locked 1410 MHz)**: Clamping `+65.28%` → NoStatic `+226.52%` → +SACE `+132.81%` → +Hoist `+132.99%` → **KG-Full `+1.02%`** (`.const` `+0.87%`, **WO `+0.00%`**).
  - **Tier-2 VA Block Pool isolated**: Microbenchmark Cold `283.03 μs` → Handle-Only (`tier2_va_pool=False`) `155.65 μs` (`1.82×`) → Full (`tier2_va_pool=True`) **`9.31 μs`** (**`16.71×`** from Tier-2 VA pool alone; **`30.39×`** total); E2E **`10.08×`** (`200×4 MiB`: `27.66 → 2.74 ms`) and **`4.84×`** (`60×64 MiB`: `108.02 → 22.33 ms`, `91.88%` VRAM savings).
  - **Async VMM reclamation**: **`1.65×`** over sync-per-free (completely resolving the prior `0.56×` cold-order inversion).
- **Eval-4 Zero-Copy Activation I/O & Honest Positioning** ([eval4_live_llm_hotplug.py](file:///home/zyd/code/KernelGuard/benchmarks/eval/eval4_live_llm_hotplug.py), [eval4_live_llm_hotplug.json](file:///home/zyd/code/KernelGuard/results/eval4_live_llm_hotplug.json)):
  - Eliminated all per-layer `.copy_()` / `.clone()` staging via 64 dedicated VMM decode output buffers (2 MiB in 1 Tier-1 slab) + cached session-scoped `KG_PERM_READ` external activation registration.
  - **13/13 (100%)** Layer-0 F1–F6 + Layer-31 containment, **`12.19 μs`** fault audit, **`384.87 μs`** detect+fallback (**`2,962×`** vs. pinned Warm-RAM PCIe `1,140.08 ms`, **`13,415×`** vs. Warm-IPC respawn `5,163.13 ms`, **`383,230×`** vs. cold disk `147.5 s`).
  - Monotonic Sync 1/8/32/64L (`+0.09% / +2.09% / +6.92% / +16.27%` vs. PyTorch); **Zero-Copy 64L Async Epoch** `26.49 ms` (`-4.93%` vs. PyTorch / **`+14.37%`** vs. Naked Custom CUDA `23.16 ms`), `288.63 μs` KV truncation, `27.38 ms` rollback+replay (`0.0` checksum delta).

### `.tex` Edits Required
- [ ] **§1 & §2 (Positioning)**: Frame **Offline RL / Agentic Kernel Search & CI Safety Verification** as the primary deployment target, and **Eval-4 Live LLM Hot-Plug** as a secondary Tier-A online hot-operator case study (always citing both vs. PyTorch `-4.93%` AND vs. Naked Custom CUDA `+14.37%` side-by-side).
- [ ] **§7.6 (Eval-5)**: Update compiler ablation table (`KG-Full +1.02%`, `KG-WO +0.00%`), add the isolated Tier-2 VA Block Pool numbers (`16.71×` micro / `10.08×` & `4.84×` E2E), and replace the old inverted async VMM number with **`1.65×`**.
- [ ] **§7.7 (Eval-4)**: Update numbers to the fresh zero-copy locked-clock run and refresh `fig_eval4_hotplug_and_sm_slice.pdf` & `fig_eval5_ablations.pdf`.

---

## W5. Full-Corpus CDF Ordering, Complete Drop Audit & Intra-Pool `compute-sanitizer` Blindspot

### Code Changes & Fresh Measurements
- **Harness safety-first ordering** ([worker_cli.py](file:///home/zyd/code/KernelGuard/benchmarks/harness/worker_cli.py)): `KG-Full` now executes **before** `KG-WO` and **before** numerical `allclose`, preventing upstream read-OOB bugs from being misclassified as `WO numerical mismatch`.
- **Complete audit with zero omissions** ([eval_cdf_sandbox_fault_audit.py](file:///home/zyd/code/KernelGuard/benchmarks/eval/eval_cdf_sandbox_fault_audit.py), [eval_cdf_sandbox_fault_audit.json](file:///home/zyd/code/KernelGuard/results/eval_cdf_sandbox_fault_audit.json)): Audited **all 20 `sandbox_fault`** + **all 8 `numerical_mismatch`** TritonBench drops under stock `compute-sanitizer`, `PYTORCH_NO_CUDA_MEMORY_CACHING=1 compute-sanitizer`, and KernelGuard `fault_detail`:
  - **16 / 20 `sandbox_fault`** independently confirmed OOB by `compute-sanitizer`: **only 1/20** (`chunk_gla_fwd`) caught under stock PyTorch caching vs. **15 additional intra-pool OOB bugs** exposed when `PYTORCH_NO_CUDA_MEMORY_CACHING=1` disables PyTorch's 2 MiB `CUDACachingAllocator` pool (e.g., `layer_norm_triton` indexing a 4-byte expanded scalar `dy` with `stride=512`).
  - **3 / 20 `sandbox_fault`** (`chunk_delta_fwd`, `chunk_gla_simple`, `chunk_gated_attention`) are **genuine upstream cross-tensor provenance OOBs** missed even by `NO_CACHING=1 compute-sanitizer` (e.g., `chunk_delta_fwd` reads/writes `+66,176 B` past `131,072 B` `initial_state` into adjacent `final_state`).
  - **1 / 20 `sandbox_fault`** (`matmul_dequant_int4`) trips the session launch/wall-time circuit breaker.
  - **8 / 8 `numerical_mismatch`** have `0` sanitizer errors and `0` KG faults (`4/8` fail naked-vs-naked self-consistency with identical seed due to upstream CTA/atomic races; `4/8` read uninitialized `torch.empty` buffers or differ in FP order).
- **Updated CDF summary (`n = 261`)** ([eval_full_corpus_overhead_cdf.json](file:///home/zyd/code/KernelGuard/results/eval_full_corpus_overhead_cdf.json)): Combined `KG-Full` P50 **`+10.27%`** (GM **`+26.51%`**, P90 **`+85.86%`**), `KG-WO` P50 **`+7.01%`** (GM **`+16.50%`**, P90 **`+39.06%`**), `88.67%` Fast-entry hits. *(Note: 21 large LLM CUDA tasks hit `cuda_oom` under an 18.4 GB co-resident job on GPU 1; re-run on an exclusive 40 GB A100 if `0` OOM drops / `n ≈ 282` is desired for camera-ready.)*

### `.tex` Edits Required
- [ ] **§7.3 (Real-Corpus CDF & Drop Audit)**: Highlight the **3-tier OOB detection discovery** on real TritonBench scripts (Stock `compute-sanitizer` 1/20 → `NO_CACHING=1` 16/20 → KernelGuard per-parameter provenance 19/20 OOB + 1/20 launch-flood) as a major empirical strength!
- [ ] Explicitly account for all `20` `sandbox_fault` + `8` `numerical_mismatch` scripts (zero unverified omissions, explicitly resolving `chunk_delta_fwd` and `numerical_mismatch`).
- [ ] Update `fig_eval_full_corpus_cdf.pdf` and all CDF summary numbers (`n = 261`, or re-run `eval_full_corpus_overhead_cdf.py` once GPU 1 is exclusive for 0 OOM drops).

---

## W6. Artifact Hygiene, Naming Consistency & Reproducibility

### Code Changes Implemented
- **Pinned `Dockerfile`** ([Dockerfile](file:///home/zyd/code/KernelGuard/Dockerfile)): All 9 `pip install` packages pinned to exact versions (`z3-solver==5.5.0.0`, `transformers==5.27.0`, `cuda-python==13.5.1`, etc.).
- **Disambiguated `Exp-M1` census counts** ([exp_m1_full_scale_census.json](file:///home/zyd/code/KernelGuard/results/exp_m1_full_scale_census.json)): Added `total_gpu_fatal_sticky_error: 281` + explicit breakdown note (`286 total_fatal_sticky_error = 281 GPU sticky + 5 out-of-scope host-CPU SIGSEGV`) matching `371 = 281 + 52 + 38` GPU-toxic (`376` including `5` host `SIGSEGV`).
- **Updated Headline Numbers in §2 / §7**:
  - `Exp-M2`: Subproc spawn `3,360.3 ms`, KG recovery `43.43 μs` (`77,373×` vs. subproc, `127,377×` vs. 32B reload), KG-MPS `14,298` healthy iters.
  - `Exp-M3`: `memcheck` `50.4×–99.2×` (short) / `267.4×` (`tiled_gemm`) / `239.5×` (`flash_attn`), `KG-Full` `+0.00%–+0.09%`.
  - `Eval-1`: `70/70` recall, `0/12` FPR, `10,000/10,000` stress @ `7,754/s` (`1.29 s`, `25.68 μs` median clean audit).
  - `Eval-2`: 18 CUDA `+1.23%` GM (`0.00%` P50, WO `+0.20%`, host delta `+2.69 μs`); 12 Triton `+0.93%` GM (`+2.50 μs` C++ E2E delta).
  - `Eval-3` crash-rate sweep: `K=4` `1.01×` (5%) → `1.44×` (10%) → `1.78×` (20%) → **`1.92×`** (27.5%).
  - `Triton-IR`: FE `+16.22%` GM vs. `KG-Eager +0.54%` / `KG-Lazy +0.56%`, adversarial `1/4` vs. `4/4`.
- **All 14 Figures Regenerated** in `results/figures/*.{pdf,png}`:
  - Copy updated PDFs into your Overleaf/LaTeX `figures/` directory (`fig_arch_overview`, `fig_exp_m1_wild_only`, `fig_exp_m3_impossibility`, `fig_eval1_watchdog`, `fig_eval1_wild_defense_watchdog`, `fig_eval2_cuda_overhead`, `fig_eval2_triton_overhead`, `fig_eval3_multiturn_convergence`, `fig_eval4_hotplug_and_sm_slice`, `fig_eval5_ablations`, `fig_eval6_ncu_microarch`, `fig_eval7_cross_arch_v100_a100`, `fig_eval_full_corpus_cdf`, `fig_eval_lazy_and_triton_ir`).
- **Provenance Notes to Keep Transparent in `.tex` AE Appendix**:
  - `Eval-6 ncu`, Real HW MIG (`1g.5gb` / `3g.20gb`), Cross-Arch V100 (`sm_70`), and `Exp-M1` / `Eval-3` multi-turn LLM API traces are preserved from dedicated privileged/cross-machine/API runs; all core single-A100 evaluations were freshly re-executed on the post-fix `HEAD` under hardware-locked `1410 MHz` clocks.

---

## W7. Academic Minimalism, Parameter Surface & Overfitting (ADR-0005)

See [0005-academic-minimalism-and-anti-overfitting.md](file:///home/zyd/code/KernelGuard/docs/adr/0005-academic-minimalism-and-anti-overfitting.md) for the rationale behind each item.

### Code Changes (no GPU required)
- [x] **P1** Single `cycle_budget` default in `include/kernelguard/limits.hpp`, consumed by pybind, `cuda_sandbox.py`, `triton_hook.py`, `modelnew_sandbox.py` and `worker_cli.py`.
- [x] **P1** `session_wall_limit` derivation made explicit (1 GHz lower bound × 2; the boost clock is deliberately unused, see ADR-0005 Implementation Notes).
- [x] **P1** `enable_dual_entry_dispatch` mismatch resolved as layering: Python facades `true`, raw C++ `false` (safe by default; a `true` default broke direct-symbol launch in Test 7).
- [x] **O5** Delete the kernel-tuned hoisting thresholds in `ptx_rewriter.cpp`, together with the on-demand emitter.
- [x] **O5** Remove the dead-nest special path, fuzzer-shape gate included; all nests use the LoopFinite precondition.
- [x] **P3** Centralize sanity caps (Admission Gate, `KG_MAX_REGIONS`, pools, fatbin) in `limits.hpp`, documented as fail-closed ceilings.
- [x] CTest (`5/5`), differential fuzzer (`38,602/38,602`), Z3 lemmas (`16/16`), A100 GPU (`21/21`), LD_PRELOAD hook (`14/14`), and pytest (`50/50`) all 100% PASS.

### Experiments (exclusive, clock-locked A100): `tools/run_heldout_protocol.sh`
- [x] **O1** Tag `sace-freeze-v1` (`be3e9b7`, verified zero diff on `src/` & `include/` throughout all runs).
- [x] **O2 (TritonBench-T)** Completed (`results/heldout/tritonbench_t_cdf.json`, `n=88` verified-clean from 4 unseen models on 166 unseen tasks): `KG-Full` P50 `+10.48%` / GM `+14.58%` / P90 `+23.07%`; `.global` SACE `62.81%` agg / `100.0%` median, `.shared` `99.18%`, Fast `86.29%`, `52/88` zero-check Fast. *(LLM-Gen-HO CUDA held-out still pending user model/API selection.)*
- [x] **O3** Watchdog seeded 50/50 split (`results/heldout/watchdog_split.json`, 88 benign-slow + 41 hangs, seed `20261211`): dev rule `k=0.25 × P99 = 3.07B` (`0.0%` dev FPR, `100%` dev recall) → untouched test **`100.0% (21/21)` recall**, **`4.55% (2/44)` FPR**, `100%` context survival, plus full 6-point test budget sweep (`25M`–`7.05B`).
- [x] **P2** LoopFinite weight sensitivity (`results/heldout/loop_weights_{x0.5,x1,x2,two_class}.json`, `n=259`): across 4× weight swing (`x0.5 → x2`), Fast hits stay `89.06% → 88.61% → 88.16%` (`±0.45 pp`), Checked stays `7.50%`, P50 `+9.63% → +9.35% → +10.02%`; conservative `two_class` (`512/2`) shifts Fast by only `-1.07 pp` (`87.54%`) and P50 by `+1.70 pp` (`+11.05%`).
- [ ] **O4** Per-rule leave-one-out on the held-out set; delete rules under the 1 pp / 1 pp threshold. *(Post-freeze branch; needs a SACE rule-ID registry.)*
- [x] **O5** Held-out & TritonBench-G spill check after removing hoisting thresholds: zero spill regression (`TritonBench-G` GM improved to `+23.56%`, P50 `+14.62%`; `TritonBench-T` GM `+14.58%`, P90 `+23.07%`).
- [x] **O6** Clean 0-OOM locked-clock CDF (`results/heldout/full_corpus_cdf_clean_n282.json`, **`n=282`**, `0` OOM, `0` spikes; composed from exclusive A100 `1410 MHz` `sace-freeze-v1` runs with cross-run overlap median ratio `1.0000` / `0.070 pp` across 121 shared rows): **`KG-Full` P50 `+8.68%` / GM `+20.78%` / P90 `+63.22%`**, `KG-WO` P50 `+5.81%` / GM `+12.11%`, **`88.36%` (`615/696`)** Fast-entry hits, **`100/282`** zero-check Fast kernels (`.shared` `99.48%`, `.global` `32.34%` agg / `81.82%` median).

### `.tex` Edits Required
- [ ] **N1–N3** Rewrite §1 around the one-line thesis, ≤3 contributions and the single Offline-RL deployment; shrink Eval-4 to half a page.
- [ ] **N4–N5** Lead with the real-corpus CDF; label Curated-30 as the upper bound; ≤5 abstract numbers; drop the strawman ratios.
- [ ] **N6–N7** Retire "Tier"; use the three fault classes (memory / liveness / escape) in the body.
- [ ] **N8–N9** At most seven body experiments; KG-WO appears only as an ablation point.
- [ ] **N10–N12** Present the sanitizer blind spot as a finding; use "lemma-level SMT plus differential testing" wording; add the LoopFinite atomic-contention limitation.
- [ ] **O1–O4** New §Generalization: freeze protocol, held-out corpora, post-hoc labelling, SACE presented as four principles.
