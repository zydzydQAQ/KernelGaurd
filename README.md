# KernelGuard: Low-Overhead PTX Static–Dynamic Safety Sandbox & User-Space CUDA VMM Runtime

`KernelGuard` resolves the GPU kernel sandboxing impossibility triangle between **naked silent memory corruption / fatal CUDA Context crashes** and **47.5×–175.8× `compute-sanitizer` slowdown / multi-second subprocess or warm-worker respawn tax**, targeting **ACM SIGOPS ATC '27**.

## Primary Deployment Positioning

- **Primary Scenarios**: (1) **Offline RL / Agentic Kernel Search & CI Safety Verification** (Two-Stage contract: Stage 1 vets untrusted candidates under `KG-Full` across nominal and prime-perturbed shapes inside persistent CUDA contexts using **Stage-1 Lazy Single-Entry Compilation**; Stage 2 times verified clean kernels natively for reward scoring); and (2) **Selective Online Hot-Operator Sandboxing** (in-process Tier-A case study protecting SACE-friendly operators such as `LlamaRMSNorm` while resident LLM weights and KV-cache remain in-process without PCIe reload or IPC copy, paired with **Async Epoch Batch Auditing** and step-level `DynamicCache` KV rollback).
- **Performance Framing — Unclipped Real-Corpus CDF (`n = 286`, Locked 1410 MHz, 0 OOM Drops) vs. Tier-4 SACE Upper Bound**: Across **`n = 286`** unclipped real-world verified-clean kernels (`118` upstream `TritonBench_G_v1` + `144` LLM CUDA + `24` LLM Triton, pinned `@triton.autotune` configs, ABBA interleaved, 1410 MHz locked clocks, **0 OOM drops**), `KG-Full` achieves **`+9.94%`** median (**`+23.32%`** geomean, **`+66.53%`** P90, `+127.83%` P95) and `KG-WO` achieves **`+6.38%`** median (**`+13.35%`** geomean, **`+31.28%`** P90) with **`93.36%` (`661/708`)** dynamic launches hitting the precondition-hit Fast entry (`+0.03%` P50 on `n = 144` LLM CUDA; `65/144` [45.1%] true zero-check 100%-SACE kernels at `-0.07%` P50 / `+0.02%` P90). Across all `n = 286` CDF kernels, `67.05%` combined SACE disaggregates to **`99.47%` `.shared`** (`10,987/11,045`) and **`25.75%` aggregate / `61.81%` median `.global`** (`1,967/7,640`), with **`90/286` (31.5%)** true zero-check Fast kernels and **`8.20%` (`106/1,293`) inner-loop soft-barrier demotions** dominating the `>100%` tails. The curated **Tier-4 suite** (`18 CUDA + 12 Triton`, `+1.38%` / `+0.88%` geomean, `0.00%` median; `1.0000×` dynamic SASS insts on `6/6` kernels via `ncu`) represents the **SACE ideal upper bound** on well-structured affine kernels.
- **Write-Only SFI Security Boundary**: Write-Only SFI (`KG-WO`) elides read-only loads across `.global`, `.const`, `.shared`, and `.local` while retaining 100% of write, barrier, and watchdog guards. It guarantees **memory integrity** (blocking cross-tensor corruption, canary smashing, and `ref_output` tampering), but does **not** prevent out-of-bounds reads unless protected by hardware `PROT_NONE`. Untrusted RL/agent candidates must always be vetted under **`KG-Full` (Read+Write)** in Stage 1.

## Repository Layout & Six Deep Technical Pillars

See [docs/architecture.md](file:///home/zyd/code/KernelGuard/docs/architecture.md), [GLOSSARY.md](file:///home/zyd/code/KernelGuard/GLOSSARY.md), [docs/CODING_STANDARDS.md](file:///home/zyd/code/KernelGuard/docs/CODING_STANDARDS.md), and [docs/adr/](file:///home/zyd/code/KernelGuard/docs/adr/) for detailed design documentation.

```text
KernelGuard/
├── include/kernelguard/     # Narrow, CUDA-free public C++17 headers (8 files, zero test/eval adapters)
├── src/
│   ├── abi/                 # Pillar 1: Guard Context ABI, sweep-line regions & fault telemetry (421 LOC)
│   ├── ptx/                 # Pillar 2: Fatbin parser, PTX IR, Admission Gate, CFG/uniformity & SFI codegen (8,836 LOC)
│   ├── sace/                # Pillar 3: SACE symbolic/loop analysis, single-source Canonical Preconditions & LaunchPlanner (11,710 LOC)
│   ├── vmm/                 # Pillar 4: Two-tier VMM Arena, independent GuardCtxPool & uniform RealCudaDriverAdapter (2,892 LOC)
│   ├── runtime/             # Pillar 5: SandboxRuntime, GraphTracker, pure-C++ CUDA/Triton launchers (6,081 LOC) + isolated eval baselines (322 LOC)
│   ├── interpose/           # Pillar 6: Domain-split LD_PRELOAD shims + O(1) symbol dispatch table (6,897 LOC)
│   └── bindings/            # Thin Pybind11 adapter — zero <cuda.h> (pybind_module.cpp 575 LOC + py_{arg_marshal,triton_bridge})
├── python/kernelguard/      # Lean Python facades (VmmTensor, CudaKernelSandbox, TritonKernelGuard, ModelNewSandboxSession; 3,505 LOC, zero ctypes)
├── tests/                   # Seam-oriented CTest & pytest suites: support/, unit/, fuzzer/, gpu/, hook/, python/ (15,188 LOC)
├── benchmarks/              # Paper benchmarks: suites/, motivation/, eval/, harness/
├── tools/                   # Canonical AE entrypoint, figure generator, Z3 verifier & GPU clock/MIG helpers
├── docs/                    # Architecture, verified experiments, coding standards & ADRs
├── results/                 # Canonical ATC '27 JSON artifacts, wild traces & 14 generated figures
└── third_party/             # Pinned KernelBench & TritonBench repositories
```

## Threat Model, Scope & Operational Notes

- **Two-Tier Threat Model**: **Tier-A** (trusted host harness + untrusted GPU kernel/PTX) enforces complete **F1–F7** isolation including semi-adversarial inline PTX and CSPRNG session-token-hardened hook controls; **Tier-B** (untrusted arbitrary Python/C++ `ModelNew` scripts sharing the OS address space) isolates non-malicious GPU faults **F1–F6**, while actively malicious host C++/Python code and host-CPU `SIGSEGV`s require orthogonal OS/container isolation.
- **In-Scope Device Fault Classes (F1–F7)**: Intra-page/cross-page global OOB (`F1`/`F2`), shared/local/const/param OOB & misalignment (`F3`), infinite loops & irreducible SCCs (`F4`), divergent CTA/cross-`.func`/warp-sync & collective mask violations (`F5`), read-only weight/input/ground-truth tampering (`F6`), and semi-adversarial inline PTX / unknown-ISA / `trap` / recursion / reserved-namespace & CUDA-Graph/CUBIN bypasses (`F7`).
- **Clock & Timing Methodology**: Performance microbenchmarks, ablations, dual-corpus CDF, Lazy miss probe, Triton-FE, Exp-M3, Eval-3 crash-rate sensitivity, and Eval-4 hot-plug run with **Persistence Mode and SM clocks locked at 1410 MHz** (`clocks_locked: true`) via [setup_a100_sudo.sh](file:///home/zyd/code/KernelGuard/tools/setup_a100_sudo.sh) and counterbalanced ABBA interleaved `CUevent` timing.
- **Hopper `sm_90a` / Blackwell `sm_100` Status**: Live silicon validation covers Volta (`sm_70`) and Ampere (`sm_80`). CTA-local 16B-aligned `cp.async.bulk` is modeled and assembled via `ptxas sm_90a`; **`wgmma.*` fails closed by default** pending H100 silicon validation (`allow_unverified_sm90_wgmma=True` opt-in). TMA (`cp.async.bulk.tensor`), `setmaxnreg`, sparse `wgmma`, `shared::cluster`, `multimem.*`, and Blackwell `tcgen05.*`/`clusterlaunchcontrol.*` fail closed.
- **Real Hardware MIG Validation**: User-space Green Contexts (`cuGreenCtxCreate`) are measured alongside **real A100 hardware MIG** (`1g.5gb` & `3g.20gb`, `hardware_mig_verified: true`) collected via `sudo STOP_DISPLAY=1 STOP_PERSISTENCED=1 UNLOAD_DRM=1 bash tools/run_mig_1g5gb_sudo.sh`.

## Verified Experimental Results (`1×A100-PCIE-40GB sm_80, Locked 1410 MHz + ABBA` & `1×V100-PCIE-32GB sm_70`)

Full benchmark cross-references and methodology notes are maintained in [docs/experiments.md](file:///home/zyd/code/KernelGuard/docs/experiments.md).

| Suite | Key Verified Metrics | Artifact |
| :--- | :--- | :--- |
| **Test Suites, 38.4k Differential Fuzzer & Z3 5.4.1 SMT** | Core C++17 TCB behind `CudaDriverPort` & `SessionHookPort` (`0` `-Wall -Wextra -Werror` warnings), isolated eval baselines, thin declarative Pybind11 entrypoint (**575 LOC**, zero `<cuda.h>`), lean Python facade (**3,505 LOC**, zero `ctypes`); **CTest 5/5** (`S1` ABI **6/6**, `S2` PTX/SACE **8/8**, `S3` VMM/GuardCtxPool **7/7**, `S4` Runtime/Launchers **6/6**, `S2` Differential Fuzzer **38,402/38,402** real cases, 0 crashes, 0 escapes); **Z3 5.4.1 SMT / Bounded Verifier** (**16/16 isolated lemmas + 87,765 bounded checks**); A100 GPU C++ (**20/20**); A100 `LD_PRELOAD` Hook (**13/13**, incl. custom-kernel timing); Pytest (**46/46**: 14 pure-CPU zero-`torch` + 25 A100 E2E + 7 harness) — **100% PASS** | `tests/`, [verify_sace_z3.py](file:///home/zyd/code/KernelGuard/tools/verify_sace_z3.py) |
| **Eval-1 Safety Matrix** | **70/70 (100.0% Recall)** across F1–F7 (incl. 10 semi-adversarial F7), **0/12 (0.0% FPR)**, **10,000/10,000 stress @ 9,273.3/s** (`1.08 s`, median clean audit **`21.85 μs`**) vs. Bounds-Clamping SFI `0%` recall (`83.33%` silent corruption) | [eval1_safety_matrix.json](file:///home/zyd/code/KernelGuard/results/eval1_safety_matrix.json) |
| **Exp-M2 Blast Radius & MPS** | Naked MPS fault kills healthy co-tenant (`rc=717`); KG-MPS isolates fault (`15,729` healthy iters survived); Subproc spawn `2,734 ms` | [exp_m2_blast_radius.json](file:///home/zyd/code/KernelGuard/results/exp_m2_blast_radius.json), [exp_m2_mps_contagion.json](file:///home/zyd/code/KernelGuard/results/exp_m2_mps_contagion.json) |
| **Exp-M3 Impossibility** | Locked 1410 MHz, 6-round ABBA: `compute-sanitizer memcheck` slows 4M short kernels by **`47.5×–85.1×`** (`synccheck` `18.5×–21.9×`) and *worsens* on **`tiled_gemm` (`166.0×`)** and **`flash_attn` (`175.8×`)**, while `KG-Full` runs at **`+0.00%–+0.56%`** (`100%` SACE) | [exp_m3_impossibility_triangle.json](file:///home/zyd/code/KernelGuard/results/exp_m3_impossibility_triangle.json) |
| **Eval-2 Clean Overhead (Tier-4 SACE Upper Bound)** | Locked 1410 MHz: **18 CUDA**: Full Geomean **`+1.38%`** (P50 **`0.00%`**, WO **`+0.05%`**, NoStatic `+244.66%`), **17/18** at `100%` SACE, rewrite `3.41 ms`, host delta **`+2.91 μs`**. **12 Triton**: **11/12** at `100%` SACE, Full Geomean **`+0.88%`** (P50 **`0.00%`**), Unified C++ E2E **`+7.91%`** (`+3.54 μs`) | [eval2_perf_overhead.json](file:///home/zyd/code/KernelGuard/results/eval2_perf_overhead.json) |
| **Eval-6 `ncu` Microarch** | **6/6 kernels** (`vec_add`, `swiglu`, `rmsnorm`, `softmax_row`, `tiled_gemm_32x32`, `flash_attn_tiled`): **`1.0000×` dynamic SASS insts, +0 regs (`16/16/16/16/30/96`), 0 spills, identical occupancy** | [eval6_ncu_microarch.json](file:///home/zyd/code/KernelGuard/results/eval6_ncu_microarch.json) |
| **Tier-2 Compilation (Eager vs. Stage-1 Lazy, `n = 1,068`)** | **184 `TritonBench_G_v1` scripts (`1,068/1,068 = 100%` admitted compile cleanly)**: **Stage-1 Lazy** cuts PTX expansion **`3.99× → 1.58×`** P50 and **`ptxas` latency** by **`3.21×` mean / `3.44×` P90 / `3.64×` P95 / `5.48×` P99**; Lazy-miss probe: `12.5%` nom / `0.0%` prime miss, `93.51 ms` P50 fallback compile | [eval_tier2_tritonbench.json](file:///home/zyd/code/KernelGuard/results/eval_tier2_tritonbench.json), [eval_lazy_prime_miss.json](file:///home/zyd/code/KernelGuard/results/eval_lazy_prime_miss.json) |
| **Real-Corpus CDF (`n = 286`, Locked 1410 MHz) & Drop Audit** | **Combined (`n = 286`, 0 OOM drops)**: **KG-Full P50 `+9.94%`** (GM **`+23.32%`**, P90 **`+66.53%`**), **KG-WO P50 `+6.38%`** (GM **`+13.35%`**, P90 **`+31.28%`**), **`93.36%` (`661/708`)** Fast-entry hits; drop audit found **16 genuine upstream OOB bugs** (13 `memcheck`-confirmed + 3 source-verified) | [eval_full_corpus_overhead_cdf.json](file:///home/zyd/code/KernelGuard/results/eval_full_corpus_overhead_cdf.json), [eval_cdf_sandbox_fault_audit.json](file:///home/zyd/code/KernelGuard/results/eval_cdf_sandbox_fault_audit.json) |
| **Triton-Frontend Bounds Masking Baseline** | 6 locked-clock ms-scale Triton kernels (60-round ABBA): FE primary **`+16.28%` GM** (`+139.41%` matmul) vs. **`KG-Eager +0.38%` / `KG-Lazy +0.38%`** (`0.00%` P50); adversarial catch FE `1/4` vs. KernelGuard `4/4` | [eval_triton_ir_baseline.json](file:///home/zyd/code/KernelGuard/results/eval_triton_ir_baseline.json) |
| **Eval-5 Ablations & Tier-2 VMM VA Block Pool** | Locked 1410 MHz, 6-round ABBA: Clamping `+73.14%` → NoStatic `+235.58%` → +SACE `+135.96%` → +Hoist `+135.36%` → **KG-Full `+1.65%`** (WO **`-0.16%`**); Dual-Mapped Slab `512→8 MiB` (`-98.44%`), **`8.07×` cold / `7.01×` warm**; **Tier-2 VA Pool**: 4 MiB alloc/free **`23.54×`**, in-session `60×64 MiB` **`5.5×` faster** (`24.22 ms`) at `324.0 MiB` peak (`91.56%` VRAM savings) | [eval5_ablations.json](file:///home/zyd/code/KernelGuard/results/eval5_ablations.json) |
| **Real HW MIG, GreenCtx & Warm-IPC Baselines** | **Real HW A100 MIG**: `1g.5gb` **`5.46×–7.51×`** (`8.89×` FP16 GEMM), `3g.20gb` **`1.77×–2.53×`** vs. `KG-Full 1.00×`; **KG-Full composes inside HW MIG at `-0.47%` to `+0.03%`**. **GreenCtx**: `1.28×–7.47×`, sticky `rc=700` kills primary. **Warm-IPC**: `1.79×` cached / `10.13×` per-call slower, `5.15 s` respawn | [eval_mig_1g5gb_hw.json](file:///home/zyd/code/KernelGuard/results/eval_mig_1g5gb_hw.json), [eval_mig_3g20gb_hw.json](file:///home/zyd/code/KernelGuard/results/eval_mig_3g20gb_hw.json), [eval_mig_full_a100.json](file:///home/zyd/code/KernelGuard/results/eval_mig_full_a100.json) |
| **Cross-Arch V100 (`sm_70`)** | Volta V100-32GB (CUDA 12.6): Eval-1 **68/68 (100% Recall), 0/11 FPR**; Eval-2 18 CUDA Full Geomean **`+0.63%`** (P50 `0.00%`, WO `+0.08%`, NoStatic `+178.07%`) | [eval_cross_arch_v100_sm70.json](file:///home/zyd/code/KernelGuard/results/eval_cross_arch_v100_sm70.json) |
| **Wild Census & Defense** | **7,968 valid wild kernels** (`workers=1`): `3,390` compiled, **`371 (10.94%)` genuine GPU-toxic** (`281` sticky + `52` hang + `38` silent canary; +`5` host `SIGSEGV`). **Live Defense**: **`371/371 (100%)` ctx survival**; 3B-cycle watchdog: `100% (35/35)` hang containment, `2.5% (2/80)` FPR | [exp_m1_full_scale_census.json](file:///home/zyd/code/KernelGuard/results/exp_m1_full_scale_census.json), [watchdog_sensitivity.json](file:///home/zyd/code/KernelGuard/results/wild_scale/watchdog_sensitivity.json) |
| **Eval-3 Multi-Turn & Agent Replay** | **Matched `K = 4` Crash-Rate Sweep**: **`0.99×`** (5%) → **`1.76×`** (27.5%; 80-cand trace **`5.89` vs. `3.13 evals/s` = `1.88×`**; `K = 1`: `2.13×` vs. Warm Pool, `5.56×` vs. cold, `15.14×` vs. sanitizer). **Live multi-turn eval speedups**: Qwen3-32B **`4.08×`**, Kevin-32B **`2.75×` eval / `2.12×` E2E**, KernelLLM-8B **`1.13×`** | [eval3_crash_rate_sensitivity.json](file:///home/zyd/code/KernelGuard/results/eval3_crash_rate_sensitivity.json), [eval3_live_multiturn_evolution.json](file:///home/zyd/code/KernelGuard/results/eval3_live_multiturn_evolution.json), [eval3_kevin_multiturn.json](file:///home/zyd/code/KernelGuard/results/eval3_kevin_multiturn.json), [eval3_kernelllm_triton_multiturn.json](file:///home/zyd/code/KernelGuard/results/eval3_kernelllm_triton_multiturn.json), [eval3_kernelllm_lazy_replay.json](file:///home/zyd/code/KernelGuard/results/eval3_kernelllm_lazy_replay.json) |
| **Eval-4 Live LLM Hot-Plug Case Study** | NUMA-pinned locked 1410 MHz, 14.96 GB BF16 `Llama-3.1-8B`: **13/13 (100%)** Layer-0 F1–F6 + Layer-31 containment, **`300.5 μs`** 1L detect+fallback (**`6,430×–7,760×`** vs. pinned PCIe reload), `332.0 μs` KV truncation, `30.95 ms` 64L async replay; 10% fault TPOT P99 `+1.73%`; 64L Async Epoch `30.49 ms` (`+17.15%` vs. naked custom CUDA, halving Sync `+34.01%`) | [eval4_live_llm_hotplug.json](file:///home/zyd/code/KernelGuard/results/eval4_live_llm_hotplug.json) |

## Quick Start

```bash
# 1. Build Docker image kernelguard:ae-v1 (includes z3-solver)
docker build -t kernelguard:ae-v1 .

# 2. (Optional on 1xA100 sudo node) Lock A100 clock to 1410 MHz before profiling
bash tools/setup_a100_sudo.sh lock

# 3. Build locally inside the container and run all CTest + GPU + Hook + Pytest verification
docker run --rm --gpus '"device=0"' --ipc=host -v "$PWD":/workspace/KernelGuard -w /workspace/KernelGuard \
  kernelguard:ae-v1 bash -c 'cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release && cmake --build build -j && ctest --test-dir build --output-on-failure && pytest -v tests/python/'

# 4. Run full one-command Artifact Evaluation (tests + fuzzer + Z3 SMT + benchmarks + figures)
docker run --rm --gpus '"device=0"' --ipc=host -v "$PWD":/workspace/KernelGuard -w /workspace/KernelGuard \
  -e KERNELGUARD_BUILD=/workspace/KernelGuard/build \
  kernelguard:ae-v1 bash tools/run_all_single_a100.sh

# 5. (Optional on root-capable A100 node) Real Hardware MIG 1g.5gb / 3g.20gb benchmark
sudo bash tools/run_mig_1g5gb_sudo.sh
```

## Pinned Third-Party Benchmarks

- `third_party/KernelBench`: commit `423217d9fda91e0c2d67e4a43bf62f96f6d104f1`
- `third_party/TritonBench`: commit `603e28a5050e8c268f6883a69709d477a272d49a`
