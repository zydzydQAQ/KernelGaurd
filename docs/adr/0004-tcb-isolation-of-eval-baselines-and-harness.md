# Isolate Test Adapters, Evaluation Baselines, and Benchmark CLI from Core TCB

Status: accepted

We isolate `FakeCudaDriverAdapter` in `tests/support/`, evaluation-only `GreenContextPartition` and CUDA IPC helpers in `src/runtime/eval_baselines.*`, the benchmark Canary oracle in `src/runtime/canary_allocator.*`, and the five paper-evaluation CLI commands in `benchmarks/harness/worker_cli.py` (with `kernelguard.worker` retaining only reusable utilities and a thin CLI forwarder). Separating evaluation scaffolding from the production TCB keeps core headers and runtime modules concise while preserving 100% Artifact Evaluation reproducibility.
