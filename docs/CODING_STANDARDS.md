# KernelGuard Coding Standards

These standards govern all C++17, Python, CMake, and test code in `KernelGuard`, and serve as the **Standards** reference for `/code-review`.

## 1. Architecture & Deep-Module Discipline (`codebase-design`)

- **One academic technical point per module**: Each directory under `src/` (`abi`, `ptx`, `sace`, `vmm`, `runtime`, `interpose`, `bindings`) owns one cohesive capability behind a small, stable header in `include/kernelguard/`.
- **Deep over shallow**: Prefer a small interface hiding complex implementation over pass-through wrappers, shadow structs, or speculative indirection. Apply the deletion test: if deleting a module makes complexity vanish, remove it.
- **Seam discipline**: Only introduce an abstract port when at least two real adapters cross it (`CudaDriverPort`: real vs fake; `SessionHookPort`: dlsym vs direct). Never include test-only adapters in production headers under `include/kernelguard/`.
- **Binding purity**: `src/bindings/pybind_module.cpp` must contain binding glue only — zero raw `<cuda.h>` execution logic or business state.
- **No cross-language duplication**: Logic that lives in C++ (`LaunchPlanner`, argument packing, lazy variant compilation, hook bridge, dispatch/timing stats) must not be re-implemented as a parallel fallback in Python.

## 2. C++17 Standards (Google C++ Style Aligned)

- **Warnings as errors**: Every C++ target compiles cleanly with `-std=c++17 -Wall -Wextra -Werror` and zero warnings.
- **Header hygiene**: Public headers in `include/kernelguard/` must be self-contained, zero `<cuda.h>` dependency (except where explicitly part of a CUDA-only implementation `.cpp`), and use `#pragma once`. Internal headers live alongside `.cpp` files under `src/<module>/`.
- **Function & parameter discipline**: Avoid mega-functions and wide parameter lists (>7 positional parameters → group into a focused context/request struct such as `EmitContext`, `LaunchRequest`, or `LaunchRegionsView`).
- **Resource & ownership safety**: Use RAII (`std::unique_ptr`, `std::shared_ptr`, scope guards); never allocate unbounded process-lifetime static buffers (`static std::vector<void*>`) that leak across sessions or graph captures.
- **Symbol visibility**: `libkernelguard_hook.so` compiles with `-fvisibility=hidden` and `-Wl,--exclude-libs,ALL`; only intentional `extern "C"` symbols use `KG_HOOK_EXPORT`.
- **Naming**: `PascalCase` types, `snake_case` functions/variables, `trailing_underscore_` private data members, `kCamelCase` or `KG_UPPER_SNAKE` ABI constants.

## 3. Python Standards (Google Python Style Aligned)

- **Minimum version**: Python 3.10+. Type annotations on all public functions and methods.
- **Core vs. benchmark boundary**: `python/kernelguard/` contains only reusable sandbox runtime facades; paper evaluation CLIs and dataset harnesses live in `benchmarks/harness/`.
- **Zero dead options or side-channel coupling**: Remove unused parameters, dead callbacks, and tautological conditions; core pure-CPU helpers (`telemetry`, `PtxRewriteOptions`) must not require a live GPU at import time.

## 4. Testing Standards (`/tdd`)

- **Test at confirmed seams only (S1–S7)**: Never inspect private attributes (`_cpp_rt`, `_PLANS_BY_CUBIN_HASH`), private headers, or source text (`inspect.getsource`) in tests.
- **Behavior over codegen internals**: Assert on semantic outcomes (`RewriteResult` stats, `RewrittenEntryPlan::prepare_launch` verdicts, differential concrete execution, hardware fault reports) rather than fragile emitted PTX label/register substrings.
- **No tautologies**: Every test assertion must compare against an independent source of truth, never recompute the expected value with the same formula without invoking the system under test.
- **Hermetic fixtures & CTest**: All C++ CPU/fuzzer targets register with CTest (`enable_testing()` / `add_test()`). Python tests use `tests/python/conftest.py` to isolate `TRITON_CACHE_DIR` and temp paths without polluting process globals or `/tmp`.
