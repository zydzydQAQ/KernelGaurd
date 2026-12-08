# Two-Adapter Seams for CUDA Driver and LD_PRELOAD Session Hook

Status: accepted

All C++ runtime and launcher modules (`VmmArena`, `GuardCtxPool`, `SandboxRuntime`, `GraphTracker`, `CudaKernelRunner`, `TritonKernelRunner`) depend strictly on `CudaDriverPort` and `SessionHookPort` with zero `<cuda.h>` or `<Python.h>` includes, leaving `pybind_module.cpp` as a thin binding adapter. Both seams are justified by two real adapters—`RealCudaDriverAdapter` / `FakeCudaDriverAdapter` and `DlSymSessionHookAdapter` / `DirectRuntimeHookAdapter`—so the full execution runtime compiles and tests deterministically on CPU while eliminating Python's duplicate `ctypes` bridge and fallback launch paths.
