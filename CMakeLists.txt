cmake_minimum_required(VERSION 3.16)
project(KernelGuard LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_CXX_FLAGS_RELEASE "-O3 -DNDEBUG")

set(KG_STRICT_WARNINGS -Wall -Wextra -Werror)

find_package(Threads REQUIRED)
include(CTest)

option(KG_ENABLE_CUDA "Build CUDA VMM runtime, LD_PRELOAD interposition hook, and GPU tests" ON)

if(KG_ENABLE_CUDA)
    if(CMAKE_VERSION VERSION_GREATER_EQUAL "3.17")
        find_package(CUDAToolkit REQUIRED)
        set(KG_CUDA_INCLUDES ${CUDAToolkit_INCLUDE_DIRS})
        set(KG_CUDA_DRIVER_LIB CUDA::cuda_driver)
        set(KG_CUDA_NVRTC_LIB CUDA::nvrtc)
    else()
        if(NOT DEFINED CUDAToolkit_ROOT)
            set(CUDAToolkit_ROOT "/usr/local/cuda")
        endif()
        set(KG_CUDA_INCLUDES "${CUDAToolkit_ROOT}/include")
        find_library(KG_CUDA_DRIVER_LIB NAMES cuda HINTS "${CUDAToolkit_ROOT}/lib64/stubs" "/usr/lib/x86_64-linux-gnu" REQUIRED)
        find_library(KG_CUDA_NVRTC_LIB NAMES nvrtc HINTS "${CUDAToolkit_ROOT}/lib64" REQUIRED)
    endif()
endif()

# ============================================================================
# Pillar 1: Host/Device Guard Context ABI & Fault Telemetry (Zero CUDA deps)
# ============================================================================
add_library(kernelguard_abi STATIC
    src/abi/abi.cpp
)
target_include_directories(kernelguard_abi PUBLIC include)
target_compile_options(kernelguard_abi PRIVATE ${KG_STRICT_WARNINGS})

# ============================================================================
# Pillars 2 & 3: PTX Frontend/Admission/Codegen & SACE Static Analyzer (Zero CUDA deps)
# ============================================================================
add_library(kernelguard_ptx STATIC
    src/ptx/fatbin_utils.cpp
    src/ptx/ptx_ir.cpp
    src/ptx/admission_gate.cpp
    src/ptx/cfg_uniformity.cpp
    src/ptx/sfi_emit.cpp
    src/ptx/barrier_watchdog_emit.cpp
    src/ptx/ptx_rewriter.cpp
    src/sace/symbolic_eval.cpp
    src/sace/loop_prover.cpp
    src/sace/sace_prover.cpp
    src/sace/precondition.cpp
)
target_include_directories(kernelguard_ptx PUBLIC include PRIVATE src/ptx src/sace)
target_compile_options(kernelguard_ptx PRIVATE ${KG_STRICT_WARNINGS})
target_link_libraries(kernelguard_ptx PUBLIC kernelguard_abi PRIVATE ${CMAKE_DL_LIBS})

# ============================================================================
# Pillars 4 & 5 (Pure-CPU Core): VMM Arena, GuardCtxPool, SandboxRuntime,
# GraphTracker, CanaryAllocator, Kernel/Triton Launchers (Zero CUDA deps)
# ============================================================================
set(KG_RUNTIME_CORE_SOURCES
    src/vmm/guard_ctx_pool.cpp
    src/vmm/vmm_arena.cpp
    src/runtime/canary_allocator.cpp
    src/runtime/graph_tracker.cpp
    src/runtime/sandbox_runtime.cpp
    src/runtime/kernel_launcher.cpp
    src/runtime/triton_runtime.cpp
)

add_library(kernelguard_runtime_core STATIC
    ${KG_RUNTIME_CORE_SOURCES}
)
target_include_directories(kernelguard_runtime_core PUBLIC include PRIVATE src/runtime)
target_compile_options(kernelguard_runtime_core PRIVATE ${KG_STRICT_WARNINGS})
target_link_libraries(kernelguard_runtime_core PUBLIC kernelguard_ptx ${CMAKE_DL_LIBS} Threads::Threads)

# Test-only adapters (strictly isolated from production headers & targets)
add_library(kernelguard_test_support STATIC
    tests/support/fake_cuda_driver_adapter.cpp
    tests/support/direct_runtime_hook_adapter.cpp
)
target_include_directories(kernelguard_test_support PUBLIC tests/support include)
target_compile_options(kernelguard_test_support PRIVATE ${KG_STRICT_WARNINGS})
target_link_libraries(kernelguard_test_support PUBLIC kernelguard_runtime_core)

# Pure-CPU Unit & Contract Test Suites (CTest by Confirmed Seams S1–S4)
foreach(_kg_unit_pair
    "kg_test_abi;tests/unit/test_abi_telemetry.cpp;seam_s1_abi_telemetry"
    "kg_test_ptx_sace;tests/unit/test_ptx_sace.cpp;seam_s2_ptx_sace"
    "kg_test_vmm_ctx_pool;tests/unit/test_vmm_ctx_pool.cpp;seam_s3_vmm_ctx_pool"
    "kg_test_runtime_launchers;tests/unit/test_runtime_launchers.cpp;seam_s4_runtime_launchers"
)
    list(GET _kg_unit_pair 0 _target)
    list(GET _kg_unit_pair 1 _src)
    list(GET _kg_unit_pair 2 _ctest_name)
    add_executable(${_target} ${_src})
    target_include_directories(${_target} PRIVATE include tests/support tests/unit)
    target_compile_options(${_target} PRIVATE ${KG_STRICT_WARNINGS})
    target_link_libraries(${_target} PRIVATE kernelguard_test_support kernelguard_runtime_core kernelguard_ptx Threads::Threads)
    add_test(NAME ${_ctest_name} COMMAND ${_target})
endforeach()

# Offline PTX Frontend & SACE Differential Soundness Fuzzer (Seam S2, zero CUDA deps)
add_executable(kg_ptx_fuzzer
    tests/fuzzer/test_ptx_fuzzer.cpp
)
target_include_directories(kg_ptx_fuzzer PRIVATE include)
target_compile_options(kg_ptx_fuzzer PRIVATE ${KG_STRICT_WARNINGS})
target_link_libraries(kg_ptx_fuzzer PRIVATE kernelguard_ptx Threads::Threads)
add_test(NAME seam_s2_ptx_differential_fuzzer COMMAND kg_ptx_fuzzer)

if(KG_ENABLE_CUDA)
    # ========================================================================
    # GPU Production Runtime (RealCudaDriverAdapter + isolated EvalBaselines)
    # ========================================================================
    add_library(kernelguard_vmm STATIC
        ${KG_RUNTIME_CORE_SOURCES}
        src/vmm/real_cuda_driver_adapter.cpp
        src/runtime/eval_baselines.cpp
    )
    target_compile_definitions(kernelguard_vmm PRIVATE KG_HAS_CUDA_DRIVER=1)
    target_include_directories(kernelguard_vmm PUBLIC include PRIVATE src/runtime)
    target_include_directories(kernelguard_vmm SYSTEM PRIVATE ${KG_CUDA_INCLUDES})
    target_compile_options(kernelguard_vmm PRIVATE ${KG_STRICT_WARNINGS})
    target_link_libraries(kernelguard_vmm PUBLIC kernelguard_ptx ${KG_CUDA_DRIVER_LIB} ${CMAKE_DL_LIBS} Threads::Threads)

    # ========================================================================
    # Pillar 6: Domain-Split LD_PRELOAD CUDA Interposition Hook
    # Keep internal C++ symbols strictly hidden so ONLY KG_HOOK_EXPORT is visible.
    # ========================================================================
    add_library(kernelguard_hook SHARED
        src/interpose/hook_control.cpp
        src/interpose/hook_module_launch.cpp
        src/interpose/hook_memory_dma.cpp
        src/interpose/hook_graph.cpp
        src/interpose/hook_vmm_ipc.cpp
        src/interpose/hook_dispatch_table.cpp
    )
    set_target_properties(kernelguard_hook PROPERTIES
        CXX_VISIBILITY_PRESET hidden
        VISIBILITY_INLINES_HIDDEN ON
    )
    target_include_directories(kernelguard_hook PUBLIC include PRIVATE src/interpose)
    target_include_directories(kernelguard_hook SYSTEM PRIVATE ${KG_CUDA_INCLUDES})
    target_compile_options(kernelguard_hook PRIVATE ${KG_STRICT_WARNINGS})
    target_link_options(kernelguard_hook PRIVATE "-Wl,--exclude-libs,ALL")
    target_link_libraries(kernelguard_hook PRIVATE kernelguard_vmm ${KG_CUDA_DRIVER_LIB} ${CMAKE_DL_LIBS} Threads::Threads)

    # Standalone C++ GPU Self-Test Binaries (Seam S5)
    add_executable(kg_cpp_test
        tests/gpu/test_cpp_core.cpp
    )
    target_include_directories(kg_cpp_test PRIVATE include)
    target_include_directories(kg_cpp_test SYSTEM PRIVATE ${KG_CUDA_INCLUDES})
    target_compile_options(kg_cpp_test PRIVATE ${KG_STRICT_WARNINGS})
    target_link_libraries(kg_cpp_test PRIVATE kernelguard_vmm ${KG_CUDA_DRIVER_LIB} ${KG_CUDA_NVRTC_LIB})
    set_target_properties(kg_cpp_test PROPERTIES BUILD_RPATH "${CUDAToolkit_ROOT}/lib64")

    add_executable(kg_hook_test
        tests/hook/test_ld_preload_hook.cpp
    )
    target_include_directories(kg_hook_test PRIVATE include)
    target_include_directories(kg_hook_test SYSTEM PRIVATE ${KG_CUDA_INCLUDES})
    target_compile_options(kg_hook_test PRIVATE ${KG_STRICT_WARNINGS})
    target_link_libraries(kg_hook_test PRIVATE kernelguard_vmm ${KG_CUDA_DRIVER_LIB} ${KG_CUDA_NVRTC_LIB} ${CMAKE_DL_LIBS})
    set_target_properties(kg_hook_test PROPERTIES BUILD_RPATH "${CUDAToolkit_ROOT}/lib64")

    # Thin Pybind11 Python Extension Adapter (_kernelguard_cpp, zero <cuda.h>)
    option(KG_BUILD_PYTHON "Build pybind11 Python extension" ON)
    if(KG_BUILD_PYTHON)
        find_package(Python3 COMPONENTS Interpreter Development QUIET)
        find_package(pybind11 CONFIG QUIET)
        if(NOT pybind11_FOUND AND Python3_FOUND)
            execute_process(
                COMMAND ${Python3_EXECUTABLE} -c "import pybind11; print(pybind11.get_cmake_dir())"
                OUTPUT_VARIABLE PYBIND11_CMAKE_DIR
                OUTPUT_STRIP_TRAILING_WHITESPACE
                ERROR_QUIET
            )
            if(PYBIND11_CMAKE_DIR)
                list(APPEND CMAKE_PREFIX_PATH "${PYBIND11_CMAKE_DIR}")
                find_package(pybind11 CONFIG QUIET)
            endif()
        endif()
        if(pybind11_FOUND)
            pybind11_add_module(_kernelguard_cpp
                src/bindings/pybind_module.cpp
                src/bindings/py_arg_marshal.cpp
                src/bindings/py_triton_bridge.cpp
            )
            target_include_directories(_kernelguard_cpp PRIVATE include src/runtime src/bindings)
            target_compile_options(_kernelguard_cpp PRIVATE ${KG_STRICT_WARNINGS})
            target_link_libraries(_kernelguard_cpp PRIVATE kernelguard_vmm ${KG_CUDA_DRIVER_LIB})
            set_target_properties(_kernelguard_cpp PROPERTIES
                LIBRARY_OUTPUT_DIRECTORY "${CMAKE_SOURCE_DIR}/python/kernelguard"
            )
            message(STATUS "[KernelGuard] Building pybind11 extension _kernelguard_cpp")
        else()
            message(WARNING "[KernelGuard] pybind11 not found; skipping _kernelguard_cpp")
        endif()
    endif()
endif()
