cmake_minimum_required(VERSION 3.16)
project(KernelGuard LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_CXX_FLAGS_RELEASE "-O3 -DNDEBUG")

set(KG_STRICT_WARNINGS -Wall -Wextra -Werror)

find_package(Threads REQUIRED)

option(KG_ENABLE_CUDA "Build CUDA VMM runtime, LD_PRELOAD hook, and GPU tests" ON)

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

# 1. Core PTX Analyzer, Launch Planner & Rewriter Library (Zero CUDA dependencies)
add_library(kernelguard_ptx STATIC
    src/ptx/abi.cpp
    src/ptx/fatbin_utils.cpp
    src/ptx/ptx_ir.cpp
    src/ptx/ptx_loop_barrier.cpp
    src/ptx/ptx_analysis.cpp
    src/ptx/ptx_precondition.cpp
    src/ptx/ptx_rewriter.cpp
)
target_include_directories(kernelguard_ptx PUBLIC include PRIVATE src/ptx)
target_compile_options(kernelguard_ptx PRIVATE ${KG_STRICT_WARNINGS})
target_link_libraries(kernelguard_ptx PRIVATE ${CMAKE_DL_LIBS})

# 1b. Hardware-Agnostic Runtime Core + Fake Driver Adapter (Testable on any CPU without GPU)
add_library(kernelguard_runtime_core STATIC
    src/runtime/fake_cuda_driver_adapter.cpp
    src/runtime/vmm_arena.cpp
    src/runtime/sandbox_runtime.cpp
)
target_include_directories(kernelguard_runtime_core PUBLIC include)
target_compile_options(kernelguard_runtime_core PRIVATE ${KG_STRICT_WARNINGS})
target_link_libraries(kernelguard_runtime_core PUBLIC kernelguard_ptx Threads::Threads)

# 1c. Pure-CPU Unit & Contract Test Suite
add_executable(kg_cpu_unit_test
    tests/test_cpu_unit.cpp
)
target_include_directories(kg_cpu_unit_test PRIVATE include)
target_compile_options(kg_cpu_unit_test PRIVATE ${KG_STRICT_WARNINGS})
target_link_libraries(kg_cpu_unit_test PRIVATE kernelguard_runtime_core kernelguard_ptx Threads::Threads)

# 1d. Offline PTX Frontend & SACE Differential Soundness Fuzzer (20,000+ kernels, zero CUDA deps)
add_executable(kg_ptx_fuzzer
    tests/test_ptx_fuzzer.cpp
)
target_include_directories(kg_ptx_fuzzer PRIVATE include)
target_compile_options(kg_ptx_fuzzer PRIVATE ${KG_STRICT_WARNINGS})
target_link_libraries(kg_ptx_fuzzer PRIVATE kernelguard_ptx Threads::Threads)

if(KG_ENABLE_CUDA)
    # 2. Pure User-Space CUDA VMM Arena & Sandbox Runtime Library (with RealCudaDriverAdapter)
    add_library(kernelguard_vmm STATIC
        src/runtime/fake_cuda_driver_adapter.cpp
        src/runtime/vmm_arena.cpp
        src/runtime/sandbox_runtime.cpp
        src/runtime/real_cuda_driver_adapter.cpp
    )
    target_compile_definitions(kernelguard_vmm PRIVATE KG_HAS_CUDA_DRIVER=1)
    target_include_directories(kernelguard_vmm PUBLIC include)
    target_include_directories(kernelguard_vmm SYSTEM PUBLIC ${KG_CUDA_INCLUDES})
    target_compile_options(kernelguard_vmm PRIVATE ${KG_STRICT_WARNINGS})
    target_link_libraries(kernelguard_vmm PUBLIC kernelguard_ptx ${KG_CUDA_DRIVER_LIB} ${CMAKE_DL_LIBS} Threads::Threads)

    # 3. Transparent LD_PRELOAD CUDA Driver & Runtime Interceptor + VMM Pluggable Allocator
    #    Keep internal C++ symbols strictly hidden so LD_PRELOAD exports ONLY intentional extern "C" hooks!
    add_library(kernelguard_hook SHARED
        src/runtime/driver_hook.cpp
    )
    set_target_properties(kernelguard_hook PROPERTIES
        CXX_VISIBILITY_PRESET hidden
        VISIBILITY_INLINES_HIDDEN ON
    )
    target_include_directories(kernelguard_hook PUBLIC include)
    target_include_directories(kernelguard_hook SYSTEM PUBLIC ${KG_CUDA_INCLUDES})
    target_compile_options(kernelguard_hook PRIVATE ${KG_STRICT_WARNINGS})
    target_link_options(kernelguard_hook PRIVATE "-Wl,--exclude-libs,ALL")
    target_link_libraries(kernelguard_hook PRIVATE kernelguard_vmm ${KG_CUDA_DRIVER_LIB} ${CMAKE_DL_LIBS} Threads::Threads)

    # 4. Standalone C++ GPU Self-Test Binaries
    add_executable(kg_cpp_test
        tests/test_cpp_core.cpp
    )
    target_include_directories(kg_cpp_test PRIVATE include)
    target_include_directories(kg_cpp_test SYSTEM PRIVATE ${KG_CUDA_INCLUDES})
    target_compile_options(kg_cpp_test PRIVATE ${KG_STRICT_WARNINGS})
    target_link_libraries(kg_cpp_test PRIVATE kernelguard_vmm ${KG_CUDA_DRIVER_LIB} ${KG_CUDA_NVRTC_LIB})
    set_target_properties(kg_cpp_test PROPERTIES BUILD_RPATH "${CUDAToolkit_ROOT}/lib64")

    add_executable(kg_hook_test
        tests/test_ld_preload_hook.cpp
    )
    target_include_directories(kg_hook_test PRIVATE include)
    target_include_directories(kg_hook_test SYSTEM PRIVATE ${KG_CUDA_INCLUDES})
    target_compile_options(kg_hook_test PRIVATE ${KG_STRICT_WARNINGS})
    target_link_libraries(kg_hook_test PRIVATE kernelguard_vmm ${KG_CUDA_DRIVER_LIB} ${KG_CUDA_NVRTC_LIB} ${CMAKE_DL_LIBS})
    set_target_properties(kg_hook_test PROPERTIES BUILD_RPATH "${CUDAToolkit_ROOT}/lib64")

    # 5. Optional pybind11 Python Extension Module (_kernelguard_cpp)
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
            pybind11_add_module(_kernelguard_cpp src/bindings/pybind_module.cpp)
            target_include_directories(_kernelguard_cpp PRIVATE include)
            target_include_directories(_kernelguard_cpp SYSTEM PRIVATE ${KG_CUDA_INCLUDES})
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
