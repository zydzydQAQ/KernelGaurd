#pragma once

#include "kernelguard/abi.hpp"
#include "kernelguard/kernel_launcher.hpp"

#include <pybind11/pybind11.h>

#include <cstddef>
#include <cstdint>
#include <tuple>
#include <vector>

namespace kernelguard {
namespace bindings {

// Interned Python attribute keys & VmmTensor fast-path type registration.
void init_interned_py_keys();
void register_vmm_tensor_type(pybind11::object tp);
PyObject* intern_dtype_key();
PyObject* intern_function_key();

// Standard DLPack v0.8 ABI capsule builder (zero libtorch ABI coupling).
pybind11::object make_cuda_dlpack_capsule(uint64_t data_ptr,
                                          const std::vector<int64_t>& shape,
                                          uint8_t dtype_code,
                                          uint8_t dtype_bits,
                                          int32_t device_id);

// Fast PyObject* -> PackedKernelArg marshallers for CUDA & Triton launchers.
bool extract_ptr_fast(PyObject* obj, uint64_t& out_ptr);
void extract_cuda_args(PyObject* args_obj, std::vector<PackedKernelArg>& out_args);
bool extract_triton_args(const TritonKernelArtifact& artifact,
                         const std::vector<uint8_t>& slot_is_float,
                         PyObject* args_tuple,
                         size_t base_offset,
                         std::vector<PackedKernelArg>& out_packed);

// Shared lightweight conversion helpers.
pybind11::dict dispatch_totals_to_dict(const DispatchTotals& dt);
LaunchDims make_launch_dims(std::tuple<uint32_t, uint32_t, uint32_t> grid,
                            std::tuple<uint32_t, uint32_t, uint32_t> block,
                            uint32_t smem);

} // namespace bindings
} // namespace kernelguard
