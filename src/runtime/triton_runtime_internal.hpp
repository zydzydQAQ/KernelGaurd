#pragma once

#include "kernelguard/abi.hpp"
#include "kernelguard/cuda_driver_port.hpp"
#include "kernelguard/kernel_launcher.hpp"

#include <atomic>
#include <cstdint>
#include <memory>
#include <vector>

namespace kernelguard {
namespace detail {

std::shared_ptr<CudaDriverPort> shared_default_driver_port();
std::shared_ptr<SessionHookPort> shared_default_hook_port();
void bump_sym_override_epoch();
uint64_t current_sym_override_epoch();

struct TritonSessionDispatchState {
    bool session_active = false;
    bool skip_ctx_io = false;
    uint64_t target_fn = 0;
    uint64_t dctx = 0;
    TritonKernelArtifact* pin_owner = nullptr;
    uint64_t pin_stream = 0;
    bool has_clone_pin = false;
    bool pin_capturing = false;
};

struct TritonSessionRegionCache {
    uint64_t epoch = UINT64_MAX;
    std::vector<KGRegionDesc> sorted;
    uint64_t ref_base = 0;
    uint64_t ref_end = 0;
};

TritonSessionDispatchState prepare_triton_session_dispatch(
    TritonKernelArtifact& artifact,
    const LaunchDims& dims,
    const std::vector<PackedKernelArg>* args_opt,
    uint64_t stream_handle,
    uint64_t orig_fn_override,
    CudaDriverPort& drv,
    SessionHookPort* hook,
    TritonSessionRegionCache& region_cache,
    std::atomic<uint64_t>* local_fast = nullptr,
    std::atomic<uint64_t>* local_wd = nullptr,
    std::atomic<uint64_t>* local_checked = nullptr,
    std::atomic<uint64_t>* local_misses = nullptr);

void finish_triton_session_dispatch(const TritonSessionDispatchState& state,
                                    bool launched,
                                    uint64_t stream_handle,
                                    CudaDriverPort* drv,
                                    SessionHookPort* hook);

} // namespace detail
} // namespace kernelguard
