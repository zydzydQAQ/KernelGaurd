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

struct AtomicDispatchCounters {
    std::atomic<uint64_t> fast{0};
    std::atomic<uint64_t> watchdog{0};
    std::atomic<uint64_t> checked{0};
    std::atomic<uint64_t> misses{0};

    void record(DispatchTier tier, bool precond_miss = false) {
        if (precond_miss) {
            misses.fetch_add(1, std::memory_order_relaxed);
        }
        if (tier == DispatchTier::Watchdog) {
            watchdog.fetch_add(1, std::memory_order_relaxed);
        } else if (tier == DispatchTier::Checked) {
            checked.fetch_add(1, std::memory_order_relaxed);
        } else {
            fast.fetch_add(1, std::memory_order_relaxed);
        }
    }

    DispatchTotals snapshot() const {
        return DispatchTotals{
            fast.load(std::memory_order_relaxed),
            watchdog.load(std::memory_order_relaxed),
            checked.load(std::memory_order_relaxed),
            misses.load(std::memory_order_relaxed),
        };
    }

    void reset() {
        fast.store(0, std::memory_order_relaxed);
        watchdog.store(0, std::memory_order_relaxed);
        checked.store(0, std::memory_order_relaxed);
        misses.store(0, std::memory_order_relaxed);
    }
};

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

struct TritonSessionDispatchRequest {
    TritonKernelArtifact* artifact = nullptr;
    LaunchDims dims{};
    const std::vector<PackedKernelArg>* args_opt = nullptr;
    uint64_t stream_handle = 0;
    uint64_t orig_fn_override = 0;
    CudaDriverPort* drv = nullptr;
    SessionHookPort* hook = nullptr;
    TritonSessionRegionCache* region_cache = nullptr;
    AtomicDispatchCounters* local_counters = nullptr;
};

TritonSessionDispatchState prepare_triton_session_dispatch(
    const TritonSessionDispatchRequest& req);

void finish_triton_session_dispatch(const TritonSessionDispatchState& state,
                                    bool launched,
                                    uint64_t stream_handle,
                                    CudaDriverPort* drv,
                                    SessionHookPort* hook);

} // namespace detail
} // namespace kernelguard
