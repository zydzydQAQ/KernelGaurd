#pragma once

#include "kernelguard/cuda_driver_port.hpp"

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace kernelguard {

// Benchmark-only Canary oracle allocator isolated from SandboxRuntime:
// wraps allocations with 1 KiB 0x5A5A5A5A head/tail guard pads and verifies
// guard integrity across active and retired allocations on demand.
class CanaryAllocator {
public:
    static constexpr size_t kPadBytes = 1024;
    static constexpr size_t kPadWords = kPadBytes / sizeof(uint32_t);
    static constexpr uint32_t kMagic = 0x5A5A5A5Au;

    explicit CanaryAllocator(CudaDriverPort& driver);
    ~CanaryAllocator();

    CanaryAllocator(const CanaryAllocator&) = delete;
    CanaryAllocator& operator=(const CanaryAllocator&) = delete;

    void* allocate(size_t size, void* stream);
    bool free(uint64_t addr);
    uint32_t check_canaries(uint32_t* out_checked_blocks = nullptr);
    void clear_canaries();

private:
    struct BlockInfo {
        uint64_t raw_base = 0;
        size_t size_up4 = 0;
    };

    CudaDriverPort& driver_;
    mutable std::mutex mu_;
    std::unordered_map<uint64_t, BlockInfo> active_blocks_;
    std::vector<BlockInfo> freed_blocks_;
};

} // namespace kernelguard
