#include "canary_allocator.hpp"

#include <vector>

namespace kernelguard {

CanaryAllocator::CanaryAllocator(CudaDriverPort& driver) : driver_(driver) {}

CanaryAllocator::~CanaryAllocator() {
    try {
        clear_canaries();
    } catch (...) {
    }
}

void* CanaryAllocator::allocate(size_t size, void* stream) {
    const size_t size_up4 = (size + 3ULL) & ~3ULL;
    const uint64_t raw = driver_.mem_alloc(kPadBytes + size_up4 + kPadBytes);
    driver_.memset_d32(raw, kMagic, kPadWords, stream);
    driver_.memset_d32(raw + kPadBytes + size_up4, kMagic, kPadWords, stream);
    const uint64_t uptr = raw + kPadBytes;
    {
        std::lock_guard<std::mutex> lk(mu_);
        active_blocks_[uptr] = BlockInfo{raw, size_up4};
    }
    return reinterpret_cast<void*>(uptr);
}

bool CanaryAllocator::free(uint64_t addr) {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = active_blocks_.find(addr);
    if (it == active_blocks_.end()) return false;
    freed_blocks_.push_back(it->second);
    active_blocks_.erase(it);
    return true;
}

uint32_t CanaryAllocator::check_canaries(uint32_t* out_checked_blocks) {
    driver_.synchronize_context();
    std::vector<BlockInfo> snap;
    {
        std::lock_guard<std::mutex> lk(mu_);
        snap.reserve(active_blocks_.size() + freed_blocks_.size());
        for (const auto& kv : active_blocks_) snap.push_back(kv.second);
        for (const auto& b : freed_blocks_) snap.push_back(b);
    }
    uint32_t corrupted = 0;
    uint32_t head[kPadWords];
    uint32_t tail[kPadWords];
    for (const auto& b : snap) {
        try {
            driver_.memcpy_dtoh(head, b.raw_base, sizeof(head), nullptr);
            driver_.memcpy_dtoh(tail, b.raw_base + kPadBytes + b.size_up4, sizeof(tail), nullptr);
        } catch (...) {
            ++corrupted;
            continue;
        }
        bool ok = true;
        for (size_t i = 0; i < kPadWords; ++i) {
            if (head[i] != kMagic || tail[i] != kMagic) {
                ok = false;
                break;
            }
        }
        if (!ok) ++corrupted;
    }
    if (out_checked_blocks) {
        *out_checked_blocks = static_cast<uint32_t>(snap.size());
    }
    return corrupted;
}

void CanaryAllocator::clear_canaries() {
    std::vector<BlockInfo> to_free;
    {
        std::lock_guard<std::mutex> lk(mu_);
        to_free.swap(freed_blocks_);
    }
    for (const auto& b : to_free) {
        driver_.mem_free(b.raw_base);
    }
}

} // namespace kernelguard
