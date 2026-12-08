#pragma once

#include <cstdint>
#include <string>

namespace kernelguard {

// Isolated ATC '27 evaluation-only baselines (NOT part of the core KernelGuard TCB):
//   1. User-space SM partitioning via CUDA 12.4+ Green Contexts (`cuGreenCtxCreate`).
//   2. Zero-copy CUDA IPC handle helpers for Warm-Worker-IPC baseline evaluation.
class GreenContextPartition {
public:
    GreenContextPartition(int device_id = 0, uint32_t sandbox_sms = 14);
    ~GreenContextPartition();

    GreenContextPartition(const GreenContextPartition&) = delete;
    GreenContextPartition& operator=(const GreenContextPartition&) = delete;

    int device_id() const { return device_id_; }
    uint32_t total_sms() const { return total_sms_; }
    uint32_t primary_sms() const { return primary_sms_; }
    uint32_t sandbox_sms() const { return sandbox_sms_; }
    uint64_t primary_stream() const { return primary_stream_; }
    uint64_t sandbox_stream() const { return sandbox_stream_; }
    void destroy();

private:
    int device_id_ = 0;
    uint32_t total_sms_ = 0;
    uint32_t primary_sms_ = 0;
    uint32_t sandbox_sms_ = 0;
    uint64_t primary_green_ctx_ = 0;
    uint64_t sandbox_green_ctx_ = 0;
    uint64_t primary_stream_ = 0;
    uint64_t sandbox_stream_ = 0;
    uint64_t retained_primary_ctx_ = 0;
};

std::string ipc_get_mem_handle(uint64_t dev_ptr);
uint64_t ipc_open_mem_handle(const std::string& raw_handle);
int ipc_close_mem_handle(uint64_t dev_ptr);

} // namespace kernelguard
