#include "kernelguard/eval_baselines.hpp"

#include <cuda.h>

#include <algorithm>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>

namespace kernelguard {

namespace {

std::mutex& retained_primary_ctx_mu() {
    static std::mutex mu;
    return mu;
}

std::unordered_map<const GreenContextPartition*, CUdevice>& retained_primary_ctxs() {
    static std::unordered_map<const GreenContextPartition*, CUdevice> map;
    return map;
}

} // namespace

GreenContextPartition::GreenContextPartition(int device_id, uint32_t requested_sandbox_sms)
    : device_id_(device_id) {
    struct RollbackGuard {
        GreenContextPartition* self = nullptr;
        ~RollbackGuard() {
            if (self) self->destroy();
        }
    } rollback{this};

    if (cuInit(0) != CUDA_SUCCESS) {
        throw std::runtime_error("cuInit failed in GreenContextPartition");
    }
    CUdevice dev = 0;
    if (cuDeviceGet(&dev, device_id) != CUDA_SUCCESS) {
        throw std::runtime_error("cuDeviceGet failed in GreenContextPartition");
    }

    // Ensure primary context is retained and current on this device.
    CUcontext pctx = nullptr;
    if (cuDevicePrimaryCtxRetain(&pctx, dev) == CUDA_SUCCESS && pctx != nullptr) {
        {
            std::lock_guard<std::mutex> lk(retained_primary_ctx_mu());
            retained_primary_ctxs()[this] = dev;
        }
        CUcontext cur = nullptr;
        if (cuCtxGetCurrent(&cur) == CUDA_SUCCESS && cur == nullptr) {
            cuCtxSetCurrent(pctx);
        }
    }

    CUdevResource total_res{};
    CUresult rc = cuDeviceGetDevResource(dev, &total_res, CU_DEV_RESOURCE_TYPE_SM);
    if (rc != CUDA_SUCCESS) {
        throw std::runtime_error("cuDeviceGetDevResource(SM) failed rc=" + std::to_string(rc));
    }
    total_sms_ = total_res.sm.smCount;

    CUdevResource sandbox_res{};
    CUdevResource primary_res{};
    unsigned int nb_groups = 1;
    unsigned int req = std::max<unsigned int>(1u, requested_sandbox_sms);
    if (req >= total_sms_) {
        req = std::max<unsigned int>(1u, total_sms_ / 2u);
    }

    // Try fine-grained SM split first (0x1 = CU_DEV_SM_RESOURCE_SPLIT_IGNORE_SM_COSCHEDULING),
    // then fall back to default aligned SM partition size if needed (CUDA 12.4-13.0+).
    rc = cuDevSmResourceSplitByCount(&sandbox_res, &nb_groups, &total_res, &primary_res, 0x1u, req);
    if (rc != CUDA_SUCCESS || nb_groups == 0) {
        nb_groups = 1;
        unsigned int aligned_req = std::max<unsigned int>(req, 8u);
        rc = cuDevSmResourceSplitByCount(&sandbox_res, &nb_groups, &total_res, &primary_res, 0u, aligned_req);
    }
    if (rc != CUDA_SUCCESS || nb_groups == 0) {
        throw std::runtime_error("cuDevSmResourceSplitByCount failed rc=" + std::to_string(rc));
    }

    sandbox_sms_ = sandbox_res.sm.smCount;
    primary_sms_ = primary_res.sm.smCount;

    CUdevResourceDesc s_desc = nullptr;
    CUdevResourceDesc p_desc = nullptr;
    if (cuDevResourceGenerateDesc(&s_desc, &sandbox_res, 1) != CUDA_SUCCESS ||
        cuDevResourceGenerateDesc(&p_desc, &primary_res, 1) != CUDA_SUCCESS) {
        throw std::runtime_error("cuDevResourceGenerateDesc failed");
    }

    CUgreenCtx sandbox_gctx = nullptr;
    if (cuGreenCtxCreate(&sandbox_gctx, s_desc, dev, CU_GREEN_CTX_DEFAULT_STREAM) != CUDA_SUCCESS) {
        throw std::runtime_error("cuGreenCtxCreate(sandbox) failed");
    }
    sandbox_green_ctx_ = reinterpret_cast<uint64_t>(sandbox_gctx);

    CUgreenCtx primary_gctx = nullptr;
    if (cuGreenCtxCreate(&primary_gctx, p_desc, dev, CU_GREEN_CTX_DEFAULT_STREAM) != CUDA_SUCCESS) {
        throw std::runtime_error("cuGreenCtxCreate(primary) failed");
    }
    primary_green_ctx_ = reinterpret_cast<uint64_t>(primary_gctx);

    int least_prio = 0;
    int greatest_prio = 0;
    cuCtxGetStreamPriorityRange(&least_prio, &greatest_prio);

    CUstream pstream = nullptr;
    CUstream sstream = nullptr;
    if (cuGreenCtxStreamCreate(&pstream, primary_gctx, CU_STREAM_NON_BLOCKING, greatest_prio) != CUDA_SUCCESS ||
        cuGreenCtxStreamCreate(&sstream, sandbox_gctx, CU_STREAM_NON_BLOCKING, least_prio) != CUDA_SUCCESS) {
        if (pstream) cuStreamDestroy(pstream);
        if (sstream) cuStreamDestroy(sstream);
        throw std::runtime_error("cuGreenCtxStreamCreate failed");
    }
    primary_stream_ = reinterpret_cast<uint64_t>(pstream);
    sandbox_stream_ = reinterpret_cast<uint64_t>(sstream);

    rollback.self = nullptr;
}

GreenContextPartition::~GreenContextPartition() {
    destroy();
}

void GreenContextPartition::destroy() {
    if (sandbox_stream_ != 0) {
        CUstream s = reinterpret_cast<CUstream>(static_cast<uintptr_t>(sandbox_stream_));
        cuStreamSynchronize(s);
        cuStreamDestroy(s);
        sandbox_stream_ = 0;
    }
    if (primary_stream_ != 0) {
        CUstream s = reinterpret_cast<CUstream>(static_cast<uintptr_t>(primary_stream_));
        cuStreamSynchronize(s);
        cuStreamDestroy(s);
        primary_stream_ = 0;
    }
    if (sandbox_green_ctx_ != 0) {
        cuGreenCtxDestroy(reinterpret_cast<CUgreenCtx>(static_cast<uintptr_t>(sandbox_green_ctx_)));
        sandbox_green_ctx_ = 0;
    }
    if (primary_green_ctx_ != 0) {
        cuGreenCtxDestroy(reinterpret_cast<CUgreenCtx>(static_cast<uintptr_t>(primary_green_ctx_)));
        primary_green_ctx_ = 0;
    }
    CUdevice retained_dev = 0;
    bool had_retained = false;
    {
        std::lock_guard<std::mutex> lk(retained_primary_ctx_mu());
        auto it = retained_primary_ctxs().find(this);
        if (it != retained_primary_ctxs().end()) {
            retained_dev = it->second;
            retained_primary_ctxs().erase(it);
            had_retained = true;
        }
    }
    if (had_retained) {
        cuDevicePrimaryCtxRelease(retained_dev);
    }
}

std::string ipc_get_mem_handle(uint64_t dev_ptr) {
    CUipcMemHandle h{};
    CUresult r = cuIpcGetMemHandle(&h, static_cast<CUdeviceptr>(dev_ptr));
    if (r != CUDA_SUCCESS) {
        throw std::runtime_error("cuIpcGetMemHandle failed rc=" + std::to_string(r));
    }
    return std::string(reinterpret_cast<const char*>(&h), sizeof(h));
}

uint64_t ipc_open_mem_handle(const std::string& raw_handle) {
    if (raw_handle.size() != sizeof(CUipcMemHandle)) {
        throw std::runtime_error("Invalid CUipcMemHandle size");
    }
    CUipcMemHandle h{};
    std::memcpy(&h, raw_handle.data(), sizeof(h));
    CUdeviceptr dptr = 0;
    CUresult r = cuIpcOpenMemHandle(&dptr, h, CU_IPC_MEM_LAZY_ENABLE_PEER_ACCESS);
    if (r != CUDA_SUCCESS) {
        throw std::runtime_error("cuIpcOpenMemHandle failed rc=" + std::to_string(r));
    }
    return static_cast<uint64_t>(dptr);
}

int ipc_close_mem_handle(uint64_t dev_ptr) {
    return static_cast<int>(cuIpcCloseMemHandle(static_cast<CUdeviceptr>(dev_ptr)));
}

} // namespace kernelguard
