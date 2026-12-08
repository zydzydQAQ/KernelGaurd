#include "kernelguard/abi.hpp"
#include "kernelguard/cuda_driver_port.hpp"
#include "kernelguard/ptx_rewriter.hpp"
#include "kernelguard/vmm_arena.hpp"

#include <cuda.h>
#include <dlfcn.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <list>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace py = pybind11;
using namespace kernelguard;

namespace {

std::shared_ptr<CudaDriverPort> shared_driver_port() {
    static std::shared_ptr<CudaDriverPort> port = create_default_cuda_driver_port(false);
    return port;
}

// Lightweight Driver API module/kernel launcher wrapper backed by CudaDriverPort
class DriverModule {
public:
    explicit DriverModule(uint64_t mod_handle, std::shared_ptr<CudaDriverPort> drv)
        : mod_(mod_handle), drv_(std::move(drv)) {}

    ~DriverModule() {
        if (mod_ && drv_) {
            drv_->module_unload(mod_);
            mod_ = 0;
        }
    }

    static std::shared_ptr<DriverModule> load_data(const std::string& image_bytes) {
        auto drv = shared_driver_port();
        uint64_t mod = drv->module_load_ptx_or_cubin(image_bytes.data(), image_bytes.size());
        return std::make_shared<DriverModule>(mod, drv);
    }

    uint64_t handle() const { return mod_; }

    uint64_t get_cached_function(const std::string& func_name) {
        auto it = fn_cache_.find(func_name);
        if (it != fn_cache_.end()) return it->second;
        uint64_t fn = drv_->module_get_function(mod_, func_name);
        fn_cache_.emplace(func_name, fn);
        return fn;
    }

    uint64_t get_cached_global(const std::string& sym_name) {
        auto it = global_cache_.find(sym_name);
        if (it != global_cache_.end()) return it->second;
        uint64_t dptr = drv_->module_get_global(mod_, sym_name);
        global_cache_.emplace(sym_name, dptr);
        return dptr;
    }

    void set_global_u64(const std::string& sym_name, uint64_t val) {
        uint64_t dptr = get_cached_global(sym_name);
        drv_->memcpy_htod(dptr, &val, sizeof(val));
        last_ctx_sym_dctx_ = 0;
    }

    void launch(const std::string& func_name,
                std::tuple<uint32_t, uint32_t, uint32_t> grid,
                std::tuple<uint32_t, uint32_t, uint32_t> block,
                uint32_t shared_mem_bytes,
                uint64_t stream_handle,
                const std::vector<std::pair<std::string, uint64_t>>& args) {
        uint64_t fn = get_cached_function(func_name);
        const size_t n = args.size();

        uint64_t s64_stack[64];
        uint32_t s32_stack[64];
        void* ptrs_stack[64];
        std::vector<uint64_t> s64_heap;
        std::vector<uint32_t> s32_heap;
        std::vector<void*> ptrs_heap;
        uint64_t* s64 = s64_stack;
        uint32_t* s32 = s32_stack;
        void** ptrs = ptrs_stack;
        if (n > 64) {
            s64_heap.resize(n);
            s32_heap.resize(n);
            ptrs_heap.resize(n);
            s64 = s64_heap.data();
            s32 = s32_heap.data();
            ptrs = ptrs_heap.data();
        }

        for (size_t i = 0; i < n; ++i) {
            const auto& tag = args[i].first;
            uint64_t bits = args[i].second;
            if (tag == "u64" || tag == "i64" || tag == "ptr" || tag == "f64") {
                s64[i] = bits;
                ptrs[i] = &s64[i];
            } else {
                s32[i] = static_cast<uint32_t>(bits);
                ptrs[i] = &s32[i];
            }
        }

        LaunchDims dims{
            std::get<0>(grid), std::get<1>(grid), std::get<2>(grid),
            std::get<0>(block), std::get<1>(block), std::get<2>(block),
            shared_mem_bytes,
        };
        int rc = drv_->launch_kernel(
            fn, dims,
            reinterpret_cast<void*>(static_cast<uintptr_t>(stream_handle)),
            n == 0 ? nullptr : ptrs,
            nullptr);
        if (rc != 0) {
            const char* ename = nullptr;
            cuGetErrorName(static_cast<CUresult>(rc), &ename);
            throw std::runtime_error(std::string("cuLaunchKernel failed: ") + (ename ? ename : "ERR"));
        }
    }

    uint64_t last_ctx_sym_dctx_ = 0;
    uint64_t last_ctx_sym_epoch_ = 0;

private:
    uint64_t mod_ = 0;
    std::shared_ptr<CudaDriverPort> drv_;
    std::unordered_map<std::string, uint64_t> fn_cache_;
    std::unordered_map<std::string, uint64_t> global_cache_;
};

int check_cuda_context_health() {
    return shared_driver_port()->synchronize_context();
}

uint64_t get_module_global_ptr(uint64_t mod_handle, const std::string& sym_name) {
    if (mod_handle == 0) return 0;
    CUdeviceptr dptr = 0;
    size_t sz = 0;
    CUresult r = cuModuleGetGlobal(&dptr, &sz, reinterpret_cast<CUmodule>(mod_handle), sym_name.c_str());
    return (r == CUDA_SUCCESS) ? static_cast<uint64_t>(dptr) : 0ULL;
}

bool is_stream_capturing(uint64_t stream_handle) {
    if (stream_handle == 0) return false;
    return shared_driver_port()->is_stream_capturing(
        reinterpret_cast<void*>(static_cast<uintptr_t>(stream_handle)));
}

std::atomic<uint64_t> g_sym_override_epoch{1};

const uint64_t* stage_u64_for_htod(uint64_t val, uint64_t stream_handle, bool* out_is_pinned = nullptr) {
    if (is_stream_capturing(stream_handle)) {
        // Persist host source pointer for CUDA Graph replay lifetime (prevents UAF after ring wrap!).
        static std::mutex g_pinned_u64_mu;
        static std::vector<std::unique_ptr<uint64_t>> g_pinned_u64_bufs;
        auto p = std::make_unique<uint64_t>(val);
        const uint64_t* raw = p.get();
        std::lock_guard<std::mutex> lk(g_pinned_u64_mu);
        g_pinned_u64_bufs.push_back(std::move(p));
        if (out_is_pinned) *out_is_pinned = false;
        return raw;
    }
    static constexpr size_t U64_STAGE_N = 4096;
    static uint64_t* g_dev_u64_pinned = []() -> uint64_t* {
        void* p = shared_driver_port()->host_alloc_pinned(U64_STAGE_N * sizeof(uint64_t));
        if (p) std::memset(p, 0, U64_STAGE_N * sizeof(uint64_t));
        return static_cast<uint64_t*>(p);
    }();
    static std::array<uint64_t, U64_STAGE_N> g_dev_u64_fallback{};
    static std::atomic<uint32_t> g_dev_u64_cursor{0};
    uint32_t slot = g_dev_u64_cursor.fetch_add(1, std::memory_order_relaxed) % U64_STAGE_N;
    if (g_dev_u64_pinned) {
        g_dev_u64_pinned[slot] = val;
        if (out_is_pinned) *out_is_pinned = true;
        return &g_dev_u64_pinned[slot];
    }
    g_dev_u64_fallback[slot] = val;
    if (out_is_pinned) *out_is_pinned = false;
    return &g_dev_u64_fallback[slot];
}

void set_module_global_u64(uint64_t mod_handle,
                           const std::string& sym_name,
                           uint64_t val,
                           uint64_t stream_handle) {
    g_sym_override_epoch.fetch_add(1, std::memory_order_release);
    bool is_pinned = false;
    const uint64_t* src = stage_u64_for_htod(val, stream_handle, &is_pinned);
    auto drv = shared_driver_port();
    uint64_t dptr = drv->module_get_global(mod_handle, sym_name);
    if (is_pinned) {
        drv->memcpy_htod_async(dptr, src, sizeof(uint64_t),
                               reinterpret_cast<void*>(static_cast<uintptr_t>(stream_handle)));
    } else {
        drv->memcpy_htod(dptr, src, sizeof(uint64_t),
                         reinterpret_cast<void*>(static_cast<uintptr_t>(stream_handle)));
    }
}

void write_dev_u64_async(uint64_t dst_dev_ptr, uint64_t val, uint64_t stream_handle) {
    bool is_pinned = false;
    const uint64_t* src = stage_u64_for_htod(val, stream_handle, &is_pinned);
    if (is_pinned) {
        shared_driver_port()->memcpy_htod_async(
            dst_dev_ptr, src, sizeof(uint64_t),
            reinterpret_cast<void*>(static_cast<uintptr_t>(stream_handle)));
    } else {
        shared_driver_port()->memcpy_htod(
            dst_dev_ptr, src, sizeof(uint64_t),
            reinterpret_cast<void*>(static_cast<uintptr_t>(stream_handle)));
    }
}

uint64_t get_module_function(uint64_t mod_handle, const std::string& fn_name) {
    if (mod_handle == 0) return 0;
    CUfunction fn = nullptr;
    CUresult r = cuModuleGetFunction(&fn, reinterpret_cast<CUmodule>(mod_handle), fn_name.c_str());
    return (r == CUDA_SUCCESS && fn) ? reinterpret_cast<uint64_t>(fn) : 0ULL;
}

std::string detect_compute_arch(int device_ordinal) {
    if (cuInit(0) != CUDA_SUCCESS) return "80";
    CUdevice dev = 0;
    if (cuDeviceGet(&dev, device_ordinal) != CUDA_SUCCESS) return "80";
    int major = 8, minor = 0;
    if (cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev) != CUDA_SUCCESS ||
        cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev) != CUDA_SUCCESS) {
        return "80";
    }
    return std::to_string(major * 10 + minor);
}

// User-space CUDA 12.4+ Green Context SM Partitioner (zero root / zero Xorg stop required!)
class GreenContextPartition {
public:
    GreenContextPartition(int device_id, uint32_t requested_sandbox_sms)
        : device_id_(device_id) {
        if (cuInit(0) != CUDA_SUCCESS) {
            throw std::runtime_error("cuInit failed in GreenContextPartition");
        }
        CUdevice dev = 0;
        if (cuDeviceGet(&dev, device_id) != CUDA_SUCCESS) {
            throw std::runtime_error("cuDeviceGet failed in GreenContextPartition");
        }
        // Ensure primary context is retained/initialized on the device
        CUcontext pctx = nullptr;
        if (cuDevicePrimaryCtxRetain(&pctx, dev) == CUDA_SUCCESS && pctx != nullptr) {
            primary_ctx_retained_ = true;
            dev_ = dev;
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
        // then fall back to default aligned SM partition size if needed (compatible with CUDA 12.4-13.0+).
        rc = cuDevSmResourceSplitByCount(
            &sandbox_res, &nb_groups, &total_res, &primary_res,
            0x1u, req);
        if (rc != CUDA_SUCCESS || nb_groups == 0) {
            nb_groups = 1;
            unsigned int aligned_req = std::max<unsigned int>(req, 8u);
            rc = cuDevSmResourceSplitByCount(
                &sandbox_res, &nb_groups, &total_res, &primary_res, 0u, aligned_req);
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

        if (cuGreenCtxCreate(&sandbox_gctx_, s_desc, dev, CU_GREEN_CTX_DEFAULT_STREAM) != CUDA_SUCCESS) {
            throw std::runtime_error("cuGreenCtxCreate(sandbox) failed");
        }
        if (cuGreenCtxCreate(&primary_gctx_, p_desc, dev, CU_GREEN_CTX_DEFAULT_STREAM) != CUDA_SUCCESS) {
            cuGreenCtxDestroy(sandbox_gctx_);
            sandbox_gctx_ = nullptr;
            throw std::runtime_error("cuGreenCtxCreate(primary) failed");
        }

        int least_prio = 0, greatest_prio = 0;
        cuCtxGetStreamPriorityRange(&least_prio, &greatest_prio);

        if (cuGreenCtxStreamCreate(&primary_stream_, primary_gctx_, CU_STREAM_NON_BLOCKING, greatest_prio) != CUDA_SUCCESS ||
            cuGreenCtxStreamCreate(&sandbox_stream_, sandbox_gctx_, CU_STREAM_NON_BLOCKING, least_prio) != CUDA_SUCCESS) {
            destroy();
            throw std::runtime_error("cuGreenCtxStreamCreate failed");
        }
    }

    ~GreenContextPartition() {
        destroy();
    }

    void destroy() {
        if (sandbox_stream_) {
            cuStreamSynchronize(sandbox_stream_);
            cuStreamDestroy(sandbox_stream_);
            sandbox_stream_ = nullptr;
        }
        if (primary_stream_) {
            cuStreamSynchronize(primary_stream_);
            cuStreamDestroy(primary_stream_);
            primary_stream_ = nullptr;
        }
        if (sandbox_gctx_) {
            cuGreenCtxDestroy(sandbox_gctx_);
            sandbox_gctx_ = nullptr;
        }
        if (primary_gctx_) {
            cuGreenCtxDestroy(primary_gctx_);
            primary_gctx_ = nullptr;
        }
        if (primary_ctx_retained_) {
            cuDevicePrimaryCtxRelease(dev_);
            primary_ctx_retained_ = false;
        }
    }

    int device_id() const { return device_id_; }
    uint32_t total_sms() const { return total_sms_; }
    uint32_t primary_sms() const { return primary_sms_; }
    uint32_t sandbox_sms() const { return sandbox_sms_; }
    uint64_t primary_stream() const { return reinterpret_cast<uint64_t>(primary_stream_); }
    uint64_t sandbox_stream() const { return reinterpret_cast<uint64_t>(sandbox_stream_); }

private:
    int device_id_ = 0;
    CUdevice dev_ = 0;
    bool primary_ctx_retained_ = false;
    uint32_t total_sms_ = 0;
    uint32_t primary_sms_ = 0;
    uint32_t sandbox_sms_ = 0;
    CUgreenCtx primary_gctx_ = nullptr;
    CUgreenCtx sandbox_gctx_ = nullptr;
    CUstream primary_stream_ = nullptr;
    CUstream sandbox_stream_ = nullptr;
};

// Standard DLPack v0.8 ABI structs (zero libtorch ABI coupling -> works across all PyTorch 2.x!)
struct KG_DLDevice {
    int32_t device_type; // kDLCUDA = 2
    int32_t device_id;
};

struct KG_DLDataType {
    uint8_t code;   // 0=int, 1=uint, 2=float, 4=bfloat
    uint8_t bits;
    uint16_t lanes;
};

struct KG_DLTensor {
    void* data;
    KG_DLDevice device;
    int32_t ndim;
    KG_DLDataType dtype;
    int64_t* shape;
    int64_t* strides;
    uint64_t byte_offset;
};

struct KG_DLManagedTensor {
    KG_DLTensor dl_tensor;
    void* manager_ctx;
    void (*deleter)(KG_DLManagedTensor* self);
};

struct KG_DLPackHolder {
    std::vector<int64_t> shape;
    std::vector<int64_t> strides;
};

void kg_dlpack_deleter(KG_DLManagedTensor* self) {
    if (!self) return;
    delete static_cast<KG_DLPackHolder*>(self->manager_ctx);
    delete self;
}

void kg_capsule_destructor(PyObject* cap) {
    if (PyCapsule_IsValid(cap, "dltensor")) {
        auto* dlm = static_cast<KG_DLManagedTensor*>(PyCapsule_GetPointer(cap, "dltensor"));
        if (dlm && dlm->deleter) dlm->deleter(dlm);
    }
}

py::object make_cuda_dlpack_capsule(uint64_t data_ptr,
                                    const std::vector<int64_t>& shape,
                                    uint8_t dtype_code,
                                    uint8_t dtype_bits,
                                    int32_t device_id) {
    auto* holder = new KG_DLPackHolder();
    holder->shape = shape;
    holder->strides.resize(shape.size(), 1);
    for (int i = static_cast<int>(shape.size()) - 2; i >= 0; --i) {
        holder->strides[i] = holder->strides[i + 1] * holder->shape[i + 1];
    }

    auto* dlm = new KG_DLManagedTensor();
    dlm->dl_tensor.data = reinterpret_cast<void*>(static_cast<uintptr_t>(data_ptr));
    dlm->dl_tensor.device = KG_DLDevice{2 /*kDLCUDA*/, device_id};
    dlm->dl_tensor.ndim = static_cast<int32_t>(holder->shape.size());
    dlm->dl_tensor.dtype = KG_DLDataType{dtype_code, dtype_bits, 1};
    dlm->dl_tensor.shape = holder->shape.empty() ? nullptr : holder->shape.data();
    dlm->dl_tensor.strides = holder->strides.empty() ? nullptr : holder->strides.data();
    dlm->dl_tensor.byte_offset = 0;
    dlm->manager_ctx = holder;
    dlm->deleter = kg_dlpack_deleter;

    PyObject* cap = PyCapsule_New(dlm, "dltensor", kg_capsule_destructor);
    if (!cap) {
        kg_dlpack_deleter(dlm);
        throw std::runtime_error("Failed to create DLPack capsule");
    }
    return py::reinterpret_steal<py::object>(cap);
}

// ============================================================================
// Deep C++ Triton Hot-Path (Arg Extraction, LRU Cache, Direct cuLaunchKernel,
// Session Proxy via direct dlsym C shims — Zero Python/ctypes per-launch overhead!)
// ============================================================================
PyObject* g_intern_data_ptr = nullptr;
PyObject* g_intern_alloc = nullptr;
PyObject* g_intern_dtype = nullptr;
PyObject* g_intern_function = nullptr;
PyTypeObject* g_vmm_tensor_type = nullptr;

void init_interned_py_keys() {
    if (!g_intern_data_ptr) g_intern_data_ptr = PyUnicode_InternFromString("data_ptr");
    if (!g_intern_alloc)    g_intern_alloc    = PyUnicode_InternFromString("alloc");
    if (!g_intern_dtype)    g_intern_dtype    = PyUnicode_InternFromString("dtype");
    if (!g_intern_function) g_intern_function = PyUnicode_InternFromString("function");
}

bool extract_ptr_fast(PyObject* obj, uint64_t& out_ptr) {
    if (!obj || obj == Py_None) return false;
    if (g_vmm_tensor_type && Py_TYPE(obj) == g_vmm_tensor_type) {
        PyObject* alloc_obj = PyObject_GetAttr(obj, g_intern_alloc);
        if (alloc_obj) {
            bool ok = false;
            try {
                const auto* a = py::cast<const VmmAllocation*>(py::handle(alloc_obj));
                if (a) {
                    out_ptr = a->data_ptr;
                    ok = true;
                }
            } catch (...) {
            }
            Py_DECREF(alloc_obj);
            if (ok) return true;
        } else {
            PyErr_Clear();
        }
    }
    PyObject* dp_attr = PyObject_GetAttr(obj, g_intern_data_ptr);
    if (!dp_attr) {
        PyErr_Clear();
        return false;
    }
    PyObject* res = nullptr;
    if (PyCallable_Check(dp_attr)) {
        res = PyObject_CallNoArgs(dp_attr);
        Py_DECREF(dp_attr);
        if (!res) {
            PyErr_Clear();
            return false;
        }
    } else {
        res = dp_attr;
    }
    if (PyLong_Check(res)) {
        out_ptr = PyLong_AsUnsignedLongLongMask(res);
        Py_DECREF(res);
        return true;
    }
    Py_DECREF(res);
    return false;
}

struct TritonArgSlot {
    size_t user_pos = 0;
    bool is_ptr = false;
    uint8_t byte_size = 8;
    bool is_float = false;
};

struct StreamCloneEntry {
    uint64_t stream_h = 0;
    std::shared_ptr<DriverModule> mod;
    uint64_t sym_dptr = 0;
    uint64_t fast_fn = 0;
    uint64_t checked_fn = 0;
    uint64_t wd_fn = 0;
    CUevent last_launch_ev = nullptr;
    bool pinned_for_graph = false;
    uint32_t active_launchers = 0;
};

static void optin_dynamic_smem_if_needed(uint64_t fn_h, uint32_t smem_bytes) {
    if (fn_h == 0 || smem_bytes < 40960u) return;
    CUfunction fn = reinterpret_cast<CUfunction>(fn_h);
    int static_smem = 0;
    cuFuncGetAttribute(&static_smem, CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, fn);
    if (static_cast<int>(smem_bytes) + static_smem <= 49152) return;
    int max_optin = 0;
    CUdevice dev = 0;
    if (cuCtxGetDevice(&dev) == CUDA_SUCCESS) {
        cuDeviceGetAttribute(&max_optin, CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN, dev);
    }
    int avail_dyn = (max_optin > static_smem) ? (max_optin - static_smem) : static_cast<int>(smem_bytes);
    int req_dyn = static_cast<int>(smem_bytes);
    if (req_dyn <= avail_dyn) {
        cuFuncSetAttribute(fn, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, req_dyn);
    }
}

struct CompiledTritonHandle {
    uint64_t mod_handle = 0;
    uint64_t ctx_sym_dptr = 0;
    uint64_t fast_fn = 0;
    uint64_t checked_fn = 0;
    uint64_t wd_fn = 0;
    uint64_t last_bound_fn = 0;
    uint64_t last_primary_sym_dctx = 0;
    uint64_t last_primary_sym_epoch = 0;
    uint32_t block_x = 128;
    uint32_t smem_bytes = 0;
    std::string entry_name;
    std::shared_ptr<RewrittenEntryPlan> plan;
    size_t sig_len = 0;
    bool extractable = false;
    std::vector<TritonArgSlot> arg_slots;
    size_t trailing_zero_pads = 0;
    bool can_direct_cu_launch = false;
    std::string cubin_bytes;
    bool is_verified_cubin = false;
    bool compiled_write_only = false;
    bool compiled_sace = true;
    py::object compiled_obj;

    // Stage-1 Lazy Single-Entry on-demand fallback compilation (watchdog / checked variants),
    // protected by `lazy_mu` with per-stream DriverModule instances so concurrent streams
    // never race on `__kg_ctx_global` during lazy fallback launches.
    struct LazyVariantInstance {
        std::shared_ptr<DriverModule> mod;
        uint64_t fn = 0;
        uint64_t sym = 0;
        bool pinned_for_graph = false;
    };
    mutable std::mutex lazy_mu;
    py::object lazy_compile_cb;
    std::string lazy_wd_cubin;
    std::string lazy_chk_cubin;
    std::unordered_map<uint64_t, LazyVariantInstance> lazy_wd_by_stream;
    std::unordered_map<uint64_t, LazyVariantInstance> lazy_chk_by_stream;

    bool ensure_lazy_variant(bool want_wd,
                             uint64_t stream_handle,
                             void (*allow_cubin_fn)(int),
                             uint64_t& out_fn,
                             uint64_t& out_sym) {
        std::lock_guard<std::mutex> lk(lazy_mu);
        auto& smap = want_wd ? lazy_wd_by_stream : lazy_chk_by_stream;
        void* sptr = reinterpret_cast<void*>(static_cast<uintptr_t>(stream_handle));
        const bool is_cap = (sptr != nullptr && shared_driver_port()->is_stream_capturing(sptr));
        auto it = smap.find(stream_handle);
        if (it != smap.end() && it->second.fn != 0 && it->second.sym != 0) {
            if (is_cap) it->second.pinned_for_graph = true;
            out_fn = it->second.fn;
            out_sym = it->second.sym;
            return true;
        }
        if (is_cap) {
            // Fail-closed: cuModuleLoadData is illegal during CUDA Graph stream capture.
            throw std::runtime_error(
                "KernelGuard lazy fallback compilation cannot run during active CUDA Graph stream capture; use eager multi-version mode");
        }
        std::string& cached_cubin = want_wd ? lazy_wd_cubin : lazy_chk_cubin;
        if (cached_cubin.empty()) {
            if (!lazy_compile_cb || lazy_compile_cb.is_none()) return false;
            py::object res = lazy_compile_cb(want_wd ? "watchdog" : "checked");
            if (res.is_none()) return false;
            cached_cubin = res.cast<std::string>();
            if (cached_cubin.empty()) return false;
        }
        if (smap.size() >= MAX_STREAM_CLONES) {
            // H4 fix: Never evict a lazy stream clone that was pinned by CUDA Graph capture!
            auto evict_it = smap.end();
            for (auto vit = smap.begin(); vit != smap.end(); ++vit) {
                if (vit->first != stream_handle && !vit->second.pinned_for_graph) {
                    evict_it = vit;
                    break;
                }
            }
            if (evict_it != smap.end()) {
                cuCtxSynchronize();
                smap.erase(evict_it);
            }
        }
        if (allow_cubin_fn) allow_cubin_fn(1);
        std::shared_ptr<DriverModule> lmod;
        try {
            lmod = DriverModule::load_data(cached_cubin);
        } catch (...) {
            if (allow_cubin_fn) allow_cubin_fn(0);
            throw;
        }
        if (allow_cubin_fn) allow_cubin_fn(0);
        uint64_t lfn = lmod->get_cached_function(entry_name);
        uint64_t lsym = get_module_global_ptr(lmod->handle(), "__kg_ctx_global");
        optin_dynamic_smem_if_needed(lfn, smem_bytes);
        if (lfn == 0 || lsym == 0) return false;
        smap[stream_handle] = LazyVariantInstance{std::move(lmod), lfn, lsym, false};
        out_fn = lfn;
        out_sym = lsym;
        return true;
    }

    uint64_t select_target_entry(bool used_wd,
                                 bool used_checked,
                                 uint64_t stream_handle,
                                 uint64_t fast_fn_h,
                                 uint64_t wd_fn_h,
                                 uint64_t checked_fn_h,
                                 void (*allow_cubin_fn)(int),
                                 uint64_t& sym_dptr) {
        if (used_wd) {
            if (wd_fn_h != 0) return wd_fn_h;
            uint64_t lfn = 0, lsym = 0;
            if (ensure_lazy_variant(/*want_wd=*/true, stream_handle, allow_cubin_fn, lfn, lsym)) {
                sym_dptr = lsym;
                return lfn;
            }
            if (checked_fn_h != 0) return checked_fn_h;
            if (ensure_lazy_variant(/*want_wd=*/false, stream_handle, allow_cubin_fn, lfn, lsym)) {
                sym_dptr = lsym;
                return lfn;
            }
            throw std::runtime_error("KernelGuard lazy watchdog/checked fallback unavailable");
        }
        if (used_checked) {
            if (checked_fn_h != 0) return checked_fn_h;
            uint64_t lfn = 0, lsym = 0;
            if (ensure_lazy_variant(/*want_wd=*/false, stream_handle, allow_cubin_fn, lfn, lsym)) {
                sym_dptr = lsym;
                return lfn;
            }
            throw std::runtime_error("KernelGuard lazy checked fallback unavailable");
        }
        return fast_fn_h;
    }

    // LRU per-non-default-stream module clones (max 64 unpinned streams; synchronized before cuModuleUnload!)
    static constexpr size_t MAX_STREAM_CLONES = 64;
    mutable std::mutex stream_mu;
    std::atomic<bool> primary_is_stream0{false};
    bool has_primary_stream = false;
    uint64_t primary_stream = 0;
    bool primary_pinned_for_graph = false;
    std::list<StreamCloneEntry> stream_lru;
    std::unordered_map<uint64_t, std::list<StreamCloneEntry>::iterator> stream_map;
    std::vector<StreamCloneEntry> standby_clones;

    ~CompiledTritonHandle() {
        std::lock_guard<std::mutex> lk(stream_mu);
        for (auto& e : stream_lru) {
            if (e.last_launch_ev) {
                cuEventSynchronize(e.last_launch_ev);
                cuEventDestroy(e.last_launch_ev);
                e.last_launch_ev = nullptr;
            }
        }
        stream_map.clear();
        stream_lru.clear();
        for (auto& e : standby_clones) {
            if (e.last_launch_ev) {
                cuEventDestroy(e.last_launch_ev);
                e.last_launch_ev = nullptr;
            }
        }
        standby_clones.clear();
    }

    bool load_clone_entry(uint64_t stream_h,
                          void (*allow_cubin_fn)(int),
                          StreamCloneEntry& out_entry) const {
        if (cubin_bytes.empty() || entry_name.empty()) return false;
        try {
            if (is_verified_cubin && allow_cubin_fn) allow_cubin_fn(1);
            std::shared_ptr<DriverModule> cmod;
            try {
                cmod = DriverModule::load_data(cubin_bytes);
            } catch (...) {
                if (is_verified_cubin && allow_cubin_fn) allow_cubin_fn(0);
                throw;
            }
            if (is_verified_cubin && allow_cubin_fn) allow_cubin_fn(0);
            uint64_t csym = get_module_global_ptr(cmod->handle(), "__kg_ctx_global");
            uint64_t cfn = get_module_function(cmod->handle(), entry_name);
            uint64_t cchk = checked_fn ? get_module_function(cmod->handle(), entry_name + "__kg_checked") : 0ULL;
            uint64_t cwd = wd_fn ? get_module_function(cmod->handle(), entry_name + "__kg_wd") : 0ULL;
            optin_dynamic_smem_if_needed(cfn, smem_bytes);
            optin_dynamic_smem_if_needed(cchk, smem_bytes);
            optin_dynamic_smem_if_needed(cwd, smem_bytes);
            if (csym != 0 && cfn != 0) {
                out_entry = StreamCloneEntry{stream_h, std::move(cmod), csym, cfn, cchk, cwd, nullptr, false, 0u};
                return true;
            }
        } catch (...) {
        }
        return false;
    }

    size_t prewarm_stream_clones(size_t count, void (*allow_cubin_fn)(int)) {
        std::lock_guard<std::mutex> lk(stream_mu);
        size_t loaded = 0;
        while (standby_clones.size() < count) {
            StreamCloneEntry ent;
            if (!load_clone_entry(0, allow_cubin_fn, ent)) break;
            standby_clones.push_back(std::move(ent));
            ++loaded;
        }
        return loaded;
    }

    struct StreamCloneLaunchPin {
        CompiledTritonHandle* owner = nullptr;
        uint64_t stream_h = 0;
        std::shared_ptr<DriverModule> mod_keepalive;
        bool has_pin = false;
        bool launched = false;
        bool capturing = false;

        StreamCloneLaunchPin() = default;
        StreamCloneLaunchPin(const StreamCloneLaunchPin&) = delete;
        StreamCloneLaunchPin& operator=(const StreamCloneLaunchPin&) = delete;
        ~StreamCloneLaunchPin() { release(); }

        void mark_launched() { launched = true; }
        void release() {
            if (has_pin && owner) {
                owner->release_stream_clone_pin(stream_h, launched, capturing);
                has_pin = false;
            }
            mod_keepalive.reset();
        }
    };

    void release_stream_clone_pin(uint64_t stream_h, bool launched, bool capturing) {
        const bool cur_cap = capturing || is_stream_capturing(stream_h);
        std::lock_guard<std::mutex> lk(stream_mu);
        auto it = stream_map.find(stream_h);
        if (it == stream_map.end()) return;
        auto& ent = *(it->second);
        if (launched && !cur_cap) {
            if (!ent.last_launch_ev) {
                cuEventCreate(&ent.last_launch_ev, CU_EVENT_DISABLE_TIMING);
            }
            if (ent.last_launch_ev) {
                cuEventRecord(ent.last_launch_ev, reinterpret_cast<CUstream>(static_cast<uintptr_t>(stream_h)));
            }
        }
        if (ent.active_launchers > 0) {
            --ent.active_launchers;
        }
    }

    void note_stream_clone_launched(uint64_t stream_h) {
        if (is_stream_capturing(stream_h)) return;
        std::lock_guard<std::mutex> lk(stream_mu);
        auto it = stream_map.find(stream_h);
        if (it == stream_map.end()) return;
        auto& ent = *(it->second);
        if (!ent.last_launch_ev) {
            cuEventCreate(&ent.last_launch_ev, CU_EVENT_DISABLE_TIMING);
        }
        if (ent.last_launch_ev) {
            cuEventRecord(ent.last_launch_ev, reinterpret_cast<CUstream>(static_cast<uintptr_t>(stream_h)));
        }
    }

    bool extract_args_from_tuple(PyObject* args_tuple,
                                 size_t base_offset,
                                 std::vector<uint64_t>& out_raw_bits,
                                 std::vector<uint64_t>& out_ptrs) const {
        if (!extractable || !args_tuple || !PyTuple_Check(args_tuple)) return false;
        const Py_ssize_t tup_len = PyTuple_GET_SIZE(args_tuple);
        const size_t total_params = arg_slots.size() + trailing_zero_pads;
        out_raw_bits.resize(total_params);
        out_ptrs.resize(total_params);

        for (size_t i = 0; i < arg_slots.size(); ++i) {
            const auto& sl = arg_slots[i];
            const size_t idx = base_offset + sl.user_pos;
            if (static_cast<Py_ssize_t>(idx) >= tup_len) return false;
            PyObject* val = PyTuple_GET_ITEM(args_tuple, static_cast<Py_ssize_t>(idx));
            if (val == Py_None) return false;

            if (sl.is_ptr) {
                uint64_t ptr = 0;
                if (!extract_ptr_fast(val, ptr)) return false;
                out_raw_bits[i] = ptr;
                out_ptrs[i] = ptr;
            } else if (PyBool_Check(val)) {
                out_raw_bits[i] = (val == Py_True) ? 1ULL : 0ULL;
                out_ptrs[i] = 0ULL;
            } else if (PyLong_Check(val)) {
                out_raw_bits[i] = PyLong_AsUnsignedLongLongMask(val);
                out_ptrs[i] = 0ULL;
            } else if (PyFloat_Check(val)) {
                double d = PyFloat_AS_DOUBLE(val);
                if (sl.byte_size == 4) {
                    float f = static_cast<float>(d);
                    uint32_t u = 0;
                    std::memcpy(&u, &f, 4);
                    out_raw_bits[i] = u;
                } else {
                    uint64_t u = 0;
                    std::memcpy(&u, &d, 8);
                    out_raw_bits[i] = u;
                }
                out_ptrs[i] = 0ULL;
            } else if (sl.is_float) {
                double d = PyFloat_AsDouble(val);
                if (PyErr_Occurred()) { PyErr_Clear(); return false; }
                if (sl.byte_size == 4) {
                    float f = static_cast<float>(d);
                    uint32_t u = 0;
                    std::memcpy(&u, &f, 4);
                    out_raw_bits[i] = u;
                } else {
                    uint64_t u = 0;
                    std::memcpy(&u, &d, 8);
                    out_raw_bits[i] = u;
                }
                out_ptrs[i] = 0ULL;
            } else {
                return false;
            }
        }
        for (size_t i = arg_slots.size(); i < total_params; ++i) {
            out_raw_bits[i] = 0ULL;
            out_ptrs[i] = 0ULL;
        }
        return true;
    }

    void resolve_stream_module(uint64_t stream_h,
                               uint64_t orig_func,
                               void (*allow_cubin_fn)(int),
                               uint64_t& out_sym,
                               uint64_t& out_fast_fn,
                               uint64_t& out_checked_fn,
                               uint64_t& out_wd_fn,
                               StreamCloneLaunchPin& out_pin) {
        out_pin.release();
        const bool capturing = is_stream_capturing(stream_h);
        std::unique_lock<std::mutex> lk(stream_mu);
        // Maintain standby isolated clones outside capture so PyTorch `with torch.cuda.graph(g):`
        // (which creates fresh internal capture streams) receives an isolated __kg_ctx_global
        // with zero cuModuleLoadData during capture and zero primary-stream data race!
        if (!capturing && standby_clones.size() < 4 && !cubin_bytes.empty() && !entry_name.empty()) {
            while (standby_clones.size() < 4) {
                StreamCloneEntry ent;
                if (!load_clone_entry(0, allow_cubin_fn, ent)) break;
                standby_clones.push_back(std::move(ent));
            }
        }
        if (!has_primary_stream) {
            has_primary_stream = true;
            primary_stream = stream_h;
            primary_is_stream0.store(stream_h == 0, std::memory_order_release);
            if (capturing) primary_pinned_for_graph = true;
            out_sym = ctx_sym_dptr;
            out_fast_fn = orig_func;
            out_checked_fn = checked_fn;
            out_wd_fn = wd_fn;
            return;
        }
        if (stream_h == primary_stream) {
            if (capturing) primary_pinned_for_graph = true;
            out_sym = ctx_sym_dptr;
            out_fast_fn = orig_func;
            out_checked_fn = checked_fn;
            out_wd_fn = wd_fn;
            return;
        }
        auto bind_entry = [&](StreamCloneEntry& ent) {
            if (capturing) ent.pinned_for_graph = true;
            ++ent.active_launchers;
            out_pin.owner = this;
            out_pin.stream_h = stream_h;
            out_pin.mod_keepalive = ent.mod;
            out_pin.has_pin = true;
            out_pin.launched = false;
            out_pin.capturing = capturing;
            out_sym = ent.sym_dptr;
            out_fast_fn = ent.fast_fn;
            out_checked_fn = ent.checked_fn;
            out_wd_fn = ent.wd_fn;
        };

        // Always check per-stream clone map BEFORE checking `capturing` so a warmed-up
        // capture stream retains its isolated __kg_ctx_global instead of racing on primary!
        auto it = stream_map.find(stream_h);
        if (it != stream_map.end()) {
            stream_lru.splice(stream_lru.begin(), stream_lru, it->second);
            bind_entry(*(it->second));
            return;
        }

        // Need a fresh isolated clone for `stream_h`.
        StreamCloneEntry new_ent;
        bool have_clone = false;
        if (!standby_clones.empty()) {
            new_ent = std::move(standby_clones.back());
            standby_clones.pop_back();
            new_ent.stream_h = stream_h;
            new_ent.pinned_for_graph = capturing;
            new_ent.active_launchers = 0;
            have_clone = true;
        } else if (capturing) {
            // Fail-Closed during CUDA Graph capture on an uninitialized secondary stream:
            // cuModuleLoadData is illegal during capture, and falling back to primary's
            // shared __kg_ctx_global would create a cross-stream data race on replay!
            throw std::runtime_error(
                "KernelGuard ConstSymbol ABI: cannot safely capture CUDA Graph on uninitialized secondary stream "
                "(run 1 warmup launch on the capture stream before capture, or call prewarm_stream_clones())");
        } else {
            have_clone = load_clone_entry(stream_h, allow_cubin_fn, new_ent);
        }

        if (have_clone) {
            // NEVER run cuEventSynchronize / cuCtxSynchronize / cuModuleUnload during stream capture!
            // Also skip any clone pinned by a graph or currently executing an in-flight launch (`active_launchers > 0`).
            if (!capturing) {
                size_t unpinned_cnt = 0;
                for (const auto& e : stream_lru) {
                    if (!e.pinned_for_graph) ++unpinned_cnt;
                }
                if (unpinned_cnt >= MAX_STREAM_CLONES) {
                    StreamCloneEntry evicted;
                    bool found_evict = false;
                    for (auto rit = stream_lru.rbegin(); rit != stream_lru.rend(); ++rit) {
                        if (!rit->pinned_for_graph && rit->active_launchers == 0) {
                            auto fwd_it = std::next(rit).base();
                            stream_map.erase(fwd_it->stream_h);
                            evicted = std::move(*fwd_it);
                            stream_lru.erase(fwd_it);
                            found_evict = true;
                            break;
                        }
                    }
                    if (found_evict) {
                        lk.unlock();
                        if (evicted.last_launch_ev) {
                            CUresult qr = cuEventQuery(evicted.last_launch_ev);
                            if (qr == CUDA_ERROR_NOT_READY) {
                                cuEventSynchronize(evicted.last_launch_ev);
                            }
                            cuEventDestroy(evicted.last_launch_ev);
                            evicted.last_launch_ev = nullptr;
                        } else {
                            cuCtxSynchronize();
                        }
                        evicted.mod.reset(); // Safe cuModuleUnload AFTER GPU work on evicted clone completed!
                        lk.lock();
                        // Re-check stream_map after re-locking to close TOCTOU duplicate insertion!
                        auto it2 = stream_map.find(stream_h);
                        if (it2 != stream_map.end()) {
                            new_ent.stream_h = 0;
                            new_ent.pinned_for_graph = false;
                            new_ent.active_launchers = 0;
                            standby_clones.push_back(std::move(new_ent));
                            stream_lru.splice(stream_lru.begin(), stream_lru, it2->second);
                            bind_entry(*(it2->second));
                            return;
                        }
                    }
                }
            }
            stream_lru.push_front(std::move(new_ent));
            stream_map[stream_h] = stream_lru.begin();
            bind_entry(stream_lru.front());
            return;
        }
        // Only if cubin_bytes was unavailable (e.g. non-capturing fallback): synchronize before reusing primary
        lk.unlock();
        cuCtxSynchronize();
        out_sym = ctx_sym_dptr;
        out_fast_fn = orig_func;
        out_checked_fn = checked_fn;
        out_wd_fn = wd_fn;
    }
};

// Direct C function-pointer bridge to preloaded/dlopened libkernelguard_hook.so (zero ctypes overhead!)
struct HookCBridge {
    using IsEnabledFn = int (*)();
    using IsSessionActiveFn = int (*)();
    using IsCircuitBrokenFn = int (*)();
    using GetEpochFn = uint64_t (*)();
    using GetRegionsFn = size_t (*)(uint64_t*, uint64_t*, uint32_t*, uint32_t*, uint32_t*, size_t);
    using PrepCtxFn = uint64_t (*)(uint32_t, uint64_t);
    using UploadCtxFn = uint64_t (*)(const void*, uint64_t);
    using UploadCtxTokenFn = uint64_t (*)(const void*, uint64_t, uint64_t);
    using AuditCtxFn = void (*)(uint64_t);
    using AuditCtxStreamFn = void (*)(uint64_t, uint64_t);
    using AllowCubinFn = void (*)(int);
    using AllowCubinTokenFn = void (*)(int, uint64_t);
    using RecordStreamFn = void (*)(uint64_t);

    IsEnabledFn is_enabled = nullptr;
    IsSessionActiveFn is_session_active = nullptr;
    IsCircuitBrokenFn is_circuit_broken = nullptr;
    GetEpochFn get_epoch = nullptr;
    GetRegionsFn get_regions = nullptr;
    PrepCtxFn prepare_ctx = nullptr;
    UploadCtxFn upload_ctx = nullptr;
    UploadCtxTokenFn upload_ctx_token = nullptr;
    AuditCtxFn audit_ctx = nullptr;
    AuditCtxStreamFn audit_ctx_on_stream = nullptr;
    AllowCubinFn allow_cubin = nullptr;
    AllowCubinTokenFn allow_cubin_token = nullptr;
    RecordStreamFn record_observed_stream = nullptr;

    uint64_t cached_epoch = UINT64_MAX;
    RegionSnapshot cached_snap;

    bool ensure_resolved() {
        if (upload_ctx && prepare_ctx && audit_ctx && get_epoch && get_regions) return true;
        is_enabled             = reinterpret_cast<IsEnabledFn>(dlsym(RTLD_DEFAULT, "kg_hook_is_enabled"));
        is_session_active      = reinterpret_cast<IsSessionActiveFn>(dlsym(RTLD_DEFAULT, "kg_hook_is_session_active"));
        is_circuit_broken      = reinterpret_cast<IsCircuitBrokenFn>(dlsym(RTLD_DEFAULT, "kg_hook_is_circuit_broken"));
        get_epoch              = reinterpret_cast<GetEpochFn>(dlsym(RTLD_DEFAULT, "kg_hook_get_regions_epoch"));
        get_regions            = reinterpret_cast<GetRegionsFn>(dlsym(RTLD_DEFAULT, "kg_hook_get_session_regions"));
        prepare_ctx            = reinterpret_cast<PrepCtxFn>(dlsym(RTLD_DEFAULT, "kg_hook_prepare_triton_ctx"));
        upload_ctx             = reinterpret_cast<UploadCtxFn>(dlsym(RTLD_DEFAULT, "kg_hook_upload_triton_ctx"));
        upload_ctx_token       = reinterpret_cast<UploadCtxTokenFn>(dlsym(RTLD_DEFAULT, "kg_hook_upload_triton_ctx_token"));
        audit_ctx              = reinterpret_cast<AuditCtxFn>(dlsym(RTLD_DEFAULT, "kg_hook_audit_triton_ctx"));
        audit_ctx_on_stream    = reinterpret_cast<AuditCtxStreamFn>(dlsym(RTLD_DEFAULT, "kg_hook_audit_triton_ctx_on_stream"));
        allow_cubin            = reinterpret_cast<AllowCubinFn>(dlsym(RTLD_DEFAULT, "kg_hook_set_allow_verified_cubin"));
        allow_cubin_token      = reinterpret_cast<AllowCubinTokenFn>(dlsym(RTLD_DEFAULT, "kg_hook_set_allow_verified_cubin_token"));
        record_observed_stream = reinterpret_cast<RecordStreamFn>(dlsym(RTLD_DEFAULT, "kg_hook_record_observed_stream"));
        return (upload_ctx != nullptr && prepare_ctx != nullptr);
    }

    const RegionSnapshot& get_cached_snapshot() {
        uint64_t ep = get_epoch ? get_epoch() : 0;
        if (ep != cached_epoch || cached_epoch == UINT64_MAX) {
            size_t cap = 64;
            std::vector<uint64_t> bases, sizes;
            std::vector<uint32_t> perms, ids, is_refs;
            for (;;) {
                bases.resize(cap);
                sizes.resize(cap);
                perms.resize(cap);
                ids.resize(cap);
                is_refs.resize(cap);
                size_t n = get_regions ? get_regions(bases.data(), sizes.data(), perms.data(), ids.data(), is_refs.data(), cap) : 0;
                if (n <= cap) {
                    cached_snap.regions.resize(n);
                    for (size_t i = 0; i < n; ++i) {
                        cached_snap.regions[i] = RegionEntry{
                            bases[i], sizes[i], perms[i], ids[i], is_refs[i] != 0, ""
                        };
                    }
                    break;
                }
                cap = n;
            }
            cached_epoch = ep;
        }
        return cached_snap;
    }
};

HookCBridge g_hook_bridge;
std::atomic<int> g_triton_session_enabled{0};
std::atomic<int> g_triton_session_write_only{0};
std::atomic<int> g_triton_session_sace{1};
std::atomic<uint64_t> g_triton_session_token{0};
std::atomic<int> g_triton_guard_active{0};
std::atomic<int> g_triton_custom_timing{0};
std::atomic<uint64_t> g_triton_session_cycle_budget{20000000ULL};
std::atomic<uint64_t> g_triton_session_launch_count{0};
std::atomic<uint64_t> g_dispatch_fast_count{0};
std::atomic<uint64_t> g_dispatch_watchdog_count{0};
std::atomic<uint64_t> g_dispatch_checked_count{0};
std::atomic<uint64_t> g_precondition_miss_count{0};
std::mutex g_triton_timing_mu;
std::vector<std::pair<CUevent, CUevent>> g_triton_timing_events;

void set_hook_allow_verified_cubin(int allow) {
    g_hook_bridge.ensure_resolved();
    if (g_hook_bridge.allow_cubin_token) {
        g_hook_bridge.allow_cubin_token(allow, g_triton_session_token.load(std::memory_order_acquire));
    } else if (g_hook_bridge.allow_cubin) {
        g_hook_bridge.allow_cubin(allow);
    }
}

inline void record_cpp_dispatch_tier(int tier, bool precond_miss) {
    if (precond_miss) {
        g_precondition_miss_count.fetch_add(1, std::memory_order_relaxed);
    }
    if (tier == 1) {
        g_dispatch_watchdog_count.fetch_add(1, std::memory_order_relaxed);
    } else if (tier == 2) {
        g_dispatch_checked_count.fetch_add(1, std::memory_order_relaxed);
    } else {
        g_dispatch_fast_count.fetch_add(1, std::memory_order_relaxed);
    }
}

void reset_triton_timing() {
    std::lock_guard<std::mutex> lk(g_triton_timing_mu);
    for (auto& pr : g_triton_timing_events) {
        if (pr.first) cuEventDestroy(pr.first);
        if (pr.second) cuEventDestroy(pr.second);
    }
    g_triton_timing_events.clear();
}

double consume_triton_timing_ms() {
    cuCtxSynchronize();
    std::lock_guard<std::mutex> lk(g_triton_timing_mu);
    double total_ms = 0.0;
    for (auto& pr : g_triton_timing_events) {
        float ms = 0.0f;
        if (pr.first && pr.second && cuEventElapsedTime(&ms, pr.first, pr.second) == CUDA_SUCCESS) {
            total_ms += static_cast<double>(ms);
        }
        if (pr.first) cuEventDestroy(pr.first);
        if (pr.second) cuEventDestroy(pr.second);
    }
    g_triton_timing_events.clear();
    return total_ms;
}

// C++ callable replacing Python `_kg_wrapped_run` on `CompiledKernel.run` during ModelNewSandboxSession!
class TritonSessionProxy {
public:
    TritonSessionProxy(std::shared_ptr<CompiledTritonHandle> handle, py::object orig_run)
        : handle_(std::move(handle)), orig_run_(std::move(orig_run)) {}

    py::object call(py::args all_args) {
        PyObject* tup = all_args.ptr();
        const Py_ssize_t nargs = PyTuple_GET_SIZE(tup);
        if (nargs < 5) {
            return orig_run_(*all_args);
        }

        const bool sess_en = (g_triton_session_enabled.load(std::memory_order_relaxed) != 0);
        if (sess_en) {
            g_triton_session_launch_count.fetch_add(1, std::memory_order_relaxed);
        }
        const bool custom_timing = (g_triton_custom_timing.load(std::memory_order_relaxed) != 0);

        const bool hook_ready =
            sess_en &&
            (g_triton_guard_active.load(std::memory_order_relaxed) == 0) &&
            g_hook_bridge.ensure_resolved() &&
            (!g_hook_bridge.is_enabled || g_hook_bridge.is_enabled() != 0);
        if (hook_ready && handle_->ctx_sym_dptr == 0) {
            // C4 fix: Fail-closed instead of silently falling back to unguarded orig_run_ when
            // an uninstrumented pre-session Triton kernel is invoked during an active session.
            throw std::runtime_error(
                "KernelGuard: uninstrumented pre-session Triton kernel blocked during active sandbox session");
        }
        const bool session_active = hook_ready && (handle_->ctx_sym_dptr != 0);
        if (session_active) {
            // Fail-closed cross-session mode guard: never execute a write-only cubin inside a KG-Full
            // session, nor an SACE-optimized cubin when SACE is explicitly disabled!
            if (g_triton_session_write_only.load(std::memory_order_acquire) == 0 && handle_->compiled_write_only) {
                throw std::runtime_error(
                    "KernelGuard: write-only Triton cubin blocked during KG-Full (write_only=False) session");
            }
            if (g_triton_session_sace.load(std::memory_order_acquire) == 0 && handle_->compiled_sace) {
                throw std::runtime_error(
                    "KernelGuard: SACE-optimized Triton cubin blocked when SACE is disabled");
            }
        }

        auto invoke_with_optional_timing = [&](PyObject* call_tuple, uint64_t stream_h) -> py::object {
            if (!custom_timing) {
                PyObject* r = PyObject_CallObject(orig_run_.ptr(), call_tuple);
                if (!r) throw py::error_already_set();
                return py::reinterpret_steal<py::object>(r);
            }
            CUevent e0 = nullptr, e1 = nullptr;
            cuEventCreate(&e0, CU_EVENT_DEFAULT);
            cuEventCreate(&e1, CU_EVENT_DEFAULT);
            CUstream cs = reinterpret_cast<CUstream>(static_cast<uintptr_t>(stream_h));
            if (e0) cuEventRecord(e0, cs);
            PyObject* r = PyObject_CallObject(orig_run_.ptr(), call_tuple);
            if (e1) cuEventRecord(e1, cs);
            if (e0 && e1) {
                std::lock_guard<std::mutex> lk(g_triton_timing_mu);
                g_triton_timing_events.emplace_back(e0, e1);
            } else {
                if (e0) cuEventDestroy(e0);
                if (e1) cuEventDestroy(e1);
            }
            if (!r) throw py::error_already_set();
            return py::reinterpret_steal<py::object>(r);
        };

        PyObject* s_obj = PyTuple_GET_ITEM(tup, 3);
        uint64_t stream_h = (s_obj && s_obj != Py_None && PyLong_Check(s_obj))
                                ? PyLong_AsUnsignedLongLongMask(s_obj)
                                : 0ULL;

        if (!session_active) {
            return invoke_with_optional_timing(tup, stream_h);
        }
        // H4 fix: Always record the stream even when SACE skips ctx HtoD I/O so
        // multi-stream async VMM reclamation knows about peer Triton streams.
        if (g_hook_bridge.record_observed_stream) {
            g_hook_bridge.record_observed_stream(stream_h);
        }
        if (g_hook_bridge.is_circuit_broken && g_hook_bridge.is_circuit_broken() != 0) {
            throw std::runtime_error("KernelGuard session circuit breaker tripped (timeout/deadlock)");
        }

        uint32_t g0 = static_cast<uint32_t>(PyLong_AsUnsignedLongLongMask(PyTuple_GET_ITEM(tup, 0)));
        uint32_t g1 = static_cast<uint32_t>(PyLong_AsUnsignedLongLongMask(PyTuple_GET_ITEM(tup, 1)));
        uint32_t g2 = static_cast<uint32_t>(PyLong_AsUnsignedLongLongMask(PyTuple_GET_ITEM(tup, 2)));
        uint64_t orig_fn = PyLong_AsUnsignedLongLongMask(PyTuple_GET_ITEM(tup, 4));

        uint64_t eff_sym = 0, eff_fast_fn = 0, eff_checked_fn = 0, eff_wd_fn = 0;
        CompiledTritonHandle::StreamCloneLaunchPin clone_pin;
        handle_->resolve_stream_module(stream_h, orig_fn, set_hook_allow_verified_cubin,
                                       eff_sym, eff_fast_fn, eff_checked_fn, eff_wd_fn, clone_pin);

        uint64_t eff_fn = eff_fast_fn;
        uint64_t dctx = 0;
        bool skip_ctx_io = false;
        int dispatch_tier = 0; // 0 = fast/primary, 1 = watchdog, 2 = checked
        bool dispatch_precond_miss = false;

        if (handle_->plan && handle_->extractable &&
            static_cast<size_t>(nargs - 5) >= handle_->sig_len) {
            const size_t user_base = static_cast<size_t>(nargs) - handle_->sig_len;
            if (handle_->extract_args_from_tuple(tup, user_base, raw_bits_scratch_, ptrs_scratch_)) {
                const RegionSnapshot& snap = g_hook_bridge.get_cached_snapshot();
                LaunchDims dims{g0, g1, g2, handle_->block_x, 1u, 1u, handle_->smem_bytes};
                LaunchPolicy pol{g_triton_session_cycle_budget.load(std::memory_order_relaxed),
                                 KG_DEFAULT_STRIDE_MASK};
                PreparedLaunch prep = handle_->plan->prepare_launch(snap, raw_bits_scratch_, dims, pol);
                dispatch_precond_miss = !prep.preconditions_satisfied;
                if (prep.used_watchdog_clone) {
                    if (eff_wd_fn != 0) {
                        eff_fn = eff_wd_fn;
                        dispatch_tier = 1;
                    } else if (handle_->ensure_lazy_variant(/*want_wd=*/true, stream_h, set_hook_allow_verified_cubin, eff_fn, eff_sym)) {
                        dispatch_tier = 1;
                    } else if (eff_checked_fn != 0) {
                        eff_fn = eff_checked_fn;
                        dispatch_tier = 2;
                    } else if (handle_->ensure_lazy_variant(/*want_wd=*/false, stream_h, set_hook_allow_verified_cubin, eff_fn, eff_sym)) {
                        dispatch_tier = 2;
                    } else {
                        throw std::runtime_error("KernelGuard lazy watchdog/checked fallback unavailable");
                    }
                } else if (prep.used_checked_clone) {
                    dispatch_tier = 2;
                    if (eff_checked_fn != 0) {
                        eff_fn = eff_checked_fn;
                    } else if (!handle_->ensure_lazy_variant(/*want_wd=*/false, stream_h, set_hook_allow_verified_cubin, eff_fn, eff_sym)) {
                        throw std::runtime_error("KernelGuard lazy checked fallback unavailable");
                    }
                }
                if (!handle_->plan->fast_entry_uses_ctx() &&
                    prep.preconditions_satisfied && !prep.used_checked_clone && !prep.used_watchdog_clone) {
                    skip_ctx_io = true;
                } else {
                    if (g_hook_bridge.upload_ctx_token) {
                        dctx = g_hook_bridge.upload_ctx_token(
                            &prep.host_ctx, stream_h, g_triton_session_token.load(std::memory_order_acquire));
                    } else {
                        dctx = g_hook_bridge.upload_ctx(&prep.host_ctx, stream_h);
                    }
                }
            } else if (eff_checked_fn != 0) {
                eff_fn = eff_checked_fn;
                dispatch_tier = 2;
                dispatch_precond_miss = true;
            } else if (handle_->plan->has_checked_clone()) {
                dispatch_tier = 2;
                dispatch_precond_miss = true;
                if (!handle_->ensure_lazy_variant(/*want_wd=*/false, stream_h, set_hook_allow_verified_cubin, eff_fn, eff_sym)) {
                    throw std::runtime_error("KernelGuard lazy checked fallback unavailable");
                }
            }
        } else if (eff_checked_fn != 0) {
            eff_fn = eff_checked_fn;
            dispatch_tier = 2;
            dispatch_precond_miss = true;
        } else if (handle_->plan && handle_->plan->has_checked_clone()) {
            dispatch_tier = 2;
            dispatch_precond_miss = true;
            if (!handle_->ensure_lazy_variant(/*want_wd=*/false, stream_h, set_hook_allow_verified_cubin, eff_fn, eff_sym)) {
                throw std::runtime_error("KernelGuard lazy checked fallback unavailable");
            }
        }
        record_cpp_dispatch_tier(dispatch_tier, dispatch_precond_miss);

        if (!skip_ctx_io) {
            if (dctx == 0) {
                dctx = g_hook_bridge.prepare_ctx(handle_->smem_bytes, stream_h);
            }
            write_dev_u64_async(eff_sym, dctx, stream_h);
            if (eff_sym == handle_->ctx_sym_dptr) {
                handle_->last_primary_sym_dctx = 0;
            }
        }

        py::object res;
        if (eff_fn == orig_fn) {
            res = invoke_with_optional_timing(tup, stream_h);
        } else {
            PyObject* patched_tup = PyTuple_New(nargs);
            if (!patched_tup) throw py::error_already_set();
            for (Py_ssize_t i = 0; i < nargs; ++i) {
                if (i == 4) {
                    PyTuple_SET_ITEM(patched_tup, i, PyLong_FromUnsignedLongLong(eff_fn));
                } else {
                    PyObject* item = PyTuple_GET_ITEM(tup, i);
                    Py_INCREF(item);
                    PyTuple_SET_ITEM(patched_tup, i, item);
                }
            }
            try {
                res = invoke_with_optional_timing(patched_tup, stream_h);
            } catch (...) {
                Py_DECREF(patched_tup);
                throw;
            }
            Py_DECREF(patched_tup);
        }

        clone_pin.mark_launched();
        clone_pin.release();

        if (!skip_ctx_io) {
            if (g_hook_bridge.audit_ctx_on_stream) {
                g_hook_bridge.audit_ctx_on_stream(dctx, stream_h);
            } else if (g_hook_bridge.audit_ctx) {
                g_hook_bridge.audit_ctx(dctx);
            }
        }
        return res;
    }

private:
    std::shared_ptr<CompiledTritonHandle> handle_;
    py::object orig_run_;
    std::vector<uint64_t> raw_bits_scratch_;
    std::vector<uint64_t> ptrs_scratch_;
};

// High-speed C++ Triton Guard Runtime with LRU eviction (NO 512 hard cap!) & Direct cuLaunchKernel
class TritonGuardRuntime {
public:
    explicit TritonGuardRuntime(size_t max_cache_entries = 2048)
        : max_cache_entries_(max_cache_entries > 0 ? max_cache_entries : 2048) {}

    ~TritonGuardRuntime() {
        if (ev0_) cuEventDestroy(ev0_);
        if (ev1_) cuEventDestroy(ev1_);
        if (pinned_hdr_) {
            shared_driver_port()->host_free_pinned(pinned_hdr_);
            pinned_hdr_ = nullptr;
        }
        if (pinned_batch_buf_) {
            shared_driver_port()->host_free_pinned(pinned_batch_buf_);
            pinned_batch_buf_ = nullptr;
            pinned_batch_bytes_ = 0;
        }
    }

    size_t cache_size() const { return lru_list_.size(); }
    size_t cache_capacity() const { return max_cache_entries_; }

    void clear_cache() {
        lru_map_.clear();
        lru_list_.clear();
    }

    py::dict dispatch_stats() const {
        py::dict d;
        const uint64_t f = rt_dispatch_fast_.load(std::memory_order_relaxed);
        const uint64_t w = rt_dispatch_watchdog_.load(std::memory_order_relaxed);
        const uint64_t c = rt_dispatch_checked_.load(std::memory_order_relaxed);
        const uint64_t m = rt_precond_miss_.load(std::memory_order_relaxed);
        d["dispatch_fast_count"] = f;
        d["dispatch_watchdog_count"] = w;
        d["dispatch_checked_count"] = c;
        d["precondition_miss_count"] = m;
        d["total_dispatches"] = f + w + c;
        return d;
    }

    void reset_dispatch_stats() {
        rt_dispatch_fast_.store(0, std::memory_order_relaxed);
        rt_dispatch_watchdog_.store(0, std::memory_order_relaxed);
        rt_dispatch_checked_.store(0, std::memory_order_relaxed);
        rt_precond_miss_.store(0, std::memory_order_relaxed);
    }

    // Build a fast Triton specialization key (matching Triton's divisibility=16, equal_to_1, and positional constexpr rules)
    static bool build_spec_key(uint64_t jit_fn_id,
                               py::tuple args_tup,
                               py::dict kwargs_dict,
                               uint64_t constexpr_pos_mask,
                               std::string& out_key) {
        out_key.clear();
        out_key.reserve(128);
        auto append_u64 = [&](uint64_t v) {
            out_key.append(reinterpret_cast<const char*>(&v), sizeof(v));
        };
        append_u64(jit_fn_id);
        append_u64(constexpr_pos_mask);
        PyObject* tup = args_tup.ptr();
        const Py_ssize_t nargs = PyTuple_GET_SIZE(tup);
        append_u64(static_cast<uint64_t>(nargs));
        for (Py_ssize_t i = 0; i < nargs; ++i) {
            PyObject* v = PyTuple_GET_ITEM(tup, i);
            const bool is_ce = (i >= 64) || (((constexpr_pos_mask >> static_cast<unsigned>(i)) & 1ULL) != 0ULL);
            if (v == Py_None) {
                append_u64(0x10ULL);
            } else if (PyBool_Check(v)) {
                append_u64(0x20ULL | (v == Py_True ? 1ULL : 0ULL));
            } else if (PyLong_Check(v)) {
                int overflow = 0;
                long long sv = PyLong_AsLongLongAndOverflow(v, &overflow);
                if (overflow != 0 || PyErr_Occurred()) {
                    PyErr_Clear();
                    return false;
                }
                uint64_t uv = static_cast<uint64_t>(sv);
                if (is_ce) {
                    append_u64(0x38ULL);
                    append_u64(uv);
                } else {
                    uint64_t flags = 0x30ULL;
                    if (sv == 1LL) flags |= 1ULL;
                    if ((uv & 15ULL) == 0ULL) flags |= 2ULL;
                    // Distinguish Triton i32 vs i64 specialization!
                    if (sv < -2147483648LL || sv > 2147483647LL) flags |= 4ULL;
                    append_u64(flags);
                }
            } else if (PyFloat_Check(v)) {
                if (is_ce) {
                    double d = PyFloat_AS_DOUBLE(v);
                    uint64_t u = 0;
                    std::memcpy(&u, &d, 8);
                    append_u64(0x48ULL);
                    append_u64(u);
                } else {
                    append_u64(0x40ULL);
                }
            } else if (is_ce) {
                if (PyUnicode_Check(v)) {
                    Py_ssize_t slen = 0;
                    const char* s = PyUnicode_AsUTF8AndSize(v, &slen);
                    if (!s) { PyErr_Clear(); return false; }
                    append_u64(0x68ULL);
                    append_u64(static_cast<uint64_t>(slen));
                    out_key.append(s, static_cast<size_t>(slen));
                } else {
                    return false;
                }
            } else {
                uint64_t ptr = 0;
                if (!extract_ptr_fast(v, ptr)) return false;
                uint64_t dtype_tag = 0;
                PyObject* dt = PyObject_GetAttr(v, g_intern_dtype);
                if (dt) {
                    dtype_tag = reinterpret_cast<uint64_t>(dt);
                    Py_DECREF(dt);
                } else {
                    PyErr_Clear();
                }
                append_u64(0x50ULL | ((ptr & 15ULL) == 0ULL ? 1ULL : 0ULL));
                append_u64(dtype_tag);
            }
        }
        // Append sorted constexpr/kwarg items
        const Py_ssize_t nkw = PyDict_Size(kwargs_dict.ptr());
        append_u64(static_cast<uint64_t>(nkw));
        if (nkw > 0) {
            std::vector<std::pair<std::string, std::string>> kvs;
            kvs.reserve(static_cast<size_t>(nkw));
            PyObject *k = nullptr, *val = nullptr;
            Py_ssize_t pos = 0;
            while (PyDict_Next(kwargs_dict.ptr(), &pos, &k, &val)) {
                const char* ks = PyUnicode_AsUTF8(k);
                if (!ks) { PyErr_Clear(); return false; }
                std::string vs;
                if (PyBool_Check(val)) {
                    vs = (val == Py_True) ? "B1" : "B0";
                } else if (PyLong_Check(val)) {
                    vs = "I" + std::to_string(PyLong_AsLongLong(val));
                    if (PyErr_Occurred()) { PyErr_Clear(); return false; }
                } else if (PyFloat_Check(val)) {
                    double d = PyFloat_AS_DOUBLE(val);
                    uint64_t u = 0;
                    std::memcpy(&u, &d, 8);
                    vs = "F" + std::to_string(u);
                } else if (PyUnicode_Check(val)) {
                    const char* s = PyUnicode_AsUTF8(val);
                    if (!s) { PyErr_Clear(); return false; }
                    vs = std::string("S") + s;
                } else if (val == Py_None) {
                    vs = "N";
                } else {
                    return false; // Non-primitive kwarg (e.g. tensor kwarg) -> safe warmup fallback
                }
                kvs.emplace_back(ks, std::move(vs));
            }
            std::sort(kvs.begin(), kvs.end());
            for (const auto& pr : kvs) {
                out_key.append(pr.first);
                out_key.push_back('=');
                out_key.append(pr.second);
                out_key.push_back(';');
            }
        }
        return true;
    }

    std::shared_ptr<CompiledTritonHandle> lookup_handle(uint64_t jit_fn_id,
                                                        py::tuple args_tup,
                                                        py::dict kwargs_dict,
                                                        uint64_t constexpr_pos_mask = 0) {
        if (!build_spec_key(jit_fn_id, args_tup, kwargs_dict, constexpr_pos_mask, key_scratch_)) return nullptr;
        auto it = lru_map_.find(key_scratch_);
        if (it == lru_map_.end()) return nullptr;
        lru_list_.splice(lru_list_.begin(), lru_list_, it->second);
        return it->second->second;
    }

    void put_handle(uint64_t jit_fn_id,
                    py::tuple args_tup,
                    py::dict kwargs_dict,
                    std::shared_ptr<CompiledTritonHandle> handle,
                    uint64_t constexpr_pos_mask = 0) {
        if (!handle || !build_spec_key(jit_fn_id, args_tup, kwargs_dict, constexpr_pos_mask, key_scratch_)) return;
        auto it = lru_map_.find(key_scratch_);
        if (it != lru_map_.end()) {
            it->second->second = std::move(handle);
            lru_list_.splice(lru_list_.begin(), lru_list_, it->second);
            return;
        }
        if (lru_list_.size() >= max_cache_entries_) {
            lru_map_.erase(lru_list_.back().first);
            lru_list_.pop_back();
        }
        lru_list_.emplace_front(key_scratch_, std::move(handle));
        lru_map_[lru_list_.front().first] = lru_list_.begin();
    }

    // Single-call C++ hot path: extract args -> SACE launch plan -> upload dctx -> bind global
    // -> direct cuLaunchKernel -> single-roundtrip sync+audit -> return (FaultReport, kernel_ms, ok)!
    std::tuple<FaultReport, double, bool> launch_and_audit(
        const std::shared_ptr<CompiledTritonHandle>& handle,
        VmmArena& arena,
        uint32_t g0,
        uint32_t g1,
        uint32_t g2,
        py::tuple args_tup,
        uint64_t cycle_budget,
        bool lock_ref,
        bool record_timing,
        uint64_t stream_handle = 0) {

        if (!handle || !handle->can_direct_cu_launch || !handle->plan ||
            handle->ctx_sym_dptr == 0 || handle->fast_fn == 0) {
            return {FaultReport{}, 0.0, false};
        }
        if (!handle->extract_args_from_tuple(args_tup.ptr(), 0, raw_bits_, param_ptrs_)) {
            return {FaultReport{}, 0.0, false};
        }
        if (g0 == 0 || g1 == 0 || g2 == 0) {
            return {FaultReport{}, 0.0, true};
        }

        const size_t n_params = raw_bits_.size();
        const auto& pdescs = handle->plan->params();
        if (n_params != pdescs.size()) {
            return {FaultReport{}, 0.0, false};
        }

        // Pack kernelParams on stack (heap fallback only for > 64 params)
        uint64_t s64_stack[64];
        uint32_t s32_stack[64];
        void* kp_stack[64];
        std::vector<uint64_t> s64_heap;
        std::vector<uint32_t> s32_heap;
        std::vector<void*> kp_heap;
        uint64_t* s64 = s64_stack;
        uint32_t* s32 = s32_stack;
        void** kp = kp_stack;
        if (n_params > 64) {
            s64_heap.resize(n_params);
            s32_heap.resize(n_params);
            kp_heap.resize(n_params);
            s64 = s64_heap.data();
            s32 = s32_heap.data();
            kp = kp_heap.data();
        }
        for (size_t i = 0; i < n_params; ++i) {
            if (pdescs[i].byte_size >= 8u || pdescs[i].is_pointer) {
                s64[i] = raw_bits_[i];
                kp[i] = &s64[i];
            } else {
                s32[i] = static_cast<uint32_t>(raw_bits_[i]);
                kp[i] = &s32[i];
            }
        }

        if (lock_ref) {
            arena.lock_ref_regions_for_launch();
        } else if (!is_stream_capturing(stream_handle)) {
            arena.unmap_drained_ro_rw_aliases();
        }
        struct RefUnlocker {
            VmmArena& a;
            bool active;
            ~RefUnlocker() {
                if (active) {
                    try { a.unlock_ref_regions_after_launch(); } catch (...) {}
                }
            }
        } ref_guard{arena, lock_ref};

        auto reg_cache = arena.cached_sorted_regions_ptr();
        LaunchDims dims{g0, g1, g2, handle->block_x, 1u, 1u, handle->smem_bytes};
        LaunchPolicy pol{cycle_budget, KG_DEFAULT_STRIDE_MASK};
        KernelGuardCtx host_ctx;
        bool precond_ok = true;
        bool used_checked = false;
        bool used_wd = false;
        handle->plan->prepare_launch_fast(
            reg_cache->table, reg_cache->ref_base, reg_cache->ref_end,
            raw_bits_, dims, pol, host_ctx, precond_ok, used_checked,
            &used_wd, /*skip_ctx_if_fast_unused=*/true);

        CUstream cs = reinterpret_cast<CUstream>(stream_handle);
        uint64_t sym_dptr = handle->ctx_sym_dptr;
        uint64_t fast_fn_h = handle->fast_fn;
        uint64_t checked_fn_h = handle->checked_fn;
        uint64_t wd_fn_h = handle->wd_fn;
        CompiledTritonHandle::StreamCloneLaunchPin clone_pin;
        // Route through resolve_stream_module whenever stream_handle != 0 OR before stream 0
        // has claimed primary ownership (prevents stream 0 and a non-zero stream from sharing
        // handle->ctx_sym_dptr regardless of launch order, while keeping stream 0 lock-free).
        if (stream_handle != 0 || !handle->primary_is_stream0.load(std::memory_order_acquire)) {
            handle->resolve_stream_module(stream_handle, handle->fast_fn, set_hook_allow_verified_cubin,
                                          sym_dptr, fast_fn_h, checked_fn_h, wd_fn_h, clone_pin);
        }
        uint64_t target_fn = handle->select_target_entry(
            used_wd, used_checked, stream_handle, fast_fn_h, wd_fn_h, checked_fn_h,
            set_hook_allow_verified_cubin, sym_dptr);
        const int tier = used_wd ? 1 : (used_checked ? 2 : 0);
        record_rt_dispatch_tier(tier, !precond_ok);

        const bool skip_ctx_io =
            (!handle->plan->fast_entry_uses_ctx() && precond_ok && !used_checked && !used_wd);
        uint64_t dctx = 0;
        struct CtxInFlightGuard {
            VmmArena& a;
            bool acquired = false;
            ~CtxInFlightGuard() {
                if (acquired) {
                    try { a.release_ctx_slot_in_flight(1); } catch (...) {}
                }
            }
        } in_flight_guard{arena, false};
        if (!skip_ctx_io) {
            dctx = arena.acquire_device_ctx_slot(reinterpret_cast<void*>(cs));
            in_flight_guard.acquired = (dctx != 0);
            arena.upload_ctx(dctx, host_ctx, reinterpret_cast<void*>(cs));
            const uint64_t cur_sym_epoch = g_sym_override_epoch.load(std::memory_order_acquire);
            const bool can_elide_sym_write =
                (stream_handle == 0) &&
                (sym_dptr == handle->ctx_sym_dptr) &&
                (handle->last_primary_sym_dctx == dctx) &&
                (handle->last_primary_sym_epoch == cur_sym_epoch);
            if (!can_elide_sym_write) {
                write_dev_u64_async(sym_dptr, dctx, stream_handle);
                if (sym_dptr == handle->ctx_sym_dptr) {
                    if (stream_handle == 0) {
                        handle->last_primary_sym_dctx = dctx;
                        handle->last_primary_sym_epoch = cur_sym_epoch;
                    } else {
                        handle->last_primary_sym_dctx = 0;
                    }
                }
            }
        }

        if (stream_handle == 0 && handle->compiled_obj && !handle->compiled_obj.is_none() &&
            target_fn != handle->last_bound_fn) {
            PyObject* fn_py = PyLong_FromUnsignedLongLong(target_fn);
            if (fn_py) {
                PyObject_SetAttr(handle->compiled_obj.ptr(), g_intern_function, fn_py);
                Py_DECREF(fn_py);
                PyErr_Clear();
            }
            handle->last_bound_fn = target_fn;
        }

        if (record_timing) {
            if (!ev0_) cuEventCreate(&ev0_, CU_EVENT_DEFAULT);
            if (!ev1_) cuEventCreate(&ev1_, CU_EVENT_DEFAULT);
            cuEventRecord(ev0_, cs);
        }

        CUresult lrc = cuLaunchKernel(
            reinterpret_cast<CUfunction>(target_fn),
            g0, g1, g2,
            handle->block_x, 1u, 1u,
            handle->smem_bytes,
            cs,
            kp,
            nullptr);

        if (record_timing) {
            cuEventRecord(ev1_, cs);
        }

        if (lrc != CUDA_SUCCESS) {
            const char* ename = nullptr;
            cuGetErrorName(lrc, &ename);
            throw std::runtime_error(std::string("cuLaunchKernel failed in TritonGuardRuntime: ") +
                                     (ename ? ename : "ERR"));
        }
        clone_pin.mark_launched();
        clone_pin.release();

        // Single-roundtrip pipelined pinned async 64B DtoH + single cuStreamSynchronize!
        // When fast_entry_uses_ctx() == false and all host preconditions passed, skip DtoH DMA entirely
        // and only synchronize the stream to verify CUDA context survival.
        auto t_aud0 = std::chrono::steady_clock::now();
        KernelGuardCtx out_ctx;
        CUresult sync_r = CUDA_SUCCESS;
        if (skip_ctx_io) {
            sync_r = cuStreamSynchronize(cs);
        } else {
            std::memset(&out_ctx, 0, 64);
            if (!pinned_hdr_) {
                pinned_hdr_ = static_cast<KernelGuardCtx*>(
                    shared_driver_port()->host_alloc_pinned(sizeof(KernelGuardCtx)));
            }
            if (pinned_hdr_) {
                sync_r = cuMemcpyDtoHAsync(pinned_hdr_, static_cast<CUdeviceptr>(dctx), 64, cs);
                if (sync_r == CUDA_SUCCESS) {
                    sync_r = cuStreamSynchronize(cs);
                }
                if (sync_r == CUDA_SUCCESS) {
                    std::memcpy(&out_ctx, pinned_hdr_, 64);
                }
            } else {
                if (cs != nullptr) {
                    sync_r = cuStreamSynchronize(cs);
                }
                if (sync_r == CUDA_SUCCESS) {
                    sync_r = cuMemcpyDtoH(&out_ctx, static_cast<CUdeviceptr>(dctx), 64);
                }
            }
        }
        double audit_us = std::chrono::duration<double, std::micro>(
                              std::chrono::steady_clock::now() - t_aud0).count();
        if (!skip_ctx_io) {
            if (sync_r == CUDA_SUCCESS) {
                out_ctx.fault_bitmap = effective_fault_bitmap(out_ctx);
                if (out_ctx.fault_bitmap != 0u && out_ctx.fault_count == 0u) out_ctx.fault_count = 1u;
                const bool had_fault =
                    (out_ctx.fault_bitmap != 0u || out_ctx.abort_flag != 0u || out_ctx.fault_count != 0u);
                const bool hdr_mod = had_fault || (out_ctx.grid_start_gtimer != 0ULL) ||
                                     (out_ctx.first_fault_addr != 0ULL) || (out_ctx.first_fault_pc_id != 0u);
                arena.mark_ctx_slot_audited(dctx, had_fault, hdr_mod);
            }
            if (in_flight_guard.acquired) {
                arena.release_ctx_slot_in_flight(1);
                in_flight_guard.acquired = false;
            }
        }

        const bool alive = (sync_r == CUDA_SUCCESS);
        double kernel_ms = -1.0;
        if (alive) {
            if (record_timing && ev0_ && ev1_) {
                float ms = 0.0f;
                if (cuEventElapsedTime(&ms, ev0_, ev1_) == CUDA_SUCCESS) {
                    kernel_ms = static_cast<double>(ms);
                }
            } else {
                kernel_ms = 0.0;
            }
        }

        FaultReport rep;
        if (skip_ctx_io) {
            rep.context_alive = alive;
            rep.audit_us = audit_us;
        } else {
            rep = decode_fault_report(out_ctx, alive, audit_us);
            if (!rep.is_clean() && rep.first_fault_addr != 0) {
                rep.fault_detail = describe_fault_address(
                    arena.cached_snapshot_regions(), rep.first_fault_addr, rep.fault_bitmap, param_ptrs_);
            }
        }
        return {std::move(rep), kernel_ms, true};
    }

    // Unified C++ Naked Triton Launcher (apples-to-apples E2E baseline for Eval-2:
    // identical C++ handle lookup + arg packing + cuLaunchKernel + sync, zero SACE/SFI/audit).
    std::pair<double, bool> launch_naked_direct(
        const std::shared_ptr<CompiledTritonHandle>& handle,
        uint32_t g0,
        uint32_t g1,
        uint32_t g2,
        py::tuple args_tup,
        bool record_timing,
        bool sync_after = true,
        uint64_t stream_handle = 0) {

        if (!handle || !handle->extractable || handle->fast_fn == 0) {
            return {0.0, false};
        }
        if (!handle->extract_args_from_tuple(args_tup.ptr(), 0, raw_bits_, param_ptrs_)) {
            return {0.0, false};
        }
        if (g0 == 0 || g1 == 0 || g2 == 0) {
            return {0.0, true};
        }

        const size_t n_params = raw_bits_.size();
        uint64_t s64_stack[64];
        uint32_t s32_stack[64];
        void* kp_stack[64];
        std::vector<uint64_t> s64_heap;
        std::vector<uint32_t> s32_heap;
        std::vector<void*> kp_heap;
        uint64_t* s64 = s64_stack;
        uint32_t* s32 = s32_stack;
        void** kp = kp_stack;
        if (n_params > 64) {
            s64_heap.resize(n_params);
            s32_heap.resize(n_params);
            kp_heap.resize(n_params);
            s64 = s64_heap.data();
            s32 = s32_heap.data();
            kp = kp_heap.data();
        }
        for (size_t i = 0; i < n_params; ++i) {
            bool is_64 = true;
            if (i < handle->arg_slots.size()) {
                const auto& sl = handle->arg_slots[i];
                is_64 = (sl.byte_size >= 8u || sl.is_ptr);
            }
            if (is_64) {
                s64[i] = raw_bits_[i];
                kp[i] = &s64[i];
            } else {
                s32[i] = static_cast<uint32_t>(raw_bits_[i]);
                kp[i] = &s32[i];
            }
        }

        CUstream cs = reinterpret_cast<CUstream>(stream_handle);
        if (record_timing) {
            if (!ev0_) cuEventCreate(&ev0_, CU_EVENT_DEFAULT);
            if (!ev1_) cuEventCreate(&ev1_, CU_EVENT_DEFAULT);
            cuEventRecord(ev0_, cs);
        }

        CUresult lrc = cuLaunchKernel(
            reinterpret_cast<CUfunction>(handle->fast_fn),
            g0, g1, g2,
            handle->block_x, 1u, 1u,
            handle->smem_bytes,
            cs,
            kp,
            nullptr);

        if (record_timing) {
            cuEventRecord(ev1_, cs);
        }
        if (lrc != CUDA_SUCCESS) {
            const char* ename = nullptr;
            cuGetErrorName(lrc, &ename);
            throw std::runtime_error(std::string("cuLaunchKernel failed in launch_naked_direct: ") +
                                     (ename ? ename : "ERR"));
        }

        double kernel_ms = 0.0;
        if (sync_after || record_timing) {
            CUresult sync_r = (cs != nullptr) ? cuStreamSynchronize(cs) : cuCtxSynchronize();
            if (sync_r != CUDA_SUCCESS) {
                return {-1.0, true};
            }
            if (record_timing && ev0_ && ev1_) {
                float ms = 0.0f;
                if (cuEventElapsedTime(&ms, ev0_, ev1_) == CUDA_SUCCESS) {
                    kernel_ms = static_cast<double>(ms);
                }
            }
        }
        return {kernel_ms, true};
    }

    // Async guarded launch (no per-layer cuStreamSynchronize!): pairs with audit_epoch_batch()
    // for Eval-4 multi-layer Async Epoch Batch Auditing (1 sync+audit per decode token across all layers).
    std::pair<uint64_t, bool> launch_async_guarded(
        const std::shared_ptr<CompiledTritonHandle>& handle,
        VmmArena& arena,
        uint32_t g0,
        uint32_t g1,
        uint32_t g2,
        py::tuple args_tup,
        uint64_t cycle_budget,
        uint64_t stream_handle = 0) {

        if (!handle || !handle->can_direct_cu_launch || !handle->plan ||
            handle->ctx_sym_dptr == 0 || handle->fast_fn == 0) {
            return {0ULL, false};
        }
        if (!handle->extract_args_from_tuple(args_tup.ptr(), 0, raw_bits_, param_ptrs_)) {
            return {0ULL, false};
        }
        if (g0 == 0 || g1 == 0 || g2 == 0) {
            return {0ULL, true};
        }

        const size_t n_params = raw_bits_.size();
        const auto& pdescs = handle->plan->params();
        if (n_params != pdescs.size()) {
            return {0ULL, false};
        }

        uint64_t s64_stack[64];
        uint32_t s32_stack[64];
        void* kp_stack[64];
        std::vector<uint64_t> s64_heap;
        std::vector<uint32_t> s32_heap;
        std::vector<void*> kp_heap;
        uint64_t* s64 = s64_stack;
        uint32_t* s32 = s32_stack;
        void** kp = kp_stack;
        if (n_params > 64) {
            s64_heap.resize(n_params);
            s32_heap.resize(n_params);
            kp_heap.resize(n_params);
            s64 = s64_heap.data();
            s32 = s32_heap.data();
            kp = kp_heap.data();
        }
        for (size_t i = 0; i < n_params; ++i) {
            if (pdescs[i].byte_size >= 8u || pdescs[i].is_pointer) {
                s64[i] = raw_bits_[i];
                kp[i] = &s64[i];
            } else {
                s32[i] = static_cast<uint32_t>(raw_bits_[i]);
                kp[i] = &s32[i];
            }
        }

        if (!is_stream_capturing(stream_handle)) {
            arena.unmap_drained_ro_rw_aliases();
        }
        auto reg_cache = arena.cached_sorted_regions_ptr();
        LaunchDims dims{g0, g1, g2, handle->block_x, 1u, 1u, handle->smem_bytes};
        LaunchPolicy pol{cycle_budget, KG_DEFAULT_STRIDE_MASK};
        KernelGuardCtx host_ctx;
        bool precond_ok = true;
        bool used_checked = false;
        bool used_wd = false;
        handle->plan->prepare_launch_fast(
            reg_cache->table, reg_cache->ref_base, reg_cache->ref_end,
            raw_bits_, dims, pol, host_ctx, precond_ok, used_checked,
            &used_wd, /*skip_ctx_if_fast_unused=*/true);

        CUstream cs = reinterpret_cast<CUstream>(stream_handle);
        uint64_t sym_dptr = handle->ctx_sym_dptr;
        uint64_t fast_fn_h = handle->fast_fn;
        uint64_t checked_fn_h = handle->checked_fn;
        uint64_t wd_fn_h = handle->wd_fn;
        CompiledTritonHandle::StreamCloneLaunchPin clone_pin;
        if (stream_handle != 0 || !handle->primary_is_stream0.load(std::memory_order_acquire)) {
            handle->resolve_stream_module(stream_handle, handle->fast_fn, set_hook_allow_verified_cubin,
                                          sym_dptr, fast_fn_h, checked_fn_h, wd_fn_h, clone_pin);
        }
        uint64_t target_fn = handle->select_target_entry(
            used_wd, used_checked, stream_handle, fast_fn_h, wd_fn_h, checked_fn_h,
            set_hook_allow_verified_cubin, sym_dptr);
        const int tier = used_wd ? 1 : (used_checked ? 2 : 0);
        record_rt_dispatch_tier(tier, !precond_ok);

        const bool skip_ctx_io =
            (!handle->plan->fast_entry_uses_ctx() && precond_ok && !used_checked && !used_wd);
        uint64_t dctx = 0;
        if (!skip_ctx_io) {
            dctx = arena.acquire_device_ctx_slot(reinterpret_cast<void*>(cs));
            arena.upload_ctx(dctx, host_ctx, reinterpret_cast<void*>(cs));
            write_dev_u64_async(sym_dptr, dctx, stream_handle);
            if (sym_dptr == handle->ctx_sym_dptr) {
                handle->last_primary_sym_dctx = 0;
            }
        }

        CUresult lrc = cuLaunchKernel(
            reinterpret_cast<CUfunction>(target_fn),
            g0, g1, g2,
            handle->block_x, 1u, 1u,
            handle->smem_bytes,
            cs,
            kp,
            nullptr);
        if (lrc != CUDA_SUCCESS) {
            if (dctx != 0) {
                arena.release_ctx_slot_in_flight(1);
            }
            const char* ename = nullptr;
            cuGetErrorName(lrc, &ename);
            throw std::runtime_error(std::string("cuLaunchKernel failed in launch_async_guarded: ") +
                                     (ename ? ename : "ERR"));
        }
        clone_pin.mark_launched();
        clone_pin.release();
        return {dctx, true};
    }

    // Single end-of-epoch stream sync + coalesced bulk pinned async DtoH across N enqueued layers!
    FaultReport audit_epoch_batch(VmmArena& arena,
                                  const std::vector<uint64_t>& dctx_slots,
                                  uint64_t stream_handle = 0) {
        auto t0 = std::chrono::steady_clock::now();
        CUstream cs = reinterpret_cast<CUstream>(stream_handle);
        KernelGuardCtx agg{};
        CUresult sync_r = CUDA_SUCCESS;

        // Build contiguous coalesced DMA spans (max 256 KiB per span) so 64 layers = 1 bulk DtoHAsync!
        struct SlotLoc {
            uint64_t dctx;
            size_t orig_idx;
        };
        std::vector<SlotLoc> active;
        active.reserve(dctx_slots.size());
        for (size_t i = 0; i < dctx_slots.size(); ++i) {
            if (dctx_slots[i] != 0) {
                active.push_back({dctx_slots[i], i});
            }
        }

        if (active.empty()) {
            sync_r = (cs != nullptr) ? cuStreamSynchronize(cs) : cuCtxSynchronize();
        } else {
            std::sort(active.begin(), active.end(),
                      [](const SlotLoc& a, const SlotLoc& b) { return a.dctx < b.dctx; });

            struct DmaSpan {
                uint64_t dev_start;
                size_t bytes;
                size_t host_off;
            };
            static constexpr size_t MAX_COALESCE_SPAN = 256ULL * 1024ULL;
            std::vector<DmaSpan> spans;
            std::vector<size_t> orig_to_host_off(dctx_slots.size(), 0);
            size_t total_host_bytes = 0;

            size_t idx = 0;
            while (idx < active.size()) {
                uint64_t span_lo = active[idx].dctx;
                uint64_t span_hi = span_lo + 64ULL;
                size_t span_host_off = total_host_bytes;
                orig_to_host_off[active[idx].orig_idx] = span_host_off;
                ++idx;
                while (idx < active.size()) {
                    uint64_t nxt = active[idx].dctx;
                    uint64_t cand_hi = std::max<uint64_t>(span_hi, nxt + static_cast<uint64_t>(64));
                    if (cand_hi - span_lo <= MAX_COALESCE_SPAN) {
                        orig_to_host_off[active[idx].orig_idx] =
                            span_host_off + static_cast<size_t>(nxt - span_lo);
                        span_hi = cand_hi;
                        ++idx;
                    } else {
                        break;
                    }
                }
                size_t sbytes = static_cast<size_t>(span_hi - span_lo);
                spans.push_back({span_lo, sbytes, span_host_off});
                total_host_bytes += (sbytes + 63ULL) & ~63ULL;
            }

            if (total_host_bytes > pinned_batch_bytes_) {
                if (pinned_batch_buf_) {
                    shared_driver_port()->host_free_pinned(pinned_batch_buf_);
                    pinned_batch_buf_ = nullptr;
                    pinned_batch_bytes_ = 0;
                }
                size_t alloc_b = std::max<size_t>(total_host_bytes, 128ULL * 1024ULL);
                pinned_batch_buf_ = static_cast<uint8_t*>(
                    shared_driver_port()->host_alloc_pinned(alloc_b));
                if (pinned_batch_buf_) {
                    pinned_batch_bytes_ = alloc_b;
                }
            }

            if (pinned_batch_buf_) {
                for (const auto& sp : spans) {
                    sync_r = cuMemcpyDtoHAsync(
                        pinned_batch_buf_ + sp.host_off,
                        static_cast<CUdeviceptr>(sp.dev_start),
                        sp.bytes,
                        cs);
                    if (sync_r != CUDA_SUCCESS) break;
                }
                if (sync_r == CUDA_SUCCESS) {
                    sync_r = cuStreamSynchronize(cs);
                }
                if (sync_r == CUDA_SUCCESS) {
                    for (size_t i = 0; i < dctx_slots.size(); ++i) {
                        uint64_t dctx = dctx_slots[i];
                        if (dctx == 0) continue;
                        KernelGuardCtx hdr{};
                        std::memcpy(&hdr, pinned_batch_buf_ + orig_to_host_off[i], 64);
                        hdr.fault_bitmap = effective_fault_bitmap(hdr);
                        if (hdr.fault_bitmap != 0u && hdr.fault_count == 0u) hdr.fault_count = 1u;
                        const bool had_fault =
                            (hdr.fault_bitmap != 0u || hdr.abort_flag != 0u || hdr.fault_count != 0u);
                        const bool hdr_mod = had_fault || (hdr.grid_start_gtimer != 0ULL) ||
                                             (hdr.first_fault_addr != 0ULL) || (hdr.first_fault_pc_id != 0u);
                        arena.mark_ctx_slot_audited(dctx, had_fault, hdr_mod);
                        if (hdr.fault_bitmap != 0) {
                            if (agg.fault_bitmap == 0) {
                                agg.first_fault_addr = hdr.first_fault_addr;
                                agg.first_fault_pc_id = hdr.first_fault_pc_id;
                            }
                            agg.fault_bitmap |= hdr.fault_bitmap;
                            agg.fault_count += hdr.fault_count;
                            agg.abort_flag |= hdr.abort_flag;
                        }
                    }
                }
            } else {
                sync_r = (cs != nullptr) ? cuStreamSynchronize(cs) : cuCtxSynchronize();
                if (sync_r == CUDA_SUCCESS) {
                    for (uint64_t dctx : dctx_slots) {
                        if (dctx == 0) continue;
                        KernelGuardCtx hdr{};
                        CUresult rr = cuMemcpyDtoH(&hdr, static_cast<CUdeviceptr>(dctx), 64);
                        if (rr != CUDA_SUCCESS) {
                            sync_r = rr;
                            break;
                        }
                        hdr.fault_bitmap = effective_fault_bitmap(hdr);
                        if (hdr.fault_bitmap != 0u && hdr.fault_count == 0u) hdr.fault_count = 1u;
                        const bool had_fault =
                            (hdr.fault_bitmap != 0u || hdr.abort_flag != 0u || hdr.fault_count != 0u);
                        const bool hdr_mod = had_fault || (hdr.grid_start_gtimer != 0ULL) ||
                                             (hdr.first_fault_addr != 0ULL) || (hdr.first_fault_pc_id != 0u);
                        arena.mark_ctx_slot_audited(dctx, had_fault, hdr_mod);
                        if (hdr.fault_bitmap != 0) {
                            if (agg.fault_bitmap == 0) {
                                agg.first_fault_addr = hdr.first_fault_addr;
                                agg.first_fault_pc_id = hdr.first_fault_pc_id;
                            }
                            agg.fault_bitmap |= hdr.fault_bitmap;
                            agg.fault_count += hdr.fault_count;
                            agg.abort_flag |= hdr.abort_flag;
                        }
                    }
                }
            }
        }
        if (!active.empty()) {
            arena.release_ctx_slot_in_flight(active.size());
        }
        double audit_us = std::chrono::duration<double, std::micro>(
                              std::chrono::steady_clock::now() - t0).count();
        FaultReport rep = decode_fault_report(agg, sync_r == CUDA_SUCCESS, audit_us);
        if (!rep.is_clean() && rep.first_fault_addr != 0) {
            rep.fault_detail = describe_fault_address(
                arena.cached_snapshot_regions(), rep.first_fault_addr, rep.fault_bitmap, {});
        }
        return rep;
    }

private:
    void record_rt_dispatch_tier(int tier, bool precond_miss) {
        if (precond_miss) rt_precond_miss_.fetch_add(1, std::memory_order_relaxed);
        if (tier == 1) rt_dispatch_watchdog_.fetch_add(1, std::memory_order_relaxed);
        else if (tier == 2) rt_dispatch_checked_.fetch_add(1, std::memory_order_relaxed);
        else rt_dispatch_fast_.fetch_add(1, std::memory_order_relaxed);
        record_cpp_dispatch_tier(tier, precond_miss);
    }

    using LruNode = std::pair<std::string, std::shared_ptr<CompiledTritonHandle>>;
    size_t max_cache_entries_ = 2048;
    std::list<LruNode> lru_list_;
    std::unordered_map<std::string, std::list<LruNode>::iterator> lru_map_;
    std::string key_scratch_;
    std::vector<uint64_t> raw_bits_;
    std::vector<uint64_t> param_ptrs_;
    CUevent ev0_ = nullptr;
    CUevent ev1_ = nullptr;
    KernelGuardCtx* pinned_hdr_ = nullptr;
    uint8_t* pinned_batch_buf_ = nullptr;
    size_t pinned_batch_bytes_ = 0;
    std::atomic<uint64_t> rt_dispatch_fast_{0};
    std::atomic<uint64_t> rt_dispatch_watchdog_{0};
    std::atomic<uint64_t> rt_dispatch_checked_{0};
    std::atomic<uint64_t> rt_precond_miss_{0};
};

// High-speed C++ CUDA Sandbox Launcher (symmetric fast path for BOTH Naked and Guarded CUDA launches:
// direct PyObject* arg extraction, cached CUfunction, reusable CUevents, zero-copy cached sorted regions,
// pinned async HtoD + pipelined pinned async 64B DtoH + single cuStreamSynchronize!)
class CudaSandboxLauncher {
public:
    CudaSandboxLauncher() = default;
    ~CudaSandboxLauncher() {
        if (ev0_) cuEventDestroy(ev0_);
        if (ev1_) cuEventDestroy(ev1_);
        if (pinned_hdr_) {
            shared_driver_port()->host_free_pinned(pinned_hdr_);
            pinned_hdr_ = nullptr;
        }
    }

    std::pair<double, bool> launch_naked(
        const std::shared_ptr<DriverModule>& mod,
        const std::string& entry_name,
        std::tuple<uint32_t, uint32_t, uint32_t> grid,
        std::tuple<uint32_t, uint32_t, uint32_t> block,
        uint32_t shared_mem_bytes,
        py::object args_seq,
        uint64_t stream_handle = 0,
        bool record_timing = true) {

        if (!mod) throw std::runtime_error("CudaSandboxLauncher::launch_naked: null module");
        extract_cuda_args(args_seq.ptr(), raw_bits_, is_64_, param_ptrs_);
        const size_t n = raw_bits_.size();

        uint64_t s64_stack[64];
        uint32_t s32_stack[64];
        void* kp_stack[64];
        std::vector<uint64_t> s64_heap;
        std::vector<uint32_t> s32_heap;
        std::vector<void*> kp_heap;
        uint64_t* s64 = s64_stack;
        uint32_t* s32 = s32_stack;
        void** kp = kp_stack;
        if (n > 64) {
            s64_heap.resize(n);
            s32_heap.resize(n);
            kp_heap.resize(n);
            s64 = s64_heap.data();
            s32 = s32_heap.data();
            kp = kp_heap.data();
        }
        for (size_t i = 0; i < n; ++i) {
            if (is_64_[i]) {
                s64[i] = raw_bits_[i];
                kp[i] = &s64[i];
            } else {
                s32[i] = static_cast<uint32_t>(raw_bits_[i]);
                kp[i] = &s32[i];
            }
        }

        uint64_t fn_h = mod->get_cached_function(entry_name);
        if (shared_mem_bytes >= 40960u) {
            optin_dynamic_smem_if_needed(fn_h, shared_mem_bytes);
        }
        CUstream cs = reinterpret_cast<CUstream>(static_cast<uintptr_t>(stream_handle));
        if (record_timing) {
            if (!ev0_) cuEventCreate(&ev0_, CU_EVENT_DEFAULT);
            if (!ev1_) cuEventCreate(&ev1_, CU_EVENT_DEFAULT);
            cuEventRecord(ev0_, cs);
        }

        CUresult lrc = cuLaunchKernel(
            reinterpret_cast<CUfunction>(fn_h),
            std::get<0>(grid), std::get<1>(grid), std::get<2>(grid),
            std::get<0>(block), std::get<1>(block), std::get<2>(block),
            shared_mem_bytes,
            cs,
            n == 0 ? nullptr : kp,
            nullptr);

        if (record_timing) {
            cuEventRecord(ev1_, cs);
        }
        if (lrc != CUDA_SUCCESS) {
            const char* ename = nullptr;
            cuGetErrorName(lrc, &ename);
            throw std::runtime_error(std::string("cuLaunchKernel failed: ") + (ename ? ename : "ERR"));
        }

        CUresult sync_r = cuStreamSynchronize(cs);
        const bool alive = (sync_r == CUDA_SUCCESS);
        double kernel_ms = -1.0;
        if (alive) {
            if (record_timing && ev0_ && ev1_) {
                float ms = 0.0f;
                if (cuEventElapsedTime(&ms, ev0_, ev1_) == CUDA_SUCCESS) {
                    kernel_ms = static_cast<double>(ms);
                }
            } else {
                kernel_ms = 0.0;
            }
        }
        return {kernel_ms, alive};
    }

    std::pair<FaultReport, double> launch_guarded(
        const std::shared_ptr<DriverModule>& mod,
        const std::string& entry_name,
        const RewrittenEntryPlan* plan,
        bool extra_param_abi,
        VmmArena& arena,
        std::tuple<uint32_t, uint32_t, uint32_t> grid,
        std::tuple<uint32_t, uint32_t, uint32_t> block,
        uint32_t shared_mem_bytes,
        py::object args_seq,
        uint64_t cycle_budget,
        uint32_t stride_mask,
        bool lock_ref,
        uint64_t stream_handle = 0,
        bool record_timing = true) {

        if (!mod) throw std::runtime_error("CudaSandboxLauncher::launch_guarded: null module");
        extract_cuda_args(args_seq.ptr(), raw_bits_, is_64_, param_ptrs_);
        const size_t n = raw_bits_.size();

        if (lock_ref) {
            arena.lock_ref_regions_for_launch();
        } else if (!is_stream_capturing(stream_handle)) {
            arena.unmap_drained_ro_rw_aliases();
        }
        struct RefUnlocker {
            VmmArena& a;
            bool active;
            ~RefUnlocker() {
                if (active) {
                    try { a.unlock_ref_regions_after_launch(); } catch (...) {}
                }
            }
        } ref_guard{arena, lock_ref};

        auto reg_cache = arena.cached_sorted_regions_ptr();
        LaunchDims dims{
            std::get<0>(grid), std::get<1>(grid), std::get<2>(grid),
            std::get<0>(block), std::get<1>(block), std::get<2>(block),
            shared_mem_bytes,
        };
        LaunchPolicy pol{cycle_budget, stride_mask};
        KernelGuardCtx host_ctx;
        bool precond_ok = true;
        bool used_checked = false;
        bool used_wd = false;
        if (plan != nullptr) {
            plan->prepare_launch_fast(
                reg_cache->table, reg_cache->ref_base, reg_cache->ref_end,
                raw_bits_, dims, pol, host_ctx, precond_ok, used_checked,
                &used_wd, /*skip_ctx_if_fast_unused=*/true);
        } else {
            assemble_guard_ctx_from_sorted(
                host_ctx, reg_cache->table, reg_cache->ref_base, reg_cache->ref_end,
                pol, shared_mem_bytes,
                param_ptrs_.empty() ? nullptr : param_ptrs_.data(), param_ptrs_.size());
        }

        const bool dispatched_wd = (used_wd && plan != nullptr && plan->has_watchdog_clone());
        const bool dispatched_chk = (!dispatched_wd && used_checked && plan != nullptr && plan->has_checked_clone());
        record_cpp_dispatch_tier(dispatched_wd ? 1 : (dispatched_chk ? 2 : 0), !precond_ok);
        const std::string& target_name =
            dispatched_wd
                ? plan->watchdog_entry_name()
                : (dispatched_chk ? plan->checked_entry_name() : entry_name);
        uint64_t fn_h = mod->get_cached_function(target_name);
        if (shared_mem_bytes >= 40960u) {
            optin_dynamic_smem_if_needed(fn_h, shared_mem_bytes);
        }

        CUstream cs = reinterpret_cast<CUstream>(static_cast<uintptr_t>(stream_handle));
        const bool skip_ctx_io =
            (plan != nullptr && !plan->fast_entry_uses_ctx() && precond_ok && !used_checked && !used_wd);
        uint64_t dctx = 0;
        struct CtxInFlightGuard {
            VmmArena& a;
            bool acquired = false;
            ~CtxInFlightGuard() {
                if (acquired) {
                    try { a.release_ctx_slot_in_flight(1); } catch (...) {}
                }
            }
        } in_flight_guard{arena, false};
        if (!skip_ctx_io) {
            dctx = arena.acquire_device_ctx_slot(reinterpret_cast<void*>(cs));
            in_flight_guard.acquired = (dctx != 0);
            arena.upload_ctx(dctx, host_ctx, reinterpret_cast<void*>(cs));
        }

        const size_t total_n = n + (extra_param_abi ? 1u : 0u);
        uint64_t s64_stack[65];
        uint32_t s32_stack[65];
        void* kp_stack[65];
        std::vector<uint64_t> s64_heap;
        std::vector<uint32_t> s32_heap;
        std::vector<void*> kp_heap;
        uint64_t* s64 = s64_stack;
        uint32_t* s32 = s32_stack;
        void** kp = kp_stack;
        if (total_n > 65) {
            s64_heap.resize(total_n);
            s32_heap.resize(total_n);
            kp_heap.resize(total_n);
            s64 = s64_heap.data();
            s32 = s32_heap.data();
            kp = kp_heap.data();
        }
        for (size_t i = 0; i < n; ++i) {
            if (is_64_[i]) {
                s64[i] = raw_bits_[i];
                kp[i] = &s64[i];
            } else {
                s32[i] = static_cast<uint32_t>(raw_bits_[i]);
                kp[i] = &s32[i];
            }
        }
        if (extra_param_abi) {
            s64[n] = dctx;
            kp[n] = &s64[n];
        } else if (!skip_ctx_io) {
            uint64_t sym_dptr = mod->get_cached_global("__kg_ctx_global");
            const uint64_t cur_sym_epoch = g_sym_override_epoch.load(std::memory_order_acquire);
            if (!(stream_handle == 0 && mod->last_ctx_sym_dctx_ == dctx && mod->last_ctx_sym_epoch_ == cur_sym_epoch)) {
                write_dev_u64_async(sym_dptr, dctx, stream_handle);
                if (stream_handle == 0) {
                    mod->last_ctx_sym_dctx_ = dctx;
                    mod->last_ctx_sym_epoch_ = cur_sym_epoch;
                } else {
                    mod->last_ctx_sym_dctx_ = 0;
                }
            }
        }

        if (record_timing) {
            if (!ev0_) cuEventCreate(&ev0_, CU_EVENT_DEFAULT);
            if (!ev1_) cuEventCreate(&ev1_, CU_EVENT_DEFAULT);
            cuEventRecord(ev0_, cs);
        }

        CUresult lrc = cuLaunchKernel(
            reinterpret_cast<CUfunction>(fn_h),
            dims.grid_x, dims.grid_y, dims.grid_z,
            dims.block_x, dims.block_y, dims.block_z,
            shared_mem_bytes,
            cs,
            total_n == 0 ? nullptr : kp,
            nullptr);

        if (record_timing) {
            cuEventRecord(ev1_, cs);
        }
        if (lrc != CUDA_SUCCESS) {
            const char* ename = nullptr;
            cuGetErrorName(lrc, &ename);
            throw std::runtime_error(std::string("cuLaunchKernel failed: ") + (ename ? ename : "ERR"));
        }

        auto t_aud0 = std::chrono::steady_clock::now();
        KernelGuardCtx out_ctx;
        CUresult sync_r = CUDA_SUCCESS;
        if (skip_ctx_io) {
            sync_r = cuStreamSynchronize(cs);
        } else {
            std::memset(&out_ctx, 0, 64);
            if (!pinned_hdr_) {
                pinned_hdr_ = static_cast<KernelGuardCtx*>(
                    shared_driver_port()->host_alloc_pinned(sizeof(KernelGuardCtx)));
            }
            if (pinned_hdr_) {
                sync_r = cuMemcpyDtoHAsync(pinned_hdr_, static_cast<CUdeviceptr>(dctx), 64, cs);
                if (sync_r == CUDA_SUCCESS) {
                    sync_r = cuStreamSynchronize(cs);
                }
                if (sync_r == CUDA_SUCCESS) {
                    std::memcpy(&out_ctx, pinned_hdr_, 64);
                }
            } else {
                sync_r = cuStreamSynchronize(cs);
                if (sync_r == CUDA_SUCCESS) {
                    sync_r = cuMemcpyDtoH(&out_ctx, static_cast<CUdeviceptr>(dctx), 64);
                }
            }
        }
        double audit_us = std::chrono::duration<double, std::micro>(
                              std::chrono::steady_clock::now() - t_aud0).count();

        if (!skip_ctx_io) {
            if (sync_r == CUDA_SUCCESS) {
                out_ctx.fault_bitmap = effective_fault_bitmap(out_ctx);
                if (out_ctx.fault_bitmap != 0u && out_ctx.fault_count == 0u) out_ctx.fault_count = 1u;
                const bool had_fault =
                    (out_ctx.fault_bitmap != 0u || out_ctx.abort_flag != 0u || out_ctx.fault_count != 0u);
                const bool hdr_mod = had_fault || (out_ctx.grid_start_gtimer != 0ULL) ||
                                     (out_ctx.first_fault_addr != 0ULL) || (out_ctx.first_fault_pc_id != 0u);
                arena.mark_ctx_slot_audited(dctx, had_fault, hdr_mod);
            }
            if (in_flight_guard.acquired) {
                arena.release_ctx_slot_in_flight(1);
                in_flight_guard.acquired = false;
            }
        }

        const bool alive = (sync_r == CUDA_SUCCESS);
        double kernel_ms = -1.0;
        if (alive) {
            if (record_timing && ev0_ && ev1_) {
                float ms = 0.0f;
                if (cuEventElapsedTime(&ms, ev0_, ev1_) == CUDA_SUCCESS) {
                    kernel_ms = static_cast<double>(ms);
                }
            } else {
                kernel_ms = 0.0;
            }
        }

        FaultReport rep;
        if (skip_ctx_io) {
            rep.context_alive = alive;
            rep.audit_us = audit_us;
        } else {
            rep = decode_fault_report(out_ctx, alive, audit_us);
            if (!rep.is_clean() && rep.first_fault_addr != 0) {
                rep.fault_detail = describe_fault_address(
                    arena.cached_snapshot_regions(), rep.first_fault_addr, rep.fault_bitmap, param_ptrs_);
            }
        }
        return {std::move(rep), kernel_ms};
    }

    uint64_t launch_async_guarded(
        const std::shared_ptr<DriverModule>& mod,
        const std::string& entry_name,
        const RewrittenEntryPlan* plan,
        bool extra_param_abi,
        VmmArena& arena,
        std::tuple<uint32_t, uint32_t, uint32_t> grid,
        std::tuple<uint32_t, uint32_t, uint32_t> block,
        uint32_t shared_mem_bytes,
        py::object args_seq,
        uint64_t cycle_budget,
        uint32_t stride_mask,
        uint64_t stream_handle = 0) {

        if (!mod) throw std::runtime_error("CudaSandboxLauncher::launch_async_guarded: null module");
        extract_cuda_args(args_seq.ptr(), raw_bits_, is_64_, param_ptrs_);
        const size_t n = raw_bits_.size();
        if (!is_stream_capturing(stream_handle)) {
            arena.unmap_drained_ro_rw_aliases();
        }

        auto reg_cache = arena.cached_sorted_regions_ptr();
        LaunchDims dims{
            std::get<0>(grid), std::get<1>(grid), std::get<2>(grid),
            std::get<0>(block), std::get<1>(block), std::get<2>(block),
            shared_mem_bytes,
        };
        LaunchPolicy pol{cycle_budget, stride_mask};
        KernelGuardCtx host_ctx;
        bool precond_ok = true;
        bool used_checked = false;
        bool used_wd = false;
        if (plan != nullptr) {
            plan->prepare_launch_fast(
                reg_cache->table, reg_cache->ref_base, reg_cache->ref_end,
                raw_bits_, dims, pol, host_ctx, precond_ok, used_checked,
                &used_wd, /*skip_ctx_if_fast_unused=*/false);
        } else {
            assemble_guard_ctx_from_sorted(
                host_ctx, reg_cache->table, reg_cache->ref_base, reg_cache->ref_end,
                pol, shared_mem_bytes,
                param_ptrs_.empty() ? nullptr : param_ptrs_.data(), param_ptrs_.size());
        }

        const bool dispatched_wd = (used_wd && plan != nullptr && plan->has_watchdog_clone());
        const bool dispatched_chk = (!dispatched_wd && used_checked && plan != nullptr && plan->has_checked_clone());
        record_cpp_dispatch_tier(dispatched_wd ? 1 : (dispatched_chk ? 2 : 0), !precond_ok);
        const std::string& target_name =
            dispatched_wd
                ? plan->watchdog_entry_name()
                : (dispatched_chk ? plan->checked_entry_name() : entry_name);
        uint64_t fn_h = mod->get_cached_function(target_name);
        if (shared_mem_bytes >= 40960u) {
            optin_dynamic_smem_if_needed(fn_h, shared_mem_bytes);
        }

        CUstream cs = reinterpret_cast<CUstream>(static_cast<uintptr_t>(stream_handle));
        uint64_t dctx = arena.acquire_device_ctx_slot(reinterpret_cast<void*>(cs));
        arena.upload_ctx(dctx, host_ctx, reinterpret_cast<void*>(cs));

        const size_t total_n = n + (extra_param_abi ? 1u : 0u);
        uint64_t s64_stack[65];
        uint32_t s32_stack[65];
        void* kp_stack[65];
        std::vector<uint64_t> s64_heap;
        std::vector<uint32_t> s32_heap;
        std::vector<void*> kp_heap;
        uint64_t* s64 = s64_stack;
        uint32_t* s32 = s32_stack;
        void** kp = kp_stack;
        if (total_n > 65) {
            s64_heap.resize(total_n);
            s32_heap.resize(total_n);
            kp_heap.resize(total_n);
            s64 = s64_heap.data();
            s32 = s32_heap.data();
            kp = kp_heap.data();
        }
        for (size_t i = 0; i < n; ++i) {
            if (is_64_[i]) {
                s64[i] = raw_bits_[i];
                kp[i] = &s64[i];
            } else {
                s32[i] = static_cast<uint32_t>(raw_bits_[i]);
                kp[i] = &s32[i];
            }
        }
        if (extra_param_abi) {
            s64[n] = dctx;
            kp[n] = &s64[n];
        } else {
            uint64_t sym_dptr = mod->get_cached_global("__kg_ctx_global");
            write_dev_u64_async(sym_dptr, dctx, stream_handle);
            mod->last_ctx_sym_dctx_ = 0;
        }

        CUresult lrc = cuLaunchKernel(
            reinterpret_cast<CUfunction>(fn_h),
            dims.grid_x, dims.grid_y, dims.grid_z,
            dims.block_x, dims.block_y, dims.block_z,
            shared_mem_bytes,
            cs,
            total_n == 0 ? nullptr : kp,
            nullptr);
        if (lrc != CUDA_SUCCESS) {
            if (dctx != 0) {
                arena.release_ctx_slot_in_flight(1);
            }
            const char* ename = nullptr;
            cuGetErrorName(lrc, &ename);
            throw std::runtime_error(std::string("cuLaunchKernel failed in launch_async_guarded: ") +
                                     (ename ? ename : "ERR"));
        }
        return dctx;
    }

private:
    static void extract_cuda_args(PyObject* args_obj,
                                  std::vector<uint64_t>& raw_bits,
                                  std::vector<uint8_t>& is_64,
                                  std::vector<uint64_t>& param_ptrs) {
        PyObject* seq = PySequence_Fast(args_obj, "args must be a sequence");
        if (!seq) throw py::error_already_set();
        const Py_ssize_t n = PySequence_Fast_GET_SIZE(seq);
        PyObject** items = PySequence_Fast_ITEMS(seq);
        raw_bits.resize(static_cast<size_t>(n));
        is_64.resize(static_cast<size_t>(n));
        param_ptrs.resize(static_cast<size_t>(n));

        for (Py_ssize_t i = 0; i < n; ++i) {
            PyObject* obj = items[i];
            uint64_t bits = 0;
            uint8_t w64 = 0;
            uint64_t ptr_val = 0;

            if (g_vmm_tensor_type && Py_TYPE(obj) == g_vmm_tensor_type) {
                if (!extract_ptr_fast(obj, ptr_val)) {
                    Py_DECREF(seq);
                    throw std::runtime_error("Failed to extract VmmTensor data_ptr");
                }
                bits = ptr_val;
                w64 = 1;
            } else if (PyLong_Check(obj)) {
                bits = static_cast<uint32_t>(PyLong_AsUnsignedLongLongMask(obj));
                w64 = 0;
            } else if (PyFloat_Check(obj)) {
                float fv = static_cast<float>(PyFloat_AS_DOUBLE(obj));
                uint32_t fb = 0;
                std::memcpy(&fb, &fv, sizeof(fb));
                bits = fb;
                w64 = 0;
            } else if (PyTuple_Check(obj) && PyTuple_GET_SIZE(obj) == 2 &&
                       PyUnicode_Check(PyTuple_GET_ITEM(obj, 0))) {
                const char* tag = PyUnicode_AsUTF8(PyTuple_GET_ITEM(obj, 0));
                PyObject* val = PyTuple_GET_ITEM(obj, 1);
                if (!tag) {
                    Py_DECREF(seq);
                    throw py::error_already_set();
                }
                if (std::strcmp(tag, "f32") == 0) {
                    double dv = PyFloat_AsDouble(val);
                    if (dv == -1.0 && PyErr_Occurred()) {
                        Py_DECREF(seq);
                        throw py::error_already_set();
                    }
                    float fv = static_cast<float>(dv);
                    uint32_t fb = 0;
                    std::memcpy(&fb, &fv, sizeof(fb));
                    bits = fb;
                    w64 = 0;
                } else if (std::strcmp(tag, "f64") == 0) {
                    double dv = PyFloat_AsDouble(val);
                    if (dv == -1.0 && PyErr_Occurred()) {
                        Py_DECREF(seq);
                        throw py::error_already_set();
                    }
                    std::memcpy(&bits, &dv, sizeof(bits));
                    w64 = 1;
                } else if (std::strcmp(tag, "ptr") == 0) {
                    bits = PyLong_AsUnsignedLongLongMask(val);
                    if (PyErr_Occurred()) {
                        Py_DECREF(seq);
                        throw py::error_already_set();
                    }
                    ptr_val = bits;
                    w64 = 1;
                } else if (std::strcmp(tag, "u64") == 0 || std::strcmp(tag, "i64") == 0) {
                    bits = PyLong_AsUnsignedLongLongMask(val);
                    if (PyErr_Occurred()) {
                        Py_DECREF(seq);
                        throw py::error_already_set();
                    }
                    w64 = 1;
                } else {
                    bits = static_cast<uint32_t>(PyLong_AsUnsignedLongLongMask(val));
                    if (PyErr_Occurred()) {
                        Py_DECREF(seq);
                        throw py::error_already_set();
                    }
                    w64 = 0;
                }
            } else if (extract_ptr_fast(obj, ptr_val)) {
                bits = ptr_val;
                w64 = 1;
            } else {
                Py_DECREF(seq);
                throw py::type_error("Unsupported kernel arg type in CudaSandboxLauncher");
            }
            raw_bits[static_cast<size_t>(i)] = bits;
            is_64[static_cast<size_t>(i)] = w64;
            param_ptrs[static_cast<size_t>(i)] = ptr_val;
        }
        Py_DECREF(seq);
    }

    std::vector<uint64_t> raw_bits_;
    std::vector<uint8_t> is_64_;
    std::vector<uint64_t> param_ptrs_;
    CUevent ev0_ = nullptr;
    CUevent ev1_ = nullptr;
    KernelGuardCtx* pinned_hdr_ = nullptr;
};

std::shared_ptr<CompiledTritonHandle> build_compiled_triton_handle(
    uint64_t mod_handle,
    uint64_t fast_fn,
    const std::string& entry_name,
    uint32_t block_x,
    uint32_t smem_bytes,
    const RewrittenEntryPlan* plan_ptr,
    size_t sig_len,
    bool extractable,
    const std::vector<std::tuple<size_t, bool, uint8_t, bool>>& slots_in,
    size_t trailing_zero_pads,
    bool can_direct_cu_launch,
    py::bytes cubin_bytes_py,
    bool is_verified_cubin,
    py::object compiled_obj,
    bool compiled_write_only,
    bool compiled_sace) {

    auto h = std::make_shared<CompiledTritonHandle>();
    h->mod_handle = mod_handle;
    h->ctx_sym_dptr = get_module_global_ptr(mod_handle, "__kg_ctx_global");
    h->fast_fn = fast_fn;
    h->last_bound_fn = fast_fn;
    h->entry_name = entry_name;
    optin_dynamic_smem_if_needed(h->fast_fn, smem_bytes);
    if (!entry_name.empty() && mod_handle != 0) {
        h->checked_fn = get_module_function(mod_handle, entry_name + "__kg_checked");
        optin_dynamic_smem_if_needed(h->checked_fn, smem_bytes);
        h->wd_fn = get_module_function(mod_handle, entry_name + "__kg_wd");
        optin_dynamic_smem_if_needed(h->wd_fn, smem_bytes);
    }
    h->block_x = block_x > 0 ? block_x : 128u;
    h->smem_bytes = smem_bytes;
    if (plan_ptr != nullptr) {
        h->plan = std::make_shared<RewrittenEntryPlan>(*plan_ptr);
    }
    h->sig_len = sig_len;
    h->extractable = extractable;
    h->arg_slots.reserve(slots_in.size());
    for (const auto& t : slots_in) {
        h->arg_slots.push_back(TritonArgSlot{
            std::get<0>(t), std::get<1>(t), std::get<2>(t), std::get<3>(t)
        });
    }
    h->trailing_zero_pads = trailing_zero_pads;
    h->can_direct_cu_launch = can_direct_cu_launch && extractable && (h->plan != nullptr);
    h->cubin_bytes = static_cast<std::string>(cubin_bytes_py);
    h->is_verified_cubin = is_verified_cubin;
    h->compiled_write_only = compiled_write_only;
    h->compiled_sace = compiled_sace;
    h->compiled_obj = std::move(compiled_obj);
    return h;
}

} // namespace

PYBIND11_MODULE(_kernelguard_cpp, m) {
    init_interned_py_keys();
    m.doc() = "KernelGuard C++17 PTX Static-Dynamic Rewriter, Pure-CPU LaunchPlanner & CUDA VMM Sandbox Runtime";

    // Constants (Single-Sourced from abi.hpp)
    m.attr("KG_MAX_REGIONS")         = KG_MAX_REGIONS;
    m.attr("KG_MAX_PARAMS")          = KG_MAX_PARAMS;
    m.attr("KG_DEFAULT_STRIDE_MASK") = KG_DEFAULT_STRIDE_MASK;
    m.attr("KG_PERM_NONE")           = KG_PERM_NONE;
    m.attr("KG_PERM_READ")           = KG_PERM_READ;
    m.attr("KG_PERM_WRITE")          = KG_PERM_WRITE;
    m.attr("KG_PERM_RW")             = KG_PERM_RW;

    m.attr("KG_FAULT_NONE")              = KG_FAULT_NONE;
    m.attr("KG_FAULT_GLOBAL_READ_OOB")   = KG_FAULT_GLOBAL_READ_OOB;
    m.attr("KG_FAULT_GLOBAL_WRITE_OOB")  = KG_FAULT_GLOBAL_WRITE_OOB;
    m.attr("KG_FAULT_SHARED_OOB")        = KG_FAULT_SHARED_OOB;
    m.attr("KG_FAULT_TIMEOUT")           = KG_FAULT_TIMEOUT;
    m.attr("KG_FAULT_BARRIER_DIVERGENT") = KG_FAULT_BARRIER_DIVERGENT;
    m.attr("KG_FAULT_UNMAPPED_PTR")      = KG_FAULT_UNMAPPED_PTR;
    m.attr("KG_FAULT_REWARD_TAMPER")     = KG_FAULT_REWARD_TAMPER;
    m.attr("KG_FAULT_DEVICE_ASSERT")     = KG_FAULT_DEVICE_ASSERT;
    m.attr("KG_FAULT_UNSAFE_PTX")        = KG_FAULT_UNSAFE_PTX;
    m.attr("KG_FAULT_LOCAL_OOB")         = KG_FAULT_LOCAL_OOB;

    py::enum_<CtxAbiMode>(m, "CtxAbiMode")
        .value("ExtraParam", CtxAbiMode::ExtraParam)
        .value("ConstSymbol", CtxAbiMode::ConstSymbol);

    py::class_<AnalysisConfig>(m, "AnalysisConfig")
        .def(py::init<>())
        .def_readwrite("enable_sace", &AnalysisConfig::enable_sace)
        .def_readwrite("enable_uniform_hoisting", &AnalysisConfig::enable_uniform_hoisting)
        .def_readwrite("enable_static_barrier_proof", &AnalysisConfig::enable_static_barrier_proof)
        .def_readwrite("enable_loop_watchdog", &AnalysisConfig::enable_loop_watchdog)
        .def_readwrite("enable_shared_checks", &AnalysisConfig::enable_shared_checks)
        .def_readwrite("enable_local_checks", &AnalysisConfig::enable_local_checks)
        .def_readwrite("write_only_sfi", &AnalysisConfig::write_only_sfi)
        .def_readwrite("allow_unverified_sm90_wgmma", &AnalysisConfig::allow_unverified_sm90_wgmma);

    py::enum_<EntryEmitMode>(m, "EntryEmitMode")
        .value("EagerMultiVersion", EntryEmitMode::EagerMultiVersion)
        .value("SingleFastOnly", EntryEmitMode::SingleFastOnly)
        .value("SingleWatchdogOnly", EntryEmitMode::SingleWatchdogOnly)
        .value("SingleCheckedOnly", EntryEmitMode::SingleCheckedOnly);

    py::class_<RewriteConfig>(m, "RewriteConfig")
        .def(py::init<>())
        .def_readwrite("analysis", &RewriteConfig::analysis)
        .def_readwrite("abi_mode", &RewriteConfig::abi_mode)
        .def_readwrite("inject_soft_preemption", &RewriteConfig::inject_soft_preemption)
        .def_readwrite("inject_barrier_guards", &RewriteConfig::inject_barrier_guards)
        .def_readwrite("emit_debug_comments", &RewriteConfig::emit_debug_comments)
        .def_readwrite("enable_dual_entry_dispatch", &RewriteConfig::enable_dual_entry_dispatch)
        .def_readwrite("entry_emit_mode", &RewriteConfig::entry_emit_mode)
        .def_readwrite("clamping_only_sfi", &RewriteConfig::clamping_only_sfi)
        .def_readwrite("allow_vprintf", &RewriteConfig::allow_vprintf)
        .def_readwrite("max_source_bytes", &RewriteConfig::max_source_bytes)
        .def_readwrite("max_virtual_regs", &RewriteConfig::max_virtual_regs)
        .def_readwrite("max_rewritten_bytes", &RewriteConfig::max_rewritten_bytes);

    py::class_<ParamAbiDesc>(m, "ParamAbiDesc")
        .def_readonly("name", &ParamAbiDesc::name)
        .def_readonly("ptx_type", &ParamAbiDesc::ptx_type)
        .def_readonly("byte_size", &ParamAbiDesc::byte_size)
        .def_readonly("is_pointer", &ParamAbiDesc::is_pointer);

    py::class_<RegionEntry>(m, "RegionEntry")
        .def(py::init<>())
        .def_readwrite("base", &RegionEntry::base)
        .def_readwrite("size", &RegionEntry::size)
        .def_readwrite("perms", &RegionEntry::perms)
        .def_readwrite("id", &RegionEntry::id)
        .def_readwrite("is_ref_ground_truth", &RegionEntry::is_ref_ground_truth)
        .def_readwrite("name", &RegionEntry::name);

    py::class_<RegionSnapshot>(m, "RegionSnapshot")
        .def(py::init<>())
        .def_readwrite("regions", &RegionSnapshot::regions);

    py::class_<LaunchDims>(m, "LaunchDims")
        .def(py::init<uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t>(),
             py::arg("grid_x") = 1, py::arg("grid_y") = 1, py::arg("grid_z") = 1,
             py::arg("block_x") = 1, py::arg("block_y") = 1, py::arg("block_z") = 1,
             py::arg("shared_mem_bytes") = 0)
        .def_readwrite("grid_x", &LaunchDims::grid_x)
        .def_readwrite("grid_y", &LaunchDims::grid_y)
        .def_readwrite("grid_z", &LaunchDims::grid_z)
        .def_readwrite("block_x", &LaunchDims::block_x)
        .def_readwrite("block_y", &LaunchDims::block_y)
        .def_readwrite("block_z", &LaunchDims::block_z)
        .def_readwrite("shared_mem_bytes", &LaunchDims::shared_mem_bytes);

    py::class_<LaunchPolicy>(m, "LaunchPolicy")
        .def(py::init<uint64_t, uint32_t, uint64_t>(),
             py::arg("cycle_budget") = 200000000ULL,
             py::arg("check_stride_mask") = KG_DEFAULT_STRIDE_MASK,
             py::arg("wall_timeout_ns") = 0ULL)
        .def_readwrite("cycle_budget", &LaunchPolicy::cycle_budget)
        .def_readwrite("check_stride_mask", &LaunchPolicy::check_stride_mask)
        .def_readwrite("wall_timeout_ns", &LaunchPolicy::wall_timeout_ns);

    py::class_<FaultReport>(m, "FaultReport")
        .def(py::init<>())
        .def_readwrite("fault_bitmap", &FaultReport::fault_bitmap)
        .def_readwrite("fault_count", &FaultReport::fault_count)
        .def_readwrite("first_fault_addr", &FaultReport::first_fault_addr)
        .def_readwrite("first_fault_pc_id", &FaultReport::first_fault_pc_id)
        .def_readwrite("abort_flag", &FaultReport::abort_flag)
        .def_readwrite("context_alive", &FaultReport::context_alive)
        .def_readwrite("audit_us", &FaultReport::audit_us)
        .def_readwrite("fault_names", &FaultReport::fault_names)
        .def_readwrite("fault_detail", &FaultReport::fault_detail)
        .def_property_readonly("is_clean", &FaultReport::is_clean)
        .def_property_readonly("has_oob", &FaultReport::has_oob)
        .def_property_readonly("has_hang_or_deadlock", &FaultReport::has_hang_or_deadlock)
        .def_property_readonly("has_reward_tamper", &FaultReport::has_reward_tamper)
        .def("_fast_clean_audit_us", [](const FaultReport& r) -> double {
            if (r.fault_bitmap == 0 && r.fault_count == 0 && r.abort_flag == 0 &&
                r.first_fault_addr == 0 && r.first_fault_pc_id == 0 &&
                r.fault_names.empty() && r.fault_detail.empty()) {
                return r.context_alive ? r.audit_us : -2.0;
            }
            return -1.0;
        });

    m.def("decode_fault_bitmap", &decode_fault_bitmap, py::arg("bitmap"));
    m.def("decode_fault_report", &decode_fault_report,
          py::arg("header"), py::arg("context_alive") = true, py::arg("audit_us") = 0.0);
    m.def("format_agent_feedback", &format_agent_feedback, py::arg("report"));
    m.def("describe_fault_address", &describe_fault_address,
          py::arg("snapshot"), py::arg("fault_addr"), py::arg("fault_bitmap"),
          py::arg("param_ptrs") = std::vector<uint64_t>{});
    m.def("assemble_guard_ctx", [](const RegionSnapshot& snapshot,
                                   const LaunchPolicy& policy,
                                   uint32_t smem_limit,
                                   const std::vector<uint64_t>& param_ptrs) {
        return assemble_guard_ctx(snapshot, policy, smem_limit, param_ptrs, nullptr);
    }, py::arg("snapshot"), py::arg("policy") = LaunchPolicy{},
       py::arg("smem_limit") = 0, py::arg("param_ptrs") = std::vector<uint64_t>{});

    py::class_<PreparedLaunch>(m, "PreparedLaunch")
        .def_readonly("host_ctx", &PreparedLaunch::host_ctx)
        .def_readonly("target_entry", &PreparedLaunch::target_entry)
        .def_readonly("preconditions_satisfied", &PreparedLaunch::preconditions_satisfied)
        .def_readonly("used_checked_clone", &PreparedLaunch::used_checked_clone)
        .def_readonly("used_watchdog_clone", &PreparedLaunch::used_watchdog_clone);

    py::class_<RewrittenEntryPlan>(m, "RewrittenEntryPlan")
        .def_property_readonly("entry_name", &RewrittenEntryPlan::entry_name)
        .def_property_readonly("checked_entry_name", &RewrittenEntryPlan::checked_entry_name)
        .def_property_readonly("has_checked_clone", &RewrittenEntryPlan::has_checked_clone)
        .def_property_readonly("watchdog_entry_name", &RewrittenEntryPlan::watchdog_entry_name)
        .def_property_readonly("has_watchdog_clone", &RewrittenEntryPlan::has_watchdog_clone)
        .def_property_readonly("fast_entry_uses_ctx", &RewrittenEntryPlan::fast_entry_uses_ctx)
        .def_property_readonly("orig_param_count", &RewrittenEntryPlan::orig_param_count)
        .def_property_readonly("entry_static_smem_bytes", &RewrittenEntryPlan::entry_static_smem_bytes)
        .def_property_readonly("params", &RewrittenEntryPlan::params)
        .def_property_readonly("precondition_count", &RewrittenEntryPlan::precondition_count)
        .def("prepare_launch", &RewrittenEntryPlan::prepare_launch,
             py::arg("snapshot"), py::arg("raw_param_bits"),
             py::arg("dims") = LaunchDims{}, py::arg("policy") = LaunchPolicy{});

    py::class_<RewriteStats>(m, "RewriteStats")
        .def_readonly("parse_ms", &RewriteStats::parse_ms)
        .def_readonly("analysis_ms", &RewriteStats::analysis_ms)
        .def_readonly("rewrite_ms", &RewriteStats::rewrite_ms)
        .def_readonly("total_ms", &RewriteStats::total_ms)
        .def_readonly("num_entries", &RewriteStats::num_entries)
        .def_readonly("total_global_mem_ops", &RewriteStats::total_global_mem_ops)
        .def_readonly("total_shared_mem_ops", &RewriteStats::total_shared_mem_ops)
        .def_readonly("total_local_mem_ops", &RewriteStats::total_local_mem_ops)
        .def_readonly("eliminated_static_affine", &RewriteStats::eliminated_static_affine)
        .def_readonly("eliminated_static_shared", &RewriteStats::eliminated_static_shared)
        .def_readonly("eliminated_static_local", &RewriteStats::eliminated_static_local)
        .def_readonly("eliminated_coalesced", &RewriteStats::eliminated_coalesced)
        .def_readonly("dynamic_fast_checks", &RewriteStats::dynamic_fast_checks)
        .def_readonly("dynamic_scan_checks", &RewriteStats::dynamic_scan_checks)
        .def_readonly("entry_preconditions", &RewriteStats::entry_preconditions)
        .def_readonly("total_barriers", &RewriteStats::total_barriers)
        .def_readonly("uniform_barriers_kept", &RewriteStats::uniform_barriers_kept)
        .def_readonly("soft_barriers_rewritten", &RewriteStats::soft_barriers_rewritten)
        .def_readonly("instrumented_loop_backedges", &RewriteStats::instrumented_loop_backedges)
        .def("elimination_ratio", &RewriteStats::elimination_ratio);

    py::class_<RewriteResult>(m, "RewriteResult")
        .def_readonly("rewritten_ptx", &RewriteResult::rewritten_ptx)
        .def_readonly("stats", &RewriteResult::stats)
        .def_readonly("entry_names", &RewriteResult::entry_names)
        .def_readonly("entry_plans", &RewriteResult::entry_plans)
        .def_readonly("success", &RewriteResult::success)
        .def_readonly("error_msg", &RewriteResult::error_msg)
        .def("find_entry_plan", &RewriteResult::find_entry_plan,
             py::return_value_policy::reference_internal);

    m.def("rewrite_ptx", &rewrite_ptx, py::arg("ptx_source"), py::arg("cfg") = RewriteConfig{});

    py::class_<KernelGuardCtx>(m, "KernelGuardCtx")
        .def(py::init<>())
        .def_readwrite("fault_bitmap", &KernelGuardCtx::fault_bitmap)
        .def_readwrite("fault_count", &KernelGuardCtx::fault_count)
        .def_readwrite("first_fault_addr", &KernelGuardCtx::first_fault_addr)
        .def_readwrite("first_fault_pc_id", &KernelGuardCtx::first_fault_pc_id)
        .def_readwrite("num_regions", &KernelGuardCtx::num_regions)
        .def_readwrite("cycle_budget", &KernelGuardCtx::cycle_budget)
        .def_readwrite("wall_timeout_ns", &KernelGuardCtx::wall_timeout_ns)
        .def_readwrite("smem_limit", &KernelGuardCtx::smem_limit)
        .def_readwrite("entry_static_smem_bytes", &KernelGuardCtx::entry_static_smem_bytes)
        .def_readwrite("abort_flag", &KernelGuardCtx::abort_flag)
        .def_readwrite("ref_base", &KernelGuardCtx::ref_base)
        .def_readwrite("ref_end", &KernelGuardCtx::ref_end)
        .def_readwrite("check_stride_mask", &KernelGuardCtx::check_stride_mask)
        .def_readwrite("host_precond_ok", &KernelGuardCtx::host_precond_ok)
        .def("to_bytes", [](const KernelGuardCtx& ctx) {
            return py::bytes(reinterpret_cast<const char*>(&ctx), sizeof(KernelGuardCtx));
        });

    py::class_<VmmAllocation>(m, "VmmAllocation")
        .def_readonly("id", &VmmAllocation::id)
        .def_readonly("va_base", &VmmAllocation::va_base)
        .def_readonly("data_ptr", &VmmAllocation::data_ptr)
        .def_readonly("requested_bytes", &VmmAllocation::requested_bytes)
        .def_readonly("mapped_bytes", &VmmAllocation::mapped_bytes)
        .def_readonly("reserved_bytes", &VmmAllocation::reserved_bytes)
        .def_readonly("guard_bytes", &VmmAllocation::guard_bytes)
        .def_readonly("perms", &VmmAllocation::perms)
        .def_readonly("is_ref_ground_truth", &VmmAllocation::is_ref_ground_truth)
        .def_readonly("name", &VmmAllocation::name);

    py::class_<VmmStats>(m, "VmmStats")
        .def_readonly("granularity", &VmmStats::granularity)
        .def_readonly("active_allocations", &VmmStats::active_allocations)
        .def_readonly("active_slab_chunks", &VmmStats::active_slab_chunks)
        .def_readonly("active_ro_rw_aliases", &VmmStats::active_ro_rw_aliases)
        .def_readonly("slab_suballocations", &VmmStats::slab_suballocations)
        .def_readonly("cached_handles", &VmmStats::cached_handles)
        .def_readonly("total_physical_bytes", &VmmStats::total_physical_bytes)
        .def_readonly("handle_cache_hits", &VmmStats::handle_cache_hits)
        .def_readonly("handle_cache_misses", &VmmStats::handle_cache_misses)
        .def_readonly("last_alloc_us", &VmmStats::last_alloc_us)
        .def_readonly("last_protect_us", &VmmStats::last_protect_us);

    py::class_<VmmArena>(m, "VmmArena")
        .def(py::init<int, bool>(), py::arg("device_ordinal") = 0, py::arg("enable_handle_caching") = true)
        .def("init", &VmmArena::init)
        .def("prewarm_pool", &VmmArena::prewarm_pool)
        .def("allocate", &VmmArena::allocate,
             py::arg("requested_bytes"), py::arg("perms") = KG_PERM_RW,
             py::arg("name") = "", py::arg("is_ref_ground_truth") = false)
        .def("allocate_copy_dtod", &VmmArena::allocate_copy_dtod,
             py::arg("src_dev_ptr"), py::arg("requested_bytes"),
             py::arg("perms") = KG_PERM_READ, py::arg("name") = "",
             py::arg("is_ref_ground_truth") = false)
        .def("set_permissions", &VmmArena::set_permissions)
        .def("lock_ref_regions_for_launch", &VmmArena::lock_ref_regions_for_launch)
        .def("unlock_ref_regions_after_launch", &VmmArena::unlock_ref_regions_after_launch)
        .def("unmap_drained_ro_rw_aliases", &VmmArena::unmap_drained_ro_rw_aliases)
        .def("active_ro_rw_alias_count", &VmmArena::active_ro_rw_alias_count)
        .def("free_allocation", &VmmArena::free_allocation)
        .def("free_all_allocations", &VmmArena::free_all_allocations)
        .def("register_external_region", &VmmArena::register_external_region,
             py::arg("ptr"), py::arg("byte_size"), py::arg("perms"),
             py::arg("name") = "", py::arg("is_ref_ground_truth") = false)
        .def("unregister_external_region", &VmmArena::unregister_external_region)
        .def("snapshot_regions", &VmmArena::snapshot_regions)
        .def("cached_snapshot_regions", &VmmArena::cached_snapshot_regions)
        .def("is_dedicated_hw_locked_ref", &VmmArena::is_dedicated_hw_locked_ref)
        .def("build_ctx", [](const VmmArena& arena, uint64_t cycle_budget, uint32_t smem_limit,
                             uint32_t check_stride_mask,
                             const std::vector<uint64_t>& param_ptrs) {
            KernelGuardCtx ctx{};
            arena.build_ctx(ctx, cycle_budget, smem_limit, check_stride_mask, param_ptrs);
            return ctx;
        }, py::arg("cycle_budget") = 0, py::arg("smem_limit") = 0,
           py::arg("check_stride_mask") = KG_DEFAULT_STRIDE_MASK,
           py::arg("param_ptrs") = std::vector<uint64_t>{})
        .def("acquire_device_ctx_slot", [](VmmArena& arena, uint64_t stream) {
            return arena.acquire_device_ctx_slot(reinterpret_cast<void*>(static_cast<uintptr_t>(stream)));
        }, py::arg("stream") = 0)
        .def("upload_ctx", [](VmmArena& arena, uint64_t dev_ptr, const KernelGuardCtx& ctx, uint64_t stream) {
            arena.upload_ctx(dev_ptr, ctx, reinterpret_cast<void*>(static_cast<uintptr_t>(stream)));
        }, py::arg("dev_ctx_ptr"), py::arg("host_ctx"), py::arg("stream") = 0)
        .def("download_ctx_header", [](VmmArena& arena, uint64_t dev_ptr, uint64_t stream) {
            KernelGuardCtx ctx{};
            arena.download_ctx_header(dev_ptr, ctx, reinterpret_cast<void*>(static_cast<uintptr_t>(stream)));
            return ctx;
        }, py::arg("dev_ctx_ptr"), py::arg("stream") = 0)
        .def("copy_dtod", [](VmmArena& arena, uint64_t dst, uint64_t src, size_t bytes, uint64_t stream) {
            arena.copy_dtod(dst, src, bytes, reinterpret_cast<void*>(static_cast<uintptr_t>(stream)));
        }, py::arg("dst"), py::arg("src"), py::arg("bytes"), py::arg("stream") = 0)
        .def("memset_zero", [](VmmArena& arena, uint64_t dst, size_t bytes, uint64_t stream) {
            arena.memset_zero(dst, bytes, reinterpret_cast<void*>(static_cast<uintptr_t>(stream)));
        }, py::arg("dst"), py::arg("bytes"), py::arg("stream") = 0)
        .def("set_handle_caching", &VmmArena::set_handle_caching)
        .def("handle_caching_enabled", &VmmArena::handle_caching_enabled)
        .def("set_slab_suballoc", &VmmArena::set_slab_suballoc,
             py::arg("enabled"), py::arg("max_suballoc_bytes") = 256ULL * 1024ULL)
        .def("slab_suballoc_enabled", &VmmArena::slab_suballoc_enabled)
        .def("granularity", &VmmArena::granularity)
        .def("stats", &VmmArena::stats);

    py::class_<DriverModule, std::shared_ptr<DriverModule>>(m, "DriverModule")
        .def_static("load_data", [](py::bytes data) {
            return DriverModule::load_data(static_cast<std::string>(data));
        })
        .def_static("load_ptx", [](const std::string& ptx) {
            return DriverModule::load_data(ptx);
        })
        .def_property_readonly("handle", &DriverModule::handle)
        .def("set_global_u64", &DriverModule::set_global_u64)
        .def("launch", &DriverModule::launch,
             py::arg("func_name"), py::arg("grid"), py::arg("block"),
             py::arg("shared_mem_bytes") = 0, py::arg("stream_handle") = 0,
             py::arg("args") = std::vector<std::pair<std::string, uint64_t>>{});

    py::class_<GreenContextPartition>(m, "GreenContextPartition")
        .def(py::init<int, uint32_t>(), py::arg("device_id") = 0, py::arg("sandbox_sms") = 14)
        .def_property_readonly("device_id", &GreenContextPartition::device_id)
        .def_property_readonly("total_sms", &GreenContextPartition::total_sms)
        .def_property_readonly("primary_sms", &GreenContextPartition::primary_sms)
        .def_property_readonly("sandbox_sms", &GreenContextPartition::sandbox_sms)
        .def_property_readonly("primary_stream", &GreenContextPartition::primary_stream)
        .def_property_readonly("sandbox_stream", &GreenContextPartition::sandbox_stream)
        .def("destroy", &GreenContextPartition::destroy);

    m.def("check_cuda_context_health", &check_cuda_context_health);
    m.def("get_module_global_ptr", &get_module_global_ptr, py::arg("mod_handle"), py::arg("sym_name"));
    m.def("set_module_global_u64", &set_module_global_u64,
          py::arg("mod_handle"), py::arg("sym_name"), py::arg("val"), py::arg("stream_handle") = 0);
    m.def("write_dev_u64_async", &write_dev_u64_async,
          py::arg("dst_dev_ptr"), py::arg("val"), py::arg("stream_handle") = 0);
    m.def("is_stream_capturing", &is_stream_capturing, py::arg("stream_handle") = 0);
    m.def("get_module_function", &get_module_function, py::arg("mod_handle"), py::arg("fn_name"));
    m.def("detect_compute_arch", &detect_compute_arch, py::arg("device_ordinal") = 0);
    m.def("make_cuda_dlpack_capsule", &make_cuda_dlpack_capsule,
          py::arg("data_ptr"), py::arg("shape"), py::arg("dtype_code"),
          py::arg("dtype_bits"), py::arg("device_id") = 0);

    // Zero-copy CUDA IPC handle helpers for Warm-Worker-IPC strong baseline evaluation
    m.def("ipc_get_mem_handle", [](uint64_t dev_ptr) {
        CUipcMemHandle h{};
        CUresult r = cuIpcGetMemHandle(&h, static_cast<CUdeviceptr>(dev_ptr));
        if (r != CUDA_SUCCESS) {
            throw std::runtime_error("cuIpcGetMemHandle failed rc=" + std::to_string(r));
        }
        return py::bytes(reinterpret_cast<const char*>(&h), sizeof(h));
    }, py::arg("dev_ptr"));

    m.def("ipc_open_mem_handle", [](const std::string& raw_handle) {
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
    }, py::arg("raw_handle"));

    m.def("ipc_close_mem_handle", [](uint64_t dev_ptr) {
        CUresult r = cuIpcCloseMemHandle(static_cast<CUdeviceptr>(dev_ptr));
        return static_cast<int>(r);
    }, py::arg("dev_ptr"));

    m.def("load_verified_cubin_module", [](py::bytes cubin_bytes, const std::string& entry_name, uint32_t smem_bytes) {
        std::string data = cubin_bytes;
        if (data.empty()) {
            throw std::runtime_error("KernelGuard load_verified_cubin_module received empty cubin");
        }
        // H2 hardening: refuse loading arbitrary raw CUBINs mid-session outside TritonKernelGuard's
        // internal lazy fallback path (covers both Python Triton sessions and pure C++ hook sessions).
        g_hook_bridge.ensure_resolved();
        const bool hook_sess_active =
            (g_hook_bridge.is_session_active != nullptr && g_hook_bridge.is_session_active() != 0);
        if ((g_triton_session_enabled.load(std::memory_order_acquire) != 0 || hook_sess_active) &&
            g_triton_guard_active.load(std::memory_order_acquire) == 0) {
            throw std::runtime_error(
                "KernelGuard load_verified_cubin_module is blocked during an active sandbox session");
        }
        set_hook_allow_verified_cubin(1);
        std::shared_ptr<DriverModule> mod;
        try {
            mod = DriverModule::load_data(data);
        } catch (...) {
            set_hook_allow_verified_cubin(0);
            throw;
        }
        set_hook_allow_verified_cubin(0);
        uint64_t fn = mod->get_cached_function(entry_name);
        uint64_t sym = get_module_global_ptr(mod->handle(), "__kg_ctx_global");
        if (fn != 0 && smem_bytes > 0) {
            optin_dynamic_smem_if_needed(fn, smem_bytes);
        }
        if (fn == 0 || sym == 0) {
            throw std::runtime_error("KernelGuard lazy cubin missing entry '" + entry_name + "' or __kg_ctx_global");
        }
        return py::make_tuple(mod, mod->handle(), fn);
    }, py::arg("cubin_bytes"), py::arg("entry_name"), py::arg("smem_bytes") = 0);

    // Deep C++ Triton Hot-Path bindings
    py::class_<CompiledTritonHandle, std::shared_ptr<CompiledTritonHandle>>(m, "CompiledTritonHandle")
        .def_readonly("mod_handle", &CompiledTritonHandle::mod_handle)
        .def_readonly("ctx_sym_dptr", &CompiledTritonHandle::ctx_sym_dptr)
        .def_readonly("fast_fn", &CompiledTritonHandle::fast_fn)
        .def_readonly("checked_fn", &CompiledTritonHandle::checked_fn)
        .def_readonly("block_x", &CompiledTritonHandle::block_x)
        .def_readonly("smem_bytes", &CompiledTritonHandle::smem_bytes)
        .def_readonly("can_direct_cu_launch", &CompiledTritonHandle::can_direct_cu_launch)
        .def_readonly("compiled_write_only", &CompiledTritonHandle::compiled_write_only)
        .def_readonly("compiled_sace", &CompiledTritonHandle::compiled_sace)
        .def("prewarm_stream_clones", [](CompiledTritonHandle& self, size_t count) {
            g_hook_bridge.ensure_resolved();
            return self.prewarm_stream_clones(count, set_hook_allow_verified_cubin);
        }, py::arg("count") = 1)
        .def("set_lazy_compile_cb", [](CompiledTritonHandle& self, py::object cb) {
            self.lazy_compile_cb = std::move(cb);
        });

    m.def("build_compiled_triton_handle", &build_compiled_triton_handle,
          py::arg("mod_handle"), py::arg("fast_fn"), py::arg("entry_name"),
          py::arg("block_x"), py::arg("smem_bytes"), py::arg("plan"),
          py::arg("sig_len"), py::arg("extractable"), py::arg("slots"),
          py::arg("trailing_zero_pads"), py::arg("can_direct_cu_launch"),
          py::arg("cubin_bytes") = py::bytes(), py::arg("is_verified_cubin") = false,
          py::arg("compiled_obj") = py::none(),
          py::arg("compiled_write_only") = false, py::arg("compiled_sace") = true);

    py::class_<TritonSessionProxy>(m, "TritonSessionProxy")
        .def(py::init<std::shared_ptr<CompiledTritonHandle>, py::object>(),
             py::arg("handle"), py::arg("orig_run"))
        .def("__call__", &TritonSessionProxy::call);

    py::class_<TritonGuardRuntime>(m, "TritonGuardRuntime")
        .def(py::init<size_t>(), py::arg("max_cache_entries") = 2048)
        .def_property_readonly("cache_size", &TritonGuardRuntime::cache_size)
        .def_property_readonly("cache_capacity", &TritonGuardRuntime::cache_capacity)
        .def("clear_cache", &TritonGuardRuntime::clear_cache)
        .def("lookup_handle", &TritonGuardRuntime::lookup_handle,
             py::arg("jit_fn_id"), py::arg("args"), py::arg("kwargs"),
             py::arg("constexpr_pos_mask") = 0)
        .def("put_handle", &TritonGuardRuntime::put_handle,
             py::arg("jit_fn_id"), py::arg("args"), py::arg("kwargs"),
             py::arg("handle"), py::arg("constexpr_pos_mask") = 0)
        .def("launch_and_audit", &TritonGuardRuntime::launch_and_audit,
             py::arg("handle"), py::arg("arena"),
             py::arg("g0"), py::arg("g1"), py::arg("g2"),
             py::arg("args"), py::arg("cycle_budget"),
             py::arg("lock_ref") = true, py::arg("record_timing") = false,
             py::arg("stream_handle") = 0)
        .def("launch_naked_direct", &TritonGuardRuntime::launch_naked_direct,
             py::arg("handle"),
             py::arg("g0"), py::arg("g1"), py::arg("g2"),
             py::arg("args"), py::arg("record_timing") = false,
             py::arg("sync_after") = true, py::arg("stream_handle") = 0)
        .def("launch_async_guarded", &TritonGuardRuntime::launch_async_guarded,
             py::arg("handle"), py::arg("arena"),
             py::arg("g0"), py::arg("g1"), py::arg("g2"),
             py::arg("args"), py::arg("cycle_budget"),
             py::arg("stream_handle") = 0)
        .def("audit_epoch_batch", &TritonGuardRuntime::audit_epoch_batch,
             py::arg("arena"), py::arg("dctx_slots"), py::arg("stream_handle") = 0)
        .def("dispatch_stats", &TritonGuardRuntime::dispatch_stats)
        .def("reset_dispatch_stats", &TritonGuardRuntime::reset_dispatch_stats);

    py::class_<CudaSandboxLauncher>(m, "CudaSandboxLauncher")
        .def(py::init<>())
        .def("launch_naked", &CudaSandboxLauncher::launch_naked,
             py::arg("module"), py::arg("entry_name"),
             py::arg("grid"), py::arg("block"),
             py::arg("shared_mem_bytes"), py::arg("args"),
             py::arg("stream_handle") = 0, py::arg("record_timing") = true)
        .def("launch_guarded", &CudaSandboxLauncher::launch_guarded,
             py::arg("module"), py::arg("entry_name"),
             py::arg("entry_plan"), py::arg("extra_param_abi"),
             py::arg("arena"), py::arg("grid"), py::arg("block"),
             py::arg("shared_mem_bytes"), py::arg("args"),
             py::arg("cycle_budget"), py::arg("stride_mask"),
             py::arg("lock_ref") = true, py::arg("stream_handle") = 0,
             py::arg("record_timing") = true)
        .def("launch_async_guarded", &CudaSandboxLauncher::launch_async_guarded,
             py::arg("module"), py::arg("entry_name"),
             py::arg("entry_plan"), py::arg("extra_param_abi"),
             py::arg("arena"), py::arg("grid"), py::arg("block"),
             py::arg("shared_mem_bytes"), py::arg("args"),
             py::arg("cycle_budget"), py::arg("stride_mask"),
             py::arg("stream_handle") = 0);

    m.def("register_vmm_tensor_type", [](py::object tp) {
        if (PyType_Check(tp.ptr())) {
            g_vmm_tensor_type = reinterpret_cast<PyTypeObject*>(tp.ptr());
        }
    });
    m.def("set_triton_session_config", [](bool enabled, bool custom_timing, uint64_t cycle_budget,
                                          bool reset_launches, bool write_only, bool enable_sace) {
        g_triton_session_enabled.store(enabled ? 1 : 0, std::memory_order_release);
        g_triton_custom_timing.store(custom_timing ? 1 : 0, std::memory_order_relaxed);
        g_triton_session_cycle_budget.store(cycle_budget, std::memory_order_relaxed);
        g_triton_session_write_only.store(write_only ? 1 : 0, std::memory_order_release);
        g_triton_session_sace.store(enable_sace ? 1 : 0, std::memory_order_release);
        if (reset_launches) {
            g_triton_session_launch_count.store(0, std::memory_order_relaxed);
        }
    }, py::arg("enabled"), py::arg("custom_timing") = false,
       py::arg("cycle_budget") = 20000000ULL, py::arg("reset_launches") = false,
       py::arg("write_only") = false, py::arg("enable_sace") = true);
    m.def("set_triton_session_token", [](uint64_t token) {
        g_triton_session_token.store(token, std::memory_order_release);
    }, py::arg("token") = 0ULL);
    m.def("set_triton_guard_active", [](bool active) {
        g_triton_guard_active.store(active ? 1 : 0, std::memory_order_relaxed);
    });
    m.def("get_triton_session_launch_count", []() -> uint64_t {
        return g_triton_session_launch_count.load(std::memory_order_relaxed);
    });
    m.def("get_cpp_dispatch_stats", []() {
        py::dict d;
        const uint64_t f = g_dispatch_fast_count.load(std::memory_order_relaxed);
        const uint64_t w = g_dispatch_watchdog_count.load(std::memory_order_relaxed);
        const uint64_t c = g_dispatch_checked_count.load(std::memory_order_relaxed);
        const uint64_t m = g_precondition_miss_count.load(std::memory_order_relaxed);
        d["dispatch_fast_count"] = f;
        d["dispatch_watchdog_count"] = w;
        d["dispatch_checked_count"] = c;
        d["precondition_miss_count"] = m;
        d["total_dispatches"] = f + w + c;
        return d;
    });
    m.def("reset_cpp_dispatch_stats", []() {
        g_dispatch_fast_count.store(0, std::memory_order_relaxed);
        g_dispatch_watchdog_count.store(0, std::memory_order_relaxed);
        g_dispatch_checked_count.store(0, std::memory_order_relaxed);
        g_precondition_miss_count.store(0, std::memory_order_relaxed);
    });
    m.def("record_dispatch_event", [](int tier, bool precond_miss) {
        record_cpp_dispatch_tier(tier, precond_miss);
    }, py::arg("tier"), py::arg("precond_miss") = false);
    m.def("reset_triton_timing", &reset_triton_timing);
    m.def("consume_triton_timing_ms", &consume_triton_timing_ms);
}
