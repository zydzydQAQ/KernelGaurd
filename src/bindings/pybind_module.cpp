#include "kernelguard/abi.hpp"
#include "kernelguard/cuda_driver_port.hpp"
#include "kernelguard/eval_baselines.hpp"
#include "kernelguard/kernel_launcher.hpp"
#include "kernelguard/ptx_rewriter.hpp"
#include "kernelguard/vmm_arena.hpp"

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <list>
#include <memory>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

namespace py = pybind11;
using namespace kernelguard;

namespace kernelguard {
namespace detail {

std::shared_ptr<CudaDriverPort> shared_default_driver_port();
std::shared_ptr<SessionHookPort> shared_default_hook_port();
void bump_sym_override_epoch();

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

namespace {

// ============================================================================
// Standard DLPack v0.8 ABI capsule builder (zero libtorch ABI coupling)
// ============================================================================
struct KG_DLDevice {
    int32_t device_type; // kDLCUDA = 2
    int32_t device_id;
};

struct KG_DLDataType {
    uint8_t code; // 0=int, 1=uint, 2=float, 4=bfloat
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
        holder->strides[static_cast<size_t>(i)] =
            holder->strides[static_cast<size_t>(i + 1)] * holder->shape[static_cast<size_t>(i + 1)];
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
// Interned Python attribute keys & thin PyObject* -> PackedKernelArg marshallers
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

struct PyRef {
    PyObject* p = nullptr;
    explicit PyRef(PyObject* obj) : p(obj) {}
    ~PyRef() { Py_XDECREF(p); }
    PyRef(const PyRef&) = delete;
    PyRef& operator=(const PyRef&) = delete;
};

void extract_cuda_args_packed(PyObject* args_obj, std::vector<PackedKernelArg>& out_args) {
    PyRef seq(PySequence_Fast(args_obj, "args must be a sequence"));
    if (!seq.p) throw py::error_already_set();
    const Py_ssize_t n = PySequence_Fast_GET_SIZE(seq.p);
    PyObject** items = PySequence_Fast_ITEMS(seq.p);
    out_args.resize(static_cast<size_t>(n));

    auto as_f64 = [](PyObject* v) -> double {
        double dv = PyFloat_AsDouble(v);
        if (dv == -1.0 && PyErr_Occurred()) throw py::error_already_set();
        return dv;
    };
    auto as_u64 = [](PyObject* v) -> uint64_t {
        uint64_t bits = PyLong_AsUnsignedLongLongMask(v);
        if (PyErr_Occurred()) throw py::error_already_set();
        return bits;
    };
    auto pack_f32 = [](double dv) -> PackedKernelArg {
        float fv = static_cast<float>(dv);
        uint32_t fb = 0;
        std::memcpy(&fb, &fv, sizeof(fb));
        return PackedKernelArg{fb, 4u, false};
    };

    for (Py_ssize_t i = 0; i < n; ++i) {
        PyObject* obj = items[i];
        uint64_t ptr_val = 0;
        if (g_vmm_tensor_type && Py_TYPE(obj) == g_vmm_tensor_type) {
            if (!extract_ptr_fast(obj, ptr_val)) throw std::runtime_error("Failed to extract VmmTensor data_ptr");
            out_args[static_cast<size_t>(i)] = PackedKernelArg{ptr_val, 8u, true};
        } else if (PyLong_Check(obj)) {
            out_args[static_cast<size_t>(i)] = PackedKernelArg{static_cast<uint32_t>(PyLong_AsUnsignedLongLongMask(obj)), 4u, false};
        } else if (PyFloat_Check(obj)) {
            out_args[static_cast<size_t>(i)] = pack_f32(PyFloat_AS_DOUBLE(obj));
        } else if (PyTuple_Check(obj) && PyTuple_GET_SIZE(obj) == 2 &&
                   PyUnicode_Check(PyTuple_GET_ITEM(obj, 0))) {
            const char* tag = PyUnicode_AsUTF8(PyTuple_GET_ITEM(obj, 0));
            PyObject* val = PyTuple_GET_ITEM(obj, 1);
            if (!tag) throw py::error_already_set();
            if (std::strcmp(tag, "f32") == 0) {
                out_args[static_cast<size_t>(i)] = pack_f32(as_f64(val));
            } else if (std::strcmp(tag, "f64") == 0) {
                double dv = as_f64(val);
                uint64_t bits = 0;
                std::memcpy(&bits, &dv, sizeof(bits));
                out_args[static_cast<size_t>(i)] = PackedKernelArg{bits, 8u, false};
            } else if (std::strcmp(tag, "ptr") == 0) {
                out_args[static_cast<size_t>(i)] = PackedKernelArg{as_u64(val), 8u, true};
            } else if (std::strcmp(tag, "u64") == 0 || std::strcmp(tag, "i64") == 0) {
                out_args[static_cast<size_t>(i)] = PackedKernelArg{as_u64(val), 8u, false};
            } else {
                out_args[static_cast<size_t>(i)] = PackedKernelArg{static_cast<uint32_t>(as_u64(val)), 4u, false};
            }
        } else if (extract_ptr_fast(obj, ptr_val)) {
            out_args[static_cast<size_t>(i)] = PackedKernelArg{ptr_val, 8u, true};
        } else {
            throw py::type_error("Unsupported kernel arg type in CudaSandboxLauncher");
        }
    }
}

py::dict dispatch_totals_to_dict(const DispatchTotals& dt) {
    py::dict d;
    d["dispatch_fast_count"] = dt.fast;
    d["dispatch_watchdog_count"] = dt.watchdog;
    d["dispatch_checked_count"] = dt.checked;
    d["precondition_miss_count"] = dt.precondition_misses;
    d["total_dispatches"] = dt.fast + dt.watchdog + dt.checked;
    return d;
}

LaunchDims make_launch_dims(std::tuple<uint32_t, uint32_t, uint32_t> grid,
                            std::tuple<uint32_t, uint32_t, uint32_t> block,
                            uint32_t smem) {
    return LaunchDims{std::get<0>(grid), std::get<1>(grid), std::get<2>(grid),
                      std::get<0>(block), std::get<1>(block), std::get<2>(block), smem};
}

// ============================================================================
// Thin Python Wrapper: CompiledTritonHandle -> TritonKernelArtifact
// ============================================================================
struct PyCompiledTritonHandle {
    std::shared_ptr<TritonKernelArtifact> artifact;
    py::object compiled_obj; // Keep Triton CompiledKernel alive so GC never unloads mod_handle!
    std::vector<uint8_t> slot_is_float;
    uint64_t last_py_bound_fn = 0;

    ~PyCompiledTritonHandle() {
        if (artifact) {
            artifact->lazy_compile_cb = nullptr;
        }
    }

    bool extract_args_to_packed(PyObject* args_tuple,
                                size_t base_offset,
                                std::vector<PackedKernelArg>& out_packed) const {
        if (!artifact || !artifact->extractable || !args_tuple || !PyTuple_Check(args_tuple)) return false;
        const Py_ssize_t tup_len = PyTuple_GET_SIZE(args_tuple);
        const size_t n = artifact->arg_slots.size();
        out_packed.resize(n);

        for (size_t i = 0; i < n; ++i) {
            const auto& sl = artifact->arg_slots[i];
            const bool is_flt = (i < slot_is_float.size()) ? (slot_is_float[i] != 0) : false;
            const size_t idx = base_offset + sl.arg_idx;
            if (static_cast<Py_ssize_t>(idx) >= tup_len) return false;
            PyObject* val = PyTuple_GET_ITEM(args_tuple, static_cast<Py_ssize_t>(idx));
            if (val == Py_None) return false;

            if (sl.is_ptr) {
                uint64_t ptr = 0;
                if (!extract_ptr_fast(val, ptr)) return false;
                out_packed[i] = PackedKernelArg{ptr, 8u, true};
            } else if (PyBool_Check(val)) {
                out_packed[i] = PackedKernelArg{(val == Py_True) ? 1ULL : 0ULL, sl.byte_width, false};
            } else if (PyLong_Check(val)) {
                out_packed[i] = PackedKernelArg{PyLong_AsUnsignedLongLongMask(val), sl.byte_width, false};
            } else if (PyFloat_Check(val) || is_flt) {
                double d = PyFloat_Check(val) ? PyFloat_AS_DOUBLE(val) : PyFloat_AsDouble(val);
                if (PyErr_Occurred()) {
                    PyErr_Clear();
                    return false;
                }
                uint64_t bits = 0;
                if (sl.byte_width == 4u) {
                    float f = static_cast<float>(d);
                    uint32_t u = 0;
                    std::memcpy(&u, &f, 4);
                    bits = u;
                } else {
                    std::memcpy(&bits, &d, 8);
                }
                out_packed[i] = PackedKernelArg{bits, sl.byte_width, false};
            } else {
                return false;
            }
        }
        return true;
    }
};

std::shared_ptr<PyCompiledTritonHandle> build_compiled_triton_handle(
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
    auto wrap = std::make_shared<PyCompiledTritonHandle>();
    auto art = std::make_shared<TritonKernelArtifact>(detail::shared_default_driver_port());
    art->mod_handle = mod_handle;
    art->fast_fn = fast_fn;
    art->last_bound_fn = fast_fn;
    art->entry_name = entry_name;
    art->block_x = block_x > 0 ? block_x : 128u;
    art->smem_bytes = smem_bytes;
    art->resolve_module_symbols();
    if (plan_ptr != nullptr) {
        art->plan = std::make_shared<RewrittenEntryPlan>(*plan_ptr);
    }
    art->sig_len = sig_len;
    art->extractable = extractable;
    art->arg_slots.reserve(slots_in.size());
    wrap->slot_is_float.reserve(slots_in.size());
    for (const auto& t : slots_in) {
        art->arg_slots.push_back(TritonArgSlot{
            std::get<0>(t), std::get<1>(t), std::get<2>(t), std::get<3>(t)});
        wrap->slot_is_float.push_back(std::get<3>(t) ? 1u : 0u);
    }
    art->trailing_zero_pads = trailing_zero_pads;
    art->can_direct_cu_launch = can_direct_cu_launch && extractable && (art->plan != nullptr);
    art->cubin_bytes = static_cast<std::string>(cubin_bytes_py);
    art->is_verified_cubin = is_verified_cubin;
    art->compiled_write_only = compiled_write_only;
    art->compiled_sace = compiled_sace;

    wrap->artifact = std::move(art);
    wrap->compiled_obj = std::move(compiled_obj);
    wrap->last_py_bound_fn = fast_fn;
    return wrap;
}

// ============================================================================
// Thin Python Wrapper: TritonSessionProxy -> detail::prepare/finish_triton_session_dispatch
// ============================================================================
class PyTritonSessionProxy {
public:
    PyTritonSessionProxy(std::shared_ptr<PyCompiledTritonHandle> handle, py::object orig_run)
        : handle_(std::move(handle)), orig_run_(std::move(orig_run)) {}

    py::object call(py::args all_args) {
        PyObject* tup = all_args.ptr();
        const Py_ssize_t nargs = PyTuple_GET_SIZE(tup);
        if (nargs < 5 || !handle_ || !handle_->artifact) {
            return orig_run_(*all_args);
        }

        auto drv = detail::shared_default_driver_port();
        auto hook = detail::shared_default_hook_port();

        PyObject* s_obj = PyTuple_GET_ITEM(tup, 3);
        const uint64_t stream_h = (s_obj && s_obj != Py_None && PyLong_Check(s_obj))
                                      ? PyLong_AsUnsignedLongLongMask(s_obj)
                                      : 0ULL;
        const uint32_t g0 = static_cast<uint32_t>(PyLong_AsUnsignedLongLongMask(PyTuple_GET_ITEM(tup, 0)));
        const uint32_t g1 = static_cast<uint32_t>(PyLong_AsUnsignedLongLongMask(PyTuple_GET_ITEM(tup, 1)));
        const uint32_t g2 = static_cast<uint32_t>(PyLong_AsUnsignedLongLongMask(PyTuple_GET_ITEM(tup, 2)));
        const uint64_t orig_fn = PyLong_AsUnsignedLongLongMask(PyTuple_GET_ITEM(tup, 4));

        const std::vector<PackedKernelArg>* args_ptr = nullptr;
        auto& art = *handle_->artifact;
        if (art.plan && art.extractable && static_cast<size_t>(nargs - 5) >= art.sig_len) {
            const size_t user_base = static_cast<size_t>(nargs) - art.sig_len;
            if (handle_->extract_args_to_packed(tup, user_base, packed_scratch_)) {
                args_ptr = &packed_scratch_;
            }
        }

        LaunchDims dims{g0, g1, g2, art.block_x, 1u, 1u, art.smem_bytes};
        auto state = detail::prepare_triton_session_dispatch(
            art, dims, args_ptr, stream_h, orig_fn, *drv, hook.get(), region_cache_);

        const bool custom_timing = get_triton_session_config().custom_timing;
        auto invoke_with_timing = [&](PyObject* call_tuple) -> py::object {
            if (!custom_timing) {
                PyObject* r = PyObject_CallObject(orig_run_.ptr(), call_tuple);
                if (!r) throw py::error_already_set();
                return py::reinterpret_steal<py::object>(r);
            }
            void* stream_ptr = reinterpret_cast<void*>(static_cast<uintptr_t>(stream_h));
            uint64_t e0 = drv->event_create();
            uint64_t e1 = drv->event_create();
            if (e0) drv->event_record(e0, stream_ptr);
            PyObject* r = PyObject_CallObject(orig_run_.ptr(), call_tuple);
            if (e1) drv->event_record(e1, stream_ptr);
            record_triton_timing_pair(e0, e1, drv);
            if (!r) throw py::error_already_set();
            return py::reinterpret_steal<py::object>(r);
        };

        if (!state.session_active) {
            return invoke_with_timing(tup);
        }

        py::object res;
        try {
            if (state.target_fn == 0 || state.target_fn == orig_fn) {
                res = invoke_with_timing(tup);
            } else {
                PyObject* patched_tup = PyTuple_New(nargs);
                if (!patched_tup) throw py::error_already_set();
                for (Py_ssize_t i = 0; i < nargs; ++i) {
                    if (i == 4) {
                        PyTuple_SET_ITEM(patched_tup, i, PyLong_FromUnsignedLongLong(state.target_fn));
                    } else {
                        PyObject* item = PyTuple_GET_ITEM(tup, i);
                        Py_INCREF(item);
                        PyTuple_SET_ITEM(patched_tup, i, item);
                    }
                }
                try {
                    res = invoke_with_timing(patched_tup);
                } catch (...) {
                    Py_DECREF(patched_tup);
                    throw;
                }
                Py_DECREF(patched_tup);
            }
        } catch (...) {
            detail::finish_triton_session_dispatch(state, /*launched=*/false, stream_h, drv.get(), hook.get());
            throw;
        }
        detail::finish_triton_session_dispatch(state, /*launched=*/true, stream_h, drv.get(), hook.get());
        return res;
    }

private:
    std::shared_ptr<PyCompiledTritonHandle> handle_;
    py::object orig_run_;
    detail::TritonSessionRegionCache region_cache_;
    std::vector<PackedKernelArg> packed_scratch_;
};

// ============================================================================
// Thin Python Wrapper: TritonGuardRuntime (LRU Spec-Key Cache + TritonKernelRunner)
// ============================================================================
class PyTritonGuardRuntime {
public:
    explicit PyTritonGuardRuntime(size_t max_cache_entries = 2048)
        : max_cache_entries_(max_cache_entries > 0 ? max_cache_entries : 2048) {}

    size_t cache_size() const { return lru_list_.size(); }
    size_t cache_capacity() const { return max_cache_entries_; }

    void clear_cache() {
        lru_map_.clear();
        lru_list_.clear();
    }

    py::dict dispatch_stats() const { return dispatch_totals_to_dict(runner_.dispatch_stats()); }
    void reset_dispatch_stats() { runner_.reset_dispatch_stats(); }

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
                const uint64_t uv = static_cast<uint64_t>(sv);
                if (is_ce) {
                    append_u64(0x38ULL);
                    append_u64(uv);
                } else {
                    uint64_t flags = 0x30ULL;
                    if (sv == 1LL) flags |= 1ULL;
                    if ((uv & 15ULL) == 0ULL) flags |= 2ULL;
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
                    if (!s) {
                        PyErr_Clear();
                        return false;
                    }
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
        const Py_ssize_t nkw = PyDict_Size(kwargs_dict.ptr());
        append_u64(static_cast<uint64_t>(nkw));
        if (nkw > 0) {
            std::vector<std::pair<std::string, std::string>> kvs;
            kvs.reserve(static_cast<size_t>(nkw));
            PyObject* k = nullptr;
            PyObject* val = nullptr;
            Py_ssize_t pos = 0;
            while (PyDict_Next(kwargs_dict.ptr(), &pos, &k, &val)) {
                const char* ks = PyUnicode_AsUTF8(k);
                if (!ks) {
                    PyErr_Clear();
                    return false;
                }
                std::string vs;
                if (PyBool_Check(val)) {
                    vs = (val == Py_True) ? "B1" : "B0";
                } else if (PyLong_Check(val)) {
                    vs = "I" + std::to_string(PyLong_AsLongLong(val));
                    if (PyErr_Occurred()) {
                        PyErr_Clear();
                        return false;
                    }
                } else if (PyFloat_Check(val)) {
                    double d = PyFloat_AS_DOUBLE(val);
                    uint64_t u = 0;
                    std::memcpy(&u, &d, 8);
                    vs = "F" + std::to_string(u);
                } else if (PyUnicode_Check(val)) {
                    const char* s = PyUnicode_AsUTF8(val);
                    if (!s) {
                        PyErr_Clear();
                        return false;
                    }
                    vs = std::string("S") + s;
                } else if (val == Py_None) {
                    vs = "N";
                } else {
                    return false;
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

    std::shared_ptr<PyCompiledTritonHandle> lookup_handle(uint64_t jit_fn_id,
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
                    std::shared_ptr<PyCompiledTritonHandle> handle,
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

    bool prepare_direct_args(const std::shared_ptr<PyCompiledTritonHandle>& handle, py::tuple args_tup) {
        if (!handle || !handle->artifact) return false;
        const auto& art = *handle->artifact;
        if (!art.can_direct_cu_launch || !art.plan || art.ctx_sym_dptr == 0 || art.fast_fn == 0) return false;
        if (!handle->extract_args_to_packed(args_tup.ptr(), 0, packed_scratch_)) return false;
        return packed_scratch_.size() + art.trailing_zero_pads == art.plan->orig_param_count();
    }

    std::tuple<FaultReport, double, bool> launch_and_audit(
        const std::shared_ptr<PyCompiledTritonHandle>& handle,
        VmmArena& arena, uint32_t g0, uint32_t g1, uint32_t g2, py::tuple args_tup,
        uint64_t cycle_budget, bool lock_ref, bool record_timing, uint64_t stream_handle = 0) {
        if (!prepare_direct_args(handle, args_tup)) return {FaultReport{}, 0.0, false};
        auto& art = *handle->artifact;
        LaunchDims dims{g0, g1, g2, art.block_x, 1u, 1u, art.smem_bytes};
        auto [rep, kernel_ms] = runner_.launch_and_audit(
            art, arena, dims, packed_scratch_, cycle_budget, lock_ref, record_timing, stream_handle);
        if (stream_handle == 0 && handle->compiled_obj && !handle->compiled_obj.is_none() &&
            art.last_bound_fn != handle->last_py_bound_fn) {
            PyObject* fn_py = PyLong_FromUnsignedLongLong(art.last_bound_fn);
            if (fn_py) {
                PyObject_SetAttr(handle->compiled_obj.ptr(), g_intern_function, fn_py);
                Py_DECREF(fn_py);
                PyErr_Clear();
            }
            handle->last_py_bound_fn = art.last_bound_fn;
        }
        return {std::move(rep), kernel_ms, true};
    }

    std::pair<double, bool> launch_naked_direct(
        const std::shared_ptr<PyCompiledTritonHandle>& handle,
        uint32_t g0, uint32_t g1, uint32_t g2, py::tuple args_tup,
        bool record_timing, bool sync_after = true, uint64_t stream_handle = 0) {
        if (!handle || !handle->artifact || !handle->artifact->extractable || handle->artifact->fast_fn == 0 ||
            !handle->extract_args_to_packed(args_tup.ptr(), 0, packed_scratch_)) {
            return {0.0, false};
        }
        auto& art = *handle->artifact;
        LaunchDims dims{g0, g1, g2, art.block_x, 1u, 1u, art.smem_bytes};
        return {runner_.launch_naked_direct(art, dims, packed_scratch_, record_timing, sync_after, stream_handle), true};
    }

    std::pair<uint64_t, bool> launch_async_guarded(
        const std::shared_ptr<PyCompiledTritonHandle>& handle,
        VmmArena& arena, uint32_t g0, uint32_t g1, uint32_t g2, py::tuple args_tup,
        uint64_t cycle_budget, uint64_t stream_handle = 0) {
        if (!prepare_direct_args(handle, args_tup)) return {0ULL, false};
        auto& art = *handle->artifact;
        LaunchDims dims{g0, g1, g2, art.block_x, 1u, 1u, art.smem_bytes};
        return {runner_.launch_async_guarded(art, arena, dims, packed_scratch_, cycle_budget, stream_handle), true};
    }

    FaultReport audit_epoch_batch(VmmArena& arena,
                                  const std::vector<uint64_t>& dctx_slots,
                                  uint64_t stream_handle = 0) {
        return runner_.audit_epoch_batch(arena, dctx_slots, stream_handle);
    }

private:
    using LruNode = std::pair<std::string, std::shared_ptr<PyCompiledTritonHandle>>;
    size_t max_cache_entries_ = 2048;
    std::list<LruNode> lru_list_;
    std::unordered_map<std::string, std::list<LruNode>::iterator> lru_map_;
    std::string key_scratch_;
    std::vector<PackedKernelArg> packed_scratch_;
    TritonKernelRunner runner_;
};

// ============================================================================
// Thin Python Wrapper: CudaSandboxLauncher -> CudaKernelRunner
// ============================================================================
class PyCudaSandboxLauncher {
public:
    std::pair<double, bool> launch_naked(
        const std::shared_ptr<DriverModule>& mod, const std::string& entry_name,
        std::tuple<uint32_t, uint32_t, uint32_t> grid, std::tuple<uint32_t, uint32_t, uint32_t> block,
        uint32_t smem, py::object args_seq, uint64_t stream_handle = 0, bool record_timing = true) {
        if (!mod) throw std::runtime_error("CudaSandboxLauncher::launch_naked: null module");
        extract_cuda_args_packed(args_seq.ptr(), packed_scratch_);
        return runner_.launch_naked(*mod, entry_name, make_launch_dims(grid, block, smem),
                                    packed_scratch_, stream_handle, record_timing);
    }

    std::pair<FaultReport, double> launch_guarded(
        const std::shared_ptr<DriverModule>& mod, const std::string& entry_name,
        const RewrittenEntryPlan* plan, bool extra_param_abi, VmmArena& arena,
        std::tuple<uint32_t, uint32_t, uint32_t> grid, std::tuple<uint32_t, uint32_t, uint32_t> block,
        uint32_t smem, py::object args_seq, uint64_t cycle_budget, uint32_t stride_mask,
        bool lock_ref, uint64_t stream_handle = 0, bool record_timing = true) {
        if (!mod) throw std::runtime_error("CudaSandboxLauncher::launch_guarded: null module");
        extract_cuda_args_packed(args_seq.ptr(), packed_scratch_);
        return runner_.launch_guarded(*mod, entry_name, plan, extra_param_abi, arena,
                                      make_launch_dims(grid, block, smem), packed_scratch_,
                                      LaunchPolicy{cycle_budget, stride_mask}, lock_ref, stream_handle, record_timing);
    }

    uint64_t launch_async_guarded(
        const std::shared_ptr<DriverModule>& mod, const std::string& entry_name,
        const RewrittenEntryPlan* plan, bool extra_param_abi, VmmArena& arena,
        std::tuple<uint32_t, uint32_t, uint32_t> grid, std::tuple<uint32_t, uint32_t, uint32_t> block,
        uint32_t smem, py::object args_seq, uint64_t cycle_budget, uint32_t stride_mask,
        uint64_t stream_handle = 0) {
        if (!mod) throw std::runtime_error("CudaSandboxLauncher::launch_async_guarded: null module");
        extract_cuda_args_packed(args_seq.ptr(), packed_scratch_);
        return runner_.launch_async_guarded(*mod, entry_name, plan, extra_param_abi, arena,
                                            make_launch_dims(grid, block, smem), packed_scratch_,
                                            LaunchPolicy{cycle_budget, stride_mask}, stream_handle);
    }

    FaultReport audit_epoch_batch(VmmArena& arena, const std::vector<uint64_t>& dctx_slots, uint64_t stream_handle = 0) {
        return runner_.audit_epoch_batch(arena, dctx_slots, stream_handle);
    }

private:
    std::vector<PackedKernelArg> packed_scratch_;
    CudaKernelRunner runner_;
};

} // namespace

PYBIND11_MODULE(_kernelguard_cpp, m) {
    init_interned_py_keys();
    m.doc() = "KernelGuard C++17 PTX Static-Dynamic Rewriter, Pure-CPU LaunchPlanner & CUDA VMM Sandbox Runtime";

    // Constants (Single-Sourced from abi.hpp)
    m.attr("KG_MAX_REGIONS")             = KG_MAX_REGIONS;
    m.attr("KG_MAX_PARAMS")              = KG_MAX_PARAMS;
    m.attr("KG_DEFAULT_STRIDE_MASK")     = KG_DEFAULT_STRIDE_MASK;
    m.attr("KG_PERM_NONE")               = KG_PERM_NONE;
    m.attr("KG_PERM_READ")               = KG_PERM_READ;
    m.attr("KG_PERM_WRITE")              = KG_PERM_WRITE;
    m.attr("KG_PERM_RW")                 = KG_PERM_RW;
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

    py::enum_<EntryEmitMode>(m, "EntryEmitMode")
        .value("EagerMultiVersion", EntryEmitMode::EagerMultiVersion)
        .value("SingleFastOnly", EntryEmitMode::SingleFastOnly)
        .value("SingleWatchdogOnly", EntryEmitMode::SingleWatchdogOnly)
        .value("SingleCheckedOnly", EntryEmitMode::SingleCheckedOnly);

    py::enum_<DispatchTier>(m, "DispatchTier")
        .value("Fast", DispatchTier::Fast)
        .value("Watchdog", DispatchTier::Watchdog)
        .value("Checked", DispatchTier::Checked);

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
        .def_readonly("cached_va_slots", &VmmStats::cached_va_slots)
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
                             uint32_t check_stride_mask, const std::vector<uint64_t>& param_ptrs) {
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
        .def("set_global_u64", [](DriverModule& self, const std::string& sym, uint64_t val, uint64_t stream_handle) {
            self.set_global_u64(sym, val, reinterpret_cast<void*>(static_cast<uintptr_t>(stream_handle)));
        }, py::arg("sym_name"), py::arg("val"), py::arg("stream_handle") = 0)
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

    m.def("ipc_get_mem_handle", [](uint64_t dev_ptr) {
        return py::bytes(ipc_get_mem_handle(dev_ptr));
    }, py::arg("dev_ptr"));
    m.def("ipc_open_mem_handle", &ipc_open_mem_handle, py::arg("raw_handle"));
    m.def("ipc_close_mem_handle", &ipc_close_mem_handle, py::arg("dev_ptr"));

    m.def("check_cuda_context_health", []() {
        return detail::shared_default_driver_port()->synchronize_context();
    });
    m.def("get_module_global_ptr", [](uint64_t mod_handle, const std::string& sym_name) -> uint64_t {
        if (mod_handle == 0) return 0ULL;
        try {
            return detail::shared_default_driver_port()->module_get_global(mod_handle, sym_name);
        } catch (...) {
            return 0ULL;
        }
    }, py::arg("mod_handle"), py::arg("sym_name"));
    m.def("set_module_global_u64", [](uint64_t mod_handle, const std::string& sym_name,
                                      uint64_t val, uint64_t stream_handle) {
        detail::bump_sym_override_epoch();
        auto drv = detail::shared_default_driver_port();
        uint64_t dptr = drv->module_get_global(mod_handle, sym_name);
        drv->write_u64_async(dptr, val, reinterpret_cast<void*>(static_cast<uintptr_t>(stream_handle)));
    }, py::arg("mod_handle"), py::arg("sym_name"), py::arg("val"), py::arg("stream_handle") = 0);
    m.def("write_dev_u64_async", [](uint64_t dst_dev_ptr, uint64_t val, uint64_t stream_handle) {
        detail::shared_default_driver_port()->write_u64_async(
            dst_dev_ptr, val, reinterpret_cast<void*>(static_cast<uintptr_t>(stream_handle)));
    }, py::arg("dst_dev_ptr"), py::arg("val"), py::arg("stream_handle") = 0);
    m.def("is_stream_capturing", [](uint64_t stream_handle) -> bool {
        if (stream_handle == 0) return false;
        return detail::shared_default_driver_port()->is_stream_capturing(
            reinterpret_cast<void*>(static_cast<uintptr_t>(stream_handle)));
    }, py::arg("stream_handle") = 0);
    m.def("get_module_function", [](uint64_t mod_handle, const std::string& fn_name) -> uint64_t {
        if (mod_handle == 0) return 0ULL;
        try {
            return detail::shared_default_driver_port()->module_get_function(mod_handle, fn_name);
        } catch (...) {
            return 0ULL;
        }
    }, py::arg("mod_handle"), py::arg("fn_name"));
    m.def("detect_compute_arch", [](int device_ordinal) -> std::string {
        try {
            return std::to_string(detail::shared_default_driver_port()->detect_compute_arch(device_ordinal));
        } catch (...) {
            return "80";
        }
    }, py::arg("device_ordinal") = 0);
    m.def("make_cuda_dlpack_capsule", &make_cuda_dlpack_capsule,
          py::arg("data_ptr"), py::arg("shape"), py::arg("dtype_code"),
          py::arg("dtype_bits"), py::arg("device_id") = 0);

    m.def("load_verified_cubin_module", [](py::bytes cubin_bytes, const std::string& entry_name, uint32_t smem_bytes) {
        auto [mod, mod_h, fn] = load_verified_cubin_module(
            static_cast<std::string>(cubin_bytes), entry_name, smem_bytes);
        return py::make_tuple(std::move(mod), mod_h, fn);
    }, py::arg("cubin_bytes"), py::arg("entry_name"), py::arg("smem_bytes") = 0);

    // Unified C++ Session Hook Bridge (binds SessionHookPort directly — zero shallow wrapper)
    py::class_<SessionHookPort, std::shared_ptr<SessionHookPort>>(m, "SessionHookBridge")
        .def("is_attached", &SessionHookPort::is_attached)
        .def("is_enabled", &SessionHookPort::is_enabled)
        .def("set_enabled", &SessionHookPort::set_enabled, py::arg("enabled"))
        .def("is_session_active", &SessionHookPort::is_session_active)
        .def("is_circuit_broken", &SessionHookPort::is_circuit_broken)
        .def("set_sace_enabled", &SessionHookPort::set_sace_enabled, py::arg("enabled"))
        .def("set_allow_vprintf", &SessionHookPort::set_allow_vprintf, py::arg("enabled"))
        .def("set_vmm_alloc_mode", &SessionHookPort::set_vmm_alloc_mode, py::arg("enabled"))
        .def("set_slab_alloc_mode", &SessionHookPort::set_slab_alloc_mode,
             py::arg("enabled"), py::arg("max_suballoc_bytes") = 256ULL * 1024ULL)
        .def("set_canary_alloc_mode", &SessionHookPort::set_canary_alloc_mode, py::arg("enabled"))
        .def("set_capture_fatbins", &SessionHookPort::set_capture_fatbins, py::arg("enabled"))
        .def("set_allow_verified_cubin", &SessionHookPort::set_allow_verified_cubin,
             py::arg("allow"), py::arg("token") = 0)
        .def("begin_session", &SessionHookPort::begin_session,
             py::arg("cycle_budget"), py::arg("write_only"), py::arg("enable_sace"), py::arg("use_token") = true)
        .def("register_region", &SessionHookPort::register_region,
             py::arg("ptr"), py::arg("bytes"), py::arg("perms"),
             py::arg("name") = "", py::arg("is_ref") = false, py::arg("token") = 0)
        .def("alloc_ref_copy", &SessionHookPort::alloc_ref_copy,
             py::arg("src_ptr"), py::arg("bytes"), py::arg("name") = "", py::arg("token") = 0)
        .def("is_hw_locked_ref", &SessionHookPort::is_hw_locked_ref, py::arg("ptr"))
        .def("is_dedicated_vmm_ptr", &SessionHookPort::is_dedicated_vmm_ptr, py::arg("ptr"))
        .def("clear_regions", &SessionHookPort::clear_regions)
        .def("regions_epoch", &SessionHookPort::regions_epoch)
        .def("session_regions", &SessionHookPort::session_regions)
        .def("upload_triton_ctx", &SessionHookPort::upload_triton_ctx,
             py::arg("ctx"), py::arg("stream") = 0, py::arg("token") = 0)
        .def("audit_triton_ctx", &SessionHookPort::audit_triton_ctx,
             py::arg("dctx"), py::arg("stream") = 0)
        .def("record_observed_stream", &SessionHookPort::record_observed_stream, py::arg("stream"))
        .def("end_session", &SessionHookPort::end_session, py::arg("token") = 0)
        .def("last_fault_detail", &SessionHookPort::last_fault_detail)
        .def("session_cuda_stats", &SessionHookPort::session_cuda_stats)
        .def("intercepted_launch_count", &SessionHookPort::intercepted_launch_count)
        .def("rewritten_module_count", &SessionHookPort::rewritten_module_count)
        .def("check_canaries", [](SessionHookPort& p) {
            uint32_t checked = 0;
            uint32_t corrupted = p.check_canaries(&checked);
            return std::make_pair(corrupted, checked);
        })
        .def("clear_canaries", &SessionHookPort::clear_canaries)
        .def("dispatch_stats", [](const SessionHookPort& p) {
            DispatchTotals dt{};
            p.get_dispatch_stats(dt.fast, dt.watchdog, dt.checked, dt.precondition_misses);
            return dispatch_totals_to_dict(dt);
        })
        .def("reset_dispatch_stats", &SessionHookPort::reset_dispatch_stats)
        .def("enable_kernel_timing", &SessionHookPort::enable_kernel_timing, py::arg("enabled"))
        .def("reset_kernel_timing", &SessionHookPort::reset_kernel_timing)
        .def("consume_kernel_time_ms", [](SessionHookPort& p) {
            uint32_t cnt = 0;
            double ms = p.consume_kernel_time_ms(&cnt);
            return std::make_pair(ms, cnt);
        })
        .def("pluggable_malloc", &SessionHookPort::pluggable_malloc,
             py::arg("bytes"), py::arg("device") = 0, py::arg("stream") = 0)
        .def("pluggable_free", &SessionHookPort::pluggable_free,
             py::arg("ptr"), py::arg("bytes"), py::arg("device") = 0, py::arg("stream") = 0);

    m.def("connect_hook_bridge", &create_dlsym_session_hook_port, py::arg("explicit_so_path") = "");

    // Deep C++ Triton & CUDA Launcher bindings
    py::class_<PyCompiledTritonHandle, std::shared_ptr<PyCompiledTritonHandle>>(m, "CompiledTritonHandle")
        .def_property_readonly("mod_handle", [](const PyCompiledTritonHandle& h) { return h.artifact->mod_handle; })
        .def_property_readonly("ctx_sym_dptr", [](const PyCompiledTritonHandle& h) { return h.artifact->ctx_sym_dptr; })
        .def_property_readonly("fast_fn", [](const PyCompiledTritonHandle& h) { return h.artifact->fast_fn; })
        .def_property_readonly("checked_fn", [](const PyCompiledTritonHandle& h) { return h.artifact->checked_fn; })
        .def_property_readonly("wd_fn", [](const PyCompiledTritonHandle& h) { return h.artifact->wd_fn; })
        .def_property_readonly("block_x", [](const PyCompiledTritonHandle& h) { return h.artifact->block_x; })
        .def_property_readonly("smem_bytes", [](const PyCompiledTritonHandle& h) { return h.artifact->smem_bytes; })
        .def_property_readonly("can_direct_cu_launch", [](const PyCompiledTritonHandle& h) { return h.artifact->can_direct_cu_launch; })
        .def_property_readonly("compiled_write_only", [](const PyCompiledTritonHandle& h) { return h.artifact->compiled_write_only; })
        .def_property_readonly("compiled_sace", [](const PyCompiledTritonHandle& h) { return h.artifact->compiled_sace; })
        .def("prewarm_stream_clones", [](PyCompiledTritonHandle& self, size_t count) {
            return self.artifact->prewarm_stream_clones(count, detail::shared_default_hook_port().get());
        }, py::arg("count") = 1)
        .def("set_lazy_compile_cb", [](PyCompiledTritonHandle& self, py::object cb) {
            if (!cb || cb.is_none()) {
                self.artifact->lazy_compile_cb = nullptr;
                return;
            }
            const std::string default_entry = self.artifact->entry_name;
            self.artifact->lazy_compile_cb = [cb = std::move(cb), default_entry](
                                                 const std::string& variant) -> std::pair<std::string, std::string> {
                py::gil_scoped_acquire gil;
                py::object res = cb(variant);
                if (!res || res.is_none()) return {"", ""};
                if (py::isinstance<py::tuple>(res) && py::len(res) == 2) {
                    py::tuple tup = res.cast<py::tuple>();
                    return {tup[0].cast<std::string>(), tup[1].cast<std::string>()};
                }
                return {res.cast<std::string>(), default_entry};
            };
        });

    m.def("build_compiled_triton_handle", &build_compiled_triton_handle,
          py::arg("mod_handle"), py::arg("fast_fn"), py::arg("entry_name"),
          py::arg("block_x"), py::arg("smem_bytes"), py::arg("plan"),
          py::arg("sig_len"), py::arg("extractable"), py::arg("slots"),
          py::arg("trailing_zero_pads"), py::arg("can_direct_cu_launch"),
          py::arg("cubin_bytes") = py::bytes(), py::arg("is_verified_cubin") = false,
          py::arg("compiled_obj") = py::none(),
          py::arg("compiled_write_only") = false, py::arg("compiled_sace") = true);

    py::class_<PyTritonSessionProxy>(m, "TritonSessionProxy")
        .def(py::init<std::shared_ptr<PyCompiledTritonHandle>, py::object>(),
             py::arg("handle"), py::arg("orig_run"))
        .def("__call__", &PyTritonSessionProxy::call);

    py::class_<PyTritonGuardRuntime>(m, "TritonGuardRuntime")
        .def(py::init<size_t>(), py::arg("max_cache_entries") = 2048)
        .def_property_readonly("cache_size", &PyTritonGuardRuntime::cache_size)
        .def_property_readonly("cache_capacity", &PyTritonGuardRuntime::cache_capacity)
        .def("clear_cache", &PyTritonGuardRuntime::clear_cache)
        .def("lookup_handle", &PyTritonGuardRuntime::lookup_handle,
             py::arg("jit_fn_id"), py::arg("args"), py::arg("kwargs"), py::arg("constexpr_pos_mask") = 0)
        .def("put_handle", &PyTritonGuardRuntime::put_handle,
             py::arg("jit_fn_id"), py::arg("args"), py::arg("kwargs"),
             py::arg("handle"), py::arg("constexpr_pos_mask") = 0)
        .def("launch_and_audit", &PyTritonGuardRuntime::launch_and_audit,
             py::arg("handle"), py::arg("arena"), py::arg("g0"), py::arg("g1"), py::arg("g2"),
             py::arg("args"), py::arg("cycle_budget"), py::arg("lock_ref") = true,
             py::arg("record_timing") = false, py::arg("stream_handle") = 0)
        .def("launch_naked_direct", &PyTritonGuardRuntime::launch_naked_direct,
             py::arg("handle"), py::arg("g0"), py::arg("g1"), py::arg("g2"),
             py::arg("args"), py::arg("record_timing") = false,
             py::arg("sync_after") = true, py::arg("stream_handle") = 0)
        .def("launch_async_guarded", &PyTritonGuardRuntime::launch_async_guarded,
             py::arg("handle"), py::arg("arena"), py::arg("g0"), py::arg("g1"), py::arg("g2"),
             py::arg("args"), py::arg("cycle_budget"), py::arg("stream_handle") = 0)
        .def("audit_epoch_batch", &PyTritonGuardRuntime::audit_epoch_batch,
             py::arg("arena"), py::arg("dctx_slots"), py::arg("stream_handle") = 0)
        .def("dispatch_stats", &PyTritonGuardRuntime::dispatch_stats)
        .def("reset_dispatch_stats", &PyTritonGuardRuntime::reset_dispatch_stats);

    py::class_<PyCudaSandboxLauncher>(m, "CudaSandboxLauncher")
        .def(py::init<>())
        .def("launch_naked", &PyCudaSandboxLauncher::launch_naked,
             py::arg("module"), py::arg("entry_name"), py::arg("grid"), py::arg("block"),
             py::arg("shared_mem_bytes"), py::arg("args"),
             py::arg("stream_handle") = 0, py::arg("record_timing") = true)
        .def("launch_guarded", &PyCudaSandboxLauncher::launch_guarded,
             py::arg("module"), py::arg("entry_name"), py::arg("entry_plan"), py::arg("extra_param_abi"),
             py::arg("arena"), py::arg("grid"), py::arg("block"), py::arg("shared_mem_bytes"),
             py::arg("args"), py::arg("cycle_budget"), py::arg("stride_mask"),
             py::arg("lock_ref") = true, py::arg("stream_handle") = 0, py::arg("record_timing") = true)
        .def("launch_async_guarded", &PyCudaSandboxLauncher::launch_async_guarded,
             py::arg("module"), py::arg("entry_name"), py::arg("entry_plan"), py::arg("extra_param_abi"),
             py::arg("arena"), py::arg("grid"), py::arg("block"), py::arg("shared_mem_bytes"),
             py::arg("args"), py::arg("cycle_budget"), py::arg("stride_mask"), py::arg("stream_handle") = 0)
        .def("audit_epoch_batch", &PyCudaSandboxLauncher::audit_epoch_batch,
             py::arg("arena"), py::arg("dctx_slots"), py::arg("stream_handle") = 0);

    m.def("register_vmm_tensor_type", [](py::object tp) {
        if (PyType_Check(tp.ptr())) {
            g_vmm_tensor_type = reinterpret_cast<PyTypeObject*>(tp.ptr());
        }
    });
    m.def("set_triton_session_config", [](bool enabled, bool custom_timing, uint64_t cycle_budget,
                                          bool reset_launches, bool write_only, bool enable_sace) {
        set_triton_session_config(
            TritonSessionConfig{enabled, custom_timing, cycle_budget, write_only, enable_sace},
            reset_launches);
    }, py::arg("enabled"), py::arg("custom_timing") = false,
       py::arg("cycle_budget") = 20000000ULL, py::arg("reset_launches") = false,
       py::arg("write_only") = false, py::arg("enable_sace") = true);
    m.def("set_triton_session_token", &set_triton_session_token, py::arg("token") = 0ULL);
    m.def("set_triton_guard_active", &set_triton_guard_active, py::arg("active"));
    m.def("get_triton_session_launch_count", &get_triton_session_launch_count);
    m.def("get_cpp_dispatch_stats", []() { return dispatch_totals_to_dict(get_launcher_dispatch_stats()); });
    m.def("reset_cpp_dispatch_stats", &reset_launcher_dispatch_stats);
    m.def("record_dispatch_event", [](int tier, bool precond_miss) {
        DispatchTier dt = (tier == 1) ? DispatchTier::Watchdog
                                      : ((tier == 2) ? DispatchTier::Checked : DispatchTier::Fast);
        record_launcher_dispatch(dt, precond_miss);
    }, py::arg("tier"), py::arg("precond_miss") = false);
    m.def("record_dispatch_event", [](DispatchTier tier, bool precond_miss) {
        record_launcher_dispatch(tier, precond_miss);
    }, py::arg("tier"), py::arg("precond_miss") = false);
    m.def("reset_triton_timing", []() { reset_triton_timing_events(nullptr); });
    m.def("consume_triton_timing_ms", []() { return consume_triton_timing_events_ms(nullptr, nullptr); });
}
