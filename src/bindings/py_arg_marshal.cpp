#include "py_arg_marshal.hpp"

#include "kernelguard/vmm_arena.hpp"

#include <cstring>
#include <stdexcept>

namespace py = pybind11;

namespace kernelguard {
namespace bindings {

namespace {

// Standard DLPack v0.8 ABI layout (zero libtorch ABI coupling).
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

PyObject* g_intern_data_ptr = nullptr;
PyObject* g_intern_alloc = nullptr;
PyObject* g_intern_dtype = nullptr;
PyObject* g_intern_function = nullptr;
PyTypeObject* g_vmm_tensor_type = nullptr;

struct PyRef {
    PyObject* p = nullptr;
    explicit PyRef(PyObject* obj) : p(obj) {}
    ~PyRef() { Py_XDECREF(p); }
    PyRef(const PyRef&) = delete;
    PyRef& operator=(const PyRef&) = delete;
};

} // namespace

void init_interned_py_keys() {
    if (!g_intern_data_ptr) g_intern_data_ptr = PyUnicode_InternFromString("data_ptr");
    if (!g_intern_alloc)    g_intern_alloc    = PyUnicode_InternFromString("alloc");
    if (!g_intern_dtype)    g_intern_dtype    = PyUnicode_InternFromString("dtype");
    if (!g_intern_function) g_intern_function = PyUnicode_InternFromString("function");
}

void register_vmm_tensor_type(py::object tp) {
    if (PyType_Check(tp.ptr())) {
        g_vmm_tensor_type = reinterpret_cast<PyTypeObject*>(tp.ptr());
    }
}

PyObject* intern_dtype_key() {
    return g_intern_dtype;
}

PyObject* intern_function_key() {
    return g_intern_function;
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

void extract_cuda_args(PyObject* args_obj, std::vector<PackedKernelArg>& out_args) {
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
            out_args[static_cast<size_t>(i)] =
                PackedKernelArg{static_cast<uint32_t>(PyLong_AsUnsignedLongLongMask(obj)), 4u, false};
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

bool extract_triton_args(const TritonKernelArtifact& artifact,
                         const std::vector<uint8_t>& slot_is_float,
                         PyObject* args_tuple,
                         size_t base_offset,
                         std::vector<PackedKernelArg>& out_packed) {
    if (!artifact.extractable || !args_tuple || !PyTuple_Check(args_tuple)) return false;
    const Py_ssize_t tup_len = PyTuple_GET_SIZE(args_tuple);
    const size_t n = artifact.arg_slots.size();
    out_packed.resize(n);

    for (size_t i = 0; i < n; ++i) {
        const auto& sl = artifact.arg_slots[i];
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

} // namespace bindings
} // namespace kernelguard
