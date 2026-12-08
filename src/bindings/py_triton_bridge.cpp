#include "py_triton_bridge.hpp"
#include "py_arg_marshal.hpp"

#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace py = pybind11;

namespace kernelguard {
namespace bindings {

// ============================================================================
// PyCompiledTritonHandle
// ============================================================================
PyCompiledTritonHandle::~PyCompiledTritonHandle() {
    if (artifact) {
        artifact->lazy_compile_cb = nullptr;
    }
}

bool PyCompiledTritonHandle::extract_args_to_packed(PyObject* args_tuple,
                                                    size_t base_offset,
                                                    std::vector<PackedKernelArg>& out_packed) const {
    if (!artifact) return false;
    return extract_triton_args(*artifact, slot_is_float, args_tuple, base_offset, out_packed);
}

size_t PyCompiledTritonHandle::prewarm_stream_clones(size_t count) {
    return artifact->prewarm_stream_clones(count, detail::shared_default_hook_port().get());
}

void PyCompiledTritonHandle::set_lazy_compile_cb(py::object cb) {
    if (!cb || cb.is_none()) {
        artifact->lazy_compile_cb = nullptr;
        return;
    }
    const std::string default_entry = artifact->entry_name;
    artifact->lazy_compile_cb = [cb = std::move(cb), default_entry](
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
}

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
// PyTritonSessionProxy
// ============================================================================
PyTritonSessionProxy::PyTritonSessionProxy(std::shared_ptr<PyCompiledTritonHandle> handle, py::object orig_run)
    : handle_(std::move(handle)), orig_run_(std::move(orig_run)) {}

py::object PyTritonSessionProxy::call(py::args all_args) {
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

    detail::TritonSessionDispatchRequest req;
    req.artifact = &art;
    req.dims = LaunchDims{g0, g1, g2, art.block_x, 1u, 1u, art.smem_bytes};
    req.args_opt = args_ptr;
    req.stream_handle = stream_h;
    req.orig_fn_override = orig_fn;
    req.drv = drv.get();
    req.hook = hook.get();
    req.region_cache = &region_cache_;
    auto state = detail::prepare_triton_session_dispatch(req);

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

// ============================================================================
// PyTritonGuardRuntime
// ============================================================================
PyTritonGuardRuntime::PyTritonGuardRuntime(size_t max_cache_entries)
    : max_cache_entries_(max_cache_entries > 0 ? max_cache_entries : 2048) {}

void PyTritonGuardRuntime::clear_cache() {
    lru_map_.clear();
    lru_list_.clear();
}

py::dict PyTritonGuardRuntime::dispatch_stats() const {
    return dispatch_totals_to_dict(runner_.dispatch_stats());
}

void PyTritonGuardRuntime::reset_dispatch_stats() {
    runner_.reset_dispatch_stats();
}

bool PyTritonGuardRuntime::build_spec_key(uint64_t jit_fn_id,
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
            PyObject* dt = PyObject_GetAttr(v, intern_dtype_key());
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

std::shared_ptr<PyCompiledTritonHandle> PyTritonGuardRuntime::lookup_handle(uint64_t jit_fn_id,
                                                                            py::tuple args_tup,
                                                                            py::dict kwargs_dict,
                                                                            uint64_t constexpr_pos_mask) {
    if (!build_spec_key(jit_fn_id, args_tup, kwargs_dict, constexpr_pos_mask, key_scratch_)) return nullptr;
    auto it = lru_map_.find(key_scratch_);
    if (it == lru_map_.end()) return nullptr;
    lru_list_.splice(lru_list_.begin(), lru_list_, it->second);
    return it->second->second;
}

void PyTritonGuardRuntime::put_handle(uint64_t jit_fn_id,
                                      py::tuple args_tup,
                                      py::dict kwargs_dict,
                                      std::shared_ptr<PyCompiledTritonHandle> handle,
                                      uint64_t constexpr_pos_mask) {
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

bool PyTritonGuardRuntime::prepare_direct_args(const std::shared_ptr<PyCompiledTritonHandle>& handle,
                                               py::tuple args_tup) {
    if (!handle || !handle->artifact) return false;
    const auto& art = *handle->artifact;
    if (!art.can_direct_cu_launch || !art.plan || art.ctx_sym_dptr == 0 || art.fast_fn == 0) return false;
    if (!handle->extract_args_to_packed(args_tup.ptr(), 0, packed_scratch_)) return false;
    return packed_scratch_.size() + art.trailing_zero_pads == art.plan->orig_param_count();
}

std::tuple<FaultReport, double, bool> PyTritonGuardRuntime::launch_and_audit(
    const std::shared_ptr<PyCompiledTritonHandle>& handle,
    VmmArena& arena,
    uint32_t g0,
    uint32_t g1,
    uint32_t g2,
    py::tuple args_tup,
    uint64_t cycle_budget,
    bool lock_ref,
    bool record_timing,
    uint64_t stream_handle) {
    if (!prepare_direct_args(handle, args_tup)) return {FaultReport{}, 0.0, false};
    auto& art = *handle->artifact;
    TritonLaunchOptions opts;
    opts.dims = LaunchDims{g0, g1, g2, art.block_x, 1u, 1u, art.smem_bytes};
    opts.cycle_budget = cycle_budget;
    opts.lock_ref = lock_ref;
    opts.record_timing = record_timing;
    opts.stream_handle = stream_handle;
    auto [rep, kernel_ms] = runner_.launch_and_audit(art, arena, packed_scratch_, opts);
    if (stream_handle == 0 && handle->compiled_obj && !handle->compiled_obj.is_none() &&
        art.last_bound_fn != handle->last_py_bound_fn) {
        PyObject* fn_py = PyLong_FromUnsignedLongLong(art.last_bound_fn);
        if (fn_py) {
            PyObject_SetAttr(handle->compiled_obj.ptr(), intern_function_key(), fn_py);
            Py_DECREF(fn_py);
            PyErr_Clear();
        }
        handle->last_py_bound_fn = art.last_bound_fn;
    }
    return {std::move(rep), kernel_ms, true};
}

std::pair<double, bool> PyTritonGuardRuntime::launch_naked_direct(
    const std::shared_ptr<PyCompiledTritonHandle>& handle,
    uint32_t g0,
    uint32_t g1,
    uint32_t g2,
    py::tuple args_tup,
    bool record_timing,
    bool sync_after,
    uint64_t stream_handle) {
    if (!handle || !handle->artifact || !handle->artifact->extractable || handle->artifact->fast_fn == 0 ||
        !handle->extract_args_to_packed(args_tup.ptr(), 0, packed_scratch_)) {
        return {0.0, false};
    }
    auto& art = *handle->artifact;
    TritonLaunchOptions opts;
    opts.dims = LaunchDims{g0, g1, g2, art.block_x, 1u, 1u, art.smem_bytes};
    opts.record_timing = record_timing;
    opts.sync_after = sync_after;
    opts.stream_handle = stream_handle;
    return {runner_.launch_naked_direct(art, packed_scratch_, opts), true};
}

std::pair<uint64_t, bool> PyTritonGuardRuntime::launch_async_guarded(
    const std::shared_ptr<PyCompiledTritonHandle>& handle,
    VmmArena& arena,
    uint32_t g0,
    uint32_t g1,
    uint32_t g2,
    py::tuple args_tup,
    uint64_t cycle_budget,
    uint64_t stream_handle) {
    if (!prepare_direct_args(handle, args_tup)) return {0ULL, false};
    auto& art = *handle->artifact;
    TritonLaunchOptions opts;
    opts.dims = LaunchDims{g0, g1, g2, art.block_x, 1u, 1u, art.smem_bytes};
    opts.cycle_budget = cycle_budget;
    opts.stream_handle = stream_handle;
    return {runner_.launch_async_guarded(art, arena, packed_scratch_, opts), true};
}

FaultReport PyTritonGuardRuntime::audit_epoch_batch(VmmArena& arena,
                                                    const std::vector<uint64_t>& dctx_slots,
                                                    uint64_t stream_handle) {
    return runner_.audit_epoch_batch(arena, dctx_slots, stream_handle);
}

// ============================================================================
// PyCudaSandboxLauncher
// ============================================================================
std::pair<double, bool> PyCudaSandboxLauncher::launch_naked(
    const std::shared_ptr<DriverModule>& mod,
    const std::string& entry_name,
    std::tuple<uint32_t, uint32_t, uint32_t> grid,
    std::tuple<uint32_t, uint32_t, uint32_t> block,
    uint32_t smem,
    py::object args_seq,
    uint64_t stream_handle,
    bool record_timing) {
    if (!mod) throw std::runtime_error("CudaSandboxLauncher::launch_naked: null module");
    extract_cuda_args(args_seq.ptr(), packed_scratch_);
    CudaLaunchOptions opts;
    opts.dims = make_launch_dims(grid, block, smem);
    opts.stream_handle = stream_handle;
    opts.record_timing = record_timing;
    return runner_.launch_naked(*mod, entry_name, packed_scratch_, opts);
}

std::pair<FaultReport, double> PyCudaSandboxLauncher::launch_guarded(
    const std::shared_ptr<DriverModule>& mod,
    const std::string& entry_name,
    const RewrittenEntryPlan* plan,
    bool extra_param_abi,
    VmmArena& arena,
    std::tuple<uint32_t, uint32_t, uint32_t> grid,
    std::tuple<uint32_t, uint32_t, uint32_t> block,
    uint32_t smem,
    py::object args_seq,
    uint64_t cycle_budget,
    uint32_t stride_mask,
    bool lock_ref,
    uint64_t stream_handle,
    bool record_timing) {
    if (!mod) throw std::runtime_error("CudaSandboxLauncher::launch_guarded: null module");
    extract_cuda_args(args_seq.ptr(), packed_scratch_);
    CudaLaunchOptions opts;
    opts.plan = plan;
    opts.extra_param_abi = extra_param_abi;
    opts.dims = make_launch_dims(grid, block, smem);
    opts.policy = LaunchPolicy{cycle_budget, stride_mask};
    opts.lock_ref = lock_ref;
    opts.stream_handle = stream_handle;
    opts.record_timing = record_timing;
    return runner_.launch_guarded(*mod, entry_name, arena, packed_scratch_, opts);
}

uint64_t PyCudaSandboxLauncher::launch_async_guarded(
    const std::shared_ptr<DriverModule>& mod,
    const std::string& entry_name,
    const RewrittenEntryPlan* plan,
    bool extra_param_abi,
    VmmArena& arena,
    std::tuple<uint32_t, uint32_t, uint32_t> grid,
    std::tuple<uint32_t, uint32_t, uint32_t> block,
    uint32_t smem,
    py::object args_seq,
    uint64_t cycle_budget,
    uint32_t stride_mask,
    uint64_t stream_handle) {
    if (!mod) throw std::runtime_error("CudaSandboxLauncher::launch_async_guarded: null module");
    extract_cuda_args(args_seq.ptr(), packed_scratch_);
    CudaLaunchOptions opts;
    opts.plan = plan;
    opts.extra_param_abi = extra_param_abi;
    opts.dims = make_launch_dims(grid, block, smem);
    opts.policy = LaunchPolicy{cycle_budget, stride_mask};
    opts.stream_handle = stream_handle;
    return runner_.launch_async_guarded(*mod, entry_name, arena, packed_scratch_, opts);
}

FaultReport PyCudaSandboxLauncher::audit_epoch_batch(VmmArena& arena,
                                                     const std::vector<uint64_t>& dctx_slots,
                                                     uint64_t stream_handle) {
    return runner_.audit_epoch_batch(arena, dctx_slots, stream_handle);
}

} // namespace bindings
} // namespace kernelguard
