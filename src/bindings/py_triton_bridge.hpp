#pragma once

#include "kernelguard/abi.hpp"
#include "kernelguard/kernel_launcher.hpp"
#include "kernelguard/ptx_rewriter.hpp"
#include "kernelguard/vmm_arena.hpp"
#include "triton_runtime_internal.hpp"

#include <pybind11/pybind11.h>

#include <cstddef>
#include <cstdint>
#include <list>
#include <memory>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#if defined(__GNUC__) || defined(__clang__)
#define KG_PYBIND_HIDDEN __attribute__((visibility("hidden")))
#else
#define KG_PYBIND_HIDDEN
#endif

namespace kernelguard {
namespace bindings {

// Thin Python Wrapper: CompiledTritonHandle -> TritonKernelArtifact
struct KG_PYBIND_HIDDEN PyCompiledTritonHandle {
    std::shared_ptr<TritonKernelArtifact> artifact;
    pybind11::object compiled_obj; // Keep Triton CompiledKernel alive so GC never unloads mod_handle!
    std::vector<uint8_t> slot_is_float;
    uint64_t last_py_bound_fn = 0;

    ~PyCompiledTritonHandle();

    bool extract_args_to_packed(PyObject* args_tuple,
                                size_t base_offset,
                                std::vector<PackedKernelArg>& out_packed) const;
    size_t prewarm_stream_clones(size_t count);
    void set_lazy_compile_cb(pybind11::object cb);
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
    pybind11::bytes cubin_bytes_py,
    bool is_verified_cubin,
    pybind11::object compiled_obj,
    bool compiled_write_only,
    bool compiled_sace);

// Thin Python Wrapper: TritonSessionProxy -> detail::prepare/finish_triton_session_dispatch
class KG_PYBIND_HIDDEN PyTritonSessionProxy {
public:
    PyTritonSessionProxy(std::shared_ptr<PyCompiledTritonHandle> handle, pybind11::object orig_run);

    pybind11::object call(pybind11::args all_args);

private:
    std::shared_ptr<PyCompiledTritonHandle> handle_;
    pybind11::object orig_run_;
    detail::TritonSessionRegionCache region_cache_;
    std::vector<PackedKernelArg> packed_scratch_;
};

// Thin Python Wrapper: TritonGuardRuntime (LRU Spec-Key Cache + TritonKernelRunner)
class KG_PYBIND_HIDDEN PyTritonGuardRuntime {
public:
    explicit PyTritonGuardRuntime(size_t max_cache_entries = 2048);

    size_t cache_size() const { return lru_list_.size(); }
    size_t cache_capacity() const { return max_cache_entries_; }

    void clear_cache();
    pybind11::dict dispatch_stats() const;
    void reset_dispatch_stats();

    static bool build_spec_key(uint64_t jit_fn_id,
                               pybind11::tuple args_tup,
                               pybind11::dict kwargs_dict,
                               uint64_t constexpr_pos_mask,
                               std::string& out_key);

    std::shared_ptr<PyCompiledTritonHandle> lookup_handle(uint64_t jit_fn_id,
                                                          pybind11::tuple args_tup,
                                                          pybind11::dict kwargs_dict,
                                                          uint64_t constexpr_pos_mask = 0);

    void put_handle(uint64_t jit_fn_id,
                    pybind11::tuple args_tup,
                    pybind11::dict kwargs_dict,
                    std::shared_ptr<PyCompiledTritonHandle> handle,
                    uint64_t constexpr_pos_mask = 0);

    bool prepare_direct_args(const std::shared_ptr<PyCompiledTritonHandle>& handle, pybind11::tuple args_tup);

    std::tuple<FaultReport, double, bool> launch_and_audit(
        const std::shared_ptr<PyCompiledTritonHandle>& handle,
        VmmArena& arena,
        uint32_t g0,
        uint32_t g1,
        uint32_t g2,
        pybind11::tuple args_tup,
        uint64_t cycle_budget,
        bool lock_ref,
        bool record_timing,
        uint64_t stream_handle = 0);

    std::pair<double, bool> launch_naked_direct(
        const std::shared_ptr<PyCompiledTritonHandle>& handle,
        uint32_t g0,
        uint32_t g1,
        uint32_t g2,
        pybind11::tuple args_tup,
        bool record_timing,
        bool sync_after = true,
        uint64_t stream_handle = 0);

    std::pair<uint64_t, bool> launch_async_guarded(
        const std::shared_ptr<PyCompiledTritonHandle>& handle,
        VmmArena& arena,
        uint32_t g0,
        uint32_t g1,
        uint32_t g2,
        pybind11::tuple args_tup,
        uint64_t cycle_budget,
        uint64_t stream_handle = 0);

    FaultReport audit_epoch_batch(VmmArena& arena,
                                  const std::vector<uint64_t>& dctx_slots,
                                  uint64_t stream_handle = 0);

private:
    using LruNode = std::pair<std::string, std::shared_ptr<PyCompiledTritonHandle>>;
    size_t max_cache_entries_ = 2048;
    std::list<LruNode> lru_list_;
    std::unordered_map<std::string, std::list<LruNode>::iterator> lru_map_;
    std::string key_scratch_;
    std::vector<PackedKernelArg> packed_scratch_;
    TritonKernelRunner runner_;
};

// Thin Python Wrapper: CudaSandboxLauncher -> CudaKernelRunner
class KG_PYBIND_HIDDEN PyCudaSandboxLauncher {
public:
    std::pair<double, bool> launch_naked(
        const std::shared_ptr<DriverModule>& mod,
        const std::string& entry_name,
        std::tuple<uint32_t, uint32_t, uint32_t> grid,
        std::tuple<uint32_t, uint32_t, uint32_t> block,
        uint32_t smem,
        pybind11::object args_seq,
        uint64_t stream_handle = 0,
        bool record_timing = true);

    std::pair<FaultReport, double> launch_guarded(
        const std::shared_ptr<DriverModule>& mod,
        const std::string& entry_name,
        const RewrittenEntryPlan* plan,
        bool extra_param_abi,
        VmmArena& arena,
        std::tuple<uint32_t, uint32_t, uint32_t> grid,
        std::tuple<uint32_t, uint32_t, uint32_t> block,
        uint32_t smem,
        pybind11::object args_seq,
        uint64_t cycle_budget,
        uint32_t stride_mask,
        bool lock_ref,
        uint64_t stream_handle = 0,
        bool record_timing = true);

    uint64_t launch_async_guarded(
        const std::shared_ptr<DriverModule>& mod,
        const std::string& entry_name,
        const RewrittenEntryPlan* plan,
        bool extra_param_abi,
        VmmArena& arena,
        std::tuple<uint32_t, uint32_t, uint32_t> grid,
        std::tuple<uint32_t, uint32_t, uint32_t> block,
        uint32_t smem,
        pybind11::object args_seq,
        uint64_t cycle_budget,
        uint32_t stride_mask,
        uint64_t stream_handle = 0);

    FaultReport audit_epoch_batch(VmmArena& arena,
                                  const std::vector<uint64_t>& dctx_slots,
                                  uint64_t stream_handle = 0);

private:
    std::vector<PackedKernelArg> packed_scratch_;
    CudaKernelRunner runner_;
};

} // namespace bindings
} // namespace kernelguard
