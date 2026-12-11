#pragma once

#include "kernelguard/abi.hpp"
#include "kernelguard/cuda_driver_port.hpp"
#include "kernelguard/ptx_rewriter.hpp"
#include "kernelguard/vmm_arena.hpp"

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

namespace kernelguard {

class SandboxRuntime;

namespace detail {
struct AtomicDispatchCounters;
struct TritonSessionRegionCache;
struct TritonArtifactAccess;
} // namespace detail

// Real two-adapter seam connecting launchers & Python control plane to either:
//   (1) live LD_PRELOAD `libkernelguard_hook.so` (`DlSymSessionHookAdapter`), or
//   (2) an in-process `SandboxRuntime&` (`DirectRuntimeHookAdapter`) for CPU tests.
class SessionHookPort {
public:
    virtual ~SessionHookPort() = default;

    virtual bool is_attached() const = 0;
    virtual bool is_enabled() const = 0;
    virtual void set_enabled(bool enabled) = 0;
    virtual bool is_session_active() const = 0;
    virtual bool is_circuit_broken() const = 0;
    virtual void set_sace_enabled(bool enabled) = 0;
    virtual void set_allow_vprintf(bool enabled) = 0;
    virtual void set_vmm_alloc_mode(bool enabled) = 0;
    virtual void set_slab_alloc_mode(bool enabled, size_t max_suballoc_bytes) = 0;
    virtual void set_canary_alloc_mode(bool enabled) = 0;
    virtual void set_capture_fatbins(bool enabled) = 0;
    virtual void set_allow_verified_cubin(bool allow, uint64_t session_token = 0) = 0;

    virtual uint64_t begin_session(uint64_t cycle_budget, bool write_only, bool enable_sace, bool use_token = true) = 0;
    virtual uint64_t register_region(uint64_t ptr,
                                     size_t bytes,
                                     uint32_t perms,
                                     const std::string& name,
                                     bool is_ref,
                                     uint64_t session_token = 0) = 0;
    virtual uint64_t alloc_ref_copy(uint64_t src_ptr,
                                    size_t bytes,
                                    const std::string& name,
                                    uint64_t session_token = 0) = 0;
    virtual bool is_hw_locked_ref(uint64_t ptr) const = 0;
    virtual bool is_dedicated_vmm_ptr(uint64_t ptr) const = 0;
    virtual void clear_regions() = 0;

    virtual uint64_t regions_epoch() const = 0;
    virtual RegionSnapshot session_regions() const = 0;
    virtual uint64_t upload_triton_ctx(const KernelGuardCtx& ctx,
                                       uint64_t stream_handle,
                                       uint64_t session_token = 0) = 0;
    virtual void audit_triton_ctx(uint64_t dctx, uint64_t stream_handle = 0) = 0;
    virtual void record_observed_stream(uint64_t stream_handle) = 0;

    virtual FaultReport end_session(uint64_t session_token = 0) = 0;
    virtual std::string last_fault_detail() const = 0;
    virtual RewriteStats session_cuda_stats() const = 0;
    virtual uint64_t intercepted_launch_count() const = 0;
    virtual uint64_t rewritten_module_count() const = 0;

    virtual uint32_t check_canaries(uint32_t* out_checked_blocks = nullptr) = 0;
    virtual void clear_canaries() = 0;

    virtual void get_dispatch_stats(uint64_t& fast, uint64_t& wd, uint64_t& checked, uint64_t& misses) const = 0;
    virtual void reset_dispatch_stats() = 0;

    virtual void enable_kernel_timing(bool enabled) = 0;
    virtual void reset_kernel_timing() = 0;
    virtual double consume_kernel_time_ms(uint32_t* out_launch_count = nullptr) = 0;

    virtual uint64_t pluggable_malloc(size_t bytes, int device = 0, uint64_t stream_handle = 0) = 0;
    virtual void pluggable_free(uint64_t ptr, size_t bytes, int device = 0, uint64_t stream_handle = 0) = 0;
};

// Connects to LD_PRELOAD `libkernelguard_hook.so` (or loads `explicit_so_path` with RTLD_GLOBAL).
// Test-only DirectRuntimeHookAdapter is isolated under tests/support/.
std::shared_ptr<SessionHookPort> create_dlsym_session_hook_port(const std::string& explicit_so_path = "");

// Lightweight Driver API module/kernel wrapper backed strictly by CudaDriverPort (zero <cuda.h>).
class DriverModule {
public:
    explicit DriverModule(uint64_t mod_handle, std::shared_ptr<CudaDriverPort> drv);
    ~DriverModule();

    DriverModule(const DriverModule&) = delete;
    DriverModule& operator=(const DriverModule&) = delete;

    static std::shared_ptr<DriverModule> load_data(const std::string& image_bytes,
                                                   std::shared_ptr<CudaDriverPort> drv = nullptr);

    uint64_t handle() const { return mod_; }
    uint64_t get_cached_function(const std::string& func_name);
    uint64_t get_cached_global(const std::string& sym_name);
    void set_global_u64(const std::string& sym_name, uint64_t val, void* stream = nullptr);

    void launch(const std::string& func_name,
                std::tuple<uint32_t, uint32_t, uint32_t> grid,
                std::tuple<uint32_t, uint32_t, uint32_t> block,
                uint32_t shared_mem_bytes,
                uint64_t stream_handle,
                const std::vector<std::pair<std::string, uint64_t>>& args);

    CudaDriverPort& driver() { return *drv_; }

private:
    uint64_t mod_ = 0;
    std::shared_ptr<CudaDriverPort> drv_;
    std::unordered_map<std::string, uint64_t> fn_cache_;
    std::unordered_map<std::string, uint64_t> global_cache_;
};

// Stack-friendly packed argument passed from thin Python/C++ adapters into pure-C++ launchers.
struct PackedKernelArg {
    uint64_t bits = 0;
    uint8_t byte_width = 8; // 1, 2, 4, or 8
    bool is_ptr = false;
};

struct CudaLaunchOptions {
    const RewrittenEntryPlan* plan = nullptr;
    bool extra_param_abi = true;
    LaunchDims dims{};
    LaunchPolicy policy{};
    bool lock_ref = true;
    uint64_t stream_handle = 0;
    bool record_timing = true;
};

struct TritonLaunchOptions {
    LaunchDims dims{};
    uint64_t cycle_budget = KG_DEFAULT_CYCLE_BUDGET;
    bool lock_ref = true;
    bool record_timing = false;
    bool sync_after = true;
    uint64_t stream_handle = 0;
};

// Process-wide unified C++ dispatch & Triton timing telemetry (replaces fragmented globals).
void record_launcher_dispatch(DispatchTier tier, bool precond_miss = false);
DispatchTotals get_launcher_dispatch_stats();
void reset_launcher_dispatch_stats();

void reset_triton_timing_events(CudaDriverPort* drv = nullptr);
double consume_triton_timing_events_ms(CudaDriverPort* drv = nullptr, uint32_t* out_count = nullptr);
void record_triton_timing_pair(uint64_t ev0, uint64_t ev1, std::shared_ptr<CudaDriverPort> drv);

// Session-wide Triton execution flags (shared by TritonKernelRunner & ModelNew sessions).
struct TritonSessionConfig {
    bool enabled = false;
    bool custom_timing = false;
    uint64_t cycle_budget = KG_DEFAULT_CYCLE_BUDGET;
    bool write_only = false;
    bool enable_sace = true;
};

void set_triton_session_config(const TritonSessionConfig& cfg, bool reset_launches = false);
TritonSessionConfig get_triton_session_config();
void set_triton_session_token(uint64_t token);
uint64_t get_triton_session_token();
void set_triton_guard_active(bool active);
bool is_triton_guard_active();
uint64_t get_triton_session_launch_count();
void note_triton_session_launch();

// Pure-C++ guarded CUDA kernel runner backed by CudaDriverPort + VmmArena (100% CPU-testable).
class CudaKernelRunner {
public:
    explicit CudaKernelRunner(std::shared_ptr<CudaDriverPort> driver = nullptr);
    ~CudaKernelRunner();

    CudaKernelRunner(const CudaKernelRunner&) = delete;
    CudaKernelRunner& operator=(const CudaKernelRunner&) = delete;

    std::pair<double, bool> launch_naked(DriverModule& mod,
                                         const std::string& entry_name,
                                         const std::vector<PackedKernelArg>& args,
                                         const CudaLaunchOptions& opts = {});

    std::pair<FaultReport, double> launch_guarded(DriverModule& mod,
                                                  const std::string& entry_name,
                                                  VmmArena& arena,
                                                  const std::vector<PackedKernelArg>& args,
                                                  const CudaLaunchOptions& opts = {});

    uint64_t launch_async_guarded(DriverModule& mod,
                                  const std::string& entry_name,
                                  VmmArena& arena,
                                  const std::vector<PackedKernelArg>& args,
                                  const CudaLaunchOptions& opts = {});

    FaultReport audit_epoch_batch(VmmArena& arena,
                                  const std::vector<uint64_t>& dctx_slots,
                                  uint64_t stream_handle = 0);

private:
    void ensure_resources();
    std::shared_ptr<CudaDriverPort> driver_;
    uint64_t ev0_ = 0;
    uint64_t ev1_ = 0;
    KernelGuardCtx* pinned_hdr_ = nullptr;
};

// Descriptor for how one Triton PTX `.param` maps to positional launch arguments.
struct TritonArgSlot {
    size_t arg_idx = 0;
    bool is_ptr = false;
    uint8_t byte_width = 8;
    bool is_signed = false;
};

// Pure-C++ compiled Triton artifact with per-stream ConstSymbol clones and on-demand lazy fallback.
class TritonKernelArtifact {
public:
    // Callback invoked on Stage-1 Lazy precondition miss to compile "watchdog" or "checked" cubin.
    // Returns {cubin_bytes, entry_symbol_name}.
    using LazyCompileFn = std::function<std::pair<std::string, std::string>(const std::string& variant)>;

    explicit TritonKernelArtifact(std::shared_ptr<CudaDriverPort> driver = nullptr);
    ~TritonKernelArtifact();

    TritonKernelArtifact(const TritonKernelArtifact&) = delete;
    TritonKernelArtifact& operator=(const TritonKernelArtifact&) = delete;

    uint64_t mod_handle = 0;
    uint64_t ctx_sym_dptr = 0;
    uint64_t fast_fn = 0;
    uint64_t wd_fn = 0;
    uint64_t checked_fn = 0;
    uint64_t last_bound_fn = 0;
    uint64_t last_ctx_written = 0;
    std::string entry_name;
    uint32_t block_x = 128;
    uint32_t smem_bytes = 0;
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
    LazyCompileFn lazy_compile_cb;

    void resolve_module_symbols();
    size_t prewarm_stream_clones(size_t count, SessionHookPort* hook = nullptr);

    struct StreamTarget {
        uint64_t fast_fn = 0;
        uint64_t wd_fn = 0;
        uint64_t checked_fn = 0;
        uint64_t ctx_sym_dptr = 0;
        uint64_t* last_ctx_written = nullptr;
        uint64_t* last_bound_fn = nullptr;
    };

    StreamTarget resolve_stream_target(uint64_t stream_handle, SessionHookPort* hook = nullptr);
    bool ensure_lazy_variant(bool need_checked, bool need_watchdog, SessionHookPort* hook = nullptr);
    uint64_t select_target_entry(const StreamTarget& st,
                                 bool need_checked,
                                 bool need_watchdog,
                                 SessionHookPort* hook = nullptr);

private:
    friend struct detail::TritonArtifactAccess;

    struct StreamCloneEntry {
        uint64_t mod_handle = 0;
        uint64_t ctx_sym_dptr = 0;
        uint64_t fast_fn = 0;
        uint64_t wd_fn = 0;
        uint64_t checked_fn = 0;
        uint64_t last_ctx_written = 0;
        uint64_t last_bound_fn = 0;
        uint64_t bound_stream = 0;
        uint64_t last_sym_epoch = 0;
        uint64_t last_use_tick = 0;
        uint64_t last_launch_ev = 0;
        bool pinned_for_graph = false;
        uint32_t active_launchers = 0;
    };

    struct LazyVariantModule {
        std::shared_ptr<DriverModule> mod;
        uint64_t fn = 0;
        uint64_t ctx_sym_dptr = 0;
        uint64_t last_ctx_written = 0;
    };

    struct LazyStreamInstance {
        std::shared_ptr<DriverModule> mod;
        uint64_t fn = 0;
        uint64_t sym = 0;
        uint64_t last_ctx_written = 0;
        bool pinned_for_graph = false;
    };

    StreamCloneEntry load_clone_unlocked(SessionHookPort* hook);

    std::shared_ptr<CudaDriverPort> driver_;
    std::mutex clone_mu_;
    // Pointer-stable per-clone storage (StreamTarget holds pointers to last_ctx_written/last_bound_fn).
    std::deque<StreamCloneEntry> clones_;
    std::unordered_map<uint64_t, size_t> stream_to_clone_;
    bool has_primary_stream_ = false;
    uint64_t primary_stream_ = 0;
    bool primary_pinned_for_graph_ = false;
    uint64_t primary_sym_epoch_ = 0;
    uint64_t use_clock_ = 0;
    LazyVariantModule lazy_wd_;
    LazyVariantModule lazy_checked_;
    std::string lazy_wd_cubin_;
    std::string lazy_wd_entry_;
    std::string lazy_chk_cubin_;
    std::string lazy_chk_entry_;
    std::unordered_map<uint64_t, LazyStreamInstance> lazy_wd_by_stream_;
    std::unordered_map<uint64_t, LazyStreamInstance> lazy_chk_by_stream_;
};

// Pure-C++ Triton guarded launcher backed by CudaDriverPort + SessionHookPort (100% CPU-testable).
class TritonKernelRunner {
public:
    explicit TritonKernelRunner(std::shared_ptr<CudaDriverPort> driver = nullptr,
                                std::shared_ptr<SessionHookPort> hook = nullptr);
    ~TritonKernelRunner();

    TritonKernelRunner(const TritonKernelRunner&) = delete;
    TritonKernelRunner& operator=(const TritonKernelRunner&) = delete;

    // Launch inside an active ModelNew session (returns true if handled directly via C++).
    bool launch_in_session(TritonKernelArtifact& artifact,
                           const LaunchDims& dims,
                           const std::vector<PackedKernelArg>& args,
                           uint64_t stream_handle);

    // Explicit standalone guarded launch + audit against an explicit VmmArena.
    std::pair<FaultReport, double> launch_and_audit(TritonKernelArtifact& artifact,
                                                    VmmArena& arena,
                                                    const std::vector<PackedKernelArg>& args,
                                                    const TritonLaunchOptions& opts = {});

    // Naked direct launch (Stage-2 timing).
    double launch_naked_direct(TritonKernelArtifact& artifact,
                               const std::vector<PackedKernelArg>& args,
                               const TritonLaunchOptions& opts = {});

    // Async guarded enqueue paired with audit_epoch_batch.
    uint64_t launch_async_guarded(TritonKernelArtifact& artifact,
                                  VmmArena& arena,
                                  const std::vector<PackedKernelArg>& args,
                                  const TritonLaunchOptions& opts = {});

    FaultReport audit_epoch_batch(VmmArena& arena,
                                  const std::vector<uint64_t>& dctx_slots,
                                  uint64_t stream_handle = 0);

    DispatchTotals dispatch_stats() const;
    void reset_dispatch_stats();

private:
    void ensure_resources();
    int launch_triton_fn(uint64_t fn,
                         const LaunchDims& dims,
                         const std::vector<PackedKernelArg>& args,
                         size_t trailing_zero_pads,
                         uint64_t stream_handle);

    std::shared_ptr<CudaDriverPort> driver_;
    std::shared_ptr<SessionHookPort> hook_;
    uint64_t ev0_ = 0;
    uint64_t ev1_ = 0;
    KernelGuardCtx* pinned_hdr_ = nullptr;

    // Epoch-cached session regions & atomic dispatch counters (owned via Pimpl to avoid header clump)
    std::unique_ptr<detail::TritonSessionRegionCache> sess_region_cache_;
    std::unique_ptr<detail::AtomicDispatchCounters> local_dispatch_;
};

// Loads a verified Triton CUBIN module safely (enforcing mid-session H2 token gates).
std::tuple<std::shared_ptr<DriverModule>, uint64_t, uint64_t> load_verified_cubin_module(
    const std::string& cubin_bytes,
    const std::string& entry_name,
    uint32_t smem_bytes,
    std::shared_ptr<CudaDriverPort> driver = nullptr,
    SessionHookPort* hook = nullptr);

} // namespace kernelguard
