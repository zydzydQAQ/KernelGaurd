#pragma once

#include <cstddef>
#include <cstdint>

#if defined(__GNUC__) || defined(__clang__)
#define KG_HOOK_EXPORT __attribute__((visibility("default")))
#else
#define KG_HOOK_EXPORT
#endif

extern "C" {

// Control interface exposed by libkernelguard_hook.so (when loaded via LD_PRELOAD or dlopen)
KG_HOOK_EXPORT void kg_hook_set_active_ctx(uint64_t dev_ctx_ptr);
KG_HOOK_EXPORT uint64_t kg_hook_get_active_ctx();
KG_HOOK_EXPORT void kg_hook_set_enabled(int enabled);
KG_HOOK_EXPORT int kg_hook_is_enabled();
KG_HOOK_EXPORT int kg_hook_is_session_active();
KG_HOOK_EXPORT void kg_hook_set_sace_enabled(int enabled);
KG_HOOK_EXPORT void kg_hook_set_allow_vprintf(int enabled);
KG_HOOK_EXPORT void kg_hook_set_allow_verified_cubin(int allow);
KG_HOOK_EXPORT void kg_hook_set_allow_verified_cubin_token(int allow, uint64_t session_token);
KG_HOOK_EXPORT uint64_t kg_hook_get_rewritten_module_count();
KG_HOOK_EXPORT uint64_t kg_hook_get_intercepted_launch_count();
KG_HOOK_EXPORT void kg_hook_get_dispatch_stats(uint64_t* out_fast,
                                               uint64_t* out_watchdog,
                                               uint64_t* out_checked,
                                               uint64_t* out_precond_miss);
KG_HOOK_EXPORT void kg_hook_reset_dispatch_stats();

// PyTorch CUDAPluggableAllocator entrypoints & transparent ModelNew (load_inline / Triton) VMM session interface
KG_HOOK_EXPORT void* kg_vmm_pluggable_malloc(size_t size, int device, void* stream);
KG_HOOK_EXPORT void kg_vmm_pluggable_free(void* ptr, size_t size, int device, void* stream);

KG_HOOK_EXPORT void kg_hook_set_vmm_alloc_mode(int enabled);
KG_HOOK_EXPORT void kg_hook_set_slab_alloc_mode(int enabled, size_t max_suballoc_bytes);
KG_HOOK_EXPORT void kg_hook_set_canary_alloc_mode(int enabled);
KG_HOOK_EXPORT uint32_t kg_hook_check_canaries(uint32_t* out_checked_blocks);
KG_HOOK_EXPORT void kg_hook_clear_canaries();
KG_HOOK_EXPORT void kg_hook_set_capture_fatbins(int enabled);
KG_HOOK_EXPORT void kg_hook_begin_session(uint64_t cycle_budget, int write_only, int enable_sace);
KG_HOOK_EXPORT uint64_t kg_hook_begin_session_token(uint64_t cycle_budget, int write_only, int enable_sace);
KG_HOOK_EXPORT uint64_t kg_hook_register_region(uint64_t ptr, size_t bytes, uint32_t perms, const char* name, int is_ref);
KG_HOOK_EXPORT uint64_t kg_hook_register_region_token(uint64_t ptr, size_t bytes, uint32_t perms, const char* name, int is_ref, uint64_t session_token);
KG_HOOK_EXPORT uint64_t kg_hook_alloc_ref_copy(uint64_t src_ptr, size_t bytes, const char* name);
KG_HOOK_EXPORT uint64_t kg_hook_alloc_ref_copy_token(uint64_t src_ptr, size_t bytes, const char* name, uint64_t session_token);
KG_HOOK_EXPORT int kg_hook_is_hw_locked_ref(uint64_t ptr);
KG_HOOK_EXPORT int kg_hook_is_dedicated_vmm_ptr(uint64_t ptr);
KG_HOOK_EXPORT void kg_hook_clear_regions();
KG_HOOK_EXPORT uint64_t kg_hook_prepare_triton_ctx(uint32_t smem_bytes, uint64_t stream_handle);
KG_HOOK_EXPORT uint64_t kg_hook_upload_triton_ctx(const void* ctx_256b, uint64_t stream_handle);
KG_HOOK_EXPORT uint64_t kg_hook_upload_triton_ctx_token(const void* ctx_256b, uint64_t stream_handle, uint64_t session_token);
KG_HOOK_EXPORT uint64_t kg_hook_get_regions_epoch();
KG_HOOK_EXPORT size_t kg_hook_get_session_regions(uint64_t* out_bases,
                                                  uint64_t* out_sizes,
                                                  uint32_t* out_perms,
                                                  uint32_t* out_ids,
                                                  uint32_t* out_is_ref,
                                                  size_t cap);
KG_HOOK_EXPORT void kg_hook_audit_triton_ctx(uint64_t dctx);
KG_HOOK_EXPORT void kg_hook_audit_triton_ctx_on_stream(uint64_t dctx, uint64_t stream_handle);
KG_HOOK_EXPORT void kg_hook_record_observed_stream(uint64_t stream_handle);
KG_HOOK_EXPORT int kg_hook_is_circuit_broken();
KG_HOOK_EXPORT uint32_t kg_hook_end_session(uint32_t* out_fault_count, uint64_t* out_first_addr, uint32_t* out_first_pc);
KG_HOOK_EXPORT uint32_t kg_hook_end_session_token(uint64_t session_token,
                                                 uint32_t* out_fault_count,
                                                 uint64_t* out_first_addr,
                                                 uint32_t* out_first_pc);
KG_HOOK_EXPORT size_t kg_hook_get_last_fault_detail(char* out_buf, size_t buf_cap);
KG_HOOK_EXPORT void kg_hook_get_session_cuda_stats(uint32_t* out_total_global,
                                                   uint32_t* out_total_shared,
                                                   uint32_t* out_elim_affine,
                                                   uint32_t* out_elim_shared,
                                                   uint32_t* out_elim_coalesced,
                                                   uint32_t* out_dyn_fast,
                                                   uint32_t* out_dyn_scan,
                                                   uint32_t* out_bars_kept,
                                                   uint32_t* out_bars_soft,
                                                   uint32_t* out_loops_inst);

// Hardware CUevent custom-kernel-only timing interface
KG_HOOK_EXPORT void kg_hook_enable_kernel_timing(int enabled);
KG_HOOK_EXPORT void kg_hook_reset_kernel_timing();
KG_HOOK_EXPORT double kg_hook_get_kernel_time_ms(uint32_t* out_launch_count);

// CUDA Graph slot reclamation & adaptive audit window diagnostics (W1.6)
KG_HOOK_EXPORT void kg_hook_get_pinned_graph_slot_counts(size_t* out_ctx_slots, size_t* out_region_slots);
KG_HOOK_EXPORT size_t kg_hook_get_max_audit_window();
KG_HOOK_EXPORT size_t kg_hook_get_current_audit_window();

} // extern "C"
