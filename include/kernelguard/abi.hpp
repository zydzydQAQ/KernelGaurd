#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "kernelguard/limits.hpp"

namespace kernelguard {

constexpr uint32_t KG_INVALID_REGION = 0xFFFFFFFFu;
constexpr uint32_t KG_DEFAULT_STRIDE_MASK = 0x3FFu;

// Permission flags for VMM + SFI regions
constexpr uint32_t KG_PERM_NONE  = 0u;
constexpr uint32_t KG_PERM_READ  = 1u << 0;
constexpr uint32_t KG_PERM_WRITE = 1u << 1;
constexpr uint32_t KG_PERM_RW    = KG_PERM_READ | KG_PERM_WRITE;

// Fault bitmask flags written atomically via atom.global.or.b32
constexpr uint32_t KG_FAULT_NONE              = 0u;
constexpr uint32_t KG_FAULT_GLOBAL_READ_OOB   = 1u << 0;
constexpr uint32_t KG_FAULT_GLOBAL_WRITE_OOB  = 1u << 1;
constexpr uint32_t KG_FAULT_SHARED_OOB        = 1u << 2;
constexpr uint32_t KG_FAULT_TIMEOUT           = 1u << 3;
constexpr uint32_t KG_FAULT_BARRIER_DIVERGENT = 1u << 4;
constexpr uint32_t KG_FAULT_UNMAPPED_PTR      = 1u << 5;
constexpr uint32_t KG_FAULT_REWARD_TAMPER     = 1u << 6;
constexpr uint32_t KG_FAULT_DEVICE_ASSERT     = 1u << 7;
constexpr uint32_t KG_FAULT_UNSAFE_PTX        = 1u << 8;
constexpr uint32_t KG_FAULT_LOCAL_OOB         = 1u << 9;
constexpr uint32_t KG_FAULT_HOST_LAUNCH_FLOOD = 1u << 10;

// Region descriptor: exactly 32 bytes (index shift = 5), stored sorted by `base` ascending
struct alignas(32) KGRegionDesc {
    uint64_t base;        // offset 0:  inclusive base VA
    uint64_t read_size;   // offset 8:  valid byte length if readable, else 0
    uint64_t write_size;  // offset 16: valid byte length if writable, else 0
    uint32_t perms;       // offset 24: KG_PERM_*
    uint32_t region_id;   // offset 28: logical tensor / arena tag
};

static_assert(sizeof(KGRegionDesc) == 32, "KGRegionDesc must be 32 bytes");
static_assert(offsetof(KGRegionDesc, base) == 0);
static_assert(offsetof(KGRegionDesc, read_size) == 8);
static_assert(offsetof(KGRegionDesc, write_size) == 16);
static_assert(offsetof(KGRegionDesc, perms) == 24);
static_assert(offsetof(KGRegionDesc, region_id) == 28);

// Direct per-parameter pre-resolved region bounds (32 bytes, cache-aligned for 2x ld.global.nc.v2.u64).
// `expected_ptr` is verified against the runtime param value on device (fail-closed cold fallback on mismatch).
struct alignas(32) KGParamBound {
    uint64_t expected_ptr; // offset 0:  exact param ptr resolved by host (UINT64_MAX = unresolved)
    uint64_t base;         // offset 8:  inclusive region base VA
    uint64_t read_size;    // offset 16: valid byte length if readable, else 0
    uint64_t write_size;   // offset 24: valid byte length if writable, else 0
};

static_assert(sizeof(KGParamBound) == 32, "KGParamBound must be 32 bytes");
static_assert(offsetof(KGParamBound, expected_ptr) == 0);
static_assert(offsetof(KGParamBound, base) == 8);
static_assert(offsetof(KGParamBound, read_size) == 16);
static_assert(offsetof(KGParamBound, write_size) == 24);

// Shared host/device context split across 64-byte cache lines:
//   Cache Line 0 [0..63]       : Write-hot fault telemetry (atom.global.or / st.global)
//   Cache Line 1 [64..127]     : Read-only launch metadata + `regions_dptr` (safe for ld.global.nc)
//   Cache Line 2-3 [128..255]  : Read-only Fast Param-to-Region Map (32 * 4B)
//   Cache Line 4-19 [256..1279]: Read-only Direct Pre-Resolved Per-Param Bounds (32 * 32B)
struct alignas(64) KernelGuardCtx {
    // --- Cache Line 0: Write-Hot Telemetry (0..63) ---
    uint32_t fault_bitmap;      // offset 0
    uint32_t fault_count;       // offset 4
    uint64_t first_fault_addr;  // offset 8
    uint32_t first_fault_pc_id; // offset 16
    uint32_t abort_flag;        // offset 20
    uint64_t grid_start_gtimer; // offset 24: device %globaltimer (ns) recorded by Wave 1
    uint8_t fault_flags[16];    // offset 32..47: lock-free per-bit fault flags (avoids atom.global ptxas 32-reg collapse)
    uint64_t _pad_cl0[2];       // offset 48..63

    // --- Cache Line 1: Read-Only Launch Metadata (64..127, accessed via ld.global.nc) ---
    uint32_t num_regions;       // offset 64
    uint32_t smem_limit;        // offset 68
    uint64_t cycle_budget;      // offset 72
    uint64_t ref_base;          // offset 80
    uint64_t ref_end;           // offset 88
    uint32_t check_stride_mask;       // offset 96
    uint32_t entry_static_smem_bytes; // offset 100: exact static .shared bytes of launched .entry (for .func checks)
    uint32_t host_precond_ok;         // offset 104: 1 if trusted host verified all SACE EntryPreconditions
    uint32_t _reserved_cl1_1;         // offset 108
    uint64_t regions_dptr;      // offset 112: device pointer to base-sorted KGRegionDesc[num_regions]
    uint64_t wall_timeout_ns;   // offset 120: dynamic %globaltimer grid wall timeout (ns), 0 = disabled

    // --- Cache Lines 2 & 3: Fast Param-to-Region Map (128..255, 32 * 4B) ---
    uint32_t param_region_map[KG_MAX_PARAMS];

    // --- Cache Lines 4..19: Direct Pre-Resolved Per-Param Bounds (256..1279, 32 * 32B) ---
    KGParamBound param_bounds[KG_MAX_PARAMS];
};

static_assert(offsetof(KernelGuardCtx, fault_bitmap) == 0);
static_assert(offsetof(KernelGuardCtx, fault_count) == 4);
static_assert(offsetof(KernelGuardCtx, first_fault_addr) == 8);
static_assert(offsetof(KernelGuardCtx, first_fault_pc_id) == 16);
static_assert(offsetof(KernelGuardCtx, abort_flag) == 20);
static_assert(offsetof(KernelGuardCtx, grid_start_gtimer) == 24);
static_assert(offsetof(KernelGuardCtx, fault_flags) == 32);
static_assert(offsetof(KernelGuardCtx, num_regions) == 64);
static_assert(offsetof(KernelGuardCtx, smem_limit) == 68);
static_assert(offsetof(KernelGuardCtx, cycle_budget) == 72);
static_assert(offsetof(KernelGuardCtx, ref_base) == 80);
static_assert(offsetof(KernelGuardCtx, ref_end) == 88);
static_assert(offsetof(KernelGuardCtx, check_stride_mask) == 96);
static_assert(offsetof(KernelGuardCtx, entry_static_smem_bytes) == 100);
static_assert(offsetof(KernelGuardCtx, host_precond_ok) == 104);
static_assert(offsetof(KernelGuardCtx, regions_dptr) == 112);
static_assert(offsetof(KernelGuardCtx, wall_timeout_ns) == 120);
static_assert(offsetof(KernelGuardCtx, param_region_map) == 128);
static_assert(offsetof(KernelGuardCtx, param_bounds) == 256);
static_assert(sizeof(KernelGuardCtx) == 256 + KG_MAX_PARAMS * 32);

namespace ctx_off {
constexpr uint32_t FAULT_BITMAP      = offsetof(KernelGuardCtx, fault_bitmap);
constexpr uint32_t FAULT_COUNT       = offsetof(KernelGuardCtx, fault_count);
constexpr uint32_t FIRST_FAULT_ADDR  = offsetof(KernelGuardCtx, first_fault_addr);
constexpr uint32_t FIRST_FAULT_PC_ID = offsetof(KernelGuardCtx, first_fault_pc_id);
constexpr uint32_t ABORT_FLAG        = offsetof(KernelGuardCtx, abort_flag);
constexpr uint32_t GRID_START_GTIMER = offsetof(KernelGuardCtx, grid_start_gtimer);
constexpr uint32_t FAULT_FLAGS       = offsetof(KernelGuardCtx, fault_flags);
constexpr uint32_t NUM_REGIONS       = offsetof(KernelGuardCtx, num_regions);
constexpr uint32_t SMEM_LIMIT        = offsetof(KernelGuardCtx, smem_limit);
constexpr uint32_t CYCLE_BUDGET      = offsetof(KernelGuardCtx, cycle_budget);
constexpr uint32_t REF_BASE          = offsetof(KernelGuardCtx, ref_base);
constexpr uint32_t REF_END           = offsetof(KernelGuardCtx, ref_end);
constexpr uint32_t CHECK_STRIDE_MASK       = offsetof(KernelGuardCtx, check_stride_mask);
constexpr uint32_t ENTRY_STATIC_SMEM_BYTES = offsetof(KernelGuardCtx, entry_static_smem_bytes);
constexpr uint32_t HOST_PRECOND_OK         = offsetof(KernelGuardCtx, host_precond_ok);
constexpr uint32_t REGIONS_DPTR      = offsetof(KernelGuardCtx, regions_dptr);
constexpr uint32_t WALL_TIMEOUT_NS   = offsetof(KernelGuardCtx, wall_timeout_ns);
constexpr uint32_t PARAM_REGION_MAP  = offsetof(KernelGuardCtx, param_region_map);
constexpr uint32_t PARAM_BOUNDS      = offsetof(KernelGuardCtx, param_bounds);
} // namespace ctx_off

// Hardware-independent snapshot of active memory regions for pure-CPU LaunchPlanner
struct RegionEntry {
    uint64_t base = 0;
    size_t size = 0;
    uint32_t perms = KG_PERM_RW;
    uint32_t id = 0;
    bool is_ref_ground_truth = false;
    std::string name;
};

struct RegionSnapshot {
    std::vector<RegionEntry> regions;
};

struct LaunchDims {
    uint32_t grid_x = 1;
    uint32_t grid_y = 1;
    uint32_t grid_z = 1;
    uint32_t block_x = 1;
    uint32_t block_y = 1;
    uint32_t block_z = 1;
    uint32_t shared_mem_bytes = 0;
};

struct LaunchPolicy {
    uint64_t cycle_budget = KG_DEFAULT_CYCLE_BUDGET;
    uint32_t check_stride_mask = KG_DEFAULT_STRIDE_MASK;
    uint64_t wall_timeout_ns = 0ULL; // 0 => derived dynamically from cycle_budget
};

// Unified 3-tier SACE dispatch telemetry counters shared across runtime and launchers
struct DispatchTotals {
    uint64_t fast = 0;
    uint64_t watchdog = 0;
    uint64_t checked = 0;
    uint64_t precondition_misses = 0;
};

// Unified post-launch audit report shared across C++ and Python sandboxes
struct FaultReport {
    uint32_t fault_bitmap = 0;
    uint32_t fault_count = 0;
    uint64_t first_fault_addr = 0;
    uint32_t first_fault_pc_id = 0;
    uint32_t abort_flag = 0;
    bool context_alive = true;
    double audit_us = 0.0;
    std::vector<std::string> fault_names;
    std::string fault_detail;

    bool is_clean() const { return fault_bitmap == 0 && context_alive; }
    bool has_oob() const {
        return (fault_bitmap & (KG_FAULT_GLOBAL_READ_OOB | KG_FAULT_GLOBAL_WRITE_OOB |
                                KG_FAULT_SHARED_OOB | KG_FAULT_LOCAL_OOB)) != 0;
    }
    bool has_hang_or_deadlock() const {
        return (fault_bitmap & (KG_FAULT_TIMEOUT | KG_FAULT_BARRIER_DIVERGENT |
                                KG_FAULT_HOST_LAUNCH_FLOOD)) != 0;
    }
    bool has_reward_tamper() const {
        return (fault_bitmap & KG_FAULT_REWARD_TAMPER) != 0;
    }
};

inline uint32_t effective_fault_bitmap(const KernelGuardCtx& header) {
    uint32_t bm = header.fault_bitmap;
    uint64_t lo = 0, hi = 0;
    std::memcpy(&lo, header.fault_flags, 8);
    std::memcpy(&hi, header.fault_flags + 8, 8);
    if ((lo | hi) != 0ULL) {
        for (uint32_t b = 0; b < 16u; ++b) {
            if (header.fault_flags[b] != 0u) bm |= (1u << b);
        }
    }
    return bm;
}

std::vector<std::string> decode_fault_bitmap(uint32_t bitmap);

FaultReport decode_fault_report(const KernelGuardCtx& header,
                                bool context_alive = true,
                                double audit_us = 0.0);

std::string format_agent_feedback(const FaultReport& report);

// Build base-sorted, non-overlapping KGRegionDesc table (unlimited capacity, O(N log N))
std::vector<KGRegionDesc> build_sorted_region_table(const RegionSnapshot& snapshot,
                                                    uint64_t* out_ref_base = nullptr,
                                                    uint64_t* out_ref_end = nullptr);

// O(log N) binary search over base-sorted KGRegionDesc table
const KGRegionDesc* find_region_sorted(const std::vector<KGRegionDesc>& sorted_regions,
                                       uint64_t addr,
                                       uint32_t* out_index = nullptr);

// Semantic reverse-mapping from raw first_fault_addr to exact parameter/tensor name & byte/element offset
std::string describe_fault_address(const RegionSnapshot& snapshot,
                                   uint64_t fault_addr,
                                   uint32_t fault_bitmap,
                                   const std::vector<uint64_t>& param_ptrs = {});

// Pure-CPU context assembly from a pre-sorted KGRegionDesc table (zero copy, zero sort hot path)
void assemble_guard_ctx_from_sorted(KernelGuardCtx& out_ctx,
                                    const std::vector<KGRegionDesc>& sorted_regions,
                                    uint64_t ref_base,
                                    uint64_t ref_end,
                                    const LaunchPolicy& policy = {},
                                    uint32_t smem_limit = 0,
                                    const uint64_t* param_ptrs = nullptr,
                                    size_t num_param_ptrs = 0);

// Pure-CPU context assembly from a RegionSnapshot (used directly by LaunchPlanner and VmmArena)
KernelGuardCtx assemble_guard_ctx(const RegionSnapshot& snapshot,
                                  const LaunchPolicy& policy = {},
                                  uint32_t smem_limit = 0,
                                  const std::vector<uint64_t>& param_ptrs = {},
                                  std::vector<KGRegionDesc>* out_sorted_regions = nullptr);

} // namespace kernelguard
