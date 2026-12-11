#pragma once

// KernelGuard limits and defaults: the single source of truth (ADR-0005 P1/P3).
//
// There are exactly two kinds of constants here:
//
//   1. The ONE user-facing knob: KG_DEFAULT_CYCLE_BUDGET. Every C++ and Python
//      entry point defaults to this value. (The Python facades read it via
//      `kernelguard._C.DEFAULT_CYCLE_BUDGET`.)
//
//   2. SANITY CAPS: fail-closed resource ceilings. They are NOT tuned for
//      performance and were NOT fitted to any benchmark corpus. Exceeding one
//      rejects the kernel or launch (fail-closed) or bounds host memory. They
//      are round powers of two (or decimal sizes) chosen to sit well above any
//      kernel in the development corpora.
//
// Anything that is neither a knob nor a sanity cap (e.g. ABI layout derived
// from hardware, such as the 528-byte ITS state) lives next to its derivation.

#include <cstddef>
#include <cstdint>

namespace kernelguard {

// ---------------------------------------------------------------------------
// 1. The single knob
// ---------------------------------------------------------------------------

// Maximum device cycles a guarded launch may run before the in-kernel watchdog
// fires. It also chooses Fast vs. Watchdog entry for LoopFinite preconditions
// (iters * body_cycles <= cycle_budget), and it drives the derived session
// wall limit below. About 0.14 s at 1.41 GHz.
// NOTE: the evaluation picks its own budget via the held-out rule
// `k * P99(benign cycles)` (ADR-0005 O3). This value is only the library
// default.
constexpr uint64_t KG_DEFAULT_CYCLE_BUDGET = 200000000ULL;

// ---------------------------------------------------------------------------
// Derived: host-side session wall limit (circuit-breaker backstop)
// ---------------------------------------------------------------------------
//
// The wall limit must never fire before the device watchdog would. A budget of
// B cycles takes B / f seconds at SM clock f, so we size the wall limit from a
// LOWER bound on f:
//
//     wall_ns = B * 1e9 / KG_MIN_ASSUMED_SM_CLOCK_HZ * KG_WALL_LIMIT_SAFETY_FACTOR
//
// The 1 GHz bound with a 2x safety factor stays correct for any SM clock down
// to 500 MHz. That covers sm_70+ data-center parts even when power-throttled
// below base clock (A100-PCIe base is 765 MHz; V100 base is 1.23 GHz).
// The reported boost clock is deliberately NOT used: under `nvidia-smi -lgc`
// or throttling it would overestimate f and trip the breaker early.
constexpr uint64_t KG_MIN_ASSUMED_SM_CLOCK_HZ = 1000000000ULL;
constexpr uint64_t KG_WALL_LIMIT_SAFETY_FACTOR = 2ULL;
// Sanity caps on the derived wall limit. The floor absorbs host-side launch,
// JIT and audit latency; the ceiling bounds how long a stuck session can last.
constexpr uint64_t KG_MIN_SESSION_WALL_LIMIT_NS = 8000000000ULL;    // 8 s
constexpr uint64_t KG_MAX_SESSION_WALL_LIMIT_NS = 120000000000ULL;  // 120 s

constexpr uint64_t derive_session_wall_limit_ns(uint64_t cycle_budget) {
    if (cycle_budget == 0ULL) return 0ULL;
    constexpr uint64_t kNsPerCycleAtMinClock = 1000000000ULL / KG_MIN_ASSUMED_SM_CLOCK_HZ;
    const uint64_t mul = kNsPerCycleAtMinClock * KG_WALL_LIMIT_SAFETY_FACTOR;
    const uint64_t scaled = (cycle_budget > KG_MAX_SESSION_WALL_LIMIT_NS / mul)
                                ? KG_MAX_SESSION_WALL_LIMIT_NS
                                : cycle_budget * mul;
    return scaled < KG_MIN_SESSION_WALL_LIMIT_NS   ? KG_MIN_SESSION_WALL_LIMIT_NS
           : scaled > KG_MAX_SESSION_WALL_LIMIT_NS ? KG_MAX_SESSION_WALL_LIMIT_NS
                                                   : scaled;
}

// ---------------------------------------------------------------------------
// 2. Sanity caps (fail-closed ceilings, not tuned)
// ---------------------------------------------------------------------------

// Guard Context ABI
constexpr uint32_t KG_MAX_REGIONS = 4096;  // region descriptors per snapshot
constexpr uint32_t KG_MAX_PARAMS = 32;     // pre-resolved pointer params per entry

// PTX Admission Gate (0 = unlimited)
constexpr size_t KG_ADMISSION_MAX_SOURCE_BYTES = 1500000;
constexpr uint32_t KG_ADMISSION_MAX_VIRTUAL_REGS = 16384;
constexpr size_t KG_ADMISSION_MAX_REWRITTEN_BYTES = 8000000;

// Session launch quotas (overridable via KG_MAX_{UN,}TRUSTED_LAUNCHES)
constexpr uint64_t KG_DEFAULT_MAX_UNTRUSTED_LAUNCHES = 16384ULL;
constexpr uint64_t KG_DEFAULT_MAX_TRUSTED_LAUNCHES = 131072ULL;

// VMM guard-paged block cache (formerly "Tier-2 VA pool")
constexpr size_t KG_MAX_CACHED_BLOCKS = 64;
constexpr size_t KG_MAX_CACHED_BLOCK_BYTES = 256ULL * 1024ULL * 1024ULL;
constexpr size_t KG_MAX_CACHED_GRANULES = 256;

// Guard Context Pool
constexpr size_t KG_CTX_CHUNK_SLOTS = 512;
constexpr size_t KG_MAX_CTX_CHUNKS = 32;  // up to 16,384 in-flight launches
constexpr size_t KG_NUM_NORMAL_REGION_SLOTS = 32;
constexpr size_t KG_NUM_GRAPH_REGION_SLOTS = 32;

}  // namespace kernelguard
