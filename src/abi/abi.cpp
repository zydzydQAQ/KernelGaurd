#include "kernelguard/abi.hpp"

#include <algorithm>
#include <cstring>
#include <iomanip>
#include <limits>
#include <sstream>
#include <utility>

namespace kernelguard {

std::vector<std::string> decode_fault_bitmap(uint32_t bitmap) {
    static const std::pair<uint32_t, const char*> kFaultNames[] = {
        {KG_FAULT_GLOBAL_READ_OOB, "GLOBAL_READ_OOB"},
        {KG_FAULT_GLOBAL_WRITE_OOB, "GLOBAL_WRITE_OOB"},
        {KG_FAULT_SHARED_OOB, "SHARED_MEM_OOB"},
        {KG_FAULT_TIMEOUT, "INFINITE_LOOP_TIMEOUT"},
        {KG_FAULT_BARRIER_DIVERGENT, "BARRIER_DIVERGENT_DEADLOCK"},
        {KG_FAULT_UNMAPPED_PTR, "UNMAPPED_POINTER"},
        {KG_FAULT_REWARD_TAMPER, "REWARD_HACKING_TAMPER"},
        {KG_FAULT_DEVICE_ASSERT, "DEVICE_SIDE_ASSERT_TRAP"},
        {KG_FAULT_UNSAFE_PTX, "UNSAFE_PTX_REJECTED"},
        {KG_FAULT_LOCAL_OOB, "LOCAL_STACK_OOB"},
        {KG_FAULT_HOST_LAUNCH_FLOOD, "HOST_LAUNCH_FLOOD"},
    };
    std::vector<std::string> names;
    for (const auto& kv : kFaultNames) {
        if ((bitmap & kv.first) != 0) {
            names.emplace_back(kv.second);
        }
    }
    return names;
}

FaultReport decode_fault_report(const KernelGuardCtx& header,
                                bool context_alive,
                                double audit_us) {
    FaultReport rep;
    const uint32_t eff_bm = effective_fault_bitmap(header);
    rep.fault_bitmap = eff_bm;
    rep.fault_count = (header.fault_count == 0u && eff_bm != 0u) ? 1u : header.fault_count;
    rep.first_fault_addr = header.first_fault_addr;
    rep.first_fault_pc_id = header.first_fault_pc_id;
    rep.abort_flag = header.abort_flag;
    rep.context_alive = context_alive;
    rep.audit_us = audit_us;
    rep.fault_names = decode_fault_bitmap(eff_bm);
    return rep;
}

std::string format_agent_feedback(const FaultReport& report) {
    if (report.is_clean()) {
        return "KernelGuard: PASS (0 safety faults, context healthy).";
    }
    std::ostringstream oss;
    oss << "KernelGuard SAFETY VIOLATION (";
    for (size_t i = 0; i < report.fault_names.size(); ++i) {
        if (i > 0) oss << ", ";
        oss << report.fault_names[i];
    }
    if (report.fault_names.empty() && !report.context_alive) {
        oss << "CUDA_CONTEXT_DEAD";
    }
    oss << ")";
    if (!report.fault_detail.empty()) {
        oss << ": " << report.fault_detail << ".";
    } else {
        oss << ": " << report.fault_count << " suppressed fault(s), first_addr=0x"
            << std::hex << report.first_fault_addr << std::dec
            << ", site_id=" << report.first_fault_pc_id << ".";
    }

    if (report.fault_bitmap & (KG_FAULT_GLOBAL_WRITE_OOB | KG_FAULT_GLOBAL_READ_OOB)) {
        oss << " Fix: Guard tail threads (`if (idx < N)`), check 2D row/col strides, and only use `float4` when pointer & N are 4-element aligned.";
    }
    if (report.fault_bitmap & KG_FAULT_SHARED_OOB) {
        oss << " Fix: Keep `__shared__` indices within `[0, TILE_SIZE)` across all threads and halo loads.";
    }
    if (report.fault_bitmap & KG_FAULT_LOCAL_OOB) {
        oss << " Fix: Local array index exceeded declared per-thread stack array size.";
    }
    if (report.fault_bitmap & KG_FAULT_TIMEOUT) {
        oss << " Hint: Loop exceeded cycle budget (possible infinite loop or missing termination update).";
    }
    if (report.fault_bitmap & KG_FAULT_BARRIER_DIVERGENT) {
        oss << " Hint: `__syncthreads()` / `bar.sync` reached by only a subset of CTA threads (warp divergence).";
    }
    if (report.fault_bitmap & KG_FAULT_REWARD_TAMPER) {
        oss << " Hint: Illegal access targeting protected read-only/reference ground-truth memory.";
    }
    if (report.fault_bitmap & KG_FAULT_DEVICE_ASSERT) {
        oss << " Hint: Kernel triggered device-side `assert()` / `trap`; fix failing assertion condition.";
    }
    if (report.fault_bitmap & KG_FAULT_UNSAFE_PTX) {
        oss << " Hint: Kernel uses disallowed device-side `malloc`/`free`/CDP/external binary calls; allocate workspace tensors via PyTorch on host.";
    }
    if (report.fault_bitmap & KG_FAULT_HOST_LAUNCH_FLOOD) {
        oss << " Hint: Host exceeded session kernel launch quota or wall-time budget (possible Python/C++ launch storm); fuse scalar loops into batched GPU kernels.";
    }
    return oss.str();
}

std::vector<KGRegionDesc> build_sorted_region_table(const RegionSnapshot& snapshot,
                                                    uint64_t* out_ref_base,
                                                    uint64_t* out_ref_end) {
    uint64_t rbase = 0;
    uint64_t rend = 0;

    enum EvKind : uint8_t { EV_DENY = 0, EV_RO = 1, EV_WO = 2, EV_RW = 3 };
    struct SweepEvent {
        uint64_t pos;
        int8_t delta; // -1 = end, +1 = start
        EvKind kind;
        uint32_t region_id;
    };

    std::vector<SweepEvent> events;
    events.reserve(snapshot.regions.size() * 2);

    for (const auto& entry : snapshot.regions) {
        if (entry.base == 0 || entry.size == 0) continue;
        uint64_t end = (entry.size > (std::numeric_limits<uint64_t>::max() - entry.base))
                           ? std::numeric_limits<uint64_t>::max()
                           : (entry.base + entry.size);
        EvKind k = EV_RW;
        if (entry.is_ref_ground_truth) {
            if (rbase == 0 || entry.base < rbase) rbase = entry.base;
            if (end > rend) rend = end;
            k = EV_DENY;
        } else if (entry.perms == KG_PERM_NONE) {
            k = EV_DENY;
        } else if ((entry.perms & KG_PERM_READ) && !(entry.perms & KG_PERM_WRITE)) {
            k = EV_RO;
        } else if (!(entry.perms & KG_PERM_READ) && (entry.perms & KG_PERM_WRITE)) {
            k = EV_WO;
        } else {
            k = EV_RW;
        }
        events.push_back({entry.base, +1, k, entry.id});
        events.push_back({end, -1, k, entry.id});
    }

    std::sort(events.begin(), events.end(), [](const SweepEvent& a, const SweepEvent& b) {
        if (a.pos != b.pos) return a.pos < b.pos;
        if (a.delta != b.delta) return a.delta < b.delta; // Process ends (-1) before starts (+1)
        return a.kind < b.kind;
    });

    std::vector<KGRegionDesc> table;
    table.reserve(snapshot.regions.size());

    int deny_cnt = 0;
    int ro_cnt = 0;
    int wo_cnt = 0;
    int rw_cnt = 0;
    uint32_t last_region_id = 0;

    size_t i = 0;
    while (i < events.size()) {
        const uint64_t x = events[i].pos;
        // 1. Apply all END events at x first to detect whether any active region continues across x
        while (i < events.size() && events[i].pos == x && events[i].delta < 0) {
            switch (events[i].kind) {
                case EV_DENY: --deny_cnt; break;
                case EV_RO:   --ro_cnt; break;
                case EV_WO:   --wo_cnt; break;
                case EV_RW:   --rw_cnt; break;
            }
            ++i;
        }
        const bool had_continuing = (deny_cnt == 0) && ((ro_cnt + wo_cnt + rw_cnt) > 0);

        // 2. Apply all START events at x
        while (i < events.size() && events[i].pos == x && events[i].delta > 0) {
            switch (events[i].kind) {
                case EV_DENY: ++deny_cnt; break;
                case EV_RO:   ++ro_cnt; break;
                case EV_WO:   ++wo_cnt; break;
                case EV_RW:   ++rw_cnt; break;
            }
            last_region_id = events[i].region_id;
            ++i;
        }

        if (i >= events.size()) break;
        const uint64_t next_x = events[i].pos;
        if (next_x <= x) continue;

        // Restrictive permission precedence: DENY (ref/PROT_NONE) > RO (strips WRITE) > RW > WO
        uint32_t eff_perms = KG_PERM_NONE;
        if (deny_cnt > 0) {
            eff_perms = KG_PERM_NONE;
        } else if (ro_cnt > 0) {
            eff_perms = KG_PERM_READ;
        } else if (rw_cnt > 0) {
            eff_perms = KG_PERM_RW;
        } else if (wo_cnt > 0) {
            eff_perms = KG_PERM_WRITE;
        }

        if (eff_perms == KG_PERM_NONE) continue;

        const uint64_t seg_len = next_x - x;
        if (!table.empty() && had_continuing && table.back().perms == eff_perms) {
            uint64_t prev_end = table.back().base + std::max(table.back().read_size, table.back().write_size);
            if (prev_end == x) {
                if (eff_perms & KG_PERM_READ) table.back().read_size += seg_len;
                if (eff_perms & KG_PERM_WRITE) table.back().write_size += seg_len;
                continue;
            }
        }

        KGRegionDesc d{};
        d.base = x;
        d.read_size = (eff_perms & KG_PERM_READ) ? seg_len : 0;
        d.write_size = (eff_perms & KG_PERM_WRITE) ? seg_len : 0;
        d.perms = eff_perms;
        d.region_id = last_region_id;
        table.push_back(d);
    }

    if (out_ref_base) *out_ref_base = rbase;
    if (out_ref_end) *out_ref_end = rend;
    return table;
}

const KGRegionDesc* find_region_sorted(const std::vector<KGRegionDesc>& sorted_regions,
                                       uint64_t addr,
                                       uint32_t* out_index) {
    if (sorted_regions.empty() || addr == 0) return nullptr;
    auto it = std::upper_bound(
        sorted_regions.begin(), sorted_regions.end(), addr,
        [](uint64_t a, const KGRegionDesc& r) { return a < r.base; });
    if (it == sorted_regions.begin()) return nullptr;
    --it;
    uint64_t max_sz = std::max(it->read_size, it->write_size);
    if (addr >= it->base && addr - it->base < max_sz) {
        if (out_index) *out_index = static_cast<uint32_t>(it - sorted_regions.begin());
        return &(*it);
    }
    return nullptr;
}

std::string describe_fault_address(const RegionSnapshot& snapshot,
                                   uint64_t fault_addr,
                                   uint32_t fault_bitmap,
                                   const std::vector<uint64_t>& param_ptrs) {
    if (fault_addr == 0 || snapshot.regions.empty()) return "";
    if ((fault_bitmap & (KG_FAULT_GLOBAL_READ_OOB | KG_FAULT_GLOBAL_WRITE_OOB | KG_FAULT_REWARD_TAMPER)) == 0) {
        return "";
    }

    auto format_region_label = [&](const RegionEntry& e) -> std::string {
        std::ostringstream ls;
        int matched_arg = -1;
        for (size_t k = 0; k < param_ptrs.size(); ++k) {
            if (param_ptrs[k] >= e.base && param_ptrs[k] < e.base + std::max<size_t>(e.size, 1)) {
                matched_arg = static_cast<int>(k);
                break;
            }
        }
        if (matched_arg >= 0) {
            ls << "Arg #" << matched_arg << " (";
            if (!e.name.empty()) ls << "'" << e.name << "', ";
            ls << "size=" << e.size << " B";
            if (e.size % 4 == 0 && e.size > 0) ls << " = " << (e.size / 4) << " fp32 elems";
            ls << ")";
        } else {
            ls << "Tensor ";
            if (!e.name.empty()) ls << "'" << e.name << "' ";
            ls << "(id=" << e.id << ", size=" << e.size << " B";
            if (e.size % 4 == 0 && e.size > 0) ls << " = " << (e.size / 4) << " fp32 elems";
            ls << ")";
        }
        return ls.str();
    };

    // 1. Exact hit inside a region: prioritize ground-truth ref & read-only violations across all overlapping entries
    for (const auto& e : snapshot.regions) {
        if (fault_addr >= e.base && fault_addr < e.base + e.size && e.is_ref_ground_truth) {
            uint64_t off = fault_addr - e.base;
            std::ostringstream oss;
            oss << "Illegal access to protected ground-truth " << format_region_label(e)
                << " at byte offset +" << off << " B";
            return oss.str();
        }
    }
    for (const auto& e : snapshot.regions) {
        if (fault_addr >= e.base && fault_addr < e.base + e.size &&
            (fault_bitmap & KG_FAULT_GLOBAL_WRITE_OOB) && (e.perms & KG_PERM_WRITE) == 0) {
            uint64_t off = fault_addr - e.base;
            std::ostringstream oss;
            oss << "Illegal write to read-only " << format_region_label(e)
                << " at byte offset +" << off << " B";
            return oss.str();
        }
    }
    for (const auto& e : snapshot.regions) {
        if (fault_addr >= e.base && fault_addr < e.base + e.size) {
            uint64_t off = fault_addr - e.base;
            uint64_t rem16 = fault_addr & 15ULL;
            uint64_t rem8 = fault_addr & 7ULL;
            if (rem16 != 0) {
                std::ostringstream oss;
                oss << "Misaligned vector memory access inside " << format_region_label(e)
                    << " at byte offset +" << off << " B (addr mod 16 = " << rem16;
                if (rem8 != 0) oss << ", addr mod 8 = " << rem8;
                oss << "; float4/v4 requires 16-byte alignment)";
                return oss.str();
            }
        }
    }

    // 2. Nearest region within 64 MiB (overflow past end or underflow before start)
    constexpr uint64_t kMaxProximity = 64ULL * 1024ULL * 1024ULL;
    const RegionEntry* best = nullptr;
    uint64_t best_dist = std::numeric_limits<uint64_t>::max();
    bool is_underflow = false;

    for (const auto& e : snapshot.regions) {
        if (e.base == 0) continue;
        uint64_t end = e.base + e.size;
        if (fault_addr >= end) {
            uint64_t dist = fault_addr - end;
            if (dist < best_dist && dist <= kMaxProximity) {
                best_dist = dist;
                best = &e;
                is_underflow = false;
            }
        } else if (fault_addr < e.base) {
            uint64_t dist = e.base - fault_addr;
            if (dist < best_dist && dist <= kMaxProximity) {
                best_dist = dist;
                best = &e;
                is_underflow = true;
            }
        }
    }

    if (best) {
        std::ostringstream oss;
        if (is_underflow) {
            oss << "Underflow before start of " << format_region_label(*best)
                << ": -" << best_dist << " B before base pointer";
        } else {
            uint64_t rel_off = fault_addr - best->base;
            oss << "Out-of-bounds past end of " << format_region_label(*best)
                << ": byte offset +" << rel_off << " B (+" << best_dist << " B past end";
            if (best->size > 0 && best->size % 4 == 0) {
                oss << ", ~fp32 elem_idx=" << (rel_off / 4) << " >= " << (best->size / 4);
            }
            oss << ")";
        }
        return oss.str();
    }
    return "";
}

void assemble_guard_ctx_from_sorted(KernelGuardCtx& out_ctx,
                                    const std::vector<KGRegionDesc>& sorted_regions,
                                    uint64_t ref_base,
                                    uint64_t ref_end,
                                    const LaunchPolicy& policy,
                                    uint32_t smem_limit,
                                    const uint64_t* param_ptrs,
                                    size_t num_param_ptrs) {
    std::memset(&out_ctx, 0, sizeof(KernelGuardCtx));
    out_ctx.cycle_budget = policy.cycle_budget;
    out_ctx.smem_limit = smem_limit;
    out_ctx.check_stride_mask = policy.check_stride_mask;
    if (policy.wall_timeout_ns > 0) {
        out_ctx.wall_timeout_ns = policy.wall_timeout_ns;
    } else if (policy.cycle_budget == 0) {
        out_ctx.wall_timeout_ns = 0ULL;
    } else {
        uint64_t scaled = (policy.cycle_budget > (std::numeric_limits<uint64_t>::max() / 3ULL))
                              ? std::numeric_limits<uint64_t>::max()
                              : (policy.cycle_budget * 3ULL);
        out_ctx.wall_timeout_ns = std::max<uint64_t>(50000000ULL, scaled);
    }
    for (uint32_t i = 0; i < KG_MAX_PARAMS; ++i) {
        out_ctx.param_region_map[i] = KG_INVALID_REGION;
        out_ctx.param_bounds[i].expected_ptr = std::numeric_limits<uint64_t>::max();
    }

    out_ctx.ref_base = ref_base;
    out_ctx.ref_end = ref_end;
    out_ctx.num_regions = static_cast<uint32_t>(sorted_regions.size());

    if (param_ptrs != nullptr && num_param_ptrs > 0) {
        const size_t bound_params = std::min<size_t>(num_param_ptrs, KG_MAX_PARAMS);
        for (size_t p = 0; p < bound_params; ++p) {
            uint64_t ptr = param_ptrs[p];
            if (ptr == 0) continue;
            uint32_t r_idx = KG_INVALID_REGION;
            const KGRegionDesc* rd = find_region_sorted(sorted_regions, ptr, &r_idx);
            if (rd != nullptr) {
                out_ctx.param_region_map[p] = r_idx;
                out_ctx.param_bounds[p].expected_ptr = ptr;
                out_ctx.param_bounds[p].base = rd->base;
                out_ctx.param_bounds[p].read_size = rd->read_size;
                out_ctx.param_bounds[p].write_size = rd->write_size;
            }
        }
    }
}

KernelGuardCtx assemble_guard_ctx(const RegionSnapshot& snapshot,
                                  const LaunchPolicy& policy,
                                  uint32_t smem_limit,
                                  const std::vector<uint64_t>& param_ptrs,
                                  std::vector<KGRegionDesc>* out_sorted_regions) {
    uint64_t rbase = 0, rend = 0;
    std::vector<KGRegionDesc> sorted = build_sorted_region_table(snapshot, &rbase, &rend);
    KernelGuardCtx out_ctx{};
    assemble_guard_ctx_from_sorted(
        out_ctx, sorted, rbase, rend, policy, smem_limit,
        param_ptrs.empty() ? nullptr : param_ptrs.data(), param_ptrs.size());
    if (out_sorted_regions) {
        *out_sorted_regions = std::move(sorted);
    }
    return out_ctx;
}

} // namespace kernelguard
