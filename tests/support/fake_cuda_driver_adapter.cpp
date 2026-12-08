#include "fake_cuda_driver_adapter.hpp"

#include <cstring>
#include <stdexcept>

namespace kernelguard {

FakeCudaDriverAdapter::FakeCudaDriverAdapter(size_t granularity)
    : granularity_(granularity) {}

void FakeCudaDriverAdapter::init_device(int device_ordinal, int& out_cu_device, size_t& out_vmm_granularity) {
    out_cu_device = device_ordinal;
    out_vmm_granularity = granularity_;
}

int FakeCudaDriverAdapter::current_device() {
    std::lock_guard<std::mutex> lk(mu_);
    return current_dev_;
}

void FakeCudaDriverAdapter::set_current_device(int dev) {
    std::lock_guard<std::mutex> lk(mu_);
    current_dev_ = dev;
}

int FakeCudaDriverAdapter::detect_compute_arch(int /*device_ordinal*/) {
    std::lock_guard<std::mutex> lk(mu_);
    return compute_arch_;
}

void FakeCudaDriverAdapter::set_compute_arch(int arch) {
    std::lock_guard<std::mutex> lk(mu_);
    compute_arch_ = arch;
}

int FakeCudaDriverAdapter::synchronize_context() {
    std::lock_guard<std::mutex> lk(mu_);
    ++sync_ctx_calls_;
    pending_events_.clear();
    return sync_error_code_;
}

void FakeCudaDriverAdapter::synchronize_stream(void* /*stream*/) {
    std::lock_guard<std::mutex> lk(mu_);
    ++sync_stream_calls_;
    if (sync_error_code_ != 0) {
        throw std::runtime_error("FakeCudaDriverAdapter::synchronize_stream: simulated CUDA error " +
                                 std::to_string(sync_error_code_));
    }
}

int FakeCudaDriverAdapter::synchronize_stream_rc(void* /*stream*/) {
    std::lock_guard<std::mutex> lk(mu_);
    ++sync_stream_calls_;
    return sync_error_code_;
}

bool FakeCudaDriverAdapter::is_stream_capturing(void* stream) {
    std::lock_guard<std::mutex> lk(mu_);
    return capturing_streams_.find(stream) != capturing_streams_.end();
}

uint64_t FakeCudaDriverAdapter::stream_capture_id(void* stream) {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = capturing_streams_.find(stream);
    return (it != capturing_streams_.end()) ? it->second : 0ULL;
}

void FakeCudaDriverAdapter::stream_wait_event(void* stream, uint64_t ev_handle) {
    std::lock_guard<std::mutex> lk(mu_);
    if (ev_handle != 0) {
        stream_wait_events_.emplace_back(stream, ev_handle);
    }
}

uint64_t FakeCudaDriverAdapter::mem_create_granule(int /*cu_device*/, size_t /*granularity*/) {
    std::lock_guard<std::mutex> lk(mu_);
    if (max_granules_ > 0 && live_granules_.size() >= max_granules_) {
        throw std::runtime_error("FakeCudaDriverAdapter: simulated CUDA_ERROR_OUT_OF_MEMORY in cuMemCreate");
    }
    uint64_t h = next_handle_++;
    live_granules_.insert(h);
    return h;
}

void FakeCudaDriverAdapter::mem_release_granule(uint64_t handle) {
    std::lock_guard<std::mutex> lk(mu_);
    live_granules_.erase(handle);
}

uint64_t FakeCudaDriverAdapter::mem_address_reserve(size_t bytes, size_t alignment) {
    std::lock_guard<std::mutex> lk(mu_);
    size_t align = alignment > 0 ? alignment : granularity_;
    uint64_t base = ((next_va_ + align - 1) / align) * align;
    next_va_ = base + bytes + align;
    va_reservations_[base] = bytes;
    return base;
}

void FakeCudaDriverAdapter::mem_address_free(uint64_t va_base, size_t /*bytes*/) {
    std::lock_guard<std::mutex> lk(mu_);
    va_reservations_.erase(va_base);
}

void FakeCudaDriverAdapter::mem_map(uint64_t va, size_t bytes, uint64_t handle) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!live_granules_.count(handle)) {
        throw std::runtime_error("FakeCudaDriverAdapter::mem_map: invalid granule handle");
    }
    va_mappings_[va] = VaMapping{bytes, handle, KG_PERM_NONE};
}

void FakeCudaDriverAdapter::mem_unmap(uint64_t va, size_t bytes) {
    std::lock_guard<std::mutex> lk(mu_);
    uint64_t end = va + bytes;
    for (auto it = va_mappings_.begin(); it != va_mappings_.end();) {
        if (it->first >= va && it->first < end) {
            it = va_mappings_.erase(it);
        } else {
            ++it;
        }
    }
}

void FakeCudaDriverAdapter::mem_set_access(int /*cu_device*/, uint64_t va, size_t bytes, uint32_t kg_perms) {
    std::lock_guard<std::mutex> lk(mu_);
    mem_set_access_log_.emplace_back(va, bytes, kg_perms);
    uint64_t end = va + bytes;
    for (auto& kv : va_mappings_) {
        if (kv.first >= va && kv.first < end) {
            kv.second.perms = kg_perms;
        }
    }
}

uint64_t FakeCudaDriverAdapter::canonical_mem_key_unlocked(uint64_t va) const {
    auto it = va_mappings_.upper_bound(va);
    if (it != va_mappings_.begin()) {
        --it;
        if (va >= it->first && va < it->first + it->second.bytes) {
            uint64_t off = va - it->first;
            return (1ULL << 62) | ((it->second.handle & 0xFFFFFFULL) << 32) | (off & 0xFFFFFFFFULL);
        }
    }
    return va;
}

uint64_t FakeCudaDriverAdapter::mem_alloc(size_t bytes) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!capturing_streams_.empty()) {
        ++mem_alloc_calls_during_capture_;
    }
    uint64_t addr = next_linear_va_;
    next_linear_va_ += ((bytes + 4095ULL) & ~4095ULL) + 4096ULL;
    linear_allocs_[addr].assign(bytes, 0);
    return addr;
}

void FakeCudaDriverAdapter::mem_free(uint64_t dev_ptr) {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = linear_allocs_.find(dev_ptr);
    if (it != linear_allocs_.end()) {
        for (size_t i = 0; i < it->second.size(); ++i) {
            sparse_mem_.erase(dev_ptr + i);
        }
        linear_allocs_.erase(it);
    }
}

void FakeCudaDriverAdapter::memcpy_htod(uint64_t dst_dev, const void* src_host, size_t bytes, void* stream) {
    std::lock_guard<std::mutex> lk(mu_);
    if (stream != nullptr && capturing_streams_.count(stream) > 0) {
        captured_htod_sources_.emplace_back(src_host, bytes);
    }
    const uint8_t* p = static_cast<const uint8_t*>(src_host);
    for (size_t i = 0; i < bytes; ++i) {
        sparse_mem_[canonical_mem_key_unlocked(dst_dev + i)] = p[i];
    }
}

void FakeCudaDriverAdapter::memcpy_dtoh(void* dst_host, uint64_t src_dev, size_t bytes, void* /*stream*/) {
    std::lock_guard<std::mutex> lk(mu_);
    uint8_t* p = static_cast<uint8_t*>(dst_host);
    for (size_t i = 0; i < bytes; ++i) {
        auto it = sparse_mem_.find(canonical_mem_key_unlocked(src_dev + i));
        p[i] = (it != sparse_mem_.end()) ? it->second : 0;
    }
}

void FakeCudaDriverAdapter::memcpy_dtod(uint64_t dst_dev, uint64_t src_dev, size_t bytes, void* /*stream*/) {
    std::lock_guard<std::mutex> lk(mu_);
    std::vector<uint8_t> tmp(bytes, 0);
    for (size_t i = 0; i < bytes; ++i) {
        auto it = sparse_mem_.find(canonical_mem_key_unlocked(src_dev + i));
        tmp[i] = (it != sparse_mem_.end()) ? it->second : 0;
    }
    for (size_t i = 0; i < bytes; ++i) {
        sparse_mem_[canonical_mem_key_unlocked(dst_dev + i)] = tmp[i];
    }
}

void FakeCudaDriverAdapter::memset_d8(uint64_t dst_dev, uint8_t value, size_t bytes, void* /*stream*/) {
    std::lock_guard<std::mutex> lk(mu_);
    if (value == 0) {
        for (size_t i = 0; i < bytes; ++i) sparse_mem_.erase(canonical_mem_key_unlocked(dst_dev + i));
    } else {
        for (size_t i = 0; i < bytes; ++i) sparse_mem_[canonical_mem_key_unlocked(dst_dev + i)] = value;
    }
}

void FakeCudaDriverAdapter::memset_d32(uint64_t dst_dev, uint32_t value, size_t count_words, void* /*stream*/) {
    std::lock_guard<std::mutex> lk(mu_);
    uint8_t b[4];
    std::memcpy(b, &value, 4);
    for (size_t w = 0; w < count_words; ++w) {
        for (size_t k = 0; k < 4; ++k) {
            sparse_mem_[canonical_mem_key_unlocked(dst_dev + w * 4 + k)] = b[k];
        }
    }
}

uint64_t FakeCudaDriverAdapter::module_load_ptx_or_cubin(const void* image, size_t size_bytes) {
    uint64_t sym_ptr = mem_alloc(8);
    std::lock_guard<std::mutex> lk(mu_);
    uint64_t h = next_handle_++;
    FakeModule fm;
    if (image) {
        if (size_bytes > 0) {
            fm.ptx.assign(static_cast<const char*>(image), size_bytes);
        } else {
            fm.ptx = std::string(static_cast<const char*>(image));
        }
    }
    fm.globals["__kg_ctx_global"] = sym_ptr;
    modules_[h] = std::move(fm);
    return h;
}

void FakeCudaDriverAdapter::module_unload(uint64_t mod_handle) {
    uint64_t sym_to_free = 0;
    {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = modules_.find(mod_handle);
        if (it == modules_.end()) return;
        auto git = it->second.globals.find("__kg_ctx_global");
        if (git != it->second.globals.end()) sym_to_free = git->second;
        modules_.erase(it);
    }
    if (sym_to_free) mem_free(sym_to_free);
}

uint64_t FakeCudaDriverAdapter::module_get_function(uint64_t mod_handle, const std::string& func_name) {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = modules_.find(mod_handle);
    if (it == modules_.end()) {
        throw std::runtime_error("FakeCudaDriverAdapter::module_get_function: invalid module");
    }
    // Verify the entry actually exists in the rewritten PTX if PTX text was loaded
    const bool is_elf = (it->second.ptx.size() >= 4 &&
                         it->second.ptx[0] == '\x7f' &&
                         it->second.ptx[1] == 'E' &&
                         it->second.ptx[2] == 'L' &&
                         it->second.ptx[3] == 'F');
    if (!it->second.ptx.empty() && !is_elf &&
        it->second.ptx.find(".entry") != std::string::npos &&
        it->second.ptx.find(func_name) == std::string::npos) {
        throw std::runtime_error("FakeCudaDriverAdapter::module_get_function: missing entry " + func_name);
    }
    uint64_t fh = next_handle_++;
    funcs_[fh] = FakeFunc{mod_handle, func_name};
    return fh;
}

uint64_t FakeCudaDriverAdapter::module_get_global(uint64_t mod_handle, const std::string& sym_name, size_t* out_bytes) {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = modules_.find(mod_handle);
    if (it == modules_.end()) {
        throw std::runtime_error("FakeCudaDriverAdapter::module_get_global: invalid module");
    }
    auto git = it->second.globals.find(sym_name);
    if (git == it->second.globals.end()) {
        throw std::runtime_error("FakeCudaDriverAdapter::module_get_global: missing symbol " + sym_name);
    }
    if (out_bytes) *out_bytes = 8;
    return git->second;
}

void FakeCudaDriverAdapter::func_set_max_dynamic_smem(uint64_t fn_handle, uint32_t bytes) {
    std::lock_guard<std::mutex> lk(mu_);
    func_max_smem_[fn_handle] = bytes;
}

int FakeCudaDriverAdapter::launch_kernel(uint64_t fn_handle,
                                         const LaunchDims& /*dims*/,
                                         void* /*stream*/,
                                         void** kernel_params,
                                         void** /*extra*/) {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = funcs_.find(fn_handle);
    if (it == funcs_.end()) return 1;
    last_launched_func_ = it->second.name;
    last_launched_fn_handle_ = fn_handle;
    ++launch_count_;
    last_launched_u64_params_.clear();

    bool last_param_is_kg_ctx = false;
    auto mit = modules_.find(it->second.mod_handle);
    if (kernel_params && mit != modules_.end() && !mit->second.ptx.empty()) {
        const std::string& ptx = mit->second.ptx;
        size_t epos = ptx.find(".entry " + it->second.name);
        size_t lp = (epos != std::string::npos) ? ptx.find('(', epos) : std::string::npos;
        size_t rp = (lp != std::string::npos) ? ptx.find(')', lp) : std::string::npos;
        if (lp != std::string::npos && rp != std::string::npos && rp > lp) {
            std::string pblk = ptx.substr(lp + 1, rp - lp - 1);
            size_t cur = 0;
            size_t pidx = 0;
            while (cur < pblk.size()) {
                size_t cm = pblk.find(',', cur);
                std::string item = (cm == std::string::npos) ? pblk.substr(cur) : pblk.substr(cur, cm - cur);
                if (item.find(".param") != std::string::npos) {
                    uint64_t val = 0;
                    if (kernel_params[pidx] != nullptr) {
                        if (item.find(".u64") != std::string::npos ||
                            item.find(".b64") != std::string::npos ||
                            item.find(".s64") != std::string::npos ||
                            item.find(".f64") != std::string::npos) {
                            std::memcpy(&val, kernel_params[pidx], 8);
                        } else {
                            uint32_t v32 = 0;
                            std::memcpy(&v32, kernel_params[pidx], 4);
                            val = v32;
                        }
                    }
                    last_launched_u64_params_.push_back(val);
                    last_param_is_kg_ctx = (item.find("kg_ctx") != std::string::npos);
                    ++pidx;
                }
                if (cm == std::string::npos) break;
                cur = cm + 1;
            }
        }
    }

    if (injected_fault_bitmap_ != 0u) {
        const uint32_t fault_bm = injected_fault_bitmap_;
        const uint64_t fault_addr = injected_fault_addr_;
        const uint32_t fault_pc = injected_fault_pc_id_;
        injected_fault_bitmap_ = 0u;
        injected_fault_addr_ = 0ULL;
        injected_fault_pc_id_ = 0u;

        auto read_mem = [&](void* dst, uint64_t addr, size_t n) {
            uint8_t* p = static_cast<uint8_t*>(dst);
            for (size_t i = 0; i < n; ++i) {
                auto sit = sparse_mem_.find(canonical_mem_key_unlocked(addr + i));
                p[i] = (sit != sparse_mem_.end()) ? sit->second : 0;
            }
        };
        auto write_mem = [&](uint64_t addr, const void* src, size_t n) {
            const uint8_t* p = static_cast<const uint8_t*>(src);
            for (size_t i = 0; i < n; ++i) {
                sparse_mem_[canonical_mem_key_unlocked(addr + i)] = p[i];
            }
        };
        auto is_linear_ctx_ptr = [&](uint64_t ptr) -> bool {
            if (ptr == 0) return false;
            auto lit = linear_allocs_.upper_bound(ptr);
            if (lit == linear_allocs_.begin()) return false;
            --lit;
            return (ptr >= lit->first && ptr + 64ULL <= lit->first + lit->second.size());
        };

        uint64_t target_dctx = 0;
        if (last_param_is_kg_ctx && !last_launched_u64_params_.empty() && last_launched_u64_params_.back() != 0) {
            target_dctx = last_launched_u64_params_.back();
        }
        if (target_dctx == 0 && mit != modules_.end()) {
            auto git = mit->second.globals.find("__kg_ctx_global");
            if (git != mit->second.globals.end() && git->second != 0) {
                uint64_t gctx = 0;
                read_mem(&gctx, git->second, sizeof(gctx));
                if (gctx != 0) {
                    target_dctx = gctx;
                }
            }
        }
        if (target_dctx == 0 && !last_launched_u64_params_.empty() &&
            is_linear_ctx_ptr(last_launched_u64_params_.back())) {
            target_dctx = last_launched_u64_params_.back();
        }

        if (target_dctx != 0) {
            uint32_t cur_bm = 0;
            uint32_t cur_cnt = 0;
            read_mem(&cur_bm, target_dctx + ctx_off::FAULT_BITMAP, sizeof(cur_bm));
            read_mem(&cur_cnt, target_dctx + ctx_off::FAULT_COUNT, sizeof(cur_cnt));
            cur_bm |= fault_bm;
            cur_cnt += 1u;
            const uint32_t abort_v = 1u;
            write_mem(target_dctx + ctx_off::FAULT_BITMAP, &cur_bm, sizeof(cur_bm));
            write_mem(target_dctx + ctx_off::FAULT_COUNT, &cur_cnt, sizeof(cur_cnt));
            write_mem(target_dctx + ctx_off::FIRST_FAULT_ADDR, &fault_addr, sizeof(fault_addr));
            write_mem(target_dctx + ctx_off::FIRST_FAULT_PC_ID, &fault_pc, sizeof(fault_pc));
            write_mem(target_dctx + ctx_off::ABORT_FLAG, &abort_v, sizeof(abort_v));
        }
    }

    return 0;
}

uint64_t FakeCudaDriverAdapter::event_create() {
    std::lock_guard<std::mutex> lk(mu_);
    uint64_t eh = next_handle_++;
    events_.insert(eh);
    return eh;
}

void FakeCudaDriverAdapter::event_destroy(uint64_t ev_handle) {
    std::lock_guard<std::mutex> lk(mu_);
    events_.erase(ev_handle);
    pending_events_.erase(ev_handle);
}

void FakeCudaDriverAdapter::event_record(uint64_t ev_handle, void* /*stream*/) {
    std::lock_guard<std::mutex> lk(mu_);
    if (events_pending_until_sync_ && ev_handle != 0) {
        pending_events_.insert(ev_handle);
    }
}

bool FakeCudaDriverAdapter::event_query_ready(uint64_t ev_handle) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!capturing_streams_.empty()) {
        ++event_query_calls_during_capture_;
    }
    return pending_events_.count(ev_handle) == 0;
}

void FakeCudaDriverAdapter::event_synchronize(uint64_t ev_handle) {
    std::lock_guard<std::mutex> lk(mu_);
    ++event_sync_calls_;
    if (!capturing_streams_.empty()) {
        ++event_sync_calls_during_capture_;
    }
    pending_events_.erase(ev_handle);
}

double FakeCudaDriverAdapter::event_elapsed_ms(uint64_t /*start_ev*/, uint64_t /*end_ev*/) {
    std::lock_guard<std::mutex> lk(mu_);
    return event_elapsed_ms_;
}

void FakeCudaDriverAdapter::set_max_granules(size_t max_granules) {
    std::lock_guard<std::mutex> lk(mu_);
    max_granules_ = max_granules;
}

void FakeCudaDriverAdapter::set_stream_capturing(void* stream, bool capturing) {
    std::lock_guard<std::mutex> lk(mu_);
    if (capturing) {
        capturing_streams_[stream] = next_capture_id_++;
    } else {
        capturing_streams_.erase(stream);
    }
}

void FakeCudaDriverAdapter::set_events_pending_until_sync(bool pending) {
    std::lock_guard<std::mutex> lk(mu_);
    events_pending_until_sync_ = pending;
    if (!pending) pending_events_.clear();
}

void FakeCudaDriverAdapter::set_next_launch_fault(uint32_t fault_bitmap, uint64_t fault_addr, uint32_t pc_id) {
    std::lock_guard<std::mutex> lk(mu_);
    injected_fault_bitmap_ = fault_bitmap;
    injected_fault_addr_ = fault_addr;
    injected_fault_pc_id_ = pc_id;
}

void FakeCudaDriverAdapter::set_sync_error_code(int rc) {
    std::lock_guard<std::mutex> lk(mu_);
    sync_error_code_ = rc;
}

void FakeCudaDriverAdapter::set_event_elapsed_ms(double ms) {
    std::lock_guard<std::mutex> lk(mu_);
    event_elapsed_ms_ = ms;
}

uint32_t FakeCudaDriverAdapter::event_sync_calls() const {
    std::lock_guard<std::mutex> lk(mu_);
    return event_sync_calls_;
}

uint32_t FakeCudaDriverAdapter::event_query_calls_during_capture() const {
    std::lock_guard<std::mutex> lk(mu_);
    return event_query_calls_during_capture_;
}

uint32_t FakeCudaDriverAdapter::event_sync_calls_during_capture() const {
    std::lock_guard<std::mutex> lk(mu_);
    return event_sync_calls_during_capture_;
}

uint32_t FakeCudaDriverAdapter::mem_alloc_calls_during_capture() const {
    std::lock_guard<std::mutex> lk(mu_);
    return mem_alloc_calls_during_capture_;
}

std::vector<std::pair<void*, uint64_t>> FakeCudaDriverAdapter::stream_wait_events() const {
    std::lock_guard<std::mutex> lk(mu_);
    return stream_wait_events_;
}

std::vector<std::pair<const void*, size_t>> FakeCudaDriverAdapter::captured_htod_sources() const {
    std::lock_guard<std::mutex> lk(mu_);
    return captured_htod_sources_;
}

uint32_t FakeCudaDriverAdapter::query_va_perms(uint64_t addr) const {
    std::lock_guard<std::mutex> lk(mu_);
    for (const auto& kv : va_mappings_) {
        if (addr >= kv.first && addr < kv.first + kv.second.bytes) {
            return kv.second.perms;
        }
    }
    return KG_PERM_NONE;
}

size_t FakeCudaDriverAdapter::live_granule_count() const {
    std::lock_guard<std::mutex> lk(mu_);
    return live_granules_.size();
}

size_t FakeCudaDriverAdapter::active_va_reservations() const {
    std::lock_guard<std::mutex> lk(mu_);
    return va_reservations_.size();
}

size_t FakeCudaDriverAdapter::loaded_module_count() const {
    std::lock_guard<std::mutex> lk(mu_);
    return modules_.size();
}

std::string FakeCudaDriverAdapter::last_launched_func_name() const {
    std::lock_guard<std::mutex> lk(mu_);
    return last_launched_func_;
}

uint64_t FakeCudaDriverAdapter::last_launched_fn_handle() const {
    std::lock_guard<std::mutex> lk(mu_);
    return last_launched_fn_handle_;
}

uint32_t FakeCudaDriverAdapter::launch_count() const {
    std::lock_guard<std::mutex> lk(mu_);
    return launch_count_;
}

uint32_t FakeCudaDriverAdapter::max_dynamic_smem_for(uint64_t fn_handle) const {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = func_max_smem_.find(fn_handle);
    return (it != func_max_smem_.end()) ? it->second : 0u;
}

uint64_t FakeCudaDriverAdapter::last_ctx_global_value(uint64_t mod_handle) const {
    uint64_t sym_ptr = 0;
    {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = modules_.find(mod_handle);
        if (it == modules_.end()) return 0;
        auto git = it->second.globals.find("__kg_ctx_global");
        if (git == it->second.globals.end()) return 0;
        sym_ptr = git->second;
    }
    uint64_t val = 0;
    const_cast<FakeCudaDriverAdapter*>(this)->memcpy_dtoh(&val, sym_ptr, sizeof(val), nullptr);
    return val;
}

uint64_t FakeCudaDriverAdapter::last_launched_extra_u64_param(size_t param_idx) const {
    std::lock_guard<std::mutex> lk(mu_);
    if (param_idx >= last_launched_u64_params_.size()) return 0;
    return last_launched_u64_params_[param_idx];
}

uint32_t FakeCudaDriverAdapter::synchronize_context_calls() const {
    std::lock_guard<std::mutex> lk(mu_);
    return sync_ctx_calls_;
}

uint32_t FakeCudaDriverAdapter::synchronize_stream_calls() const {
    std::lock_guard<std::mutex> lk(mu_);
    return sync_stream_calls_;
}

std::vector<std::tuple<uint64_t, size_t, uint32_t>> FakeCudaDriverAdapter::mem_set_access_log() const {
    std::lock_guard<std::mutex> lk(mu_);
    return mem_set_access_log_;
}

void FakeCudaDriverAdapter::reset_counters() {
    std::lock_guard<std::mutex> lk(mu_);
    sync_ctx_calls_ = 0;
    sync_stream_calls_ = 0;
    launch_count_ = 0;
    event_sync_calls_ = 0;
    event_query_calls_during_capture_ = 0;
    event_sync_calls_during_capture_ = 0;
    mem_alloc_calls_during_capture_ = 0;
    stream_wait_events_.clear();
    captured_htod_sources_.clear();
    mem_set_access_log_.clear();
    pending_events_.clear();
}

} // namespace kernelguard
