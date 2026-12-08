#include "kernelguard/ptx_rewriter.hpp"

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#ifdef __linux__
#include <dlfcn.h>
#endif

namespace kernelguard {

namespace {

// Pure-C++ RFC/standard LZ4 raw block decompressor (zero external library dependency).
// Returns decompressed byte count on success, or -1 on malformed/truncated input.
int64_t decompress_lz4_block(const uint8_t* src, size_t src_size,
                             uint8_t* dst, size_t dst_cap) {
    size_t ip = 0;
    size_t op = 0;
    while (ip < src_size) {
        uint8_t token = src[ip++];
        size_t lit_len = token >> 4;
        if (lit_len == 15) {
            uint8_t s = 255;
            while (s == 255) {
                if (ip >= src_size) return -1;
                s = src[ip++];
                lit_len += s;
                if (lit_len > dst_cap) return -1;
            }
        }
        if (ip + lit_len > src_size || op + lit_len > dst_cap) return -1;
        if (lit_len > 0) {
            std::memcpy(dst + op, src + ip, lit_len);
            ip += lit_len;
            op += lit_len;
        }
        if (ip >= src_size) break; // End of block (final sequence has literals only)

        if (ip + 2 > src_size) return -1;
        uint16_t offset = static_cast<uint16_t>(src[ip]) |
                          (static_cast<uint16_t>(src[ip + 1]) << 8);
        ip += 2;
        if (offset == 0 || offset > op) return -1;

        size_t match_len = (token & 0x0Fu) + 4u;
        if ((token & 0x0Fu) == 15u) {
            uint8_t s = 255;
            while (s == 255) {
                if (ip >= src_size) return -1;
                s = src[ip++];
                match_len += s;
                if (match_len > dst_cap) return -1;
            }
        }
        if (op + match_len > dst_cap) return -1;
        // Byte-by-byte copy handles overlapping RLE matches (e.g. offset == 1)
        for (size_t k = 0; k < match_len; ++k) {
            dst[op] = dst[op - offset];
            ++op;
        }
    }
    return static_cast<int64_t>(op);
}

bool decompress_zstd_dynamic(const uint8_t* src, size_t src_size,
                             std::vector<uint8_t>& out, size_t dst_cap) {
#ifdef __linux__
    using ZstdDecompressFn = size_t (*)(void*, size_t, const void*, size_t);
    using ZstdIsErrorFn = unsigned (*)(size_t);
    static ZstdDecompressFn zstd_decomp = nullptr;
    static ZstdIsErrorFn zstd_is_err = nullptr;
    static bool initialized = false;
    if (!initialized) {
        initialized = true;
        void* h = dlopen("libzstd.so.1", RTLD_LAZY | RTLD_LOCAL);
        if (!h) h = dlopen("libzstd.so", RTLD_LAZY | RTLD_LOCAL);
        if (h) {
            zstd_decomp = reinterpret_cast<ZstdDecompressFn>(dlsym(h, "ZSTD_decompress"));
            zstd_is_err = reinterpret_cast<ZstdIsErrorFn>(dlsym(h, "ZSTD_isError"));
        }
    }
    if (!zstd_decomp) return false;
    out.resize(dst_cap);
    size_t rc = zstd_decomp(out.data(), dst_cap, src, src_size);
    if (zstd_is_err ? (zstd_is_err(rc) != 0) : (rc > dst_cap)) {
        out.clear();
        return false;
    }
    out.resize(rc);
    return true;
#else
    (void)src; (void)src_size; (void)out; (void)dst_cap;
    return false;
#endif
}

const uint8_t* unwrap_fatbin_ptr(const void* fat_cubin) {
    if (!fat_cubin) return nullptr;
    const uint8_t* ptr = static_cast<const uint8_t*>(fat_cubin);
    uint32_t magic = 0;
    std::memcpy(&magic, ptr, sizeof(magic));
    // Unwrap __fatBinC_Wrapper_t (magic 0x466243B1) pointing to inner fatbin header at offset 8
    if (magic == 0x466243B1u) {
        const void* inner = nullptr;
        std::memcpy(&inner, ptr + 8, sizeof(inner));
        if (!inner) return nullptr;
        ptr = static_cast<const uint8_t*>(inner);
        std::memcpy(&magic, ptr, sizeof(magic));
    }
    if (magic != 0xBA55ED50u) return nullptr;
    return ptr;
}

int parse_ptx_target_sm(const std::string& ptx) {
    // Scan header directives before first function body for `.target sm_XX` / `.target compute_XX`.
    bool in_block_comment = false;
    size_t pos = 0;
    const size_t limit = std::min<size_t>(ptx.size(), 65536u);
    while (pos < limit) {
        size_t eol = ptx.find('\n', pos);
        if (eol == std::string::npos || eol > limit) eol = limit;
        std::string line;
        line.reserve(eol - pos);
        for (size_t i = pos; i < eol; ++i) {
            if (in_block_comment) {
                if (ptx[i] == '*' && i + 1 < eol && ptx[i + 1] == '/') {
                    in_block_comment = false;
                    ++i;
                }
                continue;
            }
            if (ptx[i] == '/' && i + 1 < eol && ptx[i + 1] == '/') {
                break;
            }
            if (ptx[i] == '/' && i + 1 < eol && ptx[i + 1] == '*') {
                in_block_comment = true;
                ++i;
                continue;
            }
            line.push_back(ptx[i]);
        }
        size_t i = 0;
        while (i < line.size() && std::isspace(static_cast<unsigned char>(line[i]))) ++i;
        if (i < line.size()) {
            if (line.compare(i, 6, ".entry") == 0 || line.compare(i, 5, ".func") == 0) {
                break;
            }
            if (line.compare(i, 7, ".target") == 0 &&
                (i + 7 == line.size() || std::isspace(static_cast<unsigned char>(line[i + 7])))) {
                size_t j = i + 7;
                while (j < line.size() && std::isspace(static_cast<unsigned char>(line[j]))) ++j;
                size_t num_pos = std::string::npos;
                if (line.compare(j, 3, "sm_") == 0) {
                    num_pos = j + 3;
                } else if (line.compare(j, 8, "compute_") == 0) {
                    num_pos = j + 8;
                }
                if (num_pos != std::string::npos && num_pos < line.size() &&
                    std::isdigit(static_cast<unsigned char>(line[num_pos]))) {
                    int sm = 0;
                    while (num_pos < line.size() && std::isdigit(static_cast<unsigned char>(line[num_pos]))) {
                        sm = sm * 10 + (line[num_pos] - '0');
                        ++num_pos;
                        if (sm > 1000) break;
                    }
                    if (sm >= 20 && sm <= 1000) return sm;
                }
            }
        }
        if (eol >= limit) break;
        pos = eol + 1;
    }
    return 0;
}

int query_current_device_sm_dynamic() {
#ifdef __linux__
    // Query active CUDA device compute capability without linking libcuda (RTLD_NOLOAD keeps CPU tests GPU-free).
    void* h = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_NOLOAD);
    if (!h) return 0;
    using CtxGetDeviceFn = int (*)(int*);
    using DeviceGetFn = int (*)(int*, int);
    using DeviceGetAttrFn = int (*)(int*, int, int);
    auto fn_ctx_dev = reinterpret_cast<CtxGetDeviceFn>(dlsym(h, "cuCtxGetDevice"));
    auto fn_dev_get = reinterpret_cast<DeviceGetFn>(dlsym(h, "cuDeviceGet"));
    auto fn_dev_attr = reinterpret_cast<DeviceGetAttrFn>(dlsym(h, "cuDeviceGetAttribute"));
    if (!fn_dev_attr) return 0;
    int dev = 0;
    bool have_dev = (fn_ctx_dev && fn_ctx_dev(&dev) == 0);
    if (!have_dev) {
        have_dev = (fn_dev_get && fn_dev_get(&dev, 0) == 0);
    }
    if (!have_dev) return 0;
    int major = 0;
    int minor = 0;
    // CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR = 75, MINOR = 76
    if (fn_dev_attr(&major, 75, dev) == 0 && fn_dev_attr(&minor, 76, dev) == 0 && major > 0 && minor >= 0) {
        return major * 10 + minor;
    }
#endif
    return 0;
}

} // namespace

bool looks_like_ptx_image(const void* image, std::string& out_ptx) {
    if (!image) return false;
    const char* s = static_cast<const char*>(image);
    // Reject obvious binary container magics immediately (ELF, Fatbin, ZSTD)
    uint32_t magic = 0;
    std::memcpy(&magic, s, sizeof(magic));
    if (magic == 0x464C457Fu || magic == 0xBA55ED50u || magic == 0x466243B1u || magic == 0xFD2FB528u) {
        return false;
    }

    size_t probe_len = 0;
    while (probe_len < 4096 && s[probe_len] != '\0') {
        unsigned char c = static_cast<unsigned char>(s[probe_len]);
        // Allow printable ASCII, whitespace (\t\n\v\f\r), and UTF-8 bytes (>=0x80) inside comments
        if (c < 9 || (c > 13 && c < 32) || c == 127) return false;
        ++probe_len;
    }
    if (probe_len < 16) return false;
    std::string head(s, probe_len);
    if (head.find(".version") == std::string::npos && head.find(".target") == std::string::npos) {
        return false;
    }
    out_ptx = std::string(s);
    return true;
}

bool fatbin_has_any_code(const void* fat_cubin) {
    const uint8_t* ptr = unwrap_fatbin_ptr(fat_cubin);
    if (!ptr) return false;
    uint16_t header_size = 0;
    uint64_t fat_size = 0;
    std::memcpy(&header_size, ptr + 6, sizeof(header_size));
    std::memcpy(&fat_size, ptr + 8, sizeof(fat_size));
    if (header_size < 16 || fat_size == 0 || fat_size > (512ULL << 20)) return false;

    const uint64_t total_size = static_cast<uint64_t>(header_size) + fat_size;
    uint64_t off = header_size;
    while (off <= total_size && total_size - off >= 64ULL) {
        uint16_t kind = 0;
        uint32_t sec_hdr_size = 0;
        uint64_t payload_size = 0;
        std::memcpy(&kind, ptr + off + 0, 2);
        std::memcpy(&sec_hdr_size, ptr + off + 4, 4);
        std::memcpy(&payload_size, ptr + off + 8, 8);
        if (sec_hdr_size == 0 || sec_hdr_size > total_size - off ||
            payload_size > total_size - off - sec_hdr_size) {
            break;
        }
        if ((kind == 1 || kind == 2 || kind == 4) && payload_size > 0) {
            return true;
        }
        off += static_cast<uint64_t>(sec_hdr_size) + payload_size;
    }
    return false;
}

bool extract_ptx_from_fatbin(const void* fat_cubin, std::string& out_ptx, int target_sm) {
    const uint8_t* ptr = unwrap_fatbin_ptr(fat_cubin);
    if (!ptr) return false;

    uint16_t header_size = 0;
    uint64_t fat_size = 0;
    std::memcpy(&header_size, ptr + 6, sizeof(header_size));
    std::memcpy(&fat_size, ptr + 8, sizeof(fat_size));
    if (header_size < 16 || fat_size == 0 || fat_size > (512ULL << 20)) return false;

    struct PtxCandidate {
        std::string ptx;
        int sm = 0;
    };
    std::vector<PtxCandidate> candidates;

    const uint64_t total_size = static_cast<uint64_t>(header_size) + fat_size;
    uint64_t off = header_size;
    while (off <= total_size && total_size - off >= 64ULL) {
        uint16_t kind = 0;
        uint32_t sec_hdr_size = 0;
        uint64_t payload_size = 0;
        uint32_t comp_size = 0;
        uint32_t hdr_sm = 0;
        uint32_t word28 = 0;
        uint32_t flags40 = 0;
        uint64_t decomp_size = 0;
        std::memcpy(&kind, ptr + off + 0, 2);
        std::memcpy(&sec_hdr_size, ptr + off + 4, 4);
        std::memcpy(&payload_size, ptr + off + 8, 8);
        std::memcpy(&comp_size, ptr + off + 16, 4);
        std::memcpy(&hdr_sm, ptr + off + 24, 4);
        std::memcpy(&word28, ptr + off + 28, 4);
        std::memcpy(&flags40, ptr + off + 40, 4);
        std::memcpy(&decomp_size, ptr + off + 56, 8);

        if (sec_hdr_size == 0 || sec_hdr_size > total_size - off ||
            payload_size > total_size - off - sec_hdr_size) {
            break;
        }

        if (kind == 1 && payload_size > 16) {
            const uint8_t* pdata = ptr + off + sec_hdr_size;
            uint32_t pmagic = 0;
            std::memcpy(&pmagic, pdata, sizeof(pmagic));

            const bool is_zstd = ((flags40 & 0x8000u) != 0) || (pmagic == 0xFD2FB528u);
            const bool is_lz4  = ((flags40 & 0x2000u) != 0) ||
                                 (flags40 == 0 && decomp_size == 0 && (word28 & 0x2000u) != 0);

            std::string candidate;
            if (is_zstd) {
                size_t src_len = (comp_size > 0 && comp_size <= payload_size)
                                     ? static_cast<size_t>(comp_size)
                                     : static_cast<size_t>(payload_size);
                size_t dst_cap = (decomp_size > 0 && decomp_size <= (64ULL << 20))
                                     ? static_cast<size_t>(decomp_size)
                                     : std::min<size_t>(src_len * 16u + 4096u, 64ULL << 20);
                std::vector<uint8_t> dec;
                if (decompress_zstd_dynamic(pdata, src_len, dec, dst_cap) && !dec.empty()) {
                    size_t len = strnlen(reinterpret_cast<const char*>(dec.data()), dec.size());
                    candidate.assign(reinterpret_cast<const char*>(dec.data()), len);
                }
            } else if (is_lz4) {
                size_t src_len = (comp_size > 0 && comp_size <= payload_size)
                                     ? static_cast<size_t>(comp_size)
                                     : static_cast<size_t>(payload_size);
                size_t dst_cap = (decomp_size > 0 && decomp_size <= (64ULL << 20))
                                     ? static_cast<size_t>(decomp_size)
                                     : 0;
                if (dst_cap > 0) {
                    std::vector<uint8_t> dec(dst_cap, 0);
                    int64_t n = decompress_lz4_block(pdata, src_len, dec.data(), dst_cap);
                    if (n > 16) {
                        size_t len = strnlen(reinterpret_cast<const char*>(dec.data()), static_cast<size_t>(n));
                        candidate.assign(reinterpret_cast<const char*>(dec.data()), len);
                    }
                }
            } else {
                const char* ptx_ptr = reinterpret_cast<const char*>(pdata);
                size_t len = strnlen(ptx_ptr, static_cast<size_t>(payload_size));
                candidate.assign(ptx_ptr, len);
            }

            if (candidate.find(".version") != std::string::npos) {
                int sm = parse_ptx_target_sm(candidate);
                if (sm == 0 && hdr_sm >= 20u && hdr_sm <= 1000u) {
                    sm = static_cast<int>(hdr_sm);
                }
                candidates.push_back(PtxCandidate{std::move(candidate), sm});
            }
        }
        off += sec_hdr_size + payload_size;
    }

    if (candidates.empty()) return false;
    if (candidates.size() == 1) {
        out_ptx = std::move(candidates[0].ptx);
        return true;
    }

    const int eff_target_sm = (target_sm > 0) ? target_sm : query_current_device_sm_dynamic();
    size_t best_idx = 0;
    if (eff_target_sm > 0) {
        // Select highest compatible architecture <= eff_target_sm
        int best_compat_sm = -1;
        for (size_t i = 0; i < candidates.size(); ++i) {
            const int sm = candidates[i].sm;
            if (sm > 0 && sm <= eff_target_sm && sm > best_compat_sm) {
                best_compat_sm = sm;
                best_idx = i;
            }
        }
        if (best_compat_sm < 0) {
            // No section <= eff_target_sm: fall back to lowest available positive SM (or first valid PTX)
            int lowest_sm = 0;
            for (size_t i = 0; i < candidates.size(); ++i) {
                const int sm = candidates[i].sm;
                if (sm > 0 && (lowest_sm == 0 || sm < lowest_sm)) {
                    lowest_sm = sm;
                    best_idx = i;
                }
            }
        }
    } else {
        // Device SM unavailable: select lowest positive SM (most portable PTX) or first valid PTX
        int lowest_sm = 0;
        for (size_t i = 0; i < candidates.size(); ++i) {
            const int sm = candidates[i].sm;
            if (sm > 0 && (lowest_sm == 0 || sm < lowest_sm)) {
                lowest_sm = sm;
                best_idx = i;
            }
        }
    }

    out_ptx = std::move(candidates[best_idx].ptx);
    return true;
}

} // namespace kernelguard
