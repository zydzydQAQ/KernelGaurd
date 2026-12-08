#include "ptx_ir_internal.hpp"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <climits>
#include <cstdlib>
#include <sstream>
#include <utility>

namespace kernelguard {

std::string trim_ws(const std::string& s) {
    size_t b = 0;
    while (b < s.size() && std::isspace(static_cast<unsigned char>(s[b]))) ++b;
    size_t e = s.size();
    while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) --e;
    return s.substr(b, e - b);
}

bool parse_ptx_int64(const std::string& s, int64_t& out) {
    std::string t = trim_ws(s);
    if (t.empty() || t[0] == '%') return false;
    size_t pos = 0;
    const size_t n = t.size();
    bool neg = false;
    if (t[pos] == '+' || t[pos] == '-') {
        neg = (t[pos] == '-');
        ++pos;
    }
    if (pos >= n || !std::isdigit(static_cast<unsigned char>(t[pos]))) return false;

    int base = 10;
    size_t digits_start = pos;
    if (t[pos] == '0' && pos + 1 < n) {
        char c1 = t[pos + 1];
        if (c1 == 'x' || c1 == 'X') {
            base = 16;
            pos += 2;
            digits_start = pos;
            while (pos < n && std::isxdigit(static_cast<unsigned char>(t[pos]))) ++pos;
            if (pos == digits_start) return false;
        } else if (c1 == 'b' || c1 == 'B') {
            base = 2;
            pos += 2;
            digits_start = pos;
            while (pos < n && (t[pos] == '0' || t[pos] == '1')) ++pos;
            if (pos == digits_start) return false;
        } else if (std::isdigit(static_cast<unsigned char>(c1))) {
            base = 8;
            ++pos;
            digits_start = pos;
            while (pos < n && t[pos] >= '0' && t[pos] <= '7') ++pos;
            if (pos < n && std::isdigit(static_cast<unsigned char>(t[pos]))) return false; // invalid octal digit (8/9)
        } else {
            ++pos; // single '0' followed by suffix (e.g. 0U)
        }
    } else {
        while (pos < n && std::isdigit(static_cast<unsigned char>(t[pos]))) ++pos;
    }
    std::string num_tok = t.substr(digits_start, pos - digits_start);
    while (pos < n && (t[pos] == 'U' || t[pos] == 'u' || t[pos] == 'L' || t[pos] == 'l')) ++pos;
    if (pos != n) return false;

    errno = 0;
    char* endp = nullptr;
    unsigned long long uval = std::strtoull(num_tok.c_str(), &endp, base);
    if (errno == ERANGE || endp != num_tok.c_str() + num_tok.size()) return false;
    if (!neg) {
        if (uval > static_cast<unsigned long long>(INT64_MAX)) return false;
        out = static_cast<int64_t>(uval);
    } else {
        const unsigned long long abs_min = static_cast<unsigned long long>(INT64_MAX) + 1ULL;
        if (uval > abs_min) return false;
        if (uval == abs_min) out = INT64_MIN;
        else out = -static_cast<int64_t>(uval);
    }
    return true;
}

namespace {

std::string strip_comments_stateful(const std::string& line, bool& in_block_comment) {
    std::string out;
    out.reserve(line.size());
    bool in_str = false;
    size_t i = 0;
    while (i < line.size()) {
        if (in_block_comment) {
            size_t end = line.find("*/", i);
            if (end == std::string::npos) {
                return out;
            }
            in_block_comment = false;
            i = end + 2;
            out.push_back(' ');
            continue;
        }
        if (in_str) {
            if (line[i] == '\\') {
                out.push_back(line[i++]);
                if (i < line.size()) out.push_back(line[i++]);
                continue;
            }
            if (line[i] == '"') {
                in_str = false;
                out.push_back(line[i++]);
                continue;
            }
            out.push_back(line[i++]);
            continue;
        }
        if (line[i] == '"') {
            in_str = true;
            out.push_back(line[i++]);
            continue;
        }
        if (i + 1 < line.size() && line[i] == '/' && line[i + 1] == '/') {
            break;
        }
        if (i + 1 < line.size() && line[i] == '/' && line[i + 1] == '*') {
            size_t end = line.find("*/", i + 2);
            if (end == std::string::npos) {
                in_block_comment = true;
                break;
            }
            i = end + 2;
            out.push_back(' ');
            continue;
        }
        out.push_back(line[i++]);
    }
    return out;
}

std::vector<std::string> split_by_char(const std::string& s, char delim) {
    std::vector<std::string> parts;
    std::string cur;
    int brace_depth = 0;
    int bracket_depth = 0;
    int paren_depth = 0;
    for (char c : s) {
        if (c == '{') ++brace_depth;
        else if (c == '}' && brace_depth > 0) --brace_depth;
        else if (c == '[') ++bracket_depth;
        else if (c == ']' && bracket_depth > 0) --bracket_depth;
        else if (c == '(') ++paren_depth;
        else if (c == ')' && paren_depth > 0) --paren_depth;
        if (c == delim && brace_depth == 0 && bracket_depth == 0 && paren_depth == 0) {
            std::string t = trim_ws(cur);
            if (!t.empty()) parts.push_back(t);
            cur.clear();
        } else {
            cur.push_back(c);
        }
    }
    std::string t = trim_ws(cur);
    if (!t.empty()) parts.push_back(t);
    return parts;
}

std::vector<std::string> split_ws(const std::string& s) {
    std::vector<std::string> out;
    std::istringstream iss(s);
    std::string tok;
    while (iss >> tok) out.push_back(tok);
    return out;
}

bool is_reg_token(const std::string& tok) {
    return !tok.empty() && tok[0] == '%';
}

std::string normalize_reg(const std::string& raw) {
    std::string s = trim_ws(raw);
    if (!s.empty() && (s[0] == '-' || s[0] == '!' || s[0] == '~')) {
        s = trim_ws(s.substr(1));
    }
    while (!s.empty() && (s.back() == ',' || s.back() == ';' || s.back() == ')' || s.back() == '}')) {
        s.pop_back();
    }
    while (!s.empty() && (s.front() == '{' || s.front() == '(')) {
        s.erase(s.begin());
    }
    return trim_ws(s);
}

std::vector<std::string> extract_regs_from_operand(const std::string& op) {
    std::vector<std::string> regs;
    std::string s = trim_ws(op);
    if (s.empty()) return regs;
    if ((s.front() == '{' && s.back() == '}') || (s.front() == '(' && s.back() == ')')) {
        auto elems = split_by_char(s.substr(1, s.size() - 2), ',');
        for (const auto& e : elems) {
            std::string r = normalize_reg(e);
            if (is_reg_token(r)) regs.push_back(r);
        }
        return regs;
    }
    size_t lb = s.find('[');
    size_t rb = s.rfind(']');
    if (lb != std::string::npos && rb != std::string::npos && rb > lb) {
        std::string inner = trim_ws(s.substr(lb + 1, rb - lb - 1));
        size_t i = 0;
        while (i < inner.size()) {
            if (inner[i] == '%') {
                size_t start = i++;
                while (i < inner.size() &&
                       (std::isalnum(static_cast<unsigned char>(inner[i])) ||
                        inner[i] == '_' || inner[i] == '$' || inner[i] == '.')) {
                    ++i;
                }
                regs.push_back(inner.substr(start, i - start));
            } else {
                ++i;
            }
        }
        return regs;
    }
    size_t bar = s.find('|');
    if (bar != std::string::npos) {
        std::string a = normalize_reg(s.substr(0, bar));
        std::string b = normalize_reg(s.substr(bar + 1));
        if (is_reg_token(a)) regs.push_back(a);
        if (is_reg_token(b)) regs.push_back(b);
        return regs;
    }
    std::string r = normalize_reg(s);
    if (is_reg_token(r)) regs.push_back(r);
    return regs;
}

bool is_ptx_ident_char(char c) {
    return std::isalnum(static_cast<unsigned char>(c)) || c == '_' || c == '$' || c == '%' || c == '.';
}

bool parse_mem_bracket(const std::string& op,
                       std::string& base_out,
                       bool& is_symbol_out,
                       int64_t& offset_out,
                       std::string& inner_expr_out) {
    std::string trimmed = trim_ws(op);
    if (trimmed.size() < 3 || trimmed.front() != '[' || trimmed.back() != ']') return false;
    // Reject nested or duplicate brackets
    if (trimmed.find('[', 1) != std::string::npos || trimmed.find(']') != trimmed.size() - 1) {
        return false;
    }
    inner_expr_out = trim_ws(trimmed.substr(1, trimmed.size() - 2));
    offset_out = 0;
    base_out.clear();
    is_symbol_out = false;
    if (inner_expr_out.empty()) return false;

    size_t pos = 0;
    const size_t n = inner_expr_out.size();
    auto skip_ws = [&]() {
        while (pos < n && std::isspace(static_cast<unsigned char>(inner_expr_out[pos]))) ++pos;
    };

    skip_ws();
    if (pos >= n) return false;
    // Base must be a register (%...) or valid symbol identifier (not a bare number or sign)
    char c0 = inner_expr_out[pos];
    if (std::isdigit(static_cast<unsigned char>(c0)) || c0 == '+' || c0 == '-') {
        return false;
    }
    size_t bstart = pos;
    while (pos < n && is_ptx_ident_char(inner_expr_out[pos])) ++pos;
    if (pos == bstart) return false;
    base_out = inner_expr_out.substr(bstart, pos - bstart);
    if (base_out == "%") return false;

    skip_ws();
    if (pos == n) {
        is_symbol_out = (base_out[0] != '%');
        return true;
    }

    // Parse sign(s) with arbitrary whitespace: e.g. "+ 16", "- 4", "+ - 16"
    bool neg = false;
    int sign_cnt = 0;
    while (pos < n && (inner_expr_out[pos] == '+' || inner_expr_out[pos] == '-')) {
        if (inner_expr_out[pos] == '-') neg = !neg;
        ++pos;
        ++sign_cnt;
        skip_ws();
    }
    if (sign_cnt == 0 || sign_cnt > 2 || pos >= n) return false;

    // Must be a single integer literal (hex 0x..., binary 0b..., octal 0..., or decimal)
    if (!std::isdigit(static_cast<unsigned char>(inner_expr_out[pos]))) return false;
    size_t digits_start = pos;
    int base = 10;
    if (inner_expr_out[pos] == '0' && pos + 1 < n) {
        char c1 = inner_expr_out[pos + 1];
        if (c1 == 'x' || c1 == 'X') {
            base = 16;
            pos += 2;
            digits_start = pos;
            while (pos < n && std::isxdigit(static_cast<unsigned char>(inner_expr_out[pos]))) ++pos;
            if (pos == digits_start) return false;
        } else if (c1 == 'b' || c1 == 'B') {
            base = 2;
            pos += 2;
            digits_start = pos;
            while (pos < n && (inner_expr_out[pos] == '0' || inner_expr_out[pos] == '1')) ++pos;
            if (pos == digits_start) return false;
        } else if (std::isdigit(static_cast<unsigned char>(c1))) {
            base = 8;
            ++pos;
            digits_start = pos;
            while (pos < n && inner_expr_out[pos] >= '0' && inner_expr_out[pos] <= '7') ++pos;
            if (pos < n && std::isdigit(static_cast<unsigned char>(inner_expr_out[pos]))) return false;
        } else {
            ++pos;
        }
    } else {
        while (pos < n && std::isdigit(static_cast<unsigned char>(inner_expr_out[pos]))) ++pos;
    }
    std::string num_tok = inner_expr_out.substr(digits_start, pos - digits_start);
    while (pos < n && (inner_expr_out[pos] == 'U' || inner_expr_out[pos] == 'u' ||
                       inner_expr_out[pos] == 'L' || inner_expr_out[pos] == 'l')) {
        ++pos;
    }
    skip_ws();
    // Fail-Closed if ANY trailing tokens remain (e.g. `[%rd1 + 4 + 8]` or `[%rd1 + 4 %r2]`)
    if (pos != n) return false;

    errno = 0;
    char* endp = nullptr;
    unsigned long long uval = std::strtoull(num_tok.c_str(), &endp, base);
    if (errno == ERANGE || endp != num_tok.c_str() + num_tok.size()) return false;

    if (!neg) {
        if (uval > static_cast<unsigned long long>(INT64_MAX)) return false;
        offset_out = static_cast<int64_t>(uval);
    } else {
        const unsigned long long abs_min = static_cast<unsigned long long>(INT64_MAX) + 1ULL;
        if (uval > abs_min) return false;
        if (uval == abs_min) offset_out = INT64_MIN;
        else offset_out = -static_cast<int64_t>(uval);
    }
    is_symbol_out = (base_out[0] != '%');
    return true;
}

bool parse_decl_var_and_dims(const std::string& decl_tail,
                             uint32_t elem_bytes,
                             std::string& name_out,
                             uint64_t& byte_size_out,
                             bool& unsized_array_out) {
    unsized_array_out = false;
    std::string s = trim_ws(decl_tail);
    size_t eq = s.find('=');
    if (eq != std::string::npos) s = trim_ws(s.substr(0, eq));
    while (!s.empty() && (s.back() == ';' || s.back() == ',')) s.pop_back();
    s = trim_ws(s);
    if (s.empty()) return false;

    size_t lb = s.find('[');
    if (lb == std::string::npos) {
        size_t sp = 0;
        while (sp < s.size() && !std::isspace(static_cast<unsigned char>(s[sp]))) ++sp;
        name_out = s.substr(0, sp);
        byte_size_out = elem_bytes;
        return !name_out.empty();
    }
    name_out = trim_ws(s.substr(0, lb));
    if (name_out.empty()) return false;
    uint64_t total_elems = 1;
    size_t pos = lb;
    while (pos < s.size()) {
        while (pos < s.size() && std::isspace(static_cast<unsigned char>(s[pos]))) ++pos;
        if (pos >= s.size()) break;
        if (s[pos] != '[') return false;
        size_t rb = s.find(']', pos + 1);
        if (rb == std::string::npos) return false;
        std::string dim_str = trim_ws(s.substr(pos + 1, rb - pos - 1));
        if (dim_str.empty()) {
            unsized_array_out = true;
            byte_size_out = 0;
            return true;
        }
        int64_t dim_v = 0;
        if (!parse_ptx_int64(dim_str, dim_v) || dim_v < 0) return false;
        uint64_t dv = static_cast<uint64_t>(dim_v);
        if (dv > 0 && total_elems > UINT64_MAX / dv) return false;
        total_elems *= dv;
        pos = rb + 1;
    }
    if (elem_bytes > 0 && total_elems > UINT64_MAX / elem_bytes) return false;
    byte_size_out = total_elems * elem_bytes;
    return true;
}

std::vector<std::string> split_dot_modifiers(const std::string& tok) {
    std::vector<std::string> out;
    if (tok.empty() || tok[0] != '.') return out;
    size_t i = 0;
    while (i < tok.size()) {
        if (tok[i] != '.') { ++i; continue; }
        size_t j = i + 1;
        while (j < tok.size() && tok[j] != '.') ++j;
        out.push_back(tok.substr(i, j - i));
        i = j;
    }
    return out;
}

bool is_allowed_special_dotted_reg(const std::string& reg) {
    size_t dot = reg.find('.');
    if (dot == std::string::npos) return true;
    std::string base = reg.substr(0, dot);
    return base == "%tid" || base == "%ntid" || base == "%ctaid" || base == "%nctaid" ||
           base == "%clusterid" || base == "%nclusterid" ||
           base == "%cluster_ctaid" || base == "%cluster_nctaid" ||
           base == "%cluster_tid" || base == "%cluster_ntid";
}

bool parse_global_decl_line(const std::string& clean, PtxGlobalDecl& decl) {
    auto toks = split_ws(clean);
    if (toks.empty()) return false;
    bool has_global = false;
    bool is_extern = false;
    uint32_t align = 1;
    uint32_t elem_bytes = 1;
    uint32_t vec_mult = 1;
    size_t var_tok_idx = toks.size();

    for (size_t i = 0; i < toks.size(); ++i) {
        std::string t = toks[i];
        if (t == ".align" && i + 1 < toks.size()) {
            align = static_cast<uint32_t>(std::strtoul(toks[++i].c_str(), nullptr, 0));
            continue;
        }
        if (t[0] == '.') {
            for (const auto& m : split_dot_modifiers(t)) {
                if (m == ".extern") is_extern = true;
                else if (m == ".global") has_global = true;
                else if (m == ".v2") vec_mult = 2;
                else if (m == ".v4") vec_mult = 4;
                else if (m == ".v8") vec_mult = 8;
                else if (m == ".b8" || m == ".u8" || m == ".s8") elem_bytes = 1;
                else if (m == ".b16" || m == ".u16" || m == ".s16" || m == ".f16" || m == ".bf16") elem_bytes = 2;
                else if (m == ".b32" || m == ".u32" || m == ".s32" || m == ".f32") elem_bytes = 4;
                else if (m == ".b64" || m == ".u64" || m == ".s64" || m == ".f64") elem_bytes = 8;
                else if (m == ".texref" || m == ".surfref" || m == ".samplerref" || m == ".tex" || m == ".surf") {
                    return false; // Fail-closed: texture/surface/sampler globals are unmodeled!
                } else if (m == ".b128") elem_bytes = 16;
            }
        } else if (t != "=" && var_tok_idx == toks.size()) {
            var_tok_idx = i;
            break;
        }
    }
    if (!has_global || var_tok_idx >= toks.size()) return false;
    std::string tail;
    for (size_t i = var_tok_idx; i < toks.size(); ++i) {
        if (!tail.empty()) tail.push_back(' ');
        tail += toks[i];
    }
    bool unsized = false;
    if (!parse_decl_var_and_dims(tail, elem_bytes * vec_mult, decl.name, decl.byte_size, unsized)) {
        return false;
    }
    decl.is_extern = is_extern || unsized;
    decl.align = std::max(align, elem_bytes * vec_mult);
    return !decl.name.empty();
}

bool parse_const_decl_line(const std::string& clean, PtxConstDecl& decl) {
    auto toks = split_ws(clean);
    if (toks.empty()) return false;
    bool has_const = false;
    bool is_extern = false;
    uint32_t align = 1;
    uint32_t elem_bytes = 1;
    uint32_t vec_mult = 1;
    size_t var_tok_idx = toks.size();

    for (size_t i = 0; i < toks.size(); ++i) {
        std::string t = toks[i];
        if (t == ".align" && i + 1 < toks.size()) {
            align = static_cast<uint32_t>(std::strtoul(toks[++i].c_str(), nullptr, 0));
            continue;
        }
        if (t[0] == '.') {
            for (const auto& m : split_dot_modifiers(t)) {
                if (m == ".extern") is_extern = true;
                else if (m == ".const") has_const = true;
                else if (m == ".v2") vec_mult = 2;
                else if (m == ".v4") vec_mult = 4;
                else if (m == ".v8") vec_mult = 8;
                else if (m == ".b8" || m == ".u8" || m == ".s8") elem_bytes = 1;
                else if (m == ".b16" || m == ".u16" || m == ".s16" || m == ".f16" || m == ".bf16") elem_bytes = 2;
                else if (m == ".b32" || m == ".u32" || m == ".s32" || m == ".f32") elem_bytes = 4;
                else if (m == ".b64" || m == ".u64" || m == ".s64" || m == ".f64") elem_bytes = 8;
                else if (m == ".texref" || m == ".surfref" || m == ".samplerref" || m == ".tex" || m == ".surf") {
                    return false; // Fail-closed: texture/surface/sampler globals are unmodeled!
                } else if (m == ".b128") elem_bytes = 16;
            }
        } else if (t != "=" && var_tok_idx == toks.size()) {
            var_tok_idx = i;
            break;
        }
    }
    if (!has_const || var_tok_idx >= toks.size()) return false;
    std::string tail;
    for (size_t i = var_tok_idx; i < toks.size(); ++i) {
        if (!tail.empty()) tail.push_back(' ');
        tail += toks[i];
    }
    bool unsized = false;
    if (!parse_decl_var_and_dims(tail, elem_bytes * vec_mult, decl.name, decl.byte_size, unsized)) {
        return false;
    }
    decl.is_extern = is_extern || unsized;
    decl.align = std::max(align, elem_bytes * vec_mult);
    return !decl.name.empty();
}

bool parse_shared_decl_line(const std::string& clean, bool is_module_scope, PtxSharedDecl& decl) {
    auto toks = split_ws(clean);
    if (toks.empty()) return false;
    bool has_shared = false;
    bool is_extern = false;
    uint32_t align = 1;
    uint32_t elem_bytes = 1;
    uint32_t vec_mult = 1;
    size_t var_tok_idx = toks.size();

    for (size_t i = 0; i < toks.size(); ++i) {
        std::string t = toks[i];
        if (t == ".align" && i + 1 < toks.size()) {
            align = static_cast<uint32_t>(std::strtoul(toks[++i].c_str(), nullptr, 0));
            continue;
        }
        if (t[0] == '.') {
            for (const auto& m : split_dot_modifiers(t)) {
                if (m == ".extern") is_extern = true;
                else if (m == ".shared") has_shared = true;
                else if (m == ".v2") vec_mult = 2;
                else if (m == ".v4") vec_mult = 4;
                else if (m == ".v8") vec_mult = 8;
                else if (m == ".b8" || m == ".u8" || m == ".s8") elem_bytes = 1;
                else if (m == ".b16" || m == ".u16" || m == ".s16" || m == ".f16" || m == ".bf16") elem_bytes = 2;
                else if (m == ".b32" || m == ".u32" || m == ".s32" || m == ".f32") elem_bytes = 4;
                else if (m == ".b64" || m == ".u64" || m == ".s64" || m == ".f64") elem_bytes = 8;
                else if (m == ".texref" || m == ".surfref" || m == ".samplerref" || m == ".tex" || m == ".surf") {
                    return false; // Fail-closed: texture/surface/sampler globals are unmodeled!
                } else if (m == ".b128") elem_bytes = 16;
            }
        } else if (t != "=" && var_tok_idx == toks.size()) {
            var_tok_idx = i;
            break;
        }
    }
    if (!has_shared || var_tok_idx >= toks.size()) return false;
    std::string tail;
    for (size_t i = var_tok_idx; i < toks.size(); ++i) {
        if (!tail.empty()) tail.push_back(' ');
        tail += toks[i];
    }
    bool unsized = false;
    if (!parse_decl_var_and_dims(tail, elem_bytes * vec_mult, decl.name, decl.byte_size, unsized)) {
        return false;
    }
    decl.is_extern = is_extern || unsized;
    decl.is_module_scope = is_module_scope;
    decl.align = std::max(align, elem_bytes * vec_mult);
    return true;
}

bool parse_local_decl_line(const std::string& clean, PtxFunction& fn) {
    auto toks = split_ws(clean);
    if (toks.empty()) return false;
    bool has_local = false;
    uint32_t align = 1;
    uint32_t elem_bytes = 1;
    uint32_t vec_mult = 1;
    size_t var_tok_idx = toks.size();

    for (size_t i = 0; i < toks.size(); ++i) {
        std::string t = toks[i];
        if (t == ".align" && i + 1 < toks.size()) {
            align = static_cast<uint32_t>(std::strtoul(toks[++i].c_str(), nullptr, 0));
            continue;
        }
        if (t[0] == '.') {
            for (const auto& m : split_dot_modifiers(t)) {
                if (m == ".local") has_local = true;
                else if (m == ".v2") vec_mult = 2;
                else if (m == ".v4") vec_mult = 4;
                else if (m == ".v8") vec_mult = 8;
                else if (m == ".b8" || m == ".u8" || m == ".s8") elem_bytes = 1;
                else if (m == ".b16" || m == ".u16" || m == ".s16" || m == ".f16" || m == ".bf16") elem_bytes = 2;
                else if (m == ".b32" || m == ".u32" || m == ".s32" || m == ".f32") elem_bytes = 4;
                else if (m == ".b64" || m == ".u64" || m == ".s64" || m == ".f64") elem_bytes = 8;
                else if (m == ".texref" || m == ".surfref" || m == ".samplerref" || m == ".tex" || m == ".surf") {
                    return false; // Fail-closed: texture/surface/sampler globals are unmodeled!
                } else if (m == ".b128") elem_bytes = 16;
            }
        } else if (t != "=" && var_tok_idx == toks.size()) {
            var_tok_idx = i;
            break;
        }
    }
    if (!has_local || var_tok_idx >= toks.size()) return false;
    std::string tail;
    for (size_t i = var_tok_idx; i < toks.size(); ++i) {
        if (!tail.empty()) tail.push_back(' ');
        tail += toks[i];
    }
    PtxLocalDecl decl;
    bool unsized = false;
    if (!parse_decl_var_and_dims(tail, elem_bytes * vec_mult, decl.name, decl.byte_size, unsized) || unsized) {
        return false;
    }
    decl.align = std::max(align, elem_bytes * vec_mult);
    if (!decl.name.empty()) {
        fn.local_symbols.insert(decl.name);
        fn.local_decls.push_back(std::move(decl));
        return true;
    }
    return false;
}

bool parse_reg_decl(const std::string& clean, PtxFunction& fn, std::string& err_msg) {
    auto toks = split_ws(clean);
    if (toks.empty()) {
        err_msg = "empty .reg declaration";
        return false;
    }
    size_t idx = 0;
    // Accept optional leading `.align N` before `.reg` (valid PTX: `.align 4 .reg .u32 %r<N>;`)
    while (idx < toks.size() && toks[idx] == ".align") {
        if (idx + 1 >= toks.size()) {
            err_msg = "malformed .align before .reg declaration '" + clean + "'";
            return false;
        }
        idx += 2;
    }
    if (idx >= toks.size()) {
        err_msg = "malformed .reg declaration '" + clean + "'";
        return false;
    }
    auto head_mods = split_dot_modifiers(toks[idx]);
    if (head_mods.empty() || head_mods[0] != ".reg") {
        err_msg = "malformed .reg declaration '" + clean + "'";
        return false;
    }
    std::string type;
    for (size_t k = 1; k < head_mods.size(); ++k) {
        if (head_mods[k] == ".v2" || head_mods[k] == ".v4" || head_mods[k] == ".v8") {
            err_msg = "vector register declaration '" + toks[idx] + "' rejected by fail-closed alias isolation";
            return false;
        }
        type += head_mods[k];
    }
    ++idx;
    while (idx < toks.size() && toks[idx][0] == '.') {
        if (toks[idx] == ".align") {
            if (idx + 1 >= toks.size()) {
                err_msg = "malformed .align inside .reg declaration '" + clean + "'";
                return false;
            }
            idx += 2;
            continue;
        }
        for (const auto& m : split_dot_modifiers(toks[idx])) {
            if (m == ".v2" || m == ".v4" || m == ".v8") {
                err_msg = "vector register declaration '" + toks[idx] + "' rejected by fail-closed alias isolation";
                return false;
            }
            type += m;
        }
        ++idx;
    }
    if (type.empty() || idx >= toks.size()) {
        err_msg = "malformed .reg declaration missing type or register name: '" + clean + "'";
        return false;
    }
    std::string rest;
    for (size_t i = idx; i < toks.size(); ++i) {
        if (!rest.empty()) rest += ' ';
        rest += toks[i];
    }
    while (!rest.empty() && rest.back() == ';') rest.pop_back();
    auto items = split_by_char(rest, ',');
    auto add_vreg_checked = [&](uint64_t delta) -> bool {
        uint64_t sum = 0;
        if (__builtin_add_overflow(fn.virtual_reg_count, delta, &sum)) {
            err_msg = "virtual register count overflow in .reg declaration";
            return false;
        }
        fn.virtual_reg_count = sum;
        return true;
    };
    for (const auto& it : items) {
        std::string s = trim_ws(it);
        if (s.empty()) continue;
        size_t lt = s.find('<');
        size_t gt = s.find('>');
        if (lt != std::string::npos && gt != std::string::npos && gt > lt) {
            std::string prefix = s.substr(0, lt);
            std::string num_s = s.substr(lt + 1, gt - lt - 1);
            char* endp = nullptr;
            errno = 0;
            unsigned long long n = std::strtoull(num_s.c_str(), &endp, 10);
            if (errno == ERANGE || !endp || *endp != '\0') {
                err_msg = "invalid parameterized register count in '" + s + "'";
                return false;
            }
            fn.prefix_reg_types[prefix] = type;
            if (!add_vreg_checked(static_cast<uint64_t>(n))) return false;
        } else {
            fn.exact_reg_types[s] = type;
            if (!add_vreg_checked(1ULL)) return false;
        }
    }
    return true;
}

// Strict validator for PTX `.pragma` directives: allows ONLY `.pragma "<str>" [, "<str>"]* ;`
// with properly escaped string literals so no instruction or directive can be smuggled via `.pragma`.
bool is_valid_ptx_pragma_stmt(const std::string& s) {
    std::string t = trim_ws(s);
    if (t.rfind(".pragma", 0) != 0) return false;
    size_t i = 7;
    if (i >= t.size() || !std::isspace(static_cast<unsigned char>(t[i]))) return false;
    int str_count = 0;
    while (i < t.size()) {
        while (i < t.size() && std::isspace(static_cast<unsigned char>(t[i]))) ++i;
        if (i >= t.size()) return false;
        if (t[i] != '"') return false;
        ++i;
        bool closed = false;
        while (i < t.size()) {
            if (t[i] == '\\') {
                if (i + 1 >= t.size()) return false;
                i += 2;
                continue;
            }
            if (t[i] == '"') {
                ++i;
                closed = true;
                break;
            }
            ++i;
        }
        if (!closed) return false;
        ++str_count;
        while (i < t.size() && std::isspace(static_cast<unsigned char>(t[i]))) ++i;
        if (i < t.size() && t[i] == ',') {
            ++i;
            continue;
        }
        if (i < t.size() && t[i] == ';') {
            ++i;
            while (i < t.size() && std::isspace(static_cast<unsigned char>(t[i]))) ++i;
            return (i == t.size() && str_count > 0);
        }
        return false;
    }
    return false;
}

PtxSpace detect_space_from_modifiers(const std::vector<std::string>& mods) {
    for (const auto& m : mods) {
        if (m == "global" || m.rfind("global::", 0) == 0) return PtxSpace::Global;
        if (m == "shared" || m.rfind("shared::", 0) == 0) return PtxSpace::Shared;
        if (m == "local")  return PtxSpace::Local;
        if (m == "param")  return PtxSpace::Param;
        if (m == "const")  return PtxSpace::Const;
    }
    return PtxSpace::Generic;
}

void decode_instruction(PtxStmt& stmt, const std::string& clean_no_label, PtxFunction& fn) {
    std::string s = clean_no_label;
    if (!s.empty() && s.back() == ';') s.pop_back();
    s = trim_ws(s);
    if (s.empty()) return;

    if (s[0] == '@') {
        size_t sp = 1;
        while (sp < s.size() && !std::isspace(static_cast<unsigned char>(s[sp]))) ++sp;
        std::string pred_tok = s.substr(1, sp - 1);
        if (!pred_tok.empty() && pred_tok[0] == '!') {
            stmt.guard_negated = true;
            stmt.guard_pred = pred_tok.substr(1);
        } else {
            stmt.guard_negated = false;
            stmt.guard_pred = pred_tok;
        }
        if (is_reg_token(stmt.guard_pred)) {
            stmt.uses.push_back(stmt.guard_pred);
        }
        s = trim_ws(s.substr(sp));
    }

    // Store normalized bare instruction without inline label or leading @guard!
    stmt.bare_instruction = s + ";";

    size_t op_end = 0;
    while (op_end < s.size() && !std::isspace(static_cast<unsigned char>(s[op_end]))) ++op_end;
    stmt.full_opcode = s.substr(0, op_end);
    std::string op_rest = trim_ws(s.substr(op_end));

    auto op_parts = split_by_char(stmt.full_opcode, '.');
    if (!op_parts.empty()) {
        stmt.base_opcode = op_parts[0];
        for (size_t i = 1; i < op_parts.size(); ++i) stmt.modifiers.push_back(op_parts[i]);
    }

    if (!op_rest.empty()) {
        stmt.operands = split_by_char(op_rest, ',');
    }

    if (stmt.base_opcode == "bra") {
        stmt.is_branch = true;
        stmt.is_unconditional_branch = stmt.guard_pred.empty();
        if (!stmt.operands.empty()) {
            stmt.branch_target = trim_ws(stmt.operands.back());
            if (!stmt.branch_target.empty() && stmt.branch_target[0] == '%') {
                fn.has_unresolved_indirect_branch = true;
            }
        }
        return;
    }
    if (stmt.base_opcode == "brx") {
        stmt.is_branch = true;
        stmt.is_brx_idx = true;
        stmt.is_unconditional_branch = stmt.guard_pred.empty();
        if (!stmt.operands.empty()) stmt.branch_target = trim_ws(stmt.operands.back());
        for (const auto& op : stmt.operands) {
            auto rs = extract_regs_from_operand(op);
            stmt.uses.insert(stmt.uses.end(), rs.begin(), rs.end());
        }
        return;
    }
    if (stmt.base_opcode == "ret" || stmt.base_opcode == "exit") {
        stmt.is_ret_or_exit = true;
        return;
    }
    if (stmt.base_opcode == "trap" || stmt.base_opcode == "brkpt") {
        stmt.is_trap_or_brkpt = true;
        return;
    }

    auto has_mod = [&](const std::string& m_target) {
        for (const auto& m : stmt.modifiers) {
            if (m == m_target) return true;
        }
        return false;
    };
    auto has_cluster_space = [&]() {
        for (const auto& m : stmt.modifiers) {
            if (m == "shared::cluster" || m.find("::cluster") != std::string::npos) return true;
        }
        return false;
    };

    if (stmt.base_opcode == "bar" || stmt.base_opcode == "barrier") {
        stmt.is_barrier = true;
        bool is_warp_only = false;
        bool is_arrive_only = false;
        bool is_cluster = false;
        bool is_red = false;
        bool is_sync = false;
        for (const auto& m : stmt.modifiers) {
            if (m == "warp") is_warp_only = true;
            if (m == "arrive") is_arrive_only = true;
            if (m == "cluster") is_cluster = true;
            if (m == "red") is_red = true;
            if (m == "sync") is_sync = true;
        }
        if (is_cluster) {
            stmt.is_cluster_barrier = true;
            stmt.is_cta_barrier = false;
            stmt.is_unsupported_unsafe_op = true;
            stmt.unsafe_op_reason = "cross-CTA cluster barrier '" + stmt.full_opcode + "' is unsupported";
            return;
        }
        if (is_red) {
            stmt.is_cta_barrier = false;
            stmt.is_unsupported_unsafe_op = true;
            stmt.unsafe_op_reason = "CTA reduction barrier '" + stmt.full_opcode + "' is unsupported";
            return;
        }
        if (is_warp_only) {
            stmt.is_cta_barrier = false;
            stmt.is_warp_barrier = true;
            if (stmt.operands.empty()) {
                stmt.is_unsupported_unsafe_op = true;
                stmt.unsafe_op_reason = "malformed warp barrier '" + stmt.full_opcode + "'";
                return;
            }
            stmt.warp_barrier_mask_expr = trim_ws(stmt.operands[0]);
            for (const auto& op : stmt.operands) {
                auto rs = extract_regs_from_operand(op);
                stmt.uses.insert(stmt.uses.end(), rs.begin(), rs.end());
            }
            return;
        }
        if (is_arrive_only) {
            // Rewritten coherently onto partial-CTA soft-barrier epoch protocol to avoid split with bar.sync id, count
            int64_t bid = -1;
            if (stmt.operands.size() < 2 || !parse_ptx_int64(stmt.operands[0], bid) || bid < 0 || bid >= 16) {
                stmt.is_unsupported_unsafe_op = true;
                stmt.unsafe_op_reason = "dynamic or malformed CTA barrier arrive '" + stmt.full_opcode + "' is unsupported";
                return;
            }
            fn.used_barrier_ids.insert(static_cast<int>(bid));
            stmt.is_cta_barrier = true;
            stmt.is_partial_cta_barrier = true;
            stmt.is_barrier_arrive = true;
            stmt.barrier_id_expr = trim_ws(stmt.operands[0]);
            stmt.barrier_count_expr = trim_ws(stmt.operands[1]);
            for (const auto& op : stmt.operands) {
                auto rs = extract_regs_from_operand(op);
                stmt.uses.insert(stmt.uses.end(), rs.begin(), rs.end());
            }
            return;
        }
        if (is_sync) {
            int64_t bid = -1;
            if (stmt.operands.empty() || !parse_ptx_int64(stmt.operands[0], bid) || bid < 0 || bid >= 16) {
                stmt.is_unsupported_unsafe_op = true;
                stmt.unsafe_op_reason = "dynamic or malformed CTA barrier id in '" + stmt.full_opcode + "' is unsupported";
                return;
            }
            fn.used_barrier_ids.insert(static_cast<int>(bid));
            stmt.is_cta_barrier = true;
            if (stmt.operands.size() >= 2) {
                stmt.is_partial_cta_barrier = true;
                stmt.barrier_id_expr = trim_ws(stmt.operands[0]);
                stmt.barrier_count_expr = trim_ws(stmt.operands[1]);
            }
            for (const auto& op : stmt.operands) {
                auto rs = extract_regs_from_operand(op);
                stmt.uses.insert(stmt.uses.end(), rs.begin(), rs.end());
            }
            return;
        }
        stmt.is_unsupported_unsafe_op = true;
        stmt.unsafe_op_reason = "unmodeled barrier variant '" + stmt.full_opcode + "'";
        return;
    }
    if (stmt.base_opcode == "call") {
        stmt.is_call = true;
        if (!stmt.operands.empty()) {
            std::string op0 = trim_ws(stmt.operands[0]);
            if (!op0.empty() && op0.front() == '(' && stmt.operands.size() >= 2) {
                stmt.call_target = trim_ws(stmt.operands[1]);
                auto dregs = extract_regs_from_operand(op0);
                stmt.defs.insert(stmt.defs.end(), dregs.begin(), dregs.end());
            } else {
                stmt.call_target = op0;
            }
            while (!stmt.call_target.empty() &&
                   (stmt.call_target.back() == ',' || stmt.call_target.back() == ';')) {
                stmt.call_target.pop_back();
            }
            stmt.call_target = trim_ws(stmt.call_target);
            if (!stmt.call_target.empty() && stmt.call_target[0] == '%') {
                stmt.is_indirect_call = true;
            }
            if (stmt.call_target == "__assertfail") {
                stmt.is_assertfail_call = true;
            }
        }
        for (const auto& op : stmt.operands) {
            auto rs = extract_regs_from_operand(op);
            stmt.uses.insert(stmt.uses.end(), rs.begin(), rs.end());
        }
        return;
    }

    if (stmt.base_opcode == "ld") {
        if (stmt.operands.size() < 2) {
            stmt.is_unsupported_unsafe_op = true;
            stmt.unsafe_op_reason = "malformed load operand count in '" + stmt.full_opcode + "'";
            return;
        }
        if (has_cluster_space() || has_mod("async") || has_mod("bulk")) {
            stmt.is_unsupported_unsafe_op = true;
            stmt.unsafe_op_reason = "unsupported cluster/async load '" + stmt.full_opcode + "'";
            return;
        }
        stmt.mem.kind = PtxMemKind::Load;
        stmt.mem.space = detect_space_from_modifiers(stmt.modifiers);
        stmt.mem.access_bytes = ptx_type_byte_width(stmt.modifiers);
        if (stmt.mem.access_bytes == 0) {
            stmt.is_unsupported_unsafe_op = true;
            stmt.unsafe_op_reason = "unknown or missing type width in load '" + stmt.full_opcode + "'";
            return;
        }
        stmt.mem.dst_operand = stmt.operands[0];
        stmt.mem.dst_regs = extract_regs_from_operand(stmt.operands[0]);
        for (const auto& m : stmt.modifiers) if (m == "volatile") stmt.mem.is_volatile = true;
        if (!parse_mem_bracket(stmt.operands[1], stmt.mem.base_reg, stmt.mem.base_is_symbol,
                               stmt.mem.const_offset, stmt.mem.addr_expr)) {
            stmt.is_unsupported_unsafe_op = true;
            stmt.unsafe_op_reason = "unparseable memory address '" + stmt.operands[1] + "' in '" + stmt.full_opcode + "'";
            return;
        }
        stmt.defs = stmt.mem.dst_regs;
        if (!stmt.mem.base_is_symbol && is_reg_token(stmt.mem.base_reg)) {
            stmt.uses.push_back(stmt.mem.base_reg);
        }
        return;
    }

    if (stmt.base_opcode == "st") {
        if (stmt.operands.size() < 2) {
            stmt.is_unsupported_unsafe_op = true;
            stmt.unsafe_op_reason = "malformed store operand count in '" + stmt.full_opcode + "'";
            return;
        }
        if (has_cluster_space() || has_mod("async") || has_mod("bulk")) {
            stmt.is_unsupported_unsafe_op = true;
            stmt.unsafe_op_reason = "unsupported async/bulk/cluster store '" + stmt.full_opcode + "'";
            return;
        }
        stmt.mem.kind = PtxMemKind::Store;
        stmt.mem.space = detect_space_from_modifiers(stmt.modifiers);
        if (stmt.mem.space == PtxSpace::Const) {
            stmt.is_unsupported_unsafe_op = true;
            stmt.unsafe_op_reason = "illegal write to read-only .const space '" + stmt.full_opcode + "'";
            return;
        }
        stmt.mem.access_bytes = ptx_type_byte_width(stmt.modifiers);
        if (stmt.mem.access_bytes == 0) {
            stmt.is_unsupported_unsafe_op = true;
            stmt.unsafe_op_reason = "unknown or missing type width in store '" + stmt.full_opcode + "'";
            return;
        }
        stmt.mem.value_operand = stmt.operands[1];
        for (const auto& m : stmt.modifiers) if (m == "volatile") stmt.mem.is_volatile = true;
        if (!parse_mem_bracket(stmt.operands[0], stmt.mem.base_reg, stmt.mem.base_is_symbol,
                               stmt.mem.const_offset, stmt.mem.addr_expr)) {
            stmt.is_unsupported_unsafe_op = true;
            stmt.unsafe_op_reason = "unparseable memory address '" + stmt.operands[0] + "' in '" + stmt.full_opcode + "'";
            return;
        }
        if (!stmt.mem.base_is_symbol && is_reg_token(stmt.mem.base_reg)) {
            stmt.uses.push_back(stmt.mem.base_reg);
        }
        auto val_regs = extract_regs_from_operand(stmt.operands[1]);
        stmt.uses.insert(stmt.uses.end(), val_regs.begin(), val_regs.end());
        return;
    }

    if (stmt.base_opcode == "atom") {
        if (stmt.operands.size() < 3) {
            stmt.is_unsupported_unsafe_op = true;
            stmt.unsafe_op_reason = "malformed atomic operand count in '" + stmt.full_opcode + "'";
            return;
        }
        if (has_cluster_space()) {
            stmt.is_unsupported_unsafe_op = true;
            stmt.unsafe_op_reason = "unsupported cluster atomic '" + stmt.full_opcode + "'";
            return;
        }
        stmt.mem.kind = PtxMemKind::Atomic;
        stmt.mem.space = detect_space_from_modifiers(stmt.modifiers);
        if (stmt.mem.space == PtxSpace::Const) {
            stmt.is_unsupported_unsafe_op = true;
            stmt.unsafe_op_reason = "illegal atomic write to read-only .const space '" + stmt.full_opcode + "'";
            return;
        }
        stmt.mem.access_bytes = ptx_type_byte_width(stmt.modifiers);
        if (stmt.mem.access_bytes == 0) {
            stmt.is_unsupported_unsafe_op = true;
            stmt.unsafe_op_reason = "unknown or missing type width in atomic '" + stmt.full_opcode + "'";
            return;
        }
        stmt.mem.dst_operand = stmt.operands[0];
        stmt.mem.dst_regs = extract_regs_from_operand(stmt.operands[0]);
        if (!parse_mem_bracket(stmt.operands[1], stmt.mem.base_reg, stmt.mem.base_is_symbol,
                               stmt.mem.const_offset, stmt.mem.addr_expr)) {
            stmt.is_unsupported_unsafe_op = true;
            stmt.unsafe_op_reason = "unparseable atomic memory address '" + stmt.operands[1] + "' in '" + stmt.full_opcode + "'";
            return;
        }
        stmt.defs = stmt.mem.dst_regs;
        if (!stmt.mem.base_is_symbol && is_reg_token(stmt.mem.base_reg)) {
            stmt.uses.push_back(stmt.mem.base_reg);
        }
        for (size_t i = 2; i < stmt.operands.size(); ++i) {
            auto rs = extract_regs_from_operand(stmt.operands[i]);
            stmt.uses.insert(stmt.uses.end(), rs.begin(), rs.end());
        }
        return;
    }

    if (stmt.base_opcode == "red") {
        if (stmt.operands.size() < 2) {
            stmt.is_unsupported_unsafe_op = true;
            stmt.unsafe_op_reason = "malformed reduce operand count in '" + stmt.full_opcode + "'";
            return;
        }
        if (has_cluster_space() || has_mod("async")) {
            stmt.is_unsupported_unsafe_op = true;
            stmt.unsafe_op_reason = "unsupported async/cluster reduce '" + stmt.full_opcode + "'";
            return;
        }
        stmt.mem.kind = PtxMemKind::Reduce;
        stmt.mem.space = detect_space_from_modifiers(stmt.modifiers);
        if (stmt.mem.space == PtxSpace::Const) {
            stmt.is_unsupported_unsafe_op = true;
            stmt.unsafe_op_reason = "illegal reduce write to read-only .const space '" + stmt.full_opcode + "'";
            return;
        }
        stmt.mem.access_bytes = ptx_type_byte_width(stmt.modifiers);
        if (stmt.mem.access_bytes == 0) {
            stmt.is_unsupported_unsafe_op = true;
            stmt.unsafe_op_reason = "unknown or missing type width in reduce '" + stmt.full_opcode + "'";
            return;
        }
        if (!parse_mem_bracket(stmt.operands[0], stmt.mem.base_reg, stmt.mem.base_is_symbol,
                               stmt.mem.const_offset, stmt.mem.addr_expr)) {
            stmt.is_unsupported_unsafe_op = true;
            stmt.unsafe_op_reason = "unparseable reduce memory address '" + stmt.operands[0] + "' in '" + stmt.full_opcode + "'";
            return;
        }
        if (!stmt.mem.base_is_symbol && is_reg_token(stmt.mem.base_reg)) {
            stmt.uses.push_back(stmt.mem.base_reg);
        }
        for (size_t i = 1; i < stmt.operands.size(); ++i) {
            auto rs = extract_regs_from_operand(stmt.operands[i]);
            stmt.uses.insert(stmt.uses.end(), rs.begin(), rs.end());
        }
        return;
    }

    if (stmt.base_opcode == "ldmatrix") {
        if (stmt.operands.size() < 2 || has_cluster_space()) {
            stmt.is_unsupported_unsafe_op = true;
            stmt.unsafe_op_reason = "malformed or cluster ldmatrix in '" + stmt.full_opcode + "'";
            return;
        }
        uint32_t lane_lim = 0;
        const bool is_m8n8 = has_mod("m8n8");
        const bool is_m16n16 = has_mod("m16n16");
        const bool shape_ok = (is_m8n8 && has_mod("b16")) || (is_m16n16 && has_mod("b8"));
        if (!shape_ok) {
            stmt.is_unsupported_unsafe_op = true;
            stmt.unsafe_op_reason = "unsupported ldmatrix shape/type in '" + stmt.full_opcode + "'";
            return;
        }
        if (has_mod("x1")) lane_lim = is_m16n16 ? 16u : 8u;
        else if (has_mod("x2")) lane_lim = is_m16n16 ? 32u : 16u;
        else if (has_mod("x4")) lane_lim = is_m16n16 ? 0u : 32u;
        else {
            stmt.is_unsupported_unsafe_op = true;
            stmt.unsafe_op_reason = "unsupported ldmatrix multiplicity in '" + stmt.full_opcode + "'";
            return;
        }
        if (lane_lim == 0) {
            stmt.is_unsupported_unsafe_op = true;
            stmt.unsafe_op_reason = "unsupported ldmatrix shape/multiplicity '" + stmt.full_opcode + "'";
            return;
        }
        stmt.mem.kind = PtxMemKind::Load;
        stmt.mem.is_warp_collective = true;
        stmt.mem.warp_addr_lane_limit = lane_lim;
        stmt.is_warp_collective_op = true;
        stmt.warp_collective_has_mask = false;
        PtxSpace sp = detect_space_from_modifiers(stmt.modifiers);
        stmt.mem.space = (sp == PtxSpace::Unknown) ? PtxSpace::Generic : sp;
        stmt.mem.must_be_shared_space = true;
        stmt.mem.access_bytes = 16;
        stmt.mem.dst_operand = stmt.operands[0];
        stmt.mem.dst_regs = extract_regs_from_operand(stmt.operands[0]);
        if (!parse_mem_bracket(stmt.operands[1], stmt.mem.base_reg, stmt.mem.base_is_symbol,
                               stmt.mem.const_offset, stmt.mem.addr_expr)) {
            stmt.is_unsupported_unsafe_op = true;
            stmt.unsafe_op_reason = "unparseable ldmatrix address '" + stmt.operands[1] + "'";
            return;
        }
        stmt.defs = stmt.mem.dst_regs;
        if (!stmt.mem.base_is_symbol && is_reg_token(stmt.mem.base_reg)) {
            stmt.uses.push_back(stmt.mem.base_reg);
        }
        return;
    }

    if (stmt.base_opcode == "stmatrix") {
        if (stmt.operands.size() < 2 || has_cluster_space()) {
            stmt.is_unsupported_unsafe_op = true;
            stmt.unsafe_op_reason = "malformed or cluster stmatrix in '" + stmt.full_opcode + "'";
            return;
        }
        uint32_t lane_lim = 0;
        const bool is_m8n8 = has_mod("m8n8");
        const bool is_m16n16 = has_mod("m16n16");
        const bool shape_ok = (is_m8n8 && has_mod("b16")) || (is_m16n16 && has_mod("b8"));
        if (!shape_ok) {
            stmt.is_unsupported_unsafe_op = true;
            stmt.unsafe_op_reason = "unsupported stmatrix shape/type in '" + stmt.full_opcode + "'";
            return;
        }
        if (has_mod("x1")) lane_lim = is_m16n16 ? 16u : 8u;
        else if (has_mod("x2")) lane_lim = is_m16n16 ? 32u : 16u;
        else if (has_mod("x4")) lane_lim = is_m16n16 ? 0u : 32u;
        else {
            stmt.is_unsupported_unsafe_op = true;
            stmt.unsafe_op_reason = "unsupported stmatrix multiplicity in '" + stmt.full_opcode + "'";
            return;
        }
        if (lane_lim == 0) {
            stmt.is_unsupported_unsafe_op = true;
            stmt.unsafe_op_reason = "unsupported stmatrix shape/multiplicity '" + stmt.full_opcode + "'";
            return;
        }
        stmt.mem.kind = PtxMemKind::Store;
        stmt.mem.is_warp_collective = true;
        stmt.mem.warp_addr_lane_limit = lane_lim;
        stmt.is_warp_collective_op = true;
        stmt.warp_collective_has_mask = false;
        PtxSpace sp = detect_space_from_modifiers(stmt.modifiers);
        stmt.mem.space = (sp == PtxSpace::Unknown) ? PtxSpace::Generic : sp;
        stmt.mem.must_be_shared_space = true;
        stmt.mem.access_bytes = 16;
        stmt.mem.value_operand = stmt.operands[1];
        if (!parse_mem_bracket(stmt.operands[0], stmt.mem.base_reg, stmt.mem.base_is_symbol,
                               stmt.mem.const_offset, stmt.mem.addr_expr)) {
            stmt.is_unsupported_unsafe_op = true;
            stmt.unsafe_op_reason = "unparseable stmatrix address '" + stmt.operands[0] + "'";
            return;
        }
        if (!stmt.mem.base_is_symbol && is_reg_token(stmt.mem.base_reg)) {
            stmt.uses.push_back(stmt.mem.base_reg);
        }
        auto val_regs = extract_regs_from_operand(stmt.operands[1]);
        stmt.uses.insert(stmt.uses.end(), val_regs.begin(), val_regs.end());
        return;
    }

    if (stmt.base_opcode == "mbarrier") {
        if (has_cluster_space()) {
            stmt.is_unsupported_unsafe_op = true;
            stmt.unsafe_op_reason = "unsupported cluster mbarrier '" + stmt.full_opcode + "'";
            return;
        }
        if (has_mod("pending_count")) {
            if (!stmt.operands.empty()) {
                auto dregs = extract_regs_from_operand(stmt.operands[0]);
                stmt.defs.insert(stmt.defs.end(), dregs.begin(), dregs.end());
                for (size_t oi = 1; oi < stmt.operands.size(); ++oi) {
                    auto rs = extract_regs_from_operand(stmt.operands[oi]);
                    stmt.uses.insert(stmt.uses.end(), rs.begin(), rs.end());
                }
            }
            return;
        }
        PtxSpace sp = detect_space_from_modifiers(stmt.modifiers);
        int mem_op_idx = -1;
        for (size_t oi = 0; oi < stmt.operands.size(); ++oi) {
            if (stmt.operands[oi].find('[') != std::string::npos) {
                mem_op_idx = static_cast<int>(oi);
                break;
            }
        }
        if (mem_op_idx >= 0 && (sp == PtxSpace::Shared || sp == PtxSpace::Generic)) {
            bool has_dst = (mem_op_idx > 0);
            bool is_mutating_mbar = false;
            for (const auto& m : stmt.modifiers) {
                if (m == "init" || m == "inval" ||
                    m.rfind("arrive", 0) == 0 ||
                    m.rfind("expect_tx", 0) == 0 ||
                    m.rfind("complete_tx", 0) == 0) {
                    is_mutating_mbar = true;
                    break;
                }
            }
            if (is_mutating_mbar) {
                stmt.mem.kind = has_dst ? PtxMemKind::Atomic : PtxMemKind::Store;
            } else {
                stmt.mem.kind = PtxMemKind::Load;
            }
            stmt.mem.space = (sp == PtxSpace::Generic) ? PtxSpace::Generic : PtxSpace::Shared;
            stmt.mem.must_be_shared_space = true;
            stmt.mem.access_bytes = 8;
            if (has_dst) {
                stmt.mem.dst_operand = stmt.operands[0];
                stmt.mem.dst_regs = extract_regs_from_operand(stmt.operands[0]);
                stmt.defs = stmt.mem.dst_regs;
            }
            if (!parse_mem_bracket(stmt.operands[mem_op_idx], stmt.mem.base_reg, stmt.mem.base_is_symbol,
                                   stmt.mem.const_offset, stmt.mem.addr_expr)) {
                stmt.is_unsupported_unsafe_op = true;
                stmt.unsafe_op_reason = "unparseable mbarrier address '" + stmt.operands[mem_op_idx] + "'";
                return;
            }
            if (!stmt.mem.base_is_symbol && is_reg_token(stmt.mem.base_reg)) {
                stmt.uses.push_back(stmt.mem.base_reg);
            }
            for (size_t oi = static_cast<size_t>(mem_op_idx + 1); oi < stmt.operands.size(); ++oi) {
                auto rs = extract_regs_from_operand(stmt.operands[oi]);
                stmt.uses.insert(stmt.uses.end(), rs.begin(), rs.end());
            }
            return;
        }
        stmt.is_unsupported_unsafe_op = true;
        stmt.unsafe_op_reason = "unmodeled mbarrier form '" + stmt.full_opcode + "'";
        return;
    }

    if (stmt.base_opcode == "cp") {
        if (stmt.modifiers.empty() || stmt.modifiers[0] != "async") {
            stmt.is_unsupported_unsafe_op = true;
            stmt.unsafe_op_reason = "unsupported async/reduce copy opcode '" + stmt.full_opcode + "'";
            return;
        }
        // Pure synchronization cp.async ops have no memory operands
        for (const auto& m : stmt.modifiers) {
            if (m == "commit_group" || m == "wait_group" || m == "wait_all") {
                return;
            }
        }
        if (has_mod("prefetch") || has_cluster_space()) {
            stmt.is_unsupported_unsafe_op = true;
            stmt.unsafe_op_reason = "unsupported prefetch/cluster cp.async opcode '" + stmt.full_opcode + "'";
            return;
        }
        if (has_mod("mbarrier")) {
            int mem_op_idx = -1;
            for (size_t oi = 0; oi < stmt.operands.size(); ++oi) {
                if (stmt.operands[oi].find('[') != std::string::npos) {
                    mem_op_idx = static_cast<int>(oi);
                    break;
                }
            }
            if (mem_op_idx >= 0) {
                stmt.mem.kind = PtxMemKind::Store;
                PtxSpace sp = detect_space_from_modifiers(stmt.modifiers);
                stmt.mem.space = (sp == PtxSpace::Generic) ? PtxSpace::Generic : PtxSpace::Shared;
                stmt.mem.must_be_shared_space = true;
                stmt.mem.access_bytes = 8;
                if (!parse_mem_bracket(stmt.operands[mem_op_idx], stmt.mem.base_reg, stmt.mem.base_is_symbol,
                                       stmt.mem.const_offset, stmt.mem.addr_expr)) {
                    stmt.is_unsupported_unsafe_op = true;
                    stmt.unsafe_op_reason = "unparseable cp.async.mbarrier address '" + stmt.operands[mem_op_idx] + "'";
                    return;
                }
                if (!stmt.mem.base_is_symbol && is_reg_token(stmt.mem.base_reg)) {
                    stmt.uses.push_back(stmt.mem.base_reg);
                }
                return;
            }
            stmt.is_unsupported_unsafe_op = true;
            stmt.unsafe_op_reason = "unrecognized cp.async.mbarrier form '" + stmt.full_opcode + "'";
            return;
        }

        bool is_bulk = false;
        bool is_tensor = false;
        bool has_mbar_mod = false;
        int first_sh_pos = -1;
        int first_gl_pos = -1;
        for (size_t mi = 0; mi < stmt.modifiers.size(); ++mi) {
            const auto& m = stmt.modifiers[mi];
            if (m == "bulk") is_bulk = true;
            if (m == "tensor") is_tensor = true;
            if (m.rfind("mbarrier", 0) == 0) has_mbar_mod = true;
            if (first_sh_pos < 0 && (m == "shared" || m.rfind("shared::", 0) == 0)) first_sh_pos = static_cast<int>(mi);
            if (first_gl_pos < 0 && (m == "global" || m.rfind("global::", 0) == 0)) first_gl_pos = static_cast<int>(mi);
        }

        if (is_bulk && is_tensor) {
            // TMA box byte span lives only inside the opaque host CUtensorMap; unknown in PTX -> Fail-Closed!
            stmt.is_unsupported_unsafe_op = true;
            stmt.unsafe_op_reason = "TMA '" + stmt.full_opcode + "' has unknown PTX shared-memory box span";
            return;
        }

        if (first_gl_pos >= 0 && first_sh_pos >= 0 && stmt.operands.size() >= 3) {
            bool s2g = (first_gl_pos < first_sh_pos);
            stmt.mem.kind = PtxMemKind::CpAsync;
            stmt.mem.space = PtxSpace::Global;
            stmt.mem.is_cp_bulk = is_bulk;
            stmt.mem.is_cp_s2g = s2g;
            int sh_idx = s2g ? 1 : 0;
            int gl_idx = s2g ? 0 : 1;
            if (!parse_mem_bracket(stmt.operands[sh_idx], stmt.mem.base_reg, stmt.mem.base_is_symbol,
                                   stmt.mem.const_offset, stmt.mem.addr_expr)) {
                stmt.is_unsupported_unsafe_op = true;
                stmt.unsafe_op_reason = "unparseable cp.async shared address '" + stmt.operands[sh_idx] + "'";
                return;
            }
            bool dummy_sym = false;
            if (!parse_mem_bracket(stmt.operands[gl_idx], stmt.mem.cp_src_reg, dummy_sym,
                                   stmt.mem.cp_src_offset, stmt.mem.cp_src_expr)) {
                stmt.is_unsupported_unsafe_op = true;
                stmt.unsafe_op_reason = "unparseable cp.async global address '" + stmt.operands[gl_idx] + "'";
                return;
            }
            stmt.mem.cp_size_operand = trim_ws(stmt.operands[2]);
            int64_t bytes = 16;
            if (parse_ptx_int64(stmt.operands[2], bytes)) {
                if (bytes <= 0 || bytes > static_cast<int64_t>(UINT32_MAX)) {
                    stmt.is_unsupported_unsafe_op = true;
                    stmt.unsafe_op_reason = "invalid constant cp.async size '" + stmt.operands[2] + "'";
                    return;
                }
                if (is_bulk && (bytes % 16) != 0) {
                    stmt.is_unsupported_unsafe_op = true;
                    stmt.unsafe_op_reason = "cp.async.bulk constant size must be a multiple of 16 bytes: '" + stmt.operands[2] + "'";
                    return;
                }
                stmt.mem.access_bytes = static_cast<uint32_t>(bytes);
            } else if (is_bulk) {
                stmt.mem.access_bytes = 16;
            } else {
                stmt.is_unsupported_unsafe_op = true;
                stmt.unsafe_op_reason = "non-constant cp-size in non-bulk cp.async '" + stmt.full_opcode + "'";
                return;
            }
            if (is_bulk) {
                if (has_mbar_mod || (stmt.operands.size() >= 4 && stmt.operands[3].find('[') != std::string::npos)) {
                    if (stmt.operands.size() < 4) {
                        stmt.is_unsupported_unsafe_op = true;
                        stmt.unsafe_op_reason = "cp.async.bulk missing 4th [mbar] operand";
                        return;
                    }
                    std::string mbar_inner;
                    if (!parse_mem_bracket(stmt.operands[3], stmt.mem.cp_mbar_reg, stmt.mem.cp_mbar_is_symbol,
                                           stmt.mem.cp_mbar_offset, mbar_inner)) {
                        stmt.is_unsupported_unsafe_op = true;
                        stmt.unsafe_op_reason = "unparseable cp.async.bulk [mbar] address '" + stmt.operands[3] + "'";
                        return;
                    }
                    stmt.mem.cp_has_mbar = true;
                }
            } else if (stmt.operands.size() >= 4) {
                stmt.mem.cp_src_size_operand = trim_ws(stmt.operands[3]);
            }
            for (const auto& op : stmt.operands) {
                auto rs = extract_regs_from_operand(op);
                stmt.uses.insert(stmt.uses.end(), rs.begin(), rs.end());
            }
            return;
        }
        stmt.is_unsupported_unsafe_op = true;
        stmt.unsafe_op_reason = "unmodeled cp.async memory opcode '" + stmt.full_opcode + "'";
        return;
    }

    if (stmt.base_opcode == "wgmma") {
        if (stmt.modifiers.empty() || stmt.modifiers[0] != "mma_async") {
            // Synchronization ops wgmma.fence / wgmma.commit_group / wgmma.wait_group have no memory operands
            if (!stmt.modifiers.empty() &&
                (stmt.modifiers[0] == "fence" || stmt.modifiers[0] == "commit_group" || stmt.modifiers[0] == "wait_group")) {
                return;
            }
            stmt.is_unsupported_unsafe_op = true;
            stmt.unsafe_op_reason = "unmodeled wgmma opcode '" + stmt.full_opcode + "'";
            return;
        }
        if (has_mod("sp")) {
            stmt.is_unsupported_unsafe_op = true;
            stmt.unsafe_op_reason = "sparse wgmma.mma_async.sp '" + stmt.full_opcode + "' is unsupported";
            return;
        }
        if (stmt.operands.size() < 3) {
            stmt.is_unsupported_unsafe_op = true;
            stmt.unsafe_op_reason = "malformed wgmma.mma_async operand count in '" + stmt.full_opcode + "'";
            return;
        }
        // Parse exact shape m<M>n<N>k<K> and input element types (e.g. .f32.f16.f16) for sound span check
        uint32_t shape_m = 0, shape_n = 0, shape_k = 0;
        std::vector<uint32_t> elem_widths;
        for (const auto& m : stmt.modifiers) {
            if (m.size() >= 6 && m[0] == 'm') {
                size_t np = m.find('n', 1);
                size_t kp = (np != std::string::npos) ? m.find('k', np + 1) : std::string::npos;
                if (np != std::string::npos && kp != std::string::npos && kp + 1 < m.size()) {
                    shape_m = static_cast<uint32_t>(std::strtoul(m.substr(1, np - 1).c_str(), nullptr, 10));
                    shape_n = static_cast<uint32_t>(std::strtoul(m.substr(np + 1, kp - np - 1).c_str(), nullptr, 10));
                    shape_k = static_cast<uint32_t>(std::strtoul(m.substr(kp + 1).c_str(), nullptr, 10));
                }
            } else if (m == "f16" || m == "bf16" || m == "u16" || m == "s16") {
                elem_widths.push_back(2);
            } else if (m == "f32" || m == "tf32" || m == "u32" || m == "s32") {
                elem_widths.push_back(4);
            } else if (m == "e4m3" || m == "e5m2" || m == "s8" || m == "u8" || m == "b8" || m == "b1") {
                elem_widths.push_back(1);
            }
        }
        if (shape_m == 0 || shape_n == 0 || shape_k == 0 || elem_widths.size() < 2) {
            stmt.is_unsupported_unsafe_op = true;
            stmt.unsafe_op_reason = "wgmma.mma_async '" + stmt.full_opcode + "' has unknown matrix shape/type span";
            return;
        }
        uint32_t elem_a = elem_widths[elem_widths.size() - 2];
        uint32_t elem_b = elem_widths[elem_widths.size() - 1];

        stmt.mem.kind = PtxMemKind::Load;
        stmt.mem.space = PtxSpace::Shared;
        stmt.mem.is_warp_collective = true;
        stmt.mem.is_wgmma = true;
        stmt.is_warp_collective_op = true;
        stmt.warp_collective_has_mask = false;
        stmt.mem.access_bytes = std::max<uint32_t>(128u, shape_m * shape_k * elem_a);
        stmt.mem.dst_operand = stmt.operands[0];
        stmt.mem.dst_regs = extract_regs_from_operand(stmt.operands[0]);
        stmt.defs = stmt.mem.dst_regs;
        stmt.uses.insert(stmt.uses.end(), stmt.mem.dst_regs.begin(), stmt.mem.dst_regs.end());

        // Parse optional imm-trans-a / imm-trans-b operands per PTX ISA 8.x:
        //   Descriptor A + Descriptor B: d, a-desc, b-desc, scale-d{, scale-a, scale-b{, trans-a, trans-b}}
        //   Register A   + Descriptor B: d, a-reg,  b-desc, scale-d{, scale-a, scale-b{, trans-b}}
        const bool a_is_desc = !trim_ws(stmt.operands[1]).empty() && trim_ws(stmt.operands[1]).front() != '{';
        int64_t trans_a = 0;
        int64_t trans_b = 0;
        if (a_is_desc) {
            if (stmt.operands.size() > 6) {
                if (!parse_ptx_int64(stmt.operands[6], trans_a) || (trans_a != 0 && trans_a != 1)) {
                    stmt.is_unsupported_unsafe_op = true;
                    stmt.unsafe_op_reason = "unparseable wgmma imm-trans-a '" + stmt.operands[6] + "'";
                    return;
                }
            }
            if (stmt.operands.size() > 7) {
                if (!parse_ptx_int64(stmt.operands[7], trans_b) || (trans_b != 0 && trans_b != 1)) {
                    stmt.is_unsupported_unsafe_op = true;
                    stmt.unsafe_op_reason = "unparseable wgmma imm-trans-b '" + stmt.operands[7] + "'";
                    return;
                }
            }
        } else {
            if (stmt.operands.size() > 6) {
                if (!parse_ptx_int64(stmt.operands[6], trans_b) || (trans_b != 0 && trans_b != 1)) {
                    stmt.is_unsupported_unsafe_op = true;
                    stmt.unsafe_op_reason = "unparseable wgmma imm-trans-b '" + stmt.operands[6] + "'";
                    return;
                }
            }
        }

        for (size_t oi = 1; oi <= 2 && oi < stmt.operands.size(); ++oi) {
            std::string op_s = trim_ws(stmt.operands[oi]);
            if (!op_s.empty() && op_s.front() != '{') {
                std::string dreg = normalize_reg(op_s);
                if (is_reg_token(dreg)) {
                    stmt.mem.wgmma_desc_regs.push_back(dreg);
                    WgmmaDescSpan ds;
                    ds.reg = dreg;
                    if (oi == 1) {
                        ds.dense_bytes = shape_m * shape_k * elem_a;
                        ds.is_trans = (trans_a != 0);
                        if (trans_a == 0) {
                            // K-major: SBO steps along M (8 rows/core), LBO steps along K (16B/core)
                            ds.sbo_mult = std::max<uint32_t>(1u, shape_m / 8u);
                            ds.lbo_mult = std::max<uint32_t>(1u, (shape_k * elem_a) / 16u);
                        } else {
                            // M-major (transposed): SBO steps along K (8 elems/core), LBO steps along M (16B/core)
                            ds.sbo_mult = std::max<uint32_t>(1u, shape_k / 8u);
                            ds.lbo_mult = std::max<uint32_t>(1u, (shape_m * elem_a) / 16u);
                        }
                    } else {
                        ds.dense_bytes = shape_k * shape_n * elem_b;
                        ds.is_trans = (trans_b != 0);
                        if (trans_b == 0) {
                            // K-major: SBO steps along N (8 rows/core), LBO steps along K (16B/core)
                            ds.sbo_mult = std::max<uint32_t>(1u, shape_n / 8u);
                            ds.lbo_mult = std::max<uint32_t>(1u, (shape_k * elem_b) / 16u);
                        } else {
                            // N-major (transposed): SBO steps along K (8 elems/core), LBO steps along N (16B/core)
                            ds.sbo_mult = std::max<uint32_t>(1u, shape_k / 8u);
                            ds.lbo_mult = std::max<uint32_t>(1u, (shape_n * elem_b) / 16u);
                        }
                    }
                    stmt.mem.wgmma_desc_spans.push_back(std::move(ds));
                }
            }
        }
        for (size_t oi = 1; oi < stmt.operands.size(); ++oi) {
            auto rs = extract_regs_from_operand(stmt.operands[oi]);
            stmt.uses.insert(stmt.uses.end(), rs.begin(), rs.end());
        }
        return;
    }

    // Strict PTX ISA Whitelist for safe register-only ALU / logic / warp / fence instructions.
    // ANY unknown, future, or unmodeled opcode (e.g., Hopper multimem.*, Blackwell tcgen05.*,
    // clusterlaunchcontrol.*, wmma.load/store, alloca, tex/suld/sust/ldu/discard/mapa/tensormap)
    // is rejected FAIL-CLOSED so unmodeled memory/side-effect instructions can NEVER bypass SFI!
    static const std::unordered_set<std::string> kSafeNonMemOpcodes = {
        // Integer & extended-precision arithmetic
        "add", "sub", "mul", "mad", "mul24", "mad24", "sad", "div", "rem",
        "abs", "neg", "min", "max", "popc", "clz", "bfind", "fns", "brev",
        "bfe", "bfi", "bmsk", "szext", "dp4a", "dp2a", "addc", "subc", "madc",
        // Floating-point arithmetic & transcendentals
        "fma", "rcp", "sqrt", "rsqrt", "sin", "cos", "lg2", "ex2", "tanh",
        "testp", "copysign",
        // Comparison & selection
        "set", "setp", "selp", "slct",
        // Logic & shift
        "and", "or", "xor", "not", "cnot", "lop3", "shf", "shl", "shr",
        // Register-only data movement, shuffle, permute, conversion, address-space query
        "mov", "movmatrix", "shfl", "prmt", "cvt", "cvta", "isspacep", "getctarank",
        // Register-only Tensor Core MMA (wmma is checked specially below to block wmma.load/store)
        "mma",
        // Video / SIMD integer ops
        "vadd", "vsub", "vabsdiff", "vmin", "vmax", "vshl", "vshr", "vmad", "vset",
        "vadd2", "vsub2", "vavrg2", "vabsdiff2", "vmin2", "vmax2", "vset2",
        "vadd4", "vsub4", "vavrg4", "vabsdiff4", "vmin4", "vmax4", "vset4",
        // Warp-level register collectives, memory ordering fences & harmless hints
        // Note: `setmaxnreg` intentionally EXCLUDED (fail-closed: mutates SM warpgroup register budget).
        "vote", "match", "activemask", "redux", "elect", "membar", "fence",
        "nop", "createpolicy",
    };

    bool is_whitelisted_nonmem = (kSafeNonMemOpcodes.count(stmt.base_opcode) > 0);
    if (stmt.base_opcode == "wmma" && has_mod("mma")) {
        // Only register-only wmma.mma.sync.* is safe; wmma.load / wmma.store touch memory -> fail-closed!
        is_whitelisted_nonmem = true;
    }

    // Defense-in-depth: even whitelisted opcodes must NEVER carry memory-bracket operands `[...]`
    // or cross-CTA cluster space modifiers!
    bool has_mem_bracket_op = false;
    for (const auto& op : stmt.operands) {
        if (op.find('[') != std::string::npos) {
            has_mem_bracket_op = true;
            break;
        }
    }
    if (!is_whitelisted_nonmem || has_mem_bracket_op || has_cluster_space() ||
        (stmt.base_opcode == "cvta" && has_mod("param"))) {
        stmt.is_unsupported_unsafe_op = true;
        stmt.unsafe_op_reason = "unsupported or unmodeled opcode '" + stmt.full_opcode +
                                "' rejected by fail-closed PTX ISA whitelist";
        return;
    }

    // Classify warp-level register collectives so non-warp-uniform / partial-warp executions
    // receive dynamic activemask / match.any.sync convergence guards!
    if (stmt.base_opcode == "shfl" || stmt.base_opcode == "vote" ||
        stmt.base_opcode == "match" || stmt.base_opcode == "redux" ||
        stmt.base_opcode == "elect") {
        stmt.is_warp_collective_op = true;
        if (has_mod("sync")) {
            size_t min_ops = (stmt.base_opcode == "shfl") ? 5u :
                             (stmt.base_opcode == "elect" ? 2u : 3u);
            if (stmt.operands.size() < min_ops) {
                stmt.is_unsupported_unsafe_op = true;
                stmt.unsafe_op_reason = "malformed warp collective '" + stmt.full_opcode + "'";
                return;
            }
            stmt.warp_collective_has_mask = true;
            stmt.warp_collective_mask_expr = trim_ws(stmt.operands.back());
        } else {
            // Legacy non-.sync shfl/vote requires full warp convergence
            stmt.warp_collective_has_mask = false;
        }
    } else if (stmt.base_opcode == "mma" || stmt.base_opcode == "movmatrix" ||
               (stmt.base_opcode == "wmma" && has_mod("mma"))) {
        stmt.is_warp_collective_op = true;
        stmt.warp_collective_has_mask = false;
    }

    if (!stmt.operands.empty()) {
        auto dregs = extract_regs_from_operand(stmt.operands[0]);
        stmt.defs.insert(stmt.defs.end(), dregs.begin(), dregs.end());
        for (size_t i = 1; i < stmt.operands.size(); ++i) {
            auto uregs = extract_regs_from_operand(stmt.operands[i]);
            stmt.uses.insert(stmt.uses.end(), uregs.begin(), uregs.end());
        }
    }
}

void parse_param_decl(const std::string& raw, int idx, PtxParam& out, PtxFunction& fn) {
    out.index = idx;
    out.raw_decl = raw;
    std::string s = trim_ws(raw);
    while (!s.empty() && (s.back() == ',' || s.back() == ')' || s.back() == ';')) s.pop_back();
    // Collapse whitespace around array brackets so `p0 [ 16 ]` parses identically to `p0[16]`.
    std::string collapsed;
    collapsed.reserve(s.size());
    for (size_t ci = 0; ci < s.size(); ++ci) {
        if (s[ci] == '[' || s[ci] == ']') {
            while (!collapsed.empty() && std::isspace(static_cast<unsigned char>(collapsed.back()))) {
                collapsed.pop_back();
            }
            collapsed.push_back(s[ci]);
            while (ci + 1 < s.size() && std::isspace(static_cast<unsigned char>(s[ci + 1]))) ++ci;
        } else {
            collapsed.push_back(s[ci]);
        }
    }
    auto toks = split_ws(collapsed);
    bool saw_ptr = false;
    for (size_t i = 0; i < toks.size(); ++i) {
        const auto& t = toks[i];
        if (t[0] == '.') {
            auto mods = split_dot_modifiers(t);
            for (size_t mi = 0; mi < mods.size(); ++mi) {
                const auto& m = mods[mi];
                if (m == ".param") continue;
                if (m == ".reg") {
                    out.is_reg_param = true;
                    continue;
                }
                if (m == ".align") {
                    if (mi + 1 == mods.size() && i + 1 < toks.size()) {
                        unsigned long al = std::strtoul(toks[i + 1].c_str(), nullptr, 0);
                        // In PTX ISA, `.align N` BEFORE `.ptr` specifies parameter-bank alignment,
                        // whereas `.ptr [.space] .align M` AFTER `.ptr` is pointee alignment and
                        // MUST NOT overwrite parameter-bank `out.align`!
                        if (!saw_ptr && al > 0 && al <= 65536ul && (al & (al - 1ul)) == 0) {
                            out.align = static_cast<uint32_t>(al);
                        }
                        ++i;
                    }
                    continue;
                }
                if (m == ".ptr" || m == ".global" || m == ".shared" || m == ".const" || m == ".local") {
                    if (m == ".ptr") {
                        saw_ptr = true;
                        out.is_pointer_candidate = true;
                    }
                    continue;
                }
                out.type = out.type.empty() ? m : (out.type + m);
                if (m == ".u64" || m == ".b64") out.is_pointer_candidate = true;
            }
        } else {
            size_t lb = t.find('[');
            size_t rb = t.find(']');
            if (lb != std::string::npos && rb != std::string::npos && rb > lb) {
                out.name = t.substr(0, lb);
                std::string cnt_s = t.substr(lb + 1, rb - lb - 1);
                char* endp = nullptr;
                errno = 0;
                unsigned long long cnt64 = std::strtoull(cnt_s.c_str(), &endp, 0);
                uint64_t vec_w = 1ULL;
                uint64_t elem_w = 1ULL;
                for (const auto& m : split_dot_modifiers(out.type)) {
                    if (m == ".v2") { vec_w = 2ULL; continue; }
                    if (m == ".v4") { vec_w = 4ULL; continue; }
                    if (m == ".v8") { vec_w = 8ULL; continue; }
                    if (m.find("128") != std::string::npos) elem_w = 16ULL;
                    else if (m.find("64") != std::string::npos) elem_w = 8ULL;
                    else if (m.find("32") != std::string::npos) elem_w = 4ULL;
                    else if (m.find("16") != std::string::npos) elem_w = 2ULL;
                }
                elem_w *= vec_w;
                uint64_t prod = 0;
                if (errno == ERANGE || !endp || *endp != '\0' || cnt64 == 0 ||
                    __builtin_mul_overflow(static_cast<uint64_t>(cnt64), elem_w, &prod) ||
                    prod > (16ULL << 20)) {
                    // Fail-closed: leave array_bytes=0 and clear type so calc_param_bytes yields 0 (rejected)
                    out.array_bytes = 0;
                    out.type.clear();
                } else {
                    out.array_bytes = static_cast<uint32_t>(prod);
                }
                out.is_pointer_candidate = false;
            } else {
                out.name = t;
            }
        }
    }
    if (out.is_reg_param && is_reg_token(out.name) && !out.type.empty()) {
        fn.exact_reg_types[out.name] = out.type;
    }
}

void build_cfg_and_dominators(PtxFunction& fn) {
    fn.blocks.clear();
    fn.label_to_block.clear();
    if (fn.stmts.empty()) return;

    std::vector<int> leaders;
    std::unordered_set<int> leader_set;
    auto mark_leader = [&](int idx) {
        if (idx >= 0 && idx < static_cast<int>(fn.stmts.size()) && leader_set.insert(idx).second) {
            leaders.push_back(idx);
        }
    };

    mark_leader(0);
    for (int i = 0; i < static_cast<int>(fn.stmts.size()); ++i) {
        const auto& st = fn.stmts[i];
        if (st.kind == PtxStmtKind::Label) {
            mark_leader(i);
        } else if (st.kind == PtxStmtKind::Instruction &&
                   (st.is_branch || st.is_ret_or_exit || st.is_trap_or_brkpt || st.is_assertfail_call)) {
            mark_leader(i + 1);
        }
    }
    std::sort(leaders.begin(), leaders.end());

    for (size_t bi = 0; bi < leaders.size(); ++bi) {
        PtxBasicBlock bb;
        bb.id = static_cast<int>(bi);
        bb.start_stmt = leaders[bi];
        bb.end_stmt = (bi + 1 < leaders.size()) ? leaders[bi + 1] : static_cast<int>(fn.stmts.size());
        if (fn.stmts[bb.start_stmt].kind == PtxStmtKind::Label) {
            bb.label = fn.stmts[bb.start_stmt].label_name;
            fn.label_to_block[bb.label] = bb.id;
        }
        fn.blocks.push_back(std::move(bb));
    }

    auto add_edge = [&](int u, int v) {
        if (u < 0 || v < 0 || u >= static_cast<int>(fn.blocks.size()) || v >= static_cast<int>(fn.blocks.size())) return;
        auto& su = fn.blocks[u].succs;
        if (std::find(su.begin(), su.end(), v) == su.end()) {
            su.push_back(v);
            fn.blocks[v].preds.push_back(u);
        }
    };

    for (auto& bb : fn.blocks) {
        int last_inst = -1;
        for (int i = bb.end_stmt - 1; i >= bb.start_stmt; --i) {
            if (fn.stmts[i].kind == PtxStmtKind::Instruction) {
                last_inst = i;
                break;
            }
        }
        if (last_inst == -1) {
            if (bb.id + 1 < static_cast<int>(fn.blocks.size())) add_edge(bb.id, bb.id + 1);
            continue;
        }
        const auto& st = fn.stmts[last_inst];
        if ((st.is_ret_or_exit || st.is_trap_or_brkpt || st.is_assertfail_call) && st.guard_pred.empty()) continue;
        if (st.is_branch) {
            if (st.is_brx_idx) {
                auto tit = fn.branch_target_tables.find(st.branch_target);
                if (tit != fn.branch_target_tables.end() && !tit->second.empty()) {
                    for (const auto& lbl : tit->second) {
                        auto bit = fn.label_to_block.find(lbl);
                        if (bit != fn.label_to_block.end()) add_edge(bb.id, bit->second);
                    }
                } else {
                    fn.has_unresolved_indirect_branch = true;
                }
            } else {
                auto it = fn.label_to_block.find(st.branch_target);
                if (it != fn.label_to_block.end()) add_edge(bb.id, it->second);
            }
            if (!st.is_unconditional_branch && bb.id + 1 < static_cast<int>(fn.blocks.size())) {
                add_edge(bb.id, bb.id + 1);
            }
        } else {
            if (bb.id + 1 < static_cast<int>(fn.blocks.size())) add_edge(bb.id, bb.id + 1);
        }
    }

    int n = static_cast<int>(fn.blocks.size());
    std::vector<int> rpo;
    std::vector<bool> visited(n, false);
    std::vector<int> rpo_num(n, -1);

    std::vector<std::pair<int, size_t>> stk;
    stk.push_back({0, 0});
    visited[0] = true;
    while (!stk.empty()) {
        auto& top = stk.back();
        int u = top.first;
        if (top.second < fn.blocks[u].succs.size()) {
            int v = fn.blocks[u].succs[top.second++];
            if (!visited[v]) {
                visited[v] = true;
                stk.push_back({v, 0});
            }
        } else {
            rpo.push_back(u);
            stk.pop_back();
        }
    }
    std::reverse(rpo.begin(), rpo.end());
    for (int i = 0; i < static_cast<int>(rpo.size()); ++i) rpo_num[rpo[i]] = i;

    std::vector<int> idom(n, -1);
    idom[0] = 0;

    auto intersect = [&](int b1, int b2) {
        int f1 = b1, f2 = b2;
        while (f1 != f2) {
            while (rpo_num[f1] > rpo_num[f2]) f1 = idom[f1];
            while (rpo_num[f2] > rpo_num[f1]) f2 = idom[f2];
        }
        return f1;
    };

    bool changed = true;
    while (changed) {
        changed = false;
        for (size_t i = 1; i < rpo.size(); ++i) {
            int b = rpo[i];
            int new_idom = -1;
            for (int p : fn.blocks[b].preds) {
                if (idom[p] != -1) {
                    if (new_idom == -1) new_idom = p;
                    else new_idom = intersect(p, new_idom);
                }
            }
            if (new_idom != -1 && idom[b] != new_idom) {
                idom[b] = new_idom;
                changed = true;
            }
        }
    }

    for (int i = 0; i < n; ++i) {
        fn.blocks[i].idom = idom[i];
        if (i != 0 && idom[i] >= 0) {
            fn.blocks[idom[i]].dom_children.push_back(i);
        }
    }
}

bool has_keyword_token(const std::string& clean, const std::string& kw, size_t& out_pos) {
    size_t pos = clean.find(kw);
    while (pos != std::string::npos) {
        bool left_ok = (pos == 0 || std::isspace(static_cast<unsigned char>(clean[pos - 1])));
        size_t end = pos + kw.size();
        bool right_ok = (end == clean.size() ||
                         std::isspace(static_cast<unsigned char>(clean[end])) ||
                         clean[end] == '(');
        if (left_ok && right_ok) {
            out_pos = pos;
            return true;
        }
        pos = clean.find(kw, pos + 1);
    }
    return false;
}

} // namespace

uint32_t ptx_type_byte_width(const std::vector<std::string>& modifiers) {
    uint32_t vec = 1;
    uint32_t elem = 0;
    for (const auto& m : modifiers) {
        if (m == "v2") vec = 2;
        else if (m == "v4") vec = 4;
        else if (m == "v8") vec = 8;
        else if (m == "b8" || m == "u8" || m == "s8") elem = 1;
        else if (m == "b16" || m == "u16" || m == "s16" || m == "f16" || m == "bf16") elem = 2;
        else if (m == "b32" || m == "u32" || m == "s32" || m == "f32" || m == "f16x2" || m == "bf16x2") elem = 4;
        else if (m == "b64" || m == "u64" || m == "s64" || m == "f64") elem = 8;
        else if (m == "b128") elem = 16;
    }
    return vec * elem;
}

std::string PtxFunction::reg_type_of(const std::string& reg) const {
    auto lookup_one = [&](const std::string& r) -> std::string {
        auto it = exact_reg_types.find(r);
        if (it != exact_reg_types.end()) return it->second;

        size_t pos = r.size();
        while (pos > 0 && std::isdigit(static_cast<unsigned char>(r[pos - 1]))) --pos;
        if (pos < r.size()) {
            std::string prefix = r.substr(0, pos);
            auto pit = prefix_reg_types.find(prefix);
            if (pit != prefix_reg_types.end()) return pit->second;
        }
        return "";
    };
    std::string direct = lookup_one(reg);
    if (!direct.empty()) return direct;
    size_t dot = reg.rfind('.');
    if (dot != std::string::npos && dot + 2 == reg.size()) {
        char suf = reg[dot + 1];
        if (suf == 'x' || suf == 'y' || suf == 'z' || suf == 'w' ||
            suf == 'r' || suf == 'g' || suf == 'b' || suf == 'a' ||
            suf == '0' || suf == '1' || suf == '2' || suf == '3') {
            return lookup_one(reg.substr(0, dot));
        }
    }
    return "";
}

bool PtxFunction::dominates(int a, int b) const {
    if (a < 0 || b < 0 || a >= static_cast<int>(blocks.size()) || b >= static_cast<int>(blocks.size())) {
        return false;
    }
    int cur = b;
    int guard = static_cast<int>(blocks.size()) + 1;
    while (cur >= 0 && guard-- > 0) {
        if (cur == a) return true;
        if (cur == 0) break;
        cur = blocks[cur].idom;
    }
    return false;
}

PtxModule parse_ptx_module(const std::string& ptx_source) {
    PtxModule mod;
    mod.raw_source = ptx_source;

    {
        size_t start = 0;
        while (start <= ptx_source.size()) {
            size_t nl = ptx_source.find('\n', start);
            if (nl == std::string::npos) {
                mod.lines.push_back(ptx_source.substr(start));
                break;
            }
            std::string line = ptx_source.substr(start, nl - start);
            if (!line.empty() && line.back() == '\r') line.pop_back();
            mod.lines.push_back(std::move(line));
            start = nl + 1;
        }
    }

    const int nlines = static_cast<int>(mod.lines.size());
    bool in_block_comment = false;
    int i = 0;
    while (i < nlines) {
        std::string clean = trim_ws(strip_comments_stateful(mod.lines[i], in_block_comment));
        if (clean.empty()) {
            ++i;
            continue;
        }

        size_t tmp_kw = std::string::npos;
        const bool line_has_entry = has_keyword_token(clean, ".entry", tmp_kw);
        const bool line_has_func = has_keyword_token(clean, ".func", tmp_kw);

        auto has_trailing_after_semi = [](const std::string& s) -> bool {
            bool in_str = false;
            for (size_t idx = 0; idx < s.size(); ++idx) {
                char c = s[idx];
                if (in_str) {
                    if (c == '\\') {
                        if (idx + 1 < s.size()) ++idx;
                        continue;
                    }
                    if (c == '"') in_str = false;
                    continue;
                }
                if (c == '"') {
                    in_str = true;
                } else if (c == ';') {
                    return !trim_ws(s.substr(idx + 1)).empty();
                }
            }
            return in_str;
        };
        auto has_embedded_dot_directive = [](const std::string& s, size_t start_pos) -> bool {
            bool in_str = false;
            for (size_t idx = start_pos; idx < s.size(); ++idx) {
                char c = s[idx];
                if (in_str) {
                    if (c == '\\') {
                        if (idx + 1 < s.size()) ++idx;
                        continue;
                    }
                    if (c == '"') in_str = false;
                    continue;
                }
                if (c == '"') {
                    in_str = true;
                    continue;
                }
                if (c == ';' || c == '{' || c == '}') return true;
                if (c == '.' && (idx == start_pos || std::isspace(static_cast<unsigned char>(s[idx - 1])))) {
                    if (idx + 1 < s.size() && std::isalpha(static_cast<unsigned char>(s[idx + 1]))) {
                        return true;
                    }
                }
            }
            return in_str;
        };

        if (clean.rfind(".version", 0) == 0 && (clean.size() == 8 || std::isspace(static_cast<unsigned char>(clean[8])))) {
            auto toks = split_ws(clean);
            if (line_has_entry || line_has_func || toks.size() != 2 || has_embedded_dot_directive(clean, 8)) {
                mod.has_parse_error = true;
                mod.parse_error_msg = "malformed .version directive or trailing tokens near line " + std::to_string(i + 1);
                return mod;
            }
            mod.ptx_version = toks[1];
            ++i;
            continue;
        }
        if (clean.rfind(".target", 0) == 0 && (clean.size() == 7 || std::isspace(static_cast<unsigned char>(clean[7])))) {
            auto toks = split_ws(clean);
            if (line_has_entry || line_has_func || toks.size() < 2 || has_embedded_dot_directive(clean, 7)) {
                mod.has_parse_error = true;
                mod.parse_error_msg = "malformed .target directive or trailing tokens near line " + std::to_string(i + 1);
                return mod;
            }
            mod.target_arch = toks[1];
            ++i;
            continue;
        }
        if (clean.rfind(".address_size", 0) == 0 && (clean.size() == 13 || std::isspace(static_cast<unsigned char>(clean[13])))) {
            auto toks = split_ws(clean);
            if (line_has_entry || line_has_func || toks.size() != 2 || has_embedded_dot_directive(clean, 13)) {
                mod.has_parse_error = true;
                mod.parse_error_msg = "malformed .address_size directive or trailing tokens near line " + std::to_string(i + 1);
                return mod;
            }
            mod.address_size = std::atoi(toks[1].c_str());
            ++i;
            continue;
        }

        auto is_param_space_in_fn_header = [&](size_t kw_pos) -> bool {
            if (!line_has_entry && !line_has_func) return false;
            size_t ep = std::string::npos, fp = std::string::npos;
            const bool he = has_keyword_token(clean, ".entry", ep);
            const bool hf = has_keyword_token(clean, ".func", fp);
            if (!he && !hf) return false;
            size_t fn_pos = (he && hf) ? std::min(ep, fp) : (he ? ep : fp);
            size_t lp = clean.find('(', fn_pos);
            if (lp == std::string::npos || kw_pos <= lp) return false;
            size_t semi = clean.find(';');
            return (semi == std::string::npos || semi > lp);
        };

        {
            size_t shpos = clean.find(".shared");
            if (shpos != std::string::npos && !is_param_space_in_fn_header(shpos) &&
                (clean.rfind(".extern", 0) == 0 || clean.rfind(".shared", 0) == 0 || clean.rfind(".visible", 0) == 0)) {
                if (line_has_entry || line_has_func || clean.find('{') != std::string::npos || has_trailing_after_semi(clean)) {
                    mod.has_parse_error = true;
                    mod.parse_error_msg = "malformed module-scope .shared line containing function/block near line " + std::to_string(i + 1);
                    return mod;
                }
                PtxSharedDecl decl;
                if (parse_shared_decl_line(clean, true, decl)) {
                    mod.module_shared_decls.push_back(decl);
                } else {
                    mod.has_parse_error = true;
                    mod.parse_error_msg = "unparseable module-scope .shared declaration near line " + std::to_string(i + 1);
                    return mod;
                }
                ++i;
                continue;
            }
        }

        // Parse module-scope `.global` variable declarations (including multi-line initializers `{ ... };`)
        {
            size_t gpos = std::string::npos;
            if (has_keyword_token(clean, ".global", gpos) && !is_param_space_in_fn_header(gpos)) {
                if (line_has_entry || line_has_func) {
                    mod.has_parse_error = true;
                    mod.parse_error_msg = "malformed module-scope .global line containing function near line " + std::to_string(i + 1);
                    return mod;
                }
                std::string gbuf = clean;
                int bdepth = 0;
                bool g_in_str = false;
                auto update_gdepth = [&](const std::string& seg) {
                    for (size_t ci = 0; ci < seg.size(); ++ci) {
                        if (g_in_str) {
                            if (seg[ci] == '\\') {
                                if (ci + 1 < seg.size()) ++ci;
                                continue;
                            }
                            if (seg[ci] == '"') g_in_str = false;
                            continue;
                        }
                        if (seg[ci] == '"') g_in_str = true;
                        else if (seg[ci] == '{') ++bdepth;
                        else if (seg[ci] == '}' && bdepth > 0) --bdepth;
                    }
                };
                update_gdepth(clean);
                int j_g = i;
                while ((bdepth > 0 || gbuf.find(';') == std::string::npos) && j_g + 1 < nlines) {
                    ++j_g;
                    std::string next_g = trim_ws(strip_comments_stateful(mod.lines[j_g], in_block_comment));
                    update_gdepth(next_g);
                    if (!next_g.empty()) gbuf += " " + next_g;
                }
                size_t semi_g = gbuf.find(';');
                if (semi_g != std::string::npos) {
                    std::string tail_g = trim_ws(gbuf.substr(semi_g + 1));
                    if (!tail_g.empty()) {
                        mod.has_parse_error = true;
                        mod.parse_error_msg = "unexpected trailing tokens after module-scope .global near line " + std::to_string(j_g + 1);
                        return mod;
                    }
                }
                PtxGlobalDecl gdecl;
                if (parse_global_decl_line(gbuf, gdecl)) {
                    mod.global_symbols.insert(gdecl.name);
                    mod.module_global_decls.push_back(std::move(gdecl));
                } else {
                    mod.has_parse_error = true;
                    mod.parse_error_msg = "unparseable module-scope .global declaration near line " + std::to_string(i + 1);
                    return mod;
                }
                i = j_g + 1;
                continue;
            }
        }

        // Parse module-scope `.const` variable declarations (including multi-line initializers `{ ... };`)
        {
            size_t cpos = std::string::npos;
            if (has_keyword_token(clean, ".const", cpos) && !is_param_space_in_fn_header(cpos)) {
                if (line_has_entry || line_has_func) {
                    mod.has_parse_error = true;
                    mod.parse_error_msg = "malformed module-scope .const line containing function near line " + std::to_string(i + 1);
                    return mod;
                }
                std::string cbuf = clean;
                int bdepth = 0;
                bool c_in_str = false;
                auto update_cdepth = [&](const std::string& seg) {
                    for (size_t ci = 0; ci < seg.size(); ++ci) {
                        if (c_in_str) {
                            if (seg[ci] == '\\') {
                                if (ci + 1 < seg.size()) ++ci;
                                continue;
                            }
                            if (seg[ci] == '"') c_in_str = false;
                            continue;
                        }
                        if (seg[ci] == '"') c_in_str = true;
                        else if (seg[ci] == '{') ++bdepth;
                        else if (seg[ci] == '}' && bdepth > 0) --bdepth;
                    }
                };
                update_cdepth(clean);
                int j_c = i;
                while ((bdepth > 0 || cbuf.find(';') == std::string::npos) && j_c + 1 < nlines) {
                    ++j_c;
                    std::string next_c = trim_ws(strip_comments_stateful(mod.lines[j_c], in_block_comment));
                    update_cdepth(next_c);
                    if (!next_c.empty()) cbuf += " " + next_c;
                }
                size_t semi_c = cbuf.find(';');
                if (semi_c != std::string::npos) {
                    std::string tail_c = trim_ws(cbuf.substr(semi_c + 1));
                    if (!tail_c.empty()) {
                        mod.has_parse_error = true;
                        mod.parse_error_msg = "unexpected trailing tokens after module-scope .const near line " + std::to_string(j_c + 1);
                        return mod;
                    }
                }
                PtxConstDecl cdecl;
                if (parse_const_decl_line(cbuf, cdecl)) {
                    mod.const_symbols.insert(cdecl.name);
                    mod.module_const_decls.push_back(std::move(cdecl));
                } else {
                    mod.has_parse_error = true;
                    mod.parse_error_msg = "unparseable module-scope .const declaration near line " + std::to_string(i + 1);
                    return mod;
                }
                i = j_c + 1;
                continue;
            }
        }

        size_t kw_pos = std::string::npos;
        bool is_entry_def = has_keyword_token(clean, ".entry", kw_pos);
        bool is_func_def = !is_entry_def && has_keyword_token(clean, ".func", kw_pos);

        // Parse module-scope `.extern .func` declarations into `mod.extern_funcs`
        if (clean.find(".extern") != std::string::npos && has_keyword_token(clean, ".func", kw_pos)) {
            if (is_entry_def) {
                mod.has_parse_error = true;
                mod.parse_error_msg = "malformed .extern .func line containing .entry near line " + std::to_string(i + 1);
                return mod;
            }
            std::string ext_buf = clean;
            int j_ext = i;
            bool ext_in_bc = in_block_comment;
            while (ext_buf.find(';') == std::string::npos && ext_buf.find('{') == std::string::npos && j_ext + 1 < nlines) {
                ++j_ext;
                ext_buf += " " + trim_ws(strip_comments_stateful(mod.lines[j_ext], ext_in_bc));
            }
            if (ext_buf.find('{') != std::string::npos) {
                mod.has_parse_error = true;
                mod.parse_error_msg = ".extern .func declaration cannot contain body '{' near line " + std::to_string(i + 1);
                return mod;
            }
            in_block_comment = ext_in_bc;
            {
                size_t tmp_e = std::string::npos;
                if (has_keyword_token(ext_buf, ".entry", tmp_e) || has_trailing_after_semi(ext_buf)) {
                    mod.has_parse_error = true;
                    mod.parse_error_msg = "unexpected trailing tokens or .entry on .extern .func declaration near line " + std::to_string(i + 1);
                    return mod;
                }
                size_t fpos = ext_buf.find(".func");
                size_t sc = (fpos != std::string::npos) ? (fpos + 5) : 0;
                while (sc < ext_buf.size() && std::isspace(static_cast<unsigned char>(ext_buf[sc]))) ++sc;
                if (sc < ext_buf.size() && ext_buf[sc] == '(') {
                    size_t rp = ext_buf.find(')', sc + 1);
                    if (rp != std::string::npos) {
                        sc = rp + 1;
                        while (sc < ext_buf.size() && std::isspace(static_cast<unsigned char>(ext_buf[sc]))) ++sc;
                    }
                }
                size_t end_nm = sc;
                while (end_nm < ext_buf.size() &&
                       !std::isspace(static_cast<unsigned char>(ext_buf[end_nm])) &&
                       ext_buf[end_nm] != '(' && ext_buf[end_nm] != ';') {
                    ++end_nm;
                }
                if (end_nm > sc) {
                    mod.extern_funcs.insert(ext_buf.substr(sc, end_nm - sc));
                }
                i = j_ext + 1;
                continue;
            }
        }

        if ((is_entry_def || is_func_def) && (clean.find('{') != std::string::npos || clean.back() != ';')) {
            // Fail-Closed if another module directive (e.g. .file / .const) precedes .entry/.func on the same line
            if (clean.rfind(".file", 0) == 0 || clean.rfind(".const", 0) == 0 ||
                clean.rfind(".pragma", 0) == 0 || clean.rfind(".section", 0) == 0) {
                mod.has_parse_error = true;
                mod.parse_error_msg = "unexpected directive preceding .entry/.func on line " + std::to_string(i + 1);
                return mod;
            }
            PtxFunction fn;
            fn.is_entry = is_entry_def;
            fn.is_visible = (clean.find(".visible") != std::string::npos);
            fn.header_start_line = i;

            std::string header_buf;
            std::string body_open_suffix;
            int body_open = -1;
            int j = i;
            for (; j < nlines; ++j) {
                std::string cl = (j == i) ? clean : trim_ws(strip_comments_stateful(mod.lines[j], in_block_comment));
                size_t brace = cl.find('{');
                size_t semi = cl.find(';');
                if (semi != std::string::npos && (brace == std::string::npos || semi < brace)) {
                    if (has_trailing_after_semi(cl)) {
                        mod.has_parse_error = true;
                        mod.parse_error_msg = "unexpected trailing tokens after forward .func/.entry near line " +
                                              std::to_string(j + 1);
                        return mod;
                    }
                    body_open = -1;
                    break;
                }
                if (brace != std::string::npos) {
                    header_buf += (header_buf.empty() ? "" : "\n") + cl.substr(0, brace);
                    body_open_suffix = cl.substr(brace + 1);
                    body_open = j;
                    break;
                }
                header_buf += (header_buf.empty() ? "" : "\n") + cl;
            }
            if (body_open < 0) {
                i = j + 1;
                continue;
            }
            fn.body_open_line = body_open;

            const std::string kw = is_entry_def ? ".entry" : ".func";
            size_t h_kw = header_buf.find(kw);
            size_t scan = (h_kw != std::string::npos) ? (h_kw + kw.size()) : 0;
            while (scan < header_buf.size() && std::isspace(static_cast<unsigned char>(header_buf[scan]))) ++scan;

            // Optional (.param / .reg return_val) block on .func before function name
            if (!is_entry_def && scan < header_buf.size() && header_buf[scan] == '(') {
                size_t ret_rp = header_buf.find(')', scan + 1);
                if (ret_rp != std::string::npos) {
                    auto ret_items = split_by_char(header_buf.substr(scan + 1, ret_rp - scan - 1), ',');
                    int dummy_idx = 0;
                    for (const auto& ri : ret_items) {
                        std::string rclean = trim_ws(ri);
                        if (rclean.empty()) continue;
                        PtxParam rp_decl;
                        parse_param_decl(rclean, dummy_idx++, rp_decl, fn);
                        if (!rp_decl.name.empty()) {
                            fn.return_params.push_back(std::move(rp_decl));
                        }
                    }
                    scan = ret_rp + 1;
                    while (scan < header_buf.size() && std::isspace(static_cast<unsigned char>(header_buf[scan]))) ++scan;
                }
            }

            size_t lp = header_buf.find('(', scan);
            size_t rp = (lp != std::string::npos) ? header_buf.find(')', lp) : std::string::npos;
            if (lp != std::string::npos && rp != std::string::npos) {
                fn.name = trim_ws(header_buf.substr(scan, lp - scan));
                fn.pre_param_header = trim_ws(header_buf.substr(0, lp + 1));
                std::string param_block = header_buf.substr(lp + 1, rp - lp - 1);
                fn.post_param_directives = trim_ws(header_buf.substr(rp + 1));

                size_t dummy_pos = std::string::npos;
                if (fn.post_param_directives.find(';') != std::string::npos ||
                    has_keyword_token(fn.post_param_directives, ".entry", dummy_pos) ||
                    has_keyword_token(fn.post_param_directives, ".func", dummy_pos) ||
                    fn.pre_param_header.find(';') != std::string::npos ||
                    fn.name.empty() || fn.name.find(';') != std::string::npos ||
                    fn.name.find_first_of(" \t\r\n") != std::string::npos) {
                    mod.has_parse_error = true;
                    mod.parse_error_msg = "malformed or smuggled .entry/.func header near line " + std::to_string(i + 1);
                    return mod;
                }

                auto param_items = split_by_char(param_block, ',');
                int pidx = 0;
                for (const auto& pi : param_items) {
                    std::string pclean = trim_ws(pi);
                    if (pclean.empty()) continue;
                    PtxParam pp;
                    parse_param_decl(pclean, pidx++, pp, fn);
                    fn.params.push_back(std::move(pp));
                }

                auto parse_ntid = [&](const std::string& nkw, uint32_t out[3]) {
                    size_t pos = fn.post_param_directives.find(nkw);
                    if (pos == std::string::npos) return;
                    std::string sub = fn.post_param_directives.substr(pos + nkw.size());
                    size_t nl = sub.find('\n');
                    if (nl != std::string::npos) sub = sub.substr(0, nl);
                    auto nums = split_by_char(sub, ',');
                    out[0] = out[1] = out[2] = 1;
                    for (size_t k = 0; k < std::min<size_t>(3, nums.size()); ++k) {
                        out[k] = static_cast<uint32_t>(std::strtoul(nums[k].c_str(), nullptr, 0));
                    }
                };
                parse_ntid(".reqntid", fn.reqntid);
                parse_ntid(".maxntid", fn.maxntid);
            } else {
                fn.name = trim_ws(header_buf.substr(scan));
                fn.pre_param_header = trim_ws(header_buf) + "(";
                size_t dummy_pos = std::string::npos;
                if (fn.name.empty() || fn.name.find(';') != std::string::npos ||
                    fn.name.find_first_of(" \t\r\n") != std::string::npos ||
                    has_keyword_token(fn.name, ".entry", dummy_pos) ||
                    has_keyword_token(fn.name, ".func", dummy_pos)) {
                    mod.has_parse_error = true;
                    mod.parse_error_msg = "malformed or smuggled parameterless .entry/.func header near line " +
                                          std::to_string(i + 1);
                    return mod;
                }
            }

            // Lexical statement stream inside function body:
            // Accurately distinguishes block braces `{`/`}` from multi-line vector operand/initializer braces
            // (e.g. `ld.global.v2.u32 {\n %r1, %r2}, [%rd1];` and `{ st.global.u32\n [%rd1], 42;\n}`),
            // handles comments/strings/same-line `;`/inline labels, and fails closed on any syntax ambiguity.
            int block_depth = 1;
            int vec_brace_depth = 0;
            int paren_depth = 0;
            int bracket_depth = 0;
            bool in_str = false;
            int stmt_id = 0;
            std::string stmt_buf;
            int stmt_start_line = body_open;

            auto is_valid_label_ident = [](const std::string& cand) -> bool {
                if (cand.empty()) return false;
                char c0 = cand[0];
                if (c0 == '.' || c0 == '@' || std::isdigit(static_cast<unsigned char>(c0))) return false;
                for (char ch : cand) {
                    if (!(std::isalnum(static_cast<unsigned char>(ch)) || ch == '_' || ch == '$' || ch == '%')) {
                        return false;
                    }
                }
                return true;
            };

            auto emit_directive_or_inst = [&](const std::string& sub_cl_in, int line_no, bool terminated_by_semi) {
                std::string sub_cl = trim_ws(sub_cl_in);
                if (sub_cl.empty()) return;
                PtxStmt st;
                st.id = stmt_id++;
                st.line_no = line_no;
                st.raw_line = "    " + sub_cl;
                if (sub_cl[0] == '.') {
                    st.kind = PtxStmtKind::Directive;
                    auto toks = split_ws(sub_cl);
                    const std::string& d0 = toks.empty() ? std::string() : toks[0];
                    auto has_leading_dir_mod = [&](const char* mod_name) -> bool {
                        for (size_t ti = 0; ti < toks.size(); ++ti) {
                            const auto& tk = toks[ti];
                            if (tk == ".align") {
                                ++ti; // skip numeric alignment argument
                                continue;
                            }
                            if (tk.empty() || tk[0] != '.') break;
                            for (const auto& m : split_dot_modifiers(tk)) {
                                if (m == mod_name) return true;
                            }
                        }
                        return false;
                    };
                    if (d0 == ".loc" || d0 == ".file") {
                        // Soundness: PTX `.loc`/`.file` NEVER uses `;`! A semicolon on a `.loc`/`.file`
                        // statement means an instruction was smuggled after `.loc` on the same line!
                        if (terminated_by_semi || sub_cl.find('[') != std::string::npos ||
                            sub_cl.find('%') != std::string::npos) {
                            mod.has_parse_error = true;
                            mod.parse_error_msg = "smuggled instruction or illegal token on " + d0 +
                                                  " directive in '" + fn.name + "' at line " + std::to_string(line_no + 1);
                            return;
                        }
                    } else if (has_leading_dir_mod(".reg")) {
                        st.is_hoistable_decl = true;
                        std::string reg_err;
                        if (!parse_reg_decl(sub_cl, fn, reg_err)) {
                            mod.has_parse_error = true;
                            mod.parse_error_msg = reg_err + " in '" + fn.name + "' at line " + std::to_string(line_no + 1);
                            return;
                        }
                    } else if (has_leading_dir_mod(".param")) {
                        PtxParam lp;
                        parse_param_decl(sub_cl, static_cast<int>(fn.local_param_decls.size()), lp, fn);
                        if (!lp.name.empty()) {
                            fn.local_param_decls.push_back(std::move(lp));
                        }
                    } else if (has_leading_dir_mod(".shared")) {
                        st.is_hoistable_decl = true;
                        PtxSharedDecl sdecl;
                        if (parse_shared_decl_line(sub_cl, false, sdecl)) {
                            fn.local_shared_decls.push_back(sdecl);
                        } else {
                            mod.has_parse_error = true;
                            mod.parse_error_msg = "unparseable .shared directive in '" + fn.name + "'";
                        }
                    } else if (has_leading_dir_mod(".local")) {
                        st.is_hoistable_decl = true;
                        if (!parse_local_decl_line(sub_cl, fn)) {
                            mod.has_parse_error = true;
                            mod.parse_error_msg = "unparseable .local directive in '" + fn.name + "'";
                        }
                    } else if (has_leading_dir_mod(".const")) {
                        PtxConstDecl cdecl;
                        if (parse_const_decl_line(sub_cl, cdecl)) {
                            fn.local_const_decls.push_back(std::move(cdecl));
                        } else {
                            mod.has_parse_error = true;
                            mod.parse_error_msg = "unparseable .const directive in '" + fn.name + "'";
                        }
                    } else if (d0 == ".branchtargets" && !fn.stmts.empty() &&
                               fn.stmts.back().kind == PtxStmtKind::Label) {
                        std::string rest = trim_ws(sub_cl.substr(14));
                        if (!rest.empty() && rest.back() == ';') rest.pop_back();
                        fn.branch_target_tables[fn.stmts.back().label_name] = split_by_char(rest, ',');
                    } else if (d0 == ".pragma") {
                        if (!is_valid_ptx_pragma_stmt(sub_cl)) {
                            mod.has_parse_error = true;
                            mod.parse_error_msg = "malformed or smuggled .pragma directive in '" +
                                                  fn.name + "' at line " + std::to_string(line_no + 1);
                            return;
                        }
                    } else if (d0 == ".callprototype" ||
                               d0 == ".sreg" || d0 == ".maxregcount" || d0 == ".minnctapersm" ||
                               d0 == ".branchtargets") {
                        // Valid PTX body directive (note: `.section` is module-scope debug-only, rejected in body;
                        // `.align` is only valid as a modifier on .reg/.shared/.local/.const/.param handled above)
                    } else {
                        mod.has_parse_error = true;
                        mod.parse_error_msg = "unrecognized PTX directive '" + d0 + "' inside '" +
                                              fn.name + "' at line " + std::to_string(line_no + 1);
                        return;
                    }
                } else {
                    st.kind = PtxStmtKind::Instruction;
                    decode_instruction(st, sub_cl, fn);
                }
                fn.stmts.push_back(std::move(st));
            };

            int k = body_open;
            for (; k < nlines && block_depth > 0; ++k) {
                std::string cl = (k == body_open)
                                     ? body_open_suffix
                                     : strip_comments_stateful(mod.lines[k], in_block_comment);

                for (size_t pos = 0; pos < cl.size(); ++pos) {
                    char c = cl[pos];
                    if (in_str) {
                        stmt_buf.push_back(c);
                        if (c == '\\') {
                            if (pos + 1 < cl.size()) {
                                stmt_buf.push_back(cl[++pos]);
                            }
                            continue;
                        }
                        if (c == '"') {
                            in_str = false;
                        }
                        continue;
                    }
                    if (c == '"') {
                        if (stmt_buf.empty()) stmt_start_line = k;
                        in_str = true;
                        stmt_buf.push_back(c);
                        continue;
                    }
                    if (c == '(') {
                        if (stmt_buf.empty()) stmt_start_line = k;
                        ++paren_depth;
                        stmt_buf.push_back(c);
                        continue;
                    }
                    if (c == ')') {
                        if (paren_depth == 0) {
                            mod.has_parse_error = true;
                            mod.parse_error_msg = "unmatched ')' in '" + fn.name + "' at line " + std::to_string(k + 1);
                            return mod;
                        }
                        --paren_depth;
                        stmt_buf.push_back(c);
                        continue;
                    }
                    if (c == '[') {
                        if (stmt_buf.empty()) stmt_start_line = k;
                        ++bracket_depth;
                        stmt_buf.push_back(c);
                        continue;
                    }
                    if (c == ']') {
                        if (bracket_depth == 0) {
                            mod.has_parse_error = true;
                            mod.parse_error_msg = "unmatched ']' in '" + fn.name + "' at line " + std::to_string(k + 1);
                            return mod;
                        }
                        --bracket_depth;
                        stmt_buf.push_back(c);
                        continue;
                    }
                    if (c == '{') {
                        if (paren_depth == 0 && bracket_depth == 0 && vec_brace_depth == 0 &&
                            trim_ws(stmt_buf).empty()) {
                            ++block_depth;
                            stmt_buf.clear();
                            PtxStmt st;
                            st.id = stmt_id++;
                            st.line_no = k;
                            st.kind = PtxStmtKind::BlockOpen;
                            st.raw_line = "{";
                            fn.stmts.push_back(std::move(st));
                        } else {
                            if (stmt_buf.empty()) stmt_start_line = k;
                            ++vec_brace_depth;
                            stmt_buf.push_back(c);
                        }
                        continue;
                    }
                    if (c == '}') {
                        if (vec_brace_depth > 0) {
                            --vec_brace_depth;
                            stmt_buf.push_back(c);
                        } else {
                            if (paren_depth != 0 || bracket_depth != 0 || !trim_ws(stmt_buf).empty()) {
                                mod.has_parse_error = true;
                                mod.parse_error_msg = "unterminated statement before '}' in '" + fn.name + "' at line " + std::to_string(k + 1);
                                return mod;
                            }
                            --block_depth;
                            stmt_buf.clear();
                            if (block_depth == 0) {
                                std::string trailing = trim_ws(cl.substr(pos + 1));
                                if (!trailing.empty()) {
                                    mod.has_parse_error = true;
                                    mod.parse_error_msg = "unexpected trailing tokens after '}' of '" + fn.name + "' at line " + std::to_string(k + 1);
                                    return mod;
                                }
                                fn.body_close_line = k;
                                break;
                            }
                            PtxStmt st;
                            st.id = stmt_id++;
                            st.line_no = k;
                            st.kind = PtxStmtKind::BlockClose;
                            st.raw_line = "}";
                            fn.stmts.push_back(std::move(st));
                        }
                        continue;
                    }
                    if (c == ':' && vec_brace_depth == 0 && paren_depth == 0 && bracket_depth == 0) {
                        bool is_double_colon = (pos + 1 < cl.size() && cl[pos + 1] == ':') ||
                                               (pos > 0 && cl[pos - 1] == ':');
                        if (!is_double_colon) {
                            std::string cand = trim_ws(stmt_buf);
                            if (is_valid_label_ident(cand)) {
                                PtxStmt lbl;
                                lbl.id = stmt_id++;
                                lbl.line_no = k;
                                lbl.kind = PtxStmtKind::Label;
                                lbl.label_name = cand;
                                lbl.raw_line = cand + ":";
                                fn.stmts.push_back(std::move(lbl));
                                stmt_buf.clear();
                                continue;
                            }
                        }
                        stmt_buf.push_back(c);
                        continue;
                    }
                    if (c == ';' && vec_brace_depth == 0 && paren_depth == 0 && bracket_depth == 0) {
                        stmt_buf.push_back(';');
                        emit_directive_or_inst(stmt_buf, stmt_start_line, /*terminated_by_semi=*/true);
                        if (mod.has_parse_error) return mod;
                        stmt_buf.clear();
                        continue;
                    }
                    if (stmt_buf.empty() && !std::isspace(static_cast<unsigned char>(c))) {
                        stmt_start_line = k;
                    }
                    stmt_buf.push_back(c);
                }

                // Handle semicolon-less PTX debug directives (`.loc ...`, `.file ...`) at end of line
                if (block_depth > 0 && !in_str && vec_brace_depth == 0 && paren_depth == 0 && bracket_depth == 0) {
                    std::string tbuf = trim_ws(stmt_buf);
                    if ((tbuf.rfind(".loc", 0) == 0 && (tbuf.size() == 4 || std::isspace(static_cast<unsigned char>(tbuf[4])))) ||
                        (tbuf.rfind(".file", 0) == 0 && (tbuf.size() == 5 || std::isspace(static_cast<unsigned char>(tbuf[5]))))) {
                        emit_directive_or_inst(tbuf, stmt_start_line, /*terminated_by_semi=*/false);
                        if (mod.has_parse_error) return mod;
                        stmt_buf.clear();
                    } else if (!stmt_buf.empty() && !std::isspace(static_cast<unsigned char>(stmt_buf.back()))) {
                        stmt_buf.push_back(' ');
                    }
                }
            }

            if (block_depth != 0 || vec_brace_depth != 0 || paren_depth != 0 || bracket_depth != 0 || in_str) {
                mod.has_parse_error = true;
                mod.parse_error_msg = "unclosed block/brace/string in function '" + fn.name + "'";
                return mod;
            }

            // Soundness (W1): Enforce strict declared `.param` bounds on every `ld.param`/`st.param`!
            // Prevents OOB constant displacement (e.g. `ld.param.u64 %rd, [p0 + 16]`) or dynamic register
            // offsets from reading the appended `__kg_ctx` ExtraParam pointer or adjacent kernel params.
            {
                auto calc_param_bytes = [](const PtxParam& p) -> uint64_t {
                    if (p.array_bytes > 0) return static_cast<uint64_t>(p.array_bytes);
                    std::string ty = p.type;
                    if (ty.empty()) return 0ULL;
                    if (ty[0] != '.') ty = "." + ty;
                    uint64_t vec = 1ULL;
                    uint64_t elem = 0ULL;
                    for (const auto& m : split_dot_modifiers(ty)) {
                        if (m == ".v2") { vec = 2ULL; continue; }
                        if (m == ".v4") { vec = 4ULL; continue; }
                        if (m == ".v8") { vec = 8ULL; continue; }
                        if (m.find("128") != std::string::npos) elem = 16ULL;
                        else if (m.find("64") != std::string::npos) elem = 8ULL;
                        else if (m.find("32") != std::string::npos) elem = 4ULL;
                        else if (m.find("16") != std::string::npos) elem = 2ULL;
                        else if (m.find('8') != std::string::npos) elem = 1ULL;
                        else if (m == ".pred") elem = 1ULL;
                    }
                    return elem * vec;
                };
                for (const auto& p : fn.params) {
                    if (p.is_reg_param && (p.type.find(".v2") != std::string::npos ||
                                           p.type.find(".v4") != std::string::npos ||
                                           p.type.find(".v8") != std::string::npos)) {
                        mod.has_parse_error = true;
                        mod.parse_error_msg = "vector register parameter '" + p.name + "' rejected by fail-closed alias isolation";
                        return mod;
                    }
                }
                for (const auto& rp : fn.return_params) {
                    if (rp.is_reg_param && (rp.type.find(".v2") != std::string::npos ||
                                            rp.type.find(".v4") != std::string::npos ||
                                            rp.type.find(".v8") != std::string::npos)) {
                        mod.has_parse_error = true;
                        mod.parse_error_msg = "vector register return parameter '" + rp.name + "' rejected by fail-closed alias isolation";
                        return mod;
                    }
                }
                struct ParamSpanInfo {
                    uint64_t bytes = 0;
                    bool writable = false;
                };
                std::unordered_map<std::string, ParamSpanInfo> allowed_params;
                for (const auto& p : fn.params) {
                    if (!p.name.empty() && !p.is_reg_param) {
                        allowed_params[p.name] = {calc_param_bytes(p), /*writable=*/false};
                    }
                }
                for (const auto& rp : fn.return_params) {
                    if (!rp.name.empty() && !rp.is_reg_param) {
                        allowed_params[rp.name] = {calc_param_bytes(rp), /*writable=*/true};
                    }
                }
                for (const auto& lp : fn.local_param_decls) {
                    if (!lp.name.empty() && !lp.is_reg_param) {
                        uint64_t lbytes = calc_param_bytes(lp);
                        auto existing = allowed_params.find(lp.name);
                        if (existing != allowed_params.end()) {
                            // Fail-Closed: forbid block-scope `.param` shadowing of entry/return params
                            // or conflicting duplicate local `.param` declarations (blocks __kg_ctx spoofing).
                            if (!existing->second.writable || existing->second.bytes != lbytes) {
                                mod.has_parse_error = true;
                                mod.parse_error_msg = "shadowing or conflicting local .param symbol '" + lp.name +
                                                      "' in '" + fn.name + "' rejected by fail-closed param isolation";
                                return mod;
                            }
                        } else {
                            allowed_params[lp.name] = {lbytes, /*writable=*/true};
                        }
                    }
                }
                for (auto& st : fn.stmts) {
                    if (st.kind != PtxStmtKind::Instruction) continue;
                    // C1 defense-in-depth: reject vector-component register operands (e.g. %v.x/.y/.r/.g)
                    // on any non-special register so sub-register aliasing can never bypass SSA/SACE tracking.
                    auto check_dotted_reg = [&](const std::string& r) {
                        if (is_reg_token(r) && !is_allowed_special_dotted_reg(r)) {
                            st.is_unsupported_unsafe_op = true;
                            st.unsafe_op_reason = "vector-component register operand '" + r +
                                                  "' rejected by fail-closed alias isolation";
                        }
                    };
                    if (!st.guard_pred.empty()) check_dotted_reg(st.guard_pred);
                    for (const auto& op : st.operands) {
                        for (const auto& r : extract_regs_from_operand(op)) {
                            check_dotted_reg(r);
                        }
                    }
                    if (st.is_unsupported_unsafe_op) continue;

                    if (st.mem.kind == PtxMemKind::None) continue;
                    if (st.mem.space != PtxSpace::Param) continue;
                    bool is_w = (st.mem.kind == PtxMemKind::Store ||
                                 st.mem.kind == PtxMemKind::Atomic ||
                                 st.mem.kind == PtxMemKind::Reduce);
                    if (!st.mem.base_is_symbol) {
                        st.is_unsupported_unsafe_op = true;
                        st.unsafe_op_reason = "dynamic register-indexed .param access '" + st.full_opcode +
                                              "' rejected by fail-closed param isolation";
                        continue;
                    }
                    auto pit = allowed_params.find(st.mem.base_reg);
                    if (pit == allowed_params.end() || pit->second.bytes == 0) {
                        st.is_unsupported_unsafe_op = true;
                        st.unsafe_op_reason = "undeclared or unsized .param symbol '" + st.mem.base_reg + "'";
                        continue;
                    }
                    if (is_w && !pit->second.writable) {
                        st.is_unsupported_unsafe_op = true;
                        st.unsafe_op_reason = "illegal write to read-only .param '" + st.mem.base_reg + "'";
                        continue;
                    }
                    uint64_t sz = pit->second.bytes;
                    uint64_t w = static_cast<uint64_t>(st.mem.access_bytes);
                    if (st.mem.const_offset < 0 ||
                        static_cast<uint64_t>(st.mem.const_offset) > sz ||
                        w > sz - static_cast<uint64_t>(st.mem.const_offset)) {
                        st.is_unsupported_unsafe_op = true;
                        st.unsafe_op_reason = "out-of-bounds .param access on '" + st.mem.base_reg +
                                              "' (offset=" + std::to_string(st.mem.const_offset) +
                                              ", width=" + std::to_string(w) +
                                              ", declared=" + std::to_string(sz) + ")";
                        continue;
                    }
                }
            }

            build_cfg_and_dominators(fn);
            uint64_t next_vregs = 0;
            if (__builtin_add_overflow(mod.total_virtual_regs, fn.virtual_reg_count, &next_vregs)) {
                mod.has_parse_error = true;
                mod.parse_error_msg = "module total virtual register count overflow";
                return mod;
            }
            mod.total_virtual_regs = next_vregs;
            int close_line = fn.body_close_line;
            mod.functions.push_back(std::move(fn));
            i = (close_line >= i) ? (close_line + 1) : (k + 1);
            continue;
        }

        // Fail-Closed Module-Level Directive Whitelist (W1):
        // Explicitly allow only safe module-scope metadata/forward-decls; reject `.alias`, `.tex`, `.surf`, etc.!
        if ((is_entry_def || is_func_def) && clean.find('{') == std::string::npos && clean.back() == ';') {
            if (has_trailing_after_semi(clean)) {
                mod.has_parse_error = true;
                mod.parse_error_msg = "unexpected trailing tokens after forward .func/.entry near line " + std::to_string(i + 1);
                return mod;
            }
            // Single-line forward declaration of `.func` / `.entry`
            ++i;
            continue;
        }
        if (clean.rfind(".file", 0) == 0 && (clean.size() == 5 || std::isspace(static_cast<unsigned char>(clean[5])))) {
            if (line_has_entry || line_has_func || has_embedded_dot_directive(clean, 5)) {
                mod.has_parse_error = true;
                mod.parse_error_msg = "malformed module-scope .file line or trailing directive near line " + std::to_string(i + 1);
                return mod;
            }
            ++i;
            continue;
        }
        if (clean.rfind(".pragma", 0) == 0 && (clean.size() == 7 || std::isspace(static_cast<unsigned char>(clean[7])))) {
            if (line_has_entry || line_has_func || clean.find('{') != std::string::npos || has_trailing_after_semi(clean)) {
                mod.has_parse_error = true;
                mod.parse_error_msg = "malformed module-scope .pragma line near line " + std::to_string(i + 1);
                return mod;
            }
            int j_p = i;
            std::string pbuf = clean;
            while (pbuf.find(';') == std::string::npos && j_p + 1 < nlines) {
                ++j_p;
                pbuf += " " + trim_ws(strip_comments_stateful(mod.lines[j_p], in_block_comment));
            }
            if (pbuf.find(';') == std::string::npos || has_trailing_after_semi(pbuf) || !is_valid_ptx_pragma_stmt(pbuf)) {
                mod.has_parse_error = true;
                mod.parse_error_msg = "malformed or trailing tokens after module-scope .pragma near line " + std::to_string(j_p + 1);
                return mod;
            }
            i = j_p + 1;
            continue;
        }
        if (clean.rfind(".section", 0) == 0 && (clean.size() == 8 || std::isspace(static_cast<unsigned char>(clean[8])))) {
            auto stoks = split_ws(clean);
            bool is_debug_sec = (stoks.size() >= 2 &&
                                 (stoks[1].rfind(".debug_", 0) == 0 || stoks[1].rfind(".nv_debug_", 0) == 0) &&
                                 (stoks.size() == 2 || stoks[2][0] == '{'));
            if (!is_debug_sec || line_has_entry || line_has_func) {
                mod.has_parse_error = true;
                mod.parse_error_msg = "unsupported non-debug module-scope .section near line " + std::to_string(i + 1);
                return mod;
            }
            int sdepth = 0;
            bool s_in_str = false;
            bool saw_open = false;
            bool saw_close_trailing = false;
            auto upd_s = [&](const std::string& seg) {
                for (size_t ci = 0; ci < seg.size(); ++ci) {
                    if (s_in_str) {
                        if (seg[ci] == '\\') {
                            if (ci + 1 < seg.size()) ++ci;
                            continue;
                        }
                        if (seg[ci] == '"') s_in_str = false;
                        continue;
                    }
                    if (seg[ci] == '"') {
                        s_in_str = true;
                        continue;
                    }
                    if (saw_open && sdepth == 0 && !std::isspace(static_cast<unsigned char>(seg[ci]))) {
                        saw_close_trailing = true;
                    }
                    if (seg[ci] == '{') { ++sdepth; saw_open = true; }
                    else if (seg[ci] == '}' && sdepth > 0) --sdepth;
                }
            };
            upd_s(clean);
            int j_s = i;
            while ((!saw_open || sdepth > 0) && j_s + 1 < nlines) {
                ++j_s;
                std::string nxt = trim_ws(strip_comments_stateful(mod.lines[j_s], in_block_comment));
                size_t tmp_d = std::string::npos;
                if (has_keyword_token(nxt, ".entry", tmp_d) || has_keyword_token(nxt, ".func", tmp_d)) {
                    mod.has_parse_error = true;
                    mod.parse_error_msg = "smuggled function inside .section near line " + std::to_string(j_s + 1);
                    return mod;
                }
                upd_s(nxt);
            }
            if (!saw_open || sdepth != 0 || saw_close_trailing) {
                mod.has_parse_error = true;
                mod.parse_error_msg = "unclosed or trailing tokens after module-scope .section near line " + std::to_string(i + 1);
                return mod;
            }
            i = j_s + 1;
            continue;
        }

        // Reject any unrecognized or unmodeled module-scope directive (e.g. `.alias`, `.tex`, `.surf`, etc.)
        {
            auto mtoks = split_ws(clean);
            std::string first_tok = mtoks.empty() ? clean : mtoks[0];
            mod.has_parse_error = true;
            mod.parse_error_msg = "unsupported or unmodeled module-scope directive '" + first_tok +
                                  "' near line " + std::to_string(i + 1);
            return mod;
        }
    }

    if (in_block_comment) {
        mod.has_parse_error = true;
        mod.parse_error_msg = "unclosed block comment /* ... */ in PTX module";
        return mod;
    }

    // Post-parse Fail-Closed invariant: NO `.entry` or `.func` body may survive outside `mod.functions`!
    {
        std::vector<uint8_t> covered(static_cast<size_t>(nlines), 0);
        for (const auto& fn : mod.functions) {
            int lo = std::max(0, fn.header_start_line);
            int hi = std::min(nlines - 1, fn.body_close_line);
            for (int ln = lo; ln <= hi; ++ln) covered[static_cast<size_t>(ln)] = 1;
        }
        bool chk_bc = false;
        for (int ln = 0; ln < nlines; ++ln) {
            std::string cl = trim_ws(strip_comments_stateful(mod.lines[ln], chk_bc));
            if (covered[static_cast<size_t>(ln)] || cl.empty()) continue;
            size_t tmp_pos = std::string::npos;
            if (has_keyword_token(cl, ".entry", tmp_pos)) {
                mod.has_parse_error = true;
                mod.parse_error_msg = "unparsed .entry outside function list at line " + std::to_string(ln + 1);
                return mod;
            }
            if (has_keyword_token(cl, ".func", tmp_pos) && cl.find('{') != std::string::npos) {
                mod.has_parse_error = true;
                mod.parse_error_msg = "unparsed .func body outside function list at line " + std::to_string(ln + 1);
                return mod;
            }
        }
    }

    return mod;
}

} // namespace kernelguard
