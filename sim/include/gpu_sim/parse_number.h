#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace gpu_sim {

// Decimal or 0x-prefixed hexadecimal, wholly consumed, at most `max`; no sign, no
// whitespace. `out` is written only on success. The config file, the command line and the
// runner's numeric flags all read numbers through this grammar.
inline bool parse_unsigned(const std::string& text, uint64_t max, uint64_t& out) {
    const bool hex = text.size() > 2 && text[0] == '0' && (text[1] == 'x' || text[1] == 'X');
    const uint64_t base = hex ? 16 : 10;
    size_t pos = hex ? 2 : 0;
    if (pos >= text.size()) return false;
    uint64_t value = 0;
    for (; pos < text.size(); ++pos) {
        const char ch = text[pos];
        uint64_t digit = 0;
        if (ch >= '0' && ch <= '9') digit = static_cast<uint64_t>(ch - '0');
        else if (hex && ch >= 'a' && ch <= 'f') digit = static_cast<uint64_t>(ch - 'a' + 10);
        else if (hex && ch >= 'A' && ch <= 'F') digit = static_cast<uint64_t>(ch - 'A' + 10);
        else return false;
        if (digit > max || value > (max - digit) / base) return false;
        value = value * base + digit;
    }
    out = value;
    return true;
}

inline bool parse_u32(const std::string& text, uint32_t& out) {
    uint64_t value = 0;
    if (!parse_unsigned(text, UINT32_MAX, value)) return false;
    out = static_cast<uint32_t>(value);
    return true;
}

inline bool parse_u64(const std::string& text, uint64_t& out) {
    return parse_unsigned(text, UINT64_MAX, out);
}

} // namespace gpu_sim
