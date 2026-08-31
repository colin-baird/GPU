// plane_bits.h — generic bit accessors over Verilator port storage, shared by
// the benches and harnesses that drive a DUT whose ports are packed PLANES
// rather than scalars.
//
// Verilator gives a packed port one of two shapes depending on its width: a
// scalar integer up to 64 bits, or a word array (`VlWide`) above that. A
// consumer slicing per-port fields out of such a port needs both forms, and
// which one it gets is a width accident of the elaborated geometry — so the
// two live side by side here and a caller picks by the port's storage, not by
// what the field means.
//
// Header-only and testbench-only; nothing here is ever synthesized.
#pragma once

#include <cstdint>

namespace rtl_tb {

// A field of a wide (word-array) port.
inline uint64_t get_bits(const uint32_t* w, uint32_t lsb, uint32_t width) {
    uint64_t v = 0;
    for (uint32_t i = 0; i < width; i++) {
        const uint32_t b = lsb + i;
        v |= static_cast<uint64_t>((w[b / 32] >> (b % 32)) & 1u) << i;
    }
    return v;
}

// A field of a scalar port.
template <typename T>
uint64_t get_scalar(const T& port, uint32_t lsb, uint32_t width) {
    return (static_cast<uint64_t>(port) >> lsb) &
           ((width >= 64) ? ~0ull : ((1ull << width) - 1ull));
}

template <typename T>
void set_scalar(T& port, uint32_t lsb, uint32_t width, uint64_t v) {
    const uint64_t m = ((width >= 64) ? ~0ull : ((1ull << width) - 1ull)) << lsb;
    port = static_cast<T>((static_cast<uint64_t>(port) & ~m) |
                          ((v << lsb) & m));
}

}  // namespace rtl_tb
