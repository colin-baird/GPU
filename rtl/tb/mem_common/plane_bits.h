// plane_bits.h — generic bit accessors over Verilator port storage, shared by
// the benches and harnesses that drive a DUT whose ports are packed PLANES
// rather than scalars.
//
// Verilator gives a packed port one of two shapes depending on its width: a
// scalar integer up to 64 bits, or a word array (`VlWide`) above that. Which
// one a port gets is a width accident of the elaborated geometry, so a reader
// whose geometry varies calls `plane_bits`, which picks the form from the
// port's C++ type at compile time. The two forms underneath stay callable on
// their own for a consumer that holds a raw word pointer or writes a field.
//
// Header-only and testbench-only; nothing here is ever synthesized.
#pragma once

#include <cstdint>
#include <type_traits>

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

// A field of up to 64 bits of a packed port, whatever storage Verilator gave
// it: a scalar is shifted whole, a word array is read through its words.
template <typename Plane>
uint64_t plane_bits(const Plane& plane, uint32_t lsb, uint32_t width) {
    if constexpr (std::is_integral_v<Plane>) {
        return get_scalar(plane, lsb, width);
    } else {
        return get_bits(plane.data(), lsb, width);
    }
}

}  // namespace rtl_tb
