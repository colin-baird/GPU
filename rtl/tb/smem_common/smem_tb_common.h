// Shared helpers for the scratchpad TB family (tb/butterfly_net/,
// tb/smem_route_detect/, tb/smem_serial_drain/, tb/smem_unit/) — the peer of
// tb/fifo_common/fifo_tb_common.h. Three things live here because each is a
// golden statement the suites must share or drift apart on:
//
//   * get_field / set_field — the flat-vector port convention: element
//     `index` owns bits [index*width +: width], and Verilator hands anything
//     wider than 64 bits over as an array of 32-bit words.
//   * smem_routed_bank — the butterfly control encoding, restated once: with
//     per-stage {mode, value} controls, which position does source position p
//     reach? An encoding change must move every suite at once, so the rule
//     has one home.
//   * SmemTbRng — the deterministic PRNG the random sweeps share (an LCG
//     advance whitened by a xorshift-multiply); seeds stay per-suite so the
//     sweeps explore different corners.
#pragma once

#include <cstdint>

namespace smem_tb {

inline uint32_t get_field(const uint32_t* words, int lo, int width) {
    const int word = lo / 32;
    const int offset = lo % 32;
    uint64_t raw = static_cast<uint64_t>(words[word]) >> offset;
    if (offset + width > 32) {
        raw |= static_cast<uint64_t>(words[word + 1]) << (32 - offset);
    }
    const uint32_t mask = width >= 32 ? 0xFFFFFFFFu : ((1u << width) - 1u);
    return static_cast<uint32_t>(raw) & mask;
}

inline void set_field(uint32_t* words, int lo, int width, uint32_t value) {
    const uint32_t mask = width >= 32 ? 0xFFFFFFFFu : ((1u << width) - 1u);
    value &= mask;
    const int word = lo / 32;
    const int offset = lo % 32;
    words[word] = (words[word] & ~(mask << offset)) | (value << offset);
    if (offset + width > 32) {
        const int carried = offset + width - 32;
        const uint32_t hi_mask = (1u << carried) - 1u;
        words[word + 1] =
            (words[word + 1] & ~hi_mask) | ((value >> (32 - offset)) & hi_mask);
    }
}

// The network rule: for an XOR-mode bit the destination bit is the source
// position's bit XOR the control value; for a forced bit it is the forced
// constant. `stages` defaults to the scratchpad's 4 bank-index bits
// (smem_pkg::NET_STAGES == BANK_SEL_W at 16 banks).
inline uint32_t smem_routed_bank(uint32_t pos, uint32_t mode, uint32_t value,
                                 int stages = 4) {
    uint32_t bank = 0;
    for (int k = 0; k < stages; k++) {
        const uint32_t vbit = (value >> k) & 1u;
        const uint32_t bit = (((mode >> k) & 1u) != 0u)
                                 ? vbit
                                 : (((pos >> k) & 1u) ^ vbit);
        bank |= bit << k;
    }
    return bank;
}

struct SmemTbRng {
    uint32_t state;
    explicit SmemTbRng(uint32_t seed) : state(seed) {}
    uint32_t operator()() {
        state = state * 1664525u + 1013904223u;
        uint32_t x = state;
        x ^= x >> 16;
        x *= 2246822519u;
        x ^= x >> 13;
        return x;
    }
};

}  // namespace smem_tb
