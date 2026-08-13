// Shared helpers for the issue->writeback spine TBs (gprf_file, opcol,
// wb_arbiter, opcol_wb_cluster): the dispatch_pkg::dispatch_bundle_t packing
// and the wide-port (1,024-bit operand vector) accessors.
//
// The bit layout here mirrors rtl/core/dispatch_pkg.sv's packed struct --
// fields MSB-first in declaration order -- and must move with it:
//   [127:125] warp   [124:93] pc   [92:90] unit   [89:80] op   [79] has_rd
//   [78:74] rd       [73:69] rs1   [68:64] rs2    [63:32] imm  [31:0] mask
#pragma once

#include <cstdint>

namespace dispatch_tb {

constexpr int kLanes = 32;
constexpr int kNumWarps = 8;
constexpr int kNumRegs = 32;
constexpr int kNumFixed = 3;
constexpr int kBundleWords = 4;   // 128 bits as 4 x 32-bit Verilator words

// Exec-unit encoding, mirroring dispatch_pkg::exec_unit_e by value.
enum class Unit : uint32_t {
    kAlu = 0,
    kMultiply = 1,
    kDivide = 2,
    kLdst = 3,
    kSfu = 4,
    kSystem = 5,
    kTensor = 6,
    kCopy = 7
};

struct Bundle {
    uint32_t warp = 0;
    uint32_t pc = 0;
    Unit unit = Unit::kAlu;
    uint32_t op = 0;
    bool has_rd = false;
    uint32_t rd = 0;
    uint32_t rs1 = 0;
    uint32_t rs2 = 0;
    uint32_t imm = 0;
    uint32_t active_mask = 0xFFFFFFFFu;
};

// Field insert into a little-endian word array (bit 0 = words[0] bit 0).
inline void put_bits(uint32_t* words, int lsb, int width, uint64_t value) {
    for (int i = 0; i < width; i++) {
        const int bit = lsb + i;
        const uint32_t mask = 1u << (bit % 32);
        if ((value >> i) & 1u) {
            words[bit / 32] |= mask;
        } else {
            words[bit / 32] &= ~mask;
        }
    }
}

inline uint64_t get_bits(const uint32_t* words, int lsb, int width) {
    uint64_t value = 0;
    for (int i = 0; i < width; i++) {
        const int bit = lsb + i;
        if ((words[bit / 32] >> (bit % 32)) & 1u) {
            value |= (uint64_t{1} << i);
        }
    }
    return value;
}

// Packs a Bundle into the 4-word packed-struct image.
inline void pack_bundle(const Bundle& b, uint32_t* words) {
    for (int i = 0; i < kBundleWords; i++) words[i] = 0;
    put_bits(words, 0, 32, b.active_mask);
    put_bits(words, 32, 32, b.imm);
    put_bits(words, 64, 5, b.rs2);
    put_bits(words, 69, 5, b.rs1);
    put_bits(words, 74, 5, b.rd);
    put_bits(words, 79, 1, b.has_rd ? 1 : 0);
    put_bits(words, 80, 10, b.op);
    put_bits(words, 90, 3, static_cast<uint32_t>(b.unit));
    put_bits(words, 93, 32, b.pc);
    put_bits(words, 125, 3, b.warp);
}

inline Bundle unpack_bundle(const uint32_t* words) {
    Bundle b;
    b.active_mask = static_cast<uint32_t>(get_bits(words, 0, 32));
    b.imm = static_cast<uint32_t>(get_bits(words, 32, 32));
    b.rs2 = static_cast<uint32_t>(get_bits(words, 64, 5));
    b.rs1 = static_cast<uint32_t>(get_bits(words, 69, 5));
    b.rd = static_cast<uint32_t>(get_bits(words, 74, 5));
    b.has_rd = get_bits(words, 79, 1) != 0;
    b.op = static_cast<uint32_t>(get_bits(words, 80, 10));
    b.unit = static_cast<Unit>(get_bits(words, 90, 3));
    b.pc = static_cast<uint32_t>(get_bits(words, 93, 32));
    b.warp = static_cast<uint32_t>(get_bits(words, 125, 3));
    return b;
}

// A 1,024-bit operand/data vector as 32 lane words (lane i at word i, the
// packed [i*32 +: 32] slice).
struct LaneVec {
    uint32_t lane[kLanes] = {};
    bool operator==(const LaneVec& other) const {
        for (int i = 0; i < kLanes; i++) {
            if (lane[i] != other.lane[i]) return false;
        }
        return true;
    }
};

// Copy to/from a Verilator VlWide port (32 x 32-bit words).
template <typename WidePort>
inline void set_wide(WidePort& port, const LaneVec& v) {
    for (int i = 0; i < kLanes; i++) port[i] = v.lane[i];
}

template <typename WidePort>
inline LaneVec get_wide(const WidePort& port) {
    LaneVec v;
    for (int i = 0; i < kLanes; i++) v.lane[i] = port[i];
    return v;
}

// Simple deterministic PRNG (xorshift32) so failures reproduce.
struct Rng {
    uint32_t state;
    explicit Rng(uint32_t seed) : state(seed != 0 ? seed : 1u) {}
    uint32_t next() {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        return state;
    }
    uint32_t below(uint32_t bound) { return next() % bound; }
};

}  // namespace dispatch_tb
