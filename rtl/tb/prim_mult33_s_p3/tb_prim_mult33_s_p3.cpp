// Behavioral check of the prim_mult33_s_p3 wrapper: randomized + corner
// signed 33x33 products through the 3-stage pipeline against a 128-bit C++
// integer multiply (wrapper artifact 1 vs its documented artifact-4
// semantics: p(t) = a(t-3) * b(t-3) over en-high cycles), plus en-gating
// freeze checks. The 33x33 space is not exhaustible; the corner set covers
// every sign/extension boundary the multiply unit's four RV32M extensions
// can produce, and the random sweep is seeded-deterministic.
#include "catch.hpp"

#include "Vprim_mult33_s_p3.h"
#include "verilated.h"

#include <cstdint>
#include <cstdlib>
#include <vector>

namespace {

constexpr uint64_t kOpMask = (uint64_t{1} << 33) - 1;

void tick(Vprim_mult33_s_p3& dut) {
    dut.clk = 0;
    dut.eval();
    dut.clk = 1;
    dut.eval();
}

// Sign-extend a 33-bit operand image to int64.
int64_t sext33(uint64_t v) {
    v &= kOpMask;
    if (v & (uint64_t{1} << 32)) {
        v |= ~kOpMask;
    }
    return static_cast<int64_t>(v);
}

// The artifact-4 product: exact two's-complement 66-bit a * b.
// Returned as the low 66 bits of the 128-bit product, unsigned image.
unsigned __int128 ref_product(uint64_t a, uint64_t b) {
    const __int128 p =
        static_cast<__int128>(sext33(a)) * static_cast<__int128>(sext33(b));
    const unsigned __int128 mask66 =
        ((static_cast<unsigned __int128>(1) << 66) - 1);
    return static_cast<unsigned __int128>(p) & mask66;
}

unsigned __int128 read_p(const Vprim_mult33_s_p3& dut) {
    unsigned __int128 p = 0;
    for (int w = 2; w >= 0; w--) {
        p = (p << 32) | dut.p[w];
    }
    const unsigned __int128 mask66 =
        ((static_cast<unsigned __int128>(1) << 66) - 1);
    return p & mask66;
}

struct Rng {
    uint64_t state;
    explicit Rng(uint64_t seed) : state(seed != 0 ? seed : 1u) {}
    uint64_t next() {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        return state;
    }
};

uint64_t tb_seed() {
    const char* env = std::getenv("RTL_TB_SEED");
    return env != nullptr ? static_cast<uint64_t>(std::atoll(env))
                          : 0x33A3'D5EEull;
}

}  // namespace

TEST_CASE("PrimMult33sP3: corner + random pipelined product sweep",
          "[rtl][prim]") {
    Vprim_mult33_s_p3 dut;
    dut.en = 1;

    // Every sign/extension boundary of the four RV32M operand extensions:
    // zero, +/-1, INT32 extremes sign-extended, UINT32_MAX zero-extended
    // (positive 33-bit), and the raw 33-bit extremes.
    const std::vector<uint64_t> corners = {
        0x0'0000'0000ull,               // 0
        0x0'0000'0001ull,               // 1
        0x1'FFFF'FFFFull,               // -1
        0x0'7FFF'FFFFull,               // INT32_MAX
        0x1'8000'0000ull,               // INT32_MIN sign-extended
        0x0'FFFF'FFFFull,               // UINT32_MAX zero-extended
        0x1'0000'0000ull,               // -2^32 (33-bit min)
        0x0'8000'0000ull,               // 2^31 zero-extended
    };

    std::vector<std::pair<uint64_t, uint64_t>> vec;
    for (uint64_t a : corners) {
        for (uint64_t b : corners) {
            vec.emplace_back(a, b);
        }
    }
    Rng rng(tb_seed());
    for (int i = 0; i < 4000; i++) {
        vec.emplace_back(rng.next() & kOpMask, rng.next() & kOpMask);
    }

    // A pair applied in iteration k is sampled into the operand registers
    // at that iteration's posedge and reaches p two posedges later — so
    // after iteration k's tick, p shows iteration k-2's product.
    unsigned __int128 hist[2] = {0, 0};  // hist[0] = k-1, hist[1] = k-2
    int mismatches = 0;
    size_t first_bad = 0;
    for (size_t i = 0; i < vec.size(); i++) {
        dut.a = vec[i].first;
        dut.b = vec[i].second;
        tick(dut);
        if (i >= 2 && read_p(dut) != hist[1] && mismatches++ == 0) {
            first_bad = i - 2;
        }
        hist[1] = hist[0];
        hist[0] = ref_product(vec[i].first, vec[i].second);
    }
    INFO("first mismatch at vector index " << first_bad);
    REQUIRE(mismatches == 0);
}

TEST_CASE("PrimMult33sP3: en gates all three stages together",
          "[rtl][prim]") {
    Vprim_mult33_s_p3 dut;
    dut.en = 1;
    // Fill the pipe: p three en-cycles from now is 7 * -3.
    dut.a = 7;
    dut.b = uint64_t{0x1'FFFF'FFFDull};  // -3
    tick(dut);
    dut.a = 5;
    dut.b = 11;
    tick(dut);
    dut.a = 13;
    dut.b = 17;
    tick(dut);
    REQUIRE(read_p(dut) == ref_product(7, 0x1'FFFF'FFFDull));

    // Freeze: output and internal stages must hold across en-low cycles
    // even while inputs change.
    dut.en = 0;
    dut.a = 99;
    dut.b = 99;
    for (int i = 0; i < 5; i++) {
        tick(dut);
        REQUIRE(read_p(dut) == ref_product(7, 0x1'FFFF'FFFDull));
    }

    // Resume: the frozen stage pairs (5,11) then (13,17) emerge on
    // consecutive en cycles; the 99*99 pair (captured on the resume cycle)
    // one cycle after those.
    dut.en = 1;
    tick(dut);
    REQUIRE(read_p(dut) == ref_product(5, 11));
    tick(dut);
    REQUIRE(read_p(dut) == ref_product(13, 17));
    tick(dut);
    REQUIRE(read_p(dut) == ref_product(99, 99));
}
