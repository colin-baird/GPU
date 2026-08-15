// Behavioral check of the prim_mult18x2_s_p2 wrapper: randomized + corner
// signed sum-of-two-products through the 2-stage pipeline against a 64-bit
// C++ integer reference (wrapper artifact 1 vs its documented artifact-4
// semantics: p(t) = a0(t-2)*b0(t-2) + a1(t-2)*b1(t-2) over en-high cycles),
// plus en-gating freeze checks. The 4 x 18-bit operand space is not
// exhaustible; the corner set is the full cross product of the sign and
// magnitude boundaries over all four operand positions — including both
// products simultaneously at their most negative operands, the pair that
// needs the full 37-bit result width — and the random sweep is
// seeded-deterministic.
#include "catch.hpp"

#include "Vprim_mult18x2_s_p2.h"
#include "verilated.h"

#include <cstdint>
#include <cstdlib>
#include <vector>

namespace {

constexpr uint32_t kOpMask = (uint32_t{1} << 18) - 1;
constexpr uint64_t kPMask = (uint64_t{1} << 37) - 1;

void tick(Vprim_mult18x2_s_p2& dut) {
    dut.clk = 0;
    dut.eval();
    dut.clk = 1;
    dut.eval();
}

// Sign-extend an 18-bit operand image to int64.
int64_t sext18(uint32_t v) {
    v &= kOpMask;
    if ((v & (uint32_t{1} << 17)) != 0) {
        return static_cast<int64_t>(v) - (int64_t{1} << 18);
    }
    return static_cast<int64_t>(v);
}

struct Vec {
    uint32_t a0;
    uint32_t b0;
    uint32_t a1;
    uint32_t b1;
};

// The artifact-4 result: exact a0*b0 + a1*b1, as its 37-bit image.
uint64_t ref_sum(const Vec& v) {
    const int64_t s = sext18(v.a0) * sext18(v.b0) + sext18(v.a1) * sext18(v.b1);
    return static_cast<uint64_t>(s) & kPMask;
}

void apply(Vprim_mult18x2_s_p2& dut, const Vec& v) {
    dut.a0 = v.a0 & kOpMask;
    dut.b0 = v.b0 & kOpMask;
    dut.a1 = v.a1 & kOpMask;
    dut.b1 = v.b1 & kOpMask;
}

uint64_t read_p(const Vprim_mult18x2_s_p2& dut) {
    return static_cast<uint64_t>(dut.p) & kPMask;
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
                          : 0x18A2'D5EEull;
}

}  // namespace

TEST_CASE("PrimMult18x2sP2: corner + random pipelined sum-of-two sweep",
          "[rtl][prim]") {
    Vprim_mult18x2_s_p2 dut;
    dut.en = 1;

    // Every sign/magnitude boundary of an 18-bit signed operand: zero, +/-1,
    // the positive extreme 2^17-1, the negative extreme -2^17 (whose square
    // is the largest product either half can make), and the halfway
    // magnitude that exercises bit 16.
    const std::vector<uint32_t> corners = {
        0x00000u,  // 0
        0x00001u,  // 1
        0x3FFFFu,  // -1
        0x1FFFFu,  // 2^17 - 1
        0x20000u,  // -2^17
        0x10000u,  // 2^16
    };

    std::vector<Vec> vec;
    // Full cross product over all four operand positions: both products
    // independently at every boundary, including the simultaneously
    // max-negative pair (p = 2^35, the case that needs bit 36).
    for (uint32_t a0 : corners) {
        for (uint32_t b0 : corners) {
            for (uint32_t a1 : corners) {
                for (uint32_t b1 : corners) {
                    vec.push_back(Vec{a0, b0, a1, b1});
                }
            }
        }
    }
    Rng rng(tb_seed());
    for (int i = 0; i < 4000; i++) {
        vec.push_back(Vec{static_cast<uint32_t>(rng.next()) & kOpMask,
                          static_cast<uint32_t>(rng.next()) & kOpMask,
                          static_cast<uint32_t>(rng.next()) & kOpMask,
                          static_cast<uint32_t>(rng.next()) & kOpMask});
    }

    // New operands every cycle — the streaming case. A vector applied in
    // iteration k is sampled into the operand registers at that iteration's
    // posedge and reaches p one posedge later, so after iteration k's tick,
    // p shows iteration k-1's result.
    uint64_t prev_expect = 0;
    bool have_prev = false;
    int mismatches = 0;
    size_t first_bad = 0;
    for (size_t i = 0; i < vec.size(); i++) {
        apply(dut, vec[i]);
        tick(dut);
        if (have_prev && read_p(dut) != prev_expect && mismatches++ == 0) {
            first_bad = i - 1;
        }
        prev_expect = ref_sum(vec[i]);
        have_prev = true;
    }
    INFO("first mismatch at vector index " << first_bad);
    REQUIRE(mismatches == 0);
}

TEST_CASE("PrimMult18x2sP2: both products at the negative extreme",
          "[rtl][prim]") {
    Vprim_mult18x2_s_p2 dut;
    dut.en = 1;
    // (-2^17)*(-2^17) twice = 2^35: the largest magnitude the output can
    // carry, and the reason the result is 37 bits rather than 36.
    const Vec extreme = {0x20000u, 0x20000u, 0x20000u, 0x20000u};
    apply(dut, extreme);
    tick(dut);
    tick(dut);
    REQUIRE(read_p(dut) == (uint64_t{1} << 35));
    REQUIRE(ref_sum(extreme) == (uint64_t{1} << 35));

    // The mixed-sign extreme: one product at +2^34 and the other one step
    // short of -2^34 must combine exactly, not saturate.
    const Vec cancel = {0x20000u, 0x20000u, 0x20000u, 0x1FFFFu};
    apply(dut, cancel);
    tick(dut);
    tick(dut);
    REQUIRE(read_p(dut) == ref_sum(cancel));
}

TEST_CASE("PrimMult18x2sP2: en gates both banks together", "[rtl][prim]") {
    Vprim_mult18x2_s_p2 dut;
    dut.en = 1;
    const Vec v_a = {7u, 0x3FFFDu, 5u, 3u};        //  7*-3 +  5*3 = -6
    const Vec v_b = {11u, 11u, 0x3FFFFu, 4u};      // 11*11 + -1*4 = 117
    const Vec v_c = {0x1FFFFu, 2u, 6u, 0x3FFF6u};  // (2^17-1)*2 + 6*-10
    const Vec v_d = {99u, 99u, 99u, 99u};

    // Fill the pipe: two en cycles after v_a is applied, p is v_a's result.
    apply(dut, v_a);
    tick(dut);
    apply(dut, v_b);
    tick(dut);
    REQUIRE(read_p(dut) == ref_sum(v_a));

    // Freeze: the output bank and the operand bank must hold across en-low
    // cycles even while the inputs change.
    dut.en = 0;
    apply(dut, v_c);
    for (int i = 0; i < 5; i++) {
        tick(dut);
        REQUIRE(read_p(dut) == ref_sum(v_a));
    }

    // Resume: the frozen operand set (v_b) emerges after one en cycle —
    // latency counts en-high cycles, so the five frozen ticks cost nothing —
    // and v_c, captured on the resume cycle, one cycle after that.
    dut.en = 1;
    tick(dut);
    REQUIRE(read_p(dut) == ref_sum(v_b));
    tick(dut);
    REQUIRE(read_p(dut) == ref_sum(v_c));

    // A single-cycle deassertion mid-stream: exactly one en-high cycle of
    // progress per tick, and the operands presented during the freeze are
    // taken on the resume edge rather than lost.
    const Vec v_e = {0x2ABCDu, 0x13579u, 0x3FF01u, 0x00123u};
    const Vec v_f = {0x01234u, 0x02468u, 0x03ABCu, 0x00FFFu};
    apply(dut, v_e);
    tick(dut);                                   // v_e enters the operand bank
    dut.en = 0;
    apply(dut, v_f);
    tick(dut);
    REQUIRE(read_p(dut) == ref_sum(v_c));        // nothing advanced
    dut.en = 1;
    tick(dut);                                   // v_e reaches the output bank
    REQUIRE(read_p(dut) == ref_sum(v_e));
    tick(dut);
    REQUIRE(read_p(dut) == ref_sum(v_f));        // v_f was taken, not dropped
}
