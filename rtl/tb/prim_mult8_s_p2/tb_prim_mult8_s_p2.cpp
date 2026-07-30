// Exhaustive behavioral check of the prim_mult8_s_p2 wrapper: all 65536
// signed 8x8 products through the 2-stage pipeline against the C++ integer
// multiply (wrapper artifact 1 vs its documented artifact-4 semantics:
// p(t) = a(t-2) * b(t-2) over en-high cycles), plus en-gating freeze checks.
#include "catch.hpp"

#include "Vprim_mult8_s_p2.h"
#include "verilated.h"

#include <cstdint>

namespace {

void tick(Vprim_mult8_s_p2& dut) {
    dut.clk = 0;
    dut.eval();
    dut.clk = 1;
    dut.eval();
}

}  // namespace

TEST_CASE("PrimMult8sP2: exhaustive pipelined product sweep",
          "[rtl][prim]") {
    Vprim_mult8_s_p2 dut;
    dut.en = 1;
    // A pair applied in iteration k is sampled into the operand registers at
    // that iteration's posedge and reaches p one posedge later — so after
    // iteration k's tick, p shows iteration k-1's product.
    int16_t prev_expect = 0;
    bool have_prev = false;
    int mismatches = 0;
    int16_t first_expect = 0;
    for (int a = -128; a <= 127; a++) {
        for (int b = -128; b <= 127; b++) {
            dut.a = static_cast<uint8_t>(a);
            dut.b = static_cast<uint8_t>(b);
            tick(dut);
            if (have_prev) {
                const int16_t got = static_cast<int16_t>(dut.p);
                if (got != prev_expect && mismatches++ == 0) {
                    first_expect = prev_expect;
                }
            }
            prev_expect = static_cast<int16_t>(a * b);
            have_prev = true;
        }
    }
    INFO("first mismatch at expected product " << first_expect);
    REQUIRE(mismatches == 0);
}

TEST_CASE("PrimMult8sP2: en gates both stages together", "[rtl][prim]") {
    Vprim_mult8_s_p2 dut;
    dut.en = 1;
    // Fill the pipe: p two en-cycles from now is 7 * -3.
    dut.a = static_cast<uint8_t>(7);
    dut.b = static_cast<uint8_t>(-3);
    tick(dut);
    dut.a = static_cast<uint8_t>(5);
    dut.b = static_cast<uint8_t>(11);
    tick(dut);
    REQUIRE(static_cast<int16_t>(dut.p) == static_cast<int16_t>(7 * -3));

    // Freeze: output and internal stages must hold across en-low cycles
    // even while inputs change.
    dut.en = 0;
    dut.a = static_cast<uint8_t>(99);
    dut.b = static_cast<uint8_t>(99);
    for (int i = 0; i < 5; i++) {
        tick(dut);
        REQUIRE(static_cast<int16_t>(dut.p) == static_cast<int16_t>(7 * -3));
    }

    // Resume: the frozen stage-1 pair (5, 11) emerges after one en cycle;
    // the 99*99 pair (captured on the resume cycle) one cycle later.
    dut.en = 1;
    tick(dut);
    REQUIRE(static_cast<int16_t>(dut.p) == static_cast<int16_t>(5 * 11));
    tick(dut);
    REQUIRE(static_cast<int16_t>(dut.p) ==
            static_cast<int16_t>(static_cast<int8_t>(99) *
                                 static_cast<int8_t>(99)));
}
