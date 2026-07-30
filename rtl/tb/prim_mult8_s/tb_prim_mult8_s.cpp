// Exhaustive behavioral check of the prim_mult8_s wrapper: all 65536 signed
// 8x8 products against the C++ integer multiply (wrapper artifact 1 vs its
// documented artifact-4 semantics).
#include "catch.hpp"

#include "Vprim_mult8_s.h"
#include "verilated.h"

#include <cstdint>

TEST_CASE("PrimMult8s: exhaustive signed 8x8 product sweep", "[rtl][prim]") {
    Vprim_mult8_s dut;
    int mismatches = 0;
    int16_t first_a = 0;
    int16_t first_b = 0;
    for (int a = -128; a <= 127; a++) {
        for (int b = -128; b <= 127; b++) {
            dut.a = static_cast<uint8_t>(a);
            dut.b = static_cast<uint8_t>(b);
            dut.eval();
            const int16_t expect = static_cast<int16_t>(a * b);
            const int16_t got = static_cast<int16_t>(dut.p);
            if (got != expect && mismatches++ == 0) {
                first_a = static_cast<int16_t>(a);
                first_b = static_cast<int16_t>(b);
            }
        }
    }
    INFO("first mismatch at a=" << first_a << " b=" << first_b);
    REQUIRE(mismatches == 0);
}
