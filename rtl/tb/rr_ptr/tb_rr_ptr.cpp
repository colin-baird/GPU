// tb_rr_ptr: smoke gate for rtl/common/rr_ptr.sv against its contract as a modulo counter,
// ptr_adv == (ptr_q + 1) % N and ptr_q <= (!rst_n || clr) ? 0 : adv ? ptr_adv : ptr_q,
// at N 8 (the wrap is the sum's carry out) and N 5 (the wrap is a compare).
#include "catch.hpp"

#include "Vrr_ptr_n5.h"
#include "Vrr_ptr_n8.h"
#include "verilated.h"

#include <cstdint>
#include <random>

namespace {

template <typename Dut>
void tick(Dut& dut) {
    dut.clk = 0;
    dut.eval();
    dut.clk = 1;
    dut.eval();
}

template <typename Dut>
void run_against_model(Dut& dut, uint32_t n, uint32_t seed) {
    std::mt19937 rng(seed);
    dut.rst_n = 0;
    dut.adv = 1;
    dut.clr = 0;
    tick(dut);
    dut.rst_n = 1;
    uint32_t model = 0;
    uint32_t wraps = 0;
    for (int cycle = 0; cycle < 4000; ++cycle) {
        REQUIRE(dut.ptr_q == model);
        REQUIRE(dut.ptr_adv == (model + 1) % n);
        const bool rst = (rng() % 97) == 0;
        const bool clr = (rng() % 23) == 0;
        const bool adv = (rng() % 4) != 0;
        dut.rst_n = rst ? 0 : 1;
        dut.clr = clr ? 1 : 0;
        dut.adv = adv ? 1 : 0;
        tick(dut);
        if (rst || clr) {
            model = 0;
        } else if (adv) {
            if (model == n - 1) {
                ++wraps;
            }
            model = (model + 1) % n;
        }
    }
    REQUIRE(dut.ptr_q == model);
    CHECK(wraps > 0);
}

}  // namespace

TEST_CASE("rr_ptr: N 8 steps modulo 8 under adv, clr and reset", "[rtl][rr_ptr]") {
    Vrr_ptr_n8 dut;
    run_against_model(dut, 8, 0x5EED0008u);
}

TEST_CASE("rr_ptr: N 5 wraps from 4 to 0, never reaching 5", "[rtl][rr_ptr]") {
    Vrr_ptr_n5 dut;
    run_against_model(dut, 5, 0x5EED0005u);
}

TEST_CASE("rr_ptr: clr wins over adv", "[rtl][rr_ptr]") {
    Vrr_ptr_n5 dut;
    dut.rst_n = 0;
    dut.adv = 0;
    dut.clr = 0;
    tick(dut);
    dut.rst_n = 1;
    dut.adv = 1;
    tick(dut);
    tick(dut);
    REQUIRE(dut.ptr_q == 2u);
    dut.clr = 1;
    tick(dut);
    CHECK(dut.ptr_q == 0u);
}
