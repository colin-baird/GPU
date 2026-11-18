// tb_wrap_counter — smoke coverage for rtl/common/wrap_counter.sv at WIDTH = 4, LAST = 9
// (a wrap point below 2**WIDTH - 1), against the module header's contract: reset to zero,
// one step per en-high cycle, LAST wraps to zero, en low holds.
#include "catch.hpp"
#include "Vwrap_counter.h"
#include "verilated.h"

#include <cstdint>
#include <random>

namespace {

constexpr uint32_t kLast = 9;

void tick(Vwrap_counter& dut) {
    dut.eval();
    dut.clk = 1;
    dut.eval();
    dut.clk = 0;
    dut.eval();
}

}  // namespace

TEST_CASE("WrapCounter: reset, enable-gated step and wrap at LAST", "[rtl][common]") {
    Vwrap_counter dut;
    dut.clk = 0;
    dut.rst_n = 0;
    dut.en = 1;
    tick(dut);
    REQUIRE(dut.count_q == 0u);
    dut.rst_n = 1;

    std::mt19937 rng(7u);
    uint32_t model = 0;
    for (int c = 0; c < 2000; c++) {
        dut.en = (rng() & 1u) ? 1 : 0;
        const bool en = dut.en;
        tick(dut);
        if (en) model = (model == kLast) ? 0u : model + 1u;
        REQUIRE(dut.count_q == model);
        REQUIRE(dut.count_q <= kLast);
    }

    // A reset mid-count wins over en.
    dut.rst_n = 0;
    dut.en = 1;
    tick(dut);
    CHECK(dut.count_q == 0u);
}
