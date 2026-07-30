// Directed/random TB for the pipe_delay common module at WIDTH=8 DEPTH=4
// (set via -G at verilate time). Reference = its documented contract: q
// reproduces d after DEPTH accepted (en-high) cycles; en-low cycles freeze
// the line. DEPTH=0 passthrough is exercised in-system by tensor_array's
// skew/de-skew instances.
#include "catch.hpp"

#include "Vpipe_delay.h"
#include "verilated.h"

#include <cstdint>
#include <deque>
#include <random>

namespace {

constexpr int kDepth = 4;

void tick(Vpipe_delay& dut) {
    dut.clk = 0;
    dut.eval();
    dut.clk = 1;
    dut.eval();
}

} // namespace

TEST_CASE("PipeDelay: DEPTH-cycle enable-gated delay line", "[rtl][common]") {
    Vpipe_delay dut;
    // Warm up: the line is no-reset by contract, so flush known values
    // through before checking (parents qualify via their own valid pipes).
    std::deque<uint8_t> model; // front = newest (stage 0), back = stage DEPTH-1
    for (int i = 0; i < kDepth; i++) {
        dut.en = 1;
        dut.d = 0;
        tick(dut);
        model.push_front(0);
    }
    model.resize(kDepth);

    std::mt19937 rng(0xC0FFEE);
    for (int cycle = 0; cycle < 2000; cycle++) {
        const bool en = (rng() % 4) != 0;
        const uint8_t d = static_cast<uint8_t>(rng());
        dut.en = en ? 1 : 0;
        dut.d = d;
        tick(dut);
        if (en) {
            model.push_front(d);
            model.pop_back();
        }
        REQUIRE(static_cast<uint8_t>(dut.q) == model.back());
    }
}
