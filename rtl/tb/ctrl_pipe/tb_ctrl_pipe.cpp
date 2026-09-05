// tb_ctrl_pipe — directed coverage for rtl/common/ctrl_pipe.sv, the
// DEPTH-rank register chain whose reset rides an in-band ladder, built here
// at WIDTH = 16, DEPTH = 3.
//
// WHAT IT CHECKS (each a claim of the module header):
//   - after a reset held for DEPTH + 1 cycles, q reproduces d after exactly
//     DEPTH cycles for a pulse, a level and a changing word, so ordering
//     among everything carried is preserved;
//   - q is zero throughout such a reset and for DEPTH + 1 cycles after it
//     rises even when d is non-zero throughout (every rank clears, and the
//     first sample delivered is the one presented the cycle AFTER release);
//   - the reset is in-band: a reset asserted for one cycle at T blanks
//     exactly the sample presented at T + 1, delivering d(T) and d(T + 2)
//     around it -- what "rank k resets from rst_n delayed k cycles" means
//     at the output.
#include "catch.hpp"
#include "Vctrl_pipe.h"
#include "verilated.h"

#include <cstdint>
#include <vector>

namespace {

constexpr int kDepth = 3;

struct Bench {
    Vctrl_pipe dut;
    std::vector<uint32_t> q_trace;
    Bench() {
        dut.clk = 0;
        dut.rst_n = 0;
        dut.d = 0;
        dut.eval();
        // The power-up window: DEPTH + 1 cycles of reset before anything is
        // defined (the ladder is reset-less).
        for (int i = 0; i < kDepth + 1; i++) tick();
    }
    void tick() {
        dut.eval();
        q_trace.push_back(dut.q);
        dut.clk = 1; dut.eval();
        dut.clk = 0; dut.eval();
    }
    void release_and_settle() {
        dut.rst_n = 1;
        for (int i = 0; i < kDepth + 2; i++) tick();
        q_trace.clear();
    }
};

}  // namespace

TEST_CASE("ctrl_pipe: q reproduces d after exactly DEPTH cycles, shape preserved",
          "[rtl][ctrl_pipe]") {
    Bench b;
    b.release_and_settle();
    const std::vector<uint32_t> stream = {0x0001u, 0x0000u, 0xBEEFu, 0xBEEFu, 0x8000u, 0x0000u, 0x0000u};
    for (uint32_t v : stream) { b.dut.d = v; b.tick(); }
    b.dut.d = 0;
    for (int i = 0; i < kDepth + 2; i++) b.tick();
    // q at tick k (sampled before the edge) equals d presented at tick k - DEPTH.
    for (size_t k = 0; k < stream.size(); k++) {
        CHECK(b.q_trace[k + kDepth] == stream[k]);
    }
    for (size_t k = 0; k < static_cast<size_t>(kDepth); k++) CHECK(b.q_trace[k] == 0u);
}

TEST_CASE("ctrl_pipe: zero throughout a held reset and for DEPTH + 1 cycles after release",
          "[rtl][ctrl_pipe]") {
    Bench b;
    b.dut.d = 0xFFFFu;
    for (int i = 0; i < 4; i++) { b.tick(); CHECK(b.dut.q == 0u); }
    b.dut.rst_n = 1;
    b.q_trace.clear();
    for (int i = 0; i < kDepth + 4; i++) b.tick();
    // Rank 1 is still held for the release cycle itself (its ladder element
    // lags rst_n by one), so the first delivered sample is d(R + 1), which
    // reaches q at R + 1 + DEPTH.
    for (int i = 0; i <= kDepth; i++) CHECK(b.q_trace[static_cast<size_t>(i)] == 0u);
    CHECK(b.q_trace[static_cast<size_t>(kDepth) + 1] == 0xFFFFu);
    CHECK(b.q_trace[static_cast<size_t>(kDepth) + 2] == 0xFFFFu);
}

TEST_CASE("ctrl_pipe: a one-cycle reset blanks exactly the sample presented the cycle after it fell",
          "[rtl][ctrl_pipe]") {
    Bench b;
    b.release_and_settle();
    // Samples s0..s5 presented at ticks 0..5; rst_n low during tick 2 only.
    const std::vector<uint32_t> stream = {0x1111u, 0x2222u, 0x3333u, 0x4444u, 0x5555u, 0x6666u};
    for (size_t k = 0; k < stream.size(); k++) {
        b.dut.d = stream[k];
        b.dut.rst_n = (k == 2) ? 0 : 1;
        b.tick();
    }
    b.dut.d = 0;
    b.dut.rst_n = 1;
    for (int i = 0; i < kDepth + 2; i++) b.tick();
    // q(k + DEPTH) = d(k) if rst_n was high during k - 1: only k = 3 is blanked.
    for (size_t k = 0; k < stream.size(); k++) {
        const uint32_t expect = (k == 3) ? 0u : stream[k];
        CHECK(b.q_trace[k + kDepth] == expect);
    }
}
