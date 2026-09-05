// tb_ctrl_pipe — directed coverage for rtl/common/ctrl_pipe.sv, the
// DEPTH-rank register chain with a synchronous reset on every rank, built
// here at WIDTH = 16, DEPTH = 3.
//
// WHAT IT CHECKS (each a claim of the module header):
//   - q reproduces d after exactly DEPTH cycles, for a pulse, a level and a
//     changing word, so ordering among everything carried is preserved;
//   - q is zero while rst_n is low and for DEPTH cycles after it rises, even
//     when d is non-zero throughout (every rank clears, not just the last);
//   - a reset asserted mid-stream drops the in-flight contents.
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
        for (int i = 0; i < 2; i++) tick();
    }
    void tick() {
        dut.eval();
        q_trace.push_back(dut.q);
        dut.clk = 1; dut.eval();
        dut.clk = 0; dut.eval();
    }
};

}  // namespace

TEST_CASE("ctrl_pipe: q reproduces d after exactly DEPTH cycles, shape preserved",
          "[rtl][ctrl_pipe]") {
    Bench b;
    b.dut.rst_n = 1;
    for (int i = 0; i < kDepth + 1; i++) b.tick();  // release settles
    b.q_trace.clear();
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

TEST_CASE("ctrl_pipe: every rank reads zero in reset and for DEPTH cycles after release",
          "[rtl][ctrl_pipe]") {
    Bench b;
    b.dut.d = 0xFFFFu;
    for (int i = 0; i < 4; i++) { b.tick(); CHECK(b.dut.q == 0u); }
    b.dut.rst_n = 1;
    b.q_trace.clear();
    for (int i = 0; i < kDepth + 3; i++) b.tick();
    for (int i = 0; i < kDepth; i++) CHECK(b.q_trace[static_cast<size_t>(i)] == 0u);
    CHECK(b.q_trace[static_cast<size_t>(kDepth)] == 0xFFFFu);
    CHECK(b.q_trace[static_cast<size_t>(kDepth) + 1] == 0xFFFFu);
}

TEST_CASE("ctrl_pipe: a reset mid-stream drops the in-flight contents",
          "[rtl][ctrl_pipe]") {
    Bench b;
    b.dut.rst_n = 1;
    for (int i = 0; i < kDepth + 1; i++) b.tick();
    b.dut.d = 0x1234u; b.tick();
    b.dut.d = 0x5678u; b.tick();
    b.dut.d = 0;
    b.dut.rst_n = 0; b.tick();
    b.dut.rst_n = 1;
    b.q_trace.clear();
    for (int i = 0; i < kDepth + 2; i++) b.tick();
    for (uint32_t v : b.q_trace) CHECK(v == 0u);
}
