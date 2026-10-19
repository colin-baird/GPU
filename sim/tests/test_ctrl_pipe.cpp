// The control-plane register chain (spec §6.8's control-plane link; the
// simulator's mirror of rtl/common/ctrl_pipe.sv):
//   * a word stepped in at cycle c is the chain's output exactly DEPTH
//     cycles later and on no other cycle — a pulse stays one cycle wide;
//   * every bit is delayed alike, so the order among the planes one chain
//     carries is preserved;
//   * the chain powers up and resets to zero ("nothing yet" to every
//     consumer), and a reset blanks whatever was travelling;
//   * the multi-SM machine's pipes are LINK_STAGES + 1 ranks each way
//     (`soc_top`'s far capture rank plus LINK_STAGES free ranks), which the
//     launch cycle observes: an SM's first tick is machine cycle
//     LINK_STAGES + 2.

#include "catch.hpp"
#include "gpu_sim/config.h"
#include "gpu_sim/functional/functional_model.h"
#include "gpu_sim/functional/memory.h"
#include "gpu_sim/isa.h"
#include "gpu_sim/stats.h"
#include "gpu_sim/timing/ctrl_pipe.h"
#include "gpu_sim/timing/mem_port_link.h"
#include "gpu_sim/timing/multi_sm_machine.h"
#include "gpu_sim/timing/timing_model.h"
#include "multi_sm_fixture.h"
#include "rv32_encode.h"

#include <cstdint>
#include <memory>
#include <stdexcept>
#include <vector>

using namespace gpu_sim;

TEST_CASE("Ctrl pipe: a word reaches the output exactly DEPTH cycles later", "[ctrl_pipe][timing]") {
    for (uint32_t depth : {1u, 2u, 3u, 5u}) {
        CAPTURE(depth);
        CtrlPipe pipe(depth);
        // Cycle 0: the pulse goes in. current_out() is read at the top of
        // each cycle, before that cycle's step.
        std::vector<uint32_t> seen;
        for (uint32_t c = 0; c < depth + 4; ++c) {
            seen.push_back(pipe.current_out());
            pipe.step(c == 0 ? 0x5u : 0u);
        }
        for (uint32_t c = 0; c < seen.size(); ++c) {
            CAPTURE(c);
            CHECK(seen[c] == (c == depth ? 0x5u : 0u));
        }
    }
}

TEST_CASE("Ctrl pipe: every plane is delayed alike, preserving order across the word",
          "[ctrl_pipe][ordering]") {
    // A launch-then-grant sequence on two planes and a level on a third: the
    // output reproduces the input sequence shifted by DEPTH, plane for plane.
    CtrlPipe pipe(3);
    const std::vector<uint32_t> in = {0x1, 0x0, 0x2, 0x6, 0x4, 0x4, 0x0, 0x3, 0x0, 0x0, 0x0, 0x0};
    std::vector<uint32_t> out;
    for (uint32_t w : in) {
        out.push_back(pipe.current_out());
        pipe.step(w);
    }
    for (size_t c = 0; c < in.size(); ++c) {
        CAPTURE(c);
        CHECK(out[c] == (c >= 3 ? in[c - 3] : 0u));
    }
}

TEST_CASE("Ctrl pipe: the chain starts and resets at zero", "[ctrl_pipe][reset]") {
    CtrlPipe pipe(3);
    CHECK(pipe.current_out() == 0u);
    pipe.step(0xFFu);
    pipe.step(0xEEu);
    pipe.reset();
    // Nothing that was travelling survives the reset, and a word stepped in
    // after it travels the full depth.
    std::vector<uint32_t> seen;
    for (uint32_t c = 0; c < 5; ++c) {
        seen.push_back(pipe.current_out());
        pipe.step(c == 0 ? 0x9u : 0u);
    }
    CHECK(seen == std::vector<uint32_t>{0, 0, 0, 0x9u, 0});
    CHECK_THROWS_AS(CtrlPipe(0), std::invalid_argument);
}

namespace {

} // namespace

TEST_CASE("Ctrl pipe: the machine's inbound pipe puts an SM's first tick at LINK_STAGES + 2",
          "[ctrl_pipe][multi_sm][launch][timing]") {
    // The launch leaves the control plane in machine cycle 1 and crosses the
    // far capture rank plus LINK_STAGES free ranks, so it stands at every
    // SM's pin — and the SM runs its first cycle — in LINK_STAGES + 2. An SM
    // that ticked from cycle 1 (no pipe) or one rank late would be caught on
    // the exact cycle.
    for (uint32_t stages : {1u, 2u, 3u}) {
        CAPTURE(stages);
        MultiSmFixture fx(2, {ADDI(5, 0, 1), GBARRIER(), ECALL()},
                          [stages](SimConfig& c, uint32_t) {
                              c.soc_link_stages = stages;
                              c.soc_link_fifo_depth = 16;
                              c.soc_link_stop_at = 8;
                          });
        MultiSmMachine& machine = *fx.machine;
        const auto& sms = fx.sms;
        for (uint64_t c = 1; c <= stages + 2; ++c) {
            REQUIRE(machine.tick());
            CAPTURE(c);
            for (const auto& sm : sms) {
                CHECK(sm->timing->cycle_count() == (c == stages + 2 ? 1u : 0u));
            }
        }
        const MultiSmMachine::Status st = machine.run(20000);
        CHECK(st == MultiSmMachine::Status::Finished);
        for (const auto& sm : sms) CHECK(sm->stats.gbarrier_releases == 1u);
    }
}
