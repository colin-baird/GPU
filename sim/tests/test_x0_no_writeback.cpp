// Adversarial tests for the x0-destination writeback suppression in the
// fixed-latency and divide execution units.
//
// Spec oracle: resources/gpu_architectural_spec.md §4.7 ("Per-unit writeback
// buffer" / x0 suppression) and §8 ("Register x0 is hardwired to zero ...
// writes are silently discarded").
//
// RISC-V x0 is hardwired to zero: a write to it is a nop. The warp scheduler
// already reserves a writeback-bitmap slot only when `has_rd && rd != 0`
// (warp_scheduler.cpp), and the ALU already suppresses its result buffer for an
// x0 destination (alu_unit.cpp). These tests pin the matching behavior for the
// MULTIPLY, TLOOKUP, and DIVIDE units: an op targeting x0 must NOT present a
// result to the writeback arbiter, because the arbiter's single-due-writeback
// invariant assumes every presented result holds a reserved bitmap slot — and
// x0 ops hold none. Each test guards against an unconditional
// `valid = true` / unconditional completion-slot load and is paired with a
// non-x0 positive control proving the harness does surface a real result.

#include "catch.hpp"

#include "gpu_sim/stats.h"
#include "gpu_sim/timing/divide_unit.h"
#include "gpu_sim/timing/execution_unit.h"
#include "gpu_sim/timing/multiply_unit.h"
#include "gpu_sim/timing/operand_collector.h"
#include "gpu_sim/timing/sfu_unit.h"
#include "gpu_sim/types.h"

#include <cstdint>

using namespace gpu_sim;

namespace {

// Build a DispatchInput for a fixed/divide unit directly (no decoder
// dependency), mirroring make_div_input in test_variable_latency_divide.cpp.
// `rd == 0` is the x0 (nop-write) case under test; div_dividend is seeded so a
// DIVIDE resolves in exactly one compute iteration.
DispatchInput make_unit_input(ExecUnit unit, uint8_t rd,
                              MulDivOp mop = MulDivOp::MUL) {
    DispatchInput in;
    in.decoded.target_unit = unit;
    in.decoded.has_rd = true;
    in.decoded.rd = rd;
    in.decoded.muldiv_op = mop;
    in.decoded.raw = 0;
    in.warp_id = 0;
    in.pc = 0;
    in.trace.warp_id = 0;
    in.trace.pc = 0;
    in.trace.results.fill(0xABCDu);
    for (uint32_t lane = 0; lane < WARP_SIZE; ++lane) {
        in.trace.div_dividend[lane] = 1u;  // -> 1 iteration per lane-group
    }
    return in;
}

}  // namespace

TEST_CASE("MultiplyUnit: a MUL to x0 presents no writeback result",
          "[timing][x0]") {
    Stats stats;

    // Negative: MUL x0 — after the 1-stage pipeline drains, no result presents.
    {
        // Warp-wide lanes (32): zero lane-drain tail so the 1-stage pipeline
        // drains on the exact cycles annotated below.
        MultiplyUnit mul(1, stats, /*num_lanes=*/32);
        mul.accept(make_unit_input(ExecUnit::MULTIPLY, /*rd=*/0), 0);
        mul.evaluate();  // head drains into the result buffer (valid suppressed)
        mul.commit();
        REQUIRE_FALSE(mul.current_has_result());
        // The pipeline still drains cleanly — the op occupied a stage, it just
        // produced no writeback.
        mul.evaluate();
        mul.commit();
        REQUIRE_FALSE(mul.current_has_result());
        REQUIRE_FALSE(mul.current_busy());
    }

    // Positive control: an identical MUL to a real register DOES present.
    {
        MultiplyUnit mul(1, stats, /*num_lanes=*/32);
        mul.accept(make_unit_input(ExecUnit::MULTIPLY, /*rd=*/5), 0);
        mul.evaluate();
        mul.commit();
        REQUIRE(mul.current_has_result());
        REQUIRE(mul.consume_result().dest_reg == 5);
    }
}

TEST_CASE("SfuUnit: a TLOOKUP to x0 presents no writeback result",
          "[timing][x0]") {
    Stats stats;

    // Negative: TLOOKUP x0 — no result across the whole latency, nor after it.
    {
        SfuUnit tlookup(stats);
        tlookup.accept(make_unit_input(ExecUnit::SFU, /*rd=*/0), 0);
        tlookup.commit();
        REQUIRE(tlookup.busy());
        for (uint32_t i = 0; i < compute_sfu_occupancy(kNumSfuLanes); ++i) {
            REQUIRE_FALSE(tlookup.current_has_result());
            tlookup.evaluate();
            tlookup.commit();
        }
        REQUIRE_FALSE(tlookup.current_has_result());
        REQUIRE_FALSE(tlookup.busy());  // countdown still completed
    }

    // Positive control: TLOOKUP to a real register DOES present after latency.
    {
        SfuUnit tlookup(stats);
        tlookup.accept(make_unit_input(ExecUnit::SFU, /*rd=*/5), 0);
        tlookup.commit();
        for (uint32_t i = 0; i < compute_sfu_occupancy(kNumSfuLanes); ++i) {
            tlookup.evaluate();
            tlookup.commit();
        }
        REQUIRE(tlookup.current_has_result());
        REQUIRE(tlookup.consume_result().dest_reg == 5);
    }
}

TEST_CASE("DivideUnit: a DIV to x0 loads no completion-slot writeback",
          "[timing][x0]") {
    Stats stats;

    // Negative: DIV x0 — the compute slot is occupied and frees, but nothing
    // is ever loaded into the completion slot, so the unit never presents a
    // result and never asserts a reserved-slot due drain — even past the
    // worst-case reserved deadline at issue + (kDivideWorstCompute + 2). The
    // full-occupancy busy wire must also clear once compute drains (an x0
    // divide buffers nothing, so nothing holds the unit).
    {
        DivideUnit div(stats);
        div.accept(make_unit_input(ExecUnit::DIVIDE, /*rd=*/0, MulDivOp::DIV), 0);
        div.commit();  // latch busy_/cycles_remaining_
        REQUIRE(div.current_busy());  // the op was genuinely accepted
        for (uint32_t i = 0; i < kDivideWorstCompute + 8; ++i) {
            REQUIRE_FALSE(div.current_has_result());
            REQUIRE_FALSE(div.current_writeback_due());
            div.evaluate();
            div.commit();
        }
        REQUIRE_FALSE(div.current_has_result());
        REQUIRE_FALSE(div.current_busy());  // compute slot freed
    }

    // Positive control: DIV to a real register DOES buffer a result.
    {
        DivideUnit div(stats);
        div.accept(make_unit_input(ExecUnit::DIVIDE, /*rd=*/5, MulDivOp::DIV), 0);
        div.commit();
        bool saw_result = false;
        for (uint32_t i = 0; i < kDivideWorstCompute + 8; ++i) {
            if (div.current_has_result()) {
                saw_result = true;
                break;
            }
            div.evaluate();
            div.commit();
        }
        REQUIRE(saw_result);
        REQUIRE(div.consume_result().dest_reg == 5);
    }
}
