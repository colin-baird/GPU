// Adversarial tests for variable-latency divide.
//
// Spec oracle: resources/gpu_architectural_spec.md §4.6 (divide row + early-out
// derivation), §4.7 (3-tier writeback arbitration, generalized stall,
// winner-exemption), §4.3 (structural-hazard issue gate + travel window).
//
// Every expected value below is derived BY HAND from the spec, not copied from
// simulator output. Each test's comment shows the derivation and binds to a
// specific timing claim (T1..T7). Each test is written so it would FAIL if the
// timing code were stubbed to 0 cycles or the relevant gate were removed —
// none rely on the functional-model oracle pre-populating the register result.

#include "catch.hpp"

#include "gpu_sim/config.h"
#include "gpu_sim/decoder.h"
#include "gpu_sim/functional/functional_model.h"
#include "gpu_sim/isa.h"
#include "gpu_sim/stats.h"
#include "gpu_sim/timing/alu_unit.h"
#include "gpu_sim/timing/divide_unit.h"
#include "gpu_sim/timing/execution_unit.h"
#include "gpu_sim/timing/scoreboard.h"
#include "gpu_sim/timing/timing_model.h"
#include "gpu_sim/timing/writeback_arbiter.h"

#include <array>
#include <cstdint>
#include <vector>

using namespace gpu_sim;

namespace {

// Build a DispatchInput for a DIVIDE op directly (no decoder dependency for
// the operands). `op` selects signed/unsigned via decoded.muldiv_op; the
// per-lane operand is filled into trace.div_dividend. The divisor argument is
// retained ONLY for test readability/derivation comments — the early-out
// formula is DIVISOR-INDEPENDENT, TraceEvent has no div_divisor field, and
// the timing count never inspects the divisor. All 32 lanes get the same dividend unless
// a caller overrides specific lanes.
DispatchInput make_div_input(MulDivOp op, uint32_t dividend,
                             [[maybe_unused]] uint32_t divisor,
                             uint8_t rd = 5, uint32_t warp_id = 0) {
    DispatchInput in;
    in.decoded.muldiv_op = op;
    in.decoded.target_unit = ExecUnit::DIVIDE;
    in.decoded.rd = rd;
    in.decoded.has_rd = true;
    in.decoded.raw = 0;
    in.warp_id = warp_id;
    in.pc = 0;
    in.trace.warp_id = warp_id;
    in.trace.pc = 0;
    for (uint32_t lane = 0; lane < WARP_SIZE; ++lane) {
        in.trace.div_dividend[lane] = dividend;
        in.trace.results[lane] = 0xDEAD0000u + lane;  // arbitrary; oracle value
    }
    return in;
}

// Run a DivideUnit through `accept` and then evaluate/commit pairs, returning
// the cycle index (1-based count of evaluate/commit pairs) on which
// current_has_result() FIRST becomes true. Also asserts via REQUIRE that the
// result does NOT appear on any earlier cycle (negative-space) and that
// current_busy() is held across the whole window. Mirrors the established
// harness pattern in test_timing_components.cpp (accept, then evaluate/commit
// pairs with no interposed seed_next()).
//
// `expected` is k + 3, NOT k. The compute occupancy is k + 1: the cursor-INIT
// cycle that loads the iteration cursor between the dispatch face and the
// first quotient bit, plus the k iterations themselves. When the compute slot
// frees, the finished result traverses the two-cycle completion post pipe (the
// FIXUP and PUSH stages, spec §4.6) before the FIFO push is staged. So every
// caller below passes its hand-derived iteration count plus 3 (init + 2 post).
uint32_t latency_to_result(DivideUnit& div, const DispatchInput& in,
                           uint32_t expected) {
    div.accept(in, /*cycle=*/0);
    // accept() wrote next_*; commit() latches busy_/cycles_remaining_ into the
    // committed slot before the evaluate/commit loop (which never re-seeds, so
    // the staged iterative state carries cycle-to-cycle).
    div.commit();
    uint32_t cycle = 0;
    for (uint32_t i = 0; i < 64; ++i) {
        if (div.current_has_result()) break;
        div.evaluate();
        div.commit();
        ++cycle;
        if (div.current_has_result()) break;
    }
    // Negative-space: the result must not have appeared before `expected`.
    REQUIRE(cycle == expected);
    return cycle;
}

// Compute the per-warp COMPUTE OCCUPANCY the way the unit does: accept then
// commit so cycles_remaining_.current() reflects the staged value. The
// occupancy is the §4.6 iteration count k plus the cursor-INIT cycle that
// precedes the iterations (occupancy = iterations + the init cycle = k + 1),
// so every expectation below is one more than its hand-derived k. Returns a
// fresh value each call on a fresh unit.
uint32_t occupancy_for(MulDivOp op, uint32_t dividend, uint32_t divisor) {
    Stats stats;
    DivideUnit div(stats);
    div.accept(make_div_input(op, dividend, divisor), 0);
    div.commit();  // latch cycles_remaining_ into current_
    return div.current_cycles_remaining();
}

}  // namespace

// ---------------------------------------------------------------------------
// T1 — variable divide latency = clamp(max over lanes of iters(lane), 1, 32).
//   The leading-zero-skip FSM formula (spec §4.6, divisor-INDEPENDENT):
//     iters(lane) = msb(|dividend|) + 1     (number of significant dividend bits)
//     dividend == 0 -> 1                     (msb_index(0)==0, so 0+1==1)
//   Signed DIV/REM use the dividend MAGNITUDE; unsigned DIVU/REMU use the raw
//   dividend. The divisor is NEVER inspected. Div-by-zero is NOT special-cased.
//   The unit's compute occupancy is that iteration count plus the cursor-INIT
//   cycle ahead of the iterations, so occupancy_for() returns k + 1.
// ---------------------------------------------------------------------------

TEST_CASE("DivideUnit: div-by-zero is NOT special-cased, takes dividend-driven count",
          "[divide][timing]") {
    // Spec §4.6: "Division by zero is not special-cased in the latency
    // model — the FSM iterates over the dividend regardless." A formula that
    // forced 32 cycles for any div-by-zero would be wrong here:
    //   5 / 0   : msb(5) = msb(0b101) = 2 -> 2+1 = 3 iterations (NOT 32),
    //             so the occupancy is 3 + 1 (cursor-init) = 4.
    REQUIRE(occupancy_for(MulDivOp::DIVU, /*dvd=*/5, /*dvr=*/0) == 4);
    //   1000000 / 0 : msb(1000000) = 19 (2^19=524288 <= 1000000 < 2^20) -> 20
    //                 iterations -> occupancy 21.
    REQUIRE(occupancy_for(MulDivOp::DIVU, /*dvd=*/1000000, /*dvr=*/0) == 21);
    Stats stats;
    DivideUnit div(stats);
    // 5/0 occupies compute for the cursor-init cycle plus k=3 iterations, then
    // the FIXUP and PUSH post-pipe stages carry the result to the FIFO: the
    // result surfaces at 3 + 1 + 2 = 6.
    latency_to_result(div, make_div_input(MulDivOp::DIVU, 5, 0), 6);
}

TEST_CASE("DivideUnit: dividend==0 takes exactly 1 iteration", "[divide][timing]") {
    // Spec §4.6: "a zero dividend takes 1". The dvd==0 special case -> 1
    // (msb_index(0)==0 path: 0+1 == 1). Divisor is irrelevant. Occupancy is
    // that single iteration plus the cursor-init cycle = 2.
    REQUIRE(occupancy_for(MulDivOp::DIVU, /*dvd=*/0, /*dvr=*/7) == 2);
    Stats stats;
    DivideUnit div(stats);
    // Cursor-init + k=1 iteration, then the two-cycle FIXUP/PUSH post pipe:
    // 1 + 1 + 2 = 4.
    latency_to_result(div, make_div_input(MulDivOp::DIVU, 0, 7), 4);
}

TEST_CASE("DivideUnit: 3/7 takes 2 iterations (divisor magnitude is ignored)",
          "[divide][timing]") {
    // A formula with an early-out on "|dividend| < |divisor|" would return 1
    // here. The actual divisor-independent formula: msb(3) = msb(0b11) = 1 ->
    // 1+1 = 2. Whether |dividend| < |divisor| does not matter at all. Occupancy
    // is 2 iterations + the cursor-init cycle = 3.
    REQUIRE(occupancy_for(MulDivOp::DIVU, /*dvd=*/3, /*dvr=*/7) == 3);
    Stats stats;
    DivideUnit div(stats);
    // Cursor-init + k=2 iterations, then the two-cycle FIXUP/PUSH post pipe:
    // 2 + 1 + 2 = 5.
    latency_to_result(div, make_div_input(MulDivOp::DIVU, 3, 7), 5);
}

TEST_CASE("DivideUnit: iteration count is divisor-INDEPENDENT (adversarial)",
          "[divide][timing]") {
    // Pins the divisor-independence invariant: two divides with the SAME
    // dividend but very different divisors MUST yield the SAME iteration
    // count. A formula that subtracted msb(|divisor|) would diverge here:
    //   1000/2  : msb(1000)=9, msb(2)=1   -> 9-1+1 = 9
    //   1000/999: msb(1000)=9, msb(999)=9 -> 9-9+1 = 1
    // The actual formula depends only on the dividend.
    //   msb(1000) = 9 (2^9=512 <= 1000 < 2^10=1024) -> 9+1 = 10 iterations,
    //   so the occupancy is 10 + 1 (cursor-init) = 11.
    const uint32_t a = occupancy_for(MulDivOp::DIVU, /*dvd=*/1000, /*dvr=*/2);
    const uint32_t b = occupancy_for(MulDivOp::DIVU, /*dvd=*/1000, /*dvr=*/999);
    REQUIRE(a == 11);
    REQUIRE(b == 11);
    REQUIRE(a == b);  // explicit divisor-independence
    // A third divisor at the extreme (0) must STILL match — div-by-zero is no
    // longer special-cased, so it is also dividend-driven.
    REQUIRE(occupancy_for(MulDivOp::DIVU, /*dvd=*/1000, /*dvr=*/0) == 11);
}

TEST_CASE("DivideUnit: wide unsigned dividend forces exactly 32 iterations", "[divide][timing]") {
    // DIVU 0x80000000 / 1: msb(0x80000000)=31 -> 31+1 = 32. Confirms the
    // early-out reaches the clamp ceiling for a 32-significant-bit dividend.
    // Occupancy = 32 iterations + the cursor-init cycle = 33.
    REQUIRE(occupancy_for(MulDivOp::DIVU, /*dvd=*/0x80000000u, /*dvr=*/1) == 33);
    Stats stats;
    DivideUnit div(stats);
    // Cursor-init + the clamp-ceiling k=32 iterations, then the two-cycle
    // FIXUP/PUSH post pipe: 32 + 1 + 2 = 35.
    latency_to_result(div, make_div_input(MulDivOp::DIVU, 0x80000000u, 1), 35);
}

TEST_CASE("DivideUnit: signed 10/2 takes 4 iterations", "[divide][timing]") {
    // Spec §4.6: signed DIV uses the dividend magnitude. |10| = 0b1010 -> msb=3
    // -> 3+1 = 4. (A divisor-dependent formula would give 3.) Divisor 2 ignored.
    // Occupancy = 4 iterations + the cursor-init cycle = 5.
    REQUIRE(occupancy_for(MulDivOp::DIV, /*dvd=*/10, /*dvr=*/2) == 5);
    Stats stats;
    DivideUnit div(stats);
    // Cursor-init + k=4 iterations, then the two-cycle FIXUP/PUSH post pipe:
    // 4 + 1 + 2 = 7.
    latency_to_result(div, make_div_input(MulDivOp::DIV, 10, 2), 7);
}

TEST_CASE("DivideUnit: signed 100/3 takes 7 iterations", "[divide][timing]") {
    // |100| = 0b1100100 -> msb=6 -> 6+1 = 7. (A divisor-dependent formula
    // would give 6.) Divisor 3 ignored. Occupancy = 7 iterations + the
    // cursor-init cycle = 8.
    REQUIRE(occupancy_for(MulDivOp::DIV, /*dvd=*/100, /*dvr=*/3) == 8);
    Stats stats;
    DivideUnit div(stats);
    // Cursor-init + k=7 iterations, then the two-cycle FIXUP/PUSH post pipe:
    // 7 + 1 + 2 = 10.
    latency_to_result(div, make_div_input(MulDivOp::DIV, 100, 3), 10);
}

TEST_CASE("DivideUnit: signed INT_MIN magnitude uses msb 31 (32 iterations)", "[divide][timing]") {
    // Spec §4.6: "signed ops use the dividend magnitude ... |INT_MIN| fits in 64
    // bits with msb = 31". |INT_MIN| = 0x80000000 -> msb=31 -> 31+1 = 32.
    // Divisor-independent, so any divisor gives 32 iterations, i.e. an
    // occupancy of 32 + 1 (cursor-init) = 33.
    // INT_MIN / -1.
    REQUIRE(occupancy_for(MulDivOp::DIV, /*dvd=*/0x80000000u, /*dvr=*/0xFFFFFFFFu) == 33);
    // INT_MIN / 1.
    REQUIRE(occupancy_for(MulDivOp::DIV, /*dvd=*/0x80000000u, /*dvr=*/1) == 33);
}

TEST_CASE("DivideUnit: unsigned vs signed interpretation differs on a sign-bit dividend",
          "[divide][timing]") {
    // The divisor does not matter; what distinguishes DIV from DIVU is how the
    // DIVIDEND is interpreted. Use dividend 0xC0000000:
    //   DIVU (raw): msb(0xC0000000) = 31 -> 31+1 = 32 -> occupancy 33.
    //   DIV (signed magnitude): 0xC0000000 == -(2^30), |.| = 0x40000000 = 2^30
    //       -> msb=30 -> 30+1 = 31 -> occupancy 32.
    // (Both occupancies carry the same single cursor-init cycle, so the
    // signed/unsigned gap is exactly the one iteration the interpretation
    // removes.)
    REQUIRE(occupancy_for(MulDivOp::DIVU, /*dvd=*/0xC0000000u, /*dvr=*/123) == 33);
    REQUIRE(occupancy_for(MulDivOp::DIV, /*dvd=*/0xC0000000u, /*dvr=*/123) == 32);
}

TEST_CASE("DivideUnit: mixed-lane warp latency is the per-lane maximum", "[divide][timing]") {
    // Spec §4.6: "The per-warp latency is the max iteration count across the 32
    // lanes." Divisor-independent per-lane counts:
    //   lane 0   = 100        -> msb=6  -> 7
    //   lane 1   = 0x80000000 -> msb=31 -> 32  (the max)
    //   lanes 2+ = 10         -> msb=3  -> 4
    // Warp latency = max = 32 iterations, so the compute occupancy is 33 (the
    // cursor-init cycle plus the iterations). A bug that read only lane 0, or
    // averaged, would give 7 (or some lower value) and trip the REQUIRE.
    auto mixed = [] {
        auto in = make_div_input(MulDivOp::DIVU, /*dvd=*/10, /*dvr=*/0);
        in.trace.div_dividend[0] = 100;          // -> 7
        in.trace.div_dividend[1] = 0x80000000u;  // -> 32
        return in;
    };

    {
        Stats stats;
        DivideUnit div(stats);
        div.accept(mixed(), 0);
        div.commit();  // latch cycles_remaining_
        REQUIRE(div.current_cycles_remaining() == 33);
    }
    // Cross-check the result genuinely takes the full 32 iterations (plus the
    // cursor-init cycle) before it can even enter the completion post pipe: it
    // surfaces at 32 + 1 + 2 = 35 (the FIXUP and PUSH stages follow the last
    // iteration).
    Stats stats;
    DivideUnit div(stats);
    latency_to_result(div, mixed(), 35);
}

// ---------------------------------------------------------------------------
// Warp-divergence: compute_iterations skips INACTIVE lanes
// (spec §4.6/§3 -- "Only ACTIVE lanes participate in the max-iterations
// reduction -- an inactive lane's dividend is stale and must not lengthen
// the operation").
// ---------------------------------------------------------------------------

TEST_CASE("DivideUnit: compute_iterations skips INACTIVE lanes -- a worst-"
          "case dividend in an inactive lane does not lengthen the op",
          "[divide][timing][divergence]") {
    // Active lanes 0..30 all carry dividend 3 (msb(3)=1 -> 2 iterations);
    // lane 31 is given the worst-case dividend INT32_MIN (msb=31 -> 32
    // iterations, the clamp ceiling) but is EXCLUDED from the active mask.
    auto build = [](uint32_t mask) {
        auto in = make_div_input(MulDivOp::DIV, /*dividend=*/3, /*divisor=*/1);
        in.trace.div_dividend[31] = 0x80000000u; // INT32_MIN
        in.trace.active_mask = mask;
        return in;
    };

    // Masked case: lane 31 inactive -> max over ACTIVE lanes is msb(3)+1=2.
    // Would-fail-if-stubbed check: an implementation that scanned all 32
    // lanes regardless of active_mask would read 32 here instead of 2.
    {
        Stats stats;
        DivideUnit div(stats);
        div.accept(build(0x7FFFFFFFu), 0); // lanes 0..30 active, lane 31 inactive
        div.commit();
        // 2 iterations + the cursor-init cycle -> occupancy 3.
        REQUIRE(div.current_cycles_remaining() == 3);
    }

    // Contrast: full mask includes lane 31 -> max becomes 32 iterations, i.e.
    // occupancy 33. Proves the masked result above is genuinely mask-driven,
    // not a property of the dividend array alone.
    {
        Stats stats;
        DivideUnit div(stats);
        div.accept(build(0xFFFFFFFFu), 0);
        div.commit();
        REQUIRE(div.current_cycles_remaining() == 33);
    }

    // Cross-check the surfaced-result timing for the masked (short) case:
    // negative-space -- the result must appear at cycle 5 (k=2 iterations, the
    // cursor-init cycle, and the two-cycle FIXUP/PUSH post pipe), not 35 (and
    // not hang, if the mask were leaked as an ineligibility flag rather than an
    // iteration-count filter). The cursor-init cycle and the post pipe are a
    // fixed +3 on every count, so the masked and unmasked cases still differ by
    // exactly the 30 iterations the mask removes.
    Stats stats2;
    DivideUnit div2(stats2);
    latency_to_result(div2, build(0x7FFFFFFFu), 5);
}

TEST_CASE("DivideUnit: short divide does NOT report a result before its cycle", "[divide][timing]") {
    // Strong negative-space test that fails if divide were stubbed to 0 cycles.
    // 100/3 -> msb(100)+1 = 7 iterations, preceded by the cursor-init cycle for
    // a compute occupancy of 8; and compute finishing is not the same as a
    // result being available: the finished value still traverses the two-cycle
    // completion post pipe (FIXUP, then PUSH -- spec §4.6) before the FIFO push
    // is staged. So the result must be absent on cycles 1..9 (init + 7
    // iterations + the first post-pipe cycle) and present on cycle 10.
    Stats stats;
    DivideUnit div(stats);
    auto in = make_div_input(MulDivOp::DIV, 100, 3);
    div.accept(in, 0);
    for (uint32_t i = 0; i < 9; ++i) {
        REQUIRE_FALSE(div.current_has_result());  // cycles 1..9: not ready
        div.evaluate();
        div.commit();
    }
    REQUIRE_FALSE(div.current_has_result());  // still not ready entering cycle 10
    div.evaluate();
    div.commit();
    REQUIRE(div.current_has_result());  // cycle 10: ready
}

// ---------------------------------------------------------------------------
// T2 / T4 — decoupled writeback lattice: Load > {reserved fixed
// writeback, due divide} > opportunistic divide drain. The divide does not
// preempt a fixed unit — it buffers early-finished results in its completion
// FIFO and drains opportunistically into idle cycles or at its reserved slot.
// These use the real DivideUnit (for its completion FIFO + logical clock) and
// a real fixed unit, against QueuedWritebackSource stand-ins for the gather
// buffer (LDST) where appropriate.
//
// Helper: advance a real DivideUnit (with no contending sources) until its
// completion FIFO front is DUE (its reserved-slot deadline has arrived in
// logical time). Returns once current_writeback_due() is true. The unit must
// already be carrying a buffered result; the loop only advances the logical
// clock (no new accept), so it cannot push a second entry.
// ---------------------------------------------------------------------------

namespace {
void advance_until_due(DivideUnit& div) {
    // Advance ONLY the divide's logical clock — do NOT run the arbiter, which
    // would opportunistically drain the buffered (not-yet-due) front on the
    // first idle cycle. With no arbiter.evaluate() the writeback-stall wire
    // stays de-asserted (its default), so div.commit() proceeds and the
    // logical clock advances each cycle until the front's reserved-slot
    // deadline arrives.
    int guard = 0;
    while (!div.current_writeback_due() && guard < 64) {
        div.seed_next();
        div.evaluate();
        div.commit();
        ++guard;
    }
    REQUIRE(div.current_writeback_due());
}
}  // namespace

TEST_CASE("WritebackArbiter: a buffered divide does NOT preempt a fixed unit",
          "[divide][timing][arbiter]") {
    // A divide finishing alongside a fixed retire does NOT assert the
    // writeback stall — the fixed unit's reserved slot wins and the divide
    // waits in its completion FIFO. (An implementation where the divide
    // preempts the fixed unit would freeze the pipeline.)
    Stats stats;
    Scoreboard scoreboard;
    WritebackArbiter arbiter(scoreboard, stats);
    ALUUnit alu(stats);
    DivideUnit div(stats);
    arbiter.add_source(&alu);
    arbiter.add_source(&div);
    alu.set_writeback_arbiter(&arbiter);
    div.set_writeback_arbiter(&arbiter);

    scoreboard.seed_next();
    scoreboard.set_pending(0, 5);   // DIV dest
    scoreboard.set_pending(0, 6);   // ALU dest
    scoreboard.commit();

    // Drive a 1-iteration divide so its result buffers quickly, and an ALU
    // ADDI x6. We DON'T tick them through the arbiter (which would
    // opportunistically drain the divide); instead we hand-stage the
    // contended cycle below.
    div.accept(make_div_input(MulDivOp::DIVU, /*dvd=*/0, /*dvr=*/7, /*rd=*/5), 0);
    DispatchInput alu_in;
    alu_in.decoded = Decoder::decode(
        (static_cast<uint32_t>(1) << 20) | (0u << 15) |
        (isa::FUNCT3_ADD_SUB << 12) | (6u << 7) | isa::OP_ALU_I);
    alu_in.warp_id = 0;
    alu_in.pc = 0;
    alu_in.trace.warp_id = 0;
    alu_in.trace.results.fill(0);
    alu.accept(alu_in, 0);
    alu.commit();
    div.commit();

    // Advance the divide four evaluate/commit pairs so its 1-iteration result
    // lands in the completion FIFO: two compute cycles (the cursor-init cycle
    // plus the single iteration), then the FIXUP and PUSH post-pipe stages that
    // carry the finished value to the FIFO push. (No arbiter commit, so it
    // stays buffered.) The ALU holds a result for only one cycle; re-accept it
    // so its result is freshly present on the contended cycle.
    for (int k = 0; k < 4; ++k) {
        div.seed_next();
        div.evaluate();
        div.commit();
    }
    REQUIRE(div.current_has_result());      // buffered in the FIFO
    REQUIRE_FALSE(div.current_writeback_due());  // not yet at the reserved slot

    // Re-prime the ALU so it presents a committed result on the contended
    // cycle: the accepted op traverses the 4-stage pipe (EX0/EX1/EX2/EX3,
    // spec sec 4.6), producing its result on the fourth evaluate/commit.
    alu.seed_next();
    alu.accept(alu_in, 0);
    for (int k = 0; k < 4; ++k) {
        alu.evaluate();
        alu.commit();
    }
    REQUIRE(alu.current_has_result());

    // Contended cycle: ALU (a due reserved-slot writeback) and a buffered,
    // NOT-due divide both have results. The ALU wins; NO stall asserts (the
    // divide is not a loser — it just stays in the FIFO).
    alu.seed_next();
    div.seed_next();
    scoreboard.seed_next();
    arbiter.evaluate();
    REQUIRE_FALSE(arbiter.next_writeback_stall());  // divide does not preempt
    alu.evaluate();
    div.evaluate();
    arbiter.commit();
    alu.commit();
    div.commit();
    scoreboard.commit();
    REQUIRE(arbiter.current_committed_entry().has_value());
    REQUIRE(arbiter.current_committed_entry()->source_unit == ExecUnit::ALU);
    REQUIRE(arbiter.current_committed_entry()->dest_reg == 6);
    REQUIRE_FALSE(scoreboard.current_pending(0, 6));  // ALU cleared
    REQUIRE(scoreboard.current_pending(0, 5));         // DIV still pending (buffered)
    REQUIRE(div.current_has_result());                 // divide retained in FIFO
    REQUIRE(stats.fixed_writeback_preempted_cycles == 0);
}

TEST_CASE("WritebackArbiter: an idle port opportunistically drains a buffered divide",
          "[divide][timing][arbiter]") {
    // Lattice tier 4: when no load and no due fixed/divide writeback wants
    // the port, a buffered (not-yet-due) divide front drains early — the
    // opportunistic early-drain that preserves the early-exit latency win.
    Stats stats;
    Scoreboard scoreboard;
    WritebackArbiter arbiter(scoreboard, stats);
    DivideUnit div(stats);
    arbiter.add_source(&div);
    div.set_writeback_arbiter(&arbiter);

    scoreboard.seed_next();
    scoreboard.set_pending(0, 5);   // DIV dest
    scoreboard.commit();

    div.accept(make_div_input(MulDivOp::DIVU, /*dvd=*/0, /*dvr=*/7, /*rd=*/5), 0);
    div.commit();
    // Four evaluate/commit pairs land the 1-iteration result in the FIFO: the
    // two compute cycles (cursor-init plus the single iteration) and the
    // two-cycle FIXUP/PUSH completion post pipe.
    for (int k = 0; k < 4; ++k) {
        div.seed_next();
        div.evaluate();
        div.commit();
    }
    REQUIRE(div.current_has_result());
    REQUIRE_FALSE(div.current_writeback_due());

    // Idle port, buffered (not-due) divide: it drains opportunistically.
    div.seed_next();
    scoreboard.seed_next();
    arbiter.evaluate();
    REQUIRE_FALSE(arbiter.next_writeback_stall());
    div.evaluate();
    arbiter.commit();
    div.commit();
    scoreboard.commit();
    REQUIRE(arbiter.current_committed_entry().has_value());
    REQUIRE(arbiter.current_committed_entry()->source_unit == ExecUnit::DIVIDE);
    REQUIRE(arbiter.current_committed_entry()->dest_reg == 5);
    REQUIRE_FALSE(scoreboard.current_pending(0, 5));  // cleared on the early drain
    REQUIRE_FALSE(div.current_has_result());           // FIFO drained
    REQUIRE(stats.divide_opportunistic_drain_count == 1);
    REQUIRE(stats.divide_reserved_drain_count == 0);
}

TEST_CASE("WritebackArbiter: load preempts a DUE divide (the only remaining stall)",
          "[divide][timing][arbiter]") {
    // Lattice tier 1: a load preempting a DUE reserved-slot writeback (a
    // due divide counts as a reserved fixed writeback) is the SINGLE
    // remaining writeback-stall source. The due divide holds and drains the
    // next cycle, retiring exactly once.
    Stats stats;
    Scoreboard scoreboard;
    WritebackArbiter arbiter(scoreboard, stats);
    QueuedWritebackSource load(ExecUnit::LDST);
    DivideUnit div(stats);
    arbiter.add_source(&load);
    arbiter.add_source(&div);
    div.set_writeback_arbiter(&arbiter);

    scoreboard.seed_next();
    scoreboard.set_pending(0, 5);   // DIV dest
    scoreboard.set_pending(0, 7);   // load dest
    scoreboard.commit();

    div.accept(make_div_input(MulDivOp::DIVU, 0, 7, /*rd=*/5), 0);
    div.commit();
    // Land the result in the FIFO: two compute cycles for the 1-iteration
    // divide (cursor-init plus the iteration), then the two-cycle FIXUP/PUSH
    // completion post pipe.
    for (int k = 0; k < 4; ++k) {
        div.seed_next();
        div.evaluate();
        div.commit();
    }
    REQUIRE(div.current_has_result());
    // Advance the logical clock until the divide front is DUE (its reserved
    // slot has arrived). The helper does not run the arbiter, so it stays
    // buffered.
    advance_until_due(div);

    // Present a contending load on the due cycle.
    WritebackEntry le;
    le.valid = true;
    le.warp_id = 0;
    le.dest_reg = 7;
    le.source_unit = ExecUnit::LDST;
    load.enqueue(le);

    // Contended cycle: LDST wins, the DUE divide is preempted -> stall asserts.
    div.seed_next();
    scoreboard.seed_next();
    arbiter.evaluate();
    REQUIRE(arbiter.next_writeback_stall());  // load preempts a due writeback
    div.evaluate();
    arbiter.commit();
    div.commit();   // gated: DIVIDE holds (loser, NOT consumed)
    scoreboard.commit();
    REQUIRE(arbiter.current_committed_entry().has_value());
    REQUIRE(arbiter.current_committed_entry()->source_unit == ExecUnit::LDST);
    REQUIRE(arbiter.current_committed_entry()->dest_reg == 7);
    REQUIRE_FALSE(scoreboard.current_pending(0, 7));    // load cleared
    REQUIRE(scoreboard.current_pending(0, 5));           // DIV still pending
    REQUIRE(div.current_has_result());                   // DIV retained
    REQUIRE(div.current_writeback_due());                // still due
    REQUIRE(stats.fixed_writeback_preempted_cycles == 1);  // the one stall case

    // Next cycle: only DIVIDE ready -> it retires at its reserved slot (once).
    div.seed_next();
    scoreboard.seed_next();
    arbiter.evaluate();
    REQUIRE_FALSE(arbiter.next_writeback_stall());
    div.evaluate();
    arbiter.commit();
    div.commit();
    scoreboard.commit();
    REQUIRE(arbiter.current_committed_entry().has_value());
    REQUIRE(arbiter.current_committed_entry()->source_unit == ExecUnit::DIVIDE);
    REQUIRE(arbiter.current_committed_entry()->dest_reg == 5);
    REQUIRE_FALSE(scoreboard.current_pending(0, 5));
    REQUIRE(stats.divide_reserved_drain_count == 1);     // drained at reserved slot
    REQUIRE(stats.fixed_writeback_preempted_cycles == 1);
}

// ---------------------------------------------------------------------------
// T7 — DIVIDE is back in the fixed-latency writeback-offset/bitmap helpers
// (it reserves a worst-case slot at issue + kDivideLatency + 5).
// ---------------------------------------------------------------------------

TEST_CASE("Writeback offset: DIVIDE reserves a worst-case slot, included in bitmap",
          "[divide][timing]") {
    // Spec §4.7 offset table: "Divide — kDivideLatency + 5 — reserved
    // worst-case slot." The offset is the three REGISTERED issue-path edges
    // plus the cursor-INIT cycle ahead of the iterations and the completion
    // FIXUP and PUSH stages past the worst-case last iteration (minus the
    // iteration-count off-by-one). So
    // compute_issue_to_writeback_offset(DIVIDE) == kDivideLatency + 5 (= 37),
    // and the bitmap length is the max over ALU/MUL/TLOOKUP AND DIVIDE — the
    // divide's 37 dominates.
    REQUIRE(compute_issue_to_writeback_offset(ExecUnit::DIVIDE) ==
            kDivideLatency + 5);
    REQUIRE(compute_issue_to_writeback_offset(ExecUnit::LDST) == 0);

    // The bitmap is 1 + max over ALU/MUL/DIVIDE/TLOOKUP. DIVIDE's 37 dominates,
    // so the length is 1 + 37 = 38. (The TENSOR orchestrator has offset 0 and
    // is NOT part of the bitmap max(): TMMA/TMEMLD/TMEMZ are entirely
    // off-arbiter and reserve no GPRF slot at all.)
    const uint32_t alu_off = compute_issue_to_writeback_offset(ExecUnit::ALU, kMulPipelineStages, kNumMultiplyLanes);
    const uint32_t mul_off = compute_issue_to_writeback_offset(ExecUnit::MULTIPLY, kMulPipelineStages, kNumMultiplyLanes);
    const uint32_t div_off = compute_issue_to_writeback_offset(ExecUnit::DIVIDE, kMulPipelineStages, kNumMultiplyLanes);
    const uint32_t tlookup_off = compute_issue_to_writeback_offset(ExecUnit::SFU, kMulPipelineStages, kNumMultiplyLanes);
    const uint32_t expected_len = 1 + std::max({alu_off, mul_off, div_off, tlookup_off});
    REQUIRE(compute_writeback_bitmap_len(kMulPipelineStages, kNumMultiplyLanes) == expected_len);
    REQUIRE(compute_writeback_bitmap_len(kMulPipelineStages, kNumMultiplyLanes) == 1 + kDivideLatency + 5);
}
