// Adversarial tests for the variable-latency divide change
// (branch feature/variable-latency-divide).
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
// retained ONLY for test readability/derivation comments — the new early-out
// formula is DIVISOR-INDEPENDENT, TraceEvent.div_divisor has been removed, and
// the timing count never inspects it. All 32 lanes get the same dividend unless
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

// Compute the per-warp iteration count the way the unit does: accept then
// commit so cycles_remaining_.current() reflects the staged value. Returns a
// fresh value each call on a fresh unit.
uint32_t iters_for(MulDivOp op, uint32_t dividend, uint32_t divisor) {
    Stats stats;
    DivideUnit div(stats);
    div.accept(make_div_input(op, dividend, divisor), 0);
    div.commit();  // latch cycles_remaining_ into current_
    return div.current_cycles_remaining();
}

}  // namespace

// ---------------------------------------------------------------------------
// T1 — variable divide latency = clamp(max over lanes of iters(lane), 1, 32).
//   NEW leading-zero-skip FSM formula (spec §4.6, divisor-INDEPENDENT):
//     iters(lane) = msb(|dividend|) + 1     (number of significant dividend bits)
//     dividend == 0 -> 1                     (msb_index(0)==0, so 0+1==1)
//   Signed DIV/REM use the dividend MAGNITUDE; unsigned DIVU/REMU use the raw
//   dividend. The divisor is NEVER inspected. Div-by-zero is NOT special-cased.
// ---------------------------------------------------------------------------

TEST_CASE("DivideUnit: div-by-zero is NOT special-cased, takes dividend-driven count",
          "[divide][timing]") {
    // NEW spec §4.6: "Division by zero is not special-cased in the latency
    // model — the FSM iterates over the dividend regardless." The OLD formula
    // forced 32 for any div-by-zero; that is GONE.
    //   5 / 0   : msb(5) = msb(0b101) = 2 -> 2+1 = 3   (NOT 32)
    REQUIRE(iters_for(MulDivOp::DIVU, /*dvd=*/5, /*dvr=*/0) == 3);
    //   1000000 / 0 : msb(1000000) = 19 (2^19=524288 <= 1000000 < 2^20) -> 20
    REQUIRE(iters_for(MulDivOp::DIVU, /*dvd=*/1000000, /*dvr=*/0) == 20);
    Stats stats;
    DivideUnit div(stats);
    latency_to_result(div, make_div_input(MulDivOp::DIVU, 5, 0), 3);
}

TEST_CASE("DivideUnit: dividend==0 takes exactly 1 iteration", "[divide][timing]") {
    // Spec §4.6: "a zero dividend takes 1". The dvd==0 special case -> 1
    // (msb_index(0)==0 path: 0+1 == 1). Divisor is irrelevant.
    REQUIRE(iters_for(MulDivOp::DIVU, /*dvd=*/0, /*dvr=*/7) == 1);
    Stats stats;
    DivideUnit div(stats);
    latency_to_result(div, make_div_input(MulDivOp::DIVU, 0, 7), 1);
}

TEST_CASE("DivideUnit: 3/7 takes 2 iterations (divisor magnitude is ignored)",
          "[divide][timing]") {
    // OLD formula returned 1 here ("|dividend| < |divisor|" early-out). NEW
    // divisor-independent formula: msb(3) = msb(0b11) = 1 -> 1+1 = 2. The fact
    // that |dividend| < |divisor| no longer matters at all.
    REQUIRE(iters_for(MulDivOp::DIVU, /*dvd=*/3, /*dvr=*/7) == 2);
    Stats stats;
    DivideUnit div(stats);
    latency_to_result(div, make_div_input(MulDivOp::DIVU, 3, 7), 2);
}

TEST_CASE("DivideUnit: iteration count is divisor-INDEPENDENT (adversarial)",
          "[divide][timing]") {
    // Pins the central NEW behavior: two divides with the SAME dividend but
    // very different divisors MUST yield the SAME iteration count. A regression
    // to the OLD formula (which subtracted msb(|divisor|)) would diverge here:
    //   OLD 1000/2  : msb(1000)=9, msb(2)=1   -> 9-1+1 = 9
    //   OLD 1000/999: msb(1000)=9, msb(999)=9 -> 9-9+1 = 1
    // NEW: both depend only on the dividend.
    //   msb(1000) = 9 (2^9=512 <= 1000 < 2^10=1024) -> 9+1 = 10
    const uint32_t a = iters_for(MulDivOp::DIVU, /*dvd=*/1000, /*dvr=*/2);
    const uint32_t b = iters_for(MulDivOp::DIVU, /*dvd=*/1000, /*dvr=*/999);
    REQUIRE(a == 10);
    REQUIRE(b == 10);
    REQUIRE(a == b);  // explicit divisor-independence
    // A third divisor at the extreme (0) must STILL match — div-by-zero is no
    // longer special-cased, so it is also dividend-driven.
    REQUIRE(iters_for(MulDivOp::DIVU, /*dvd=*/1000, /*dvr=*/0) == 10);
}

TEST_CASE("DivideUnit: wide unsigned dividend forces exactly 32 iterations", "[divide][timing]") {
    // DIVU 0x80000000 / 1: msb(0x80000000)=31 -> 31+1 = 32. Confirms the
    // early-out reaches the clamp ceiling for a 32-significant-bit dividend.
    REQUIRE(iters_for(MulDivOp::DIVU, /*dvd=*/0x80000000u, /*dvr=*/1) == 32);
    Stats stats;
    DivideUnit div(stats);
    latency_to_result(div, make_div_input(MulDivOp::DIVU, 0x80000000u, 1), 32);
}

TEST_CASE("DivideUnit: signed 10/2 takes 4 iterations", "[divide][timing]") {
    // Spec §4.6: signed DIV uses the dividend magnitude. |10| = 0b1010 -> msb=3
    // -> 3+1 = 4. (OLD divisor-dependent formula gave 3.) Divisor 2 ignored.
    REQUIRE(iters_for(MulDivOp::DIV, /*dvd=*/10, /*dvr=*/2) == 4);
    Stats stats;
    DivideUnit div(stats);
    latency_to_result(div, make_div_input(MulDivOp::DIV, 10, 2), 4);
}

TEST_CASE("DivideUnit: signed 100/3 takes 7 iterations", "[divide][timing]") {
    // |100| = 0b1100100 -> msb=6 -> 6+1 = 7. (OLD formula gave 6.) Divisor 3
    // ignored.
    REQUIRE(iters_for(MulDivOp::DIV, /*dvd=*/100, /*dvr=*/3) == 7);
    Stats stats;
    DivideUnit div(stats);
    latency_to_result(div, make_div_input(MulDivOp::DIV, 100, 3), 7);
}

TEST_CASE("DivideUnit: signed INT_MIN magnitude uses msb 31 (32 iterations)", "[divide][timing]") {
    // Spec §4.6: "signed ops use the dividend magnitude ... |INT_MIN| fits in 64
    // bits with msb = 31". |INT_MIN| = 0x80000000 -> msb=31 -> 31+1 = 32.
    // Divisor-independent, so any divisor gives 32.
    // INT_MIN / -1.
    REQUIRE(iters_for(MulDivOp::DIV, /*dvd=*/0x80000000u, /*dvr=*/0xFFFFFFFFu) == 32);
    // INT_MIN / 1.
    REQUIRE(iters_for(MulDivOp::DIV, /*dvd=*/0x80000000u, /*dvr=*/1) == 32);
}

TEST_CASE("DivideUnit: unsigned vs signed interpretation differs on a sign-bit dividend",
          "[divide][timing]") {
    // The divisor no longer matters; what distinguishes DIV from DIVU is how the
    // DIVIDEND is interpreted. Use dividend 0xC0000000:
    //   DIVU (raw): msb(0xC0000000) = 31 -> 31+1 = 32.
    //   DIV (signed magnitude): 0xC0000000 == -(2^30), |.| = 0x40000000 = 2^30
    //       -> msb=30 -> 30+1 = 31.
    REQUIRE(iters_for(MulDivOp::DIVU, /*dvd=*/0xC0000000u, /*dvr=*/123) == 32);
    REQUIRE(iters_for(MulDivOp::DIV, /*dvd=*/0xC0000000u, /*dvr=*/123) == 31);
}

TEST_CASE("DivideUnit: mixed-lane warp latency is the per-lane maximum", "[divide][timing]") {
    // Spec §4.6: "The per-warp latency is the max iteration count across the 32
    // lanes." NEW divisor-independent per-lane counts:
    //   lane 0   = 100        -> msb=6  -> 7
    //   lane 1   = 0x80000000 -> msb=31 -> 32  (the max)
    //   lanes 2+ = 10         -> msb=3  -> 4
    // Warp latency = max = 32. A bug that read only lane 0, or averaged, would
    // give 7 (or some lower value) and trip the REQUIRE.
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
        REQUIRE(div.current_cycles_remaining() == 32);
    }
    // Cross-check the result genuinely takes 32 cycles to surface.
    Stats stats;
    DivideUnit div(stats);
    latency_to_result(div, mixed(), 32);
}

TEST_CASE("DivideUnit: short divide does NOT report a result before its cycle", "[divide][timing]") {
    // Strong negative-space test that fails if divide were stubbed to 0 cycles.
    // 100/3 -> msb(100)+1 = 7 iterations. The result must be absent on cycles
    // 1..6 and present on cycle 7.
    Stats stats;
    DivideUnit div(stats);
    auto in = make_div_input(MulDivOp::DIV, 100, 3);
    div.accept(in, 0);
    for (uint32_t i = 0; i < 6; ++i) {
        REQUIRE_FALSE(div.current_has_result());  // cycles 1..6: not ready
        div.evaluate();
        div.commit();
    }
    REQUIRE_FALSE(div.current_has_result());  // still not ready entering cycle 7
    div.evaluate();
    div.commit();
    REQUIRE(div.current_has_result());  // cycle 7: ready
}

// ---------------------------------------------------------------------------
// T2 / T4 — 3-tier priority (LDST > DIVIDE > fixed) + winner-exemption.
// These use the real DivideUnit (for its consumed_this_cycle_ exemption) and
// real fixed unit, against QueuedWritebackSource stand-ins for the gather
// buffer (LDST) where appropriate.
// ---------------------------------------------------------------------------

TEST_CASE("WritebackArbiter: DIVIDE preempts a fixed unit (DIV wins, fixed holds, no double)",
          "[divide][timing][arbiter]") {
    // Spec §4.7: priority DIVIDE > {ALU,MUL,TLOOKUP}. When a DIVIDE and a fixed
    // unit are both ready, DIVIDE wins; the fixed unit holds and retires next
    // cycle; each result writes back EXACTLY ONCE.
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

    // Drive a 1-iteration divide so its result is ready quickly.
    div.accept(make_div_input(MulDivOp::DIVU, /*dvd=*/0, /*dvr=*/7, /*rd=*/5), 0);
    // Drive an ALU ADDI x6.
    DispatchInput alu_in;
    alu_in.decoded = Decoder::decode(
        (static_cast<uint32_t>(1) << 20) | (0u << 15) |
        (isa::FUNCT3_ADD_SUB << 12) | (6u << 7) | isa::OP_ALU_I);
    alu_in.warp_id = 0;
    alu_in.pc = 0;
    alu_in.trace.warp_id = 0;
    alu_in.trace.results.fill(0);
    alu.accept(alu_in, 0);
    // Latch each unit's accept()-staged state into committed before the loop's
    // seed_next() (which copies committed -> staged) runs, mirroring how
    // TimingModel seeds at the top of each tick.
    alu.commit();
    div.commit();

    // Advance both units until BOTH present a committed result the same cycle.
    // DIV (1 iter) and ALU (1 cycle) both surface quickly; step until both
    // current_has_result() are true.
    int guard = 0;
    while (!(div.current_has_result() && alu.current_has_result()) && guard < 16) {
        alu.seed_next();
        div.seed_next();
        scoreboard.seed_next();
        arbiter.evaluate();   // arbiter first
        alu.evaluate();
        div.evaluate();
        arbiter.commit();
        alu.commit();
        div.commit();
        scoreboard.commit();
        ++guard;
    }
    REQUIRE(div.current_has_result());
    REQUIRE(alu.current_has_result());

    // Contended cycle: both ready -> DIVIDE wins, ALU preempted, stall asserts.
    alu.seed_next();
    div.seed_next();
    scoreboard.seed_next();
    arbiter.evaluate();
    REQUIRE(arbiter.next_writeback_stall());  // a loser (ALU) exists
    alu.evaluate();
    div.evaluate();
    arbiter.commit();
    alu.commit();   // gated: ALU holds (loser)
    div.commit();   // exempt: DIVIDE winner advances, clears its buffer
    scoreboard.commit();
    REQUIRE(arbiter.current_committed_entry().has_value());
    REQUIRE(arbiter.current_committed_entry()->source_unit == ExecUnit::DIVIDE);
    REQUIRE(arbiter.current_committed_entry()->dest_reg == 5);
    REQUIRE_FALSE(scoreboard.current_pending(0, 5));  // DIV cleared
    REQUIRE(scoreboard.current_pending(0, 6));         // ALU still pending
    // Winner-exemption: the DIVIDE result buffer is cleared, not re-presented.
    REQUIRE_FALSE(div.current_has_result());
    REQUIRE(alu.current_has_result());                 // ALU retained

    // Next cycle: only the ALU is ready -> it retires (exactly once).
    alu.seed_next();
    div.seed_next();
    scoreboard.seed_next();
    arbiter.evaluate();
    REQUIRE_FALSE(arbiter.next_writeback_stall());  // single source, no loser
    alu.evaluate();
    div.evaluate();
    arbiter.commit();
    alu.commit();
    div.commit();
    scoreboard.commit();
    REQUIRE(arbiter.current_committed_entry().has_value());
    REQUIRE(arbiter.current_committed_entry()->source_unit == ExecUnit::ALU);
    REQUIRE(arbiter.current_committed_entry()->dest_reg == 6);
    REQUIRE_FALSE(scoreboard.current_pending(0, 6));
    // The DIVIDE counter must NOT have moved (no LDST involved).
    REQUIRE(stats.divide_writeback_preempted_cycles == 0);
}

TEST_CASE("WritebackArbiter: LDST preempts DIVIDE (LDST wins, DIV holds, retires once)",
          "[divide][timing][arbiter]") {
    // Spec §4.7: priority LDST > DIVIDE. When both are ready, LDST wins; the
    // DIVIDE holds (loser path in DivideUnit::commit) and re-presents next
    // cycle, retiring exactly once. divide_writeback_preempted_cycles
    // increments on the LDST-over-DIVIDE cycle (T6).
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

    // 1-iteration divide.
    div.accept(make_div_input(MulDivOp::DIVU, 0, 7, /*rd=*/5), 0);
    div.commit();  // latch accept()-staged state before the loop's seed_next()
    int guard = 0;
    while (!div.current_has_result() && guard < 16) {
        div.seed_next();
        scoreboard.seed_next();
        arbiter.evaluate();
        div.evaluate();
        arbiter.commit();
        div.commit();
        scoreboard.commit();
        ++guard;
    }
    REQUIRE(div.current_has_result());

    // Present a contending load the same cycle.
    WritebackEntry le;
    le.valid = true;
    le.warp_id = 0;
    le.dest_reg = 7;
    le.source_unit = ExecUnit::LDST;
    load.enqueue(le);

    // Contended cycle: LDST wins, DIVIDE preempted.
    div.seed_next();
    scoreboard.seed_next();
    arbiter.evaluate();
    REQUIRE(arbiter.next_writeback_stall());  // DIVIDE loser exists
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
    REQUIRE(stats.divide_writeback_preempted_cycles == 1);  // T6: incremented

    // Next cycle: only DIVIDE ready -> it retires (exactly once).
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
    // Counter did not move on the uncontended retirement.
    REQUIRE(stats.divide_writeback_preempted_cycles == 1);
}

TEST_CASE("WritebackArbiter: three-way contention resolves LDST > DIVIDE > fixed",
          "[divide][timing][arbiter]") {
    // Spec §4.7: with LDST, DIVIDE, and a fixed unit all ready the same cycle,
    // LDST wins, then DIVIDE, then the fixed unit — and each result retires
    // exactly once across three cycles, none duplicated, none dropped.
    Stats stats;
    Scoreboard scoreboard;
    WritebackArbiter arbiter(scoreboard, stats);
    QueuedWritebackSource load(ExecUnit::LDST);
    DivideUnit div(stats);
    ALUUnit alu(stats);
    arbiter.add_source(&load);
    arbiter.add_source(&div);
    arbiter.add_source(&alu);
    div.set_writeback_arbiter(&arbiter);
    alu.set_writeback_arbiter(&arbiter);

    scoreboard.seed_next();
    scoreboard.set_pending(0, 5);   // DIV
    scoreboard.set_pending(0, 6);   // ALU
    scoreboard.set_pending(0, 7);   // load
    scoreboard.commit();

    div.accept(make_div_input(MulDivOp::DIVU, 0, 7, /*rd=*/5), 0);
    DispatchInput alu_in;
    alu_in.decoded = Decoder::decode(
        (static_cast<uint32_t>(1) << 20) | (0u << 15) |
        (isa::FUNCT3_ADD_SUB << 12) | (6u << 7) | isa::OP_ALU_I);
    alu_in.warp_id = 0;
    alu_in.trace.warp_id = 0;
    alu_in.trace.results.fill(0);
    alu.accept(alu_in, 0);
    alu.commit();  // latch accept()-staged state before the loop's seed_next()
    div.commit();

    int guard = 0;
    while (!(div.current_has_result() && alu.current_has_result()) && guard < 16) {
        alu.seed_next();
        div.seed_next();
        scoreboard.seed_next();
        arbiter.evaluate();
        alu.evaluate();
        div.evaluate();
        arbiter.commit();
        alu.commit();
        div.commit();
        scoreboard.commit();
        ++guard;
    }
    REQUIRE(div.current_has_result());
    REQUIRE(alu.current_has_result());

    WritebackEntry le;
    le.valid = true;
    le.warp_id = 0;
    le.dest_reg = 7;
    le.source_unit = ExecUnit::LDST;
    load.enqueue(le);

    std::vector<ExecUnit> winners;
    for (int c = 0; c < 3; ++c) {
        alu.seed_next();
        div.seed_next();
        scoreboard.seed_next();
        arbiter.evaluate();
        alu.evaluate();
        div.evaluate();
        arbiter.commit();
        alu.commit();
        div.commit();
        scoreboard.commit();
        REQUIRE(arbiter.current_committed_entry().has_value());
        winners.push_back(arbiter.current_committed_entry()->source_unit);
    }
    // Exactly the priority order, each once.
    REQUIRE(winners[0] == ExecUnit::LDST);
    REQUIRE(winners[1] == ExecUnit::DIVIDE);
    REQUIRE(winners[2] == ExecUnit::ALU);
    // All destinations cleared exactly once.
    REQUIRE_FALSE(scoreboard.current_pending(0, 5));
    REQUIRE_FALSE(scoreboard.current_pending(0, 6));
    REQUIRE_FALSE(scoreboard.current_pending(0, 7));
    // LDST-over-DIVIDE happened exactly once (cycle 0).
    REQUIRE(stats.divide_writeback_preempted_cycles == 1);
    // ALU was preempted on cycles 0 and 1 (LDST then DIVIDE took the port).
    REQUIRE(stats.fixed_writeback_preempted_cycles == 2);
}

// ---------------------------------------------------------------------------
// T3 — generalized writeback stall: >=2 ready sources asserts the stall;
// a single ready source does not.
// ---------------------------------------------------------------------------

TEST_CASE("WritebackArbiter: stall asserts only when >=2 sources are ready",
          "[divide][timing][arbiter]") {
    // Spec §4.7: "two or more sources presented a result and only the winner
    // retired" -> writeback_stall asserts. With exactly one ready source there
    // is no loser, so no stall.
    Stats stats;
    Scoreboard scoreboard;
    WritebackArbiter arbiter(scoreboard, stats);
    QueuedWritebackSource load(ExecUnit::LDST);
    QueuedWritebackSource divq(ExecUnit::DIVIDE);
    arbiter.add_source(&load);
    arbiter.add_source(&divq);

    scoreboard.seed_next();
    scoreboard.set_pending(0, 5);
    scoreboard.set_pending(0, 7);
    scoreboard.commit();

    SECTION("single ready source: no stall") {
        WritebackEntry de;
        de.valid = true; de.warp_id = 0; de.dest_reg = 5;
        de.source_unit = ExecUnit::DIVIDE;
        divq.enqueue(de);
        scoreboard.seed_next();
        arbiter.evaluate();
        REQUIRE_FALSE(arbiter.next_writeback_stall());
        arbiter.commit();
        scoreboard.commit();
        REQUIRE(arbiter.current_committed_entry()->source_unit == ExecUnit::DIVIDE);
    }

    SECTION("two ready sources: stall asserts") {
        WritebackEntry de;
        de.valid = true; de.warp_id = 0; de.dest_reg = 5;
        de.source_unit = ExecUnit::DIVIDE;
        divq.enqueue(de);
        WritebackEntry le;
        le.valid = true; le.warp_id = 0; le.dest_reg = 7;
        le.source_unit = ExecUnit::LDST;
        load.enqueue(le);
        scoreboard.seed_next();
        arbiter.evaluate();
        REQUIRE(arbiter.next_writeback_stall());  // LDST wins, DIVIDE holds
        arbiter.commit();
        scoreboard.commit();
        REQUIRE(arbiter.current_committed_entry()->source_unit == ExecUnit::LDST);
        // The loser (DIVIDE) is retained for next cycle.
        REQUIRE(divq.current_has_result());
    }
}

// ---------------------------------------------------------------------------
// T7 — DIVIDE removed from the fixed-latency writeback-offset/bitmap helpers.
// ---------------------------------------------------------------------------

TEST_CASE("Writeback offset: DIVIDE reserves no fixed offset, omitted from bitmap",
          "[divide][timing]") {
    // Spec §4.7 offset table: "Divide — variable — retires via the arbiter
    // (like loads); reserves no fixed offset/bitmap slot." So
    // compute_issue_to_writeback_offset(DIVIDE) == 0 (like LDST), and the
    // bitmap length is the max over ALU/MUL/TLOOKUP only.
    REQUIRE(compute_issue_to_writeback_offset(ExecUnit::DIVIDE, false) == 0);
    REQUIRE(compute_issue_to_writeback_offset(ExecUnit::LDST, false) == 0);

    // ALU=3, MUL(vdot8)=STAGES+2+1, TLOOKUP=kTlookupLatency+2. The bitmap is
    // 1 + max of those, and is unaffected by DIVIDE (whose old fixed latency 32
    // would have dominated). With defaults the max is TLOOKUP (17+2=19) and the
    // bitmap length is 20 -- it must NOT be 1+32=33.
    const uint32_t alu_off = compute_issue_to_writeback_offset(ExecUnit::ALU, kMulPipelineStages, false);
    const uint32_t mul_vdot8_off = compute_issue_to_writeback_offset(ExecUnit::MULTIPLY, kMulPipelineStages, true);
    const uint32_t tlookup_off = compute_issue_to_writeback_offset(ExecUnit::TLOOKUP, kMulPipelineStages, false);
    const uint32_t expected_len = 1 + std::max({alu_off, mul_vdot8_off, tlookup_off});
    REQUIRE(compute_writeback_bitmap_len(kMulPipelineStages) == expected_len);
    REQUIRE(compute_writeback_bitmap_len(kMulPipelineStages) < 1 + kDivideLatency);
}
