// Adversarial tests for variable-latency divide.
//
// Spec oracle: resources/gpu_architectural_spec.md §4.6 (divide row + narrow
// group-schedule derivation), §4.7 (3-tier writeback arbitration, generalized
// stall, winner-exemption), §4.3 (structural-hazard issue gate + travel
// window).
//
// Every expected value below is derived BY HAND from the spec, not copied from
// simulator output. Each test's comment shows the derivation and binds to a
// specific timing claim (T1..T7). Each test is written so it would FAIL if the
// timing code were stubbed to 0 cycles or the relevant gate were removed —
// none rely on the functional-model oracle pre-populating the register result.
//
// The narrow group schedule (§4.6): the warp's 32 lanes drain through
// kNumDivideLanes (= 4) iterative lanes in kDivideLaneGroups (= 8) sequential
// lane-groups. Each group with an active lane charges INIT + k_g + FIXUP
// cycles, k_g = clamp(max over the group's active lanes of msb(|dividend|)+1,
// 1, 32); inactive groups are skipped. The per-warp compute count is
// K = sum over active groups of (k_g + 2); a UNIFORM fully-active warp with
// per-lane count k gives K = 8 * (k + 2). Compute occupancy is K + 2 (the
// accept/face cycle and the operand SELECT cycle), and the finished result
// traverses the single-cycle PUSH completion stage into the unit's one
// completion slot.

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
#include "queued_writeback_source.h"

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

// The uniform fully-active per-warp compute count: every lane-group active at
// the same per-lane iteration count k, each paying its INIT and FIXUP cycles.
constexpr uint32_t uniform_warp_cycles(uint32_t k) {
    return kDivideLaneGroups * (k + 2);
}

// Run a DivideUnit through `accept` and then evaluate/commit pairs, returning
// the cycle index (1-based count of evaluate/commit pairs) on which
// current_has_result() FIRST becomes true. Also asserts via REQUIRE that the
// result does NOT appear on any earlier cycle (negative-space) and that
// current_busy() is held across the whole window. Mirrors the established
// harness pattern in test_timing_components.cpp (accept, then evaluate/commit
// pairs with no interposed seed_next()).
//
// `expected` is K + 3, NOT K. The compute occupancy is K + 2 (the accept/face
// cycle and the operand SELECT cycle plus the per-group INIT/iteration/FIXUP
// schedule); when the compute slot frees, the finished result traverses the
// single-cycle PUSH completion stage (spec §4.6) before the completion-slot
// load is staged. So every caller below passes its hand-derived compute
// count K plus 3 (face + select + push).
uint32_t latency_to_result(DivideUnit& div, const DispatchInput& in,
                           uint32_t expected) {
    div.accept(in, /*cycle=*/0);
    // accept() wrote next_*; commit() latches busy_/cycles_remaining_ into the
    // committed slot before the evaluate/commit loop (which never re-seeds, so
    // the staged iterative state carries cycle-to-cycle).
    div.commit();
    uint32_t cycle = 0;
    for (uint32_t i = 0; i < 320; ++i) {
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
// occupancy is the §4.6 group-schedule count K plus the accept/face and
// operand-SELECT cycles (occupancy = K + 2), so every expectation below is
// two more than its hand-derived K. Returns a fresh value each call on a
// fresh unit.
uint32_t occupancy_for(MulDivOp op, uint32_t dividend, uint32_t divisor) {
    Stats stats;
    DivideUnit div(stats);
    div.accept(make_div_input(op, dividend, divisor), 0);
    div.commit();  // latch cycles_remaining_ into current_
    return div.current_cycles_remaining();
}

}  // namespace

// ---------------------------------------------------------------------------
// T1 — variable divide compute count K = sum over ACTIVE lane-groups of
// (k_g + 2), k_g = clamp(max over the group's active lanes of iters(lane),
// 1, 32). The per-lane leading-zero-skip formula (spec §4.6,
// divisor-INDEPENDENT):
//     iters(lane) = msb(|dividend|) + 1     (number of significant dividend bits)
//     dividend == 0 -> 1                     (msb_index(0)==0, so 0+1==1)
//   Signed DIV/REM use the dividend MAGNITUDE; unsigned DIVU/REMU use the raw
//   dividend. The divisor is NEVER inspected. Div-by-zero is NOT special-cased.
//   The unit's compute occupancy is K plus the accept/face cycle, so
//   occupancy_for() returns K + 2; a uniform fully-active warp has
//   K = 8 * (k + 2).
// ---------------------------------------------------------------------------

TEST_CASE("DivideUnit: div-by-zero is NOT special-cased, takes dividend-driven count",
          "[divide][timing]") {
    // Spec §4.6: "Division by zero is not special-cased in the latency
    // model — the FSM iterates over the dividend regardless." A formula that
    // forced 32 per-group iterations for any div-by-zero would be wrong here:
    //   5 / 0   : msb(5) = msb(0b101) = 2 -> 2+1 = 3 iterations per group
    //             (NOT 32), so K = 8*(3+2) = 40 and the occupancy is 41.
    REQUIRE(occupancy_for(MulDivOp::DIVU, /*dvd=*/5, /*dvr=*/0) ==
            uniform_warp_cycles(3) + 2);
    //   1000000 / 0 : msb(1000000) = 19 (2^19=524288 <= 1000000 < 2^20) -> 20
    //                 iterations per group -> K = 8*22 = 176 -> occupancy 177.
    REQUIRE(occupancy_for(MulDivOp::DIVU, /*dvd=*/1000000, /*dvr=*/0) ==
            uniform_warp_cycles(20) + 2);
    Stats stats;
    DivideUnit div(stats);
    // 5/0 occupies compute for the face cycle plus K = 40 group-schedule
    // cycles, then the PUSH stage carries the result to the completion slot:
    // the result surfaces at 40 + 2 = 42.
    latency_to_result(div, make_div_input(MulDivOp::DIVU, 5, 0),
                      uniform_warp_cycles(3) + 3);
}

TEST_CASE("DivideUnit: dividend==0 takes exactly 1 iteration per group", "[divide][timing]") {
    // Spec §4.6: "a zero dividend takes 1". The dvd==0 special case -> 1
    // (msb_index(0)==0 path: 0+1 == 1). Divisor is irrelevant. K = 8*(1+2)
    // = 24; occupancy 25.
    REQUIRE(occupancy_for(MulDivOp::DIVU, /*dvd=*/0, /*dvr=*/7) ==
            uniform_warp_cycles(1) + 2);
    Stats stats;
    DivideUnit div(stats);
    // Face + K = 24 compute cycles, then the single-cycle PUSH stage:
    // 24 + 2 = 26.
    latency_to_result(div, make_div_input(MulDivOp::DIVU, 0, 7),
                      uniform_warp_cycles(1) + 3);
}

TEST_CASE("DivideUnit: 3/7 takes 2 iterations per group (divisor magnitude is ignored)",
          "[divide][timing]") {
    // A formula with an early-out on "|dividend| < |divisor|" would return 1
    // here. The actual divisor-independent formula: msb(3) = msb(0b11) = 1 ->
    // 1+1 = 2 per group. Whether |dividend| < |divisor| does not matter at
    // all. K = 8*(2+2) = 32; occupancy 33.
    REQUIRE(occupancy_for(MulDivOp::DIVU, /*dvd=*/3, /*dvr=*/7) ==
            uniform_warp_cycles(2) + 2);
    Stats stats;
    DivideUnit div(stats);
    // Face + K = 32 compute cycles, then the PUSH stage: 32 + 2 = 34.
    latency_to_result(div, make_div_input(MulDivOp::DIVU, 3, 7),
                      uniform_warp_cycles(2) + 3);
}

TEST_CASE("DivideUnit: iteration count is divisor-INDEPENDENT (adversarial)",
          "[divide][timing]") {
    // Pins the divisor-independence invariant: two divides with the SAME
    // dividend but very different divisors MUST yield the SAME compute
    // count. A formula that subtracted msb(|divisor|) would diverge here:
    //   1000/2  : msb(1000)=9, msb(2)=1   -> 9-1+1 = 9
    //   1000/999: msb(1000)=9, msb(999)=9 -> 9-9+1 = 1
    // The actual formula depends only on the dividend.
    //   msb(1000) = 9 (2^9=512 <= 1000 < 2^10=1024) -> 9+1 = 10 iterations
    //   per group, so K = 8*(10+2) = 96 and the occupancy is 97.
    const uint32_t a = occupancy_for(MulDivOp::DIVU, /*dvd=*/1000, /*dvr=*/2);
    const uint32_t b = occupancy_for(MulDivOp::DIVU, /*dvd=*/1000, /*dvr=*/999);
    REQUIRE(a == uniform_warp_cycles(10) + 2);
    REQUIRE(b == uniform_warp_cycles(10) + 2);
    REQUIRE(a == b);  // explicit divisor-independence
    // A third divisor at the extreme (0) must STILL match — div-by-zero is no
    // longer special-cased, so it is also dividend-driven.
    REQUIRE(occupancy_for(MulDivOp::DIVU, /*dvd=*/1000, /*dvr=*/0) ==
            uniform_warp_cycles(10) + 2);
}

TEST_CASE("DivideUnit: wide unsigned dividend forces the full worst case", "[divide][timing]") {
    // DIVU 0x80000000 / 1: msb(0x80000000)=31 -> 31+1 = 32 per group.
    // Confirms the early-out reaches the per-group clamp ceiling for a
    // 32-significant-bit dividend. K = 8*(32+2) = 272 = kDivideWorstCompute;
    // occupancy 273.
    REQUIRE(occupancy_for(MulDivOp::DIVU, /*dvd=*/0x80000000u, /*dvr=*/1) ==
            kDivideWorstCompute + 2);
    Stats stats;
    DivideUnit div(stats);
    // Face + the worst-case K = 272 compute cycles, then the PUSH stage:
    // 272 + 2 = 274.
    latency_to_result(div, make_div_input(MulDivOp::DIVU, 0x80000000u, 1),
                      kDivideWorstCompute + 3);
}

TEST_CASE("DivideUnit: signed 10/2 takes 4 iterations per group", "[divide][timing]") {
    // Spec §4.6: signed DIV uses the dividend magnitude. |10| = 0b1010 -> msb=3
    // -> 3+1 = 4 per group. (A divisor-dependent formula would give 3.)
    // Divisor 2 ignored. K = 8*(4+2) = 48; occupancy 49.
    REQUIRE(occupancy_for(MulDivOp::DIV, /*dvd=*/10, /*dvr=*/2) ==
            uniform_warp_cycles(4) + 2);
    Stats stats;
    DivideUnit div(stats);
    // Face + K = 48 compute cycles, then the PUSH stage: 48 + 2 = 50.
    latency_to_result(div, make_div_input(MulDivOp::DIV, 10, 2),
                      uniform_warp_cycles(4) + 3);
}

TEST_CASE("DivideUnit: signed 100/3 takes 7 iterations per group", "[divide][timing]") {
    // |100| = 0b1100100 -> msb=6 -> 6+1 = 7 per group. (A divisor-dependent
    // formula would give 6.) Divisor 3 ignored. K = 8*(7+2) = 72;
    // occupancy 73.
    REQUIRE(occupancy_for(MulDivOp::DIV, /*dvd=*/100, /*dvr=*/3) ==
            uniform_warp_cycles(7) + 2);
    Stats stats;
    DivideUnit div(stats);
    // Face + K = 72 compute cycles, then the PUSH stage: 72 + 2 = 74.
    latency_to_result(div, make_div_input(MulDivOp::DIV, 100, 3),
                      uniform_warp_cycles(7) + 3);
}

TEST_CASE("DivideUnit: signed INT_MIN magnitude uses msb 31 (full worst case)", "[divide][timing]") {
    // Spec §4.6: "signed ops use the dividend magnitude ... |INT_MIN| fits in 64
    // bits with msb = 31". |INT_MIN| = 0x80000000 -> msb=31 -> 32 per group.
    // Divisor-independent, so any divisor gives K = kDivideWorstCompute
    // (= 272), i.e. an occupancy of 273.
    // INT_MIN / -1.
    REQUIRE(occupancy_for(MulDivOp::DIV, /*dvd=*/0x80000000u, /*dvr=*/0xFFFFFFFFu) ==
            kDivideWorstCompute + 2);
    // INT_MIN / 1.
    REQUIRE(occupancy_for(MulDivOp::DIV, /*dvd=*/0x80000000u, /*dvr=*/1) ==
            kDivideWorstCompute + 2);
}

TEST_CASE("DivideUnit: unsigned vs signed interpretation differs on a sign-bit dividend",
          "[divide][timing]") {
    // The divisor does not matter; what distinguishes DIV from DIVU is how the
    // DIVIDEND is interpreted. Use dividend 0xC0000000:
    //   DIVU (raw): msb(0xC0000000) = 31 -> 32 per group -> K = 8*34 = 272
    //       -> occupancy 273.
    //   DIV (signed magnitude): 0xC0000000 == -(2^30), |.| = 0x40000000 = 2^30
    //       -> msb=30 -> 31 per group -> K = 8*33 = 264 -> occupancy 265.
    // (Both occupancies carry the same face cycle and per-group INIT/FIXUP
    // overhead, so the signed/unsigned gap is exactly the one iteration per
    // group the interpretation removes: 8 cycles.)
    REQUIRE(occupancy_for(MulDivOp::DIVU, /*dvd=*/0xC0000000u, /*dvr=*/123) ==
            uniform_warp_cycles(32) + 2);
    REQUIRE(occupancy_for(MulDivOp::DIV, /*dvd=*/0xC0000000u, /*dvr=*/123) ==
            uniform_warp_cycles(31) + 2);
}

TEST_CASE("DivideUnit: mixed-lane warp charges each lane-group its own maximum", "[divide][timing]") {
    // Spec §4.6: each lane-group charges k_g = max over ITS active lanes —
    // a deep dividend lengthens only its own group. Per-lane counts:
    //   lane 0   = 100        -> msb=6  -> 7
    //   lane 1   = 0x80000000 -> msb=31 -> 32  (group 0's max)
    //   lanes 2+ = 10         -> msb=3  -> 4
    // Group 0 (lanes 0..3): max(7, 32, 4, 4) = 32 -> 32+2 = 34 cycles.
    // Groups 1..7 (all lanes at 10): 4+2 = 6 cycles each -> 42.
    // K = 34 + 42 = 76; occupancy 77. A warp-wide max (the wide-datapath
    // schedule) would give 8*34 = 272 and trip the REQUIRE; a bug that read
    // only lane 0 would give 8*9 = 72.
    auto mixed = [] {
        auto in = make_div_input(MulDivOp::DIVU, /*dvd=*/10, /*dvr=*/0);
        in.trace.div_dividend[0] = 100;          // -> 7
        in.trace.div_dividend[1] = 0x80000000u;  // -> 32
        return in;
    };
    constexpr uint32_t kMixedK = (32 + 2) + 7 * (4 + 2);

    {
        Stats stats;
        DivideUnit div(stats);
        div.accept(mixed(), 0);
        div.commit();  // latch cycles_remaining_
        REQUIRE(div.current_cycles_remaining() == kMixedK + 2);
    }
    // Cross-check the result genuinely takes the full group schedule (plus
    // the face cycle) before it can even enter the PUSH completion stage: it
    // surfaces at K + 2 = 78.
    Stats stats;
    DivideUnit div(stats);
    latency_to_result(div, mixed(), kMixedK + 3);
}

// ---------------------------------------------------------------------------
// Warp-divergence: compute_cycles skips INACTIVE lanes within a group AND
// skips fully-inactive groups at zero cost (spec §4.6/§3 -- "Only ACTIVE
// lanes participate in the per-group reduction -- an inactive lane's dividend
// is stale and must not lengthen the operation; a group with no active lane
// is skipped").
// ---------------------------------------------------------------------------

TEST_CASE("DivideUnit: compute_cycles skips INACTIVE lanes -- a worst-"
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

    // Masked case: lane 31 inactive -> group 7's max over ACTIVE lanes
    // (28..30) is msb(3)+1 = 2, same as every other group. K = 8*(2+2) = 32.
    // Would-fail-if-stubbed check: an implementation that scanned all 32
    // lanes regardless of active_mask would charge group 7 at 32 and read
    // 63 here instead of 33.
    {
        Stats stats;
        DivideUnit div(stats);
        div.accept(build(0x7FFFFFFFu), 0); // lanes 0..30 active, lane 31 inactive
        div.commit();
        REQUIRE(div.current_cycles_remaining() == uniform_warp_cycles(2) + 2);
    }

    // Contrast: full mask includes lane 31 -> group 7 charges 32+2 = 34 while
    // groups 0..6 stay at 4, so K = 7*4 + 34 = 62 and the occupancy is 63.
    // Proves the masked result above is genuinely mask-driven, not a property
    // of the dividend array alone.
    {
        Stats stats;
        DivideUnit div(stats);
        div.accept(build(0xFFFFFFFFu), 0);
        div.commit();
        REQUIRE(div.current_cycles_remaining() == 7 * (2 + 2) + (32 + 2) + 2);
    }

    // Cross-check the surfaced-result timing for the masked (short) case:
    // negative-space -- the result must appear at cycle K + 2 = 34 (face +
    // the 8-group schedule + the PUSH stage), not later (and not hang, if the
    // mask were leaked as an ineligibility flag rather than a per-group
    // filter).
    Stats stats2;
    DivideUnit div2(stats2);
    latency_to_result(div2, build(0x7FFFFFFFu), uniform_warp_cycles(2) + 3);
}

TEST_CASE("DivideUnit: fully-inactive lane-groups are SKIPPED at zero cost",
          "[divide][timing][divergence]") {
    // Spec §4.6: a group with no active lane charges nothing. Only lanes
    // 0..3 (= group 0) are active, dividend 3 -> k_0 = 2, so
    // K = 2 + 2 = 4 and the occupancy is 5. A schedule that charged every
    // group regardless of the mask would read 33 here.
    auto in = make_div_input(MulDivOp::DIV, /*dividend=*/3, /*divisor=*/1);
    in.trace.active_mask = 0x0000000Fu;  // group 0 only
    {
        Stats stats;
        DivideUnit div(stats);
        div.accept(in, 0);
        div.commit();
        REQUIRE(div.current_cycles_remaining() == (2 + 2) + 2);
    }
    // A single active lane in a HIGH group costs that one group alone:
    // lane 28 active (group 7), dividend 3 -> K = 4, occupancy 5 — group
    // position does not change the cost.
    auto high = make_div_input(MulDivOp::DIV, /*dividend=*/3, /*divisor=*/1);
    high.trace.active_mask = 0x10000000u;  // lane 28 only
    {
        Stats stats;
        DivideUnit div(stats);
        div.accept(high, 0);
        div.commit();
        REQUIRE(div.current_cycles_remaining() == (2 + 2) + 2);
    }
    // Surfaced-result cross-check for the group-0-only case: K + 2 = 6.
    Stats stats2;
    DivideUnit div2(stats2);
    latency_to_result(div2, in, (2 + 2) + 3);

    // The degenerate warp: NO active lane. The schedule floor is one idle
    // group, K = 3 (occupancy 4) — a formula that summed zero groups would
    // charge 0 and free the unit before its own PUSH stage.
    auto none = make_div_input(MulDivOp::DIV, /*dividend=*/0x80000000u,
                               /*divisor=*/1);
    none.trace.active_mask = 0;
    {
        Stats stats;
        DivideUnit div(stats);
        div.accept(none, 0);
        div.commit();
        REQUIRE(div.current_cycles_remaining() == 3 + 2);
    }
    Stats stats3;
    DivideUnit div3(stats3);
    latency_to_result(div3, none, 3 + 3);
}

TEST_CASE("DivideUnit: short divide does NOT report a result before its cycle", "[divide][timing]") {
    // Strong negative-space test that fails if divide were stubbed to 0 cycles.
    // 100/3 -> msb(100)+1 = 7 iterations per group, K = 8*(7+2) = 72,
    // occupancy 73; and compute finishing is not the same as a result being
    // available: the finished value still traverses the single-cycle PUSH
    // completion stage (spec §4.6) before the completion-slot load is staged.
    // So the result must be absent on cycles 1..73 (face + the 72-cycle group
    // schedule) and present on cycle 74.
    Stats stats;
    DivideUnit div(stats);
    auto in = make_div_input(MulDivOp::DIV, 100, 3);
    div.accept(in, 0);
    constexpr uint32_t kK = kDivideLaneGroups * (7 + 2);
    for (uint32_t i = 0; i < kK + 2; ++i) {
        REQUIRE_FALSE(div.current_has_result());  // cycles 1..K+1: not ready
        div.evaluate();
        div.commit();
    }
    REQUIRE_FALSE(div.current_has_result());  // still not ready entering K+2
    div.evaluate();
    div.commit();
    REQUIRE(div.current_has_result());  // cycle K+2: ready
}

// ---------------------------------------------------------------------------
// T2 / T4 — decoupled writeback lattice: Load > {reserved fixed
// writeback, due divide} > opportunistic divide drain. The divide does not
// preempt a fixed unit — it buffers its early-finished result in its single
// completion slot and drains opportunistically into idle cycles or at its
// reserved slot. These use the real DivideUnit (for its completion slot +
// logical clock) and a real fixed unit, against QueuedWritebackSource
// stand-ins for the gather buffer (LDST) where appropriate.
//
// The short-divide workhorse below is dividend 0 (k = 1 per group):
// K = 8*(1+2) = 24, occupancy 25, result buffered after K + 2 = 26
// evaluate/commit pairs.
//
// Helper: advance a real DivideUnit (with no contending sources) until its
// buffered result is DUE (its reserved-slot deadline has arrived in logical
// time). Returns once current_writeback_due() is true. The unit must already
// be carrying a buffered result; the loop only advances the logical clock (no
// new accept), so it cannot load a second result.
// ---------------------------------------------------------------------------

namespace {
constexpr uint32_t kShortDivideK = kDivideLaneGroups * (1 + 2);

void advance_until_due(DivideUnit& div) {
    // Advance ONLY the divide's logical clock — do NOT run the arbiter, which
    // would opportunistically drain the buffered (not-yet-due) result on the
    // first idle cycle. With no arbiter.evaluate() the writeback-stall wire
    // stays de-asserted (its default), so div.commit() proceeds and the
    // logical clock advances each cycle until the reserved-slot deadline
    // arrives. The slack at load is kDivideWorstCompute - K, so the guard
    // must comfortably exceed kDivideWorstCompute.
    int guard = 0;
    while (!div.current_writeback_due() && guard < 320) {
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
    // waits in its completion slot. (An implementation where the divide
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

    // Drive a 1-iteration-per-group divide so its result buffers quickly, and
    // an ALU ADDI x6. We DON'T tick them through the arbiter (which would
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

    // Advance the divide K + 2 = 26 evaluate/commit pairs so its result lands
    // in the completion slot: the K = 24 group-schedule cycles (each group's
    // INIT + single iteration + FIXUP), then the PUSH stage that carries the
    // finished rank to the slot. (No arbiter commit, so it stays buffered.)
    // The ALU holds a result for only one cycle; re-accept it so its result
    // is freshly present on the contended cycle.
    for (uint32_t k = 0; k < kShortDivideK + 3; ++k) {
        div.seed_next();
        div.evaluate();
        div.commit();
    }
    REQUIRE(div.current_has_result());      // buffered in the completion slot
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
    // divide is not a loser — it just stays in its slot).
    alu.seed_next();
    div.seed_next();
    scoreboard.seed_next();
    REQUIRE_FALSE(arbiter.current_writeback_stalled());
    arbiter.evaluate();
    alu.evaluate();
    div.evaluate();
    arbiter.commit();
    alu.commit();
    div.commit();
    scoreboard.commit();
    REQUIRE(arbiter.current_committed_entry().has_value());
    REQUIRE(arbiter.current_committed_entry()->source_unit == ExecUnit::ALU);
    REQUIRE(arbiter.current_committed_entry()->dest_reg == 6);
    // The scoreboard clear rides the arbiter's COMMITTED entry (spec §4.7,
    // §8): the grant stands in that entry on the grant cycle and the clear is
    // staged from it at the top of the arbiter's NEXT evaluate, so the ALU's
    // destination is still pending here.
    REQUIRE(scoreboard.current_pending(0, 6));
    REQUIRE(scoreboard.current_pending(0, 5));         // DIV still pending (buffered)
    REQUIRE(div.current_has_result());                 // divide retained in its slot
    REQUIRE(stats.fixed_writeback_preempted_cycles == 0);
    // The stall is REGISTERED: "no stall" is a claim about the FOLLOWING
    // cycle, so it is checked there — a spurious equation raised on the
    // contended cycle would freeze the domain here.
    REQUIRE_FALSE(arbiter.current_writeback_stalled());
    REQUIRE(stats.writeback_frozen_cycles == 0);

    // One cycle on: the staged clear commits, so the ALU's destination reads
    // free two cycles after its grant. The port is idle now, so the still-not-
    // due divide takes it opportunistically — and ITS clear rides the same
    // two-cycle path, leaving x5 pending here.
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
    REQUIRE_FALSE(scoreboard.current_pending(0, 6));  // ALU cleared
    REQUIRE(scoreboard.current_pending(0, 5));
    REQUIRE(stats.fixed_writeback_preempted_cycles == 0);
}

TEST_CASE("WritebackArbiter: an idle port opportunistically drains a buffered divide",
          "[divide][timing][arbiter]") {
    // Lattice tier 4: when no load and no due fixed/divide writeback wants
    // the port, a buffered (not-yet-due) divide drains early — the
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
    // K + 2 = 26 evaluate/commit pairs land the 1-iteration-per-group result
    // in the completion slot: the 24-cycle group schedule and the single-cycle
    // PUSH completion stage.
    for (uint32_t k = 0; k < kShortDivideK + 3; ++k) {
        div.seed_next();
        div.evaluate();
        div.commit();
    }
    REQUIRE(div.current_has_result());
    REQUIRE_FALSE(div.current_writeback_due());

    // Idle port, buffered (not-due) divide: it drains opportunistically.
    div.seed_next();
    scoreboard.seed_next();
    REQUIRE_FALSE(arbiter.current_writeback_stalled());
    arbiter.evaluate();
    div.evaluate();
    arbiter.commit();
    div.commit();
    scoreboard.commit();
    REQUIRE(arbiter.current_committed_entry().has_value());
    REQUIRE(arbiter.current_committed_entry()->source_unit == ExecUnit::DIVIDE);
    REQUIRE(arbiter.current_committed_entry()->dest_reg == 5);
    REQUIRE(scoreboard.current_pending(0, 5));         // clear rides the committed grant
    REQUIRE_FALSE(div.current_has_result());           // slot drained
    REQUIRE(stats.divide_opportunistic_drain_count == 1);
    REQUIRE(stats.divide_reserved_drain_count == 0);
    // No equation fired, so no freeze lands on the following cycle either.
    REQUIRE_FALSE(arbiter.current_writeback_stalled());
    REQUIRE(stats.writeback_frozen_cycles == 0);

    // The clear is staged from the committed grant at the top of the next
    // evaluate (spec §4.7, §8), so the destination reads free two cycles
    // after the drain — and the drain is still counted exactly once.
    div.seed_next();
    scoreboard.seed_next();
    arbiter.evaluate();
    div.evaluate();
    arbiter.commit();
    div.commit();
    scoreboard.commit();
    REQUIRE_FALSE(scoreboard.current_pending(0, 5));  // cleared on the early drain
    REQUIRE(stats.divide_opportunistic_drain_count == 1);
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
    // Land the result in the completion slot: the K = 24 group-schedule
    // cycles for the 1-iteration-per-group divide, then the PUSH stage.
    for (uint32_t k = 0; k < kShortDivideK + 3; ++k) {
        div.seed_next();
        div.evaluate();
        div.commit();
    }
    REQUIRE(div.current_has_result());
    // Advance the logical clock until the buffered result is DUE (its
    // reserved slot has arrived). The helper does not run the arbiter, so it
    // stays buffered.
    advance_until_due(div);

    // Present a contending load on the due cycle.
    WritebackEntry le;
    le.valid = true;
    le.warp_id = 0;
    le.dest_reg = 7;
    le.source_unit = ExecUnit::LDST;
    load.enqueue(le);

    // Cycle N — the arbitration event: LDST wins, the DUE divide is preempted,
    // and the equation is raised. The equation is REGISTERED, so THIS cycle is
    // not yet frozen; the divide's own commit runs normally here.
    div.seed_next();
    scoreboard.seed_next();
    REQUIRE_FALSE(arbiter.current_writeback_stalled());
    arbiter.evaluate();
    REQUIRE(stats.fixed_writeback_preempted_cycles == 1);  // the one stall case
    div.evaluate();
    arbiter.commit();
    div.commit();   // DIVIDE holds (loser, NOT consumed)
    scoreboard.commit();
    REQUIRE(arbiter.current_committed_entry().has_value());
    REQUIRE(arbiter.current_committed_entry()->source_unit == ExecUnit::LDST);
    REQUIRE(arbiter.current_committed_entry()->dest_reg == 7);
    REQUIRE(scoreboard.current_pending(0, 7));           // clear rides the committed grant
    REQUIRE(scoreboard.current_pending(0, 5));           // DIV still pending
    REQUIRE(div.current_has_result());                   // DIV retained
    REQUIRE(div.current_writeback_due());                // still due

    // Cycle N+1 — the FROZEN cycle. The writeback port is outside the freeze
    // domain (spec sec 4.7), so the held due divide is GRANTED here, and its
    // completion-slot clear is exempt from the freeze: gating that clear would
    // re-present the same result next cycle (a double drain) and wedge the
    // scheduler on the unit's full-occupancy busy gate.
    div.seed_next();
    scoreboard.seed_next();
    REQUIRE(arbiter.current_writeback_stalled());        // the freeze landed here
    arbiter.evaluate();
    div.evaluate();
    arbiter.commit();
    div.commit();
    scoreboard.commit();
    REQUIRE(arbiter.current_committed_entry().has_value());
    REQUIRE(arbiter.current_committed_entry()->source_unit == ExecUnit::DIVIDE);
    REQUIRE(arbiter.current_committed_entry()->dest_reg == 5);
    // The load's clear — staged from the committed grant of cycle N — lands
    // here; the divide's own clear rides this cycle's grant and lands at N+2.
    REQUIRE_FALSE(scoreboard.current_pending(0, 7));
    REQUIRE(scoreboard.current_pending(0, 5));
    REQUIRE(stats.divide_reserved_drain_count == 1);     // drained at reserved slot
    REQUIRE(stats.fixed_writeback_preempted_cycles == 1);
    // The slot cleared ON the frozen cycle — the freeze exemption.
    REQUIRE_FALSE(div.current_has_result());
    REQUIRE_FALSE(div.current_writeback_due());
    REQUIRE_FALSE(div.current_busy());                   // unit free for a successor

    // Cycle N+2 — thawed, and the drained result must not re-present. A gated
    // slot clear would show up right here as a second DIVIDE writeback.
    div.seed_next();
    scoreboard.seed_next();
    REQUIRE_FALSE(arbiter.current_writeback_stalled());
    arbiter.evaluate();
    div.evaluate();
    arbiter.commit();
    div.commit();
    scoreboard.commit();
    REQUIRE_FALSE(arbiter.current_committed_entry().has_value());
    REQUIRE_FALSE(scoreboard.current_pending(0, 5));     // the divide's clear lands here
    REQUIRE(stats.divide_reserved_drain_count == 1);     // still exactly one
    REQUIRE(stats.divide_opportunistic_drain_count == 0);
    // One frozen cycle per arbitration event, by construction.
    REQUIRE(stats.writeback_frozen_cycles == stats.fixed_writeback_preempted_cycles);
}

// ---------------------------------------------------------------------------
// T7 — DIVIDE is back in the fixed-latency writeback-offset/bitmap helpers
// (it reserves a worst-case slot at issue + kDivideWorstCompute + 7).
// ---------------------------------------------------------------------------

TEST_CASE("Writeback offset: DIVIDE reserves a worst-case slot, included in bitmap",
          "[divide][timing]") {
    // Spec §4.7 offset table: "Divide — kDivideWorstCompute + 7 — reserved
    // worst-case slot," anchored at the issue stage's evaluation cycle. The
    // offset is the `kIssuePathEdges` REGISTERED edges from the evaluation to
    // the unit accept, the worst-case K+2 compute occupancy including the face
    // and the operand SELECT cycle, the PUSH stage, and the remaining
    // registered edge to the arbiter. So
    // compute_issue_to_writeback_offset(DIVIDE) == kDivideWorstCompute + 7
    // (= 279), and the bitmap length is the max over ALU/MUL/TLOOKUP AND
    // DIVIDE — the divide's 279 dominates.
    REQUIRE(compute_issue_to_writeback_offset(ExecUnit::DIVIDE) ==
            kDivideWorstCompute + 7);
    REQUIRE(compute_issue_to_writeback_offset(ExecUnit::LDST) == 0);

    // The bitmap is 1 + max over ALU/MUL/DIVIDE/TLOOKUP. DIVIDE's 279
    // dominates, so the length is 1 + 279 = 280. (The TENSOR orchestrator has
    // offset 0 and is NOT part of the bitmap max(): TMMA/TMEMLD/TMEMZ are
    // entirely off-arbiter and reserve no GPRF slot at all.)
    const uint32_t alu_off = compute_issue_to_writeback_offset(ExecUnit::ALU, kMulPipelineStages, kNumMultiplyLanes);
    const uint32_t mul_off = compute_issue_to_writeback_offset(ExecUnit::MULTIPLY, kMulPipelineStages, kNumMultiplyLanes);
    const uint32_t div_off = compute_issue_to_writeback_offset(ExecUnit::DIVIDE, kMulPipelineStages, kNumMultiplyLanes);
    const uint32_t tlookup_off = compute_issue_to_writeback_offset(ExecUnit::SFU, kMulPipelineStages, kNumMultiplyLanes);
    const uint32_t expected_len = 1 + std::max({alu_off, mul_off, div_off, tlookup_off});
    REQUIRE(compute_writeback_bitmap_len(kMulPipelineStages, kNumMultiplyLanes) == expected_len);
    REQUIRE(compute_writeback_bitmap_len(kMulPipelineStages, kNumMultiplyLanes) ==
            1 + kDivideWorstCompute + 7);
}
