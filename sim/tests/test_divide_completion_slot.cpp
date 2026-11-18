// Adversarial tests for the decoupled divide writeback mechanism: the divide
// unit's single completion slot, reserved-slot deadline, opportunistic /
// reserved drain, and the no-overlap (busy-until-drain) accept gate.
//
// Spec oracle: resources/gpu_architectural_spec.md §4.6 (decoupled
// compute/writeback, single completion slot, full-occupancy busy), §4.7
// (writeback arbitration lattice, the single load-over-due stall), §4.3
// (full-occupancy busy gate, divide bitmap reservation).
//
// These complement (do NOT duplicate) test_variable_latency_divide.cpp and
// test_divide_structural_hazard.cpp, which already cover the group-schedule
// compute-count formula, the no-preempt-of-fixed case, a single opportunistic
// drain, a single load-over-due stall, and the offset/bitmap helpers. The
// cases here target the mechanism corners those files leave open:
//   - reserved-slot drain cycle pinned EXACTLY, including the worst-case
//     K = kDivideWorstCompute degenerate case
//   - the no-overlap accept gate: a second divide cannot enter while the
//     previous result is buffered, and enters exactly one cycle after it
//     drains
//   - exactly-once writeback over a divide stream
//   - issue-order retirement (a structural consequence of the single slot)
//   - the pairwise arbitration edges (including the load-over-due preempt and
//     its drain on the following FROZEN cycle) and counter increment-timing
//     precision
//
// ANTI-ORACLE NOTE. The functional model pre-populates register results, so a
// test that only reads a destination register proves nothing about timing.
// Every assertion below binds to a TIMING surface: the exact drain cycle, the
// `divide_reserved_drain_count` / `divide_opportunistic_drain_count`
// counters, `current_writeback_due()`, `current_busy()`, the
// committed-writeback source/dest, or the slot occupancy. Each test is
// constructed so it FAILS if the divide completed in 0 cycles or the
// drain/deadline gate were removed; the per-test comment states how.

#include "catch.hpp"

#include "gpu_sim/decoder.h"
#include "gpu_sim/isa.h"
#include "gpu_sim/stats.h"
#include "gpu_sim/timing/alu_unit.h"
#include "gpu_sim/timing/divide_unit.h"
#include "gpu_sim/timing/execution_unit.h"
#include "gpu_sim/timing/scoreboard.h"
#include "gpu_sim/timing/writeback_arbiter.h"
#include "queued_writeback_source.h"

#include <array>
#include <cstdint>

using namespace gpu_sim;

namespace {

// A DIVU DispatchInput with every lane carrying `dvd`. The early-out count is
// dividend-driven and divisor-independent (§4.6): a uniform fully-active warp
// with per-lane count k charges K = kDivideLaneGroups * (k + 2), so dvd=0 ->
// K = 24 and dvd=0x80000000 -> K = kDivideWorstCompute = 272.
DispatchInput make_div(uint32_t dvd, uint8_t rd, uint32_t warp_id = 0) {
    DispatchInput in;
    in.decoded.muldiv_op = MulDivOp::DIVU;
    in.decoded.target_unit = ExecUnit::DIVIDE;
    in.decoded.rd = rd;
    in.decoded.has_rd = true;
    in.decoded.raw = 0;
    in.warp_id = warp_id;
    in.pc = 0;
    in.trace.warp_id = warp_id;
    in.trace.pc = 0;
    for (uint32_t lane = 0; lane < WARP_SIZE; ++lane) {
        in.trace.div_dividend[lane] = dvd;
        in.trace.results[lane] = 0xD1D00000u + (warp_id << 8) + lane;  // oracle value
    }
    return in;
}

// A single-warp ADDI x{rd} <- 1 ALU op, used as a contending fixed-latency
// writeback source.
DispatchInput make_addi(uint8_t rd) {
    DispatchInput in;
    in.decoded = Decoder::decode((static_cast<uint32_t>(1) << 20) | (0u << 15) |
                                 (isa::FUNCT3_ADD_SUB << 12) |
                                 (static_cast<uint32_t>(rd) << 7) | isa::OP_ALU_I);
    in.warp_id = 0;
    in.pc = 0;
    in.trace.warp_id = 0;
    in.trace.results.fill(0);
    return in;
}

// Uniform fully-active compute counts used throughout.
constexpr uint32_t kK1 = kDivideLaneGroups * (1 + 2);   // dvd=0 -> 24
constexpr uint32_t kK4 = kDivideLaneGroups * (4 + 2);   // dvd=10 -> 48

// Harness around a wired DivideUnit + WritebackArbiter. The divide's logical
// clock advances once per evaluate(); accept() is called pre-loop (before the
// first evaluate), so logical_cycle_ is 0 at accept and the buffered result's
// deadline is kDeadlineOffset = kDivideWorstCompute + 2 = 274.
//
// DERIVATION of the observable drain cycle in this harness. With accept()
// pre-loop and one evaluate()/commit() per loop iteration `c` (c starts at 1):
//   - logical_cycle_.current() == c after cycle c's commit.
//   - current_writeback_due() at the TOP of cycle c reads
//     logical_cycle_.current() == c-1, so the buffered result is due iff
//     c-1 >= 274, i.e. from cycle c == 275 onward (deadline 274).
//   - Compute occupancy is K + 2 cycles: the accept/face cycle, the operand
//     SELECT cycle, and the K group-schedule cycles (per-group INIT +
//     iterations + FIXUP, spec §4.6).
//     A PRE-LOOP accept is not followed by a same-cycle evaluate, so its
//     decrements land on loop cycles 1..K+2: the compute slot frees at the
//     end of cycle c == K + 2 and hands the result to the single-cycle PUSH
//     completion stage, which stages the slot load at the end of cycle
//     c == K + 3 — the slot is non-empty from cycle K + 4.
// Therefore:
//   * idle port: the result drains the first cycle the slot is non-empty AND
//     wins a tier -> for K well below the deadline that is cycle K+4
//     (opportunistic); for the worst case K = 272 the result appears at
//     cycle 276, already past its deadline, so it is DUE on the cycle it
//     appears and drains there (RESERVED, no opportunistic window).
//   * saturated-then-idle port: the result holds until the first idle cycle
//     at-or-after its due cycle (275) and drains RESERVED.
//
// The pre-loop accept sits OUTSIDE an evaluate(), so its logical index is 0
// while the first occupancy cycle is logical index 1 — this harness therefore
// runs one cycle tighter than production, where accept() is called inside
// evaluate() after the logical-clock tick and the slack-at-load identity
// reads kDivideWorstCompute - K.
//
// NO-OVERLAP ACCEPT GATE. The unit reports busy from accept until its
// buffered result drains (current_busy() covers compute, the PUSH stage, and
// the occupied slot — spec §4.3/§4.6), so tests that stream divides gate a
// fresh accept() on !current_busy() alone: exactly the production
// scheduler's gate, and the strongest spacing the architecture permits.
struct DivArb {
    Stats stats;
    Scoreboard scoreboard;
    WritebackArbiter arbiter{scoreboard, stats};
    DivideUnit div{stats};
    QueuedWritebackSource load{ExecUnit::LDST};

    DivArb() {
        arbiter.add_source(&load);
        arbiter.add_source(&div);
        div.set_writeback_arbiter(&arbiter);
    }

    void mark_pending(uint32_t warp, uint8_t reg) {
        scoreboard.seed_next();
        scoreboard.set_pending(warp, reg);
        scoreboard.commit();
    }

    // Enqueue a load that targets x0 (no scoreboard interaction) for this cycle.
    void inject_load() {
        WritebackEntry le;
        le.valid = true;
        le.warp_id = 0;
        le.dest_reg = 0;
        le.source_unit = ExecUnit::LDST;
        load.enqueue(le);
    }

    // One arbiter+divide cycle. Returns the committed writeback this cycle.
    std::optional<WritebackEntry> step() {
        div.seed_next();
        scoreboard.seed_next();
        arbiter.evaluate();
        div.evaluate();
        arbiter.commit();
        div.commit();
        scoreboard.commit();
        return arbiter.current_committed_entry();
    }
};

}  // namespace

// ===========================================================================
// Reserved-slot guarantee, latency upper bound. A worst-case K = 272 divide
// drains EXACTLY at its reserved slot with NO opportunistic window; a K = 24
// divide on a SATURATED port also drains at the reserved slot. These two
// endpoints pin the deadline (in the production frame,
// slack_at_load == kDivideWorstCompute - K) so a +-1 seed error fails the
// test.
// ===========================================================================

TEST_CASE("DivideUnit: worst-case divide has no opportunistic window, drains reserved",
          "[divide][timing][seedpin]") {
    // The degenerate case: dvd=0x80000000 -> msb 31 -> 32 iterations per
    // group -> K = kDivideWorstCompute = 272. Compute occupies the face and
    // SELECT cycles plus the 272 group-schedule cycles, finishing at cycle
    // 274; the PUSH stage commits the slot load at the end of cycle 275, so
    // the arbiter first sees the result at cycle 276 — already past its
    // deadline (274) -> DUE immediately -> RESERVED drain at cycle 276.
    // There is NO cycle on
    // which the slot is occupied AND not-due, so an opportunistic drain can
    // never fire. This is the worst-case endpoint of the slack identity
    // (kDivideWorstCompute - K = 0 in the production frame): no opportunistic
    // window at either end of the one-cycle harness offset.
    //
    // FAILS if divide were 0-cycle (the result would appear at cycle 3 and
    // drain opportunistically, flipping the counters); FAILS on a +-1 seed
    // (deadline 273 or 275 would make it due/late at a different cycle, but
    // the headline assertion here is the counter classification, robust to
    // that representation — see the next test for the cycle-exact pin).
    DivArb h;
    h.mark_pending(0, 5);
    h.div.accept(make_div(0x80000000u, /*rd=*/5), /*cycle=*/0);
    h.div.commit();

    int drain_cycle = -1;
    bool ever_buffered_not_due = false;
    for (uint32_t c = 1; c <= 320 && drain_cycle < 0; ++c) {
        // Idle port (no load injected): an opportunistic drain WOULD fire the
        // first occupied-not-due cycle, if such a cycle existed.
        h.div.seed_next();
        h.scoreboard.seed_next();
        if (h.div.current_has_result() && !h.div.current_writeback_due()) {
            ever_buffered_not_due = true;
        }
        h.arbiter.evaluate();
        h.div.evaluate();
        h.arbiter.commit();
        h.div.commit();
        h.scoreboard.commit();
        const auto& wb = h.arbiter.current_committed_entry();
        if (wb.has_value() && wb->source_unit == ExecUnit::DIVIDE) drain_cycle = c;
    }
    REQUIRE(drain_cycle == static_cast<int>(kDivideWorstCompute) + 4);  // exact reserved-slot cycle (276)
    REQUIRE_FALSE(ever_buffered_not_due);                // no opportunistic window
    REQUIRE(h.stats.divide_reserved_drain_count == 1);   // classified RESERVED
    REQUIRE(h.stats.divide_opportunistic_drain_count == 0);
}

TEST_CASE("DivideUnit: short divide on a saturated port drains at the reserved slot, cycle-exact",
          "[divide][timing][seedpin]") {
    // Seed pin, cycle-exact. dvd=0 -> K = 24. Compute occupies 26 cycles (the
    // face and SELECT cycles plus the group schedule), finishing at cycle 26;
    // the PUSH stage commits the slot load at the end of cycle 27 (slot
    // occupied from cycle 28). Its deadline is 274, so it stays BUFFERED and
    // NOT-due until logical_cycle_.current() reaches 274 — i.e. it first
    // reports current_writeback_due() at the TOP of cycle 275. This is the
    // short-K
    // endpoint of the slack identity (kDivideWorstCompute - K = 248 in the
    // production frame): a wide opportunistic window.
    //
    // Hold the port busy with a load through cycle 276 (past the due cycle),
    // then idle: the now-due divide drains at the first idle cycle, 277.
    // Crucial pin: the divide must report due for the FIRST time at exactly
    // cycle 275. A deadline of 273 (seed too small) makes it due at 274; a
    // deadline of 275 (seed too large) makes it due at 276. Either fails the
    // `first_due == 275` REQUIRE.
    //
    // FAILS if divide were 0-cycle (result at cycle 1, due far earlier);
    // FAILS if the deadline gate were removed (it would drain the first idle
    // cycle after the load, ignoring the reserved slot entirely).
    DivArb h;
    h.mark_pending(0, 5);
    h.div.accept(make_div(0u, /*rd=*/5), /*cycle=*/0);
    h.div.commit();

    const uint32_t kDueCycle = kDivideWorstCompute + 3;      // 275
    const uint32_t kSaturateThrough = kDueCycle + 1;         // 276
    int first_due = -1;
    int drain_cycle = -1;
    bool buffered_before_due = false;
    for (uint32_t c = 1; c <= 320 && drain_cycle < 0; ++c) {
        if (c <= kSaturateThrough) h.inject_load();
        h.div.seed_next();
        h.scoreboard.seed_next();
        if (h.div.current_writeback_due() && first_due < 0) first_due = c;
        if (h.div.current_has_result() && !h.div.current_writeback_due()) {
            buffered_before_due = true;
        }
        h.arbiter.evaluate();
        h.div.evaluate();
        h.arbiter.commit();
        h.div.commit();
        h.scoreboard.commit();
        const auto& wb = h.arbiter.current_committed_entry();
        if (wb.has_value() && wb->source_unit == ExecUnit::DIVIDE) drain_cycle = c;
    }
    REQUIRE(buffered_before_due);          // the result sat in the slot not-due
    REQUIRE(first_due == static_cast<int>(kDueCycle));       // SEED PIN: deadline 274 -> due at 275
    REQUIRE(drain_cycle == static_cast<int>(kSaturateThrough) + 1);  // first idle cycle after the due cycle
    REQUIRE(h.stats.divide_reserved_drain_count == 1);
    REQUIRE(h.stats.divide_opportunistic_drain_count == 0);
}

TEST_CASE("DivideUnit: a divide is never written back before it is due when the port stays busy",
          "[divide][timing][seedpin]") {
    // Upper-bound negative space. Keep the port saturated FOREVER: the
    // due divide is preempted by the load every cycle, never drains, and the
    // stall asserts on every due cycle. Asserts the divide is NEVER consumed
    // (the reserved slot is an upper bound on WHEN it MAY drain, not a deadline
    // that forces a drain through a busy port). This is the contrast point: a
    // load always wins, so the divide can be held arbitrarily — but it is held,
    // not dropped (the exactly-once guarantee is tested separately below).
    //
    // FAILS if the load-over-due stall were removed (the divide would steal a
    // saturated cycle); FAILS if divide were 0-cycle (it would have drained
    // before the first load even arrived in some orderings).
    DivArb h;
    h.mark_pending(0, 5);
    h.div.accept(make_div(0u, /*rd=*/5), /*cycle=*/0);
    h.div.commit();

    int divide_drains = 0;
    int event_cycles = 0;
    int frozen_cycles = 0;
    bool prev_event = false;
    const uint32_t kLastCycle = kDivideWorstCompute + 12;
    for (uint32_t c = 1; c <= kLastCycle; ++c) {
        h.inject_load();  // saturate forever
        h.div.seed_next();
        h.scoreboard.seed_next();
        // The stall is REGISTERED (spec sec 4.7): the freeze the divide's
        // commit() consumes this cycle is the PREVIOUS cycle's equation. Bind
        // that relation directly — a same-cycle freeze fails here.
        const bool frozen = h.arbiter.current_writeback_stalled();
        CAPTURE(c);
        REQUIRE(frozen == prev_event);
        if (frozen) ++frozen_cycles;
        const uint64_t preempted_before = h.stats.fixed_writeback_preempted_cycles;
        h.arbiter.evaluate();
        prev_event =
            h.stats.fixed_writeback_preempted_cycles > preempted_before;
        if (prev_event) ++event_cycles;
        h.div.evaluate();
        h.arbiter.commit();
        h.div.commit();
        h.scoreboard.commit();
        const auto& wb = h.arbiter.current_committed_entry();
        if (wb.has_value() && wb->source_unit == ExecUnit::DIVIDE) ++divide_drains;
    }
    REQUIRE(divide_drains == 0);                         // never drained through a busy port
    REQUIRE(h.div.current_has_result());                 // still held, not dropped
    REQUIRE(h.div.current_writeback_due());              // and still due
    REQUIRE(h.div.current_busy());                       // and still occupying the unit
    REQUIRE(event_cycles >= 1);                          // load-over-due equation fired
    // Each event is a fixed-writeback (due-divide) preemption.
    REQUIRE(h.stats.fixed_writeback_preempted_cycles == static_cast<uint64_t>(event_cycles));
    // One frozen cycle per event — except the LAST event, whose freeze lands on
    // the cycle after the loop ended. That off-by-one IS the registration.
    REQUIRE(prev_event);                                 // the final cycle raised one
    REQUIRE(frozen_cycles == event_cycles - 1);
    REQUIRE(h.stats.writeback_frozen_cycles == static_cast<uint64_t>(frozen_cycles));
    REQUIRE(h.stats.divide_reserved_drain_count == 0);
    REQUIRE(h.stats.divide_opportunistic_drain_count == 0);
}

// ===========================================================================
// No-overlap accept gate (headline). The unit reports busy from accept until
// its buffered result actually leaves through the writeback port, so a second
// divide can NEVER enter while a result is buffered — and enters exactly one
// cycle after the drain. This is the busy-until-drain contract the scheduler's
// issue gate (§4.3) relies on.
// ===========================================================================

TEST_CASE("DivideUnit: no second accept while a result is buffered; accept lands one cycle after the drain",
          "[divide][timing][nooverlap]") {
    // Stream k=1-per-group divides (K = 24) with the production accept gate
    // (!current_busy()). Saturate the port for 60 cycles: divide A's result
    // lands in the slot at cycle 28 (see the harness derivation) and CANNOT
    // drain, so the gate must hold every accept attempt — busy covers the
    // buffered result, not just compute. Then release the port: A drains
    // opportunistically at cycle 61 (occupied, not yet due — the deadline is
    // 274), busy clears at the top of 62, and divide B's accept fires at 62.
    //
    // FAILS if busy covered compute only (the completion-overlap design): B
    // would be accepted at cycle 28 while A sat buffered, tripping the
    // accepted-cycle REQUIREs (and, in a Debug build, the accept() assert).
    DivArb h;
    h.mark_pending(0, 5);
    h.mark_pending(0, 9);

    const uint32_t kSaturateThrough = 60;
    std::array<int, 2> accept_cycle{-1, -1};
    std::array<int, 2> drain_cycle{-1, -1};
    const std::array<uint8_t, 2> dests{5, 9};
    size_t next = 0;
    for (uint32_t c = 1; c <= 120; ++c) {
        if (c <= kSaturateThrough) h.inject_load();
        h.div.seed_next();
        h.scoreboard.seed_next();
        if (!h.div.current_busy() && next < dests.size()) {
            h.div.accept(make_div(0u, dests[next], /*warp=*/0),
                         static_cast<uint64_t>(c));
            accept_cycle[next] = static_cast<int>(c);
            ++next;
        }
        h.arbiter.evaluate();
        h.div.evaluate();
        h.arbiter.commit();
        h.div.commit();
        h.scoreboard.commit();
        const auto& wb = h.arbiter.current_committed_entry();
        if (wb.has_value() && wb->source_unit == ExecUnit::DIVIDE) {
            for (size_t i = 0; i < dests.size(); ++i) {
                if (wb->dest_reg == dests[i] && drain_cycle[i] < 0)
                    drain_cycle[i] = static_cast<int>(c);
            }
        }
    }
    REQUIRE(accept_cycle[0] == 1);
    // A's result was buffered from cycle 28 but the port was saturated: no
    // drain, and — the headline — NO second accept anywhere in 27..60.
    REQUIRE(drain_cycle[0] == static_cast<int>(kSaturateThrough) + 1);  // 61
    REQUIRE(accept_cycle[1] == drain_cycle[0] + 1);                     // 62
    REQUIRE(drain_cycle[1] > accept_cycle[1]);
    // A drained opportunistically (held only by the port, far before due);
    // B likewise on the now-idle port.
    REQUIRE(h.stats.divide_opportunistic_drain_count == 2);
    REQUIRE(h.stats.divide_reserved_drain_count == 0);
}

// ===========================================================================
// Exactly-once writeback. Over a divide stream with an idle port, every
// accepted divide drains exactly once; each destination's scoreboard pending
// clears exactly once (no double-writeback, no dropped result).
// ===========================================================================

TEST_CASE("DivideUnit: every buffered divide drains exactly once",
          "[divide][timing][exactlyonce]") {
    // Accept several K = 24 divides to DISTINCT destination registers (so each
    // scoreboard clear is independent and observable), idle port so each
    // result drains opportunistically. Count the divide writebacks and
    // confirm == the number accepted, and that every dest clears exactly once.
    //
    // FAILS if a result were dropped (fewer drains than accepts) or
    // double-written (a dest would clear, then a stale entry would try to clear
    // an already-cleared reg / drain count would exceed accepts).
    DivArb h;
    const std::array<uint8_t, 4> dests{5, 7, 9, 11};
    for (uint8_t d : dests) h.mark_pending(0, d);

    int accepted = 0;
    int divide_drains = 0;
    std::array<int, 4> clears_seen{};

    // Step 1: feed the 4 divides through the drain-gated single slot, idle
    // port. The production gate (!current_busy()) admits one divide per
    // ~28-cycle round trip (26 compute + PUSH + the opportunistic drain).
    size_t next = 0;
    for (uint32_t c = 1; c <= 130; ++c) {
        h.div.seed_next();
        h.scoreboard.seed_next();
        if (!h.div.current_busy() && next < dests.size()) {
            h.div.accept(make_div(0u, dests[next], /*warp=*/0), static_cast<uint64_t>(c));
            ++accepted;
            ++next;
        }
        // Record which dests are still pending BEFORE this cycle's commit.
        std::array<bool, 4> was_pending{};
        for (size_t i = 0; i < dests.size(); ++i)
            was_pending[i] = h.scoreboard.current_pending(0, dests[i]);

        h.arbiter.evaluate();
        h.div.evaluate();
        h.arbiter.commit();
        h.div.commit();
        h.scoreboard.commit();

        const auto& wb = h.arbiter.current_committed_entry();
        if (wb.has_value() && wb->source_unit == ExecUnit::DIVIDE) ++divide_drains;
        // A dest that WAS pending and is now clear cleared on THIS cycle.
        for (size_t i = 0; i < dests.size(); ++i) {
            if (was_pending[i] && !h.scoreboard.current_pending(0, dests[i]))
                ++clears_seen[i];
        }
    }
    REQUIRE(accepted == 4);
    REQUIRE(divide_drains == 4);                 // exactly one writeback per divide
    for (size_t i = 0; i < dests.size(); ++i) {
        CAPTURE(i, dests[i]);
        REQUIRE(clears_seen[i] == 1);            // each dest cleared exactly once
        REQUIRE_FALSE(h.scoreboard.current_pending(0, dests[i]));
    }
    REQUIRE(h.div.current_has_result() == false);  // slot fully drained
    // Idle port -> all four drained opportunistically (K = 24, well before
    // the reserved slot).
    REQUIRE(h.stats.divide_opportunistic_drain_count == 4);
    REQUIRE(h.stats.divide_reserved_drain_count == 0);
}

// ===========================================================================
// Retirement ordering (issue order). With the single completion slot, a
// successor cannot even be ACCEPTED until its predecessor retires — issue
// order and retirement order coincide structurally.
// ===========================================================================

TEST_CASE("DivideUnit: divides retire in issue order (accept gated on the drain)",
          "[divide][timing][ordering]") {
    // Accept divide A (dest x5), then divide B (dest x9) as soon as the
    // production gate (!current_busy()) allows. Under the no-overlap contract
    // B's accept can only land AFTER A's drain, so A's dest (x5) must retire
    // on an earlier cycle than B's accept, let alone B's retire. An overlap
    // design (busy = compute only) would admit B while A sat buffered.
    //
    // FAILS if divide were 0-cycle (both would appear at once with no defined
    // order from the timing model); the ordering is a property of the
    // single-slot occupancy, not the functional oracle.
    DivArb h;
    h.mark_pending(0, 5);
    h.mark_pending(0, 9);

    h.div.accept(make_div(0u, /*rd=*/5, /*warp=*/0), /*cycle=*/0);
    h.div.commit();

    int a_drain = -1;
    int b_drain = -1;
    int b_accept = -1;
    for (uint32_t c = 1; c <= 120 && (a_drain < 0 || b_drain < 0); ++c) {
        h.div.seed_next();
        h.scoreboard.seed_next();
        if (b_accept < 0 && !h.div.current_busy()) {
            h.div.accept(make_div(0u, /*rd=*/9, /*warp=*/0), static_cast<uint64_t>(c));
            b_accept = static_cast<int>(c);
        }
        h.arbiter.evaluate();
        h.div.evaluate();
        h.arbiter.commit();
        h.div.commit();
        h.scoreboard.commit();
        const auto& wb = h.arbiter.current_committed_entry();
        if (wb.has_value() && wb->source_unit == ExecUnit::DIVIDE) {
            if (wb->dest_reg == 5 && a_drain < 0) a_drain = c;
            if (wb->dest_reg == 9 && b_drain < 0) b_drain = c;
        }
    }
    REQUIRE(b_accept > 0);
    REQUIRE(a_drain > 0);
    REQUIRE(b_drain > 0);
    CAPTURE(a_drain, b_accept, b_drain);
    REQUIRE(a_drain < b_accept);  // B could not even enter until A retired
    REQUIRE(a_drain < b_drain);   // issue order == retirement order
}

// ===========================================================================
// Arbitration-lattice pairwise edges that the existing suite does not force.
// Each forces EXACTLY the contending sources in one cycle and asserts the
// winner AND the loser's absence — then, where a preempt happened, the cycle
// the loser actually drains on (the registered stall makes that the FOLLOWING,
// frozen, cycle; the port itself never freezes).
// ===========================================================================

TEST_CASE("WritebackArbiter: due divide drains when neither load nor fixed contend (tier 3)",
          "[divide][timing][arbiter]") {
    // Tier 3 in isolation: no load, no fixed unit, a DUE divide -> the divide
    // wins as a RESERVED drain (not opportunistic). Distinguishes the reserved
    // tier from the opportunistic tier by the counter that fires.
    //
    // FAILS if the due-divide tier were removed (the port would idle and the
    // divide never retire); FAILS if it were misclassified as opportunistic.
    DivArb h;  // load source present but never enqueued -> no load this cycle
    h.mark_pending(0, 5);
    h.div.accept(make_div(0u, /*rd=*/5), /*cycle=*/0);
    h.div.commit();
    // Land the result in the slot, then advance the logical clock (an idle
    // port would drain it opportunistically, so saturate with a load while
    // not due; release on the due cycle).
    int drain_cycle = -1;
    for (uint32_t c = 1; c <= 320 && drain_cycle < 0; ++c) {
        // Saturate up to and including the cycle BEFORE the due cycle so the
        // not-yet-due opportunistic drain cannot fire; release on the due cycle.
        h.div.seed_next();
        h.scoreboard.seed_next();
        const bool due_now = h.div.current_writeback_due();
        if (!due_now) h.inject_load();  // block opportunistic drain while not due
        h.arbiter.evaluate();
        h.div.evaluate();
        h.arbiter.commit();
        h.div.commit();
        h.scoreboard.commit();
        const auto& wb = h.arbiter.current_committed_entry();
        if (wb.has_value() && wb->source_unit == ExecUnit::DIVIDE) drain_cycle = c;
    }
    REQUIRE(drain_cycle > 0);
    REQUIRE(h.stats.divide_reserved_drain_count == 1);       // RESERVED tier
    REQUIRE(h.stats.divide_opportunistic_drain_count == 0);
    // The scoreboard clear rides the arbiter's COMMITTED grant (spec §4.7,
    // §8): it is staged at the top of the arbiter's next evaluate, so the
    // destination reads free two cycles after the drain.
    REQUIRE(h.scoreboard.current_pending(0, 5));
    h.step();
    REQUIRE_FALSE(h.scoreboard.current_pending(0, 5));
    REQUIRE(h.stats.divide_reserved_drain_count == 1);       // still exactly one
}

TEST_CASE("WritebackArbiter: load beats a DUE divide; the held divide drains on "
          "the frozen cycle",
          "[divide][timing][arbiter]") {
    // A fixed face beside a due divide is not universally forbidden: the
    // scheduler bitmap excludes it on any LOGICAL cycle, but the stall boundary
    // admits it (a fixed entry held on a skid rank beside a divide that came
    // due during the lag cycle), and the arbiter's assertion is softened to
    // exactly that — legal only while the registered stall is high (spec sec
    // 4.7). That coincidence is forced directly in test_writeback_skid.cpp.
    //
    // What this case forces is the pairwise edge the existing suite leaves
    // open: a load AND a DUE divide in one cycle, with the load winning and the
    // divide held -> the equation fires, and on the NEXT (frozen) cycle the
    // held divide drains RESERVED, exactly once. The writeback port is outside
    // the freeze domain, so the drain happens ON the frozen cycle — the port
    // schedule is cycle-for-cycle what it would be with no stall at all.
    //
    // An explicit assertion that the ALU/fixed path is NOT what wins (no fixed
    // source here) pins that a due divide is treated as a reserved fixed
    // writeback.
    //
    // FAILS if the load-over-due stall were removed (no event, divide would
    // drain the contended cycle); FAILS if divide were 0-cycle; FAILS if the
    // arbiter gated its grant on the freeze (the divide would drain a cycle
    // late, or not at all while the freeze re-asserted).
    DivArb h;
    h.mark_pending(0, 5);
    h.div.accept(make_div(0u, /*rd=*/5), /*cycle=*/0);
    h.div.commit();

    // Saturate while not due (blocking the opportunistic drain), then contend
    // on the due cycle itself.
    int contended_cycle = -1;
    int reserved_drain_cycle = -1;
    for (uint32_t c = 1; c <= 320 && reserved_drain_cycle < 0; ++c) {
        h.div.seed_next();
        h.scoreboard.seed_next();
        const bool due_now = h.div.current_writeback_due();
        if (!due_now) {
            // Block the opportunistic drain while not due.
            h.inject_load();
        } else if (contended_cycle < 0) {
            // The contended cycle: a load AND the due divide both want the port.
            h.inject_load();
        }
        const bool frozen = h.arbiter.current_writeback_stalled();
        const uint64_t preempted_before = h.stats.fixed_writeback_preempted_cycles;
        h.arbiter.evaluate();
        const bool event =
            h.stats.fixed_writeback_preempted_cycles > preempted_before;
        h.div.evaluate();
        h.arbiter.commit();
        h.div.commit();
        h.scoreboard.commit();
        const auto& wb = h.arbiter.current_committed_entry();
        if (event) {
            // The one arbitration event: the load wins, the divide is the loser,
            // and this cycle is NOT yet frozen (the equation is registered).
            CAPTURE(c);
            REQUIRE(contended_cycle < 0);
            REQUIRE_FALSE(frozen);
            contended_cycle = static_cast<int>(c);
            REQUIRE(wb.has_value());
            REQUIRE(wb->source_unit == ExecUnit::LDST);
            REQUIRE(h.scoreboard.current_pending(0, 5));   // divide NOT cleared
            REQUIRE(h.div.current_has_result());            // divide held
            REQUIRE(h.div.current_writeback_due());         // still due
        }
        if (wb.has_value() && wb->source_unit == ExecUnit::DIVIDE) {
            reserved_drain_cycle = static_cast<int>(c);
            // The drain lands on the FROZEN cycle immediately after the event.
            REQUIRE(frozen);
        }
    }
    REQUIRE(contended_cycle > 0);
    REQUIRE(reserved_drain_cycle == contended_cycle + 1);
    REQUIRE(h.stats.fixed_writeback_preempted_cycles == 1);  // exactly one event
    REQUIRE(h.stats.writeback_frozen_cycles == 1);            // exactly one freeze
    REQUIRE(h.stats.divide_reserved_drain_count == 1);        // drained reserved, once
    REQUIRE(h.stats.divide_opportunistic_drain_count == 0);
    // The completion-slot clear is exempt from the freeze, so the slot is
    // empty even though the domain was frozen when the grant landed.
    REQUIRE_FALSE(h.div.current_has_result());
    REQUIRE_FALSE(h.div.current_busy());
    // The SCOREBOARD clear is not exempt from anything — it simply rides the
    // committed grant (spec §4.7, §8) and lands one cycle after it.
    REQUIRE(h.scoreboard.current_pending(0, 5));
    h.step();
    REQUIRE_FALSE(h.scoreboard.current_pending(0, 5));
    REQUIRE(h.stats.divide_reserved_drain_count == 1);        // still exactly one
}

TEST_CASE("WritebackArbiter: a fixed writeback drains alongside a NON-due divide with NO stall (tier 2)",
          "[divide][timing][arbiter]") {
    // Tier 2 edge with a real fixed unit: an ALU result (a reserved fixed
    // writeback) and a NON-due buffered divide present the same cycle. The ALU
    // wins, the divide stays buffered, and NO stall asserts (a not-due divide is
    // never a loser). This pins the headline negative-space property: a
    // divide finishing alongside a fixed retire does not preempt.
    //
    // FAILS if a buffered (not-due) divide were ever treated as a contender that
    // forces a stall -> the stall would assert and this REQUIRE_FALSE would
    // fail loudly.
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
    scoreboard.set_pending(0, 6);   // ALU dest
    scoreboard.set_pending(0, 5);   // DIV dest
    scoreboard.commit();

    // Buffer a K = 24 divide (not yet due — deadline far away). The K + 2
    // compute cycles plus the single-cycle PUSH completion stage put it in
    // the slot after K + 3 = 27 evaluate/commit pairs.
    div.accept(make_div(0u, /*rd=*/5), 0);
    div.commit();
    for (uint32_t k = 0; k < kK1 + 3; ++k) {
        div.seed_next();
        div.evaluate();
        div.commit();
    }
    REQUIRE(div.current_has_result());
    REQUIRE_FALSE(div.current_writeback_due());

    // Present an ALU result the same cycle: the accepted op traverses the
    // 4-stage pipe (EX0/EX1/EX2/EX3, spec sec 4.6), producing its result on
    // the fourth evaluate/commit.
    alu.seed_next();
    alu.accept(make_addi(6), 0);
    for (int k = 0; k < 4; ++k) {
        alu.evaluate();
        alu.commit();
    }
    REQUIRE(alu.current_has_result());

    // Contended cycle: ALU (fixed, due) wins; divide (not due) holds; no stall.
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
    // Both destinations still read pending: a clear rides the arbiter's
    // COMMITTED grant and is staged at the top of its next evaluate (spec
    // §4.7, §8).
    REQUIRE(scoreboard.current_pending(0, 6));
    REQUIRE(scoreboard.current_pending(0, 5));          // divide still pending
    REQUIRE(div.current_has_result());                  // divide retained
    REQUIRE(stats.fixed_writeback_preempted_cycles == 0);
    REQUIRE(stats.divide_reserved_drain_count == 0);
    REQUIRE(stats.divide_opportunistic_drain_count == 0);
    // "No stall" under a REGISTERED stall is a claim about the FOLLOWING
    // cycle, so it is checked there.
    REQUIRE_FALSE(arbiter.current_writeback_stalled());
    REQUIRE(stats.writeback_frozen_cycles == 0);

    // One cycle on, the ALU's staged clear commits. The port is idle now, so
    // the still-not-due divide takes it opportunistically — the tier-4 drain,
    // which is exactly what did NOT happen on the contended cycle above.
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
    REQUIRE_FALSE(scoreboard.current_pending(0, 6));   // ALU cleared
    REQUIRE(scoreboard.current_pending(0, 5));          // the divide's own clear rides its grant
    REQUIRE(stats.fixed_writeback_preempted_cycles == 0);
    REQUIRE_FALSE(arbiter.current_writeback_stalled());
}

// ===========================================================================
// Counter increment-timing precision. Only the opportunistic/reserved drain
// counters classify a divide writeback; assert each fires only on its
// precise event.
// ===========================================================================

TEST_CASE("DivideUnit: opportunistic-vs-reserved counters fire on exactly their event",
          "[divide][timing][counters]") {
    // Two runs on an identical K = 48 divide (dvd=10, k=4 per group): one
    // with an idle port (opportunistic), one saturated past the reserved slot
    // (reserved). The same divide must increment DIFFERENT counters depending
    // solely on WHEN it drained — proving the classification keys off the
    // drain cycle vs the reserved slot, not off the divide existing.
    //
    // FAILS if both paths incremented the same counter (classification broken),
    // or if a 0-cycle divide collapsed the two cases.
    const uint32_t kDueCycle = kDivideWorstCompute + 3;  // 275 in this harness
    {
        DivArb h;  // idle port -> opportunistic
        h.mark_pending(0, 5);
        h.div.accept(make_div(10u, /*rd=*/5), 0);
        h.div.commit();
        int drain = -1;
        for (uint32_t c = 1; c <= 320 && drain < 0; ++c) {
            const auto wb = h.step();
            if (wb.has_value() && wb->source_unit == ExecUnit::DIVIDE) drain = c;
        }
        REQUIRE(drain > 0);
        REQUIRE(drain == static_cast<int>(kK4) + 4);  // first cycle the slot is visible (52)
        REQUIRE(drain < static_cast<int>(kDueCycle)); // well BEFORE the reserved due cycle
        REQUIRE(h.stats.divide_opportunistic_drain_count == 1);
        REQUIRE(h.stats.divide_reserved_drain_count == 0);
    }
    {
        DivArb h;  // saturate past the reserved slot -> reserved
        h.mark_pending(0, 5);
        h.div.accept(make_div(10u, /*rd=*/5), 0);
        h.div.commit();
        int drain = -1;
        for (uint32_t c = 1; c <= 320 && drain < 0; ++c) {
            if (c <= kDueCycle + 1) h.inject_load();  // block until past the due cycle
            const auto wb = h.step();
            if (wb.has_value() && wb->source_unit == ExecUnit::DIVIDE) drain = c;
        }
        REQUIRE(drain >= static_cast<int>(kDueCycle));  // drained AT/after the reserved due cycle
        REQUIRE(h.stats.divide_reserved_drain_count == 1);
        REQUIRE(h.stats.divide_opportunistic_drain_count == 0);
    }
}

// ===========================================================================
// The committed writeback carries the issue's active mask (spec §2.6, §4.7):
// the boundary trace's WB record reports it, and the sim-vs-RTL issue-stream
// comparison treats the mask as a compared field. A divergent divide whose
// entry kept the all-lanes default would mismatch the RTL's WB mask.
// ===========================================================================

TEST_CASE("DivideUnit: the divide writeback carries the issue's active mask",
          "[divide][writeback][mask]") {
    constexpr uint32_t kMask = 0x0F0F00A5u;
    DivArb h;
    h.mark_pending(0, 5);
    DispatchInput in = make_div(10u, /*rd=*/5);
    in.trace.active_mask = kMask;
    h.div.accept(in, 0);
    h.div.commit();
    std::optional<WritebackEntry> drained;
    for (uint32_t c = 1; c <= 320 && !drained; ++c) {
        const auto wb = h.step();
        if (wb.has_value() && wb->source_unit == ExecUnit::DIVIDE) drained = wb;
    }
    REQUIRE(drained.has_value());
    REQUIRE(drained->dest_reg == 5);
    REQUIRE(drained->active_mask == kMask);
}
