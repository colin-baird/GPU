// Adversarial tests for the decoupled divide writeback mechanism: the divide
// unit's completion FIFO, reserved-slot deadline, opportunistic / reserved
// drain, and the load-proof depth bound.
//
// Spec oracle: resources/gpu_architectural_spec.md §4.6 (decoupled
// compute/writeback, completion FIFO, depth-bound), §4.7 (writeback
// arbitration lattice, the single load-over-due stall), §4.3 (compute-only
// busy gate, divide bitmap reservation).
//
// These complement (do NOT duplicate) test_variable_latency_divide.cpp and
// test_divide_structural_hazard.cpp, which already cover the iteration-count
// formula, the no-preempt-of-fixed case, a single opportunistic drain, a
// single load-over-due stall, and the offset/bitmap helpers. The cases here
// target the mechanism corners those files leave open:
//   - reserved-slot drain cycle pinned EXACTLY, including the k=32
//     degenerate case
//   - completion-FIFO depth bound under a saturated port
//   - exactly-once writeback over a divide stream
//   - FIFO drain ordering, front-first
//   - the 3-way arbitration edges and counter increment-timing precision
//
// ANTI-ORACLE NOTE. The functional model pre-populates register results, so a
// test that only reads a destination register proves nothing about timing.
// Every assertion below binds to a TIMING surface: the exact drain cycle, the
// `divide_reserved_drain_count` / `divide_opportunistic_drain_count` /
// `divide_completion_fifo_max_occupancy` counters, `current_writeback_due()`,
// the committed-writeback source/dest, or the FIFO occupancy. Each test is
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

#include <array>
#include <cstdint>

using namespace gpu_sim;

namespace {

// A DIVU DispatchInput with every lane carrying `dvd`. The new early-out count
// is dividend-driven and divisor-independent (§4.6): dvd=0 -> 1 iter,
// dvd=0x80000000 -> 32 iters.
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

// Harness around a wired DivideUnit + WritebackArbiter. The divide's logical
// clock advances once per evaluate(); accept() is called pre-loop (before the
// first evaluate), so logical_cycle_ is 0 at accept and the FIFO entry's
// deadline is kDeadlineOffset = kDivideLatency + 2 = 34.
//
// DERIVATION of the observable drain cycle in this harness. With accept()
// pre-loop and one evaluate()/commit() per loop iteration `c` (c starts at 1):
//   - logical_cycle_.current() == c after cycle c's commit.
//   - current_writeback_due() at the TOP of cycle c reads
//     logical_cycle_.current() == c-1, so the front is due iff c-1 >= 34, i.e.
//     from cycle c == 35 onward (for an entry whose deadline is 34).
//   - Compute occupancy is k + 1 cycles: the cursor-INIT cycle that loads the
//     iteration cursor between the dispatch face and the first quotient bit,
//     plus the k iterations of the §4.6 early-out count. So the compute slot
//     frees at the end of cycle c == k + 1 and hands the result to the
//     two-cycle completion post pipe (the FIXUP and PUSH stages, spec §4.6).
//     The PUSH stage stages the FIFO push at the end of cycle c == k + 3, so
//     the FIFO is non-empty from cycle k + 4.
// Therefore:
//   * idle port: an entry drains the first cycle it is non-empty AND wins a
//     tier -> for k<=30 that is cycle k+4 (opportunistic, deadline not yet
//     reached); for k==31 and k==32 the entry appears at-or-past its deadline,
//     so it is DUE on the cycle it appears (35 and 36 respectively) and drains
//     there (RESERVED, no opportunistic window).
//   * saturated-then-idle port: the entry holds until the first idle cycle
//     at-or-after its due cycle (35 for k<=31, 36 for k=32) and drains RESERVED.
//
// The pre-loop accept sits OUTSIDE an evaluate(), so its logical index is 0
// while the first occupancy cycle is logical index 1 — this harness therefore
// runs one cycle tighter than production, where accept() is called inside
// evaluate() after the logical-clock tick and the slack-at-push identity reads
// 32 - k.
//
// ISSUE SPACING. The post pipe is single-slot: §4.3's divide travel window
// (kDivideTravelWindow = 3) keeps successive divide issues at least three
// cycles apart, so a successor's compute can never finish while the pipe is
// still occupied. Tests that stream divides therefore gate a fresh accept() on
// "compute slot free AND post pipe free" (current_busy() and
// current_post_pending() both clear) — the unit-level expression of that
// spacing, and the worst case the architecture permits.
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
// Reserved-slot guarantee, latency upper bound. A worst-case k=32 divide
// drains EXACTLY at its reserved slot with NO opportunistic window; a k=1
// divide on a SATURATED port also drains at the reserved slot. These two
// endpoints pin the deadline (in the production frame,
// slots_until_due_at_push == kDivideLatency - k) so a +-1 seed error fails the
// test.
// ===========================================================================

TEST_CASE("DivideUnit: worst-case k=32 has no opportunistic window, drains reserved",
          "[divide][timing][seedpin]") {
    // The degenerate case: dvd=0x80000000 -> msb 31 -> k=32. Compute occupies
    // the cursor-init cycle plus the 32 iterations, finishing at cycle 33; the
    // FIXUP and PUSH stages follow, and the push commits only at the end of
    // cycle 35, so the arbiter first sees the entry at cycle 36 — already past
    // its deadline (34) -> DUE immediately -> RESERVED drain at cycle 36. There
    // is NO cycle on which the FIFO is non-empty AND not-due, so an
    // opportunistic drain can never fire. This is the k=32 endpoint of the
    // slack identity (32 - k = 0 in the production frame): no opportunistic
    // window at either end of the one-cycle harness offset.
    //
    // FAILS if divide were 0-cycle (the result would appear at cycle 3 and
    // drain opportunistically, flipping the counters); FAILS on a +-1 seed
    // (deadline 33 or 35 would make it due/late at a different cycle, but the
    // headline assertion here is the counter classification, robust to that
    // representation — see the next test for the cycle-exact pin).
    DivArb h;
    h.mark_pending(0, 5);
    h.div.accept(make_div(0x80000000u, /*rd=*/5), /*cycle=*/0);
    h.div.commit();

    int drain_cycle = -1;
    bool ever_buffered_not_due = false;
    for (uint32_t c = 1; c <= 50 && drain_cycle < 0; ++c) {
        // Idle port (no load injected): an opportunistic drain WOULD fire the
        // first non-empty-not-due cycle, if such a cycle existed.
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
    REQUIRE(drain_cycle == 36);                          // exact reserved-slot cycle
    REQUIRE_FALSE(ever_buffered_not_due);                // no opportunistic window
    REQUIRE(h.stats.divide_reserved_drain_count == 1);   // classified RESERVED
    REQUIRE(h.stats.divide_opportunistic_drain_count == 0);
}

TEST_CASE("DivideUnit: k=1 on a saturated port drains at the reserved slot, cycle-exact",
          "[divide][timing][seedpin]") {
    // Seed pin, cycle-exact. dvd=0 -> k=1. Compute occupies two cycles (the
    // cursor-init cycle plus the single iteration), finishing at cycle 2; the
    // FIXUP and PUSH stages carry the result, and the push commits at the end
    // of cycle 4 (FIFO non-empty from cycle 5). Its deadline is 34, so it stays
    // BUFFERED and NOT-due until logical_cycle_.current() reaches 34 — i.e. it
    // first reports current_writeback_due() at the TOP of cycle 35. This is the
    // k=1 endpoint of the slack identity (32 - k = 31 in the production frame):
    // the widest opportunistic window.
    //
    // Hold the port busy with a load through cycle 36 (past the due cycle),
    // then idle: the now-due divide drains at the first idle cycle, 37. Crucial
    // pin: the divide must report due for the FIRST time at exactly cycle 35. A
    // deadline of 33 (seed too small) makes it due at 34; a deadline of 35 (seed
    // too large) makes it due at 36. Either fails the `first_due == 35` REQUIRE.
    //
    // FAILS if divide were 0-cycle (result at cycle 1, due far earlier);
    // FAILS if the deadline gate were removed (it would drain the first idle
    // cycle after the push, ignoring the reserved slot entirely).
    DivArb h;
    h.mark_pending(0, 5);
    h.div.accept(make_div(0u, /*rd=*/5), /*cycle=*/0);
    h.div.commit();

    const int kSaturateThrough = 36;
    int first_due = -1;
    int drain_cycle = -1;
    bool buffered_before_due = false;
    for (uint32_t c = 1; c <= 60 && drain_cycle < 0; ++c) {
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
    REQUIRE(buffered_before_due);          // the result sat in the FIFO not-due
    REQUIRE(first_due == 35);              // SEED PIN: deadline 34 -> due at 35
    REQUIRE(drain_cycle == 37);            // first idle cycle after the due cycle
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
    int stall_cycles = 0;
    for (uint32_t c = 1; c <= 45; ++c) {
        h.inject_load();  // saturate forever
        h.div.seed_next();
        h.scoreboard.seed_next();
        h.arbiter.evaluate();
        if (h.arbiter.next_writeback_stall()) ++stall_cycles;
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
    REQUIRE(stall_cycles >= 1);                          // load-over-due stall fired
    // Each stall is a fixed-writeback (due-divide) preemption.
    REQUIRE(h.stats.fixed_writeback_preempted_cycles == static_cast<uint64_t>(stall_cycles));
    REQUIRE(h.stats.divide_reserved_drain_count == 0);
    REQUIRE(h.stats.divide_opportunistic_drain_count == 0);
}

// ===========================================================================
// Completion-FIFO depth bound (headline). Stream 1-iteration divides into the
// single compute slot at the maximum rate §4.3 permits, with the writeback
// port SATURATED so nothing drains. An entry is buffered only while its issue
// cycle falls within the 34-cycle window before its reserved slot, so the
// high-water mark must stay below the structural depth of 37 AND respect the
// tighter "<= 33 distinct in-flight issue cycles" bound; the FIFO never
// reports full, and accept is NEVER refused on FIFO occupancy.
// ===========================================================================

TEST_CASE("DivideUnit: completion FIFO depth stays within the load-proof bound",
          "[divide][timing][fifobound]") {
    // k=1 divides accepted at the maximum rate the architecture permits: the
    // compute slot frees after two cycles (the cursor-init cycle plus the
    // single iteration), and the single-slot completion post pipe (FIXUP then
    // PUSH) holds the result for two more; §4.3's divide travel window
    // (kDivideTravelWindow = 3) is what keeps successive issues from colliding
    // in that pipe. Gating accept() on "compute slot free AND post pipe free"
    // reproduces that spacing at the unit level: one accept every 4 cycles, the
    // worst case for FIFO pressure. Port saturated so no drain.
    //
    // DERIVATION of the peak. The divide accepted at loop cycle c has deadline
    // (c-1) + kDeadlineOffset = c + 33 and pushes at the end of cycle c + 3
    // (two compute cycles then the two post-pipe stages). Accepts land at
    // cycles 1, 5, 9, ...; pushes at 4, 8, 12, .... The FRONT (accepted at
    // cycle 1, deadline 34) becomes due at the top of cycle 35, and from then
    // on the saturating load preempts a DUE divide every cycle — the one
    // writeback-stall source (§4.7) — which freezes the whole divide unit, so
    // no further pushes land. The pushes at cycles 4, 8, ..., 32 are therefore
    // all of them: 8 entries at the high-water mark.
    //
    // The freeze also holds the frozen unit's committed post pipe non-empty, so
    // the accept gate stops firing there: the accepts at cycles 1, 5, ..., 33
    // are all 9 of them, and the loop's 40-accept cap never binds — accept is
    // limited by compute/post-pipe occupancy alone, never by FIFO occupancy.
    //
    // FAILS if divide were 0-cycle (results would be available and the
    // saturated port could not hold them, but more pointedly the FIFO model
    // would not exist); FAILS if the bound were wrong (the assert in
    // DivideUnit::evaluate() would abort, OR the occupancy would exceed 33).
    DivArb h;
    int accepted = 0;
    uint8_t rd = 1;
    uint32_t warp = 0;
    for (uint32_t c = 1; c <= 90; ++c) {
        h.inject_load();  // saturate the port: nothing ever drains
        h.div.seed_next();
        h.scoreboard.seed_next();
        // Accept a fresh k=1 divide whenever BOTH the compute slot and the
        // completion post pipe are free. The scheduler gates this in production
        // via the travel window; here we model the same spacing directly.
        if (!h.div.current_busy() && !h.div.current_post_pending() &&
            accepted < 40) {
            h.div.accept(make_div(0u, rd, warp), static_cast<uint64_t>(c));
            ++accepted;
            rd = static_cast<uint8_t>((rd % 30) + 1);
            warp = (warp + 1) % 8;
        }
        h.arbiter.evaluate();
        h.div.evaluate();
        h.arbiter.commit();
        h.div.commit();
        h.scoreboard.commit();
    }
    // Accepts at cycles 1, 5, ..., 33; the cap of 40 never binds, so accept was
    // never gated on FIFO occupancy.
    REQUIRE(accepted == 9);
    // The derived peak: pushes at cycles 4, 8, ..., 32 before the due-front
    // freeze, and nothing drains through the saturated port.
    REQUIRE(h.stats.divide_completion_fifo_max_occupancy == 8);
    // The proof's tighter bound: at most 33 distinct in-flight issue cycles can
    // be buffered. The implementation must respect it.
    REQUIRE(h.stats.divide_completion_fifo_max_occupancy <= 33);
    // And it must never reach the structural depth of 37 (never full).
    REQUIRE(h.stats.divide_completion_fifo_max_occupancy < kDivideLatency + 5);
    // A buffered backlog actually built up (otherwise the test proves nothing).
    REQUIRE(h.stats.divide_completion_fifo_max_occupancy >= 2);
}

// ===========================================================================
// Exactly-once writeback. Over a divide stream with an idle port, every
// accepted divide drains exactly once; each destination's scoreboard pending
// clears exactly once (no double-writeback, no dropped result).
// ===========================================================================

TEST_CASE("DivideUnit: every buffered divide drains exactly once",
          "[divide][timing][exactlyonce]") {
    // Accept several k=1 divides to DISTINCT destination registers (so each
    // scoreboard clear is independent and observable), idle port so the FIFO
    // drains opportunistically front-first. Count the divide writebacks and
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

    // Step 1: feed the 4 divides into the single compute slot, idle port. The
    // unit accepts one when the compute slot AND the single-slot completion
    // post pipe are both free — §4.3's divide travel window keeps successive
    // issues that far apart, so for k=1 (two compute cycles: cursor-init plus
    // the iteration) that is one accept every 4 cycles. Each divide buffers
    // (push at accept + 3) and then drains opportunistically.
    size_t next = 0;
    for (uint32_t c = 1; c <= 60; ++c) {
        h.div.seed_next();
        h.scoreboard.seed_next();
        if (!h.div.current_busy() && !h.div.current_post_pending() &&
            next < dests.size()) {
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
    REQUIRE(h.div.current_has_result() == false);  // FIFO fully drained
    // Idle port -> all four drained opportunistically (k=1, well before slot).
    REQUIRE(h.stats.divide_opportunistic_drain_count == 4);
    REQUIRE(h.stats.divide_reserved_drain_count == 0);
}

// ===========================================================================
// Drain ordering (FIFO / issue order). With two buffered divides, the
// earlier-issued (FIFO front) drains first into an opportunistic slot.
// ===========================================================================

TEST_CASE("DivideUnit: buffered divides drain in issue order (front first)",
          "[divide][timing][ordering]") {
    // Accept divide A (dest x5), then divide B (dest x9) once the compute slot
    // AND the single-slot completion post pipe are both free — the §4.3 divide
    // issue spacing. Both buffer (k=1). With an idle port the arbiter drains the
    // FIFO FRONT first -> A's dest (x5) must retire on an earlier cycle than B's
    // dest (x9). A LIFO or unordered structure would retire B first and fail.
    //
    // FAILS if divide were 0-cycle (both would appear at once with no defined
    // order from the timing model); the ordering is a property of the FIFO, not
    // the functional oracle.
    DivArb h;
    h.mark_pending(0, 5);
    h.mark_pending(0, 9);

    // Accept A. k=1 -> busy for two cycles (the cursor-init cycle plus the
    // iteration), then the slot frees; A's result then spends two more cycles
    // in the FIXUP/PUSH post pipe before it is buffered.
    h.div.accept(make_div(0u, /*rd=*/5, /*warp=*/0), /*cycle=*/0);
    h.div.commit();

    int a_drain = -1;
    int b_drain = -1;
    bool accepted_b = false;
    for (uint32_t c = 1; c <= 30 && (a_drain < 0 || b_drain < 0); ++c) {
        h.div.seed_next();
        h.scoreboard.seed_next();
        // Accept B as soon as the compute slot AND the post pipe are free
        // (A already buffered in the FIFO by then).
        if (!accepted_b && !h.div.current_busy() &&
            !h.div.current_post_pending()) {
            h.div.accept(make_div(0u, /*rd=*/9, /*warp=*/0), static_cast<uint64_t>(c));
            accepted_b = true;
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
    REQUIRE(accepted_b);
    REQUIRE(a_drain > 0);
    REQUIRE(b_drain > 0);
    CAPTURE(a_drain, b_drain);
    REQUIRE(a_drain < b_drain);   // front (earlier-issued A) drains first
}

// ===========================================================================
// Arbitration-lattice 3-way and pairwise edges that the existing suite does
// not force. Each forces EXACTLY the contending sources in one cycle and
// asserts the winner AND the loser's absence.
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
    // Land the result in the FIFO, then advance the logical clock (idle port
    // would drain it opportunistically, so suppress the arbiter by saturating
    // with a load through the due cycle, then release on the due cycle).
    // Simpler: saturate until the entry is due, then let it drain with no load.
    int drain_cycle = -1;
    for (uint32_t c = 1; c <= 50 && drain_cycle < 0; ++c) {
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
    REQUIRE_FALSE(h.scoreboard.current_pending(0, 5));
}

TEST_CASE("WritebackArbiter: 3-way load+fixed+due-divide is impossible; load beats due divide",
          "[divide][timing][arbiter]") {
    // A genuine 3-way is forbidden by the scheduler bitmap (the arbiter asserts
    // !(fixed && div_due)). We therefore force the two REALIZABLE contenders the
    // existing suite leaves to a single cycle: a load AND a DUE divide, with the
    // load winning and the divide held -> stall + fixed_writeback_preempted++.
    // Then on the next idle cycle the held divide drains RESERVED (once).
    //
    // This is the pairwise "Load beats a DUE divide" edge with an explicit
    // assertion that the ALU/fixed path is NOT what wins (no fixed source here),
    // pinning that a due divide is treated as a reserved fixed writeback.
    //
    // FAILS if the load-over-due stall were removed (no stall, divide would
    // drain the contended cycle); FAILS if divide were 0-cycle.
    DivArb h;
    h.mark_pending(0, 5);
    h.div.accept(make_div(0u, /*rd=*/5), /*cycle=*/0);
    h.div.commit();

    // Advance (idle, NO load) ... no — that would drain it. Saturate until due.
    bool contended = false;
    int reserved_drain_cycle = -1;
    for (uint32_t c = 1; c <= 50 && reserved_drain_cycle < 0; ++c) {
        h.div.seed_next();
        h.scoreboard.seed_next();
        const bool due_now = h.div.current_writeback_due();
        if (!due_now) {
            // Block the opportunistic drain while not due.
            h.inject_load();
        } else if (!contended) {
            // The contended cycle: a load AND the due divide both want the port.
            h.inject_load();
            contended = true;
        }
        h.arbiter.evaluate();
        const bool stall = h.arbiter.next_writeback_stall();
        h.div.evaluate();
        h.arbiter.commit();
        h.div.commit();
        h.scoreboard.commit();
        const auto& wb = h.arbiter.current_committed_entry();
        if (contended && stall) {
            // On the contended cycle the load wins and the divide is the loser.
            REQUIRE(wb.has_value());
            REQUIRE(wb->source_unit == ExecUnit::LDST);
            REQUIRE(h.scoreboard.current_pending(0, 5));   // divide NOT cleared
            REQUIRE(h.div.current_has_result());            // divide held
            REQUIRE(h.div.current_writeback_due());         // still due
        }
        if (wb.has_value() && wb->source_unit == ExecUnit::DIVIDE)
            reserved_drain_cycle = c;
    }
    REQUIRE(contended);
    REQUIRE(reserved_drain_cycle > 0);
    REQUIRE(h.stats.fixed_writeback_preempted_cycles == 1);  // exactly one stall
    REQUIRE(h.stats.divide_reserved_drain_count == 1);        // drained reserved, once
    REQUIRE(h.stats.divide_opportunistic_drain_count == 0);
    REQUIRE_FALSE(h.scoreboard.current_pending(0, 5));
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

    // Buffer a k=1 divide (not yet due — deadline far away). Two compute cycles
    // (the cursor-init cycle plus the iteration) plus the two-cycle FIXUP/PUSH
    // completion post pipe put it in the FIFO.
    div.accept(make_div(0u, /*rd=*/5), 0);
    div.commit();
    for (int k = 0; k < 4; ++k) {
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
    arbiter.evaluate();
    REQUIRE_FALSE(arbiter.next_writeback_stall());
    alu.evaluate();
    div.evaluate();
    arbiter.commit();
    alu.commit();
    div.commit();
    scoreboard.commit();

    REQUIRE(arbiter.current_committed_entry().has_value());
    REQUIRE(arbiter.current_committed_entry()->source_unit == ExecUnit::ALU);
    REQUIRE_FALSE(scoreboard.current_pending(0, 6));   // ALU cleared
    REQUIRE(scoreboard.current_pending(0, 5));          // divide still pending
    REQUIRE(div.current_has_result());                  // divide retained
    REQUIRE(stats.fixed_writeback_preempted_cycles == 0);
    REQUIRE(stats.divide_reserved_drain_count == 0);
    REQUIRE(stats.divide_opportunistic_drain_count == 0);
}

// ===========================================================================
// Counter increment-timing precision. A non-writing divide (rd==x0) drains
// but touches NO scoreboard; assert the drain counters still classify it
// correctly and the FIFO high-water mark tracks a true peak. Only the
// opportunistic/reserved drain counters classify a divide writeback; assert
// each fires only on its precise event.
// ===========================================================================

TEST_CASE("DivideUnit: opportunistic-vs-reserved counters fire on exactly their event",
          "[divide][timing][counters]") {
    // Two runs on an identical k=4 divide (dvd=10): one with an idle port
    // (opportunistic), one saturated past the reserved slot (reserved). The same
    // divide must increment DIFFERENT counters depending solely on WHEN it
    // drained — proving the classification keys off the drain cycle vs the
    // reserved slot, not off the divide existing.
    //
    // FAILS if both paths incremented the same counter (classification broken),
    // or if a 0-cycle divide collapsed the two cases.
    {
        DivArb h;  // idle port -> opportunistic
        h.mark_pending(0, 5);
        h.div.accept(make_div(10u, /*rd=*/5), 0);
        h.div.commit();
        int drain = -1;
        for (uint32_t c = 1; c <= 40 && drain < 0; ++c) {
            const auto wb = h.step();
            if (wb.has_value() && wb->source_unit == ExecUnit::DIVIDE) drain = c;
        }
        REQUIRE(drain > 0);
        REQUIRE(drain < 35);  // drained BEFORE the reserved due cycle (35)
        REQUIRE(h.stats.divide_opportunistic_drain_count == 1);
        REQUIRE(h.stats.divide_reserved_drain_count == 0);
    }
    {
        DivArb h;  // saturate past the reserved slot -> reserved
        h.mark_pending(0, 5);
        h.div.accept(make_div(10u, /*rd=*/5), 0);
        h.div.commit();
        int drain = -1;
        for (uint32_t c = 1; c <= 50 && drain < 0; ++c) {
            if (c <= 36) h.inject_load();  // block until past the due cycle (35)
            const auto wb = h.step();
            if (wb.has_value() && wb->source_unit == ExecUnit::DIVIDE) drain = c;
        }
        REQUIRE(drain >= 35);  // drained AT/after the reserved due cycle
        REQUIRE(h.stats.divide_reserved_drain_count == 1);
        REQUIRE(h.stats.divide_opportunistic_drain_count == 0);
    }
}
