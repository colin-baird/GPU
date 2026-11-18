// Adversarial tests for the WritebackArbiter's dual-LDST-source pick.
//
// Spec oracle: resources/gpu_architectural_spec.md §4.7 (3-tier writeback
// arbitration, generalized stall).
//
// Invariant: at most ONE LDST source retires per cycle. When more than one
// LDST source presents a result the SAME cycle, a deterministic single-winner
// pick (registration order) takes the first; the loser HOLDS its result
// (consume_result() is a pure read for both LDST sources, so re-presenting
// next cycle is sound) and retires the next cycle. This LDST-vs-LDST contention
// raises no stall equation — so no freeze lands on the following cycle either.
// The stall is reserved for the single remaining case: a load preempting a DUE
// reserved-slot writeback (a fixed-latency unit OR a due divide).
//
// READ-AFTER-COMMIT IDIOM. The stall is REGISTERED (spec sec 4.7): the arbiter
// computes the equation at cycle N and the freeze lands at N+1. The equation
// itself has no public accessor — the arbitration EVENT is observable only as a
// delta on Stats::fixed_writeback_preempted_cycles during cycle N, and the
// resulting freeze as current_writeback_stalled() read at N+1 (equivalently:
// after cycle N's commits). Every stall assertion below therefore names the
// cycle it belongs to, and each negative case runs one cycle PAST the
// contention so a spuriously registered stall cannot hide behind the end of
// the test.
//
// THE SCOREBOARD CLEAR IS TWO CYCLES BEHIND THE GRANT (spec sec 4.7, sec 8).
// A grant at cycle G registers into the arbiter's committed entry at G's edge
// and the clear is staged from that committed rank at the top of the arbiter's
// NEXT evaluate, so current_pending() reads false only from G+2. Every pending
// assertion below therefore names the cycle it belongs to as well: the
// winner's register is still pending on its own grant cycle, and a test whose
// last grant is its last cycle runs one extra arbiter cycle to observe the
// clear.
//
// These tests bind to that invariant. Each would FAIL on a last-wins
// scan or on an impl that raises the writeback stall for LDST-vs-LDST.

#include "catch.hpp"

#include "gpu_sim/stats.h"
#include "gpu_sim/timing/execution_unit.h"
#include "gpu_sim/timing/scoreboard.h"
#include "gpu_sim/timing/writeback_arbiter.h"
#include "gpu_sim/types.h"
#include "queued_writeback_source.h"

#include <cstdint>

using namespace gpu_sim;

namespace {

// Build a queued LDST entry with a unique dest_reg so the arbiter's choice
// is unambiguous.
WritebackEntry make_ldst_entry(uint32_t warp_id, uint8_t dest_reg) {
    WritebackEntry e;
    e.valid = true;
    e.warp_id = warp_id;
    e.dest_reg = dest_reg;
    e.source_unit = ExecUnit::LDST;
    return e;
}

}  // namespace

// ---------------------------------------------------------------------------
// Deterministic single-winner by registration order (claim 7).
// ---------------------------------------------------------------------------

TEST_CASE("WritebackArbiter: two LDST sources -> first registered wins, no double-retire",
          "[writeback][shared_memory]") {
    // Spec: priority "encoded by registration order in TimingModel: the global
    // gather buffer is added BEFORE the SharedMemoryUnit". Same shape here:
    // first-added source must win when both present this cycle. The loser's
    // consume_result() must NOT have been called -> result still valid.
    Stats stats;
    Scoreboard scoreboard;
    WritebackArbiter arbiter(scoreboard, stats);
    QueuedWritebackSource first(ExecUnit::LDST);   // models global gather
    QueuedWritebackSource second(ExecUnit::LDST);  // models shared-mem unit
    arbiter.add_source(&first);
    arbiter.add_source(&second);

    scoreboard.seed_next();
    scoreboard.set_pending(0, 1);
    scoreboard.set_pending(0, 2);
    scoreboard.commit();

    first.enqueue(make_ldst_entry(0, /*dest=*/1));
    second.enqueue(make_ldst_entry(0, /*dest=*/2));
    REQUIRE(arbiter.ready_source_count() == 2);

    scoreboard.seed_next();
    arbiter.evaluate();
    arbiter.commit();
    scoreboard.commit();

    REQUIRE(arbiter.current_committed_entry().has_value());
    REQUIRE(arbiter.current_committed_entry()->dest_reg == 1);  // first wins
    // The grant has only registered: both bits are still pending on the grant
    // cycle itself.
    REQUIRE(scoreboard.current_pending(0, 1));
    REQUIRE(scoreboard.current_pending(0, 2));

    // Loser was NOT consumed (consume_result() is a pure read; its result
    // remains in the queue, visible next cycle).
    REQUIRE(second.current_has_result());
    REQUIRE(arbiter.ready_source_count() == 1);
    REQUIRE(stats.fixed_writeback_preempted_cycles == 0);

    // The next arbiter cycle stages the winner's clear from the committed
    // rank; the loser takes the port here, its own clear one cycle behind
    // again.
    scoreboard.seed_next();
    arbiter.evaluate();
    arbiter.commit();
    scoreboard.commit();
    REQUIRE_FALSE(scoreboard.current_pending(0, 1));  // first cleared
    REQUIRE(scoreboard.current_pending(0, 2));        // second's grant just registered
}

TEST_CASE("WritebackArbiter: registration order alone determines winner (swap test)",
          "[writeback][shared_memory]") {
    // Swap the registration order from the previous test and assert the
    // winner ALSO swaps. This isolates the determinism to registration order,
    // not to anything intrinsic to one source. A bug that picked by
    // queue-pointer identity or hash would fail this swap test.
    Stats stats;
    Scoreboard scoreboard;
    WritebackArbiter arbiter(scoreboard, stats);
    QueuedWritebackSource a(ExecUnit::LDST);
    QueuedWritebackSource b(ExecUnit::LDST);
    // Register b first, a second.
    arbiter.add_source(&b);
    arbiter.add_source(&a);

    scoreboard.seed_next();
    scoreboard.set_pending(0, 9);
    scoreboard.set_pending(0, 10);
    scoreboard.commit();

    a.enqueue(make_ldst_entry(0, /*dest=*/9));
    b.enqueue(make_ldst_entry(0, /*dest=*/10));

    scoreboard.seed_next();
    arbiter.evaluate();
    arbiter.commit();
    scoreboard.commit();

    // b registered first -> b's entry (dest 10) wins, even though `a` was
    // enqueued first as a stub. Determinism is by registration, not by stub
    // enqueue order.
    REQUIRE(arbiter.current_committed_entry().has_value());
    REQUIRE(arbiter.current_committed_entry()->dest_reg == 10);
    REQUIRE(a.current_has_result());
    REQUIRE_FALSE(b.current_has_result());
}

TEST_CASE("WritebackArbiter: two-LDST contention raises no stall equation and no "
          "freeze on the following cycle",
          "[writeback][shared_memory]") {
    // Claim 8: the single-winner LDST pick must raise no stall equation. The
    // stall is only raised when a load preempts a DUE reserved-slot writeback
    // (a fixed unit OR a due divide).
    //
    // Because the stall is REGISTERED, "no stall this cycle" is only half the
    // claim: a spurious equation raised on the contended cycle would show up as
    // a freeze one cycle LATER. So the contention cycle is followed by two more
    // cycles, and current_writeback_stalled() is checked on every one of them.
    Stats stats;
    Scoreboard scoreboard;
    WritebackArbiter arbiter(scoreboard, stats);
    QueuedWritebackSource first(ExecUnit::LDST);
    QueuedWritebackSource second(ExecUnit::LDST);
    arbiter.add_source(&first);
    arbiter.add_source(&second);

    scoreboard.seed_next();
    scoreboard.set_pending(0, 3);
    scoreboard.set_pending(0, 4);
    scoreboard.commit();

    first.enqueue(make_ldst_entry(0, 3));
    second.enqueue(make_ldst_entry(0, 4));

    // Cycle 0: both LDST sources present; `first` wins, `second` holds.
    REQUIRE_FALSE(arbiter.current_writeback_stalled());
    scoreboard.seed_next();
    arbiter.evaluate();
    arbiter.commit();
    scoreboard.commit();
    REQUIRE(stats.fixed_writeback_preempted_cycles == 0);

    // Cycle 1: the freeze the contended cycle would have registered lands
    // HERE if the equation had fired. It must not. The held loser retires.
    REQUIRE_FALSE(arbiter.current_writeback_stalled());
    scoreboard.seed_next();
    arbiter.evaluate();
    arbiter.commit();
    scoreboard.commit();
    REQUIRE(arbiter.current_committed_entry().has_value());
    REQUIRE(arbiter.current_committed_entry()->dest_reg == 4);

    // Cycle 2: one cycle past the last contention — the registered rank of
    // cycle 1 is checked too, so no stall can hide at the end of the test.
    REQUIRE_FALSE(arbiter.current_writeback_stalled());
    scoreboard.seed_next();
    arbiter.evaluate();
    arbiter.commit();
    scoreboard.commit();
    REQUIRE_FALSE(arbiter.current_writeback_stalled());

    // No preemption stat, and — its by-construction twin — no frozen cycle.
    REQUIRE(stats.fixed_writeback_preempted_cycles == 0);
    REQUIRE(stats.writeback_frozen_cycles == 0);
}

TEST_CASE("WritebackArbiter: LDST + due fixed writeback STILL raises the stall, "
          "and the fixed loser drains on the frozen cycle",
          "[writeback][shared_memory]") {
    // Claim 8 negative test: the existing fixed-preempt rule remains intact
    // even when the load that takes the port is one of TWO LDST sources.
    // Setup: two LDST sources both present + one fixed (ALU) source presents.
    // Priority: load wins, fixed is preempted -> the equation fires on this
    // cycle and the freeze lands on the NEXT one. The loser LDST still holds
    // (no double-fail).
    //
    // The second half pins the schedule the registered stall promises: the
    // writeback PORT is outside the freeze domain, so the preempted fixed
    // writeback drains on a FROZEN cycle, on the first cycle no LDST-typed
    // source wants the port (spec sec 4.7).
    Stats stats;
    Scoreboard scoreboard;
    WritebackArbiter arbiter(scoreboard, stats);
    QueuedWritebackSource alu(ExecUnit::ALU);      // fixed-latency
    QueuedWritebackSource ldst_a(ExecUnit::LDST);  // wins cycle 0
    QueuedWritebackSource ldst_b(ExecUnit::LDST);  // held, wins cycle 1
    arbiter.add_source(&alu);
    arbiter.add_source(&ldst_a);
    arbiter.add_source(&ldst_b);

    scoreboard.seed_next();
    scoreboard.set_pending(0, 11);
    scoreboard.set_pending(0, 12);
    scoreboard.set_pending(0, 13);
    scoreboard.commit();

    // ALU fixed-latency result.
    {
        WritebackEntry e;
        e.valid = true;
        e.warp_id = 0;
        e.dest_reg = 11;
        e.source_unit = ExecUnit::ALU;
        alu.enqueue(e);
    }
    ldst_a.enqueue(make_ldst_entry(0, 12));
    ldst_b.enqueue(make_ldst_entry(0, 13));

    // ---- Cycle 0: the arbitration event -----------------------------------
    // Nothing has been registered yet, so this cycle is NOT frozen; the
    // equation fires here and is observable only through the counter.
    REQUIRE_FALSE(arbiter.current_writeback_stalled());
    scoreboard.seed_next();
    arbiter.evaluate();
    arbiter.commit();
    scoreboard.commit();

    // Load winner is ldst_a (first-registered LDST), NOT alu.
    REQUIRE(arbiter.current_committed_entry().has_value());
    REQUIRE(arbiter.current_committed_entry()->dest_reg == 12);
    // The winner's clear is staged from the committed rank at the next
    // evaluate, so every bit is still pending here.
    REQUIRE(scoreboard.current_pending(0, 12));
    // ALU and second LDST both still have results: ALU was preempted (it's
    // not a stub-quirk: alu.consume_result() was not called), ldst_b held.
    REQUIRE(alu.current_has_result());
    REQUIRE(ldst_b.current_has_result());
    REQUIRE(scoreboard.current_pending(0, 11));
    REQUIRE(scoreboard.current_pending(0, 13));
    REQUIRE(stats.fixed_writeback_preempted_cycles == 1);

    // ---- Cycle 1: the freeze lands; the second load still beats the ALU ----
    REQUIRE(arbiter.current_writeback_stalled());
    scoreboard.seed_next();
    arbiter.evaluate();
    arbiter.commit();
    scoreboard.commit();
    REQUIRE(arbiter.current_committed_entry()->dest_reg == 13);  // ldst_b
    REQUIRE(alu.current_has_result());                           // preempted again
    REQUIRE(stats.fixed_writeback_preempted_cycles == 2);
    // Cycle 0's grant clears here; cycle 1's has only registered.
    REQUIRE_FALSE(scoreboard.current_pending(0, 12));
    REQUIRE(scoreboard.current_pending(0, 13));

    // ---- Cycle 2: still frozen (the cycle-1 event registered), but the port
    // is free -- the held fixed writeback drains HERE, on a frozen cycle.
    REQUIRE(arbiter.current_writeback_stalled());
    scoreboard.seed_next();
    arbiter.evaluate();
    arbiter.commit();
    scoreboard.commit();
    REQUIRE(arbiter.current_committed_entry().has_value());
    REQUIRE(arbiter.current_committed_entry()->dest_reg == 11);  // the ALU loser
    REQUIRE_FALSE(scoreboard.current_pending(0, 13));            // cycle 1's grant
    REQUIRE(scoreboard.current_pending(0, 11));                  // this grant, still registering
    REQUIRE_FALSE(alu.current_has_result());
    REQUIRE(stats.fixed_writeback_preempted_cycles == 2);        // no new event

    // ---- Cycle 3: nothing contends, so the freeze de-asserts --------------
    REQUIRE_FALSE(arbiter.current_writeback_stalled());
    scoreboard.seed_next();
    arbiter.evaluate();
    arbiter.commit();
    scoreboard.commit();
    // The fixed drain's clear lands on this idle cycle, two cycles after its
    // grant, and nothing else moved.
    REQUIRE_FALSE(scoreboard.current_pending(0, 11));
    REQUIRE_FALSE(arbiter.current_committed_entry().has_value());
    // One frozen cycle per arbitration event, by construction.
    REQUIRE(stats.writeback_frozen_cycles == stats.fixed_writeback_preempted_cycles);
}

TEST_CASE("WritebackArbiter: scoreboard clears for exactly ONE warp/reg per cycle "
          "with two LDST sources",
          "[writeback][shared_memory]") {
    // Direct invariant check: the GPRF pending bit must be cleared for the
    // winner's (warp, reg) and ONLY the winner's. A bug that double-calls
    // clear_pending or that calls it on both sources would clear both bits.
    Stats stats;
    Scoreboard scoreboard;
    WritebackArbiter arbiter(scoreboard, stats);
    QueuedWritebackSource a(ExecUnit::LDST);
    QueuedWritebackSource b(ExecUnit::LDST);
    arbiter.add_source(&a);
    arbiter.add_source(&b);

    // Distinct warps to make a wrong clear obvious.
    scoreboard.seed_next();
    scoreboard.set_pending(0, 7);
    scoreboard.set_pending(1, 8);
    scoreboard.commit();

    a.enqueue(make_ldst_entry(/*warp=*/0, /*dest=*/7));
    b.enqueue(make_ldst_entry(/*warp=*/1, /*dest=*/8));

    scoreboard.seed_next();
    arbiter.evaluate();
    arbiter.commit();
    scoreboard.commit();

    // Winner = a (first registered). Its grant has registered into the
    // committed entry; no bit has moved yet.
    REQUIRE(scoreboard.current_pending(0, 7));
    REQUIRE(scoreboard.current_pending(1, 8));

    // The next evaluate stages exactly the committed winner's clear:
    // (warp 0, reg 7) goes free while the loser's bit -- whose own grant is
    // only registering now -- stays set. A clear driven from both sources
    // would drop both bits on this one cycle.
    scoreboard.seed_next();
    arbiter.evaluate();
    arbiter.commit();
    scoreboard.commit();
    REQUIRE_FALSE(scoreboard.current_pending(0, 7));
    REQUIRE(scoreboard.current_pending(1, 8));
}

TEST_CASE("WritebackArbiter: loser retires the very next cycle with no stall",
          "[writeback][shared_memory]") {
    // Confirm the bounded backlog claim: after a same-cycle two-LDST contention,
    // the loser is retired on the next cycle (no further deferrals required).
    Stats stats;
    Scoreboard scoreboard;
    WritebackArbiter arbiter(scoreboard, stats);
    QueuedWritebackSource first(ExecUnit::LDST);
    QueuedWritebackSource second(ExecUnit::LDST);
    arbiter.add_source(&first);
    arbiter.add_source(&second);

    scoreboard.seed_next();
    scoreboard.set_pending(0, 20);
    scoreboard.set_pending(0, 21);
    scoreboard.commit();

    first.enqueue(make_ldst_entry(0, 20));
    second.enqueue(make_ldst_entry(0, 21));

    // Cycle N: first wins.
    scoreboard.seed_next();
    arbiter.evaluate();
    arbiter.commit();
    scoreboard.commit();
    REQUIRE(arbiter.current_committed_entry()->dest_reg == 20);

    // Cycle N+1: only second is present; it retires immediately. This is also
    // where a stall registered on cycle N would have surfaced.
    REQUIRE_FALSE(arbiter.current_writeback_stalled());
    scoreboard.seed_next();
    arbiter.evaluate();
    arbiter.commit();
    scoreboard.commit();
    REQUIRE(arbiter.current_committed_entry().has_value());
    REQUIRE(arbiter.current_committed_entry()->dest_reg == 21);
    // This cycle also stages cycle N's winner's clear; the loser's own bit
    // follows one cycle later.
    REQUIRE_FALSE(scoreboard.current_pending(0, 20));
    REQUIRE(scoreboard.current_pending(0, 21));
    REQUIRE_FALSE(second.current_has_result());

    // One cycle past the last retirement: the registered rank of cycle N+1 is
    // checked too, so a spurious stall cannot hide at the end of the test, and
    // the loser's clear lands on this idle cycle.
    REQUIRE_FALSE(arbiter.current_writeback_stalled());
    scoreboard.seed_next();
    arbiter.evaluate();
    arbiter.commit();
    scoreboard.commit();
    REQUIRE_FALSE(scoreboard.current_pending(0, 21));
    REQUIRE(stats.writeback_frozen_cycles == 0);
    REQUIRE(stats.fixed_writeback_preempted_cycles == 0);
}
