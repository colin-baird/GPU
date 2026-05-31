// Adversarial tests for the WritebackArbiter's NEW dual-LDST-source pick
// (post shared-memory landing).
//
// Spec oracle: resources/gpu_architectural_spec.md §4.7 (3-tier writeback
// arbitration, generalized stall) and the implementation plan
// project-plans/i-want-to-plan-vectorized-treasure.md "Highest-risk areas:
// Writeback arbiter two-LDST-source handling".
//
// New invariant: at most ONE LDST source retires per cycle. When more than one
// LDST source presents a result the SAME cycle, a deterministic single-winner
// pick (registration order) takes the first; the loser HOLDS its result
// (consume_result() is a pure read for both LDST sources, so re-presenting
// next cycle is sound) and retires the next cycle. This LDST-vs-LDST contention
// does NOT trigger next_writeback_stall() — the stall is reserved for the
// single remaining case: a load preempting a DUE reserved-slot writeback
// (a fixed-latency unit OR a due divide).
//
// These tests bind to that invariant. Each would FAIL on the OLD last-wins
// scan or on an impl that asserts the writeback stall for LDST-vs-LDST.

#include "catch.hpp"

#include "gpu_sim/stats.h"
#include "gpu_sim/timing/execution_unit.h"
#include "gpu_sim/timing/scoreboard.h"
#include "gpu_sim/timing/writeback_arbiter.h"
#include "gpu_sim/types.h"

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
    REQUIRE_FALSE(scoreboard.current_pending(0, 1));            // first cleared
    REQUIRE(scoreboard.current_pending(0, 2));                  // second still pending

    // Loser was NOT consumed (consume_result() is a pure read; its result
    // remains in the queue, visible next cycle).
    REQUIRE(second.current_has_result());
    REQUIRE(arbiter.ready_source_count() == 1);
    REQUIRE(stats.fixed_writeback_preempted_cycles == 0);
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

TEST_CASE("WritebackArbiter: two-LDST contention does NOT assert writeback stall",
          "[writeback][shared_memory]") {
    // Claim 8: the single-winner LDST pick must NOT trigger
    // next_writeback_stall_. The stall is only asserted when a load preempts
    // a DUE reserved-slot writeback (a fixed unit OR a due divide).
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

    scoreboard.seed_next();
    arbiter.evaluate();
    REQUIRE_FALSE(arbiter.next_writeback_stall());
    arbiter.commit();
    scoreboard.commit();

    // No preemption stat.
    REQUIRE(stats.fixed_writeback_preempted_cycles == 0);
}

TEST_CASE("WritebackArbiter: LDST + due fixed writeback STILL triggers stall",
          "[writeback][shared_memory]") {
    // Claim 8 negative test: the existing fixed-preempt rule remains intact
    // even when the load that takes the port is one of TWO LDST sources.
    // Setup: two LDST sources both present + one fixed (ALU) source presents.
    // Priority: load wins, fixed is preempted -> stall asserted. The loser
    // LDST still holds (no double-fail).
    Stats stats;
    Scoreboard scoreboard;
    WritebackArbiter arbiter(scoreboard, stats);
    QueuedWritebackSource alu(ExecUnit::ALU);      // fixed-latency
    QueuedWritebackSource ldst_a(ExecUnit::LDST);  // wins
    QueuedWritebackSource ldst_b(ExecUnit::LDST);  // held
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

    scoreboard.seed_next();
    arbiter.evaluate();
    // Stall IS asserted: load preempted a fixed-latency due writeback.
    REQUIRE(arbiter.next_writeback_stall());
    arbiter.commit();
    scoreboard.commit();

    // Load winner is ldst_a (first-registered LDST), NOT alu.
    REQUIRE(arbiter.current_committed_entry().has_value());
    REQUIRE(arbiter.current_committed_entry()->dest_reg == 12);
    REQUIRE_FALSE(scoreboard.current_pending(0, 12));
    // ALU and second LDST both still have results: ALU was preempted (it's
    // not a stub-quirk: alu.consume_result() was not called), ldst_b held.
    REQUIRE(alu.current_has_result());
    REQUIRE(ldst_b.current_has_result());
    REQUIRE(scoreboard.current_pending(0, 11));
    REQUIRE(scoreboard.current_pending(0, 13));
    REQUIRE(stats.fixed_writeback_preempted_cycles == 1);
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

    // Winner = a (first registered) -> (warp 0, reg 7) cleared.
    REQUIRE_FALSE(scoreboard.current_pending(0, 7));
    // Loser b's (warp 1, reg 8) MUST still be pending.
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

    // Cycle N+1: only second is present; it retires immediately.
    scoreboard.seed_next();
    arbiter.evaluate();
    REQUIRE_FALSE(arbiter.next_writeback_stall());
    arbiter.commit();
    scoreboard.commit();
    REQUIRE(arbiter.current_committed_entry().has_value());
    REQUIRE(arbiter.current_committed_entry()->dest_reg == 21);
    REQUIRE_FALSE(scoreboard.current_pending(0, 21));
    REQUIRE_FALSE(second.current_has_result());
}
