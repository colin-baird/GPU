#include "catch.hpp"
#include "gpu_sim/timing/scoreboard.h"

using namespace gpu_sim;

TEST_CASE("Scoreboard: r0 never pending", "[scoreboard]") {
    Scoreboard sb;

    sb.seed_next();
    sb.set_pending(0, 0);
    sb.commit();

    REQUIRE_FALSE(sb.current_pending(0, 0));
}

TEST_CASE("Scoreboard: set and read pending", "[scoreboard]") {
    Scoreboard sb;

    sb.seed_next();
    sb.set_pending(0, 5);
    sb.commit();

    REQUIRE(sb.current_pending(0, 5));
    REQUIRE_FALSE(sb.current_pending(0, 6));
    REQUIRE_FALSE(sb.current_pending(1, 5)); // Different warp
}

TEST_CASE("Scoreboard: clear pending", "[scoreboard]") {
    Scoreboard sb;

    // Set pending
    sb.seed_next();
    sb.set_pending(0, 10);
    sb.commit();
    REQUIRE(sb.current_pending(0, 10));

    // Clear pending
    sb.seed_next();
    sb.clear_pending(0, 10);
    sb.commit();
    REQUIRE_FALSE(sb.current_pending(0, 10));
}

TEST_CASE("Scoreboard: double-buffer isolation", "[scoreboard]") {
    Scoreboard sb;

    // Cycle 1: set pending in next, but current should not see it yet
    sb.seed_next();
    sb.set_pending(0, 7);
    // Before commit, current should not show it
    REQUIRE_FALSE(sb.current_pending(0, 7));

    // After commit, current should show it
    sb.commit();
    REQUIRE(sb.current_pending(0, 7));
}

TEST_CASE("Scoreboard: set and clear in same cycle", "[scoreboard]") {
    Scoreboard sb;

    // Set reg 5 pending
    sb.seed_next();
    sb.set_pending(0, 5);
    sb.commit();
    REQUIRE(sb.current_pending(0, 5));

    // In one cycle: issue sets reg 8 pending, writeback clears reg 5
    sb.seed_next();
    sb.set_pending(0, 8);
    sb.clear_pending(0, 5);
    sb.commit();

    REQUIRE(sb.current_pending(0, 8));
    REQUIRE_FALSE(sb.current_pending(0, 5));
}

TEST_CASE("Scoreboard: multiple warps independent", "[scoreboard]") {
    Scoreboard sb;

    sb.seed_next();
    sb.set_pending(0, 5);
    sb.set_pending(1, 10);
    sb.set_pending(2, 15);
    sb.commit();

    REQUIRE(sb.current_pending(0, 5));
    REQUIRE_FALSE(sb.current_pending(0, 10));
    REQUIRE(sb.current_pending(1, 10));
    REQUIRE_FALSE(sb.current_pending(1, 5));
    REQUIRE(sb.current_pending(2, 15));
}

TEST_CASE("Scoreboard: seed_next preserves current state", "[scoreboard]") {
    Scoreboard sb;

    sb.seed_next();
    sb.set_pending(0, 3);
    sb.commit();

    // seed_next copies current to next, so pending(0,3) should survive
    sb.seed_next();
    // Don't modify next at all
    sb.commit();

    REQUIRE(sb.current_pending(0, 3));
}

TEST_CASE("Scoreboard: all registers can be pending", "[scoreboard]") {
    Scoreboard sb;

    sb.seed_next();
    for (uint8_t r = 1; r < 32; ++r) {
        sb.set_pending(0, r);
    }
    sb.commit();

    REQUIRE_FALSE(sb.current_pending(0, 0)); // r0 never pending
    for (uint8_t r = 1; r < 32; ++r) {
        REQUIRE(sb.current_pending(0, r));
    }
}

TEST_CASE("Scoreboard: reset clears everything", "[scoreboard]") {
    Scoreboard sb;

    sb.seed_next();
    sb.set_pending(0, 5);
    sb.set_pending(1, 10);
    sb.commit();

    sb.reset();

    REQUIRE_FALSE(sb.current_pending(0, 5));
    REQUIRE_FALSE(sb.current_pending(1, 10));
}

// ─── Outstanding-tensor counter (spec sec 4.6.1, 8) ─────────────────────────
// The per-warp outstanding-tensor counter rides the same double-buffered
// ScoreboardBits value as the GPRF pending bits. Incremented at issue for
// every TMMA/TMEMLD/TMEMZ; decremented by the tensor orchestrator's backward
// completion wire when the TMEM write commits. These are direct unit tests of
// the counter's REGISTERED double-buffer discipline — they do not route
// through the functional-model oracle, so a broken visibility/commit boundary
// or a clobbering same-cycle composition is caught here, not masked.

TEST_CASE("Scoreboard: tensor counter increment invisible until commit",
          "[scoreboard][tensor]") {
    Scoreboard sb;

    // A staged increment must not be visible to the current-value reader
    // (the scheduler's TMEMRD-interlock / TWAIT gate) until the cycle
    // boundary. If increment mutated committed state directly, the pre-commit
    // REQUIRE below would read 1 and fail.
    sb.seed_next();
    sb.increment_outstanding_tensor(0);
    REQUIRE(sb.current_outstanding_tensor(0) == 0); // staged, not yet visible

    sb.commit();
    REQUIRE(sb.current_outstanding_tensor(0) == 1); // visible after commit
}

TEST_CASE("Scoreboard: tensor counter decrement visible only next cycle",
          "[scoreboard][tensor]") {
    Scoreboard sb;

    // Establish committed value 1 (one op in flight).
    sb.seed_next();
    sb.increment_outstanding_tensor(0);
    sb.commit();
    REQUIRE(sb.current_outstanding_tensor(0) == 1);

    // A completion firing this cycle stages a decrement. Per the sec 4.6.1
    // "scoreboard-clear-visible-next-cycle" discipline, the current reader
    // must still observe 1 until commit.
    sb.seed_next();
    sb.decrement_outstanding_tensor(0);
    REQUIRE(sb.current_outstanding_tensor(0) == 1); // decrement not yet visible

    sb.commit();
    REQUIRE(sb.current_outstanding_tensor(0) == 0); // visible after commit
}

TEST_CASE("Scoreboard: tensor counter same-cycle increment and decrement compose",
          "[scoreboard][tensor]") {
    Scoreboard sb;

    // Committed value 1: one op already in flight.
    sb.seed_next();
    sb.increment_outstanding_tensor(0);
    sb.commit();
    REQUIRE(sb.current_outstanding_tensor(0) == 1);

    // A new tensor op issues (increment) while an older one completes
    // (decrement) in the SAME cycle. Both are read-modify-write mutations of
    // the staged value seeded from current, so they must compose to exactly 1
    // — not clobber each other to 0 or 2. Order within the cycle must not
    // matter (spec: "evaluate-order within the cycle does not matter").
    SECTION("increment then decrement (issue before completion)") {
        sb.seed_next();
        sb.increment_outstanding_tensor(0);
        sb.decrement_outstanding_tensor(0);
        sb.commit();
        REQUIRE(sb.current_outstanding_tensor(0) == 1);
    }
    SECTION("decrement then increment (completion before issue)") {
        sb.seed_next();
        sb.decrement_outstanding_tensor(0);
        sb.increment_outstanding_tensor(0);
        sb.commit();
        REQUIRE(sb.current_outstanding_tensor(0) == 1);
    }
}

TEST_CASE("Scoreboard: tensor counter seed_next preserves committed value",
          "[scoreboard][tensor]") {
    Scoreboard sb;

    // The same-cycle read-modify-write composition relies on seed_next()
    // re-establishing next == current at the top of each cycle. An idle cycle
    // (seed then commit with no mutation) must preserve the committed count.
    sb.seed_next();
    sb.increment_outstanding_tensor(0);
    sb.increment_outstanding_tensor(0);
    sb.increment_outstanding_tensor(0);
    sb.commit();
    REQUIRE(sb.current_outstanding_tensor(0) == 3);

    sb.seed_next();
    sb.commit(); // no modification
    REQUIRE(sb.current_outstanding_tensor(0) == 3);
}

TEST_CASE("Scoreboard: tensor counters are per-warp independent",
          "[scoreboard][tensor]") {
    Scoreboard sb;

    sb.seed_next();
    sb.increment_outstanding_tensor(0);
    sb.increment_outstanding_tensor(0);
    sb.commit();
    REQUIRE(sb.current_outstanding_tensor(0) == 2);
    REQUIRE(sb.current_outstanding_tensor(1) == 0); // warp 1 untouched
    REQUIRE(sb.current_outstanding_tensor(2) == 0);

    // Mutating warp 1 must leave warp 0 alone.
    sb.seed_next();
    sb.increment_outstanding_tensor(1);
    sb.commit();
    REQUIRE(sb.current_outstanding_tensor(0) == 2); // unchanged
    REQUIRE(sb.current_outstanding_tensor(1) == 1);
    REQUIRE(sb.current_outstanding_tensor(2) == 0);
}

TEST_CASE("Scoreboard: tensor counter and pending bits do not interfere",
          "[scoreboard][tensor]") {
    Scoreboard sb;

    // Counter and pending bits share the same ScoreboardBits POD; verify they
    // are independent fields — a tensor increment must not set any pending
    // bit, and a pending write must not perturb the counter.
    sb.seed_next();
    sb.increment_outstanding_tensor(0);
    sb.set_pending(0, 5);
    sb.commit();

    REQUIRE(sb.current_outstanding_tensor(0) == 1);
    REQUIRE(sb.current_pending(0, 5));
    REQUIRE_FALSE(sb.current_pending(0, 1)); // no stray pending bit set
}

TEST_CASE("Scoreboard: reset clears tensor counters", "[scoreboard][tensor]") {
    Scoreboard sb;

    sb.seed_next();
    sb.increment_outstanding_tensor(0);
    sb.increment_outstanding_tensor(0);
    sb.increment_outstanding_tensor(2);
    sb.commit();
    REQUIRE(sb.current_outstanding_tensor(0) == 2);
    REQUIRE(sb.current_outstanding_tensor(2) == 1);

    sb.reset(); // spec sec 6.6: outstanding-tensor counters cleared on reset

    REQUIRE(sb.current_outstanding_tensor(0) == 0);
    REQUIRE(sb.current_outstanding_tensor(2) == 0);
}
