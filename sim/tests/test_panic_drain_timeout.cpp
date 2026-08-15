// Fault-contract coverage: forced drain-timeout (spec §4.8.1 step 5
// "Drain-timeout observability"; §4.8.4 point 7). Written
// ADVERSARIALLY against the spec text — the boundary cycle is DERIVED from the
// FSM the spec describes (parameterized by MAX_DRAIN_CYCLES), never pasted
// from a run.
//
// The contract text under test (§4.8.1 step 5): "The two ways the drain step
// can exit are distinguished: a clean drain (the pipeline went quiescent)
// versus the escape-hatch timeout (MAX_DRAIN_CYCLES reached with a unit still
// busy). The FSM behavior is identical either way (it still halts), but the
// timeout path latches a drain_timed_out() flag on the panic controller and
// sets the panic_drain_timeout Stats field; ... A clean drain leaves the flag
// and stat false."
//
// SELF-CHECK (would this pass with the gate removed / 0-cycle stub?): this test
// forces `drained_query` to return false FOREVER, so the ONLY way the FSM can
// leave the drain step is the MAX_DRAIN_CYCLES escape hatch. If the escape
// hatch were removed the FSM would never reach `done` (the loop would run to
// its bound with is_done() false) — the positive assertions fail. If the
// timeout/clean distinction were stubbed out (drain_timed_out always false),
// the drain_timed_out()/stat assertions fail. Neither is
// oracle-carried: there is no functional oracle for a controller FSM.

#include "catch.hpp"
#include "gpu_sim/config.h"
#include "gpu_sim/functional/functional_model.h"
#include "gpu_sim/timing/panic_controller.h"
#include "gpu_sim/timing/warp_state.h"
#include "gpu_sim/stats.h"
#include "gpu_sim/isa.h"

#include <vector>

using namespace gpu_sim;

namespace {

// Build a 2-warp PanicController fixture mirroring test_panic.cpp: WarpStates
// reset active, the new 4-arg ctor (num_warps, warps, func_model, stats).
struct Fixture {
    SimConfig config;
    FunctionalModel model;
    std::vector<WarpState> warps;
    Stats stats;

    explicit Fixture(uint32_t num_warps) : config(), model(config) {
        config.num_warps = num_warps;
        for (uint32_t w = 0; w < num_warps; ++w) {
            warps.emplace_back(2);
            warps.back().reset(0);
        }
    }
};

}  // namespace

// ===========================================================================
// Test 1 — FORCED drain-timeout: units never drain, FSM halts via the
// MAX_DRAIN_CYCLES escape hatch, drain_timed_out() and panic_drain_timeout set.
//
// Cycle derivation (from §4.8.1 step 5 + the FSM the spec describes; NOT from a
// run). After trigger_functional()+commit() the controller sits at step 2
// (drain) with drain_cycles = 0. On each subsequent tick the drain step does
//   new_drain = drain_cycles + 1;  drain_cycles <- new_drain;
//   if (drained || new_drain >= MAX_DRAIN_CYCLES) -> step 3 (and, iff !drained,
//                                                    latch drain_timed_out)
// With drained==false forever, new_drain reaches MAX_DRAIN_CYCLES on the
// MAX_DRAIN_CYCLES-th drain tick — that tick stages step 3 and latches
// drain_timed_out. The FSM is still NOT done then (done_ is set only when the
// step-3 evaluate runs). One more tick executes step 3: it stages done_=true
// and every warp inactive. So: for drain ticks 1..MAX_DRAIN_CYCLES-1 -> not
// done, timeout not yet latched; drain tick MAX_DRAIN_CYCLES -> timeout
// latched, step 3, still not done; the next tick -> done, warps inactive.
TEST_CASE("Panic: forced drain-timeout halts at MAX_DRAIN_CYCLES with the flag+stat set",
          "[panic][drain_timeout][d9]") {
    constexpr uint32_t kMaxDrainCycles = PanicController::MAX_DRAIN_CYCLES;  // spec §4.8.1

    Fixture fx(2);
    PanicController panic(2, fx.warps.data(), fx.model, fx.stats);

    // Force the units-drained query to report NOT drained every cycle — a stuck
    // unit. This is the only lever that provokes the escape hatch.
    panic.set_drained_query([]() { return false; });

    // Register the fault exactly as production does: the functional model
    // latches the cause at issue, then trigger_functional() starts the FSM at
    // the drain step preserving that cause.
    fx.model.latch_panic(0, 0x10, 0x101);
    panic.trigger_functional(0, 0x10, 0x101);
    panic.commit();  // latch trigger's staged writes -> current step == 2

    REQUIRE(panic.is_active());
    REQUIRE_FALSE(panic.is_done());
    REQUIRE(panic.step() == 2u);            // at the drain step
    REQUIRE_FALSE(panic.drain_timed_out()); // not yet
    REQUIRE_FALSE(fx.stats.panic_drain_timeout);

    // Drive the drain ticks. For ticks 1..MAX_DRAIN_CYCLES-1 the FSM must
    // still be draining (step 2, not done, timeout not latched).
    // Negative-space assertion: the escape hatch must NOT fire early.
    for (uint32_t t = 1; t <= kMaxDrainCycles - 1; ++t) {
        panic.seed_next();
        panic.evaluate();
        panic.commit();
        INFO("drain tick " << t);
        CHECK(panic.step() == 2u);
        CHECK_FALSE(panic.is_done());
        CHECK_FALSE(panic.drain_timed_out());
        CHECK_FALSE(fx.stats.panic_drain_timeout);
    }

    // Drain tick MAX_DRAIN_CYCLES: the escape hatch fires. step -> 3,
    // drain_timed_out latched, panic_drain_timeout mirrored into Stats by
    // commit(). The FSM has NOT yet reached done (done_ is set by the step-3
    // evaluate, which runs next tick).
    panic.seed_next();
    panic.evaluate();
    panic.commit();
    CHECK(panic.step() == 3u);
    CHECK(panic.drain_timed_out());          // the D9 flag
    CHECK(fx.stats.panic_drain_timeout);     // the D9 stat, mirrored in commit()
    CHECK_FALSE(panic.is_done());

    // The next tick executes step 3: halt (done, warps staged inactive).
    panic.seed_next();
    panic.evaluate();
    panic.commit();
    CHECK(panic.is_done());
    CHECK(panic.drain_timed_out());          // stays latched through halt
    CHECK(fx.stats.panic_drain_timeout);
    // Step 3 stages warps inactive; commit the WarpStates (as TimingModel's
    // panic branch does) before reading the committed active bit.
    for (auto& w : fx.warps) w.commit();
    for (auto& w : fx.warps) {
        CHECK_FALSE(w.active_.current());
    }

    // The latched diagnostics are preserved across the whole timeout drain.
    CHECK(panic.panic_warp() == 0u);
    CHECK(panic.panic_pc() == 0x10u);
    CHECK(panic.panic_cause() == 0x101u);
}

// ===========================================================================
// Test 2 — Negative control: a normally-drained panic leaves BOTH the flag and
// the stat FALSE (§4.8.1 step 5 "A clean drain leaves the flag and stat
// false."). drained_query reports drained immediately, so the drain step exits
// on cycle 1 via the clean path — the escape hatch never arms.
TEST_CASE("Panic: a cleanly-drained panic leaves drain_timed_out and the stat false",
          "[panic][drain_timeout][d9]") {
    Fixture fx(2);
    PanicController panic(2, fx.warps.data(), fx.model, fx.stats);

    // Units report drained from the first drain evaluate.
    panic.set_drained_query([]() { return true; });

    fx.model.latch_panic(1, 0x40, isa::PANIC_PARTIAL_MASK_OP);
    panic.trigger_functional(1, 0x40, isa::PANIC_PARTIAL_MASK_OP);
    panic.commit();
    REQUIRE(panic.step() == 2u);

    // Tick 1: drain step sees drained==true -> step 3, NO timeout latch.
    panic.seed_next();
    panic.evaluate();
    panic.commit();
    CHECK(panic.step() == 3u);
    CHECK_FALSE(panic.drain_timed_out());
    CHECK_FALSE(fx.stats.panic_drain_timeout);
    CHECK_FALSE(panic.is_done());

    // Tick 2: step 3 -> done. Still no timeout.
    panic.seed_next();
    panic.evaluate();
    panic.commit();
    CHECK(panic.is_done());
    CHECK_FALSE(panic.drain_timed_out());
    CHECK_FALSE(fx.stats.panic_drain_timeout);
    for (auto& w : fx.warps) w.commit();
    for (auto& w : fx.warps) CHECK_FALSE(w.active_.current());
}
