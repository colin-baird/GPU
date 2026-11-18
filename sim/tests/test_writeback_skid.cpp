// Adversarial tests for the fixed-latency units' SKID rank and the REGISTERED
// writeback stall that selects it.
//
// Spec oracle: resources/gpu_architectural_spec.md §4.7 ("Per-unit writeback
// buffer" — the result rank plus the skid rank behind it; "Registered-backward
// writeback stall" — the equation at cycle N, the freeze at N+1, the freeze
// domain, and the port's exemption from it).
//
// THE CONTRACT UNDER TEST.
//   - The stall EQUATION is combinational over registered faces, exactly as
//     every other arbitration term, but it is REGISTERED before it leaves the
//     arbiter: a load preempting a due writeback at cycle N freezes the domain
//     at N+1. The equation has no public accessor — it is observable only as a
//     delta on Stats::fixed_writeback_preempted_cycles during cycle N — and the
//     freeze as current_writeback_stalled() during N+1.
//   - A producer that is not yet frozen can still complete a result during that
//     one-cycle lag, so each fixed unit carries a second rank: on every unfrozen
//     edge the skid rank captures exactly what the result rank's overwrite would
//     have discarded. The arbiter presents the skid rank while the registered
//     stall is high and the result rank while it is low.
//   - Consequently NO issue-to-writeback offset changes and the port schedule
//     under a stall is cycle-for-cycle what it is without one.
//
// ANTI-ORACLE NOTE. The functional model pre-populates every register result,
// so reading a destination register proves nothing here. Every assertion below
// binds to a TIMING or STRUCTURAL surface: the exact cycle a writeback is
// committed, which rank presented it (result_entry() exposes the result rank
// alone, current_has_result() the SELECTED face), the drain-occupancy wire, the
// preempt/frozen counters, and the order and multiplicity of the retired tags.
// A skid built as "hold the result rank until taken" would shift the schedule;
// a skid that copied conditionally would re-present a consumed entry; an
// arbiter that gated its grant on the freeze would stall the port. Each is
// named at the case that catches it.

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
#include "rv32_encode.h"

#include <array>
#include <cstdint>
#include <functional>
#include <optional>
#include <vector>

using namespace gpu_sim;

namespace {

// An ADDI x{rd} <- 1 carrying `tag` in its pc field. The pc rides the
// WritebackEntry untouched, so it is the per-op identity the retirement
// accounting below tracks (destination registers repeat across a long stream;
// tags must not).
DispatchInput make_alu_op(uint8_t rd, uint32_t tag) {
    DispatchInput in;
    in.decoded = Decoder::decode(ADDI(rd, 0, 1));
    in.warp_id = 0;
    in.pc = tag;
    in.trace.warp_id = 0;
    in.trace.pc = tag;
    in.trace.decoded = in.decoded;
    in.trace.results.fill(0);
    return in;
}

// A DIVU whose per-lane dividend is 0 -> one radix-2 iteration per group ->
// K = kDivideLaneGroups * 3 = 24, so the result reaches the completion slot
// long before its reserved-slot deadline and the wide opportunistic window is
// available for the test to steer.
DispatchInput make_short_div(uint8_t rd) {
    DispatchInput in;
    in.decoded.muldiv_op = MulDivOp::DIVU;
    in.decoded.target_unit = ExecUnit::DIVIDE;
    in.decoded.rd = rd;
    in.decoded.has_rd = true;
    in.decoded.raw = 0;
    in.warp_id = 0;
    in.pc = 0;
    in.trace.warp_id = 0;
    in.trace.pc = 0;
    in.trace.div_dividend.fill(0);
    in.trace.results.fill(0xD1D0);
    return in;
}

// An ALUUnit + a variable-latency load source sharing one arbiter. The ALU is
// driven through accept() directly (no operand collector), and self-gates its
// commit() on the arbiter's registered stall exactly as it does in the machine.
struct SkidHarness {
    Stats stats;
    Scoreboard scoreboard;
    WritebackArbiter arbiter{scoreboard, stats};
    ALUUnit alu{stats};
    QueuedWritebackSource load{ExecUnit::LDST};

    SkidHarness() {
        arbiter.add_source(&alu);
        arbiter.add_source(&load);
        alu.set_writeback_arbiter(&arbiter);
        scoreboard.seed_next();
        for (uint8_t r = 1; r < 8; ++r) scoreboard.set_pending(0, r);
        scoreboard.commit();
    }

    // Present one variable-latency load on this cycle. Destination x0, so the
    // scoreboard traffic of the ALU stream stays unambiguous.
    void inject_load() {
        WritebackEntry le;
        le.valid = true;
        le.warp_id = 0;
        le.dest_reg = 0;
        le.source_unit = ExecUnit::LDST;
        load.enqueue(le);
    }
};

// One real cycle of the SM's evaluate/commit sweep for the arbiter + one unit,
// with the arbiter at sweep position #1 as TimingModel wires it.
struct CycleObservation {
    bool frozen = false;              // registered stall consumed this cycle
    bool event = false;               // equation raised this cycle
    std::optional<WritebackEntry> wb; // the committed writeback, if any
};

CycleObservation step_alu(SkidHarness& h, const DispatchInput* accept_op,
                          uint64_t cycle) {
    CycleObservation obs;
    obs.frozen = h.arbiter.current_writeback_stalled();
    h.alu.seed_next();
    if (accept_op != nullptr) h.alu.accept(*accept_op, cycle);
    h.scoreboard.seed_next();
    const uint64_t preempted_before = h.stats.fixed_writeback_preempted_cycles;
    h.arbiter.evaluate();
    obs.event = h.stats.fixed_writeback_preempted_cycles > preempted_before;
    h.alu.evaluate();
    h.arbiter.commit();
    h.alu.commit();
    h.scoreboard.commit();
    obs.wb = h.arbiter.current_committed_entry();
    return obs;
}

// The pc tags of every ALU writeback the arbiter committed, and the cycle each
// landed on. Loads are counted separately.
struct StreamOutcome {
    std::vector<uint32_t> issued;        // tags whose accept actually latched
    std::vector<uint32_t> retired;       // ALU tags committed, in order
    std::vector<uint64_t> retire_cycle;  // parallel to `retired`
    uint64_t ldst_retired = 0;
    uint64_t preempted = 0;
    uint64_t frozen = 0;
};

// Stream ALU ops through the arbiter with a caller-chosen load pattern.
//
// The accept discipline mirrors the operand collector, which is itself a
// freeze-domain member: a frozen cycle holds opcoll's committed output, so the
// unit is presented the SAME op again next cycle and the ALU's own frozen
// commit drops the staged EX0 entry. So the op index advances only after an
// unfrozen cycle, and `issued` records exactly the ops whose accept latched.
// Getting this wrong would fabricate lost work that the machine never loses.
//
// Every cycle asserts the registration relation itself: the freeze the units
// consume is the PREVIOUS cycle's equation and nothing else.
StreamOutcome run_alu_stream(SkidHarness& h, uint32_t cycles,
                             uint32_t ops_to_issue,
                             const std::function<bool(uint64_t)>& load_at) {
    StreamOutcome out;
    uint32_t idx = 0;
    bool prev_event = false;
    for (uint64_t cycle = 0; cycle < cycles; ++cycle) {
        if (load_at(cycle)) h.inject_load();
        DispatchInput op = make_alu_op(/*rd=*/5, /*tag=*/0x1000u + idx);
        const bool issuing = idx < ops_to_issue;
        const CycleObservation obs =
            step_alu(h, issuing ? &op : nullptr, cycle);

        CAPTURE(cycle);
        REQUIRE(obs.frozen == prev_event);
        prev_event = obs.event;
        if (obs.frozen) ++out.frozen;
        if (obs.event) ++out.preempted;
        if (issuing && !obs.frozen) {
            out.issued.push_back(op.pc);
            ++idx;
        }
        if (obs.wb.has_value()) {
            if (obs.wb->source_unit == ExecUnit::ALU) {
                out.retired.push_back(obs.wb->pc);
                out.retire_cycle.push_back(cycle);
            } else {
                ++out.ldst_retired;
            }
        }
    }
    // The trailing equation (if the last cycle raised one) freezes a cycle the
    // loop never ran; every other event is matched by a frozen cycle here.
    REQUIRE(out.frozen == out.preempted - (prev_event ? 1u : 0u));
    return out;
}

}  // namespace

// ===========================================================================
// (a) The preempted entry drains from the skid on the frozen cycle, and the
// successor that matured on that same unfrozen edge drains the cycle after.
// This is the headline schedule claim: cycle-for-cycle identical to what an
// immediate (unregistered) freeze would have produced.
// ===========================================================================

TEST_CASE("Writeback skid: a preempted result drains on the frozen cycle and its "
          "successor on the next",
          "[writeback][skid]") {
    // Two back-to-back ALU ops (the ALU is fully pipelined, one op per cycle).
    // A's result reaches the arbiter at cycle 4, B's at cycle 5.
    //
    // Baseline (idle port): A retires at 4, B at 5.
    // Preempted (one load at cycle 4): the equation fires at 4, the domain
    // freezes at 5. A moves to the skid rank on the SAME edge the result rank
    // takes B, and is presented from there at cycle 5 — a frozen cycle, because
    // the writeback port is outside the freeze domain. B follows at 6 from the
    // result rank. Both schedules are the same sequence shifted by exactly the
    // one cycle the port was actually withheld.
    //
    // FAILS if the skid held the result rank instead of shadowing it (B would
    // be lost or reordered behind A); FAILS if the arbiter gated tiers 2-4 on
    // the freeze (A would slip to cycle 6 and B to 7); FAILS if the skid were
    // presented while unfrozen (A would retire twice).
    const DispatchInput a = make_alu_op(/*rd=*/5, /*tag=*/0xA1);
    const DispatchInput b = make_alu_op(/*rd=*/6, /*tag=*/0xB2);

    std::vector<uint32_t> base_tags;
    std::vector<uint64_t> base_cycles;
    {
        SkidHarness h;
        for (uint64_t c = 0; c < 8; ++c) {
            const DispatchInput* op = (c == 0) ? &a : (c == 1 ? &b : nullptr);
            const CycleObservation obs = step_alu(h, op, c);
            REQUIRE_FALSE(obs.frozen);
            if (obs.wb.has_value()) {
                base_tags.push_back(obs.wb->pc);
                base_cycles.push_back(c);
            }
        }
        REQUIRE(base_tags == std::vector<uint32_t>{0xA1u, 0xB2u});
        REQUIRE(base_cycles == std::vector<uint64_t>{4u, 5u});
        REQUIRE(h.stats.fixed_writeback_preempted_cycles == 0);
        REQUIRE(h.stats.writeback_frozen_cycles == 0);
    }

    SkidHarness h;
    std::vector<uint32_t> tags;
    std::vector<uint64_t> cycles;
    uint64_t ldst_cycle = 0;
    for (uint64_t c = 0; c < 8; ++c) {
        if (c == 4) h.inject_load();  // the one preempting load
        const DispatchInput* op = (c == 0) ? &a : (c == 1 ? &b : nullptr);

        // Ranks observed at the top of the cycle, before anything runs.
        CAPTURE(c);
        if (c == 4) {
            // Cycle 4: the result rank carries A and is the selected face —
            // the freeze has not landed yet.
            REQUIRE_FALSE(h.arbiter.current_writeback_stalled());
            REQUIRE(h.alu.result_entry() != nullptr);
            REQUIRE(h.alu.result_entry()->pc == 0xA1u);
            REQUIRE(h.alu.current_has_result());
        }
        if (c == 5) {
            // Cycle 5: frozen. The result rank has already advanced to B, so
            // the entry the arbiter sees can only be coming from the skid.
            REQUIRE(h.arbiter.current_writeback_stalled());
            REQUIRE(h.alu.result_entry() != nullptr);
            REQUIRE(h.alu.result_entry()->pc == 0xB2u);
            REQUIRE(h.alu.current_has_result());
        }
        if (c == 6) {
            // Cycle 6: thawed, and the result rank still holds B (the frozen
            // edge held it there) — now it is the selected face again.
            REQUIRE_FALSE(h.arbiter.current_writeback_stalled());
            REQUIRE(h.alu.result_entry() != nullptr);
            REQUIRE(h.alu.result_entry()->pc == 0xB2u);
        }

        const CycleObservation obs = step_alu(h, op, c);
        REQUIRE(obs.event == (c == 4));
        if (obs.wb.has_value()) {
            if (obs.wb->source_unit == ExecUnit::ALU) {
                tags.push_back(obs.wb->pc);
                cycles.push_back(c);
            } else {
                ldst_cycle = c;
            }
        }
    }

    REQUIRE(ldst_cycle == 4u);                                  // load took cycle 4
    REQUIRE(tags == std::vector<uint32_t>{0xA1u, 0xB2u});       // order preserved
    REQUIRE(cycles == std::vector<uint64_t>{5u, 6u});           // each shifted by 1
    REQUIRE(cycles[0] == base_cycles[0] + 1);
    REQUIRE(cycles[1] == base_cycles[1] + 1);
    REQUIRE(h.stats.fixed_writeback_preempted_cycles == 1);
    REQUIRE(h.stats.writeback_frozen_cycles == 1);
    // Both destinations retired exactly once.
    REQUIRE_FALSE(h.scoreboard.current_pending(0, 5));
    REQUIRE_FALSE(h.scoreboard.current_pending(0, 6));
}

// ===========================================================================
// (b) A stale skid copy — of a result that already retired — is never
// presented. The skid is staged UNCONDITIONALLY, so a cycle whose result rank
// is empty overwrites the shadow with an invalid entry; that is precisely what
// keeps a consumed entry from coming back.
// ===========================================================================

TEST_CASE("Writeback skid: a stale skid copy is never presented on a later frozen cycle",
          "[writeback][skid]") {
    // One ALU op retires on an idle port at cycle 4. On that same edge the skid
    // rank captures the (already consumed) entry — the drain-occupancy wire
    // shows it at cycle 5 — but the next unfrozen edge overwrites the shadow
    // with the empty result rank. A freeze forced at cycle 6 (its equation
    // raised at 5 by an unrelated fixed unit losing to a load) must therefore
    // find NOTHING on the ALU's selected face.
    //
    // The spec's own argument for why the dangerous window is unreachable:
    // consuming the result rank at cycle w implies no LDST-typed source took
    // the port at w, so the equation is false at w and the freeze is low at
    // w+1. This case pins the mechanism that makes the argument hold anyway —
    // the unconditional copy — one cycle later, where a freeze IS reachable.
    //
    // FAILS if the skid copy were guarded on `result_rank.valid` (the stale A
    // would survive into cycle 6 and retire a second time).
    SkidHarness h;
    QueuedWritebackSource trigger(ExecUnit::MULTIPLY);
    h.arbiter.add_source(&trigger);

    const DispatchInput a = make_alu_op(/*rd=*/5, /*tag=*/0xA1);

    int alu_writebacks = 0;
    for (uint64_t c = 0; c < 10; ++c) {
        if (c == 5) {
            // An unrelated fixed unit preempted by a load: the equation fires
            // at 5, so the domain is frozen at 6.
            WritebackEntry te;
            te.valid = true;
            te.warp_id = 0;
            te.dest_reg = 7;
            te.source_unit = ExecUnit::MULTIPLY;
            trigger.enqueue(te);
            h.inject_load();
        }

        CAPTURE(c);
        if (c == 4) {
            // The result rank carries A and is about to be consumed.
            REQUIRE(h.alu.current_has_result());
            REQUIRE(h.alu.result_entry() != nullptr);
        }
        if (c == 5) {
            // A retired last cycle. The result rank is empty, but the skid
            // still shadows the consumed entry — visible only on the
            // drain-occupancy wire, never on the selected face (this cycle is
            // not frozen, and by construction it cannot be).
            REQUIRE_FALSE(h.arbiter.current_writeback_stalled());
            REQUIRE(h.alu.result_entry() == nullptr);
            REQUIRE(h.alu.current_busy());
            REQUIRE_FALSE(h.alu.current_has_result());
        }
        if (c == 6) {
            // Frozen — the cycle on which the skid rank IS the selected face.
            // The unconditional copy has already cleared the stale shadow.
            REQUIRE(h.arbiter.current_writeback_stalled());
            REQUIRE_FALSE(h.alu.current_has_result());
            REQUIRE_FALSE(h.alu.current_busy());
        }

        const CycleObservation obs = step_alu(h, c == 0 ? &a : nullptr, c);
        if (obs.wb.has_value() && obs.wb->source_unit == ExecUnit::ALU) {
            ++alu_writebacks;
            REQUIRE(obs.wb->pc == 0xA1u);
            REQUIRE(c == 4u);
        }
    }

    REQUIRE(alu_writebacks == 1);  // exactly once, never re-presented
    REQUIRE(h.stats.fixed_writeback_preempted_cycles == 1);
    REQUIRE(h.stats.writeback_frozen_cycles == 1);
}

// ===========================================================================
// (c) The drain-occupancy wire covers the skid rank: a unit whose result rank
// is empty but whose skid still carries a preempted entry is NOT drained.
// ===========================================================================

TEST_CASE("Writeback skid: current_busy covers a unit holding a result only on the skid",
          "[writeback][skid]") {
    // A single ALU op is preempted at cycle 4. On that edge the result rank is
    // overwritten with "no result" (no successor is in flight) and the skid
    // takes the preempted entry. At cycle 5 the unit therefore holds live,
    // undrained work in the skid rank alone: result_entry() (the result rank)
    // is null while current_has_result() (the SELECTED face) is true and
    // current_busy() reports the unit as occupied.
    //
    // This is what the panic-drain query reads (TimingModel::
    // execution_units_drained): a busy wire that ignored the skid would call
    // the machine drained with a preempted warp result still in flight.
    //
    // FAILS if current_busy() omitted the skid arm; FAILS if the skid were not
    // presented while frozen (current_has_result() would be false and the
    // result would never retire).
    SkidHarness h;
    const DispatchInput a = make_alu_op(/*rd=*/5, /*tag=*/0xA1);

    std::optional<uint64_t> retire_cycle;
    for (uint64_t c = 0; c < 8; ++c) {
        if (c == 4) h.inject_load();

        CAPTURE(c);
        if (c == 5) {
            REQUIRE(h.arbiter.current_writeback_stalled());
            REQUIRE(h.alu.result_entry() == nullptr);  // result rank empty
            REQUIRE(h.alu.current_has_result());       // skid is the selected face
            REQUIRE(h.alu.current_busy());             // and it counts as occupancy
        }
        if (c == 6) {
            // Drained on the frozen cycle; the next unfrozen edge clears the
            // shadow, so the unit reports itself free again.
            REQUIRE_FALSE(h.alu.current_has_result());
        }

        const CycleObservation obs = step_alu(h, c == 0 ? &a : nullptr, c);
        if (obs.wb.has_value() && obs.wb->source_unit == ExecUnit::ALU) {
            REQUIRE_FALSE(retire_cycle.has_value());
            retire_cycle = c;
        }
    }
    REQUIRE(retire_cycle.has_value());
    REQUIRE(*retire_cycle == 5u);  // on the frozen cycle, from the skid
    REQUIRE_FALSE(h.alu.current_busy());
}

// ===========================================================================
// (d) Randomized LDST/fixed traffic. One frozen cycle per arbitration event,
// and every ALU result retires exactly once, in order.
// ===========================================================================

TEST_CASE("Writeback skid: randomized load traffic loses and duplicates nothing; "
          "frozen cycles == preempt events",
          "[writeback][skid]") {
    // The ALU produces a result every unfrozen cycle while a gather-style
    // source presents on pseudo-random cycles. Several seeds and several load
    // densities, including one dense enough to saturate the port for long
    // stretches. Each ALU op carries a unique tag; the retirement sequence must
    // be exactly the issue sequence — no tag missing, no tag twice, no
    // reordering — and every arbitration event must be matched by exactly one
    // frozen cycle.
    //
    // FAILS if a second maturation could overwrite a preempted entry (tags
    // would go missing); FAILS if a skid entry could be presented twice
    // (duplicates); FAILS if the freeze were raised or consumed on the wrong
    // cycle (the per-cycle registration REQUIRE inside run_alu_stream).
    struct Arm { uint32_t seed; uint32_t density; };
    const std::array<Arm, 6> arms{{{1u, 2u}, {1u, 5u}, {7u, 3u},
                                   {12345u, 2u}, {99u, 7u}, {2026u, 4u}}};

    for (const Arm& arm : arms) {
        CAPTURE(arm.seed, arm.density);
        SkidHarness h;
        // A deterministic LCG so a failure is reproducible from the seed alone.
        uint32_t rng = arm.seed;
        auto load_at = [&](uint64_t cycle) {
            rng = rng * 1664525u + 1013904223u;
            // No loads in the tail, so the pipeline can drain and the last
            // event's freeze is observed inside the window.
            if (cycle >= 96) return false;
            return ((rng >> 16) % arm.density) == 0u;
        };

        const StreamOutcome out =
            run_alu_stream(h, /*cycles=*/128, /*ops_to_issue=*/60, load_at);

        REQUIRE(out.issued.size() == 60u);
        // Nothing lost, nothing duplicated, nothing reordered.
        REQUIRE(out.retired == out.issued);
        // Every event matched by exactly one frozen cycle (the tail carries no
        // loads, so no event straddles the end of the window).
        REQUIRE(out.frozen == out.preempted);
        REQUIRE(h.stats.writeback_frozen_cycles == out.frozen);
        REQUIRE(h.stats.fixed_writeback_preempted_cycles == out.preempted);
        // The arm has to actually exercise the mechanism.
        REQUIRE(out.preempted > 0u);
        REQUIRE(out.ldst_retired > 0u);
        // The unit is fully drained at the end: no rank still holding work.
        REQUIRE_FALSE(h.alu.current_has_result());
        REQUIRE_FALSE(h.alu.current_busy());
    }
}

// ===========================================================================
// (e) The alternating stall / no-stall / stall pattern, explicitly. This is the
// shape the shims' consume-once argument turns on, and the one real workloads
// produce (the fused attention-head kernel).
// ===========================================================================

TEST_CASE("Writeback skid: alternating preempt-idle-preempt retires every packet once",
          "[writeback][skid]") {
    // Loads at cycles 4 and 6 only, against a continuously producing ALU:
    //   cycle 4  equation (result rank A preempted)          -> load retires
    //   cycle 5  FROZEN, port free -> A retires from the skid
    //   cycle 6  thawed; result rank B preempted, equation   -> load retires
    //   cycle 7  FROZEN, port free -> B retires from the skid
    //   cycle 8  thawed -> C retires from the result rank
    // The freeze toggles 0-1-0-1-0 while the equation toggles 1-0-1-0; a design
    // that latched the freeze level (rather than registering the pulse) would
    // stay frozen through cycle 6 and never raise the second event.
    //
    // FAILS if the second preempt overwrote the still-live skid (A or B lost);
    // FAILS if the freeze failed to de-assert on cycle 6 (the second event
    // would never fire and the counters would read 1, not 2).
    SkidHarness h;
    auto load_at = [](uint64_t cycle) { return cycle == 4 || cycle == 6; };
    const StreamOutcome out =
        run_alu_stream(h, /*cycles=*/24, /*ops_to_issue=*/8, load_at);

    REQUIRE(out.preempted == 2u);
    REQUIRE(out.frozen == 2u);
    REQUIRE(out.ldst_retired == 2u);
    REQUIRE(out.issued.size() == 8u);
    REQUIRE(out.retired == out.issued);  // every packet exactly once, in order

    // Cycle-exact port schedule: the first three ALU results land on 5, 7, 8.
    REQUIRE(out.retire_cycle.size() >= 3u);
    REQUIRE(out.retire_cycle[0] == 5u);
    REQUIRE(out.retire_cycle[1] == 7u);
    REQUIRE(out.retire_cycle[2] == 8u);
}

// ===========================================================================
// (f) The one coincidence the bitmap does not exclude: a fixed entry held on a
// skid rank beside a divide that came due during the lag cycle. Legal ONLY
// while the registered stall is high; the existing lattice resolves it with no
// new rule.
// ===========================================================================

TEST_CASE("Writeback skid: a held fixed result and a due divide coincide only while "
          "frozen; fixed drains first",
          "[writeback][skid][divide]") {
    // Construction. The divide's reserved-slot deadline is expressed in LOGICAL
    // time — its own clock advances once per unfrozen commit — so the deadline
    // cycle is measured first on a divide driven in isolation, then reproduced
    // one commit short. The composed run then lands the maturation exactly in
    // the lag cycle:
    //   cycle N    ALU result present, divide buffered but NOT due, a load
    //              takes the port -> equation fires. (A due divide here would
    //              be a bitmap violation and is separately asserted absent.)
    //   cycle N+1  FROZEN. The ALU's entry is on the skid rank and the divide
    //              is now due — the coincidence. Lattice order is unchanged:
    //              fixed over divide, so the ALU drains here.
    //   cycle N+2  thawed. The ALU's result rank is empty (that cycle is the
    //              divide's own logical slot), so the divide drains RESERVED.
    //
    // The arbiter carries this as a live assertion — a selected fixed face
    // beside a due divide is admitted only while the registered stall is high.
    // Release builds compile asserts out, so the structural claims are asserted
    // here directly as well; an assertions-enabled build exercises the arbiter's
    // own check on the same schedule.
    //
    // FAILS if the fixed/due-divide coincidence were resolved divide-first (the
    // divide would take cycle N+1 and the held ALU entry cycle N+2); FAILS if
    // the arbiter gated tier 2 or tier 3 on the freeze (nothing would drain on
    // N+1 and the pair would slip); FAILS if the divide's slot clear were gated
    // by the freeze (it would drain twice).

    // How many isolated commits until the buffered result reports due.
    uint32_t steps_to_due = 0;
    {
        Stats probe_stats;
        DivideUnit probe(probe_stats);
        probe.accept(make_short_div(/*rd=*/9), /*cycle=*/0);
        probe.commit();
        while (!probe.current_writeback_due()) {
            probe.seed_next();
            probe.evaluate();
            probe.commit();
            ++steps_to_due;
            REQUIRE(steps_to_due < 400u);
        }
        REQUIRE(probe.current_has_result());
    }
    REQUIRE(steps_to_due > 4u);

    SkidHarness h;
    DivideUnit div(h.stats);
    h.arbiter.add_source(&div);
    div.set_writeback_arbiter(&h.arbiter);
    h.scoreboard.seed_next();
    h.scoreboard.set_pending(0, 9);
    h.scoreboard.commit();

    // Buffer the divide result and stop ONE commit short of its deadline, with
    // the arbiter idle throughout (so no opportunistic drain can fire).
    div.accept(make_short_div(/*rd=*/9), /*cycle=*/0);
    div.commit();
    for (uint32_t k = 0; k < steps_to_due - 1; ++k) {
        div.seed_next();
        div.evaluate();
        div.commit();
    }
    REQUIRE(div.current_has_result());
    REQUIRE_FALSE(div.current_writeback_due());

    // Bring the ALU's single result to the face: the accepted op traverses
    // EX0/EX1/EX2/EX3, producing its result on the fourth evaluate/commit.
    const DispatchInput a = make_alu_op(/*rd=*/5, /*tag=*/0xA1);
    h.alu.seed_next();
    h.alu.accept(a, /*cycle=*/0);
    for (int k = 0; k < 4; ++k) {
        h.alu.evaluate();
        h.alu.commit();
    }
    REQUIRE(h.alu.current_has_result());

    auto composed_step = [&]() {
        h.alu.seed_next();
        div.seed_next();
        h.scoreboard.seed_next();
        h.arbiter.evaluate();
        h.alu.evaluate();
        div.evaluate();
        h.arbiter.commit();
        h.alu.commit();
        div.commit();
        h.scoreboard.commit();
        return h.arbiter.current_committed_entry();
    };

    // ---- Cycle N: the equation. The coincidence must NOT exist yet ---------
    REQUIRE_FALSE(h.arbiter.current_writeback_stalled());
    REQUIRE(h.alu.current_has_result());
    REQUIRE_FALSE(div.current_writeback_due());  // a due divide here is illegal
    h.inject_load();
    auto wb = composed_step();
    REQUIRE(wb.has_value());
    REQUIRE(wb->source_unit == ExecUnit::LDST);
    REQUIRE(h.stats.fixed_writeback_preempted_cycles == 1);

    // ---- Cycle N+1: FROZEN, and the coincidence is live -------------------
    REQUIRE(h.arbiter.current_writeback_stalled());
    REQUIRE(h.alu.result_entry() == nullptr);   // the result rank is empty...
    REQUIRE(h.alu.current_has_result());        // ...the skid is the selected face
    REQUIRE(div.current_writeback_due());       // and the divide came due in the lag
    wb = composed_step();
    REQUIRE(wb.has_value());
    REQUIRE(wb->source_unit == ExecUnit::ALU);  // fixed over divide, unchanged
    REQUIRE(wb->pc == 0xA1u);
    REQUIRE(div.current_has_result());          // the divide is still waiting
    REQUIRE(h.stats.divide_reserved_drain_count == 0);

    // ---- Cycle N+2: thawed; the divide takes its own logical slot ----------
    REQUIRE_FALSE(h.arbiter.current_writeback_stalled());
    REQUIRE_FALSE(h.alu.current_has_result());  // no fixed face contends
    wb = composed_step();
    REQUIRE(wb.has_value());
    REQUIRE(wb->source_unit == ExecUnit::DIVIDE);
    REQUIRE(h.stats.divide_reserved_drain_count == 1);
    REQUIRE(h.stats.divide_opportunistic_drain_count == 0);
    REQUIRE_FALSE(div.current_has_result());    // slot cleared on the grant
    // The grant has registered into the arbiter's committed entry; its
    // scoreboard clear is staged from that rank at the next evaluate (spec
    // sec 4.7, sec 8), so r9 still reads pending on the grant cycle.
    REQUIRE(h.scoreboard.current_pending(0, 9));

    // ---- Cycle N+3: nothing re-presents; the divide's clear lands ---------
    wb = composed_step();
    REQUIRE_FALSE(wb.has_value());
    REQUIRE_FALSE(h.scoreboard.current_pending(0, 9));
    REQUIRE(h.stats.divide_reserved_drain_count == 1);
    REQUIRE(h.stats.fixed_writeback_preempted_cycles == 1);
    REQUIRE(h.stats.writeback_frozen_cycles == 1);
}
