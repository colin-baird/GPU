// Adversarial tests for the scoreboard's UN-GATED commit — the state block's
// posture with respect to the global writeback-stall freeze.
//
// Spec oracle: gpu_architectural_spec.md §8 ("The scoreboard commits un-gated
// — it is outside the writeback-stall freeze"), §4.6.1 ("TENSOR is a canonical
// frozen unit ... The completion's counter decrement is the one thing outside
// that freeze"), §5.2.1 (the `x0` drop), §4.3 (the per-warp memory gate reads
// the counter, both decrements REGISTERED), §4.7 (the stall itself);
// timing_discipline.md rows 8 / 22 / 28.
//
// The contract has three parts and each one is a separate way to get it wrong:
//
//   (a) DELIVERY IS NOT DEFERRED. A completion whose cycle happens to be
//       writeback-stalled still delivers its per-warp counter decrement on
//       THAT cycle, so the scheduler sees the freed budget at +1 — the same
//       +1 it would have seen with no stall at all. Gating the decrement with
//       the unit's own freeze pushes it to the unfreeze and costs a cycle.
//
//   (b) DELIVERY IS EXACTLY ONCE. A stalled cycle re-evaluates identically:
//       the unit's ungated evaluate() re-derives the SAME completion on every
//       frozen re-evaluation of one logical cycle. Delivering per stalled
//       cycle rather than per completion under-counts the outstanding ops and
//       releases a `TWAIT` early.
//
//   (c) ONLY THE COUNTER CROSSES. Everything else about the completion — the
//       FIFO pop, the retirement statistic — stays inside the freeze, because
//       §4.6.1 keeps TENSOR a canonical frozen unit.
//
// A test that watched a register value could not see any of this: the
// functional model has already written every architectural result before the
// timing model exposes it. These tests watch committed scoreboard counters,
// the scheduler's own issue decisions, and the arbiter's registered stall.
//
// The stall is REGISTERED (§4.7): the arbitration event at cycle N freezes the
// domain at cycle N+1. Every harness below therefore takes the EVENT cycle as
// its argument and mirrors the register rank itself, so the frozen cycle each
// expectation sits on is bound by an explicit assertion rather than assumed.

#include "catch.hpp"

#include "gpu_sim/decoder.h"
#include "gpu_sim/functional/functional_model.h"
#include "gpu_sim/isa.h"
#include "gpu_sim/stats.h"
#include "gpu_sim/timing/branch_shadow_tracker.h"
#include "gpu_sim/timing/execution_unit.h"
#include "gpu_sim/timing/load_gather_buffer.h"
#include "gpu_sim/timing/scoreboard.h"
#include "gpu_sim/timing/tensor_unit.h"
#include "gpu_sim/timing/warp_scheduler.h"
#include "gpu_sim/timing/warp_state.h"
#include "gpu_sim/timing/writeback_arbiter.h"
#include "queued_writeback_source.h"
#include "rv32_encode.h"

#include <array>
#include <cstdint>
#include <memory>
#include <vector>

using namespace gpu_sim;

namespace {

constexpr uint32_t kArrayDim = 16;
constexpr uint32_t kTensorFifoDepth = 4;
constexpr uint32_t kSmemBanks = 32;
constexpr WarpId kWarp = 2;
// Generous ceiling on the cold-start + in-array latency of a TMMA pair; the
// completion cycle is DISCOVERED rather than hardcoded, so this only has to
// be large enough to contain it.
constexpr uint64_t kCycleBudget = 400;

// TWAIT imm12 = 0 — the full producer-side drain (spec §4.3, §8). The parked
// warp it produces is the natural observer of the counter's visibility.
uint32_t encode_twait_full_drain() {
    return i_type(0, 0, isa::FUNCT3_TWAIT, 0, isa::OP_TENSOR);
}

// A writeback-stall source built from the arbiter's own priority lattice
// (§4.7): a load takes the GPRF port while a due fixed-latency writeback must
// hold. Both entries name `x0`, so the arbiter's commit clears no pending bit
// and the harness perturbs nothing but the freeze.
struct StallSource {
    Scoreboard& scoreboard;
    Stats& stats;
    WritebackArbiter arbiter;
    QueuedWritebackSource load_src{ExecUnit::LDST};
    QueuedWritebackSource fixed_src{ExecUnit::ALU};
    // The freeze the CURRENT cycle holds on. The stall is registered, so this
    // mirrors the arbitration equation of the PREVIOUS cycle; latch() advances
    // the mirror at the arbiter's commit.
    bool frozen = false;
    bool collided = false;

    StallSource(Scoreboard& sb, Stats& st)
        : scoreboard(sb), stats(st), arbiter(sb, st) {
        // Registration order is the arbiter's LDST tie-break and, here, the
        // reason the load is the port winner and the fixed unit the loser.
        arbiter.add_source(&load_src);
        arbiter.add_source(&fixed_src);
    }

    // Arms the sources so this cycle's arbiter.evaluate() does (or does not)
    // raise the stall EQUATION. The freeze it registers lands on the NEXT
    // cycle. The displaced fixed writeback is NOT consumed on the collision
    // cycle, so it is re-armed only when it has drained.
    void arm(bool collide) {
        collided = collide;
        if (!collide) return;
        if (fixed_src.queue_depth() == 0) {
            WritebackEntry fixed;
            fixed.valid = true;
            fixed.dest_reg = 0;
            fixed.source_unit = ExecUnit::ALU;
            fixed_src.enqueue(fixed);
        }
        WritebackEntry load;
        load.valid = true;
        load.dest_reg = 0;
        load.source_unit = ExecUnit::LDST;
        load_src.enqueue(load);
    }

    // Advance the mirrored register rank. Call once per cycle, right after the
    // arbiter's commit.
    void latch() {
        frozen = collided;
        collided = false;
    }
};

// Per-cycle observation of the tensor completion path.
struct TensorCycleRecord {
    uint64_t cycle = 0;
    bool stalled = false;
    uint32_t outstanding_tensor = 0;
    uint64_t mma_count = 0;
    uint32_t fifo_size = 0;
};

// Runs two TMMAs through a real TensorUnit with the scoreboard pre-loaded to
// match (§8: the scheduler increments at issue; this fixture stands in for
// that issue). `stall_from` / `stall_len` name the window of FROZEN cycles,
// counted in this unit's own cycle numbering (cycle 1 is the first
// evaluate/commit pair after accept). Because the stall is registered, the
// collision that freezes cycle c is raised on cycle c-1, so the window must
// open at cycle 2 or later.
std::vector<TensorCycleRecord> run_tensor(uint64_t stall_from, uint64_t stall_len,
                                          uint64_t stop_after_completions) {
    Stats stats;
    Scoreboard scoreboard;
    StallSource stall(scoreboard, stats);
    TensorUnit tensor(kArrayDim, kTensorFifoDepth, stats, kSmemBanks);
    tensor.set_scoreboard(&scoreboard);
    tensor.set_writeback_arbiter(&stall.arbiter);

    scoreboard.seed_next();
    scoreboard.increment_outstanding_tensor(kWarp);
    scoreboard.increment_outstanding_tensor(kWarp);
    scoreboard.commit();

    DispatchInput input;
    input.decoded.type = InstructionType::TMMA;
    input.warp_id = kWarp;
    tensor.accept(input, 0);
    tensor.commit();
    tensor.accept(input, 0);
    tensor.commit();

    std::vector<TensorCycleRecord> history;
    for (uint64_t cycle = 1; cycle <= kCycleBudget; ++cycle) {
        // Raise the collision one cycle ahead of the frozen cycle it produces.
        const bool collide = stall_len > 0 && cycle + 1 >= stall_from &&
                             cycle + 1 < stall_from + stall_len;
        const bool stalled = stall_len > 0 && cycle >= stall_from &&
                             cycle < stall_from + stall_len;
        stall.arm(collide);
        // The mirrored register rank must agree with the requested window.
        REQUIRE(stall.frozen == stalled);

        scoreboard.seed_next();
        tensor.seed_next();
        // The registered stall carries the PREVIOUS cycle's equation; this is
        // the cycle the freeze domain holds on.
        stall.arbiter.evaluate();
        REQUIRE(stall.arbiter.current_writeback_stalled() == stalled);
        tensor.evaluate();
        tensor.commit();
        stall.arbiter.commit();
        stall.latch();
        scoreboard.commit();

        TensorCycleRecord rec;
        rec.cycle = cycle;
        rec.stalled = stalled;
        rec.outstanding_tensor = scoreboard.current_outstanding_tensor(kWarp);
        rec.mma_count = stats.tensor_mma_count;
        rec.fifo_size = tensor.current_fifo_size();
        history.push_back(rec);
        if (rec.mma_count >= stop_after_completions) break;
    }
    return history;
}

// The cycle on which the counter first drops, i.e. the cycle the first
// completion's decrement was delivered.
uint64_t first_decrement_cycle(const std::vector<TensorCycleRecord>& h) {
    for (const auto& rec : h) {
        if (rec.outstanding_tensor < 2) return rec.cycle;
    }
    return 0;
}

}  // namespace

// ---------------------------------------------------------------------------
// (a) + (b) + (c) on the TENSOR completion, in one directed scenario.
// ---------------------------------------------------------------------------

TEST_CASE("TensorUnit: a completion coincident with a writeback stall delivers its "
          "outstanding-tensor decrement on that cycle, exactly once, while the "
          "FIFO pop stays frozen",
          "[timing][tensor][scoreboard]") {
    // Reference pass: no stall anywhere. The completion's decrement and its
    // FIFO pop are the same event, so they land together.
    const std::vector<TensorCycleRecord> clean =
        run_tensor(/*stall_from=*/0, /*stall_len=*/0, /*stop_after_completions=*/1);
    const uint64_t completion_cycle = first_decrement_cycle(clean);
    REQUIRE(completion_cycle > 1);
    REQUIRE(clean.back().cycle == completion_cycle);
    REQUIRE(clean.back().outstanding_tensor == 1);
    REQUIRE(clean.back().mma_count == 1);
    REQUIRE(clean.back().fifo_size == 1);

    // Stalled pass: the stall window opens exactly on the completion cycle and
    // spans three cycles. The unit's own evaluate() is ungated, so it
    // re-derives the same completion on each of the three; only the once-only
    // latch keeps the delivery singular.
    constexpr uint64_t kStallLen = 3;
    const std::vector<TensorCycleRecord> stalled =
        run_tensor(completion_cycle, kStallLen, /*stop_after_completions=*/1);

    // Every cycle before the window is identical to the clean pass — the
    // window is the only perturbation.
    for (uint64_t i = 0; i + 1 < completion_cycle; ++i) {
        INFO("cycle " << stalled[i].cycle);
        REQUIRE(stalled[i].outstanding_tensor == 2);
        REQUIRE(stalled[i].mma_count == 0);
    }

    // The completion cycle, stalled. §8: the decrement lands here, not at the
    // unfreeze. §4.6.1: nothing else about the completion does — the FIFO
    // still holds both ops and no retirement has been counted.
    const TensorCycleRecord& at_completion = stalled[completion_cycle - 1];
    REQUIRE(at_completion.cycle == completion_cycle);
    REQUIRE(at_completion.stalled);
    REQUIRE(at_completion.outstanding_tensor == 1);
    REQUIRE(at_completion.mma_count == 0);
    REQUIRE(at_completion.fifo_size == 2);

    // The rest of the window. A delivery per stalled cycle would drive the
    // counter to 0 here and release a `TWAIT 1` that still has an op in
    // flight; the counter must not move.
    for (uint64_t c = completion_cycle + 1; c < completion_cycle + kStallLen; ++c) {
        const TensorCycleRecord& rec = stalled[c - 1];
        INFO("stalled cycle " << rec.cycle);
        REQUIRE(rec.stalled);
        REQUIRE(rec.outstanding_tensor == 1);
        REQUIRE(rec.mma_count == 0);
        REQUIRE(rec.fifo_size == 2);
    }

    // The unfreeze. The frozen cycle re-evaluates identically and NOW the op
    // retires: the FIFO pops and the statistic counts. The counter does not
    // move again — its delivery was spent inside the window.
    const TensorCycleRecord& at_unfreeze = stalled[completion_cycle + kStallLen - 1];
    REQUIRE_FALSE(at_unfreeze.stalled);
    REQUIRE(at_unfreeze.mma_count == 1);
    REQUIRE(at_unfreeze.fifo_size == 1);
    REQUIRE(at_unfreeze.outstanding_tensor == 1);
}

TEST_CASE("TensorUnit: the once-only completion latch re-arms, so a second "
          "completion after a stall window still delivers its decrement",
          "[timing][tensor][scoreboard]") {
    // The latch that makes the stalled delivery singular is unit state. If it
    // were never re-armed, the FIRST completion would consume the counter
    // decrement for every later one and a warp with a queue of TMEM writes
    // would never drain its counter to zero — the `TWAIT 0` deadlock the
    // whole mechanism exists to avoid.
    const uint64_t completion_cycle = first_decrement_cycle(
        run_tensor(/*stall_from=*/0, /*stall_len=*/0, /*stop_after_completions=*/1));
    REQUIRE(completion_cycle > 1);

    const std::vector<TensorCycleRecord> h =
        run_tensor(completion_cycle, /*stall_len=*/3, /*stop_after_completions=*/2);

    REQUIRE(h.back().mma_count == 2);
    REQUIRE(h.back().outstanding_tensor == 0);
    REQUIRE(h.back().fifo_size == 0);

    // Exactly two decrements over the whole run, and the counter never rises.
    uint32_t decrements = 0;
    uint32_t previous = 2;
    for (const auto& rec : h) {
        INFO("cycle " << rec.cycle);
        REQUIRE(rec.outstanding_tensor <= previous);
        REQUIRE(previous - rec.outstanding_tensor <= 1);
        decrements += previous - rec.outstanding_tensor;
        previous = rec.outstanding_tensor;
    }
    REQUIRE(decrements == 2);
}

// ---------------------------------------------------------------------------
// The scheduler-visible consequence of (a): a stall on the completion cycle
// must not cost the waiting warp a cycle.
// ---------------------------------------------------------------------------

namespace {

// Scheduler + scoreboard + a real TensorUnit + the stall source, wired the way
// TimingModel wires them. Warp 0's only instruction is a full-drain `TWAIT`,
// so its issue cycle IS the cycle the counter became visibly zero.
struct TwaitObserver {
    SimConfig config;
    FunctionalModel func_model;
    Stats stats;
    Scoreboard scoreboard;
    BranchShadowTracker branch_tracker;
    StallSource stall;
    TensorUnit tensor;
    std::vector<WarpState> warps;
    std::unique_ptr<WarpScheduler> scheduler;

    TwaitObserver()
        : config(), func_model(config), stall(scoreboard, stats),
          tensor(kArrayDim, kTensorFifoDepth, stats, kSmemBanks) {
        config.num_warps = 1;
        config.start_pc = 0;
        func_model = FunctionalModel(config);
        tensor.set_scoreboard(&scoreboard);
        tensor.set_writeback_arbiter(&stall.arbiter);

        warps.emplace_back(2);
        warps.back().reset(0);
        scheduler = std::make_unique<WarpScheduler>(
            1, warps.data(), func_model, stats, config.multiply_pipeline_stages);
        scheduler->set_dependencies(&scoreboard, &branch_tracker, nullptr);
        scheduler->set_writeback_arbiter(&stall.arbiter);
        scheduler->set_tensor_unit(&tensor);

        const uint32_t twait = encode_twait_full_drain();
        func_model.instruction_memory().write(0, twait);
        BufferEntry entry;
        entry.decoded = Decoder::decode(twait);
        entry.warp_id = 0;
        entry.pc = 0;
        warps[0].instr_buffer.push(entry);

        scoreboard.seed_next();
        scoreboard.increment_outstanding_tensor(0);
        scoreboard.commit();

        DispatchInput input;
        input.decoded.type = InstructionType::TMMA;
        input.warp_id = 0;
        tensor.accept(input, 0);
        tensor.commit();
    }

    // `collide` raises the arbitration EVENT on this cycle; the freeze it
    // registers lands on the next one. Returns whether THIS cycle was frozen.
    bool run_cycle(bool collide) {
        stall.arm(collide);
        const bool frozen = stall.frozen;
        scoreboard.seed_next();
        scheduler->seed_next();
        tensor.seed_next();
        stall.arbiter.evaluate();
        REQUIRE(stall.arbiter.current_writeback_stalled() == frozen);
        tensor.evaluate();
        scheduler->evaluate();
        scheduler->commit();
        tensor.commit();
        stall.arbiter.commit();
        stall.latch();
        for (auto& w : warps) w.instr_buffer.commit();
        scoreboard.commit();
        return frozen;
    }
};

}  // namespace

TEST_CASE("WarpScheduler: a TWAIT-parked warp issues one cycle after the tensor "
          "completion whether or not that completion cycle is writeback-stalled",
          "[scheduler][tensor][scoreboard][timing]") {
    // §8's clear timing, read through the one gate the outstanding-tensor
    // counter drives: `TWAIT imm` is ineligible while the counter is `> imm`.
    // The counter is REGISTERED and the issue stage judges it in its ELIG rank
    // one cycle before the SELECT rank that acts on the verdict (spec sec 4.3),
    // so a completion on cycle N frees the warp at ELIG N+1 and issues it on
    // N+2. §8 additionally holds that a writeback stall on cycle N does not
    // move that: the scoreboard commits un-gated, so the decrement lands on N
    // regardless, and the scheduler — which is frozen on N and would not have
    // issued there anyway — issues on N+2 exactly as in the unstalled case.
    //
    // Deferring the decrement into the unfreeze would deliver it a cycle later
    // and push the issue to N+3. That is the only difference between the two
    // runs below, and it is a full cycle wide.

    // Reference: no stall. Find the completion and the issue cycle.
    uint64_t clean_issue_cycle = 0;
    uint64_t clean_completion_cycle = 0;
    {
        TwaitObserver obs;
        for (uint64_t cycle = 1; cycle <= kCycleBudget; ++cycle) {
            obs.run_cycle(false);
            if (clean_completion_cycle == 0 &&
                obs.scoreboard.current_outstanding_tensor(0) == 0) {
                clean_completion_cycle = cycle;
            }
            if (obs.stats.total_instructions_issued == 1) {
                clean_issue_cycle = cycle;
                break;
            }
            // The SELECT rank consumes the verdict its ELIG rank registered
            // the cycle before, so the very first cycle carries the reset
            // verdict (no candidate had been judged yet) rather than the gate.
            if (cycle > 1) {
                REQUIRE(obs.scheduler->current_diagnostics()[0]
                        == SchedulerIssueOutcome::AT_TWAIT);
            }
        }
        REQUIRE(clean_completion_cycle > 1);
        REQUIRE(obs.scoreboard.current_outstanding_tensor(0) == 0);
        // Two registered ranks between the counter's commit and the issue.
        REQUIRE(clean_issue_cycle == clean_completion_cycle + 2);
    }

    const uint64_t completion_cycle = clean_completion_cycle;
    // The collision has to be raised on the cycle before the one it freezes.
    REQUIRE(completion_cycle > 1);

    // Frozen: the freeze covers exactly the completion cycle and is released
    // on the next one.
    TwaitObserver obs;
    for (uint64_t cycle = 1; cycle < completion_cycle; ++cycle) {
        // The collision cycle itself is a RUNNING cycle -- the freeze it
        // registers is not felt until the completion cycle.
        const bool frozen = obs.run_cycle(/*collide=*/cycle + 1 == completion_cycle);
        INFO("cycle " << cycle);
        REQUIRE_FALSE(frozen);
        REQUIRE(obs.stats.total_instructions_issued == 0);
        if (cycle > 1) {
            REQUIRE(obs.scheduler->current_diagnostics()[0]
                    == SchedulerIssueOutcome::AT_TWAIT);
        }
        REQUIRE(obs.scoreboard.current_outstanding_tensor(0) == 1);
    }

    // The frozen completion cycle: issue is frozen (nothing issues, and the
    // frozen scan records no fresh diagnostic verdict), but the counter still
    // reaches zero.
    REQUIRE(obs.run_cycle(/*collide=*/false));
    REQUIRE(obs.stats.total_instructions_issued == 0);
    REQUIRE(obs.scoreboard.current_outstanding_tensor(0) == 0);

    // The unfreeze cycle: the ELIG rank reads the committed zero and admits
    // the TWAIT, while the SELECT rank is still consuming the verdict the
    // freeze held.
    REQUIRE_FALSE(obs.run_cycle(/*collide=*/false));
    REQUIRE(obs.stats.total_instructions_issued == 0);
    REQUIRE(obs.scheduler->current_diagnostics()[0]
            == SchedulerIssueOutcome::AT_TWAIT);

    // One cycle later the SELECT rank picks it — the same cycle the clean run
    // issued on, so the freeze cost it nothing.
    REQUIRE_FALSE(obs.run_cycle(/*collide=*/false));
    REQUIRE(obs.stats.total_instructions_issued == 1);
    REQUIRE(completion_cycle + 2 == clean_issue_cycle);
}

// ---------------------------------------------------------------------------
// The gather file's `x0` drop: the LSU peer of the same posture.
// ---------------------------------------------------------------------------

TEST_CASE("LoadGatherBuffer: the x0 drop releases its LSU-outstanding slot on a "
          "writeback-stalled cycle",
          "[gather_buffer][scoreboard][x0][timing]") {
    // §5.2.1's `x0` drop reads the REGISTERED completion level directly in
    // evaluate() and touches no shared resource, so it is one of the two LSU
    // completion events that can genuinely land on a stalled cycle (§8: "both
    // LSU completion events ... land on a stalled cycle exactly as on any
    // other"). Its peer — the writeback release — cannot, but only because the
    // arbiter grants no gather writeback on a cycle it is stalling: the event
    // is absent there, never a delivered one held back.
    //
    // Adding a stall gate to this file would make a warp that dropped an `x0`
    // load carry the spent gather entry against its §4.3 memory budget until
    // the machine unfroze. The counter is pre-loaded to two so a double
    // release is distinguishable from a correct single one.
    Stats stats;
    Scoreboard scoreboard;
    StallSource stall(scoreboard, stats);
    LoadGatherBufferFile file(/*num_warps=*/4, stats);
    file.set_scoreboard(&scoreboard);

    scoreboard.seed_next();
    scoreboard.increment_outstanding_lsu(0);
    scoreboard.increment_outstanding_lsu(0);
    scoreboard.commit();

    // One gather-file cycle in TimingModel's phase order. The file is NOT a
    // frozen stage: it seeds and commits on every cycle, stalled or not.
    // `collide` raises the arbitration event on this cycle; the freeze it
    // registers lands on the next one. Returns whether THIS cycle was frozen.
    auto cycle = [&](bool collide) {
        stall.arm(collide);
        const bool frozen = stall.frozen;
        scoreboard.seed_next();
        file.seed_next();
        stall.arbiter.evaluate();
        REQUIRE(stall.arbiter.current_writeback_stalled() == frozen);
        file.evaluate();
        file.commit();
        stall.arbiter.commit();
        stall.latch();
        scoreboard.commit();
        return frozen;
    };

    // Arm a buffer for a load whose architectural destination is x0. The
    // claim's busy level is REGISTERED, so it takes a cycle to publish.
    file.claim(0, file.current_free_entry(0).value_or(0), /*dest_reg=*/0,
               /*pc=*/0, /*issue_cycle=*/0, /*raw_instruction=*/0);
    file.commit();
    // This cycle raises the collision, so the cycle the drop fires on is the
    // frozen one.
    REQUIRE_FALSE(cycle(/*collide=*/true));
    REQUIRE(file.buffer(0).busy);

    // The load assembles in full — the memory access already happened; only
    // the dead register write is elided.
    std::array<uint32_t, WARP_SIZE> values{};
    for (uint32_t lane = 0; lane < WARP_SIZE; ++lane) values[lane] = lane;
    REQUIRE(file.try_write(0, /*entry=*/0, 0xFFFFFFFFu, values,
                           LoadGatherBufferFile::GatherWriteSource::FILL));
    file.commit();
    REQUIRE(file.buffer(0).busy);
    REQUIRE(scoreboard.current_outstanding_lsu(0) == 2);

    // The completion is now visible, and the cycle it fires on is frozen.
    // The drop must still free the slot and publish its decrement here.
    REQUIRE(cycle(/*collide=*/false));
    REQUIRE(stats.loads_dropped_x0 == 1);
    REQUIRE_FALSE(file.buffer(0).busy);
    REQUIRE_FALSE(file.current_has_result());
    REQUIRE(scoreboard.current_outstanding_lsu(0) == 1);

    // Later cycles publish nothing further -- frozen or running: the drop is
    // an event on the buffer's completion, not a level the freeze re-samples.
    // The first collision below has not registered yet, so that cycle runs;
    // the rest are frozen.
    for (int i = 0; i < 3; ++i) {
        INFO("cycle after the drop, index " << i);
        REQUIRE(cycle(/*collide=*/true) == (i > 0));
        REQUIRE(stats.loads_dropped_x0 == 1);
        REQUIRE(scoreboard.current_outstanding_lsu(0) == 1);
    }
}
