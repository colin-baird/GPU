// Adversarial tests for the §8 "Set pending" rule at the issue stage, and for
// the set/clear PAIRING that the rule's scoped exception depends on.
//
// Spec oracle: gpu_architectural_spec.md §8 ("Set pending (GPRF)",
// "Outstanding-LSU counter", "Clear pending", "Minimum read-after-write
// latency"), §4.3 (the issue-time scoreboard check and the per-warp
// LSU-outstanding gate), §4.7 (only an `x0` destination suppresses a
// writeback presentation).
//
// §8 states the set rule as a conjunction with one scoped exception:
//
//     set pending  <=>  has_rd && rd != 0 && !(fully inactive GLOBAL load)
//
// and it states, in the same breath, WHY the exception is not generalized:
// every other unit's writeback presents at the arbiter regardless of the
// active mask, so its set and its `cmt_*` clear stay paired. Suppressing the
// set for such an op would leave its writeback free to clear a LATER same-`rd`
// writer's bit — a WAW ordering hole. The tests below bind both halves: the
// terms of the conjunction that a live-lane op must satisfy, and the
// set-then-clear pairing whose loss is what the scoping prevents.
//
// Each test observes committed scoreboard state and the scheduler's own issue
// diagnostics, never a register value: the functional model pre-populates
// register results before the timing model exposes them, so an assertion on a
// register would pass with the scoreboard removed entirely.

#include "catch.hpp"

#include "gpu_sim/decoder.h"
#include "gpu_sim/functional/functional_model.h"
#include "gpu_sim/isa.h"
#include "gpu_sim/stats.h"
#include "gpu_sim/timing/branch_shadow_tracker.h"
#include "gpu_sim/timing/execution_unit.h"
#include "gpu_sim/timing/scoreboard.h"
#include "gpu_sim/timing/warp_scheduler.h"
#include "gpu_sim/timing/warp_state.h"
#include "gpu_sim/timing/writeback_arbiter.h"
#include "queued_writeback_source.h"
#include "rv32_encode.h"

#include <cstdint>
#include <memory>
#include <vector>

using namespace gpu_sim;

namespace {

// SHLD rd, rs1, imm — I-type scratchpad load (custom-2, funct3 = FUNCT3_SHW).
// The scratchpad path is the one the §8 exception explicitly does NOT reach.
uint32_t encode_shld(uint32_t rd, uint32_t rs1, int32_t imm) {
    return i_type(imm, rs1, isa::FUNCT3_SHW, rd, isa::OP_SHLD);
}

// Scheduler + scoreboard in isolation, wired the way TimingModel wires them.
// The LdStUnit stays null (the LDST FIFO-occupancy gate then reads an empty
// FIFO) and gather_entries_ stays 0 (the per-warp LSU-outstanding gate is
// disabled), so nothing in this fixture can refuse a memory op for a reason
// other than the one under test.
struct IssueFixture {
    SimConfig config;
    FunctionalModel func_model;
    Stats stats;
    Scoreboard scoreboard;
    BranchShadowTracker branch_tracker;
    std::vector<WarpState> warps;
    std::unique_ptr<WarpScheduler> scheduler;

    explicit IssueFixture(uint32_t num_warps = 1)
        : config(), func_model(config) {
        config.num_warps = num_warps;
        config.start_pc = 0;
        func_model = FunctionalModel(config);
        for (uint32_t w = 0; w < num_warps; ++w) {
            warps.emplace_back(4);
            warps.back().reset(0);
        }
        scheduler = std::make_unique<WarpScheduler>(
            num_warps, warps.data(), func_model, stats,
            config.multiply_pipeline_stages);
        scheduler->set_dependencies(&scoreboard, &branch_tracker, nullptr);
    }

    void load_and_push(uint32_t warp, uint32_t pc, uint32_t raw) {
        func_model.instruction_memory().write(pc / 4, raw);
        BufferEntry entry;
        entry.decoded = Decoder::decode(raw);
        entry.warp_id = warp;
        entry.pc = pc;
        warps[warp].instr_buffer.push(entry);
    }

    // One scheduler cycle in TimingModel's own phase order: seed, evaluate,
    // commit, apply the staged buffer pop, flip the scoreboard last.
    //
    // The issue stage is three ranks deep (spec sec 4.3): a candidate pushed
    // before step k is judged by the ELIG rank at step k, PICKED by the SELECT
    // rank at step k+1 -- where every stage-owned effect lands, the pending-bit
    // set and the LSU-outstanding increment among them -- and published onto
    // the issue face by the ACT rank at step k+2.
    void step() {
        scoreboard.seed_next();
        scheduler->evaluate();
        scheduler->commit();
        for (auto& w : warps) w.instr_buffer.commit();
        scoreboard.commit();
    }

    // True iff NO register of `warp` is pending — the assertion that a set
    // did not land somewhere other than the register under test.
    bool no_pending(uint32_t warp) const {
        for (uint32_t r = 0; r < NUM_REGS; ++r) {
            if (scoreboard.current_pending(warp, r)) return false;
        }
        return true;
    }
};

}  // namespace

// ---------------------------------------------------------------------------
// The conjunction's terms, one op class at a time. Each of these is a live
// arm of the §8 rule AND a mutation gate on the scoped exception: the
// exception's predicate is (LDST-target AND global-path AND zero active
// mask), so dropping any one of its three terms turns one of these ops into a
// wrongly-suppressed set and fails the corresponding test.
// ---------------------------------------------------------------------------

TEST_CASE("WarpScheduler: a global load with live lanes claims its pending bit and "
          "one LSU-outstanding slot",
          "[scheduler][scoreboard]") {
    // §8: `has_rd && rd != 0` with a live active mask — the ordinary case, and
    // the one the fully-inactive exception must NOT reach. A predicate that
    // dropped its `active_mask == 0` term would suppress this set, and the
    // load's gather writeback would then clear a later same-`rd` writer's bit.
    //
    // The LSU-outstanding increment is asserted in the same cycle because §8
    // pairs them explicitly: the counter counts every GLOBAL op, whatever the
    // set rule decides about the pending bit.
    IssueFixture f;
    f.load_and_push(0, 0, LW(5, 0, 0));

    f.step();  // ELIG judges the load
    f.step();  // SELECT picks it: the set and the increment land here
    REQUIRE(f.scoreboard.current_pending(0, 5));
    REQUIRE(f.scoreboard.current_outstanding_lsu(0) == 1);

    f.step();  // ACT publishes it onto the issue face
    REQUIRE(f.scheduler->current_output().has_value());
    REQUIRE(f.scheduler->current_output()->decoded.target_unit == ExecUnit::LDST);
    REQUIRE(f.scoreboard.current_pending(0, 5));
    REQUIRE(f.scoreboard.current_outstanding_lsu(0) == 1);
}

TEST_CASE("WarpScheduler: a shared load claims its pending bit and no "
          "LSU-outstanding slot",
          "[scheduler][scoreboard][shared_memory]") {
    // §8: "shared-memory ops never count — they take the scratchpad FIFO and
    // touch neither the coalescing unit nor the gather file". The pending bit
    // is set exactly as for any other writing op; only the counter differs.
    // The scratchpad path is also the path §8 holds OUTSIDE the fully-inactive
    // exception, so a suppression rule that keyed on "LDST target" alone
    // rather than on the global path would reach this op.
    IssueFixture f;
    f.load_and_push(0, 0, encode_shld(6, 0, 0));

    f.step();  // ELIG judges the load
    f.step();  // SELECT picks it: the set lands here, the counter does not
    REQUIRE(f.scoreboard.current_pending(0, 6));
    REQUIRE(f.scoreboard.current_outstanding_lsu(0) == 0);

    f.step();  // ACT publishes it onto the issue face
    REQUIRE(f.scheduler->current_output().has_value());
    REQUIRE(f.scheduler->current_output()->decoded.type
            == InstructionType::SHARED_LOAD);
    REQUIRE(f.scoreboard.current_pending(0, 6));
    REQUIRE(f.scoreboard.current_outstanding_lsu(0) == 0);
}

TEST_CASE("WarpScheduler: a global store claims an LSU-outstanding slot and no "
          "pending bit",
          "[scheduler][scoreboard]") {
    // §8: a store has no GPRF destination (`has_rd == false`), so the set rule
    // claims nothing; but the entry it occupies in the coalescing unit is real
    // and the entry-retire event is its only completion, so the counter must
    // still count it. The two halves of the rule are independent and this op
    // exercises them in opposite directions.
    IssueFixture f;
    f.load_and_push(0, 0, SW(/*rs2=*/2, /*rs1=*/0, 0));

    f.step();  // ELIG judges the store
    f.step();  // SELECT picks it: the counter claims a slot, no bit is set
    REQUIRE(f.no_pending(0));
    REQUIRE(f.scoreboard.current_outstanding_lsu(0) == 1);

    f.step();  // ACT publishes it onto the issue face
    REQUIRE(f.scheduler->current_output().has_value());
    REQUIRE(f.scheduler->current_output()->decoded.type == InstructionType::STORE);
    REQUIRE(f.no_pending(0));
    REQUIRE(f.scoreboard.current_outstanding_lsu(0) == 1);
}

TEST_CASE("WarpScheduler: an x0-destination global load claims an LSU-outstanding "
          "slot and no pending bit",
          "[scheduler][scoreboard][x0]") {
    // §8's `rd != 0` term (the §4.7 `x0` rule) suppresses the pending bit; the
    // load still executes in full and still holds a gather entry, so the
    // counter still counts it. This is the second op class whose set is
    // suppressed while its counter is not, and it pins that the counter is not
    // conditioned on the set rule at all — a shared `writes_back` guard over
    // both would leave this warp's memory budget permanently over-credited.
    IssueFixture f;
    f.load_and_push(0, 0, LW(0, 0, 0));

    f.step();  // ELIG judges the load
    f.step();  // SELECT picks it: the counter claims a slot, no bit is set
    REQUIRE(f.no_pending(0));
    REQUIRE(f.scoreboard.current_outstanding_lsu(0) == 1);

    f.step();  // ACT publishes it onto the issue face
    REQUIRE(f.scheduler->current_output().has_value());
    REQUIRE(f.no_pending(0));
    REQUIRE(f.scoreboard.current_outstanding_lsu(0) == 1);
}

// ---------------------------------------------------------------------------
// The precondition of §8's scoped exception, as an architectural invariant.
//
// The exception names "a global-path load whose active mask is all-zero under
// divergence (§2.6)". §2.6's own rules make that mask unreachable: the model
// starts at all-ones, a branch is DIVERGENT only when its taken-mask is a
// PROPER non-empty subset of the active mask (so `active & ~taken` keeps at
// least one lane), a `JOIN` switch installs an `other_mask` it has just tested
// non-zero, and a `JOIN` merge restores a `restore_mask` that was itself a
// live active mask. The set of writers is closed and none of them can produce
// zero.
//
// That makes the exception's arm unreachable through the simulator's own
// divergence machinery, and the invariant below is what keeps it that way. If
// this test ever fails, the fully-inactive case has become constructible and
// the exception's behavior — in the simulator, and against whatever the RTL's
// TB-driven mask face does with the same input — needs a directed test of its
// own rather than an unreachability argument.
// ---------------------------------------------------------------------------

TEST_CASE("FunctionalModel: a warp's active mask never reaches zero across a ragged "
          "divergent loop",
          "[functional][divergence][scoreboard]") {
    SimConfig config;
    config.num_warps = 1;
    config.start_pc = 0;
    FunctionalModel model(config);

    // A ragged loop: `for (i = lane_id; i != 0; --i) {}`. Lanes exit across 31
    // different iterations, so the reconvergence stack accumulates one entry
    // per exiting lane and the active set shrinks one lane at a time down to a
    // single lane — the closest approach to zero §2.6 permits. The `SETRPC`
    // sits immediately before its branch, as §2.6 requires (any intervening
    // instruction would clear the armed slot).
    const std::vector<uint32_t> program = {
        CSRRS(1, isa::CSR_LANE_ID),  // 0 (pc 0):  x1 = lane_id
        SETRPC(16),                  // 1 (pc 4):  arm rpc = 20 (the JOIN)
        BEQ(1, 0, 12),               // 2 (pc 8):  lanes at zero exit to the JOIN
        ADDI(1, 1, -1),              // 3 (pc 12): --x1
        BEQ(0, 0, -12),              // 4 (pc 16): uniform back-edge to pc 4
        JOIN(),                      // 5 (pc 20): reconvergence point
        ECALL(),                     // 6 (pc 24)
    };
    for (uint32_t i = 0; i < program.size(); ++i) {
        model.instruction_memory().write(i, program[i]);
    }
    model.init_kernel(config);

    uint32_t pc = 0;
    uint32_t pushes = 0;
    uint32_t switches = 0;
    uint32_t merges = 0;
    uint32_t narrowest_mask_popcount = WARP_SIZE;
    bool retired = false;

    for (uint32_t step = 0; step < 1000 && !retired; ++step) {
        INFO("step " << step << " pc " << pc);
        // The mask the NEXT instruction will execute under, read before the
        // step that consumes it — this is exactly the value the issue stage
        // stamps onto the TraceEvent it hands the scheduler.
        REQUIRE(model.active_mask(0) != 0);

        const TraceEvent evt = model.execute(0, pc);
        REQUIRE_FALSE(model.is_panicked());
        REQUIRE(evt.active_mask != 0);
        REQUIRE(model.active_mask(0) != 0);

        uint32_t popcount = 0;
        for (uint32_t lane = 0; lane < WARP_SIZE; ++lane) {
            if ((evt.active_mask >> lane) & 1u) ++popcount;
        }
        if (popcount < narrowest_mask_popcount) narrowest_mask_popcount = popcount;

        switch (evt.div_outcome) {
        case DivergenceOutcome::DIVERGE_PUSH: ++pushes; break;
        case DivergenceOutcome::JOIN_SWITCH:  ++switches; break;
        case DivergenceOutcome::JOIN_MERGE:   ++merges; break;
        default: break;
        }

        if (evt.decoded.type == InstructionType::ECALL) {
            retired = true;
            break;
        }
        if (evt.div_outcome == DivergenceOutcome::JOIN_SWITCH) {
            pc = evt.div_next_pc;
        } else if (evt.is_branch && evt.branch_taken) {
            pc = evt.branch_target;
        } else {
            pc += 4;
        }
    }

    // Non-vacuity: the loop really did diverge, park groups, switch into them,
    // and reconverge, and it really did narrow the active set to one lane.
    REQUIRE(retired);
    REQUIRE(pushes == WARP_SIZE - 1);
    REQUIRE(switches == WARP_SIZE - 1);
    REQUIRE(merges > 0);
    REQUIRE(narrowest_mask_popcount == 1);
    // Fully reconverged: the final restore returned the all-ones mask, which
    // is what let the whole-warp ECALL execute at all (§2.6's uniform-only
    // contract would have panicked otherwise).
    REQUIRE(model.active_mask(0) == 0xFFFFFFFFu);
}

// ---------------------------------------------------------------------------
// The set/clear pairing. §8 clears a pending bit on exactly one event — the
// writeback arbiter's commit — so a set that is claimed must be matched by
// the clear of the SAME op's writeback, and the release must free exactly one
// waiting writer.
// ---------------------------------------------------------------------------

TEST_CASE("WarpScheduler: a same-rd successor is WAW-blocked until the arbiter "
          "commits the clear, and then claims the bit itself",
          "[scheduler][scoreboard][writeback][timing]") {
    // Three writers of the same register, back to back. §8's WAW rule holds
    // each successor until the predecessor's write commits, and the release
    // rides two REGISTERED ranks: the arbiter's grant at cycle G stands in its
    // committed entry at G, the clear is staged from that committed rank at
    // G+1, so the successor's ELIG rank first reads the register free at G+2
    // and the SELECT rank picks it at G+3 (§4.7, §8). The freed successor
    // never issues on the grant cycle itself.
    //
    // The third writer is the load-bearing arm. It proves the release freed
    // exactly one writer: the successor that issues must claim the bit for
    // ITSELF, so the next same-`rd` writer is blocked again. An issue-stage
    // that skipped the set for the second writer would let the third through
    // immediately here, and in the machine at large would let the FIRST
    // writer's arbiter commit clear the THIRD's bit — the WAW ordering hole
    // that keeps the fully-inactive exception scoped to the one op class whose
    // completion carries no destination.
    IssueFixture f;
    Stats arb_stats;
    WritebackArbiter arbiter(f.scoreboard, arb_stats);
    QueuedWritebackSource alu_src(ExecUnit::ALU);
    arbiter.add_source(&alu_src);

    // The arbiter is a same-cycle producer for the scoreboard's clear; run it
    // between the seed and the scheduler exactly as TimingModel's sweep does
    // (arbiter at sweep position #1, scheduler last, scoreboard flipped last).
    //
    // The scheduler is a freeze-domain member: it holds its bitmap, countdowns
    // and verdicts on any cycle the arbiter's REGISTERED writeback stall is
    // high (spec sec 4.7). No LDST-typed source contends anywhere here, so the
    // stall must never fire — asserted every cycle, so the WAW schedule below
    // cannot be silently shifted by a spurious freeze.
    auto cycle = [&](bool commit_writeback) {
        REQUIRE_FALSE(arbiter.current_writeback_stalled());
        if (commit_writeback) {
            WritebackEntry wb;
            wb.valid = true;
            wb.warp_id = 0;
            wb.dest_reg = 5;
            wb.source_unit = ExecUnit::ALU;
            alu_src.enqueue(wb);
        }
        f.scoreboard.seed_next();
        arbiter.evaluate();
        f.scheduler->evaluate();
        f.scheduler->commit();
        arbiter.commit();
        for (auto& w : f.warps) w.instr_buffer.commit();
        f.scoreboard.commit();
    };

    f.load_and_push(0, 0, ADDI(5, 0, 1));
    f.load_and_push(0, 4, ADDI(5, 0, 2));
    f.load_and_push(0, 8, ADDI(5, 0, 3));

    // Cycle 1: the ELIG rank judges the first writer; nothing has been picked.
    cycle(false);
    REQUIRE(f.stats.total_instructions_issued == 0);
    REQUIRE(f.no_pending(0));

    // Cycle 2: the SELECT rank picks it and claims x5. The ELIG rank running
    // beside the pick judges the second writer against the freshly staged bit
    // (§4.3's intra-face fold), so the successor is already refused here.
    cycle(false);
    REQUIRE(f.stats.total_instructions_issued == 1);
    REQUIRE(f.scoreboard.current_pending(0, 5));

    // Cycle 3: the first writer stands on the issue face while the SELECT rank
    // consumes the second writer's refusal.
    cycle(false);
    REQUIRE(f.scheduler->current_output().has_value());
    REQUIRE(f.scheduler->current_output()->pc == 0);
    REQUIRE(f.scheduler->current_diagnostics()[0]
            == SchedulerIssueOutcome::SCOREBOARD);

    // Cycles 4-5: the second writer stays held. The block is a standing gate
    // read from committed state, not a verdict cached at first sight of the
    // hazard.
    for (int i = 0; i < 2; ++i) {
        cycle(false);
        REQUIRE_FALSE(f.scheduler->current_output().has_value());
        REQUIRE(f.scheduler->current_diagnostics()[0]
                == SchedulerIssueOutcome::SCOREBOARD);
        REQUIRE(f.scoreboard.current_pending(0, 5));
    }
    REQUIRE(f.stats.total_instructions_issued == 1);

    // Cycle 6 (the grant, G): the first writer's writeback wins the port and
    // registers into the arbiter's committed entry. The clear is driven FROM
    // that committed rank, so the bit is still set at the end of this cycle.
    cycle(true);
    REQUIRE(arbiter.current_committed_entry().has_value());
    REQUIRE(arbiter.current_committed_entry()->dest_reg == 5);
    REQUIRE(f.scoreboard.current_pending(0, 5));
    REQUIRE(f.stats.total_instructions_issued == 1);

    // Cycle 7 (G+1): the arbiter stages the clear off its committed entry and
    // it flips with the scoreboard. The scheduler read committed state at its
    // own evaluate, so both ranks still see the hazard.
    cycle(false);
    REQUIRE_FALSE(f.scoreboard.current_pending(0, 5));
    REQUIRE(f.scheduler->current_diagnostics()[0]
            == SchedulerIssueOutcome::SCOREBOARD);
    REQUIRE(f.stats.total_instructions_issued == 1);

    // Cycle 8 (G+2): the ELIG rank is the first to read the register free; the
    // SELECT rank is still consuming the verdict judged before the clear.
    cycle(false);
    REQUIRE(f.scheduler->current_diagnostics()[0]
            == SchedulerIssueOutcome::SCOREBOARD);
    REQUIRE(f.stats.total_instructions_issued == 1);

    // Cycle 9 (G+3): the successor is picked — §8's minimum read-after-write
    // latency measured across the two registered ranks — and claims x5 for
    // itself, so the third writer is refused by the ELIG rank beside it.
    cycle(false);
    REQUIRE(f.stats.total_instructions_issued == 2);
    REQUIRE(f.scoreboard.current_pending(0, 5));

    // Cycle 10: the successor stands on the issue face. One clear released one
    // writer; the released writer re-armed the hazard, so the third writer is
    // refused from here on.
    cycle(false);
    REQUIRE(f.scheduler->current_output().has_value());
    REQUIRE(f.scheduler->current_output()->pc == 4);
    REQUIRE(f.scheduler->current_diagnostics()[0]
            == SchedulerIssueOutcome::SCOREBOARD);

    // Cycle 11: the third writer is blocked by the SECOND writer's own bit.
    cycle(false);
    REQUIRE_FALSE(f.scheduler->current_output().has_value());
    REQUIRE(f.scheduler->current_diagnostics()[0]
            == SchedulerIssueOutcome::SCOREBOARD);
    REQUIRE(f.stats.total_instructions_issued == 2);
    // Negative space on the freeze: the whole schedule above ran unfrozen.
    REQUIRE(arb_stats.fixed_writeback_preempted_cycles == 0);
    REQUIRE(arb_stats.writeback_frozen_cycles == 0);
}
