// Structural-hazard (issue-gate) and travel-window tests for the
// decoupled-writeback divide design.
//
// Spec oracle: gpu_architectural_spec.md §4.3 ("DIVIDE has a data-dependent
// occupancy ... the scheduler gates DIV issue on
// DivideUnit::current_busy() [FULL occupancy: compute, the completion PUSH
// stage, and a buffered result awaiting its drain] OR the
// kDivideTravelWindow countdown"). §4.7 establishes that the divide reserves
// a worst-case writeback slot at issue + kDivideWorstCompute + 4 (collision
// prevention), and that a buffered result KEEPS the unit busy — no completion
// overlap: a second divide enters only after the first result drains.
//
// These tests bind to the issue gate directly (the scheduler's issue counters /
// diagnostics), NOT to a downstream register value — so they would still fail
// if the gate were removed even though the functional oracle pre-populates the
// register file.

#include "catch.hpp"

#include "gpu_sim/config.h"
#include "gpu_sim/decoder.h"
#include "gpu_sim/functional/functional_model.h"
#include "gpu_sim/isa.h"
#include "gpu_sim/stats.h"
#include "gpu_sim/timing/branch_shadow_tracker.h"
#include "gpu_sim/timing/divide_unit.h"
#include "gpu_sim/timing/scoreboard.h"
#include "gpu_sim/timing/warp_scheduler.h"
#include "rv32_encode.h"

#include <memory>
#include <vector>

using namespace gpu_sim;

namespace {

// Build a DispatchInput-style WarpTrace operand set for a DIV with a known
// iteration count (used to drive a wired DivideUnit). The count depends ONLY on
// the dividend now (NEW divisor-independent formula, spec §4.6): dvd=0 -> msb
// path bypassed -> 1 iter; dvd=1 -> msb(1)=0 -> 1 iter. The `dvr` argument is
// retained only for derivation readability — TraceEvent.div_divisor is gone and
// the timing count never inspects it.
DispatchInput make_div_input(uint8_t rd, uint32_t dvd,
                             [[maybe_unused]] uint32_t dvr,
                             uint32_t warp_id = 0) {
    DispatchInput in;
    in.decoded.muldiv_op = MulDivOp::DIVU;
    in.decoded.target_unit = ExecUnit::DIVIDE;
    in.decoded.rd = rd;
    in.decoded.has_rd = true;
    in.warp_id = warp_id;
    in.trace.warp_id = warp_id;
    for (uint32_t lane = 0; lane < WARP_SIZE; ++lane) {
        in.trace.div_dividend[lane] = dvd;
    }
    return in;
}

struct SchedFixture {
    SimConfig config;
    FunctionalModel func_model;
    Stats stats;
    Scoreboard scoreboard;
    BranchShadowTracker branch_tracker;
    std::vector<WarpState> warps;
    std::unique_ptr<WarpScheduler> scheduler;

    explicit SchedFixture(uint32_t num_warps = 1)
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

    void push_div(uint32_t warp, uint32_t pc, uint8_t rd, uint32_t rs1, uint32_t rs2) {
        BufferEntry e;
        e.decoded = Decoder::decode(DIV(rd, rs1, rs2));
        e.warp_id = warp;
        e.pc = pc;
        warps[warp].instr_buffer.push(e);
    }

    // One scheduler step. Returns true if an instruction issued this cycle.
    // Applies the scheduler's staged instr-buffer pop via the per-warp
    // instr_buffer.commit() (driven from TimingModel::tick() in production) so
    // an issued instruction is removed and the next one becomes the buffer
    // front next cycle.
    bool step() {
        scoreboard.seed_next();
        scheduler->seed_next();
        scheduler->evaluate();
        scheduler->commit();
        scoreboard.commit();
        for (auto& w : warps) w.instr_buffer.commit();
        return scheduler->current_output().has_value();
    }
};

}  // namespace

// ---------------------------------------------------------------------------
// Travel window. With divide_unit_ unwired (busy term = false), only the
// kDivideTravelWindow countdown gates a second DIV. Probe the exact release
// cycle so an off-by-one constant (2 or 4) would be visible.
// ---------------------------------------------------------------------------

TEST_CASE("WarpScheduler: second DIV blocked for exactly the travel window",
          "[divide][scheduler]") {
    // Issue DIV #1 at cycle N. The scheduler arms unit_busy_[DIVIDE] =
    // kDivideTravelWindow = 3 at issue (committed end of N). Decrement-then-
    // check ordering (§4.3): at N+1 the gate sees 3-1=2 (>0, block), at N+2
    // sees 1 (block), at N+3 sees 0 (release). So DIV #2 must be blocked on
    // exactly 2 cycles (N+1, N+2) and issue on N+3 = issue cycle + 3.
    //
    // If kDivideTravelWindow were 2: release would be at N+2 (one fewer block).
    // If it were 4: release would be at N+4 (one extra block). Either off-by-
    // one changes the measured release offset below.
    SchedFixture f(1);
    // No DivideUnit wired -> busy term is false; the travel window is the sole
    // gate, isolating it cleanly.

    // Queue two back-to-back DIVs into the single warp's buffer (different
    // dest regs so no scoreboard WAW interference; rs1/rs2 = x0 so no RAW).
    f.push_div(0, 0, /*rd=*/5, /*rs1=*/0, /*rs2=*/0);
    f.push_div(0, 4, /*rd=*/6, /*rs1=*/0, /*rs2=*/0);

    // Cycle N: DIV #1 issues.
    REQUIRE(f.step());  // issued
    REQUIRE(f.scheduler->current_output()->decoded.target_unit == ExecUnit::DIVIDE);

    // Now probe the next cycles for when DIV #2 issues.
    int first_issue_offset = -1;
    for (uint32_t offset = 1; offset <= 6; ++offset) {
        const bool issued = f.step();
        if (issued) {
            first_issue_offset = offset;
            break;
        }
        // While blocked, the diagnostic must be UNIT_BUSY_DIVIDE.
        REQUIRE(f.scheduler->current_diagnostics()[0] ==
                SchedulerIssueOutcome::UNIT_BUSY_DIVIDE);
    }
    // Spec-derived expectation: release at N+3.
    CAPTURE(first_issue_offset);
    REQUIRE(first_issue_offset == 3);
}

// ---------------------------------------------------------------------------
// Steady-state busy gate. A wired DivideUnit reporting current_busy()
// blocks a new DIV regardless of the (expired) travel window.
// ---------------------------------------------------------------------------

TEST_CASE("WarpScheduler: DIV blocked while the wired divide unit is busy",
          "[divide][scheduler]") {
    SchedFixture f(1);
    DivideUnit div(f.stats);
    f.scheduler->set_divide_unit(&div);

    // Put the divide unit into a busy state. The exact iteration count is
    // irrelevant to this gate (we only need busy_ asserted); accept() sets
    // busy_=true unconditionally, and a commit latches it. current_busy() ==
    // busy_.current() must read true afterward. (Operands chosen for clarity:
    // dvd=0x80000000 -> msb 31 -> 32 iters under the NEW formula, i.e. a genuine
    // long-running op; the divisor is ignored.)
    div.accept(make_div_input(/*rd=*/5, /*dvd=*/0x80000000u, /*dvr=*/0), 0);
    div.commit();
    REQUIRE(div.current_busy());

    // Manually expire the travel window so the busy wire is the only gate.
    f.scheduler->seed_next();
    f.scheduler->test_set_unit_busy(ExecUnit::DIVIDE, 0);

    f.push_div(0, 0, /*rd=*/6, /*rs1=*/0, /*rs2=*/0);
    f.scoreboard.seed_next();
    f.scheduler->evaluate();
    f.scheduler->commit();
    f.scoreboard.commit();

    REQUIRE_FALSE(f.scheduler->current_output().has_value());
    REQUIRE(f.scheduler->current_diagnostics()[0] ==
            SchedulerIssueOutcome::UNIT_BUSY_DIVIDE);
    REQUIRE(f.stats.scheduler_unit_busy_stall_cycles[
                exec_unit_index(ExecUnit::DIVIDE)] >= 1);
}

// ---------------------------------------------------------------------------
// Full-occupancy busy (no completion overlap). A divide whose result sits
// BUFFERED in the completion slot (compute already drained) IS still
// current_busy() — the single slot would be clobbered by a second accept, so
// the busy wire covers compute, the PUSH stage, AND the buffered result. A
// second DIV can enter only after the first result drains through the
// writeback port (spec §4.3/§4.6).
// ---------------------------------------------------------------------------

TEST_CASE("WarpScheduler: a divide with a BUFFERED result still blocks issue",
          "[divide][scheduler]") {
    SchedFixture f(1);
    DivideUnit div(f.stats);
    f.scheduler->set_divide_unit(&div);

    // Drive a 1-iteration-per-group divide (dvd=0 -> K = 24) to completion
    // WITHOUT consuming the result, so it lands in the completion slot and
    // stays there (no arbiter wired).
    div.accept(make_div_input(/*rd=*/5, /*dvd=*/0, /*dvr=*/7), 0);
    div.commit();
    // The face/SELECT cycles and the K = 24 group-schedule cycles, then the
    // finished value traverses the single-cycle PUSH completion stage (spec
    // §4.6) before the slot load is staged: 24 + 3 = 27 evaluate/commit
    // pairs put the result in the slot. The iterative compute state drains
    // across the first 26, but the unit must remain busy throughout — that
    // is the point of the assertions below.
    for (uint32_t k = 0; k < kDivideLaneGroups * 3 + 3; ++k) {
        div.seed_next();
        div.evaluate();
        div.commit();
    }
    REQUIRE(div.current_has_result());      // result is buffered in the slot
    REQUIRE_FALSE(div.busy());              // the iterative state has drained...
    REQUIRE(div.current_busy());            // ...but current_busy() is FULL
                                            // occupancy: the buffered result
                                            // keeps the unit occupied

    // Expire the travel window so ONLY the busy term could gate. The buffered
    // result must block the new DIV on its own.
    f.scheduler->seed_next();
    f.scheduler->test_set_unit_busy(ExecUnit::DIVIDE, 0);

    f.push_div(0, 0, /*rd=*/6, /*rs1=*/0, /*rs2=*/0);
    f.scoreboard.seed_next();
    f.scheduler->evaluate();
    f.scheduler->commit();
    f.scoreboard.commit();

    // The new DIV is BLOCKED (buffered result -> busy -> UNIT_BUSY_DIVIDE).
    REQUIRE_FALSE(f.scheduler->current_output().has_value());
    REQUIRE(f.scheduler->current_diagnostics()[0] ==
            SchedulerIssueOutcome::UNIT_BUSY_DIVIDE);
    REQUIRE(f.stats.scheduler_unit_busy_stall_cycles[
                exec_unit_index(ExecUnit::DIVIDE)] >= 1);
}
