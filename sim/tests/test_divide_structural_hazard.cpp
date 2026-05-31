// Structural-hazard (issue-gate) and travel-window tests for the
// decoupled-writeback divide change (T5 in the change description).
//
// Spec oracle: gpu_architectural_spec.md §4.3 ("DIVIDE has a data-dependent
// compute latency ... the scheduler gates DIV COMPUTE issue on
// DivideUnit::current_busy() [compute-only] OR the kDivideTravelWindow
// countdown"). §4.7 establishes that the divide reserves a worst-case
// writeback slot at issue + kDivideLatency + 2 (collision prevention), and
// that an early-finished result buffered in the completion FIFO does NOT make
// the unit compute-busy — the freed compute slot can take a new divide.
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

#include <memory>
#include <vector>

using namespace gpu_sim;

namespace {

uint32_t r_type(uint32_t funct7, uint32_t rs2, uint32_t rs1, uint32_t funct3,
                uint32_t rd, uint32_t opcode) {
    return (funct7 << 25) | (rs2 << 20) | (rs1 << 15) | (funct3 << 12) |
           (rd << 7) | opcode;
}
uint32_t encode_div(uint32_t rd, uint32_t rs1, uint32_t rs2) {
    return r_type(isa::FUNCT7_MULDIV, rs2, rs1, isa::FUNCT3_DIV, rd, isa::OP_ALU_R);
}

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
        e.decoded = Decoder::decode(encode_div(rd, rs1, rs2));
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
// T5 — travel window. With divide_unit_ unwired (busy term = false), only the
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
// T5 — steady-state busy gate. A wired DivideUnit reporting current_busy()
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
// T5 — compute-only busy. With the decoupled-writeback design a divide whose
// result sits BUFFERED in the completion FIFO (compute already drained) is NO
// LONGER current_busy() — the FIFO is bounded and never blocks a new accept,
// so a second DIV may enter the freed compute slot while the first's result
// waits for its reserved writeback slot. The compute slot is protected by the
// compute-busy term ONLY (asserted while iterating); writeback contention is
// prevented separately by the re-added bitmap reservation, not by this gate.
// ---------------------------------------------------------------------------

TEST_CASE("WarpScheduler: a divide with a BUFFERED result is not compute-busy",
          "[divide][scheduler]") {
    SchedFixture f(1);
    DivideUnit div(f.stats);
    f.scheduler->set_divide_unit(&div);

    // Drive a 1-iteration divide to completion WITHOUT consuming the result, so
    // it lands in the completion FIFO and stays there (no arbiter wired).
    div.accept(make_div_input(/*rd=*/5, /*dvd=*/0, /*dvr=*/7), 0);
    div.commit();
    // 1 iteration: one evaluate/commit pushes the result into the FIFO.
    div.seed_next();
    div.evaluate();
    div.commit();
    REQUIRE(div.current_has_result());      // result is buffered in the FIFO
    REQUIRE_FALSE(div.busy());              // the iterative state has drained...
    REQUIRE_FALSE(div.current_busy());      // ...and current_busy() is COMPUTE-ONLY,
                                            // so the freed compute slot is available

    // Expire the travel window so ONLY the compute-busy term could gate. With
    // the compute slot free AND the (test fixture's empty) bitmap slot clear,
    // a new DIV may issue — the buffered result does NOT block it.
    f.scheduler->seed_next();
    f.scheduler->test_set_unit_busy(ExecUnit::DIVIDE, 0);

    f.push_div(0, 0, /*rd=*/6, /*rs1=*/0, /*rs2=*/0);
    f.scoreboard.seed_next();
    f.scheduler->evaluate();
    f.scheduler->commit();
    f.scoreboard.commit();

    // The new DIV issues (compute slot free, no busy block, bitmap clear).
    REQUIRE(f.scheduler->current_output().has_value());
    REQUIRE(f.scheduler->current_output()->decoded.target_unit == ExecUnit::DIVIDE);
    REQUIRE(f.scheduler->current_diagnostics()[0] ==
            SchedulerIssueOutcome::ISSUED);
}
