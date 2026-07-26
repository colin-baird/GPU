// Targeted tests for the same-warp TMEMRD hazard checker
// (timing/tmem_hazard_tracker.h) -- the mechanism that ENFORCES the readback
// contract now that TMEMRD has no issue gate (spec sec 4.3, 7.1).
//
// The tracker is pure simulator instrumentation with no RTL analog: it holds
// no Reg/Wire, sits on no cross-stage edge, and no scheduling decision reads
// it. It is therefore standalone and unit-testable without a TimingModel, and
// most of this file drives it directly -- the row arithmetic is where a silent
// drift would hide (a bitmap instead of a refcount, a re-wrapped TMMA sweep, a
// missing clamp), and every one of those bugs makes the checker quietly
// under-report rather than fail.
//
// Spec oracles:
//   * sec 2.2 / 7.1 (effective-row resolution: wrap (base + imm12) to 12 bits
//     ONCE; a TMMA then sweeps TENSOR_ARRAY_DIM rows from there with NO
//     re-wrap; TMEMLD/TMEMZ touch a single row; any resolved row >= tmem_rows
//     is CLAMPED -- the write is dropped).
//   * sec 4.6.1 (the orchestrator's single FIFO retires a warp's TMEM writes
//     in program order, which is what makes "retire the oldest" correct).
//   * sec 4.3 / 7.1 (a TMEMRD of a row one of the issuing warp's own
//     not-yet-retired TMMA/TMEMLD/TMEMZ ops targets is UNPREDICTABLE).
//
// The last two cases close the loop end-to-end through the full TimingModel:
// a violating kernel aborts under the default fatal mode, and the tracker's
// record->retire chain is driven by real issue/completion events rather than
// by this file's direct calls.

#include "catch.hpp"
#include "gpu_sim/config.h"
#include "gpu_sim/functional/functional_model.h"
#include "gpu_sim/isa.h"
#include "gpu_sim/stats.h"
#include "gpu_sim/timing/timing_model.h"
#include "gpu_sim/timing/tmem_hazard_tracker.h"
#include "rv32_encode.h"

#include <cstdint>
#include <stdexcept>
#include <vector>

using namespace gpu_sim;

namespace {

uint32_t TMMA_LO(uint32_t b_base_field, uint32_t a_base, int32_t tmem_row) {
    return i_type(tmem_row, a_base, isa::FUNCT3_TMMA_LO, b_base_field, isa::OP_TENSOR);
}
uint32_t TMEMRD(uint32_t rd, int32_t tmem_row) {
    return i_type(tmem_row, 0, isa::FUNCT3_TMEMRD, rd, isa::OP_TENSOR);
}
uint32_t TMEMZ(int32_t tmem_row) {
    return i_type(tmem_row, 0, isa::FUNCT3_TMEMZ, 0, isa::OP_TENSOR);
}
uint32_t TWAIT() {
    return i_type(0, 0, isa::FUNCT3_TWAIT, 0, isa::OP_TENSOR);
}

// Run a single-warp program through the full TimingModel and return the run's
// Stats. `fatal` selects the hazard checker's mode.
Stats run_program(const std::vector<uint32_t>& prog, bool fatal,
                  uint64_t max_cycles = 5000) {
    SimConfig config;
    config.num_warps = 1;
    config.start_pc = 0;
    config.instruction_buffer_depth = 3;
    config.tmemrd_hazard_fatal = fatal;
    FunctionalModel model(config);
    for (size_t i = 0; i < prog.size(); ++i) {
        model.instruction_memory().write(static_cast<uint32_t>(i), prog[i]);
    }
    model.init_kernel(config);
    Stats stats;
    TimingModel timing(config, model, stats);
    for (uint64_t i = 0; i < max_cycles; ++i) {
        if (!timing.tick()) break;
    }
    return stats;
}

}  // namespace

TEST_CASE("TmemHazardTracker: a TMMA marks TENSOR_ARRAY_DIM consecutive rows pending, "
          "and only those",
          "[tensor][tmem_hazard]") {
    // Spec sec 7.1: the sweep is effective_row .. effective_row + 15, with no
    // re-wrap. The rows immediately outside the span must stay clear -- an
    // off-by-one either way would make the checker over- or under-report.
    TmemHazardTracker tracker(/*num_warps=*/2, /*tmem_rows=*/256);
    tracker.record_write(0, InstructionType::TMMA, /*effective_row=*/40);

    REQUIRE_FALSE(tracker.current_row_pending(0, 39));
    for (uint32_t row = 40; row < 40 + TENSOR_ARRAY_DIM; ++row) {
        REQUIRE(tracker.current_row_pending(0, row));
    }
    REQUIRE_FALSE(tracker.current_row_pending(0, 40 + TENSOR_ARRAY_DIM));

    // Retirement clears exactly what the record set.
    tracker.retire_write(0);
    for (uint32_t row = 40; row < 40 + TENSOR_ARRAY_DIM; ++row) {
        REQUIRE_FALSE(tracker.current_row_pending(0, row));
    }
}

TEST_CASE("TmemHazardTracker: TMEMLD and TMEMZ mark exactly one row",
          "[tensor][tmem_hazard]") {
    TmemHazardTracker tracker(/*num_warps=*/1, /*tmem_rows=*/256);
    tracker.record_write(0, InstructionType::TMEM_ZERO, /*effective_row=*/7);
    tracker.record_write(0, InstructionType::TMEM_LOAD, /*effective_row=*/9);

    REQUIRE_FALSE(tracker.current_row_pending(0, 6));
    REQUIRE(tracker.current_row_pending(0, 7));
    REQUIRE_FALSE(tracker.current_row_pending(0, 8));
    REQUIRE(tracker.current_row_pending(0, 9));
    REQUIRE_FALSE(tracker.current_row_pending(0, 10));
}

TEST_CASE("TmemHazardTracker: chained TMMAs into the same rows refcount, they do not "
          "clear on the first retirement",
          "[tensor][tmem_hazard]") {
    // The bitmap-vs-refcount distinction, and the reason the tracker keeps a
    // count: chained TMMAs legitimately accumulate into the SAME rows (the
    // split-K idiom), so one retirement must not declare the rows safe while a
    // second write to them is still enqueued.
    TmemHazardTracker tracker(/*num_warps=*/1, /*tmem_rows=*/256);
    tracker.record_write(0, InstructionType::TMMA, /*effective_row=*/32);
    tracker.record_write(0, InstructionType::TMMA, /*effective_row=*/32);
    REQUIRE(tracker.current_row_pending(0, 32));

    tracker.retire_write(0);
    REQUIRE(tracker.current_row_pending(0, 32));  // a bitmap would read false here

    tracker.retire_write(0);
    REQUIRE_FALSE(tracker.current_row_pending(0, 32));
}

TEST_CASE("TmemHazardTracker: retirement pops the OLDEST recorded op",
          "[tensor][tmem_hazard]") {
    // Spec sec 4.6.1: the orchestrator's single FIFO retires a warp's TMEM
    // writes in program order, so per-warp FIFO order IS issue order. If
    // retirement popped the newest instead, the FIRST tile's rows would stay
    // pending forever and the checker would flag the very reads the wait-group
    // discipline makes safe (test_twait_interlock.cpp's partial-drain case).
    TmemHazardTracker tracker(/*num_warps=*/1, /*tmem_rows=*/256);
    tracker.record_write(0, InstructionType::TMEM_ZERO, /*effective_row=*/1);
    tracker.record_write(0, InstructionType::TMEM_ZERO, /*effective_row=*/2);

    tracker.retire_write(0);
    REQUIRE_FALSE(tracker.current_row_pending(0, 1));  // the oldest went first
    REQUIRE(tracker.current_row_pending(0, 2));

    tracker.retire_write(0);
    REQUIRE_FALSE(tracker.current_row_pending(0, 2));

    // Retiring with nothing recorded is a no-op, not an assert: a panic flush
    // discards ops between issue and orchestrator accept, and a halting run
    // must not trip instrumentation.
    tracker.retire_write(0);
    REQUIRE_FALSE(tracker.current_row_pending(0, 1));
}

TEST_CASE("TmemHazardTracker: rows beyond tmem_rows are clamped away, never pending",
          "[tensor][tmem_hazard]") {
    // Spec sec 7.1: a write to a resolved row >= tmem_rows is silently
    // dropped, so it must never enter the pending set -- otherwise the checker
    // would raise a hazard on a write that does not happen. A TMMA based at
    // tmem_rows - 4 has its first 4 rows in range and its remaining 12
    // clamped, exercising both halves of one sweep.
    constexpr uint32_t kRows = 64;
    TmemHazardTracker tracker(/*num_warps=*/1, /*tmem_rows=*/kRows);
    tracker.record_write(0, InstructionType::TMMA, /*effective_row=*/kRows - 4);

    for (uint32_t row = kRows - 4; row < kRows; ++row) {
        REQUIRE(tracker.current_row_pending(0, row));
    }
    // Out-of-range queries read false rather than indexing out of bounds.
    REQUIRE_FALSE(tracker.current_row_pending(0, kRows));
    REQUIRE_FALSE(tracker.current_row_pending(0, kRows + 8));

    // A fully out-of-range write records nothing at all, and retiring it
    // still balances the in-range half's refcounts.
    tracker.record_write(0, InstructionType::TMEM_ZERO, /*effective_row=*/kRows + 1);
    tracker.retire_write(0);  // pops the TMMA
    for (uint32_t row = kRows - 4; row < kRows; ++row) {
        REQUIRE_FALSE(tracker.current_row_pending(0, row));
    }
    tracker.retire_write(0);  // pops the clamped TMEMZ -- no underflow
}

TEST_CASE("TmemHazardTracker: the clamp boundary is the machine's, not a fixture's",
          "[tensor][tmem_hazard]") {
    // The case above proves the clamp arithmetic at an arbitrary bound; this
    // one pins it to the SHIPPING geometry (spec sec 3: tmem_rows default 512)
    // and to the wiring that supplies it -- TimingModel sizes the tracker from
    // config.tmem_rows, so a tracker built with a hardcoded row count would
    // silently mis-clamp every sweep near the top of TMEM.
    const SimConfig config;  // defaults
    REQUIRE(config.tmem_rows == 512);

    TmemHazardTracker tracker(config.num_warps, config.tmem_rows);
    const uint32_t base = config.tmem_rows - 8;  // 504: rows 504..511 in, 512..519 out
    tracker.record_write(0, InstructionType::TMMA, base);

    REQUIRE_FALSE(tracker.current_row_pending(0, base - 1));
    for (uint32_t row = base; row < config.tmem_rows; ++row) {
        REQUIRE(tracker.current_row_pending(0, row));
    }
    REQUIRE_FALSE(tracker.current_row_pending(0, config.tmem_rows));
    REQUIRE_FALSE(tracker.current_row_pending(0, config.tmem_rows + 7));

    tracker.retire_write(0);
    for (uint32_t row = base; row < config.tmem_rows; ++row) {
        REQUIRE_FALSE(tracker.current_row_pending(0, row));
    }
}

TEST_CASE("TmemHazardTracker: pending sets are per warp", "[tensor][tmem_hazard]") {
    // Cross-warp TMEM races are the program's responsibility (spec sec 7.1),
    // ordered by TWAIT + BARRIER -- the checker must not flag them.
    TmemHazardTracker tracker(/*num_warps=*/4, /*tmem_rows=*/256);
    tracker.record_write(2, InstructionType::TMMA, /*effective_row=*/64);

    REQUIRE(tracker.current_row_pending(2, 64));
    REQUIRE_FALSE(tracker.current_row_pending(0, 64));
    REQUIRE_FALSE(tracker.current_row_pending(1, 64));
    REQUIRE_FALSE(tracker.current_row_pending(3, 64));

    // Retiring a different warp's (empty) queue does not touch warp 2's set.
    tracker.retire_write(1);
    REQUIRE(tracker.current_row_pending(2, 64));
}

TEST_CASE("TmemHazardTracker: end-to-end, a same-warp pending-row TMEMRD aborts the "
          "run under the default fatal mode",
          "[integration][tensor][tmem_hazard]") {
    // The whole chain through the real pipeline: WarpScheduler::evaluate()
    // records the TMMA's rows at issue, observe_tmem_hazard() resolves the
    // TMEMRD's effective row the same way, and the violation escalates.
    // TMEMZ writes row 5; the TMEMRD reads it with the zero still enqueued.
    const std::vector<uint32_t> violating = {
        TMEMZ(/*row=*/5),
        TMEMRD(/*rd=*/10, /*row=*/5),
        TWAIT(),
        ECALL(),
    };
    REQUIRE_THROWS_AS(run_program(violating, /*fatal=*/true), std::runtime_error);

    // Same program, counting mode: it completes, and the counter is the only
    // evidence the read was unsafe (the functional model returns the settled
    // value either way -- exactly the blindness this checker exists to cover).
    const Stats counted = run_program(violating, /*fatal=*/false);
    REQUIRE(counted.tmemrd_hazard_violations == 1);
    REQUIRE(counted.tmemrd_issued_nonzero_count == 1);

    // Control: the identical readback with the row-16 offset that puts it
    // outside the TMMA's 16-row sweep is clean in BOTH modes -- so the throw
    // above is the pending row, not "any TMEMRD near a tensor op".
    const std::vector<uint32_t> disjoint = {
        TMMA_LO(/*b_base_field=*/0, /*a_base=*/0, /*row=*/5),  // rows 5..20
        TMEMRD(/*rd=*/10, /*row=*/21),                         // just past the sweep
        TWAIT(),
        ECALL(),
    };
    const Stats clean = run_program(disjoint, /*fatal=*/true);
    REQUIRE(clean.tmemrd_hazard_violations == 0);
    REQUIRE(clean.tmemrd_issued_nonzero_count == 1);
}

TEST_CASE("TmemHazardTracker: end-to-end, completions retire rows so a post-TWAIT "
          "read of the same row is clean",
          "[integration][tensor][tmem_hazard]") {
    // The positive half of the chain: TensorUnit::commit() must call
    // retire_write() on the completion event. If it did not, the rows would
    // stay pending forever and this perfectly legal drained readback would
    // throw under the default fatal mode.
    const std::vector<uint32_t> drained = {
        TMMA_LO(/*b_base_field=*/0, /*a_base=*/0, /*row=*/5),
        TWAIT(),
        TMEMRD(/*rd=*/10, /*row=*/5),
        ECALL(),
    };
    const Stats stats = run_program(drained, /*fatal=*/true);
    REQUIRE(stats.tensor_mma_count == 1);
    REQUIRE(stats.tmemrd_hazard_violations == 0);
    REQUIRE(stats.tmemrd_issued_nonzero_count == 0);
}
