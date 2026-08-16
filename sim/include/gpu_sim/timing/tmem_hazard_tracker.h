#pragma once

#include "gpu_sim/types.h"
#include <cstdint>
#include <deque>
#include <vector>

namespace gpu_sim {

// Same-warp TMEMRD-vs-pending-tensor-write hazard checker.
//
// OBSERVATION ONLY -- SIMULATOR INSTRUMENTATION, NOT HARDWARE. This class
// models nothing the RTL contains: it holds no Reg/Wire, sits on no
// REGISTERED or COMBINATIONAL edge, and no scheduling decision reads it.
// It is the exact shape of the tensor streamer's bank census
// (analyze_stream_banks, tensor_unit.h) -- a model-drift guard against a
// failure the simulator would otherwise be structurally blind to.
//
// The failure it guards: the functional model executes at ISSUE in program
// order, so a TMEMRD that reads a TMEM row a same-warp TMMA/TMEMLD/TMEMZ has
// enqueued-but-not-retired still gets the architecturally "right" value in
// simulation. On real hardware -- where the orchestrator writes that row
// cycles later -- the same read returns a torn/stale value and the kernel
// silently miscomputes. Only a checker that tracks the ENQUEUED write set can
// see it, which is what this is.
//
// State: per warp, a refcount per TMEM row of enqueued-but-unretired writes.
// A refcount, not a bitmap -- chained TMMAs legitimately accumulate into the
// SAME rows, so several in-flight ops can cover one row at once and a bitmap
// would clear the row on the first retirement. The refcount is bounded by
// tensor_fifo_depth (<= 255 by SimConfig::validate(), and each op contributes
// at most 1 to any given row), so uint8_t cannot wrap in a legal config.
//
// Lifecycle -- exactly two mutation points, each firing exactly once per op,
// and both paired with the per-warp outstanding-tensor counter they shadow
// (spec sec 4.3, 8):
//   record_write()  at ISSUE, from WarpScheduler::evaluate() alongside
//                   Scoreboard::increment_outstanding_tensor(). The scheduler
//                   early-returns on a writeback-stall cycle, so a frozen
//                   re-evaluation never double-records.
//   retire_write()  at COMPLETION, from TensorUnit::commit() alongside
//                   Scoreboard::decrement_outstanding_tensor(). That decrement
//                   is delivered OUTSIDE the unit's writeback-stall freeze, so
//                   this call sits with it -- ahead of the freeze's early
//                   return and behind the same once-only latch, which is what
//                   keeps a frozen re-evaluation from double-retiring.
// Retirement pops the OLDEST recorded op of the warp: the orchestrator's
// single FIFO retires a warp's TMEM writes in program order by construction
// (spec sec 4.6.1), so per-warp FIFO order is per-warp issue order.
//
// Row sets mirror spec sec 7.1 "Effective-row resolution and clamp" exactly:
// the caller resolves effective_row = (tmem_base[warp] + imm12) & 0xFFF ONCE;
// a TMMA then sweeps effective_row .. effective_row + TENSOR_ARRAY_DIM-1 with
// NO re-wrap, while TMEMLD/TMEMZ touch the single effective row. Any resolved
// row >= tmem_rows is CLAMPED -- the write is silently dropped -- so it never
// enters the pending set and can never raise a false hazard.
class TmemHazardTracker {
public:
    TmemHazardTracker(uint32_t num_warps, uint32_t tmem_rows);

    // Record the row set an enqueued TMEM-writing op (TMMA / TMEMLD / TMEMZ)
    // will eventually write. `effective_row` is the already-resolved,
    // once-wrapped base-relative row (spec sec 2.2).
    void record_write(WarpId warp, InstructionType type, uint32_t effective_row);

    // Retire the oldest still-recorded op of `warp` (its TMEM write has
    // committed). A no-op if the warp has nothing recorded -- a panic flush
    // discards ops between issue and orchestrator accept, and a halting run
    // must not trip an instrumentation assert.
    void retire_write(WarpId warp);

    // True iff `row` currently carries an enqueued-but-unretired write from
    // `warp`. An out-of-range row reads false: nothing can be pending on a row
    // the clamp drops (spec sec 7.1).
    bool current_row_pending(WarpId warp, uint32_t row) const;

private:
    // One recorded op's row range, kept so retirement decrements exactly the
    // rows its record incremented (the clamp is re-applied identically).
    struct PendingWrite {
        uint32_t first_row = 0;
        uint32_t row_count = 0;
    };

    // Rows an op of `type` writes: TENSOR_ARRAY_DIM for a TMMA (the 16
    // accumulate rows), 1 for TMEMLD/TMEMZ. The compile-time constant is used
    // deliberately -- it is the one the functional model's write path uses
    // (functional_model.cpp), and SimConfig::validate() pins
    // tensor_array_dim to it, so the checker's row set cannot drift from the
    // writes it is checking.
    static uint32_t row_span(InstructionType type);

    // Apply `delta` (+1 / -1) to every in-range row of `entry`.
    void adjust_rows(WarpId warp, const PendingWrite& entry, int32_t delta);

    const uint32_t num_warps_;  // config
    const uint32_t tmem_rows_;  // config

    // [warp][row] enqueued-but-unretired write count.
    std::vector<std::vector<uint8_t>> row_refcount_;  // sim-instrumentation
    // [warp] recorded ops in issue order; the front is the next to retire.
    std::vector<std::deque<PendingWrite>> in_flight_;  // sim-instrumentation
};

} // namespace gpu_sim
