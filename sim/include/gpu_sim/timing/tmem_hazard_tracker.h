#pragma once

#include "gpu_sim/types.h"
#include <cstdint>
#include <deque>
#include <vector>

namespace gpu_sim {

// Same-warp TMEMRD-vs-pending-tensor-write hazard checker. Simulator
// instrumentation only: no Reg/Wire, no modelled edge, no scheduling decision
// reads it. The functional model executes at issue, so a TMEMRD of a row a
// same-warp TMMA/TMEMLD/TMEMZ has enqueued but not yet written reads the right
// value in simulation and a stale one in hardware; only a checker of the
// enqueued write set sees it.
//
// record_write() runs once per op at issue (WarpScheduler) and retire_write()
// once at completion (TensorUnit::commit(), with the outstanding-tensor
// decrement, spec §4.6.1, §8). The orchestrator retires a warp's ops in issue
// order, so retirement pops the warp's oldest record. Row sets follow spec
// §7.1 "Effective-row resolution and clamp"; clamped rows are never pending.
class TmemHazardTracker {
public:
    TmemHazardTracker(uint32_t num_warps, uint32_t tmem_rows);

    // Records the rows an enqueued TMMA / TMEMLD / TMEMZ will write;
    // `effective_row` is already resolved and wrapped once (spec §7.1).
    void record_write(WarpId warp, InstructionType type, uint32_t effective_row);

    // Retires the oldest recorded op of `warp`. A no-op when none is recorded,
    // as after a panic flush discards ops between issue and accept.
    void retire_write(WarpId warp);

    // True iff `row` has an enqueued, unretired write from `warp`; false for a
    // clamped (out-of-range) row.
    bool current_row_pending(WarpId warp, uint32_t row) const;

private:
    // One recorded op's rows; retirement decrements exactly these.
    struct PendingWrite {
        uint32_t first_row = 0;
        uint32_t row_count = 0;
    };

    // TENSOR_ARRAY_DIM for a TMMA, 1 for TMEMLD/TMEMZ. The compile-time
    // constant matches the functional model's write path.
    static uint32_t row_span(InstructionType type);

    // Apply `delta` (+1 / -1) to every in-range row of `entry`.
    void adjust_rows(WarpId warp, const PendingWrite& entry, int32_t delta);

    const uint32_t num_warps_;  // config
    const uint32_t tmem_rows_;  // config

    // [warp][row] count of enqueued, unretired writes. A count, not a bit:
    // chained TMMAs overlap rows. Bounded by tensor_fifo_depth <= 255.
    std::vector<std::vector<uint8_t>> row_refcount_;  // sim-instrumentation
    // [warp] recorded ops in issue order; the front is the next to retire.
    std::vector<std::deque<PendingWrite>> in_flight_;  // sim-instrumentation
};

} // namespace gpu_sim
