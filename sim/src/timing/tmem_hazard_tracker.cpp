#include "gpu_sim/timing/tmem_hazard_tracker.h"

#include <cassert>

namespace gpu_sim {

TmemHazardTracker::TmemHazardTracker(uint32_t num_warps, uint32_t tmem_rows)
    : num_warps_(num_warps), tmem_rows_(tmem_rows),
      row_refcount_(num_warps, std::vector<uint8_t>(tmem_rows, 0)),
      in_flight_(num_warps) {}

uint32_t TmemHazardTracker::row_span(InstructionType type) {
    // Spec sec 2.2 / 7.1: TMMA accumulates into TENSOR_ARRAY_DIM consecutive
    // rows from its effective row; TMEMLD and TMEMZ overwrite exactly one.
    return type == InstructionType::TMMA ? TENSOR_ARRAY_DIM : 1u;
}

void TmemHazardTracker::adjust_rows(WarpId warp, const PendingWrite& entry,
                                    int32_t delta) {
    for (uint32_t i = 0; i < entry.row_count; ++i) {
        // NO re-wrap across the sweep (spec sec 7.1): the 12-bit wrap was
        // applied once to (base + imm12) by the caller.
        const uint32_t row = entry.first_row + i;
        if (row >= tmem_rows_) continue;  // clamped -- the write never happens
        uint8_t& refs = row_refcount_[warp][row];
        if (delta > 0) {
            assert(refs < 255 &&
                   "TMEM pending-row refcount overflow -- the tensor-FIFO "
                   "occupancy gate should cap in-flight ops at 255");
            ++refs;
        } else {
            assert(refs > 0 && "TMEM pending-row refcount underflow");
            --refs;
        }
    }
}

void TmemHazardTracker::record_write(WarpId warp, InstructionType type,
                                     uint32_t effective_row) {
    if (warp >= num_warps_) return;
    PendingWrite entry;
    entry.first_row = effective_row;
    entry.row_count = row_span(type);
    adjust_rows(warp, entry, +1);
    in_flight_[warp].push_back(entry);
}

void TmemHazardTracker::retire_write(WarpId warp) {
    if (warp >= num_warps_ || in_flight_[warp].empty()) return;
    const PendingWrite entry = in_flight_[warp].front();
    in_flight_[warp].pop_front();
    adjust_rows(warp, entry, -1);
}

bool TmemHazardTracker::current_row_pending(WarpId warp, uint32_t row) const {
    if (warp >= num_warps_ || row >= tmem_rows_) return false;
    return row_refcount_[warp][row] != 0;
}

} // namespace gpu_sim
