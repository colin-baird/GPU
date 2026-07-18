#pragma once

#include "gpu_sim/types.h"
#include <array>
#include <cstdint>
#include <vector>

namespace gpu_sim {

// SM-global Tensor Memory (TMEM) backing the weight-stationary tensor core
// (spec sec 2.2, 7.1). One flat tmem_rows x TMEM_BANKS array of INT32
// accumulators, shared by every resident warp -- distinct from the per-lane
// GPRF (FunctionalRegisterFile) and from the old per-warp
// FunctionalAccumulatorFile it replaces. Sole writer is the tensor
// orchestrator (TMMA accumulates via accumulate()/accumulate_half();
// TMEMLD/TMEMZ overwrite a full row via load_row()/zero_row()). Sole reader
// is TMEMRD, via read()/read_row(). Sized at construction from
// SimConfig::tmem_rows.
//
// Clamp-tolerant, mirroring the shared-memory scratchpad and LookupTable: a
// write targeting an out-of-range row is silently dropped (no fault, no
// stall); a read from an out-of-range row returns all-zero columns.
class FunctionalTensorMemory {
public:
    explicit FunctionalTensorMemory(uint32_t tmem_rows) : tmem_(tmem_rows) {
        reset();
    }

    void reset() {
        for (auto& row : tmem_) {
            row.fill(0);
        }
    }

    uint32_t num_rows() const { return static_cast<uint32_t>(tmem_.size()); }

    // TMEMZ: tmem[row][*] <- 0 (full-row overwrite). Out-of-range row: no-op.
    void zero_row(uint32_t row) {
        if (row >= tmem_.size()) return;
        tmem_[row].fill(0);
    }

    // TMEMLD: tmem[row] <- words (full-row overwrite, 32 columns). Out-of-range
    // row: no-op.
    void load_row(uint32_t row, const std::array<uint32_t, TMEM_BANKS>& words) {
        if (row >= tmem_.size()) return;
        for (uint32_t c = 0; c < TMEM_BANKS; ++c) {
            tmem_[row][c] = static_cast<int32_t>(words[c]);
        }
    }

    // TMMA: tmem[row][col] += delta, wrapping INT32 (two's-complement
    // wraparound is defined for unsigned types, mirroring execute_vdot8's
    // wrap style). Out-of-range row: no-op.
    void accumulate(uint32_t row, uint32_t col, int32_t delta) {
        if (row >= tmem_.size()) return;
        uint32_t wrapped = static_cast<uint32_t>(tmem_[row][col]) +
                            static_cast<uint32_t>(delta);
        tmem_[row][col] = static_cast<int32_t>(wrapped);
    }

    // TMMA convenience: accumulate a full 16-wide output half in one call
    // (half=false -> columns 0-15 / TMMA.LO, half=true -> columns 16-31 /
    // TMMA.HI). Out-of-range row: no-op.
    void accumulate_half(uint32_t row, bool half, const int32_t vals[16]) {
        if (row >= tmem_.size()) return;
        uint32_t base = half ? 16 : 0;
        for (uint32_t j = 0; j < 16; ++j) {
            accumulate(row, base + j, vals[j]);
        }
    }

    // TMEMRD: gpr_lane_c[rd] <- tmem[row][c]. Out-of-range row returns 0.
    uint32_t read(uint32_t row, uint32_t col) const {
        if (row >= tmem_.size()) return 0;
        return static_cast<uint32_t>(tmem_[row][col]);
    }

    // TMEMRD, all 32 lanes at once. Out-of-range row returns all-zero columns.
    std::array<uint32_t, TMEM_BANKS> read_row(uint32_t row) const {
        std::array<uint32_t, TMEM_BANKS> out{};
        if (row >= tmem_.size()) return out;
        for (uint32_t c = 0; c < TMEM_BANKS; ++c) {
            out[c] = static_cast<uint32_t>(tmem_[row][c]);
        }
        return out;
    }

private:
    std::vector<std::array<int32_t, TMEM_BANKS>> tmem_;
};

} // namespace gpu_sim
