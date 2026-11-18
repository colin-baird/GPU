#include "gpu_sim/timing/load_gather_buffer.h"
#include <cassert>

namespace gpu_sim {

LoadGatherBufferFile::LoadGatherBufferFile(uint32_t num_warps, Stats& stats,
                                           uint32_t entries_per_warp)
    : num_warps_(num_warps), entries_per_warp_(entries_per_warp), stats_(stats) {
    assert(entries_per_warp_ >= 1 && "gather_entries must be >= 1");
    // Size the buffer vector before anything indexes it; reset() re-sizes it too.
    register_state(&buffers_, &rr_pointer_, &claim_request_, &has_result_,
                   &wb_request_);
    buffers_.initialize(
        std::vector<LoadGatherBuffer>(num_warps * entries_per_warp_));
}

void LoadGatherBufferFile::release_outstanding(uint32_t row) {
    // Both callers run before Scoreboard::commit(), so the scheduler sees the
    // decrement next cycle (§4.3's registered clear). It is outside the
    // writeback-stall freeze (§8): the x0 drop fires on stalled cycles, and a
    // release cannot only because the arbiter grants no writeback while stalled.
    if (scoreboard_ != nullptr) {
        scoreboard_->decrement_outstanding_lsu(warp_of(row));
    }
}

bool LoadGatherBufferFile::current_busy(uint32_t warp_id) const {
    // Nothing forwards a claim combinationally; the coalescing unit's same-warp
    // start term covers the lag (§5.2).
    return !current_free_entry(warp_id).has_value();
}

std::optional<uint32_t> LoadGatherBufferFile::current_free_entry(
    uint32_t warp_id) const {
    // A priority encode over the warp's entry set.
    for (uint32_t e = 0; e < entries_per_warp_; ++e) {
        if (!buffers_.current()[row_of(warp_id, e)].busy) return e;
    }
    return std::nullopt;
}

bool LoadGatherBufferFile::current_file_busy() const {
    if (wb_request_.current().valid) return true;
    for (const auto& buf : buffers_.current()) {
        if (buf.busy) return true;
    }
    return false;
}

void LoadGatherBufferFile::claim(uint32_t warp_id, uint32_t entry,
                                 uint8_t dest_reg, uint32_t pc,
                                 uint64_t issue_cycle, uint32_t raw_instruction,
                                 uint32_t active_mask) {
    auto& req = claim_request_.next_mut();
    assert(!req.valid && "claim() with a pending claim slot");
    req.valid = true;
    req.warp_id = warp_id;
    req.entry = entry;
    req.dest_reg = dest_reg;
    req.pc = pc;
    req.issue_cycle = issue_cycle;
    req.raw_instruction = raw_instruction;
    req.active_mask = active_mask;
}

bool LoadGatherBufferFile::try_write(uint32_t warp_id, uint32_t entry,
                                     uint32_t lane_mask,
                                     const std::array<uint32_t, WARP_SIZE>& values,
                                     GatherWriteSource source) {
    // The atomic apply point of an extraction (§5.2.1), called when a granted
    // GATHER's array result lands.
    if (next_port_claimed_.value()) {
        // Unreachable while the invariant at next_port_claimed_ holds.
        if (source == GatherWriteSource::HIT) {
            stats_.gather_buffer_port_conflict_cycles++;
        }
        return false;
    }

    auto& buf = buffers_.next_mut()[row_of(warp_id, entry)];
    for (uint32_t i = 0; i < WARP_SIZE; ++i) {
        if ((lane_mask >> i) & 1u) {
            if (!buf.slot_valid[i]) {
                buf.filled_count++;
            }
            buf.values[i] = values[i];
            buf.slot_valid[i] = true;
        }
    }
    next_port_claimed_.drive(true);
    return true;
}

void LoadGatherBufferFile::seed_next() {
    seed_all();
}

void LoadGatherBufferFile::evaluate() {
    // Apply last cycle's claim: metadata and busy only, since the release or drop
    // that freed the buffer already cleared its lane fields.
    if (claim_request_.current().valid) {
        const auto& req = claim_request_.current();
        assert(!buffers_.current()[row_of(req.warp_id, req.entry)].busy &&
               "deferred claim landing on a busy gather buffer");
        auto& buf = buffers_.next_mut()[row_of(req.warp_id, req.entry)];
        buf.busy = true;
        buf.dest_reg = req.dest_reg;
        buf.pc = req.pc;
        buf.issue_cycle = req.issue_cycle;
        buf.raw_instruction = req.raw_instruction;
        buf.expected_mask = req.active_mask;
        buf.complete = false;
    }

    // The x0 drop (§5.2.1): a completed x0 buffer is released the cycle its
    // completion is visible, without presenting a writeback or advancing the
    // round-robin pointer. Any number may drop in one cycle.
    for (uint32_t row = 0; row < num_buffers(); ++row) {
        const auto& committed = buffers_.current()[row];
        if (!committed.busy || !committed.complete || committed.dest_reg != 0) {
            continue;
        }
        auto& dropped = buffers_.next_mut()[row];
        dropped.busy = false;
        dropped.complete = false;
        dropped.slot_valid.fill(false);
        dropped.filled_count = 0;
        stats_.loads_dropped_x0++;
        release_outstanding(row);
    }

    // The round-robin pick, only while no request is in flight; the pointer moves
    // only on an accepted writeback (§5.2.1).
    if (!wb_request_.current().valid) {
        const uint32_t rr = rr_pointer_.current();
        const uint32_t total = num_buffers();
        for (uint32_t i = 0; i < total; ++i) {
            const uint32_t row = (rr + i) % total;
            const auto& buf = buffers_.current()[row];
            if (!buf.busy || !buf.complete || buf.dest_reg == 0) continue;
            GatherWritebackRequest req;
            req.valid = true;
            req.row = row;
            req.cycles_left = LSU_GATHER_WB_REQUEST_CYCLES;
            wb_request_.set_next(req);
            break;
        }
    }
}

void LoadGatherBufferFile::commit() {
    next_port_claimed_.reset();

    // Apply the release consume_result() drove this tick.
    const auto& release = next_release_.value();
    if (release.valid) {
        auto& buf = buffers_.next_mut()[release.row];
        buf.busy = false;
        buf.complete = false;
        buf.slot_valid.fill(false);
        buf.filled_count = 0;
        release_outstanding(release.row);
        rr_pointer_.set_next((release.row + 1) % num_buffers());
        // The next pick fires next cycle, from the advanced pointer.
        wb_request_.set_next(GatherWritebackRequest{});
    }
    next_release_.reset();

    // Latch completion from the staged buffers. A completion against WARP_SIZE
    // would hang a divergent load (§2.6). The scan reads the const next() and
    // takes next_mut() only to write, since next_mut() marks the register dirty
    // (resources/timing_discipline.md § The dirty-flag skip).
    const std::size_t num_buffers = buffers_.next().size();
    for (std::size_t w = 0; w < num_buffers; ++w) {
        const auto& buf = buffers_.next()[w];
        if (!buf.busy || buf.complete) continue;
        if (buf.filled_count !=
            static_cast<uint32_t>(__builtin_popcount(buf.expected_mask))) {
            continue;
        }
        buffers_.next_mut()[w].complete = true;
    }

    // The request stands, with its data stable, once the countdown reaches zero.
    if (wb_request_.next().valid && wb_request_.next().cycles_left > 0) {
        wb_request_.next_mut().cycles_left--;
    }
    has_result_.set_next(wb_request_.next().valid &&
                         wb_request_.next().cycles_left == 0);

    commit_all();
}

void LoadGatherBufferFile::reset() {
    // reset_all() empties the buffer vector, so it is re-sized here.
    reset_all();
    buffers_.initialize(
        std::vector<LoadGatherBuffer>(num_warps_ * entries_per_warp_));
    next_port_claimed_.reset();
    next_release_.reset();
}

void LoadGatherBufferFile::flush() {
    reset();
}

WritebackEntry LoadGatherBufferFile::consume_result() {
    // The request names its buffer; the release is applied by commit().
    const GatherWritebackRequest& req = wb_request_.current();
    if (!req.valid || req.cycles_left != 0) {
        // Callers check current_has_result() first.
        return WritebackEntry{};
    }
    const auto& buf = buffers_.current()[req.row];
    WritebackEntry wb;
    wb.valid = true;
    wb.warp_id = warp_of(req.row);
    wb.dest_reg = buf.dest_reg;
    wb.values = buf.values;
    wb.source_unit = ExecUnit::LDST;
    wb.pc = buf.pc;
    wb.raw_instruction = buf.raw_instruction;
    wb.issue_cycle = buf.issue_cycle;
    wb.active_mask = buf.expected_mask;

    GatherReleaseRequest release;
    release.valid = true;
    release.row = req.row;
    next_release_.drive(release);
    return wb;
}

} // namespace gpu_sim
