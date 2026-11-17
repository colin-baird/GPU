#include "gpu_sim/timing/copy_engine.h"

#include <algorithm>
#include "gpu_sim/isa.h"
#include "gpu_sim/timing/scoreboard.h"
#include "gpu_sim/timing/shared_memory_unit.h"
#include "gpu_sim/timing/tensor_unit.h"
#include "gpu_sim/timing/writeback_arbiter.h"

#include <cassert>

namespace gpu_sim {

CopyEngine::CopyEngine(uint32_t fifo_depth, uint32_t max_inflight,
                       uint32_t num_mshrs, uint32_t line_size_bytes,
                       uint32_t num_banks, Stats& stats, bool dual_port)
    : fifo_depth_(fifo_depth),
      max_inflight_(max_inflight),
      num_mshrs_(num_mshrs),
      line_size_bytes_(line_size_bytes),
      write_group_bytes_(num_banks * 4u),
      dual_port_(dual_port),
      stats_(stats) {
    register_state(&fifo_, &fifo_pushes_total_, &rows_,
                   &next_row_, &rows_popped_total_, &slots_, &slot_alloc_,
                   &slot_free_, &inflight_lines_, &smem_write_owned_,
                   &row_ready_, &formatter_active_, &formatter_primed_);
    // reset_all() empties the vector, so reset() re-sizes it too.
    slots_.initialize(std::vector<LineSlot>(max_inflight_));
}

uint32_t CopyEngine::compute_row_lines(uint32_t row_src,
                                       uint32_t row_bytes) const {
    // The same function the issue-time row-length check uses (§2.7.2).
    return isa::copy_row_lines(row_src, row_bytes, line_size_bytes_);
}

uint32_t CopyEngine::compute_write_groups(uint32_t row_bytes) const {
    if (write_group_bytes_ == 0) return 1u;
    const uint32_t groups =
        (row_bytes + write_group_bytes_ - 1u) / write_group_bytes_;
    return groups == 0 ? 1u : groups;
}

void CopyEngine::accept(const DispatchInput& input, uint64_t cycle) {
    // The scheduler's copy-FIFO occupancy gate (§4.3) keeps the FIFO from
    // overflowing.
    assert(fifo_.current_size() + fifo_.pushes_staged() < fifo_depth_ &&
           "copy FIFO overflow -- scheduler gate must prevent this");
    CopyOp op;
    op.warp_id = input.warp_id;
    // The descriptor the functional model published in the trace (§2.7.2).
    op.src_base = input.trace.copy_src_base;
    op.dest_base = input.trace.copy_dest_base;
    op.row_stride = input.trace.copy_row_stride;
    const isa::CopyShapeFields shape =
        isa::unpack_copy_shape(input.trace.copy_shape_packed);
    op.row_bytes = shape.row_bytes;
    op.rows = shape.rows;
    op.mode = shape.mode;
    op.pc = input.pc;
    op.raw_instruction = input.decoded.raw;
    op.issue_cycle = cycle;
    // The issue-time PANIC_COPY_DESC check (§2.7.2) keeps illegal descriptors
    // out; one that got here would never start a row and hang the FIFO.
    assert(op.rows >= 1 && op.row_bytes >= 4 &&
           "illegal descriptor reached the copy engine -- the issue-time "
           "PANIC_COPY_DESC check must prevent this");
    fifo_.stage_push(op);
    accepted_this_cycle_.drive(true);
    // Boundary capture: the dispatch pull, as the FIFO entry latches it.
    if (boundary_trace_ != nullptr) {
        boundary_trace_->stage_op_accept(op.warp_id, op.src_base, op.dest_base,
                                         op.row_stride, op.row_bytes, op.rows,
                                         op.mode);
    }
}

void CopyEngine::evaluate() {
    smem_write_acquire_.reset();

    // Freeze at the top of evaluate (§4.6.2, Completion): the response pop and
    // the read request commit outside this unit's gated commit, so a frozen
    // cycle must stage nothing anywhere.
    frozen_this_cycle_.drive((wb_arbiter_ != nullptr) &&
                             wb_arbiter_->current_writeback_stalled());
    if (frozen_this_cycle_.value()) {
        return;
    }

    // A frozen cycle returned above, so the logical clock and the capture's
    // records advance only on evaluated cycles; commit() records the stall.
    ++logical_cycle_;
    if (boundary_trace_ != nullptr) {
        boundary_trace_->begin(sim_cycle_ != nullptr ? *sim_cycle_ : 0,
                               logical_cycle_);
        boundary_trace_->begin_cycle(logical_cycle_);
    }

    // REGISTERED opcoll->unit edge, pulled.
    if (opcoll_ != nullptr) {
        const auto& dispatched = opcoll_->current_output();
        if (dispatched && dispatched->decoded.target_unit == ExecUnit::COPY) {
            accept(*dispatched, sim_cycle_ != nullptr ? *sim_cycle_ : 0);
        }
    }

    // ---- (a) Response drain: pop at most one copy-range head -------------
    // The id range keeps this pop exclusive with the cache's, which ran
    // earlier in the sweep. The pop never waits on the write-port grant
    // (§5.3.4's deadlock-freedom argument).
    if (mem_if_ != nullptr && mem_if_->current_has_response()) {
        const MemoryResponse& resp = mem_if_->current_response_front();
        if (resp.mshr_id >= num_mshrs_) {
            const uint32_t slot = resp.mshr_id - num_mshrs_;
            assert(slot < slots_.next().size() &&
                   "copy response id outside the engine's line-buffer range");
            const LineSlot& s = slots_.next()[slot];
            assert(s.busy && "copy response for an unallocated line buffer");
            mem_if_->stage_response_pop();
            auto& rows = rows_.next_mut();
            const uint64_t origin = rows_popped_total_.next();
            assert(s.row_seq >= origin && s.row_seq - origin < rows.size() &&
                   "copy response maps outside the live row window");
            RowState& row = rows[static_cast<size_t>(s.row_seq - origin)];
            assert(row.lines_outstanding > 0 &&
                   "copy row line-outstanding underflow");
            --row.lines_outstanding;
            // The buffer stays held until its row is written (§4.6.2).
        }
    }

    // ---- (b) Write-port grant, row formatter, one group presentation -----
    // The grant is held while a complete row is ready and acquired only once
    // no SHST serialization is draining (§5.7). Grant and formatter both steer
    // on the registered readiness, so a cold acquire's latency hides inside
    // the priming (§4.6.2, Write cadence).
    {
        auto& rows = rows_.next_mut();
        const bool row_ready = row_ready_.current();
        const bool write_port_busy =
            shared_mem_unit_ != nullptr &&
            shared_mem_unit_->current_write_port_busy();
        // Single-port fallback (§5.7): streamer > engine > SIMT.
        const bool streamer_holds_port =
            !dual_port_ && tensor_unit_ != nullptr &&
            tensor_unit_->current_smem_owned();

        if (!smem_write_owned_.current() && row_ready && !write_port_busy &&
            !streamer_holds_port) {
            smem_write_owned_.set_next(true);
            smem_write_acquire_.drive(true);
            if (boundary_trace_ != nullptr) boundary_trace_->stage_smem_acquire();
        } else if (smem_write_owned_.current() && !row_ready) {
            smem_write_owned_.set_next(false);
            if (boundary_trace_ != nullptr) boundary_trace_->stage_smem_release();
        }

        // The formatter loads the front row when idle and ready, waiting on
        // neither the grant nor the ports, then primes for
        // kFormatterPrimeCycles; groups present only under the committed grant.
        const bool formatter_load = !formatter_active_.current() && row_ready;
        const bool present = formatter_active_.current() &&
                             formatter_primed_.current() == kFormatterPrimeCycles &&
                             smem_write_owned_.current();

        bool row_popped = false;
        if (present) {
            RowState& front = rows.front();
            assert(front.write_groups_left > 0);
            if (boundary_trace_ != nullptr) {
                // The front row belongs to the committed FIFO head, so its
                // group total follows from that descriptor's L.
                assert(!fifo_.current_empty());
                const uint32_t groups_total =
                    compute_write_groups(fifo_.current_front().row_bytes);
                boundary_trace_->stage_smem_write(
                    rows_popped_total_.next(),
                    groups_total - front.write_groups_left,
                    front.last_of_descriptor);
            }
            --front.write_groups_left;
            if (front.write_groups_left == 0) {
                const bool last = front.last_of_descriptor;
                const uint64_t row_seq = rows_popped_total_.next();
                // The row's buffers are released together (§4.6.2); they are
                // the ring's oldest `lines_total` slots.
                auto& slot_file = slots_.next_mut();
                const uint32_t lines = front.lines_total;
                assert(inflight_lines_.next() >= lines);
                for (uint32_t k = 0; k < lines; ++k) {
                    LineSlot& s =
                        slot_file[(slot_free_.next() + k) % max_inflight_];
                    assert(s.busy && s.row_seq == row_seq &&
                           "the ring's oldest slots must be this row's lines");
                    s.busy = false;
                }
                slot_free_.set_next((slot_free_.next() + lines) %
                                    max_inflight_);
                inflight_lines_.set_next(inflight_lines_.next() - lines);
                rows.pop_front();
                rows_popped_total_.set_next(row_seq + 1u);
                row_popped = true;
                row_written_this_cycle_.drive(true);
                if (last) {
                    // The descriptor's last write commits (§4.6.2); at most
                    // one completion per cycle.
                    assert(!fifo_.current_empty());
                    CompletionRequest req;
                    req.valid = true;
                    req.warp_id = fifo_.current_front().warp_id;
                    next_completion_.drive(req);
                }
            }
        }

        // A row's last group ends the session, so the next row re-primes.
        if (formatter_load) {
            formatter_active_.set_next(true);
            formatter_primed_.set_next(1);
        } else if (formatter_active_.current()) {
            if (formatter_primed_.current() < kFormatterPrimeCycles) {
                formatter_primed_.set_next(formatter_primed_.current() + 1u);
            }
            if (row_popped) {
                formatter_active_.set_next(false);
                formatter_primed_.set_next(0);
            }
        }
    }

    // ---- (c) Row walker: issue at most one covering line read ------------
    // Only when the cache left the request slot unstaged (§5.3.4); the cache's
    // staging has already run this sweep. The free-buffer gate reads committed
    // state, so buffers released this cycle are reusable next cycle.
    if (mem_if_ != nullptr && !fifo_.current_empty() &&
        inflight_lines_.current() < max_inflight_ &&
        !mem_if_->next_read_request_staged()) {
        const CopyOp& head = fifo_.current_front();
        auto& rows = rows_.next_mut();
        bool have_line = !rows.empty() && rows.back().lines_unissued > 0;
        // §4.6.2, Row window. The free-buffer gate always binds first; the
        // term mirrors the hardware's.
        const bool window_has_room =
            rows.size() < static_cast<size_t>(max_inflight_) + 1u;
        if (!have_line && window_has_room && next_row_.next() < head.rows) {
            // Reads pipeline across rows (§4.6.2).
            const uint32_t r = next_row_.next();
            const uint32_t row_src = head.src_base + r * head.row_stride;
            RowState rs;
            rs.next_line_addr = (row_src - (row_src % line_size_bytes_)) /
                                line_size_bytes_;
            rs.lines_total = compute_row_lines(row_src, head.row_bytes);
            rs.lines_unissued = rs.lines_total;
            rs.write_groups_left = compute_write_groups(head.row_bytes);
            rs.last_of_descriptor = (r + 1u == head.rows);
            rows.push_back(rs);
            next_row_.set_next(r + 1u);
            have_line = rs.lines_unissued > 0;
        }
        if (have_line) {
            auto& slot_file = slots_.next_mut();
            const uint32_t slot = slot_alloc_.next();
            assert(slot < max_inflight_ && !slot_file[slot].busy &&
                   "a committed free buffer implies the ring's next slot is "
                   "free -- buffers are claimed and released in ring order");
            slot_alloc_.set_next((slot + 1u) % max_inflight_);
            RowState& row = rows.back();
            const uint64_t row_seq =
                rows_popped_total_.next() + rows.size() - 1u;
            mem_if_->set_next_read_request(row.next_line_addr,
                                           num_mshrs_ + slot);
            slot_file[slot].busy = true;
            slot_file[slot].row_seq = row_seq;
            // Boundary capture: the same id appears on the memory stream's
            // MEM_RD_REQ, which joins the two streams.
            if (boundary_trace_ != nullptr) {
                boundary_trace_->stage_line_issue(row_seq, row.next_line_addr,
                                                  num_mshrs_ + slot);
            }
            ++row.next_line_addr;
            --row.lines_unissued;
            ++row.lines_outstanding;
            inflight_lines_.set_next(inflight_lines_.next() + 1u);
            line_read_this_cycle_.drive(true);
        }
    }

    // ---- The registered readiness look-ahead ------------------------------
    // Read by (b) next cycle (§4.6.2, Write cadence).
    {
        const std::deque<RowState>& rows = rows_.next();
        row_ready_.set_next(!rows.empty() &&
                            rows.front().lines_outstanding == 0 &&
                            rows.front().lines_unissued == 0);
    }

    // Folded into Stats by commit(). `mem_wait`: work, no row written, and a
    // read outstanding; outstanding reads come from the row window, since a
    // buffer stays claimed after its line has landed.
    const std::deque<RowState>& window = rows_.next();
    const bool read_outstanding =
        std::any_of(window.begin(), window.end(), [](const RowState& row) {
            return row.lines_outstanding != 0;
        });
    const bool has_work = !fifo_.current_empty() || accepted_this_cycle_.value();
    engine_busy_this_cycle_.drive(has_work);
    mem_wait_this_cycle_.drive(has_work && !row_written_this_cycle_.value() &&
                               read_outstanding);
}

void CopyEngine::commit() {
    // A completion is raised only by an unfrozen evaluate(), and both phases
    // read the same freeze sample, so this gate never defers a decrement
    // (§4.6.2, §8). Un-freezing the walker would require moving the decrement
    // above this gate.
    if (frozen_this_cycle_.value()) {
        // Only the frozen real cycle is recorded; nothing was staged.
        if (boundary_trace_ != nullptr) {
            boundary_trace_->record_stall(sim_cycle_ != nullptr ? *sim_cycle_
                                                               : 0);
        }
        return;
    }

    if (next_completion_.value().valid) {
        fifo_.stage_pop();
        // The walker only runs the committed head, so the next head's rows
        // are unstarted.
        next_row_.set_next(0);
        if (scoreboard_ != nullptr) {
            scoreboard_->decrement_outstanding_copy(
                next_completion_.value().warp_id);
        }
        // Boundary capture: the per-warp decrement, at the commit driving it.
        if (boundary_trace_ != nullptr) {
            boundary_trace_->stage_completion(next_completion_.value().warp_id);
        }
        stats_.copy_descriptors_completed++;
    }
    next_completion_.reset();

    {
        // Committed occupancy, the one this cycle ran with.
        const size_t occ = std::min<size_t>(inflight_lines_.current(),
                                            Stats::kCopyInflightHistBins - 1);
        stats_.copy_inflight_histogram[occ]++;
    }
    if (engine_busy_this_cycle_.value()) stats_.copy_engine_busy_cycles++;
    if (mem_wait_this_cycle_.value()) stats_.copy_mem_wait_cycles++;
    if (row_written_this_cycle_.value()) stats_.copy_rows_written++;
    if (line_read_this_cycle_.value()) stats_.copy_line_reads++;
    if (accepted_this_cycle_.value()) {
        fifo_pushes_total_.set_next(fifo_pushes_total_.next() + 1);
    }

    accepted_this_cycle_.reset();
    engine_busy_this_cycle_.reset();
    mem_wait_this_cycle_.reset();
    row_written_this_cycle_.reset();
    line_read_this_cycle_.reset();

    // This cycle committed, so its staged boundary records are flushed.
    if (boundary_trace_ != nullptr) {
        boundary_trace_->commit_cycle();
    }

    commit_all();
}

void CopyEngine::reset() {
    reset_all();
    // reset_all() empties the slot vector.
    slots_.initialize(std::vector<LineSlot>(max_inflight_));
    accepted_this_cycle_.reset();
    engine_busy_this_cycle_.reset();
    mem_wait_this_cycle_.reset();
    row_written_this_cycle_.reset();
    line_read_this_cycle_.reset();
    next_completion_.reset();
    smem_write_acquire_.reset();
    frozen_this_cycle_.reset();
    logical_cycle_ = 0;
}

WritebackEntry CopyEngine::consume_result() {
    assert(false && "CopyEngine::consume_result() must never be called -- "
                    "COPY is off-arbiter; the engine writes only the "
                    "scratchpad (spec sec 4.6.2, 4.7)");
    return WritebackEntry{};
}

} // namespace gpu_sim
