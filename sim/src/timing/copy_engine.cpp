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
                   &next_row_, &rows_popped_total_, &slots_, &inflight_lines_,
                   &smem_write_owned_);
    // Size the line-buffer / response-id slot file once. reset() re-sizes it
    // for the same reason DRAMSim3Memory re-sizes read_assembly_: reset_all()
    // default-constructs the vector empty.
    slots_.initialize(std::vector<LineSlot>(max_inflight_));
}

uint32_t CopyEngine::compute_row_lines(uint32_t row_src,
                                       uint32_t row_bytes) const {
    // Spec sec 4.6.2: ceil((offset_in_line + L) / cache_line_size_bytes),
    // where offset_in_line = (G + r*S) mod cache_line_size_bytes. An
    // unaligned row start is what makes a <=128 B extent cost two reads.
    if (line_size_bytes_ == 0 || row_bytes == 0) return 0;
    const uint32_t offset = row_src % line_size_bytes_;
    return (offset + row_bytes + line_size_bytes_ - 1u) / line_size_bytes_;
}

uint32_t CopyEngine::compute_write_groups(uint32_t row_bytes) const {
    // Spec sec 4.6.2: ceil(L / (4 * shared_mem_banks)) conflict-free bank-row
    // writes, one per port-owned cycle. Every row is at least one group --
    // a legal descriptor has L >= 4 (spec sec 2.7.2).
    if (write_group_bytes_ == 0) return 1u;
    const uint32_t groups =
        (row_bytes + write_group_bytes_ - 1u) / write_group_bytes_;
    return groups == 0 ? 1u : groups;
}

void CopyEngine::accept(const DispatchInput& input, uint64_t cycle) {
    // Writes only into the staged slot. The scheduler's copy-FIFO occupancy
    // gate (spec sec 4.3) guarantees the FIFO is never full when this is
    // called.
    assert(fifo_.current_size() + fifo_.pushes_staged() < fifo_depth_ &&
           "copy FIFO overflow -- scheduler gate must prevent this");
    CopyOp op;
    op.warp_id = input.warp_id;
    // The descriptor the functional model resolved and published at execute
    // (spec sec 2.7.2). The timing engine never reads functional-model state.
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
    // The issue-time legality gate (PANIC_COPY_DESC, spec sec 2.7.2) rejects
    // R < 1 and L < 4 before the descriptor can commit, and the panic cascade
    // drops anything still in the issue->accept travel window -- so an
    // illegal descriptor can never reach the walker. Asserted because the
    // walker would otherwise never start a row and the FIFO would never
    // drain, turning a decode/legality bug into a silent hang.
    assert(op.rows >= 1 && op.row_bytes >= 4 &&
           "illegal descriptor reached the copy engine -- the issue-time "
           "PANIC_COPY_DESC check must prevent this");
    fifo_.stage_push(op);
    accepted_this_cycle_.drive(true);
    // Boundary capture (observation-only): the row-7 dispatch pull, snapshot
    // as the FIFO entry latches it.
    if (boundary_trace_ != nullptr) {
        boundary_trace_->stage_op_accept(op.warp_id, op.src_base, op.dest_base,
                                         op.row_stride, op.row_bytes, op.rows,
                                         op.mode);
    }
}

void CopyEngine::evaluate() {
    // Top-of-evaluate de-assert of the same-cycle acquire wire (Wire
    // convention): re-driven below if the grant is staged this cycle.
    smem_write_acquire_.reset();

    // Writeback-stall freeze (spec sec 4.6.2, 4.7). The engine is a canonical
    // frozen unit, but unlike the other five it touches two UNGATED
    // cross-stage resources during evaluate(): the shared response FIFO
    // (stage_response_pop) and the memory interface's read-request PulseReg.
    // Both commit outside this unit's gated commit_all(), so a staged action
    // on a frozen cycle would apply while the matching bookkeeping was
    // discarded -- the shared_mem_fifo_ loss bug in miniature. The freeze is
    // therefore applied at the TOP OF EVALUATE (the literal RTL
    // `wr_en && !stall` AND-gate, the LdStUnit precedent) rather than only at
    // commit: on a stalled cycle nothing is staged anywhere, no row advances,
    // no completion fires, and the committed grant simply holds -- so the
    // cycle re-evaluates identically once the stall clears.
    if (wb_arbiter_ != nullptr && wb_arbiter_->next_writeback_stall()) {
        return;
    }

    // Boundary-capture time base. The freeze gate above IS the hook point the
    // capture's freeze-idempotency rests on: a frozen cycle returns before the
    // logical clock advances and before any record is staged, so commit()
    // records that real cycle as a STALL and the logical stream is untouched.
    // The header's ANCHOR pins the logical-to-real correspondence at the first
    // evaluated cycle.
    ++logical_cycle_;
    if (boundary_trace_ != nullptr) {
        boundary_trace_->begin(sim_cycle_ != nullptr ? *sim_cycle_ : 0,
                               logical_cycle_);
        boundary_trace_->begin_cycle(logical_cycle_);
    }

    // REGISTERED opcoll->unit edge via the pull model (the TENSOR precedent).
    if (opcoll_ != nullptr) {
        const auto& dispatched = opcoll_->current_output();
        if (dispatched && dispatched->decoded.target_unit == ExecUnit::COPY) {
            accept(*dispatched, sim_cycle_ != nullptr ? *sim_cycle_ : 0);
        }
    }

    // ---- (a) Response drain: pop at most one copy-range head -------------
    // Shared response FIFO, disjoint head ownership by id range (spec sec
    // 5.3.4). The cache's handle_responses() ran earlier in this sweep and
    // LEFT a copy-range head un-popped; a cache-range head it may already
    // have staged a pop for is still the committed front here, so the range
    // check is what keeps the two pops mutually exclusive. The pop is
    // unconditional bookkeeping -- it never waits on the write-port grant --
    // which is the deadlock-freedom argument of spec sec 5.3.4(a).
    if (mem_if_ != nullptr && mem_if_->current_has_response()) {
        const MemoryResponse& resp = mem_if_->current_response_front();
        if (resp.mshr_id >= num_mshrs_) {
            const uint32_t slot = resp.mshr_id - num_mshrs_;
            assert(slot < slots_.next().size() &&
                   "copy response id outside the engine's line-buffer range");
            LineSlot& s = slots_.next_mut()[slot];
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
            s.busy = false;
            inflight_lines_.set_next(inflight_lines_.next() - 1u);
        }
    }

    // ---- (b) Scratchpad write-port grant + one row-group write -----------
    // Mirror of the tensor streamer's read-port grant with the roles swapped
    // (spec sec 5.7). The engine requests the grant only when it has at
    // least one COMPLETE row to write, holds it across back-to-back ready
    // rows, and releases it as soon as none is pending. Before acquiring it
    // reads the SharedMemoryUnit's COMMITTED write-port-busy predicate, so an
    // in-flight SHST bank-conflict serialization finishes draining first --
    // the engine never truncates one.
    {
        auto& rows = rows_.next_mut();
        const bool row_ready = !rows.empty() &&
                               rows.front().lines_outstanding == 0 &&
                               rows.front().lines_unissued == 0;
        const bool write_port_busy =
            shared_mem_unit_ != nullptr &&
            shared_mem_unit_->current_write_port_busy();
        // Single-port fallback (spec sec 5.7): one shared port per bank,
        // exactly one owner at a time, ordered streamer > engine > SIMT --
        // so the engine may not acquire while the tensor streamer holds its
        // grant. Under the default dual-port banks the streamer owns only
        // the READ ports and the two proceed concurrently.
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

        // A row group is written only under the COMMITTED grant (a REGISTERED
        // read: one cycle to acquire, exactly as the streamer's fill start
        // gates on smem_owned_.current()).
        if (smem_write_owned_.current() && row_ready) {
            RowState& front = rows.front();
            assert(front.write_groups_left > 0);
            if (boundary_trace_ != nullptr) {
                // The front row is always a row of the committed FIFO head, so
                // its total group count is a pure function of that
                // descriptor's L (spec sec 4.6.2) -- the walker carries no
                // per-row total, and the capture does not make it carry one.
                // The front row's absolute index is the pop count so far.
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
                rows.pop_front();
                rows_popped_total_.set_next(rows_popped_total_.next() + 1u);
                row_written_this_cycle_.drive(true);
                if (last) {
                    // Completion: the descriptor's LAST scratchpad write
                    // commits this cycle (spec sec 4.6.2). At most one
                    // completion per cycle by construction -- one row group
                    // is written per port-owned cycle.
                    assert(!fifo_.current_empty());
                    CompletionRequest req;
                    req.valid = true;
                    req.warp_id = fifo_.current_front().warp_id;
                    next_completion_.drive(req);
                }
            }
        }
    }

    // ---- (c) Row walker: issue at most one covering line read ------------
    // Cache priority on the shared request slot (spec sec 5.3.4): the engine
    // stages a read only on cycles the cache left the slot unstaged. The
    // cache/mem_if carve-out and drain_write_buffer() have already run this
    // sweep, so the slot's state is final when read here.
    if (mem_if_ != nullptr && !fifo_.current_empty() &&
        inflight_lines_.next() < max_inflight_ &&
        !mem_if_->next_read_request_staged()) {
        const CopyOp& head = fifo_.current_front();
        auto& rows = rows_.next_mut();
        bool have_line = !rows.empty() && rows.back().lines_unissued > 0;
        if (!have_line && next_row_.next() < head.rows) {
            // Start the next row: reads are pipelined ACROSS rows, so the
            // walker runs ahead into later rows while earlier ones are still
            // in flight, bounded only by the in-flight budget.
            const uint32_t r = next_row_.next();
            const uint32_t row_src = head.src_base + r * head.row_stride;
            RowState rs;
            rs.next_line_addr = (row_src - (row_src % line_size_bytes_)) /
                                line_size_bytes_;
            rs.lines_unissued = compute_row_lines(row_src, head.row_bytes);
            rs.write_groups_left = compute_write_groups(head.row_bytes);
            rs.last_of_descriptor = (r + 1u == head.rows);
            rows.push_back(rs);
            next_row_.set_next(r + 1u);
            have_line = rs.lines_unissued > 0;
        }
        if (have_line) {
            auto& slot_file = slots_.next_mut();
            uint32_t slot = max_inflight_;
            for (uint32_t i = 0; i < max_inflight_; ++i) {
                if (!slot_file[i].busy) { slot = i; break; }
            }
            assert(slot < max_inflight_ &&
                   "inflight_lines_ < max_inflight_ implies a free slot");
            RowState& row = rows.back();
            const uint64_t row_seq =
                rows_popped_total_.next() + rows.size() - 1u;
            mem_if_->set_next_read_request(row.next_line_addr,
                                           num_mshrs_ + slot);
            slot_file[slot].busy = true;
            slot_file[slot].row_seq = row_seq;
            // Boundary capture: the AGU's output, and the join back to the
            // MEMORY stream -- the same id travels on that stream's
            // MEM_RD_REQ, so a replay recovers (descriptor, row, line) for
            // every copy-range transport record without either stream growing
            // a record kind.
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

    // Utilization scratch flags, folded into Stats by commit() so a
    // re-evaluated stalled cycle cannot double-count. `mem_wait` is "the
    // engine has work but wrote no row this cycle while a line read is
    // outstanding" -- the memory-latency exposure the deeper in-flight budget
    // exists to hide.
    const bool has_work = !fifo_.current_empty() || accepted_this_cycle_.value();
    engine_busy_this_cycle_.drive(has_work);
    mem_wait_this_cycle_.drive(has_work && !row_written_this_cycle_.value() &&
                               inflight_lines_.next() != 0);
}

void CopyEngine::commit() {
    // COPY is a canonical frozen unit (spec sec 4.6.2): on a stalled cycle no
    // row advances and no completion fires. evaluate() already early-returned
    // (nothing was staged anywhere, including the ungated cross-stage FIFO
    // and request slot), so this gate only has to skip the flip and the
    // per-cycle counters.
    if (wb_arbiter_ != nullptr && wb_arbiter_->next_writeback_stall()) {
        // The frozen cycle is the boundary capture's logical->real map: this
        // unit staged nothing (evaluate() early-returned at its top) and its
        // logical clock did not advance, so only the frozen REAL cycle is
        // recorded.
        if (boundary_trace_ != nullptr) {
            boundary_trace_->record_stall(sim_cycle_ != nullptr ? *sim_cycle_
                                                               : 0);
        }
        return;
    }

    if (next_completion_.value().valid) {
        fifo_.stage_pop();
        // The head descriptor retires: restart the row walker for whichever
        // descriptor becomes the head. Its rows cannot have been started yet
        // -- the walker only ever runs the committed FIFO front.
        next_row_.set_next(0);
        if (scoreboard_ != nullptr) {
            scoreboard_->decrement_outstanding_copy(
                next_completion_.value().warp_id);
        }
        // Boundary capture: the row-26 backward per-warp decrement, recorded
        // at the commit that drives it.
        if (boundary_trace_ != nullptr) {
            boundary_trace_->stage_completion(next_completion_.value().warp_id);
        }
        stats_.copy_descriptors_completed++;
    }
    next_completion_.reset();

    {
        // Sampled at commit, after the cycle's slot claims and releases have
        // been folded in, so the bin is the occupancy the cycle actually ran
        // with.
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

    // This cycle committed, so its staged boundary records are real: flush
    // them in the schema's fixed stream order.
    if (boundary_trace_ != nullptr) {
        boundary_trace_->commit_cycle();
    }

    commit_all();
}

void CopyEngine::reset() {
    reset_all();
    // reset_all() default-constructs the slot vector empty; re-size it so a
    // post-reset evaluate() indexes a valid slot file.
    slots_.initialize(std::vector<LineSlot>(max_inflight_));
    accepted_this_cycle_.reset();
    engine_busy_this_cycle_.reset();
    mem_wait_this_cycle_.reset();
    row_written_this_cycle_.reset();
    line_read_this_cycle_.reset();
    next_completion_.reset();
    smem_write_acquire_.reset();
    logical_cycle_ = 0;
}

WritebackEntry CopyEngine::consume_result() {
    assert(false && "CopyEngine::consume_result() must never be called -- "
                    "COPY is off-arbiter; the engine writes only the "
                    "scratchpad (spec sec 4.6.2, 4.7)");
    return WritebackEntry{};
}

} // namespace gpu_sim
