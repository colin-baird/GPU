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
    // Size the line-buffer / response-id slot file once. reset() re-sizes it
    // for the same reason DRAMSim3Memory re-sizes read_assembly_: reset_all()
    // default-constructs the vector empty.
    slots_.initialize(std::vector<LineSlot>(max_inflight_));
}

uint32_t CopyEngine::compute_row_lines(uint32_t row_src,
                                       uint32_t row_bytes) const {
    // The shared closed form (isa.h): the walker's covering-read count and the
    // issue-stage bound that keeps a row inside the line-buffer file (spec sec
    // 2.7.2) are one function, so a row cannot cost one thing at issue and
    // another here.
    return isa::copy_row_lines(row_src, row_bytes, line_size_bytes_);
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

    // Freeze (spec sec 4.6.2, 4.7). Sample the arbiter's REGISTERED writeback
    // stall ONCE here; commit() re-reads this same sample. The engine is a
    // canonical frozen unit, but unlike the other five it touches two UNGATED
    // cross-stage resources during evaluate(): the shared response FIFO
    // (stage_response_pop) and the memory interface's read-request PulseReg.
    // Both commit outside this unit's gated commit_all(), so a staged action
    // on a frozen cycle would apply while the matching bookkeeping was
    // discarded -- the shared_mem_fifo_ loss bug in miniature. The freeze is
    // therefore applied at the TOP OF EVALUATE (the literal RTL
    // `wr_en && !wb_stall_q` AND-gate, the LdStUnit precedent) rather than only
    // at commit: on a frozen cycle nothing is staged anywhere, no row advances,
    // no completion fires, and the committed grant simply holds -- so the
    // cycle re-evaluates identically once the freeze clears.
    frozen_this_cycle_.drive((wb_arbiter_ != nullptr) &&
                             wb_arbiter_->current_writeback_stalled());
    if (frozen_this_cycle_.value()) {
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
            // The BUFFER IS NOT FREED HERE. It holds the returned line until
            // the row it covers has been written (spec sec 4.6.2, Line
            // buffers) -- the engine sustains max_inflight_ RESIDENT lines,
            // not max_inflight_ outstanding reads.
        }
    }

    // ---- (b) Write-port grant, row formatter, one group presentation -----
    // Mirror of the tensor streamer's read-port grant with the roles swapped
    // (spec sec 5.7). The engine requests the grant only when it has at
    // least one COMPLETE row to write, holds it across back-to-back ready
    // rows, and releases it as soon as none is pending. Before acquiring it
    // reads the SharedMemoryUnit's COMMITTED write-port-busy predicate, so an
    // in-flight SHST bank-conflict serialization finishes draining first --
    // the engine never truncates one.
    //
    // Readiness is READ REGISTERED (spec sec 4.6.2, Write cadence): this is
    // the predicate the END of the previous evaluate() computed over the row
    // window's next state, so the response pop that completes a row is a
    // cycle behind everything below. The grant and the formatter both steer
    // on it, which is why a cold acquire's priming and its one-cycle grant
    // latency overlap instead of adding up.
    {
        auto& rows = rows_.next_mut();
        const bool row_ready = row_ready_.current();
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

        // The FORMATTER SESSION (spec sec 4.6.2, Write cadence). It loads the
        // front row on the first cycle it is idle and readiness stands -- one
        // cycle behind the pop that made the row ready, and one behind the
        // presentation that ended the previous row's session -- then primes
        // for kFormatterPrimeCycles before any group can be presented. The
        // load waits on neither the grant nor the write ports, so a cold
        // acquire's grant latency disappears inside the priming and only a
        // port already busy with a draining SHST can hold the first group
        // back.
        const bool formatter_load = !formatter_active_.current() && row_ready;
        const bool present = formatter_active_.current() &&
                             formatter_primed_.current() == kFormatterPrimeCycles &&
                             smem_write_owned_.current();

        // A row group is presented only under the COMMITTED grant (a
        // REGISTERED read: one cycle to acquire, exactly as the streamer's
        // fill start gates on smem_owned_.current()).
        bool row_popped = false;
        if (present) {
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
                const uint64_t row_seq = rows_popped_total_.next();
                // The row is written, so its line buffers are released -- all
                // of them, together, which is the whole of the buffers'
                // lifetime (spec sec 4.6.2, Line buffers). They are the ring's
                // oldest `lines_total` slots by construction (rows retire in
                // issue order and a row's lines are contiguous in the ring), so
                // the free pointer advances by that count rather than the file
                // being searched.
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

        // The formatter's next state. A load starts the priming count; the
        // count then saturates; the presentation of a row's last group ends
        // the session, so the NEXT row -- ready or not -- re-primes from
        // scratch and back-to-back rows are separated by the priming, never
        // by a residency check.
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
    // Cache priority on the shared request slot (spec sec 5.3.4): the engine
    // stages a read only on cycles the cache left the slot unstaged. The
    // cache/mem_if carve-out and drain_write_buffer() have already run this
    // sweep, so the slot's state is final when read here.
    //
    // The free-buffer gate is a COMMITTED read: buffers released by this
    // cycle's row write are reusable from the NEXT cycle, not this one. The
    // difference only shows with the file saturated, which is where it is
    // worth being exact.
    if (mem_if_ != nullptr && !fifo_.current_empty() &&
        inflight_lines_.current() < max_inflight_ &&
        !mem_if_->next_read_request_staged()) {
        const CopyOp& head = fifo_.current_front();
        auto& rows = rows_.next_mut();
        bool have_line = !rows.empty() && rows.back().lines_unissued > 0;
        // The row window is BOUNDED (spec sec 4.6.2, Row window): the walker
        // stalls rather than starting a row it has no window entry for. The
        // bound is UNREACHABLE and mirrored anyway -- a row enters the window
        // only on the line issue that claims its first buffer, so the window
        // can never hold more rows than the buffer file holds lines and the
        // free-buffer gate above stops the walker one entry sooner. The
        // hardware carries the same term for the same reason.
        const bool window_has_room =
            rows.size() < static_cast<size_t>(max_inflight_) + 1u;
        if (!have_line && window_has_room && next_row_.next() < head.rows) {
            // Start the next row: reads are pipelined ACROSS rows, so the
            // walker runs ahead into later rows while earlier ones are still
            // in flight, bounded only by the in-flight budget.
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

    // ---- The registered readiness look-ahead ------------------------------
    // "The front row's covering lines have all been issued and have all
    // returned", evaluated over the row window's NEXT state -- every mutation
    // of this cycle is already in it -- and read by (b) next cycle (spec sec
    // 4.6.2, Write cadence). Only the newest row can hold unissued lines, so
    // the front entry answers both halves on its own.
    {
        const std::deque<RowState>& rows = rows_.next();
        row_ready_.set_next(!rows.empty() &&
                            rows.front().lines_outstanding == 0 &&
                            rows.front().lines_unissued == 0);
    }

    // Utilization scratch flags, folded into Stats by commit() so a
    // re-evaluated stalled cycle cannot double-count. `mem_wait` is "the
    // engine has work but wrote no row this cycle while a line read is
    // outstanding" -- the memory-latency exposure the deeper in-flight budget
    // exists to hide. The outstanding-READ count is the row window's, not the
    // buffer occupancy: a buffer stays claimed after its line has landed, so
    // counting busy buffers here would charge memory for the write path's
    // cycles too.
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
    // COPY is a canonical frozen unit (spec sec 4.6.2): on a frozen cycle no
    // row advances and no completion fires. evaluate() already early-returned
    // (nothing was staged anywhere, including the ungated cross-stage FIFO
    // and request slot), so this gate only has to skip the flip and the
    // per-cycle counters.
    //
    // THE OUTSTANDING-COPY DECREMENT IS THEREFORE ALREADY OUTSIDE THE FREEZE
    // (spec sec 4.6.2, 8), by construction rather than by placement. The
    // contract is that a completion's per-warp decrement fires on the cycle the
    // completion occurs, frozen or not; here the completion is generated inside
    // this unit's own frozen evaluate(), so it can only ever be raised on a
    // cycle that is NOT frozen -- and both phases read the SAME sample, taken
    // once at the top of evaluate(), so they can never disagree about it. A
    // completion and its decrement thus always land on the same, unfrozen
    // cycle: this early return never defers one. Un-freezing the row walker
    // would change that, and the decrement would then need to move above this
    // gate behind a once-only latch (the TensorUnit shape).
    if (frozen_this_cycle_.value()) {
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
