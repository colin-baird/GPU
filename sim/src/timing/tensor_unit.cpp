#include "gpu_sim/timing/tensor_unit.h"
#include "gpu_sim/timing/scoreboard.h"
#include "gpu_sim/timing/tensor_boundary_trace.h"
#include "gpu_sim/timing/shared_memory_unit.h"
#include "gpu_sim/timing/tmem_hazard_tracker.h"
#include "gpu_sim/timing/writeback_arbiter.h"

#include <algorithm>
#include <cassert>
#include <iostream>

namespace gpu_sim {

// TMEMZ completion offset from its execute cycle S: the overwrite is driven at S+1 and
// presented, which is completion, at S+2 (spec sec 4.6.1). A TMEMLD with a B-row burst
// completes at S+B+1 (compute_completion()). For both moves the successor's chain point is
// completion - 1 and the last burst cycle is completion - 2; the code below relies on both.
constexpr uint64_t kMoveCompletionOffset = 2;

// Bank-conflict degree of `count` concurrently presented word addresses, through the
// scratchpad's own bank_conflict_degree() (spec sec 5.7).
static uint32_t degree_of(const std::array<uint32_t, WARP_SIZE>& addrs,
                          uint32_t count, uint32_t num_banks) {
    if (count == 0) return 1;
    const uint32_t mask =
        count >= WARP_SIZE ? 0xFFFFFFFFu : ((1u << count) - 1u);
    return bank_conflict_degree(addrs, num_banks, mask);
}

StreamBankAnalysis analyze_stream_banks(InstructionType type, uint32_t a_base,
                                        uint32_t b_base, uint32_t array_dim,
                                        uint32_t num_banks) {
    // Fill model (spec sec 4.6.1): A and B are read on separate cycles, so only C1 and the
    // intra-stream C3 apply. C1 keeps every fill fixed-length; a tile straddling a bank row
    // would cost one more read.
    StreamBankAnalysis out;
    const uint32_t row_bytes = num_banks * 4u;
    if (row_bytes == 0 || array_dim == 0) return out;

    const bool reads_smem = (type == InstructionType::TMMA ||
                             type == InstructionType::TMEM_LOAD);
    if (!reads_smem) return out;  // TMEMZ touches no SMEM.

    // TMEMLD carries one operand; TMMA carries both.
    out.align_violation = (a_base % row_bytes) != 0u;
    if (type == InstructionType::TMMA) {
        out.align_violation =
            out.align_violation || (b_base % row_bytes) != 0u;
    }

    // C3: one aligned fill read must occupy every bank exactly once. A failure means the
    // row geometry (num_banks 4-byte words) is broken, not that software staged badly.
    if (num_banks <= WARP_SIZE) {
        std::array<uint32_t, WARP_SIZE> row{};
        const uint32_t row_base = a_base - (a_base % row_bytes);
        for (uint32_t w = 0; w < num_banks; ++w) row[w] = row_base + w * 4u;
        const uint32_t deg = degree_of(row, num_banks, num_banks);
        out.intrastream_violation = (deg != 1u);
        out.worst_degree = deg;
    }

    // conflict_cycles stays 0: a fill cannot serialize. An unaligned base
    // costs an extra FETCH (compute_tile_fetches), never a bank conflict.
    return out;
}

void TensorUnit::accept(const DispatchInput& input, uint64_t cycle) {
    // Writes only into the staged slot. The scheduler's tensor-FIFO
    // occupancy gate (spec sec 4.3) guarantees the FIFO is never full when
    // this is called.
    assert(fifo_.current_size() + fifo_.pushes_staged() < fifo_depth_ &&
           "tensor FIFO overflow -- scheduler gate must prevent this");
    TensorOp op;
    op.type = input.decoded.type;
    op.warp_id = input.warp_id;
    op.tmem_row = input.decoded.tmem_row;
    // The issue-time-resolved row (spec sec 2.2), captured by the functional model.
    op.effective_row = static_cast<uint16_t>(input.trace.tensor_row);
    op.tmma_hi = input.decoded.tmma_hi;
    op.pc = input.pc;
    op.raw_instruction = input.decoded.raw;
    op.issue_cycle = cycle;
    // Operand bases the functional model captured at issue, read from lane 0 (spec sec 2.2).
    op.a_base = input.trace.tensor_a_base;
    op.b_base = input.trace.tensor_b_base;
    fifo_.stage_push(op);
    accepted_this_cycle_.drive(true);
    // Boundary capture of the dispatch pull, where the FIFO record is latched.
    // logical_cycle_.next() is this evaluate's logical cycle.
    if (boundary_trace_ != nullptr) {
        boundary_trace_->stage_op_accept(logical_cycle_.next(), op.type,
                                         op.warp_id, op.effective_row,
                                         op.tmma_hi, op.a_base, op.b_base);
    }
}

// In-array latency L = input stage + 2*array_dim + MAC pipe; a TMMA completes when its last
// accumulate write is presented, at S + array_dim + L + rmw_pipeline_depth_ (S + 55 at the
// defaults). Spec sec 4.6.1, timing constants.
uint64_t TensorUnit::array_latency() const {
    return array_input_stage_depth_ + 2 * array_dim_ + mac_pipeline_depth_;
}

uint64_t TensorUnit::tmma_completion_offset() const {
    return array_dim_ + array_latency() + rmw_pipeline_depth_;
}

// TMEM accumulate-read schedule (spec sec 4.3, 7.1). Output row i exits the array, and its
// old value is read, at S+1+i+L, so a TMMA completing at C reads on
// [C - (rmw_pipeline_depth_ + array_dim - 1), C - rmw_pipeline_depth_], row effective_row +
// (t - window_start); the half select picks columns, so tmma_hi is ignored. Only scheduled
// entries are scanned: a queued entry's first read is more than
// WarpScheduler::kTmemrdExecuteLookahead cycles away.
std::optional<uint32_t> TensorUnit::accumulate_read_parity(uint64_t t) const {
    if (array_dim_ == 0) return std::nullopt;
    const auto& sched = scheduled_.current();
    const auto& queue = fifo_.current();
    const size_t count = std::min(sched.size(), queue.size());
    for (size_t i = 0; i < count; ++i) {
        // TMEMLD/TMEMZ overwrite their row: no accumulate read, no RMW.
        if (sched[i].type != InstructionType::TMMA) continue;
        const uint64_t completion = sched[i].completion_cycle;
        if (completion < rmw_pipeline_depth_) continue;
        const uint64_t window_end = completion - rmw_pipeline_depth_;
        if (window_end + 1 < array_dim_) continue;
        const uint64_t window_start = window_end - (array_dim_ - 1);
        if (t < window_start || t > window_end) continue;
        const uint64_t row =
            static_cast<uint64_t>(queue[i].effective_row) + (t - window_start);
        return static_cast<uint32_t>(row & 1u);
    }
    return std::nullopt;
}

// The write side of the same window: rmw_pipeline_depth_ cycles behind the reads, on
// [C - (array_dim - 1), C], the write at C being the op's last. Back-to-back TMMAs start
// array_dim apart, so windows abut and at most one write exists per cycle.
TensorUnit::TmemWriteEvent TensorUnit::compute_tmem_write(uint64_t t) const {
    TmemWriteEvent out;
    if (array_dim_ == 0) return out;
    const auto& sched = scheduled_.current();
    const auto& queue = fifo_.current();
    const size_t count = std::min(sched.size(), queue.size());
    for (size_t i = 0; i < count; ++i) {
        // A TMEMLD/TMEMZ overwrite is reported as TMEM_OVW at completion.
        if (sched[i].type != InstructionType::TMMA) continue;
        const uint64_t completion = sched[i].completion_cycle;
        if (completion + 1 < array_dim_) continue;
        const uint64_t window_start = completion - (array_dim_ - 1);
        if (t < window_start || t > completion) continue;
        out.valid = true;
        // No re-wrap: the 12-bit wrap applies once, at issue (spec sec 2.2, 7.1).
        out.row = static_cast<uint32_t>(
            static_cast<uint64_t>(queue[i].effective_row) + (t - window_start));
        out.half = queue[i].tmma_hi;
        out.last = (t == completion);
        return out;
    }
    return out;
}

bool TensorUnit::current_tmemrd_port_conflict(uint32_t row_parity,
                                      uint32_t cycles_ahead) const {
    // Callers evaluate before this tick's commit, so this tick's logical cycle is
    // current() + 1.
    const uint64_t query_cycle =
        logical_cycle_.current() + 1 + static_cast<uint64_t>(cycles_ahead);
    const std::optional<uint32_t> parity = accumulate_read_parity(query_cycle);
    return parity.has_value() && *parity == (row_parity & 1u);
}

uint64_t TensorUnit::compute_completion(InstructionType type, uint64_t start) const {
    if (type == InstructionType::TMMA) {
        return start + tmma_completion_offset();
    }
    if (type == InstructionType::TMEM_LOAD) {
        // Burst S .. S+B-1, last row returned at S+B, write presented at S+B+1.
        return start + tmemld_burst_cycles() + 1;
    }
    // TMEM_ZERO: single execute cycle, write presented at S+2.
    return start + kMoveCompletionOffset;
}

uint32_t TensorUnit::tmemld_burst_cycles() const {
    // Exact: num_banks is a power of two <= WARP_SIZE.
    return (WARP_SIZE * 4u) / (num_banks_ * 4u);
}

uint64_t TensorUnit::compute_pipeline_earliest(InstructionType type, uint64_t now) const {
    uint64_t earliest = now;
    if (scheduled_.current_empty()) {
        return earliest;
    }
    const ScheduledEntry& last = scheduled_.current().back();
    if (last.type == InstructionType::TMMA) {
        const uint64_t last_weight_start =
            last.completion_cycle - tmma_completion_offset();
        if (type == InstructionType::TMMA) {
            // Weight streams run back-to-back at the array_dim cadence.
            earliest = std::max(earliest, last_weight_start + array_dim_);
        } else {
            // A move behind a TMMA waits for its completion, a TMMA's chain point.
            earliest = std::max(earliest, last.completion_cycle);
        }
    } else {
        // Any op behind a move starts no earlier than the move's chain point,
        // completion - 1.
        earliest = std::max(earliest, last.completion_cycle - 1);
    }
    return earliest;
}

// ---------------------------------------------------------------------------
// Operand staging buffer (spec sec 4.6.1).
// ---------------------------------------------------------------------------

uint32_t TensorUnit::compute_tile_fetches(uint32_t base) const {
    // Bank rows a contiguous array_dim x array_dim INT8 tile spans. Under the C1 alignment
    // rule this is always tile_bytes / row_bytes; an unaligned base would span one more.
    const uint32_t tile_bytes = array_dim_ * array_dim_;
    const uint32_t row_bytes = num_banks_ * 4u;
    if (row_bytes == 0) return 1u;
    const uint32_t offset = base % row_bytes;
    return (offset + tile_bytes + row_bytes - 1u) / row_bytes;
}

uint32_t TensorUnit::compute_stage_fetch_cycles(uint32_t a_base,
                                                uint32_t b_base) const {
    // B (weight) rows first, then A (activation) rows (spec sec 4.6.1).
    return compute_tile_fetches(b_base) + compute_tile_fetches(a_base);
}

TensorUnit::FillReadEvent TensorUnit::fill_read_at(const FillEntry& fill,
                                                   const TensorOp& op,
                                                   uint64_t t) const {
    // The reads occupy fetch_cycles cycles ending at fill_end_cycle: the B tile's rows,
    // ascending from its first covering row, then the A tile's (spec sec 4.6.1, fill read
    // order).
    FillReadEvent out;
    if (fill.fetch_cycles == 0) return out;  // TMEMLD/TMEMZ: no fill, no read
    const uint32_t row_bytes = num_banks_ * 4u;
    if (row_bytes == 0) return out;
    const uint64_t start = fill.fill_end_cycle - (fill.fetch_cycles - 1u);
    if (t < start || t > fill.fill_end_cycle) return out;
    const uint32_t index = static_cast<uint32_t>(t - start);
    const uint32_t b_reads = compute_tile_fetches(op.b_base);
    const bool in_b_phase = index < b_reads;
    const uint32_t tile_base = in_b_phase ? op.b_base : op.a_base;
    const uint32_t phase_index = in_b_phase ? index : index - b_reads;
    out.valid = true;
    // First covering bank row of the tile, then one row per elapsed cycle.
    out.address = (tile_base - (tile_base % row_bytes)) + phase_index * row_bytes;
    return out;
}

TensorUnit::FillReadEvent TensorUnit::compute_fill_read(uint64_t t) const {
    const auto& fills = filled_.current();
    const auto& queue = fifo_.current();
    const size_t count = std::min(fills.size(), queue.size());
    for (size_t i = 0; i < count; ++i) {
        const FillReadEvent event = fill_read_at(fills[i], queue[i], t);
        if (event.valid) return event;
    }
    // A fill decided this cycle presents its first read next cycle, once committed.
    return FillReadEvent{};
}

uint32_t TensorUnit::compute_stage_slots_in_use(uint64_t now) const {
    // filled_ and scheduled_ are index-aligned prefixes of fifo_.
    const auto& fills = filled_.current();
    const auto& sched = scheduled_.current();
    const size_t scheduled_count = sched.size();
    uint32_t used = 0;
    for (size_t i = 0; i < fills.size(); ++i) {
        if (!fills[i].occupies_slot) continue;
        if (i >= scheduled_count) {
            ++used;  // filled (or filling) but not yet streaming
            continue;
        }
        // Streaming: the activation stream reads the buffer through S + array_dim, and the
        // slot frees the cycle after, not at tile completion.
        const uint64_t stream_end =
            sched[i].completion_cycle - tmma_completion_offset() + array_dim_;
        if (now <= stream_end) ++used;
    }
    return used;
}

bool TensorUnit::compute_stage_fill_startable(uint64_t now) const {
    const size_t filled_count = filled_.current_size();
    if (filled_count >= fifo_.current_size()) return false;  // nothing to fill

    // The next fill may be decided on the cycle the previous fill presents its last read,
    // so back-to-back fills read on consecutive cycles (spec sec 4.6.1, decide/act split).
    if (!filled_.current_empty() &&
        now < filled_.current().back().fill_end_cycle) {
        return false;
    }

    // A fill must not overlap a TMEMLD burst on the same read ports. An unscheduled TMEMLD
    // ahead blocks outright; a scheduled one blocks through its last burst cycle,
    // completion - 2. TMEMZ reads no SMEM and never blocks.
    const auto& queue = fifo_.current();
    const auto& sched = scheduled_.current();
    const size_t scheduled_count = sched.size();
    for (size_t i = 0; i < filled_count; ++i) {
        if (queue[i].type != InstructionType::TMEM_LOAD) continue;
        if (i >= scheduled_count) return false;
        if (now + 2 <= sched[i].completion_cycle) return false;
    }

    const TensorOp& op = queue[filled_count];
    if (!uses_stage_buffer(op.type)) return true;  // no buffer, no capacity
    return compute_stage_slots_in_use(now) < stage_pair_slots_;
}

// The residency lookahead (spec sec 4.6.1): a fill decided at F permits a weight-stream start
// at S = F + 1 + max(fetch_cycles, stage_readout_depth_). The read index announcing
// residency clamps at 0 rather than naming the decide cycle F itself.
uint64_t TensorUnit::compute_stage_fill_ready(uint64_t decide,
                                              uint32_t fetch_cycles) const {
    return decide + 1 +
           std::max<uint64_t>(fetch_cycles, stage_readout_depth_);
}

uint32_t TensorUnit::current_stage_slots() const {
    return compute_stage_slots_in_use(logical_cycle_.current());
}

bool TensorUnit::compute_needs_smem_request(uint64_t now) const {
    // Clauses (b) and (c) cover a fill's decide cycle and every read cycle, so the grant is
    // released only after a fill's last read.
    //
    // (a) A TMEMLD burst, held through its last burst cycle, completion - 2.
    for (const auto& entry : scheduled_.current()) {
        if (entry.type != InstructionType::TMEM_LOAD) continue;
        if (now + 2 <= entry.completion_cycle) return true;
    }
    const size_t scheduled_count = scheduled_.current_size();
    if (scheduled_count < fifo_.current_size() &&
        fifo_.current()[scheduled_count].type == InstructionType::TMEM_LOAD) {
        return true;
    }
    // (b) A staging fill reading this cycle.
    if (!filled_.current_empty() &&
        now <= filled_.current().back().fill_end_cycle) {
        return true;
    }
    // (c) A staging fill that could be decided this cycle but for the grant. The grant is
    //     registered, so the request leads the decision by one cycle.
    if (compute_stage_fill_startable(now)) {
        const TensorOp& next_fill = fifo_.current()[filled_.current_size()];
        if (uses_stage_buffer(next_fill.type)) return true;
    }
    return false;
}

void TensorUnit::evaluate() {
    // Sample the arbiter's REGISTERED writeback stall once (spec sec 4.7).
    frozen_this_cycle_.drive((wb_arbiter_ != nullptr) &&
                             wb_arbiter_->current_writeback_stalled());

    smem_acquire_.reset();

    // commit() holds the clock on a frozen cycle, so it advances once per unfrozen cycle.
    logical_cycle_.set_next(logical_cycle_.current() + 1);
    const uint64_t now = logical_cycle_.next();

    // Boundary capture: begin_cycle() drops what a frozen cycle staged, so the records
    // staged below reach the file once.
    if (boundary_trace_ != nullptr) {
        boundary_trace_->begin(sim_cycle_ != nullptr ? *sim_cycle_ : 0, now);
        boundary_trace_->begin_cycle();
    }

    // REGISTERED opcoll->unit edge via the pull model.
    if (opcoll_ != nullptr) {
        const auto& dispatched = opcoll_->current_output();
        if (dispatched && dispatched->decoded.target_unit == ExecUnit::TENSOR) {
            accept(*dispatched, sim_cycle_ != nullptr ? *sim_cycle_ : 0);
        }
    }

    // ---- SMEM-streamer ownership request/grant (spec sec 5.7) -----------
    // Acquire when needed and the SharedMemoryUnit's committed stream-port-busy is false,
    // driving smem_acquire_ so it yields a same-cycle idle pop; release when nothing needs
    // SMEM. Otherwise the grant holds, with absolute priority.
    const bool needs_smem_now = compute_needs_smem_request(now);
    const bool stream_port_busy =
        shared_mem_unit_ != nullptr &&
        shared_mem_unit_->current_stream_port_busy();
    if (!smem_owned_.current() && needs_smem_now && !stream_port_busy) {
        smem_owned_.set_next(true);
        smem_acquire_.drive(true);
    } else if (smem_owned_.current() && !needs_smem_now) {
        smem_owned_.set_next(false);
    }

    // Boundary capture of the ownership handshake: the request level and the acquire and
    // release edges.
    if (boundary_trace_ != nullptr) {
        if (needs_smem_now) {
            boundary_trace_->stage_smem_event(
                now, TensorSmemEventKind::GRANT_REQUEST, false, false, 0);
        }
        if (smem_acquire_.value()) {
            boundary_trace_->stage_smem_event(now, TensorSmemEventKind::ACQUIRE,
                                              false, false, 0);
        }
        if (smem_owned_.current() && !needs_smem_now) {
            boundary_trace_->stage_smem_event(now, TensorSmemEventKind::RELEASE,
                                              false, false, 0);
        }
    }

    // ---- Operand staging buffer: decide a fill, if eligible --------------
    // At most stage_pair_slots_ TMMAs hold a slot, from fill decision to stream end; a
    // TMMA's fill also needs the committed grant. Deciding claims the slot and latches the
    // descriptor; the reads follow on the next fetch_cycles cycles (spec sec 4.6.1).
    // `staged_fill` lets the schedule block below consume a zero-cost TMEMLD/TMEMZ entry this
    // same cycle; a fetching fill's ready_cycle is always later than `now`.
    const FillEntry* staged_fill = nullptr;
    FillEntry staged_fill_storage;
    if (compute_stage_fill_startable(now)) {
        const TensorOp& fill_op = fifo_.current()[filled_.current_size()];
        if (!uses_stage_buffer(fill_op.type)) {
            // TMEMLD/TMEMZ: no staging work, no slot, no start constraint.
            filled_.stage_push(staged_fill_storage);
            staged_fill = &staged_fill_storage;
        } else if (smem_owned_.current()) {
            const uint32_t fetch_cycles =
                compute_stage_fetch_cycles(fill_op.a_base, fill_op.b_base);
            staged_fill_storage.fetch_cycles = fetch_cycles;
            staged_fill_storage.fill_end_cycle = now + fetch_cycles;
            staged_fill_storage.ready_cycle =
                compute_stage_fill_ready(now, fetch_cycles);
            staged_fill_storage.occupies_slot = true;
            filled_.stage_push(staged_fill_storage);
            staged_fill = &staged_fill_storage;
            FillRecord rec;
            rec.valid = true;
            rec.fetch_cycles = fetch_cycles;
            stage_fill_this_cycle_.drive(rec);
        }
    }

    // ---- Boundary capture of the staging fill's addressed read ----------
    // At most one fill read per cycle, and never on a TMEMLD burst cycle.
    if (boundary_trace_ != nullptr) {
        const FillReadEvent fill_read = compute_fill_read(now);
        if (fill_read.valid) {
            boundary_trace_->stage_smem_event(now, TensorSmemEventKind::READ,
                                              /*fill_read=*/true,
                                              /*tmemld_burst=*/false,
                                              fill_read.address);
        }
        // A multi-row TMEMLD burst's reads k >= 1, at a_base + k*row_bytes; read 0 is
        // emitted where the op is scheduled below.
        const uint32_t burst = tmemld_burst_cycles();
        if (burst > 1) {
            const auto& sched_q = scheduled_.current();
            const auto& ops_q = fifo_.current();
            for (size_t i = 0; i < sched_q.size() && i < ops_q.size(); ++i) {
                if (sched_q[i].type != InstructionType::TMEM_LOAD) continue;
                const uint64_t start =
                    sched_q[i].completion_cycle - burst - 1;
                if (now > start && now < start + burst) {
                    const uint32_t k = static_cast<uint32_t>(now - start);
                    boundary_trace_->stage_smem_event(
                        now, TensorSmemEventKind::READ,
                        /*fill_read=*/false, /*tmemld_burst=*/true,
                        ops_q[i].a_base + k * num_banks_ * 4u);
                }
            }
        }
    }

    // ---- Schedule the next not-yet-scheduled FIFO entry, if eligible -----
    // Scheduling proceeds strictly in FIFO order.
    const size_t scheduled_count = scheduled_.current_size();
    const size_t fifo_size = fifo_.current_size();
    const size_t filled_count = filled_.current_size();
    const FillEntry* op_fill = nullptr;
    if (scheduled_count < filled_count) {
        op_fill = &filled_.current()[scheduled_count];
    } else if (scheduled_count == filled_count) {
        op_fill = staged_fill;  // may be null
    }
    if (scheduled_count < fifo_size) {
        const TensorOp& next_op = fifo_.current()[scheduled_count];
        const uint64_t earliest = compute_pipeline_earliest(next_op.type, now);
        // A TMEMLD reads the scratchpad directly, so it starts only under the committed
        // grant (spec sec 5.7).
        const bool smem_ok = next_op.type != InstructionType::TMEM_LOAD ||
                             smem_owned_.current();
        // The start gate (spec sec 4.6.1): the op's fill entry exists and is ready.
        const bool operands_resident =
            op_fill != nullptr && now >= op_fill->ready_cycle;
        if (now >= earliest && smem_ok && !operands_resident) {
            stage_start_stalled_.drive(true);
        }
        if (now >= earliest && smem_ok && operands_resident) {
            ScheduledEntry entry;
            entry.completion_cycle = compute_completion(next_op.type, now);
            entry.type = next_op.type;
            scheduled_.stage_push(entry);
            // Boundary capture of a TMEMLD's burst read 0, on its start cycle.
            if (boundary_trace_ != nullptr &&
                next_op.type == InstructionType::TMEM_LOAD) {
                boundary_trace_->stage_smem_event(now, TensorSmemEventKind::READ,
                                                  /*fill_read=*/false,
                                                  /*tmemld_burst=*/true,
                                                  next_op.a_base);
            }
            // Observation only: the operand-contract check, for commit().
            if (needs_smem(next_op.type)) {
                ScheduledAnalysis staged;
                staged.valid = true;
                staged.analysis =
                    analyze_stream_banks(next_op.type, next_op.a_base,
                                         next_op.b_base, array_dim_, num_banks_);
                staged.type = next_op.type;
                staged.warp_id = next_op.warp_id;
                staged.pc = next_op.pc;
                staged.a_base = next_op.a_base;
                staged.b_base = next_op.b_base;
                scheduled_analysis_.drive(staged);
            }
        }
    }

    // ---- Boundary capture of the array->TMEM write edge -----------------
    // An op scheduled this cycle cannot contribute: its first write is
    // array_latency() + rmw_pipeline_depth_ + 1 cycles away.
    if (boundary_trace_ != nullptr) {
        const TmemWriteEvent write = compute_tmem_write(now);
        if (write.valid) {
            boundary_trace_->stage_tmem_write(now, write.row, write.half,
                                              write.last);
        }
    }

    // ---- Completion check --------------------------------------------
    // At most one completion per cycle, through the FIFO head.
    if (!scheduled_.current_empty() &&
        now >= scheduled_.current_front().completion_cycle) {
        const TensorOp& done = fifo_.current_front();
        CompletionRequest req;
        req.valid = true;
        req.warp_id = done.warp_id;
        req.type = done.type;
        next_completion_.drive(req);
        // Boundary capture of the completion and, for a move, its overwrite, which is
        // presented on this same cycle.
        if (boundary_trace_ != nullptr) {
            if (done.type != InstructionType::TMMA) {
                boundary_trace_->stage_tmem_ovw(now, done.effective_row);
            }
            boundary_trace_->stage_completion(now, done.warp_id, done.type);
        }
    }

    // Any work resident this cycle: committed FIFO occupancy or a push this cycle.
    tile_active_this_cycle_.drive(!fifo_.current_empty() || accepted_this_cycle_.value());
}

void TensorUnit::commit() {
    // The outstanding-tensor decrement is outside the writeback-stall freeze (spec sec
    // 4.6.1, 8): it fires once, on the completion cycle, frozen or not. The hazard checker
    // retires the op on the same event so it and the counter agree.
    if (next_completion_.value().valid && !completion_counted_.current()) {
        if (scoreboard_ != nullptr) {
            scoreboard_->decrement_outstanding_tensor(next_completion_.value().warp_id);
        }
        if (tmem_hazard_ != nullptr) {
            tmem_hazard_->retire_write(next_completion_.value().warp_id);
        }
        completion_counted_.set_next(true);
    }

    // A frozen cycle holds the whole unit (spec sec 4.6.1); only the decrement above and
    // its latch cross the freeze.
    if (frozen_this_cycle_.value()) {
        completion_counted_.commit();
        // The capture records only the frozen real cycle; the staged set is dropped.
        if (boundary_trace_ != nullptr) {
            boundary_trace_->record_stall(sim_cycle_ != nullptr ? *sim_cycle_ : 0);
        }
        return;
    }

    // An unfrozen commit consumes this cycle's completion, so the latch re-arms.
    completion_counted_.set_next(false);

    if (next_completion_.value().valid) {
        fifo_.stage_pop();
        scheduled_.stage_pop();
        // The head of all three FIFOs is the same op.
        filled_.stage_pop();
        if (next_completion_.value().type == InstructionType::TMMA) {
            stats_.tensor_mma_count++;
        }
    }
    next_completion_.reset();

    // Tensor-FIFO occupancy histogram (spec Appendix B.3): the committed size at the start
    // of this cycle, clamped into the last bucket.
    {
        const size_t occupancy = std::min(
            fifo_.current_size(), stats_.tensor_fifo_occupancy_histogram.size() - 1);
        stats_.tensor_fifo_occupancy_histogram[occupancy]++;
    }

    if (tile_active_this_cycle_.value()) {
        stats_.tensor_tile_cycles++;
    }
    if (smem_owned_.next()) {
        stats_.tensor_stream_smem_blocked_cycles++;
    }
    if (accepted_this_cycle_.value()) {
        fifo_pushes_total_.set_next(fifo_pushes_total_.next() + 1);
    }

    // Operand staging buffer (spec sec 4.6.1).
    if (stage_fill_this_cycle_.value().valid) {
        const FillRecord& rec = stage_fill_this_cycle_.value();
        stats_.tensor_stage_fills++;
        stats_.tensor_stage_fetch_cycles += rec.fetch_cycles;
    }
    if (stage_start_stalled_.value()) {
        stats_.tensor_stage_start_stall_cycles++;
    }

    // Operand-contract check (spec sec 4.6.1), once per scheduled SMEM-reading op.
    if (scheduled_analysis_.value().valid) {
        const StreamBankAnalysis& a = scheduled_analysis_.value().analysis;
        if (a.align_violation) stats_.tensor_stream_align_violations++;
        if (a.interstream_violation) stats_.tensor_stream_interstream_violations++;
        if (a.intrastream_violation) stats_.tensor_stream_intrastream_violations++;
        if (a.any_violation()) {
            stats_.tensor_stream_contract_violations++;
            if (!violation_reported_) {
                violation_reported_ = true;
                const ScheduledAnalysis& s = scheduled_analysis_.value();
                std::cerr << "TENSOR: SMEM operand-contract violation (spec "
                             "sec 4.6.1) -- "
                          << (s.type == InstructionType::TMMA ? "TMMA" : "TMEMLD")
                          << " warp=" << s.warp_id << " pc=0x" << std::hex
                          << s.pc << " a_base=0x" << s.a_base << " b_base=0x"
                          << s.b_base << std::dec << " [";
                if (a.align_violation) std::cerr << "C1-align ";
                if (a.interstream_violation) std::cerr << "C2-interstream ";
                if (a.intrastream_violation) std::cerr << "C3-intrastream ";
                std::cerr << "] worst_degree=" << a.worst_degree
                          << " (first of run; see Stats "
                             "tensor_stream_*_violations)\n";
            }
        }
        stats_.tensor_stream_bank_conflict_cycles += a.conflict_cycles;
        const size_t bucket =
            std::min<size_t>(a.worst_degree - 1,
                             stats_.tensor_stream_conflict_histogram.size() - 1);
        stats_.tensor_stream_conflict_histogram[bucket]++;
    }

    accepted_this_cycle_.reset();
    tile_active_this_cycle_.reset();
    scheduled_analysis_.reset();
    stage_fill_this_cycle_.reset();
    stage_start_stalled_.reset();

    // Flush this cycle's boundary records in the schema's stream order.
    if (boundary_trace_ != nullptr) {
        boundary_trace_->commit_cycle();
    }

    commit_all();
}

void TensorUnit::reset() {
    reset_all();
    accepted_this_cycle_.reset();
    tile_active_this_cycle_.reset();
    next_completion_.reset();
    smem_acquire_.reset();
    scheduled_analysis_.reset();
    stage_fill_this_cycle_.reset();
    stage_start_stalled_.reset();
    frozen_this_cycle_.reset();
}

WritebackEntry TensorUnit::consume_result() {
    assert(false && "TensorUnit::consume_result() must never be called -- "
                     "TENSOR is off-arbiter, the sole TMEM writer (spec sec 4.6.1, 4.7)");
    return WritebackEntry{};
}

} // namespace gpu_sim
