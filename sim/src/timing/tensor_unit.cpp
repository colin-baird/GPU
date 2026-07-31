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

// Bank-conflict degree of one set of concurrently-presented word addresses.
// Thin adapter onto the scratchpad's bank_conflict_degree() so the streamer
// and the SharedMemoryUnit cannot drift in their bank arithmetic (spec sec
// 5.7's single-source-of-truth requirement).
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
    // FILL model (spec sec 4.6.1). The array is fed from a staging buffer,
    // not directly from the scratchpad, via ALIGNED BANK-ROW reads. The
    // activation and weight tiles are fetched on separate cycles, so the two
    // never contend for a bank in the same cycle -- the only check that
    // matters is intra-stream (a single fill's own bank pattern):
    //
    //   C1 (alignment gate). A bank-row-aligned tile costs exactly two fill
    //      reads; a straddling one costs three, which would force a
    //      variable-length fill sequencer into the orchestrator. Enforcing
    //      alignment (rather than absorbing the extra read) keeps the fill
    //      FIXED-LENGTH, so that control path stays a fixed-count shifter --
    //      and it costs software nothing, since every kernel already stages
    //      256-B-aligned tiles.
    //   C3 (intra-stream), verified below rather than assumed: an aligned
    //      `num_banks * 4`-byte read touches each bank exactly once, so a
    //      fill is conflict-free by construction regardless of what software
    //      staged.
    //
    // Retained as a separate pure function (rather than folded into the fill
    // path) because the functional model enforces the same rule at issue as
    // PANIC_TENSOR_OPERAND_ALIGN, and the two must not drift.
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

    // C3, verified rather than assumed: enumerate one fill read and confirm it
    // occupies every bank exactly once. This is a structural invariant of the
    // aligned bank-row read, so a failure here means the geometry assumption
    // (num_banks * 4 bytes per row, 4-byte words) has been broken, not that
    // software staged something bad.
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
    // The ISSUE-TIME-resolved row (spec sec 2.2), captured by the functional
    // model. It is the row this entry's TMEM writes target, and for a TMMA the
    // first of the array_dim consecutive accumulate rows -- the basis of the
    // accumulate-read parity schedule below.
    op.effective_row = static_cast<uint16_t>(input.trace.tensor_row);
    op.tmma_hi = input.decoded.tmma_hi;
    op.pc = input.pc;
    op.raw_instruction = input.decoded.raw;
    op.issue_cycle = cycle;
    // Operand bases the functional model captured at execute (spec sec 2.2:
    // both ops are warp-uniform and read their bases from lane 0). Consumed
    // by the operand staging buffer and the streamer bank model.
    op.a_base = input.trace.tensor_a_base;
    op.b_base = input.trace.tensor_b_base;
    fifo_.stage_push(op);
    accepted_this_cycle_.drive(true);
    // Boundary capture: the row-7 dispatch pull, observed at the orchestrator's
    // accept -- the single point at which the FIFO record's fields are latched.
    // logical_cycle_.next() is this evaluate's logical cycle (evaluate()
    // pre-increments it before pulling from the operand collector).
    if (boundary_trace_ != nullptr) {
        boundary_trace_->stage_op_accept(logical_cycle_.next(), op.type,
                                         op.warp_id, op.effective_row,
                                         op.tmma_hi, op.a_base, op.b_base);
    }
}

// Derivation (spec sec 4.6.1's pinned timing constants, generalized to
// array_dim_, mac_pipeline_depth_ and rmw_pipeline_depth_). The UNIFORM RULE
// is that completion fires the cycle the op's FINAL TMEM WRITE IS PRESENTED:
//   TMMA:   weight stream = [S, S+array_dim-1] (array_dim cycles);
//           activation stream = [S+1, S+array_dim] (array_dim cycles,
//           starting 1 cycle after weight). Activation row i enters the west
//           edge at S+1+i and its output row EXITS the array array_lat()
//           cycles later, at S+1+i+array_lat(). TMMA is `+=`, so exiting the
//           array is not the end: the row's old TMEM value is read that same
//           cycle and the accumulated sum is presented at the TMEM write port
//           rmw_pipeline_depth_ cycles later. The last row
//           (i = array_dim-1) therefore writes at
//           (S + array_dim) + array_lat() + rmw_pipeline_depth_
//           = S + 3*array_dim + mac_pipe + rmw_pipe.
//   TMEMLD/TMEMZ: single execute cycle S; their write is presented the next
//           cycle, so completion fires at S+1 -- the same rule, no RMW (both
//           OVERWRITE their row rather than accumulating into it).
//
// array_lat() is the standard column-flow systolic traversal: an activation
// hops PE-to-PE across array_dim columns and its partial sum hops down
// array_dim rows, one register per hop -- 2*array_dim -- plus the rigid
// mac_pipeline_depth_ stages inside each PE's multiply path. The MAC pipe is
// feed-forward and does not touch the psum hop, so it adds its depth ONCE,
// not once per row (rtl/core/tensor_pe.sv, commit 92e4cb7).
//
// rmw_pipeline_depth_ is likewise a rigid feed-forward shift behind the array
// (read addr -> registered RAM q -> registered adder sum -> write presented),
// so it too shifts every output row by the same amount and leaves the tile
// cadence at array_dim cycles.
uint64_t TensorUnit::array_latency() const {
    return 2 * array_dim_ + mac_pipeline_depth_;
}

uint64_t TensorUnit::tmma_completion_offset() const {
    return array_dim_ + array_latency() + rmw_pipeline_depth_;
}

// ---------------------------------------------------------------------------
// TMEM accumulate-read schedule (spec sec 4.3, 7.1).
//
// TMEM is banked into two ROW-PARITY slices (even rows / odd rows), each a
// simple-dual-port memory. A TMMA's drain owns one parity's READ port for each
// cycle of its accumulate window, so a TMEMRD reading the same parity that
// cycle would lose the arbitration -- which is what the scheduler's issue gate
// prevents.
//
// The window is deterministic from the op's completion cycle C. Output row i
// exits the array at S+1+i+array_lat() and its old-value read is issued that
// same cycle, so reads occupy
//     [S+1+array_lat(), S+array_dim+array_lat()]
//   = [C - (rmw_pipeline_depth_ + array_dim - 1), C - rmw_pipeline_depth_]
// -- exactly array_dim consecutive cycles -- and the read at cycle t targets
// row effective_row + (t - window_start). Rows are consecutive, so the parity
// alternates cycle by cycle.
//
// TMMA.LO and TMMA.HI accumulate the SAME rows (the half selects COLUMNS only,
// FunctionalModel's accumulate_half), so parity ignores tmma_hi. Back-to-back
// TMMAs start array_dim apart, so their windows ABUT without overlapping; the
// blocked-parity map therefore never holds one parity for more than two
// consecutive cycles, and exactly two only at a window SEAM (one tile's last
// accumulate row and the next tile's first landing on the same parity). How
// long a given TMEMRD is held out of ISSUE by that map is a scheduler
// question, not a port one -- see WarpScheduler::evaluate()'s gate.
//
// Only SCHEDULED entries are scanned. An entry still queued behind them cannot
// read TMEM for at least 1 + array_lat() cycles (its own fill/stream have not
// begun), which is far beyond the 2-cycle lookahead the issue gate uses.
std::optional<uint32_t> TensorUnit::accumulate_read_parity(uint64_t t) const {
    if (array_dim_ == 0) return std::nullopt;
    const auto& sched = scheduled_.current();
    const auto& queue = fifo_.current();
    // scheduled_ is an index-aligned prefix of fifo_ (scheduling proceeds in
    // strict FIFO order), so entry i of one is entry i of the other.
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

// The write side of the same window. Output row i exits the array at
// S+1+i+array_lat() and its accumulated value is presented at the TMEM write
// port rmw_pipeline_depth_ cycles later, so the presented writes occupy the
// array_dim consecutive cycles ending at the op's completion cycle C:
//     [C - (array_dim - 1), C]
// with the write at cycle t targeting row effective_row + (t - window_start)
// and the write at C being the op's last. Back-to-back TMMAs start array_dim
// apart, so their write windows abut without overlapping and at most one
// record exists per cycle.
TensorUnit::TmemWriteEvent TensorUnit::compute_tmem_write(uint64_t t) const {
    TmemWriteEvent out;
    if (array_dim_ == 0) return out;
    const auto& sched = scheduled_.current();
    const auto& queue = fifo_.current();
    const size_t count = std::min(sched.size(), queue.size());
    for (size_t i = 0; i < count; ++i) {
        // TMEMLD/TMEMZ overwrite their row in a single presented write, which
        // lands on their completion cycle and is reported as TMEM_OVW.
        if (sched[i].type != InstructionType::TMMA) continue;
        const uint64_t completion = sched[i].completion_cycle;
        if (completion + 1 < array_dim_) continue;
        const uint64_t window_start = completion - (array_dim_ - 1);
        if (t < window_start || t > completion) continue;
        out.valid = true;
        // No re-wrap across the sweep: the 12-bit wrap was applied once to
        // (base + imm12) at issue (spec sec 2.2, 7.1).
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
    // logical_cycle_ is a Reg advanced in evaluate() and latched in commit().
    // Every caller of this query is another stage's evaluate(), i.e. BEFORE
    // this tick's commits, so current() still holds LAST tick's value and this
    // tick's logical cycle is current() + 1. The `+ 1` is the one empirically
    // sensitive constant in this predicate -- if a lockstep/integration check
    // ever shows the gate firing one cycle early or late, this is the single
    // place to adjust.
    const uint64_t query_cycle =
        logical_cycle_.current() + 1 + static_cast<uint64_t>(cycles_ahead);
    const std::optional<uint32_t> parity = accumulate_read_parity(query_cycle);
    return parity.has_value() && *parity == (row_parity & 1u);
}

uint64_t TensorUnit::compute_completion(InstructionType type, uint64_t start) const {
    if (type == InstructionType::TMMA) {
        return start + tmma_completion_offset();
    }
    // TMEM_LOAD / TMEM_ZERO.
    return start + 1;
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
            // Weight streams run back-to-back, feeding the double buffer
            // (bubble-free consecutive TMMAs).
            earliest = std::max(earliest, last_weight_start + array_dim_);
        } else {
            // TMEMLD/TMEMZ following a TMMA: strictly ordered, must wait for
            // the TMMA's FULL completion (not just its own stream window).
            earliest = std::max(earliest, last.completion_cycle);
        }
    } else {
        // Last scheduled was TMEMLD/TMEMZ: strictly ordered -- ANY next op
        // (TMMA or TMEMLD/TMEMZ) starts the cycle after that op's
        // SMEM/execute cycle, i.e. at its completion cycle (completion
        // fires the cycle after execute, so "cycle after execute" ==
        // completion_cycle).
        earliest = std::max(earliest, last.completion_cycle);
    }
    return earliest;
}

// ---------------------------------------------------------------------------
// Operand staging buffer (spec sec 4.6.1).
// ---------------------------------------------------------------------------

uint32_t TensorUnit::compute_tile_fetches(uint32_t base) const {
    // One fetch = one 128-B ALIGNED bank-row read = one word per bank, which
    // is conflict-free BY CONSTRUCTION (an aligned 128-B read touches each of
    // the 32 banks exactly once). A contiguous array_dim x array_dim INT8
    // tile costs however many bank rows it SPANS -- and the C1 operand rule
    // (bank-row-aligned bases, PANIC_TENSOR_OPERAND_ALIGN otherwise) makes
    // that exactly two for the 256-B tile at the default geometry, always: a
    // base that straddled a bank-row boundary would span three, which is
    // precisely the variable-length fill the rule exists to exclude. The
    // general span formula below is kept as the honest arithmetic; under C1
    // it never returns anything but ceil(tile_bytes / row_bytes).
    const uint32_t tile_bytes = array_dim_ * array_dim_;
    const uint32_t row_bytes = num_banks_ * 4u;
    if (row_bytes == 0) return 1u;
    const uint32_t offset = base % row_bytes;
    return (offset + tile_bytes + row_bytes - 1u) / row_bytes;
}

uint32_t TensorUnit::compute_stage_fetch_cycles(uint32_t a_base, uint32_t b_base,
                                                bool a_reused) const {
    // A and B are fetched on SEPARATE cycles, never concurrently -- that
    // separation is what makes inter-stream bank contention structurally
    // impossible. The fill runs the weight tile's bank rows first and the
    // activation tile's second (spec sec 4.6.1), and a reuse hit skips the
    // activation phase entirely -- so a reuse fill is the B phase alone. The
    // summands are written in that order to match; the total is what gates
    // timing, and it is order-free.
    return compute_tile_fetches(b_base) +
           (a_reused ? 0u : compute_tile_fetches(a_base));
}

TensorUnit::FillReadEvent TensorUnit::fill_read_at(const FillEntry& fill,
                                                   const TensorOp& op,
                                                   uint64_t t) const {
    // Per-cycle position within a fill, recovered from state the entry already
    // latched at fill start. The fill occupies fetch_cycles consecutive cycles
    // ending at fill_end_cycle, so its start is
    //     start = fill_end_cycle - (fetch_cycles - 1)
    // and cycle `t` is read index `t - start`. The read order is pinned (spec
    // sec 4.6.1): the B tile's compute_tile_fetches(b_base) bank rows first,
    // ascending from B's first covering row, then the A tile's, likewise
    // ascending. On an A-reuse hit fetch_cycles IS the B count, so the index
    // never reaches the A phase -- the skip needs no separate case.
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

TensorUnit::FillReadEvent TensorUnit::compute_fill_read(
    uint64_t t, const FillEntry* staged_fill) const {
    const auto& fills = filled_.current();
    const auto& queue = fifo_.current();
    const size_t count = std::min(fills.size(), queue.size());
    for (size_t i = 0; i < count; ++i) {
        const FillReadEvent event = fill_read_at(fills[i], queue[i], t);
        if (event.valid) return event;
    }
    // A fill's FIRST read lands on the very cycle its entry is staged, so the
    // committed prefix above cannot see it -- exactly the same reason
    // evaluate()'s schedule block consults the staged entry for same-cycle
    // operand residency.
    if (staged_fill != nullptr && count < queue.size()) {
        return fill_read_at(*staged_fill, queue[count], t);
    }
    return FillReadEvent{};
}

uint32_t TensorUnit::compute_stage_slots_in_use(uint64_t now) const {
    // A pair slot is held from the cycle its fill starts until its operand
    // stream ends. filled_ / scheduled_ / fifo_ are index-aligned prefixes,
    // so entry i of filled_ is entry i of scheduled_ once it has started.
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
        // Streaming: weight [S, S+array_dim-1], activation [S+1, S+array_dim]
        // out of the buffer. The slot frees the cycle after the last
        // activation row is CONSUMED (S + array_dim) -- not when the tile
        // completes: the in-array traversal and MAC pipeline hold no operand
        // in the staging buffer.
        const uint64_t stream_end =
            sched[i].completion_cycle - tmma_completion_offset() + array_dim_;
        if (now <= stream_end) ++used;
    }
    return used;
}

bool TensorUnit::compute_stage_fill_startable(uint64_t now) const {
    const size_t filled_count = filled_.current_size();
    if (filled_count >= fifo_.current_size()) return false;  // nothing to fill

    // The fill engine reads one bank row per cycle: a new fill starts only
    // after the previous one's last read. filled_.back() is always the most
    // recently started fill (fills proceed in FIFO order).
    if (!filled_.current_empty() &&
        now <= filled_.current().back().fill_end_cycle) {
        return false;
    }

    // Never let a fill overlap a TMEMLD's burst: it is a full-bandwidth
    // 32-word read on the same ports, and the fill engine has no way to
    // arbitrate against it. A TMEMLD's burst cycle is only known once it is
    // scheduled (it is completion - 1), so an unscheduled TMEMLD ahead of us
    // blocks outright and a scheduled one blocks until its burst cycle has
    // passed. TMEMLD/TMEMZ are strictly ordered (spec sec 4.6.1) so at most
    // one such entry is ever pending; TMEMZ touches no SMEM and never blocks.
    const auto& queue = fifo_.current();
    const auto& sched = scheduled_.current();
    const size_t scheduled_count = sched.size();
    for (size_t i = 0; i < filled_count; ++i) {
        if (queue[i].type != InstructionType::TMEM_LOAD) continue;
        if (i >= scheduled_count) return false;
        if (now < sched[i].completion_cycle) return false;
    }

    const TensorOp& op = queue[filled_count];
    if (!uses_stage_buffer(op.type)) return true;  // no buffer, no capacity
    return compute_stage_slots_in_use(now) < stage_pair_slots_;
}

uint32_t TensorUnit::current_stage_slots() const {
    return compute_stage_slots_in_use(logical_cycle_.current());
}

bool TensorUnit::compute_needs_smem_request(uint64_t now) const {
    // (a) A TMEMLD burst: its single full-bandwidth 32-word SMEM read is its
    //     execute cycle (= completion - 1), and it bypasses the staging
    //     buffer entirely.
    for (const auto& entry : scheduled_.current()) {
        if (entry.type != InstructionType::TMEM_LOAD) continue;
        if (now < entry.completion_cycle) return true;
    }
    const size_t scheduled_count = scheduled_.current_size();
    if (scheduled_count < fifo_.current_size() &&
        fifo_.current()[scheduled_count].type == InstructionType::TMEM_LOAD) {
        return true;
    }
    // (b) A staging fill in progress this cycle.
    if (!filled_.current_empty() &&
        now <= filled_.current().back().fill_end_cycle) {
        return true;
    }
    // (c) A staging fill that could start this cycle but for the grant. The
    //     grant is a REGISTERED Reg, so the request has to lead the fill by
    //     one cycle.
    if (compute_stage_fill_startable(now)) {
        const TensorOp& next_fill = fifo_.current()[filled_.current_size()];
        if (uses_stage_buffer(next_fill.type)) return true;
    }
    return false;
}

void TensorUnit::evaluate() {
    // Top-of-evaluate de-assert of the same-cycle acquire wire (Wire
    // convention): re-driven below if the grant is staged this cycle. On a
    // stalled re-evaluated cycle the reset+re-drive repeats identically.
    smem_acquire_.reset();

    // Logical-clock tick, mirroring DivideUnit: commit() holds on a
    // writeback stall, so this advances exactly once per non-frozen cycle.
    logical_cycle_.set_next(logical_cycle_.current() + 1);
    const uint64_t now = logical_cycle_.next();

    // Boundary capture (observation-only). The header's ANCHOR pins the
    // logical-to-real correspondence at the first evaluated cycle; begin_cycle()
    // drops anything a frozen cycle staged, so the re-evaluation below re-stages
    // an identical set and commit() emits it exactly once.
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
    // Request whenever any in-flight (scheduled) entry, or the next
    // not-yet-scheduled entry, needs SMEM. The grant is asserted only once
    // the SharedMemoryUnit's COMMITTED stream-port-busy state is false -- a
    // REGISTERED backward read, one-cycle handoff. The streamer only reads,
    // so with dual-port (1R1W) banks that read reports a read-port occupant
    // only (an in-flight SHLD, or a drained SHLD result still held for the
    // writeback arbiter); an in-flight SHST drains on the independent write
    // ports and must not delay stream start. Single-port banks report any
    // in-flight access, the original exclusive handoff. Released only when
    // nothing needs SMEM anymore. Held with absolute priority otherwise (no
    // yielding between tiles) -- the default (seeded next_ == current_)
    // already encodes "hold" when neither the acquire nor the release
    // condition fires this cycle.
    //
    // The committed read alone leaves a same-cycle race: the
    // SharedMemoryUnit could pop a new SHLD in this very cycle (its
    // committed state still reads read-port-free here) while we stage the
    // grant. The smem_acquire_ Wire closes it -- the SharedMemoryUnit's
    // idle-pop gate (which evaluates AFTER this unit in the sweep) ORs it
    // with the committed grant, so a same-cycle tie resolves in the
    // streamer's favor (absolute priority, spec sec 5.7). A SHST popping on
    // the acquisition cycle is fine -- write ports are not covered by the
    // grant in dual-port mode.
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

    // Boundary capture of the row-21a ownership handshake: the request level,
    // and the two edges that bracket ownership. All three are read straight off
    // the wires driven immediately above.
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

    // ---- Operand staging buffer: start a fill, if eligible ---------------
    // The fill for FIFO entry i starts up to `stage_pair_slots_` entries
    // ahead of the entry currently streaming -- that prefetch distance is the
    // double buffering that keeps the steady-state cadence at array_dim
    // cycles/tile despite the start gate. A TMMA's fill additionally needs
    // the SMEM read-port grant COMMITTED (a REGISTERED read, spec sec 5.7).
    //
    // `staged_fill` is a plain local, not a member: it exists only to let a
    // ZERO-COST fill entry (TMEMLD/TMEMZ, which do not use the buffer) be
    // consumed by the schedule block below in the same evaluate. Within one
    // stage that is ordinary combinational logic, and it keeps TMEMLD/TMEMZ
    // timing bit-identical to the pre-buffer model. A real (fetching) fill
    // can never be consumed same-cycle: its ready_cycle is strictly greater
    // than `now`.
    const FillEntry* staged_fill = nullptr;
    FillEntry staged_fill_storage;
    if (compute_stage_fill_startable(now)) {
        const TensorOp& fill_op = fifo_.current()[filled_.current_size()];
        if (!uses_stage_buffer(fill_op.type)) {
            // TMEMLD/TMEMZ: no staging work, no slot, no start constraint.
            filled_.stage_push(staged_fill_storage);
            staged_fill = &staged_fill_storage;
        } else if (smem_owned_.current()) {
            const BufferedTile& resident = buffered_a_.current();
            const bool a_reused = stage_a_reuse_ && resident.valid &&
                                  resident.base == fill_op.a_base;
            const uint32_t fetch_cycles = compute_stage_fetch_cycles(
                fill_op.a_base, fill_op.b_base, a_reused);
            staged_fill_storage.fetch_cycles = fetch_cycles;
            staged_fill_storage.fill_end_cycle = now + fetch_cycles - 1;
            staged_fill_storage.ready_cycle = now + fetch_cycles;
            staged_fill_storage.occupies_slot = true;
            staged_fill_storage.a_reused = a_reused;
            filled_.stage_push(staged_fill_storage);
            staged_fill = &staged_fill_storage;
            buffered_a_.set_next(BufferedTile{true, fill_op.a_base});
            FillRecord rec;
            rec.valid = true;
            rec.fetch_cycles = fetch_cycles;
            rec.a_reused = a_reused;
            stage_fill_this_cycle_.drive(rec);
        }
    }

    // ---- Boundary capture of the staging fill's addressed read ----------
    // A pure query over committed fill state plus the entry staged just above,
    // whose first read is this cycle. One aligned bank-row read per fill cycle,
    // walking the B tile's rows then the A tile's (spec sec 4.6.1); fills never
    // overlap, so at most one record exists per cycle. A TMEMLD burst cannot
    // land on a fill cycle either -- a fill may not start until that burst has
    // passed -- so the two `read` sub-streams never collide.
    if (boundary_trace_ != nullptr) {
        const FillReadEvent fill_read = compute_fill_read(now, staged_fill);
        if (fill_read.valid) {
            boundary_trace_->stage_smem_event(now, TensorSmemEventKind::READ,
                                              /*fill_read=*/true,
                                              /*tmemld_burst=*/false,
                                              fill_read.address);
        }
    }

    // ---- Schedule the next not-yet-scheduled FIFO entry, if eligible -----
    // Scheduled entries are always a prefix of fifo_ (scheduling proceeds
    // strictly in FIFO/arrival order -- back-to-back TMMAs chain forward,
    // and TMEMLD/TMEMZ block anything from starting ahead of them).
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
        // TMEMLD still takes its SMEM burst directly from the scratchpad, so
        // it may only START once ownership was granted on a PRIOR cycle
        // (COMMITTED true, spec sec 5.7). A TMMA reads the staging buffer
        // instead and is gated by fill residency below; TMEMZ by neither.
        const bool smem_ok = next_op.type != InstructionType::TMEM_LOAD ||
                             smem_owned_.current();
        // The start gate (spec sec 4.6.1): a TMMA's weight stream may only
        // BEGIN once both operands are fully resident -- its fill entry
        // exists and its ready_cycle has passed. The array is never stalled
        // mid-tile: a slow fill delays a tile START, it never interrupts one.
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
            // Boundary capture: a TMEMLD's single full-bandwidth SMEM burst is
            // its execute cycle, which is the cycle it starts -- so the read is
            // observed here rather than inferred from a later cycle.
            if (boundary_trace_ != nullptr &&
                next_op.type == InstructionType::TMEM_LOAD) {
                boundary_trace_->stage_smem_event(now, TensorSmemEventKind::READ,
                                                  /*fill_read=*/false,
                                                  /*tmemld_burst=*/true,
                                                  next_op.a_base);
            }
            // Observation only: analyze the stream this op is about to run
            // and stage the result for commit(). Nothing here influences
            // entry.completion_cycle or any scheduling decision above.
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
    // A pure query over committed schedule state, evaluated once per cycle.
    // An op scheduled THIS cycle cannot contribute: its first presented write
    // is array_lat() + rmw_pipeline_depth_ + 1 cycles away.
    if (boundary_trace_ != nullptr) {
        const TmemWriteEvent write = compute_tmem_write(now);
        if (write.valid) {
            boundary_trace_->stage_tmem_write(now, write.row, write.half,
                                              write.last);
        }
    }

    // ---- Completion check --------------------------------------------
    // Strictly serialized through the FIFO head: at most one completion per
    // cycle (the scheduled_ front, which corresponds to fifo_'s front).
    if (!scheduled_.current_empty() &&
        now >= scheduled_.current_front().completion_cycle) {
        const TensorOp& done = fifo_.current_front();
        CompletionRequest req;
        req.valid = true;
        req.warp_id = done.warp_id;
        req.type = done.type;
        next_completion_.drive(req);
        // Boundary capture: the row-22 backward decrement, plus -- for the two
        // OVERWRITING op types -- the single TMEM write they present, which by
        // the uniform completion rule lands on this same cycle.
        if (boundary_trace_ != nullptr) {
            if (done.type != InstructionType::TMMA) {
                boundary_trace_->stage_tmem_ovw(now, done.effective_row);
            }
            boundary_trace_->stage_completion(now, done.warp_id, done.type);
        }
    }

    // Utilization scratch flag: any work resident this cycle (start-of-cycle
    // FIFO occupancy, or a fresh push this same cycle). Captured here
    // (mirroring the other units' *_this_cycle_ pattern) so commit() can
    // increment the Stats counter exactly once per logical cycle even
    // across a re-evaluated stalled cycle.
    tile_active_this_cycle_.drive(!fifo_.current_empty() || accepted_this_cycle_.value());
}

void TensorUnit::commit() {
    // TENSOR is a canonical frozen unit (spec sec 4.6.1): on a stalled cycle
    // stream slots pause and no completion fires -- the whole unit (its own
    // FIFOs, logical clock, and SMEM grant) freezes in lockstep via this
    // early return, exactly like the other five canonical units.
    if (wb_arbiter_ != nullptr && wb_arbiter_->next_writeback_stall()) {
        // The frozen cycle is the boundary capture's logical->real map: no
        // logical-time record is emitted (this cycle's staged set is dropped
        // and re-staged identically next cycle), only the frozen REAL cycle.
        if (boundary_trace_ != nullptr) {
            boundary_trace_->record_stall(sim_cycle_ != nullptr ? *sim_cycle_ : 0);
        }
        return;
    }

    if (next_completion_.value().valid) {
        fifo_.stage_pop();
        scheduled_.stage_pop();
        // filled_ is a superset prefix of scheduled_; the head of all three
        // is the same op, so they pop together and stay index-aligned.
        filled_.stage_pop();
        if (scoreboard_ != nullptr) {
            scoreboard_->decrement_outstanding_tensor(next_completion_.value().warp_id);
        }
        // Observation-only: retire this op's row set from the same-warp TMEMRD
        // hazard checker on exactly the event that drops the outstanding-tensor
        // counter, so the pending-row set and the counter can never disagree
        // about what is still in flight. Retirement is per-warp FIFO order,
        // which the orchestrator's single FIFO makes program order.
        if (tmem_hazard_ != nullptr) {
            tmem_hazard_->retire_write(next_completion_.value().warp_id);
        }
        if (next_completion_.value().type == InstructionType::TMMA) {
            stats_.tensor_mma_count++;
        }
    }
    next_completion_.reset();

    // Tensor-FIFO occupancy histogram (spec Appendix B.3: "tensor_fifo_
    // occupancy histogram"). Sampled once per non-frozen commit -- the
    // writeback-stall early return above already guarantees a frozen
    // re-evaluation never reaches this point, so no separate gating flag is
    // needed here (unlike tensor_tile_cycles/tensor_stream_smem_blocked_cycles
    // below, which are gated on scratch flags because they capture something
    // that only sometimes happened THIS cycle -- FIFO occupancy is always
    // defined). Bucket = the committed FIFO size at the start of this cycle
    // (fifo_.current_size(), read before commit_all() applies this cycle's
    // push/pop), clamped into the last bucket for any tensor_fifo_depth
    // configured larger than the histogram's 17 buckets.
    {
        const size_t occupancy = std::min(
            fifo_.current_size(), stats_.tensor_fifo_occupancy_histogram.size() - 1);
        stats_.tensor_fifo_occupancy_histogram[occupancy]++;
    }

    // Utilization / occupancy stats, gated on this-cycle scratch flags so a
    // re-evaluated stalled cycle (which returned above) never double-counts.
    if (tile_active_this_cycle_.value()) {
        stats_.tensor_tile_cycles++;
    }
    if (smem_owned_.next()) {
        stats_.tensor_stream_smem_blocked_cycles++;
    }
    if (accepted_this_cycle_.value()) {
        fifo_pushes_total_.set_next(fifo_pushes_total_.next() + 1);
    }

    // Operand staging buffer (spec sec 4.6.1), gated on the same kind of
    // per-cycle scratch flag as the counters above.
    if (stage_fill_this_cycle_.value().valid) {
        const FillRecord& rec = stage_fill_this_cycle_.value();
        stats_.tensor_stage_fills++;
        stats_.tensor_stage_fetch_cycles += rec.fetch_cycles;
        if (rec.a_reused) {
            stats_.tensor_stage_a_reuse_hits++;
        } else {
            stats_.tensor_stage_a_reuse_misses++;
        }
    }
    if (stage_start_stalled_.value()) {
        stats_.tensor_stage_start_stall_cycles++;
    }

    // Streamer bank model (spec sec 4.6.1 C1-C3), folded in exactly once per
    // scheduled SMEM-reading op. Gated on the scratch flag for the same
    // reason as the counters above: a writeback-stall-frozen cycle returned
    // before reaching here, and its identical re-evaluation re-drives the
    // wire, so the op is counted once rather than once per stalled cycle.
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

    // This cycle committed, so its staged boundary records are real: flush
    // them in the schema's fixed stream order.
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
}

WritebackEntry TensorUnit::consume_result() {
    assert(false && "TensorUnit::consume_result() must never be called -- "
                     "TENSOR is off-arbiter, the sole TMEM writer (spec sec 4.6.1, 4.7)");
    return WritebackEntry{};
}

} // namespace gpu_sim
