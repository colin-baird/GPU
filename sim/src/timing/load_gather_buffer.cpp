#include "gpu_sim/timing/load_gather_buffer.h"
#include <cassert>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace gpu_sim {

LoadGatherBufferFile::LoadGatherBufferFile(uint32_t num_warps, Stats& stats)
    : num_warps_(num_warps), stats_(stats) {
    { const char* e = std::getenv("GPU_SIM_COMBO");
      if (e != nullptr && e[0] == '1') entries_per_warp_ = 4; }
    // Enroll every Reg so commit_all() / reset_all() drive them uniformly.
    // The constructor sizes the buffers_ vector to num_warps_ entries (Reg's
    // default value-initialization leaves it empty); set_next + commit()
    // leaves both current_ and next_ sized (commit copies current_=next_).
    // Reg::initialize() sizes both slots in one step.
    register_state(&buffers_, &rr_pointer_, &claim_request_, &has_result_,
                   &wb_request_);
    buffers_.initialize(
        std::vector<LoadGatherBuffer>(num_warps * entries_per_warp_));
}

// Fallback resolution for a lookup that matched no entry: at one entry per
// warp the warp's sole buffer is the target whether or not a claim preceded
// it (unit fixtures drive the client face without a coalescer claim, and a
// re-claim overwrites in place). At more than one entry the target is
// ambiguous — a routing violation — and the check must survive NDEBUG, since
// Release builds (bench_compare) are exactly where the multi-entry variant
// runs.
uint32_t LoadGatherBufferFile::base_entry_or_fatal(uint32_t warp_id,
                                                   const char* context) const {
    if (entries_per_warp_ != 1) {
        throw std::logic_error(std::string("LoadGatherBufferFile: ") + context +
                               " with no unique target entry at " +
                               std::to_string(entries_per_warp_) +
                               " entries per warp");
    }
    return warp_id * entries_per_warp_;
}

bool LoadGatherBufferFile::current_busy(uint32_t warp_id) const {
    // Coalescing's per-warp claim gate, REGISTERED: the busy flag is a flop
    // output, so a claim is visible to the coalescing unit the cycle AFTER it
    // is taken. Nothing forwards it combinationally. The coalescing unit's own
    // start gate carries an explicit same-warp term, which is what keeps a
    // warp from racing a claim it fired one cycle earlier — the only claim
    // that can sit inside the lag belongs to a slot that unit still occupies.
    const uint32_t base = warp_id * entries_per_warp_;
    for (uint32_t e = 0; e < entries_per_warp_; ++e) {
        if (!buffers_.current()[base + e].busy) return false;
    }
    return true;
}

bool LoadGatherBufferFile::current_claim_blocked(uint32_t warp_id,
                                                 uint8_t dest_reg) const {
    const uint32_t base = warp_id * entries_per_warp_;
    bool any_free = false;
    for (uint32_t e = 0; e < entries_per_warp_; ++e) {
        const auto& buf = buffers_.current()[base + e];
        if (!buf.busy) { any_free = true; continue; }
        if (buf.dest_reg == dest_reg) return true;
    }
    return !any_free;
}

bool LoadGatherBufferFile::current_file_busy() const {
    if (wb_request_.current().valid) return true;
    for (const auto& buf : buffers_.current()) {
        if (buf.busy) return true;
    }
    return false;
}

void LoadGatherBufferFile::claim(uint32_t warp_id, uint8_t dest_reg, uint32_t pc,
                                 uint64_t issue_cycle, uint32_t raw_instruction,
                                 uint32_t active_mask) {
    // REGISTERED claim. Writes only into the staged claim_request_;
    // gather_file_.evaluate() at the next tick reads the committed
    // claim_request_ (after commit flips next -> current) and applies the
    // metadata + busy mutation. Coalescing's per-warp gate
    // (current_busy(warp)) rejects double claims because a stale
    // buf.busy=false read at cycle N+1 cannot race with an unapplied claim —
    // gather_file.evaluate runs before coalescing.evaluate in the tick sweep.
    auto& req = claim_request_.next_mut();
    assert(!req.valid && "claim() with a pending claim slot");
    req.valid = true;
    req.warp_id = warp_id;
    req.dest_reg = dest_reg;
    req.pc = pc;
    req.issue_cycle = issue_cycle;
    req.raw_instruction = raw_instruction;
    req.active_mask = active_mask;
    // claim() does NOT touch the shared port-claim flag — arbitration is
    // owned at the LoadGatherBufferFile level (single physical extraction
    // port per spec §5.3). A fresh claim does not imply a port write; the
    // subsequent try_write does.
}

bool LoadGatherBufferFile::try_write(uint32_t warp_id, uint8_t dest_reg,
                                     uint32_t lane_mask,
                                     const std::array<uint32_t, WARP_SIZE>& values,
                                     GatherWriteSource source) {
    uint32_t write_idx = num_warps_ * entries_per_warp_;
    const uint32_t base = warp_id * entries_per_warp_;
    for (uint32_t e = 0; e < entries_per_warp_; ++e) {
        const auto& b = buffers_.next()[base + e];
        if (b.busy && b.dest_reg == dest_reg) { write_idx = base + e; break; }
    }
    if (write_idx == num_warps_ * entries_per_warp_) {
        write_idx = base_entry_or_fatal(warp_id, "dest-keyed gather write");
    }
    return write_at(write_idx, lane_mask, values, source);
}

bool LoadGatherBufferFile::try_write(uint32_t warp_id, uint32_t lane_mask,
                                     const std::array<uint32_t, WARP_SIZE>& values,
                                     GatherWriteSource source) {
    uint32_t write_idx = num_warps_ * entries_per_warp_;
    uint32_t busy_count = 0;
    const uint32_t base = warp_id * entries_per_warp_;
    for (uint32_t e = 0; e < entries_per_warp_; ++e) {
        if (buffers_.next()[base + e].busy) {
            write_idx = base + e;
            busy_count++;
        }
    }
    if (busy_count != 1) {
        write_idx = base_entry_or_fatal(warp_id, busy_count == 0
                                                     ? "warp-keyed gather write"
                                                     : "ambiguous warp-keyed gather write");
    }
    return write_at(write_idx, lane_mask, values, source);
}

bool LoadGatherBufferFile::write_at(uint32_t entry_index, uint32_t lane_mask,
                                    const std::array<uint32_t, WARP_SIZE>& values,
                                    GatherWriteSource source) {
    // The atomic apply-point for a line-to-gather-buffer extraction: the
    // cache calls this when the extraction completes, whether that is the
    // cycle it was granted the lane<->line network or a later beat of a
    // multi-beat crossing (§5.2.1 — slots become visible atomically at
    // extraction completion).
    //
    // Read the live `next_port_claimed_` flag. A fill install carries no
    // lane data and never reaches here; the single caller today is the
    // cache's deferred-apply pass (L1Cache::apply_line_port_results), which
    // grants at most one apply per cycle. `commit()` resets the wire at end
    // of cycle. The port is a single shared resource (spec §5.3 Port model:
    // one line-to-gather-buffer extraction per cycle, FILL > secondary >
    // HIT); the flag is this invariant's guard rather than live arbitration
    // between concurrent writers.
    if (next_port_claimed_.value()) {
        // With one apply per cycle and one caller, this branch firing means
        // two applies landed on the port in the same cycle — an invariant
        // violation, not an expected contention outcome.
        if (source == GatherWriteSource::HIT) {
            stats_.gather_buffer_port_conflict_cycles++;
        }
        return false;
    }

    // The fill lands in the staged buffers. seed_next() at the top of the
    // tick seeded next from current, so the accumulation below extends
    // committed state; commit() flips next -> current.
    auto& buf = buffers_.next_mut()[entry_index];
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
    // seed_all() seeds every enrolled Reg / PulseReg. The gather buffer is
    // NOT frozen by the writeback stall, so this runs unconditionally every
    // cycle.
    //
    // buffers_, rr_pointer_, has_result_ are Reg<T>: seed copies next_ =
    // current_. claim_request_ is PulseReg<T>: seed defaults next_ = T{}.
    seed_all();
}

void LoadGatherBufferFile::evaluate() {
    // Apply a deferred claim if one is pending. The claim mutation sets only
    // metadata + busy. Same-cycle write ordering: this evaluate runs before
    // cache.evaluate() in tick(), so any FILL/secondary write deposited this
    // cycle observes the freshly-applied claim metadata.
    //
    // The claim writes ONLY into the staged buffers (buffers_.next_mut());
    // commit() latches, so the busy level a claim raises reaches the
    // coalescing unit's gate on the following cycle — the registered
    // publication §5.2.1 states, with that unit's same-warp start term
    // covering the lag. A fresh claim lands on an idle buffer, so the per-lane
    // fill fields are already cleared (the prior consume_result/release reset
    // them) and need no touch here.
    if (claim_request_.current().valid) {
        const auto& req = claim_request_.current();
        uint32_t claim_idx = num_warps_ * entries_per_warp_;
        const uint32_t base = req.warp_id * entries_per_warp_;
        for (uint32_t e = 0; e < entries_per_warp_; ++e) {
            if (!buffers_.current()[base + e].busy) { claim_idx = base + e; break; }
        }
        if (claim_idx == num_warps_ * entries_per_warp_) {
            claim_idx = base_entry_or_fatal(req.warp_id, "deferred gather claim");
        }

        auto& buf = buffers_.next_mut()[claim_idx];
        buf.busy = true;
        buf.dest_reg = req.dest_reg;
        buf.pc = req.pc;
        buf.issue_cycle = req.issue_cycle;
        buf.raw_instruction = req.raw_instruction;
        // Latch the active mask (§2.6) at claim time -- completion for this
        // buffer is filled_count == popcount(expected_mask), not
        // filled_count == WARP_SIZE, so a divergent load's inactive lanes
        // (which never receive a fill) do not block retirement.
        buf.expected_mask = req.active_mask;
        buf.complete = false;
        // claim_request_ is PulseReg<T>. No mid-cycle clear; seed_next() at
        // the top of the next tick defaults next_ to T{}.
    }

    // The x0 drop (§5.2.1). A completed buffer whose dest_reg is x0 writes no
    // register, so it is released the cycle its completion becomes visible:
    // it never presents, consumes no writeback-port cycle, and — the clause
    // that makes the rule load-bearing rather than cosmetic — does NOT advance
    // the round-robin pointer. The drop pays none of the request pipeline's
    // cycles: it reads the registered completion directly, touches no shared
    // resource and traverses no selection, so any number of buffers may drop
    // on one cycle, including the cycle another buffer's writeback is
    // accepted. The load itself still executed in full (it claimed a buffer
    // and drove the cache/memory access); only the dead register write is
    // elided. LDST reserves no writeback-bitmap slot, so no scheduler-side
    // reservation has to be reconciled.
    for (uint32_t w = 0; w < num_warps_ * entries_per_warp_; ++w) {
        const auto& committed = buffers_.current()[w];
        if (!committed.busy || !committed.complete || committed.dest_reg != 0) {
            continue;
        }
        auto& dropped = buffers_.next_mut()[w];
        dropped.busy = false;
        dropped.complete = false;
        dropped.slot_valid.fill(false);
        dropped.filled_count = 0;
        stats_.loads_dropped_x0++;
    }

    // The round-robin pick. One RAM read port and one writeback face, so
    // completions are serialized: a winner is picked only while no request is
    // in flight, and the pointer it scans from moves only on an accepted
    // writeback (§5.2.1's fairness rule).
    if (!wb_request_.current().valid) {
        const uint32_t rr = rr_pointer_.current();
        const uint32_t total = num_warps_ * entries_per_warp_;
        for (uint32_t i = 0; i < total; ++i) {
            const uint32_t idx = (rr + i) % total;
            const auto& buf = buffers_.current()[idx];
            if (!buf.busy || !buf.complete || buf.dest_reg == 0) continue;
            GatherWritebackRequest req;
            req.valid = true;
            req.warp_id = idx;
            req.cycles_left = LSU_GATHER_WB_REQUEST_CYCLES;
            wb_request_.set_next(req);
            break;
        }
    }
}

void LoadGatherBufferFile::commit() {
    // Reset the port-claim wire so the next tick starts with the port free.
    // This stays in commit() (not at the top of evaluate as the cross-stage
    // Wire pattern dictates) — the claim must persist across the whole tick
    // (FILL/secondary/HIT all run within one tick), only clearing at the
    // cycle boundary.
    next_port_claimed_.reset();

    // Apply the REGISTERED buffer release driven by consume_result() this
    // cycle. busy/slot_valid/filled_count are reset in the staged buffer
    // copy (the about-to-be-committed value), and the round-robin pointer
    // advances past the retired buffer. Backed by
    // Wire<GatherReleaseRequest>. The wire was driven by consume_result()
    // earlier this tick; reset() at the end of commit() clears it at the
    // cycle boundary (same convention as next_port_claimed_).
    const auto& release = next_release_.value();
    if (release.valid) {
        auto& buf = buffers_.next_mut()[release.warp_id];
        buf.busy = false;
        buf.complete = false;
        buf.slot_valid.fill(false);
        buf.filled_count = 0;
        rr_pointer_.set_next((release.warp_id + 1) %
                             (num_warps_ * entries_per_warp_));
        // The request face frees with the accept; the next pick fires on the
        // cycle after, reading the pointer this accept just advanced.
        wb_request_.set_next(GatherWritebackRequest{});
    }
    next_release_.reset();

    // Latch the REGISTERED completion level from the about-to-be-committed
    // buffer state (i.e. buffers_.next(), the value that commit_all() below is
    // about to latch into buffers_.current()), so a buffer's completion is
    // first readable the cycle AFTER the fill that completed it. Completion is
    // filled_count == popcount(expected_mask) (§2.6), not filled_count ==
    // WARP_SIZE: a divergent load's inactive lanes never receive a fill, so
    // gating on WARP_SIZE would hang the warp forever. A uniform load has
    // expected_mask == 0xFFFFFFFFu, so popcount == 32, equivalent to gating
    // directly on WARP_SIZE.
    //
    // The scan reads buffers_.next() — the CONST staged accessor — and reaches
    // for next_mut() only inside the branch that actually writes. next_mut()
    // marks the register dirty unconditionally (it hands out a mutable
    // reference and cannot tell), so scanning through it would pin this ~1.5 KB
    // vector dirty on every cycle of every run and defeat the seed/commit skip;
    // see resources/timing_discipline.md § The dirty-flag skip. Writing an
    // entry does not disturb the remaining reads: the write only ever touches
    // the entry just examined.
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

    // Walk the in-flight request's countdown: the pick's own registered cycle
    // and the value RAM's two-cycle read. The request stands — and the arbiter
    // sees it via current_has_result() — on the cycle the countdown reaches
    // zero, with its data face already stable.
    if (wb_request_.next().valid && wb_request_.next().cycles_left > 0) {
        wb_request_.next_mut().cycles_left--;
    }
    has_result_.set_next(wb_request_.next().valid &&
                         wb_request_.next().cycles_left == 0);

    // Flip every enrolled Reg in one sweep (buffers_, rr_pointer_,
    // claim_request_, has_result_, wb_request_). After this, buffers_.current()
    // reflects all of this cycle's try_write() fills, the freshly-applied
    // claim, any release, and the latched completions.
    commit_all();

    // claim_request_ is PulseReg<T>; seed_next() at the top of the next tick
    // defaults next_ to T{}.
}

void LoadGatherBufferFile::reset() {
    // reset_all() value-initializes the Reg's inner storage — buffers_
    // becomes an empty vector; rr_pointer_, has_result_, and claim_request_
    // become T{}. Re-establish the num_warps_ sizing via Reg::initialize.
    // Then clear the plain scratch / staging slots by hand.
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
    // Pure read of committed state. The winner was picked cycles ago and the
    // data face is the value RAM's own output register, so nothing is scanned
    // or selected here — the request simply names its buffer. The buffer is
    // not released here; that committed-state mutation is staged into
    // next_release_ and applied by commit().
    const GatherWritebackRequest& req = wb_request_.current();
    if (!req.valid || req.cycles_left != 0) {
        // Caller must check current_has_result() first.
        return WritebackEntry{};
    }
    const auto& buf = buffers_.current()[req.warp_id];
    WritebackEntry wb;
    wb.valid = true;
    wb.warp_id = warp_of(req.warp_id);
    wb.dest_reg = buf.dest_reg;
    wb.values = buf.values;
    wb.source_unit = ExecUnit::LDST;
    wb.pc = buf.pc;
    wb.raw_instruction = buf.raw_instruction;
    wb.issue_cycle = buf.issue_cycle;

    // Drive the release wire. commit() reads .value(), applies the buffer
    // reset + rr_pointer advance + request clear, and reset()s the wire at the
    // cycle boundary.
    GatherReleaseRequest release;
    release.valid = true;
    release.warp_id = req.warp_id;
    next_release_.drive(release);
    return wb;
}

} // namespace gpu_sim
