#include "gpu_sim/timing/load_gather_buffer.h"
#include <cassert>

namespace gpu_sim {

LoadGatherBufferFile::LoadGatherBufferFile(uint32_t num_warps, Stats& stats)
    : num_warps_(num_warps), stats_(stats) {
    // Enroll every Reg so commit_all() / reset_all() drive them uniformly.
    // The constructor sizes the buffers_ vector to num_warps_ entries (Reg's
    // default value-initialization leaves it empty); set_next + commit()
    // leaves both current_ and next_ sized (commit copies current_=next_).
    // Reg::initialize() sizes both slots in one step.
    register_state(&buffers_, &rr_pointer_, &claim_request_, &has_result_);
    buffers_.initialize(std::vector<LoadGatherBuffer>(num_warps));
}

bool LoadGatherBufferFile::current_busy(uint32_t warp_id) const {
    // Coalescing's per-warp claim gate. Combines the committed busy flag
    // (latched at last commit) with this cycle's just_claimed_ Wire — driven
    // by evaluate() when a deferred claim is applied earlier in this tick
    // (gather.evaluate runs at sweep position #2, coalescing.evaluate at #6,
    // so the wire reflects this tick's claim by the time coalescing reads).
    // Synthesis-faithful combinational forwarding.
    return buffers_.current()[warp_id].busy || just_claimed_.value()[warp_id];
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

bool LoadGatherBufferFile::try_write(uint32_t warp_id, uint32_t lane_mask,
                                     const std::array<uint32_t, WARP_SIZE>& values,
                                     GatherWriteSource source) {
    // The atomic apply-point for a line-to-gather-buffer extraction: the
    // cache calls this when the extraction completes, whether that is the
    // cycle it was granted the lane<->line network or a later beat of a
    // multi-beat crossing (§5.2.1 — slots become visible atomically at
    // extraction completion).
    //
    // Read the live `next_port_claimed_` flag — within a single tick,
    // multiple try_write() calls happen sequentially (FILL first via
    // cache.handle_responses, then secondary via drain_secondary_chain_head,
    // then HIT via coalescing.evaluate -> cache.process_load). The first
    // writer wins; subsequent same-tick writers see the updated `next_*` and
    // bail out. `commit()` resets the wire at end of cycle.
    // The port is a single shared resource (spec §5.3 Port model: one
    // line-to-gather-buffer extraction per cycle, FILL > secondary > HIT).
    if (next_port_claimed_.value()) {
        // FILL > secondary > HIT priority; a false return is always either
        // the HIT path losing to an earlier FILL/secondary in the same cycle,
        // or a secondary losing to a prior FILL. Two FILLs in one cycle
        // cannot occur because the cache accepts at most one fill response
        // per cycle.
        if (source == GatherWriteSource::HIT) {
            stats_.gather_buffer_port_conflict_cycles++;
        }
        return false;
    }

    // The fill lands in the staged buffers. seed_next() at the top of the
    // tick seeded next from current, so the accumulation below extends
    // committed state; commit() flips next -> current.
    auto& buf = buffers_.next_mut()[warp_id];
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
    // commit() latches. Coalescing's same-cycle current_busy() gate observes
    // the fresh claim via the just_claimed_ Wire — synthesis-faithful
    // combinational forwarding. A fresh claim lands on an idle buffer, so
    // the per-lane fill fields are already cleared (the prior
    // consume_result/release reset them) and need no touch here.
    if (claim_request_.current().valid) {
        const auto& req = claim_request_.current();
        assert(!buffers_.current()[req.warp_id].busy &&
               "deferred claim landing on a busy gather buffer");

        auto& buf = buffers_.next_mut()[req.warp_id];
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

        // Drive the per-warp "claim applied this cycle" bit. Coalescing's
        // current_busy(warp_id) reads (committed[warp].busy || wire[warp]).
        std::array<bool, MAX_WARPS> bits{};
        bits[req.warp_id] = true;
        just_claimed_.drive(bits);
        // claim_request_ is PulseReg<T>. No mid-cycle clear; seed_next() at
        // the top of the next tick defaults next_ to T{}.
    }
}

void LoadGatherBufferFile::commit() {
    // Reset the port-claim wire so the next tick starts with the port free.
    // This stays in commit() (not at the top of evaluate as the cross-stage
    // Wire pattern dictates) — the claim must persist across the whole tick
    // (FILL/secondary/HIT all run within one tick), only clearing at the
    // cycle boundary.
    next_port_claimed_.reset();
    // Reset just_claimed_ at the cycle boundary. The wire encodes "claim
    // applied THIS cycle"; by end of tick, gather.evaluate and
    // coalescing.evaluate have both run (positions #2 and #6 in the sweep),
    // so the wire's role is done. Reset here (not at top of evaluate) so a
    // reader that calls current_busy() between commit() and the next
    // evaluate() — for example a test asserting the post-release committed
    // state — observes the cycle as ended.
    just_claimed_.reset();

    // Apply the REGISTERED buffer release driven by consume_result() this
    // cycle. busy/slot_valid/filled_count are reset in the staged buffer
    // copy (the about-to-be-committed value), and the round-robin pointer
    // advances past the retired buffer. Backed by
    // Wire<GatherReleaseRequest>. The wire was driven by consume_result()
    // earlier this tick; reset() at the end of commit() clears it at the
    // cycle boundary (same convention as next_port_claimed_ / just_claimed_).
    const auto& release = next_release_.value();
    if (release.valid) {
        auto& buf = buffers_.next_mut()[release.warp_id];
        buf.busy = false;
        buf.slot_valid.fill(false);
        buf.filled_count = 0;
        rr_pointer_.set_next((release.warp_id + 1) % num_warps_);
    }
    next_release_.reset();

    // Recompute the REGISTERED has-result flag from the about-to-be-committed
    // buffer state (i.e. buffers_.next(), the value that commit_all() below is
    // about to latch into buffers_.current()). Stage it via set_next so
    // commit_all() flips it atomically with buffers_. Scanning is
    // O(num_warps), bounded.
    //
    // A completed load whose architectural destination is x0 writes nothing —
    // the GPRF write is a nop (spec §8). The load still executed in full (it
    // claimed a buffer, accessed the cache/memory, and assembled every active
    // lane, §2.6), but its result must NOT be presented to the writeback
    // arbiter: doing so would occupy the shared writeback port for a write
    // that does nothing.
    // So drop the completed x0 buffer right here — free the slot in the
    // about-to-be-committed copy exactly as a release would, but WITHOUT
    // advancing the round-robin pointer (x0 loads never compete for the port,
    // so they must not perturb its fairness) and without raising has_result_.
    // The drop is atomic with the completion: the buffer transitions
    // busy -> free within this one commit, so it is never observable as a
    // complete buffer by the arbiter or the trace path (both read committed
    // state). LDST reserves no writeback-bitmap slot, so no scheduler-side
    // reservation has to be reconciled.
    //
    // The scan itself reads buffers_.next() — the CONST staged accessor — and
    // reaches for next_mut() only inside the x0-drop branch that actually
    // writes. next_mut() marks the register dirty unconditionally (it hands
    // out a mutable reference and cannot tell), so scanning through it would
    // pin this ~1.5 KB vector dirty on every cycle of every run and defeat
    // the seed/commit skip; see resources/timing_discipline.md § The
    // dirty-flag skip. Writing an entry does not disturb the remaining reads:
    // the drop only ever touches the entry just examined.
    bool any_full = false;
    const std::size_t num_buffers = buffers_.next().size();
    for (std::size_t w = 0; w < num_buffers; ++w) {
        const auto& buf = buffers_.next()[w];
        // Completion is filled_count == popcount(expected_mask) (§2.6), not
        // filled_count == WARP_SIZE: a divergent load's inactive lanes never
        // receive a fill, so gating on WARP_SIZE would hang the warp forever.
        // A uniform load has expected_mask == 0xFFFFFFFFu, so popcount == 32,
        // equivalent to gating directly on WARP_SIZE.
        if (!(buf.busy &&
              buf.filled_count == static_cast<uint32_t>(__builtin_popcount(buf.expected_mask)))) {
            continue;
        }
        if (buf.dest_reg == 0) {
            auto& dropped = buffers_.next_mut()[w];
            dropped.busy = false;
            dropped.slot_valid.fill(false);
            dropped.filled_count = 0;
            stats_.loads_dropped_x0++;
            continue;
        }
        any_full = true;
    }
    has_result_.set_next(any_full);

    // Flip every enrolled Reg in one sweep (buffers_, rr_pointer_,
    // claim_request_, has_result_). After this, buffers_.current() reflects
    // all of this cycle's try_write() fills, the freshly-applied claim, and
    // any release; rr_pointer_, has_result_, and claim_request_ are similarly
    // latched. The release mutation above touches only buffers_.next_mut()
    // and rr_pointer_.next_mut(); the commit_all() flip then latches
    // current = next for both.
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
    buffers_.initialize(std::vector<LoadGatherBuffer>(num_warps_));
    next_port_claimed_.reset();
    just_claimed_.reset();
    next_release_.reset();
}

void LoadGatherBufferFile::flush() {
    reset();
}

WritebackEntry LoadGatherBufferFile::consume_result() {
    // Pure read of committed buffer state. The round-robin scan observes
    // only buffers_.current() — try_write() this cycle lands in
    // buffers_.next_mut() — so the result is independent of where wb_arbiter
    // sits in the evaluate sweep relative to the cache. The buffer is not
    // released here; that committed-state mutation is staged into
    // next_release_ and applied by commit().
    const auto& current_buffers = buffers_.current();
    const uint32_t rr = rr_pointer_.current();
    for (uint32_t i = 0; i < num_warps_; ++i) {
        uint32_t idx = (rr + i) % num_warps_;
        const auto& buf = current_buffers[idx];
        // Completion is filled_count == popcount(expected_mask) (§2.6) --
        // see the mirror check in commit() above and in TimingModel's trace
        // snapshot for the rationale.
        if (buf.busy &&
            buf.filled_count == static_cast<uint32_t>(__builtin_popcount(buf.expected_mask))) {
            WritebackEntry wb;
            wb.valid = true;
            wb.warp_id = idx;
            wb.dest_reg = buf.dest_reg;
            wb.values = buf.values;
            wb.source_unit = ExecUnit::LDST;
            wb.pc = buf.pc;
            wb.raw_instruction = buf.raw_instruction;
            wb.issue_cycle = buf.issue_cycle;

            // Drive the release wire. commit() reads .value(), applies the
            // buffer reset + rr_pointer advance, and reset()s the wire at the
            // cycle boundary.
            GatherReleaseRequest req;
            req.valid = true;
            req.warp_id = idx;
            next_release_.drive(req);
            return wb;
        }
    }
    // Caller must check current_has_result() first.
    return WritebackEntry{};
}

} // namespace gpu_sim
