#include "gpu_sim/timing/warp_scheduler.h"

#include "gpu_sim/timing/ldst_unit.h"
#include "gpu_sim/timing/writeback_arbiter.h"
#include "gpu_sim/timing/divide_unit.h"
#include "gpu_sim/timing/tensor_unit.h"
#include "gpu_sim/timing/copy_engine.h"
#include "gpu_sim/timing/shared_memory_unit.h"
#include "gpu_sim/timing/tmem_hazard_tracker.h"

#include <algorithm>
#include <cassert>
#include <sstream>
#include <stdexcept>

namespace gpu_sim {

SchedulerIssueOutcome WarpScheduler::unit_busy_outcome(ExecUnit unit) {
    switch (unit) {
        case ExecUnit::ALU:      return SchedulerIssueOutcome::UNIT_BUSY_ALU;
        case ExecUnit::MULTIPLY: return SchedulerIssueOutcome::UNIT_BUSY_MULTIPLY;
        case ExecUnit::DIVIDE:   return SchedulerIssueOutcome::UNIT_BUSY_DIVIDE;
        case ExecUnit::SFU:      return SchedulerIssueOutcome::UNIT_BUSY_SFU;
        case ExecUnit::LDST:     return SchedulerIssueOutcome::UNIT_BUSY_LDST;
        case ExecUnit::TENSOR:   return SchedulerIssueOutcome::UNIT_BUSY_TENSOR;
        case ExecUnit::COPY:     return SchedulerIssueOutcome::UNIT_BUSY_COPY;
        case ExecUnit::SYSTEM:
        case ExecUnit::NONE:
            break;
    }
    // Unreachable: this is called only from the issue gate, which fires for an
    // op that writes the GPRF — always one of the dispatch units above.
    // SYSTEM/NONE never reach here (neither has a dispatch unit); COPY and
    // TENSOR reach the gate through their own FIFO-occupancy arms, which set
    // their outcome directly rather than calling this helper.
    assert(false && "unit_busy_outcome: non-dispatch unit");
    return SchedulerIssueOutcome::UNIT_BUSY_ALU;
}

void WarpScheduler::count_issue_mix(const DecodedInstruction& d) {
    stats_.issued_by_type[static_cast<size_t>(d.type)]++;
    switch (d.type) {
        case InstructionType::ALU_R:
            stats_.issued_alu_r_ops[static_cast<size_t>(d.alu_op)]++;
            break;
        case InstructionType::ALU_I:
            stats_.issued_alu_i_ops[static_cast<size_t>(d.alu_op)]++;
            break;
        case InstructionType::LOAD:
        case InstructionType::STORE:
            stats_.issued_mem_ops[static_cast<size_t>(d.mem_op)]++;
            break;
        case InstructionType::MUL:
        case InstructionType::DIV:
            stats_.issued_muldiv_ops[static_cast<size_t>(d.muldiv_op)]++;
            break;
        default:
            break;
    }
}

void WarpScheduler::issue_consumed(WarpId warp, const DecodedInstruction& d,
                                   SchedulerIssueOutcome outcome) {
    warps_[warp].instr_buffer.stage_pop();
    diagnostics_.next_mut()[warp] = outcome;
    stats_.total_instructions_issued++;
    stats_.warp_instructions[warp]++;
    count_issue_mix(d);
}

WarpScheduler::WarpScheduler(uint32_t num_warps, WarpState* warps,
                             FunctionalModel& func_model, Stats& stats,
                             uint32_t multiply_pipeline_stages,
                             uint32_t num_multiply_lanes,
                             uint32_t num_sfu_lanes,
                             bool tmemrd_hazard_fatal)
    : num_warps_(num_warps), warps_(warps),
      func_model_(func_model), stats_(stats),
      multiply_pipeline_stages_(multiply_pipeline_stages),
      num_multiply_lanes_(num_multiply_lanes),
      num_sfu_lanes_(num_sfu_lanes),
      tmemrd_hazard_fatal_(tmemrd_hazard_fatal) {
    if (multiply_pipeline_stages_ == 0) {
        throw std::invalid_argument("multiply_pipeline_stages must be >= 1");
    }
    if (num_multiply_lanes_ == 0 || num_multiply_lanes_ > WARP_SIZE) {
        throw std::invalid_argument("num_multiply_lanes must be in [1, 32]");
    }
    if (num_sfu_lanes_ == 0 || num_sfu_lanes_ > WARP_SIZE) {
        throw std::invalid_argument("num_sfu_lanes must be in [1, 32]");
    }
    // MULTIPLY drain spacing: the lane front end frees for the next op only
    // after all ceil(WARP_SIZE / lanes) groups have entered the pipeline.
    multiply_iteration_latency_ =
        compute_multiply_drain_groups(num_multiply_lanes_);
    // SFU busy-occupancy / issue spacing: ceil(WARP_SIZE / num_sfu_lanes) issue
    // cycles + the 5-stage pipeline drain (the single busy slot holds one op for
    // the whole occupancy, so consecutive issues space by this).
    sfu_iteration_latency_ = compute_sfu_occupancy(num_sfu_lanes_);
    // Size BOTH slots of the bitmap register so seed_all() / commit_all() copy
    // same-sized vectors and so the in-place mutation in evaluate() addresses a
    // sized buffer.
    const size_t bitmap_len =
        compute_writeback_bitmap_len(multiply_pipeline_stages_,
                                     num_multiply_lanes_, num_sfu_lanes_);
    writeback_bitmap_.initialize(std::vector<std::optional<ExecUnit>>(
        bitmap_len, std::nullopt));
    register_state(&rr_pointer_, &unit_busy_, &writeback_bitmap_,
                   &bitmap_head_, &output_,
                   &diagnostics_, &ldst_issued_total_, &tensor_issued_total_,
                   &copy_issued_total_, &smem_issued_total_, &logical_cycle_,
                   &smem_pred_free_, &smem_pred_valid_, &barrier_arrived_,
                   &gbar_arrived_);
}

bool WarpScheduler::current_gbar_all_arrived() const {
    uint32_t active_count = 0;
    uint32_t arrived_count = 0;
    for (uint32_t w = 0; w < num_warps_; ++w) {
        if (!warps_[w].active_.current()) continue;
        ++active_count;
        if (gbar_arrived_.current()[w]) ++arrived_count;
    }
    return active_count > 0 && arrived_count == active_count;
}

void WarpScheduler::release_gbarrier() {
    // reset() writes T{} into both slots, which for std::array<bool> is
    // all-false — the atomic clear the release requires.
    gbar_arrived_.reset();
    stats_.gbarrier_releases++;
}

bool WarpScheduler::smem_reservable(const DecodedInstruction& d,
                                    bool writes_back) const {
    if (smem_wb_offset_ == 0 || !writes_back ||
        d.type != InstructionType::SHARED_LOAD || smem_unit_ == nullptr ||
        smem_wb_offset_ >=
            static_cast<uint32_t>(writeback_bitmap_.next().size())) {
        return false;
    }
    // Path empty: the fast-path distance holds trivially.
    if (smem_issued_total_.next() == smem_unit_->current_completions_total()) {
        return true;
    }
    // Pipelined case: every in-flight op is a reserved load on schedule
    // (smem_pred_valid_), and the last one's writeback -- which releases the
    // single-in-flight unit -- lands strictly before the cycle this load's
    // pop wants the unit. The unit's release commits at the predecessor's
    // writeback cycle (pred_free in this clock), so the successor can pop
    // from pred_free + 1 on, and its natural completion is exactly its
    // reserved slot only if it pops at its nominal cycle: there is no hold
    // margin, so a pop that slips one cycle lands one cycle late and
    // preempts. Boundary-exact: at the addr-gen-gated minimum issue spacing
    // the successor's nominal pop is pred_free + 1 and the fast path
    // sustains back-to-back.
    return smem_pred_valid_.next() &&
           logical_cycle_.next() + smem_pop_offset_ >= smem_pred_free_.next() + 1;
}

void WarpScheduler::set_dependencies(Scoreboard* scoreboard,
                                     BranchShadowTracker* branch_tracker,
                                     LdStUnit* ldst) {
    scoreboard_ = scoreboard;
    branch_tracker_ = branch_tracker;
    ldst_ = ldst;
    // Capture the LDST addr-gen iteration latency (runtime-configured value;
    // see warp_scheduler.h). Defined here rather than inline in the header so
    // LdStUnit stays an incomplete type at the header.
    ldst_iteration_latency_ = ldst_ ? ldst_->current_addr_gen_latency() : 0;
}

bool WarpScheduler::is_scoreboard_clear(WarpId warp, const DecodedInstruction& d) const {
    // No scoreboard wired (unit-test default): no register hazards.
    if (scoreboard_ == nullptr) return true;
    // RAW: every source GPRF operand must have no in-flight write.
    if (d.num_src_regs >= 1 && scoreboard_->current_pending(warp, d.rs1)) return false;
    if (d.num_src_regs >= 2 && scoreboard_->current_pending(warp, d.rs2)) return false;
    // No TMEMRD gate here (spec sec 4.3, 7.1, 8): TMEMRD issues like any other
    // ALU-path op, at any outstanding-tensor count. Ordering a TMEMRD against
    // the issuing warp's own not-yet-retired TMMA/TMEMLD/TMEMZ writes is
    // SOFTWARE's obligation via TWAIT (full or wait-group) -- reading a row
    // one of them still targets is UNPREDICTABLE, exactly as engine-written
    // SMEM is before its CPWAIT. observe_tmem_hazard() below is the
    // simulator-side checker for that contract; it is instrumentation, not a
    // gate.
    //
    // WAW: a write to rd must not race an earlier in-flight write to the same
    // register. Execution-unit latencies are asymmetric (ALU 3, MUL 12,
    // SFU 23, DIV and LDST variable), so a later instruction can reach the
    // writeback arbiter before an earlier one — two pending writes to one rd
    // could otherwise retire out of program order. Stalling issue until the
    // prior write commits keeps per-(warp, register) writeback in program
    // order.
    if (d.has_rd && d.rd != 0 && scoreboard_->current_pending(warp, d.rd)) return false;
    return true;
}

uint32_t WarpScheduler::resolved_tmem_row(WarpId warp,
                                          const DecodedInstruction& d) const {
    // Base-relative row resolution, spec sec 2.2 / 7.1: wrap (base + imm12)
    // to 12 bits ONCE.
    return (static_cast<uint32_t>(func_model_.tmem_base(warp)) + d.tmem_row) &
           0xFFFu;
}

void WarpScheduler::observe_tmem_hazard(WarpId warp, const DecodedInstruction& d,
                                        uint32_t pc) {
    const bool is_tmem_write = d.type == InstructionType::TMMA ||
                               d.type == InstructionType::TMEM_LOAD ||
                               d.type == InstructionType::TMEM_ZERO;
    const bool is_tmem_read = d.type == InstructionType::TMEM_READ;
    if (!is_tmem_write && !is_tmem_read) return;

    // Read from the functional model rather than a shadow copy so the checker
    // cannot drift from the base TMEMBASE actually latched; this
    // instruction's func_model_.execute() has already run at this point, and
    // no TMEM op mutates the base, so it is the same value the architectural
    // access used -- and the same value the issue-time parity gate resolved.
    const uint32_t effective_row = resolved_tmem_row(warp, d);

    if (is_tmem_write) {
        if (tmem_hazard_ != nullptr) {
            tmem_hazard_->record_write(warp, d.type, effective_row);
        }
        return;
    }

    // TMEMRD. The committed outstanding-tensor counter is this warp's count as
    // the issue gate saw it (at most one instruction issues per cycle, so
    // nothing this cycle has changed it). Nonzero means the kernel read TMEM
    // without a preceding full drain -- legal under the relaxed contract, but
    // only if the wait-group threshold provably retired the target rows, so
    // the count is worth watching on its own.
    if (scoreboard_ != nullptr &&
        scoreboard_->current_outstanding_tensor(warp) != 0) {
        stats_.tmemrd_issued_nonzero_count++;
    }
    if (tmem_hazard_ == nullptr ||
        !tmem_hazard_->current_row_pending(warp, effective_row)) {
        return;
    }
    stats_.tmemrd_hazard_violations++;
    if (!tmemrd_hazard_fatal_) return;
    // Fatal mode: a plain std::runtime_error, the codebase's existing
    // "programming error, abandon the run" mechanism (cpp_coding_standard.md
    // § Error Handling). Deliberately NOT an architectural panic cause -- the
    // checker has no RTL analog, so it must not invent an ISA fault.
    std::ostringstream msg;
    msg << "TMEMRD same-warp hazard: warp " << warp << " pc=0x" << std::hex
        << pc << std::dec << " read TMEM row " << effective_row
        << " while one of its own enqueued TMMA/TMEMLD/TMEMZ ops still had "
           "that row pending -- the value is UNPREDICTABLE on hardware (spec "
           "sec 4.3, 7.1). Restructure the kernel's TWAIT wait-group "
           "discipline.";
    throw std::runtime_error(msg.str());
}

uint32_t WarpScheduler::issue_to_writeback_offset(ExecUnit unit) const {
    return compute_issue_to_writeback_offset(unit, multiply_pipeline_stages_,
                                             num_multiply_lanes_, num_sfu_lanes_);
}

size_t WarpScheduler::bitmap_slot(uint32_t offset) const {
    // evaluate() mutates bitmap_head_ in-place at the top (advance by 1),
    // then calls bitmap_slot() to address the wrap; the post-advance value
    // is what every in-evaluate caller needs, so read the staged slot.
    // Cross-stage callers do not exist (this helper is private). Also
    // called by the test_reserve_writeback_slot hook, where the pre-evaluate
    // bitmap_head_ is still 0 in both slots — same answer either way.
    return (bitmap_head_.next() + offset) % writeback_bitmap_.next().size();
}

void WarpScheduler::evaluate() {
    // Freeze guard. Sample the arbiter's REGISTERED writeback stall ONCE here,
    // at the top of the cycle: the arbiter raised the equation last cycle (a
    // load took the GPRF writeback port while a due fixed/divide writeback had
    // to hold, §4.7 — the only writeback-stall source) and registered it, so
    // THIS is the cycle the whole domain holds. commit() re-reads this same
    // sample rather than the arbiter, so neither phase depends on the arbiter's
    // position in either sweep.
    //
    // On a frozen cycle the scheduler early-returns: it issues nothing,
    // advances no issue bookkeeping (bitmap_head_, the writeback reservation,
    // unit_busy_, the LDST/tensor in-flight counters), and its commit() is
    // gated — so the writeback schedule freezes in lockstep with the pipeline
    // it models. No instruction is lost: the already-issued instruction is
    // held in current_output_ by the gated commit() (this is exactly why the
    // freeze is GLOBAL — a lane-local hold that let the scheduler keep running
    // would drop the op sitting in current_output_ that the frozen operand
    // collector cannot consume). The body below never runs on a frozen cycle,
    // so the scheduler's Stats increments stay safely in evaluate().
    frozen_this_cycle_.drive((wb_arbiter_ != nullptr) &&
                             wb_arbiter_->current_writeback_stalled());
    if (frozen_this_cycle_.value()) {
        return;
    }

    // Logical (non-frozen) cycle count for the SHLD reserved-writeback
    // deadline stamp. Staged here -- past the stall early-return above -- and
    // latched by the stall-gated commit(), so it advances exactly once per
    // non-frozen cycle -- the one clock authority for every reserved-SHLD
    // deadline (the SharedMemoryUnit reads it via current_logical_cycle()).
    // A panic-inhibited cycle still counts; the panic cascade resets this
    // counter (the SharedMemoryUnit holds nothing against it, so an in-flight
    // reserved load is unaffected), and no reservation can follow a panic
    // (issue is inhibited through the halt).
    logical_cycle_.next_mut()++;

    // Panic issue-inhibit (defect D2, contract §3). COMBINATIONAL-backward Wire
    // driven by TimingModel::tick() at top-of-tick on the cycle it observes a
    // pending fault (EBREAK or divergence) and fires the panic trigger. The
    // back-to-front sweep runs the top-of-tick drive before this evaluate(), so
    // the value is fresh. When asserted the scheduler issues nothing — no
    // func_model_.execute() call, no architectural mutation — closing the
    // boundary-cycle commit window. The pending_panic_flush_ cascade resets the
    // scheduler at this tick's commit, so an early return (like the writeback
    // stall above) is sufficient and leaves no stale issue state.
    if (panic_issue_inhibit_ != nullptr && panic_issue_inhibit_->value()) {
        return;
    }

    output_.set_next(std::nullopt);
    diagnostics_.next_mut().fill(SchedulerIssueOutcome::INACTIVE);

    // ---- Top-of-evaluate issue-scoreboard bookkeeping ----------------------
    // The scheduler predicts unit availability from issue history rather
    // than polling its consumers. This bookkeeping runs once per cycle,
    // before the issue gate reads any of it, so a value set on issue at
    // cycle N is checked one lower at N+1 (the decrement-then-check ordering
    // that makes the countdowns exact). seed_all() at the top of the tick
    // has copied current_* -> next_*, so the in-place mutations below apply
    // to a freshly-seeded staged value.
    auto& bitmap_next = writeback_bitmap_.next_mut();
    bitmap_next[bitmap_head_.next()] = std::nullopt;  // reserved cycle elapsed
    bitmap_head_.next_mut() = (bitmap_head_.next() + 1) % bitmap_next.size();
    for (auto& b : unit_busy_.next_mut()) {
        if (b > 0) --b;  // SFU occupancy, LDST addr-gen, DIVIDE travel window
    }

    // ---- Barrier release (broadcast) --------------------------------------
    // Count resident and arrived warps from COMMITTED state: a warp is resident
    // iff active_.current(), arrived iff barrier_arrived_.current()[w]. When
    // every resident warp has arrived, clear all arrived bits in next_ so this
    // cycle's scan re-admits them (the skip gate below reads .next()). seed_all()
    // already copied current_ -> next_, so the fill(false) lands on the staged
    // slot and commit_all() latches the release at end of cycle. Reading
    // current() (not next()) keeps the release a clean registered broadcast and
    // makes loop re-arming race-free: a just-released warp cannot be miscounted
    // into the wave it left, because the count that triggers the NEXT release
    // reads committed state on a later cycle. A warp that retires (ECALL ->
    // active_ false) drops out of active_count, so a barrier with a since-exited
    // warp still releases; a resident warp that never arrives parks the others
    // forever (a program-correctness contract, matching real __syncthreads).
    uint32_t active_count = 0;
    uint32_t arrived_count = 0;
    for (uint32_t w = 0; w < num_warps_; ++w) {
        if (warps_[w].active_.current()) ++active_count;
        if (barrier_arrived_.current()[w]) ++arrived_count;
    }
    if (active_count > 0 && arrived_count == active_count) {
        // Spec sec 4.9 / 5.7: the release is ANDed with the scratchpad's
        // committed store-path quiescence, so a barrier cannot release while
        // an arrived warp's SHSTs are still queued, draining, or landing on
        // the banks -- the visibility guarantee a post-barrier reader relies
        // on. Read live from the unit's committed state; a store still
        // upstream of the unit (in the addr-gen walk) is ordered behind the
        // barrier's readers by the in-order shared path itself. Null unit
        // (unit tests) => release on arrival alone.
        if (smem_unit_ == nullptr || smem_unit_->current_store_path_quiescent()) {
            barrier_arrived_.next_mut().fill(false);
            stats_.barrier_releases++;
        } else {
            stats_.barrier_smem_drain_hold_cycles++;
        }
    }

    bool issued = false;
    bool any_buffer_empty = false;
    bool any_active = false;
    uint32_t selected_warp = 0;
    BufferEntry selected_entry{};
    bool has_selected_entry = false;

    for (uint32_t i = 0; i < num_warps_; ++i) {
        uint32_t w = (rr_pointer_.next() + i) % num_warps_;

        // active_ is Reg<bool>; read committed state. The scheduler runs
        // after the ECALL-retirement path (which uses the
        // deactivation_request_ Wire for fetch's same-cycle mask) — by the
        // time the next tick's scheduler.evaluate() runs, active_.current()
        // has already been flipped by commit().
        if (!warps_[w].active_.current()) {
            diagnostics_.next_mut()[w] = SchedulerIssueOutcome::INACTIVE;
            continue;
        }
        any_active = true;

        // Parked-at-barrier gate. A warp that issued its BARRIER is held out of
        // issue until the release broadcast (computed above) clears its bit.
        // Read .next() — after seed + the top-of-evaluate release clear, .next()
        // is the live value. Placed before the buffer / branch-shadow /
        // scoreboard / unit gates so a parked warp never touches them or their
        // stall counters.
        if (barrier_arrived_.next()[w]) {
            stats_.warp_stall_barrier[w]++;
            diagnostics_.next_mut()[w] = SchedulerIssueOutcome::AT_BARRIER;
            continue;
        }

        // Parked-at-GRID-barrier gate (spec sec 4.9.1). The exact shape of the
        // barrier gate above, and placed beside it for the same reason: a
        // parked warp must never touch the downstream gates or their stall
        // counters. The one difference is upstream — no release is computed at
        // the top of this evaluate(), because the grid release is granted from
        // outside the SM by release_gbarrier() between ticks. All warps parked
        // therefore means no new work issues, and the pipeline drains on its
        // own while the machine waits for the slowest SM.
        if (gbar_arrived_.next()[w]) {
            stats_.warp_stall_gbarrier[w]++;
            diagnostics_.next_mut()[w] = SchedulerIssueOutcome::AT_GBARRIER;
            continue;
        }

        if (warps_[w].instr_buffer.is_empty()) {
            stats_.warp_stall_buffer_empty[w]++;
            diagnostics_.next_mut()[w] = SchedulerIssueOutcome::BUFFER_EMPTY;
            any_buffer_empty = true;
            continue;
        }

        // Read tracker.current_in_flight(w) which exposes committed state.
        // The note_branch_issued write below goes into next_; commit() flips
        // at end of cycle. No tracker wired (unit-test default): no branch
        // shadow ever in flight.
        if (branch_tracker_ != nullptr && branch_tracker_->current_in_flight(w)) {
            stats_.warp_stall_branch_shadow[w]++;
            diagnostics_.next_mut()[w] = SchedulerIssueOutcome::BRANCH_SHADOW;
            continue;
        }

        const auto& entry = warps_[w].instr_buffer.front();
        const DecodedInstruction& decoded = entry.decoded;

        if (!is_scoreboard_clear(w, decoded)) {
            stats_.warp_stall_scoreboard[w]++;
            diagnostics_.next_mut()[w] = SchedulerIssueOutcome::SCOREBOARD;
            continue;
        }

        // TWAIT gate (spec sec 2.5, 4.3): a per-warp issue-stage gate on the
        // warp's OWN outstanding-tensor counter — the sole hardware ordering
        // mechanism for same-warp TMEM readback since the auto-interlock's
        // deletion. decoded.imm is the UNSIGNED 12-bit wait threshold
        // (wait_group(N), spec sec 2.5): the warp is held while its own
        // outstanding-tensor counter is strictly greater than the threshold,
        // and issues once the counter is <= threshold. imm == 0 is the
        // full-drain case (the original TWAIT behavior, bit-for-bit). The
        // counter is a uint8_t so it promotes cleanly against the threshold.
        // Placed before the combined issue gate below (TWAIT's target_unit is
        // SYSTEM, which the gate never blocks) so a TWAIT-blocked warp is
        // diagnosed distinctly rather than falling through to
        // READY_NOT_SELECTED.
        if (decoded.type == InstructionType::TWAIT) {
            const uint32_t threshold = static_cast<uint32_t>(decoded.imm);
            if (scoreboard_ != nullptr &&
                scoreboard_->current_outstanding_tensor(w) > threshold) {
                stats_.twait_stall_cycles++;
                diagnostics_.next_mut()[w] = SchedulerIssueOutcome::AT_TWAIT;
                continue;
            }
        }

        // CPWAIT gate (spec sec 2.7.3, 4.3): the exact twin of the TWAIT gate
        // above against the warp's OWN outstanding-COPY counter (spec sec 8).
        // decoded.imm is the UNSIGNED 12-bit wait threshold (wait_group(N)):
        // the warp is held while the counter is strictly greater than the
        // threshold and issues once it is <=; imm == 0 is the full drain,
        // meaning "every descriptor this warp enqueued has landed in the
        // scratchpad". Like the tensor counter it gates nothing else: both
        // reader sides are software's discipline -- engine-written scratchpad
        // data is read by ordinary SHLD/TMMA after a CPWAIT (spec sec 5.7),
        // TMEM rows by an ungated TMEMRD after a TWAIT (spec sec 4.3, 7.1).
        if (decoded.type == InstructionType::COPY_WAIT) {
            const uint32_t threshold = static_cast<uint32_t>(decoded.imm);
            if (scoreboard_ != nullptr &&
                scoreboard_->current_outstanding_copy(w) > threshold) {
                stats_.cpwait_stall_cycles++;
                diagnostics_.next_mut()[w] = SchedulerIssueOutcome::AT_CPWAIT;
                continue;
            }
        }

        // Combined issue gate ------------------------------------------------
        const ExecUnit target = decoded.target_unit;
        const bool writes_back = decoded.has_rd && decoded.rd != 0;
        // offset is read by both the bitmap conflict check and the reservation
        // at issue. Harmless for LDST / SYSTEM / TENSOR (offset 0, never
        // reserve a GPRF slot). TMMA/TMEMLD/TMEMZ run on the TENSOR
        // orchestrator, which is entirely off-arbiter and reserves no bitmap
        // slot — the tensor-FIFO occupancy gate below (and the
        // outstanding-tensor counter's own ordering guarantee, spec sec 8)
        // handles their backpressure/ordering instead.
        const uint32_t offset = issue_to_writeback_offset(target);

        if (target == ExecUnit::LDST) {
            // (1) Addr-gen structural hazard. LdStUnit's address-generation
            // stage holds one op at a time and accept() unconditionally
            // overwrites it, so consecutive LDST issues must be spaced by the
            // addr-gen latency or the second clobbers an in-flight op. The
            // unit_busy_[LDST] countdown enforces that spacing.
            if (unit_busy_.next()[exec_unit_index(ExecUnit::LDST)] > 0) {
                stats_.warp_stall_unit_busy[w]++;
                stats_.scheduler_unit_busy_stall_cycles[
                    exec_unit_index(ExecUnit::LDST)]++;
                diagnostics_.next_mut()[w] = SchedulerIssueOutcome::UNIT_BUSY_LDST;
                continue;
            }
            // (1b) Per-warp LSU-outstanding gate (spec sec 4.3). A warp may
            // not issue a GLOBAL memory op while it already has
            // gather_entries entries outstanding in the LSU: the gather file
            // gives it exactly that many buffers (sec 5.2.1), so the
            // (gather_entries+1)-th op has nowhere to land. Held HERE, the
            // successor waits in its own instruction buffer and blocks only
            // its own warp; held at the coalescer's FIFO head instead, it
            // would wedge every other warp's entries queued behind it.
            //
            // This is event-driven scheduler-side accounting of the same shape
            // as the FIFO-occupancy gate below: the counter is incremented at
            // issue and decremented by two REGISTERED completion events -- a
            // load's gather writeback or x0 drop (sec 5.2.1), and the
            // coalescing unit's entry-retire event (sec 5.2), which is the
            // only completion a store or a fully inactive load has. Because
            // both clears are registered, a warp becomes re-eligible the cycle
            // AFTER its op completes.
            const bool issue_is_global =
                decoded.type != InstructionType::SHARED_LOAD &&
                decoded.type != InstructionType::SHARED_STORE;
            if (issue_is_global && gather_entries_ > 0 &&
                scoreboard_ != nullptr &&
                scoreboard_->current_outstanding_lsu(w) >= gather_entries_) {
                stats_.warp_stall_unit_busy[w]++;
                stats_.scheduler_lsu_outstanding_stall_cycles++;
                diagnostics_.next_mut()[w] = SchedulerIssueOutcome::LSU_OUTSTANDING;
                continue;
            }
            // (2) PER-PATH occupancy accounting (spec sec 4.3). The global
            // address-generation path and the shared-memory path each carry
            // their own in-transit term, so traffic on one path never
            // refuses an issue to the other:
            //
            //   global: population = the addr-gen FIFO's committed depth +
            //           (ldst_issued_total_ - the FIFO's committed GLOBAL
            //           push total); the difference is the count issued to
            //           the global path but not yet pushed.
            //   shared: population = smem_issued_total_ - the shared-memory
            //           unit's committed COMPLETION total. The unit publishes
            //           completions, not pushes, so this one term spans the
            //           whole path -- FIFO entries and the op the unit is
            //           serving alike -- and no committed depth is added.
            //
            // Each population is compared against its own FIFO's capacity.
            // ldst_ may be null in unit tests => no cap, gate skipped; a null
            // smem_unit_ reads as zero completions.
            //
            // The shared and global instructions both enter this branch via
            // target_unit == LDST, and the unit_busy_[LDST] addr-gen-spacing
            // countdown (gate 1 above) is SHARED between them -- the AGU's
            // single pending_entry_ holds one op of either type, so spacing
            // is correctly enforced.
            const bool issue_is_shared =
                decoded.type == InstructionType::SHARED_LOAD ||
                decoded.type == InstructionType::SHARED_STORE;
            // Read .next() on the issued totals — an intra-stage staged
            // self-read of the same-tick value. After seed_all() at
            // top-of-tick .next() equals .current() (committed). If an
            // earlier iteration of this same evaluate() already issued to
            // the path, .next() returns the staged post-increment value,
            // which is exactly the right semantics: an issue this cycle
            // counts against the cap on the very next candidate's gate check.
            uint32_t population = 0;
            uint32_t fifo_depth = 0;
            if (issue_is_shared) {
                const uint64_t completions =
                    smem_unit_ ? smem_unit_->current_completions_total() : 0;
                population = static_cast<uint32_t>(
                    smem_issued_total_.next() - completions);
                fifo_depth = ldst_ ? ldst_->current_shared_fifo_capacity() : 0;
            } else {
                const uint32_t fifo_size = ldst_ ? ldst_->current_fifo_size() : 0;
                const uint32_t fifo_pushes =
                    ldst_ ? ldst_->current_fifo_total_pushes() : 0;
                population =
                    fifo_size + (ldst_issued_total_.next() - fifo_pushes);
                fifo_depth = ldst_ ? ldst_->current_fifo_capacity() : 0;
            }
            if (fifo_depth != 0 && population + 1 > fifo_depth) {
                stats_.warp_stall_unit_busy[w]++;
                stats_.scheduler_ldst_fifo_full_stall_cycles++;
                diagnostics_.next_mut()[w] = SchedulerIssueOutcome::UNIT_BUSY_LDST;
                continue;
            }
            // (3) SHLD reserved-writeback slot gate (sec 4.7). A fast-path
            // shared load presents exactly at issue + smem_wb_offset_ when
            // undisturbed (sec 4.3), so the scheduler reserves that bitmap
            // slot like a fixed unit and an on-schedule completion never
            // preempts a due fixed writeback (the global writeback-stall
            // source); nothing holds a completion to the slot. A load is
            // reservable when the shared path is empty, OR when everything
            // in flight is reserved loads whose schedule frees the unit
            // before this load's pop arrives (the pipelined case -- see
            // smem_reservable()). If a reservable load's slot is already
            // claimed, DEFER it one cycle rather than issue it unreserved: a
            // deferral costs this warp one issue slot, while an unreserved
            // fast-path load would land on the claimed slot and freeze the
            // whole machine for a cycle. A load issued with the path
            // occupied and unpredictable is NOT deferred -- it issues
            // unreserved and retires through the variable preempting drain.
            if (smem_reservable(decoded, writes_back) &&
                writeback_bitmap_.next()[bitmap_slot(smem_wb_offset_)]) {
                stats_.warp_stall_unit_busy[w]++;
                stats_.smem_wb_reserve_deferral_cycles++;
                diagnostics_.next_mut()[w] = SchedulerIssueOutcome::UNIT_BUSY_LDST;
                continue;
            }
        } else if (target == ExecUnit::DIVIDE) {
            // DIVIDE structural hazard. The divide unit holds a single
            // compute slot AND a single completion slot a second accept()
            // would clobber, and its occupancy is data-dependent (radix-2
            // early-out over sequential lane-groups) and drain-dependent, so
            // the scheduler cannot predict it with a compile-time countdown.
            // Gate on (a) the backward busy wire (current_busy() == FULL
            // occupancy: compute, the completion PUSH stage, and a buffered
            // result awaiting its writeback drain — no completion overlap,
            // spec §4.6), covering the steady-state, OR (b) the
            // kDivideTravelWindow countdown in unit_busy_[DIVIDE], which
            // covers the issue->accept latency during which busy_ is not yet
            // observable.
            const bool divide_busy =
                divide_unit_ != nullptr && divide_unit_->current_busy();
            const bool in_travel_window =
                unit_busy_.next()[exec_unit_index(ExecUnit::DIVIDE)] > 0;
            if (divide_busy || in_travel_window) {
                stats_.warp_stall_unit_busy[w]++;
                stats_.scheduler_unit_busy_stall_cycles[
                    exec_unit_index(ExecUnit::DIVIDE)]++;
                diagnostics_.next_mut()[w] = SchedulerIssueOutcome::UNIT_BUSY_DIVIDE;
                continue;
            }
            // DIVIDE writeback-port hazard. Unlike LDST, the divide reserves
            // a WORST-CASE writeback slot at issue +
            // kIssueToWritebackOffset[DIVIDE] so it never preempts a fixed
            // unit (the early-finished result drains opportunistically from
            // the completion slot, or at the reserved slot at latest).
            // Refuse a divide whose reserved writeback cycle is already
            // claimed (collision prevention only; writes_back is true for a
            // divide with a non-x0 rd).
            if (writes_back && writeback_bitmap_.next()[bitmap_slot(offset)]) {
                stats_.warp_stall_unit_busy[w]++;
                stats_.scheduler_writeback_contention_stall_cycles[
                    exec_unit_index(ExecUnit::DIVIDE)]++;
                diagnostics_.next_mut()[w] = SchedulerIssueOutcome::UNIT_BUSY_DIVIDE;
                continue;
            }
        } else if (target == ExecUnit::TENSOR) {
            // Tensor-FIFO occupancy accounting (spec sec 4.3): a direct clone
            // of the LDST FIFO-occupancy gate above. NO unit-busy poll (no
            // unit_busy_[TENSOR] countdown) and NO writeback-bitmap slot --
            // TMMA/TMEMLD/TMEMZ are entirely off-arbiter (spec sec 4.6.1,
            // 4.7). tensor_unit_ may be null in unit tests => treat the FIFO
            // as never full.
            const uint64_t fifo_pushes =
                tensor_unit_ != nullptr ? tensor_unit_->current_fifo_pushes() : 0;
            const uint32_t fifo_size =
                tensor_unit_ != nullptr ? tensor_unit_->current_fifo_size() : 0;
            const uint32_t fifo_depth =
                tensor_unit_ != nullptr ? tensor_unit_->current_fifo_capacity() : 0;
            // Read .next() -- intra-stage staged self-read, same shape as
            // ldst_issued_total_ above.
            const uint64_t in_flight = tensor_issued_total_.next() - fifo_pushes;
            if (fifo_depth != 0 &&
                fifo_size + static_cast<uint32_t>(in_flight) + 1 > fifo_depth) {
                stats_.warp_stall_unit_busy[w]++;
                stats_.tensor_fifo_full_stall_cycles++;
                diagnostics_.next_mut()[w] = SchedulerIssueOutcome::UNIT_BUSY_TENSOR;
                continue;
            }
            // Shared-store RAW gate (spec sec 5.7, sec 4.3): a TMMA/TMEMLD --
            // the two ops whose operand fetch reads the scratchpad; TMEMZ
            // reads nothing -- issues only once every shared op this stage
            // put on the scratchpad path has completed at the unit AND the
            // unit's store path is quiescent. Both terms are load-bearing:
            // the in-transit count (smem_issued_total_ against the unit's
            // completion total, the same pair the SHLD reservation gate
            // reads) covers a store that has issued but not yet reached the
            // unit, which the quiescence pin cannot see; the pin covers a
            // store the unit has already counted complete whose bank write
            // is still landing. SM-global by construction (every warp's
            // shared traffic), conservative in the safe direction. Null unit
            // (unit tests) => the path reads empty and quiescent.
            const bool reads_scratchpad =
                decoded.type == InstructionType::TMMA ||
                decoded.type == InstructionType::TMEM_LOAD;
            if (reads_scratchpad && smem_unit_ != nullptr) {
                const bool path_empty =
                    smem_issued_total_.next() ==
                    smem_unit_->current_completions_total();
                if (!path_empty || !smem_unit_->current_store_path_quiescent()) {
                    stats_.warp_stall_unit_busy[w]++;
                    stats_.smem_store_drain_stall_cycles++;
                    diagnostics_.next_mut()[w] =
                        SchedulerIssueOutcome::SMEM_STORE_DRAIN;
                    continue;
                }
            }
        } else if (target == ExecUnit::COPY) {
            // Copy-FIFO occupancy accounting (spec sec 4.3,
            // WAIT_COPY_FIFO_FULL): a direct clone of the tensor gate above.
            // NO unit-busy poll and NO writeback-bitmap slot -- CPASYNC is
            // entirely off-arbiter (spec sec 4.6.2, 4.7). copy_engine_ may be
            // null in unit tests => treat the FIFO as never full.
            const uint64_t fifo_pushes =
                copy_engine_ != nullptr ? copy_engine_->current_fifo_pushes() : 0;
            const uint32_t fifo_size =
                copy_engine_ != nullptr ? copy_engine_->current_fifo_size() : 0;
            const uint32_t fifo_depth =
                copy_engine_ != nullptr ? copy_engine_->current_fifo_capacity() : 0;
            // Read .next() -- intra-stage staged self-read, same shape as
            // tensor_issued_total_ above.
            const uint64_t in_flight = copy_issued_total_.next() - fifo_pushes;
            if (fifo_depth != 0 &&
                fifo_size + static_cast<uint32_t>(in_flight) + 1 > fifo_depth) {
                stats_.warp_stall_unit_busy[w]++;
                stats_.copy_fifo_full_stall_cycles++;
                diagnostics_.next_mut()[w] = SchedulerIssueOutcome::UNIT_BUSY_COPY;
                continue;
            }
        } else if (target != ExecUnit::NONE) {
            // Structural hazard: never armed for the fully-pipelined ALU;
            // armed with the runtime drain spacing
            // multiply_iteration_latency_ for MULTIPLY (its
            // num_multiply_lanes-wide front end drains a warp over
            // ceil(WARP_SIZE/lanes) cycles, LDST-addr-gen style) and with the
            // runtime occupancy sfu_iteration_latency_ for the iterative SFU.
            // ExecUnit::NONE (an INVALID-decoded
            // instruction, spec §4.8.3) has no entry in the kExecUnitCount-
            // sized tables and reserves no structural/writeback slot, so it is
            // excluded from this branch and falls through to selection, where
            // the dispatch block retires it scheduler-side (no opcoll, no
            // execution unit).
            if (unit_busy_.next()[exec_unit_index(target)] > 0) {
                stats_.warp_stall_unit_busy[w]++;
                stats_.scheduler_unit_busy_stall_cycles[exec_unit_index(target)]++;
                diagnostics_.next_mut()[w] = unit_busy_outcome(target);
                continue;
            }
            // The combinational-backward writeback stall holds a
            // load-preempted fixed-latency result (the stalled unit's gated
            // commit() freezes it), so the scheduler does not need to poll
            // each unit's committed result buffer before issuing.
            // Writeback-port hazard: only instructions that write back reserve
            // a slot, so only they can collide.
            if (writes_back && writeback_bitmap_.next()[bitmap_slot(offset)]) {
                stats_.warp_stall_unit_busy[w]++;
                stats_.scheduler_writeback_contention_stall_cycles[
                    exec_unit_index(target)]++;
                diagnostics_.next_mut()[w] = unit_busy_outcome(target);
                continue;
            }
        }

        // TMEMRD parity issue gate (spec sec 4.3, 7.1) ----------------------
        // TMEM is banked into two ROW-PARITY slices, and the TMMA accumulate is
        // a read-modify-write: the orchestrator's drain owns one parity's read
        // port on every cycle of a tile's accumulate window. A TMEMRD reads
        // TMEM in its EXECUTE stage, two REGISTERED edges after issue (issue ->
        // operand collect -> ALU execute), so the collision is resolved HERE,
        // at issue, against the drain read that will be active 2 cycles from
        // now -- the schedule is deterministic tens of cycles ahead, so no
        // downstream stall, ALU hold, or writeback-slot change is needed and
        // TMEMRD keeps its fixed 1-cycle execute latency.
        //
        // Peer of the tensor-FIFO occupancy gate above, but placed AFTER the
        // combined issue gate so the counter below only ever counts a candidate
        // that was OTHERWISE READY: the gate block mutates nothing on its pass
        // path, so skipping here leaves no state behind. Like the TWAIT/CPWAIT
        // holds (and unlike the structural unit-busy arms) it carries its own
        // counter rather than folding into warp_stall_unit_busy -- nothing is
        // BUSY here, a port is claimed for one cycle.
        //
        // Deferral bound: the blocked parity alternates every cycle, so a warp
        // re-evaluated on consecutive cycles clears immediately. It is bounded
        // in general by the ACCUMULATE WINDOW, not by two cycles -- round-robin
        // selection and the parity alternation can share a period (they do at
        // two warps), in which case a candidate is skipped on every one of its
        // turns until the drain ends. That costs the machine ~nothing precisely
        // because a competitor issues in each skipped slot (the machine is
        // issue-bound), and tmemrd_parity_gate_cycles is what measures it.
        // tensor_unit_ may be null in unit tests => never gated.
        if (decoded.type == InstructionType::TMEM_READ &&
            tensor_unit_ != nullptr &&
            tensor_unit_->current_tmemrd_port_conflict(resolved_tmem_row(w, decoded) & 1u,
                                               kTmemrdExecuteLookahead)) {
            stats_.tmemrd_parity_gate_cycles++;
            diagnostics_.next_mut()[w] = SchedulerIssueOutcome::TMEM_PORT_PARITY;
            continue;
        }

        // Every operand gather is a uniform single operand-collector cycle
        // (TMMA reads its weight base through the rd-field mux on the existing
        // two-source gather path, spec sec 4.4 -- no third GPRF port), so the
        // scheduler issues at most one op per cycle through the single-slot
        // opcoll without any cooldown gate.

        diagnostics_.next_mut()[w] = SchedulerIssueOutcome::READY_NOT_SELECTED;

        if (!issued) {
            issued = true;
            selected_warp = w;
            selected_entry = entry;
            has_selected_entry = true;
        }
    }

    if (!issued) {
        stats_.scheduler_idle_cycles++;
        if (any_buffer_empty)
            stats_.scheduler_frontend_stall_cycles++;
        else if (any_active)
            stats_.scheduler_stall_backend_cycles++;
    } else if (has_selected_entry &&
               selected_entry.decoded.type == InstructionType::BARRIER) {
        // ---- Barrier arrival -----------------------------------------------
        // The BARRIER is consumed entirely scheduler-side: it occupies the
        // cycle's single issue slot (so no other warp issues this cycle) but is
        // never dispatched. Advance the architectural PC (a functional no-op),
        // pop the buffer, and park the warp by setting its arrived bit; the
        // release broadcast at the top of a future evaluate() clears it once
        // every resident warp has arrived. No opcoll output is produced
        // (output_ keeps the nullopt set at the top of evaluate), no execution
        // unit is engaged, no writeback slot is reserved, and no scoreboard
        // pending bit is set (BARRIER has no rd and no operands). The rr_pointer
        // advance at the bottom of evaluate() runs for this path too, so
        // round-robin fairness is preserved without an early return.
        func_model_.execute(selected_warp, selected_entry.pc);
        barrier_arrived_.next_mut()[selected_warp] = true;
        issue_consumed(selected_warp, selected_entry.decoded,
                       SchedulerIssueOutcome::AT_BARRIER);
        stats_.barrier_arrivals++;
    } else if (has_selected_entry &&
               selected_entry.decoded.type == InstructionType::GBARRIER) {
        // ---- Grid-barrier arrival ------------------------------------------
        // BARRIER's arrival arm exactly: the instruction occupies the cycle's
        // single issue slot, is never dispatched, advances the architectural PC
        // through a functional no-op, and parks the warp by setting its bit.
        // What differs is the release — nothing in this scheduler clears the
        // bit. The SM becomes READY once every resident warp has arrived and the
        // pipeline has drained, and the machine grants the release to every
        // ready SM together (spec sec 4.9.1).
        func_model_.execute(selected_warp, selected_entry.pc);
        gbar_arrived_.next_mut()[selected_warp] = true;
        issue_consumed(selected_warp, selected_entry.decoded,
                       SchedulerIssueOutcome::AT_GBARRIER);
        stats_.gbarrier_arrivals++;
    } else if (has_selected_entry &&
               selected_entry.decoded.type == InstructionType::TWAIT) {
        // ---- TWAIT (producer-side drain) ------------------------------------
        // Consumed entirely scheduler-side, mirroring BARRIER: it occupies the
        // cycle's single issue slot but is never dispatched to an execution
        // unit and reserves no writeback slot. Unlike BARRIER it does not park
        // the warp going forward -- the scan-time gate above already ensured
        // the warp's outstanding-tensor counter was <= the wait threshold
        // before this warp could be selected, so once selected TWAIT simply
        // completes (a functional no-op, spec sec 2.5) and issue continues
        // normally next cycle.
        func_model_.execute(selected_warp, selected_entry.pc);
        issue_consumed(selected_warp, selected_entry.decoded);
    } else if (has_selected_entry &&
               selected_entry.decoded.type == InstructionType::COPY_WAIT) {
        // ---- CPWAIT (copy-engine wait_group) --------------------------------
        // The exact TWAIT twin (spec sec 2.7.3): issue-consumed, never
        // dispatched to an execution unit, engages no operand collector, and
        // reserves no writeback slot. The scan-time gate above already
        // ensured the warp's outstanding-COPY counter was <= the wait
        // threshold before this warp could be selected, so once selected
        // CPWAIT simply completes (a functional no-op) and issue continues
        // normally next cycle.
        func_model_.execute(selected_warp, selected_entry.pc);
        issue_consumed(selected_warp, selected_entry.decoded);
    } else if (has_selected_entry &&
               selected_entry.decoded.type == InstructionType::TMEMBASE) {
        // ---- TMEMBASE (per-warp TMEM base register write) -------------------
        // Issue-consumed exactly like TWAIT: execute, then the shared
        // issue_consumed() tail (pop, mark ISSUED, count).
        // Consumed entirely scheduler-side, mirroring TWAIT's dispatch: it
        // occupies the cycle's single issue slot but is never dispatched to an
        // execution unit, engages no operand collector, reserves no
        // writeback-bitmap slot, and arms no unit_busy_ countdown. Unlike
        // BARRIER it does NOT park the warp, and unlike TWAIT it has NO
        // scan-time gate (there is nothing to wait on): TMEMBASE is
        // immediate-only and issue-consumed, so func_model_.execute() latches
        // the new base in program order with no hazard (spec sec 2.5) and issue
        // continues normally next cycle. The base write and PC advance both
        // happen inside execute().
        func_model_.execute(selected_warp, selected_entry.pc);
        issue_consumed(selected_warp, selected_entry.decoded);
    } else if (has_selected_entry &&
               selected_entry.decoded.type == InstructionType::INVALID) {
        // ---- INVALID (illegal / unrecognized opcode) ------------------------
        // Consumed entirely scheduler-side, mirroring EBREAK's issue-consumed
        // shape: it occupies the cycle's single issue slot but is never
        // dispatched to an execution unit, engages no operand collector, and
        // reserves no writeback-bitmap slot. This is a fault-REGISTRATION point
        // (spec §4.8.4 point 5, backend parity): running func_model_.execute()
        // here latches the illegal-instruction panic (cause 0x2) exactly as the
        // functional-only backend does — closing the model-divergence gap so
        // both backends halt on an illegal instruction. A committed-path fetch
        // whose PC ran past instruction memory latches cause 0x8 instead (the
        // execute() runaway-PC guard). Selection sits behind the branch-shadow
        // issue gate, so a wrong-path INVALID never reaches this point — it is
        // squashed by the redirect flush with no architectural effect. The
        // top-of-tick FunctionalModel::is_panicked() observation in
        // TimingModel::tick() picks up the latched cause next tick and drives
        // the panic FSM (drain + halt).
        //
        // Committed-path guard (contract §1): an INVALID is only functionally
        // executed — and only latches a fault — while its warp is still live.
        // Fetch-ahead INVALID padding past a terminating ECALL (issued during
        // the ECALL deactivation-latency window, from zeroed instruction
        // memory) is off the committed path: the functional model already
        // marked the warp inactive at the ECALL's issue, so we skip execute()
        // and retire the padding silently. Only an INVALID reached in real
        // program flow on a live warp raises cause 0x2.
        if (func_model_.is_warp_active(selected_warp)) {
            func_model_.execute(selected_warp, selected_entry.pc);
        }
        issue_consumed(selected_warp, selected_entry.decoded);
    } else if (has_selected_entry &&
               selected_entry.decoded.type == InstructionType::EBREAK) {
        // ---- EBREAK (fatal panic) -------------------------------------------
        // Consumed entirely scheduler-side, mirroring BARRIER's issue-consumed
        // shape: it occupies the cycle's single issue slot but is never
        // dispatched to an execution unit, engages no operand collector, and
        // reserves no writeback-bitmap slot (the SM is halting). This is the
        // fault-REGISTRATION point (spec §4.8, contract §1): running
        // func_model_.execute() here latches the whole-SM panic with the
        // r31-lane-0 cause, exactly as a divergence fault (cause 0x3-0x6) does
        // at issue. Because selection happens behind the branch-shadow issue
        // gate, a wrong-path EBREAK can never reach this point — it stays in
        // the instruction buffer until its shadowing branch resolves, and a
        // redirect flush then discards it with no architectural effect. The
        // top-of-tick FunctionalModel::is_panicked() observation in
        // TimingModel::tick() picks up the latched cause next tick and drives
        // the panic FSM (drain + halt).
        func_model_.execute(selected_warp, selected_entry.pc);
        issue_consumed(selected_warp, selected_entry.decoded);
    } else if (has_selected_entry) {
        IssueOutput out;
        out.decoded = selected_entry.decoded;
        out.warp_id = selected_warp;
        out.pc = selected_entry.pc;
        out.trace = func_model_.execute(selected_warp, selected_entry.pc);
        // Mirror the functional model's reconvergence-stack high-water mark
        // (spec sec 2.6) into Stats every issue. The source value is
        // monotonic non-decreasing (updated only inside
        // FunctionalModel::push_div_stack), so a straight copy always
        // reflects the peak seen so far across every warp; a divergence-free
        // binary never pushes, so this stays 0.
        stats_.divergence_stack_peak = func_model_.divergence_stack_peak();
        out.prediction = selected_entry.prediction;

        // A FAULTING CPASYNC IS NEITHER COUNTED NOR DISPATCHED (spec sec
        // 2.7.2, sec 4.8.4). Its execute() above is the fault-registration
        // point for an illegal descriptor (cause 0xB) and for an out-of-bounds
        // global source (0x7), and the spec is explicit that such a CPASYNC
        // moves no byte and increments no counter. Its two issue-side effects
        // -- the hand-off to the engine and the outstanding-copy increment --
        // are therefore suppressed together, which is EBREAK's issue-consumed
        // shape applied to one faulting op rather than to a whole opcode.
        //
        // SUPPRESSING BOTH IS THE POINT, and suppressing only one would be
        // worse than suppressing neither: the counter is decremented by the
        // engine's completion alone, so a descriptor that is counted but never
        // handed over leaves the count permanently non-zero and the panic
        // drain's quiescence check (spec sec 6.5) can never see zero -- the
        // halt then waits out the drain's escape hatch instead of retiring on
        // its own cause. The flush cascade cannot compensate this one: it
        // repairs descriptors caught in the issue->accept travel window, and
        // this descriptor never enters that window.
        //
        // `is_panicked()` here means THIS instruction faulted: issue is
        // inhibited from the tick the panic is observed onward, so no later
        // instruction can reach this point behind an already-latched fault.
        const bool copy_desc_faulted =
            selected_entry.decoded.type == InstructionType::COPY_ASYNC &&
            func_model_.is_panicked();
        if (!copy_desc_faulted) {
            output_.set_next(out);
        }

        // Stage the pop. Staging the pop keeps the buffer's committed state
        // stable across the rest of this cycle's reads. The per-warp
        // `instr_buffer.commit()` driven from TimingModel::tick() applies
        // the pop atomically with any decode-side stage_push at the cycle
        // boundary (pop-then-push, capacity-checked by the underlying
        // RegFifo). Test fixtures that exercise the scheduler in isolation
        // (bypassing tick() and the per-warp commit) drive the buffer's
        // immediate `pop()` test helper directly when they need to observe
        // the post-pop state — production does not.
        warps_[selected_warp].instr_buffer.stage_pop();

        // ---- Issue-side bookkeeping for the selected warp ------------------
        const DecodedInstruction& d = selected_entry.decoded;
        const ExecUnit target = d.target_unit;
        const bool writes_back = d.has_rd && d.rd != 0;
        const uint32_t offset = issue_to_writeback_offset(target);

        if (target == ExecUnit::LDST) {
            // A GLOBAL memory op reserves no writeback-bitmap slot (variable
            // latency: loads retire via the gather buffer). A fast-path SHLD
            // -- shared path empty, slot free, both re-checked here with the
            // same staged reads that passed the scan gate above -- DOES
            // reserve: it claims the bitmap slot at issue + smem_wb_offset_
            // (exactly the undisturbed completion distance) and stamps the
            // deadline (in logical cycles) onto the issued op, which the
            // SharedMemoryUnit uses only to classify where the completion
            // landed against its slot (hits / early / late) -- the unit
            // holds nothing. Advance the issued-totals for the occupancy
            // gates, and arm the addr-gen structural countdown so the next
            // LDST issue cannot clobber this op mid-addr-gen. Staged
            // self-writes — intra-stage producer pattern matching the
            // .next() reads at the gates above.
            const bool is_shared_op =
                d.type == InstructionType::SHARED_LOAD ||
                d.type == InstructionType::SHARED_STORE;
            if (smem_reservable(d, writes_back) &&
                !writeback_bitmap_.next()[bitmap_slot(smem_wb_offset_)]) {
                writeback_bitmap_.next_mut()[bitmap_slot(smem_wb_offset_)] =
                    ExecUnit::LDST;
                // Deadline = this logical cycle + the reserved offset (the
                // fast-path completion distance, sec 4.3). An undisturbed
                // load presents exactly there; one skewed early by a freeze
                // elapsing in the freeze-exempt scratchpad presents before
                // it and preempts like any LDST-typed source.
                out.smem_wb_deadline =
                    logical_cycle_.next() + smem_wb_offset_;
                if (!copy_desc_faulted) {
                    output_.set_next(out);  // re-stage, deadline stamped
                }
                smem_pred_valid_.set_next(true);
                smem_pred_free_.set_next(out.smem_wb_deadline);
                stats_.smem_wb_reserved++;
            } else if (is_shared_op) {
                // An unreserved shared op makes the path's timing
                // unpredictable until it fully drains.
                smem_pred_valid_.set_next(false);
            }
            // Per-path issued totals (spec sec 4.3): a shared op counts on
            // the shared path only, a global op on the global path only.
            // Each total is one path's in-transit term, so crediting an op
            // to both would refuse the other path's issue for an entry it
            // will never hold.
            if (is_shared_op) {
                smem_issued_total_.set_next(smem_issued_total_.next() + 1);
            } else {
                ldst_issued_total_.set_next(ldst_issued_total_.next() + 1);
            }
            // The per-warp LSU-outstanding counter (spec sec 4.3) counts only
            // GLOBAL ops: a shared-memory op takes the scratchpad FIFO and
            // reaches neither the coalescing unit nor the gather file, so it
            // has no completion event to decrement against.
            if (scoreboard_ != nullptr &&
                d.type != InstructionType::SHARED_LOAD &&
                d.type != InstructionType::SHARED_STORE) {
                scoreboard_->increment_outstanding_lsu(selected_warp);
            }
            if (ldst_iteration_latency_ > 0) {
                unit_busy_.next_mut()[exec_unit_index(ExecUnit::LDST)] =
                    ldst_iteration_latency_;
            }
        } else if (target == ExecUnit::DIVIDE) {
            // Arm the short issue->accept->busy-observable travel window in
            // unit_busy_; once it elapses the gate hands off to the
            // divide unit's backward busy wire. The compile-time
            // kUnitIterationLatency[DIVIDE] is 0 and is deliberately NOT used
            // here. Separately, reserve the WORST-CASE writeback slot at
            // issue + kIssueToWritebackOffset[DIVIDE] so the divide never
            // collides with a fixed unit at the port (collision prevention
            // only — the early drain is opportunistic and does NOT release
            // the reserved slot).
            unit_busy_.next_mut()[exec_unit_index(ExecUnit::DIVIDE)] =
                kDivideTravelWindow;
            if (writes_back) {
                writeback_bitmap_.next_mut()[bitmap_slot(offset)] = target;
            }
        } else if (target == ExecUnit::TENSOR) {
            // TENSOR reserves no writeback-bitmap slot (off-arbiter, spec sec
            // 4.6.1/4.7) and arms no unit_busy_ countdown (no compile-time
            // structural hazard -- backpressure is the FIFO-occupancy gate
            // above). Advance the issued-total for that gate.
            tensor_issued_total_.set_next(tensor_issued_total_.next() + 1);
        } else if (target == ExecUnit::COPY) {
            // COPY reserves no writeback-bitmap slot (off-arbiter, spec sec
            // 4.6.2/4.7) and arms no unit_busy_ countdown -- backpressure is
            // the copy-FIFO occupancy gate above. Advance its issued-total,
            // unless the descriptor faulted and so was never handed over: the
            // gate reads this total minus the engine's committed pushes, and
            // a descriptor the engine never receives would otherwise hold a
            // FIFO slot open for the rest of the run.
            if (!copy_desc_faulted) {
                copy_issued_total_.set_next(copy_issued_total_.next() + 1);
            }
        } else if (target != ExecUnit::NONE) {
            // Arm the structural-hazard countdown for iterative units.
            // MULTIPLY's spacing is the runtime drain-group count (its lane
            // front end holds one op while the warp drains through, so a
            // second issue before it frees would clobber the drain — the same
            // single-slot shape as LDST addr-gen); the rest use the
            // compile-time kUnitIterationLatency table.
            // ExecUnit::NONE (INVALID, spec §4.8.3) has no table entry and
            // reserves no slot -- excluded here for the same reason as the
            // issue-gate branch above; it is retired scheduler-side.
            if (target == ExecUnit::MULTIPLY) {
                unit_busy_.next_mut()[exec_unit_index(ExecUnit::MULTIPLY)] =
                    multiply_iteration_latency_;
            } else if (target == ExecUnit::SFU) {
                // Runtime occupancy spacing (compute_sfu_occupancy), the SFU
                // analog of MULTIPLY's drain-group spacing. Its
                // kUnitIterationLatency slot is 0, so this branch is required.
                unit_busy_.next_mut()[exec_unit_index(ExecUnit::SFU)] =
                    sfu_iteration_latency_;
            } else if (kUnitIterationLatency[exec_unit_index(target)] > 0) {
                unit_busy_.next_mut()[exec_unit_index(target)] =
                    kUnitIterationLatency[exec_unit_index(target)];
            }
            // Reserve the GPRF writeback slot for fixed-latency ops that write
            // back to the GPRF.
            if (writes_back) {
                writeback_bitmap_.next_mut()[bitmap_slot(offset)] = target;
            }
        }

        // A FULLY-INACTIVE GLOBAL LOAD SETS NO PENDING BIT (spec sec 8). §8
        // clears a pending bit on exactly one event -- the writeback arbiter's
        // `cmt_*` face -- and a global load with no live lane never reaches
        // that face: it claims no gather buffer and its only completion is the
        // coalescing unit's entry-retire event, which carries no destination
        // register. Setting the bit at issue would leave it set forever and
        // wedge the warp on its next RAW/WAW read of that register. The
        // suppression is scoped to exactly that case: every other unit's
        // writeback path presents at the arbiter regardless of the mask, so
        // its set and its `cmt_*` clear stay paired -- suppressing the set
        // there would let the fully-inactive op's own writeback clear a LATER
        // same-rd writer's pending bit early (a WAW ordering hole). The
        // outstanding-LSU count above is deliberately NOT suppressed: the op
        // really occupies a coalescer entry and entry-retire releases it.
        // Classified by DECODED type, not the trace's is_shared_* flags:
        // those are set inside the functional model's per-lane sweep, so a
        // zero-mask op reports both false regardless of opcode and a fully
        // inactive SHARED load would be misclassified as global here.
        const bool inactive_global_load =
            target == ExecUnit::LDST &&
            d.type != InstructionType::SHARED_LOAD &&
            d.type != InstructionType::SHARED_STORE &&
            out.trace.active_mask == 0;
        if (scoreboard_ != nullptr && writes_back && !inactive_global_load) {
            scoreboard_->set_pending(selected_warp, d.rd);
        }
        // Increment the issuing warp's outstanding-tensor counter for every
        // TMEM-writing op (TMMA/TMEMLD/TMEMZ, spec sec 4.3, 8). The
        // orchestrator's backward completion wire (TensorUnit::commit())
        // decrements it asynchronously when that op's TMEM write commits.
        if (scoreboard_ != nullptr &&
            (d.type == InstructionType::TMMA ||
             d.type == InstructionType::TMEM_LOAD ||
             d.type == InstructionType::TMEM_ZERO)) {
            scoreboard_->increment_outstanding_tensor(selected_warp);
        }
        // Observation-only TMEM hazard bookkeeping, deliberately placed
        // alongside the counter it shadows: the checker's pending-row set and
        // the outstanding-tensor counter must gain and lose an op on exactly
        // the same events, or the checker would report a window the counter
        // does not (see tmem_hazard_tracker.h). Records the row set for a
        // TMMA/TMEMLD/TMEMZ; checks the row for a TMEMRD. Nothing here feeds
        // back into issue, timing, or any Reg.
        observe_tmem_hazard(selected_warp, d, selected_entry.pc);
        // Increment the issuing warp's outstanding-copy counter for every
        // CPASYNC (spec sec 2.7, 4.3, 8). The copy engine's backward
        // completion wire (CopyEngine::commit()) decrements it asynchronously
        // when that descriptor's LAST scratchpad write commits. CPSHAPE (ALU)
        // and CPWAIT (issue-consumed) touch no counter.
        if (scoreboard_ != nullptr && d.type == InstructionType::COPY_ASYNC &&
            !copy_desc_faulted) {
            scoreboard_->increment_outstanding_copy(selected_warp);
        }

        diagnostics_.next_mut()[selected_warp] = SchedulerIssueOutcome::ISSUED;
        stats_.total_instructions_issued++;
        stats_.warp_instructions[selected_warp]++;
        count_issue_mix(d);
        // SETRPC never reaches the ALU's divergence-outcome resolve code
        // (spec sec 2.6: it carries DivergenceOutcome::NONE and arms its
        // reconvergence PC entirely in the functional model at execute), so
        // it is counted here at issue instead -- the only point downstream of
        // decode that can identify it by InstructionType.
        if (d.type == InstructionType::SETRPC) {
            stats_.setrpc_issued++;
        }

        if (branch_tracker_ != nullptr &&
            (d.type == InstructionType::BRANCH ||
             d.type == InstructionType::JAL ||
             d.type == InstructionType::JALR ||
             d.type == InstructionType::JOIN)) {
            // Write into next_; visible to scheduler via current_ after
            // commit() flips at end of cycle. JOIN enters the branch shadow
            // like any branch (spec sec 2.6/4.2): its top-of-stack outcome is
            // unknown at issue, so it may redirect (JOIN_SWITCH) and the warp
            // must stay ineligible until the ALU resolves it. SETRPC is
            // deliberately NOT shadow-setting — it only arms a reconvergence PC
            // and never redirects, so it issues like a plain ALU op.
            branch_tracker_->note_branch_issued(selected_warp);
        }
    }

    // RR pointer always advances
    rr_pointer_.next_mut() = (rr_pointer_.next() + 1) % num_warps_;
}

void WarpScheduler::commit() {
    // Freeze self-gate, reading the sample evaluate() took at the top of this
    // same tick. On a frozen cycle the scheduler holds — current_output_ keeps
    // the already-issued instruction (clearing it would lose the issue) and
    // current_diagnostics_ holds. The scoreboard is committed UNCONDITIONALLY
    // by TimingModel (it must carry the arbiter's clear_pending); the
    // scheduler's set_pending is simply absent because the early-returned
    // evaluate() issued nothing this cycle.
    if (frozen_this_cycle_.value()) {
        return;
    }
    commit_all();
}

void WarpScheduler::reset() {
    // reset_all() T{}-initializes every Reg's current_ and next_ slots —
    // including the writeback_bitmap_ vector, which goes empty. Re-size and
    // re-fill it with the configured length so the in-place mutation in
    // evaluate() addresses a sized buffer.
    //
    // ldst_issued_total_ is enrolled in register_state(...), so reset_all()
    // clears both halves to zero in lockstep with LdStUnit::reset()'s
    // fifo_total_pushes_ — the panic-flush cascade restarts (issued - pushed)
    // at zero.
    reset_all();
    frozen_this_cycle_.reset();
    const size_t bitmap_len =
        compute_writeback_bitmap_len(multiply_pipeline_stages_,
                                     num_multiply_lanes_, num_sfu_lanes_);
    writeback_bitmap_.initialize(std::vector<std::optional<ExecUnit>>(
        bitmap_len, std::nullopt));
}

void WarpScheduler::flush() {
    reset();
}

} // namespace gpu_sim
