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
    // Unreachable: a SYSTEM op arms no countdown and writes no GPRF, and NONE is
    // excluded from the gates that call this.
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
    multiply_iteration_latency_ =
        compute_multiply_drain_groups(num_multiply_lanes_);
    sfu_iteration_latency_ = compute_sfu_occupancy(num_sfu_lanes_);
    // initialize() sizes both slots, so seed and commit copy equal-length vectors.
    const size_t bitmap_len =
        compute_writeback_bitmap_len(multiply_pipeline_stages_,
                                     num_multiply_lanes_, num_sfu_lanes_);
    writeback_bitmap_.initialize(std::vector<std::optional<ExecUnit>>(
        bitmap_len, std::nullopt));
    register_state(&rr_pointer_, &unit_busy_, &writeback_bitmap_,
                   &bitmap_head_, &output_, &act_, &verdict_,
                   &diagnostics_, &ldst_issued_total_, &tensor_issued_total_,
                   &copy_issued_total_, &smem_issued_total_, &logical_cycle_,
                   &smem_pred_free_, &smem_pred_valid_, &barrier_arrived_,
                   &gbar_arrived_, &sq_q_, &prod_prev_);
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
    // reset() writes T{} (all-false) into both slots.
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
    // Path empty, judged against the completion total one cycle behind (prod_prev_).
    if (smem_issued_total_.next() == prod_prev_.current().smem_completions) {
        return true;
    }
    // Pipelined case: every in-flight op is a reserved load (smem_pred_valid_)
    // and the last one releases the unit at pred_free, so this load's nominal
    // pop at pred_free + 1 or later finds it free. There is no hold margin: a
    // pop that slips lands late and preempts.
    return smem_pred_valid_.next() &&
           logical_cycle_.next() + smem_pop_offset_ >= smem_pred_free_.next() + 1;
}

void WarpScheduler::set_dependencies(Scoreboard* scoreboard,
                                     BranchShadowTracker* branch_tracker,
                                     LdStUnit* ldst) {
    scoreboard_ = scoreboard;
    branch_tracker_ = branch_tracker;
    ldst_ = ldst;
    // Out of line so LdStUnit stays an incomplete type in the header.
    ldst_iteration_latency_ = ldst_ ? ldst_->current_addr_gen_latency() : 0;
}

bool WarpScheduler::is_scoreboard_clear(WarpId warp, const DecodedInstruction& d,
                                        uint32_t extra_pending_rd) const {
    if (scoreboard_ == nullptr) return true;
    // The committed pending plane (spec sec 8) plus the register this cycle's
    // pick armed for the same warp (the intra-face fold).
    const auto pending = [&](RegIndex reg) {
        return scoreboard_->current_pending(warp, reg) ||
               (extra_pending_rd != 0 && reg == extra_pending_rd);
    };
    // RAW: every source GPRF operand must have no in-flight write.
    if (d.num_src_regs >= 1 && pending(d.rs1)) return false;
    if (d.num_src_regs >= 2 && pending(d.rs2)) return false;
    // TMEMRD has no counter gate (spec sec 4.3, 8): software orders it with
    // TWAIT, and observe_tmem_hazard() checks that contract.
    //
    // WAW: writeback offsets differ by unit (compute_issue_to_writeback_offset;
    // DIV and LDST are variable), so two pending writes to one rd could retire
    // out of program order (spec sec 8).
    if (d.has_rd && d.rd != 0 && pending(d.rd)) return false;
    return true;
}

uint32_t WarpScheduler::resolved_tmem_row(WarpId warp,
                                          const DecodedInstruction& d) const {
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

    // execute() has already run, and no TMEM op mutates the base, so this is
    // the row the architectural access and the parity gate used.
    const uint32_t effective_row = resolved_tmem_row(warp, d);

    if (is_tmem_write) {
        if (tmem_hazard_ != nullptr) {
            tmem_hazard_->record_write(warp, d.type, effective_row);
        }
        return;
    }

    // TMEMRD. A nonzero committed outstanding-tensor count means the read
    // issued without a full drain: legal only if a wait-group TWAIT retired
    // the target rows (spec sec 4.3).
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
    // A std::runtime_error (cpp_coding_standard.md § Error Handling), not a
    // panic cause: the checker has no RTL analog and must not invent an ISA fault.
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
    // Slot k names the cycle k after this one, from the staged (post-advance)
    // head. ELIG tests a candidate at its sec 4.7 offset; the pick, one cycle
    // later, reserves the same absolute cycle at offset - 1.
    return (bitmap_head_.next() + offset) % writeback_bitmap_.next().size();
}

void WarpScheduler::evaluate() {
    // The barrier release's quiescence sample and the producer totals are taken
    // ahead of the freeze guard: the scratchpad and the LDST walk advance through a
    // freeze (spec sec 4.7), and the samples must follow them.
    sq_q_.set_next(smem_unit_ == nullptr ||
                   smem_unit_->current_store_path_quiescent());
    {
        ProducerTotals totals;
        totals.ldst_pushes = ldst_ ? ldst_->current_fifo_total_pushes() : 0;
        totals.smem_completions =
            smem_unit_ ? smem_unit_->current_completions_total() : 0;
        totals.tensor_pushes =
            tensor_unit_ ? tensor_unit_->current_fifo_pushes() : 0;
        totals.copy_pushes =
            copy_engine_ ? copy_engine_->current_fifo_pushes() : 0;
        prod_prev_.set_next(totals);
    }

    // Freeze guard (spec sec 4.7): the arbiter registered the stall last cycle,
    // so this is the cycle the whole domain holds. Sampled once so commit()
    // reads the same value whatever the arbiter's sweep position. Every rank
    // holds, so the issue face and the SELECT->ACT record are kept, not lost.
    frozen_this_cycle_.drive((wb_arbiter_ != nullptr) &&
                             wb_arbiter_->current_writeback_stalled());
    if (frozen_this_cycle_.value()) {
        return;
    }

    // Counts panic-inhibited cycles too; the panic flush resets it, and the
    // SharedMemoryUnit holds nothing against it.
    logical_cycle_.next_mut()++;

    // Panic issue-inhibit (spec sec 4.8.1 step 2): no rank runs and nothing
    // executes. The flush cascade resets the scheduler at this tick's commit,
    // so returning early leaves no stale issue state.
    if (panic_issue_inhibit_ != nullptr && panic_issue_inhibit_->value()) {
        return;
    }

    // ---- ACT rank ----------------------------------------------------------
    act_rank();

    diagnostics_.next_mut().fill(SchedulerIssueOutcome::INACTIVE);

    // ---- Top-of-evaluate issue-scoreboard bookkeeping ----------------------
    // Runs before SELECT and ELIG read any of it: decrement, then check.
    auto& bitmap_next = writeback_bitmap_.next_mut();
    bitmap_next[bitmap_head_.next()] = std::nullopt;  // reserved cycle elapsed
    bitmap_head_.next_mut() = (bitmap_head_.next() + 1) % bitmap_next.size();
    for (auto& b : unit_busy_.next_mut()) {
        if (b > 0) --b;
    }

    // ---- SELECT rank, then ELIG rank -----------------------------------------
    // ELIG judges against state that already carries SELECT's pick; the
    // pick's warp-local facts ride in `picked`.
    const PickEffects picked = select_rank();
    elig_rank(picked);

    // +1 per non-frozen cycle whether or not anything issued (spec sec 4.3).
    rr_pointer_.next_mut() = (rr_pointer_.next() + 1) % MAX_WARPS;
}

void WarpScheduler::act_rank() {
    // Every consequence of the pick was staged at SELECT; ACT only publishes.
    output_.set_next(act_.current());
    act_.set_next(std::nullopt);
}

WarpScheduler::PickEffects WarpScheduler::select_rank() {
    PickEffects picked;

    // ---- Barrier release (broadcast, spec sec 4.9) -------------------------
    // Counted from committed state, so a just-released warp cannot be counted
    // into the wave it left; the clear lands in the staged slot, so this
    // cycle's scan re-admits the warps. A retired warp drops out of the count.
    uint32_t active_count = 0;
    uint32_t arrived_count = 0;
    for (uint32_t w = 0; w < num_warps_; ++w) {
        if (warps_[w].active_.current()) ++active_count;
        if (barrier_arrived_.current()[w]) ++arrived_count;
    }
    if (active_count > 0 && arrived_count == active_count) {
        // ANDed with last cycle's store-path quiescence (spec sec 4.9, 5.7). A
        // store the sample misses entered the in-order shared FIFO this cycle,
        // ahead of every released warp's later load, so the stale sample errs
        // only toward holding.
        if (sq_q_.current()) {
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
    bool selected_reserves_shld = false;

    const auto& verdicts = verdict_.current();

    // The loose round-robin scan (spec sec 4.3): residency, both barrier
    // planes, the head face, the branch shadow, the registered verdict, the
    // TMEMRD row parity. The first warp to pass every gate wins.
    for (uint32_t i = 0; i < MAX_WARPS; ++i) {
        const uint32_t w = (rr_pointer_.next() + i) % MAX_WARPS;
        if (w >= num_warps_) continue;  // unlaunched physical warp

        // Residency is live: a warp retires (sec 6.5) without this stage
        // acting, and its fetch-ahead padding must not be selected after.
        if (!warps_[w].active_.current()) {
            diagnostics_.next_mut()[w] = SchedulerIssueOutcome::INACTIVE;
            continue;
        }
        any_active = true;

        // Parked at the barrier: read staged, so the release above re-admits it
        // this cycle. Ahead of the later gates so a parked warp credits none
        // of their stall counters.
        if (barrier_arrived_.next()[w]) {
            stats_.warp_stall_barrier[w]++;
            diagnostics_.next_mut()[w] = SchedulerIssueOutcome::AT_BARRIER;
            continue;
        }

        // Parked at the grid barrier (spec sec 4.9.1); released only by
        // release_gbarrier() between ticks.
        if (gbar_arrived_.next()[w]) {
            stats_.warp_stall_gbarrier[w]++;
            diagnostics_.next_mut()[w] = SchedulerIssueOutcome::AT_GBARRIER;
            continue;
        }

        const IssueVerdict& v = verdicts[w];

        // The head face (spec sec 4.2). The verdict is void if the face was
        // empty when judged (a word that has landed since is judged next
        // cycle) or a redirect has since flushed the buffer.
        if (!v.has_entry || warps_[w].instr_buffer.is_empty()) {
            stats_.warp_stall_buffer_empty[w]++;
            diagnostics_.next_mut()[w] = SchedulerIssueOutcome::BUFFER_EMPTY;
            any_buffer_empty = true;
            continue;
        }

        // The branch shadow is live: it is cleared by the ALU's resolve or the
        // front end's redirect, neither gated by the freeze.
        if (branch_tracker_ != nullptr && branch_tracker_->current_in_flight(w)) {
            stats_.warp_stall_branch_shadow[w]++;
            diagnostics_.next_mut()[w] = SchedulerIssueOutcome::BRANCH_SHADOW;
            continue;
        }

        if (!v.eligible) {
            count_verdict_stall(w, v);
            diagnostics_.next_mut()[w] = v.outcome;
            continue;
        }

        const BufferEntry& entry = warps_[w].instr_buffer.front();
        assert(entry.pc == v.pc &&
               "a registered verdict must describe the entry at the head");
        const DecodedInstruction& decoded = entry.decoded;

        // TMEMRD row-parity gate (spec sec 4.3, 7.1): refuse a TMEMRD whose row
        // parity the accumulate drain reads kTmemrdExecuteLookahead cycles from
        // now, so its execute latency and writeback slot never change. Live, not
        // in the verdict: the parity can go free -> blocked between evaluation
        // and pick, and an off-by-one lookahead inverts the gate. The deferral
        // is bounded by the drain's accumulate window.
        if (decoded.type == InstructionType::TMEM_READ &&
            tensor_unit_ != nullptr &&
            tensor_unit_->current_tmemrd_port_conflict(resolved_tmem_row(w, decoded) & 1u,
                                               kTmemrdExecuteLookahead)) {
            stats_.tmemrd_parity_gate_cycles++;
            diagnostics_.next_mut()[w] = SchedulerIssueOutcome::TMEM_PORT_PARITY;
            continue;
        }

        diagnostics_.next_mut()[w] = SchedulerIssueOutcome::READY_NOT_SELECTED;

        if (!issued) {
            issued = true;
            selected_warp = w;
            selected_entry = entry;
            has_selected_entry = true;
            selected_reserves_shld = v.shld_reserve;
        }
    }

    if (!issued) {
        stats_.scheduler_idle_cycles++;
        if (any_buffer_empty)
            stats_.scheduler_frontend_stall_cycles++;
        else if (any_active)
            stats_.scheduler_stall_backend_cycles++;
        return picked;
    }

    // Every pick pops one entry, so ELIG judges the winner's next entry.
    picked.valid = true;
    picked.warp = selected_warp;

    // Issue-consumed arms (BARRIER, GBARRIER, TWAIT, CPWAIT, TMEMBASE, INVALID,
    // EBREAK): the op takes the cycle's issue slot and executes functionally,
    // but produces no issue-face record, reaches no unit, reserves no writeback
    // slot and sets no pending bit.
    if (has_selected_entry &&
        selected_entry.decoded.type == InstructionType::BARRIER) {
        // Park the warp until the release (spec sec 4.9).
        func_model_.execute(selected_warp, selected_entry.pc);
        barrier_arrived_.next_mut()[selected_warp] = true;
        issue_consumed(selected_warp, selected_entry.decoded,
                       SchedulerIssueOutcome::AT_BARRIER);
        stats_.barrier_arrivals++;
    } else if (has_selected_entry &&
               selected_entry.decoded.type == InstructionType::GBARRIER) {
        // Park the warp until the machine grants the grid release (spec sec 4.9.1).
        func_model_.execute(selected_warp, selected_entry.pc);
        gbar_arrived_.next_mut()[selected_warp] = true;
        issue_consumed(selected_warp, selected_entry.decoded,
                       SchedulerIssueOutcome::AT_GBARRIER);
        stats_.gbarrier_arrivals++;
    } else if (has_selected_entry &&
               selected_entry.decoded.type == InstructionType::TWAIT) {
        // The verdict already held it until the counter met the threshold
        // (spec sec 2.5); selected, it completes.
        func_model_.execute(selected_warp, selected_entry.pc);
        issue_consumed(selected_warp, selected_entry.decoded);
    } else if (has_selected_entry &&
               selected_entry.decoded.type == InstructionType::COPY_WAIT) {
        // TWAIT's twin on the outstanding-copy counter (spec sec 2.7.3).
        func_model_.execute(selected_warp, selected_entry.pc);
        issue_consumed(selected_warp, selected_entry.decoded);
    } else if (has_selected_entry &&
               selected_entry.decoded.type == InstructionType::TMEMBASE) {
        // execute() latches the new base in program order (spec sec 2.5), the
        // base every later resolved_tmem_row() of this warp reads.
        func_model_.execute(selected_warp, selected_entry.pc);
        issue_consumed(selected_warp, selected_entry.decoded);
    } else if (has_selected_entry &&
               selected_entry.decoded.type == InstructionType::INVALID) {
        // Fault registration point (spec sec 4.8.4 points 1 and 5): execute()
        // latches cause 0x2, or 0x8 for a fetch past instruction memory. On a
        // warp the functional model has already retired, the INVALID is
        // fetch-ahead padding past its ECALL and retires without executing.
        if (func_model_.is_warp_active(selected_warp)) {
            func_model_.execute(selected_warp, selected_entry.pc);
        }
        issue_consumed(selected_warp, selected_entry.decoded);
    } else if (has_selected_entry &&
               selected_entry.decoded.type == InstructionType::EBREAK) {
        // Fault registration point (spec sec 4.8.4 point 1): execute() latches
        // the panic with the r31-lane-0 cause; TimingModel observes it next tick.
        func_model_.execute(selected_warp, selected_entry.pc);
        issue_consumed(selected_warp, selected_entry.decoded);
    } else if (has_selected_entry) {
        IssueOutput out;
        out.decoded = selected_entry.decoded;
        out.warp_id = selected_warp;
        out.pc = selected_entry.pc;
        out.trace = func_model_.execute(selected_warp, selected_entry.pc);
        // The functional model's peak is monotonic, so a copy is the peak so far.
        stats_.divergence_stack_peak = func_model_.divergence_stack_peak();
        out.prediction = selected_entry.prediction;

        // A CPASYNC that faults at its own execute() (cause 0xB or 0x7) is
        // neither handed to the engine nor counted (spec sec 2.7.2, 4.6.2):
        // the counter's only decrement is the engine's completion. Issue is
        // inhibited once a panic is observed, so is_panicked() here means this
        // instruction faulted.
        const bool copy_desc_faulted =
            selected_entry.decoded.type == InstructionType::COPY_ASYNC &&
            func_model_.is_panicked();

        // Staged: the buffer's committed state holds for the rest of the cycle,
        // and TimingModel::tick() commits the pop with decode's push.
        warps_[selected_warp].instr_buffer.stage_pop();

        // ---- Issue-side bookkeeping for the selected warp ------------------
        // Anchored at the evaluation cycle, one before this pick (spec sec
        // 4.3): a bitmap offset OFF is claimed at slot OFF - 1, and a spacing S
        // is armed as S - 1 so the countdown reads 0 at the evaluation S cycles
        // after the one this pick belongs to.
        const DecodedInstruction& d = selected_entry.decoded;
        const ExecUnit target = d.target_unit;
        const bool writes_back = d.has_rd && d.rd != 0;
        const uint32_t offset = issue_to_writeback_offset(target);
        const auto arm_spacing = [](uint32_t spacing) -> uint32_t {
            return spacing > 0 ? spacing - 1 : 0;
        };

        if (target == ExecUnit::LDST) {
            // A global op reserves no writeback slot (variable latency). A
            // reservable SHLD claims the slot at evaluate + smem_wb_offset_ and
            // stamps its deadline onto the issued op.
            const bool is_shared_op =
                d.type == InstructionType::SHARED_LOAD ||
                d.type == InstructionType::SHARED_STORE;
            const size_t shld_slot =
                smem_wb_offset_ > 0 ? bitmap_slot(smem_wb_offset_ - 1) : 0;
            if (selected_reserves_shld) {
                assert(!writeback_bitmap_.next()[shld_slot] &&
                       "the verdict's free SHLD slot cannot be claimed between the "
                       "evaluation and its pick");
                writeback_bitmap_.next_mut()[shld_slot] = ExecUnit::LDST;
                // The reserved slot's logical cycle: evaluation cycle + offset.
                out.smem_wb_deadline =
                    logical_cycle_.next() + smem_wb_offset_ - 1;
                smem_pred_valid_.set_next(true);
                smem_pred_free_.set_next(out.smem_wb_deadline);
                stats_.smem_wb_reserved++;
            } else if (is_shared_op) {
                smem_pred_valid_.set_next(false);
            }
            // Each op counts on its own path's total only (spec sec 4.3).
            if (is_shared_op) {
                smem_issued_total_.set_next(smem_issued_total_.next() + 1);
                picked.path_shared = true;
            } else {
                ldst_issued_total_.set_next(ldst_issued_total_.next() + 1);
                picked.path_global = true;
            }
            // The LSU-outstanding counter counts global ops only: a shared op
            // never reaches the coalescer, so nothing would decrement it.
            if (scoreboard_ != nullptr && !is_shared_op) {
                scoreboard_->increment_outstanding_lsu(selected_warp);
                picked.lsu_inc = true;
            }
            if (ldst_iteration_latency_ > 0) {
                unit_busy_.next_mut()[exec_unit_index(ExecUnit::LDST)] =
                    arm_spacing(ldst_iteration_latency_);
            }
        } else if (target == ExecUnit::DIVIDE) {
            // The travel window, then the worst-case writeback slot (spec sec
            // 4.3); an early drain does not release the slot.
            unit_busy_.next_mut()[exec_unit_index(ExecUnit::DIVIDE)] =
                arm_spacing(kDivideTravelWindow);
            if (writes_back) {
                writeback_bitmap_.next_mut()[bitmap_slot(offset - 1)] = target;
            }
        } else if (target == ExecUnit::TENSOR) {
            // Off-arbiter (spec sec 4.6.1): backpressure is the FIFO gate only.
            tensor_issued_total_.set_next(tensor_issued_total_.next() + 1);
            picked.path_tensor = true;
        } else if (target == ExecUnit::COPY) {
            // Off-arbiter (spec sec 4.6.2). A faulted descriptor is never
            // pushed, so counting it would hold a FIFO slot for the whole run.
            if (!copy_desc_faulted) {
                copy_issued_total_.set_next(copy_issued_total_.next() + 1);
                picked.path_copy = true;
            }
        } else if (target != ExecUnit::NONE) {
            // ExecUnit::NONE (INVALID) has no table entry and is retired above.
            if (target == ExecUnit::MULTIPLY) {
                unit_busy_.next_mut()[exec_unit_index(ExecUnit::MULTIPLY)] =
                    arm_spacing(multiply_iteration_latency_);
            } else if (target == ExecUnit::SFU) {
                unit_busy_.next_mut()[exec_unit_index(ExecUnit::SFU)] =
                    arm_spacing(sfu_iteration_latency_);
            } else if (kUnitIterationLatency[exec_unit_index(target)] > 0) {
                unit_busy_.next_mut()[exec_unit_index(target)] =
                    arm_spacing(kUnitIterationLatency[exec_unit_index(target)]);
            }
            if (writes_back) {
                writeback_bitmap_.next_mut()[bitmap_slot(offset - 1)] = target;
            }
        }

        if (!copy_desc_faulted) {
            act_.set_next(out);
        }

        // A fully inactive global load sets no pending bit (spec sec 8): it
        // never reaches the arbiter's commit face, the only clear. Every other
        // unit presents there whatever the mask, so its set stays paired. The
        // LSU-outstanding count is kept: the op holds a coalescer entry.
        // Classified by decoded type: the trace's is_shared_* flags read false
        // at a zero mask.
        const bool inactive_global_load =
            target == ExecUnit::LDST &&
            d.type != InstructionType::SHARED_LOAD &&
            d.type != InstructionType::SHARED_STORE &&
            out.trace.active_mask == 0;
        if (scoreboard_ != nullptr && writes_back && !inactive_global_load) {
            scoreboard_->set_pending(selected_warp, d.rd);
            picked.set_rd = d.rd;
        }
        // Outstanding-tensor counter (spec sec 8): +1 per TMEM-writing op;
        // TensorUnit::commit() decrements it when the write commits.
        if (scoreboard_ != nullptr &&
            (d.type == InstructionType::TMMA ||
             d.type == InstructionType::TMEM_LOAD ||
             d.type == InstructionType::TMEM_ZERO)) {
            scoreboard_->increment_outstanding_tensor(selected_warp);
            picked.tensor_inc = true;
        }
        // Beside the counter it shadows: the checker's pending rows and the
        // counter must gain an op on the same event (tmem_hazard_tracker.h).
        observe_tmem_hazard(selected_warp, d, selected_entry.pc);
        // Outstanding-copy counter (spec sec 2.7, 8): +1 per CPASYNC;
        // CopyEngine::commit() decrements it when the last scratchpad write commits.
        if (scoreboard_ != nullptr && d.type == InstructionType::COPY_ASYNC &&
            !copy_desc_faulted) {
            scoreboard_->increment_outstanding_copy(selected_warp);
            picked.copy_inc = true;
        }

        diagnostics_.next_mut()[selected_warp] = SchedulerIssueOutcome::ISSUED;
        stats_.total_instructions_issued++;
        stats_.warp_instructions[selected_warp]++;
        count_issue_mix(d);
        // Counted at issue: SETRPC carries DivergenceOutcome::NONE and never
        // reaches the ALU's divergence resolve (spec sec 2.6).
        if (d.type == InstructionType::SETRPC) {
            stats_.setrpc_issued++;
        }

        if (branch_tracker_ != nullptr &&
            (d.type == InstructionType::BRANCH ||
             d.type == InstructionType::JAL ||
             d.type == InstructionType::JALR ||
             d.type == InstructionType::JOIN)) {
            // Visible at the next SELECT. JOIN may redirect, so it shadows like
            // a branch (spec sec 2.6, 4.2); SETRPC never redirects and does not.
            branch_tracker_->note_branch_issued(selected_warp);
        }
    }

    return picked;
}

void WarpScheduler::count_verdict_stall(WarpId warp, const IssueVerdict& v) {
    switch (v.outcome) {
        case SchedulerIssueOutcome::SCOREBOARD:
            stats_.warp_stall_scoreboard[warp]++;
            break;
        case SchedulerIssueOutcome::AT_TWAIT:
            stats_.twait_stall_cycles++;
            break;
        case SchedulerIssueOutcome::AT_CPWAIT:
            stats_.cpwait_stall_cycles++;
            break;
        default:
            // Every structural refusal folds into the warp's unit-busy count
            // and credits its own fine-grained counter.
            stats_.warp_stall_unit_busy[warp]++;
            switch (v.bin) {
                case StallBin::UNIT_COUNTDOWN:
                    stats_.scheduler_unit_busy_stall_cycles[exec_unit_index(v.unit)]++;
                    break;
                case StallBin::WRITEBACK_CONTENTION:
                    stats_.scheduler_writeback_contention_stall_cycles[
                        exec_unit_index(v.unit)]++;
                    break;
                case StallBin::LDST_FIFO_FULL:
                    stats_.scheduler_ldst_fifo_full_stall_cycles++;
                    break;
                case StallBin::SHLD_DEFERRAL:
                    stats_.smem_wb_reserve_deferral_cycles++;
                    break;
                case StallBin::TENSOR_FIFO_FULL:
                    stats_.tensor_fifo_full_stall_cycles++;
                    break;
                case StallBin::COPY_FIFO_FULL:
                    stats_.copy_fifo_full_stall_cycles++;
                    break;
                case StallBin::LSU_OUTSTANDING:
                    stats_.scheduler_lsu_outstanding_stall_cycles++;
                    break;
                case StallBin::SMEM_STORE_DRAIN:
                    stats_.smem_store_drain_stall_cycles++;
                    break;
                case StallBin::NONE:
                    break;
            }
            break;
    }
}

void WarpScheduler::elig_rank(const PickEffects& picked) {
    auto& verdicts = verdict_.next_mut();
    for (uint32_t w = 0; w < MAX_WARPS; ++w) {
        IssueVerdict v;
        if (w >= num_warps_) {
            verdicts[w] = v;
            continue;
        }

        // The candidate is the head entry, or for the warp this cycle's pick
        // pops, the entry behind it (spec sec 4.2's two-deep face).
        const bool own = picked.valid && picked.warp == w;
        const auto& buf = warps_[w].instr_buffer;
        const size_t idx = own ? 1 : 0;
        if (buf.size() <= idx) {
            verdicts[w] = v;  // BUFFER_EMPTY: nothing to judge
            continue;
        }
        const BufferEntry& entry = buf.entry(idx);
        const DecodedInstruction& decoded = entry.decoded;
        v.has_entry = true;
        v.pc = entry.pc;

        if (!is_scoreboard_clear(w, decoded, own ? picked.set_rd : 0)) {
            v.outcome = SchedulerIssueOutcome::SCOREBOARD;
            verdicts[w] = v;
            continue;
        }

        // TWAIT gate (spec sec 2.5, 4.3): held while the warp's outstanding-
        // tensor count exceeds the unsigned 12-bit threshold in imm (0 = full
        // drain). This cycle's pick of the same warp's TMEM writer is folded in.
        if (decoded.type == InstructionType::TWAIT) {
            const uint32_t threshold = static_cast<uint32_t>(decoded.imm);
            const uint32_t outstanding =
                scoreboard_ != nullptr
                    ? scoreboard_->current_outstanding_tensor(w) +
                          (own && picked.tensor_inc ? 1u : 0u)
                    : 0;
            if (outstanding > threshold) {
                v.outcome = SchedulerIssueOutcome::AT_TWAIT;
                verdicts[w] = v;
                continue;
            }
        }

        // CPWAIT gate (spec sec 2.7.3, 4.3): the TWAIT gate on the warp's
        // outstanding-copy count.
        if (decoded.type == InstructionType::COPY_WAIT) {
            const uint32_t threshold = static_cast<uint32_t>(decoded.imm);
            const uint32_t outstanding =
                scoreboard_ != nullptr
                    ? scoreboard_->current_outstanding_copy(w) +
                          (own && picked.copy_inc ? 1u : 0u)
                    : 0;
            if (outstanding > threshold) {
                v.outcome = SchedulerIssueOutcome::AT_CPWAIT;
                verdicts[w] = v;
                continue;
            }
        }

        // Combined issue gate ------------------------------------------------
        const ExecUnit target = decoded.target_unit;
        const bool writes_back = decoded.has_rd && decoded.rd != 0;
        v.unit = target;
        // The candidate's arbiter-consume cycle from this evaluation (spec sec
        // 4.7); 0 for units that never reserve.
        const uint32_t offset = issue_to_writeback_offset(target);

        if (target == ExecUnit::LDST) {
            // (1) Addr-gen spacing, shared by global and shared ops: the walk's
            // select rank holds one op and accept() overwrites it (spec sec 4.3).
            if (unit_busy_.next()[exec_unit_index(ExecUnit::LDST)] > 0) {
                v.outcome = SchedulerIssueOutcome::UNIT_BUSY_LDST;
                v.bin = StallBin::UNIT_COUNTDOWN;
                verdicts[w] = v;
                continue;
            }
            // (1b) Per-warp LSU-outstanding gate (spec sec 4.3, 5.2.1): the
            // gather file gives a warp gather_entries buffers. Held here, the op
            // blocks only its own warp, not the coalescer FIFO behind it. The
            // counter's clears are registered completion events, so a warp is
            // re-eligible the cycle after its op completes.
            const bool issue_is_global =
                decoded.type != InstructionType::SHARED_LOAD &&
                decoded.type != InstructionType::SHARED_STORE;
            if (issue_is_global && gather_entries_ > 0 &&
                scoreboard_ != nullptr &&
                scoreboard_->current_outstanding_lsu(w) +
                        (own && picked.lsu_inc ? 1u : 0u) >=
                    gather_entries_) {
                v.outcome = SchedulerIssueOutcome::LSU_OUTSTANDING;
                v.bin = StallBin::LSU_OUTSTANDING;
                verdicts[w] = v;
                continue;
            }
            // (2) Per-path occupancy against the path's FIFO capacity plus the
            // occupancy margin (spec sec 4.3). Global: FIFO depth + issued not
            // yet pushed + entries open but not yet pushed (the first-beat
            // straddle). Shared: issued minus the unit's completions, which
            // spans the FIFO and the op in service. Issued totals are staged
            // (they carry this cycle's pick); producer totals are last cycle's.
            const bool issue_is_shared = !issue_is_global;
            uint32_t population = 0;
            uint32_t fifo_depth = 0;
            uint32_t margin = 0;
            if (issue_is_shared) {
                const uint64_t completions = prod_prev_.current().smem_completions;
                population = static_cast<uint32_t>(
                    smem_issued_total_.next() - completions);
                fifo_depth = ldst_ ? ldst_->current_shared_fifo_capacity() : 0;
                margin = occupancy_margin(own, picked.path_shared);
            } else {
                const uint32_t fifo_size = ldst_ ? ldst_->current_fifo_size() : 0;
                const uint32_t fifo_pushes = prod_prev_.current().ldst_pushes;
                const uint32_t opening =
                    ldst_ ? ldst_->current_fifo_entries_opening() : 0;
                population = fifo_size + opening +
                             (ldst_issued_total_.next() - fifo_pushes);
                fifo_depth = ldst_ ? ldst_->current_fifo_capacity() : 0;
                margin = occupancy_margin(own, picked.path_global);
            }
            if (fifo_depth != 0 && population + margin > fifo_depth) {
                v.outcome = SchedulerIssueOutcome::UNIT_BUSY_LDST;
                v.bin = StallBin::LDST_FIFO_FULL;
                verdicts[w] = v;
                continue;
            }
            // (3) SHLD reserved-writeback gate (spec sec 4.3, 4.7). A reservable
            // load whose slot is claimed is deferred a cycle rather than issued
            // unreserved onto a claimed slot, which would stall writeback. An
            // unreservable load issues unreserved and retires through the
            // preempting drain.
            const bool reservable = smem_reservable(decoded, writes_back);
            if (reservable &&
                writeback_bitmap_.next()[bitmap_slot(smem_wb_offset_)]) {
                v.outcome = SchedulerIssueOutcome::UNIT_BUSY_LDST;
                v.bin = StallBin::SHLD_DEFERRAL;
                verdicts[w] = v;
                continue;
            }
            v.shld_reserve = reservable;
        } else if (target == ExecUnit::DIVIDE) {
            // DIVIDE structural hazard (spec sec 4.3): the busy wire OR the
            // travel window. Busy is a committed read, so a fall is honored by
            // the next cycle's evaluation.
            const bool divide_busy =
                divide_unit_ != nullptr && divide_unit_->current_busy();
            const bool in_travel_window =
                unit_busy_.next()[exec_unit_index(ExecUnit::DIVIDE)] > 0;
            if (divide_busy || in_travel_window) {
                v.outcome = SchedulerIssueOutcome::UNIT_BUSY_DIVIDE;
                v.bin = StallBin::UNIT_COUNTDOWN;
                verdicts[w] = v;
                continue;
            }
            // Refuse a divide whose worst-case writeback slot is already claimed.
            if (writes_back && writeback_bitmap_.next()[bitmap_slot(offset)]) {
                v.outcome = SchedulerIssueOutcome::UNIT_BUSY_DIVIDE;
                v.bin = StallBin::WRITEBACK_CONTENTION;
                verdicts[w] = v;
                continue;
            }
        } else if (target == ExecUnit::TENSOR) {
            // Tensor-FIFO occupancy (spec sec 4.3), margin included.
            const uint64_t fifo_pushes = prod_prev_.current().tensor_pushes;
            const uint32_t fifo_size =
                tensor_unit_ != nullptr ? tensor_unit_->current_fifo_size() : 0;
            const uint32_t fifo_depth =
                tensor_unit_ != nullptr ? tensor_unit_->current_fifo_capacity() : 0;
            const uint64_t in_flight = tensor_issued_total_.next() - fifo_pushes;
            const uint32_t margin = occupancy_margin(own, picked.path_tensor);
            if (fifo_depth != 0 &&
                fifo_size + static_cast<uint32_t>(in_flight) + margin > fifo_depth) {
                v.outcome = SchedulerIssueOutcome::UNIT_BUSY_TENSOR;
                v.bin = StallBin::TENSOR_FIFO_FULL;
                verdicts[w] = v;
                continue;
            }
            // Shared-store RAW gate (spec sec 4.3, 5.7): TMMA/TMEMLD wait for an
            // empty shared path (a store not yet at the unit) and a quiescent
            // store path (a counted store whose bank write is still landing).
            // The pin is read a cycle before the verdict is used; a store that
            // makes it busy in between has already issued and is refused here.
            const bool reads_scratchpad =
                decoded.type == InstructionType::TMMA ||
                decoded.type == InstructionType::TMEM_LOAD;
            if (reads_scratchpad && smem_unit_ != nullptr) {
                const bool path_empty =
                    smem_issued_total_.next() ==
                    prod_prev_.current().smem_completions;
                if (!path_empty || !smem_unit_->current_store_path_quiescent()) {
                    v.outcome = SchedulerIssueOutcome::SMEM_STORE_DRAIN;
                    v.bin = StallBin::SMEM_STORE_DRAIN;
                    verdicts[w] = v;
                    continue;
                }
            }
        } else if (target == ExecUnit::COPY) {
            // Copy-FIFO occupancy (spec sec 4.3, WAIT_COPY_FIFO_FULL), margin included.
            const uint64_t fifo_pushes = prod_prev_.current().copy_pushes;
            const uint32_t fifo_size =
                copy_engine_ != nullptr ? copy_engine_->current_fifo_size() : 0;
            const uint32_t fifo_depth =
                copy_engine_ != nullptr ? copy_engine_->current_fifo_capacity() : 0;
            const uint64_t in_flight = copy_issued_total_.next() - fifo_pushes;
            const uint32_t margin = occupancy_margin(own, picked.path_copy);
            if (fifo_depth != 0 &&
                fifo_size + static_cast<uint32_t>(in_flight) + margin > fifo_depth) {
                v.outcome = SchedulerIssueOutcome::UNIT_BUSY_COPY;
                v.bin = StallBin::COPY_FIFO_FULL;
                verdicts[w] = v;
                continue;
            }
        } else if (target != ExecUnit::NONE) {
            // ExecUnit::NONE (INVALID) has no table entry; it falls through to
            // selection, which retires it scheduler-side.
            if (unit_busy_.next()[exec_unit_index(target)] > 0) {
                v.outcome = unit_busy_outcome(target);
                v.bin = StallBin::UNIT_COUNTDOWN;
                verdicts[w] = v;
                continue;
            }
            // Writeback-port hazard; this cycle's pick is already in the staged
            // bitmap.
            if (writes_back && writeback_bitmap_.next()[bitmap_slot(offset)]) {
                v.outcome = unit_busy_outcome(target);
                v.bin = StallBin::WRITEBACK_CONTENTION;
                verdicts[w] = v;
                continue;
            }
        }

        v.eligible = true;
        v.outcome = SchedulerIssueOutcome::READY_NOT_SELECTED;
        verdicts[w] = v;
    }
}

void WarpScheduler::commit() {
    // Committed every cycle, frozen or not, so the samples follow producers that
    // advance through a freeze; the gated commit_all() re-commits them idempotently.
    sq_q_.commit();
    prod_prev_.commit();
    if (frozen_this_cycle_.value()) {
        return;
    }
    commit_all();
}

void WarpScheduler::reset() {
    // reset_all() empties writeback_bitmap_, so it is re-sized below. It also
    // drops both in-flight records and every verdict, so a decision taken in
    // the panic's boundary window never acts.
    reset_all();
    frozen_this_cycle_.reset();
    const size_t bitmap_len =
        compute_writeback_bitmap_len(multiply_pipeline_stages_,
                                     num_multiply_lanes_, num_sfu_lanes_);
    writeback_bitmap_.initialize(std::vector<std::optional<ExecUnit>>(
        bitmap_len, std::nullopt));
    // The pointer free-runs from reset in hardware, so its value at launch is a
    // platform property (spec sec 4.3).
    rr_pointer_.initialize(rr_launch_phase_);
}

void WarpScheduler::flush() {
    reset();
    rr_pointer_.initialize(0);
}

} // namespace gpu_sim
