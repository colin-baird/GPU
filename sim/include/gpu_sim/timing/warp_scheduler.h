#pragma once

#include "gpu_sim/timing/pipeline_stage.h"
#include "gpu_sim/timing/reg.h"
#include "gpu_sim/timing/warp_state.h"
#include "gpu_sim/timing/scoreboard.h"
#include "gpu_sim/timing/branch_shadow_tracker.h"
#include "gpu_sim/timing/execution_unit.h"
#include "gpu_sim/functional/functional_model.h"
#include "gpu_sim/stats.h"
#include <optional>
#include <array>
#include <vector>

namespace gpu_sim {

// Peer units the scheduler reads through their committed-state accessors.
class LdStUnit;
class WritebackArbiter;
class DivideUnit;
class TensorUnit;
class CopyEngine;
class TmemHazardTracker;
class SharedMemoryUnit;

// The picked op; opcoll forwards it unchanged as DispatchInput.
struct IssueOutput {
    DecodedInstruction decoded;
    TraceEvent trace;
    uint32_t warp_id;
    uint32_t pc;
    BranchPrediction prediction;
    // Fast-path SHLD reserved-writeback deadline in logical cycles
    // (current_logical_cycle()); 0 = unreserved (spec sec 4.3, 4.7). The
    // SharedMemoryUnit only classifies the completion against it (the
    // smem_wb_reserved_* counters).
    uint64_t smem_wb_deadline = 0;
};

// Values 0..ISSUED match the RTL's issue_outcome_e (rtl/core/issue_pkg.sv) value for value.
enum class SchedulerIssueOutcome {
    INACTIVE,
    BUFFER_EMPTY,
    BRANCH_SHADOW,
    SCOREBOARD,
    UNIT_BUSY_ALU,
    UNIT_BUSY_MULTIPLY,
    UNIT_BUSY_DIVIDE,
    UNIT_BUSY_SFU,
    UNIT_BUSY_LDST,
    // A global memory op held because its warp already has gather_entries
    // entries outstanding in the LSU (spec sec 4.3): the warp's budget, not the unit.
    LSU_OUTSTANDING,
    UNIT_BUSY_TENSOR,
    UNIT_BUSY_COPY,
    AT_BARRIER,
    // Parked on the grid barrier (spec sec 4.9.1); released from outside the SM.
    AT_GBARRIER,
    AT_TWAIT,
    AT_CPWAIT,
    // TMEMRD held for a cycle by the TMEM row-parity read-port gate (spec sec
    // 4.3, 7.1): a structural port gate, not a wait on a counter.
    TMEM_PORT_PARITY,
    READY_NOT_SELECTED,
    ISSUED,
    // TMMA/TMEMLD held by the sec 5.7 shared-store RAW gate. Appended past
    // ISSUED, where the RTL encoding also places it.
    SMEM_STORE_DRAIN
};

// The issue stage (spec sec 4.3; RTL rtl/core/warp_scheduler.sv). Three ranks run
// back to front in one evaluate(): ACT publishes last cycle's pick onto the issue
// face, SELECT picks from the verdicts registered last cycle plus the live terms,
// and ELIG judges next cycle's candidates with the pick's effects already staged.
// Unit availability is predicted from issue history (countdowns, the writeback
// bitmap, issued totals against producer totals); it reads peers only through
// their committed-state accessors. On a registered writeback-stall cycle (spec sec 4.7)
// evaluate() returns before any rank runs and commit() does not flip, so the
// whole stage freezes; for that reason Stats increments stay in evaluate()
// (cpp_coding_standard.md § Stats increments belong in commit()). Every peer
// pointer may be null in unit tests: a null peer reads as idle (no hazard, empty
// and quiescent paths, never busy, frozen or inhibited) and checks nothing.
class WarpScheduler : public PipelineStage, public RegisteredStage {
public:
    WarpScheduler(uint32_t num_warps, WarpState* warps,
                  FunctionalModel& func_model, Stats& stats,
                  uint32_t multiply_pipeline_stages = kMulPipelineStages,
                  uint32_t num_multiply_lanes = kNumMultiplyLanes,
                  uint32_t num_sfu_lanes = kNumSfuLanes,
                  bool tmemrd_hazard_fatal = true);

    void seed_next() { seed_all(); }
    void evaluate() override;
    void commit() override;
    void reset() override;

    // Panic flush (spec sec 4.8.1): reset(), plus the round-robin pointer
    // rewound to 0. The fetch pointer is outside the cascade and keeps running.
    void flush();

    // Called once by TimingModel. The LdSt unit supplies the addr-gen spacing and
    // its committed FIFO-occupancy accessors for the LDST issue gates.
    void set_dependencies(Scoreboard* scoreboard,
                          BranchShadowTracker* branch_tracker,
                          LdStUnit* ldst);

    // Source of the registered writeback stall that freezes the stage.
    void set_writeback_arbiter(WritebackArbiter* arbiter) {
        wb_arbiter_ = arbiter;
    }

    // The DIV gate reads current_busy(), the unit's full occupancy (spec sec
    // 4.6), once kDivideTravelWindow has elapsed.
    void set_divide_unit(DivideUnit* divide) { divide_unit_ = divide; }
    // Per-warp LSU-outstanding budget (SimConfig::gather_entries, spec sec 4.3,
    // 5.2.1); 0 disables the gate.
    void set_gather_entries(uint32_t entries) { gather_entries_ = entries; }

    // Source of the tensor-FIFO occupancy gate (spec sec 4.3).
    void set_tensor_unit(TensorUnit* tensor_unit) { tensor_unit_ = tensor_unit; }

    // Source of the copy-FIFO occupancy gate (spec sec 4.3, WAIT_COPY_FIFO_FULL).
    void set_copy_engine(CopyEngine* copy_engine) { copy_engine_ = copy_engine; }

    // Source of the shared-path completion total and the store-path quiescence
    // pin (spec sec 4.3, 4.9, 5.7).
    void set_shared_mem_unit(const SharedMemoryUnit* smem) { smem_unit_ = smem; }
    // Fast-path SHLD schedule constants (spec sec 4.3, 4.7), which TimingModel derives from
    // config. 0 disables the reserved-writeback path. wb_offset is the reserved
    // evaluate->arbiter slot; pop_offset is the evaluate->unit-pop distance used
    // by the pipelined-reservation predicate (smem_reservable()).
    void set_smem_wb_offset(uint32_t wb_offset, uint32_t pop_offset) {
        smem_wb_offset_ = wb_offset;
        smem_pop_offset_ = pop_offset;
    }

    // The logical (non-frozen) cycle counter every SHLD reserved-writeback
    // deadline is stamped in; the SharedMemoryUnit compares against this clock.
    uint64_t current_logical_cycle() const { return logical_cycle_.current(); }

    // COMBINATIONAL-backward panic issue-inhibit owned by TimingModel; while it
    // is asserted evaluate() issues nothing (spec sec 4.8.1 step 2).
    void set_panic_issue_inhibit(const Wire<bool>* inhibit) {
        panic_issue_inhibit_ = inhibit;
    }

    // Same-warp TMEMRD hazard checker (tmem_hazard_tracker.h): simulator
    // instrumentation on no cross-stage edge; nothing read from it affects issue.
    void set_tmem_hazard_tracker(TmemHazardTracker* tracker) {
        tmem_hazard_ = tracker;
    }

    // Test hooks: arm a unit's countdown, or claim the bitmap slot `offset`
    // cycles ahead. They write the staged slot, so call them after seed_next()
    // and before evaluate().
    void test_set_unit_busy(ExecUnit unit, uint32_t cycles) {
        unit_busy_.next_mut()[exec_unit_index(unit)] = cycles;
    }
    void test_reserve_writeback_slot(ExecUnit unit, uint32_t offset) {
        writeback_bitmap_.next_mut()[bitmap_slot(offset)] = unit;
    }

    // REGISTERED issue face, read by the OperandCollector: stands two cycles
    // after the selection that produced it (select -> act -> face).
    const std::optional<IssueOutput>& current_output() const { return output_.current(); }
    // The committed SELECT->ACT rank (the record selected last cycle). Read by
    // the panic-flush counter compensation and by rank-timing tests.
    const std::optional<IssueOutput>& current_act_output() const { return act_.current(); }
    // The round-robin pointer's value on the first cycle after launch
    // (SimConfig::rr_launch_phase, modulo MAX_WARPS). Applied by reset().
    void set_rr_launch_phase(uint32_t phase) {
        rr_launch_phase_ = phase % MAX_WARPS;
        rr_pointer_.initialize(rr_launch_phase_);
    }
    const std::array<SchedulerIssueOutcome, MAX_WARPS>& current_diagnostics() const {
        return diagnostics_.current();
    }
    // Committed per-warp barrier arrival (warp w parked awaiting release).
    const std::array<bool, MAX_WARPS>& current_barrier_arrived() const {
        return barrier_arrived_.current();
    }
    // Committed per-warp grid-barrier arrival (spec sec 4.9.1).
    const std::array<bool, MAX_WARPS>& current_gbar_arrived() const {
        return gbar_arrived_.current();
    }
    // True when at least one warp is resident and every resident warp has
    // arrived at the grid barrier. A fully retired SM answers false: the
    // completion predicate speaks for it. Reads committed state.
    bool current_gbar_all_arrived() const;

    // Grant this SM its grid-barrier release and count it. Called between ticks,
    // so it clears both register slots; otherwise the next seed would copy the
    // stale committed arrivals back over the staged ones.
    void release_gbarrier();

    // DIV evaluate->busy-observable travel window, in cycles (spec sec 4.3): a
    // candidate judged at E is accepted at E + kIssuePathEdges and its busy is
    // observable from E + 5. Armed at the pick as kDivideTravelWindow - 1. Exact:
    // a shorter window lets a second DIV reach the single-slot unit before busy.
    static constexpr uint32_t kDivideTravelWindow = 5;

    // Cycles from a TMEMRD's selection to its TMEM read in ALU EX0: the
    // REGISTERED edges select -> act/issue face -> operand collect -> EX0 (spec
    // sec 4.3, 7.1). The lookahead the live row-parity gate projects onto the
    // orchestrator's accumulate-read schedule.
    static constexpr uint32_t kTmemrdExecuteLookahead = 3;

private:
    // The fine-grained stall counter a refused verdict credits (several
    // outcomes share a code but not a counter).
    enum class StallBin {
        NONE,
        UNIT_COUNTDOWN,          // scheduler_unit_busy_stall_cycles[unit]
        WRITEBACK_CONTENTION,    // scheduler_writeback_contention_stall_cycles[unit]
        LDST_FIFO_FULL,          // scheduler_ldst_fifo_full_stall_cycles
        SHLD_DEFERRAL,           // smem_wb_reserve_deferral_cycles
        TENSOR_FIFO_FULL,        // tensor_fifo_full_stall_cycles
        COPY_FIFO_FULL,          // copy_fifo_full_stall_cycles
        LSU_OUTSTANDING,         // scheduler_lsu_outstanding_stall_cycles
        SMEM_STORE_DRAIN         // smem_store_drain_stall_cycles
    };

    // The ELIG rank's registered per-warp verdict (spec sec 4.3), judged against
    // every gate this stage owns. The live terms (residency, the barrier planes,
    // the branch shadow, the TMEMRD row parity) are not in it; SELECT reads them.
    struct IssueVerdict {
        bool has_entry = false;     // the face held a candidate at all
        bool eligible = false;      // passed every registered gate
        uint32_t pc = 0;            // the candidate's PC (a self-check at SELECT)
        SchedulerIssueOutcome outcome = SchedulerIssueOutcome::BUFFER_EMPTY;
        StallBin bin = StallBin::NONE;
        ExecUnit unit = ExecUnit::NONE;   // for the per-unit stall counters
        bool shld_reserve = false;  // a reservable SHLD whose slot is free
    };

    // The warp-local effects of this cycle's pick that ELIG folds into the
    // popped warp's next entry (spec sec 4.3's intra-face fold), and the path the
    // pick took for the occupancy margin. Stage-owned effects are already staged.
    struct PickEffects {
        bool valid = false;
        uint32_t warp = 0;
        uint32_t set_rd = 0;        // GPRF pending bit armed (0 = none)
        bool tensor_inc = false;
        bool copy_inc = false;
        bool lsu_inc = false;
        bool path_global = false;
        bool path_shared = false;
        bool path_tensor = false;
        bool path_copy = false;
    };

    // SELECT's scan result.
    struct Pick {
        bool valid = false;
        WarpId warp = 0;
        BufferEntry entry{};
        bool shld_reserve = false;
        bool any_active = false;
        bool any_buffer_empty = false;
    };

    void act_rank();
    PickEffects select_rank();
    void release_barrier();
    Pick scan();
    void count_idle(const Pick& pick);
    PickEffects book_issue(const Pick& pick);
    void book_ldst(const Pick& pick, IssueOutput& out, PickEffects& picked);
    void book_divide(const DecodedInstruction& d);
    void book_tensor(PickEffects& picked);
    void book_copy(bool desc_faulted, PickEffects& picked);
    void book_fixed(const DecodedInstruction& d);
    void elig_rank(const PickEffects& picked);
    // The judge_* gates return false having refused `v`.
    IssueVerdict judge_candidate(WarpId w, const PickEffects& picked) const;
    static bool refuse(IssueVerdict& v, SchedulerIssueOutcome outcome,
                       StallBin bin);
    bool judge_ldst(WarpId w, const DecodedInstruction& d, bool own,
                    const PickEffects& picked, IssueVerdict& v) const;
    bool judge_divide(const DecodedInstruction& d, IssueVerdict& v) const;
    bool judge_tensor(const DecodedInstruction& d, bool own,
                      const PickEffects& picked, IssueVerdict& v) const;
    bool judge_copy(bool own, const PickEffects& picked, IssueVerdict& v) const;
    bool judge_fixed(const DecodedInstruction& d, IssueVerdict& v) const;
    // Credit the stall counters for a refused verdict, once per cycle at SELECT.
    void count_verdict_stall(WarpId warp, const IssueVerdict& v);
    // The spec sec 4.3 occupancy margin: room a candidate must leave in a FIFO
    // beyond itself. One when the concurrent pick is knowable to the verdict (it
    // popped this warp, or took this path), two otherwise.
    static uint32_t occupancy_margin(bool own_warp, bool pick_took_path) {
        return (own_warp || pick_took_path) ? 1 : 2;
    }
    // The spec sec 4.3 occupancy gate; a depth of 0 (no FIFO wired) never fills.
    static bool fifo_over(uint32_t size, uint32_t in_flight, uint32_t margin,
                          uint32_t depth) {
        return depth != 0 && size + in_flight + margin > depth;
    }

    // RAW/WAW against the scoreboard's committed plane, plus one register
    // (`extra_pending_rd`, 0 = none) this cycle's pick armed for the same warp.
    bool is_scoreboard_clear(WarpId warp, const DecodedInstruction& d,
                             uint32_t extra_pending_rd) const;
    static SchedulerIssueOutcome unit_busy_outcome(ExecUnit unit);

    // Issue-consumed ops (BARRIER, GBARRIER, TWAIT, CPWAIT, TMEMBASE, INVALID,
    // EBREAK) take the issue slot and execute functionally, but produce no
    // issue-face record, reach no unit, reserve no writeback slot and set no
    // pending bit. Returns false, having done nothing, for any other op.
    bool consume_at_issue(WarpId warp, const BufferEntry& entry);

    // Bin one issuing instruction into the issue-mix histograms.
    void count_issue_mix(const DecodedInstruction& d);
    uint32_t issue_to_writeback_offset(ExecUnit unit) const;
    size_t bitmap_slot(uint32_t offset) const;

    // Observation-only TMEM bookkeeping for an issuing instruction: records a
    // TMMA/TMEMLD/TMEMZ row set, checks a TMEMRD row against the warp's pending
    // set. Throws std::runtime_error on a hazard when tmemrd_hazard_fatal_ is set.
    void observe_tmem_hazard(WarpId warp, const DecodedInstruction& d, uint32_t pc);

    // The TMEM row an instruction of `warp` resolves to: (TMEMBASE + imm12)
    // wrapped to 12 bits once (spec sec 2.2, 7.1), with the base read from the
    // functional model. Shared by the parity gate and the hazard checker.
    uint32_t resolved_tmem_row(WarpId warp, const DecodedInstruction& d) const;

    uint32_t num_warps_;                 // config
    WarpState* warps_;                   // config (back-pointer)
    FunctionalModel& func_model_;        // config (back-pointer)
    Stats& stats_;                       // config (back-pointer)
    uint32_t multiply_pipeline_stages_;  // config
    uint32_t num_multiply_lanes_;        // config
    uint32_t num_sfu_lanes_;             // config

    Scoreboard* scoreboard_ = nullptr;              // back-pointer
    BranchShadowTracker* branch_tracker_ = nullptr; // back-pointer
    LdStUnit* ldst_ = nullptr;                      // back-pointer
    WritebackArbiter* wb_arbiter_ = nullptr;        // back-pointer
    // A warp may not issue a global memory op with this many LSU entries outstanding.
    uint32_t gather_entries_ = 0;  // config
    DivideUnit* divide_unit_ = nullptr;             // back-pointer
    TensorUnit* tensor_unit_ = nullptr;              // back-pointer
    CopyEngine* copy_engine_ = nullptr;              // back-pointer
    const SharedMemoryUnit* smem_unit_ = nullptr;    // back-pointer
    uint32_t smem_wb_offset_ = 0;   // config
    uint32_t smem_pop_offset_ = 0;  // config

    // True iff this candidate can take the SHLD reserved-writeback fast path:
    // the shared path is empty, or every in-flight shared op is a reserved load
    // whose schedule frees the unit by this load's pop cycle.
    bool smem_reservable(const DecodedInstruction& d, bool writes_back) const;
    const Wire<bool>* panic_issue_inhibit_ = nullptr;  // back-pointer
    // The arbiter's writeback stall, sampled once at the top of evaluate() (spec
    // sec 4.7); both the early return and commit()'s gate read this sample.
    Wire<bool> frozen_this_cycle_;
    TmemHazardTracker* tmem_hazard_ = nullptr;         // back-pointer
    // SimConfig::tmemrd_hazard_fatal: a detected hazard throws instead of only
    // counting. The RTL has no TMEMRD counter gate (spec sec 4.3), so a
    // pending-row read corrupts silently there.
    const bool tmemrd_hazard_fatal_;  // config

    // ---- Issue scoreboard --------------------------------------------------
    // Countdowns, the bitmap and the counters are mutated in place at the top
    // of evaluate(); every gate reads the post-mutation staged value.

    // Round-robin pointer over the physical warp count (MAX_WARPS); +1 per
    // non-frozen cycle. SELECT scans from (rr_pointer + i) % MAX_WARPS.
    Reg<uint32_t> rr_pointer_;
    uint32_t rr_launch_phase_ = 0;  // config

    // ELIG's verdicts: written at cycle N, consumed by SELECT at N+1.
    Reg<std::array<IssueVerdict, MAX_WARPS>> verdict_;
    // The SELECT->ACT rank: picked at N, onto output_ at N+1, standing at N+2.
    Reg<std::optional<IssueOutput>> act_;
    // Last cycle's scratchpad store-path quiescence, which the sec 4.9 barrier
    // release ANDs in. Committed every cycle, frozen or not: the scratchpad is
    // outside the freeze domain.
    Reg<bool> sq_q_;
    // The producers' free-running totals as of last cycle: each in-transit term
    // is an issued total minus one of these (spec sec 4.3). Committed every
    // cycle, frozen or not, like sq_q_.
    struct ProducerTotals {
        uint32_t ldst_pushes = 0;
        uint64_t smem_completions = 0;
        uint64_t tensor_pushes = 0;
        uint64_t copy_pushes = 0;
    };
    Reg<ProducerTotals> prod_prev_;

    // Per-unit structural-hazard countdown; issue to the unit is blocked while
    // > 0 (spec sec 4.3).
    Reg<std::array<uint32_t, kExecUnitCount>> unit_busy_;

    // LDST addr-gen spacing, ceil(WARP_SIZE / num_ldst_units), from the wired
    // LdSt unit; 0 when none is wired.
    uint32_t ldst_iteration_latency_ = 0;  // config

    // MULTIPLY issue spacing, compute_multiply_drain_groups(num_multiply_lanes).
    uint32_t multiply_iteration_latency_ = 1;  // config

    // SFU issue spacing, compute_sfu_occupancy(num_sfu_lanes).
    uint32_t sfu_iteration_latency_ = 1;  // config

    // Writeback-slot bitmap (spec sec 4.7): entry (bitmap_head_ + k) marks a
    // reserved writeback k cycles ahead. bitmap_head_ advances
    // one slot per non-frozen cycle. TENSOR and COPY never reserve (off-arbiter).
    Reg<std::vector<std::optional<ExecUnit>>> writeback_bitmap_;
    Reg<uint32_t> bitmap_head_;

    // Global ops ever issued to LDST. In-transit population is this minus the
    // FIFO's global push total. Cleared at panic flush with LdStUnit::reset().
    Reg<uint32_t> ldst_issued_total_;

    // TMMA/TMEMLD/TMEMZ ever issued; the tensor FIFO gate's in-transit term.
    Reg<uint64_t> tensor_issued_total_;

    // CPASYNC ever handed to the copy engine; the copy FIFO gate's in-transit term.
    Reg<uint64_t> copy_issued_total_;

    // SHLD/SHST ever issued; minus the unit's completion total, the whole
    // shared-path population (spec sec 4.3).
    Reg<uint64_t> smem_issued_total_;

    // Logical (non-frozen) cycle counter: +1 per evaluate() past the freeze
    // guard. The clock SHLD reserved-writeback deadlines are stamped in.
    Reg<uint64_t> logical_cycle_;

    // Pipelined-reservation predictor: the logical cycle the last reserved
    // shared load releases the unit. Valid only while every in-flight shared
    // op is a reserved load; an unreserved shared op invalidates it. It affects
    // only whether a reservation is attempted, never correctness.
    Reg<uint64_t> smem_pred_free_;
    Reg<bool> smem_pred_valid_;

    Reg<std::optional<IssueOutput>> output_;
    Reg<std::array<SchedulerIssueOutcome, MAX_WARPS>> diagnostics_;

    // Per-warp barrier arrival: set when warp w issues BARRIER, cleared for all
    // warps by the release once every resident warp has arrived (spec sec 4.9).
    Reg<std::array<bool, MAX_WARPS>> barrier_arrived_;

    // Per-warp grid-barrier arrival (spec sec 4.9.1): set at GBARRIER, cleared
    // only by release_gbarrier() from outside the SM.
    Reg<std::array<bool, MAX_WARPS>> gbar_arrived_;
};

} // namespace gpu_sim
