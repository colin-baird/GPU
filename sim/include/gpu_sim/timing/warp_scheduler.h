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

// Forward decls. The scheduler retains a non-owning pointer to LdStUnit so it
// can read the REGISTERED FIFO-occupancy accessors (current_fifo_size /
// current_fifo_total_pushes for the global path, the shared FIFO's capacity
// for the shared path, whose population is counted against the
// SharedMemoryUnit's completion total) for the LDST issue gates. Unit availability for
// fixed-latency units is predicted scheduler-side from issue history
// (unit_busy_ countdowns + the writeback bitmap), so no execution-unit
// pointers are held. It retains a WritebackArbiter pointer to read
// current_writeback_stalled() (the REGISTERED freeze guard). It also retains a
// TensorUnit pointer to clone the LDST FIFO-occupancy gate for the tensor
// orchestrator's FIFO (spec sec 4.3).
class LdStUnit;
class WritebackArbiter;
class DivideUnit;
class TensorUnit;
class CopyEngine;
class TmemHazardTracker;
class SharedMemoryUnit;

struct IssueOutput {
    DecodedInstruction decoded;
    TraceEvent trace;
    uint32_t warp_id;
    uint32_t pc;
    BranchPrediction prediction;
    // SHLD reserved-writeback deadline in logical (non-frozen) cycles; 0 =
    // unreserved. Stamped at issue when the scheduler claims a
    // writeback-bitmap slot for a fast-path shared load (sec 4.3/4.7);
    // carried through the operand collector and addr-gen into the
    // SharedMemoryUnit, which uses it ONLY to classify the completion as
    // in / before / after its reserved slot (the smem_wb_reserved_* counters)
    // -- the unit presents at natural completion and holds nothing.
    uint64_t smem_wb_deadline = 0;
};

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
    // A GLOBAL memory op held at issue because its warp already has
    // gather_entries entries outstanding in the LSU (spec sec 4.3). Distinct
    // from UNIT_BUSY_LDST: the unit is not busy, the WARP's own memory
    // parallelism budget is spent.
    LSU_OUTSTANDING,
    UNIT_BUSY_TENSOR,
    UNIT_BUSY_COPY,
    AT_BARRIER,
    // Parked on the GRID-barrier plane (spec sec 4.9.1). The scheduler never
    // clears this one itself: the release is granted from outside the SM once
    // every SM in the launch is ready.
    AT_GBARRIER,
    AT_TWAIT,
    AT_CPWAIT,
    // TMEMRD held out of issue for one cycle because the TMEM accumulate read
    // active at its execute cycle targets the same row-parity slice (spec sec
    // 4.3, 7.1). A structural PORT gate, not a wait on a counter.
    TMEM_PORT_PARITY,
    READY_NOT_SELECTED,
    ISSUED,
    // TMMA/TMEMLD held out of issue by the sec 5.7 shared-store RAW gate: a
    // shared op this stage issued has not completed at the SharedMemoryUnit,
    // or the unit's store path is not yet quiescent, so the candidate's own
    // staging SHSTs may not have reached the banks. Appended past ISSUED so
    // the values 0..ISSUED stay value-for-value with the RTL's outcome
    // encoding, which appends this gate at the same position.
    SMEM_STORE_DRAIN
};

class WarpScheduler : public PipelineStage, public RegisteredStage {
public:
    WarpScheduler(uint32_t num_warps, WarpState* warps,
                  FunctionalModel& func_model, Stats& stats,
                  uint32_t multiply_pipeline_stages = kMulPipelineStages,
                  uint32_t num_multiply_lanes = kNumMultiplyLanes,
                  uint32_t num_sfu_lanes = kNumSfuLanes,
                  bool tmemrd_hazard_fatal = true);

    // Seed all registered state at the top of the tick.
    // TimingModel::tick() calls scheduler_->seed_next() alongside the other
    // stages. seed_all() re-establishes the staged == committed equality
    // explicitly. On a writeback-stall cycle evaluate() early-returns (no
    // decrements) and commit() is gated (no flip), so seed_all() simply
    // re-runs idempotently.
    void seed_next() { seed_all(); }
    void evaluate() override;
    void commit() override;
    void reset() override;

    // Panic flush hook. Called from TimingModel::tick() at the commit-phase
    // boundary when the panic signal becomes active. Currently delegates to
    // reset(); kept as a separate name so the call site reads as a
    // panic-cascade event rather than a state reset.
    void flush();

    // TimingModel calls this once at construction with the scoreboard,
    // branch tracker, and the LdSt unit. The scoreboard and branch tracker
    // drive issue hazards; the LdSt unit is read only through its
    // REGISTERED FIFO-occupancy accessors for the LDST issue gate. All
    // other unit-availability information is scheduler-side bookkeeping
    // (unit_busy_ / writeback_bitmap_), so no execution-unit pointers are
    // wired here. Pointers may be null in unit tests; null
    // scoreboard/tracker => no hazard, null ldst => the LDST FIFO gate
    // treats the FIFO as empty.
    void set_dependencies(Scoreboard* scoreboard,
                          BranchShadowTracker* branch_tracker,
                          LdStUnit* ldst);

    // Wire the WritebackArbiter so evaluate() can sample
    // current_writeback_stalled() (the early-return freeze guard, re-read by
    // commit() from the same sample to gate the next_->current_ flip). Null in
    // unit tests => never frozen.
    void set_writeback_arbiter(WritebackArbiter* arbiter) {
        wb_arbiter_ = arbiter;
    }

    // Wire the DivideUnit so the DIV issue gate can read its REGISTERED
    // backward busy signal (current_busy() == FULL occupancy: compute, the
    // completion PUSH stage, and a buffered result awaiting its writeback
    // drain — no completion overlap, spec §4.6). The divide's occupancy is
    // data-dependent (radix-2 early-out over sequential lane-groups) and
    // drain-dependent, so the scheduler cannot predict it with a
    // compile-time countdown; instead it polls this busy wire (after a small
    // travel window). The divide's WRITEBACK hazard is handled separately by
    // the bitmap reservation at issue + kIssueToWritebackOffset[DIVIDE].
    // Null in unit tests => the
    // busy term is treated as false (the travel-window countdown alone gates,
    // matching the LDST-FIFO empty-default convention). This is a backward
    // READY/STALL wire: a const read of the unit's committed state, stable
    // across the evaluate sweep.
    void set_divide_unit(DivideUnit* divide) { divide_unit_ = divide; }
    // Per-warp LSU-outstanding budget (spec sec 4.3): a global memory op is
    // ineligible while its warp already has `entries` entries outstanding in
    // the LSU. The bound is SimConfig::gather_entries, because the gather file
    // is the structure that runs out (sec 5.2.1) -- so the gate is a warp's
    // load-parallelism budget rather than a unit-busy signal. Left at zero in
    // unit fixtures => the gate never fires.
    void set_gather_entries(uint32_t entries) { gather_entries_ = entries; }

    // Wire the TensorUnit so the tensor-FIFO occupancy gate can read its
    // REGISTERED committed FIFO accessors (current_fifo_size /
    // current_fifo_pushes), a direct clone of the LDST FIFO-occupancy gate.
    // Null in unit tests => the FIFO is treated as never full (matching the
    // empty-FIFO default convention used for a null LdStUnit).
    void set_tensor_unit(TensorUnit* tensor_unit) { tensor_unit_ = tensor_unit; }

    // Wire the CopyEngine so the copy-FIFO occupancy gate (spec sec 4.3,
    // WAIT_COPY_FIFO_FULL) can read its REGISTERED committed FIFO accessors
    // (current_fifo_size / current_fifo_pushes / current_fifo_capacity) — a
    // direct clone of the tensor-FIFO gate. Null in unit tests => the FIFO is
    // treated as never full (the empty-FIFO default convention).
    void set_copy_engine(CopyEngine* copy_engine) { copy_engine_ = copy_engine; }

    // Wire the SharedMemoryUnit. Three gates read it, all REGISTERED
    // committed-state reads: the SHLD reserved-writeback gate (sec 4.7)
    // reads current_completions_total() for the shared-path-empty test
    // (smem_issued_total_ == completions), the exact twin of the LDST/tensor
    // FIFO occupancy accounting; the sec 5.7 shared-store RAW gate reads the
    // same test ANDed with current_store_path_quiescent() before letting a
    // TMMA/TMEMLD issue; and the sec 4.9 barrier release ANDs
    // current_store_path_quiescent() into its all-arrived condition. Null in
    // unit tests => the path reads empty and quiescent (no reservation is
    // attempted with the offset also unset, the RAW gate passes, the barrier
    // releases on arrival alone).
    void set_shared_mem_unit(const SharedMemoryUnit* smem) { smem_unit_ = smem; }
    // Fast-path SHLD schedule constants (0 disables the reserved-writeback
    // path entirely, the unit-test default). TimingModel computes both from
    // config. wb_offset is the reserved issue->writeback distance, which is
    // exactly the fast-path completion distance: the pop distance below +
    // drain (bram latency + the fast LOAD's WARP_SIZE/num_banks phases + the
    // read network's cut) + result present (1) = 14 at the default geometry
    // (spec sec 4.3/4.7); there is no hold margin and the unit holds
    // nothing. pop_offset is the issue->unit-pop distance (issue->accept (2)
    // + the addr-gen beats and their drain cycle (5) + the push (1) + the
    // scratchpad's admission (1) = 9 at defaults), used
    // by the pipelined-reservation predicate: a load whose pop lands after
    // the previous reserved load frees the unit runs the fast path
    // back-to-back without queueing, so the path being non-empty does NOT
    // forfeit the reservation. A load that slips anyway (bank conflict,
    // streamer ownership, a freeze skewing it early) lands off its slot and
    // preempts like any LDST-typed source.
    void set_smem_wb_offset(uint32_t wb_offset, uint32_t pop_offset) {
        smem_wb_offset_ = wb_offset;
        smem_pop_offset_ = pop_offset;
    }

    // REGISTERED committed read of the scheduler's logical (non-frozen)
    // cycle counter -- the clock every SHLD reserved-writeback deadline is
    // stamped in. The SharedMemoryUnit compares held results against THIS
    // clock (single source of truth; a unit-local twin counter can drift by
    // a miscounted stall and land the writeback one cycle off its slot).
    uint64_t current_logical_cycle() const { return logical_cycle_.current(); }

    // Wire the COMBINATIONAL-backward panic issue-inhibit Wire owned by
    // TimingModel (contract §3, defect D2). TimingModel drives it at
    // top-of-tick on the cycle it observes a pending fault and fires the panic
    // trigger; the scheduler reads it at the top of evaluate() and issues
    // nothing that cycle, closing the boundary-cycle commit window in which one
    // more instruction from another warp would otherwise functionally execute
    // before the flush cascade. Same shape as the writeback-stall freeze: the
    // pending_panic_flush_ cascade resets the scheduler at this tick's commit
    // anyway, so an inhibited evaluate() need only refrain from issuing.
    // Nullptr-tolerant: tests that exercise the scheduler in isolation see no
    // inhibit asserted.
    void set_panic_issue_inhibit(const Wire<bool>* inhibit) {
        panic_issue_inhibit_ = inhibit;
    }

    // Wire the same-warp TMEMRD hazard checker. PURE SIMULATOR
    // INSTRUMENTATION (tmem_hazard_tracker.h): this is NOT a cross-stage
    // signal -- the tracker holds no Reg/Wire, is on no REGISTERED or
    // COMBINATIONAL edge, and nothing the scheduler reads from it affects
    // issue eligibility, timing, or any Reg. At TMEMRD issue the scheduler
    // asks whether the read's resolved row carries one of the same warp's own
    // enqueued-but-unretired tensor writes and counts the answer; at
    // TMMA/TMEMLD/TMEMZ issue it records that op's row set. Null in unit
    // tests => no tracking, no checking.
    void set_tmem_hazard_tracker(TmemHazardTracker* tracker) {
        tmem_hazard_ = tracker;
    }

    // Test hooks. Unit tests exercise WarpScheduler without a real opcoll /
    // execution-unit set, so they drive the issue scoreboard directly:
    //  - test_set_unit_busy arms a unit's structural-hazard countdown; the
    //    issue gate then blocks issue to that unit until it drains.
    //  - test_reserve_writeback_slot claims a writeback-bitmap entry at
    //    (bitmap_head_ + offset), so the gate refuses a fixed-latency op whose
    //    predicted writeback cycle collides with the reservation.
    // The hooks write to the staged slot only. The required setup order is:
    //   1) f.scheduler->seed_next();       // copies committed -> staged
    //   2) f.scheduler->test_set_unit_busy(...);   // overwrites staged
    //   3) f.scheduler->evaluate();        // mutates staged in place
    // Calling seed_next() AFTER a hook would clobber the armed value (seed
    // copies committed -> staged).
    void test_set_unit_busy(ExecUnit unit, uint32_t cycles) {
        unit_busy_.next_mut()[exec_unit_index(unit)] = cycles;
    }
    void test_reserve_writeback_slot(ExecUnit unit, uint32_t offset) {
        writeback_bitmap_.next_mut()[bitmap_slot(offset)] = unit;
    }

    // REGISTERED scheduler->opcoll output. current_output() returns the
    // committed slot; the OperandCollector pulls it at the top of its
    // evaluate(). evaluate() continues to write next_output_.
    const std::optional<IssueOutput>& current_output() const { return output_.current(); }
    const std::array<SchedulerIssueOutcome, MAX_WARPS>& current_diagnostics() const {
        return diagnostics_.current();
    }
    // Committed per-warp barrier-arrival bitmask (bit w set => warp w is parked
    // at the barrier awaiting release). Exposed for the cycle-trace snapshot and
    // for tests that assert arrival/release behavior.
    const std::array<bool, MAX_WARPS>& current_barrier_arrived() const {
        return barrier_arrived_.current();
    }
    // Committed per-warp GRID-barrier arrival bitmask (spec sec 4.9.1). The
    // peer of current_barrier_arrived() on the plane the scheduler does not
    // release itself.
    const std::array<bool, MAX_WARPS>& current_gbar_arrived() const {
        return gbar_arrived_.current();
    }
    // True when this SM has reached the grid barrier: at least one warp is
    // resident and every resident warp has arrived. A fully retired SM answers
    // false — it has left the grid join rather than reached it, and the
    // completion predicate speaks for it instead. Reads committed state, so a
    // caller between ticks sees the just-latched arrivals.
    bool current_gbar_all_arrived() const;

    // Grant this SM its grid-barrier release: clear every warp's arrival bit in
    // one step and count the release. Called between ticks (never from inside
    // an evaluate sweep), so BOTH register slots are cleared — the next tick's
    // seed would otherwise copy the stale committed value back over the staged
    // one, and the round-robin scan reads the staged slot.
    void release_gbarrier();

    // DIV issue->accept->busy-observable travel window, in cycles.
    //
    // DIVIDE is variable-latency, so the scheduler cannot predict its drain
    // with a compile-time countdown; instead it polls the divide unit's
    // backward busy wire (current_busy()). But that wire is not yet observable
    // for the first few cycles after issue, while the op travels the
    // REGISTERED forward edges scheduler->opcoll->unit. Derivation (issue at
    // cycle N):
    //   N   : scheduler issues; writes next_output_, committed end of N.
    //   N+1 : opcoll pulls scheduler.current_output(); committed end of N+1.
    //   N+2 : divide_unit pulls opcoll.current_output(), calls accept(),
    //         sets busy_.set_next(true); committed end of N+2.
    //   N+3 : busy_.current() is finally observable true -> the busy gate
    //         takes over.
    // So the busy wire is blind during N+1 and N+2 (two cycles). The
    // unit_busy_[DIVIDE] countdown is decremented at the top of each
    // evaluate() before the gate check, so arming it to TRAVEL at issue makes
    // the gate see TRAVEL-1 at N+1, TRAVEL-2 at N+2, TRAVEL-3 at N+3. We need
    // it >0 at N+1 and N+2 (block) and <=0 at N+3 (hand off to the busy
    // gate): TRAVEL>=3 and TRAVEL<=3 => TRAVEL == 3. This is the exact value;
    // it is also the safe value (a smaller window would let a second DIV
    // reach the single-slot unit before busy is observable, clobbering an
    // in-flight result).
    static constexpr uint32_t kDivideTravelWindow = 3;

    // Cycles from a TMEMRD's ISSUE to the cycle it actually reads TMEM: the
    // two REGISTERED forward edges issue -> operand collect -> the ALU's
    // first execute stage EX0 (spec sec 7.1 pins the TMEM read to the execute
    // stage; the row must stand by the EX3 resolve). The lookahead
    // the parity issue gate projects onto the orchestrator's accumulate-read
    // schedule.
    static constexpr uint32_t kTmemrdExecuteLookahead = 2;

private:
    bool is_scoreboard_clear(WarpId warp, const DecodedInstruction& d) const;
    static SchedulerIssueOutcome unit_busy_outcome(ExecUnit unit);

    // Common tail shared by every issue-consumed arm (BARRIER, GBARRIER, TWAIT,
    // TMEMBASE, INVALID, EBREAK): pop the buffer, record the issue outcome in
    // the committed diagnostics, and count the issue. The per-arm
    // func_model_.execute() call stays at the call site (it is unconditional
    // for most arms but guarded by is_warp_active() for INVALID). Called only
    // from evaluate(), which early-returns on a stalled cycle, so the Stats
    // increments here are safe outside commit() (the documented scheduler
    // exception to the Stats-in-commit rule).
    void issue_consumed(WarpId warp, const DecodedInstruction& d,
                        SchedulerIssueOutcome outcome = SchedulerIssueOutcome::ISSUED);

    // Bin one issuing instruction into the issue-time mix histograms. Called
    // from every path that increments total_instructions_issued, so the two
    // stay in step by construction.
    void count_issue_mix(const DecodedInstruction& d);
    uint32_t issue_to_writeback_offset(ExecUnit unit) const;
    size_t bitmap_slot(uint32_t offset) const;

    // Observation-only TMEM bookkeeping for an instruction that is issuing
    // THIS cycle. Records the row set of a TMMA/TMEMLD/TMEMZ into the hazard
    // tracker and, for a TMEMRD, checks its row against the issuing warp's own
    // pending set. Affects no issue decision and no Reg -- see
    // set_tmem_hazard_tracker(). Throws std::runtime_error on a detected
    // hazard when tmemrd_hazard_fatal_ is set.
    void observe_tmem_hazard(WarpId warp, const DecodedInstruction& d, uint32_t pc);

    // The TMEM row a TMEM-touching instruction of `warp` resolves to: wrap
    // (TMEMBASE + imm12) to 12 bits ONCE (spec sec 2.2 / 7.1). Reads the base
    // from the functional model rather than a shadow copy so the scheduler
    // cannot drift from the base actually latched -- TMEMBASE is
    // issue-consumed and at most one instruction issues per cycle, so the base
    // seen during the eligibility scan is the one this instruction's execute
    // will use. Shared by the TMEMRD parity issue gate and the observation-only
    // hazard checker so the two cannot disagree about which row is meant.
    uint32_t resolved_tmem_row(WarpId warp, const DecodedInstruction& d) const;

    uint32_t num_warps_;                 // config
    WarpState* warps_;                   // config (back-pointer)
    FunctionalModel& func_model_;        // config (back-pointer)
    Stats& stats_;                       // config (back-pointer)
    uint32_t multiply_pipeline_stages_;  // config
    uint32_t num_multiply_lanes_;        // config
    uint32_t num_sfu_lanes_;             // config

    // Wired by TimingModel via set_dependencies(). Tests that only construct
    // a WarpScheduler may leave these null (no scoreboard/branch hazard;
    // the LDST FIFO gate treats an absent ldst_ as an empty FIFO).
    Scoreboard* scoreboard_ = nullptr;              // back-pointer
    BranchShadowTracker* branch_tracker_ = nullptr; // back-pointer
    LdStUnit* ldst_ = nullptr;                      // back-pointer
    // Wired via set_writeback_arbiter(). Null in unit tests => no writeback
    // stall ever (evaluate() never early-returns, commit() never gates).
    WritebackArbiter* wb_arbiter_ = nullptr;        // back-pointer
    // Per-warp LSU-outstanding budget (SimConfig::gather_entries, spec sec
    // 4.3): a warp may not issue a global memory op while it already has this
    // many entries outstanding in the LSU. Zero disables the gate; TimingModel
    // always wires the configured value.
    uint32_t gather_entries_ = 0;  // config
    // Wired via set_divide_unit(). Null in unit tests => the DIV busy term is
    // false (the travel-window countdown alone gates DIV issue).
    DivideUnit* divide_unit_ = nullptr;             // back-pointer
    // Wired via set_tensor_unit(). Null in unit tests => the tensor FIFO gate
    // treats the FIFO as empty/never-full.
    TensorUnit* tensor_unit_ = nullptr;              // back-pointer
    // Wired via set_copy_engine(). Null in unit tests => the copy FIFO gate
    // treats the FIFO as empty/never-full.
    CopyEngine* copy_engine_ = nullptr;              // back-pointer
    // Wired via set_shared_mem_unit(). Null in unit tests => (with
    // smem_wb_offset_ = 0) the reserved-writeback path is disabled.
    const SharedMemoryUnit* smem_unit_ = nullptr;    // back-pointer
    // Fast-path SHLD schedule constants (set_smem_wb_offset). 0 disables the
    // reserved-writeback path.
    uint32_t smem_wb_offset_ = 0;   // config
    uint32_t smem_pop_offset_ = 0;  // config

    // True iff this candidate is a shared load the scheduler can put on the
    // reserved-writeback fast path this cycle: the path is empty, or every
    // in-flight shared op is a reserved load whose schedule frees the unit
    // by this load's pop cycle. Reads only staged (.next()) scheduler state
    // and the unit's REGISTERED completion count, so the scan gate and the
    // completion-side reservation agree within one evaluate().
    bool smem_reservable(const DecodedInstruction& d, bool writes_back) const;
    // Wired via set_panic_issue_inhibit(). COMBINATIONAL-backward Wire owned by
    // TimingModel: driven at top-of-tick when a fault is observed and the panic
    // FSM is triggered, read at the top of evaluate() to suppress this cycle's
    // issue (defect D2). Null in unit tests => never inhibited.
    const Wire<bool>* panic_issue_inhibit_ = nullptr;  // back-pointer
    // This cycle's sample of the arbiter's REGISTERED writeback stall, taken
    // ONCE at the top of evaluate() (spec sec 4.7). Both the evaluate-time
    // early return and the commit() self-gate read this sample rather than the
    // arbiter, so neither phase depends on the arbiter's sweep position.
    Wire<bool> frozen_this_cycle_;
    // Wired via set_tmem_hazard_tracker(). Observation-only checker, never a
    // timing input. Null in unit tests => no tracking, no checking.
    TmemHazardTracker* tmem_hazard_ = nullptr;         // back-pointer
    // SimConfig::tmemrd_hazard_fatal: turn a detected hazard from a counted
    // event into an immediate std::runtime_error. TRUE by default -- with no
    // TMEMRD issue gate in hardware (spec sec 4.3), a pending-row read is a
    // software-contract violation that corrupts silently on RTL, so the
    // development simulator fails loudly. Set false only to measure.
    const bool tmemrd_hazard_fatal_;  // config

    // ---- Issue scoreboard --------------------------------------------------
    // Every cross-cycle register is a Reg<T>. The in-place-mutated
    // countdowns and bookkeeping below use `next_mut()` to apply the
    // top-of-evaluate mutation (decrement, advance, reserve) and `next()` to
    // read back the post-mutation value during the same evaluate() — which
    // is what every issue gate does (e.g. `if (unit_busy_[i] > 0)` is read
    // AFTER the top-of-evaluate `unit_busy_[i]--`). seed_all() at the top
    // of the tick copies current -> next so the in-place mutation is
    // applied to a freshly-seeded value, then commit_all() at end-of-cycle
    // latches the result; on a writeback-stall cycle the early-returned
    // evaluate() does not mutate next and the gated commit_all() does not
    // flip, so the cycle is genuinely frozen.

    // Round-robin warp pointer. Advances one slot per non-frozen cycle at the
    // end of evaluate(); the issue scan begins at (rr_pointer + i) % num_warps.
    Reg<uint32_t> rr_pointer_;

    // Per-unit structural-hazard countdown. Set to the unit's iteration
    // latency when an op is issued to it; decremented once per non-frozen
    // cycle at the top of evaluate(); issue to that unit is blocked while > 0.
    // The fully-pipelined ALU has latency 0 and is never armed.
    // MULTIPLY uses this countdown with the runtime drain spacing
    // multiply_iteration_latency_ below: its num_multiply_lanes-wide front
    // end holds one op while the warp drains through in
    // ceil(WARP_SIZE / lanes) groups, so consecutive MULTIPLY issues must be
    // spaced by the group count — the same single-front-end-slot shape as
    // LDST addr-gen.
    // SFU likewise uses this countdown with its runtime occupancy
    // sfu_iteration_latency_ below (compute_sfu_occupancy(num_sfu_lanes)): its
    // single busy slot holds one op for the whole per-warp occupancy, so
    // consecutive SFU issues are spaced by that. Its slot in the compile-time
    // kUnitIterationLatency table is 0.
    // DIVIDE has a data-dependent compute latency and is NOT armed from
    // kUnitIterationLatency (its slot there is 0); instead this slot models
    // the short issue->accept->busy-observable TRAVEL window
    // (kDivideTravelWindow), after which the gate hands off to the
    // divide unit's backward busy signal (divide_unit_->current_busy(),
    // full occupancy). The divide's writeback-port hazard is the
    // bitmap reservation, not this countdown.
    // LDST also uses this countdown: although LDST has no fixed compile-time
    // latency (its addr-gen latency is the runtime ldst_iteration_latency_
    // below), its address-generation stage holds exactly one op at a time —
    // LdStUnit::accept() unconditionally overwrites next_pending_entry_, so
    // issuing a second LDST op before the first leaves addr-gen would clobber
    // an in-flight op. The countdown spaces consecutive LDST issues by the
    // addr-gen latency to prevent that — the FIFO-occupancy gate alone
    // models FIFO capacity, not the single addr-gen slot.
    Reg<std::array<uint32_t, kExecUnitCount>> unit_busy_;

    // LDST address-generation iteration latency, ceil(WARP_SIZE /
    // num_ldst_units). Captured from the wired LdSt unit in set_dependencies()
    // because it is a runtime-configured value (unlike DIVIDE whose structural
    // hazard is the backward busy wire, not a compile-time countdown). 0 when no
    // LdSt unit is wired (unit-test default) — LDST issue then has no addr-gen
    // structural gate, matching the empty-FIFO default.
    uint32_t ldst_iteration_latency_ = 0;  // config

    // MULTIPLY issue-spacing countdown value,
    // compute_multiply_drain_groups(num_multiply_lanes) — runtime-configured
    // like ldst_iteration_latency_, but derivable at construction (no unit
    // back-pointer needed). 1 when the unit is warp-wide (lanes == 32), which
    // arms a countdown that expires before the next cycle's gate — i.e. no
    // effective input gate, matching a fully-pipelined unit.
    uint32_t multiply_iteration_latency_ = 1;  // config

    // SFU issue-spacing / busy-occupancy countdown value,
    // compute_sfu_occupancy(num_sfu_lanes) — runtime-configured like
    // multiply_iteration_latency_, derivable at construction. The SFU's single
    // busy slot holds one op for its whole per-warp occupancy, so consecutive
    // SFU issues must be spaced by this many cycles (the same single-slot shape
    // as MULTIPLY / LDST addr-gen). 24 at the default 2 lanes.
    uint32_t sfu_iteration_latency_ = 1;  // config

    // Writeback-slot bitmap — the binding fixed-latency writeback schedule. A
    // circular array sized from the configured fixed-latency offsets; each
    // occupied entry marks a near-future cycle on which a fixed-latency
    // writeback is already promised. An issue reserves the entry at
    // (bitmap_head_ + offset); the gate refuses any fixed-latency op whose
    // predicted writeback cycle is already claimed. bitmap_head_ advances one
    // slot per non-frozen cycle.
    Reg<std::vector<std::optional<ExecUnit>>> writeback_bitmap_;
    Reg<uint32_t> bitmap_head_;

    // No writeback-bitmap slot for TENSOR ops at all: TMMA/TMEMLD/TMEMZ are
    // entirely off-arbiter (spec sec 4.6.1, 4.7) -- the tensor orchestrator is
    // the sole TMEM writer and writes it directly, so there is nothing to
    // reserve here. Their only issue-side backpressure is the tensor-FIFO
    // occupancy gate below (tensor_issued_total_); their completion ordering
    // is guaranteed by the orchestrator's single FIFO, so no scoreboard
    // ordering among themselves is needed either (spec sec 8) -- the TWAIT
    // gate is the only reader of the outstanding-tensor counter (see the
    // TWAIT issue-consumed path; TMEMRD has no gate of its own).

    // Global-path occupancy accounting: a scheduler-side monotonic count of
    // GLOBAL ops ever issued to LDST (shared-memory ops count on
    // smem_issued_total_ below instead, spec sec 4.3). The in-transit
    // population is the difference
    // (ldst_issued_total_ - ldst_->current_fifo_total_pushes()), the latter
    // counting global pushes only.
    //
    // Wrapped as Reg<uint32_t>. Both the in-flight-gate read at evaluate()
    // and the issue-time increment live inside the same evaluate() — the
    // read uses .next() (intra-stage staged self-read; the scheduler is the
    // sole producer), and the increment uses set_next(next() + 1). On a
    // same-evaluate sequence "read → issue → write", .next() naturally
    // returns the staged value (post any earlier same-tick increment), so
    // an issue this cycle counts
    // against the cap — exactly the pre-wrap semantics. commit_all() latches
    // it at end of tick along with the other registered fields; reset_all()
    // clears both halves at panic-flush, lockstep with LdStUnit::reset()'s
    // fifo_total_pushes_ clear, so (issued - pushed) restarts at zero.
    Reg<uint32_t> ldst_issued_total_;

    // Tensor-FIFO occupancy accounting: a direct clone of ldst_issued_total_
    // above, for the tensor orchestrator's single FIFO (spec sec 4.3). The
    // in-transit population is (tensor_issued_total_ - tensor_unit_->
    // current_fifo_pushes()); adding the FIFO's current committed depth gives
    // the exact future occupancy the gate checks against tensor_fifo_depth.
    // This event-driven accounting subsumes the issue->FIFO travel window --
    // there is no separate countdown, and no unit_busy_[TENSOR] slot.
    Reg<uint64_t> tensor_issued_total_;

    // Copy-FIFO occupancy accounting: the exact twin of tensor_issued_total_
    // above, for the copy engine's single command FIFO (spec sec 4.3,
    // 4.6.2). The in-transit population is (copy_issued_total_ -
    // copy_engine_->current_fifo_pushes()); adding the FIFO's current
    // committed depth gives the exact future occupancy the gate checks
    // against copy_fifo_depth. CPASYNC has no unit_busy_[COPY] slot and no
    // writeback-bitmap reservation -- the engine is off-arbiter.
    Reg<uint64_t> copy_issued_total_;

    // Shared-path occupancy accounting: the twin of the counters above
    // against the SharedMemoryUnit's current_completions_total() (which
    // counts every completion event -- a consumed SHLD writeback, an
    // x0-drop, a finished SHST). The difference (smem_issued_total_ -
    // completions) is the shared path's whole population -- FIFO entries and
    // the op the unit is serving alike -- and serves two gates (spec sec
    // 4.3): the shared-FIFO occupancy gate compares it against the shared
    // FIFO's capacity, and the SHLD reserved-writeback gate's path-empty
    // test is its zero check (the precondition for the fast-path distance
    // smem_wb_offset_ to be exact). Counts every SHLD/SHST issue (stores and
    // x0 loads occupy the single-in-flight unit even though they never
    // reserve).
    Reg<uint64_t> smem_issued_total_;

    // Logical (non-frozen) cycle counter for the SHLD reserved-writeback
    // deadline stamp. Incremented once per evaluate() that passes the
    // writeback-stall early-return; commit() is gated on the same stall, so
    // the count advances exactly on non-frozen cycles -- in lockstep with the
    // SharedMemoryUnit's own logical clock (which is freeze-exempt in its
    // datapath but gates this counter on the same arbiter stall wire), so a
    // deadline stamped here compares meaningfully there.
    Reg<uint64_t> logical_cycle_;

    // Pipelined-reservation predictor. smem_pred_free_ is the logical cycle
    // the LAST reserved shared load releases the unit (its writeback-consume
    // cycle); the unit can pop a successor from the next cycle on. Valid
    // (smem_pred_valid_) only while every op in the shared path is a
    // reserved load running on schedule -- issuing any unreserved shared op
    // (an SHST, an occupied-path SHLD) invalidates it, and it re-arms when
    // the path fully drains (issued == completions) or on the next
    // successful reservation. A load reserved off a stale prediction (a
    // predecessor slipped on a bank conflict) simply completes late and
    // falls back to the preempting drain -- the predictor affects only
    // whether a reservation is attempted, never correctness.
    Reg<uint64_t> smem_pred_free_;
    Reg<bool> smem_pred_valid_;

    Reg<std::optional<IssueOutput>> output_;
    Reg<std::array<SchedulerIssueOutcome, MAX_WARPS>> diagnostics_;

    // Per-warp barrier-arrival bitmask. Bit w is set when warp w issues a
    // BARRIER and is parked awaiting release; cleared for all warps atomically
    // on the release broadcast (when every resident warp has arrived). Read in
    // the round-robin scan to skip parked warps and at top-of-evaluate to
    // compute the release. Registered like the issue scoreboard: mutated via
    // next_mut(), latched by commit_all(); on a writeback-stall cycle evaluate()
    // early-returns (no mutation) and commit() is gated (no flip), so it freezes
    // in lockstep. std::array<bool> default-constructs all-false, so reset_all()
    // re-zeroes both slots without an explicit initialize().
    Reg<std::array<bool, MAX_WARPS>> barrier_arrived_;

    // Per-warp GRID-barrier arrival bitmask (spec sec 4.9.1). Set when warp w
    // issues a GBARRIER and parks; the scheduler NEVER clears it on its own —
    // release_gbarrier() is driven from outside the SM once every SM in the
    // launch is ready. That is the whole difference from barrier_arrived_:
    // same registered shape, same scan gate, a different release authority.
    Reg<std::array<bool, MAX_WARPS>> gbar_arrived_;
};

} // namespace gpu_sim
