#pragma once

#include "gpu_sim/timing/execution_unit.h"
#include "gpu_sim/timing/operand_collector.h"
#include "gpu_sim/timing/reg.h"
#include "gpu_sim/stats.h"
#include <cstdint>
#include <optional>

namespace gpu_sim {

class WritebackArbiter;
class Scoreboard;
class SharedMemoryUnit;
class TmemHazardTracker;
class TensorBoundaryTraceWriter;

// One queued TMEM-writing op (TMMA.LO/HI, TMEMLD, TMEMZ) inside the tensor
// orchestrator's single FIFO (spec sec 4.6.1). Every field is copied from the
// dispatched DecodedInstruction/DispatchInput at accept() time; the
// functional model has already computed the architectural effect at issue
// (spec sec 2.2) -- this unit only schedules stream slots and completion
// events, never per-PE state.
struct TensorOp {
    InstructionType type = InstructionType::INVALID;
    uint32_t warp_id = 0;
    // Raw decoded immediate (the imm12 row literal), carried for trace/debug
    // only -- it is never consumed behaviorally by this unit. The resolved
    // row lives in effective_row below; resolving rows at FIFO-drain time
    // would mis-bind a since-rebased TMEMBASE against ops still queued ahead
    // of it, which is why the RESOLVED value is the one an RTL translation of
    // this FIFO entry must carry.
    uint16_t tmem_row = 0;
    // The issue-time-resolved TMEM row this op targets, (tmem_base[warp] +
    // imm12) & 0xFFF (spec sec 2.2), copied from the functional model's
    // TraceEvent capture (trace_event.h tensor_row). This is the row the
    // FIFO's TMEM writes actually target, and for a TMMA it is the FIRST of
    // the array_dim consecutive rows the drain accumulates into -- which is
    // what makes the accumulate-read PARITY schedule (spec sec 4.3, 7.1)
    // computable from committed FIFO state alone.
    uint16_t effective_row = 0;
    bool tmma_hi = false;
    uint32_t pc = 0;
    uint32_t raw_instruction = 0;
    uint64_t issue_cycle = 0;
    // SMEM operand bases, copied from the functional model's TraceEvent
    // capture (trace_event.h tensor_a_base/tensor_b_base). Consumed by the
    // operand staging buffer (fetch count per tile) and by the streamer bank
    // model below. They do NOT affect the array's own cadence or completion
    // formula (spec sec 4.6.1) -- only which addresses the fill that precedes
    // the stream reads. TMMA sets both (activation,
    // weight); TMEMLD sets a_base only; TMEMZ neither.
    uint32_t a_base = 0;
    uint32_t b_base = 0;
};

// ---------------------------------------------------------------------------
// SMEM streamer bank model -- OBSERVATION-ONLY CENSUS of the C1-C3 operand
// clauses (C1 is the one architecturally enforced contract; C2/C3 are
// structurally discharged by the staging buffer, spec sec 4.6.1, and are
// counted here purely as a diagnostic).
//
// Under the operand staging buffer (below), the architectural contract is
// the single C1 bank-row-alignment rule (enforced at issue as
// PANIC_TENSOR_OPERAND_ALIGN, spec sec 4.6.1): the array is fed from the
// buffer, the buffer is filled with full-width aligned bank-row reads fetching
// A and B on SEPARATE cycles, so C2 (inter-stream contention) is structurally
// impossible and C3 is automatic for the aligned fill. This model
// deliberately KEEPS computing the pre-staging-buffer stream window's
// C1/C2/C3 census so the tensor_stream_* counters stay comparable over time;
// only C1 is architecture.
//
// The orchestrator's streamer reads one tile row (array_dim bytes) per cycle
// per stream: the weight stream over relative cycles [0, array_dim), the
// activation stream over [1, array_dim] (it starts one cycle later, spec sec
// 4.6.1). With the scratchpad's `bank = (byte_addr >> 2) & (banks - 1)` map
// (spec sec 5.7) each such row read presents array_dim/4 words to the banks.
//
// The three census clauses this reports on (C1 is the enforced contract;
// C2/C3 are diagnostics, see above):
//   C1  both operand bases are tile-row aligned;
//   C2  the weight and activation streams never contend for a bank in the
//       same cycle (inter-stream);
//   C3  one stream's own words in a cycle occupy distinct banks
//       (intra-stream) -- automatic for a contiguous aligned row read, and a
//       real obligation only once tile rows are stored non-contiguously.
//
// A PURE function of the op's operand bases and the machine geometry, holding
// no simulation state, so the timing model, a unit test, and (later) an
// issue-time fault check all share one implementation and cannot drift -- the
// same single-source-of-truth discipline as bank_conflict_degree() itself,
// which this delegates the actual bank arithmetic to.
struct StreamBankAnalysis {
    bool align_violation = false;        // C1
    bool interstream_violation = false;  // C2
    bool intrastream_violation = false;  // C3
    // Worst per-cycle bank-conflict degree over the modelled stream window
    // (1 == conflict-free). Degree is the max distinct words mapping to any
    // one bank, broadcast-merged, exactly as for SHLD/SHST.
    uint32_t worst_degree = 1;
    // Sum of (degree - 1) over the modelled cycles: the serialization the
    // banks would impose if the streamer could stall. It cannot -- a
    // weight-stationary systolic array on a fixed cadence has no backpressure
    // path once a tile's stream starts, so a bank conflict must be an
    // issue-time fault rather than a stall -- so this is a diagnostic
    // magnitude, never a timing input.
    uint64_t conflict_cycles = 0;

    bool any_violation() const {
        return align_violation || interstream_violation || intrastream_violation;
    }
};

StreamBankAnalysis analyze_stream_banks(InstructionType type, uint32_t a_base,
                                        uint32_t b_base, uint32_t array_dim,
                                        uint32_t num_banks);

// The tensor orchestrator (TENSOR unit): a FIFO + occupancy-modelled
// streamer/array. Off-arbiter -- see execution_unit.h's kIssueToWritebackOffset
// TENSOR entry and spec sec 4.6.1/4.7. Ops start in FIFO order; completions
// are strictly serialized through the FIFO head (at most one per cycle) and
// drive a backward per-warp outstanding-tensor-counter decrement (spec sec
// 4.3, 7.1, 8) -- modelled on DivideUnit's next_drain_ / the load gather
// buffer's next_release_.
//
// Between the scratchpad and the array sits the SM-global OPERAND STAGING
// BUFFER (spec sec 4.6.1). It decouples the two in three ways:
//   * the streamer fills it with full-width aligned bank-row reads (one
//     word per bank -- conflict-free by construction), never the 16-B/cycle
//     dribble the array consumes;
//   * A and B are fetched on SEPARATE cycles -- the fill walks the B tile's
//     bank rows first, then the A tile's, ascending within each phase -- so
//     the two operand streams can never contend for a bank with each other;
//   * a TMMA's weight stream may only BEGIN once both operands are fully
//     resident (a start gate). The array is never stalled mid-tile, which is
//     what preserves the fixed-cadence property a systolic array requires --
//     a slow fill delays a tile START, it never interrupts a tile.
// The buffer therefore collapses the streamer's SMEM read-port ownership
// window from the whole 16-cycle tile period down to the fill window
// (8 cycles at the default geometry, every tile).
class TensorUnit : public ExecutionUnit, public RegisteredStage {
public:
    // `num_banks` is the scratchpad bank count (SimConfig::shared_mem_banks,
    // spec sec 5.7). It sets the staging buffer's fill width (one word per
    // bank per cycle) and is also read by the streamer bank model, which is
    // pure observation and feeds nothing back into scheduling.
    TensorUnit(uint32_t array_dim, uint32_t fifo_depth, Stats& stats,
               uint32_t num_banks, uint32_t stage_pair_slots = 2,
               uint32_t mac_pipeline_depth = 3,
               uint32_t rmw_pipeline_depth = 3,
               uint32_t array_input_stage_depth = 1,
               uint32_t stage_readout_depth = 3)
        : array_dim_(array_dim), mac_pipeline_depth_(mac_pipeline_depth),
          array_input_stage_depth_(array_input_stage_depth),
          rmw_pipeline_depth_(rmw_pipeline_depth),
          stage_readout_depth_(stage_readout_depth),
          fifo_depth_(fifo_depth), stats_(stats),
          num_banks_(num_banks), stage_pair_slots_(stage_pair_slots) {
        register_state(&fifo_, &scheduled_, &filled_, &fifo_pushes_total_,
                       &logical_cycle_, &smem_owned_, &completion_counted_);
    }

    // Pipeline-drain query (panic-drain / pipeline_drained()): any queued or
    // in-flight (scheduled-but-not-completed) op. Every scheduled entry is a
    // prefix of fifo_ by construction (scheduling proceeds strictly in FIFO
    // order), so "fifo_ non-empty" alone covers both.
    bool current_busy() const override { return !fifo_.current_empty(); }

    void seed_next() override { seed_all(); }
    void evaluate() override;
    void commit() override;
    void reset() override;

    // TENSOR never presents at the writeback arbiter -- it is the sole TMEM
    // writer and writes TMEM directly (spec sec 4.6.1, 4.7, 7.1).
    bool current_has_result() const override { return false; }
    WritebackEntry consume_result() override;
    ExecUnit get_type() const override { return ExecUnit::TENSOR; }

    void accept(const DispatchInput& input, uint64_t cycle);

    // REGISTERED accessor for the staging buffer's committed occupancy, in
    // tile-pair slots (spec sec 4.6.1). Read by tests only -- no pipeline
    // stage consumes it.
    uint32_t current_stage_slots() const;
    uint32_t current_stage_capacity() const { return stage_pair_slots_; }

    // Nullptr-tolerant back-pointers, wired by TimingModel.
    void set_operand_collector(OperandCollector* opcoll) { opcoll_ = opcoll; }
    void set_writeback_arbiter(WritebackArbiter* arbiter) { wb_arbiter_ = arbiter; }
    void set_sim_cycle(const uint64_t* cycle) { sim_cycle_ = cycle; }
    // Backward completion wire target: TensorUnit::commit() calls
    // scoreboard_->decrement_outstanding_tensor(warp) when a completion
    // fires. nullptr-tolerant for unit tests that only want FIFO/timing
    // behavior without a live scoreboard.
    void set_scoreboard(Scoreboard* scoreboard) { scoreboard_ = scoreboard; }
    // REGISTERED backward read of the SharedMemoryUnit's committed
    // stream-port-busy state (spec sec 5.7): the streamer may only assert
    // the SMEM-ownership grant once the SharedMemoryUnit reports
    // current_stream_port_busy() == false -- an in-flight occupant of the
    // port(s) the streamer needs (a load, under dual-port banks; any access,
    // under single-port banks) must finish draining first. An in-flight
    // SHST under dual-port banks does not delay the grant.
    void set_shared_memory_unit(const SharedMemoryUnit* shared_mem_unit) {
        shared_mem_unit_ = shared_mem_unit;
    }
    // Wire the same-warp TMEMRD hazard checker. PURE SIMULATOR
    // INSTRUMENTATION (tmem_hazard_tracker.h) -- no Reg/Wire, no REGISTERED or
    // COMBINATIONAL edge, no timing effect. commit() retires the completing
    // op's row set from the tracker on exactly the event that drives the
    // scoreboard's backward outstanding-tensor decrement, so the two stay in
    // lockstep. nullptr-tolerant for unit tests.
    void set_tmem_hazard_tracker(TmemHazardTracker* tracker) {
        tmem_hazard_ = tracker;
    }
    // Wire the boundary-capture trace writer (tensor_boundary_trace.h). PURE
    // SIMULATOR INSTRUMENTATION -- no Reg/Wire, no modelled edge, no timing
    // effect. evaluate() STAGES records into the writer and commit() flushes
    // them, but only past the freeze gate: a frozen cycle drops its
    // staged records (its identical re-evaluation re-stages them) and records
    // the frozen REAL cycle instead, which is what makes the capture
    // freeze-idempotent. nullptr-tolerant -- with no writer wired every hook
    // is a null check.
    void set_boundary_trace(TensorBoundaryTraceWriter* trace) {
        boundary_trace_ = trace;
    }

    // REGISTERED accessors for the scheduler's FIFO-occupancy gate (the LDST
    // gate clone, spec sec 4.3). current_fifo_size() is the committed queue
    // depth; current_fifo_pushes() is a monotonic committed push counter
    // mirroring LdStUnit::current_fifo_total_pushes() -- the scheduler
    // computes in-flight = tensor_issued_total_ - current_fifo_pushes().
    uint32_t current_fifo_size() const {
        return static_cast<uint32_t>(fifo_.current_size());
    }
    uint64_t current_fifo_pushes() const { return fifo_pushes_total_.current(); }
    uint32_t current_fifo_capacity() const { return fifo_depth_; }

    // REGISTERED grant Reg for the SMEM-streamer ownership handshake (spec
    // sec 5.7): true once the streamer holds the scratchpad read ports
    // (dual-port banks) or the whole port (single-port banks). Consumed by
    // SharedMemoryUnit::evaluate() before popping a new SHLD -- and, under
    // single-port banks, any entry -- from shared_mem_fifo_.
    bool current_smem_owned() const { return smem_owned_.current(); }

    // COMBINATIONAL backward acquire wire (spec sec 5.7): asserted during
    // evaluate() on the cycle the streamer STAGES the ownership grant
    // (smem_owned_ commits at end of this cycle). SharedMemoryUnit's
    // idle-pop gate ORs this with current_smem_owned() so both sides cannot
    // claim the read ports in the same cycle: without it, the
    // SharedMemoryUnit could pop a new SHLD in the very cycle the streamer
    // observes the ports free and stages the grant -- next cycle both would
    // occupy the read ports. Requires TensorUnit::evaluate() to run BEFORE
    // SharedMemoryUnit::evaluate() in the sweep (backward producer before
    // consumer). Tie goes to the streamer, matching its absolute priority.
    // A SHST popping on the acquisition cycle is legal under dual-port
    // banks (write ports are outside the grant).
    bool next_smem_acquire() const { return smem_acquire_.value(); }

    // REGISTERED status read for the scheduler's TMEMRD parity issue gate
    // (spec sec 4.3, 7.1). TMEM is banked into two row-PARITY slices, and the
    // TMMA accumulate is a read-modify-write: for each of the array_dim output
    // rows leaving the array (one per cycle, consecutive rows) the old-value
    // read is issued the cycle the row exits and the accumulated write is
    // presented rmw_pipeline_depth_ cycles later. That read owns its parity's
    // read port for that cycle, so a TMEMRD landing on the SAME parity in the
    // same cycle would lose the arbitration.
    //
    // `cycles_ahead` is how far in the future the asking stage will perform its
    // TMEM read: the scheduler passes 2, because a TMEMRD reads TMEM in its
    // EXECUTE stage, two REGISTERED edges after issue (issue -> operand
    // collect -> ALU execute, spec sec 7.1). Returns true iff an accumulate
    // read of the same row parity is active at that cycle -- i.e. the candidate
    // must be held out of issue this cycle. Pure query over COMMITTED state
    // (no Reg/Wire is touched), so the caller may run before this unit's
    // evaluate() in the sweep.
    bool current_tmemrd_port_conflict(uint32_t row_parity, uint32_t cycles_ahead) const;

private:
    // One in-flight (scheduled but not yet completed) op's computed
    // absolute-logical-cycle completion time, plus its type (needed to
    // re-derive the weight-start / SMEM window and to classify the
    // completion for stats). A prefix of fifo_'s committed deque, in the
    // same order -- scheduled_.current_front() always corresponds to
    // fifo_.current_front().
    struct ScheduledEntry {
        uint64_t completion_cycle = 0;
        InstructionType type = InstructionType::INVALID;
    };

    // One FIFO entry's operand-staging state (spec sec 4.6.1). Pushed the
    // cycle the fill is DECIDED -- so filled_ is a prefix of fifo_ that
    // extends AHEAD of scheduled_, which is exactly the prefetch distance the
    // double buffer buys. Popped in lockstep with fifo_/scheduled_ at
    // completion, so index i of all three refers to the same op.
    //
    // The decision and the reads it authorizes are one cycle apart (spec sec
    // 4.6.1's decide/act split): the entry is pushed at the DECIDE cycle k and
    // its bank-row reads occupy k+1 .. k+fetch_cycles.
    struct FillEntry {
        // Earliest absolute logical cycle the op may START. For a TMMA this
        // is one past the last bank-row fetch (operands fully resident), or
        // later still if the residency lookahead clamps (a fill shorter than
        // the read-out depth). For TMEMLD/TMEMZ, which do not use the staging
        // buffer, it is 0 (no constraint) -- their own ordering rules gate
        // them instead.
        uint64_t ready_cycle = 0;
        // Last bank-row fetch cycle of this fill; 0 for a non-fetching entry.
        // The logical clock starts at 1 (evaluate() pre-increments), so 0 is
        // unambiguously "never busy".
        uint64_t fill_end_cycle = 0;
        // Bank-row fetch cycles this fill consumed (0 for TMEMLD/TMEMZ).
        uint32_t fetch_cycles = 0;
        // True iff the entry holds a staging pair slot (TMMA only). The slot
        // is held from fill start until the operand stream ends.
        bool occupies_slot = false;
    };

    // One TMEM accumulate write PRESENTED at a queried logical cycle -- the
    // array->TMEM edge, observed for the boundary capture. Derived the same
    // way accumulate_read_parity() derives the read side: a pure function of
    // committed FIFO/schedule state, offset from the op's completion cycle.
    struct TmemWriteEvent {
        bool valid = false;
        uint32_t row = 0;
        bool half = false;
        bool last = false;
    };

    // One aligned bank-row read the operand staging fill PRESENTS at a queried
    // logical cycle -- the fill half of the streamer's SMEM read port activity,
    // observed for the boundary capture. Derived the same way
    // compute_tmem_write() derives the array->TMEM edge: a pure function of the
    // fill window the FillEntry already carries plus the op's operand bases.
    struct FillReadEvent {
        bool valid = false;
        uint32_t address = 0;
    };

    // REGISTERED completion-decrement request. commit() applies it: pops
    // both fifo_ and scheduled_ (in lockstep) and drives the scoreboard's
    // backward decrement wire. Mirrors DivideUnit::next_drain_ /
    // LoadGatherBufferFile::next_release_ -- an intra-class signal whose
    // producer (evaluate()) and consumer (commit()) both run within one
    // tick. Not a Reg (no committed twin); reset at commit().
    struct CompletionRequest {
        bool valid = false;
        uint32_t warp_id = 0;
        InstructionType type = InstructionType::INVALID;
    };

    static bool needs_smem(InstructionType type) {
        return type == InstructionType::TMMA ||
               type == InstructionType::TMEM_LOAD;
    }

    // Only TMMA feeds the array and therefore only TMMA passes through the
    // operand staging buffer. TMEMLD's 32-word burst is already a single
    // full-bandwidth bank-row read landing straight in TMEM, and TMEMZ reads
    // no SMEM at all.
    static bool uses_stage_buffer(InstructionType type) {
        return type == InstructionType::TMMA;
    }

    // Earliest absolute logical cycle at which `type` may begin its
    // start-event (weight_start for TMMA; the single execute cycle for
    // TMEMLD/TMEMZ), given the most recently scheduled entry (if any).
    // Pure function of committed schedule state -- see the derivation in
    // tensor_unit.cpp (spec sec 4.6.1's pinned timing constants).
    uint64_t compute_pipeline_earliest(InstructionType type, uint64_t now) const;
    // Completion cycle for an op of `type` whose start event is `start`.
    uint64_t compute_completion(InstructionType type, uint64_t start) const;
    // Aligned bank-row reads a TMEMLD's 32-word burst spans: one cycle per
    // row, 128 B / (num_banks * 4 B) -- 1 at 32 banks, 2 at the 16-bank
    // default (spec sec 2.2.1; the move-offset derivation in tensor_unit.cpp).
    uint32_t tmemld_burst_cycles() const;
    // In-array latency measured at the array's PORT: the beat-bus input stage,
    // then the 2*array_dim nearest-neighbor hops of the standard column-flow
    // dataflow, plus the rigid per-PE MAC pipeline depth.
    uint64_t array_latency() const;
    // TMMA completion offset from its weight-stream start S (the single
    // constant every back-derivation of S from a completion cycle uses).
    uint64_t tmma_completion_offset() const;
    // Row parity of the TMEM accumulate read active at absolute logical cycle
    // `t`, or nullopt if no in-flight TMMA's drain reads TMEM that cycle.
    // Pure function of committed FIFO/schedule state -- see the window
    // derivation in tensor_unit.cpp.
    std::optional<uint32_t> accumulate_read_parity(uint64_t t) const;
    // The TMEM accumulate write presented at absolute logical cycle `t`, or an
    // invalid record if no in-flight TMMA's drain writes TMEM that cycle. The
    // write side of the same window accumulate_read_parity() reads.
    TmemWriteEvent compute_tmem_write(uint64_t t) const;
    // True if the streamer needs the scratchpad read ports at logical cycle
    // `now`. Drives the ownership request (spec sec 5.7). With the operand
    // staging buffer the window is the FILL window, not the stream window:
    //   (a) a TMEMLD burst in flight or next to schedule (its single
    //       full-bandwidth SMEM cycle is its execute cycle);
    //   (b) a staging fill in progress this cycle;
    //   (c) a staging fill that could start this cycle but for the grant.
    // A TMMA that is STREAMING holds no grant -- it reads the buffer, not the
    // scratchpad.
    bool compute_needs_smem_request(uint64_t now) const;

    // ---- Operand staging buffer helpers (spec sec 4.6.1) ----------------
    // Aligned bank-row reads one tile based at `base` spans -- 2 for a
    // bank-row-aligned 256-B tile at the default geometry.
    uint32_t compute_tile_fetches(uint32_t base) const;
    // Bank-row fetch cycles one TMMA's fill costs: its B tile's reads plus its
    // A tile's, every fill. A and B are fetched on SEPARATE cycles, B's rows
    // first (spec sec 4.6.1).
    uint32_t compute_stage_fetch_cycles(uint32_t a_base, uint32_t b_base) const;
    // The bank-row read one fill entry presents at absolute logical cycle `t`,
    // or an invalid record if that entry is not reading that cycle. `op` is the
    // index-aligned FIFO entry the fill belongs to (it carries the bases).
    FillReadEvent fill_read_at(const FillEntry& fill, const TensorOp& op,
                               uint64_t t) const;
    // The bank-row read the staging fill engine presents at absolute logical
    // cycle `t`, or an invalid record if no fill reads that cycle. Pure query
    // over the COMMITTED filled_/fifo_ prefixes alone: under the decide/act
    // split a fill's first read lands the cycle AFTER its entry is staged, by
    // which time the entry is committed. Fills never overlap (a new one is
    // decided no earlier than the previous fill's last read cycle, so its own
    // first read is strictly after it), so at most one record exists per cycle.
    FillReadEvent compute_fill_read(uint64_t t) const;
    // Staging pair slots occupied at logical cycle `now`: every entry whose
    // fill has started and whose operand stream has not yet ended.
    uint32_t compute_stage_slots_in_use(uint64_t now) const;
    // True if the next not-yet-filled FIFO entry may have its fill DECIDED at
    // `now`, ignoring the SMEM grant (which the caller applies for fetching
    // entries only, so the grant request can be derived from this).
    bool compute_stage_fill_startable(uint64_t now) const;
    // Earliest absolute logical cycle a TMMA whose fill is decided at `decide`
    // may start its weight stream: the residency lookahead's own arithmetic.
    uint64_t compute_stage_fill_ready(uint64_t decide,
                                      uint32_t fetch_cycles) const;

    uint32_t array_dim_;   // config (tensor_array_dim)
    uint32_t mac_pipeline_depth_;  // config (tensor_mac_pipeline_depth)
    uint32_t array_input_stage_depth_;  // config (tensor_array_input_stage_depth)
    uint32_t rmw_pipeline_depth_;  // config (tmem_rmw_pipeline_depth)
    uint32_t stage_readout_depth_;  // config (tensor_stage_readout_depth)
    uint32_t fifo_depth_;  // config (tensor_fifo_depth)
    Stats& stats_;         // back-pointer
    uint32_t num_banks_;   // config (shared_mem_banks); fill width + bank model
    uint32_t stage_pair_slots_;  // config (tensor_stage_pair_slots)

    // The orchestrator FIFO: every queued TMEM-writing op from every warp,
    // in arrival order. Entirely owned by this unit (unlike the cross-stage
    // addr_gen_fifo_/shared_mem_fifo_ pair) -- enrolled via register_state()
    // so it freezes with the rest of the unit on a frozen cycle.
    RegFifo<TensorOp> fifo_;
    // Parallel FIFO of computed schedules for the (in-order) prefix of fifo_
    // that has already started. Pops in lockstep with fifo_ (same
    // completion event); pushes independently as later entries get
    // scheduled.
    RegFifo<ScheduledEntry> scheduled_;
    // Parallel FIFO of operand-staging state for the prefix of fifo_ whose
    // fill has already STARTED. A superset prefix of scheduled_ (an entry is
    // filled before it streams), popped in lockstep with the other two.
    RegFifo<FillEntry> filled_;
    // Monotonic committed push count (scheduler in-flight accounting reads
    // it via current_fifo_pushes()).
    Reg<uint64_t> fifo_pushes_total_;
    // Logical clock: incremented once per unfrozen evaluate(); commit()
    // holds on a frozen cycle (mirrors DivideUnit::logical_cycle_), so
    // absolute schedule times stay aligned with the frozen bitmap.
    Reg<uint64_t> logical_cycle_;
    // SMEM-streamer read-port ownership grant (spec sec 5.7; covers the
    // whole port under single-port banks). One cycle to acquire, one cycle
    // to release -- the same double-buffered Reg shape as every other
    // cross-stage grant.
    Reg<bool> smem_owned_;
    // "This cycle's completion has already delivered its outstanding-tensor
    // decrement." The decrement is OUTSIDE the freeze (spec sec
    // 4.6.1, 8): it fires on the cycle the completion occurs, frozen or not.
    // evaluate() is ungated, so it re-derives the same completion on every
    // frozen re-evaluation of the same logical cycle; this latch is the one
    // piece of unit state that must escape the freeze, so that "regardless of
    // the stall" does not become "once per stalled cycle". Set by the delivering
    // commit() (and latched there even on a frozen cycle, ahead of the
    // early return); re-armed by the first non-frozen commit(), which is the one
    // that consumes the completion and pops the FIFOs.
    Reg<bool> completion_counted_;

    // Per-cycle scratch flags / requests, consumed and reset at commit().
    // This cycle's sample of the arbiter's REGISTERED writeback stall, taken
    // ONCE at the top of evaluate() (spec sec 4.7); commit() self-gates on it
    // rather than reading the arbiter, so this stage's commit is
    // order-independent.
    Wire<bool> frozen_this_cycle_;
    Wire<bool> accepted_this_cycle_;
    Wire<bool> tile_active_this_cycle_;
    Wire<CompletionRequest> next_completion_;
    // A staging fill STARTED this cycle, staged for commit() to fold into
    // Stats. Rides a Wire for the same reason scheduled_analysis_ does: a
    // writeback-stall-frozen commit() early-returns and the next cycle
    // re-evaluates identically, so counting at evaluate() time would
    // double-count every stalled cycle.
    struct FillRecord {
        bool valid = false;
        uint32_t fetch_cycles = 0;
    };
    Wire<FillRecord> stage_fill_this_cycle_;
    // The next op to start was otherwise eligible but its operands were not
    // yet resident -- the start gate's cost, counted once per stalled cycle.
    Wire<bool> stage_start_stalled_;
    // Same-cycle ownership-acquire signal (see next_smem_acquire()). Reset
    // at the top of evaluate(), driven when the grant is staged.
    Wire<bool> smem_acquire_;
    // Streamer bank analysis for an op scheduled THIS cycle, staged in
    // evaluate() and folded into Stats by commit(). It rides a Wire rather
    // than being counted inline for the same reason accepted_this_cycle_
    // does: commit() early-returns on a writeback stall, discarding the
    // staged schedule push, and the next cycle re-evaluates identically --
    // counting at evaluate() time would double-count every stalled cycle.
    struct ScheduledAnalysis {
        bool valid = false;
        StreamBankAnalysis analysis;
        // Carried for the one-shot diagnostic below, not for accounting.
        InstructionType type = InstructionType::INVALID;
        uint32_t warp_id = 0;
        uint32_t pc = 0;
        uint32_t a_base = 0;
        uint32_t b_base = 0;
    };
    Wire<ScheduledAnalysis> scheduled_analysis_;

    // One-shot latch for the first operand-contract violation of a run. The
    // counters alone are invisible to the benches that print their own
    // summaries rather than Stats::print_summary (attention_head, the gpt2
    // chain), so the first violation also announces itself on stderr with the
    // offending bases -- otherwise a violating kernel would look identical to
    // a conforming one in those runs. Silent when the run is clean, so a
    // conforming suite's output is byte-for-byte unchanged. Per-unit (not
    // process-global) state, so each run reports independently.
    // Not clocked state: a pure diagnostic latch, never read by any timing
    // decision and deliberately NOT double-buffered (a re-evaluated stalled
    // cycle must not re-print).
    bool violation_reported_ = false;  // sim-instrumentation

    // Nullptr-tolerant back-pointers.
    OperandCollector* opcoll_ = nullptr;             // back-pointer
    WritebackArbiter* wb_arbiter_ = nullptr;         // back-pointer
    const uint64_t* sim_cycle_ = nullptr;            // back-pointer
    Scoreboard* scoreboard_ = nullptr;               // back-pointer
    const SharedMemoryUnit* shared_mem_unit_ = nullptr; // back-pointer
    // Wired via set_tmem_hazard_tracker(). Observation-only; retired from in
    // commit() next to the outstanding-tensor decrement.
    TmemHazardTracker* tmem_hazard_ = nullptr;          // back-pointer
    // Wired via set_boundary_trace(). Observation-only; staged from
    // evaluate() and flushed by commit() past the writeback-stall gate.
    TensorBoundaryTraceWriter* boundary_trace_ = nullptr;  // back-pointer
};

} // namespace gpu_sim
