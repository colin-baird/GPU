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

// One queued TMEM-writing op (TMMA.LO/HI, TMEMLD, TMEMZ) in the orchestrator FIFO
// (spec sec 4.6.1), copied from the DispatchInput at accept(). The functional model has
// already applied the op's effect at issue (spec sec 2.2); this unit schedules only.
struct TensorOp {
    InstructionType type = InstructionType::INVALID;
    uint32_t warp_id = 0;
    // Raw imm12 row literal, for trace/debug only; effective_row is the row the op uses.
    uint16_t tmem_row = 0;
    // Issue-time-resolved row, (tmem_base[warp] + imm12) & 0xFFF (spec sec 2.2), resolved
    // at issue so a later TMEMBASE cannot rebind a queued op. For a TMMA, the first of the
    // array_dim consecutive accumulate rows.
    uint16_t effective_row = 0;
    bool tmma_hi = false;
    uint32_t pc = 0;
    uint32_t raw_instruction = 0;
    uint64_t issue_cycle = 0;
    // SMEM operand bases: TMMA sets both (activation, weight), TMEMLD a_base only, TMEMZ
    // neither. They set the fill's addresses and length, never the array's cadence.
    uint32_t a_base = 0;
    uint32_t b_base = 0;
};

// Operand-contract check of one SMEM-reading tensor op against the staging fill (spec sec
// 4.6.1). C1, every operand base bank-row aligned, is the architectural rule; the
// functional model enforces it at issue as PANIC_TENSOR_OPERAND_ALIGN. C3 verifies that one
// aligned fill read touches each bank once. C2 (A/B contention) cannot occur because the
// fill reads A and B on separate cycles, so interstream_violation and conflict_cycles are
// never set. A pure function of bases and geometry; bank arithmetic is bank_conflict_degree().
struct StreamBankAnalysis {
    bool align_violation = false;        // C1
    bool interstream_violation = false;  // C2
    bool intrastream_violation = false;  // C3
    // Bank-conflict degree of one aligned fill read (1 == conflict-free), as for SHLD/SHST.
    uint32_t worst_degree = 1;
    // Always 0: a fill cannot serialize on the banks.
    uint64_t conflict_cycles = 0;

    bool any_violation() const {
        return align_violation || interstream_violation || intrastream_violation;
    }
};

StreamBankAnalysis analyze_stream_banks(InstructionType type, uint32_t a_base,
                                        uint32_t b_base, uint32_t array_dim,
                                        uint32_t num_banks);

// The tensor orchestrator (TENSOR unit, spec sec 4.6.1; rtl/core/tensor_*.sv): one FIFO of
// TMEM-writing ops from every warp, the operand staging buffer, and an occupancy model of
// the streamer and array. Off-arbiter: it writes TMEM directly (spec sec 4.7). Ops start in
// FIFO order; completions retire through the FIFO head, at most one per cycle, and drive the
// backward per-warp outstanding-tensor decrement (spec sec 4.3, 7.1, 8). The staging fill
// reads aligned bank rows, B tile then A tile, and a TMMA starts only once both operands are
// resident, so a slow fill delays a tile start and never interrupts one; the streamer
// requests the scratchpad only for fills and TMEMLD bursts (spec sec 5.7).
// Schedule times are absolute cycles of logical_cycle_, which holds on a writeback-stall
// frozen cycle. evaluate() re-runs identically on a frozen cycle, so Stats and logical-time
// trace records are applied only by an unfrozen commit(). Any peer pointer may be null.
class TensorUnit : public ExecutionUnit, public RegisteredStage {
public:
    // `num_banks` is SimConfig::shared_mem_banks (spec sec 5.7): the fill width, one word
    // per bank per read.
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

    // Any queued or in-flight op: scheduled_ is a prefix of fifo_, so fifo_ covers both.
    bool current_busy() const override { return !fifo_.current_empty(); }

    void seed_next() override { seed_all(); }
    void evaluate() override;
    void commit() override;
    void reset() override;

    // Off-arbiter (spec sec 4.6.1, 4.7); consume_result() asserts.
    bool current_has_result() const override { return false; }
    WritebackEntry consume_result() override;
    ExecUnit get_type() const override { return ExecUnit::TENSOR; }

    void accept(const DispatchInput& input, uint64_t cycle);

    // Committed staging-buffer occupancy in tile-pair slots (spec sec 4.6.1); tests only.
    uint32_t current_stage_slots() const;
    uint32_t current_stage_capacity() const { return stage_pair_slots_; }

    // Peer back-pointers, wired by TimingModel.
    void set_operand_collector(OperandCollector* opcoll) { opcoll_ = opcoll; }
    void set_writeback_arbiter(WritebackArbiter* arbiter) { wb_arbiter_ = arbiter; }
    void set_sim_cycle(const uint64_t* cycle) { sim_cycle_ = cycle; }
    // Target of the outstanding-tensor decrement commit() drives on each completion.
    void set_scoreboard(Scoreboard* scoreboard) { scoreboard_ = scoreboard; }
    // The grant is staged only while its current_stream_port_busy() reads false (spec
    // sec 5.7).
    void set_shared_memory_unit(const SharedMemoryUnit* shared_mem_unit) {
        shared_mem_unit_ = shared_mem_unit;
    }
    // Observation only: commit() retires the completing op's rows from the hazard checker
    // on the same event as the outstanding-tensor decrement.
    void set_tmem_hazard_tracker(TmemHazardTracker* tracker) {
        tmem_hazard_ = tracker;
    }
    // Observation only: evaluate() stages boundary records; an unfrozen commit() flushes
    // them and a frozen one records a STALL instead.
    void set_boundary_trace(TensorBoundaryTraceWriter* trace) {
        boundary_trace_ = trace;
    }

    // REGISTERED reads for the scheduler's tensor-FIFO occupancy gate (spec sec 4.3): the
    // committed depth, and a monotonic push count the scheduler subtracts from its issued
    // total to get the ops in flight toward the FIFO.
    uint32_t current_fifo_size() const {
        return static_cast<uint32_t>(fifo_.current_size());
    }
    uint64_t current_fifo_pushes() const { return fifo_pushes_total_.current(); }
    uint32_t current_fifo_capacity() const { return fifo_depth_; }

    // REGISTERED SMEM-streamer ownership grant (spec sec 5.7): the scratchpad read ports
    // under dual-port banks, the whole port under single-port banks.
    bool current_smem_owned() const { return smem_owned_.current(); }

    // COMBINATIONAL backward acquire wire (spec sec 5.7): asserted on the cycle the grant is
    // staged. SharedMemoryUnit's idle-pop gate ORs it with current_smem_owned(), so a
    // same-cycle tie goes to the streamer; this unit evaluates before SharedMemoryUnit.
    bool next_smem_acquire() const { return smem_acquire_.value(); }

    // REGISTERED status read for the scheduler's TMEMRD row-parity issue gate (spec sec
    // 4.3, 7.1): true iff a TMMA accumulate read of parity `row_parity` is active
    // `cycles_ahead` cycles after this tick's logical cycle (the scheduler passes
    // WarpScheduler::kTmemrdExecuteLookahead). A pure query over committed state.
    bool current_tmemrd_port_conflict(uint32_t row_parity, uint32_t cycles_ahead) const;

private:
    // A scheduled, not yet completed op: its completion cycle and type. Entry i of
    // scheduled_ is entry i of fifo_.
    struct ScheduledEntry {
        uint64_t completion_cycle = 0;
        InstructionType type = InstructionType::INVALID;
    };

    // One FIFO entry's operand-staging state (spec sec 4.6.1). Pushed on the cycle k the
    // fill is decided; its bank-row reads occupy k+1 .. k+fetch_cycles.
    struct FillEntry {
        // Earliest cycle the op may start: compute_stage_fill_ready() for a TMMA, 0 (no
        // constraint) for TMEMLD/TMEMZ.
        uint64_t ready_cycle = 0;
        // Last bank-row read cycle; 0 for a non-fetching entry (the clock starts at 1).
        uint64_t fill_end_cycle = 0;
        // Bank-row fetch cycles this fill consumed (0 for TMEMLD/TMEMZ).
        uint32_t fetch_cycles = 0;
        // TMMA only: holds a staging pair slot from the fill decision to its stream's end.
        bool occupies_slot = false;
    };

    // A TMEM accumulate write presented at a queried cycle (the array->TMEM edge), for the
    // boundary capture.
    struct TmemWriteEvent {
        bool valid = false;
        uint32_t row = 0;
        bool half = false;
        bool last = false;
    };

    // An aligned bank-row read the staging fill presents at a queried cycle, for the
    // boundary capture.
    struct FillReadEvent {
        bool valid = false;
        uint32_t address = 0;
    };

    // A completion evaluate() found; commit() delivers the decrement and pops the FIFOs.
    struct CompletionRequest {
        bool valid = false;
        uint32_t warp_id = 0;
        InstructionType type = InstructionType::INVALID;
    };

    static bool needs_smem(InstructionType type) {
        return type == InstructionType::TMMA ||
               type == InstructionType::TMEM_LOAD;
    }

    // Only TMMA feeds the array; TMEMLD's burst lands straight in TMEM and TMEMZ reads no
    // SMEM.
    static bool uses_stage_buffer(InstructionType type) {
        return type == InstructionType::TMMA;
    }

    // Earliest cycle `type` may start (TMMA weight-stream start, TMEMLD/TMEMZ execute)
    // behind the last scheduled entry: the ordering rule of spec sec 4.6.1.
    uint64_t compute_pipeline_earliest(InstructionType type, uint64_t now) const;
    // Completion cycle for an op of `type` whose start event is `start`.
    uint64_t compute_completion(InstructionType type, uint64_t start) const;
    // Aligned bank-row reads in a TMEMLD's 32-word burst, one per cycle: 128 B /
    // (num_banks * 4 B), 2 at the 16-bank default (spec sec 2.2.1, 4.6.1).
    uint32_t tmemld_burst_cycles() const;
    // In-array latency, input to output row, at the array's port (spec sec 4.6.1).
    uint64_t array_latency() const;
    // TMMA completion offset from its weight-stream start S; every back-derivation of S
    // from a completion cycle uses it.
    uint64_t tmma_completion_offset() const;
    // Row parity of the TMEM accumulate read active at cycle `t`, or nullopt if none.
    std::optional<uint32_t> accumulate_read_parity(uint64_t t) const;
    // The TMEM accumulate write presented at cycle `t`, or an invalid record.
    TmemWriteEvent compute_tmem_write(uint64_t t) const;
    // The ownership request at cycle `now` (spec sec 5.7): (a) a TMEMLD burst in flight or
    // next to schedule, (b) a fill reading this cycle, or (c) a fill that could be decided
    // this cycle but for the grant. A streaming TMMA reads the buffer and needs no grant.
    bool compute_needs_smem_request(uint64_t now) const;

    // ---- Operand staging buffer helpers (spec sec 4.6.1) ----------------
    // Aligned bank-row reads one tile based at `base` spans: 4 for an aligned 256-B tile
    // at the 16-bank default.
    uint32_t compute_tile_fetches(uint32_t base) const;
    // Read cycles one TMMA's fill costs: B tile's reads then A tile's, never concurrent.
    uint32_t compute_stage_fetch_cycles(uint32_t a_base, uint32_t b_base) const;
    // The read one fill entry presents at cycle `t`, or an invalid record; `op` is the
    // index-aligned FIFO entry carrying the bases.
    FillReadEvent fill_read_at(const FillEntry& fill, const TensorOp& op,
                               uint64_t t) const;
    // The read the fill engine presents at cycle `t`, or an invalid record. Committed state
    // suffices because a fill's first read follows its decision; fills never overlap.
    FillReadEvent compute_fill_read(uint64_t t) const;
    // Staging pair slots occupied at cycle `now`: fill decided, operand stream not ended.
    uint32_t compute_stage_slots_in_use(uint64_t now) const;
    // True if the next unfilled entry's fill may be decided at `now`, ignoring the SMEM
    // grant (the caller applies it to fetching entries only).
    bool compute_stage_fill_startable(uint64_t now) const;
    // Earliest weight-stream start of a TMMA whose fill is decided at `decide`.
    uint64_t compute_stage_fill_ready(uint64_t decide,
                                      uint32_t fetch_cycles) const;

    bool step_smem_grant(uint64_t now);
    std::optional<FillEntry> decide_fill(uint64_t now);
    void schedule_next(uint64_t now, const std::optional<FillEntry>& staged_fill);
    void detect_completion(uint64_t now);
    void capture_smem_handshake(uint64_t now, bool needs_smem_now) const;
    void capture_smem_reads(uint64_t now) const;
    void capture_tmem_write(uint64_t now) const;
    void capture_completion(uint64_t now, const TensorOp& done) const;

    uint32_t array_dim_;   // config (tensor_array_dim)
    uint32_t mac_pipeline_depth_;  // config (tensor_mac_pipeline_depth)
    uint32_t array_input_stage_depth_;  // config (tensor_array_input_stage_depth)
    uint32_t rmw_pipeline_depth_;  // config (tmem_rmw_pipeline_depth)
    uint32_t stage_readout_depth_;  // config (tensor_stage_readout_depth)
    uint32_t fifo_depth_;  // config (tensor_fifo_depth)
    Stats& stats_;         // back-pointer
    uint32_t num_banks_;   // config (shared_mem_banks)
    uint32_t stage_pair_slots_;  // config (tensor_stage_pair_slots)

    // The orchestrator FIFO: every queued TMEM-writing op, in arrival order.
    RegFifo<TensorOp> fifo_;
    // Schedules for the started prefix of fifo_; pops with fifo_.
    RegFifo<ScheduledEntry> scheduled_;
    // Staging state for the prefix of fifo_ whose fill is decided; a superset prefix of
    // scheduled_, popped with the other two.
    RegFifo<FillEntry> filled_;
    // Monotonic committed push count, read through current_fifo_pushes().
    Reg<uint64_t> fifo_pushes_total_;
    // Logical clock: advances once per unfrozen cycle.
    Reg<uint64_t> logical_cycle_;
    // SMEM-streamer ownership grant (current_smem_owned()).
    Reg<bool> smem_owned_;
    // Set once the pending completion has delivered its decrement. The decrement fires on
    // the completion cycle even when frozen (spec sec 4.6.1, 8), so this latch commits on
    // frozen cycles too and stops each re-evaluation re-delivering it; the next unfrozen
    // commit() consumes the completion and re-arms it.
    Reg<bool> completion_counted_;

    // Per-cycle Wires, driven in evaluate() and consumed by commit().
    // The arbiter's REGISTERED writeback stall, sampled once at the top of evaluate() (spec
    // sec 4.7); commit() gates on this sample.
    Wire<bool> frozen_this_cycle_;
    Wire<bool> accepted_this_cycle_;
    Wire<bool> tile_active_this_cycle_;
    Wire<CompletionRequest> next_completion_;
    // A staging fill decided this cycle, for Stats.
    struct FillRecord {
        bool valid = false;
        uint32_t fetch_cycles = 0;
    };
    Wire<FillRecord> stage_fill_this_cycle_;
    // The next op was otherwise startable but its operands were not yet resident.
    Wire<bool> stage_start_stalled_;
    // Drives next_smem_acquire().
    Wire<bool> smem_acquire_;
    // Operand-contract analysis of an SMEM-reading op scheduled this cycle, for Stats.
    struct ScheduledAnalysis {
        bool valid = false;
        StreamBankAnalysis analysis;
        // Carried for the one-shot diagnostic only.
        InstructionType type = InstructionType::INVALID;
        uint32_t warp_id = 0;
        uint32_t pc = 0;
        uint32_t a_base = 0;
        uint32_t b_base = 0;
    };
    Wire<ScheduledAnalysis> scheduled_analysis_;

    // Latches the run's first operand-contract violation, which commit() also prints to
    // stderr because benches that print their own summaries never show the counters. Not
    // clocked state: no timing decision reads it.
    bool violation_reported_ = false;  // sim-instrumentation

    OperandCollector* opcoll_ = nullptr;             // back-pointer
    WritebackArbiter* wb_arbiter_ = nullptr;         // back-pointer
    const uint64_t* sim_cycle_ = nullptr;            // back-pointer
    Scoreboard* scoreboard_ = nullptr;               // back-pointer
    const SharedMemoryUnit* shared_mem_unit_ = nullptr; // back-pointer
    TmemHazardTracker* tmem_hazard_ = nullptr;          // back-pointer
    TensorBoundaryTraceWriter* boundary_trace_ = nullptr;  // back-pointer
};

} // namespace gpu_sim
