#pragma once

#include "gpu_sim/config.h"
#include "gpu_sim/stats.h"
#include "gpu_sim/functional/functional_model.h"
#include "gpu_sim/timing/branch_predictor.h"
#include "gpu_sim/timing/warp_state.h"
#include "gpu_sim/timing/scoreboard.h"
#include "gpu_sim/timing/branch_shadow_tracker.h"
#include "gpu_sim/timing/fetch_stage.h"
#include "gpu_sim/timing/decode_stage.h"
#include "gpu_sim/timing/warp_scheduler.h"
#include "gpu_sim/timing/operand_collector.h"
#include "gpu_sim/timing/alu_unit.h"
#include "gpu_sim/timing/multiply_unit.h"
#include "gpu_sim/timing/tensor_unit.h"
#include "gpu_sim/timing/copy_engine.h"
#include "gpu_sim/timing/divide_unit.h"
#include "gpu_sim/timing/sfu_unit.h"
#include "gpu_sim/timing/ldst_unit.h"
#include "gpu_sim/timing/shared_memory_unit.h"
#include "gpu_sim/timing/writeback_arbiter.h"
#include "gpu_sim/timing/memory_interface.h"
#include "gpu_sim/timing/dramsim3_memory.h"
#include "gpu_sim/timing/mem_port_splitter.h"
#include "gpu_sim/timing/cache.h"
#include "gpu_sim/timing/coalescing_unit.h"
#include "gpu_sim/timing/copy_boundary_trace.h"
#include "gpu_sim/timing/gbar_sync_node.h"
#include "gpu_sim/timing/issue_boundary_trace.h"
#include "gpu_sim/timing/ideal_ldst_path.h"
#include "gpu_sim/timing/load_gather_buffer.h"
#include "gpu_sim/timing/memory_boundary_trace.h"
#include "gpu_sim/timing/panic_controller.h"
#include "gpu_sim/timing/tmem_hazard_tracker.h"
#include "gpu_sim/timing/tensor_boundary_trace.h"
#include "gpu_sim/timing/timing_trace.h"
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace gpu_sim {

// An entry of tick()'s sweep arrays (timing_model.cpp).
enum class TickStage : uint8_t;

// One SM's cycle-accurate timing model (spec sec 4; RTL rtl/core/sm_top.sv). It owns every
// pipeline stage, the cross-stage FIFOs and Wires between them, and the SM's memory port (or
// borrows one). tick() seeds, evaluates back-to-front and commits every stage once per cycle
// (resources/timing_discipline.md); while the panic controller is active it runs the panic
// drain branch instead (spec sec 4.8). Every Wire owned here is driven and read within one
// tick and cleared before the next. The boundary-trace sinks (null unless their flag is
// set) and the TMEM hazard tracker are observation-only: no seed/commit, on no modeled edge,
// back-pointed into the stages that produce their events.
class TimingModel {
public:
    TimingModel(const SimConfig& config, FunctionalModel& func_model, Stats& stats,
                TimingTraceOptions trace_options = {});
    // The same model over an externally owned memory port (the multi-SM driver builds each
    // SM's port itself). The port must outlive the model; the model still owns the response
    // queues it wires into it. A null pointer builds the port from the configuration.
    TimingModel(const SimConfig& config, FunctionalModel& func_model, Stats& stats,
                ExternalMemoryInterface* external_memory,
                TimingTraceOptions trace_options = {});
    ~TimingModel();

    // Advance one cycle. Returns true if simulation should continue.
    bool tick();

    // Finished: every warp retired and the pipeline drained. CyclesExhausted: the max_cycles
    // budget, cumulative over every run() call, ran out.
    enum class RunStatus { Finished, CyclesExhausted };

    // Run to completion or to max_cycles. A lone SM plays its own sync node inside tick()
    // (spec sec 4.9.1); one inside the soc composition (soc_seam_applies() in mem_port_link.h)
    // runs as a one-SM MultiSmMachine and cycle_count() afterwards is the machine's count.
    // The multi-SM machine ticks SMs directly and does not call run() (multi_sm_machine.h).
    RunStatus run(uint64_t max_cycles = 0);

    // True when this SM may cross a grid barrier (spec sec 4.9.1): every resident warp has
    // arrived at its GBARRIER and the SM is drained (gbarrier_drained()).
    bool current_gbarrier_ready() const;
    // The two terms of that predicate on their own, for the composition's export face
    // (gbar_sync_node.h), which registers them one rank apart.
    bool current_gbarrier_all_arrived() const;
    bool current_gbarrier_drained() const { return gbarrier_drained(); }
    // Every warp of this SM retired — the sync node's drop-out plane.
    bool current_all_warps_inactive() const { return all_warps_done(); }
    // §6.5's DONE at the SM face: every warp retired and the pipeline drained. The port
    // seam's own idle (`current_port_idle()`) is the composition's term.
    bool current_sm_done() const { return all_warps_done() && pipeline_drained(); }

    // Grant this SM the grid-barrier release: clear its arrival plane and count the release.
    // Called between ticks by the owner of the grid join — the lockstep driver, or tick()
    // itself from the single-SM node.
    void release_gbarrier();
    // The single-SM composition's own sync node (nullptr at num_sms > 1,
    // where the lockstep machine owns the join).
    const GbarSyncNode* current_self_gbar_node() const { return self_node_.get(); }

    uint64_t cycle_count() const { return cycle_; }
    // Post-commit state of the most recently completed tick, built on first query when no
    // structured trace is running. nullopt only before the first tick.
    const std::optional<CycleTraceSnapshot>& current_cycle_snapshot() const;
    const std::optional<WritebackEntry>& current_committed_writeback() const {
        return wb_arbiter_->current_committed_entry();
    }

private:
    struct ActiveTraceSlice {
        bool valid = false;
        uint64_t start_cycle = 0;
        std::string key;
        std::string name;
        TraceArgs args;
    };

    bool pipeline_drained() const;
    bool execution_units_drained() const;
    // §4.9.1's drained term: §6.5's DONE predicate minus warp inactivity, the fixed-latency
    // execution units and the writeback port — i.e. the memory path, the scratchpad store
    // path, the copy engine and the tensor pipeline.
    bool gbarrier_drained() const;
    // A picked memory-class op not yet at its unit (act rank, issue face,
    // operand collector) -- the §4.9.1 drain term's in-transit half.
    bool memory_op_in_transit() const;
    // True iff every warp's outstanding-tensor counter (spec sec 4.3, 8) is zero. The tensor
    // FIFO alone is not proof of quiescence: its push lags issue by the issue->accept travel.
    bool tensor_counters_drained() const;
    // The copy-engine peer of tensor_counters_drained() (spec sec 4.6.2): every warp's
    // outstanding-copy counter is zero.
    bool copy_counters_drained() const;
    void discard_writeback_results();
    bool all_warps_done() const;
    // A sweep entry's step in one phase; an entry with none throws.
    void seed_stage(TickStage stage);
    void evaluate_stage(TickStage stage);
    void commit_stage(TickStage stage, bool frozen_tick);
    void compensate_panic_flush(bool frozen_tick);
    // Ungated commit of every cross-stage FIFO, run after the stages' own commits. No such
    // FIFO is enrolled in a stage's gated commit, so a frozen stage cannot block a pop.
    void commit_cross_stage_fifos();
    void initialize_trace_writer();
    void record_cycle_trace(bool panic_triggered);
    CycleTraceSnapshot build_cycle_snapshot() const;
    void emit_cycle_events(const CycleTraceSnapshot& snapshot, bool panic_triggered);
    void update_track_slice(ActiveTraceSlice& slice, int pid, int tid,
                            const std::string& key, const std::string& name,
                            const TraceArgs& args, uint64_t cycle);
    void flush_track_slice(ActiveTraceSlice& slice, int pid, int tid, uint64_t cycle);
    void finalize_trace();
    // run() for a lone SM inside the soc composition.
    RunStatus run_in_soc(uint64_t max_cycles);
    // The tail both run() paths share: the budget message and the trace's
    // finalization.
    RunStatus finish_run(bool exhausted, uint64_t max_cycles);

    SimConfig config_;
    FunctionalModel& func_model_;
    Stats& stats_;
    TimingTraceOptions trace_options_;

    // Per-warp PC, residency and instruction buffer; seeded and committed by tick().
    std::vector<WarpState> warps_;  // timing-naming-allow: container of state-holding sub-objects driven by TimingModel::tick()
    std::unique_ptr<BranchPredictor> branch_predictor_;

    // Pipeline components
    Scoreboard scoreboard_;
    BranchShadowTracker branch_tracker_;
    std::unique_ptr<FetchStage> fetch_;
    std::unique_ptr<DecodeStage> decode_;
    std::unique_ptr<WarpScheduler> scheduler_;
    std::unique_ptr<OperandCollector> opcoll_;

    // The single-SM grid-barrier join (spec sec 4.9.1), charged the same export-face, node
    // and pin ranks the lockstep machine charges. self_node_ exists only at num_sms <= 1
    // outside the soc composition; stepped at each tick's end, its grant consumed at the next top.
    GbarSmFace self_face_;
    std::unique_ptr<GbarSyncNode> self_node_;
    std::vector<GbarSyncNode::Inputs> self_node_inputs_ = std::vector<GbarSyncNode::Inputs>(1);  // timing-naming-allow: self_node_'s one-entry input vector, rewritten before each step
    void consume_self_gbar_release();
    void step_self_gbar_join();

    // Execution units
    std::unique_ptr<ALUUnit> alu_;
    std::unique_ptr<MultiplyUnit> mul_;
    // The tensor orchestrator (TMMA / TMEMLD / TMEMZ, spec sec 4.6.1): the sole TMEM writer,
    // off-arbiter (not a writeback-arbiter source).
    std::unique_ptr<TensorUnit> tensor_;
    // The asynchronous global->SMEM copy engine (CPASYNC, spec sec 4.6.2): an id-range client
    // of the shared memory transport (spec sec 5.3.4), off-arbiter like the tensor unit.
    std::unique_ptr<CopyEngine> copy_engine_;
    std::unique_ptr<DivideUnit> div_;
    std::unique_ptr<SfuUnit> sfu_;
    std::unique_ptr<LdStUnit> ldst_;
    // Scratchpad backend (spec sec 5.7): consumer of shared_mem_fifo_, and the second
    // LDST-typed writeback-arbiter source after the gather file.
    std::unique_ptr<SharedMemoryUnit> shared_mem_unit_;

    // Memory system. The port is either owned here or borrowed from the multi-SM driver;
    // every use goes through mem_if_.
    std::unique_ptr<ExternalMemoryInterface> owned_mem_if_;
    ExternalMemoryInterface* mem_if_ = nullptr;  // back-pointer: the SM's port, owned here or by the multi-SM driver
    std::unique_ptr<LoadGatherBufferFile> gather_file_;
    std::unique_ptr<L1Cache> cache_;
    std::unique_ptr<CoalescingUnit> coalescing_;
    // Idealized global load/store path (ideal_ldst_path.h): null unless
    // SimConfig::ideal_ldst_latency_cycles is non-zero; when present it takes
    // CoalescingUnit's sweep position and the coalescer never evaluates.
    std::unique_ptr<IdealLdstPath> ideal_ldst_;

    // Writeback
    std::unique_ptr<WritebackArbiter> wb_arbiter_;

    // Same-warp TMEMRD hazard checker, read by no timing decision: the scheduler records and
    // checks at issue, the tensor unit retires at completion.
    std::unique_ptr<TmemHazardTracker> tmem_hazard_;

    // Panic
    std::unique_ptr<PanicController> panic_;
    std::unique_ptr<ChromeTraceWriter> structured_trace_;
    // --tensor-boundary-trace sink; producer TensorUnit.
    std::unique_ptr<TensorBoundaryTraceWriter> tensor_boundary_trace_;
    // --memory-boundary-trace sink; producers reach it through the memory port. tick() opens
    // and closes its per-cycle staging window, fixing the intra-cycle record order.
    std::unique_ptr<MemoryBoundaryTraceWriter> memory_boundary_trace_;
    // --copy-boundary-trace sink; producer CopyEngine, which drives its staging window.
    std::unique_ptr<CopyBoundaryTraceWriter> copy_boundary_trace_;
    // --issue-boundary-trace sink; producers OperandCollector (ISSUE) and WritebackArbiter
    // (WB, WB_STALL), which owns the per-cycle staging window and flushes it.
    std::unique_ptr<IssueBoundaryTraceWriter> issue_boundary_trace_;

    // The simulated cycle number, incremented at the top of every tick; plain per the
    // sim-instrumentation taxonomy.
    uint64_t cycle_ = 0;  // sim-instrumentation
    // Panic flush request: driven at the top of the tick that triggers a functional panic,
    // consumed by the commit-phase flush cascade of the same tick.
    Wire<bool> pending_panic_flush_;
    // Panic issue inhibit: driven with pending_panic_flush_; WarpScheduler::evaluate() issues
    // nothing that tick, so no further instruction executes before the flush (spec sec 4.8).
    Wire<bool> panic_issue_inhibit_;
    // Per-warp ECALL deactivation request, driven by tick()'s ECALL-retirement step for the
    // retiring warp. Fetch registers it at its boundary (FetchStage::deact_q_, spec sec 4.2).
    Wire<std::array<bool, MAX_WARPS>> deactivation_request_;
    // Per-warp instruction-buffer flush request, driven by FetchStage::apply_redirect() on a
    // mispredict; applied by each warp's instr_buffer.commit() at the end of the tick.
    Wire<std::array<bool, MAX_WARPS>> instr_buffer_flush_request_;
    // Global addr-gen FIFO between LdStUnit (producer) and CoalescingUnit or IdealLdstPath
    // (consumer). Neither end is in the writeback freeze domain (spec sec 4.7).
    RegFifo<AddrGenFIFOEntry> addr_gen_fifo_;  // timing-naming-allow: cross-stage FIFO committed by commit_cross_stage_fifos() (dedicated ungated pass, distinct from any per-stage commit_all). The cross-stage role precludes enrollment in a stage's RegisteredStage; the dedicated pass is the lifecycle owner.
    // Shared-memory addr-gen FIFO between LdStUnit (producer) and SharedMemoryUnit (consumer).
    // The AGU holds one op at a time, so unit_busy_[LDST] spacing covers both push paths.
    RegFifo<AddrGenFIFOEntry> shared_mem_fifo_;  // timing-naming-allow: cross-stage FIFO; same ownership convention as addr_gen_fifo_.
    // Memory read responses and write acks, wired into the port by set_response_queues().
    // Consumers: L1Cache (both), CopyEngine (responses in its id range, spec sec 5.3.4).
    RegFifo<MemoryResponse> mem_responses_;  // timing-naming-allow: cross-stage FIFO; same ownership convention as addr_gen_fifo_.
    RegFifo<MemoryResponse> mem_write_acks_; // timing-naming-allow: cross-stage FIFO; same ownership convention as addr_gen_fifo_.
    // DRAMSim3 fabric-clock -> DRAM-clock request FIFO, one fabric cycle of CDC traversal.
    // Used only when the port is a single DRAMSim3Memory; otherwise its commit is a no-op.
    RegFifo<DRAMSim3PendingChunk> dramsim3_request_fifo_;  // timing-naming-allow: cross-stage CDC FIFO committed by commit_cross_stage_fifos(); dedicated ungated pass.
    // trace_enabled_: SimConfig::trace_enabled, the per-cycle text trace (trace_cycle()).
    // trace_metadata_written_: set once initialize_trace_writer() writes the track metadata.
    bool trace_enabled_ = false;            // config (write-once at init)
    bool trace_metadata_written_ = false;   // sim-instrumentation (per-run latch)
    // Cycle snapshot cache: built every tick while a structured trace runs, otherwise built
    // by the first current_cycle_snapshot() after a tick (cycle_snapshot_pending_ armed).
    // Both give the same payload: no state changes between a tick's end and the next tick.
    mutable std::optional<CycleTraceSnapshot> last_cycle_snapshot_;  // sim-instrumentation
    mutable bool cycle_snapshot_pending_ = false;                    // sim-instrumentation
    std::vector<ActiveTraceSlice> warp_trace_slices_;        // sim-instrumentation
    std::vector<ActiveTraceSlice> hardware_trace_slices_;    // sim-instrumentation

    void trace_cycle() const;
};

} // namespace gpu_sim
