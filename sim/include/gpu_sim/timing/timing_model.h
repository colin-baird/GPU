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

class TimingModel {
public:
    TimingModel(const SimConfig& config, FunctionalModel& func_model, Stats& stats,
                TimingTraceOptions trace_options = {});
    // The same model over an EXTERNALLY OWNED external-memory backend: the
    // multi-SM driver builds each SM's port (its splitter over its channel
    // backends) itself so the composition can read the seam's idle and, on
    // a shared memory fabric, wire several SMs' channels onto one fabric.
    // The backend must outlive the model; the model still owns the
    // cross-stage response queues it wires into it. A null pointer selects
    // the model's own backend from the configuration.
    TimingModel(const SimConfig& config, FunctionalModel& func_model, Stats& stats,
                ExternalMemoryInterface* external_memory,
                TimingTraceOptions trace_options = {});
    ~TimingModel();

    // Advance one cycle. Returns true if simulation should continue.
    bool tick();

    // Why run() gave the machine back.
    //   Finished          — every warp retired and the pipeline drained.
    //   GbarReady         — this SM has reached a grid barrier and drained
    //                       (spec sec 4.9.1); it stays parked until the caller
    //                       grants release_gbarrier() and calls run() again.
    //   CyclesExhausted   — the max_cycles budget ran out first.
    // The budget is cumulative over every run() call on one TimingModel, so an
    // SM rotated through many epochs is bounded by the same number a
    // single-epoch run is.
    enum class RunStatus { Finished, GbarReady, CyclesExhausted };

    // Run to completion, to a grid barrier, or to max_cycles. At num_sms <= 1
    // the SM is the whole machine and plays its own sync node inside tick()
    // (spec sec 4.9.1: the same GbarSmFace + GbarSyncNode ranks the lockstep
    // machine steps, reduced to one SM), so run() never returns GbarReady.
    // The multi-SM machine does not use run(): it ticks every SM in lockstep
    // (multi_sm_machine.h) and grants releases through its own node.
    // A lone SM that models one inside the soc composition (the F2 path,
    // soc_seam_applies() in mem_port_link.h) runs as a one-SM
    // MultiSmMachine instead: its join and its launch / DONE observation
    // cross the control-plane pipes, and cycle_count() afterwards is the
    // machine's count.
    RunStatus run(uint64_t max_cycles = 0);

    // True when this SM is ready to cross a grid barrier (spec sec 4.9.1):
    // every resident warp has arrived at its GBARRIER and the SM is drained
    // (the completion drain predicate, minus warp inactivity). All warps being
    // parked is what makes the drain reachable — no new work can issue.
    bool current_gbarrier_ready() const;
    // The two terms of that predicate on their own, for the composition's
    // export face (gbar_sync_node.h), which registers them one rank apart.
    bool current_gbarrier_all_arrived() const;
    bool current_gbarrier_drained() const { return gbarrier_drained(); }
    // Every warp of this SM retired — the sync node's drop-out plane.
    bool current_all_warps_inactive() const { return all_warps_done(); }
    // §6.5's DONE as the SM itself exports it: every warp retired and the
    // pipeline drained, the port read at its SM face (`is_idle()`). The port
    // seam's own idle (`current_port_idle()`) is the composition's term.
    bool current_sm_done() const { return all_warps_done() && pipeline_drained(); }

    // Grant this SM the grid-barrier release: clear its arrival plane and count
    // the release. Called between ticks by whoever owns the grid join — the
    // lockstep driver on the cycle the node's grant stands at the SM's pin,
    // or tick() itself from the single-SM node below.
    void release_gbarrier();
    // The single-SM composition's own sync node (nullptr at num_sms > 1,
    // where the lockstep machine owns the join).
    const GbarSyncNode* current_self_gbar_node() const { return self_node_.get(); }

    uint64_t cycle_count() const { return cycle_; }
    // Post-commit state of the most recently completed tick. Materialized on
    // demand when no structured trace is running (see last_cycle_snapshot_);
    // callers observe the same value either way. Returns nullopt only before
    // the first tick.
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
    // §4.9.1's drained term: §6.5's DONE predicate minus warp inactivity —
    // the memory path, the scratchpad store path, the copy engine and the
    // tensor pipeline. NOT the fixed-latency execution units or the
    // writeback port: a parked SM drains those on its own, and the ready
    // reduction does not wait for them.
    bool gbarrier_drained() const;
    // A picked memory-class op not yet at its unit (act rank, issue face,
    // operand collector) -- the §4.9.1 drain term's in-transit half.
    bool memory_op_in_transit() const;
    // True iff every warp's outstanding-tensor counter (spec sec 4.3, 8) is
    // zero. Consulted by both drain queries so a program can never finish
    // with an in-flight TMMA/TMEMLD/TMEMZ whose completion (and backward
    // counter-decrement) hasn't yet fired, even though the tensor
    // orchestrator's own FIFO may already report empty (the FIFO pop and
    // the counter decrement are the SAME event, but the two drain queries
    // must not race a same-cycle completion).
    bool tensor_counters_drained() const;
    // The exact peer of tensor_counters_drained() for the copy engine (spec
    // sec 4.6.2 Drain): true iff every warp's outstanding-copy counter is
    // zero. Needed for the same reason -- the scheduler increments at issue
    // but the engine's FIFO push lags by the REGISTERED issue->accept travel,
    // so an empty command FIFO alone is not proof of quiescence.
    bool copy_counters_drained() const;
    void discard_writeback_results();
    bool all_warps_done() const;
    // Dedicated ungated commit pass for cross-stage FIFOs. Sequenced in
    // tick() after the per-stage gated commit_all() calls. By construction a
    // cross-stage FIFO never sits inside a stage's gated commit, so the
    // producer's writeback-stall gating cannot over-freeze the FIFO (which
    // would otherwise block the consumer's pop). Covers the addr-gen FIFO,
    // memory response FIFOs, and the DRAMSim3 CDC FIFO.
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

    // Per-warp state. WarpState is a state-holding sub-object (Reg<uint32_t>
    // pc_, Reg<bool> active_, InstructionBuffer instr_buffer) — its
    // seed_next/commit lifecycle is driven manually from TimingModel::tick()
    // for every warp on every cycle, equivalent to a RegisteredStage's
    // seed_all/commit_all loop. The container holds these sub-objects rather
    // than primitives directly; the strict-compliance lint exempts
    // sub-object containers via this annotation.
    std::vector<WarpState> warps_;  // timing-naming-allow: container of state-holding sub-objects driven by TimingModel::tick()
    std::unique_ptr<BranchPredictor> branch_predictor_;

    // Pipeline components
    Scoreboard scoreboard_;
    BranchShadowTracker branch_tracker_;
    std::unique_ptr<FetchStage> fetch_;
    std::unique_ptr<DecodeStage> decode_;
    std::unique_ptr<WarpScheduler> scheduler_;
    std::unique_ptr<OperandCollector> opcoll_;

    // The single-SM grid-barrier join (spec sec 4.9.1). A lone SM still sits
    // behind a sync node in the composition (`soc_top` at NUM_SMS = 1, the
    // CL core), so the self-release is charged the node's ranks exactly as
    // the lockstep machine charges them: the SM's export face, the node's
    // registered input rank, its release register and the pin. Built only at
    // num_sms <= 1; stepped at the end of every tick, its grant consumed at
    // the top of the next.
    GbarSmFace self_face_;
    std::unique_ptr<GbarSyncNode> self_node_;
    void consume_self_gbar_release();
    void step_self_gbar_join();

    // Execution units
    std::unique_ptr<ALUUnit> alu_;
    std::unique_ptr<MultiplyUnit> mul_;
    // The tensor orchestrator (TMMA / TMEMLD / TMEMZ): a FIFO of queued
    // TMEM-writing ops driving the 16x16 weight-stationary systolic array
    // and its SMEM streamer (spec sec 4.6.1). Off-arbiter -- it is the sole
    // TMEM writer and is NOT registered as a writeback-arbiter source.
    std::unique_ptr<TensorUnit> tensor_;
    // The asynchronous global->SMEM copy engine (CPASYNC): a command FIFO of
    // 2D-strided descriptors driving a row walker that reads full lines over
    // the SHARED external-memory transport as an id-range client (spec sec
    // 5.3.4) and lands each completed row in the scratchpad under a
    // write-port grant it wins by priority (spec sec 5.7). Off-arbiter like
    // the tensor orchestrator -- NOT registered as a writeback-arbiter source.
    std::unique_ptr<CopyEngine> copy_engine_;
    std::unique_ptr<DivideUnit> div_;
    std::unique_ptr<SfuUnit> sfu_;
    std::unique_ptr<LdStUnit> ldst_;
    // Shared-memory (scratchpad) backend. Pops the second cross-stage FIFO
    // (shared_mem_fifo_) and serializes warp accesses by bank conflict; the
    // load writeback joins the writeback arbiter as a second LDST-typed
    // source alongside the global gather-buffer file.
    std::unique_ptr<SharedMemoryUnit> shared_mem_unit_;

    // Memory system. The backend is either owned here (built from the
    // configuration) or borrowed from the caller (the multi-SM driver);
    // every use goes through the one pointer.
    std::unique_ptr<ExternalMemoryInterface> owned_mem_if_;
    ExternalMemoryInterface* mem_if_ = nullptr;  // back-pointer: the SM's port, owned here or by the multi-SM driver
    std::unique_ptr<LoadGatherBufferFile> gather_file_;
    std::unique_ptr<L1Cache> cache_;
    std::unique_ptr<CoalescingUnit> coalescing_;
    // Idealized global load/store path — a sensitivity-study instrument, null
    // unless SimConfig::ideal_ldst_latency_cycles is non-zero. When present it
    // occupies CoalescingUnit's sweep position and the coalescer, L1, MSHRs,
    // and the external-memory backend see no LSU traffic. See
    // ideal_ldst_path.h.
    std::unique_ptr<IdealLdstPath> ideal_ldst_;

    // Writeback
    std::unique_ptr<WritebackArbiter> wb_arbiter_;

    // Same-warp TMEMRD hazard checker. PURE SIMULATOR INSTRUMENTATION -- it
    // holds no Reg/Wire, is not a pipeline stage, has no seed/evaluate/commit,
    // and is read by no timing decision. Owned here and back-pointed into the
    // two stages that already own the events it shadows: WarpScheduler
    // (record at issue, check at TMEMRD issue) and TensorUnit (retire at
    // completion).
    std::unique_ptr<TmemHazardTracker> tmem_hazard_;

    // Panic
    std::unique_ptr<PanicController> panic_;
    std::unique_ptr<ChromeTraceWriter> structured_trace_;
    // TENSOR boundary-capture trace sink (--tensor-boundary-trace). Owned
    // here and back-pointed into TensorUnit, the sole producer. Constructed
    // only when the flag is set, so an unflagged run holds a null pointer and
    // the unit's hooks are null checks.
    std::unique_ptr<TensorBoundaryTraceWriter> tensor_boundary_trace_;
    // MEMORY boundary-capture trace sink (--memory-boundary-trace). Owned here
    // and back-pointed into the memory interface, which every producer of the
    // L1<->mem_if boundary reaches through. Same null-when-unflagged shape as
    // the tensor sink above; the per-cycle staging lifecycle is driven from
    // tick() so the file's intra-cycle stream order is fixed independently of
    // where each producer sits in the sweep.
    std::unique_ptr<MemoryBoundaryTraceWriter> memory_boundary_trace_;
    // COPY boundary-capture trace sink (--copy-boundary-trace). Owned here and
    // back-pointed into CopyEngine, the sole producer. Same null-when-unflagged
    // shape as the two sinks above; the per-cycle staging lifecycle is driven
    // from the unit, whose top-of-evaluate freeze gate is what keeps the
    // capture freeze-idempotent.
    std::unique_ptr<CopyBoundaryTraceWriter> copy_boundary_trace_;
    // ISSUE/WRITEBACK boundary-capture trace sink (--issue-boundary-trace).
    // Owned here and back-pointed into BOTH producers -- OperandCollector
    // (ISSUE records, staged inside its freeze-gated commit) and
    // WritebackArbiter (WB records for the port winner, WB_STALL for each
    // FROZEN cycle; it owns the per-cycle staging window from sweep position
    // #1 and flushes in its ungated commit). Same
    // null-when-unflagged shape as the three sinks above.
    std::unique_ptr<IssueBoundaryTraceWriter> issue_boundary_trace_;

    // The simulator's notion of elapsed time, not a hardware register. In a
    // real GPU there would be a clocked cycle counter; this field is the
    // simulator's meta-observation of its own progress (the simulated cycle
    // number), incremented at the top of every tick and read by trace
    // timestamps, stats, and snapshot builders. Stays plain per the
    // sim-instrumentation taxonomy.
    uint64_t cycle_ = 0;  // sim-instrumentation
    // Evaluate→commit handoff within a single tick. Driven at top-of-tick
    // when a pending fault is observed and the panic FSM is triggered; read at
    // the commit-phase panic-flush cascade. Wire<bool> encodes the transient
    // semantics.
    Wire<bool> pending_panic_flush_;
    // Panic issue-inhibit Wire (defect D2, contract §3). Driven at top-of-tick
    // on the same cycle as pending_panic_flush_ (when a fault is observed and
    // the panic FSM triggers), read by WarpScheduler::evaluate() later in the
    // same tick to suppress that cycle's issue. Closes the boundary-cycle
    // commit window in which one more instruction from another warp would
    // functionally execute before the flush cascade. Reset at top-of-tick — the
    // wire's role is one tick: producer is the top-of-tick panic observation,
    // consumer is scheduler.evaluate(), both within the same tick. The panic
    // branch of tick() does not run the scheduler, so the wire is inert there.
    Wire<bool> panic_issue_inhibit_;
    // Per-warp ECALL deactivation request. The ECALL-retirement path (off
    // opcoll's committed output) drives a per-warp bit mid-tick BEFORE
    // fetch.evaluate() reads warp eligibility; fetch combinationally masks
    // `warps_[w].active_.current() && !deactivation_request_[w]`. On the
    // next tick the staged `active_.set_next(false)` has committed, so the
    // wire is no longer needed for the same-cycle visibility — reset at the
    // top of every tick. The wire's role is one tick: producer is
    // ECALL-retire, consumer is fetch.evaluate, both within the same tick.
    // The panic path does not drive this wire: panic_->evaluate() drives
    // `active_.set_next(false)` directly and fetch.evaluate() does not run
    // in the panic branch, so no same-cycle mask is required.
    Wire<std::array<bool, MAX_WARPS>> deactivation_request_;
    // Per-warp instruction-buffer flush-request Wire. Driven by
    // `FetchStage::apply_redirect()` when a mispredict resolves and the
    // warp's wrong-path buffer state must be discarded; consumed at the
    // per-warp `instr_buffer.commit()` at the end of this tick's commit
    // phase. Reset at top-of-tick — the wire's role is one tick: producer
    // is fetch.evaluate(), consumer is the per-warp instr_buffer.commit()
    // driven from `TimingModel::tick()` both within the same tick. Both
    // panic and non-panic branches drive the per-warp commit and so honor
    // any in-tick flush request.
    Wire<std::array<bool, MAX_WARPS>> instr_buffer_flush_request_;
    // Cross-stage addr-gen FIFO. The FIFO is a peer of LdStUnit (producer)
    // and CoalescingUnit (consumer), not a member of either stage.
    // LdStUnit::evaluate() stages the push unconditionally when a finished
    // entry stands on its push face (the LDST unit is outside the writeback
    // freeze domain, spec §4.7, so a frozen cycle pushes like any other);
    // CoalescingUnit::evaluate() stages the pop unconditionally on its pop
    // decision. The FIFO is committed in a dedicated ungated cross-stage
    // FIFO commit pass at the bottom of tick() — NEVER enrolled in either
    // stage's commit_all(). Borrowed pattern: WarpState[] is owned
    // by TimingModel and passed by reference.
    RegFifo<AddrGenFIFOEntry> addr_gen_fifo_;  // timing-naming-allow: cross-stage FIFO committed by commit_cross_stage_fifos() (dedicated ungated pass, distinct from any per-stage commit_all). The cross-stage role precludes enrollment in a stage's RegisteredStage; the dedicated pass is the lifecycle owner.
    // SECOND cross-stage AGU FIFO: peer of LdStUnit (producer; routed by the
    // is_shared_* trace flag) and SharedMemoryUnit (consumer). Same ownership
    // and commit convention as addr_gen_fifo_; committed in
    // commit_cross_stage_fifos() (dedicated ungated pass). The AGU's single
    // pending_entry_ guarantees a global and a shared op are never
    // mid-address-generation simultaneously, so unit_busy_[LDST] spacing
    // covers both push paths.
    RegFifo<AddrGenFIFOEntry> shared_mem_fifo_;  // timing-naming-allow: cross-stage FIFO; same ownership convention as addr_gen_fifo_.
    // Cross-stage memory completion FIFOs. Peers of the memory backend
    // (producer; stages pushes on its evaluate-time response/write-ack
    // drain) and L1Cache (consumer; stages pops in handle_responses()
    // during cache.evaluate). Wired into the backend at construction via
    // mem_if_->set_response_queues(); the cache reaches them through the
    // abstract ExternalMemoryInterface accessors. Committed in the ungated
    // cross-stage pass alongside addr_gen_fifo_. The cache observes the
    // FIFOs' last-cycle committed front via current_response_front() —
    // the natural one-cycle latency a hardware FIFO presents.
    RegFifo<MemoryResponse> mem_responses_;  // timing-naming-allow: cross-stage FIFO; same ownership convention as addr_gen_fifo_.
    RegFifo<MemoryResponse> mem_write_acks_; // timing-naming-allow: cross-stage FIFO; same ownership convention as addr_gen_fifo_.
    // Cross-stage / cross-clock-domain DRAMSim3 request FIFO. Producer is
    // the fabric-clock half of DRAMSim3Memory (stages chunk pushes from
    // submit_*); consumer is the DRAM-clock half (stages per-tick pops on
    // the phase_/ClockTick loop). Committed in the dedicated ungated
    // cross-stage pass alongside addr_gen_fifo_ and
    // mem_responses_/mem_write_acks_. The two halves are sequenced as
    // independent steps in TimingModel::tick()'s sweep — fabric first,
    // then DRAM — so the FIFO presents the natural one-fabric-cycle CDC
    // traversal latency. Always declared (the DRAMSim3PendingChunk struct
    // lives in dramsim3_memory.h with only a forward declaration of
    // libdramsim3 — no link-time dependency on it). Unused with the
    // fixed-latency backend and committed every tick to a no-op.
    RegFifo<DRAMSim3PendingChunk> dramsim3_request_fifo_;  // timing-naming-allow: cross-stage CDC FIFO committed by commit_cross_stage_fifos(); dedicated ungated pass.
    // Construction-time flag pair; set by enable_*_trace() helpers called
    // once at config time and read throughout the tick. Effectively config
    // after construction.
    bool trace_enabled_ = false;            // config (write-once at init)
    bool trace_metadata_written_ = false;   // sim-instrumentation (per-run latch)
    // Cycle snapshot cache. Built eagerly (once per tick) ONLY while a
    // structured trace is active, since emit_cycle_events() consumes it every
    // cycle. With tracing off it is built lazily on the first
    // current_cycle_snapshot() query after a tick — the payload is identical
    // (no state changes between the end of a tick and the next tick's seed
    // phase, and cycle_ is bumped at the top of tick()), but a run that never
    // queries pays nothing. Building it unconditionally cost ~13% of
    // simulator wall time, the whole of which was dead work on every
    // benchmark and workload run. Mutable so the const accessor can fill it.
    // cycle_snapshot_pending_ is armed by every tick that does not build the
    // payload; the accessor builds on the first query and clears it. Before
    // the first tick neither flag is set and the optional stays empty, which
    // is what callers saw under the eager scheme.
    mutable std::optional<CycleTraceSnapshot> last_cycle_snapshot_;  // sim-instrumentation
    mutable bool cycle_snapshot_pending_ = false;                    // sim-instrumentation
    std::vector<ActiveTraceSlice> warp_trace_slices_;        // sim-instrumentation
    std::vector<ActiveTraceSlice> hardware_trace_slices_;    // sim-instrumentation

    void trace_cycle() const;
};

} // namespace gpu_sim
