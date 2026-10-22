#include "gpu_sim/timing/timing_model.h"
#include "gpu_sim/timing/mem_port_link.h"
#include "gpu_sim/timing/multi_sm_machine.h"
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>

namespace gpu_sim {

namespace {

constexpr int kWarpPid = 100;
constexpr int kHardwarePid = 200;
constexpr int kCounterPid = 300;

constexpr int kOpcollTid = 1;
constexpr int kAluTid = 2;
constexpr int kMulTid = 3;
constexpr int kDivTid = 4;
constexpr int kSfuTid = 5;
constexpr int kLdstTid = 6;
constexpr int kCoalescerTid = 7;
constexpr int kCacheTid = 8;
constexpr int kWritebackTid = 9;
constexpr int kPanicTid = 10;
constexpr int kSharedMemTid = 11;
constexpr int kCopyTid = 12;
constexpr size_t kHardwareTrackCount = 12;

const char* exec_unit_name(ExecUnit unit) {
    switch (unit) {
        case ExecUnit::ALU:      return "alu";
        case ExecUnit::MULTIPLY: return "multiply";
        case ExecUnit::DIVIDE:   return "divide";
        case ExecUnit::SFU:  return "sfu";
        case ExecUnit::LDST:     return "ldst";
        case ExecUnit::SYSTEM:   return "system";
        case ExecUnit::TENSOR:   return "tensor";
        case ExecUnit::COPY:     return "copy";
        default:                 return "none";
    }
}

WarpRestReason scheduler_rest_reason(SchedulerIssueOutcome outcome) {
    switch (outcome) {
        case SchedulerIssueOutcome::BUFFER_EMPTY:      return WarpRestReason::WAIT_FRONTEND;
        case SchedulerIssueOutcome::SCOREBOARD:        return WarpRestReason::WAIT_SCOREBOARD;
        case SchedulerIssueOutcome::UNIT_BUSY_ALU:     return WarpRestReason::WAIT_UNIT_ALU;
        case SchedulerIssueOutcome::UNIT_BUSY_MULTIPLY:return WarpRestReason::WAIT_UNIT_MULTIPLY;
        case SchedulerIssueOutcome::UNIT_BUSY_DIVIDE:  return WarpRestReason::WAIT_UNIT_DIVIDE;
        case SchedulerIssueOutcome::UNIT_BUSY_SFU: return WarpRestReason::WAIT_UNIT_SFU;
        case SchedulerIssueOutcome::UNIT_BUSY_LDST:    return WarpRestReason::WAIT_UNIT_LDST;
        case SchedulerIssueOutcome::LSU_OUTSTANDING:   return WarpRestReason::WAIT_LSU_OUTSTANDING;
        case SchedulerIssueOutcome::UNIT_BUSY_TENSOR:  return WarpRestReason::WAIT_TENSOR_FIFO_FULL;
        case SchedulerIssueOutcome::UNIT_BUSY_COPY:    return WarpRestReason::WAIT_COPY_FIFO_FULL;
        case SchedulerIssueOutcome::BRANCH_SHADOW:     return WarpRestReason::WAIT_BRANCH_SHADOW;
        case SchedulerIssueOutcome::AT_BARRIER:        return WarpRestReason::WAIT_BARRIER;
        case SchedulerIssueOutcome::AT_GBARRIER:       return WarpRestReason::WAIT_GBARRIER;
        case SchedulerIssueOutcome::AT_TWAIT:          return WarpRestReason::WAIT_TWAIT;
        case SchedulerIssueOutcome::AT_CPWAIT:         return WarpRestReason::WAIT_CPWAIT;
        case SchedulerIssueOutcome::TMEM_PORT_PARITY:  return WarpRestReason::WAIT_TMEM_PORT;
        case SchedulerIssueOutcome::SMEM_STORE_DRAIN:  return WarpRestReason::WAIT_SMEM_STORE_DRAIN;
        case SchedulerIssueOutcome::READY_NOT_SELECTED:return WarpRestReason::WAIT_ROUND_ROBIN;
        default:                                       return WarpRestReason::NONE;
    }
}

void fill_from_decoded(WarpTraceSnapshot& warp, uint32_t pc,
                       const DecodedInstruction& decoded) {
    warp.pc = pc;
    warp.raw_instruction = decoded.raw;
    warp.target_unit = decoded.target_unit;
    warp.dest_reg = decoded.rd;
}

void fill_from_writeback(WarpTraceSnapshot& warp, const WritebackEntry& wb) {
    warp.pc = wb.pc;
    warp.raw_instruction = wb.raw_instruction;
    warp.target_unit = wb.source_unit;
    warp.dest_reg = wb.dest_reg;
}

std::string make_warp_key(const WarpTraceSnapshot& warp) {
    std::ostringstream out;
    out << static_cast<int>(warp.state) << ':' << static_cast<int>(warp.rest_reason)
        << ':' << warp.pc << ':' << warp.raw_instruction << ':'
        << static_cast<int>(warp.target_unit) << ':' << static_cast<int>(warp.dest_reg)
        << ':' << warp.branch_taken << ':' << warp.branch_target << ':'
        << warp.has_memory_address << ':' << warp.first_memory_address << ':'
        << warp.coalesced_memory;
    return out.str();
}

TraceArgs make_warp_args(const WarpTraceSnapshot& warp, uint64_t cycle) {
    TraceArgs args;
    args.emplace_back("cycle", static_cast<uint64_t>(cycle));
    args.emplace_back("state", std::string(to_string(warp.state)));
    if (warp.rest_reason != WarpRestReason::NONE) {
        args.emplace_back("rest_reason", std::string(to_string(warp.rest_reason)));
    }
    args.emplace_back("pc", static_cast<uint64_t>(warp.pc));
    args.emplace_back("raw_instruction", static_cast<uint64_t>(warp.raw_instruction));
    args.emplace_back("target_unit", std::string(exec_unit_name(warp.target_unit)));
    args.emplace_back("dest_reg", static_cast<uint64_t>(warp.dest_reg));
    if (warp.branch_taken) {
        args.emplace_back("branch_target", static_cast<uint64_t>(warp.branch_target));
    }
    if (warp.has_memory_address) {
        args.emplace_back("first_memory_address",
                          static_cast<uint64_t>(warp.first_memory_address));
        args.emplace_back("coalesced_memory", warp.coalesced_memory);
    }
    // Warp-divergence observability (spec sec 2.6, trace_and_perf_counters.md
    // sec 3.4). Only emitted at snapshot sites that populated has_active_mask
    // -- see the WarpTraceSnapshot comment for exactly which pipeline states
    // that covers. active_lane_count is a popcount of active_mask so the GUI
    // doesn't need to decode the raw bitmask by hand; div_outcome is only
    // added when it's not NONE (i.e. only for a resolved control op).
    if (warp.has_active_mask) {
        args.emplace_back("active_lane_count",
                          static_cast<uint64_t>(__builtin_popcount(warp.active_mask)));
        if (warp.div_outcome != DivergenceOutcome::NONE) {
            args.emplace_back("div_outcome", std::string(to_string(warp.div_outcome)));
        }
    }
    return args;
}

std::string warp_slice_name(const WarpTraceSnapshot& warp) {
    if (warp.state == WarpTraceState::AT_REST && warp.rest_reason != WarpRestReason::NONE) {
        return to_string(warp.rest_reason);
    }
    return to_string(warp.state);
}

TraceArgs instruction_args(uint64_t cycle, uint32_t warp_id, uint32_t pc,
                           uint32_t raw_instruction, ExecUnit unit, uint8_t dest_reg) {
    TraceArgs args;
    args.emplace_back("cycle", static_cast<uint64_t>(cycle));
    args.emplace_back("warp", static_cast<uint64_t>(warp_id));
    args.emplace_back("pc", static_cast<uint64_t>(pc));
    args.emplace_back("raw_instruction", static_cast<uint64_t>(raw_instruction));
    args.emplace_back("target_unit", std::string(exec_unit_name(unit)));
    args.emplace_back("dest_reg", static_cast<uint64_t>(dest_reg));
    return args;
}

} // namespace

TimingModel::TimingModel(const SimConfig& config, FunctionalModel& func_model, Stats& stats,
                         ExternalMemoryInterface* external_memory,
                         TimingTraceOptions trace_options)
    : config_(config), func_model_(func_model), stats_(stats),
      trace_options_(std::move(trace_options)),
      trace_enabled_(config.trace_enabled) {

    // Reserve before emplace so per-warp Reg<T> members are constructed in
    // their final storage location — defensive even though Reg<T> is
    // movable, to keep the warps_[].pc_/active_ addresses stable for any
    // future migration that makes WarpState non-movable.
    warps_.reserve(config.num_warps);
    for (uint32_t w = 0; w < config.num_warps; ++w) {
        warps_.emplace_back(config.instruction_buffer_depth);
        warps_.back().reset(config.start_pc);
    }

    branch_predictor_ = std::make_unique<StaticDirectionalBranchPredictor>();
    fetch_ = std::make_unique<FetchStage>(config.num_warps, warps_.data(),
                                          func_model.instruction_memory(),
                                          *branch_predictor_, stats);
    // Wire the per-warp ECALL deactivation request; fetch registers it once
    // at the front end's boundary and applies the registered copy (spec
    // §4.2: the retiring warp may still win one more, doomed, fetch).
    fetch_->set_deactivation_request(&deactivation_request_);
    // Wire the per-warp instruction-buffer flush-request Wire so
    // fetch.apply_redirect() defers the flush to the per-warp
    // instr_buffer.commit() at the end of this tick (a hardware-faithful
    // staged write, not a same-cycle committed-state mutation).
    fetch_->set_instr_buffer_flush_request(&instr_buffer_flush_request_);
    decode_ = std::make_unique<DecodeStage>(warps_.data(), *fetch_);
    // Wire decode into fetch so fetch.evaluate() can query
    // decode->current_busy() and decode->current_pending_warp() directly.
    fetch_->set_decode(decode_.get());
    scheduler_ = std::make_unique<WarpScheduler>(
        config.num_warps, warps_.data(), func_model, stats,
        config.multiply_pipeline_stages, config.num_multiply_lanes,
        config.num_sfu_lanes, config.tmemrd_hazard_fatal);
    opcoll_ = std::make_unique<OperandCollector>(stats);
    fetch_->set_branch_tracker(&branch_tracker_);
    // Both round-robin pointers start at the launch phase (spec sec 4.2 /
    // 4.3; SimConfig::rr_launch_phase).
    fetch_->set_rr_launch_phase(config.rr_launch_phase);
    scheduler_->set_rr_launch_phase(config.rr_launch_phase);

    alu_ = std::make_unique<ALUUnit>(stats);
    // Branch resolution lives in ALUUnit. The ALU asserts a
    // COMBINATIONAL-backward redirect (next_redirect()) and clears
    // branch_in_flight directly into the tracker's next_ for
    // correctly-predicted branches; for mispredicts the ALU defers the
    // clear and fetch does it (note_redirect_applied) when applying the
    // redirect. Fetch registers the ALU's next_redirect() once at the front
    // end's boundary (read at its own evaluate() — the back-to-front sweep
    // runs the ALU first) and applies it the NEXT cycle; decode reads that
    // registered copy (fetch_->current_redirect()), so the flush, the PC
    // write and the staging-slot drops all land together, one cycle after
    // the resolve (spec §4.2).
    alu_->set_branch_tracker(&branch_tracker_);
    alu_->set_branch_predictor(branch_predictor_.get());
    fetch_->set_alu(alu_.get());
    mul_ = std::make_unique<MultiplyUnit>(config.multiply_pipeline_stages, stats,
                                          config.num_multiply_lanes);
    tensor_ = std::make_unique<TensorUnit>(config.tensor_array_dim,
                                           config.tensor_fifo_depth, stats,
                                           config.shared_mem_banks,
                                           config.tensor_stage_pair_slots,
                                           config.tensor_mac_pipeline_depth,
                                           config.tmem_rmw_pipeline_depth,
                                           config.tensor_array_input_stage_depth,
                                           config.tensor_stage_readout_depth);
    copy_engine_ = std::make_unique<CopyEngine>(
        config.copy_fifo_depth, config.copy_engine_max_inflight,
        config.num_mshrs, config.cache_line_size_bytes,
        config.shared_mem_banks, stats, config.shared_mem_dual_port);
    div_ = std::make_unique<DivideUnit>(stats);
    sfu_ = std::make_unique<SfuUnit>(stats, config.num_sfu_lanes);
    ldst_ = std::make_unique<LdStUnit>(config.num_ldst_units,
                                       config.addr_gen_fifo_depth,
                                       config.shared_mem_fifo_depth, stats);
    shared_mem_unit_ = std::make_unique<SharedMemoryUnit>(
        config.shared_mem_banks, config.shared_mem_bram_latency_cycles, stats,
        config.shared_mem_dual_port, config.shared_mem_fixed_mapping);

    if (external_memory != nullptr) {
        mem_if_ = external_memory;
    } else {
        owned_mem_if_ = make_soc_memory_port(config, stats);
        mem_if_ = owned_mem_if_.get();
    }
    // A lone SM plays its own sync node inside tick() — unless it models an
    // SM inside the soc composition (the F2 path), where run() hands it to a
    // one-SM MultiSmMachine that owns the join with its control pipes.
    if (config.num_sms <= 1 && !soc_seam_applies(config)) {
        self_node_ = std::make_unique<GbarSyncNode>(1);
    }
#ifdef GPU_SIM_USE_DRAMSIM3
    // A single-port DRAMSim3 backend stages its chunk pushes and per-tick
    // pops on the TimingModel-owned cross-stage request FIFO; a splitter's
    // channels carry their own.
    if (auto* ds3 = dynamic_cast<DRAMSim3Memory*>(mem_if_)) {
        ds3->set_request_fifo(&dramsim3_request_fifo_);
    }
#endif
    // Wire the TimingModel-owned cross-stage response / write-ack FIFOs into
    // the backend. Both backends route their completion path through these
    // RegFifos (DRAMSim3 uses the same slots, surfacing CDC traversal
    // latency).
    mem_if_->set_response_queues(&mem_responses_, &mem_write_acks_);
    gather_file_ = std::make_unique<LoadGatherBufferFile>(
        config.num_warps, stats, config.gather_entries);
    cache_ = std::make_unique<L1Cache>(config.l1_cache_size_bytes, config.cache_line_size_bytes,
                                       config.num_mshrs, config.write_buffer_depth,
                                       *mem_if_, *gather_file_, stats,
                                       config.line_port_beat_lanes);
    coalescing_ = std::make_unique<CoalescingUnit>(*ldst_, *cache_, *gather_file_,
                                                   config.cache_line_size_bytes, stats,
                                                   config.l1_banked_line_port,
                                                   config.l1_bank_map == "interleaved"
                                                       ? L1BankMap::INTERLEAVED
                                                       : L1BankMap::QUARTER,
                                                   config.l1_bank_packing == "phased"
                                                       ? L1BankPacking::PHASED
                                                       : L1BankPacking::DYNAMIC);
    // Sensitivity-study instrument: a non-zero ideal_ldst_latency_cycles
    // substitutes a fixed-interval / fixed-latency black box for the whole
    // global memory pipeline behind address generation. When it is present it
    // takes CoalescingUnit's place in the tick sweep and CoalescingUnit never
    // evaluates, so the coalescer, L1, MSHRs, and the backend see no LSU
    // traffic (the copy engine still drives the backend directly). Both
    // objects are constructed either way so the trace/snapshot readers keep a
    // valid coalescer to query; an unevaluated CoalescingUnit reports idle.
    if (config.ideal_ldst_latency_cycles > 0) {
        ideal_ldst_ = std::make_unique<IdealLdstPath>(
            *ldst_, *gather_file_, config.ideal_ldst_latency_cycles,
            config.ideal_ldst_interval_cycles, stats);
    }

    wb_arbiter_ = std::make_unique<WritebackArbiter>(scoreboard_, stats);
    wb_arbiter_->add_source(alu_.get());
    wb_arbiter_->add_source(mul_.get());
    wb_arbiter_->add_source(div_.get());
    wb_arbiter_->add_source(sfu_.get());
    // TENSOR is NOT registered here -- the orchestrator never presents at the
    // writeback arbiter at all (spec sec 4.6.1, 4.7); it is the sole TMEM
    // writer and writes TMEM directly. TMEMRD (the one TMEM-adjacent op that
    // DOES retire on the GPRF port) runs on the ALU and is already covered by
    // the alu_ source above.
    // The two LDST-typed writeback sources. Registration order encodes the
    // single-winner priority when both present a result on the same cycle:
    // the gather buffer (global loads) wins; the SharedMemoryUnit (shared
    // loads) holds for one cycle (its consume_result is a pure read, so
    // re-presenting next cycle is sound).
    wb_arbiter_->add_source(gather_file_.get());
    wb_arbiter_->add_source(shared_mem_unit_.get());

    // Pull-model + writeback-stall wiring. The opcoll->unit and
    // scheduler->opcoll forward edges are REGISTERED: each consumer pulls
    // the producer's committed current_output() inside its own evaluate(),
    // so the tick-level dispatch/accept glue is gone. Every issue/execute
    // stage also samples the WritebackArbiter's registered writeback
    // stall (current_writeback_stalled()) at the top of its evaluate(). All back-pointers are nullptr-tolerant for unit
    // tests that exercise a stage in isolation.
    alu_->set_operand_collector(opcoll_.get());
    alu_->set_writeback_arbiter(wb_arbiter_.get());
    alu_->set_sim_cycle(&cycle_);
    mul_->set_operand_collector(opcoll_.get());
    mul_->set_writeback_arbiter(wb_arbiter_.get());
    mul_->set_sim_cycle(&cycle_);
    tensor_->set_operand_collector(opcoll_.get());
    tensor_->set_writeback_arbiter(wb_arbiter_.get());
    tensor_->set_sim_cycle(&cycle_);
    // Backward completion wire target: TensorUnit::commit() decrements the
    // issuing warp's outstanding-tensor counter directly (spec sec 4.6.1, 8).
    tensor_->set_scoreboard(&scoreboard_);
    copy_engine_->set_operand_collector(opcoll_.get());
    copy_engine_->set_writeback_arbiter(wb_arbiter_.get());
    copy_engine_->set_sim_cycle(&cycle_);
    // Backward completion wire target: CopyEngine::commit() decrements the
    // issuing warp's outstanding-copy counter directly (spec sec 4.6.2, 8).
    copy_engine_->set_scoreboard(&scoreboard_);
    // Shared external-memory transport, id-range client (spec sec 5.3.4).
    copy_engine_->set_memory_interface(mem_if_);
    div_->set_operand_collector(opcoll_.get());
    div_->set_writeback_arbiter(wb_arbiter_.get());
    div_->set_sim_cycle(&cycle_);
    sfu_->set_operand_collector(opcoll_.get());
    sfu_->set_writeback_arbiter(wb_arbiter_.get());
    sfu_->set_sim_cycle(&cycle_);
    ldst_->set_operand_collector(opcoll_.get());
    ldst_->set_writeback_arbiter(wb_arbiter_.get());
    ldst_->set_sim_cycle(&cycle_);
    // Wire the cross-stage addr-gen FIFO to both producer (LdStUnit) and
    // consumer (CoalescingUnit). The FIFO is committed in
    // commit_cross_stage_fifos() at the bottom of tick(), distinct from
    // per-stage commit_all() calls.
    ldst_->set_addr_gen_fifo(&addr_gen_fifo_);
    coalescing_->set_addr_gen_fifo(&addr_gen_fifo_);
    if (ideal_ldst_) {
        ideal_ldst_->set_addr_gen_fifo(&addr_gen_fifo_);
        ideal_ldst_->set_sim_cycle(&cycle_);
    }
    // Wire the shared-memory FIFO into the AGU (producer; selected by trace
    // flag at the end of address generation) and into SharedMemoryUnit
    // (consumer). Same ownership/commit convention as addr_gen_fifo_;
    // committed in commit_cross_stage_fifos() (dedicated ungated pass).
    ldst_->set_shared_mem_fifo(&shared_mem_fifo_);
    shared_mem_unit_->set_shared_mem_fifo(&shared_mem_fifo_);
    shared_mem_unit_->set_ldst_unit(ldst_.get());
    // The SharedMemoryUnit needs no writeback-arbiter back-pointer: it is
    // exempt from the freeze domain (spec §4.7 / §5.7), so its commit() never
    // reads current_writeback_stalled(). It is still registered as an arbiter
    // SOURCE below (the arbiter pulls its current_has_result()).
    // SMEM-streamer ownership handshake (spec sec 5.7), both directions
    // REGISTERED committed-state reads -- evaluate order between the two
    // units is therefore not constrained; the arbiter stays first in the
    // sweep as before. TensorUnit reads SharedMemoryUnit's committed
    // stream-port-busy state (a read-port occupant under dual-port banks;
    // any in-flight access under single-port) before asserting the grant;
    // SharedMemoryUnit reads TensorUnit's committed grant before popping a
    // new SHLD (and, single-port only, any entry) from shared_mem_fifo_.
    tensor_->set_shared_memory_unit(shared_mem_unit_.get());
    shared_mem_unit_->set_tensor_unit(tensor_.get());
    // Copy-engine WRITE-port grant (spec sec 5.7), the mirror image of the
    // streamer handshake above: the engine reads the SharedMemoryUnit's
    // committed write-port-busy state before asserting the grant; the
    // SharedMemoryUnit reads the engine's committed grant (ORed with its
    // same-cycle COMBINATIONAL acquire wire) before popping a new SHST. The
    // engine also reads the streamer's committed grant, consulted only under
    // single-port banks where the ordering is streamer > engine > SIMT.
    copy_engine_->set_shared_memory_unit(shared_mem_unit_.get());
    copy_engine_->set_tensor_unit(tensor_.get());
    shared_mem_unit_->set_copy_engine(copy_engine_.get());
    opcoll_->set_scheduler(scheduler_.get());
    opcoll_->set_writeback_arbiter(wb_arbiter_.get());
    scheduler_->set_writeback_arbiter(wb_arbiter_.get());
    // DIVIDE is variable-latency: the scheduler polls the divide unit's
    // backward busy wire to gate DIV issue (plus a travel-window countdown).
    scheduler_->set_divide_unit(div_.get());
    // Per-warp LSU-outstanding issue gate (spec sec 4.3): the budget is
    // SimConfig::gather_entries, the size of a warp's gather-buffer set. The
    // counter itself lives in the scoreboard beside the tensor and copy
    // counters; the gather file and the coalescing unit publish its two
    // registered decrements.
    scheduler_->set_gather_entries(config.gather_entries);
    gather_file_->set_scoreboard(&scoreboard_);
    coalescing_->set_scoreboard(&scoreboard_);
    // TENSOR-FIFO occupancy gate: the scheduler reads the tensor
    // orchestrator's REGISTERED committed FIFO accessors, a direct clone of
    // the LDST FIFO-occupancy gate (spec sec 4.3).
    scheduler_->set_tensor_unit(tensor_.get());
    // COPY-FIFO occupancy gate: the scheduler reads the copy engine's
    // REGISTERED committed FIFO accessors, a direct clone of the tensor gate
    // (spec sec 4.3).
    scheduler_->set_copy_engine(copy_engine_.get());
    // SHLD reserved-writeback path (sec 4.7): the scheduler reads the shared
    // unit's completion count for the path-empty precondition, and both
    // sides' logical clocks gate on the arbiter's stall wire. The fast-path
    // issue->writeback distance is the pop distance derived below + the
    // drain (BRAM latency + the fast LOAD's service count: WARP_SIZE /
    // num_banks lane phases plus the read network's cut, spec sec 5.7) + the
    // result-present edge (1). The scheduler and the unit read the same
    // SharedMemoryUnit for the sec 5.7 store-path quiescence the barrier
    // release and the TMMA/TMEMLD RAW gate consume.
    scheduler_->set_shared_mem_unit(shared_mem_unit_.get());
    shared_mem_unit_->set_scheduler(scheduler_.get());
    {
        const uint32_t agen_beats = ldst_->current_addr_gen_beats();
        // The SHLD reservation constants AS BUILT (spec sec 4.3): the
        // issue stage derives them as if anchored at its act rank, two
        // cycles after the evaluation cycle every other offset is anchored
        // at, so the leading term is 2 where the fast path itself takes
        // kIssuePathEdges (4) to the accept. The sum -- that 2 + the AGU's
        // occupancy (the addr-gen beats plus the drain cycle of its two-rank
        // walk, spec sec 5.1) + the push cycle + the scratchpad's admission
        // (a pushed entry is head-visible the cycle after the push and
        // poppable the cycle after that, spec sec 5.7) -- is 9 at the default
        // geometry, and the reserved slot below is likewise two cycles
        // before the undisturbed completion (14 against 16): every reserved
        // load lands late, preempts, and counts smem_wb_reserved_late. The
        // constants mirror the hardware's; do not re-anchor them here.
        const uint32_t smem_pop_offset = 2 + (agen_beats + 1) + 1 + 1;
        const uint32_t fast_load_service = WARP_SIZE / config.shared_mem_banks + 1;
        // There is no hold margin and no hold (spec sec 4.3): a completion
        // presents at its natural completion, two cycles after this slot,
        // and preempts like any LDST-typed source; the slot still refuses
        // any fixed op whose writeback would land on it.
        scheduler_->set_smem_wb_offset(
            smem_pop_offset + config.shared_mem_bram_latency_cycles +
                fast_load_service + 1,
            smem_pop_offset);
    }
    // Panic issue-inhibit (defect D2): the scheduler reads this
    // COMBINATIONAL-backward Wire at the top of evaluate() and issues nothing
    // on the cycle the top-of-tick panic observation drives it.
    scheduler_->set_panic_issue_inhibit(&panic_issue_inhibit_);

    // Same-warp TMEMRD hazard checker (tmem_hazard_tracker.h). OBSERVATION
    // ONLY -- not a stage, not seeded/committed, and on no modelled edge. It
    // is sized from config.tmem_rows so the clamp boundary it applies is the
    // machine's, and back-pointed into the two stages that own the events it
    // shadows: the scheduler records a TMMA/TMEMLD/TMEMZ's row set at issue
    // (next to the outstanding-tensor increment) and checks a TMEMRD's row at
    // issue; the tensor orchestrator retires that row set at completion (next
    // to the decrement).
    tmem_hazard_ = std::make_unique<TmemHazardTracker>(config.num_warps,
                                                       config.tmem_rows);
    scheduler_->set_tmem_hazard_tracker(tmem_hazard_.get());
    tensor_->set_tmem_hazard_tracker(tmem_hazard_.get());

    // TENSOR boundary-capture trace (tensor_boundary_trace.h). OBSERVATION
    // ONLY, like the hazard tracker above: not a stage, not seeded/committed,
    // on no modelled edge. Constructed only when the flag supplied a path, so
    // an ordinary run leaves TensorUnit's hooks looking at a null pointer.
    if (trace_options_.tensor_boundary_enabled()) {
        TensorBoundaryTraceConfig boundary_config;
        boundary_config.array_dim = config.tensor_array_dim;
        boundary_config.mac_pipeline_depth = config.tensor_mac_pipeline_depth;
        boundary_config.rmw_pipeline_depth = config.tmem_rmw_pipeline_depth;
        boundary_config.tensor_fifo_depth = config.tensor_fifo_depth;
        boundary_config.shared_mem_banks = config.shared_mem_banks;
        boundary_config.num_warps = config.num_warps;
        tensor_boundary_trace_ = std::make_unique<TensorBoundaryTraceWriter>(
            trace_options_.tensor_boundary_path, boundary_config);
        tensor_->set_boundary_trace(tensor_boundary_trace_.get());
    }

    // MEMORY boundary-capture trace (memory_boundary_trace.h). Same
    // observation-only standing as the tensor capture above, and an entirely
    // independent stream: enabling one has no effect on the other's output.
    // The back-pointer goes into the memory interface because every producer
    // of this boundary -- the L1's miss and write-buffer paths, and the copy
    // engine's id-range client share (spec sec 5.3.4) -- drives it through
    // that one surface.
    if (trace_options_.memory_boundary_enabled()) {
        MemoryBoundaryTraceConfig boundary_config;
        boundary_config.num_mshrs = config.num_mshrs;
        boundary_config.copy_engine_max_inflight = config.copy_engine_max_inflight;
        boundary_config.write_buffer_depth = config.write_buffer_depth;
        boundary_config.cache_line_size_bytes = config.cache_line_size_bytes;
        boundary_config.external_memory_latency_cycles =
            config.external_memory_latency_cycles;
        boundary_config.memory_backend = config.memory_backend;
        memory_boundary_trace_ = std::make_unique<MemoryBoundaryTraceWriter>(
            trace_options_.memory_boundary_path, boundary_config);
        mem_if_->set_boundary_trace(memory_boundary_trace_.get());
    }

    // COPY boundary-capture trace (copy_boundary_trace.h). The third
    // independent stream, observation-only on the same terms as the two above.
    // The engine's share of the external-memory transport is captured by the
    // MEMORY stream under ids >= num_mshrs and is not duplicated here; what
    // this stream adds is the row-7 accept, the AGU's line issues (which carry
    // those same ids, and so join the two streams), the row-25 write-port
    // handshake, and the row-26 completion.
    if (trace_options_.copy_boundary_enabled()) {
        CopyBoundaryTraceConfig boundary_config;
        boundary_config.copy_fifo_depth = config.copy_fifo_depth;
        boundary_config.copy_engine_max_inflight =
            config.copy_engine_max_inflight;
        boundary_config.num_mshrs = config.num_mshrs;
        boundary_config.cache_line_size_bytes = config.cache_line_size_bytes;
        boundary_config.shared_mem_banks = config.shared_mem_banks;
        boundary_config.shared_mem_dual_port = config.shared_mem_dual_port;
        boundary_config.num_warps = config.num_warps;
        copy_boundary_trace_ = std::make_unique<CopyBoundaryTraceWriter>(
            trace_options_.copy_boundary_path, boundary_config);
        copy_engine_->set_boundary_trace(copy_boundary_trace_.get());
    }

    // ISSUE/WRITEBACK boundary-capture trace (issue_boundary_trace.h). The
    // fourth independent stream, observation-only on the same terms as the
    // three above. Two producers share one writer: the OperandCollector
    // stages the ISSUE record inside its stall-gated commit, and the
    // WritebackArbiter -- which owns the per-cycle staging window from sweep
    // position #1 -- stages WB / WB_STALL and flushes in its ungated commit.
    if (trace_options_.issue_boundary_enabled()) {
        IssueBoundaryTraceConfig boundary_config;
        boundary_config.num_warps = config.num_warps;
        boundary_config.warp_size = WARP_SIZE;
        boundary_config.multiply_pipeline_stages =
            config.multiply_pipeline_stages;
        boundary_config.num_multiply_lanes = config.num_multiply_lanes;
        boundary_config.num_sfu_lanes = config.num_sfu_lanes;
        boundary_config.writeback_bitmap_len = compute_writeback_bitmap_len(
            config.multiply_pipeline_stages, config.num_multiply_lanes,
            config.num_sfu_lanes);
        issue_boundary_trace_ = std::make_unique<IssueBoundaryTraceWriter>(
            trace_options_.issue_boundary_path, boundary_config);
        opcoll_->set_boundary_trace(issue_boundary_trace_.get());
        wb_arbiter_->set_boundary_trace(issue_boundary_trace_.get());
        wb_arbiter_->set_sim_cycle(&cycle_);
    }

    panic_ = std::make_unique<PanicController>(config.num_warps, warps_.data(),
                                               func_model, stats_);
    // Wire the drained-query callable into the panic controller. The
    // callable reads only committed (current_*) accessors on each unit /
    // opcoll / ldst / wb_arbiter.
    panic_->set_drained_query([this]() { return execution_units_drained(); });

    // The scheduler holds raw pointers to the scoreboard, the branch
    // tracker, and the LdSt unit. evaluate() reads current_pending() /
    // current_in_flight() for issue hazards and the LdSt unit's REGISTERED
    // FIFO-occupancy accessors for the LDST issue gate. Unit availability
    // is scheduler-side bookkeeping (unit_busy_ countdowns + the writeback
    // bitmap); the writeback stall holds a load-preempted result, so no
    // execution-unit pointers are wired here.
    scheduler_->set_dependencies(&scoreboard_, &branch_tracker_, ldst_.get());

    warp_trace_slices_.resize(config.num_warps);
    hardware_trace_slices_.resize(kHardwareTrackCount);
    initialize_trace_writer();
}

// The owned-backend form delegates to the general one. Defined after the
// general constructor: the signal-diagram extractor reads the FIRST
// constructor definition for its wiring pass.
TimingModel::TimingModel(const SimConfig& config, FunctionalModel& func_model, Stats& stats,
                         TimingTraceOptions trace_options)
    : TimingModel(config, func_model, stats, nullptr, std::move(trace_options)) {}

TimingModel::~TimingModel() {
    finalize_trace();
}

void TimingModel::initialize_trace_writer() {
    if (!trace_options_.enabled()) {
        return;
    }

    structured_trace_ = std::make_unique<ChromeTraceWriter>(trace_options_.output_path);
    structured_trace_->write_process_metadata(kWarpPid, "Warp States");
    for (uint32_t w = 0; w < config_.num_warps; ++w) {
        structured_trace_->write_thread_metadata(kWarpPid, static_cast<int>(w + 1),
                                                 "Warp " + std::to_string(w),
                                                 static_cast<int>(w));
    }

    structured_trace_->write_process_metadata(kHardwarePid, "Hardware Blocks");
    structured_trace_->write_thread_metadata(kHardwarePid, kOpcollTid, "Operand Collector", 0);
    structured_trace_->write_thread_metadata(kHardwarePid, kAluTid, "ALU", 1);
    structured_trace_->write_thread_metadata(kHardwarePid, kMulTid, "Multiply", 2);
    structured_trace_->write_thread_metadata(kHardwarePid, kDivTid, "Divide", 3);
    structured_trace_->write_thread_metadata(kHardwarePid, kSfuTid, "SFU", 4);
    structured_trace_->write_thread_metadata(kHardwarePid, kLdstTid, "LD/ST", 5);
    structured_trace_->write_thread_metadata(kHardwarePid, kCoalescerTid, "Coalescer", 6);
    structured_trace_->write_thread_metadata(kHardwarePid, kCacheTid, "Cache", 7);
    structured_trace_->write_thread_metadata(kHardwarePid, kWritebackTid, "Writeback", 8);
    structured_trace_->write_thread_metadata(kHardwarePid, kPanicTid, "Panic", 9);
    structured_trace_->write_thread_metadata(kHardwarePid, kSharedMemTid, "Shared Memory", 10);
    structured_trace_->write_thread_metadata(kHardwarePid, kCopyTid, "Copy Engine", 11);

    structured_trace_->write_process_metadata(kCounterPid, "Counters");
    structured_trace_->write_thread_metadata(kCounterPid, 1, "Timing Counters", 0);
    trace_metadata_written_ = true;
}

bool TimingModel::tensor_counters_drained() const {
    // A same-cycle race window exists between the scheduler incrementing a
    // warp's outstanding-tensor counter at issue and the op actually landing
    // in tensor_'s FIFO (opcoll->unit is a REGISTERED forward edge, so
    // accept() lags issue by a cycle) -- so tensor_->current_busy() (FIFO
    // non-empty) alone is NOT a sufficient drain check during that window.
    for (uint32_t w = 0; w < config_.num_warps; ++w) {
        if (scoreboard_.current_outstanding_tensor(w) != 0) return false;
    }
    return true;
}

bool TimingModel::copy_counters_drained() const {
    // Same race window as tensor_counters_drained(): the scheduler increments
    // a warp's outstanding-copy counter at CPASYNC issue, but opcoll->engine
    // is a REGISTERED forward edge, so accept() (and therefore the command
    // FIFO's non-emptiness) lags issue by a cycle.
    for (uint32_t w = 0; w < config_.num_warps; ++w) {
        if (scoreboard_.current_outstanding_copy(w) != 0) return false;
    }
    return true;
}

bool TimingModel::pipeline_drained() const {
    // §6.5's DONE drain predicate minus warp inactivity: the execution
    // units and the writeback port, plus the memory-side conjunction the
    // grid barrier reads on its own (gbarrier_drained()).
    return execution_units_drained() && gbarrier_drained();
}

bool TimingModel::execution_units_drained() const {
    return !opcoll_->current_busy() &&
           !alu_->current_busy() && !alu_->current_has_result() &&
           !mul_->current_busy() && !mul_->current_has_result() &&
           !tensor_->current_busy() && tensor_counters_drained() &&
           !copy_engine_->current_busy() && copy_counters_drained() &&
           !div_->current_busy() && !div_->current_post_pending() &&
           !div_->current_has_result() &&
           !sfu_->current_busy() && !sfu_->current_has_result() &&
           !ldst_->current_busy() && !ldst_->current_push_pending() &&
           ldst_->current_fifo_empty() &&
           !shared_mem_unit_->current_busy() &&
           !shared_mem_unit_->current_has_result() &&
           shared_mem_fifo_.current_empty() &&
           !wb_arbiter_->next_busy();
}

void TimingModel::commit_cross_stage_fifos() {
    // Apply pop-then-push atomically on cross-stage FIFOs (peers of the
    // producer/consumer stages, not members of either). Ungated by design —
    // the FIFO's clock-enable semantics live at the producer's evaluate-time
    // stage_push gating (the RTL wr_en && !stall AND-gate), not at the FIFO
    // commit.
    addr_gen_fifo_.commit();
    // SECOND cross-stage AGU FIFO -- the shared-memory path. Same commit
    // discipline as addr_gen_fifo_; producer (LdStUnit) gates its push on the
    // registered stall it sampled, consumer (SharedMemoryUnit) stages pops
    // unconditionally on its pop decision. On a frozen cycle the producer's
    // commit_all() is gated so it re-stages the push next cycle; this FIFO
    // commit is ungated and applies any staged pop, draining normally.
    shared_mem_fifo_.commit();
    // Cross-stage memory completion FIFOs. FixedLatencyMemory stages pushes
    // from its evaluate-time response drain; cache.handle_responses stages
    // pops earlier in the same tick. The pop-then-push atomicity here lets
    // a same-tick produce-and-consume resolve cleanly (the cache reads
    // start-of-cycle current_, so it never observes the same-tick push as
    // available — the FIFO presents the natural one-cycle latency).
    mem_responses_.commit();
    mem_write_acks_.commit();
    // Cross-stage / CDC request FIFO between the DRAMSim3 fabric-clock and
    // DRAM-clock halves. The fabric half staged chunk pushes (up to
    // chunks_per_line per submit); the DRAM half staged per-tick pops (up
    // to ticks_per_fabric_ pops via the pops_ counter). Both apply
    // atomically here at the fabric-cycle boundary, presenting the
    // documented one-fabric-cycle traversal latency. A no-op when the
    // fixed-latency backend is active (no producer / no consumer touches
    // the slot).
    dramsim3_request_fifo_.commit();
}

void TimingModel::discard_writeback_results() {
    // consume_result() on the fixed-latency units (ALU/MUL/SFU) is a pure
    // read — both writeback ranks are plain double-buffered pipeline registers
    // that self-clear: the panic-path evaluate() assigns the result rank fresh
    // ({valid:false} when idle) and stages the skid rank from the result
    // rank's committed value, and commit() flips both, so a stale entry drains
    // out of the pair within two panic cycles with no explicit discard. The
    // arbiter's flush() at panic entry cleared its registered stall and the
    // arbiter never evaluates in the panic branch, so no unit's commit is
    // frozen here and the drain always converges.
    //
    // The gather buffer, the divide unit, and the SharedMemoryUnit DO retain
    // state (their result_buffer_ / completion slot do not self-clear), so
    // each must be drained here. Each consume_result() stages a
    // release/pop/drain via a backward wire that the source's commit() (run
    // later this panic tick) applies, so one entry drains per panic cycle --
    // and the wb_arbiter does not run in the panic branch, so nothing else
    // consumes them. current_has_result() is committed state, so the drain
    // converges.
    if (gather_file_->current_has_result()) {
        gather_file_->consume_result();
    }
    if (div_->current_has_result()) {
        div_->consume_result();
    }
    if (shared_mem_unit_->current_has_result()) {
        shared_mem_unit_->consume_result();
    }
}

bool TimingModel::all_warps_done() const {
    for (uint32_t w = 0; w < config_.num_warps; ++w) {
        if (warps_[w].active_.current()) {
            return false;
        }
    }
    return true;
}

bool TimingModel::tick() {
    cycle_++;
    stats_.total_cycles = cycle_;

    // The single-SM grid join: the grant standing at the pin this cycle is
    // consumed before anything evaluates, exactly where the lockstep machine
    // consumes its node's (multi_sm_machine.cpp step 1).
    consume_self_gbar_release();

    // MEMORY boundary capture: open the cycle's staging window. The memory
    // ordering unit is never frozen by the writeback stall, so this cycle
    // number is the record's own time base -- the stream has no logical clock
    // and no STALL analogue (schema sec 4.6).
    if (memory_boundary_trace_) {
        memory_boundary_trace_->begin(cycle_);
        memory_boundary_trace_->begin_cycle(cycle_);
    }

    // Per-warp ECALL deactivation Wire — top-of-tick de-assert
    // (next_redirect_ convention). On a stalled re-evaluation the wire
    // re-asserts when the ECALL path re-fires below; on cycles with no
    // ECALL retirement it stays de-asserted and the copy fetch registers
    // of it is clear.
    deactivation_request_.reset();
    // Per-warp instruction-buffer flush-request Wire — top-of-tick
    // de-assert. FetchStage::apply_redirect() drives bits during its
    // evaluate(); the per-warp instr_buffer.commit() at the end of this
    // tick reads the value. On a tick with no redirect the wire stays
    // de-asserted and every per-warp commit is a normal
    // apply-staged-ops path.
    instr_buffer_flush_request_.reset();
    // Panic issue-inhibit Wire (defect D2) — top-of-tick de-assert. Driven
    // below by the top-of-tick panic observation on the cycle a fault fires the
    // trigger; read by scheduler.evaluate() the same tick. Reset here so a tick
    // with no trigger leaves it inert.
    panic_issue_inhibit_.reset();

    for (uint32_t w = 0; w < config_.num_warps; ++w) {
        if (warps_[w].active_.current()) {
            stats_.warp_cycles_active[w]++;
        }
        // Observation-only peak of the per-warp outstanding-tensor counter
        // (Stats::tensor_outstanding_peak). Sampled from COMMITTED scoreboard
        // state at the top of the tick, before any of this cycle's issues or
        // completions stage into next_, so it never double-counts on a
        // writeback-stall re-evaluation.
        const uint64_t outstanding = scoreboard_.current_outstanding_tensor(w);
        if (outstanding > stats_.tensor_outstanding_peak) {
            stats_.tensor_outstanding_peak = outstanding;
        }
    }

    if (panic_->is_active()) {
        // Seed the gather buffer's double-buffered fill presentation
        // (next_buffers_ = current_buffers_) before evaluate() applies a
        // claim or cache.evaluate() deposits a FILL. The cache and memory
        // backends do not need a seed phase here: their PulseReg<T> cmd /
        // request slots reset to T{} as part of PulseReg::commit() at the
        // end of each tick, so a cycle on which the producer is silent
        // latches T{} into current_ automatically.
        gather_file_->seed_next();
        // Seed coalescing's durable Reg state.
        coalescing_->seed_next();
        if (ideal_ldst_) ideal_ldst_->seed_next();
        // Seed per-warp pc_ / active_ Regs. panic_->evaluate()'s step 3
        // will set_next(false) for every warp; absent that write, seed
        // copies current_ forward unchanged.
        for (auto& warp : warps_) {
            warp.seed_next();
        }
        // Seed the panic FSM's Regs so evaluate() reads start-of-cycle
        // committed state and stages transitions via set_next() /
        // next_mut() onto seeded next_ slots.
        panic_->seed_next();
        // Seed the scoreboard: tensor completions continue during the
        // panic drain (tensor_->commit() below stages
        // decrement_outstanding_tensor into the scoreboard's next_ slot),
        // and the drain check (execution_units_drained ->
        // tensor_counters_drained) reads COMMITTED counters. Without this
        // seed/commit pair the staged decrements never latch, the drain
        // check keeps seeing stale outstanding counts, and every
        // tensor-outstanding panic waits out the full MAX_DRAIN_CYCLES
        // escape hatch instead of detecting quiescence.
        scoreboard_.seed_next();
        // Apply any deferred claim before cache evaluates so that
        // FILL/secondary writes deposited this cycle observe the
        // freshly-applied claim metadata. In the panic path this is a no-op
        // when the prior cycle's coalescing flushed.
        gather_file_->evaluate();
        cache_->evaluate();
        // PanicController queries the wired drained_query_ callable inside
        // evaluate(). The callable composes execution_units_drained() from
        // committed-state accessors.
        panic_->evaluate();

        alu_->evaluate();
        mul_->evaluate();
        // The copy engine evaluates BEFORE both the TensorUnit and the
        // SharedMemoryUnit for the same reason the TensorUnit does: it is the
        // backward producer of the same-cycle SMEM write-port acquire wire
        // (next_smem_write_acquire, spec sec 5.7) that the SharedMemoryUnit's
        // store-pop gate reads. Its other inputs are committed reads.
        copy_engine_->evaluate();
        tensor_->evaluate();
        div_->evaluate();
        sfu_->evaluate();
        ldst_->evaluate();
        shared_mem_unit_->evaluate();
        // The idealized path stands in CoalescingUnit's exact sweep
        // position when it is present; the real coalescer never evaluates.
        if (ideal_ldst_) ideal_ldst_->evaluate(); else coalescing_->evaluate();
        // Stage split for the DRAMSim3 backend — fabric-clock half first
        // (drains the request PulseRegs, stages chunk pushes on the
        // cross-stage request_fifo_), then DRAM-clock half (ClockTick loop;
        // stages per-tick pops and completion pushes). FixedLatencyMemory
        // does all work in the fabric half; evaluate_dram is a no-op.
        // Sequenced before drain_write_buffer to preserve the memory-ordering
        // carve-out.
        mem_if_->evaluate_fabric();
        mem_if_->evaluate_dram();
        cache_->drain_write_buffer();

        discard_writeback_results();

        alu_->commit();
        mul_->commit();
        tensor_->commit();
        copy_engine_->commit();
        div_->commit();
        sfu_->commit();
        ldst_->commit();
        shared_mem_unit_->commit();
        if (ideal_ldst_) ideal_ldst_->commit(); else coalescing_->commit();
        cache_->commit();
        mem_if_->commit();
        gather_file_->commit();
        // Latch the scoreboard AFTER tensor_->commit() (which stages this
        // cycle's completion decrement), mirroring the non-panic commit
        // order, so the next panic tick's drain check reads the decremented
        // committed counters. The wb_arbiter's stall wire was reset by its
        // flush() at panic entry and the arbiter never evaluates in this
        // branch, so tensor completions are never stall-frozen here.
        scoreboard_.commit();
        // Latch the panic FSM's Regs. Ungated by design — the panic flow
        // runs independently of the writeback-stall gate. Sequenced before
        // record_cycle_trace(false) below so the post-commit snapshot reads
        // the freshly-latched is_active() / step() / panic_warp() /
        // panic_pc() values.
        panic_->commit();
        // Apply per-warp instr_buffer staged ops (rare in panic path —
        // decode/scheduler typically idle — but kept for consistency with
        // the non-panic commit phase). Honor a same-tick flush request from
        // fetch.apply_redirect(). fetch.evaluate() does not run in the
        // panic branch, so the wire is always de-asserted here — but the
        // parameterized call shape matches the non-panic branch for
        // discipline. Also commit per-warp pc_ / active_. In the panic flow
        // pc_ never changes (fetch does not run), so its commit is
        // idempotent; active_ flips false at step 3 and that flip is
        // visible to the post-commit snapshot below.
        const auto& flush_bits_panic = instr_buffer_flush_request_.value();
        for (uint32_t w = 0; w < config_.num_warps; ++w) {
            warps_[w].instr_buffer.commit(flush_bits_panic[w]);
            warps_[w].commit();
        }
        // Ungated cross-stage FIFO commit pass. In the panic branch
        // ldst_->evaluate / coalescing_->evaluate still run and may stage
        // push/pop intents (the drain semantics rely on this —
        // execution_units_drained() polls FIFO empty), so this pass applies
        // them every panic-branch tick.
        commit_cross_stage_fifos();

        // Close the MEMORY boundary capture's staging window. The panic branch
        // still runs the whole memory ordering unit, so its cycles are
        // captured like any other.
        if (memory_boundary_trace_) memory_boundary_trace_->commit_cycle();

        record_cycle_trace(false);
        step_self_gbar_join();

        if (panic_->is_done()) {
            return false;
        }
        return true;
    }

    // The freeze level of THIS tick (the arbiter's registered stall, spec sec
    // 4.7), sampled before any commit flips it: the panic-flush compensation
    // below needs to know whether the issue face was pulled this tick.
    const bool frozen_tick = wb_arbiter_->current_writeback_stalled();

    scoreboard_.seed_next();
    // REGISTERED branch-shadow tracker: seed next_ from current_ so
    // unmodified slots carry forward; scheduler.evaluate() reads current_
    // (via tracker.current_in_flight) and may write next_
    // (note_branch_issued on issue), alu.evaluate() may write next_
    // (note_resolved_correctly on correct-prediction resolve),
    // fetch.evaluate() may write next_ (note_redirect_applied on
    // mispredict-redirect apply), and tracker.commit() flips at end-of-cycle
    // alongside scoreboard_.commit().
    branch_tracker_.seed_next();

    // Explicit double-buffering for the issue/execute stages. seed_next()
    // copies each stage's internal carry-forward fields current_* -> next_*
    // before any evaluate() runs, making the "next_* == current_* on entry
    // to evaluate()" precondition explicit and unconditional. The writeback
    // stall relies on it to genuinely freeze a stalled stage. Units with no
    // carry-forward state (ALUUnit) have an empty body. WarpScheduler is in
    // the set — every in-place-mutated scheduler register (rr_pointer_,
    // unit_busy_, bitmap_head_, writeback_bitmap_)
    // is a Reg<T> whose mutation in evaluate() applies to next_. On a
    // writeback-stall cycle evaluate() early-returns and commit_all() is
    // gated, so seed_next() re-runs idempotently next tick.
    scheduler_->seed_next();
    opcoll_->seed_next();
    alu_->seed_next();
    mul_->seed_next();
    tensor_->seed_next();
    copy_engine_->seed_next();
    div_->seed_next();
    sfu_->seed_next();
    ldst_->seed_next();
    shared_mem_unit_->seed_next();

    // Explicit double-buffering for the DecodeStage pending slot.
    // seed_next() copies current_pending_ -> next_pending_ so the
    // cross-stage accessors (current_busy / current_pending_warp /
    // pending_entry) return genuinely committed state, making the
    // fetch->decode READY/STALL edge sweep-order-independent. FetchStage
    // already exposes only committed state via its current_output_
    // double-buffered register, so it needs no seed_next() of its own.
    decode_->seed_next();

    // Seed the gather buffer's double-buffered fill presentation.
    // seed_next() copies current_buffers_ -> next_buffers_ so the cache's
    // per-cycle FILL/secondary/HIT try_write() calls accumulate onto
    // committed state and consume_result() is a pure read of
    // current_buffers_. This makes the cache -> gather -> wb_arbiter
    // forward edge a REGISTERED edge whose result is independent of
    // wb_arbiter's sweep position. Unlike the issue/execute stages above,
    // the gather buffer is NOT frozen by the writeback stall — it
    // seed_next()s and commit()s every cycle.
    gather_file_->seed_next();
    // Seed per-warp pc_ / active_ so unmodified warps carry their committed
    // value forward. Fetch is the sole writer of pc_ (and writes only for
    // the one warp it picks); active_ is written by the ECALL-retirement
    // block below for the one retiring warp. Warps not touched this cycle
    // latch current_ -> next_ via seed, so their commit() at end-of-tick is
    // a no-op identity flip.
    for (auto& warp : warps_) {
        warp.seed_next();
    }
    // CoalescingUnit's durable fields (slots_, senior_sel_, cmd_in_flight_)
    // are Reg<T>; seed_next() copies current_ -> next_ for evaluate()'s
    // in-place mutation. WritebackArbiter::entry_ is also Reg<T> but evaluate()
    // unconditionally writes next_ (set_next(nullopt) at the top), so the
    // post-commit equality suffices and it needs no explicit seed_next.
    coalescing_->seed_next();
    if (ideal_ldst_) ideal_ldst_->seed_next();

    // Seed the panic FSM's Regs even on the non-panic branch, so the
    // subsequent trigger() call (below) stages onto a freshly-seeded next_
    // slot. Without the seed, set_next() still works (trigger writes all
    // explicitly), but a same-tick commit_all() pairing would drift next_
    // from current_ across cycles in which panic stays inactive. seed_all()
    // is idempotent.
    panic_->seed_next();

    // Functional-panic observation (spec §4.8, contract §1). EVERY fault now
    // registers inside FunctionalModel::execute() at issue: a uniform-only op
    // under a partial mask (cause 0x3), a non-uniform JALR (0x4), a divergent
    // branch past the stack depth (0x5), a divergent branch with no armed
    // SETRPC (0x6), or an EBREAK (r31-lane-0 cause). Each latches
    // FunctionalModel::is_panicked() but does NOT retire the offending warp.
    // Without observing it here the timing pipeline would spin forever on a
    // never-retired warp (run(0) never returns). This is a REGISTERED
    // observation: the fault was latched during last cycle's scheduler issue,
    // behind the branch-shadow issue gate, so it is provably on the committed
    // path — a wrong-path EBREAK never reaches issue and so never latches.
    // trigger_functional() drains and halts (STATUS.DONE/STATUS.PANIC),
    // preserving the already-latched cause. On the same cycle, drive
    // panic_issue_inhibit_ so scheduler.evaluate() (later in this tick) issues
    // nothing — closing the boundary-cycle commit window (defect D2) — and arm
    // pending_panic_flush_ so the commit-phase cascade flushes the pipeline.
    bool panic_triggered_this_tick = false;
    if (!panic_->is_active() && func_model_.is_panicked()) {
        panic_->trigger_functional(func_model_.panic_warp(),
                                   func_model_.panic_pc(),
                                   func_model_.panic_cause());
        pending_panic_flush_.drive(true);
        panic_issue_inhibit_.drive(true);
        panic_triggered_this_tick = true;
    }

    // -------------------------------------------------------------------
    // Tick discipline. See resources/timing_discipline.md for the full
    // contract.
    //
    // Each non-panic tick has three phases:
    //
    // 1. seed phase. Every RegisteredStage's `seed_next()` (or
    //    `seed_all()`) copies committed `current_*` slots into staged
    //    `next_*` slots so that evaluate() reads a coherent start-of-cycle
    //    snapshot. Driven near the top of tick() for scoreboard,
    //    branch_tracker, opcoll, the six units, decode, scheduler,
    //    coalescing, panic, gather_file, each per-warp WarpState, and the
    //    cross-stage RegFifo peers.
    //
    // 2. evaluate phase. BACK-TO-FRONT pipeline order: every
    //    combinational-backward producer is placed ahead of its consumer,
    //    and every REGISTERED forward edge reads committed (current_*)
    //    state. Order:
    //      wb_arbiter
    //      gather_file
    //      {cache.evaluate -> mem_if.evaluate -> cache.drain_write_buffer}
    //      coalescing
    //      alu / mul / div / sfu / ldst
    //      opcoll
    //      fetch
    //      decode
    //      scheduler
    //    Two amendments to the literal back-to-front tail:
    //      * fetch.evaluate() runs BEFORE scheduler.evaluate() (a
    //        documented ordering carve-out). The scheduler's evaluate()
    //        stages an instr_buffer.stage_pop(); the pop applies at the
    //        per-warp instr_buffer.commit() at the end of this tick.
    //        fetch's will_be_full check reads COMMITTED occupancy
    //        (start-of-cycle) and so does NOT credit a same-cycle pop.
    //        fetch-before-scheduler is preserved for sweep-order stability.
    //      * the execution units evaluate BEFORE fetch/decode/scheduler.
    //        Required so the combinational ALU->fetch/decode redirect works
    //        (ALU resolves before the frontend reads the redirect).
    //    The cache/mem_if/drain_write_buffer triple stays one ordering unit
    //    — its internal order is preserved. A SYSTEM/ECALL retirement step
    //    runs between opcoll.evaluate and fetch.evaluate.
    //
    // 3. commit phase. Every stage flips its next_* into current_*, except
    //    the issue/execute stages (the six units, opcoll, scheduler) which
    //    self-gate their commit() on the freeze sample each took at the top
    //    of its own evaluate() — a frozen stage skips the flip and holds.
    //    Cross-stage RegFifos commit via commit_cross_stage_fifos().
    //    PanicController and the per-warp WarpStates also commit here. No
    //    stage reads another's committed state inside commit(), so commit
    //    order is for traceability only.
    // -------------------------------------------------------------------

    // wb_arbiter first — two reasons, neither of them the writeback stall
    // (which is REGISTERED out of the arbiter and consumed a cycle later, so
    // its readers do not care where the arbiter runs): it drives the
    // combinational-backward next_busy() the panic controller's drained query
    // reads, and it owns the ISSUE/WRITEBACK boundary-capture window that the
    // OperandCollector's commit stages into. It reads each source's committed
    // current_has_result() and consume_result() is a pure read of committed
    // state — the gather buffer's release is staged into next_release_ and
    // applied at gather_file.commit() — so the arbiter's position relative to
    // cache/gather_file is irrelevant.
    wb_arbiter_->evaluate();

    // Apply deferred claim from prior cycle before cache evaluates.
    // gather_file.evaluate() consumes current_claim_request_ (latched at
    // last cycle's commit), setting buf.busy and metadata so that any
    // same-cycle FILL/secondary write into this buffer sees correct state.
    gather_file_->evaluate();

    // Memory ordering unit: cache.evaluate -> mem_if.evaluate_fabric ->
    // mem_if.evaluate_dram -> cache.drain_write_buffer kept contiguous in
    // their relative order. cache.evaluate asserts the
    // combinational-backward next_cmd_ready signal that coalescing reads
    // below for the valid/ready cmd handshake, so the quadruple runs
    // ahead of coalescing. (next_stalled / next_stall_reason are cache
    // sibling Wires retained for trace classification — not consulted by
    // coalescing's handshake.)
    //
    // mem_if.evaluate splits into a fabric-clock half and a DRAM-clock
    // half. Fabric half drains the PulseReg<PendingMemoryRequest> request
    // slots and stages chunk pushes onto the TimingModel-owned
    // dramsim3_request_fifo_; DRAM half walks the phase_/ClockTick loop,
    // stages per-tick pops on the FIFO, and stages completion pushes onto
    // mem_responses_ / mem_write_acks_. The fabric->DRAM sweep ordering,
    // combined with the cross-stage RegFifo committed at end-of-tick, gives
    // the natural one-fabric-cycle CDC traversal latency.
    // FixedLatencyMemory leaves evaluate_dram a no-op (single-clock backend).
    cache_->evaluate();
    mem_if_->evaluate_fabric();
    mem_if_->evaluate_dram();
    cache_->drain_write_buffer();

    // Coalescing reads cache's combinational next_cmd_ready (the
    // valid/ready cmd handshake asserted by cache.evaluate above) and
    // committed LDST FIFO occupancy. cache.evaluate() already deposited
    // any FILL into the gather buffer (FILL has port priority); HIT
    // writes staged here stall one cycle if FILL won the port this
    // cycle. Producer-side retry on !next_cmd_ready lives entirely in
    // coalescing's own (slots_, senior_sel_, cmd_in_flight_) state.
    //
    // The idealized global load/store path, when configured, stands in this
    // exact sweep position and the real coalescer never evaluates — so it
    // inherits the same relationship to the gather buffer's claim-apply
    // (position #2) and to the writeback arbiter that the coalescer has.
    if (ideal_ldst_) ideal_ldst_->evaluate(); else coalescing_->evaluate();

    // The copy engine evaluates AFTER the cache / memory-interface carve-out
    // above -- so it observes the cache's claim on the shared read-request
    // slot and this cycle's committed responses (spec sec 5.3.4) -- and
    // BEFORE both the TensorUnit and the SharedMemoryUnit, so its
    // combinational-backward write-port acquire wire (next_smem_write_acquire,
    // spec sec 5.7) is driven before its consumer reads it. It also reads the
    // TensorUnit's committed read-port grant (single-port fallback ordering
    // streamer > engine > SIMT), a REGISTERED read that constrains nothing.
    copy_engine_->evaluate();

    // TensorUnit evaluates BEFORE SharedMemoryUnit: it is the backward
    // producer of the same-cycle SMEM-ownership acquire wire
    // (next_smem_acquire, spec §5.7) that the SharedMemoryUnit's idle-pop
    // gate reads -- the standard producer-before-consumer ordering for a
    // combinational-backward Wire. Its other inputs (opcoll output, the
    // SharedMemoryUnit's stream-port-busy state) are committed reads, so
    // hoisting it out of the unit block below changes nothing else.
    tensor_->evaluate();

    // SharedMemoryUnit is the consumer of the SECOND cross-stage AGU FIFO
    // (the shared-memory path); it sits in dataflow parallel to the
    // coalescing -> cache -> gather-buffer chain. As a writeback source it is
    // STRUCTURALLY EXEMPT from the freeze domain (spec §4.7 / §5.7,
    // timing_discipline.md rows 16+20): its commit (below) does NOT gate on
    // the arbiter's registered writeback stall -- the BRAM read pipeline is
    // independent of the GPRF write port. Its only hold is the loser-holds mechanic against the
    // gather buffer (it re-presents result_buffer_ on any cycle the arbiter
    // does not call consume_result()). Placed alongside coalescing in the
    // sweep so its consume-from-FIFO step runs in the same back-to-front
    // position as the global-memory consumer.
    shared_mem_unit_->evaluate();

    // REGISTERED opcoll->unit edge — each unit's evaluate() pulls
    // opcoll_->current_output() and self-selects by target_unit; no
    // tick-level dispatch glue. Branch resolution stays inside
    // ALUUnit::evaluate(). Units evaluate before the frontend so the
    // combinational ALU->frontend redirect works.
    alu_->evaluate();
    mul_->evaluate();
    div_->evaluate();
    sfu_->evaluate();
    ldst_->evaluate();

    // REGISTERED scheduler->opcoll edge — opcoll's evaluate() pulls
    // scheduler_->current_output() itself; no tick-level accept glue.
    opcoll_->evaluate();

    // SYSTEM (ECALL) retirement. SYSTEM has no execution unit, so the
    // warp-deactivation is done here off opcoll's committed output. The
    // opcoll is frozen during a writeback stall, so re-running this on a
    // stalled cycle is idempotent (deactivating an already-inactive warp is
    // a no-op).
    //
    // active_ is Reg<bool>. Stage the deactivation via set_next(false) so
    // commit() flips it at the cycle boundary (the scheduler's residency
    // view). The front end takes the same event through the
    // deactivation_request_ Wire (reset at top-of-tick, driven here on the
    // retiring warp's bit), which fetch registers once at its boundary and
    // applies a cycle later — so the retiring warp stays in the fetch scan
    // through this cycle and the next, and any word it wins is doomed
    // (spec §4.2). On a writeback-stalled cycle the wire is reset at the
    // next tick's top and re-driven from the still-pending opcoll output —
    // idempotent.
    if (const auto& dispatched = opcoll_->current_output()) {
        if (dispatched->decoded.target_unit == ExecUnit::SYSTEM &&
            dispatched->trace.is_ecall) {
            warps_[dispatched->warp_id].active_.set_next(false);
            auto bits = deactivation_request_.value();
            bits[dispatched->warp_id] = true;
            deactivation_request_.drive(bits);
        }
    }

    // Frontend last, in fetch -> decode -> scheduler order. fetch precedes
    // scheduler (the ordering carve-out above): fetch reads committed
    // instr_buffer occupancy and must not see scheduler's same-cycle pop.
    fetch_->evaluate();
    decode_->evaluate();

    // EBREAK detection does not short-circuit the tick. EBREAK is issue-
    // consumed by the scheduler like BARRIER (spec §4.8): scheduler.evaluate()
    // runs func_model_.execute() for it, which latches the whole-SM panic. The
    // *next* tick's top-of-tick observation (above) sees is_panicked(), calls
    // trigger_functional(), and arms pending_panic_flush_ (honored by the
    // commit-phase scheduler/opcoll/gather_file/wb_arbiter -> flush() cascade)
    // plus panic_issue_inhibit_ (which suppresses that next tick's issue).

    // Scheduler samples current_writeback_stalled() at the top of evaluate()
    // (early-return on a frozen cycle) and produces next_output_.
    scheduler_->evaluate();

    fetch_->commit();
    decode_->commit();
    scheduler_->commit();
    opcoll_->commit();
    alu_->commit();
    mul_->commit();
    tensor_->commit();
    copy_engine_->commit();
    div_->commit();
    sfu_->commit();
    ldst_->commit();
    shared_mem_unit_->commit();
    if (ideal_ldst_) ideal_ldst_->commit(); else coalescing_->commit();
    cache_->commit();
    mem_if_->commit();
    wb_arbiter_->commit();
    // The gather buffer's write-port scratch must be cleared after the
    // arbiter observes current_has_result() for this cycle.
    gather_file_->commit();
    // Latch the panic FSM's Regs. Ungated by design — the panic flow runs
    // independently of the writeback-stall gate. On a non-panic tick that
    // did not trigger, commit_all() is an identity flip; on a tick that
    // called panic_->trigger, commit latches active_=true and the
    // diagnostic fields so the next tick observes panic active and enters
    // the panic branch.
    panic_->commit();
    // Apply each warp's staged instr_buffer push (from decode.evaluate) and
    // pop (from scheduler.evaluate). The buffer commit is pop-then-push,
    // capacity-checked.
    //
    // Honor a same-tick flush request from fetch.apply_redirect(). If the
    // warp's bit is asserted, the commit clears the buffer and discards any
    // same-cycle staged push/pop — the wrong-path state vanishes at this
    // tick's cycle boundary.
    //
    // Commit each warp's pc_ / active_. pc_ flipped only for the one warp
    // fetch picked this cycle (others' next_ == current_ via seed); active_
    // flipped only for the one warp that retired an ECALL this cycle.
    const auto& flush_bits = instr_buffer_flush_request_.value();
    for (uint32_t w = 0; w < config_.num_warps; ++w) {
        warps_[w].instr_buffer.commit(flush_bits[w]);
        warps_[w].commit();
    }
    // Panic-flush counter compensation, staged BEFORE the scoreboard commit
    // below so it latches this same tick (the panic branch's seed_next()
    // would discard a post-commit staged write next tick). A TMMA/TMEMLD/
    // TMEMZ increments its warp's outstanding-tensor counter at ISSUE, but
    // the decrement only fires from the TensorUnit's completion — and the
    // two ops possibly still in the issue->accept travel window (the
    // scheduler's committed output slot, issued this tick, and the opcoll's
    // committed output slot, issued last tick) are dropped by the
    // pending_panic_flush_ cascade at the end of this tick and never reach
    // the unit. Without compensation their counters leak and the panic
    // drain's tensor_counters_drained() check can never see zero — forcing
    // the MAX_DRAIN_CYCLES escape hatch. (Ops the TensorUnit already
    // accepted are no longer in these slots — post-commit, each slot holds
    // only the not-yet-consumed op — so no completion double-decrements.)
    if (pending_panic_flush_.value()) {
        // Three slots hold an op past its pick and short of the unit: the
        // scheduler's SELECT->ACT rank, its issue face, and the opcoll's
        // output register. The face and the opcoll's output are ONE record
        // on an unfrozen tick -- the collector pulled the face this tick and
        // the record it held before was accepted by its unit this same tick
        // -- so the face is compensated separately only when the tick was
        // frozen (nothing pulled, nothing accepted: three distinct records).
        const bool face_is_distinct = frozen_tick;
        if (const auto& picked = scheduler_->current_act_output();
            picked && picked->decoded.target_unit == ExecUnit::TENSOR) {
            scoreboard_.decrement_outstanding_tensor(picked->warp_id);
        }
        if (const auto& issued = scheduler_->current_output();
            face_is_distinct && issued &&
            issued->decoded.target_unit == ExecUnit::TENSOR) {
            scoreboard_.decrement_outstanding_tensor(issued->warp_id);
        }
        if (const auto& dispatched = opcoll_->current_output();
            dispatched && dispatched->decoded.target_unit == ExecUnit::TENSOR) {
            scoreboard_.decrement_outstanding_tensor(dispatched->warp_id);
        }
        // The same compensation for CPASYNC (spec sec 4.6.2): it increments
        // the warp's outstanding-COPY counter at ISSUE, and a descriptor
        // still in the issue->accept travel window is dropped by the flush
        // cascade and never reaches the engine. Without this the counter
        // leaks and copy_counters_drained() can never see zero.
        if (const auto& picked = scheduler_->current_act_output();
            picked && picked->decoded.target_unit == ExecUnit::COPY) {
            scoreboard_.decrement_outstanding_copy(picked->warp_id);
        }
        if (const auto& issued = scheduler_->current_output();
            face_is_distinct && issued &&
            issued->decoded.target_unit == ExecUnit::COPY) {
            scoreboard_.decrement_outstanding_copy(issued->warp_id);
        }
        if (const auto& dispatched = opcoll_->current_output();
            dispatched && dispatched->decoded.target_unit == ExecUnit::COPY) {
            scoreboard_.decrement_outstanding_copy(dispatched->warp_id);
        }
    }
    scoreboard_.commit();
    // Flip branch-shadow tracker. Sequenced after every stage that may have
    // written into next_ (scheduler note_branch_issued on issue; alu
    // note_resolved_correctly on correct-prediction resolve; fetch
    // note_redirect_applied on mispredict-redirect apply), and after every
    // reader's evaluate() has already observed current_ from this same
    // cycle.
    branch_tracker_.commit();
    // Ungated cross-stage FIFO commit pass. Applies the addr-gen FIFO's
    // pop-then-push atomically. Neither the FIFOs nor their producer
    // (LdStUnit) nor their consumers are in the writeback freeze domain
    // (spec §4.7): a frozen cycle pushes and pops like any other.
    commit_cross_stage_fifos();

    // Panic-flush cascade at the commit-phase boundary.
    // pending_panic_flush_ was armed at the top of this tick when
    // func_model_.is_panicked() was observed (a fault registered at last
    // cycle's issue). Each stage's flush() body matches its reset() body for
    // the panic case. The branch_tracker is also reset to its pre-panic clean
    // state.
    if (pending_panic_flush_.value()) {
        scheduler_->flush();
        opcoll_->flush();
        gather_file_->flush();
        wb_arbiter_->flush();
        // The SharedMemoryUnit is not flushed: its in-flight access completes
        // naturally during the drain, like the tensor and copy engines' work
        // (and unlike the flushed gather file), and it holds nothing against
        // the scheduler's clock.
        branch_tracker_.reset();
        // The cross-stage AGU FIFOs (addr_gen_fifo_ and shared_mem_fifo_) are
        // intentionally NOT cleared here. The panic controller's step-2 drain
        // polls execution_units_drained() -- which checks
        // ldst_->current_fifo_empty() AND shared_mem_fifo_.current_empty() --
        // until quiescent, so any in-flight entries naturally drain during
        // the panic-branch ticks that follow.
        pending_panic_flush_.reset();
    }

    // Close the MEMORY boundary capture's staging window: every producer of
    // this cycle's records has evaluated by now.
    if (memory_boundary_trace_) memory_boundary_trace_->commit_cycle();

    if (trace_enabled_) {
        trace_cycle();
    }
    record_cycle_trace(panic_triggered_this_tick);
    step_self_gbar_join();

    // §6.5's DONE at soc scope: the SM's own drain (pipeline_drained reads
    // the port's SM-face idle) AND the port seam's — posted writes past the
    // seam completed. A single-port backend's seam idle is its idle, so the
    // single-SM attach is unchanged; behind a splitter this is the term the
    // multi-SM machine reads too, so a lone SM over the F2 path drains the
    // same way the CL core's DONE join does.
    if (current_sm_done() && mem_if_->current_port_idle()) {
        return false;
    }

    return true;
}

// A memory-class op (LDST, tensor, copy) that has been picked but has not
// yet reached its unit -- on the scheduler's act rank, on the issue face, or
// held in the operand collector -- is in flight for the §4.9.1 drain term
// exactly as the RTL's dispatch-face busy is: a grid barrier consumed the
// cycle after such an op must not read the memory path idle and invalidate
// the L1 under a fill that has not yet been requested.
bool TimingModel::memory_op_in_transit() const {
    auto is_memory_op = [](const DecodedInstruction& d) {
        return d.target_unit == ExecUnit::LDST || d.target_unit == ExecUnit::TENSOR ||
               d.target_unit == ExecUnit::COPY;
    };
    const auto& act = scheduler_->current_act_output();
    if (act.has_value() && is_memory_op(act->decoded)) return true;
    const auto& face = scheduler_->current_output();
    if (face.has_value() && is_memory_op(face->decoded)) return true;
    const auto& held = opcoll_->current_output();
    if (held.has_value() && is_memory_op(held->decoded)) return true;
    return opcoll_->current_busy();
}

bool TimingModel::gbarrier_drained() const {
    return !memory_op_in_transit() &&
           !tensor_->current_busy() && tensor_counters_drained() &&
           !copy_engine_->current_busy() && copy_counters_drained() &&
           !ldst_->current_busy() && !ldst_->current_push_pending() &&
           ldst_->current_fifo_empty() &&
           !shared_mem_unit_->current_busy() &&
           shared_mem_fifo_.current_empty() &&
           coalescing_->is_idle() &&
           (!ideal_ldst_ || ideal_ldst_->is_idle()) &&
           !gather_file_->current_file_busy() &&
           cache_->is_idle() &&
           mem_if_->is_idle();
}

bool TimingModel::current_gbarrier_ready() const {
    return scheduler_->current_gbar_all_arrived() && gbarrier_drained();
}

bool TimingModel::current_gbarrier_all_arrived() const {
    return scheduler_->current_gbar_all_arrived();
}

void TimingModel::release_gbarrier() {
    scheduler_->release_gbarrier();
    // Flash-invalidate L1 before any released warp can issue a load (spec
    // §4.9.1): the preceding epoch's lines may have been overwritten by another
    // SM, so a hit on one would serve a stale line. This is the launch path's
    // cold-cache state, reached the same way — `reset()` — and it is sound
    // precisely because readiness required the SM to be drained: the MSHR file,
    // write buffer and transport this also clears are already empty, so the tag
    // array is the only state that actually changes.
    cache_->reset();
}

void TimingModel::consume_self_gbar_release() {
    if (self_node_ == nullptr) return;
    // A panicked SM is halting, not synchronizing: its warps may sit parked
    // while the panic drain runs, and a grant there would clear a plane of a
    // machine that is never going to cross.
    if (self_node_->current_release() && !func_model_.is_panicked()) {
        release_gbarrier();
    }
    // The parked / ready-wait census the lockstep machine keeps per SM, read
    // from the state the tick starts from — after the grant, so the
    // consuming cycle is not counted as parked.
    if (scheduler_->current_gbar_all_arrived()) {
        stats_.gbarrier_parked_cycles++;
        if (self_face_.current_ready()) stats_.gbarrier_ready_wait_cycles++;
    }
}

void TimingModel::step_self_gbar_join() {
    if (self_node_ == nullptr) return;
    // The join's registered ranks in the lockstep machine's order: the node
    // over last cycle's captured face, then the face over this cycle's
    // committed planes. The single port's seam idle is its own idle, which
    // the drain conjunction already reads.
    std::vector<GbarSyncNode::Inputs> in(1);
    in[0].ready = self_face_.current_ready();
    in[0].drained = self_face_.current_drained();
    in[0].inactive = all_warps_done();
    self_node_->step(in);
    GbarSmFace::Inputs fi;
    fi.all_arrived = scheduler_->current_gbar_all_arrived();
    fi.drained = gbarrier_drained();
    fi.release_taken = self_node_->current_release();
    self_face_.step(fi);
}

TimingModel::RunStatus TimingModel::run(uint64_t max_cycles) {
    if (config_.num_sms <= 1 && soc_seam_applies(config_)) return run_in_soc(max_cycles);
    while (tick()) {
        // Grid-barrier hand-back (spec sec 4.9.1) in a multi-SM run driven
        // through run(): the trace stays open — the caller releases this SM
        // and calls run() again to continue the same simulation. A single SM
        // owns its join inside tick() and never hands back. A panicked SM is
        // halting, not synchronizing: its warps may sit parked while the
        // panic drain runs, and handing the machine back there would stall
        // the grid on an SM that is never going to cross.
        if (config_.num_sms > 1 && !func_model_.is_panicked() && current_gbarrier_ready()) {
            return RunStatus::GbarReady;
        }
        if (max_cycles > 0 && cycle_ >= max_cycles) return finish_run(true, max_cycles);
    }
    return finish_run(false, max_cycles);
}

TimingModel::RunStatus TimingModel::finish_run(bool exhausted, uint64_t max_cycles) {
    if (exhausted) {
        std::cerr << "Timing model: max cycles reached (" << max_cycles << ")\n";
    }
    finalize_trace();
    return exhausted ? RunStatus::CyclesExhausted : RunStatus::Finished;
}

TimingModel::RunStatus TimingModel::run_in_soc(uint64_t max_cycles) {
    // A lone SM inside the soc composition (the F2 path's CL core) runs as a
    // one-SM lockstep machine: its port is already the link over the
    // splitter (the constructor's make_soc_memory_port()), and the machine
    // adds the control-plane pipes — the launch arriving three cycles in,
    // the grid barrier's join through the pipes, the DONE join seen by the
    // control plane (spec §6.8). The count this model then reports is the
    // machine's: the launch's wall clock as the control plane sees it.
    MultiSmSlot slot;
    slot.timing = this;
    slot.model = &func_model_;
    slot.memory = mem_if_;
    slot.stats = &stats_;
    std::vector<MultiSmSlot> slots{slot};
    MultiSmMachine machine(std::move(slots), config_.soc_link_stages,
                           config_.effective_sim_threads());
    const MultiSmMachine::Status status = machine.run(max_cycles);
    cycle_ = machine.cycle_count();
    stats_.total_cycles = cycle_;
    return finish_run(status == MultiSmMachine::Status::CyclesExhausted, max_cycles);
}

CycleTraceSnapshot TimingModel::build_cycle_snapshot() const {
    CycleTraceSnapshot snapshot;
    snapshot.cycle = cycle_;
    snapshot.num_warps = config_.num_warps;
    snapshot.opcoll_busy = opcoll_->busy();
    if (auto warp = opcoll_->resident_warp()) {
        snapshot.opcoll_warp = *warp;
    }
    snapshot.alu_busy = alu_->busy();
    snapshot.mul_busy = mul_->busy();
    snapshot.mul_pipeline_occupancy = mul_->pipeline_occupancy();
    snapshot.div_busy = div_->busy();
    snapshot.sfu_busy = sfu_->busy();
    snapshot.ldst_busy = ldst_->busy();
    snapshot.ldst_fifo_depth = ldst_->current_fifo_size();
    snapshot.active_mshrs = cache_->active_mshr_count();
    snapshot.secondary_mshrs = cache_->secondary_mshr_count();
    snapshot.pinned_lines = cache_->pinned_line_count();
    snapshot.write_buffer_depth = static_cast<uint32_t>(cache_->write_buffer_size());
    snapshot.panic_active = panic_->is_active();

    const auto& scheduler_diag = scheduler_->current_diagnostics();

    for (uint32_t w = 0; w < config_.num_warps; ++w) {
        auto& warp = snapshot.warps[w];
        warp.warp_id = w;
        // pc_ / active_ are Reg<T>. Snapshots are built post-commit
        // (record_cycle_trace runs after every commit_all / per-warp
        // warp.commit()), so .current() is the freshly-latched value.
        warp.active = warps_[w].active_.current();
        warp.pc = warps_[w].pc_.current();

        if (!warps_[w].active_.current()) {
            warp.state = WarpTraceState::RETIRED;
            continue;
        }

        snapshot.active_warps++;
        warp.state = WarpTraceState::AT_REST;
        warp.rest_reason = scheduler_rest_reason(scheduler_diag[w]);
        if (warp.rest_reason == WarpRestReason::NONE) {
            warp.rest_reason = WarpRestReason::WAIT_FRONTEND;
        }
        // A warp parked at the barrier gets its own timeline state so the
        // at_barrier span (whose width is the arrival skew) is visible distinctly
        // from ordinary round-robin / frontend rest.
        if (warp.rest_reason == WarpRestReason::WAIT_BARRIER) {
            warp.state = WarpTraceState::AT_BARRIER;
        }
        // Same treatment on the grid-barrier plane: the at_gbarrier span's width
        // is the arrival skew plus the wait on the slowest SM in the launch.
        if (warp.rest_reason == WarpRestReason::WAIT_GBARRIER) {
            warp.state = WarpTraceState::AT_GBARRIER;
        }
        if (!warps_[w].instr_buffer.is_empty()) {
            fill_from_decoded(warp, warps_[w].instr_buffer.front().pc,
                              warps_[w].instr_buffer.front().decoded);
        }
    }

    auto set_warp = [&](uint32_t warp_id, WarpTraceState state, WarpRestReason reason,
                        uint32_t pc, uint32_t raw_instruction, ExecUnit unit,
                        uint8_t dest_reg, bool has_mem = false, uint32_t mem_addr = 0,
                        bool coalesced = false, bool branch_taken = false,
                        uint32_t branch_target = 0) {
        if (warp_id >= config_.num_warps) {
            return;
        }
        auto& warp = snapshot.warps[warp_id];
        // Post-commit committed read.
        warp.active = warps_[warp_id].active_.current();
        warp.state = state;
        warp.rest_reason = reason;
        warp.pc = pc;
        warp.raw_instruction = raw_instruction;
        warp.target_unit = unit;
        warp.dest_reg = dest_reg;
        warp.has_memory_address = has_mem;
        warp.first_memory_address = mem_addr;
        warp.coalesced_memory = coalesced;
        warp.branch_taken = branch_taken;
        warp.branch_target = branch_target;
    };

    // Warp-divergence observability companion to set_warp() (spec sec 2.6).
    // Called immediately after set_warp() at the specific call sites below
    // that have direct access to a TraceEvent/WritebackEntry active_mask, so
    // it always decorates the SAME instruction set_warp() just described for
    // that warp this cycle (never a stale one from an earlier call).
    auto set_divergence = [&](uint32_t warp_id, uint32_t active_mask,
                              DivergenceOutcome outcome = DivergenceOutcome::NONE) {
        if (warp_id >= config_.num_warps) {
            return;
        }
        auto& warp = snapshot.warps[warp_id];
        warp.has_active_mask = true;
        warp.active_mask = active_mask;
        warp.div_outcome = outcome;
    };

    if (fetch_->current_output()) {
        const auto& fetch = *fetch_->current_output();
        set_warp(fetch.warp_id, WarpTraceState::FETCH, WarpRestReason::NONE,
                 fetch.pc, fetch.raw_instruction, ExecUnit::NONE, 0);
    }

    if (const auto* pending = decode_->pending_entry()) {
        set_warp(pending->warp_id, WarpTraceState::DECODE_PENDING, WarpRestReason::NONE,
                 pending->pc, pending->decoded.raw, pending->decoded.target_unit,
                 pending->decoded.rd);
    }
    if (const auto* rank = decode_->current_rank_entry()) {
        set_warp(rank->warp_id, WarpTraceState::DECODE_PENDING, WarpRestReason::NONE,
                 rank->pc, rank->decoded.raw, rank->decoded.target_unit,
                 rank->decoded.rd);
    }

    if (const auto* issue = opcoll_->current_instruction()) {
        set_warp(issue->warp_id, WarpTraceState::OPERAND_COLLECT, WarpRestReason::NONE,
                 issue->pc, issue->decoded.raw, issue->decoded.target_unit, issue->decoded.rd,
                 issue->trace.is_load || issue->trace.is_store,
                 issue->trace.is_load || issue->trace.is_store ? issue->trace.mem_addresses[0] : 0,
                 false, issue->trace.branch_taken, issue->trace.branch_target);
        set_divergence(issue->warp_id, issue->trace.active_mask, issue->trace.div_outcome);
    }

    // The ALU is a 4-stage pipeline (spec sec 4.6); all three registered
    // occupants — the op resolving in EX3 and the two behind it in EX2 and
    // EX1 — report EXECUTE_ALU.
    for (const auto* pending : {alu_->pending_input(), alu_->current_ex2_input(),
                                alu_->current_ex1_input()}) {
        if (pending == nullptr) continue;
        set_warp(pending->warp_id, WarpTraceState::EXECUTE_ALU, WarpRestReason::NONE,
                 pending->pc, pending->decoded.raw, ExecUnit::ALU, pending->decoded.rd,
                 pending->trace.is_load || pending->trace.is_store,
                 pending->trace.is_load || pending->trace.is_store ? pending->trace.mem_addresses[0] : 0,
                 false, pending->trace.branch_taken, pending->trace.branch_target);
        set_divergence(pending->warp_id, pending->trace.active_mask, pending->trace.div_outcome);
    }

    for (const auto& mul_entry : mul_->pipeline_snapshot()) {
        set_warp(mul_entry.warp_id, WarpTraceState::EXECUTE_MUL, WarpRestReason::NONE,
                 mul_entry.pc, mul_entry.raw_instruction, ExecUnit::MULTIPLY,
                 mul_entry.dest_reg);
    }

    if (const auto* pending = div_->pending_entry()) {
        set_warp(pending->warp_id, WarpTraceState::EXECUTE_DIV, WarpRestReason::NONE,
                 pending->pc, pending->raw_instruction, ExecUnit::DIVIDE, pending->dest_reg);
    }

    if (const auto* pending = sfu_->pending_entry()) {
        set_warp(pending->warp_id, WarpTraceState::EXECUTE_SFU, WarpRestReason::NONE,
                 pending->pc, pending->raw_instruction, ExecUnit::SFU, pending->dest_reg);
    }

    if (const auto* pending = ldst_->pending_entry()) {
        set_warp(pending->warp_id, WarpTraceState::ADDR_GEN, WarpRestReason::NONE,
                 pending->trace.pc, pending->trace.decoded.raw, ExecUnit::LDST,
                 pending->dest_reg, pending->is_load || pending->is_store,
                 pending->is_load || pending->is_store ? pending->trace.mem_addresses[0] : 0);
        set_divergence(pending->warp_id, pending->trace.active_mask);
    }

    // Classify the FIFO head warp as AT_REST with the cmd-stall reason when
    // cmd_stall fires. Coalescing bails early on cmd_stall and never admits
    // the FIFO head into a slot, so WAIT_L1_MSHR / WAIT_L1_WRITE_BUFFER must
    // be surfaced from the FIFO front instead of from the senior CoalSlot.
    bool first_fifo_entry = true;
    for (const auto& entry : ldst_->current_fifo_entries()) {
        WarpTraceState state = WarpTraceState::LDST_FIFO;
        WarpRestReason reason = WarpRestReason::NONE;
        // Classify the FIFO head warp by the generic resource-exhaustion
        // accessor. Independent of any specific in-flight cmd; reflects
        // whether MSHR/WB/pin is currently exhausted such that a
        // head-of-FIFO load/store would stall.
        if (first_fifo_entry) {
            CacheStallReason r = cache_->next_cmd_stall_reason();
            if (r == CacheStallReason::MSHR_FULL) {
                state = WarpTraceState::AT_REST;
                reason = WarpRestReason::WAIT_L1_MSHR;
            } else if (r == CacheStallReason::WRITE_BUFFER_FULL) {
                state = WarpTraceState::AT_REST;
                reason = WarpRestReason::WAIT_L1_WRITE_BUFFER;
            } else if (r == CacheStallReason::PORT_BUSY) {
                state = WarpTraceState::AT_REST;
                reason = WarpRestReason::WAIT_L1_LINE_PORT;
            }
        }
        first_fifo_entry = false;
        set_warp(entry.warp_id, state, reason,
                 entry.trace.pc, entry.trace.decoded.raw, ExecUnit::LDST, entry.dest_reg,
                 entry.is_load || entry.is_store,
                 entry.is_load || entry.is_store ? entry.trace.mem_addresses[0] : 0);
        set_divergence(entry.warp_id, entry.trace.active_mask);
    }

    if (const auto* entry = coalescing_->current_entry()) {
        WarpTraceState state = WarpTraceState::COALESCING;
        WarpRestReason reason = WarpRestReason::NONE;
        // Combine the in-evaluate stall_reason_ (set by process_load/store
        // at cmd-processing time) with the cmd-stall reason (cmd_stall
        // preempts the cmd before processing). The cmd-stall path subsumes
        // the prior stall surface for structural backpressure
        // (MSHR/WB/pin); the in-evaluate path still fires for in-cycle
        // pin-stall events.
        CacheStallReason r = cache_->next_stall_reason();
        if (r == CacheStallReason::NONE) {
            r = cache_->next_cmd_stall_reason();
        }
        if (r == CacheStallReason::MSHR_FULL) {
            state = WarpTraceState::AT_REST;
            reason = WarpRestReason::WAIT_L1_MSHR;
        } else if (r == CacheStallReason::WRITE_BUFFER_FULL) {
            state = WarpTraceState::AT_REST;
            reason = WarpRestReason::WAIT_L1_WRITE_BUFFER;
        } else if (r == CacheStallReason::PORT_BUSY) {
            state = WarpTraceState::AT_REST;
            reason = WarpRestReason::WAIT_L1_LINE_PORT;
        }
        // coalesced_memory trace arg: true iff all ACTIVE lanes (§2.6) alias
        // the same 128-byte line (fully coalesced). Under leader-election the
        // warp may touch several lines; this flag reports the fully-coalesced
        // case for continuity with the prior schema. Shares unique_line_count()
        // -- seeded with the same active mask -- with the coalescer's
        // histogram accounting so the two cannot drift.
        bool fully_coalesced =
            unique_line_count(entry->trace.mem_addresses,
                              config_.cache_line_size_bytes,
                              entry->trace.active_mask) == 1;
        set_warp(entry->warp_id, state, reason, entry->trace.pc, entry->trace.decoded.raw,
                 ExecUnit::LDST, entry->dest_reg, entry->is_load || entry->is_store,
                 entry->is_load || entry->is_store ? entry->trace.mem_addresses[0] : 0,
                 fully_coalesced);
        set_divergence(entry->warp_id, entry->trace.active_mask);
    }

    const auto mshr_dest_reg = [this](const MSHREntry& e) -> uint8_t {
        if (e.is_store) return 0;
        return gather_file_->buffer(e.warp_id, e.gather_entry).dest_reg;
    };
    for (uint32_t i = 0; i < cache_->mshrs().num_entries(); ++i) {
        const auto& entry = cache_->mshrs().current_at(i);
        if (!entry.valid) {
            continue;
        }
        // The destination register lives in the (warp, entry) gather buffer,
        // not in the MSHR: the entry carries only the buffer's identity
        // (§5.2.1). A store MSHR names no register and reads back x0.
        set_warp(entry.warp_id, WarpTraceState::MEMORY_WAIT, WarpRestReason::WAIT_MEMORY_RESPONSE,
                 entry.pc, entry.raw_instruction, ExecUnit::LDST,
                 mshr_dest_reg(entry), true,
                 entry.cache_line_addr * config_.cache_line_size_bytes, true);
    }

    if (cache_->current_pending_fill().valid) {
        const auto& entry = cache_->mshrs().current_at(cache_->current_pending_fill().response.mshr_id);
        WarpRestReason reason = entry.is_store ? WarpRestReason::WAIT_L1_WRITE_BUFFER
                                               : WarpRestReason::WAIT_MEMORY_RESPONSE;
        WarpTraceState state = entry.is_store ? WarpTraceState::AT_REST
                                              : WarpTraceState::MEMORY_WAIT;
        set_warp(entry.warp_id, state, reason, entry.pc, entry.raw_instruction,
                 ExecUnit::LDST, mshr_dest_reg(entry), true,
                 entry.cache_line_addr * config_.cache_line_size_bytes, true);
    }

    if (const auto* wb = alu_->result_entry()) {
        set_warp(wb->warp_id, WarpTraceState::WRITEBACK_WAIT, WarpRestReason::WAIT_WRITEBACK,
                 wb->pc, wb->raw_instruction, wb->source_unit, wb->dest_reg);
        set_divergence(wb->warp_id, wb->active_mask);
    }
    if (const auto* wb = mul_->result_entry()) {
        set_warp(wb->warp_id, WarpTraceState::WRITEBACK_WAIT, WarpRestReason::WAIT_WRITEBACK,
                 wb->pc, wb->raw_instruction, wb->source_unit, wb->dest_reg);
        set_divergence(wb->warp_id, wb->active_mask);
    }
    // TENSOR has no result_entry()/writeback-buffer analog -- it is
    // off-arbiter and never presents a WRITEBACK_WAIT snapshot (spec sec
    // 4.6.1, 4.7). Its own busy/stream state is not surfaced on a dedicated
    // hardware trace track.
    if (const auto* wb = div_->result_entry()) {
        set_warp(wb->warp_id, WarpTraceState::WRITEBACK_WAIT, WarpRestReason::WAIT_WRITEBACK,
                 wb->pc, wb->raw_instruction, wb->source_unit, wb->dest_reg);
        set_divergence(wb->warp_id, wb->active_mask);
    }
    if (const auto* wb = sfu_->result_entry()) {
        set_warp(wb->warp_id, WarpTraceState::WRITEBACK_WAIT, WarpRestReason::WAIT_WRITEBACK,
                 wb->pc, wb->raw_instruction, wb->source_unit, wb->dest_reg);
        set_divergence(wb->warp_id, wb->active_mask);
    }
    for (uint32_t row = 0; row < gather_file_->num_buffers(); ++row) {
        const auto& buf = gather_file_->buffer_at_row(row);
        const uint32_t buf_warp = gather_file_->warp_of(row);
        // Mirrors LoadGatherBufferFile's own completion predicate (§2.6):
        // filled_count == popcount(expected_mask), not WARP_SIZE, so a
        // divergent load's WRITEBACK_WAIT snapshot is reported once its
        // active lanes are filled rather than never.
        if (buf.busy &&
            buf.filled_count == static_cast<uint32_t>(__builtin_popcount(buf.expected_mask))) {
            set_warp(buf_warp, WarpTraceState::WRITEBACK_WAIT, WarpRestReason::WAIT_WRITEBACK,
                     buf.pc, buf.raw_instruction, ExecUnit::LDST, buf.dest_reg);
            set_divergence(buf_warp, buf.expected_mask);
        }
    }

    if (panic_->is_active() && !panic_->is_done()) {
        for (uint32_t w = 0; w < config_.num_warps; ++w) {
            if (snapshot.warps[w].active) {
                snapshot.warps[w].state = WarpTraceState::PANIC_DRAIN;
                snapshot.warps[w].rest_reason = WarpRestReason::NONE;
            }
        }
    }

    return snapshot;
}

void TimingModel::record_cycle_trace(bool panic_triggered) {
    // Only the structured trace needs the snapshot on every cycle. Otherwise
    // just arm the lazy build: nothing mutates timing state between here and
    // the next tick's seed phase, so a snapshot materialized at query time is
    // byte-identical to one built here — and a run whose snapshot is never
    // queried (every benchmark that completes, the whole workload suite) skips
    // the per-cycle scan entirely.
    if (structured_trace_ == nullptr) {
        cycle_snapshot_pending_ = true;
        return;
    }
    last_cycle_snapshot_ = build_cycle_snapshot();
    cycle_snapshot_pending_ = false;
    emit_cycle_events(*last_cycle_snapshot_, panic_triggered);
}

const std::optional<CycleTraceSnapshot>& TimingModel::current_cycle_snapshot() const {
    if (cycle_snapshot_pending_) {
        last_cycle_snapshot_ = build_cycle_snapshot();
        cycle_snapshot_pending_ = false;
    }
    return last_cycle_snapshot_;
}

void TimingModel::emit_cycle_events(const CycleTraceSnapshot& snapshot, bool panic_triggered) {
    for (uint32_t w = 0; w < snapshot.num_warps; ++w) {
        const auto& warp = snapshot.warps[w];
        update_track_slice(warp_trace_slices_[w], kWarpPid, static_cast<int>(w + 1),
                           make_warp_key(warp), warp_slice_name(warp),
                           make_warp_args(warp, snapshot.cycle), snapshot.cycle);
    }

    if (snapshot.opcoll_busy) {
        TraceArgs args{{"cycle", static_cast<uint64_t>(snapshot.cycle)},
                       {"warp", static_cast<uint64_t>(snapshot.opcoll_warp)}};
        update_track_slice(hardware_trace_slices_[0], kHardwarePid, kOpcollTid,
                           "warp:" + std::to_string(snapshot.opcoll_warp),
                           "busy", args, snapshot.cycle);
    } else {
        update_track_slice(hardware_trace_slices_[0], kHardwarePid, kOpcollTid, "", "", {},
                           snapshot.cycle);
    }

    auto emit_busy_track = [&](size_t idx, int tid, const char* name, bool busy,
                               const WritebackEntry* wb, std::optional<uint32_t> active_warp,
                               uint32_t cycles_remaining = 0) {
        if (!busy && wb == nullptr) {
            update_track_slice(hardware_trace_slices_[idx], kHardwarePid, tid, "", "", {},
                               snapshot.cycle);
            return;
        }
        TraceArgs args{{"cycle", static_cast<uint64_t>(snapshot.cycle)}};
        std::string key = std::string(name) + ":";
        if (active_warp) {
            args.emplace_back("warp", static_cast<uint64_t>(*active_warp));
            key += "warp:" + std::to_string(*active_warp);
        }
        if (cycles_remaining > 0) {
            args.emplace_back("cycles_remaining", static_cast<uint64_t>(cycles_remaining));
            key += ":cr:" + std::to_string(cycles_remaining);
        }
        if (wb != nullptr) {
            args.emplace_back("writeback_warp", static_cast<uint64_t>(wb->warp_id));
            key += ":wb:" + std::to_string(wb->warp_id);
        }
        update_track_slice(hardware_trace_slices_[idx], kHardwarePid, tid, key, "busy", args,
                           snapshot.cycle);
    };

    emit_busy_track(1, kAluTid, "alu", snapshot.alu_busy, alu_->result_entry(),
                    alu_->active_warp(), alu_->busy() ? 1u : 0u);

    if (snapshot.mul_busy || mul_->result_entry() != nullptr) {
        TraceArgs args{{"cycle", static_cast<uint64_t>(snapshot.cycle)},
                       {"occupancy", static_cast<uint64_t>(snapshot.mul_pipeline_occupancy)}};
        if (const auto* wb = mul_->result_entry()) {
            args.emplace_back("writeback_warp", static_cast<uint64_t>(wb->warp_id));
        }
        update_track_slice(hardware_trace_slices_[2], kHardwarePid, kMulTid,
                           "mul:" + std::to_string(snapshot.mul_pipeline_occupancy) +
                               ":wb:" + std::to_string(mul_->result_entry()
                                                        ? mul_->result_entry()->warp_id : 0),
                           "busy", args, snapshot.cycle);
    } else {
        update_track_slice(hardware_trace_slices_[2], kHardwarePid, kMulTid, "", "", {},
                           snapshot.cycle);
    }

    emit_busy_track(3, kDivTid, "div", snapshot.div_busy, div_->result_entry(),
                    div_->active_warp(), div_->current_cycles_remaining());
    emit_busy_track(4, kSfuTid, "sfu", snapshot.sfu_busy,
                    sfu_->result_entry(), sfu_->active_warp(),
                    sfu_->current_cycles_remaining());
    emit_busy_track(5, kLdstTid, "ldst", snapshot.ldst_busy, nullptr, ldst_->active_warp(),
                    ldst_->current_cycles_remaining());

    if (const auto* entry = coalescing_->current_entry()) {
        uint32_t residual = coalescing_->residual_mask();
        uint32_t lanes_remaining =
            static_cast<uint32_t>(__builtin_popcount(residual));
        TraceArgs args{{"cycle", static_cast<uint64_t>(snapshot.cycle)},
                       {"warp", static_cast<uint64_t>(entry->warp_id)},
                       {"residual_mask", static_cast<uint64_t>(residual)},
                       {"lanes_remaining", static_cast<uint64_t>(lanes_remaining)}};
        // Combine in-evaluate and cmd-stall reasons (see comment in
        // build_cycle_snapshot).
        CacheStallReason stall_r = cache_->next_stall_reason();
        if (stall_r == CacheStallReason::NONE) {
            stall_r = cache_->next_cmd_stall_reason();
        }
        if (stall_r == CacheStallReason::MSHR_FULL) {
            args.emplace_back("stall_reason", std::string("mshr_full"));
        } else if (stall_r == CacheStallReason::WRITE_BUFFER_FULL) {
            args.emplace_back("stall_reason", std::string("write_buffer_full"));
        } else if (stall_r == CacheStallReason::PORT_BUSY) {
            args.emplace_back("stall_reason", std::string("line_port_busy"));
        }
        update_track_slice(hardware_trace_slices_[6], kHardwarePid, kCoalescerTid,
                           "coalescer:" + std::to_string(entry->warp_id) + ":" +
                               std::to_string(lanes_remaining) + ":" +
                               std::to_string(static_cast<int>(stall_r)),
                           "lanes_remaining=" + std::to_string(lanes_remaining),
                           args, snapshot.cycle);
    } else {
        update_track_slice(hardware_trace_slices_[6], kHardwarePid, kCoalescerTid, "", "", {},
                           snapshot.cycle);
    }

    if (snapshot.active_mshrs > 0 || snapshot.write_buffer_depth > 0 || cache_->current_pending_fill().valid) {
        TraceArgs args{{"cycle", static_cast<uint64_t>(snapshot.cycle)},
                       {"active_mshrs", static_cast<uint64_t>(snapshot.active_mshrs)},
                       {"secondary_mshrs", static_cast<uint64_t>(snapshot.secondary_mshrs)},
                       {"pinned_lines", static_cast<uint64_t>(snapshot.pinned_lines)},
                       {"write_buffer_depth", static_cast<uint64_t>(snapshot.write_buffer_depth)}};
        if (cache_->current_pending_fill().valid) {
            args.emplace_back("pending_fill_mshr",
                              static_cast<uint64_t>(cache_->current_pending_fill().response.mshr_id));
        }
        update_track_slice(hardware_trace_slices_[7], kHardwarePid, kCacheTid,
                           "cache:" + std::to_string(snapshot.active_mshrs) + ":" +
                               std::to_string(snapshot.write_buffer_depth) + ":" +
                               std::to_string(cache_->current_pending_fill().valid),
                           "active", args, snapshot.cycle);
    } else {
        update_track_slice(hardware_trace_slices_[7], kHardwarePid, kCacheTid, "", "", {},
                           snapshot.cycle);
    }

    if (wb_arbiter_->current_committed_entry()) {
        const auto& wb = *wb_arbiter_->current_committed_entry();
        TraceArgs args{{"cycle", static_cast<uint64_t>(snapshot.cycle)},
                       {"warp", static_cast<uint64_t>(wb.warp_id)},
                       {"dest_reg", static_cast<uint64_t>(wb.dest_reg)}};
        update_track_slice(hardware_trace_slices_[8], kHardwarePid, kWritebackTid,
                           "wb:" + std::to_string(wb.warp_id) + ":" +
                               std::to_string(wb.dest_reg),
                           "commit", args, snapshot.cycle);
    } else if (wb_arbiter_->ready_source_count() > 0) {
        TraceArgs args{{"cycle", static_cast<uint64_t>(snapshot.cycle)},
                       {"ready_sources", static_cast<uint64_t>(wb_arbiter_->ready_source_count())}};
        update_track_slice(hardware_trace_slices_[8], kHardwarePid, kWritebackTid,
                           "pending:" + std::to_string(wb_arbiter_->ready_source_count()),
                           "pending", args, snapshot.cycle);
    } else {
        update_track_slice(hardware_trace_slices_[8], kHardwarePid, kWritebackTid, "", "", {},
                           snapshot.cycle);
    }

    if (snapshot.panic_active) {
        TraceArgs args{{"cycle", static_cast<uint64_t>(snapshot.cycle)},
                       {"panic_warp", static_cast<uint64_t>(panic_->panic_warp())},
                       {"step", static_cast<uint64_t>(panic_->step())}};
        update_track_slice(hardware_trace_slices_[9], kHardwarePid, kPanicTid,
                           "panic:" + std::to_string(panic_->step()), "panic_drain",
                           args, snapshot.cycle);
    } else {
        update_track_slice(hardware_trace_slices_[9], kHardwarePid, kPanicTid, "", "", {},
                           snapshot.cycle);
    }

    // Shared Memory hardware track. Emits a busy slice while the
    // SharedMemoryUnit holds an in-flight access; the slice carries the
    // active warp, cycles remaining (bram_latency + bank_conflict_degree
    // countdown), and the shared FIFO depth so the track shows both unit
    // occupancy and queueing.
    if (shared_mem_unit_->busy()) {
        TraceArgs args{{"cycle", static_cast<uint64_t>(snapshot.cycle)}};
        if (auto w = shared_mem_unit_->active_warp()) {
            args.emplace_back("warp", static_cast<uint64_t>(*w));
        }
        args.emplace_back("cycles_remaining",
                          static_cast<uint64_t>(
                              shared_mem_unit_->current_cycles_remaining()));
        args.emplace_back("shared_fifo_depth",
                          static_cast<uint64_t>(shared_mem_fifo_.current_size()));
        update_track_slice(hardware_trace_slices_[10], kHardwarePid,
                           kSharedMemTid,
                           "shared_mem:" +
                               (shared_mem_unit_->active_warp()
                                    ? std::to_string(*shared_mem_unit_->active_warp())
                                    : std::string("-")) +
                               ":" +
                               std::to_string(
                                   shared_mem_unit_->current_cycles_remaining()),
                           "busy", args, snapshot.cycle);
    } else {
        update_track_slice(hardware_trace_slices_[10], kHardwarePid,
                           kSharedMemTid, "", "", {}, snapshot.cycle);
    }

    // Copy Engine hardware track (spec sec 4.6.2). Emits a busy slice while
    // the command FIFO holds work; the slice carries the committed FIFO
    // depth, the outstanding line-read count, the started-but-unwritten row
    // count, and whether the engine currently owns the scratchpad write
    // ports -- so the track shows queueing, memory exposure, and write-port
    // ownership together.
    if (copy_engine_->current_busy()) {
        TraceArgs args{{"cycle", static_cast<uint64_t>(snapshot.cycle)}};
        args.emplace_back("fifo_depth",
                          static_cast<uint64_t>(copy_engine_->current_fifo_size()));
        args.emplace_back("inflight_lines",
                          static_cast<uint64_t>(copy_engine_->current_inflight_lines()));
        args.emplace_back("pending_rows",
                          static_cast<uint64_t>(copy_engine_->current_pending_rows()));
        args.emplace_back("write_port_owned",
                          copy_engine_->current_smem_write_owned());
        update_track_slice(
            hardware_trace_slices_[11], kHardwarePid, kCopyTid,
            "copy:" + std::to_string(copy_engine_->current_fifo_size()) + ":" +
                std::to_string(copy_engine_->current_inflight_lines()) + ":" +
                std::to_string(copy_engine_->current_pending_rows()),
            "busy", args, snapshot.cycle);
    } else {
        update_track_slice(hardware_trace_slices_[11], kHardwarePid, kCopyTid,
                           "", "", {}, snapshot.cycle);
    }

    structured_trace_->write_counter("active_warps", snapshot.cycle, kCounterPid, 1,
                                     {{"value", static_cast<uint64_t>(snapshot.active_warps)}});
    structured_trace_->write_counter("opcoll_busy", snapshot.cycle, kCounterPid, 1,
                                     {{"value", snapshot.opcoll_busy ? 1ULL : 0ULL}});
    structured_trace_->write_counter("alu_busy", snapshot.cycle, kCounterPid, 1,
                                     {{"value", snapshot.alu_busy ? 1ULL : 0ULL}});
    structured_trace_->write_counter("mul_occupancy", snapshot.cycle, kCounterPid, 1,
                                     {{"value", static_cast<uint64_t>(snapshot.mul_pipeline_occupancy)}});
    structured_trace_->write_counter("div_busy", snapshot.cycle, kCounterPid, 1,
                                     {{"value", snapshot.div_busy ? 1ULL : 0ULL}});
    structured_trace_->write_counter("sfu_busy", snapshot.cycle, kCounterPid, 1,
                                     {{"value", snapshot.sfu_busy ? 1ULL : 0ULL}});
    structured_trace_->write_counter("ldst_busy", snapshot.cycle, kCounterPid, 1,
                                     {{"value", snapshot.ldst_busy ? 1ULL : 0ULL}});
    structured_trace_->write_counter("ldst_fifo_depth", snapshot.cycle, kCounterPid, 1,
                                     {{"value", static_cast<uint64_t>(snapshot.ldst_fifo_depth)}});
    structured_trace_->write_counter("active_mshrs", snapshot.cycle, kCounterPid, 1,
                                     {{"value", static_cast<uint64_t>(snapshot.active_mshrs)}});
    structured_trace_->write_counter("secondary_mshrs", snapshot.cycle, kCounterPid, 1,
                                     {{"value", static_cast<uint64_t>(snapshot.secondary_mshrs)}});
    structured_trace_->write_counter("pinned_lines", snapshot.cycle, kCounterPid, 1,
                                     {{"value", static_cast<uint64_t>(snapshot.pinned_lines)}});
    structured_trace_->write_counter("write_buffer_depth", snapshot.cycle, kCounterPid, 1,
                                     {{"value", static_cast<uint64_t>(snapshot.write_buffer_depth)}});

    if (scheduler_->current_output()) {
        const auto& issue = *scheduler_->current_output();
        TraceArgs issue_args = instruction_args(snapshot.cycle, issue.warp_id,
                                                issue.pc, issue.decoded.raw,
                                                issue.decoded.target_unit,
                                                issue.decoded.rd);
        // Warp-divergence observability (spec sec 2.6): "issue" fires exactly
        // once per issued instruction regardless of target unit, and
        // IssueOutput always carries the functional model's TraceEvent, so
        // this is the single universal per-instruction site for these two
        // args (unlike the warp-track slices, which only carry them at the
        // specific pipeline stages listed on WarpTraceSnapshot).
        issue_args.emplace_back(
            "active_lane_count",
            static_cast<uint64_t>(__builtin_popcount(issue.trace.active_mask)));
        if (issue.trace.div_outcome != DivergenceOutcome::NONE) {
            issue_args.emplace_back("div_outcome",
                                    std::string(to_string(issue.trace.div_outcome)));
        }
        structured_trace_->write_instant("issue", snapshot.cycle, kWarpPid,
                                         static_cast<int>(issue.warp_id + 1), issue_args);
    }

    if (opcoll_->current_output() &&
        ALUUnit::branch_mispredicted(*opcoll_->current_output())) {
        const auto& branch = *opcoll_->current_output();
        TraceArgs args = instruction_args(snapshot.cycle, branch.warp_id, branch.pc,
                                          branch.decoded.raw, branch.decoded.target_unit,
                                          branch.decoded.rd);
        args.emplace_back("branch_target",
                          static_cast<uint64_t>(branch.trace.branch_target));
        structured_trace_->write_instant("branch_redirect", snapshot.cycle, kWarpPid,
                                         static_cast<int>(branch.warp_id + 1), args);
    }

    if (wb_arbiter_->current_committed_entry()) {
        const auto& wb = *wb_arbiter_->current_committed_entry();
        structured_trace_->write_instant("writeback", snapshot.cycle, kWarpPid,
                                         static_cast<int>(wb.warp_id + 1),
                                         instruction_args(snapshot.cycle, wb.warp_id, wb.pc,
                                                          wb.raw_instruction, wb.source_unit,
                                                          wb.dest_reg));
    }

    if (panic_triggered) {
        structured_trace_->write_instant("panic_trigger", snapshot.cycle, kHardwarePid,
                                         kPanicTid,
                                         {{"cycle", static_cast<uint64_t>(snapshot.cycle)},
                                          {"panic_warp", static_cast<uint64_t>(panic_->panic_warp())},
                                          {"panic_pc", static_cast<uint64_t>(panic_->panic_pc())}});
    }

    if (cache_->current_last_miss_event().valid) {
        const auto& miss = cache_->current_last_miss_event();
        TraceArgs args = instruction_args(snapshot.cycle, miss.warp_id, miss.pc,
                                          miss.raw_instruction, ExecUnit::LDST, 0);
        args.emplace_back("line_addr", static_cast<uint64_t>(miss.line_addr));
        args.emplace_back("is_store", miss.is_store);
        args.emplace_back("merged_secondary", miss.merged_secondary);
        structured_trace_->write_instant("cache_miss_alloc", snapshot.cycle, kHardwarePid,
                                         kCacheTid, args);
    }

    if (cache_->current_last_fill_event().valid) {
        const auto& fill = cache_->current_last_fill_event();
        TraceArgs args = instruction_args(snapshot.cycle, fill.warp_id, fill.pc,
                                          fill.raw_instruction, ExecUnit::LDST, 0);
        args.emplace_back("line_addr", static_cast<uint64_t>(fill.line_addr));
        args.emplace_back("is_store", fill.is_store);
        args.emplace_back("chain_length_at_fill",
                          static_cast<uint64_t>(fill.chain_length_at_fill));
        args.emplace_back("deferred", fill.deferred);
        structured_trace_->write_instant("memory_response_complete", snapshot.cycle,
                                         kHardwarePid, kCacheTid, args);
    }

    if (cache_->current_last_drain_event().valid) {
        const auto& drain = cache_->current_last_drain_event();
        TraceArgs args = instruction_args(snapshot.cycle, drain.warp_id, drain.pc,
                                          drain.raw_instruction, ExecUnit::LDST, 0);
        args.emplace_back("line_addr", static_cast<uint64_t>(drain.line_addr));
        args.emplace_back("is_store", drain.is_store);
        structured_trace_->write_instant("secondary_drain", snapshot.cycle, kHardwarePid,
                                         kCacheTid, args);
    }

    if (cache_->current_last_pin_stall_event().valid) {
        const auto& pin = cache_->current_last_pin_stall_event();
        TraceArgs args{{"cycle", static_cast<uint64_t>(snapshot.cycle)},
                       {"warp_id", static_cast<uint64_t>(pin.warp_id)},
                       {"requested_line_addr",
                        static_cast<uint64_t>(pin.requested_line_addr)},
                       {"pinned_line_addr",
                        static_cast<uint64_t>(pin.pinned_line_addr)},
                       {"is_store", pin.is_store}};
        structured_trace_->write_instant("line_pin_stall", snapshot.cycle, kHardwarePid,
                                         kCacheTid, args);
    }
}

void TimingModel::update_track_slice(ActiveTraceSlice& slice, int pid, int tid,
                                     const std::string& key, const std::string& name,
                                     const TraceArgs& args, uint64_t cycle) {
    if (!structured_trace_) {
        return;
    }

    if (key.empty()) {
        flush_track_slice(slice, pid, tid, cycle);
        return;
    }

    if (slice.valid && slice.key == key) {
        return;
    }

    flush_track_slice(slice, pid, tid, cycle);
    slice.valid = true;
    slice.start_cycle = cycle;
    slice.key = key;
    slice.name = name;
    slice.args = args;
}

void TimingModel::flush_track_slice(ActiveTraceSlice& slice, int pid, int tid, uint64_t cycle) {
    if (!structured_trace_ || !slice.valid) {
        slice.valid = false;
        return;
    }

    if (cycle > slice.start_cycle) {
        structured_trace_->write_complete(slice.name, slice.start_cycle,
                                          cycle - slice.start_cycle, pid, tid,
                                          slice.args);
    }

    slice.valid = false;
    slice.key.clear();
    slice.name.clear();
    slice.args.clear();
}

void TimingModel::finalize_trace() {
    if (!structured_trace_) {
        return;
    }

    uint64_t end_cycle = cycle_ + 1;
    for (uint32_t w = 0; w < warp_trace_slices_.size(); ++w) {
        flush_track_slice(warp_trace_slices_[w], kWarpPid, static_cast<int>(w + 1), end_cycle);
    }
    const int tids[kHardwareTrackCount] = {
        kOpcollTid, kAluTid, kMulTid, kDivTid, kSfuTid,
        kLdstTid, kCoalescerTid, kCacheTid, kWritebackTid, kPanicTid,
        kSharedMemTid, kCopyTid
    };
    for (size_t i = 0; i < hardware_trace_slices_.size(); ++i) {
        flush_track_slice(hardware_trace_slices_[i], kHardwarePid, tids[i], end_cycle);
    }
    structured_trace_->finalize();
}

void TimingModel::trace_cycle() const {
    std::cerr << "cycle=" << std::setw(6) << cycle_;

    if (fetch_->current_output()) {
        std::cerr << " fetch=W" << fetch_->current_output()->warp_id;
    } else {
        std::cerr << " fetch=--";
    }

    if (scheduler_->current_output()) {
        std::cerr << " issue=W" << scheduler_->current_output()->warp_id;
    } else {
        std::cerr << " issue=--";
    }

    std::cerr << " opcoll=" << (opcoll_->current_busy() ? "busy" : "free");
    std::cerr << " alu=" << (alu_->current_busy() ? "bsy" : "rdy");
    std::cerr << " mul=" << (mul_->current_busy() ? "bsy" : "rdy");
    std::cerr << " div=" << (div_->current_busy() ? "bsy" : "rdy");
    std::cerr << " tlk=" << (sfu_->current_busy() ? "bsy" : "rdy");
    std::cerr << " ldst=" << (ldst_->current_busy() ? "bsy" : "rdy");

    if (wb_arbiter_->current_committed_entry()) {
        const auto& wb = *wb_arbiter_->current_committed_entry();
        std::cerr << " wb=W" << wb.warp_id << ":x" << static_cast<int>(wb.dest_reg);
    } else {
        std::cerr << " wb=--";
    }

    std::cerr << "\n";
}

} // namespace gpu_sim
