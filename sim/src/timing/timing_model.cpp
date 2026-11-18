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
    // Divergence args (spec sec 2.6; trace_and_perf_counters.md sec 3.4), present only where
    // the snapshot site set has_active_mask (WarpTraceSnapshot). div_outcome is added only for
    // a resolved control op.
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

    // Reserve so each WarpState is constructed in its final storage.
    warps_.reserve(config.num_warps);
    for (uint32_t w = 0; w < config.num_warps; ++w) {
        warps_.emplace_back(config.instruction_buffer_depth);
        warps_.back().reset(config.start_pc);
    }

    branch_predictor_ = std::make_unique<StaticDirectionalBranchPredictor>();
    fetch_ = std::make_unique<FetchStage>(config.num_warps, warps_.data(),
                                          func_model.instruction_memory(),
                                          *branch_predictor_, stats);
    // Fetch registers the ECALL deactivation request at its boundary and applies the registered
    // copy (spec §4.2: the retiring warp may still win one more, doomed, fetch).
    fetch_->set_deactivation_request(&deactivation_request_);
    // A redirect's buffer flush is staged on this Wire and applied at the per-warp
    // instr_buffer.commit() at the end of the tick.
    fetch_->set_instr_buffer_flush_request(&instr_buffer_flush_request_);
    decode_ = std::make_unique<DecodeStage>(warps_.data(), *fetch_);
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
    // Branch resolution lives in ALUUnit. A correctly predicted branch clears branch_in_flight
    // in the tracker directly; a mispredict's clear is left to fetch (note_redirect_applied).
    // Fetch registers the ALU's next_redirect() at its boundary and applies it the next cycle,
    // and decode reads that registered copy, so the flush, the PC write and the staging-slot
    // drops land together one cycle after the resolve (spec §4.2).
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
    // A port that is one DRAMSim3Memory uses the model-owned request FIFO; a splitter's
    // channels and the soc link carry their own.
    if (auto* ds3 = dynamic_cast<DRAMSim3Memory*>(mem_if_)) {
        ds3->set_request_fifo(&dramsim3_request_fifo_);
    }
#endif
    // The port completes into the model-owned response and write-ack FIFOs.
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
    // A non-zero ideal_ldst_latency_cycles replaces the global memory pipeline behind address
    // generation with a fixed-interval, fixed-latency black box in CoalescingUnit's sweep
    // position; the copy engine still drives the port. CoalescingUnit is built either way so
    // the trace readers can query it; unevaluated, it reports idle.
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
    // TENSOR presents nothing at the arbiter (spec sec 4.6.1, 4.7); TMEMRD retires through the
    // ALU source. Registration order is priority: the gather file (global loads) beats the
    // SharedMemoryUnit, which re-presents next cycle (its consume_result() is a pure read).
    wb_arbiter_->add_source(gather_file_.get());
    wb_arbiter_->add_source(shared_mem_unit_.get());

    // Each unit pulls opcoll's committed current_output() (a REGISTERED forward edge) and reads
    // the arbiter's registered writeback stall through its back-pointer (spec sec 4.7).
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
    // Global addr-gen FIFO: LdStUnit pushes, the coalescer (or the ideal path) pops.
    ldst_->set_addr_gen_fifo(&addr_gen_fifo_);
    coalescing_->set_addr_gen_fifo(&addr_gen_fifo_);
    if (ideal_ldst_) {
        ideal_ldst_->set_addr_gen_fifo(&addr_gen_fifo_);
        ideal_ldst_->set_sim_cycle(&cycle_);
    }
    // Shared-memory FIFO: the AGU pushes ops flagged shared at the end of address generation;
    // SharedMemoryUnit pops.
    ldst_->set_shared_mem_fifo(&shared_mem_fifo_);
    shared_mem_unit_->set_shared_mem_fifo(&shared_mem_fifo_);
    shared_mem_unit_->set_ldst_unit(ldst_.get());
    // No arbiter back-pointer: the SharedMemoryUnit is outside the freeze domain (spec §4.7,
    // §5.7). It is an arbiter source, registered above.
    // SMEM streamer ownership handshake (spec sec 5.7), REGISTERED both ways: TensorUnit reads
    // the unit's committed stream-port-busy state before granting; SharedMemoryUnit reads the
    // committed grant before popping a new SHLD (single-port banks: any entry). Only the
    // same-cycle acquire wire orders their evaluates (tick()).
    tensor_->set_shared_memory_unit(shared_mem_unit_.get());
    shared_mem_unit_->set_tensor_unit(tensor_.get());
    // Copy-engine write-port grant (spec sec 5.7), the mirror of the streamer handshake: the
    // engine reads the unit's committed write-port-busy state before granting; the unit reads
    // the committed grant, ORed with the same-cycle acquire wire, before popping a new SHST.
    // The engine reads the streamer grant only under single-port banks (streamer > engine >
    // SIMT).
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
    // Tensor- and copy-FIFO occupancy gates: the scheduler reads each unit's REGISTERED
    // committed FIFO accessors (spec sec 4.3).
    scheduler_->set_tensor_unit(tensor_.get());
    scheduler_->set_copy_engine(copy_engine_.get());
    // The scheduler reads the unit's completion count (SHLD reserved-writeback gate, spec sec
    // 4.3) and its store-path quiescence (barrier release, TMMA/TMEMLD RAW gate, spec sec 5.7).
    scheduler_->set_shared_mem_unit(shared_mem_unit_.get());
    shared_mem_unit_->set_scheduler(scheduler_.get());
    {
        const uint32_t agen_beats = ldst_->current_addr_gen_beats();
        // SHLD pop distance and reserved slot (spec sec 4.3), mirroring POP_OFF_SHLD and
        // WB_OFF_SHLD in rtl/core/issue_pkg.sv: pop = 2 + (agen beats + walk drain) + push +
        // admission; slot = pop + BRAM latency + fast-load service (WARP_SIZE / banks + read
        // network cut) + result present. The hardware anchors both at its act rank, two cycles
        // after the evaluation, so the slot falls two cycles before the natural completion and
        // reserved loads retire late (smem_wb_reserved_late). Do not re-anchor them here.
        const uint32_t smem_pop_offset = 2 + (agen_beats + 1) + 1 + 1;
        const uint32_t fast_load_service = WARP_SIZE / config.shared_mem_banks + 1;
        // No hold (spec sec 4.3): a completion presents when it completes and preempts like any
        // LDST-typed source; the slot still refuses a fixed op whose writeback would land on it.
        scheduler_->set_smem_wb_offset(
            smem_pop_offset + config.shared_mem_bram_latency_cycles +
                fast_load_service + 1,
            smem_pop_offset);
    }
    // The scheduler reads the panic issue inhibit at the top of evaluate() (spec sec 4.8).
    scheduler_->set_panic_issue_inhibit(&panic_issue_inhibit_);

    // TMEMRD hazard checker (tmem_hazard_tracker.h), sized from tmem_rows so its clamp boundary
    // is the machine's.
    tmem_hazard_ = std::make_unique<TmemHazardTracker>(config.num_warps,
                                                       config.tmem_rows);
    scheduler_->set_tmem_hazard_tracker(tmem_hazard_.get());
    tensor_->set_tmem_hazard_tracker(tmem_hazard_.get());

    // TENSOR boundary-capture trace (tensor_boundary_trace.h), built only when its flag gives a
    // path.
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

    // MEMORY boundary-capture trace (memory_boundary_trace.h), independent of the other
    // streams. Its back-pointer goes into the port, the one surface every producer drives: the
    // L1's miss and write-buffer paths and the copy engine's id-range share (spec sec 5.3.4).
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

    // COPY boundary-capture trace (copy_boundary_trace.h). The engine's memory traffic is in
    // the MEMORY stream (ids >= num_mshrs); this stream adds the command accept, the AGU's line
    // issues (carrying those ids, which join the two streams), the write-port handshake and
    // the completion.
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

    // ISSUE/WRITEBACK boundary-capture trace (issue_boundary_trace.h): the OperandCollector
    // stages ISSUE in its stall-gated commit; the WritebackArbiter, first in the sweep, opens
    // the cycle's window, stages WB / WB_STALL and flushes in its ungated commit.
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
    // The drained query reads committed accessors only.
    panic_->set_drained_query([this]() { return execution_units_drained(); });

    // The scheduler reads the scoreboard and branch tracker for issue hazards and the LdSt
    // unit's REGISTERED FIFO-occupancy accessors for the LDST gate. Unit availability is
    // scheduler-side bookkeeping (unit_busy_ countdowns, the writeback bitmap).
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
    for (uint32_t w = 0; w < config_.num_warps; ++w) {
        if (scoreboard_.current_outstanding_tensor(w) != 0) return false;
    }
    return true;
}

bool TimingModel::copy_counters_drained() const {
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
    // Pop-then-push, atomic. Ungated: a producer that must hold does so when it stages the
    // push in evaluate() (the RTL's wr_en && !stall), not here.
    addr_gen_fifo_.commit();
    // The shared-memory path: LdStUnit pushes and SharedMemoryUnit pops, neither of them in the
    // freeze domain (spec §4.7).
    shared_mem_fifo_.commit();
    // Memory completions: the port stages pushes in its evaluate; the cache and the copy engine
    // stage pops against the committed front, so a push is visible one cycle later.
    mem_responses_.commit();
    mem_write_acks_.commit();
    // DRAMSim3 request FIFO: fabric-half pushes and DRAM-half pops apply at the fabric-cycle
    // boundary, one fabric cycle of CDC traversal. A no-op unless the port is one
    // DRAMSim3Memory.
    dramsim3_request_fifo_.commit();
}

void TimingModel::discard_writeback_results() {
    // ALU / MUL / SFU need no discard: their result and skid ranks self-clear within two panic
    // cycles, and nothing freezes them (the arbiter, flushed at panic entry, does not run in
    // this branch). The gather file, divide unit and SharedMemoryUnit hold a result until it
    // is consumed, so drain one entry per panic cycle from each: consume_result() stages the
    // release that the source's commit() applies later this tick.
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

enum class TickStage : uint8_t {
    Scoreboard,
    BranchTracker,
    Fetch,
    Decode,
    Scheduler,
    Opcoll,
    Alu,
    Mul,
    Tensor,
    CopyEngine,
    Div,
    Sfu,
    Ldst,
    SharedMem,
    GatherFile,
    GlobalLdst,  // the coalescer, or IdealLdstPath in its sweep position
    Cache,
    MemPortFabric,
    MemPortDram,
    WriteBufferDrain,
    MemPort,
    WbArbiter,
    Panic,
    Warps,
    EcallRetire,
    DiscardWritebackResults,
    PanicFlushCompensation,
    CrossStageFifos,
};

namespace {

using S = TickStage;

// tick()'s normal sweep (resources/timing_discipline.md): every stage seeds before anything
// evaluates, evaluation runs back to front so each COMBINATIONAL-backward producer precedes
// its consumer, and freeze-domain stages gate their own commit on the stall sample taken in
// evaluate() (spec sec 4.7). A frozen stage skips its commit; the next seed re-runs.
constexpr S kNormalSeed[] = {
    S::Scoreboard,
    S::BranchTracker,
    S::Scheduler,
    S::Opcoll,
    S::Alu,
    S::Mul,
    S::Tensor,
    S::CopyEngine,
    S::Div,
    S::Sfu,
    S::Ldst,
    S::SharedMem,
    S::Decode,      // its pending slot is fetch's READY/STALL read; fetch needs no seed
    S::GatherFile,  // never frozen, so cache -> gather -> arbiter stays REGISTERED
    S::Warps,       // fetch writes pc_ and ECALL retirement active_; the rest carry forward
    S::GlobalLdst,
    S::Panic,       // so a trigger stages onto next_ == current_
};

constexpr S kNormalEvaluate[] = {
    S::WbArbiter,         // drives next_busy() and opens the ISSUE/WRITEBACK window; no seed
    S::GatherFile,        // applies last cycle's claim before the cache's FILL writes
    S::Cache,             // drives next_cmd_ready, which the coalescer reads
    S::MemPortFabric,     // fabric before DRAM: one fabric cycle of CDC traversal
    S::MemPortDram,
    S::WriteBufferDrain,
    S::GlobalLdst,        // the coalescer, or the ideal path in its place
    S::CopyEngine,        // sees the cache's read-slot claim (spec sec 5.3.4)
    S::Tensor,            // next_smem_write_acquire and next_smem_acquire precede their
    S::SharedMem,         // reader here (spec sec 5.7)
    S::Alu,               // the units pull opcoll's committed output; the ALU drives the redirect
    S::Mul,
    S::Div,
    S::Sfu,
    S::Ldst,
    S::Opcoll,            // pulls the scheduler's committed output
    S::EcallRetire,
    S::Fetch,             // samples the redirect; sees committed buffer occupancy
    S::Decode,
    S::Scheduler,         // samples the writeback stall first (spec sec 4.7)
};

constexpr S kNormalCommit[] = {
    S::Fetch,
    S::Decode,
    S::Scheduler,
    S::Opcoll,
    S::Alu,
    S::Mul,
    S::Tensor,
    S::CopyEngine,
    S::Div,
    S::Sfu,
    S::Ldst,
    S::SharedMem,
    S::GlobalLdst,
    S::Cache,
    S::MemPort,
    S::WbArbiter,
    S::GatherFile,              // after the arbiter observes current_has_result()
    S::Panic,                   // a triggering tick latches; the next runs the panic sweep
    S::Warps,
    S::PanicFlushCompensation,  // before the scoreboard commit, so it latches this tick
    S::Scoreboard,
    S::BranchTracker,           // after every writer: issue, ALU resolve, redirect apply
    S::CrossStageFifos,
};

// The panic drain sweep (spec sec 4.8): no front end, collector or arbiter. Its order and
// seed set differ from the normal sweep's. The cache and the port need no seed: their
// PulseReg slots clear at commit.
constexpr S kPanicSeed[] = {
    S::GatherFile,
    S::GlobalLdst,
    S::Warps,       // the controller deactivates every warp; seed carries the rest forward
    S::Panic,
    S::Scoreboard,  // tensor completions stage the decrements the drain check reads
};

constexpr S kPanicEvaluate[] = {
    S::GatherFile,
    S::Cache,
    S::Panic,
    S::Alu,
    S::Mul,
    S::CopyEngine,  // the copy engine, then the tensor unit, before the scratchpad unit's
    S::Tensor,      // acquire-wire reads (spec sec 5.7)
    S::Div,
    S::Sfu,
    S::Ldst,
    S::SharedMem,
    S::GlobalLdst,
    S::MemPortFabric,
    S::MemPortDram,
    S::WriteBufferDrain,
    S::DiscardWritebackResults,
};

constexpr S kPanicCommit[] = {
    S::Alu,
    S::Mul,
    S::Tensor,
    S::CopyEngine,
    S::Div,
    S::Sfu,
    S::Ldst,
    S::SharedMem,
    S::GlobalLdst,
    S::Cache,
    S::MemPort,
    S::GatherFile,
    S::Scoreboard,       // after the tensor commit: the next drain check reads its decrements
    S::Panic,            // before record_cycle_trace(), so the snapshot sees the latched state
    S::Warps,
    S::CrossStageFifos,  // ldst and the coalescer still push and pop; the drain polls them
};

} // namespace

void TimingModel::seed_stage(TickStage stage) {
    switch (stage) {
        case TickStage::Scoreboard:    scoreboard_.seed_next(); return;
        case TickStage::BranchTracker: branch_tracker_.seed_next(); return;
        case TickStage::Decode:        decode_->seed_next(); return;
        case TickStage::Scheduler:     scheduler_->seed_next(); return;
        case TickStage::Opcoll:        opcoll_->seed_next(); return;
        case TickStage::Alu:           alu_->seed_next(); return;
        case TickStage::Mul:           mul_->seed_next(); return;
        case TickStage::Tensor:        tensor_->seed_next(); return;
        case TickStage::CopyEngine:    copy_engine_->seed_next(); return;
        case TickStage::Div:           div_->seed_next(); return;
        case TickStage::Sfu:           sfu_->seed_next(); return;
        case TickStage::Ldst:          ldst_->seed_next(); return;
        case TickStage::SharedMem:     shared_mem_unit_->seed_next(); return;
        case TickStage::GatherFile:    gather_file_->seed_next(); return;
        case TickStage::GlobalLdst:
            coalescing_->seed_next();
            if (ideal_ldst_) ideal_ldst_->seed_next();
            return;
        case TickStage::Panic:         panic_->seed_next(); return;
        case TickStage::Warps:
            for (auto& warp : warps_) {
                warp.seed_next();
            }
            return;
        default:
            break;
    }
    throw std::logic_error("TimingModel::seed_stage: stage has no seed step");
}

void TimingModel::evaluate_stage(TickStage stage) {
    switch (stage) {
        case TickStage::Fetch:            fetch_->evaluate(); return;
        case TickStage::Decode:           decode_->evaluate(); return;
        case TickStage::Scheduler:        scheduler_->evaluate(); return;
        case TickStage::Opcoll:           opcoll_->evaluate(); return;
        case TickStage::Alu:              alu_->evaluate(); return;
        case TickStage::Mul:              mul_->evaluate(); return;
        case TickStage::Tensor:           tensor_->evaluate(); return;
        case TickStage::CopyEngine:       copy_engine_->evaluate(); return;
        case TickStage::Div:              div_->evaluate(); return;
        case TickStage::Sfu:              sfu_->evaluate(); return;
        case TickStage::Ldst:             ldst_->evaluate(); return;
        case TickStage::SharedMem:        shared_mem_unit_->evaluate(); return;
        case TickStage::GatherFile:       gather_file_->evaluate(); return;
        case TickStage::GlobalLdst:
            if (ideal_ldst_) ideal_ldst_->evaluate(); else coalescing_->evaluate();
            return;
        case TickStage::Cache:            cache_->evaluate(); return;
        case TickStage::MemPortFabric:    mem_if_->evaluate_fabric(); return;
        case TickStage::MemPortDram:      mem_if_->evaluate_dram(); return;
        case TickStage::WriteBufferDrain: cache_->drain_write_buffer(); return;
        case TickStage::WbArbiter:        wb_arbiter_->evaluate(); return;
        case TickStage::Panic:            panic_->evaluate(); return;
        case TickStage::EcallRetire:
            // SYSTEM has no unit. active_ is staged for the scheduler's residency view and
            // deactivation_request_ carries the event to fetch, which applies it a cycle later,
            // so a word the retiring warp wins meanwhile is doomed (spec §4.2). Opcoll holds
            // its output on a frozen cycle, so the re-drive is idempotent.
            if (const auto& dispatched = opcoll_->current_output()) {
                if (dispatched->decoded.target_unit == ExecUnit::SYSTEM &&
                    dispatched->trace.is_ecall) {
                    warps_[dispatched->warp_id].active_.set_next(false);
                    auto bits = deactivation_request_.value();
                    bits[dispatched->warp_id] = true;
                    deactivation_request_.drive(bits);
                }
            }
            return;
        case TickStage::DiscardWritebackResults: discard_writeback_results(); return;
        default:
            break;
    }
    throw std::logic_error("TimingModel::evaluate_stage: stage has no evaluate step");
}

void TimingModel::commit_stage(TickStage stage, bool frozen_tick) {
    switch (stage) {
        case TickStage::Scoreboard:    scoreboard_.commit(); return;
        case TickStage::BranchTracker: branch_tracker_.commit(); return;
        case TickStage::Fetch:         fetch_->commit(); return;
        case TickStage::Decode:        decode_->commit(); return;
        case TickStage::Scheduler:     scheduler_->commit(); return;
        case TickStage::Opcoll:        opcoll_->commit(); return;
        case TickStage::Alu:           alu_->commit(); return;
        case TickStage::Mul:           mul_->commit(); return;
        case TickStage::Tensor:        tensor_->commit(); return;
        case TickStage::CopyEngine:    copy_engine_->commit(); return;
        case TickStage::Div:           div_->commit(); return;
        case TickStage::Sfu:           sfu_->commit(); return;
        case TickStage::Ldst:          ldst_->commit(); return;
        case TickStage::SharedMem:     shared_mem_unit_->commit(); return;
        case TickStage::GatherFile:    gather_file_->commit(); return;
        case TickStage::GlobalLdst:
            if (ideal_ldst_) ideal_ldst_->commit(); else coalescing_->commit();
            return;
        case TickStage::Cache:         cache_->commit(); return;
        case TickStage::MemPort:       mem_if_->commit(); return;
        case TickStage::WbArbiter:     wb_arbiter_->commit(); return;
        case TickStage::Panic:         panic_->commit(); return;
        case TickStage::Warps: {
            // The instruction buffer applies decode's push and the scheduler's pop
            // (pop-then-push), or on a flush request clears and drops both; pc_ / active_ flip.
            const auto& flush_bits = instr_buffer_flush_request_.value();
            for (uint32_t w = 0; w < config_.num_warps; ++w) {
                warps_[w].instr_buffer.commit(flush_bits[w]);
                warps_[w].commit();
            }
            return;
        }
        case TickStage::PanicFlushCompensation:
            if (pending_panic_flush_.value()) {
                compensate_panic_flush(frozen_tick);
            }
            return;
        case TickStage::CrossStageFifos: commit_cross_stage_fifos(); return;
        default:
            break;
    }
    throw std::logic_error("TimingModel::commit_stage: stage has no commit step");
}

// A tensor or copy op counts at issue; one still between its pick and its unit is dropped by
// this tick's flush cascade. Post-commit each slot holds only an op its unit has not
// accepted, so no completion double-decrements.
void TimingModel::compensate_panic_flush(bool frozen_tick) {
    // Three slots: the scheduler's act rank, its issue face and opcoll's output. On an
    // unfrozen tick the face and opcoll's output are one record (opcoll pulled it this
    // tick), so the face counts separately only on a frozen tick.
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
    // The same compensation for CPASYNC's outstanding-copy counter (spec sec 4.6.2).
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

bool TimingModel::tick() {
    cycle_++;
    stats_.total_cycles = cycle_;

    // The single-SM grid join: the grant standing at the pin is consumed before anything
    // evaluates, as MultiSmMachine consumes its node's grant before ticking an SM.
    consume_self_gbar_release();

    // MEMORY boundary capture: open the cycle's staging window. The memory ordering unit is
    // never frozen, so the cycle number is the record's time base: the stream has no logical
    // clock and no STALL record (trace_and_perf_counters.md sec 4.6).
    if (memory_boundary_trace_) {
        memory_boundary_trace_->begin(cycle_);
        memory_boundary_trace_->begin_cycle(cycle_);
    }

    // The one-tick Wires, cleared before anything drives them this tick.
    deactivation_request_.reset();
    instr_buffer_flush_request_.reset();
    panic_issue_inhibit_.reset();

    for (uint32_t w = 0; w < config_.num_warps; ++w) {
        if (warps_[w].active_.current()) {
            stats_.warp_cycles_active[w]++;
        }
        // Stats::tensor_outstanding_peak, sampled from committed scoreboard state before this
        // cycle's issues and completions stage.
        const uint64_t outstanding = scoreboard_.current_outstanding_tensor(w);
        if (outstanding > stats_.tensor_outstanding_peak) {
            stats_.tensor_outstanding_peak = outstanding;
        }
    }

    if (panic_->is_active()) {
        for (TickStage stage : kPanicSeed) seed_stage(stage);
        for (TickStage stage : kPanicEvaluate) evaluate_stage(stage);
        for (TickStage stage : kPanicCommit) commit_stage(stage, false);
        if (memory_boundary_trace_) memory_boundary_trace_->commit_cycle();
        record_cycle_trace(false);
        step_self_gbar_join();
        return !panic_->is_done();
    }

    // The freeze level of this tick (the arbiter's registered stall, spec sec 4.7), sampled
    // before any commit flips it, for the panic-flush compensation.
    const bool frozen_tick = wb_arbiter_->current_writeback_stalled();

    for (TickStage stage : kNormalSeed) seed_stage(stage);

    // Functional-panic observation (spec §4.8.4). Every fault registers in
    // FunctionalModel::execute() at issue without retiring the warp, and is observed here a
    // cycle later; issue sits behind the branch shadow, so a latched fault is on the committed
    // path. The trigger drives panic_issue_inhibit_ so this tick issues nothing, and arms
    // pending_panic_flush_ for the commit-phase cascade.
    bool panic_triggered_this_tick = false;
    if (!panic_->is_active() && func_model_.is_panicked()) {
        panic_->trigger_functional(func_model_.panic_warp(),
                                   func_model_.panic_pc(),
                                   func_model_.panic_cause());
        pending_panic_flush_.drive(true);
        panic_issue_inhibit_.drive(true);
        panic_triggered_this_tick = true;
    }

    for (TickStage stage : kNormalEvaluate) evaluate_stage(stage);
    for (TickStage stage : kNormalCommit) commit_stage(stage, frozen_tick);

    // Panic-flush cascade, armed at this tick's top. Each flush() matches its stage's reset().
    // The SharedMemoryUnit and the AGU FIFOs are not flushed: their work drains during the
    // panic ticks that follow (execution_units_drained()).
    if (pending_panic_flush_.value()) {
        scheduler_->flush();
        opcoll_->flush();
        gather_file_->flush();
        wb_arbiter_->flush();
        branch_tracker_.reset();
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

    // §6.5's DONE at soc scope: the SM's own drain and the port seam's idle (posted writes past
    // the seam complete), the term the multi-SM machine reads. A single-port backend's seam
    // idle is its idle.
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
    // Flash-invalidate L1 before a released warp can load (spec §4.9.1): another SM may have
    // overwritten the last epoch's lines. reset() is the launch path's cold state; readiness
    // required a drained SM, so the tag array is the only state it changes.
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
    GbarSyncNode::Inputs& in = self_node_inputs_[0];
    in.ready = self_face_.current_ready();
    in.drained = self_face_.current_drained();
    in.inactive = all_warps_done();
    self_node_->step(self_node_inputs_);
    GbarSmFace::Inputs fi;
    fi.all_arrived = scheduler_->current_gbar_all_arrived();
    fi.drained = gbarrier_drained();
    fi.release_taken = self_node_->current_release();
    self_face_.step(fi);
}

TimingModel::RunStatus TimingModel::run(uint64_t max_cycles) {
    if (config_.num_sms <= 1 && soc_seam_applies(config_)) return run_in_soc(max_cycles);
    while (tick()) {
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
    // A lone SM in the soc composition (the CL core) runs as a one-SM lockstep machine: its port
    // is already the link (make_soc_memory_port()), and the machine adds the control-plane
    // pipes for the launch, the grid-barrier join and DONE (spec §6.8). The reported count is
    // the machine's: the launch's wall clock as the control plane sees it.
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
        // Snapshots are built post-commit, so current() is this tick's latched value.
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

    // Divergence decoration (spec sec 2.6) for the instruction set_warp() just described,
    // called at the sites that hold its active mask.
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

    // The FIFO head reports the cache's command-stall reason as AT_REST: the coalescer does not
    // admit it into a slot while the command stalls.
    bool first_fifo_entry = true;
    for (const auto& entry : ldst_->current_fifo_entries()) {
        WarpTraceState state = WarpTraceState::LDST_FIFO;
        WarpRestReason reason = WarpRestReason::NONE;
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
        // The in-evaluate stall reason (process_load / process_store) first, else the
        // command-stall reason (MSHR, write-buffer or line-port exhaustion).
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
        // coalesced_memory: every active lane (§2.6) is in one line. unique_line_count() is the
        // coalescer's histogram helper, so the two agree.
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
    // TENSOR is off-arbiter (spec sec 4.6.1, 4.7): it never reports WRITEBACK_WAIT.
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
        // LoadGatherBufferFile's completion predicate (§2.6): a divergent load reports
        // WRITEBACK_WAIT once its active lanes are filled.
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
    // Only the structured trace needs the snapshot every cycle; otherwise arm the lazy build
    // (nothing changes before the next tick's seed, so a later build is identical).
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
        // In-evaluate reason first, then the command-stall reason, as in build_cycle_snapshot().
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

    // Shared Memory track: a busy slice while the SharedMemoryUnit holds an access, carrying
    // the active warp, its remaining cycles and the shared FIFO depth.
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

    // Copy Engine track (spec sec 4.6.2): a busy slice while the engine is busy, carrying the
    // committed FIFO depth, outstanding line reads, started-but-unwritten rows and whether it
    // owns the scratchpad write ports.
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
        // Divergence args (spec sec 2.6): "issue" fires once per instruction for every unit, and
        // IssueOutput always carries its TraceEvent.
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
