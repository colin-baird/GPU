#pragma once

#include "gpu_sim/types.h"
#include <cstdint>
#include <iostream>
#include <array>
#include <string>

namespace gpu_sim {

// End-of-run performance counters. Every field is documented in
// resources/trace_and_perf_counters.md section 6.3. A field comment here, where present,
// names the file that increments it. Fields are not double-buffered; where increments may go is
// cpp_coding_standard.md § `Stats` increments belong in `commit()`.
struct Stats {
    // Global
    uint64_t total_cycles = 0;
    uint64_t total_instructions_issued = 0;
    // True iff a panic drain hit MAX_DRAIN_CYCLES without quiescing (spec §4.8.1 step 5,
    // §4.8.4 point 7); set by panic_controller.cpp.
    bool panic_drain_timeout = false;

    // Issue-time instruction mix, one bin per issued instruction, so sum(issued_by_type) ==
    // total_instructions_issued; the sub-histograms split ALU_R/ALU_I, LOAD/STORE and
    // MUL/DIV by opcode. Counted at issue in warp_scheduler.cpp count_issue_mix().
    static constexpr size_t kNumInstructionTypes =
        static_cast<size_t>(InstructionType::INVALID) + 1;
    static constexpr size_t kNumAluOps = static_cast<size_t>(AluOp::NONE) + 1;
    static constexpr size_t kNumMemOps = static_cast<size_t>(MemOp::NONE) + 1;
    static constexpr size_t kNumMulDivOps =
        static_cast<size_t>(MulDivOp::NONE) + 1;
    std::array<uint64_t, kNumInstructionTypes> issued_by_type{};
    std::array<uint64_t, kNumAluOps> issued_alu_r_ops{};
    std::array<uint64_t, kNumAluOps> issued_alu_i_ops{};
    std::array<uint64_t, kNumMemOps> issued_mem_ops{};
    std::array<uint64_t, kNumMulDivOps> issued_muldiv_ops{};

    // Per-warp
    std::array<uint64_t, MAX_WARPS> warp_instructions{};
    std::array<uint64_t, MAX_WARPS> warp_cycles_active{};
    std::array<uint64_t, MAX_WARPS> warp_stall_scoreboard{};
    std::array<uint64_t, MAX_WARPS> warp_stall_buffer_empty{};
    std::array<uint64_t, MAX_WARPS> warp_stall_branch_shadow{};
    std::array<uint64_t, MAX_WARPS> warp_stall_unit_busy{};
    // Cycles parked at a BARRIER awaiting release; warp_scheduler.cpp.
    std::array<uint64_t, MAX_WARPS> warp_stall_barrier{};
    // Cycles parked at a GBARRIER awaiting the machine-level release; warp_scheduler.cpp.
    std::array<uint64_t, MAX_WARPS> warp_stall_gbarrier{};

    // Pipeline
    uint64_t fetch_skip_count = 0;
    uint64_t fetch_skip_backpressure = 0;   // fetch stalled: decode hasn't consumed previous output
    uint64_t fetch_skip_all_full = 0;        // fetch stalled: every instruction buffer full
    // Fetched words never enrolled (spec §4.2), fetch_stage.cpp: doomed = fetched in a
    // registered redirect's or retirement's window; squashed = behind a taken word.
    uint64_t fetch_doomed_words = 0;
    uint64_t fetch_squashed_words = 0;
    uint64_t scheduler_idle_cycles = 0;
    uint64_t scheduler_frontend_stall_cycles = 0;  // idle: ≥1 active warp has empty buffer
    uint64_t scheduler_stall_backend_cycles = 0;   // idle: every active warp buffered, none issues

    // Issue refusals per ExecUnit (spec §4.3), the fine split of warp_stall_unit_busy[]:
    // a running unit-busy countdown, or a predicted writeback slot already claimed.
    // warp_scheduler.cpp count_verdict_stall().
    std::array<uint64_t, NUM_REAL_EXEC_UNITS> scheduler_unit_busy_stall_cycles{};
    std::array<uint64_t, NUM_REAL_EXEC_UNITS> scheduler_writeback_contention_stall_cycles{};
    uint64_t scheduler_ldst_fifo_full_stall_cycles = 0;
    // Scans refusing a GLOBAL op at the per-warp LSU-outstanding gate (spec §4.3);
    // warp_scheduler.cpp.
    uint64_t scheduler_lsu_outstanding_stall_cycles = 0;
    // Cycles a TMMA/TMEMLD/TMEMZ was refused by the tensor FIFO-occupancy gate (spec §4.3);
    // warp_scheduler.cpp.
    uint64_t tensor_fifo_full_stall_cycles = 0;
    // Cycles a warp waited at TWAIT above its threshold; warp_scheduler.cpp.
    uint64_t twait_stall_cycles = 0;
    // Cycles a CPASYNC was refused by the copy FIFO-occupancy gate (spec §4.3);
    // warp_scheduler.cpp.
    uint64_t copy_fifo_full_stall_cycles = 0;
    // Cycles a warp waited at CPWAIT above its threshold (spec §2.7.3); warp_scheduler.cpp.
    uint64_t cpwait_stall_cycles = 0;

    // All-warp BARRIER: arrivals = BARRIERs issued, releases = barriers satisfied;
    // warp_scheduler.cpp.
    uint64_t barrier_arrivals = 0;
    uint64_t barrier_releases = 0;

    // GBARRIER on this SM: arrivals = GBARRIERs issued, releases = machine releases granted;
    // warp_scheduler.cpp.
    uint64_t gbarrier_arrivals = 0;
    uint64_t gbarrier_releases = 0;
    // Cycles every resident warp sat parked at a GBARRIER, and the subset presenting ready to
    // the sync node; multi_sm_machine.cpp, or TimingModel::consume_self_gbar_release().
    uint64_t gbarrier_parked_cycles = 0;
    uint64_t gbarrier_ready_wait_cycles = 0;

    uint64_t operand_collector_busy_cycles = 0;
    uint64_t branch_predictions = 0;
    uint64_t branch_mispredictions = 0;
    uint64_t branch_flushes = 0;

    // Warp divergence (spec §2.6): resolutions counted at the ALU resolve point
    // (alu_unit.cpp); join_merges counts JOINs that merged, not stack entries popped.
    // setrpc_issued and divergence_stack_peak (one scalar high-water mark) come from
    // warp_scheduler.cpp.
    uint64_t divergent_branches = 0;
    uint64_t join_switches = 0;
    uint64_t join_merges = 0;
    uint64_t join_nops = 0;
    uint64_t setrpc_issued = 0;
    uint64_t divergence_stack_peak = 0;

    // Per execution unit
    struct UnitStats {
        uint64_t busy_cycles = 0;
        uint64_t instructions = 0;
    };
    UnitStats alu_stats;
    UnitStats mul_stats;
    UnitStats div_stats;
    UnitStats ldst_stats;

    // SFU (spec §2.3): func_instructions[fid] counts ops by function ID (raw TLOOKUP is 0),
    // instructions == sum(func_instructions); sfu_unit.cpp.
    struct SfuStats {
        uint64_t busy_cycles = 0;
        uint64_t instructions = 0;
        std::array<uint64_t, 16> func_instructions{};
    };
    SfuStats sfu_stats;

    // Memory system
    uint64_t cache_hits = 0;
    uint64_t cache_misses = 0;
    uint64_t load_hits = 0;
    uint64_t load_misses = 0;
    uint64_t store_hits = 0;
    uint64_t store_misses = 0;
    uint64_t mshr_stall_cycles = 0;
    uint64_t write_buffer_stall_cycles = 0;
    // Index N-1 counts accesses touching N unique lines over active lanes; the total is the
    // line requests issued. coalescing_unit.cpp.
    std::array<uint64_t, WARP_SIZE> unique_lines_histogram{};
    uint64_t total_line_requests = 0;
    uint64_t external_memory_reads = 0;
    uint64_t external_memory_writes = 0;
    uint64_t external_read_latency_total = 0;   // summed submit→response cycles, completed reads
    uint64_t external_read_latency_count = 0;   // reads in external_read_latency_total
    uint64_t total_load_latency = 0;
    uint64_t total_loads_completed = 0;
    uint64_t gather_buffer_stall_cycles = 0;
    uint64_t gather_buffer_port_conflict_cycles = 0;
    // Idealized load/store path (SimConfig::ideal_ldst_latency_cycles; zero otherwise): ops
    // retired and their summed achieved latency in cycles; ideal_ldst_path.cpp.
    uint64_t ideal_ldst_ops = 0;
    uint64_t ideal_ldst_latency_total = 0;
    // Completed loads to x0, dropped without a writeback-port cycle; load_gather_buffer.cpp
    // and shared_memory_unit.cpp.
    uint64_t loads_dropped_x0 = 0;
    uint64_t mshr_merged_loads = 0;
    uint64_t mshr_merged_stores = 0;
    // Tag hits dispositioned as secondaries behind an un-drained same-line chain (spec §5.4);
    // a subset of cache_hits. cache.cpp.
    uint64_t resident_chained_accesses = 0;
    // Cycles a miss ALLOCATE was held behind a same-line write-through record still inside
    // the cache (spec §5.4); cache.cpp.
    uint64_t record_read_hold_cycles = 0;
    // Cycles a command was refused against a same-cycle chain-closing pin clear for its
    // line; cache.cpp.
    uint64_t chain_close_retry_cycles = 0;
    uint64_t line_pin_stall_cycles = 0;
    uint64_t secondary_drain_cycles = 0;
    // Cycles a command was rejected by a same-cycle fill into its set; cache.cpp.
    uint64_t fill_conflict_retry_cycles = 0;
    // Cycles a write-through enqueue lost the single write-buffer enqueue port; cache.cpp.
    uint64_t write_buffer_port_conflict_cycles = 0;
    // Store misses served by write-around (spec §5.3); a subset of store_misses. cache.cpp.
    uint64_t write_around_store_misses = 0;
    // Cycles a read submission was held by the write-buffer read-ordering screen
    // (spec §5.3.2); cache.cpp.
    uint64_t read_screen_hold_cycles = 0;
    // Cycles the external port held a read behind an outstanding overlapping write
    // (spec §5.6.1); dramsim3_memory.cpp.
    uint64_t external_read_order_hold_cycles = 0;
    // HBM fabric (memory_backend "hbm_f2", spec §5.6.2): per-pseudo-channel line reads,
    // line writes and AXI beats; off-segment accesses; bridge-face refusal cycles and their
    // read-after-write share; AXI ticks a non-local beat waited for its lateral link. hbm_f2.cpp.
    std::array<uint64_t, 32> hbm_pc_reads{};
    std::array<uint64_t, 32> hbm_pc_writes{};
    std::array<uint64_t, 32> hbm_pc_beats{};
    uint64_t hbm_nonlocal_accesses = 0;
    uint64_t hbm_bridge_stall_cycles = 0;
    uint64_t hbm_bridge_raw_hold_cycles = 0;
    uint64_t hbm_lateral_stall_ticks = 0;
    // Beats across the lane<->line network (spec §5.3.1); at line_port_beat_lanes = 32 it
    // counts operations, not exclusive busy cycles. cache.cpp.
    uint64_t line_port_busy_cycles = 0;
    // Cycles a fill's load extraction was deferred by a busy lane<->line network; cache.cpp.
    uint64_t line_port_wait_fill_cycles = 0;
    // Cycles a secondary-chain drain was held by a busy lane<->line network; cache.cpp.
    uint64_t line_port_wait_drain_cycles = 0;
    // Cycles a hit command was refused solely by a busy lane<->line network; cache.cpp.
    uint64_t line_port_wait_cmd_cycles = 0;
    // Dynamic-packing beat lower bound per accepted line request, recorded under both
    // mappings whatever the config charges; coalescing_unit.cpp l1_bank_group_beat_count().
    uint64_t l1_bank_beats_quarter = 0;
    uint64_t l1_bank_beats_interleaved = 0;
    // Raw-packing histograms, index packing - 1, packing in [1, 7]; coalescing_unit.cpp.
    std::array<uint64_t, 8> l1_bank_beats_histogram_quarter{};
    std::array<uint64_t, 8> l1_bank_beats_histogram_interleaved{};
    // Fixed-phase walk beats (spec §5.3), the architectural charge, under both mappings;
    // histograms indexed beats - 4. coalescing_unit.cpp l1_fixed_phase_beat_count().
    uint64_t l1_fixed_phase_beats_quarter = 0;
    uint64_t l1_fixed_phase_beats_interleaved = 0;
    std::array<uint64_t, 13> l1_fixed_phase_histogram_quarter{};
    std::array<uint64_t, 13> l1_fixed_phase_histogram_interleaved{};

    // Shared memory (scratchpad).
    uint64_t shared_mem_loads = 0;
    uint64_t shared_mem_stores = 0;
    // Sum over accesses of (bank_conflict_degree - 1) over active lanes, in extra cycles;
    // shared_memory_unit.cpp.
    uint64_t shared_mem_bank_conflicts = 0;
    // Index N-1 counts accesses of conflict degree N; shared_memory_unit.cpp.
    std::array<uint64_t, WARP_SIZE> shared_mem_conflict_histogram{};
    // Lane->bank routing shape of a SHLD/SHST over active lanes, from smem_access_pattern()
    // (shared_memory_unit.h); ordered cheapest routing first.
    enum class SmemAccessPattern : uint8_t {
        IDENTITY = 0,   // one shared bank row, bank(l) == l -- fixed mapping
        XOR_PERM,       // one shared bank row, bank(l) == l ^ s, constant s
        BROADCAST,      // all active lanes access one single word
        SEG_BROADCAST,  // one shared bank row, degree 1, duplicate words
        ROW_PERM,       // one shared bank row, non-XOR lane<->bank permutation
        MULTI_ROW,      // degree 1 but banks addressed at differing rows
        CONFLICTED,     // bank_conflict_degree >= 2 (multicycle regardless)
        COUNT
    };
    static constexpr size_t kNumSmemPatterns =
        static_cast<size_t>(SmemAccessPattern::COUNT);
    // Access counts per SmemAccessPattern, by direction; shared_memory_unit.cpp.
    std::array<uint64_t, kNumSmemPatterns> shared_mem_pattern_loads{};
    std::array<uint64_t, kNumSmemPatterns> shared_mem_pattern_stores{};
    // SHST drains started while the tensor streamer held its read-port grant (spec §5.7);
    // shared_memory_unit.cpp.
    uint64_t shared_mem_stores_during_stream = 0;
    // Fixed-mapping datapath split, computed whatever the config charges: fast and slow
    // accesses, and the slow path's bank cycles; shared_memory_unit.cpp.
    uint64_t shared_mem_fixed_fast_accesses = 0;
    uint64_t shared_mem_fixed_slow_accesses = 0;
    uint64_t shared_mem_fixed_slow_cycles = 0;

    // Tensor core (spec §4.6.1, §5.7): TMMAs completed, array-active cycles, and cycles the
    // streamer held its SMEM grant; tensor_unit.cpp.
    uint64_t tensor_mma_count = 0;
    uint64_t tensor_tile_cycles = 0;
    uint64_t tensor_stream_smem_blocked_cycles = 0;
    // Index N counts cycles the orchestrator FIFO held N ops, clamped at 16; sampled in
    // TensorUnit::commit().
    std::array<uint64_t, 17> tensor_fifo_occupancy_histogram{};

    // Operand staging (spec §4.6.1): fills started, bank-row fetch cycles, and cycles a
    // ready op waited for its operands; tensor_unit.cpp.
    uint64_t tensor_stage_fills = 0;
    uint64_t tensor_stage_fetch_cycles = 0;
    uint64_t tensor_stage_start_stall_cycles = 0;

    // Streamer bank model (spec §4.6.1 operand contract C1-C3), observation only: ops
    // breaking each clause, and the uncharged summed (degree - 1); tensor_unit.cpp.
    uint64_t tensor_stream_align_violations = 0;
    uint64_t tensor_stream_interstream_violations = 0;
    uint64_t tensor_stream_intrastream_violations = 0;
    uint64_t tensor_stream_contract_violations = 0;
    uint64_t tensor_stream_bank_conflict_cycles = 0;
    // Index N-1 counts ops whose worst per-cycle degree was N; tensor_unit.cpp.
    std::array<uint64_t, WARP_SIZE> tensor_stream_conflict_histogram{};

    // TMEMRD hazard checker, observation only: TMEMRDs issued with a nonzero
    // outstanding-tensor count, and those reading a row with an own-warp write pending (a
    // kernel bug). WarpScheduler::observe_tmem_hazard(), from select_rank().
    uint64_t tmemrd_issued_nonzero_count = 0;
    uint64_t tmemrd_hazard_violations = 0;

    // Cycles a ready TMEMRD was held by the row-parity issue gate (spec §4.3, §7.1);
    // WarpScheduler::select_rank().
    uint64_t tmemrd_parity_gate_cycles = 0;

    // Peak per-warp outstanding-tensor count, observation only; timing_model.cpp.
    uint64_t tensor_outstanding_peak = 0;

    // Copy engine (spec §2.7, §4.6.2): descriptors completed, rows written, line reads
    // issued, busy cycles; copy_engine.cpp.
    uint64_t copy_descriptors_completed = 0;
    uint64_t copy_rows_written = 0;
    uint64_t copy_line_reads = 0;
    uint64_t copy_engine_busy_cycles = 0;
    // Index N counts cycles N line buffers were resident, saturating in the last bin;
    // copy_engine.cpp.
    static constexpr size_t kCopyInflightHistBins = 33;
    std::array<uint64_t, kCopyInflightHistBins> copy_inflight_histogram{};
    // Busy cycles with no row written while a line read was unreturned; copy_engine.cpp.
    uint64_t copy_mem_wait_cycles = 0;
    // Cycles a head SHST was withheld for the engine's write-port grant (spec §5.7);
    // shared_memory_unit.cpp.
    uint64_t copy_write_port_blocked_shst_cycles = 0;

    // Writeback (spec §4.7): cycles a due reserved-slot writeback lost the port to a load
    // (writeback_arbiter.cpp evaluate()).
    uint64_t fixed_writeback_preempted_cycles = 0;
    // Cycles the registered writeback stall held the freeze domain; writeback_arbiter.cpp.
    uint64_t writeback_frozen_cycles = 0;
    // Preemptions won by a scratchpad SHLD completion (spec §4.7, §5.7); writeback_arbiter.cpp.
    uint64_t smem_writeback_preempt_cycles = 0;
    // SHLD reserved writeback (spec §4.3, §4.7): reservations, completions in, before and
    // after their slot, and deferrals for a claimed slot; warp_scheduler.cpp and
    // shared_memory_unit.cpp.
    uint64_t smem_wb_reserved = 0;
    uint64_t smem_wb_reserved_hits = 0;
    uint64_t smem_wb_reserved_early = 0;
    uint64_t smem_wb_reserved_late = 0;
    uint64_t smem_wb_reserve_deferral_cycles = 0;
    // Scans refusing a TMMA/TMEMLD at the shared-store RAW gate (spec §5.7); warp_scheduler.cpp.
    uint64_t smem_store_drain_stall_cycles = 0;
    // Cycles an all-arrived BARRIER release waited for scratchpad store quiescence
    // (spec §4.9, §5.7); warp_scheduler.cpp.
    uint64_t barrier_smem_drain_hold_cycles = 0;
    // Divides drained before their reserved slot; writeback_arbiter.cpp.
    uint64_t divide_opportunistic_drain_count = 0;
    // Divides drained at their reserved slot; writeback_arbiter.cpp.
    uint64_t divide_reserved_drain_count = 0;

    void report(std::ostream& out, uint32_t num_warps) const;
    void report_json(std::ostream& out, uint32_t num_warps) const;
};

} // namespace gpu_sim
