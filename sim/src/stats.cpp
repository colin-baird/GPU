#include "gpu_sim/stats.h"
#include <iomanip>
#include <sstream>

namespace gpu_sim {

namespace {

// Display names for the issue-time mix histograms, in enum order. Each table
// covers its enum through the trailing sentinel (INVALID / NONE) so the array
// bound is the matching Stats::kNum* constant.
const char* const kInstructionTypeNames[] = {
    "ALU_R", "ALU_I", "LUI", "AUIPC", "LOAD", "STORE", "BRANCH", "JAL", "JALR",
    "MUL", "DIV", "TMMA", "TLOOKUP", "SFU", "SHLD", "SHST", "TMEMLD", "TMEMRD",
    "TMEMZ", "TWAIT", "SETRPC", "JOIN", "ECALL", "EBREAK", "CSR", "FENCE",
    "BARRIER", "TMEMBASE", "CPASYNC", "CPSHAPE", "CPWAIT", "GBARRIER",
    "INVALID"};
static_assert(sizeof(kInstructionTypeNames) / sizeof(kInstructionTypeNames[0])
                  == Stats::kNumInstructionTypes,
              "instruction-type name table out of step with InstructionType");

const char* const kAluOpNames[] = {"add", "sub", "xor", "or",  "and",
                                   "sll", "srl", "sra", "slt", "sltu", "none"};
static_assert(sizeof(kAluOpNames) / sizeof(kAluOpNames[0]) == Stats::kNumAluOps,
              "ALU-op name table out of step with AluOp");

const char* const kMemOpNames[] = {"lb", "lh", "lw", "lbu", "lhu",
                                   "sb", "sh", "sw", "none"};
static_assert(sizeof(kMemOpNames) / sizeof(kMemOpNames[0]) == Stats::kNumMemOps,
              "mem-op name table out of step with MemOp");

const char* const kMulDivOpNames[] = {"mul",  "mulh", "mulhsu", "mulhu", "div",
                                      "divu", "rem",  "remu",   "none"};
static_assert(sizeof(kMulDivOpNames) / sizeof(kMulDivOpNames[0])
                  == Stats::kNumMulDivOps,
              "mul/div-op name table out of step with MulDivOp");

} // namespace

void Stats::report(std::ostream& out, uint32_t num_warps) const {
    out << "=== GPU Simulator Statistics ===\n\n";

    out << "--- Global ---\n";
    out << "Total cycles:              " << total_cycles << "\n";
    out << "Total instructions issued: " << total_instructions_issued << "\n";
    if (total_cycles > 0) {
        out << "IPC:                       " << std::fixed << std::setprecision(3)
            << static_cast<double>(total_instructions_issued) / static_cast<double>(total_cycles) << "\n";
    }
    if (panic_drain_timeout) {
        out << "Panic drain timeout:       yes (pipeline did not quiesce within MAX_DRAIN_CYCLES)\n";
    }
    out << "\n";

    out << "--- Per-Warp ---\n";
    for (uint32_t w = 0; w < num_warps; ++w) {
        out << "Warp " << w << ": issued=" << warp_instructions[w]
            << " active_cycles=" << warp_cycles_active[w]
            << " stall_scoreboard=" << warp_stall_scoreboard[w]
            << " stall_buffer_empty=" << warp_stall_buffer_empty[w]
            << " stall_branch_shadow=" << warp_stall_branch_shadow[w]
            << " stall_unit_busy=" << warp_stall_unit_busy[w]
            << " stall_barrier=" << warp_stall_barrier[w]
            << " stall_gbarrier=" << warp_stall_gbarrier[w] << "\n";
    }
    out << "\n";

    out << "--- Pipeline ---\n";
    out << "Fetch skips:               " << fetch_skip_count << "\n";
    out << "  Backpressure:            " << fetch_skip_backpressure << "\n";
    out << "  All buffers full:        " << fetch_skip_all_full << "\n";
    out << "Fetch doomed words:        " << fetch_doomed_words << "\n";
    out << "Fetch squashed words:      " << fetch_squashed_words << "\n";
    out << "Scheduler idle cycles:     " << scheduler_idle_cycles << "\n";
    out << "  Frontend stall:          " << scheduler_frontend_stall_cycles << "\n";
    out << "  Backend stall:           " << scheduler_stall_backend_cycles << "\n";
    {
        uint64_t unit_busy_total = 0;
        uint64_t wb_contention_total = 0;
        for (size_t u = 0; u < scheduler_unit_busy_stall_cycles.size(); ++u) {
            unit_busy_total += scheduler_unit_busy_stall_cycles[u];
            wb_contention_total += scheduler_writeback_contention_stall_cycles[u];
        }
        out << "  Unit-busy stall:         " << unit_busy_total << "\n";
        out << "  Writeback-contention:    " << wb_contention_total << "\n";
        out << "  LDST FIFO-full stall:    " << scheduler_ldst_fifo_full_stall_cycles << "\n";
        out << "  LSU-outstanding stall:   " << scheduler_lsu_outstanding_stall_cycles << "\n";
        out << "  Tensor FIFO-full stall:  " << tensor_fifo_full_stall_cycles << "\n";
        out << "  TWAIT stall:             " << twait_stall_cycles << "\n";
        out << "  Copy FIFO-full stall:    " << copy_fifo_full_stall_cycles << "\n";
        out << "  CPWAIT stall:            " << cpwait_stall_cycles << "\n";
    }
    out << "Barrier arrivals:          " << barrier_arrivals << "\n";
    out << "Barrier releases:          " << barrier_releases << "\n";
    out << "Grid-barrier arrivals:     " << gbarrier_arrivals << "\n";
    out << "Grid-barrier releases:     " << gbarrier_releases << "\n";
    out << "Grid-barrier parked cycles: " << gbarrier_parked_cycles << "\n";
    out << "Grid-barrier ready wait:   " << gbarrier_ready_wait_cycles << "\n";
    out << "Operand collector busy:    " << operand_collector_busy_cycles << "\n";
    out << "Branch predictions:        " << branch_predictions << "\n";
    out << "Branch mispredictions:     " << branch_mispredictions << "\n";
    out << "Branch flushes:            " << branch_flushes << "\n";
    out << "\n";

    out << "--- Warp Divergence ---\n";
    out << "SETRPC issued:              " << setrpc_issued << "\n";
    out << "Divergent branches:         " << divergent_branches << "\n";
    out << "JOIN switches:               " << join_switches << "\n";
    out << "JOIN merges:                 " << join_merges << "\n";
    out << "JOIN no-ops:                 " << join_nops << "\n";
    out << "Reconvergence stack peak:    " << divergence_stack_peak << "\n";
    out << "\n";

    out << "--- Execution Units ---\n";
    auto print_unit = [&](const char* name, const UnitStats& s) {
        out << name << ": busy=" << s.busy_cycles << " instructions=" << s.instructions;
        if (total_cycles > 0) {
            out << " utilization=" << std::fixed << std::setprecision(1)
                << (100.0 * s.busy_cycles / total_cycles) << "%";
        }
        out << "\n";
    };
    print_unit("ALU    ", alu_stats);
    print_unit("MUL    ", mul_stats);
    print_unit("DIV    ", div_stats);
    print_unit("LD/ST  ", ldst_stats);
    out << "SFU    : busy=" << sfu_stats.busy_cycles
        << " instructions=" << sfu_stats.instructions;
    if (total_cycles > 0) {
        out << " utilization=" << std::fixed << std::setprecision(1)
            << (100.0 * sfu_stats.busy_cycles / total_cycles) << "%";
    }
    out << "\n";
    for (uint32_t f = 0; f < sfu_stats.func_instructions.size(); ++f) {
        if (sfu_stats.func_instructions[f] == 0) continue;
        out << "  fn " << std::setw(2) << f << ":                 "
            << sfu_stats.func_instructions[f] << "\n";
    }
    out << "\n";

    {
        out << "--- Instruction Mix (issue slots) ---\n";
        auto pct = [&](uint64_t n) {
            std::ostringstream s;
            if (total_instructions_issued > 0) {
                s << " (" << std::fixed << std::setprecision(2)
                  << (100.0 * static_cast<double>(n) /
                      static_cast<double>(total_instructions_issued))
                  << "%)";
            }
            return s.str();
        };
        for (size_t t = 0; t < kNumInstructionTypes; ++t) {
            if (issued_by_type[t] == 0) continue;
            out << "  " << std::setw(12) << std::left
                << kInstructionTypeNames[t] << std::right << std::setw(12)
                << issued_by_type[t] << pct(issued_by_type[t]) << "\n";
        }
        auto print_hist = [&](const char* label, const uint64_t* bins,
                              const char* const* names, size_t count) {
            bool any = false;
            for (size_t i = 0; i < count; ++i) any |= bins[i] != 0;
            if (!any) return;
            out << "  " << label << ":\n";
            for (size_t i = 0; i < count; ++i) {
                if (bins[i] == 0) continue;
                out << "    " << std::setw(10) << std::left << names[i]
                    << std::right << std::setw(12) << bins[i]
                    << pct(bins[i]) << "\n";
            }
        };
        print_hist("ALU_R ops", issued_alu_r_ops.data(), kAluOpNames, kNumAluOps);
        print_hist("ALU_I ops", issued_alu_i_ops.data(), kAluOpNames, kNumAluOps);
        print_hist("mem ops", issued_mem_ops.data(), kMemOpNames, kNumMemOps);
        print_hist("mul/div ops", issued_muldiv_ops.data(), kMulDivOpNames,
                   kNumMulDivOps);
        out << "\n";
    }

    out << "--- Memory System ---\n";
    uint64_t total_accesses = cache_hits + cache_misses;
    out << "Cache hits:                " << cache_hits << "\n";
    out << "Cache misses:              " << cache_misses << "\n";
    if (total_accesses > 0) {
        out << "Hit rate:                  " << std::fixed << std::setprecision(1)
            << (100.0 * cache_hits / total_accesses) << "%\n";
    }
    out << "Load hits/misses:          " << load_hits << "/" << load_misses << "\n";
    out << "Store hits/misses:         " << store_hits << "/" << store_misses << "\n";
    out << "MSHR stall cycles:         " << mshr_stall_cycles << "\n";
    out << "Write buffer stall cycles: " << write_buffer_stall_cycles << "\n";
    out << "Total line requests:       " << total_line_requests << "\n";
    {
        uint64_t total_accesses_hist = 0;
        for (uint64_t c : unique_lines_histogram) total_accesses_hist += c;
        out << "Unique lines/access:       " << total_accesses_hist << " accesses\n";
        for (uint32_t n = 0; n < WARP_SIZE; ++n) {
            if (unique_lines_histogram[n] == 0) continue;
            out << "  " << std::setw(2) << (n + 1) << " line(s):              "
                << unique_lines_histogram[n] << "\n";
        }
    }
    out << "External memory reads:     " << external_memory_reads << "\n";
    out << "External memory writes:    " << external_memory_writes << "\n";
    if (external_read_latency_count > 0) {
        out << "Avg external read latency: " << std::fixed << std::setprecision(1)
            << static_cast<double>(external_read_latency_total) /
                   static_cast<double>(external_read_latency_count)
            << " cycles (" << external_read_latency_count << " samples)\n";
    }
    out << "Gather buffer stall:       " << gather_buffer_stall_cycles << "\n";
    out << "Gather buffer port conf.:  " << gather_buffer_port_conflict_cycles << "\n";
    if (ideal_ldst_ops > 0) {
        out << "Ideal LSU achieved lat.:   "
            << static_cast<double>(ideal_ldst_latency_total) /
                   static_cast<double>(ideal_ldst_ops)
            << " cycles (" << ideal_ldst_ops << " ops)\n";
    }
    out << "Loads dropped (x0 dest):   " << loads_dropped_x0 << "\n";
    out << "MSHR merged loads:         " << mshr_merged_loads << "\n";
    out << "MSHR merged stores:        " << mshr_merged_stores << "\n";
    out << "Line pin stall cycles:     " << line_pin_stall_cycles << "\n";
    out << "Secondary drain cycles:    " << secondary_drain_cycles << "\n";
    out << "Fill conflict retry cycles:" << fill_conflict_retry_cycles << "\n";
    out << "Write buffer port conflict cycles:" << write_buffer_port_conflict_cycles << "\n";
    out << "Write-around store misses: " << write_around_store_misses << "\n";
    out << "Resident chained accesses: " << resident_chained_accesses << "\n";
    out << "Record read hold cycles:   " << record_read_hold_cycles << "\n";
    out << "Chain close retry cycles:  " << chain_close_retry_cycles << "\n";
    out << "Read screen hold cycles:   " << read_screen_hold_cycles << "\n";
    out << "Port order hold cycles:    " << external_read_order_hold_cycles << "\n";
    {
        uint64_t hbm_accesses = 0;
        for (uint32_t pc = 0; pc < 32; ++pc) hbm_accesses += hbm_pc_reads[pc] + hbm_pc_writes[pc];
        if (hbm_accesses > 0) {
            out << "HBM bridge stall cycles:   " << hbm_bridge_stall_cycles
                << " (RAW hold " << hbm_bridge_raw_hold_cycles << ")\n";
            out << "HBM non-local accesses:    " << hbm_nonlocal_accesses << "\n";
            out << "HBM lateral stall ticks:   " << hbm_lateral_stall_ticks << "\n";
            for (uint32_t pc = 0; pc < 32; ++pc) {
                if (hbm_pc_reads[pc] == 0 && hbm_pc_writes[pc] == 0) continue;
                out << "  HBM PC " << std::setw(2) << pc << ":              reads=" << hbm_pc_reads[pc]
                    << " writes=" << hbm_pc_writes[pc] << " beats=" << hbm_pc_beats[pc] << "\n";
            }
        }
    }
    out << "Line port busy cycles:     " << line_port_busy_cycles << "\n";
    out << "Line port wait (fill):     " << line_port_wait_fill_cycles << "\n";
    out << "Line port wait (drain):    " << line_port_wait_drain_cycles << "\n";
    out << "Line port wait (cmd):      " << line_port_wait_cmd_cycles << "\n";
    out << "L1 bank beats (quarter):   " << l1_bank_beats_quarter << "\n";
    out << "L1 bank beats (interleave):" << l1_bank_beats_interleaved << "\n";
    {
        auto print_bank_hist = [&out](const char* label,
                                      const std::array<uint64_t, 8>& hist) {
            uint64_t total = 0;
            for (uint64_t c : hist) total += c;
            if (total == 0) return;
            out << label << "\n";
            for (uint32_t n = 0; n < hist.size(); ++n) {
                if (hist[n] == 0) continue;
                out << "  " << std::setw(2) << (n + 1) << " beat(s):              "
                    << hist[n] << "\n";
            }
        };
        print_bank_hist("Bank beats/request (quarter):", l1_bank_beats_histogram_quarter);
        print_bank_hist("Bank beats/request (interleaved):", l1_bank_beats_histogram_interleaved);
    }
    out << "L1 phased beats (quarter): " << l1_fixed_phase_beats_quarter << "\n";
    out << "L1 phased beats (intrlvd): " << l1_fixed_phase_beats_interleaved << "\n";
    {
        auto print_phase_hist = [&out](const char* label,
                                       const std::array<uint64_t, 13>& hist) {
            uint64_t total = 0;
            for (uint64_t c : hist) total += c;
            if (total == 0) return;
            out << label << "\n";
            for (uint32_t n = 0; n < hist.size(); ++n) {
                if (hist[n] == 0) continue;
                out << "  " << std::setw(2) << (n + 4) << " beat(s):              "
                    << hist[n] << "\n";
            }
        };
        print_phase_hist("Phased beats/request (quarter):", l1_fixed_phase_histogram_quarter);
        print_phase_hist("Phased beats/request (interleaved):", l1_fixed_phase_histogram_interleaved);
    }
    if (total_loads_completed > 0) {
        out << "Avg load latency:          " << std::fixed << std::setprecision(1)
            << static_cast<double>(total_load_latency) / static_cast<double>(total_loads_completed)
            << " cycles\n";
    }
    out << "\n";

    out << "--- Shared Memory ---\n";
    out << "Shared mem loads:          " << shared_mem_loads << "\n";
    out << "Shared mem stores:         " << shared_mem_stores << "\n";
    out << "Stores during stream:      " << shared_mem_stores_during_stream << "\n";
    out << "Bank conflict extra cycles:" << shared_mem_bank_conflicts << "\n";
    out << "Fixed-map fast accesses:   " << shared_mem_fixed_fast_accesses << "\n";
    out << "Fixed-map slow accesses:   " << shared_mem_fixed_slow_accesses << "\n";
    out << "Fixed-map slow cycles:     " << shared_mem_fixed_slow_cycles << "\n";
    {
        uint64_t total_accesses_hist = 0;
        for (uint64_t c : shared_mem_conflict_histogram) total_accesses_hist += c;
        out << "Bank-conflict degree hist: " << total_accesses_hist << " accesses\n";
        for (uint32_t n = 0; n < WARP_SIZE; ++n) {
            if (shared_mem_conflict_histogram[n] == 0) continue;
            out << "  degree " << std::setw(2) << (n + 1) << ":             "
                << shared_mem_conflict_histogram[n] << "\n";
        }
    }
    {
        static const char* const kPatternNames[kNumSmemPatterns] = {
            "identity", "xor-perm", "broadcast", "seg-broadcast",
            "row-perm", "multi-row", "conflicted"};
        out << "Access-pattern hist (loads/stores):\n";
        for (size_t n = 0; n < kNumSmemPatterns; ++n) {
            if (shared_mem_pattern_loads[n] == 0 &&
                shared_mem_pattern_stores[n] == 0) {
                continue;
            }
            out << "  " << std::setw(13) << kPatternNames[n] << ": "
                << shared_mem_pattern_loads[n] << " / "
                << shared_mem_pattern_stores[n] << "\n";
        }
    }
    out << "\n";

    out << "--- Tensor Core ---\n";
    out << "TMMA completions:          " << tensor_mma_count << "\n";
    out << "Tile-active cycles:        " << tensor_tile_cycles << "\n";
    out << "Streamer SMEM-blocked cyc.:" << tensor_stream_smem_blocked_cycles << "\n";
    {
        uint64_t total_samples = 0;
        for (uint64_t c : tensor_fifo_occupancy_histogram) total_samples += c;
        out << "FIFO occupancy histogram:  " << total_samples << " cycles\n";
        for (uint32_t n = 0; n < tensor_fifo_occupancy_histogram.size(); ++n) {
            if (tensor_fifo_occupancy_histogram[n] == 0) continue;
            out << "  occupancy " << std::setw(2) << n << ":           "
                << tensor_fifo_occupancy_histogram[n] << "\n";
        }
    }
    out << "Stage fills:               " << tensor_stage_fills
        << " (fetch cyc. " << tensor_stage_fetch_cycles << ")\n";
    out << "Stage start-stall cycles:  " << tensor_stage_start_stall_cycles << "\n";
    out << "Stream contract violations:" << tensor_stream_contract_violations
        << " (align " << tensor_stream_align_violations
        << ", inter-stream " << tensor_stream_interstream_violations
        << ", intra-stream " << tensor_stream_intrastream_violations << ")\n";
    out << "Stream bank-conflict cyc.: " << tensor_stream_bank_conflict_cycles
        << " (modelled, never charged)\n";
    {
        uint64_t total_ops = 0;
        for (uint64_t c : tensor_stream_conflict_histogram) total_ops += c;
        out << "Stream degree histogram:   " << total_ops << " ops\n";
        for (uint32_t n = 0; n < WARP_SIZE; ++n) {
            if (tensor_stream_conflict_histogram[n] == 0) continue;
            out << "  degree " << std::setw(2) << (n + 1) << ":             "
                << tensor_stream_conflict_histogram[n] << "\n";
        }
    }
    out << "TMEMRD at nonzero count:   " << tmemrd_issued_nonzero_count << "\n";
    out << "TMEMRD hazard violations:  " << tmemrd_hazard_violations
        << (tmemrd_hazard_violations != 0 ? "  *** SOFTWARE CONTRACT VIOLATION ***" : "")
        << "\n";
    out << "TMEMRD parity gate cycles: " << tmemrd_parity_gate_cycles
        << " (issue deferred; TMEM row-parity read port)\n";
    out << "Outstanding-tensor peak:   " << tensor_outstanding_peak
        << " (per-warp max; uint8 counter, gated at tensor_fifo_depth)\n";
    out << "\n";

    out << "--- Copy Engine ---\n";
    out << "Descriptors completed:     " << copy_descriptors_completed << "\n";
    out << "Rows written:              " << copy_rows_written << "\n";
    out << "Line reads:                " << copy_line_reads << "\n";
    out << "Engine busy cycles:        " << copy_engine_busy_cycles << "\n";
    out << "Memory-wait cycles:        " << copy_mem_wait_cycles << "\n";
    out << "FIFO-full stall cycles:    " << copy_fifo_full_stall_cycles << "\n";
    out << "CPWAIT stall cycles:       " << cpwait_stall_cycles << "\n";
    out << "SHST write-port blocked:   " << copy_write_port_blocked_shst_cycles << "\n";
    out << "\n";

    out << "--- Writeback ---\n";
    out << "Fixed WB preempted cycles: " << fixed_writeback_preempted_cycles << "\n";
    out << "WB frozen cycles:          " << writeback_frozen_cycles << "\n";
    out << "SMEM WB preempt cycles:    " << smem_writeback_preempt_cycles << "\n";
    out << "SHLD reserved WB: " << smem_wb_reserved << " (hits "
        << smem_wb_reserved_hits << ", early " << smem_wb_reserved_early
        << ", late " << smem_wb_reserved_late
        << ", deferral cycles " << smem_wb_reserve_deferral_cycles << ")\n";
    out << "SMEM store-drain stall:    " << smem_store_drain_stall_cycles << "\n";
    out << "Barrier SMEM-drain hold:   " << barrier_smem_drain_hold_cycles << "\n";
    out << "Divide opportunistic drains: " << divide_opportunistic_drain_count << "\n";
    out << "Divide reserved-slot drains: " << divide_reserved_drain_count << "\n";
}

void Stats::report_json(std::ostream& out, uint32_t num_warps) const {
    out << "{\n";

    // Global
    out << "  \"total_cycles\": " << total_cycles << ",\n";
    out << "  \"total_instructions_issued\": " << total_instructions_issued << ",\n";
    out << "  \"panic_drain_timeout\": " << (panic_drain_timeout ? "true" : "false") << ",\n";
    if (total_cycles > 0) {
        out << "  \"ipc\": " << std::fixed << std::setprecision(6)
            << static_cast<double>(total_instructions_issued) / static_cast<double>(total_cycles) << ",\n";
    }

    // Pipeline
    out << "  \"fetch_skip_count\": " << fetch_skip_count << ",\n";
    out << "  \"fetch_skip_backpressure\": " << fetch_skip_backpressure << ",\n";
    out << "  \"fetch_skip_all_full\": " << fetch_skip_all_full << ",\n";
    out << "  \"fetch_doomed_words\": " << fetch_doomed_words << ",\n";
    out << "  \"fetch_squashed_words\": " << fetch_squashed_words << ",\n";
    out << "  \"scheduler_idle_cycles\": " << scheduler_idle_cycles << ",\n";
    out << "  \"scheduler_frontend_stall_cycles\": " << scheduler_frontend_stall_cycles << ",\n";
    out << "  \"scheduler_stall_backend_cycles\": " << scheduler_stall_backend_cycles << ",\n";
    out << "  \"operand_collector_busy_cycles\": " << operand_collector_busy_cycles << ",\n";
    out << "  \"branch_predictions\": " << branch_predictions << ",\n";
    out << "  \"branch_mispredictions\": " << branch_mispredictions << ",\n";
    out << "  \"branch_flushes\": " << branch_flushes << ",\n";
    out << "  \"setrpc_issued\": " << setrpc_issued << ",\n";
    out << "  \"divergent_branches\": " << divergent_branches << ",\n";
    out << "  \"join_switches\": " << join_switches << ",\n";
    out << "  \"join_merges\": " << join_merges << ",\n";
    out << "  \"join_nops\": " << join_nops << ",\n";
    out << "  \"divergence_stack_peak\": " << divergence_stack_peak << ",\n";
    {
        auto emit_unit_array = [&](const char* name,
                                   const std::array<uint64_t, NUM_REAL_EXEC_UNITS>& arr) {
            out << "  \"" << name << "\": [";
            for (size_t u = 0; u < arr.size(); ++u) {
                if (u > 0) out << ", ";
                out << arr[u];
            }
            out << "],\n";
        };
        emit_unit_array("scheduler_unit_busy_stall_cycles",
                        scheduler_unit_busy_stall_cycles);
        emit_unit_array("scheduler_writeback_contention_stall_cycles",
                        scheduler_writeback_contention_stall_cycles);
        out << "  \"scheduler_ldst_fifo_full_stall_cycles\": "
            << scheduler_ldst_fifo_full_stall_cycles << ",\n";
        out << "  \"scheduler_lsu_outstanding_stall_cycles\": "
            << scheduler_lsu_outstanding_stall_cycles << ",\n";
        out << "  \"tensor_fifo_full_stall_cycles\": "
            << tensor_fifo_full_stall_cycles << ",\n";
        out << "  \"twait_stall_cycles\": " << twait_stall_cycles << ",\n";
        out << "  \"copy_fifo_full_stall_cycles\": "
            << copy_fifo_full_stall_cycles << ",\n";
        out << "  \"cpwait_stall_cycles\": " << cpwait_stall_cycles << ",\n";
    }
    out << "  \"barrier_arrivals\": " << barrier_arrivals << ",\n";
    out << "  \"barrier_releases\": " << barrier_releases << ",\n";
    out << "  \"gbarrier_arrivals\": " << gbarrier_arrivals << ",\n";
    out << "  \"gbarrier_releases\": " << gbarrier_releases << ",\n";
    out << "  \"gbarrier_parked_cycles\": " << gbarrier_parked_cycles << ",\n";
    out << "  \"gbarrier_ready_wait_cycles\": " << gbarrier_ready_wait_cycles << ",\n";

    // Execution units
    auto emit_unit = [&](const char* prefix, const UnitStats& s) {
        out << "  \"" << prefix << "_busy_cycles\": " << s.busy_cycles << ",\n";
        out << "  \"" << prefix << "_instructions\": " << s.instructions << ",\n";
    };
    emit_unit("alu", alu_stats);
    emit_unit("mul", mul_stats);
    emit_unit("div", div_stats);
    emit_unit("ldst", ldst_stats);
    out << "  \"sfu_busy_cycles\": " << sfu_stats.busy_cycles << ",\n";
    out << "  \"sfu_instructions\": " << sfu_stats.instructions << ",\n";
    out << "  \"sfu_func_instructions\": [";
    for (uint32_t f = 0; f < sfu_stats.func_instructions.size(); ++f) {
        if (f > 0) out << ", ";
        out << sfu_stats.func_instructions[f];
    }
    out << "],\n";

    // Memory system
    out << "  \"cache_hits\": " << cache_hits << ",\n";
    out << "  \"cache_misses\": " << cache_misses << ",\n";
    out << "  \"load_hits\": " << load_hits << ",\n";
    out << "  \"load_misses\": " << load_misses << ",\n";
    out << "  \"store_hits\": " << store_hits << ",\n";
    out << "  \"store_misses\": " << store_misses << ",\n";
    out << "  \"mshr_stall_cycles\": " << mshr_stall_cycles << ",\n";
    out << "  \"write_buffer_stall_cycles\": " << write_buffer_stall_cycles << ",\n";
    out << "  \"total_line_requests\": " << total_line_requests << ",\n";
    out << "  \"unique_lines_histogram\": [";
    for (uint32_t n = 0; n < WARP_SIZE; ++n) {
        if (n > 0) out << ", ";
        out << unique_lines_histogram[n];
    }
    out << "],\n";
    out << "  \"external_memory_reads\": " << external_memory_reads << ",\n";
    out << "  \"external_memory_writes\": " << external_memory_writes << ",\n";
    out << "  \"external_read_latency_total\": " << external_read_latency_total << ",\n";
    out << "  \"external_read_latency_count\": " << external_read_latency_count << ",\n";
    auto emit_pc_array = [&](const char* name, const std::array<uint64_t, 32>& a) {
        out << "  \"" << name << "\": [";
        for (uint32_t pc = 0; pc < 32; ++pc) {
            if (pc > 0) out << ", ";
            out << a[pc];
        }
        out << "],\n";
    };
    emit_pc_array("hbm_pc_reads", hbm_pc_reads);
    emit_pc_array("hbm_pc_writes", hbm_pc_writes);
    emit_pc_array("hbm_pc_beats", hbm_pc_beats);
    out << "  \"hbm_nonlocal_accesses\": " << hbm_nonlocal_accesses << ",\n";
    out << "  \"hbm_bridge_stall_cycles\": " << hbm_bridge_stall_cycles << ",\n";
    out << "  \"hbm_bridge_raw_hold_cycles\": " << hbm_bridge_raw_hold_cycles << ",\n";
    out << "  \"hbm_lateral_stall_ticks\": " << hbm_lateral_stall_ticks << ",\n";
    out << "  \"total_load_latency\": " << total_load_latency << ",\n";
    out << "  \"total_loads_completed\": " << total_loads_completed << ",\n";
    out << "  \"gather_buffer_stall_cycles\": " << gather_buffer_stall_cycles << ",\n";
    out << "  \"gather_buffer_port_conflict_cycles\": " << gather_buffer_port_conflict_cycles << ",\n";
    out << "  \"ideal_ldst_ops\": " << ideal_ldst_ops << ",\n";
    out << "  \"ideal_ldst_latency_total\": " << ideal_ldst_latency_total << ",\n";
    out << "  \"loads_dropped_x0\": " << loads_dropped_x0 << ",\n";
    out << "  \"mshr_merged_loads\": " << mshr_merged_loads << ",\n";
    out << "  \"mshr_merged_stores\": " << mshr_merged_stores << ",\n";
    out << "  \"line_pin_stall_cycles\": " << line_pin_stall_cycles << ",\n";
    out << "  \"secondary_drain_cycles\": " << secondary_drain_cycles << ",\n";
    out << "  \"fill_conflict_retry_cycles\": " << fill_conflict_retry_cycles << ",\n";
    out << "  \"write_buffer_port_conflict_cycles\": " << write_buffer_port_conflict_cycles << ",\n";
    out << "  \"write_around_store_misses\": " << write_around_store_misses << ",\n";
    out << "  \"resident_chained_accesses\": " << resident_chained_accesses << ",\n";
    out << "  \"record_read_hold_cycles\": " << record_read_hold_cycles << ",\n";
    out << "  \"chain_close_retry_cycles\": " << chain_close_retry_cycles << ",\n";
    out << "  \"read_screen_hold_cycles\": " << read_screen_hold_cycles << ",\n";
    out << "  \"external_read_order_hold_cycles\": " << external_read_order_hold_cycles << ",\n";
    out << "  \"line_port_busy_cycles\": " << line_port_busy_cycles << ",\n";
    out << "  \"line_port_wait_fill_cycles\": " << line_port_wait_fill_cycles << ",\n";
    out << "  \"line_port_wait_drain_cycles\": " << line_port_wait_drain_cycles << ",\n";
    out << "  \"line_port_wait_cmd_cycles\": " << line_port_wait_cmd_cycles << ",\n";
    out << "  \"l1_bank_beats_quarter\": " << l1_bank_beats_quarter << ",\n";
    out << "  \"l1_bank_beats_interleaved\": " << l1_bank_beats_interleaved << ",\n";
    out << "  \"l1_bank_beats_histogram_quarter\": [";
    for (uint32_t n = 0; n < l1_bank_beats_histogram_quarter.size(); ++n) {
        if (n > 0) out << ", ";
        out << l1_bank_beats_histogram_quarter[n];
    }
    out << "],\n";
    out << "  \"l1_bank_beats_histogram_interleaved\": [";
    for (uint32_t n = 0; n < l1_bank_beats_histogram_interleaved.size(); ++n) {
        if (n > 0) out << ", ";
        out << l1_bank_beats_histogram_interleaved[n];
    }
    out << "],\n";
    out << "  \"l1_fixed_phase_beats_quarter\": " << l1_fixed_phase_beats_quarter << ",\n";
    out << "  \"l1_fixed_phase_beats_interleaved\": " << l1_fixed_phase_beats_interleaved << ",\n";
    out << "  \"l1_fixed_phase_histogram_quarter\": [";
    for (uint32_t n = 0; n < l1_fixed_phase_histogram_quarter.size(); ++n) {
        if (n > 0) out << ", ";
        out << l1_fixed_phase_histogram_quarter[n];
    }
    out << "],\n";
    out << "  \"l1_fixed_phase_histogram_interleaved\": [";
    for (uint32_t n = 0; n < l1_fixed_phase_histogram_interleaved.size(); ++n) {
        if (n > 0) out << ", ";
        out << l1_fixed_phase_histogram_interleaved[n];
    }
    out << "],\n";

    // Shared memory
    out << "  \"shared_mem_loads\": " << shared_mem_loads << ",\n";
    out << "  \"shared_mem_stores\": " << shared_mem_stores << ",\n";
    out << "  \"shared_mem_stores_during_stream\": "
        << shared_mem_stores_during_stream << ",\n";
    out << "  \"shared_mem_bank_conflicts\": " << shared_mem_bank_conflicts << ",\n";
    out << "  \"shared_mem_conflict_histogram\": [";
    for (uint32_t n = 0; n < WARP_SIZE; ++n) {
        if (n > 0) out << ", ";
        out << shared_mem_conflict_histogram[n];
    }
    out << "],\n";
    {
        auto emit_hist = [&](const char* key, const uint64_t* bins,
                             const char* const* names, size_t count) {
            out << "  \"" << key << "\": {";
            bool first = true;
            for (size_t i = 0; i < count; ++i) {
                if (bins[i] == 0) continue;
                if (!first) out << ", ";
                first = false;
                out << "\"" << names[i] << "\": " << bins[i];
            }
            out << "},\n";
        };
        emit_hist("issued_by_type", issued_by_type.data(),
                  kInstructionTypeNames, kNumInstructionTypes);
        emit_hist("issued_alu_r_ops", issued_alu_r_ops.data(), kAluOpNames,
                  kNumAluOps);
        emit_hist("issued_alu_i_ops", issued_alu_i_ops.data(), kAluOpNames,
                  kNumAluOps);
        emit_hist("issued_mem_ops", issued_mem_ops.data(), kMemOpNames,
                  kNumMemOps);
        emit_hist("issued_muldiv_ops", issued_muldiv_ops.data(),
                  kMulDivOpNames, kNumMulDivOps);
    }
    out << "  \"shared_mem_pattern_loads\": [";
    for (size_t n = 0; n < kNumSmemPatterns; ++n) {
        if (n > 0) out << ", ";
        out << shared_mem_pattern_loads[n];
    }
    out << "],\n";
    out << "  \"shared_mem_pattern_stores\": [";
    for (size_t n = 0; n < kNumSmemPatterns; ++n) {
        if (n > 0) out << ", ";
        out << shared_mem_pattern_stores[n];
    }
    out << "],\n";
    out << "  \"shared_mem_fixed_fast_accesses\": "
        << shared_mem_fixed_fast_accesses << ",\n";
    out << "  \"shared_mem_fixed_slow_accesses\": "
        << shared_mem_fixed_slow_accesses << ",\n";
    out << "  \"shared_mem_fixed_slow_cycles\": "
        << shared_mem_fixed_slow_cycles << ",\n";

    // Tensor core
    out << "  \"tensor_mma_count\": " << tensor_mma_count << ",\n";
    out << "  \"tensor_tile_cycles\": " << tensor_tile_cycles << ",\n";
    out << "  \"tensor_stream_smem_blocked_cycles\": "
        << tensor_stream_smem_blocked_cycles << ",\n";
    out << "  \"tensor_fifo_occupancy_histogram\": [";
    for (uint32_t n = 0; n < tensor_fifo_occupancy_histogram.size(); ++n) {
        if (n > 0) out << ", ";
        out << tensor_fifo_occupancy_histogram[n];
    }
    out << "],\n";
    out << "  \"tensor_stage_fills\": " << tensor_stage_fills << ",\n";
    out << "  \"tensor_stage_fetch_cycles\": " << tensor_stage_fetch_cycles << ",\n";
    out << "  \"tensor_stage_start_stall_cycles\": "
        << tensor_stage_start_stall_cycles << ",\n";
    out << "  \"tensor_stream_align_violations\": "
        << tensor_stream_align_violations << ",\n";
    out << "  \"tensor_stream_interstream_violations\": "
        << tensor_stream_interstream_violations << ",\n";
    out << "  \"tensor_stream_intrastream_violations\": "
        << tensor_stream_intrastream_violations << ",\n";
    out << "  \"tensor_stream_contract_violations\": "
        << tensor_stream_contract_violations << ",\n";
    out << "  \"tensor_stream_bank_conflict_cycles\": "
        << tensor_stream_bank_conflict_cycles << ",\n";
    out << "  \"tensor_stream_conflict_histogram\": [";
    for (uint32_t n = 0; n < WARP_SIZE; ++n) {
        if (n > 0) out << ", ";
        out << tensor_stream_conflict_histogram[n];
    }
    out << "],\n";
    out << "  \"tmemrd_issued_nonzero_count\": "
        << tmemrd_issued_nonzero_count << ",\n";
    out << "  \"tmemrd_hazard_violations\": "
        << tmemrd_hazard_violations << ",\n";
    out << "  \"tmemrd_parity_gate_cycles\": "
        << tmemrd_parity_gate_cycles << ",\n";
    out << "  \"tensor_outstanding_peak\": "
        << tensor_outstanding_peak << ",\n";

    // Copy engine
    out << "  \"copy_descriptors_completed\": "
        << copy_descriptors_completed << ",\n";
    out << "  \"copy_rows_written\": " << copy_rows_written << ",\n";
    out << "  \"copy_line_reads\": " << copy_line_reads << ",\n";
    out << "  \"copy_engine_busy_cycles\": " << copy_engine_busy_cycles << ",\n";
    out << "  \"copy_mem_wait_cycles\": " << copy_mem_wait_cycles << ",\n";
    out << "  \"copy_write_port_blocked_shst_cycles\": "
        << copy_write_port_blocked_shst_cycles << ",\n";

    // Writeback
    out << "  \"fixed_writeback_preempted_cycles\": "
        << fixed_writeback_preempted_cycles << ",\n";
    out << "  \"writeback_frozen_cycles\": " << writeback_frozen_cycles
        << ",\n";
    out << "  \"smem_writeback_preempt_cycles\": "
        << smem_writeback_preempt_cycles << ",\n";
    out << "  \"smem_wb_reserved\": " << smem_wb_reserved << ",\n";
    out << "  \"smem_wb_reserved_hits\": " << smem_wb_reserved_hits << ",\n";
    out << "  \"smem_wb_reserved_early\": " << smem_wb_reserved_early << ",\n";
    out << "  \"smem_wb_reserved_late\": " << smem_wb_reserved_late << ",\n";
    out << "  \"smem_wb_reserve_deferral_cycles\": "
        << smem_wb_reserve_deferral_cycles << ",\n";
    out << "  \"smem_store_drain_stall_cycles\": "
        << smem_store_drain_stall_cycles << ",\n";
    out << "  \"barrier_smem_drain_hold_cycles\": "
        << barrier_smem_drain_hold_cycles << ",\n";
    out << "  \"divide_opportunistic_drain_count\": "
        << divide_opportunistic_drain_count << ",\n";
    out << "  \"divide_reserved_drain_count\": "
        << divide_reserved_drain_count << ",\n";

    // Per-warp arrays
    auto emit_warp_array = [&](const char* name,
                               const std::array<uint64_t, MAX_WARPS>& arr) {
        out << "  \"" << name << "\": [";
        for (uint32_t w = 0; w < num_warps; ++w) {
            if (w > 0) out << ", ";
            out << arr[w];
        }
        out << "],\n";
    };
    emit_warp_array("warp_instructions", warp_instructions);
    emit_warp_array("warp_cycles_active", warp_cycles_active);
    emit_warp_array("warp_stall_scoreboard", warp_stall_scoreboard);
    emit_warp_array("warp_stall_buffer_empty", warp_stall_buffer_empty);
    emit_warp_array("warp_stall_branch_shadow", warp_stall_branch_shadow);
    emit_warp_array("warp_stall_unit_busy", warp_stall_unit_busy);

    emit_warp_array("warp_stall_barrier", warp_stall_barrier);

    // Last field — no trailing comma
    out << "  \"warp_stall_gbarrier\": [";
    for (uint32_t w = 0; w < num_warps; ++w) {
        if (w > 0) out << ", ";
        out << warp_stall_gbarrier[w];
    }
    out << "]\n";

    out << "}\n";
}

} // namespace gpu_sim
