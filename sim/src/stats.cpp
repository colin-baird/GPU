#include "gpu_sim/stats.h"
#include <initializer_list>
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

// A scalar counter with its text label or JSON key.
struct Field {
    const char* name;
    uint64_t Stats::*member;
    const char* suffix = "";
};

#define STATS_FIELD(m) Field{#m, &Stats::m}

struct WarpCounter {
    const char* json_key;
    const char* text_label;
    std::array<uint64_t, MAX_WARPS> Stats::*member;
};

const WarpCounter kWarpCounters[] = {
    {"warp_instructions", "issued", &Stats::warp_instructions},
    {"warp_cycles_active", "active_cycles", &Stats::warp_cycles_active},
    {"warp_stall_scoreboard", "stall_scoreboard", &Stats::warp_stall_scoreboard},
    {"warp_stall_buffer_empty", "stall_buffer_empty", &Stats::warp_stall_buffer_empty},
    {"warp_stall_branch_shadow", "stall_branch_shadow", &Stats::warp_stall_branch_shadow},
    {"warp_stall_unit_busy", "stall_unit_busy", &Stats::warp_stall_unit_busy},
    {"warp_stall_barrier", "stall_barrier", &Stats::warp_stall_barrier},
    {"warp_stall_gbarrier", "stall_gbarrier", &Stats::warp_stall_gbarrier},
};

void print_fields(std::ostream& out, const Stats& s, std::initializer_list<Field> fields) {
    for (const Field& f : fields) out << f.name << s.*f.member << f.suffix << "\n";
}

template <size_t N>
uint64_t total(const std::array<uint64_t, N>& bins) {
    uint64_t sum = 0;
    for (uint64_t c : bins) sum += c;
    return sum;
}

template <size_t N>
void print_bins(std::ostream& out, const std::array<uint64_t, N>& bins, const char* prefix,
                uint32_t base, const char* infix) {
    for (uint32_t n = 0; n < N; ++n) {
        if (bins[n] == 0) continue;
        out << prefix << std::setw(2) << (n + base) << infix << bins[n] << "\n";
    }
}

// Writes one flat JSON object, a member per line.
class JsonObject {
public:
    explicit JsonObject(std::ostream& out) : out_(out) { out_ << "{\n"; }

    std::ostream& key(const char* name, const char* suffix = "") {
        out_ << (first_ ? "" : ",\n") << "  \"" << name << suffix << "\": ";
        first_ = false;
        return out_;
    }

    void scalars(const Stats& s, std::initializer_list<Field> fields) {
        for (const Field& f : fields) key(f.name) << s.*f.member;
    }

    void array(const char* name, const uint64_t* values, size_t count) {
        key(name) << "[";
        for (size_t i = 0; i < count; ++i) out_ << (i > 0 ? ", " : "") << values[i];
        out_ << "]";
    }

    template <size_t N>
    void array(const char* name, const std::array<uint64_t, N>& values) {
        array(name, values.data(), N);
    }

    void mix(const char* name, const uint64_t* bins, const char* const* names, size_t count) {
        key(name) << "{";
        bool first = true;
        for (size_t i = 0; i < count; ++i) {
            if (bins[i] == 0) continue;
            out_ << (first ? "" : ", ") << "\"" << names[i] << "\": " << bins[i];
            first = false;
        }
        out_ << "}";
    }

    void close() { out_ << "\n}\n"; }

private:
    std::ostream& out_;
    bool first_ = true;
};

} // namespace

void Stats::report(std::ostream& out, uint32_t num_warps) const {
    out << "=== GPU Simulator Statistics ===\n\n";

    out << "--- Global ---\n";
    print_fields(out, *this, {
        {"Total cycles:              ", &Stats::total_cycles},
        {"Total instructions issued: ", &Stats::total_instructions_issued},
    });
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
        out << "Warp " << w << ":";
        for (const WarpCounter& c : kWarpCounters) {
            out << " " << c.text_label << "=" << (this->*c.member)[w];
        }
        out << "\n";
    }
    out << "\n";

    out << "--- Pipeline ---\n";
    print_fields(out, *this, {
        {"Fetch skips:               ", &Stats::fetch_skip_count},
        {"  Backpressure:            ", &Stats::fetch_skip_backpressure},
        {"  All buffers full:        ", &Stats::fetch_skip_all_full},
        {"Fetch doomed words:        ", &Stats::fetch_doomed_words},
        {"Fetch squashed words:      ", &Stats::fetch_squashed_words},
        {"Scheduler idle cycles:     ", &Stats::scheduler_idle_cycles},
        {"  Frontend stall:          ", &Stats::scheduler_frontend_stall_cycles},
        {"  Backend stall:           ", &Stats::scheduler_stall_backend_cycles},
    });
    out << "  Unit-busy stall:         " << total(scheduler_unit_busy_stall_cycles) << "\n";
    out << "  Writeback-contention:    "
        << total(scheduler_writeback_contention_stall_cycles) << "\n";
    print_fields(out, *this, {
        {"  LDST FIFO-full stall:    ", &Stats::scheduler_ldst_fifo_full_stall_cycles},
        {"  LSU-outstanding stall:   ", &Stats::scheduler_lsu_outstanding_stall_cycles},
        {"  Tensor FIFO-full stall:  ", &Stats::tensor_fifo_full_stall_cycles},
        {"  TWAIT stall:             ", &Stats::twait_stall_cycles},
        {"  Copy FIFO-full stall:    ", &Stats::copy_fifo_full_stall_cycles},
        {"  CPWAIT stall:            ", &Stats::cpwait_stall_cycles},
        {"Barrier arrivals:          ", &Stats::barrier_arrivals},
        {"Barrier releases:          ", &Stats::barrier_releases},
        {"Grid-barrier arrivals:     ", &Stats::gbarrier_arrivals},
        {"Grid-barrier releases:     ", &Stats::gbarrier_releases},
        {"Grid-barrier parked cycles: ", &Stats::gbarrier_parked_cycles},
        {"Grid-barrier ready wait:   ", &Stats::gbarrier_ready_wait_cycles},
        {"Operand collector busy:    ", &Stats::operand_collector_busy_cycles},
        {"Branch predictions:        ", &Stats::branch_predictions},
        {"Branch mispredictions:     ", &Stats::branch_mispredictions},
        {"Branch flushes:            ", &Stats::branch_flushes},
    });
    out << "\n";

    out << "--- Warp Divergence ---\n";
    print_fields(out, *this, {
        {"SETRPC issued:              ", &Stats::setrpc_issued},
        {"Divergent branches:         ", &Stats::divergent_branches},
        {"JOIN switches:               ", &Stats::join_switches},
        {"JOIN merges:                 ", &Stats::join_merges},
        {"JOIN no-ops:                 ", &Stats::join_nops},
        {"Reconvergence stack peak:    ", &Stats::divergence_stack_peak},
    });
    out << "\n";

    out << "--- Execution Units ---\n";
    auto print_unit = [&](const char* name, uint64_t busy, uint64_t instructions) {
        out << name << ": busy=" << busy << " instructions=" << instructions;
        if (total_cycles > 0) {
            out << " utilization=" << std::fixed << std::setprecision(1)
                << (100.0 * busy / total_cycles) << "%";
        }
        out << "\n";
    };
    print_unit("ALU    ", alu_stats.busy_cycles, alu_stats.instructions);
    print_unit("MUL    ", mul_stats.busy_cycles, mul_stats.instructions);
    print_unit("DIV    ", div_stats.busy_cycles, div_stats.instructions);
    print_unit("LD/ST  ", ldst_stats.busy_cycles, ldst_stats.instructions);
    print_unit("SFU    ", sfu_stats.busy_cycles, sfu_stats.instructions);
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
    print_fields(out, *this, {
        {"Cache hits:                ", &Stats::cache_hits},
        {"Cache misses:              ", &Stats::cache_misses},
    });
    const uint64_t total_accesses = cache_hits + cache_misses;
    if (total_accesses > 0) {
        out << "Hit rate:                  " << std::fixed << std::setprecision(1)
            << (100.0 * cache_hits / total_accesses) << "%\n";
    }
    out << "Load hits/misses:          " << load_hits << "/" << load_misses << "\n";
    out << "Store hits/misses:         " << store_hits << "/" << store_misses << "\n";
    print_fields(out, *this, {
        {"MSHR stall cycles:         ", &Stats::mshr_stall_cycles},
        {"Write buffer stall cycles: ", &Stats::write_buffer_stall_cycles},
        {"Total line requests:       ", &Stats::total_line_requests},
    });
    out << "Unique lines/access:       " << total(unique_lines_histogram) << " accesses\n";
    print_bins(out, unique_lines_histogram, "  ", 1, " line(s):              ");
    print_fields(out, *this, {
        {"External memory reads:     ", &Stats::external_memory_reads},
        {"External memory writes:    ", &Stats::external_memory_writes},
    });
    if (external_read_latency_count > 0) {
        out << "Avg external read latency: " << std::fixed << std::setprecision(1)
            << static_cast<double>(external_read_latency_total) /
                   static_cast<double>(external_read_latency_count)
            << " cycles (" << external_read_latency_count << " samples)\n";
    }
    print_fields(out, *this, {
        {"Gather buffer stall:       ", &Stats::gather_buffer_stall_cycles},
        {"Gather buffer port conf.:  ", &Stats::gather_buffer_port_conflict_cycles},
    });
    if (ideal_ldst_ops > 0) {
        out << "Ideal LSU achieved lat.:   "
            << static_cast<double>(ideal_ldst_latency_total) /
                   static_cast<double>(ideal_ldst_ops)
            << " cycles (" << ideal_ldst_ops << " ops)\n";
    }
    print_fields(out, *this, {
        {"Loads dropped (x0 dest):   ", &Stats::loads_dropped_x0},
        {"MSHR merged loads:         ", &Stats::mshr_merged_loads},
        {"MSHR merged stores:        ", &Stats::mshr_merged_stores},
        {"Line pin stall cycles:     ", &Stats::line_pin_stall_cycles},
        {"Secondary drain cycles:    ", &Stats::secondary_drain_cycles},
        {"Fill conflict retry cycles:", &Stats::fill_conflict_retry_cycles},
        {"Write buffer port conflict cycles:", &Stats::write_buffer_port_conflict_cycles},
        {"Write-around store misses: ", &Stats::write_around_store_misses},
        {"Resident chained accesses: ", &Stats::resident_chained_accesses},
        {"Record read hold cycles:   ", &Stats::record_read_hold_cycles},
        {"Chain close retry cycles:  ", &Stats::chain_close_retry_cycles},
        {"Read screen hold cycles:   ", &Stats::read_screen_hold_cycles},
        {"Port order hold cycles:    ", &Stats::external_read_order_hold_cycles},
    });
    if (total(hbm_pc_reads) + total(hbm_pc_writes) > 0) {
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
    print_fields(out, *this, {
        {"Line port busy cycles:     ", &Stats::line_port_busy_cycles},
        {"Line port wait (fill):     ", &Stats::line_port_wait_fill_cycles},
        {"Line port wait (drain):    ", &Stats::line_port_wait_drain_cycles},
        {"Line port wait (cmd):      ", &Stats::line_port_wait_cmd_cycles},
        {"L1 bank beats (quarter):   ", &Stats::l1_bank_beats_quarter},
        {"L1 bank beats (interleave):", &Stats::l1_bank_beats_interleaved},
    });
    auto print_beat_hist = [&out](const char* label, const auto& bins, uint32_t base) {
        if (total(bins) == 0) return;
        out << label << "\n";
        print_bins(out, bins, "  ", base, " beat(s):              ");
    };
    print_beat_hist("Bank beats/request (quarter):", l1_bank_beats_histogram_quarter, 1);
    print_beat_hist("Bank beats/request (interleaved):", l1_bank_beats_histogram_interleaved, 1);
    print_fields(out, *this, {
        {"L1 phased beats (quarter): ", &Stats::l1_fixed_phase_beats_quarter},
        {"L1 phased beats (intrlvd): ", &Stats::l1_fixed_phase_beats_interleaved},
    });
    print_beat_hist("Phased beats/request (quarter):", l1_fixed_phase_histogram_quarter, 4);
    print_beat_hist("Phased beats/request (interleaved):", l1_fixed_phase_histogram_interleaved, 4);
    if (total_loads_completed > 0) {
        out << "Avg load latency:          " << std::fixed << std::setprecision(1)
            << static_cast<double>(total_load_latency) / static_cast<double>(total_loads_completed)
            << " cycles\n";
    }
    out << "\n";

    out << "--- Shared Memory ---\n";
    print_fields(out, *this, {
        {"Shared mem loads:          ", &Stats::shared_mem_loads},
        {"Shared mem stores:         ", &Stats::shared_mem_stores},
        {"Stores during stream:      ", &Stats::shared_mem_stores_during_stream},
        {"Bank conflict extra cycles:", &Stats::shared_mem_bank_conflicts},
        {"Fixed-map fast accesses:   ", &Stats::shared_mem_fixed_fast_accesses},
        {"Fixed-map slow accesses:   ", &Stats::shared_mem_fixed_slow_accesses},
        {"Fixed-map slow cycles:     ", &Stats::shared_mem_fixed_slow_cycles},
    });
    out << "Bank-conflict degree hist: " << total(shared_mem_conflict_histogram)
        << " accesses\n";
    print_bins(out, shared_mem_conflict_histogram, "  degree ", 1, ":             ");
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
    print_fields(out, *this, {
        {"TMMA completions:          ", &Stats::tensor_mma_count},
        {"Tile-active cycles:        ", &Stats::tensor_tile_cycles},
        {"Streamer SMEM-blocked cyc.:", &Stats::tensor_stream_smem_blocked_cycles},
    });
    out << "FIFO occupancy histogram:  " << total(tensor_fifo_occupancy_histogram)
        << " cycles\n";
    print_bins(out, tensor_fifo_occupancy_histogram, "  occupancy ", 0, ":           ");
    out << "Stage fills:               " << tensor_stage_fills
        << " (fetch cyc. " << tensor_stage_fetch_cycles << ")\n";
    print_fields(out, *this, {
        {"Stage start-stall cycles:  ", &Stats::tensor_stage_start_stall_cycles},
    });
    out << "Stream contract violations:" << tensor_stream_contract_violations
        << " (align " << tensor_stream_align_violations
        << ", inter-stream " << tensor_stream_interstream_violations
        << ", intra-stream " << tensor_stream_intrastream_violations << ")\n";
    print_fields(out, *this, {
        {"Stream bank-conflict cyc.: ", &Stats::tensor_stream_bank_conflict_cycles,
         " (modelled, never charged)"},
    });
    out << "Stream degree histogram:   " << total(tensor_stream_conflict_histogram)
        << " ops\n";
    print_bins(out, tensor_stream_conflict_histogram, "  degree ", 1, ":             ");
    print_fields(out, *this, {
        {"TMEMRD at nonzero count:   ", &Stats::tmemrd_issued_nonzero_count},
    });
    out << "TMEMRD hazard violations:  " << tmemrd_hazard_violations
        << (tmemrd_hazard_violations != 0 ? "  *** SOFTWARE CONTRACT VIOLATION ***" : "")
        << "\n";
    print_fields(out, *this, {
        {"TMEMRD parity gate cycles: ", &Stats::tmemrd_parity_gate_cycles,
         " (issue deferred; TMEM row-parity read port)"},
        {"Outstanding-tensor peak:   ", &Stats::tensor_outstanding_peak,
         " (per-warp max; uint8 counter, gated at tensor_fifo_depth)"},
    });
    out << "\n";

    out << "--- Copy Engine ---\n";
    print_fields(out, *this, {
        {"Descriptors completed:     ", &Stats::copy_descriptors_completed},
        {"Rows written:              ", &Stats::copy_rows_written},
        {"Line reads:                ", &Stats::copy_line_reads},
        {"Engine busy cycles:        ", &Stats::copy_engine_busy_cycles},
        {"Memory-wait cycles:        ", &Stats::copy_mem_wait_cycles},
        {"FIFO-full stall cycles:    ", &Stats::copy_fifo_full_stall_cycles},
        {"CPWAIT stall cycles:       ", &Stats::cpwait_stall_cycles},
        {"SHST write-port blocked:   ", &Stats::copy_write_port_blocked_shst_cycles},
    });
    out << "\n";

    out << "--- Writeback ---\n";
    print_fields(out, *this, {
        {"Fixed WB preempted cycles: ", &Stats::fixed_writeback_preempted_cycles},
        {"WB frozen cycles:          ", &Stats::writeback_frozen_cycles},
        {"SMEM WB preempt cycles:    ", &Stats::smem_writeback_preempt_cycles},
    });
    out << "SHLD reserved WB: " << smem_wb_reserved << " (hits "
        << smem_wb_reserved_hits << ", early " << smem_wb_reserved_early
        << ", late " << smem_wb_reserved_late
        << ", deferral cycles " << smem_wb_reserve_deferral_cycles << ")\n";
    print_fields(out, *this, {
        {"SMEM store-drain stall:    ", &Stats::smem_store_drain_stall_cycles},
        {"Barrier SMEM-drain hold:   ", &Stats::barrier_smem_drain_hold_cycles},
        {"Divide opportunistic drains: ", &Stats::divide_opportunistic_drain_count},
        {"Divide reserved-slot drains: ", &Stats::divide_reserved_drain_count},
    });
}

void Stats::report_json(std::ostream& out, uint32_t num_warps) const {
    JsonObject j(out);
    j.scalars(*this, {STATS_FIELD(total_cycles), STATS_FIELD(total_instructions_issued)});
    j.key("panic_drain_timeout") << (panic_drain_timeout ? "true" : "false");
    if (total_cycles > 0) {
        j.key("ipc") << std::fixed << std::setprecision(6)
                     << static_cast<double>(total_instructions_issued) /
                            static_cast<double>(total_cycles);
    }
    j.scalars(*this, {
        STATS_FIELD(fetch_skip_count),
        STATS_FIELD(fetch_skip_backpressure),
        STATS_FIELD(fetch_skip_all_full),
        STATS_FIELD(fetch_doomed_words),
        STATS_FIELD(fetch_squashed_words),
        STATS_FIELD(scheduler_idle_cycles),
        STATS_FIELD(scheduler_frontend_stall_cycles),
        STATS_FIELD(scheduler_stall_backend_cycles),
        STATS_FIELD(operand_collector_busy_cycles),
        STATS_FIELD(branch_predictions),
        STATS_FIELD(branch_mispredictions),
        STATS_FIELD(branch_flushes),
        STATS_FIELD(setrpc_issued),
        STATS_FIELD(divergent_branches),
        STATS_FIELD(join_switches),
        STATS_FIELD(join_merges),
        STATS_FIELD(join_nops),
        STATS_FIELD(divergence_stack_peak),
    });
    j.array("scheduler_unit_busy_stall_cycles", scheduler_unit_busy_stall_cycles);
    j.array("scheduler_writeback_contention_stall_cycles",
            scheduler_writeback_contention_stall_cycles);
    j.scalars(*this, {
        STATS_FIELD(scheduler_ldst_fifo_full_stall_cycles),
        STATS_FIELD(scheduler_lsu_outstanding_stall_cycles),
        STATS_FIELD(tensor_fifo_full_stall_cycles),
        STATS_FIELD(twait_stall_cycles),
        STATS_FIELD(copy_fifo_full_stall_cycles),
        STATS_FIELD(cpwait_stall_cycles),
        STATS_FIELD(barrier_arrivals),
        STATS_FIELD(barrier_releases),
        STATS_FIELD(gbarrier_arrivals),
        STATS_FIELD(gbarrier_releases),
        STATS_FIELD(gbarrier_parked_cycles),
        STATS_FIELD(gbarrier_ready_wait_cycles),
    });
    auto unit = [&j](const char* prefix, uint64_t busy, uint64_t instructions) {
        j.key(prefix, "_busy_cycles") << busy;
        j.key(prefix, "_instructions") << instructions;
    };
    unit("alu", alu_stats.busy_cycles, alu_stats.instructions);
    unit("mul", mul_stats.busy_cycles, mul_stats.instructions);
    unit("div", div_stats.busy_cycles, div_stats.instructions);
    unit("ldst", ldst_stats.busy_cycles, ldst_stats.instructions);
    unit("sfu", sfu_stats.busy_cycles, sfu_stats.instructions);
    j.array("sfu_func_instructions", sfu_stats.func_instructions);
    j.scalars(*this, {
        STATS_FIELD(cache_hits),
        STATS_FIELD(cache_misses),
        STATS_FIELD(load_hits),
        STATS_FIELD(load_misses),
        STATS_FIELD(store_hits),
        STATS_FIELD(store_misses),
        STATS_FIELD(mshr_stall_cycles),
        STATS_FIELD(write_buffer_stall_cycles),
        STATS_FIELD(total_line_requests),
    });
    j.array("unique_lines_histogram", unique_lines_histogram);
    j.scalars(*this, {
        STATS_FIELD(external_memory_reads),
        STATS_FIELD(external_memory_writes),
        STATS_FIELD(external_read_latency_total),
        STATS_FIELD(external_read_latency_count),
    });
    j.array("hbm_pc_reads", hbm_pc_reads);
    j.array("hbm_pc_writes", hbm_pc_writes);
    j.array("hbm_pc_beats", hbm_pc_beats);
    j.scalars(*this, {
        STATS_FIELD(hbm_nonlocal_accesses),
        STATS_FIELD(hbm_bridge_stall_cycles),
        STATS_FIELD(hbm_bridge_raw_hold_cycles),
        STATS_FIELD(hbm_lateral_stall_ticks),
        STATS_FIELD(total_load_latency),
        STATS_FIELD(total_loads_completed),
        STATS_FIELD(gather_buffer_stall_cycles),
        STATS_FIELD(gather_buffer_port_conflict_cycles),
        STATS_FIELD(ideal_ldst_ops),
        STATS_FIELD(ideal_ldst_latency_total),
        STATS_FIELD(loads_dropped_x0),
        STATS_FIELD(mshr_merged_loads),
        STATS_FIELD(mshr_merged_stores),
        STATS_FIELD(line_pin_stall_cycles),
        STATS_FIELD(secondary_drain_cycles),
        STATS_FIELD(fill_conflict_retry_cycles),
        STATS_FIELD(write_buffer_port_conflict_cycles),
        STATS_FIELD(write_around_store_misses),
        STATS_FIELD(resident_chained_accesses),
        STATS_FIELD(record_read_hold_cycles),
        STATS_FIELD(chain_close_retry_cycles),
        STATS_FIELD(read_screen_hold_cycles),
        STATS_FIELD(external_read_order_hold_cycles),
        STATS_FIELD(line_port_busy_cycles),
        STATS_FIELD(line_port_wait_fill_cycles),
        STATS_FIELD(line_port_wait_drain_cycles),
        STATS_FIELD(line_port_wait_cmd_cycles),
        STATS_FIELD(l1_bank_beats_quarter),
        STATS_FIELD(l1_bank_beats_interleaved),
    });
    j.array("l1_bank_beats_histogram_quarter", l1_bank_beats_histogram_quarter);
    j.array("l1_bank_beats_histogram_interleaved", l1_bank_beats_histogram_interleaved);
    j.scalars(*this, {
        STATS_FIELD(l1_fixed_phase_beats_quarter),
        STATS_FIELD(l1_fixed_phase_beats_interleaved),
    });
    j.array("l1_fixed_phase_histogram_quarter", l1_fixed_phase_histogram_quarter);
    j.array("l1_fixed_phase_histogram_interleaved", l1_fixed_phase_histogram_interleaved);
    j.scalars(*this, {
        STATS_FIELD(shared_mem_loads),
        STATS_FIELD(shared_mem_stores),
        STATS_FIELD(shared_mem_stores_during_stream),
        STATS_FIELD(shared_mem_bank_conflicts),
    });
    j.array("shared_mem_conflict_histogram", shared_mem_conflict_histogram);
    j.mix("issued_by_type", issued_by_type.data(), kInstructionTypeNames, kNumInstructionTypes);
    j.mix("issued_alu_r_ops", issued_alu_r_ops.data(), kAluOpNames, kNumAluOps);
    j.mix("issued_alu_i_ops", issued_alu_i_ops.data(), kAluOpNames, kNumAluOps);
    j.mix("issued_mem_ops", issued_mem_ops.data(), kMemOpNames, kNumMemOps);
    j.mix("issued_muldiv_ops", issued_muldiv_ops.data(), kMulDivOpNames, kNumMulDivOps);
    j.array("shared_mem_pattern_loads", shared_mem_pattern_loads);
    j.array("shared_mem_pattern_stores", shared_mem_pattern_stores);
    j.scalars(*this, {
        STATS_FIELD(shared_mem_fixed_fast_accesses),
        STATS_FIELD(shared_mem_fixed_slow_accesses),
        STATS_FIELD(shared_mem_fixed_slow_cycles),
        STATS_FIELD(tensor_mma_count),
        STATS_FIELD(tensor_tile_cycles),
        STATS_FIELD(tensor_stream_smem_blocked_cycles),
    });
    j.array("tensor_fifo_occupancy_histogram", tensor_fifo_occupancy_histogram);
    j.scalars(*this, {
        STATS_FIELD(tensor_stage_fills),
        STATS_FIELD(tensor_stage_fetch_cycles),
        STATS_FIELD(tensor_stage_start_stall_cycles),
        STATS_FIELD(tensor_stream_align_violations),
        STATS_FIELD(tensor_stream_interstream_violations),
        STATS_FIELD(tensor_stream_intrastream_violations),
        STATS_FIELD(tensor_stream_contract_violations),
        STATS_FIELD(tensor_stream_bank_conflict_cycles),
    });
    j.array("tensor_stream_conflict_histogram", tensor_stream_conflict_histogram);
    j.scalars(*this, {
        STATS_FIELD(tmemrd_issued_nonzero_count),
        STATS_FIELD(tmemrd_hazard_violations),
        STATS_FIELD(tmemrd_parity_gate_cycles),
        STATS_FIELD(tensor_outstanding_peak),
        STATS_FIELD(copy_descriptors_completed),
        STATS_FIELD(copy_rows_written),
        STATS_FIELD(copy_line_reads),
        STATS_FIELD(copy_engine_busy_cycles),
        STATS_FIELD(copy_mem_wait_cycles),
        STATS_FIELD(copy_write_port_blocked_shst_cycles),
        STATS_FIELD(fixed_writeback_preempted_cycles),
        STATS_FIELD(writeback_frozen_cycles),
        STATS_FIELD(smem_writeback_preempt_cycles),
        STATS_FIELD(smem_wb_reserved),
        STATS_FIELD(smem_wb_reserved_hits),
        STATS_FIELD(smem_wb_reserved_early),
        STATS_FIELD(smem_wb_reserved_late),
        STATS_FIELD(smem_wb_reserve_deferral_cycles),
        STATS_FIELD(smem_store_drain_stall_cycles),
        STATS_FIELD(barrier_smem_drain_hold_cycles),
        STATS_FIELD(divide_opportunistic_drain_count),
        STATS_FIELD(divide_reserved_drain_count),
    });
    for (const WarpCounter& c : kWarpCounters) {
        j.array(c.json_key, (this->*c.member).data(), num_warps);
    }
    j.close();
}

#undef STATS_FIELD

} // namespace gpu_sim
