#include "gpu_sim/config.h"
#include "gpu_sim/timing/mem_port_link.h"
#include "gpu_sim/timing/hbm_f2.h"
#include <fstream>
#include <sstream>
#include <cstring>
#include <cstdlib>
#include <algorithm>


namespace gpu_sim {

static bool is_power_of_two(uint32_t n) {
    return n > 0 && (n & (n - 1)) == 0;
}

bool smem_fixed_mapping_env_default() {
    // The fixed bank->slot datapath model is the architectural default (spec
    // sec 5.7); set GPU_SIM_SMEM_FIXED_MAPPING=0 to fall back to the legacy
    // bank-parallel conflict-degree charge for A/B comparison. Any other
    // non-empty value (1, true, ...) is the default, enabled.
    const char* value = std::getenv("GPU_SIM_SMEM_FIXED_MAPPING");
    if (value == nullptr || value[0] == '\0') return true;
    return std::strcmp(value, "0") != 0;
}

uint32_t smem_banks_env_default() {
    // Environment seed for SimConfig::shared_mem_banks, read from the field's
    // default initializer so every SimConfig built anywhere in the tree --
    // including the ones the self-contained multi-launch benches construct
    // themselves -- picks the override up with no per-bench wiring. The RTL
    // replay capture fixtures pin GPU_SIM_SHARED_MEM_BANKS=32 to keep their
    // traces aligned with the shipped 32-bank RTL scratchpad until the RTL
    // narrowing lands. Unset or unparsable => the architectural default.
    const char* value = std::getenv("GPU_SIM_SHARED_MEM_BANKS");
    if (value == nullptr || value[0] == '\0') return 16;
    char* end = nullptr;
    const unsigned long parsed = std::strtoul(value, &end, 10);
    if (end == value || *end != '\0' || parsed == 0 || parsed > WARP_SIZE ||
        (parsed & (parsed - 1)) != 0) {
        return 16;
    }
    return static_cast<uint32_t>(parsed);
}

uint32_t write_buffer_depth_env_default() {
    // Environment seed for SimConfig::write_buffer_depth, read from the field's
    // default initializer so every SimConfig built anywhere in the tree --
    // including the ones the self-contained multi-launch benches construct
    // themselves -- picks a swept depth up with no per-bench wiring. Unset or
    // unparsable => the spec sec 5.3.2 default. The upper bound is a sanity
    // rail, not an architectural one: the FIFO is a real structure and a depth
    // past a few tens is already far beyond any plausible fit.
    const char* value = std::getenv("GPU_SIM_WRITE_BUFFER_DEPTH");
    if (value == nullptr || value[0] == '\0') return 4;
    char* end = nullptr;
    const unsigned long parsed = std::strtoul(value, &end, 10);
    if (end == value || *end != '\0' || parsed == 0 || parsed > 256) {
        return 4;
    }
    return static_cast<uint32_t>(parsed);
}

bool l1_banked_line_port_env_default() {
    // The banked quarter-bank lane<->line port is the architectural default
    // (spec sec 5.3.1); set GPU_SIM_L1_BANKED_LINE_PORT to "0" to charge the
    // unconditional whole-line port instead -- the regression anchor and the
    // A/B baseline. Any other non-empty value (1, true, ...) is the default,
    // enabled.
    const char* value = std::getenv("GPU_SIM_L1_BANKED_LINE_PORT");
    if (value == nullptr || value[0] == '\0') return true;
    return std::strcmp(value, "0") != 0;
}

std::string l1_bank_map_env_default() {
    // Environment seed for SimConfig::l1_bank_map. Unset or unrecognized =>
    // "quarter" (contiguous 32-byte quarter banks, the architectural
    // mapping); "interleaved" selects the word-interleaved mapping retained
    // for A/B comparison.
    const char* value = std::getenv("GPU_SIM_L1_BANK_MAP");
    if (value != nullptr && std::strcmp(value, "interleaved") == 0) {
        return "interleaved";
    }
    return "quarter";
}

uint32_t num_ldst_units_env_default() {
    // Environment seed for SimConfig::num_ldst_units, read from the field's
    // default initializer so every SimConfig built anywhere in the tree --
    // including the ones the self-contained multi-launch benches construct
    // themselves -- picks a swept AGEN width up with no per-bench wiring.
    // Unset or unparsable => the spec sec 5.1 default of 8 lanes (4-cycle
    // address-generation cadence).
    const char* value = std::getenv("GPU_SIM_NUM_LDST_UNITS");
    if (value == nullptr || value[0] == '\0') return 8;
    char* end = nullptr;
    const unsigned long parsed = std::strtoul(value, &end, 10);
    if (end == value || *end != '\0' || parsed == 0 || parsed > 32) {
        return 8;
    }
    return static_cast<uint32_t>(parsed);
}

uint32_t ideal_ldst_latency_env_default() {
    // Environment seed for SimConfig::ideal_ldst_latency_cycles. Unset,
    // unparsable, or above the sanity rail => 0, which leaves the real
    // memory system (coalescer + L1 + MSHRs + backend) in place. The rail is
    // a typo guard, not an architectural bound -- the knob models a black box.
    const char* value = std::getenv("GPU_SIM_IDEAL_LDST_LATENCY");
    if (value == nullptr || value[0] == '\0') return 0;
    char* end = nullptr;
    const unsigned long parsed = std::strtoul(value, &end, 10);
    if (end == value || *end != '\0' || parsed > 4096) {
        return 0;
    }
    return static_cast<uint32_t>(parsed);
}

uint32_t ideal_ldst_interval_env_default() {
    // Environment seed for SimConfig::ideal_ldst_interval_cycles. Unset,
    // unparsable, or out of range => 6 cycles between accepted warp memory
    // ops. Only consulted when ideal_ldst_latency_cycles is non-zero.
    const char* value = std::getenv("GPU_SIM_IDEAL_LDST_INTERVAL");
    if (value == nullptr || value[0] == '\0') return 6;
    char* end = nullptr;
    const unsigned long parsed = std::strtoul(value, &end, 10);
    if (end == value || *end != '\0' || parsed == 0 || parsed > 4096) {
        return 6;
    }
    return static_cast<uint32_t>(parsed);
}

uint32_t hbm_dram_threads_env_default() {
    // Environment seed for SimConfig::hbm_dram_threads. Unset, unparsable,
    // or out of range => 4, where the engine's speedup levels off.
    const char* value = std::getenv("GPU_SIM_HBM_DRAM_THREADS");
    if (value == nullptr || value[0] == '\0') return 4;
    char* end = nullptr;
    const unsigned long parsed = std::strtoul(value, &end, 10);
    if (end == value || *end != '\0' || parsed == 0 || parsed > 32) {
        return 4;
    }
    return static_cast<uint32_t>(parsed);
}

std::string l1_bank_packing_env_default() {
    // Environment seed for SimConfig::l1_bank_packing. Unset or
    // unrecognized => "phased" (the architectural fixed-lane-phase walk with
    // per-quarter serialization); "dynamic" selects the arbitrarily elected
    // 8-lane single-quarter beat groups -- a repacking-hardware upper bound
    // retained for A/B comparison.
    const char* value = std::getenv("GPU_SIM_L1_BANK_PACKING");
    if (value != nullptr && std::strcmp(value, "dynamic") == 0) {
        return "dynamic";
    }
    return "phased";
}

// A comma-separated list of unsigned values ("25,32,39,46"), with a JSON
// array's brackets and any whitespace tolerated. An empty list is legal and
// means "derive".
static std::vector<uint32_t> parse_uint_list(const std::string& key,
                                             const std::string& raw) {
    std::vector<uint32_t> out;
    std::string text;
    for (char ch : raw) {
        if (ch == '[' || ch == ']' || ch == ' ' || ch == '\t') continue;
        text.push_back(ch);
    }
    std::stringstream ss(text);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (item.empty()) continue;
        try {
            out.push_back(static_cast<uint32_t>(std::stoul(item)));
        } catch (const std::exception&) {
            throw std::invalid_argument("Invalid numeric list value for \"" + key +
                                        "\": " + raw);
        }
    }
    return out;
}

std::vector<uint32_t> SimConfig::mem_channel_latencies() const {
    if (!mem_channel_latency_cycles.empty()) return mem_channel_latency_cycles;
    std::vector<uint32_t> out(mem_channels_per_sm);
    for (uint32_t c = 0; c < mem_channels_per_sm; ++c) {
        out[c] = external_memory_latency_cycles + mem_channel_latency_offset_cycles +
                 mem_channel_latency_skew_cycles * c;
    }
    return out;
}

void SimConfig::validate() const {
    if (num_warps < 1 || num_warps > MAX_WARPS) {
        throw std::invalid_argument("num_warps must be in [1, " +
                                    std::to_string(MAX_WARPS) + "]");
    }
    if (num_sms < 1 || num_sms > 255) {
        throw std::invalid_argument("num_sms must be in [1, 255]");
    }
    if (sm_id >= num_sms) {
        throw std::invalid_argument("sm_id must be < num_sms");
    }
    if (instruction_mem_size_bytes == 0 || instruction_mem_size_bytes % 4 != 0) {
        throw std::invalid_argument("instruction_mem_size_bytes must be a positive multiple of 4");
    }
    if (instruction_buffer_depth < 1) {
        throw std::invalid_argument("instruction_buffer_depth must be >= 1");
    }
    if (multiply_pipeline_stages < 1) {
        throw std::invalid_argument("multiply_pipeline_stages must be >= 1");
    }
    if (num_multiply_lanes < 1 || num_multiply_lanes > WARP_SIZE ||
        WARP_SIZE % num_multiply_lanes != 0) {
        throw std::invalid_argument(
            "num_multiply_lanes must divide WARP_SIZE and be in [1, 32]");
    }
    if (num_sfu_lanes < 1 || num_sfu_lanes > WARP_SIZE ||
        WARP_SIZE % num_sfu_lanes != 0) {
        throw std::invalid_argument(
            "num_sfu_lanes must divide WARP_SIZE and be in [1, 32]");
    }
    if (divergence_stack_depth < 1) {
        throw std::invalid_argument("divergence_stack_depth must be >= 1");
    }
    if (num_ldst_units < 1 || num_ldst_units > 32) {
        throw std::invalid_argument("num_ldst_units must be in [1, 32]");
    }
    if (addr_gen_fifo_depth < 1) {
        throw std::invalid_argument("addr_gen_fifo_depth must be >= 1");
    }
    if (gather_entries < 1 || gather_entries > 255) {
        throw std::invalid_argument("gather_entries must be in [1, 255]");
    }
    if (ideal_ldst_interval_cycles < 1) {
        throw std::invalid_argument("ideal_ldst_interval_cycles must be >= 1");
    }
    if (!is_power_of_two(l1_cache_size_bytes) || l1_cache_size_bytes < cache_line_size_bytes) {
        throw std::invalid_argument("l1_cache_size_bytes must be a power of 2 >= cache_line_size_bytes");
    }
    if (cache_line_size_bytes != 128) {
        throw std::invalid_argument("cache_line_size_bytes must be 128");
    }
    if (num_mshrs < 1) {
        throw std::invalid_argument("num_mshrs must be >= 1");
    }
    if (write_buffer_depth < 1) {
        throw std::invalid_argument("write_buffer_depth must be >= 1");
    }
    if (line_port_beat_lanes < 1 || line_port_beat_lanes > WARP_SIZE ||
        WARP_SIZE % line_port_beat_lanes != 0) {
        throw std::invalid_argument(
            "line_port_beat_lanes must divide WARP_SIZE and be in [1, 32]");
    }
    if (l1_bank_map != "quarter" && l1_bank_map != "interleaved") {
        throw std::invalid_argument(
            "l1_bank_map must be one of {\"quarter\", \"interleaved\"} (got \"" +
            l1_bank_map + "\")");
    }
    if (l1_bank_packing != "dynamic" && l1_bank_packing != "phased") {
        throw std::invalid_argument(
            "l1_bank_packing must be one of {\"dynamic\", \"phased\"} (got \"" +
            l1_bank_packing + "\")");
    }
    if (l1_banked_line_port && line_port_beat_lanes != 8) {
        // The banked datapath is definitionally an 8-lane single-quarter
        // port (kL1BankPortLanes); pinning the beat width also makes the
        // fixed 4-beat fill equal WARP_SIZE / line_port_beat_lanes, so the
        // fill charge is exactly the per-operation constant. A config that
        // wants another beat width -- the degenerate one-beat anchor above
        // especially -- must set l1_banked_line_port = false.
        throw std::invalid_argument(
            "l1_banked_line_port requires line_port_beat_lanes == 8");
    }
    if (lookup_table_entries < 1) {
        throw std::invalid_argument("lookup_table_entries must be >= 1");
    }
    if (tensor_array_dim != 16) {
        // v1 only supports the fixed 16x16x16 weight-stationary array
        // (square tiles only, spec sec 2.2/sec 10).
        throw std::invalid_argument("tensor_array_dim must be 16 in v1");
    }
    if (tensor_mac_pipeline_depth > 64) {
        // A sanity bound only: the depth is a rigid feed-forward shift on the
        // completion cycle, so an absurd value is a config typo, not a
        // modellable machine.
        throw std::invalid_argument("tensor_mac_pipeline_depth must be <= 64");
    }
    if (tensor_array_input_stage_depth > 64) {
        // Same sanity bound, same reason: the array's beat-bus input stage is
        // a rigid feed-forward shift on the completion cycle (spec sec 4.6.1).
        throw std::invalid_argument(
            "tensor_array_input_stage_depth must be <= 64");
    }
    if (tensor_stage_readout_depth < 1 || tensor_stage_readout_depth > 64) {
        // A read-out of depth 0 would be a combinational buffer read, which no
        // synchronous read port can be; 64 is the same typo bound as above.
        throw std::invalid_argument(
            "tensor_stage_readout_depth must be in [1, 64]");
    }
    if (tmem_rmw_pipeline_depth > 64) {
        // Same sanity bound, same reason: the TMEM accumulate RMW depth is a
        // rigid feed-forward shift on the completion cycle (spec sec 4.6.1),
        // so an absurd value is a config typo, not a modellable machine.
        throw std::invalid_argument("tmem_rmw_pipeline_depth must be <= 64");
    }
    if (tmem_rows < 1 || tmem_rows > 4096) {
        // 4096 is the range spanned by the 12-bit imm12 TMEM row index.
        throw std::invalid_argument("tmem_rows must be in [1, 4096]");
    }
    if (tensor_fifo_depth < 1) {
        throw std::invalid_argument("tensor_fifo_depth must be >= 1");
    }
    if (tensor_fifo_depth > 255) {
        // The FIFO-occupancy issue gate is the only bound on a single warp's
        // outstanding-tensor count, and the scoreboard's per-warp counter is
        // uint8_t (scoreboard.h): a depth of 256+ could wrap it and release
        // TMEMRD/TWAIT early.
        throw std::invalid_argument(
            "tensor_fifo_depth must be <= 255 (per-warp outstanding-tensor "
            "counters are 8-bit)");
    }
    if (tensor_stage_pair_slots < 1) {
        // Zero slots means no TMMA operand can ever become resident, so no
        // weight stream could ever start (spec sec 4.6.1's start gate).
        throw std::invalid_argument("tensor_stage_pair_slots must be >= 1");
    }
    if (copy_fifo_depth < 1) {
        throw std::invalid_argument("copy_fifo_depth must be >= 1");
    }
    if (copy_fifo_depth > 255) {
        // The copy-FIFO occupancy issue gate is the only bound on a single
        // warp's outstanding-copy count, and the scoreboard's per-warp
        // counter is uint8_t (scoreboard.h): a depth of 256+ could wrap it
        // and release CPWAIT early (spec sec 4.6.2).
        throw std::invalid_argument(
            "copy_fifo_depth must be <= 255 (per-warp outstanding-copy "
            "counters are 8-bit)");
    }
    if (copy_engine_max_inflight < 1) {
        // Zero line buffers means the row walker can never issue a read, so
        // no descriptor could ever complete (spec sec 4.6.2).
        throw std::invalid_argument("copy_engine_max_inflight must be >= 1");
    }
    if ((copy_engine_max_inflight & (copy_engine_max_inflight - 1u)) != 0) {
        // The engine allocates its line buffers from a RING (spec sec 4.6.2),
        // and in RTL that ring pointer is clog2(copy_engine_max_inflight) bits
        // wide and wraps on its own carry. At a non-power-of-two budget the
        // hardware would wrap at the next power of two while this model wrapped
        // at the budget: the same buffers, a different response id per line --
        // and the id is what routes a returning line to its row (spec sec
        // 5.3.4).
        throw std::invalid_argument(
            "copy_engine_max_inflight must be a power of two (the copy "
            "engine's line-buffer ring pointer wraps on its own carry in RTL)");
    }
    if (static_cast<uint64_t>(num_mshrs) + copy_engine_max_inflight >
        (uint64_t{1} << kMemReadIdBits)) {
        // The L1's [0, num_mshrs) and the copy engine's
        // [num_mshrs, num_mshrs + copy_engine_max_inflight) share one
        // kMemReadIdBits-wide id field (spec sec 5.3.4). Past it the RTL
        // wraps an id onto another requester's -- a misrouted line, not a
        // fault -- so the model refuses the configuration instead.
        throw std::invalid_argument(
            "num_mshrs + copy_engine_max_inflight (" +
            std::to_string(static_cast<uint64_t>(num_mshrs) +
                           copy_engine_max_inflight) +
            ") must be <= 2^kMemReadIdBits = " +
            std::to_string(uint64_t{1} << kMemReadIdBits) +
            " (the transport's read-id field, spec sec 5.3.4)");
    }
    if (shared_mem_size_words < 1) {
        throw std::invalid_argument("shared_mem_size_words must be >= 1");
    }
    if (shared_mem_fifo_depth < 1) {
        // A 0-depth FIFO deadlocks (producer cannot push, consumer cannot pop).
        throw std::invalid_argument("shared_mem_fifo_depth must be >= 1");
    }
    if (shared_mem_banks < 1 || !is_power_of_two(shared_mem_banks) ||
        shared_mem_banks > WARP_SIZE) {
        throw std::invalid_argument(
            "shared_mem_banks must be a power of two in [1, WARP_SIZE]");
    }
    if (shared_mem_bram_latency_cycles < 1) {
        throw std::invalid_argument("shared_mem_bram_latency_cycles must be >= 1");
    }
    if (external_memory_latency_cycles < 1) {
        throw std::invalid_argument("external_memory_latency_cycles must be >= 1");
    }
    if (external_memory_size_bytes < 1024) {
        throw std::invalid_argument("external_memory_size_bytes must be >= 1024");
    }
    if (mem_channels_per_sm < 1 || mem_channels_per_sm > 64 ||
        (mem_channels_per_sm & (mem_channels_per_sm - 1)) != 0) {
        throw std::invalid_argument(
            "mem_channels_per_sm must be a power of two in [1, 64]");
    }
    {
        uint32_t line_bits = 0;
        while ((1u << line_bits) < cache_line_size_bytes) ++line_bits;
        uint32_t sel_bits = 0;
        while ((1u << sel_bits) < mem_channels_per_sm) ++sel_bits;
        if (mem_ch_sel_lsb < line_bits) {
            throw std::invalid_argument(
                "mem_ch_sel_lsb must be >= log2(cache_line_size_bytes)");
        }
        if (mem_ch_sel_lsb + sel_bits > 32) {
            throw std::invalid_argument(
                "mem_ch_sel_lsb + log2(mem_channels_per_sm) must be <= 32");
        }
    }
    if (!mem_channel_latency_cycles.empty() &&
        mem_channel_latency_cycles.size() != mem_channels_per_sm) {
        throw std::invalid_argument(
            "mem_channel_latency_cycles must name exactly mem_channels_per_sm entries");
    }
    for (uint32_t l : mem_channel_latency_cycles) {
        if (l < 1) {
            throw std::invalid_argument("mem_channel_latency_cycles entries must be >= 1");
        }
    }
    if (mem_channel_write_complete_cycles < 1) {
        throw std::invalid_argument("mem_channel_write_complete_cycles must be >= 1");
    }
    if (external_memory_write_complete_cycles < 1) {
        throw std::invalid_argument("external_memory_write_complete_cycles must be >= 1");
    }
    if (mem_splitter_max_outstanding_writes < 1 ||
        mem_splitter_max_outstanding_writes < mem_channels_per_sm) {
        throw std::invalid_argument(
            "mem_splitter_max_outstanding_writes must be >= mem_channels_per_sm and >= 1");
    }
    // The memory link's guards (MemPortLink::check_params: STAGES and STOP_AT
    // at least one, the headroom bound in 64 bits), plus the RTL's FIFO
    // geometry: `mem_port_link_far`'s command FIFO is a `fifo_mlab`, a power
    // of two in [2, 32] — which with the headroom bound also caps STAGES and
    // STOP_AT.
    {
        MemPortLink::Params link;
        link.stages = soc_link_stages;
        link.fifo_depth = soc_link_fifo_depth;
        link.stop_at = soc_link_stop_at;
        MemPortLink::check_params(link);
    }
    if (soc_link_fifo_depth < 2 || soc_link_fifo_depth > 32 ||
        (soc_link_fifo_depth & (soc_link_fifo_depth - 1)) != 0) {
        throw std::invalid_argument("soc_link_fifo_depth must be a power of two in [2, 32]");
    }
    if (memory_backend != "fixed" && memory_backend != "dramsim3" &&
        memory_backend != "hbm_f2") {
        throw std::invalid_argument(
            "memory_backend must be one of {\"fixed\", \"dramsim3\", \"hbm_f2\"} (got \"" +
            memory_backend + "\")");
    }
    if (axi_clock_mhz <= 0.0) {
        throw std::invalid_argument("axi_clock_mhz must be > 0");
    }
    if (hbm_fabric_model != "dramsim3" && hbm_fabric_model != "axi_fixed") {
        throw std::invalid_argument(
            "hbm_fabric_model must be one of {\"dramsim3\", \"axi_fixed\"} (got \"" +
            hbm_fabric_model + "\")");
    }
    if (hbm_slice_map != "local" && hbm_slice_map != "identity" &&
        hbm_slice_map != "passthrough") {
        throw std::invalid_argument(
            "hbm_slice_map must be one of {\"local\", \"identity\", \"passthrough\"} (got \"" +
            hbm_slice_map + "\")");
    }
    if (hbm_channels_per_sm < 1 || hbm_channels_per_sm > 32 ||
        !is_power_of_two(hbm_channels_per_sm)) {
        throw std::invalid_argument(
            "hbm_channels_per_sm must be a power of two in [1, 32]");
    }
    if (hbm_dram_channels < 1 || hbm_dram_channels > 32 ||
        !is_power_of_two(hbm_dram_channels)) {
        throw std::invalid_argument(
            "hbm_dram_channels must be a power of two in [1, 32]");
    }
    if (hbm_dram_threads < 1 || hbm_dram_threads > 32) {
        throw std::invalid_argument("hbm_dram_threads must be in [1, 32]");
    }
    if (hbm_reg_slice_axi > 1) {
        throw std::invalid_argument("hbm_reg_slice_axi must be 0 or 1");
    }
    if (hbm_bridge_ar_depth < 1 || hbm_bridge_aw_depth < 1 || hbm_bridge_w_depth < 1) {
        throw std::invalid_argument("hbm_bridge_*_depth must be >= 1");
    }
    if (hbm_cdc_latency_cycles < 2) {
        throw std::invalid_argument(
            "hbm_cdc_latency_cycles must be >= 2 (the RAM read and the head capture)");
    }
    if (memory_backend == "hbm_f2") {
        uint32_t line_bits = 0;
        while ((1u << line_bits) < cache_line_size_bytes) ++line_bits;
        uint32_t sel_bits = 0;
        while ((1u << sel_bits) < hbm_channels_per_sm) ++sel_bits;
        if (hbm_ch_sel_lsb < line_bits) {
            throw std::invalid_argument(
                "hbm_ch_sel_lsb must be >= log2(cache_line_size_bytes)");
        }
        if (hbm_ch_sel_lsb + sel_bits > 32) {
            throw std::invalid_argument(
                "hbm_ch_sel_lsb + log2(hbm_channels_per_sm) must be <= 32");
        }
        if (cache_line_size_bytes / dramsim3_bytes_per_burst > 16) {
            throw std::invalid_argument(
                "hbm_f2: a line must be at most 16 beats (the AXI3 burst cap)");
        }
        if (mem_splitter_max_outstanding_writes < hbm_channels_per_sm) {
            throw std::invalid_argument(
                "mem_splitter_max_outstanding_writes must be >= hbm_channels_per_sm");
        }
        if (hbm_slice_map == "local" && num_sms > 1 && hbm_ch_sel_lsb != 29) {
            throw std::invalid_argument(
                "hbm_slice_map=\"local\" places whole 512 MB slices (spec sec 6.8), so a "
                "multi-SM run under it requires hbm_ch_sel_lsb == 29");
        }
        // Every pseudo-channel the slice map names for a slice the machine can
        // ADDRESS must exist in the engine. A slice is addressable when its
        // lowest SM-side address lies inside the functional memory: channel
        // c's slices start at c << hbm_ch_sel_lsb, the upper halves at 2 GB --
        // so the 64 MB default footprint needs only slice 0's pseudo-channel.
        uint32_t max_pc = 0;
        if (hbm_slice_map == "passthrough") {
            // The SM address is the AXI address: its bits [31:29] name the
            // pseudo-channel.
            max_pc = static_cast<uint32_t>(
                (uint64_t{external_memory_size_bytes} - 1u) >> 29);
        }
        for (uint32_t s = 0; s < num_sms && hbm_slice_map != "passthrough"; ++s) {
            for (uint32_t c = 0; c < hbm_channels_per_sm; ++c) {
                const std::array<uint32_t, 2> base = hbm_slice_base(*this, s, c);
                for (uint32_t half = 0; half < 2; ++half) {
                    const uint64_t lowest =
                        (uint64_t{half} << 31) + (uint64_t{c} << hbm_ch_sel_lsb);
                    if (lowest >= external_memory_size_bytes) continue;
                    max_pc = std::max(max_pc, base[half]);
                }
            }
        }
        if (max_pc >= hbm_dram_channels) {
            throw std::invalid_argument(
                "hbm_dram_channels (" + std::to_string(hbm_dram_channels) +
                ") must exceed the highest pseudo-channel the slice map names for an "
                "addressable slice (" + std::to_string(max_pc) + ")");
        }
        if (hbm_fabric_model == "dramsim3") {
            if (hbm_config_path.empty()) {
                throw std::invalid_argument(
                    "memory_backend=\"hbm_f2\" with hbm_fabric_model=\"dramsim3\" "
                    "requires a non-empty hbm_config_path");
            }
#ifndef GPU_SIM_USE_DRAMSIM3
            throw std::invalid_argument(
                "memory_backend=\"hbm_f2\" with hbm_fabric_model=\"dramsim3\" requires "
                "the simulator to be built with -DGPU_SIM_USE_DRAMSIM3=ON (currently OFF)");
#endif
        }
    }
    if (fpga_clock_mhz <= 0.0) {
        throw std::invalid_argument("fpga_clock_mhz must be > 0");
    }
    if (dram_clock_mhz <= 0.0) {
        throw std::invalid_argument("dram_clock_mhz must be > 0");
    }
    if (dramsim3_request_fifo_depth < 1) {
        throw std::invalid_argument("dramsim3_request_fifo_depth must be >= 1");
    }
    if (dramsim3_bytes_per_burst == 0) {
        throw std::invalid_argument("dramsim3_bytes_per_burst must be > 0");
    }
    if (dramsim3_write_commit_latency_tck < 1) {
        throw std::invalid_argument("dramsim3_write_commit_latency_tck must be >= 1");
    }
    if (cache_line_size_bytes % dramsim3_bytes_per_burst != 0) {
        throw std::invalid_argument(
            "cache_line_size_bytes must be a multiple of dramsim3_bytes_per_burst");
    }
    // The request FIFO must absorb a worst-case submit when every MSHR AND
    // every copy-engine line buffer has a read in flight and the write buffer
    // drains a write the same cycle (spec sec 5.6). Each submit pushes
    // `chunks_per_line` entries; if there isn't space the backend silently
    // rejects the request (cache call sites are void-return) and the cache
    // hangs waiting for a fill or write completion that never comes -- so the
    // write_buffer_depth term is required: omitting it would starve WRITE
    // submissions in a way the num_mshrs/copy_engine_max_inflight terms alone
    // do not cover.
    if (memory_backend == "dramsim3") {
        const uint32_t chunks_per_line =
            cache_line_size_bytes / dramsim3_bytes_per_burst;
        const uint32_t min_fifo_depth =
            (num_mshrs + copy_engine_max_inflight + write_buffer_depth) *
            chunks_per_line;
        if (dramsim3_request_fifo_depth < min_fifo_depth) {
            throw std::invalid_argument(
                "dramsim3_request_fifo_depth (" +
                std::to_string(dramsim3_request_fifo_depth) +
                ") must be >= (num_mshrs + copy_engine_max_inflight + "
                "write_buffer_depth) * "
                "(cache_line_size_bytes / dramsim3_bytes_per_burst) = " +
                std::to_string(min_fifo_depth));
        }
    }
}

// Minimal JSON parser - handles flat key-value pairs for config
// For production use, replace with nlohmann/json
static std::string trim(const std::string& s) {
    size_t start = s.find_first_not_of(" \t\n\r");
    if (start == std::string::npos) return "";
    size_t end = s.find_last_not_of(" \t\n\r");
    return s.substr(start, end - start + 1);
}

SimConfig SimConfig::from_json(const std::string& path) {
    std::ifstream file(path);
    if (!file.is_open()) {
        throw std::runtime_error("Cannot open config file: " + path);
    }

    SimConfig config;
    bool fpga_named = false;
    bool dram_named = false;
    std::string line;
    while (std::getline(file, line)) {
        line = trim(line);
        if (line.empty() || line[0] == '{' || line[0] == '}' || line[0] == '/') continue;

        // Find "key": value
        auto colon = line.find(':');
        if (colon == std::string::npos) continue;

        std::string key = trim(line.substr(0, colon));
        std::string val = trim(line.substr(colon + 1));

        // Remove quotes from key
        if (key.size() >= 2 && key.front() == '"' && key.back() == '"') {
            key = key.substr(1, key.size() - 2);
        }
        // Remove trailing comma from value
        if (!val.empty() && val.back() == ',') val.pop_back();
        val = trim(val);
        // Remove quotes from value if present
        if (val.size() >= 2 && val.front() == '"' && val.back() == '"') {
            val = val.substr(1, val.size() - 2);
        }

        // Boolean fields
        if (key == "trace_enabled") { config.trace_enabled = (val == "true"); continue; }
        if (key == "functional_only") { config.functional_only = (val == "true"); continue; }
        if (key == "shared_mem_dual_port") { config.shared_mem_dual_port = (val == "true"); continue; }
        if (key == "tmemrd_hazard_fatal") { config.tmemrd_hazard_fatal = (val == "true"); continue; }
        if (key == "l1_banked_line_port") { config.l1_banked_line_port = (val == "true"); continue; }

        // String fields
        if (key == "memory_backend") { config.memory_backend = val; continue; }
        if (key == "l1_bank_map") { config.l1_bank_map = val; continue; }
        if (key == "l1_bank_packing") { config.l1_bank_packing = val; continue; }
        if (key == "dramsim3_config_path") { config.dramsim3_config_path = val; continue; }
        if (key == "dramsim3_output_dir") { config.dramsim3_output_dir = val; continue; }
        if (key == "hbm_config_path") { config.hbm_config_path = val; continue; }
        if (key == "hbm_fabric_model") { config.hbm_fabric_model = val; continue; }
        if (key == "hbm_slice_map") { config.hbm_slice_map = val; continue; }
        // List fields (comma-separated; a JSON array's brackets are tolerated)
        if (key == "mem_channel_latency_cycles") {
            config.mem_channel_latency_cycles = parse_uint_list(key, val);
            continue;
        }

        // Floating-point fields
        if (key == "fpga_clock_mhz" || key == "dram_clock_mhz" || key == "axi_clock_mhz") {
            double d;
            try {
                d = std::stod(val);
            } catch (const std::exception&) {
                throw std::invalid_argument(
                    "Invalid numeric value for \"" + key + "\": " + val);
            }
            if (key == "fpga_clock_mhz") { config.fpga_clock_mhz = d; fpga_named = true; }
            else if (key == "dram_clock_mhz") { config.dram_clock_mhz = d; dram_named = true; }
            else config.axi_clock_mhz = d;
            continue;
        }

        // Numeric fields
        uint32_t num;
        try {
            num = static_cast<uint32_t>(std::stoul(val));
        } catch (const std::exception&) {
            throw std::invalid_argument(
                "Invalid numeric value for \"" + key + "\": " + val);
        }

        if (key == "num_warps") config.num_warps = num;
        // `sm_id` is deliberately NOT a key: the perf_sim slice loop assigns
        // it 0..num_sms-1 itself, and every other backend straps it — an
        // external value would be silently overwritten.
        else if (key == "num_sms") config.num_sms = num;
        else if (key == "hbm_channels_per_sm") config.hbm_channels_per_sm = num;
        else if (key == "hbm_ch_sel_lsb") config.hbm_ch_sel_lsb = num;
        else if (key == "hbm_dram_channels") config.hbm_dram_channels = num;
        else if (key == "hbm_dram_threads") config.hbm_dram_threads = num;
        else if (key == "hbm_reg_slice_axi") config.hbm_reg_slice_axi = num;
        else if (key == "hbm_bridge_ar_depth") config.hbm_bridge_ar_depth = num;
        else if (key == "hbm_bridge_aw_depth") config.hbm_bridge_aw_depth = num;
        else if (key == "hbm_bridge_w_depth") config.hbm_bridge_w_depth = num;
        else if (key == "hbm_cdc_latency_cycles") config.hbm_cdc_latency_cycles = num;
        else if (key == "hbm_ip_read_latency_axi") config.hbm_ip_read_latency_axi = num;
        else if (key == "hbm_ip_write_resp_latency_axi") config.hbm_ip_write_resp_latency_axi = num;
        else if (key == "hbm_axi_fixed_read_latency_axi") config.hbm_axi_fixed_read_latency_axi = num;
        else if (key == "hbm_axi_fixed_read_skew_axi") config.hbm_axi_fixed_read_skew_axi = num;
        else if (key == "hbm_axi_fixed_bresp_latency_axi") config.hbm_axi_fixed_bresp_latency_axi = num;
        else if (key == "hbm_axi_fixed_bresp_skew_axi") config.hbm_axi_fixed_bresp_skew_axi = num;
        else if (key == "instruction_mem_size_bytes") config.instruction_mem_size_bytes = num;
        else if (key == "instruction_buffer_depth") config.instruction_buffer_depth = num;
        else if (key == "rr_launch_phase") config.rr_launch_phase = num;
        else if (key == "divergence_stack_depth") config.divergence_stack_depth = num;
        else if (key == "multiply_pipeline_stages") config.multiply_pipeline_stages = num;
        else if (key == "num_multiply_lanes") config.num_multiply_lanes = num;
        else if (key == "num_sfu_lanes") config.num_sfu_lanes = num;
        else if (key == "num_ldst_units") config.num_ldst_units = num;
        else if (key == "addr_gen_fifo_depth") config.addr_gen_fifo_depth = num;
        else if (key == "gather_entries") config.gather_entries = num;
        else if (key == "ideal_ldst_latency_cycles") config.ideal_ldst_latency_cycles = num;
        else if (key == "ideal_ldst_interval_cycles") config.ideal_ldst_interval_cycles = num;
        else if (key == "l1_cache_size_bytes") config.l1_cache_size_bytes = num;
        else if (key == "cache_line_size_bytes") config.cache_line_size_bytes = num;
        else if (key == "num_mshrs") config.num_mshrs = num;
        else if (key == "write_buffer_depth") config.write_buffer_depth = num;
        else if (key == "line_port_beat_lanes") config.line_port_beat_lanes = num;
        else if (key == "lookup_table_entries") config.lookup_table_entries = num;
        else if (key == "tensor_array_dim") config.tensor_array_dim = num;
        else if (key == "tensor_mac_pipeline_depth") config.tensor_mac_pipeline_depth = num;
        else if (key == "tensor_array_input_stage_depth") config.tensor_array_input_stage_depth = num;
        else if (key == "tensor_stage_readout_depth") config.tensor_stage_readout_depth = num;
        else if (key == "tmem_rmw_pipeline_depth") config.tmem_rmw_pipeline_depth = num;
        else if (key == "tmem_rows") config.tmem_rows = num;
        else if (key == "tensor_fifo_depth") config.tensor_fifo_depth = num;
        else if (key == "tensor_stage_pair_slots") config.tensor_stage_pair_slots = num;
        else if (key == "copy_fifo_depth") config.copy_fifo_depth = num;
        else if (key == "copy_engine_max_inflight") config.copy_engine_max_inflight = num;
        else if (key == "shared_mem_size_words") config.shared_mem_size_words = num;
        else if (key == "shared_mem_fifo_depth") config.shared_mem_fifo_depth = num;
        else if (key == "shared_mem_banks") config.shared_mem_banks = num;
        else if (key == "shared_mem_bram_latency_cycles") config.shared_mem_bram_latency_cycles = num;
        else if (key == "external_memory_latency_cycles") config.external_memory_latency_cycles = num;
        else if (key == "external_memory_write_complete_cycles") config.external_memory_write_complete_cycles = num;
        else if (key == "external_memory_size_bytes") config.external_memory_size_bytes = num;
        else if (key == "mem_channels_per_sm") config.mem_channels_per_sm = num;
        else if (key == "mem_ch_sel_lsb") config.mem_ch_sel_lsb = num;
        else if (key == "mem_channel_latency_skew_cycles") config.mem_channel_latency_skew_cycles = num;
        else if (key == "mem_channel_latency_offset_cycles") config.mem_channel_latency_offset_cycles = num;
        else if (key == "mem_channel_write_complete_cycles") config.mem_channel_write_complete_cycles = num;
        else if (key == "mem_splitter_max_outstanding_writes") config.mem_splitter_max_outstanding_writes = num;
        else if (key == "soc_link_stages") config.soc_link_stages = num;
        else if (key == "soc_link_fifo_depth") config.soc_link_fifo_depth = num;
        else if (key == "soc_link_stop_at") config.soc_link_stop_at = num;
        else if (key == "dramsim3_request_fifo_depth") config.dramsim3_request_fifo_depth = num;
        else if (key == "dramsim3_bytes_per_burst") config.dramsim3_bytes_per_burst = num;
        else if (key == "dramsim3_write_commit_latency_tck") config.dramsim3_write_commit_latency_tck = num;
        else if (key == "start_pc") config.start_pc = num;
        else if (key == "arg0") config.kernel_args[0] = num;
        else if (key == "arg1") config.kernel_args[1] = num;
        else if (key == "arg2") config.kernel_args[2] = num;
        else if (key == "arg3") config.kernel_args[3] = num;
        else if (key == "arg4") config.kernel_args[4] = num;
        else if (key == "arg5") config.kernel_args[5] = num;
    }

    config.apply_hbm_f2_clock_defaults(fpga_named, dram_named);
    return config;
}

void SimConfig::apply_hbm_f2_clock_defaults(bool fpga_named, bool dram_named) {
    if (memory_backend != "hbm_f2") return;
    if (!fpga_named) fpga_clock_mhz = 250.0;
    if (!dram_named) dram_clock_mhz = 900.0;
}

void SimConfig::apply_cli_overrides(int argc, char* argv[]) {
    bool fpga_named = false;
    bool dram_named = false;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg.substr(0, 2) != "--") continue;

        auto eq = arg.find('=');
        if (eq == std::string::npos) {
            // Boolean flags
            if (arg == "--trace") trace_enabled = true;
            else if (arg == "--trace-text") trace_enabled = true;
            else if (arg == "--functional-only") functional_only = true;
            continue;
        }

        std::string key = arg.substr(2, eq - 2);
        std::string val = arg.substr(eq + 1);

        // Replace hyphens with underscores for matching
        std::replace(key.begin(), key.end(), '-', '_');

        // Boolean flags handled separately
        if (key == "trace_enabled") { trace_enabled = (val == "true" || val == "1"); continue; }
        if (key == "functional_only") { functional_only = (val == "true" || val == "1"); continue; }
        if (key == "shared_mem_dual_port") { shared_mem_dual_port = (val == "true" || val == "1"); continue; }
        if (key == "tmemrd_hazard_fatal") { tmemrd_hazard_fatal = (val == "true" || val == "1"); continue; }
        if (key == "l1_banked_line_port") { l1_banked_line_port = (val == "true" || val == "1"); continue; }

        // String fields
        if (key == "memory_backend") { memory_backend = val; continue; }
        if (key == "l1_bank_map") { l1_bank_map = val; continue; }
        if (key == "l1_bank_packing") { l1_bank_packing = val; continue; }
        if (key == "dramsim3_config_path") { dramsim3_config_path = val; continue; }
        if (key == "dramsim3_output_dir") { dramsim3_output_dir = val; continue; }
        if (key == "hbm_config_path") { hbm_config_path = val; continue; }
        if (key == "hbm_fabric_model") { hbm_fabric_model = val; continue; }
        if (key == "hbm_slice_map") { hbm_slice_map = val; continue; }
        if (key == "mem_channel_latency_cycles") {
            mem_channel_latency_cycles = parse_uint_list(key, val);
            continue;
        }

        // Floating-point fields
        if (key == "fpga_clock_mhz" || key == "dram_clock_mhz" || key == "axi_clock_mhz") {
            double d;
            try {
                d = std::stod(val);
            } catch (const std::exception&) {
                throw std::invalid_argument(
                    "Invalid numeric value for --" + key + ": " + val);
            }
            if (key == "fpga_clock_mhz") { fpga_clock_mhz = d; fpga_named = true; }
            else if (key == "dram_clock_mhz") { dram_clock_mhz = d; dram_named = true; }
            else axi_clock_mhz = d;
            continue;
        }

        // Numeric fields — one name→field table so the "is this key ours"
        // check and the assignment can never drift apart. Unknown keys are
        // not ours to validate: backends parse their own flags
        // (--trace-file=..., --lookup-table=..., --max-cycles=... in
        // perf_sim_backend), and matching them against this table would
        // incorrectly throw std::invalid_argument on any non-numeric value
        // those flags carry.
        const std::pair<const char*, uint32_t*> numeric_fields[] = {
            {"num_warps", &num_warps},
            {"num_sms", &num_sms},
            {"instruction_mem_size_bytes", &instruction_mem_size_bytes},
            {"instruction_buffer_depth", &instruction_buffer_depth},
            {"rr_launch_phase", &rr_launch_phase},
            {"multiply_pipeline_stages", &multiply_pipeline_stages},
            {"num_multiply_lanes", &num_multiply_lanes},
            {"num_sfu_lanes", &num_sfu_lanes},
            {"num_ldst_units", &num_ldst_units},
            {"addr_gen_fifo_depth", &addr_gen_fifo_depth},
            {"gather_entries", &gather_entries},
            {"ideal_ldst_latency_cycles", &ideal_ldst_latency_cycles},
            {"ideal_ldst_interval_cycles", &ideal_ldst_interval_cycles},
            {"l1_cache_size_bytes", &l1_cache_size_bytes},
            {"num_mshrs", &num_mshrs},
            {"write_buffer_depth", &write_buffer_depth},
            {"line_port_beat_lanes", &line_port_beat_lanes},
            {"lookup_table_entries", &lookup_table_entries},
            {"tensor_array_dim", &tensor_array_dim},
            {"tensor_mac_pipeline_depth", &tensor_mac_pipeline_depth},
            {"tensor_array_input_stage_depth", &tensor_array_input_stage_depth},
            {"tensor_stage_readout_depth", &tensor_stage_readout_depth},
            {"tmem_rmw_pipeline_depth", &tmem_rmw_pipeline_depth},
            {"tmem_rows", &tmem_rows},
            {"tensor_fifo_depth", &tensor_fifo_depth},
            {"tensor_stage_pair_slots", &tensor_stage_pair_slots},
            {"copy_fifo_depth", &copy_fifo_depth},
            {"copy_engine_max_inflight", &copy_engine_max_inflight},
            {"shared_mem_size_words", &shared_mem_size_words},
            {"shared_mem_fifo_depth", &shared_mem_fifo_depth},
            {"shared_mem_banks", &shared_mem_banks},
            {"shared_mem_bram_latency_cycles", &shared_mem_bram_latency_cycles},
            {"external_memory_latency_cycles", &external_memory_latency_cycles},
            {"external_memory_write_complete_cycles", &external_memory_write_complete_cycles},
            {"external_memory_size_bytes", &external_memory_size_bytes},
            {"mem_channels_per_sm", &mem_channels_per_sm},
            {"mem_ch_sel_lsb", &mem_ch_sel_lsb},
            {"mem_channel_latency_skew_cycles", &mem_channel_latency_skew_cycles},
            {"mem_channel_latency_offset_cycles", &mem_channel_latency_offset_cycles},
            {"mem_channel_write_complete_cycles", &mem_channel_write_complete_cycles},
            {"mem_splitter_max_outstanding_writes", &mem_splitter_max_outstanding_writes},
            {"soc_link_stages", &soc_link_stages},
            {"soc_link_fifo_depth", &soc_link_fifo_depth},
            {"soc_link_stop_at", &soc_link_stop_at},
            {"dramsim3_request_fifo_depth", &dramsim3_request_fifo_depth},
            {"dramsim3_bytes_per_burst", &dramsim3_bytes_per_burst},
            {"dramsim3_write_commit_latency_tck", &dramsim3_write_commit_latency_tck},
            {"hbm_channels_per_sm", &hbm_channels_per_sm},
            {"hbm_ch_sel_lsb", &hbm_ch_sel_lsb},
            {"hbm_dram_channels", &hbm_dram_channels},
            {"hbm_dram_threads", &hbm_dram_threads},
            {"hbm_reg_slice_axi", &hbm_reg_slice_axi},
            {"hbm_bridge_ar_depth", &hbm_bridge_ar_depth},
            {"hbm_bridge_aw_depth", &hbm_bridge_aw_depth},
            {"hbm_bridge_w_depth", &hbm_bridge_w_depth},
            {"hbm_cdc_latency_cycles", &hbm_cdc_latency_cycles},
            {"hbm_ip_read_latency_axi", &hbm_ip_read_latency_axi},
            {"hbm_ip_write_resp_latency_axi", &hbm_ip_write_resp_latency_axi},
            {"hbm_axi_fixed_read_latency_axi", &hbm_axi_fixed_read_latency_axi},
            {"hbm_axi_fixed_read_skew_axi", &hbm_axi_fixed_read_skew_axi},
            {"hbm_axi_fixed_bresp_latency_axi", &hbm_axi_fixed_bresp_latency_axi},
            {"hbm_axi_fixed_bresp_skew_axi", &hbm_axi_fixed_bresp_skew_axi},
            {"start_pc", &start_pc},
            {"divergence_stack_depth", &divergence_stack_depth},
            {"arg0", &kernel_args[0]},
            {"arg1", &kernel_args[1]},
            {"arg2", &kernel_args[2]},
            {"arg3", &kernel_args[3]},
            {"arg4", &kernel_args[4]},
            {"arg5", &kernel_args[5]},
        };
        uint32_t* field = nullptr;
        for (const auto& [name, ptr] : numeric_fields) {
            if (key == name) { field = ptr; break; }
        }
        if (field == nullptr) continue;  // backend-owned or unknown key

        try {
            *field = static_cast<uint32_t>(std::stoul(val));
        } catch (const std::exception&) {
            throw std::invalid_argument(
                "Invalid numeric value for --" + key + ": " + val);
        }
    }
    apply_hbm_f2_clock_defaults(fpga_named, dram_named);
}

} // namespace gpu_sim
