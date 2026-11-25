#include "gpu_sim/config.h"
#include "gpu_sim/parse_number.h"
#include "gpu_sim/timing/mem_port_link.h"
#include "gpu_sim/timing/hbm_f2.h"
#include <algorithm>
#include <array>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <variant>

namespace gpu_sim {

namespace {

bool is_power_of_two(uint32_t n) {
    return n > 0 && (n & (n - 1)) == 0;
}

uint32_t ceil_log2(uint32_t n) {
    uint32_t bits = 0;
    while ((1u << bits) < n) ++bits;
    return bits;
}

// "true" or "1", "false" or "0".
bool parse_bool(const std::string& text, bool& out) {
    if (text == "true" || text == "1") { out = true; return true; }
    if (text == "false" || text == "0") { out = false; return true; }
    return false;
}

bool parse_double(const std::string& text, double& out) {
    size_t consumed = 0;
    double value = 0.0;
    try {
        value = std::stod(text, &consumed);
    } catch (const std::exception&) {
        return false;
    }
    if (consumed != text.size()) return false;
    out = value;
    return true;
}

// A comma-separated list of unsigned values ("25,32,39,46"), with a JSON
// array's brackets and any whitespace tolerated. An empty list is legal and
// means "derive".
std::vector<uint32_t> parse_uint_list(const std::string& key, const std::string& raw) {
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
        uint32_t value = 0;
        if (!parse_u32(item, value)) {
            throw std::invalid_argument("Invalid numeric list value for \"" + key +
                                        "\": " + raw);
        }
        out.push_back(value);
    }
    return out;
}

// Rules that span fields. validate() runs each right after the check of the
// row that names it, so which failure is reported first is fixed.

void check_sm_id(const SimConfig& c) {
    if (c.sm_id >= c.num_sms) {
        throw std::invalid_argument("sm_id must be < num_sms");
    }
}

void check_instruction_mem(const SimConfig& c) {
    if (c.instruction_mem_size_bytes == 0 || c.instruction_mem_size_bytes % 4 != 0) {
        throw std::invalid_argument("instruction_mem_size_bytes must be a positive multiple of 4");
    }
}

void check_l1_size(const SimConfig& c) {
    if (!is_power_of_two(c.l1_cache_size_bytes) ||
        c.l1_cache_size_bytes < c.cache_line_size_bytes) {
        throw std::invalid_argument(
            "l1_cache_size_bytes must be a power of 2 >= cache_line_size_bytes");
    }
}

void check_banked_port(const SimConfig& c) {
    // The banked port is an 8-lane single-quarter datapath (kL1BankPortLanes),
    // which also makes its fixed 4-beat fill WARP_SIZE / line_port_beat_lanes.
    if (c.l1_banked_line_port && c.line_port_beat_lanes != 8) {
        throw std::invalid_argument("l1_banked_line_port requires line_port_beat_lanes == 8");
    }
}

void check_array_in_stage(const SimConfig& c) {
    if (c.tensor_array_input_stage_depth >= c.tensor_array_dim) {
        throw std::invalid_argument(
            "tensor_array_input_stage_depth must be < tensor_array_dim (the weight "
            "commit must fall inside the pair slot's hold window)");
    }
}

void check_tensor_latency(const SimConfig& c) {
    const uint64_t latency = static_cast<uint64_t>(c.tensor_array_input_stage_depth) +
                             c.tensor_mac_pipeline_depth + c.tensor_sum_pipeline_depth;
    if (latency < 3 || latency <= c.tensor_stage_readout_depth) {
        throw std::invalid_argument(
            "tensor_array_input_stage_depth + tensor_mac_pipeline_depth + "
            "tensor_sum_pipeline_depth must be >= 3 and > tensor_stage_readout_depth");
    }
}

// The FIFO-occupancy issue gates are the only bound on one warp's outstanding
// tensor and copy counts, and the scoreboard's per-warp counters are uint8_t.
void check_tensor_fifo_cap(const SimConfig& c) {
    if (c.tensor_fifo_depth > 255) {
        throw std::invalid_argument(
            "tensor_fifo_depth must be <= 255 (per-warp outstanding-tensor "
            "counters are 8-bit)");
    }
}

void check_copy_fifo_cap(const SimConfig& c) {
    if (c.copy_fifo_depth > 255) {
        throw std::invalid_argument(
            "copy_fifo_depth must be <= 255 (per-warp outstanding-copy "
            "counters are 8-bit)");
    }
}

void check_copy_engine(const SimConfig& c) {
    if ((c.copy_engine_max_inflight & (c.copy_engine_max_inflight - 1u)) != 0) {
        throw std::invalid_argument(
            "copy_engine_max_inflight must be a power of two (the copy "
            "engine's line-buffer ring pointer wraps on its own carry in RTL)");
    }
    // The L1's and the copy engine's read ids share one field (spec §5.3.4).
    const uint64_t ids = static_cast<uint64_t>(c.num_mshrs) + c.copy_engine_max_inflight;
    if (ids > (uint64_t{1} << SimConfig::kMemReadIdBits)) {
        throw std::invalid_argument(
            "num_mshrs + copy_engine_max_inflight (" + std::to_string(ids) +
            ") must be <= 2^kMemReadIdBits = " +
            std::to_string(uint64_t{1} << SimConfig::kMemReadIdBits) +
            " (the transport's read-id field, spec sec 5.3.4)");
    }
}

void check_mem_ch_sel(const SimConfig& c) {
    if (c.mem_ch_sel_lsb < ceil_log2(c.cache_line_size_bytes)) {
        throw std::invalid_argument("mem_ch_sel_lsb must be >= log2(cache_line_size_bytes)");
    }
    if (c.mem_ch_sel_lsb + ceil_log2(c.mem_channels_per_sm) > 32) {
        throw std::invalid_argument(
            "mem_ch_sel_lsb + log2(mem_channels_per_sm) must be <= 32");
    }
}

void check_latency_list(const SimConfig& c) {
    if (!c.mem_channel_latency_cycles.empty() &&
        c.mem_channel_latency_cycles.size() != c.mem_channels_per_sm) {
        throw std::invalid_argument(
            "mem_channel_latency_cycles must name exactly mem_channels_per_sm entries");
    }
    for (uint32_t l : c.mem_channel_latency_cycles) {
        if (l < 1) {
            throw std::invalid_argument("mem_channel_latency_cycles entries must be >= 1");
        }
    }
}

void check_splitter_writes(const SimConfig& c) {
    if (c.mem_splitter_max_outstanding_writes < 1 ||
        c.mem_splitter_max_outstanding_writes < c.mem_channels_per_sm) {
        throw std::invalid_argument(
            "mem_splitter_max_outstanding_writes must be >= mem_channels_per_sm and >= 1");
    }
}

void check_soc_link(const SimConfig& c) {
    MemPortLink::Params link;
    link.stages = c.soc_link_stages;
    link.fifo_depth = c.soc_link_fifo_depth;
    link.stop_at = c.soc_link_stop_at;
    MemPortLink::check_params(link);
}

void check_hbm_f2(const SimConfig& c) {
    if (c.memory_backend != "hbm_f2") return;
    if (c.hbm_ch_sel_lsb < ceil_log2(c.cache_line_size_bytes)) {
        throw std::invalid_argument("hbm_ch_sel_lsb must be >= log2(cache_line_size_bytes)");
    }
    if (c.hbm_ch_sel_lsb + ceil_log2(c.hbm_channels_per_sm) > 32) {
        throw std::invalid_argument(
            "hbm_ch_sel_lsb + log2(hbm_channels_per_sm) must be <= 32");
    }
    if (c.cache_line_size_bytes / c.dramsim3_bytes_per_burst > 16) {
        throw std::invalid_argument(
            "hbm_f2: a line must be at most 16 beats (the AXI3 burst cap)");
    }
    if (c.mem_splitter_max_outstanding_writes < c.hbm_channels_per_sm) {
        throw std::invalid_argument(
            "mem_splitter_max_outstanding_writes must be >= hbm_channels_per_sm");
    }
    if (c.hbm_slice_map == "local" && c.num_sms > 1 && c.hbm_ch_sel_lsb != 29) {
        throw std::invalid_argument(
            "hbm_slice_map=\"local\" places whole 512 MB slices (spec sec 6.8), so a "
            "multi-SM run under it requires hbm_ch_sel_lsb == 29");
    }
    // The engine must hold every pseudo-channel named for an addressable slice:
    // one whose lowest SM address (ch << hbm_ch_sel_lsb, upper halves at 2 GB)
    // lies inside the functional memory. Passthrough names it by address[31:29].
    uint32_t max_pc = 0;
    if (c.hbm_slice_map == "passthrough") {
        max_pc = static_cast<uint32_t>((uint64_t{c.external_memory_size_bytes} - 1u) >> 29);
    }
    for (uint32_t s = 0; s < c.num_sms && c.hbm_slice_map != "passthrough"; ++s) {
        for (uint32_t ch = 0; ch < c.hbm_channels_per_sm; ++ch) {
            const std::array<uint32_t, 2> base = hbm_slice_base(c, s, ch);
            for (uint32_t half = 0; half < 2; ++half) {
                const uint64_t lowest =
                    (uint64_t{half} << 31) + (uint64_t{ch} << c.hbm_ch_sel_lsb);
                if (lowest >= c.external_memory_size_bytes) continue;
                max_pc = std::max(max_pc, base[half]);
            }
        }
    }
    if (max_pc >= c.hbm_dram_channels) {
        throw std::invalid_argument(
            "hbm_dram_channels (" + std::to_string(c.hbm_dram_channels) +
            ") must exceed the highest pseudo-channel the slice map names for an "
            "addressable slice (" + std::to_string(max_pc) + ")");
    }
    if (c.hbm_fabric_model == "dramsim3") {
        if (c.hbm_config_path.empty()) {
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

void check_dramsim3(const SimConfig& c) {
    if (c.cache_line_size_bytes % c.dramsim3_bytes_per_burst != 0) {
        throw std::invalid_argument(
            "cache_line_size_bytes must be a multiple of dramsim3_bytes_per_burst");
    }
    if (c.memory_backend != "dramsim3") return;
    if (c.dramsim3_config_path.empty()) {
        throw std::invalid_argument(
            "memory_backend=\"dramsim3\" requires a non-empty dramsim3_config_path");
    }
    // Every MSHR and copy line buffer reading while the write buffer submits,
    // chunks_per_line entries each (spec §5.6); a full FIFO drops a submit.
    const uint32_t chunks_per_line = c.cache_line_size_bytes / c.dramsim3_bytes_per_burst;
    const uint32_t min_fifo_depth =
        (c.num_mshrs + c.copy_engine_max_inflight + c.write_buffer_depth) * chunks_per_line;
    if (c.dramsim3_request_fifo_depth < min_fifo_depth) {
        throw std::invalid_argument(
            "dramsim3_request_fifo_depth (" + std::to_string(c.dramsim3_request_fifo_depth) +
            ") must be >= (num_mshrs + copy_engine_max_inflight + write_buffer_depth) * "
            "(cache_line_size_bytes / dramsim3_bytes_per_burst) = " +
            std::to_string(min_fifo_depth));
    }
}

using Member = std::variant<uint32_t SimConfig::*, bool SimConfig::*, std::string SimConfig::*,
                            double SimConfig::*, std::vector<uint32_t> SimConfig::*>;

// Where a row's key is accepted.
constexpr uint8_t kKeyNone = 0;
constexpr uint8_t kKeyJson = 1;
constexpr uint8_t kKeyCli = 2;
constexpr uint8_t kKeyBoth = kKeyJson | kKeyCli;

enum class Rule : uint8_t {
    AT_LEAST, AT_MOST, RANGE, POW2_RANGE, DIVIDES_WARP, EQUALS, POSITIVE, ONE_OF, NONE
};

// A row's own validate() check; `message` replaces the text built from the bounds.
struct Check {
    Rule rule = Rule::NONE;
    uint32_t lo = 0;
    uint32_t hi = 0;
    const char* message = nullptr;
    std::array<const char*, 3> options{};
};

constexpr Check at_least(uint32_t lo, const char* message = nullptr) {
    return {Rule::AT_LEAST, lo, 0, message, {}};
}
constexpr Check at_most(uint32_t hi, const char* message = nullptr) {
    return {Rule::AT_MOST, 0, hi, message, {}};
}
constexpr Check in_range(uint32_t lo, uint32_t hi) { return {Rule::RANGE, lo, hi, nullptr, {}}; }
constexpr Check pow2_in(uint32_t lo, uint32_t hi, const char* message = nullptr) {
    return {Rule::POW2_RANGE, lo, hi, message, {}};
}
constexpr Check divides_warp() { return {Rule::DIVIDES_WARP, 0, 0, nullptr, {}}; }
constexpr Check equals(uint32_t v, const char* message = nullptr) {
    return {Rule::EQUALS, v, 0, message, {}};
}
constexpr Check positive() { return {Rule::POSITIVE, 0, 0, nullptr, {}}; }
constexpr Check one_of(const char* a, const char* b, const char* c = nullptr) {
    return {Rule::ONE_OF, 0, 0, nullptr, {a, b, c}};
}
constexpr Check unchecked() { return {}; }

// An environment override of the field's default. An unsigned field takes a
// value at most `cap` that passes the row's check, else `def`; a bool is `def`
// unless the value is "0"; a string is `alt` when the value equals it, else `text_def`.
struct EnvSeed {
    const char* name = nullptr;
    uint32_t def = 0;
    uint32_t cap = 0;
    const char* text_def = nullptr;
    const char* alt = nullptr;
};

using CrossCheck = void (*)(const SimConfig&);

struct ConfigField {
    const char* key;
    Member member;
    uint8_t keys;
    Check check;
    CrossCheck then = nullptr;
    EnvSeed env{};
};

// In validate() order. `kernel_args` (keys arg0..arg5) is parsed outside the table.
constexpr ConfigField kFields[] = {
    {"num_warps", &SimConfig::num_warps, kKeyBoth, in_range(1, MAX_WARPS)},
    {"num_sms", &SimConfig::num_sms, kKeyBoth, in_range(1, 255), check_sm_id},
    {"instruction_mem_size_bytes", &SimConfig::instruction_mem_size_bytes, kKeyBoth,
     unchecked(), check_instruction_mem},
    {"instruction_buffer_depth", &SimConfig::instruction_buffer_depth, kKeyBoth, at_least(1)},
    {"rr_launch_phase", &SimConfig::rr_launch_phase, kKeyBoth, unchecked()},
    {"multiply_pipeline_stages", &SimConfig::multiply_pipeline_stages, kKeyBoth, at_least(1)},
    {"num_multiply_lanes", &SimConfig::num_multiply_lanes, kKeyBoth, divides_warp()},
    {"num_sfu_lanes", &SimConfig::num_sfu_lanes, kKeyBoth, divides_warp()},
    {"divergence_stack_depth", &SimConfig::divergence_stack_depth, kKeyBoth, at_least(1)},
    {"num_ldst_units", &SimConfig::num_ldst_units, kKeyBoth, in_range(1, 32), nullptr,
     {"GPU_SIM_NUM_LDST_UNITS", 8, 32}},
    {"addr_gen_fifo_depth", &SimConfig::addr_gen_fifo_depth, kKeyBoth, at_least(1)},
    {"gather_entries", &SimConfig::gather_entries, kKeyBoth, in_range(1, 255)},
    {"ideal_ldst_latency_cycles", &SimConfig::ideal_ldst_latency_cycles, kKeyBoth, unchecked(),
     nullptr, {"GPU_SIM_IDEAL_LDST_LATENCY", 0, 4096}},
    {"ideal_ldst_interval_cycles", &SimConfig::ideal_ldst_interval_cycles, kKeyBoth,
     at_least(1), nullptr, {"GPU_SIM_IDEAL_LDST_INTERVAL", 6, 4096}},
    {"l1_cache_size_bytes", &SimConfig::l1_cache_size_bytes, kKeyBoth, unchecked(),
     check_l1_size},
    {"cache_line_size_bytes", &SimConfig::cache_line_size_bytes, kKeyJson, equals(128)},
    {"num_mshrs", &SimConfig::num_mshrs, kKeyBoth, at_least(1)},
    {"write_buffer_depth", &SimConfig::write_buffer_depth, kKeyBoth, at_least(1), nullptr,
     {"GPU_SIM_WRITE_BUFFER_DEPTH", 4, 256}},
    {"line_port_beat_lanes", &SimConfig::line_port_beat_lanes, kKeyBoth, divides_warp()},
    {"l1_bank_map", &SimConfig::l1_bank_map, kKeyBoth, one_of("quarter", "interleaved"),
     nullptr, {"GPU_SIM_L1_BANK_MAP", 0, 0, "quarter", "interleaved"}},
    {"l1_bank_packing", &SimConfig::l1_bank_packing, kKeyBoth, one_of("dynamic", "phased"),
     nullptr, {"GPU_SIM_L1_BANK_PACKING", 0, 0, "phased", "dynamic"}},
    {"l1_banked_line_port", &SimConfig::l1_banked_line_port, kKeyBoth, unchecked(),
     check_banked_port, {"GPU_SIM_L1_BANKED_LINE_PORT", 1}},
    {"lookup_table_entries", &SimConfig::lookup_table_entries, kKeyBoth, at_least(1)},
    {"tensor_array_dim", &SimConfig::tensor_array_dim, kKeyBoth,
     equals(16, "tensor_array_dim must be 16 in v1")},
    {"tensor_mac_pipeline_depth", &SimConfig::tensor_mac_pipeline_depth, kKeyBoth, at_most(64)},
    {"tensor_array_input_stage_depth", &SimConfig::tensor_array_input_stage_depth, kKeyBoth,
     at_most(64), check_array_in_stage},
    {"tensor_sum_pipeline_depth", &SimConfig::tensor_sum_pipeline_depth, kKeyBoth,
     at_most(64)},
    {"tensor_stage_readout_depth", &SimConfig::tensor_stage_readout_depth, kKeyBoth,
     in_range(1, 64), check_tensor_latency},
    {"tmem_rmw_pipeline_depth", &SimConfig::tmem_rmw_pipeline_depth, kKeyBoth, at_most(64)},
    {"tmem_rows", &SimConfig::tmem_rows, kKeyBoth, in_range(1, 4096)},
    {"tensor_fifo_depth", &SimConfig::tensor_fifo_depth, kKeyBoth, at_least(1),
     check_tensor_fifo_cap},
    {"tensor_stage_pair_slots", &SimConfig::tensor_stage_pair_slots, kKeyBoth, at_least(1)},
    {"copy_fifo_depth", &SimConfig::copy_fifo_depth, kKeyBoth, at_least(1), check_copy_fifo_cap},
    {"copy_engine_max_inflight", &SimConfig::copy_engine_max_inflight, kKeyBoth, at_least(1),
     check_copy_engine},
    {"shared_mem_size_words", &SimConfig::shared_mem_size_words, kKeyBoth, at_least(1)},
    {"shared_mem_fifo_depth", &SimConfig::shared_mem_fifo_depth, kKeyBoth, at_least(1)},
    {"shared_mem_banks", &SimConfig::shared_mem_banks, kKeyBoth,
     pow2_in(1, WARP_SIZE, "shared_mem_banks must be a power of two in [1, WARP_SIZE]"),
     nullptr, {"GPU_SIM_SHARED_MEM_BANKS", 16, WARP_SIZE}},
    {"shared_mem_bram_latency_cycles", &SimConfig::shared_mem_bram_latency_cycles, kKeyBoth,
     at_least(1)},
    {"shared_mem_dual_port", &SimConfig::shared_mem_dual_port, kKeyBoth, unchecked()},
    {"shared_mem_fixed_mapping", &SimConfig::shared_mem_fixed_mapping, kKeyNone, unchecked(),
     nullptr, {"GPU_SIM_SMEM_FIXED_MAPPING", 1}},
    {"external_memory_latency_cycles", &SimConfig::external_memory_latency_cycles, kKeyBoth,
     at_least(1)},
    {"external_memory_size_bytes", &SimConfig::external_memory_size_bytes, kKeyBoth,
     at_least(1024)},
    {"mem_channels_per_sm", &SimConfig::mem_channels_per_sm, kKeyBoth, pow2_in(1, 64),
     check_mem_ch_sel},
    {"mem_ch_sel_lsb", &SimConfig::mem_ch_sel_lsb, kKeyBoth, unchecked()},
    {"mem_channel_latency_skew_cycles", &SimConfig::mem_channel_latency_skew_cycles, kKeyBoth,
     unchecked()},
    {"mem_channel_latency_offset_cycles", &SimConfig::mem_channel_latency_offset_cycles,
     kKeyBoth, unchecked()},
    {"mem_channel_latency_cycles", &SimConfig::mem_channel_latency_cycles, kKeyBoth,
     unchecked(), check_latency_list},
    {"mem_channel_write_complete_cycles", &SimConfig::mem_channel_write_complete_cycles,
     kKeyBoth, at_least(1)},
    {"external_memory_write_complete_cycles", &SimConfig::external_memory_write_complete_cycles,
     kKeyBoth, at_least(1)},
    {"mem_splitter_max_outstanding_writes", &SimConfig::mem_splitter_max_outstanding_writes,
     kKeyBoth, unchecked(), check_splitter_writes},
    {"soc_link_stages", &SimConfig::soc_link_stages, kKeyBoth, unchecked(), check_soc_link},
    {"soc_link_fifo_depth", &SimConfig::soc_link_fifo_depth, kKeyBoth, pow2_in(2, 32)},
    {"soc_link_stop_at", &SimConfig::soc_link_stop_at, kKeyBoth, unchecked()},
    {"memory_backend", &SimConfig::memory_backend, kKeyBoth,
     one_of("fixed", "dramsim3", "hbm_f2")},
    {"axi_clock_mhz", &SimConfig::axi_clock_mhz, kKeyBoth, positive()},
    {"hbm_fabric_model", &SimConfig::hbm_fabric_model, kKeyBoth, one_of("dramsim3", "axi_fixed")},
    {"hbm_slice_map", &SimConfig::hbm_slice_map, kKeyBoth,
     one_of("local", "identity", "passthrough")},
    {"hbm_channels_per_sm", &SimConfig::hbm_channels_per_sm, kKeyBoth, pow2_in(1, 32)},
    {"hbm_dram_channels", &SimConfig::hbm_dram_channels, kKeyBoth, pow2_in(1, 32)},
    {"sim_threads", &SimConfig::sim_threads, kKeyBoth, in_range(1, 32), nullptr,
     {"GPU_SIM_THREADS", 4, 32}},
    {"hbm_reg_slice_axi", &SimConfig::hbm_reg_slice_axi, kKeyBoth,
     at_most(1, "hbm_reg_slice_axi must be 0 or 1")},
    {"hbm_bridge_ar_depth", &SimConfig::hbm_bridge_ar_depth, kKeyBoth,
     at_least(1, "hbm_bridge_*_depth must be >= 1")},
    {"hbm_bridge_aw_depth", &SimConfig::hbm_bridge_aw_depth, kKeyBoth,
     at_least(1, "hbm_bridge_*_depth must be >= 1")},
    {"hbm_bridge_w_depth", &SimConfig::hbm_bridge_w_depth, kKeyBoth,
     at_least(1, "hbm_bridge_*_depth must be >= 1")},
    {"dramsim3_bytes_per_burst", &SimConfig::dramsim3_bytes_per_burst, kKeyBoth,
     at_least(1, "dramsim3_bytes_per_burst must be > 0")},
    {"hbm_cdc_latency_cycles", &SimConfig::hbm_cdc_latency_cycles, kKeyBoth,
     at_least(2, "hbm_cdc_latency_cycles must be >= 2 (the RAM read and the head capture)"),
     check_hbm_f2},
    {"hbm_config_path", &SimConfig::hbm_config_path, kKeyBoth, unchecked()},
    {"hbm_ch_sel_lsb", &SimConfig::hbm_ch_sel_lsb, kKeyBoth, unchecked()},
    {"hbm_ip_read_latency_axi", &SimConfig::hbm_ip_read_latency_axi, kKeyBoth, unchecked()},
    {"hbm_ip_write_resp_latency_axi", &SimConfig::hbm_ip_write_resp_latency_axi, kKeyBoth,
     unchecked()},
    {"hbm_axi_fixed_read_latency_axi", &SimConfig::hbm_axi_fixed_read_latency_axi, kKeyBoth,
     unchecked()},
    {"hbm_axi_fixed_read_skew_axi", &SimConfig::hbm_axi_fixed_read_skew_axi, kKeyBoth,
     unchecked()},
    {"hbm_axi_fixed_bresp_latency_axi", &SimConfig::hbm_axi_fixed_bresp_latency_axi, kKeyBoth,
     unchecked()},
    {"hbm_axi_fixed_bresp_skew_axi", &SimConfig::hbm_axi_fixed_bresp_skew_axi, kKeyBoth,
     unchecked()},
    {"fpga_clock_mhz", &SimConfig::fpga_clock_mhz, kKeyBoth, positive()},
    {"dram_clock_mhz", &SimConfig::dram_clock_mhz, kKeyBoth, positive()},
    {"dramsim3_config_path", &SimConfig::dramsim3_config_path, kKeyBoth, unchecked()},
    {"dramsim3_output_dir", &SimConfig::dramsim3_output_dir, kKeyBoth, unchecked()},
    {"dramsim3_request_fifo_depth", &SimConfig::dramsim3_request_fifo_depth, kKeyBoth,
     at_least(1)},
    {"dramsim3_write_commit_latency_tck", &SimConfig::dramsim3_write_commit_latency_tck,
     kKeyBoth, at_least(1), check_dramsim3},
    {"start_pc", &SimConfig::start_pc, kKeyBoth, unchecked()},
    {"trace_enabled", &SimConfig::trace_enabled, kKeyBoth, unchecked()},
    {"functional_only", &SimConfig::functional_only, kKeyBoth, unchecked()},
    {"tmemrd_hazard_fatal", &SimConfig::tmemrd_hazard_fatal, kKeyBoth, unchecked()},
};

bool passes(const Check& check, uint32_t v) {
    switch (check.rule) {
        case Rule::AT_LEAST: return v >= check.lo;
        case Rule::AT_MOST: return v <= check.hi;
        case Rule::RANGE: return v >= check.lo && v <= check.hi;
        case Rule::POW2_RANGE: return is_power_of_two(v) && v >= check.lo && v <= check.hi;
        case Rule::DIVIDES_WARP: return v >= 1 && v <= WARP_SIZE && WARP_SIZE % v == 0;
        case Rule::EQUALS: return v == check.lo;
        default: return true;
    }
}

void check_field(const SimConfig& c, const ConfigField& field) {
    const Check& check = field.check;
    bool ok = true;
    std::string got;
    if (const auto* u = std::get_if<uint32_t SimConfig::*>(&field.member)) {
        ok = passes(check, c.*(*u));
    } else if (const auto* d = std::get_if<double SimConfig::*>(&field.member)) {
        // A negation, so a NaN clock passes.
        ok = check.rule != Rule::POSITIVE || !(c.*(*d) <= 0.0);
    } else if (const auto* s = std::get_if<std::string SimConfig::*>(&field.member)) {
        got = c.*(*s);
        ok = check.rule != Rule::ONE_OF ||
             std::any_of(check.options.begin(), check.options.end(),
                         [&](const char* o) { return o != nullptr && got == o; });
    }
    if (ok) return;
    if (check.message != nullptr) throw std::invalid_argument(check.message);
    const std::string lo = std::to_string(check.lo);
    const std::string hi = std::to_string(check.hi);
    std::string text;
    switch (check.rule) {
        case Rule::AT_LEAST: text = " must be >= " + lo; break;
        case Rule::AT_MOST: text = " must be <= " + hi; break;
        case Rule::RANGE: text = " must be in [" + lo + ", " + hi + "]"; break;
        case Rule::POW2_RANGE: text = " must be a power of two in [" + lo + ", " + hi + "]"; break;
        case Rule::DIVIDES_WARP:
            text = " must divide WARP_SIZE and be in [1, " + std::to_string(WARP_SIZE) + "]";
            break;
        case Rule::EQUALS: text = " must be " + lo; break;
        case Rule::POSITIVE: text = " must be > 0"; break;
        case Rule::ONE_OF: {
            std::string list;
            for (const char* o : check.options) {
                if (o == nullptr) continue;
                list += (list.empty() ? "\"" : ", \"") + std::string(o) + "\"";
            }
            text = " must be one of {" + list + "} (got \"" + got + "\")";
            break;
        }
        case Rule::NONE: break;
    }
    throw std::invalid_argument(field.key + text);
}

const ConfigField* find_field(const std::string& key, uint8_t source) {
    for (const ConfigField& field : kFields) {
        if ((field.keys & source) != 0 && key == field.key) return &field;
    }
    return nullptr;
}

const ConfigField* field_of(const Member& member) {
    for (const ConfigField& field : kFields) {
        if (field.member == member) return &field;
    }
    throw std::logic_error("SimConfig field missing from kFields");
}

// Sets the field `key` names for `source` from `val`; false when it names
// none. `label` is the key as an error message shows it.
bool assign(SimConfig& c, const std::string& key, const std::string& val, uint8_t source,
            const std::string& label) {
    const ConfigField* field = find_field(key, source);
    uint32_t* number = nullptr;
    if (field == nullptr) {
        const bool kernel_arg = key.size() == 4 && key.compare(0, 3, "arg") == 0 &&
                                key[3] >= '0' && key[3] <= '5';
        if (!kernel_arg) return false;
        number = &c.kernel_args[static_cast<size_t>(key[3] - '0')];
    } else if (const auto* u = std::get_if<uint32_t SimConfig::*>(&field->member)) {
        number = &(c.*(*u));
    }
    const std::string bad_number = "Invalid numeric value for " + label + ": " + val;
    if (number != nullptr) {
        if (!parse_u32(val, *number)) throw std::invalid_argument(bad_number);
    } else if (const auto* b = std::get_if<bool SimConfig::*>(&field->member)) {
        if (!parse_bool(val, c.*(*b))) {
            throw std::invalid_argument("Invalid boolean value for " + label + ": " + val);
        }
    } else if (const auto* d = std::get_if<double SimConfig::*>(&field->member)) {
        if (!parse_double(val, c.*(*d))) throw std::invalid_argument(bad_number);
    } else if (const auto* s = std::get_if<std::string SimConfig::*>(&field->member)) {
        c.*(*s) = val;
    } else if (const auto* l = std::get_if<std::vector<uint32_t> SimConfig::*>(&field->member)) {
        c.*(*l) = parse_uint_list(key, val);
    }
    return true;
}

uint32_t env_u32(uint32_t SimConfig::*member) {
    const ConfigField& field = *field_of(member);
    const char* value = std::getenv(field.env.name);
    if (value == nullptr || value[0] == '\0') return field.env.def;
    char* end = nullptr;
    const unsigned long parsed = std::strtoul(value, &end, 10);
    if (end == value || *end != '\0' || parsed > field.env.cap ||
        !passes(field.check, static_cast<uint32_t>(parsed))) {
        return field.env.def;
    }
    return static_cast<uint32_t>(parsed);
}

bool env_bool(bool SimConfig::*member) {
    const ConfigField& field = *field_of(member);
    const char* value = std::getenv(field.env.name);
    if (value != nullptr && std::strcmp(value, "0") == 0) return false;
    return field.env.def != 0;
}

std::string env_string(std::string SimConfig::*member) {
    const ConfigField& field = *field_of(member);
    const char* value = std::getenv(field.env.name);
    if (value != nullptr && std::strcmp(value, field.env.alt) == 0) return field.env.alt;
    return field.env.text_def;
}

std::string trim(const std::string& s) {
    size_t start = s.find_first_not_of(" \t\n\r");
    if (start == std::string::npos) return "";
    size_t end = s.find_last_not_of(" \t\n\r");
    return s.substr(start, end - start + 1);
}

}  // namespace

bool smem_fixed_mapping_env_default() { return env_bool(&SimConfig::shared_mem_fixed_mapping); }
uint32_t smem_banks_env_default() { return env_u32(&SimConfig::shared_mem_banks); }
uint32_t write_buffer_depth_env_default() { return env_u32(&SimConfig::write_buffer_depth); }
bool l1_banked_line_port_env_default() { return env_bool(&SimConfig::l1_banked_line_port); }
std::string l1_bank_map_env_default() { return env_string(&SimConfig::l1_bank_map); }
std::string l1_bank_packing_env_default() { return env_string(&SimConfig::l1_bank_packing); }
uint32_t num_ldst_units_env_default() { return env_u32(&SimConfig::num_ldst_units); }
uint32_t ideal_ldst_latency_env_default() {
    return env_u32(&SimConfig::ideal_ldst_latency_cycles);
}
uint32_t ideal_ldst_interval_env_default() {
    return env_u32(&SimConfig::ideal_ldst_interval_cycles);
}
uint32_t sim_threads_env_default() { return env_u32(&SimConfig::sim_threads); }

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
    for (const ConfigField& field : kFields) {
        check_field(*this, field);
        if (field.then != nullptr) field.then(*this);
    }
}

// Minimal line-based JSON reader: one flat "key": value pair per line.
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

        auto colon = line.find(':');
        if (colon == std::string::npos) continue;

        std::string key = trim(line.substr(0, colon));
        std::string val = trim(line.substr(colon + 1));
        if (key.size() >= 2 && key.front() == '"' && key.back() == '"') {
            key = key.substr(1, key.size() - 2);
        }
        if (!val.empty() && val.back() == ',') val.pop_back();
        val = trim(val);
        if (val.size() >= 2 && val.front() == '"' && val.back() == '"') {
            val = val.substr(1, val.size() - 2);
        }

        if (!assign(config, key, val, kKeyJson, "\"" + key + "\"")) {
            // A key outside the table is skipped when its value reads as a number.
            try {
                (void)std::stoul(val);
            } catch (const std::exception&) {
                throw std::invalid_argument(
                    "Invalid numeric value for \"" + key + "\": " + val);
            }
            continue;
        }
        fpga_named = fpga_named || key == "fpga_clock_mhz";
        dram_named = dram_named || key == "dram_clock_mhz";
    }

    config.apply_hbm_f2_clock_defaults(fpga_named, dram_named);
    return config;
}

void SimConfig::apply_hbm_f2_clock_defaults(bool fpga_named, bool dram_named) {
    if (memory_backend != "hbm_f2") return;
    if (!fpga_named) fpga_clock_mhz = 250.0;
    if (!dram_named) dram_clock_mhz = 900.0;
}

// Keys the table lacks belong to backend flags (perf_sim_backend) and are skipped.
void SimConfig::apply_cli_overrides(int argc, char* argv[]) {
    bool fpga_named = false;
    bool dram_named = false;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg.substr(0, 2) != "--") continue;

        auto eq = arg.find('=');
        if (eq == std::string::npos) {
            if (arg == "--trace") trace_enabled = true;
            else if (arg == "--trace-text") trace_enabled = true;
            else if (arg == "--functional-only") functional_only = true;
            continue;
        }

        std::string key = arg.substr(2, eq - 2);
        std::string val = arg.substr(eq + 1);
        std::replace(key.begin(), key.end(), '-', '_');

        if (!assign(*this, key, val, kKeyCli, "--" + key)) continue;
        fpga_named = fpga_named || key == "fpga_clock_mhz";
        dram_named = dram_named || key == "dram_clock_mhz";
    }
    apply_hbm_f2_clock_defaults(fpga_named, dram_named);
}

} // namespace gpu_sim
