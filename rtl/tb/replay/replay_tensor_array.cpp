// replay_tensor_array — L2 workload trace replay for rtl/core/tensor_array.sv.
//
// DUT boundary driven:   a_row_valid_q / a_row_data_q / a_row_slot_q,
//                        w_plane_q, stall.
// DUT boundary observed:  out_row_valid_q / out_row_idx_q / out_row_last_q /
//                        out_row_data_q.
//
// Where the numbers come from:
//   * The BEAT SCHEDULE is the trace's. Each TMMA's start is
//     S = C - (array_dim + L + rmw_pipeline_depth) from its completion cycle C,
//     L = array_in_stage + mac_pipeline_depth + sum_pipeline_depth, every term
//     read from the capture's CONFIG line. Activation beats occupy
//     [S+1, S+array_dim], which is tensor_array.sv's documented stream
//     contract.
//   * The WEIGHT PLANES follow the staging buffer's pair slots: TMMAs take the
//     slots round-robin in start order, and a slot's plane carries its tile
//     only on the tile's commit cycle, S + 1 + array_in_stage, the one cycle
//     the array may read it, and only when that cycle is not frozen. Every
//     plane carries fresh garbage on every other real cycle, so a read on any
//     other cycle or from any other slot diverges on the tile it corrupts.
//     Activation data and slot are garbage on every cycle without a beat.
//   * The OPERAND BYTES are the seeded generator's, un-permuted out of the
//     section 2.2 swizzled layout exactly as the staging buffer's fill write
//     does (spec section 4.6.1).
//   * The EXPECTED VALUES are execute_tmma_tile()'s raw product tile.
//   * The EXPECTED CYCLES are the trace's TMEM_WRITE cycles minus
//     rmw_pipeline_depth: the array commits an output row that far ahead of the
//     write-present record the capture reports.
//   * The FREEZE PATTERN is the trace's STALL stream, re-injected on the real
//     cycles it names.
//
// TMEMLD/TMEMZ never reach the array. They are skipped as stimulus, but their
// completions still consume schedule slots, so the surrounding TMMAs keep the
// cycle positions the capture recorded.
#include "Vtensor_array.h"
#include "verilated.h"

#include "boundary_trace.h"
#include "replay_schedule.h"
#include "replay_support.h"
#include "stall_pin.h"

#include <cstdint>
#include <iostream>
#include <map>
#include <random>
#include <sstream>
#include <utility>
#include <vector>

// tensor_array takes the §4.7 freeze as one replica per dot-product unit; every
// replica carries the same level, and all of them must be driven.
template <>
struct rtl_replay::StallReplicas<Vtensor_array> {
    static constexpr int kBits = rtl_replay::kTensorArrayStallReplicas;
};

namespace {

using namespace rtl_replay;

constexpr int DIM = static_cast<int>(gpu_sim::TENSOR_ARRAY_DIM);
// tensor_pkg::TENSOR_STAGE_PAIR_SLOTS, the built DUT's SLOTS.
constexpr int SLOTS = 2;

using Row8 = std::array<int8_t, gpu_sim::TENSOR_ARRAY_DIM>;

struct BeatIn {
    bool a_valid = false;
    Row8 a_row{};
    int slot = 0;
};

struct RowOut {
    int idx = 0;
    bool last = false;
    std::array<int32_t, gpu_sim::TENSOR_ARRAY_DIM> data{};
};

template <class Port>
void pack_plane(const Tile8& tile, int slot, Port& port) {
    for (int k = 0; k < DIM; k++) {
        for (int w = 0; w < 4; w++) {
            uint32_t word = 0;
            for (int b = 0; b < 4; b++) {
                word |= static_cast<uint32_t>(
                            static_cast<uint8_t>(tile[k][w * 4 + b]))
                        << (8 * b);
            }
            port[(slot * DIM + k) * 4 + w] = word;
        }
    }
}

void pack_row(const Row8& row, VlWide<4>& port) {
    for (int w = 0; w < 4; w++) {
        uint32_t word = 0;
        for (int b = 0; b < 4; b++) {
            word |= static_cast<uint32_t>(static_cast<uint8_t>(row[w * 4 + b]))
                    << (8 * b);
        }
        port[w] = word;
    }
}

Tile8 garbage_tile(std::mt19937& rng) {
    Tile8 tile;
    for (auto& row : tile) {
        for (auto& v : row) {
            v = static_cast<int8_t>(rng());
        }
    }
    return tile;
}

std::string hex_row(const std::array<int32_t, gpu_sim::TENSOR_ARRAY_DIM>& row) {
    std::ostringstream out;
    out << std::hex;
    for (int j = 0; j < DIM; j++) {
        out << (j == 0 ? "" : ",") << static_cast<uint32_t>(row[j]);
    }
    return out.str();
}

} // namespace

int main(int argc, char** argv) {
    Verilated::commandArgs(argc, argv);
    ReplayOptions options;
    BoundaryTrace trace;
    std::vector<ReplayOp> ops;
    try {
        options = parse_replay_options(
            argc, argv,
            "replay_tensor_array: drives a captured TENSOR workload trace into "
            "rtl/core/tensor_array.sv and compares every output row.");
        trace = parse_boundary_trace(options.trace_path);
        ops = build_replay_ops(trace, options.seed, options.max_records);
    } catch (const std::exception& error) {
        std::cerr << "replay_tensor_array: " << error.what() << "\n";
        return 2;
    }

    const TraceConfig& config = trace.config;
    if (config.array_dim != gpu_sim::TENSOR_ARRAY_DIM) {
        std::cerr << "replay_tensor_array: trace array_dim=" << config.array_dim
                  << " does not match the built DUT (" << DIM << ")\n";
        return 2;
    }

    // ---- build the per-logical-cycle stimulus and expectation maps --------
    std::map<uint64_t, BeatIn> inputs;
    std::map<uint64_t, RowOut> expected;
    // Logical commit cycle -> the slot read there and the tile it carries.
    std::map<uint64_t, std::pair<int, Tile8>> commits;
    int next_slot = 0;
    bool mutated_operand = false;
    bool shifted_beats = false;

    for (const ReplayOp& op : ops) {
        if (op.type != TraceOpType::TMMA) {
            continue;
        }
        if (op.tmma_start < trace.anchor_logical) {
            std::cerr << "replay_tensor_array: a TMMA starts before the trace "
                         "anchor -- the capture begins mid-op\n";
            return 2;
        }
        const int slot = next_slot;
        next_slot = (next_slot + 1) % SLOTS;
        uint64_t beat0 = op.tmma_start + 1;
        if (options.mutation == Mutation::BEAT_SHIFT && !shifted_beats) {
            // One cycle of activation-beat skew, values untouched: the timing
            // half of the mutation gate.
            beat0 += 1;
            shifted_beats = true;
        }
        for (int i = 0; i < DIM; i++) {
            BeatIn& beat = inputs[beat0 + static_cast<uint64_t>(i)];
            beat.a_valid = true;
            beat.a_row = op.a_tile[i];
            beat.slot = slot;
        }
        Tile8 weights = op.b_tile;
        if (options.mutation == Mutation::OPERAND_BIT && !mutated_operand) {
            // One flipped bit in one driven weight byte, timing untouched: the
            // value half of the mutation gate.
            weights[0][0] ^= int8_t{1};
            mutated_operand = true;
        }
        commits[op.tmma_start + 1 + config.array_in_stage] = {slot, weights};
        // The array commits an output row rmw_pipeline_depth cycles before the
        // capture's write-present record for that row: the row exits the array,
        // its old value's TMEM read is presented on that same cycle, and the
        // accumulated write lands R cycles later.
        for (size_t k = 0; k < op.writes.size(); k++) {
            RowOut& row =
                expected[op.writes[k].cycle - config.rmw_pipeline_depth];
            row.idx = static_cast<int>(k);
            row.last = op.writes[k].last;
            row.data = op.product[k];
        }
    }

    // Only TMMA reaches the array, so a slice of the corpus that happens to
    // hold none would report a clean pass having checked nothing. That is the
    // one result a comparison harness must never produce, so it is a refusal
    // rather than a pass -- including when it is a --max-records truncation
    // that clipped every TMMA away.
    if (expected.empty()) {
        std::cerr << "replay_tensor_array: this trace slice contains no TMMA, "
                     "so there is nothing to drive into the array\n";
        return 2;
    }
    // A requested mutation that found nothing to perturb would leave the
    // replay unmodified, and a clean pass would then read as "the gate ran and
    // the DUT survived it" when the gate never ran at all.
    if ((options.mutation == Mutation::OPERAND_BIT && !mutated_operand) ||
        (options.mutation == Mutation::BEAT_SHIFT && !shifted_beats)) {
        std::cerr << "replay_tensor_array: the requested mutation needs at "
                     "least one TMMA in the trace; this one has none\n";
        return 2;
    }

    // ---- run ---------------------------------------------------------------
    ReplayTimeBase timebase(trace.anchor_real, trace.anchor_logical,
                            trace.stalls);
    const uint64_t last_logical =
        last_logical_cycle(ops, 4) - config.rmw_pipeline_depth;
    const uint64_t real_end = timebase.real_end_for(last_logical);

    Vtensor_array dut;
    dut.rst_n = 0;
    rtl_replay::drive_stall(dut, false);
    dut.a_row_valid_q = 0;
    dut.a_row_slot_q = 0;
    pack_row(Row8{}, dut.a_row_data_q);
    for (int slot = 0; slot < SLOTS; slot++) pack_plane(Tile8{}, slot, dut.w_plane_q);
    for (int i = 0; i < 2; i++) {
        dut.clk = 0;
        dut.eval();
        dut.clk = 1;
        dut.eval();
    }
    dut.rst_n = 1;

    uint64_t logical = trace.anchor_logical;
    std::mt19937 junk(options.seed ^ 0x6A6B5EEDu);
    uint8_t held_valid = 0;
    uint8_t held_idx = 0;
    uint8_t held_last = 0;
    std::array<int32_t, gpu_sim::TENSOR_ARRAY_DIM> held_data{};

    for (uint64_t real = trace.anchor_real; real < real_end; real++) {
        const bool freeze = timebase.frozen(real);

        // Inputs for `logical`. A frozen cycle re-presents the beat unchanged --
        // the producer freezes on the same wire the DUT does -- while every
        // plane carries garbage unless this is an unfrozen commit cycle.
        const auto beat = inputs.find(logical);
        const BeatIn in = beat != inputs.end() ? beat->second : BeatIn{};
        dut.a_row_valid_q = in.a_valid ? 1 : 0;
        if (in.a_valid) {
            dut.a_row_slot_q = static_cast<uint8_t>(in.slot);
            pack_row(in.a_row, dut.a_row_data_q);
        } else {
            dut.a_row_slot_q = static_cast<uint8_t>(junk() % SLOTS);
            pack_row(garbage_tile(junk)[0], dut.a_row_data_q);
        }
        const auto commit = freeze ? commits.end() : commits.find(logical);
        for (int slot = 0; slot < SLOTS; slot++) {
            const bool live = commit != commits.end() && commit->second.first == slot;
            pack_plane(live ? commit->second.second : garbage_tile(junk), slot,
                       dut.w_plane_q);
        }
        rtl_replay::drive_stall(dut, freeze);

        dut.clk = 0;
        dut.eval();
        dut.clk = 1;
        dut.eval();

        const uint8_t now_valid = dut.out_row_valid_q;
        const uint8_t now_idx = dut.out_row_idx_q;
        const uint8_t now_last = dut.out_row_last_q;
        const std::array<int32_t, gpu_sim::TENSOR_ARRAY_DIM> now_data =
            unpack_array_out_row(&dut.out_row_data_q[0]);

        if (freeze) {
            // A frozen cycle must hold every committed output.
            if (now_valid != held_valid || now_idx != held_idx ||
                now_last != held_last || now_data != held_data) {
                return report_divergence(
                    {real, logical, "out_row_* (frozen cycle must hold)",
                     "held", "changed"});
            }
            continue;
        }

        logical++;
        const auto want = expected.find(logical);
        if (want == expected.end()) {
            if (now_valid != 0) {
                std::ostringstream got;
                got << "valid,idx=" << static_cast<int>(now_idx);
                return report_divergence(
                    {real, logical, "out_row_valid_q", "0", got.str()});
            }
        } else {
            if (now_valid == 0) {
                return report_divergence(
                    {real, logical, "out_row_valid_q", "1", "0"});
            }
            if (static_cast<int>(now_idx) != want->second.idx) {
                return report_divergence(
                    {real, logical, "out_row_idx_q",
                     std::to_string(want->second.idx),
                     std::to_string(static_cast<int>(now_idx))});
            }
            if ((now_last != 0) != want->second.last) {
                return report_divergence(
                    {real, logical, "out_row_last_q",
                     want->second.last ? "1" : "0",
                     now_last != 0 ? "1" : "0"});
            }
            for (int j = 0; j < DIM; j++) {
                if (now_data[j] != want->second.data[j]) {
                    // The whole row is reported, not just the failing lane: a
                    // one-lane difference and a whole-row difference are
                    // different bugs, and the report should say which it is.
                    return report_divergence(
                        {real, logical, "out_row_data_q[" + std::to_string(j) + "]",
                         hex_row(want->second.data), hex_row(now_data)});
                }
            }
        }
        held_valid = now_valid;
        held_idx = now_idx;
        held_last = now_last;
        held_data = now_data;
    }

    size_t tmma_count = 0;
    for (const ReplayOp& op : ops) {
        if (op.type == TraceOpType::TMMA) tmma_count++;
    }
    std::cout << "REPLAY tensor_array PASS trace=" << options.trace_path
              << " ops=" << ops.size() << " tmma=" << tmma_count
              << " output_rows=" << expected.size()
              << " logical_cycles=" << (logical - trace.anchor_logical)
              << " stalls=" << trace.stalls.size() << "\n";
    return 0;
}
