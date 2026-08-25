// lockstep_tensor_array — random lockstep cosim for rtl/core/tensor_array.sv
// (ladder rung L3, rtl/CLAUDE.md).
//
// Reference: a CYCLE-STEPPED restatement of the unit's documented boundary
// contract -- weight runs of exactly array_dim beats, an activation run
// starting exactly one cycle after its weight run's first beat, an output row
// committed exactly 2*array_dim + mac_pipeline_depth cycles after its
// activation row entered, and every register held across a frozen cycle. It is
// a state machine (beat counters, a tile pairing queue, a validity shift
// register), not a schedule table, which is what makes it a second
// implementation of the contract rather than a second copy of the stimulus.
// Tile VALUES come from the sim oracle execute_tmma_tile() over operands the
// seeded address-keyed generator supplies, exactly as the L2 replay does.
//
// What this pins that tb_tensor_array.cpp does not: the CROSS PRODUCT of
// schedule jitter and stall coincidence. The directed TB sweeps 200 randomly
// spaced tiles with no stalls, and separately sweeps 8 abutting tiles under a
// flat 30% per-cycle freeze; neither run puts a multi-cycle freeze on a
// randomly jittered schedule, and nothing there aims a freeze AT a schedule
// event. Here every jitter profile is crossed with every stall profile,
// including bursts long enough to straddle the whole MAC pipeline, and the
// stall storm is told which cycles are schedule events (weight-run start,
// activation-run start, run end, first and last output row of a tile) so those
// coincidences are covered by construction instead of by luck.
#include "Vtensor_array.h"
#include "verilated.h"

#include "lockstep_harness.h"
#include "lockstep_storms.h"
#include "lockstep_support.h"

#include "replay_support.h"
#include "stall_pin.h"

#include "gpu_sim/functional/alu.h"
#include "gpu_sim/types.h"

#include <array>
#include <cstdint>
#include <deque>
#include <functional>
#include <iostream>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

// tensor_array takes the §4.7 freeze as one replica per PE row; every replica
// carries the same level, and all of them must be driven.
template <>
struct rtl_replay::StallReplicas<Vtensor_array> {
    static constexpr int kBits = rtl_replay::kTensorArrayStallReplicas;
};

namespace {

using namespace rtl_lockstep;
using rtl_replay::Tile32;
using rtl_replay::Tile8;

constexpr int DIM = static_cast<int>(gpu_sim::TENSOR_ARRAY_DIM);
// tensor_pe.sv's 3-stage MAC pipeline and the beat-bus input register at the
// array's own edge; LAT is activation-row entry AT THE PORT to output-row
// commit (tensor_array.sv's header).
constexpr int MAC_PIPE = 3;
constexpr int IN_STAGE = 1;
constexpr int LAT = 2 * DIM + MAC_PIPE + IN_STAGE;

using Row8 = std::array<int8_t, gpu_sim::TENSOR_ARRAY_DIM>;

struct ArrayInputs {
    bool w_valid = false;
    Row8 w_row{};
    bool a_valid = false;
    Row8 a_row{};
};

// ---------------------------------------------------------------------------
// The reference side.
class TensorArrayReference {
public:
    struct Output {
        bool valid = false;
        uint32_t idx = 0;
        bool last = false;
        std::array<int32_t, gpu_sim::TENSOR_ARRAY_DIM> data{};
    };

    // One LOGICAL cycle. Returns what the unit's registered outputs hold after
    // this cycle's edge.
    Output step(const ArrayInputs& in) {
        Slot entry;

        if (in.w_valid) {
            if (w_count_ == 0) {
                w_tile_ = next_tile_++;
                weights_[w_tile_] = Tile8{};
                unpaired_.push_back(w_tile_);
            }
            weights_[w_tile_][w_count_] = in.w_row;
            w_count_ = (w_count_ + 1) % DIM;
        }

        if (in.a_valid) {
            if (a_count_ == 0) {
                // An activation run starts exactly one cycle after its weight
                // run's first beat, so it pairs with the oldest weight run not
                // yet claimed. A run with nothing to pair with is a stimulus
                // that the unit's driver contract forbids.
                if (unpaired_.empty()) {
                    throw std::logic_error(
                        "tensor_array reference: an activation run started with "
                        "no unpaired weight run -- illegal stimulus");
                }
                a_tile_ = unpaired_.front();
                unpaired_.pop_front();
            }
            activations_[a_count_] = in.a_row;
            entry.valid = true;
            entry.tile = a_tile_;
            entry.row = a_count_;
            if (a_count_ == DIM - 1) {
                // The tile is complete a full 19 cycles before its first output
                // row is due, which is what lets the oracle be consulted here
                // rather than at commit.
                products_[a_tile_] =
                    gpu_sim::execute_tmma_tile(activations_, weights_[a_tile_]);
                weights_.erase(a_tile_);
            }
            a_count_ = (a_count_ + 1) % DIM;
        }

        for (int i = LAT - 1; i > 0; --i) {
            pipe_[i] = pipe_[i - 1];
        }
        pipe_[0] = entry;

        Output out;
        const Slot& committed = pipe_[LAT - 1];
        if (committed.valid) {
            const auto product = products_.find(committed.tile);
            if (product == products_.end()) {
                throw std::logic_error(
                    "tensor_array reference: an output row committed for a tile "
                    "whose operands never completed");
            }
            out.valid = true;
            out.idx = committed.row;
            out.last = committed.row == DIM - 1;
            out.data = product->second[committed.row];
            if (out.last) {
                products_.erase(product);
            }
        }
        return out;
    }

private:
    struct Slot {
        bool valid = false;
        uint64_t tile = 0;
        uint32_t row = 0;
    };

    uint32_t w_count_ = 0;
    uint32_t a_count_ = 0;
    uint64_t next_tile_ = 0;
    uint64_t w_tile_ = 0;
    uint64_t a_tile_ = 0;
    std::deque<uint64_t> unpaired_;
    std::unordered_map<uint64_t, Tile8> weights_;
    std::unordered_map<uint64_t, Tile32> products_;
    Tile8 activations_{};
    std::array<Slot, LAT> pipe_{};
};

// ---------------------------------------------------------------------------
// Port wiring.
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

// ---------------------------------------------------------------------------
// One point of the jitter x stall sweep.
struct Scenario {
    std::string name;
    ArrivalStormConfig arrivals;
    StallStormConfig stalls;
    bool freezes = false;
    size_t tiles = 0;
};

std::vector<Scenario> build_scenarios(size_t tiles) {
    struct Jitter {
        const char* name;
        double back_to_back;
        uint32_t max_jitter;
    };
    // Abutting is the array's steady state; the jittered profiles re-anchor
    // each tile's timing and open gaps the double buffer has to survive idle.
    const Jitter jitters[] = {{"abut", 1.0, 0},
                              {"light-jitter", 0.7, 6},
                              {"heavy-jitter", 0.25, 40}};

    struct Stalls {
        const char* name;
        StallStormConfig config;
        bool freezes;
    };
    const Stalls stalls[] = {
        {"no-stall", StallStormConfig{}, false},
        {"sparse-stall", StallStormConfig{0.08, 0.30, 1, 2}, true},
        // Dense enough that a tile's 16-beat run is routinely spread over 25+
        // real cycles.
        {"dense-stall", StallStormConfig{0.40, 0.75, 1, 4}, true},
        // Bursts longer than the MAC pipeline: a single freeze straddles the
        // skew triangle, the PE grid, and the de-skew triangle at once.
        {"burst-stall", StallStormConfig{0.04, 0.90, 5, 12}, true}};

    std::vector<Scenario> scenarios;
    for (const Jitter& jitter : jitters) {
        for (const Stalls& stall : stalls) {
            Scenario scenario;
            scenario.name = std::string(jitter.name) + "/" + stall.name;
            scenario.arrivals.num_warps = 4;
            scenario.arrivals.back_to_back = jitter.back_to_back;
            scenario.arrivals.max_jitter = jitter.max_jitter;
            scenario.stalls = stall.config;
            scenario.freezes = stall.freezes;
            scenario.tiles = tiles;
            scenarios.push_back(std::move(scenario));
        }
    }
    return scenarios;
}

struct ScenarioResult {
    std::optional<Divergence> divergence;
    uint64_t logical = 0;
    uint64_t real = 0;
    uint64_t comparisons = 0;
    uint64_t frozen = 0;
    bool mutation_fired = false;
};

ScenarioResult run_scenario(const Scenario& scenario, uint32_t seed,
                            Mutation mutation) {
    // The array's stream contract: consecutive weight runs may abut but never
    // overlap, so an arrival starts no sooner than array_dim cycles after its
    // predecessor. That rule IS the legality model -- the storm cannot emit a
    // schedule that violates it.
    ArrivalStorm storm(scenario.arrivals,
                       [](const Arrival* previous, ArrivalKind) -> uint64_t {
                           return previous == nullptr
                                      ? 0
                                      : previous->start_cycle + DIM;
                       },
                       seed ^ 0x51A2C0DEu);
    const std::vector<Arrival> arrivals = storm.generate(scenario.tiles);

    std::map<uint64_t, ArrayInputs> beats;
    std::unordered_set<uint64_t> events;
    for (const Arrival& arrival : arrivals) {
        const Tile8 a = rtl_replay::generated_tile(seed, arrival.a_base);
        const Tile8 b = rtl_replay::generated_tile(seed, arrival.b_base);
        for (int k = 0; k < DIM; k++) {
            ArrayInputs& beat = beats[arrival.start_cycle + k];
            beat.w_valid = true;
            beat.w_row = b[k];
        }
        for (int i = 0; i < DIM; i++) {
            ArrayInputs& beat = beats[arrival.start_cycle + 1 + i];
            beat.a_valid = true;
            beat.a_row = a[i];
        }
        // The cycles whose coincidence with a freeze is worth guaranteeing.
        events.insert(arrival.start_cycle);
        events.insert(arrival.start_cycle + 1);
        events.insert(arrival.start_cycle + DIM - 1);
        events.insert(arrival.start_cycle + DIM);
        events.insert(arrival.start_cycle + 1 + LAT);
        events.insert(arrival.start_cycle + DIM + LAT);
    }
    const uint64_t last_logical =
        arrivals.back().start_cycle + DIM + LAT + 8;

    StallStorm stalls;
    if (scenario.freezes) {
        stalls = StallStorm(scenario.stalls, seed ^ 0xB0FFEDu);
    }
    TensorArrayReference reference;

    using Harness = LockstepHarness<Vtensor_array, ArrayInputs>;
    Harness::Config config;
    config.registered_names = {"out_row_valid_q", "out_row_idx_q",
                               "out_row_last_q", "out_row_data_q"};
    config.seed = seed;
    config.mutation = mutation;

    Harness::Callbacks callbacks;
    callbacks.stimulus = [&](std::mt19937&, uint64_t logical) {
        if (events.count(logical) != 0) {
            stalls.mark_event();
        }
        const auto beat = beats.find(logical);
        return beat != beats.end() ? beat->second : ArrayInputs{};
    };
    callbacks.drive = [](Vtensor_array& dut, const ArrayInputs& in) {
        dut.w_row_valid_q = in.w_valid ? 1 : 0;
        dut.a_row_valid_q = in.a_valid ? 1 : 0;
        pack_row(in.w_row, dut.w_row_data_q);
        pack_row(in.a_row, dut.a_row_data_q);
    };
    callbacks.reference = [&](const ArrayInputs& in, Sample&, Sample& expect) {
        const TensorArrayReference::Output out = reference.step(in);
        expect[0] = SignalValue::flag(out.valid);
        if (out.valid) {
            expect[1] = SignalValue::scalar(out.idx);
            expect[2] = SignalValue::flag(out.last);
            expect[3] = SignalValue::words32(out.data.data(), DIM);
        } else {
            // The index/last/data pipes are no-reset registers qualified by
            // out_row_valid_q (tensor_array.sv): nothing in the contract says
            // what they carry while it is low, so the reference declines to
            // predict them rather than inventing a value.
            expect[1] = SignalValue::dont_care();
            expect[2] = SignalValue::dont_care();
            expect[3] = SignalValue::dont_care();
        }
    };
    callbacks.sample_registered = [](const Vtensor_array& dut, Sample& got) {
        got[0] = SignalValue::flag(dut.out_row_valid_q != 0);
        got[1] = SignalValue::scalar(dut.out_row_idx_q);
        got[2] = SignalValue::flag(dut.out_row_last_q != 0);
        const std::array<int32_t, gpu_sim::TENSOR_ARRAY_DIM> row =
            rtl_replay::unpack_array_out_row(&dut.out_row_data_q[0]);
        got[3] = SignalValue::words32(row.data(), DIM);
    };
    callbacks.active = [](const ArrayInputs& in) {
        return in.w_valid || in.a_valid;
    };

    Harness harness(config, callbacks, stalls);
    ScenarioResult result;
    result.divergence = harness.run(last_logical);
    result.logical = harness.logical_cycle();
    result.real = harness.real_cycle();
    result.comparisons = harness.comparisons();
    result.frozen = stalls.frozen_cycles();
    result.mutation_fired = harness.mutation_fired();
    stalls.self_check();
    return result;
}

} // namespace

int main(int argc, char** argv) {
    Verilated::commandArgs(argc, argv);
    LockstepOptions options;
    try {
        options = parse_lockstep_options(
            argc, argv,
            "lockstep_tensor_array: drives constrained-random legal TMMA "
            "streams into rtl/core/tensor_array.sv and a cycle-stepped "
            "reference side, comparing every declared output every cycle.");
    } catch (const std::exception& error) {
        std::cerr << "lockstep_tensor_array: " << error.what() << "\n";
        return 2;
    }

    const uint64_t iterations = options.iterations != 0 ? options.iterations : 2;
    const std::vector<Scenario> scenarios = build_scenarios(48);

    uint64_t logical = 0;
    uint64_t real = 0;
    uint64_t comparisons = 0;
    uint64_t frozen = 0;
    bool mutation_fired = false;

    for (uint64_t iteration = 0; iteration < iterations; ++iteration) {
        for (const Scenario& scenario : scenarios) {
            const uint32_t seed = options.seed +
                                  static_cast<uint32_t>(iteration * 0x9E3779B9u) +
                                  static_cast<uint32_t>(
                                      std::hash<std::string>{}(scenario.name));
            ScenarioResult result;
            try {
                result = run_scenario(scenario, seed, options.mutation);
            } catch (const std::exception& error) {
                std::cerr << "lockstep_tensor_array: scenario " << scenario.name
                          << " seed 0x" << std::hex << seed << std::dec << ": "
                          << error.what() << "\n";
                return 2;
            }
            logical += result.logical;
            real += result.real;
            comparisons += result.comparisons;
            frozen += result.frozen;
            mutation_fired = mutation_fired || result.mutation_fired;
            if (result.divergence.has_value()) {
                std::cout << "SCENARIO " << scenario.name << " seed=0x"
                          << std::hex << seed << std::dec << "\n";
                return report_divergence(*result.divergence);
            }
        }
    }

    if (options.mutation != Mutation::NONE && !mutation_fired) {
        std::cerr << "lockstep_tensor_array: --mutate="
                  << mutation_name(options.mutation)
                  << " never found a cycle to perturb; the gate did not run\n";
        return 2;
    }

    std::cout << "LOCKSTEP tensor_array PASS seed=0x" << std::hex << options.seed
              << std::dec << " iterations=" << iterations
              << " scenarios=" << scenarios.size()
              << " logical_cycles=" << logical << " real_cycles=" << real
              << " frozen_cycles=" << frozen
              << " signal_comparisons=" << comparisons << "\n";
    return 0;
}
