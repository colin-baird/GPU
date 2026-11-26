// lockstep_tensor_array — random lockstep cosim for rtl/core/tensor_array.sv
// (ladder rung L3, rtl/CLAUDE.md).
//
// Reference: a CYCLE-STEPPED restatement of the unit's documented boundary
// contract -- activation runs of exactly array_dim beats carrying their tile's
// pair slot, the slot's weight plane read on the run's weight-commit cycle
// alone (IN_STAGE cycles after row 0's beat), an output row committed exactly
// TENSOR_ARRAY_LAT cycles after its activation row entered, and every register
// held across a frozen cycle. It is a state machine (a beat counter, a commit
// countdown, a validity shift register), not a schedule table, which is what
// makes it a second implementation of the contract rather than a second copy of
// the stimulus.
// Tile VALUES come from the sim oracle execute_tmma_tile() over operands the
// seeded address-keyed generator supplies, exactly as the L2 replay does.
//
// What this pins that tb_tensor_array.cpp does not: the CROSS PRODUCT of
// schedule jitter and stall coincidence. The directed TB sweeps 200 randomly
// spaced tiles with no stalls, and aims its freezes at the schedule events of a
// few fixed schedules; none of its runs puts a multi-cycle freeze storm on a
// randomly jittered schedule. Here every jitter profile is crossed with every
// stall profile, including bursts long enough to straddle the whole array
// pipeline, and the stall storm is told which cycles are schedule events (run
// start, weight commit, run end, first and last output row of a tile) so those
// coincidences are covered by construction instead of by luck. Every weight plane carries
// fresh garbage on every real cycle except a run's UNFROZEN commit cycle, where
// only the run's own slot carries its tile, so a plane read on any other cycle
// or from any other slot diverges at once rather than only at an abutting seam.
// Activation data and slot are garbage on every cycle without a beat.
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
#include <functional>
#include <iostream>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

// tensor_array takes the §4.7 freeze as one replica per dot-product unit; every
// replica carries the same level, and all of them must be driven.
template <>
struct rtl_replay::StallReplicas<Vtensor_array> {
    static constexpr int kBits = rtl_replay::kTensorArrayStallReplicas;
};

namespace {

using namespace rtl_lockstep;
using rtl_replay::Tile32;
using rtl_replay::Tile8;

constexpr int DIM = static_cast<int>(gpu_sim::TENSOR_ARRAY_DIM);
// tensor_pkg's input stage, MAC pipe (prim_mult8_s_p3) and adder-tree ranks;
// LAT is activation-row entry AT THE PORT to output-row commit
// (tensor_array.sv's header).
constexpr int IN_STAGE = 1;
constexpr int MAC_PIPE = 3;
constexpr int SUM_PIPE = 2;
constexpr int LAT = IN_STAGE + MAC_PIPE + SUM_PIPE;
// tensor_pkg::TENSOR_STAGE_PAIR_SLOTS, the built DUT's SLOTS.
constexpr int SLOTS = 2;

using Row8 = std::array<int8_t, gpu_sim::TENSOR_ARRAY_DIM>;

struct ArrayInputs {
    bool a_valid = false;
    Row8 a_row{};
    int a_slot = 0;
    std::array<Tile8, SLOTS> planes{};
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

        // The weight commit: IN_STAGE cycles after row 0's beat, the run's
        // slot's plane is captured whole. It is read on no other cycle.
        if (commit_in_ > 0 && --commit_in_ == 0) {
            weights_[a_tile_] = in.planes[commit_slot_];
        }

        if (in.a_valid) {
            if (a_count_ == 0) {
                a_tile_ = next_tile_++;
                commit_slot_ = in.a_slot;
                commit_in_ = IN_STAGE;
            } else if (in.a_slot != commit_slot_) {
                throw std::logic_error(
                    "tensor_array reference: a_row_slot_q changed inside a run "
                    "-- illegal stimulus");
            }
            activations_[a_tile_][a_count_] = in.a_row;
            entry.valid = true;
            entry.tile = a_tile_;
            entry.row = a_count_;
            a_count_ = (a_count_ + 1) % DIM;
        }

        for (int i = LAT - 1; i > 0; --i) {
            pipe_[i] = pipe_[i - 1];
        }
        pipe_[0] = entry;

        Output out;
        const Slot& committed = pipe_[LAT - 1];
        if (committed.valid) {
            // Row i's output is due L cycles after its beat, before the tile's
            // later rows have arrived, so the oracle runs per row over the rows
            // seen so far (rows are independent) and the committed weights.
            const auto weights = weights_.find(committed.tile);
            if (weights == weights_.end()) {
                throw std::logic_error(
                    "tensor_array reference: an output row committed for a tile "
                    "whose weights were never committed");
            }
            const Tile32 product = gpu_sim::execute_tmma_tile(
                activations_[committed.tile], weights->second);
            out.valid = true;
            out.idx = committed.row;
            out.last = committed.row == DIM - 1;
            out.data = product[committed.row];
            if (out.last) {
                weights_.erase(weights);
                activations_.erase(committed.tile);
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

    uint32_t a_count_ = 0;
    uint64_t next_tile_ = 0;
    uint64_t a_tile_ = 0;
    int commit_slot_ = 0;
    int commit_in_ = 0;
    std::unordered_map<uint64_t, Tile8> weights_;
    std::unordered_map<uint64_t, Tile8> activations_;
    std::array<Slot, LAT> pipe_{};
};

// ---------------------------------------------------------------------------
// Port wiring.
template <class Port>
void pack_planes(const std::array<Tile8, SLOTS>& planes, Port& port) {
    for (int s = 0; s < SLOTS; s++) {
        for (int k = 0; k < DIM; k++) {
            for (int w = 0; w < 4; w++) {
                uint32_t word = 0;
                for (int b = 0; b < 4; b++) {
                    word |= static_cast<uint32_t>(
                                static_cast<uint8_t>(planes[s][k][w * 4 + b]))
                            << (8 * b);
                }
                port[(s * DIM + k) * 4 + w] = word;
            }
        }
    }
}

Row8 garbage_row(std::mt19937& rng) {
    Row8 row;
    for (auto& v : row) {
        v = static_cast<int8_t>(rng());
    }
    return row;
}

Tile8 garbage_tile(std::mt19937& rng) {
    Tile8 tile;
    for (auto& row : tile) {
        row = garbage_row(rng);
    }
    return tile;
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
    // each tile's timing and open gaps the stationary weights have to survive
    // idle.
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
        // Bursts longer than the array pipeline: a single freeze straddles the
        // input stage, the multipliers and the adder trees at once.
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
    // The array's stream contract: consecutive activation runs may abut but
    // never overlap, so an arrival starts no sooner than array_dim cycles after
    // its predecessor. That rule IS the legality model -- the storm cannot emit
    // a schedule that violates it.
    ArrivalStorm storm(scenario.arrivals,
                       [](const Arrival* previous, ArrivalKind) -> uint64_t {
                           return previous == nullptr
                                      ? 0
                                      : previous->start_cycle + DIM;
                       },
                       seed ^ 0x51A2C0DEu);
    const std::vector<Arrival> arrivals = storm.generate(scenario.tiles);

    // An arrival at S puts its activation beats on [S+1, S+DIM] and its slot's
    // plane is read at S+1+IN_STAGE, the only logical cycle that plane carries
    // the tile. Slots go round-robin.
    std::map<uint64_t, ArrayInputs> beats;
    std::map<uint64_t, std::pair<int, Tile8>> commits;
    std::unordered_set<uint64_t> events;
    int next_slot = 0;
    for (const Arrival& arrival : arrivals) {
        const Tile8 a = rtl_replay::generated_tile(seed, arrival.a_base);
        const Tile8 b = rtl_replay::generated_tile(seed, arrival.b_base);
        const int slot = next_slot;
        next_slot = (next_slot + 1) % SLOTS;
        for (int i = 0; i < DIM; i++) {
            ArrayInputs& beat = beats[arrival.start_cycle + 1 + i];
            beat.a_valid = true;
            beat.a_row = a[i];
            beat.a_slot = slot;
        }
        const uint64_t commit = arrival.start_cycle + 1 + IN_STAGE;
        commits[commit] = {slot, b};
        // The cycles whose coincidence with a freeze is worth guaranteeing.
        events.insert(arrival.start_cycle + 1);
        events.insert(commit);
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
    callbacks.stimulus = [&](std::mt19937& rng, uint64_t logical) {
        if (events.count(logical) != 0) {
            stalls.mark_event();
        }
        const auto beat = beats.find(logical);
        ArrayInputs in = beat != beats.end() ? beat->second : ArrayInputs{};
        if (!in.a_valid) {
            in.a_row = garbage_row(rng);
            in.a_slot = static_cast<int>(rng() % SLOTS);
        }
        for (Tile8& plane : in.planes) {
            plane = garbage_tile(rng);
        }
        const auto commit = commits.find(logical);
        if (commit != commits.end()) {
            in.planes[commit->second.first] = commit->second.second;
        }
        return in;
    };
    // The harness decides the freeze before it drives a real cycle, so a step in
    // the storm's frozen-cycle count since the previous drive marks this real
    // cycle frozen; its planes are then re-drawn, the commit tile included.
    std::mt19937 junk(seed ^ 0x6A6B5EEDu);
    uint64_t frozen_seen = 0;
    callbacks.drive = [&](Vtensor_array& dut, const ArrayInputs& in) {
        const bool frozen = stalls.frozen_cycles() != frozen_seen;
        frozen_seen = stalls.frozen_cycles();
        dut.a_row_valid_q = in.a_valid ? 1 : 0;
        dut.a_row_slot_q = static_cast<uint8_t>(in.a_slot);
        pack_row(in.a_row, dut.a_row_data_q);
        if (frozen) {
            std::array<Tile8, SLOTS> planes;
            for (Tile8& plane : planes) {
                plane = garbage_tile(junk);
            }
            pack_planes(planes, dut.w_plane_q);
        } else {
            pack_planes(in.planes, dut.w_plane_q);
        }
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
    callbacks.active = [](const ArrayInputs& in) { return in.a_valid; };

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
