// lockstep_tensor_mem — random lockstep cosim for rtl/core/tensor_mem.sv
// (ladder rung L3, rtl/CLAUDE.md).
//
// Reference: the sim's FunctionalTensorMemory for architectural state (wrapping
// INT32 accumulate, full-row overwrite, out-of-range clamp) wrapped in a
// cycle-stepped model of the unit's PRESENTED-WRITE timing -- an accumulate
// beat's write and completion at TMEM_RMW_PIPE accepted cycles, an overwrite at
// one, TMEMRD data at two after its grant, and the 256-cycle zero sweep.
//
// The legality model is the driver contract in tensor_mem.sv's header, and it
// lives in the generator: no overwrite while an accumulate RMW is in flight, no
// traffic during the sweep, no TMEMRD of a row with a write in flight, and a
// denied request held stable until accepted.
//
// THE READ-PARITY DISCIPLINE is what this TB exists for. Spec section 4.3's
// issue gate holds a TMEMRD out of issue when an in-flight TMMA drain's
// accumulate read will own that row parity, so in an integrated machine
// `rd_stall` never fires. The gate itself is the scheduler's, not this unit's,
// so it is MODELLED here: the generator admits a TMEMRD only on cycles the gate
// would have admitted it (clamp-blind, exactly as the gate is), and the
// reference then asserts a standing invariant -- gate-obeying traffic never
// sees `rd_stall`. A gate-VIOLATING control runs the same machinery with the
// parity rule inverted and requires the denial to happen, so the invariant is
// proven to be a property of the traffic rather than of a `rd_stall` that never
// fires at all.
//
// What this pins that tb_tensor_mem.cpp does not:
//   * The section 4.3 gate. The directed TB issues reads at unconstrained rows
//     and TOLERATES denials by retrying; nothing there states that legal
//     traffic is never denied.
//   * Frozen-cycle HOLD of this unit's registered outputs. The directed TB
//     injects stalls transparently -- it re-presents inputs until accepted and
//     never looks at the outputs during a frozen cycle. Every commit pulse,
//     `rd_data_valid_q`, `rd_data_q` and `zero_busy_q` is checked here.
//   * Freeze BURSTS, and the zero sweep running underneath them. The directed
//     TB's storm is a flat per-cycle coin flip and its sweep test has no stalls
//     at all.
//   * Overwrites and TMEMRD concurrent with a running drain at high density,
//     rather than serialized behind a quiesce.
#include "Vtensor_mem.h"
#include "verilated.h"

#include "lockstep_harness.h"
#include "lockstep_storms.h"
#include "lockstep_support.h"
#include "stall_pin.h"

#include "replay_support.h"

#include "gpu_sim/functional/alu.h"
#include "gpu_sim/functional/tensor_memory.h"
#include "gpu_sim/types.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <functional>
#include <iostream>
#include <map>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

// tensor_mem takes the §4.7 freeze as two replicas of one level, one per
// half of its state; every replica carries the same level and both must be
// driven.
template <>
struct rtl_replay::StallReplicas<Vtensor_mem> {
    static constexpr int kBits = rtl_replay::kTensorMemStallReplicas;
};

namespace {

using namespace rtl_lockstep;
using rtl_replay::Tile32;

// Mirrors tensor_pkg::TMEM_ROWS / TMEM_COLS / TMEM_RMW_PIPE.
constexpr uint32_t TMEM_ROWS = 512;
constexpr int COLS = static_cast<int>(gpu_sim::TMEM_BANKS);
constexpr int HALF = COLS / 2;
constexpr int RMW = 3;
constexpr int RD_LATENCY = 2;
constexpr int SWEEP_CYCLES = static_cast<int>(TMEM_ROWS / 2);
constexpr uint32_t ROW_PORT_LIMIT = 1u << 12;

using Row32 = std::array<uint32_t, gpu_sim::TMEM_BANKS>;
using Half16 = std::array<int32_t, gpu_sim::TENSOR_ARRAY_DIM>;

struct MemInputs {
    bool acc_valid = false;
    uint32_t acc_row = 0;
    bool acc_half = false;
    bool acc_last = false;
    Half16 acc_data{};

    bool ovw_valid = false;
    uint32_t ovw_row = 0;
    Row32 ovw_data{};

    bool rd_valid = false;
    uint32_t rd_row = 0;

    bool zero_start = false;

    // Bookkeeping, not a DUT port: true when this cycle's TMEMRD request is one
    // the modelled section 4.3 issue gate would have admitted. It is what turns
    // "rd_stall happened to stay low" into a checkable invariant.
    bool rd_gate_admitted = false;
};

// ---------------------------------------------------------------------------
// The reference side.
class TensorMemReference {
public:
    struct Output {
        bool rd_stall = false;
        bool acc_commit_valid = false;
        bool acc_commit_last = false;
        bool ovw_commit_valid = false;
        bool rd_data_valid = false;
        Row32 rd_data{};
        bool zero_busy = false;
    };

    // One LOGICAL cycle. `rd_stall` is what the combinational backward wire
    // carries DURING the cycle; everything else is what the registered outputs
    // hold after its edge.
    Output step(const MemInputs& in) {
        Output out;

        // Spec section 7.1's arbitration: the accumulate read owns its parity's
        // read port for the cycle and TMEMRD loses. A clamped accumulate row
        // performs no read and so blocks nothing.
        const bool acc_read_active = in.acc_valid && in.acc_row < TMEM_ROWS;
        out.rd_stall = in.rd_valid && acc_read_active &&
                       ((in.acc_row & 1u) == (in.rd_row & 1u));
        const bool grant = in.rd_valid && !out.rd_stall;

        // The grant's read is taken before this cycle's presented writes land.
        // A same-row read and write in one cycle is UNDEFINED on the target
        // M10K and the driver contract forbids one, so which side of the write
        // the snapshot sits on is unobservable.
        Row32 snapshot{};
        if (grant) {
            snapshot = tmem_.read_row(in.rd_row);
        }

        for (int i = RMW - 1; i > 0; --i) {
            acc_pipe_[i] = acc_pipe_[i - 1];
        }
        acc_pipe_[0] = AccBeat{};
        if (in.acc_valid) {
            acc_pipe_[0] = AccBeat{true, in.acc_row, in.acc_half, in.acc_last,
                                   in.acc_data};
        }
        const AccBeat& presented = acc_pipe_[RMW - 1];
        out.acc_commit_valid = presented.valid;
        out.acc_commit_last = presented.last;
        if (presented.valid) {
            // A clamped row still completes; FunctionalTensorMemory drops the
            // effect, which is the same rule the unit's write mask applies.
            tmem_.accumulate_half(presented.row, presented.half,
                                  presented.data.data());
        }

        out.ovw_commit_valid = in.ovw_valid;
        if (in.ovw_valid) {
            tmem_.load_row(in.ovw_row, in.ovw_data);
        }

        out.rd_data_valid = rd_v1_;
        out.rd_data = rd_d1_;
        rd_v1_ = grant;
        rd_d1_ = snapshot;

        if (!sweep_busy_) {
            if (in.zero_start) {
                sweep_busy_ = true;
                sweep_addr_ = 0;
                // The sweep writes every slice address; no traffic may overlap
                // it, so the whole image turning to zero at its start is
                // indistinguishable from it turning to zero progressively.
                tmem_.reset();
            }
        } else {
            ++sweep_addr_;
            if (sweep_addr_ == static_cast<uint32_t>(SWEEP_CYCLES)) {
                sweep_busy_ = false;
            }
        }
        out.zero_busy = sweep_busy_;
        return out;
    }

private:
    struct AccBeat {
        bool valid = false;
        uint32_t row = 0;
        bool half = false;
        bool last = false;
        Half16 data{};
    };

    gpu_sim::FunctionalTensorMemory tmem_{TMEM_ROWS};
    std::array<AccBeat, RMW> acc_pipe_{};
    bool rd_v1_ = false;
    Row32 rd_d1_{};
    bool sweep_busy_ = false;
    uint32_t sweep_addr_ = 0;
};

// ---------------------------------------------------------------------------
// The stimulus schedule: accumulate drains and overwrites placed by the arrival
// storm, plus the row-availability windows the TMEMRD legality model consults.
struct MemSchedule {
    std::map<uint64_t, MemInputs> beats;
    // Per row, the cycle ranges over which a write to it is in flight. A
    // TMEMRD of such a row would be a same-address read-during-write, which
    // the driver contract forbids.
    std::unordered_map<uint32_t, std::vector<std::pair<uint64_t, uint64_t>>>
        write_windows;
    std::unordered_set<uint64_t> events;
    std::vector<uint32_t> drain_rows;
    uint64_t traffic_end = 0;
    bool sweep = false;
    uint64_t sweep_start = 0;
    uint64_t drain_begin = 0;
    uint64_t total_logical = 0;

    bool row_free(uint32_t row, uint64_t from, uint64_t to) const {
        const auto windows = write_windows.find(row);
        if (windows == write_windows.end()) return true;
        for (const auto& window : windows->second) {
            if (from <= window.second && window.first <= to) return false;
        }
        return true;
    }
};

struct Scenario {
    std::string name;
    ArrivalStormConfig arrivals;
    StallStormConfig stalls;
    bool freezes = false;
    BackpressureStormConfig reads;
    // The gate-violating control: requests are aimed AT the parity the section
    // 4.3 gate reserves, and the run requires the denial to happen.
    bool violate_gate = false;
    bool sweep = false;
    size_t ops = 0;
};

MemSchedule build_schedule(const Scenario& scenario, uint32_t seed) {
    // The driver contract's spacing rules, stated once, as the storm's
    // earliest-start rule: accumulate drains may abut (the array's 16-cycle
    // tile cadence), but an overwrite may not be presented until the RMW pipe
    // has drained, and nothing may be presented on the cycle an overwrite's own
    // write lands.
    ArrivalStorm storm(
        scenario.arrivals,
        [](const Arrival* previous, ArrivalKind kind) -> uint64_t {
            if (previous == nullptr) return 0;
            if (previous->kind == ArrivalKind::TMMA) {
                const uint64_t drain_end =
                    previous->start_cycle + gpu_sim::TENSOR_ARRAY_DIM;
                return kind == ArrivalKind::TMMA ? drain_end : drain_end + RMW;
            }
            return previous->start_cycle + 2;
        },
        seed ^ 0x7E45C0DEu);
    const std::vector<Arrival> arrivals = storm.generate(scenario.ops);

    MemSchedule schedule;
    std::set<uint32_t> touched;
    uint64_t last_cycle = 0;

    for (const Arrival& arrival : arrivals) {
        if (arrival.kind == ArrivalKind::TMMA) {
            const Tile32 product = gpu_sim::execute_tmma_tile(
                rtl_replay::generated_tile(seed, arrival.a_base),
                rtl_replay::generated_tile(seed, arrival.b_base));
            for (uint32_t i = 0; i < gpu_sim::TENSOR_ARRAY_DIM; ++i) {
                const uint64_t cycle = arrival.start_cycle + i;
                const uint32_t row = arrival.effective_row + i;
                if (row >= ROW_PORT_LIMIT) {
                    throw std::logic_error(
                        "tensor_mem schedule: a drain row exceeds the 12-bit "
                        "TMEM row port");
                }
                MemInputs& beat = schedule.beats[cycle];
                beat.acc_valid = true;
                beat.acc_row = row;
                beat.acc_half = arrival.tmma_hi;
                beat.acc_last = i == gpu_sim::TENSOR_ARRAY_DIM - 1;
                beat.acc_data = product[i];
                if (row < TMEM_ROWS) {
                    schedule.write_windows[row].push_back({cycle, cycle + RMW});
                    touched.insert(row);
                }
                last_cycle = std::max(last_cycle, cycle);
            }
            schedule.events.insert(arrival.start_cycle);
            schedule.events.insert(arrival.start_cycle + RMW);
            schedule.events.insert(arrival.start_cycle +
                                   gpu_sim::TENSOR_ARRAY_DIM - 1);
            schedule.events.insert(arrival.start_cycle +
                                   gpu_sim::TENSOR_ARRAY_DIM - 1 + RMW);
        } else {
            MemInputs& beat = schedule.beats[arrival.start_cycle];
            beat.ovw_valid = true;
            beat.ovw_row = arrival.effective_row;
            if (arrival.kind == ArrivalKind::TMEMLD) {
                beat.ovw_data =
                    rtl_replay::generated_tmemld_row(seed, arrival.a_base);
            }
            if (arrival.effective_row < TMEM_ROWS) {
                schedule.write_windows[arrival.effective_row].push_back(
                    {arrival.start_cycle, arrival.start_cycle + 1});
                touched.insert(arrival.effective_row);
            }
            schedule.events.insert(arrival.start_cycle);
            last_cycle = std::max(last_cycle, arrival.start_cycle);
        }
    }

    schedule.traffic_end = last_cycle + RMW + 4;
    schedule.sweep = scenario.sweep;
    uint64_t next = schedule.traffic_end + 8;
    if (schedule.sweep) {
        schedule.sweep_start = next;
        schedule.events.insert(schedule.sweep_start);
        next = schedule.sweep_start + SWEEP_CYCLES + 8;
    }
    schedule.drain_begin = next;

    schedule.drain_rows.assign(touched.begin(), touched.end());
    // Never-written rows ride along as controls: the drain must read them back
    // as zero, which is what makes "every touched row matches" a statement
    // about the writes rather than about the readback path.
    for (uint32_t row : {0u, 1u, TMEM_ROWS / 2, TMEM_ROWS - 1}) {
        if (touched.count(row) == 0) {
            schedule.drain_rows.push_back(row);
        }
    }
    schedule.total_logical =
        schedule.drain_begin + schedule.drain_rows.size() + RD_LATENCY + 4;
    return schedule;
}

// ---------------------------------------------------------------------------
struct ScenarioResult {
    std::optional<Divergence> divergence;
    uint64_t logical = 0;
    uint64_t real = 0;
    uint64_t comparisons = 0;
    uint64_t frozen = 0;
    uint64_t read_requests = 0;
    uint64_t read_denials = 0;
    bool mutation_fired = false;
};

ScenarioResult run_scenario(const Scenario& scenario, uint32_t seed,
                            Mutation mutation) {
    const MemSchedule schedule = build_schedule(scenario, seed);

    StallStorm stalls;
    if (scenario.freezes) {
        stalls = StallStorm(scenario.stalls, seed ^ 0xD1CEDu);
    }
    BackpressureStorm<uint32_t> reads(scenario.reads, seed ^ 0xFEEDu);
    TensorMemReference reference;

    using Harness = LockstepHarness<Vtensor_mem, MemInputs>;
    Harness::Config config;
    // The invariant is declared FIRST so that when gate-obeying traffic is
    // denied, the report names the rule that broke rather than the arbitration
    // expression that merely restates it.
    config.combinational_names = {
        "rd_stall (gate-obeying TMEMRD must never be denied)", "rd_stall"};
    config.registered_names = {"acc_commit_valid_q", "acc_commit_last_q",
                               "ovw_commit_valid_q", "rd_data_valid_q",
                               "rd_data_q",          "zero_busy_q"};
    config.seed = seed;
    config.mutation = mutation;

    Harness::Callbacks callbacks;
    callbacks.stimulus = [&](std::mt19937& rng, uint64_t logical) {
        MemInputs in;
        const auto beat = schedule.beats.find(logical);
        if (beat != schedule.beats.end()) {
            in = beat->second;
        }
        if (schedule.sweep && logical == schedule.sweep_start) {
            in.zero_start = true;
        }

        if (logical < schedule.traffic_end) {
            // A row is a legal TMEMRD target only if the modelled section 4.3
            // gate would admit it AND no write to it is in flight. Both live
            // here, so an illegal request is unreachable rather than tolerated.
            const auto candidate = [&]() -> std::optional<uint32_t> {
                const bool acc_in_range =
                    in.acc_valid && in.acc_row < TMEM_ROWS;
                for (int attempt = 0; attempt < 24; ++attempt) {
                    uint32_t row = rng() % (TMEM_ROWS + 64);
                    if (scenario.violate_gate) {
                        // The control: aim AT the reserved parity. Only an
                        // in-range drain row reserves one.
                        if (!acc_in_range) return std::nullopt;
                        row = (row & ~1u) | (in.acc_row & 1u);
                        if (row == in.acc_row) continue;
                        // A denied request is held, so it must stay legal for
                        // as long as the storm may hold it.
                        if (!schedule.row_free(row, logical, logical + 4)) {
                            continue;
                        }
                        return row;
                    }
                    // Clamp-blind, exactly as the issue gate is: any in-flight
                    // drain row reserves its parity whether or not it is in
                    // range.
                    if (in.acc_valid && ((in.acc_row & 1u) == (row & 1u))) {
                        continue;
                    }
                    if (!schedule.row_free(row, logical, logical)) continue;
                    return row;
                }
                return std::nullopt;
            };
            const std::optional<uint32_t>& request = reads.next(candidate);
            if (request.has_value()) {
                in.rd_valid = true;
                in.rd_row = *request;
                in.rd_gate_admitted = !scenario.violate_gate;
            }
            const bool denied = in.rd_valid && in.acc_valid &&
                                in.acc_row < TMEM_ROWS &&
                                ((in.acc_row & 1u) == (in.rd_row & 1u));
            reads.resolve(!denied);
        } else if (logical >= schedule.drain_begin) {
            const size_t index =
                static_cast<size_t>(logical - schedule.drain_begin);
            if (index < schedule.drain_rows.size()) {
                // The pipes are quiesced, so every drain read is admitted and
                // back-to-back grants are legal.
                in.rd_valid = true;
                in.rd_row = schedule.drain_rows[index];
                in.rd_gate_admitted = true;
            }
        }

        if (schedule.events.count(logical) != 0) {
            stalls.mark_event();
        }
        return in;
    };
    callbacks.drive = [](Vtensor_mem& dut, const MemInputs& in) {
        dut.acc_valid_q = in.acc_valid ? 1 : 0;
        dut.acc_row_q = static_cast<uint16_t>(in.acc_row & 0xFFFu);
        dut.acc_half_q = in.acc_half ? 1 : 0;
        dut.acc_last_q = in.acc_last ? 1 : 0;
        for (int j = 0; j < HALF; j++) {
            dut.acc_data_q[j] = static_cast<uint32_t>(in.acc_data[j]);
        }
        dut.ovw_valid_q = in.ovw_valid ? 1 : 0;
        dut.ovw_row_q = static_cast<uint16_t>(in.ovw_row & 0xFFFu);
        for (int c = 0; c < COLS; c++) {
            dut.ovw_data_q[c] = in.ovw_data[c];
        }
        dut.rd_valid_q = in.rd_valid ? 1 : 0;
        dut.rd_row_q = static_cast<uint16_t>(in.rd_row & 0xFFFu);
        dut.zero_start = in.zero_start ? 1 : 0;
    };
    callbacks.reference = [&](const MemInputs& in, Sample& comb,
                              Sample& expect) {
        const TensorMemReference::Output out = reference.step(in);
        // The standing cluster invariant: traffic the modelled issue gate
        // admitted is never denied. It is a claim about the GENERATOR's gate
        // model, which is why it is declared separately from the arbitration
        // expression below rather than folded into it.
        comb[0] = in.rd_valid && in.rd_gate_admitted
                      ? SignalValue::flag(false)
                      : SignalValue::dont_care();
        comb[1] = SignalValue::flag(out.rd_stall);
        expect[0] = SignalValue::flag(out.acc_commit_valid);
        expect[1] = out.acc_commit_valid ? SignalValue::flag(out.acc_commit_last)
                                         : SignalValue::dont_care();
        expect[2] = SignalValue::flag(out.ovw_commit_valid);
        expect[3] = SignalValue::flag(out.rd_data_valid);
        // rd_data_q is a no-reset register qualified by rd_data_valid_q
        // (tensor_mem.sv): nothing says what it carries while that is low.
        expect[4] = out.rd_data_valid
                        ? SignalValue::words32(out.rd_data.data(), COLS)
                        : SignalValue::dont_care();
        expect[5] = SignalValue::flag(out.zero_busy);
    };
    callbacks.sample_combinational = [](const Vtensor_mem& dut, Sample& got) {
        got[0] = SignalValue::flag(dut.rd_stall != 0);
        got[1] = SignalValue::flag(dut.rd_stall != 0);
    };
    callbacks.sample_registered = [](const Vtensor_mem& dut, Sample& got) {
        got[0] = SignalValue::flag(dut.acc_commit_valid_q != 0);
        got[1] = SignalValue::flag(dut.acc_commit_last_q != 0);
        got[2] = SignalValue::flag(dut.ovw_commit_valid_q != 0);
        got[3] = SignalValue::flag(dut.rd_data_valid_q != 0);
        got[4] = SignalValue::words32(&dut.rd_data_q[0], COLS);
        got[5] = SignalValue::flag(dut.zero_busy_q != 0);
    };
    callbacks.active = [](const MemInputs& in) {
        return in.acc_valid || in.ovw_valid || in.rd_valid || in.zero_start;
    };

    Harness harness(config, callbacks, stalls);
    ScenarioResult result;
    result.divergence = harness.run(schedule.total_logical);
    result.logical = harness.logical_cycle();
    result.real = harness.real_cycle();
    result.comparisons = harness.comparisons();
    result.frozen = stalls.frozen_cycles();
    result.read_requests = reads.requests();
    result.read_denials = reads.denials();
    result.mutation_fired = harness.mutation_fired();
    stalls.self_check();
    reads.self_check();
    return result;
}

std::vector<Scenario> build_scenarios(size_t ops) {
    const StallStormConfig no_stall{};
    const StallStormConfig sparse{0.10, 0.35, 1, 2};
    const StallStormConfig dense{0.40, 0.75, 1, 4};
    const StallStormConfig bursty{0.04, 0.90, 5, 12};

    ArrivalStormConfig drains;
    drains.num_warps = 4;
    drains.back_to_back = 0.55;
    drains.max_jitter = 24;

    ArrivalStormConfig mixed = drains;
    mixed.tmemld_share = 0.20;
    mixed.tmemz_share = 0.15;
    mixed.clamp_share = 0.10;

    ArrivalStormConfig clamp_heavy = mixed;
    clamp_heavy.clamp_share = 0.35;
    clamp_heavy.back_to_back = 0.85;

    std::vector<Scenario> scenarios;
    const auto add = [&](const char* name, const ArrivalStormConfig& arrivals,
                         const StallStormConfig& stalls, bool freezes,
                         double request_density, bool violate, bool sweep) {
        Scenario scenario;
        scenario.name = name;
        scenario.arrivals = arrivals;
        scenario.stalls = stalls;
        scenario.freezes = freezes;
        scenario.reads.request_density = request_density;
        scenario.violate_gate = violate;
        scenario.sweep = sweep;
        scenario.ops = ops;
        scenarios.push_back(std::move(scenario));
    };

    add("drains/no-stall", drains, no_stall, false, 0.35, false, false);
    add("drains/dense-stall", drains, dense, true, 0.35, false, false);
    add("drains/burst-stall", drains, bursty, true, 0.50, false, false);
    add("mixed/sparse-stall", mixed, sparse, true, 0.35, false, false);
    add("mixed/dense-stall", mixed, dense, true, 0.50, false, false);
    add("clamp-heavy/burst-stall", clamp_heavy, bursty, true, 0.35, false, false);
    add("gate-violating/no-stall", drains, no_stall, false, 0.60, true, false);
    add("gate-violating/dense-stall", drains, dense, true, 0.60, true, false);
    add("sweep/dense-stall", mixed, dense, true, 0.35, false, true);
    return scenarios;
}

} // namespace

int main(int argc, char** argv) {
    Verilated::commandArgs(argc, argv);
    LockstepOptions options;
    try {
        options = parse_lockstep_options(
            argc, argv,
            "lockstep_tensor_mem: drives constrained-random legal accumulate / "
            "overwrite / TMEMRD interleavings into rtl/core/tensor_mem.sv and a "
            "cycle-stepped reference side, comparing every declared output "
            "every cycle.");
    } catch (const std::exception& error) {
        std::cerr << "lockstep_tensor_mem: " << error.what() << "\n";
        return 2;
    }

    const uint64_t iterations = options.iterations != 0 ? options.iterations : 2;
    const std::vector<Scenario> scenarios = build_scenarios(20);

    uint64_t logical = 0;
    uint64_t real = 0;
    uint64_t comparisons = 0;
    uint64_t frozen = 0;
    uint64_t requests = 0;
    uint64_t denials = 0;
    uint64_t violating_denials = 0;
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
                std::cerr << "lockstep_tensor_mem: scenario " << scenario.name
                          << " seed 0x" << std::hex << seed << std::dec << ": "
                          << error.what() << "\n";
                return 2;
            }
            logical += result.logical;
            real += result.real;
            comparisons += result.comparisons;
            frozen += result.frozen;
            requests += result.read_requests;
            denials += result.read_denials;
            if (scenario.violate_gate) {
                violating_denials += result.read_denials;
            }
            mutation_fired = mutation_fired || result.mutation_fired;
            if (result.divergence.has_value()) {
                std::cout << "SCENARIO " << scenario.name << " seed=0x"
                          << std::hex << seed << std::dec << "\n";
                return report_divergence(*result.divergence);
            }
        }
    }

    if (options.mutation != Mutation::NONE && !mutation_fired) {
        std::cerr << "lockstep_tensor_mem: --mutate="
                  << mutation_name(options.mutation)
                  << " never found a cycle to perturb; the gate did not run\n";
        return 2;
    }

    // The gate-violating control has to actually provoke the denial it exists
    // to provoke. Without this, a `rd_stall` wired permanently low would pass
    // every gate-obeying scenario and this file would prove nothing.
    if (options.mutation == Mutation::NONE && violating_denials == 0) {
        std::cerr << "lockstep_tensor_mem: the gate-violating control never saw "
                     "rd_stall; the never-denied invariant is untested\n";
        return 2;
    }

    std::cout << "LOCKSTEP tensor_mem PASS seed=0x" << std::hex << options.seed
              << std::dec << " iterations=" << iterations
              << " scenarios=" << scenarios.size()
              << " logical_cycles=" << logical << " real_cycles=" << real
              << " frozen_cycles=" << frozen
              << " tmemrd_requests=" << requests
              << " tmemrd_denials=" << denials
              << " signal_comparisons=" << comparisons << "\n";
    return 0;
}
