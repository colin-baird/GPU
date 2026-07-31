// lockstep_tensor_cmd_fe — random lockstep cosim for rtl/core/tensor_cmd_fe.sv
// (ladder rung L3, rtl/CLAUDE.md).
//
// Reference: the unit's port contract restated as two queues
// (rtl/tb/tensor_cmd_fe/tensor_cmd_fe_model.h) — an arrival queue the dispatch
// port pushes and `seq_take` pops, an in-flight queue `seq_take` pushes and
// `head_done_q` pops, a completion port presented combinationally on the cycle
// that pop fires, and one occupancy counter spanning both. It is written from the header contract, not
// from the RTL, so a DUT that agreed with it by construction rather than by
// contract would have to be built the same way — and it is not: the DUT's
// occupancy counter is independent of its two FIFOs, while the model's is their
// sum, so the two disagree the moment either queue loses or invents an entry.
//
// The legality model lives in the stimulus generator: an accept only while
// !full_q, a take only with a sequencer view and a non-full in-flight queue, a
// completion only with a retire view. The unit's header declares all three
// undefined and deliberately leaves them unguarded, so a generator that could
// emit one would produce arguments about whose fault a failure was rather than
// bug reports.
//
// What this pins that tb_tensor_cmd_fe.cpp does not:
//   * ARRIVAL PATTERNS the directed scenarios do not reach: mixed-warp bursts
//     at the port's one-per-cycle ceiling, take starvation deep enough to fill
//     the 128-entry arrival queue, and completion bursts against a full
//     in-flight queue, all interleaved at random.
//   * The three ports contending on the SAME cycle at high density, across
//     freeze bursts, rather than in the hand-placed combinations a directed
//     scenario can enumerate.
//   * Frozen-cycle HOLD of every registered output, and SUPPRESSION of the
//     combinational decrement pulse, checked by the harness on every frozen
//     real cycle rather than at the handful of points a directed freeze test
//     visits.
#include "Vtensor_cmd_fe.h"
#include "verilated.h"

#include "lockstep_harness.h"
#include "lockstep_storms.h"
#include "lockstep_support.h"

#include "tensor_cmd_fe_model.h"

#include <cstdint>
#include <functional>
#include <iostream>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace rtl_lockstep;
using tensor_cmd_fe_tb::Cmd;
using tensor_cmd_fe_tb::Model;
using tensor_cmd_fe_tb::Op;

// Mirrors the built DUT's parameters (rtl/CMakeLists.txt).
constexpr unsigned DEPTH = 128;
constexpr unsigned INFLIGHT_DEPTH = 8;

struct CmdFeInputs {
    bool disp_valid = false;
    uint64_t cmd = 0;
    bool seq_take = false;
    bool head_done = false;

    bool active() const { return disp_valid || seq_take || head_done; }
};

Op op_of(ArrivalKind kind) {
    switch (kind) {
        case ArrivalKind::TMEMLD: return Op::TMEMLD;
        case ArrivalKind::TMEMZ:  return Op::TMEMZ;
        default:                  return Op::TMMA;
    }
}

Cmd cmd_of(const Arrival& arrival) {
    Cmd cmd;
    cmd.op = op_of(arrival.kind);
    cmd.warp = arrival.warp & 0x7u;
    cmd.effective_row = arrival.effective_row & 0xFFFu;
    cmd.tmma_hi = arrival.tmma_hi;
    cmd.a_base = arrival.a_base & 0x7FFFu;
    cmd.b_base = arrival.b_base & 0x7FFFu;
    return cmd;
}

// ---------------------------------------------------------------------------
struct Scenario {
    std::string name;
    ArrivalStormConfig arrivals;
    StallStormConfig stalls;
    bool freezes = false;
    // Per-cycle probability that the sequencer takes an op it is allowed to
    // take. Low values starve the handoff and fill the arrival queue.
    double take_density = 0.6;
    // Per-cycle probability that the drain side retires the head.
    double done_density = 0.5;
    // When nonzero, completions are withheld for `done_period` cycles and then
    // driven every cycle for `done_period` cycles: the burst shape that pins
    // one retirement per cycle against a full in-flight queue.
    uint32_t done_period = 0;
    size_t ops = 0;
};

struct ScenarioResult {
    std::optional<Divergence> divergence;
    uint64_t logical = 0;
    uint64_t real = 0;
    uint64_t comparisons = 0;
    uint64_t frozen = 0;
    uint64_t accepts = 0;
    uint64_t completions = 0;
    uint64_t saw_full = 0;
    uint64_t saw_inflight_full = 0;
    uint64_t saw_all_three = 0;
    bool mutation_fired = false;
};

ScenarioResult run_scenario(const Scenario& scenario, uint32_t seed,
                            Mutation mutation) {
    // The port contract as the storm's earliest-start rule: the dispatch port
    // presents at most one op per cycle. Everything else about the spacing --
    // bursts, jitter, mixed warps -- is the storm's.
    ArrivalStorm storm(
        scenario.arrivals,
        [](const Arrival* previous, ArrivalKind) -> uint64_t {
            return previous == nullptr ? 0 : previous->start_cycle + 1;
        },
        seed ^ 0x5EA1C0DEu);
    const std::vector<Arrival> arrivals = storm.generate(scenario.ops);

    StallStorm stalls;
    if (scenario.freezes) {
        stalls = StallStorm(scenario.stalls, seed ^ 0xD1CEDu);
    }
    Model reference(DEPTH, INFLIGHT_DEPTH);

    // Enough logical time to present every arrival and then drain both queues:
    // past the last arrival the generator stops starving the handoff, so the
    // backlog is bounded by DEPTH and clears at one op per cycle.
    const uint64_t arrivals_end = arrivals.back().start_cycle + 2 * DEPTH + 16;
    const uint64_t total_logical = arrivals_end + 4 * DEPTH + 64;

    ScenarioResult result;
    size_t next_arrival = 0;

    using Harness = LockstepHarness<Vtensor_cmd_fe, CmdFeInputs>;
    Harness::Config config;
    // The completion port is COMBINATIONAL backward -- presented during the
    // completion cycle, not after its edge -- so it is compared in the
    // combinational phase. Putting it in the registered group would compare it
    // one cycle late and against a retire view the edge has already popped.
    config.combinational_names = {"comp_valid", "comp_warp", "comp_op"};
    // It also folds the freeze: no decrement fires on a frozen cycle, however
    // long head_done_q is held across one.
    config.frozen_combinational = {SignalValue::flag(false),
                                   SignalValue::dont_care(),
                                   SignalValue::dont_care()};
    config.registered_names = {"seq_valid_q",  "seq_cmd_q",  "inflight_full_q",
                               "head_valid_q", "head_cmd_q", "full_q",
                               "size_q",       "pushes_q"};
    config.seed = seed;
    config.mutation = mutation;

    Harness::Callbacks callbacks;
    callbacks.stimulus = [&](std::mt19937& rng, uint64_t logical) {
        std::uniform_real_distribution<double> unif(0.0, 1.0);
        const tensor_cmd_fe_tb::View& view = reference.out();
        CmdFeInputs in;

        // An arrival is presented on the first cycle at or after its start on
        // which the queue has room; deferring rather than dropping is what
        // keeps a full queue from silently thinning the op stream.
        if (next_arrival < arrivals.size() &&
            logical >= arrivals[next_arrival].start_cycle &&
            reference.may_push()) {
            in.disp_valid = true;
            in.cmd = cmd_of(arrivals[next_arrival]).packed();
            ++next_arrival;
            ++result.accepts;
        }

        const bool draining = logical >= arrivals_end;
        if (reference.may_take() &&
            (draining || unif(rng) < scenario.take_density)) {
            in.seq_take = true;
        }
        bool done_window = true;
        if (scenario.done_period != 0) {
            done_window =
                ((logical / scenario.done_period) % 2) == 1;
        }
        if (reference.may_complete() && (draining || done_window) &&
            (draining || unif(rng) < scenario.done_density)) {
            in.head_done = true;
            ++result.completions;
        }

        result.saw_full += view.full ? 1 : 0;
        result.saw_inflight_full += view.inflight_full ? 1 : 0;
        result.saw_all_three +=
            (in.disp_valid && in.seq_take && in.head_done) ? 1 : 0;

        // Freezes are aimed at the cycles whose freeze is worth covering: the
        // ones where all three ports are live, so a freeze straddles an accept,
        // a handoff and a retirement at once rather than landing on idle time.
        if (in.active()) {
            stalls.mark_event();
        }
        return in;
    };

    callbacks.drive = [](Vtensor_cmd_fe& dut, const CmdFeInputs& in) {
        dut.disp_valid_q = in.disp_valid ? 1 : 0;
        dut.disp_cmd_q = in.cmd;
        dut.seq_take = in.seq_take ? 1 : 0;
        dut.head_done_q = in.head_done ? 1 : 0;
    };

    callbacks.reference = [&](const CmdFeInputs& in, Sample& comb,
                              Sample& expect) {
        // The completion port reads the retire view BEFORE the pop, so it is
        // taken from the pre-step model.
        const tensor_cmd_fe_tb::Comp comp =
            reference.completion(in.head_done, /*stall=*/false);
        comb[0] = SignalValue::flag(comp.valid);
        // comp_warp / comp_op are the in-flight head's fields with no qualifier
        // of their own; nothing says what they carry while the pulse is low.
        comb[1] = comp.valid ? SignalValue::scalar(comp.warp)
                             : SignalValue::dont_care();
        comb[2] = comp.valid ? SignalValue::scalar(comp.op)
                             : SignalValue::dont_care();

        reference.step(in.disp_valid, in.cmd, in.seq_take, in.head_done,
                       /*stall=*/false);
        const tensor_cmd_fe_tb::View& view = reference.out();
        expect[0] = SignalValue::flag(view.seq_valid);
        // seq_cmd_q / head_cmd_q ride no-reset queue storage qualified by their
        // valid; nothing says what either carries otherwise.
        expect[1] = view.seq_valid ? SignalValue::scalar(view.seq_cmd)
                                   : SignalValue::dont_care();
        expect[2] = SignalValue::flag(view.inflight_full);
        expect[3] = SignalValue::flag(view.head_valid);
        expect[4] = view.head_valid ? SignalValue::scalar(view.head_cmd)
                                    : SignalValue::dont_care();
        expect[5] = SignalValue::flag(view.full);
        expect[6] = SignalValue::scalar(view.size);
        expect[7] = SignalValue::scalar(view.pushes);
    };

    callbacks.sample_registered = [](const Vtensor_cmd_fe& dut, Sample& got) {
        const bool seq_valid = dut.seq_valid_q != 0;
        const bool head_valid = dut.head_valid_q != 0;
        got[0] = SignalValue::flag(seq_valid);
        got[1] = seq_valid ? SignalValue::scalar(dut.seq_cmd_q)
                           : SignalValue::dont_care();
        got[2] = SignalValue::flag(dut.inflight_full_q != 0);
        got[3] = SignalValue::flag(head_valid);
        got[4] = head_valid ? SignalValue::scalar(dut.head_cmd_q)
                            : SignalValue::dont_care();
        got[5] = SignalValue::flag(dut.full_q != 0);
        got[6] = SignalValue::scalar(dut.size_q);
        got[7] = SignalValue::scalar(dut.pushes_q);
    };
    callbacks.sample_combinational = [](const Vtensor_cmd_fe& dut, Sample& got) {
        const bool comp_valid = dut.comp_valid != 0;
        got[0] = SignalValue::flag(comp_valid);
        got[1] = comp_valid ? SignalValue::scalar(dut.comp_warp)
                            : SignalValue::dont_care();
        got[2] = comp_valid ? SignalValue::scalar(dut.comp_op)
                            : SignalValue::dont_care();
    };
    callbacks.active = [](const CmdFeInputs& in) { return in.active(); };

    Harness harness(config, callbacks, stalls);
    result.divergence = harness.run(total_logical);
    result.logical = harness.logical_cycle();
    result.real = harness.real_cycle();
    result.comparisons = harness.comparisons();
    result.frozen = stalls.frozen_cycles();
    result.mutation_fired = harness.mutation_fired();
    stalls.self_check();

    // A run that left ops unpresented, or either queue occupied, drained less
    // of the contract than it claimed to.
    if (mutation == Mutation::NONE && !result.divergence.has_value()) {
        if (next_arrival != arrivals.size()) {
            throw std::logic_error(
                "lockstep_tensor_cmd_fe: the run ended with " +
                std::to_string(arrivals.size() - next_arrival) +
                " arrivals never presented");
        }
        if (reference.out().size != 0) {
            throw std::logic_error(
                "lockstep_tensor_cmd_fe: the run ended with " +
                std::to_string(reference.out().size) +
                " ops still outstanding -- the drain never completed");
        }
    }
    return result;
}

std::vector<Scenario> build_scenarios(size_t ops) {
    const StallStormConfig no_stall{};
    const StallStormConfig sparse{0.10, 0.35, 1, 2};
    const StallStormConfig dense{0.40, 0.75, 1, 4};
    const StallStormConfig bursty{0.04, 0.90, 5, 12};

    ArrivalStormConfig mixed;
    mixed.num_warps = 8;
    mixed.back_to_back = 0.55;
    mixed.max_jitter = 12;
    mixed.tmemld_share = 0.20;
    mixed.tmemz_share = 0.20;
    mixed.clamp_share = 0.10;
    // The row space is opaque payload at this boundary, so the storm's
    // tile-recurrence quantization -- which exists for the TMEM consumer -- is
    // switched off rather than constraining the arrival spacing here.
    mixed.row_align = 1;

    ArrivalStormConfig bursts = mixed;
    bursts.back_to_back = 0.95;  // the port's one-per-cycle ceiling, sustained

    std::vector<Scenario> scenarios;
    const auto add = [&](const char* name, const ArrivalStormConfig& arrivals,
                         const StallStormConfig& stalls, bool freezes,
                         double take_density, double done_density,
                         uint32_t done_period) {
        Scenario scenario;
        scenario.name = name;
        scenario.arrivals = arrivals;
        scenario.stalls = stalls;
        scenario.freezes = freezes;
        scenario.take_density = take_density;
        scenario.done_density = done_density;
        scenario.done_period = done_period;
        scenario.ops = ops;
        scenarios.push_back(std::move(scenario));
    };

    // The mutation gate runs one iteration, so the first scenario is the one
    // with all three ports busy and freezes on: every perturbation the harness
    // can apply is observable inside it.
    add("bursts/dense-stall", bursts, dense, true, 0.8, 0.7, 0);
    add("bursts/no-stall", bursts, no_stall, false, 0.8, 0.7, 0);
    // Take starvation: the handoff runs far behind the arrivals, so the arrival
    // queue backs up to full_q and the section 4.3 gate's accessor is exercised
    // at its boundary.
    add("take-starvation/sparse-stall", bursts, sparse, true, 0.04, 0.9, 0);
    // Completion bursts against a full in-flight queue: dones withheld while
    // takes run greedily, then driven every cycle.
    add("done-bursts/dense-stall", mixed, dense, true, 0.95, 1.0, 24);
    add("done-bursts/burst-stall", bursts, bursty, true, 0.95, 1.0, 12);
    add("balanced/burst-stall", mixed, bursty, true, 0.5, 0.5, 0);
    return scenarios;
}

} // namespace

int main(int argc, char** argv) {
    Verilated::commandArgs(argc, argv);
    LockstepOptions options;
    try {
        options = parse_lockstep_options(
            argc, argv,
            "lockstep_tensor_cmd_fe: drives constrained-random legal accept / "
            "take / completion interleavings into rtl/core/tensor_cmd_fe.sv and "
            "a two-queue reference side, comparing every declared output every "
            "cycle.");
    } catch (const std::exception& error) {
        std::cerr << "lockstep_tensor_cmd_fe: " << error.what() << "\n";
        return 2;
    }

    const uint64_t iterations = options.iterations != 0 ? options.iterations : 2;
    const std::vector<Scenario> scenarios = build_scenarios(200);

    uint64_t logical = 0;
    uint64_t real = 0;
    uint64_t comparisons = 0;
    uint64_t frozen = 0;
    uint64_t accepts = 0;
    uint64_t completions = 0;
    uint64_t saw_full = 0;
    uint64_t saw_inflight_full = 0;
    uint64_t saw_all_three = 0;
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
                std::cerr << "lockstep_tensor_cmd_fe: scenario "
                          << scenario.name << " seed 0x" << std::hex << seed
                          << std::dec << ": " << error.what() << "\n";
                return 2;
            }
            logical += result.logical;
            real += result.real;
            comparisons += result.comparisons;
            frozen += result.frozen;
            accepts += result.accepts;
            completions += result.completions;
            saw_full += result.saw_full;
            saw_inflight_full += result.saw_inflight_full;
            saw_all_three += result.saw_all_three;
            mutation_fired = mutation_fired || result.mutation_fired;
            if (result.divergence.has_value()) {
                std::cout << "SCENARIO " << scenario.name << " seed=0x"
                          << std::hex << seed << std::dec << "\n";
                return report_divergence(*result.divergence);
            }
        }
    }

    if (options.mutation != Mutation::NONE && !mutation_fired) {
        std::cerr << "lockstep_tensor_cmd_fe: --mutate="
                  << mutation_name(options.mutation)
                  << " never found a cycle to perturb; the gate did not run\n";
        return 2;
    }

    // The vacuity self-check: a sweep that never filled either queue and never
    // drove all three ports on one cycle proved nothing about the corners it
    // exists to reach, however many cycles it burned.
    if (options.mutation == Mutation::NONE) {
        if (saw_full == 0 || saw_inflight_full == 0 || saw_all_three == 0 ||
            completions == 0) {
            std::cerr << "lockstep_tensor_cmd_fe: the sweep never reached full_q"
                         " (" << saw_full << "), inflight_full_q ("
                      << saw_inflight_full << "), a simultaneous accept+take+"
                         "completion (" << saw_all_three << ") or a completion ("
                      << completions << ")\n";
            return 2;
        }
    }

    std::cout << "LOCKSTEP tensor_cmd_fe PASS seed=0x" << std::hex
              << options.seed << std::dec << " iterations=" << iterations
              << " scenarios=" << scenarios.size()
              << " logical_cycles=" << logical << " real_cycles=" << real
              << " frozen_cycles=" << frozen << " accepts=" << accepts
              << " completions=" << completions
              << " full_cycles=" << saw_full
              << " inflight_full_cycles=" << saw_inflight_full
              << " triple_port_cycles=" << saw_all_three
              << " signal_comparisons=" << comparisons << "\n";
    return 0;
}
