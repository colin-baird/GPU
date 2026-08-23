// lockstep_tensor_drain — random lockstep cosim for rtl/core/tensor_drain.sv
// (ladder rung L3, rtl/CLAUDE.md).
//
// Reference: the unit's port contract restated as an absolute-cycle event map
// (rtl/tb/tensor_drain/tensor_drain_model.h) — the same statement the unit's L1
// suite checks from the other direction. It is written from the module header
// and spec sections 4.6.1 (the drain schedule and the uniform completion rule),
// 7.1 (the out-of-range clamp), 2.2 (wrap-once-then-clamp) and 4.3 (the
// published-lookahead parity status), not from the RTL: the reference schedules
// every beat, every completion and every parity slot the moment a descriptor is
// seen, so a DUT whose lead pipe, sweep counter or carry depth is off by one
// agrees with it only by being right.
//
// THE PARITY STATUS IS LOCKSTEPPED AGAINST A PORT OF THE SIM PREDICATE. The
// registered expectation for drain_parity_{valid,q} does not come from the
// reference model at all — it comes from SimParityOracle below, which is
// TensorUnit::accumulate_read_parity() / current_tmemrd_port_conflict()
// transcribed from sim/src/timing/tensor_unit.cpp and evaluated over the SAME
// op schedule. That predicate works BACKWARD from each op's completion cycle
// (`[C - (R + DIM - 1), C - R]`, row `effective_row + (t - window_start)`),
// where the reference model works FORWARD from the descriptor cycle, so the two
// are independent derivations of one window and the harness compares the unit
// against the one the SCHEDULER actually consults. The model's own prediction is
// cross-checked against the oracle every cycle and a disagreement aborts the
// run: it would mean the two restatements of spec section 4.3 had drifted, which
// is a finding about the references rather than about the DUT.
//
// ONE CONSTANT DELIBERATELY NOT CARRIED OVER. The sim's
// current_tmemrd_port_conflict() adds `+ 1` to the query cycle because
// logical_cycle_ is a Reg whose current() still holds LAST tick's value when
// another stage's evaluate() calls it — the comment there calls it the one
// empirically sensitive constant in the predicate. That `+ 1` is a property of
// the CALLER'S PHASE inside the sim's tick, not of the drain schedule, so the
// oracle here asks about `logical + cycles_ahead` directly. The claim being
// checked is the schedule one: the status published during T describes the
// accumulate read of T + parity_lookahead, which spec 4.3 fixes at the
// distance from the consuming scheduler's SELECT-rank gate to the admitted
// TMEMRD's row query -- three.
//
// What this pins that tb_tensor_drain.cpp does not:
//   * OP MIXES and SPACINGS the directed scenarios do not reach: tiles at the
//     bubble-free cadence interleaved at random with both move classes at every
//     residual commit lead, so the queue path and the zero-lead bypass path take
//     turns serving the overwrite port.
//   * ROW BASES swept across both boundaries — inside the physical row space,
//     between it and the 12-bit port width (where tensor_mem clamps and this
//     unit does nothing), and past the port width (where this unit folds onto
//     ROW_OOB) — so the aliasing corner is reached by construction.
//   * STALL STORMS straddling the walk, the two carry stages, the completion arm
//     and the parity lookahead at once, with the frozen-cycle HOLD of every
//     registered output checked by the harness on every frozen real cycle rather
//     than at the handful of points a directed freeze test visits.
#include "Vtensor_drain.h"
#include "verilated.h"

#include "lockstep_harness.h"
#include "lockstep_storms.h"
#include "lockstep_support.h"

#include "tensor_drain_model.h"

#include <cstdint>
#include <functional>
#include <iostream>
#include <map>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace rtl_lockstep;
using tensor_drain_tb::Comb;
using tensor_drain_tb::Inputs;
using tensor_drain_tb::Model;
using tensor_drain_tb::Op;
using tensor_drain_tb::Params;
using tensor_drain_tb::RegOut;
using tensor_drain_tb::ScheduledOp;

// ---------------------------------------------------------------------------
// The sim's own predicate, over the same schedule
//
// TensorUnit::accumulate_read_parity(): for each in-flight TMMA, the accumulate
// reads occupy the array_dim cycles [C - (rmw + dim - 1), C - rmw] and the read
// at cycle t targets effective_row + (t - window_start). TMMA.LO and TMMA.HI
// accumulate the SAME rows, so the half is ignored; the predicate is CLAMP-BLIND
// because a dropped row still occupies its read slot.
// ---------------------------------------------------------------------------
class SimParityOracle {
public:
    SimParityOracle(const Params& params, const std::vector<ScheduledOp>& ops)
        : p_(params) {
        for (const ScheduledOp& op : ops) {
            if (op.op == Op::TMMA) tiles_.push_back(op);
        }
    }

    std::optional<uint32_t> accumulate_read_parity(uint64_t t) const {
        for (const ScheduledOp& tile : tiles_) {
            if (tile.completion < p_.rmw) continue;
            const uint64_t window_end = tile.completion - p_.rmw;
            if (window_end + 1 < p_.dim) continue;
            const uint64_t window_start = window_end - (p_.dim - 1);
            if (t < window_start || t > window_end) continue;
            const uint64_t row =
                static_cast<uint64_t>(tile.row) + (t - window_start);
            return static_cast<uint32_t>(row & 1u);
        }
        return std::nullopt;
    }

    // TensorUnit::current_tmemrd_port_conflict(), minus the Reg-phase `+ 1`
    // (see the file header): true iff an accumulate read of `row_parity` is
    // active `cycles_ahead` cycles after `logical`.
    bool conflict(uint64_t logical, uint32_t row_parity,
                  uint32_t cycles_ahead) const {
        const std::optional<uint32_t> parity =
            accumulate_read_parity(logical + cycles_ahead);
        return parity.has_value() && *parity == (row_parity & 1u);
    }

private:
    Params p_;
    std::vector<ScheduledOp> tiles_;
};

struct Scenario {
    std::string name;
    StallStormConfig stalls;
    size_t ops = 0;
    unsigned tmemz_pct = 0;
    unsigned tmemld_pct = 0;
    unsigned max_gap = 0;
    // Share of ops based near the top of the row space, where the sweep leaves
    // the 12-bit port width and the fold is exercised.
    unsigned fold_pct = 0;
    // Share based between TMEM_ROWS and the port width, where tensor_mem clamps
    // and this unit passes the row through untouched.
    unsigned clamp_pct = 0;
};

struct ScenarioResult {
    std::optional<Divergence> divergence;
    uint64_t logical = 0;
    uint64_t real = 0;
    uint64_t comparisons = 0;
    uint64_t frozen = 0;
    uint64_t tmma_ops = 0;
    uint64_t tmemz_ops = 0;
    uint64_t tmemld_ops = 0;
    uint64_t bypass_moves = 0;
    uint64_t abutting_runs = 0;
    uint64_t clamped_beats = 0;
    uint64_t folded_beats = 0;
    uint64_t parity_checks = 0;
    uint64_t parity_conflicts = 0;
    bool mutation_fired = false;
};

std::vector<ScheduledOp> generate_schedule(const Scenario& scenario,
                                           const Params& p, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_int_distribution<unsigned> pct(0, 99);
    // The first op starts as early as a TMMA's descriptor lead allows -- at
    // S = RD_LEAD - 1, so its descriptor rides logical cycle 0 and the unit
    // holds live state from the very first cycle. An idle prologue would make
    // the harness's FREEZE_SKEW mutation land where an extra tick is genuinely
    // a no-op, and the gate would report nothing.
    tensor_drain_tb::Schedule schedule(
        p, /*first_start=*/tensor_drain_tb::kRdLead - 1);
    for (size_t i = 0; i < scenario.ops; i++) {
        const unsigned band = pct(rng);
        uint32_t row = 0;
        if (band < scenario.fold_pct) {
            row = p.row_mask() -
                  std::uniform_int_distribution<unsigned>(0, p.dim - 1)(rng);
        } else if (band < scenario.fold_pct + scenario.clamp_pct) {
            row = p.tmem_rows +
                  std::uniform_int_distribution<unsigned>(
                      0, p.row_mask() - p.tmem_rows - p.dim)(rng);
        } else {
            row = std::uniform_int_distribution<unsigned>(0, p.tmem_rows - 1)(rng);
        }
        const uint64_t gap =
            scenario.max_gap == 0
                ? 0u
                : std::uniform_int_distribution<unsigned>(0, scenario.max_gap)(rng);
        const unsigned pick = pct(rng);
        if (pick < scenario.tmemz_pct) {
            schedule.add(Op::TMEMZ, row, false, gap,
                         std::uniform_int_distribution<unsigned>(
                             0, tensor_drain_tb::kRdLead)(rng));
        } else if (pick < scenario.tmemz_pct + scenario.tmemld_pct) {
            schedule.add(Op::TMEMLD, row, false, gap);
        } else {
            schedule.add(Op::TMMA, row, (pct(rng) & 1u) != 0, gap);
        }
    }
    return schedule.ops();
}

ScenarioResult run_scenario(const Scenario& scenario, uint32_t seed,
                            Mutation mutation) {
    using Harness = LockstepHarness<Vtensor_drain, Inputs>;

    Params p;
    ScenarioResult result;
    Model reference(p);
    StallStorm stalls(scenario.stalls, seed ^ 0xD9A11u);

    const std::vector<ScheduledOp> ops = generate_schedule(scenario, p, seed);
    const std::map<uint64_t, tensor_drain_tb::DescPulse> stream =
        tensor_drain_tb::descriptor_stream(ops);
    const SimParityOracle oracle(p, ops);

    uint64_t logical_now = 0;
    uint64_t last_beat = 0;
    bool have_beat = false;

    Harness::Config config;
    config.combinational_names = {"ovw_valid_q", "ovw_row_q", "ovw_zero_q"};
    config.registered_names = {"acc_valid_q",          "acc_row_q",
                               "acc_half_q",           "acc_last_q",
                               "head_done_q",          "drain_parity_valid_q",
                               "drain_parity_q"};
    // The combinational group folds no freeze: ovw_valid_q is desc_done_q wired
    // through and the row/payload legs come from a queue head frozen by the same
    // wire, so a frozen real cycle re-presents exactly what the logical cycle's
    // prediction says. Leaving frozen_combinational empty keeps the held-inputs
    // reading, which is the honest one here.
    config.seed = seed;
    config.mutation = mutation;

    Harness::Callbacks callbacks;

    callbacks.stimulus = [&](std::mt19937& rng, uint64_t logical) -> Inputs {
        (void)rng;
        logical_now = logical;
        Inputs in;
        const auto pulse = stream.find(logical);
        if (pulse != stream.end()) {
            in.desc_valid = pulse->second.valid;
            in.desc_op = pulse->second.op;
            in.desc_row = pulse->second.row;
            in.desc_hi = pulse->second.hi;
            in.desc_done = pulse->second.done;
        }
        // Freezes are worth most where a descriptor, a walk beat and the beat
        // its status leads are all live at once.
        if (in.desc_valid || in.desc_done ||
            reference.acc_events().count(logical) != 0 ||
            reference.acc_events().count(logical + p.parity_lookahead) != 0) {
            stalls.mark_event();
        }
        return in;
    };

    callbacks.drive = [&](Vtensor_drain& dut, const Inputs& in) {
        dut.desc_valid_q = in.desc_valid ? 1 : 0;
        dut.desc_op_q = static_cast<uint8_t>(in.desc_op);
        dut.desc_row_q = static_cast<uint16_t>(in.desc_row);
        dut.desc_hi_q = in.desc_hi ? 1 : 0;
        dut.desc_done_q = in.desc_done ? 1 : 0;
    };

    callbacks.reference = [&](const Inputs& in, Sample& comb, Sample& expect) {
        const Comb c = reference.comb(in);
        comb[0] = SignalValue::flag(c.ovw_valid);
        comb[1] = c.ovw_valid ? SignalValue::scalar(c.ovw_row)
                              : SignalValue::dont_care();
        comb[2] = c.ovw_valid ? SignalValue::flag(c.ovw_zero)
                              : SignalValue::dont_care();
        if (c.ovw_valid) {
            if (in.desc_valid && tensor_drain_tb::is_move(in.desc_op)) {
                ++result.bypass_moves;
            }
            if (c.ovw_zero) ++result.tmemz_ops;
            else ++result.tmemld_ops;
        }

        reference.step(in, /*stall=*/false);
        const RegOut& r = reference.out();
        expect[0] = SignalValue::flag(r.acc_valid);
        expect[1] = r.acc_valid ? SignalValue::scalar(r.acc_row)
                                : SignalValue::dont_care();
        expect[2] = r.acc_valid ? SignalValue::flag(r.acc_half)
                                : SignalValue::dont_care();
        expect[3] = r.acc_valid ? SignalValue::flag(r.acc_last)
                                : SignalValue::dont_care();
        expect[4] = SignalValue::flag(r.head_done);

        // ---- the spec 4.3 status, from the SIM predicate -------------------
        // The registered group is what the flops hold AFTER this edge, i.e.
        // what the status carries during logical cycle `logical_now + 1`, which
        // describes the accumulate read of
        // `logical_now + 1 + parity_lookahead`.
        const uint64_t status_cycle = logical_now + 1;
        const std::optional<uint32_t> parity =
            oracle.accumulate_read_parity(status_cycle + p.parity_lookahead);
        expect[5] = SignalValue::flag(parity.has_value());
        expect[6] = parity.has_value() ? SignalValue::flag((*parity & 1u) != 0)
                                       : SignalValue::dont_care();
        ++result.parity_checks;
        if (parity.has_value()) ++result.parity_conflicts;
        // The two restatements of spec 4.3 must agree, or a divergence below
        // would be blamed on the DUT for a disagreement between references.
        if (parity.has_value() != r.parity_valid ||
            (parity.has_value() && ((*parity & 1u) != 0) != r.parity)) {
            throw std::logic_error(
                "lockstep_tensor_drain: the forward drive schedule and the sim's "
                "accumulate_read_parity() disagree about the spec 4.3 status at "
                "logical cycle " + std::to_string(status_cycle));
        }

        if (r.acc_valid) {
            if (r.acc_sweep >= p.tmem_rows) ++result.clamped_beats;
            if (r.acc_sweep > p.row_mask()) ++result.folded_beats;
            // A beat on the cycle after a run's last one: the DIM-cycle cadence,
            // where two tiles' runs abut with neither a gap nor a lost beat.
            if (have_beat && last_beat + 1 == status_cycle) {
                ++result.abutting_runs;
            }
            if (r.acc_last) {
                ++result.tmma_ops;
                last_beat = status_cycle;
                have_beat = true;
            }
        }
    };

    callbacks.sample_combinational = [&](const Vtensor_drain& dut, Sample& got) {
        const bool valid = dut.ovw_valid_q != 0;
        got[0] = SignalValue::flag(valid);
        got[1] = valid ? SignalValue::scalar(dut.ovw_row_q)
                       : SignalValue::dont_care();
        got[2] = valid ? SignalValue::flag(dut.ovw_zero_q != 0)
                       : SignalValue::dont_care();
    };

    callbacks.sample_registered = [&](const Vtensor_drain& dut, Sample& got) {
        const bool valid = dut.acc_valid_q != 0;
        got[0] = SignalValue::flag(valid);
        got[1] = valid ? SignalValue::scalar(dut.acc_row_q)
                       : SignalValue::dont_care();
        got[2] = valid ? SignalValue::flag(dut.acc_half_q != 0)
                       : SignalValue::dont_care();
        got[3] = valid ? SignalValue::flag(dut.acc_last_q != 0)
                       : SignalValue::dont_care();
        got[4] = SignalValue::flag(dut.head_done_q != 0);
        const bool status = dut.drain_parity_valid_q != 0;
        got[5] = SignalValue::flag(status);
        got[6] = status ? SignalValue::flag(dut.drain_parity_q != 0)
                        : SignalValue::dont_care();
    };

    callbacks.active = [](const Inputs& in) {
        return in.desc_valid || in.desc_done;
    };

    const uint64_t budget = tensor_drain_tb::last_cycle_of(ops) + 32;

    Harness harness(config, callbacks, stalls);
    result.divergence = harness.run(budget);
    result.logical = harness.logical_cycle();
    result.real = harness.real_cycle();
    result.comparisons = harness.comparisons();
    result.frozen = stalls.frozen_cycles();
    result.mutation_fired = harness.mutation_fired();
    if (!result.divergence.has_value()) {
        stalls.self_check();
        if (mutation == Mutation::NONE) reference.self_check();
    }
    return result;
}

std::vector<Scenario> build_scenarios(size_t ops) {
    const StallStormConfig no_stall{};
    const StallStormConfig sparse{0.10, 0.35, 1, 2};
    const StallStormConfig dense{0.30, 0.70, 1, 4};
    const StallStormConfig bursty{0.04, 0.90, 5, 12};

    std::vector<Scenario> scenarios;
    const auto add = [&](const char* name, const StallStormConfig& stalls,
                         unsigned tmemz, unsigned tmemld, unsigned gap,
                         unsigned fold, unsigned clamp) {
        Scenario scenario;
        scenario.name = name;
        scenario.stalls = stalls;
        scenario.ops = ops;
        scenario.tmemz_pct = tmemz;
        scenario.tmemld_pct = tmemld;
        scenario.max_gap = gap;
        scenario.fold_pct = fold;
        scenario.clamp_pct = clamp;
        scenarios.push_back(std::move(scenario));
    };

    // The mutation gate runs one iteration, so the first scenario is the one
    // with everything live at once: every perturbation the harness can apply is
    // observable inside it.
    add("mixed/dense-stall/fold-boundary", dense, 20, 15, 3, 30, 25);
    // Tiles at the bubble-free cadence with nothing in the way: the only
    // schedule in which consecutive accumulate runs actually abut.
    add("tmma-cadence/no-stall", no_stall, 0, 0, 0, 20, 30);
    // Move-heavy: every op chains on the previous completion, so the overwrite
    // port and the completion stream carry the traffic instead of the walk.
    add("move-heavy/dense-stall", dense, 35, 30, 2, 15, 25);
    // Aimed squarely at the fold: nearly every tile sweeps past the port width,
    // which is the aliasing corner the 13-bit sweep exists for.
    add("fold-heavy/sparse-stall", sparse, 10, 10, 1, 80, 15);
    // Long freeze bursts, which straddle the walk, both carry stages and the
    // lookahead at once.
    add("burst-stall/mixed", bursty, 25, 20, 4, 25, 25);
    return scenarios;
}

}  // namespace

int main(int argc, char** argv) {
    Verilated::commandArgs(argc, argv);
    LockstepOptions options;
    try {
        options = parse_lockstep_options(
            argc, argv,
            "lockstep_tensor_drain: drives constrained-random legal descriptor "
            "streams across the TMEM row-clamp and fold boundaries into "
            "rtl/core/tensor_drain.sv and a contract reference side, comparing "
            "every declared output every cycle -- with the spec 4.3 parity "
            "status compared against a port of the sim's own "
            "accumulate_read_parity() predicate.");
    } catch (const std::exception& error) {
        std::cerr << "lockstep_tensor_drain: " << error.what() << "\n";
        return 2;
    }

    const uint64_t iterations = options.iterations != 0 ? options.iterations : 2;
    const std::vector<Scenario> scenarios = build_scenarios(20);

    ScenarioResult totals;
    bool mutation_fired = false;
    for (uint64_t iteration = 0; iteration < iterations; ++iteration) {
        for (const Scenario& scenario : scenarios) {
            const uint32_t seed =
                options.seed + static_cast<uint32_t>(iteration * 0x9E3779B9u) +
                static_cast<uint32_t>(std::hash<std::string>{}(scenario.name));
            ScenarioResult result;
            try {
                result = run_scenario(scenario, seed, options.mutation);
            } catch (const std::exception& error) {
                std::cerr << "lockstep_tensor_drain: scenario " << scenario.name
                          << " seed 0x" << std::hex << seed << std::dec << ": "
                          << error.what() << "\n";
                return 2;
            }
            totals.logical += result.logical;
            totals.real += result.real;
            totals.comparisons += result.comparisons;
            totals.frozen += result.frozen;
            totals.tmma_ops += result.tmma_ops;
            totals.tmemz_ops += result.tmemz_ops;
            totals.tmemld_ops += result.tmemld_ops;
            totals.bypass_moves += result.bypass_moves;
            totals.abutting_runs += result.abutting_runs;
            totals.clamped_beats += result.clamped_beats;
            totals.folded_beats += result.folded_beats;
            totals.parity_checks += result.parity_checks;
            totals.parity_conflicts += result.parity_conflicts;
            mutation_fired = mutation_fired || result.mutation_fired;
            if (result.divergence.has_value()) {
                std::cout << "SCENARIO " << scenario.name << " seed=0x"
                          << std::hex << seed << std::dec << "\n";
                return report_divergence(*result.divergence);
            }
        }
    }

    if (options.mutation != Mutation::NONE && !mutation_fired) {
        std::cerr << "lockstep_tensor_drain: --mutate="
                  << mutation_name(options.mutation)
                  << " never found a cycle to perturb; the gate did not run\n";
        return 2;
    }

    // The vacuity self-check: a sweep that never walked a tile, never wrote a
    // move's row, never took the zero-lead bypass, never chained tiles back to
    // back, never folded a sweep step past the port width and never froze proved
    // nothing about the corners it exists to reach, however many cycles it
    // burned.
    if (options.mutation == Mutation::NONE) {
        if (totals.tmma_ops == 0 || totals.tmemz_ops == 0 ||
            totals.tmemld_ops == 0 || totals.bypass_moves == 0 ||
            totals.abutting_runs == 0 || totals.clamped_beats == 0 ||
            totals.folded_beats == 0 || totals.parity_conflicts == 0 ||
            totals.frozen == 0) {
            std::cerr << "lockstep_tensor_drain: the sweep never reached a tile "
                         "walk (" << totals.tmma_ops << "), a TMEMZ ("
                      << totals.tmemz_ops << "), a TMEMLD ("
                      << totals.tmemld_ops << "), a zero-lead bypass ("
                      << totals.bypass_moves << "), an abutting run ("
                      << totals.abutting_runs << "), a clamped row ("
                      << totals.clamped_beats << "), a folded sweep step ("
                      << totals.folded_beats << "), a live parity slot ("
                      << totals.parity_conflicts << ") or a frozen cycle ("
                      << totals.frozen << ")\n";
            return 2;
        }
    }

    std::cout << "LOCKSTEP tensor_drain PASS seed=0x" << std::hex << options.seed
              << std::dec << " iterations=" << iterations
              << " scenarios=" << scenarios.size()
              << " logical_cycles=" << totals.logical
              << " real_cycles=" << totals.real
              << " frozen_cycles=" << totals.frozen
              << " tile_walks=" << totals.tmma_ops
              << " tmemz_writes=" << totals.tmemz_ops
              << " tmemld_writes=" << totals.tmemld_ops
              << " bypass_moves=" << totals.bypass_moves
              << " abutting_runs=" << totals.abutting_runs
              << " clamped_beats=" << totals.clamped_beats
              << " folded_beats=" << totals.folded_beats
              << " parity_status_checks=" << totals.parity_checks
              << " parity_status_live=" << totals.parity_conflicts
              << " signal_comparisons=" << totals.comparisons << "\n";
    return 0;
}
