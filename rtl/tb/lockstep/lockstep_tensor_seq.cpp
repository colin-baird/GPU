// lockstep_tensor_seq — random lockstep cosim for rtl/core/tensor_seq.sv
// (ladder rung L3, rtl/CLAUDE.md).
//
// Reference: the unit's port contract restated as absolute-cycle schedule
// arithmetic (rtl/tb/tensor_seq/tensor_seq_model.h) — the same statement the
// unit's L1 suite checks from the other direction. It is written from the
// module header, spec section 4.6.1 (the pipeline-order bounds, the start gate,
// the strict move ordering and its "execute may land ON the prior completion
// cycle" identity, the uniform completion rule) and the timing model's
// compute_pipeline_earliest() / compute_completion(), not from the RTL: the
// reference carries the schedule as `prev_S + DIM` and `prev_C` rather than as
// the unit's two saturating countdowns, so a DUT whose countdown load,
// decrement or saturation is off by one agrees with it only by being right.
//
// The legality model lives in the stimulus generator: the admitted view is HELD
// unchanged until the take, residency never retracts, and a residency flag is
// only ever raised for the op it belongs to. The unit's header declares all
// three undefined and deliberately leaves them unguarded, so a generator that
// could emit one would produce arguments about whose fault a failure was rather
// than bug reports. The reference throws on any of them, which turns a
// generator bug into a loud abort instead of a quiet false divergence.
//
// THE READ-OUT ECHO IS PART OF THE STIMULUS. tensor_stage answers an index
// driven at X on its port during X + TENSOR_RD_LEAD, and this unit wires that
// port straight through to the array. The generator plays tensor_stage's part:
// a two-deep pipe of the DUT's own index port, returning a slot/row-keyed byte
// pattern, so the array-facing streams are compared against what was asked for
// rather than against a constant.
//
// What this pins that tb_tensor_seq.cpp does not:
//   * OP MIXES and RESIDENCY PROFILES the directed scenarios do not reach:
//     TMMA runs whose operands land anywhere between "already prefetched" and
//     "thirty cycles late", interleaved at random with both move classes, so
//     the gate and each of the two order bounds take turns binding.
//   * GRANT PATTERNS: smem_owned_q withheld for runs of cycles, so a TMEMLD's
//     start is decided by ownership rather than by ordering, and the residual
//     lead of whatever follows it is clamped by the delay that causes.
//   * HEAD-VISIBILITY JITTER: an op that only just became the head, which is
//     what drives the residual lead below TENSOR_RD_LEAD and is the corner the
//     module header's r = 1 collision proof lives in.
//   * Frozen-cycle HOLD of every registered output and SUPPRESSION of the
//     outgoing pulses, checked by the harness on every frozen real cycle rather
//     than at the handful of points a directed freeze test visits.
#include "Vtensor_seq.h"
#include "verilated.h"

#include "lockstep_harness.h"
#include "lockstep_storms.h"
#include "lockstep_support.h"

#include "tb_tensor_seq_echo.h"
#include "tensor_seq_model.h"

#include <algorithm>
#include <cstdint>
#include <functional>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace rtl_lockstep;
using tensor_seq_tb::Cmd;
using tensor_seq_tb::Comb;
using tensor_seq_tb::Inputs;
using tensor_seq_tb::Model;
using tensor_seq_tb::Op;
using tensor_seq_tb::Params;
using tensor_seq_tb::RegOut;
using tensor_seq_tb::Row;

// One generated arrival: what the op is, how long after the previous take it
// becomes the admitted head, and how many cycles after that its operands land.
struct Arrival {
    Cmd cmd;
    unsigned w_slot = 0;
    unsigned a_slot = 0;
    unsigned head_gap = 0;      // idle cycles between the previous take and this
    unsigned ready_delay = 0;   // cycles from head visibility to residency
};

struct Scenario {
    std::string name;
    StallStormConfig stalls;
    size_t ops = 0;
    unsigned tmemz_pct = 0;
    unsigned tmemld_pct = 0;
    unsigned max_head_gap = 0;
    unsigned max_ready_delay = 0;
    // Probability the scratchpad grant is held on a cycle it is not already
    // held, and the run length once it is.
    unsigned grant_pct = 90;
    unsigned grant_hold = 4;
};

struct ScenarioResult {
    std::optional<Divergence> divergence;
    uint64_t logical = 0;
    uint64_t real = 0;
    uint64_t comparisons = 0;
    uint64_t frozen = 0;
    uint64_t tmma_starts = 0;
    uint64_t tmemz_starts = 0;
    uint64_t tmemld_starts = 0;
    uint64_t clamped_moves = 0;
    uint64_t back_to_back = 0;
    uint64_t grant_denied = 0;
    uint64_t done_desc_clash = 0;
    uint64_t takes = 0;
    bool mutation_fired = false;
};

std::vector<Arrival> generate_arrivals(const Scenario& scenario,
                                       const Params& p, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_int_distribution<unsigned> pct(0, 99);
    std::vector<Arrival> out;
    out.reserve(scenario.ops);
    for (size_t i = 0; i < scenario.ops; i++) {
        Arrival arrival;
        const unsigned pick = pct(rng);
        Op op = Op::TMMA;
        if (pick < scenario.tmemz_pct) {
            op = Op::TMEMZ;
        } else if (pick < scenario.tmemz_pct + scenario.tmemld_pct) {
            op = Op::TMEMLD;
        }
        arrival.cmd.op = op;
        arrival.cmd.warp = static_cast<unsigned>(i % 8u);
        arrival.cmd.effective_row = static_cast<unsigned>((i * 16u) & 0xFFFu);
        arrival.cmd.tmma_hi = (i & 1u) != 0;
        // Bank-row aligned operand bases, spec section 4.6.1's operand rule.
        arrival.cmd.a_base = static_cast<unsigned>((i * 0x100u) & 0x7F80u);
        arrival.cmd.b_base = static_cast<unsigned>((i * 0x180u) & 0x7F80u);
        arrival.w_slot = static_cast<unsigned>(i % p.slots);
        arrival.a_slot = static_cast<unsigned>((i / 2u) % p.slots);
        arrival.head_gap =
            scenario.max_head_gap == 0
                ? 0u
                : std::uniform_int_distribution<unsigned>(
                      0, scenario.max_head_gap)(rng);
        arrival.ready_delay =
            (op != Op::TMMA || scenario.max_ready_delay == 0)
                ? 0u
                : std::uniform_int_distribution<unsigned>(
                      0, scenario.max_ready_delay)(rng);
        out.push_back(arrival);
    }
    return out;
}

ScenarioResult run_scenario(const Scenario& scenario, uint32_t seed,
                            Mutation mutation) {
    using Harness = LockstepHarness<Vtensor_seq, Inputs>;

    Params p;
    p.slots = 2;

    ScenarioResult result;
    Model reference(p);
    StallStorm stalls(scenario.stalls, seed ^ 0x51A11u);

    const std::vector<Arrival> arrivals = generate_arrivals(scenario, p, seed);
    const uint32_t data_seed = seed ^ 0xEC40u;

    // ---- the admitted-head view the generator keeps ------------------------
    // Held unchanged until the take, which is the show-ahead contract
    // tensor_stage's admit queue implements.
    size_t next_op = 0;
    bool held = false;
    uint64_t available_at = 0;
    uint64_t ready_at = 0;
    uint64_t logical_now = 0;

    // ---- the scratchpad grant ---------------------------------------------
    std::mt19937 grant_rng(seed ^ 0x6247u);
    bool owned = false;
    unsigned owned_left = 0;

    // ---- the read-out echo -------------------------------------------------
    tensor_seq_tb::EchoPipe echo(p);

    // ---- last-run bookkeeping, for the back-to-back coverage ---------------
    bool have_run_end = false;
    uint64_t last_run_end = 0;

    Harness::Config config;
    config.combinational_names = {"str_take",      "w_rd_en",  "w_rd_slot",
                                  "w_rd_row",      "a_rd_en",  "a_rd_slot",
                                  "a_rd_row",      "w_row_valid_q",
                                  "w_row_data_q",  "a_row_valid_q",
                                  "a_row_data_q"};
    config.registered_names = {"desc_valid_q", "desc_op_q",  "desc_warp_q",
                               "desc_row_q",   "desc_hi_q",  "desc_done_q"};
    // Every outgoing PULSE folds the global freeze (module header, FREEZE), so
    // the group's frozen value is declared rather than predicted. The index
    // legs mean nothing without their enable, and the array-facing streams are
    // this unit's INPUT read-port returns wired straight through -- a wire has
    // no freeze behavior of its own, and the pass-through is compared on every
    // accepted cycle instead.
    config.frozen_combinational = {
        SignalValue::flag(false),   // str_take
        SignalValue::flag(false),   // w_rd_en
        SignalValue::dont_care(),   // w_rd_slot
        SignalValue::dont_care(),   // w_rd_row
        SignalValue::flag(false),   // a_rd_en
        SignalValue::dont_care(),   // a_rd_slot
        SignalValue::dont_care(),   // a_rd_row
        SignalValue::dont_care(),   // w_row_valid_q
        SignalValue::dont_care(),   // w_row_data_q
        SignalValue::dont_care(),   // a_row_valid_q
        SignalValue::dont_care()};  // a_row_data_q
    config.seed = seed;
    config.mutation = mutation;

    Harness::Callbacks callbacks;

    callbacks.stimulus = [&](std::mt19937& rng, uint64_t logical) -> Inputs {
        (void)rng;
        logical_now = logical;
        Inputs in;
        if (!held && next_op < arrivals.size() && logical >= available_at) {
            held = true;
            ready_at = logical + arrivals[next_op].ready_delay;
        }
        if (held) {
            const Arrival& arrival = arrivals[next_op];
            in.str_valid = true;
            in.str_cmd = arrival.cmd;
            in.str_w_slot = arrival.w_slot;
            in.str_a_slot = arrival.a_slot;
            // Residency never retracts once declared, and a move reads no
            // staging slot at all.
            in.str_ready_next3 = arrival.cmd.op != Op::TMMA || logical >= ready_at;
        }
        in.smem_owned = owned;
        echo.present(in);

        if (in.str_valid && in.str_cmd.op == Op::TMEMLD && !owned) {
            ++result.grant_denied;
        }
        // Freezes are worth most where a commit, a run and a completion are all
        // live at once.
        if (in.str_valid || in.w_rd_valid) stalls.mark_event();
        return in;
    };

    callbacks.drive = [&](Vtensor_seq& dut, const Inputs& in) {
        dut.str_valid = in.str_valid ? 1 : 0;
        dut.str_queued = in.str_valid ? 1 : 0;   // no admit-queue bypass in this harness
        dut.str_cmd = in.str_cmd.packed();
        dut.str_w_slot = static_cast<uint8_t>(in.str_w_slot);
        dut.str_a_slot = static_cast<uint8_t>(in.str_a_slot);
        dut.str_ready_next3 = in.str_ready_next3 ? 1 : 0;
        dut.smem_owned_q = in.smem_owned ? 1 : 0;
        dut.w_rd_valid_q = in.w_rd_valid ? 1 : 0;
        dut.a_rd_valid_q = in.a_rd_valid ? 1 : 0;
        tensor_seq_tb::pack_row(dut.w_rd_data_q, in.w_rd_data, p.dim);
        tensor_seq_tb::pack_row(dut.a_rd_data_q, in.a_rd_data, p.dim);
    };

    callbacks.reference = [&](const Inputs& in, Sample& comb, Sample& expect) {
        const Comb c = reference.comb(in, /*stall=*/false);
        comb[0] = SignalValue::flag(c.str_take);
        comb[1] = SignalValue::flag(c.w_rd_en);
        comb[2] = c.w_rd_en ? SignalValue::scalar(c.w_rd_slot)
                            : SignalValue::dont_care();
        comb[3] = c.w_rd_en ? SignalValue::scalar(c.w_rd_row)
                            : SignalValue::dont_care();
        comb[4] = SignalValue::flag(c.a_rd_en);
        // The activation slot register carries no reset: it means nothing until
        // the first commit has loaded it.
        comb[5] = (c.a_rd_en && reference.a_slot_known())
                      ? SignalValue::scalar(c.a_rd_slot)
                      : SignalValue::dont_care();
        comb[6] = c.a_rd_en ? SignalValue::scalar(c.a_rd_row)
                            : SignalValue::dont_care();
        comb[7] = SignalValue::flag(c.w_row_valid);
        comb[8] = c.w_row_valid
                      ? SignalValue::words32(c.w_row_data.data(), p.dim)
                      : SignalValue::dont_care();
        comb[9] = SignalValue::flag(c.a_row_valid);
        comb[10] = c.a_row_valid
                       ? SignalValue::words32(c.a_row_data.data(), p.dim)
                       : SignalValue::dont_care();

        // ---- coverage, off the reference's own schedule decision ----------
        if (c.tmma_commit) {
            ++result.tmma_starts;
            if (have_run_end && last_run_end + 1 == logical_now) {
                ++result.back_to_back;
            }
        }
        if (c.w_rd_en && c.w_rd_row + 1 == p.dim) {
            have_run_end = true;
            last_run_end = logical_now;
        }
        if (c.move_commit) {
            if (in.str_cmd.op == Op::TMEMZ) ++result.tmemz_starts;
            else ++result.tmemld_starts;
            if (c.residual_lead < p.rd_lead) ++result.clamped_moves;
        }

        // ---- the head advances on the take --------------------------------
        if (c.str_take) {
            ++result.takes;
            held = false;
            ++next_op;
            available_at = logical_now + 1 +
                           (next_op < arrivals.size()
                                ? arrivals[next_op].head_gap
                                : 0u);
        }

        reference.step(in, /*stall=*/false);
        const RegOut& r = reference.out();
        expect[0] = SignalValue::flag(r.desc_valid);
        expect[1] = r.desc_valid ? SignalValue::scalar(r.desc_op)
                                 : SignalValue::dont_care();
        expect[2] = r.desc_valid ? SignalValue::scalar(r.desc_warp)
                                 : SignalValue::dont_care();
        expect[3] = r.desc_valid ? SignalValue::scalar(r.desc_row)
                                 : SignalValue::dont_care();
        expect[4] = r.desc_valid ? SignalValue::flag(r.desc_hi)
                                 : SignalValue::dont_care();
        expect[5] = SignalValue::flag(r.desc_done);
        if (r.desc_valid && r.desc_done) ++result.done_desc_clash;

        // The read-out answers RD_LEAD cycles later, from the index the unit
        // just drove.
        echo.push(c, data_seed);

        // The grant walks its own random pattern: withheld for runs of cycles,
        // so a TMEMLD's start is decided by ownership rather than by ordering.
        if (owned_left != 0) {
            --owned_left;
        } else {
            owned = std::uniform_int_distribution<unsigned>(0, 99)(grant_rng) <
                    scenario.grant_pct;
            owned_left = scenario.grant_hold == 0
                             ? 0u
                             : std::uniform_int_distribution<unsigned>(
                                   0, scenario.grant_hold)(grant_rng);
        }
    };

    callbacks.sample_combinational = [&](const Vtensor_seq& dut, Sample& got) {
        const bool w_en = dut.w_rd_en != 0;
        const bool a_en = dut.a_rd_en != 0;
        got[0] = SignalValue::flag(dut.str_take != 0);
        got[1] = SignalValue::flag(w_en);
        got[2] = w_en ? SignalValue::scalar(dut.w_rd_slot)
                      : SignalValue::dont_care();
        got[3] = w_en ? SignalValue::scalar(dut.w_rd_row)
                      : SignalValue::dont_care();
        got[4] = SignalValue::flag(a_en);
        got[5] = (a_en && reference.a_slot_known())
                     ? SignalValue::scalar(dut.a_rd_slot)
                     : SignalValue::dont_care();
        got[6] = a_en ? SignalValue::scalar(dut.a_rd_row)
                      : SignalValue::dont_care();
        const bool w_valid = dut.w_row_valid_q != 0;
        const bool a_valid = dut.a_row_valid_q != 0;
        got[7] = SignalValue::flag(w_valid);
        got[8] = w_valid ? SignalValue::words32(
                               tensor_seq_tb::unpack_row(dut.w_row_data_q,
                                                         p.dim).data(), p.dim)
                         : SignalValue::dont_care();
        got[9] = SignalValue::flag(a_valid);
        got[10] = a_valid ? SignalValue::words32(
                                tensor_seq_tb::unpack_row(dut.a_row_data_q,
                                                          p.dim).data(), p.dim)
                          : SignalValue::dont_care();
    };

    callbacks.sample_registered = [&](const Vtensor_seq& dut, Sample& got) {
        const bool valid = dut.desc_valid_q != 0;
        got[0] = SignalValue::flag(valid);
        got[1] = valid ? SignalValue::scalar(dut.desc_op_q)
                       : SignalValue::dont_care();
        got[2] = valid ? SignalValue::scalar(dut.desc_warp_q)
                       : SignalValue::dont_care();
        got[3] = valid ? SignalValue::scalar(dut.desc_row_q)
                       : SignalValue::dont_care();
        got[4] = valid ? SignalValue::flag(dut.desc_hi_q != 0)
                       : SignalValue::dont_care();
        got[5] = SignalValue::flag(dut.desc_done_q != 0);
    };

    callbacks.active = [](const Inputs& in) {
        return in.str_valid || in.w_rd_valid || in.a_rd_valid;
    };

    // Long enough that a run of TMMAs at the tile cadence and the move bubbles
    // between them all drain: a tile is DIM cycles of cadence, a move costs the
    // whole tile latency again.
    const uint64_t budget =
        static_cast<uint64_t>(scenario.ops) * (p.tmma_lat + 8) + 256;

    Harness harness(config, callbacks, stalls);
    result.divergence = harness.run(budget);
    result.logical = harness.logical_cycle();
    result.real = harness.real_cycle();
    result.comparisons = harness.comparisons();
    result.frozen = stalls.frozen_cycles();
    result.mutation_fired = harness.mutation_fired();
    if (!result.divergence.has_value()) {
        stalls.self_check();
    }

    if (mutation == Mutation::NONE && !result.divergence.has_value()) {
        if (next_op != arrivals.size()) {
            throw std::logic_error(
                "lockstep_tensor_seq: the run ended with arrivals never started "
                "-- the schedule never drained, so the tail was not compared");
        }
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
                         unsigned tmemz, unsigned tmemld, unsigned head_gap,
                         unsigned ready_delay, unsigned grant_pct,
                         unsigned grant_hold) {
        Scenario scenario;
        scenario.name = name;
        scenario.stalls = stalls;
        scenario.ops = ops;
        scenario.tmemz_pct = tmemz;
        scenario.tmemld_pct = tmemld;
        scenario.max_head_gap = head_gap;
        scenario.max_ready_delay = ready_delay;
        scenario.grant_pct = grant_pct;
        scenario.grant_hold = grant_hold;
        scenarios.push_back(std::move(scenario));
    };

    // The mutation gate runs one iteration, so the first scenario is the one
    // with everything live at once: every perturbation the harness can apply is
    // observable inside it.
    add("mixed/dense-stall/contended-grant", dense, 20, 20, 4, 12, 60, 4);
    // A tile run with nothing in its way: the pure DIM-cycle cadence, which is
    // the only schedule in which the cadence countdown is the binding bound.
    add("tmma-cadence/no-stall", no_stall, 0, 0, 0, 0, 100, 0);
    // Residency far behind the order bound, so the start gate binds instead.
    add("late-residency/sparse-stall", sparse, 0, 0, 2, 30, 100, 0);
    // Move-heavy: the strict-ordering arm, where every op chains on the
    // previous completion rather than on the cadence.
    add("move-heavy/dense-stall", dense, 35, 30, 3, 6, 80, 3);
    // Head-visibility jitter with no residency delay: an op whose operands are
    // long resident and which only just became the head is where the residual
    // lead clamps below TENSOR_RD_LEAD.
    add("head-jitter/burst-stall", bursty, 30, 10, 6, 0, 90, 2);
    // A grant that is mostly denied: a TMEMLD's start decided by ownership.
    add("starved-grant/sparse-stall", sparse, 10, 40, 2, 4, 25, 8);
    return scenarios;
}

}  // namespace

int main(int argc, char** argv) {
    Verilated::commandArgs(argc, argv);
    LockstepOptions options;
    try {
        options = parse_lockstep_options(
            argc, argv,
            "lockstep_tensor_seq: drives constrained-random legal op mixes, "
            "residency profiles, grant patterns and head-visibility jitter into "
            "rtl/core/tensor_seq.sv and a contract reference side, comparing "
            "every declared output every cycle.");
    } catch (const std::exception& error) {
        std::cerr << "lockstep_tensor_seq: " << error.what() << "\n";
        return 2;
    }

    const uint64_t iterations = options.iterations != 0 ? options.iterations : 2;
    const std::vector<Scenario> scenarios = build_scenarios(24);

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
                std::cerr << "lockstep_tensor_seq: scenario " << scenario.name
                          << " seed 0x" << std::hex << seed << std::dec << ": "
                          << error.what() << "\n";
                return 2;
            }
            totals.logical += result.logical;
            totals.real += result.real;
            totals.comparisons += result.comparisons;
            totals.frozen += result.frozen;
            totals.tmma_starts += result.tmma_starts;
            totals.tmemz_starts += result.tmemz_starts;
            totals.tmemld_starts += result.tmemld_starts;
            totals.clamped_moves += result.clamped_moves;
            totals.back_to_back += result.back_to_back;
            totals.grant_denied += result.grant_denied;
            totals.done_desc_clash += result.done_desc_clash;
            totals.takes += result.takes;
            mutation_fired = mutation_fired || result.mutation_fired;
            if (result.divergence.has_value()) {
                std::cout << "SCENARIO " << scenario.name << " seed=0x"
                          << std::hex << seed << std::dec << "\n";
                return report_divergence(*result.divergence);
            }
        }
    }

    if (options.mutation != Mutation::NONE && !mutation_fired) {
        std::cerr << "lockstep_tensor_seq: --mutate="
                  << mutation_name(options.mutation)
                  << " never found a cycle to perturb; the gate did not run\n";
        return 2;
    }

    // The vacuity self-check: a sweep that never started a tile, never ran the
    // two move classes, never chained tiles back to back, never clamped a
    // move's lead and never froze proved nothing about the corners it exists to
    // reach, however many cycles it burned.
    if (options.mutation == Mutation::NONE) {
        if (totals.tmma_starts == 0 || totals.tmemz_starts == 0 ||
            totals.tmemld_starts == 0 || totals.back_to_back == 0 ||
            totals.clamped_moves == 0 || totals.grant_denied == 0 ||
            totals.frozen == 0) {
            std::cerr << "lockstep_tensor_seq: the sweep never reached a tile "
                         "start (" << totals.tmma_starts << "), a TMEMZ ("
                      << totals.tmemz_starts << "), a TMEMLD ("
                      << totals.tmemld_starts << "), a back-to-back tile ("
                      << totals.back_to_back << "), a clamped move lead ("
                      << totals.clamped_moves << "), a denied grant ("
                      << totals.grant_denied << ") or a frozen cycle ("
                      << totals.frozen << ")\n";
            return 2;
        }
    }

    std::cout << "LOCKSTEP tensor_seq PASS seed=0x" << std::hex << options.seed
              << std::dec << " iterations=" << iterations
              << " scenarios=" << scenarios.size()
              << " logical_cycles=" << totals.logical
              << " real_cycles=" << totals.real
              << " frozen_cycles=" << totals.frozen
              << " takes=" << totals.takes
              << " tmma_starts=" << totals.tmma_starts
              << " tmemz_starts=" << totals.tmemz_starts
              << " tmemld_starts=" << totals.tmemld_starts
              << " back_to_back_tiles=" << totals.back_to_back
              << " clamped_move_leads=" << totals.clamped_moves
              << " grant_denied_cycles=" << totals.grant_denied
              << " done_desc_same_cycle=" << totals.done_desc_clash
              << " signal_comparisons=" << totals.comparisons << "\n";
    return 0;
}
