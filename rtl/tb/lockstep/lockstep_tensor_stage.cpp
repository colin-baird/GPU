// lockstep_tensor_stage — random lockstep cosim for rtl/core/tensor_stage.sv
// (ladder rung L3, rtl/CLAUDE.md).
//
// Reference: the unit's port contract restated as a fill engine, a slot ledger,
// an admit queue and a swizzled read-out
// (rtl/tb/tensor_stage/tensor_stage_model.h) — the same statement the unit's L1
// suite checks from the other direction. It is written from the header, spec
// sections 4.6.1 / 5.7 and the sim's cycle-accounting functions
// (compute_stage_fetch_cycles / compute_stage_slots_in_use /
// compute_stage_fill_startable / compute_needs_smem_request / fill_read_at),
// not from the RTL: the model applies the section 2.2 un-permutation on its own
// fill write, by group and position, so a DUT that normalized anywhere else, or
// differently, agrees with it only by being right.
//
// The legality model lives in the stimulus generator: an admitted view before a
// take, a committed grant before a TMEMLD burst, an established swizzle key
// before a read. The unit's header declares all three undefined and
// deliberately leaves them unguarded, so a generator that could emit one would
// produce arguments about whose fault a failure was rather than bug reports.
//
// THE SCRATCHPAD IS PART OF THE STIMULUS. An address presented on cycle k is
// answered on k+1 by the seeded address-keyed generator the L2 replays use, and
// a frozen real cycle re-presents the same input vector unchanged — which is
// exactly the freeze behavior the unit's header assumes of the banks (they are
// frozen by the same global wire it is).
//
// What this pins that tb_tensor_stage.cpp does not:
//   * OP MIXES the directed scenarios do not reach: TMMA runs with repeated
//     and with all-distinct activation bases, interleaved with TMEMLD bursts
//     and TMEMZ, at spacings that
//     drive the pair slots to full and back, all interleaved at random.
//   * TAKE-SIDE BACKPRESSURE: str_take withheld for long stretches, so admitted
//     ops pile up in the admit queue while fills stall on slot capacity.
//   * READ-PORT CONTENTION: smem_port_busy_q storms that deny the grant for
//     runs of cycles, so the acquire/release edges are exercised against a port
//     that is genuinely contended rather than always free.
//   * Frozen-cycle HOLD of every registered output and SUPPRESSION of the three
//     outgoing pulses, checked by the harness on every frozen real cycle rather
//     than at the handful of points a directed freeze test visits.
//   * THE WEIGHT PLANES, row by row, on every cycle the reference knows a row's
//     fill -- every commit cycle included, which the run asserts it saw -- and
//     held across every frozen cycle whether known or not.
#include "Vtensor_stage.h"
#include "verilated.h"

#include "lockstep_harness.h"
#include "lockstep_storms.h"
#include "lockstep_support.h"
#include "stall_pin.h"

#include "boundary_trace.h"
#include "replay_support.h"
#include "tensor_stage_model.h"

#include <algorithm>
#include <cstdint>
#include <deque>
#include <functional>
#include <iostream>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

// tensor_stage takes the §4.7 freeze as one replica per tile store plus one for
// its control state; every replica carries the same level, and all of them must
// be driven (the harness drives the pin through drive_stall()).
template <>
struct rtl_replay::StallReplicas<Vtensor_stage> {
    static constexpr int kBits = rtl_replay::kTensorStageStallReplicas;
};

namespace {

using namespace rtl_lockstep;
using tensor_stage_tb::Cmd;
using tensor_stage_tb::Comb;
using tensor_stage_tb::Inputs;
using tensor_stage_tb::Model;
using tensor_stage_tb::Op;
using tensor_stage_tb::Params;
using tensor_stage_tb::RegOut;
using tensor_stage_tb::Row;

// Mirrors the built DUT's parameters (rtl/tb/lockstep/CMakeLists.txt builds the
// unit at its own defaults, so these are tensor_stage.sv's).
constexpr unsigned SLOTS = 2;
constexpr unsigned ADMIT_DEPTH = 12;

Params defaults() {
    Params p;
    p.slots = SLOTS;
    p.admit_depth = ADMIT_DEPTH;
    return p;
}

// One 128-bit read-out port, unpacked from the Verilated wide word.
template <typename Wide>
Row row_of(const Wide& wide) {
    Row row{};
    for (unsigned i = 0; i < row.size(); i++) {
        row[i] = static_cast<uint8_t>((wide[i / 4] >> (8 * (i % 4))) & 0xFFu);
    }
    return row;
}

Op op_of(ArrivalKind kind) {
    switch (kind) {
        case ArrivalKind::TMEMLD: return Op::TMEMLD;
        case ArrivalKind::TMEMZ:  return Op::TMEMZ;
        default:                  return Op::TMMA;
    }
}

// ---------------------------------------------------------------------------
// The stream sequencer, emulated.
//
// It decides off str_ready_next3 — the rd_lead-cycle lookahead the three-stage
// read-out obliges it to lead on — and the tile starts at S = C + rd_lead, with
// activation beat i indexed at S+i-rd_lead+1. `str_take` is asserted at S,
// which is where the unit loads that slot's stream countdown. Activation streams
// of consecutive TMMAs run back to back (spec section 4.6.1), which is what
// makes the pair-slot pressure real rather than nominal.
//
// It also emulates `start_gap`: every take here IS its op's start cycle, so the
// window is the single take cycle — and a TMEMLD is deliberately excluded, as
// the real sequencer excludes it (its burst drives the scratchpad port under the
// grant on that very cycle, so the request must stay asserted).
//
// It reads the reference's prediction of str_*, not the DUT's output: a real
// sequencer sees those wires during the cycle it must drive the index (which is
// why the unit leaves the index port combinational), and a harness cannot
// sample a DUT and drive it in the same instant. Nothing in a comparison comes
// from the prediction.
// ---------------------------------------------------------------------------
class Sequencer {
public:
    Sequencer(const Params& params, double take_density)
        : p_(params), take_density_(take_density) {}

    // Fills the take and read-index fields of `in`, given what the unit will
    // present this cycle.
    void drive(Inputs& in, const Comb& view, bool owns_port, std::mt19937& rng) {
        std::uniform_real_distribution<double> unif(0.0, 1.0);
        if (!armed_ && cadence_ == 0 && view.str_valid && view.str_ready_next3 &&
            unif(rng) < take_density_) {
            const bool legal = view.str_cmd.op != Op::TMEMLD || owns_port;
            if (legal) {
                armed_ = true;
                uses_slot_ = view.str_uses_slot;
                op_ = view.str_cmd.op;
                if (uses_slot_) {
                    a_slot_ = view.str_slot;
                    a_delay_ = 1;
                    a_left_ = p_.dim;
                    take_in_ = p_.rd_lead;
                    cadence_ = p_.dim;
                } else {
                    // No buffer read, so no lead: an overwrite op is taken on
                    // the cycle it is decided. The next start may land on this
                    // move's CHAIN POINT and no sooner -- the cycle after its
                    // last SMEM cycle, which for a TMEMLD is the last beat of
                    // its burst. Taking sooner would restart the burst engine
                    // mid-burst, which the real sequencer's order countdown
                    // makes unreachable.
                    take_in_ = 0;
                    cadence_ = op_ == Op::TMEMLD ? p_.burst_beats() : 1u;
                }
            }
        }
        in.str_take = armed_ && take_in_ == 0;
        in.start_gap = in.str_take && op_ != Op::TMEMLD;
        if (a_delay_ == 0 && a_left_ > 0) {
            in.a_rd_en = true;
            in.a_rd_slot = a_slot_;
            in.a_rd_row = p_.dim - a_left_;
        }
    }

    // Advances one LOGICAL cycle, after `in` has been committed.
    void advance(const Inputs& in) {
        if (a_delay_ > 0) {
            a_delay_--;
        } else if (in.a_rd_en) {
            a_left_--;
        }
        if (in.str_take) {
            armed_ = false;
            takes_++;
            if (uses_slot_) streams_++;
        } else if (armed_ && take_in_ > 0) {
            take_in_--;
        }
        if (cadence_ > 0) cadence_--;
    }

    bool idle() const { return !armed_ && a_left_ == 0; }
    uint64_t takes() const { return takes_; }
    uint64_t streams() const { return streams_; }

private:
    Params p_;
    double take_density_;
    bool armed_ = false;
    bool uses_slot_ = false;
    Op op_ = Op::TMMA;
    unsigned take_in_ = 0;
    unsigned cadence_ = 0;
    unsigned a_slot_ = 0;
    unsigned a_delay_ = 0;
    unsigned a_left_ = 0;
    uint64_t takes_ = 0;
    uint64_t streams_ = 0;
};

// ---------------------------------------------------------------------------
struct Scenario {
    std::string name;
    ArrivalStormConfig arrivals;
    StallStormConfig stalls;
    bool freezes = false;
    // Share of TMMAs whose activation base repeats the previous one's — the
    // MM_TMMA8 idiom's shape, which costs a full refetch like any other fill.
    double repeat_a_share = 0.0;
    // Per-cycle probability the sequencer takes an op it is allowed to take.
    double take_density = 0.9;
    // Read-port contention: probability a cycle asserts smem_port_busy_q, and
    // how long an assertion is held.
    double busy_density = 0.0;
    unsigned busy_hold = 1;
    // Probability a cycle asserts inflight_full_q. The downstream in-flight
    // queue is sized so a correct cluster never reaches it, but the unit honors
    // it as an admit gate regardless — because seq_take while full is an
    // interface violation — so it needs to be driven somewhere.
    double inflight_full_density = 0.0;
    size_t ops = 0;
};

struct ScenarioResult {
    std::optional<Divergence> divergence;
    uint64_t logical = 0;
    uint64_t real = 0;
    uint64_t comparisons = 0;
    uint64_t frozen = 0;
    uint64_t fills = 0;
    uint64_t bursts = 0;
    uint64_t reads = 0;
    uint64_t busy_denials = 0;
    uint64_t slots_full = 0;
    uint64_t inflight_blocks = 0;
    uint64_t takes = 0;
    uint64_t plane_commits = 0;
    bool mutation_fired = false;
};

ScenarioResult run_scenario(const Scenario& scenario, uint32_t seed,
                            Mutation mutation) {
    const Params p = defaults();
    ScenarioResult result;

    // The arrival contract as the storm's earliest-start rule: the arrival head
    // presents at most one op per cycle. Everything else about the spacing is
    // the storm's.
    ArrivalStorm storm(
        scenario.arrivals,
        [](const Arrival* previous, ArrivalKind) -> uint64_t {
            return previous == nullptr ? 0 : previous->start_cycle + 1;
        },
        seed ^ 0x5EA1C0DEu);
    std::vector<Arrival> arrivals = storm.generate(scenario.ops);

    // A repeated activation base is a property of the OP STREAM, not of the
    // spacing, so it is applied here rather than pushed into the storm: with
    // probability repeat_a_share a TMMA repeats the previous TMMA's base.
    {
        std::mt19937 rng(seed ^ 0xA1105EEDu);
        std::uniform_real_distribution<double> unif(0.0, 1.0);
        uint32_t last_a = 0;
        bool have_last = false;
        for (Arrival& arrival : arrivals) {
            if (arrival.kind != ArrivalKind::TMMA) continue;
            if (have_last && unif(rng) < scenario.repeat_a_share) {
                arrival.a_base = last_a;
            }
            last_a = arrival.a_base;
            have_last = true;
        }
    }

    StallStorm stalls;
    if (scenario.freezes) {
        stalls = StallStorm(scenario.stalls, seed ^ 0xD1CEDu);
    }

    Model reference(p);
    Sequencer sequencer(p, scenario.take_density);
    const uint32_t data_seed = seed ^ 0x5EED1234u;

    // The bank row a fill or a burst addressed last logical cycle, presented on
    // smem_rd_data_q this one.
    tensor_stage_tb::BankRow pending_row{};
    // The plane commit each take owes, as (logical cycle whose reference step
    // predicts the commit cycle's plane, slot): a take at S is committed on
    // S + 1 + TENSOR_ARRAY_IN_STAGE, whose plane is the flops after S +
    // TENSOR_ARRAY_IN_STAGE.
    std::deque<std::pair<uint64_t, unsigned>> commits;
    uint64_t logical_now = 0;
    unsigned busy_left = 0;
    size_t next_arrival = 0;
    Cmd held_cmd;
    bool held_valid = false;

    const uint64_t arrivals_end = arrivals.back().start_cycle + 64;
    const uint64_t total_logical = arrivals_end + scenario.ops * 64 + 512;

    using Harness = LockstepHarness<Vtensor_stage, Inputs>;
    Harness::Config config;
    config.combinational_names = {
        "str_valid",   "str_cmd",  "str_slot",   "str_uses_slot",
        "str_ready",   "str_ready_next3",        "smem_rd_en", "smem_rd_addr",
        "smem_req",    "seq_take", "smem_acquire"};
    // Three of the eleven fold the global freeze — the outgoing pulses. The
    // show-ahead view and the request LEVEL deliberately do NOT (the request is
    // a pure function of committed state, matching the timing model, where only
    // the grant register is gated), so they are declined on frozen cycles
    // rather than pinned to a value the contract does not name.
    config.frozen_combinational = {
        SignalValue::dont_care(), SignalValue::dont_care(),
        SignalValue::dont_care(), SignalValue::dont_care(),
        SignalValue::dont_care(), SignalValue::dont_care(),
        SignalValue::flag(false), SignalValue::dont_care(),
        SignalValue::dont_care(), SignalValue::flag(false),
        SignalValue::flag(false)};
    config.registered_names = {"smem_owned_q", "a_rd_valid_q", "a_rd_data_q",
                               "burst_data_valid_q"};
    // One signal per weight plane row, after the four above.
    for (unsigned s = 0; s < p.slots; s++) {
        for (unsigned r = 0; r < p.dim; r++) {
            config.registered_names.push_back("w_plane_q[slot " +
                                              std::to_string(s) + " row " +
                                              std::to_string(r) + "]");
        }
    }
    config.seed = seed;
    config.mutation = mutation;

    Harness::Callbacks callbacks;

    callbacks.stimulus = [&](std::mt19937& rng, uint64_t logical) -> Inputs {
        std::uniform_real_distribution<double> unif(0.0, 1.0);
        Inputs in;
        logical_now = logical;

        // The arrival head: an op is presented from its start cycle and HELD
        // until the unit admits it, which is tensor_cmd_fe's show-ahead
        // contract. Deferring rather than dropping is what keeps a busy
        // streamer from silently thinning the op stream.
        if (!held_valid && next_arrival < arrivals.size() &&
            logical >= arrivals[next_arrival].start_cycle) {
            const Arrival& arrival = arrivals[next_arrival];
            Cmd cmd;
            cmd.op = op_of(arrival.kind);
            cmd.warp = arrival.warp & 0x7u;
            cmd.effective_row = arrival.effective_row & 0xFFFu;
            cmd.tmma_hi = arrival.tmma_hi;
            // The operand rule (spec 4.6.1 C1): every base is bank-row aligned.
            // The storm draws on the 256 B tile stride, which is a fortiori
            // aligned and gives consecutive tiles consecutive section 2.2 keys.
            cmd.a_base = arrival.a_base & 0x7F00u;
            cmd.b_base = arrival.b_base & 0x7F00u;
            held_cmd = cmd;
            held_valid = true;
            ++next_arrival;
        }
        in.seq_valid = held_valid;
        if (held_valid) in.seq_cmd = held_cmd;
        in.inflight_full = unif(rng) < scenario.inflight_full_density;
        in.smem_rd_data = pending_row;

        // Read-port contention, held for a run of cycles so the request level
        // is denied across a whole acquisition window rather than for one edge.
        if (busy_left > 0) {
            --busy_left;
            in.smem_port_busy = true;
        } else if (unif(rng) < scenario.busy_density) {
            busy_left = scenario.busy_hold - 1;
            in.smem_port_busy = true;
        }

        // What the unit will present this cycle, from the reference. The
        // sequencer's start decision and its beat-0 index land on the same
        // cycle, which is what the combinational index port exists for.
        Inputs probe = in;
        const Comb view = reference.comb(probe, /*stall=*/false);
        sequencer.drive(in, view, reference.owns_port(), rng);

        // Legality the generator owns rather than the DUT.
        if (in.str_take && !reference.may_take_tmemld(view)) {
            throw std::logic_error(
                "lockstep_tensor_stage: the sequencer tried to take without an "
                "admitted view, or to burst a TMEMLD without a committed grant");
        }
        if (in.a_rd_en && !reference.a_read_defined(in)) {
            throw std::logic_error(
                "lockstep_tensor_stage: an activation read was aimed at a slot "
                "whose section 2.2 key no fill has established");
        }

        // Coverage, and the freeze aim: freezes are worth most on the cycles
        // where a fill, a take and a read-out are all live at once.
        if (view.smem_rd_en) ++result.reads;
        if (view.seq_take && in.seq_valid && in.seq_cmd.op == Op::TMMA) {
            ++result.fills;
        }
        if (in.str_take && view.str_valid && view.str_cmd.op == Op::TMEMLD) {
            ++result.bursts;
        }
        if (in.str_take && view.str_valid && view.str_uses_slot) {
            commits.push_back(
                {logical + rtl_replay::kTensorArrayInStage, view.str_slot});
        }
        if (view.smem_req && !reference.owns_port() && in.smem_port_busy) {
            ++result.busy_denials;
        }
        if (reference.slots_in_use() == p.slots) ++result.slots_full;
        if (in.inflight_full && in.seq_valid && !view.seq_take) {
            ++result.inflight_blocks;
        }
        if (view.smem_rd_en || view.seq_take || in.str_take || in.a_rd_en) {
            stalls.mark_event();
        }
        return in;
    };

    callbacks.drive = [&](Vtensor_stage& dut, const Inputs& in) {
        dut.seq_valid_q = in.seq_valid ? 1 : 0;
        dut.seq_cmd_q = in.seq_cmd.packed();
        dut.inflight_full_q = in.inflight_full ? 1 : 0;
        dut.a_rd_en = in.a_rd_en ? 1 : 0;
        dut.a_rd_slot = static_cast<uint8_t>(in.a_rd_slot);
        dut.a_rd_row = static_cast<uint8_t>(in.a_rd_row);
        dut.smem_port_busy_q = in.smem_port_busy ? 1 : 0;
        dut.str_take = in.str_take ? 1 : 0;
        dut.start_gap = in.start_gap ? 1 : 0;
        for (unsigned w = 0; w < p.banks; w++) {
            uint32_t word = 0;
            for (unsigned b = 0; b < 4; b++) {
                word |= static_cast<uint32_t>(in.smem_rd_data[w * 4 + b])
                        << (8 * b);
            }
            dut.smem_rd_data_q[w] = word;
        }
    };

    callbacks.reference = [&](const Inputs& in, Sample& comb, Sample& expect) {
        const Comb c = reference.comb(in, /*stall=*/false);
        comb[0] = SignalValue::flag(c.str_valid);
        // The admitted view's fields are qualified by str_valid; nothing says
        // what they carry without one.
        comb[1] = c.str_valid ? SignalValue::scalar(c.str_cmd.packed())
                              : SignalValue::dont_care();
        comb[2] = c.str_valid ? SignalValue::scalar(c.str_slot)
                              : SignalValue::dont_care();
        comb[3] = c.str_valid ? SignalValue::flag(c.str_uses_slot)
                              : SignalValue::dont_care();
        comb[4] = c.str_valid ? SignalValue::flag(c.str_ready)
                              : SignalValue::dont_care();
        comb[5] = c.str_valid ? SignalValue::flag(c.str_ready_next3)
                              : SignalValue::dont_care();
        comb[6] = SignalValue::flag(c.smem_rd_en);
        comb[7] = c.smem_rd_en ? SignalValue::scalar(c.smem_rd_addr)
                               : SignalValue::dont_care();
        comb[8] = SignalValue::flag(c.smem_req);
        comb[9] = SignalValue::flag(c.seq_take);
        comb[10] = SignalValue::flag(c.smem_acquire);

        // The arrival head advances on the admit, which is what seq_take means.
        if (c.seq_take) held_valid = false;
        sequencer.advance(in);

        reference.step(in, /*stall=*/false);
        const RegOut& r = reference.out();
        expect[0] = SignalValue::flag(r.smem_owned);
        expect[1] = SignalValue::flag(r.a_rd_valid);
        expect[2] = (r.a_rd_valid && r.a_rd_data_known)
                        ? SignalValue::words32(r.a_rd_data.data(), p.dim)
                        : SignalValue::dont_care();
        expect[3] = SignalValue::flag(r.burst_data_valid);
        // A plane row is predicted wherever the reference knows its fill: from
        // the edge its bank row is written until its slot's next fill decision.
        for (unsigned s = 0; s < p.slots; s++) {
            for (unsigned row = 0; row < p.dim; row++) {
                expect[4 + s * p.dim + row] =
                    reference.w_row_known(s, row)
                        ? SignalValue::words32(reference.w_row(s, row).data(),
                                               p.dim)
                        : SignalValue::dont_care();
            }
        }
        // On a commit cycle the whole plane must be predicted, or the compare
        // the array depends on would be declined exactly where it matters.
        while (!commits.empty() && commits.front().first <= logical_now) {
            const unsigned slot = commits.front().second;
            if (commits.front().first < logical_now) {
                throw std::logic_error(
                    "lockstep_tensor_stage: a plane commit check was skipped");
            }
            for (unsigned row = 0; row < p.dim; row++) {
                if (!reference.w_row_known(slot, row)) {
                    throw std::logic_error(
                        "lockstep_tensor_stage: the reference does not know "
                        "the weight plane on a tile's commit cycle, so the "
                        "plane compare there would be vacuous");
                }
            }
            ++result.plane_commits;
            commits.pop_front();
        }

        // The scratchpad answers one cycle later, from the address-keyed
        // generator: the bytes the DUT is driven with and the bytes the
        // reference consumes are the same function of the same address.
        if (c.smem_rd_en) {
            for (unsigned i = 0; i < p.row_bytes(); i++) {
                pending_row[i] =
                    rtl_replay::generated_byte(data_seed, c.smem_rd_addr + i);
            }
        }
    };

    callbacks.sample_combinational = [&](const Vtensor_stage& dut, Sample& got) {
        const bool str_valid = dut.str_valid != 0;
        const bool uses_slot = dut.str_uses_slot != 0;
        got[0] = SignalValue::flag(str_valid);
        got[1] = str_valid ? SignalValue::scalar(dut.str_cmd)
                           : SignalValue::dont_care();
        got[2] = str_valid ? SignalValue::scalar(dut.str_slot)
                           : SignalValue::dont_care();
        got[3] = str_valid ? SignalValue::flag(uses_slot)
                           : SignalValue::dont_care();
        got[4] = str_valid ? SignalValue::flag(dut.str_ready != 0)
                           : SignalValue::dont_care();
        got[5] = str_valid ? SignalValue::flag(dut.str_ready_next3 != 0)
                           : SignalValue::dont_care();
        const bool rd_en = dut.smem_rd_en != 0;
        got[6] = SignalValue::flag(rd_en);
        got[7] = rd_en ? SignalValue::scalar(dut.smem_rd_addr)
                       : SignalValue::dont_care();
        got[8] = SignalValue::flag(dut.smem_req != 0);
        got[9] = SignalValue::flag(dut.seq_take != 0);
        got[10] = SignalValue::flag(dut.smem_acquire != 0);
    };

    callbacks.sample_registered = [&](const Vtensor_stage& dut, Sample& got) {
        const bool a_valid = dut.a_rd_valid_q != 0;
        got[0] = SignalValue::flag(dut.smem_owned_q != 0);
        got[1] = SignalValue::flag(a_valid);
        got[2] = a_valid ? SignalValue::words32(row_of(dut.a_rd_data_q).data(),
                                                p.dim)
                         : SignalValue::dont_care();
        got[3] = SignalValue::flag(dut.burst_data_valid_q != 0);
        // Every plane row, every cycle: the reference declines what it does not
        // know, and the frozen-cycle hold check compares all of them.
        for (unsigned s = 0; s < p.slots; s++) {
            for (unsigned row = 0; row < p.dim; row++) {
                Row bytes{};
                const unsigned word0 = (s * p.dim + row) * (p.dim / 4u);
                for (unsigned i = 0; i < p.dim; i++) {
                    bytes[i] = static_cast<uint8_t>(
                        (dut.w_plane_q[word0 + i / 4] >> (8 * (i % 4))) & 0xFFu);
                }
                got[4 + s * p.dim + row] = SignalValue::words32(bytes.data(), p.dim);
            }
        }
    };

    callbacks.active = [](const Inputs& in) {
        return in.seq_valid || in.str_take || in.a_rd_en;
    };

    Harness harness(config, callbacks, stalls);
    result.divergence = harness.run(total_logical);
    result.logical = harness.logical_cycle();
    result.real = harness.real_cycle();
    result.comparisons = harness.comparisons();
    result.frozen = stalls.frozen_cycles();
    result.mutation_fired = harness.mutation_fired();
    result.takes = sequencer.takes();
    // The storm's own self-check only means something over a complete run: a
    // mutation gate stops at the first divergence, which can be the first real
    // cycle, and a one-cycle sample is not a freeze pattern.
    if (!result.divergence.has_value()) {
        stalls.self_check();
    }

    if (mutation == Mutation::NONE && !result.divergence.has_value()) {
        if (next_arrival != arrivals.size() || held_valid) {
            throw std::logic_error(
                "lockstep_tensor_stage: the run ended with arrivals never "
                "admitted -- the drain never completed");
        }
        if (!sequencer.idle()) {
            throw std::logic_error(
                "lockstep_tensor_stage: the run ended mid-stream");
        }
    }
    return result;
}

std::vector<Scenario> build_scenarios(size_t ops) {
    const StallStormConfig no_stall{};
    const StallStormConfig sparse{0.10, 0.35, 1, 2};
    const StallStormConfig dense{0.35, 0.75, 1, 4};
    const StallStormConfig bursty{0.04, 0.90, 5, 12};

    ArrivalStormConfig dense_tmma;
    dense_tmma.num_warps = 4;
    dense_tmma.back_to_back = 0.9;   // the arrival port's one-per-cycle ceiling
    dense_tmma.max_jitter = 6;
    dense_tmma.tmemld_share = 0.0;
    dense_tmma.tmemz_share = 0.0;
    dense_tmma.row_align = 1;
    dense_tmma.operand_span = 0x2000;
    dense_tmma.operand_stride = 0x100;

    ArrivalStormConfig mixed = dense_tmma;
    mixed.tmemld_share = 0.15;
    mixed.tmemz_share = 0.15;
    mixed.back_to_back = 0.6;
    mixed.max_jitter = 20;

    std::vector<Scenario> scenarios;
    const auto add = [&](const char* name, const ArrivalStormConfig& arrivals,
                         const StallStormConfig& stalls, bool freezes,
                         double repeat_a_share, double take_density,
                         double busy_density, unsigned busy_hold,
                         double inflight_full_density) {
        Scenario scenario;
        scenario.name = name;
        scenario.arrivals = arrivals;
        scenario.stalls = stalls;
        scenario.freezes = freezes;
        scenario.repeat_a_share = repeat_a_share;
        scenario.take_density = take_density;
        scenario.busy_density = busy_density;
        scenario.busy_hold = busy_hold;
        scenario.inflight_full_density = inflight_full_density;
        scenario.ops = ops;
        scenarios.push_back(std::move(scenario));
    };

    // The mutation gate runs one iteration, so the first scenario is the one
    // with everything live at once: every perturbation the harness can apply is
    // observable inside it.
    add("repeat-a-heavy/dense-stall/contended", dense_tmma, dense, true, 0.7,
        0.9, 0.15, 4, 0.10);
    add("repeat-a-heavy/no-stall", dense_tmma, no_stall, false, 0.7, 0.95, 0.0,
        1, 0.0);
    // All-distinct bases, so every fill walks a fresh pair of tiles.
    add("distinct-a/sparse-stall", dense_tmma, sparse, true, 0.0, 0.95, 0.05, 2,
        0.0);
    // Take-side backpressure: the sequencer starts far fewer tiles than the
    // arrivals offer, so admitted ops pile up and fills stall on slot capacity.
    add("take-starvation/burst-stall", dense_tmma, bursty, true, 0.4, 0.08, 0.0,
        1, 0.0);
    // Overwrite ops interleaved: the TMEMLD non-overlap rule and the TMEMZ
    // no-slot path, against fills that want the same read ports.
    add("mixed-ops/dense-stall", mixed, dense, true, 0.5, 0.9, 0.10, 3, 0.0);
    add("mixed-ops/contended-port", mixed, sparse, true, 0.3, 0.9, 0.35, 8, 0.25);
    return scenarios;
}

}  // namespace

int main(int argc, char** argv) {
    Verilated::commandArgs(argc, argv);
    LockstepOptions options;
    try {
        options = parse_lockstep_options(
            argc, argv,
            "lockstep_tensor_stage: drives constrained-random legal op mixes, "
            "take-side backpressure and read-port contention into "
            "rtl/core/tensor_stage.sv and a contract reference side, comparing "
            "every declared output every cycle.");
    } catch (const std::exception& error) {
        std::cerr << "lockstep_tensor_stage: " << error.what() << "\n";
        return 2;
    }

    const uint64_t iterations = options.iterations != 0 ? options.iterations : 2;
    const std::vector<Scenario> scenarios = build_scenarios(60);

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
                std::cerr << "lockstep_tensor_stage: scenario " << scenario.name
                          << " seed 0x" << std::hex << seed << std::dec << ": "
                          << error.what() << "\n";
                return 2;
            }
            totals.logical += result.logical;
            totals.real += result.real;
            totals.comparisons += result.comparisons;
            totals.frozen += result.frozen;
            totals.fills += result.fills;
            totals.bursts += result.bursts;
            totals.reads += result.reads;
            totals.busy_denials += result.busy_denials;
            totals.slots_full += result.slots_full;
            totals.inflight_blocks += result.inflight_blocks;
            totals.takes += result.takes;
            totals.plane_commits += result.plane_commits;
            mutation_fired = mutation_fired || result.mutation_fired;
            if (result.divergence.has_value()) {
                std::cout << "SCENARIO " << scenario.name << " seed=0x"
                          << std::hex << seed << std::dec << "\n";
                return report_divergence(*result.divergence);
            }
        }
    }

    if (options.mutation != Mutation::NONE && !mutation_fired) {
        std::cerr << "lockstep_tensor_stage: --mutate="
                  << mutation_name(options.mutation)
                  << " never found a cycle to perturb; the gate did not run\n";
        return 2;
    }

    // The vacuity self-check: a sweep that never ran a fill, never burst, never
    // filled the pair slots and never had the read port denied proved nothing
    // about the corners it exists to reach, however many cycles it burned.
    if (options.mutation == Mutation::NONE) {
        if (totals.fills == 0 || totals.bursts == 0 ||
            totals.slots_full == 0 || totals.busy_denials == 0 ||
            totals.inflight_blocks == 0 || totals.frozen == 0 ||
            totals.plane_commits == 0) {
            std::cerr << "lockstep_tensor_stage: the sweep never reached a fill ("
                      << totals.fills << "), a TMEMLD burst (" << totals.bursts
                      << "), full pair slots (" << totals.slots_full
                      << "), a denied grant (" << totals.busy_denials
                      << "), an admit blocked by the in-flight gate ("
                      << totals.inflight_blocks << "), a frozen cycle ("
                      << totals.frozen << ") or a checked plane commit ("
                      << totals.plane_commits << ")\n";
            return 2;
        }
    }

    std::cout << "LOCKSTEP tensor_stage PASS seed=0x" << std::hex << options.seed
              << std::dec << " iterations=" << iterations
              << " scenarios=" << scenarios.size()
              << " logical_cycles=" << totals.logical
              << " real_cycles=" << totals.real
              << " frozen_cycles=" << totals.frozen
              << " fills=" << totals.fills
              << " bursts=" << totals.bursts << " reads=" << totals.reads
              << " takes=" << totals.takes
              << " plane_commits=" << totals.plane_commits
              << " slots_full_cycles=" << totals.slots_full
              << " grant_denied_cycles=" << totals.busy_denials
              << " inflight_blocked_cycles=" << totals.inflight_blocks
              << " signal_comparisons=" << totals.comparisons << "\n";
    return 0;
}
