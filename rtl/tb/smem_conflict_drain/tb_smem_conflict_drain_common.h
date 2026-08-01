// Scenario suite for smem_conflict_drain, shared by the real TB and the L1
// mutation gate's driver (the two differ only in which Verilated model they
// name). Written against spec §5.7's bank-conflict serialization and the
// reference model in smem_conflict_drain_model.h, never against the RTL.
//
// WHAT A SCENARIO CHECKS. The cell is combinational, so a "cycle" here is one
// evaluation: the runner supplies `residual`, `lane_word` and `lane_oob`, reads
// back `serve` and the per-bank routing, and registers `residual &= ~serve`
// itself — the state the consumer owns. Every step is checked three ways:
//
//   1. Structurally, from the header's own guarantee list: serve is a subset
//      of residual; a non-empty residual always retires someone (liveness —
//      without it the drain would hang rather than answer wrongly); every
//      selected bank retires exactly ONE distinct word; unselected banks'
//      output slices read zero.
//   2. Against the reference model's per-step masks, which pin WHICH lanes
//      retire, not merely how many — the leader-election rule (lowest-indexed
//      residual lane per bank) is invisible to a count.
//   3. Against the total step count, which is spec §5.7's bank-conflict degree
//      and therefore the unit occupancy the timing model charges. The count is
//      taken from the model's declarative form (max distinct words per bank)
//      as well as its iterative one, so a loop-shape error cannot be mirrored
//      by the thing checking it.
//
// NO ELECTED WORD CROSSES THE BOUNDARY, so the checks reconstruct one. The cell
// publishes `bank_row` and `bank_oob` but not the word they came from — naming a
// word by an elected index is exactly the muxing shape the cell's routing exists
// to avoid. What is still fully observable, and what the per-bank checks below
// therefore pin, is:
//
//   * WHICH lane leads a bank — the LOWEST-INDEXED lane the DUT itself served on
//     that bank. Every lane retiring on a bank carries the elected word, and the
//     leader is the lowest residual lane of the bank, so the lowest SERVED lane
//     on a bank IS the leader. The per-step serve set is therefore a complete
//     statement of the leader-election rule, and it is compared against the
//     model's, which derives the leader independently.
//   * WHICH word it elected — that leader's own `lane_word` entry, from the
//     stimulus rather than from any port.
//   * `bank_row` is that word's row field, and `bank_oob` is that leader's
//     `lane_oob` bit. Both are recomputed from the DUT's own served set, so a
//     reference model that had mis-sliced either would not be believed.
//
// LANE_OOB IS AN INPUT, and the cell only ROUTES it: the range rule belongs to
// the consumer (smem_unit derives it from the word bits above the scratchpad's
// in-range field), and this cell delivers the leader's bit on the leader's bank.
// Every scenario but one drives the consumer's derivation
// (`lane_oob_mask()` == word >= kSizeWords) so the two agree by construction;
// scenario_bank_oob_is_the_leaders_bit deliberately drives an INCONSISTENT mask
// instead, because a routing claim about a one-hot leader vector is only
// distinguishable from an OR or an AND across the served cohort when the cohort
// disagrees.
//
// The runner caps the drain at a step per lane plus one. A cell that fails to
// retire its leader never empties the mask, and a hanging TB reports nothing;
// the cap turns that into an ordinary assertion failure.
#pragma once

#include "catch.hpp"

#include "smem_conflict_drain_model.h"

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace smem_drain_tb {

using smem_drain_model::kBanks;
using smem_drain_model::kBankRowW;
using smem_drain_model::kBankSelW;
using smem_drain_model::kLanes;
using smem_drain_model::kWordIdxW;
using smem_drain_model::kWordMask;
using smem_drain_model::LaneWords;
using smem_drain_model::Step;

// Reachability bookkeeping: a suite that never produced a broadcast merge or
// never reached the worst case would pass everything below and mean nothing.
struct Coverage {
    uint64_t drains = 0;
    uint64_t broadcast_merges = 0;   // a step retiring more lanes than banks it used
    uint64_t deferrals = 0;          // a step leaving residual behind
    uint64_t worst_case_degrees = 0; // a drain of kLanes steps
    uint64_t out_of_range_words = 0;
    uint64_t multi_bank_steps = 0;   // a step using more than one bank
    uint64_t oob_bank_steps = 0;     // a step electing an out-of-range word
    uint64_t mixed_oob_steps = 0;    // ...alongside an in-range one, same step
};

// What the cell actually drives. Deliberately NOT the model's Step: the cell
// publishes no elected word and no elected lane, so a shape carrying those
// fields would invite a comparison against slots nothing had filled in.
struct DutStep {
    uint32_t serve = 0;
    uint32_t bank_sel = 0;
    uint32_t bank_oob = 0;
    std::array<uint32_t, kBanks> bank_row{};
};

// Cheap deterministic PRNG so the TB has no <random> version dependence. The
// bare LCG state is finalized through an xorshift-multiply before it is
// returned: an LCG's low bits have a period as short as 2, so a caller taking
// `value & 1` or `value % 8` off the raw state gets a fixed cycle rather than
// a choice -- and a regime generator that picks its bank count that way stops
// exercising half of them.
inline uint32_t next_rand(uint32_t& state) {
    state = state * 1664525u + 1013904223u;
    uint32_t x = state;
    x ^= x >> 16;
    x *= 2246822519u;
    x ^= x >> 13;
    return x;
}

inline std::string hex(uint32_t value) {
    static const char* digits = "0123456789abcdef";
    std::string out = "0x";
    for (int shift = 28; shift >= 0; shift -= 4) {
        out.push_back(digits[(value >> shift) & 0xFu]);
    }
    return out;
}

// One evaluation of the cell. `lane_oob` is driven explicitly so a scenario can
// present a mask the words do not imply (see the header); every caller but the
// routing scenario passes smem_drain_model::lane_oob_mask(lane_word).
template <typename Dut>
DutStep evaluate(Dut& dut, uint32_t residual, const LaneWords& lane_word,
                 uint32_t lane_oob) {
    dut.residual = residual;
    dut.lane_oob = lane_oob;
    for (int i = 0; i < kLanes; i++) {
        smem_drain_model::set_field(&dut.lane_word[0], i, kWordIdxW,
                                    lane_word[i] & kWordMask);
    }
    dut.eval();

    DutStep out;
    out.serve = static_cast<uint32_t>(dut.serve);
    out.bank_sel = static_cast<uint32_t>(dut.bank_sel);
    out.bank_oob = static_cast<uint32_t>(dut.bank_oob);
    for (int b = 0; b < kBanks; b++) {
        out.bank_row[b] =
            smem_drain_model::get_field(&dut.bank_row[0], b, kBankRowW);
    }
    return out;
}

// The consumer's derivation of lane_oob, which is what the cell is owed.
template <typename Dut>
DutStep evaluate(Dut& dut, uint32_t residual, const LaneWords& lane_word) {
    return evaluate(dut, residual, lane_word,
                    smem_drain_model::lane_oob_mask(lane_word));
}

// The word a bank served this step, RECONSTRUCTED from the DUT's own output:
// the lowest-indexed lane the DUT retired on that bank. That lane is the bank's
// leader (the leader is the lowest residual lane of its bank and it carries the
// elected word, so no lower lane of that bank can have retired), which is what
// makes this the elected identity even though no port names it. Returns -1 when
// the DUT retired nobody on the bank.
inline int served_leader_of(uint32_t serve, const LaneWords& lane_word,
                            int bank) {
    for (int i = 0; i < kLanes; i++) {
        if (((serve >> i) & 1u) == 0u) continue;
        if (smem_drain_model::bank_of(lane_word[i] & kWordMask) ==
            static_cast<uint32_t>(bank)) {
            return i;
        }
    }
    return -1;
}

// The structural guarantees and the model comparison, in one pass with no
// allocation on the passing path (the random sweeps run this millions of
// times). Returns an empty string when the step is sound.
inline std::string step_fault(uint32_t residual, const LaneWords& lane_word,
                              uint32_t lane_oob, const DutStep& got,
                              const Step& want) {
    if ((got.serve & ~residual) != 0u) {
        return "serve is not a subset of residual: serve=" + hex(got.serve) +
               " residual=" + hex(residual);
    }
    if (residual != 0u && got.serve == 0u) {
        return "a non-empty residual retired nobody (the drain would hang): "
               "residual=" + hex(residual);
    }
    if (got.bank_sel != want.bank_sel) {
        return "bank_sel " + hex(got.bank_sel) + " != " + hex(want.bank_sel);
    }
    // The per-step served set is the whole statement of the leader-election
    // rule: it names WHICH lanes retire, and therefore which lane spoke for
    // each bank, not merely how many retired.
    if (got.serve != want.serve) {
        return "serve " + hex(got.serve) + " != " + hex(want.serve);
    }
    // Per-bank: the served cohort's own word, reconstructed from the DUT's
    // output rather than taken from the model, and the two routing ports read
    // off it.
    std::array<int, kBanks> leader{};
    std::array<uint32_t, kBanks> served_word{};
    for (int b = 0; b < kBanks; b++) {
        leader[b] = served_leader_of(got.serve, lane_word, b);
        served_word[b] = leader[b] < 0
            ? 0u : (lane_word[leader[b]] & kWordMask);
    }
    for (int b = 0; b < kBanks; b++) {
        const bool selected = ((got.bank_sel >> b) & 1u) != 0u;
        if (!selected) {
            if (got.bank_row[b] != 0u || ((got.bank_oob >> b) & 1u) != 0u) {
                return "unselected bank " + std::to_string(b) +
                       " does not read zero";
            }
            if (leader[b] >= 0) {
                return "lane " + std::to_string(leader[b]) +
                       " retired against unselected bank " + std::to_string(b);
            }
            continue;
        }
        if (leader[b] < 0) {
            return "bank " + std::to_string(b) +
                   " is selected but retired nobody";
        }
        // Leadership: the lowest lane the DUT served on this bank must be the
        // lowest RESIDUAL lane of the bank, which is the rule spec §5.7 states.
        if (static_cast<uint32_t>(leader[b]) != want.bank_lane[b]) {
            return "bank " + std::to_string(b) + " was led by lane " +
                   std::to_string(leader[b]) + ", not by its lowest residual "
                   "lane " + std::to_string(want.bank_lane[b]);
        }
        if (served_word[b] != want.bank_word[b]) {
            return "bank " + std::to_string(b) + " served word " +
                   hex(served_word[b]) + " != " + hex(want.bank_word[b]);
        }
        // bank_row is the served word's row field, sliced here rather than
        // taken from the model so a model that also mis-sliced would not agree.
        const uint32_t row_field =
            (served_word[b] >> kBankSelW) & ((1u << kBankRowW) - 1u);
        if (got.bank_row[b] != row_field) {
            return "bank " + std::to_string(b) + " row " +
                   hex(got.bank_row[b]) + " is not word " +
                   hex(served_word[b]) + "'s row field";
        }
        // bank_oob is the LEADER's range verdict, routed onto the leader's
        // bank. Taken from the lane_oob actually driven, so this holds whether
        // or not the mask agrees with the words (see the header).
        const uint32_t want_oob = (lane_oob >> leader[b]) & 1u;
        if (((got.bank_oob >> b) & 1u) != want_oob) {
            return "bank " + std::to_string(b) + " oob " +
                   std::to_string((got.bank_oob >> b) & 1u) + " is not lane " +
                   std::to_string(leader[b]) + "'s verdict " +
                   std::to_string(want_oob);
        }
    }
    // One distinct word per selected bank, and no served lane outside a
    // selected bank: the property that keeps a bank from being asked for two
    // rows in the same cycle.
    for (int i = 0; i < kLanes; i++) {
        const uint32_t word = lane_word[i] & kWordMask;
        const uint32_t bank = smem_drain_model::bank_of(word);
        const bool served = ((got.serve >> i) & 1u) != 0u;
        if (served) {
            if (((got.bank_sel >> bank) & 1u) == 0u) {
                return "lane " + std::to_string(i) +
                       " retired against an unselected bank";
            }
            if (served_word[bank] != word) {
                return "lane " + std::to_string(i) +
                       " retired on a different word than its bank served";
            }
            continue;
        }
        if (!smem_drain_model::lane_set(residual, i)) continue;
        // A deferred lane must be deferred FOR A REASON: its bank is claimed
        // by a different word. Anything else is a dropped lane.
        if (((got.bank_sel >> bank) & 1u) == 0u || served_word[bank] == word) {
            return "lane " + std::to_string(i) +
                   " was deferred with no conflicting claim on its bank";
        }
    }
    return std::string();
}

// The whole drain, with the consumer's `residual <= residual & ~serve` in the
// loop. Returns the step count; fails the test case on the first unsound step.
template <typename Dut>
uint32_t run_drain(Dut& dut, uint32_t active_mask, const LaneWords& lane_word,
                   Coverage* cov = nullptr) {
    REQUIRE(active_mask != 0u);  // §2.6: an executing instruction has one
    const std::vector<Step> want = smem_drain_model::drain(active_mask, lane_word);
    const uint32_t lane_oob = smem_drain_model::lane_oob_mask(lane_word);

    uint32_t residual = active_mask;
    uint32_t steps = 0;
    const uint32_t cap = static_cast<uint32_t>(kLanes) + 1u;
    while (residual != 0u) {
        if (steps >= cap) {
            FAIL("the drain did not empty its residual within "
                 << cap << " steps: residual=" << hex(residual)
                 << " active_mask=" << hex(active_mask));
        }
        const DutStep got = evaluate(dut, residual, lane_word, lane_oob);
        const Step& expect = want[steps];
        const std::string fault =
            step_fault(residual, lane_word, lane_oob, got, expect);
        if (!fault.empty()) {
            FAIL("step " << steps << " of an access with active_mask "
                 << hex(active_mask) << ": " << fault);
        }
        if (cov != nullptr) {
            const int served = __builtin_popcount(got.serve);
            const int banks_used = __builtin_popcount(got.bank_sel);
            if (served > banks_used) cov->broadcast_merges++;
            if (banks_used > 1) cov->multi_bank_steps++;
            if ((residual & ~got.serve) != 0u) cov->deferrals++;
            if (got.bank_oob != 0u) {
                cov->oob_bank_steps++;
                if ((got.bank_sel & ~got.bank_oob) != 0u) {
                    cov->mixed_oob_steps++;
                }
            }
        }
        residual &= ~got.serve;
        steps++;
    }

    // The count is the spec's bank-conflict degree, stated two independent
    // ways. A drain that answered the right lanes in the wrong number of steps
    // would charge the timing model the wrong occupancy.
    const uint32_t declarative =
        smem_drain_model::conflict_degree(active_mask, lane_word);
    const uint32_t iterative =
        smem_drain_model::iterative_degree(active_mask, lane_word);
    REQUIRE(declarative == iterative);
    if (steps != declarative) {
        FAIL("the access drained in " << steps << " steps; spec §5.7's "
             << "bank-conflict degree is " << declarative
             << " (active_mask " << hex(active_mask) << ")");
    }
    if (cov != nullptr) {
        cov->drains++;
        if (steps == static_cast<uint32_t>(kLanes)) cov->worst_case_degrees++;
        for (int i = 0; i < kLanes; i++) {
            if (smem_drain_model::lane_set(active_mask, i) &&
                !smem_drain_model::word_in_range(lane_word[i] & kWordMask)) {
                cov->out_of_range_words++;
                break;
            }
        }
    }
    return steps;
}

// An empty residual is the consumer's idle cycle, and it is a legal input:
// nothing is elected, nothing retires, and every bank's routing slice reads
// zero. The all-zero corner of the "unselected banks read zero" guarantee, and
// the one input on which an undriven output would be most likely to survive
// unnoticed. lane_oob is driven arbitrarily here rather than derived: with no
// leader anywhere, no bank may pick up a range verdict from any lane.
template <typename Dut>
void scenario_empty_residual(Dut& dut) {
    uint32_t rng = 0x0D15EA5Eu;
    for (int trial = 0; trial < 32; trial++) {
        LaneWords w{};
        for (int i = 0; i < kLanes; i++) {
            w[i] = next_rand(rng) & kWordMask;
        }
        const uint32_t oob = (trial == 0) ? 0u
                           : (trial == 1) ? 0xFFFFFFFFu : next_rand(rng);
        const DutStep got = evaluate(dut, 0u, w, oob);
        INFO("idle trial " << trial << " lane_oob " << hex(oob));
        REQUIRE(got.serve == 0u);
        REQUIRE(got.bank_sel == 0u);
        REQUIRE(got.bank_oob == 0u);
        for (int b = 0; b < kBanks; b++) {
            REQUIRE(got.bank_row[b] == 0u);
        }
    }
}

// Every lane the same word.
inline LaneWords uniform_words(uint32_t word) {
    LaneWords w{};
    w.fill(word & kWordMask);
    return w;
}

// ---- scenarios ---------------------------------------------------------

// Spec §5.7: "consecutive words fall in consecutive banks, so a stride-1
// access pattern hits all 32 banks exactly once and serializes in one cycle."
template <typename Dut>
void scenario_stride1(Dut& dut) {
    for (uint32_t base : {0u, 1u, 31u, 1000u, kWordMask - 31u}) {
        LaneWords w{};
        for (int i = 0; i < kLanes; i++) {
            w[i] = (base + static_cast<uint32_t>(i)) & kWordMask;
        }
        INFO("stride-1 base " << hex(base));
        // All 32 banks claimed in one step, every lane its own bank's leader —
        // and each bank's row port carries THAT lane's word, so a routing net
        // crossed between banks shows up here even though every bank is busy.
        const DutStep got = evaluate(dut, 0xFFFFFFFFu, w);
        REQUIRE(got.serve == 0xFFFFFFFFu);
        REQUIRE(got.bank_sel == 0xFFFFFFFFu);
        for (int i = 0; i < kLanes; i++) {
            const uint32_t bank = smem_drain_model::bank_of(w[i]);
            REQUIRE(got.bank_row[bank] == smem_drain_model::row_of(w[i]));
            REQUIRE(((got.bank_oob >> bank) & 1u) ==
                    (smem_drain_model::word_in_range(w[i]) ? 0u : 1u));
        }
        REQUIRE(run_drain(dut, 0xFFFFFFFFu, w) == 1u);
    }
}

// Spec §5.7: "Conflict-free or fully-broadcast = 1". Every lane reads the same
// word, so one leader plus 31 merges retire the whole warp in one step — and
// exactly ONE bank is driven, not 32.
template <typename Dut>
void scenario_full_broadcast(Dut& dut) {
    // 8191 is the last in-range word and 8192 the first out-of-range one, so
    // the pair also pins the range boundary bank_oob is cut at.
    for (uint32_t word : {0u, 1u, 31u, 8191u, 8192u, kWordMask}) {
        const LaneWords w = uniform_words(word);
        INFO("broadcast word " << hex(word));
        const DutStep got = evaluate(dut, 0xFFFFFFFFu, w);
        REQUIRE(got.serve == 0xFFFFFFFFu);
        REQUIRE(__builtin_popcount(got.bank_sel) == 1);
        const uint32_t bank = smem_drain_model::bank_of(word & kWordMask);
        REQUIRE(((got.bank_sel >> bank) & 1u) == 1u);
        REQUIRE(got.bank_row[bank] == smem_drain_model::row_of(word & kWordMask));
        REQUIRE(got.bank_oob ==
                (smem_drain_model::word_in_range(word & kWordMask)
                     ? 0u : (1u << bank)));
        REQUIRE(run_drain(dut, 0xFFFFFFFFu, w) == 1u);
    }
}

// Spec §5.7: "all-active-lanes-same-bank-distinct-words = popcount(active_mask)
// (32 in the fully-converged case)" — the worst case, and the one that pins
// leader election: step k must retire lane k, the lowest lane still residual,
// not some other lane holding an equally valid word.
template <typename Dut>
void scenario_worst_case_lowest_lane_first(Dut& dut) {
    for (uint32_t bank : {0u, 1u, 17u, 31u}) {
        LaneWords w{};
        for (int i = 0; i < kLanes; i++) {
            w[i] = (static_cast<uint32_t>(i) * kBanks + bank) & kWordMask;
        }
        INFO("all lanes in bank " << bank);
        uint32_t residual = 0xFFFFFFFFu;
        for (int step = 0; step < kLanes; step++) {
            const DutStep got = evaluate(dut, residual, w);
            REQUIRE(got.serve == (1u << step));            // exactly one lane
            REQUIRE(got.bank_sel == (1u << bank));         // exactly one bank
            // The words are one per row, ascending, so the row port alone says
            // WHICH lane's word was elected on each of the 32 steps.
            REQUIRE(got.bank_row[bank] == smem_drain_model::row_of(w[step]));
            REQUIRE(got.bank_oob == 0u);
            residual &= ~got.serve;
        }
        REQUIRE(residual == 0u);
        REQUIRE(run_drain(dut, 0xFFFFFFFFu, w) == 32u);
    }
}

// A bank whose residual lanes are scattered still elects the LOWEST of them,
// step after step. A cell electing the highest, or a fixed lane, drains in the
// same number of steps — only the per-step masks say which rule is in force.
template <typename Dut>
void scenario_leader_is_lowest_residual_lane(Dut& dut) {
    // Lanes 3, 7, 11, 29 all land in bank 5 with distinct words; every other
    // lane shares one broadcast word in bank 6 and retires immediately.
    LaneWords w{};
    const int conflicted[] = {3, 7, 11, 29};
    for (int i = 0; i < kLanes; i++) {
        w[i] = 6u;  // bank 6, one word: a single-step broadcast
    }
    for (int k = 0; k < 4; k++) {
        w[conflicted[k]] = static_cast<uint32_t>(k + 1) * kBanks + 5u;
    }
    uint32_t residual = 0xFFFFFFFFu;
    for (int k = 0; k < 4; k++) {
        const DutStep got = evaluate(dut, residual, w);
        INFO("step " << k);
        REQUIRE(((got.bank_sel >> 5) & 1u) == 1u);
        // The four conflicting words sit in four DISTINCT rows, so bank 5's row
        // port names which of them was elected — the same claim the elected-lane
        // port used to carry, read off the routing that survived.
        REQUIRE(got.bank_row[5] == smem_drain_model::row_of(w[conflicted[k]]));
        REQUIRE(((got.serve >> conflicted[k]) & 1u) == 1u);
        // Higher-indexed conflicting lanes must still be waiting.
        for (int j = k + 1; j < 4; j++) {
            REQUIRE(((got.serve >> conflicted[j]) & 1u) == 0u);
        }
        residual &= ~got.serve;
    }
    REQUIRE(residual == 0u);
    REQUIRE(run_drain(dut, 0xFFFFFFFFu, w) == 4u);
}

// Broadcast and conflict in the same access: a bank carrying two distinct
// words, each read by several lanes, takes two steps and merges its cohort in
// each — the merge must not swallow the second word, and the conflict must not
// suppress the merge.
template <typename Dut>
void scenario_mixed_broadcast_and_conflict(Dut& dut) {
    LaneWords w{};
    // Even lanes: word A in bank 4. Odd lanes: word B in bank 4 (distinct
    // row, same bank). Degree 2, each step retiring 16 lanes.
    const uint32_t word_a = 0u * kBanks + 4u;
    const uint32_t word_b = 9u * kBanks + 4u;
    for (int i = 0; i < kLanes; i++) {
        w[i] = (i % 2 == 0) ? word_a : word_b;
    }
    const DutStep first = evaluate(dut, 0xFFFFFFFFu, w);
    REQUIRE(first.serve == 0x55555555u);  // the even lanes, merged
    REQUIRE(first.bank_sel == (1u << 4));
    REQUIRE(first.bank_row[4] == smem_drain_model::row_of(word_a));
    const DutStep second = evaluate(dut, 0xFFFFFFFFu & ~first.serve, w);
    REQUIRE(second.serve == 0xAAAAAAAAu);  // the odd lanes
    REQUIRE(second.bank_row[4] == smem_drain_model::row_of(word_b));
    REQUIRE(run_drain(dut, 0xFFFFFFFFu, w) == 2u);

    // A three-deep bank alongside a conflict-free rest of the warp: the degree
    // is the WORST bank's, and the other banks must not extend it.
    LaneWords mixed{};
    for (int i = 0; i < kLanes; i++) {
        mixed[i] = static_cast<uint32_t>(i);  // stride-1, one word per bank
    }
    mixed[10] = 1u * kBanks + 0u;   // bank 0, second word
    mixed[20] = 2u * kBanks + 0u;   // bank 0, third word
    REQUIRE(run_drain(dut, 0xFFFFFFFFu, mixed) == 3u);
}

// A single active lane is always one step, whichever lane and whichever word —
// including the lane at each end of the vector, where an off-by-one in the
// election's index arithmetic would show.
template <typename Dut>
void scenario_single_active_lane(Dut& dut) {
    for (int lane = 0; lane < kLanes; lane++) {
        LaneWords w{};
        for (int i = 0; i < kLanes; i++) {
            w[i] = 0x2AAAAAAAu;  // garbage on every lane...
        }
        const uint32_t word = (static_cast<uint32_t>(lane) * 37u + 5u) & kWordMask;
        w[lane] = word;          // ...except the one that is active
        const uint32_t mask = 1u << lane;
        INFO("single active lane " << lane);
        const DutStep got = evaluate(dut, mask, w);
        REQUIRE(got.serve == mask);
        const uint32_t bank = smem_drain_model::bank_of(word);
        REQUIRE(got.bank_sel == (1u << bank));
        REQUIRE(got.bank_row[bank] == smem_drain_model::row_of(word));
        REQUIRE(got.bank_oob == 0u);  // every word here is in range
        REQUIRE(run_drain(dut, mask, w) == 1u);
    }
}

// Spec §2.6 / §5.7: an inactive lane "carries a stale address and is excluded
// from the residual set entirely -- it contributes no word to any bank and
// cannot inflate the conflict degree." The check is differential: the same
// active lanes, two completely different sets of garbage on the inactive ones,
// must produce identical outputs at every step.
template <typename Dut>
void scenario_inactive_lanes_are_inert(Dut& dut) {
    const uint32_t masks[] = {0x00000001u, 0x80000000u, 0x0000FFFFu,
                              0xFFFF0000u, 0xAAAAAAAAu, 0x00010001u,
                              0x12345678u, 0x7FFFFFFFu};
    uint32_t rng = 0xC0FFEE11u;
    for (uint32_t mask : masks) {
        // Active lanes all land in one bank with distinct words, so the drain
        // runs several steps and the garbage has many chances to intrude.
        LaneWords base{};
        for (int i = 0; i < kLanes; i++) {
            base[i] = (static_cast<uint32_t>(i) * kBanks + 9u) & kWordMask;
        }
        LaneWords a = base;
        LaneWords b = base;
        for (int i = 0; i < kLanes; i++) {
            if (smem_drain_model::lane_set(mask, i)) continue;
            a[i] = next_rand(rng) & kWordMask;
            b[i] = next_rand(rng) & kWordMask;
        }
        INFO("active_mask " << hex(mask));
        uint32_t residual = mask;
        while (residual != 0u) {
            // Each side drives ITS OWN derived lane_oob, so the two masks
            // differ on the inactive lanes as well: a range verdict picked up
            // from outside the residual would separate the two runs.
            const DutStep ga = evaluate(dut, residual, a);
            const DutStep gb = evaluate(dut, residual, b);
            REQUIRE(ga.serve == gb.serve);
            REQUIRE(ga.bank_sel == gb.bank_sel);
            REQUIRE(ga.bank_oob == gb.bank_oob);
            for (int bank = 0; bank < kBanks; bank++) {
                REQUIRE(ga.bank_row[bank] == gb.bank_row[bank]);
            }
            residual &= ~ga.serve;
        }
        REQUIRE(run_drain(dut, mask, a) ==
                static_cast<uint32_t>(__builtin_popcount(mask)));
        REQUIRE(run_drain(dut, mask, b) ==
                static_cast<uint32_t>(__builtin_popcount(mask)));
    }
}

// Sparse and adversarial masks over a conflict-free address pattern: whatever
// the mask, a stride-1 access is one step, and the served set is the mask.
template <typename Dut>
void scenario_sparse_masks(Dut& dut) {
    LaneWords w{};
    for (int i = 0; i < kLanes; i++) {
        w[i] = static_cast<uint32_t>(i);
    }
    uint32_t rng = 0x1BADB002u;
    for (int trial = 0; trial < 200; trial++) {
        const uint32_t mask = (trial < 3)
            ? (trial == 0 ? 1u : (trial == 1 ? 0x80000000u : 0xFFFFFFFFu))
            : (next_rand(rng) | 1u);
        const DutStep got = evaluate(dut, mask, w);
        INFO("mask " << hex(mask));
        REQUIRE(got.serve == mask);
        REQUIRE(got.bank_sel == mask);  // stride-1: lane i owns bank i
        REQUIRE(got.bank_oob == 0u);    // words 0..31 are all in range
        REQUIRE(run_drain(dut, mask, w) == 1u);
    }

    // The same masks over a still-conflict-free pattern whose banks carry
    // DISTINCT non-zero rows, and whose upper half is out of range. What the
    // stride-1 pattern above cannot see, this does: a masked-out bank must read
    // row 0 and range 0 rather than the row and verdict its (inactive) lane
    // would have asked for.
    LaneWords d{};
    for (int i = 0; i < kLanes; i++) {
        const uint32_t row = (i < 16) ? static_cast<uint32_t>(i + 1)
                                      : static_cast<uint32_t>(i + 1) + 256u;
        d[i] = (row * kBanks + static_cast<uint32_t>(i)) & kWordMask;
    }
    for (int i = 0; i < 16; i++) REQUIRE(smem_drain_model::word_in_range(d[i]));
    for (int i = 16; i < kLanes; i++) {
        REQUIRE(!smem_drain_model::word_in_range(d[i]));
    }
    for (int trial = 0; trial < 200; trial++) {
        const uint32_t mask = (trial < 3)
            ? (trial == 0 ? 1u : (trial == 1 ? 0x80000000u : 0xFFFFFFFFu))
            : (next_rand(rng) | 1u);
        const DutStep got = evaluate(dut, mask, d);
        INFO("distinct-row mask " << hex(mask));
        REQUIRE(got.serve == mask);
        REQUIRE(got.bank_sel == mask);
        REQUIRE(got.bank_oob == (mask & 0xFFFF0000u));
        for (int i = 0; i < kLanes; i++) {
            const uint32_t want_row = smem_drain_model::lane_set(mask, i)
                ? smem_drain_model::row_of(d[i]) : 0u;
            REQUIRE(got.bank_row[i] == want_row);
        }
        REQUIRE(run_drain(dut, mask, d) == 1u);
    }
}

// Spec §5.7 + smem_pkg's header: "an out-of-range lane still contributes its
// word to its bank and to the resulting cycle count; narrowing the address to
// the in-range field would alias distinct out-of-range words together and
// change the drain's length." Three obligations here: an out-of-range access
// still elects (it does not stall the drain), two DISTINCT out-of-range words
// in one bank are two steps, and two out-of-range words sharing the in-range
// row field are still two steps because the compare is full width.
template <typename Dut>
void scenario_out_of_range_lanes(Dut& dut) {
    // Every lane out of range, all in one bank, all distinct: the full 32
    // steps. A cell that skipped out-of-range lanes in its election would
    // retire nobody and hang here. Every one of those 32 steps must also carry
    // the range verdict on the one bank it selects — the consumer suppresses
    // the bank access off exactly that bit, so a verdict dropped anywhere in
    // the sequence is an out-of-range access that reaches the RAM.
    {
        LaneWords w{};
        for (int i = 0; i < kLanes; i++) {
            w[i] = (0x20000000u + static_cast<uint32_t>(i) * kBanks + 3u) & kWordMask;
            REQUIRE(!smem_drain_model::word_in_range(w[i]));
        }
        uint32_t residual = 0xFFFFFFFFu;
        for (int step = 0; step < kLanes; step++) {
            const DutStep got = evaluate(dut, residual, w);
            INFO("all-out-of-range step " << step);
            REQUIRE(got.bank_sel == (1u << 3));
            REQUIRE(got.bank_oob == (1u << 3));
            residual &= ~got.serve;
        }
        REQUIRE(residual == 0u);
        REQUIRE(run_drain(dut, 0xFFFFFFFFu, w) == 32u);
    }
    // Every lane out of range and identical: still one step (a broadcast is a
    // broadcast whether or not the word exists), and the merged cohort's single
    // bank still carries the verdict.
    {
        const LaneWords w = uniform_words(0x3FFFFFFFu);
        REQUIRE(!smem_drain_model::word_in_range(w[0]));
        const DutStep got = evaluate(dut, 0xFFFFFFFFu, w);
        REQUIRE(got.serve == 0xFFFFFFFFu);
        REQUIRE(got.bank_oob == got.bank_sel);
        REQUIRE(run_drain(dut, 0xFFFFFFFFu, w) == 1u);
    }
    // THE ALIASING CORNER. Two out-of-range words in the same bank whose
    // in-range row field (word[12:5]) is identical and whose difference lives
    // entirely above it — the bits an in-range word never has set. A merge
    // that compared the row field, or a bank row rather than the full word,
    // would fuse them into one step.
    {
        const uint32_t word_a = 0x0000'3005u;  // bank 5, row 0x80, out of range
        const uint32_t word_b = 0x0000'5005u;  // bank 5, row 0x80, different word
        REQUIRE(smem_drain_model::bank_of(word_a) == smem_drain_model::bank_of(word_b));
        REQUIRE(smem_drain_model::row_of(word_a) == smem_drain_model::row_of(word_b));
        REQUIRE(word_a != word_b);
        REQUIRE(!smem_drain_model::word_in_range(word_a));
        REQUIRE(!smem_drain_model::word_in_range(word_b));
        LaneWords w{};
        for (int i = 0; i < kLanes; i++) {
            w[i] = (i % 2 == 0) ? word_a : word_b;
        }
        const DutStep first = evaluate(dut, 0xFFFFFFFFu, w);
        // The two words share a row, so the row port cannot separate them; the
        // SERVED SET is what says word_a's cohort went first and word_b's
        // stayed residual, and it is what a row-field merge would collapse.
        REQUIRE(first.serve == 0x55555555u);
        REQUIRE(first.bank_row[5] == smem_drain_model::row_of(word_a));
        REQUIRE(first.bank_oob == (1u << 5));
        const DutStep second = evaluate(dut, ~first.serve, w);
        REQUIRE(second.serve == 0xAAAAAAAAu);
        REQUIRE(second.bank_row[5] == smem_drain_model::row_of(word_b));
        REQUIRE(second.bank_oob == (1u << 5));
        REQUIRE(run_drain(dut, 0xFFFFFFFFu, w) == 2u);
    }
    // ...and the same aliasing corner between an in-range word and an
    // out-of-range one that shares its bank and row field.
    {
        const uint32_t word_in = 0x0000'0025u;   // bank 5, row 1, in range
        const uint32_t word_out = word_in + (1u << 13);
        REQUIRE(smem_drain_model::bank_of(word_in) == smem_drain_model::bank_of(word_out));
        REQUIRE(smem_drain_model::row_of(word_in) == smem_drain_model::row_of(word_out));
        REQUIRE(smem_drain_model::word_in_range(word_in));
        REQUIRE(!smem_drain_model::word_in_range(word_out));
        LaneWords w{};
        for (int i = 0; i < kLanes; i++) {
            w[i] = (i < 16) ? word_in : word_out;
        }
        // ONE BANK, TWO STEPS, IDENTICAL ROWS — the only output that separates
        // them is bank_oob. Step 1 elects the in-range word (lane 0 leads) and
        // must NOT suppress the bank; step 2 elects the out-of-range one
        // (lane 16 leads) and must. A bank_oob wired to anything but the
        // ELECTED word — a per-bank OR over the lanes mapping to it, a sticky
        // bit, a constant — gives the same answer on both steps and fails here.
        const DutStep first = evaluate(dut, 0xFFFFFFFFu, w);
        REQUIRE(first.serve == 0x0000FFFFu);
        REQUIRE(first.bank_sel == (1u << 5));
        REQUIRE(first.bank_row[5] == smem_drain_model::row_of(word_in));
        REQUIRE(first.bank_oob == 0u);
        const DutStep second = evaluate(dut, 0xFFFF0000u, w);
        REQUIRE(second.serve == 0xFFFF0000u);
        REQUIRE(second.bank_sel == (1u << 5));
        REQUIRE(second.bank_row[5] == smem_drain_model::row_of(word_out));
        REQUIRE(second.bank_oob == (1u << 5));
        REQUIRE(run_drain(dut, 0xFFFFFFFFu, w) == 2u);
    }
    // A mixed access: half the lanes in range and conflict-free, half out of
    // range in one bank. The out-of-range half sets the degree — and every one
    // of its 16 steps carries an out-of-range verdict on bank 20 while the
    // in-range banks alongside it carry none, in the same evaluation.
    {
        LaneWords w{};
        for (int i = 0; i < 16; i++) {
            w[i] = static_cast<uint32_t>(i);
        }
        for (int i = 16; i < kLanes; i++) {
            w[i] = (0x10000000u + static_cast<uint32_t>(i - 16) * kBanks + 20u) & kWordMask;
        }
        const DutStep got = evaluate(dut, 0xFFFFFFFFu, w);
        REQUIRE(got.bank_sel == (0x0000FFFFu | (1u << 20)));
        REQUIRE(got.bank_oob == (1u << 20));
        REQUIRE(run_drain(dut, 0xFFFFFFFFu, w) == 16u);
    }
}

// bank_oob IS THE LEADER'S BIT, not a reduction over the lanes that retire on
// the bank. The cell takes lane_oob as an INPUT — the range rule belongs to the
// consumer — and its only job with it is to route each bank's leader's bit onto
// that bank. Everywhere else in this suite lane_oob is the consumer's
// derivation, under which every lane merged onto a bank necessarily shares the
// leader's verdict (equal words, equal range), so an OR, an AND and a leader
// select are indistinguishable. Here the mask is driven INCONSISTENTLY with the
// words precisely to separate them: a broadcast cohort is given mixed verdicts
// and only the leader's may come out.
template <typename Dut>
void scenario_bank_oob_is_the_leaders_bit(Dut& dut) {
    // One bank, one word, all 32 lanes merged onto lane 0. Sweeping which lane
    // carries the oob bit: only lane 0's may reach bank_oob.
    const uint32_t word = 7u * kBanks + 12u;
    const LaneWords w = uniform_words(word);
    for (int marked = 0; marked < kLanes; marked++) {
        const DutStep got = evaluate(dut, 0xFFFFFFFFu, w, 1u << marked);
        INFO("broadcast cohort, lane_oob on lane " << marked << " only");
        REQUIRE(got.serve == 0xFFFFFFFFu);
        REQUIRE(got.bank_sel == (1u << 12));
        REQUIRE(got.bank_oob == (marked == 0 ? (1u << 12) : 0u));
    }
    // ...and the complement: every lane but the leader marked out of range must
    // still leave the bank enabled. An OR would suppress it.
    {
        const DutStep got = evaluate(dut, 0xFFFFFFFFu, w, 0xFFFFFFFEu);
        REQUIRE(got.bank_oob == 0u);
    }
    // The leader alone marked, with the whole cohort in range: an AND would
    // clear it.
    {
        const DutStep got = evaluate(dut, 0xFFFFFFFFu, w, 0x00000001u);
        REQUIRE(got.bank_oob == (1u << 12));
    }
    // Leadership moves with the residual, and the verdict must move with it: as
    // the lower lanes retire out of the mask the bank's leader climbs, so the
    // bank picks up successive lanes' bits. Alternating verdicts make each step
    // distinguishable from the last.
    {
        LaneWords conflicting{};
        for (int i = 0; i < kLanes; i++) {
            conflicting[i] =
                (static_cast<uint32_t>(i) * kBanks + 12u) & kWordMask;
        }
        const uint32_t alternating = 0xAAAAAAAAu;
        uint32_t residual = 0xFFFFFFFFu;
        for (int step = 0; step < kLanes; step++) {
            const DutStep got =
                evaluate(dut, residual, conflicting, alternating);
            INFO("climbing-leader step " << step);
            REQUIRE(got.serve == (1u << step));
            REQUIRE(got.bank_sel == (1u << 12));
            REQUIRE(got.bank_oob ==
                    (((alternating >> step) & 1u) ? (1u << 12) : 0u));
            residual &= ~got.serve;
        }
        REQUIRE(residual == 0u);
    }
}

// Randomized sweeps across address-distribution regimes. Uniform 32-bit words
// almost never conflict (32 banks, 30-bit words), so the regimes that matter
// are constructed: same-bank-heavy reaches the deep-conflict tail, and
// broadcast-heavy reaches the merge path.
template <typename Dut>
void scenario_random_sweeps(Dut& dut, uint32_t seed, int per_regime,
                            Coverage* cov) {
    uint32_t rng = seed;
    for (int regime = 0; regime < 4; regime++) {
        for (int trial = 0; trial < per_regime; trial++) {
            LaneWords w{};
            switch (regime) {
                case 0: {  // uniform random full-width words
                    for (int i = 0; i < kLanes; i++) {
                        w[i] = next_rand(rng) & kWordMask;
                    }
                    break;
                }
                case 1: {  // in-range only: the addresses a legal kernel makes
                    for (int i = 0; i < kLanes; i++) {
                        w[i] = next_rand(rng) % smem_drain_model::kSizeWords;
                    }
                    break;
                }
                case 2: {  // same-bank-heavy: a few banks, many distinct words
                    const uint32_t banks_in_play = 1u + (next_rand(rng) % 4u);
                    for (int i = 0; i < kLanes; i++) {
                        const uint32_t bank = next_rand(rng) % banks_in_play;
                        const uint32_t row = next_rand(rng) % 6u;
                        // Vary the bits ABOVE the row field too, so
                        // full-word-vs-row-field compares diverge here.
                        const uint32_t high = (next_rand(rng) % 3u) << 13;
                        w[i] = (high | (row << kBankSelW) | bank) & kWordMask;
                    }
                    break;
                }
                default: {  // broadcast-heavy: a small pool of shared words
                    uint32_t pool[4];
                    for (uint32_t& word : pool) {
                        word = next_rand(rng) & kWordMask;
                    }
                    for (int i = 0; i < kLanes; i++) {
                        w[i] = pool[next_rand(rng) % 4u];
                    }
                    break;
                }
            }
            uint32_t mask = next_rand(rng);
            if ((trial & 3) == 0) mask = 0xFFFFFFFFu;
            if (mask == 0u) mask = 1u;
            run_drain(dut, mask, w, cov);
        }
    }
}

}  // namespace smem_drain_tb
