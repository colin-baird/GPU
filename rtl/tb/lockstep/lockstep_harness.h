// lockstep_harness — the generic random lockstep cosim wrapper (ladder rung
// L3, rtl/CLAUDE.md).
//
// ONE process holds the Verilated DUT and a C++ reference side, drives BOTH
// from the same per-cycle stimulus, and compares every declared output every
// cycle. The harness owns the three things every unit in this tree shares --
// the clock, the synchronous active-low reset, and the registered `stall`
// freeze (driven through drive_stall(), which covers every replica of a
// unit whose freeze pin is a vector) -- so a unit contributes only four
// small things: its input vector,
// its port wiring, its reference, and its legality model.
//
// TIME. `stall` splits time in two, exactly as it does for the L2 replays and
// the directed TBs. LOGICAL cycles are the ones the unit accepts; REAL cycles
// are clock edges. A frozen real cycle re-presents the same input vector
// unchanged (the producer freezes on the same wire the consumer does), does not
// step the reference, and must leave every registered output unchanged. The
// freeze is therefore something both sides see identically by construction
// rather than by agreement, which is the one property a lockstep cannot get
// from comparison.
//
// EXPECTATION CONVENTION. `reference(in, ...)` is stepped once per logical
// cycle and states what the DUT will present when that cycle's edge fires:
//   - the COMBINATIONAL group is what is on the wires DURING the cycle
//     (sampled after the falling edge, before the rising one);
//   - the REGISTERED group is what the flops hold AFTER the edge, which is what
//     a consumer sees during the NEXT logical cycle.
// A sim stage object stepped one cycle at a time produces exactly that pair,
// which is why it is the convention rather than a harness preference. A
// reference that cannot predict a signal this cycle sets it to DON'T CARE
// (lockstep_support.h) -- explicitly: `reference()` must ASSIGN every declared
// signal every cycle. The harness deliberately hands it last cycle's buffer
// rather than a cleared one, so a signal left unassigned surfaces as a stale
// prediction and a loud divergence instead of as a silently skipped check.
//
// Combinational expectations are compared on EVERY real cycle, frozen ones
// included, because a combinational backward wire in this tree is USUALLY a
// function of the held inputs and not of `stall` (tensor_mem.sv's header states
// this for `rd_stall`: the global freeze is deliberately not folded into it).
// A unit whose combinational output DOES fold the freeze -- a decrement pulse
// that must not fire on a frozen cycle (timing_discipline.md rows 16 and 22) --
// declares that by supplying `Config::frozen_combinational`: the value its
// combinational group carries on a frozen real cycle, compared there instead of
// the reference's prediction for the logical cycle. Leaving it empty keeps the
// held-inputs reading, so a unit that never thought about the question cannot
// accidentally opt out of the check.
#pragma once

#include "lockstep_storms.h"
#include "lockstep_support.h"
#include "stall_pin.h"

#include <cstdint>
#include <functional>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace rtl_lockstep {

template <typename Dut, typename Inputs>
class LockstepHarness {
public:
    // Per-cycle stimulus: the input vector for logical cycle `logical`. May
    // draw from the harness RNG and from whatever legality model the caller
    // keeps; this is also where a TB marks schedule-event cycles on the stall
    // storm.
    using StimulusFn = std::function<Inputs(std::mt19937&, uint64_t)>;
    // Wire one input vector onto the DUT's ports.
    using DriveFn = std::function<void(Dut&, const Inputs&)>;
    // Step the reference one logical cycle and fill its combinational and
    // registered expectations.
    using ReferenceFn = std::function<void(const Inputs&, Sample&, Sample&)>;
    // Read the DUT's declared combinational / registered outputs.
    using SampleFn = std::function<void(const Dut&, Sample&)>;
    // True if this input vector drives anything at all. Used only by the
    // DUT_INPUT_DROP mutation, to find a cycle where withholding the inputs is
    // observable.
    using ActiveFn = std::function<bool(const Inputs&)>;

    struct Callbacks {
        StimulusFn stimulus;
        DriveFn drive;
        ReferenceFn reference;
        SampleFn sample_combinational;
        SampleFn sample_registered;
        ActiveFn active;
    };

    struct Config {
        // Declared signal names, in the order the sample/reference callbacks
        // fill them. The names are what a divergence report prints, so they
        // are the DUT's port names.
        std::vector<std::string> combinational_names;
        std::vector<std::string> registered_names;
        // What the combinational group carries on a FROZEN real cycle, for a
        // unit whose combinational outputs fold the global freeze. Empty (the
        // default) means they do not: the reference's prediction is compared on
        // frozen and unfrozen cycles alike. When supplied it must be one entry
        // per combinational name; a DON'T CARE entry declines the check for
        // that one signal.
        Sample frozen_combinational;
        uint32_t seed = 0;
        Mutation mutation = Mutation::NONE;
    };

    // `stalls` is borrowed, not owned: a TB marks schedule events on it from
    // inside its stimulus callback, so it has to outlive the harness and be
    // reachable without going through it.
    LockstepHarness(Config config, Callbacks callbacks, StallStorm& stalls)
        : config_(std::move(config)), callbacks_(std::move(callbacks)),
          stalls_(&stalls), rng_(config_.seed) {
        comb_expect_.resize(config_.combinational_names.size());
        comb_got_.resize(config_.combinational_names.size());
        if (!config_.frozen_combinational.empty() &&
            config_.frozen_combinational.size() !=
                config_.combinational_names.size()) {
            throw std::invalid_argument(
                "lockstep harness: frozen_combinational must have one entry per "
                "declared combinational signal");
        }
        reg_expect_.resize(config_.registered_names.size());
        prev_reg_expect_.resize(config_.registered_names.size());
        reg_got_.resize(config_.registered_names.size());
        held_.resize(config_.registered_names.size());
        reset();
    }

    Dut& dut() { return dut_; }
    std::mt19937& rng() { return rng_; }

    // Two held-reset edges, the convention every TB in this tree uses, then
    // logical and real time both start at 0.
    void reset() {
        dut_.rst_n = 0;
        rtl_replay::drive_stall(dut_, false);
        callbacks_.drive(dut_, Inputs{});
        tick();
        tick();
        dut_.rst_n = 1;
        callbacks_.sample_registered(dut_, held_);
        logical_ = 0;
        real_ = 0;
        pending_ = false;
    }

    // Runs `logical_cycles` accepted cycles. Returns the first divergence, or
    // nullopt if the two sides agreed on every declared signal every cycle.
    std::optional<Divergence> run(uint64_t logical_cycles) {
        const uint64_t stop = logical_ + logical_cycles;
        const Inputs idle{};
        while (logical_ < stop) {
            if (!pending_) {
                inputs_ = callbacks_.stimulus(rng_, logical_);
                step_reference();
                pending_ = true;
            }

            const bool frozen = stalls_->freeze();

            bool dut_stall = frozen;
            if (frozen && config_.mutation == Mutation::FREEZE_SKEW &&
                !mutation_fired_) {
                // The DUT alone is released while the harness still treats the
                // cycle as frozen: the hold check below must catch it.
                dut_stall = false;
                mutation_fired_ = true;
            }

            bool drop = false;
            if (!frozen && config_.mutation == Mutation::DUT_INPUT_DROP &&
                !mutation_fired_ && callbacks_.active &&
                callbacks_.active(inputs_)) {
                drop = true;
                mutation_fired_ = true;
            }
            callbacks_.drive(dut_, drop ? idle : inputs_);
            rtl_replay::drive_stall(dut_, dut_stall);

            dut_.clk = 0;
            dut_.eval();
            if (!config_.combinational_names.empty()) {
                callbacks_.sample_combinational(dut_, comb_got_);
                // A freeze-folding combinational group carries its declared
                // frozen value on a frozen cycle; the reference's prediction is
                // for the logical cycle, which this one is not.
                const Sample& comb_expect =
                    (frozen && !config_.frozen_combinational.empty())
                        ? config_.frozen_combinational
                        : comb_expect_;
                if (const auto divergence = compare(config_.combinational_names,
                                                    comb_expect, comb_got_)) {
                    return divergence;
                }
            }

            dut_.clk = 1;
            dut_.eval();
            callbacks_.sample_registered(dut_, reg_got_);

            if (frozen) {
                for (size_t i = 0; i < reg_got_.size(); ++i) {
                    if (reg_got_[i] != held_[i]) {
                        return Divergence{real_, logical_,
                                          config_.registered_names[i] +
                                              " (frozen cycle must hold)",
                                          held_[i].text(), reg_got_[i].text()};
                    }
                }
            } else if (const auto divergence = compare(config_.registered_names,
                                                       reg_expect_, reg_got_)) {
                return divergence;
            }

            held_ = reg_got_;
            ++real_;
            if (!frozen) {
                ++logical_;
                pending_ = false;
            }
        }
        return std::nullopt;
    }

    uint64_t logical_cycle() const { return logical_; }
    uint64_t real_cycle() const { return real_; }
    uint64_t comparisons() const { return comparisons_; }
    bool mutation_fired() const { return mutation_fired_; }

private:
    void tick() {
        dut_.clk = 0;
        dut_.eval();
        dut_.clk = 1;
        dut_.eval();
    }

    void step_reference() {
        prev_reg_expect_.swap(reg_expect_);
        callbacks_.reference(inputs_, comb_expect_, reg_expect_);

        if (config_.mutation == Mutation::REF_VALUE && !mutation_fired_) {
            // The widest predicted signal, so the perturbation lands on a data
            // word wherever one is being predicted rather than on whichever
            // qualifier happens to be declared first.
            size_t target = reg_expect_.size();
            for (size_t i = 0; i < reg_expect_.size(); ++i) {
                if (!reg_expect_[i].care() || reg_expect_[i].size() == 0) continue;
                if (target == reg_expect_.size() ||
                    reg_expect_[i].size() > reg_expect_[target].size()) {
                    target = i;
                }
            }
            if (target != reg_expect_.size()) {
                reg_expect_[target].flip_low_bit();
                mutation_fired_ = true;
            }
        }
        if (config_.mutation == Mutation::REF_SHIFT && !mutation_fired_) {
            // Substitute the previous cycle's prediction at the first cycle
            // where the two actually differ on a predicted signal, so the
            // one-cycle skew is guaranteed to be observable rather than
            // landing in a run of identical idle expectations.
            for (size_t i = 0; i < reg_expect_.size(); ++i) {
                if (prev_reg_expect_[i].care() && reg_expect_[i].care() &&
                    prev_reg_expect_[i] != reg_expect_[i]) {
                    reg_expect_ = prev_reg_expect_;
                    mutation_fired_ = true;
                    break;
                }
            }
        }
    }

    std::optional<Divergence> compare(const std::vector<std::string>& names,
                                      const Sample& expected, const Sample& got) {
        for (size_t i = 0; i < names.size(); ++i) {
            if (!expected[i].care()) continue;
            ++comparisons_;
            if (expected[i] != got[i]) {
                return Divergence{real_, logical_, names[i], expected[i].text(),
                                  got[i].text()};
            }
        }
        return std::nullopt;
    }

    Config config_;
    Callbacks callbacks_;
    StallStorm* stalls_;
    Dut dut_;
    std::mt19937 rng_;

    Inputs inputs_{};
    bool pending_ = false;
    Sample comb_expect_;
    Sample comb_got_;
    Sample reg_expect_;
    Sample prev_reg_expect_;
    Sample reg_got_;
    Sample held_;

    uint64_t logical_ = 0;
    uint64_t real_ = 0;
    uint64_t comparisons_ = 0;
    bool mutation_fired_ = false;
};

} // namespace rtl_lockstep
