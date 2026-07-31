// lockstep_support — the value/expectation vocabulary the lockstep comparator
// works in, plus the command line every lockstep executable shares.
//
// The comparator compares DECLARED SIGNALS, not structs: a DUT and a reference
// agree when, for every signal the harness was told to watch, the reference's
// prediction for this cycle equals what the DUT presented. A reference is
// allowed to DECLINE a prediction (`SignalValue::dont_care()`), and that is not
// a loophole -- a reference forced to predict every output every cycle would
// either be a copy of the DUT or a liar. The honest cases are real and
// contractual: tensor_array's `out_row_idx_q` rides a no-reset pipe whose
// contents mean nothing while `out_row_valid_q` is low, and tensor_mem's
// `rd_data_q` is qualified the same way, so no contract says what either holds
// there.
//
// Divergence reporting is the L2 replay's, unchanged: one machine-greppable
// line, then stop. Two harnesses that report the same thing two ways make the
// tooling downstream of them guess.
#pragma once

#include "replay_support.h"

#include "gpu_sim/types.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace rtl_lockstep {

using rtl_replay::Divergence;
using rtl_replay::report_divergence;

// Widest declared signal: one full TMEM row (TMEM_BANKS INT32 columns) is the
// widest thing either shipped unit presents at its boundary.
constexpr size_t MAX_SIGNAL_WORDS = gpu_sim::TMEM_BANKS;

// One declared signal's value for one cycle -- or the reference's admission
// that it cannot predict this signal this cycle.
class SignalValue {
public:
    // A default-constructed value is DON'T CARE, so a reference that simply
    // leaves a signal alone declines to predict it rather than accidentally
    // asserting zero.
    SignalValue() = default;

    static SignalValue dont_care() { return SignalValue{}; }
    static SignalValue flag(bool value) { return scalar(value ? 1u : 0u); }

    static SignalValue scalar(uint64_t value) {
        SignalValue out;
        out.care_ = true;
        out.count_ = 1;
        out.words_[0] = value;
        return out;
    }

    // A multi-word signal. Every element is narrowed to its low 32 bits, which
    // is the width of every wide port in this tree (INT32 accumulators, INT32
    // TMEM columns) and is what lets a signed C++ value and an unsigned
    // Verilated word be compared without either side sign-extending first.
    template <typename T>
    static SignalValue words32(const T* values, size_t count) {
        if (count > MAX_SIGNAL_WORDS) {
            // Silently truncating would quietly stop comparing the tail of a
            // wide port, which is the one failure a comparator must not have.
            throw std::length_error(
                "lockstep signal wider than MAX_SIGNAL_WORDS");
        }
        SignalValue out;
        out.care_ = true;
        out.count_ = static_cast<uint8_t>(count);
        for (size_t i = 0; i < count; ++i) {
            out.words_[i] = static_cast<uint32_t>(values[i]);
        }
        return out;
    }

    bool care() const { return care_; }
    size_t size() const { return count_; }

    bool operator==(const SignalValue& other) const {
        if (care_ != other.care_ || count_ != other.count_) return false;
        for (size_t i = 0; i < count_; ++i) {
            if (words_[i] != other.words_[i]) return false;
        }
        return true;
    }
    bool operator!=(const SignalValue& other) const { return !(*this == other); }

    std::string text() const;

    // Corrupts this value by one bit -- the REF_VALUE mutation's perturbation,
    // applied to a reference EXPECTATION so that a live comparator must report
    // it.
    void flip_low_bit() {
        if (count_ != 0) words_[0] ^= 1u;
    }

private:
    bool care_ = false;
    uint8_t count_ = 0;
    std::array<uint64_t, MAX_SIGNAL_WORDS> words_{};
};

// One cycle's declared signals, indexed by the position of the signal's name
// in the group the harness was constructed with.
using Sample = std::vector<SignalValue>;

// Deliberate perturbations (the comparator's self-check). Each one breaks
// exactly one thing -- never both sides the same way -- so a harness that is
// actually comparing must report a divergence. All four are applied by the
// harness itself rather than by a unit's TB, which is what makes them a check
// of the HARNESS.
enum class Mutation {
    NONE,
    // The reference's registered expectation is held one cycle past the point
    // where it would have changed: a timing error with correct values.
    REF_SHIFT,
    // One bit flipped in one reference expectation: a value error with correct
    // timing.
    REF_VALUE,
    // One cycle's input vector is withheld from the DUT while the reference
    // still receives it: proves the DUT is actually being driven.
    DUT_INPUT_DROP,
    // One frozen cycle is released on the DUT's `stall` pin alone: proves the
    // freeze is compared rather than assumed.
    FREEZE_SKEW
};

struct LockstepOptions {
    uint32_t seed = 0x10C57E9u;
    // Scenario repetitions. 0 means "the executable's tier-1 default", which
    // is what keeps the per-commit sweep short; tier 2 cranks this.
    uint64_t iterations = 0;
    Mutation mutation = Mutation::NONE;
};

// Parses the shared command line. Throws std::invalid_argument on a bad or
// unknown argument; prints usage and exits 0 on --help.
LockstepOptions parse_lockstep_options(int argc, char** argv,
                                       const char* program_description);

const char* mutation_name(Mutation mutation);

} // namespace rtl_lockstep
