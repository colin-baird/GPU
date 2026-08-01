// Reference model for the scratchpad's bank-conflict election (spec §5.7),
// written against the SPEC rather than against smem_conflict_drain.sv, and
// self-contained (no Verilator, no gpu_sim) so any unit on the SMEM path can
// include it — the drain cell today, the shared-memory unit that registers
// `residual <= residual & ~serve` around it next.
//
// TWO INDEPENDENT STATEMENTS OF THE SAME NUMBER, on purpose:
//
//   iterative_degree() walks the residual-mask loop spec §5.7 describes
//   operationally — the loop body is exactly one evaluation of the drain cell,
//   and it is the thing that also yields the PER-STEP serve masks and routing
//   a count alone cannot check.
//
//   conflict_degree() is the spec's declarative sentence instead: "the maximum
//   (over banks) of distinct words mapping to that bank, after broadcast
//   merging, over the active lanes". It never iterates and shares no code with
//   the loop, so an error in the loop shape shows up as a disagreement between
//   the two rather than being mirrored by both.
//
// A third check lives in the TB proper, which links the simulator and compares
// both of these against gpu_sim::bank_conflict_degree() — the timing model's
// own helper, and the count the RTL is required to reproduce cycle for cycle.
//
// WORD WIDTH. Every comparison here is on the FULL 30-bit word index, never on
// the in-range field: the bank is a sub-field OF the word, so two lanes with
// the same word are necessarily in the same bank, and two distinct
// out-of-range words that happen to share a row field are two accesses, not
// one. Narrowing anywhere in this file would alias them together and change
// the step count.
#pragma once

#include <array>
#include <cstdint>
#include <vector>

namespace smem_drain_model {

// Geometry, restated from spec §5.7 / smem_pkg.sv.
constexpr int kLanes = 32;      // WARP_SIZE
constexpr int kBanks = 32;      // shared_mem_banks
constexpr int kWordIdxW = 30;   // 32-bit byte address minus the two low bits
constexpr int kBankSelW = 5;    // $clog2(kBanks)
constexpr int kBankRowW = 8;    // $clog2(8192 / kBanks)
constexpr int kLaneW = 5;       // $clog2(kLanes)
constexpr uint32_t kSizeWords = 8192;  // shared_mem_size_words

constexpr uint32_t kWordMask = (1u << kWordIdxW) - 1u;
constexpr uint32_t kRowMask = (1u << kBankRowW) - 1u;

using LaneWords = std::array<uint32_t, kLanes>;

inline uint32_t bank_of(uint32_t word) {
    return word & static_cast<uint32_t>(kBanks - 1);
}

inline uint32_t row_of(uint32_t word) {
    return (word >> kBankSelW) & kRowMask;
}

// An access is in range iff its word index is below the scratchpad's size. The
// election is blind to this — the consumer, not the cell, suppresses the bank
// access (spec §5.7's clamp-tolerant no-fault path).
inline bool word_in_range(uint32_t word) { return word < kSizeWords; }

inline bool lane_set(uint32_t mask, int lane) {
    return ((mask >> lane) & 1u) != 0u;
}

// The consumer's range rule, as a lane mask. The scratchpad's address geometry
// belongs to the consumer (smem_unit derives this from the word bits above its
// in-range field), so the election cell takes the verdict as an input rather
// than recomputing it — and this is the derivation the cell's driver owes it.
inline uint32_t lane_oob_mask(const LaneWords& lane_word) {
    uint32_t oob = 0;
    for (int i = 0; i < kLanes; i++) {
        if (!word_in_range(lane_word[i] & kWordMask)) oob |= 1u << i;
    }
    return oob;
}

// One step of the election: who retires, and the per-bank routing that
// retires them.
//
// bank_word and bank_lane are the ELECTION's own quantities — the word a bank
// serves this step and the lane that spoke for it. The cell does not publish
// either (naming a word by an elected index is the muxing shape its routing
// exists to avoid), so they are the model's internal statement of the rule:
// bank_row and bank_oob are read off bank_word, and the served set is read off
// both. A consumer that needs the elected word reconstructs it from the served
// lanes, which is what the TB does when it cross-checks the ports.
//
// bank_oob is the RANGE VERDICT of the word a bank serves. The election itself
// is blind to range (an out-of-range lane elects and merges like any other, so
// the step count stays bit-exact); this is purely the per-bank delivery of the
// bit the consumer needs to suppress the bank access.
struct Step {
    uint32_t serve = 0;
    uint32_t bank_sel = 0;
    uint32_t bank_oob = 0;
    std::array<uint32_t, kBanks> bank_word{};
    std::array<uint32_t, kBanks> bank_row{};
    std::array<uint32_t, kBanks> bank_lane{};
};

// Leader election (lowest-indexed residual lane per bank) followed by the
// broadcast merge (every residual lane whose FULL word equals its own bank's
// elected word). Lanes whose bank is claimed by a different word stay
// residual — that deferral is the conflict.
inline Step elect(uint32_t residual, const LaneWords& lane_word) {
    Step step;
    for (int i = 0; i < kLanes; i++) {
        if (!lane_set(residual, i)) continue;
        const uint32_t word = lane_word[i] & kWordMask;
        const uint32_t bank = bank_of(word);
        if (lane_set(step.bank_sel, static_cast<int>(bank))) continue;
        step.bank_sel |= 1u << bank;
        step.bank_word[bank] = word;
        step.bank_row[bank] = row_of(word);
        step.bank_lane[bank] = static_cast<uint32_t>(i);
        if (!word_in_range(word)) step.bank_oob |= 1u << bank;
        step.serve |= 1u << i;
    }
    for (int i = 0; i < kLanes; i++) {
        if (!lane_set(residual, i)) continue;
        if (lane_set(step.serve, i)) continue;
        const uint32_t word = lane_word[i] & kWordMask;
        const uint32_t bank = bank_of(word);
        if (lane_set(step.bank_sel, static_cast<int>(bank)) &&
            step.bank_word[bank] == word) {
            step.serve |= 1u << i;
        }
    }
    return step;
}

// The whole drain: `residual = active_mask`, then `residual &= ~serve` until
// empty. Terminates because a non-empty residual always elects at least its
// lowest lane, so the returned vector is never longer than kLanes.
inline std::vector<Step> drain(uint32_t active_mask, const LaneWords& lane_word) {
    std::vector<Step> steps;
    uint32_t residual = active_mask;
    while (residual != 0 && steps.size() <= static_cast<size_t>(kLanes)) {
        const Step step = elect(residual, lane_word);
        residual &= ~step.serve;
        steps.push_back(step);
    }
    return steps;
}

inline uint32_t iterative_degree(uint32_t active_mask, const LaneWords& lane_word) {
    return static_cast<uint32_t>(drain(active_mask, lane_word).size());
}

// The spec's declarative degree: max over banks of the distinct words mapping
// to that bank over the active lanes. Shares nothing with the loop above.
inline uint32_t conflict_degree(uint32_t active_mask, const LaneWords& lane_word) {
    uint32_t worst = 0;
    for (int bank = 0; bank < kBanks; bank++) {
        std::array<uint32_t, kLanes> distinct{};
        int count = 0;
        for (int i = 0; i < kLanes; i++) {
            if (!lane_set(active_mask, i)) continue;
            const uint32_t word = lane_word[i] & kWordMask;
            if (static_cast<int>(bank_of(word)) != bank) continue;
            bool seen = false;
            for (int k = 0; k < count; k++) {
                if (distinct[k] == word) {
                    seen = true;
                    break;
                }
            }
            if (!seen) distinct[count++] = word;
        }
        if (static_cast<uint32_t>(count) > worst) {
            worst = static_cast<uint32_t>(count);
        }
    }
    return worst;
}

// ---- flat-vector field access ------------------------------------------
// The RTL's ports are flat vectors (the synthesizable subset forbids unpacked
// ports): element `index` owns bits [index*width +: width]. Verilator hands
// anything wider than 64 bits over as an array of 32-bit words, which is what
// these two read and write.

inline uint32_t field_mask(int width) {
    return width >= 32 ? 0xFFFF'FFFFu : ((1u << width) - 1u);
}

inline uint32_t get_field(const uint32_t* words, int index, int width) {
    const int lo = index * width;
    const int word = lo / 32;
    const int offset = lo % 32;
    uint64_t raw = static_cast<uint64_t>(words[word]) >> offset;
    if (offset + width > 32) {
        raw |= static_cast<uint64_t>(words[word + 1]) << (32 - offset);
    }
    return static_cast<uint32_t>(raw) & field_mask(width);
}

inline void set_field(uint32_t* words, int index, int width, uint32_t value) {
    const uint32_t mask = field_mask(width);
    value &= mask;
    const int lo = index * width;
    const int word = lo / 32;
    const int offset = lo % 32;
    words[word] = (words[word] & ~(mask << offset)) | (value << offset);
    if (offset + width > 32) {
        const int carried = offset + width - 32;
        const uint32_t hi_mask = (1u << carried) - 1u;
        words[word + 1] =
            (words[word + 1] & ~hi_mask) | ((value >> (32 - offset)) & hi_mask);
    }
}

}  // namespace smem_drain_model
