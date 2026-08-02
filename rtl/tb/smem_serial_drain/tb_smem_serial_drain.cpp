// tb_smem_serial_drain — smoke coverage for rtl/core/smem_serial_drain.sv, one
// step of the scratchpad's word-serial drain (spec §5.7).
//
// The cell is combinational and its consumer supplies the state, so the object
// under test is an ITERATION: seed the residual with the active mask, apply
// `residual &= ~serve` once per election, and count. Two references:
//
//   * The timing model's smem_distinct_word_count() is linked in as the
//     independent statement of how many elections that iteration must take. It
//     is what the sim charges, so a divergence is a cycle-count divergence.
//   * Each election's own contract, checked at every step rather than at the
//     end: serve is a subset of the residual and never empty, the leader is the
//     LOWEST residual lane, serve is exactly the residual lanes carrying the
//     leader's word (the broadcast merge), and the routing fields are the
//     leader word's low bits. The duplicate-word store winner is NOT this
//     cell's: it is elected a rank later, off the registered serve mask, by the
//     consumer that owns the drain state.
//
// THE REGISTER BETWEEN THE HALVES IS THE CONSUMER'S, and the harness stands in
// for it: one election is TWO evaluations, the first reading `leader_word` out
// of the gather half and the second driving it back in on `lw_word` — which is
// exactly `smem_unit`'s `lw_word_q`. A scenario below drives a leader word the
// gather half did NOT produce, which is what separates a genuinely registered
// boundary from a serve half that quietly re-derives its own leader.
#include "catch.hpp"

#include "Vsmem_serial_drain.h"
#include "verilated.h"

#include "gpu_sim/timing/shared_memory_unit.h"

#include "smem_tb_common.h"

#include <array>
#include <cstdint>

namespace {

using smem_tb::set_field;

constexpr int kLanes = 32;
constexpr int kBanks = 16;                 // smem_pkg::BANKS
constexpr int kSelW = 4;                   // smem_pkg::BANK_SEL_W
constexpr uint32_t kBanksU = static_cast<uint32_t>(kBanks);
constexpr uint32_t kRowMask = (1u << 9) - 1u;   // smem_pkg::BANK_ROW_W
constexpr int kWidxW = 30;
constexpr uint32_t kSizeWords = 8192;      // shared_mem_size_words

struct Step {
    uint32_t serve = 0;
    uint32_t leader_word = 0;
    uint32_t leader_bank = 0;
    uint32_t leader_row = 0;
    bool leader_oob = false;
};

class Drain {
public:
    explicit Drain(const std::array<uint32_t, kLanes>& words) : words_(words) {
        for (int i = 0; i < kLanes; i++) {
            set_field(&dut_.lane_word[0], i * kWidxW, kWidxW,
                      words_[static_cast<size_t>(i)] & 0x3FFFFFFFu);
            if (words_[static_cast<size_t>(i)] >= kSizeWords) {
                oob_ |= 1u << i;
            }
        }
        dut_.lane_oob = oob_;
    }

    // One whole election: the gather half, then the serve half against the
    // gathered word fed back through the consumer's register.
    Step step(uint32_t residual) {
        dut_.residual = residual;
        dut_.lw_word = 0;
        dut_.eval();
        Step s;
        s.leader_word = dut_.leader_word;
        s.leader_bank = s.leader_word & (kBanks - 1u);
        s.leader_row = (s.leader_word >> kSelW) & kRowMask;
        s.leader_oob = dut_.leader_oob != 0;
        s.serve = serve_against(residual, s.leader_word);
        return s;
    }

    // The serve half alone, against whatever word the consumer's register
    // holds — the boundary made drivable.
    uint32_t serve_against(uint32_t residual, uint32_t lw_word) {
        dut_.residual = residual;
        dut_.lw_word = lw_word;
        dut_.eval();
        return dut_.serve;
    }

    // Runs the whole drain, checking every election's contract, and returns the
    // number of elections it took.
    uint32_t run(uint32_t active_mask) {
        uint32_t residual = active_mask;
        uint32_t steps = 0;
        while (residual != 0u) {
            const Step s = step(residual);
            REQUIRE(s.serve != 0u);
            REQUIRE((s.serve & ~residual) == 0u);

            // The leader is the lowest residual lane, and the step is about
            // that lane's word.
            int leader = -1;
            for (int i = 0; i < kLanes; i++) {
                if (((residual >> i) & 1u) != 0u) { leader = i; break; }
            }
            REQUIRE(leader >= 0);
            const uint32_t word = words_[static_cast<size_t>(leader)];
            REQUIRE(s.leader_bank == (word & (kBanks - 1u)));
            REQUIRE(s.leader_row == ((word >> kSelW) & kRowMask));
            REQUIRE(s.leader_oob == (word >= kSizeWords));

            // Broadcast merge: exactly the residual lanes carrying that word.
            uint32_t want_serve = 0;
            for (int i = 0; i < kLanes; i++) {
                if (((residual >> i) & 1u) != 0u &&
                    words_[static_cast<size_t>(i)] == word) {
                    want_serve |= 1u << i;
                }
            }
            REQUIRE(s.serve == want_serve);

            residual &= ~s.serve;
            steps++;
            REQUIRE(steps <= 32u);
        }
        return steps;
    }

private:
    Vsmem_serial_drain dut_;
    std::array<uint32_t, kLanes> words_{};
    uint32_t oob_ = 0;
};

uint32_t sim_distinct(const std::array<uint32_t, kLanes>& words,
                      uint32_t active_mask) {
    std::array<uint32_t, kLanes> addr{};
    for (int i = 0; i < kLanes; i++) {
        addr[static_cast<size_t>(i)] = words[static_cast<size_t>(i)] << 2;
    }
    return gpu_sim::smem_distinct_word_count(addr, kBanks, active_mask);
}

}  // namespace

TEST_CASE("SmemSerialDrain: a mixed access drains in its distinct-word count",
          "[rtl][smem][drain]") {
    // Four distinct words with different-sized merge groups, deliberately
    // interleaved across the lanes so the lowest-lane leader of each step is
    // not the group's only member: lanes 0,4,8..    -> word A
    //                              lanes 1,5,9..    -> word B (same bank as A)
    //                              lanes 2,6,10..   -> word C
    //                              lane  3          -> word D
    // A and B share a bank and differ in row, which is the conflict the serial
    // drain exists for; C is in another bank entirely, which does NOT let it
    // share a cycle — one distinct word per cycle is the design.
    std::array<uint32_t, kLanes> words{};
    for (int i = 0; i < kLanes; i++) {
        uint32_t w = 0;
        switch (i % 4) {
            case 0: w = 10u * kBanksU + 5u; break;
            case 1: w = 11u * kBanksU + 5u; break;
            case 2: w = 12u * kBanksU + 9u; break;
            default:
                w = (i == 3) ? (13u * kBanksU + 14u)
                             : (12u * kBanksU + 9u);
                break;
        }
        words[static_cast<size_t>(i)] = w;
    }
    Drain drain(words);
    const uint32_t steps = drain.run(0xFFFFFFFFu);
    REQUIRE(steps == sim_distinct(words, 0xFFFFFFFFu));
    REQUIRE(steps == 4u);

    // The first step merges every lane carrying the leader's word — the
    // broadcast merge, checked here as an absolute mask rather than only
    // against the model.
    const Step first = drain.step(0xFFFFFFFFu);
    REQUIRE(first.serve == 0x11111111u);
    REQUIRE(first.leader_bank == 5u);
    REQUIRE(first.leader_row == 10u);
    REQUIRE(!first.leader_oob);
}

TEST_CASE("SmemSerialDrain: a fully broadcast access drains in one step",
          "[rtl][smem][drain]") {
    std::array<uint32_t, kLanes> words{};
    for (int i = 0; i < kLanes; i++) words[static_cast<size_t>(i)] = 77u;
    Drain drain(words);
    REQUIRE(drain.run(0xFFFFFFFFu) == 1u);
    const Step s = drain.step(0xFFFFFFFFu);
    REQUIRE(s.serve == 0xFFFFFFFFu);
}

TEST_CASE("SmemSerialDrain: the serve half answers the word it is GIVEN",
          "[rtl][smem][drain]") {
    // Lanes 0..15 carry word A, lanes 16..31 word B. The gather half elects A
    // (lane 0 leads), but the serve half is driven with B — the word the
    // consumer's register would hold on a later election. A serve half that
    // re-derived its own leader would answer A's lanes and fail here, which is
    // what makes the registered boundary a checked contract rather than a
    // comment.
    std::array<uint32_t, kLanes> words{};
    const uint32_t word_a = 10u * kBanksU + 4u;
    const uint32_t word_b = 200u * kBanksU + 4u;
    for (int i = 0; i < kLanes; i++) {
        words[static_cast<size_t>(i)] = (i < 16) ? word_a : word_b;
    }
    Drain drain(words);

    const Step gathered = drain.step(0xFFFFFFFFu);
    REQUIRE(gathered.leader_word == word_a);
    REQUIRE(gathered.serve == 0x0000FFFFu);
    REQUIRE(drain.serve_against(0xFFFFFFFFu, word_b) == 0xFFFF0000u);

    // ...and the residual still narrows what the given word can retire: a lane
    // already served cannot come back.
    REQUIRE(drain.serve_against(0x00FF0000u, word_b) == 0x00FF0000u);
    REQUIRE(drain.serve_against(0x00FF0000u, word_a) == 0u);
}

TEST_CASE("SmemSerialDrain: inactive lanes never enter the drain",
          "[rtl][smem][drain]") {
    // Distinct words in every lane, but only four lanes active: the drain must
    // take four steps, not thirty-two.
    std::array<uint32_t, kLanes> words{};
    for (int i = 0; i < kLanes; i++) {
        words[static_cast<size_t>(i)] = static_cast<uint32_t>(i) * kBanksU + 3u;
    }
    Drain drain(words);
    const uint32_t mask = (1u << 2) | (1u << 9) | (1u << 17) | (1u << 31);
    REQUIRE(drain.run(mask) == 4u);
    REQUIRE(drain.run(mask) == sim_distinct(words, mask));
}

TEST_CASE("SmemSerialDrain: an out-of-range leader is flagged, not skipped",
          "[rtl][smem][drain]") {
    // Lanes 0..15 out of range and all carrying ONE word, lanes 16..31 in
    // range carrying another. The out-of-range word still leads a step and
    // still merges — suppressing its bank access is the consumer's job — so
    // the count is two.
    std::array<uint32_t, kLanes> words{};
    for (int i = 0; i < kLanes; i++) {
        words[static_cast<size_t>(i)] =
            (i < 16) ? (kSizeWords + 41u) : (50u * kBanksU + 6u);
    }
    Drain drain(words);
    REQUIRE(drain.run(0xFFFFFFFFu) == 2u);
    REQUIRE(drain.run(0xFFFFFFFFu) == sim_distinct(words, 0xFFFFFFFFu));

    const Step first = drain.step(0xFFFFFFFFu);
    REQUIRE(first.leader_oob);
    REQUIRE(first.serve == 0x0000FFFFu);

    // ...and the in-range remainder is an ordinary step.
    const Step second = drain.step(0xFFFF0000u);
    REQUIRE(!second.leader_oob);
    REQUIRE(second.serve == 0xFFFF0000u);
    REQUIRE(second.leader_bank == 6u);
    REQUIRE(second.leader_row == 50u);
}

TEST_CASE("SmemSerialDrain: the step count matches the model over a sweep",
          "[rtl][smem][drain]") {
    smem_tb::SmemTbRng rnd(0xBEEF1234u);
    for (int trial = 0; trial < 2000; trial++) {
        std::array<uint32_t, kLanes> words{};
        const uint32_t spread = 1u + (rnd() % 8u);
        for (int i = 0; i < kLanes; i++) {
            switch (trial % 4) {
                case 0:   // a handful of distinct words, heavily merged
                    words[static_cast<size_t>(i)] = (rnd() % spread) * kBanksU + 3u;
                    break;
                case 1:   // one bank, many rows: the classic conflict
                    words[static_cast<size_t>(i)] = (rnd() % 64u) * kBanksU + 11u;
                    break;
                case 2:   // scattered, some out of range
                    words[static_cast<size_t>(i)] = rnd() % (kSizeWords * 2u);
                    break;
                default:  // stride-1, occasionally perturbed
                    words[static_cast<size_t>(i)] =
                        20u * kBanksU + static_cast<uint32_t>(i) +
                        ((rnd() % 8u) == 0u ? 64u : 0u);
                    break;
            }
        }
        const uint32_t mask = (trial % 3 == 0) ? (rnd() | 1u) : 0xFFFFFFFFu;
        Drain drain(words);
        INFO("trial " << trial);
        REQUIRE(drain.run(mask) == sim_distinct(words, mask));
    }
}
