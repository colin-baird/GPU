// tb_smem_conflict_drain — L1 verification of one step of the scratchpad's
// bank-conflict election (spec §5.7).
//
// The cell is combinational, so there is no clock here: the TB supplies the
// state the consumer owns (`residual`), reads the elected step, and applies
// `residual &= ~serve` itself. What is being verified is that iterating that
// loop from `residual = active_mask` empties the mask in EXACTLY the access's
// bank-conflict degree of steps — the quantity spec §5.7 charges as
// `shared_mem_bram_latency_cycles + bank_conflict_degree` — and that each step
// retires the right lanes through the right per-bank routing, not merely the
// right NUMBER of lanes.
//
// Three references, deliberately independent of one another:
//   * the spec's declarative degree (max distinct words per bank),
//   * the spec's operational residual-mask loop, and
//   * gpu_sim::bank_conflict_degree(), the timing model's own helper and the
//     count the RTL must reproduce cycle for cycle.
// The first two live in smem_conflict_drain_model.h and gate every step; the
// third is checked against them here, so a mirror that had drifted from the
// simulator would be caught rather than believed.
//
// Built twice for the rule-5 X-discipline double-run. The cell has no state,
// so the two modes can only differ if some output is left undriven on some
// input — which is exactly what a --x-assign unique build would expose.
#include "catch.hpp"

#include "tb_smem_conflict_drain_common.h"

#include "Vsmem_conflict_drain.h"
#include "verilated.h"

#include "gpu_sim/timing/shared_memory_unit.h"
#include "gpu_sim/types.h"

#include <array>
#include <cstdint>

namespace {

using namespace smem_drain_tb;

}  // namespace

TEST_CASE("SmemConflictDrain: an empty residual drives nothing",
          "[rtl][smem][drain]") {
    Vsmem_conflict_drain dut;
    scenario_empty_residual(dut);
}

TEST_CASE("SmemConflictDrain: a stride-1 access retires in one step",
          "[rtl][smem][drain]") {
    Vsmem_conflict_drain dut;
    scenario_stride1(dut);
}

TEST_CASE("SmemConflictDrain: a fully broadcast access retires in one step",
          "[rtl][smem][drain]") {
    Vsmem_conflict_drain dut;
    scenario_full_broadcast(dut);
}

TEST_CASE("SmemConflictDrain: a bank's distinct words retire lowest-lane-first",
          "[rtl][smem][drain]") {
    Vsmem_conflict_drain dut;
    scenario_worst_case_lowest_lane_first(dut);
    scenario_leader_is_lowest_residual_lane(dut);
}

TEST_CASE("SmemConflictDrain: broadcast and conflict compose in one access",
          "[rtl][smem][drain]") {
    Vsmem_conflict_drain dut;
    scenario_mixed_broadcast_and_conflict(dut);
}

TEST_CASE("SmemConflictDrain: a single active lane retires in one step",
          "[rtl][smem][drain]") {
    Vsmem_conflict_drain dut;
    scenario_single_active_lane(dut);
}

TEST_CASE("SmemConflictDrain: inactive lanes contribute nothing",
          "[rtl][smem][drain]") {
    Vsmem_conflict_drain dut;
    scenario_inactive_lanes_are_inert(dut);
}

TEST_CASE("SmemConflictDrain: sparse active masks drain conflict-free",
          "[rtl][smem][drain]") {
    Vsmem_conflict_drain dut;
    scenario_sparse_masks(dut);
}

TEST_CASE("SmemConflictDrain: out-of-range lanes participate at full word width",
          "[rtl][smem][drain]") {
    Vsmem_conflict_drain dut;
    scenario_out_of_range_lanes(dut);
}

TEST_CASE("SmemConflictDrain: bank_oob is the elected leader's range verdict",
          "[rtl][smem][drain]") {
    Vsmem_conflict_drain dut;
    scenario_bank_oob_is_the_leaders_bit(dut);
}

TEST_CASE("SmemConflictDrain: randomized accesses match the reference drain",
          "[rtl][smem][drain]") {
    Vsmem_conflict_drain dut;
    Coverage cov;
    scenario_random_sweeps(dut, 0x5E3D0A11u, 3000, &cov);
    // Reachability: the sweep is worthless if it never produced the corners
    // the directed cases target.
    REQUIRE(cov.drains >= 12000u);
    REQUIRE(cov.broadcast_merges > 0u);
    REQUIRE(cov.deferrals > 0u);
    REQUIRE(cov.multi_bank_steps > 0u);
    REQUIRE(cov.out_of_range_words > 0u);
    // ...including the routing of the range verdict itself: a sweep that only
    // ever elected in-range words would leave bank_oob stuck at zero and check
    // nothing about it.
    REQUIRE(cov.oob_bank_steps > 0u);
    REQUIRE(cov.mixed_oob_steps > 0u);
}

// The mirror-vs-simulator gate. smem_conflict_drain_model.h restates spec
// §5.7 from the spec; gpu_sim::bank_conflict_degree() is the timing model's
// implementation of the same sentence and the number the RTL is required to
// reproduce. Nothing above would notice if the two had drifted apart, so they
// are compared directly, on the same address distributions the sweeps use.
TEST_CASE("SmemConflictDrain: the reference model reproduces the timing "
          "model's conflict degree", "[rtl][smem][drain]") {
    uint32_t rng = 0xB0BACAFEu;
    // The sim helper takes BYTE addresses and forms the word index itself; a
    // 30-bit word index shifted up by two is exactly a 32-bit byte address, so
    // the round trip is lossless and the two see the same words.
    for (int trial = 0; trial < 20000; trial++) {
        LaneWords words{};
        const int regime = trial % 4;
        for (int i = 0; i < kLanes; i++) {
            switch (regime) {
                case 0: words[i] = next_rand(rng) & kWordMask; break;
                case 1: words[i] = next_rand(rng) % smem_drain_model::kSizeWords;
                        break;
                case 2: words[i] = ((next_rand(rng) % 7u) << kBankSelW) |
                                   (next_rand(rng) % 3u);
                        break;
                default: words[i] = (next_rand(rng) % 3u) * 64u + 7u; break;
            }
        }
        uint32_t mask = next_rand(rng);
        if (mask == 0u) mask = 1u;

        std::array<uint32_t, gpu_sim::WARP_SIZE> byte_addr{};
        for (int i = 0; i < kLanes; i++) {
            byte_addr[i] = words[i] << 2;
        }
        const uint32_t oracle =
            gpu_sim::bank_conflict_degree(byte_addr, kBanks, mask);
        const uint32_t declarative =
            smem_drain_model::conflict_degree(mask, words);
        const uint32_t iterative =
            smem_drain_model::iterative_degree(mask, words);
        if (oracle != declarative || oracle != iterative) {
            FAIL("trial " << trial << " mask " << hex(mask)
                 << ": gpu_sim=" << oracle << " declarative=" << declarative
                 << " iterative=" << iterative);
        }
    }
    // A misaligned byte address maps to its containing word (smem_pkg's
    // header: the low two bits are masked, which is what makes a misaligned
    // SHLD/SHST map to its containing word instead of faulting). Feeding the
    // sim helper the three off-alignment byte addresses of the same word must
    // not change its answer.
    for (uint32_t low = 0; low < 4u; low++) {
        std::array<uint32_t, gpu_sim::WARP_SIZE> byte_addr{};
        LaneWords words{};
        for (int i = 0; i < kLanes; i++) {
            words[i] = static_cast<uint32_t>(i) * kBanks + 11u;
            byte_addr[i] = (words[i] << 2) | low;
        }
        REQUIRE(gpu_sim::bank_conflict_degree(byte_addr, kBanks, 0xFFFFFFFFu) ==
                smem_drain_model::conflict_degree(0xFFFFFFFFu, words));
    }
}
