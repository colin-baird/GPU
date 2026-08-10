// Tests for the two pure packing classifiers of the banked L1 lane<->line
// datapath (4 banks of 8 words, up to 8 lanes of arbitrary gather/scatter
// against a single bank per beat): l1_fixed_phase_beat_count — the
// architectural phased walk, what the default configuration charges — and
// l1_bank_group_beat_count — the dynamic A/B scheme, the beat lower bound an
// ideal cross-phase repacker could achieve. Also pins the SimConfig
// validation and environment seeding of the banked-port knobs.
//
// Only one bank is served per beat, so concentration packs tightly and thin
// spreading fragments — the opposite polarity from the shared-memory
// bank-conflict model, where same-bank lanes serialize. This file pins the
// PACKINGS; the charge the cache levies (the phased count, or the dynamic
// packing floored at the unconditional whole-warp beats —
// L1Cache::resolve_port_beats, no population-dependent early exit) is pinned
// in test_line_port_beats.cpp.

#include "catch.hpp"
#include "gpu_sim/config.h"
#include "gpu_sim/timing/coalescing_unit.h"

#include <array>
#include <cstdint>
#include <cstdlib>

using namespace gpu_sim;

namespace {

// Addresses default to 0xDEADBEEC (aligned garbage): any lane outside the
// mask must never contribute to the count, so a test that accidentally reads
// one lands in a bank chosen by garbage and trips the expectation.
std::array<uint32_t, WARP_SIZE> garbage_addresses() {
    std::array<uint32_t, WARP_SIZE> a{};
    a.fill(0xDEADBEECu);
    return a;
}

uint32_t mask_of_lanes(uint32_t count) {
    return count >= WARP_SIZE ? 0xFFFFFFFFu : ((1u << count) - 1u);
}

} // namespace

TEST_CASE("l1_bank_group_beat_count: single lane costs one beat under both mappings",
          "[l1_bank_cost]") {
    auto addrs = garbage_addresses();
    addrs[5] = 0x1000 + 96;  // quarter 3, word 24 (interleaved bank 0)
    CHECK(l1_bank_group_beat_count(addrs, 1u << 5, L1BankMap::QUARTER) == 1);
    CHECK(l1_bank_group_beat_count(addrs, 1u << 5, L1BankMap::INTERLEAVED) == 1);
}

TEST_CASE("l1_bank_group_beat_count: mapping selectivity on 8-lane groups",
          "[l1_bank_cost]") {
    SECTION("8 consecutive words: one quarter, all four interleaved banks") {
        // Lanes 0..7 at words 0..7 — one 32-byte quarter (1 beat), but
        // word_index & 3 cycles through every interleaved bank (2 lanes
        // each, 4 beats).
        auto addrs = garbage_addresses();
        for (uint32_t i = 0; i < 8; ++i) addrs[i] = i * 4;
        CHECK(l1_bank_group_beat_count(addrs, mask_of_lanes(8), L1BankMap::QUARTER) == 1);
        CHECK(l1_bank_group_beat_count(addrs, mask_of_lanes(8), L1BankMap::INTERLEAVED) == 4);
    }
    SECTION("16-byte stride: two lanes per quarter, one interleaved bank") {
        // Lanes 0..7 at words 0,4,8,..,28 — 2 lanes in each quarter (4
        // beats), but every word index is 0 mod 4 (1 beat interleaved).
        auto addrs = garbage_addresses();
        for (uint32_t i = 0; i < 8; ++i) addrs[i] = i * 16;
        CHECK(l1_bank_group_beat_count(addrs, mask_of_lanes(8), L1BankMap::QUARTER) == 4);
        CHECK(l1_bank_group_beat_count(addrs, mask_of_lanes(8), L1BankMap::INTERLEAVED) == 1);
    }
}

TEST_CASE("l1_bank_group_beat_count: dense balanced warp costs the unconditional four beats",
          "[l1_bank_cost]") {
    // Unit-stride 32 x 4B fills the line: 8 lanes per bank under both
    // mappings — the banked charge equals the unconditional 4-beat charge.
    auto addrs = garbage_addresses();
    for (uint32_t i = 0; i < WARP_SIZE; ++i) addrs[i] = i * 4;
    CHECK(l1_bank_group_beat_count(addrs, 0xFFFFFFFFu, L1BankMap::QUARTER) == 4);
    CHECK(l1_bank_group_beat_count(addrs, 0xFFFFFFFFu, L1BankMap::INTERLEAVED) == 4);
}

TEST_CASE("l1_bank_group_beat_count: broadcast counts per lane, not per word",
          "[l1_bank_cost]") {
    // All 32 lanes on one word: the port moves a value per lane in either
    // direction, so a broadcast still costs ceil(32/8) = 4 beats — same as
    // the unconditional charge, under both mappings.
    auto addrs = garbage_addresses();
    for (uint32_t i = 0; i < WARP_SIZE; ++i) addrs[i] = 64;
    CHECK(l1_bank_group_beat_count(addrs, 0xFFFFFFFFu, L1BankMap::QUARTER) == 4);
    CHECK(l1_bank_group_beat_count(addrs, 0xFFFFFFFFu, L1BankMap::INTERLEAVED) == 4);
}

TEST_CASE("l1_bank_group_beat_count: fragmentation worst case is seven beats",
          "[l1_bank_cost]") {
    // Quarter populations 9/9/9/5: ceil sums to 2+2+2+1 = 7, the maximum a
    // 32-lane group can cost. The same addresses are word-index multiples of
    // 8, which all alias interleaved bank 0 — 32 lanes, 4 beats.
    auto addrs = garbage_addresses();
    for (uint32_t i = 0; i < 9; ++i)  addrs[i]      = 0;    // quarter 0
    for (uint32_t i = 0; i < 9; ++i)  addrs[9 + i]  = 32;   // quarter 1
    for (uint32_t i = 0; i < 9; ++i)  addrs[18 + i] = 64;   // quarter 2
    for (uint32_t i = 0; i < 5; ++i)  addrs[27 + i] = 96;   // quarter 3
    CHECK(l1_bank_group_beat_count(addrs, 0xFFFFFFFFu, L1BankMap::QUARTER) == 7);
    CHECK(l1_bank_group_beat_count(addrs, 0xFFFFFFFFu, L1BankMap::INTERLEAVED) == 4);
}

TEST_CASE("l1_bank_group_beat_count: lanes outside the mask contribute nothing",
          "[l1_bank_cost]") {
    // Only lanes 3 and 4 are in the group; every other lane carries garbage
    // that would land in a different bank if it were miscounted.
    auto addrs = garbage_addresses();
    addrs[3] = 0;
    addrs[4] = 4;
    const uint32_t mask = (1u << 3) | (1u << 4);
    CHECK(l1_bank_group_beat_count(addrs, mask, L1BankMap::QUARTER) == 1);
    // Words 0 and 1 — two interleaved banks, one lane each.
    CHECK(l1_bank_group_beat_count(addrs, mask, L1BankMap::INTERLEAVED) == 2);
}

TEST_CASE("l1_bank_group_beat_count: only line-offset bits select the bank",
          "[l1_bank_cost]") {
    // Two groups at the same line offsets but different line bases cost the
    // same: the bank index is a pure function of byte-address bits [6:0].
    auto low = garbage_addresses();
    auto high = garbage_addresses();
    for (uint32_t i = 0; i < 8; ++i) {
        low[i] = i * 4;
        high[i] = 0x00034000u + i * 4;
    }
    for (auto map : {L1BankMap::QUARTER, L1BankMap::INTERLEAVED}) {
        CHECK(l1_bank_group_beat_count(low, mask_of_lanes(8), map) ==
              l1_bank_group_beat_count(high, mask_of_lanes(8), map));
    }
}

TEST_CASE("SimConfig validation of the banked-charge knobs", "[l1_bank_cost][config]") {
    SECTION("defaults validate") {
        SimConfig config;
        REQUIRE_NOTHROW(config.validate());
        CHECK(config.l1_banked_line_port);
        CHECK(config.l1_bank_map == "quarter");
        CHECK(config.l1_bank_packing == "phased");
        CHECK(config.line_port_beat_lanes == 8);
    }
    SECTION("both mappings validate, banked on or off") {
        for (const char* map : {"quarter", "interleaved"}) {
            for (bool banked : {false, true}) {
                SimConfig config;
                config.l1_bank_map = map;
                config.l1_banked_line_port = banked;
                REQUIRE_NOTHROW(config.validate());
            }
        }
    }
    SECTION("unknown mapping is rejected") {
        SimConfig config;
        config.l1_bank_map = "diagonal";
        REQUIRE_THROWS_AS(config.validate(), std::invalid_argument);
    }
    SECTION("banked charge requires the 8-lane beat width") {
        SimConfig config;
        config.l1_banked_line_port = true;
        config.line_port_beat_lanes = 32;
        REQUIRE_THROWS_AS(config.validate(), std::invalid_argument);
        config.line_port_beat_lanes = 8;
        REQUIRE_NOTHROW(config.validate());
    }
    SECTION("the one-beat anchor is legal only against the unconditional port") {
        SimConfig config;
        config.line_port_beat_lanes = 32;
        REQUIRE_THROWS_AS(config.validate(), std::invalid_argument);
        config.l1_banked_line_port = false;
        REQUIRE_NOTHROW(config.validate());
    }
}

TEST_CASE("Banked-charge environment seeds", "[l1_bank_cost][config]") {
    SECTION("GPU_SIM_L1_BANKED_LINE_PORT: unset true, 0 false, 1 true") {
        unsetenv("GPU_SIM_L1_BANKED_LINE_PORT");
        CHECK(l1_banked_line_port_env_default());
        setenv("GPU_SIM_L1_BANKED_LINE_PORT", "0", 1);
        CHECK_FALSE(l1_banked_line_port_env_default());
        setenv("GPU_SIM_L1_BANKED_LINE_PORT", "1", 1);
        CHECK(l1_banked_line_port_env_default());
        unsetenv("GPU_SIM_L1_BANKED_LINE_PORT");
        CHECK(l1_banked_line_port_env_default());
    }
    SECTION("GPU_SIM_L1_BANK_MAP: unset/unrecognized quarter, interleaved honored") {
        unsetenv("GPU_SIM_L1_BANK_MAP");
        CHECK(l1_bank_map_env_default() == "quarter");
        setenv("GPU_SIM_L1_BANK_MAP", "sideways", 1);
        CHECK(l1_bank_map_env_default() == "quarter");
        setenv("GPU_SIM_L1_BANK_MAP", "interleaved", 1);
        CHECK(l1_bank_map_env_default() == "interleaved");
        unsetenv("GPU_SIM_L1_BANK_MAP");
    }
}

TEST_CASE("l1_fixed_phase_beat_count: phase-order packing and serialization",
          "[l1_bank_cost][phased]") {
    SECTION("unit stride: quarter phases align with banks, interleaved phases span all four") {
        // Lanes 0..31 at words 0..31: under QUARTER each fixed phase's 8
        // lanes sit in exactly one 32-byte quarter (no repacking needed, the
        // floor 4); under INTERLEAVED every phase's words rotate through all
        // four banks (full serialization, 4 beats per phase = 16).
        auto addrs = garbage_addresses();
        for (uint32_t i = 0; i < WARP_SIZE; ++i) addrs[i] = i * 4;
        CHECK(l1_fixed_phase_beat_count(addrs, 0xFFFFFFFFu, L1BankMap::QUARTER) == 4);
        CHECK(l1_fixed_phase_beat_count(addrs, 0xFFFFFFFFu, L1BankMap::INTERLEAVED) == 16);
    }
    SECTION("16-byte stride in one phase: quarter serializes, interleaved concentrates") {
        // Lanes 0..7 at words 0,4,..,28 all live in phase 0: QUARTER touches
        // all four banks there (4 beats) plus three empty-phase beats = 7;
        // INTERLEAVED puts every word in bank 0 (1 beat) + 3 = 4.
        auto addrs = garbage_addresses();
        for (uint32_t i = 0; i < 8; ++i) addrs[i] = i * 16;
        CHECK(l1_fixed_phase_beat_count(addrs, mask_of_lanes(8), L1BankMap::QUARTER) == 7);
        CHECK(l1_fixed_phase_beat_count(addrs, mask_of_lanes(8), L1BankMap::INTERLEAVED) == 4);
    }
    SECTION("single lane and broadcast stay at the fixed-walk floor") {
        auto addrs = garbage_addresses();
        addrs[13] = 64;
        CHECK(l1_fixed_phase_beat_count(addrs, 1u << 13, L1BankMap::QUARTER) == 4);
        CHECK(l1_fixed_phase_beat_count(addrs, 1u << 13, L1BankMap::INTERLEAVED) == 4);
        for (uint32_t i = 0; i < WARP_SIZE; ++i) addrs[i] = 64;
        CHECK(l1_fixed_phase_beat_count(addrs, 0xFFFFFFFFu, L1BankMap::QUARTER) == 4);
        CHECK(l1_fixed_phase_beat_count(addrs, 0xFFFFFFFFu, L1BankMap::INTERLEAVED) == 4);
    }
    SECTION("inactive lanes contribute nothing to a phase's bank span") {
        // Phase 0 holds two active lanes in one quarter; the other six lanes
        // carry garbage that would span extra banks if miscounted.
        auto addrs = garbage_addresses();
        addrs[0] = 0;
        addrs[1] = 4;
        const uint32_t mask = 0x3u;
        CHECK(l1_fixed_phase_beat_count(addrs, mask, L1BankMap::QUARTER) == 4);
        // Words 0 and 1 are two interleaved banks inside phase 0: 2 + 3 = 5.
        CHECK(l1_fixed_phase_beat_count(addrs, mask, L1BankMap::INTERLEAVED) == 5);
    }
}

TEST_CASE("SimConfig validation and env seed of l1_bank_packing",
          "[l1_bank_cost][phased][config]") {
    SECTION("both schemes validate, unknown rejected") {
        for (const char* packing : {"dynamic", "phased"}) {
            SimConfig config;
            config.l1_bank_packing = packing;
            REQUIRE_NOTHROW(config.validate());
        }
        SimConfig config;
        config.l1_bank_packing = "greedy";
        REQUIRE_THROWS_AS(config.validate(), std::invalid_argument);
    }
    SECTION("GPU_SIM_L1_BANK_PACKING: unset/unrecognized phased, dynamic honored") {
        unsetenv("GPU_SIM_L1_BANK_PACKING");
        CHECK(l1_bank_packing_env_default() == "phased");
        setenv("GPU_SIM_L1_BANK_PACKING", "static", 1);
        CHECK(l1_bank_packing_env_default() == "phased");
        setenv("GPU_SIM_L1_BANK_PACKING", "dynamic", 1);
        CHECK(l1_bank_packing_env_default() == "dynamic");
        setenv("GPU_SIM_L1_BANK_PACKING", "phased", 1);
        CHECK(l1_bank_packing_env_default() == "phased");
        unsetenv("GPU_SIM_L1_BANK_PACKING");
        CHECK(l1_bank_packing_env_default() == "phased");
    }
}
