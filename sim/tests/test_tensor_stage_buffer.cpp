// Unit tests for the tensor orchestrator's SMEM -> array OPERAND STAGING
// BUFFER (spec sec 4.6.1).
//
// The buffer is a purely TIMING-model construct: the functional model reads
// SMEM and computes each tile at issue (spec sec 2.2), so nothing here can
// change a numeric result. What it changes is *when* a tile may start and
// *how long* the streamer owns the scratchpad read ports:
//
//   * Full-width fetch. The streamer fills the buffer with 128-B aligned
//     bank-row reads -- one word per bank, conflict-free by construction. A
//     contiguous 256-B tile is exactly two such reads.
//   * A and B are fetched on SEPARATE cycles, never concurrently. That is
//     what makes inter-stream bank contention structurally impossible.
//   * Start gate, not mid-stream stall. A TMMA's weight stream may only
//     BEGIN once both operands are fully resident. The array is never
//     stalled mid-tile -- a systolic array on a fixed cadence has no
//     backpressure path.
//   * Capacity ~1 KB = 2 tile-pair slots: one pair streaming, one filling.
//     That double buffering is what keeps steady state at array_dim = 16
//     cycles/tile despite the start gate.
//   * A-operand reuse. When an incoming TMMA's a_base equals the buffered
//     activation tile, the A refetch is skipped (2 fetches instead of 4).
//
// Driven at the unit level (TensorUnit alone, no SharedMemoryUnit wired, so
// the ownership handshake always sees the scratchpad read ports free) --
// every cycle number below is therefore derivable in closed form rather than
// dependent on frontend/scheduler dynamics. The end-to-end counterparts live
// in test_smem_stream_arbitration.cpp.

#include "catch.hpp"
#include "gpu_sim/stats.h"
#include "gpu_sim/timing/tensor_unit.h"

#include <algorithm>
#include <cstdint>
#include <utility>
#include <vector>

using namespace gpu_sim;

namespace {

constexpr uint32_t kDim = 16;    // tensor_array_dim
constexpr uint32_t kBanks = 32;  // shared_mem_banks

// Derived constants, spelled out rather than hard-coded so the derivation is
// visible: a tile is kDim*kDim = 256 B; a bank-row fetch is kBanks*4 = 128 B;
// so a tile is 2 fetches, a cold (A + B) fill is 4 and a reuse-hit fill is 2.
constexpr uint32_t kFetchesPerTile = (kDim * kDim) / (kBanks * 4);
constexpr uint32_t kColdFill = 2 * kFetchesPerTile;   // 4
constexpr uint32_t kReuseFill = kFetchesPerTile;      // 2

// One TensorUnit driven directly, one logical cycle per tick(). accept() is
// called from inside the tick (mirroring the production pull-from-opcoll,
// and after seed_next() so the staged push is not discarded).
struct StageFixture {
    Stats stats;
    TensorUnit tensor;
    uint64_t cycle = 0;  // logical cycles elapsed (== TensorUnit's own clock)

    explicit StageFixture(uint32_t pair_slots = 2, bool a_reuse = true)
        : tensor(kDim, /*fifo_depth=*/64, stats, kBanks, pair_slots, a_reuse) {}

    static DispatchInput make_op(InstructionType type, uint32_t a_base,
                                 uint32_t b_base) {
        DispatchInput input;
        input.decoded.type = type;
        input.decoded.target_unit = ExecUnit::TENSOR;
        input.warp_id = 0;
        input.trace.tensor_a_base = a_base;
        input.trace.tensor_b_base = b_base;
        return input;
    }

    void tick(const DispatchInput* accept_input = nullptr) {
        tensor.seed_next();
        if (accept_input != nullptr) tensor.accept(*accept_input, cycle);
        tensor.evaluate();
        tensor.commit();
        ++cycle;
    }

    // Ticks until `n` TMMA completions have fired (or `limit` cycles pass),
    // recording the logical cycle of each completion. `bases` supplies one
    // (a_base, b_base) pair per op, accepted one per cycle from cycle 0.
    std::vector<uint64_t> run_tmmas(
        const std::vector<std::pair<uint32_t, uint32_t>>& bases,
        uint64_t limit = 2000) {
        std::vector<uint64_t> completions;
        uint64_t seen = 0;
        for (uint64_t i = 0; i < limit && completions.size() < bases.size(); ++i) {
            if (i < bases.size()) {
                const DispatchInput in =
                    make_op(InstructionType::TMMA, bases[i].first, bases[i].second);
                tick(&in);
            } else {
                tick();
            }
            if (stats.tensor_mma_count > seen) {
                completions.push_back(cycle);
                seen = stats.tensor_mma_count;
            }
        }
        return completions;
    }
};

}  // namespace

// ---------------------------------------------------------------------------
// Claim: the weight stream may not begin until BOTH operands are resident --
// the start gate (spec sec 4.6.1).
//
// Closed-form derivation for a lone cold TMMA accepted on logical cycle 1
// (accept() stages the FIFO push, which commits at the end of that cycle):
//   cycle 2:         the op is visible in the committed FIFO; the streamer
//                    requests SMEM ownership and STAGES the grant
//                    (REGISTERED -- readable from cycle 3).
//   cycles 3..6:     grant committed -> the fill runs. Cold: no A tile is
//                    resident, so 2 fetches for A + 2 for B = 4.
//   cycle 7:         operands resident -> weight_start S = 7.
//   cycle 7+54=61:   completion (S + array_dim + (2*array_dim +
//                    mac_pipeline_depth) + tmem_rmw_pipeline_depth, spec sec
//                    4.6.1 -- completion fires the cycle the final TMEM
//                    accumulate write is presented).
// A model that started the stream without waiting for the fill would
// complete at cycle 57 (S = 3); one that stalled the array mid-tile would
// complete later than 61. Both are excluded by the exact assertion.
// ---------------------------------------------------------------------------
TEST_CASE("TensorStageBuffer: a cold TMMA's weight stream starts only after its "
          "4-fetch fill completes",
          "[tensor][stage]") {
    StageFixture f;
    const auto completions = f.run_tmmas({{0x0000, 0x4000}});
    REQUIRE(completions.size() == 1);
    CHECK(completions[0] == 61);

    CHECK(f.stats.tensor_stage_fills == 1);
    CHECK(f.stats.tensor_stage_fetch_cycles == kColdFill);
    CHECK(f.stats.tensor_stage_a_reuse_hits == 0);
    CHECK(f.stats.tensor_stage_a_reuse_misses == 1);
    // The gate actually held the op back: cycles 2..6 are all "eligible to
    // start but operands not resident" (the grant-acquire cycle plus the 4
    // fill cycles).
    CHECK(f.stats.tensor_stage_start_stall_cycles == 1 + kColdFill);
}

// ---------------------------------------------------------------------------
// Claim: the streamer's SMEM read-port ownership window is the FILL window,
// not the stream window (spec sec 4.6.1 / 5.7).
//
// For the lone tile above the grant is held on cycles 2..6 (the acquire
// cycle plus 4 fetches) = 5 cycles, while the operand stream itself runs on
// cycles 7..23 and the op does not complete until 40. The pre-buffer model
// charged the whole array_dim+1 = 17-cycle stream window.
// ---------------------------------------------------------------------------
TEST_CASE("TensorStageBuffer: the grant covers the fill window, and is released "
          "while the tile is still streaming",
          "[tensor][stage]") {
    StageFixture f;
    const DispatchInput in =
        StageFixture::make_op(InstructionType::TMMA, 0x0000, 0x4000);

    f.tick(&in);                                    // cycle 1: FIFO push
    CHECK_FALSE(f.tensor.current_smem_owned());
    f.tick();                                       // cycle 2: grant acquired
    CHECK(f.tensor.current_smem_owned());
    for (uint32_t i = 0; i < kColdFill; ++i) {      // cycles 3..6: filling
        f.tick();
        CHECK(f.tensor.current_smem_owned());
    }
    f.tick();                                       // cycle 7: stream starts
    CHECK_FALSE(f.tensor.current_smem_owned());
    CHECK(f.stats.tensor_stream_smem_blocked_cycles == 1 + kColdFill);

    // Still owns nothing while the tile streams (cycles 8..23) and drains.
    for (uint32_t i = 0; i < 20; ++i) {
        f.tick();
        CHECK_FALSE(f.tensor.current_smem_owned());
    }
    CHECK(f.stats.tensor_stream_smem_blocked_cycles == 1 + kColdFill);
    // ... and the op is genuinely still in flight, so this is not "the grant
    // was released because the work finished".
    CHECK(f.tensor.current_busy());
    CHECK(f.stats.tensor_mma_count == 0);
}

// ---------------------------------------------------------------------------
// Claim: A-operand reuse (spec sec 4.6.1). A TMMA whose a_base matches the
// activation tile already in the buffer skips the A refetch, halving that
// fill's read-port cost; a distinct a_base pays the full cold fill. Turning
// tensor_stage_a_reuse off must reproduce the miss cost exactly -- which is
// what proves the hit is a real skip rather than a mis-labelled counter.
// ---------------------------------------------------------------------------
TEST_CASE("TensorStageBuffer: A-operand reuse skips the activation refetch",
          "[tensor][stage]") {
    SECTION("hit -- the MM_TMMA8 LO/HI pairing, same A tile, different B") {
        StageFixture f;
        f.run_tmmas({{0x0000, 0x4000}, {0x0000, 0x4100}});
        CHECK(f.stats.tensor_stage_fills == 2);
        CHECK(f.stats.tensor_stage_a_reuse_hits == 1);
        CHECK(f.stats.tensor_stage_a_reuse_misses == 1);
        CHECK(f.stats.tensor_stage_fetch_cycles == kColdFill + kReuseFill);
    }
    SECTION("miss -- a different A tile pays the full fill") {
        StageFixture f;
        f.run_tmmas({{0x0000, 0x4000}, {0x0200, 0x4100}});
        CHECK(f.stats.tensor_stage_fills == 2);
        CHECK(f.stats.tensor_stage_a_reuse_hits == 0);
        CHECK(f.stats.tensor_stage_a_reuse_misses == 2);
        CHECK(f.stats.tensor_stage_fetch_cycles == 2 * kColdFill);
    }
    SECTION("reuse disabled -- the hit case degrades to the miss cost") {
        StageFixture f(/*pair_slots=*/2, /*a_reuse=*/false);
        f.run_tmmas({{0x0000, 0x4000}, {0x0000, 0x4100}});
        CHECK(f.stats.tensor_stage_a_reuse_hits == 0);
        CHECK(f.stats.tensor_stage_a_reuse_misses == 2);
        CHECK(f.stats.tensor_stage_fetch_cycles == 2 * kColdFill);
    }
    SECTION("hits + misses partition the fills, and fetch cycles agree") {
        StageFixture f;
        f.run_tmmas({{0x0000, 0x4000},
                     {0x0000, 0x4100},
                     {0x0200, 0x4200},
                     {0x0200, 0x4300},
                     {0x0400, 0x4400}});
        CHECK(f.stats.tensor_stage_a_reuse_hits +
                  f.stats.tensor_stage_a_reuse_misses ==
              f.stats.tensor_stage_fills);
        CHECK(f.stats.tensor_stage_fetch_cycles ==
              kColdFill * f.stats.tensor_stage_a_reuse_misses +
                  kReuseFill * f.stats.tensor_stage_a_reuse_hits);
        CHECK(f.stats.tensor_stage_a_reuse_hits == 2);
    }
}

// ---------------------------------------------------------------------------
// Claim: the steady-state cadence is UNCHANGED at array_dim = 16 cycles per
// tile (spec sec 4.6.1). The array's weight-load bus is one row/cycle and is
// the binding constraint; the buffer's double buffering hides the fill behind
// the previous tile's stream, so the start gate costs nothing in steady
// state.
//
// The single-slot section is the falsifier: with only one tile-pair slot the
// fill CANNOT overlap the previous tile's stream, so the cadence must
// degrade. If the assertions in the default section were passing for some
// reason other than genuine overlap, this section would pass too -- it does
// not.
// ---------------------------------------------------------------------------
TEST_CASE("TensorStageBuffer: steady-state cadence stays at array_dim cycles/tile",
          "[tensor][stage]") {
    const std::vector<std::pair<uint32_t, uint32_t>> stream = {
        {0x0000, 0x4000}, {0x0000, 0x4100}, {0x0200, 0x4200},
        {0x0200, 0x4300}, {0x0400, 0x4400}, {0x0400, 0x4500},
    };

    SECTION("double-buffered (the default 2 pair slots)") {
        StageFixture f;
        const auto completions = f.run_tmmas(stream);
        REQUIRE(completions.size() == stream.size());
        for (size_t i = 1; i < completions.size(); ++i) {
            CAPTURE(i, completions[i - 1], completions[i]);
            CHECK(completions[i] - completions[i - 1] == kDim);
        }
        // Every fill landed inside a previous tile's stream, so no start was
        // ever gated after the first (cold) tile's.
        CHECK(f.stats.tensor_stage_start_stall_cycles == 1 + kColdFill);
    }

    SECTION("single-slot (no double buffering) -- cadence degrades") {
        StageFixture f(/*pair_slots=*/1);
        const auto completions = f.run_tmmas(stream);
        REQUIRE(completions.size() == stream.size());
        for (size_t i = 1; i < completions.size(); ++i) {
            CAPTURE(i, completions[i - 1], completions[i]);
            CHECK(completions[i] - completions[i - 1] > kDim);
        }
        CHECK(f.stats.tensor_stage_start_stall_cycles > 1 + kColdFill);
    }
}

// ---------------------------------------------------------------------------
// Claim: the buffer's capacity is respected -- occupancy never exceeds the
// configured pair-slot count, which is what bounds how far the fill engine
// may run ahead of the array. A model that ignored capacity would prefetch
// the whole FIFO and overwrite a tile that is still streaming.
// ---------------------------------------------------------------------------
TEST_CASE("TensorStageBuffer: staging occupancy never exceeds the configured "
          "pair-slot capacity",
          "[tensor][stage]") {
    for (uint32_t slots : {1u, 2u, 3u}) {
        StageFixture f(slots);
        CHECK(f.tensor.current_stage_capacity() == slots);
        // Twelve queued TMMAs -- far more than any capacity under test, so
        // the fill engine has continuous work to run ahead with.
        std::vector<std::pair<uint32_t, uint32_t>> bases;
        for (uint32_t i = 0; i < 12; ++i) {
            bases.emplace_back(0x200u * i, 0x4000u + 0x100u * i);
        }
        uint32_t peak = 0;
        uint64_t seen = 0;
        for (uint64_t i = 0; i < 600 && seen < bases.size(); ++i) {
            if (i < bases.size()) {
                const DispatchInput in = StageFixture::make_op(
                    InstructionType::TMMA, bases[i].first, bases[i].second);
                f.tick(&in);
            } else {
                f.tick();
            }
            seen = f.stats.tensor_mma_count;
            peak = std::max(peak, f.tensor.current_stage_slots());
            CHECK(f.tensor.current_stage_slots() <= slots);
        }
        CAPTURE(slots);
        CHECK(seen == bases.size());
        // The buffer is actually being used up to capacity, so the bound
        // above is a real constraint rather than a vacuous one.
        CHECK(peak == slots);
    }
}

// ---------------------------------------------------------------------------
// Claim: TMEMZ and TMEMLD do not pass through the staging buffer (spec sec
// 4.6.1). TMEMZ reads no SMEM at all; TMEMLD's 32-word burst is already a
// single full-bandwidth bank-row read landing straight in TMEM. Neither
// consumes a pair slot nor contributes a fill.
// ---------------------------------------------------------------------------
TEST_CASE("TensorStageBuffer: TMEMZ and TMEMLD bypass the staging buffer",
          "[tensor][stage]") {
    StageFixture f;
    const DispatchInput z =
        StageFixture::make_op(InstructionType::TMEM_ZERO, 0, 0);
    const DispatchInput ld =
        StageFixture::make_op(InstructionType::TMEM_LOAD, 0x0000, 0);
    f.tick(&z);
    f.tick(&ld);
    for (int i = 0; i < 12; ++i) {
        f.tick();
        CHECK(f.tensor.current_stage_slots() == 0);
    }
    CHECK_FALSE(f.tensor.current_busy());  // both retired
    CHECK(f.stats.tensor_stage_fills == 0);
    CHECK(f.stats.tensor_stage_fetch_cycles == 0);
}
