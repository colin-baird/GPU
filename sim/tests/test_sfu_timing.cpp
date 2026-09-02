// Adversarial timing tests for the SFU rework (spec §2.3.4 / §4.3 / §4.6).
//
// These bind the timing claims that the pre-rework TLookupUnit tests in
// test_timing_components.cpp do NOT already cover:
//   - lane-count scaling of the per-warp occupancy and writeback offset,
//   - the writeback-bitmap length invariant (DIV's 279 dominates -> 280),
//   - the per-function instruction-stat mapping (TLOOKUP -> [0], SFU -> [fid]),
//   - stat accounting gated at commit() (once per accept / per busy cycle).
//
// Each timing assertion is written as negative-space + positive-edge so it
// fails if the occupancy were stubbed to 0 or off by one.

#include "catch.hpp"

#include "gpu_sim/decoder.h"
#include "gpu_sim/isa.h"
#include "gpu_sim/stats.h"
#include "gpu_sim/timing/execution_unit.h"
#include "gpu_sim/timing/sfu_unit.h"
#include "rv32_encode.h"

#include <cstdint>

using namespace gpu_sim;

namespace {

// TLOOKUP rd, rs1, imm (custom-1 funct3=0).
uint32_t encode_tlookup(uint32_t rd, uint32_t rs1, int32_t imm) {
    return i_type(imm, rs1, isa::FUNCT3_TLOOKUP_RAW, rd, isa::OP_TLOOKUP);
}

// SFU rd, rs1, func_id (custom-1 funct3=1, imm12[3:0]=func_id).
uint32_t encode_sfu(uint32_t rd, uint32_t rs1, uint8_t func_id) {
    return i_type(func_id, rs1, isa::FUNCT3_SFU, rd, isa::OP_TLOOKUP);
}

DispatchInput make_input(uint32_t raw, uint32_t warp_id = 0) {
    DispatchInput in;
    in.decoded = Decoder::decode(raw);
    in.warp_id = warp_id;
    in.pc = 0;
    in.trace.warp_id = warp_id;
    in.trace.results.fill(0x55);
    return in;
}

}  // namespace

// ---------------------------------------------------------------------------
// Lane-count scaling (spec §2.3.4: occupancy = ceil(WARP_SIZE/num_sfu_lanes)
// + SFU_PIPE_DEPTH; at 4 lanes = ceil(32/4)+8 = 16, offset = 18). Constructing
// the unit with a non-default lane count must scale the countdown, not pin the
// default 24. This fails if the occupancy were hard-coded to the 2-lane value.
// ---------------------------------------------------------------------------
TEST_CASE("SfuUnit: 4-lane config occupies 16 cycles (not the default 24)", "[timing][sfu]") {
    constexpr uint32_t kLanes = 4;
    const uint32_t occ = compute_sfu_occupancy(kLanes);
    REQUIRE(occ == 16u);
    REQUIRE(compute_sfu_occupancy(kNumSfuLanes) == 24u);  // default, for contrast
    REQUIRE(occ != compute_sfu_occupancy(kNumSfuLanes));

    Stats stats;
    SfuUnit sfu(stats, kLanes);
    sfu.accept(make_input(encode_tlookup(5, 1, 0)), 0);
    sfu.commit();
    REQUIRE(sfu.busy());

    // No result until exactly `occ` evaluates; the default-24 countdown would
    // still be busy at cycle 16.
    for (uint32_t i = 0; i < occ; ++i) {
        REQUIRE(sfu.busy());
        REQUIRE_FALSE(sfu.current_has_result());
        sfu.evaluate();
        sfu.commit();
    }
    REQUIRE_FALSE(sfu.busy());
    REQUIRE(sfu.current_has_result());
}

TEST_CASE("SfuUnit: issue->writeback offset scales with lane count", "[timing][sfu]") {
    // Offset = occupancy + kIssuePathEdges: the four REGISTERED edges of the
    // issue path (evaluate -> select -> act -> operand collect -> unit accept,
    // spec sec 4.3) carry the reservation from the evaluation cycle the
    // scheduler anchors on to the unit's accept, and the occupancy already
    // ends at the arbiter's face.
    REQUIRE(compute_issue_to_writeback_offset(
                ExecUnit::SFU, kMulPipelineStages, kNumMultiplyLanes, 2) == 28u);
    REQUIRE(compute_issue_to_writeback_offset(
                ExecUnit::SFU, kMulPipelineStages, kNumMultiplyLanes, 4) == 20u);
    // Raw TLOOKUP shares the unified pipeline, so its offset is the SFU offset,
    // 28 at the default.
    REQUIRE(compute_issue_to_writeback_offset(ExecUnit::SFU) == 28u);
}

// ---------------------------------------------------------------------------
// Writeback-bitmap length invariant (spec §4.6/§4.7: DIV reserves at issue +
// (kDivideWorstCompute + 7) = 279 — the four issue-path edges to the face, the
// worst-case K+2 compute occupancy of the 8-group narrow schedule (SELECT
// cycle included), the PUSH completion stage, and the edge to the arbiter —
// so 279+1 dominates and the circular bitmap length is 280; the SFU offset is
// 28 at the default 2 lanes and 44 at its widest (1 lane: 32 groups + 8 + 4),
// so no legal lane count reaches the DIV reservation. A regression that let the
// SFU offset set the length would change this.
// ---------------------------------------------------------------------------
TEST_CASE("SfuUnit: writeback bitmap length is DIV-dominated", "[timing][sfu]") {
    REQUIRE(compute_writeback_bitmap_len(kMulPipelineStages, kNumMultiplyLanes, 2) ==
            kDivideWorstCompute + 8);
    REQUIRE(kWritebackBitmapLen == kDivideWorstCompute + 8);
    // SFU's reservation is strictly below the DIV reservation, so it cannot set
    // the length.
    REQUIRE(compute_issue_to_writeback_offset(
                ExecUnit::SFU, kMulPipelineStages, kNumMultiplyLanes, 2) <
            compute_issue_to_writeback_offset(
                ExecUnit::DIVIDE, kMulPipelineStages, kNumMultiplyLanes, 2));
    // The narrowest legal SFU (1 lane, 32 groups + 8 = offset 44) is still far
    // below DIV, so the length is lane-count-invariant across the divisors of
    // WARP_SIZE.
    REQUIRE(compute_issue_to_writeback_offset(
                ExecUnit::SFU, kMulPipelineStages, kNumMultiplyLanes, 1) == 44u);
    REQUIRE(compute_writeback_bitmap_len(kMulPipelineStages, kNumMultiplyLanes, 1) ==
            compute_writeback_bitmap_len(kMulPipelineStages, kNumMultiplyLanes, 2));
    REQUIRE(compute_writeback_bitmap_len(kMulPipelineStages, kNumMultiplyLanes, 2) ==
            compute_writeback_bitmap_len(kMulPipelineStages, kNumMultiplyLanes, 4));
}

// ---------------------------------------------------------------------------
// Per-function instruction-stat mapping (spec §2.3: "TLOOKUP is function ID 0";
// SfuUnit routes SFU ops to func_instructions[imm12[3:0]]). Each accept bumps
// exactly one per-function counter, at commit(), gated so a re-evaluated
// frozen cycle does not double count.
// ---------------------------------------------------------------------------
TEST_CASE("SfuUnit: per-function stats map TLOOKUP->0 and SFU->func_id", "[timing][sfu]") {
    Stats stats;
    SfuUnit sfu(stats);

    auto run_one = [&](uint32_t raw) {
        sfu.accept(make_input(raw), 0);
        sfu.commit();
        for (uint32_t i = 0; i < compute_sfu_occupancy(kNumSfuLanes); ++i) {
            sfu.evaluate();
            sfu.commit();
        }
        sfu.consume_result();
        sfu.evaluate();  // clear the result buffer so the next accept is clean
        sfu.commit();
    };

    // A raw TLOOKUP counts as function 0.
    run_one(encode_tlookup(5, 1, 0));
    REQUIRE(stats.sfu_stats.instructions == 1u);
    REQUIRE(stats.sfu_stats.func_instructions[0] == 1u);

    // SFU op with func_id 7 (TANH) counts against slot 7, not 0.
    run_one(encode_sfu(6, 1, /*func_id=*/7));
    REQUIRE(stats.sfu_stats.instructions == 2u);
    REQUIRE(stats.sfu_stats.func_instructions[7] == 1u);
    REQUIRE(stats.sfu_stats.func_instructions[0] == 1u);  // unchanged

    // A second SFU op with a different func_id (11 / RECIP_NORM).
    run_one(encode_sfu(6, 1, /*func_id=*/11));
    REQUIRE(stats.sfu_stats.instructions == 3u);
    REQUIRE(stats.sfu_stats.func_instructions[11] == 1u);
    // No stray increments elsewhere.
    REQUIRE(stats.sfu_stats.func_instructions[7] == 1u);
}

// ---------------------------------------------------------------------------
// busy_cycles accrues exactly occupancy per op and instructions exactly once
// per accept — at commit(), not accept()/evaluate(). Binds the "increment once
// per accept, gated by the registered writeback stall" claim at the unfrozen
// baseline; the frozen-cycle no-double-count is bound in
// test_instruction_latency.cpp.
// ---------------------------------------------------------------------------
TEST_CASE("SfuUnit: busy_cycles accrues exactly occupancy, instructions once", "[timing][sfu]") {
    Stats stats;
    SfuUnit sfu(stats);
    const uint32_t occ = compute_sfu_occupancy(kNumSfuLanes);

    sfu.accept(make_input(encode_sfu(5, 1, /*func_id=*/1)), 0);
    sfu.commit();
    REQUIRE(stats.sfu_stats.instructions == 1u);   // incremented at commit, once
    REQUIRE(stats.sfu_stats.busy_cycles == 0u);    // no busy cycle counted yet

    for (uint32_t i = 0; i < occ; ++i) {
        sfu.evaluate();
        sfu.commit();
    }
    REQUIRE(stats.sfu_stats.busy_cycles == occ);   // exactly occupancy
    REQUIRE(stats.sfu_stats.instructions == 1u);   // still once
    REQUIRE(stats.sfu_stats.func_instructions[1] == 1u);
}

// ---------------------------------------------------------------------------
// x0-destined SFU op occupies the unit for the full occupancy but presents no
// writeback (spec §4.7). Mirrors test_x0_no_writeback.cpp but for an SFU (PWL)
// op rather than a raw TLOOKUP, and asserts the unit still counts the busy
// cycles (it consumed the resource). Fails if the x0 guard also suppressed the
// occupancy, or if it never occupied the unit.
// ---------------------------------------------------------------------------
TEST_CASE("SfuUnit: SFU op to x0 occupies the unit but presents no result", "[timing][sfu][x0]") {
    Stats stats;
    SfuUnit sfu(stats);
    const uint32_t occ = compute_sfu_occupancy(kNumSfuLanes);

    sfu.accept(make_input(encode_sfu(/*rd=*/0, 1, /*func_id=*/2)), 0);
    sfu.commit();
    REQUIRE(sfu.busy());  // genuinely accepted and occupying the unit

    for (uint32_t i = 0; i < occ; ++i) {
        REQUIRE_FALSE(sfu.current_has_result());  // never presents
        sfu.evaluate();
        sfu.commit();
    }
    REQUIRE_FALSE(sfu.current_has_result());  // still nothing after the drain
    REQUIRE_FALSE(sfu.busy());                // but the countdown completed
    REQUIRE(stats.sfu_stats.busy_cycles == occ);  // it occupied the unit
    REQUIRE(stats.sfu_stats.instructions == 1u);  // and counted as an instruction
    REQUIRE(stats.sfu_stats.func_instructions[2] == 1u);
}
