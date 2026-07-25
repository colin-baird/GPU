// Tests for the tensor SMEM streamer bank model (spec sec 4.6.1 operand
// contract C1-C3; project-plans/neatly-banking-tanager.md Phase 0).
//
// The model is OBSERVATION ONLY -- it must never influence timing -- so these
// tests exercise analyze_stream_banks() directly as the pure function it is.
// The critical cases here are the NEGATIVE controls: a model that reported
// "conflict-free" unconditionally would look identical to a correct one on
// today's kernels, all of which happen to conform. Each clause therefore has
// a case that must FAIL as well as one that must pass.

#include "catch.hpp"
#include "gpu_sim/timing/tensor_unit.h"

using namespace gpu_sim;

namespace {

constexpr uint32_t kDim = 16;    // tensor_array_dim: 16x16 INT8 tile
constexpr uint32_t kBanks = 32;  // shared_mem_banks

StreamBankAnalysis tmma(uint32_t a_base, uint32_t b_base) {
    return analyze_stream_banks(InstructionType::TMMA, a_base, b_base, kDim,
                                kBanks);
}

} // namespace

TEST_CASE("Stream banks: the shipping 256-B-aligned tile layout is clean",
          "[tensor][banks]") {
    // What every kernel does today: activation and weight tiles at distinct
    // 256-B-aligned bases. Spec sec 4.6.1's streamer reads 4 consecutive
    // words per cycle per stream, and the one-cycle activation skew keeps the
    // two streams on disjoint bank quads.
    const auto r = tmma(/*a_base=*/0x0000, /*b_base=*/0x4000);
    CHECK_FALSE(r.align_violation);
    CHECK_FALSE(r.interstream_violation);
    CHECK_FALSE(r.intrastream_violation);
    CHECK(r.worst_degree == 1);
    CHECK(r.conflict_cycles == 0);
}

TEST_CASE("Stream banks: C1 catches a non-tile-row-aligned operand base",
          "[tensor][banks]") {
    SECTION("activation base off by one word") {
        const auto r = tmma(/*a_base=*/0x0004, /*b_base=*/0x4000);
        CHECK(r.align_violation);
        CHECK(r.any_violation());
    }
    SECTION("weight base off by one word") {
        const auto r = tmma(/*a_base=*/0x0000, /*b_base=*/0x4004);
        CHECK(r.align_violation);
    }
    SECTION("a 16-B-aligned base is legal for C1") {
        // 16-B (tile-row) alignment is the actual requirement -- 256-B
        // alignment is stricter than the contract demands.
        const auto r = tmma(/*a_base=*/0x0010, /*b_base=*/0x4000);
        CHECK_FALSE(r.align_violation);
    }
}

TEST_CASE("Stream banks: C2 reproduces the derived inter-stream identity",
          "[tensor][banks]") {
    // The plan's F2 derivation: with both bases tile-row aligned, the weight
    // stream occupies bank quad ((b_base>>4) + c) & 7 on relative cycle c and
    // the activation stream ((a_base>>4) + c - 1) & 7. The cycle index
    // cancels, so the two collide on EVERY overlapped cycle iff
    //     ((a_base >> 4) - (b_base >> 4)) & 7 == 1
    // and never otherwise. Sweep all 8 residues and assert exactly one is bad
    // -- this is what pins the model to the derivation rather than to a
    // hand-picked example.
    const uint32_t b_base = 0x4000;
    uint32_t bad_residues = 0;
    for (uint32_t d = 0; d < 8; ++d) {
        const uint32_t a_base = 0x0000 + d * 16u;
        const auto r = tmma(a_base, b_base);
        REQUIRE_FALSE(r.align_violation);
        const uint32_t residue =
            ((a_base >> 4) - (b_base >> 4)) & 7u;
        if (residue == 1u) {
            CHECK(r.interstream_violation);
            CHECK(r.worst_degree == 2);
            // Every overlapped cycle collides, not just one: the weight
            // stream runs 16 cycles and the activation 16, overlapping on 15.
            CHECK(r.conflict_cycles == kDim - 1);
            ++bad_residues;
        } else {
            CHECK_FALSE(r.interstream_violation);
            CHECK(r.worst_degree == 1);
        }
    }
    CHECK(bad_residues == 1);
}

TEST_CASE("Stream banks: C3 is satisfied by any contiguous aligned tile row",
          "[tensor][banks]") {
    // A tile row is 16 contiguous bytes = 4 consecutive words = 4 distinct
    // banks, so a stream can never conflict with itself under the current
    // contiguous layout. This clause only becomes load-bearing once tile rows
    // are stored non-contiguously (the plan's Phase 3 row-interleaved
    // layout), so today it is a guard against regressing the layout.
    for (uint32_t k = 0; k < 8; ++k) {
        const auto r = tmma(0x0000 + k * 256u, 0x4000);
        CHECK_FALSE(r.intrastream_violation);
    }
}

TEST_CASE("Stream banks: TMEMLD checks word alignment only", "[tensor][banks]") {
    // A single full-bandwidth 32-word burst (spec sec 2.2.1) hits one word
    // per bank by construction, so C2/C3 are vacuous for it.
    SECTION("word-aligned burst is clean") {
        const auto r = analyze_stream_banks(InstructionType::TMEM_LOAD, 0x2000,
                                            0, kDim, kBanks);
        CHECK_FALSE(r.any_violation());
        CHECK(r.worst_degree == 1);
    }
    SECTION("unaligned burst trips C1") {
        const auto r = analyze_stream_banks(InstructionType::TMEM_LOAD, 0x2002,
                                            0, kDim, kBanks);
        CHECK(r.align_violation);
    }
}

TEST_CASE("Stream banks: TMEMZ reads no SMEM and is never analyzed",
          "[tensor][banks]") {
    const auto r = analyze_stream_banks(InstructionType::TMEM_ZERO, 0x1234,
                                        0x5678, kDim, kBanks);
    CHECK_FALSE(r.any_violation());
    CHECK(r.conflict_cycles == 0);
}

// ---------------------------------------------------------------------------
// End-to-end plumbing through TensorUnit. The pure-function tests above prove
// the analysis is right; these prove it is actually REACHED -- that the
// TraceEvent-captured bases survive accept(), that the Wire is folded into
// Stats exactly once, and that a clean run leaves every counter at zero. The
// Phase-0 census claim ("no shipping kernel violates") is only meaningful if
// a violating one WOULD be counted, so the violating case is the point.
// ---------------------------------------------------------------------------
namespace {

// Run one tensor op through the unit long enough for it to be scheduled and
// analyzed (the streamer needs a cycle to acquire SMEM ownership first).
Stats run_one_tensor_op(InstructionType type, uint32_t a_base,
                        uint32_t b_base) {
    Stats stats;
    TensorUnit tensor(kDim, /*fifo_depth=*/4, stats, kBanks);

    DispatchInput input;
    input.decoded.type = type;
    input.warp_id = 1;
    input.trace.tensor_a_base = a_base;
    input.trace.tensor_b_base = b_base;

    tensor.accept(input, 0);
    tensor.commit();
    // A handful of cycles: ownership handshake, the operand staging buffer's
    // fill (2 aligned bank-row reads per tile, 3 for a tile straddling a
    // bank row -- which is what the C1-violating cases below do), then the
    // schedule push that triggers the analysis. Well short of the 33-cycle
    // completion.
    for (uint32_t c = 0; c < 12; ++c) {
        tensor.evaluate();
        tensor.commit();
    }
    return stats;
}

} // namespace

TEST_CASE("Stream banks: a conforming TMMA is analyzed and counted clean",
          "[tensor][banks]") {
    const Stats s = run_one_tensor_op(InstructionType::TMMA, 0x0000, 0x4000);
    CHECK(s.tensor_stream_contract_violations == 0);
    CHECK(s.tensor_stream_bank_conflict_cycles == 0);
    // Exactly one op analyzed, in the degree-1 (conflict-free) bucket -- so
    // the clean result above is a real analysis, not a skipped one.
    CHECK(s.tensor_stream_conflict_histogram[0] == 1);
}

TEST_CASE("Stream banks: a violating TMMA reaches the counters",
          "[tensor][banks]") {
    SECTION("C1 misalignment") {
        const Stats s = run_one_tensor_op(InstructionType::TMMA, 0x0004, 0x4000);
        CHECK(s.tensor_stream_align_violations == 1);
        CHECK(s.tensor_stream_contract_violations == 1);
    }
    SECTION("C2 inter-stream collision (the residue-1 case)") {
        // ((a_base>>4) - (b_base>>4)) & 7 == 1 => collides every cycle.
        // The two tiles must not OVERLAP: streams reading the same word
        // broadcast-merge into a single bank access (degree 1) rather than
        // conflicting, so an aliased pair 16 B apart would test nothing.
        // Distinct regions, residue 1: (0x001 - 0x400) & 7 == 1.
        const Stats s = run_one_tensor_op(InstructionType::TMMA, 0x0010, 0x4000);
        CHECK(s.tensor_stream_interstream_violations == 1);
        CHECK(s.tensor_stream_contract_violations == 1);
        CHECK(s.tensor_stream_bank_conflict_cycles == kDim - 1);
        CHECK(s.tensor_stream_conflict_histogram[1] == 1);  // degree 2
    }
}

TEST_CASE("Stream banks: TMEMZ contributes nothing to the counters",
          "[tensor][banks]") {
    // TMEMZ needs no SMEM, so it must not be analyzed at all -- otherwise its
    // zero-initialized bases would land in the degree-1 bucket and inflate
    // the census denominator.
    const Stats s = run_one_tensor_op(InstructionType::TMEM_ZERO, 0, 0);
    CHECK(s.tensor_stream_contract_violations == 0);
    uint64_t analyzed = 0;
    for (uint64_t c : s.tensor_stream_conflict_histogram) analyzed += c;
    CHECK(analyzed == 0);
}
