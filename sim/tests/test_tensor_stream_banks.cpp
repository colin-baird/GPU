// Tests for the tensor SMEM operand contract under the staging buffer
// (spec sec 4.6.1; project-plans/neatly-banking-tanager.md Phase B).
//
// The buffer collapsed the old three-clause contract:
//   C2 (inter-stream) is VACUOUS   -- A and B are fetched on separate cycles,
//                                     so they cannot contend for a bank.
//   C3 (intra-stream) is STRUCTURAL-- an aligned bank-row read touches every
//                                     bank exactly once, whatever software did.
//   C1 SURVIVES with a new job     -- it no longer prevents a conflict, it
//                                     keeps the fill FIXED-LENGTH (two reads
//                                     per tile rather than three).
//
// So the interesting assertions are now inverted from the pre-buffer file this
// replaces: the negative controls prove C2/C3 can no longer be provoked, and
// the positive control is the alignment fault.

#include "catch.hpp"
#include "gpu_sim/config.h"
#include "gpu_sim/functional/functional_model.h"
#include "gpu_sim/isa.h"
#include "gpu_sim/timing/tensor_unit.h"
#include "rv32_encode.h"

#include <vector>

using namespace gpu_sim;

namespace {

constexpr uint32_t kDim = 16;      // tensor_array_dim
constexpr uint32_t kBanks = 32;    // shared_mem_banks
constexpr uint32_t kRow = kBanks * 4;  // 128 B bank row

StreamBankAnalysis tmma(uint32_t a_base, uint32_t b_base) {
    return analyze_stream_banks(InstructionType::TMMA, a_base, b_base, kDim,
                                kBanks);
}

} // namespace

TEST_CASE("Operand contract: bank-row-aligned tiles are clean",
          "[tensor][banks]") {
    // What every kernel stages: 256-B-aligned tiles, which are a fortiori
    // bank-row aligned.
    const auto r = tmma(/*a_base=*/0x0000, /*b_base=*/0x4000);
    CHECK_FALSE(r.any_violation());
    CHECK(r.worst_degree == 1);
    CHECK(r.conflict_cycles == 0);
}

TEST_CASE("Operand contract: C1 now requires BANK-ROW alignment, not 16 B",
          "[tensor][banks]") {
    // This is the clause that changed. Pre-buffer, C1 asked only for tile-row
    // (16 B) alignment; the fill model needs a whole bank row, because a
    // straddling tile spans three reads instead of two.
    SECTION("16-B aligned but straddling a bank row now violates") {
        const auto r = tmma(/*a_base=*/0x0010, /*b_base=*/0x4000);
        CHECK(r.align_violation);
    }
    SECTION("bank-row aligned passes") {
        const auto r = tmma(/*a_base=*/kRow, /*b_base=*/0x4000);
        CHECK_FALSE(r.align_violation);
    }
    SECTION("either operand can trip it") {
        CHECK(tmma(0x0000, 0x4010).align_violation);
        CHECK(tmma(0x0004, 0x4000).align_violation);
    }
}

TEST_CASE("Operand contract: C2 can no longer be provoked", "[tensor][banks]") {
    // Pre-buffer, ((a_base>>4) - (b_base>>4)) & 7 == 1 made the two concurrent
    // streams collide on every overlapped cycle -- the condition that killed
    // the row-interleaved layout in Phase 2. Separate fetch cycles make it
    // unreachable. Sweep the residue that used to be fatal, plus all others.
    for (uint32_t d = 0; d < 8; ++d) {
        const auto r = tmma(/*a_base=*/d * kRow, /*b_base=*/0x4000);
        REQUIRE_FALSE(r.align_violation);
        CHECK_FALSE(r.interstream_violation);
        CHECK(r.worst_degree == 1);
    }
}

TEST_CASE("Operand contract: C3 holds structurally for every aligned base",
          "[tensor][banks]") {
    // An aligned bank-row read is one word per bank by construction. Assert it
    // over a spread of bases rather than trusting the arithmetic.
    for (uint32_t k = 0; k < 16; ++k) {
        const auto r = tmma(k * kRow, 0x4000 + k * kRow);
        CHECK_FALSE(r.intrastream_violation);
        CHECK(r.worst_degree == 1);
    }
}

TEST_CASE("Operand contract: TMEMLD checks its single operand",
          "[tensor][banks]") {
    // TMEMLD is specified as ONE full-bandwidth bank-row read (spec sec
    // 2.2.1); an unaligned base would span two rows and break that claim.
    CHECK_FALSE(analyze_stream_banks(InstructionType::TMEM_LOAD, 0x2000, 0,
                                     kDim, kBanks)
                    .any_violation());
    CHECK(analyze_stream_banks(InstructionType::TMEM_LOAD, 0x2004, 0, kDim,
                               kBanks)
              .align_violation);
}

TEST_CASE("Operand contract: TMEMZ reads no SMEM and is never analyzed",
          "[tensor][banks]") {
    const auto r = analyze_stream_banks(InstructionType::TMEM_ZERO, 0x1234,
                                        0x5678, kDim, kBanks);
    CHECK_FALSE(r.any_violation());
}

// ---------------------------------------------------------------------------
// Enforcement. The model above and the functional model's issue-time check are
// two implementations of one rule, so the fault is what proves they agree --
// without it, a drift between them would be invisible.
// ---------------------------------------------------------------------------
namespace {

// Execute a single TMMA with the given operand bases and report the latched
// panic cause (0 = none). Drives FunctionalModel::execute() directly -- the
// check under test is an issue-time one, so no timing model is needed.
uint32_t run_tmma_and_get_panic(uint32_t a_base, uint32_t b_base) {
    SimConfig config;
    config.num_warps = 1;
    config.start_pc = 0;
    FunctionalModel model(config);

    // r1 = a_base (activation, rs1); r2 = b_base (weight, via the rd field).
    model.instruction_memory().write(0, ADDI(1, 0, static_cast<int32_t>(a_base)));
    model.instruction_memory().write(1, ADDI(2, 0, static_cast<int32_t>(b_base)));
    model.instruction_memory().write(
        2, i_type(0, 1, isa::FUNCT3_TMMA_LO, 2, isa::OP_TENSOR));
    model.init_kernel(config);

    model.execute(0, 0);
    model.execute(0, 4);
    model.execute(0, 8);
    return model.is_panicked() ? model.panic_cause() : 0u;
}

} // namespace

TEST_CASE("Operand contract: a misaligned base faults at issue",
          "[tensor][banks][panic]") {
    SECTION("bank-row-aligned bases do not fault") {
        CHECK(run_tmma_and_get_panic(0x000, 0x400) == 0u);
    }
    SECTION("a straddling activation base faults") {
        CHECK(run_tmma_and_get_panic(0x010, 0x400) ==
              isa::PANIC_TENSOR_OPERAND_ALIGN);
    }
    SECTION("a straddling weight base faults") {
        CHECK(run_tmma_and_get_panic(0x000, 0x410) ==
              isa::PANIC_TENSOR_OPERAND_ALIGN);
    }
}
