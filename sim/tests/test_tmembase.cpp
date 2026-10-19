// Adversarial tests for the TMEMBASE instruction (custom-2 funct3=0x1), the
// per-warp TMEM base register (spec sec 2.2, 2.4, 2.5, 2.6, 6.6, 7.1). Written
// against the SPEC, not the implementation.
//
// TMEMBASE latches a 12-bit per-warp base; every later TMEM row reference
// resolves to effective_row = (base + row_imm) & 0xFFF (wrap ONCE), and a
// multi-row op sweeps effective_row + i with NO re-wrap (rows >= tmem_rows hit
// the sec 7.1 clamp). It is immediate-only, issue-consumed (no execution unit,
// no writeback slot, no unit-busy countdown, no park, no scan-time gate), warp-
// scoped (full-mask-required), and applied in program order with no hazard.

#include "catch.hpp"

#include "gpu_sim/functional/functional_model.h"
#include "gpu_sim/timing/warp_scheduler.h"
#include "gpu_sim/timing/scoreboard.h"
#include "gpu_sim/timing/branch_shadow_tracker.h"
#include "gpu_sim/decoder.h"
#include "gpu_sim/isa.h"
#include "rv32_encode.h"

#include <array>
#include <cstdint>
#include <memory>
#include <vector>

using namespace gpu_sim;

namespace {

// --- encoding helpers. Core positional encoders (i/r/b_type) come from
// rv32_encode.h; the file-local encode_* wrappers below layer on top.

// TMEMBASE imm12 -- custom-2 funct3=0x1, rs1/rd ignored.
uint32_t encode_tmembase(int32_t imm) {
    return i_type(imm, 0, isa::FUNCT3_TMEMBASE, 0, isa::OP_SHLD);
}
uint32_t encode_tmma(uint32_t rs1, uint32_t rd_field, int32_t row, bool hi) {
    return i_type(row, rs1, hi ? isa::FUNCT3_TMMA_HI : isa::FUNCT3_TMMA_LO,
                  rd_field, isa::OP_TENSOR);
}
uint32_t encode_tmemrd(uint32_t rd, int32_t row) {
    return i_type(row, 0, isa::FUNCT3_TMEMRD, rd, isa::OP_TENSOR);
}
uint32_t encode_tmemz(int32_t row) {
    return i_type(row, 0, isa::FUNCT3_TMEMZ, 0, isa::OP_TENSOR);
}
uint32_t encode_tmemld(uint32_t rs1, int32_t row) {
    return i_type(row, rs1, isa::FUNCT3_TMEMLD, 0, isa::OP_SHLD);
}
uint32_t encode_addi(uint32_t rd, uint32_t rs1, int32_t imm) {
    return i_type(imm, rs1, isa::FUNCT3_ADD_SUB, rd, isa::OP_ALU_I);
}
uint32_t encode_csrrs_lane_id(uint32_t rd) {
    return i_type(isa::CSR_LANE_ID, 0, isa::FUNCT3_CSRRS, rd, isa::OP_SYSTEM);
}
uint32_t encode_setrpc(int32_t rpc_offset) {
    return b_type(rpc_offset, 0, 0, isa::FUNCT3_SETRPC, isa::OP_TENSOR);
}
uint32_t encode_blt(uint32_t rs1, uint32_t rs2, int32_t offset) {
    return b_type(offset, rs2, rs1, isa::FUNCT3_BLT, isa::OP_BRANCH);
}

// Deterministic, overflow-safe reference tiles (spec sec 2.2 layout).
int8_t ref_a(uint32_t i, uint32_t k) {
    return static_cast<int8_t>(static_cast<int32_t>((i * 3 + k) % 7) - 3);  // [-3,3]
}
int8_t ref_b(uint32_t k, uint32_t j) {
    return static_cast<int8_t>(static_cast<int32_t>((k + j * 2) % 5) - 2);  // [-2,2]
}
int32_t gemm(uint32_t i, uint32_t j) {
    int32_t acc = 0;
    for (uint32_t k = 0; k < TENSOR_ARRAY_DIM; ++k)
        acc += static_cast<int32_t>(ref_a(i, k)) * static_cast<int32_t>(ref_b(k, j));
    return acc;
}
// Writes through the spec 2.2 intra-tile row swizzle (tensor_tile_row_addr).
void stage_tile(SharedMemory& mem, uint32_t base, int8_t (*value_at)(uint32_t, uint32_t)) {
    for (uint32_t r = 0; r < TENSOR_ARRAY_DIM; ++r)
        for (uint32_t c = 0; c < TENSOR_ARRAY_DIM; ++c)
            mem.write_byte(isa::tensor_tile_row_addr(base, r) + c,
                           static_cast<uint8_t>(value_at(r, c)));
}

SimConfig make_config(uint32_t num_warps = 1, uint32_t tmem_rows = 128) {
    SimConfig c;
    c.num_warps = num_warps;
    c.tmem_rows = tmem_rows;
    c.start_pc = 0;
    return c;
}

constexpr uint32_t FULL_MASK = 0xFFFFFFFFu;
uint32_t lane_range_mask(uint32_t lo, uint32_t hi) {
    uint32_t m = 0;
    for (uint32_t l = lo; l <= hi; ++l) m |= (1u << l);
    return m;
}

}  // namespace

// ===========================================================================
// Program-order visibility (spec sec 2.2, 2.5): a TMEM op
// issued BEFORE a TMEMBASE uses the OLD base; every TMEM op issued AFTER uses
// the new one -- there is no window and no hazard. The canonical sequence:
// TMMA(row=0) writes row 0; TMEMBASE(64); TMEMRD(row=0) must read row 64 (not
// row 0). Then a second TMMA(row=0) under base 64 writes row 64, and after
// TMEMBASE(0) a TMEMRD(row=0) reads the original row 0 back.
//
// Self-check: this FAILS if the base were applied a cycle late (TMEMRD would
// see row 0), applied to the earlier TMMA (row 0 would be empty), or ignored
// (TMEMRD would read the row-0 GEMM result instead of zero). The functional
// oracle cannot carry it: it resolves the row itself, so a mis-timed base
// moves the observed data.
// ===========================================================================
TEST_CASE("TMEMBASE: program-order visibility -- pre-base op uses old base, post-base op the new",
          "[functional][tensor][tmembase]") {
    auto config = make_config();
    const uint32_t a_base = 0, b_base = 1024;
    config.kernel_args[0] = a_base;  // x1
    config.kernel_args[1] = b_base;  // x2
    FunctionalModel model(config);
    stage_tile(model.shared_memory(), a_base, ref_a);
    stage_tile(model.shared_memory(), b_base, ref_b);

    // 0: TMMA row0 (base 0) -> absolute rows 0..15
    // 4: TMEMBASE 64
    // 8: TMEMRD x5, row0 (base 64) -> reads absolute row 64 (must be empty)
    // 12: TMMA row0 (base 64) -> absolute rows 64..79
    // 16: TMEMBASE 0
    // 20: TMEMRD x6, row0 (base 0) -> reads original absolute row 0
    model.instruction_memory().write(0, encode_tmma(1, 2, 0, false));
    model.instruction_memory().write(1, encode_tmembase(64));
    model.instruction_memory().write(2, encode_tmemrd(5, 0));
    model.instruction_memory().write(3, encode_tmma(1, 2, 0, false));
    model.instruction_memory().write(4, encode_tmembase(0));
    model.instruction_memory().write(5, encode_tmemrd(6, 0));

    model.execute(0, 0);
    model.execute(0, 4);
    auto rd_row64 = model.execute(0, 8);
    model.execute(0, 12);
    model.execute(0, 16);
    auto rd_row0 = model.execute(0, 20);
    REQUIRE_FALSE(model.is_panicked());

    // The TMEMRD after TMEMBASE(64) resolves to absolute row 64, which the
    // first TMMA (base 0) never touched: all-zero readout.
    for (uint32_t j = 0; j < TENSOR_ARRAY_DIM; ++j) {
        REQUIRE(rd_row64.results[j] == 0);
    }
    // The final TMEMRD (base 0) reads the original row-0 GEMM result.
    for (uint32_t j = 0; j < TENSOR_ARRAY_DIM; ++j) {
        REQUIRE(static_cast<int32_t>(rd_row0.results[j]) == gemm(0, j));
    }
    // Direct TMEM inspection: the first TMMA landed at absolute rows 0..15; the
    // second (base 64) at 64..79; nothing leaked between.
    for (uint32_t i = 0; i < TENSOR_ARRAY_DIM; ++i) {
        for (uint32_t j = 0; j < TENSOR_ARRAY_DIM; ++j) {
            REQUIRE(static_cast<int32_t>(model.tensor_memory().read(i, j)) == gemm(i, j));
            REQUIRE(static_cast<int32_t>(model.tensor_memory().read(64 + i, j)) == gemm(i, j));
        }
    }
    // Rows strictly between the two blocks are untouched.
    for (uint32_t row = 16; row < 64; ++row) {
        for (uint32_t c = 0; c < TMEM_BANKS; ++c) REQUIRE(model.tensor_memory().read(row, c) == 0);
    }
}

// ===========================================================================
// The base applies to ALL FOUR TMEM-touching op types (TMMA, TMEMLD, TMEMRD,
// TMEMZ) -- spec sec 2.2, 2.2.1. With base=32 and literal row 0, every op must
// address absolute row 32 and leave absolute row 0 untouched.
// ===========================================================================
TEST_CASE("TMEMBASE: base applies to TMMA/TMEMLD/TMEMRD/TMEMZ alike",
          "[functional][tensor][tmembase]") {
    auto config = make_config();
    const uint32_t smem_ld = 2048, a_base = 0, b_base = 1024;
    config.kernel_args[0] = smem_ld;  // x1 = TMEMLD source
    config.kernel_args[1] = a_base;   // x2 = TMMA activation base
    config.kernel_args[2] = b_base;   // x3 = TMMA weight base
    FunctionalModel model(config);
    for (uint32_t c = 0; c < TMEM_BANKS; ++c)
        model.shared_memory().write32(smem_ld + 4 * c, 2000 + c);
    stage_tile(model.shared_memory(), a_base, ref_a);
    stage_tile(model.shared_memory(), b_base, ref_b);

    const uint32_t B = 32;
    model.instruction_memory().write(0, encode_tmembase(B));
    model.execute(0, 0);

    // TMEMLD row 0 -> absolute row 32.
    model.instruction_memory().write(1, encode_tmemld(1, 0));
    model.execute(0, 4);
    for (uint32_t c = 0; c < TMEM_BANKS; ++c) {
        REQUIRE(model.tensor_memory().read(B, c) == 2000 + c);
        REQUIRE(model.tensor_memory().read(0, c) == 0);  // literal row 0 untouched
    }

    // TMEMRD row 0 -> reads absolute row 32.
    model.instruction_memory().write(2, encode_tmemrd(5, 0));
    auto rd = model.execute(0, 8);
    for (uint32_t c = 0; c < TMEM_BANKS; ++c) REQUIRE(rd.results[c] == 2000 + c);

    // TMEMZ row 0 -> zeros absolute row 32.
    model.instruction_memory().write(3, encode_tmemz(0));
    model.execute(0, 12);
    for (uint32_t c = 0; c < TMEM_BANKS; ++c) REQUIRE(model.tensor_memory().read(B, c) == 0);

    // TMMA row 0 -> accumulates into absolute rows 32..47.
    model.instruction_memory().write(4, encode_tmma(2, 3, 0, false));
    model.execute(0, 16);
    REQUIRE_FALSE(model.is_panicked());
    for (uint32_t i = 0; i < TENSOR_ARRAY_DIM; ++i)
        for (uint32_t j = 0; j < TENSOR_ARRAY_DIM; ++j)
            REQUIRE(static_cast<int32_t>(model.tensor_memory().read(B + i, j)) == gemm(i, j));
    for (uint32_t c = 0; c < TMEM_BANKS; ++c) REQUIRE(model.tensor_memory().read(0, c) == 0);
}

// ===========================================================================
// The base is independent per warp (spec sec 3): 8 warps with 8 distinct bases
// must not cross-talk in either direction. Each warp w writes a warp-distinct
// payload into its own base row 16*w via TMEMLD(row 0); if warp w's base leaked
// into warp w', w' would write the wrong physical row and the distinct payloads
// would collide detectably.
// ===========================================================================
TEST_CASE("TMEMBASE: per-warp bases do not cross-talk", "[functional][tensor][tmembase]") {
    const uint32_t kWarps = 8;
    auto config = make_config(kWarps);
    FunctionalModel model(config);

    // Per-warp SMEM source region + a warp-distinct payload; per-warp x1 points
    // at that region (init_warp seeds all warps identically, so set x1 by hand).
    for (uint32_t w = 0; w < kWarps; ++w) {
        const uint32_t smem = 0x400 * (w + 1);
        for (uint32_t c = 0; c < TMEM_BANKS; ++c)
            model.shared_memory().write32(smem + 4 * c, (w + 1) * 1000 + c);
        for (uint32_t lane = 0; lane < WARP_SIZE; ++lane)
            model.register_file().write(w, lane, 1, smem);
    }

    // Warp w program at word offset w*8: TMEMBASE(16w); TMEMLD(x1,row0); TMEMRD(x5,row0).
    for (uint32_t w = 0; w < kWarps; ++w) {
        const uint32_t base_idx = w * 8;
        model.instruction_memory().write(base_idx + 0, encode_tmembase(16 * w));
        model.instruction_memory().write(base_idx + 1, encode_tmemld(1, 0));
        model.instruction_memory().write(base_idx + 2, encode_tmemrd(5, 0));
    }

    std::array<TraceEvent, kWarps> readbacks{};
    for (uint32_t w = 0; w < kWarps; ++w) {
        const uint32_t pc0 = w * 8 * 4;
        model.execute(w, pc0);        // TMEMBASE
        model.execute(w, pc0 + 4);    // TMEMLD
        readbacks[w] = model.execute(w, pc0 + 8);  // TMEMRD
    }
    REQUIRE_FALSE(model.is_panicked());

    // Each warp's payload landed in ITS row 16*w, and each warp read ITS row.
    for (uint32_t w = 0; w < kWarps; ++w) {
        for (uint32_t c = 0; c < TMEM_BANKS; ++c) {
            REQUIRE(model.tensor_memory().read(16 * w, c) == (w + 1) * 1000 + c);
            REQUIRE(readbacks[w].results[c] == (w + 1) * 1000 + c);
        }
    }
    // Rows not owned by any warp (16w+1 .. 16w+15) stay zero -- no warp wrote a
    // neighbor's region.
    for (uint32_t w = 0; w < kWarps; ++w)
        for (uint32_t r = 16 * w + 1; r < 16 * (w + 1); ++r)
            for (uint32_t c = 0; c < TMEM_BANKS; ++c)
                REQUIRE(model.tensor_memory().read(r, c) == 0);
}

// ===========================================================================
// Wrap-once-then-clamp (spec sec 2.2, 7.1). Two distinct properties:
//
// (a) The sweep is NOT re-wrapped. With base+imm = 4090 (no 12-bit wrap) and
//     tmem_rows = 4096, TMMA's 16-row sweep hits rows 4090..4105. Rows 4090..
//     4095 are in range and hold GEMM rows 0..5; rows 4096..4105 run off the
//     end and are clamp-DROPPED. Critically, if the sweep re-wrapped, rows
//     4096..4105 would fold to physical rows 0..9 and GEMM rows 6..15 would
//     appear there. Asserting rows 0..15 stay ZERO binds "no re-wrap".
//
// (b) The (base+imm) sum wraps ONCE with & 0xFFF. base=4095, TMEMLD row imm=1
//     -> effective (4096 & 0xFFF) = 0, which is in range for tmem_rows=8 and
//     must receive the data. Without the mask, effective 4096 >= 8 would clamp-
//     drop and row 0 would stay zero -- so a nonzero row 0 proves the wrap.
//     A separately, an unwrapped base=100 (>= 8) must clamp-drop (row stays 0).
// ===========================================================================
TEST_CASE("TMEMBASE: wrap-once-then-clamp -- TMMA sweep does not re-wrap past the last row",
          "[functional][tensor][tmembase]") {
    auto config = make_config(1, /*tmem_rows=*/4096);
    const uint32_t a_base = 0, b_base = 1024;
    config.kernel_args[0] = a_base;
    config.kernel_args[1] = b_base;
    FunctionalModel model(config);
    stage_tile(model.shared_memory(), a_base, ref_a);
    stage_tile(model.shared_memory(), b_base, ref_b);

    model.instruction_memory().write(0, encode_tmembase(4090));
    model.instruction_memory().write(1, encode_tmma(1, 2, 0, false));
    model.execute(0, 0);
    model.execute(0, 4);
    REQUIRE_FALSE(model.is_panicked());

    // In-range prefix: rows 4090..4095 = GEMM output rows 0..5.
    for (uint32_t i = 0; i <= 5; ++i)
        for (uint32_t j = 0; j < TENSOR_ARRAY_DIM; ++j)
            REQUIRE(static_cast<int32_t>(model.tensor_memory().read(4090 + i, j)) == gemm(i, j));
    // No re-wrap: the folded target rows 0..15 must be untouched (all zero).
    for (uint32_t r = 0; r < TENSOR_ARRAY_DIM; ++r)
        for (uint32_t c = 0; c < TMEM_BANKS; ++c)
            REQUIRE(model.tensor_memory().read(r, c) == 0);
}

TEST_CASE("TMEMBASE: wrap-once-then-clamp -- (base+imm) wraps mod 4096, then sec 7.1 clamps",
          "[functional][tensor][tmembase]") {
    auto config = make_config(1, /*tmem_rows=*/8);
    const uint32_t smem = 0;
    FunctionalModel model(config);
    for (uint32_t c = 0; c < TMEM_BANKS; ++c)
        model.shared_memory().write32(smem + 4 * c, 5000 + c);

    SECTION("mask brings an over-4095 sum back into range") {
        // base=4095, TMEMLD row 1 -> (4096 & 0xFFF) = 0, in range for 8 rows.
        model.instruction_memory().write(0, encode_tmembase(4095));
        model.instruction_memory().write(1, encode_tmemld(0, 1));  // x0=0 -> smem base 0
        model.execute(0, 0);
        model.execute(0, 4);
        REQUIRE_FALSE(model.is_panicked());
        for (uint32_t c = 0; c < TMEM_BANKS; ++c)
            REQUIRE(model.tensor_memory().read(0, c) == 5000 + c);
    }

    SECTION("an in-12-bit-but-out-of-tmem effective row is clamp-dropped") {
        // base=100, row 0 -> effective 100 >= tmem_rows(8): TMEMLD dropped,
        // TMEMRD reads zero -- no fault, no panic (sec 7.1).
        model.instruction_memory().write(0, encode_tmembase(100));
        model.instruction_memory().write(1, encode_tmemld(0, 0));
        model.instruction_memory().write(2, encode_tmemrd(5, 0));
        model.execute(0, 0);
        model.execute(0, 4);
        auto rd = model.execute(0, 8);
        REQUIRE_FALSE(model.is_panicked());
        for (uint32_t c = 0; c < TMEM_BANKS; ++c) REQUIRE(rd.results[c] == 0);
        // Every physical row stays zero: nothing was written anywhere.
        for (uint32_t r = 0; r < 8; ++r)
            for (uint32_t c = 0; c < TMEM_BANKS; ++c)
                REQUIRE(model.tensor_memory().read(r, c) == 0);
    }
}

// ===========================================================================
// The clamp boundary at the DEFAULT geometry (spec sec 3, 7.1: 512 rows). The
// cases above pin the clamp RULE at test-chosen bounds; these pin the shipping
// BOUNDARY, so a silent regression of SimConfig::tmem_rows (or a consumer that
// hardcodes a row count instead of reading it) fails here.
//
// Self-check: every assertion below is bound to the configured row count, so
// dropping the default back to 256 makes the row-511 write vanish (clamped)
// and the straddling sweep write only 0 rows instead of 8 -- both fail loudly.
// ===========================================================================
namespace {
constexpr uint32_t kDefaultTmemRows = 512;
}  // namespace

TEST_CASE("TMEM clamp boundary: the default geometry is 512 rows -- 511 lands, 512 drops",
          "[functional][tensor][tmembase]") {
    // The default itself is the claim: the boundary the rest of this test case
    // exercises is the machine's, not a fixture's.
    REQUIRE(SimConfig{}.tmem_rows == kDefaultTmemRows);

    SimConfig config;  // defaults, INCLUDING tmem_rows
    config.num_warps = 1;
    config.start_pc = 0;
    FunctionalModel model(config);
    REQUIRE(model.tensor_memory().num_rows() == kDefaultTmemRows);
    const uint32_t smem = 0;
    for (uint32_t c = 0; c < TMEM_BANKS; ++c)
        model.shared_memory().write32(smem + 4 * c, 6000 + c);

    SECTION("the last in-range row (511) is written and reads back") {
        // Reached through the BASE, not a bare literal, so the base adder is on
        // the tested path: 500 + 11 = 511 < tmem_rows.
        model.instruction_memory().write(0, encode_tmembase(500));
        model.instruction_memory().write(1, encode_tmemld(0, 11));   // -> row 511
        model.instruction_memory().write(2, encode_tmemrd(5, 11));   // -> row 511
        model.execute(0, 0);
        model.execute(0, 4);
        auto rd = model.execute(0, 8);
        REQUIRE_FALSE(model.is_panicked());
        for (uint32_t c = 0; c < TMEM_BANKS; ++c) {
            REQUIRE(model.tensor_memory().read(kDefaultTmemRows - 1, c) == 6000 + c);
            REQUIRE(rd.results[c] == 6000 + c);
        }
    }

    SECTION("the first out-of-range row (512) is clamp-dropped and reads zero") {
        // 500 + 12 = 512 == tmem_rows: the write is silently dropped and the
        // read returns all-zero columns -- no fault, no panic (sec 7.1).
        model.instruction_memory().write(0, encode_tmembase(500));
        model.instruction_memory().write(1, encode_tmemld(0, 12));   // -> row 512
        model.instruction_memory().write(2, encode_tmemrd(5, 12));   // -> row 512
        model.execute(0, 0);
        model.execute(0, 4);
        auto rd = model.execute(0, 8);
        REQUIRE_FALSE(model.is_panicked());
        for (uint32_t c = 0; c < TMEM_BANKS; ++c) REQUIRE(rd.results[c] == 0);
        // Nothing landed anywhere: neither at the clamped row's index modulo
        // the size, nor at the last in-range row.
        for (uint32_t r = 0; r < kDefaultTmemRows; ++r)
            for (uint32_t c = 0; c < TMEM_BANKS; ++c)
                REQUIRE(model.tensor_memory().read(r, c) == 0);
    }
}

TEST_CASE("TMEM clamp boundary: a TMMA sweep straddling 511 writes only the in-range prefix",
          "[functional][tensor][tmembase]") {
    // Spec sec 7.1 at the default geometry: base 504 puts the 16-row sweep at
    // 504..519, so GEMM output rows 0..7 land in rows 504..511 and rows 8..15
    // run off the end and are dropped. No re-wrap, so the folded targets
    // (rows 0..7) must stay zero.
    SimConfig config;  // defaults, INCLUDING tmem_rows
    config.num_warps = 1;
    config.start_pc = 0;
    const uint32_t a_base = 0, b_base = 1024;
    config.kernel_args[0] = a_base;
    config.kernel_args[1] = b_base;
    FunctionalModel model(config);
    stage_tile(model.shared_memory(), a_base, ref_a);
    stage_tile(model.shared_memory(), b_base, ref_b);

    const uint32_t kBase = kDefaultTmemRows - 8;  // 504: half the sweep in range
    model.instruction_memory().write(0, encode_tmembase(static_cast<int32_t>(kBase)));
    model.instruction_memory().write(1, encode_tmma(1, 2, 0, false));
    model.execute(0, 0);
    model.execute(0, 4);
    REQUIRE_FALSE(model.is_panicked());

    // In-range prefix: rows 504..511 hold GEMM output rows 0..7.
    for (uint32_t i = 0; i < 8; ++i)
        for (uint32_t j = 0; j < TENSOR_ARRAY_DIM; ++j)
            REQUIRE(static_cast<int32_t>(model.tensor_memory().read(kBase + i, j)) == gemm(i, j));
    // Everything below the prefix is untouched -- in particular rows 0..15, the
    // targets a re-wrapping sweep would have folded onto.
    for (uint32_t r = 0; r < kBase; ++r)
        for (uint32_t c = 0; c < TMEM_BANKS; ++c)
            REQUIRE(model.tensor_memory().read(r, c) == 0);
    // The clamped tail is unreadable: TMEMRD of row 512 (base 504 + imm 8)
    // returns zeros rather than GEMM row 8.
    model.instruction_memory().write(2, encode_tmemrd(5, 8));
    auto rd = model.execute(0, 8);
    REQUIRE_FALSE(model.is_panicked());
    for (uint32_t c = 0; c < TMEM_BANKS; ++c) REQUIRE(rd.results[c] == 0);
}

// ===========================================================================
// Partial active mask + TMEMBASE -> PANIC_PARTIAL_MASK_OP (spec sec 2.6, cause
// 0x3). TMEMBASE writes a whole-warp register and joins the same fatal-panic
// switch as TMMA/TMEMLD/TMEMZ/TWAIT/BARRIER. Diverge lanes 0-15 vs 16-31, then
// issue TMEMBASE under the narrowed mask.
// ===========================================================================
TEST_CASE("TMEMBASE: partial active mask panics (cause 0x3)",
          "[functional][tensor][tmembase][panic]") {
    auto config = make_config();
    FunctionalModel model(config);
    // 0: x1=lane_id; 4: x2=16; 8: SETRPC arm; 12: BLT (divergent, active
    // narrows to lanes 16-31 on fallthrough); 16: TMEMBASE.
    model.instruction_memory().write(0, encode_csrrs_lane_id(1));
    model.instruction_memory().write(1, encode_addi(2, 0, 16));
    model.instruction_memory().write(2, encode_setrpc(1000));
    model.instruction_memory().write(3, encode_blt(1, 2, 1000));
    model.instruction_memory().write(4, encode_tmembase(64));
    for (int i = 0; i < 4; ++i) model.execute(0, i * 4);
    REQUIRE_FALSE(model.is_panicked());
    REQUIRE(model.active_mask(0) == lane_range_mask(16, 31));  // genuinely partial

    auto evt = model.execute(0, 16);
    REQUIRE(evt.decoded.type == InstructionType::TMEMBASE);
    REQUIRE(model.is_panicked());
    REQUIRE(model.panic_cause() == isa::PANIC_PARTIAL_MASK_OP);
    REQUIRE(model.panic_pc() == 16);
    REQUIRE(model.panic_warp() == 0);
}

// ===========================================================================
// The base resets to 0 on kernel launch AND reset() (spec sec 6.6): a set base
// must not survive either, restoring absolute (literal) addressing so a binary
// that never issues TMEMBASE is bit-identical to the pre-TMEMBASE model.
// ===========================================================================
TEST_CASE("TMEMBASE: reset()/launch clears the base", "[functional][tensor][tmembase]") {
    SECTION("kernel launch (init_kernel) clears the base") {
        auto config = make_config();
        const uint32_t smem = 0;
        FunctionalModel model(config);
        for (uint32_t c = 0; c < TMEM_BANKS; ++c)
            model.shared_memory().write32(smem + 4 * c, 7000 + c);

        // Set base 64, prove it took (TMEMLD row 0 -> absolute row 64).
        model.instruction_memory().write(0, encode_tmembase(64));
        model.instruction_memory().write(1, encode_tmemld(0, 0));  // x0 -> smem base 0
        model.execute(0, 0);
        model.execute(0, 4);
        REQUIRE(model.tensor_memory().read(64, 0) == 7000);

        // Relaunch: the base clears; TMEM and SMEM persist (spec sec 6.6).
        model.init_kernel(config);
        for (uint32_t c = 0; c < TMEM_BANKS; ++c)
            model.shared_memory().write32(smem + 4 * c, 8000 + c);

        // TMEMLD row 5 now resolves to ABSOLUTE row 5 (base back to 0).
        model.instruction_memory().write(2, encode_tmemld(0, 5));
        model.execute(0, 8);
        REQUIRE_FALSE(model.is_panicked());
        for (uint32_t c = 0; c < TMEM_BANKS; ++c) {
            REQUIRE(model.tensor_memory().read(5, c) == 8000 + c);   // absolute row 5
            REQUIRE(model.tensor_memory().read(69, c) == 0);         // NOT 5 + old base 64
        }
    }

    SECTION("reset() clears the base") {
        auto config = make_config();
        FunctionalModel model(config);
        model.instruction_memory().write(0, encode_tmembase(64));
        model.execute(0, 0);

        model.reset();  // active_mask restored to full, base cleared, TMEM zeroed
        for (uint32_t c = 0; c < TMEM_BANKS; ++c)
            model.shared_memory().write32(4 * c, 9000 + c);

        // TMEMLD row 5 -> absolute row 5 (base 0 after reset), not row 69.
        model.instruction_memory().write(1, encode_tmemld(0, 5));
        model.execute(0, 4);
        REQUIRE_FALSE(model.is_panicked());
        for (uint32_t c = 0; c < TMEM_BANKS; ++c) {
            REQUIRE(model.tensor_memory().read(5, c) == 9000 + c);
            REQUIRE(model.tensor_memory().read(69, c) == 0);
        }
    }
}

// ===========================================================================
// Timing: TMEMBASE is issue-consumed with no park, no gate, no rest reason
// (spec sec 2.5). A minimal scheduler fixture mirroring
// test_warp_scheduler.cpp's SchedulerFixture.
// ===========================================================================
namespace {
struct SchedulerFixture {
    SimConfig config;
    FunctionalModel func_model;
    Stats stats;
    Scoreboard scoreboard;
    BranchShadowTracker branch_tracker;
    std::vector<WarpState> warps;
    std::unique_ptr<WarpScheduler> scheduler;

    explicit SchedulerFixture(uint32_t num_warps = 1)
        : config(), func_model(config) {
        config.num_warps = num_warps;
        config.start_pc = 0;
        func_model = FunctionalModel(config);
        for (uint32_t w = 0; w < num_warps; ++w) {
            warps.emplace_back(2);
            warps.back().reset(0);
        }
        scheduler = std::make_unique<WarpScheduler>(
            num_warps, warps.data(), func_model, stats,
            config.multiply_pipeline_stages);
        scheduler->set_dependencies(&scoreboard, &branch_tracker, nullptr);
    }

    void load_and_push(uint32_t warp, uint32_t pc, uint32_t raw) {
        func_model.instruction_memory().write(pc / 4, raw);
        BufferEntry entry;
        entry.decoded = Decoder::decode(raw);
        entry.warp_id = warp;
        entry.pc = pc;
        warps[warp].instr_buffer.push(entry);
    }
    // One scheduler cycle. The issue stage is three ranks deep (spec sec
    // 4.3): a candidate pushed before step k is JUDGED by the ELIG rank at
    // step k, PICKED by the SELECT rank at step k+1 (where the buffer pop,
    // the functional execute, total_instructions_issued and the committed
    // diagnostic all land), and PUBLISHED onto the issue face by the ACT rank
    // at step k+2 (current_output()).
    void step() {
        scoreboard.seed_next();
        scheduler->evaluate();
        scheduler->commit();
        for (auto& w : warps) w.instr_buffer.commit();
        scoreboard.commit();
    }
};
}  // namespace

TEST_CASE("WarpScheduler: TMEMBASE is issue-consumed -- no dispatch, no park, ISSUED",
          "[scheduler][tensor][tmembase]") {
    // TMEMBASE occupies the single issue slot (counts in
    // total_instructions_issued) but engages no execution unit (no opcoll
    // output), reserves no writeback slot / arms no unit_busy_ (no unit-busy
    // stall counters move), does NOT park the warp (no barrier arrived bit),
    // and produces the ISSUED diagnostic -- never a stall/rest reason.
    //
    // Self-check: a 0-cycle stub that dispatched TMEMBASE to a unit would set
    // current_output(); a version that parked it would set the arrived bit and
    // diagnose AT_BARRIER. Both are asserted against here.
    SchedulerFixture f(1);
    f.load_and_push(0, 0, encode_tmembase(64));

    f.step();  // ELIG judges it; nothing is decided yet
    REQUIRE(f.stats.total_instructions_issued == 0);

    f.step();  // SELECT consumes it
    REQUIRE_FALSE(f.scheduler->current_output().has_value());       // no dispatch
    REQUIRE(f.scheduler->current_diagnostics()[0] == SchedulerIssueOutcome::ISSUED);
    REQUIRE(f.stats.total_instructions_issued == 1);                // occupies the slot
    REQUIRE_FALSE(f.scheduler->current_barrier_arrived()[0]);       // not parked
    REQUIRE(f.stats.barrier_arrivals == 0);
    REQUIRE(f.stats.warp_stall_unit_busy[0] == 0);                  // no structural gate
    REQUIRE(f.warps[0].instr_buffer.is_empty());                   // retired (buffer popped)
    // An issue-consumed op leaves no record for the ACT rank to publish, so
    // the face stays empty on the cycle a dispatched op would have reached it.
    REQUIRE_FALSE(f.scheduler->current_act_output().has_value());
    f.step();
    REQUIRE_FALSE(f.scheduler->current_output().has_value());
}

TEST_CASE("WarpScheduler: TMEMBASE does not park the warp -- the next op issues immediately",
          "[scheduler][tensor][tmembase]") {
    // Unlike BARRIER, TMEMBASE does not park the warp: it remains issue-eligible
    // on the very next SELECT. The ELIG rank that runs beside the TMEMBASE's
    // pick judges the entry BEHIND the popped head (spec sec 4.3's intra-face
    // fold), so the ADDI is picked the cycle after the TMEMBASE and reaches
    // the issue face two cycles after that. If TMEMBASE parked the warp, the
    // ADDI would never issue.
    SchedulerFixture f(1);
    f.load_and_push(0, 0, encode_tmembase(64));
    f.load_and_push(0, 4, encode_addi(5, 0, 42));

    f.step();  // ELIG judges the TMEMBASE

    f.step();  // SELECT consumes the TMEMBASE; ELIG judges the ADDI behind it
    REQUIRE_FALSE(f.scheduler->current_output().has_value());
    REQUIRE(f.scheduler->current_diagnostics()[0] == SchedulerIssueOutcome::ISSUED);
    REQUIRE(f.stats.total_instructions_issued == 1);

    f.step();  // SELECT picks the ADDI -- proves the warp was not parked
    REQUIRE(f.scheduler->current_diagnostics()[0] == SchedulerIssueOutcome::ISSUED);
    REQUIRE(f.stats.total_instructions_issued == 2);

    f.step();  // ACT publishes the ADDI onto the issue face
    REQUIRE(f.scheduler->current_output().has_value());
    REQUIRE(f.scheduler->current_output()->decoded.type == InstructionType::ALU_I);
}

TEST_CASE("WarpScheduler: TMEMBASE has no scan-time gate -- issues with tensor ops outstanding",
          "[scheduler][tensor][tmembase]") {
    // Unlike TWAIT, TMEMBASE is NOT held while the warp's
    // outstanding-tensor counter is nonzero (there is nothing to wait on).
    // Force a nonzero counter, then TMEMBASE must still issue this cycle.
    //
    // Self-check: this is the exact scenario in which TWAIT stalls
    // (twait_stall_cycles++). If TMEMBASE erroneously shared that gate it would
    // stall too; the assertions below would then fail.
    SchedulerFixture f(1);
    f.scoreboard.seed_next();
    f.scoreboard.increment_outstanding_tensor(0);
    f.scoreboard.commit();
    REQUIRE(f.scoreboard.current_outstanding_tensor(0) == 1);

    f.load_and_push(0, 0, encode_tmembase(96));
    f.step();  // ELIG judges it -- the outstanding-tensor counter gates nothing
    f.step();  // SELECT consumes it

    REQUIRE(f.scheduler->current_diagnostics()[0] == SchedulerIssueOutcome::ISSUED);
    REQUIRE(f.stats.total_instructions_issued == 1);
    REQUIRE(f.stats.twait_stall_cycles == 0);
    REQUIRE(f.stats.warp_stall_scoreboard[0] == 0);
    REQUIRE_FALSE(f.scheduler->current_output().has_value());
}

TEST_CASE("WarpScheduler: back-to-back TMEMBASE issue one per cycle (arms no unit_busy_)",
          "[scheduler][tensor][tmembase]") {
    // TMEMBASE arms no unit_busy_ countdown and reserves no writeback slot: a
    // stream of TMEMBASEs must issue at 1/cycle with no self-inflicted
    // structural stall. If TMEMBASE armed a unit-busy countdown on its SYSTEM
    // routing, or reserved a writeback slot, the second issue would stall.
    //
    // The stream runs one TMEMBASE behind the pushes: the ELIG rank judges the
    // entry pushed this step and the SELECT rank picks the one judged last
    // step, so every step after the first carries an ISSUED diagnostic and the
    // stream needs one trailing step to consume the last push.
    SchedulerFixture f(1);
    constexpr uint32_t kCount = 6;
    for (uint32_t i = 0; i < kCount; ++i) {
        f.load_and_push(0, i * 4, encode_tmembase(static_cast<int32_t>(i)));
        f.step();
        if (i > 0) {
            REQUIRE(f.scheduler->current_diagnostics()[0] == SchedulerIssueOutcome::ISSUED);
        }
    }
    f.step();  // the last push's SELECT
    REQUIRE(f.scheduler->current_diagnostics()[0] == SchedulerIssueOutcome::ISSUED);
    REQUIRE(f.stats.total_instructions_issued == kCount);
    REQUIRE(f.stats.warp_stall_unit_busy[0] == 0);
    for (uint32_t u = 0; u < f.stats.scheduler_unit_busy_stall_cycles.size(); ++u)
        REQUIRE(f.stats.scheduler_unit_busy_stall_cycles[u] == 0);
    for (uint32_t u = 0; u < f.stats.scheduler_writeback_contention_stall_cycles.size(); ++u)
        REQUIRE(f.stats.scheduler_writeback_contention_stall_cycles[u] == 0);
}
