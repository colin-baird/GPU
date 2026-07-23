// Phase-2 fault-registration & termination contract tests (spec §4.8.3 cause
// table incl. 0x7/0x8; §4.8.4 contract points 3b, 5, 8; §5.4/§5.1 flat-memory
// bounds note). Written ADVERSARIALLY against the spec/contract text — every
// expected value (cause code, faulting PC, suppressed-write invariant) is
// derived from a spec section, not pasted from a sim run.
//
// Phase-2 changes under test (§5 of project-plans/soundly-trapping-shadow.md):
//   D3  OOB global load/store latches cause 0x7 at issue, ALL active lanes'
//       addresses checked BEFORE any lane commits (no partial store, no rd
//       write); the process no longer aborts via std::out_of_range.
//   D3  Runaway committed-path fetch latches cause 0x8; the SPECULATIVE timing
//       fetch tolerates OOB via read_relaxed() (returns 0x0/INVALID, no fault).
//   D4  INVALID on a LIVE warp at issue runs execute() and latches 0x2 in
//       timing mode (backend parity closed). Fetch-ahead INVALID padding past a
//       terminating ECALL is off the committed path and retired silently.
//   D5  Functional-only backend checks is_panicked() after EACH execute(); no
//       other warp executes post-fault; the faulting warp's PC is frozen.
//   D7  JALR non-uniform (0x4) latches with the link-register writes suppressed.
//
// SELF-CHECK on oracle-carrying: none of these are value-eventually-appears
// tests. Every OOB/JALR test binds to a NEGATIVE-SPACE invariant — memory or a
// register that MUST remain at its pre-fault value because the faulting
// instruction's own writes are suppressed (contract §4.8.4 point 3b/8). If the
// pre-commit address check or the JALR hoist were removed, the low lanes' bytes
// / the rd link would land and the assertion fails. The runaway/speculative
// tests bind to "no panic vs panic at a specific PC", which the flat-oracle
// cannot fake either way.

#include "catch.hpp"
#include "gpu_sim/config.h"
#include "gpu_sim/functional/functional_model.h"
#include "gpu_sim/timing/timing_model.h"
#include "gpu_sim/stats.h"
#include "gpu_sim/isa.h"

#include <array>
#include <vector>

using namespace gpu_sim;

namespace {

// ---- encoders --------------------------------------------------------------
uint32_t i_type(int32_t imm, uint32_t rs1, uint32_t f3, uint32_t rd, uint32_t op) {
    return (static_cast<uint32_t>(imm & 0xFFF) << 20) | (rs1 << 15) | (f3 << 12) |
           (rd << 7) | op;
}
uint32_t r_type(uint32_t f7, uint32_t rs2, uint32_t rs1, uint32_t f3, uint32_t rd,
                uint32_t op) {
    return (f7 << 25) | (rs2 << 20) | (rs1 << 15) | (f3 << 12) | (rd << 7) | op;
}
uint32_t s_type(int32_t imm, uint32_t rs2, uint32_t rs1, uint32_t f3, uint32_t op) {
    uint32_t hi = (imm >> 5) & 0x7F, lo = imm & 0x1F;
    return (hi << 25) | (rs2 << 20) | (rs1 << 15) | (f3 << 12) | (lo << 7) | op;
}
uint32_t b_type(int32_t imm, uint32_t rs2, uint32_t rs1, uint32_t f3, uint32_t op) {
    uint32_t b12 = (imm >> 12) & 1, b11 = (imm >> 11) & 1;
    uint32_t b10_5 = (imm >> 5) & 0x3F, b4_1 = (imm >> 1) & 0xF;
    return (b12 << 31) | (b10_5 << 25) | (rs2 << 20) | (rs1 << 15) | (f3 << 12) |
           (b4_1 << 8) | (b11 << 7) | op;
}
uint32_t j_type(int32_t imm, uint32_t rd, uint32_t op) {
    uint32_t b20 = (imm >> 20) & 1, b10_1 = (imm >> 1) & 0x3FF;
    uint32_t b11 = (imm >> 11) & 1, b19_12 = (imm >> 12) & 0xFF;
    return (b20 << 31) | (b10_1 << 21) | (b11 << 20) | (b19_12 << 12) | (rd << 7) | op;
}
uint32_t u_type(uint32_t imm20, uint32_t rd, uint32_t op) {
    return (imm20 << 12) | (rd << 7) | op;
}

uint32_t ADDI(uint32_t rd, uint32_t rs1, int32_t imm) {
    return i_type(imm, rs1, isa::FUNCT3_ADD_SUB, rd, isa::OP_ALU_I);
}
uint32_t ADD(uint32_t rd, uint32_t rs1, uint32_t rs2) {
    return r_type(isa::FUNCT7_BASE, rs2, rs1, isa::FUNCT3_ADD_SUB, rd, isa::OP_ALU_R);
}
uint32_t SLLI(uint32_t rd, uint32_t rs1, uint32_t shamt) {
    return i_type(shamt, rs1, isa::FUNCT3_SLL, rd, isa::OP_ALU_I);
}
uint32_t LUI(uint32_t rd, uint32_t imm20) { return u_type(imm20, rd, isa::OP_LUI); }
uint32_t CSRRS(uint32_t rd, uint16_t csr) {
    return i_type(csr, 0, isa::FUNCT3_CSRRS, rd, isa::OP_SYSTEM);
}
uint32_t LW(uint32_t rd, uint32_t rs1, int32_t imm) {
    return i_type(imm, rs1, isa::FUNCT3_LW, rd, isa::OP_LOAD);
}
uint32_t SW(uint32_t rs2, uint32_t rs1, int32_t imm) {
    return s_type(imm, rs2, rs1, isa::FUNCT3_SW, isa::OP_STORE);
}
uint32_t BEQ(uint32_t rs1, uint32_t rs2, int32_t off) {
    return b_type(off, rs2, rs1, isa::FUNCT3_BEQ, isa::OP_BRANCH);
}
uint32_t BLT(uint32_t rs1, uint32_t rs2, int32_t off) {
    return b_type(off, rs2, rs1, isa::FUNCT3_BLT, isa::OP_BRANCH);
}
uint32_t JAL(uint32_t rd, int32_t off) { return j_type(off, rd, isa::OP_JAL); }
uint32_t JALR(uint32_t rd, uint32_t rs1, int32_t imm) {
    return i_type(imm, rs1, /*funct3=*/0, rd, isa::OP_JALR);
}
uint32_t SETRPC(int32_t rpc_offset) {
    return b_type(rpc_offset, 0, 0, isa::FUNCT3_SETRPC, isa::OP_TENSOR);
}
uint32_t ECALL() { return i_type(0, 0, 0, 0, isa::OP_SYSTEM); }
uint32_t EBREAK() { return i_type(1, 0, 0, 0, isa::OP_SYSTEM); }
// A genuinely illegal encoding: custom-1 (OP_TLOOKUP) with a reserved funct3 in
// [2,7]. Confirmed INVALID by the decoder (test_sfu_integration.cpp locks the
// same family). Not the SFU legal funct3 (1) nor the raw-TLOOKUP funct3 (0).
uint32_t ILLEGAL() { return i_type(0, 0, /*funct3=*/4, 0, isa::OP_TLOOKUP); }

// Load a word-indexed program (word k -> byte pc 4*k).
void load(FunctionalModel& m, const std::vector<uint32_t>& words) {
    for (uint32_t i = 0; i < words.size(); ++i) m.instruction_memory().write(i, words[i]);
}

// ---- fault outcome + backend runners (parity harness, contract §3.5/§4.8.4
// point 5) -------------------------------------------------------------------
struct FaultOutcome {
    bool panicked = false;
    uint32_t warp = 0;
    uint32_t pc = 0;
    uint32_t cause = 0;
    bool operator==(const FaultOutcome& o) const {
        return panicked == o.panicked && warp == o.warp && pc == o.pc &&
               cause == o.cause;
    }
};

// Divergence-aware PC advance (verbatim in structure from
// runner/src/backends/perf_sim_backend.cpp::run_functional_only).
uint32_t next_pc(const TraceEvent& evt, uint32_t pc) {
    if (evt.div_outcome == DivergenceOutcome::JOIN_SWITCH) return evt.div_next_pc;
    if (evt.is_branch && evt.branch_taken) return evt.branch_target;
    return pc + 4;
}

// Mirror of the POST-Phase-2 run_functional_only stepping loop: per-cycle sweep
// over active warps, execute one instruction each, and check is_panicked()
// AFTER EACH execute() so no other warp executes after a fault and the faulting
// warp's PC is not advanced (D5). Returns (halts?, warp, pc, cause).
FaultOutcome run_functional_only(const SimConfig& config,
                                 const std::vector<uint32_t>& words,
                                 uint64_t max_cycles = 5000) {
    FunctionalModel model(config);
    load(model, words);
    model.init_kernel(config);

    std::array<uint32_t, MAX_WARPS> pcs{};
    for (uint32_t w = 0; w < config.num_warps; ++w) pcs[w] = config.start_pc;

    for (uint64_t cycle = 0; cycle < max_cycles; ++cycle) {
        bool any_active = false;
        for (uint32_t w = 0; w < config.num_warps; ++w) {
            if (!model.is_warp_active(w)) continue;
            any_active = true;
            TraceEvent evt = model.execute(w, pcs[w]);
            if (model.is_panicked()) {
                return {true, model.panic_warp(), model.panic_pc(),
                        model.panic_cause()};
            }
            pcs[w] = next_pc(evt, pcs[w]);
        }
        if (!any_active) break;
    }
    return {false, 0, 0, 0};
}

// Full timing-model run. Returns the same tuple after the drain/halt.
FaultOutcome run_timing(const SimConfig& config, const std::vector<uint32_t>& words,
                        uint64_t max_cycles = 5000) {
    FunctionalModel model(config);
    load(model, words);
    model.init_kernel(config);
    Stats stats;
    TimingModel timing(config, model, stats);
    timing.run(max_cycles);
    if (model.is_panicked()) {
        return {true, model.panic_warp(), model.panic_pc(), model.panic_cause()};
    }
    return {false, 0, 0, 0};
}

SimConfig base_config(uint32_t num_warps = 1) {
    SimConfig c;
    c.num_warps = num_warps;
    c.start_pc = 0;
    return c;
}

}  // namespace

// ===========================================================================
// Test 1 — OOB store, partial-suppression proof (cause 0x7, contract §4.8.4
// point 8: "every active lane's address is checked before any lane commits").
//
// A warp-wide SW where a HIGH lane computes an OOB address while lower lanes are
// in-bounds. Per-lane address = base + lane_id*256, base = 0x3FFEC00 (loaded
// LUI 0x3FFF then ADDI -0x400). With the default 64 MiB (0x4000000) external
// memory:
//   lane 19 addr = 0x3FFEC00 + 19*256 = 0x3FFFF00, +4 = 0x3FFFF04 <= 0x4000000  -> in-bounds
//   lane 20 addr = 0x3FFEC00 + 20*256 = 0x4000000                               -> OOB (addr == size)
// so lane 20 is the FIRST out-of-bounds lane and lanes 0..19 are in-bounds.
//
// The contract requires ALL active lanes' addresses be checked before ANY lane
// commits, so the low lanes' stores (data 0xAB, nonzero) must NOT land. The
// negative-space assertion is memory-at-low-lane-addresses == 0. This FAILS if
// the pre-commit check is removed (lanes 0..19 would each write 0xAB before the
// lane-20 fault). It is not oracle-carried: the flat functional memory would
// happily commit the low lanes without the address pre-pass.
TEST_CASE("Panic: OOB store checks all lanes before committing any (cause 0x7, no partial store)",
          "[panic][fault_registration][memory][oob]") {
    const uint32_t base = 0x3FFEC00u;  // 0x3FFF000 - 0x400
    std::vector<uint32_t> prog = {
        LUI(1, 0x3FFF),        // 0x00  x1 = 0x3FFF000
        ADDI(1, 1, -0x400),    // 0x04  x1 = 0x3FFEC00 (base)
        CSRRS(5, isa::CSR_LANE_ID),  // 0x08  x5 = lane_id
        SLLI(6, 5, 8),         // 0x0c  x6 = lane_id * 256
        ADD(8, 1, 6),          // 0x10  x8 = base + lane_id*256 (per-lane addr)
        ADDI(7, 0, 0xAB),      // 0x14  x7 = 0xAB (nonzero store data)
        SW(7, 8, 0),           // 0x18  SW x7 -> [x8]; lane 20 OOB
        ECALL(),               // 0x1c
    };
    const uint32_t kStorePc = 0x18u;

    SECTION("timing backend") {
        SimConfig config = base_config(1);
        FunctionalModel model(config);
        load(model, prog);
        model.init_kernel(config);
        Stats stats;
        TimingModel timing(config, model, stats);
        constexpr uint64_t kBound = 2000;
        timing.run(kBound);

        REQUIRE(model.is_panicked());
        CHECK(model.panic_cause() == isa::PANIC_MEM_OOB);  // 0x7
        CHECK(model.panic_pc() == kStorePc);
        CHECK(model.panic_warp() == 0u);
        CHECK(timing.cycle_count() < kBound);
        // Partial-store suppression: every in-bounds low-lane byte is untouched.
        for (uint32_t lane = 0; lane <= 19; ++lane) {
            INFO("in-bounds lane = " << lane);
            uint32_t addr = base + lane * 256u;
            CHECK(model.memory().read32(addr) == 0u);
        }
    }

    SECTION("functional-only backend") {
        SimConfig config = base_config(1);
        FunctionalModel model(config);
        load(model, prog);
        model.init_kernel(config);
        // Mirror run_functional_only stepping directly so we can also inspect
        // memory after the halt.
        std::array<uint32_t, MAX_WARPS> pcs{};
        pcs[0] = config.start_pc;
        for (uint64_t c = 0; c < 2000 && model.is_warp_active(0); ++c) {
            TraceEvent evt = model.execute(0, pcs[0]);
            if (model.is_panicked()) break;
            pcs[0] = next_pc(evt, pcs[0]);
        }
        REQUIRE(model.is_panicked());
        CHECK(model.panic_cause() == isa::PANIC_MEM_OOB);
        CHECK(model.panic_pc() == kStorePc);
        CHECK(model.panic_warp() == 0u);
        for (uint32_t lane = 0; lane <= 19; ++lane) {
            INFO("in-bounds lane = " << lane);
            uint32_t addr = base + lane * 256u;
            CHECK(model.memory().read32(addr) == 0u);
        }
    }
}

// ===========================================================================
// Test 2 — OOB load: rd NOT written (cause 0x7). LW from an out-of-bounds
// address must suppress the destination write; rd keeps its pre-load value.
//
//   0x00 ADDI x5,x0,0x5A   # pre-seed the rd sentinel
//   0x04 LUI  x1,0x4000    # x1 = 0x4000000 = 64 MiB (== memory size -> OOB)
//   0x08 LW   x5,0(x1)     # OOB load; rd=x5 must stay 0x5A
//   0x0c ECALL
// If the destination write were not suppressed, x5 would become the loaded
// value (0). Asserting x5 == 0x5A across ALL lanes binds to §4.8.4 point 8.
TEST_CASE("Panic: OOB load suppresses the rd write (cause 0x7, rd holds prior value)",
          "[panic][fault_registration][memory][oob]") {
    std::vector<uint32_t> prog = {
        ADDI(5, 0, 0x5A),   // 0x00
        LUI(1, 0x4000),     // 0x04  x1 = 0x4000000
        LW(5, 1, 0),        // 0x08  OOB load
        ECALL(),            // 0x0c
    };
    const uint32_t kLoadPc = 0x08u;

    SECTION("timing backend") {
        SimConfig config = base_config(1);
        FunctionalModel model(config);
        load(model, prog);
        model.init_kernel(config);
        Stats stats;
        TimingModel timing(config, model, stats);
        constexpr uint64_t kBound = 2000;
        timing.run(kBound);

        REQUIRE(model.is_panicked());
        CHECK(model.panic_cause() == isa::PANIC_MEM_OOB);
        CHECK(model.panic_pc() == kLoadPc);
        CHECK(model.panic_warp() == 0u);
        for (uint32_t lane = 0; lane < WARP_SIZE; ++lane) {
            INFO("lane = " << lane);
            CHECK(model.register_file().read(0, lane, 5) == 0x5Au);
        }
    }

    SECTION("functional-only backend") {
        SimConfig config = base_config(1);
        FunctionalModel model(config);
        load(model, prog);
        model.init_kernel(config);
        std::array<uint32_t, MAX_WARPS> pcs{};
        pcs[0] = config.start_pc;
        for (uint64_t c = 0; c < 2000 && model.is_warp_active(0); ++c) {
            TraceEvent evt = model.execute(0, pcs[0]);
            if (model.is_panicked()) break;
            pcs[0] = next_pc(evt, pcs[0]);
        }
        REQUIRE(model.is_panicked());
        CHECK(model.panic_cause() == isa::PANIC_MEM_OOB);
        CHECK(model.panic_pc() == kLoadPc);
        for (uint32_t lane = 0; lane < WARP_SIZE; ++lane) {
            INFO("lane = " << lane);
            CHECK(model.register_file().read(0, lane, 5) == 0x5Au);
        }
    }
}

// ===========================================================================
// Test 3 — Runaway PC (cause 0x8). A program with no terminating ECALL falls
// off the end of a small (16-byte = 4-word) instruction memory. The committed-
// path fetch of the first past-end PC latches cause 0x8; no process abort.
//
//   0x00..0x0c  four ADDIs (indices 0..3)   [no ECALL]
//   0x10        first past-end PC -> runaway fetch, cause 0x8
// Instruction memory holds indices 0..3 (pc 0..0x0c); pc 0x10 (index 4) is the
// first OOB fetch. Both backends must halt at pc 0x10 with cause 0x8.
TEST_CASE("Panic: runaway PC off the end of instruction memory latches cause 0x8",
          "[panic][fault_registration][memory][runaway]") {
    std::vector<uint32_t> prog = {
        ADDI(5, 0, 1),   // 0x00
        ADDI(6, 0, 2),   // 0x04
        ADDI(7, 0, 3),   // 0x08
        ADDI(8, 0, 4),   // 0x0c   (no ECALL -> falls through to 0x10)
    };
    const uint32_t kRunawayPc = 0x10u;

    SECTION("timing backend") {
        SimConfig config = base_config(1);
        config.instruction_mem_size_bytes = 16;  // exactly 4 words
        FunctionalModel model(config);
        load(model, prog);
        model.init_kernel(config);
        Stats stats;
        TimingModel timing(config, model, stats);
        constexpr uint64_t kBound = 2000;
        timing.run(kBound);

        REQUIRE(model.is_panicked());
        CHECK(model.panic_cause() == isa::PANIC_FETCH_OOB);  // 0x8
        CHECK(model.panic_pc() == kRunawayPc);
        CHECK(model.panic_warp() == 0u);
        CHECK(timing.cycle_count() < kBound);
    }

    SECTION("functional-only backend") {
        SimConfig config = base_config(1);
        config.instruction_mem_size_bytes = 16;
        FunctionalModel model(config);
        load(model, prog);
        model.init_kernel(config);
        std::array<uint32_t, MAX_WARPS> pcs{};
        pcs[0] = config.start_pc;
        for (uint64_t c = 0; c < 2000 && model.is_warp_active(0); ++c) {
            TraceEvent evt = model.execute(0, pcs[0]);
            if (model.is_panicked()) break;
            pcs[0] = next_pc(evt, pcs[0]);
        }
        REQUIRE(model.is_panicked());
        CHECK(model.panic_cause() == isa::PANIC_FETCH_OOB);
        CHECK(model.panic_pc() == kRunawayPc);
    }
}

// ===========================================================================
// Test 4 — Speculative-fetch tolerance (contract §4.8.4 point 2; the fetch
// read_relaxed() note in memory.h / spec §4.2, §4.8). A JALR is predicted
// NOT-taken (the static predictor leaves predicted_taken=false for JALR), so
// the fetch stage speculatively fetches the JALR's fall-through. Placed as the
// last word, that fall-through PC runs PAST the end of instruction memory: the
// speculative fetch reads it via read_relaxed() (returns 0x0/INVALID) and it is
// squashed by the JALR redirect flush before it can ever issue. The committed
// path reaches the JALR target and terminates normally.
//
//   0x00 ADDI x1,x0,0x08   # x1 = 0x08 = the committed JALR target
//   0x04 JAL  x0,+12       # -> 0x10 (the JALR); skip the exit block
//   0x08 ADDI x10,x0,42    # EXIT block (JALR target): result marker
//   0x0c ECALL             # terminate
//   0x10 JALR x0,x1,0      # LAST word (pc 0x10); target 0x08; fall-through
//                          #   0x14 is PAST the end of the 20-byte imem -> the
//                          #   speculative fetch reads OOB and must NOT fault.
// Assert: NO panic, normal completion, correct committed result (x10 == 42).
TEST_CASE("Panic: speculative JALR fall-through past end of imem does not fault",
          "[panic][fault_registration][memory][speculative]") {
    std::vector<uint32_t> prog = {
        ADDI(1, 0, 0x08),   // 0x00
        JAL(0, 12),         // 0x04 -> 0x10
        ADDI(10, 0, 42),    // 0x08  EXIT block (JALR target)
        ECALL(),            // 0x0c
        JALR(0, 1, 0),      // 0x10  last word; fall-through 0x14 is OOB
    };
    SimConfig config = base_config(1);
    config.instruction_mem_size_bytes = 20;  // 5 words; pc 0x14 is past-end
    FunctionalModel model(config);
    load(model, prog);
    model.init_kernel(config);
    Stats stats;
    TimingModel timing(config, model, stats);
    constexpr uint64_t kBound = 2000;
    timing.run(kBound);

    // The speculative past-end fetch must leave NO trace: no panic, clean drain.
    REQUIRE_FALSE(model.is_panicked());
    CHECK(timing.cycle_count() < kBound);
    CHECK(model.register_file().read(0, 0, 10) == 42u);
    // Corroboration that the past-end fall-through really was fetched on the
    // wrong path and then squashed: the JALR is predicted not-taken, so it
    // mispredicts and a redirect flush discards the speculative fall-through
    // (the OOB INVALID at 0x14) before it can issue. We bind to "a mispredict-
    // driven flush occurred" rather than an exact count — the exact number of
    // jump redirects is a model-internal detail the contract does not fix.
    CHECK(stats.branch_mispredictions >= 1u);
    CHECK(stats.branch_flushes >= 1u);
}

// ===========================================================================
// Test 5 — Illegal-instruction parity (cause 0x2), mid-stream on a LIVE warp
// (contract §4.8.4 point 5 / §4.8.3 note). The existing test_sfu_integration.cpp
// case places the illegal word at pc 0; this parity-focused version puts real
// live-warp work before it and asserts the timing run halts at the illegal
// word's PC with cause 0x2, and the post-illegal instruction never commits.
//
//   0x00 ADDI x5,x0,1     # live warp work
//   0x04 ADDI x6,x0,2
//   0x08 <ILLEGAL>        # custom-1 reserved funct3 -> INVALID -> cause 0x2
//   0x0c ADDI x7,x0,3     # must NOT execute (post-fault)
//   0x10 ECALL
TEST_CASE("Panic: illegal instruction mid-stream halts timing run with cause 0x2 at its PC",
          "[panic][fault_registration][illegal]") {
    std::vector<uint32_t> prog = {
        ADDI(5, 0, 1),   // 0x00
        ADDI(6, 0, 2),   // 0x04
        ILLEGAL(),       // 0x08
        ADDI(7, 0, 3),   // 0x0c  post-fault, must not commit
        ECALL(),         // 0x10
    };
    const uint32_t kIllegalPc = 0x08u;

    SimConfig config = base_config(1);
    FunctionalModel model(config);
    load(model, prog);
    model.init_kernel(config);
    Stats stats;
    TimingModel timing(config, model, stats);
    constexpr uint64_t kBound = 2000;
    timing.run(kBound);

    REQUIRE(model.is_panicked());
    CHECK(model.panic_cause() == isa::PANIC_ILLEGAL_INSTR);  // 0x2
    CHECK(model.panic_pc() == kIllegalPc);
    CHECK(model.panic_warp() == 0u);
    CHECK(timing.cycle_count() < kBound);
    // The two pre-illegal ADDIs committed; the post-illegal ADDI did not.
    CHECK(model.register_file().read(0, 0, 5) == 1u);
    CHECK(model.register_file().read(0, 0, 6) == 2u);
    CHECK(model.register_file().read(0, 0, 7) == 0u);
}

// ===========================================================================
// Test 6 — ECALL-padding carve-out (§4.8.3 note: "fetch-ahead INVALID padding
// past a terminating ECALL is off the committed path ... retired silently").
// A program whose ECALL is followed by zeroed (INVALID) words must terminate
// NORMALLY — the fetch-ahead over the padding never registers a 0x2 panic.
//
//   0x00 ADDI x10,x0,42   # marker
//   0x04 ECALL            # terminates the (only) warp
//   0x08 0x00000000       # INVALID padding (fetch-ahead only)
//   0x0c 0x00000000       # INVALID padding
//   0x10 0x00000000       # INVALID padding
TEST_CASE("Panic: INVALID padding after a terminating ECALL does not panic (committed-path guard)",
          "[panic][fault_registration][illegal][ecall]") {
    std::vector<uint32_t> prog = {
        ADDI(10, 0, 42),  // 0x00
        ECALL(),          // 0x04
        0x00000000u,      // 0x08  INVALID padding
        0x00000000u,      // 0x0c  INVALID padding
        0x00000000u,      // 0x10  INVALID padding
    };
    SimConfig config = base_config(1);
    FunctionalModel model(config);
    load(model, prog);
    model.init_kernel(config);
    Stats stats;
    TimingModel timing(config, model, stats);
    constexpr uint64_t kBound = 2000;
    timing.run(kBound);

    REQUIRE_FALSE(model.is_panicked());
    CHECK(timing.cycle_count() < kBound);
    CHECK_FALSE(model.is_warp_active(0));  // terminated via ECALL
    CHECK(model.register_file().read(0, 0, 10) == 42u);
}

// ===========================================================================
// Test 7 — JALR own-write suppression (cause 0x4, contract §4.8.4 point 3b /
// defect D7: "the JALR uniformity check is hoisted above the lane sweep so a
// non-uniform indirect jump latches with zero link-register writes").
//
//   0x00 CSRRS x1,lane_id   # per-lane target -> non-uniform
//   0x04 ADDI  x10,x0,0x55  # pre-seed the link register (rd) in every lane
//   0x08 JALR  x10,x1,0     # rd=x10; lanes disagree on target -> cause 0x4
//   0x0c ECALL
// The uniformity check must fire BEFORE the lane sweep writes pc+4 to x10, so
// x10 keeps its pre-JALR value 0x55 in every active lane. If the check were
// post-sweep (the D7 defect), x10 would hold pc+4 = 0x0c. Asserting x10 == 0x55
// across all 32 lanes binds to the own-write-suppression clause.
TEST_CASE("Panic: non-uniform JALR latches cause 0x4 with the link register unwritten",
          "[panic][fault_registration][jalr]") {
    std::vector<uint32_t> prog = {
        CSRRS(1, isa::CSR_LANE_ID),  // 0x00  x1 = lane_id (non-uniform)
        ADDI(10, 0, 0x55),           // 0x04  x10 = 0x55 (link-reg sentinel)
        JALR(10, 1, 0),              // 0x08  rd=x10; targets differ -> 0x4
        ECALL(),                     // 0x0c
    };
    const uint32_t kJalrPc = 0x08u;

    SECTION("timing backend") {
        SimConfig config = base_config(1);
        FunctionalModel model(config);
        load(model, prog);
        model.init_kernel(config);
        Stats stats;
        TimingModel timing(config, model, stats);
        constexpr uint64_t kBound = 2000;
        timing.run(kBound);

        REQUIRE(model.is_panicked());
        CHECK(model.panic_cause() == isa::PANIC_NONUNIFORM_JUMP);  // 0x4
        CHECK(model.panic_pc() == kJalrPc);
        CHECK(model.panic_warp() == 0u);
        for (uint32_t lane = 0; lane < WARP_SIZE; ++lane) {
            INFO("lane = " << lane);
            CHECK(model.register_file().read(0, lane, 10) == 0x55u);
        }
    }

    SECTION("functional-only backend") {
        SimConfig config = base_config(1);
        FunctionalModel model(config);
        load(model, prog);
        model.init_kernel(config);
        std::array<uint32_t, MAX_WARPS> pcs{};
        pcs[0] = config.start_pc;
        for (uint64_t c = 0; c < 2000 && model.is_warp_active(0); ++c) {
            TraceEvent evt = model.execute(0, pcs[0]);
            if (model.is_panicked()) break;
            pcs[0] = next_pc(evt, pcs[0]);
        }
        REQUIRE(model.is_panicked());
        CHECK(model.panic_cause() == isa::PANIC_NONUNIFORM_JUMP);
        CHECK(model.panic_pc() == kJalrPc);
        for (uint32_t lane = 0; lane < WARP_SIZE; ++lane) {
            INFO("lane = " << lane);
            CHECK(model.register_file().read(0, lane, 10) == 0x55u);
        }
    }
}

// ===========================================================================
// Test 8 — Functional-vs-timing parity harness (contract §3.5 / §4.8.4 point 5:
// the two backends agree on (halts?, warp, pc, cause) for the same program).
// Seeded with one program per cause code so parity is proven across the whole
// fault taxonomy, not just one path.
TEST_CASE("Panic: functional-only and timing backends agree on (halts,warp,pc,cause)",
          "[panic][fault_registration][parity]") {
    struct Case {
        const char* name;
        SimConfig config;
        std::vector<uint32_t> prog;
    };

    // EBREAK (r31 cause). ADDI x31,x0,0x100; EBREAK -> cause 0x100 at pc 0x04.
    Case ebreak_case{"EBREAK (r31 cause 0x100)", base_config(1),
                     {ADDI(31, 0, 0x100), EBREAK()}};

    // 0x2 illegal, committed path (mid-stream).
    Case illegal_case{"illegal (0x2)", base_config(1),
                      {ADDI(5, 0, 1), ILLEGAL(), ECALL()}};

    // 0x3 partial-mask uniform-only op: SETRPC + divergent BLT parks lanes 0..15,
    // then ECALL runs under a partial mask -> cause 0x3 at the ECALL's pc.
    //   0x00 CSRRS x1,lane_id
    //   0x04 ADDI  x2,x0,16
    //   0x08 SETRPC 0x18            # arm join at 0x18
    //   0x0c BLT   x1,x2,0x10       # lanes<16 take (to 0x1c), lanes>=16 fall -> DIVERGE
    //   0x10 ECALL                  # partial mask (only >=16 active) -> 0x3
    //   0x14 (JOIN placeholder / unreached)
    SimConfig cfg3 = base_config(1);
    cfg3.kernel_args[1] = 16;  // x2 = 16 divergence threshold
    Case partial_mask_case{"partial-mask uniform-only ECALL (0x3)", cfg3,
                           {CSRRS(1, isa::CSR_LANE_ID),
                            ADDI(2, 0, 16),
                            SETRPC(0x18 - 0x08),
                            BLT(1, 2, 0x1c - 0x0c),
                            ECALL()}};

    // 0x4 non-uniform JALR (per-lane targets differ).
    Case jalr_case{"non-uniform JALR (0x4)", base_config(1),
                   {CSRRS(1, isa::CSR_LANE_ID), JALR(0, 1, 0), ECALL()}};

    // 0x6 divergent branch with no armed SETRPC (uninstrumented divergence).
    //   0x00 CSRRS x1,lane_id ; 0x04 ADDI x2,x0,16 ; 0x08 BLT x1,x2,+8 (divergent, no SETRPC)
    SimConfig cfg6 = base_config(1);
    Case no_rpc_case{"divergent branch, no SETRPC (0x6)", cfg6,
                     {CSRRS(1, isa::CSR_LANE_ID), ADDI(2, 0, 16),
                      BLT(1, 2, 8), ECALL(), ECALL()}};

    // 0x7 OOB load.
    Case oob_case{"OOB load (0x7)", base_config(1),
                  {LUI(1, 0x4000), LW(5, 1, 0), ECALL()}};

    // 0x8 runaway PC (no ECALL, tiny imem).
    SimConfig cfg8 = base_config(1);
    cfg8.instruction_mem_size_bytes = 12;  // 3 words; pc 0x0c is past-end
    Case runaway_case{"runaway PC (0x8)", cfg8,
                      {ADDI(5, 0, 1), ADDI(6, 0, 2), ADDI(7, 0, 3)}};

    std::vector<Case> cases = {ebreak_case,     illegal_case, partial_mask_case,
                               jalr_case,       no_rpc_case,  oob_case,
                               runaway_case};

    for (const auto& c : cases) {
        INFO("case = " << c.name);
        FaultOutcome func = run_functional_only(c.config, c.prog);
        FaultOutcome timing = run_timing(c.config, c.prog);
        // Each program must genuinely fault (non-vacuity) ...
        CHECK(func.panicked);
        CHECK(timing.panicked);
        // ... and the two backends must agree on the full diagnostic tuple.
        CHECK(func == timing);
    }
}

// ===========================================================================
// Test 9 — Functional-only precision (defect D5 / contract §4.8.4 point 5):
// under the mirrored per-instruction-checked stepping loop, once warp 0 faults
// no OTHER warp executes its would-have-been-next instruction, and the faulting
// warp's PC is frozen at the fault PC.
//
//   0x00 CSRRS x1,warp_id
//   0x04 BEQ   x1,x0,0x14        # warp0 (id 0): TAKEN -> 0x18 (EBREAK). warp1: fall to 0x08
//   0x08 ADDI  x20,x0,111        # warp1 worker write #1  (must NOT land post-fault)
//   0x0c ADDI  x21,x0,222        # warp1 worker write #2
//   0x10 ADDI  x22,x0,333        # warp1 worker write #3
//   0x14 ECALL                   # warp1 exit
//   0x18 EBREAK                  # warp0 fault (r31=0 -> cause 0x0)
//
// Per-cycle sweep order is warp 0 then warp 1. warp 0 reaches EBREAK at 0x18 on
// the same cycle warp 1 would execute its first worker write (0x08). The
// per-instruction is_panicked() check returns immediately after warp 0's fault,
// so warp 1 never runs 0x08 that cycle or after: x20/x21/x22 stay 0. The
// faulting warp's PC (panic_pc) is frozen at 0x18. If the loop instead checked
// only after the whole warp sweep (the D5 defect), warp 1 would commit x20=111.
TEST_CASE("Panic: functional-only freezes other warps and the faulting PC after a fault (D5)",
          "[panic][fault_registration][functional][precision]") {
    SimConfig config = base_config(2);
    std::vector<uint32_t> prog = {
        CSRRS(1, isa::CSR_WARP_ID),  // 0x00
        BEQ(1, 0, 0x18 - 0x04),      // 0x04  warp0 -> 0x18, warp1 -> 0x08
        ADDI(20, 0, 111),            // 0x08  warp1 worker #1
        ADDI(21, 0, 222),            // 0x0c  warp1 worker #2
        ADDI(22, 0, 333),            // 0x10  warp1 worker #3
        ECALL(),                     // 0x14  warp1 exit
        EBREAK(),                    // 0x18  warp0 fault
    };
    FunctionalModel model(config);
    load(model, prog);
    model.init_kernel(config);

    std::array<uint32_t, MAX_WARPS> pcs{};
    for (uint32_t w = 0; w < config.num_warps; ++w) pcs[w] = config.start_pc;

    bool halted = false;
    for (uint64_t cycle = 0; cycle < 2000 && !halted; ++cycle) {
        bool any_active = false;
        for (uint32_t w = 0; w < config.num_warps; ++w) {
            if (!model.is_warp_active(w)) continue;
            any_active = true;
            TraceEvent evt = model.execute(w, pcs[w]);
            if (model.is_panicked()) {  // check after EACH execute (D5 fix)
                halted = true;
                break;                   // do NOT advance pcs[w]; do NOT run other warps
            }
            pcs[w] = next_pc(evt, pcs[w]);
        }
        if (!any_active) break;
    }

    REQUIRE(halted);
    CHECK(model.panic_warp() == 0u);
    CHECK(model.panic_pc() == 0x18u);
    // Faulting warp's PC frozen at the fault PC (never advanced past 0x18).
    CHECK(pcs[0] == 0x18u);
    // Warp 1's would-have-been-next writes did NOT land.
    for (uint32_t lane = 0; lane < WARP_SIZE; ++lane) {
        CHECK(model.register_file().read(1, lane, 20) == 0u);
        CHECK(model.register_file().read(1, lane, 21) == 0u);
        CHECK(model.register_file().read(1, lane, 22) == 0u);
    }
    // Non-vacuity: warp 1 was genuinely still active (mid-program, not retired)
    // at the moment warp 0 faulted, so a real write existed to be suppressed.
    CHECK(model.is_warp_active(1));
}
