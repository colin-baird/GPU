// Phase-4b fault-registration tests: MISALIGNED ACCESS, cause 0x9
// (PANIC_MISALIGNED). Written ADVERSARIALLY against the spec text — every
// expected value (cause code, faulting PC, own-write-suppression invariant) is
// derived from a spec section, not pasted from a sim run.
//
// Spec sources (all just re-read against the JUST-UPDATED spec):
//   §2.1     natural-alignment requirement for loads/stores (LW/SW 4B,
//            LH/LHU/SH 2B, LB/LBU/SB always aligned) and 4-byte-aligned taken
//            control-flow targets; per-lane lane-order-OUTER, alignment-before-
//            bounds-INNER priority; JALR masks only bit 0 so target ≡ 2 (mod 4)
//            is reachable and must fault; not-taken branch never faults;
//            scratchpad (SHLD/SHST) carve-out.
//   §4.8.2   panic-signal table: 0x9 registered at the issue stage.
//   §4.8.3   cause table: 0x9 = misaligned data address OR misaligned taken
//            control-flow target; issue-registered, own-writes suppressed.
//   §4.8.4 point 8   the load/store pre-pass checks each active lane's address
//            in lane order — alignment (natural-alignment mask) BEFORE bounds —
//            so a misaligned lane latches 0x9 ahead of an out-of-bounds 0x7;
//            the JAL/JALR target check is hoisted above the lane sweep so the
//            link write is suppressed; a not-taken branch never faults.
//   §5.4     the functional model no longer reads/writes flat memory at an
//            unaligned address (own-write suppression).
//   §5.7     scratchpad word-masked, clamp-tolerant, NO alignment fault.
//
// SELF-CHECK on oracle-carrying. None of these are value-eventually-appears
// tests. The data-fault tests bind to a NEGATIVE-SPACE invariant: memory or a
// register that MUST remain at its pre-fault value because the faulting
// instruction's own writes are suppressed. If the alignment pre-pass were
// removed (0-cost stub), the misaligned access would proceed: the low lanes'
// bytes would land / rd would take the loaded value / the link register would
// take pc+4 / the branch redirect would fire — and the assertion fails. The
// priority tests bind to WHICH cause is latched when two lanes contend, which
// the flat oracle cannot fake (it never latches a cause at all on its own). The
// negatives (halfword/byte aligned, not-taken branch, scratchpad) bind to "no
// panic AND the run reaches its ECALL", which a broken over-eager fault check
// would violate.

#include "catch.hpp"
#include "gpu_sim/config.h"
#include "gpu_sim/functional/functional_model.h"
#include "gpu_sim/timing/timing_model.h"
#include "gpu_sim/stats.h"
#include "gpu_sim/isa.h"
#include "rv32_encode.h"

#include <array>
#include <vector>

using namespace gpu_sim;

namespace {

// ---- file-local encoders (shared ones come from rv32_encode.h) -------------
// The shared header intentionally omits sub-word memory ops, the shift/logical
// immediates, LUI, and the shared-memory mnemonics (see its scope note). They
// are thin wrappers over the shared positional encoders (i_type / s_type /
// u_type), added here as file-local helpers per the phase-4b task brief.

// LUI: pre-shifted 20-bit-field variant (matches the phase-2 test's local form;
// LUI(rd,0x4000) => 0x4000 << 12 == 0x4000000).
uint32_t u_type(uint32_t imm20, uint32_t rd, uint32_t op) {
    return (imm20 << 12) | (rd << 7) | op;
}
uint32_t LUI(uint32_t rd, uint32_t imm20) { return u_type(imm20, rd, isa::OP_LUI); }

// Sub-word loads/stores (I-type / S-type), mirroring LW/SW in the shared header.
uint32_t LH(uint32_t rd, uint32_t rs1, int32_t imm) {
    return i_type(imm, rs1, isa::FUNCT3_LH, rd, isa::OP_LOAD);
}
uint32_t LHU(uint32_t rd, uint32_t rs1, int32_t imm) {
    return i_type(imm, rs1, isa::FUNCT3_LHU, rd, isa::OP_LOAD);
}
uint32_t LB(uint32_t rd, uint32_t rs1, int32_t imm) {
    return i_type(imm, rs1, isa::FUNCT3_LB, rd, isa::OP_LOAD);
}
uint32_t LBU(uint32_t rd, uint32_t rs1, int32_t imm) {
    return i_type(imm, rs1, isa::FUNCT3_LBU, rd, isa::OP_LOAD);
}
uint32_t SH(uint32_t rs2, uint32_t rs1, int32_t imm) {
    return s_type(imm, rs2, rs1, isa::FUNCT3_SH, isa::OP_STORE);
}
uint32_t SB(uint32_t rs2, uint32_t rs1, int32_t imm) {
    return s_type(imm, rs2, rs1, isa::FUNCT3_SB, isa::OP_STORE);
}

// Shift/logical immediates used to build per-lane divergent addresses.
uint32_t SLLI(uint32_t rd, uint32_t rs1, uint32_t shamt) {
    return i_type(shamt, rs1, isa::FUNCT3_SLL, rd, isa::OP_ALU_I);
}
uint32_t SRLI(uint32_t rd, uint32_t rs1, uint32_t shamt) {
    return i_type(shamt, rs1, isa::FUNCT3_SRL_SRA, rd, isa::OP_ALU_I);
}
uint32_t ANDI(uint32_t rd, uint32_t rs1, int32_t imm) {
    return i_type(imm, rs1, isa::FUNCT3_AND, rd, isa::OP_ALU_I);
}
uint32_t SLTIU(uint32_t rd, uint32_t rs1, int32_t imm) {
    return i_type(imm, rs1, isa::FUNCT3_SLTU, rd, isa::OP_ALU_I);
}

// Shared-memory access (spec §2.4/§5.7); SHLD is I-type, SHST is S-type, both
// funct3 = FUNCT3_SHW. Verbatim in form from test_shared_memory_integration.cpp.
uint32_t SHLD(uint32_t rd, uint32_t rs1, int32_t imm) {
    return i_type(imm, rs1, isa::FUNCT3_SHW, rd, isa::OP_SHLD);
}
uint32_t SHST(uint32_t rs2, uint32_t rs1, int32_t imm) {
    return s_type(imm, rs2, rs1, isa::FUNCT3_SHW, isa::OP_SHST);
}

// Load a word-indexed program (word k -> byte pc 4*k).
void load(FunctionalModel& m, const std::vector<uint32_t>& words) {
    for (uint32_t i = 0; i < words.size(); ++i) m.instruction_memory().write(i, words[i]);
}

// ---- fault outcome + backend runners (parity harness, contract §3.5/§4.8.4
// point 5) — same helper pattern as test_panic_fault_registration_phase2.cpp.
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

// Divergence-aware PC advance (structure from run_functional_only).
uint32_t next_pc(const TraceEvent& evt, uint32_t pc) {
    if (evt.div_outcome == DivergenceOutcome::JOIN_SWITCH) return evt.div_next_pc;
    if (evt.is_branch && evt.branch_taken) return evt.branch_target;
    return pc + 4;
}

// Mirror of the post-Phase-2 run_functional_only stepping loop: per-cycle sweep
// over active warps, execute one instruction each, check is_panicked() AFTER
// EACH execute(). Returns (halts?, warp, pc, cause).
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
// Test 1 — each access width faults exactly when it violates ITS natural
// alignment, and byte/word-vs-halfword boundaries are honored (spec §2.1:
// "a 4-byte LW/SW to a 4-byte-aligned address, a 2-byte LH/LHU/SH to a
// 2-byte-aligned address, and any 1-byte LB/LBU/SB access (always aligned)").
//
// Positives use an effective address whose low bits violate the width's mask
// (mask = size-1, §4.8.4 point 8). Negatives prove the mask is per-width, not a
// blanket 4-byte rule: a halfword at addr ≡ 2 (mod 4) is 2-byte-aligned (no
// fault) and byte ops never fault at odd addresses. Faulting PC is derived from
// the word index of the memory op. Both backends checked via the parity harness.
//
// Oracle self-check: a 0-cycle stub of the alignment pre-pass would let each
// positive access proceed with no panic — the positive CHECKs (panicked, cause
// 0x9) would fail. Removing the per-width mask (checking only addr&3) would make
// the LH/SH addr≡2 negatives spuriously fault — the negative CHECKs would fail.
TEST_CASE("Panic: each width faults only on its own natural-alignment violation (cause 0x9)",
          "[panic][fault_registration][misaligned][align]") {
    SimConfig cfg = base_config(1);

    // ---- positives: width-specific misalignment -> 0x9 --------------------
    // LW at addr ≡ 2 (mod 4): 4-byte access, 2 is not 4-aligned.
    //   0x00 ADDI x1,x0,0   ; 0x04 LW x5,2(x1)  -> addr 2, 2&3=2 misaligned
    {
        std::vector<uint32_t> prog = {ADDI(1, 0, 0), LW(5, 1, 2), ECALL()};
        INFO("LW addr%4==2");
        FaultOutcome f = run_functional_only(cfg, prog);
        FaultOutcome t = run_timing(cfg, prog);
        CHECK(f.panicked);
        CHECK(t.panicked);
        CHECK(f.cause == isa::PANIC_MISALIGNED);  // 0x9
        CHECK(f.pc == 0x04u);
        CHECK(f == t);
    }
    // LH at addr odd (1 is not 2-aligned).
    //   0x00 ADDI x1,x0,0 ; 0x04 LH x5,3(x1) -> addr 3, 3&1=1 misaligned
    {
        std::vector<uint32_t> prog = {ADDI(1, 0, 0), LH(5, 1, 3), ECALL()};
        INFO("LH addr%2==1");
        FaultOutcome f = run_functional_only(cfg, prog);
        FaultOutcome t = run_timing(cfg, prog);
        CHECK(f.panicked);
        CHECK(t.panicked);
        CHECK(f.cause == isa::PANIC_MISALIGNED);
        CHECK(f.pc == 0x04u);
        CHECK(f == t);
    }
    // SW at addr ≡ 1 (mod 4).
    //   0x00 ADDI x1,x0,0 ; 0x04 ADDI x5,x0,0xAB ; 0x08 SW x5,1(x1) -> addr 1
    {
        std::vector<uint32_t> prog = {ADDI(1, 0, 0), ADDI(5, 0, 0xAB),
                                      SW(5, 1, 1), ECALL()};
        INFO("SW addr%4==1");
        FaultOutcome f = run_functional_only(cfg, prog);
        FaultOutcome t = run_timing(cfg, prog);
        CHECK(f.panicked);
        CHECK(t.panicked);
        CHECK(f.cause == isa::PANIC_MISALIGNED);
        CHECK(f.pc == 0x08u);
        CHECK(f == t);
    }
    // SH at addr odd.
    //   0x00 ADDI x1,x0,0 ; 0x04 ADDI x5,x0,0xAB ; 0x08 SH x5,1(x1) -> addr 1
    {
        std::vector<uint32_t> prog = {ADDI(1, 0, 0), ADDI(5, 0, 0xAB),
                                      SH(5, 1, 1), ECALL()};
        INFO("SH addr%2==1");
        FaultOutcome f = run_functional_only(cfg, prog);
        FaultOutcome t = run_timing(cfg, prog);
        CHECK(f.panicked);
        CHECK(t.panicked);
        CHECK(f.cause == isa::PANIC_MISALIGNED);
        CHECK(f.pc == 0x08u);
        CHECK(f == t);
    }

    // ---- negatives: NO fault, run reaches ECALL ---------------------------
    // LH / SH at addr ≡ 2 (mod 4): halfword-aligned (2&1==0), word-misaligned.
    // Per §2.1 the halfword requirement is 2-byte natural alignment, so these
    // must NOT fault. A run that reaches ECALL leaves warp 0 inactive.
    {
        // LH at addr 2.
        std::vector<uint32_t> prog = {ADDI(1, 0, 0), LH(5, 1, 2), ECALL()};
        INFO("LH addr%4==2 (halfword-aligned) -> no fault");
        FunctionalModel model(cfg);
        load(model, prog);
        model.init_kernel(cfg);
        Stats stats;
        TimingModel timing(cfg, model, stats);
        constexpr uint64_t kBound = 2000;
        timing.run(kBound);
        CHECK_FALSE(model.is_panicked());
        CHECK(timing.cycle_count() < kBound);
        CHECK_FALSE(model.is_warp_active(0));  // terminated via ECALL
        // Functional backend agrees (no panic).
        CHECK_FALSE(run_functional_only(cfg, prog).panicked);
    }
    {
        // SH at addr 2.
        std::vector<uint32_t> prog = {ADDI(5, 0, 0xAB), SH(5, 0, 2), ECALL()};
        INFO("SH addr%4==2 (halfword-aligned) -> no fault");
        FunctionalModel model(cfg);
        load(model, prog);
        model.init_kernel(cfg);
        Stats stats;
        TimingModel timing(cfg, model, stats);
        constexpr uint64_t kBound = 2000;
        timing.run(kBound);
        CHECK_FALSE(model.is_panicked());
        CHECK(timing.cycle_count() < kBound);
        CHECK_FALSE(model.is_warp_active(0));
        CHECK_FALSE(run_functional_only(cfg, prog).panicked);
    }
    // LB / LBU / SB at odd addresses: 1-byte access is always aligned.
    {
        std::vector<uint32_t> prog = {ADDI(5, 0, 0xAB), LB(6, 0, 1),
                                      LBU(7, 0, 3), SB(5, 0, 1), ECALL()};
        INFO("LB/LBU/SB at odd addresses -> no fault");
        FunctionalModel model(cfg);
        load(model, prog);
        model.init_kernel(cfg);
        Stats stats;
        TimingModel timing(cfg, model, stats);
        constexpr uint64_t kBound = 2000;
        timing.run(kBound);
        CHECK_FALSE(model.is_panicked());
        CHECK(timing.cycle_count() < kBound);
        CHECK_FALSE(model.is_warp_active(0));
        CHECK_FALSE(run_functional_only(cfg, prog).panicked);
    }
}

// ===========================================================================
// Test 2 — own-write suppression for a misaligned data access (§4.8.4 point 8 /
// §5.4: "no lane commits a read or store"). Both backends.
//
// (a) SW: lanes 0..15 compute an in-bounds, 4-byte-aligned address (base +
// lane*4, base = 0x400); lanes 16..31 add 2, so their address is ≡ 2 (mod 4).
// Lane 16 is the first violating lane in lane order -> cause 0x9. Because the
// pre-pass checks all lanes BEFORE any lane commits, the lower aligned lanes'
// stores of 0xAB must NOT land: memory at base + lane*4 stays 0 for 0..15.
//
// (b) LW: a uniform misaligned load must suppress the rd write; rd keeps its
// pre-load sentinel in EVERY lane.
//
// Oracle self-check: with a 0-cost stub the low lanes' SW would commit 0xAB and
// the LW would overwrite rd with 0 — both negative-space CHECKs fail. The flat
// functional memory has no address pre-pass of its own, so this is not
// oracle-carried.
TEST_CASE("Panic: misaligned data access suppresses ALL lanes' own writes (cause 0x9)",
          "[panic][fault_registration][misaligned][suppression]") {
    const uint32_t base = 0x400u;  // aligned, well inside the 64 MiB flat memory

    SECTION("SW: aligned low lanes below the misaligned lane are not written") {
        // 0x00 ADDI  x1,x0,0x400      base
        // 0x04 CSRRS x5,lane_id       lane
        // 0x08 SLLI  x6,x5,2          lane*4
        // 0x0c ANDI  x8,x5,16         16 iff lane>=16 else 0
        // 0x10 SRLI  x8,x8,3          2  iff lane>=16 else 0  (misalign addend)
        // 0x14 ADD   x6,x6,x8         per-lane byte offset
        // 0x18 ADD   x9,x1,x6         per-lane addr
        // 0x1c ADDI  x7,x0,0xAB       nonzero store data
        // 0x20 SW    x7,0(x9)         lane 16 first misaligned -> 0x9
        // 0x24 ECALL
        std::vector<uint32_t> prog = {
            ADDI(1, 0, 0x400),           // 0x00
            CSRRS(5, isa::CSR_LANE_ID),  // 0x04
            SLLI(6, 5, 2),               // 0x08
            ANDI(8, 5, 16),              // 0x0c
            SRLI(8, 8, 3),               // 0x10
            ADD(6, 6, 8),                // 0x14
            ADD(9, 1, 6),                // 0x18
            ADDI(7, 0, 0xAB),            // 0x1c
            SW(7, 9, 0),                 // 0x20
            ECALL(),                     // 0x24
        };
        const uint32_t kStorePc = 0x20u;

        auto check_mem_clean = [&](FunctionalModel& model) {
            for (uint32_t lane = 0; lane <= 15; ++lane) {
                INFO("aligned low lane = " << lane);
                CHECK(model.memory().read32(base + lane * 4u) == 0u);
            }
        };

        SECTION("timing backend") {
            SimConfig cfg = base_config(1);
            FunctionalModel model(cfg);
            load(model, prog);
            model.init_kernel(cfg);
            Stats stats;
            TimingModel timing(cfg, model, stats);
            constexpr uint64_t kBound = 2000;
            timing.run(kBound);
            REQUIRE(model.is_panicked());
            CHECK(model.panic_cause() == isa::PANIC_MISALIGNED);
            CHECK(model.panic_pc() == kStorePc);
            CHECK(model.panic_warp() == 0u);
            CHECK(timing.cycle_count() < kBound);
            check_mem_clean(model);
        }
        SECTION("functional-only backend") {
            SimConfig cfg = base_config(1);
            FunctionalModel model(cfg);
            load(model, prog);
            model.init_kernel(cfg);
            std::array<uint32_t, MAX_WARPS> pcs{};
            pcs[0] = cfg.start_pc;
            for (uint64_t c = 0; c < 2000 && model.is_warp_active(0); ++c) {
                TraceEvent evt = model.execute(0, pcs[0]);
                if (model.is_panicked()) break;
                pcs[0] = next_pc(evt, pcs[0]);
            }
            REQUIRE(model.is_panicked());
            CHECK(model.panic_cause() == isa::PANIC_MISALIGNED);
            CHECK(model.panic_pc() == kStorePc);
            check_mem_clean(model);
        }
    }

    SECTION("LW: rd keeps its pre-load sentinel in all lanes") {
        // 0x00 ADDI x5,x0,0x5A   sentinel in rd
        // 0x04 ADDI x1,x0,0      base 0
        // 0x08 LW   x5,2(x1)     addr 2 misaligned -> 0x9; rd=x5 must stay 0x5A
        // 0x0c ECALL
        std::vector<uint32_t> prog = {ADDI(5, 0, 0x5A), ADDI(1, 0, 0),
                                      LW(5, 1, 2), ECALL()};
        const uint32_t kLoadPc = 0x08u;

        SECTION("timing backend") {
            SimConfig cfg = base_config(1);
            FunctionalModel model(cfg);
            load(model, prog);
            model.init_kernel(cfg);
            Stats stats;
            TimingModel timing(cfg, model, stats);
            constexpr uint64_t kBound = 2000;
            timing.run(kBound);
            REQUIRE(model.is_panicked());
            CHECK(model.panic_cause() == isa::PANIC_MISALIGNED);
            CHECK(model.panic_pc() == kLoadPc);
            for (uint32_t lane = 0; lane < WARP_SIZE; ++lane) {
                INFO("lane = " << lane);
                CHECK(model.register_file().read(0, lane, 5) == 0x5Au);
            }
        }
        SECTION("functional-only backend") {
            SimConfig cfg = base_config(1);
            FunctionalModel model(cfg);
            load(model, prog);
            model.init_kernel(cfg);
            std::array<uint32_t, MAX_WARPS> pcs{};
            pcs[0] = cfg.start_pc;
            for (uint64_t c = 0; c < 2000 && model.is_warp_active(0); ++c) {
                TraceEvent evt = model.execute(0, pcs[0]);
                if (model.is_panicked()) break;
                pcs[0] = next_pc(evt, pcs[0]);
            }
            REQUIRE(model.is_panicked());
            CHECK(model.panic_cause() == isa::PANIC_MISALIGNED);
            CHECK(model.panic_pc() == kLoadPc);
            for (uint32_t lane = 0; lane < WARP_SIZE; ++lane) {
                INFO("lane = " << lane);
                CHECK(model.register_file().read(0, lane, 5) == 0x5Au);
            }
        }
    }
}

// ===========================================================================
// Test 3 — priority matrix (spec §2.1 "evaluated per active lane in lane order,
// checking alignment before bounds"; §4.8.4 point 8). Lane order is the OUTER
// loop; alignment-vs-bounds is the INNER tie-break within a single lane.
//
// The per-lane address is base + lane*4, plus a per-lane addend selected by an
// equality predicate (SLTIU of (lane - k) < 1, i.e. lane == k): a misalign
// addend (+2) or an OOB addend (+0x4000000, pushing past the 64 MiB memory).
//
// (a) lane 3 misaligned, lane 9 OOB   -> 0x9  (earlier lane 3 wins).
// (b) lane 3 OOB,        lane 9 misaligned -> 0x7  (earlier lane 3 wins EVEN
//     THOUGH its own violation is bounds — this is the load-bearing case:
//     lane-order-outer must beat the alignment-before-bounds inner rank, so the
//     later lane's higher-priority misalignment does NOT get to latch 0x9).
// (c) one uniform lane BOTH misaligned AND OOB -> 0x9 (alignment checked before
//     bounds within the lane).
//
// Oracle self-check: the flat model never latches a cause on its own, so every
// assertion here binds to which specific cause the pre-pass selects. Swapping
// the inner order (bounds before alignment) flips (c) to 0x7; dropping the
// lane-order outer loop / short-circuit flips (b) to 0x9.
TEST_CASE("Panic: lane-order-outer, alignment-before-bounds-inner priority (0x9 vs 0x7)",
          "[panic][fault_registration][misaligned][priority]") {
    SimConfig cfg = base_config(1);
    const uint32_t kLoadPc = 0x30u;  // the LW in (a)/(b) below

    // (a) lane 3 misaligned + lane 9 OOB -> earlier lane 3 -> 0x9.
    {
        // 0x00 ADDI  x1,x0,0x400        base
        // 0x04 CSRRS x5,lane_id
        // 0x08 SLLI  x6,x5,2            lane*4
        // 0x0c ADDI  x7,x5,-3
        // 0x10 SLTIU x7,x7,1            (lane==3)
        // 0x14 SLLI  x7,x7,1            *2  -> misalign addend for lane 3
        // 0x18 ADDI  x8,x5,-9
        // 0x1c SLTIU x8,x8,1            (lane==9)
        // 0x20 SLLI  x8,x8,26           *0x4000000 -> OOB addend for lane 9
        // 0x24 ADD   x6,x6,x7
        // 0x28 ADD   x6,x6,x8
        // 0x2c ADD   x9,x1,x6           addr
        // 0x30 LW    x5,0(x9)
        // 0x34 ECALL
        std::vector<uint32_t> prog = {
            ADDI(1, 0, 0x400), CSRRS(5, isa::CSR_LANE_ID), SLLI(6, 5, 2),
            ADDI(7, 5, -3),    SLTIU(7, 7, 1),             SLLI(7, 7, 1),
            ADDI(8, 5, -9),    SLTIU(8, 8, 1),             SLLI(8, 8, 26),
            ADD(6, 6, 7),      ADD(6, 6, 8),               ADD(9, 1, 6),
            LW(5, 9, 0),       ECALL(),
        };
        INFO("(a) lane3 misaligned + lane9 OOB");
        FaultOutcome f = run_functional_only(cfg, prog);
        FaultOutcome t = run_timing(cfg, prog);
        CHECK(f.panicked);
        CHECK(t.panicked);
        CHECK(f.cause == isa::PANIC_MISALIGNED);  // 0x9, earlier lane wins
        CHECK(f.pc == kLoadPc);
        CHECK(f == t);
    }

    // (b) lane 3 OOB + lane 9 misaligned -> earlier lane 3 -> 0x7. (addends
    // swapped: lane 3 gets the *0x4000000 OOB addend, lane 9 gets the *2.)
    {
        std::vector<uint32_t> prog = {
            ADDI(1, 0, 0x400), CSRRS(5, isa::CSR_LANE_ID), SLLI(6, 5, 2),
            ADDI(7, 5, -3),    SLTIU(7, 7, 1),             SLLI(7, 7, 26),
            ADDI(8, 5, -9),    SLTIU(8, 8, 1),             SLLI(8, 8, 1),
            ADD(6, 6, 7),      ADD(6, 6, 8),               ADD(9, 1, 6),
            LW(5, 9, 0),       ECALL(),
        };
        INFO("(b) lane3 OOB + lane9 misaligned -> earlier lane wins with 0x7");
        FaultOutcome f = run_functional_only(cfg, prog);
        FaultOutcome t = run_timing(cfg, prog);
        CHECK(f.panicked);
        CHECK(t.panicked);
        CHECK(f.cause == isa::PANIC_MEM_OOB);  // 0x7, earlier lane beats later's 0x9
        CHECK(f.pc == kLoadPc);
        CHECK(f == t);
    }

    // (c) single uniform lane BOTH misaligned AND OOB -> 0x9 (alignment first).
    // addr = 0x4000000 + 2 = 0x4000002: >= 64 MiB size (OOB) and ≡ 2 (mod 4).
    {
        // 0x00 LUI  x1,0x4000     x1 = 0x4000000
        // 0x04 ADDI x1,x1,2       x1 = 0x4000002
        // 0x08 LW   x5,0(x1)      both OOB and misaligned -> 0x9
        // 0x0c ECALL
        std::vector<uint32_t> prog = {LUI(1, 0x4000), ADDI(1, 1, 2),
                                      LW(5, 1, 0), ECALL()};
        INFO("(c) one lane both misaligned and OOB -> alignment checked first");
        FaultOutcome f = run_functional_only(cfg, prog);
        FaultOutcome t = run_timing(cfg, prog);
        CHECK(f.panicked);
        CHECK(t.panicked);
        CHECK(f.cause == isa::PANIC_MISALIGNED);  // 0x9, not 0x7
        CHECK(f.pc == 0x08u);
        CHECK(f == t);
    }
}

// ===========================================================================
// Test 4 — misaligned control-flow targets (spec §2.1: every taken JAL/JALR/
// BRANCH target must be 4-byte aligned; JALR masks only bit 0; a not-taken
// branch never faults; §4.8.4 point 8: JAL/JALR check hoisted above the lane
// sweep so the link write is suppressed).
TEST_CASE("Panic: misaligned control-flow targets fault 0x9 with the redirect/link suppressed",
          "[panic][fault_registration][misaligned][controlflow]") {
    // (a) JALR to a bit-1-set target. JALR clears ONLY bit 0, so base+2 with an
    // even base survives masking as a ≡ 2 (mod 4) target. Uniform (all lanes
    // agree), so uniformity passes and the target's low bits fault 0x9. The link
    // register (rd) keeps its pre-seeded sentinel in every lane (own-write
    // suppression). Oracle self-check: with the check stubbed, the JALR would
    // redirect and write pc+4 to x10 — the sentinel CHECK fails.
    SECTION("JALR target ≡ 2 (mod 4): fault + link suppressed") {
        // 0x00 ADDI x1,x0,0x0A     target after &~1 = 0x0A, 0x0A&3 = 2
        // 0x04 ADDI x10,x0,0x55    link-register sentinel
        // 0x08 JALR x10,x1,0       -> 0x9 at pc 0x08, x10 stays 0x55
        // 0x0c ECALL
        std::vector<uint32_t> prog = {ADDI(1, 0, 0x0A), ADDI(10, 0, 0x55),
                                      JALR(10, 1, 0), ECALL()};
        const uint32_t kJalrPc = 0x08u;
        SimConfig cfg = base_config(1);
        FunctionalModel model(cfg);
        load(model, prog);
        model.init_kernel(cfg);
        Stats stats;
        TimingModel timing(cfg, model, stats);
        constexpr uint64_t kBound = 2000;
        timing.run(kBound);
        REQUIRE(model.is_panicked());
        CHECK(model.panic_cause() == isa::PANIC_MISALIGNED);
        CHECK(model.panic_pc() == kJalrPc);
        CHECK(model.panic_warp() == 0u);
        for (uint32_t lane = 0; lane < WARP_SIZE; ++lane) {
            INFO("lane = " << lane);
            CHECK(model.register_file().read(0, lane, 10) == 0x55u);
        }
        // Parity: functional backend agrees on the tuple.
        FaultOutcome f = run_functional_only(cfg, prog);
        CHECK(f.panicked);
        CHECK(f.cause == isa::PANIC_MISALIGNED);
        CHECK(f.pc == kJalrPc);
    }

    // (b) JAL with an offset landing ≡ 2 (mod 4). The J-immediate is a multiple
    // of 2, so pc(4-aligned) + 6 = a ≡ 2 (mod 4) target. Link (rd) suppressed.
    SECTION("JAL target ≡ 2 (mod 4): fault + link suppressed") {
        // 0x00 ADDI x10,x0,0x55    link sentinel
        // 0x04 JAL  x10,+6         target 0x04+6 = 0x0A, &3 = 2 -> 0x9
        // 0x08 ECALL
        std::vector<uint32_t> prog = {ADDI(10, 0, 0x55), JAL(10, 6), ECALL()};
        const uint32_t kJalPc = 0x04u;
        SimConfig cfg = base_config(1);
        FunctionalModel model(cfg);
        load(model, prog);
        model.init_kernel(cfg);
        Stats stats;
        TimingModel timing(cfg, model, stats);
        constexpr uint64_t kBound = 2000;
        timing.run(kBound);
        REQUIRE(model.is_panicked());
        CHECK(model.panic_cause() == isa::PANIC_MISALIGNED);
        CHECK(model.panic_pc() == kJalPc);
        for (uint32_t lane = 0; lane < WARP_SIZE; ++lane) {
            INFO("lane = " << lane);
            CHECK(model.register_file().read(0, lane, 10) == 0x55u);
        }
        FaultOutcome f = run_functional_only(cfg, prog);
        CHECK(f.panicked);
        CHECK(f.cause == isa::PANIC_MISALIGNED);
        CHECK(f.pc == kJalPc);
    }

    // (c) TAKEN conditional branch to a ≡ 2 (mod 4) target -> 0x9, no redirect.
    // The branch is taken (x1==x2), so the misaligned target faults; the
    // fall-through must NEVER execute either (run halted, not redirected). Bind
    // to: panicked at the branch PC, and the fall-through's write did not land.
    // Oracle self-check: a not-taken oracle would fall through and run x20=111;
    // a broken redirect would jump to 0x0E. Both are excluded by "halted + x20==0".
    SECTION("taken branch to ≡ 2 (mod 4): fault, no redirect, fall-through unrun") {
        // 0x00 ADDI x1,x0,5
        // 0x04 ADDI x2,x0,5
        // 0x08 BEQ  x1,x2,+6      taken; target 0x08+6 = 0x0E, &3 = 2 -> 0x9
        // 0x0c ADDI x20,x0,111    fall-through: must NOT execute
        // 0x10 ECALL
        std::vector<uint32_t> prog = {ADDI(1, 0, 5), ADDI(2, 0, 5), BEQ(1, 2, 6),
                                      ADDI(20, 0, 111), ECALL()};
        const uint32_t kBranchPc = 0x08u;
        SimConfig cfg = base_config(1);
        FunctionalModel model(cfg);
        load(model, prog);
        model.init_kernel(cfg);
        Stats stats;
        TimingModel timing(cfg, model, stats);
        constexpr uint64_t kBound = 2000;
        timing.run(kBound);
        REQUIRE(model.is_panicked());
        CHECK(model.panic_cause() == isa::PANIC_MISALIGNED);
        CHECK(model.panic_pc() == kBranchPc);
        // Fall-through never executed (run halted at the branch, no redirect).
        for (uint32_t lane = 0; lane < WARP_SIZE; ++lane) {
            CHECK(model.register_file().read(0, lane, 20) == 0u);
        }
        FaultOutcome f = run_functional_only(cfg, prog);
        CHECK(f.panicked);
        CHECK(f.cause == isa::PANIC_MISALIGNED);
        CHECK(f.pc == kBranchPc);
    }

    // (d) NOT-taken branch whose ENCODED target is misaligned -> NO fault, run
    // completes (standard RISC-V: the target is never used). Bind to: no panic,
    // the fall-through work runs (x20==111), warp terminates via ECALL.
    SECTION("not-taken branch with misaligned encoded target: no fault") {
        // 0x00 ADDI x1,x0,5
        // 0x04 ADDI x2,x0,7
        // 0x08 BEQ  x1,x2,+6      NOT taken (5!=7); encoded target 0x0E unused
        // 0x0c ADDI x20,x0,111    fall-through executes
        // 0x10 ECALL
        std::vector<uint32_t> prog = {ADDI(1, 0, 5), ADDI(2, 0, 7), BEQ(1, 2, 6),
                                      ADDI(20, 0, 111), ECALL()};
        SimConfig cfg = base_config(1);
        FunctionalModel model(cfg);
        load(model, prog);
        model.init_kernel(cfg);
        Stats stats;
        TimingModel timing(cfg, model, stats);
        constexpr uint64_t kBound = 2000;
        timing.run(kBound);
        CHECK_FALSE(model.is_panicked());
        CHECK(timing.cycle_count() < kBound);
        CHECK_FALSE(model.is_warp_active(0));  // terminated via ECALL
        CHECK(model.register_file().read(0, 0, 20) == 111u);
        CHECK_FALSE(run_functional_only(cfg, prog).panicked);
    }
}

// ===========================================================================
// Test 5 — JALR uniformity (0x4) is proven BEFORE alignment (0x9) (spec §2.1:
// "Uniformity is checked first — a non-uniform jump has no single target to
// align-check"; §4.8.4 point 8). A JALR whose per-lane targets BOTH differ AND
// are each misaligned must latch cause 0x4, not 0x9.
//
//   0x00 CSRRS x1,lane_id
//   0x04 SLLI  x1,x1,2        lane*4
//   0x08 ADDI  x1,x1,2        lane*4 + 2 : per-lane targets differ, all ≡2 (mod4)
//   0x0c ADDI  x10,x0,0x55    link sentinel
//   0x10 JALR  x10,x1,0       non-uniform -> 0x4 (uniformity first)
//   0x14 ECALL
//
// Oracle self-check: the choice of latched cause is entirely the pre-pass's;
// reordering the two checks (alignment first) would flip this to 0x9. The
// assertion cause==0x4 is the discriminator.
TEST_CASE("Panic: non-uniform + misaligned JALR latches 0x4 (uniformity before alignment)",
          "[panic][fault_registration][misaligned][jalr][priority]") {
    std::vector<uint32_t> prog = {
        CSRRS(1, isa::CSR_LANE_ID),  // 0x00
        SLLI(1, 1, 2),               // 0x04  lane*4
        ADDI(1, 1, 2),               // 0x08  lane*4 + 2 (differ + misaligned)
        ADDI(10, 0, 0x55),           // 0x0c  link sentinel
        JALR(10, 1, 0),              // 0x10
        ECALL(),                     // 0x14
    };
    const uint32_t kJalrPc = 0x10u;
    SimConfig cfg = base_config(1);

    FaultOutcome f = run_functional_only(cfg, prog);
    FaultOutcome t = run_timing(cfg, prog);
    CHECK(f.panicked);
    CHECK(t.panicked);
    CHECK(f.cause == isa::PANIC_NONUNIFORM_JUMP);  // 0x4, NOT 0x9
    CHECK(f.pc == kJalrPc);
    CHECK(f == t);
    // Link register still suppressed (0x4 is also an own-write-suppressed latch).
    FunctionalModel model(cfg);
    load(model, prog);
    model.init_kernel(cfg);
    Stats stats;
    TimingModel timing(cfg, model, stats);
    timing.run(2000);
    for (uint32_t lane = 0; lane < WARP_SIZE; ++lane) {
        INFO("lane = " << lane);
        CHECK(model.register_file().read(0, lane, 10) == 0x55u);
    }
}

// ===========================================================================
// Test 6 — functional-vs-timing parity across the 0x9 taxonomy (contract §3.5 /
// §4.8.4 point 5: both backends agree on (halts?, warp, pc, cause)). Seeded with
// a data-address 0x9 and a control-flow 0x9 so parity is proven for both 0x9
// latch sites, not just one.
TEST_CASE("Panic: functional-only and timing backends agree on the 0x9 tuple",
          "[panic][fault_registration][misaligned][parity]") {
    struct Case {
        const char* name;
        SimConfig config;
        std::vector<uint32_t> prog;
    };

    // Data misalignment: uniform misaligned LW at pc 0x04.
    Case data_case{"misaligned LW (data 0x9)", base_config(1),
                   {ADDI(1, 0, 0), LW(5, 1, 2), ECALL()}};
    // Control-flow misalignment: JAL to a ≡ 2 (mod 4) target at pc 0x04.
    Case jal_case{"misaligned JAL target (control-flow 0x9)", base_config(1),
                  {ADDI(10, 0, 0x55), JAL(10, 6), ECALL()}};
    // Taken-branch misalignment: BEQ (taken) to a ≡ 2 (mod 4) target at pc 0x08.
    Case branch_case{"misaligned taken-branch target (control-flow 0x9)",
                     base_config(1),
                     {ADDI(1, 0, 5), ADDI(2, 0, 5), BEQ(1, 2, 6),
                      ADDI(20, 0, 111), ECALL()}};

    std::vector<Case> cases = {data_case, jal_case, branch_case};
    for (const auto& c : cases) {
        INFO("case = " << c.name);
        FaultOutcome func = run_functional_only(c.config, c.prog);
        FaultOutcome timing = run_timing(c.config, c.prog);
        CHECK(func.panicked);
        CHECK(timing.panicked);
        CHECK(func.cause == isa::PANIC_MISALIGNED);
        CHECK(func == timing);
    }
}

// ===========================================================================
// Test 7 — scratchpad carve-out (spec §5.7: SHLD/SHST are word-masked and
// clamp-tolerant with NO alignment fault; §2.1 "The per-SM scratchpad ... is
// carved out"). A misaligned SHST/SHLD must NOT fault; the low two address bits
// are masked, so the access maps to its containing word and the run completes.
//
// Oracle self-check: an over-eager alignment check that did not exclude
// SHLD/SHST would panic here (CHECK_FALSE(is_panicked) fails); the value CHECK
// corroborates the masked word actually round-trips (store at 2 -> word 0, load
// at 2 -> word 0), proving the access executed rather than being suppressed.
TEST_CASE("Panic: scratchpad SHLD/SHST at a misaligned address does NOT fault (carve-out)",
          "[panic][fault_registration][misaligned][scratchpad]") {
    // 0x00 ADDI x1,x0,0       base scratchpad byte address
    // 0x04 ADDI x5,x0,0x77    store data
    // 0x08 SHST x5,x1,2       shared store to byte addr 2 -> masked to word 0
    // 0x0c SHLD x6,x1,2       shared load from byte addr 2 -> masked to word 0
    // 0x10 ECALL
    std::vector<uint32_t> prog = {
        ADDI(1, 0, 0),      // 0x00
        ADDI(5, 0, 0x77),   // 0x04
        SHST(5, 1, 2),      // 0x08  misaligned shared store
        SHLD(6, 1, 2),      // 0x0c  misaligned shared load
        ECALL(),            // 0x10
    };
    SimConfig cfg = base_config(1);
    FunctionalModel model(cfg);
    load(model, prog);
    model.init_kernel(cfg);
    Stats stats;
    TimingModel timing(cfg, model, stats);
    constexpr uint64_t kBound = 2000;
    timing.run(kBound);

    CHECK_FALSE(model.is_panicked());
    CHECK(timing.cycle_count() < kBound);
    CHECK_FALSE(model.is_warp_active(0));  // terminated via ECALL
    // Corroboration: the store landed in the masked (byte-2 -> word-0) slot and
    // the load read it back into x6 for every lane.
    CHECK(model.shared_memory().read32(0) == 0x77u);
    for (uint32_t lane = 0; lane < WARP_SIZE; ++lane) {
        INFO("lane = " << lane);
        CHECK(model.register_file().read(0, lane, 6) == 0x77u);
    }
}
