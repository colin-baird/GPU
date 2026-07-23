// Phase-3 fault-contract coverage: multi-warp same-cycle fault arbitration
// determinism (spec §4.8.1 "Priority" paragraph; §4.8.4 point 4
// first-fault-wins). Written ADVERSARIALLY against the spec text.
//
// The contract text under test (§4.8.1 Priority): "faults register at issue,
// which handles one instruction per cycle, so two faults cannot register in the
// same cycle from the same or different warps — single-issue serializes them,
// and first-fault-wins (§4.8.4 point 4) keeps the earliest."  And point 4:
// "latch_panic() is first-latch-wins: a later trigger cannot overwrite an
// earlier latched cause/warp/PC."
//
// DERIVATION of the winning warp (from the documented scheduler policy, NOT
// from observation). All warps run the SAME instruction memory from the SAME
// start PC and march through the front end in lockstep, EXCEPT that the fetch
// round-robin pointer starts at warp 0 (spec §4.2: "A round-robin pointer
// cycles through warps: W0, W1, W2, W3, W0, ..."). Warp 0 is therefore fetched
// one slot ahead of warp 1 every cycle, so warp 0's EBREAK reaches its
// instruction-buffer head and becomes issue-eligible strictly before warp 1's.
// Issue is single-issue (§4.3), so warp 0 issues its EBREAK first; its fault
// latches first, and first-fault-wins (§4.8.4 point 4) makes warp 0 the winner
// — consistent with the "lowest-numbered warp" tie-break the spec fixes for
// genuinely-simultaneous sources (§4.8.1). The loser's EBREAK never registers
// because the issue-inhibit + flush (§4.8.1 steps 2-3) quiesce the SM first.
//
// SELF-CHECK (would this pass with the gate removed / 0-cycle stub?). There is
// no functional oracle for "which warp's panic latched" — the arbitration is
// pure timing/scheduler behavior. Exactly-one-winner binds to first-fault-wins:
// if latch_panic() were last-writer-wins (the pre-D6 defect) the reported warp
// could flip to the higher-numbered warp, or the pc/cause could be a blend.
// The determinism assertion (identical tuple across repeated in-process runs)
// binds to the absence of hidden nondeterminism in fault registration.

#include "catch.hpp"
#include "gpu_sim/config.h"
#include "gpu_sim/functional/functional_model.h"
#include "gpu_sim/timing/timing_model.h"
#include "gpu_sim/stats.h"
#include "gpu_sim/isa.h"

#include <vector>

using namespace gpu_sim;

namespace {

uint32_t i_type(int32_t imm, uint32_t rs1, uint32_t f3, uint32_t rd, uint32_t op) {
    return (static_cast<uint32_t>(imm & 0xFFF) << 20) | (rs1 << 15) | (f3 << 12) |
           (rd << 7) | op;
}
uint32_t ADDI(uint32_t rd, uint32_t rs1, int32_t imm) {
    return i_type(imm, rs1, isa::FUNCT3_ADD_SUB, rd, isa::OP_ALU_I);
}
uint32_t EBREAK() { return i_type(1, 0, 0, 0, isa::OP_SYSTEM); }

void load(FunctionalModel& m, const std::vector<uint32_t>& words) {
    for (uint32_t i = 0; i < words.size(); ++i) m.instruction_memory().write(i, words[i]);
}

struct Outcome {
    bool panicked = false;
    uint32_t warp = 0;
    uint32_t pc = 0;
    uint32_t cause = 0;
    bool operator==(const Outcome& o) const {
        return panicked == o.panicked && warp == o.warp && pc == o.pc &&
               cause == o.cause;
    }
};

// Fresh model + timing run each call so "repeated runs" are genuinely
// independent constructions (catching any construction-order nondeterminism).
Outcome run_once(const std::vector<uint32_t>& prog, uint32_t num_warps) {
    SimConfig config;
    config.num_warps = num_warps;
    config.start_pc = 0;
    FunctionalModel model(config);
    load(model, prog);
    model.init_kernel(config);
    Stats stats;
    TimingModel timing(config, model, stats);
    timing.run(2000);
    Outcome o;
    o.panicked = model.is_panicked();
    if (o.panicked) {
        o.warp = model.panic_warp();
        o.pc = model.panic_pc();
        o.cause = model.panic_cause();
    }
    return o;
}

}  // namespace

// ===========================================================================
// Test — two warps at equal depth both poised to EBREAK. Exactly one warp's
// diagnostics are latched; repeated runs are deterministic; the winner is warp
// 0 per the derivation above.
//
//   0x00 ADDI x31,x0,0xE0   # both warps write the same r31 cause
//   0x04 EBREAK             # both warps fault here (pc 0x04, cause 0xE0)
TEST_CASE("Panic: two warps faulting at equal depth -> exactly one deterministic winner",
          "[panic][arbitration][first_wins]") {
    std::vector<uint32_t> prog = {ADDI(31, 0, 0xE0), EBREAK()};

    // Run several times in-process; every run must produce the identical tuple.
    const Outcome first = run_once(prog, /*num_warps=*/2);
    REQUIRE(first.panicked);
    for (int rep = 0; rep < 5; ++rep) {
        INFO("repeat " << rep);
        const Outcome again = run_once(prog, 2);
        CHECK(again.panicked);
        CHECK(again == first);  // deterministic warp/pc/cause every time
    }

    // Exactly one warp is the reported winner, and it is one of the two legal
    // candidates faulting at the EBREAK's PC with the shared cause.
    CHECK((first.warp == 0u || first.warp == 1u));
    CHECK(first.pc == 0x04u);
    CHECK(first.cause == 0xE0u);

    // DERIVED winner: warp 0 leads warp 1 through the front end (fetch RR starts
    // at W0), so warp 0 issues its EBREAK first and first-fault-wins latches it.
    // If this ever fails with first.warp == 1, it is a genuine finding — either
    // the fetch/issue lead assumption or first-fault-wins is not behaving as the
    // spec describes — NOT something to relax away.
    CHECK(first.warp == 0u);
}

// ===========================================================================
// Test — unambiguous program-order lead: warp 1 has extra preceding filler so
// warp 0 reaches EBREAK strictly earlier in program order regardless of any
// front-end tie subtlety. This pins the winner to warp 0 by DERIVATION alone
// (warp 0's EBREAK is issue-eligible many cycles before warp 1's), and doubles
// as a cross-check on the equal-depth test's derivation.
//
// Both warps share instruction memory, so "extra filler for warp 1 only" is
// created by making warp 0's EBREAK appear earlier on warp 0's committed path.
// We use warp_id to branch warp 0 straight to an early EBREAK while warp 1 runs
// a long filler chain before reaching its own EBREAK.
//
//   0x00 CSRRS x1, warp_id
//   0x04 BEQ x1,x0,<W0_FAULT>   # warp0 -> early EBREAK; warp1 -> filler chain
//   0x08.. filler ADDIs (warp1), then EBREAK (warp1, cause 0xE1)
//   W0_FAULT: ADDI x31,x0,0xE0 ; EBREAK (warp0, cause 0xE0)
TEST_CASE("Panic: earlier-in-program-order warp wins the same-run fault race",
          "[panic][arbitration][first_wins]") {
    // b_type / branch encoders inline (only BEQ needed).
    auto b_type = [](int32_t imm, uint32_t rs2, uint32_t rs1, uint32_t f3, uint32_t op) {
        uint32_t b12 = (imm >> 12) & 1, b11 = (imm >> 11) & 1;
        uint32_t b10_5 = (imm >> 5) & 0x3F, b4_1 = (imm >> 1) & 0xF;
        return (b12 << 31) | (b10_5 << 25) | (rs2 << 20) | (rs1 << 15) | (f3 << 12) |
               (b4_1 << 8) | (b11 << 7) | op;
    };
    auto CSRRS = [](uint32_t rd, uint16_t csr) {
        return i_type(csr, 0, isa::FUNCT3_CSRRS, rd, isa::OP_SYSTEM);
    };

    const uint32_t kFiller = 8;                // warp1 filler ADDIs
    const uint32_t w1_ebreak_idx = 2 + kFiller;      // after the filler
    const uint32_t w0_fault_idx = w1_ebreak_idx + 1; // warp0's ADDI x31
    const int32_t beq_off =
        static_cast<int32_t>(4 * w0_fault_idx) - static_cast<int32_t>(4 * 1);

    std::vector<uint32_t> prog(w0_fault_idx + 2, 0);
    prog[0] = CSRRS(1, isa::CSR_WARP_ID);
    prog[1] = b_type(beq_off, 0, 1, isa::FUNCT3_BEQ, isa::OP_BRANCH);  // BEQ x1,x0
    for (uint32_t k = 0; k < kFiller; ++k) prog[2 + k] = ADDI(5 + k, 0, 1);
    prog[w1_ebreak_idx] = EBREAK();               // warp1 fault (r31=0xE1 if reached)
    prog[w0_fault_idx] = ADDI(31, 0, 0xE0);       // warp0 cause
    prog[w0_fault_idx + 1] = EBREAK();            // warp0 fault
    // (warp1's r31 was never set, so its EBREAK cause would be 0 — distinct from
    // warp0's 0xE0, so a wrong winner is unmistakable.)

    const uint32_t w0_ebreak_pc = 4 * (w0_fault_idx + 1);

    const Outcome o = run_once(prog, 2);
    REQUIRE(o.panicked);
    // Warp 0's EBREAK is reachable in 3 issued instructions (CSRRS, BEQ, ADDI,
    // EBREAK) while warp 1 must grind through kFiller+ instructions first, so
    // warp 0's fault registers first by a wide margin.
    CHECK(o.warp == 0u);
    CHECK(o.pc == w0_ebreak_pc);
    CHECK(o.cause == 0xE0u);
    // Warp 1's later EBREAK cause (0) must NOT be what got latched.
    CHECK(o.cause != 0u);
}
