// Phase-1 fault-registration & termination contract tests (spec §4.8.1,
// §4.8.4; timing_reference_traces.md Group G). These are written ADVERSARIALLY
// against the spec/contract text — every expected value is derived from a spec
// section or a reference-trace primitive (P1/P4/B2/B4/G1), never pasted from a
// sim run.
//
// The Phase-1 change under test: EBREAK registration moved from decode to
// ISSUE. EBREAK enrolls in the instruction buffer like any op and the panic is
// latched inside FunctionalModel::execute() at issue, behind the branch-shadow
// issue gate (§4.3). A speculatively-fetched wrong-path EBREAK is squashed by
// the redirect flush before it can ever issue (contract §4.8.4 point 2). The
// top-of-tick is_panicked() observation drives trigger_functional() and a
// combinational panic_issue_inhibit_ wire that closes the boundary-cycle commit
// window (contract §4.8.4 point 3a). latch_panic() is first-latch-wins (point 4).

#include "catch.hpp"
#include "gpu_sim/config.h"
#include "gpu_sim/functional/functional_model.h"
#include "gpu_sim/timing/timing_model.h"
#include "gpu_sim/timing/panic_controller.h"
#include "gpu_sim/timing/warp_state.h"
#include "gpu_sim/stats.h"
#include "gpu_sim/isa.h"

#include <array>

using namespace gpu_sim;

namespace {

// ---- encoders (mirror test_panic.cpp / test_reference_traces.cpp) ----------
uint32_t i_type(int32_t imm, uint32_t rs1, uint32_t f3, uint32_t rd, uint32_t op) {
    return (static_cast<uint32_t>(imm & 0xFFF) << 20) | (rs1 << 15) | (f3 << 12) |
           (rd << 7) | op;
}
uint32_t b_type(int32_t imm, uint32_t rs2, uint32_t rs1, uint32_t f3, uint32_t op) {
    uint32_t b12 = (imm >> 12) & 1, b11 = (imm >> 11) & 1;
    uint32_t b10_5 = (imm >> 5) & 0x3F, b4_1 = (imm >> 1) & 0xF;
    return (b12 << 31) | (b10_5 << 25) | (rs2 << 20) | (rs1 << 15) | (f3 << 12) |
           (b4_1 << 8) | (b11 << 7) | op;
}
uint32_t j_type(int32_t imm, uint32_t rd, uint32_t opcode) {
    uint32_t bit20 = (imm >> 20) & 1;
    uint32_t bits10_1 = (imm >> 1) & 0x3FF;
    uint32_t bit11 = (imm >> 11) & 1;
    uint32_t bits19_12 = (imm >> 12) & 0xFF;
    return (bit20 << 31) | (bits10_1 << 21) | (bit11 << 20) | (bits19_12 << 12) |
           (rd << 7) | opcode;
}
uint32_t ADDI(uint32_t rd, uint32_t rs1, int32_t imm) {
    return i_type(imm, rs1, isa::FUNCT3_ADD_SUB, rd, isa::OP_ALU_I);
}
uint32_t CSRRS(uint32_t rd, uint16_t csr) {
    return i_type(csr, 0, isa::FUNCT3_CSRRS, rd, isa::OP_SYSTEM);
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
uint32_t JOIN() { return i_type(0, 0, isa::FUNCT3_JOIN, 0, isa::OP_TENSOR); }
uint32_t EBREAK() { return i_type(1, 0, 0, 0, isa::OP_SYSTEM); }
uint32_t ECALL() { return i_type(0, 0, 0, 0, isa::OP_SYSTEM); }

// Load a program (byte-addressed layout: instruction word k lives at byte 4*k)
// and run to completion under the given config.
struct Run {
    SimConfig config;
    FunctionalModel model;
    Stats stats;
    Run() : config(), model(config) {}
};

}  // namespace

// ===========================================================================
// Test 1 — Wrong-path EBREAK in a multi-cycle CONDITIONAL branch shadow.
//
// The historical D1 bug (precious-tumbling-melody Phase 1): a speculatively
// fetched EBREAK on the wrong path of an unresolved branch fired a spurious
// whole-SM panic. Reproduced at 1–6 warps, masked at 7–8 — so all eight counts
// are exercised here.
//
// Construction (per B2, a forward conditional branch is predicted NOT-taken):
//   0x00 BEQ x1,x1,0x0c  # x1==x1 always -> TAKEN; forward -> MISPREDICT (B2)
//   0x04 EBREAK          # speculative fall-through, WRONG PATH
//   0x08 ADDI x6,x0,0xDE # wrong-path filler
//   0x0c ADDI x10,x0,42  # correct target (branch taken side)
//   0x10 ECALL           # normal termination
//
// Timing derivation (P1/P4/B2, num_warps=1): BEQ issues @3 (T=3). Predicted
// not-taken, so fetch keeps fetching the fall-through — the EBREAK at 0x04 is
// fetched @2..@3 and buffered, becoming the warp's head. The branch shadow
// (§4.3) holds the warp ineligible @4,@5, so the buffered EBREAK CANNOT issue.
// The ALU resolves the branch @T+2=5, detects the mispredict, and flushes the
// instruction buffer — discarding the EBREAK before it ever reaches issue. The
// EBREAK is therefore genuinely inside a multi-cycle shadow, exactly the
// wrong-path position, and must leave no trace (contract §4.8.4 point 2).
//
// Self-check (adversarial): this test FAILS the moment EBREAK registration is
// moved back upstream of the shadow gate (the D1 defect) — the wrong-path
// EBREAK would latch a panic. It is NOT oracle-carried: the functional model
// never executes the wrong-path EBREAK precisely because the timing scheduler
// never issues it, so a broken gate produces a real spurious panic here.
TEST_CASE("Panic: wrong-path EBREAK in a conditional branch shadow never panics (1-8 warps)",
          "[panic][fault_registration][branch]") {
    for (uint32_t nw = 1; nw <= 8; ++nw) {
        INFO("num_warps = " << nw);
        Run r;
        r.config.num_warps = nw;
        r.config.start_pc = 0;
        // x1 defaults to kernel_args[0] = 0, so BEQ x1,x1 is a uniform (all-lane
        // equal) TAKEN branch -> UNIFORM_BRANCH, no divergence fault.
        r.model = FunctionalModel(r.config);
        r.model.instruction_memory().write(0, BEQ(1, 1, 0x0c));      // -> 0x0c
        r.model.instruction_memory().write(1, EBREAK());             // wrong path
        r.model.instruction_memory().write(2, ADDI(6, 0, 0xDE));     // wrong path
        r.model.instruction_memory().write(3, ADDI(10, 0, 42));      // target
        r.model.instruction_memory().write(4, ECALL());
        r.model.init_kernel(r.config);

        TimingModel timing(r.config, r.model, r.stats);
        constexpr uint64_t kBound = 2000;
        timing.run(kBound);

        // (1) No spurious panic — the headline immunity guarantee.
        REQUIRE_FALSE(r.model.is_panicked());
        // (2) Run terminated normally (all warps retired via ECALL, drained).
        CHECK(timing.cycle_count() < kBound);
        // (3) The branch actually redirected via a flush — proves the EBREAK
        //     really was inside a resolved multi-cycle shadow (precondition).
        CHECK(r.stats.branch_flushes == nw);
        CHECK(r.stats.branch_mispredictions == nw);
        // (4) Correct architectural result on the committed path.
        for (uint32_t w = 0; w < nw; ++w) {
            INFO("warp = " << w);
            CHECK(r.model.register_file().read(w, 0, 10) == 42u);
            // wrong-path filler never committed.
            CHECK(r.model.register_file().read(w, 0, 6) == 0u);
        }
    }
}

// ===========================================================================
// Test 2 — Wrong-path EBREAK on the speculative fall-through of a JALR.
//
// The static predictor treats JALR as fall-through (PC+4) and is ALWAYS
// mispredicted (B4). The sequential successor is fetched speculatively; placing
// an EBREAK there is the canonical "panic block after a function's ret".
//
//   x1 = 0x14 (kernel arg)          # JALR target = 0x14
//   0x00 JALR x0,x1,0   # target 0x14; predicted fall-through 0x04; MISPREDICT
//   0x04 EBREAK         # speculative fall-through, WRONG PATH -> flushed
//   0x08 ADDI x6,..     # wrong-path filler
//   0x0c ADDI x7,..     # wrong-path filler
//   0x10 ADDI x8,..     # wrong-path filler
//   0x14 ADDI x10,x0,42 # correct target
//   0x18 ECALL
//
// Timing (P1/B4, num_warps=1): JALR issues @3 (T=3), fall-through EBREAK @0x04
// fetched speculatively and buffered. Shadow holds the warp ineligible @4,@5.
// ALU resolves @T+2=5: actual target 0x14 != 0x08 -> mispredict, flush buffer
// (discards the EBREAK), PC<-0x14. First correct-path issue @T+5=8 (B4).
TEST_CASE("Panic: wrong-path EBREAK on a JALR fall-through never panics (1-8 warps)",
          "[panic][fault_registration][branch]") {
    for (uint32_t nw = 1; nw <= 8; ++nw) {
        INFO("num_warps = " << nw);
        Run r;
        r.config.num_warps = nw;
        r.config.start_pc = 0;
        r.config.kernel_args[0] = 0x14;  // x1 = JALR target (uniform across lanes)
        r.model = FunctionalModel(r.config);
        r.model.instruction_memory().write(0, JALR(0, 1, 0));    // -> 0x14
        r.model.instruction_memory().write(1, EBREAK());         // wrong path
        r.model.instruction_memory().write(2, ADDI(6, 0, 0xDE)); // wrong path
        r.model.instruction_memory().write(3, ADDI(7, 0, 0xAD)); // wrong path
        r.model.instruction_memory().write(4, ADDI(8, 0, 0xBE)); // wrong path
        r.model.instruction_memory().write(5, ADDI(10, 0, 42));  // target
        r.model.instruction_memory().write(6, ECALL());
        r.model.init_kernel(r.config);

        TimingModel timing(r.config, r.model, r.stats);
        constexpr uint64_t kBound = 2000;
        timing.run(kBound);

        REQUIRE_FALSE(r.model.is_panicked());
        CHECK(timing.cycle_count() < kBound);
        // JALR is mispredicted every time by policy (B4): exactly one flush per warp.
        CHECK(r.stats.branch_flushes == nw);
        CHECK(r.stats.branch_mispredictions == nw);
        for (uint32_t w = 0; w < nw; ++w) {
            INFO("warp = " << w);
            CHECK(r.model.register_file().read(w, 0, 10) == 42u);
            CHECK(r.model.register_file().read(w, 0, 6) == 0u);
            CHECK(r.model.register_file().read(w, 0, 7) == 0u);
            CHECK(r.model.register_file().read(w, 0, 8) == 0u);
        }
    }
}

// ===========================================================================
// Test 3 — Committed-path EBREAK still panics (positive control).
//
// Two committed positions: straight-line, and reached via a TAKEN branch. Both
// must panic with the correct warp/pc/cause (r31 convention, §4.8.3).
TEST_CASE("Panic: committed-path EBREAK panics with correct diagnostics",
          "[panic][fault_registration]") {
    SECTION("straight-line (G1 adjacency: r31 written by the immediately-preceding op)") {
        // Per G1: ADDI x31 issues @3 (functional execute writes x31 in program
        // order at that issue), EBREAK issues @4 and reads r31 lane0 = 0x123.
        // No bubble needed — the functional model executes in issue order.
        Run r;
        r.config.num_warps = 1;
        r.config.start_pc = 0;
        r.model = FunctionalModel(r.config);
        r.model.instruction_memory().write(0, ADDI(31, 0, 0x123));  // cause
        r.model.instruction_memory().write(1, EBREAK());            // pc 0x04
        r.model.init_kernel(r.config);

        TimingModel timing(r.config, r.model, r.stats);
        timing.run(1000);

        REQUIRE(timing.cycle_count() < 1000);
        REQUIRE(r.model.is_panicked());
        CHECK(r.model.panic_warp() == 0u);
        CHECK(r.model.panic_pc() == 0x04u);
        CHECK(r.model.panic_cause() == 0x123u);
    }

    SECTION("reached via a taken branch (correct/committed path)") {
        //   0x00 ADDI x31,x0,0x456
        //   0x04 BEQ x1,x1,0x0c   # x1==x1 -> TAKEN (forward mispredict); jumps over decoy
        //   0x08 ADDI x20,x0,999  # fall-through decoy (wrong path, must not run)
        //   0x0c EBREAK           # committed branch-target position, pc 0x0c, cause 0x456
        Run r;
        r.config.num_warps = 1;
        r.config.start_pc = 0;
        r.model = FunctionalModel(r.config);
        r.model.instruction_memory().write(0, ADDI(31, 0, 0x456));
        r.model.instruction_memory().write(1, BEQ(1, 1, 0x08));    // 0x04 -> 0x0c
        r.model.instruction_memory().write(2, ADDI(20, 0, 999));   // decoy
        r.model.instruction_memory().write(3, EBREAK());           // pc 0x0c
        r.model.init_kernel(r.config);

        TimingModel timing(r.config, r.model, r.stats);
        timing.run(1000);

        REQUIRE(timing.cycle_count() < 1000);
        REQUIRE(r.model.is_panicked());
        CHECK(r.model.panic_warp() == 0u);
        CHECK(r.model.panic_pc() == 0x0cu);
        CHECK(r.model.panic_cause() == 0x456u);
        // The fall-through decoy on the wrong path must never have committed.
        CHECK(r.model.register_file().read(0, 0, 20) == 0u);
    }
}

// ===========================================================================
// Test 4 — No architectural commit after fault registration (D2 / contract
// §4.8.4 point 3a: "no instruction issues (= functionally executes) after the
// cycle in which the fault is registered").
//
// Multi-warp: warp 0 issues EBREAK at some cycle N; warp 1 runs an independent,
// BRANCH-FREE chain of distinct register writes so it is eligible to issue every
// cycle (no shadow) right up to the boundary. The boundary-cycle inhibit wire
// must prevent warp 1 from issuing its next write at N+1.
//
// Layout (byte addr = 4*idx). WORKER (warp 1) is a long BRANCH-FREE chain so
// warp 1 is eligible to issue every cycle at the boundary; warp 0 runs a short
// busywork delay before its EBREAK so warp 1 is provably mid-chain (started but
// not finished) when the fault registers:
//   idx0 0x00 CSRRS x1, warp_id
//   idx1 0x04 BEQ x1,x0,<W0PATH>   # warp0 (x1==0): TAKEN. warp1 (x1!=0): not-taken -> idx2
//   idx2 0x08 JAL x0,<WORKER=0x0c> # warp1: jump into the worker chain
//   idx3.. WORKER: N distinct ADDIs x8..x8+N-1 (branch-free), then ECALL (warp1)
//   W0PATH: M independent busywork ADDIs (warp0 delay), then EBREAK (warp0 fault)
//
// Derivation of the cutoff from spec timing (NOT from the sim): the fault is
// registered at warp 0's EBREAK issue, cycle N (§4.8.1 step 1). The observation
// edge is one REGISTERED cycle (§4.8.1 "Timing"): at N+1 the top-of-tick
// observation drives panic_issue_inhibit_, and the scheduler issues NOTHING
// that cycle (warp_scheduler.cpp early-returns on the inhibit wire). From N+2
// the panic branch runs (no scheduler). Therefore the total issue count — and
// every functional GPRF write — is frozen from the end of cycle N onward. This
// is exactly contract §4.8.4 point 3a.
//
// The assertion below binds directly to the inhibit gate: if the gate were
// removed, warp 1 (eligible, branch-free, mid-chain) would issue one more write
// at N+1, incrementing total_instructions_issued AND mutating the functional
// GPRF after the panic became observable. Both freezes would then fail. This is
// NOT oracle-carried: the functional model genuinely executes whatever the
// (broken) scheduler issues. Non-vacuity is asserted at the baseline (warp 1
// had started but not finished the chain, so a ready eligible instruction
// existed to be wrongly issued at N+1).
TEST_CASE("Panic: no architectural commit after fault registration (boundary window closed)",
          "[panic][fault_registration][boundary]") {
    Run r;
    r.config.num_warps = 2;
    r.config.start_pc = 0;

    const uint32_t kFirstReg = 8;
    const uint32_t kNumWrites = 22;  // worker writes x8..x29 (branch-free)
    const uint32_t kBusywork = 4;    // warp0 delay before its EBREAK (distinct regs x2..x5)

    // Index math for the byte-offset branch/JAL targets.
    const uint32_t worker_idx = 3;                       // 0x0c
    const uint32_t w0path_idx = worker_idx + kNumWrites + 1;  // after WORKER's ECALL
    const uint32_t ebreak_idx = w0path_idx + kBusywork;
    const int32_t beq_off = static_cast<int32_t>(4 * w0path_idx) - 0x04;
    const int32_t jal_off = static_cast<int32_t>(4 * worker_idx) - 0x08;

    r.model = FunctionalModel(r.config);
    r.model.instruction_memory().write(0, CSRRS(1, isa::CSR_WARP_ID));
    r.model.instruction_memory().write(1, BEQ(1, 0, beq_off));  // warp0 -> W0PATH
    r.model.instruction_memory().write(2, JAL(0, jal_off));     // warp1 -> WORKER
    uint32_t idx = worker_idx;
    for (uint32_t k = 0; k < kNumWrites; ++k) {
        r.model.instruction_memory().write(idx++, ADDI(kFirstReg + k, 0, 100 + k));
    }
    r.model.instruction_memory().write(idx++, ECALL());        // warp1 backstop
    // W0PATH: independent busywork to DISTINCT regs x2..x5 (source x0 -> no RAW,
    // distinct dest -> no WAW, so warp0 runs at full RR cadence), then EBREAK.
    for (uint32_t k = 0; k < kBusywork; ++k) {
        r.model.instruction_memory().write(idx++, ADDI(2 + k, 0, static_cast<int32_t>(k + 1)));
    }
    r.model.instruction_memory().write(idx++, EBREAK());       // warp0 fault
    const uint32_t ebreak_pc = 4 * ebreak_idx;
    r.model.init_kernel(r.config);

    TimingModel timing(r.config, r.model, r.stats);
    constexpr uint64_t kBound = 2000;

    bool baseline_captured = false;
    uint64_t issued_baseline = 0;
    std::array<uint32_t, 32> gprf_baseline{};

    for (uint64_t i = 0; i < kBound; ++i) {
        const bool keep = timing.tick();
        if (!baseline_captured && r.model.is_panicked()) {
            // This is cycle N — warp 0's EBREAK executed at issue this tick and
            // latched the fault. Capture the frozen baseline.
            baseline_captured = true;
            issued_baseline = r.stats.total_instructions_issued;
            for (uint32_t reg = 0; reg < 32; ++reg) {
                gprf_baseline[reg] = r.model.register_file().read(1, 0, reg);
            }
            // The fault is warp 0's committed EBREAK.
            CHECK(r.model.panic_warp() == 0u);
            CHECK(r.model.panic_pc() == ebreak_pc);
            // Non-vacuity: warp 1 was genuinely mid-chain — it had committed at
            // least one worker write and had at least one still pending — so a
            // ready, eligible (branch-free) instruction existed to be wrongly
            // issued at the boundary cycle N+1 if the inhibit were absent.
            uint32_t written = 0;
            for (uint32_t k = 0; k < kNumWrites; ++k) {
                if (r.model.register_file().read(1, 0, kFirstReg + k) != 0u) ++written;
            }
            INFO("worker writes committed by warp 1 at fault = " << written);
            CHECK(written >= 1u);
            CHECK(written < kNumWrites);
            CHECK(r.model.is_warp_active(1));  // warp1 had not retired (ECALL)
        } else if (baseline_captured) {
            // Cycles N+1 onward: NOTHING more may issue or functionally execute.
            CHECK(r.stats.total_instructions_issued == issued_baseline);
            for (uint32_t reg = 0; reg < 32; ++reg) {
                CHECK(r.model.register_file().read(1, 0, reg) == gprf_baseline[reg]);
            }
        }
        if (!keep) break;
    }

    REQUIRE(baseline_captured);
    REQUIRE(timing.cycle_count() < kBound);
}

// ===========================================================================
// Test 5 — First-latch-wins (D6 / contract §4.8.4 point 4).
TEST_CASE("Panic: latch_panic is first-latch-wins (unit level)",
          "[panic][fault_registration][first_wins]") {
    SimConfig config;
    config.num_warps = 4;
    FunctionalModel model(config);

    // First fault: an execute-registered divergence-style fault (warp 1).
    model.latch_panic(1, 0x40, isa::PANIC_PARTIAL_MASK_OP);
    REQUIRE(model.is_panicked());
    // A later trigger from a different warp/pc/cause must NOT overwrite it.
    model.latch_panic(2, 0x80, 0xBAD);
    CHECK(model.panic_warp() == 1u);
    CHECK(model.panic_pc() == 0x40u);
    CHECK(model.panic_cause() == isa::PANIC_PARTIAL_MASK_OP);
    // Even a third attempt with a distinct cause is ignored.
    model.latch_panic(3, 0xC0, 0x100);
    CHECK(model.panic_warp() == 1u);
    CHECK(model.panic_pc() == 0x40u);
    CHECK(model.panic_cause() == isa::PANIC_PARTIAL_MASK_OP);
}

// End-to-end approximation: a divergence fault (partial-mask ECALL, cause 0x3)
// registers at issue and latches FIRST; a later EBREAK in program order carries
// a distinct r31 cause but can never overwrite the earlier fault — after the
// divergence fault registers, the SM inhibits/drains and the EBREAK never
// issues (contract §4.8.4 points 3a + 4). The panic must report the divergence
// cause/pc, not the EBREAK's.
//
//   0x00 ADDI x31,x0,0xBAD  # sentinel that WOULD be the EBREAK cause
//   0x04 CSRRS x1, lane_id
//   0x08 SETRPC 0x18        # arm reconvergence PC (join) -> branch diverges (not 0x6)
//   0x0c BLT x1,x2,0x14     # DIVERGENT: lanes 0-15 parked, active narrows to 16-31
//   0x10 ECALL              # partial-mask -> panic cause 0x3, pc 0x10
//   0x14 ADDI x10,x0,1      # else
//   0x18 JOIN
//   0x1c EBREAK             # r31=0xBAD; MUST NOT overwrite the 0x3 fault
TEST_CASE("Panic: earlier divergence fault wins over a later EBREAK (first-latch-wins e2e)",
          "[panic][fault_registration][first_wins][divergence]") {
    Run r;
    r.config.num_warps = 1;
    r.config.start_pc = 0;
    r.config.kernel_args[1] = 16;  // x2 = divergence threshold (lanes <16 vs >=16)
    r.model = FunctionalModel(r.config);
    r.model.instruction_memory().write(0, ADDI(31, 0, 0xBAD));
    r.model.instruction_memory().write(1, CSRRS(1, isa::CSR_LANE_ID));
    r.model.instruction_memory().write(2, SETRPC(0x18 - 0x08));  // join at 0x18
    r.model.instruction_memory().write(3, BLT(1, 2, 0x14 - 0x0c));
    r.model.instruction_memory().write(4, ECALL());             // pc 0x10, cause 0x3
    r.model.instruction_memory().write(5, ADDI(10, 0, 1));
    r.model.instruction_memory().write(6, JOIN());
    r.model.instruction_memory().write(7, EBREAK());            // r31=0xBAD
    r.model.init_kernel(r.config);

    TimingModel timing(r.config, r.model, r.stats);
    constexpr uint64_t kBound = 2000;
    timing.run(kBound);

    REQUIRE(timing.cycle_count() < kBound);
    REQUIRE(r.model.is_panicked());
    // The FIRST (divergence, correct-path) fault wins; the later EBREAK's r31
    // cause 0xBAD must NOT appear.
    CHECK(r.model.panic_cause() == isa::PANIC_PARTIAL_MASK_OP);
    CHECK(r.model.panic_cause() != 0xBADu);
    CHECK(r.model.panic_pc() == 0x10u);
    CHECK(r.model.panic_warp() == 0u);
}

// ===========================================================================
// Test 6 — Multi-cycle-shadow wrong-path EBREAK + redirect flush, then a
// LEGITIMATE EBREAK later on the same warp. The panic must report the
// LEGITIMATE pc — proving the flushed wrong-path EBREAK left no trace.
//
//   x1 = 0x10 (kernel arg)          # JALR target = 0x10 (the legit EBREAK)
//   0x00 ADDI x31,x0,0x77 # legit cause
//   0x04 JALR x0,x1,0     # target 0x10; predicted fall-through 0x08; MISPREDICT
//   0x08 EBREAK           # WRONG PATH (speculative fall-through) -> flushed
//   0x0c ADDI x9,x0,1     # wrong-path filler
//   0x10 EBREAK           # LEGIT (JALR target, committed path), pc 0x10, cause 0x77
//
// If the wrong-path EBREAK at 0x08 erroneously registered (the D1 defect), then
// by first-latch-wins the panic pc would be 0x08 and the legit EBREAK at 0x10
// could never overwrite it. Asserting pc == 0x10 (and cause 0x77) therefore
// directly catches the regression.
TEST_CASE("Panic: legitimate EBREAK after a flushed wrong-path EBREAK reports the legit pc",
          "[panic][fault_registration][branch]") {
    Run r;
    r.config.num_warps = 1;
    r.config.start_pc = 0;
    r.config.kernel_args[0] = 0x10;  // x1 = JALR target (legit EBREAK)
    r.model = FunctionalModel(r.config);
    r.model.instruction_memory().write(0, ADDI(31, 0, 0x77));  // cause
    r.model.instruction_memory().write(1, JALR(0, 1, 0));      // -> 0x10
    r.model.instruction_memory().write(2, EBREAK());           // 0x08 wrong path
    r.model.instruction_memory().write(3, ADDI(9, 0, 1));      // wrong-path filler
    r.model.instruction_memory().write(4, EBREAK());           // 0x10 legit
    r.model.init_kernel(r.config);

    TimingModel timing(r.config, r.model, r.stats);
    constexpr uint64_t kBound = 2000;
    timing.run(kBound);

    REQUIRE(timing.cycle_count() < kBound);
    REQUIRE(r.model.is_panicked());
    // The legitimate committed EBREAK at 0x10 — NOT the flushed 0x08 wrong-path one.
    CHECK(r.model.panic_pc() == 0x10u);
    CHECK(r.model.panic_pc() != 0x08u);
    CHECK(r.model.panic_cause() == 0x77u);
    CHECK(r.model.panic_warp() == 0u);
    // The wrong-path filler never committed.
    CHECK(r.model.register_file().read(0, 0, 9) == 0u);
    // The redirect/flush genuinely happened (JALR always mispredicts, B4).
    CHECK(r.stats.branch_flushes == 1u);
}
