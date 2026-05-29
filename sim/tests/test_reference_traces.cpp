// Comparison of the clean-room hand-calculated reference traces
// (resources/timing_reference_traces.md) against the actual timing model.
//
// Each scenario's EXPECTED values come only from the reference doc (derived
// from the spec). The CHECKs here measure the ACTUAL simulator behaviour and
// compare. Where the reference flagged a sub-cycle ambiguity, the relevant
// quantity is captured/reported rather than hard-asserted, and the robust
// (P1-independent) invariant is the REQUIRE.
//
// Cycle-axis note (validated by test_instruction_latency.cpp): a WritebackEntry
// stamps issue_cycle at UNIT-ACCEPT = scheduler_issue + 1 (sched->opcoll) +
// operand_collect_cycles. For 2-operand ops that is scheduler_issue + 2. Issue
// *differences* between two such ops therefore equal their scheduler-issue
// differences exactly, independent of the absolute first-issue cycle (the
// reference's flagged P1 ambiguity). Group-A/B relative checks use that fact.

#include "catch.hpp"

#include "gpu_sim/config.h"
#include "gpu_sim/decoder.h"
#include "gpu_sim/functional/functional_model.h"
#include "gpu_sim/isa.h"
#include "gpu_sim/stats.h"
#include "gpu_sim/timing/timing_model.h"
#include "gpu_sim/timing/timing_trace.h"

#include <cstdint>
#include <optional>
#include <vector>

using namespace gpu_sim;

namespace {

// ---- encoders (mirrors test_integration.cpp) -------------------------------
uint32_t r_type(uint32_t f7, uint32_t rs2, uint32_t rs1, uint32_t f3, uint32_t rd, uint32_t op) {
    return (f7 << 25) | (rs2 << 20) | (rs1 << 15) | (f3 << 12) | (rd << 7) | op;
}
uint32_t i_type(int32_t imm, uint32_t rs1, uint32_t f3, uint32_t rd, uint32_t op) {
    return (static_cast<uint32_t>(imm & 0xFFF) << 20) | (rs1 << 15) | (f3 << 12) | (rd << 7) | op;
}
uint32_t b_type(int32_t imm, uint32_t rs2, uint32_t rs1, uint32_t f3, uint32_t op) {
    uint32_t b12 = (imm >> 12) & 1, b11 = (imm >> 11) & 1;
    uint32_t b10_5 = (imm >> 5) & 0x3F, b4_1 = (imm >> 1) & 0xF;
    return (b12 << 31) | (b10_5 << 25) | (rs2 << 20) | (rs1 << 15) | (f3 << 12) |
           (b4_1 << 8) | (b11 << 7) | op;
}
uint32_t ADDI(uint32_t rd, uint32_t rs1, int32_t imm) { return i_type(imm, rs1, isa::FUNCT3_ADD_SUB, rd, isa::OP_ALU_I); }
uint32_t ADD(uint32_t rd, uint32_t rs1, uint32_t rs2) { return r_type(isa::FUNCT7_BASE, rs2, rs1, isa::FUNCT3_ADD_SUB, rd, isa::OP_ALU_R); }
uint32_t MUL(uint32_t rd, uint32_t rs1, uint32_t rs2) { return r_type(isa::FUNCT7_MULDIV, rs2, rs1, isa::FUNCT3_MUL, rd, isa::OP_ALU_R); }
uint32_t DIV(uint32_t rd, uint32_t rs1, uint32_t rs2) { return r_type(isa::FUNCT7_MULDIV, rs2, rs1, isa::FUNCT3_DIV, rd, isa::OP_ALU_R); }
uint32_t LW(uint32_t rd, uint32_t rs1, int32_t imm) { return i_type(imm, rs1, isa::FUNCT3_LW, rd, isa::OP_LOAD); }
uint32_t BEQ(uint32_t rs1, uint32_t rs2, int32_t off) { return b_type(off, rs2, rs1, isa::FUNCT3_BEQ, isa::OP_BRANCH); }
uint32_t BNE(uint32_t rs1, uint32_t rs2, int32_t off) { return b_type(off, rs2, rs1, isa::FUNCT3_BNE, isa::OP_BRANCH); }
uint32_t JALR(uint32_t rd, uint32_t rs1, int32_t imm) { return i_type(imm, rs1, 0, rd, isa::OP_JALR); }
uint32_t ECALL() { return i_type(0, 0, 0, 0, isa::OP_SYSTEM); }

// ---- a recording full-pipeline run -----------------------------------------
struct WbRec {
    uint32_t warp_id = 0;
    uint32_t dest_reg = 0;
    ExecUnit source_unit = ExecUnit::NONE;
    uint64_t issue_cycle = 0;   // stamped at unit-accept
    uint64_t commit_cycle = 0;  // arbiter commit cycle
};

struct PipeRun {
    SimConfig config;
    FunctionalModel model;
    Stats stats;
    std::vector<WbRec> wbs;

    explicit PipeRun(uint32_t num_warps) : config(), model(config) {
        config.num_warps = num_warps;
        config.start_pc = 0;
        config.instruction_buffer_depth = 3;          // spec default
        config.external_memory_latency_cycles = 17;   // spec default
        // multiply_pipeline_stages default 3; DIVIDE/TLOOKUP latencies compile-time.
    }

    void run(const std::vector<uint32_t>& prog, uint64_t max_cycles = 20000) {
        model = FunctionalModel(config);  // rebuild with final config (args etc.)
        for (size_t i = 0; i < prog.size(); ++i)
            model.instruction_memory().write(static_cast<uint32_t>(i), prog[i]);
        model.init_kernel(config);

        TimingModel timing(config, model, stats);
        std::optional<std::pair<uint32_t, uint64_t>> last_key;  // (warp, issue_cycle)
        for (uint64_t i = 0; i < max_cycles; ++i) {
            const bool keep = timing.tick();
            const auto& wb = timing.current_committed_writeback();
            if (wb.has_value()) {
                std::pair<uint32_t, uint64_t> key{wb->warp_id, wb->issue_cycle};
                if (!last_key.has_value() || *last_key != key) {
                    wbs.push_back(WbRec{wb->warp_id, wb->dest_reg, wb->source_unit,
                                        wb->issue_cycle, timing.cycle_count()});
                    last_key = key;
                }
            }
            if (!keep) break;
        }
    }

    const WbRec* first(uint32_t warp, uint32_t dest) const {
        for (const auto& r : wbs)
            if (r.warp_id == warp && r.dest_reg == dest) return &r;
        return nullptr;
    }
    std::vector<const WbRec*> all(uint32_t warp, uint32_t dest) const {
        std::vector<const WbRec*> out;
        for (const auto& r : wbs)
            if (r.warp_id == warp && r.dest_reg == dest) out.push_back(&r);
        return out;
    }
    uint32_t reg(uint32_t w, uint32_t l, uint32_t r) const { return model.register_file().read(w, l, r); }
};

}  // namespace

// =================== Calibration: P1 and independent spacing =================
TEST_CASE("RefTrace calibration: first-issue cycle and independent spacing", "[reftrace][calib]") {
    PipeRun r(1);
    r.run({ADDI(5, 0, 7), ADDI(6, 0, 8), ADDI(7, 0, 9), ECALL()});

    const WbRec* a = r.first(0, 5);
    const WbRec* b = r.first(0, 6);
    const WbRec* c = r.first(0, 7);
    REQUIRE(a);
    REQUIRE(b);
    REQUIRE(c);

    // P1: scheduler_issue of I0 = issue_cycle - 2 (2-operand front transit).
    // Reference predicts scheduler_issue == 3, i.e. stamped issue_cycle == 5.
    CAPTURE(a->issue_cycle, a->commit_cycle);
    CHECK(a->issue_cycle == 5);  // flagged ambiguity #1 — reports actual if it differs

    // Back-to-back independent ALU ops issue one cycle apart.
    CHECK(b->issue_cycle - a->issue_cycle == 1);
    CHECK(c->issue_cycle - b->issue_cycle == 1);

    // P2 spot: ALU issue->writeback offset = (commit-issue) + 2 == 3.
    CHECK((a->commit_cycle - a->issue_cycle) + 2 == 3);
}

// =============================== Group A =====================================
TEST_CASE("RefTrace A1: RAW ALU->ALU stalls dependent by 4 issue cycles", "[reftrace][scoreboard]") {
    PipeRun r(1);
    r.run({ADD(5, 1, 2), ADD(6, 5, 3), ECALL()});
    const WbRec* p = r.first(0, 5);
    const WbRec* d = r.first(0, 6);
    REQUIRE(p);
    REQUIRE(d);
    CAPTURE(p->issue_cycle, d->issue_cycle);
    CHECK(d->issue_cycle - p->issue_cycle == 4);  // T_d - T_p = 3 + ExecLat(ALU=1)
}

TEST_CASE("RefTrace A2: RAW MUL->ALU stalls dependent by 6 issue cycles", "[reftrace][scoreboard]") {
    PipeRun r(1);
    r.run({MUL(5, 1, 2), ADD(6, 5, 3), ECALL()});
    const WbRec* p = r.first(0, 5);
    const WbRec* d = r.first(0, 6);
    REQUIRE(p);
    REQUIRE(d);
    CAPTURE(p->issue_cycle, d->issue_cycle);
    CHECK(d->issue_cycle - p->issue_cycle == 6);  // 3 + ExecLat(MUL=STAGES=3)
}

TEST_CASE("RefTrace A3: RAW DIV->ALU stalls dependent by 35 issue cycles", "[reftrace][scoreboard]") {
    PipeRun r(1);
    // VARIABLE-LATENCY DIVIDE (spec §4.6, NEW divisor-independent formula).
    // Make the 32-iteration case EXPLICIT and deterministic rather than relying
    // on the default 0/0. Use signed DIV of INT_MIN / 1: signed ops use the
    // dividend magnitude, |INT_MIN| = 0x80000000 fits in 64 bits with msb 31, so
    // iters = msb(|dividend|) + 1 = 31 + 1 = 32 (the clamp ceiling). The divisor
    // is not inspected. Dependent WAW/RAW spacing = 3 + ExecLat = 3 + 32 = 35
    // (see A4 for the "3 + ExecLat" decomposition). UNCHANGED by the formula
    // change (a 32-significant-bit dividend hits the ceiling either way).
    r.config.kernel_args[0] = 0x80000000u;  // x1 = INT_MIN
    r.config.kernel_args[1] = 1;            // x2 = 1
    r.run({DIV(5, 1, 2), ADD(6, 5, 3), ECALL()});
    const WbRec* p = r.first(0, 5);
    const WbRec* d = r.first(0, 6);
    REQUIRE(p);
    REQUIRE(d);
    CAPTURE(p->issue_cycle, d->issue_cycle);
    CHECK(d->issue_cycle - p->issue_cycle == 35);  // 3 + ExecLat(DIV=32 iters)
}

TEST_CASE("RefTrace A4: WAW asymmetric latency holds second writer + no reorder", "[reftrace][scoreboard]") {
    PipeRun r(1);
    r.config.kernel_args[0] = 10;  // x1
    r.config.kernel_args[1] = 2;   // x2  -> DIV x5 = 5
    r.config.kernel_args[2] = 7;   // x3
    r.config.kernel_args[3] = 3;   // x4  -> ADD x5 = 10
    r.run({DIV(5, 1, 2), ADD(5, 3, 4), ECALL()});
    auto x5 = r.all(0, 5);
    REQUIRE(x5.size() == 2);
    const WbRec* divw = x5[0];
    const WbRec* addw = x5[1];
    CHECK(divw->source_unit == ExecUnit::DIVIDE);
    CHECK(addw->source_unit == ExecUnit::ALU);
    CAPTURE(divw->issue_cycle, addw->issue_cycle);
    // VARIABLE-LATENCY DIVIDE (spec §4.6, NEW divisor-independent formula).
    // DIV x5 = 10/2: signed DIV uses the dividend magnitude. |10| = 0b1010 ->
    // msb 3; iters = msb(|dividend|) + 1 = 3 + 1 = 4, and the warp clamp leaves
    // 4. The divisor (2) is NOT inspected. The established WAW dependent-issue
    // spacing (A1/A2/A3) is 3 + ExecLat(unit): the +3 is the 2-cycle front
    // transit plus the +1 scoreboard-clear-visible-next-cycle term, and ExecLat
    // is the unit-accept -> arbiter-consume span. For the variable divide ExecLat
    // is the iteration count = 4, so spacing = 3 + 4 = 7. (The prior pass under
    // the OLD divisor-dependent formula computed iters=3 and asserted 6.)
    CHECK(addw->issue_cycle - divw->issue_cycle == 7);     // WAW held to the clear
    CHECK(divw->commit_cycle < addw->commit_cycle);        // program order preserved
    CHECK(r.reg(0, 0, 5) == 10);                           // final value = ADD (last writer)
}

TEST_CASE("RefTrace A5: WAR is not tracked (no stall) + I0 read old value", "[reftrace][scoreboard]") {
    PipeRun r(1);
    r.config.kernel_args[0] = 10;  // x1
    r.config.kernel_args[1] = 20;  // x2 -> ADD x5 = 30
    r.config.kernel_args[2] = 5;   // x3
    r.config.kernel_args[3] = 6;   // x4 -> ADD x1 = 11
    r.run({ADD(5, 1, 2), ADD(1, 3, 4), ECALL()});
    const WbRec* p = r.first(0, 5);
    const WbRec* q = r.first(0, 1);
    REQUIRE(p);
    REQUIRE(q);
    CAPTURE(p->issue_cycle, q->issue_cycle);
    CHECK(q->issue_cycle - p->issue_cycle == 1);  // WAR not a hazard
    CHECK(r.reg(0, 0, 5) == 30);                  // I0 saw the pre-overwrite x1
    CHECK(r.reg(0, 0, 1) == 11);
}

TEST_CASE("RefTrace A6: independent ops issue back-to-back (no false stall)", "[reftrace][scoreboard]") {
    PipeRun r(1);
    r.run({ADD(5, 1, 2), ADD(6, 3, 4), ADD(7, 1, 3), ECALL()});
    const WbRec* a = r.first(0, 5);
    const WbRec* b = r.first(0, 6);
    const WbRec* c = r.first(0, 7);
    REQUIRE(a);
    REQUIRE(b);
    REQUIRE(c);
    CHECK(b->issue_cycle - a->issue_cycle == 1);
    CHECK(c->issue_cycle - b->issue_cycle == 1);
}

TEST_CASE("RefTrace A8: two warps' divides serialize on the single DIVIDE unit", "[reftrace][scoreboard]") {
    PipeRun r(2);
    // VARIABLE-LATENCY DIVIDE (spec §4.6, §4.3, NEW divisor-independent formula).
    // The serialization lower bound is a function of the FIRST divide's iteration
    // count, so pin it explicitly to the worst case rather than relying on the
    // default 0/0. INT_MIN / 1 -> 32 iterations (signed DIV uses the dividend
    // magnitude; |INT_MIN| msb 31 -> 31 + 1 = 32; divisor ignored). UNCHANGED by
    // the formula change. The second warp's divide is structurally blocked on
    // the single DivideUnit
    // (current_busy()) until the first frees (~32 iters later), so warp-
    // switching does NOT overlap them.
    r.config.kernel_args[0] = 0x80000000u;  // x1 = INT_MIN
    r.config.kernel_args[1] = 1;            // x2 = 1
    r.run({DIV(5, 1, 2), ECALL()});
    const WbRec* d0 = r.first(0, 5);
    const WbRec* d1 = r.first(1, 5);
    REQUIRE(d0);
    REQUIRE(d1);
    CAPTURE(d0->issue_cycle, d1->issue_cycle);
    CHECK(r.stats.div_stats.instructions == 2);
    CHECK(d1->issue_cycle - d0->issue_cycle >= 30);
}

// =============================== Group B =====================================
TEST_CASE("RefTrace B-correct: forward not-taken branch, no flush", "[reftrace][branch]") {
    PipeRun r(1);
    r.run({ADDI(5, 0, 1), BNE(0, 0, 8), ADDI(6, 0, 42), ECALL()});
    CHECK(r.stats.branch_flushes == 0);
    CHECK(r.stats.branch_predictions == 1);
    CHECK(r.stats.branch_mispredictions == 0);
    CHECK(r.reg(0, 0, 6) == 42);  // fall-through executed
}

TEST_CASE("RefTrace B2: forward taken mispredict flushes; redirect timing", "[reftrace][branch]") {
    PipeRun r(1);
    // 0:ADDI x20  1:BEQ x0,x0,+8 (taken->idx3)  2:ADDI x21(wrong)  3:ADDI x22(target) 4:ECALL
    r.run({ADDI(20, 0, 1), BEQ(0, 0, 8), ADDI(21, 0, 99), ADDI(22, 0, 42), ECALL()});
    const WbRec* pre = r.first(0, 20);
    const WbRec* tgt = r.first(0, 22);
    REQUIRE(pre);
    REQUIRE(tgt);
    CHECK(r.first(0, 21) == nullptr);  // wrong-path instruction never retires
    CHECK(r.stats.branch_flushes == 1);
    CHECK(r.stats.branch_mispredictions == 1);
    CHECK(r.stats.branch_predictions == 1);
    CHECK(r.reg(0, 0, 22) == 42);
    CHECK(r.reg(0, 0, 21) == 0);
    // P4: branch issue T -> target first issue T+5; pre issues T-1.
    // => (tgt.issue - pre.issue) == 6. FLAGGED: existing tests observe a
    // smaller end-to-end mispredict delta, so this may diverge.
    CAPTURE(pre->issue_cycle, tgt->issue_cycle);
    CHECK(tgt->issue_cycle - pre->issue_cycle == 6);
}

TEST_CASE("RefTrace B-loop: backward-taken predicted; single exit mispredict", "[reftrace][branch]") {
    PipeRun r(1);
    r.run({ADDI(6, 0, 5), ADDI(5, 5, 1), BNE(5, 6, -4), ECALL()});
    CHECK(r.stats.branch_predictions == 5);
    CHECK(r.stats.branch_mispredictions == 1);
    CHECK(r.stats.branch_flushes == 1);
    CHECK(r.reg(0, 0, 5) == 5);
}

TEST_CASE("RefTrace B4: JALR always mispredicts; redirect timing", "[reftrace][branch]") {
    PipeRun r(1);
    r.config.kernel_args[0] = 16;  // x1 = target byte addr = instruction index 4
    // 0:JALR x2,x1,0  1:ADDI x21 2:ADDI x22 3:ADDI x24  4:ADDI x23(target) 5:ECALL
    r.run({JALR(2, 1, 0), ADDI(21, 0, 21), ADDI(22, 0, 22), ADDI(24, 0, 24),
           ADDI(23, 0, 23), ECALL()});
    const WbRec* jalr = r.first(0, 2);  // JALR writes return address to x2
    const WbRec* tgt = r.first(0, 23);
    REQUIRE(jalr);
    REQUIRE(tgt);
    CHECK(r.first(0, 21) == nullptr);
    CHECK(r.first(0, 22) == nullptr);
    CHECK(r.first(0, 24) == nullptr);
    CHECK(r.stats.branch_flushes == 1);
    CHECK(r.stats.branch_mispredictions == 1);
    CHECK(r.stats.branch_predictions == 1);
    CHECK(r.reg(0, 0, 23) == 23);
    CHECK(r.reg(0, 0, 2) == 4);  // PC+4 of JALR at PC 0
    // P4: JALR issue T -> target issue T+5 => diff 5. FLAGGED like B2.
    CAPTURE(jalr->issue_cycle, tgt->issue_cycle);
    CHECK(tgt->issue_cycle - jalr->issue_cycle == 5);
}

// =============================== Group D =====================================
TEST_CASE("RefTrace D1: load-use; dependent stalls until gather writeback", "[reftrace][memory]") {
    PipeRun r(1);
    r.config.kernel_args[0] = 0;  // x1 = base addr 0 (all 32 lanes same line -> coalesced)
    r.run({LW(5, 1, 0), ADD(6, 5, 3), ECALL()});
    const WbRec* l = r.first(0, 5);
    const WbRec* d = r.first(0, 6);
    REQUIRE(l);
    REQUIRE(d);
    const uint64_t load_latency = l->commit_cycle - l->issue_cycle;
    CAPTURE(load_latency, l->commit_cycle, d->issue_cycle);
    CHECK(load_latency >= 17);                    // variable, >= external memory latency
    CHECK(d->issue_cycle > l->commit_cycle);      // dependent issues after load commits (clear-via-gather)
    CHECK(r.stats.load_misses >= 1);              // first-touch miss
    CHECK(r.stats.load_hits == 0);
    CHECK(r.stats.unique_lines_histogram[0] >= 1);  // fully-coalesced load
    CHECK(r.stats.external_memory_reads >= 1);
}

TEST_CASE("RefTrace C-hit-vs-miss: 2nd same-line load hits; one external read", "[reftrace][memory]") {
    PipeRun r(1);
    r.config.kernel_args[0] = 0;
    // Two loads to the same line from one warp; the single gather buffer
    // serializes them, and the 2nd hits the line the 1st installed.
    r.run({LW(5, 1, 0), LW(7, 1, 0), ECALL()});
    CAPTURE(r.stats.load_hits, r.stats.load_misses, r.stats.external_memory_reads);
    CHECK(r.stats.load_misses == 1);
    CHECK(r.stats.load_hits == 1);
    CHECK(r.stats.external_memory_reads == 1);
    // Two fully-coalesced loads (each one line) → two single-line accesses and
    // two total line requests.
    CHECK(r.stats.unique_lines_histogram[0] == 2);
    CHECK(r.stats.total_line_requests == 2);
}
