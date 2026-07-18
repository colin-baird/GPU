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
// TMMA.LO rd_field(b_base), rs1(a_base), imm12(tmem_row) -- mirrors
// test_tensor_orchestrator.cpp's encoder. x0/x0 is a valid (all-zero) SMEM
// address pair; Group E only probes timing, not tile contents.
uint32_t TMMA_LO(uint32_t b_base_field, uint32_t a_base, int32_t tmem_row) {
    return i_type(tmem_row, a_base, isa::FUNCT3_TMMA_LO, b_base_field, isa::OP_TENSOR);
}
uint32_t TMEMRD(uint32_t rd, int32_t tmem_row) {
    return i_type(tmem_row, 0, isa::FUNCT3_TMEMRD, rd, isa::OP_TENSOR);
}
uint32_t TWAIT() { return i_type(0, 0, isa::FUNCT3_TWAIT, 0, isa::OP_TENSOR); }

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

// ---- Group E support: TENSOR is off-arbiter, so its completions never show
// up in PipeRun's WritebackEntry stream. Absolute completion cycles are
// tracked via stats.tensor_mma_count deltas instead -- the same technique
// test_tensor_orchestrator.cpp's file header documents as the only
// completion-timing observability route through the full TimingModel (no
// public accessor for the Scoreboard's outstanding-tensor counter or the
// TensorUnit's FIFO exists at this level). Returns the absolute cycle
// (TimingModel::cycle_count()) at which the (n+1)-th TMMA completion fires,
// or nullopt if fewer than n+1 completions occur within max_cycles.
std::optional<uint64_t> tmma_completion_cycle(const std::vector<uint32_t>& prog,
                                              uint32_t num_warps, uint32_t n,
                                              uint64_t max_cycles = 5000) {
    SimConfig config;
    config.num_warps = num_warps;
    config.start_pc = 0;
    config.instruction_buffer_depth = 3;
    FunctionalModel model(config);
    for (size_t i = 0; i < prog.size(); ++i)
        model.instruction_memory().write(static_cast<uint32_t>(i), prog[i]);
    model.init_kernel(config);
    Stats stats;
    TimingModel timing(config, model, stats);
    uint64_t prev = 0;
    uint32_t seen = 0;
    for (uint64_t i = 0; i < max_cycles; ++i) {
        const bool keep = timing.tick();
        if (stats.tensor_mma_count > prev) {
            if (seen == n) return timing.cycle_count();
            ++seen;
            prev = stats.tensor_mma_count;
        }
        if (!keep) break;
    }
    return std::nullopt;
}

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
    // DECOUPLED-WRITEBACK DIVIDE (spec §4.6/§4.7). Make the 32-iteration case
    // EXPLICIT: signed DIV of INT_MIN / 1 -> iters = msb(|INT_MIN|) + 1 = 32
    // (the clamp ceiling). For the WORST-CASE 32-iteration divide there is no
    // opportunistic window — the result is pushed to the completion FIFO at
    // L+33 and is DUE at its reserved slot L+34 the moment it appears, so it
    // drains at L+34 exactly (same cycle as the original fixed-latency design).
    // Scoreboard clears @L+34, visible @L+35, dependent issues @L+35:
    // spacing = 3 + ExecLat(DIV=32 iters) = 35.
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
    // DECOUPLED-WRITEBACK DIVIDE (spec §4.6/§4.7). DIV x5 = 10/2: signed DIV
    // uses the dividend magnitude. |10| = 0b1010 -> msb 3; iters = 3 + 1 = 4
    // (divisor ignored). The 4-iteration result is pushed to the completion
    // FIFO at L+5 and, with a SINGLE warp and an otherwise-idle writeback port
    // (the dependent ADD is WAW-stalled), drains OPPORTUNISTICALLY at L+6 — the
    // earliest the FIFO is non-empty, well before the reserved slot L+34. This
    // preserves the early-exit latency, so the WAW dependent-issue spacing is
    // the established 3 + ExecLat(DIV=4 iters) = 3 + 4 = 7, identical to the
    // earlier variable-latency model's observable drain.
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
    // DECOUPLED-WRITEBACK DIVIDE (spec §4.6, §4.3). The serialization lower
    // bound is a function of the FIRST divide's iteration count, so pin it to
    // the worst case. INT_MIN / 1 -> 32 iterations (signed DIV uses the
    // dividend magnitude; |INT_MIN| msb 31 -> 31 + 1 = 32; divisor ignored).
    // The second warp's divide is structurally blocked on the single
    // DivideUnit's COMPUTE slot (current_busy() is compute-only) until the
    // first frees it (~32 iters later — the early-out frees compute when the
    // last quotient bit is emitted, independent of the buffered result's
    // reserved writeback slot), so warp-switching does NOT overlap them.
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

// =============================== Group E =====================================
// Tensor orchestrator (spec sec 4.6.1/2.2/2.5/8). The other four dedicated
// tensor test files (test_tensor_orchestrator.cpp, test_twait_interlock.cpp,
// test_smem_stream_arbitration.cpp, test_tensor_backpressure.cpp) already
// cover the RELATIVE claims from the reference doc's Group E (steady-state
// 16-cycle back-to-back spacing; the TMEMZ-after-TMMA completion+1 identity;
// SMEM ownership releasing at stream end, not completion) via issue-cycle
// deltas that are immune to any frontend-depth offset. The three cases below
// are the reference-trace-style ABSOLUTE-cycle claims that aren't exercised
// elsewhere -- tied to P1's fixed first-issue cycle (3), matching this
// file's Group A/B/D convention.

TEST_CASE("RefTrace E1 (Group E sec 'single TMMA from idle'): TMMA completion "
          "absolute cycle from a clean single-warp launch",
          "[reftrace][tensor]") {
    // T=3 (P1, clean single-warp launch) -> unit-input/accept A=T+2=5 (P2's
    // generic issue->unit-input offset applies to TENSOR identically to
    // every other unit -- TMMA completes operand collection in 1 cycle,
    // sec 4.4) -> SMEM ownership grant condition (SharedMemoryUnit
    // committed-busy false AND an op needs SMEM) true @A (SharedMemoryUnit
    // idle from launch) -> grant visible @A+1=6 (sec 5.7: REGISTERED grant,
    // one cycle to acquire) -> weight-stream start S = (grant-visible
    // cycle)+1 = A+2 = 7 (sec 4.6.1: "streams start the cycle after the
    // grant commits") -> completion = S + 2*array_dim + 1 = S+33 = 40
    // (sec 4.6.1's pinned formula, array_dim=16). FLAGGED (see the
    // reference doc's Ambiguities): the exact accept->grant->stream-start
    // hop count (two registered hops vs. one) is the one link in this
    // chain not pinned to the cycle by spec text alone.
    auto c = tmma_completion_cycle({TMMA_LO(0, 0, 5), TWAIT(), ECALL()}, 1, 0);
    REQUIRE(c.has_value());
    CAPTURE(*c);
    CHECK(*c == 40);
}

TEST_CASE("RefTrace E2 (Group E sec 'TMEMRD: ALU offset-3 plus interlock'): "
          "TMEMRD is an ordinary ALU offset-3 op once the auto-interlock releases",
          "[reftrace][tensor]") {
    auto completion = tmma_completion_cycle({TMMA_LO(0, 0, 5), TMEMRD(10, 5), ECALL()}, 1, 0);
    REQUIRE(completion.has_value());

    PipeRun r(1);
    r.run({TMMA_LO(0, 0, 5), TMEMRD(10, 5), ECALL()});
    const WbRec* rd = r.first(0, 10);
    REQUIRE(rd);
    CAPTURE(*completion, rd->issue_cycle, rd->commit_cycle);

    // Ordinary ALU op once eligible: unit-input -> arbiter is ExecLatency=1
    // cycle (P2), identical to any other ALU op (sec 4.7: "TMEMRD ...
    // retires as an ordinary fixed-latency ALU-path source").
    CHECK(rd->source_unit == ExecUnit::ALU);
    CHECK(rd->commit_cycle - rd->issue_cycle == 1);

    // Auto-interlock: TMEMRD is ineligible while the warp's own
    // outstanding-tensor counter is nonzero (sec 4.3/8), clearing visible
    // the cycle after the TMMA's completion commits (sec 4.6.1's backward
    // decrement wire into the double-buffered scoreboard, sec 8) -- so
    // TMEMRD's scheduler-issue cycle is completion+1, and its stamped
    // issue_cycle (unit-accept) is scheduler_issue+2.
    CHECK(rd->issue_cycle == *completion + 1 + 2);
}

TEST_CASE("RefTrace E3 (Group E sec 'TWAIT consumed at issue'): TWAIT releases "
          "the cycle after the completion that clears the counter, then "
          "issue-consumes same cycle",
          "[reftrace][tensor]") {
    auto completion = tmma_completion_cycle(
        {TMMA_LO(0, 0, 5), TWAIT(), ADDI(20, 0, 99), ECALL()}, 1, 0);
    REQUIRE(completion.has_value());

    PipeRun r(1);
    r.run({TMMA_LO(0, 0, 5), TWAIT(), ADDI(20, 0, 99), ECALL()});
    const WbRec* after = r.first(0, 20);
    REQUIRE(after);
    CAPTURE(*completion, after->issue_cycle);

    // TWAIT is issue-consumed (a functional no-op, sec 2.5/4.3): it becomes
    // eligible at completion+1 (registered scoreboard read -- the same
    // completion+1 identity used throughout the dedicated tensor test
    // files' twait_release_cycle helper) and issues that same cycle,
    // immediately advancing the PC with no dispatch output. The next
    // (independent) instruction issues the following cycle, completion+2,
    // whose stamped issue_cycle (unit-accept, 2-operand ALU op) is
    // scheduler_issue+2 = completion+4.
    CHECK(after->issue_cycle == *completion + 4);
}
