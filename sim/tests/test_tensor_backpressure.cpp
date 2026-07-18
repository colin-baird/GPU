// Integration tests for the tensor orchestrator FIFO's occupancy accounting
// (backpressure), driven end-to-end through the full TimingModel.
//
// Spec oracles:
//   * gpu_architectural_spec.md sec 4.3 ("Tensor-FIFO occupancy accounting
//     (WAIT_TENSOR_FIFO_FULL)" -- a direct clone of the LDST FIFO-occupancy
//     gate: the scheduler blocks issue of a TMMA/TMEMLD/TMEMZ that would
//     overflow tensor_fifo_depth, counted from ISSUE (not from when the op
//     physically lands in the FIFO) -- "this event-driven accounting
//     subsumes the issue->FIFO travel window").
//   * gpu_architectural_spec.md sec 3 (tensor_fifo_depth: "Depth of the
//     single FIFO holding all in-flight TMMA/TMEMLD/TMEMZ ops across ALL
//     warps" -- a pooled, not per-warp, resource).
//   * sim/src/timing/tensor_unit.cpp's accept(): "assert(fifo_.current_size()
//     + fifo_.pushes_staged() < fifo_depth_ ...)" -- the hard proof-by-crash
//     that the scheduler's gate must never let more than depth ops reach the
//     unit; exercised directly by the depth=1 back-to-back-issue test below.
//
// See test_tensor_orchestrator.cpp's file header for the observability notes
// (no direct Scoreboard/TensorUnit access through TimingModel; Stats +
// per-cycle WarpRestReason snapshots are the available instruments).

#include "catch.hpp"
#include "gpu_sim/config.h"
#include "gpu_sim/functional/functional_model.h"
#include "gpu_sim/isa.h"
#include "gpu_sim/stats.h"
#include "gpu_sim/timing/timing_model.h"

#include <array>
#include <cstdint>
#include <optional>
#include <vector>

using namespace gpu_sim;

namespace {

uint32_t i_type(int32_t imm, uint32_t rs1, uint32_t funct3,
                uint32_t rd, uint32_t opcode) {
    return (static_cast<uint32_t>(imm & 0xFFF) << 20) | (rs1 << 15) |
           (funct3 << 12) | (rd << 7) | opcode;
}
uint32_t b_type(int32_t imm, uint32_t rs2, uint32_t rs1,
                uint32_t funct3, uint32_t opcode) {
    uint32_t bit12 = (imm >> 12) & 1;
    uint32_t bit11 = (imm >> 11) & 1;
    uint32_t bits10_5 = (imm >> 5) & 0x3F;
    uint32_t bits4_1 = (imm >> 1) & 0xF;
    return (bit12 << 31) | (bits10_5 << 25) | (rs2 << 20) | (rs1 << 15) |
           (funct3 << 12) | (bits4_1 << 8) | (bit11 << 7) | opcode;
}
uint32_t ADDI(uint32_t rd, uint32_t rs1, int32_t imm) {
    return i_type(imm, rs1, isa::FUNCT3_ADD_SUB, rd, isa::OP_ALU_I);
}
uint32_t BNE(uint32_t rs1, uint32_t rs2, int32_t offset) {
    return b_type(offset, rs2, rs1, isa::FUNCT3_BNE, isa::OP_BRANCH);
}
uint32_t ECALL() {
    return i_type(0, 0, 0, 0, isa::OP_SYSTEM);
}
uint32_t CSRRS_FROM_X0(uint32_t rd, uint16_t csr) {
    return (static_cast<uint32_t>(csr) << 20) | (0 << 15) |
           (isa::FUNCT3_CSRRS << 12) | (rd << 7) | isa::OP_SYSTEM;
}
uint32_t TMMA_LO(uint32_t b_base_field, uint32_t a_base, int32_t tmem_row) {
    return i_type(tmem_row, a_base, isa::FUNCT3_TMMA_LO, b_base_field, isa::OP_TENSOR);
}
uint32_t TWAIT() {
    return i_type(0, 0, isa::FUNCT3_TWAIT, 0, isa::OP_TENSOR);
}

struct TensorFixture {
    SimConfig config;
    FunctionalModel model;
    Stats stats;

    explicit TensorFixture(uint32_t num_warps, uint32_t fifo_depth)
        : config(), model(config) {
        config.num_warps = num_warps;
        config.start_pc = 0;
        config.instruction_buffer_depth = 3;
        config.tensor_fifo_depth = fifo_depth;
        model = FunctionalModel(config);
    }

    void load_program(const std::vector<uint32_t>& instructions) {
        for (size_t i = 0; i < instructions.size(); ++i) {
            model.instruction_memory().write(static_cast<uint32_t>(i), instructions[i]);
        }
        model.init_kernel(config);
    }
};

struct CycleRecord {
    uint64_t cycle = 0;
    std::array<WarpRestReason, MAX_WARPS> rest_reason{};
    std::array<uint32_t, MAX_WARPS> pc{};
};

struct RunResult {
    std::vector<CycleRecord> history;
    bool completed = false;
};

RunResult run_and_record(SimConfig& config, FunctionalModel& model, Stats& stats,
                          uint64_t max_cycles) {
    TimingModel timing(config, model, stats);
    RunResult result;
    for (;;) {
        bool cont = timing.tick();
        CycleRecord rec;
        rec.cycle = timing.cycle_count();
        if (const auto& snap = timing.current_cycle_snapshot()) {
            for (uint32_t w = 0; w < config.num_warps; ++w) {
                rec.rest_reason[w] = snap->warps[w].rest_reason;
                rec.pc[w] = snap->warps[w].pc;
            }
        }
        result.history.push_back(rec);
        if (!cont) {
            result.completed = true;
            break;
        }
        if (rec.cycle >= max_cycles) break;
    }
    return result;
}

uint64_t count_cycles_with_reason(const RunResult& r, uint32_t warp, WarpRestReason reason) {
    uint64_t n = 0;
    for (const auto& rec : r.history) {
        if (rec.rest_reason[warp] == reason) ++n;
    }
    return n;
}

// The warp's own architectural (issue) PC on the FIRST cycle it is observed
// blocked with the given rest_reason -- i.e. the address of the specific
// instruction currently stuck at issue.
//
// This is the PC-based instrument used throughout this file to pin down
// EXACTLY which instruction a stall gate is blocking, replacing an earlier
// (broken) attempt to count OPERAND_COLLECT+TENSOR trace-snapshot events:
// with the uniform single-cycle operand-collector gather (spec sec 4.3/4.4),
// an accepted op produces its output in the SAME evaluate() that accepts it,
// so the collector's busy_ flag never carries a committed-true value across
// a tick boundary -- OPERAND_COLLECT literally never appears in a
// post-commit snapshot, confirmed by cycle-by-cycle trace dumps while
// developing this file. The per-warp architectural pc_ has no such gap: it
// only advances on a genuinely successful issue, so reading it while the
// warp sits at a named rest_reason reliably identifies the blocked
// instruction by address.
std::optional<uint32_t> pc_at_first_reason(const RunResult& r, uint32_t warp,
                                            WarpRestReason reason) {
    for (const auto& rec : r.history) {
        if (rec.rest_reason[warp] == reason) return rec.pc[warp];
    }
    return std::nullopt;
}

}  // namespace

// ---------------------------------------------------------------------------
// Claim: with tensor_fifo_depth=2, a warp chaining 4 TMMAs back-to-back is
// blocked at issue starting with its 3rd TMMA (WAIT_TENSOR_FIFO_FULL,
// tensor_fifo_full_stall_cycles > 0) -- the first 2 fit, the 3rd cannot
// until one of the first two completes and frees a slot.
//
// Positive/negative pairing: a second run with the SAME kernel but a large
// (default) fifo_depth must show ZERO tensor_fifo_full_stall_cycles --
// proving the stall in the depth=2 run is attributable to the small depth,
// not some unrelated gate (a broken test that always stalls, or never
// stalls, would fail one side of this pair).
// ---------------------------------------------------------------------------
TEST_CASE("TensorBackpressure: 4 chained TMMAs stall at issue starting with the 3rd "
          "when tensor_fifo_depth=2",
          "[integration][tensor]") {
    std::vector<uint32_t> program = {
        TMMA_LO(0, 0, 0),
        TMMA_LO(0, 0, 1),
        TMMA_LO(0, 0, 2),
        TMMA_LO(0, 0, 3),
        TWAIT(),
        ECALL(),
    };

    TensorFixture narrow(1, /*fifo_depth=*/2);
    narrow.load_program(program);
    RunResult rNarrow = run_and_record(narrow.config, narrow.model, narrow.stats, 5000);
    REQUIRE(rNarrow.completed);
    REQUIRE(narrow.stats.tensor_fifo_full_stall_cycles > 0);
    REQUIRE(narrow.stats.tensor_mma_count == 4);

    // Precisely which instruction is blocked: the warp's own architectural
    // PC, read on the first cycle it shows WAIT_TENSOR_FIFO_FULL, must be
    // the 3RD TMMA's address (program index 2, byte offset 8) -- proving
    // the first two issued cleanly and the gate trips starting exactly with
    // the 3rd attempt, not the 1st or 2nd.
    auto first_stall_pc = pc_at_first_reason(rNarrow, 0, WarpRestReason::WAIT_TENSOR_FIFO_FULL);
    REQUIRE(first_stall_pc.has_value());
    REQUIRE(*first_stall_pc == 2 * 4);

    TensorFixture wide(1, /*fifo_depth=*/16);  // default depth: never contends
    wide.load_program(program);
    RunResult rWide = run_and_record(wide.config, wide.model, wide.stats, 5000);
    REQUIRE(rWide.completed);
    REQUIRE(wide.stats.tensor_fifo_full_stall_cycles == 0);
    REQUIRE(wide.stats.tensor_mma_count == 4);
}

// ---------------------------------------------------------------------------
// Claim: tensor_fifo_depth is a POOLED resource shared across all warps
// (spec sec 3: "Depth of the single FIFO holding all in-flight ... ops
// ACROSS ALL WARPS"), not a per-warp quota.
//
// Warp 0 is given 3 chained TMMAs (enough to fill and then contend for a
// depth-2 FIFO all on its own); warp 1 is delayed behind a block of ADDIs so
// its own single TMMA attempt reliably lands well after warp 0 has already
// claimed both FIFO slots. If depth were mistakenly enforced per-warp (each
// warp gets its own budget of 2), warp 1's lone TMMA would never stall.
// Observing WAIT_TENSOR_FIFO_FULL on warp 1 -- a warp that only ever issues
// ONE tensor op -- is only possible if the resource is shared.
// ---------------------------------------------------------------------------
TEST_CASE("TensorBackpressure: tensor_fifo_depth is pooled across warps, not "
          "per-warp",
          "[integration][tensor]") {
    constexpr int kDelayInstrs = 6;
    TensorFixture f(2, /*fifo_depth=*/2);

    std::vector<uint32_t> prog;
    prog.push_back(CSRRS_FROM_X0(6, isa::CSR_WARP_ID));  // 0x00
    prog.push_back(BNE(6, 0, 0));                        // 0x04 (patched below)
    // warp 0 block: 3 chained TMMAs (fills the depth-2 FIFO and then some).
    prog.push_back(TMMA_LO(0, 0, 0));
    prog.push_back(TMMA_LO(0, 0, 1));
    prog.push_back(TMMA_LO(0, 0, 2));
    prog.push_back(TWAIT());
    prog.push_back(ECALL());
    const size_t warp1_block_start = prog.size();
    prog[1] = BNE(6, 0, static_cast<int32_t>((warp1_block_start - 1) * 4));
    // warp 1 block: burn a few cycles, then attempt ONE TMMA into the
    // already-contended FIFO.
    for (int i = 0; i < kDelayInstrs; ++i) prog.push_back(ADDI(5, 5, 1));
    prog.push_back(TMMA_LO(0, 0, 8));
    prog.push_back(TWAIT());
    prog.push_back(ECALL());

    f.load_program(prog);
    RunResult r = run_and_record(f.config, f.model, f.stats, 5000);
    REQUIRE(r.completed);

    REQUIRE(f.stats.tensor_fifo_full_stall_cycles > 0);
    // Warp 0's own 3rd TMMA stalls (same mechanism as the single-warp test).
    REQUIRE(count_cycles_with_reason(r, 0, WarpRestReason::WAIT_TENSOR_FIFO_FULL) > 0);
    // The load-bearing assertion: warp 1's SOLE TMMA attempt also stalls,
    // purely because warp 0's ops already occupy the shared FIFO.
    REQUIRE(count_cycles_with_reason(r, 1, WarpRestReason::WAIT_TENSOR_FIFO_FULL) > 0);

    REQUIRE(f.stats.tensor_mma_count == 4);  // 3 (warp0) + 1 (warp1)
}

// ---------------------------------------------------------------------------
// Claim: the scheduler's in-flight accounting covers the issue->FIFO-push
// "travel window" -- an op counts as in-flight from the moment it ISSUES,
// not from when it physically lands in TensorUnit's FIFO one cycle later
// (spec sec 4.3: "This event-driven accounting subsumes the issue->FIFO
// travel window -- there is no separate countdown").
//
// With tensor_fifo_depth=1 and two TMMAs issued back-to-back (no
// intervening instruction), a naive gate that checked ONLY the FIFO's
// already-landed size (rather than issued-but-not-yet-pushed count) would
// let the second TMMA through before the first has registered in the FIFO,
// and TensorUnit::accept()'s overflow assert
// (fifo_.current_size() + fifo_.pushes_staged() < fifo_depth_) would abort
// the process in a debug build. This test's primary value is simply
// EXERCISING that tight back-to-back-issue timing under depth=1 without
// crashing; the stall-cycle and completion-count checks are corroborating
// evidence that the gate actually engaged rather than silently no-op'ing.
// ---------------------------------------------------------------------------
TEST_CASE("TensorBackpressure: back-to-back issue under tensor_fifo_depth=1 does not "
          "overflow the FIFO (issue-to-accept travel window)",
          "[integration][tensor]") {
    TensorFixture f(1, /*fifo_depth=*/1);
    f.load_program({
        TMMA_LO(0, 0, 0),
        TMMA_LO(0, 0, 1),  // issued the very next cycle -- no data hazard to space them
        TWAIT(),
        ECALL(),
    });

    RunResult r = run_and_record(f.config, f.model, f.stats, 5000);
    REQUIRE(r.completed);  // did not crash and did not deadlock
    REQUIRE(f.stats.tensor_fifo_full_stall_cycles > 0);
    REQUIRE(f.stats.tensor_mma_count == 2);
}

// ---------------------------------------------------------------------------
// Claim: backpressure is temporary, not a deadlock -- once the FIFO drains,
// a previously-stalled issue proceeds and the program runs to completion.
// Six chained TMMAs under a depth-2 FIFO forces several rounds of
// fill-drain-refill.
// ---------------------------------------------------------------------------
TEST_CASE("TensorBackpressure: repeated fill/drain cycles still reach completion",
          "[integration][tensor]") {
    constexpr int kNumTmma = 6;
    TensorFixture f(1, /*fifo_depth=*/2);

    std::vector<uint32_t> program;
    for (int i = 0; i < kNumTmma; ++i) program.push_back(TMMA_LO(0, 0, i));
    program.push_back(TWAIT());
    program.push_back(ECALL());
    f.load_program(program);

    RunResult r = run_and_record(f.config, f.model, f.stats, 20000);
    REQUIRE(r.completed);
    REQUIRE(f.stats.tensor_mma_count == kNumTmma);
    REQUIRE(f.stats.tensor_fifo_full_stall_cycles > 0);
}
