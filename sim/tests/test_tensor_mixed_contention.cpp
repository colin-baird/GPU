// Stress/invariant test: every execution-unit class active simultaneously
// across 8 warps for thousands of cycles, adversarial against
// gpu_architectural_spec.md sec 4.6.1 (tensor orchestrator), sec 4.3
// (tensor-FIFO occupancy accounting), sec 4.7 (writeback arbitration), and
// sec 5.7 (tensor-streamer SMEM ownership).
//
// This is a contention-storm test, not a single-claim timing test: the
// assertions are GLOBAL INVARIANTS sampled/derived across the whole run,
// plus end-state correctness for every role. The point is that nothing
// silently breaks (a lost tensor completion, a doubled decrement, an
// overflowed FIFO, a corrupted load/store) when six execution-unit classes
// are all pounding on shared resources (the tensor orchestrator FIFO, the
// SMEM scratchpad port, the L1 cache/MSHRs, the GPRF writeback port) at
// once. The Debug build's internal asserts (tensor-FIFO bound,
// gather-buffer claim bookkeeping, divide completion-FIFO bound) are a
// second, independent line of defense this test exercises: a violated
// invariant that this file's own REQUIREs might miss would very plausibly
// trip one of those asserts instead, aborting the run.
//
// Roles (warp_id -> role), warp-id dispatched from a single shared program:
//   0, 1, 7  TMMA producer/consumer: chain TMMAs into a warp-private TMEM
//            row from a warp-private SMEM tile, TWAIT-drain, TMEMRD the
//            result, store to a warp-private global region.
//   2        DIVIDE hammer: back-to-back DIV/REM into the same registers
//            (variable-latency compute, reserved worst-case writeback slot).
//   3        TLOOKUP hammer: back-to-back table reads (pipelined dual-port
//            BRAM, bypasses the data cache).
//   4        Global load/store round-trip: store-then-load-back a growing
//            counter into a dense private region (cache hits after the
//            first line, straightforward gather-buffer traffic).
//   5        Global load/store, scattered: per-lane (lane_id-indexed)
//            addresses striding far enough apart that each iteration is a
//            genuine multi-line coalescer/gather-buffer workout.
//   6        SHLD/SHST traffic: a private SMEM region hammered with
//            store-then-load-back, contending with the tensor producer
//            warps' orchestrator-streamer SMEM ownership (sec 5.7).
//
// BARRIER is deliberately NOT used: it is an all-resident-warp rendezvous,
// and with 8 asymmetric roles finishing at very different natural rates
// (TMMA chains run for ~thousands of cycles; DIV/TLOOKUP/LDST loops are much
// shorter), forcing every warp through a single barrier would require
// hand-tuning iteration counts to land on an exact simultaneous arrival --
// fragile and orthogonal to this file's actual target (contention-storm
// invariants, not barrier semantics, which sec 4.9 and
// test_barrier_integration.cpp already cover). The spec explicitly frames
// BARRIER participation here as conditional ("if you use one"); this file
// opts out for that reason.
//
// TMEMLD/TMEMZ are also deliberately NOT used here (unlike a first draft):
// this file's tensor completion signal is Stats::tensor_mma_count, which
// only counts TMMA completions (see the observability note below) --
// keeping every TENSOR-routed op a TMMA keeps that counter an EXACT,
// complete account of total tensor completions for the whole run, not just
// a lower bound. TMEMZ/TMEMLD's own ordering/bubble semantics already have
// dedicated coverage in test_tensor_orchestrator.cpp.
//
// ---------------------------------------------------------------------------
// Observability (see test_tensor_orchestrator.cpp's file header for the
// full discussion of what TimingModel does and does not expose):
//   * Stats::tensor_mma_count -- incremented once per completed TMMA. Since
//     every tensor op in this file's program is a TMMA, this is a complete,
//     exact account of total tensor completions, and its per-tick delta
//     (0 or 1) is the per-tick decrement signal for the
//     at-most-one-completion-per-cycle invariant.
//   * Stats::tensor_fifo_occupancy_histogram -- a 17-bucket histogram
//     sampled once per non-frozen TensorUnit::commit() with the COMMITTED
//     FIFO size that cycle. This is the best available proxy for "the sum
//     of all warps' outstanding-tensor counters is bounded by
//     tensor_fifo_depth" (the Scoreboard's own per-warp counters are not
//     reachable through TimingModel): if any cycle's occupancy ever
//     exceeded tensor_fifo_depth, that cycle's bucket index would land
//     beyond `tensor_fifo_depth` in the histogram. Asserting every bucket
//     past that index stayed at 0 for the ENTIRE run is a strictly stronger
//     check than manual per-tick sampling would give from outside (it is
//     the real accumulated hardware-side stat, not a snapshot this test
//     reconstructs).
// ---------------------------------------------------------------------------

#include "catch.hpp"
#include "gpu_sim/config.h"
#include "gpu_sim/functional/functional_model.h"
#include "gpu_sim/isa.h"
#include "gpu_sim/stats.h"
#include "gpu_sim/timing/timing_model.h"

#include <cstdint>
#include <vector>

using namespace gpu_sim;

namespace {

// ---- raw encoders ----------------------------------------------------------
uint32_t i_type(int32_t imm, uint32_t rs1, uint32_t funct3, uint32_t rd, uint32_t opcode) {
    return (static_cast<uint32_t>(imm & 0xFFF) << 20) | (rs1 << 15) |
           (funct3 << 12) | (rd << 7) | opcode;
}
uint32_t r_type(uint32_t funct7, uint32_t rs2, uint32_t rs1, uint32_t funct3,
                uint32_t rd, uint32_t opcode) {
    return (funct7 << 25) | (rs2 << 20) | (rs1 << 15) | (funct3 << 12) | (rd << 7) | opcode;
}
uint32_t s_type(int32_t imm, uint32_t rs2, uint32_t rs1, uint32_t funct3, uint32_t opcode) {
    uint32_t imm_hi = (imm >> 5) & 0x7F;
    uint32_t imm_lo = imm & 0x1F;
    return (imm_hi << 25) | (rs2 << 20) | (rs1 << 15) | (funct3 << 12) | (imm_lo << 7) | opcode;
}
uint32_t b_type(int32_t imm, uint32_t rs2, uint32_t rs1, uint32_t funct3, uint32_t opcode) {
    uint32_t bit12 = (imm >> 12) & 1;
    uint32_t bit11 = (imm >> 11) & 1;
    uint32_t bits10_5 = (imm >> 5) & 0x3F;
    uint32_t bits4_1 = (imm >> 1) & 0xF;
    return (bit12 << 31) | (bits10_5 << 25) | (rs2 << 20) | (rs1 << 15) |
           (funct3 << 12) | (bits4_1 << 8) | (bit11 << 7) | opcode;
}
uint32_t u_type(uint32_t imm20, uint32_t rd, uint32_t opcode) {
    return (imm20 << 12) | (rd << 7) | opcode;
}

// ---- convenience encoders ---------------------------------------------------
uint32_t ADDI(uint32_t rd, uint32_t rs1, int32_t imm) {
    return i_type(imm, rs1, isa::FUNCT3_ADD_SUB, rd, isa::OP_ALU_I);
}
uint32_t ADD(uint32_t rd, uint32_t rs1, uint32_t rs2) {
    return r_type(isa::FUNCT7_BASE, rs2, rs1, isa::FUNCT3_ADD_SUB, rd, isa::OP_ALU_R);
}
uint32_t MUL(uint32_t rd, uint32_t rs1, uint32_t rs2) {
    return r_type(isa::FUNCT7_MULDIV, rs2, rs1, isa::FUNCT3_MUL, rd, isa::OP_ALU_R);
}
uint32_t DIV(uint32_t rd, uint32_t rs1, uint32_t rs2) {
    return r_type(isa::FUNCT7_MULDIV, rs2, rs1, isa::FUNCT3_DIV, rd, isa::OP_ALU_R);
}
uint32_t REM(uint32_t rd, uint32_t rs1, uint32_t rs2) {
    return r_type(isa::FUNCT7_MULDIV, rs2, rs1, isa::FUNCT3_REM, rd, isa::OP_ALU_R);
}
uint32_t LW(uint32_t rd, uint32_t rs1, int32_t imm) {
    return i_type(imm, rs1, isa::FUNCT3_LW, rd, isa::OP_LOAD);
}
uint32_t SW(uint32_t rs2, uint32_t rs1, int32_t imm) {
    return s_type(imm, rs2, rs1, isa::FUNCT3_SW, isa::OP_STORE);
}
uint32_t SHLD(uint32_t rd, uint32_t rs1, int32_t imm) {
    return i_type(imm, rs1, isa::FUNCT3_SHW, rd, isa::OP_SHLD);
}
uint32_t SHST(uint32_t rs2, uint32_t rs1, int32_t imm) {
    return s_type(imm, rs2, rs1, isa::FUNCT3_SHW, isa::OP_SHST);
}
uint32_t TLOOKUP(uint32_t rd, uint32_t rs1, int32_t imm) {
    return i_type(imm, rs1, 0, rd, isa::OP_TLOOKUP);
}
uint32_t BEQ(uint32_t rs1, uint32_t rs2, int32_t offset) {
    return b_type(offset, rs2, rs1, isa::FUNCT3_BEQ, isa::OP_BRANCH);
}
uint32_t BNE(uint32_t rs1, uint32_t rs2, int32_t offset) {
    return b_type(offset, rs2, rs1, isa::FUNCT3_BNE, isa::OP_BRANCH);
}
uint32_t LUI(uint32_t rd, uint32_t imm20) {
    return u_type(imm20, rd, isa::OP_LUI);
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
uint32_t TMEMRD(uint32_t rd, int32_t tmem_row) {
    return i_type(tmem_row, 0, isa::FUNCT3_TMEMRD, rd, isa::OP_TENSOR);
}
uint32_t TWAIT() {
    return i_type(0, 0, isa::FUNCT3_TWAIT, 0, isa::OP_TENSOR);
}

// Emits a constant load into `rd`. Every constant this file uses is either
// within ADDI's +-2047 range or an exact multiple of 4096 (a bare LUI) --
// both forms used here, chosen by the caller's fixed constants (no general
// LUI+ADDI combining needed).
void emit_const(std::vector<uint32_t>& out, uint32_t rd, int32_t value) {
    if (value >= -2048 && value <= 2047) {
        out.push_back(ADDI(rd, 0, value));
    } else {
        REQUIRE((value % 4096) == 0);
        out.push_back(LUI(rd, static_cast<uint32_t>(value) >> 12));
    }
}

// General 32-bit constant load (standard LUI+ADDI combining, rounding the
// upper 20 bits so the low-12-bit ADDI's sign extension composes correctly
// for ANY 32-bit pattern). Needed for the tile fill words below, which are
// not small and not 4096-aligned.
void emit_const32(std::vector<uint32_t>& out, uint32_t rd, uint32_t value) {
    uint32_t upper = (value + 0x800u) >> 12;
    int32_t lower = static_cast<int32_t>(value - (upper << 12));
    out.push_back(LUI(rd, upper & 0xFFFFFu));
    if (lower != 0) {
        out.push_back(ADDI(rd, rd, lower));
    }
}

size_t append_block(std::vector<uint32_t>& prog, const std::vector<uint32_t>& block) {
    size_t start = prog.size();
    prog.insert(prog.end(), block.begin(), block.end());
    // Absorb fetch-ahead speculative overrun into the next block's live
    // words (see test_tensor_orchestrator.cpp / test_twait_interlock.cpp's
    // padding-note comments): instruction_buffer_depth=3 means fetch can run
    // a few instructions ahead of issue, and a couple of those can still be
    // ISSUED before a warp's ECALL-triggered deactivation fully takes hold.
    // Six harmless ADDIs (> depth) between every pair of blocks guarantees
    // any such overrun lands on a no-op, never on a live TENSOR/DIV/SHST
    // word belonging to the next warp's role.
    for (int i = 0; i < 6; ++i) prog.push_back(ADDI(29, 29, 1));
    return start;
}

// TMMA producer/consumer role: A is constant 2, B is constant 3 across the
// whole 16x16 tile (a uniform tile keeps the SMEM staging loop trivial: 64
// words of the same value covers 256 bytes = 16x16 int8 elements). Per-TMMA
// LO-half contribution = sum_{k=0}^{15} A*B = 16*2*3 = 96 (dense, not just
// the diagonal used in the other tensor test files). Staged via a REAL SHST
// loop (not a C++ direct-write shortcut) -- the "copy the staging idiom ...
// in simplified form" ask -- so this role also contributes genuine SHST
// traffic before its TMMA chain starts. SHST is WORD-granular (sec 5.7:
// "Word-only, 4-byte aligned"), but TMMA reads SMEM at BYTE granularity
// (packed INT8 elements, sec 2.2) -- each staged word must therefore have
// the desired int8 value repeated in all four byte lanes (0x02020202 /
// 0x03030303), not the numeric value 2 / 3 itself (which would leave 3 of
// every 4 tile bytes zero).
std::vector<uint32_t> make_tensor_producer_block(int32_t a_base, int32_t b_base,
                                                  int32_t tmem_row, int32_t iters,
                                                  int32_t result_base) {
    constexpr uint32_t kAFillWord = 0x02020202u;  // every byte = int8 value 2
    constexpr uint32_t kBFillWord = 0x03030303u;  // every byte = int8 value 3
    std::vector<uint32_t> b;
    // Stage A tile: 64 words of kAFillWord at a_base.
    emit_const(b, 1, a_base);
    emit_const32(b, 9, kAFillWord);
    b.push_back(ADDI(21, 0, 64));
    size_t stageA = b.size();
    b.push_back(SHST(9, 1, 0));
    b.push_back(ADDI(1, 1, 4));
    b.push_back(ADDI(21, 21, -1));
    size_t bneA = b.size();
    b.push_back(0);
    b[bneA] = BNE(21, 0, static_cast<int32_t>((static_cast<int64_t>(stageA) -
                                                 static_cast<int64_t>(bneA)) * 4));
    // Stage B tile: 64 words of kBFillWord at b_base.
    emit_const(b, 2, b_base);
    emit_const32(b, 9, kBFillWord);
    b.push_back(ADDI(21, 0, 64));
    size_t stageB = b.size();
    b.push_back(SHST(9, 2, 0));
    b.push_back(ADDI(2, 2, 4));
    b.push_back(ADDI(21, 21, -1));
    size_t bneB = b.size();
    b.push_back(0);
    b[bneB] = BNE(21, 0, static_cast<int32_t>((static_cast<int64_t>(stageB) -
                                                 static_cast<int64_t>(bneB)) * 4));
    // Restore x1/x2 to the tile bases (the staging loops walked them
    // forward) before the TMMA loop, which needs the ORIGINAL bases.
    emit_const(b, 1, a_base);
    emit_const(b, 2, b_base);
    b.push_back(ADDI(20, 0, iters));
    size_t loop_start = b.size();
    b.push_back(TMMA_LO(2, 1, tmem_row));
    b.push_back(ADDI(20, 20, -1));
    size_t bne_idx = b.size();
    b.push_back(0);
    b[bne_idx] = BNE(20, 0, static_cast<int32_t>((static_cast<int64_t>(loop_start) -
                                                    static_cast<int64_t>(bne_idx)) * 4));
    b.push_back(TWAIT());
    b.push_back(TMEMRD(10, tmem_row));
    emit_const(b, 3, result_base);
    b.push_back(CSRRS_FROM_X0(7, isa::CSR_LANE_ID));
    b.push_back(ADDI(9, 0, 4));
    b.push_back(MUL(8, 7, 9));
    b.push_back(ADD(3, 3, 8));
    b.push_back(SW(10, 3, 0));
    b.push_back(ECALL());
    return b;
}

// DIVIDE hammer: back-to-back DIV/REM on the SAME constant operands (a
// structural/throughput workout on the compute-slot + completion-FIFO +
// reserved-writeback-slot machinery, sec 4.6) with a trivially hand-checked
// result (1000 / 7 = 142 remainder 6).
std::vector<uint32_t> make_div_block(int32_t iters, int32_t result_base) {
    std::vector<uint32_t> b;
    b.push_back(ADDI(5, 0, 1000));
    b.push_back(ADDI(6, 0, 7));
    b.push_back(ADDI(20, 0, iters));
    size_t loop_start = b.size();
    b.push_back(DIV(7, 5, 6));
    b.push_back(REM(8, 5, 6));
    b.push_back(ADDI(20, 20, -1));
    size_t bne_idx = b.size();
    b.push_back(0);
    b[bne_idx] = BNE(20, 0, static_cast<int32_t>((static_cast<int64_t>(loop_start) -
                                                    static_cast<int64_t>(bne_idx)) * 4));
    emit_const(b, 3, result_base);
    b.push_back(SW(7, 3, 0));
    b.push_back(SW(8, 3, 4));
    b.push_back(ECALL());
    return b;
}

// TLOOKUP hammer: repeated table reads at a fixed index (pipelined dual-port
// BRAM, sec 4.6/9.2). The staged table value is a distinctive constant.
std::vector<uint32_t> make_tlookup_block(int32_t iters, int32_t table_index,
                                          int32_t result_base) {
    std::vector<uint32_t> b;
    b.push_back(ADDI(5, 0, table_index));
    b.push_back(ADDI(20, 0, iters));
    size_t loop_start = b.size();
    b.push_back(TLOOKUP(6, 5, 0));
    b.push_back(ADDI(20, 20, -1));
    size_t bne_idx = b.size();
    b.push_back(0);
    b[bne_idx] = BNE(20, 0, static_cast<int32_t>((static_cast<int64_t>(loop_start) -
                                                    static_cast<int64_t>(bne_idx)) * 4));
    emit_const(b, 3, result_base);
    b.push_back(SW(6, 3, 0));
    b.push_back(ECALL());
    return b;
}

// Dense global load/store round trip: store a growing counter, read it
// straight back (load-use RAW), advance one word. All 32 lanes access the
// SAME address each iteration (uniform x1) -- a fully coalesced access, so
// this is a fast steady stream of gather-buffer traffic (compulsory miss on
// the first line, hits after).
std::vector<uint32_t> make_ls_roundtrip_block(int32_t base, int32_t iters) {
    std::vector<uint32_t> b;
    emit_const(b, 1, base);
    b.push_back(ADDI(20, 0, iters));
    b.push_back(ADDI(21, 0, 0));
    size_t loop_start = b.size();
    b.push_back(SW(21, 1, 0));
    b.push_back(LW(9, 1, 0));
    b.push_back(ADDI(21, 21, 1));
    b.push_back(ADDI(1, 1, 4));
    b.push_back(ADDI(20, 20, -1));
    size_t bne_idx = b.size();
    b.push_back(0);
    b[bne_idx] = BNE(20, 0, static_cast<int32_t>((static_cast<int64_t>(loop_start) -
                                                    static_cast<int64_t>(bne_idx)) * 4));
    b.push_back(ECALL());
    return b;
}

// Scattered global load/store: per-lane distinct addresses (lane_id *
// lane_stride), advancing by iter_stride each iteration -- forces the
// coalescer into its worst-case multi-line-request path every iteration
// (a genuine stress on the coalescing unit + MSHRs + gather buffer, not
// just a single-line fast path).
std::vector<uint32_t> make_ls_scattered_block(int32_t base, int32_t iters,
                                               int32_t lane_stride, int32_t iter_stride) {
    std::vector<uint32_t> b;
    emit_const(b, 1, base);
    b.push_back(CSRRS_FROM_X0(7, isa::CSR_LANE_ID));
    b.push_back(ADDI(9, 0, lane_stride));
    b.push_back(MUL(8, 7, 9));
    b.push_back(ADD(1, 1, 8));
    b.push_back(ADDI(20, 0, iters));
    b.push_back(ADDI(21, 0, 0));
    size_t loop_start = b.size();
    b.push_back(SW(21, 1, 0));
    b.push_back(LW(22, 1, 0));
    b.push_back(ADDI(21, 21, 1));
    b.push_back(ADDI(1, 1, iter_stride));
    b.push_back(ADDI(20, 20, -1));
    size_t bne_idx = b.size();
    b.push_back(0);
    b[bne_idx] = BNE(20, 0, static_cast<int32_t>((static_cast<int64_t>(loop_start) -
                                                    static_cast<int64_t>(bne_idx)) * 4));
    b.push_back(ECALL());
    return b;
}

// SHLD/SHST traffic: store-then-load-back a growing counter into a private
// SMEM region -- contends with the tensor producer warps' orchestrator
// streamer for exclusive SMEM ownership (sec 5.7).
std::vector<uint32_t> make_shtraffic_block(int32_t base, int32_t iters) {
    std::vector<uint32_t> b;
    emit_const(b, 1, base);
    b.push_back(ADDI(20, 0, iters));
    b.push_back(ADDI(21, 0, 0));
    size_t loop_start = b.size();
    b.push_back(SHST(21, 1, 0));
    b.push_back(SHLD(22, 1, 0));
    b.push_back(ADDI(21, 21, 1));
    b.push_back(ADDI(1, 1, 4));
    b.push_back(ADDI(20, 20, -1));
    size_t bne_idx = b.size();
    b.push_back(0);
    b[bne_idx] = BNE(20, 0, static_cast<int32_t>((static_cast<int64_t>(loop_start) -
                                                    static_cast<int64_t>(bne_idx)) * 4));
    b.push_back(ECALL());
    return b;
}

struct CycleRecord {
    uint64_t cycle = 0;
    uint64_t tensor_mma_count = 0;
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
        rec.tensor_mma_count = stats.tensor_mma_count;
        result.history.push_back(rec);
        if (!cont) {
            result.completed = true;
            break;
        }
        if (rec.cycle >= max_cycles) break;
    }
    return result;
}

// Iteration counts, shared by both tensor_fifo_depth SECTIONS.
constexpr int32_t kTmmaIters0 = 40;
constexpr int32_t kTmmaIters1 = 40;
constexpr int32_t kTmmaIters7 = 30;
constexpr int32_t kDivIters = 60;
constexpr int32_t kTlookupIters = 60;
constexpr int32_t kLs4Iters = 40;
constexpr int32_t kLs5Iters = 10;
constexpr int32_t kShIters = 40;
constexpr int32_t kLs5LaneStride = 32;
constexpr int32_t kLs5IterStride = 2040;
constexpr int32_t kTlookupIndex = 12;
constexpr uint32_t kTlookupValue = 4242;

// SMEM layout (bytes; budget shared_mem_size_words=8192 -> 32768 bytes).
constexpr int32_t kSmemA0 = 0, kSmemB0 = 512;
constexpr int32_t kSmemA1 = 1024, kSmemB1 = 1536;
constexpr int32_t kSmemA7 = 4096, kSmemB7 = 8192;
constexpr int32_t kSmemShTraffic = 12288;

// TMEM rows (disjoint, well within the default 256-row budget).
constexpr int32_t kRow0 = 10, kRow1 = 30, kRow7 = 50;

// Global memory layout (bytes; budget external_memory_size_bytes = 64 MB).
constexpr int32_t kResultBase0 = 0x10000;
constexpr int32_t kResultBase1 = 0x20000;
constexpr int32_t kResultBase7 = 0x30000;
constexpr int32_t kResultBaseDiv = 0x40000;
constexpr int32_t kResultBaseTlookup = 0x50000;
constexpr int32_t kLs4Base = 0x60000;
constexpr int32_t kLs5Base = 0x100000;

void run_mixed_contention(uint32_t tensor_fifo_depth) {
    SimConfig config;
    config.num_warps = 8;
    config.start_pc = 0;
    config.instruction_buffer_depth = 3;
    config.tensor_fifo_depth = tensor_fifo_depth;
    FunctionalModel model(config);

    std::vector<uint32_t> prog;
    prog.push_back(CSRRS_FROM_X0(6, isa::CSR_WARP_ID));  // 0: x6 = warp_id

    // 7-way cascade (warp_id 0..6 explicit, warp_id 7 falls through to the
    // unconditional final branch) -- mirrors test_tensor_stall_coincidence.cpp's
    // dispatcher, extended to 8 roles.
    std::vector<size_t> branch_idx;
    for (uint32_t w = 0; w < 7; ++w) {
        prog.push_back(ADDI(30, 0, static_cast<int32_t>(w)));
        branch_idx.push_back(prog.size());
        prog.push_back(0);  // placeholder BEQ x6,x30,-> block[w]
    }
    size_t br7_idx = prog.size();
    prog.push_back(0);  // placeholder unconditional BEQ x0,x0 -> block[7]

    std::vector<size_t> block_start(8, 0);
    block_start[0] = append_block(prog, make_tensor_producer_block(
        kSmemA0, kSmemB0, kRow0, kTmmaIters0, kResultBase0));
    block_start[1] = append_block(prog, make_tensor_producer_block(
        kSmemA1, kSmemB1, kRow1, kTmmaIters1, kResultBase1));
    block_start[2] = append_block(prog, make_div_block(kDivIters, kResultBaseDiv));
    block_start[3] = append_block(prog, make_tlookup_block(
        kTlookupIters, kTlookupIndex, kResultBaseTlookup));
    block_start[4] = append_block(prog, make_ls_roundtrip_block(kLs4Base, kLs4Iters));
    block_start[5] = append_block(prog, make_ls_scattered_block(
        kLs5Base, kLs5Iters, kLs5LaneStride, kLs5IterStride));
    block_start[6] = append_block(prog, make_shtraffic_block(kSmemShTraffic, kShIters));
    block_start[7] = append_block(prog, make_tensor_producer_block(
        kSmemA7, kSmemB7, kRow7, kTmmaIters7, kResultBase7));

    for (uint32_t w = 0; w < 7; ++w) {
        prog[branch_idx[w]] = BEQ(6, 30, static_cast<int32_t>(
            (static_cast<int64_t>(block_start[w]) - static_cast<int64_t>(branch_idx[w])) * 4));
    }
    prog[br7_idx] = BEQ(0, 0, static_cast<int32_t>(
        (static_cast<int64_t>(block_start[7]) - static_cast<int64_t>(br7_idx)) * 4));

    for (size_t i = 0; i < prog.size(); ++i) {
        model.instruction_memory().write(static_cast<uint32_t>(i), prog[i]);
    }
    model.init_kernel(config);

    // TLOOKUP table content (init_kernel does not clear the lookup table --
    // see functional_model.cpp; staging once here is sufficient).
    model.lookup_table().write(static_cast<uint32_t>(kTlookupIndex), kTlookupValue);

    Stats stats;
    // Generous but bounded cycle budget: a hang fails this REQUIRE, not a
    // ctest-level timeout.
    RunResult r = run_and_record(config, model, stats, 200000);
    REQUIRE(r.completed);

    // -----------------------------------------------------------------
    // Per-tick invariant: at most one tensor completion lands per cycle.
    // Every TENSOR-routed op in this program is a TMMA (see file header),
    // so tensor_mma_count's delta is an exact, complete account of total
    // completions each tick -- not merely a lower bound.
    // -----------------------------------------------------------------
    uint64_t prev_mma = 0;
    for (const auto& rec : r.history) {
        uint64_t delta = rec.tensor_mma_count - prev_mma;
        REQUIRE(delta <= 1);
        prev_mma = rec.tensor_mma_count;
    }

    // -----------------------------------------------------------------
    // Every issued tensor op eventually decrements exactly once: total
    // decrements == total issues (statically known: each producer's loop
    // always runs its fixed iteration count).
    // -----------------------------------------------------------------
    const uint64_t total_tmma_issued =
        static_cast<uint64_t>(kTmmaIters0) + kTmmaIters1 + kTmmaIters7;
    REQUIRE(stats.tensor_mma_count == total_tmma_issued);

    // -----------------------------------------------------------------
    // FIFO-bound invariant, exhaustive over the whole run (see file header):
    // no cycle's committed FIFO occupancy ever exceeded tensor_fifo_depth.
    // This is the direct Stats-backed check standing in for "sum of all
    // warps' outstanding-tensor counters <= tensor_fifo_depth" (sec 8's
    // saturation claim) -- a broken FIFO-occupancy gate (sec 4.3) would
    // show a nonzero bucket beyond tensor_fifo_depth here, and would very
    // plausibly also trip the Debug-build FIFO-bound assert directly.
    // -----------------------------------------------------------------
    uint64_t total_sampled_cycles = 0;
    for (size_t idx = 0; idx < stats.tensor_fifo_occupancy_histogram.size(); ++idx) {
        total_sampled_cycles += stats.tensor_fifo_occupancy_histogram[idx];
        if (idx > tensor_fifo_depth) {
            REQUIRE(stats.tensor_fifo_occupancy_histogram[idx] == 0);
        }
    }
    REQUIRE(total_sampled_cycles > 0);

    // -----------------------------------------------------------------
    // Stats coherence sanity.
    // -----------------------------------------------------------------
    REQUIRE(stats.twait_stall_cycles > 0);          // real TWAIT contention occurred
    REQUIRE(stats.tensor_stream_smem_blocked_cycles > 0);  // streamer actually held SMEM

    // -----------------------------------------------------------------
    // End-state functional correctness, one role at a time.
    // -----------------------------------------------------------------

    // TMMA producers: uniform tile (A=2, B=3 everywhere) -> LO-half
    // contribution per TMMA = 16 * 2 * 3 = 96 (dense, not diagonal-only).
    auto check_tensor_producer = [&](int32_t iters, int32_t result_base) {
        const int32_t expected_lo = iters * 96;
        for (uint32_t lane = 0; lane < 16; ++lane) {
            REQUIRE(static_cast<int32_t>(model.memory().read32(
                        static_cast<uint32_t>(result_base) + lane * 4)) == expected_lo);
        }
        for (uint32_t lane = 16; lane < WARP_SIZE; ++lane) {
            REQUIRE(model.memory().read32(static_cast<uint32_t>(result_base) + lane * 4) == 0u);
        }
    };
    check_tensor_producer(kTmmaIters0, kResultBase0);
    check_tensor_producer(kTmmaIters1, kResultBase1);
    check_tensor_producer(kTmmaIters7, kResultBase7);

    // DIVIDE: 1000 / 7 = 142 remainder 6, independent of iteration count.
    REQUIRE(model.memory().read32(static_cast<uint32_t>(kResultBaseDiv)) == 142u);
    REQUIRE(model.memory().read32(static_cast<uint32_t>(kResultBaseDiv) + 4) == 6u);

    // TLOOKUP: repeated read of the same staged table entry.
    REQUIRE(model.memory().read32(static_cast<uint32_t>(kResultBaseTlookup)) == kTlookupValue);

    // Dense load/store round trip: word i holds value i.
    for (int32_t i = 0; i < kLs4Iters; ++i) {
        REQUIRE(model.memory().read32(static_cast<uint32_t>(kLs4Base) + i * 4) ==
                static_cast<uint32_t>(i));
    }

    // Scattered load/store: every (iteration, lane) slot holds the
    // iteration index, round-tripped intact through a genuinely scattered
    // multi-line access pattern.
    for (int32_t i = 0; i < kLs5Iters; ++i) {
        for (uint32_t lane = 0; lane < WARP_SIZE; ++lane) {
            uint32_t addr = static_cast<uint32_t>(kLs5Base) +
                             static_cast<uint32_t>(i) * static_cast<uint32_t>(kLs5IterStride) +
                             lane * static_cast<uint32_t>(kLs5LaneStride);
            REQUIRE(model.memory().read32(addr) == static_cast<uint32_t>(i));
        }
    }

    // SHLD/SHST traffic: word i in the private SMEM region holds value i.
    for (int32_t i = 0; i < kShIters; ++i) {
        REQUIRE(model.shared_memory().read32(static_cast<uint32_t>(kSmemShTraffic) + i * 4) ==
                static_cast<uint32_t>(i));
    }
}

}  // namespace

TEST_CASE("TensorMixedContention: every execution-unit class active across 8 warps "
          "preserves tensor/writeback invariants and produces correct end-state results",
          "[integration][tensor][stress][contention]") {
    SECTION("tensor_fifo_depth = 2 (aggressive FIFO-full backpressure)") {
        run_mixed_contention(2);
    }
    SECTION("tensor_fifo_depth = 16 (explicit; default is 128)") {
        run_mixed_contention(16);
    }
}
