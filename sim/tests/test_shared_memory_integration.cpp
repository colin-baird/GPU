// Integration kernels for shared memory (scratchpad) — the four "full
// TimingModel, assembled into instruction memory" tests called out in
// project-plans/i-want-to-plan-vectorized-treasure.md "Verification:
// Integration kernels".
//
// Spec oracles:
//   * gpu_architectural_spec.md §2.4 (Shared Memory Access: encoding, word-only,
//     GPR-only, byte-addressed, 4-byte aligned).
//   * gpu_architectural_spec.md §5.7 (Shared Memory / Scratchpad: per-SM scope,
//     32-bank mapping, second decoupling FIFO, bank-conflict serialization,
//     fixed BRAM latency, no sync).
//
// These run the full TimingModel end-to-end via small assembled kernels in
// instruction memory, exactly like test_integration.cpp does for global LD/ST.
// The functional model is an oracle for register/memory values, so the
// primary timing assertions live in the conflict-latency test below — value
// checks here cover wiring (the SHLD result actually reaches the GPRF, the
// SHST actually writes the scratchpad) plus the cross-warp scope claim.

#include "catch.hpp"
#include "gpu_sim/config.h"
#include "gpu_sim/decoder.h"
#include "gpu_sim/functional/functional_model.h"
#include "gpu_sim/isa.h"
#include "gpu_sim/stats.h"
#include "gpu_sim/timing/timing_model.h"

#include <cstdint>
#include <vector>

using namespace gpu_sim;

// ========== Instruction encoding helpers (same shape as test_integration.cpp) ==========

namespace {

uint32_t r_type(uint32_t funct7, uint32_t rs2, uint32_t rs1,
                uint32_t funct3, uint32_t rd, uint32_t opcode) {
    return (funct7 << 25) | (rs2 << 20) | (rs1 << 15) | (funct3 << 12) | (rd << 7) | opcode;
}

uint32_t i_type(int32_t imm, uint32_t rs1, uint32_t funct3,
                uint32_t rd, uint32_t opcode) {
    return (static_cast<uint32_t>(imm & 0xFFF) << 20) | (rs1 << 15) |
           (funct3 << 12) | (rd << 7) | opcode;
}

uint32_t s_type(int32_t imm, uint32_t rs2, uint32_t rs1,
                uint32_t funct3, uint32_t opcode) {
    uint32_t imm_hi = (imm >> 5) & 0x7F;
    uint32_t imm_lo = imm & 0x1F;
    return (imm_hi << 25) | (rs2 << 20) | (rs1 << 15) | (funct3 << 12) | (imm_lo << 7) | opcode;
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
uint32_t ADD(uint32_t rd, uint32_t rs1, uint32_t rs2) {
    return r_type(isa::FUNCT7_BASE, rs2, rs1, isa::FUNCT3_ADD_SUB, rd, isa::OP_ALU_R);
}
uint32_t MUL(uint32_t rd, uint32_t rs1, uint32_t rs2) {
    return r_type(isa::FUNCT7_MULDIV, rs2, rs1, isa::FUNCT3_MUL, rd, isa::OP_ALU_R);
}
uint32_t LW(uint32_t rd, uint32_t rs1, int32_t imm) {
    return i_type(imm, rs1, isa::FUNCT3_LW, rd, isa::OP_LOAD);
}
uint32_t SW(uint32_t rs2, uint32_t rs1, int32_t imm) {
    return s_type(imm, rs2, rs1, isa::FUNCT3_SW, isa::OP_STORE);
}
uint32_t BEQ(uint32_t rs1, uint32_t rs2, int32_t offset) {
    return b_type(offset, rs2, rs1, isa::FUNCT3_BEQ, isa::OP_BRANCH);
}
uint32_t BNE(uint32_t rs1, uint32_t rs2, int32_t offset) {
    return b_type(offset, rs2, rs1, isa::FUNCT3_BNE, isa::OP_BRANCH);
}
uint32_t ECALL() {
    return i_type(0, 0, 0, 0, isa::OP_SYSTEM);
}

// Shared-memory encoders.
//
// SHLD is an I-type encoding mirroring LW: imm[11:0] | rs1 | funct3=FUNCT3_SHW |
// rd | OP_SHLD. SHST is an S-type encoding mirroring SW: imm[11:5] | rs2 | rs1
// | funct3=FUNCT3_SHW | imm[4:0] | OP_SHST. The encoding constants are pulled
// directly from sim/include/gpu_sim/isa.h so this never drifts.
uint32_t SHLD(uint32_t rd, uint32_t rs1, int32_t imm) {
    return i_type(imm, rs1, isa::FUNCT3_SHW, rd, isa::OP_SHLD);
}
uint32_t SHST(uint32_t rs2, uint32_t rs1, int32_t imm) {
    return s_type(imm, rs2, rs1, isa::FUNCT3_SHW, isa::OP_SHST);
}
// SHLDA / SHSTA: the accumulator-file variants (funct3=FUNCT3_SHA). SHLDA
// reuses the SHLD I-type shape but the rd field selects an accumulator index;
// SHSTA reuses the SHST S-type shape but the rs2 field selects the accumulator
// index that supplies the store data. Addressing is always rs1 + imm (GPR).
uint32_t SHLDA(uint32_t acc_idx, uint32_t rs1, int32_t imm) {
    return i_type(imm, rs1, isa::FUNCT3_SHA, acc_idx, isa::OP_SHLD);
}
uint32_t SHSTA(uint32_t acc_idx, uint32_t rs1, int32_t imm) {
    return s_type(imm, acc_idx, rs1, isa::FUNCT3_SHA, isa::OP_SHST);
}
// Accumulator-file moves (custom-0). MOV_G2A: acc[rd&0xF] <- gpr[rs1].
// MOV_A2G: gpr[rd] <- acc[rs1&0xF].
uint32_t MOV_G2A(uint32_t acc_idx, uint32_t rs1) {
    return r_type(isa::FUNCT7_MOV_G2A, 0, rs1, 0x0, acc_idx, isa::OP_VDOT8);
}
uint32_t MOV_A2G(uint32_t rd, uint32_t acc_idx) {
    return r_type(isa::FUNCT7_MOV_A2G, 0, acc_idx, 0x0, rd, isa::OP_VDOT8);
}
// VDOT8: acc[rd&0xF] += dot8(rs1, rs2) — runs on the ACCUM unit.
uint32_t VDOT8(uint32_t acc_idx, uint32_t rs1, uint32_t rs2) {
    return r_type(isa::FUNCT7_VDOT8, rs2, rs1, 0x0, acc_idx, isa::OP_VDOT8);
}

// CSRRS rd, csr, x0 — used to read CSR_WARP_ID / CSR_LANE_ID into a GPR.
uint32_t CSRRS_FROM_X0(uint32_t rd, uint16_t csr) {
    return (static_cast<uint32_t>(csr) << 20) | (0 << 15) |
           (isa::FUNCT3_CSRRS << 12) | (rd << 7) | isa::OP_SYSTEM;
}

// Fixture mirroring test_integration.cpp's IntegrationFixture. Single-warp by
// default; a few tests use multi-warp.
struct ShmemFixture {
    SimConfig config;
    FunctionalModel model;
    Stats stats;

    explicit ShmemFixture(uint32_t num_warps = 1)
        : config(), model(config) {
        config.num_warps = num_warps;
        config.start_pc = 0;
        config.instruction_buffer_depth = 2;
        config.external_memory_latency_cycles = 10;
        model = FunctionalModel(config);
    }

    void load_program(const std::vector<uint32_t>& instructions) {
        for (size_t i = 0; i < instructions.size(); ++i) {
            model.instruction_memory().write(static_cast<uint32_t>(i), instructions[i]);
        }
        model.init_kernel(config);
    }

    uint64_t run(uint64_t max_cycles = 50000) {
        TimingModel timing(config, model, stats);
        timing.run(max_cycles);
        return timing.cycle_count();
    }

    uint32_t reg(uint32_t warp, uint32_t lane, uint32_t r) const {
        return model.register_file().read(warp, lane, r);
    }
};

// Construct an "x1 = lane_id * stride_bytes + base_offset" preamble.
// Lays down 4 instructions starting at instr_index. Returns the encoded
// instructions. After execution: x7 = lane_id, x9 = stride_bytes, x8 =
// lane_id * stride_bytes, x1 = original_x1 + x8 (so x1 becomes the per-lane
// shared-mem byte address).
//
// NOTE: we clobber x1 here. The single-warp kernels below don't need x1 again
// after this preamble. The cross-warp test re-derives addresses without
// touching x1, so this collision is benign.
std::vector<uint32_t> per_lane_addr_in_x1(int32_t stride_bytes) {
    return {
        CSRRS_FROM_X0(7, isa::CSR_LANE_ID),   // x7 = lane_id
        ADDI(9, 0, stride_bytes),             // x9 = stride_bytes
        MUL(8, 7, 9),                         // x8 = lane_id * stride_bytes
        ADD(1, 1, 8),                         // x1 = x1 + lane_id * stride_bytes
    };
}

}  // namespace

// ---------------------------------------------------------------------------
// Test 1: store-then-load same warp (functional correctness, no cross-warp).
//
// Asserts the GPRF actually receives the value previously SHST-written by the
// SAME warp at the SAME address — the simplest end-to-end wiring check that
// SHLD reads what SHST wrote, that the AGU is routing into the shared-mem FIFO
// (not the global one), and that the SharedMemoryUnit's hold-and-present path
// reaches WritebackArbiter → scoreboard → GPRF.
// ---------------------------------------------------------------------------
TEST_CASE("Shared memory integration: store-then-load same warp", "[integration][shared_memory]") {
    ShmemFixture f;
    // x1 = shared-mem base byte address. Use 0 (start of scratchpad).
    f.config.kernel_args[0] = 0;
    f.model = FunctionalModel(f.config);

    // Use a single shared word at offset 16 (word index 4, bank 4 on a 32-bank
    // scratchpad). All 32 lanes write the same address with their lane_id,
    // then all 32 lanes read it back. The last-writer-wins outcome is
    // intentionally orthogonal to this test — we only assert that whatever
    // SHST landed appears in the destination GPR for every lane.
    f.load_program({
        CSRRS_FROM_X0(7, isa::CSR_LANE_ID),   // x7 = lane_id (per-lane data)
        ADDI(5, 7, 100),                       // x5 = lane_id + 100
        SHST(5, 1, 16),                        // shmem[x1+16] = x5
        SHLD(6, 1, 16),                        // x6 = shmem[x1+16]
        ECALL()
    });

    uint64_t cycles = f.run();

    // Every lane's x6 must equal the value left in scratchpad word 4 after
    // the SHST burst. All 32 lanes wrote the same word, so the final
    // scratchpad value is some (lane_id + 100) — whichever lane wrote last.
    // The functional model resolves writes lane-0-to-lane-31 in order; the
    // last-writer for lane 31 stores 131.
    REQUIRE(f.model.shared_memory().read32(16) == 131);
    for (uint32_t lane = 0; lane < WARP_SIZE; ++lane) {
        REQUIRE(f.reg(0, lane, 6) == 131);
    }

    // Stats: one SHST warp-access, one SHLD warp-access; both broadcast (all
    // lanes same word) so the conflict histogram registers degree 1 twice.
    REQUIRE(f.stats.shared_mem_loads == 1);
    REQUIRE(f.stats.shared_mem_stores == 1);
    REQUIRE(f.stats.shared_mem_conflict_histogram[0] == 2);
    REQUIRE(f.stats.shared_mem_bank_conflicts == 0);

    // Sanity: must complete in reasonable time.
    REQUIRE(cycles > 4);
    REQUIRE(cycles < 1000);
}

// ---------------------------------------------------------------------------
// Test 2: cross-warp visibility.
//
// Spec claim (§5.7): the scratchpad scope is per-SM, shared across all
// resident warps. Warp 0 writes a value; warp 1 reads from the same address
// and stores what it observed into a per-warp result register.
//
// Race-free design: warp 1 polls (SHLD-then-BEQ-zero loop) until it sees a
// non-zero value at the agreed-upon address. The scratchpad starts zeroed
// (SharedMemory::reset() in init), so the poll is unambiguous: the only way
// warp 1 sees non-zero is to have observed warp 0's SHST. No ordering is
// assumed about scheduler ticks; the loop tolerates arbitrary delays.
//
// We branch on CSR_WARP_ID to give each warp its own code path. Both warps
// share the same instruction memory; warp 0 takes the "store" branch and
// warp 1 takes the "poll" branch.
// ---------------------------------------------------------------------------
TEST_CASE("Shared memory integration: cross-warp visibility (per-SM scope)",
          "[integration][shared_memory]") {
    ShmemFixture f(2);
    f.config.num_warps = 2;
    f.config.kernel_args[0] = 0;  // x1 = scratchpad base = 0
    f.model = FunctionalModel(f.config);

    // Shared-mem layout:
    //   word 8 (byte offset 32) — the rendezvous slot. Warp 0 writes 0xBEEF
    //   here; warp 1 polls until non-zero.
    //
    // Kernel:
    //   0x00:  x6 = CSR_WARP_ID
    //   0x04:  beq x6, x0, +0x14    (warp 0 -> writer)
    //
    //   reader path (warp 1):
    //   0x08:  x5 = SHLD shmem[x1+32]
    //   0x0C:  beq x5, x0, -0x04    (loop until non-zero)
    //   0x10:  x10 = x5             (save the observed value)
    //   0x14:  ecall
    //
    //   writer path (warp 0):
    //   0x18:  ADDI x5, x0, 0x6EF   (-0x111 in 12-bit signed = 0x6EF ...)
    //           — actually 0xBEEF is 16 bits, larger than imm12. Build with LUI+ADDI.
    //           We use a smaller distinctive value 0x123 to keep the encoding clean.
    //   0x18:  ADDI x5, x0, 0x123
    //   0x1C:  SHST shmem[x1+32] = x5
    //   0x20:  ecall
    //
    // Branch offsets are PC-relative byte distances; instructions are 4 bytes.
    //
    // Reusing test_integration.cpp's offset convention: a `BEQ ... +K` whose
    // target is K bytes after the BEQ instruction.

    const int32_t reader_to_writer_offset = 0x18 - 0x04;  // +0x14
    const int32_t loop_back_offset = -0x04;                // BEQ back to SHLD

    // 0x00: read warp_id into x6
    // 0x04: BEQ x6, x0, +0x14 (writer at 0x18)
    // 0x08: SHLD x5, x1, 32
    // 0x0C: BEQ x5, x0, -0x04 (loop back to SHLD)
    // 0x10: ADDI x10, x5, 0 (save observed value -> x10)
    // 0x14: ECALL
    // 0x18: ADDI x5, x0, 0x123
    // 0x1C: SHST x5, x1, 32
    // 0x20: ECALL
    //
    // Branch offsets are byte distances from the branch instruction's PC.
    // For 0x04 -> 0x18: offset = +0x14.  For 0x0C -> 0x08: offset = -0x04.

    f.load_program({
        CSRRS_FROM_X0(6, isa::CSR_WARP_ID),       // 0x00: x6 = warp_id
        BEQ(6, 0, reader_to_writer_offset),       // 0x04: if warp_id == 0 -> writer
        SHLD(5, 1, 32),                           // 0x08: reader: x5 = shmem[x1+32]
        BEQ(5, 0, loop_back_offset),              // 0x0C: if x5 == 0 -> loop
        ADDI(10, 5, 0),                           // 0x10: x10 = observed value
        ECALL(),                                   // 0x14: ECALL (reader done)
        ADDI(5, 0, 0x123),                        // 0x18: writer: x5 = 0x123
        SHST(5, 1, 32),                           // 0x1C: shmem[x1+32] = x5
        ECALL(),                                   // 0x20: ECALL (writer done)
    });

    uint64_t cycles = f.run(50000);

    // Both warps must have completed.
    REQUIRE_FALSE(f.model.is_warp_active(0));
    REQUIRE_FALSE(f.model.is_warp_active(1));

    // Scratchpad slot holds the writer's value.
    REQUIRE(f.model.shared_memory().read32(32) == 0x123);

    // Warp 1 (the reader) saw the non-zero value: x10 == 0x123 on every lane.
    // (All 32 lanes do the same SHLD and write the same x10.)
    for (uint32_t lane = 0; lane < WARP_SIZE; ++lane) {
        REQUIRE(f.reg(1, lane, 10) == 0x123);
    }

    // The simulator must have actually executed both paths (i.e. completed
    // within the budget, not hit max_cycles). If cross-warp visibility were
    // broken, warp 1 would loop forever on a zero read and we'd hit the
    // 50000-cycle budget — REQUIRE(cycles < 50000) is the live anti-deadlock
    // assertion.
    REQUIRE(cycles < 50000);

    // Stats: at least one SHST (writer) and at least one SHLD (reader's
    // first read; may be more if the poll spun before warp 0 stored). The
    // bank-conflict-degree-1 histogram bucket must capture them all because
    // all 32 lanes read/write the same single word.
    REQUIRE(f.stats.shared_mem_stores >= 1);
    REQUIRE(f.stats.shared_mem_loads >= 1);
    const uint64_t total_accesses = f.stats.shared_mem_stores + f.stats.shared_mem_loads;
    REQUIRE(f.stats.shared_mem_conflict_histogram[0] == total_accesses);
    REQUIRE(f.stats.shared_mem_bank_conflicts == 0);
}

// ---------------------------------------------------------------------------
// Test 3: conflict latency end-to-end.
//
// Spec claim (§5.7 + plan "Bank-conflict model"): the unit serializes a
// warp's word accesses at `max distinct words per bank` cycles, so a 32-way
// conflict pays (WARP_SIZE - 1) extra cycles per access vs the conflict-free
// baseline.
//
// Two kernels run, identical except for the per-lane address stride:
//   * Stride 4 bytes (one word):  each lane lands in its own bank
//     (lane L -> word L -> bank L). bank_conflict_degree = 1.
//   * Stride 128 bytes (32 words): every lane targets bank 0 with a distinct
//     word (lane L -> word L*32 -> bank 0). bank_conflict_degree = 32.
//
// We issue NUM_ACCESSES back-to-back SHLDs per warp and compare cycles. The
// per-access timing-cost delta is 31 cycles (degree 32 vs degree 1, with the
// same fixed BRAM latency cancelling), but the kernel envelope (pipeline
// fill, scoreboard interlocks, warp drain) adds a constant offset that's
// shared by both runs. We assert the DIFFERENCE in cycle counts is
// approximately `(WARP_SIZE - 1) * NUM_ACCESSES`, allowing modest slack on
// each side to absorb fixed-cost wobble from issue ordering and writeback
// arbitration but tight enough to catch a degree-1-instead-of-32
// regression (which would give delta ~= 0).
//
// Critically: every assertion here would FAIL if the SharedMemoryUnit's
// bank-conflict drain were stubbed to a constant degree. The cycle delta is
// the timing signal, not the GPRF values.
// ---------------------------------------------------------------------------
TEST_CASE("Shared memory integration: 32-way bank conflict serializes "
          "vs conflict-free", "[integration][shared_memory][timing]") {
    constexpr uint32_t kNumAccesses = 4;  // back-to-back SHLDs
    constexpr int32_t kStrideFree = 4;     // bytes: lane L -> word L -> bank L
    constexpr int32_t kStrideConflict = 128; // bytes: lane L -> word L*32 -> bank 0

    // Pre-fill a chunk of the scratchpad in both fixtures so SHLDs return
    // distinct, observable per-lane values. The chunk covers both stride
    // patterns: lanes 0..31 read words 0..31 (free) or 0,32,64,...,31*32
    // (conflict).
    constexpr uint32_t kMaxWord = 32 * 32;  // covers stride-32-words across 32 lanes

    auto run_kernel = [&](int32_t stride_bytes) -> std::pair<uint64_t, Stats> {
        ShmemFixture f;
        f.config.kernel_args[0] = 0;  // x1 = scratchpad base
        f.model = FunctionalModel(f.config);
        for (uint32_t w = 0; w < kMaxWord; ++w) {
            f.model.shared_memory().write32(w * 4, 0x1000 + w);
        }

        // Build kernel:
        //   x7 = lane_id; x9 = stride_bytes; x8 = lane_id * stride_bytes;
        //   x1 += x8;   (x1 is now per-lane base)
        //   kNumAccesses x:  SHLD x10+i, x1, (i * row_stride_bytes_for_test)
        //   ECALL
        //
        // We need distinct destination registers so the SHLDs don't serialize
        // on the scoreboard. row_stride is set so the *additional* offset
        // stays inside the same "bank pattern": for the stride-128 (conflict)
        // case the inter-access offset must be a multiple of 128 to keep the
        // 32-way conflict on bank 0 across all kNumAccesses warp-accesses.
        const int32_t inter_access_bytes = stride_bytes * static_cast<int32_t>(WARP_SIZE);
        // For stride 4 (free): inter_access = 128 bytes (next conflict-free
        // group of 32 contiguous words). For stride 128 (conflict): inter_access
        // = 4096 bytes — but that overflows imm12 (range -2048..+2047). To
        // stay inside imm12 we use a smaller batch (kNumAccesses=4) and keep
        // every inter-access offset within bounds. With stride_bytes=128 and
        // kNumAccesses=4, the inter-access groups are at offsets 0/4/8/12,
        // which all live within the same bank-0 row — but each access then
        // hits the SAME 32 words, which means the second access broadcasts
        // off the per-lane address from the FIRST access' word. That would
        // give degree 1 for all but the first access. To keep the conflict
        // pattern, we instead vary the per-access imm by a single word
        // (4 bytes) so each access shifts the bank by 1 — still degree 32
        // because the per-lane stride dominates.
        //
        // Concrete plan (works for both stride values):
        //   for i in 0..kNumAccesses-1: SHLD x10+i, x1, i*4
        // For stride 4 (free):     lane L access i: word = L + i, bank = (L+i)&31. degree 1.
        // For stride 128 (conflict): lane L access i: word = L*32 + (i>>2) when i%4==0
        //   — but i*4 / 4 = i, so word = L*32 + i; bank = i&31. All 32 lanes
        //   share the same bank = i&31 with distinct words. degree = 32.
        // Both patterns hold; using a per-access offset of i*4 (one word)
        // gives the right conflict structure with imm12 well within bounds.

        std::vector<uint32_t> prog;
        // Preamble: x1 += lane_id * stride_bytes
        auto preamble = per_lane_addr_in_x1(stride_bytes);
        prog.insert(prog.end(), preamble.begin(), preamble.end());

        for (uint32_t i = 0; i < kNumAccesses; ++i) {
            const uint32_t rd = 10 + i;  // distinct dest registers
            prog.push_back(SHLD(rd, 1, static_cast<int32_t>(i * 4)));
        }
        prog.push_back(ECALL());

        f.load_program(prog);
        uint64_t cycles = f.run(50000);
        return {cycles, f.stats};
    };

    auto [cycles_free, stats_free] = run_kernel(kStrideFree);
    auto [cycles_conflict, stats_conflict] = run_kernel(kStrideConflict);

    // Both kernels must complete within the budget.
    REQUIRE(cycles_free < 50000);
    REQUIRE(cycles_conflict < 50000);

    // The conflict kernel MUST take more cycles than the conflict-free one.
    // (Bare-minimum sanity: degree 32 > degree 1.)
    REQUIRE(cycles_conflict > cycles_free);

    // Stats sanity. Both kernels issue exactly kNumAccesses SHLDs per warp.
    REQUIRE(stats_free.shared_mem_loads == kNumAccesses);
    REQUIRE(stats_conflict.shared_mem_loads == kNumAccesses);
    // No SHSTs in either.
    REQUIRE(stats_free.shared_mem_stores == 0);
    REQUIRE(stats_conflict.shared_mem_stores == 0);

    // Conflict-free: every SHLD has degree 1 → histogram[0] increments
    // kNumAccesses times; the (degree-1) extra-cycle counter stays zero.
    REQUIRE(stats_free.shared_mem_conflict_histogram[0] == kNumAccesses);
    REQUIRE(stats_free.shared_mem_bank_conflicts == 0);

    // 32-way conflict: every SHLD has degree 32 → histogram[31] increments
    // kNumAccesses times; the (degree-1) counter accumulates
    // (WARP_SIZE-1)*kNumAccesses extra cycles.
    REQUIRE(stats_conflict.shared_mem_conflict_histogram[WARP_SIZE - 1] == kNumAccesses);
    REQUIRE(stats_conflict.shared_mem_bank_conflicts ==
            static_cast<uint64_t>(WARP_SIZE - 1) * kNumAccesses);

    // Hand-derived timing claim: per-access cost differs by exactly
    // (WARP_SIZE - 1) = 31 cycles (degree 32 vs degree 1; bram_latency
    // cancels). Across kNumAccesses serialized warp-accesses, the expected
    // cycle-count delta is `31 * kNumAccesses`. The kernels share their
    // entire pipeline-fill / drain envelope, so the delta is the only
    // moving piece.
    //
    // We allow a small wobble band to absorb writeback-arbiter contention
    // (the SharedMemoryUnit shares the LDST writeback port with the global
    // gather buffer, though no global LDST runs here) and any scheduler
    // back-pressure differences when SHLDs back up in the shared-mem FIFO.
    // The band is tight enough to fail loudly on a degree-stubbed regression
    // (which would give delta ~= 0).
    const uint64_t cycle_delta = cycles_conflict - cycles_free;
    const uint64_t expected_delta = static_cast<uint64_t>(WARP_SIZE - 1) * kNumAccesses;
    // Tolerance: ±25% (=> ±31 cycles for the 124-cycle nominal delta) — plenty
    // to absorb constant-offset wobble but well below the 124-cycle nominal,
    // so a stubbed-to-zero conflict drain (delta ~= 0) fails the lower bound.
    const uint64_t lower = (expected_delta * 3) / 4;
    const uint64_t upper = (expected_delta * 5) / 4;
    INFO("cycles_free=" << cycles_free << " cycles_conflict=" << cycles_conflict
         << " delta=" << cycle_delta << " expected~" << expected_delta);
    REQUIRE(cycle_delta >= lower);
    REQUIRE(cycle_delta <= upper);
}

// ---------------------------------------------------------------------------
// Test 4: mixed global + shared kernel.
//
// Both decoupling FIFOs (addr_gen_fifo_ for global LD/ST, shared_mem_fifo_
// for SHLD/SHST) and both writeback paths (global gather buffer +
// SharedMemoryUnit) must coexist in a single program. Functional correctness
// is the primary assertion; the secondary check is that the relevant
// per-path stats counters all advance — proving the AGU is correctly
// routing on `is_shared_*` and the WritebackArbiter is handling both LDST
// sources.
// ---------------------------------------------------------------------------
TEST_CASE("Shared memory integration: mixed global + shared LD/ST coexist",
          "[integration][shared_memory]") {
    ShmemFixture f;
    // x1 = global mem base (0x2000, aligned, room for 32 lanes * 4 bytes).
    // x2 = shared mem base (0). Use kernel_args[0] -> x1, kernel_args[1] -> x2.
    f.config.kernel_args[0] = 0x2000;
    f.config.kernel_args[1] = 0;
    f.model = FunctionalModel(f.config);

    // Pre-seed global memory: word[lane] = lane + 1000.
    for (uint32_t lane = 0; lane < WARP_SIZE; ++lane) {
        f.model.memory().write32(0x2000 + lane * 4, 1000 + lane);
    }

    // Kernel:
    //   x7 = lane_id
    //   x9 = 4; x8 = lane_id * 4   (per-lane byte offset)
    //   x1 += x8                    (x1 = global per-lane addr)
    //   x2 += x8                    (x2 = shared per-lane addr)
    //   x10 = LW [x1+0]             (global load)
    //   SHST x10, x2, 0             (shared store of the global value)
    //   x11 = SHLD [x2+0]           (shared reload)
    //   SW x11, x1, 64              (global store at a different offset)
    //   ECALL
    //
    // End state:
    //   reg[lane] x10 == 1000+lane (from LW)
    //   shmem[word_addr(lane)] == 1000+lane (from SHST)
    //   reg[lane] x11 == 1000+lane (from SHLD; same word the lane just wrote)
    //   memory[0x2000 + lane*4 + 64] == 1000+lane (from SW)
    f.load_program({
        CSRRS_FROM_X0(7, isa::CSR_LANE_ID),   // 0x00: x7 = lane_id
        ADDI(9, 0, 4),                         // 0x04: x9 = 4
        MUL(8, 7, 9),                          // 0x08: x8 = lane_id * 4
        ADD(1, 1, 8),                          // 0x0C: x1 += x8
        ADD(2, 2, 8),                          // 0x10: x2 += x8
        LW(10, 1, 0),                          // 0x14: x10 = mem[x1+0]
        SHST(10, 2, 0),                        // 0x18: shmem[x2+0] = x10
        SHLD(11, 2, 0),                        // 0x1C: x11 = shmem[x2+0]
        SW(11, 1, 64),                         // 0x20: mem[x1+64] = x11
        ECALL()                                 // 0x24
    });

    uint64_t cycles = f.run(50000);

    REQUIRE_FALSE(f.model.is_warp_active(0));
    REQUIRE(cycles < 50000);

    // Functional correctness, every lane.
    for (uint32_t lane = 0; lane < WARP_SIZE; ++lane) {
        const uint32_t expected = 1000 + lane;
        REQUIRE(f.reg(0, lane, 10) == expected);
        REQUIRE(f.reg(0, lane, 11) == expected);
        REQUIRE(f.model.shared_memory().read32(lane * 4) == expected);
        REQUIRE(f.model.memory().read32(0x2000 + lane * 4 + 64) == expected);
    }

    // Both shared and global counters advanced. We expect:
    //   shared_mem_loads  = 1 (one SHLD warp-access)
    //   shared_mem_stores = 1 (one SHST warp-access)
    //   cache_hits + cache_misses >= 1 (the global LW hit the cache path)
    //   external_memory_writes >= 1 (the SW eventually drains via write-through)
    //
    // Note: `total_loads_completed` exists in Stats but is never written by
    // any code path in the timing model, so we can't use it here. That's a
    // latent issue independent of shared memory — flagged in the test-author
    // report.
    REQUIRE(f.stats.shared_mem_loads == 1);
    REQUIRE(f.stats.shared_mem_stores == 1);
    REQUIRE((f.stats.cache_hits + f.stats.cache_misses) >= 1);
    REQUIRE(f.stats.external_memory_writes >= 1);

    // The SHLD/SHST are stride-1-word (lane L -> word L -> bank L), so the
    // shared accesses are conflict-free: degree 1 histogram bucket should
    // hold both warp-accesses; the conflict counter is zero.
    REQUIRE(f.stats.shared_mem_conflict_histogram[0] == 2);
    REQUIRE(f.stats.shared_mem_bank_conflicts == 0);

    // The global LD is coalesced (stride 4 bytes, all 32 lanes in one
    // 128-byte cache line) — the single-line bucket must register an access.
    REQUIRE(f.stats.unique_lines_histogram[0] >= 1);
}

// ---------------------------------------------------------------------------
// SHLDA / SHSTA acc⇄shmem round-trip (Phase 2).
//
// Spec §2.4 / §5.7 / §7.1 / §8: SHSTA writes an accumulator out to the
// scratchpad; SHLDA loads a scratchpad word directly into a (different)
// accumulator index. Per-lane the value must round-trip exactly. Addressing is
// always rs1 + imm (GPR-only); the accumulator is never an address operand.
// ---------------------------------------------------------------------------
TEST_CASE("Shared memory integration: SHSTA/SHLDA accumulator round-trip",
          "[integration][shared_memory][shared_accum]") {
    ShmemFixture f;
    f.config.kernel_args[0] = 0;  // x1 = scratchpad base = 0
    f.model = FunctionalModel(f.config);

    // Per-lane: build a distinct accumulator value, SHSTA it to a per-lane
    // scratchpad word, then SHLDA it back into a DIFFERENT accumulator index
    // and move that to a GPR for the oracle check.
    //
    //   x7  = lane_id
    //   x5  = lane_id + 200                  (per-lane source value)
    //   acc[3] <- x5                         (MOV_G2A)
    //   x1  = base + lane_id*4               (per-lane word address)
    //   shmem[x1+0] <- acc[3]                (SHSTA)
    //   acc[9] <- shmem[x1+0]                (SHLDA, DIFFERENT accum index)
    //   x6  <- acc[9]                        (MOV_A2G)
    //   ECALL
    f.load_program({
        CSRRS_FROM_X0(7, isa::CSR_LANE_ID),   // x7 = lane_id
        ADDI(5, 7, 200),                       // x5 = lane_id + 200
        MOV_G2A(3, 5),                         // acc[3] = x5
        ADDI(9, 0, 4),                         // x9 = 4 (stride bytes)
        MUL(8, 7, 9),                          // x8 = lane_id * 4
        ADD(1, 1, 8),                          // x1 = base + lane_id*4
        SHSTA(3, 1, 0),                        // shmem[x1] = acc[3]
        SHLDA(9, 1, 0),                        // acc[9] = shmem[x1]
        MOV_A2G(6, 9),                         // x6 = acc[9]
        ECALL()
    });

    uint64_t cycles = f.run();

    // Per-lane equality: x6 == original source value (lane_id + 200), proving
    // the accumulator value round-tripped through the scratchpad and back into
    // a different accumulator index.
    for (uint32_t lane = 0; lane < WARP_SIZE; ++lane) {
        REQUIRE(f.reg(0, lane, 6) == lane + 200);
        // The scratchpad also holds the stored value (lane L -> word L).
        REQUIRE(f.model.shared_memory().read32(lane * 4) == lane + 200);
    }

    // One SHSTA warp-store + one SHLDA warp-load. Stride-1-word, conflict-free.
    REQUIRE(f.stats.shared_mem_loads == 1);
    REQUIRE(f.stats.shared_mem_stores == 1);
    REQUIRE(f.stats.shared_mem_conflict_histogram[0] == 2);
    REQUIRE(f.stats.shared_mem_bank_conflicts == 0);

    REQUIRE(cycles > 4);
    REQUIRE(cycles < 2000);
}

// ---------------------------------------------------------------------------
// Accumulator-port contention regression: a SHLDA result and a VDOT8/MOV_G2A
// result colliding at the accumulator port must NOT drop a mid-stream issue.
//
// 8 warps storm VDOT8 (ACCUM unit) interleaved with SHLDA (SharedMemoryUnit),
// so SHLDA accumulator results collide with VDOT8 results at the accumulator
// port — the contention that asserts the writeback stall (§4.7). The kernel
// then reads every accumulator index back via MOV_A2G: if any VDOT8/SHLDA
// writer were dropped at a contention cycle, its accumulator scoreboard bit
// would never clear and the read-back would deadlock (the warp never reaches
// ECALL). A clean completion within the budget proves the issue was held, not
// lost. (Before the global-stall fix this deadlocked at the cycle budget.)
// ---------------------------------------------------------------------------
TEST_CASE("Shared memory integration: VDOT8/SHLDA accum-port contention does not "
          "drop issues", "[integration][shared_memory][shared_accum]") {
    ShmemFixture f(8);
    f.config.num_warps = 8;
    f.config.kernel_args[0] = 0;  // x1 = scratchpad base = 0
    f.model = FunctionalModel(f.config);

    // VDOT8 reads rs1/rs2 from the GPRF; x1 (= 0) is stable, so the VDOT8s issue
    // back-to-back (no GPRF RAW). Distinct accumulator indices avoid accum-WAW
    // serialization, keeping the ACCUM result stream dense.
    std::vector<uint32_t> prog;
    prog.push_back(VDOT8(0, 1, 1));
    prog.push_back(VDOT8(1, 1, 1));
    prog.push_back(VDOT8(2, 1, 1));
    prog.push_back(SHLDA(3, 1, 0));
    prog.push_back(VDOT8(4, 1, 1));
    prog.push_back(VDOT8(5, 1, 1));
    prog.push_back(VDOT8(6, 1, 1));
    prog.push_back(SHLDA(7, 1, 0));
    prog.push_back(VDOT8(8, 1, 1));
    prog.push_back(VDOT8(9, 1, 1));
    prog.push_back(VDOT8(10, 1, 1));
    prog.push_back(VDOT8(11, 1, 1));
    prog.push_back(SHLDA(12, 1, 0));
    prog.push_back(VDOT8(13, 1, 1));
    prog.push_back(VDOT8(14, 1, 1));
    prog.push_back(SHLDA(15, 1, 0));
    // Read every accumulator index back — a dropped writer to index i would
    // wedge accum_pending[i] and hang this MOV_A2G.
    for (uint32_t i = 0; i < 16; ++i) prog.push_back(MOV_A2G(10 + i, i));
    prog.push_back(ECALL());

    f.load_program(prog);
    uint64_t cycles = f.run(20000);

    REQUIRE(cycles < 20000);  // no deadlock — the anti-drop assertion
    for (uint32_t w = 0; w < 8; ++w) {
        REQUIRE_FALSE(f.model.is_warp_active(w));
    }
    // The contention actually occurred (otherwise the test proves nothing):
    // at least one SHLDA accum result preempted the AccumUnit.
    REQUIRE(f.stats.accum_writeback_preempted_cycles >= 1);
}

// ---------------------------------------------------------------------------
// SHSTA RAW-stalls on a pending accumulator (Phase 2).
//
// A MOV_G2A writes acc[3] (the ACCUM unit's pipeline holds it in flight for
// several cycles); the immediately-following SHSTA reads acc[3]. The scheduler's
// accum-pending RAW check must hold the SHSTA at issue until the MOV_G2A's
// accumulator writeback commits — exactly like an ordinary GPRF RAW hazard.
// End-to-end the program still completes with the correct round-tripped value;
// the warp_stall_scoreboard counter witnesses the RAW stall.
// ---------------------------------------------------------------------------
TEST_CASE("Shared memory integration: SHSTA RAW-stalls on a pending accumulator",
          "[integration][shared_memory][shared_accum]") {
    ShmemFixture f;
    f.config.kernel_args[0] = 0;
    f.model = FunctionalModel(f.config);

    // acc[3] <- x5 (long-latency ACCUM write), then SHSTA reads acc[3] back-to-
    // back. The RAW dependence on acc[3] must stall the SHSTA at issue.
    // All 32 lanes alias scratchpad word 0 (no per-lane address offset here),
    // so the round-trip value is last-writer-wins: the functional model resolves
    // lanes 0..31 in order, so lane 31's value (31 + 50 = 81) lands and every
    // lane reads it back. The point of this test is the RAW STALL, not aliasing.
    f.load_program({
        CSRRS_FROM_X0(7, isa::CSR_LANE_ID),   // x7 = lane_id
        ADDI(5, 7, 50),                        // x5 = lane_id + 50
        MOV_G2A(3, 5),                         // acc[3] = x5  (writes acc[3])
        SHSTA(3, 1, 0),                        // shmem[x1] = acc[3] (reads acc[3])
        SHLDA(9, 1, 0),                        // acc[9] = shmem[x1]
        MOV_A2G(6, 9),                         // x6 = acc[9]
        ECALL()
    });

    uint64_t cycles = f.run();

    constexpr uint32_t kLastWriterValue = (WARP_SIZE - 1) + 50;  // lane 31 wins
    for (uint32_t lane = 0; lane < WARP_SIZE; ++lane) {
        REQUIRE(f.reg(0, lane, 6) == kLastWriterValue);
    }
    // The SHSTA was held at issue by the accum-pending RAW hazard on acc[3]
    // (single warp, so the scheduler had no other warp to overlap with).
    REQUIRE(f.stats.warp_stall_scoreboard[0] >= 1);
    REQUIRE(cycles < 2000);
}
