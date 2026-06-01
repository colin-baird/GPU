// Integration kernels for the all-warp BARRIER synchronization instruction.
//
// Spec oracles:
//   * gpu_architectural_spec.md §2.5 (Barrier Synchronization: encoding, no
//     operands, functional no-op).
//   * gpu_architectural_spec.md §4.8 (Barrier issue gate: per-warp arrived
//     bitmask, all-resident-arrived release broadcast, retired-warp-drops-out,
//     deadlock-is-a-program-contract).
//
// These run the full TimingModel end-to-end via small assembled kernels in
// instruction memory (same harness shape as test_shared_memory_integration.cpp).
// The functional model executes in issue order, and the barrier gates issue, so
// the value checks here are deterministic precisely BECAUSE of the barrier — the
// marquee test would race without it.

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
uint32_t BNE(uint32_t rs1, uint32_t rs2, int32_t offset) {
    return b_type(offset, rs2, rs1, isa::FUNCT3_BNE, isa::OP_BRANCH);
}
uint32_t SHLD(uint32_t rd, uint32_t rs1, int32_t imm) {
    return i_type(imm, rs1, isa::FUNCT3_SHW, rd, isa::OP_SHLD);
}
uint32_t SHST(uint32_t rs2, uint32_t rs1, int32_t imm) {
    return s_type(imm, rs2, rs1, isa::FUNCT3_SHW, isa::OP_SHST);
}
uint32_t BARRIER() {
    return i_type(0, 0, isa::FUNCT3_BARRIER, 0, isa::OP_SHLD);
}
uint32_t ECALL() {
    return i_type(0, 0, 0, 0, isa::OP_SYSTEM);
}
uint32_t CSRRS_FROM_X0(uint32_t rd, uint16_t csr) {
    return (static_cast<uint32_t>(csr) << 20) | (0 << 15) |
           (isa::FUNCT3_CSRRS << 12) | (rd << 7) | isa::OP_SYSTEM;
}

struct BarrierFixture {
    SimConfig config;
    FunctionalModel model;
    Stats stats;

    explicit BarrierFixture(uint32_t num_warps = 2)
        : config(), model(config) {
        config.num_warps = num_warps;
        config.start_pc = 0;
        config.instruction_buffer_depth = 2;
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

}  // namespace

// ---------------------------------------------------------------------------
// Marquee test: the barrier orders a producer warp's SHST before a consumer
// warp's SHLD. Without the barrier the cross-warp read/write order is
// scheduling-dependent (it would race); with it, the consumer deterministically
// observes the producer's value because issue order == functional-execution
// order and the barrier holds the consumer's post-barrier SHLD until the
// producer's pre-barrier SHST has issued.
//
// Kernel (both warps share instruction memory; branch on warp_id gates the
// writer-only SHST):
//   0x00: x6 = CSR_WARP_ID
//   0x04: x5 = 0x123
//   0x08: BNE x6, x0, +0x08   ; warp 1 (reader) skips the SHST -> 0x10
//   0x0C: SHST x5, x1, 32     ; warp 0 (writer) stores BEFORE the barrier
//   0x10: BARRIER             ; both warps converge
//   0x14: SHLD x7, x1, 32     ; both load AFTER the barrier
//   0x18: ADDI x10, x7, 0     ; save observed value
//   0x1C: ECALL
// ---------------------------------------------------------------------------
TEST_CASE("Barrier integration: orders producer SHST before consumer SHLD",
          "[integration][barrier]") {
    BarrierFixture f(2);
    f.config.kernel_args[0] = 0;  // x1 = scratchpad base = 0
    f.model = FunctionalModel(f.config);

    f.load_program({
        CSRRS_FROM_X0(6, isa::CSR_WARP_ID),  // 0x00
        ADDI(5, 0, 0x123),                   // 0x04
        BNE(6, 0, 0x08),                     // 0x08: reader -> 0x10
        SHST(5, 1, 32),                      // 0x0C: writer stores pre-barrier
        BARRIER(),                           // 0x10
        SHLD(7, 1, 32),                      // 0x14: load post-barrier
        ADDI(10, 7, 0),                      // 0x18: x10 = observed value
        ECALL(),                             // 0x1C
    });

    uint64_t cycles = f.run();

    REQUIRE_FALSE(f.model.is_warp_active(0));
    REQUIRE_FALSE(f.model.is_warp_active(1));

    // Scratchpad holds the writer's value, and BOTH warps observed it after the
    // barrier — deterministically, on every lane.
    REQUIRE(f.model.shared_memory().read32(32) == 0x123);
    for (uint32_t lane = 0; lane < WARP_SIZE; ++lane) {
        REQUIRE(f.reg(1, lane, 10) == 0x123);  // consumer warp
        REQUIRE(f.reg(0, lane, 10) == 0x123);  // producer also reads back
    }

    // One arrival per warp; a single release once both arrived.
    REQUIRE(f.stats.barrier_arrivals == 2);
    REQUIRE(f.stats.barrier_releases == 1);
    // The first warp to arrive spent at least one cycle parked.
    REQUIRE((f.stats.warp_stall_barrier[0] + f.stats.warp_stall_barrier[1]) > 0);

    REQUIRE(cycles < 50000);
}

// ---------------------------------------------------------------------------
// A warp that retires (ECALL) before reaching the barrier must NOT deadlock the
// barrier: the release target is the resident (active) warp count, which drops
// when a warp exits. Here warp 1 exits immediately; warp 0 hits the barrier and
// must still be released so the kernel completes.
//
//   0x00: x6 = CSR_WARP_ID
//   0x04: BNE x6, x0, +0x0C   ; warp 1 -> its ECALL at 0x10 (no barrier)
//   0x08: BARRIER             ; warp 0 only
//   0x0C: ECALL               ; warp 0 done
//   0x10: ECALL               ; warp 1 early exit
// ---------------------------------------------------------------------------
TEST_CASE("Barrier integration: a retired warp does not deadlock the barrier",
          "[integration][barrier]") {
    BarrierFixture f(2);
    f.model = FunctionalModel(f.config);

    f.load_program({
        CSRRS_FROM_X0(6, isa::CSR_WARP_ID),  // 0x00
        BNE(6, 0, 0x0C),                     // 0x04: warp 1 -> 0x10
        BARRIER(),                           // 0x08: warp 0 only
        ECALL(),                             // 0x0C: warp 0 done
        ECALL(),                             // 0x10: warp 1 early exit
    });

    uint64_t cycles = f.run(/*max_cycles=*/20000);

    // Completed (did not hit the cap): both warps retired.
    REQUIRE_FALSE(f.model.is_warp_active(0));
    REQUIRE_FALSE(f.model.is_warp_active(1));
    REQUIRE(cycles < 20000);

    REQUIRE(f.stats.barrier_arrivals == 1);  // only warp 0 reached the barrier
    REQUIRE(f.stats.barrier_releases == 1);  // released against the lone resident warp
}

// ---------------------------------------------------------------------------
// A barrier inside a counted loop re-arms each iteration: N iterations across
// W warps produce N release broadcasts and N*W arrivals.
//
//   0x00: x5 = 3              ; iteration count
//   0x04: BARRIER             ; loop head (re-armed each pass)
//   0x08: ADDI x5, x5, -1
//   0x0C: BNE x5, x0, -0x08   ; back to BARRIER while x5 != 0
//   0x10: ECALL
// ---------------------------------------------------------------------------
TEST_CASE("Barrier integration: re-arms across a counted loop",
          "[integration][barrier]") {
    constexpr uint32_t kWarps = 2;
    constexpr uint32_t kIters = 3;
    BarrierFixture f(kWarps);
    f.model = FunctionalModel(f.config);

    f.load_program({
        ADDI(5, 0, kIters),  // 0x00
        BARRIER(),           // 0x04: loop head
        ADDI(5, 5, -1),      // 0x08
        BNE(5, 0, -0x08),    // 0x0C: -> 0x04 while x5 != 0
        ECALL(),             // 0x10
    });

    uint64_t cycles = f.run(/*max_cycles=*/50000);

    REQUIRE_FALSE(f.model.is_warp_active(0));
    REQUIRE_FALSE(f.model.is_warp_active(1));
    REQUIRE(cycles < 50000);

    REQUIRE(f.stats.barrier_releases == kIters);
    REQUIRE(f.stats.barrier_arrivals == kIters * kWarps);
}
