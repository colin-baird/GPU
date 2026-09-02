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
#include "rv32_encode.h"

#include <cstdint>
#include <vector>

using namespace gpu_sim;

namespace {

uint32_t SHLD(uint32_t rd, uint32_t rs1, int32_t imm) {
    return i_type(imm, rs1, isa::FUNCT3_SHW, rd, isa::OP_SHLD);
}
uint32_t SHST(uint32_t rs2, uint32_t rs1, int32_t imm) {
    return s_type(imm, rs2, rs1, isa::FUNCT3_SHW, isa::OP_SHST);
}
uint32_t BARRIER() {
    return i_type(0, 0, isa::FUNCT3_BARRIER, 0, isa::OP_SHLD);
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
        CSRRS(6, isa::CSR_WARP_ID),  // 0x00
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
        CSRRS(6, isa::CSR_WARP_ID),  // 0x00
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

// ---------------------------------------------------------------------------
// The release waits for the scratchpad (spec §4.9 / §5.7 Synchronization): the
// producer's SHST is still queued, in service or landing on the bank write
// ports when the last warp arrives, so the release is withheld for those
// cycles and every one of them is counted. A release on the arrival count
// alone would leave the counter at zero. The value check is the marquee
// test's; here the claim is the withheld release itself.
//
// The producer's store is word-serial (every lane a distinct word in one
// bank: 2*32 + 2 service cycles, spec §5.7), so the store path stays
// non-quiescent for some 70 cycles after the store reaches the unit, and the
// consumer warp is padded so that it arrives inside that window rather than
// while the store is still in the address-generation walk (which the release
// cannot see and need not: every post-barrier SHLD queues behind it in the
// same in-order path).
// ---------------------------------------------------------------------------
TEST_CASE("Barrier integration: the release is withheld while the producer's "
          "SHST is still reaching the banks",
          "[integration][barrier][shared_memory]") {
    BarrierFixture f(2);
    f.load_program({
        CSRRS(6, isa::CSR_WARP_ID),  // 0x00
        CSRRS(7, isa::CSR_LANE_ID),  // 0x04
        SLLI(8, 7, 6),               // 0x08: x8 = lane * 64 -- one bank, 32 words
        ADDI(5, 0, 0x123),           // 0x0C
        BNE(6, 0, 0x0C),             // 0x10: warp 1 -> 0x1C (skips the SHST)
        SHST(5, 8, 32),              // 0x14: warp 0's store; lane 0 writes byte 32
        JAL(0, 0x14),                // 0x18: warp 0 -> 0x2C, over the padding
        ADDI(11, 0, 1),              // 0x1C: warp 1 padding, arrives late
        ADDI(12, 0, 2),              // 0x20
        ADDI(13, 0, 3),              // 0x24
        ADDI(14, 0, 4),              // 0x28
        BARRIER(),                   // 0x2C
        SHLD(7, 0, 32),              // 0x30: both warps read lane 0's word
        ADDI(10, 7, 0),              // 0x34
        ECALL(),                     // 0x38
    });

    uint64_t cycles = f.run(/*max_cycles=*/50000);
    REQUIRE(cycles < 50000);
    REQUIRE(f.stats.barrier_arrivals == 2);
    REQUIRE(f.stats.barrier_releases == 1);
    for (uint32_t lane = 0; lane < WARP_SIZE; ++lane) {
        REQUIRE(f.reg(1, lane, 10) == 0x123);
        REQUIRE(f.reg(0, lane, 10) == 0x123);
    }
    // The last arrival lands while the SHST is still queued, in its
    // word-serial service, or landing, so the release was withheld at least
    // once and for no longer than the store's whole path.
    REQUIRE(f.stats.barrier_smem_drain_hold_cycles > 0);
    REQUIRE(f.stats.barrier_smem_drain_hold_cycles < 96);
}
