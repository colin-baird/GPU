// Phase-3 fault-contract coverage: DONE memory-visibility on NORMAL
// termination (contract §4.8.4 point 6; spec §6.5 "DONE memory-visibility
// contract"). Written ADVERSARIALLY against the spec text.
//
// The contract text under test (§6.5): "On normal termination, STATUS.DONE
// implies every store the kernel issued is globally visible — the write buffer,
// all MSHRs, and the memory interface are drained before DONE is asserted ...
// The simulator enforces this because the termination check is
// all_warps_done() && pipeline_drained() ..."
//
// SELF-CHECK (would this pass with the drain gate removed?). The naive "the
// stored value is present in memory" check is ORACLE-CARRIED: the functional
// model writes flat memory at issue, so the value is present the instant the SW
// executes, regardless of whether the timing write buffer ever drained. That
// assertion alone is worthless. The LOAD-BEARING assertion binds instead to
// `Stats::external_memory_writes`, which the timing model increments ONLY when a
// write-through line is actually pushed to the external memory interface
// (memory_interface.cpp). We capture that counter at the cycle the storing warp
// RETIRES (its ECALL marks it inactive) and again at termination, and assert it
// STRICTLY GREW across the drain tail. That is only possible if DONE waited for
// the write buffer to drain after the warp retired — exactly the contract. If
// pipeline_drained() were weakened to drop the write-buffer/mem-if terms, the
// run would halt at (or right after) warp-retire with the buffer still full,
// external_memory_writes would NOT grow past the retire snapshot, and the
// assertion fails. Non-vacuity is proven by the same growth: writes were
// genuinely in flight at ECALL.

#include "catch.hpp"
#include "gpu_sim/config.h"
#include "gpu_sim/functional/functional_model.h"
#include "gpu_sim/timing/timing_model.h"
#include "gpu_sim/stats.h"
#include "gpu_sim/isa.h"

#include <array>
#include <vector>

using namespace gpu_sim;

namespace {

uint32_t i_type(int32_t imm, uint32_t rs1, uint32_t f3, uint32_t rd, uint32_t op) {
    return (static_cast<uint32_t>(imm & 0xFFF) << 20) | (rs1 << 15) | (f3 << 12) |
           (rd << 7) | op;
}
uint32_t s_type(int32_t imm, uint32_t rs2, uint32_t rs1, uint32_t f3, uint32_t op) {
    uint32_t hi = (imm >> 5) & 0x7F, lo = imm & 0x1F;
    return (hi << 25) | (rs2 << 20) | (rs1 << 15) | (f3 << 12) | (lo << 7) | op;
}
uint32_t b_type(int32_t imm, uint32_t rs2, uint32_t rs1, uint32_t f3, uint32_t op) {
    uint32_t b12 = (imm >> 12) & 1, b11 = (imm >> 11) & 1;
    uint32_t b10_5 = (imm >> 5) & 0x3F, b4_1 = (imm >> 1) & 0xF;
    return (b12 << 31) | (b10_5 << 25) | (rs2 << 20) | (rs1 << 15) | (f3 << 12) |
           (b4_1 << 8) | (b11 << 7) | op;
}
uint32_t u_type(uint32_t imm20, uint32_t rd, uint32_t op) {
    return (imm20 << 12) | (rd << 7) | op;
}
uint32_t ADDI(uint32_t rd, uint32_t rs1, int32_t imm) {
    return i_type(imm, rs1, isa::FUNCT3_ADD_SUB, rd, isa::OP_ALU_I);
}
uint32_t LUI(uint32_t rd, uint32_t imm20) { return u_type(imm20, rd, isa::OP_LUI); }
uint32_t SW(uint32_t rs2, uint32_t rs1, int32_t imm) {
    return s_type(imm, rs2, rs1, isa::FUNCT3_SW, isa::OP_STORE);
}
uint32_t CSRRS(uint32_t rd, uint16_t csr) {
    return i_type(csr, 0, isa::FUNCT3_CSRRS, rd, isa::OP_SYSTEM);
}
uint32_t BEQ(uint32_t rs1, uint32_t rs2, int32_t off) {
    return b_type(off, rs2, rs1, isa::FUNCT3_BEQ, isa::OP_BRANCH);
}
uint32_t ECALL() { return i_type(0, 0, 0, 0, isa::OP_SYSTEM); }

void load(FunctionalModel& m, const std::vector<uint32_t>& words) {
    for (uint32_t i = 0; i < words.size(); ++i) m.instruction_memory().write(i, words[i]);
}

constexpr uint32_t kBase = 0x100000u;   // 1 MiB, comfortably inside the 64 MiB default
constexpr uint32_t kStoreData = 0x5A5u;
constexpr uint32_t kNumStores = 16u;    // distinct 128-byte lines: offsets 0,128,..,1920
constexpr int32_t kLineStride = 128;    // one 128-byte cache line apart per store

}  // namespace

// ===========================================================================
// Test 1 — single warp: a burst of stores immediately before ECALL. At DONE
// every stored value is present AND (the binding proof) the write buffer
// genuinely drained after the warp retired.
TEST_CASE("Panic: DONE implies outstanding stores are globally visible (single warp)",
          "[panic][done_visibility][memory][ecall]") {
    // Program: set base, then kNumStores SW to distinct lines, then ECALL.
    std::vector<uint32_t> prog;
    prog.push_back(LUI(1, kBase >> 12));       // x1 = 0x100000
    prog.push_back(ADDI(2, 0, kStoreData));    // x2 = store data (nonzero)
    for (uint32_t i = 0; i < kNumStores; ++i) {
        prog.push_back(SW(2, 1, static_cast<int32_t>(i) * kLineStride));
    }
    prog.push_back(ECALL());

    SimConfig config;
    config.num_warps = 1;
    config.start_pc = 0;
    FunctionalModel model(config);
    load(model, prog);
    model.init_kernel(config);

    Stats stats;
    TimingModel timing(config, model, stats);

    constexpr uint64_t kBound = 4000;
    uint64_t ext_writes_at_retire = UINT64_MAX;
    bool terminated = false;
    for (uint64_t c = 0; c < kBound; ++c) {
        const bool more = timing.tick();
        // Capture external writes the first cycle the storing warp is inactive
        // (its ECALL retired it). The store burst issued just before ECALL is
        // still traveling coalescer -> cache -> write buffer at this point.
        if (ext_writes_at_retire == UINT64_MAX && !model.is_warp_active(0)) {
            ext_writes_at_retire = stats.external_memory_writes;
        }
        if (!more) { terminated = true; break; }
    }

    // (1) The run reached DONE (all warps inactive, drained) — it did not hang.
    REQUIRE(terminated);
    CHECK(timing.cycle_count() < kBound);
    for (uint32_t w = 0; w < config.num_warps; ++w) CHECK_FALSE(model.is_warp_active(w));
    REQUIRE(ext_writes_at_retire != UINT64_MAX);

    const uint64_t ext_writes_final = stats.external_memory_writes;

    // (2) BINDING (not oracle-carried): external writes strictly grew across the
    // post-retire drain tail. DONE waited for the write buffer to drain to
    // external memory after the warp retired. If pipeline_drained() dropped the
    // write-buffer/mem-if terms, DONE would fire at retire and this fails.
    INFO("ext_writes_at_retire=" << ext_writes_at_retire
         << " ext_writes_final=" << ext_writes_final);
    CHECK(ext_writes_final > ext_writes_at_retire);
    // Non-vacuity: writes genuinely reached external memory (a store path ran).
    CHECK(ext_writes_final >= 1u);

    // (3) Every stored value is present at DONE (oracle-backed, per the contract
    // wording; the binding proof is (2)). All 32 lanes stored the same address,
    // so the word at each line holds kStoreData.
    for (uint32_t i = 0; i < kNumStores; ++i) {
        const uint32_t addr = kBase + i * static_cast<uint32_t>(kLineStride);
        INFO("store line " << i << " addr=0x" << std::hex << addr);
        CHECK(model.memory().read32(addr) == kStoreData);
    }
}

// ===========================================================================
// Test 2 — multi-warp: warp 0 ECALLs early while warp 1 is still streaming
// stores. DONE must still wait for warp 1's stores to drain. Divergence is by
// warp_id (uniform within each warp -> a uniform branch, no divergence fault).
TEST_CASE("Panic: DONE waits for a late store-streaming warp while another exits early",
          "[panic][done_visibility][memory][ecall]") {
    // idx0  CSRRS x3, warp_id
    // idx1  BEQ x3,x0,<EARLY_EXIT>   # warp0 -> EARLY_EXIT; warp1 -> idx2
    // idx2  LUI  x1, base
    // idx3  ADDI x2, x0, data
    // idx4..idx4+N-1  SW x2 -> distinct lines   (warp1 store burst)
    // idx(4+N)        ECALL                       (warp1 exit)
    // idx(5+N)        EARLY_EXIT: ECALL           (warp0 exit)
    const uint32_t store_first_idx = 4;
    const uint32_t warp1_ecall_idx = store_first_idx + kNumStores;   // after the burst
    const uint32_t early_exit_idx = warp1_ecall_idx + 1;
    const int32_t beq_off =
        static_cast<int32_t>(4 * early_exit_idx) - static_cast<int32_t>(4 * 1);

    std::vector<uint32_t> prog(early_exit_idx + 1, 0);
    prog[0] = CSRRS(3, isa::CSR_WARP_ID);
    prog[1] = BEQ(3, 0, beq_off);
    prog[2] = LUI(1, kBase >> 12);
    prog[3] = ADDI(2, 0, kStoreData);
    for (uint32_t i = 0; i < kNumStores; ++i) {
        prog[store_first_idx + i] = SW(2, 1, static_cast<int32_t>(i) * kLineStride);
    }
    prog[warp1_ecall_idx] = ECALL();
    prog[early_exit_idx] = ECALL();

    SimConfig config;
    config.num_warps = 2;
    config.start_pc = 0;
    FunctionalModel model(config);
    load(model, prog);
    model.init_kernel(config);

    Stats stats;
    TimingModel timing(config, model, stats);

    constexpr uint64_t kBound = 6000;
    uint64_t ext_writes_at_w1_retire = UINT64_MAX;
    bool saw_w0_retire_first = false;
    bool terminated = false;
    for (uint64_t c = 0; c < kBound; ++c) {
        const bool more = timing.tick();
        // Non-vacuity corroboration: warp 0 (early exit) retires while warp 1
        // (the store streamer) is still active.
        if (!saw_w0_retire_first && !model.is_warp_active(0) && model.is_warp_active(1)) {
            saw_w0_retire_first = true;
        }
        if (ext_writes_at_w1_retire == UINT64_MAX && !model.is_warp_active(1)) {
            ext_writes_at_w1_retire = stats.external_memory_writes;
        }
        if (!more) { terminated = true; break; }
    }

    REQUIRE(terminated);
    CHECK(timing.cycle_count() < kBound);
    CHECK_FALSE(model.is_warp_active(0));
    CHECK_FALSE(model.is_warp_active(1));
    REQUIRE(ext_writes_at_w1_retire != UINT64_MAX);

    const uint64_t ext_writes_final = stats.external_memory_writes;
    // Binding: the drain tail after warp 1 retired pushed more writes to memory.
    INFO("w1_retire=" << ext_writes_at_w1_retire << " final=" << ext_writes_final);
    CHECK(ext_writes_final > ext_writes_at_w1_retire);
    CHECK(ext_writes_final >= 1u);

    // Every value warp 1 stored is present at DONE.
    for (uint32_t i = 0; i < kNumStores; ++i) {
        const uint32_t addr = kBase + i * static_cast<uint32_t>(kLineStride);
        INFO("store line " << i);
        CHECK(model.memory().read32(addr) == kStoreData);
    }
}
