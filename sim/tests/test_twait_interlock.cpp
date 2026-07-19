// Integration tests for TWAIT and the TMEMRD auto-interlock, driven
// end-to-end through the full TimingModel.
//
// Spec oracles:
//   * gpu_architectural_spec.md sec 2.5 (TWAIT: "the issuing warp is
//     ineligible for scheduling while its own outstanding-tensor counter is
//     greater than imm12"; issue-consumed, never dispatched).
//   * gpu_architectural_spec.md sec 4.3 / sec 8 (TMEMRD auto-interlock:
//     "ineligible while its own warp's outstanding-tensor counter is
//     nonzero"; per-warp only, no cross-warp rendezvous).
//   * gpu_architectural_spec.md sec 2.5's TWAIT+BARRIER idiom for cross-warp
//     TMEM producer/consumer handoff ("TWAIT (producer flush) -> BARRIER ->
//     consumers TMEMRD").
//
// See test_tensor_orchestrator.cpp's file header for the general
// observability notes (no direct Scoreboard/TensorUnit access through
// TimingModel) and the FETCH-masking pitfall that motivates measuring
// release cycles as "one past the LAST WAIT_TWAIT observation" rather than
// "the first transition away from it".
//
// Multi-warp programs in this file that place one warp's short block
// immediately before another warp's TENSOR-issuing block insert a padding
// run of harmless ADDIs between them. Fetch runs ahead of issue
// (instruction_buffer_depth slots) and was observed, while developing
// test_tensor_orchestrator.cpp, to still ISSUE a couple of instructions
// fetched past an already-issued ECALL before deactivation fully takes
// hold -- with no gap, a warp whose own block sits directly before another
// warp's live TMMA/TMEMLD/TMEMZ words can spuriously execute a few of them.
// The padding absorbs that overrun onto harmless no-ops instead.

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
uint32_t r_type(uint32_t funct7, uint32_t rs2, uint32_t rs1,
                uint32_t funct3, uint32_t rd, uint32_t opcode) {
    return (funct7 << 25) | (rs2 << 20) | (rs1 << 15) | (funct3 << 12) | (rd << 7) | opcode;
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
uint32_t SW(uint32_t rs2, uint32_t rs1, int32_t imm) {
    return s_type(imm, rs2, rs1, isa::FUNCT3_SW, isa::OP_STORE);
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
uint32_t TMEMRD(uint32_t rd, int32_t tmem_row) {
    return i_type(tmem_row, 0, isa::FUNCT3_TMEMRD, rd, isa::OP_TENSOR);
}
uint32_t TWAIT() {
    return i_type(0, 0, isa::FUNCT3_TWAIT, 0, isa::OP_TENSOR);
}
uint32_t BARRIER() {
    return i_type(0, 0, isa::FUNCT3_BARRIER, 0, isa::OP_SHLD);
}

struct TensorFixture {
    SimConfig config;
    FunctionalModel model;
    Stats stats;

    explicit TensorFixture(uint32_t num_warps = 1)
        : config(), model(config) {
        config.num_warps = num_warps;
        config.start_pc = 0;
        config.instruction_buffer_depth = 3;
        model = FunctionalModel(config);
    }

    void load_program(const std::vector<uint32_t>& instructions) {
        for (size_t i = 0; i < instructions.size(); ++i) {
            model.instruction_memory().write(static_cast<uint32_t>(i), instructions[i]);
        }
        model.init_kernel(config);
    }

    uint32_t reg(uint32_t warp, uint32_t lane, uint32_t r) const {
        return model.register_file().read(warp, lane, r);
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

// See test_tensor_orchestrator.cpp's twait_release_cycle for why "last
// observation + 1" (not "first transition away from") is the robust
// instrument here.
std::optional<uint64_t> twait_release_cycle(const RunResult& r, uint32_t warp) {
    std::optional<uint64_t> last_wait;
    for (const auto& rec : r.history) {
        if (rec.rest_reason[warp] == WarpRestReason::WAIT_TWAIT) last_wait = rec.cycle;
    }
    if (!last_wait.has_value()) return std::nullopt;
    return *last_wait + 1;
}

std::optional<uint32_t> pc_at_first_reason(const RunResult& r, uint32_t warp,
                                            WarpRestReason reason) {
    for (const auto& rec : r.history) {
        if (rec.rest_reason[warp] == reason) return rec.pc[warp];
    }
    return std::nullopt;
}

// Stage a 16x16 row-major INT8 tile into functional shared memory (spec sec
// 2.2: A[i][k] at base+i*16+k, B[k][j] at base+k*16+j -- identical layout).
template <typename Fn>
void stage_tile(SharedMemory& mem, uint32_t base, Fn value_at) {
    for (uint32_t row = 0; row < TENSOR_ARRAY_DIM; ++row) {
        for (uint32_t col = 0; col < TENSOR_ARRAY_DIM; ++col) {
            mem.write_byte(base + row * TENSOR_ARRAY_DIM + col,
                            static_cast<uint8_t>(value_at(row, col)));
        }
    }
}

}  // namespace

// ---------------------------------------------------------------------------
// Claim: TWAIT after a TMMA stalls the issuing warp until its own
// outstanding-tensor counter clears, then issues (spec sec 2.5).
// ---------------------------------------------------------------------------
TEST_CASE("TwaitInterlock: TWAIT after a TMMA stalls until the counter clears, "
          "then issues",
          "[integration][tensor][twait]") {
    TensorFixture f(1);
    f.load_program({
        TMMA_LO(0, 0, 5),
        TWAIT(),
        ECALL(),
    });

    RunResult r = run_and_record(f.config, f.model, f.stats, 5000);
    REQUIRE(r.completed);
    REQUIRE(f.stats.twait_stall_cycles > 0);
    REQUIRE(count_cycles_with_reason(r, 0, WarpRestReason::WAIT_TWAIT) > 0);
    REQUIRE(twait_release_cycle(r, 0).has_value());
    REQUIRE(f.stats.tensor_mma_count == 1);
}

// ---------------------------------------------------------------------------
// Claim: TWAIT with the counter already at (or below) the threshold costs
// NO stall cycles -- it issues immediately as a no-op (spec sec 2.5: "Once
// the counter is at or below imm12, the instruction issues ... as a
// no-op").
// ---------------------------------------------------------------------------
TEST_CASE("TwaitInterlock: TWAIT with an already-zero counter costs no stall cycles",
          "[integration][tensor][twait]") {
    TensorFixture f(1);
    f.load_program({
        TWAIT(),  // no preceding TMMA/TMEMLD/TMEMZ -- counter is 0 from reset
        ECALL(),
    });

    RunResult r = run_and_record(f.config, f.model, f.stats, 200);
    REQUIRE(r.completed);
    REQUIRE(f.stats.twait_stall_cycles == 0);
    REQUIRE(count_cycles_with_reason(r, 0, WarpRestReason::WAIT_TWAIT) == 0);
}

// ---------------------------------------------------------------------------
// Claim: TMEMRD auto-interlocks on its OWN warp's outstanding-tensor
// counter (spec sec 4.3/4.6.1/8) -- a TMEMRD issued right after a TMMA (no
// explicit TWAIT) is held at issue until the TMMA completes.
//
// Two independent signals, in order of how load-bearing they are for the
// TIMING claim under test:
//   1. (Primary, timing) pc_at_first_reason must name the TMEMRD's own
//      address -- proving the SPECIFIC instruction blocked at issue is the
//      TMEMRD, via WAIT_SCOREBOARD (the auto-interlock shares the ordinary
//      RAW/WAW scoreboard gate's outcome/rest-reason). This assertion would
//      fail if the interlock check were removed (TMEMRD would issue
//      immediately, one cycle after the TMMA, and never show up blocked at
//      all) or misattributed to gate a DIFFERENT instruction.
//   2. (Secondary, functional wiring only) the values landed in x10 must
//      match the independently-computed GEMM reference. This assertion is
//      explicitly flagged oracle-carried: the functional model executes
//      TMMA's accumulate eagerly (at issue, in program order) regardless of
//      when the TIMING model exposes it, so the value would still be
//      correct even with the interlock gate completely deleted -- it is
//      included only to confirm the TMEMRD is wired to the right TMEM row,
//      not as evidence the interlock works.
// ---------------------------------------------------------------------------
TEST_CASE("TwaitInterlock: TMEMRD right after a TMMA (no TWAIT) is held at issue "
          "by the auto-interlock until the TMMA completes",
          "[integration][tensor][twait]") {
    TensorFixture f(1);
    const uint32_t a_base = 0;
    const uint32_t b_base = 512;
    f.config.kernel_args[0] = a_base;  // x1
    f.config.kernel_args[1] = b_base;  // x2
    f.model = FunctionalModel(f.config);

    f.load_program({
        TMMA_LO(/*b_base_field=*/2, /*a_base=*/1, /*row=*/5),
        TMEMRD(/*rd=*/10, /*row=*/5),
        ECALL(),
    });
    // A is a scaled identity (A[i][i]=2, else 0); B is constant 3. Output
    // row i, col j (LO half) = A[i][i]*B[i][j] = 6 for every i,j. Staged
    // AFTER load_program(): FunctionalModel::init_kernel() (called
    // both by the constructor and again by load_program(), matching the
    // reload convention used throughout this file and the barrier/shared-
    // memory integration test fixtures) zeroes the scratchpad on every
    // kernel launch (spec sec 6.6) -- staging any earlier would be silently
    // wiped before the TimingModel ever runs.
    auto a_val = [](uint32_t i, uint32_t k) -> int8_t { return (i == k) ? 2 : 0; };
    auto b_val = [](uint32_t, uint32_t) -> int8_t { return 3; };
    stage_tile(f.model.shared_memory(), a_base, a_val);
    stage_tile(f.model.shared_memory(), b_base, b_val);

    RunResult r = run_and_record(f.config, f.model, f.stats, 5000);
    REQUIRE(r.completed);

    // Primary timing claim: the interlock actually engaged, and blocked
    // exactly the TMEMRD (program index 1, byte offset 4).
    auto blocked_pc = pc_at_first_reason(r, 0, WarpRestReason::WAIT_SCOREBOARD);
    REQUIRE(blocked_pc.has_value());
    REQUIRE(*blocked_pc == 1 * 4);
    REQUIRE(count_cycles_with_reason(r, 0, WarpRestReason::WAIT_SCOREBOARD) > 0);

    // Secondary (oracle-carried, wiring-only) correctness check.
    for (uint32_t lane = 0; lane < 16; ++lane) {
        REQUIRE(f.reg(0, lane, 10) == 6);
    }
    for (uint32_t lane = 16; lane < WARP_SIZE; ++lane) {
        REQUIRE(f.reg(0, lane, 10) == 0);  // HI half untouched (only TMMA.LO issued)
    }
}

// ---------------------------------------------------------------------------
// Claim: the auto-interlock is PER-WARP ONLY -- "TMEMRD observes only the
// issuing warp's own counter" (spec sec 2.5/4.3/8). A second warp's TMEMRD,
// whose OWN counter is zero, must never be blocked merely because a
// DIFFERENT warp has an outstanding TMMA.
// ---------------------------------------------------------------------------
TEST_CASE("TwaitInterlock: a second warp's TMEMRD is not blocked by another warp's "
          "outstanding TMMA",
          "[integration][tensor][twait]") {
    TensorFixture f(2);

    std::vector<uint32_t> prog;
    prog.push_back(CSRRS_FROM_X0(6, isa::CSR_WARP_ID));  // 0x00
    prog.push_back(BNE(6, 0, 0));                        // 0x04 (patched below)
    prog.push_back(TMMA_LO(0, 0, 5));                    // warp 0: TMMA + TWAIT
    prog.push_back(TWAIT());
    prog.push_back(ECALL());
    for (int i = 0; i < 6; ++i) prog.push_back(ADDI(5, 5, 1));  // overrun padding
    const size_t warp1_block_start = prog.size();
    prog[1] = BNE(6, 0, static_cast<int32_t>((warp1_block_start - 1) * 4));
    prog.push_back(TMEMRD(10, 0));                       // warp 1: bare TMEMRD, no TMMA of its own
    prog.push_back(ECALL());

    const uint32_t tmemrd_pc = static_cast<uint32_t>(warp1_block_start * 4);

    f.load_program(prog);
    RunResult r = run_and_record(f.config, f.model, f.stats, 5000);
    REQUIRE(r.completed);

    // Warp 0 genuinely blocked (sanity: the fixture is exercising a real
    // outstanding-tensor window while warp 1 attempts its TMEMRD).
    REQUIRE(count_cycles_with_reason(r, 0, WarpRestReason::WAIT_TWAIT) > 0);
    // Load-bearing negative-space assertion: warp 1's TMEMRD (at
    // tmemrd_pc) is NEVER gated by WAIT_SCOREBOARD -- if the interlock
    // accidentally read a shared/global counter instead of the issuing
    // warp's own, it would stall here too. (Not a blanket
    // count-with-reason == 0: warp 1 also runs the same CSRRS -> BNE
    // preamble as warp 0, which legitimately incurs its own ORDINARY
    // WAIT_SCOREBOARD RAW-hazard cycle waiting for x6's CSR read to commit
    // -- that is unrelated to the auto-interlock and must not be
    // conflated with it.)
    bool tmemrd_ever_blocked = false;
    for (const auto& rec : r.history) {
        if (rec.rest_reason[1] == WarpRestReason::WAIT_SCOREBOARD && rec.pc[1] == tmemrd_pc) {
            tmemrd_ever_blocked = true;
            break;
        }
    }
    REQUIRE_FALSE(tmemrd_ever_blocked);
}

// ---------------------------------------------------------------------------
// Claim: the TWAIT + BARRIER producer/consumer idiom (spec sec 2.5/9.1)
// safely hands a TMEM row from a producer warp to a consumer warp: warp 0
// TMMAs into TMEM, TWAITs (draining its own outstanding counter to 0),
// then BARRIERs; warp 1 BARRIERs, then TMEMRDs the row and stores it to
// global memory. Correctness end-to-end (functional-model wiring across the
// full handoff), plus confirmation both synchronization primitives actually
// engaged (non-trivial stalls on both sides), not a fast-pathed no-op.
// ---------------------------------------------------------------------------
TEST_CASE("TwaitInterlock: TWAIT+BARRIER idiom safely hands a TMEM row from "
          "producer to consumer warp",
          "[integration][tensor][twait][barrier]") {
    TensorFixture f(2);
    const uint32_t a_base = 0;
    const uint32_t b_base = 512;
    const uint32_t global_base = 0x4000;
    f.config.kernel_args[0] = a_base;      // x1
    f.config.kernel_args[1] = b_base;      // x2
    f.config.kernel_args[2] = global_base; // x3
    f.model = FunctionalModel(f.config);

    constexpr int32_t kRow = 20;

    std::vector<uint32_t> prog;
    prog.push_back(CSRRS_FROM_X0(6, isa::CSR_WARP_ID));  // 0x00
    prog.push_back(BNE(6, 0, 0));                        // 0x04 (patched below)
    // Producer (warp 0): TMMA, TWAIT (drain), BARRIER, ECALL.
    prog.push_back(TMMA_LO(/*b_base_field=*/2, /*a_base=*/1, kRow));
    prog.push_back(TWAIT());
    prog.push_back(BARRIER());
    prog.push_back(ECALL());
    for (int i = 0; i < 6; ++i) prog.push_back(ADDI(5, 5, 1));  // overrun padding
    const size_t warp1_block_start = prog.size();
    prog[1] = BNE(6, 0, static_cast<int32_t>((warp1_block_start - 1) * 4));
    // Consumer (warp 1): BARRIER, TMEMRD, per-lane address, SW, ECALL.
    prog.push_back(BARRIER());
    prog.push_back(TMEMRD(/*rd=*/10, kRow));
    prog.push_back(CSRRS_FROM_X0(7, isa::CSR_LANE_ID));  // x7 = lane_id
    prog.push_back(ADDI(9, 0, 4));                       // x9 = 4 (stride bytes)
    prog.push_back(MUL(8, 7, 9));                        // x8 = lane_id * 4
    prog.push_back(ADD(3, 3, 8));                        // x3 = global_base + lane_id*4
    prog.push_back(SW(10, 3, 0));                        // mem[x3] = x10
    prog.push_back(ECALL());

    f.load_program(prog);
    // Staged AFTER load_program() -- see the comment in the TMEMRD
    // auto-interlock test above (init_kernel() zeroes the scratchpad on
    // every kernel launch, spec sec 6.6).
    auto a_val = [](uint32_t i, uint32_t k) -> int8_t { return (i == k) ? 2 : 0; };
    auto b_val = [](uint32_t, uint32_t) -> int8_t { return 3; };
    stage_tile(f.model.shared_memory(), a_base, a_val);
    stage_tile(f.model.shared_memory(), b_base, b_val);

    RunResult r = run_and_record(f.config, f.model, f.stats, 5000);
    REQUIRE(r.completed);

    // Both synchronization primitives actually engaged.
    REQUIRE(f.stats.twait_stall_cycles > 0);
    REQUIRE(f.stats.barrier_arrivals == 2);
    REQUIRE(f.stats.barrier_releases == 1);
    REQUIRE((f.stats.warp_stall_barrier[0] + f.stats.warp_stall_barrier[1]) > 0);

    // Correctness: every lane's stored global value matches the
    // independently-derived GEMM reference (6 for lanes 0-15, the LO half;
    // 0 for lanes 16-31, the never-written HI half).
    for (uint32_t lane = 0; lane < 16; ++lane) {
        REQUIRE(f.model.memory().read32(global_base + lane * 4) == 6u);
    }
    for (uint32_t lane = 16; lane < WARP_SIZE; ++lane) {
        REQUIRE(f.model.memory().read32(global_base + lane * 4) == 0u);
    }
}

// ---------------------------------------------------------------------------
// Claim (a) -- ISSUE-STAGE RAW gate on TMMA's rd-FIELD register (spec sec
// 2.2, 4.3, 8): "The scoreboard treats the register named by the `rd` field
// as an ordinary RAW source (§8), not a WAW destination." Decode routes the
// rd-field bits (the weight SMEM base, b_base) onto the rs2 gather path, so
// the issue-stage scoreboard must hold a TMMA whose rd-field names a register
// with an in-flight write until that write commits -- exactly as it would for
// an ordinary rs2 source.
//
// The decode-level field mux is already covered by test_decoder.cpp's
// "TMMA.LO field mux". This test binds the MISSING half: that the WARP
// SCHEDULER actually gates issue on the rd-field register.
//
// Instrument (mirrors the TMEMRD auto-interlock test above): the specific
// instruction blocked at issue is identified by WAIT_SCOREBOARD carrying the
// TMMA's own PC, plus an issue-cycle delta against a control program whose
// long-latency producer writes an UNRELATED register. The delta must equal
// the producer's remaining scoreboard-pending window (the count of
// WAIT_SCOREBOARD cycles the TMMA rests). This is NOT oracle-carried: the
// functional model computes the same TMEM values whether or not the RAW gate
// engages, so deleting the gate (or stubbing timing to 0 cycles) leaves the
// values correct but collapses the delta to 0 and removes the WAIT_SCOREBOARD
// span -- both asserted-against here.
//
// Registers: the producer is MUL x5,x0,x0 (result 0, a genuine long-latency
// GPRF writer that marks x5 pending for its full pipeline window). x5 is then
// the TMMA's rd-field / b_base -- value 0 is a valid SMEM base, and the tile
// read from zeroed SMEM into a fresh TMEM row is well-defined. End with
// TWAIT + ECALL to drain, matching this file's other tensor programs.
// ---------------------------------------------------------------------------
TEST_CASE("TwaitInterlock: TMMA's rd-field register is RAW-gated at issue by an "
          "in-flight producer write",
          "[integration][tensor][twait][scoreboard]") {
    // Program under test: producer writes x5, then a TMMA whose rd FIELD
    // (b_base) names x5. The TMMA (program index 1, byte 4) must stall at
    // issue on WAIT_SCOREBOARD until the MUL's write to x5 commits.
    TensorFixture ft(1);
    ft.load_program({
        MUL(/*rd=*/5, /*rs1=*/0, /*rs2=*/0),         // long-latency writer of x5
        TMMA_LO(/*b_base_field=*/5, /*a_base=*/0, /*row=*/5),  // rd field == x5 -> rs2
        TWAIT(),
        ECALL(),
    });
    RunResult rt = run_and_record(ft.config, ft.model, ft.stats, 5000);
    REQUIRE(rt.completed);

    // The RAW gate engaged, and it blocked exactly the TMMA -- not the MUL
    // (which has no pending source) and not the TWAIT. pc_at_first_reason
    // names the FIRST WAIT_SCOREBOARD-blocked instruction; it must be the
    // TMMA at byte 4. Fails if the rd-field register is not RAW-checked
    // (TMMA would issue one cycle after MUL, never blocked at all).
    auto blocked_pc = pc_at_first_reason(rt, 0, WarpRestReason::WAIT_SCOREBOARD);
    REQUIRE(blocked_pc.has_value());
    REQUIRE(*blocked_pc == 1u * 4u);
    const uint64_t raw_stall_cycles =
        count_cycles_with_reason(rt, 0, WarpRestReason::WAIT_SCOREBOARD);
    REQUIRE(raw_stall_cycles > 0);
    REQUIRE(ft.stats.tensor_mma_count == 1);

    // Control: identical structure, but the producer writes an UNRELATED
    // register (x6). x5 is never made pending, so the TMMA's rd-field RAW
    // check passes and it issues without a scoreboard stall.
    TensorFixture fc(1);
    fc.load_program({
        MUL(/*rd=*/6, /*rs1=*/0, /*rs2=*/0),         // writes x6, NOT x5
        TMMA_LO(/*b_base_field=*/5, /*a_base=*/0, /*row=*/5),
        TWAIT(),
        ECALL(),
    });
    RunResult rc = run_and_record(fc.config, fc.model, fc.stats, 5000);
    REQUIRE(rc.completed);

    // The TMMA's PC (byte 4) is NEVER scoreboard-blocked in the control.
    bool tmma_blocked_in_control = false;
    for (const auto& rec : rc.history) {
        if (rec.rest_reason[0] == WarpRestReason::WAIT_SCOREBOARD && rec.pc[0] == 1u * 4u) {
            tmma_blocked_in_control = true;
            break;
        }
    }
    REQUIRE_FALSE(tmma_blocked_in_control);

    // Issue-cycle delta: the test and control differ ONLY in which register
    // the producer writes (x5 vs x6), so the extra time the test takes to
    // complete is exactly the delay the rd-field RAW dependency injects. The
    // RAW hazard shifts the whole downstream timeline (TMMA issue -> tensor
    // completion -> TWAIT release -> ECALL), so the delta is strictly
    // positive. Deleting the rd-field RAW gate collapses it to 0.
    //
    // The delta (the full producer pending window seen from completion) is
    // >= the visible WAIT_SCOREBOARD span, not equal to it: part of the
    // producer's outstanding write is absorbed upstream as WAIT_WRITEBACK /
    // frontend warmup before the TMMA ever reaches the front of the issue
    // buffer where the scoreboard check runs, so only the tail of the window
    // is attributed to WAIT_SCOREBOARD at the TMMA's PC. Both quantities are
    // strictly positive iff the rd-field RAW gate engaged.
    const uint64_t test_last = rt.history.back().cycle;
    const uint64_t ctrl_last = rc.history.back().cycle;
    REQUIRE(test_last > ctrl_last);
    REQUIRE(test_last - ctrl_last >= raw_stall_cycles);
}

// ---------------------------------------------------------------------------
// Claim (b) -- TMMA's rd-field register is NOT a WAW destination and is NEVER
// marked pending at issue (spec sec 2.2, 4.3, 8: "not a WAW destination (the
// instruction has `has_rd = false`)"). This is the DEADLOCK-revealing
// direction and is genuinely a timing test, not oracle-carried: if the
// scheduler wrongly marked the rd-field register (x5) pending at TMMA issue,
// that pending bit would never clear -- the TMMA runs on the off-arbiter
// tensor orchestrator and never takes a GPRF writeback (spec sec 4.7), so
// nothing would ever call clear_pending(x5). A following instruction that
// WRITES x5 would then WAW-stall forever and the warp could never reach its
// ECALL, hanging the run to the cycle cap.
//
// Program: TMMA (rd field == x5), then ADDI x5,x0,42 (a plain GPRF writer of
// x5), then TWAIT + ECALL. The run must COMPLETE, the ADDI (index 1, byte 4)
// must never rest on WAIT_SCOREBOARD attributable to x5, and x5 must end at
// 42 (proving the ADDI actually issued and committed). Every one of these
// fails if the rd-field register were spuriously marked pending.
// ---------------------------------------------------------------------------
TEST_CASE("TwaitInterlock: TMMA does not mark its rd-field register pending; a "
          "following writer of that register issues without deadlock",
          "[integration][tensor][twait][scoreboard]") {
    TensorFixture f(1);
    f.load_program({
        TMMA_LO(/*b_base_field=*/5, /*a_base=*/0, /*row=*/5),  // rd field == x5
        ADDI(/*rd=*/5, /*rs1=*/0, /*imm=*/42),                 // writes x5
        TWAIT(),
        ECALL(),
    });
    RunResult r = run_and_record(f.config, f.model, f.stats, 5000);

    // Load-bearing deadlock detector: had the TMMA marked x5 pending, the
    // ADDI's WAW check would never clear and the warp would hang to the cap.
    REQUIRE(r.completed);
    REQUIRE(f.stats.tensor_mma_count == 1);

    // Negative-space: the ADDI (byte 4, writes x5) is never scoreboard-gated
    // -- there is no in-flight write to x5 for it to WAW against, precisely
    // because the TMMA did not create one.
    bool addi_ever_blocked = false;
    for (const auto& rec : r.history) {
        if (rec.rest_reason[0] == WarpRestReason::WAIT_SCOREBOARD && rec.pc[0] == 1u * 4u) {
            addi_ever_blocked = true;
            break;
        }
    }
    REQUIRE_FALSE(addi_ever_blocked);

    // The ADDI actually issued and committed its write (all lanes; ADDI is
    // warp-uniform here since rs1 == x0).
    for (uint32_t lane = 0; lane < WARP_SIZE; ++lane) {
        REQUIRE(f.reg(0, lane, 5) == 42u);
    }
}
