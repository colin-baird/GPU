// Integration tests for TWAIT and the ungated-TMEMRD readback contract,
// driven end-to-end through the full TimingModel.
//
// Spec oracles:
//   * gpu_architectural_spec.md sec 2.5 (TWAIT: "the issuing warp is
//     ineligible for scheduling while its own outstanding-tensor counter is
//     greater than imm12"; issue-consumed, never dispatched).
//   * gpu_architectural_spec.md sec 4.3 / sec 7.1 / sec 8 (TMEMRD has NO
//     issue gate -- it issues like any ALU-path op at any outstanding-tensor
//     count; a read of a row one of the issuing warp's own not-yet-retired
//     TMMA/TMEMLD/TMEMZ ops targets returns an UNPREDICTABLE value, and the
//     software discipline is an explicit TWAIT whose threshold guarantees
//     those rows retired. Per-warp only, no cross-warp rendezvous).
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
#include "rv32_encode.h"

#include <array>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <vector>

using namespace gpu_sim;

namespace {

uint32_t TMMA_LO(uint32_t b_base_field, uint32_t a_base, int32_t tmem_row) {
    return i_type(tmem_row, a_base, isa::FUNCT3_TMMA_LO, b_base_field, isa::OP_TENSOR);
}
uint32_t TMEMRD(uint32_t rd, int32_t tmem_row) {
    return i_type(tmem_row, 0, isa::FUNCT3_TMEMRD, rd, isa::OP_TENSOR);
}
uint32_t TWAIT() {
    return i_type(0, 0, isa::FUNCT3_TWAIT, 0, isa::OP_TENSOR);
}
// TWAIT with an explicit unsigned wait threshold (wait_group(N), spec sec 2.5).
uint32_t TWAIT_GROUP(int32_t threshold) {
    return i_type(threshold, 0, isa::FUNCT3_TWAIT, 0, isa::OP_TENSOR);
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

// Stage a 16x16 INT8 tile into functional shared memory per spec sec 2.2:
// logical row r at the swizzled chunk isa::tensor_tile_row_addr(base, r)
// (A and B use the identical layout).
template <typename Fn>
void stage_tile(SharedMemory& mem, uint32_t base, Fn value_at) {
    for (uint32_t row = 0; row < TENSOR_ARRAY_DIM; ++row) {
        const uint32_t row_addr = isa::tensor_tile_row_addr(base, row);
        for (uint32_t col = 0; col < TENSOR_ARRAY_DIM; ++col) {
            mem.write_byte(row_addr + col,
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
// Shared staging for the readback-contract cases below: A is a scaled
// identity (A[i][i]=2, else 0), B is constant 3, so a TMMA.LO's output row i,
// col j = A[i][i]*B[i][j] = 6 for every i,j in the LO half.
//
// Staged AFTER load_program(): FunctionalModel::init_kernel() (called both by
// the constructor and again by load_program(), matching the reload convention
// used throughout this file and the barrier/shared-memory integration test
// fixtures) zeroes the scratchpad on every kernel launch (spec sec 6.6) --
// staging any earlier would be silently wiped before the TimingModel runs.
// ---------------------------------------------------------------------------
namespace {

constexpr uint32_t kABase = 0;
constexpr uint32_t kBBase = 512;

void stage_gemm_operands(FunctionalModel& model) {
    auto a_val = [](uint32_t i, uint32_t k) -> int8_t { return (i == k) ? 2 : 0; };
    auto b_val = [](uint32_t, uint32_t) -> int8_t { return 3; };
    stage_tile(model.shared_memory(), kABase, a_val);
    stage_tile(model.shared_memory(), kBBase, b_val);
}

// x1 = A base, x2 = B base (the operand registers every TMMA_LO below names).
void set_operand_args(TensorFixture& f) {
    f.config.kernel_args[0] = kABase;
    f.config.kernel_args[1] = kBBase;
    f.model = FunctionalModel(f.config);
}

bool blocked_at_pc(const RunResult& r, uint32_t warp, WarpRestReason reason, uint32_t pc) {
    for (const auto& rec : r.history) {
        if (rec.rest_reason[warp] == reason && rec.pc[warp] == pc) return true;
    }
    return false;
}

}  // namespace

// ---------------------------------------------------------------------------
// Claim (a) -- NO GATE, DISJOINT ROW. TMEMRD has no issue gate of its own
// (spec sec 4.3): with the warp's outstanding-tensor counter nonzero it still
// issues in program order, and a read of a row NOT covered by any in-flight
// same-warp write returns the committed value (spec sec 7.1: read-during-
// write of a different row is defined).
//
// Program shape is the Phase-3 accumulator-parity idiom in miniature: drain
// row 5, launch a second TMMA into the disjoint rows 40..55, then read row 5
// while that second tile is in flight.
//
// Not oracle-carried on the timing side: the deleted gate would have held the
// TMEMRD at WAIT_SCOREBOARD until the second TMMA completed, which the
// negative-space assertion on its PC rules out, and tmemrd_issued_nonzero_count
// == 1 positively witnesses that the read really did issue at a nonzero count.
// The x10 value check IS oracle-carried (the functional model accumulates at
// issue in program order regardless) and is included only to confirm the read
// is wired to the right TMEM row.
// ---------------------------------------------------------------------------
TEST_CASE("TwaitInterlock: TMEMRD of a disjoint row issues immediately at a nonzero "
          "outstanding count and returns the committed value",
          "[integration][tensor][twait][tmemrd_contract]") {
    TensorFixture f(1);
    set_operand_args(f);

    f.load_program({
        TMMA_LO(/*b_base_field=*/2, /*a_base=*/1, /*row=*/5),   // idx 0: rows 5..20
        TWAIT(),                                                // idx 1: row 5 retires
        TMMA_LO(/*b_base_field=*/2, /*a_base=*/1, /*row=*/40),  // idx 2: rows 40..55
        TMEMRD(/*rd=*/10, /*row=*/5),                           // idx 3 (pc 12)
        TWAIT(),                                                // idx 4
        ECALL(),
    });
    stage_gemm_operands(f.model);

    RunResult r = run_and_record(f.config, f.model, f.stats, 5000);
    REQUIRE(r.completed);
    REQUIRE(f.stats.tensor_mma_count == 2);

    // The read issued with the second TMMA still outstanding...
    REQUIRE(f.stats.tmemrd_issued_nonzero_count == 1);
    // ...on a row that TMMA does not target, so it is contract-legal.
    REQUIRE(f.stats.tmemrd_hazard_violations == 0);
    // ...and was never held at issue (pc = idx 3 * 4 = 12).
    REQUIRE_FALSE(blocked_at_pc(r, 0, WarpRestReason::WAIT_SCOREBOARD, 3u * 4u));

    // Wiring check (oracle-carried): row 5's committed LO half.
    for (uint32_t lane = 0; lane < 16; ++lane) {
        REQUIRE(f.reg(0, lane, 10) == 6);
    }
    for (uint32_t lane = 16; lane < WARP_SIZE; ++lane) {
        REQUIRE(f.reg(0, lane, 10) == 0);  // HI half untouched (only TMMA.LO issued)
    }
}

// ---------------------------------------------------------------------------
// Claim (b) -- PENDING ROW IS A CONTRACT VIOLATION. The same program without
// the drain reads row 5 while the TMMA that writes rows 5..20 is still
// enqueued. Hardware returns UNPREDICTABLE data (spec sec 4.3/7.1); the
// simulator cannot show that (the functional model accumulates at issue in
// program order and hands back the settled value), so the TmemHazardTracker
// is the only witness. Both of its modes are pinned here:
//   * SimConfig::tmemrd_hazard_fatal = true (the DEFAULT): the run aborts
//     with std::runtime_error at the offending issue.
//   * false: the run completes and the violation is counted instead.
// The non-fatal arm is what makes the fatal arm non-vacuous -- it shows the
// program is otherwise a perfectly ordinary, completing kernel.
// ---------------------------------------------------------------------------
TEST_CASE("TwaitInterlock: TMEMRD of a row a same-warp TMMA still has pending trips "
          "the hazard checker (fatal and non-fatal modes)",
          "[integration][tensor][twait][tmemrd_contract]") {
    const std::vector<uint32_t> violating_program = {
        TMMA_LO(/*b_base_field=*/2, /*a_base=*/1, /*row=*/5),  // rows 5..20
        TMEMRD(/*rd=*/10, /*row=*/5),                          // no drain: pending
        TWAIT(),
        ECALL(),
    };

    SECTION("fatal mode (the default) aborts the run") {
        TensorFixture f(1);
        REQUIRE(f.config.tmemrd_hazard_fatal);  // pin the default itself
        set_operand_args(f);
        f.load_program(violating_program);
        stage_gemm_operands(f.model);

        REQUIRE_THROWS_AS(run_and_record(f.config, f.model, f.stats, 5000),
                          std::runtime_error);
        REQUIRE(f.stats.tmemrd_hazard_violations == 1);
    }

    SECTION("non-fatal mode counts the violation and completes") {
        TensorFixture f(1);
        f.config.tmemrd_hazard_fatal = false;
        set_operand_args(f);
        f.load_program(violating_program);
        stage_gemm_operands(f.model);

        RunResult r = run_and_record(f.config, f.model, f.stats, 5000);
        REQUIRE(r.completed);
        REQUIRE(f.stats.tensor_mma_count == 1);
        REQUIRE(f.stats.tmemrd_issued_nonzero_count == 1);
        REQUIRE(f.stats.tmemrd_hazard_violations == 1);
        // The read was never held at issue either -- the violation is exactly
        // "it issued when it should not have" (pc = idx 1 * 4 = 4).
        REQUIRE_FALSE(blocked_at_pc(r, 0, WarpRestReason::WAIT_SCOREBOARD, 1u * 4u));
    }
}

// ---------------------------------------------------------------------------
// Claim (c) -- WAIT-GROUP PARTIAL DRAIN THEN READ OF THE RETIRED PREFIX. The
// wait_group threshold is a precise row-safety predicate because the
// orchestrator retires a warp's TMEM writes in program order (spec sec 4.6.1):
// with three TMMAs enqueued, `TWAIT 2` releases once the counter is <= 2, i.e.
// once the OLDEST has retired -- so reading that first tile's row is safe
// while the other two are still in flight.
//
// This is the discipline Phase 3's shadowed epilog is built on, and it is the
// case the checker must NOT flag: violations stay 0 while
// tmemrd_issued_nonzero_count is positive (the read genuinely happened with
// tensor ops outstanding, not after an accidental full drain).
// ---------------------------------------------------------------------------
TEST_CASE("TwaitInterlock: a wait-group partial drain makes the retired prefix's rows "
          "safe to read while later ops are still in flight",
          "[integration][tensor][twait][wait_group][tmemrd_contract]") {
    TensorFixture f(1);
    set_operand_args(f);

    f.load_program({
        TMMA_LO(/*b_base_field=*/2, /*a_base=*/1, /*row=*/5),   // rows 5..20
        TMMA_LO(/*b_base_field=*/2, /*a_base=*/1, /*row=*/40),  // rows 40..55
        TMMA_LO(/*b_base_field=*/2, /*a_base=*/1, /*row=*/80),  // rows 80..95
        TWAIT_GROUP(/*threshold=*/2),  // releases once the OLDEST has retired
        TMEMRD(/*rd=*/10, /*row=*/5),  // the retired prefix's row
        TWAIT(),
        ECALL(),
    });
    stage_gemm_operands(f.model);

    RunResult r = run_and_record(f.config, f.model, f.stats, 5000);
    REQUIRE(r.completed);
    REQUIRE(f.stats.tensor_mma_count == 3);

    // The partial drain really was partial: the read issued with the two
    // younger TMMAs still outstanding, and no row it touched was pending.
    REQUIRE(f.stats.tmemrd_issued_nonzero_count == 1);
    REQUIRE(f.stats.tmemrd_hazard_violations == 0);

    // The value read is the retired tile's, not zero.
    for (uint32_t lane = 0; lane < 16; ++lane) {
        REQUIRE(f.reg(0, lane, 10) == 6);
    }
}

// ---------------------------------------------------------------------------
// Claim: the readback contract is PER-WARP ONLY (spec sec 2.5/4.3/7.1/8).
// A second warp's TMEMRD must never be blocked, nor flagged by the hazard
// checker, merely because a DIFFERENT warp has an outstanding TMMA -- even
// when it reads exactly the row that TMMA is writing. Cross-warp TMEM races
// are the program's responsibility (sec 7.1), ordered by TWAIT + BARRIER
// (the case below this one), not by anything per-warp.
//
// Warp 1 therefore reads row 5 -- inside the 16 rows (5..20) warp 0's
// in-flight TMMA sweeps. With tmemrd_hazard_fatal defaulting to true, a
// checker that tracked pending rows globally instead of per warp would abort
// this run outright; a scheduler gate that read a shared counter would stall
// warp 1's TMEMRD at WAIT_SCOREBOARD. Both are asserted against.
// ---------------------------------------------------------------------------
TEST_CASE("TwaitInterlock: a second warp's TMEMRD is not blocked by another warp's "
          "outstanding TMMA",
          "[integration][tensor][twait]") {
    TensorFixture f(2);

    std::vector<uint32_t> prog;
    prog.push_back(CSRRS(6, isa::CSR_WARP_ID));  // 0x00
    prog.push_back(BNE(6, 0, 0));                        // 0x04 (patched below)
    prog.push_back(TMMA_LO(0, 0, 5));                    // warp 0: TMMA + TWAIT
    prog.push_back(TWAIT());
    prog.push_back(ECALL());
    for (int i = 0; i < 6; ++i) prog.push_back(ADDI(5, 5, 1));  // overrun padding
    const size_t warp1_block_start = prog.size();
    prog[1] = BNE(6, 0, static_cast<int32_t>((warp1_block_start - 1) * 4));
    // warp 1: bare TMEMRD of row 5 -- inside warp 0's in-flight TMMA sweep,
    // but warp 1 has no tensor op of its own.
    prog.push_back(TMEMRD(10, 5));
    prog.push_back(ECALL());

    const uint32_t tmemrd_pc = static_cast<uint32_t>(warp1_block_start * 4);

    f.load_program(prog);
    RunResult r = run_and_record(f.config, f.model, f.stats, 5000);
    REQUIRE(r.completed);

    // Warp 0 genuinely blocked (sanity: the fixture is exercising a real
    // outstanding-tensor window while warp 1 attempts its TMEMRD).
    REQUIRE(count_cycles_with_reason(r, 0, WarpRestReason::WAIT_TWAIT) > 0);
    // Load-bearing negative-space assertion: warp 1's TMEMRD (at
    // tmemrd_pc) is NEVER gated by WAIT_SCOREBOARD -- if some gate read a
    // shared/global outstanding-tensor counter instead of the issuing warp's
    // own, it would stall here. (Not a blanket count-with-reason == 0: warp 1
    // also runs the same CSRRS -> BNE preamble as warp 0, which legitimately
    // incurs its own ORDINARY WAIT_SCOREBOARD RAW-hazard cycle waiting for
    // x6's CSR read to commit -- unrelated, and must not be conflated.)
    bool tmemrd_ever_blocked = false;
    for (const auto& rec : r.history) {
        if (rec.rest_reason[1] == WarpRestReason::WAIT_SCOREBOARD && rec.pc[1] == tmemrd_pc) {
            tmemrd_ever_blocked = true;
            break;
        }
    }
    REQUIRE_FALSE(tmemrd_ever_blocked);

    // The hazard checker is per-warp too: warp 1 read a row warp 0 had
    // pending and that is NOT a violation (spec sec 7.1 -- cross-warp races
    // are the program's responsibility, ordered by TWAIT + BARRIER). Under
    // the default fatal mode a global tracker would have thrown before ever
    // reaching this line; the counter assertion pins it either way.
    REQUIRE(f.stats.tmemrd_hazard_violations == 0);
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
    prog.push_back(CSRRS(6, isa::CSR_WARP_ID));  // 0x00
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
    prog.push_back(CSRRS(7, isa::CSR_LANE_ID));  // x7 = lane_id
    prog.push_back(ADDI(9, 0, 4));                       // x9 = 4 (stride bytes)
    prog.push_back(MUL(8, 7, 9));                        // x8 = lane_id * 4
    prog.push_back(ADD(3, 3, 8));                        // x3 = global_base + lane_id*4
    prog.push_back(SW(10, 3, 0));                        // mem[x3] = x10
    prog.push_back(ECALL());

    f.load_program(prog);
    // Staged AFTER load_program() -- see stage_gemm_operands()'s comment
    // above (init_kernel() zeroes the scratchpad on every kernel launch,
    // spec sec 6.6).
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
// Instrument (a genuine WAIT_SCOREBOARD gate, unlike TMEMRD's deleted one):
// the specific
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
