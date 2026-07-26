// Adversarial timing tests for TWAIT's wait_group(N) semantics, driven
// end-to-end through the full TimingModel (real scheduler, operand collector,
// TensorUnit -- not unit-level poking).
//
// What changed: TWAIT's 12-bit immediate is now an UNSIGNED wait threshold.
// A warp at `TWAIT imm=N` is held while its own outstanding-tensor counter is
// `> N`, and is issue-consumed the first scan the counter is `<= N`. imm=0 is
// the unchanged full-drain case. These tests bind the NEW behavior against
// spec sec 2.5 / 4.3 / 8.
//
// Spec oracles:
//   * gpu_architectural_spec.md sec 2.5 ("the issuing warp is ineligible while
//     its own outstanding-tensor counter is greater than imm12; once the
//     counter is at or below imm12, the instruction issues as a no-op";
//     "imm12 is an unsigned wait threshold ... imm=0 is a full drain").
//   * gpu_architectural_spec.md sec 4.3 (TWAIT / TMEMRD issue-stage gates on
//     the per-warp outstanding-tensor counter).
//   * gpu_architectural_spec.md sec 4.6.1 (orchestrator: strictly serialized
//     FIFO completions, 16-cycle steady-state back-to-back spacing).
//   * gpu_architectural_spec.md sec 8 (counter incremented at
//     TMMA/TMEMLD/TMEMZ issue, decremented by the orchestrator's backward
//     completion wire).
//
// ---------------------------------------------------------------------------
// Observability note (mirrors test_tensor_orchestrator.cpp's file header):
// TimingModel exposes no direct Scoreboard read, so the outstanding-tensor
// counter is probed INDIRECTLY through:
//   (a) Stats::tensor_mma_count -- +1 per TMMA completion (not TMEMLD/TMEMZ);
//       its per-cycle deltas give the ordered TMMA completion cycles.
//   (b) snapshot rest_reason == WAIT_TWAIT -- exactly the cycles the scheduler
//       holds a warp at its TWAIT gate; "last WAIT_TWAIT cycle + 1" is the
//       release cycle (see twait_release_cycle's comment on FETCH masking,
//       carried over from test_tensor_orchestrator.cpp).
//   (c) Stats::twait_stall_cycles -- scheduler scans spent held at any TWAIT
//       gate; the primary "did the gate engage at all" probe.
// None of these are oracle-carried: a stubbed 0-cycle tensor unit, a removed
// gate, or a broken counter would collapse the WAIT_TWAIT span / stall count /
// completion timeline that every assertion below pins.
// ---------------------------------------------------------------------------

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
#include <vector>

using namespace gpu_sim;

namespace {

// TMMA.LO rd_field(b_base), rs1(a_base), imm12(tmem_row). x0/x0 is a valid
// (all-zero) SMEM address pair; these timing tests care only about WHEN each op
// starts/completes, not the tile's numeric contents.
uint32_t TMMA_LO(uint32_t b_base_field, uint32_t a_base, int32_t tmem_row) {
    return i_type(tmem_row, a_base, isa::FUNCT3_TMMA_LO, b_base_field, isa::OP_TENSOR);
}
uint32_t TMEMRD(uint32_t rd, int32_t tmem_row) {
    return i_type(tmem_row, 0, isa::FUNCT3_TMEMRD, rd, isa::OP_TENSOR);
}
// TWAIT with an explicit unsigned wait threshold (the new wait_group(N)).
uint32_t TWAIT(int32_t threshold) {
    return i_type(threshold, 0, isa::FUNCT3_TWAIT, 0, isa::OP_TENSOR);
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
};

struct CycleRecord {
    uint64_t cycle = 0;
    uint64_t tensor_mma_count = 0;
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
        rec.tensor_mma_count = stats.tensor_mma_count;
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

// Cycles (1-indexed, matching TimingModel::cycle_count()) at which a TMMA
// completion fired. Completions are strictly serialized through the FIFO head
// (spec sec 4.6.1), so this is the ordered sequence of completion events.
std::vector<uint64_t> tmma_completion_cycles(const RunResult& r) {
    std::vector<uint64_t> out;
    uint64_t prev = 0;
    for (const auto& rec : r.history) {
        if (rec.tensor_mma_count > prev) out.push_back(rec.cycle);
        prev = rec.tensor_mma_count;
    }
    return out;
}

// One past the LAST cycle warp `w` is observed at WAIT_TWAIT -- the cycle its
// TWAIT actually issues (see test_tensor_orchestrator.cpp for why "last + 1",
// not "first transition away", is the robust instrument against FETCH masking).
std::optional<uint64_t> twait_release_cycle(const RunResult& r, uint32_t warp) {
    std::optional<uint64_t> last_wait;
    for (const auto& rec : r.history) {
        if (rec.rest_reason[warp] == WarpRestReason::WAIT_TWAIT) last_wait = rec.cycle;
    }
    if (!last_wait.has_value()) return std::nullopt;
    return *last_wait + 1;
}

uint64_t count_cycles_with_reason(const RunResult& r, uint32_t warp, WarpRestReason reason) {
    uint64_t n = 0;
    for (const auto& rec : r.history) {
        if (rec.rest_reason[warp] == reason) ++n;
    }
    return n;
}

std::optional<uint32_t> pc_at_first_reason(const RunResult& r, uint32_t warp,
                                           WarpRestReason reason) {
    for (const auto& rec : r.history) {
        if (rec.rest_reason[warp] == reason) return rec.pc[warp];
    }
    return std::nullopt;
}

}  // namespace

// ---------------------------------------------------------------------------
// CLAIM 1 (boundary, upper side): with exactly N tensor ops outstanding,
// `TWAIT N` is eligible immediately -- `counter > N` is false at `counter ==
// N`, so it issues with ZERO stall cycles. The paired control (`TWAIT N-1`,
// same three outstanding ops) MUST stall, proving the release boundary sits
// exactly at the threshold and is not a fixed drain-to-zero.
//
// Not oracle-carried: if the gate were removed / stubbed to 0 cycles, the
// N-1 control would also show zero stalls and the control assertion would
// fail. The functional model computes the same TMEM values either way.
// ---------------------------------------------------------------------------
TEST_CASE("TwaitWaitGroup: TWAIT N with exactly N ops outstanding issues immediately; "
          "TWAIT N-1 stalls (release boundary is at the threshold)",
          "[integration][tensor][twait][wait_group]") {
    // Three TMMAs -> the warp's outstanding counter peaks at 3 (all three are
    // still in flight when the TWAIT reaches the front of issue: the first
    // completion is ~33 cycles out, the TWAIT arrives within a handful of
    // cycles of the last TMMA's issue).
    TensorFixture at_threshold(1);
    at_threshold.load_program({
        TMMA_LO(0, 0, 1),
        TMMA_LO(0, 0, 2),
        TMMA_LO(0, 0, 3),
        TWAIT(/*threshold=*/3),  // counter tops out at 3; 3 > 3 is false
        ECALL(),
    });
    RunResult r_eq = run_and_record(at_threshold.config, at_threshold.model,
                                    at_threshold.stats, 5000);
    REQUIRE(r_eq.completed);
    REQUIRE(at_threshold.stats.tensor_mma_count == 3);
    // The load-bearing boundary assertion: at counter == threshold the gate is
    // already open. No stall cycle is charged and the warp is never observed
    // resting at WAIT_TWAIT.
    REQUIRE(at_threshold.stats.twait_stall_cycles == 0);
    REQUIRE(count_cycles_with_reason(r_eq, 0, WarpRestReason::WAIT_TWAIT) == 0);

    // Control: identical outstanding set, threshold one lower. Now 3 > 2 holds
    // until the first completion drops the counter to 2, so the gate MUST
    // engage. If this did not stall, the "issues immediately" result above
    // would be meaningless (the gate would simply never fire).
    TensorFixture below_threshold(1);
    below_threshold.load_program({
        TMMA_LO(0, 0, 1),
        TMMA_LO(0, 0, 2),
        TMMA_LO(0, 0, 3),
        TWAIT(/*threshold=*/2),  // counter 3 > 2 -> must hold
        ECALL(),
    });
    RunResult r_lt = run_and_record(below_threshold.config, below_threshold.model,
                                    below_threshold.stats, 5000);
    REQUIRE(r_lt.completed);
    REQUIRE(below_threshold.stats.twait_stall_cycles > 0);
    REQUIRE(count_cycles_with_reason(r_lt, 0, WarpRestReason::WAIT_TWAIT) > 0);
}

// ---------------------------------------------------------------------------
// CLAIM 1 (release timing) + CLAIM 3 (partial release, NOT a full drain):
// with N+1 ops outstanding, `TWAIT N` holds while `counter > N` and releases
// on the EXACT cycle the counter falls to N -- i.e. one cycle after the FIRST
// completion (the scheduler reads the scoreboard's committed, registered
// counter, so release == completion + 1). It must NOT wait for the remaining
// N ops. The two trailing completions land AFTER release, proving N ops were
// still genuinely outstanding when the TWAIT issued (the partial-release
// coverage gap the implementor flagged).
//
// This is the assertion that separates wait_group(N) from the old drain-to-
// zero TWAIT: a full-drain implementation would release at completions[2]+1,
// not completions[0]+1.
// ---------------------------------------------------------------------------
TEST_CASE("TwaitWaitGroup: TWAIT N with N+1 outstanding releases on the cycle the "
          "counter falls to N, with N ops still in flight (partial drain)",
          "[integration][tensor][twait][wait_group]") {
    TensorFixture f(1);
    f.load_program({
        TMMA_LO(0, 0, 1),
        TMMA_LO(0, 0, 2),
        TMMA_LO(0, 0, 3),
        TWAIT(/*threshold=*/2),  // 3 outstanding, release when counter hits 2
        ECALL(),
    });
    RunResult r = run_and_record(f.config, f.model, f.stats, 5000);
    REQUIRE(r.completed);
    REQUIRE(f.stats.tensor_mma_count == 3);

    // The gate genuinely engaged (counter started at 3 > 2).
    REQUIRE(f.stats.twait_stall_cycles > 0);
    REQUIRE(count_cycles_with_reason(r, 0, WarpRestReason::WAIT_TWAIT) > 0);

    auto completions = tmma_completion_cycles(r);
    REQUIRE(completions.size() == 3);
    auto release = twait_release_cycle(r, 0);
    REQUIRE(release.has_value());

    // Release is pinned to the FIRST completion (counter 3 -> 2), NOT the
    // last. The scheduler observes the registered counter one cycle later, so
    // release == completions[0] + 1 exactly. A full-drain regression would
    // land this at completions[2] + 1.
    REQUIRE(*release == completions[0] + 1);

    // Partial-release evidence: the remaining N = 2 completions occur strictly
    // AFTER the TWAIT released -- those two ops were still outstanding when the
    // gate opened, so the warp did not wait for them.
    REQUIRE(*release < completions[1]);
    REQUIRE(*release < completions[2]);
}

// ---------------------------------------------------------------------------
// CLAIM 2 (unchanged structural behavior for a nonzero imm): a nonzero-imm
// TWAIT is scheduler-side single-slot issue-consumption -- it pushes NOTHING
// to the tensor orchestrator FIFO, increments the outstanding counter by 0,
// dispatches to no unit, reserves no writeback, and advances the PC.
//
// Load-bearing negative-space probe: a trailing FULL-drain TWAIT(0) can only
// release once the warp's counter reaches 0. Exactly one TMMA is outstanding,
// so once it completes the counter is 0 and the drain (hence the ECALL) can
// proceed. If the nonzero-imm TWAIT had wrongly pushed a phantom tensor op /
// bumped the counter, that phantom would never complete, the counter would
// never reach 0, and the run would hang to the cycle cap -- so `r.completed`
// is the real assertion that TWAIT touched neither FIFO nor counter. (Before
// the TMEMRD gate was deleted this probe rode on the TMEMRD's own drain; the
// full-drain TWAIT is the same detector expressed in the surviving gate.) The
// issued-count delta against a TWAIT(5)-free control confirms the "+1 issue
// slot, nothing more" half.
// ---------------------------------------------------------------------------
TEST_CASE("TwaitWaitGroup: a nonzero-imm TWAIT is issue-consumed and pushes nothing "
          "to the tensor FIFO",
          "[integration][tensor][twait][wait_group]") {
    // threshold 5 > the single outstanding op, so the TWAIT passes at issue
    // without stalling -- isolating the "issue-consumed, no side effects"
    // property from any gating behavior.
    TensorFixture with_twait(1);
    with_twait.load_program({
        TMMA_LO(0, 0, 5),
        TWAIT(/*threshold=*/5),  // idx 1 (pc 4): counter == 1 <= 5 -> passes
        TWAIT(/*threshold=*/0),  // idx 2 (pc 8): the drain / hang detector
        TMEMRD(/*rd=*/10, /*row=*/5),
        ECALL(),
    });
    RunResult r = run_and_record(with_twait.config, with_twait.model, with_twait.stats, 5000);

    // If TWAIT(5) had pushed a non-completing FIFO entry (or bumped the
    // counter), the trailing full drain would never open and the run would hit
    // the cap. Completion is the proof it did neither.
    REQUIRE(r.completed);
    REQUIRE(with_twait.stats.tensor_mma_count == 1);

    // The nonzero TWAIT itself never stalled: every WAIT_TWAIT observation in
    // the run belongs to the full drain at pc 8, never to the TWAIT(5) at pc 4.
    bool nonzero_twait_ever_stalled = false;
    for (const auto& rec : r.history) {
        if (rec.rest_reason[0] == WarpRestReason::WAIT_TWAIT && rec.pc[0] == 1u * 4u) {
            nonzero_twait_ever_stalled = true;
            break;
        }
    }
    REQUIRE_FALSE(nonzero_twait_ever_stalled);
    REQUIRE(pc_at_first_reason(r, 0, WarpRestReason::WAIT_TWAIT) == 2u * 4u);

    // The readback obeyed the contract: drained before the read, so neither
    // hazard-checker counter fires (spec sec 4.3/7.1).
    REQUIRE(with_twait.stats.tmemrd_issued_nonzero_count == 0);
    REQUIRE(with_twait.stats.tmemrd_hazard_violations == 0);

    // Issued-count delta: the nonzero TWAIT is consumed as exactly one issue
    // slot. Control is the identical program with only that TWAIT removed.
    TensorFixture control(1);
    control.load_program({
        TMMA_LO(0, 0, 5),
        TWAIT(/*threshold=*/0),
        TMEMRD(/*rd=*/10, /*row=*/5),
        ECALL(),
    });
    RunResult rc = run_and_record(control.config, control.model, control.stats, 5000);
    REQUIRE(rc.completed);
    REQUIRE(with_twait.stats.total_instructions_issued ==
            control.stats.total_instructions_issued + 1);
}

// ---------------------------------------------------------------------------
// CLAIM 4 (REWRITTEN for the relaxed contract): a TMEMRD following a
// large-imm TWAIT that passed WITHOUT draining is not held by anything -- the
// warp's TWAIT threshold is the ONLY ordering mechanism, and if software picks
// one that leaves the target rows in flight, hardware does not save it (spec
// sec 4.3/7.1). Previously this site asserted the opposite (the TMEMRD's own
// drain-to-zero interlock); the gate is deleted, so the claim inverts.
//
// Structure: TWAIT 16 passes immediately (1 outstanding <= 16, zero stall
// cycles) and the TMEMRD then issues while that TMMA is still in flight,
// never resting on WAIT_SCOREBOARD. Row 40 is disjoint from the 16 rows TMMA
// row 5 sweeps (5..20), so the read is legal-but-undrained: the audit counter
// tmemrd_issued_nonzero_count fires, the violation counter does not.
//
// The control pins that the delay is genuinely software's to place: the same
// program with the threshold tightened to 0 stalls at the TWAIT and issues the
// TMEMRD only after the completion, with the audit counter back at 0.
// ---------------------------------------------------------------------------
TEST_CASE("TwaitWaitGroup: after a large-imm TWAIT passes, a TMEMRD issues "
          "undrained -- the threshold is the only ordering mechanism",
          "[integration][tensor][twait][wait_group][scoreboard]") {
    TensorFixture f(1);
    f.load_program({
        TMMA_LO(0, 0, 5),               // idx 0: counter -> 1, rows 5..20
        TWAIT(/*threshold=*/16),        // idx 1: 1 <= 16 -> passes, no stall
        TMEMRD(/*rd=*/10, /*row=*/40),  // idx 2 (pc 8): disjoint row, no gate
        ECALL(),
    });
    RunResult r = run_and_record(f.config, f.model, f.stats, 5000);
    REQUIRE(r.completed);
    REQUIRE(f.stats.tensor_mma_count == 1);

    // The large-imm TWAIT did not stall (it released with the op outstanding).
    REQUIRE(f.stats.twait_stall_cycles == 0);
    REQUIRE(count_cycles_with_reason(r, 0, WarpRestReason::WAIT_TWAIT) == 0);

    // The TMEMRD (pc = idx 2 * 4 = 8) is never held at issue: no gate reads
    // the outstanding-tensor counter on its behalf. Nothing else in this
    // program can produce a WAIT_SCOREBOARD either (the TMMA's x0/x0 sources
    // are never pending), so the blanket assertion is exact here.
    REQUIRE(count_cycles_with_reason(r, 0, WarpRestReason::WAIT_SCOREBOARD) == 0);
    // It genuinely read TMEM with the TMMA still outstanding, on a row that
    // TMMA does not target -- legal, and audited.
    REQUIRE(f.stats.tmemrd_issued_nonzero_count == 1);
    REQUIRE(f.stats.tmemrd_hazard_violations == 0);

    // Control: threshold 0 makes the same readback wait, and the audit
    // counter drops to 0 -- proving the undrained read above was software's
    // choice of threshold, not an artifact of the harness.
    TensorFixture drained(1);
    drained.load_program({
        TMMA_LO(0, 0, 5),
        TWAIT(/*threshold=*/0),
        TMEMRD(/*rd=*/10, /*row=*/40),
        ECALL(),
    });
    RunResult rd = run_and_record(drained.config, drained.model, drained.stats, 5000);
    REQUIRE(rd.completed);
    REQUIRE(drained.stats.twait_stall_cycles > 0);
    REQUIRE(drained.stats.tmemrd_issued_nonzero_count == 0);
    REQUIRE(drained.stats.tmemrd_hazard_violations == 0);
}

// ---------------------------------------------------------------------------
// Per-warp isolation (nonzero-threshold variant): `TWAIT N` observes ONLY the
// issuing warp's own outstanding-tensor counter (spec sec 2.5 "per-warp
// only"). Two warps run the identical program [TMMA, TWAIT 1, ECALL]; each
// warp's OWN counter is exactly 1, so `TWAIT 1` (1 > 1 false) issues without
// stalling on both. The two TMMAs overlap in flight, so a bug that consulted a
// shared/global counter would see 2 > 1 and stall at least one warp -- ruled
// out by requiring zero TWAIT stall cycles and no WAIT_TWAIT observations on
// either warp.
// ---------------------------------------------------------------------------
TEST_CASE("TwaitWaitGroup: TWAIT N observes only the issuing warp's own counter",
          "[integration][tensor][twait][wait_group]") {
    TensorFixture f(2);
    // Shared instruction stream; both warps execute it independently. No
    // per-warp branch is needed since the program is identical for both, and
    // there is no cross-warp TENSOR-block adjacency to trigger the fetch
    // overrun documented in test_twait_interlock.cpp.
    f.load_program({
        TMMA_LO(0, 0, 7),
        TWAIT(/*threshold=*/1),  // own counter == 1; 1 > 1 false -> no stall
        ECALL(),
    });
    RunResult r = run_and_record(f.config, f.model, f.stats, 5000);
    REQUIRE(r.completed);
    REQUIRE(f.stats.tensor_mma_count == 2);

    // Neither warp stalls: each sees only its OWN counter of 1. A shared
    // counter (2) would trip 2 > 1 and register stall cycles here.
    REQUIRE(f.stats.twait_stall_cycles == 0);
    REQUIRE(count_cycles_with_reason(r, 0, WarpRestReason::WAIT_TWAIT) == 0);
    REQUIRE(count_cycles_with_reason(r, 1, WarpRestReason::WAIT_TWAIT) == 0);
}

// ---------------------------------------------------------------------------
// imm >= 256 (beyond the outstanding counter's range) is a harmless never-
// stall no-op. The counter saturates at tensor_fifo_depth (<= 255, spec
// sec 8), well below 256, so `counter > 256` can never hold. This also guards
// against the pre-change truncation bug: the gate once cast the threshold to
// uint8_t, which would have folded 256 -> 0 and forced a FULL DRAIN. With two
// ops outstanding, that truncation would charge stall cycles; the widened
// (uint32_t) threshold must not.
// ---------------------------------------------------------------------------
TEST_CASE("TwaitWaitGroup: TWAIT with imm >= 256 never stalls (threshold exceeds the "
          "counter range)",
          "[integration][tensor][twait][wait_group]") {
    TensorFixture f(1);
    f.load_program({
        TMMA_LO(0, 0, 1),
        TMMA_LO(0, 0, 2),
        TWAIT(/*threshold=*/256),  // 2 outstanding; 2 > 256 never holds
        ECALL(),
    });
    RunResult r = run_and_record(f.config, f.model, f.stats, 5000);
    REQUIRE(r.completed);
    REQUIRE(f.stats.tensor_mma_count == 2);
    // Zero stalls: the widened threshold makes the gate open. A uint8_t
    // truncation (256 -> 0) would instead full-drain and charge stall cycles.
    REQUIRE(f.stats.twait_stall_cycles == 0);
    REQUIRE(count_cycles_with_reason(r, 0, WarpRestReason::WAIT_TWAIT) == 0);
}
