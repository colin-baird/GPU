// Integration tests for the tensor orchestrator's FIFO ordering / completion
// timing, driven end-to-end through the full TimingModel (real scheduler,
// operand collector, TensorUnit -- not unit-level poking).
//
// Spec oracles:
//   * gpu_architectural_spec.md sec 2.2 / 2.2.1 (TMMA / TMEMLD / TMEMZ
//     semantics, off-arbiter async completion via a per-warp
//     outstanding-tensor counter).
//   * gpu_architectural_spec.md sec 4.3 (tensor-FIFO occupancy accounting,
//     TWAIT / TMEMRD scoreboard gates).
//   * gpu_architectural_spec.md sec 4.6.1 (Tensor Orchestrator
//     Microarchitecture -- the pinned timing constants: weight_start,
//     a_start = weight_start+1, completion = weight_start + array_dim +
//     (2*array_dim + mac_pipeline_depth) + tmem_rmw_pipeline_depth =
//     weight_start + 54 for array_dim=16, mac_pipeline_depth=3,
//     tmem_rmw_pipeline_depth=3 (completion fires the cycle the op's final
//     TMEM write is presented); steady-state back-to-back
//     spacing = array_dim = 16 cycles; TMEMLD/TMEMZ strictly ordered, no
//     overlap with neighboring FIFO entries).
//   * gpu_architectural_spec.md sec 8 (Scoreboard: outstanding-tensor counter
//     incremented at issue, decremented by the orchestrator's backward
//     completion wire; same-cycle inc+dec composes).
//
// ---------------------------------------------------------------------------
// Observability note (read before extending this file):
//
// TimingModel does not expose the Scoreboard or TensorUnit objects it owns
// (no public accessor for current_outstanding_tensor()/current_fifo_size()/
// current_smem_owned()) -- those are only reachable when driving Scoreboard /
// TensorUnit directly at the unit level (see test_timing_components.cpp /
// test_warp_scheduler.cpp, which already cover that surface). At the full
// TimingModel level the only tensor-specific per-cycle observability is:
//   (a) Stats::tensor_mma_count, incremented in TensorUnit::commit() exactly
//       once per TMMA completion (not TMEMLD/TMEMZ) -- used here to find
//       TMMA completion cycles via before/after deltas across tick()s.
//   (b) TimingModel::current_cycle_snapshot()->warps[w].rest_reason, which
//       surfaces WarpRestReason::WAIT_TWAIT / WAIT_TENSOR_FIFO_FULL exactly
//       on the cycles the scheduler's issue gate blocks warp w for that
//       reason (gpu_architectural_spec.md sec 4.3).
// Since TWAIT (imm=0) blocks issue until a warp's OWN outstanding-tensor
// counter reaches exactly zero, and is issue-consumed the very cycle the
// gate clears, "the cycle warp w's rest_reason stops being WAIT_TWAIT" is a
// precise, per-warp proxy for "the last of warp w's own outstanding
// TMMA/TMEMLD/TMEMZ ops just completed" -- this is the primary timing probe
// used throughout this file. It is NOT oracle-carried: a stubbed 0-cycle
// tensor unit, or a broken/removed counter increment, would make TWAIT never
// block (rest_reason never shows WAIT_TWAIT and twait_stall_cycles stays 0),
// which the assertions below explicitly check for.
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

// TMMA.LO/HI rd_field(b_base), rs1(a_base), imm12(tmem_row). x0/x0 is a valid
// (all-zero) SMEM address pair -- these timing tests don't care about the
// tile's numeric contents (GEMM correctness is covered by
// test_functional.cpp / the producer-consumer test in
// test_twait_interlock.cpp), only about when the op starts/completes.
uint32_t TMMA_LO(uint32_t b_base_field, uint32_t a_base, int32_t tmem_row) {
    return i_type(tmem_row, a_base, isa::FUNCT3_TMMA_LO, b_base_field, isa::OP_TENSOR);
}
uint32_t TMEMZ(int32_t tmem_row) {
    return i_type(tmem_row, 0, isa::FUNCT3_TMEMZ, 0, isa::OP_TENSOR);
}
uint32_t TMEMLD(uint32_t rs1_addr, int32_t tmem_row) {
    return i_type(tmem_row, rs1_addr, isa::FUNCT3_TMEMLD, 0, isa::OP_SHLD);
}
uint32_t TWAIT() {
    return i_type(0, 0, isa::FUNCT3_TWAIT, 0, isa::OP_TENSOR);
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

// One committed cycle's worth of the observability surface described above.
struct CycleRecord {
    uint64_t cycle = 0;
    uint64_t tensor_mma_count = 0;
    std::array<WarpRestReason, MAX_WARPS> rest_reason{};
};

struct RunResult {
    std::vector<CycleRecord> history;
    bool completed = false;
};

// Ticks the TimingModel manually (instead of TimingModel::run()) so the test
// can sample Stats and the per-cycle trace snapshot after every single
// commit -- run() only returns the final cycle count.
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

// Cycles (matching TimingModel::cycle_count(), 1-indexed) at which
// stats.tensor_mma_count increased -- i.e. a TMMA (not TMEMLD/TMEMZ)
// completion fired that cycle. Completions are strictly serialized through
// the FIFO head (spec sec 4.6.1), so this list is exactly the ordered
// sequence of TMMA completion events for the whole run.
std::vector<uint64_t> tmma_completion_cycles(const RunResult& r) {
    std::vector<uint64_t> out;
    uint64_t prev = 0;
    for (const auto& rec : r.history) {
        if (rec.tensor_mma_count > prev) out.push_back(rec.cycle);
        prev = rec.tensor_mma_count;
    }
    return out;
}

// One past the LAST cycle warp `w` is observed at WAIT_TWAIT -- i.e. the
// cycle its TWAIT actually issues (TWAIT is issue-consumed, spec sec
// 2.5/4.3), which is exactly the cycle its own outstanding-tensor counter
// reached (or already was at) the wait threshold. nullopt if the warp was
// never observed at WAIT_TWAIT.
//
// Deliberately NOT "the first transition away from WAIT_TWAIT": the trace
// snapshot's per-warp state/rest_reason is a UNION across pipeline stages
// (build_cycle_snapshot() lets whichever stage currently holds that warp_id
// overwrite its fields), so a warp genuinely still blocked at issue can
// show a spurious non-WAIT_TWAIT snapshot on a cycle where FETCH happens to
// be topping up its instruction buffer with a LATER (not-yet-issuable)
// instruction -- that is not a real release. The true, sustained release
// only happens once, at the end of the run of WAIT_TWAIT observations, so
// taking the LAST occurrence is robust to this masking (confirmed against a
// cycle-by-cycle trace dump during test development: an early masked cycle
// briefly showed FETCH instead of WAIT_TWAIT while the warp was still
// genuinely blocked, five cycles into a ~35-cycle TWAIT stall).
std::optional<uint64_t> twait_release_cycle(const RunResult& r, uint32_t warp) {
    std::optional<uint64_t> last_wait;
    for (const auto& rec : r.history) {
        if (rec.rest_reason[warp] == WarpRestReason::WAIT_TWAIT) {
            last_wait = rec.cycle;
        }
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

}  // namespace

// ---------------------------------------------------------------------------
// Claim: FIFO arrival order across warps -- completions are strictly
// serialized in the order ops were pushed, and in steady state (both TMMAs'
// weight streams chain back-to-back) consecutive completions are exactly
// array_dim=16 cycles apart (spec sec 4.6.1).
//
// Both warps run an IDENTICAL single-TMMA program. With a fresh scheduler RR
// pointer starting at 0 and both warps becoming issue-ready at essentially
// the same time, warp 0 is picked first (loose round robin scans from the
// pointer) -- so warp 0's TMMA is expected to be first into the FIFO. This
// test's real claim is the pairing of (a) strict FIFO/arrival ordering and
// (b) the exact 16-cycle back-to-back spacing; the companion test below
// swaps *which* warp arrives first to prove it is genuinely arrival order
// (not a hard-coded warp-0-priority) that governs completion order.
// ---------------------------------------------------------------------------
TEST_CASE("TensorOrchestrator: two warps' TMMAs complete in issue (arrival) order, "
          "16 cycles apart in steady state",
          "[integration][tensor]") {
    TensorFixture f(2);
    f.load_program({
        TMMA_LO(0, 0, 5),  // 0x00
        TWAIT(),           // 0x04
        ECALL(),           // 0x08
    });

    RunResult r = run_and_record(f.config, f.model, f.stats, 5000);
    REQUIRE(r.completed);

    auto release0 = twait_release_cycle(r, 0);
    auto release1 = twait_release_cycle(r, 1);
    REQUIRE(release0.has_value());
    REQUIRE(release1.has_value());

    // Arrival order: warp 0 (lower id, naturally issued first by the RR scan
    // from pointer 0) completes before warp 1.
    REQUIRE(*release0 < *release1);
    // Steady-state back-to-back spacing == tensor_array_dim (spec sec
    // 4.6.1's pinned "16 cycles/tile" claim). This is a DELTA between two
    // events in the same run, so it is immune to any frontend-depth offset
    // shared by both warps.
    REQUIRE(*release1 - *release0 == 16);

    // Exactly two TMMAs completed, and the raw completion-cycle list agrees
    // with the TWAIT-based release cycles (two independent instruments on
    // the same events). The scheduler's TWAIT eligibility check reads the
    // scoreboard's COMMITTED counter (a registered read), so the earliest a
    // warp can be observed issuing its now-eligible TWAIT is the cycle
    // AFTER the completion that cleared the counter -- release == completion
    // + 1, not completion itself.
    auto completions = tmma_completion_cycles(r);
    REQUIRE(completions.size() == 2);
    REQUIRE(completions[0] + 1 == *release0);
    REQUIRE(completions[1] + 1 == *release1);
}

TEST_CASE("TensorOrchestrator: completion order follows arrival order, not warp id",
          "[integration][tensor]") {
    // Delay warp 0's TMMA behind a block of cheap ADDIs so warp 1 (higher
    // id) is the one that actually arrives into the tensor FIFO first. If
    // completion order were secretly keyed on warp id rather than FIFO
    // arrival order, this test would observe warp 0 completing first
    // despite arriving later -- it does not.
    TensorFixture f(2);
    constexpr int kDelayInstrs = 20;

    std::vector<uint32_t> program;
    program.push_back(CSRRS(6, isa::CSR_WARP_ID));  // 0x00: x6 = warp_id
    // warp 1 skips the delay block straight to its TMMA.
    program.push_back(BNE(6, 0, static_cast<int32_t>((kDelayInstrs + 1) * 4)));  // 0x04
    for (int i = 0; i < kDelayInstrs; ++i) {
        program.push_back(ADDI(5, 5, 1));  // warp 0 only: burn cycles
    }
    program.push_back(TMMA_LO(0, 0, 5));
    program.push_back(TWAIT());
    program.push_back(ECALL());
    f.load_program(program);

    RunResult r = run_and_record(f.config, f.model, f.stats, 5000);
    REQUIRE(r.completed);

    auto release0 = twait_release_cycle(r, 0);
    auto release1 = twait_release_cycle(r, 1);
    REQUIRE(release0.has_value());
    REQUIRE(release1.has_value());

    // Warp 1 arrived first (warp 0 was busy burning ADDIs) -> warp 1
    // completes first, reversing the natural warp-id order from the
    // previous test.
    REQUIRE(*release1 < *release0);
}

// ---------------------------------------------------------------------------
// Claim: a single TMMA's outstanding-tensor counter increments at issue and
// is decremented exactly once, by its own completion (spec sec 4.6.1/8).
//
// Direct counter reads aren't reachable through TimingModel (see the file
// header), so this is proven via TWAIT (imm=0), which is gated purely by
// the counter:
//   * If issue failed to increment the counter, TWAIT would issue the very
//     same cycle as the TMMA (zero stall cycles) -- ruled out by requiring
//     at least one WAIT_TWAIT cycle.
//   * If completion never decremented the counter, TWAIT would block
//     forever and the run would hit the cycle cap without completing --
//     ruled out by requiring r.completed.
//   * tensor_mma_count == 1 confirms the completion fired exactly once (a
//     double-decrement would itself trip Scoreboard::decrement_outstanding_
//     tensor's underflow assert in a debug build, but that is not something
//     a release build enforces, so this stats check is the independent
//     corroborating signal).
// ---------------------------------------------------------------------------
TEST_CASE("TensorOrchestrator: TMMA counter increments at issue, decrements exactly "
          "once at completion",
          "[integration][tensor]") {
    TensorFixture f(1);
    f.load_program({
        TMMA_LO(0, 0, 3),
        TWAIT(),
        ECALL(),
    });

    RunResult r = run_and_record(f.config, f.model, f.stats, 5000);
    REQUIRE(r.completed);
    REQUIRE(f.stats.tensor_mma_count == 1);
    REQUIRE(f.stats.twait_stall_cycles > 0);
    // The snapshot-sampled count is a LOWER BOUND on the true stat (see
    // twait_release_cycle's comment on FETCH masking) -- it must be positive
    // and never exceed the true count, not necessarily equal to it.
    uint64_t sampled = count_cycles_with_reason(r, 0, WarpRestReason::WAIT_TWAIT);
    REQUIRE(sampled > 0);
    REQUIRE(sampled <= f.stats.twait_stall_cycles);
    REQUIRE(twait_release_cycle(r, 0).has_value());
}

// ---------------------------------------------------------------------------
// Claim: TMEMZ immediately after a TMMA in FIFO order is strictly ordered
// (no overlap) -- spec sec 4.6.1's "no overlap (v1 simplification)" bullet.
//
// Careful re-derivation from the spec text (do not trust the offset without
// re-deriving it -- see the reasoning below):
//   * TMEMZ is 1 cycle to execute; "its TMEM row write commits (completion
//     fires) the cycle after" -> completion_cycle = execute_cycle + 1.
//   * The spec's ONLY explicit cycle-exact cross-type-ordering statement is
//     for the opposite case (TMMA following TMEMLD/TMEMZ): "starts its
//     weight stream the cycle after that op's SMEM/execute cycle (i.e.,
//     immediately once it is known to have completed)". Since completion
//     fires the cycle after execute, "the cycle after execute" and "the
//     op's completion cycle" are the SAME cycle number -- i.e. the next
//     FIFO entry's start numerically equals the prior entry's
//     completion_cycle, not completion_cycle+1.
//   * The general ordering rule ("a TMEMLD/TMEMZ starts only after every
//     prior FIFO op has fully completed") is symmetric in the prior op's
//     type, and every other latency in this spec is minimal-bubble (no
//     gratuitous extra cycle) -- so by the same identity, TMEMZ-after-TMMA
//     starts AT the TMMA's completion_cycle, not one cycle later.
//   => TMEMZ.completion_cycle = TMMA.completion_cycle + 1.
//
// This is measured as a DELTA BETWEEN TWO RUNS rather than within one run:
// run A is "TMMA;TWAIT;ECALL" (TWAIT release == the TMMA's own completion,
// call it R1); run B is "TMMA;TMEMZ;TWAIT;ECALL" (TWAIT release == the
// LAST-queued op's completion, i.e. TMEMZ's, call it R2). The TMMA's own
// issue timing is identical in both runs (byte-identical preamble), and
// TMEMZ needs no SMEM so it cannot perturb the TMMA's own scheduling --
// only what runs AFTER the TMMA differs, so R2-R1 isolates TMEMZ's
// contribution cleanly.
// ---------------------------------------------------------------------------
TEST_CASE("TensorOrchestrator: TMEMZ immediately after a TMMA completes exactly 1 "
          "cycle after the TMMA (strict ordering, no overlap)",
          "[integration][tensor]") {
    TensorFixture fA(1);
    fA.load_program({
        TMMA_LO(0, 0, 5),
        TWAIT(),
        ECALL(),
    });
    RunResult rA = run_and_record(fA.config, fA.model, fA.stats, 5000);
    REQUIRE(rA.completed);
    auto r1 = twait_release_cycle(rA, 0);
    REQUIRE(r1.has_value());

    TensorFixture fB(1);
    fB.load_program({
        TMMA_LO(0, 0, 5),
        TMEMZ(6),
        TWAIT(),
        ECALL(),
    });
    RunResult rB = run_and_record(fB.config, fB.model, fB.stats, 5000);
    REQUIRE(rB.completed);
    auto r2 = twait_release_cycle(rB, 0);
    REQUIRE(r2.has_value());

    REQUIRE(*r2 - *r1 == 1);
}

// ---------------------------------------------------------------------------
// Claim: a TMEMLD/TMEMZ interleaved between two TMMAs creates a bubble --
// the second TMMA is pushed out relative to the pure back-to-back
// (bubble-free) case (spec sec 4.6.1).
//
// Derivation (array_dim = 16, S1 = first TMMA's weight_start):
//   * Back-to-back (no interleaved op): the second TMMA's operands are
//     prefetched into the staging buffer while the first tile streams, so
//     the start gate is already satisfied and its weight_start =
//     S1 + array_dim (bubble-free double-buffered chaining) -> its
//     completion = S1 + 16 + 54 = TMMA1.completion + 16.
//   * With a TMEMLD interleaved: by the identity established in the TMEMZ
//     test above, TMEMLD starts AT TMMA1.completion, and (like TMEMZ)
//     completes 1 cycle later, i.e. at TMMA1.completion + 1. A staging fill
//     may not overlap a TMEMLD's burst (spec §4.6.1: the burst is a
//     full-bandwidth read on the same ports and the fill engine cannot
//     arbitrate against it), so the second TMMA's fill is held until the
//     burst cycle has passed -- i.e. it starts at TMEMLD.completion =
//     TMMA1.completion + 1 -- and takes 2 bank-row fetches (its A tile is
//     the resident one -- both TMMAs here use a_base = x0 = 0 -- so the A
//     refetch is skipped). Operands are resident at TMMA1.completion + 3,
//     which is also its weight_start (the pipeline-ordering bound,
//     TMEMLD.completion, is earlier), and it completes L_tile = 54 cycles
//     later: TMMA1.completion + 57.
//   => the bubble case's second-TMMA completion is
//      (TMMA1.completion + 57) - (TMMA1.completion + 16) = 41 cycles later
//      than the back-to-back case.
//
// NOTE the gap is NOT invariant to the tile-completion latency
// L_tile = array_dim + (2*array_dim + mac_pipeline_depth)
//        + tmem_rmw_pipeline_depth = 54, even though
// L_tile is a pure additive shift on any SINGLE TMMA. The two arms scale
// differently: the back-to-back arm's second tile is chained to the first
// tile's weight_start (the cadence, which is latency-independent), whereas
// the bubble arm's is chained to the first tile's COMPLETION -- sec 4.6.1's
// strict-ordering rule makes the TMEMLD wait for the full drain -- and then
// pays L_tile again itself. So the gap is 3 + L_tile - array_dim and grows
// one-for-one with L_tile (it was 20 under the old S+33 constant, and 38
// under S+51 before the TMEM accumulate RMW pipeline was modelled).
//
// This is the sharpest workload-visible consequence of the S+33 -> S+51 ->
// S+54 realignments: interleaving a TMEMLD/TMEMZ between TMMAs is
// proportionally more expensive at every step, which is why short per-unit
// TMMA runs that end in a drain (the batched decode attention arm) absorb a
// larger relative cost than prefill's long bubble-free runs.
// ---------------------------------------------------------------------------
TEST_CASE("TensorOrchestrator: a TMEMLD between two TMMAs delays the second TMMA's "
          "completion by 41 cycles versus back-to-back",
          "[integration][tensor]") {
    TensorFixture fC(1);  // back-to-back baseline
    fC.load_program({
        TMMA_LO(0, 0, 5),
        TMMA_LO(0, 0, 6),
        TWAIT(),
        ECALL(),
    });
    RunResult rC = run_and_record(fC.config, fC.model, fC.stats, 5000);
    REQUIRE(rC.completed);
    auto releaseC = twait_release_cycle(rC, 0);
    REQUIRE(releaseC.has_value());
    REQUIRE(tmma_completion_cycles(rC).size() == 2);

    TensorFixture fD(1);  // TMEMLD interleaved between the two TMMAs
    fD.load_program({
        TMMA_LO(0, 0, 5),
        TMEMLD(0, 7),  // rs1=x0 (SMEM addr 0), TMEM row 7
        TMMA_LO(0, 0, 6),
        TWAIT(),
        ECALL(),
    });
    RunResult rD = run_and_record(fD.config, fD.model, fD.stats, 5000);
    REQUIRE(rD.completed);
    auto releaseD = twait_release_cycle(rD, 0);
    REQUIRE(releaseD.has_value());
    REQUIRE(tmma_completion_cycles(rD).size() == 2);

    REQUIRE(*releaseD - *releaseC == 41);
}

// ---------------------------------------------------------------------------
// Claim: the outstanding-tensor counter is genuinely PER-WARP, not a shared
// or global count -- a warp with a single outstanding op is not held up by
// another warp's much larger backlog queued behind it in the same FIFO
// (spec sec 8: "one outstanding-tensor counter per warp").
//
// Adversarial structure: if the counter were accidentally shared/global (or
// if TWAIT accidentally waited for the WHOLE FIFO instead of just its own
// warp's ops), warp 0's release would be dragged out to match warp 1's
// LAST completion instead of its own single (and, by construction, FIRST)
// completion.
// ---------------------------------------------------------------------------
TEST_CASE("TensorOrchestrator: a warp's counter is independent of another warp's "
          "larger outstanding backlog",
          "[integration][tensor]") {
    TensorFixture f(2);

    // Warp-id dispatch: warp 0 gets a single TMMA (issues first, lower id,
    // so its op lands FIRST in the shared FIFO); warp 1 gets three TMMAs
    // into different rows, queued behind warp 0's.
    //
    // Padding note: warp 0's block is immediately followed, in the shared
    // instruction stream, by warp 1's block -- which starts with LIVE
    // TMMA-shaped words. Fetch runs ahead of issue (instruction_buffer_depth
    // slots), so after warp 0's ECALL is fetched, fetch keeps speculatively
    // topping up warp 0's OWN buffer with whatever comes next in program
    // order, and (confirmed empirically while developing this test) that
    // speculative tail can still be ISSUED before deactivation takes full
    // effect. With no gap, that tail is warp 1's real TMMA words, so warp 0
    // was observed spuriously completing 2 extra TMMAs it never
    // architecturally issued. A block of harmless ADDIs (more than
    // instruction_buffer_depth=3) between the two warps' blocks absorbs that
    // speculative overrun safely.
    std::vector<uint32_t> prog;
    prog.push_back(CSRRS(6, isa::CSR_WARP_ID));  // 0x00
    prog.push_back(BNE(6, 0, /*to warp1 block*/ 0));     // 0x04 (patched below)
    prog.push_back(TMMA_LO(0, 0, 5));                    // warp 0 block
    prog.push_back(TWAIT());
    prog.push_back(ECALL());
    for (int i = 0; i < 6; ++i) prog.push_back(ADDI(5, 5, 1));  // overrun padding
    const size_t warp1_block_start = prog.size();
    prog[1] = BNE(6, 0, static_cast<int32_t>((warp1_block_start - 1) * 4));
    prog.push_back(TMMA_LO(0, 0, 10));                   // warp 1 block
    prog.push_back(TMMA_LO(0, 0, 11));
    prog.push_back(TMMA_LO(0, 0, 12));
    prog.push_back(TWAIT());
    prog.push_back(ECALL());

    f.load_program(prog);
    RunResult r = run_and_record(f.config, f.model, f.stats, 5000);
    REQUIRE(r.completed);

    auto release0 = twait_release_cycle(r, 0);
    auto release1 = twait_release_cycle(r, 1);
    REQUIRE(release0.has_value());
    REQUIRE(release1.has_value());

    auto completions = tmma_completion_cycles(r);
    REQUIRE(completions.size() == 4);  // 1 (warp0) + 3 (warp1)

    // Warp 0 is queued first (lower id issues first) -> its single TMMA is
    // the FIRST completion in the whole run, and its TWAIT release lines up
    // with that first completion (+1, registered scoreboard read -- see the
    // first test in this file) -- NOT with warp 1's last (4th) completion.
    REQUIRE(*release0 == completions.front() + 1);
    REQUIRE(*release1 == completions.back() + 1);
    REQUIRE(*release0 < *release1);
}
