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
//     (array_input_stage_depth + 2*array_dim + mac_pipeline_depth) +
//     tmem_rmw_pipeline_depth = weight_start + 55 for array_dim=16,
//     mac_pipeline_depth=3, array_input_stage_depth=1,
//     tmem_rmw_pipeline_depth=3 (completion fires the cycle the op's final
//     TMEM write is presented); a TMEMLD/TMEMZ completes at start + 2;
//     steady-state back-to-back spacing = array_dim = 16 cycles;
//     TMEMLD/TMEMZ strictly ordered, no overlap with neighboring FIFO
//     entries).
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
    // the same events). The TWAIT eligibility check reads the scoreboard's
    // COMMITTED counter in the issue stage's ELIG rank, one cycle after the
    // completion that cleared it, and the SELECT rank acts on that verdict
    // the cycle after (spec sec 4.3) -- so release == completion + 2, never
    // the completion cycle itself.
    auto completions = tmma_completion_cycles(r);
    REQUIRE(completions.size() == 2);
    REQUIRE(completions[0] + 2 == *release0);
    REQUIRE(completions[1] + 2 == *release1);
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
//   * A move's TMEM row write is PRESENTED two cycles after its execute
//     cycle -- the scratchpad's registered return delivers the burst a cycle
//     after the address, and the TMEM overwrite port is itself depth 1 -- and
//     by the uniform completion rule completion fires there:
//     completion_cycle = execute_cycle + 2. TMEMZ carries no data but takes
//     the same offset: a uniform rule is what keeps a move's write off its
//     neighbours' cycles.
//   * The general ordering rule ("a TMEMLD/TMEMZ starts only after every
//     prior FIFO op has fully completed") is symmetric in the prior op's
//     type, and every latency in this spec is minimal-bubble (no gratuitous
//     extra cycle), so TMEMZ-after-TMMA executes AT the TMMA's
//     completion_cycle -- the earliest cycle the rule permits.
//   => TMEMZ.completion_cycle = TMMA.completion_cycle + 2.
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
TEST_CASE("TensorOrchestrator: TMEMZ immediately after a TMMA completes exactly 2 "
          "cycles after the TMMA (strict ordering, no overlap)",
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

    REQUIRE(*r2 - *r1 == 2);
}

// ---------------------------------------------------------------------------
// Claim: a TMEMLD/TMEMZ interleaved between two TMMAs creates a bubble --
// the second TMMA is pushed out relative to the pure back-to-back
// (bubble-free) case (spec sec 4.6.1).
//
// Derivation (array_dim = 16, C1 = first TMMA's completion cycle):
//   * Back-to-back (no interleaved op): the second TMMA's operands are
//     prefetched into the staging buffer while the first tile streams, so
//     the start gate is already satisfied and its weight_start =
//     S1 + array_dim (bubble-free double-buffered chaining) -> its
//     completion = C1 + 16.
//   * With a TMEMLD interleaved: by the ordering rule established in the
//     TMEMZ test above, TMEMLD executes AT C1, its burst of
//     B = 128 / (shared_mem_banks * 4) bank-row reads (2 at the default
//     16-bank geometry) runs on C1 .. C1+B-1, and it completes at C1+B+1. A
//     staging fill may not overlap a TMEMLD's burst (spec §4.6.1: the burst
//     reads the same ports and the fill engine cannot arbitrate against
//     it), so the second TMMA's fill may first be DECIDED the cycle after
//     the burst's last read, at C1 + B. Its F = 2 * (256 / (banks * 4))
//     bank-row reads (8 at the default) then run on C1+B+1 .. C1+B+F --
//     every fill fetches both operand tiles, so sharing an activation base
//     with the first TMMA (both use a_base = x0 = 0) buys nothing -- and
//     the residency lookahead puts the earliest start one cycle past the
//     last read, at C1 + B + F + 1. That dominates the pipeline-ordering
//     bound (TMEMLD.completion = C1 + B + 1), so weight_start = C1 + B + F
//     + 1 and completion = C1 + B + F + 56.
//   => the bubble case's second-TMMA completion is B + F + 40 cycles later
//      than the back-to-back case: 50 at the default 16-bank geometry
//      (2 + 8 + 40); the 32-bank derivation gives 45 (1 + 4 + 40).
//
// NOTE the gap is NOT invariant to the tile-completion latency
// L_tile = array_dim + (array_input_stage_depth + 2*array_dim +
//          mac_pipeline_depth) + tmem_rmw_pipeline_depth = 55, even though
// L_tile is a pure additive shift on any SINGLE TMMA. The two arms scale
// differently: the back-to-back arm's second tile is chained to the first
// tile's weight_start (the cadence, which is latency-independent), whereas
// the bubble arm's is chained to the first tile's COMPLETION -- sec 4.6.1's
// strict-ordering rule makes the TMEMLD wait for the full drain -- and then
// pays L_tile again itself. So the gap is
// 2 + fill_fetch_cycles + L_tile - array_dim and grows one-for-one with
// L_tile, with the fill terms tracking the decide/act split and the fill
// length.
//
// This is the sharpest workload-visible consequence of the S+33 -> S+51 ->
// S+54 -> S+55 realignments: interleaving a TMEMLD/TMEMZ between TMMAs is
// proportionally more expensive at every step, which is why short per-unit
// TMMA runs that end in a drain (the batched decode attention arm) absorb a
// larger relative cost than prefill's long bubble-free runs.
// ---------------------------------------------------------------------------
TEST_CASE("TensorOrchestrator: a TMEMLD between two TMMAs delays the second TMMA's "
          "completion by 50 cycles versus back-to-back",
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

    REQUIRE(*releaseD - *releaseC == 50);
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
    // with that first completion (+2 across the ELIG and SELECT ranks -- see
    // the first test in this file) -- NOT with warp 1's last (4th) completion.
    REQUIRE(*release0 == completions.front() + 2);
    REQUIRE(*release1 == completions.back() + 2);
    REQUIRE(*release0 < *release1);
}

// ---------------------------------------------------------------------------
// TMEMLD burst geometry (spec §2.2.1 + §4.6.1 move-timing bullets).
//
// A TMEMLD is a 32-word (128-byte) SMEM read issued as B = 128 / (banks * 4)
// aligned bank-row reads, one per cycle over S .. S+B-1. The last row's
// registered return lands at S+B (the CHAIN POINT the sequencer hands the
// next FIFO op) and the TMEM row write is presented -- completion fires -- at
// S+B+1. So B = 1 at 32 banks (completion S+2), B = 2 at the 16-bank
// architectural default (completion S+3), B = 4 at 8 banks (completion S+5).
// TMEMZ reads no SMEM at all and completes at S+2 at EVERY geometry.
//
// The probe throughout is twait_release_cycle(): TWAIT imm=0 releases the
// cycle after the warp's last tensor op completes, so a delta between two
// runs of the same program at two bank counts is a direct readout of the
// burst length. Every expectation below is a hand-derived difference, not a
// recorded absolute -- the absolute release cycle folds in fetch/issue/
// operand-collect latency that these claims say nothing about.
// ---------------------------------------------------------------------------

namespace {

// TMEMLD's SMEM burst base must be bank-row aligned (§4.6.1's operand rule,
// PANIC_TENSOR_OPERAND_ALIGN otherwise). Address 0 satisfies it at every
// geometry, so every program below uses rs1 = x0.
constexpr uint32_t kTmemldBase = 0;

// Run a single-warp program with the scratchpad narrowed to `banks` banks and
// return the cycle its TWAIT releases -- i.e. one past the last cycle the
// warp is observed at WAIT_TWAIT (see twait_release_cycle above).
uint64_t release_at_banks(uint32_t banks, const std::vector<uint32_t>& prog) {
    TensorFixture f(1);
    f.config.shared_mem_banks = banks;
    f.model = FunctionalModel(f.config);
    f.load_program(prog);
    RunResult r = run_and_record(f.config, f.model, f.stats, 5000);
    REQUIRE(r.completed);
    auto release = twait_release_cycle(r, 0);
    REQUIRE(release.has_value());
    return *release;
}

// The two TMMA completion cycles of a two-TMMA program, at `banks` banks.
std::vector<uint64_t> tmma_completions_at_banks(uint32_t banks,
                                                const std::vector<uint32_t>& prog) {
    TensorFixture f(1);
    f.config.shared_mem_banks = banks;
    f.model = FunctionalModel(f.config);
    f.load_program(prog);
    RunResult r = run_and_record(f.config, f.model, f.stats, 5000);
    REQUIRE(r.completed);
    return tmma_completion_cycles(r);
}

}  // namespace

// ---------------------------------------------------------------------------
// Claim: a TMEMLD's completion is S + B + 1, so narrowing the scratchpad
// lengthens the burst and pushes the completion out one cycle per extra bank
// row (spec §2.2.1: "128 / (shared_mem_banks x 4) aligned bank-row reads, one
// per cycle"; §4.6.1: "the TMEM row write is presented (completion fires) at
// S+B+1 -- S+3 at the default, degenerating to the single-read S+2 shape when
// banks = 32").
//
// The TMEMLD's start S is bank-count independent (it waits only on the
// scratchpad read-port grant, a one-cycle registered acquire), so the whole
// delta is burst length: 32 -> 16 banks costs +1, 32 -> 8 banks costs +3.
// A burst hard-coded to one read -- the pre-phased shape -- makes all three
// releases equal, which this test rejects.
// ---------------------------------------------------------------------------
TEST_CASE("TensorOrchestrator: a TMEMLD's completion tracks its burst length",
          "[integration][tensor][timing]") {
    const std::vector<uint32_t> prog = {
        TMEMLD(kTmemldBase, 5),
        TWAIT(),
        ECALL(),
    };
    const uint64_t r32 = release_at_banks(32, prog);
    const uint64_t r16 = release_at_banks(16, prog);
    const uint64_t r8 = release_at_banks(8, prog);

    REQUIRE(r16 - r32 == 1);  // B: 1 -> 2
    REQUIRE(r8 - r32 == 3);   // B: 1 -> 4
}

// ---------------------------------------------------------------------------
// Claim: TMEMZ completes at S+2 at ANY geometry -- it reads no SMEM, so the
// non-SMEM move must not inherit the burst (spec §2.2.1: "TMEMZ zeros an
// entire TMEM row... in one op"; §4.6.1's move derivation gives B = 1 for a
// TMEMZ by construction).
//
// Adversarial against the obvious refactor error of applying
// tmemld_burst_cycles() to every move: that would make the 8-bank release
// three cycles later than the 32-bank one, exactly as the TMEMLD test above
// requires it to be for a TMEMLD.
// ---------------------------------------------------------------------------
TEST_CASE("TensorOrchestrator: TMEMZ completion is bank-count invariant",
          "[integration][tensor][timing]") {
    const std::vector<uint32_t> prog = {
        TMEMZ(5),
        TWAIT(),
        ECALL(),
    };
    const uint64_t r32 = release_at_banks(32, prog);
    REQUIRE(release_at_banks(16, prog) == r32);
    REQUIRE(release_at_banks(8, prog) == r32);
}

// ---------------------------------------------------------------------------
// Claim: the FIFO op after a TMEMLD starts no earlier than the move's CHAIN
// POINT -- the cycle after its last SMEM cycle, S+B, which is completion - 1
// (spec §4.6.1: "for both classes, completion - 1").
//
// Probe: append a TMEMZ behind the TMEMLD. The TMEMZ starts at S+B and
// presents its own row write at S+B+2, exactly one cycle after the TMEMLD's
// S+B+1 -- so the TWAIT release moves out by exactly 1, at every geometry.
// The three wrong answers are all distinguishable:
//   * chaining on the COMPLETION (S+B+1) would give +2;
//   * chaining on the last burst CYCLE (S+B-1) would give 0;
//   * chaining on the execute cycle S would let the TMEMZ complete first and
//     give 0 as well.
// ---------------------------------------------------------------------------
TEST_CASE("TensorOrchestrator: the op behind a TMEMLD chains on completion - 1",
          "[integration][tensor][timing]") {
    const std::vector<uint32_t> alone = {
        TMEMLD(kTmemldBase, 5),
        TWAIT(),
        ECALL(),
    };
    const std::vector<uint32_t> chained = {
        TMEMLD(kTmemldBase, 5),
        TMEMZ(6),
        TWAIT(),
        ECALL(),
    };
    for (uint32_t banks : {32u, 16u, 8u}) {
        SECTION(std::string("banks=") + std::to_string(banks)) {
            REQUIRE(release_at_banks(banks, chained) -
                        release_at_banks(banks, alone) ==
                    1);
        }
    }
}

// ---------------------------------------------------------------------------
// Claim: "consecutive TMEMLDs space by their burst length" (spec §4.6.1).
//
// The second TMEMLD starts at the first's chain point S+B and completes at
// (S+B) + B + 1 = first completion + B. The delta against the single-TMEMLD
// program is therefore B itself: 1 at 32 banks, 2 at the 16-bank default, 4
// at 8 banks. This is the sharpest readout of the burst length in the file --
// it reads B twice (once in the chain point, once in the second move's own
// completion offset) and would collapse to a constant 1 under any
// geometry-independent burst.
// ---------------------------------------------------------------------------
TEST_CASE("TensorOrchestrator: consecutive TMEMLDs space by the burst length",
          "[integration][tensor][timing]") {
    const std::vector<uint32_t> one = {
        TMEMLD(kTmemldBase, 5),
        TWAIT(),
        ECALL(),
    };
    const std::vector<uint32_t> two = {
        TMEMLD(kTmemldBase, 5),
        TMEMLD(kTmemldBase, 6),
        TWAIT(),
        ECALL(),
    };
    struct Case { uint32_t banks; uint64_t burst; };
    const std::array<Case, 3> cases = {Case{32, 1}, Case{16, 2}, Case{8, 4}};
    for (const auto& c : cases) {
        SECTION(std::string("banks=") + std::to_string(c.banks)) {
            REQUIRE(release_at_banks(c.banks, two) -
                        release_at_banks(c.banks, one) ==
                    c.burst);
        }
    }
}

// ---------------------------------------------------------------------------
// Claim: a staging fill may not be DECIDED until the cycle AFTER the TMEMLD
// burst's last read (spec §4.6.1: "a fill for an op queued behind a TMEMLD
// may first be DECIDED the cycle after the burst's last cycle -- which puts
// its own first read a further cycle clear of it").
//
// Derivation, with C1 the first TMMA's completion, B the burst length and
// F = 2 * ceil(256 / (banks * 4)) the fill's bank-row read count (both
// operand tiles, §4.6.1's fixed-length fill):
//   * the TMEMLD executes at C1 (a move's execute cycle may land ON a prior
//     TMMA's completion, §4.6.1's strict-ordering rule), so its last burst
//     read is C1 + B - 1;
//   * the second TMMA's fill is first decidable at C1 + B, reads over
//     C1+B+1 .. C1+B+F, and the residency lookahead puts its weight start at
//     C1 + B + 1 + max(F, stage_readout_depth) = C1 + B + 1 + F (F >= 3 at
//     every geometry here), so its completion is C1 + B + F + 1 + 55;
//   * the bubble-free baseline (TMMA, TMMA) chains the second tile on the
//     first tile's weight START, completing at C1 + array_dim = C1 + 16.
//   => gap = B + F + 40: 1+4+40 = 45 at 32 banks, 2+8+40 = 50 at the 16-bank
//      default, 4+16+40 = 60 at 8 banks.
//
// Both terms that carry the claim are geometry-scaled, so a fill decision
// that ignored the burst (decide at C1 instead of C1+B) would read B cycles
// low at every geometry.
// ---------------------------------------------------------------------------
TEST_CASE("TensorOrchestrator: a staging fill behind a TMEMLD is decided after "
          "the burst's last read",
          "[integration][tensor][timing]") {
    const std::vector<uint32_t> back_to_back = {
        TMMA_LO(0, 0, 5),
        TMMA_LO(0, 0, 6),
        TWAIT(),
        ECALL(),
    };
    const std::vector<uint32_t> interleaved = {
        TMMA_LO(0, 0, 5),
        TMEMLD(kTmemldBase, 7),
        TMMA_LO(0, 0, 6),
        TWAIT(),
        ECALL(),
    };
    struct Case { uint32_t banks; uint64_t gap; };  // gap = B + F + 40
    const std::array<Case, 3> cases = {Case{32, 45}, Case{16, 50}, Case{8, 60}};
    for (const auto& c : cases) {
        SECTION(std::string("banks=") + std::to_string(c.banks)) {
            const auto base = tmma_completions_at_banks(c.banks, back_to_back);
            const auto bubble = tmma_completions_at_banks(c.banks, interleaved);
            REQUIRE(base.size() == 2);
            REQUIRE(bubble.size() == 2);
            // Baseline second tile chains on the first tile's weight start:
            // exactly array_dim = 16 cycles after the first completion.
            REQUIRE(base[1] - base[0] == 16);
            // The FIRST tile is untouched by what is queued behind it, so the
            // whole cost lands on the second tile -- which is what makes the
            // difference below attributable to the fill-decision gate.
            REQUIRE(bubble[0] == base[0]);
            REQUIRE(bubble[1] - bubble[0] == c.gap + 16);
            REQUIRE(bubble[1] - base[1] == c.gap);
        }
    }
}
