// TMEM row-parity read-port model and the TMEMRD parity ISSUE GATE.
//
// Spec oracles:
//   * gpu_architectural_spec.md sec 7.1 (Tensor Memory: two row-PARITY
//     slices; the TMMA accumulate is a read-modify-write, so the drain owns
//     one parity's read port on each cycle of a tile's accumulate window; a
//     TMEMRD arbitrating for that same port loses).
//   * gpu_architectural_spec.md sec 4.6.1 (the accumulate window's position:
//     output row i exits the array at S+1+i+array_lat and its old-value read
//     is issued that same cycle; the accumulated write is presented
//     tmem_rmw_pipeline_depth cycles later, and completion fires the cycle
//     the op's FINAL TMEM write is presented -- so the window is
//     [C - (rmw + array_dim - 1), C - rmw]).
//   * gpu_architectural_spec.md sec 4.3 (the issue gate: a TMEMRD candidate
//     is ineligible in a cycle where the drain will read the same row parity
//     at the candidate's EXECUTE cycle, two REGISTERED edges ahead).
//
// Two layers:
//   1. Unit tests calling TensorUnit::current_tmemrd_port_conflict() directly on a
//      standalone orchestrator, pinning the window edges, the per-cycle
//      parity alternation, the two-cycle same-parity SEAM between two
//      abutting TMMA windows, and the empty-FIFO case.
//   2. An integration test driving the full TimingModel: a TMEMRD timed into
//      a live accumulate window is deferred by the gate while another warp's
//      work takes the slot, and its execute latency is unchanged.

#include "catch.hpp"
#include "gpu_sim/config.h"
#include "gpu_sim/functional/functional_model.h"
#include "gpu_sim/isa.h"
#include "gpu_sim/stats.h"
#include "gpu_sim/timing/tensor_unit.h"
#include "gpu_sim/timing/timing_model.h"
#include "rv32_encode.h"

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

using namespace gpu_sim;

namespace {

constexpr uint32_t kDim = 16;
constexpr uint32_t kRmw = 3;
constexpr uint32_t kMac = 3;
constexpr uint32_t kInStage = 1;
constexpr uint32_t kSum = 2;

// Cold-start chain for a standalone TensorUnit whose first accept() lands
// before any evaluate() (logical cycle 0): ownership requested on cycle 1 and
// committed for cycle 2, the fill is DECIDED on cycle 2 and its 4 reads run on
// cycles 3..6, operands are resident at cycle 7 -> tile start S1 = 7 (see
// test_timing_components.cpp's pinned-cycle case). A second TMMA against the
// SAME A tile chains bubble-free at S2 = S1 + array_dim.
constexpr uint64_t kStart1 = 7;
constexpr uint64_t kCompletion1 =
    kStart1 + kDim + (kInStage + kMac + kSum) + kRmw;
constexpr uint64_t kCompletion2 = kCompletion1 + kDim;
// Accumulate-read window = [C - (rmw + array_dim - 1), C - rmw].
constexpr uint64_t kWindow1Start = kCompletion1 - (kRmw + kDim - 1);
constexpr uint64_t kWindow1End = kCompletion1 - kRmw;
constexpr uint64_t kWindow2Start = kCompletion2 - (kRmw + kDim - 1);
constexpr uint64_t kWindow2End = kCompletion2 - kRmw;

// One probe of the conflict predicate, sampled at a known logical cycle.
struct ParityProbe {
    bool even = false;  // a TMEMRD of an EVEN row is blocked
    bool odd = false;   // a TMEMRD of an ODD row is blocked
};

// Runs a standalone TensorUnit holding two chained TMMAs whose resolved rows
// are `row1` / `row2`, sampling current_tmemrd_port_conflict() for both parities at
// every logical cycle in [1, cycles]. Index i of the result is logical cycle i
// (index 0 is a placeholder so the vector reads as a cycle map).
//
// The sample is taken BEFORE this cycle's evaluate(), which is exactly the
// position a real caller occupies: logical_cycle_.current() still holds last
// tick's value, so current_tmemrd_port_conflict(p, 0) asks about THIS cycle.
std::vector<ParityProbe> probe_two_tmmas(uint32_t row1, uint32_t row2,
                                         uint64_t cycles) {
    Stats stats;
    TensorUnit tensor(kDim, /*fifo_depth=*/4, stats, /*num_banks=*/32);

    DispatchInput first;
    first.decoded.type = InstructionType::TMMA;
    first.warp_id = 0;
    first.trace.tensor_row = row1;
    tensor.accept(first, 0);
    tensor.commit();

    DispatchInput second = first;
    second.trace.tensor_row = row2;
    tensor.accept(second, 0);
    tensor.commit();

    std::vector<ParityProbe> map(1);
    for (uint64_t c = 1; c <= cycles; ++c) {
        ParityProbe p;
        p.even = tensor.current_tmemrd_port_conflict(/*row_parity=*/0, /*cycles_ahead=*/0);
        p.odd = tensor.current_tmemrd_port_conflict(/*row_parity=*/1, /*cycles_ahead=*/0);
        map.push_back(p);
        tensor.evaluate();
        tensor.commit();
    }
    return map;
}

// ---- Integration harness -------------------------------------------------

uint32_t TMMA_LO(uint32_t b_base_field, uint32_t a_base, int32_t tmem_row) {
    return i_type(tmem_row, a_base, isa::FUNCT3_TMMA_LO, b_base_field, isa::OP_TENSOR);
}
uint32_t TMEMRD(uint32_t rd, int32_t tmem_row) {
    return i_type(tmem_row, 0, isa::FUNCT3_TMEMRD, rd, isa::OP_TENSOR);
}
// A filler that issues every cycle: rd == x0, so it reserves no writeback slot
// and sets no scoreboard pending bit -- consecutive copies are independent.
uint32_t NOP_FILL() { return ADDI(0, 0, 1); }

struct GateRun {
    Stats stats;
    bool completed = false;
    uint64_t total_cycles = 0;
    // The TMEMRD's writeback record: issue_cycle is stamped at unit-accept
    // (scheduler issue + 2), commit_cycle at the arbiter.
    std::optional<uint64_t> tmemrd_issue_cycle;
    std::optional<uint64_t> tmemrd_commit_cycle;
};

// Warp 0: TMMA (rows 5..20) -> `pad` fillers -> TMEMRD of `read_row` -> ECALL.
// Warp 1 (when `num_warps` is 2): an independent filler stream, so a cycle
// warp 0 is gated out of is immediately usable by somebody else.
GateRun run_gate_program(uint32_t pad, int32_t read_row, uint32_t num_warps) {
    GateRun out;
    SimConfig config;
    config.num_warps = num_warps;
    config.start_pc = 0;
    config.instruction_buffer_depth = 3;

    std::vector<uint32_t> prog;
    prog.push_back(CSRRS(6, isa::CSR_WARP_ID));  // 0x00
    prog.push_back(BNE(6, 0, 0));                // 0x04 -- patched below
    prog.push_back(TMMA_LO(0, 0, 5));
    for (uint32_t i = 0; i < pad; ++i) prog.push_back(NOP_FILL());
    // read_row is deliberately disjoint from the 16 rows (5..20) the TMMA
    // sweeps, so the same-warp hazard checker stays silent and the ONLY thing
    // that can move this TMEMRD is the parity port gate.
    prog.push_back(TMEMRD(10, read_row));
    prog.push_back(ECALL());
    for (int i = 0; i < 6; ++i) prog.push_back(NOP_FILL());  // overrun padding
    const size_t warp1_block_start = prog.size();
    prog[1] = BNE(6, 0, static_cast<int32_t>((warp1_block_start - 1) * 4));
    for (int i = 0; i < 200; ++i) prog.push_back(NOP_FILL());
    prog.push_back(ECALL());

    FunctionalModel model(config);
    for (size_t i = 0; i < prog.size(); ++i) {
        model.instruction_memory().write(static_cast<uint32_t>(i), prog[i]);
    }
    model.init_kernel(config);

    TimingModel timing(config, model, out.stats);
    for (uint64_t i = 0; i < 5000; ++i) {
        const bool keep = timing.tick();
        out.total_cycles = timing.cycle_count();
        const auto& wb = timing.current_committed_writeback();
        if (wb.has_value() && wb->warp_id == 0 && wb->dest_reg == 10 &&
            !out.tmemrd_issue_cycle.has_value()) {
            out.tmemrd_issue_cycle = wb->issue_cycle;
            out.tmemrd_commit_cycle = timing.cycle_count();
        }
        if (!keep) {
            out.completed = true;
            break;
        }
    }
    return out;
}

}  // namespace

// ---------------------------------------------------------------------------
// Claim: an in-flight TMMA's accumulate reads occupy exactly the array_dim
// cycles [C - (rmw + array_dim - 1), C - rmw], and the read at cycle t targets
// row effective_row + (t - window_start) -- so the blocked parity ALTERNATES
// cycle by cycle and nothing outside the window is blocked at all.
//
// Adversarial structure: the map is asserted over the whole 90-cycle span, so
// a window that is one cycle wide, offset by the RMW depth in the wrong
// direction, or that blocks BOTH parities (a model that forgot the banking)
// fails immediately.
// ---------------------------------------------------------------------------
TEST_CASE("TmemParityGate: the accumulate-read window blocks one alternating "
          "parity and nothing outside itself",
          "[timing][tensor][tmem]") {
    // Both tiles based on an EVEN row: window 1 blocks even at its first
    // cycle, window 2 (which abuts it) does the same.
    const auto map = probe_two_tmmas(/*row1=*/100, /*row2=*/200, /*cycles=*/90);

    CAPTURE(kWindow1Start, kWindow1End, kWindow2Start, kWindow2End);
    REQUIRE(kWindow2Start == kWindow1End + 1);  // abutting, non-overlapping

    for (uint64_t c = 1; c <= 90; ++c) {
        CAPTURE(c);
        const ParityProbe& p = map[c];
        // Never both -- the two parities are physically separate slices.
        CHECK_FALSE((p.even && p.odd));
        if (c < kWindow1Start || c > kWindow2End) {
            CHECK_FALSE(p.even);
            CHECK_FALSE(p.odd);
            continue;
        }
        const uint64_t row = (c <= kWindow1End) ? 100 + (c - kWindow1Start)
                                                : 200 + (c - kWindow2Start);
        CHECK(p.even == ((row % 2) == 0));
        CHECK(p.odd == ((row % 2) == 1));
    }

    // The FIFO drained: nothing is in flight, so nothing is blocked (the
    // empty-FIFO case, which a predicate that scanned stale schedule entries
    // would get wrong).
    CHECK_FALSE(map[90].even);
    CHECK_FALSE(map[90].odd);
}

// ---------------------------------------------------------------------------
// Claim: the worst case a TMEMRD can face is TWO consecutive same-parity
// cycles -- the SEAM where one tile's last accumulate read and the next
// tile's first land on the same parity (spec sec 7.1's bounded-deferral
// guarantee, which is what makes a pre-issue skip sufficient and starvation
// impossible).
//
// Engineered: tile 1 based at an EVEN row, so its LAST read (row base + 15)
// is odd; tile 2 based at an ODD row, so its FIRST read is odd too.
// ---------------------------------------------------------------------------
TEST_CASE("TmemParityGate: two abutting TMMA windows can present a two-cycle "
          "same-parity seam and never more",
          "[timing][tensor][tmem]") {
    const auto map = probe_two_tmmas(/*row1=*/100, /*row2=*/201, /*cycles=*/90);

    // The seam itself: odd blocked on both sides of the window boundary.
    CHECK(map[kWindow1End].odd);
    CHECK(map[kWindow2Start].odd);
    // ... and exactly two cycles wide -- the neighbours flip back to even.
    CHECK_FALSE(map[kWindow1End - 1].odd);
    CHECK_FALSE(map[kWindow2Start + 1].odd);

    // No parity is ever blocked for three cycles running, anywhere in the map.
    for (uint64_t c = 3; c <= 90; ++c) {
        CAPTURE(c);
        CHECK_FALSE((map[c].even && map[c - 1].even && map[c - 2].even));
        CHECK_FALSE((map[c].odd && map[c - 1].odd && map[c - 2].odd));
    }
}

// ---------------------------------------------------------------------------
// Claim: `cycles_ahead` is a pure forward shift of the query -- asking N
// cycles ahead at cycle c is the same question as asking 0 ahead at cycle
// c + N. This is what lets the scheduler resolve the conflict at ISSUE for a
// read that happens two REGISTERED edges later.
// ---------------------------------------------------------------------------
TEST_CASE("TmemParityGate: cycles_ahead shifts the query forward by exactly "
          "that many cycles",
          "[timing][tensor][tmem]") {
    Stats stats;
    TensorUnit tensor(kDim, /*fifo_depth=*/4, stats, /*num_banks=*/32);
    DispatchInput input;
    input.decoded.type = InstructionType::TMMA;
    input.warp_id = 0;
    input.trace.tensor_row = 100;
    tensor.accept(input, 0);
    tensor.commit();

    const auto reference = probe_two_tmmas(/*row1=*/100, /*row2=*/200,
                                           /*cycles=*/90);
    for (uint64_t c = 1; c + 2 <= 60; ++c) {
        CAPTURE(c);
        // Only the FIRST tile is in flight in this fixture, so compare against
        // the reference map's window-1 span (window 2's entries come from the
        // second TMMA, which this fixture does not hold).
        if (c + 2 > kWindow1End) break;
        CHECK(tensor.current_tmemrd_port_conflict(0, 2) == reference[c + 2].even);
        CHECK(tensor.current_tmemrd_port_conflict(1, 2) == reference[c + 2].odd);
        tensor.evaluate();
        tensor.commit();
    }
}

// ---------------------------------------------------------------------------
// Claim (integration, spec sec 4.3): a TMEMRD candidate whose EXECUTE cycle
// would collide with a same-parity accumulate read is held out of issue for
// that cycle, another warp's work takes the slot, and the TMEMRD's own
// pipeline behavior is otherwise untouched (ALU's fixed 4-stage pipelined execute; no
// writeback-slot or dispatch change).
//
// Structure: the same program is run at every padding length in a sweep, once
// with an EVEN target row and once with the ODD row next to it. Both rows are
// outside the TMMA's swept range, so the two runs are architecturally
// identical and the ONLY thing that can separate them is the parity gate.
// Wherever the read lands inside the accumulate window, exactly one of the two
// runs must be deferred, by exactly the number of gated cycles counted.
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// Claim (integration, spec sec 4.3): a TMEMRD candidate whose EXECUTE cycle
// would collide with a same-parity accumulate read is held out of issue for
// that cycle, and NOTHING else about it changes -- it keeps its fixed 1-cycle
// ALU execute latency, reserves its writeback slot as usual, and issues as
// soon as the parity flips.
//
// Structure: the same program is run at every padding length in a sweep, once
// with an EVEN target row and once with the ODD row next to it. Both rows are
// outside the TMMA's swept range (5..20), so the two runs are architecturally
// identical and the ONLY thing that can separate them is the parity gate.
//
// SINGLE-warp arm: with no competitor, a gated candidate is re-evaluated and
// selected the very next cycle, when the parity has flipped -- so the gate
// count and the issue deferral are both exactly 1, which is the tightest
// possible statement of "parity alternates, therefore the hold is one cycle".
// ---------------------------------------------------------------------------
TEST_CASE("TmemParityGate: a TMEMRD inside a live accumulate window is deferred "
          "exactly one cycle, with its execute latency unchanged",
          "[integration][tensor][tmem]") {
    uint32_t gated_cases = 0;

    // The window's execute-cycle span in this program is [26, 41]; the sweep
    // brackets it generously so a shift in the surrounding chain cannot make
    // the test vacuous without tripping the gated_cases guard below.
    for (uint32_t pad = 0; pad <= 36; ++pad) {
        GateRun even = run_gate_program(pad, /*read_row=*/100, /*num_warps=*/1);
        GateRun odd = run_gate_program(pad, /*read_row=*/101, /*num_warps=*/1);
        REQUIRE(even.completed);
        REQUIRE(odd.completed);
        REQUIRE(even.tmemrd_issue_cycle.has_value());
        REQUIRE(odd.tmemrd_issue_cycle.has_value());
        CAPTURE(pad, *even.tmemrd_issue_cycle, *odd.tmemrd_issue_cycle,
                even.stats.tmemrd_parity_gate_cycles,
                odd.stats.tmemrd_parity_gate_cycles);

        // The hazard checker must stay silent in both arms -- otherwise the
        // rows were not disjoint from the TMMA's and the comparison is void.
        REQUIRE(even.stats.tmemrd_hazard_violations == 0);
        REQUIRE(odd.stats.tmemrd_hazard_violations == 0);

        // No ALU-side change: TMEMRD keeps the ALU's fixed 4-stage pipeline
        // latency (EX0/EX1/EX2/EX3, spec sec 4.6) whether or not the gate
        // fired.
        CHECK(*even.tmemrd_commit_cycle - *even.tmemrd_issue_cycle == 4);
        CHECK(*odd.tmemrd_commit_cycle - *odd.tmemrd_issue_cycle == 4);

        // One TMMA blocks exactly one parity per cycle, so the two arms can
        // never both be gated at the same padding length.
        CHECK_FALSE((even.stats.tmemrd_parity_gate_cycles > 0 &&
                     odd.stats.tmemrd_parity_gate_cycles > 0));

        const bool even_gated = even.stats.tmemrd_parity_gate_cycles > 0;
        const GateRun& deferred = even_gated ? even : odd;
        const GateRun& control = even_gated ? odd : even;
        const uint64_t gate = deferred.stats.tmemrd_parity_gate_cycles;
        if (gate == 0) continue;  // this padding puts the read outside the window
        ++gated_cases;

        CHECK(gate == 1);
        CHECK(*deferred.tmemrd_issue_cycle - *control.tmemrd_issue_cycle == gate);
    }

    // The sweep must actually have hit the window -- otherwise every
    // assertion above is vacuous.
    CHECK(gated_cases > 0);
}

// ---------------------------------------------------------------------------
// Claim (integration): with a competing warp the gate is still a per-candidate
// SKIP and not a machine stall -- the competitor takes the slots, the TMEMRD's
// latency is unchanged, and the deferral stays BOUNDED BY THE ACCUMULATE
// WINDOW (it can never outlive the drain that caused it).
//
// The bound is the window, NOT two cycles. Round-robin selection and the
// parity alternation share a period of 2 at two warps, so a TMEMRD that is
// first-in-rotation on the cycles its parity is busy is skipped on every one
// of its turns and only issues once the window ends -- up to array_dim/2
// attempts. That resonance is a property of the SCHEDULER's fairness policy,
// not of the port model (the port itself is only ever busy for the one cycle
// the drain reads it), and it is deliberately pinned here so a future
// fairness change is visible as a change to this test rather than a silent
// shift in TMEMRD latency. It costs the machine almost nothing precisely
// because the competitor issues in every skipped slot, which is the last
// assertion below.
// ---------------------------------------------------------------------------
TEST_CASE("TmemParityGate: with a competing warp the deferral stays inside the "
          "accumulate window and the machine absorbs it",
          "[integration][tensor][tmem]") {
    uint32_t gated_cases = 0;

    for (uint32_t pad = 0; pad <= 36; ++pad) {
        GateRun even = run_gate_program(pad, /*read_row=*/100, /*num_warps=*/2);
        GateRun odd = run_gate_program(pad, /*read_row=*/101, /*num_warps=*/2);
        REQUIRE(even.completed);
        REQUIRE(odd.completed);
        REQUIRE(even.tmemrd_issue_cycle.has_value());
        REQUIRE(odd.tmemrd_issue_cycle.has_value());
        CAPTURE(pad, *even.tmemrd_issue_cycle, *odd.tmemrd_issue_cycle,
                even.stats.tmemrd_parity_gate_cycles,
                odd.stats.tmemrd_parity_gate_cycles, even.total_cycles,
                odd.total_cycles);

        REQUIRE(even.stats.tmemrd_hazard_violations == 0);
        REQUIRE(odd.stats.tmemrd_hazard_violations == 0);
        CHECK(*even.tmemrd_commit_cycle - *even.tmemrd_issue_cycle == 4);
        CHECK(*odd.tmemrd_commit_cycle - *odd.tmemrd_issue_cycle == 4);
        CHECK_FALSE((even.stats.tmemrd_parity_gate_cycles > 0 &&
                     odd.stats.tmemrd_parity_gate_cycles > 0));

        const bool even_gated = even.stats.tmemrd_parity_gate_cycles > 0;
        const GateRun& deferred = even_gated ? even : odd;
        const GateRun& control = even_gated ? odd : even;
        const uint64_t gate = deferred.stats.tmemrd_parity_gate_cycles;
        if (gate == 0) continue;
        ++gated_cases;

        // At most one skipped turn per two cycles of the window.
        CHECK(gate <= kDim / 2);
        // The deferral cannot outlive the drain: bounded by the window length
        // plus the one cycle it takes to be re-selected afterwards.
        const uint64_t deferral =
            *deferred.tmemrd_issue_cycle - *control.tmemrd_issue_cycle;
        CHECK(deferral >= gate);
        CHECK(deferral <= kDim + 1);
        // The machine absorbs it: the competitor issued in the skipped slots,
        // so the whole run grew by at most the number of skipped turns -- far
        // less than the deferral the TMEMRD itself saw, and the re-ordering of
        // the two warps' turns can leave the deferred arm the shorter run.
        // Written as an upper bound on the deferred arm rather than a
        // difference: both counts are unsigned.
        CHECK(deferred.total_cycles <= control.total_cycles + gate);
    }

    CHECK(gated_cases > 0);
}

// The trace-facing name of the new rest reason. Downstream tooling (the
// Perfetto/Chrome trace consumers documented in
// resources/trace_and_perf_counters.md) keys on this string, so it is pinned
// here rather than left to the default "unknown" fallthrough.
TEST_CASE("TmemParityGate: the parity gate has its own trace rest reason",
          "[tensor][tmem][trace]") {
    CHECK(std::string(to_string(WarpRestReason::WAIT_TMEM_PORT)) ==
          "wait_tmem_port");
}
